// ============================================================================
// megaslot-pro7-sidecar — Standalone Pure-HIP gfx906 Day-1 Sidecar Process
//
// Process isolation: launch with ROCR_VISIBLE_DEVICES=<pro7_gpu_uuid>
//                    HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0
//                    (HSA_OVERRIDE_GFX_VERSION unset!)
//
// ZERO rocBLAS / hipBLAS / hipBLASLt / gfx1100 dependencies.
// Default IPC path: Path A (two-layer bounce via hipHostMallocCoherent).
// Optional --zero-copy-shm: Path B Day-1 RTT_BENCH experiment only.
// ============================================================================

#include "pro7_dsa_kernels_gfx906.hpp"
#include "pro7_ipc_protocol.hpp"
#include "pro7_w145_d_preempt_box2048_r4.hpp"
#include "../include/nemochonk_w124_idle_sleep.hpp"
#include "../include/nemochonk_repo_kv_slab_5l.hpp" // W116-B: header-only pure C++20 control-plane (no nefon_core linkage)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

using namespace hf::pro7_sidecar;

std::atomic<bool> g_stop_requested{false};

void handle_signal(int) noexcept {
    g_stop_requested.store(true, std::memory_order_release);
}

inline void cpu_sfence() noexcept {
#if defined(__x86_64__)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

inline void cpu_pause() noexcept {
#if defined(__x86_64__)
    _mm_pause();
#endif
}

inline uint64_t now_mono_raw_ns() noexcept {
    timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string parse_os_id(const std::string& os_release) {
    std::istringstream iss(os_release);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("ID=", 0) == 0) {
            std::string val = line.substr(3);
            if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
                val = val.substr(1, val.size() - 2);
            }
            return val;
        }
    }
    return {};
}

std::vector<std::string> detect_kfd_gfx_agents_passive() {
    std::vector<std::string> out;
    DIR* dir = ::opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!dir) return out;
    while (dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        const std::string ppath = std::string("/sys/class/kfd/kfd/topology/nodes/") + ent->d_name + "/properties";
        const std::string text = read_file_text(ppath);
        if (text.empty()) continue;
        uint64_t gfx_ver = 0;
        uint64_t simd_cnt = 0;
        std::istringstream iss(text);
        std::string key;
        uint64_t val = 0;
        while (iss >> key >> val) {
            if (key == "gfx_target_version") gfx_ver = val;
            if (key == "simd_count") simd_cnt = val;
        }
        if (simd_cnt == 0 || gfx_ver == 0) continue;
        const uint64_t major = gfx_ver / 10000;
        const uint64_t minor = (gfx_ver / 100) % 100;
        const uint64_t step  = gfx_ver % 100;
        std::ostringstream name;
        name << "gfx" << major << minor << step;
        if (major == 9 && minor == 0 && step == 6) {
            name << ":sramecc?(verify-via-rocminfo)";
        }
        out.push_back(name.str());
    }
    ::closedir(dir);
    return out;
}

void print_pci_amd_devices() {
    DIR* dir = ::opendir("/sys/bus/pci/devices");
    if (!dir) return;
    std::printf("PCI AMD display controllers:\n");
    while (dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        const std::string base = std::string("/sys/bus/pci/devices/") + ent->d_name;
        const std::string vendor = read_file_text(base + "/vendor");
        if (vendor.find("0x1002") == std::string::npos) continue;
        const std::string cls = read_file_text(base + "/class");
        if (cls.find("0x030000") == std::string::npos && cls.find("0x038000") == std::string::npos) continue;
        std::string dev   = read_file_text(base + "/device");
        std::string width = read_file_text(base + "/current_link_width");
        std::string speed = read_file_text(base + "/current_link_speed");
        auto trim = [](std::string& s) {
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        };
        trim(dev); trim(width); trim(speed);
        const char* tag = "unknown";
        if (dev == "0x744c") tag = "RX 7900 XTX (gfx1100)";
        else if (dev == "0x66af" || dev == "0x66a1") tag = "Radeon Pro VII (gfx906)";
        else if (dev == "0x164e") tag = "Ryzen 7950X3D iGPU (gfx1036)";
        std::printf("  %s dev=%s [%s] width=x%s speed=%s\n",
                    ent->d_name, dev.c_str(), tag, width.c_str(), speed.c_str());
    }
    ::closedir(dir);
}

struct CliArgs {
    std::string shm_name          = "/dev/shm/megaslot_pro7.shm";
    uint64_t    max_tokens        = 0;
    uint32_t    k_pro             = 0;
    bool        dual_k8v8         = false;
    bool        zero_copy_shm     = false;
    bool        no_persistent     = false;
    bool        rtt_bench         = false;
    uint32_t    rtt_iters         = 100000u;
    uint32_t    rtt_warmup        = 10000u;
    bool        preflight_only    = false;
    // Wave-109 Track C opt-in flags (ALL default OFF -> 0 B extra VRAM when disabled!)
    bool        enable_shadowhead = false;
    bool        enable_fou_b4     = false;
    bool        enable_livemem    = false;
    bool        enable_repo_kv_slab_5l = false;
    bool        enable_diffcache_kv = false; // W150-B (H154): opt-in Op 20 Diff-Cache-KV refresh (default OFF)
    uint64_t    repo_slab_tokens  = 0; // W121-B: dedicated HBM2 slab, 0 = no carve-out
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --shm-name <path>       /dev/shm mapping path (default /dev/shm/megaslot_pro7.shm)\n"
        "  --max-tokens <N>        Override max context tokens (0 = auto-max in 15,872 MiB)\n"
        "  --k-pro <K>             Hybrid hot expert count on Pro VII (0 or 96)\n"
        "  --dual-k8v8             Use 576 B dual K8V8 side-pool instead of 336 B Y1 residual\n"
        "  --zero-copy-shm         Path B experiment: attempt hipHostRegister on /dev/shm\n"
        "  --no-persistent         Disable cooperative persistent poller (standalone kernels)\n"
        "  --rtt-bench             Run Day-1 S1-S6 RTT microbenchmark vs RTT_crit=116.6 us\n"
        "  --rtt-iters <N>         Measured iterations per RTT sweep (default 100000)\n"
        "  --rtt-warmup <N>        Warmup iterations per RTT sweep (default 10000)\n"
        "  --preflight-only        Passive OS/PCI/env preflight check (0%% GPU, no HIP init)\n"
        "  --enable-shadowhead     Opt-in Op 12..13 P7-FP16-ShadowHead (default OFF, 0 B VRAM)\n"
        "  --enable-fou-b4         Opt-in Op 16 FoU-B4 Branch Score & Decide (+0 B HBM2, default OFF)\n"
        "  --enable-livemem        Opt-in Op 17..18 P7-LiveMem / MemCards 3.0 / 5L Repo-KV Slab (default OFF)\n"
        "  --enable-repo-kv-slab-5l Opt-in 5L Late-Mount Repo-KV Slab on Op 17..18 (NEFON_PRO7_REPO_KV_SLAB_5L, default OFF)\n"
        "  --enable-diffcache-kv   Opt-in Op 20 H154 Diff-Cache-KV selective refresh (default OFF, 0 B VRAM)\n"
        "  --repo-slab-tokens <N>  Carve a dedicated 5L Repo-KV slab of N tokens out of the DSA-KV pool and\n"
        "                          serve Op 17 mount/append/clear + Op 18 scan on it (default 0 = no carve-out)\n"
        "  --help                  Show this help\n",
        prog);
}

bool parse_u64_arg(const char* s, uint64_t& out) {
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_args(int argc, char** argv, CliArgs& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--shm-name" && i + 1 < argc) {
            a.shm_name = argv[++i];
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], a.max_tokens)) return false;
        } else if (arg == "--k-pro" && i + 1 < argc) {
            uint64_t kp = 0;
            if (!parse_u64_arg(argv[++i], kp) || kp > kDefaultKProMax) return false;
            a.k_pro = static_cast<uint32_t>(kp);
        } else if (arg == "--dual-k8v8") {
            a.dual_k8v8 = true;
        } else if (arg == "--zero-copy-shm") {
            a.zero_copy_shm = true;
        } else if (arg == "--no-persistent") {
            a.no_persistent = true;
        } else if (arg == "--rtt-bench") {
            a.rtt_bench = true;
        } else if (arg == "--rtt-iters" && i + 1 < argc) {
            uint64_t v = 0;
            if (!parse_u64_arg(argv[++i], v) || v == 0) return false;
            a.rtt_iters = static_cast<uint32_t>(v);
        } else if (arg == "--rtt-warmup" && i + 1 < argc) {
            uint64_t v = 0;
            if (!parse_u64_arg(argv[++i], v)) return false;
            a.rtt_warmup = static_cast<uint32_t>(v);
        } else if (arg == "--preflight-only") {
            a.preflight_only = true;
        } else if (arg == "--enable-shadowhead") {
            a.enable_shadowhead = true;
        } else if (arg == "--enable-fou-b4") {
            a.enable_fou_b4 = true;
        } else if (arg == "--enable-livemem") {
            a.enable_livemem = true;
        } else if (arg == "--enable-repo-kv-slab-5l") {
            a.enable_repo_kv_slab_5l = true;
        } else if (arg == "--enable-diffcache-kv") {
            a.enable_diffcache_kv = true;
        } else if (arg == "--repo-slab-tokens" && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], a.repo_slab_tokens)) return false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            return false;
        }
    }
    return true;
}

int run_preflight_only(const CliArgs& args) {
    Pro7SidecarPreflightInput in;
    in.kernel_cmdline = read_file_text("/proc/cmdline");
    in.cmdline_is_live_proc = !in.kernel_cmdline.empty();
    in.os_id = parse_os_id(read_file_text("/etc/os-release"));
    in.arena_bytes = kArenaBytes;

    const char* rocr_vis = std::getenv("ROCR_VISIBLE_DEVICES");
    in.rocr_visible_set = (rocr_vis != nullptr);
    if (rocr_vis) in.rocr_visible_value = rocr_vis;

    for (const char* k : {"HSA_OVERRIDE_GFX_VERSION", "HSA_USERPTR_FOR_PAGED_MEM", "HSA_SVM_FOR_PAGED_MEM"}) {
        if (const char* v = std::getenv(k)) in.env.emplace_back(k, v);
    }

    rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        in.memlock_unlimited = (rl.rlim_cur == RLIM_INFINITY);
        in.memlock_bytes = static_cast<uint64_t>(rl.rlim_cur);
    } else {
        in.memlock_unlimited = false;
        in.memlock_bytes = 0;
    }

    in.amd_agents = detect_kfd_gfx_agents_passive();

    std::printf("=== megaslot-pro7-sidecar --preflight-only (0%% GPU, passive sysfs) ===\n");
    std::printf("OS ID: %s | /proc/cmdline live: %s\n",
                in.os_id.empty() ? "<unknown>" : in.os_id.c_str(),
                in.cmdline_is_live_proc ? "yes" : "no");
    std::printf("ulimit -l: %s\n",
                in.memlock_unlimited ? "unlimited" : std::to_string(in.memlock_bytes).c_str());
    std::printf("ROCR_VISIBLE_DEVICES: %s\n",
                in.rocr_visible_set ? in.rocr_visible_value.c_str() : "<unset>");
    std::printf("KFD visible gfx agents (%zu):", in.amd_agents.size());
    for (const auto& ag : in.amd_agents) std::printf(" %s", ag.c_str());
    std::printf("\n");
    print_pci_amd_devices();

    Pro7ArenaConfig acfg;
    acfg.k_pro = args.k_pro;
    acfg.dual_k8v8 = args.dual_k8v8;
    acfg.repo_slab_tokens = args.repo_slab_tokens;
    const auto layout = args.max_tokens
        ? Pro7Hbm2ArenaLayout::build(args.max_tokens, acfg)
        : Pro7Hbm2ArenaLayout::build_max_fit(acfg);
    std::printf("Arena plan (15,872 MiB, k_pro=%u, %s): ok=%d max_tokens=%llu (analytic=%.2f) aligned=%llu free=%llu B\n",
                args.k_pro, args.dual_k8v8 ? "dual-576B" : "y1-336B",
                layout.ok ? 1 : 0,
                static_cast<unsigned long long>(layout.max_tokens),
                Pro7Hbm2ArenaLayout::analytic_max_tokens_exact(acfg),
                static_cast<unsigned long long>(layout.aligned_total_bytes),
                static_cast<unsigned long long>(layout.free_bytes));

    const auto res = evaluate_preflight(in);
    for (const auto& f : res.findings) {
        std::printf("[%s] %.*s: %s\n",
                    f.severity == PreflightSeverity::Error ? "FAIL" : "WARN",
                    static_cast<int>(f.code.size()), f.code.data(),
                    f.message.c_str());
    }
    std::printf("Preflight verdict: %s (%zu error(s), %zu total finding(s))\n",
                res.ok() ? "PASS" : "FAIL", res.error_count(), res.findings.size());
    std::printf("Note: verify gfx906:sramecc+:xnack- via rocminfo once Pro VII is physically installed.\n");
    return res.ok() ? 0 : 1;
}

#define PRO7_HIP_CHECK(expr)                                                          \
    do {                                                                              \
        const hipError_t _e = (expr);                                                 \
        if (_e != hipSuccess) {                                                       \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n",                  \
                         static_cast<int>(_e), hipGetErrorString(_e),                 \
                         __FILE__, __LINE__, #expr);                                  \
            return 2;                                                                 \
        }                                                                             \
    } while (0)

struct ShmMapping {
    int         fd          = -1;
    uint8_t*    ptr         = nullptr;
    size_t      bytes       = 0;
    bool        mlocked     = false;
    bool        reg_host    = false;
    bool        owns_unlink = false;
    std::string path;

    void close() noexcept {
        if (reg_host && ptr) {
            (void)hipHostUnregister(ptr);
            reg_host = false;
        }
        if (mlocked && ptr) {
            munlock_region(ptr, bytes);
            mlocked = false;
        }
        if (ptr) {
            ::munmap(ptr, bytes);
            ptr = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (owns_unlink && !path.empty()) {
            (void)::unlink(path.c_str());
            owns_unlink = false;
        }
    }
    ~ShmMapping() { close(); }
};

struct RttStats {
    double p50_us   = 0.0;
    double p95_us   = 0.0;
    double p99_us   = 0.0;
    double p999_us  = 0.0;
    double gpu_p50_us = 0.0;
};

RttStats summarize_rtt(std::vector<double>& rtt_us, std::vector<double>& gpu_us) {
    RttStats s{};
    if (rtt_us.empty()) return s;
    std::sort(rtt_us.begin(), rtt_us.end());
    auto pct = [](const std::vector<double>& v, double p) {
        const size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())));
        return v[idx];
    };
    s.p50_us  = pct(rtt_us, 0.50);
    s.p95_us  = pct(rtt_us, 0.95);
    s.p99_us  = pct(rtt_us, 0.99);
    s.p999_us = pct(rtt_us, 0.999);
    if (!gpu_us.empty()) {
        std::sort(gpu_us.begin(), gpu_us.end());
        s.gpu_p50_us = pct(gpu_us, 0.50);
    }
    return s;
}

bool alloc_device_state(Pro7DeviceState& st) {
    auto alloc = [](auto*& ptr, size_t count) -> bool {
        return hipMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(*ptr)) == hipSuccess;
    };
    bool ok = true;
    ok &= alloc(st.d_cur_cmd, 1);
    ok &= alloc(st.d_epoch, 1);
    ok &= alloc(st.d_bar_cnt, 2);
    ok &= alloc(st.d_bar_gen, 1);
    ok &= alloc(st.d_layer_past_len, kDsaLayers);
    ok &= alloc(st.d_hist, 2u * kPro7GridCtas * kPro7RadixMaxBins + 1u);
    ok &= alloc(st.d_topk_ids, kMaxDecodeM * kMaxTopK);
    ok &= alloc(st.d_split_m, kPro7GridCtas * kQHeads);
    ok &= alloc(st.d_split_l, kPro7GridCtas * kQHeads);
    ok &= alloc(st.d_split_o, kPro7GridCtas * kQHeads * kHeadDim);
    ok &= alloc(st.d_query, decode_req_bytes(kMaxDecodeM) / sizeof(uint16_t));
    ok &= alloc(st.d_skv_alloc, kDsaLayers);
    ok &= alloc(st.d_skv_hits, 1);
    ok &= alloc(st.d_num_slots, 1);
    ok &= alloc(st.d_slot_stride, 1);
    ok &= alloc(st.d_slot_past_len, kMaxPro7Slots * kDsaLayers);
    ok &= alloc(st.d_topk_stash_count, kMaxPro7Slots * kDsaLayers * kMaxDecodeM);
    ok &= alloc(st.d_topk_stash_gen, kMaxPro7Slots * kDsaLayers);
    ok &= alloc(st.d_topk_stash_m, kMaxPro7Slots * kDsaLayers);
    if (!ok) return false;
    (void)hipMemset(st.d_epoch, 0, sizeof(uint64_t));
    (void)hipMemset(st.d_bar_cnt, 0, 2 * sizeof(uint32_t));
    (void)hipMemset(st.d_bar_gen, 0, sizeof(uint32_t));
    (void)hipMemset(st.d_layer_past_len, 0, kDsaLayers * sizeof(uint32_t));
    (void)hipMemset(st.d_skv_alloc, 0, kDsaLayers * sizeof(uint32_t));
    (void)hipMemset(st.d_slot_past_len, 0, kMaxPro7Slots * kDsaLayers * sizeof(uint32_t));
    (void)hipMemset(st.d_topk_stash_count, 0, kMaxPro7Slots * kDsaLayers * kMaxDecodeM * sizeof(uint32_t));
    (void)hipMemset(st.d_topk_stash_gen, 0, kMaxPro7Slots * kDsaLayers * sizeof(uint32_t));
    (void)hipMemset(st.d_topk_stash_m, 0, kMaxPro7Slots * kDsaLayers * sizeof(uint32_t));
    const uint32_t one = 1u;
    (void)hipMemcpy(st.d_num_slots, &one, sizeof(uint32_t), hipMemcpyHostToDevice);
    (void)hipMemset(st.d_slot_stride, 0, sizeof(uint32_t));
    return true;
}

void free_device_state(Pro7DeviceState& st) noexcept {
    auto f = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    f(st.d_cur_cmd); f(st.d_epoch); f(st.d_bar_cnt); f(st.d_bar_gen);
    f(st.d_layer_past_len); f(st.d_hist); f(st.d_topk_ids);
    f(st.d_split_m); f(st.d_split_l); f(st.d_split_o); f(st.d_query);
    f(st.d_skv_alloc); f(st.d_skv_hits);
    f(st.d_num_slots); f(st.d_slot_stride); f(st.d_slot_past_len);
    f(st.d_topk_stash_count); f(st.d_topk_stash_gen); f(st.d_topk_stash_m);
    f(st.d_repo_meta);
}

int run_rtt_bench(
    const CliArgs& args,
    Pro7GpuMailbox* mailbox,
    uint8_t* qo_cmd_host,
    uint8_t* qo_rsp_host,
    uint8_t* shm_qo_ptr,
    bool zero_copy_active,
    uint8_t* d_append_slab,
    const Pro7DeviceState* d_state_dev,
    hipStream_t stream,
    double tick_ns)
{
    std::printf("=== Day-1 PING_RTT_BENCH (S1-S6, iters=%u, warmup=%u, tick=%.3f ns) ===\n",
                args.rtt_iters, args.rtt_warmup, tick_ns);

    uint64_t seq = 1;
    uint64_t tail = 0;

    auto bench_persistent = [&](const char* label, uint32_t up_bytes, uint32_t dn_bytes,
                                bool use_zero_copy, bool bg_stress) -> RttStats {
        std::atomic<bool> stress_stop{false};
        std::thread stress_thr;
        if (bg_stress) {
            stress_thr = std::thread([&]() {
                constexpr size_t kBuf = 64ull << 20;
                std::vector<uint8_t> a(kBuf, 0x5A), b(kBuf, 0xA5);
                while (!stress_stop.load(std::memory_order_relaxed)) {
                    std::memcpy(b.data(), a.data(), kBuf);
                    std::atomic_signal_fence(std::memory_order_acq_rel);
                }
            });
        }

        const uint32_t total = args.rtt_warmup + args.rtt_iters;
        std::vector<double> rtts;
        std::vector<double> gpus;
        rtts.reserve(args.rtt_iters);
        gpus.reserve(args.rtt_iters);
        std::vector<uint8_t> host_bounce(std::max(up_bytes, dn_bytes), 0x3C);

        for (uint32_t i = 0; i < total; ++i) {
            const uint64_t t0 = now_mono_raw_ns();
            if (!use_zero_copy) {
                std::memcpy(shm_qo_ptr, host_bounce.data(), up_bytes);
                std::memcpy(qo_cmd_host, shm_qo_ptr, up_bytes);
            } else {
                std::memcpy(qo_cmd_host, host_bounce.data(), up_bytes);
            }
            Pro7CmdDesc cmd{};
            cmd.seq = seq++;
            cmd.payload_offset = 0;
            cmd.payload_bytes = up_bytes;
            cmd.layer = kLayerAll;
            cmd.opcode = static_cast<uint16_t>(Pro7Opcode::PingRttBench);
            cmd.flags = kPro7FlagEchoBytes;
            cmd.aux = i;
            cmd.ts_host_ns = t0;
            sign_cmd(cmd);

            mailbox->cmd_slots[tail & 63ull] = cmd;
            cpu_sfence();
            std::atomic_ref<uint64_t>(mailbox->gpu_cmd_tail).store(tail + 1ull, std::memory_order_release);

            while (std::atomic_ref<uint64_t>(mailbox->gpu_rsp_tail).load(std::memory_order_acquire) <= tail) {
                if (g_stop_requested.load(std::memory_order_acquire)) {
                    std::fprintf(stderr, "Interrupted while waiting for gpu_rsp_tail (iter=%u, tail=%llu)\n",
                                 i, static_cast<unsigned long long>(tail));
                    if (bg_stress) {
                        stress_stop.store(true, std::memory_order_release);
                        stress_thr.join();
                    }
                    return {};
                }
                cpu_pause();
            }
            const Pro7RspDesc rsp = mailbox->rsp_slots[tail & 63ull];
            if (!use_zero_copy) {
                std::memcpy(shm_qo_ptr, qo_rsp_host, dn_bytes);
                std::memcpy(host_bounce.data(), shm_qo_ptr, dn_bytes);
            } else {
                std::memcpy(host_bounce.data(), qo_rsp_host, dn_bytes);
            }
            const uint64_t t1 = now_mono_raw_ns();
            ++tail;

            if (i >= args.rtt_warmup) {
                rtts.push_back(static_cast<double>(t1 - t0) * 1.0e-3);
                if (rsp.t_gpu_end >= rsp.t_gpu_start) {
                    gpus.push_back(static_cast<double>(rsp.t_gpu_end - rsp.t_gpu_start) * tick_ns * 1.0e-3);
                }
            }
        }

        if (bg_stress) {
            stress_stop.store(true, std::memory_order_release);
            stress_thr.join();
        }
        const RttStats s = summarize_rtt(rtts, gpus);
        std::printf("  %-26s p50=%7.2f us  p95=%7.2f us  p99=%7.2f us  p99.9=%7.2f us  gpu_p50=%6.2f us\n",
                    label, s.p50_us, s.p95_us, s.p99_us, s.p999_us, s.gpu_p50_us);
        return s;
    };

    auto bench_non_persistent = [&](const char* label, uint32_t up_bytes, uint32_t dn_bytes) -> RttStats {
        uint8_t* d_in = nullptr;
        uint8_t* d_out = nullptr;
        uint64_t* d_ts = nullptr;
        if (hipMalloc(&d_in, up_bytes) != hipSuccess ||
            hipMalloc(&d_out, std::max(up_bytes, dn_bytes)) != hipSuccess ||
            hipMalloc(&d_ts, 2 * sizeof(uint64_t)) != hipSuccess) {
            if (d_in) (void)hipFree(d_in);
            if (d_out) (void)hipFree(d_out);
            if (d_ts) (void)hipFree(d_ts);
            return {};
        }
        std::vector<uint8_t> buf(std::max(up_bytes, dn_bytes), 0x42);
        std::vector<double> rtts, gpus;
        rtts.reserve(args.rtt_iters);
        const uint32_t total = args.rtt_warmup + args.rtt_iters;
        for (uint32_t i = 0; i < total; ++i) {
            const uint64_t t0 = now_mono_raw_ns();
            (void)hipMemcpyAsync(d_in, buf.data(), up_bytes, hipMemcpyHostToDevice, stream);
            (void)launch_pro7_ping_echo(d_in, d_out, up_bytes, d_ts, d_ts + 1, stream);
            (void)hipMemcpyAsync(buf.data(), d_out, dn_bytes, hipMemcpyDeviceToHost, stream);
            (void)hipStreamSynchronize(stream);
            const uint64_t t1 = now_mono_raw_ns();
            if (i >= args.rtt_warmup) rtts.push_back(static_cast<double>(t1 - t0) * 1.0e-3);
        }
        (void)hipFree(d_in);
        (void)hipFree(d_out);
        (void)hipFree(d_ts);
        const RttStats s = summarize_rtt(rtts, gpus);
        std::printf("  %-26s p50=%7.2f us  p95=%7.2f us  p99=%7.2f us  p99.9=%7.2f us\n",
                    label, s.p50_us, s.p95_us, s.p99_us, s.p999_us);
        return s;
    };

    // Launch persistent cooperative poller once for S1/S2/S3/S5/S6.
    if (!args.no_persistent) {
        const uint64_t idle_ticks_5ms = static_cast<uint64_t>(tick_ns > 0.0 ? (5.0e6 / tick_ns) : 125000.0);
        PRO7_HIP_CHECK(launch_pro7_persistent_poll(
            mailbox, qo_cmd_host, qo_rsp_host, d_append_slab, d_state_dev,
            Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes,
            args.dual_k8v8 ? 1u : 0u, stream, idle_ticks_5ms));

        bench_persistent("S1 64B Path-A", 64u, 64u, false, false);
        bench_persistent("S2 6400B Path-A (EP2)", 6400u, 6400u, false, false);
        bench_persistent("S3 36928/33024 Path-A", 36928u, 33024u, false, false);
        if (zero_copy_active) {
            bench_persistent("S5 6400B Path-B (0-copy)", 6400u, 6400u, true, false);
            bench_persistent("S5 36928/33024 Path-B", 36928u, 33024u, true, false);
        } else {
            std::printf("  S5 Path-B skipped (pass --zero-copy-shm to attempt hipHostRegister)\n");
        }
        const RttStats s6 = bench_persistent("S6 6400B + mem stress", 6400u, 6400u, false, true);

        // Clean shutdown of persistent kernel before S4 non-persistent launches.
        Pro7CmdDesc stop{};
        stop.seq = seq++;
        stop.layer = kLayerAll;
        stop.opcode = static_cast<uint16_t>(Pro7Opcode::Shutdown);
        sign_cmd(stop);
        mailbox->cmd_slots[tail & 63ull] = stop;
        cpu_sfence();
        std::atomic_ref<uint64_t>(mailbox->gpu_cmd_tail).store(tail + 1ull, std::memory_order_release);
        while (std::atomic_ref<uint64_t>(mailbox->gpu_rsp_tail).load(std::memory_order_acquire) <= tail) {
            if (g_stop_requested.load(std::memory_order_acquire)) break;
            cpu_pause();
        }
        PRO7_HIP_CHECK(hipStreamSynchronize(stream));

        std::printf("\nDay-1 Shortcut-EP2 Gate (RTT_crit = %.1f us @750GB/s,T_sync=8 | %.1f us @T_sync=0 | %.1f us @550GB/s):\n",
                    kRttCritM4Bx750Sync8Us, kRttCritM4Bx750Sync0Us, kRttCritM4Bx550Sync8Us);
        if (s6.p95_us <= 60.0) {
            std::printf("  VERDICT: MONSTER GO (Hybrid k_pro=96 + 4.72M DSA-KV)\n");
        } else if (s6.p95_us <= kRttCritM4Bx750Sync8Us) {
            std::printf("  VERDICT: CONDITIONAL GO (verify with real concurrent XTX MoE gather T_sync <= 8 us)\n");
        } else {
            std::printf("  VERDICT: HARD KILL Shortcut-EP2 (dedicate 100%% HBM2 to 6.20M DSA-KV)\n");
        }
    }

    bench_non_persistent("S4 6400B non-persistent", 6400u, 6400u);
    bench_non_persistent("S4 36928/33024 non-pers", 36928u, 33024u);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CliArgs args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }
    if (args.preflight_only) {
        return run_preflight_only(args);
    }
    if (args.no_persistent && !args.rtt_bench) {
        std::fprintf(stderr, "Error: --no-persistent is only supported with --rtt-bench.\n");
        return 1;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // Query device & wall-clock rate for s_memrealtime().
    int dev_count = 0;
    PRO7_HIP_CHECK(hipGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "No HIP devices visible. Check ROCR_VISIBLE_DEVICES.\n");
        return 2;
    }
    hipDeviceProp_t prop{};
    PRO7_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    int wall_khz = 100000;
    (void)hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, 0);
    const double tick_ns = (wall_khz > 0) ? (1.0e6 / static_cast<double>(wall_khz)) : 10.0;
    std::printf("megaslot-pro7-sidecar: device=%s arch=%s CUs=%d wall_clock=%d kHz (%.2f ns/tick)\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount, wall_khz, tick_ns);

    Pro7ArenaConfig acfg;
    acfg.k_pro = args.k_pro;
    acfg.dual_k8v8 = args.dual_k8v8;
    acfg.repo_slab_tokens = args.repo_slab_tokens;
    const auto layout = args.max_tokens
        ? Pro7Hbm2ArenaLayout::build(args.max_tokens, acfg)
        : Pro7Hbm2ArenaLayout::build_max_fit(acfg);
    if (!layout.ok) {
        std::fprintf(stderr, "Arena plan failed validation (max_tokens=%llu k_pro=%u repo_slab_tokens=%llu).\n",
                     static_cast<unsigned long long>(args.max_tokens), args.k_pro,
                     static_cast<unsigned long long>(args.repo_slab_tokens));
        return 2;
    }

    // Open & mlock /dev/shm region (W94-T1 P1-6: O_NOFOLLOW + S_ISREG check + unlink on close).
    ShmMapping shm;
    shm.bytes = Pro7ShmLayout::kTotalBytes;
    shm.path = args.shm_name;
    shm.fd = ::open(args.shm_name.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (shm.fd < 0) {
        std::fprintf(stderr, "Failed to open shm %s: %s\n", args.shm_name.c_str(), std::strerror(errno));
        return 2;
    }
    struct stat st_shm{};
    if (::fstat(shm.fd, &st_shm) != 0 || !S_ISREG(st_shm.st_mode)) {
        std::fprintf(stderr, "Refusing non-regular shm path %s\n", args.shm_name.c_str());
        return 2;
    }
    shm.owns_unlink = true;
    (void)::fchmod(shm.fd, 0600);
    if (::ftruncate(shm.fd, static_cast<off_t>(shm.bytes)) != 0) {
        std::fprintf(stderr, "ftruncate failed: %s\n", std::strerror(errno));
        return 2;
    }
    void* map_p = ::mmap(nullptr, shm.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, shm.fd, 0);
    if (map_p == MAP_FAILED) {
        std::fprintf(stderr, "mmap failed: %s\n", std::strerror(errno));
        return 2;
    }
    shm.ptr = static_cast<uint8_t*>(map_p);
    const MlockResult ml = mlock_region(shm.ptr, shm.bytes);
    shm.mlocked = ml.ok;
    if (!ml.ok) {
        std::fprintf(stderr, "WARNING: mlock failed (errno=%d); real-time latency may spike\n", ml.err);
    }

    std::memset(shm.ptr + Pro7ShmLayout::kHeaderOffset, 0, sizeof(Pro7ShmHeader));
    auto* hdr = new (shm.ptr + Pro7ShmLayout::kHeaderOffset) Pro7ShmHeader{};
    auto* cmd_ring = Pro7CmdRing::init_in_place(shm.ptr + Pro7ShmLayout::kCmdRingOffset, Pro7ShmLayout::kCmdRingRegion);
    auto* rsp_ring = Pro7RspRing::init_in_place(shm.ptr + Pro7ShmLayout::kRspRingOffset, Pro7ShmLayout::kRspRingRegion);
    uint8_t* shm_qo_ptr = shm.ptr + Pro7ShmLayout::kQoSlabOffset;
    uint8_t* shm_app_ptr = shm.ptr + Pro7ShmLayout::kAppendSlabOffset;
    auto env_flag_on = [](const char* name) noexcept -> bool {
        const char* v = std::getenv(name);
        return v && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
    };
    auto env_u64_or = [](const char* name, uint64_t dflt) noexcept -> uint64_t {
        uint64_t v = 0u;
        const char* s = std::getenv(name);
        return (s && parse_u64_arg(s, v)) ? v : dflt;
    };
    // W116-B: 5L Late-Mount Repo-KV Slab control-plane. Opt-in via NEFON_PRO7_REPO_KV_SLAB_5L=1 or
    // --enable-repo-kv-slab-5l (default OFF = bit-identical to c647693). It rides on Op 17..18, so
    // enabling it implies kPro7CapLiveMem; an HBM2 budget miss (E1 + Brain + slab + overlay + B=4
    // private tails > 15.500 GiB) fails closed and advertises nothing.
    const hf::nemochonk::repo_kv_slab_5l::SidecarCtl slab5l_ctl =
        hf::nemochonk::repo_kv_slab_5l::resolve_sidecar_ctl(
            args.enable_repo_kv_slab_5l || env_flag_on("NEFON_PRO7_REPO_KV_SLAB_5L"),
            env_u64_or("NEFON_PRO7_REPO_KV_SLAB_5L_TOKENS", 0u));
    const uint32_t brain_caps =
        ((args.enable_shadowhead || env_flag_on("NEFON_PRO7_SHADOW_HEAD")) ? kPro7CapShadowHead : 0u) |
        ((args.enable_fou_b4     || env_flag_on("NEFON_PRO7_FOU_B4"))      ? kPro7CapFouB4      : 0u) |
        ((args.enable_livemem    || env_flag_on("NEFON_PRO7_LIVEMEM"))     ? kPro7CapLiveMem    : 0u) |
        ((args.enable_diffcache_kv || env_flag_on("NEFON_PRO7_DIFFCACHE_KV_REFRESH")) ? kPro7CapDiffCacheKv : 0u) |
        (slab5l_ctl.advertise ? kPro7CapLiveMem : 0u) |
        (args.repo_slab_tokens != 0u ? (kPro7CapLiveMem | kPro7CapRepoSlab5L) : 0u);

    hdr->magic0 = kShmMagic0;
    hdr->magic1 = kShmMagic1;
    hdr->abi_ver = kShmAbiVer;
    const bool idle_sleep = !args.rtt_bench && env_flag_on("NEFON_PRO7_IDLE_SLEEP");
    hdr->flags = (idle_sleep ? kPro7CapIdleSleep : 0u) |
                 (args.dual_k8v8 ? kPro7FlagDualK8v8 : 0u) |
                 kPro7CapMultiSlot | kPro7CapRolmR2 | kPro7CapPrefillOffload |
                 brain_caps;
    hdr->arena_bytes = layout.aligned_total_bytes;
    hdr->max_ctx = layout.max_tokens;
    hdr->k_pro = args.k_pro;
    hdr->sidecar_pid = static_cast<uint32_t>(::getpid());
    hdr->ready_flag.store(0u, std::memory_order_relaxed);
    hdr->shutdown_flag.store(0u, std::memory_order_relaxed);

    bool zero_copy_active = false;
    if (args.zero_copy_shm && shm.mlocked) {
        const hipError_t re = hipHostRegister(shm.ptr, shm.bytes, hipHostRegisterMapped);
        if (re == hipSuccess) {
            shm.reg_host = true;
            zero_copy_active = true;
            std::printf("Path B (--zero-copy-shm): hipHostRegister succeeded.\n");
        } else {
            std::printf("Path B (--zero-copy-shm): hipHostRegister failed (%s); falling back to Path A.\n",
                        hipGetErrorString(re));
        }
    }

    // Allocate fine-grain coherent GPU mailbox + Path A bounce slabs.
    Pro7GpuMailbox* mailbox = nullptr;
    uint8_t* qo_cmd_host = nullptr;
    uint8_t* qo_rsp_host = nullptr;
    uint8_t* d_append_slab_dev = nullptr;
    uint8_t* d_append_slab_host = nullptr;
    PRO7_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&mailbox), sizeof(Pro7GpuMailbox),
                                 hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(mailbox, 0, sizeof(Pro7GpuMailbox));
    PRO7_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&qo_cmd_host), Pro7ShmLayout::kQoSlabBytes,
                                 hipHostMallocMapped | hipHostMallocCoherent));
    PRO7_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&qo_rsp_host), Pro7ShmLayout::kQoSlabBytes,
                                 hipHostMallocMapped | hipHostMallocCoherent));

    Pro7DeviceState d_state{};
    if (!alloc_device_state(d_state)) {
        std::fprintf(stderr, "Failed to allocate Pro7DeviceState workspace.\n");
        return 2;
    }
    Pro7DeviceState* d_state_dev = nullptr;
    PRO7_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_state_dev), sizeof(Pro7DeviceState)));
    PRO7_HIP_CHECK(hipMemcpy(d_state_dev, &d_state, sizeof(Pro7DeviceState), hipMemcpyHostToDevice));

    hipStream_t stream = nullptr;
    hipStream_t copy_stream = nullptr;
    int least_prio = 0, greatest_prio = 0;
    (void)hipDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    PRO7_HIP_CHECK(hipStreamCreateWithPriority(&stream, hipStreamNonBlocking, greatest_prio));
    // W94-T1 P0-1: dedicated non-blocking H2D copy stream so AppendKvChunk never deadlocks behind
    // the infinite persistent polling kernel on `stream`.
    PRO7_HIP_CHECK(hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking));

    int rc = 0;
    if (args.rtt_bench) {
        rc = run_rtt_bench(args, mailbox, qo_cmd_host, qo_rsp_host, shm_qo_ptr,
                           zero_copy_active, d_append_slab_dev, d_state_dev, stream, tick_ns);
    } else {
        // Full HBM2 static arena allocation (W94-T1 P0-4/P1-1: zero-init + 0xFF sp_index before READY).
        uint8_t* d_arena = nullptr;
        PRO7_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_arena), layout.aligned_total_bytes));
        PRO7_HIP_CHECK(hipMemset(d_arena, 0, layout.aligned_total_bytes));
        const uint64_t scores_bytes = align_up_u64(
            layout.max_tokens * uint64_t{kMaxDecodeM} * sizeof(uint32_t), kOffsetAlign);
        const uint64_t stash_bytes = align_up_u64(
            uint64_t{kMaxPro7Slots} * kDsaLayers * kMaxDecodeM * kMaxTopK * sizeof(int32_t), kOffsetAlign);
        if (scores_bytes + stash_bytes > layout.bytes_workspace) {
            std::fprintf(stderr, "DSA scores + ROLM top-K stash exceed arena workspace.\n");
            (void)hipFree(d_arena);
            return 2;
        }
        d_state.d_scores = reinterpret_cast<uint32_t*>(d_arena + layout.off_workspace);
        d_state.d_topk_stash = reinterpret_cast<int32_t*>(d_arena + layout.off_workspace + scores_bytes);
        d_state.brain_caps_mask = brain_caps;
        const uint32_t init_stride = static_cast<uint32_t>(layout.max_tokens);
        PRO7_HIP_CHECK(hipMemcpy(d_state.d_slot_stride, &init_stride, sizeof(uint32_t), hipMemcpyHostToDevice));
        for (uint32_t l = 0; l < kDsaLayers; ++l) {
            auto& lp = d_state.layers[l];
            lp.k4v2 = d_arena + layout.layer_k4v2_off(l);
            lp.idx_i4 = d_arena + layout.layer_idx_off(l);
            lp.box64_meta = reinterpret_cast<Box64Meta8*>(d_arena + layout.layer_box64_meta_off(l));
            lp.box64_minmax = d_arena + layout.layer_box64_minmax_off(l);
            lp.skv_pool = d_arena + layout.layer_skv_pool_off(l);
            lp.pin_bitmap = reinterpret_cast<uint32_t*>(d_arena + layout.layer_pin_bitmap_off(l));
            lp.sp_index = reinterpret_cast<uint32_t*>(d_arena + layout.layer_sp_index_off(l));
            lp.max_tokens = static_cast<uint32_t>(layout.max_tokens);
            lp.skv_slots = static_cast<uint32_t>(layout.skv_slots_per_layer);
            lp.sp_table_cap = static_cast<uint32_t>(layout.sp_table_cap_per_layer);
            lp.n_blocks = static_cast<uint32_t>(layout.box64_blocks_per_layer);
            if (lp.sp_index && lp.sp_table_cap > 0u) {
                PRO7_HIP_CHECK(hipMemset(lp.sp_index, 0xFF, uint64_t{lp.sp_table_cap} * sizeof(uint32_t)));
            }
        }
        if (layout.repo_slab_tokens != 0u) {
            d_state.repo_slab_tokens = static_cast<uint32_t>(layout.repo_slab_tokens);
            for (uint32_t i = 0; i < kRepoSlabLayers; ++i) {
                d_state.d_repo_kv[i] = d_arena + layout.repo_kv_off(kRepoSlabFirstQo + i);
                d_state.d_repo_idx[i] = d_arena + layout.repo_idx_off(kRepoSlabFirstQo + i);
            }
            PRO7_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_state.d_repo_meta), sizeof(Pro7RepoSlabMeta)));
            PRO7_HIP_CHECK(hipMemset(d_state.d_repo_meta, 0, sizeof(Pro7RepoSlabMeta)));
            std::printf("[pro7] repo slab: %llu tokens x 5 layers (qo 3..7) = %llu B carved from HBM2\n",
                        static_cast<unsigned long long>(layout.repo_slab_tokens),
                        static_cast<unsigned long long>(layout.bytes_repo_kv + layout.bytes_repo_idx));
        }
        // Reserve the arena first. A failed bulk allocation must leave full host capacity.
        const size_t bulk_bytes = Pro7ShmLayout::kAppendSlabBytes;
        bool registered_append = false;
        // W109 Opus P0: hipMemcpyAsync H2D is NOT contractually SDMA on ROCm CLR (HSA_ENABLE_SDMA=0,
        // GPU_FORCE_BLIT_COPY_SIZE, staging/unaligned paths can select a shader blit). A blit kernel can
        // never be scheduled behind the 60/60-CU persistent kernel and the relay's untimed
        // hipStreamSynchronize would hang (the Wave-108e deadlock class). Default = W108e coherent
        // CPU-memcpy slab for all sizes; the hybrid UC/SDMA slab is opt-in via NEFON_PRO7_HYBRID_APPEND=1.
        const char* hybrid_env = std::getenv("NEFON_PRO7_HYBRID_APPEND");
        const char* sdma_env = std::getenv("HSA_ENABLE_SDMA");
        const bool hybrid_requested = hybrid_env && hybrid_env[0] == '1' && !(sdma_env && sdma_env[0] == '0');
        if (!hybrid_requested) {
            d_append_slab_dev = nullptr;
        } else if (hipExtMallocWithFlags(reinterpret_cast<void**>(&d_append_slab_dev), bulk_bytes,
                                  hipDeviceMallocUncached) != hipSuccess) {
            d_append_slab_dev = nullptr;
            (void)hipGetLastError();
        } else if (!shm.reg_host) {
            registered_append = hipHostRegister(shm_app_ptr, bulk_bytes, hipHostRegisterDefault) == hipSuccess;
            if (!registered_append) {
                (void)hipGetLastError();
                PRO7_HIP_CHECK(hipFree(d_append_slab_dev));
                d_append_slab_dev = nullptr;
            }
        }
        const bool hybrid = d_append_slab_dev != nullptr;
        PRO7_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&d_append_slab_host),
                                     hybrid ? kSmallAppendBytes : bulk_bytes,
                                     hipHostMallocMapped | hipHostMallocCoherent));
        const char* profile = std::getenv("NEFON_PRO7_STAGE_TIMING");
        d_state.profile_decode = profile && std::strcmp(profile, "1") == 0;
        // Wave-146-B: opt-in 64 KiB OCuLink ZC_RING_PREEMPT DMA slicer (default OFF).
        const char* preempt64k_env = std::getenv("NEFON_PRO7_OCULINK_64K_PREEMPT");
        const bool oculink_64k_preempt = (preempt64k_env && std::strcmp(preempt64k_env, "1") == 0);
        hf::nemochonk::w145d::OculinkDmaConfig oculink_cfg{};
        oculink_cfg.enabled = oculink_64k_preempt;
        oculink_cfg.slice_bytes = hf::nemochonk::w145d::kOculinkSliceStarBytes; // 65,536 B
        hf::nemochonk::w145d::OculinkDmaSliceScheduler oculink_sched(oculink_cfg);
        d_state.d_append_slab_host = d_append_slab_host;
        std::printf("AppendSlab: %s%s\n",
                    hybrid ? "hybrid UC + coherent" : "coherent fallback",
                    oculink_64k_preempt ? " (oculink-64k-preempt ON)" : "");
        PRO7_HIP_CHECK(hipMemcpy(d_state_dev, &d_state, sizeof(Pro7DeviceState), hipMemcpyHostToDevice));

        auto launch = [&]() {
            const uint64_t idle_ticks_5ms = static_cast<uint64_t>(wall_khz > 0 ? wall_khz : 25000) * 5ull;
            return launch_pro7_persistent_poll(
                mailbox, qo_cmd_host, qo_rsp_host, d_append_slab_dev, d_state_dev,
                Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes,
                args.dual_k8v8 ? 1u : 0u, stream, idle_ticks_5ms);
        };
        if (!args.no_persistent) PRO7_HIP_CHECK(launch());
        hdr->ready_flag.store(1u, std::memory_order_release);
        std::printf("Sidecar READY: shm=%s max_tokens=%llu k_pro=%u (%s)\n",
                    args.shm_name.c_str(),
                    static_cast<unsigned long long>(layout.max_tokens),
                    args.k_pro, args.dual_k8v8 ? "dual-576B" : "y1-336B");

        {
            char slab5l_line[320];
            if (hf::nemochonk::repo_kv_slab_5l::format_sidecar_log_line(slab5l_ctl, slab5l_line, sizeof(slab5l_line)) > 0)
                std::fputs(slab5l_line, stdout);
        }
        hf::nemochonk::w124_idle::Relay relay;
        auto& gpu_tail = relay.submitted;
        auto& gpu_rsp_head = relay.drained;
        auto& cached_gpu_cmd_head = relay.cached_head;
        auto stop_and_join = [&]() {
            std::atomic_ref<uint32_t>(mailbox->stop_flag).store(1u, std::memory_order_release);
            // Sequence-zero stop emits no reply. Wait for ALL CTAs before
            // resetting their launch-local epoch and alternating barriers.
            if (hipStreamSynchronize(stream) != hipSuccess) return false;
            std::memset(mailbox, 0, sizeof(*mailbox));
            return hipMemsetAsync(d_state.d_epoch, 0, sizeof(uint64_t), stream) == hipSuccess &&
                   hipMemsetAsync(d_state.d_bar_cnt, 0, 2 * sizeof(uint32_t), stream) == hipSuccess &&
                   hipMemsetAsync(d_state.d_bar_gen, 0, sizeof(uint32_t), stream) == hipSuccess &&
                   hipStreamSynchronize(stream) == hipSuccess;
        };
        uint64_t decode_samples = 0;
        uint32_t relay_tier = 0;
        uint32_t prior_tier[64]{};
        uint64_t submitted_ns[64]{};
        auto drain_gpu_responses = [&]() -> bool {
            bool any = false;
            while (std::atomic_ref<uint64_t>(mailbox->gpu_rsp_tail).load(std::memory_order_acquire) > gpu_rsp_head) {
                any = true;
                const Pro7RspDesc rsp = mailbox->rsp_slots[gpu_rsp_head & 63ull];
                if (rsp.payload_bytes > 0u &&
                    rsp.payload_offset <= Pro7ShmLayout::kQoSlabBytes &&
                    rsp.payload_bytes <= Pro7ShmLayout::kQoSlabBytes - rsp.payload_offset) {
                    std::memcpy(shm_qo_ptr + rsp.payload_offset,
                                qo_rsp_host + rsp.payload_offset, rsp.payload_bytes);
                }
                while (!rsp_ring->try_push(rsp)) {
                    if (g_stop_requested.load(std::memory_order_acquire)) return any;
                    cpu_pause();
                }
                if (d_state.profile_decode && rsp.status == static_cast<uint32_t>(Pro7Status::Ok)) {
                    const auto& req = mailbox->cmd_slots[gpu_rsp_head & 63ull];
                    if (req.seq == rsp.seq && req.opcode == static_cast<uint16_t>(Pro7Opcode::DsaDecodeStep) &&
                        (++decode_samples <= 8 || decode_samples % 127 == 0)) {
                        const auto t = mailbox->decode_ticks[gpu_rsp_head & 63ull];
                        const double us = tick_ns * 1.e-3;
                        std::fprintf(stderr,
                            "[pro7] seq=%llu layer=%u M=%u past=%u active_blocks=%u relay_tier_ms=%u gpu_tier_ms=%u"
                            " relay_us=%.2f GPU us"
                            " stage=%.2f scan=%.2f select=%.2f split=%.2f combine=%.2f total=%.2f\n",
                            static_cast<unsigned long long>(req.seq), req.layer, req.n_tokens, req.past_len,
                            rsp.aux >> 16, prior_tier[gpu_rsp_head & 63ull], t.poll_tier,
                            (now_mono_raw_ns() - submitted_ns[gpu_rsp_head & 63ull]) * 1.e-3,
                            (t.staged - rsp.t_gpu_start) * us, (t.scanned - t.staged) * us,
                            (t.selected - t.scanned) * us, (t.split - t.selected) * us,
                            (rsp.t_gpu_end - t.split) * us, (rsp.t_gpu_end - rsp.t_gpu_start) * us);
                    }
                }
                ++gpu_rsp_head;
            }
            return any;
        };

        uint64_t last_active_ns = now_mono_raw_ns();
        uint32_t cur_num_slots = 1u;
        uint64_t cur_slot_stride = layout.max_tokens;
        while (!g_stop_requested.load(std::memory_order_acquire) &&
               hdr->shutdown_flag.load(std::memory_order_acquire) == 0u) {
            bool active = false;
            Pro7CmdDesc cmd{};
            if (cmd_ring->try_pop(cmd)) {
                // A successful enqueue suffices. The coherent doorbell retains
                // work until WG0 starts. Joining a running poller would hang.
                if (idle_sleep && !relay.wake([&] { return launch() == hipSuccess; })) {
                    hdr->ready_flag.store(0u, std::memory_order_release);
                    std::fprintf(stderr, "Pro VII idle relaunch failed\n");
                    return 2;
                }
                active = true;
                const auto op = static_cast<Pro7Opcode>(cmd.opcode);
                const bool dual_mismatch =
                    (op == Pro7Opcode::AppendKvChunk) &&
                    (((cmd.flags & kPro7FlagDualK8v8) != 0u) != args.dual_k8v8);
                if (dual_mismatch ||
                    !validate_cmd(cmd, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes,
                                  layout.max_tokens, cur_num_slots, cur_slot_stride, brain_caps,
                                  layout.repo_slab_tokens)) {
                    Pro7RspDesc bad{};
                    bad.seq = cmd.seq;
                    bad.layer = cmd.layer;
                    bad.status = static_cast<uint32_t>(Pro7Status::BadDesc);
                    sign_rsp(bad);
                    while (!rsp_ring->try_push(bad)) {
                        if (g_stop_requested.load(std::memory_order_acquire)) break;
                        cpu_pause();
                    }
                    if (idle_sleep) last_active_ns = now_mono_raw_ns();
                    continue;
                }
                if (op == Pro7Opcode::ConfigureSlots) {
                    const auto plan = Pro7SlotPartitionPlan::build(layout.max_tokens, cmd.n_tokens);
                    cur_num_slots = plan.num_slots;
                    cur_slot_stride = plan.slot_stride;
                }
                if (op == Pro7Opcode::DiffCacheKvRefresh) {
                    // Preserve strict response ordering with any in-flight GPU mailbox commands.
                    while (gpu_rsp_head < gpu_tail && !g_stop_requested.load(std::memory_order_acquire)) {
                        drain_gpu_responses();
                        cpu_pause();
                    }
                    const uint64_t t_start_ns = now_mono_raw_ns();
                    Pro7RspDesc rsp{};
                    rsp.seq = cmd.seq;
                    rsp.payload_offset = cmd.payload_offset;
                    rsp.payload_bytes = 0u;
                    rsp.layer = cmd.layer;
                    rsp.t_gpu_start = t_start_ns;
                    rsp.status = static_cast<uint32_t>(Pro7Status::BadDesc);

                    const uint8_t* req_ptr = shm_qo_ptr + cmd.payload_offset;
                    Pro7DiffCacheKvHdr d_hdr{};
                    std::memcpy(&d_hdr, req_ptr, sizeof(Pro7DiffCacheKvHdr));
                    const uint64_t avail_span_bytes = cmd.payload_bytes - sizeof(Pro7DiffCacheKvHdr);
                    const uint32_t max_spans_avail = static_cast<uint32_t>(
                        std::min<uint64_t>(avail_span_bytes / sizeof(Pro7DiffSpan), kDiffCacheMaxSpans));
                    const auto* spans_ptr = reinterpret_cast<const Pro7DiffSpan*>(req_ptr + sizeof(Pro7DiffCacheKvHdr));

                    if (pro7_validate_diffcache_hdr_and_spans(
                            d_hdr, spans_ptr, max_spans_avail, cmd,
                            cur_num_slots, cur_slot_stride, kK4V2RowBytes)) {
                        const uint32_t total_spans = d_hdr.num_dirty_spans + d_hdr.num_border_spans;
                        const uint64_t meta_b = diffcache_meta_bytes(total_spans);
                        uint64_t bytes_patched = 0ull;
                        bool copy_ok = true;
                        if (cmd.payload_bytes > meta_b) {
                            const bool multi_slot = (cmd.flags & kPro7FlagMultiSlot) != 0u;
                            const uint32_t raw_layer = multi_slot ? unpack_layer(cmd.layer) : cmd.layer;
                            const uint32_t layer_begin = (raw_layer < kDsaLayers) ? raw_layer : 0u;
                            const uint32_t layer_count = d_hdr.num_layers;
                            const uint64_t slot_base = uint64_t{d_hdr.slot_id} * cur_slot_stride;
                            const uint8_t* row_src = req_ptr + meta_b;
                            for (uint32_t li = 0u; li < layer_count && copy_ok; ++li) {
                                const uint32_t l = layer_begin + li;
                                if (l >= kDsaLayers || d_state.layers[l].k4v2 == nullptr) {
                                    copy_ok = false;
                                    break;
                                }
                                uint8_t* dst_base = d_state.layers[l].k4v2;
                                for (uint32_t si = 0u; si < total_spans; ++si) {
                                    const Pro7DiffSpan& sp = spans_ptr[si];
                                    const uint64_t span_bytes = uint64_t{sp.count} * kK4V2RowBytes;
                                    const uint64_t dst_off = (slot_base + uint64_t{sp.token_pos}) * kK4V2RowBytes;
                                    const hipError_t ce = hipMemcpyAsync(
                                        dst_base + dst_off, row_src, span_bytes,
                                        hipMemcpyHostToDevice, copy_stream);
                                    if (ce != hipSuccess) {
                                        copy_ok = false;
                                        break;
                                    }
                                    row_src += span_bytes;
                                    bytes_patched += span_bytes;
                                }
                            }
                            if (copy_ok && bytes_patched > 0ull) {
                                if (hipStreamSynchronize(copy_stream) != hipSuccess) {
                                    copy_ok = false;
                                }
                            }
                        }
                        if (copy_ok) {
                            rsp.status = static_cast<uint32_t>(Pro7Status::Ok);
                            rsp.aux = (total_spans << 16) | (d_hdr.total_refresh_tokens & 0xFFFFu);
                            rsp.reserved = bytes_patched;
                        } else {
                            rsp.status = static_cast<uint32_t>(Pro7Status::InternalErr);
                        }
                    }
                    rsp.t_gpu_end = now_mono_raw_ns();
                    sign_rsp(rsp);
                    while (!rsp_ring->try_push(rsp)) {
                        if (g_stop_requested.load(std::memory_order_acquire)) break;
                        cpu_pause();
                    }
                    if (idle_sleep) last_active_ns = now_mono_raw_ns();
                    continue;
                }
                // W94-T1 P1-3: enforce gpu_cmd_head backpressure with cached head (avoids 1 PCIe read/RPC).
                while ((gpu_tail - cached_gpu_cmd_head) >= 64ull) {
                    drain_gpu_responses();
                    cached_gpu_cmd_head = std::atomic_ref<uint64_t>(mailbox->gpu_cmd_head).load(std::memory_order_acquire);
                    if ((gpu_tail - cached_gpu_cmd_head) < 64ull) break;
                    if (g_stop_requested.load(std::memory_order_acquire)) break;
                    cpu_pause();
                }
                if (g_stop_requested.load(std::memory_order_acquire)) break;

                if ((op == Pro7Opcode::AppendKvChunk || is_repo_slab_append(cmd)) && cmd.payload_bytes > 0u) {
                    route_append(cmd, hybrid);
                    const auto* src = shm_app_ptr + cmd.payload_offset;
                    if (cmd.flags & kPro7FlagCoherentAppend) {
                        const auto off = append_host_offset(gpu_tail, cmd.payload_offset, hybrid);
                        std::memcpy(d_append_slab_host + off, src, cmd.payload_bytes);
                    } else if (oculink_64k_preempt) {
                        // Wave-146-B: live W145-D 64 KiB sliced DMA with atomic p0_pending preemption.
                        hipError_t slice_err = hipSuccess;
                        oculink_sched.set_p0_pending(cmd_ring->size_approx() != 0u);
                        const auto rep = oculink_sched.execute_preemptive(
                            cmd.payload_bytes,
                            hf::nemochonk::w145d::OculinkTransferKind::AppendKvChunk,
                            [&](const hf::nemochonk::w145d::OculinkDmaSlice& sl) -> bool {
                                slice_err = hipMemcpyAsync(
                                    d_append_slab_dev + cmd.payload_offset + sl.offset_bytes,
                                    src + sl.offset_bytes,
                                    sl.length_bytes,
                                    hipMemcpyHostToDevice,
                                    copy_stream);
                                if (slice_err != hipSuccess) return false;
                                slice_err = hipStreamSynchronize(copy_stream);
                                if (slice_err != hipSuccess) return false;
                                oculink_sched.set_p0_pending(cmd_ring->size_approx() != 0u);
                                return !g_stop_requested.load(std::memory_order_acquire);
                            },
                            [&]() {
                                (void)drain_gpu_responses();
                                cpu_pause();
                                if (cmd_ring->size_approx() == 0u) {
                                    oculink_sched.set_p0_pending(false);
                                }
                            });
                        if (slice_err != hipSuccess) {
                            PRO7_HIP_CHECK(slice_err);
                        } else if (!rep.completed && !g_stop_requested.load(std::memory_order_acquire)) {
                            std::fprintf(stderr, "Pro VII 64K preempt DMA incomplete (%llu/%llu B, status=%u)\n",
                                         static_cast<unsigned long long>(rep.bytes_sent),
                                         static_cast<unsigned long long>(cmd.payload_bytes),
                                         static_cast<unsigned>(rep.status));
                            return 2;
                        }
                    } else {
                        PRO7_HIP_CHECK(hipMemcpyAsync(d_append_slab_dev + cmd.payload_offset, src,
                                                     cmd.payload_bytes, hipMemcpyHostToDevice, copy_stream));
                        PRO7_HIP_CHECK(hipStreamSynchronize(copy_stream));
                    }
                } else if ((op == Pro7Opcode::DsaDecodeStep || op == Pro7Opcode::DsaPrefillChunk ||
                            op == Pro7Opcode::DsaDecodeRolmR2 || op == Pro7Opcode::DsaDecodeBatchSlots ||
                            op == Pro7Opcode::DsaDecodeSlotwise ||
                            op == Pro7Opcode::PingRttBench ||
                            op == Pro7Opcode::ShadowHeadSparse512 || op == Pro7Opcode::ShadowHeadAsyncAlarm ||
                            op == Pro7Opcode::Ttt20GroundedStep || op == Pro7Opcode::MultimodalDispatch ||
                            op == Pro7Opcode::FouB4BranchScoreAndDecide ||
                            op == Pro7Opcode::LiveMemKeyScan || op == Pro7Opcode::LiveMemSidebandLse) &&
                           cmd.payload_bytes > 0u) {
                    std::memcpy(qo_cmd_host + cmd.payload_offset,
                                shm_qo_ptr + cmd.payload_offset, cmd.payload_bytes);
                }
                if (d_state.profile_decode) {
                    prior_tier[gpu_tail & 63ull] = relay_tier;
                    submitted_ns[gpu_tail & 63ull] = now_mono_raw_ns();
                }
                mailbox->cmd_slots[gpu_tail & 63ull] = cmd;
                cpu_sfence();
                std::atomic_ref<uint64_t>(mailbox->gpu_cmd_tail).store(gpu_tail + 1ull, std::memory_order_release);
                ++gpu_tail;
                if (op == Pro7Opcode::Shutdown) {
                    // W94-T1 P1-3: flush all pending responses including Shutdown ACK before breaking!
                    while (gpu_rsp_head < gpu_tail && !g_stop_requested.load(std::memory_order_acquire)) {
                        drain_gpu_responses();
                        cpu_pause();
                    }
                    break;
                }
            }
            if (drain_gpu_responses()) active = true;
            if (active) {
                last_active_ns = now_mono_raw_ns();
                relay_tier = 0;
            } else {
                const uint64_t idle_ns = now_mono_raw_ns() - last_active_ns;
                if (idle_sleep) {
                    const unsigned us = relay.delay_us(idle_ns);
                    if (!us) {
                        cpu_pause();
                        continue;
                    }
                    auto ready = [&] {
                        return cmd_ring->size_approx() != 0 ||
                               g_stop_requested.load(std::memory_order_acquire) ||
                               hdr->shutdown_flag.load(std::memory_order_acquire) != 0;
                    };
                    if (ready()) continue;
                    if (us == 8000 && !relay.park(stop_and_join)) {
                        hdr->ready_flag.store(0u, std::memory_order_release);
                        std::fprintf(stderr, "Pro VII idle stop/reset failed\n");
                        return 2;
                    }
                    relay_tier = relay.parked ? 50 : 5;
                    hf::nemochonk::w124_idle::wait_rpc(hdr->pad_ready[0], us, ready);
                } else if (idle_ns >= 50000000ull) {
                    const timespec ts{0, 50000L}; // 50 us deep idle sleep
                    relay_tier = 50;
                    ::nanosleep(&ts, nullptr);
                } else if (idle_ns >= 5000000ull) {
                    std::this_thread::yield();
                    relay_tier = 5;
                } else {
                    cpu_pause();
                }
            }
        }

        hdr->ready_flag.store(0u, std::memory_order_release);
        std::atomic_ref<uint32_t>(mailbox->stop_flag).store(1u, std::memory_order_release);
        (void)hipStreamSynchronize(copy_stream);
        if (registered_append) (void)hipHostUnregister(shm_app_ptr);
        (void)hipStreamSynchronize(stream);
        drain_gpu_responses();
        (void)hipFree(d_arena);
    }

    (void)hipStreamDestroy(copy_stream);
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_state_dev);
    free_device_state(d_state);
    if (d_append_slab_dev) (void)hipFree(d_append_slab_dev);
    if (d_append_slab_host) (void)hipHostFree(d_append_slab_host);
    (void)hipHostFree(qo_rsp_host);
    (void)hipHostFree(qo_cmd_host);
    (void)hipHostFree(mailbox);
    shm.close();
    return rc;
}
