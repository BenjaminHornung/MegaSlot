// Standalone HIP/ROCm WSL2 pinned-memory probe for MegaSlot Block 0.
// Resolves rocm-systems#15959 vs. ~6.5 GiB WSL2 /dev/dxg pinned-RAM ceiling.
//
// Compile (WSL, 0% GPU):
//   hipcc -x hip -O2 -Wall -Wextra -std=c++17 --offload-arch=gfx1100 \
//     scripts/longctx_probes/probe_wsl2_pinned.cpp \
//     -o /tmp/megaslot_b0_test/probe_wsl2_pinned
//
// Run (ONLY after Opus sign-off — touches GPU runtime!):
//   /tmp/megaslot_b0_test/probe_wsl2_pinned
//   /tmp/megaslot_b0_test/probe_wsl2_pinned --no-kernel
//   /tmp/megaslot_b0_test/probe_wsl2_pinned --json-out /tmp/wsl2_pinned.json

#include <hip/hip_runtime.h>

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kGiB = 1ULL << 30;
constexpr uint64_t kPageSize = 4096ULL;
constexpr uint64_t kTokEmbedBytes = 864ULL * kMiB;  // Core v6 pinned tok_embeddings
constexpr double kTarget4MK4V2GiB = 8.5;
constexpr double kTarget4MTotalGiB = 9.5;
constexpr double kTarget4MExactBytes = static_cast<double>(kTokEmbedBytes) + kTarget4MK4V2GiB * static_cast<double>(kGiB);

uint64_t align_up_page(uint64_t bytes) {
    return (bytes + kPageSize - 1ULL) & ~(kPageSize - 1ULL);
}

uint64_t gib_to_bytes_aligned(double gib) {
    const double raw = gib * static_cast<double>(kGiB);
    return align_up_page(static_cast<uint64_t>(std::llround(raw)));
}

double bytes_to_gib(uint64_t bytes) {
    return static_cast<double>(bytes) / static_cast<double>(kGiB);
}

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '\"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

const char* safe_env(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}

struct MemInfo {
    uint64_t mem_total_kb = 0;
    uint64_t mem_available_kb = 0;
    uint64_t rlim_memlock_cur = 0;
    uint64_t rlim_memlock_max = 0;
    bool memlock_unlimited = false;
};

MemInfo read_system_limits() {
    MemInfo info;
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t val = 0;
    std::string unit;
    while (f >> key >> val >> unit) {
        if (key == "MemTotal:") info.mem_total_kb = val;
        else if (key == "MemAvailable:") info.mem_available_kb = val;
    }
    struct rlimit rl {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        info.rlim_memlock_cur = static_cast<uint64_t>(rl.rlim_cur);
        info.rlim_memlock_max = static_cast<uint64_t>(rl.rlim_max);
        info.memlock_unlimited = (rl.rlim_cur == RLIM_INFINITY);
    }
    return info;
}

__global__ void touch_first_last_kernel(uint64_t* base, uint64_t last_index, uint64_t xor_mask) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        base[0] ^= xor_mask;
        if (last_index > 0) {
            base[last_index] ^= xor_mask;
        }
    }
}

struct AllocAttempt {
    std::string label;
    uint64_t requested_bytes = 0;
    uint64_t cumulative_bytes = 0;
    bool host_malloc_ok = false;
    bool get_dev_ptr_ok = false;
    bool host_touch_ok = false;
    bool device_touch_attempted = false;
    bool device_touch_ok = false;
    bool ok = false;
    int hip_err_code = 0;
    std::string hip_err_name = "hipSuccess";
    std::string hip_err_str = "no error";
    std::string stage = "ok";
    int sys_errno = 0;
    double elapsed_ms = 0.0;
};

struct SlabResult {
    std::string name;
    uint64_t embed_reserved_bytes = 0;
    bool embed_ok = false;
    uint64_t slab_bytes = 0;
    uint64_t target_cumulative_bytes = 0;
    int slabs_requested = 0;
    int slabs_succeeded = 0;
    uint64_t max_slab_bytes_ok = 0;
    uint64_t max_cumulative_bytes_ok = 0;
    bool reached_exact_4m_plus_embed = false;
    bool reached_target_9_5g = false;
    std::string failure_stage;
    int failure_hip_err_code = 0;
    std::string failure_hip_err_name;
    std::string failure_hip_err_str;
    std::vector<AllocAttempt> attempts;
};

void clear_hip_error() {
    (void)hipGetLastError();
}

void record_hip_err(AllocAttempt& a, hipError_t err, const char* stage) {
    a.hip_err_code = static_cast<int>(err);
    a.hip_err_name = hipGetErrorName(err);
    a.hip_err_str = hipGetErrorString(err);
    a.stage = stage;
    a.sys_errno = errno;
    clear_hip_error();
}

bool touch_and_verify(void* host_ptr,
                      void* dev_ptr,
                      uint64_t bytes,
                      uint64_t tag,
                      bool do_kernel_touch,
                      AllocAttempt& a) {
    if (bytes < sizeof(uint64_t) * 2) {
        a.stage = "size_too_small";
        return false;
    }
    volatile uint64_t* h = static_cast<volatile uint64_t*>(host_ptr);
    const uint64_t last_idx = (bytes - kPageSize) / sizeof(uint64_t);  // start of last 4 KiB page
    const uint64_t pat_first = 0xA55A0123456789ABULL ^ tag;
    const uint64_t pat_last = 0x5AA5FEDCBA987654ULL ^ tag;
    const uint64_t xor_mask = 0x0F0F0F0F0F0F0F0FULL;

    // Host write + readback on first and last page (catches >4 GiB backing faults).
    h[0] = pat_first;
    h[last_idx] = pat_last;
    if (h[0] != pat_first || h[last_idx] != pat_last) {
        a.stage = "host_touch_mismatch";
        return false;
    }
    a.host_touch_ok = true;

    if (!do_kernel_touch) {
        return true;
    }

    a.device_touch_attempted = true;
    clear_hip_error();
    hipLaunchKernelGGL(
        touch_first_last_kernel,
        dim3(1),
        dim3(1),
        0,
        0,
        static_cast<uint64_t*>(dev_ptr),
        last_idx,
        xor_mask);
    hipError_t launch_err = hipGetLastError();
    if (launch_err != hipSuccess) {
        record_hip_err(a, launch_err, "device_touch_launch");
        return false;
    }
    hipError_t sync_err = hipDeviceSynchronize();
    if (sync_err != hipSuccess) {
        record_hip_err(a, sync_err, "device_touch_sync");
        return false;
    }
    const uint64_t exp_first = pat_first ^ xor_mask;
    const uint64_t exp_last = pat_last ^ xor_mask;
    if (h[0] != exp_first || h[last_idx] != exp_last) {
        a.stage = "device_touch_mismatch";
        return false;
    }
    a.device_touch_ok = true;
    return true;
}

AllocAttempt try_alloc_one(const std::string& label,
                           uint64_t bytes,
                           uint64_t cumulative_after,
                           uint64_t tag,
                           bool do_kernel_touch,
                           void** out_host_ptr,
                           void** out_dev_ptr) {
    AllocAttempt a;
    a.label = label;
    a.requested_bytes = bytes;
    a.cumulative_bytes = cumulative_after;

    const auto t0 = std::chrono::steady_clock::now();
    errno = 0;
    clear_hip_error();

    void* hptr = nullptr;
    hipError_t err = hipHostMalloc(&hptr, static_cast<size_t>(bytes), hipHostMallocMapped);
    if (err != hipSuccess || hptr == nullptr) {
        if (err == hipSuccess) err = hipErrorOutOfMemory;
        record_hip_err(a, err, "hipHostMalloc");
        a.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return a;
    }
    a.host_malloc_ok = true;

    void* dptr = nullptr;
    err = hipHostGetDevicePointer(&dptr, hptr, 0);
    if (err != hipSuccess || dptr == nullptr) {
        if (err == hipSuccess) err = hipErrorInvalidDevicePointer;
        record_hip_err(a, err, "hipHostGetDevicePointer");
        (void)hipHostFree(hptr);
        clear_hip_error();
        a.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return a;
    }
    a.get_dev_ptr_ok = true;

    if (!touch_and_verify(hptr, dptr, bytes, tag, do_kernel_touch, a)) {
        (void)hipHostFree(hptr);
        clear_hip_error();
        a.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return a;
    }

    a.ok = true;
    a.stage = "ok";
    *out_host_ptr = hptr;
    *out_dev_ptr = dptr;
    a.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return a;
}

void log_attempt(const AllocAttempt& a) {
    std::fprintf(stderr,
                 "[probe] %-28s req=%.3f GiB cum=%.3f GiB %s (stage=%s err=%d:%s %.1f ms)\n",
                 a.label.c_str(),
                 bytes_to_gib(a.requested_bytes),
                 bytes_to_gib(a.cumulative_bytes),
                 a.ok ? "PASS" : "FAIL",
                 a.stage.c_str(),
                 a.hip_err_code,
                 a.hip_err_name.c_str(),
                 a.elapsed_ms);
}

SlabResult run_slab_phase(const std::string& name,
                          uint64_t embed_bytes,
                          uint64_t slab_bytes,
                          uint64_t target_cumulative_bytes,
                          bool do_kernel_touch) {
    SlabResult r;
    r.name = name;
    r.embed_reserved_bytes = embed_bytes;
    r.slab_bytes = slab_bytes;
    r.target_cumulative_bytes = target_cumulative_bytes;

    std::vector<void*> held_ptrs;
    uint64_t cum = 0;

    // Step 1: Simulate resident pinned tok_embeddings (864 MiB).
    if (embed_bytes > 0) {
        void* hptr = nullptr;
        void* dptr = nullptr;
        AllocAttempt a = try_alloc_one(
            name + "_tok_embed_864MiB",
            embed_bytes,
            embed_bytes,
            0xE3B0ULL,
            do_kernel_touch,
            &hptr,
            &dptr);
        log_attempt(a);
        r.attempts.push_back(a);
        if (!a.ok) {
            r.embed_ok = false;
            r.failure_stage = a.stage;
            r.failure_hip_err_code = a.hip_err_code;
            r.failure_hip_err_name = a.hip_err_name;
            r.failure_hip_err_str = a.hip_err_str;
            return r;
        }
        r.embed_ok = true;
        held_ptrs.push_back(hptr);
        cum += embed_bytes;
        r.max_cumulative_bytes_ok = cum;
    } else {
        r.embed_ok = true;
    }

    // Step 2: Allocate slabs until cumulative >= target_cumulative_bytes.
    const uint64_t remaining = (target_cumulative_bytes > cum) ? (target_cumulative_bytes - cum) : 0;
    const int n_slabs = static_cast<int>((remaining + slab_bytes - 1ULL) / slab_bytes);
    r.slabs_requested = n_slabs;

    for (int i = 0; i < n_slabs; ++i) {
        void* hptr = nullptr;
        void* dptr = nullptr;
        const uint64_t next_cum = cum + slab_bytes;
        std::ostringstream lbl;
        lbl << name << "_slab_" << std::setw(2) << std::setfill('0') << i;
        AllocAttempt a = try_alloc_one(
            lbl.str(),
            slab_bytes,
            next_cum,
            0x1000ULL + static_cast<uint64_t>(i),
            do_kernel_touch,
            &hptr,
            &dptr);
        log_attempt(a);
        r.attempts.push_back(a);
        if (!a.ok) {
            r.failure_stage = a.stage;
            r.failure_hip_err_code = a.hip_err_code;
            r.failure_hip_err_name = a.hip_err_name;
            r.failure_hip_err_str = a.hip_err_str;
            break;
        }
        held_ptrs.push_back(hptr);
        cum = next_cum;
        r.slabs_succeeded += 1;
        r.max_slab_bytes_ok += slab_bytes;
        r.max_cumulative_bytes_ok = cum;
    }

    r.reached_exact_4m_plus_embed =
        (static_cast<double>(r.max_cumulative_bytes_ok) >= kTarget4MExactBytes);
    r.reached_target_9_5g = (r.max_cumulative_bytes_ok >= target_cumulative_bytes);

    for (void* p : held_ptrs) {
        (void)hipHostFree(p);
    }
    clear_hip_error();
    return r;
}

void write_attempt_json(std::ostream& os, const AllocAttempt& a, int indent) {
    std::string sp(indent, ' ');
    std::string sp2(indent + 2, ' ');
    os << sp << "{\n"
       << sp2 << "\"label\": \"" << json_escape(a.label) << "\",\n"
       << sp2 << "\"requested_bytes\": " << a.requested_bytes << ",\n"
       << sp2 << "\"requested_gib\": " << std::fixed << std::setprecision(4) << bytes_to_gib(a.requested_bytes) << ",\n"
       << sp2 << "\"cumulative_bytes\": " << a.cumulative_bytes << ",\n"
       << sp2 << "\"cumulative_gib\": " << bytes_to_gib(a.cumulative_bytes) << ",\n"
       << sp2 << "\"host_malloc_ok\": " << (a.host_malloc_ok ? "true" : "false") << ",\n"
       << sp2 << "\"get_dev_ptr_ok\": " << (a.get_dev_ptr_ok ? "true" : "false") << ",\n"
       << sp2 << "\"host_touch_ok\": " << (a.host_touch_ok ? "true" : "false") << ",\n"
       << sp2 << "\"device_touch_attempted\": " << (a.device_touch_attempted ? "true" : "false") << ",\n"
       << sp2 << "\"device_touch_ok\": " << (a.device_touch_ok ? "true" : "false") << ",\n"
       << sp2 << "\"ok\": " << (a.ok ? "true" : "false") << ",\n"
       << sp2 << "\"stage\": \"" << json_escape(a.stage) << "\",\n"
       << sp2 << "\"hip_error_code\": " << a.hip_err_code << ",\n"
       << sp2 << "\"hip_error_name\": \"" << json_escape(a.hip_err_name) << "\",\n"
       << sp2 << "\"hip_error_string\": \"" << json_escape(a.hip_err_str) << "\",\n"
       << sp2 << "\"errno\": " << a.sys_errno << ",\n"
       << sp2 << "\"elapsed_ms\": " << std::setprecision(2) << a.elapsed_ms << "\n"
       << sp << "}";
}

void write_slab_json(std::ostream& os, const SlabResult& r, int indent) {
    std::string sp(indent, ' ');
    std::string sp2(indent + 2, ' ');
    os << sp << "{\n"
       << sp2 << "\"name\": \"" << json_escape(r.name) << "\",\n"
       << sp2 << "\"embed_reserved_bytes\": " << r.embed_reserved_bytes << ",\n"
       << sp2 << "\"embed_reserved_gib\": " << std::fixed << std::setprecision(4) << bytes_to_gib(r.embed_reserved_bytes) << ",\n"
       << sp2 << "\"embed_ok\": " << (r.embed_ok ? "true" : "false") << ",\n"
       << sp2 << "\"slab_bytes\": " << r.slab_bytes << ",\n"
       << sp2 << "\"slab_mib\": " << (r.slab_bytes / kMiB) << ",\n"
       << sp2 << "\"target_cumulative_gib\": " << bytes_to_gib(r.target_cumulative_bytes) << ",\n"
       << sp2 << "\"slabs_requested\": " << r.slabs_requested << ",\n"
       << sp2 << "\"slabs_succeeded\": " << r.slabs_succeeded << ",\n"
       << sp2 << "\"max_slab_gib_ok\": " << bytes_to_gib(r.max_slab_bytes_ok) << ",\n"
       << sp2 << "\"max_cumulative_gib_ok\": " << bytes_to_gib(r.max_cumulative_bytes_ok) << ",\n"
       << sp2 << "\"reached_exact_4m_plus_embed\": " << (r.reached_exact_4m_plus_embed ? "true" : "false") << ",\n"
       << sp2 << "\"reached_target_9_5g\": " << (r.reached_target_9_5g ? "true" : "false") << ",\n"
       << sp2 << "\"failure_stage\": \"" << json_escape(r.failure_stage) << "\",\n"
       << sp2 << "\"failure_hip_error_code\": " << r.failure_hip_err_code << ",\n"
       << sp2 << "\"failure_hip_error_name\": \"" << json_escape(r.failure_hip_err_name) << "\",\n"
       << sp2 << "\"failure_hip_error_string\": \"" << json_escape(r.failure_hip_err_str) << "\",\n"
       << sp2 << "\"attempts\": [\n";
    for (size_t i = 0; i < r.attempts.size(); ++i) {
        write_attempt_json(os, r.attempts[i], indent + 4);
        if (i + 1 < r.attempts.size()) os << ",";
        os << "\n";
    }
    os << sp2 << "]\n"
       << sp << "}";
}

struct Options {
    int device_id = 0;
    bool do_kernel_touch = true;
    std::string json_out;
};

bool parse_args(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--no-kernel") {
            opt.do_kernel_touch = false;
        } else if (arg == "--device" && i + 1 < argc) {
            opt.device_id = std::atoi(argv[++i]);
        } else if (arg == "--json-out" && i + 1 < argc) {
            opt.json_out = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: probe_wsl2_pinned [--device N] [--no-kernel] [--json-out PATH]\n";
            return false;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 2;
    }

    const MemInfo sys = read_system_limits();

    int runtime_version = 0;
    int driver_version = 0;
    (void)hipRuntimeGetVersion(&runtime_version);
    (void)hipDriverGetVersion(&driver_version);

    int device_count = 0;
    hipError_t dev_count_err = hipGetDeviceCount(&device_count);
    clear_hip_error();

    std::ostringstream json;
    if (dev_count_err != hipSuccess || device_count <= 0) {
        json << "{\n"
             << "  \"verdict\": \"NO_HIP_DEVICE\",\n"
             << "  \"hip_device_count\": " << device_count << ",\n"
             << "  \"hip_error_code\": " << static_cast<int>(dev_count_err) << ",\n"
             << "  \"hip_error_name\": \"" << json_escape(hipGetErrorName(dev_count_err)) << "\",\n"
             << "  \"hip_error_string\": \"" << json_escape(hipGetErrorString(dev_count_err)) << "\",\n"
             << "  \"hip_runtime_version\": " << runtime_version << ",\n"
             << "  \"hip_driver_version\": " << driver_version << "\n"
             << "}\n";
        std::cout << json.str();
        return 1;
    }

    if (opt.device_id < 0 || opt.device_id >= device_count) {
        std::cerr << "Invalid --device " << opt.device_id << " (device_count=" << device_count << ")\n";
        return 2;
    }

    hipError_t set_dev_err = hipSetDevice(opt.device_id);
    if (set_dev_err != hipSuccess) {
        std::cerr << "hipSetDevice failed: " << hipGetErrorName(set_dev_err)
                  << " (" << hipGetErrorString(set_dev_err) << ")\n";
        return 1;
    }

    hipDeviceProp_t prop {};
    (void)hipGetDeviceProperties(&prop, opt.device_id);
    size_t vram_free = 0, vram_total = 0;
    (void)hipMemGetInfo(&vram_free, &vram_total);
    clear_hip_error();

    std::fprintf(stderr,
                 "[probe] Device %d/%d: %s | gcnArch=%s | canMapHostMemory=%d | integrated=%d | VRAM=%.2f GiB (free %.2f GiB)\n",
                 opt.device_id,
                 device_count,
                 prop.name,
                 prop.gcnArchName,
                 prop.canMapHostMemory,
                 prop.integrated,
                 bytes_to_gib(vram_total),
                 bytes_to_gib(vram_free));

    // Phase 1: Single monolithic allocations.
    const std::vector<std::pair<std::string, uint64_t>> mono_cases = {
        {"mono_1.00GiB", gib_to_bytes_aligned(1.0)},
        {"mono_2.15GiB_1M_K4V2", gib_to_bytes_aligned(2.15)},
        {"mono_6.50GiB_cap_check", gib_to_bytes_aligned(6.5)},
        {"mono_8.50GiB_4M_K4V2", gib_to_bytes_aligned(kTarget4MK4V2GiB)},
        {"mono_9.50GiB_4M_plus_embed", gib_to_bytes_aligned(kTarget4MTotalGiB)},
    };

    std::vector<AllocAttempt> mono_results;
    uint64_t max_mono_bytes = 0;
    bool mono_8_5g_ok = false;
    bool mono_9_5g_ok = false;

    for (size_t i = 0; i < mono_cases.size(); ++i) {
        const auto& [label, bytes] = mono_cases[i];
        void* hptr = nullptr;
        void* dptr = nullptr;
        AllocAttempt a = try_alloc_one(
            label,
            bytes,
            bytes,
            0x2000ULL + static_cast<uint64_t>(i),
            opt.do_kernel_touch,
            &hptr,
            &dptr);
        log_attempt(a);
        mono_results.push_back(a);
        if (a.ok) {
            max_mono_bytes = std::max(max_mono_bytes, bytes);
            if (label == "mono_8.50GiB_4M_K4V2") mono_8_5g_ok = true;
            if (label == "mono_9.50GiB_4M_plus_embed") mono_9_5g_ok = true;
            (void)hipHostFree(hptr);
            clear_hip_error();
        }
    }

    // Phase 1b: Monolithic 8.5 GiB K4V2 while 864 MiB pinned tok_embeddings is resident.
    AllocAttempt embed_plus_mono_attempt;
    bool embed_plus_mono_8_5g_ok = false;
    {
        void* emb_h = nullptr;
        void* emb_d = nullptr;
        AllocAttempt emb = try_alloc_one(
            "embed_864MiB_resident",
            kTokEmbedBytes,
            kTokEmbedBytes,
            0x3000ULL,
            opt.do_kernel_touch,
            &emb_h,
            &emb_d);
        log_attempt(emb);
        if (emb.ok) {
            void* kv_h = nullptr;
            void* kv_d = nullptr;
            const uint64_t kv_bytes = gib_to_bytes_aligned(kTarget4MK4V2GiB);
            embed_plus_mono_attempt = try_alloc_one(
                "embed_plus_mono_8.50GiB",
                kv_bytes,
                kTokEmbedBytes + kv_bytes,
                0x3001ULL,
                opt.do_kernel_touch,
                &kv_h,
                &kv_d);
            log_attempt(embed_plus_mono_attempt);
            if (embed_plus_mono_attempt.ok) {
                embed_plus_mono_8_5g_ok = true;
                (void)hipHostFree(kv_h);
            }
            (void)hipHostFree(emb_h);
            clear_hip_error();
        } else {
            embed_plus_mono_attempt = emb;
        }
    }

    // Phase 2: Slabbed allocations up to 9.5 GiB cumulative WITH 864 MiB tok_embeddings resident first.
    const uint64_t target_9_5g = gib_to_bytes_aligned(kTarget4MTotalGiB);
    SlabResult slab_512 = run_slab_phase(
        "slab512_with_embed", kTokEmbedBytes, 512ULL * kMiB, target_9_5g, opt.do_kernel_touch);
    SlabResult slab_256 = run_slab_phase(
        "slab256_with_embed", kTokEmbedBytes, 256ULL * kMiB, target_9_5g, opt.do_kernel_touch);

    // Overall pinned ceiling & verdict.
    uint64_t max_cumulative_bytes = max_mono_bytes;
    if (embed_plus_mono_attempt.ok) {
        max_cumulative_bytes = std::max(max_cumulative_bytes, embed_plus_mono_attempt.cumulative_bytes);
    }
    max_cumulative_bytes = std::max(max_cumulative_bytes, slab_512.max_cumulative_bytes_ok);
    max_cumulative_bytes = std::max(max_cumulative_bytes, slab_256.max_cumulative_bytes_ok);

    const bool zero_copy_4m_ok =
        mono_9_5g_ok || embed_plus_mono_8_5g_ok ||
        slab_512.reached_exact_4m_plus_embed || slab_256.reached_exact_4m_plus_embed;

    std::string recommended_mode = "pageable_bounce_ring";
    if (mono_9_5g_ok || embed_plus_mono_8_5g_ok) {
        recommended_mode = "monolithic";
    } else if (slab_512.reached_exact_4m_plus_embed) {
        recommended_mode = "slab_512mib";
    } else if (slab_256.reached_exact_4m_plus_embed) {
        recommended_mode = "slab_256mib";
    }

    const std::string verdict = zero_copy_4m_ok ? "ZERO_COPY_4M_OK" : "NEED_PAGEABLE_BOUNCE_RING";

    json << "{\n"
         << "  \"verdict\": \"" << verdict << "\",\n"
         << "  \"recommended_mode\": \"" << recommended_mode << "\",\n"
         << "  \"max_monolithic_gib\": " << std::fixed << std::setprecision(4) << bytes_to_gib(max_mono_bytes) << ",\n"
         << "  \"max_cumulative_pinned_gib\": " << bytes_to_gib(max_cumulative_bytes) << ",\n"
         << "  \"target_4m_k4v2_gib\": " << kTarget4MK4V2GiB << ",\n"
         << "  \"target_tok_embed_gib\": " << bytes_to_gib(kTokEmbedBytes) << ",\n"
         << "  \"target_4m_plus_embed_exact_gib\": " << (kTarget4MExactBytes / static_cast<double>(kGiB)) << ",\n"
         << "  \"target_cumulative_gib\": " << kTarget4MTotalGiB << ",\n"
         << "  \"mono_8_5g_ok\": " << (mono_8_5g_ok ? "true" : "false") << ",\n"
         << "  \"mono_9_5g_ok\": " << (mono_9_5g_ok ? "true" : "false") << ",\n"
         << "  \"embed_plus_mono_8_5g_ok\": " << (embed_plus_mono_8_5g_ok ? "true" : "false") << ",\n"
         << "  \"slab_512m_4m_ok\": " << (slab_512.reached_exact_4m_plus_embed ? "true" : "false") << ",\n"
         << "  \"slab_256m_4m_ok\": " << (slab_256.reached_exact_4m_plus_embed ? "true" : "false") << ",\n"
         << "  \"device_touch_enabled\": " << (opt.do_kernel_touch ? "true" : "false") << ",\n"
         << "  \"environment\": {\n"
         << "    \"hip_runtime_version\": " << runtime_version << ",\n"
         << "    \"hip_driver_version\": " << driver_version << ",\n"
         << "    \"HIP_VISIBLE_DEVICES\": \"" << json_escape(safe_env("HIP_VISIBLE_DEVICES")) << "\",\n"
         << "    \"ROCR_VISIBLE_DEVICES\": \"" << json_escape(safe_env("ROCR_VISIBLE_DEVICES")) << "\",\n"
         << "    \"mem_total_gib\": " << std::setprecision(2) << (static_cast<double>(sys.mem_total_kb) / (1024.0 * 1024.0)) << ",\n"
         << "    \"mem_available_gib\": " << (static_cast<double>(sys.mem_available_kb) / (1024.0 * 1024.0)) << ",\n"
         << "    \"rlim_memlock_unlimited\": " << (sys.memlock_unlimited ? "true" : "false") << ",\n"
         << "    \"rlim_memlock_cur_bytes\": " << sys.rlim_memlock_cur << "\n"
         << "  },\n"
         << "  \"device\": {\n"
         << "    \"index\": " << opt.device_id << ",\n"
         << "    \"count\": " << device_count << ",\n"
         << "    \"name\": \"" << json_escape(prop.name) << "\",\n"
         << "    \"gcn_arch_name\": \"" << json_escape(prop.gcnArchName) << "\",\n"
         << "    \"pci_bus_id\": " << prop.pciBusID << ",\n"
         << "    \"can_map_host_memory\": " << (prop.canMapHostMemory ? "true" : "false") << ",\n"
         << "    \"integrated\": " << (prop.integrated ? "true" : "false") << ",\n"
         << "    \"vram_total_gib\": " << std::setprecision(3) << bytes_to_gib(vram_total) << ",\n"
         << "    \"vram_free_gib\": " << bytes_to_gib(vram_free) << "\n"
         << "  },\n"
         << "  \"monolithic\": [\n";
    for (size_t i = 0; i < mono_results.size(); ++i) {
        write_attempt_json(json, mono_results[i], 4);
        if (i + 1 < mono_results.size()) json << ",";
        json << "\n";
    }
    json << "  ],\n"
         << "  \"embed_plus_monolithic_8_5g\": ";
    write_attempt_json(json, embed_plus_mono_attempt, 2);
    json << ",\n"
         << "  \"slab_phases\": [\n";
    write_slab_json(json, slab_512, 4);
    json << ",\n";
    write_slab_json(json, slab_256, 4);
    json << "\n  ]\n"
         << "}\n";

    const std::string out = json.str();
    if (!opt.json_out.empty()) {
        std::ofstream ofs(opt.json_out);
        if (ofs) {
            ofs << out;
        } else {
            std::cerr << "WARNING: failed to write --json-out " << opt.json_out << "\n";
        }
    }
    std::cout << out;
    std::fprintf(stderr,
                 "[probe] VERDICT: %s | mode=%s | max_mono=%.3f GiB | max_cum=%.3f GiB\n",
                 verdict.c_str(),
                 recommended_mode.c_str(),
                 bytes_to_gib(max_mono_bytes),
                 bytes_to_gib(max_cumulative_bytes));
    return 0;
}
