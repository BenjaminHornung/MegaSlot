#include "engine.hpp"
#include "tokenizer.hpp"
#include "http_server.hpp"
#include "serve_cli.hpp"
#include "inkling2_config.hpp"
#include "inkling2_chat.hpp"
#include "inkling2_dflash2.cuh"
#include "inkling2_dspark.cuh"
#include "inkling2_engine.hpp"
#include "inkling2_http_server.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_engine.hpp"
#include "qwen4exp_http_server.hpp"
#include "settings_registry.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_w151_a_aql2_async_and_shutdown.hpp"
#include "tekken_tokenizer.hpp"
#include "env_compat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <string>
#include <thread>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#else
#include <windows.h>
#endif
#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
#include <hip/hip_runtime.h>
#endif

using namespace hf;

static std::atomic<OpenAiHttpServer*> g_server{nullptr};
static std::atomic<inkling2::Inkling2HttpServer*> g_inkling2_server{nullptr};
static std::atomic<qwen4exp::Qwen4ExpHttpServer*> g_qwen4exp_server{nullptr};
static std::atomic<nemochonk::NemoChonkHttpServer*> g_nemochonk_server{nullptr};
static volatile sig_atomic_t g_signal_count = 0;
static volatile sig_atomic_t g_stop_requested = 0;
static volatile sig_atomic_t g_last_sig = SIGINT;
static void on_signal(int sig) {
    g_signal_count = g_signal_count + 1;
    g_last_sig = sig;
    g_stop_requested = 1;
    if (g_signal_count >= 2) {
        _exit(128 + sig);
    }
}

struct SignalWatcher {
    std::atomic<bool> done{false};
    std::thread th;
    SignalWatcher() {
        th = std::thread([this]() {
            bool stopped = false;
            uint64_t watchdog_ms = nemochonk::w151a::kDefaultShutdownJoinTimeoutMs +
                                   nemochonk::w151a::kWatchdogSlackMs;
            std::chrono::steady_clock::time_point stop_at{};
            while (!done.load(std::memory_order_relaxed)) {
                if (!stopped && g_stop_requested) {
                    stopped = true;
                    stop_at = std::chrono::steady_clock::now();
                    const int sig = static_cast<int>(g_last_sig);
                    const uint64_t join_ms = nemochonk::w151a::shutdown_join_timeout_ms();
                    watchdog_ms = nemochonk::w151a::compute_watchdog_deadline_ms(join_ms);
                    auto watchdog_disarmed = std::make_shared<std::atomic<bool>>(false);
                    // Wave-151-A: arm the hard SIGTERM deadline watchdog BEFORE calling blocking s->stop()
                    // so a stalled worker/GPU join can never hang SIGTERM indefinitely.
                    std::thread([watchdog_disarmed, watchdog_ms, sig]() {
                        const auto deadline = std::chrono::steady_clock::now() +
                                              std::chrono::milliseconds(watchdog_ms);
                        while (!watchdog_disarmed->load(std::memory_order_acquire)) {
                            if (std::chrono::steady_clock::now() >= deadline) {
                                std::fprintf(stderr,
                                             "[megaslot-serve] Hard SIGTERM watchdog expired (%llu ms); forcing exit.\n",
                                             static_cast<unsigned long long>(watchdog_ms));
                                std::fflush(stderr);
                                _exit(128 + sig);
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(25));
                        }
                    }).detach();
                    std::fprintf(stderr, "\n[megaslot-serve] Shutting down (signal %d, watchdog=%llu ms)...\n",
                                 sig, static_cast<unsigned long long>(watchdog_ms));
                    if (auto* s = g_server.load(std::memory_order_acquire)) s->stop();
                    if (auto* s = g_inkling2_server.load(std::memory_order_acquire)) s->stop();
                    if (auto* s = g_qwen4exp_server.load(std::memory_order_acquire)) s->stop();
                    if (auto* s = g_nemochonk_server.load(std::memory_order_acquire)) s->stop();
                    watchdog_disarmed->store(true, std::memory_order_release);
                } else if (stopped &&
                           std::chrono::steady_clock::now() - stop_at >= std::chrono::milliseconds(watchdog_ms)) {
                    std::fprintf(stderr, "[megaslot-serve] Shutdown timeout reached; forcing exit.\n");
                    _exit(128 + static_cast<int>(g_last_sig));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        });
    }
    ~SignalWatcher() {
        done.store(true, std::memory_order_relaxed);
        if (th.joinable()) th.join();
    }
};

#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
static bool env_flag_enabled(const char* name) noexcept {
    const char* v = hf::env::get(name);
    if (!v || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "yes") == 0;
}

static void rocm_wsl_gpu_wakeup(int device_id) noexcept {
    if (hf::env::get("NEFON_NO_HIP_WAKEUP") != nullptr) return;
    if (env_flag_enabled("NEFON_SKIP_WSL_FORK_WAKEUP")) {
        std::fprintf(stderr, "[megaslot-serve] Skipping WSL fork GPU wakeup (NEFON_SKIP_WSL_FORK_WAKEUP=1)\n");
        return;
    }
    if (access("/dev/dxg", F_OK) != 0) return;
    const pid_t pid = fork();
    if (pid == 0) {
        if (hipSetDevice(device_id) == hipSuccess) {
            void* p = nullptr;
            constexpr size_t kBytes = 32ULL << 20;
            if (hipMalloc(&p, kBytes) == hipSuccess && p != nullptr) {
                (void)hipMemset(p, 0, kBytes);
                (void)hipDeviceSynchronize();
                (void)hipFree(p);
            }
        }
        _exit(0);
    } else if (pid > 0) {
        int status = 0;
        (void)waitpid(pid, &status, 0);
    }
}
#endif

int main(int argc, char** argv) {
    ServeCliOptions opt;
    try {
        opt = parse_serve_cli(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    if (opt.show_version) {
        std::printf("megaslot-serve %s\n", MEGASLOT_VERSION);
        return 0;
    }
    if (opt.show_help) {
        print_serve_usage();
        return 0;
    }
    for (const auto& flag : opt.unknown_flags) {
        std::fprintf(stderr, "warning: unknown flag ignored: %s\n", flag.c_str());
    }

    // CLI overrides land in the environment first so the registry sees exactly what the
    // engine will read.
    apply_serve_cli_env(opt);

    // ---- central MEGASLOT_*/NEFON_* settings registry --------------------------------
    // Catches the three failure modes plain getenv() cannot: a typo'd flag name, a value
    // that does not parse (silently 0 for atoi()), and mutually exclusive switches.
    const settings::Report settings_report = settings::validate_env();
    if (opt.dump_settings) {
        std::fputs(settings::to_json(settings_report, /*include_registry=*/true).c_str(), stdout);
        return 0;
    }
    if (opt.preflight_doctor) {
        PreflightDoctorHostSnapshot snap = probe_preflight_host_snapshot();
        if (opt.scfg.max_context_override > 0) {
            snap.target_ctx = static_cast<uint32_t>(opt.scfg.max_context_override);
        }
        if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
            snap.vram_arena_mib = static_cast<double>(opt.ecfg.vram_arena_mib);
        }
        if (opt.dsa_kv_host == 1) {
            snap.enable_door2 = true;
        }
        int exit_code = 0;
        const std::string json = build_preflight_doctor_json(snap, &exit_code);
        std::fputs(json.c_str(), stdout);
        return exit_code;
    }
    std::fputs(settings::banner(settings_report).c_str(), stderr);
    if (!settings_report.errors.empty()) {
        std::fprintf(stderr,
                     "Error: %zu invalid MEGASLOT_*/NEFON_* setting(s) above; unset or fix them.\n",
                     settings_report.errors.size());
        return 1;
    }

    if (opt.model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required. Run with --help for usage.\n");
        return 1;
    }

    try {
        const ModelArch arch = detect_model_arch(opt.model_dir);
        if (arch == ModelArch::NemoChonk) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
            rocm_wsl_gpu_wakeup(opt.ecfg.device_id);
#endif
            nemochonk::NemoChonkEngine engine;
            nemochonk::NemoChonkInitOptions nopt;
            if constexpr (requires { nopt.device_id = opt.ecfg.device_id; }) {
                nopt.device_id = opt.ecfg.device_id;
            }
            if constexpr (requires { nopt.max_seq_len = opt.scfg.max_context_override; }) {
                if (opt.scfg.max_context_override > 0) {
                    nopt.max_seq_len = opt.scfg.max_context_override;
                }
            }
            if constexpr (requires { nopt.prefill_chunk = opt.prefill_chunk; }) {
                if (opt.prefill_chunk > 0) {
                    nopt.prefill_chunk = opt.prefill_chunk;
                }
            }
            if constexpr (requires { nopt.vram_arena_mib = opt.ecfg.vram_arena_mib; }) {
                if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
                    nopt.vram_arena_mib = opt.ecfg.vram_arena_mib;
                }
            }
            if constexpr (requires { nopt.moe_ram_gib = opt.ecfg.moe_ram_gib; }) {
                nopt.moe_ram_gib = opt.ecfg.moe_ram_gib;
            }
            if constexpr (requires { nopt.moe_tail_skip = opt.moe_tail_skip; }) {
                nopt.moe_tail_skip = opt.moe_tail_skip;
            }
            if constexpr (requires { nopt.kv_cache_mode = opt.ecfg.kv_cache_mode; }) {
                nopt.kv_cache_mode = opt.ecfg.kv_cache_mode;
            }
            if constexpr (requires { nopt.max_batch_slots = opt.ecfg.max_batch_slots; }) {
                if (opt.ecfg.max_batch_slots > 0) {
                    nopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, 4);
                }
            }
            if constexpr (requires { nopt.enable_mtp = true; }) {
                nopt.enable_mtp = opt.ecfg.load_mtp;
            }
            if constexpr (requires { nopt.enable_spec_verify = true; }) {
                nopt.enable_spec_verify = opt.ecfg.load_mtp || opt.scfg.ngram_draft;
            }
            const int nc_draft_k = (opt.ecfg.dfly2_draft_k_explicit && opt.ecfg.dfly2_draft_k > 0)
                ? std::clamp(opt.ecfg.dfly2_draft_k, 1, 6)
                : 0;
            if constexpr (requires { nopt.mtp_draft_k = nc_draft_k; }) {
                if (nc_draft_k > 0) {
                    nopt.mtp_draft_k = nc_draft_k;
                }
            }
            if constexpr (requires { nopt.verify_k_max = opt.verify_k_max; }) {
                if (opt.verify_k_max > 0) {
                    nopt.verify_k_max = opt.verify_k_max;
                }
            }
            if constexpr (requires { nopt.lora_dir = opt.ecfg.lora_dir; }) {
                nopt.lora_dir = opt.ecfg.lora_dir;
            }
            if constexpr (requires { nopt.lora_scale = opt.ecfg.lora_scale; }) {
                nopt.lora_scale = opt.ecfg.lora_scale;
            }
            if constexpr (requires { nopt.runtime_lora_spec = opt.runtime_lora_spec; }) {
                nopt.runtime_lora_spec = opt.runtime_lora_spec;
                if (nopt.runtime_lora_spec.empty()) {
                    if (const char* env_rt = hf::env::get("NEFON_NEMOCHONK_LORA_RUNTIME"); env_rt && env_rt[0] != '\0') {
                        nopt.runtime_lora_spec = env_rt;
                    }
                }
            }
            if constexpr (requires { nopt.runtime_lora_scale = opt.ecfg.lora_scale; }) {
                nopt.runtime_lora_scale = opt.ecfg.lora_scale;
            }
            if constexpr (requires { nopt.lora_slot0_spec = opt.lora_slot0_spec; }) {
                nopt.lora_slot0_spec = opt.lora_slot0_spec;
                if (nopt.lora_slot0_spec.empty()) {
                    if (const char* s0 = hf::env::get("NEFON_LORA_SLOT0"); s0 && s0[0] != '\0') {
                        nopt.lora_slot0_spec = s0;
                    }
                }
            }
            if constexpr (requires { nopt.lora_slot1_spec = opt.lora_slot1_spec; }) {
                nopt.lora_slot1_spec = opt.lora_slot1_spec;
                if (nopt.lora_slot1_spec.empty()) {
                    if (const char* s1 = hf::env::get("NEFON_LORA_SLOT1"); s1 && s1[0] != '\0') {
                        nopt.lora_slot1_spec = s1;
                    }
                }
            }
            if constexpr (requires { nopt.opdiag_slot0_spec = opt.opdiag_slot0_spec; }) {
                nopt.opdiag_slot0_spec = opt.opdiag_slot0_spec;
                if (nopt.opdiag_slot0_spec.empty()) {
                    if (const char* od0 = hf::env::get("NEFON_OPDIAG_SLOT0"); od0 && od0[0] != '\0') {
                        nopt.opdiag_slot0_spec = od0;
                    }
                }
            }
            if constexpr (requires { nopt.opdiag_slot1_spec = opt.opdiag_slot1_spec; }) {
                nopt.opdiag_slot1_spec = opt.opdiag_slot1_spec;
                if (nopt.opdiag_slot1_spec.empty()) {
                    if (const char* od1 = hf::env::get("NEFON_OPDIAG_SLOT1"); od1 && od1[0] != '\0') {
                        nopt.opdiag_slot1_spec = od1;
                    }
                }
            }
            if constexpr (requires { nopt.opdiag_slot2_spec = opt.opdiag_slot2_spec; }) {
                nopt.opdiag_slot2_spec = opt.opdiag_slot2_spec;
                if (nopt.opdiag_slot2_spec.empty()) {
                    if (const char* od2 = hf::env::get("NEFON_OPDIAG_SLOT2"); od2 && od2[0] != '\0') {
                        nopt.opdiag_slot2_spec = od2;
                    }
                }
            }
            if constexpr (requires { nopt.lora_hotpool_mib = size_t{128}; }) {
                if (const char* hp = hf::env::get("NEFON_LORA_HOTPOOL_MIB"); hp && hp[0] != '\0') {
                    char* end = nullptr;
                    const long v = std::strtol(hp, &end, 10);
                    if (end != hp && v >= 0) {
                        nopt.lora_hotpool_mib = static_cast<size_t>(std::clamp<long>(v, 0L, 1024L));
                    }
                }
            }
            if constexpr (requires { nopt.mask_reserved_992_995 = true; }) {
                if (const char* mr = hf::env::get("NEFON_MASK_RESERVED_992_995"); mr && mr[0] != '\0') {
                    const std::string s(mr);
                    nopt.mask_reserved_992_995 = !(s == "0" || s == "false" || s == "off" || s == "no");
                }
            }
            if constexpr (requires { nopt.decensor.map_path = opt.decensor_map_path; }) {
                nopt.decensor.map_path = opt.decensor_map_path;
                nopt.decensor.strength_scale = opt.decensor_strength;
                nopt.decensor.think_strength = opt.decensor_think_strength;
                nopt.decensor.answer_strength = opt.decensor_answer_strength;
                nopt.decensor.threshold_scale = opt.decensor_threshold_scale;
            }
            if constexpr (requires { nopt.hot_file = opt.hot_file; }) {
                if (!opt.hot_file.empty()) {
                    nopt.hot_file = opt.hot_file;
                }
            }
            if constexpr (requires { nopt.mslot_cache = opt.mslot_cache; }) {
                if (!opt.mslot_cache.empty()) {
                    nopt.mslot_cache = opt.mslot_cache;
                }
            }
            if constexpr (requires { nopt.dsa_kv_host = true; }) {
                if (opt.dsa_kv_host == 1) {
                    nopt.dsa_kv_host = true;
                }
            }
            if (!opt.ecfg.alloc_prefix_ring) {
                nopt.prefix_kv_budget_gb = 0.0f;
                nopt.prefix_ring_ram_mib = 0;
            } else if (opt.prefix_ring_gib_explicit) {
                if (opt.ecfg.prefix_ring_gib == 0) {
                    nopt.prefix_kv_budget_gb = 0.0f;
                    nopt.prefix_ring_ram_mib = 0;
                } else {
                    const double total_gib = static_cast<double>(opt.ecfg.prefix_ring_gib);
                    const double kv_frac = std::clamp(double(opt.ecfg.prefix_kv_pct) / 100.0, 0.50, 0.92);
                    nopt.prefix_kv_budget_gb = static_cast<float>(total_gib * kv_frac);
                    nopt.prefix_ring_ram_mib = std::max<size_t>(
                        64ULL, static_cast<size_t>(total_gib * (1.0 - kv_frac) * 1024.0));
                }
            } else {
                uint64_t host_ram_bytes = 0;
#if defined(_WIN32)
                MEMORYSTATUSEX msx{};
                msx.dwLength = sizeof(msx);
                if (GlobalMemoryStatusEx(&msx)) host_ram_bytes = static_cast<uint64_t>(msx.ullTotalPhys);
#else
                const long pages = ::sysconf(_SC_PHYS_PAGES);
                const long page_sz = ::sysconf(_SC_PAGE_SIZE);
                if (pages > 0 && page_sz > 0) {
                    host_ram_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
                }
#endif
                nopt.prefix_ring_ram_mib = host_ram_bytes >= (48ULL << 30) ? 8192 :
                                           host_ram_bytes >= (32ULL << 30) ? 3072 : 512;
                if (const char* env_st = hf::env::get("NEFON_DEFAULT_PREFIX_STATE_MIB"); env_st && *env_st) {
                    char* end = nullptr;
                    const long mib = std::strtol(env_st, &end, 10);
                    if (*end || mib < -1 || mib > 1048576) {
                        throw std::invalid_argument("Invalid NEFON_DEFAULT_PREFIX_STATE_MIB");
                    }
                    if (mib >= 0) nopt.prefix_ring_ram_mib = static_cast<size_t>(mib);
                }
                std::fprintf(stderr,
                    "[nemochonk] Default prefix state budget: %zu MiB (host RAM: %.1f GiB)\n",
                    nopt.prefix_ring_ram_mib,
                    double(host_ram_bytes) / (1024.0 * 1024.0 * 1024.0));
                std::fflush(stderr);
            }
            if (!opt.draft_vocab_file.empty()) {
                std::fprintf(stderr,
                    "[nemochonk] Warning: --draft-vocab-file '%s' is ignored by NemoChonk "
                    "(uses adaptive NEFON_NEMOCHONK_DRAFT_SHORTLIST instead).\n",
                    opt.draft_vocab_file.c_str());
                std::fflush(stderr);
            }
            if (!opt.ecfg.prefix_spill_dir.empty()) {
                nopt.prefix_disk_spill_dir = opt.ecfg.prefix_spill_dir;
                if (opt.ecfg.prefix_spill_gib > 0) {
                    nopt.prefix_disk_spill_gib = static_cast<float>(opt.ecfg.prefix_spill_gib);
                }
            }
            // Overlap CPU-only TekkenTokenizer loading with engine.init() so ~0.75 s
            // of tekken.json parsing/decoding is hidden behind GPU/IO initialization.
            nemochonk::TekkenTokenizer tok;
            const std::string tok_model_dir = opt.model_dir;
            std::future<void> tok_future = std::async(std::launch::async, [&tok, tok_model_dir]() {
                tok.load(tok_model_dir);
            });
            std::exception_ptr init_err;
            try {
                engine.init(opt.model_dir, nopt);
            } catch (...) {
                init_err = std::current_exception();
            }
            // Always join the tokenizer thread before returning/unwinding so `tok` stays alive.
            std::exception_ptr tok_err;
            try {
                tok_future.get();
            } catch (...) {
                tok_err = std::current_exception();
            }
            if (init_err) {
                std::rethrow_exception(init_err);
            }
            if (tok_err) {
                std::rethrow_exception(tok_err);
            }

            std::string session_file;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        session_file = std::string(xdg) + "/nefon/nemochonk_session.bin";
                    } else if (home && home[0] != '\0') {
                        session_file = std::string(home) + "/.cache/nefon/nemochonk_session.bin";
                    } else {
                        session_file = "/tmp/nefon_nemochonk_session.bin";
                    }
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "nemochonk-nano-95b-a7b-preview";
            }
            nemochonk::NemoChonkHttpServer server(engine, tok, opt.scfg, std::move(session_file), nc_draft_k);
            SignalWatcher sig_watch;
            g_nemochonk_server.store(&server, std::memory_order_release);
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            // Wave-120 B: zero-overhead SIGUSR1 live-deadlock stack dump. Default ON; disable with
            // NEFON_SIGUSR1_BACKTRACE=0, log path override NEFON_SIGUSR1_LOG (default
            // /tmp/megaslot_4481_sigusr1.log). "kill -USR1 <pid>" dumps the interrupted thread,
            // the main thread and every registered inference thread (see the header).
            {
                const char* en = hf::env::get("NEFON_SIGUSR1_BACKTRACE");
                const bool off = en && (std::strcmp(en, "0") == 0 || std::strcmp(en, "false") == 0 ||
                                        std::strcmp(en, "FALSE") == 0 || std::strcmp(en, "off") == 0);
                if (!off) {
                    const char* log_override = hf::env::get("NEFON_SIGUSR1_LOG");
                    if (log_override && log_override[0] == '\0') log_override = nullptr;
                    const int rc = hf::nemochonk::w120sig::install_sigusr1_handler(log_override, nullptr);
                    std::fprintf(stderr, "[megaslot-serve] SIGUSR1 backtrace handler %s (log=%s)\n",
                                 rc == 0 ? "installed" : "NOT installed",
                                 rc == 0 ? hf::nemochonk::w120sig::g_cfg.log_path : "-");
                }
            }
            server.run();
            g_nemochonk_server.store(nullptr, std::memory_order_release);
            return 0;
        }

        if (arch == ModelArch::Qwen4Exp) {
            qwen4exp::Qwen4ExpDraftModel draft_model;
            qwen4exp::Qwen4ExpDraftModel* draft_ptr = nullptr;
            if (!opt.draft_model_path.empty()) {
                const int d_max_seq = (opt.scfg.max_context_override > 0) ? opt.scfg.max_context_override : 32768;
                draft_model.init(opt.draft_model_path, d_max_seq, opt.ecfg.device_id);
                draft_ptr = &draft_model;
            }

            qwen4exp::Qwen4ExpEngine engine;
            qwen4exp::Qwen4ExpInitOptions qopt;
            qopt.device_id = opt.ecfg.device_id;
            if (opt.scfg.max_context_override > 0) {
                qopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                qopt.prefill_chunk = opt.prefill_chunk;
            }
            if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
                qopt.vram_arena_mib = opt.ecfg.vram_arena_mib;
            }
            qopt.moe_ram_gib = opt.ecfg.moe_ram_gib;
            qopt.moe_tail_skip = opt.moe_tail_skip;
            qopt.hc_quant = opt.hc_quant;
            qopt.kv_cache_mode = opt.ecfg.kv_cache_mode;
            if (opt.ecfg.max_batch_slots > 0) {
                qopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, 4);
            }
            qopt.enable_spec_verify = opt.scfg.ngram_draft || (draft_ptr != nullptr);
            qopt.enable_photon = (opt.prefill_profile == "photon" ||
                                  opt.prefill_profile == "photon-dsa" ||
                                  opt.prefill_profile == "photon-dsa-fast" ||
                                  opt.ecfg.load_photon ||
                                  opt.photon_compress > 0);
            if (opt.photon_compress > 0) {
                qopt.photon_compress = opt.photon_compress;
            }
            if (opt.photon_threshold_explicit && opt.ecfg.photon_threshold >= 512) {
                qopt.photon_min_tokens = opt.ecfg.photon_threshold;
            }
            if (opt.ecfg.photon_front_exact > 0 && opt.ecfg.photon_front_exact != 512) {
                qopt.photon_head_tokens = opt.ecfg.photon_front_exact;
            }
            engine.init(opt.model_dir, qopt);

            std::string qwen38_session_file;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    qwen38_session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        qwen38_session_file = std::string(xdg) + "/nefon/qwen38_session.bin";
                    } else if (home && home[0] != '\0') {
                        qwen38_session_file = std::string(home) + "/.cache/nefon/qwen38_session.bin";
                    } else {
                        qwen38_session_file = "/tmp/nefon_qwen38_session.bin";
                    }
                }
            }

            Qwen4Tokenizer tok;
            tok.load_from_gguf(engine.gguf());

            std::string mmproj_path = opt.mmproj_path;
            if (mmproj_path.empty() && opt.scfg.vision_enabled) {
                std::error_code mec;
                std::filesystem::path mpath(opt.model_dir);
                std::filesystem::path mdir = std::filesystem::is_directory(mpath, mec) ? mpath : mpath.parent_path();
                auto find_mmproj = [&](const std::filesystem::path& dir, bool prefer_swift) -> std::string {
                    std::string fallback;
                    if (!std::filesystem::is_directory(dir, mec)) return {};
                    for (const auto& e : std::filesystem::directory_iterator(dir, mec)) {
                        if (!e.is_regular_file(mec)) continue;
                        const std::string fn = e.path().filename().string();
                        if (fn.rfind("mmproj", 0) == 0 && fn.size() > 5 &&
                            fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                            const bool is_swift = (fn.find("Swift") != std::string::npos || fn.find("swift") != std::string::npos);
                            if (is_swift == prefer_swift) return e.path().string();
                            if (fallback.empty()) fallback = e.path().string();
                        }
                    }
                    return fallback;
                };
                const bool prefer_swift = (opt.model_dir.find("swift") != std::string::npos ||
                                           opt.model_dir.find("Swift") != std::string::npos);
                mmproj_path = find_mmproj(mdir, prefer_swift);
                if (mmproj_path.empty() && mdir.has_parent_path()) {
                    mmproj_path = find_mmproj(mdir.parent_path(), prefer_swift);
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "qwen3.8-flash-next";
            }
            const int dk = opt.ecfg.dfly2_draft_k_explicit ? opt.ecfg.dfly2_draft_k : 5;
            qwen4exp::Qwen4ExpHttpServer server(engine, tok, opt.scfg, draft_ptr, dk,
                                                std::move(qwen38_session_file), std::move(mmproj_path));
            SignalWatcher sig_watch;
            g_qwen4exp_server.store(&server, std::memory_order_release);
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_qwen4exp_server.store(nullptr, std::memory_order_release);
            return 0;
        }

        if (arch == ModelArch::Inkling2_Loop) {
            const std::string resolved_model = resolve_inkling2_model_path(opt.model_dir);
            std::string tok_dir = resolved_model;
            const bool is_gguf = (tok_dir.size() >= 5 && tok_dir.compare(tok_dir.size() - 5, 5, ".gguf") == 0);
            if (is_gguf) {
                auto slash = tok_dir.find_last_of('/');
                tok_dir = (slash == std::string::npos) ? "." : tok_dir.substr(0, slash);
            }
            inkling2::Inkling2Tokenizer tok;
            tok.load(tok_dir);

            const auto resolve_ink2_df2 = [&]() -> std::string {
                std::error_code df_ec;
                if (!opt.ecfg.dflash2_path.empty()) {
                    std::string p = opt.ecfg.dflash2_path;
                    if (std::filesystem::is_directory(p, df_ec)) p += "/dflash2.safetensors";
                    return p;
                }
                if (const char* env_df2 = hf::env::get("NEFON_INK2_DFLASH2"); env_df2 && env_df2[0] != '\0') {
                    std::string p(env_df2);
                    if (std::filesystem::is_directory(p, df_ec)) p += "/dflash2.safetensors";
                    return p;
                }
                return tok_dir + "/dflash2.safetensors";
            };
            const std::string df2_path = resolve_ink2_df2();

            inkling2::Inkling2Engine engine;
            inkling2::Inkling2EngineOptions iopt;
            iopt.device_id = opt.ecfg.device_id;
            {
                kvarn::KVarNMode kv_mode = kvarn::KVarNMode::OFF;
                (void)kvarn::parse_kvarn_mode(opt.ecfg.kv_cache_mode, kv_mode);
                if (kv_mode == kvarn::KVarNMode::OFF) {
                    if (const char* env_kv = hf::env::get("NEFON_KV_CACHE"); env_kv && env_kv[0]) {
                        (void)kvarn::parse_kvarn_mode(env_kv, kv_mode);
                    }
                }
                iopt.kvarn_mode = kv_mode;
            }
            if (opt.scfg.max_context_override > 0) {
                iopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                iopt.max_chunk_tokens = opt.prefill_chunk;
            }
            iopt.max_batch_slots = opt.ecfg.max_batch_slots;
            if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
                iopt.vram_budget_bytes = opt.ecfg.vram_arena_mib << 20;
            } else {
                // Auto-size static arena tightly so unified RAM is returned to the laptop OS.
                std::error_code ec;
                size_t weights_est = 18ULL << 30;
                if (is_gguf) {
                    const uintmax_t fsz = std::filesystem::file_size(resolved_model, ec);
                    if (!ec && fsz > 0) {
                        weights_est = std::max<size_t>(size_t(fsz * 82 / 100), 1ULL << 30);
                    }
                } else {
                    uintmax_t st_bytes = 0;
                    for (const auto& entry : std::filesystem::directory_iterator(resolved_model, ec)) {
                        if (!entry.is_regular_file(ec)) continue;
                        const std::string fn = entry.path().filename().string();
                        if (fn.size() >= 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0 &&
                            fn != "dflash2.safetensors") {
                            st_bytes += entry.file_size(ec);
                        }
                    }
                    if (st_bytes > 0) {
                        // EXL3 checkpoints expand ~12% (8-bpw attn -> BF16 + Q4 decode shadows, ring embed -> BF16)
                        weights_est = std::max<size_t>(size_t(st_bytes * 112 / 100), 1ULL << 30);
                    }
                }
                const bool bf16_kv = (hf::env::get("NEFON_INK2_BF16_KV") != nullptr &&
                                      hf::env::get("NEFON_INK2_BF16_KV")[0] == '1');
                if (bf16_kv) iopt.kvarn_mode = kvarn::KVarNMode::OFF;
                const size_t bytes_per_tok = bf16_kv ? (18ULL * 1024)
                    : (iopt.kvarn_mode == kvarn::KVarNMode::K4V2) ? (18ULL * 224)
                    : (iopt.kvarn_mode == kvarn::KVarNMode::K4V4) ? (18ULL * 288)
                    : (18ULL * 544);
                const size_t kv_est = size_t(iopt.max_seq_len) * bytes_per_tok;
                int est_batch = iopt.max_batch_slots;
                if (est_batch == 0) {
                    if (const char* env_mb = hf::env::get("NEFON_MAX_BATCH"); env_mb && env_mb[0]) {
                        est_batch = std::atoi(env_mb);
                    } else {
                        cudaDeviceProp p_est{};
                        (void)cudaGetDeviceProperties(&p_est, iopt.device_id);
                        est_batch = (p_est.integrated == 0 && !bf16_kv && iopt.kvarn_mode == kvarn::KVarNMode::OFF && iopt.max_seq_len >= 8192) ? 4 : 1;
                    }
                }
                const size_t batch_extra_est = (est_batch > 1) ? (size_t(est_batch - 1) * (48ULL << 20)) : 0;
                const size_t scratch_est = (2100ULL << 20) + batch_extra_est; // chunk scratch + SWA-512 rings + conv states + 2 snaps + batch slots
                const bool has_embedded_dspark =
                    (!is_gguf && inkling2::DSparkDrafter::has_embedded_safetensors(resolved_model));
                size_t drafter_est = 0;
                if (hf::env::get("NEFON_NO_DFLASH2") == nullptr &&
                    std::filesystem::exists(df2_path, ec)) {
                    drafter_est = 640ULL << 20;
                } else if (hf::env::get("NEFON_NO_DSPARK") == nullptr &&
                           (std::filesystem::exists(tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf", ec) ||
                            has_embedded_dspark)) {
                    drafter_est = 1280ULL << 20;
                }
                const size_t headroom = 384ULL << 20;
                const size_t total = weights_est + kv_est + scratch_est + drafter_est + headroom;
                iopt.vram_budget_bytes = (total + ((256ULL << 20) - 1)) & ~((256ULL << 20) - 1);
            }
            engine.init(resolved_model, iopt);

            inkling2::DSparkDrafter dspark;
            inkling2::DFlash2Drafter dflash2;
            inkling2::DSparkDrafter* dspark_ptr = nullptr;
            inkling2::DFlash2Drafter* dflash2_ptr = nullptr;
            cudaDeviceProp prop{};
            (void)cudaGetDeviceProperties(&prop, iopt.device_id);
            const bool is_igpu = (prop.integrated != 0);
            {
                const bool want_df2 = (hf::env::get("NEFON_NO_DFLASH2") == nullptr) &&
                                      (hf::env::get("NEFON_DSPARK") == nullptr);
                if (want_df2 && std::filesystem::exists(df2_path)) {
                    dflash2.init(df2_path, engine);
                    engine.enable_tap_capture(true);
                    engine.set_tap_callback([&dflash2](float* const taps[4], int p0, int M) {
                        dflash2.ingest_taps(taps, p0, M);
                    });
                    dflash2_ptr = &dflash2;
                } else {
                    const bool force_on  = (hf::env::get("NEFON_DSPARK") != nullptr);
                    const bool force_off = (hf::env::get("NEFON_NO_DSPARK") != nullptr);
                    const bool want_dspark = force_on || (!force_off && !is_igpu);
                    const std::string dspark_gguf = tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf";
                    const std::string dspark_path =
                        std::filesystem::exists(dspark_gguf)
                            ? dspark_gguf
                            : ((!is_gguf && inkling2::DSparkDrafter::has_embedded_safetensors(resolved_model))
                                   ? resolved_model
                                   : std::string());
                    if (want_dspark && !dspark_path.empty()) {
                        dspark.init(dspark_path, engine, iopt.max_seq_len);
                        engine.enable_tap_capture(true);
                        engine.set_tap_callback([&dspark](float* const taps[4], int p0, int M) {
                            dspark.ingest_taps(taps, p0, M);
                        });
                        dspark_ptr = &dspark;
                    }
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "inkling-2-mini";
            }
            std::string session_file;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        session_file = std::string(xdg) + "/nefon/inkling2_session.bin";
                    } else if (home && home[0] != '\0') {
                        session_file = std::string(home) + "/.cache/nefon/inkling2_session.bin";
                    } else {
                        session_file = "/tmp/nefon_inkling2_session.bin";
                    }
                }
            }
            const bool ink2_photon = (opt.prefill_profile == "photon" ||
                                      opt.prefill_profile == "photon-dsa" ||
                                      opt.prefill_profile == "photon-dsa-fast");
            inkling2::Inkling2HttpServer server(engine, tok, opt.scfg, dspark_ptr, dflash2_ptr, is_igpu, std::move(session_file), ink2_photon);
            SignalWatcher sig_watch;
            g_inkling2_server.store(&server, std::memory_order_release);
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_inkling2_server.store(nullptr, std::memory_order_release);
            return 0;
        }

        Qwen4Tokenizer tok;
        tok.load(opt.model_dir);

        HyperFoldEngine engine;
        engine.init(opt.model_dir, opt.ecfg);

        opt.scfg.model_dir = opt.model_dir;  // enables the vision tower for multimodal requests
        OpenAiHttpServer server(engine, tok, opt.scfg);
        SignalWatcher sig_watch;
        g_server.store(&server, std::memory_order_release);
#if !defined(_WIN32)
        std::signal(SIGPIPE, SIG_IGN);
#endif
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        server.run();
        g_server.store(nullptr, std::memory_order_release);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
