#pragma once

// ============================================================================
// Wave-120 Track B: zero-overhead SIGUSR1 live-deadlock stack-dump handler
//
// Pure C++20 header (no HIP/CUDA), POSIX/Linux implementation with a no-op
// shim elsewhere. Shared by nefon/csrc/server/main_serve.cpp (install),
// nemochonk_http_server.cpp (compute-worker registration), web_ui.hpp
// (request telemetry mirrors), nemochonk_pro7_ipc_client.hpp (in-flight RPC
// opcode) and the CPU ASan+UBSan test test_w120_b_prefix_skip_http_and_diag_cpu.cpp.
//
// [M] Motivation: a live P0 on :4481 (rid=48, 188.9K ctx, effort=max,
// output_tokens=2, TID 432521 spinning at 100% user CPU with 0 syscalls while
// XTX sat at 0%) could not be inspected: no gdb on the host and
// yama/ptrace_scope=1 forbade attaching. A signal handler that unwinds the
// spinning thread from inside the process needs neither.
//
// Signal flow
//   kill -USR1 <pid>  -> on_sigusr1() on the kernel-chosen thread (Linux prefers
//                        the main thread): dumps THAT thread's stack, a lock-free
//                        snapshot of the diagnostic state, then re-signals the
//                        main thread and every registered compute worker with
//                        SIGUSR2 (via SYS_tgkill, never pthread_kill).
//   SIGUSR2           -> on_sigusr2() on the targeted thread dumps ITS stack.
// Both handlers only use async-signal-safe primitives: backtrace(),
// backtrace_symbols_fd(), open/write/close, clock_gettime, getpid and raw
// syscalls. No malloc, no locks, no iostream, no snprintf (own formatters).
//
// Overhead when idle: each probe is ONE relaxed atomic load of `installed`
// (false by default). The handler itself costs nothing until a signal arrives.
// ============================================================================

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>

#if defined(__linux__)
  #include <dlfcn.h>
  #include <elf.h>
  #include <execinfo.h>
  #include <cstdio>
  #include <fcntl.h>
  #include <pthread.h>
  #include <signal.h>
  #include <time.h>
  #include <unistd.h>
  #include <sys/stat.h>
  #include <sys/syscall.h>
  #define NEMOCHONK_W120_SIG_IMPL 1
#else
  #define NEMOCHONK_W120_SIG_IMPL 0
#endif
namespace hf {
namespace nemochonk {
namespace w120sig {
#if !NEMOCHONK_W120_SIG_IMPL
using pthread_t = void*; // placeholder so the shim's signatures compile where pthread.h is absent
#endif


inline constexpr int      kMaxWorkers      = 8;
inline constexpr int      kMaxFrames       = 128;
inline constexpr uint64_t kNsPerMs         = 1000000ull;
inline constexpr const char* kDefaultLogPath = "/tmp/megaslot_4481_sigusr1.log";

// Phase ids mirror web_ui.hpp LiveTelemetry (0 idle, 1 prefill, 2 decode).
inline constexpr int32_t kPhaseIdle    = 0;
inline constexpr int32_t kPhasePrefill = 1;
inline constexpr int32_t kPhaseDecode  = 2;

struct alignas(64) WorkerSlot {
    std::atomic<int32_t>  tid{0};            // kernel TID; 0 = free slot
    std::atomic<uint64_t> req_id{0};
    std::atomic<int32_t>  phase{kPhaseIdle};
    std::atomic<uint32_t> prompt_tokens{0};
    std::atomic<uint32_t> output_tokens{0};
    std::atomic<uint64_t> since_ns{0};       // steady_clock ns at registration
};

// Zero-initialized (constant-initialized) process-wide diagnostic state.
struct DiagState {
    std::atomic<bool>     installed{false};
    std::atomic<uint32_t> pro7_inflight_op{0};       // Pro7Opcode (1 Append, 2 Decode, 4 ResetSeq, ...) or 0
    std::atomic<uint64_t> pro7_inflight_since_ns{0};
    std::atomic<uint64_t> pro7_rpc_seq{0};           // completed RPCs (monotonic progress indicator)
    WorkerSlot            worker[static_cast<size_t>(kMaxWorkers)];
};

inline DiagState g_diag; // .bss, no dynamic initialization

inline DiagState& diag() noexcept { return g_diag; }

inline uint64_t steady_ns() noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
#else
    return 0;
#endif
}

inline int32_t current_tid() noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    return static_cast<int32_t>(syscall(SYS_gettid));
#else
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// Probes (engine / HTTP thread). Zero overhead until install_sigusr1_handler().
// ---------------------------------------------------------------------------
inline void set_pro7_inflight_op(uint32_t opcode) noexcept {
    if (!g_diag.installed.load(std::memory_order_relaxed)) return;
    if (opcode != 0) {
        g_diag.pro7_inflight_since_ns.store(steady_ns(), std::memory_order_relaxed);
        g_diag.pro7_inflight_op.store(opcode, std::memory_order_relaxed);
    } else {
        g_diag.pro7_inflight_op.store(0, std::memory_order_relaxed);
        g_diag.pro7_rpc_seq.fetch_add(1, std::memory_order_relaxed);
    }
}

// Scoped in-flight marker for a Pro VII RPC.
class Pro7InflightGuard {
public:
    explicit Pro7InflightGuard(uint32_t opcode) noexcept { set_pro7_inflight_op(opcode); }
    ~Pro7InflightGuard() { set_pro7_inflight_op(0); }
    Pro7InflightGuard(const Pro7InflightGuard&) = delete;
    Pro7InflightGuard& operator=(const Pro7InflightGuard&) = delete;
};

// ---------------------------------------------------------------------------
// Compute-worker registration (called ON the inference thread).
// `thr` must be the caller's own pthread_self(): the kernel TID is captured with a
// direct SYS_gettid so the handler can re-signal via SYS_tgkill without
// pthread_kill (which POSIX does not list as async-signal-safe).
// Returns the slot index (>= 0) or -1 when not installed / mis-wired / full.
// ---------------------------------------------------------------------------
inline int register_compute_worker_tid(pthread_t thr, uint64_t req_id, uint32_t prompt_tokens) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    if (!g_diag.installed.load(std::memory_order_relaxed)) return -1;
    if (!pthread_equal(thr, pthread_self())) return -1; // mis-wire: only the worker itself may register
    const int32_t me = current_tid();
    if (me <= 0) return -1;
    for (int i = 0; i < kMaxWorkers; ++i) {
        WorkerSlot& s = g_diag.worker[static_cast<size_t>(i)];
        int32_t expected = 0;
        if (s.tid.compare_exchange_strong(expected, me, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            s.req_id.store(req_id, std::memory_order_relaxed);
            s.phase.store(kPhasePrefill, std::memory_order_relaxed);
            s.prompt_tokens.store(prompt_tokens, std::memory_order_relaxed);
            s.output_tokens.store(0, std::memory_order_relaxed);
            s.since_ns.store(steady_ns(), std::memory_order_relaxed);
            return i;
        }
    }
    return -1; // full: this request is simply not re-signaled (the SIGUSR1 trace still prints)
#else
    (void)thr; (void)req_id; (void)prompt_tokens;
    return -1;
#endif
}

inline void update_compute_worker(int slot, int32_t phase, uint32_t prompt_tokens, uint32_t output_tokens) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    if (slot < 0 || slot >= kMaxWorkers) return;
    WorkerSlot& s = g_diag.worker[static_cast<size_t>(slot)];
    if (phase >= 0) s.phase.store(phase, std::memory_order_relaxed);
    if (prompt_tokens != 0xffffffffu) s.prompt_tokens.store(prompt_tokens, std::memory_order_relaxed);
    if (output_tokens != 0xffffffffu) s.output_tokens.store(output_tokens, std::memory_order_relaxed);
#else
    (void)slot; (void)phase; (void)prompt_tokens; (void)output_tokens;
#endif
}

inline void unregister_compute_worker(int slot) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    if (slot < 0 || slot >= kMaxWorkers) return;
    WorkerSlot& s = g_diag.worker[static_cast<size_t>(slot)];
    s.phase.store(kPhaseIdle, std::memory_order_relaxed);
    s.req_id.store(0, std::memory_order_relaxed);
    s.tid.store(0, std::memory_order_release); // free the slot last
#endif
}

// RAII wrapper for run_generation_impl().
class ComputeWorkerGuard {
public:
    ComputeWorkerGuard(uint64_t req_id, uint32_t prompt_tokens) noexcept
        : slot_(register_compute_worker_tid(
#if NEMOCHONK_W120_SIG_IMPL
              pthread_self(),
#else
              pthread_t{},
#endif
              req_id, prompt_tokens)) {}
    ~ComputeWorkerGuard() { unregister_compute_worker(slot_); }
    ComputeWorkerGuard(const ComputeWorkerGuard&) = delete;
    ComputeWorkerGuard& operator=(const ComputeWorkerGuard&) = delete;
    int slot() const noexcept { return slot_; }
private:
    int slot_;
};

// ---------------------------------------------------------------------------
// Handler internals (all async-signal-safe). Exposed in the header so the unit
// test can exercise the exact formatters and the exact dump routine.
// ---------------------------------------------------------------------------
namespace asafe {

struct Buf {
    char* p;
    char* end;
    bool put(char c) noexcept {
        if (p >= end) return false;
        *p++ = c;
        return true;
    }
    bool str(const char* s) noexcept {
        while (*s) { if (!put(*s++)) return false; }
        return true;
    }
    bool u64(uint64_t v) noexcept {
        char tmp[24];
        int n = 0;
        do { tmp[n++] = static_cast<char>('0' + (v % 10u)); v /= 10u; } while (v != 0 && n < 24);
        while (n > 0) { if (!put(tmp[--n])) return false; }
        return true;
    }
    bool i64(int64_t v) noexcept {
        if (v < 0) { if (!put('-')) return false; v = -v; }
        return u64(static_cast<uint64_t>(v));
    }
    bool hex(uint64_t v) noexcept {
        if (!put('0') || !put('x')) return false;
        char tmp[20];
        int n = 0;
        do { tmp[n++] = "0123456789abcdef"[v & 0xfu]; v >>= 4; } while (v != 0 && n < 20);
        while (n > 0) { if (!put(tmp[--n])) return false; }
        return true;
    }
};

inline bool write_all(int fd, const char* data, size_t len) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    while (len > 0) {
        const ssize_t n = write(fd, data, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        data += static_cast<size_t>(n);
        len -= static_cast<size_t>(n);
    }
    return true;
#else
    (void)fd; (void)data; (void)len;
    return false;
#endif
}

// Tiny bounded spin lock shared by the two handlers so concurrent dumps never
// interleave lines. Lock-free atomic only; gives up after ~2^22 spins and
// proceeds (a diagnostic must never deadlock the process it is diagnosing).
inline bool try_lock(std::atomic_flag& f) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    for (uint32_t i = 0; i < (1u << 22); ++i) {
        if (!f.test_and_set(std::memory_order_acquire)) return true;
#if defined(__x86_64__) || defined(__i386__)
        __asm__ __volatile__("pause" ::: "memory");
#else
        if ((i & 0x3fffu) == 0x3fffu) (void)syscall(SYS_sched_yield);
#endif
    }
    return false;
#else
    (void)f;
    return true;
#endif
}
inline void unlock(std::atomic_flag& f) noexcept { f.clear(std::memory_order_release); }

} // namespace asafe

// Shared by the handlers; written before sigaction() and read-only afterwards.
struct HandlerConfig {
    char     log_path[256]{};
    int32_t  main_tid = 0;
    uintptr_t exe_base = 0;      // load base of the executable (PIE) from dladdr at install time
    uint64_t exe_size = 0;       // st_size upper bound for "is this PC inside the executable?"
    uint64_t elf_load_vaddr = 0; // first PT_LOAD p_vaddr of the executable (0 for PIE, 0x400000 for ET_EXEC)
    char     exe_path[256]{};
    bool     echo_stderr = true;
};
inline HandlerConfig g_cfg;
inline std::atomic_flag g_dump_lock{}; // C++20: value-initialized to clear

// Async-signal-safe per-thread dump. Writes ONE record: header + diagnostic
// snapshot + raw frame list + addr2line hint (for frames inside the executable,
// since the binary is not linked with -rdynamic) + backtrace_symbols_fd.
inline void dump_current_thread(const char* tag, int sig, int32_t my_tid) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    void* frames[kMaxFrames];
    int n = backtrace(frames, kMaxFrames);
    if (n < 0) n = 0;

    const int fd = open(g_cfg.log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    const bool locked = asafe::try_lock(g_dump_lock);

    char line[4096];
    asafe::Buf b{line, line + sizeof(line)};
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    b.str("=== megaslot backtrace tag="); b.str(tag);
    b.str(" signal="); b.i64(sig);
    b.str(" pid="); b.i64(static_cast<int64_t>(getpid()));
    b.str(" tid="); b.i64(my_tid);
    b.str(" main_tid="); b.i64(g_cfg.main_tid);
    b.str(" wall_s="); b.u64(static_cast<uint64_t>(ts.tv_sec));
    b.str(" frames="); b.i64(n);
    b.str("\n");
    const uint32_t op = g_diag.pro7_inflight_op.load(std::memory_order_relaxed);
    const uint64_t op_since = g_diag.pro7_inflight_since_ns.load(std::memory_order_relaxed);
    const uint64_t now = steady_ns();
    b.str("pro7: inflight_op="); b.u64(op);
    b.str(" inflight_ms="); b.i64(op ? static_cast<int64_t>((now - op_since) / kNsPerMs) : 0);
    b.str(" rpc_seq="); b.u64(g_diag.pro7_rpc_seq.load(std::memory_order_relaxed));
    b.str("\n");
    for (int i = 0; i < kMaxWorkers; ++i) {
        WorkerSlot& s = g_diag.worker[static_cast<size_t>(i)];
        const int32_t tid = s.tid.load(std::memory_order_acquire);
        if (tid == 0) continue;
        b.str("worker[slot="); b.i64(i);
        b.str(" tid="); b.i64(tid);
        b.str(" req="); b.u64(s.req_id.load(std::memory_order_relaxed));
        b.str(" phase="); b.i64(s.phase.load(std::memory_order_relaxed));
        b.str(" prompt="); b.u64(s.prompt_tokens.load(std::memory_order_relaxed));
        b.str(" out="); b.u64(s.output_tokens.load(std::memory_order_relaxed));
        b.str(" age_ms="); b.i64((now - s.since_ns.load(std::memory_order_relaxed)) / kNsPerMs);
        b.str("]\n");
    }
    b.str("frames:");
    for (int i = 0; i < n; ++i) { b.put(' '); b.hex(reinterpret_cast<uintptr_t>(frames[i])); }
    b.str("\n");
    // addr2line hint: only frames that fall inside the executable image.
    b.str("addr2line: addr2line -e "); b.str(g_cfg.exe_path); b.str(" -f -C -i");
    for (int i = 0; i < n; ++i) {
        const uintptr_t pc = reinterpret_cast<uintptr_t>(frames[i]);
        if (pc >= g_cfg.exe_base && pc - g_cfg.exe_base < g_cfg.exe_size) {
            b.put(' '); b.hex(pc - g_cfg.exe_base + g_cfg.elf_load_vaddr); // ELF virtual address
        }
    }
    b.str("\n");
    asafe::write_all(fd, line, static_cast<size_t>(b.p - line));
    if (fd >= 0) {
        backtrace_symbols_fd(frames, n, fd);
        asafe::write_all(fd, "\n", 1);
    }
    if (g_cfg.echo_stderr) {
        asafe::write_all(2, line, static_cast<size_t>(b.p - line));
        backtrace_symbols_fd(frames, n, 2);
        asafe::write_all(2, "\n", 1);
    }
    if (locked) asafe::unlock(g_dump_lock);
    if (fd >= 0) close(fd);
#else
    (void)tag; (void)sig; (void)my_tid;
#endif
}

inline void re_signal(int32_t tid, int sig) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    if (tid <= 0) return;
    (void)syscall(SYS_tgkill, static_cast<pid_t>(getpid()), tid, sig);
#else
    (void)tid; (void)sig;
#endif
}

inline void on_sigusr2(int sig) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    dump_current_thread("SIGUSR2-worker", sig, current_tid());
#else
    (void)sig;
#endif
}

inline void on_sigusr1(int sig) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    const int32_t me = current_tid();
    dump_current_thread("SIGUSR1", sig, me);
    // Re-signal LAST so this record is complete before the others start writing.
    if (me != g_cfg.main_tid) re_signal(g_cfg.main_tid, SIGUSR2);
    for (int i = 0; i < kMaxWorkers; ++i) {
        const int32_t tid = g_diag.worker[static_cast<size_t>(i)].tid.load(std::memory_order_acquire);
        if (tid != 0 && tid != me) re_signal(tid, SIGUSR2);
    }
#else
    (void)sig;
#endif
}

// ---------------------------------------------------------------------------
// Install (main thread, once, at server startup). Returns 0 on success.
// `log_path_override` may be nullptr (=> kDefaultLogPath). The SIGUSR1/SIGUSR2
// dispositions use SA_RESTART so interrupted accept()/recv()/read() calls resume.
// ---------------------------------------------------------------------------
inline int install_sigusr1_handler(const char* log_path_override = nullptr,
                                   const char* exe_path_override = nullptr) noexcept {
#if NEMOCHONK_W120_SIG_IMPL
    if (g_diag.installed.load(std::memory_order_acquire)) return 0; // idempotent
    // Config first (visible to handlers through the sigaction() release).
    const char* lp = log_path_override ? log_path_override : kDefaultLogPath;
    size_t i = 0;
    for (; lp[i] != '\0' && i + 1 < sizeof(g_cfg.log_path); ++i) g_cfg.log_path[i] = lp[i];
    g_cfg.log_path[i] = '\0';
    g_cfg.main_tid = current_tid();
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&on_sigusr1), &info) != 0 && info.dli_fbase != nullptr) {
        g_cfg.exe_base = reinterpret_cast<uintptr_t>(info.dli_fbase); // load address (PIE base; 0x400000 for ET_EXEC)
        const char* ep = exe_path_override ? exe_path_override : (info.dli_fname ? info.dli_fname : "/proc/self/exe");
        size_t j = 0;
        for (; ep[j] != '\0' && j + 1 < sizeof(g_cfg.exe_path); ++j) g_cfg.exe_path[j] = ep[j];
        g_cfg.exe_path[j] = '\0';
        struct stat st{};
        if (stat(g_cfg.exe_path, &st) == 0) g_cfg.exe_size = static_cast<uint64_t>(st.st_size) + (16ull << 20); // .bss/.data headroom
        // First PT_LOAD p_vaddr: addr2line wants ELF virtual addresses (pc - load base + p_vaddr).
        if (FILE* ef = fopen(g_cfg.exe_path, "rb")) {
            Elf64_Ehdr eh{};
            if (fread(&eh, sizeof eh, 1, ef) == 1 && eh.e_ident[EI_MAG0] == ELFMAG0 && eh.e_ident[EI_MAG1] == ELFMAG1 &&
                eh.e_ident[EI_MAG2] == ELFMAG2 && eh.e_ident[EI_MAG3] == ELFMAG3 && eh.e_phentsize == sizeof(Elf64_Phdr)) {
                for (unsigned i = 0; i < eh.e_phnum; ++i) {
                    Elf64_Phdr ph{};
                    if (fseek(ef, static_cast<long>(eh.e_phoff) + static_cast<long>(i) * sizeof(Elf64_Phdr), SEEK_SET) != 0) break;
                    if (fread(&ph, sizeof ph, 1, ef) != 1) break;
                    if (ph.p_type == PT_LOAD) { g_cfg.elf_load_vaddr = ph.p_vaddr; break; }
                }
            }
            fclose(ef);
        }
    } else {
        g_cfg.exe_base = 0;
        g_cfg.exe_size = 0;
        g_cfg.exe_path[0] = '\0';
    }
    // Warm up libgcc's unwinder outside any signal context (first backtrace() may dlopen).
    void* warm[4];
    (void)backtrace(warm, 4);
    struct sigaction sa{};
    sa.sa_flags = SA_RESTART; // interrupted accept()/recv()/read() resume; same-signal re-entry stays blocked
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = on_sigusr2;
    if (sigaction(SIGUSR2, &sa, nullptr) != 0) return -1;
    sa.sa_handler = on_sigusr1;
    if (sigaction(SIGUSR1, &sa, nullptr) != 0) return -2;
    g_diag.installed.store(true, std::memory_order_release);
    return 0;
#else
    (void)log_path_override; (void)exe_path_override;
    return -1;
#endif
}

} // namespace w120sig
} // namespace nemochonk
} // namespace hf

#if defined(NEMOCHONK_W120_SIG_IMPL)
  #undef NEMOCHONK_W120_SIG_IMPL
#endif
