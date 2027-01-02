#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <string_view>

namespace hf::nemochonk::w138e {

// ---------------------------------------------------------------------------
// Wave-138-E / CONTRACT_15 foundation (default OFF, 0 B XTX VRAM).
// Pro-VII 16 GiB HBM2 elastic slab planner + cross-layer prefetch / effort
// router guards.  Pure C++20, zero external deps, fail-closed.
// ---------------------------------------------------------------------------

inline constexpr std::uint64_t kMiB = 1ull << 20;

// Pro-VII HBM2 geometry [C].
inline constexpr double kPro7ArenaMiB = 16368.0;
inline constexpr std::uint64_t kPro7ArenaBytes =
    static_cast<std::uint64_t>(kPro7ArenaMiB * static_cast<double>(kMiB)); // 17,163,091,968

inline constexpr double kPro7MinHeadroomMiB = 1536.0;
inline constexpr std::uint64_t kPro7MinHeadroomBytes =
    static_cast<std::uint64_t>(kPro7MinHeadroomMiB * static_cast<double>(kMiB)); // 1,610,612,736

inline constexpr double kP7BdDflashMiB = 635.0;
inline constexpr double kVisionFp8MiB = 1200.0;
inline constexpr double kAudioQ8MiB = 1050.0;
inline constexpr double kOvernightLoraR8MiB = 3500.0;

inline constexpr double kFixedCoprocessorMiB =
    kP7BdDflashMiB + kVisionFp8MiB + kAudioQ8MiB + kOvernightLoraR8MiB; // 6,385
inline constexpr std::uint64_t kFixedCoprocessorBytes =
    static_cast<std::uint64_t>(kFixedCoprocessorMiB * static_cast<double>(kMiB)); // 6,695,157,760

inline constexpr double kAvailableKvSlabMiB =
    kPro7ArenaMiB - kFixedCoprocessorMiB - kPro7MinHeadroomMiB; // 8,447
inline constexpr std::uint64_t kAvailableKvSlabBytes =
    static_cast<std::uint64_t>(kAvailableKvSlabMiB * static_cast<double>(kMiB)); // 8,857,321,472

// Lowercase-style aliases mirror the mission/Python hardware names.
inline constexpr double p7_bd_dflash_mib = kP7BdDflashMiB;
inline constexpr double vision_fp8_mib = kVisionFp8MiB;
inline constexpr double audio_q8_mib = kAudioQ8MiB;
inline constexpr double overnight_lora_r8_mib = kOvernightLoraR8MiB;

// KV bytes/token [C] (N65-Pi110 INV-1).
inline constexpr std::uint64_t kLastKv2LBytesPerToken = 624;
inline constexpr std::uint64_t kFp8KInt4VBytesPerToken = 2496;
inline constexpr std::uint64_t kFp16BytesPerToken = 4416;

inline constexpr std::uint64_t kMaxKvTokensLastKv2L =
    kAvailableKvSlabBytes / kLastKv2LBytesPerToken; // 14,194,425
inline constexpr std::uint64_t kMaxKvTokensFp8 =
    kAvailableKvSlabBytes / kFp8KInt4VBytesPerToken; // 3,548,606
inline constexpr std::uint64_t kMaxKvTokensFp16 =
    kAvailableKvSlabBytes / kFp16BytesPerToken; // 2,005,734

// Cross-layer prefetch constants [C]/[SIM].
inline constexpr std::uint64_t kPredictorBytes = 940032;
inline constexpr double kPredictorMiB =
    static_cast<double>(kPredictorBytes) / static_cast<double>(kMiB); // 0.896484375
inline constexpr double kRhoCritB1K16 = 0.6926425755;
inline constexpr std::uint64_t kPrefetchBytesPerK = 38375424; // 614,006,784 / 16

// Effort-router constants [SIM].
inline constexpr std::uint64_t kB4_2048 = 2048;
inline constexpr std::uint64_t kB4_4096 = 4096;
inline constexpr double kAurocWindowLow = 0.5612750738980083;
inline constexpr double kAurocWindowHigh = 0.7742510027509462;

enum class ErrorCode : std::uint8_t {
    Ok = 0,
    XtxZeroVramViolation = 1,
    HeadroomBreached = 2,
    PrefetchKilled = 3,
    EffortRouterKilled = 4,
    InvalidInput = 5,
};

[[nodiscard]] constexpr std::string_view error_code_name(ErrorCode c) noexcept {
    switch (c) {
        case ErrorCode::Ok: return "Ok";
        case ErrorCode::XtxZeroVramViolation: return "XtxZeroVramViolation";
        case ErrorCode::HeadroomBreached: return "HeadroomBreached";
        case ErrorCode::PrefetchKilled: return "PrefetchKilled";
        case ErrorCode::EffortRouterKilled: return "EffortRouterKilled";
        case ErrorCode::InvalidInput: return "InvalidInput";
    }
    return "Unknown";
}

enum class KvMode : std::uint8_t {
    LastKv2L = 0,
    Fp8KInt4V = 1,
    Fp16 = 2,
};

[[nodiscard]] constexpr std::string_view kv_mode_name(KvMode m) noexcept {
    switch (m) {
        case KvMode::LastKv2L: return "lastkv2l";
        case KvMode::Fp8KInt4V: return "8l_fp8_k_int4_v";
        case KvMode::Fp16: return "8l_fp16";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::uint64_t kv_bytes_per_token(KvMode m) noexcept {
    switch (m) {
        case KvMode::LastKv2L: return kLastKv2LBytesPerToken;
        case KvMode::Fp8KInt4V: return kFp8KInt4VBytesPerToken;
        case KvMode::Fp16: return kFp16BytesPerToken;
    }
    return 0;
}

[[nodiscard]] constexpr std::uint64_t max_kv_tokens(KvMode m) noexcept {
    switch (m) {
        case KvMode::LastKv2L: return kMaxKvTokensLastKv2L;
        case KvMode::Fp8KInt4V: return kMaxKvTokensFp8;
        case KvMode::Fp16: return kMaxKvTokensFp16;
    }
    return 0;
}

struct SlabPlan {
    KvMode mode{KvMode::LastKv2L};
    std::uint64_t tokens{0};
    std::uint64_t max_kv_tokens{0};
    std::uint64_t bytes_per_token{0};
    std::uint64_t kv_bytes{0};
    double used_mib{0.0};
    double free_mib{0.0};
    double headroom_mib{kPro7MinHeadroomMiB};
    double margin_mib{0.0};
    bool headroom_ok{false};
    bool go{false}; // true == GO, false == KILL
    std::uint64_t xtx_vram_bytes{0};
    ErrorCode error{ErrorCode::Ok};
};

[[nodiscard]] constexpr std::string_view verdict_name(bool go) noexcept {
    return go ? "GO" : "KILL";
}

class Pro7Elastic16GiBSlabPlanner {
public:
    Pro7Elastic16GiBSlabPlanner() = default;

    explicit Pro7Elastic16GiBSlabPlanner(std::uint64_t xtx_vram_bytes) noexcept
        : xtx_vram_bytes_(xtx_vram_bytes),
          init_error_(xtx_vram_bytes == 0 ? ErrorCode::Ok
                                          : ErrorCode::XtxZeroVramViolation) {}

    [[nodiscard]] std::uint64_t xtx_vram_bytes() const noexcept {
        return xtx_vram_bytes_;
    }

    [[nodiscard]] ErrorCode init_error() const noexcept { return init_error_; }

    [[nodiscard]] static constexpr std::uint64_t max_tokens(KvMode mode) noexcept {
        return max_kv_tokens(mode);
    }

    [[nodiscard]] SlabPlan plan(KvMode mode,
                                std::uint64_t tokens,
                                std::uint64_t xtx_vram_bytes = 0,
                                bool strict = true) const noexcept {
        SlabPlan out{};
        out.mode = mode;
        out.tokens = tokens;
        out.max_kv_tokens = max_kv_tokens(mode);
        out.bytes_per_token = kv_bytes_per_token(mode);
        out.headroom_mib = kPro7MinHeadroomMiB;
        out.xtx_vram_bytes = xtx_vram_bytes;

        // Hard invariant: any nonzero XTX VRAM fails closed.
        if (init_error_ != ErrorCode::Ok) {
            out.error = ErrorCode::XtxZeroVramViolation;
            out.headroom_ok = false;
            out.go = false;
            out.margin_mib = -static_cast<double>(kPro7MinHeadroomMiB);
            out.free_mib = -static_cast<double>(kFixedCoprocessorMiB) / static_cast<double>(kMiB);
            return out;
        }
        if (xtx_vram_bytes != 0) {
            out.error = ErrorCode::XtxZeroVramViolation;
            out.headroom_ok = false;
            out.go = false;
            out.margin_mib = -static_cast<double>(kPro7MinHeadroomMiB);
            out.free_mib = -static_cast<double>(kFixedCoprocessorMiB) / static_cast<double>(kMiB);
            return out;
        }

        // Invalid input: tokens must be >= 1 and mode must be known.
        if (tokens == 0 || out.bytes_per_token == 0) {
            out.error = ErrorCode::InvalidInput;
            out.headroom_ok = false;
            out.go = false;
            return out;
        }

        out.kv_bytes = tokens * out.bytes_per_token;
        // Integer overflow guard (fail-closed): if multiplication overflowed,
        // kv_bytes / bytes_per_token != tokens.
        if (out.bytes_per_token != 0 && (out.kv_bytes / out.bytes_per_token) != tokens) {
            out.error = ErrorCode::InvalidInput;
            out.headroom_ok = false;
            out.go = false;
            return out;
        }

        const std::uint64_t used_total = kFixedCoprocessorBytes + out.kv_bytes;
        // Overflow guard for used_total.
        if (used_total < kFixedCoprocessorBytes) {
            out.error = ErrorCode::InvalidInput;
            out.headroom_ok = false;
            out.go = false;
            return out;
        }

        const std::int64_t free_bytes =
            static_cast<std::int64_t>(kPro7ArenaBytes) - static_cast<std::int64_t>(used_total);
        out.used_mib = static_cast<double>(out.kv_bytes) / static_cast<double>(kMiB);
        out.free_mib = static_cast<double>(free_bytes) / static_cast<double>(kMiB);
        const std::int64_t min_headroom_i64 =
            static_cast<std::int64_t>(kPro7MinHeadroomBytes);
        out.margin_mib =
            static_cast<double>(free_bytes - min_headroom_i64) / static_cast<double>(kMiB);
        out.headroom_ok = free_bytes >= min_headroom_i64;
        out.go = out.headroom_ok;
        out.error = out.headroom_ok ? ErrorCode::Ok : ErrorCode::HeadroomBreached;

        // Strict mode: keep the error as HeadroomBreached (fail-closed signal).
        // Non-strict mode: still returns KILL verdict but caller can inspect plan.
        // The plan's verdict/go field is authoritative for feasibility.
        if (!out.headroom_ok && !strict) {
            // Non-strict: expose KILL plan; keep error as HeadroomBreached for
            // explicitness (caller asked for non-strict verdict).
        }
        (void)strict;
        return out;
    }

    [[nodiscard]] SlabPlan evaluate(KvMode mode,
                                    std::uint64_t tokens,
                                    std::uint64_t xtx_vram_bytes = 0,
                                    bool strict = true) const noexcept {
        return plan(mode, tokens, xtx_vram_bytes, strict);
    }

private:
    std::uint64_t xtx_vram_bytes_{0};
    ErrorCode init_error_{ErrorCode::Ok};
};

struct PrefetchDecision {
    std::uint64_t batch_size{0};
    std::uint64_t k{0};
    double rho_inter{0.0};
    bool allowed{false};
    bool cond_go{false}; // true == COND_GO, false == KILL
    std::uint64_t predictor_bytes{kPredictorBytes};
    std::uint64_t prefetch_bytes{0};
    double rho_crit{kRhoCritB1K16};
    ErrorCode error{ErrorCode::Ok};
};

[[nodiscard]] constexpr std::string_view prefetch_verdict_name(bool cond_go) noexcept {
    return cond_go ? "COND_GO" : "KILL";
}

class CrossLayerMoEPrefetchGuard {
public:
    [[nodiscard]] static PrefetchDecision check(std::uint64_t batch_size,
                                                std::uint64_t k,
                                                double rho_inter,
                                                bool strict = true) noexcept {
        PrefetchDecision out{};
        out.batch_size = batch_size;
        out.k = k;
        out.rho_inter = rho_inter;
        out.predictor_bytes = kPredictorBytes;
        out.rho_crit = kRhoCritB1K16;
        // prefetch_bytes = batch_size * k * PREFETCH_BYTES_PER_K (saturating/fail-closed on overflow)
        const std::uint64_t bk = batch_size * k;
        const bool bk_overflow = (batch_size != 0 && (bk / batch_size) != k);
        const std::uint64_t pb = bk_overflow ? 0 : (bk * kPrefetchBytesPerK);
        const bool pb_overflow = (!bk_overflow && bk != 0 && (pb / bk) != kPrefetchBytesPerK);
        out.prefetch_bytes = (bk_overflow || pb_overflow) ? 0 : pb;

        // Validate inputs (fail-closed).
        if (batch_size < 1 || k < 1 || bk_overflow || pb_overflow) {
            out.allowed = false;
            out.cond_go = false;
            out.error = ErrorCode::InvalidInput;
            return out;
        }
        if (!std::isfinite(rho_inter) || rho_inter < 0.0 || rho_inter > 1.0) {
            out.allowed = false;
            out.cond_go = false;
            out.error = ErrorCode::InvalidInput;
            return out;
        }

        const bool allowed = (batch_size == 1) && (k == 16) && (rho_inter >= kRhoCritB1K16);
        out.allowed = allowed;
        out.cond_go = allowed;
        out.error = allowed ? ErrorCode::Ok : ErrorCode::PrefetchKilled;
        (void)strict; // strictness is expressed via error code; caller can act.
        return out;
    }

    [[nodiscard]] static PrefetchDecision evaluate(std::uint64_t batch_size,
                                                   std::uint64_t k,
                                                   double rho_inter,
                                                   bool strict = true) noexcept {
        return check(batch_size, k, rho_inter, strict);
    }
};

struct EffortRouterDecision {
    std::uint64_t b4_tokens{0};
    double auroc{0.0};
    bool allowed{false};
    bool cond_go{false}; // true == COND_GO, false == KILL
    double window_low{kAurocWindowLow};
    double window_high{kAurocWindowHigh};
    ErrorCode error{ErrorCode::Ok};
};

[[nodiscard]] constexpr std::string_view effort_verdict_name(bool cond_go) noexcept {
    return cond_go ? "COND_GO" : "KILL";
}

class AdaptiveEffortRouterGuard {
public:
    [[nodiscard]] static EffortRouterDecision check(std::uint64_t b4_tokens,
                                                    double auroc,
                                                    bool strict = true) noexcept {
        EffortRouterDecision out{};
        out.b4_tokens = b4_tokens;
        out.auroc = auroc;
        out.window_low = kAurocWindowLow;
        out.window_high = kAurocWindowHigh;

        // Validate inputs (fail-closed).
        if (b4_tokens < 1) {
            out.allowed = false;
            out.cond_go = false;
            out.error = ErrorCode::InvalidInput;
            return out;
        }
        if (!std::isfinite(auroc) || auroc < 0.0 || auroc > 1.0) {
            out.allowed = false;
            out.cond_go = false;
            out.error = ErrorCode::InvalidInput;
            return out;
        }

        const bool allowed =
            (b4_tokens == kB4_2048) && (auroc > kAurocWindowLow) && (auroc < kAurocWindowHigh);
        out.allowed = allowed;
        out.cond_go = allowed;
        out.error = allowed ? ErrorCode::Ok : ErrorCode::EffortRouterKilled;
        (void)strict;
        return out;
    }

    [[nodiscard]] static EffortRouterDecision evaluate(std::uint64_t b4_tokens,
                                                       double auroc,
                                                       bool strict = true) noexcept {
        return check(b4_tokens, auroc, strict);
    }
};

// Compact read-only telemetry (default OFF; no hot-path coupling).
struct Pro7ElasticSlabTelemetry {
    std::atomic<std::uint64_t> plan_calls{0};
    std::atomic<std::uint64_t> plan_go{0};
    std::atomic<std::uint64_t> plan_kill{0};
    std::atomic<std::uint64_t> xtx_violation{0};
    std::atomic<std::uint64_t> prefetch_calls{0};
    std::atomic<std::uint64_t> prefetch_cond_go{0};
    std::atomic<std::uint64_t> prefetch_kill{0};
    std::atomic<std::uint64_t> effort_calls{0};
    std::atomic<std::uint64_t> effort_cond_go{0};
    std::atomic<std::uint64_t> effort_kill{0};

    void note_plan(const SlabPlan& p) noexcept {
        plan_calls.fetch_add(1, std::memory_order_relaxed);
        if (p.error == ErrorCode::XtxZeroVramViolation) {
            xtx_violation.fetch_add(1, std::memory_order_relaxed);
        }
        if (p.go) {
            plan_go.fetch_add(1, std::memory_order_relaxed);
        } else {
            plan_kill.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void note_prefetch(const PrefetchDecision& d) noexcept {
        prefetch_calls.fetch_add(1, std::memory_order_relaxed);
        if (d.cond_go) {
            prefetch_cond_go.fetch_add(1, std::memory_order_relaxed);
        } else {
            prefetch_kill.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void note_effort(const EffortRouterDecision& d) noexcept {
        effort_calls.fetch_add(1, std::memory_order_relaxed);
        if (d.cond_go) {
            effort_cond_go.fetch_add(1, std::memory_order_relaxed);
        } else {
            effort_kill.fetch_add(1, std::memory_order_relaxed);
        }
    }

    struct Snapshot {
        std::uint64_t plan_calls{0};
        std::uint64_t plan_go{0};
        std::uint64_t plan_kill{0};
        std::uint64_t xtx_violation{0};
        std::uint64_t prefetch_calls{0};
        std::uint64_t prefetch_cond_go{0};
        std::uint64_t prefetch_kill{0};
        std::uint64_t effort_calls{0};
        std::uint64_t effort_cond_go{0};
        std::uint64_t effort_kill{0};
    };

    [[nodiscard]] Snapshot snapshot() const noexcept {
        return Snapshot{
            plan_calls.load(std::memory_order_relaxed),
            plan_go.load(std::memory_order_relaxed),
            plan_kill.load(std::memory_order_relaxed),
            xtx_violation.load(std::memory_order_relaxed),
            prefetch_calls.load(std::memory_order_relaxed),
            prefetch_cond_go.load(std::memory_order_relaxed),
            prefetch_kill.load(std::memory_order_relaxed),
            effort_calls.load(std::memory_order_relaxed),
            effort_cond_go.load(std::memory_order_relaxed),
            effort_kill.load(std::memory_order_relaxed),
        };
    }
};

// Compile-time constant locks [C].
static_assert(kMiB == 1048576ull);
static_assert(kPro7ArenaBytes == 17163091968ull);
static_assert(kPro7MinHeadroomBytes == 1610612736ull);
static_assert(kFixedCoprocessorBytes == 6695157760ull);
static_assert(kAvailableKvSlabBytes == 8857321472ull);
static_assert(kFixedCoprocessorMiB == 6385.0);
static_assert(kAvailableKvSlabMiB == 8447.0);
static_assert(kLastKv2LBytesPerToken == 624ull);
static_assert(kFp8KInt4VBytesPerToken == 2496ull);
static_assert(kFp16BytesPerToken == 4416ull);
static_assert(kMaxKvTokensLastKv2L == 14194425ull);
static_assert(kMaxKvTokensFp8 == 3548606ull);
static_assert(kMaxKvTokensFp16 == 2005734ull);
static_assert(kPredictorBytes == 940032ull);
static_assert(kPrefetchBytesPerK == 38375424ull);
static_assert(kB4_2048 == 2048ull);
static_assert(kB4_4096 == 4096ull);
static_assert(kRhoCritB1K16 == 0.6926425755);
static_assert(kAurocWindowLow == 0.5612750738980083);
static_assert(kAurocWindowHigh == 0.7742510027509462);

} // namespace hf::nemochonk::w138e
