#pragma once

// ============================================================================
// Core v8 Module #24 - LastKV (NoPE-DSA) v2 Engine Contract Header
//
// Closes the three Wave-120 Track A `[C]` gaps recorded in
// `scratch/w120_rocket/w120_a_lastkv_device.md`:
//   Luecke 1  `M_idx` indexer projection (128x128 BF16 = 32 KiB per consumer) so a
//             consumer can score the donor's already-stored `idx_k` with 0 staleness.
//   Luecke 2  Strict causal past-only donor boundary + fail-closed validator.
//   Luecke 3  FP32 online-LSE branch merge, bit-exact projection mirror, byte-exact
//             `compact_layout` parity, additive trained-adapter contract.
//
// Standalone pure C++20 (ZERO edits to MegaSlot/, ZERO GPU dependency).
// Numeric parity with `nemochonk_torch/core_v8_lastkv_nope_dsa_and_open_pi1.py`
// (Part C) is enforced by the `static_assert`s below and by the repo pytest suite.
// ============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

namespace hf::core_v8::lastkv_v2 {

// ---------------------------------------------------------------------------
// 1. Core v8 NoPE-DSA geometry (contract geometry.*)
// ---------------------------------------------------------------------------

inline constexpr std::uint32_t kNumDsaLayers  = 8u;
inline constexpr std::uint32_t kQHeads        = 16u;
inline constexpr std::uint32_t kKvHeads       = 1u;
inline constexpr std::uint32_t kHeadDim       = 256u;
inline constexpr std::uint32_t kIdxDim        = 128u;   // indexer projection width
inline constexpr std::uint32_t kQkRopeHeadDim = 0u;     // 100% NoPE
inline constexpr std::uint32_t kSinkTokens    = 1024u;
inline constexpr std::uint32_t kChunkSize     = 2048u;
// Decode local window `S_recent` == worst-case sliding_1c row cap (sink + 2*chunk).
inline constexpr std::uint32_t kSRecent       = 5120u;
inline constexpr std::uint32_t kLocalWindowRows = 1024u + 2u * 2048u;
// MTP block: 1..8 *query* rows share one KV prefix; the KV partition is unaffected.
inline constexpr std::uint32_t kMtpBlockMax   = 8u;
// Engine `lastkv_project_kernel` scratch geometry.
inline constexpr std::uint32_t kMaxM          = 16u;
// Indexer query heads of the engine indexer (`[M, 4, 128]`, one block per MTP row).
inline constexpr std::uint32_t kIdxHeads      = 4u;

// ---------------------------------------------------------------------------
// 2. Device buffer: BF16 matrices + FP32 activation scratch, ONE allocation
// ---------------------------------------------------------------------------

// `m_k^T` and `m_v` per consumer layer: 2 * 256 * 256 * 2 B = 262,144 B (256 KiB).
inline constexpr std::uint64_t kMkMvBytesPerConsumer = 2ull * kHeadDim * kHeadDim * 2ull;
// `M_idx^T` per consumer layer: 128 * 128 * 2 B = 32,768 B (32 KiB).
inline constexpr std::uint64_t kIdxBytesPerConsumer  = 1ull * kIdxDim * kIdxDim * 2ull;
// FP32 projection scratch: 2 * kMaxM * kQHeads * kHeadDim * 4 B = 524,288 B.
inline constexpr std::uint64_t kProjScratchBytes = 2ull * kMaxM * kQHeads * kHeadDim * 4ull;
// FP32 indexer scratch (`v2.1`): kMaxM * kIdxHeads * kIdxDim * 4 B = 2 KiB/token * 16
// = 32,768 B. The `v2` value (kMaxM * kIdxDim * 4 = 8,192 B) only covered M <= 4 rows
// of the engine's `[M, 4, 128]` indexer query; M = 5..8 MTP blocks did not fit.
inline constexpr std::uint64_t kIdxScratchPerTokenBytes = 1ull * kIdxHeads * kIdxDim * 4ull;
inline constexpr std::uint64_t kIdxScratchBytes  = 1ull * kMaxM * kIdxScratchPerTokenBytes;
inline constexpr std::uint64_t kV2ScratchBytes  = kProjScratchBytes + kIdxScratchBytes;
// Post-freeze ceiling: 2.50 MiB.
inline constexpr std::uint64_t kV2CapBytes = 5ull * 1024ull * 1024ull / 2ull;
// Engine Wave-120 A reserve outside the arena (160 MiB driver + 64 MiB spare).
inline constexpr std::uint64_t kEngineReserveMiB = 224ull;

static_assert(kQkRopeHeadDim == 0u);
static_assert(kSRecent == 5120u && kLocalWindowRows == 5120u);
static_assert(kMtpBlockMax == 8u && kMaxM == 16u && kIdxHeads == 4u);
static_assert(kMkMvBytesPerConsumer == 262144ull);
static_assert(kIdxBytesPerConsumer == 32768ull);
static_assert(kProjScratchBytes == 524288ull);
static_assert(kIdxScratchPerTokenBytes == 2048ull);   // 2 KiB per query row
static_assert(kIdxScratchBytes == 32768ull);          // 4 heads x 128 x 4 B x 16 rows
static_assert(kIdxScratchBytes == kIdxBytesPerConsumer);  // one `M_idx` per token block
static_assert(kV2ScratchBytes == 557056ull);          // 524,288 + 32,768
static_assert(kV2CapBytes == 2621440ull);
static_assert(6ull * kIdxBytesPerConsumer == 196608ull);   // 192 KiB, 8to2l
static_assert(7ull * kIdxBytesPerConsumer == 229376ull);   // 224 KiB, 8to1l

enum class Mode : std::uint8_t { full_8l = 0u, to2l = 1u, to1l = 2u };

// Consumer count and contract donor mapping (0..2 -> 3, 4..6 -> 7; 8to1l: 0..6 -> 7).
// Donors map to themselves (identity), exactly like Engine `lastkv::donor(Mode, qo)`.
inline constexpr std::uint32_t num_consumers(Mode m) noexcept {
    return m == Mode::to2l ? 6u : (m == Mode::to1l ? 7u : 0u);
}

inline constexpr std::uint32_t donor_of(Mode m, std::uint32_t qo) noexcept {
    if (m == Mode::to2l) {
        if (qo == 3u || qo == 7u) return qo;   // donors map to themselves
        return qo < 3u ? 3u : 7u;
    }
    if (m == Mode::to1l) return 7u;
    return qo;
}

inline constexpr bool is_consumer(Mode m, std::uint32_t qo) noexcept {
    return donor_of(m, qo) != qo;
}

// Single outside-arena allocation: matrices + the two FP32 activation buffers + idx scratch.
inline constexpr std::uint64_t device_buffer_bytes(Mode m) noexcept {
    return std::uint64_t(num_consumers(m)) * (kMkMvBytesPerConsumer + kIdxBytesPerConsumer)
         + kV2ScratchBytes;
}

static_assert(device_buffer_bytes(Mode::to2l) == 2326528ull);  // 2.21875 MiB
static_assert(device_buffer_bytes(Mode::to1l) == 2621440ull);  // exactly the cap
static_assert(device_buffer_bytes(Mode::to2l) <= kV2CapBytes);
static_assert(device_buffer_bytes(Mode::to1l) == kV2CapBytes); // 0 B of slack
static_assert(device_buffer_bytes(Mode::to1l) <= kEngineReserveMiB * 1024ull * 1024ull);

// ---------------------------------------------------------------------------
// 3. Strict causal past-only split (Luecke 2) + fail-closed validator
// ---------------------------------------------------------------------------

// `far_count` donates `[0 .. far_count-1]`; the consumer owns
// `[local_start .. local_start + local_count - 1]` == `[local_start .. t]`.
struct CausalSplit {
    std::uint32_t t = 0u;
    std::uint32_t local_start = 0u;
    std::uint32_t far_count = 0u;
    std::uint32_t local_count = 0u;
    std::uint32_t mtp_block_len = 1u;
    bool prefill = false;
};

enum class SplitError : std::uint8_t {
    none = 0u,
    mtp_block_out_of_range,
    local_branch_empty,
    donor_overlap,        // far_count > local_start: donor would read a local position
    causal_gap,           // far_count < local_start: a causal position is dropped
    partition_incomplete, // far_count + local_count != t + 1
    same_step_donor_read, // far_count > t: donors 3/7 have not run yet
};

inline constexpr std::string_view split_error_name(SplitError e) noexcept {
    switch (e) {
        case SplitError::none: return "none";
        case SplitError::mtp_block_out_of_range: return "mtp_block_out_of_range";
        case SplitError::local_branch_empty: return "local_branch_empty";
        case SplitError::donor_overlap: return "donor_overlap";
        case SplitError::causal_gap: return "causal_gap";
        case SplitError::partition_incomplete: return "partition_incomplete";
        case SplitError::same_step_donor_read: return "same_step_donor_read";
    }
    return "unknown";
}

// Fail-closed: returns `SplitError::none` only for a legal split. Never throws.
[[nodiscard]] inline constexpr SplitError validate_causal_split(
    const CausalSplit& s) noexcept
{
    if (s.mtp_block_len < 1u || s.mtp_block_len > kMtpBlockMax) {
        return SplitError::mtp_block_out_of_range;
    }
    if (s.local_count == 0u) return SplitError::local_branch_empty;
    if (s.far_count > s.t) return SplitError::same_step_donor_read;
    if (s.far_count > s.local_start) return SplitError::donor_overlap;
    if (s.far_count < s.local_start) return SplitError::causal_gap;
    if (s.far_count + s.local_count != s.t + 1u) return SplitError::partition_incomplete;
    return SplitError::none;
}

inline constexpr bool is_valid_causal_split(const CausalSplit& s) noexcept {
    return validate_causal_split(s) == SplitError::none;
}

// Decode split: consumer-local `[max(0, t - S_recent + 1) .. t]`, donor-far `[0 .. ]`.
inline constexpr CausalSplit decode_split(std::uint32_t t,
                                          std::uint32_t s_recent = kSRecent,
                                          std::uint32_t mtp = 1u) noexcept {
    const std::uint32_t local_start = (t + 1u > s_recent) ? (t + 1u - s_recent) : 0u;
    return CausalSplit{t, local_start, local_start, t + 1u - local_start, mtp, false};
}

// Prefill split: consumer-local `[max(0, c_start - S_recent) .. i]`, far `[0 .. far_count-1]`.
inline constexpr CausalSplit prefill_split(std::uint32_t chunk_start, std::uint32_t i,
                                           std::uint32_t s_recent = kSRecent,
                                           std::uint32_t mtp = 1u) noexcept {
    const std::uint32_t local_start = (chunk_start > s_recent) ? (chunk_start - s_recent) : 0u;
    return CausalSplit{i, local_start, local_start, i + 1u - local_start, mtp, true};
}

// Inclusive last donor position; `kNoFar` (and lse_donor = -inf) when far_count == 0.
inline constexpr std::uint32_t kNoFar = 0xFFFFFFFFu;

inline constexpr std::uint32_t far_end_inclusive(const CausalSplit& s) noexcept {
    return s.far_count == 0u ? kNoFar : s.far_count - 1u;
}

static_assert(is_valid_causal_split(decode_split(6000u)));
static_assert(decode_split(6000u).local_start == 881u);
static_assert(decode_split(6000u).local_count == 5120u);
static_assert(decode_split(6000u).far_count == 881u);
static_assert(far_end_inclusive(decode_split(6000u)) == 880u);
static_assert(far_end_inclusive(decode_split(6000u)) < decode_split(6000u).t);
static_assert(is_valid_causal_split(decode_split(100u)));      // cold start
static_assert(decode_split(100u).far_count == 0u);
static_assert(far_end_inclusive(decode_split(100u)) == kNoFar);
static_assert(is_valid_causal_split(prefill_split(20000u, 20500u)));
static_assert(prefill_split(20000u, 20500u).far_count == 14880u);
static_assert(is_valid_causal_split(prefill_split(4096u, 4300u)));
static_assert(prefill_split(4096u, 4300u).far_count == 0u);

// ---------------------------------------------------------------------------
// 4. Exact online-LSE branch merge for the K4V2 `dpos` two-pass split
// ---------------------------------------------------------------------------

// FP64 accumulation, FP32 output. Only `-inf` denotes an empty branch; NaN / +Inf fail
// closed. `far_count == 0` requires `lse_donor == -inf` and returns the local branch
// verbatim (the donor `O` payload is unused by contract).
[[nodiscard]] inline bool merge_local_donor_online_lse(
    const float* o_local, float lse_local,
    const float* o_donor, float lse_donor,
    std::uint32_t far_count,
    float* o_out, float& lse_out,
    std::uint32_t dim = kHeadDim) noexcept
{
    if (o_local == nullptr || o_donor == nullptr || o_out == nullptr || dim == 0u) {
        return false;
    }
    if (std::isnan(lse_local) || std::isnan(lse_donor)) return false;
    if ((std::isinf(lse_local) && lse_local > 0.0f) ||
        (std::isinf(lse_donor) && lse_donor > 0.0f)) {
        return false;
    }
    const bool empty_l = std::isinf(lse_local) && lse_local < 0.0f;
    const bool empty_d = std::isinf(lse_donor) && lse_donor < 0.0f;
    if (empty_l && empty_d) return false;                       // no branch at all
    if (far_count == 0u && !empty_d) return false;              // contract mismatch
    if (far_count > 0u && empty_d) return false;                // donor LSE never written

    if (empty_d) {
        for (std::uint32_t d = 0; d < dim; ++d) {
            if (!std::isfinite(o_local[d])) return false;
            o_out[d] = o_local[d];
        }
        lse_out = lse_local;
        return true;
    }
    if (empty_l) {
        for (std::uint32_t d = 0; d < dim; ++d) {
            if (!std::isfinite(o_donor[d])) return false;
            o_out[d] = o_donor[d];
        }
        lse_out = lse_donor;
        return true;
    }

    const double ll = static_cast<double>(lse_local);
    const double ld = static_cast<double>(lse_donor);
    const double m = ll > ld ? ll : ld;
    const double wl = std::exp(ll - m);
    const double wd = std::exp(ld - m);
    const double denom = wl + wd;
    if (!(denom > 0.0) || !std::isfinite(denom)) return false;
    const double inv = 1.0 / denom;
    for (std::uint32_t d = 0; d < dim; ++d) {
        const double ol = static_cast<double>(o_local[d]);
        const double od = static_cast<double>(o_donor[d]);
        if (!std::isfinite(ol) || !std::isfinite(od)) return false;
        const double merged = (wl * ol + wd * od) * inv;
        if (!std::isfinite(merged)) return false;
        o_out[d] = static_cast<float>(merged);
    }
    lse_out = static_cast<float>(m + std::log(denom));
    return std::isfinite(lse_out);
}

// ---------------------------------------------------------------------------
// 4b. Dual `[SIM]` tolerance of the two-branch merge (`v2.1`)
// ---------------------------------------------------------------------------

// The merge above is FP64-exact. The residual comes from the **FP32 export of the two
// branch LSEs** (contract `pro7_ipc_protocol.hpp:107`): `dO/dlse = w_l w_d (O_l - O_d)`
// with `w_l w_d <= 1/4`, so an LSE of magnitude `|LSE|` contributes at most
// `0.5 * |O_l - O_d| * halfulp_f32(|LSE|)`. Hence the tolerance is NOT flat:
//   |logit| <= 8  -> 1e-6  (measured 2.09e-07, W121-C 2.15e-07), diffuse regime
//   |logit| <= 60 -> 2e-6  (measured 1.84e-06, W121-C 1.49e-06), |LSE| ~ 60,
//                            where one half-ulp is already 1.91e-06
inline constexpr float kMergeLogitModerate = 8.0f;
inline constexpr float kMergeLogitLarge    = 60.0f;
inline constexpr float kMergeTolModerate   = 1e-6f;
inline constexpr float kMergeTolLarge      = 2e-6f;

// Certified `max|dO|` budget for a given `max|logit|`; `-1.0f` means "outside the
// certified regime" (fail closed instead of throwing, like `validate_causal_split`).
[[nodiscard]] inline constexpr float merge_tolerance(float max_abs_logit) noexcept {
    if (!(max_abs_logit >= 0.0f)) return -1.0f;               // NaN / negative
    if (max_abs_logit <= kMergeLogitModerate) return kMergeTolModerate;
    if (max_abs_logit <= kMergeLogitLarge) return kMergeTolLarge;
    return -1.0f;
}

static_assert(merge_tolerance(0.0f) == kMergeTolModerate);
static_assert(merge_tolerance(kMergeLogitModerate) == kMergeTolModerate);
static_assert(merge_tolerance(kMergeLogitLarge) == kMergeTolLarge);
static_assert(merge_tolerance(60.5f) < 0.0f);
static_assert(merge_tolerance(-1.0f) < 0.0f);
static_assert(kMergeTolLarge == 2.0f * kMergeTolModerate);

// ---------------------------------------------------------------------------
// 5. Bit-exact BF16 helpers + `cpu_project_rows` kernel mirror
// ---------------------------------------------------------------------------

inline constexpr std::uint16_t kStep0DiagonalBits = 0x3F80u;  // BF16 1.0f

// Engine `lastkv::load()` step-0 identity pattern: diagonal 0x3F80, off-diagonal 0.
inline constexpr std::uint16_t step0_identity_bits(std::size_t flat_index,
                                                   std::uint32_t dim) noexcept {
    return (flat_index % (static_cast<std::size_t>(dim) + 1u) == 0u) ? kStep0DiagonalBits : 0u;
}

inline constexpr bool is_step0_identity_entry(std::size_t flat_index,
                                              std::uint32_t dim) noexcept {
    return step0_identity_bits(flat_index, dim) == kStep0DiagonalBits;
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline std::uint16_t f32_to_bf16_rne(float f) noexcept {
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

// `Y[r][n] = sum_k X[r][k] * B[k][n]`, X/Y FP32, B BF16 in `[k][n]` layout (Engine's host
// pack pre-transposes `m_k`, and `O @ M_v` is already `[k][n]`). One sequential IEEE-FMA
// chain per output in rising `k`, never reassociated -> bit-identical to the gfx1100
// kernel, which is what the init-time on-device self-check demands.
inline void cpu_project_rows_f32_bf16(const float* x, int rows,
                                      const std::uint16_t* b, float* y,
                                      std::uint32_t dim = kHeadDim) noexcept
{
    if (x == nullptr || b == nullptr || y == nullptr || rows <= 0 || dim == 0u) return;
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * dim;
        for (std::uint32_t n = 0; n < dim; ++n) {
            float acc = 0.0f;
            for (std::uint32_t k = 0; k < dim; ++k) {
                acc = std::fmaf(xr[k], bf16_to_f32(b[static_cast<std::size_t>(k) * dim + n]), acc);
            }
            y[static_cast<std::size_t>(r) * dim + n] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Compact hot-tier layout - byte-exact parity with Engine `compact_layout()`
// ---------------------------------------------------------------------------

// XTX hot row: K4V2 256 B + INT4 indexer 72 B.
inline constexpr std::uint64_t kHotRowBytes = 256ull + 72ull;
inline constexpr std::uint64_t kHotBudgetBytes = 131072ull * (8ull * kHotRowBytes);
// Wave-120 A reference points (B=1 solo totals) and their slack to the budget.
inline constexpr std::uint64_t kCompactTotal8to2l = 343932704ull;
inline constexpr std::uint64_t kCompactTotal8to1l = 343932776ull;
inline constexpr std::uint64_t kCompactSlack8to2l = 224ull;
inline constexpr std::uint64_t kCompactSlack8to1l = 152ull;
// Tightness ceilings certified by the Lean `v2_*` theorems.
inline constexpr std::uint64_t kTightness8to2l = 656ull;   // 2 token rows
inline constexpr std::uint64_t kTightness8to1l = 328ull;   // 1 token row

static_assert(kHotRowBytes == 328ull);
static_assert(kHotBudgetBytes == 343932928ull);
static_assert(kHotBudgetBytes - kCompactTotal8to2l == kCompactSlack8to2l);
static_assert(kHotBudgetBytes - kCompactTotal8to1l == kCompactSlack8to1l);
static_assert(kCompactSlack8to2l < kTightness8to2l);
static_assert(kCompactSlack8to1l < kTightness8to1l);

struct CompactLayout {
    std::array<std::uint64_t, 8> layer_byte_offset{};
    std::array<std::uint32_t, 8> layer_row_cap{};
    std::uint64_t matrix_bytes = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t slack_bytes = 0;
    bool within_budget = false;
};

// NOTE (v2 design finding): `M_idx` is a *device* matrix and is deliberately NOT charged
// to this hot-tier KV budget. Wave-120 A leaves only 224 B (8to2l) / 152 B (8to1l) of
// slack, so 32 KiB per consumer cannot fit here; `M_idx` lives in the separate
// post-freeze device buffer (<= 2.50 MiB inside the 224 MiB reserve). Consequently this
// planner keeps *exact* Wave-120 A parity and `total_bytes` is unchanged by v2.
inline constexpr CompactLayout compact_layout(Mode m, std::uint32_t donor_hot_rows,
                                              std::uint32_t batch = 1u) noexcept {
    CompactLayout cl;
    cl.matrix_bytes = std::uint64_t(num_consumers(m)) * kMkMvBytesPerConsumer;
    std::uint64_t next = cl.matrix_bytes;
    std::uint64_t rows_per_slot = 0;
    for (std::uint32_t q = 0; q < 8u; ++q) {
        cl.layer_row_cap[q] = is_consumer(m, q) ? static_cast<std::uint32_t>(kLocalWindowRows)
                                                : donor_hot_rows;
        cl.layer_byte_offset[q] = next;
        const std::uint64_t span = std::uint64_t(cl.layer_row_cap[q]) * kHotRowBytes;
        next += span;
        rows_per_slot += span;
    }
    cl.total_bytes = cl.matrix_bytes + std::uint64_t(batch) * rows_per_slot;
    cl.within_budget = cl.total_bytes <= kHotBudgetBytes;
    cl.slack_bytes = cl.within_budget ? (kHotBudgetBytes - cl.total_bytes) : 0ull;
    return cl;
}

// Solo reference points (donor_hot_rows from `plan(mode).hot_tokens_cap`).
inline constexpr CompactLayout compact_layout_solo(Mode m) noexcept {
    return compact_layout(m, m == Mode::to2l ? 506530u : 1007141u, 1u);
}

static_assert(compact_layout_solo(Mode::to2l).total_bytes == kCompactTotal8to2l);
static_assert(compact_layout_solo(Mode::to1l).total_bytes == kCompactTotal8to1l);
static_assert(compact_layout_solo(Mode::to2l).slack_bytes == kCompactSlack8to2l);
static_assert(compact_layout_solo(Mode::to1l).slack_bytes == kCompactSlack8to1l);
static_assert(compact_layout_solo(Mode::to2l).within_budget);
static_assert(compact_layout_solo(Mode::to1l).within_budget);
// B=4 reference points, per-slot donor cap from `plan(mode).hot_tokens_cap / 4`.
static_assert(compact_layout(Mode::to2l, 115112u, 4u).total_bytes == 343931392ull);
static_assert(compact_layout(Mode::to1l, 224905u, 4u).total_bytes == 343932448ull);

// ---------------------------------------------------------------------------
// 7. Additive trained-adapter contract (never weakens the strict step-0 gate)
// ---------------------------------------------------------------------------

inline constexpr std::string_view kStep0IdentityTrue  = "true";
inline constexpr std::string_view kStep0IdentityFalse = "false";
// Envelope: ||M - I||_F <= sqrt(dim)  and  ||M - I||_2 <= 1.0.
inline constexpr double kTrainedFrobeniusRmsCap = 1.0;
inline constexpr double kTrainedSpectralDeltaCap = 1.0;

// `step0_identity = "true"` must still be bit-exactly the identity of every matrix; the
// trained mode is an *additional* accepted state, never a relaxation of the strict one.
inline constexpr bool step0_identity_accepts(std::string_view step0_identity,
                                             bool strict_bits_ok) noexcept {
    if (step0_identity == kStep0IdentityTrue) return strict_bits_ok;
    if (step0_identity == kStep0IdentityFalse) return true;
    return false;
}

// ---------------------------------------------------------------------------
// 8. `alpha_logit` is loaded, checked as 0.0, and RESERVED (W121-C `[C]` finding 3)
// ---------------------------------------------------------------------------

// `v1`'s `ChunkBlendGate` blends the transition chunk `c-1` with `sigmoid(alpha_logit)`.
// The v2 two-way local/donor partition has **no transition chunk at all**, so there is
// nothing to blend. Contract:
//   * `alpha_logit` is STILL loaded and validated: shape `[H_kv = 1]`, FP32, finite,
//     and exactly `0.0` in the pure hard-split step-0 artifact (checked below);
//   * it is NOT applied — `applied == false` — and stays RESERVED for a future
//     *trained* soft-transition adapter. The hard split never gains a silent special
//     case, so a non-zero value fails closed instead of being quietly ignored;
//   * `far_lse_bias` (FP32 `[H_q]`) is the one adapter tensor the donor branch DOES
//     apply: it is added to the donor LSE before the merge.
inline constexpr std::uint32_t kAlphaLogitElems      = kKvHeads;      // [H_kv]
inline constexpr std::uint64_t kAlphaLogitBytes      = 4ull;          // FP32
inline constexpr float         kAlphaLogitStep0      = 0.0f;
inline constexpr bool          kAlphaLogitApplied    = false;         // reserved
inline constexpr bool          kFarLseBiasApplied    = true;

// Fail-closed: `true` only for the reserved `0.0` payload (both signed zeros compare
// equal; NaN and every non-zero value are rejected).
[[nodiscard]] inline constexpr bool alpha_logit_is_reserved(float alpha_logit) noexcept {
    return alpha_logit == kAlphaLogitStep0;
}

static_assert(kAlphaLogitElems == 1u && kAlphaLogitBytes == 4ull);
static_assert(alpha_logit_is_reserved(kAlphaLogitStep0));
static_assert(alpha_logit_is_reserved(-0.0f));
static_assert(!alpha_logit_is_reserved(1e-7f));
static_assert(!alpha_logit_is_reserved(-0.5f));
static_assert(!kAlphaLogitApplied && kFarLseBiasApplied);

}  // namespace hf::core_v8::lastkv_v2
