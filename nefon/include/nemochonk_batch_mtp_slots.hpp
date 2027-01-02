#pragma once

// Wave-82 Prio #1 Track B3: Pure-C++ Per-Slot Batch-MTP & DIG-MTP Isolation State Machine
//
// Zero CUDA/HIP dependencies: 100% unit-testable under ASan/UBSan/LSan on CPU.
// Wired into NemoChonkEngine behind NEFON_BATCH_MTP_ISOLATED (default 0).
//
// Enforces:
//   1. Disjoint per-slot MTP KV/IdxK slices across B in [1..8] (never aliases [0..W) across slots).
//   2. Per-slot DIG-MTP Sink+Ring cursor wrapping with 8-slot cyclic forward guard band
//      (so rejected speculative drafts never poison attention even across wrap-around at pos 120,000+).
//   3. Exact per-slot accept / reject / rollback for all 4 (acc/rej)^2 outcomes at B=2, K=1 (WY=0)
//      and B=4, K=0, advancing each slot's pos, GDP-H3 delta commit count, DSA cursor, and MTP DIG
//      cursor independently with zero cross-slot corruption.
//   4. Staggered EOS finish + immediate slot reuse with a fresh prompt while sibling slots stay active.
//   5. Fail-closed validation (no silent K reduction) and exact VRAM delta accounting matching
//      ZAI_W82_BATCH_DECODE_BLUEPRINT.md (<= +104 MiB total device delta for B=2, K=1, WY=0).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace hf {
namespace nemochonk {
namespace batch_mtp_iso {

inline constexpr int kMaxSlots = 8;
inline constexpr int kMaxSpecM = 16;
inline constexpr int kMaxDraftK = 4;
inline constexpr int kDigGuardSlots = 8;
inline constexpr int kDigDefaultSinkLarge = 256;
inline constexpr int kMinHotVramTokens = 65536;
inline constexpr int kMaxHotVramTokens = 2097152;

// Core v7 exact architecture constants used by VRAM/delta-fit audits.
inline constexpr int kNumGdpLayers = 32;
inline constexpr int kGdpVHeads = 24;
inline constexpr int kGdpQkHeads = 24;
inline constexpr int kGdpDk = 128;
inline constexpr int kGdpDv = 64;
inline constexpr int kGdpR = 3;
inline constexpr int kGdpConvStateLen = 3;
inline constexpr int kGdpC =
    kGdpQkHeads * kGdpDk + kGdpQkHeads * kGdpR * kGdpDk + kGdpVHeads * kGdpR * kGdpDv; // 16896
inline constexpr int kNumDsaLayers = 8;
inline constexpr int kModelDim = 3072;
inline constexpr int kVocabSize = 131072;
inline constexpr int kVerifyBufRows = 8;
inline constexpr int kArgmaxStage1Chunks = 128;
inline constexpr int kNumV4L3Pairs = 8;
inline constexpr size_t kDsaKvRowBytes = 256ULL;
inline constexpr size_t kDsaIdxRowBytesI4 = 72ULL;

inline constexpr size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// ============================================================================
// Pure DIG-MTP Sink+Ring Helpers (byte-exact parity with w78_t3a policy)
// ============================================================================

inline int dig_resolve_sink(
    int window, bool dig_active, bool batch_slab, const char* env_val) noexcept
{
    if (!dig_active || batch_slab || window <= 0) return 0;
    const int def_sink = (window > 2048) ? kDigDefaultSinkLarge : 0;
    int req = def_sink;
    if (env_val && env_val[0] != '\0') {
        char* endp = nullptr;
        const long long v = std::strtoll(env_val, &endp, 10);
        if (endp != env_val && *endp == '\0') {
            req = static_cast<int>(std::clamp<long long>(v, 0, 65536));
        }
    }
    const int max_sink = std::max(0, std::min(window / 2, window - 256));
    return std::clamp(req, 0, max_sink);
}

inline constexpr int dig_eff_guard(int slice_cap, int sink, bool is_ring) noexcept {
    const int s = (sink > 0 && sink < slice_cap) ? sink : 0;
    const int ring = slice_cap - s;
    return (is_ring && ring > kDigGuardSlots) ? kDigGuardSlots : 0;
}

inline constexpr int dig_phys_slot(int logical_pos, int slice_cap, int sink) noexcept {
    if (slice_cap <= 0 || logical_pos < 0) return 0;
    const int s = (sink > 0 && sink < slice_cap) ? sink : 0;
    if (logical_pos < s) return logical_pos;
    const int ring = slice_cap - s;
    return s + ((logical_pos - s) % ring);
}

inline constexpr bool dig_slot_is_valid(
    int local_slot, int base_logical_pos, int slice_cap, int sink, int guard,
    int valid_floor_pos = 0) noexcept
{
    if (slice_cap <= 0 || base_logical_pos < 0 || local_slot < 0 ||
        local_slot >= slice_cap || local_slot > base_logical_pos) {
        return false;
    }
    const int s = (sink > 0 && sink < slice_cap) ? sink : 0;
    if (local_slot < s) {
        return valid_floor_pos <= 0 || local_slot >= valid_floor_pos;
    }
    const int ring = slice_cap - s;
    const int g = (guard > 0 && guard < ring) ? guard : 0;
    const int base_u = (base_logical_pos >= s) ? ((base_logical_pos - s) % ring) : 0;
    const int u = local_slot - s;
    int fwd = u - base_u;
    if (fwd < 0) fwd += ring;
    if (g > 0 && base_logical_pos + g >= slice_cap && fwd >= 1 && fwd <= g) {
        return false;
    }
    if (valid_floor_pos > 0) {
        int diff = base_u - u;
        if (diff < 0) diff += ring;
        const int mapped = base_logical_pos - diff;
        if (mapped < s || mapped < valid_floor_pos || mapped > base_logical_pos) {
            return false;
        }
    }
    return true;
}

inline constexpr int dig_mqa_topk(
    int slice_cap, int topk, int sink, bool dig_active, bool is_ring) noexcept
{
    if (!dig_active) return topk;
    if (is_ring && slice_cap <= topk) {
        const int g = dig_eff_guard(slice_cap, sink, is_ring);
        return std::max(1, slice_cap - g);
    }
    return std::min(topk, slice_cap);
}

// ============================================================================
// Exact VRAM Delta & GDP Delta-Fit Accounting (ZAI_W82_BATCH_DECODE_BLUEPRINT)
// ============================================================================

struct BatchMtpVramConfig {
    int max_batch_slots = 2;
    int batch_mtp_k = 1;
    int verify_k_max = 3;
    int dig_window = 2048;
    bool v4_enabled = false;
    bool wy_shadow_enabled = false;
    bool zerosync_bridge_active = false;
    bool gpu_topk_logprobs = false;
    size_t batch_decode_pkt_bytes = 1280ULL;
    size_t batch_mtp_ctrl_bytes = 768ULL; // alignas(256) BatchMtpDraftCtrl
    size_t gpu_sample_row_out_bytes = 16ULL;
    size_t topk_logprob_row_out_bytes = 256ULL;
    size_t vocab_size = size_t(kVocabSize);
    size_t hidden_dim = size_t(kModelDim);
};

struct BatchMtpDeltaFit {
    bool fits = false;
    bool use_wy_alias = false;
    int m_spec = 0;
    int max_drafts = 0;
    int gdp_ring_slots = 0;
    int idle_slots = 0;
    int wy_max_m = 0;
    size_t canonical_full_need_bytes = 0;
    size_t canonical_idle_avail_bytes = 0;
    size_t v4_delta_slab_bytes = 0;
};

struct BatchMtpVramBreakdown {
    size_t pre_hot_arena_delta_bytes = 0;
    size_t post_hot_arena_delta_bytes = 0;
    size_t outside_arena_delta_bytes = 0;
    size_t total_device_delta_bytes = 0;
    double pre_hot_mib = 0.0;
    double post_hot_mib = 0.0;
    double outside_mib = 0.0;
    double total_mib = 0.0;
    BatchMtpDeltaFit fit{};
};

inline constexpr size_t compute_wy_arena_bytes(int max_m) noexcept {
    if (max_m <= 0) return 0ULL;
    const size_t hv = size_t(kGdpVHeads);
    const size_t n = size_t(max_m) * size_t(kGdpR);
    const size_t m = size_t(max_m);
    const size_t scratch =
        align256(hv * n * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * size_t(kGdpDv) * sizeof(float)) +
        align256(hv * m * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * n * sizeof(double)) +
        align256(hv * n * sizeof(double)) +
        align256(hv * m * sizeof(double)) +
        align256(hv * n * sizeof(double));
    const size_t commit_per_layer =
        align256(hv * n * size_t(kGdpDk) * sizeof(float)) +
        align256(hv * n * size_t(kGdpDv) * sizeof(float)) +
        align256(hv * n * sizeof(double));
    const size_t qkv_hist =
        size_t(kNumGdpLayers) * m * size_t(kGdpC) * sizeof(float);
    return scratch + size_t(kNumGdpLayers) * commit_per_layer + qkv_hist;
}

inline constexpr size_t compute_v4_draft_delta_layer_bytes(int max_drafts) noexcept {
    if (max_drafts <= 0) return 0ULL;
    const size_t d = size_t(max_drafts);
    return align256(d * size_t(kGdpVHeads) * size_t(kGdpR) * size_t(kGdpDk) * sizeof(float)) +
           align256(d * size_t(kGdpVHeads) * size_t(kGdpR) * size_t(kGdpDv) * sizeof(float)) +
           align256(d * size_t(kGdpVHeads) * sizeof(float)) +
           align256(d * size_t(kGdpC) * sizeof(float));
}

inline constexpr BatchMtpDeltaFit compute_batch_mtp_delta_fit(
    int max_batch_slots, int req_k, int verify_k_max, bool wy_shadow_enabled, bool v4_enabled) noexcept
{
    BatchMtpDeltaFit f{};
    if (max_batch_slots <= 1 || req_k <= 0) return f;
    f.m_spec = max_batch_slots * (req_k + 1);
    f.max_drafts = max_batch_slots * req_k;
    const int ordinary_ring = std::clamp(verify_k_max + 1, 2, 17);
    f.gdp_ring_slots = std::max(ordinary_ring, max_batch_slots);
    f.idle_slots = f.gdp_ring_slots - max_batch_slots;

    if (f.m_spec > kMaxSpecM || f.max_drafts > 16) {
        return f;
    }

    const size_t ssm_bytes_per_slot =
        size_t(kNumGdpLayers) * size_t(kGdpVHeads) * size_t(kGdpDv) * size_t(kGdpDk) * sizeof(float);
    const size_t d = size_t(f.max_drafts);
    const size_t kn_b = align256(d * size_t(kGdpVHeads) * size_t(kGdpR) * size_t(kGdpDk) * sizeof(float));
    const size_t dv_b = align256(d * size_t(kGdpVHeads) * size_t(kGdpR) * size_t(kGdpDv) * sizeof(float));
    const size_t g_b  = align256(d * size_t(kGdpVHeads) * sizeof(float));
    const size_t q_b  = align256(d * size_t(kGdpC) * sizeof(float));
    f.canonical_full_need_bytes = size_t(kNumGdpLayers) * (kn_b + dv_b + g_b + q_b);
    f.canonical_idle_avail_bytes =
        (f.idle_slots > 0) ? (size_t(f.idle_slots) * ssm_bytes_per_slot) : 0ULL;

    const int wy_bmtp_m = (req_k >= 2) ? std::min(17, f.max_drafts) : 0;
    f.wy_max_m = wy_shadow_enabled ? std::max(std::clamp(verify_k_max + 1, 2, 17), wy_bmtp_m) : 0;

    if (f.idle_slots > 0 && f.canonical_full_need_bytes <= f.canonical_idle_avail_bytes) {
        f.fits = true;
        f.use_wy_alias = false;
    } else if (wy_shadow_enabled && f.wy_max_m > 0) {
        const size_t hv = size_t(kGdpVHeads);
        const size_t n = size_t(f.wy_max_m) * size_t(kGdpR);
        const size_t wy_cc_per_l =
            align256(hv * n * size_t(kGdpDk) * sizeof(float)) +
            align256(hv * n * size_t(kGdpDv) * sizeof(float)) +
            align256(hv * n * sizeof(double));
        const size_t wy_qkv_per_l = size_t(f.wy_max_m) * size_t(kGdpC) * sizeof(float);
        if ((kn_b + dv_b + g_b) <= wy_cc_per_l && q_b <= wy_qkv_per_l) {
            f.fits = true;
            f.use_wy_alias = true;
        }
    }

    if (f.fits && v4_enabled) {
        f.v4_delta_slab_bytes =
            size_t(kNumV4L3Pairs) * compute_v4_draft_delta_layer_bytes(f.max_drafts);
    }
    return f;
}

inline constexpr BatchMtpVramBreakdown compute_batch_mtp_vram_delta(
    const BatchMtpVramConfig& cfg) noexcept
{
    BatchMtpVramBreakdown out{};
    const int B = cfg.max_batch_slots;
    const int K = cfg.batch_mtp_k;
    if (B <= 1) return out;

    const int ordinary_ring = std::clamp(cfg.verify_k_max + 1, 2, 17);
    const int ring_slots = std::max(ordinary_ring, B);
    const size_t gdp_ssm_per_slot =
        size_t(kNumGdpLayers) * size_t(kGdpVHeads) * size_t(kGdpDv) * size_t(kGdpDk) * sizeof(float); // 25,165,824
    const size_t gdp_conv_per_slot =
        size_t(kNumGdpLayers) * size_t(kGdpC) * size_t(kGdpConvStateLen) * sizeof(float); // 6,488,064
    const size_t gdp_slot_bytes = gdp_ssm_per_slot + gdp_conv_per_slot; // 31,653,888 (30.1875 MiB)

    // DeltaLog row layout (nemochonk_kernels.cuh:671-697): kn + dv + g_exp + qkv_raw = 122,976 B
    constexpr size_t kDeltaLogRowBytes = 122976ULL;
    const size_t deltalog_bytes =
        size_t(kNumGdpLayers) * size_t(std::max(0, ordinary_ring - 1)) * kDeltaLogRowBytes; // 11,805,696 B at ring=4

    out.pre_hot_arena_delta_bytes = size_t(ring_slots - 1) * gdp_slot_bytes - deltalog_bytes;

    // Under V4, B=1 disables WY; B>1 with WY enabled forces batch-only WY (adds WY arena bytes).
    const int wy_bmtp_m = (K >= 2 && B * (K + 1) <= kMaxSpecM && B * K <= 16)
        ? std::min(17, B * K) : 0;
    const int wy_max_m = cfg.wy_shadow_enabled
        ? std::max(std::clamp(cfg.verify_k_max + 1, 2, 17), wy_bmtp_m)
        : 0;
    if (cfg.v4_enabled && cfg.wy_shadow_enabled) {
        out.pre_hot_arena_delta_bytes += compute_wy_arena_bytes(wy_max_m);
    }

    // Post-hot arena delta: DIG-MTP W<=2048 stays inside arena and grows from 1 -> B slices.
    if (K > 0 && cfg.dig_window > 0 && cfg.dig_window <= 2048) {
        out.post_hot_arena_delta_bytes =
            size_t(B - 1) * size_t(cfg.dig_window) * (kDsaIdxRowBytesI4 + kDsaKvRowBytes);
    }

    // Outside-arena deltas.
    if (!cfg.zerosync_bridge_active) {
        out.outside_arena_delta_bytes += cfg.batch_decode_pkt_bytes;
    }
    if (cfg.v4_enabled) {
        constexpr size_t kV4SsmPerSlot =
            size_t(kNumV4L3Pairs) * size_t(kGdpVHeads) * size_t(kGdpDv) * size_t(kGdpDk) * sizeof(float); // 6,291,456
        constexpr size_t kV4ConvPerSlot =
            size_t(kNumV4L3Pairs) * size_t(kGdpC) * size_t(kGdpConvStateLen) * sizeof(float); // 1,622,016
        constexpr size_t kV4SlotBytes = kV4SsmPerSlot + kV4ConvPerSlot; // 7,913,472 (7.546875 MiB)
        constexpr size_t kV4GhostM0Bytes = size_t(kNumV4L3Pairs) * kDeltaLogRowBytes; // 983,808 B
        out.outside_arena_delta_bytes += size_t(ring_slots - 1) * kV4SlotBytes - kV4GhostM0Bytes;
    }

    if (K > 0) {
        out.fit = compute_batch_mtp_delta_fit(B, K, cfg.verify_k_max, cfg.wy_shadow_enabled, cfg.v4_enabled);
        const int m_spec = B * (K + 1);
        const size_t b_h_bytes = size_t(B) * cfg.hidden_dim * sizeof(float);
        const size_t cat_bytes = size_t(m_spec) * size_t(2) * cfg.hidden_dim * sizeof(float);
        out.outside_arena_delta_bytes +=
            6ULL * b_h_bytes + cat_bytes +
            size_t(kMaxSlots) * (sizeof(int32_t) + sizeof(float) + sizeof(int32_t)) +
            cfg.batch_mtp_ctrl_bytes +
            size_t(kMaxSpecM) * 2ULL * sizeof(float);
        if (m_spec > kVerifyBufRows) {
            const size_t ms = size_t(m_spec);
            out.outside_arena_delta_bytes +=
                ms * cfg.vocab_size * sizeof(float) +
                ms * cfg.hidden_dim * sizeof(float) +
                ms * size_t(kArgmaxStage1Chunks) * (sizeof(float) + sizeof(int32_t)) +
                ms * sizeof(int32_t) +
                ms * cfg.gpu_sample_row_out_bytes;
            if (cfg.gpu_topk_logprobs) {
                out.outside_arena_delta_bytes +=
                    ms * cfg.topk_logprob_row_out_bytes + ms * sizeof(int32_t);
            }
        }
        if (cfg.v4_enabled && out.fit.fits) {
            out.outside_arena_delta_bytes += out.fit.v4_delta_slab_bytes;
        }
        if (cfg.dig_window > 2048) {
            out.outside_arena_delta_bytes +=
                size_t(B - 1) * size_t(cfg.dig_window) * (kDsaIdxRowBytesI4 + kDsaKvRowBytes);
        }
    }

    out.total_device_delta_bytes =
        out.pre_hot_arena_delta_bytes +
        out.post_hot_arena_delta_bytes +
        out.outside_arena_delta_bytes;
    constexpr double kInvMiB = 1.0 / (1024.0 * 1024.0);
    out.pre_hot_mib = double(out.pre_hot_arena_delta_bytes) * kInvMiB;
    out.post_hot_mib = double(out.post_hot_arena_delta_bytes) * kInvMiB;
    out.outside_mib = double(out.outside_arena_delta_bytes) * kInvMiB;
    out.total_mib = double(out.total_device_delta_bytes) * kInvMiB;
    return out;
}

// ============================================================================
// Per-Slot Batch-MTP & DIG-MTP Isolation State Machine
// ============================================================================

struct SlotMtpState {
    bool active = false;
    bool eos_finished = false;
    uint64_t generation = 0;

    int32_t dsa_prefix_len = 0;
    int32_t dsa_suffix_len = 0;
    int32_t dsa_logical_pos = 0;

    int32_t mtp_prefix_len = 0;
    int32_t mtp_logical_pos = 0;
    int32_t mtp_suffix_len = 0;
    int32_t mtp_suffix_valid = 0;
    int32_t mtp_valid_floor = 0;

    int32_t mtp_phys_base = 0;
    int32_t mtp_slice_cap = 0;
    int32_t mtp_dig_sink = 0;
    int32_t mtp_dig_guard = 0;
    bool mtp_dig_ring = false;

    int32_t last_draft_k = 0;
    int32_t last_accepted = 0;
    int32_t pending_mtp_write_pos[kMaxDraftK + 1] = {};
    int32_t pending_mtp_logical_pos[kMaxDraftK + 1] = {};

    uint8_t lora_phase = 0;
    float last_draft_prob = 1.0f;
    bool last_draft_prob_valid = false;
    bool dice_valid = false;
    uint64_t dice_seed = 0ULL;
    float dice_temp = 0.0f;

    int64_t committed_tokens = 0;
    int64_t rejected_drafts = 0;
};

class BatchMtpSlotStateManager {
public:
    struct Config {
        int max_batch_slots = 1;
        int max_draft_k = 0;
        int mtp_kv_cap = 0;
        int mtp_idx_cap = 0;
        int dsa_slot_cap = 0;
        int dig_window = 0;
        int dig_sink = 0;
        bool dig_active = false;
        bool slab_mode = false;
        bool isolated_mode = false;
        // Wave-143-C: W142-A Elastic-12 keeps M = B + sum(K_b) <= 12 with any individual K_b in
        // {0..4}, so `max_draft_k` is a per-slot BUDGET, not a per-slot cap. These three knobs express
        // the real invariant; all-zero reproduces the pre-W143-C manager exactly. Appended at the end
        // so existing aggregate initialisers of Config keep their positional meaning.
        int per_slot_max_draft_k = 0;  // hard per-slot cap; 0 => max_draft_k
        int max_total_drafts = 0;      // per-step draft budget; 0 => B * per-slot cap
        int max_packed_m = 0;          // packed row cap; 0 => kMaxSpecM
    };

    struct DraftPlan {
        bool ok = false;
        int32_t active_k[kMaxSlots] = {};
        int32_t mtp_write_pos[kMaxSlots] = {};
        int32_t mtp_logical_pos[kMaxSlots] = {};
        int32_t row_lens[kMaxSlots] = {};
        int32_t row_last_pos[kMaxSlots] = {};
        int32_t prefix_lens[kMaxSlots] = {};
        int32_t slot_phys_base[kMaxSlots] = {};
        int32_t suffix_lens[kMaxSlots] = {};
        std::string error;
    };

    struct VerifyPlan {
        bool ok = false;
        bool all_mtp_fit = false;
        int total_m = 0;
        int total_drafts = 0;
        int32_t row_off[kMaxSlots] = {};
        int32_t slot_dk[kMaxSlots] = {};
        int32_t slot_draft_base[kMaxSlots] = {};
        bool slot_mtp_fit[kMaxSlots] = {};
        int32_t draft_delta_idx[kMaxSpecM] = {};
        int32_t row_k_idx[kMaxSpecM] = {};
        int32_t row_slot_ids[kMaxSpecM] = {};
        int32_t mtp_write_pos[kMaxSpecM] = {};
        int32_t mtp_logical_pos[kMaxSpecM] = {};
        std::string error;
    };

    struct CommitResult {
        bool ok = false;
        int32_t accepted[kMaxSlots] = {};
        int32_t advanced[kMaxSlots] = {};
        int32_t gdp_commit_deltas[kMaxSlots] = {};
        int32_t rejected_draft_count[kMaxSlots] = {};
        bool mtp_updated[kMaxSlots] = {};
        bool eos_marked[kMaxSlots] = {};
        std::string error;
    };

    BatchMtpSlotStateManager() { reset_all(); }

    void configure(const Config& cfg) noexcept {
        cfg_ = cfg;
        const int cap_min = std::min(cfg_.mtp_kv_cap, cfg_.mtp_idx_cap);
        if (cfg_.dig_active && cfg_.dig_window > 0) {
            slice_cap_ = cfg_.dig_window;
            dig_sink_ = std::clamp(cfg_.dig_sink, 0, std::max(0, std::min(slice_cap_ / 2, slice_cap_ - 256)));
            dig_guard_ = dig_eff_guard(slice_cap_, dig_sink_, /*is_ring=*/true);
        } else {
            const int b = std::max(1, cfg_.max_batch_slots);
            slice_cap_ = (cap_min > 0) ? (cap_min / b) : 0;
            if (cfg_.dsa_slot_cap > 0 && slice_cap_ > 0) {
                slice_cap_ = std::min(slice_cap_, cfg_.dsa_slot_cap);
            }
            dig_sink_ = 0;
            dig_guard_ = 0;
        }
        reset_all();
    }

    const Config& config() const noexcept { return cfg_; }
    int mtp_slice_cap() const noexcept { return slice_cap_; }
    int dig_sink() const noexcept { return dig_sink_; }
    int dig_guard() const noexcept { return dig_guard_; }
    bool dig_ring_active() const noexcept { return cfg_.dig_active && cfg_.dig_window > 0; }

    // Wave-143-C: the three derived limits. With the new Config fields all zero they are exactly the
    // pre-W143-C values (per-slot == max_draft_k, budget == B * cap, packed M == kMaxSpecM).
    int slot_draft_k_cap() const noexcept {
        const int cap = (cfg_.per_slot_max_draft_k > 0) ? cfg_.per_slot_max_draft_k : cfg_.max_draft_k;
        return std::clamp(cap, 0, kMaxDraftK);
    }
    int draft_budget() const noexcept {
        if (cfg_.max_total_drafts > 0) return std::min(cfg_.max_total_drafts, kMaxSpecM);
        return std::min(cfg_.max_batch_slots * slot_draft_k_cap(), kMaxSpecM);
    }
    int packed_m_cap() const noexcept {
        if (cfg_.max_packed_m > 0) return std::clamp(cfg_.max_packed_m, 1, kMaxSpecM);
        return kMaxSpecM;
    }

    bool validate_config(std::string* err = nullptr) const {
        auto fail = [&](const char* msg) {
            if (err) *err = msg;
            return false;
        };
        if (cfg_.max_batch_slots < 1 || cfg_.max_batch_slots > kMaxSlots) {
            return fail("max_batch_slots out of [1, 8]");
        }
        if (cfg_.max_draft_k < 0 || cfg_.max_draft_k > kMaxDraftK) {
            return fail("max_draft_k out of [0, 4]");
        }
        if (cfg_.per_slot_max_draft_k < 0 || cfg_.per_slot_max_draft_k > kMaxDraftK) {
            return fail("per_slot_max_draft_k out of [0, 4]");
        }
        if (cfg_.per_slot_max_draft_k > 0 && cfg_.per_slot_max_draft_k < cfg_.max_draft_k) {
            return fail("per_slot_max_draft_k below the max_draft_k budget");
        }
        if (cfg_.max_packed_m < 0 || cfg_.max_packed_m > kMaxSpecM) {
            return fail("max_packed_m out of [0, 16]");
        }
        if (cfg_.isolated_mode && cfg_.max_draft_k > 0) {
            // Wave-143-C: an asymmetric per-slot cap (W142-A Elastic-12) is acknowledged only when the
            // step can actually place its worst legal plan: B pending rows + the full draft budget.
            if (cfg_.per_slot_max_draft_k > 0) {
                if (cfg_.max_batch_slots + draft_budget() > packed_m_cap()) {
                    return fail("B + draft budget exceeds max_packed_m");
                }
            }
            // Four K4-capable slots share 12 drafts. plan_verify_step checks actual packed M.
            if (!(cfg_.max_batch_slots == 4 && cfg_.max_draft_k == 4) &&
                cfg_.max_batch_slots * (cfg_.max_draft_k + 1) > kMaxSpecM) {
                return fail("B*(K+1) exceeds MAX_BATCH_SPEC_M=16");
            }
            if (dig_ring_active()) {
                const int64_t need = int64_t(cfg_.max_batch_slots) * int64_t(cfg_.dig_window);
                if (cfg_.dig_window < 256) {
                    return fail("dig_window must be >= 256");
                }
                if (cfg_.mtp_kv_cap < need || cfg_.mtp_idx_cap < need) {
                    return fail("DIG-MTP isolated mode requires mtp_kv_cap and mtp_idx_cap >= B * dig_window");
                }
                if (dig_sink_ < 0 || dig_sink_ >= slice_cap_) {
                    return fail("dig_sink out of [0, slice_cap)");
                }
                if (!audit_disjoint_slices(0)) {
                    return fail("DIG-MTP per-slot slices overlap or exceed cache capacity");
                }
            } else {
                const int cap_min = std::min(cfg_.mtp_kv_cap, cfg_.mtp_idx_cap);
                if (cap_min < cfg_.max_batch_slots || slice_cap_ <= 0) {
                    return fail("linear MTP isolated mode requires positive per-slot slice capacity");
                }
            }
        }
        return true;
    }

    void reset_all() noexcept {
        for (int s = 0; s < kMaxSlots; ++s) {
            const uint64_t next_gen = slots_[size_t(s)].generation + 1ULL;
            slots_[size_t(s)] = SlotMtpState{};
            slots_[size_t(s)].generation = next_gen;
            slots_[size_t(s)].mtp_slice_cap = slice_cap_;
            slots_[size_t(s)].mtp_dig_sink = dig_sink_;
            slots_[size_t(s)].mtp_dig_guard = dig_guard_;
            slots_[size_t(s)].mtp_dig_ring = dig_ring_active();
            slots_[size_t(s)].mtp_phys_base = (dig_ring_active() || cfg_.slab_mode) ? (s * slice_cap_) : 0;
        }
    }

    bool slot_in_bounds(int slot) const noexcept {
        return slot >= 0 && slot < cfg_.max_batch_slots && slot < kMaxSlots;
    }

    int slot_slice_begin(int slot, int mtp_prefix_len = 0) const noexcept {
        if (!slot_in_bounds(slot)) return -1;
        if (dig_ring_active() || cfg_.slab_mode) {
            return slot * slice_cap_;
        }
        return mtp_prefix_len + slot * slice_cap_;
    }

    int slot_slice_end(int slot, int mtp_prefix_len = 0) const noexcept {
        if (!slot_in_bounds(slot)) return -1;
        return slot_slice_begin(slot, mtp_prefix_len) + slice_cap_;
    }

    bool audit_disjoint_slices(int mtp_prefix_len = 0) const noexcept {
        const int cap_min = std::min(cfg_.mtp_kv_cap, cfg_.mtp_idx_cap);
        if (slice_cap_ <= 0 || cap_min <= 0) return false;
        const int B = cfg_.max_batch_slots;
        for (int i = 0; i < B; ++i) {
            const int b0 = slot_slice_begin(i, mtp_prefix_len);
            const int e0 = slot_slice_end(i, mtp_prefix_len);
            if (b0 < 0 || e0 <= b0 || e0 > cap_min) return false;
            for (int j = i + 1; j < B; ++j) {
                const int b1 = slot_slice_begin(j, mtp_prefix_len);
                const int e1 = slot_slice_end(j, mtp_prefix_len);
                if (b0 < e1 && b1 < e0) return false;
            }
        }
        return true;
    }

    int mtp_global_phys_slot(int slot, int logical_pos, int mtp_prefix_len = 0) const noexcept {
        if (!slot_in_bounds(slot) || slice_cap_ <= 0 || logical_pos < 0) return -1;
        if (dig_ring_active()) {
            const int local = dig_phys_slot(logical_pos, slice_cap_, dig_sink_);
            return slot * slice_cap_ + local;
        }
        if (cfg_.slab_mode) {
            if (logical_pos >= slice_cap_) return -1;
            return slot * slice_cap_ + logical_pos;
        }
        const int cap_min = std::min(cfg_.mtp_kv_cap, cfg_.mtp_idx_cap);
        const int p = mtp_prefix_len + slot * slice_cap_ + logical_pos;
        return (p >= 0 && p < cap_min) ? p : -1;
    }

    int mtp_local_score_pos(int logical_pos, int mtp_prefix_len = 0) const noexcept {
        if (logical_pos < 0) return 0;
        if (dig_ring_active()) {
            return std::min(logical_pos, std::max(0, slice_cap_ - 1));
        }
        return (cfg_.slab_mode ? 0 : mtp_prefix_len) + logical_pos;
    }

    bool slot_can_use_linear_draft_graph(int slot, int chain_k) const noexcept {
        if (!slot_in_bounds(slot)) return false;
        if (!dig_ring_active() && !cfg_.slab_mode) return true;
        // Multi-step graph kernel (batch_mtp_draft_step_advance_and_gate_kernel) increments
        // write_pos linearly and does not advance row_last_pos. Keep chain_k > 1 eager in
        // DIG/slab isolated mode, and keep any DIG wrap boundary eager even for chain_k == 1.
        if (chain_k > 1) return false;
        if (!dig_ring_active()) return true;
        const SlotMtpState& st = slots_[size_t(slot)];
        return (st.mtp_logical_pos >= dig_sink_) && (st.mtp_logical_pos + chain_k < slice_cap_);
    }

    void fork_slot_from_live(int slot, int prefix_len, int mtp_kv_pos, uint8_t lora_phase) noexcept {
        if (!slot_in_bounds(slot)) return;
        SlotMtpState& st = slots_[size_t(slot)];
        const uint64_t next_gen = st.generation + 1ULL;
        st = SlotMtpState{};
        st.active = true;
        st.eos_finished = false;
        st.generation = next_gen;
        st.dsa_prefix_len = std::max(0, prefix_len);
        st.dsa_suffix_len = 0;
        st.dsa_logical_pos = st.dsa_prefix_len;
        st.mtp_prefix_len = dig_ring_active() ? 0 : std::max(0, mtp_kv_pos);
        st.mtp_logical_pos = dig_ring_active() ? std::max(0, mtp_kv_pos) : 0;
        st.mtp_suffix_len = dig_ring_active() ? st.mtp_logical_pos : 0;
        st.mtp_suffix_valid = dig_ring_active() ? st.mtp_logical_pos : 0;
        st.mtp_valid_floor = 0;
        st.mtp_slice_cap = slice_cap_;
        st.mtp_dig_sink = dig_sink_;
        st.mtp_dig_guard = dig_guard_;
        st.mtp_dig_ring = dig_ring_active();
        st.mtp_phys_base = slot_slice_begin(slot, st.mtp_prefix_len);
        st.lora_phase = (lora_phase <= 2u) ? lora_phase : 2u;
    }

    void reset_slot_for_fresh_prompt(int slot, int prompt_len, uint8_t initial_phase = 0u) noexcept {
        if (!slot_in_bounds(slot)) return;
        SlotMtpState& st = slots_[size_t(slot)];
        const uint64_t next_gen = st.generation + 1ULL;
        const int plen = std::max(0, prompt_len);
        st = SlotMtpState{};
        st.active = true;
        st.eos_finished = false;
        st.generation = next_gen;
        st.dsa_prefix_len = 0;
        st.dsa_suffix_len = plen;
        st.dsa_logical_pos = plen;
        st.mtp_prefix_len = 0;
        st.mtp_logical_pos = std::max(0, plen - 1);
        st.mtp_suffix_len = st.mtp_logical_pos;
        st.mtp_suffix_valid = st.mtp_logical_pos;
        st.mtp_valid_floor = 0;
        st.mtp_slice_cap = slice_cap_;
        st.mtp_dig_sink = dig_sink_;
        st.mtp_dig_guard = dig_guard_;
        st.mtp_dig_ring = dig_ring_active();
        st.mtp_phys_base = slot_slice_begin(slot, 0);
        st.lora_phase = (initial_phase <= 2u) ? initial_phase : 2u;
    }

    void mark_slot_eos(int slot) noexcept {
        if (!slot_in_bounds(slot)) return;
        SlotMtpState& st = slots_[size_t(slot)];
        st.active = false;
        st.eos_finished = true;
        st.last_draft_k = 0;
        st.last_draft_prob = 1.0f;
        st.last_draft_prob_valid = false;
    }

    void sync_slot_cursors(int slot, int dsa_prefix_len, int dsa_suffix_len, int mtp_suffix_len) noexcept {
        if (!slot_in_bounds(slot)) return;
        SlotMtpState& st = slots_[size_t(slot)];
        const int mtp_pfx = (dig_ring_active() || cfg_.slab_mode) ? 0 : std::max(0, dsa_prefix_len - 1);
        if (!st.active && !st.eos_finished) {
            st.active = true;
            st.generation += 1ULL;
        }
        st.dsa_prefix_len = std::max(0, dsa_prefix_len);
        st.dsa_suffix_len = std::max(0, dsa_suffix_len);
        st.dsa_logical_pos = st.dsa_prefix_len + st.dsa_suffix_len;
        st.mtp_prefix_len = mtp_pfx;
        st.mtp_suffix_len = std::max(0, mtp_suffix_len);
        st.mtp_logical_pos = (dig_ring_active() || cfg_.slab_mode) ? st.mtp_suffix_len : (mtp_pfx + st.mtp_suffix_len);
        st.mtp_slice_cap = slice_cap_;
        st.mtp_dig_sink = dig_sink_;
        st.mtp_dig_guard = dig_guard_;
        st.mtp_dig_ring = dig_ring_active();
        st.mtp_phys_base = slot_slice_begin(slot, mtp_pfx);
    }

    void set_slot_phase(int slot, uint8_t phase) noexcept {
        if (!slot_in_bounds(slot)) return;
        slots_[size_t(slot)].lora_phase = (phase <= 2u) ? phase : 2u;
    }

    void set_slot_draft_prob(int slot, float prob, bool valid) noexcept {
        if (!slot_in_bounds(slot)) return;
        slots_[size_t(slot)].last_draft_prob = prob;
        slots_[size_t(slot)].last_draft_prob_valid = valid;
    }

    void set_slot_dice(int slot, uint64_t seed, float temp, bool valid) noexcept {
        if (!slot_in_bounds(slot)) return;
        SlotMtpState& st = slots_[size_t(slot)];
        st.dice_seed = valid ? seed : 0ULL;
        st.dice_temp = valid ? temp : 0.0f;
        st.dice_valid = valid;
    }

    const SlotMtpState& slot(int s) const noexcept { return slots_[size_t(s)]; }
    SlotMtpState& slot_mut(int s) noexcept { return slots_[size_t(s)]; }

    bool plan_draft_step(
        const int32_t* slot_ids,
        const int32_t* mtp_suf_lens,
        int eff_prefix_len,
        int B,
        int req_max_k,
        const int32_t* slot_max_k_override,
        DraftPlan& out) const
    {
        out = DraftPlan{};
        if (!slot_ids || !mtp_suf_lens || B <= 0 || B > cfg_.max_batch_slots) {
            out.error = "invalid draft arguments or B out of range";
            return false;
        }
        if (has_dup(slot_ids, B)) {
            out.error = "duplicate slot_ids in draft step";
            return false;
        }
        const int eff_max_k = std::min(req_max_k, slot_draft_k_cap());
        const int mtp_pfx = (dig_ring_active() || cfg_.slab_mode) ? 0 : std::max(0, eff_prefix_len - 1);
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            if (!slot_in_bounds(s)) {
                out.error = "draft slot_id out of range";
                return false;
            }
            const SlotMtpState& st = slots_[size_t(s)];
            const int msuf = mtp_suf_lens[b];
            if (msuf < 0) {
                out.error = "negative mtp_suffix_len in draft step";
                return false;
            }
            if (st.eos_finished) {
                out.active_k[b] = 0;
                continue;
            }
            int wk = slot_max_k_override
                ? std::clamp(slot_max_k_override[b], 0, eff_max_k)
                : eff_max_k;
            if (!dig_ring_active()) {
                if (msuf + 1 > slice_cap_) {
                    out.active_k[b] = 0;
                    continue;
                }
                wk = std::min(wk, slice_cap_ - msuf);
            }
            const int g_pos = mtp_global_phys_slot(s, msuf, mtp_pfx);
            if (g_pos < 0 || g_pos < slot_slice_begin(s, mtp_pfx) || g_pos >= slot_slice_end(s, mtp_pfx)) {
                out.error = "draft mtp_write_pos escaped per-slot slice";
                return false;
            }
            out.active_k[b] = wk;
            out.mtp_write_pos[b] = g_pos;
            out.mtp_logical_pos[b] = msuf;
            if (dig_ring_active()) {
                const int score_pos = std::min(msuf, std::max(0, slice_cap_ - 1));
                out.row_lens[b] = score_pos + 1;
                out.row_last_pos[b] = score_pos;
                out.prefix_lens[b] = 0;
                out.slot_phys_base[b] = slot_slice_begin(s, 0);
                out.suffix_lens[b] = msuf + 1;
            } else {
                const int L = cfg_.slab_mode ? 0 : mtp_pfx;
                out.row_lens[b] = L + msuf + 1;
                out.row_last_pos[b] = std::max(0, out.row_lens[b] - 1);
                out.prefix_lens[b] = L;
                out.slot_phys_base[b] = slot_slice_begin(s, mtp_pfx);
                out.suffix_lens[b] = msuf + 1;
            }
        }
        out.ok = true;
        return true;
    }

    bool plan_verify_step(
        const int32_t* slot_ids,
        const int32_t* draft_k,
        const int32_t* dsa_suf_lens,
        const int32_t* mtp_suf_lens,
        int eff_prefix_len,
        int B,
        VerifyPlan& out) const
    {
        out = VerifyPlan{};
        for (int i = 0; i < kMaxSpecM; ++i) {
            out.draft_delta_idx[i] = -1;
            out.row_slot_ids[i] = -1;
            out.mtp_write_pos[i] = -1;
            out.mtp_logical_pos[i] = -1;
        }
        if (!slot_ids || !draft_k || !dsa_suf_lens || !mtp_suf_lens ||
            B <= 0 || B > cfg_.max_batch_slots) {
            out.error = "invalid verify arguments or B out of range";
            return false;
        }
        if (has_dup(slot_ids, B)) {
            out.error = "duplicate slot_ids in verify step";
            return false;
        }
        const int mtp_pfx = (dig_ring_active() || cfg_.slab_mode) ? 0 : std::max(0, eff_prefix_len - 1);
        const int cap_min = std::min(cfg_.mtp_kv_cap, cfg_.mtp_idx_cap);
        int M = 0;
        int total_drafts = 0;
        bool all_fit = (slice_cap_ > 0);
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            if (!slot_in_bounds(s)) {
                out.error = "verify slot_id out of range";
                return false;
            }
            const int dk = draft_k[b];
            if (dk < 0 || dk > slot_draft_k_cap()) {
                out.error = "verify draft_k exceeds configured max_draft_k";
                return false;
            }
            const int suf_b = dsa_suf_lens[b];
            if (suf_b < 0 || (cfg_.dsa_slot_cap > 0 && suf_b + 1 + dk > cfg_.dsa_slot_cap)) {
                out.error = "verify suffix_len + draft_k exceeds DSA slot capacity";
                return false;
            }
            const int msuf_b = mtp_suf_lens[b];
            const bool fit_b = dig_ring_active()
                ? (msuf_b >= 0 && slice_cap_ > 0 && cap_min >= cfg_.max_batch_slots * slice_cap_)
                : (msuf_b >= 0 && msuf_b + 1 + dk <= slice_cap_);
            out.slot_mtp_fit[b] = fit_b;
            all_fit = all_fit && fit_b;

            out.row_off[b] = M;
            out.slot_dk[b] = dk;
            out.slot_draft_base[b] = (dk > 0) ? total_drafts : -1;

            const int sb = slot_slice_begin(s, mtp_pfx);
            const int se = slot_slice_end(s, mtp_pfx);
            for (int k = 0; k <= dk; ++k) {
                if (M >= packed_m_cap()) {
                    out.error = (packed_m_cap() < kMaxSpecM)
                        ? "packed M exceeds configured max_packed_m"
                        : "packed M exceeds MAX_BATCH_SPEC_M";
                    return false;
                }
                out.row_slot_ids[M] = s;
                out.row_k_idx[M] = k;
                out.draft_delta_idx[M] = (k == 0) ? -1 : total_drafts++;
                if (fit_b) {
                    const int lp = msuf_b + k;
                    const int gp = mtp_global_phys_slot(s, lp, mtp_pfx);
                    if (gp < sb || gp >= se || gp < 0 || gp >= cap_min) {
                        out.error = "verify mtp_write_pos escaped per-slot slice";
                        return false;
                    }
                    out.mtp_logical_pos[M] = lp;
                    out.mtp_write_pos[M] = gp;
                }
                ++M;
            }
        }
        // Exhaustive cross-slot physical-slot alias check across all rows in this verify packet.
        for (int i = 0; i < M; ++i) {
            if (out.mtp_write_pos[i] < 0) continue;
            for (int j = i + 1; j < M; ++j) {
                if (out.mtp_write_pos[j] < 0) continue;
                if (out.row_slot_ids[i] != out.row_slot_ids[j] &&
                    out.mtp_write_pos[i] == out.mtp_write_pos[j]) {
                    out.error = "cross-slot MTP physical write collision detected";
                    return false;
                }
            }
        }
        out.total_m = M;
        out.total_drafts = total_drafts;
        if (total_drafts > draft_budget()) {
            out.error = "verify draft total exceeds per-step budget";
            return false;
        }
        out.all_mtp_fit = all_fit;
        out.ok = true;
        return true;
    }

    bool commit_verify_step(
        const int32_t* slot_ids,
        const int32_t* draft_k,
        const int32_t* accepted_k,
        const uint8_t* post_lora_phase,
        const bool* slot_mtp_fit,
        const bool* eos_hit,
        int B,
        CommitResult& out)
    {
        out = CommitResult{};
        if (!slot_ids || !draft_k || !accepted_k || B <= 0 || B > cfg_.max_batch_slots) {
            out.error = "invalid commit arguments or B out of range";
            return false;
        }
        if (has_dup(slot_ids, B)) {
            out.error = "duplicate slot_ids in commit step";
            return false;
        }
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            if (!slot_in_bounds(s)) {
                out.error = "commit slot_id out of range";
                return false;
            }
            const int dk = std::clamp(draft_k[b], 0, slot_draft_k_cap());
            const int acc = std::clamp(accepted_k[b], 0, dk);
            const int adv = 1 + acc;
            SlotMtpState& st = slots_[size_t(s)];

            st.dsa_suffix_len += adv;
            st.dsa_logical_pos = st.dsa_prefix_len + st.dsa_suffix_len;
            st.last_draft_k = dk;
            st.last_accepted = acc;
            st.committed_tokens += adv;
            st.rejected_drafts += (dk - acc);

            const bool fit_b = (slot_mtp_fit != nullptr) ? slot_mtp_fit[b] : true;
            if (fit_b) {
                st.mtp_logical_pos += adv;
                st.mtp_suffix_len += adv;
                st.mtp_suffix_valid += adv;
            } else {
                st.mtp_suffix_valid = 0;
            }
            if (post_lora_phase != nullptr) {
                st.lora_phase = (post_lora_phase[b] <= 2u) ? post_lora_phase[b] : 2u;
            }

            out.accepted[b] = acc;
            out.advanced[b] = adv;
            out.gdp_commit_deltas[b] = acc;
            out.rejected_draft_count[b] = dk - acc;
            out.mtp_updated[b] = fit_b;

            if (eos_hit != nullptr && eos_hit[b]) {
                mark_slot_eos(s);
                out.eos_marked[b] = true;
            }
        }
        out.ok = true;
        return true;
    }

private:
    static bool has_dup(const int32_t* ids, int n) noexcept {
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (ids[i] == ids[j]) return true;
            }
        }
        return false;
    }

    Config cfg_{};
    int slice_cap_ = 0;
    int dig_sink_ = 0;
    int dig_guard_ = 0;
    std::array<SlotMtpState, kMaxSlots> slots_{};
};

} // namespace batch_mtp_iso
} // namespace nemochonk
} // namespace hf
