#pragma once

// W110-E P1 — Zero-VRAM N33 Model-Engine Co-Design Hooks (opt-in, default OFF, +0 B VRAM).
// Pure C++20 header (zero CUDA/HIP dependencies; ASan/UBSan clean). Nothing here is wired into
// the engine: including it costs nothing, and every hook is opt-in (kDefaultEnabled = false).
//
// Verified source contracts:
//  (a) nemochonk-lab/docs/audits/wave_n33_neon5_* §4.2 Juwel 1 — "WideRes 2-Block Geometric Tension"
//      T_geo = 0.45 (1 - cos(S0, S2)) + 0.35 |P_perp S0 (S1_dark)| / (|S1_dark| + eps)
//            + 0.20 |P_perp S0 (S2)| / (|S2| + eps)      (AUROC 0.9853, +0 B VRAM, 2.01 us)
//      wired as the wrong-attractor sensor in front of Alarm-Rewind-AK5 + FoU-B4.
//  (b) wave_n33_neon3_* §3.2 + scratch/w106_prefill/repo_kv_slab_v1/engine_contract_repo_kv_slab_v1.json
//      ("slow79_antirot"): 768 GDP-H3 heads = 298 fast (HL <= 16) + 391 mid + 79 slow (HL >= 1000);
//      Slow-79 checkpoint 79*64*128*4 B = 2,588,672 B (2.469 MiB) vs 24 MiB full / 31,653,888 B AK5.
//  (c) wave_n33_neon4_* §4 — 3-signal non-conformity S = 0.34 s_quant + 0.33 s_doom + 0.33 s_ground,
//      split-conformal k = ceil((n+1)(1 - alpha)), RCPS-CRC bound (cum_hall + 1 + z sqrt(cum_hall + 1))
//      / (idx + 1) <= alpha with z = 1.645, 5 Mondrian domains, online ACI alpha_{t+1} = alpha_t +
//      gamma (alpha - err_t) with gamma = 0.025, and a 40 B POD state (5 x {tau_d, alpha_d}).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace hf::nemochonk::n33 {

// Master switch for every hook below (opt-in). Intended env names, never read here:
//   NEFON_N33_WIDERES_TENSION=1 | NEFON_N33_SLOW79_ANTIROT=1 | NEFON_N33_MONDRIAN_ACI=1
inline constexpr bool kDefaultEnabled = false;

// ============================================================================
// Shared: exact Mann-Whitney AUROC (ties count 1/2) — used by (a) and (c) calibration.
// ============================================================================
// Returns AUROC of `score` for separating positives (label != 0) from negatives; 0.5 = blind.
// With an empty class the statistic is undefined: callers get fail-closed 0.5.
double auroc(std::span<const float> score, std::span<const uint8_t> label) noexcept;

// ============================================================================
// (a) WideRes 2-Block Geometric Tension — wrong-attractor sensor (+0 B VRAM)
// ============================================================================
namespace tension {

inline constexpr float kWeightRadialCoherence = 0.45f;  // 1 - cos(S0, S2)
inline constexpr float kWeightTransverseDark    = 0.35f;  // ||P_perp S0 (S1_dark)|| / (||S1_dark|| + eps)
inline constexpr float kWeightTransverseSynth   = 0.20f;  // ||P_perp S0 (S2)||     / (||S2|| + eps)
// The audit leaves eps symbolic. This default only guards a zero-norm stream; for non-degenerate
// inputs it perturbs each transverse term by < 1e-12 relative.
inline constexpr float kDefaultEps = 1e-12f;
// T_geo range: radial in [0, 2], each transverse term in [0, 1]  ->  T_geo in [0, 1.5].
inline constexpr float kTensionMax = 1.5f;

// Audited reference anchors (neon5 S0.3 / S3.2): real Core-v7.5-S WideRes streams.
inline constexpr std::array<float, 3> kAuditedMeanWrite     = {0.4223f, 0.5468f, 0.3178f};  // S0, S1_dark, S2
inline constexpr std::array<float, 3> kAuditedMeanRetention = {0.9119f, 0.9124f, 0.9333f};
inline constexpr int   kAuditedStreamDim   = 3072;   // 3 streams, bf16, each element read exactly once
inline constexpr int   kAuditedElementBytes = 2;
inline constexpr int   kAuditedL1ReadBytes  = 3 * kAuditedStreamDim * kAuditedElementBytes;  // 18,432 B
inline constexpr int   kAuditedFlops        = 55296;   // audit figure (18 FLOP / element), opaque here
inline constexpr float kAuditedLatencyUs    = 2.01f;   // < 5 us, 0.025 % of an M=4 step
inline constexpr float kAuditedAuroc        = 0.9853f; // TPR 90.6 % @ FPR 4.1 %, N = 1,200 V5 trajectories
// ST11 runtime epilogue gate: Tension AUROC >= 0.90 on the wrong-attractor bench.
inline constexpr float kMinAurocGate = 0.90f;

struct TensionResult {
    float tension{0.f};   // T_geo, see kTensionMax
    float radial{0.f};    // 1 - cos(S0, S2)
    float transverse_dark{0.f};
    float transverse_synth{0.f};
    bool  degenerate{false};  // S0 or S2 has zero norm (conventions below applied)
};

// Exact single-pass evaluation of T_geo over three same-length streams. Each element is read once
// (matches the 18,432 B audited read), so the transverse norms use the Pythagorean identity
// ||P_perp S0 (X)||^2 = ||X||^2 - <S0, X>^2 / ||S0||^2 (clamped at 0 against rounding).
// Degenerate conventions (fail toward "alarm"): zero-norm S0 or S2 => radial = 1 (cos := 0);
// zero-norm S0 => the whole of X counts as transverse. NaN inputs propagate into tension.
// Mismatched or empty lengths => degenerate = true with tension = kTensionMax.
TensionResult wide_res_geometric_tension(std::span<const float> s0,
                                         std::span<const float> s1_dark,
                                         std::span<const float> s2,
                                         float eps = kDefaultEps) noexcept;

} // namespace tension

// ============================================================================
// (b) Slow-79-Only GDP-H3 anti-rot anchor-head mask (2.469 MiB vs 24 MiB full 768 heads)
// ============================================================================
namespace slow79 {

inline constexpr int kGdp3Layers      = 32;
inline constexpr int kHeadsPerLayer   = 24;
inline constexpr int kTotalHeads      = kGdp3Layers * kHeadsPerLayer;  // 768
inline constexpr int kDk              = 128;
inline constexpr int kDv              = 64;
inline constexpr int kNumHouseholder  = 3;
inline constexpr int kFp32Bytes       = 4;
inline constexpr int kRingSlots       = 4;

inline constexpr int kFastHeadCount   = 298;  // HL <= 16
inline constexpr int kMidHeadCount    = 391;  // 16 < HL < 1,000
inline constexpr int kSlowHeadCount   = 79;   // HL >= 1,000
inline constexpr int kFastMidHeadCount = kTotalHeads - kSlowHeadCount;  // 689, gradient exactly 0
inline constexpr float kFastHalfLifeMax = 16.0f;
inline constexpr float kSlowHalfLifeMin = 1000.0f;
// Of the 79 slow heads, 16 lie strictly before L05 (L0: 8, L2: 7, L4: 1) and 49 strictly before L30.
inline constexpr int kSlowPreL5HeadCount  = 16;
inline constexpr int kSlowPreL30HeadCount = 49;

inline constexpr size_t kSlow79CheckpointBytes = size_t(kSlowHeadCount) * kDv * kDk * kFp32Bytes;  // 2,588,672
inline constexpr size_t kFull768CheckpointBytes = size_t(kTotalHeads) * kDv * kDk * kFp32Bytes;   // 25,165,824 = 24 MiB
inline constexpr size_t kAk5FullCheckpointBytes = 31653888ULL;                                      // SSM + conv (ak5 ring contract)
inline constexpr size_t kSlow79RingHostBytes    = kSlow79CheckpointBytes * kRingSlots;             // 10,354,688
inline constexpr double kSlow79CheckpointMiB    = 2.46875;
inline constexpr double kCompressionVsAk5       = double(kAk5FullCheckpointBytes) / double(kSlow79CheckpointBytes);
inline constexpr double kXtxPcieDmaGBs          = 21.5;
inline constexpr double kH2dMsPerSlot           = double(kSlow79CheckpointBytes) / (kXtxPcieDmaGBs * 1e9) * 1e3;

// Share of all GDP-H3 rot energy carried by the 79 slow heads at a given context age (audit S2.3).
inline constexpr std::array<int, 6>   kRotCoverageAge = {16, 64, 256, 1024, 2048, 4096};
inline constexpr std::array<float, 6> kRotCoveragePct = {20.7f, 32.4f, 52.4f, 83.2f, 95.5f, 99.7f};
// ST17 effect anchors (audit S2.5): slow-head rot 58.65 % -> 1.67 % (beta = 0.01) / 0.17 % (beta = 0.001).
inline constexpr float kRotBaselinePct = 58.65f;
inline constexpr float kRotAtBeta1e2Pct = 1.67f;
inline constexpr float kRotAtBeta1e3Pct = 0.17f;

enum class HeadClass : uint8_t { Fast, Mid, Slow };

// Half-life in tokens. NaN, HL <= 0 or +inf classifies Slow (conservative: keep checkpointing it).
constexpr HeadClass classify_head(float half_life) noexcept {
    if (!(half_life > 0.0f && half_life < std::numeric_limits<float>::infinity())) return HeadClass::Slow;
    if (half_life >= kSlowHalfLifeMin) return HeadClass::Slow;
    if (half_life <= kFastHalfLifeMax) return HeadClass::Fast;
    return HeadClass::Mid;
}

// Scalar decay alpha of one head with half-life HL: alpha^HL = 1/2  <=>  alpha = 2^(-1/HL).
inline float decay_alpha_from_half_life(float half_life) noexcept { return std::exp2(-1.0f / half_life); }
inline float half_life_from_decay_alpha(float alpha) noexcept { return -1.0f / std::log2(alpha); }

// 96 B POD bitset over the 768 (layer, head) slots. Flat head h: layer = h / 24, head_in_layer = h % 24.
struct Slow79Mask {
    std::array<uint64_t, kTotalHeads / 64> words{};

    constexpr void set(int flat_head) noexcept {
        if (flat_head >= 0 && flat_head < kTotalHeads) words[size_t(flat_head) >> 6] |= 1ULL << (flat_head & 63);
    }
    constexpr bool test(int flat_head) const noexcept {
        return flat_head >= 0 && flat_head < kTotalHeads &&
               ((words[size_t(flat_head) >> 6] >> (flat_head & 63)) & 1ULL) != 0ULL;
    }
    constexpr int count() const noexcept {
        int n = 0;
        for (uint64_t w : words) n += std::popcount(w);
        return n;
    }
    constexpr int slow_count_before_layer(int layer) const noexcept {
        int n = 0;
        for (int h = 0; h < kHeadsPerLayer * layer; ++h) n += test(h) ? 1 : 0;
        return n;
    }
    // Rank of a slow head among the 79 slow heads (index into the packed checkpoint), else -1.
    constexpr int slot_rank(int flat_head) const noexcept {
        if (!test(flat_head)) return -1;
        int r = 0;
        for (int h = 0; h < flat_head; ++h) r += test(h) ? 1 : 0;
        return r;
    }
};
static_assert(sizeof(Slow79Mask) == 96);
static_assert(std::is_standard_layout_v<Slow79Mask> && std::is_trivially_copyable_v<Slow79Mask>);

struct HeadCensus {
    int fast{0};
    int mid{0};
    int slow{0};
    int slow_pre_l5{0};
    int slow_pre_l30{0};
};

// Builds the mask from 768 per-head half-lives and tallies the census. Wrong span size => empty mask.
Slow79Mask build_slow79_mask(std::span<const float> half_life, HeadCensus& census) noexcept;

// True iff the census equals the verified contract (298 / 391 / 79, 16 before L05, 49 before L30).
constexpr bool matches_contract(const HeadCensus& c) noexcept {
    return c.fast == kFastHeadCount && c.mid == kMidHeadCount && c.slow == kSlowHeadCount &&
           c.slow_pre_l5 == kSlowPreL5HeadCount && c.slow_pre_l30 == kSlowPreL30HeadCount;
}

// Layout of one checkpoint slot: [79][64][128] fp32; full live state: [768][64][128] fp32.
constexpr size_t checkpoint_offset(int slot_rank, int dv, int dk) noexcept {
    return (size_t(slot_rank) * kDv + size_t(dv)) * kDk + size_t(dk);
}
constexpr size_t state_offset(int flat_head, int dv, int dk) noexcept {
    return (size_t(flat_head) * kDv + size_t(dv)) * kDk + size_t(dk);
}

// Copies ONLY the 79 slow heads (bit-exact fp32 move) from `state` [768*64*128] into
// `slot` [79*64*128]. Returns false (no writes) on a bad mask or bad span sizes.
bool pack_slow79(std::span<const float> state, std::span<float> slot, const Slow79Mask& mask) noexcept;
// Inverse: writes the 79 slow heads into `state`; the other 689 heads are never touched.
bool restore_slow79(std::span<const float> slot, std::span<float> state, const Slow79Mask& mask) noexcept;

// Rot-energy share (percent) carried by the Slow-79 heads at `age` tokens: exact at the 6 audited
// anchors, log2-linear between them, clamped outside. Approximation between anchors is documented.
float rot_coverage_pct(float age) noexcept;

// ST17 `[TOOL_RESULTS]` identity-pass-through loss, ONLY on the 79 slow heads:
//   L = lambda_beta * mean(beta_slow^2) + lambda_g * mean(|g_slow|), means over (tool token, slow head)
//   pairs (beta carries `beta_r` Householder entries per head, all counted). No tool token => L = 0.
// Outside the span, and on every fast/mid head, the gradient is exactly 0.0f.
struct AntiRotLoss {
    float loss{0.f};
    float mean_beta_sq{0.f};
    float mean_abs_g{0.f};
    long long pairs{0};
};
AntiRotLoss st17_tool_results_slow79_loss(std::span<const float> beta,      // [T * 768 * beta_r]
                                           std::span<const float> g,          // [T * 768]
                                           std::span<const uint8_t> in_tool_results,  // [T]
                                           const Slow79Mask& mask, int beta_r = kNumHouseholder,
                                           float lambda_beta = 1.0f, float lambda_g = 1.0f) noexcept;
// dL/dbeta and dL/dg for one token (T = 1); every entry is exactly 0.0f when not in a tool span.
struct AntiRotGrad { std::array<float, kTotalHeads * kNumHouseholder> dbeta{}; std::array<float, kTotalHeads> dg{}; };
AntiRotGrad st17_tool_results_slow79_grad(std::span<const float> beta, std::span<const float> g,
                                          bool in_tool_results, const Slow79Mask& mask, int beta_r = kNumHouseholder,
                                          float lambda_beta = 1.0f, float lambda_g = 1.0f) noexcept;

} // namespace slow79

// ============================================================================
// (c) Mondrian-ACI 5-domain conformal hallucination guard (40 B POD state)
// ============================================================================
namespace conformal {

inline constexpr int kDomains = 5;
inline constexpr std::array<const char*, kDomains> kDomainNames = {"Code_SWE", "Lean4_Math", "HIP_MLSys", "DE_Tech", "Repo-6M"};
inline constexpr double kAlpha     = 0.05;    // target P(hallucinate | answer)
inline constexpr double kGamma     = 0.025;   // online ACI step
inline constexpr double kZ         = 1.645;   // one-sided 95 % Wilson/Bernstein (RCPS-CRC)
inline constexpr int    kCalN      = 315;     // held-out calibration episodes per domain
inline constexpr float  kWeightQuant  = 0.34f;
inline constexpr float  kWeightDoom   = 0.33f;
inline constexpr float  kWeightGround = 0.33f;
// Audited anchors (neon4 §4): k(315, 5 %) = 301 -> 15/316, k(500, 5 %) = 476 -> 25/501.
inline constexpr int kRankAt315 = 301;
inline constexpr int kRankAt500 = 476;

// 3-signal non-conformity; s_quant = tanh(D_KL(p_fp16 || p_exl3) / tau_q) (Op 13), s_doom = p_doom
// (Op 16), s_ground = 1 - max_j a_ret,j (Op 17/18). Evaluated left-to-right as written.
inline float s_quant(float kl_fp16_exl3, float tau_q) noexcept { return std::tanh(kl_fp16_exl3 / tau_q); }
inline float nonconformity(float s_quant, float s_doom, float s_ground) noexcept {
    return kWeightQuant * s_quant + kWeightDoom * s_doom + kWeightGround * s_ground;
}

// Split-conformal rank k = ceil((n+1)(1 - alpha)), clamped to [1, n]; miscoverage <= (n+1-k)/(n+1).
constexpr double ceil_nonneg(double x) noexcept {  // == std::ceil for x >= 0, constexpr in C++20
    const double t = double(static_cast<long long>(x));
    return (t < x) ? t + 1.0 : t;
}
constexpr int conformal_rank(int n, double alpha) noexcept {
    if (n <= 0) return 0;
    const double k = ceil_nonneg((double(n) + 1.0) * (1.0 - alpha));
    return int(std::min(std::max(k, 1.0), double(n)));
}
constexpr double miscoverage_bound(int n, int k) noexcept {
    return (n <= 0) ? 1.0 : double(n + 1 - k) / double(n + 1);
}

struct RcpsCalibration {
    float tau{0.f};
    int   idx{0};        // admissible prefix length (1-based count of lowest-score episodes)
    int   cum_hall{0};
    double bound{0.0};
    bool  ok{false};     // false => no admissible prefix: tau = -inf (abstain everything, fail-closed)
};
// Largest prefix idx (ascending scores) whose RCPS-CRC bound (cum_hall + 1 + z sqrt(cum_hall + 1)) /
// (idx + 1) is <= alpha; tau = sorted_scores[idx - 1]. Non-monotone prefixes follow the audit rule.
RcpsCalibration rcps_crc_threshold(std::span<const float> sorted_scores, std::span<const uint8_t> is_halluc,
                                   double alpha = kAlpha, double z = kZ) noexcept;

// The entire live state: 5 Mondrian thresholds + 5 online-ACI levels. Host POD, +0 B VRAM.
struct MondrianAciState {
    std::array<float, kDomains> tau{};
    std::array<float, kDomains> alpha{};
};
static_assert(sizeof(MondrianAciState) == 40);
static_assert(std::is_standard_layout_v<MondrianAciState> && std::is_trivially_copyable_v<MondrianAciState>);
static_assert(offsetof(MondrianAciState, alpha) == 20);

// Initializes ACI levels at the target alpha. tau must already hold calibrated thresholds.
constexpr void init(MondrianAciState& s) noexcept { s.alpha.fill(float(kAlpha)); }

enum class Decision : uint8_t { Answer, Abstain };
// Answer iff score <= tau_d. A NaN score compares false => Abstain (fail-closed).
constexpr Decision decide(const MondrianAciState& s, int domain, float score) noexcept {
    if (domain < 0 || domain >= kDomains) return Decision::Abstain;
    return (score <= s.tau[size_t(domain)]) ? Decision::Answer : Decision::Abstain;
}

// Online ACI: alpha_{t+1} = alpha_t + gamma (alpha - err_t), err_t in {0, 1}. Unclamped by design:
// the telescoping identity alpha_T - alpha_0 = gamma (T alpha - sum errs) is exact only without clamping.
constexpr float aci_alpha_update(float alpha_t, float err_t, double alpha = kAlpha, double gamma = kGamma) noexcept {
    return float(alpha_t + float(gamma) * (float(alpha) - err_t));
}
constexpr void observe(MondrianAciState& s, int domain, float err_t) noexcept {
    if (domain >= 0 && domain < kDomains) s.alpha[size_t(domain)] = aci_alpha_update(s.alpha[size_t(domain)], err_t);
}
// Re-derives tau_d from the domain's ascending calibration scores at the live level alpha_d
// (k-th order statistic, k = conformal_rank(n, alpha_d)). Calibration scores stay caller-owned.
void requantize(MondrianAciState& s, int domain, std::span<const float> sorted_cal_scores) noexcept;

struct Rates {
    double coverage{0.0};      // P(answer)
    double p_hall_given_ans{0.0};  // P(hallucinate | answer); 0 when nothing is answered
    int answered{0};
    int hallucinated{0};
};
Rates evaluate(std::span<const float> scores, std::span<const uint8_t> is_halluc, float tau) noexcept;

} // namespace conformal

// ============================================================================
// Out-of-line definitions
// ============================================================================

// ---- shared -----------------------------------------------------------------
inline double auroc(std::span<const float> score, std::span<const uint8_t> label) noexcept {
    const size_t n = std::min(score.size(), label.size());
    size_t pos = 0, neg = 0;
    double credit = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (label[i] == 0) continue;
        ++pos;
        for (size_t j = 0; j < n; ++j) {
            if (label[j] != 0) continue;
            credit += (score[i] > score[j]) ? 1.0 : ((score[i] == score[j]) ? 0.5 : 0.0);
        }
    }
    neg = n - pos;
    if (pos == 0 || neg == 0) return 0.5;
    return credit / double(pos * neg);
}

// ---- (a) tension ------------------------------------------------------------
namespace tension {

inline TensionResult wide_res_geometric_tension(std::span<const float> s0,
                                                std::span<const float> s1_dark,
                                                std::span<const float> s2,
                                                float eps) noexcept {
    TensionResult r;
    const size_t n = s0.size();
    if (n == 0 || s1_dark.size() != n || s2.size() != n) {
        r.degenerate = true;
        r.tension = kTensionMax;
        return r;
    }
    float n0 = 0.f, n1 = 0.f, n2 = 0.f, d01 = 0.f, d02 = 0.f;
    for (size_t i = 0; i < n; ++i) {
        const float a = s0[i], b = s1_dark[i], c = s2[i];
        n0 = std::fma(a, a, n0);
        n1 = std::fma(b, b, n1);
        n2 = std::fma(c, c, n2);
        d01 = std::fma(a, b, d01);
        d02 = std::fma(a, c, d02);
    }
    const bool anchor0 = !(n0 > 0.f);   // true for 0 and NaN
    const bool synth0  = !(n2 > 0.f);
    r.degenerate = anchor0 || synth0;
    float radial = 1.f;
    if (!anchor0 && !synth0) {
        const float cos02 = std::clamp(d02 / std::sqrt(n0 * n2), -1.f, 1.f);
        radial = 1.f - cos02;
    }
    const auto transverse = [&](float nx, float d0x) noexcept {
        const float norm = std::sqrt(nx);
        if (anchor0) return norm / (norm + eps);
        return std::sqrt(std::max(nx - d0x * d0x / n0, 0.f)) / (norm + eps);
    };
    r.radial = radial;
    r.transverse_dark  = transverse(n1, d01);
    r.transverse_synth = transverse(n2, d02);
    r.tension = kWeightRadialCoherence * radial + kWeightTransverseDark * r.transverse_dark +
                kWeightTransverseSynth * r.transverse_synth;
    return r;
}

} // namespace tension

// ---- (b) slow79 -------------------------------------------------------------
namespace slow79 {

inline Slow79Mask build_slow79_mask(std::span<const float> half_life, HeadCensus& census) noexcept {
    census = HeadCensus{};
    Slow79Mask m;
    if (half_life.size() != size_t(kTotalHeads)) return m;
    for (int h = 0; h < kTotalHeads; ++h) {
        switch (classify_head(half_life[size_t(h)])) {
            case HeadClass::Fast: ++census.fast; break;
            case HeadClass::Mid:  ++census.mid;  break;
            case HeadClass::Slow:
                m.set(h);
                ++census.slow;
                if (h < kHeadsPerLayer * 5)  ++census.slow_pre_l5;
                if (h < kHeadsPerLayer * 30) ++census.slow_pre_l30;
                break;
        }
    }
    return m;
}

namespace detail {
// Both directions move the same 79 x 64 x 128 fp32 elements; `fwd` picks state -> slot or slot -> state.
template <bool Fwd>
inline bool move_slow79(std::span<const float> src, std::span<float> dst, const Slow79Mask& mask) noexcept {
    if (mask.count() != kSlowHeadCount) return false;
    for (int h = 0, rank = 0; h < kTotalHeads; ++h) {
        if (!mask.test(h)) continue;
        for (int dv = 0; dv < kDv; ++dv) {
            for (int dk = 0; dk < kDk; ++dk) {
                const size_t so = Fwd ? state_offset(h, dv, dk)      : checkpoint_offset(rank, dv, dk);
                const size_t doff = Fwd ? checkpoint_offset(rank, dv, dk) : state_offset(h, dv, dk);
                dst[doff] = src[so];
            }
        }
        ++rank;
    }
    return true;
}
} // namespace detail

inline bool pack_slow79(std::span<const float> state, std::span<float> slot, const Slow79Mask& mask) noexcept {
    if (state.size() != kFull768CheckpointBytes / kFp32Bytes || slot.size() != kSlow79CheckpointBytes / kFp32Bytes) return false;
    return detail::move_slow79<true>(state, slot, mask);
}
inline bool restore_slow79(std::span<const float> slot, std::span<float> state, const Slow79Mask& mask) noexcept {
    if (state.size() != kFull768CheckpointBytes / kFp32Bytes || slot.size() != kSlow79CheckpointBytes / kFp32Bytes) return false;
    return detail::move_slow79<false>(slot, state, mask);
}

inline float rot_coverage_pct(float age) noexcept {
    if (!(age > 0.0f)) return 100.f;  // NaN / <= 0: fail toward "Slow-79 alone is not enough"
    if (!(age < std::numeric_limits<float>::infinity())) return kRotCoveragePct.back();
    const float a = std::log2(age);
    constexpr int kN = int(kRotCoverageAge.size());
    if (age <= float(kRotCoverageAge[0])) return kRotCoveragePct[0];
    for (int i = 1; i < kN; ++i) {
        if (age <= float(kRotCoverageAge[i])) {
            const float t = (a - std::log2(float(kRotCoverageAge[i - 1]))) /
                            (std::log2(float(kRotCoverageAge[i])) - std::log2(float(kRotCoverageAge[i - 1])));
            return kRotCoveragePct[i - 1] + t * (kRotCoveragePct[i] - kRotCoveragePct[i - 1]);
        }
    }
    return kRotCoveragePct[kN - 1];
}

inline AntiRotLoss st17_tool_results_slow79_loss(std::span<const float> beta, std::span<const float> g,
                                                 std::span<const uint8_t> in_tool_results, const Slow79Mask& mask,
                                                 int beta_r, float lambda_beta, float lambda_g) noexcept {
    AntiRotLoss out;
    const size_t T = in_tool_results.size();
    if (beta_r <= 0 || g.size() != T * kTotalHeads || beta.size() != T * kTotalHeads * size_t(beta_r)) return out;
    double sum_beta_sq = 0.0, sum_abs_g = 0.0;
    long long pairs = 0;
    for (size_t t = 0; t < T; ++t) {
        if (in_tool_results[t] == 0) continue;
        for (int h = 0; h < kTotalHeads; ++h) {
            if (!mask.test(h)) continue;
            const float gv = g[t * kTotalHeads + size_t(h)];
            sum_abs_g += std::fabs(double(gv));
            for (int u = 0; u < beta_r; ++u) {
                const float bv = beta[(t * kTotalHeads + size_t(h)) * size_t(beta_r) + size_t(u)];
                sum_beta_sq += double(bv) * double(bv);
            }
            ++pairs;
        }
    }
    // beta^2 is averaged over every (token, slow head, householder) entry, |g| over (token, slow head).
    const double nbeta = double(pairs) * beta_r;
    out.pairs = pairs;
    if (pairs == 0) return out;
    out.mean_beta_sq = float(sum_beta_sq / nbeta);
    out.mean_abs_g   = float(sum_abs_g / double(pairs));
    out.loss = lambda_beta * out.mean_beta_sq + lambda_g * out.mean_abs_g;
    return out;
}

inline AntiRotGrad st17_tool_results_slow79_grad(std::span<const float> beta, std::span<const float> g,
                                                 bool in_tool_results, const Slow79Mask& mask, int beta_r,
                                                 float lambda_beta, float lambda_g) noexcept {
    AntiRotGrad out;
    if (!in_tool_results || beta_r <= 0 || g.size() != kTotalHeads || beta.size() != kTotalHeads * size_t(beta_r)) return out;
    // One token: the loss means have exactly 79 * beta_r (beta) and 79 (g) terms.
    const float inv_b = 1.0f / float(kSlowHeadCount * beta_r);
    const float inv_g = 1.0f / float(kSlowHeadCount);
    for (int h = 0; h < kTotalHeads; ++h) {
        if (!mask.test(h)) continue;  // fast/mid heads keep exactly 0.0f
        out.dg[size_t(h)] = lambda_g * (g[size_t(h)] > 0.f ? inv_g : (g[size_t(h)] < 0.f ? -inv_g : 0.0f));
        for (int u = 0; u < beta_r; ++u) {
            const float bv = beta[size_t(h) * size_t(beta_r) + size_t(u)];
            out.dbeta[size_t(h) * kNumHouseholder + size_t(u)] = lambda_beta * 2.0f * bv * inv_b;
        }
    }
    return out;
}

} // namespace slow79

// ---- (c) conformal ----------------------------------------------------------
namespace conformal {

inline RcpsCalibration rcps_crc_threshold(std::span<const float> sorted_scores, std::span<const uint8_t> is_halluc,
                                          double alpha, double z) noexcept {
    RcpsCalibration out;
    out.tau = -std::numeric_limits<float>::infinity();
    const size_t n = std::min(sorted_scores.size(), is_halluc.size());
    int cum_hall = 0;
    for (size_t idx = 1; idx <= n; ++idx) {
        cum_hall += is_halluc[idx - 1] ? 1 : 0;
        const double bound = (double(cum_hall) + 1.0 + z * std::sqrt(double(cum_hall) + 1.0)) / (double(idx) + 1.0);
        if (bound <= alpha) {
            out.ok = true;
            out.idx = int(idx);
            out.cum_hall = cum_hall;
            out.bound = bound;
            out.tau = sorted_scores[idx - 1];
        }
    }
    return out;
}

inline void requantize(MondrianAciState& s, int domain, std::span<const float> sorted_cal_scores) noexcept {
    if (domain < 0 || domain >= kDomains) return;
    const int k = conformal_rank(int(sorted_cal_scores.size()), double(s.alpha[size_t(domain)]));
    if (k <= 0) { s.tau[size_t(domain)] = -std::numeric_limits<float>::infinity(); return; }
    s.tau[size_t(domain)] = sorted_cal_scores[size_t(k) - 1];
}

inline Rates evaluate(std::span<const float> scores, std::span<const uint8_t> is_halluc, float tau) noexcept {
    Rates r;
    const size_t n = std::min(scores.size(), is_halluc.size());
    for (size_t i = 0; i < n; ++i) {
        if (!(scores[i] <= tau)) continue;  // abstained
        ++r.answered;
        if (is_halluc[i]) ++r.hallucinated;
    }
    if (n > 0) r.coverage = double(r.answered) / double(n);
    if (r.answered > 0) r.p_hall_given_ans = double(r.hallucinated) / double(r.answered);
    return r;
}

} // namespace conformal

} // namespace hf::nemochonk::n33
