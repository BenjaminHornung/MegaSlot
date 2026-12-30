#pragma once

// EVICT-lite: startup cost-model / survival-EMA planner for adaptive MTP
// verification depth (arXiv:2605.00342).
//
// For a draft length k the engine pays one draft of k tokens plus one verify of
// k + 1 tokens, and earns 1 + sum_{j<k} P(accepted >= j + 1) emitted tokens.
// The planner keeps a measured cost table C(k) and a per-position survival EMA,
// and picks k* = argmax_k E_tok(k) / C(k).
//
// Header-only and GPU-free: engine.cu and the pure CPU unit test
// (tests/test_evict_mtp.cpp) share exactly this implementation. No CUDA types
// are referenced here, and every decision is host-side (zero per-step syncs).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace hf {

// Opt-in configuration. Defaults are the upstream behaviour: disabled.
struct EvictConfig {
    bool  enabled        = false;
    float alpha          = 0.06f;
    int   probe_interval = 32;
};

struct EvictPlanner {
    static constexpr int   MAX_K                  = 5;
    static constexpr float DEFAULT_ALPHA          = 0.06f;
    static constexpr int   DEFAULT_PROBE_INTERVAL = 32;
    static constexpr float MIN_SURV               = 0.01f;
    static constexpr float MAX_SURV               = 0.99f;
    // Exploration only probes one position deeper while the current frontier
    // still looks promising; below this the draft is simply too weak to spend on.
    static constexpr float PROBE_SURV_FLOOR       = 0.35f;

    // C(k) = C_draft(k) + C_verify(k + 1) in milliseconds. Index 0 is unused.
    // Defaults are the linear fallback C(k) = 1.0 + 0.12 * k used whenever the
    // startup micro-profiler cannot run (graph capture off, no MTP, failure).
    float cost_ms[MAX_K + 1] = {0.0f, 1.12f, 1.24f, 1.36f, 1.48f, 1.60f};

    // surv_ema[j] = P(accepted >= j + 1), i.e. the probability that draft
    // position j survives verification. Initialised from the EVICT-lite prior.
    float surv_ema[MAX_K] = {0.82f, 0.65f, 0.50f, 0.36f, 0.24f};

    float alpha          = DEFAULT_ALPHA;
    int   probe_interval = DEFAULT_PROBE_INTERVAL;
    int   steps          = 0;

    // Exploration bookkeeping. `select_k` is const, so consuming a pending
    // probe and remembering the last decision happen through mutable fields.
    mutable int probe_k_        = 0;
    mutable int last_selected_k_ = 1;
    mutable int last_max_k_      = MAX_K;
    int         probe_countdown_ = DEFAULT_PROBE_INTERVAL;

    static constexpr float default_cost(int k) {
        return 1.0f + 0.12f * static_cast<float>(k);
    }

    static constexpr float default_survival(int j) {
        constexpr float kInit[MAX_K] = {0.82f, 0.65f, 0.50f, 0.36f, 0.24f};
        return (j >= 0 && j < MAX_K) ? kInit[j] : MIN_SURV;
    }

    // Sanitised cost: out-of-range, zero, negative, NaN and Inf entries fall
    // back to the linear default so a bad measurement can never poison argmax.
    float cost(int k) const {
        if (k < 0 || k > MAX_K) return default_cost(std::max(1, std::min(k, MAX_K)));
        const float c = cost_ms[k];
        return (std::isfinite(c) && c > 0.0f) ? c : default_cost(k);
    }

    // Sanitised and range-clamped survival for position j (no monotonic fix).
    float survival(int j) const {
        if (j < 0 || j >= MAX_K) return MIN_SURV;
        const float s = surv_ema[j];
        if (!std::isfinite(s)) return default_survival(j);
        return std::min(MAX_SURV, std::max(MIN_SURV, s));
    }

    // Expected emitted tokens for draft length k:
    //   E_tok(k) = 1 + sum_{j=0}^{k-1} surv[j]
    // Survival is made monotonically non-increasing during evaluation
    // (surv[j] <= surv[j-1]) so a noisy EMA can never invent an extra token.
    float expected_tokens(int k) const {
        k = std::max(0, std::min(k, MAX_K));
        float e = 1.0f;
        float prev = 1.0f;
        for (int j = 0; j < k; ++j) {
            const float s = std::min(prev, survival(j));
            prev = s;
            e += s;
        }
        return e;
    }

    // Cost-normalised utility E_tok(k) / C(k); exposed for tests and telemetry.
    float utility(int k) const {
        k = std::max(1, std::min(k, MAX_K));
        return expected_tokens(k) / cost(k);
    }

    // k* = argmax_{1..max_k} E_tok(k) / C(k). Ties prefer the smaller (cheaper)
    // k. A pending exploration probe may lift the choice by exactly one.
    int select_k(int max_k) const {
        max_k = std::max(1, std::min(max_k, MAX_K));
        int best = 1;
        float best_u = -1.0f;
        for (int k = 1; k <= max_k; ++k) {
            const float u = utility(k);
            if (u > best_u + 1e-9f) {
                best_u = u;
                best = k;
            }
        }
        if (probe_k_ > best && probe_k_ <= max_k) best = probe_k_;
        probe_k_ = 0;
        last_selected_k_ = best;
        last_max_k_ = max_k;
        return best;
    }

    // Feed one verified step: drafted_k positions were tested, accepted_cnt
    // of them accepted (accepted_cnt <= drafted_k). Only tested positions are
    // updated. Every `probe_interval` steps, if k < max_k and the frontier still
    // survives reasonably often, arm a one-step probe at k + 1 so a later rise
    // in acceptance can be re-discovered instead of locking in a small k.
    void observe(int drafted_k, int accepted_cnt) {
        drafted_k = std::max(0, std::min(drafted_k, MAX_K));
        accepted_cnt = std::max(0, std::min(accepted_cnt, drafted_k));
        const float a = (std::isfinite(alpha) && alpha > 0.0f && alpha < 1.0f) ? alpha : DEFAULT_ALPHA;
        for (int j = 0; j < drafted_k; ++j) {
            const float obs = (j < accepted_cnt) ? 1.0f : 0.0f;
            float next = a * obs + (1.0f - a) * survival(j);
            if (!std::isfinite(next)) next = default_survival(j);
            surv_ema[j] = std::min(MAX_SURV, std::max(MIN_SURV, next));
        }
        ++steps;
        const int interval = std::max(1, probe_interval);
        if (probe_countdown_ > interval) probe_countdown_ = interval;
        if (--probe_countdown_ <= 0) {
            probe_countdown_ = interval;
            const int k = std::max(1, std::min(last_selected_k_, MAX_K));
            if (k < last_max_k_ && survival(k - 1) > PROBE_SURV_FLOOR) probe_k_ = k + 1;
        }
    }

    void set_cost(int k, float ms) {
        if (k < 1 || k > MAX_K) return;
        cost_ms[k] = (std::isfinite(ms) && ms > 0.0f) ? ms : default_cost(k);
    }

    void reset_cost_curve() {
        for (int k = 1; k <= MAX_K; ++k) cost_ms[k] = default_cost(k);
    }

    // Clean reset for a fresh prompt/request. The engine keeps warmed EMAs
    // across requests by default (acceptance behaviour is model, not prompt,
    // specific); call this when a caller wants a cold planner.
    void reset_session() {
        for (int j = 0; j < MAX_K; ++j) surv_ema[j] = default_survival(j);
        steps = 0;
        probe_k_ = 0;
        last_selected_k_ = 1;
        last_max_k_ = MAX_K;
        probe_countdown_ = std::max(1, probe_interval);
    }
};

// ============================================================================
// Cost-Based Multi-Source EVICT Draft Planner with k=0 Baseline (NemoChonk)
// ============================================================================
// Compares every candidate (source, k) with k in [1..MAX_K] against pure M=1
// (k=0 -> U_0 = 1 / T_m1):
//   U(src, k) = (1 + sum_{j<k} mono_surv(src, j)) / (C_verify[k] + D_src[k])
// Tracks per-source survival EMAs shrunk toward a prior, online T_m1 / C_verify
// / D_src costs, and a ~1% elapsed-time probe budget for recovering sources.

enum class DraftSource : int {
    None = 0,   // k=0 (pure M=1)
    Mtp,
    Suffix3,
    Suffix4,
    Suffix5,
    Suffix6,    // match length >= 6
    Clm4,       // CLM match length 4..5
    Clm6,       // CLM match length 6..7
    Clm8,       // CLM match length 8..11
    Clm12,      // CLM match length >= 12
    Hybrid,     // MTP + suffix tail extension
    Gaad,
    Count
};

inline const char* draft_source_name(DraftSource s) noexcept {
    switch (s) {
        case DraftSource::None:    return "none";
        case DraftSource::Mtp:     return "mtp";
        case DraftSource::Suffix3: return "suffix3";
        case DraftSource::Suffix4: return "suffix4";
        case DraftSource::Suffix5: return "suffix5";
        case DraftSource::Suffix6: return "suffix6";
        case DraftSource::Clm4:    return "clm4";
        case DraftSource::Clm6:    return "clm6";
        case DraftSource::Clm8:    return "clm8";
        case DraftSource::Clm12:   return "clm12";
        case DraftSource::Hybrid:  return "hybrid";
        case DraftSource::Gaad:    return "gaad";
        default:                   return "unknown";
    }
}

inline DraftSource suffix_source_for_match_len(int match_len) noexcept {
    if (match_len >= 6) return DraftSource::Suffix6;
    if (match_len == 5) return DraftSource::Suffix5;
    if (match_len == 4) return DraftSource::Suffix4;
    if (match_len == 3) return DraftSource::Suffix3;
    return DraftSource::None;
}

inline DraftSource clm_source_for_match_len(size_t match_len) noexcept {
    if (match_len >= 12) return DraftSource::Clm12;
    if (match_len >= 8)  return DraftSource::Clm8;
    if (match_len >= 6)  return DraftSource::Clm6;
    if (match_len >= 4)  return DraftSource::Clm4;
    return DraftSource::None;
}

// In parent-first order. The mandatory M=1 row is implicit (parent == -1).
// Probability is conditional on reaching the parent and must be finite.
struct TreeNodeSpec {
    int parent = -1;
    float accept_probability = 0.0f;
};

struct TreePruneResult {
    uint8_t mask = 0;  // Bit i selects candidate i. Dispatch in input order.
    int verify_rows = 1;
    float utility = 0.0f; // Expected emitted tokens per millisecond.
};

struct CostBasedDraftPlanner {
    static constexpr int   MAX_K       = 7;
    static constexpr int   NUM_SOURCES = static_cast<int>(DraftSource::Count);
    static constexpr float MIN_SURV            = 0.01f;
    static constexpr float MAX_SURV            = 0.99f;
    static constexpr float DEFAULT_MTP_ABSTAIN = 0.08f;

    // Wave-63 measured Core v7++ verify latencies T_verify(M = K + 1) in ms:
    //   M=1 (K=0): 8.68, M=2 (K=1): 10.49, M=3 (K=2): 12.70 (strictly dominated by M=4),
    //   M=4 (K=3): 12.68, M=5 (K=4): 15.64 (M=4->5 cliff), M=6 (K=5): 17.75,
    //   M=7 (K=6): 18.10, M=8 (K=7): 19.00.
    static constexpr float kWave63VerifyMs[MAX_K + 1] = {
        8.68f, 10.49f, 12.70f, 12.68f, 15.64f, 17.75f, 18.10f, 19.00f
    };

    // Wave-78 T2 (Neon #4 Bug E1): context-regime bucketed cost tables. Hardware verify costs
    // differ by >4x between a dense short chat, a hot-VRAM-tier sparse chat and a post-spill long
    // context, so the learned T_m1 / C_verify / tree tables are snapshotted per regime. Switching
    // regimes never cross-pollutes them (a 335K chat must not inherit a short chat's 11 ms T_m1).
    // Boundaries follow NEFON_8M_HOT_VRAM_TIER_TOKENS (163,840) and the dense-window size (2048).
    static constexpr int     NUM_CTX_REGIMES         = 3;
    static constexpr int     NUM_V4_TIERS            = 3; // 0: none/low, 1: medium, 2: high/max/persistent
    static constexpr int     NUM_LORA_STATES         = 2; // 0: base, 1: lora active
    static constexpr int     NUM_COST_CLASSES        = NUM_CTX_REGIMES * NUM_V4_TIERS * NUM_LORA_STATES; // 18
    static constexpr int64_t kRegimeDenseMaxTokens    = 2048;    // regime 0: <= 2048 (dense)
    static constexpr int64_t kRegimeHotTierMaxTokens  = 163840;  // regime 1: 2049..163840 (hot VRAM tier)
    // regime 2: > 163840 (spilled long context: native-8M pinned pools, M=1 cliff)

    static constexpr int cost_class_index(int ctx_regime, int v4_tier, bool lora_active) noexcept {
        const int r = (ctx_regime < 0) ? 0 : ((ctx_regime >= NUM_CTX_REGIMES) ? (NUM_CTX_REGIMES - 1) : ctx_regime);
        const int t = (v4_tier < 0) ? 0 : ((v4_tier >= NUM_V4_TIERS) ? (NUM_V4_TIERS - 1) : v4_tier);
        const int l = lora_active ? 1 : 0;
        return (r * NUM_V4_TIERS + t) * NUM_LORA_STATES + l;
    }

    // Maps V4EffortTier (0=None, 1=Low, 2=Medium, 3=High, 4=Max, 5=Persistent) to 3 tier buckets.
    static constexpr int v4_tier_bucket(int v4_effort_tier_enum) noexcept {
        if (v4_effort_tier_enum <= 1) return 0;
        if (v4_effort_tier_enum == 2) return 1;
        return 2;
    }

    struct RegimeCosts {
        float    t_m1_ms                           = kWave63VerifyMs[0];
        uint32_t m1_obs                            = 0;
        uint8_t  m1_outlier_streak                 = 0;
        float    verify_cost_ms[MAX_K + 1]         = {};
        uint32_t verify_obs[MAX_K + 1]             = {};
        uint8_t  verify_outlier_streak[MAX_K + 1]  = {};
        uint32_t cold_capture_seen_mask            = 0u;
        float    tree_row_ms                       = 1.02f;
        float    tree_width_ms[MAX_K + 1]          = {};
        uint32_t tree_width_obs[MAX_K + 1]         = {};
        uint8_t  tree_width_outlier_streak[MAX_K + 1] = {};

        RegimeCosts() noexcept { reset_defaults(); }
        void reset_defaults() noexcept {
            t_m1_ms            = kWave63VerifyMs[0];
            m1_obs             = 0;
            m1_outlier_streak  = 0;
            cold_capture_seen_mask = 0u;
            tree_row_ms        = 1.02f;
            for (int k = 0; k <= MAX_K; ++k) {
                verify_cost_ms[k]           = default_verify_cost(k);
                verify_obs[k]               = 0;
                verify_outlier_streak[k]    = 0;
                tree_width_ms[k]            = 0.0f;
                tree_width_obs[k]           = 0;
                tree_width_outlier_streak[k] = 0;
            }
        }
    };

    struct DynamicKResult {
        int   k                = 0;     // Optimal draft length K in [0..k_max] (M = K + 1)
        int   verify_rows      = 1;     // M = K + 1
        float expected_tokens  = 1.0f;  // E[L(K)] = 1 + sum_{j=0}^{K-1} S_j
        float cost_ms          = 0.0f;  // T_verify(K + 1) + T_draft(K)
        float utility          = 0.0f;  // E[L(K)] / T(K) in tok/ms
        int   dinkelbach_iters = 0;     // Exact Dinkelbach iterations until F(lambda) == 0
    };

    struct SourceState {
        float    prior_surv[MAX_K]    = {};
        float    surv_ema[MAX_K]      = {};
        uint32_t obs_cnt[MAX_K]       = {};
        float    draft_ms[MAX_K + 1]          = {};
        uint32_t draft_obs[MAX_K + 1]         = {};
        uint8_t  draft_outlier_streak[MAX_K + 1] = {};
        float    abstain_ema          = 0.0f;
        uint32_t abstain_obs          = 0;
        float    prior_n              = 2.0f;
        uint32_t rounds               = 0;
    };

    struct Candidate {
        DraftSource source = DraftSource::None;
        int         max_k  = 0;
    };

    struct Decision {
        DraftSource source   = DraftSource::None;
        int         k        = 0;
        float       utility  = 0.0f;
        bool        is_probe = false;
    };

    SourceState sources[NUM_SOURCES] = {};

    // Online wall-clock cost tables (milliseconds), seeded with Wave-63 measured Core v7++ curve.
    float    t_m1_ms                        = kWave63VerifyMs[0];
    uint32_t m1_obs                         = 0;
    uint8_t  m1_outlier_streak              = 0;
    float    verify_cost_ms[MAX_K + 1]      = {};
    uint32_t verify_obs[MAX_K + 1]          = {};
    uint8_t  verify_outlier_streak[MAX_K + 1] = {};
    // Cold-capture outlier guard (Wave-76B): tracks first observation per verify width k
    // so a one-time HIP graph capture spike (e.g. 14.8 ms vs 7.4 ms steady M=2) never poisons
    // verify_cost_ms[k] while acceptance tracking still proceeds normally.
    bool     capture_guard_enabled          = true;
    uint32_t cold_capture_seen_mask         = 0u;
    // Wave-84 TB: opt-in utility-per-ms M=2..6 planner (NEFON_EVICT_UTILITY_V2=0):
    //   - scales unobserved widths (verify_obs[k]==0) from the nearest warm anchor ratio
    //   - periodically probes K+1 / K+2 when acceptance is high (p_acc > 0.60)
    //   - accelerates downward convergence when an upward probe measures >25% faster latency
    bool     utility_v2_enabled             = false;
    int      utility_v2_probe_interval      = 16;
    float    utility_v2_high_acc_thresh     = 0.60f;
    int      steps_since_up_probe_          = 0;
    int      up_probe_toggle_               = 0;

    // Per-(regime, v4_tier, lora_active) snapshots (18 classes). `regime_saved_` mirrors
    // the default (v4_tier=0, lora_active=false) slice for existing callers/tests.
    RegimeCosts cost_class_saved_[NUM_COST_CLASSES];
    RegimeCosts regime_saved_[NUM_CTX_REGIMES];
    int         ctx_regime_ = 0;
    int         v4_tier_ = 0;
    bool        lora_active_ = false;
    int         cost_class_ = 0;
    int64_t     hot_tier_max_tokens_ = kRegimeHotTierMaxTokens;
    // Tree timing is isolated from linear-chain verification.
    float tree_row_ms = 1.02f;
    float tree_width_ms[MAX_K + 1] = {};
    uint32_t tree_width_obs[MAX_K + 1] = {};
    uint8_t tree_width_outlier_streak[MAX_K + 1] = {};
    float tree_accept_bias[MAX_K] = {};
    bool tree_accept_calibrated = false;

    float    surv_alpha         = 0.08f;
    float    cost_alpha         = 0.12f;
    float    probe_budget_frac  = 0.02f;   // 2% elapsed decode time (caps hard-phase loss, avoids k=0 stalls)
    float    min_elapsed_probe  = 25.0f;   // ms before probing is allowed
    int      probe_cooldown     = 8;       // minimum steps between probes
    float    elapsed_decode_ms  = 0.0f;
    float    probe_spent_ms     = 0.0f;
    int      steps_since_probe  = 0;
    uint64_t total_probes       = 0;
    uint64_t total_decisions    = 0;

    CostBasedDraftPlanner() {
        reset_all();
    }

    static constexpr float wave63_verify_cost(int k) noexcept {
        const int ck = (k < 0) ? 0 : ((k > MAX_K) ? MAX_K : k);
        return kWave63VerifyMs[ck];
    }

    static float default_verify_cost(int k) noexcept {
        return wave63_verify_cost(k);
    }

    static float default_mtp_draft_cost(int k) noexcept {
        k = std::max(0, std::min(k, MAX_K));
        if (k == 0) return 0.0f;
        // Calibrated from measured E7b (MTP_CHAIN_K=1, INGRAPH_MTP_KV=1, NT=1): ~1.59 ms at k_bar=1.23.
        return 1.50f + 0.35f * static_cast<float>(k - 1);
    }

    static bool is_free_source(DraftSource s) noexcept {
        return s == DraftSource::Suffix3 || s == DraftSource::Suffix4 ||
               s == DraftSource::Suffix5 || s == DraftSource::Suffix6 ||
               s == DraftSource::Clm4    || s == DraftSource::Clm6    ||
               s == DraftSource::Clm8    || s == DraftSource::Clm12   ||
               s == DraftSource::Gaad;
    }

    void init_source_priors(DraftSource s) noexcept {
        auto& st = sources[static_cast<int>(s)];
        for (int k = 0; k <= MAX_K; ++k) {
            st.draft_ms[k] = 0.0f;
            st.draft_obs[k] = 0;
            st.draft_outlier_streak[k] = 0;
        }
        for (int j = 0; j < MAX_K; ++j) {
            st.obs_cnt[j] = 0;
        }
        st.abstain_ema = 0.0f;
        st.abstain_obs = 0;
        st.rounds = 0;
        switch (s) {
            case DraftSource::Mtp: {
                // Calibrated for FastMTP-v6-256 v3 (~60-74% survival): start optimistic at k=5..6
                // so turn starts are never starved at k<=3 while still adapting downward via EMA.
                constexpr float p[MAX_K] = {0.74f, 0.62f, 0.52f, 0.44f, 0.36f, 0.28f, 0.22f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                for (int k = 1; k <= MAX_K; ++k) st.draft_ms[k] = default_mtp_draft_cost(k);
                st.abstain_ema = DEFAULT_MTP_ABSTAIN;
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Suffix3: {
                // Conservative prior: suffix@len=3 stays gated OFF until evidence proves it beats k=0.
                constexpr float p[MAX_K] = {0.18f, 0.08f, 0.04f, 0.02f, 0.01f, 0.01f, 0.01f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 3.0f;
                break;
            }
            case DraftSource::Suffix4: {
                // Zero draft cost: break-even is ~16% per position, so allow full k=5..6 unless rejected.
                constexpr float p[MAX_K] = {0.60f, 0.48f, 0.38f, 0.30f, 0.24f, 0.20f, 0.16f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Suffix5: {
                constexpr float p[MAX_K] = {0.72f, 0.60f, 0.50f, 0.42f, 0.35f, 0.28f, 0.22f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Suffix6: {
                constexpr float p[MAX_K] = {0.85f, 0.76f, 0.68f, 0.60f, 0.52f, 0.44f, 0.36f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm4: {
                // P2-7: 4..5-gram CLM sits below in-context Suffix5+ so exact local context wins.
                constexpr float p[MAX_K] = {0.62f, 0.50f, 0.40f, 0.32f, 0.25f, 0.20f, 0.16f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm6: {
                constexpr float p[MAX_K] = {0.74f, 0.64f, 0.54f, 0.45f, 0.37f, 0.30f, 0.24f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm8: {
                constexpr float p[MAX_K] = {0.82f, 0.74f, 0.66f, 0.58f, 0.50f, 0.42f, 0.34f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm12: {
                constexpr float p[MAX_K] = {0.88f, 0.82f, 0.76f, 0.70f, 0.64f, 0.58f, 0.52f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Hybrid: {
                constexpr float p[MAX_K] = {0.65f, 0.50f, 0.40f, 0.32f, 0.25f, 0.20f, 0.16f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                for (int k = 1; k <= MAX_K; ++k) st.draft_ms[k] = default_mtp_draft_cost(std::min(k, 3));
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Gaad: {
                constexpr float p[MAX_K] = {0.55f, 0.40f, 0.28f, 0.18f, 0.12f, 0.08f, 0.05f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            default: {
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = MIN_SURV;
                st.prior_n = 1.0f;
                break;
            }
        }
    }

    void reset_all() noexcept {
        for (int i = 0; i < NUM_SOURCES; ++i) {
            init_source_priors(static_cast<DraftSource>(i));
        }
        for (int c = 0; c < NUM_COST_CLASSES; ++c) cost_class_saved_[c].reset_defaults();
        for (int r = 0; r < NUM_CTX_REGIMES; ++r) regime_saved_[r].reset_defaults();
        ctx_regime_ = 0;
        v4_tier_ = 0;
        lora_active_ = false;
        cost_class_ = 0;
        load_regime_costs_(cost_class_saved_[0]);
        std::fill_n(tree_accept_bias, MAX_K, 0.0f);
        tree_accept_calibrated = false;
        elapsed_decode_ms = 0.0f;
        probe_spent_ms = 0.0f;
        steps_since_probe = 0;
        total_probes = 0;
        total_decisions = 0;
        cold_capture_seen_mask = 0u;
        steps_since_up_probe_ = 0;
        up_probe_toggle_ = 0;
    }

    // Per-request reset: preserves learned hardware cost model (T_m1, C_verify, D_src),
    // resets per-source survival EMAs and probe budget so each prompt adapts cleanly.
    void reset_session() noexcept {
        std::fill_n(tree_accept_bias, MAX_K, 0.0f);
        tree_accept_calibrated = false;
        for (int i = 0; i < NUM_SOURCES; ++i) {
            auto& st = sources[i];
            for (int j = 0; j < MAX_K; ++j) {
                st.surv_ema[j] = st.prior_surv[j];
                st.obs_cnt[j] = 0;
            }
            st.abstain_ema = (i == static_cast<int>(DraftSource::Mtp)) ? DEFAULT_MTP_ABSTAIN : 0.0f;
            st.abstain_obs = 0;
            st.rounds = 0;
        }
        elapsed_decode_ms = 0.0f;
        probe_spent_ms = 0.0f;
        steps_since_probe = 0;
        total_probes = 0;
        total_decisions = 0;
        if (!utility_v2_enabled) {
            cold_capture_seen_mask = 0u;
        }
        steps_since_up_probe_ = 0;
        up_probe_toggle_ = 0;
    }


    // Regime bucket for a prompt length (static default + instance dynamic hot-tier boundary).
    static int context_regime_for_tokens(int64_t prompt_tokens) noexcept {
        if (prompt_tokens <= kRegimeDenseMaxTokens) return 0;
        if (prompt_tokens <= kRegimeHotTierMaxTokens) return 1;
        return 2;
    }

    int context_regime_for_tokens_live(int64_t prompt_tokens) const noexcept {
        if (prompt_tokens <= kRegimeDenseMaxTokens) return 0;
        if (hot_tier_max_tokens_ > kRegimeDenseMaxTokens &&
            prompt_tokens <= hot_tier_max_tokens_) return 1;
        return 2;
    }

    void set_hot_tier_max_tokens(int64_t hot_tier_tokens) noexcept {
        hot_tier_max_tokens_ = (hot_tier_tokens > 0) ? hot_tier_tokens : 0;
    }

    int context_regime() const noexcept { return ctx_regime_; }
    int v4_tier() const noexcept { return v4_tier_; }
    bool lora_active() const noexcept { return lora_active_; }
    int cost_class() const noexcept { return cost_class_; }

    // Switch active (ctx_regime, v4_tier, lora_active) cost class using the END position
    // of the operation (e.g. pos + M for verify rounds). Same-class calls are a fast no-op.
    void set_cost_class(int64_t end_tokens, int v4_tier, bool lora_active) noexcept {
        const int r = context_regime_for_tokens_live(end_tokens);
        const int t = std::clamp(v4_tier, 0, NUM_V4_TIERS - 1);
        const bool l = lora_active;
        const int target = cost_class_index(r, t, l);
        if (target == cost_class_ && r == ctx_regime_ && t == v4_tier_ && l == lora_active_) return;
        save_regime_costs_(cost_class_saved_[cost_class_]);
        if (v4_tier_ == 0 && !lora_active_) {
            regime_saved_[ctx_regime_] = cost_class_saved_[cost_class_];
        }
        load_regime_costs_(cost_class_saved_[target]);
        ctx_regime_ = r;
        v4_tier_ = t;
        lora_active_ = l;
        cost_class_ = target;
        // Preserve target class's loaded cold_capture_seen_mask (initialized to 0u in reset_defaults()).
    }

    // Update regime using the END of the verify round (`pos + M`), not its start (`pos`).
    void set_context_regime_for_round(int64_t pos, int verify_rows) noexcept {
        const int64_t m = (verify_rows > 0) ? static_cast<int64_t>(verify_rows) : 0;
        const int64_t end_pos = (pos > 0) ? (pos + m) : m;
        set_cost_class(end_pos, v4_tier_, lora_active_);
    }

    // Call once per request (after reset_session()) and cheaply per round so mid-turn spills
    // never pollute regime 1. Same-regime calls are a 1-branch no-op that preserves learned state.
    void set_context_regime(int64_t prompt_tokens) noexcept {
        set_cost_class(prompt_tokens, v4_tier_, lora_active_);
    }

    void save_regime_costs_(RegimeCosts& s) const noexcept {
        s.t_m1_ms = t_m1_ms;
        s.m1_obs  = m1_obs;
        s.m1_outlier_streak = m1_outlier_streak;
        s.cold_capture_seen_mask = cold_capture_seen_mask;
        s.tree_row_ms = tree_row_ms;
        for (int k = 0; k <= MAX_K; ++k) {
            s.verify_cost_ms[k]           = verify_cost_ms[k];
            s.verify_obs[k]               = verify_obs[k];
            s.verify_outlier_streak[k]    = verify_outlier_streak[k];
            s.tree_width_ms[k]            = tree_width_ms[k];
            s.tree_width_obs[k]           = tree_width_obs[k];
            s.tree_width_outlier_streak[k] = tree_width_outlier_streak[k];
        }
    }

    void load_regime_costs_(const RegimeCosts& s) noexcept {
        t_m1_ms = s.t_m1_ms;
        m1_obs  = s.m1_obs;
        m1_outlier_streak = s.m1_outlier_streak;
        cold_capture_seen_mask = s.cold_capture_seen_mask;
        tree_row_ms = s.tree_row_ms;
        for (int k = 0; k <= MAX_K; ++k) {
            verify_cost_ms[k]           = s.verify_cost_ms[k];
            verify_obs[k]               = s.verify_obs[k];
            verify_outlier_streak[k]    = s.verify_outlier_streak[k];
            tree_width_ms[k]            = s.tree_width_ms[k];
            tree_width_obs[k]           = s.tree_width_obs[k];
            tree_width_outlier_streak[k] = s.tree_width_outlier_streak[k];
        }
    }
    float effective_verify_cost(int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        if (!utility_v2_enabled || is_verify_warm(k)) return verify_cost(k);
        int ref_k = -1;
        const float ref_ms = nearest_warm_ref_ms_and_k(k, &ref_k);
        if (ref_k >= 0 && std::isfinite(ref_ms) && ref_ms > 0.05f) {
            const float ref_def = default_verify_cost(ref_k);
            if (ref_def > 0.05f) {
                const float scale = std::clamp(ref_ms / ref_def, 0.45f, 4.0f);
                return std::max(0.1f, default_verify_cost(k) * scale);
            }
        }
        return verify_cost(k);
    }

    float effective_t_m1() const noexcept {
        if (!utility_v2_enabled || m1_obs > 0u) {
            return (std::isfinite(t_m1_ms) && t_m1_ms > 0.05f) ? t_m1_ms : kWave63VerifyMs[0];
        }
        return effective_verify_cost(0);
    }

    float baseline_utility() const noexcept {
        const float t = effective_t_m1();
        return 1.0f / t;
    }

    // Online EMA latency calibration hook for verify width M = k + 1.
    // Converges smoothly from Wave-63 defaults to live post-Wave-64 latencies as M=5..8 drop.
    void observe_verify_latency(int k, float verify_ms) noexcept {
        if (k < 0 || k > MAX_K) return;
        if (!(std::isfinite(verify_ms) && verify_ms > 0.1f && verify_ms < 500.0f)) return;
        if (k == 0) {
            record_m1(verify_ms);
            return;
        }
        elapsed_decode_ms += verify_ms;
        if (should_skip_cold_capture(k, verify_ms)) return;
        update_cost_ema(verify_cost_ms[k], verify_obs[k], verify_outlier_streak[k], verify_ms);
        rescale_m1_after_verify_shift(k);
    }

    // Seed/replace the verify latency curve (e.g. startup micro-profiler or post-Wave-64 curve).
    void set_verify_cost_table(const float* ms_table, int count) noexcept {
        if (!ms_table || count <= 0) return;
        const int n = std::min(count, MAX_K + 1);
        for (int k = 0; k < n; ++k) {
            if (std::isfinite(ms_table[k]) && ms_table[k] > 0.05f && ms_table[k] < 500.0f) {
                verify_cost_ms[k] = ms_table[k];
                verify_obs[k] = 0;
                verify_outlier_streak[k] = 0;
            }
        }
        t_m1_ms = verify_cost_ms[0];
        m1_obs = 0;
        m1_outlier_streak = 0;
        cold_capture_seen_mask = 0u;
    }

    void load_wave63_defaults() noexcept {
        set_verify_cost_table(kWave63VerifyMs, MAX_K + 1);
    }

    // Exact Dinkelbach fractional programming over K in [0..k_max]:
    //   K* = argmax_{K in 0..k_max} E[L(K)] / (T_verify(K + 1) + T_draft(K))
    // where surv[j] = P(accepted >= j + 1) (enforced monotonically non-increasing in [0, 1]).
    // Under the Wave-63 curve (T(3)=12.68 < T(2)=12.70), strictly dominated K=2 (M=3) is
    // NEVER selected over K=3 (M=4) whenever k_max >= 3 and T_draft(3) - T_draft(2) < 0.02 ms.
    DynamicKResult select_dynamic_k_from_survival(
        const float* surv,
        int k_max,
        const float* draft_ms = nullptr) const noexcept
    {
        const int cap = std::max(0, std::min(k_max, MAX_K));
        double e_tok[MAX_K + 1];
        double t_ms[MAX_K + 1];
        e_tok[0] = 1.0;
        t_ms[0]  = static_cast<double>(verify_cost(0));
        double prev_s = 1.0;
        for (int k = 1; k <= cap; ++k) {
            double s = 0.0;
            if (surv) {
                const float raw = surv[k - 1];
                if (std::isfinite(raw)) {
                    s = std::clamp(static_cast<double>(raw), 0.0, 1.0);
                }
            }
            if (s > prev_s) s = prev_s;
            prev_s = s;
            e_tok[k] = e_tok[k - 1] + s;
            double d = 0.0;
            if (draft_ms && std::isfinite(draft_ms[k]) && draft_ms[k] > 0.0f) {
                d = static_cast<double>(draft_ms[k]);
            }
            t_ms[k] = static_cast<double>(verify_cost(k)) + d;
        }

        int best_k = 0;
        double lambda = e_tok[0] / t_ms[0];
        int iters = 0;
        for (int iter = 0; iter <= MAX_K + 1; ++iter) {
            ++iters;
            int cand_k = best_k;
            double best_f = e_tok[best_k] - lambda * t_ms[best_k];
            for (int k = 0; k <= cap; ++k) {
                const double f = e_tok[k] - lambda * t_ms[k];
                if (f > best_f + 1e-12 ||
                    (std::abs(f - best_f) <= 1e-12 && t_ms[k] < t_ms[cand_k] - 1e-12)) {
                    best_f = f;
                    cand_k = k;
                }
            }
            best_k = cand_k;
            if (best_f <= 1e-12 * t_ms[best_k]) {
                break;
            }
            lambda = e_tok[best_k] / t_ms[best_k];
        }

        DynamicKResult res;
        res.k                = best_k;
        res.verify_rows      = best_k + 1;
        res.expected_tokens  = static_cast<float>(e_tok[best_k]);
        res.cost_ms          = static_cast<float>(t_ms[best_k]);
        res.utility          = static_cast<float>(e_tok[best_k] / t_ms[best_k]);
        res.dinkelbach_iters = iters;
        return res;
    }

    // Exact Dinkelbach dynamic-K from per-step conditional acceptance probabilities p_1..p_{k_max}
    // (where cumulative survival S_j = prod_{i=0..j} clamp(p_i, 0, 1)).
    DynamicKResult select_dynamic_k_dinkelbach(
        const float* cond_probs,
        int k_max,
        const float* draft_ms = nullptr) const noexcept
    {
        const int cap = std::max(0, std::min(k_max, MAX_K));
        float surv[MAX_K] = {};
        double acc = 1.0;
        for (int j = 0; j < cap; ++j) {
            double p = 0.0;
            if (cond_probs && std::isfinite(cond_probs[j])) {
                p = std::clamp(static_cast<double>(cond_probs[j]), 0.0, 1.0);
            }
            acc *= p;
            surv[j] = static_cast<float>(acc);
        }
        return select_dynamic_k_from_survival(surv, cap, draft_ms);
    }

    // Exact Dinkelbach dynamic-K using a DraftSource's learned draft_ms[k] overhead table.
    DynamicKResult select_dynamic_k_for_source(
        DraftSource s,
        const float* cond_probs,
        int k_max) const noexcept
    {
        const int cap = std::max(0, std::min(k_max, MAX_K));
        float d_ms[MAX_K + 1] = {};
        for (int k = 1; k <= cap; ++k) {
            d_ms[k] = draft_cost(s, k);
        }
        return select_dynamic_k_dinkelbach(cond_probs, cap, d_ms);
    }

    // Exact Dinkelbach tree pruning against the real non-linear verify_cost(k) table.
    // Descending reach order guarantees every prefix of size k is prefix-closed and maximizes
    // E[L] among all size-k subsets, so Dinkelbach over k=0..cap finds the global tree optimum
    // even across non-monotone costs (M=3 > M=4) and cliffs (M=4 -> M=5).
    TreePruneResult select_optimal_tree_measured(
        const TreeNodeSpec* nodes,
        int count,
        int max_rows = MAX_K + 1,
        const float* draft_ms = nullptr) const noexcept
    {
        const float base_ms = verify_cost(0);
        TreePruneResult result{0, 1, 1.0f / base_ms};
        if (!nodes || count < 1 || count > MAX_K || max_rows <= 1) return result;
        float reach[MAX_K];
        uint8_t depth[MAX_K], order[MAX_K];
        float sibling_mass[MAX_K + 1] = {};
        for (int i = 0; i < count; ++i) {
            const auto [parent, p] = nodes[i];
            if (parent < -1 || parent >= i || !(p >= 0.0f && p <= 1.0f)) return result;
            depth[i] = parent < 0 ? 0 : depth[parent] + 1;
            reach[i] = tree_accept_calibrated && p > 0.0f
                ? std::clamp(p + tree_accept_bias[depth[i]], 0.0f, 1.0f) : p;
            sibling_mass[parent + 1] += reach[i];
        }
        for (int i = 0; i < count; ++i) {
            const int parent = nodes[i].parent;
            if (sibling_mass[parent + 1] > 1.0f) reach[i] /= sibling_mass[parent + 1];
            if (parent >= 0) reach[i] *= reach[parent];
            int pos = i;
            while (pos > 0 && reach[i] > reach[order[pos - 1]]) {
                order[pos] = order[pos - 1];
                --pos;
            }
            order[pos] = static_cast<uint8_t>(i);
        }
        const int cap = std::min(count, max_rows - 1);
        float sorted_reach[MAX_K] = {};
        for (int pos = 0; pos < cap; ++pos) {
            sorted_reach[pos] = reach[order[pos]];
        }
        const DynamicKResult dk = select_dynamic_k_from_survival(sorted_reach, cap, draft_ms);
        result.mask = 0;
        for (int pos = 0; pos < dk.k; ++pos) {
            result.mask |= uint8_t(1u << order[pos]);
        }
        result.verify_rows = dk.verify_rows;
        result.utility = dk.utility;
        return result;
    }

    // Maximises (1 + sum A_i) / (T_m1 + n*c) under the uniform row-cost
    // model. Descending A_i ranks parents ahead of children on exact ties.
    // At A_i < lambda*c, no later row can restore the ratio (Dinkelbach).
    TreePruneResult select_optimal_tree(const TreeNodeSpec* nodes, int count,
                                       int max_rows = MAX_K + 1) const noexcept {
        const float base_ms = (std::isfinite(t_m1_ms) && t_m1_ms > 0.05f) ? t_m1_ms : kWave63VerifyMs[0];
        TreePruneResult result{0, 1, 1.0f / base_ms};
        if (!nodes || count < 1 || count > MAX_K || max_rows <= 1) return result;
        float reach[MAX_K];
        uint8_t depth[MAX_K], order[MAX_K];
        float sibling_mass[MAX_K + 1] = {};
        for (int i = 0; i < count; ++i) {
            const auto [parent, p] = nodes[i];
            if (parent < -1 || parent >= i || !(p >= 0.0f && p <= 1.0f)) return result;
            depth[i] = parent < 0 ? 0 : depth[parent] + 1;
            reach[i] = tree_accept_calibrated && p > 0.0f
                ? std::clamp(p + tree_accept_bias[depth[i]], 0.0f, 1.0f) : p;
            sibling_mass[parent + 1] += reach[i];
        }
        for (int i = 0; i < count; ++i) {
            const int parent = nodes[i].parent;
            // Siblings are mutually exclusive. Preserve zero-probability edges.
            if (sibling_mass[parent + 1] > 1.0f) reach[i] /= sibling_mass[parent + 1];
            if (parent >= 0) reach[i] *= reach[parent];
            int pos = i;
            while (pos > 0 && reach[i] > reach[order[pos - 1]]) {
                order[pos] = order[pos - 1];
                --pos;
            }
            order[pos] = static_cast<uint8_t>(i);
        }
        float earned = 1.0f;
        float cost_ms = base_ms;
        for (int pos = 0, cap = std::min(count, max_rows - 1); pos < cap; ++pos) {
            const int i = order[pos];
            if (reach[i] * cost_ms < earned * tree_row_ms) break;
            earned += reach[i];
            cost_ms += tree_row_ms;
            result.mask |= uint8_t(1u << i);
            ++result.verify_rows;
        }
        result.utility = earned / cost_ms;
        return result;
    }

    // Verified rows must be prefix-closed. Feed acceptance only for edges
    // whose parent was reached and whose conditional outcome was observed.
    // Feed the measured end-to-end width cost, on the same basis as record_m1.
    bool update_tree_observation(const TreeNodeSpec* nodes, int count, uint8_t verified,
                                 uint8_t observed, uint8_t accepted, float width_ms) noexcept {
        if (count < 0 || count > MAX_K || (count > 0 && !nodes) ||
            verified >= (1u << count) || (observed & ~verified) || (accepted & ~observed)) return false;
        if (!(width_ms > (verified ? 0.05f : 0.1f) && width_ms < 500.0f)) return false;
        uint8_t depth[MAX_K];
        int accepted_children[MAX_K + 1] = {};
        for (int i = 0; i < count; ++i) {
            const auto [parent, p] = nodes[i];
            if (parent < -1 || parent >= i || !(p >= 0.0f && p <= 1.0f)) return false;
            depth[i] = parent < 0 ? 0 : depth[parent] + 1;
            const unsigned bit = 1u << i;
            if (parent >= 0 && (((verified & bit) && !(verified & (1u << parent))) ||
                                ((observed & bit) && !(accepted & (1u << parent))))) return false;
            if ((accepted & bit) && ++accepted_children[parent + 1] > 1) return false;
        }
        const float alpha = (surv_alpha > 0.0f && surv_alpha < 1.0f) ? surv_alpha : 0.08f;
        if (observed) tree_accept_calibrated = true;
        float residual_sum[MAX_K] = {};
        int observations[MAX_K] = {};
        for (int i = 0; i < count; ++i) {
            if (!(observed & (1u << i))) continue;
            const float residual = ((accepted & (1u << i)) ? 1.0f : 0.0f) - nodes[i].accept_probability;
            residual_sum[depth[i]] += residual;
            ++observations[depth[i]];
        }
        for (int d = 0; d < count; ++d) {
            if (observations[d] == 0) continue;
            auto& bias = tree_accept_bias[d];
            bias += alpha * (residual_sum[d] / float(observations[d]) - bias);
        }
        const int k = std::popcount(verified);
        if (k == 0) {
            record_m1(width_ms);
            return true;
        }
        auto& samples = tree_width_obs[k];
        const auto old_samples = samples;
        update_cost_ema(tree_width_ms[k], samples, tree_width_outlier_streak[k], width_ms);
        if (samples != old_samples) {
            // Use adjacent-width differences once measured. Until then use
            // the average extra cost relative to the mandatory row.
            const float a = (cost_alpha > 0.0f && cost_alpha < 1.0f) ? cost_alpha : 0.12f;
            float delta = (tree_width_ms[k] - t_m1_ms) / float(k);
            if (k > 1 && tree_width_obs[k - 1]) delta = tree_width_ms[k] - tree_width_ms[k - 1];
            else if (k < MAX_K && tree_width_obs[k + 1]) delta = tree_width_ms[k + 1] - tree_width_ms[k];
            if (delta > 0.05f && delta < 500.0f) tree_row_ms += a * (delta - tree_row_ms);
        }
        return true;
    }

    float verify_cost(int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        const float c = verify_cost_ms[k];
        return (std::isfinite(c) && c > 0.05f) ? c : default_verify_cost(k);
    }

    float draft_cost(DraftSource s, int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        if (s == DraftSource::None || k == 0 || is_free_source(s)) return 0.0f;
        const float d = sources[static_cast<int>(s)].draft_ms[k];
        return (std::isfinite(d) && d >= 0.0f) ? d : 0.0f;
    }

    // Survival probability shrunk toward the source prior.
    float eff_survival(DraftSource s, int j) const noexcept {
        const int si = static_cast<int>(s);
        if (si <= 0 || si >= NUM_SOURCES || j < 0 || j >= MAX_K) return MIN_SURV;
        const auto& st = sources[si];
        const float p0 = std::min(MAX_SURV, std::max(MIN_SURV, st.prior_surv[j]));
        const float em = std::isfinite(st.surv_ema[j])
            ? std::min(MAX_SURV, std::max(MIN_SURV, st.surv_ema[j]))
            : p0;
        const float n_eff = static_cast<float>(std::min<uint32_t>(st.obs_cnt[j], 64u));
        const float pn = (std::isfinite(st.prior_n) && st.prior_n >= 0.0f) ? st.prior_n : 2.0f;
        const float denom = pn + n_eff;
        const float v = (denom > 0.0f) ? ((pn * p0 + n_eff * em) / denom) : p0;
        return std::min(MAX_SURV, std::max(MIN_SURV, v));
    }

    float expected_tokens(DraftSource s, int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        float e = 1.0f;
        float prev = 1.0f;
        for (int j = 0; j < k; ++j) {
            const float sv = std::min(prev, eff_survival(s, j));
            prev = sv;
            e += sv;
        }
        return e;
    }

    float effective_draft_cost(DraftSource s, int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        if (!utility_v2_enabled || s != DraftSource::Mtp || k == 0) return draft_cost(s, k);
        const auto& st = sources[static_cast<int>(s)];
        if (st.draft_obs[k] > 0u) return draft_cost(s, k);
        for (int d = 1; d <= MAX_K; ++d) {
            for (int sign : {-1, 1}) {
                const int rk = k + sign * d;
                if (rk >= 1 && rk <= MAX_K && st.draft_obs[rk] > 0u) {
                    const float rdef = default_mtp_draft_cost(rk);
                    if (rdef > 0.05f && std::isfinite(st.draft_ms[rk]) && st.draft_ms[rk] > 0.0f) {
                        const float scale = std::clamp(st.draft_ms[rk] / rdef, 0.25f, 4.0f);
                        return std::max(0.0f, default_mtp_draft_cost(k) * scale);
                    }
                }
            }
        }
        return draft_cost(s, k);
    }

    float utility(DraftSource s, int k) const noexcept {
        if (s == DraftSource::None || k <= 0) return baseline_utility();
        k = std::min(k, MAX_K);
        const float d_ms = effective_draft_cost(s, k);
        const float v_ms = effective_verify_cost(k);
        if (s == DraftSource::Mtp) {
            // Exact attempt utility incorporating abstain rate (P2-5: expected draft cost uses D(1) on abstain):
            //   U = (p_abs * 1 + (1 - p_abs) * E_tok(k)) / (p_abs * D(1) + (1 - p_abs) * D(k) + p_abs * T_m1 + (1 - p_abs) * C_verify(k))
            const auto& st = sources[static_cast<int>(s)];
            const float p_abs = std::min(0.95f, std::max(0.0f, st.abstain_ema));
            const float t_m1 = effective_t_m1();
            const float d1 = effective_draft_cost(s, 1);
            const float e_draft = p_abs * d1 + (1.0f - p_abs) * d_ms;
            const float e_tok = p_abs * 1.0f + (1.0f - p_abs) * expected_tokens(s, k);
            const float e_cost = e_draft + p_abs * t_m1 + (1.0f - p_abs) * v_ms;
            if (!(std::isfinite(e_cost) && e_cost > 0.05f)) return 0.0f;
            return e_tok / e_cost;
        }
        const float cost = v_ms + d_ms;
        if (!(std::isfinite(cost) && cost > 0.05f)) return 0.0f;
        return expected_tokens(s, k) / cost;
    }

    // Best k in [0..max_k] for a single source (returns 0 if k=0 wins).
    int best_k_for_source(DraftSource s, int max_k, float* out_u = nullptr) const noexcept {
        const float u0 = baseline_utility();
        int best_k = 0;
        float best_u = u0;
        max_k = std::max(0, std::min(max_k, MAX_K));
        if (s != DraftSource::None) {
            for (int k = 1; k <= max_k; ++k) {
                const float u = utility(s, k);
                if (u > best_u + 1e-6f) {
                    best_u = u;
                    best_k = k;
                }
            }
        }
        if (out_u) *out_u = best_u;
        return best_k;
    }

    bool can_probe(float est_overhead_ms) const noexcept {
        if (probe_budget_frac <= 0.0f) return false;
        if (elapsed_decode_ms < min_elapsed_probe) return false;
        if (steps_since_probe < std::max(1, probe_cooldown)) return false;
        const float est = std::max(0.0f, est_overhead_ms);
        return (probe_spent_ms + est) <= (probe_budget_frac * elapsed_decode_ms);
    }

    // Select highest-utility (source, k) among `cands`, falling back to k=0
    // unless a losing source fits within the ~1% elapsed-time probe budget.
    Decision choose_best(const Candidate* cands, int n_cands, bool allow_probe = true) noexcept {
        ++total_decisions;
        ++steps_since_probe;
        ++steps_since_up_probe_;
        const float u0 = baseline_utility();
        Decision best{DraftSource::None, 0, u0, false};
        if (!cands || n_cands <= 0) return best;

        int mtp_max_k = 0;
        for (int i = 0; i < n_cands; ++i) {
            const DraftSource s = cands[i].source;
            const int mk = std::max(0, std::min(cands[i].max_k, MAX_K));
            if (s == DraftSource::None || mk == 0) continue;
            if (s == DraftSource::Mtp && mk > mtp_max_k) mtp_max_k = mk;
            float u = u0;
            const int bk = best_k_for_source(s, mk, &u);
            if (bk > 0 && u > best.utility + 1e-6f) {
                best = Decision{s, bk, u, false};
            }
        }
        if (best.k > 0) {
            // Wave-84 TB (NEFON_EVICT_UTILITY_V2=1): periodic low-overhead upward-K probe
            // so high-acceptance MTP runs can never lock onto a smaller K (e.g. M=2 trap).
            if (utility_v2_enabled && allow_probe && best.source == DraftSource::Mtp &&
                best.k < mtp_max_k &&
                steps_since_up_probe_ >= std::max(1, utility_v2_probe_interval) &&
                elapsed_decode_ms >= min_elapsed_probe &&
                probe_spent_ms <= probe_budget_frac * elapsed_decode_ms) {
                const float s_cur = eff_survival(DraftSource::Mtp, best.k - 1);
                const float s_prev = (best.k == 1)
                    ? 1.0f
                    : std::max(eff_survival(DraftSource::Mtp, best.k - 2), 1e-3f);
                const float p_cond = s_cur / s_prev;
                const bool high_acc =
                    (p_cond > utility_v2_high_acc_thresh) &&
                    (best.k == 1 ||
                     (eff_survival(DraftSource::Mtp, 0) > utility_v2_high_acc_thresh && s_cur >= 0.20f));
                if (high_acc) {
                    int probe_k = best.k + 1;
                    const int k2 = best.k + 2;
                    if (k2 <= mtp_max_k) {
                        const bool k2_dominates =
                            effective_verify_cost(k2) <= effective_verify_cost(probe_k) + 0.25f;
                        const bool prefer_k2 =
                            (best.k == 1 && verify_obs[k2] < 4u && k2_dominates) ||
                            (k2_dominates && verify_obs[probe_k] >= 4u) ||
                            ((up_probe_toggle_ & 1) != 0 && verify_obs[k2] < verify_obs[best.k]);
                        if (prefer_k2) probe_k = k2;
                    }
                    const bool stale_or_cold =
                        (verify_obs[probe_k] < 4u) ||
                        (verify_obs[best.k] >= verify_obs[probe_k] + 16u);
                    if (probe_k > best.k && probe_k <= mtp_max_k && stale_or_cold) {
                        ++up_probe_toggle_;
                        steps_since_up_probe_ = 0;
                        steps_since_probe = 0;
                        ++total_probes;
                        return Decision{DraftSource::Mtp, probe_k, utility(DraftSource::Mtp, probe_k), true};
                    }
                }
            }
            return best;
        }
        if (!allow_probe) return best;

        // No candidate beat k=0: pick the best-utility losing candidate if probe budget allows.
        DraftSource probe_s = DraftSource::None;
        float probe_u = -1.0f;
        float probe_oh = 0.0f;
        for (int i = 0; i < n_cands; ++i) {
            const DraftSource s = cands[i].source;
            const int mk = std::max(0, std::min(cands[i].max_k, MAX_K));
            if (s == DraftSource::None || mk == 0) continue;
            // Always probe with k=1 to minimize overhead.
            const float u = utility(s, 1);
            const float oh = std::max(0.5f, (verify_cost(1) + draft_cost(s, 1)) - t_m1_ms);
            if (u > probe_u) {
                probe_u = u;
                probe_s = s;
                probe_oh = oh;
            }
        }
        if (probe_s != DraftSource::None && can_probe(probe_oh)) {
            steps_since_probe = 0;
            ++total_probes;
            return Decision{probe_s, 1, probe_u, true};
        }
        return best;
    }

    // Marginal check: should we extend an already-drafted chain from `cur_k` to `cur_k + extra_k`
    // using a zero-draft-cost suffix tail?
    bool should_extend_hybrid(int cur_k, int extra_k) const noexcept {
        if (extra_k <= 0 || cur_k < 1 || cur_k >= MAX_K) return false;
        const int tot_k = std::min(cur_k + extra_k, MAX_K);
        const float base_cost = verify_cost(cur_k) + draft_cost(DraftSource::Mtp, cur_k);
        const float ext_cost = verify_cost(tot_k) + draft_cost(DraftSource::Mtp, cur_k);
        if (!(std::isfinite(ext_cost) && ext_cost > 0.05f && std::isfinite(base_cost) && base_cost > 0.05f)) {
            return false;
        }
        // P2-5: Compare base and extended utilities on the same non-abstain conditional basis.
        const float e_base = expected_tokens(DraftSource::Mtp, cur_k);
        float e_ext = e_base;
        float prev = eff_survival(DraftSource::Mtp, cur_k - 1);
        for (int j = cur_k; j < tot_k; ++j) {
            const float sv = std::min(prev, eff_survival(DraftSource::Hybrid, j));
            prev = sv;
            e_ext += sv;
        }
        return (e_ext / ext_cost) > ((e_base / base_cost) + 1e-6f);
    }

    static bool is_cost_outlier(float sample, float cur_est) noexcept {
        return (std::isfinite(cur_est) && cur_est > 0.05f && sample > 2.5f * cur_est);
    }

    bool is_verify_warm(int j) const noexcept {
        return (j == 0) ? (m1_obs > 0u) : (verify_obs[j] > 0u);
    }

    float nearest_warm_ref_ms_and_k(int k, int* out_ref_k) const noexcept {
        for (int d = 1; d <= MAX_K; ++d) {
            const int lo = k - d;
            if (lo >= 0 && is_verify_warm(lo)) {
                const float v = (lo == 0) ? t_m1_ms : verify_cost_ms[lo];
                if (std::isfinite(v) && v > 0.05f) {
                    if (out_ref_k) *out_ref_k = lo;
                    return v;
                }
            }
            const int hi = k + d;
            if (hi <= MAX_K && is_verify_warm(hi)) {
                const float v = verify_cost_ms[hi];
                if (std::isfinite(v) && v > 0.05f) {
                    if (out_ref_k) *out_ref_k = hi;
                    return v;
                }
            }
        }
        if (out_ref_k) *out_ref_k = -1;
        return 0.0f;
    }

    float nearest_warm_ref_ms(int k) const noexcept {
        return nearest_warm_ref_ms_and_k(k, nullptr);
    }

    bool should_skip_cold_capture(int k, float verify_ms) noexcept {
        if (k < 0 || k > MAX_K) return false;
        const uint32_t bit = 1u << static_cast<unsigned>(k);
        if ((cold_capture_seen_mask & bit) != 0u) return false;
        cold_capture_seen_mask |= bit;
        if (!capture_guard_enabled) return false;
        int ref_k = -1;
        const float ref_ms = nearest_warm_ref_ms_and_k(k, &ref_k);
        if (ref_ms > 0.05f) {
            float thresh = 1.6f * ref_ms;
            if (k >= 4 && ref_k >= 0) {
                const float shape = default_verify_cost(k) / default_verify_cost(ref_k);
                thresh = std::max(thresh, 1.25f * ref_ms * std::clamp(shape, 1.0f, 1.85f));
            }
            if (verify_ms > thresh) return true;
        } else if (std::isfinite(t_m1_ms) && t_m1_ms > 0.05f && t_m1_ms < 15.0f) {
            // Wave-84 TB: catch 15..25 ms cold graph captures (e.g. M=4 at 19.8 ms) even when k
            // is the very first width observed in a cold cost class (ref_ms == 0).
            const float cold_cap = (k >= 1)
                ? std::min(25.0f, 1.5f * default_verify_cost(k))
                : 25.0f;
            if (verify_ms > cold_cap) return true;
        }
        return false;
    }

    void update_cost_ema(float& est, uint32_t& obs, uint8_t& outlier_streak, float sample) const noexcept {
        if (!(std::isfinite(sample) && sample > 0.05f && sample < 500.0f)) return;
        // P2-4 + R2: Reject transient outlier spikes (e.g. one-time HIP graph capture),
        // but accept sustained regime shifts after 3 consecutive high samples.
        if (is_cost_outlier(sample, est)) {
            if (outlier_streak < 2) {
                ++outlier_streak;
                return;
            }
            outlier_streak = 0;
        } else {
            outlier_streak = 0;
        }
        const float a = (obs < 4) ? 0.25f : cost_alpha;
        est = (std::isfinite(est) && est > 0.05f) ? (a * sample + (1.0f - a) * est) : sample;
        ++obs;
    }

    void record_m1(float ms) noexcept {
        if (!(std::isfinite(ms) && ms > 0.1f && ms < 500.0f)) return;
        elapsed_decode_ms += ms;
        if (should_skip_cold_capture(0, ms)) return;
        update_cost_ema(t_m1_ms, m1_obs, m1_outlier_streak, ms);
        verify_cost_ms[0] = t_m1_ms;
    }


    // Wave-78 T2 (Neon #4 Bug E1): a sustained regime shift of the learned verify curve (e.g.
    // C_verify[3] 14 -> 53 ms after the 163,840-token hot-tier spill) must lift T_m1 with it.
    // Otherwise the k=0 floor (1 / T_m1) keeps a stale short-context T_m1 and falsely beats
    // u(Mtp, k), dropping a spilled long-context chat into the ~50 ms M=1 cliff (Bug V1) for
    // 20-30 rounds. Trigger only when C_verify[k] exceeds 1.5x the Wave-63 shape relative to
    // T_m1 (so a healthy, genuinely measured M=1 is never overridden); then T_m1 >= 0.85 *
    // C_verify[k] (post-spill M=1 is never > 15% cheaper than M = k + 1). Self-correcting: the
    // next real M=1 sample blends T_m1 back toward the measured value.
    static constexpr float M1_RESCALE_TRIGGER = 1.5f;
    static constexpr float M1_RESCALE_RATIO   = 0.85f;
    void rescale_m1_after_verify_shift(int k) noexcept {
        if (k < 1 || k > MAX_K) return;
        const float t = t_m1_ms;
        if (!(std::isfinite(t) && t > 0.05f)) return;
        const float v = verify_cost_ms[k];
        const float shape = default_verify_cost(k) / default_verify_cost(0);
        if (!(std::isfinite(v) && v > M1_RESCALE_TRIGGER * shape * t)) return;
        t_m1_ms = std::max(t, M1_RESCALE_RATIO * v);
        verify_cost_ms[0] = t_m1_ms;
    }
    void record_draft_only(DraftSource s, int drafted_k, float draft_ms, bool is_probe = false) noexcept {
        const int si = static_cast<int>(s);
        if (si <= 0 || si >= NUM_SOURCES) return;
        const int dk = std::max(0, std::min(drafted_k, MAX_K));
        auto& st = sources[si];
        if (std::isfinite(draft_ms) && draft_ms >= 0.0f && draft_ms < 500.0f) {
            elapsed_decode_ms += draft_ms;
            if (is_probe) probe_spent_ms += draft_ms;
            if (!is_free_source(s)) {
                const int ck = std::max(1, dk);
                update_cost_ema(st.draft_ms[ck], st.draft_obs[ck], st.draft_outlier_streak[ck], draft_ms);
            }
        }
        // Track abstain rate separately (exact mixture utility) instead of crushing surv_ema[0]
        // on a brief early streak of confidence-gate abstentions.
        if (dk == 0) {
            const float a = 0.08f;
            st.abstain_ema = std::min(0.95f, std::max(0.0f, a * 1.0f + (1.0f - a) * st.abstain_ema));
            ++st.abstain_obs;
            ++st.rounds;
        }
    }

    // Credit elapsed draft time when position 0 was trimmed by a phase barrier
    // ([/THINK], [EOS], [ARGS]) without inflating abstain_ema or charging probe spend.
    void record_barrier_draft_ms(float draft_ms) noexcept {
        if (std::isfinite(draft_ms) && draft_ms >= 0.0f && draft_ms < 500.0f) {
            elapsed_decode_ms += draft_ms;
        }
    }

    void record_outcome(
        DraftSource s,
        int drafted_k,
        int accepted_k,
        float draft_ms,
        float verify_ms,
        bool is_probe = false) noexcept
    {
        const int si = static_cast<int>(s);
        if (si <= 0 || si >= NUM_SOURCES) return;
        const int dk = std::max(0, std::min(drafted_k, MAX_K));
        const int ak = std::max(0, std::min(accepted_k, dk));
        auto& st = sources[si];

        const float base_alpha = (std::isfinite(surv_alpha) && surv_alpha > 0.0f && surv_alpha < 1.0f) ? surv_alpha : 0.08f;
        const bool probe_succeeded = (is_probe && dk >= 1 && ak >= dk);
        const float a_s = probe_succeeded ? std::max(0.30f, base_alpha) : base_alpha;
        for (int j = 0; j < dk; ++j) {
            const float obs = (j < ak) ? 1.0f : 0.0f;
            float next = a_s * obs + (1.0f - a_s) * st.surv_ema[j];
            if (!std::isfinite(next)) next = st.prior_surv[j];
            st.surv_ema[j] = std::min(MAX_SURV, std::max(MIN_SURV, next));
            ++st.obs_cnt[j];
        }
        if (is_free_source(s) && dk >= 1 && ak == dk) {
            // Opus #21: a fully accepted copy says nothing about the positions behind it.
            // Relax depressed tail entries so the planner does not stay pinned at K=3.
            float tail = st.surv_ema[dk - 1];
            for (int j = dk; j < MAX_K; ++j) {
                tail *= 0.97f;
                if (st.surv_ema[j] < tail) st.surv_ema[j] += a_s * (tail - st.surv_ema[j]);
                if (st.obs_cnt[j] < st.obs_cnt[dk - 1]) ++st.obs_cnt[j];
            }
        }
        if (probe_succeeded && s == DraftSource::Mtp) {
            // A k=1 probe only observes position 0, leaving tail surv_ema[1..] stuck at
            // depressed hard-phase values. Relax depressed tail entries toward a conservative
            // geometric continuation so recovery can reach amortizing widths (M=4 / k=3+)
            // instead of stalling at k=1 or collapsing back into k=0.
            float tail_ref = st.surv_ema[dk - 1];
            for (int j = dk; j < MAX_K; ++j) {
                tail_ref *= 0.85f;
                const float target = std::min(st.prior_surv[j], tail_ref);
                if (st.surv_ema[j] < target) {
                    const float next = 0.30f * target + 0.70f * st.surv_ema[j];
                    st.surv_ema[j] = std::min(MAX_SURV, std::max(MIN_SURV, next));
                }
            }
            // Permit a prompt confirmation probe on the next step if utility is still below u0.
            steps_since_probe = std::max(steps_since_probe, std::max(1, probe_cooldown) - 1);
        }
        if (dk >= 1 && s == DraftSource::Mtp) {
            const float a_abs = 0.08f;
            st.abstain_ema = std::min(0.95f, std::max(0.0f, (1.0f - a_abs) * st.abstain_ema));
            ++st.abstain_obs;
        }
        ++st.rounds;

        if (std::isfinite(draft_ms) && draft_ms >= 0.0f && draft_ms < 500.0f) {
            elapsed_decode_ms += draft_ms;
            if (!is_free_source(s) && dk >= 1) {
                if (utility_v2_enabled && s == DraftSource::Mtp && st.draft_obs[dk] == 0u &&
                    draft_ms > 0.05f && draft_ms <= 2.5f * default_mtp_draft_cost(dk)) {
                    st.draft_ms[dk] = draft_ms;
                    st.draft_obs[dk] = 1u;
                    st.draft_outlier_streak[dk] = 0;
                } else {
                    update_cost_ema(st.draft_ms[dk], st.draft_obs[dk], st.draft_outlier_streak[dk], draft_ms);
                }
            }
        }
        if (std::isfinite(verify_ms) && verify_ms > 0.1f && verify_ms < 500.0f && dk >= 1) {
            elapsed_decode_ms += verify_ms;
            if (!should_skip_cold_capture(dk, verify_ms)) {
                if (utility_v2_enabled && capture_guard_enabled && verify_obs[dk] == 0u) {
                    // Cold-capture guard already filtered spikes: anchor directly on first real sample.
                    verify_outlier_streak[dk] = 0;
                    verify_cost_ms[dk] = verify_ms;
                    verify_obs[dk] = 1u;
                } else if (utility_v2_enabled && is_probe && verify_ms < 0.75f * verify_cost_ms[dk]) {
                    // Upward probe proved this width is >25% faster than its stale/poisoned prior.
                    verify_outlier_streak[dk] = 0;
                    verify_cost_ms[dk] = 0.50f * verify_ms + 0.50f * verify_cost_ms[dk];
                    ++verify_obs[dk];
                } else {
                    update_cost_ema(verify_cost_ms[dk], verify_obs[dk], verify_outlier_streak[dk], verify_ms);
                }
                rescale_m1_after_verify_shift(dk);
            }
        }
        if (is_probe) {
            // P2-5: Credit emitted tokens (1 + accepted_k) at T_m1 so successful probes aren't charged as pure loss.
            const float total_round = (std::isfinite(draft_ms) ? draft_ms : 0.0f) +
                                      (std::isfinite(verify_ms) ? verify_ms : 0.0f);
            const float equiv_m1 = static_cast<float>(1 + ak) * t_m1_ms;
            const float extra = total_round - equiv_m1;
            if (extra > 0.0f) probe_spent_ms += extra;
        }
    }

    // Wave-96: Cost-coupled Bellman break-even survival gate for MTP spec_chain1 / spec_chain2.
    //   S_k* = clamp((C_verify[k+1] - C_verify[k]) / (C_verify[k] + T_draft), 0.015, 0.45)
    // Falls back fail-closed to legacy (spec_chain1, spec_chain2) when disabled or when the
    // active regime lacks sufficient observations.
    struct BellmanSpecChainThresholds {
        bool  active  = false;
        float chain1  = 0.35f;
        float chain2  = 0.45f;
        float s1_star = 0.35f;
        float s2_star = 0.45f;
    };

    static constexpr float kBellmanChainMin = 0.015f;
    static constexpr float kBellmanChainMax = 0.45f;

    static float quantize_bellman_threshold(float v, float step = 0.01f) noexcept {
        if (!std::isfinite(v)) return kBellmanChainMax;
        if (v <= kBellmanChainMin) return kBellmanChainMin;
        if (v >= kBellmanChainMax) return kBellmanChainMax;
        if (!(step > 0.0f)) return v;
        const float q = std::round(v / step) * step;
        return std::clamp(q, kBellmanChainMin, kBellmanChainMax);
    }

    BellmanSpecChainThresholds compute_bellman_spec_chain(
        bool enabled,
        float legacy_chain1,
        float legacy_chain2,
        uint32_t min_obs = 4u,
        float draft_ms_override = -1.0f) const noexcept
    {
        BellmanSpecChainThresholds out{};
        out.active = false;
        out.chain1 = legacy_chain1;
        out.chain2 = legacy_chain2;
        out.s1_star = legacy_chain1;
        out.s2_star = legacy_chain2;
        if (!enabled) return out;

        const bool have_m2 = (verify_obs[1] >= min_obs) && std::isfinite(verify_cost_ms[1]) && (verify_cost_ms[1] > 0.05f);
        const bool have_m3 = (verify_obs[2] >= min_obs) && std::isfinite(verify_cost_ms[2]) && (verify_cost_ms[2] > 0.05f);
        const bool have_m4 = (verify_obs[3] >= min_obs) && std::isfinite(verify_cost_ms[3]) && (verify_cost_ms[3] > 0.05f);
        if (!have_m2 || (!have_m3 && !have_m4)) {
            return out; // fail-closed: insufficient observations in active regime
        }

        const float c1 = verify_cost_ms[1];
        const float c2 = have_m3 ? verify_cost_ms[2] : (0.5f * (verify_cost_ms[1] + verify_cost_ms[3]));
        const float c3 = have_m4 ? verify_cost_ms[3] : (c2 + std::max(0.0f, c2 - c1));

        const auto& mtp_st = sources[static_cast<int>(DraftSource::Mtp)];
        auto resolve_t_draft = [&](int k) noexcept -> float {
            if (draft_ms_override >= 0.0f && std::isfinite(draft_ms_override)) {
                return draft_ms_override;
            }
            if (k >= 1 && k <= MAX_K && mtp_st.draft_obs[k] > 0u &&
                std::isfinite(mtp_st.draft_ms[k]) && mtp_st.draft_ms[k] >= 0.0f) {
                return mtp_st.draft_ms[k];
            }
            if (mtp_st.draft_obs[1] > 0u &&
                std::isfinite(mtp_st.draft_ms[1]) && mtp_st.draft_ms[1] >= 0.0f) {
                return mtp_st.draft_ms[1];
            }
            return default_mtp_draft_cost(std::clamp(k, 1, MAX_K));
        };

        const float td1 = resolve_t_draft(1);
        const float td2 = resolve_t_draft(2);
        const float den1 = c1 + td1;
        const float den2 = c2 + td2;
        if (!(std::isfinite(den1) && den1 > 1e-3f && std::isfinite(den2) && den2 > 1e-3f)) {
            return out;
        }
        const float s1 = std::clamp((c2 - c1) / den1, kBellmanChainMin, kBellmanChainMax);
        const float s2 = std::clamp((c3 - c2) / den2, kBellmanChainMin, kBellmanChainMax);
        out.active = true;
        out.s1_star = s1;
        out.s2_star = s2;
        out.chain1 = s1;
        out.chain2 = s2;
        return out;
    }

    // Wave-99 Patch 01: UAM-Tree x WSS-MoE Balanced M=6 Sibling Tree (`A3B2`) planner gate.
    // Compares M=4 linear chain utility vs A3B2 sibling tree utility using live learned
    // verify_cost_ms / effective_verify_cost and MTP continuation survival EMA.
    // Strictly opt-in (enabled == false -> immediate no-op returning recommend_a3b2 = false).
    struct UamTreeA3B2PlannerAdvice {
        bool  recommend_a3b2       = false;
        bool  wss_gate_hit         = false;
        bool  fork_gate_hit        = false;
        float expected_m4_tokens   = 1.0f;
        float expected_a3b2_tokens = 1.0f;
        float t_m4_ms              = 0.0f;
        float t_a3b2_ms            = 0.0f;
        float m4_utility           = 0.0f;
        float a3b2_utility         = 0.0f;
    };

    UamTreeA3B2PlannerAdvice evaluate_uam_tree_a3b2(
        bool enabled,
        bool wss_moe_active,
        float wss_moe_eps,
        float p_top1,
        float p_top2,
        float embed_cos = 0.0f,
        float b_cont_override = -1.0f) const noexcept
    {
        UamTreeA3B2PlannerAdvice adv{};
        if (!enabled) return adv;
        if (!std::isfinite(wss_moe_eps) || !std::isfinite(p_top1) || !std::isfinite(p_top2) ||
            !std::isfinite(embed_cos) || !std::isfinite(b_cont_override)) {
            return adv;
        }
        if (p_top1 <= 0.0f || p_top2 <= 0.0f || p_top2 > p_top1 + 1e-5f ||
            p_top1 + p_top2 > 1.0002f) {
            return adv;
        }
        adv.wss_gate_hit = wss_moe_active && (wss_moe_eps >= 0.25f) && (p_top2 >= 0.05f);
        adv.fork_gate_hit = (p_top1 >= 0.30f && p_top1 <= 0.72f && p_top2 >= 0.15f);
        if (!adv.wss_gate_hit && !adv.fork_gate_hit) return adv;

        const float a_cont = std::clamp(eff_survival(DraftSource::Mtp, 1), 0.10f, 0.95f);
        const float b_cont = (b_cont_override >= 0.0f)
            ? std::clamp(b_cont_override, 0.0f, 0.98f)
            : a_cont;

        const float e_m4 = 1.0f + p_top1 * (1.0f + a_cont + a_cont * a_cont);
        const float e_a3b2 = e_m4 + p_top2 * (1.0f + b_cont);

        const float c_m4 = effective_verify_cost(3);
        const float d_m4 = effective_draft_cost(DraftSource::Mtp, 3);
        const float t_m4 = c_m4 + d_m4;

        // Sibling overlap (-16% MoE union vs M=6 chain) + WSS-MoE singleton pruning (U ~ 31.2 < 33.5).
        const float cos_c = std::clamp(embed_cos, 0.0f, 1.0f);
        const float u_m4 = wss_moe_active && wss_moe_eps > 0.0f
            ? 33.5f * (1.0f - 0.20f * (std::clamp(wss_moe_eps, 0.0f, 0.35f) / 0.35f))
            : 33.5f;
        const float u_a3b2_raw = 39.0f - 4.0f * cos_c;
        const float u_a3b2 = wss_moe_active && wss_moe_eps > 0.0f
            ? u_a3b2_raw * (1.0f - 0.20f * (std::clamp(wss_moe_eps, 0.0f, 0.35f) / 0.35f))
            : u_a3b2_raw;
        const float delta_u = std::max(0.0f, u_a3b2 - u_m4);
        const float modeled_a3b2_verify = c_m4 + 0.28f + 0.062f * delta_u;
        const float c_a3b2 = (tree_width_obs[5] >= 4u && std::isfinite(tree_width_ms[5]) && tree_width_ms[5] > 0.05f)
            ? tree_width_ms[5]
            : modeled_a3b2_verify;
        const float t_a3b2 = c_a3b2 + d_m4;

        if (!(std::isfinite(t_m4) && t_m4 > 0.05f && std::isfinite(t_a3b2) && t_a3b2 > 0.05f)) {
            return adv;
        }
        adv.expected_m4_tokens = e_m4;
        adv.expected_a3b2_tokens = e_a3b2;
        adv.t_m4_ms = t_m4;
        adv.t_a3b2_ms = t_a3b2;
        adv.m4_utility = e_m4 / t_m4;
        adv.a3b2_utility = e_a3b2 / t_a3b2;
        adv.recommend_a3b2 = (adv.a3b2_utility > adv.m4_utility + 1e-6f);
        return adv;
    }
};

} // namespace hf
