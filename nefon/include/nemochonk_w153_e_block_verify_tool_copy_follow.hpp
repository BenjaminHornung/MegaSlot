#pragma once

// Wave-153-E: MegaSlot Adaptation of oMLX #7347
//   1. SunBlockVerifier (arXiv:2403.10444, exact TVD=0 Block Verification)
//      - Dense / sparse-support path and exact O(k) point-mass copy path (q = delta_{d_i}).
//   2. LazyToolTextNormalizer + LazyToolBlockScheduler + ToolTextSuffixIndex
//      - Zero-<regex> single-pass JSON string unescape & tool line-number prefix stripper.
//      - 8192-token block laziness (std::bitset<256> = 32 B) with bounded per-request budget.
//   3. MtpCopyFollowChainer (follow(), 0 B VRAM)
//      - Suffix-history backward matcher with ((16,10), (8,5), (4,3)) thresholds,
//        phase-barrier clamping, and optional RCU-trie fallback.
//   4. SchnellspurV2WideCopyController (B=1 Solo K = 15->31->63->127->255)
//      - Strict fail-closed eligibility gates for K > 64 (B=1, sampled, 32L GDP-H3 VRAM check,
//        no macro r=2, no grammar conflict, consecutive whole-accepts).
//      - Exact 5-state Rollback/Re-Prefill FSM + break-even speedup estimator.
//
// Pure ISO C++20 flat header. ZERO <regex>, ZERO __int128, ZERO CUDA/HIP headers.

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w153e {

// ============================================================================
// Internal deterministic PRNG helper (SplitMix64)
// ============================================================================

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double uniform01_splitmix64(uint64_t& state) noexcept {
    return static_cast<double>(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

inline bool parse_env_bool_default_false(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    return std::strcmp(raw, "1") == 0 ||
           std::strcmp(raw, "true") == 0 ||
           std::strcmp(raw, "TRUE") == 0 ||
           std::strcmp(raw, "on") == 0 ||
           std::strcmp(raw, "ON") == 0 ||
           std::strcmp(raw, "yes") == 0 ||
           std::strcmp(raw, "YES") == 0;
}

// ============================================================================
// Pillar 1: SunBlockVerifier (arXiv:2403.10444, exact TVD=0)
// ============================================================================

struct BlockVerifyResult {
    int kept = 0;                       // Accepted draft tokens in [0..effective_limit]
    int emitted_len = 1;                // kept + 1
    int effective_limit = 0;            // <= min(k, limit), tightened on q_at <= 0
    int32_t next_token = 0;             // Correction (kept < limit) or bonus (kept == limit)
    bool full_match = false;            // kept == k (original draft length)
    bool hit_limit = false;             // kept == effective_limit
    bool used_point_mass_fast = false;  // True if O(k) point-mass path executed
    bool guarded_q_zero = false;        // True if any slot had q_at <= 0 (fail-closed)
    bool fallback_target = false;       // True if residual mass was <= 0 and fell back to p[kept]
    double final_reach = 0.0;           // reach[effective_limit - 1] (or 1.0 if effective_limit == 0)
};

// Optional diagnostic trace per slot for unit tests / algebraic identity checks.
struct BlockVerifyTrace {
    std::vector<double> ratio;
    std::vector<double> walk;
    std::vector<double> cummax_pos;
    std::vector<double> reach;
    std::vector<double> before;
    std::vector<double> mass;
    std::vector<double> ends;
    std::vector<double> total;
    std::vector<uint8_t> stops;
};

namespace detail {

inline int sample_discrete(const double* weights, int vocab_size, double u) noexcept {
    if (!weights || vocab_size <= 0) return 0;
    double sum = 0.0;
    int last_pos = 0;
    for (int v = 0; v < vocab_size; ++v) {
        const double w = weights[v];
        if (w > 0.0 && std::isfinite(w)) {
            sum += w;
            last_pos = v;
        }
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return 0;
    const double target = std::clamp(u, 0.0, 1.0 - std::numeric_limits<double>::epsilon()) * sum;
    double acc = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
        const double w = weights[v];
        if (w > 0.0 && std::isfinite(w)) {
            acc += w;
            if (target < acc) return v;
        }
    }
    return last_pos;
}

inline int sample_discrete_excluding(
    const double* weights, int vocab_size, int excluded_id, double u) noexcept
{
    if (!weights || vocab_size <= 0) return 0;
    double sum = 0.0;
    int last_pos = -1;
    for (int v = 0; v < vocab_size; ++v) {
        if (v == excluded_id) continue;
        const double w = weights[v];
        if (w > 0.0 && std::isfinite(w)) {
            sum += w;
            last_pos = v;
        }
    }
    if (!(sum > 0.0) || !std::isfinite(sum) || last_pos < 0) {
        return sample_discrete(weights, vocab_size, u);
    }
    const double target = std::clamp(u, 0.0, 1.0 - std::numeric_limits<double>::epsilon()) * sum;
    double acc = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
        if (v == excluded_id) continue;
        const double w = weights[v];
        if (w > 0.0 && std::isfinite(w)) {
            acc += w;
            if (target < acc) return v;
        }
    }
    return last_pos;
}

}  // namespace detail

class SunBlockVerifier {
public:
    // Dense exact Sun et al. (2024) Block Verification (arXiv:2403.10444).
    //   p_rows : [(k + 1) * vocab_size] target probabilities (row i is p[i][0..vocab_size-1])
    //   q_rows : [k * vocab_size]       draft probabilities  (row i is q[i][0..vocab_size-1])
    //   draft  : [k]                    draft token ids in [0..vocab_size-1]
    //   k      : draft length (>= 0)
    //   limit  : max draft tokens allowed to accept (< 0 defaults to k, clamped to [0..k])
    //   u_stop : optional pre-drawn uniforms [k] in [0, 1); if null, drawn from rng_state
    //   u_corr : optional pre-drawn uniform in [0, 1) for correction/bonus sampling
    static BlockVerifyResult verify_block_dense(
        const double* p_rows,
        const double* q_rows,
        int vocab_size,
        const int32_t* draft,
        int k,
        uint64_t& rng_state,
        int limit = -1,
        const double* u_stop = nullptr,
        const double* u_corr = nullptr,
        BlockVerifyTrace* trace = nullptr)
    {
        BlockVerifyResult out{};
        if (k < 0) k = 0;
        if (vocab_size <= 0 || !p_rows) return out;
        int eff_limit = (limit < 0) ? k : std::clamp(limit, 0, k);
        if (eff_limit > 0 && (!q_rows || !draft)) {
            eff_limit = 0;
        }

        // Fail-closed guard: if any slot i < eff_limit has invalid draft id or q_i(d_i) <= 0,
        // tighten eff_limit to i so d_i can never be accepted and p_i is sampled verbatim (TVD=0).
        for (int i = 0; i < eff_limit; ++i) {
            const int32_t d = draft[i];
            if (d < 0 || d >= vocab_size) {
                eff_limit = i;
                out.guarded_q_zero = true;
                break;
            }
            const double q_at = q_rows[static_cast<size_t>(i) * static_cast<size_t>(vocab_size) +
                                       static_cast<size_t>(d)];
            if (!(q_at > 0.0) || !std::isfinite(q_at)) {
                eff_limit = i;
                out.guarded_q_zero = true;
                break;
            }
        }

        out.effective_limit = eff_limit;
        if (eff_limit == 0) {
            const double u = u_corr ? *u_corr : uniform01_splitmix64(rng_state);
            out.kept = 0;
            out.emitted_len = 1;
            out.next_token = static_cast<int32_t>(detail::sample_discrete(p_rows, vocab_size, u));
            out.full_match = (k == 0);
            out.hit_limit = true;
            out.final_reach = 1.0;
            return out;
        }

        std::vector<double> ratio(static_cast<size_t>(eff_limit), 0.0);
        std::vector<double> walk(static_cast<size_t>(eff_limit), 0.0);
        std::vector<double> cummax_pos(static_cast<size_t>(eff_limit), 0.0);
        std::vector<double> reach(static_cast<size_t>(eff_limit), 0.0);
        std::vector<double> before(static_cast<size_t>(eff_limit), 1.0);
        std::vector<double> mass(static_cast<size_t>(eff_limit), 0.0);
        std::vector<double> ends(static_cast<size_t>(eff_limit), 0.0);
        std::vector<double> total(static_cast<size_t>(eff_limit), 0.0);
        std::vector<uint8_t> stops(static_cast<size_t>(eff_limit), 0u);

        constexpr double kNegInf = -std::numeric_limits<double>::infinity();
        double cur_walk = 0.0;
        double cur_max = 0.0;
        bool walk_dead = false;

        for (int i = 0; i < eff_limit; ++i) {
            const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
            const int32_t d = draft[i];
            const double p_at = p_rows[row_off + static_cast<size_t>(d)];
            const double q_at = q_rows[row_off + static_cast<size_t>(d)];

            if (!(p_at > 0.0) || !std::isfinite(p_at)) {
                ratio[static_cast<size_t>(i)] = kNegInf;
                walk_dead = true;
            } else {
                const double r = std::log(p_at) - std::log(q_at);
                ratio[static_cast<size_t>(i)] = r;
                if (!walk_dead) {
                    cur_walk += r;
                    if (cur_walk > cur_max) cur_max = cur_walk;
                }
            }

            if (walk_dead) {
                walk[static_cast<size_t>(i)] = kNegInf;
                cummax_pos[static_cast<size_t>(i)] = cur_max;
                reach[static_cast<size_t>(i)] = 0.0;
            } else {
                walk[static_cast<size_t>(i)] = cur_walk;
                cummax_pos[static_cast<size_t>(i)] = cur_max;
                const double rv = std::exp(cur_walk - cur_max);
                reach[static_cast<size_t>(i)] = std::clamp(rv, 0.0, 1.0);
            }

            const double b_i = (i == 0) ? 1.0 : reach[static_cast<size_t>(i - 1)];
            before[static_cast<size_t>(i)] = b_i;

            double m_i = 0.0;
            const double* p_row = p_rows + row_off;
            const double* q_row = q_rows + row_off;
            for (int v = 0; v < vocab_size; ++v) {
                const double rv = b_i * p_row[v] - q_row[v];
                if (rv > 0.0) m_i += rv;
            }
            mass[static_cast<size_t>(i)] = m_i;
        }

        int kept = 0;
        for (int i = 0; i < eff_limit; ++i) {
            const size_t si = static_cast<size_t>(i);
            double e_i = 0.0;
            double t_i = 0.0;
            if (i < eff_limit - 1) {
                e_i = mass[si + 1u];
                t_i = mass[si + 1u] + (1.0 - reach[si]);
            } else {
                e_i = reach[si];
                t_i = 1.0;
            }
            ends[si] = e_i;
            total[si] = t_i;
            const double u = u_stop ? u_stop[i] : uniform01_splitmix64(rng_state);
            const bool stop = (t_i > 0.0) && (u * t_i < e_i);
            stops[si] = stop ? 1u : 0u;
            if (stop) kept = i + 1;
        }

        out.kept = kept;
        out.emitted_len = kept + 1;
        out.full_match = (kept == k);
        out.hit_limit = (kept == eff_limit);
        out.final_reach = reach[static_cast<size_t>(eff_limit - 1)];

        const double u_next = u_corr ? *u_corr : uniform01_splitmix64(rng_state);
        if (kept == eff_limit) {
            const double* p_bonus = p_rows + static_cast<size_t>(eff_limit) * static_cast<size_t>(vocab_size);
            out.next_token = static_cast<int32_t>(detail::sample_discrete(p_bonus, vocab_size, u_next));
        } else {
            const size_t row_off = static_cast<size_t>(kept) * static_cast<size_t>(vocab_size);
            const double* p_row = p_rows + row_off;
            const double* q_row = q_rows + row_off;
            const double b_k = before[static_cast<size_t>(kept)];
            const double m_k = mass[static_cast<size_t>(kept)];
            if (m_k > 0.0 && std::isfinite(m_k)) {
                double target = std::clamp(u_next, 0.0, 1.0 - std::numeric_limits<double>::epsilon()) * m_k;
                double acc = 0.0;
                int chosen = 0;
                int last_pos = 0;
                for (int v = 0; v < vocab_size; ++v) {
                    const double rv = b_k * p_row[v] - q_row[v];
                    if (rv > 0.0) {
                        last_pos = v;
                        acc += rv;
                        if (target < acc) {
                            chosen = v;
                            last_pos = -1;
                            break;
                        }
                    }
                }
                out.next_token = static_cast<int32_t>((last_pos >= 0) ? last_pos : chosen);
            } else {
                out.fallback_target = true;
                out.next_token = static_cast<int32_t>(detail::sample_discrete(p_row, vocab_size, u_next));
            }
        }

        if (trace) {
            trace->ratio = std::move(ratio);
            trace->walk = std::move(walk);
            trace->cummax_pos = std::move(cummax_pos);
            trace->reach = std::move(reach);
            trace->before = std::move(before);
            trace->mass = std::move(mass);
            trace->ends = std::move(ends);
            trace->total = std::move(total);
            trace->stops = std::move(stops);
        }
        return out;
    }

    // Ultra-fast O(k) exact point-mass path for deterministic copy/suffix/trie drafts
    // where q_i = delta_{d_i} (log q_i(d_i) = 0).
    // Exact algebraic identity:
    //   - ratio[i]  = log(p_at[i]) <= 0  =>  cummax_pos[i] == 0 identically.
    //   - reach[i]  = prod_{j<=i} p_at[j], before[i] = reach[i-1] (before[0] = 1).
    //   - mass[i]   = before[i] * (1.0 - p_at[i])   (0 vocab scan needed!).
    //   - residual[i][v] = before[i] * p[i][v] for v != d_i, 0 for v == d_i.
    // Caller supplies `sample_excl_cb(row_idx, excluded_draft_tok, u)` which samples
    // from p[row_idx] \ {d_{row_idx}} (when excluded_draft_tok >= 0) or from full p[row_idx]
    // (when excluded_draft_tok < 0).
    template <typename SampleCb>
    static BlockVerifyResult verify_block_point_mass(
        const double* p_at,
        const int32_t* draft,
        int k,
        uint64_t& rng_state,
        SampleCb&& sample_cb,
        int limit = -1,
        const double* u_stop = nullptr,
        const double* u_corr = nullptr,
        BlockVerifyTrace* trace = nullptr)
    {
        BlockVerifyResult out{};
        out.used_point_mass_fast = true;
        if (k < 0) k = 0;
        int eff_limit = (limit < 0) ? k : std::clamp(limit, 0, k);
        if (eff_limit > 0 && (!p_at || !draft)) eff_limit = 0;
        out.effective_limit = eff_limit;

        if (eff_limit == 0) {
            const double u = u_corr ? *u_corr : uniform01_splitmix64(rng_state);
            out.kept = 0;
            out.emitted_len = 1;
            out.next_token = static_cast<int32_t>(sample_cb(0, -1, u));
            out.full_match = (k == 0);
            out.hit_limit = true;
            out.final_reach = 1.0;
            return out;
        }

        if (trace) {
            trace->ratio.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->walk.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->cummax_pos.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->reach.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->before.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->mass.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->ends.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->total.assign(static_cast<size_t>(eff_limit), 0.0);
            trace->stops.assign(static_cast<size_t>(eff_limit), 0u);
        }

        // Stack-friendly small buffer for typical k <= 256, fallback heap otherwise.
        std::array<double, 256> reach_stk{};
        std::array<double, 256> mass_stk{};
        std::vector<double> reach_heap;
        std::vector<double> mass_heap;
        double* reach = reach_stk.data();
        double* mass = mass_stk.data();
        if (eff_limit > static_cast<int>(reach_stk.size())) {
            reach_heap.resize(static_cast<size_t>(eff_limit));
            mass_heap.resize(static_cast<size_t>(eff_limit));
            reach = reach_heap.data();
            mass = mass_heap.data();
        }

        constexpr double kNegInf = -std::numeric_limits<double>::infinity();
        double cur_walk = 0.0;
        bool walk_dead = false;
        for (int i = 0; i < eff_limit; ++i) {
            const double p_i = std::clamp(p_at[i], 0.0, 1.0);
            const double b_i = (i == 0) ? 1.0 : reach[i - 1];
            double r_i = 0.0;
            double log_p = kNegInf;
            if (!walk_dead && p_i > 0.0 && std::isfinite(p_i)) {
                log_p = std::log(p_i);
                cur_walk += log_p;
                r_i = std::clamp(std::exp(cur_walk), 0.0, 1.0);
            } else {
                walk_dead = true;
                if (p_i > 0.0 && std::isfinite(p_i)) log_p = std::log(p_i);
            }
            reach[i] = r_i;
            mass[i] = b_i * (1.0 - p_i);
            if (trace) {
                const size_t si = static_cast<size_t>(i);
                trace->ratio[si] = (p_i > 0.0 && std::isfinite(p_i)) ? log_p : kNegInf;
                trace->walk[si] = walk_dead ? kNegInf : cur_walk;
                trace->cummax_pos[si] = 0.0;
                trace->reach[si] = r_i;
                trace->before[si] = b_i;
                trace->mass[si] = mass[si];
            }
        }

        int kept = 0;
        for (int i = 0; i < eff_limit; ++i) {
            double e_i = 0.0;
            double t_i = 0.0;
            if (i < eff_limit - 1) {
                e_i = mass[i + 1];
                t_i = mass[i + 1] + (1.0 - reach[i]);
            } else {
                e_i = reach[i];
                t_i = 1.0;
            }
            const double u = u_stop ? u_stop[i] : uniform01_splitmix64(rng_state);
            const bool stop = (t_i > 0.0) && (u * t_i < e_i);
            if (stop) kept = i + 1;
            if (trace) {
                const size_t si = static_cast<size_t>(i);
                trace->ends[si] = e_i;
                trace->total[si] = t_i;
                trace->stops[si] = stop ? 1u : 0u;
            }
        }

        out.kept = kept;
        out.emitted_len = kept + 1;
        out.full_match = (kept == k);
        out.hit_limit = (kept == eff_limit);
        out.final_reach = reach[eff_limit - 1];

        const double u_next = u_corr ? *u_corr : uniform01_splitmix64(rng_state);
        if (kept == eff_limit) {
            out.next_token = static_cast<int32_t>(sample_cb(eff_limit, -1, u_next));
        } else if (mass[kept] > 0.0 && std::isfinite(mass[kept])) {
            out.next_token = static_cast<int32_t>(sample_cb(kept, draft[kept], u_next));
        } else {
            out.fallback_target = true;
            out.next_token = static_cast<int32_t>(sample_cb(kept, -1, u_next));
        }
        return out;
    }

    // Convenience overload for dense probability rows when q_i = delta_{d_i}.
    static BlockVerifyResult verify_block_point_mass_dense(
        const double* p_rows,
        int vocab_size,
        const int32_t* draft,
        int k,
        uint64_t& rng_state,
        int limit = -1,
        const double* u_stop = nullptr,
        const double* u_corr = nullptr,
        BlockVerifyTrace* trace = nullptr)
    {
        if (k < 0) k = 0;
        if (!p_rows || vocab_size <= 0) return BlockVerifyResult{};
        const int eff_limit = (limit < 0) ? k : std::clamp(limit, 0, k);
        std::vector<double> p_at(static_cast<size_t>(eff_limit), 0.0);
        for (int i = 0; i < eff_limit; ++i) {
            const int32_t d = (draft ? draft[i] : -1);
            if (d >= 0 && d < vocab_size) {
                p_at[static_cast<size_t>(i)] =
                    p_rows[static_cast<size_t>(i) * static_cast<size_t>(vocab_size) +
                           static_cast<size_t>(d)];
            }
        }
        return verify_block_point_mass(
            p_at.data(), draft, k, rng_state,
            [p_rows, vocab_size](int row_idx, int excl, double u) -> int32_t {
                const double* row = p_rows + static_cast<size_t>(row_idx) * static_cast<size_t>(vocab_size);
                if (excl >= 0) {
                    return static_cast<int32_t>(detail::sample_discrete_excluding(row, vocab_size, excl, u));
                }
                return static_cast<int32_t>(detail::sample_discrete(row, vocab_size, u));
            },
            limit, u_stop, u_corr, trace);
    }
};

// ============================================================================
// Pillar 2: LazyToolTextNormalizer + LazyToolBlockScheduler + ToolTextSuffixIndex
// ============================================================================

namespace detail {

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline void append_utf8_bmp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Single-pass JSON escape decoder. Preserves invalid/surrogate \uD800..\uDFFF verbatim.
// Returns true iff at least one escape was decoded.
inline bool unescape_json_pass(std::string_view in, std::string& out) {
    out.clear();
    out.reserve(in.size());
    bool changed = false;
    const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) {
        const char c = in[i];
        if (c == '\\' && i + 1u < n) {
            const char e = in[i + 1u];
            switch (e) {
                case '"':  out.push_back('"');  ++i; changed = true; continue;
                case '\\': out.push_back('\\'); ++i; changed = true; continue;
                case '/':  out.push_back('/');  ++i; changed = true; continue;
                case 'b':  out.push_back('\b'); ++i; changed = true; continue;
                case 'f':  out.push_back('\f'); ++i; changed = true; continue;
                case 'n':  out.push_back('\n'); ++i; changed = true; continue;
                case 'r':  out.push_back('\r'); ++i; changed = true; continue;
                case 't':  out.push_back('\t'); ++i; changed = true; continue;
                case 'u':
                    if (i + 5u < n) {
                        const int h0 = hex_nibble(in[i + 2u]);
                        const int h1 = hex_nibble(in[i + 3u]);
                        const int h2 = hex_nibble(in[i + 4u]);
                        const int h3 = hex_nibble(in[i + 5u]);
                        if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                            const uint32_t cp = (static_cast<uint32_t>(h0) << 12) |
                                                (static_cast<uint32_t>(h1) << 8) |
                                                (static_cast<uint32_t>(h2) << 4) |
                                                static_cast<uint32_t>(h3);
                            // Preserve UTF-16 surrogates verbatim (fail-closed, never emit WTF-8).
                            if (cp >= 0xD800u && cp <= 0xDFFFu) {
                                out.append(in.substr(i, 6u));
                            } else {
                                append_utf8_bmp(out, cp);
                                changed = true;
                            }
                            i += 5u;
                            continue;
                        }
                    }
                    break;
                default:
                    break;
            }
        }
        out.push_back(c);
    }
    return changed;
}

// Single-pass tool line-number prefix stripper matching:
//   ^\s*\d+(?:\t|\||:\s|\s\|\s)
// where \s is horizontal whitespace (' ' or '\t') for prefix alignment, and strictly
// leaves normal code numbers untouched.
inline bool strip_tool_line_numbers_pass(std::string_view in, std::string& out) {
    out.clear();
    out.reserve(in.size());
    bool changed = false;
    const size_t n = in.size();
    size_t i = 0;
    bool at_line_start = true;

    while (i < n) {
        if (at_line_start) {
            size_t j = i;
            while (j < n && (in[j] == ' ' || in[j] == '\t')) ++j;
            const size_t digit_start = j;
            while (j < n && in[j] >= '0' && in[j] <= '9') ++j;
            if (j > digit_start && j < n) {
                size_t skip_end = 0;
                if (in[j] == '\t' || in[j] == '|') {
                    skip_end = j + 1u;
                } else if (in[j] == ':' && j + 1u < n && in[j + 1u] == ' ') {
                    skip_end = j + 2u;
                } else if (in[j] == ' ' && j + 2u < n && in[j + 1u] == '|' && in[j + 2u] == ' ') {
                    skip_end = j + 3u;
                }
                if (skip_end > 0) {
                    i = skip_end;
                    at_line_start = false;
                    changed = true;
                    continue;
                }
            }
            // No tool line-number prefix: emit the scanned horizontal whitespace & digits.
            if (j > i) {
                out.append(in.substr(i, j - i));
                i = j;
                at_line_start = false;
                continue;
            }
        }
        const char c = in[i++];
        out.push_back(c);
        at_line_start = (c == '\n');
    }
    return changed;
}

}  // namespace detail

// Normalizes tool-call / file-read output by unescaping JSON string escapes and
// stripping tool line-number prefixes. Returns true iff `out != in`.
inline bool normalize_tool_text(std::string_view in, std::string& out) {
    if (in.empty()) {
        out.clear();
        return false;
    }
    if (in.find('\\') == std::string_view::npos) {
        const bool stripped = detail::strip_tool_line_numbers_pass(in, out);
        return stripped && (out != in);
    }
    std::string tmp;
    const bool unescaped = detail::unescape_json_pass(in, tmp);
    const std::string_view src = unescaped ? std::string_view(tmp) : in;
    const bool stripped = detail::strip_tool_line_numbers_pass(src, out);
    return (unescaped || stripped) && (out != in);
}

class LazyToolBlockScheduler {
public:
    static constexpr size_t kBlockTokens = 8192;
    static constexpr size_t kMaxBlocks = 256;            // 32 B bitset -> covers up to 2M tokens
    static constexpr size_t kDefaultMaxBlocksPerReq = 16;

    struct Stats {
        uint64_t blocks_attempted = 0;
        uint64_t blocks_skipped_cached = 0;
        uint64_t blocks_skipped_budget = 0;
        uint64_t blocks_changed = 0;
        uint64_t blocks_unchanged = 0;
        uint64_t tokens_published = 0;
    };

    explicit LazyToolBlockScheduler(size_t max_blocks_per_req = kDefaultMaxBlocksPerReq) noexcept
        : max_blocks_per_req_(std::clamp<size_t>(max_blocks_per_req, 1u, kMaxBlocks)) {}

    void reset() noexcept {
        normalized_blocks_.reset();
        blocks_processed_ = 0;
    }

    size_t max_blocks_per_req() const noexcept { return max_blocks_per_req_; }
    size_t blocks_processed() const noexcept { return blocks_processed_; }
    bool is_block_done(size_t block_idx) const noexcept {
        return block_idx < kMaxBlocks && normalized_blocks_.test(block_idx);
    }
    const Stats& stats() const noexcept { return stats_; }

    static size_t num_blocks_for_len(size_t token_count) noexcept {
        return (token_count + kBlockTokens - 1u) / kBlockTokens;
    }

    // Lazily decodes, normalizes, and publishes one 8192-token block into a suffix/RCU index.
    // Returns true iff the block text changed and normalized tokens were published.
    template <typename DecodeFn, typename EncodeFn, typename PublishFn>
    bool normalize_and_publish_block(
        int slot,
        const std::vector<int64_t>& raw_prompt_tokens,
        size_t block_idx,
        DecodeFn&& decode_fn,
        EncodeFn&& encode_fn,
        PublishFn&& publish_fn)
    {
        if (block_idx >= kMaxBlocks) return false;
        const size_t start = block_idx * kBlockTokens;
        if (start >= raw_prompt_tokens.size()) return false;
        if (normalized_blocks_.test(block_idx)) {
            ++stats_.blocks_skipped_cached;
            return false;
        }
        if (blocks_processed_ >= max_blocks_per_req_) {
            ++stats_.blocks_skipped_budget;
            return false;
        }

        normalized_blocks_.set(block_idx);
        ++blocks_processed_;
        ++stats_.blocks_attempted;

        const size_t end = std::min(raw_prompt_tokens.size(), start + kBlockTokens);
        std::string raw_text;
        raw_text.reserve((end - start) * 4u);
        for (size_t i = start; i < end; ++i) {
            raw_text.append(decode_fn(raw_prompt_tokens[i]));
        }

        std::string norm_text;
        if (!normalize_tool_text(raw_text, norm_text)) {
            ++stats_.blocks_unchanged;
            return false;
        }
        ++stats_.blocks_changed;

        std::vector<int64_t> norm_tokens = encode_fn(norm_text);
        if (norm_tokens.empty()) return false;
        publish_fn(slot, norm_tokens);
        stats_.tokens_published += static_cast<uint64_t>(norm_tokens.size());
        return true;
    }

private:
    std::bitset<kMaxBlocks> normalized_blocks_{};  // 32 bytes
    size_t blocks_processed_ = 0;
    size_t max_blocks_per_req_ = kDefaultMaxBlocksPerReq;
    Stats stats_{};
};

// Lightweight per-slot wrapper bundling lazy block scheduling with normalized token stats.
class ToolTextSuffixIndex {
public:
    explicit ToolTextSuffixIndex(size_t max_blocks_per_req = LazyToolBlockScheduler::kDefaultMaxBlocksPerReq) noexcept
        : scheduler_(max_blocks_per_req) {}

    void reset() noexcept { scheduler_.reset(); }
    LazyToolBlockScheduler& scheduler() noexcept { return scheduler_; }
    const LazyToolBlockScheduler& scheduler() const noexcept { return scheduler_; }

    // Normalizes up to `max_blocks_to_scan` tail-first blocks (most recent tool output first).
    template <typename DecodeFn, typename EncodeFn, typename PublishFn>
    size_t ingest_tail_blocks(
        int slot,
        const std::vector<int64_t>& raw_prompt_tokens,
        size_t max_blocks_to_scan,
        DecodeFn&& decode_fn,
        EncodeFn&& encode_fn,
        PublishFn&& publish_fn)
    {
        const size_t n_blocks = std::min(
            LazyToolBlockScheduler::num_blocks_for_len(raw_prompt_tokens.size()),
            LazyToolBlockScheduler::kMaxBlocks);
        if (n_blocks == 0 || max_blocks_to_scan == 0) return 0;
        size_t changed = 0;
        const size_t scan = std::min(n_blocks, max_blocks_to_scan);
        for (size_t k = 0; k < scan; ++k) {
            const size_t bidx = n_blocks - 1u - k;
            if (scheduler_.normalize_and_publish_block(
                    slot, raw_prompt_tokens, bidx, decode_fn, encode_fn, publish_fn)) {
                ++changed;
            }
        }
        return changed;
    }

private:
    LazyToolBlockScheduler scheduler_;
};

// ============================================================================
// Pillar 3: MtpCopyFollowChainer (follow(), 0 B VRAM)
// ============================================================================

class MtpCopyFollowChainer {
public:
    static constexpr size_t kMaxQueryContext = 64;
    static constexpr size_t kMaxBackwardWindow = 16384;
    static constexpr int kMinAnchorLen = 4;

    // Exact match-length -> max follow tokens thresholds: ((16, 10), (8, 5), (4, 3)).
    static constexpr int max_follow_for_anchor(int anchor_len) noexcept {
        if (anchor_len >= 16) return 10;
        if (anchor_len >= 8)  return 5;
        if (anchor_len >= 4)  return 3;
        return 0;
    }

    struct FollowResult {
        int total_k = 0;       // k0 + follow_k (always in [k0..k_max])
        int follow_k = 0;      // Tokens appended after mtp_drafts[0..k0-1]
        int anchor_len = 0;    // Longest matched suffix length in history
        bool used_rcu = false; // True if optional RCU fallback supplied follow tokens
    };

    // Extends `mtp_drafts[0..k0-1]` by searching `committed_tail + mtp_drafts` backward
    // inside `committed_tail` (clamped to remaining budget `rem = k_max - k0`), stopping
    // strictly before any EOS / stop / <think> / [/THINK] barrier token.
    // Preserves `mtp_drafts[0..k0-1]` verbatim in `out_ids[0..k0-1]`.
    template <typename IsBarrierFn>
    static FollowResult chain_follow(
        const int64_t* committed_tail,
        size_t tail_len,
        const int32_t* mtp_drafts,
        int k0,
        int k_max,
        IsBarrierFn&& is_barrier,
        int32_t* out_ids,
        const std::function<int(int32_t*, int, int)>& rcu_extend_fn = {}) noexcept
    {
        FollowResult res{};
        if (!out_ids || k_max <= 0) return res;
        const int base_k = std::clamp(k0, 0, k_max);
        for (int i = 0; i < base_k; ++i) {
            out_ids[i] = mtp_drafts ? mtp_drafts[i] : 0;
        }
        res.total_k = base_k;
        const int rem = k_max - base_k;
        if (rem <= 0) return res;

        // Build bounded stack query = tail suffix + mtp_drafts[0..base_k-1] (zero heap allocs).
        std::array<int64_t, kMaxQueryContext> query{};
        size_t q_len = 0;
        const size_t max_tail_q = (base_k < static_cast<int>(kMaxQueryContext))
            ? (kMaxQueryContext - static_cast<size_t>(base_k))
            : 0u;
        if (committed_tail && tail_len > 0 && max_tail_q > 0) {
            const size_t take = std::min(tail_len, max_tail_q);
            const size_t off = tail_len - take;
            for (size_t i = 0; i < take; ++i) query[q_len++] = committed_tail[off + i];
        }
        for (int i = 0; i < base_k && q_len < kMaxQueryContext; ++i) {
            query[q_len++] = static_cast<int64_t>(out_ids[i]);
        }

        int best_anchor = 0;
        size_t best_end_pos = 0;
        bool found = false;

        if (committed_tail && tail_len >= static_cast<size_t>(kMinAnchorLen) &&
            q_len >= static_cast<size_t>(kMinAnchorLen)) {
            // Match end position `p` must have at least 1 token after it (`p + 1 < tail_len`).
            // Also avoid trivial self-match when base_k == 0 (`p < tail_len - 1`).
            const size_t search_end = (base_k > 0) ? (tail_len - 1u) : (tail_len - 1u);
            const size_t search_start = (tail_len > kMaxBackwardWindow)
                ? (tail_len - kMaxBackwardWindow)
                : static_cast<size_t>(kMinAnchorLen - 1);
            const int64_t last_q = query[q_len - 1u];

            for (size_t p = search_end; p > 0; --p) {
                const size_t pos = p - 1u;
                if (pos < search_start) break;
                if (committed_tail[pos] != last_q) continue;

                const size_t max_m = std::min(q_len, pos + 1u);
                size_t m = 1;
                while (m < max_m &&
                       committed_tail[pos - m] == query[q_len - 1u - m]) {
                    ++m;
                }
                const int mi = static_cast<int>(m);
                if (mi >= kMinAnchorLen && mi > best_anchor) {
                    best_anchor = mi;
                    best_end_pos = pos;
                    found = true;
                    if (best_anchor >= 16) break;  // already at highest threshold tier
                }
            }
        }

        if (found) {
            const int cap_follow = std::min(rem, max_follow_for_anchor(best_anchor));
            int added = 0;
            size_t src = best_end_pos + 1u;
            while (added < cap_follow && src < tail_len) {
                const int64_t tok = committed_tail[src++];
                if (tok < 0 || tok > 0x7fffffff || is_barrier(tok)) break;
                out_ids[base_k + added] = static_cast<int32_t>(tok);
                ++added;
            }
            if (added > 0) {
                res.follow_k = added;
                res.total_k = base_k + added;
                res.anchor_len = best_anchor;
                return res;
            }
        }

        if (rcu_extend_fn) {
            const int rcu_cap = std::min(rem, max_follow_for_anchor(kMinAnchorLen));
            const int k1 = rcu_extend_fn(out_ids, base_k, base_k + rcu_cap);
            int added = 0;
            for (int i = base_k; i < std::min(k1, base_k + rcu_cap); ++i) {
                const int64_t tok = static_cast<int64_t>(out_ids[i]);
                if (tok < 0 || is_barrier(tok)) break;
                ++added;
            }
            if (added > 0) {
                res.follow_k = added;
                res.total_k = base_k + added;
                res.used_rcu = true;
            }
        }
        return res;
    }
};

// ============================================================================
// Pillar 4: SchnellspurV2WideCopyController (B=1 Solo K=15->31->63->127->255)
// ============================================================================

enum class WideCopyState : uint8_t {
    Idle = 0,
    SnapshotGdp = 1,
    PrefillVerify = 2,
    BlockVerify = 3,
    CommitOrRestoreReprefill = 4,
};

inline constexpr const char* wide_copy_state_name(WideCopyState s) noexcept {
    switch (s) {
        case WideCopyState::Idle:                      return "idle";
        case WideCopyState::SnapshotGdp:               return "snapshot_gdp";
        case WideCopyState::PrefillVerify:             return "prefill_verify";
        case WideCopyState::BlockVerify:               return "block_verify";
        case WideCopyState::CommitOrRestoreReprefill:  return "commit_or_restore_reprefill";
        default:                                       return "unknown";
    }
}

enum class WideCopyReject : uint8_t {
    None = 0,
    Disabled,
    NotSoloBatch,
    NotSampled,
    InsufficientVram,
    MacroLoopR2Active,
    GrammarConflict,
    MatchTooShort,
    InsufficientConsecAccepts,
    BelowBreakEven,
};

inline constexpr const char* wide_copy_reject_name(WideCopyReject r) noexcept {
    switch (r) {
        case WideCopyReject::None:                      return "none";
        case WideCopyReject::Disabled:                  return "disabled";
        case WideCopyReject::NotSoloBatch:              return "not_solo_batch";
        case WideCopyReject::NotSampled:                return "not_sampled";
        case WideCopyReject::InsufficientVram:          return "insufficient_vram";
        case WideCopyReject::MacroLoopR2Active:         return "macro_loop_r2_active";
        case WideCopyReject::GrammarConflict:           return "grammar_conflict";
        case WideCopyReject::MatchTooShort:             return "match_too_short";
        case WideCopyReject::InsufficientConsecAccepts: return "insufficient_consec_accepts";
        case WideCopyReject::BelowBreakEven:            return "below_break_even";
        default:                                        return "unknown";
    }
}

inline constexpr std::array<int, 5> kWideCopyLadder = {15, 31, 63, 127, 255};
inline constexpr int kWideCopyStandardMaxK = 63;
inline constexpr int kWideCopyMidK = 127;
inline constexpr int kWideCopyMaxK = 255;
inline constexpr int kWideCopyGdpLayers = 32;

struct WideCopyInput {
    int batch_size = 1;
    bool is_sampled = false;             // temp > 0 (Greedy stays bit-exact at K <= 64)
    int match_len = 0;
    int available_draft_len = 0;
    int headroom = 0;
    double free_vram_mib = 0.0;
    double required_gdp_snapshot_mib = 96.0;  // 32-layer GDP-H3 state snapshot footprint
    double safety_floor_mib = 256.0;
    bool no_macro_loop_r2 = true;
    bool no_grammar_conflict = true;
    double expected_token_survival = 0.96;    // q in [0, 1]
    double decode_step_ms = 2.9;
    double prefill_tok_s = 3200.0;
    double snapshot_ms = 0.8;
};

struct WideCopyDecision {
    bool allow_wide = false;             // true iff chosen_k > 64 (127 or 255)
    int chosen_k = 0;                    // One of {0, 15, 31, 63, 127, 255}
    double expected_accept = 0.0;
    double break_even_accept = 0.0;
    double expected_net_speedup = 1.0;
    double est_prefill_verify_ms = 0.0;
    WideCopyReject reject = WideCopyReject::None;
};

struct WideCopyOutcomeAction {
    bool full_match = false;
    bool needs_restore = false;
    bool needs_reprefill = false;
    int reprefill_tokens = 0;
    int new_ladder_cap = kWideCopyStandardMaxK;
};

class SchnellspurV2WideCopyController {
public:
    struct Stats {
        uint64_t evals = 0;
        uint64_t wide_127_selected = 0;
        uint64_t wide_255_selected = 0;
        uint64_t wide_rejected_batch = 0;
        uint64_t wide_rejected_greedy = 0;
        uint64_t wide_rejected_vram = 0;
        uint64_t wide_rejected_macro = 0;
        uint64_t wide_rejected_grammar = 0;
        uint64_t wide_rejected_breakeven = 0;
        uint64_t whole_accepts = 0;
        uint64_t early_miss_backoffs = 0;
        uint64_t restores = 0;
    };

    explicit SchnellspurV2WideCopyController(bool enabled = false) noexcept
        : enabled_(enabled) {}

    void set_enabled(bool on) noexcept { enabled_ = on; }
    bool enabled() const noexcept { return enabled_; }
    WideCopyState state() const noexcept { return state_; }
    int consecutive_whole_accepts() const noexcept { return consec_whole_accepts_; }
    int current_cap_k() const noexcept { return current_cap_k_; }
    const Stats& stats() const noexcept { return stats_; }

    void reset() noexcept {
        state_ = WideCopyState::Idle;
        consec_whole_accepts_ = 0;
        current_cap_k_ = kWideCopyLadder[0];
        last_selected_k_ = 0;
    }

    static double expected_accept_tokens(int draft_k, double q) noexcept {
        if (draft_k <= 0) return 0.0;
        const double qc = std::clamp(q, 0.0, 1.0);
        if (qc >= 1.0 - 1e-9) return static_cast<double>(draft_k);
        return qc * (1.0 - std::pow(qc, static_cast<double>(draft_k))) / (1.0 - qc);
    }

    static double compute_break_even_accept(
        int draft_k, double decode_step_ms, double prefill_tok_s, double snapshot_ms) noexcept
    {
        if (draft_k <= 0 || !(decode_step_ms > 0.0) || !(prefill_tok_s > 0.0)) {
            return std::numeric_limits<double>::infinity();
        }
        const double prefill_ms = 1000.0 * static_cast<double>(draft_k + 1) / prefill_tok_s;
        return (std::max(0.0, snapshot_ms) + prefill_ms) / decode_step_ms;
    }

    static double estimate_gdp32_snapshot_mib(size_t per_layer_state_bytes) noexcept {
        const double bytes = static_cast<double>(kWideCopyGdpLayers) *
                             static_cast<double>(per_layer_state_bytes);
        return bytes / (1024.0 * 1024.0);
    }

    WideCopyDecision evaluate(const WideCopyInput& in) noexcept {
        ++stats_.evals;
        WideCopyDecision d{};
        const int hard_cap = std::min(in.available_draft_len, in.headroom);

        // Always compute best standard K <= 63 fallback.
        int std_k = 0;
        for (int ck : kWideCopyLadder) {
            if (ck <= kWideCopyStandardMaxK && ck <= hard_cap) std_k = ck;
        }
        d.chosen_k = std_k;

        if (!enabled_) {
            d.reject = WideCopyReject::Disabled;
            return d;
        }
        if (in.batch_size != 1) {
            ++stats_.wide_rejected_batch;
            d.reject = WideCopyReject::NotSoloBatch;
            return d;
        }
        if (!in.is_sampled) {
            ++stats_.wide_rejected_greedy;
            d.reject = WideCopyReject::NotSampled;
            return d;
        }
        if (in.free_vram_mib < in.required_gdp_snapshot_mib + in.safety_floor_mib) {
            ++stats_.wide_rejected_vram;
            d.reject = WideCopyReject::InsufficientVram;
            return d;
        }
        if (!in.no_macro_loop_r2) {
            ++stats_.wide_rejected_macro;
            d.reject = WideCopyReject::MacroLoopR2Active;
            return d;
        }
        if (!in.no_grammar_conflict) {
            ++stats_.wide_rejected_grammar;
            d.reject = WideCopyReject::GrammarConflict;
            return d;
        }

        // Check eligibility for K=255 first, then K=127.
        int cand_wide = 0;
        if (hard_cap >= kWideCopyMaxK &&
            consec_whole_accepts_ >= 3 &&
            in.match_len >= 64) {
            cand_wide = kWideCopyMaxK;
        } else if (hard_cap >= kWideCopyMidK &&
                   consec_whole_accepts_ >= 2 &&
                   in.match_len >= 30) {
            cand_wide = kWideCopyMidK;
        } else {
            d.reject = (consec_whole_accepts_ < 2)
                ? WideCopyReject::InsufficientConsecAccepts
                : WideCopyReject::MatchTooShort;
            return d;
        }

        const double q = std::clamp(in.expected_token_survival, 0.0, 1.0);
        const double exp_acc = expected_accept_tokens(cand_wide, q);
        const double be = compute_break_even_accept(
            cand_wide, in.decode_step_ms, in.prefill_tok_s, in.snapshot_ms);
        const double prefill_ms = (in.prefill_tok_s > 0.0)
            ? (1000.0 * static_cast<double>(cand_wide + 1) / in.prefill_tok_s)
            : std::numeric_limits<double>::infinity();
        const double p_full = std::pow(q, static_cast<double>(cand_wide));
        const double p_miss = 1.0 - p_full;
        const double exp_reprefill_ms = (in.prefill_tok_s > 0.0)
            ? (p_miss * 1000.0 * (exp_acc + 1.0) / in.prefill_tok_s)
            : 0.0;
        const double total_wide_ms = std::max(0.0, in.snapshot_ms) + prefill_ms + exp_reprefill_ms;
        const double baseline_ms = (exp_acc + 1.0) * std::max(0.0, in.decode_step_ms);
        const double speedup = (total_wide_ms > 0.0) ? (baseline_ms / total_wide_ms) : 0.0;

        d.expected_accept = exp_acc;
        d.break_even_accept = be;
        d.expected_net_speedup = speedup;
        d.est_prefill_verify_ms = prefill_ms;

        if (!(speedup > 1.0) || exp_acc < be) {
            ++stats_.wide_rejected_breakeven;
            d.reject = WideCopyReject::BelowBreakEven;
            return d;
        }

        d.allow_wide = true;
        d.chosen_k = cand_wide;
        d.reject = WideCopyReject::None;
        current_cap_k_ = cand_wide;
        last_selected_k_ = cand_wide;
        if (cand_wide == kWideCopyMaxK) {
            ++stats_.wide_255_selected;
        } else {
            ++stats_.wide_127_selected;
        }
        return d;
    }

    // Explicit 5-state Rollback/Re-Prefill FSM transitions:
    //   Idle -> SnapshotGdp -> PrefillVerify -> BlockVerify -> CommitOrRestoreReprefill -> Idle
    bool begin_wide_burst(int draft_k) noexcept {
        if (state_ != WideCopyState::Idle || draft_k <= 0) return false;
        last_selected_k_ = draft_k;
        state_ = WideCopyState::SnapshotGdp;
        return true;
    }

    bool mark_snapshot_done() noexcept {
        if (state_ != WideCopyState::SnapshotGdp) return false;
        state_ = WideCopyState::PrefillVerify;
        return true;
    }

    bool mark_prefill_verify_done() noexcept {
        if (state_ != WideCopyState::PrefillVerify) return false;
        state_ = WideCopyState::BlockVerify;
        return true;
    }

    WideCopyOutcomeAction record_block_verify_outcome(int draft_k, int accepted_len) noexcept {
        WideCopyOutcomeAction act{};
        const int k = std::max(0, draft_k > 0 ? draft_k : last_selected_k_);
        const int a = std::clamp(accepted_len, 0, k);
        if (state_ == WideCopyState::BlockVerify) {
            state_ = WideCopyState::CommitOrRestoreReprefill;
        }

        if (a == k && k > 0) {
            ++stats_.whole_accepts;
            ++consec_whole_accepts_;
            // Step up the ladder: 15 -> 31 -> 63 -> 127 -> 255
            for (size_t i = 0; i + 1u < kWideCopyLadder.size(); ++i) {
                if (current_cap_k_ == kWideCopyLadder[i]) {
                    current_cap_k_ = kWideCopyLadder[i + 1u];
                    break;
                }
            }
            act.full_match = true;
            act.needs_restore = false;
            act.needs_reprefill = false;
            act.reprefill_tokens = 0;
        } else {
            // Single wide copy miss automatically backs off to K <= 63!
            consec_whole_accepts_ = 0;
            if (k > kWideCopyStandardMaxK || a * 2 < k) {
                ++stats_.early_miss_backoffs;
                current_cap_k_ = kWideCopyStandardMaxK;
            }
            ++stats_.restores;
            act.full_match = false;
            act.needs_restore = true;
            act.needs_reprefill = true;
            act.reprefill_tokens = a + 1;
        }
        act.new_ladder_cap = current_cap_k_;
        // Complete commit/restore transaction back to Idle.
        state_ = WideCopyState::Idle;
        last_selected_k_ = 0;
        return act;
    }

private:
    bool enabled_ = false;
    WideCopyState state_ = WideCopyState::Idle;
    int consec_whole_accepts_ = 0;
    int current_cap_k_ = kWideCopyLadder[0];
    int last_selected_k_ = 0;
    Stats stats_{};
};

// ============================================================================
// Process-wide lock-free telemetry snapshot (exported via /api/stats)
// ============================================================================

struct W153eTelemetry {
    std::atomic<uint64_t> block_verify_calls{0};
    std::atomic<uint64_t> block_verify_kept_tokens{0};
    std::atomic<uint64_t> block_verify_point_mass_calls{0};
    std::atomic<uint64_t> tool_text_blocks_scanned{0};
    std::atomic<uint64_t> tool_text_blocks_changed{0};
    std::atomic<uint64_t> tool_text_tokens_published{0};
    std::atomic<uint64_t> mtp_copy_follow_calls{0};
    std::atomic<uint64_t> mtp_copy_follow_tokens_added{0};
    std::atomic<uint64_t> mtp_copy_follow_rcu_used{0};
    std::atomic<uint64_t> wide_copy_256_selected{0};
    std::atomic<uint64_t> wide_copy_256_backoffs{0};
};

inline W153eTelemetry& telemetry() noexcept {
    static W153eTelemetry t{};
    return t;
}

}  // namespace w153e
}  // namespace nemochonk
}  // namespace hf
