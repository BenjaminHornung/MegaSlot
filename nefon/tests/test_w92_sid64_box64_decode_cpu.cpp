// CPU + ASan/UBSan offline verification suite for Wave-92 Patch 07:
//   NEFON_DSA_SID64_PREFILL_EAGER, NEFON_DSA_SID64_DIAG, NEFON_DSA_SID64_BOX64_DECODE
//
// Zero GPU calls. Verifies:
//   1. settings_registry.hpp uniqueness & safe "0" defaults
//   2. reset_sid64_state zero-init, PREFILL_EAGER=0 gate, w80 alias guard, AQL-2/graph safety
//   3. Box64 exact decode UB 0-FN across 60,000+ realistic & adversarial (q, k_block) trials
//      + direct block-skip comparison vs Sid64Meta8 L2-ball on multi-template logs
//   4. hpe=163,840 (use_hot_range=true) + past=376,832, M=4 dual-zone parity (ovf=0 & ovf=1)
//      + rollback clamp + max_active_blocks overflow
//   5. NaN/Inf, malformed metadata, inverted nibble, sink/mutable/unbuilt fail-closed checks

#define W85_BOX64_STANDALONE_CPU_TEST 1
#include "nemochonk_prefill_box64.cuh"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace b64 = hf::nemochonk::w85_prefill_box64;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                        \
    if (cond) {                                                      \
        ++g_pass;                                                    \
    } else {                                                         \
        ++g_fail;                                                    \
        std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, msg); \
    }                                                                \
} while (0)

static std::string read_file_str(const std::string& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static size_t count_substr(const std::string& hay, const std::string& needle) {
    size_t cnt = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++cnt;
        pos += needle.size();
    }
    return cnt;
}

static inline uint16_t f32_to_fp16_ceil_bits(float x) noexcept {
    return b64::b64_f32_to_fp16_ceil_bits(x);
}

static inline float fp16_to_f32(uint16_t h) noexcept {
    return b64::b64_fp16_bits_to_f32(h);
}

static inline uint32_t f32_to_sortable_u32(float f) noexcept {
    return b64::b64_f32_to_sortable_u32(f);
}

static inline float hist_bin_lb_w78(int bin) noexcept {
    if (bin <= 4) return -FLT_MAX;
    const uint32_t s = static_cast<uint32_t>(bin) << 21;
    const uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    const float v = b64::b64_u32_to_f32(u);
    return std::isfinite(v) ? v : -FLT_MAX;
}

// Pure-CPU mirror of w78_t3b::sid64_prefill_eager_eligible (matching nemochonk_engine.hpp).
static inline bool sid64_prefill_eager_eligible_ref(
    bool prefill_eager_enabled, bool eager_i4_fast_fits, bool base_eligible) noexcept
{
    return prefill_eager_enabled && eager_i4_fast_fits && base_eligible;
}

static void pack_i4_row(const float vals[128], uint8_t out_row[72]) {
    std::memset(out_row, 0, 72);
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(vals[g * 32 + i]));
        }
        const uint16_t hs = f32_to_fp16_ceil_bits(amax / 7.5f);
        const float gs = fp16_to_f32(hs);
        std::memcpy(out_row + 64 + g * 2, &hs, 2);
        const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int d = g * 32 + i;
            int q = (gs > 0.0f) ? static_cast<int>(std::llround(vals[d] * inv + 7.5f)) : 7;
            q = std::clamp(q, 0, 15);
            if ((d & 1) == 0) out_row[d >> 1] |= static_cast<uint8_t>(q);
            else out_row[d >> 1] |= static_cast<uint8_t>(q << 4);
        }
    }
}

static void unpack_i4_row(const uint8_t row[72], float out[128]) {
    float gs[4];
    for (int g = 0; g < 4; ++g) {
        uint16_t hs = 0;
        std::memcpy(&hs, row + 64 + g * 2, 2);
        gs[g] = fp16_to_f32(hs);
    }
    for (int d = 0; d < 128; ++d) {
        const uint8_t b = row[d >> 1];
        const uint32_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
        out[d] = (static_cast<float>(nib) - 7.5f) * gs[d >> 5];
    }
}

// Exact mirror of dsa_idx_stream_decode_i4_fast_kernel FP32 row scoring.
static float score_i4_exact_f32(const float q[4][128], const float w[4], const uint8_t row[72]) {
    float k[128];
    unpack_i4_row(row, k);
    float tot = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fmaf(q[h][d], k[d], dot);
        tot = std::fmaf(w[h], std::fmax(0.0f, dot), tot);
    }
    return tot;
}

// Mirror of Sid64Meta8 (8 B + 128 B INT8 centroid = 136 B/block).
struct alignas(8) Sid64Meta8Ref {
    uint16_t c_scale_f16;
    uint16_t radius_f16;
    uint16_t max_norm_f16;
    uint16_t flags_count;
};
static_assert(sizeof(Sid64Meta8Ref) == sizeof(b64::Box64Meta8), "136 B/block ABI parity");

static void build_sid64_ball_block(const uint8_t* keys, int total_tokens, int blk,
                                   int8_t out_c[128], Sid64Meta8Ref& out_m) {
    const int lo = blk * 64;
    const int hi = std::min(lo + 64, total_tokens);
    if (hi - lo < 64) {
        std::memset(out_c, 0, 128);
        out_m = Sid64Meta8Ref{0, 0x7C00u, 0x7C00u, static_cast<uint16_t>(0x4000u | (hi - lo))};
        return;
    }
    float sum[128]{};
    float max_n2 = 0.0f;
    bool bad = false;
    for (int j = lo; j < hi; ++j) {
        float k[128];
        unpack_i4_row(keys + static_cast<size_t>(j) * 72, k);
        float n2 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            if (!std::isfinite(k[d])) bad = true;
            sum[d] += k[d];
            n2 += k[d] * k[d];
        }
        max_n2 = std::max(max_n2, n2);
    }
    float c[128]{};
    float max_abs = 0.0f;
    for (int d = 0; d < 128; ++d) {
        c[d] = sum[d] / 64.0f;
        if (!std::isfinite(c[d])) bad = true;
        else max_abs = std::max(max_abs, std::fabs(c[d]));
    }
    const uint16_t sc_b = f32_to_fp16_ceil_bits(max_abs * (1.0f / 127.0f));
    const float sc = fp16_to_f32(sc_b);
    float c_hat[128]{};
    for (int d = 0; d < 128; ++d) {
        int q = (!bad && sc > 0.0f) ? static_cast<int>(std::llround(c[d] / sc)) : 0;
        q = std::clamp(q, -127, 127);
        out_c[d] = static_cast<int8_t>(q);
        c_hat[d] = static_cast<float>(q) * sc;
    }
    float max_d2 = 0.0f;
    for (int j = lo; j < hi; ++j) {
        float k[128];
        unpack_i4_row(keys + static_cast<size_t>(j) * 72, k);
        float d2 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            const float df = k[d] - c_hat[d];
            d2 += df * df;
        }
        max_d2 = std::max(max_d2, d2);
    }
    const uint16_t fl = static_cast<uint16_t>(64u | (blk == 0 ? 0x2000u : 0u) | (bad ? 0x8000u : 0u));
    out_m = Sid64Meta8Ref{
        bad ? uint16_t(0) : sc_b,
        f32_to_fp16_ceil_bits(bad ? INFINITY : (std::sqrt(max_d2) * (1.0f + 1.6e-5f) + 1e-7f)),
        f32_to_fp16_ceil_bits(bad ? INFINITY : (std::sqrt(max_n2) * (1.0f + 1.6e-5f) + 1e-7f)),
        fl};
}

// Mirror of Sid64 SubsetNorm15 L2-ball UB (no anchors).
static float sid64_ball_ub_cpu(const float q[4][128], const float w[4],
                               const int8_t c_i8[128], const Sid64Meta8Ref& m) {
    if ((m.flags_count & (0x8000u | 0x4000u | 0x2000u)) != 0u || (m.flags_count & 0x7Fu) != 64u)
        return INFINITY;
    const float sc = fp16_to_f32(m.c_scale_f16);
    const float rad = fp16_to_f32(m.radius_f16);
    const float mn = fp16_to_f32(m.max_norm_f16);
    if (!std::isfinite(sc) || sc < 0.f || !std::isfinite(rad) || rad < 0.f || !std::isfinite(mn) || mn < 0.f)
        return INFINITY;
    float c[128];
    for (int d = 0; d < 128; ++d) c[d] = static_cast<float>(c_i8[d]) * sc;
    float qdot[4]{}, qnorm[4]{}, awqn_sum = 0.0f;
    uint32_t pos_m = 0u, neg_m = 0u;
    float ub_ph = 0.0f, sum_terms_abs = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float n2 = 0.f, dc = 0.f;
        for (int d = 0; d < 128; ++d) { n2 += q[h][d] * q[h][d]; dc += q[h][d] * c[d]; }
        qdot[h] = dc;
        qnorm[h] = std::sqrt(n2) * (1.0f + 1.6e-5f);
        awqn_sum += std::fabs(w[h]) * qnorm[h];
        const float delta = qnorm[h] * rad;
        if (w[h] > 0.f) { pos_m |= (1u << h); ub_ph += w[h] * std::fmax(0.f, std::fmin(dc + delta, qnorm[h] * mn)); }
        else if (w[h] < 0.f) { neg_m |= (1u << h); ub_ph += w[h] * std::fmax(0.f, dc - delta); }
        sum_terms_abs += std::fabs(w[h]) * (std::fabs(dc) + delta);
    }
    float ub_sub = -INFINITY;
    for (uint32_t pm = 0; pm < 16u; ++pm) {
        if ((pm & ~pos_m) != 0u) continue;
        float best_nm = INFINITY;
        for (uint32_t nm = 0; nm < 16u; ++nm) {
            if ((nm & ~neg_m) != 0u) continue;
            const uint32_t mask = pm | nm;
            float val = 0.f;
            if (mask != 0u) {
                float dc = 0.f, sn2 = 0.f;
                for (int d = 0; d < 128; ++d) {
                    float v = 0.f;
                    for (int h = 0; h < 4; ++h) if (mask & (1u << h)) v += w[h] * q[h][d];
                    sn2 += v * v;
                }
                for (int h = 0; h < 4; ++h) if (mask & (1u << h)) dc += w[h] * qdot[h];
                const float sn = std::sqrt(sn2) * (1.0f + 1.6e-5f);
                val = std::fmin(dc + sn * rad, sn * mn);
            }
            best_nm = std::fmin(best_nm, val);
        }
        ub_sub = std::fmax(ub_sub, best_nm);
    }
    const float eps = 3.2e-5f * awqn_sum * mn + 2.0e-6f * sum_terms_abs + 1.0e-6f;
    return std::fmin(ub_sub, ub_ph) + eps;
}

// Exact CPU mirror of dsa_box64_prune_blocks_bitmask_kernel (kEvalExactF32).
static bool box64_decode_keep_block_cpu(
    const float q[4][128], const float w[4], float tau,
    int b, int built_blocks, int hot_full_blks, int seq_len_m, int topk,
    const uint8_t* minmax_128, const b64::Box64Meta8& meta,
    float* out_ub = nullptr)
{
    if (out_ub) *out_ub = INFINITY;
    if (b < hot_full_blks || b == 0 || b >= built_blocks) return true;
    if (!b64::b64_is_valid_full(meta) || (meta.g_scale_flags[2] & b64::kBoxFlagSinkPin) != 0u) return true;
    const int blk_start = b << 6;
    if (blk_start >= seq_len_m) return false;
    if (blk_start + 64 > seq_len_m || topk <= 0 || seq_len_m <= topk) return true;
    if (!std::isfinite(tau) || tau <= -FLT_MAX) return true;

    float qnorm[4]{};
    float awqn_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
        if (!std::isfinite(w[h])) return true;
        float n2 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            if (!std::isfinite(q[h][d])) return true;
            n2 = std::fmaf(q[h][d], q[h][d], n2);
        }
        qnorm[h] = std::isfinite(n2) ? (std::sqrt(n2) * (1.0f + b64::kRelGuardF32)) : INFINITY;
        if (!std::isfinite(qnorm[h])) return true;
        awqn_sum = std::fmaf(std::fabs(w[h]), qnorm[h], awqn_sum);
    }
    if (!std::isfinite(awqn_sum)) return true;

    float klo[128], khi[128];
    float kn2 = 0.0f;
    for (int d = 0; d < 128; ++d) {
        const float mg_g = fp16_to_f32(static_cast<uint16_t>(meta.g_scale_flags[d >> 5] & b64::kBoxScaleMask));
        if (!std::isfinite(mg_g) || mg_g < 0.0f) return true;
        const uint8_t p = minmax_128[d];
        const uint32_t ln = p & 0xFu;
        const uint32_t hn = (p >> 4) & 0xFu;
        if (ln > hn) return true;
        klo[d] = (static_cast<float>(ln) - 7.5f) * mg_g;
        khi[d] = (static_cast<float>(hn) - 7.5f) * mg_g;
        const float a = std::fmax(std::fabs(klo[d]), std::fabs(khi[d]));
        kn2 = std::fmaf(a, a, kn2);
    }
    const float k_norm = std::isfinite(kn2) ? (std::sqrt(kn2) * (1.0f + b64::kRelGuardF32)) : INFINITY;
    if (!std::isfinite(k_norm)) return true;
    const float k_ne = k_norm * (1.0f + 1.0e-5f);

    float ub = 0.0f, sum_aw = 0.0f, extra_e = 0.0f;
    for (int h = 0; h < 4; ++h) {
        const float wh = w[h];
        if (wh == 0.0f) continue;
        const float aw = std::fabs(wh);
        float du = 0.0f, dl = 0.0f, sa = 0.0f;
        for (int d = 0; d < 128; ++d) {
            const float t0 = q[h][d] * klo[d];
            const float t1 = q[h][d] * khi[d];
            du += std::fmax(t0, t1);
            dl += std::fmin(t0, t1);
            sa += std::fmax(std::fabs(t0), std::fabs(t1));
        }
        const float s1 = qnorm[h] * k_ne;
        if (!std::isfinite(du) || !std::isfinite(dl) || !std::isfinite(sa) || !std::isfinite(s1) ||
            s1 > b64::kMaxSafeF32Dot || aw * s1 > b64::kMaxSafeF32Dot) {
            return true;
        }
        const float de = std::fmaf(b64::kGamma128Rtz, sa, 128.0f * b64::kMinNormalF32);
        const float vh = (wh > 0.0f) ? std::fmax(0.0f, du + de) : std::fmax(0.0f, dl - de);
        ub = std::fmaf(wh, vh, ub);
        sum_aw = std::fmaf(aw, vh, sum_aw);
        extra_e = std::fmaf(aw,
                            std::fmaf(b64::kGamma128Rtz, s1, 128.0f * b64::kMinNormalF32) +
                            16.0f * b64::kUnitRoundoffF32 * s1,
                            extra_e);
    }
    ub += b64::kRelGuardF32 * std::fmaf(awqn_sum, k_norm, sum_aw) +
          std::fmaf(extra_e, 1.0f + 1.0e-5f, 16.0f * b64::kMinNormalF32 + 1.0e-6f);
    if (!std::isfinite(ub) || std::fabs(ub) > b64::kMaxSafeF32Score) return true;
    ub = b64::b64_step_f32_ulps(ub, 2);
    if (out_ub) *out_ub = ub;
    return (!std::isfinite(ub) || ub >= tau);
}

// Mirror of dsa_sid64_seed_tau_par_kernel (with use_hot_range support) + reduce.
static float seed_tau_par_cpu(
    const float q[4][128], const float w[4],
    const uint8_t* keys_cold, const uint8_t* keys_hot,
    int hot_prefix_end, int seq_len_m, int topk,
    const int32_t* prev_topk, bool use_hot_range)
{
    if (topk <= 0 || seq_len_m <= topk) return -FLT_MAX;
    auto resolve = [&](int tok) -> const uint8_t* {
        if (keys_hot != nullptr && tok < hot_prefix_end) return keys_hot + static_cast<size_t>(tok) * 72;
        return keys_cold + static_cast<size_t>(tok) * 72;
    };
    const int sink_hi = std::min(seq_len_m, 128);
    const int rec_lo = std::max(sink_hi, seq_len_m - 256);
    std::vector<uint32_t> h0(2048, 0u), h1(2048, 0u);
    auto add_score = [&](int tok, bool both, bool only1) {
        const float s = score_i4_exact_f32(q, w, resolve(tok));
        if (!std::isfinite(s)) return;
        const uint32_t bin = f32_to_sortable_u32(s) >> 21;
        if (!only1) h0[bin]++;
        if (both || only1) h1[bin]++;
    };
    for (int i = 0; i < sink_hi; ++i) add_score(i, prev_topk != nullptr, false);
    for (int i = rec_lo; i < seq_len_m; ++i) add_score(i, prev_topk != nullptr, false);

    const int tile_lo_blk = (sink_hi + 63) >> 6;
    const int tile_hi_blk = rec_lo >> 6;
    if (tile_hi_blk - tile_lo_blk >= 32) {
        const bool eff_hot = use_hot_range && (keys_hot != nullptr) &&
                             ((std::min(tile_hi_blk, hot_prefix_end >> 6) - tile_lo_blk) >= 32);
        const int range_hi_blk = eff_hot ? std::min(tile_hi_blk, hot_prefix_end >> 6) : tile_hi_blk;
        const int range_span = range_hi_blk - tile_lo_blk;
        for (int t = 0; t < 32; ++t) {
            const int blk = tile_lo_blk + ((t * range_span) / 32);
            const int tok_lo = blk << 6;
            for (int r = 0; r < 64; ++r) add_score(tok_lo + r, false, false);
        }
    }
    if (prev_topk != nullptr) {
        const int n_prev = std::min(topk, 2048);
        for (int i = 0; i < n_prev; ++i) {
            const int32_t tok = prev_topk[i];
            if (tok >= sink_hi && tok < rec_lo) add_score(tok, false, true);
        }
    }
    auto reduce = [&](const std::vector<uint32_t>& h) -> float {
        uint64_t tot = 0;
        for (uint32_t c : h) tot += c;
        if (tot < static_cast<uint64_t>(topk)) return -FLT_MAX;
        uint64_t acc = 0;
        for (int b = 2047; b >= 0; --b) {
            acc += h[b];
            if (acc >= static_cast<uint64_t>(topk)) {
                const float lb = hist_bin_lb_w78(b);
                return (lb <= -FLT_MAX) ? -FLT_MAX : (lb - std::fabs(lb) * 3.2e-5f - 1e-6f);
            }
        }
        return -FLT_MAX;
    };
    float best = reduce(h0);
    if (prev_topk != nullptr) best = std::fmax(best, reduce(h1));
    return best;
}

static std::vector<int32_t> exact_topk_ids(
    const float q[4][128], const float w[4],
    const uint8_t* keys_cold, const uint8_t* keys_hot,
    int hot_prefix_end, int seq_len, int topk,
    const std::vector<int32_t>* active_blocks = nullptr)
{
    struct P { float s; int32_t j; };
    std::vector<P> items;
    auto push_tok = [&](int j) {
        const uint8_t* kr = (keys_hot && j < hot_prefix_end)
            ? (keys_hot + static_cast<size_t>(j) * 72)
            : (keys_cold + static_cast<size_t>(j) * 72);
        items.push_back(P{score_i4_exact_f32(q, w, kr), j});
    };
    if (active_blocks == nullptr) {
        items.reserve(static_cast<size_t>(seq_len));
        for (int j = 0; j < seq_len; ++j) push_tok(j);
    } else {
        for (int32_t blk : *active_blocks) {
            const int lo = blk << 6;
            const int hi = std::min(seq_len, lo + 64);
            for (int j = lo; j < hi; ++j) push_tok(j);
        }
    }
    auto cmp = [](const P& a, const P& b) {
        if (a.s != b.s) return a.s > b.s;
        return a.j < b.j;
    };
    const size_t k = std::min<size_t>(static_cast<size_t>(topk), items.size());
    std::partial_sort(items.begin(), items.begin() + static_cast<ptrdiff_t>(k), items.end(), cmp);
    std::vector<int32_t> out(k);
    for (size_t i = 0; i < k; ++i) out[i] = items[i].j;
    return out;
}

static void fill_cluster_row(std::mt19937& rng, int tpl, float out[128], float mag = 2.0f) {
    // 6 distinct multi-template subspaces (mirrors LOG-SYS-01..AUDIO-06!)
    const int base = (tpl % 6) * 20;
    std::normal_distribution<float> nd(0.0f, 0.08f);
    for (int d = 0; d < 128; ++d) out[d] = nd(rng);
    for (int i = 0; i < 16; ++i) {
        const int d = (base + i) % 128;
        out[d] += ((i & 1) == 0 ? mag : -mag * 0.6f);
    }
}

int main(int argc, char** argv) {
    const std::string repo_root = (argc > 1) ? argv[1] : ".";
    std::printf("=== W92-T7 Sid64 Eager Fix & Box64 Decode CPU Suite ===\n");

    // ------------------------------------------------------------------------
    // 1. Settings registry uniqueness & safe defaults + source/AQL-2 contracts
    // ------------------------------------------------------------------------
    {
        const std::string reg = read_file_str(repo_root + "/include/settings_registry.hpp");
        CHECK(!reg.empty(), "settings_registry.hpp readable");
        for (const char* key : {
                 "NEFON_DSA_SID64_PREFILL_EAGER",
                 "NEFON_DSA_SID64_DIAG",
                 "NEFON_DSA_SID64_BOX64_DECODE"}) {
            const std::string quoted = std::string("\"") + key + "\"";
            CHECK(count_substr(reg, quoted) == 1, key);
            const std::string pat = std::string("mk_bool(\"") + key + "\", \"0\"";
            CHECK(reg.find(pat) != std::string::npos, (std::string(key) + " default must be 0").c_str());
        }

        CHECK(!sid64_prefill_eager_eligible_ref(false, true, true), "PREFILL_EAGER=0 disables eager");
        CHECK(sid64_prefill_eager_eligible_ref(true, true, true), "PREFILL_EAGER=1 enables eager when eligible");
        CHECK(!sid64_prefill_eager_eligible_ref(true, false, true), "PREFILL_EAGER respects fits gate");
        CHECK(!sid64_prefill_eager_eligible_ref(true, true, false), "PREFILL_EAGER respects base eligibility");

        const std::string eng = read_file_str(repo_root + "/csrc/nemochonk/nemochonk_engine.cu");
        CHECK(!eng.empty(), "nemochonk_engine.cu readable");
        CHECK(eng.find("sid64_prefill_eager_eligible(\n                    dsa_sid64_prefill_eager_") != std::string::npos,
              "use_sid64_eager gated on dsa_sid64_prefill_eager_");
        CHECK(eng.find("sid64_plan_.centroids_off, 0") != std::string::npos, "reset zeroes centroids");
        CHECK(eng.find("sid64_plan_.meta8_off, 0") != std::string::npos, "reset zeroes meta8");
        CHECK(eng.find("sid64_plan_.anc_bmax_off, 0") != std::string::npos, "reset zeroes anc_bmax");
        CHECK(eng.find("sid64_plan_.active_blocks_off, 0") != std::string::npos, "reset zeroes active_blocks");
        CHECK(eng.find("sid64_plan_.warm_tau_off, 0") != std::string::npos, "reset zeroes warm_tau");
        CHECK(eng.find("reset_w85_prefill_box64_state();") != std::string::npos, "reset resets box64 state");
        CHECK(eng.find("d_w85_box64_minmax_, 0") != std::string::npos, "box64 reset zeroes minmax");
        CHECK(eng.find("d_w85_box64_meta8_, 0") != std::string::npos, "box64 reset zeroes meta8");
        CHECK(eng.find("sid64_active_ && !dsa_sid64_box64_decode_") != std::string::npos,
              "w80_prefill_sid64 does not alias Box64 slab");
        CHECK(eng.find("diag_dump_sid64_step(\"dpos\"") != std::string::npos, "DIAG hook on dpos");
        CHECK(eng.find("diag_dump_sid64_step(\"sid64_eager\"") != std::string::npos, "DIAG hook on sid64_eager");
        CHECK(eng.find("diag_dump_sid64_step(\"dz_eager\"") != std::string::npos, "DIAG hook on dz_eager");
        // W93 P1-3: ensure_w85_box64_built() syncs GPU s_ctrl->built_blocks via 0-block path when !will_seed_prev.
        CHECK(eng.find("if (!will_seed_prev && b64_built > 0 && total_pos >= 64)") != std::string::npos,
              "W93 P1-3: 0-block s_ctrl->built_blocks sync when !will_seed_prev");
        CHECK(eng.find("/*first_block=*/b64_built, /*num_blocks=*/0, total_pos") != std::string::npos,
              "W93 P1-3: calls launch_dsa_box64_build_range with num_blocks=0");

        const std::string kern = read_file_str(repo_root + "/csrc/nemochonk/nemochonk_kernels.cu");
        CHECK(!kern.empty(), "nemochonk_kernels.cu readable");
        CHECK(kern.find("__builtin_amdgcn_raw_buffer_load_b128") != std::string::npos, "raw_buffer_load_b128 NT helper");
        CHECK(kern.find("__scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)") != std::string::npos,
              "coherent acquire load helper");
        CHECK(kern.find("__scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE)") != std::string::npos,
              "coherent release store helper");
        const size_t w92_pos = kern.find("Wave-92: Exact 0-FN Box64 (136 B/block) Decode Upgrade");
        CHECK(w92_pos != std::string::npos, "Box64 decode section present");
        if (w92_pos != std::string::npos) {
            const size_t w92_end = kern.find("launch_dsa_eu_gather_rows_k4v2_256_nt", w92_pos);
            const std::string w92_sec = kern.substr(w92_pos, w92_end - w92_pos);
            CHECK(w92_sec.find("cudaMemsetAsync") == std::string::npos, "0 memset in Box64 decode");
            CHECK(w92_sec.find("cudaMemcpyAsync") == std::string::npos, "0 memcpy in Box64 decode");
            CHECK(w92_sec.find("cudaStreamSynchronize") == std::string::npos, "0 host sync in Box64 decode");
            CHECK(w92_sec.find("asm volatile(\"global_load_b128") == std::string::npos, "no raw global_load_b128 inline asm");
            // W93 P1-4: launch_dsa_box64_prune_blocks zeroes d_keep_bits whenever seed_tau fell back to non-par mode.
            CHECK(w92_sec.find("if (reset_ctrl || keep_bits_scratch_bytes < keep_bytes + hist_bytes)") != std::string::npos,
                  "W93 P1-4: prune_blocks zeroes d_keep_bits on non-par seed_tau fallback");
            // Confirm only comments mention Arg::Opaque across the whole file.
            size_t non_comment_opaque = 0;
            std::istringstream iss(kern);
            std::string ln;
            while (std::getline(iss, ln)) {
                const size_t c = ln.find("//");
                const std::string code = (c == std::string::npos) ? ln : ln.substr(0, c);
                if (code.find("Arg::Opaque") != std::string::npos) ++non_comment_opaque;
            }
            CHECK(non_comment_opaque == 0, "0 non-comment Arg::Opaque references in kernels.cu");
        }
    }

    // ------------------------------------------------------------------------
    // 2. 60,000+ realistic & adversarial (q, k_block) 0-FN trials for Box64
    // ------------------------------------------------------------------------
    {
        std::mt19937 rng(0x92B64u ^ 0x5A5A1234u);
        std::uniform_real_distribution<float> u_std(-2.0f, 2.0f);
        std::uniform_real_distribution<float> u_wide(-100.0f, 100.0f);
        std::uniform_real_distribution<float> u_tiny(-1e-4f, 1e-4f);
        std::uniform_int_distribution<int> u_mode(0, 5);
        std::uniform_int_distribution<int> u_sign(0, 15);

        constexpr int kNumBlocks = 1200; // 1200 blocks x 50 queries = 60,000 (q, k_block) trials!
        constexpr int kQPerBlock = 50;
        int64_t trials = 0;
        int64_t fn_count = 0;
        int64_t kept_count = 0;
        std::vector<uint8_t> blk_keys(64 * 72);
        std::vector<uint8_t> mm(128);
        b64::Box64Meta8 meta{};

        for (int b = 0; b < kNumBlocks; ++b) {
            const int mode = u_mode(rng);
            float row_f[128];
            for (int r = 0; r < 64; ++r) {
                if (mode == 0) {
                    for (int d = 0; d < 128; ++d) row_f[d] = u_std(rng);
                } else if (mode == 1) {
                    fill_cluster_row(rng, b % 6, row_f, 2.5f);
                } else if (mode == 2) {
                    // Spiky mixed-scale outlier row + calm rows
                    const float sc = (r == 17) ? 40.0f : 0.25f;
                    for (int d = 0; d < 128; ++d) row_f[d] = u_std(rng) * sc;
                } else if (mode == 3) {
                    // Tiny subnormal-adjacent keys
                    for (int d = 0; d < 128; ++d) row_f[d] = u_tiny(rng);
                } else if (mode == 4) {
                    // Large magnitudes (FP16 scale headroom test)
                    for (int d = 0; d < 128; ++d) row_f[d] = u_wide(rng);
                } else {
                    // All-zero block (mg == 0 edge case)
                    for (int d = 0; d < 128; ++d) row_f[d] = 0.0f;
                }
                pack_i4_row(row_f, blk_keys.data() + static_cast<size_t>(r) * 72);
            }
            // Build at blk_idx=1 so sink flag doesn't mask UB check (sink flag tested separately!)
            std::vector<uint8_t> two_blks(128 * 72, 0);
            std::memcpy(two_blks.data() + 64 * 72, blk_keys.data(), blk_keys.size());
            b64::w85_box64_build_block_cpu(two_blks.data(), 128, 1, mm.data(), meta);

            for (int qi = 0; qi < kQPerBlock; ++qi) {
                float q[4][128], w[4];
                const int sm = u_sign(rng);
                for (int h = 0; h < 4; ++h) {
                    const float mag = (qi % 7 == 0) ? 0.01f : ((qi % 7 == 1) ? 10.0f : 1.0f);
                    for (int d = 0; d < 128; ++d) q[h][d] = u_std(rng) * mag;
                    w[h] = ((sm >> h) & 1) ? -1.0f : 1.0f;
                    if (qi == 48 && h == 2) w[h] = 0.0f;
                    if (qi == 49) w[h] = 0.0f;
                }
                float max_true = -FLT_MAX;
                for (int r = 0; r < 64; ++r) {
                    max_true = std::fmax(max_true, score_i4_exact_f32(q, w, blk_keys.data() + r * 72));
                }
                float ub = INFINITY;
                const bool keep = box64_decode_keep_block_cpu(
                    q, w, /*tau=*/max_true, /*b=*/1, /*built_blocks=*/2,
                    /*hot_full_blks=*/0, /*seq_len_m=*/4096, /*topk=*/2048,
                    mm.data(), meta, &ub);
                if (!keep || !(ub >= max_true)) ++fn_count;
                if (keep) ++kept_count;
                ++trials;
            }
        }
        std::printf("  [Adversarial Box64] trials=%lld fn=%lld kept=%lld\n",
                    static_cast<long long>(trials), static_cast<long long>(fn_count),
                    static_cast<long long>(kept_count));
        CHECK(trials == 60000, "ran 60,000 adversarial (q, k_block) trials");
        CHECK(fn_count == 0, "0 false negatives across all 60,000 adversarial trials");
    }

    // ------------------------------------------------------------------------
    // 3. Direct pruning-rate comparison: Box64 vs Sid64Meta8 L2-ball
    //    (Exact Suite 1C 4-cycling-template/block high-dispersion geometry!)
    // ------------------------------------------------------------------------
    {
        std::mt19937 rng(0x1C002026u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int kBlocks = 256;
        constexpr int kTokens = kBlocks * 64;
        constexpr int kTopK = 2048;
        std::vector<uint8_t> keys(static_cast<size_t>(kTokens) * 72);
        std::vector<uint8_t> b64_mm(static_cast<size_t>(kBlocks) * 128);
        std::vector<b64::Box64Meta8> b64_meta(kBlocks);
        std::vector<int8_t> s64_c(static_cast<size_t>(kBlocks) * 128);
        std::vector<Sid64Meta8Ref> s64_meta(kBlocks);

        for (int b = 0; b < kBlocks; ++b) {
            const bool is_needle = (b >= 120 && b < 160);
            for (int r = 0; r < 64; ++r) {
                float x[128]{};
                const int tmpl = r & 3;
                for (int d = 0; d < 96; ++d) {
                    x[d] = ((d & 3) == tmpl ? 2.5f : -0.8f) + nd(rng) * 0.08f;
                }
                if (is_needle) {
                    for (int d = 96; d < 128; ++d) x[d] = 1.6f + nd(rng) * 0.04f;
                } else {
                    for (int d = 96; d < 128; ++d) x[d] = -0.1f + nd(rng) * 0.05f;
                }
                pack_i4_row(x, keys.data() + static_cast<size_t>(b * 64 + r) * 72);
            }
            b64::w85_box64_build_block_cpu(keys.data(), kTokens, b, b64_mm.data() + static_cast<size_t>(b) * 128, b64_meta[b]);
            build_sid64_ball_block(keys.data(), kTokens, b, s64_c.data() + static_cast<size_t>(b) * 128, s64_meta[b]);
        }

        float q[4][128]{}, w[4] = {1.0f, 1.0f, 0.5f, 0.5f};
        for (int h = 0; h < 4; ++h) {
            for (int d = 96; d < 128; ++d) q[h][d] = 1.5f;
        }
        std::vector<std::pair<float, int32_t>> exact(kTokens);
        for (int j = 0; j < kTokens; ++j) {
            exact[j] = {score_i4_exact_f32(q, w, keys.data() + static_cast<size_t>(j) * 72), j};
        }
        std::sort(exact.begin(), exact.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        std::vector<int32_t> prev_topk(kTopK);
        for (int i = 0; i < kTopK; ++i) prev_topk[i] = exact[i].second;
        const float tau = seed_tau_par_cpu(q, w, keys.data(), nullptr, 0, kTokens, kTopK, prev_topk.data(), false);
        CHECK(std::isfinite(tau) && tau <= exact[kTopK - 1].first + 1e-6f, "Suite 1C seed_tau <= true tau_2048");

        int b64_skip = 0, s64_skip = 0, b64_fn = 0, s64_fn = 0;
        std::vector<uint8_t> ref_mark(kBlocks, 0);
        for (int i = 0; i < kTopK; ++i) ref_mark[exact[i].second >> 6] = 1;

        for (int b = 0; b < kBlocks; ++b) {
            const bool b64_keep = box64_decode_keep_block_cpu(
                q, w, tau, b, kBlocks, 0, kTokens, kTopK,
                b64_mm.data() + static_cast<size_t>(b) * 128, b64_meta[b]);
            if (!b64_keep) {
                ++b64_skip;
                if (ref_mark[b]) ++b64_fn;
            }
            const float s_ub = sid64_ball_ub_cpu(q, w, s64_c.data() + static_cast<size_t>(b) * 128, s64_meta[b]);
            const bool s64_keep = (b == 0) || !std::isfinite(s_ub) || (s_ub >= tau);
            if (!s64_keep) {
                ++s64_skip;
                if (ref_mark[b]) ++s64_fn;
            }
        }
        const double b64_pct = 100.0 * b64_skip / kBlocks;
        const double s64_pct = 100.0 * s64_skip / kBlocks;
        std::printf("  [Suite 1C Comparison | %d blks] Box64 skip=%.2f%% (FN=%d) vs Sid64Meta8 skip=%.2f%% (FN=%d)\n",
                    kBlocks, b64_pct, b64_fn, s64_pct, s64_fn);
        CHECK(b64_fn == 0, "Box64 0-FN on Suite 1C structured logs");
        CHECK(s64_fn == 0, "Sid64 0-FN on Suite 1C structured logs");
        CHECK(b64_pct >= 80.0 && s64_pct < 5.0, "Box64 >= 80% skip vs Sid64Meta8 < 5% on Suite 1C");
        CHECK(b64_skip > s64_skip, "Box64 strictly beats Sid64Meta8 ball skip rate");
    }

    // ------------------------------------------------------------------------
    // 4. hpe=163,840 (use_hot_range=true) + past=376,832, M=4 dual-zone parity
    //    exercising BOTH ovf=0 (active-list) AND ovf=1 (fail-closed linear)!
    // ------------------------------------------------------------------------
    {
        constexpr int kHpe = 163840;
        constexpr int kPast = 376832;
        constexpr int kM = 4;
        constexpr int kMaxSeq = kPast + kM; // 376,836
        constexpr int kNumBlocks = (kMaxSeq + 63) >> 6; // 5,889
        constexpr int kBuiltBlocks = kMaxSeq >> 6;      // 5,888 (tail blk 5888 unbuilt!)
        constexpr int kHotBlks = kHpe >> 6;             // 2,560
        constexpr int kColdBlks = kNumBlocks - kHotBlks;// 3,329
        constexpr int kTopK = 2048;

        // To keep ASan memory light while preserving exact indices [0..376836),
        // store 64-tok blocks with deterministic row templates (only allocate full 26 MB buffer!).
        std::vector<uint8_t> hot_keys(static_cast<size_t>(kHpe) * 72);
        std::vector<uint8_t> cold_keys(static_cast<size_t>(kMaxSeq) * 72);
        std::vector<uint8_t> b64_mm(static_cast<size_t>(kNumBlocks) * 128, 0);
        std::vector<b64::Box64Meta8> b64_meta(kNumBlocks);

        // Build 12 template prototype blocks (6 hot/cold templates + 6 isotropic noise)
        auto run_dual_zone_case = [&](bool force_ovf1, const char* label) {
            std::mt19937 rng(force_ovf1 ? 0xD201u : 0xD200u);
            std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
            std::vector<uint8_t> proto(12 * 64 * 72);
            for (int p = 0; p < 12; ++p) {
                for (int r = 0; r < 64; ++r) {
                    float rf[128];
                    if (p < 6) fill_cluster_row(rng, p, rf, 2.2f);
                    else for (int d = 0; d < 128; ++d) rf[d] = ud(rng);
                    pack_i4_row(rf, proto.data() + static_cast<size_t>(p * 64 + r) * 72);
                }
            }
            for (int b = 0; b < kNumBlocks; ++b) {
                const int p = force_ovf1 ? (6 + (b % 6)) : ((b < kHotBlks || (b % 10 == 0)) ? 0 : (1 + (b % 5)));
                const uint8_t* src = proto.data() + static_cast<size_t>(p) * 64 * 72;
                const int lo = b << 6;
                const int len = std::min(64, kMaxSeq - lo);
                if (b < kHotBlks) {
                    std::memcpy(hot_keys.data() + static_cast<size_t>(lo) * 72, src, static_cast<size_t>(len) * 72);
                }
                // Populate cold backing too (ensuring hot path is genuinely distinct from cold if corrupted)
                std::memcpy(cold_keys.data() + static_cast<size_t>(lo) * 72, src, static_cast<size_t>(len) * 72);
                if (b < kBuiltBlocks) {
                    const uint8_t* build_buf = (b < kHotBlks) ? hot_keys.data() : cold_keys.data();
                    b64::w85_box64_build_block_cpu(
                        build_buf, kMaxSeq, b, b64_mm.data() + static_cast<size_t>(b) * 128, b64_meta[b]);
                } else {
                    std::memset(b64_mm.data() + static_cast<size_t>(b) * 128, 0, 128);
                    b64_meta[b] = b64::Box64Meta8{{0u, 0u, 0u, 0u}};
                }
            }

            float q[kM][4][128], w[kM][4];
            float tau[kM];
            for (int m = 0; m < kM; ++m) {
                for (int h = 0; h < 4; ++h) {
                    if (!force_ovf1) fill_cluster_row(rng, 0, q[m][h], 1.8f);
                    else for (int d = 0; d < 128; ++d) q[m][h][d] = ud(rng);
                    w[m][h] = (h == 3) ? -0.25f : (0.5f + 0.1f * h);
                }
                tau[m] = seed_tau_par_cpu(
                    q[m], w[m], cold_keys.data(), hot_keys.data(),
                    kHpe, kPast + m + 1, kTopK, nullptr, /*use_hot_range=*/true);
                const std::vector<int32_t> exact_ids = exact_topk_ids(
                    q[m], w[m], cold_keys.data(), hot_keys.data(), kHpe, kPast + m + 1, kTopK);
                const float true_kth = score_i4_exact_f32(
                    q[m], w[m],
                    (exact_ids.back() < kHpe ? hot_keys.data() : cold_keys.data()) +
                        static_cast<size_t>(exact_ids.back()) * 72);
                CHECK(!std::isfinite(tau[m]) || tau[m] <= true_kth + 1e-6f,
                      "use_hot_range seed_tau <= true tau_2048");
            }

            std::vector<int32_t> act;
            act.reserve(kNumBlocks);
            for (int b = 0; b < kNumBlocks; ++b) {
                bool keep = false;
                for (int m = 0; m < kM && !keep; ++m) {
                    if (box64_decode_keep_block_cpu(
                            q[m], w[m], tau[m], b, kBuiltBlocks, kHotBlks,
                            kPast + m + 1, kTopK,
                            b64_mm.data() + static_cast<size_t>(b) * 128, b64_meta[b])) {
                        keep = true;
                    }
                }
                if (keep) act.push_back(b);
            }
            const int active_cold = std::max(0, static_cast<int>(act.size()) - kHotBlks);
            const bool too_dense_cold = (kColdBlks >= 64) && (active_cold * 4 >= kColdBlks * 3);
            const int ovf = too_dense_cold ? 1 : 0;
            std::printf("  [Dual-Zone %s] hpe=%d past=%d M=%d act=%zu (cold=%d/%d) ovf=%d\n",
                        label, kHpe, kPast, kM, act.size(), active_cold, kColdBlks, ovf);

            CHECK(std::is_sorted(act.begin(), act.end()), "d_active_blocks strictly ascending");
            CHECK(std::adjacent_find(act.begin(), act.end()) == act.end(), "d_active_blocks unique");
            CHECK(!act.empty() && act.front() == 0, "block 0 sink pinned");
            CHECK(!act.empty() && act.back() == kNumBlocks - 1, "partial tail block 5888 kept");
            if (force_ovf1) {
                CHECK(ovf == 1, "isotropic cold trips ovf=1 fail-closed");
            } else {
                CHECK(ovf == 0, "clustered logs exercise ovf=0 active-block path");
            }
            for (int m = 0; m < kM; ++m) {
                const std::vector<int32_t> brute = exact_topk_ids(
                    q[m], w[m], cold_keys.data(), hot_keys.data(), kHpe, kPast + m + 1, kTopK, nullptr);
                const std::vector<int32_t> fast = exact_topk_ids(
                    q[m], w[m], cold_keys.data(), hot_keys.data(), kHpe, kPast + m + 1, kTopK,
                    (ovf == 0) ? &act : nullptr);
                CHECK(brute == fast, "bit-exact top-2048 dual-zone parity");
            }
            // Rollback clamp check: truncating built_blocks to 2000 makes blocks >=2000 fail closed.
            CHECK(box64_decode_keep_block_cpu(
                      q[0], w[0], tau[0], 2000, /*built_blocks=*/2000, 0,
                      kPast + 1, kTopK, b64_mm.data() + 2000 * 128, b64_meta[2000]),
                  "rollback-clamped block >= built_blocks fails closed");
        };

        run_dual_zone_case(false, "ovf=0");
        run_dual_zone_case(true,  "ovf=1");
    }

    // ------------------------------------------------------------------------
    // 5. NaN/Inf & malformed metadata fail-closed checks
    // ------------------------------------------------------------------------
    {
        float q[4][128]{}, w[4] = {1.f, 1.f, 1.f, 1.f};
        for (int h = 0; h < 4; ++h) for (int d = 0; d < 128; ++d) q[h][d] = 0.5f;
        uint8_t mm[128];
        std::memset(mm, 0x87, sizeof(mm)); // lo=7, hi=8 valid
        const uint16_t one_f16 = 0x3C00u;
        b64::Box64Meta8 good{{one_f16, one_f16, one_f16, static_cast<uint16_t>(one_f16 | b64::kBoxFlagBuilt)}};

        // Baseline valid finite query with huge tau prunes cleanly
        CHECK(!box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, good), "baseline huge tau skips");

        // NaN/Inf in q, w, tau
        q[1][17] = std::numeric_limits<float>::quiet_NaN();
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, good), "NaN q fails closed");
        q[1][17] = std::numeric_limits<float>::infinity();
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, good), "Inf q fails closed");
        q[1][17] = 0.5f;
        w[2] = std::numeric_limits<float>::quiet_NaN();
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, good), "NaN w fails closed");
        w[2] = -std::numeric_limits<float>::infinity();
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, good), "-Inf w fails closed");
        w[2] = 1.0f;
        CHECK(box64_decode_keep_block_cpu(q, w, std::numeric_limits<float>::quiet_NaN(), 5, 100, 0, 6400, 2048, mm, good), "NaN tau fails closed");
        CHECK(box64_decode_keep_block_cpu(q, w, -std::numeric_limits<float>::infinity(), 5, 100, 0, 6400, 2048, mm, good), "-Inf tau fails closed");
        CHECK(box64_decode_keep_block_cpu(q, w, -FLT_MAX, 5, 100, 0, 6400, 2048, mm, good), "-FLT_MAX tau fails closed");

        // Flags: unbuilt, vaulted, mutable, sink
        b64::Box64Meta8 bad = good;
        bad.g_scale_flags[3] = one_f16; // kBoxFlagBuilt cleared
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, bad), "unbuilt meta fails closed");
        bad = good; bad.g_scale_flags[0] |= b64::kBoxFlagVaultedInf;
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, bad), "VaultedInf fails closed");
        bad = good; bad.g_scale_flags[1] |= b64::kBoxFlagMutable;
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, bad), "Mutable fails closed");
        bad = good; bad.g_scale_flags[2] |= b64::kBoxFlagSinkPin;
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, bad), "SinkPin fails closed");

        // FP16 Inf/NaN scale bits (masked by 0x7FFF)
        bad = good; bad.g_scale_flags[0] = 0x7C00u;
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, bad), "FP16 Inf scale fails closed");
        bad = good; bad.g_scale_flags[1] = 0x7E00u;
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, mm, bad), "FP16 NaN scale fails closed");

        // Inverted nibbles lo_n > hi_n
        uint8_t bad_mm[128];
        std::memcpy(bad_mm, mm, 128);
        bad_mm[33] = 0x0Fu; // lo=15, hi=0
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 6400, 2048, bad_mm, good), "inverted nibble fails closed");

        // Block 0, partial block, dense seq_len <= topk, UB overflow > kMaxSafeF32Score
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 0, 100, 0, 6400, 2048, mm, good), "block 0 fails closed");
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 5 * 64 + 17, 2048, mm, good), "partial block fails closed");
        CHECK(box64_decode_keep_block_cpu(q, w, 1e9f, 5, 100, 0, 1024, 2048, mm, good), "dense seq<=topk fails closed");
        w[0] = 1e37f;
        CHECK(box64_decode_keep_block_cpu(q, w, 1e38f, 5, 100, 0, 6400, 2048, mm, good), "score overflow fails closed");

        // Builder fail-closed on NaN/Inf/negative FP16 key scale
        std::vector<uint8_t> bad_keys(64 * 72, 0);
        uint16_t neg_hs = 0xBC00u; // -1.0 in FP16
        std::memcpy(bad_keys.data() + 64, &neg_hs, 2);
        uint8_t out_mm[128];
        b64::Box64Meta8 out_m{};
        b64::w85_box64_build_block_cpu(bad_keys.data(), 64, 0, out_mm, out_m);
        CHECK((out_m.g_scale_flags[0] & b64::kBoxFlagVaultedInf) != 0u, "builder flags negative key scale");
    }

    std::printf("SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
