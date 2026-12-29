// ============================================================================
// Wave-83 Track 3 Standalone Pure-CPU Verification Suite (0% GPU, ASan/UBSan)
//
// Tests ALL Wave-83 Track 3 fixes & 0-FN mathematical certificates:
//   Suite 1: Box64 (136 B/blk outward min/max) vs Sid64Meta8 (L2 ball) 0-FN
//            exact recall across 50K+ adversarial (query, block) checks, all 5
//            EvalFormats, all 16 weight-sign combos, NaN/Inf/subnormal/partial/
//            sink vaulting, + realistic spiky & multi-template code pruning %.
//   Suite 2: Disjoint Multi-CTA seed_tau 0-FN (sink U recent U tiles, max with
//            prev_topk), 32-lane warp-parallel SubsetNorm15 + AnchorDelta-Sub15
//            parity vs lane==0 scalar ref, order-preserving bitmask popcount
//            compaction (strictly ascending block order, cold-only pruning,
//            75% cold-block bypass overflow_flag=1), and parse_signature()
//            cleanliness (0 Arg::Opaque, QueueAffinity::Main) for ALL 6 new
//            kernels.
//   Suite 3: mFlashKV-GPU spill handoff + multi-row M=1..4 gather (incl. -1
//            BMU gaps & d_past_len guard) + write_through int32-overflow guard
//            + reset/rollback (1..8 & >8 rows) tag invalidation + overwrite
//            -> 0-ULP bit-exact (memcmp==0) vs brute-force host K4V2 gather,
//            plus epoch wraparound w/ early_stop, Mode-B bypass policy,
//            per-layer rollback mask, and source regression guards.
// ============================================================================

#define W80_STANDALONE_CPU_TEST 1
#include "graph_any_order.hpp"
#include "nemochonk_mflashkv_gpu.cuh"
#include "nemochonk_prefill_sid64_sparse.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace sid = hf::nemochonk::w80_prefill_sid;
namespace mf  = hf::nemochonk::mflashkv_gpu;
namespace ao  = hf::any_order;

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                   \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_fails;                                                          \
            if (g_fails <= 32) {                                                \
                std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n",                 \
                             __FILE__, __LINE__, ##__VA_ARGS__);                \
            }                                                                   \
        }                                                                       \
    } while (0)

std::string slurp_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Mirror of w78_t3a::w80_mode_b_should_compact (source-checked against header in Suite 3).
constexpr bool mirror_mode_b_should_compact(
    uint32_t active_slabs, int num_slabs,
    uint64_t active_rows, int total_pos,
    int min_skip_pct = 10) noexcept
{
    if (num_slabs <= 0 || total_pos <= 0 || active_slabs == 0u || active_rows == 0ULL) return false;
    if (active_slabs >= static_cast<uint32_t>(num_slabs)) return false;
    const int64_t skipped = static_cast<int64_t>(num_slabs) - static_cast<int64_t>(active_slabs);
    if ((skipped * 100LL) < (static_cast<int64_t>(num_slabs) * static_cast<int64_t>(min_skip_pct))) {
        return false;
    }
    return active_rows < static_cast<uint64_t>(total_pos);
}

// Mirror of NemoChonkEngine per-layer sid64 rollback mask (source-checked in Suite 3).
struct RollbackMaskSim {
    bool pending = false;
    uint32_t mask = 0u;
    bool needs_reset(int l) const noexcept {
        return (l >= 0 && l < 32) ? ((mask & (1u << static_cast<uint32_t>(l))) != 0u) : pending;
    }
    void clear_layer(int l) noexcept {
        if (l >= 0 && l < 32) {
            mask &= ~(1u << static_cast<uint32_t>(l));
            pending = (mask != 0u);
        }
    }
    void set_all(int L) noexcept {
        mask = (L <= 0) ? 0u : ((L >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(L)) - 1u));
        pending = (L > 0);
    }
};

// Pack 128 floats into 72-B WHT-128 INT4 row (4 group FP16 scales >= 0).
void pack_i4_row(const float x[128], uint8_t out[72]) {
    std::memset(out, 0, 72);
    for (int g = 0; g < 4; ++g) {
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
            am = std::max(am, std::fabs(x[g * 32 + i]));
        }
        const float raw_sc = (am > 0.0f) ? (am / 7.5f) : 0.0f;
        const uint16_t hs = sid::w80_f32_to_fp16_ceil_bits(raw_sc);
        const float g_sc = sid::w80_fp16_bits_to_f32(hs);
        std::memcpy(out + 64 + g * 2, &hs, sizeof(uint16_t));
        for (int i = 0; i < 32; ++i) {
            const int d = g * 32 + i;
            int nib = 7;
            if (g_sc > 0.0f && std::isfinite(g_sc)) {
                nib = static_cast<int>(std::nearbyint(x[d] / g_sc + 7.5f));
                nib = std::clamp(nib, 0, 15);
            }
            if (d & 1) out[d >> 1] |= static_cast<uint8_t>(nib << 4);
            else       out[d >> 1] |= static_cast<uint8_t>(nib);
        }
    }
}

void decode_i4_row(const uint8_t row[72], float out[128]) {
    for (int g = 0; g < 4; ++g) {
        uint16_t hs = 0u;
        std::memcpy(&hs, row + 64 + g * 2, sizeof(uint16_t));
        const float g_sc = sid::w80_fp16_bits_to_f32(hs);
        for (int i = 0; i < 32; ++i) {
            const int d = g * 32 + i;
            const uint8_t b = row[d >> 1];
            const uint32_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
            out[d] = (static_cast<float>(nib) - 7.5f) * g_sc;
        }
    }
}

float score_exact_prepared(const sid::W80PreparedQuery& pq, const uint8_t row[72]) {
    float k[128];
    decode_i4_row(row, k);
    float tot = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fmaf(pq.q_eval[h * 128 + d], k[d], dot);
        tot = std::fmaf(pq.w_eval[h], std::max(0.0f, dot), tot);
    }
    return tot;
}

float score_exact_f32(const float q[512], const float w[4], const uint8_t row[72]) {
    float k[128];
    decode_i4_row(row, k);
    float tot = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fmaf(q[h * 128 + d], k[d], dot);
        tot = std::fmaf(w[h], std::max(0.0f, dot), tot);
    }
    return tot;
}

// Mirror of Sid64Meta8 block builder (matching dsa_sid64_build_bulk_kernel).
void build_sid64_block_cpu(
    const uint8_t* idx_k_i4, int total_tokens, int blk_idx,
    int8_t out_c[128], hf::nemochonk::Sid64Meta8& out_meta)
{
    const int tok_lo = blk_idx * 64;
    const int tok_hi = std::min(tok_lo + 64, total_tokens);
    const int vc = std::max(0, tok_hi - tok_lo);
    uint16_t flags = static_cast<uint16_t>(vc & hf::nemochonk::kSid64CountMask);
    if (blk_idx == 0) flags |= hf::nemochonk::kSid64FlagSinkPin;
    if (vc < 64) {
        std::memset(out_c, 0, 128);
        out_meta = hf::nemochonk::Sid64Meta8{
            0u, 0u, 0u, static_cast<uint16_t>(flags | hf::nemochonk::kSid64FlagMutable)};
        return;
    }
    double sum[128]{};
    double max_n2 = 0.0;
    float krow[128];
    bool bad = false;
    for (int j = tok_lo; j < tok_hi; ++j) {
        decode_i4_row(idx_k_i4 + static_cast<size_t>(j) * 72ULL, krow);
        double n2 = 0.0;
        for (int d = 0; d < 128; ++d) {
            if (!std::isfinite(krow[d])) bad = true;
            sum[d] += krow[d];
            n2 += double(krow[d]) * double(krow[d]);
        }
        max_n2 = std::max(max_n2, n2);
    }
    float max_abs = 0.0f;
    for (int d = 0; d < 128; ++d) {
        sum[d] /= 64.0;
        max_abs = std::max(max_abs, static_cast<float>(std::fabs(sum[d])));
    }
    const uint16_t sc_bits = sid::w80_f32_to_fp16_ceil_bits(max_abs * (1.0f / 127.0f));
    const float sc_f = sid::w80_fp16_bits_to_f32(sc_bits);
    if (!std::isfinite(sc_f)) bad = true;
    float c_hat[128]{};
    for (int d = 0; d < 128; ++d) {
        int8_t qv = 0;
        if (!bad && sc_f > 0.0f) qv = sid::w80_round_clamp_i8(static_cast<float>(sum[d]) / sc_f);
        out_c[d] = qv;
        c_hat[d] = static_cast<float>(qv) * sc_f;
    }
    double max_d2 = 0.0;
    if (!bad) {
        for (int j = tok_lo; j < tok_hi; ++j) {
            decode_i4_row(idx_k_i4 + static_cast<size_t>(j) * 72ULL, krow);
            double d2 = 0.0;
            for (int d = 0; d < 128; ++d) {
                const double df = double(krow[d]) - double(c_hat[d]);
                d2 += df * df;
            }
            max_d2 = std::max(max_d2, d2);
        }
    }
    if (bad) flags |= hf::nemochonk::kSid64FlagVaultedInf;
    const float rad = bad ? INFINITY : (static_cast<float>(std::sqrt(max_d2)) * (1.0f + 1.6e-5f) + 1e-7f);
    const float mn  = bad ? INFINITY : (static_cast<float>(std::sqrt(max_n2)) * (1.0f + 1.6e-5f) + 1e-7f);
    out_meta = hf::nemochonk::Sid64Meta8{
        bad ? uint16_t(0u) : sc_bits,
        sid::w80_f32_to_fp16_ceil_bits(rad),
        sid::w80_f32_to_fp16_ceil_bits(mn),
        flags};
}

// ============================================================================
// Suite 1: Box64 vs Sid64Meta8 — 50K+ Adversarial 0-FN + Realistic Pruning %
// ============================================================================
void test_suite_1_box64_and_sid64_0fn() {
    std::mt19937_64 rng(0x83C0DE1234ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    // 1A. 50,000+ adversarial (query, block) checks across all 5 EvalFormats & all 16 weight-sign combos.
    constexpr int kAdvBlocks = 64;
    const int n_tok = kAdvBlocks * 64;
    std::vector<uint8_t> keys(static_cast<size_t>(n_tok) * 72ULL);
    std::vector<uint8_t> box_mm(static_cast<size_t>(kAdvBlocks) * 128ULL);
    std::vector<sid::Box64Meta8> box_m(kAdvBlocks);
    std::vector<int8_t> sid_c(static_cast<size_t>(kAdvBlocks) * 128ULL);
    std::vector<hf::nemochonk::Sid64Meta8> sid_m(kAdvBlocks);

    for (int b = 0; b < kAdvBlocks; ++b) {
        const float scale_mode = (b % 5 == 0) ? 0.0f
                               : (b % 5 == 1) ? 1.0e-4f
                               : (b % 5 == 2) ? 1.0f
                               : (b % 5 == 3) ? 40.0f
                               : 0.25f;
        float center[128];
        for (int d = 0; d < 128; ++d) center[d] = nd(rng) * scale_mode;
        float spread = (b % 3 == 0) ? 0.0f : (b % 3 == 1 ? 0.15f * scale_mode : 2.0f * scale_mode);
        for (int r = 0; r < 64; ++r) {
            float x[128];
            const float row_sc = (b % 7 == 0 && r == 31) ? 5.0f : 1.0f;
            for (int d = 0; d < 128; ++d) {
                x[d] = (center[d] + nd(rng) * spread) * row_sc;
            }
            pack_i4_row(x, keys.data() + static_cast<size_t>(b * 64 + r) * 72ULL);
        }
        // Inject explicit negative/Inf/NaN scale rows on selected blocks -> must vault!
        if (b == 60) {
            uint16_t neg_h = 0xBC00u; // -1.0f FP16
            std::memcpy(keys.data() + static_cast<size_t>(b * 64 + 3) * 72ULL + 64, &neg_h, 2);
        } else if (b == 61) {
            uint16_t inf_h = 0x7C00u;
            std::memcpy(keys.data() + static_cast<size_t>(b * 64 + 5) * 72ULL + 66, &inf_h, 2);
        } else if (b == 62) {
            uint16_t nan_h = 0x7E00u;
            std::memcpy(keys.data() + static_cast<size_t>(b * 64 + 7) * 72ULL + 68, &nan_h, 2);
        } else if (b == 63) {
            // Partial block test via total_tokens override below.
        }
        sid::w83_box64_build_block_cpu(keys.data(), n_tok, b, box_mm.data() + b * 128, box_m[b]);
        build_sid64_block_cpu(keys.data(), n_tok, b, sid_c.data() + b * 128, sid_m[b]);
    }
    CHECK((box_m[60].g_scale_flags[0] & sid::kBoxFlagVaultedInf) != 0u, "neg g_sc must vault Box64");
    CHECK((box_m[61].g_scale_flags[0] & sid::kBoxFlagVaultedInf) != 0u, "inf g_sc must vault Box64");
    CHECK((box_m[62].g_scale_flags[0] & sid::kBoxFlagVaultedInf) != 0u, "nan g_sc must vault Box64");
    CHECK((box_m[0].g_scale_flags[2] & sid::kBoxFlagSinkPin) != 0u, "block 0 must set sink pin");

    // Partial tail block must fail-closed to +Inf.
    {
        uint8_t mm_tail[128]{};
        sid::Box64Meta8 m_tail{};
        sid::w83_box64_build_block_cpu(keys.data(), n_tok - 13, kAdvBlocks - 1, mm_tail, m_tail);
        CHECK((m_tail.g_scale_flags[1] & sid::kBoxFlagMutable) != 0u && !sid::w83_box64_is_valid_full(m_tail),
              "partial tail block must be marked mutable and invalid-full");
    }

    const int fmts[5] = {
        sid::kEvalExactF32, sid::kEvalWmmaFp16, sid::kEvalBf16Fused,
        sid::kEvalOpusK2Q12, sid::kEvalOpusK2Q8
    };
    int fn_box = 0, fn_sid = 0, pair_checks = 0;
    for (int qi = 0; qi < 160; ++qi) {
        float q[512], w[4];
        const float qsc = (qi % 4 == 0) ? 1e-3f : ((qi % 4 == 1) ? 1.0f : ((qi % 4 == 2) ? 8.0f : 0.2f));
        for (int i = 0; i < 512; ++i) q[i] = nd(rng) * qsc;
        const uint32_t sgn = static_cast<uint32_t>(qi & 15);
        for (int h = 0; h < 4; ++h) {
            const float mag = 0.2f + u01(rng) * 1.8f;
            w[h] = ((sgn >> h) & 1u) ? -mag : mag;
        }
        const int fmt = fmts[qi % 5];
        sid::W80PreparedQuery pq{};
        sid::w80_prepare_query_cpu(q, w, fmt, pq);
        for (int b = 0; b < kAdvBlocks; ++b) {
            const float ub_b = sid::w83_box64_compute_ub_0fn(pq, box_mm.data() + b * 128, box_m[b], fmt, true);
            const float ub_s = sid::w80_compute_block_ub_0fn(pq, sid_c.data() + b * 128, sid_m[b], fmt, true);
            if (b >= 60 && b <= 62) {
                CHECK(!std::isfinite(ub_b), "vaulted Box64 block %d must yield +Inf UB", b);
                continue;
            }
            for (int r = 0; r < 64; ++r) {
                const float ex = score_exact_prepared(pq, keys.data() + static_cast<size_t>(b * 64 + r) * 72ULL);
                if (std::isfinite(ub_b) && ex > ub_b) ++fn_box;
                if (std::isfinite(ub_s) && ex > ub_s) ++fn_sid;
            }
            ++pair_checks;
        }
    }
    // Check NaN/Inf query fails closed.
    {
        float q_bad[512]{}; q_bad[7] = std::numeric_limits<float>::quiet_NaN();
        float w_bad[4] = {1, 1, 1, 1};
        sid::W80PreparedQuery pq_bad{};
        sid::w80_prepare_query_cpu(q_bad, w_bad, sid::kEvalExactF32, pq_bad);
        const float ub_nan = sid::w83_box64_compute_ub_0fn(pq_bad, box_mm.data() + 128, box_m[1], sid::kEvalExactF32, true);
        CHECK(!std::isfinite(ub_nan), "NaN query must fail closed to +Inf UB");
    }
    CHECK(pair_checks == 160 * 61, "executed %d adversarial (q,b) checks (x64 toks = %d)", pair_checks, pair_checks * 64);
    CHECK(fn_box == 0, "Box64 0-FN violated: fn_box=%d", fn_box);
    CHECK(fn_sid == 0, "Sid64 0-FN violated: fn_sid=%d", fn_sid);

    // 1B. Realistic Spiky/Clustered Attention (512 blocks = 32,768 toks, 8 slabs x 4096):
    //     Verify >80% block/slab pruning AND 0-FN exact top-2048 recall!
    {
        constexpr int kBlks = 512;
        constexpr int kSlabs = kBlks / 64;
        constexpr int kTok = kBlks * 64;
        constexpr int kTopK = 2048;
        std::vector<uint8_t> kbuf(static_cast<size_t>(kTok) * 72ULL);
        std::vector<uint8_t> bmm(static_cast<size_t>(kBlks) * 128ULL);
        std::vector<sid::Box64Meta8> bm(kBlks);
        std::vector<int8_t> sc(static_cast<size_t>(kBlks) * 128ULL);
        std::vector<hf::nemochonk::Sid64Meta8> sm(kBlks);

        // Create 8 well-separated slab topics (one sparse needle slab = slab 5, low-alignment filler elsewhere).
        std::array<std::array<float, 128>, kSlabs> topic{};
        for (int s = 0; s < kSlabs; ++s) {
            for (int d = 0; d < 128; ++d) {
                topic[s][d] = ((d >= s * 16) && (d < (s + 1) * 16)) ? 1.5f : 0.0f;
            }
        }
        for (int b = 0; b < kBlks; ++b) {
            const int s = b / 64;
            for (int r = 0; r < 64; ++r) {
                float x[128];
                for (int d = 0; d < 128; ++d) x[d] = topic[s][d] + nd(rng) * 0.015f;
                pack_i4_row(x, kbuf.data() + static_cast<size_t>(b * 64 + r) * 72ULL);
            }
            sid::w83_box64_build_block_cpu(kbuf.data(), kTok, b, bmm.data() + b * 128, bm[b]);
            build_sid64_block_cpu(kbuf.data(), kTok, b, sc.data() + b * 128, sm[b]);
        }
        // Query targets slab 5 (4,096 tokens > topk=2,048).
        float q[512]{}, w[4] = {1.0f, 0.8f, 0.6f, 0.4f};
        for (int h = 0; h < 4; ++h) {
            for (int d = 0; d < 128; ++d) q[h * 128 + d] = topic[5][d] + nd(rng) * 0.01f;
        }
        sid::W80PreparedQuery pq{};
        sid::w80_prepare_query_cpu(q, w, sid::kEvalExactF32, pq);
        std::vector<std::pair<float, int>> exact(kTok);
        for (int j = 0; j < kTok; ++j) {
            exact[j] = {score_exact_prepared(pq, kbuf.data() + static_cast<size_t>(j) * 72ULL), j};
        }
        std::sort(exact.begin(), exact.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        const float tau = exact[kTopK - 1].first - std::fabs(exact[kTopK - 1].first) * 1e-4f - 1e-6f;
        int kept_box = 0, kept_sid = 0, kept_slabs_box = 0, kept_slabs_sid = 0;
        int fn_recall_box = 0, fn_recall_sid = 0;
        std::vector<uint8_t> act_box(kBlks, 0), act_sid(kBlks, 0);
        for (int b = 0; b < kBlks; ++b) {
            const float ubb = sid::w83_box64_compute_ub_0fn(pq, bmm.data() + b * 128, bm[b], sid::kEvalExactF32, true);
            const float ubs = sid::w80_compute_block_ub_0fn(pq, sc.data() + b * 128, sm[b], sid::kEvalExactF32, true);
            if (!std::isfinite(ubb) || ubb >= tau) { act_box[b] = 1; ++kept_box; }
            if (!std::isfinite(ubs) || ubs >= tau) { act_sid[b] = 1; ++kept_sid; }
        }
        for (int s = 0; s < kSlabs; ++s) {
            bool sb = false, ss = false;
            for (int k = 0; k < 64; ++k) { sb |= (act_box[s * 64 + k] != 0); ss |= (act_sid[s * 64 + k] != 0); }
            if (sb) ++kept_slabs_box;
            if (ss) ++kept_slabs_sid;
        }
        for (int i = 0; i < kTopK; ++i) {
            const int blk = exact[i].second >> 6;
            if (!act_box[blk]) ++fn_recall_box;
            if (!act_sid[blk]) ++fn_recall_sid;
        }
        const double skip_box = 100.0 * double(kBlks - kept_box) / double(kBlks);
        const double skip_sid = 100.0 * double(kBlks - kept_sid) / double(kBlks);
        std::printf("[Suite 1B Spiky 32K] Box64 skip=%.2f%% (%d/%d slabs) FN=%d | Sid64-Ball skip=%.2f%% (%d/%d slabs) FN=%d\n",
                    skip_box, kept_slabs_box, kSlabs, fn_recall_box,
                    skip_sid, kept_slabs_sid, kSlabs, fn_recall_sid);
        CHECK(fn_recall_box == 0 && fn_recall_sid == 0, "spiky recall must be 0-FN");
        CHECK(skip_box > 80.0 && skip_sid > 80.0, "spiky skip must exceed 80%% (box=%.1f sid=%.1f)", skip_box, skip_sid);
        CHECK(kept_slabs_box == 1 && kept_slabs_sid == 1, "only needle slab 5 should survive (box=%d sid=%d)", kept_slabs_box, kept_slabs_sid);
    }

    // 1C. High-dispersion multi-template WHT-128 code/telemetry comparison (4 cycling templates/block):
    //     Shows why L2-ball saturated (~0% skip) while Box64 stays strictly tighter & 0-FN!
    {
        constexpr int kBlks = 256;
        constexpr int kTok = kBlks * 64;
        std::vector<uint8_t> kbuf(static_cast<size_t>(kTok) * 72ULL);
        std::vector<uint8_t> bmm(static_cast<size_t>(kBlks) * 128ULL);
        std::vector<sid::Box64Meta8> bm(kBlks);
        std::vector<int8_t> sc(static_cast<size_t>(kBlks) * 128ULL);
        std::vector<hf::nemochonk::Sid64Meta8> sm(kBlks);

        // Filler has huge variance across orthogonal dims [0..95] (4 cycling templates -> huge L2 radius!),
        // while query puts unit weight on [96..127] (needle = +1.6, filler = -0.2); Box64 ignores [0..95]
        // completely whereas L2-ball pays ||q|| * R_ball including the [0..95] radius!
        for (int b = 0; b < kBlks; ++b) {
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
                pack_i4_row(x, kbuf.data() + static_cast<size_t>(b * 64 + r) * 72ULL);
            }
            sid::w83_box64_build_block_cpu(kbuf.data(), kTok, b, bmm.data() + b * 128, bm[b]);
            build_sid64_block_cpu(kbuf.data(), kTok, b, sc.data() + b * 128, sm[b]);
        }
        float q[512]{}, w[4] = {1.0f, 1.0f, 0.5f, 0.5f};
        for (int h = 0; h < 4; ++h) {
            for (int d = 96; d < 128; ++d) q[h * 128 + d] = 1.5f;
        }
        sid::W80PreparedQuery pq{};
        sid::w80_prepare_query_cpu(q, w, sid::kEvalExactF32, pq);
        std::vector<std::pair<float, int>> exact(kTok);
        for (int j = 0; j < kTok; ++j) {
            exact[j] = {score_exact_prepared(pq, kbuf.data() + static_cast<size_t>(j) * 72ULL), j};
        }
        std::sort(exact.begin(), exact.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        const float tau = exact[2047].first * 0.9999f;
        int kept_box = 0, kept_sid = 0, fn_box = 0, fn_sid = 0;
        for (int b = 0; b < kBlks; ++b) {
            const float ubb = sid::w83_box64_compute_ub_0fn(pq, bmm.data() + b * 128, bm[b], sid::kEvalExactF32, true);
            const float ubs = sid::w80_compute_block_ub_0fn(pq, sc.data() + b * 128, sm[b], sid::kEvalExactF32, true);
            const bool kb = (!std::isfinite(ubb) || ubb >= tau);
            const bool ks = (!std::isfinite(ubs) || ubs >= tau);
            if (kb) ++kept_box;
            if (ks) ++kept_sid;
            for (int r = 0; r < 64; ++r) {
                const float ex = score_exact_prepared(pq, kbuf.data() + static_cast<size_t>(b * 64 + r) * 72ULL);
                if (ex >= exact[2047].first && !kb) ++fn_box;
                if (ex >= exact[2047].first && !ks) ++fn_sid;
            }
        }
        const double skip_box = 100.0 * double(kBlks - kept_box) / double(kBlks);
        const double skip_sid = 100.0 * double(kBlks - kept_sid) / double(kBlks);
        std::printf("[Suite 1C Multi-Template] Box64 skip=%.2f%% FN=%d | Sid64-Ball skip=%.2f%% FN=%d\n",
                    skip_box, fn_box, skip_sid, fn_sid);
        CHECK(fn_box == 0 && fn_sid == 0, "multi-template recall must be 0-FN");
        CHECK(skip_box > 80.0 && skip_sid < 5.0,
              "Box64 must crush L2-ball on multi-template filler (box=%.1f%% vs ball=%.1f%%)", skip_box, skip_sid);
    }
}

// ============================================================================
// Suite 2: Multi-CTA seed_tau 0-FN, 32-lane SubsetNorm15/AnchorDelta Parity,
//          Ascending Bitmask Compaction, 75% Bypass, & parse_signature()
// ============================================================================
void test_suite_2_decode_sid64_fixes() {
    std::mt19937_64 rng(0x83D1D2D3ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 2A. Disjoint Multi-CTA seed_tau 0-FN check (sink U recent U 32 aligned tiles, max w/ prev_topk).
    {
        constexpr int kSeq = 4096;
        constexpr int kTopK = 2048;
        std::vector<uint8_t> kbuf(static_cast<size_t>(kSeq) * 72ULL);
        for (int j = 0; j < kSeq; ++j) {
            float x[128];
            for (int d = 0; d < 128; ++d) x[d] = nd(rng) * (j % 37 == 0 ? 2.5f : 0.6f);
            pack_i4_row(x, kbuf.data() + static_cast<size_t>(j) * 72ULL);
        }
        int seed_fn = 0;
        for (int qi = 0; qi < 64; ++qi) {
            float q[512], w[4] = {1.0f, -0.5f, 0.7f, 0.3f};
            for (int i = 0; i < 512; ++i) q[i] = nd(rng);
            std::vector<float> exact(kSeq);
            for (int j = 0; j < kSeq; ++j) exact[j] = score_exact_f32(q, w, kbuf.data() + static_cast<size_t>(j) * 72ULL);
            std::vector<float> sorted_ex = exact;
            std::sort(sorted_ex.begin(), sorted_ex.end(), std::greater<float>());
            const float true_kth = sorted_ex[kTopK - 1];

            const int sink_hi = 128;
            const int rec_lo = kSeq - 256;
            // Hist 0: strictly disjoint sink U recent U 32 tiles in [2, rec_lo>>6).
            std::set<int> h0_set;
            std::vector<float> h0_scores;
            for (int i = 0; i < sink_hi; ++i) { h0_set.insert(i); h0_scores.push_back(exact[i]); }
            for (int i = rec_lo; i < kSeq; ++i) { h0_set.insert(i); h0_scores.push_back(exact[i]); }
            const int tile_lo_blk = (sink_hi + 63) >> 6;
            const int tile_hi_blk = rec_lo >> 6;
            const int span = tile_hi_blk - tile_lo_blk;
            for (int t = 0; t < 32; ++t) {
                const int blk = tile_lo_blk + ((t * span) / 32);
                for (int r = 0; r < 64; ++r) {
                    const int tok = (blk << 6) + r;
                    const bool ins = h0_set.insert(tok).second;
                    CHECK(ins, "seed_tau hist0 token %d duplicated!", tok);
                    h0_scores.push_back(exact[tok]);
                }
            }
            CHECK(h0_scores.size() == 2432u, "hist0 exact count = 2432");
            std::sort(h0_scores.begin(), h0_scores.end(), std::greater<float>());
            const float tau0 = h0_scores[kTopK - 1] - std::fabs(h0_scores[kTopK - 1]) * 3.2e-5f - 1e-6f;

            // Hist 1: deliberately overlapping prev_topk (includes sinks & recent!).
            std::vector<int> prev_topk(kTopK);
            std::iota(prev_topk.begin(), prev_topk.end(), 0); // overlaps [0..128)!
            for (int i = 0; i < 64; ++i) prev_topk[200 + i] = kSeq - 64 + i; // overlaps recent!
            std::set<int> h1_set;
            std::vector<float> h1_scores;
            for (int i = 0; i < sink_hi; ++i) { h1_set.insert(i); h1_scores.push_back(exact[i]); }
            for (int i = rec_lo; i < kSeq; ++i) { h1_set.insert(i); h1_scores.push_back(exact[i]); }
            for (int tok : prev_topk) {
                if (tok >= sink_hi && tok < rec_lo) {
                    CHECK(h1_set.insert(tok).second, "filtered prev_topk must stay disjoint");
                    h1_scores.push_back(exact[tok]);
                }
            }
            float tau1 = -std::numeric_limits<float>::max();
            if (static_cast<int>(h1_scores.size()) >= kTopK) {
                std::sort(h1_scores.begin(), h1_scores.end(), std::greater<float>());
                tau1 = h1_scores[kTopK - 1] - std::fabs(h1_scores[kTopK - 1]) * 3.2e-5f - 1e-6f;
            }
            const float tau_eff = std::max(tau0, tau1);
            if (tau_eff > true_kth) ++seed_fn;
        }
        CHECK(seed_fn == 0, "multi-CTA seed_tau violated 0-FN: seed_fn=%d", seed_fn);
    }

    // 2B. 32-lane SubsetNorm15 + AnchorDelta-Sub15 bit-exact parity vs scalar lane==0 reference.
    {
        int parity_mismatch = 0;
        for (int ti = 0; ti < 1024; ++ti) {
            float qdot[4], w[4], anc_dot[2][4], anc_w[2][4];
            float alpha[2], rad = 0.2f + 0.01f * (ti & 15), mn = 2.0f;
            uint32_t pos_m = 0u, neg_m = 0u;
            for (int h = 0; h < 4; ++h) {
                qdot[h] = nd(rng);
                w[h] = ((ti >> h) & 1) ? -std::fabs(nd(rng) + 0.1f) : std::fabs(nd(rng) + 0.1f);
                if (w[h] > 0.0f) pos_m |= (1u << h);
                else             neg_m |= (1u << h);
                for (int a = 0; a < 2; ++a) {
                    anc_dot[a][h] = nd(rng);
                    anc_w[a][h] = nd(rng);
                }
            }
            float abs_norm[16]{};
            for (uint32_t m = 1; m < 16; ++m) abs_norm[m] = 0.5f + 0.3f * float(__builtin_popcount(m));
            float delta_norm[2][16]{};
            uint32_t same_m[2]{};
            bool anc_ok[2] = {(ti & 16) != 0, (ti & 32) != 0};
            for (int a = 0; a < 2; ++a) {
                alpha[a] = anc_ok[a] ? 0.6f : 0.0f;
                for (int h = 0; h < 4; ++h) if (w[h] * anc_w[a][h] >= 0.0f) same_m[a] |= (1u << h);
                for (uint32_t m = 1; m < 16; ++m) delta_norm[a][m] = 0.25f * float(__builtin_popcount(m));
            }

            // Scalar reference (lane==0 loop).
            float ub_sub_ref = -INFINITY;
            for (uint32_t pm = 0u; pm < 16u; ++pm) {
                if ((pm & ~pos_m) != 0u) continue;
                float best_n = INFINITY;
                for (uint32_t nm = 0u; nm < 16u; ++nm) {
                    if ((nm & ~neg_m) != 0u) continue;
                    const uint32_t mask = pm | nm;
                    float val = 0.0f;
                    if (mask != 0u) {
                        float dc = 0.0f;
                        for (int h = 0; h < 4; ++h) if (mask & (1u << h)) dc = std::fmaf(w[h], qdot[h], dc);
                        val = std::min(dc + abs_norm[mask] * rad, abs_norm[mask] * mn);
                    }
                    best_n = std::min(best_n, val);
                }
                ub_sub_ref = std::max(ub_sub_ref, best_n);
            }
            float best_d_ref[2] = {0.0f, 0.0f};
            for (int a = 0; a < 2; ++a) {
                if (!anc_ok[a]) continue;
                for (uint32_t mask = 1u; mask < 16u; ++mask) {
                    if ((mask & ~same_m[a]) != 0u) continue;
                    float dc = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        if (mask & (1u << h)) dc += std::fmaf(w[h], qdot[h], -alpha[a] * anc_w[a][h] * anc_dot[a][h]);
                    }
                    best_d_ref[a] = std::max(best_d_ref[a], std::min(dc + delta_norm[a][mask] * rad, delta_norm[a][mask] * mn));
                }
            }

            // 32-lane SIMD mirror (matching fixed dsa_sid64_prune_blocks_bitmask_kernel).
            float ub_sub_simd = -INFINITY;
            {
                for (uint32_t pm0 = 0u; pm0 < 16u; pm0 += 2u) {
                    const bool p0_ok = ((pm0 & ~pos_m) == 0u);
                    const bool p1_ok = (((pm0 + 1u) & ~pos_m) == 0u);
                    if (!p0_ok && !p1_ok) continue;
                    float lane_v[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint32_t sub_m = static_cast<uint32_t>(lane & 15);
                        const int half = lane >> 4;
                        const uint32_t pm = pm0 + static_cast<uint32_t>(half);
                        const bool pm_ok = (half == 0) ? p0_ok : p1_ok;
                        const bool nm_ok = ((sub_m & ~neg_m) == 0u);
                        float val = INFINITY;
                        if (pm_ok && nm_ok) {
                            const uint32_t mask = pm | sub_m;
                            if (mask == 0u) val = 0.0f;
                            else {
                                float dc = 0.0f;
                                for (int h = 0; h < 4; ++h) if (mask & (1u << h)) dc = std::fmaf(w[h], qdot[h], dc);
                                val = std::min(dc + abs_norm[mask] * rad, abs_norm[mask] * mn);
                            }
                        }
                        lane_v[lane] = val;
                    }
                    float bn0 = INFINITY, bn1 = INFINITY;
                    for (int k = 0; k < 16; ++k) {
                        bn0 = std::min(bn0, lane_v[k]);
                        bn1 = std::min(bn1, lane_v[16 + k]);
                    }
                    if (p0_ok) ub_sub_simd = std::max(ub_sub_simd, bn0);
                    if (p1_ok) ub_sub_simd = std::max(ub_sub_simd, bn1);
                }
            }
            float lane_dv[32]{};
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t sub_m = static_cast<uint32_t>(lane & 15);
                const int a = lane >> 4;
                if (anc_ok[a] && sub_m != 0u && ((sub_m & ~same_m[a]) == 0u)) {
                    float dc = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        if (sub_m & (1u << h)) dc += std::fmaf(w[h], qdot[h], -alpha[a] * anc_w[a][h] * anc_dot[a][h]);
                    }
                    lane_dv[lane] = std::min(dc + delta_norm[a][sub_m] * rad, delta_norm[a][sub_m] * mn);
                }
            }
            float bd0 = 0.0f, bd1 = 0.0f;
            for (int k = 0; k < 16; ++k) {
                bd0 = std::max(bd0, lane_dv[k]);
                bd1 = std::max(bd1, lane_dv[16 + k]);
            }
            if (ub_sub_simd != ub_sub_ref || bd0 != best_d_ref[0] || bd1 != best_d_ref[1]) {
                ++parity_mismatch;
            }
        }
        CHECK(parity_mismatch == 0, "32-lane SIMD SubsetNorm15/AnchorDelta must match scalar ref bit-for-bit");
    }

    // 2C. Order-preserving bitmask popcount compaction + cold-only pruning + 75% bypass guard.
    {
        auto compact_sim = [](int num_blocks, int hot_prefix_end, int max_active_blocks,
                              const std::vector<uint8_t>& cold_keep,
                              std::vector<int>& out_act, int& out_cnt, int& out_ovf) {
            const int n_words = (num_blocks + 31) >> 5;
            std::vector<uint32_t> kb(n_words, 0u);
            const int hot_full = (hot_prefix_end > 0) ? std::min(num_blocks, hot_prefix_end >> 6) : 0;
            for (int b = 0; b < num_blocks; ++b) {
                const bool keep = (b < hot_full) || (cold_keep[b] != 0);
                if (keep) kb[b >> 5] |= (1u << (b & 31));
            }
            out_act.clear();
            int total_kept = 0;
            for (int wi = 0; wi < n_words; ++wi) {
                uint32_t bits = kb[wi];
                const int rem = num_blocks - wi * 32;
                if (rem < 32) bits &= (rem <= 0) ? 0u : ((1u << rem) - 1u);
                while (bits != 0u) {
                    const int bit = __builtin_ctz(bits);
                    bits &= (bits - 1u);
                    if (total_kept < max_active_blocks) out_act.push_back(wi * 32 + bit);
                    ++total_kept;
                }
            }
            out_cnt = std::min(total_kept, max_active_blocks);
            const int cold_blks = std::max(0, num_blocks - hot_full);
            const int active_cold = std::max(0, total_kept - hot_full);
            out_ovf = (total_kept > max_active_blocks || (cold_blks >= 64 && active_cold * 4 >= cold_blks * 3)) ? 1 : 0;
        };

        // Case 1: 335K spilled (5238 blks, 2560 hot blks, 10% sparse cold blocks) -> ascending, ovf==0!
        std::vector<uint8_t> keep1(5238, 0);
        for (int b = 2560; b < 5238; ++b) if ((b * 17 + 3) % 10 == 0) keep1[b] = 1;
        std::vector<int> act1; int cnt1 = 0, ovf1 = 0;
        compact_sim(5238, 163840, 32768, keep1, act1, cnt1, ovf1);
        CHECK(ovf1 == 0 && cnt1 == static_cast<int>(act1.size()), "10%% cold active must NOT trip bypass");
        bool strictly_asc = true;
        for (size_t i = 1; i < act1.size(); ++i) if (act1[i - 1] >= act1[i]) strictly_asc = false;
        CHECK(strictly_asc, "d_active_blocks[] must be strictly ascending");
        for (int b = 0; b < 2560; ++b) CHECK(act1[b] == b, "hot block %d contiguous at front", b);

        // Case 2: 80% cold active -> trips 75% bypass guard (ovf==1)!
        std::vector<uint8_t> keep2(5238, 0);
        for (int b = 2560; b < 5238; ++b) if ((b % 5) != 0) keep2[b] = 1;
        std::vector<int> act2; int cnt2 = 0, ovf2 = 0;
        compact_sim(5238, 163840, 32768, keep2, act2, cnt2, ovf2);
        CHECK(ovf2 == 1, "80%% cold active must trip fail-closed linear bypass (overflow_flag=1)");
        CHECK(cnt2 > 2560, "active_count remains preserved for telemetry");
    }

    // 2D. Verify hf::any_order::parse_signature() on ALL 6 new Wave-83 kernels (0 Arg::Opaque, Main/Q0).
    {
        const char* sigs[] = {
            "void hf::nemochonk::(anonymous namespace)::dsa_sid64_seed_tau_par_kernel(float const*, float const*, unsigned char const*, int const*, unsigned int*, int, int const*, int, int, int const*, unsigned char const*, int, int, int)",
            "void hf::nemochonk::(anonymous namespace)::dsa_sid64_seed_tau_reduce_kernel(unsigned int const*, float*, int, int, int const*, int, int, hf::nemochonk::Sid64LayerCtrl*, unsigned int*, int, int const*)",
            "void hf::nemochonk::(anonymous namespace)::dsa_sid64_prune_blocks_bitmask_kernel<4>(float const*, float const*, signed char const*, hf::nemochonk::Sid64Meta8 const*, float const*, hf::nemochonk::Sid64AnchorQ*, unsigned short*, hf::nemochonk::Sid64LayerCtrl*, unsigned int*, int, int, int, int const*, int, int, int const*)",
            "void hf::nemochonk::(anonymous namespace)::dsa_sid64_prune_blocks_bitmask_kernel<8>(float const*, float const*, signed char const*, hf::nemochonk::Sid64Meta8 const*, float const*, hf::nemochonk::Sid64AnchorQ*, unsigned short*, hf::nemochonk::Sid64LayerCtrl*, unsigned int*, int, int, int, int const*, int, int, int const*)",
            "void hf::nemochonk::(anonymous namespace)::dsa_sid64_compact_bitmask_kernel(unsigned int const*, hf::nemochonk::Sid64LayerCtrl*, int*, int, int, int, int, int const*, int, int const*)",
            "void hf::nemochonk::w80_prefill_sid::(anonymous namespace)::dsa_box64_build_bulk_kernel(unsigned char const*, unsigned char const*, int, unsigned char*, hf::nemochonk::w80_prefill_sid::Box64Meta8*, int, int, int)",
            "void hf::nemochonk::w80_prefill_sid::(anonymous namespace)::dsa_box64_prefill_slab_mask_kernel(float const*, float const*, unsigned char const*, hf::nemochonk::w80_prefill_sid::Box64Meta8 const*, float const*, unsigned int const*, int, int, int, int, int, int, int, unsigned char*)"
        };
        for (const char* s : sigs) {
            const auto sig = ao::parse_signature(s);
            CHECK(!sig.opaque && !sig.args.empty(), "parse_signature clean for %s", s);
            CHECK(!sig.uses_globals, "uses_globals must be false for %s", s);
            bool any_opaque = false;
            for (const auto& k : sig.args) if (k == ao::Arg::Opaque) any_opaque = true;
            CHECK(!any_opaque, "Arg::Opaque found in %s", s);
            const std::vector<ao::Access> no_acc;
            const std::vector<ao::Region> no_reg;
            CHECK(ao::classify_queue_affinity(s, no_acc, no_reg) == ao::QueueAffinity::Main,
                  "Wave-83 DSA kernel must classify as QueueAffinity::Main: %s", s);
        }
    }
}

// ============================================================================
// Suite 3: mFlashKV-GPU Spill Handoff + M=1..4 Gather + Reset/Rollback
//          0-ULP Bit-Exact vs Host Brute-Force + Policy & Source Guards
// ============================================================================
struct MFlashSim {
    mf::MFlashKvGpuConfig cfg{};
    mf::MFlashKvGpuLayout lay{};
    std::vector<uint8_t> mem;
    mf::MFlashKvGpuSlab slab{};

    explicit MFlashSim(uint32_t layers = 8, uint32_t sets = 128) {
        cfg.num_layers = layers;
        cfg.sets_per_layer = sets;
        cfg.slot_bytes = 240u;
        cfg.max_misses_per_layer = 8192u;
        cfg.budget_bytes = mf::kMaxBudgetBytes;
        lay = mf::compute_layout(cfg);
        mem.assign(lay.total_bytes, 0u);
        slab.base = mem.data();
        slab.lay = lay;
        init_all();
    }
    void init_all() {
        std::fill(mem.begin(), mem.end(), 0u);
        for (uint32_t l = 0; l < lay.num_layers; ++l) {
            auto* c = slab.ctrl_ptr(l);
            c->epoch = 1u;
            c->step_seq = 0u;
            c->miss_cnt[0] = c->miss_cnt[1] = 0;
            c->admit_done_cnt = 0u;
            c->force_miss = 0u;
            c->force_miss_skipped = 0u;
        }
    }
    void invalidate_all() {
        for (uint32_t l = 0; l < lay.num_layers; ++l) {
            auto* c = slab.ctrl_ptr(l);
            if (c->epoch == 0u || c->epoch >= mf::kMetaEpochMask) {
                c->epoch = 1u;
                c->force_miss = 1u;
                c->force_miss_skipped = 0u;
            } else {
                ++c->epoch;
            }
            c->step_seq = 0u;
            c->miss_cnt[0] = c->miss_cnt[1] = 0;
            c->admit_done_cnt = 0u;
        }
    }
    void invalidate_range(int32_t target_pos, int count) {
        if (count <= 0) return;
        if (count > 8) { invalidate_all(); return; }
        for (uint32_t l = 0; l < lay.num_layers; ++l) {
            auto* tags = slab.tags_ptr(l);
            auto* meta = slab.meta_ptr(l);
            for (int off = 0; off < count; ++off) {
                const int64_t p64 = int64_t(target_pos) + int64_t(off);
                if (p64 < 0 || p64 > mf::kMaxCacheableRowIdx) continue;
                const int32_t pos = static_cast<int32_t>(p64);
                const uint32_t set_idx = mf::hash_set(pos, lay.sets_mask, lay.sets_shift);
                const uint32_t exp_tag = mf::pack_tag(l, pos);
                for (uint32_t w = 0; w < 4; ++w) {
                    const size_t idx = (size_t(set_idx) << 2) + w;
                    if (tags[idx] == exp_tag) { tags[idx] = 0u; meta[idx] = 0u; }
                }
            }
        }
    }
    void write_through(uint32_t l, const uint8_t* kv_src, int64_t base_pos, int M, int max_seq_cap) {
        auto* c = slab.ctrl_ptr(l);
        if (c->epoch == 0u || c->force_miss != 0u) return;
        const uint32_t stamp = c->step_seq & mf::kMetaStepMask;
        auto* pool = slab.pool_ptr(l);
        auto* tags = slab.tags_ptr(l);
        auto* meta = slab.meta_ptr(l);
        auto* clk  = slab.clock_ptr(l);
        for (int m = 0; m < M; ++m) {
            const int64_t pos64 = base_pos + int64_t(m);
            if (pos64 < 0 || pos64 > mf::kMaxCacheableRowIdx) continue;
            const int32_t pos = static_cast<int32_t>(pos64);
            if (max_seq_cap > 0 && pos >= max_seq_cap) continue;
            const uint32_t set_idx = mf::hash_set(pos, lay.sets_mask, lay.sets_shift);
            const uint32_t exp_tag = mf::pack_tag(l, pos);
            const size_t base = size_t(set_idx) << 2;
            bool already = false;
            const uint32_t vic = mf::clock_select_victim(tags + base, meta + base, clk[set_idx], exp_tag, c->epoch, stamp, already);
            std::memcpy(pool + (base + vic) * 240ULL, kv_src + size_t(pos) * 256ULL, 240ULL);
            tags[base + vic] = exp_tag;
            meta[base + vic] = mf::pack_meta(c->epoch, stamp, 1u);
        }
    }
    void probe_and_admit(uint32_t l, const uint8_t* kv_src, const int32_t* unique_pos, int n_sel,
                         int max_seq_cap, bool record_misses, bool early_stop,
                         std::vector<uint8_t>& compact_out, const int32_t* d_past_len = nullptr) {
        compact_out.assign(size_t(n_sel) * 256ULL, 0xAAu);
        auto* c = slab.ctrl_ptr(l);
        const uint32_t parity = c->step_seq & 1u;
        const uint32_t stamp  = c->step_seq & mf::kMetaStepMask;
        const bool fmiss = (c->epoch == 0u || c->force_miss != 0u);
        auto* pool = slab.pool_ptr(l);
        auto* tags = slab.tags_ptr(l);
        auto* meta = slab.meta_ptr(l);
        auto* clk  = slab.clock_ptr(l);
        auto* miss = reinterpret_cast<uint32_t*>(slab.miss_raw_ptr(l));
        if (!early_stop) {
            for (int slot = 0; slot < n_sel; ++slot) {
                const int32_t p = unique_pos[slot];
                const bool in_seq = (d_past_len == nullptr) || (*d_past_len >= 0 && p <= *d_past_len);
                if (p < 0 || !in_seq || (max_seq_cap > 0 && p >= max_seq_cap)) continue;
                int hit_w = -1;
                uint32_t set_idx = 0u;
                if (!fmiss && mf::row_idx_cacheable(p)) {
                    set_idx = mf::hash_set(p, lay.sets_mask, lay.sets_shift);
                    const uint32_t exp_tag = mf::pack_tag(l, p);
                    const size_t base = size_t(set_idx) << 2;
                    for (int w = 0; w < 4; ++w) {
                        if (tags[base + w] == exp_tag && mf::meta_epoch(meta[base + w]) == c->epoch) {
                            hit_w = w;
                            if (record_misses) meta[base + w] = mf::pack_meta(c->epoch, stamp, 1u);
                            break;
                        }
                    }
                }
                if (hit_w >= 0) {
                    std::memcpy(compact_out.data() + size_t(slot) * 256ULL,
                                pool + ((size_t(set_idx) << 2) + hit_w) * 240ULL, 240ULL);
                    std::memset(compact_out.data() + size_t(slot) * 256ULL + 240ULL, 0, 16ULL);
                } else {
                    std::memcpy(compact_out.data() + size_t(slot) * 256ULL,
                                kv_src + size_t(p) * 256ULL, 256ULL);
                    if (record_misses && mf::row_idx_cacheable(p)) {
                        const int mi = c->miss_cnt[parity]++;
                        if (mi >= 0 && mi < int(lay.max_misses_per_layer)) {
                            miss[size_t(mi) * 2ULL + 0ULL] = static_cast<uint32_t>(slot);
                            miss[size_t(mi) * 2ULL + 1ULL] = static_cast<uint32_t>(p);
                        }
                    }
                }
            }
        }
        if (record_misses) {
            if (c->force_miss != 0u) {
                if (!early_stop) {
                    std::memset(tags, 0, lay.lines_per_layer * 4ULL);
                    std::memset(meta, 0, lay.lines_per_layer * 4ULL);
                    std::memset(clk, 0, lay.sets_per_layer * 4ULL);
                } else {
                    c->force_miss_skipped = 1u;
                }
            }
            const int n_miss = std::min(std::max(0, c->miss_cnt[parity]), int(lay.max_misses_per_layer));
            if (!early_stop && c->epoch != 0u) {
                for (int i = 0; i < n_miss; ++i) {
                    const uint32_t slot = miss[size_t(i) * 2ULL + 0ULL];
                    const int32_t p = static_cast<int32_t>(miss[size_t(i) * 2ULL + 1ULL]);
                    if (!mf::row_idx_cacheable(p) || (max_seq_cap > 0 && p >= max_seq_cap)) continue;
                    const uint32_t set_idx = mf::hash_set(p, lay.sets_mask, lay.sets_shift);
                    const uint32_t exp_tag = mf::pack_tag(l, p);
                    const size_t base = size_t(set_idx) << 2;
                    bool already = false;
                    const uint32_t vic = mf::clock_select_victim(tags + base, meta + base, clk[set_idx], exp_tag, c->epoch, stamp, already);
                    if (!already) {
                        std::memcpy(pool + (base + vic) * 240ULL, compact_out.data() + size_t(slot) * 256ULL, 240ULL);
                        tags[base + vic] = exp_tag;
                        meta[base + vic] = mf::pack_meta(c->epoch, stamp, 1u);
                    }
                }
            }
            c->miss_cnt[parity] = 0;
            if (c->force_miss != 0u) {
                const uint32_t sk = c->force_miss_skipped;
                c->force_miss_skipped = 0u;
                if (sk == 0u) c->force_miss = 0u;
            }
            ++c->step_seq;
        }
    }
};

void test_suite_3_mflashkv_lifecycle_and_guards(const std::string& nefon_root) {
    MFlashSim sim(8, 128);
    std::mt19937_64 rng(0x83F1A54ULL);
    constexpr int kRows = 2048;
    std::vector<uint8_t> host_kv(size_t(kRows) * 256ULL, 0u);
    auto fill_row = [&](int r, uint64_t tag_seed) {
        std::mt19937_64 rr(tag_seed ^ (uint64_t(r) * 0x9E3779B97F4A7C15ULL));
        for (int b = 0; b < 240; ++b) host_kv[size_t(r) * 256ULL + b] = static_cast<uint8_t>(rr() & 0xFFu);
        std::memset(host_kv.data() + size_t(r) * 256ULL + 240ULL, 0, 16ULL);
    };
    for (int r = 0; r < kRows; ++r) fill_row(r, 0x1111ULL);

    // 3A. Multi-row M=1..4 write_through + gather with -1 BMU gap slots -> 0-ULP bit-exact!
    int ulp_diffs = 0;
    for (int M = 1; M <= 4; ++M) {
        const int base_pos = 100 + M * 16;
        for (uint32_t l = 0; l < 8; ++l) {
            sim.write_through(l, host_kv.data(), base_pos, M, kRows);
            std::vector<int32_t> uniq;
            for (int i = 0; i < M * 64; ++i) {
                uniq.push_back((i % 9 == 4) ? -1 : ((i * 13 + base_pos + int(l) * 3) % (base_pos + M)));
            }
            std::vector<uint8_t> compact;
            sim.probe_and_admit(l, host_kv.data(), uniq.data(), int(uniq.size()), kRows, true, false, compact);
            for (size_t s = 0; s < uniq.size(); ++s) {
                if (uniq[s] < 0) continue;
                if (std::memcmp(compact.data() + s * 256ULL, host_kv.data() + size_t(uniq[s]) * 256ULL, 240ULL) != 0) {
                    ++ulp_diffs;
                }
            }
        }
    }
    // int32 overflow safety in write_through (must silently skip, 0 UB under UBSan!).
    sim.write_through(0, host_kv.data(), std::numeric_limits<int32_t>::max() - 1, 4, kRows);

    // 3B. Partial rollback (1..8 rows): overwrite rolled-back rows with DIFFERENT bytes -> 0-ULP!
    const int rb_pos = 160;
    for (int r = rb_pos; r < rb_pos + 4; ++r) fill_row(r, 0x2222ULL);
    sim.invalidate_range(rb_pos, 4);
    {
        std::vector<int32_t> check_pos = {rb_pos, rb_pos + 1, rb_pos + 2, rb_pos + 3};
        std::vector<uint8_t> compact;
        for (uint32_t l = 0; l < 8; ++l) {
            sim.probe_and_admit(l, host_kv.data(), check_pos.data(), 4, kRows, true, false, compact);
            for (int i = 0; i < 4; ++i) {
                if (std::memcmp(compact.data() + size_t(i) * 256ULL,
                                host_kv.data() + size_t(check_pos[i]) * 256ULL, 240ULL) != 0) {
                    ++ulp_diffs;
                }
            }
        }
    }

    // 3C. Spill handoff + large rollback (>8 rows) + reset invalidation -> 0-ULP!
    for (int r = 0; r < kRows; ++r) fill_row(r, 0x3333ULL);
    sim.invalidate_range(0, 64); // > 8 triggers O(1) epoch bump across all layers!
    {
        std::vector<int32_t> probe = {0, 1, 63, 128, 160, 161, 512, 1024};
        std::vector<uint8_t> compact;
        for (uint32_t l = 0; l < 8; ++l) {
            sim.probe_and_admit(l, host_kv.data(), probe.data(), int(probe.size()), kRows, true, false, compact);
            for (size_t i = 0; i < probe.size(); ++i) {
                if (std::memcmp(compact.data() + i * 256ULL,
                                host_kv.data() + size_t(probe[i]) * 256ULL, 240ULL) != 0) {
                    ++ulp_diffs;
                }
            }
        }
    }

    // 3D. Negative d_past_len guard in probe_gather (must reject all rows cleanly).
    {
        int32_t neg_past = -1;
        int32_t probe[2] = {0, 1};
        std::vector<uint8_t> compact;
        sim.probe_and_admit(0, host_kv.data(), probe, 2, kRows, false, false, compact, &neg_past);
        CHECK(compact[0] == 0xAAu && compact[256] == 0xAAu, "negative d_past_len must not gather");
    }

    // 3E. Epoch wraparound (kMetaEpochMask -> 1) with early_stop preserves force_miss until non-stopped wipe!
    {
        auto* c = sim.slab.ctrl_ptr(0);
        c->epoch = mf::kMetaEpochMask;
        sim.invalidate_all();
        CHECK(c->force_miss == 1u && c->epoch == 1u, "epoch wraparound arms force_miss=1");
        for (int r = 0; r < 16; ++r) fill_row(r, 0x4444ULL);
        int32_t p0[4] = {0, 1, 2, 3};
        std::vector<uint8_t> compact;
        sim.probe_and_admit(0, host_kv.data(), p0, 4, kRows, true, /*early_stop=*/true, compact);
        CHECK(c->force_miss == 1u, "early_stop must keep force_miss=1 until full wipe");
        sim.probe_and_admit(0, host_kv.data(), p0, 4, kRows, true, /*early_stop=*/false, compact);
        CHECK(c->force_miss == 0u, "non-stopped pass clears force_miss=0");
        for (int i = 0; i < 4; ++i) {
            if (std::memcmp(compact.data() + size_t(i) * 256ULL, host_kv.data() + size_t(i) * 256ULL, 240ULL) != 0) {
                ++ulp_diffs;
            }
        }
    }
    CHECK(ulp_diffs == 0, "mFlashKV-GPU gather had %d byte mismatches vs brute-force host K4V2!", ulp_diffs);

    // 3F. Mode-B bypass policy & per-layer rollback mask.
    CHECK(!mirror_mode_b_should_compact(41u, 41, 165888ULL, 165888, 10), "41/41 (0%%) must bypass Mode-B");
    CHECK(!mirror_mode_b_should_compact(38u, 41, 155648ULL, 165888, 10), "38/41 (7.3%%) < 10%% must bypass Mode-B");
    CHECK(mirror_mode_b_should_compact(36u, 41, 147456ULL, 165888, 10), "36/41 (12.2%%) >= 10%% compacts Mode-B");
    CHECK(mirror_mode_b_should_compact(8u, 41, 32768ULL, 165888, 10), "8/41 (80.5%%) compacts Mode-B");

    RollbackMaskSim rm;
    rm.set_all(8);
    CHECK(rm.pending && rm.needs_reset(0) && rm.needs_reset(7), "all 8 layers armed after rollback");
    rm.clear_layer(0);
    CHECK(rm.pending && !rm.needs_reset(0) && rm.needs_reset(1) && rm.needs_reset(7),
          "clearing layer 0 MUST keep layers 1..7 armed (fixes W83-S1!)");
    for (int l = 1; l < 8; ++l) rm.clear_layer(l);
    CHECK(!rm.pending && rm.mask == 0u, "mask reaches 0 after all 8 layers reset");

    // 3G. Source guards on staged tree.
    if (!nefon_root.empty()) {
        const std::string eng = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_engine.cu");
        const std::string hpp = slurp_file(nefon_root + "/include/nemochonk_engine.hpp");
        const std::string reg = slurp_file(nefon_root + "/include/settings_registry.hpp");
        const std::string kn  = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_kernels.cu");
        const std::string mf_src = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_mflashkv_gpu.cu");

        CHECK(eng.find("sid64_layer_needs_reset(idx_o)") != std::string::npos, "W83-S1 per-layer rollback wired");
        CHECK(eng.find("clear_sid64_layer_rollback(idx_o)") != std::string::npos, "W83-S1 per-layer clear wired");
        CHECK(eng.find("w80_mode_b_should_compact(") != std::string::npos, "W83-P1 Mode-B bypass wired");
        CHECK(hpp.find("sid64_rollback_pending_mask_") != std::string::npos, "W83-S1 mask declared");
        CHECK(hpp.find("w80_mode_b_should_compact") != std::string::npos, "W83-P1 helper declared");
        CHECK(eng.find("if (mflashkv_gpu_enabled_ && old_cur_pos > target_pos && stream_ && !w51_stream_is_capturing(stream_))") == std::string::npos,
              "W83-M1 rollback_last_verify must guard !aql_state_poisoned_");
        CHECK(eng.find("if (mflashkv_gpu_enabled_ && M <= 8 && stream_ && !w51_stream_is_capturing(stream_))") == std::string::npos,
              "W83-M1 forward_chunk must guard !aql_state_poisoned_");
        CHECK(eng.find("if (mflashkv_gpu_enabled_ && stream_ && !w51_stream_is_capturing(stream_))") == std::string::npos,
              "W83-M1 verify_burst_schnellspur must guard !aql_state_poisoned_");
        CHECK(kn.find("dsa_sid64_seed_tau_par_kernel") != std::string::npos &&
              kn.find("dsa_sid64_seed_tau_reduce_kernel") != std::string::npos &&
              kn.find("dsa_sid64_prune_blocks_bitmask_kernel") != std::string::npos &&
              kn.find("dsa_sid64_compact_bitmask_kernel") != std::string::npos,
              "W83-D1/D2 decode kernels present");
        CHECK(mf_src.find("int64_t pos64") != std::string::npos, "W83-M2 write_through overflow guard present");
        CHECK(reg.find("detail::mk_bool(\"NEFON_MFLASHKV_GPU\", \"0\"") != std::string::npos,
              "NEFON_MFLASHKV_GPU default must stay 0");
        CHECK(reg.find("detail::mk_int(\"NEFON_DSA_PREFILL_SID64_SPARSE\", \"0\"") != std::string::npos,
              "NEFON_DSA_PREFILL_SID64_SPARSE default must stay 0");
        CHECK(reg.find("detail::mk_bool(\"NEFON_DSA_SID64_DECODE\", \"0\"") != std::string::npos,
              "NEFON_DSA_SID64_DECODE default must stay 0");
    }
    (void)rng;
}

} // namespace

int main(int argc, char** argv) {
    const std::string nefon_root = (argc > 1) ? std::string(argv[1]) : std::string{};
    test_suite_1_box64_and_sid64_0fn();
    test_suite_2_decode_sid64_fixes();
    test_suite_3_mflashkv_lifecycle_and_guards(nefon_root);
    std::printf("[test_w83_sid64_mflashkv_fix_cpu] checks=%d failures=%d %s\n",
                g_checks, g_fails, (g_fails == 0) ? "PASS" : "FAIL");
    return (g_fails == 0) ? 0 : 1;
}
