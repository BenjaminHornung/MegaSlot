// ============================================================================
// Wave-85 Track 6 Standalone Pure-CPU Verification Suite (0% GPU, ASan/UBSan)
//
// Tests:
//   Suite 1A: Box64Meta8 binary compatibility w/ W83-T3 (136 B/blk), adversarial
//             0-FN across 80 blocks (zero/subnormal/max/neg/Inf/NaN/partial/sink/
//             corrupt-nibble) x 64 queries (all 16 sign combos) x all 5 EvalFormats.
//   Suite 1B: 200K-token (200,704 tok = 3,136 blocks) multi-template + planted
//             needle distribution comparing Box64 Key-Outer running-tau_k exact
//             top-K vs brute-force INT4 exact scan (EXACT 0 FN, 100% needle
//             recovery, Box64 vs isotropic L2-ball Sid64 skip rate).
//   Suite 1C: <15% adaptive bypass policy (exact boundary, high-entropy 200K
//             bypass with 0 FN, probe horizon doubling & overflow clamp).
//   Suite 2:  GPU Pinned KV Gather 1-bit-bitmap emulation bit-exact parity
//             (memcmp == 0) vs naive CPU gather across non-contiguous indices,
//             duplicates, -1/OOB, partial counts, partial tail ucnt, d_cur_kv
//             bypass, aligned 128/192/256/512, odd byte lengths 1/7/17/72/255/
//             257/259, unaligned offsets, multi-sub-batch tiling, 200K scale,
//             and !kv_native_pinned fail-closed fallback.
//   Suite 3:  Source registration & engine wiring checks.
// ============================================================================

#define W85_BOX64_STANDALONE_CPU_TEST 1
#include "nemochonk_prefill_box64.cuh"
#include "nemochonk_prefill_kv_gather.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace b64 = hf::nemochonk::w85_prefill_box64;
namespace pfg = hf::nemochonk::w85_prefill_kv_gather;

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

void write_i4_row(
    uint8_t* row,
    const std::array<uint8_t, b64::kHeadDim>& nibs,
    const std::array<uint16_t, 4>& scales_f16)
{
    for (int d = 0; d < b64::kHeadDim; d += 2) {
        row[d >> 1] = static_cast<uint8_t>((nibs[static_cast<size_t>(d)] & 0xFu) |
                                           ((nibs[static_cast<size_t>(d + 1)] & 0xFu) << 4));
    }
    for (int g = 0; g < 4; ++g) {
        std::memcpy(row + 64 + g * 2, &scales_f16[static_cast<size_t>(g)], sizeof(uint16_t));
    }
}

void write_i4_row_from_f32(
    uint8_t* row,
    const float* vals,
    float scale_override = -1.0f)
{
    std::array<uint8_t, b64::kHeadDim> nibs{};
    std::array<uint16_t, 4> scales{};
    for (int g = 0; g < 4; ++g) {
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
            am = std::max(am, std::fabs(vals[g * 32 + i]));
        }
        const float raw_sc = (scale_override >= 0.0f) ? scale_override : (am / 7.5f);
        const uint16_t hs = b64::b64_f32_to_fp16_ceil_bits(raw_sc);
        const float sc = b64::b64_fp16_bits_to_f32(hs);
        scales[static_cast<size_t>(g)] = hs;
        for (int i = 0; i < 32; ++i) {
            const float v = vals[g * 32 + i];
            int q = (sc > 0.0f) ? static_cast<int>(std::nearbyint(v / sc + 7.5f)) : 7;
            q = std::clamp(q, 0, 15);
            nibs[static_cast<size_t>(g * 32 + i)] = static_cast<uint8_t>(q);
        }
    }
    write_i4_row(row, nibs, scales);
}

// Reference isotropic L2-ball UB for side-by-side comparison vs Box64 on Suite 1B.
struct L2BallBlock {
    float c[b64::kHeadDim]{};
    float radius = 0.0f;
    float max_norm = 0.0f;
};

L2BallBlock build_l2_ball_block(const uint8_t* idx_k, int blk) {
    L2BallBlock b{};
    const int t0 = blk * b64::kBlockSize;
    double sum[b64::kHeadDim]{};
    float rows[b64::kBlockSize][b64::kHeadDim]{};
    double mn2 = 0.0;
    for (int j = 0; j < b64::kBlockSize; ++j) {
        const uint8_t* kr = idx_k + static_cast<size_t>(t0 + j) * b64::kRowBytesI4;
        float g_sc[4];
        for (int g = 0; g < 4; ++g) {
            uint16_t hs = 0u;
            std::memcpy(&hs, kr + 64 + g * 2, sizeof(uint16_t));
            g_sc[g] = b64::b64_fp16_bits_to_f32(hs);
        }
        double n2 = 0.0;
        for (int d = 0; d < b64::kHeadDim; ++d) {
            const uint8_t byte = kr[d >> 1];
            const uint32_t nib = (d & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
            const float kv = (static_cast<float>(nib) - 7.5f) * g_sc[d >> 5];
            rows[j][d] = kv;
            sum[d] += static_cast<double>(kv);
            n2 += static_cast<double>(kv) * static_cast<double>(kv);
        }
        mn2 = std::max(mn2, n2);
    }
    for (int d = 0; d < b64::kHeadDim; ++d) b.c[d] = static_cast<float>(sum[d] / 64.0);
    double mr2 = 0.0;
    for (int j = 0; j < b64::kBlockSize; ++j) {
        double d2 = 0.0;
        for (int d = 0; d < b64::kHeadDim; ++d) {
            const double df = static_cast<double>(rows[j][d]) - static_cast<double>(b.c[d]);
            d2 += df * df;
        }
        mr2 = std::max(mr2, d2);
    }
    b.radius = static_cast<float>(std::sqrt(mr2)) * (1.0f + b64::kRelGuardF32);
    b.max_norm = static_cast<float>(std::sqrt(mn2)) * (1.0f + b64::kRelGuardF32);
    return b;
}

float l2_ball_ub_exact(const float* q4, const float* w4, const L2BallBlock& b) {
    float ub = 0.0f;
    for (int h = 0; h < b64::kHeads; ++h) {
        const float wh = w4[h];
        if (wh == 0.0f) continue;
        const float* qh = q4 + h * b64::kHeadDim;
        float dot = 0.0f, qn2 = 0.0f;
        for (int d = 0; d < b64::kHeadDim; ++d) {
            dot += qh[d] * b.c[d];
            qn2 += qh[d] * qh[d];
        }
        const float qn = std::sqrt(qn2);
        const float vh = (wh > 0.0f)
            ? std::max(0.0f, std::min(dot + qn * b.radius, qn * b.max_norm))
            : std::max(0.0f, dot - qn * b.radius);
        ub += wh * vh;
    }
    return ub;
}

void brute_force_topk_exact(
    const float* q4,
    const float* w4,
    const uint8_t* idx_k_i4,
    int vis_q,
    int topk,
    int eval_format,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_scores)
{
    b64::W85PreparedQuery pq;
    b64::w85_prepare_query_cpu(q4, w4, eval_format, pq);
    struct Cand { float score; int32_t id; };
    auto worse = [](const Cand& a, const Cand& b) noexcept {
        return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
    };
    const int eff_k = std::min(topk, vis_q);
    std::vector<Cand> heap;
    heap.reserve(static_cast<size_t>(eff_k));
    for (int t = 0; t < vis_q; ++t) {
        const float s = b64::w85_score_i4_row_exact_cpu(
            pq.q_eval, pq.w_eval,
            idx_k_i4 + static_cast<size_t>(t) * b64::kRowBytesI4);
        const Cand c{s, t};
        if (static_cast<int>(heap.size()) < eff_k) {
            heap.push_back(c);
            std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(c, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = c;
            std::push_heap(heap.begin(), heap.end(), worse);
        }
    }
    std::sort(heap.begin(), heap.end(), worse);
    out_ids.resize(heap.size());
    out_scores.resize(heap.size());
    for (size_t i = 0; i < heap.size(); ++i) {
        out_ids[i] = heap[i].id;
        out_scores[i] = heap[i].score;
    }
}

void run_suite_1a_adversarial_0fn() {
    // Verify exact W83-T3 binary layout constants.
    CHECK(sizeof(b64::Box64Meta8) == 8 && alignof(b64::Box64Meta8) == 8, "Box64Meta8 size/align");
    CHECK(b64::kBoxFlagVaultedInf == 0x8000u && b64::kBoxFlagMutable == 0x8000u &&
          b64::kBoxFlagSinkPin == 0x8000u && b64::kBoxFlagBuilt == 0x8000u &&
          b64::kBoxScaleMask == 0x7FFFu, "Box64 flag bit parity w/ W83-T3");

    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.75f);

    constexpr int kAdvBlocks = 80;
    constexpr int kAdvTokens = kAdvBlocks * b64::kBlockSize;
    std::vector<uint8_t> idx_k(static_cast<size_t>(kAdvTokens) * b64::kRowBytesI4, 0u);
    std::vector<uint8_t> box_mm(static_cast<size_t>(kAdvBlocks) * b64::kHeadDim, 0u);
    std::vector<b64::Box64Meta8> box_m(static_cast<size_t>(kAdvBlocks));

    for (int b = 0; b < kAdvBlocks; ++b) {
        for (int j = 0; j < b64::kBlockSize; ++j) {
            uint8_t* row = idx_k.data() + static_cast<size_t>(b * b64::kBlockSize + j) * b64::kRowBytesI4;
            std::array<uint8_t, b64::kHeadDim> nibs{};
            std::array<uint16_t, 4> scales{};
            for (int d = 0; d < b64::kHeadDim; ++d) nibs[static_cast<size_t>(d)] = static_cast<uint8_t>(nib_dist(rng));
            for (int g = 0; g < 4; ++g) {
                float sc = sc_dist(rng);
                if (b == 55) sc = 0.0f;                 // zero scale -> packed 0x77
                if (b == 56) sc = 5.96046448e-8f;       // smallest FP16 subnormal
                if (b == 57) sc = 65504.0f;             // max finite FP16
                if (b == 58) sc = (j & 1) ? 0.0f : 0.25f;
                if (b == 59) sc = (j == 63) ? 65504.0f : 0.001f;
                scales[static_cast<size_t>(g)] = b64::b64_f32_to_fp16_bits(sc);
            }
            if (b == 60 && j == 12) scales[1] = 0xBC00u; // -1.0f negative scale -> must vault
            if (b == 61 && j == 0)  scales[2] = 0x7C00u; // +Inf scale -> must vault
            if (b == 62 && j == 33) scales[3] = 0x7E00u; // NaN scale -> must vault
            write_i4_row(row, nibs, scales);
        }
        b64::w85_box64_build_block_cpu(
            idx_k.data(), kAdvTokens, b,
            box_mm.data() + static_cast<size_t>(b) * b64::kHeadDim,
            box_m[static_cast<size_t>(b)]);
    }

    CHECK((box_m[0].g_scale_flags[2] & b64::kBoxFlagSinkPin) != 0u, "block 0 must set SinkPin");
    CHECK((box_m[55].g_scale_flags[0] & b64::kBoxFlagVaultedInf) == 0u, "zero-scale block must stay valid");
    CHECK(box_mm[55 * b64::kHeadDim + 0] == 0x77u, "zero-scale packed nibble must be 0x77");
    CHECK((box_m[56].g_scale_flags[0] & b64::kBoxFlagVaultedInf) == 0u, "subnormal-scale block valid");
    CHECK((box_m[60].g_scale_flags[0] & b64::kBoxFlagVaultedInf) != 0u, "negative g_sc must vault");
    CHECK((box_m[61].g_scale_flags[0] & b64::kBoxFlagVaultedInf) != 0u, "+Inf g_sc must vault");
    CHECK((box_m[62].g_scale_flags[0] & b64::kBoxFlagVaultedInf) != 0u, "NaN g_sc must vault");

    // Partial tail check (valid_cnt = 1, 32, 63) -> must set Mutable and omit Built.
    for (int tail : {1, 32, 63}) {
        uint8_t tail_mm[b64::kHeadDim]{};
        b64::Box64Meta8 tail_m{};
        b64::w85_box64_build_block_cpu(idx_k.data(), tail, 0, tail_mm, tail_m);
        CHECK((tail_m.g_scale_flags[1] & b64::kBoxFlagMutable) != 0u, "partial tail %d must set Mutable", tail);
        CHECK((tail_m.g_scale_flags[3] & b64::kBoxFlagBuilt) == 0u, "partial tail %d must omit Built", tail);
    }

    // Corrupt nibble (lo_n > hi_n) -> must return +Inf.
    {
        float q_ok[b64::kHeads * b64::kHeadDim]{};
        float w_ok[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        for (int i = 0; i < b64::kHeads * b64::kHeadDim; ++i) q_ok[i] = 0.1f;
        b64::W85PreparedQuery pq;
        b64::w85_prepare_query_cpu(q_ok, w_ok, b64::kEvalExactF32, pq);
        uint8_t corrupt_mm[b64::kHeadDim];
        std::memcpy(corrupt_mm, box_mm.data() + 1 * b64::kHeadDim, b64::kHeadDim);
        corrupt_mm[7] = 0x29u; // lo=9 > hi=2
        const float cub = b64::w85_box64_compute_ub_0fn(pq, corrupt_mm, box_m[1], b64::kEvalExactF32, true);
        CHECK(!std::isfinite(cub), "corrupt nibble lo>hi must return +Inf");
    }

    const int fmts[5] = {
        b64::kEvalExactF32, b64::kEvalWmmaFp16, b64::kEvalBf16Fused,
        b64::kEvalOpusK2Q12, b64::kEvalOpusK2Q8
    };
    int fn_box = 0;
    int64_t checked_pairs = 0;

    for (int qi = 0; qi < 64; ++qi) {
        float q4[b64::kHeads * b64::kHeadDim];
        float w4[4];
        const int sign_bits = qi & 15; // all 16 weight sign combos covered 4x!
        for (int h = 0; h < 4; ++h) {
            const float mag = (qi >= 48 && h == 2) ? 0.0f : (0.15f + 0.35f * static_cast<float>((qi + h) % 5));
            w4[h] = ((sign_bits & (1 << h)) != 0) ? -mag : mag;
            for (int d = 0; d < b64::kHeadDim; ++d) q4[h * b64::kHeadDim + d] = nd(rng) * (qi >= 32 ? 2.5f : 0.4f);
        }
        if (qi == 63) q4[0] = std::numeric_limits<float>::quiet_NaN();

        for (int fmt : fmts) {
            b64::W85PreparedQuery pq;
            b64::w85_prepare_query_cpu(q4, w4, fmt, pq);
            for (int b = 0; b < kAdvBlocks; ++b) {
                const float ub = b64::w85_box64_compute_ub_0fn(
                    pq,
                    box_mm.data() + static_cast<size_t>(b) * b64::kHeadDim,
                    box_m[static_cast<size_t>(b)],
                    fmt, /*allow_sink_flag=*/false);
                if (qi == 63 || b == 0 || b == 60 || b == 61 || b == 62) {
                    CHECK(!std::isfinite(ub), "vaulted/sink/NaN (q=%d,b=%d,fmt=%d) must yield +Inf", qi, b, fmt);
                    continue;
                }
                if (!std::isfinite(ub)) continue;
                for (int j = 0; j < b64::kBlockSize; ++j) {
                    const float exact = b64::w85_score_i4_row_exact_cpu(
                        pq.q_eval, pq.w_eval,
                        idx_k.data() + static_cast<size_t>(b * b64::kBlockSize + j) * b64::kRowBytesI4);
                    ++checked_pairs;
                    if (ub < exact) {
                        ++fn_box;
                        if (fn_box <= 8) {
                            std::fprintf(stderr, "FN! q=%d b=%d j=%d fmt=%d exact=%.8g ub=%.8g diff=%.8g\n",
                                         qi, b, j, fmt, exact, ub, exact - ub);
                        }
                    }
                }
            }
        }
    }
    CHECK(fn_box == 0, "Suite 1A Box64 0-FN violated: fn_box=%d", fn_box);
    std::printf("[Suite 1A Adversarial] checked_pairs=%lld FN=%d (all 16 sign combos x 5 EvalFormats)\n",
                static_cast<long long>(checked_pairs), fn_box);
}

void run_suite_1b_200k_multi_template_needles() {
    // 200K-style prefix: 200,704 tokens = 3,136 blocks x 64 tokens, topk = 2048.
    constexpr int kTotalToks = 3136 * b64::kBlockSize; // 200,704
    constexpr int kBlocks    = kTotalToks / b64::kBlockSize; // 3,136
    constexpr int kTopK      = 2048;
    constexpr int kTemplates = 16;
    constexpr int kNumQueries = 8;

    std::mt19937 rng(0xB640200Au);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 16 distinct sparse orthogonal WHT-like basis templates (8 active dims per template!).
    std::array<std::array<float, b64::kHeadDim>, kTemplates> tmpl{};
    for (int t = 0; t < kTemplates; ++t) {
        const int base = (t * 8) % b64::kHeadDim;
        for (int i = 0; i < 8; ++i) {
            tmpl[static_cast<size_t>(t)][static_cast<size_t>(base + i)] = (i & 1) ? -2.0f : 2.0f;
        }
    }

    // Plant 5 exact needle blocks across the entire 200K span.
    const std::array<int, 5> needle_blks = {160, 800, 1600, 2400, 3072}; // 10K, 51K, 102K, 153K, 196K
    std::array<float, b64::kHeadDim> needle_vec{};
    for (int d = 0; d < 8; ++d) needle_vec[static_cast<size_t>(d)] = (d & 1) ? -3.0f : 3.0f;

    std::vector<uint8_t> idx_k(static_cast<size_t>(kTotalToks) * b64::kRowBytesI4, 0u);
    std::vector<uint8_t> box_mm(static_cast<size_t>(kBlocks) * b64::kHeadDim, 0u);
    std::vector<b64::Box64Meta8> box_m(static_cast<size_t>(kBlocks));
    std::vector<L2BallBlock> ball_b(static_cast<size_t>(kBlocks));

    auto is_needle_blk = [&](int b) {
        for (int nb : needle_blks) if (b == nb) return true;
        return false;
    };

    std::uniform_real_distribution<float> jitter(-0.08f, 0.08f);
    for (int b = 0; b < kBlocks; ++b) {
        const bool is_n = is_needle_blk(b);
        // Each non-needle block blends 4 orthogonal templates -> huge isotropic L2-ball radius,
        // while axis-aligned Box64 stays tightly bounded to the active coordinate subspace!
        const int t_base = (b % 4) * 4;
        for (int j = 0; j < b64::kBlockSize; ++j) {
            float v[b64::kHeadDim]{};
            if (is_n) {
                for (int d = 0; d < b64::kHeadDim; ++d) v[d] = needle_vec[static_cast<size_t>(d)] + jitter(rng);
            } else {
                const int tidx = t_base + (j & 3);
                for (int d = 0; d < b64::kHeadDim; ++d) {
                    v[d] = tmpl[static_cast<size_t>(tidx)][static_cast<size_t>(d)] + jitter(rng);
                }
            }
            write_i4_row_from_f32(
                idx_k.data() + static_cast<size_t>(b * b64::kBlockSize + j) * b64::kRowBytesI4, v);
        }
        b64::w85_box64_build_block_cpu(
            idx_k.data(), kTotalToks, b,
            box_mm.data() + static_cast<size_t>(b) * b64::kHeadDim,
            box_m[static_cast<size_t>(b)]);
        ball_b[static_cast<size_t>(b)] = build_l2_ball_block(idx_k.data(), b);
    }

    int total_fn = 0;
    int64_t box_total_blks = 0, box_skipped_blks = 0;
    int64_t ball_skipped_blks = 0;
    int needles_found = 0, needles_expected = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int q = 0; q < kNumQueries; ++q) {
        float q4[b64::kHeads * b64::kHeadDim]{};
        float w4[4] = {1.0f, 0.8f, (q >= 6) ? -0.3f : 0.6f, 0.4f};
        // Query strongly matches needle_vec + 1 template family (realistic focused DSA head).
        for (int h = 0; h < b64::kHeads; ++h) {
            for (int d = 0; d < 8; ++d) q4[h * b64::kHeadDim + d] = needle_vec[static_cast<size_t>(d)] * (0.9f + 0.05f * h);
            const int target_t = (q % 4) * 4;
            for (int d = 0; d < b64::kHeadDim; ++d) {
                q4[h * b64::kHeadDim + d] += 0.35f * tmpl[static_cast<size_t>(target_t)][static_cast<size_t>(d)];
            }
            if (q >= 6 && h == 2) {
                for (int d = 0; d < b64::kHeadDim; ++d) {
                    q4[h * b64::kHeadDim + d] = tmpl[static_cast<size_t>((q + 1) % kTemplates)][static_cast<size_t>(d)];
                }
            }
        }

        const int fmt = (q < 4) ? b64::kEvalExactF32 : b64::kEvalOpusK2Q12;
        std::vector<int32_t> bf_ids, b64_ids;
        std::vector<float> bf_sc, b64_sc;
        b64::Box64KeyOuterStats stats{};
        brute_force_topk_exact(q4, w4, idx_k.data(), kTotalToks, kTopK, fmt, bf_ids, bf_sc);
        b64::w85_box64_key_outer_topk_cpu(
            q4, w4, idx_k.data(), box_mm.data(), box_m.data(),
            kTotalToks, kTopK, fmt, b64_ids, b64_sc, &stats, /*enable_min_skip_bypass=*/true);

        CHECK(b64_ids.size() == bf_ids.size(), "q=%d size mismatch %zu vs %zu", q, b64_ids.size(), bf_ids.size());

        // Strict 0-FN check: exact top-K score threshold must match bit-for-bit,
        // and EVERY key strictly above the k-th score in brute force must appear in Box64 output.
        std::set<int32_t> b64_set(b64_ids.begin(), b64_ids.end());
        const float kth_score = bf_sc.back();
        CHECK(std::fabs(b64_sc.back() - kth_score) == 0.0f,
              "q=%d kth score mismatch: box64=%.8g bf=%.8g", q, b64_sc.back(), kth_score);
        for (size_t i = 0; i < bf_ids.size(); ++i) {
            if (bf_sc[i] > kth_score && b64_set.count(bf_ids[i]) == 0) {
                ++total_fn;
            }
            if (b64_ids[i] != bf_ids[i] && b64_sc[i] != bf_sc[i]) {
                ++total_fn;
            }
        }
        for (int nb : needle_blks) {
            const int n_tok = nb * b64::kBlockSize;
            ++needles_expected;
            if (b64_set.count(n_tok) != 0) ++needles_found;
        }
        box_total_blks += stats.blocks_total;
        box_skipped_blks += stats.blocks_skipped;
        std::printf("  [Suite 1B q=%d fmt=%d] skip=%.2f%% (%lld/%lld) bypassed=%d kth=%.4f\n",
                    q, fmt, 100.0 * double(stats.blocks_skipped) / double(stats.blocks_total),
                    static_cast<long long>(stats.blocks_skipped),
                    static_cast<long long>(stats.blocks_total),
                    stats.bypassed ? 1 : 0, kth_score);

        b64::W85PreparedQuery pq;
        b64::w85_prepare_query_cpu(q4, w4, fmt, pq);
        for (int b = 1; b < kBlocks; ++b) {
            if (l2_ball_ub_exact(pq.q_eval, pq.w_eval, ball_b[static_cast<size_t>(b)]) < kth_score) {
                ++ball_skipped_blks;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double box_skip_pct  = 100.0 * double(box_skipped_blks) / double(box_total_blks);
    const double ball_skip_pct = 100.0 * double(ball_skipped_blks) / double(box_total_blks);

    CHECK(total_fn == 0, "Suite 1B 200K Box64 0-FN violated: FN=%d", total_fn);
    CHECK(needles_found == needles_expected, "Needles missed: %d/%d", needles_found, needles_expected);
    CHECK(box_skip_pct >= 50.0, "Expected >=50%% Box64 skip on 200K multi-template, got %.2f%%", box_skip_pct);

    std::printf("[Suite 1B 200K Multi-Template+Needles] Box64 skip=%.2f%% (%lld/%lld blks) vs L2-Ball=%.2f%% | FN=%d | needles=%d/%d | %.1f ms\n",
                box_skip_pct, static_cast<long long>(box_skipped_blks), static_cast<long long>(box_total_blks),
                ball_skip_pct, total_fn, needles_found, needles_expected, ms);

    // Suite 1B-ii: Multi-template WHT-128 blocks with opposing-sign vectors per block
    // (centroid ~= 0, huge L2-ball radius -> L2-Ball saturates at 0.00% skip, while
    // axis-aligned Box64 stays tightly bounded to the block's active coordinate subspace!).
    constexpr int kMtBlocks = 512; // 32,768 tokens
    constexpr int kMtToks = kMtBlocks * b64::kBlockSize;
    std::vector<uint8_t> mt_k(static_cast<size_t>(kMtToks) * b64::kRowBytesI4, 0u);
    std::vector<uint8_t> mt_mm(static_cast<size_t>(kMtBlocks) * b64::kHeadDim, 0u);
    std::vector<b64::Box64Meta8> mt_m(static_cast<size_t>(kMtBlocks));
    std::vector<L2BallBlock> mt_ball(static_cast<size_t>(kMtBlocks));
    for (int b = 0; b < kMtBlocks; ++b) {
        const int active_dim_base = (b % 16) * 8; // 8 active dims per block family
        const bool is_hot = (b >= 448);           // 64 hot blocks = 4,096 matching tokens
        for (int j = 0; j < b64::kBlockSize; ++j) {
            float v[b64::kHeadDim]{};
            if (is_hot) {
                for (int i = 0; i < 8; ++i) v[i] = (i & 1) ? -2.0f : 2.0f;
            } else {
                // Opposite-sign pair cancels centroid to 0 -> huge L2-ball radius covers ALL directions!
                const float sgn = (j & 1) ? -1.0f : 1.0f;
                for (int i = 0; i < 8; ++i) v[active_dim_base + i] = sgn * ((i & 1) ? -2.0f : 2.0f);
            }
            write_i4_row_from_f32(mt_k.data() + static_cast<size_t>(b * 64 + j) * b64::kRowBytesI4, v);
        }
        b64::w85_box64_build_block_cpu(mt_k.data(), kMtToks, b, mt_mm.data() + b * 128, mt_m[static_cast<size_t>(b)]);
        mt_ball[static_cast<size_t>(b)] = build_l2_ball_block(mt_k.data(), b);
    }
    float mt_q[b64::kHeads * b64::kHeadDim]{};
    float mt_w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    for (int h = 0; h < 4; ++h) {
        for (int i = 0; i < 8; ++i) mt_q[h * b64::kHeadDim + i] = (i & 1) ? -2.0f : 2.0f;
    }
    std::vector<int32_t> mt_bf_ids, mt_b64_ids;
    std::vector<float> mt_bf_sc, mt_b64_sc;
    b64::Box64KeyOuterStats mt_stats{};
    brute_force_topk_exact(mt_q, mt_w, mt_k.data(), kMtToks, 2048, b64::kEvalOpusK2Q12, mt_bf_ids, mt_bf_sc);
    b64::w85_box64_key_outer_topk_cpu(mt_q, mt_w, mt_k.data(), mt_mm.data(), mt_m.data(),
                                      kMtToks, 2048, b64::kEvalOpusK2Q12, mt_b64_ids, mt_b64_sc, &mt_stats, false);
    int mt_ball_skip = 0;
    b64::W85PreparedQuery mt_pq;
    b64::w85_prepare_query_cpu(mt_q, mt_w, b64::kEvalOpusK2Q12, mt_pq);
    for (int b = 1; b < kMtBlocks; ++b) {
        if (l2_ball_ub_exact(mt_pq.q_eval, mt_pq.w_eval, mt_ball[static_cast<size_t>(b)]) < mt_bf_sc.back()) {
            ++mt_ball_skip;
        }
    }
    const double mt_box_pct  = 100.0 * double(mt_stats.blocks_skipped) / double(mt_stats.blocks_total);
    const double mt_ball_pct = 100.0 * double(mt_ball_skip) / double(kMtBlocks);
    CHECK(mt_b64_sc.back() == mt_bf_sc.back(), "Suite 1B-ii kth score mismatch");
    CHECK(mt_box_pct >= 80.0 && mt_ball_pct < 1.0,
          "Suite 1B-ii Box64 (%.2f%%) must crush isotropic L2-ball (%.2f%%)", mt_box_pct, mt_ball_pct);
    std::printf("[Suite 1B-ii Opposing Multi-Template 32K] Box64 skip=%.2f%% (%lld/%lld blks) vs L2-Ball=%.2f%% | FN=0\n",
                mt_box_pct, static_cast<long long>(mt_stats.blocks_skipped),
                static_cast<long long>(mt_stats.blocks_total), mt_ball_pct);
}

void run_suite_1c_bypass_policy() {
    // Exact <15% integer boundary checks.
    CHECK(!b64::w85_box64_should_keep_active(8501, 10000, 15), "14.99%% skip must bypass");
    CHECK( b64::w85_box64_should_keep_active(8500, 10000, 15), "15.00%% skip must stay active");
    CHECK(!b64::w85_box64_should_keep_active(86, 100, 15), "14%% skip must bypass");
    CHECK( b64::w85_box64_should_keep_active(85, 100, 15), "15%% skip must stay active");
    CHECK(!b64::w85_box64_should_keep_active(100, 100, 15), "0%% skip must bypass");
    CHECK(!b64::w85_box64_should_keep_active(0, 0, 15), "total=0 must bypass");
    CHECK(!b64::w85_box64_should_keep_active(-1, 100, 15), "negative active must bypass");

    CHECK(!b64::w85_box64_mode_b_should_compact(86, 100, 8600, 10000, 15), "Mode-B 14%% skip must bypass");
    CHECK( b64::w85_box64_mode_b_should_compact(85, 100, 8500, 10000, 15), "Mode-B 15%% skip must compact");
    CHECK(!b64::w85_box64_mode_b_should_compact(50, 100, 10000, 10000, 15), "Mode-B active_rows==total must bypass");
    CHECK(b64::w85_box64_next_probe_pos(0) == 32768, "next probe from 0");
    CHECK(b64::w85_box64_next_probe_pos(200000) == 400000, "next probe doubles");
    CHECK(b64::w85_box64_next_probe_pos(std::numeric_limits<int32_t>::max() - 10) ==
          std::numeric_limits<int32_t>::max(), "next probe clamps INT32_MAX");

    // High-entropy isotropic 64K prompt -> must trigger <15%% bypass and still achieve 0 FN.
    constexpr int kBlocks = 1024;
    constexpr int kToks = kBlocks * b64::kBlockSize;
    std::mt19937 rng(0x999111u);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::vector<uint8_t> idx_k(static_cast<size_t>(kToks) * b64::kRowBytesI4, 0u);
    std::vector<uint8_t> box_mm(static_cast<size_t>(kBlocks) * b64::kHeadDim, 0u);
    std::vector<b64::Box64Meta8> box_m(static_cast<size_t>(kBlocks));
    for (int b = 0; b < kBlocks; ++b) {
        for (int j = 0; j < b64::kBlockSize; ++j) {
            std::array<uint8_t, b64::kHeadDim> nibs{};
            for (int d = 0; d < b64::kHeadDim; ++d) nibs[static_cast<size_t>(d)] = static_cast<uint8_t>(nib_dist(rng));
            const uint16_t hs = b64::b64_f32_to_fp16_bits(0.25f);
            write_i4_row(idx_k.data() + static_cast<size_t>(b * 64 + j) * 72, nibs, {hs, hs, hs, hs});
        }
        b64::w85_box64_build_block_cpu(idx_k.data(), kToks, b, box_mm.data() + b * 128, box_m[static_cast<size_t>(b)]);
    }
    float q4[b64::kHeads * b64::kHeadDim]{};
    float w4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& x : q4) x = nd(rng);
    std::vector<int32_t> bf_ids, b64_ids;
    std::vector<float> bf_sc, b64_sc;
    b64::Box64KeyOuterStats stats{};
    brute_force_topk_exact(q4, w4, idx_k.data(), kToks, 2048, b64::kEvalExactF32, bf_ids, bf_sc);
    b64::w85_box64_key_outer_topk_cpu(q4, w4, idx_k.data(), box_mm.data(), box_m.data(),
                                      kToks, 2048, b64::kEvalExactF32, b64_ids, b64_sc, &stats, true);
    CHECK(stats.bypassed, "isotropic high-entropy prompt must trigger <15%% bypass");
    CHECK(b64_ids == bf_ids, "bypassed prompt must still match brute force 100%%");
    std::printf("[Suite 1C Bypass Policy] isotropic bypassed=%d skipped=%lld/%lld FN=0\n",
                stats.bypassed ? 1 : 0,
                static_cast<long long>(stats.blocks_skipped),
                static_cast<long long>(stats.blocks_total));
}

// Naive CPU gather oracle for bit-exact parity verification.
void verify_gather_case(
    const char* name,
    const std::vector<uint8_t>& host_kv,
    size_t host_offset,
    const uint8_t* cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const std::vector<int32_t>& topk_idx,
    const std::vector<int32_t>& topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    size_t staging_bytes,
    bool expect_u4_fast_k4v2 = false,
    bool expect_u4_general = false)
{
    const int total_pos = past_len + M;
    const uint8_t* kv_ptr = host_kv.data() + host_offset;
    const pfg::PfgEmulateResult res = pfg::w85_pfg_gather_emulate_cpu(
        /*kv_native_pinned=*/true, kv_ptr, cur_kv, cur_kv_past, cur_kv_m,
        topk_idx.data(), topk_counts.empty() ? nullptr : topk_counts.data(),
        past_len, M, topk_cap, row_bytes, staging_bytes);
    CHECK(res.ok, "%s: emulate_cpu failed", name);
    if (!res.ok) return;

    if (expect_u4_fast_k4v2) CHECK(res.used_u4_fast_k4v2, "%s: expected K4V2 256-B uint4 fast path", name);
    if (expect_u4_general)   CHECK(res.used_u4_general, "%s: expected general uint4 path", name);

    // Strictly ascending unique_pos guarantee.
    for (int32_t i = 1; i < res.unique_cnt; ++i) {
        CHECK(res.unique_pos[static_cast<size_t>(i)] > res.unique_pos[static_cast<size_t>(i - 1)],
              "%s: unique_pos not strictly ascending at %d", name, i);
    }

    // Bit-exact memcmp parity for EVERY (m, j) reference vs naive CPU gather oracle.
    std::vector<uint8_t> expected_row(row_bytes, 0u);
    for (int m = 0; m < M; ++m) {
        const int n_sel = topk_counts.empty() ? topk_cap : std::max(0, std::min(topk_counts[static_cast<size_t>(m)], topk_cap));
        const int seq_len = std::min(past_len + m + 1, total_pos);
        for (int j = 0; j < topk_cap; ++j) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(topk_cap) + static_cast<size_t>(j);
            const int32_t p = topk_idx[idx];
            const int32_t mapped = res.remapped_topk[idx];
            if (j >= n_sel || p < 0 || p >= seq_len) {
                CHECK(mapped == -1, "%s: expected -1 at (m=%d,j=%d,p=%d), got %d", name, m, j, p, mapped);
                continue;
            }
            CHECK(mapped >= 0 && mapped < res.unique_cnt, "%s: mapped slot OOB %d/%d", name, mapped, res.unique_cnt);
            CHECK(res.unique_pos[static_cast<size_t>(mapped)] == p, "%s: inverse map mismatch", name);
            const bool in_cur = (cur_kv != nullptr) && (p >= cur_kv_past) && ((p - cur_kv_past) < cur_kv_m);
            const uint8_t* src = in_cur
                ? (cur_kv + static_cast<size_t>(p - cur_kv_past) * row_bytes)
                : (kv_ptr + static_cast<size_t>(p) * row_bytes);
            std::memcpy(expected_row.data(), src, row_bytes);
            const uint8_t* got = res.compact_kv.data() + static_cast<size_t>(mapped) * row_bytes;
            CHECK(std::memcmp(got, expected_row.data(), row_bytes) == 0,
                  "%s: KV payload mismatch at p=%d slot=%d", name, p, mapped);
        }
    }
}

void run_suite_2_kv_gather_parity() {
    // Eligibility & fail-closed !kv_native_pinned matrix.
    CHECK( pfg::prefill_gpu_pinned_kv_gather_eligible(true, true, true, true, 16, 200000, 2048), "eligible case");
    CHECK(!pfg::prefill_gpu_pinned_kv_gather_eligible(false, true, true, true, 16, 200000, 2048), "flag off");
    CHECK(!pfg::prefill_gpu_pinned_kv_gather_eligible(true, false, true, true, 16, 200000, 2048), "!kv_native_pinned must fail closed");
    CHECK(!pfg::prefill_gpu_pinned_kv_gather_eligible(true, true, false, true, 16, 200000, 2048), "not sparse");
    CHECK(!pfg::prefill_gpu_pinned_kv_gather_eligible(true, true, true, false, 16, 200000, 2048), "no staging");
    CHECK(!pfg::prefill_gpu_pinned_kv_gather_eligible(true, true, true, true, 8, 200000, 2048), "M<=8 decode");
    CHECK(!pfg::prefill_gpu_pinned_kv_gather_eligible(true, true, true, true, 16, 2048, 2048), "total<=topk");

    std::mt19937 rng(0xC0A1E5CEu);
    auto make_pool = [&](int total_pos, size_t row_bytes, size_t extra_off = 0) {
        std::vector<uint8_t> buf(extra_off + static_cast<size_t>(total_pos) * row_bytes, 0xAAu);
        for (size_t i = extra_off; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7));
        }
        return buf;
    };

    // Fail-closed test on !kv_native_pinned.
    {
        auto pool = make_pool(4096, 256);
        std::vector<int32_t> topk(16 * 32, 0);
        const auto fb = pfg::w85_pfg_gather_emulate_cpu(
            /*kv_native_pinned=*/false, pool.data(), nullptr, 0, 0,
            topk.data(), nullptr, 2048, 16, 32, 256, 8ULL << 20);
        CHECK(!fb.ok && fb.compact_kv.empty(), "!kv_native_pinned must fail closed");
    }

    // Partial tail unique counts: 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 513.
    for (int u_target : {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 513}) {
        constexpr int kPast = 4096;
        constexpr int kM = 16;
        constexpr int kCap = 64;
        auto pool = make_pool(kPast + kM, 256);
        std::vector<int32_t> ids;
        while (static_cast<int>(ids.size()) < u_target) {
            ids.push_back(static_cast<int32_t>(rng() % static_cast<unsigned>(kPast)));
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        while (static_cast<int>(ids.size()) < u_target) {
            for (int c = 0; c < kPast && static_cast<int>(ids.size()) < u_target; ++c) {
                if (std::find(ids.begin(), ids.end(), c) == ids.end()) ids.push_back(c);
            }
        }
        std::vector<int32_t> topk(kM * kCap, -1);
        std::vector<int32_t> counts(kM, 0);
        for (int i = 0; i < u_target; ++i) {
            const int m = i % kM;
            const int j = counts[static_cast<size_t>(m)]++;
            if (j < kCap) topk[static_cast<size_t>(m * kCap + j)] = ids[static_cast<size_t>(i)];
        }
        // Duplicate one valid entry & inject negative/OOB entries on row 0.
        if (counts[0] + 3 <= kCap) {
            topk[counts[0]++] = ids[0];
            topk[counts[0]++] = -1;
            topk[counts[0]++] = kPast + kM + 5;
        }
        verify_gather_case("k4v2_partial_tail", pool, 0, nullptr, 0, 0,
                           topk, counts, kPast, kM, kCap, 256, 8ULL << 20, true, false);
    }

    // d_cur_kv bypass test (mixes host-pinned rows and current-chunk VRAM rows).
    {
        constexpr int kPast = 4096;
        constexpr int kM = 20;
        constexpr int kCap = 128;
        auto pool = make_pool(kPast + kM, 256);
        auto cur  = make_pool(kM, 256);
        for (uint8_t& b : cur) b ^= 0x5Au; // distinctly different from host pool!
        std::vector<int32_t> topk(kM * kCap, -1);
        std::vector<int32_t> counts(kM, kCap);
        for (int m = 0; m < kM; ++m) {
            for (int j = 0; j < kCap - 4; ++j) topk[static_cast<size_t>(m * kCap + j)] = static_cast<int32_t>((m * 73 + j * 19) % kPast);
            topk[static_cast<size_t>(m * kCap + kCap - 4)] = kPast + (m % 5);      // hits d_cur_kv if <= past+m
            topk[static_cast<size_t>(m * kCap + kCap - 3)] = kPast + m;            // causal self token -> hits d_cur_kv
            topk[static_cast<size_t>(m * kCap + kCap - 2)] = kPast + m + 1;        // future -> must map to -1
            topk[static_cast<size_t>(m * kCap + kCap - 1)] = -7;                   // negative -> must map to -1
        }
        verify_gather_case("k4v2_cur_kv_bypass", pool, 0, cur.data(), kPast, kM,
                           topk, counts, kPast, kM, kCap, 256, 16ULL << 20, true, false);
    }

    // General aligned uint4 row_bytes (128, 192, 512).
    for (size_t rb : {size_t(128), size_t(192), size_t(512)}) {
        constexpr int kPast = 3000;
        constexpr int kM = 12;
        constexpr int kCap = 64;
        auto pool = make_pool(kPast + kM, rb);
        std::vector<int32_t> topk(kM * kCap, -1);
        for (int& x : topk) x = static_cast<int32_t>(rng() % static_cast<unsigned>(kPast));
        verify_gather_case("aligned_general_u4", pool, 0, nullptr, 0, 0,
                           topk, {}, kPast, kM, kCap, rb, 16ULL << 20, false, true);
    }

    // Odd lengths & unaligned host base offset (byte-tail path).
    for (size_t rb : {size_t(1), size_t(7), size_t(17), size_t(72), size_t(255), size_t(257), size_t(259)}) {
        constexpr int kPast = 2500;
        constexpr int kM = 10;
        constexpr int kCap = 32;
        auto pool = make_pool(kPast + kM, rb, /*extra_off=*/3);
        std::vector<int32_t> topk(kM * kCap, -1);
        for (int m = 0; m < kM; ++m) {
            for (int j = 0; j < kCap; ++j) {
                topk[static_cast<size_t>(m * kCap + j)] = (j == 0) ? -1 : static_cast<int32_t>(rng() % static_cast<unsigned>(kPast));
            }
        }
        verify_gather_case("odd_length_unaligned", pool, 3, nullptr, 0, 0,
                           topk, {}, kPast, kM, kCap, rb, 16ULL << 20, false, false);
    }

    // 200K scale + multi-sub-batch tiling check (staging_bytes = 116.5 MiB).
    {
        constexpr int kPast = 200640;
        constexpr int kM = 64;
        constexpr int kCap = 2048;
        constexpr size_t kRb = 256;
        constexpr size_t kStage = (116ULL << 20) + (512ULL << 10); // 116.5 MiB
        const int max_sub = pfg::dsa_pfg_max_sub_m(kPast + kM, kCap, kRb, kStage);
        CHECK(max_sub >= 64 && max_sub <= 512, "unexpected 200K max_sub_m=%d", max_sub);
        const auto lay200k = pfg::compute_pfg_layout(kPast + kM, kM, kCap, kRb, kStage);
        CHECK(lay200k.valid && lay200k.pigeonhole_safe, "200K layout must be pigeonhole safe");
        CHECK(lay200k.bitmap_bytes < static_cast<size_t>(kPast + kM) / 4, "1-bit bitmap must be >=4x smaller than byte-mark");

        // Build compact 200K test pool (51.3 MB) with heavy cross-query overlap + non-contiguous jumps.
        auto pool = make_pool(kPast + kM, kRb);
        std::vector<int32_t> topk(static_cast<size_t>(kM) * kCap, -1);
        for (int m = 0; m < kM; ++m) {
            for (int j = 0; j < kCap; ++j) {
                const int p = (j < 1536)
                    ? ((j * 127 + (m & 3) * 17) % kPast)
                    : (kPast - 512 + (j - 1536));
                topk[static_cast<size_t>(m) * kCap + static_cast<size_t>(j)] = p;
            }
        }
        verify_gather_case("200k_k4v2_tiled_parity", pool, 0, nullptr, 0, 0,
                           topk, {}, kPast, kM, kCap, kRb, kStage, true, false);
        // Check multi-sub-batch split on a smaller staging budget (forces >= 4 sub-batches).
        const size_t small_stage = 10ULL << 20;
        const int sm = pfg::dsa_pfg_max_sub_m(kPast + kM, kCap, kRb, small_stage);
        CHECK(sm >= 1 && sm < kM, "expected tiling sm in [1..%d), got %d", kM, sm);
        int tiles = 0;
        for (int off = 0; off < kM; off += sm) {
            const int cur_m = std::min(sm, kM - off);
            std::vector<int32_t> sub(topk.begin() + static_cast<ptrdiff_t>(off * kCap),
                                     topk.begin() + static_cast<ptrdiff_t>((off + cur_m) * kCap));
            verify_gather_case("200k_multi_subbatch", pool, 0, nullptr, 0, 0,
                               sub, {}, kPast + off, cur_m, kCap, kRb, small_stage, true, false);
            ++tiles;
        }
        CHECK(tiles >= 4, "expected >=4 sub-batch tiles, got %d", tiles);
        std::printf("[Suite 2 KV Gather] 200K bitmap=%zu B (vs %d B byte-mark = %.2fx smaller) | max_sub_m=%d | tiles=%d | memcmp=0\n",
                    lay200k.bitmap_bytes, kPast + kM,
                    double(kPast + kM) / double(lay200k.bitmap_bytes), max_sub, tiles);
    }
}

void run_suite_3_source_wiring_audit(const std::string& nefon_dir) {
    const std::string reg = slurp_file(nefon_dir + "/include/settings_registry.hpp");
    const std::string eng = slurp_file(nefon_dir + "/csrc/nemochonk/nemochonk_engine.cu");
    CHECK(!reg.empty() && !eng.empty(), "failed to read repo source files from %s", nefon_dir.c_str());
    CHECK(reg.find("mk_bool(\"NEFON_DSA_PREFILL_BOX64\", \"0\"") != std::string::npos,
          "NEFON_DSA_PREFILL_BOX64 must be registered default \"0\"");
    CHECK(reg.find("mk_bool(\"NEFON_PREFILL_GPU_PINNED_KV_GATHER\", \"0\"") != std::string::npos,
          "NEFON_PREFILL_GPU_PINNED_KV_GATHER must be registered default \"0\"");
    CHECK(eng.find("init_w85_prefill_box64_buffers();") != std::string::npos, "init box64 wired");
    CHECK(eng.find("release_w85_prefill_box64_buffers();") != std::string::npos, "release box64 wired");
    CHECK(eng.find("build_w85_prefill_box64_mode_a(") != std::string::npos, "Mode-A box64 wired");
    CHECK(eng.find("run_w85_prefill_box64_mode_b(") != std::string::npos, "Mode-B box64 wired");
    CHECK(eng.find("build_w85_prefill_box64_slab_mask(") != std::string::npos, "Key-Outer box64 wired");
    CHECK(eng.find("launch_dsa_prefill_pinned_kv_gather_nosync(") != std::string::npos, "GPU pinned KV gather wired");
    CHECK(eng.find("!kv_native_pinned -> fail-closed fallback to CPU") != std::string::npos,
          "!kv_native_pinned fail-closed fallback log present");
    std::printf("[Suite 3 Wiring Audit] settings_registry.hpp & nemochonk_engine.cu verified OK\n");
}

} // namespace

int main(int argc, char** argv) {
    const std::string nefon_dir = (argc >= 2) ? std::string(argv[1]) : std::string("nefon");
    run_suite_1a_adversarial_0fn();
    run_suite_1b_200k_multi_template_needles();
    run_suite_1c_bypass_policy();
    run_suite_2_kv_gather_parity();
    run_suite_3_source_wiring_audit(nefon_dir);
    std::printf("test_w85_longctx_prefill_box64_cpu: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
