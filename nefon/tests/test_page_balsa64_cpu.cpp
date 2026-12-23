// ============================================================================
// W3B-PageBALSA-64 CPU + ASan/UBSan Adversarial Verification Suite
// ----------------------------------------------------------------------------
// Compile & run (0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -I nefon/include nefon/tests/test_page_balsa64_cpu.cpp
//       -o /tmp/megaslot_pb64_test && /tmp/megaslot_pb64_test
// ============================================================================

#include "nemochonk_page_balsa64.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace hf::nemochonk::page_balsa64;

namespace {

int g_checks_passed = 0;
int g_failures = 0;

void fail_msg(const char* expr, int line) {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    ++g_failures;
}

#define CHECK(cond)                                    \
    do {                                               \
        if (cond) {                                    \
            ++g_checks_passed;                         \
        } else {                                       \
            fail_msg(#cond, __LINE__);                 \
        }                                              \
    } while (0)

// Exact FP64 reference Euclidean norm / distance for ball inclusion verification.
double l2_dist_f64(const float* a, const float* b) {
    double s = 0.0;
    for (int d = 0; d < kHeadDim; ++d) {
        const double df = static_cast<double>(a[d]) - static_cast<double>(b[d]);
        s += df * df;
    }
    return std::sqrt(s);
}

// Exact FP64 reference Core v6 score S(q, k) = sum_h w_h * ReLU(q_h . k).
double exact_score_f64(const float* q_mh, const float* w_m, const float* k_vec, int nh = kHeads) {
    double total = 0.0;
    for (int h = 0; h < nh; ++h) {
        const float* qh = q_mh + static_cast<size_t>(h) * kHeadDim;
        double dot = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            dot += static_cast<double>(qh[d]) * static_cast<double>(k_vec[d]);
        }
        total += static_cast<double>(w_m[h]) * std::max(0.0, dot);
    }
    return total;
}

// Encode an INT4 WHT-128 group-32 row matching dsa_idx_k_quant_store_i4_d128_kernel.
void encode_int4_row(const float* k_vec, uint8_t* dst) {
    std::memset(dst, 0, kKeyRowBytesInt4);
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(k_vec[g * 32 + i]));
        }
        const float raw_sc = (amax > 0.0f) ? (amax / 7.5f) : 0.0f;
        const uint16_t h_sc = f32_to_fp16_rn_bits(raw_sc);
        const float sc_f = fp16_bits_to_f32(h_sc);
        const float inv_sc = (amax > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        std::memcpy(dst + 64 + g * 2, &h_sc, sizeof(uint16_t));
        for (int i = 0; i < 32; ++i) {
            int u = static_cast<int>(std::floor(k_vec[g * 32 + i] * inv_sc + 8.0f));
            u = std::max(0, std::min(15, u));
            const int d = g * 32 + i;
            if ((d & 1) == 0) dst[d >> 1] = static_cast<uint8_t>(u);
            else dst[d >> 1] |= static_cast<uint8_t>(u << 4);
        }
    }
}

// Encode FP8 E4M3FN row with UE8M0 power-of-2 scale.
uint8_t encode_fp8_e4m3fn(float x) {
    if (!std::isfinite(x)) return 0x7Fu;
    const uint8_t sign = (std::signbit(x)) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    uint8_t best = 0u;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint8_t c = 0; c < 0x7Fu; ++c) {
        const float v = fp8_e4m3fn_to_f32(c);
        const float err = std::fabs(v - ax);
        if (err < best_err) {
            best_err = err;
            best = c;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

void encode_fp8_row(const float* k_vec, uint8_t* dst) {
    float amax = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) amax = std::max(amax, std::fabs(k_vec[d]));
    float sc = 1.0f;
    if (amax > 0.0f) {
        int exp = 0;
        std::frexp(amax / 448.0f, &exp);
        sc = std::ldexp(1.0f, exp);
        if (sc <= 0.0f) sc = 1e-30f;
    }
    const float inv_sc = 1.0f / sc;
    for (int d = 0; d < kHeadDim; ++d) {
        dst[d] = encode_fp8_e4m3fn(k_vec[d] * inv_sc);
    }
    std::memcpy(dst + kHeadDim, &sc, sizeof(float));
}

// 1. Struct layout, exact VRAM budgets, and env gate checks.
void test_layouts_budgets_env() {
    CHECK(sizeof(PageBalsa64Entry) == 260);
    CHECK(alignof(PageBalsa64Entry) == 4);
    CHECK(page_balsa64_num_pages(0) == 0);
    CHECK(page_balsa64_num_pages(1) == 1);
    CHECK(page_balsa64_num_pages(64) == 1);
    CHECK(page_balsa64_num_pages(65) == 2);
    CHECK(page_balsa64_num_pages(1048576) == 16384);
    CHECK(page_balsa64_num_pages(4194304) == 65536);

    const size_t b_1m = page_balsa64_vram_bytes(1048576u, 8);
    const size_t b_4m = page_balsa64_vram_bytes(4194304u, 8);
    const size_t b_8m = page_balsa64_vram_bytes(8388608u, 8);
    CHECK(b_1m == 34078720u);   // 32.50 MiB exact
    CHECK(b_4m == 136314880u);  // 130.00 MiB exact
    CHECK(b_8m == 272629760u);  // 260.00 MiB exact
    CHECK(static_cast<double>(b_1m) / (1024.0 * 1024.0) == 32.5);
    CHECK(static_cast<double>(b_4m) / (1024.0 * 1024.0) == 130.0);

    // Env gate: default 0, NEFON_ fallback, MEGASLOT_ precedence.
    hf::env::unset("NEFON_DSA_PAGE_BALSA64");
    CHECK(!page_balsa64_enabled_from_env());
    setenv("NEFON_DSA_PAGE_BALSA64", "1", 1);
    CHECK(page_balsa64_enabled_from_env());
    setenv("MEGASLOT_DSA_PAGE_BALSA64", "0", 1);
    CHECK(!page_balsa64_enabled_from_env()); // MEGASLOT_* wins!
    setenv("MEGASLOT_DSA_PAGE_BALSA64", "true", 1);
    CHECK(page_balsa64_enabled_from_env());
    hf::env::unset("NEFON_DSA_PAGE_BALSA64");

    // Exhaustive FP16 ceil check on interesting boundary values.
    const float probes[] = {
        0.0f, -0.0f, 1e-30f, 1e-10f, 5.96046448e-8f, 6.0e-8f, 1e-7f,
        6.1035156e-5f, 1.0f, 1.0005f, 3.1415927f, 65503.0f, 65504.0f,
        65504.01f, 1e6f, std::numeric_limits<float>::infinity()
    };
    for (float x : probes) {
        const uint16_t h = f32_to_fp16_ceil(x);
        const float y = fp16_bits_to_f32(h);
        CHECK(y >= x);
    }
    CHECK(f32_to_fp16_ceil(std::numeric_limits<float>::quiet_NaN()) == kFp16PosInfBits);
    std::printf("[PASS] test_layouts_budgets_env (1M=%.2f MiB, 4M=%.2f MiB)\n",
                static_cast<double>(b_1m) / 1048576.0,
                static_cast<double>(b_4m) / 1048576.0);
}

// 2. Adversarial key pages: outliers 1e3, subnormals 1e-7, NaN/Inf vaulting,
//    partial tail pages (<64), INT4/FP8/F32 parity, triangle inequality check.
void test_adversarial_pages_and_formats() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    // Build 128 diverse pages including partial tail page (17 tokens),
    // outliers 1e3, subnormals 1e-7, cancellation pairs, exact-zero page,
    // NaN/Inf vaulted pages, and radius-overflow (>65504) vaulted page.
    std::vector<float> k_f32(128 * kPageSize * kHeadDim, 0.0f);
    std::vector<int> counts(128, kPageSize);
    std::vector<bool> expect_vault(128, false);

    for (int p = 0; p < 128; ++p) {
        if (p == 127) counts[p] = 17; // partial tail page
        if (p == 126) counts[p] = 1;  // single-token page
        for (int t = 0; t < counts[p]; ++t) {
            float* dst = &k_f32[static_cast<size_t>(p * kPageSize + t) * kHeadDim];
            if (p == 0) {
                // Exact zeros
            } else if (p == 1) {
                // Subnormals / tiny 1e-7
                for (int d = 0; d < kHeadDim; ++d) dst[d] = ud(rng) * 1e-7f;
            } else if (p == 2) {
                // Massive outliers 1e3
                for (int d = 0; d < kHeadDim; ++d) dst[d] = ud(rng) * 1e3f;
                if (t == 5) dst[0] = 5e3f;
            } else if (p == 3) {
                // Extreme cancellation pairs (+1e3, -1e3)
                const float sgn = (t & 1) ? 1.0f : -1.0f;
                for (int d = 0; d < kHeadDim; ++d) dst[d] = sgn * 1e3f * ((d & 1) ? -1.0f : 1.0f);
            } else if (p == 4) {
                // NaN key => MUST vault!
                for (int d = 0; d < kHeadDim; ++d) dst[d] = nd(rng);
                if (t == 31) dst[73] = std::numeric_limits<float>::quiet_NaN();
                expect_vault[p] = true;
            } else if (p == 5) {
                // +Inf key => MUST vault!
                for (int d = 0; d < kHeadDim; ++d) dst[d] = nd(rng);
                if (t == 0) dst[127] = std::numeric_limits<float>::infinity();
                expect_vault[p] = true;
            } else if (p == 6) {
                // Radius > FP16 max (65504) => MUST vault!
                for (int d = 0; d < kHeadDim; ++d) dst[d] = (t & 1) ? 1e4f : -1e4f;
                expect_vault[p] = true;
            } else if (p == 7) {
                // Tiny subnormal 1e-20
                for (int d = 0; d < kHeadDim; ++d) dst[d] = ud(rng) * 1e-20f;
            } else {
                // Clustered realistic keys (low spread inside page)
                const float scale = (p % 10 == 0) ? 20.0f : 1.5f;
                for (int d = 0; d < kHeadDim; ++d) {
                    const float base = std::sin(static_cast<float>(p * 7 + d) * 0.13f) * scale;
                    dst[d] = base + nd(rng) * (0.25f * scale);
                }
            }
        }
    }

    int bound_violations = 0;
    int ball_violations = 0;
    int tri_violations = 0;

    // Test all 3 formats: F32, FP8, INT4.
    for (int fmt_i = 0; fmt_i < 3; ++fmt_i) {
        const KeyFormat fmt = static_cast<KeyFormat>(fmt_i);
        const size_t stride = key_row_bytes(fmt);
        std::vector<uint8_t> cache(static_cast<size_t>(128 * kPageSize) * stride, 0u);
        for (int p = 0; p < 128; ++p) {
            for (int t = 0; t < counts[p]; ++t) {
                const float* src = &k_f32[static_cast<size_t>(p * kPageSize + t) * kHeadDim];
                uint8_t* dst = &cache[static_cast<size_t>(p * kPageSize + t) * stride];
                if (fmt == KeyFormat::kF32) std::memcpy(dst, src, kKeyRowBytesF32);
                else if (fmt == KeyFormat::kFp8E4M3Fn) encode_fp8_row(src, dst);
                else encode_int4_row(src, dst);
            }
        }

        for (int p = 0; p < 128; ++p) {
            float eps_c = 0.0f, r_f32 = 0.0f;
            const PageBalsa64Entry e = build_page_balsa64_entry_cpu(
                cache.data(), fmt, p * kPageSize, counts[p], &eps_c, &r_f32);
            CHECK(page_balsa64_count(e) == counts[p]);
            if (fmt == KeyFormat::kF32 && expect_vault[p]) {
                CHECK(page_balsa64_is_vaulted(e));
                CHECK(e.radius_f16 == kFp16PosInfBits);
            }
            if (page_balsa64_is_vaulted(e)) continue;

            float c_f16[kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) c_f16[d] = fp16_bits_to_f32(e.centroid_f16[d]);
            const float r_out = fp16_bits_to_f32(e.radius_f16);
            float kv[kHeadDim];
            for (int t = 0; t < counts[p]; ++t) {
                const uint8_t* row = &cache[static_cast<size_t>(p * kPageSize + t) * stride];
                for (int d = 0; d < kHeadDim; ++d) kv[d] = decode_key_coord(row, fmt, d);
                const double true_d = l2_dist_f64(kv, c_f16);
                if (true_d > static_cast<double>(r_out)) ++ball_violations;
                if (static_cast<double>(r_out) > static_cast<double>(r_f32) + static_cast<double>(eps_c) + 0.01 * std::max(1.0, static_cast<double>(r_out)) && r_out > 1e-4f) {
                    // Direct radius must be <= triangle inequality up to FP16 ceil step (<= 2^-10 relative)
                    ++tri_violations;
                }
            }
        }

        // Score bound check with strongly mixed/negative w_h on every page.
        if (fmt == KeyFormat::kF32) {
            std::uniform_real_distribution<float> wd(-5.0f, 5.0f);
            float q[kHeads * kHeadDim];
            float w[kHeads];
            for (int qi = 0; qi < 50; ++qi) {
                const float q_scale = (qi < 5) ? 1e3f : ((qi < 10) ? 1e-7f : 1.0f);
                for (int i = 0; i < kHeads * kHeadDim; ++i) q[i] = nd(rng) * q_scale;
                for (int h = 0; h < kHeads; ++h) w[h] = wd(rng);
                if (qi % 3 == 0) {
                    // Force ALL weights negative!
                    for (int h = 0; h < kHeads; ++h) w[h] = -std::fabs(w[h]) - 0.5f;
                }
                if (qi == 11) {
                    // Deliberate catastrophic cancellation q_0 = (1e3, -1e3, ...)
                    for (int h = 0; h < kHeads; ++h) {
                        for (int d = 0; d < kHeadDim; ++d) {
                            q[h * kHeadDim + d] = (d & 1) ? 1e3f : -1e3f;
                        }
                    }
                    w[0] = 10.0f; w[1] = -9.999f; w[2] = 5.0f; w[3] = -5.0f;
                }
                for (int p = 0; p < 128; ++p) {
                    const PageBalsa64Entry e = build_page_balsa64_entry_cpu(
                        cache.data(), fmt, p * kPageSize, counts[p]);
                    const float u_pg = page_balsa64_upper_bound_f32(e, q, w, nullptr, kHeads);
                    if (expect_vault[p]) {
                        CHECK(std::isinf(u_pg) && u_pg > 0.0f);
                        continue;
                    }
                    for (int t = 0; t < counts[p]; ++t) {
                        const float* kv = &k_f32[static_cast<size_t>(p * kPageSize + t) * kHeadDim];
                        const float s_f32 = core_v6_exact_score_f32(q, w, kv, kHeads);
                        const double s_f64 = exact_score_f64(q, w, kv, kHeads);
                        if (static_cast<double>(u_pg) < static_cast<double>(s_f32) ||
                            static_cast<double>(u_pg) < s_f64) {
                            ++bound_violations;
                        }
                    }
                }
            }
        }
    }

    CHECK(ball_violations == 0);
    CHECK(tri_violations == 0);
    CHECK(bound_violations == 0);
    std::printf("[PASS] test_adversarial_pages_and_formats (ball_viol=%d, tri_viol=%d, bound_viol=%d)\n",
                ball_violations, tri_violations, bound_violations);
}

// 3. 100,000+ query-key/page adversarial 0-FN stress test with signed w_h,
//    negative-only w_h, warm-start tau_k seeding, and exact top-K recall!
void test_100k_queries_0fn_and_warmstart() {
    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-3.0f, 3.0f);

    // 48 pages = 3,072 tokens (> topk=256 and > topk=2048!).
    // Partial tail page at end: 47 * 64 + 29 = 3,037 tokens.
    constexpr int kNumPages = 48;
    constexpr int kSeqLen = 47 * 64 + 29;
    constexpr int kTopK = 256;
    std::vector<float> k_f32(static_cast<size_t>(kSeqLen) * kHeadDim);
    for (int p = 0; p < kNumPages; ++p) {
        const int p_start = p * kPageSize;
        const int cnt = std::min(kPageSize, kSeqLen - p_start);
        float center[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) center[d] = nd(rng) * 1.2f;
        const float spread = (p == 12) ? 50.0f : ((p == 33) ? 1e-6f : 0.2f);
        for (int t = 0; t < cnt; ++t) {
            float* dst = &k_f32[static_cast<size_t>(p_start + t) * kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) dst[d] = center[d] + nd(rng) * spread;
        }
    }
    const uint8_t* k_bytes = reinterpret_cast<const uint8_t*>(k_f32.data());
    std::vector<PageBalsa64Entry> pages(kNumPages);
    for (int p = 0; p < kNumPages; ++p) {
        const int p_start = p * kPageSize;
        const int cnt = std::min(kPageSize, kSeqLen - p_start);
        pages[static_cast<size_t>(p)] = build_page_balsa64_entry_cpu(
            k_bytes, KeyFormat::kF32, p_start, cnt);
    }

    // 2,500 full queries x 48 pages = 120,000 query-page evaluations (> 100,000!)
    // and 7,592,500 exact query-key score checks!
    constexpr int kQueries = 2500;
    int64_t total_qp_evals = 0;
    int64_t false_negatives = 0;
    int64_t bound_violations = 0;
    int64_t warmstart_violations = 0;
    int64_t total_pages_evaluated = 0;
    int64_t total_pages_pruned = 0;

    std::vector<float> scores(kSeqLen);
    std::vector<int32_t> order(kSeqLen);
    std::vector<int32_t> prev_topk(kTopK);
    std::vector<float> q(kHeads * kHeadDim);
    std::vector<float> w(kHeads);

    // Seed an initial prev_topk from query 0 for warm-start testing (incl. duplicates!).
    for (int i = 0; i < kTopK; ++i) prev_topk[static_cast<size_t>(i)] = (i * 7) % kSeqLen;

    for (int qi = 0; qi < kQueries; ++qi) {
        const float q_scale = (qi % 250 == 0) ? 1e3f : ((qi % 250 == 1) ? 1e-7f : 1.0f);
        // Cluster queries slightly to mimic coherent layer-to-layer warm-start overlap.
        for (int i = 0; i < kHeads * kHeadDim; ++i) q[static_cast<size_t>(i)] = nd(rng) * q_scale;
        for (int h = 0; h < kHeads; ++h) w[static_cast<size_t>(h)] = wd(rng);
        if (qi % 5 == 0) {
            // Force at least two negative weights (and every 20th ALL negative!)
            w[0] = -std::fabs(w[0]) - 0.5f;
            w[1] = -std::fabs(w[1]) - 0.5f;
            if (qi % 20 == 0) {
                w[2] = -std::fabs(w[2]) - 0.5f;
                w[3] = -std::fabs(w[3]) - 0.5f;
            }
        }
        // Inject duplicate indices into warm-start every 50 queries to prove dedup safety!
        std::vector<int32_t> ws_input = prev_topk;
        if (qi % 50 == 0) {
            for (int d = 0; d < 200; ++d) ws_input[static_cast<size_t>(d)] = ws_input[0];
        }
        // Test empty warm-start (layer 0 case: only 512 sink+local -> must stay active=0 when topk=2048).
        const CrossLayerWarmStartResult ws = compute_cross_layer_warm_start_cpu(
            k_bytes, KeyFormat::kF32, kSeqLen, q.data(), w.data(),
            ws_input.data(), static_cast<int>(ws_input.size()),
            kTopK, 128, 128, kHeads, true);

        // Compute exact scores and exact top-K.
        for (int j = 0; j < kSeqLen; ++j) {
            scores[static_cast<size_t>(j)] = core_v6_exact_score_f32(
                q.data(), w.data(), &k_f32[static_cast<size_t>(j) * kHeadDim], kHeads);
            order[static_cast<size_t>(j)] = j;
        }
        std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                          [&](int32_t a, int32_t b) {
                              if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)]) {
                                  return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
                              }
                              return a < b;
                          });
        const float tau_star = scores[static_cast<size_t>(order[kTopK - 1])];
        if (ws.active != 0 && ws.tau_init > tau_star) {
            ++warmstart_violations;
        }

        // Precompute page upper bounds and mark surviving pages.
        std::vector<uint8_t> page_kept(kNumPages, 0u);
        std::vector<float> page_ub(kNumPages, 0.0f);
        for (int p = 0; p < kNumPages; ++p) {
            const float ub = page_balsa64_upper_bound_f32(
                pages[static_cast<size_t>(p)], q.data(), w.data(), nullptr, kHeads);
            page_ub[static_cast<size_t>(p)] = ub;
            ++total_qp_evals;
            ++total_pages_evaluated;
            if (ws.active == 0 || !std::isfinite(ub) || ub >= ws.tau_init) {
                page_kept[static_cast<size_t>(p)] = 1u;
            } else {
                ++total_pages_pruned;
            }
        }

        // Verify 0 bound violations on all tokens and 0 FN on exact top-K.
        for (int j = 0; j < kSeqLen; ++j) {
            const int p = j / kPageSize;
            if (scores[static_cast<size_t>(j)] > page_ub[static_cast<size_t>(p)]) {
                ++bound_violations;
            }
        }
        for (int r = 0; r < kTopK; ++r) {
            const int j = order[static_cast<size_t>(r)];
            if (page_kept[static_cast<size_t>(j / kPageSize)] == 0u) {
                ++false_negatives;
            }
        }

        // Use current query's exact top-K as next query's warm-start seed.
        std::copy(order.begin(), order.begin() + kTopK, prev_topk.begin());
    }

    // Explicitly verify Layer-0 warm-start (empty prev_topk, topk=2048, sink+local=512 < 2048) => active=0!
    const CrossLayerWarmStartResult ws_l0 = compute_cross_layer_warm_start_cpu(
        k_bytes, KeyFormat::kF32, kSeqLen, q.data(), w.data(),
        nullptr, 0, 2048, 256, 256, kHeads, true);
    CHECK(ws_l0.active == 0);
    CHECK(std::isinf(ws_l0.tau_init) && ws_l0.tau_init < 0.0f);
    CHECK(ws_l0.unique_count == 512);

    // Explicitly verify duplicate-only prev_topk (2048 copies of token 0 + 512 sink/local < 2048) => active=0!
    std::vector<int32_t> dup_only(2048, 0);
    const CrossLayerWarmStartResult ws_dup = compute_cross_layer_warm_start_cpu(
        k_bytes, KeyFormat::kF32, kSeqLen, q.data(), w.data(),
        dup_only.data(), 2048, 2048, 256, 256, kHeads, true);
    CHECK(ws_dup.active == 0);
    CHECK(ws_dup.unique_count == 512);
    CHECK(ws_dup.dropped_dups == 2048);

    CHECK(total_qp_evals >= 100000);
    CHECK(false_negatives == 0);
    CHECK(bound_violations == 0);
    CHECK(warmstart_violations == 0);
    std::printf("[PASS] test_100k_queries_0fn_and_warmstart (qp_evals=%lld, pruned=%.2f%%, FN=%lld, bound_viol=%lld, ws_viol=%lld)\n",
                static_cast<long long>(total_qp_evals),
                100.0 * static_cast<double>(total_pages_pruned) / static_cast<double>(total_pages_evaluated),
                static_cast<long long>(false_negatives),
                static_cast<long long>(bound_violations),
                static_cast<long long>(warmstart_violations));
}

// 4. Dual-Page-BALSA prefill chunk test (M_Q = 64) with signed w_h intervals & causal mask.
void test_dual_page_balsa_prefill() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);

    constexpr int kNumPages = 64;
    constexpr int kSeqLen = 64 * 64; // 4096
    constexpr int kMQ = 64;
    constexpr int kTopK = 256;

    std::vector<float> k_f32(static_cast<size_t>(kSeqLen) * kHeadDim);
    for (int p = 0; p < kNumPages; ++p) {
        float c[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) c[d] = nd(rng) * 1.5f;
        for (int t = 0; t < kPageSize; ++t) {
            float* dst = &k_f32[static_cast<size_t>(p * kPageSize + t) * kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) dst[d] = c[d] + nd(rng) * 0.2f;
        }
    }
    const uint8_t* k_bytes = reinterpret_cast<const uint8_t*>(k_f32.data());
    std::vector<PageBalsa64Entry> pages(kNumPages);
    for (int p = 0; p < kNumPages; ++p) {
        pages[static_cast<size_t>(p)] = build_page_balsa64_entry_cpu(
            k_bytes, KeyFormat::kF32, p * kPageSize, kPageSize);
    }

    int64_t dual_bound_viol = 0;
    int64_t dual_fn = 0;
    int64_t evals = 0;
    int64_t pruned = 0;

    std::vector<float> q_chunk(static_cast<size_t>(kMQ) * kHeads * kHeadDim);
    std::vector<float> w_chunk(static_cast<size_t>(kMQ) * kHeads);
    std::vector<float> tau_rows(kMQ);
    std::vector<int32_t> act_rows(kMQ);

    // 40 chunks: mix of mixed-sign, all-negative, wide-spread, and tight-cluster chunks.
    for (int ci = 0; ci < 40; ++ci) {
        const int past_len = 2048;
        const int q_start = (ci % 16) * 64;
        float q_center[kHeads][kHeadDim];
        for (int h = 0; h < kHeads; ++h) {
            for (int d = 0; d < kHeadDim; ++d) q_center[h][d] = nd(rng);
        }
        const float q_spread = (ci % 4 == 0) ? 0.05f : ((ci % 4 == 1) ? 0.5f : 0.15f);
        const bool force_all_neg = (ci % 5 == 0);
        for (int m = 0; m < kMQ; ++m) {
            for (int h = 0; h < kHeads; ++h) {
                float w = wd(rng);
                if (force_all_neg) w = -std::fabs(w) - 1.0f;
                w_chunk[static_cast<size_t>(m) * kHeads + h] = w;
                float* dst = &q_chunk[(static_cast<size_t>(m) * kHeads + h) * kHeadDim];
                for (int d = 0; d < kHeadDim; ++d) dst[d] = q_center[h][d] + nd(rng) * q_spread;
            }
        }

        // Seed exact warm-start thresholds per query in the chunk using first 512 tokens (<= real topk!).
        std::vector<int32_t> seed_idx(512);
        for (int i = 0; i < 512; ++i) seed_idx[static_cast<size_t>(i)] = (i * 3) % (past_len + q_start + 1);
        for (int m = 0; m < kMQ; ++m) {
            const int seq_m = past_len + q_start + m + 1;
            const auto ws = compute_cross_layer_warm_start_cpu(
                k_bytes, KeyFormat::kF32, seq_m,
                &q_chunk[static_cast<size_t>(m) * kHeads * kHeadDim],
                &w_chunk[static_cast<size_t>(m) * kHeads],
                seed_idx.data(), static_cast<int>(seed_idx.size()),
                kTopK, 128, 128, kHeads, true);
            tau_rows[static_cast<size_t>(m)] = ws.tau_init;
            act_rows[static_cast<size_t>(m)] = ws.active;
        }

        const DualPageBalsaQueryEnvelope env = build_dual_page_query_envelope_cpu(
            q_chunk.data(), w_chunk.data(), tau_rows.data(), act_rows.data(),
            kMQ, kHeads, past_len, q_start, kTopK);
        CHECK(env.q_vaulted == 0);

        const int causal_pages = ((env.causal_end_pos - 1) / kPageSize) + 1;
        std::vector<uint8_t> kept(static_cast<size_t>(causal_pages), 0u);
        std::vector<float> ubs(static_cast<size_t>(causal_pages), 0.0f);
        for (int p = 0; p < causal_pages; ++p) {
            const float ub = dual_page_balsa64_upper_bound_f32(pages[static_cast<size_t>(p)], env);
            ubs[static_cast<size_t>(p)] = ub;
            ++evals;
            if (env.active == 0 || !std::isfinite(ub) || ub >= env.tau_min) {
                kept[static_cast<size_t>(p)] = 1u;
            } else {
                ++pruned;
            }
        }

        // Check every query m in chunk against every causally visible token j.
        for (int m = 0; m < kMQ; ++m) {
            const int seq_m = past_len + q_start + m + 1;
            const float* qm = &q_chunk[static_cast<size_t>(m) * kHeads * kHeadDim];
            const float* wm = &w_chunk[static_cast<size_t>(m) * kHeads];
            std::vector<float> sc(static_cast<size_t>(seq_m));
            std::vector<int32_t> ord(static_cast<size_t>(seq_m));
            for (int j = 0; j < seq_m; ++j) {
                const float s = core_v6_exact_score_f32(qm, wm, &k_f32[static_cast<size_t>(j) * kHeadDim], kHeads);
                sc[static_cast<size_t>(j)] = s;
                ord[static_cast<size_t>(j)] = j;
                if (s > ubs[static_cast<size_t>(j / kPageSize)]) {
                    ++dual_bound_viol;
                }
            }
            if (seq_m > kTopK) {
                std::partial_sort(ord.begin(), ord.begin() + kTopK, ord.end(),
                                  [&](int32_t a, int32_t b) {
                                      return (sc[static_cast<size_t>(a)] != sc[static_cast<size_t>(b)])
                                                 ? sc[static_cast<size_t>(a)] > sc[static_cast<size_t>(b)]
                                                 : a < b;
                                  });
                for (int r = 0; r < kTopK; ++r) {
                    if (kept[static_cast<size_t>(ord[static_cast<size_t>(r)] / kPageSize)] == 0u) {
                        ++dual_fn;
                    }
                }
            }
        }
    }

    // Verify q_vaulted when NaN enters query chunk.
    q_chunk[0] = std::numeric_limits<float>::quiet_NaN();
    const DualPageBalsaQueryEnvelope env_nan = build_dual_page_query_envelope_cpu(
        q_chunk.data(), w_chunk.data(), tau_rows.data(), act_rows.data(),
        kMQ, kHeads, 2048, 0, kTopK);
    CHECK(env_nan.q_vaulted == 1);
    CHECK(std::isinf(dual_page_balsa64_upper_bound_f32(pages[0], env_nan)));

    CHECK(dual_bound_viol == 0);
    CHECK(dual_fn == 0);
    std::printf("[PASS] test_dual_page_balsa_prefill (M_Q=%d, chunk_page_evals=%lld, pruned=%.2f%%, FN=%lld, bound_viol=%lld)\n",
                kMQ, static_cast<long long>(evals),
                100.0 * static_cast<double>(pruned) / static_cast<double>(evals),
                static_cast<long long>(dual_fn),
                static_cast<long long>(dual_bound_viol));
}

// 5. Model #3 Theorem 1.4: Joint-Head Active-Set Ball Bound across 10,000 adversarial trials
//    with correlated queries, signed w_h, all (|H+|, |H-|) splits, boundary points, and H=6 fallback.
void test_joint_head_active_set_10k() {
    std::mt19937 rng(314159);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(0.3f, 3.0f);

    constexpr int kTrials = 10000;
    int64_t bound_viol_f32 = 0;
    int64_t bound_viol_f64 = 0;
    int64_t combo_cap_viol = 0;
    int64_t min_not_le_sep = 0;
    int64_t fn_count = 0;
    std::vector<double> slack_ratios;
    slack_ratios.reserve(kTrials);

    // Exhaustively test all (p, n) splits with p + n == 4 (plus H=1,2,3 and zero weights).
    const int split_pos[5] = {0, 1, 2, 3, 4};

    for (int trial = 0; trial < kTrials; ++trial) {
        const int nh = (trial % 20 == 0) ? (1 + (trial % 3)) : kHeads;
        const int np = (nh == kHeads) ? split_pos[trial % 5] : (trial % (nh + 1));

        std::vector<float> q(static_cast<size_t>(nh) * kHeadDim);
        std::vector<float> w(static_cast<size_t>(nh), 0.0f);

        // Build correlated query heads around a shared direction mu + head residual.
        float mu[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) mu[d] = nd(rng);
        const float q_scale = (trial % 500 == 0) ? 1e3f : ((trial % 500 == 1) ? 1e-6f : 1.0f);
        const float corr = (trial % 3 == 0) ? 0.90f : ((trial % 3 == 1) ? 0.50f : 0.0f);
        const float resid = std::sqrt(std::max(0.0f, 1.0f - corr * corr));
        for (int h = 0; h < nh; ++h) {
            float* qh = q.data() + static_cast<size_t>(h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                qh[d] = (corr * mu[d] + resid * nd(rng)) * q_scale;
            }
            const float mag = wd(rng);
            w[static_cast<size_t>(h)] = (h < np) ? mag : -mag;
        }
        // Shuffle weight signs across heads deterministically.
        std::shuffle(w.begin(), w.end(), rng);
        if (trial % 47 == 0 && nh >= 2) w[static_cast<size_t>(trial % nh)] = 0.0f;

        // Construct a page with centroid + adversarial boundary tokens right at ||k - c||_2 == R!
        float c_raw[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) c_raw[d] = nd(rng) * 0.6f;
        // Align some centroids positively with mu so ReLU gates are active & cancellation happens.
        if (trial % 2 == 0) {
            const float s_align = (trial % 4 == 0) ? 0.4f : -0.2f;
            for (int d = 0; d < kHeadDim; ++d) c_raw[d] += s_align * mu[d];
        }
        const float radius = (trial % 10 == 0) ? 2.5f : (0.5f + ud(rng) * 1.5f);

        std::vector<float> k_page(static_cast<size_t>(kPageSize) * kHeadDim);
        // Generate adversarial boundary points along +/- q_h and +/- sum_h w_h q_h!
        for (int t = 0; t < kPageSize; ++t) {
            float dir[kHeadDim] = {};
            if (t < nh) {
                for (int d = 0; d < kHeadDim; ++d) dir[d] = q[static_cast<size_t>(t) * kHeadDim + d];
            } else if (t == nh) {
                for (int h = 0; h < nh; ++h) {
                    const float wh = (w[static_cast<size_t>(h)] > 0.0f) ? w[static_cast<size_t>(h)] : 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) dir[d] += wh * q[static_cast<size_t>(h) * kHeadDim + d];
                }
            } else if (t == nh + 1) {
                for (int h = 0; h < nh; ++h) {
                    for (int d = 0; d < kHeadDim; ++d) dir[d] += w[static_cast<size_t>(h)] * q[static_cast<size_t>(h) * kHeadDim + d];
                }
            } else if (t == nh + 2) {
                for (int h = 0; h < nh; ++h) {
                    for (int d = 0; d < kHeadDim; ++d) dir[d] -= q[static_cast<size_t>(h) * kHeadDim + d];
                }
            } else {
                for (int d = 0; d < kHeadDim; ++d) dir[d] = nd(rng);
            }
            double norm = 0.0;
            for (int d = 0; d < kHeadDim; ++d) norm += static_cast<double>(dir[d]) * static_cast<double>(dir[d]);
            norm = std::sqrt(norm);
            const float step_r = (t < nh + 4) ? radius : (radius * ud(rng));
            const float inv = (norm > 1e-20) ? static_cast<float>(step_r / norm) : 0.0f;
            float* dst = k_page.data() + static_cast<size_t>(t) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) dst[d] = c_raw[d] + dir[d] * inv;
        }

        const PageBalsa64Entry e = build_page_balsa64_entry_cpu(
            reinterpret_cast<const uint8_t*>(k_page.data()), KeyFormat::kF32, 0, kPageSize);
        if (page_balsa64_is_vaulted(e)) continue;

        JointHeadCombosH4 jc{};
        const bool ok_jc = build_joint_head_combos_h4(q.data(), w.data(), nullptr, nh, &jc);
        CHECK(ok_jc);
        if (jc.count > kMaxJointCombos) ++combo_cap_viol;

        const float u_sep = page_balsa64_upper_bound_sep_f32(e, q.data(), w.data(), nullptr, nh);
        const float u_joint = page_balsa64_upper_bound_joint_f32(e, q.data(), w.data(), nullptr, jc, nh);
        const float u_min = page_balsa64_upper_bound_f32(e, q.data(), w.data(), nullptr, nh);
        if (u_min > u_sep) ++min_not_le_sep;

        double max_s_f64 = -std::numeric_limits<double>::infinity();
        float max_s_f32 = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < kPageSize; ++t) {
            const float* kv = k_page.data() + static_cast<size_t>(t) * kHeadDim;
            const float sf = core_v6_exact_score_f32(q.data(), w.data(), kv, nh);
            const double sd = exact_score_f64(q.data(), w.data(), kv, nh);
            if (sf > max_s_f32) max_s_f32 = sf;
            if (sd > max_s_f64) max_s_f64 = sd;
            if (sf > u_joint || sf > u_min) ++bound_viol_f32;
            if (sd > static_cast<double>(u_joint) || sd > static_cast<double>(u_min)) ++bound_viol_f64;
        }
        // Check threshold pruning right at exact max page score.
        if (u_min < max_s_f32) ++fn_count;

        // Record slack ratio (u_min - max_s) / (u_sep - max_s) on non-degenerate correlated H=4 trials.
        const double sep_slack = static_cast<double>(u_sep) - max_s_f64;
        const double min_slack = static_cast<double>(u_min) - max_s_f64;
        if (nh == kHeads && np > 0 && corr > 0.0f && q_scale == 1.0f && sep_slack > 1e-3) {
            slack_ratios.push_back(min_slack / sep_slack);
        }
    }

    // Verify clean H_idx > 4 fallback to bound_sep (never crashes, exact 0-FN).
    {
        constexpr int kH6 = 6;
        std::vector<float> q6(kH6 * kHeadDim), w6(kH6), k6(kPageSize * kHeadDim);
        for (auto& v : q6) v = nd(rng);
        for (int h = 0; h < kH6; ++h) w6[static_cast<size_t>(h)] = (h & 1) ? -1.5f : 1.5f;
        for (auto& v : k6) v = nd(rng) * 0.5f;
        const PageBalsa64Entry e6 = build_page_balsa64_entry_cpu(
            reinterpret_cast<const uint8_t*>(k6.data()), KeyFormat::kF32, 0, kPageSize);
        JointHeadCombosH4 jc6{};
        CHECK(!build_joint_head_combos_h4(q6.data(), w6.data(), nullptr, kH6, &jc6));
        const float u_sep6 = page_balsa64_upper_bound_sep_f32(e6, q6.data(), w6.data(), nullptr, kH6);
        const float u_min6 = page_balsa64_upper_bound_f32(e6, q6.data(), w6.data(), nullptr, kH6);
        CHECK(u_min6 == u_sep6);
        for (int t = 0; t < kPageSize; ++t) {
            const float s = core_v6_exact_score_f32(q6.data(), w6.data(), k6.data() + t * kHeadDim, kH6);
            CHECK(u_min6 >= s);
        }
    }

    CHECK(!slack_ratios.empty());
    std::sort(slack_ratios.begin(), slack_ratios.end());
    const double p10_ratio = slack_ratios[slack_ratios.size() / 10];
    const double med_ratio = slack_ratios[slack_ratios.size() / 2];

    CHECK(combo_cap_viol == 0);
    CHECK(min_not_le_sep == 0);
    CHECK(bound_viol_f32 == 0);
    CHECK(bound_viol_f64 == 0);
    CHECK(fn_count == 0);
    CHECK(med_ratio < 0.80);

    std::printf("[PASS] test_joint_head_active_set_10k (trials=%d, samples=%zu, slack_ratio_med=%.4f, P10=%.4f, red_med=%.1f%%, red_P10=%.1f%%, FN=%lld, viol32=%lld, viol64=%lld)\n",
                kTrials, slack_ratios.size(), med_ratio, p10_ratio,
                100.0 * (1.0 - med_ratio), 100.0 * (1.0 - p10_ratio),
                static_cast<long long>(fn_count),
                static_cast<long long>(bound_viol_f32),
                static_cast<long long>(bound_viol_f64));
}

// 6. Stage-2 Active-Page Indexer Scorer parity vs brute-force full scan across
//    kF32, kFp8E4M3Fn, kInt4Wht128, mixed/all-negative w_h, causal M=1 & M=7,
//    partial tail page, duplicate/OOB page IDs, overflow_flag=1 & active_count=0 fallbacks.
void test_stage2_active_page_scorer_parity() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-3.0f, 3.0f);

    // Partial tail page: 17 full pages + 23 tokens = 1,111 tokens.
    constexpr int kTotalTok = 17 * kPageSize + 23;
    constexpr int kMaxPages = 18;
    constexpr int kTopK = 192;
    constexpr size_t kStride = kTotalTok + 16;

    std::vector<float> k_f32(static_cast<size_t>(kTotalTok) * kHeadDim);
    for (int p = 0; p < kMaxPages; ++p) {
        float c[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) c[d] = nd(rng) * 1.5f;
        const int p_start = p * kPageSize;
        const int cnt = std::min(kPageSize, kTotalTok - p_start);
        for (int t = 0; t < cnt; ++t) {
            float* dst = k_f32.data() + static_cast<size_t>(p_start + t) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) dst[d] = c[d] + nd(rng) * 0.2f;
        }
    }

    const int m_cases[2] = {1, 7};
    float global_max_abs = 0.0f;
    int64_t total_topk_fn = 0;

    for (int fmt_i = 0; fmt_i < 3; ++fmt_i) {
        const KeyFormat fmt = static_cast<KeyFormat>(fmt_i);
        const size_t row_bytes = key_row_bytes(fmt);
        std::vector<uint8_t> cache(static_cast<size_t>(kTotalTok) * row_bytes, 0u);
        std::vector<float> k_dec(static_cast<size_t>(kTotalTok) * kHeadDim);
        for (int t = 0; t < kTotalTok; ++t) {
            const float* src = k_f32.data() + static_cast<size_t>(t) * kHeadDim;
            uint8_t* dst = cache.data() + static_cast<size_t>(t) * row_bytes;
            if (fmt == KeyFormat::kF32) std::memcpy(dst, src, kKeyRowBytesF32);
            else if (fmt == KeyFormat::kFp8E4M3Fn) encode_fp8_row(src, dst);
            else encode_int4_row(src, dst);
            for (int d = 0; d < kHeadDim; ++d) {
                k_dec[static_cast<size_t>(t) * kHeadDim + d] = decode_key_coord(dst, fmt, d);
            }
        }

        std::vector<PageBalsa64Entry> pages(kMaxPages);
        for (int p = 0; p < kMaxPages; ++p) {
            const int p_start = p * kPageSize;
            const int cnt = std::min(kPageSize, kTotalTok - p_start);
            pages[static_cast<size_t>(p)] = build_page_balsa64_entry_cpu(
                cache.data(), fmt, p_start, cnt);
        }

        for (int mc = 0; mc < 2; ++mc) {
            const int M = m_cases[mc];
            const int past_len = kTotalTok - M;
            for (int wmode = 0; wmode < 2; ++wmode) {
                // wmode == 0: mixed signed w_h; wmode == 1: ALL negative w_h.
                std::vector<float> q(static_cast<size_t>(M) * kHeads * kHeadDim);
                std::vector<float> w(static_cast<size_t>(M) * kHeads);
                for (auto& v : q) v = nd(rng);
                for (int i = 0; i < M * kHeads; ++i) {
                    w[static_cast<size_t>(i)] = (wmode == 1) ? (-std::fabs(wd(rng)) - 0.5f) : wd(rng);
                }

                // Brute-force exact reference scores.
                std::vector<float> ref_scores(static_cast<size_t>(M) * kStride, -1234.0f);
                for (int m = 0; m < M; ++m) {
                    const int seq_m = past_len + m + 1;
                    for (int t = 0; t < seq_m; ++t) {
                        ref_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(t)] =
                            core_v6_exact_score_f32(
                                q.data() + static_cast<size_t>(m) * kHeads * kHeadDim,
                                w.data() + static_cast<size_t>(m) * kHeads,
                                k_dec.data() + static_cast<size_t>(t) * kHeadDim, kHeads);
                    }
                }

                // Seed warm-start tau_init per row from first 320 tokens (incl. exact boundary).
                std::vector<int32_t> seed_ids(320);
                for (int i = 0; i < 320; ++i) seed_ids[static_cast<size_t>(i)] = (i * 3) % (past_len + 1);
                std::vector<float> tau_init(static_cast<size_t>(M));
                std::vector<int32_t> tau_active(static_cast<size_t>(M), 1);
                for (int m = 0; m < M; ++m) {
                    tau_init[static_cast<size_t>(m)] = page_balsa64_warm_tau_from_candidates(
                        cache.data(), fmt, past_len, m,
                        q.data() + static_cast<size_t>(m) * kHeads * kHeadDim,
                        w.data() + static_cast<size_t>(m) * kHeads,
                        seed_ids.data(), static_cast<int>(seed_ids.size()), kTopK, kHeads);
                    if (tau_init[static_cast<size_t>(m)] <= pb64_neg_flt_max()) {
                        tau_active[static_cast<size_t>(m)] = 0;
                    }
                }

                // Stage-1 prune using min(bound_sep, bound_joint).
                std::vector<int32_t> active_pages(kMaxPages, -1);
                int32_t active_count = 0, overflow_flag = 0;
                page_balsa64_prune_pages_cpu(
                    pages.data(), q.data(), w.data(), tau_init.data(), tau_active.data(),
                    active_pages.data(), &active_count, &overflow_flag,
                    M, kMaxPages, past_len, kTopK, kMaxPages, kHeads);
                CHECK(overflow_flag == 0);

                // Stage-2 score active pages (with a duplicate & OOB sentinel injected to verify safety).
                std::vector<int32_t> active_with_noise(active_pages.begin(), active_pages.begin() + active_count);
                if (!active_with_noise.empty()) active_with_noise.push_back(active_with_noise[0]);
                active_with_noise.push_back(-5);
                active_with_noise.push_back(kMaxPages + 7);
                std::vector<float> s2_scores(static_cast<size_t>(M) * kStride, -1234.0f);
                dsa_idx_score_active_pages_pb64_cpu(
                    q.data(), w.data(), cache.data(), fmt,
                    active_with_noise.data(), static_cast<int>(active_with_noise.size()), 0,
                    static_cast<int>(active_with_noise.size()) + 4, kMaxPages,
                    s2_scores.data(), kStride, past_len, M, kHeads);

                // Verify surviving tokens match brute-force < 1e-5, pruned tokens are -FLT_MAX,
                // non-causal slots untouched, and exact Top-K has 0 FN!
                std::vector<uint8_t> is_active(kMaxPages, 0u);
                for (int i = 0; i < active_count; ++i) is_active[static_cast<size_t>(active_pages[static_cast<size_t>(i)])] = 1u;

                for (int m = 0; m < M; ++m) {
                    const int seq_m = past_len + m + 1;
                    for (int t = 0; t < seq_m; ++t) {
                        const float got = s2_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(t)];
                        const float exp = ref_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(t)];
                        if (is_active[static_cast<size_t>(t / kPageSize)]) {
                            const float diff = std::fabs(got - exp);
                            if (diff > global_max_abs) global_max_abs = diff;
                            CHECK(diff < 1e-5f);
                        } else {
                            CHECK(got == pb64_neg_flt_max());
                        }
                    }
                    // Verify causal sentinel beyond seq_m is untouched.
                    CHECK(s2_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(seq_m)] == -1234.0f);

                    // Verify exact Top-K indices from Stage-2 match brute-force Top-K (0 FN).
                    std::vector<int32_t> ord_ref(static_cast<size_t>(seq_m)), ord_s2(static_cast<size_t>(seq_m));
                    for (int t = 0; t < seq_m; ++t) { ord_ref[static_cast<size_t>(t)] = t; ord_s2[static_cast<size_t>(t)] = t; }
                    auto cmp_ref = [&](int32_t a, int32_t b) {
                        const float sa = ref_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(a)];
                        const float sb = ref_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(b)];
                        return (sa != sb) ? (sa > sb) : (a < b);
                    };
                    auto cmp_s2 = [&](int32_t a, int32_t b) {
                        const float sa = s2_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(a)];
                        const float sb = s2_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(b)];
                        return (sa != sb) ? (sa > sb) : (a < b);
                    };
                    std::partial_sort(ord_ref.begin(), ord_ref.begin() + kTopK, ord_ref.end(), cmp_ref);
                    std::partial_sort(ord_s2.begin(), ord_s2.begin() + kTopK, ord_s2.end(), cmp_s2);
                    for (int r = 0; r < kTopK; ++r) {
                        if (ord_ref[static_cast<size_t>(r)] != ord_s2[static_cast<size_t>(r)]) {
                            ++total_topk_fn;
                        }
                    }
                }

                // Overflow fallback (overflow_flag = 1) must match brute-force on ALL causal tokens!
                std::vector<float> ovf_scores(static_cast<size_t>(M) * kStride, -1234.0f);
                dsa_idx_score_active_pages_pb64_cpu(
                    q.data(), w.data(), cache.data(), fmt,
                    active_pages.data(), 1, 1 /*overflow_flag=1*/,
                    kMaxPages, kMaxPages, ovf_scores.data(), kStride, past_len, M, kHeads);
                for (int m = 0; m < M; ++m) {
                    const int seq_m = past_len + m + 1;
                    for (int t = 0; t < seq_m; ++t) {
                        const float diff = std::fabs(
                            ovf_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(t)] -
                            ref_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(t)]);
                        if (diff > global_max_abs) global_max_abs = diff;
                        CHECK(diff < 1e-5f);
                    }
                }

                // Empty active_count == 0 fallback must also match brute-force on ALL causal tokens!
                std::vector<float> emp_scores(static_cast<size_t>(M) * kStride, -1234.0f);
                dsa_idx_score_active_pages_pb64_cpu(
                    q.data(), w.data(), cache.data(), fmt,
                    active_pages.data(), 0, 0,
                    kMaxPages, kMaxPages, emp_scores.data(), kStride, past_len, M, kHeads);
                for (int m = 0; m < M; ++m) {
                    const int seq_m = past_len + m + 1;
                    for (int t = 0; t < seq_m; ++t) {
                        CHECK(std::fabs(
                            emp_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(t)] -
                            ref_scores[static_cast<size_t>(m) * kStride + static_cast<size_t>(t)]) < 1e-5f);
                    }
                }
            }
        }
    }

    CHECK(global_max_abs < 1e-5f);
    CHECK(total_topk_fn == 0);
    std::printf("[PASS] test_stage2_active_page_scorer_parity (max_abs=%.3e, topk_FN=%lld)\n",
                static_cast<double>(global_max_abs), static_cast<long long>(total_topk_fn));
}

// 7. Cross-Layer Warm-Start tau_k helper soundness: duplicates cannot inflate tau_init,
//    out-of-range causal IDs filtered, >2560 clamped, <K unique returns -FLT_MAX, NaN safe.
void test_warm_tau_from_candidates_soundness() {
    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr int kTotalTok = 4096;
    constexpr int kTopK = 2048;
    const int past_len = 3000;
    const int m = 3;
    const int seq_m = past_len + m + 1; // 3004

    std::vector<float> k_f32(static_cast<size_t>(kTotalTok) * kHeadDim);
    for (auto& v : k_f32) v = nd(rng);
    const uint8_t* k_bytes = reinterpret_cast<const uint8_t*>(k_f32.data());

    std::vector<float> q(kHeads * kHeadDim), w(kHeads);
    for (auto& v : q) v = nd(rng);
    w[0] = 2.0f; w[1] = -1.5f; w[2] = 0.8f; w[3] = -0.7f;

    // Exact tau_k* for causal seq_m.
    std::vector<float> all_sc(static_cast<size_t>(seq_m));
    for (int t = 0; t < seq_m; ++t) {
        all_sc[static_cast<size_t>(t)] = core_v6_exact_score_f32(
            q.data(), w.data(), k_f32.data() + static_cast<size_t>(t) * kHeadDim, kHeads);
    }
    std::vector<float> sorted_sc = all_sc;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (kTopK - 1),
                     sorted_sc.end(), std::greater<float>());
    const float tau_star = sorted_sc[kTopK - 1];

    // Case A: Find the single highest-scoring token and repeat it 2560 times ->
    // MUST return -FLT_MAX (unique_count == 1 < 2048), NEVER inflate tau_init!
    const int best_tok = static_cast<int>(std::max_element(all_sc.begin(), all_sc.end()) - all_sc.begin());
    std::vector<int32_t> dups(kMaxWarmCandidates, best_tok);
    int32_t uniq = 0, dropped = 0;
    const float t_dup = page_balsa64_warm_tau_from_candidates(
        k_bytes, KeyFormat::kF32, past_len, m, q.data(), w.data(),
        dups.data(), static_cast<int>(dups.size()), kTopK, kHeads, true, &uniq, &dropped);
    CHECK(t_dup == pb64_neg_flt_max());
    CHECK(uniq == 1);
    CHECK(dropped == kMaxWarmCandidates - 1);

    // Case B: 2047 valid unique tokens + 513 out-of-range causal IDs (>= seq_m or < 0) -> MUST return -FLT_MAX!
    std::vector<int32_t> oob(2560);
    for (int i = 0; i < 2047; ++i) oob[static_cast<size_t>(i)] = i;
    for (int i = 2047; i < 2560; ++i) oob[static_cast<size_t>(i)] = (i & 1) ? (seq_m + (i - 2047)) : -(i - 2046);
    const float t_oob = page_balsa64_warm_tau_from_candidates(
        k_bytes, KeyFormat::kF32, past_len, m, q.data(), w.data(),
        oob.data(), static_cast<int>(oob.size()), kTopK, kHeads, true, &uniq, &dropped);
    CHECK(t_oob == pb64_neg_flt_max());
    CHECK(uniq == 2047);
    CHECK(dropped == 513);

    // Case C: 2800 candidates (> 2560 cap) with top-2500 + duplicates + OOB -> clamped cleanly & tau_init <= tau_star!
    std::vector<int32_t> many(2800);
    for (int i = 0; i < 2800; ++i) {
        if (i % 10 == 0) many[static_cast<size_t>(i)] = best_tok; // duplicates of max score
        else if (i % 15 == 0) many[static_cast<size_t>(i)] = seq_m + 5; // future non-causal
        else many[static_cast<size_t>(i)] = i % seq_m;
    }
    const float t_many = page_balsa64_warm_tau_from_candidates(
        k_bytes, KeyFormat::kF32, past_len, m, q.data(), w.data(),
        many.data(), static_cast<int>(many.size()), kTopK, kHeads, true, &uniq, &dropped);
    CHECK(uniq >= kTopK);
    CHECK(t_many > pb64_neg_flt_max());
    CHECK(t_many <= tau_star);

    // Case D: Exact top-K passed in -> raw tau == tau_star and guarded tau_init <= tau_star!
    std::vector<int32_t> ord(static_cast<size_t>(seq_m));
    for (int t = 0; t < seq_m; ++t) ord[static_cast<size_t>(t)] = t;
    std::partial_sort(ord.begin(), ord.begin() + kTopK, ord.end(),
                      [&](int32_t a, int32_t b) { return all_sc[static_cast<size_t>(a)] > all_sc[static_cast<size_t>(b)]; });
    const float t_exact_raw = page_balsa64_warm_tau_from_candidates(
        k_bytes, KeyFormat::kF32, past_len, m, q.data(), w.data(),
        ord.data(), kTopK, kTopK, kHeads, false, &uniq, &dropped);
    const float t_exact_grd = page_balsa64_warm_tau_from_candidates(
        k_bytes, KeyFormat::kF32, past_len, m, q.data(), w.data(),
        ord.data(), kTopK, kTopK, kHeads, true, &uniq, &dropped);
    CHECK(uniq == kTopK);
    CHECK(t_exact_raw == tau_star);
    CHECK(t_exact_grd <= tau_star);

    // Case E: NaN key inside candidate set -> MUST return -FLT_MAX!
    std::vector<float> k_nan = k_f32;
    k_nan[static_cast<size_t>(ord[0]) * kHeadDim + 5] = std::numeric_limits<float>::quiet_NaN();
    const float t_nan = page_balsa64_warm_tau_from_candidates(
        reinterpret_cast<const uint8_t*>(k_nan.data()), KeyFormat::kF32, past_len, m,
        q.data(), w.data(), ord.data(), kTopK, kTopK, kHeads, true);
    CHECK(t_nan == pb64_neg_flt_max());

    // Case F: INT4 and FP8 encoded caches work cleanly and satisfy tau_init <= tau_star.
    for (int fmt_i = 1; fmt_i <= 2; ++fmt_i) {
        const KeyFormat fmt = static_cast<KeyFormat>(fmt_i);
        const size_t stride = key_row_bytes(fmt);
        std::vector<uint8_t> enc(static_cast<size_t>(seq_m) * stride, 0u);
        std::vector<float> fmt_sc(static_cast<size_t>(seq_m));
        float kv[kHeadDim];
        for (int t = 0; t < seq_m; ++t) {
            if (fmt == KeyFormat::kFp8E4M3Fn) encode_fp8_row(k_f32.data() + t * kHeadDim, enc.data() + t * stride);
            else encode_int4_row(k_f32.data() + t * kHeadDim, enc.data() + t * stride);
            for (int d = 0; d < kHeadDim; ++d) kv[d] = decode_key_coord(enc.data() + t * stride, fmt, d);
            fmt_sc[static_cast<size_t>(t)] = core_v6_exact_score_f32(q.data(), w.data(), kv, kHeads);
        }
        std::nth_element(fmt_sc.begin(), fmt_sc.begin() + (kTopK - 1),
                         fmt_sc.end(), std::greater<float>());
        const float tau_star_fmt = fmt_sc[kTopK - 1];
        const float t_fmt = page_balsa64_warm_tau_from_candidates(
            enc.data(), fmt, past_len, m, q.data(), w.data(),
            many.data(), static_cast<int>(many.size()), kTopK, kHeads, true);
        CHECK(t_fmt <= tau_star_fmt);
    }

    std::printf("[PASS] test_warm_tau_from_candidates_soundness (tau_star=%.4f, tau_exact_grd=%.4f, tau_many=%.4f)\n",
                static_cast<double>(tau_star), static_cast<double>(t_exact_grd), static_cast<double>(t_many));
}

// 8. P0 regression: mutable tail pages MUST ALWAYS survive at past % 64 == 0 and
//    page-crossing M=7 even WITHOUT rebuilding the tail page, for both tau_active=0
//    and tau_active=1 with huge tau (0 FN).
void test_p0_mutable_tail_survival() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int past_cases[] = {128, 124, 65536};
    const int m_cases[] = {1, 7};
    int64_t checked_cases = 0;

    for (int past_len : past_cases) {
        for (int M : m_cases) {
            const int max_seq = past_len + M;
            const int max_pages = static_cast<int>(page_balsa64_num_pages(static_cast<size_t>(max_seq)));
            const int tail_p0 = past_len >> 6;
            const int topk = 64;

            // Only build pages strictly before tail_p0 (leave tail_p0 completely stale or zeroed!).
            std::vector<PageBalsa64Entry> pages(static_cast<size_t>(max_pages));
            std::memset(pages.data(), 0, pages.size() * sizeof(PageBalsa64Entry));
            if (past_len <= 1024) {
                std::vector<float> k_f32(static_cast<size_t>(max_seq) * kHeadDim, 0.0f);
                for (int t = 0; t < max_seq; ++t) {
                    for (int d = 0; d < kHeadDim; ++d) {
                        k_f32[static_cast<size_t>(t) * kHeadDim + d] = nd(rng) * 0.25f;
                    }
                }
                // Make every appended token in [past_len, past_len + M) a massive outlier!
                std::vector<float> q(static_cast<size_t>(M) * kHeads * kHeadDim, 0.0f);
                std::vector<float> w(static_cast<size_t>(M) * kHeads, 0.0f);
                for (int m = 0; m < M; ++m) {
                    for (int d = 0; d < kHeadDim; ++d) {
                        q[static_cast<size_t>(m) * kHeads * kHeadDim + d] = 1.0f;
                    }
                    w[static_cast<size_t>(m) * kHeads + 0] = 5.0f;
                    for (int d = 0; d < kHeadDim; ++d) {
                        k_f32[static_cast<size_t>(past_len + m) * kHeadDim + d] = 10.0f;
                    }
                }
                const uint8_t* k_bytes = reinterpret_cast<const uint8_t*>(k_f32.data());
                // Deliberately build pages only from tokens [0, past_len) — tail page past_len >> 6
                // is either completely unbuilt (count=0 at past=128) or stale (missing tokens 124..127)!
                for (int p = 0; p < max_pages; ++p) {
                    const int p_start = p * kPageSize;
                    if (p_start >= past_len) continue; // leave count == 0, vaulted == 0!
                    const int cnt = std::min(kPageSize, past_len - p_start);
                    pages[static_cast<size_t>(p)] = build_page_balsa64_entry_cpu(
                        k_bytes, KeyFormat::kF32, p_start, cnt);
                }

                for (int act_mode = 0; act_mode < 2; ++act_mode) {
                    std::vector<float> tau_init(static_cast<size_t>(M), (act_mode == 1) ? 1e6f : 0.0f);
                    std::vector<int32_t> tau_active(static_cast<size_t>(M), act_mode);
                    std::vector<int32_t> active_pages(static_cast<size_t>(max_pages), -1);
                    int32_t active_count = 0, overflow_flag = 0;
                    page_balsa64_prune_pages_cpu(
                        pages.data(), q.data(), w.data(), tau_init.data(), tau_active.data(),
                        active_pages.data(), &active_count, &overflow_flag,
                        M, max_pages, past_len, topk, max_pages, kHeads);
                    CHECK(overflow_flag == 0);
                    for (int p = tail_p0; p < max_pages; ++p) {
                        bool found = false;
                        for (int i = 0; i < active_count; ++i) {
                            if (active_pages[static_cast<size_t>(i)] == p) { found = true; break; }
                        }
                        CHECK(found);
                    }
                    // Verify 0 FN for the newly appended high-scoring outlier tokens.
                    for (int m = 0; m < M; ++m) {
                        const int outlier_page = (past_len + m) >> 6;
                        bool found = false;
                        for (int i = 0; i < active_count; ++i) {
                            if (active_pages[static_cast<size_t>(i)] == outlier_page) { found = true; break; }
                        }
                        CHECK(found);
                    }
                    if (act_mode == 1) {
                        // Non-mutable pages should still prune under huge tau=1e6f.
                        CHECK(active_count == (max_pages - tail_p0));
                    } else {
                        // tau_active == 0 keeps all causally visible pages.
                        CHECK(active_count == max_pages);
                    }
                    ++checked_cases;
                }
            } else {
                // Large 65536 boundary check: populate minimal valid non-tail pages with small centroid/radius
                // and leave tail page 1024 completely unbuilt (count=0, vaulted=0).
                for (int p = 0; p < tail_p0; ++p) {
                    pages[static_cast<size_t>(p)].flags_and_count = page_balsa64_pack_meta(kPageSize, false);
                    pages[static_cast<size_t>(p)].radius_f16 = f32_to_fp16_ceil(0.1f);
                }
                std::vector<float> q(static_cast<size_t>(M) * kHeads * kHeadDim, 0.1f);
                std::vector<float> w(static_cast<size_t>(M) * kHeads, 1.0f);
                for (int act_mode = 0; act_mode < 2; ++act_mode) {
                    std::vector<float> tau_init(static_cast<size_t>(M), (act_mode == 1) ? 1e6f : 0.0f);
                    std::vector<int32_t> tau_active(static_cast<size_t>(M), act_mode);
                    std::vector<int32_t> active_pages(static_cast<size_t>(max_pages), -1);
                    int32_t active_count = 0, overflow_flag = 0;
                    page_balsa64_prune_pages_cpu(
                        pages.data(), q.data(), w.data(), tau_init.data(), tau_active.data(),
                        active_pages.data(), &active_count, &overflow_flag,
                        M, max_pages, past_len, topk, max_pages, kHeads);
                    CHECK(overflow_flag == 0);
                    bool tail_found = false;
                    for (int i = 0; i < active_count; ++i) {
                        if (active_pages[static_cast<size_t>(i)] == tail_p0) { tail_found = true; break; }
                    }
                    CHECK(tail_found);
                    if (act_mode == 1) CHECK(active_count == 1);
                    else CHECK(active_count == max_pages);
                    ++checked_cases;
                }
            }
        }
    }
    std::printf("[PASS] test_p0_mutable_tail_survival (cases=%lld, 0-FN at past%%64==0 & crossing M=7)\n",
                static_cast<long long>(checked_cases));
}

// 9. P1-1 unit test: page_balsa64_seed_warm_tau_from_prev_topk_cpu
//    Valid distinct top-K -> active=1 and tau_init <= tau_k* (mixed & all-neg w_h, F32/FP8/INT4),
//    duplicates / OOB / future causal / prev_count < topk / seq_len <= topk / NaN -> active=0!
void test_seed_warm_tau_from_prev_topk_cpu() {
    std::mt19937 rng(123456);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.5f, 2.5f);

    constexpr int kTotalTok = 512;
    constexpr int kTopK = 64;
    constexpr int kM = 7;
    const int past_len = kTotalTok - kM; // 505 -> seq_m in [506..512] > 64

    std::vector<float> k_f32(static_cast<size_t>(kTotalTok) * kHeadDim);
    for (auto& v : k_f32) v = nd(rng);

    for (int fmt_i = 0; fmt_i < 3; ++fmt_i) {
        const KeyFormat fmt = static_cast<KeyFormat>(fmt_i);
        const size_t stride = key_row_bytes(fmt);
        std::vector<uint8_t> cache(static_cast<size_t>(kTotalTok) * stride, 0u);
        std::vector<float> k_dec(static_cast<size_t>(kTotalTok) * kHeadDim);
        for (int t = 0; t < kTotalTok; ++t) {
            uint8_t* dst = cache.data() + static_cast<size_t>(t) * stride;
            if (fmt == KeyFormat::kF32) std::memcpy(dst, k_f32.data() + t * kHeadDim, kKeyRowBytesF32);
            else if (fmt == KeyFormat::kFp8E4M3Fn) encode_fp8_row(k_f32.data() + t * kHeadDim, dst);
            else encode_int4_row(k_f32.data() + t * kHeadDim, dst);
            for (int d = 0; d < kHeadDim; ++d) {
                k_dec[static_cast<size_t>(t) * kHeadDim + d] = decode_key_coord(dst, fmt, d);
            }
        }

        std::vector<float> q(static_cast<size_t>(kM) * kHeads * kHeadDim);
        std::vector<float> w(static_cast<size_t>(kM) * kHeads);
        for (auto& v : q) v = nd(rng);
        for (int m = 0; m < kM; ++m) {
            for (int h = 0; h < kHeads; ++h) {
                w[static_cast<size_t>(m) * kHeads + h] =
                    (m % 2 == 1) ? (-std::fabs(wd(rng)) - 0.5f) : wd(rng);
            }
        }

        // Build per-row prev_topk:
        //   m=0: valid distinct causal
        //   m=1: valid distinct causal (all-negative weights!)
        //   m=2: duplicate token ID -> MUST set active=0
        //   m=3: future non-causal ID (== seq_m) -> MUST set active=0
        //   m=4: negative OOB ID (-1) -> MUST set active=0
        //   m=5: prev_counts[5] = kTopK - 1 -> MUST set active=0
        //   m=6: valid distinct causal
        std::vector<int32_t> prev_topk(static_cast<size_t>(kM) * kTopK, 0);
        std::vector<int32_t> prev_counts(kM, kTopK);
        for (int m = 0; m < kM; ++m) {
            for (int i = 0; i < kTopK; ++i) {
                prev_topk[static_cast<size_t>(m) * kTopK + i] = (i * 5 + m) % (past_len + 1);
            }
        }
        prev_topk[2 * kTopK + 17] = prev_topk[2 * kTopK + 3];
        prev_topk[3 * kTopK + 10] = past_len + 3 + 1; // == seq_len_m (non-causal)
        prev_topk[4 * kTopK + 20] = -1;
        prev_counts[5] = kTopK - 1;

        std::vector<float> warm_tau(kM, 0.0f);
        std::vector<int32_t> tau_act(kM, -1);
        page_balsa64_seed_warm_tau_from_prev_topk_cpu(
            q.data(), w.data(), cache.data(), fmt,
            prev_topk.data(), prev_counts.data(),
            past_len, kM, kTopK, kHeads,
            warm_tau.data(), tau_act.data());

        CHECK(tau_act[0] == 1);
        CHECK(tau_act[1] == 1);
        CHECK(tau_act[2] == 0 && warm_tau[2] == pb64_neg_flt_max());
        CHECK(tau_act[3] == 0 && warm_tau[3] == pb64_neg_flt_max());
        CHECK(tau_act[4] == 0 && warm_tau[4] == pb64_neg_flt_max());
        CHECK(tau_act[5] == 0 && warm_tau[5] == pb64_neg_flt_max());
        CHECK(tau_act[6] == 1);

        // Verify tau_init <= exact tau_k* for every active row!
        for (int m : {0, 1, 6}) {
            const int seq_m = past_len + m + 1;
            std::vector<float> all_sc(static_cast<size_t>(seq_m));
            for (int t = 0; t < seq_m; ++t) {
                all_sc[static_cast<size_t>(t)] = core_v6_exact_score_f32(
                    q.data() + static_cast<size_t>(m) * kHeads * kHeadDim,
                    w.data() + static_cast<size_t>(m) * kHeads,
                    k_dec.data() + static_cast<size_t>(t) * kHeadDim, kHeads);
            }
            std::nth_element(all_sc.begin(), all_sc.begin() + (kTopK - 1),
                             all_sc.end(), std::greater<float>());
            CHECK(warm_tau[m] <= all_sc[kTopK - 1]);
        }

        // seq_len <= topk => active=0
        std::vector<float> wt_short(1, 0.0f);
        std::vector<int32_t> ta_short(1, -1);
        page_balsa64_seed_warm_tau_from_prev_topk_cpu(
            q.data(), w.data(), cache.data(), fmt,
            prev_topk.data(), prev_counts.data(),
            kTopK - 1, 1, kTopK, kHeads, wt_short.data(), ta_short.data());
        CHECK(ta_short[0] == 0 && wt_short[0] == pb64_neg_flt_max());
    }

    // NaN key inside candidate set => active=0
    {
        std::vector<float> k_nan = k_f32;
        k_nan[7 * kHeadDim + 13] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> q(kHeads * kHeadDim, 0.5f), w(kHeads, 1.0f);
        std::vector<int32_t> prev_topk(kTopK);
        for (int i = 0; i < kTopK; ++i) prev_topk[i] = i;
        int32_t prev_cnt = kTopK;
        float wt = 0.0f;
        int32_t ta = -1;
        page_balsa64_seed_warm_tau_from_prev_topk_cpu(
            q.data(), w.data(), reinterpret_cast<const uint8_t*>(k_nan.data()), KeyFormat::kF32,
            prev_topk.data(), &prev_cnt, 200, 1, kTopK, kHeads, &wt, &ta);
        CHECK(ta == 0 && wt == pb64_neg_flt_max());
    }
    std::printf("[PASS] test_seed_warm_tau_from_prev_topk_cpu (F32/FP8/INT4, all-neg, dup/OOB/short/NaN)\n");
}

} // namespace

int main() {
    test_layouts_budgets_env();
    test_adversarial_pages_and_formats();
    test_100k_queries_0fn_and_warmstart();
    test_dual_page_balsa_prefill();
    test_joint_head_active_set_10k();
    test_stage2_active_page_scorer_parity();
    test_warm_tau_from_candidates_soundness();
    test_p0_mutable_tail_survival();
    test_seed_warm_tau_from_prev_topk_cpu();

    std::printf("SUMMARY: %d checks passed, %d failures\n", g_checks_passed, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
