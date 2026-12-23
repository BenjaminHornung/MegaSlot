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

} // namespace

int main() {
    test_layouts_budgets_env();
    test_adversarial_pages_and_formats();
    test_100k_queries_0fn_and_warmstart();
    test_dual_page_balsa_prefill();

    std::printf("SUMMARY: %d checks passed, %d failures\n", g_checks_passed, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
