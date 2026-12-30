#include "nemochonk_rqbalsa18_inplace.cuh"
#include "nemochonk_4m_native.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace hf::nemochonk::rqbalsa18_inplace;
namespace m4 = hf::nemochonk::m4_native;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint16_t pack_f32_to_fp16_rn(float f) {
    return m4::m4_f32_to_fp16_rn_bits(f);
}

void encode_raw_72b_from_f32(const float in[128], uint8_t out[72]) {
    std::memset(out, 0, 72);
    for (int g = 0; g < 4; ++g) {
        const int base = g * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(in[base + i]));
        }
        const float raw_sc = (amax > 0.0f) ? (amax * (1.0f / 7.5f)) : 0.0f;
        const uint16_t h_sc = pack_f32_to_fp16_rn(raw_sc);
        const float sc_f = m4::m4_fp16_bits_to_f32(h_sc);
        const float inv_sc = (amax > 0.0f && sc_f > 0.0f && std::isfinite(sc_f)) ? (1.0f / sc_f) : 0.0f;
        for (int i = 0; i < 32; i += 2) {
            int u0 = static_cast<int>(std::floor(in[base + i + 0] * inv_sc + 8.0f));
            int u1 = static_cast<int>(std::floor(in[base + i + 1] * inv_sc + 8.0f));
            u0 = std::max(0, std::min(15, u0));
            u1 = std::max(0, std::min(15, u1));
            out[(base + i) >> 1] = static_cast<uint8_t>(u0 | (u1 << 4));
        }
        std::memcpy(out + 64 + g * 2, &h_sc, sizeof(uint16_t));
    }
}

// Independent exact reference matching nemochonk_kernels.cu::dsa_idx_hot_w90_score_hist11_kernel.
float ref_hot_w90_exact_score(
    const float* q_heads, const float* w_heads, const uint8_t row72[72], int H)
{
    float g_sc[4];
    for (int g = 0; g < 4; ++g) {
        uint16_t h_sc = 0u;
        std::memcpy(&h_sc, row72 + 64 + g * 2, sizeof(uint16_t));
        g_sc[g] = m4::m4_fp16_bits_to_f32(h_sc);
    }
    float total = 0.0f;
    for (int h = 0; h < H; ++h) {
        const float* qh = q_heads + static_cast<size_t>(h) * 128;
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int base = g * 32;
            float ga = 0.0f;
            for (int i = 0; i < 32; i += 2) {
                const uint8_t b = row72[(base + i) >> 1];
                const float k0 = static_cast<float>(b & 0x0Fu) - 7.5f;
                const float k1 = static_cast<float>((b >> 4) & 0x0Fu) - 7.5f;
                ga = std::fma(qh[base + i + 0], k0, ga);
                ga = std::fma(qh[base + i + 1], k1, ga);
            }
            acc = std::fma(ga, g_sc[g], acc);
        }
        total = std::fma(w_heads[h], std::max(0.0f, acc), total);
    }
    return total;
}

std::vector<int> exact_topk_indices(const std::vector<float>& scores, int topk) {
    const int n = static_cast<int>(scores.size());
    const int k = std::min(n, topk);
    std::vector<int> idx(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) idx[static_cast<size_t>(i)] = i;
    std::partial_sort(
        idx.begin(), idx.begin() + k, idx.end(),
        [&](int a, int b) {
            const uint32_t ka = m4::m4_f32_to_sortable_u32(scores[static_cast<size_t>(a)]);
            const uint32_t kb = m4::m4_f32_to_sortable_u32(scores[static_cast<size_t>(b)]);
            if (ka != kb) return ka > kb;
            return a < b;
        });
    idx.resize(static_cast<size_t>(k));
    return idx;
}

void test_settings_and_byte_budget() {
    const auto* def = hf::settings::find_spec("NEFON_DSA_RQBALSA18_INPLACE_2M");
    check(def != nullptr, "NEFON_DSA_RQBALSA18_INPLACE_2M registered in settings_registry");
    if (def != nullptr) {
        check(def->type == hf::settings::Type::Bool, "NEFON_DSA_RQBALSA18_INPLACE_2M is Bool");
        check(std::strcmp(def->default_value, "0") == 0, "NEFON_DSA_RQBALSA18_INPLACE_2M defaults to \"0\"");
    }

    check(sizeof(RqBalsa18Row) == 18, "sizeof(RqBalsa18Row) == 18");
    check(kTrunkDsaLayers * kHotTokens512K * kIdxKRowBytesI4 == 301989888ULL,
          "8L x 524,288 x 72 B == 301,989,888 B (288.00 MiB)");
    check(kTrunkDsaLayers * kRq18Tokens2M * kRq18RowBytes == 301989888ULL,
          "8L x 2,097,152 x 18 B == 301,989,888 B (288.00 MiB)");
    check((kTrunkDsaLayers * kRq18Tokens2M * kRq18RowBytes) ==
          (kTrunkDsaLayers * kHotTokens512K * kIdxKRowBytesI4),
          "Exact 0 B delta between 524K x 72 B and 2.0Mi x 18 B");
    check(rqbalsa18_capacity_for_hot_tokens(524288) == 2097152, "524,288 -> 2,097,152 capacity");
    check(rqbalsa18_capacity_for_hot_tokens(393216) == 1572864, "393,216 -> 1,572,864 capacity");
    check(rqbalsa18_capacity_for_hot_tokens(262144) == 1048576, "262,144 -> 1,048,576 capacity");
    check(rqbalsa18_capacity_for_hot_tokens(0) == 0, "0 -> 0 capacity");
    check(rqbalsa18_capacity_for_hot_tokens(-123) == 0, "negative -> 0 capacity");

    // Scratch layout checks (0 B new VRAM inside d_idx_scores_).
    const auto lay4 = compute_rqbalsa18_scratch_layout(16ULL << 20, 4, 2048);
    check(lay4.ok && lay4.cand_cap == kDefaultMaxCandCap && lay4.total_bytes <= (16ULL << 20),
          "M=4 256K cand_cap fits in 16 MiB d_idx_scores_");
    const auto lay8 = compute_rqbalsa18_scratch_layout(16ULL << 20, 8, 2048);
    check(lay8.ok && lay8.cand_cap == kDefaultMaxCandCap && lay8.total_bytes <= (16ULL << 20),
          "M=8 256K cand_cap fits in 16 MiB d_idx_scores_");
    const auto lay_tiny = compute_rqbalsa18_scratch_layout(4096ULL, 4, 2048);
    check(!lay_tiny.ok, "tiny scratch buffer rejected cleanly");
}

void test_chunked_inplace_morph_integrity() {
    // 1. Exact 524,288-row (36.00 MiB) per-layer in-place morph with chunk_rows=262,144 (4.50 MiB staging).
    {
        const int N = static_cast<int>(kHotTokens512K);
        const size_t layer_bytes = static_cast<size_t>(N) * kIdxKRowBytesI4;
        check(layer_bytes == 37748736ULL, "1-layer 524,288 x 72 B == 37,748,736 B (36.00 MiB)");

        std::mt19937 rng(960201u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint8_t> buf(layer_bytes);
        std::vector<RqBalsa18Row> ref_rows(static_cast<size_t>(N));

        // Populate with diverse synthetic patterns (fast deterministic fill for 524K rows).
        for (int t = 0; t < N; ++t) {
            uint8_t* dst = buf.data() + static_cast<size_t>(t) * kIdxKRowBytesI4;
            uint32_t s = static_cast<uint32_t>(t) * 2654435761u ^ 0xA5A55A5Au;
            for (int b = 0; b < 64; ++b) {
                s = s * 1664525u + 1013904223u;
                dst[b] = static_cast<uint8_t>(s >> 24);
            }
            const float sc0 = (t % 17 == 0) ? 0.0f : (0.05f + 0.01f * static_cast<float>(t % 50));
            const uint16_t h0 = pack_f32_to_fp16_rn(sc0);
            const uint16_t h1 = pack_f32_to_fp16_rn(sc0 * 1.25f);
            const uint16_t h2 = pack_f32_to_fp16_rn(sc0 * 0.75f);
            const uint16_t h3 = (t % 997 == 0) ? 0x7BFFu : pack_f32_to_fp16_rn(sc0 * 0.5f);
            std::memcpy(dst + 64, &h0, 2);
            std::memcpy(dst + 66, &h1, 2);
            std::memcpy(dst + 68, &h2, 2);
            std::memcpy(dst + 70, &h3, 2);
            rqbalsa18_encode_from_i4_72b(dst, 0.0f, &ref_rows[static_cast<size_t>(t)], true, false);
        }

        const auto plan = make_rqbalsa18_morph_plan(N, N, 16ULL << 20, kDefaultMorphChunkRows);
        check(plan.ok && plan.chunk_rows == 262144 && plan.stage_bytes == 4718592ULL &&
              plan.rq18_cap == 2097152,
              "524K morph plan uses 262,144-row (4.50 MiB) staging chunk");

        std::vector<uint8_t> stage(plan.stage_bytes);
        int chunks_run = 0;
        for (int r0 = 0; r0 < N; r0 += plan.chunk_rows) {
            const int rc = std::min(plan.chunk_rows, N - r0);
            check(rqbalsa18_chunk_write_is_race_free(r0, rc, N, layer_bytes),
                  "chunk write proven strictly disjoint from unread 72 B rows");
            // Step 1: encode into disjoint staging buffer.
            for (int i = 0; i < rc; ++i) {
                const uint8_t* src72 = buf.data() + static_cast<size_t>(r0 + i) * kIdxKRowBytesI4;
                RqBalsa18Row enc{};
                rqbalsa18_encode_from_i4_72b(src72, 0.0f, &enc, true, false);
                std::memcpy(stage.data() + static_cast<size_t>(i) * kRq18RowBytes, &enc, kRq18RowBytes);
            }
            // Step 2: copy staging chunk into [r0*18, (r0+rc)*18).
            std::memcpy(buf.data() + static_cast<size_t>(r0) * kRq18RowBytes,
                        stage.data(),
                        static_cast<size_t>(rc) * kRq18RowBytes);
            ++chunks_run;
        }
        check(chunks_run == 2, "524,288 rows morphed in 2 chunks of 262,144");

        int byte_mismatches = 0;
        for (int t = 0; t < N; ++t) {
            if (std::memcmp(buf.data() + static_cast<size_t>(t) * kRq18RowBytes,
                            &ref_rows[static_cast<size_t>(t)], kRq18RowBytes) != 0) {
                ++byte_mismatches;
            }
        }
        check(byte_mismatches == 0, "ALL 524,288 in-place morphed rows match reference byte-for-byte");

        // Verify upper 75% (27.00 MiB = 1,572,864 rows) can now be appended without overwriting [0..524K).
        const size_t used_after_morph = static_cast<size_t>(N) * kRq18RowBytes;
        const size_t free_after_morph = layer_bytes - used_after_morph;
        check(free_after_morph == 28311552ULL && free_after_morph == 1572864ULL * kRq18RowBytes,
              "27.00 MiB (1,572,864 appendable rows) freed per layer after 524K morph");
        (void)nd;
    }

    // 2. Odd unaligned chunk size test (chunk_rows = 1000, n_rows = 5003).
    {
        const int N = 5003;
        std::vector<uint8_t> buf(static_cast<size_t>(N) * kIdxKRowBytesI4);
        std::vector<RqBalsa18Row> ref_rows(static_cast<size_t>(N));
        for (int t = 0; t < N; ++t) {
            uint8_t* dst = buf.data() + static_cast<size_t>(t) * kIdxKRowBytesI4;
            for (int b = 0; b < 64; ++b) dst[b] = static_cast<uint8_t>((t * 13 + b * 7) & 0xFF);
            const uint16_t h0 = pack_f32_to_fp16_rn(0.125f);
            std::memcpy(dst + 64, &h0, 2);
            std::memcpy(dst + 66, &h0, 2);
            std::memcpy(dst + 68, &h0, 2);
            std::memcpy(dst + 70, &h0, 2);
            rqbalsa18_encode_from_i4_72b(dst, 0.0f, &ref_rows[static_cast<size_t>(t)], true, false);
        }
        const auto plan = make_rqbalsa18_morph_plan(N, N, 1000ULL * kRq18RowBytes, 1000);
        check(plan.ok && plan.chunk_rows == 768, "odd staging budget rounds chunk down to multiple of 256");
        std::vector<uint8_t> stage(plan.stage_bytes);
        for (int r0 = 0; r0 < N; r0 += plan.chunk_rows) {
            const int rc = std::min(plan.chunk_rows, N - r0);
            check(rqbalsa18_chunk_write_is_race_free(r0, rc, N, buf.size()), "odd chunk race-free");
            for (int i = 0; i < rc; ++i) {
                RqBalsa18Row enc{};
                rqbalsa18_encode_from_i4_72b(buf.data() + static_cast<size_t>(r0 + i) * kIdxKRowBytesI4,
                                             0.0f, &enc, true, false);
                std::memcpy(stage.data() + static_cast<size_t>(i) * kRq18RowBytes, &enc, kRq18RowBytes);
            }
            std::memcpy(buf.data() + static_cast<size_t>(r0) * kRq18RowBytes,
                        stage.data(), static_cast<size_t>(rc) * kRq18RowBytes);
        }
        bool exact = true;
        for (int t = 0; t < N; ++t) {
            if (std::memcmp(buf.data() + static_cast<size_t>(t) * kRq18RowBytes,
                            &ref_rows[static_cast<size_t>(t)], kRq18RowBytes) != 0) {
                exact = false;
                break;
            }
        }
        check(exact, "odd chunked in-place morph matches reference byte-for-byte");
    }
}

void test_zero_fn_proof_adversarial() {
    constexpr int kTotalRows = 60000;
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    // Base reference query (H=16 max, sliced for H=4, 8, 16).
    std::vector<float> q_base(16 * 128);
    for (float& v : q_base) v = nd(rng);

    std::vector<uint8_t> rows72(static_cast<size_t>(kTotalRows) * kIdxKRowBytesI4);
    for (int r = 0; r < kTotalRows; ++r) {
        uint8_t* dst = rows72.data() + static_cast<size_t>(r) * kIdxKRowBytesI4;
        float k[128] = {};
        if (r < 20000) {
            // Class 0: Gaussian N(0, 1)
            for (int d = 0; d < 128; ++d) k[d] = nd(rng);
            encode_raw_72b_from_f32(k, dst);
        } else if (r < 32000) {
            // Class 1: Outlier-spiky (1-3 huge spikes + tiny noise)
            for (int d = 0; d < 128; ++d) k[d] = nd(rng) * 0.05f;
            const int sp_cnt = 1 + (r % 3);
            for (int s = 0; s < sp_cnt; ++s) {
                const int sd = (r * 37 + s * 53) & 127;
                k[sd] = ((s & 1) ? -1.0f : 1.0f) * (10.0f + 50.0f * std::fabs(nd(rng)));
            }
            encode_raw_72b_from_f32(k, dst);
        } else if (r < 42000) {
            // Class 2: Negative-correlated antipodal to q heads
            const int h = r % 16;
            const float gain = 0.5f + 2.5f * std::fabs(ud(rng));
            for (int d = 0; d < 128; ++d) k[d] = -gain * q_base[static_cast<size_t>(h) * 128 + d] + 0.1f * nd(rng);
            encode_raw_72b_from_f32(k, dst);
        } else if (r < 50000) {
            // Class 3: Needle-in-haystack (aligned with q heads)
            const int h = r % 16;
            const float gain = 1.0f + 6.0f * std::fabs(ud(rng));
            for (int d = 0; d < 128; ++d) k[d] = gain * q_base[static_cast<size_t>(h) * 128 + d] + 0.05f * nd(rng);
            encode_raw_72b_from_f32(k, dst);
        } else if (r < 53000) {
            // Class 4: All-zero (including -0.0f FP16 scale 0x8000!)
            std::memset(dst, 0, 72);
            if ((r & 1) != 0) {
                const uint16_t neg_zero = 0x8000u;
                for (int g = 0; g < 4; ++g) std::memcpy(dst + 64 + g * 2, &neg_zero, 2);
            }
        } else if (r < 56000) {
            // Class 5: Max-scale (FP16 max 65504.0f & near-max)
            const uint16_t sc_bits = (r % 3 == 0) ? 0x7BFFu : ((r % 3 == 1) ? 0x7800u : 0x6400u);
            for (int b = 0; b < 64; ++b) dst[b] = static_cast<uint8_t>((r & 1) ? 0xFFu : 0x00u);
            for (int g = 0; g < 4; ++g) std::memcpy(dst + 64 + g * 2, &sc_bits, 2);
        } else if (r < 58500) {
            // Class 6: Subnormal FP16 tiny scales (0x0001..0x00FF)
            for (int b = 0; b < 64; ++b) dst[b] = static_cast<uint8_t>((r * 31 + b * 17) & 0xFF);
            const uint16_t sub_sc = static_cast<uint16_t>(1 + (r % 255));
            for (int g = 0; g < 4; ++g) std::memcpy(dst + 64 + g * 2, &sub_sc, 2);
        } else if (r < 59500) {
            // Class 7: Exact ties (duplicates)
            for (int d = 0; d < 128; ++d) k[d] = (d < 16) ? 1.5f : -0.5f;
            encode_raw_72b_from_f32(k, dst);
        } else {
            // Class 8: Corrupt/adversarial negative, Inf, NaN FP16 scales -> MUST emit OOD vault (+inf/-inf)
            for (int b = 0; b < 64; ++b) dst[b] = 0xAAu;
            const uint16_t bad_bits = (r % 3 == 0) ? 0xBC00u : ((r % 3 == 1) ? 0x7C00u : 0x7E00u);
            for (int g = 0; g < 4; ++g) std::memcpy(dst + 64 + g * 2, &bad_bits, 2);
        }
    }

    // Encode all 60,000 rows in BOTH alpha_lut=true and alpha_lut=false (compat mode).
    std::vector<RqBalsa18Row> enc_lut(kTotalRows);
    std::vector<RqBalsa18Row> enc_compat(kTotalRows);
    for (int r = 0; r < kTotalRows; ++r) {
        const uint8_t* src = rows72.data() + static_cast<size_t>(r) * kIdxKRowBytesI4;
        rqbalsa18_encode_from_i4_72b(src, 0.0f, &enc_lut[static_cast<size_t>(r)], true, false);
        rqbalsa18_encode_from_i4_72b(src, 0.0f, &enc_compat[static_cast<size_t>(r)], false, false);
    }

    // Check corrupt rows flagged as OOD vault.
    int bad_unflagged = 0;
    for (int r = 59500; r < 60000; ++r) {
        if ((enc_lut[static_cast<size_t>(r)].flags & kM4Rq18FlagOodVault) == 0u) ++bad_unflagged;
    }
    check(bad_unflagged == 0, "all 500 corrupt/neg/inf/nan-scale rows flagged OOD vault");

    // Verify 0-FN across H = 4, 8, 16 with positive, negative, zero, and -0.0f weights!
    const int heads_list[] = {4, 8, 16};
    for (int H : heads_list) {
        std::vector<float> q(static_cast<size_t>(H) * 128);
        std::vector<float> q_rn(static_cast<size_t>(H));
        std::vector<float> w(static_cast<size_t>(H));
        for (int h = 0; h < H; ++h) {
            std::memcpy(q.data() + static_cast<size_t>(h) * 128,
                        q_base.data() + static_cast<size_t>(h) * 128, 128 * sizeof(float));
            q_rn[static_cast<size_t>(h)] =
                m4::m4_l2_norm_upper_f32(q.data() + static_cast<size_t>(h) * 128 + 16, 112);
            if (h % 5 == 0) w[static_cast<size_t>(h)] = 0.0f;
            else if (h % 5 == 1) w[static_cast<size_t>(h)] = -0.0f;
            else if (h % 5 == 2) w[static_cast<size_t>(h)] = -1.25f;
            else w[static_cast<size_t>(h)] = 0.75f + 0.35f * static_cast<float>(h % 4);
        }

        int64_t exact_diff = 0;
        int64_t ub_viol_lut = 0, lb_viol_lut = 0;
        int64_t ub_viol_cmp = 0, lb_viol_cmp = 0;
        int64_t compat_m4_mismatch = 0;
        std::vector<float> exact_scores(kTotalRows);

        for (int r = 0; r < kTotalRows; ++r) {
            const uint8_t* src = rows72.data() + static_cast<size_t>(r) * kIdxKRowBytesI4;
            const float sc_ref = ref_hot_w90_exact_score(q.data(), w.data(), src, H);
            const float sc_hdr = rqbalsa18_exact_score_i4_72b(q.data(), w.data(), src, H);
            exact_scores[static_cast<size_t>(r)] = sc_hdr;
            if (r < 59500 && std::memcmp(&sc_ref, &sc_hdr, sizeof(float)) != 0) {
                ++exact_diff;
            }
            if (r >= 59500) {
                // Corrupt rows MUST yield LB = -inf, UB = +inf.
                float lb = 0.0f, ub = 0.0f;
                rqbalsa18_bounds_f32(q.data(), q_rn.data(), w.data(), enc_lut[static_cast<size_t>(r)], 0.0f, H, &lb, &ub);
                if (!(std::isinf(ub) && ub > 0.0f && std::isinf(lb) && lb < 0.0f)) ++ub_viol_lut;
                continue;
            }
            float lb = 0.0f, ub = 0.0f;
            rqbalsa18_bounds_f32(q.data(), q_rn.data(), w.data(), enc_lut[static_cast<size_t>(r)], 0.0f, H, &lb, &ub);
            if (!(ub >= sc_hdr)) ++ub_viol_lut;
            if (!(sc_hdr >= lb)) ++lb_viol_lut;

            float lb2 = 0.0f, ub2 = 0.0f;
            rqbalsa18_bounds_f32(q.data(), q_rn.data(), w.data(), enc_compat[static_cast<size_t>(r)], 0.0f, H, &lb2, &ub2);
            if (!(ub2 >= sc_hdr)) ++ub_viol_cmp;
            if (!(sc_hdr >= lb2)) ++lb_viol_cmp;

            if (H == 4) {
                const float ub_m4 = m4::m4_rqbalsa18_upper_f32(
                    q.data(), q_rn.data(), w.data(), enc_compat[static_cast<size_t>(r)], 0.0f, nullptr);
                if (!(ub_m4 >= sc_hdr)) ++compat_m4_mismatch;
            }
        }

        char msg[256];
        std::snprintf(msg, sizeof(msg), "H=%d exact_score matches hot_w90 reference 0-ULP (diff=%lld)", H, (long long)exact_diff);
        check(exact_diff == 0, msg);
        std::snprintf(msg, sizeof(msg), "H=%d alpha_lut UB>=exact (viol=%lld) and LB<=exact (viol=%lld)", H, (long long)ub_viol_lut, (long long)lb_viol_lut);
        check(ub_viol_lut == 0 && lb_viol_lut == 0, msg);
        std::snprintf(msg, sizeof(msg), "H=%d compat UB>=exact (viol=%lld) and LB<=exact (viol=%lld)", H, (long long)ub_viol_cmp, (long long)lb_viol_cmp);
        check(ub_viol_cmp == 0 && lb_viol_cmp == 0, msg);
        if (H == 4) {
            std::snprintf(msg, sizeof(msg), "H=4 nemochonk_4m_native::m4_rqbalsa18_upper_f32 >= exact (viol=%lld)", (long long)compat_m4_mismatch);
            check(compat_m4_mismatch == 0, msg);
        }

        // Top-K recall check (exclude corrupt 59500..60000 where exact score has NaN scales).
        const int n_clean = 59500;
        std::vector<float> clean_scores(exact_scores.begin(), exact_scores.begin() + n_clean);
        for (int K : {64, 512, 2048}) {
            const auto truth = exact_topk_indices(clean_scores, K);
            std::vector<int> surv;
            RqBalsa18CpuStats st{};
            rqbalsa18_stage1_prune_cpu(
                q.data(), w.data(), enc_lut.data(), n_clean, H, K, 0.0f,
                /*has_certified_warm_tau=*/false, 0.0f, &surv, &st);
            std::set<int> surv_set(surv.begin(), surv.end());
            int fn = 0;
            for (int id : truth) {
                if (surv_set.find(id) == surv_set.end()) ++fn;
            }
            std::snprintf(msg, sizeof(msg), "H=%d K=%d mixed adversarial LB-only top-K FN==0 (fn=%d, surv=%.2f%%)",
                          H, K, fn, 100.0 * double(st.survivors) / double(st.total_rows));
            check(fn == 0, msg);
        }
    }

    // Also test a 100% realistic spiky-prefix / needle-in-haystack distribution (50,000 rows, H=4, K=2048)
    // and report empirical survival rate for BOTH pure LB-only AND certified exact warm_tau!
    {
        constexpr int N = 50000;
        constexpr int H = 4;
        constexpr int K = 2048;
        std::vector<float> q(H * 128, 0.0f);
        std::vector<float> w(H, 1.0f);
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < 128; ++d) {
                q[static_cast<size_t>(h) * 128 + d] = (d < 16) ? (2.5f * nd(rng)) : (0.35f * nd(rng));
            }
            w[static_cast<size_t>(h)] = 0.5f + 0.25f * static_cast<float>(h);
        }

        // 1,000 high-SNR needles (at recent tail so recent seed captures them!) + 1,200 moderate needles + 47,800 background.
        std::vector<uint8_t> sp_rows72(static_cast<size_t>(N) * kIdxKRowBytesI4);
        std::vector<RqBalsa18Row> sp_enc(N);
        std::vector<float> sp_exact(N);
        for (int r = 0; r < N; ++r) {
            float k[128] = {};
            if (r >= N - 2200) {
                // High-SNR needles aligned with query heads
                const int h = r % H;
                for (int d = 0; d < 128; ++d) {
                    k[d] = 4.0f * q[static_cast<size_t>(h) * 128 + d] + 0.1f * nd(rng);
                }
            } else {
                // Realistic low-norm background rows
                for (int d = 0; d < 128; ++d) k[d] = 0.25f * nd(rng);
            }
            uint8_t* dst = sp_rows72.data() + static_cast<size_t>(r) * kIdxKRowBytesI4;
            encode_raw_72b_from_f32(k, dst);
            rqbalsa18_encode_from_i4_72b(dst, 0.0f, &sp_enc[static_cast<size_t>(r)], true, false);
            sp_exact[static_cast<size_t>(r)] = rqbalsa18_exact_score_i4_72b(q.data(), w.data(), dst, H);
        }

        const auto truth = exact_topk_indices(sp_exact, K);

        // Mode A: Pure LB-only (no warm tau).
        std::vector<int> surv_lb;
        RqBalsa18CpuStats st_lb{};
        rqbalsa18_stage1_prune_cpu(
            q.data(), w.data(), sp_enc.data(), N, H, K, 0.0f, false, 0.0f, &surv_lb, &st_lb);
        std::set<int> set_lb(surv_lb.begin(), surv_lb.end());
        int fn_lb = 0;
        for (int id : truth) if (set_lb.find(id) == set_lb.end()) ++fn_lb;
        const double rate_lb = 100.0 * double(st_lb.survivors) / double(st_lb.total_rows);
        std::fprintf(stderr, "[stats] spiky-needle N=50000 H=4 K=2048 LB-only: surv=%zu/%zu (%.2f%%) FN=%d tau=%.3f\n",
                     st_lb.survivors, st_lb.total_rows, rate_lb, fn_lb, st_lb.tau_used);
        check(fn_lb == 0, "spiky-needle LB-only FN == 0");

        // Mode B: Certified exact warm_tau from recent seed window [N - (K + 512), N).
        const int win = K + kSeedRecentExtra;
        std::vector<float> win_sc(sp_exact.end() - win, sp_exact.end());
        std::nth_element(win_sc.begin(), win_sc.begin() + (K - 1), win_sc.end(),
                         [](float a, float b) { return a > b; });
        const float warm_tau = win_sc[static_cast<size_t>(K - 1)];

        std::vector<int> surv_wt;
        RqBalsa18CpuStats st_wt{};
        rqbalsa18_stage1_prune_cpu(
            q.data(), w.data(), sp_enc.data(), N, H, K, 0.0f, true, warm_tau, &surv_wt, &st_wt);
        std::set<int> set_wt(surv_wt.begin(), surv_wt.end());
        int fn_wt = 0;
        for (int id : truth) if (set_wt.find(id) == set_wt.end()) ++fn_wt;
        const double rate_wt = 100.0 * double(st_wt.survivors) / double(st_wt.total_rows);
        std::fprintf(stderr, "[stats] spiky-needle N=50000 H=4 K=2048 warm_tau: surv=%zu/%zu (%.2f%%) FN=%d tau=%.3f\n",
                     st_wt.survivors, st_wt.total_rows, rate_wt, fn_wt, st_wt.tau_used);
        check(fn_wt == 0, "spiky-needle warm_tau FN == 0");
        check(rate_wt < 5.0, "spiky-needle warm_tau survival rate < 5%");
    }

    // Also test WHT-128-style flat high-SNR needle survival with certified warm_tau (uniform energy across dims 0..127).
    {
        constexpr int N = 50000;
        constexpr int H = 4;
        constexpr int K = 2048;
        std::vector<float> q(H * 128, 0.0f);
        std::vector<float> w(H, 1.0f);
        for (int i = 0; i < H * 128; ++i) q[static_cast<size_t>(i)] = nd(rng);
        std::vector<RqBalsa18Row> wf_enc(N);
        std::vector<float> wf_exact(N);
        for (int r = 0; r < N; ++r) {
            float k[128];
            if (r >= N - 2048) {
                const int h = r % H;
                for (int d = 0; d < 128; ++d) k[d] = 3.0f * q[static_cast<size_t>(h) * 128 + d] + 0.05f * nd(rng);
            } else {
                for (int d = 0; d < 128; ++d) k[d] = 0.5f * nd(rng);
            }
            uint8_t row72[72];
            encode_raw_72b_from_f32(k, row72);
            rqbalsa18_encode_from_i4_72b(row72, 0.0f, &wf_enc[static_cast<size_t>(r)], true, false);
            wf_exact[static_cast<size_t>(r)] = rqbalsa18_exact_score_i4_72b(q.data(), w.data(), row72, H);
        }
        const int win = K + kSeedRecentExtra;
        std::vector<float> win_sc(wf_exact.end() - win, wf_exact.end());
        std::nth_element(win_sc.begin(), win_sc.begin() + (K - 1), win_sc.end(),
                         [](float a, float b) { return a > b; });
        const float warm_tau = win_sc[static_cast<size_t>(K - 1)];
        std::vector<int> surv;
        RqBalsa18CpuStats st{};
        rqbalsa18_stage1_prune_cpu(
            q.data(), w.data(), wf_enc.data(), N, H, K, 0.0f, true, warm_tau, &surv, &st);
        const auto truth = exact_topk_indices(wf_exact, K);
        std::set<int> sset(surv.begin(), surv.end());
        int fn = 0;
        for (int id : truth) if (sset.find(id) == sset.end()) ++fn;
        const double rate = 100.0 * double(st.survivors) / double(st.total_rows);
        std::fprintf(stderr, "[stats] flat-WHT128-needle N=50000 H=4 K=2048 warm_tau: surv=%zu/%zu (%.2f%%) FN=%d tau=%.3f\n",
                     st.survivors, st.total_rows, rate, fn, st.tau_used);
        check(fn == 0, "flat-WHT128-needle warm_tau FN == 0");
        check(rate < 5.0, "flat-WHT128-needle warm_tau survival rate < 5%");
    }
}

void test_boundary_transitions() {
    const int hot = 524288;
    const int cap = rqbalsa18_capacity_for_hot_tokens(hot); // 2,097,152
    const int ccap = kDefaultMaxCandCap;                    // 262,144

    // OFF / batch_slab_mode
    check(decide_rqbalsa18_route(false, false, false, hot, cap, 0, 100, 4, 2048, ccap) ==
          RqBalsa18BoundaryMode::Disabled, "disabled flag -> Disabled");
    check(decide_rqbalsa18_route(true, true, true, hot, cap, cap, 600000, 4, 2048, ccap) ==
          RqBalsa18BoundaryMode::Disabled, "batch_slab_mode -> Disabled");

    // 524,288 -> 524,289 spill transition
    check(decide_rqbalsa18_route(true, false, false, hot, cap, 0, 524284, 4, 2048, ccap) ==
          RqBalsa18BoundaryMode::UseHotExact, "524,288 fits in Hot exact");
    check(decide_rqbalsa18_route(true, false, false, hot, cap, 0, 524285, 4, 2048, ccap) ==
          RqBalsa18BoundaryMode::FallbackColdExact, "524,289 pre-morph falls back until morph completes");
    check(decide_rqbalsa18_route(true, true, false, hot, cap, 524288, 524288, 1, 2048, ccap) ==
          RqBalsa18BoundaryMode::UseRqBalsa18, "524,289 post-morph uses RqBalsa18");

    // 2,097,152 -> 2,097,153 -> cap + kMaxTailForceRows -> cap + kMaxTailForceRows + 1
    check(decide_rqbalsa18_route(true, true, false, hot, cap, cap, 2097151, 1, 2048, ccap) ==
          RqBalsa18BoundaryMode::UseRqBalsa18, "2,097,152 exact cap uses RqBalsa18");
    check(decide_rqbalsa18_route(true, true, false, hot, cap, cap, 2097152, 1, 2048, ccap) ==
          RqBalsa18BoundaryMode::UseRqBalsa18, "2,097,153 uses RqBalsa18 + 1 forced tail row");
    check(decide_rqbalsa18_route(true, true, false, hot, cap, cap, cap + kMaxTailForceRows - 1, 1, 2048, ccap) ==
          RqBalsa18BoundaryMode::UseRqBalsa18, "cap + kMaxTailForceRows uses RqBalsa18 + forced tail");
    check(decide_rqbalsa18_route(true, true, false, hot, cap, cap, cap + kMaxTailForceRows, 1, 2048, ccap) ==
          RqBalsa18BoundaryMode::FallbackColdExact, "cap + kMaxTailForceRows + 1 fails closed to cold exact");

    // Stale valid_rows / tiny cand_cap / unsupported M
    check(decide_rqbalsa18_route(true, true, false, hot, cap, 524288, 600000, 4, 2048, ccap) ==
          RqBalsa18BoundaryMode::FallbackColdExact, "uncaught-up valid_rows fails closed");
    check(decide_rqbalsa18_route(true, true, false, hot, cap, 600000, 600000, 4, 2048, 1024) ==
          RqBalsa18BoundaryMode::FallbackColdExact, "tiny cand_cap fails closed");
    check(decide_rqbalsa18_route(true, true, false, hot, cap, 600000, 600000, 9, 2048, ccap) ==
          RqBalsa18BoundaryMode::FallbackColdExact, "M=9 fails closed");

    // Simulate reset_sequence() transition
    bool morphed = true;
    morphed = false; // reset_rqbalsa18_state()
    check(decide_rqbalsa18_route(true, morphed, false, hot, cap, 0, 128, 4, 2048, ccap) ==
          RqBalsa18BoundaryMode::UseHotExact, "reset_sequence() returns cleanly to UseHotExact");
}

} // namespace

int main() {
    test_settings_and_byte_budget();
    test_chunked_inplace_morph_integrity();
    test_zero_fn_proof_adversarial();
    test_boundary_transitions();
    std::fprintf(stderr, "[W96-T2 CPU] checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
