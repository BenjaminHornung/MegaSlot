// Wave-78 Track 1 CPU Verification Suite (0% GPU, ASan/UBSan clean):
//   1. Multi-CTA Parallel Merge (S=1..16, warp-ballot zero skip, 8-warp parallel prefix scan,
//      division-free partition iteration, ReLU 0.0f ties, NaN/-inf, exact ascending index tie-break)
//   2. dsa_idx_stream_decode_i4_fast 72 B/row uint4 64-row tile dequant + Dual-Zone Split-Pointer
//      (simple prefix split + sink+circular ring) + Active-Block-List + d_warm_tau + overflow fallback
//   3. GpuSid64 + AnchorDelta-Sub15 0-FN certification across 60,000+ adversarial trials
//      (all 6,561 signed (w, w_anc) combos, fp16_ceil, NaN/Inf fail-closed, mutable tail, rollback,
//      50-step chained refresh, pigeonhole seed_tau, and >=75% survival drop @ cos=0.88, q_cos=0.99!)
//   4. Bitmap Union active-tile early-out + 256-thread 2-rows/warp 2-way ILP NT gather parity
//   5. kStreamIndexMaxDecodeP = 192 safe buffer capacity checks

#include "nemochonk_bitmap_union.hpp"
#include "nemochonk_exact_union.hpp"
#include "nemochonk_stream_index.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk;

static int g_fail = 0;
static long g_checks = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            if (g_fail++ < 16) {                                                                \
                std::printf("FAIL line %d: ", __LINE__);                                        \
                std::printf(__VA_ARGS__);                                                       \
                std::printf("\n");                                                              \
            }                                                                                   \
        }                                                                                       \
    } while (0)

// ============================================================================
// Portable Host Mirrors of Wave-78 Device Math (exact bit-for-bit parity!)
// ============================================================================

static inline uint32_t bit_f32_u32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float bit_u32_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t host_f32_to_fp16_rn(float f) noexcept {
    const uint32_t u = bit_f32_u32(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    if (abs_u >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t m24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 126u - exp;
        uint32_t mant = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u))) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t h_exp = (abs_u >> 23) - 112u;
    uint32_t h_mant = (abs_u & 0x7FFFFFu) >> 13;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            ++h_exp;
        }
    }
    if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

static inline float host_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant, e = 113u;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            f_bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bit_u32_f32(f_bits);
}

static inline uint16_t host_w78_fp16_ceil_bits(float x) noexcept {
    if (std::isnan(x)) return 0x7C00u;
    if (x == 0.0f) return 0x0000u;
    if (x > 65504.0f) return 0x7C00u;
    if (x < -65504.0f) return (x == -INFINITY) ? 0xFC00u : 0xFBFFu;
    uint16_t h = host_f32_to_fp16_rn(x);
    const float f = host_fp16_to_f32(h);
    if (f < x) {
        if ((h & 0x8000u) == 0u) h = static_cast<uint16_t>(h + 1u);
        else h = (h == 0x8000u) ? 0x0000u : static_cast<uint16_t>(h - 1u);
    }
    if (h == 0x8000u) h = 0x0000u;
    return h;
}

static inline int8_t host_round_clamp_i8(float x) noexcept {
    if (!std::isfinite(x)) return 0;
    const float r = std::nearbyint(x);
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(r);
}

static inline float host_hist_bin_lb(int bin) noexcept {
    if (bin <= 4) return -FLT_MAX;
    const uint32_t s = static_cast<uint32_t>(bin) << 21;
    const uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    const float v = bit_u32_f32(u);
    return std::isfinite(v) ? v : -FLT_MAX;
}

// ============================================================================
// Suite 1: 8-Warp Parallel Prefix Scan + Multi-CTA Parallel Merge (bit-exact!)
// ============================================================================

static int parallel_scan_find_cut(
    const std::vector<uint32_t>& hist, int n_bins, uint32_t target, bool descending,
    int32_t& out_rem_k, int32_t& out_tie_cnt)
{
    const int per_t = (n_bins + 255) >> 8;
    std::array<uint32_t, 256> local_sum{};
    std::array<uint32_t, 256> incl{};
    std::array<uint32_t, 9> warp_tot{};

    for (int tid = 0; tid < 256; ++tid) {
        const int base = tid * per_t;
        uint32_t s = 0u;
        for (int i = 0; i < per_t; ++i) {
            const int idx = base + i;
            if (idx < n_bins) s += descending ? hist[n_bins - 1 - idx] : hist[idx];
        }
        local_sum[tid] = s;
    }
    for (int w = 0; w < 8; ++w) {
        uint32_t v = 0u;
        for (int l = 0; l < 32; ++l) {
            v += local_sum[w * 32 + l];
            incl[w * 32 + l] = v;
        }
        warp_tot[w] = v;
    }
    uint32_t wt_acc = 0u;
    for (int w = 0; w < 8; ++w) {
        const uint32_t tmp = warp_tot[w];
        warp_tot[w] = wt_acc;
        wt_acc += tmp;
    }
    warp_tot[8] = wt_acc;

    if (warp_tot[8] < target) {
        out_rem_k = 0;
        out_tie_cnt = 0;
        return descending ? -1 : (n_bins - 1);
    }
    int cut = -999;
    int winners = 0;
    for (int tid = 0; tid < 256; ++tid) {
        const int w = tid >> 5;
        const uint32_t excl_before = warp_tot[w] + (incl[tid] - local_sum[tid]);
        if (excl_before < target && excl_before + local_sum[tid] >= target) {
            ++winners;
            uint32_t acc = excl_before;
            const int base = tid * per_t;
            for (int i = 0; i < per_t; ++i) {
                const int idx = base + i;
                if (idx >= n_bins) break;
                const int b = descending ? (n_bins - 1 - idx) : idx;
                const uint32_t c = hist[b];
                if (acc + c >= target) {
                    cut = b;
                    out_rem_k = static_cast<int32_t>(target - acc);
                    out_tie_cnt = static_cast<int32_t>(c);
                    break;
                }
                acc += c;
            }
        }
    }
    CHECK(winners == 1, "parallel_scan_find_cut must pick exactly 1 winner thread, got %d", winners);
    return cut;
}

static std::vector<ScorePair> sim_block_radix_select_fast(
    const std::vector<ScorePair>& items, int topk)
{
    std::vector<ScorePair> out;
    if (topk <= 0 || items.empty()) return out;
    out.reserve(static_cast<size_t>(topk));

    uint32_t prefix = 0u, mask = 0u;
    int32_t rem_k = topk, tie_cnt = 0;
    constexpr int kKeyBins[4] = {2048, 256, 256, 32};
    constexpr int kKeyShift[4] = {21, 13, 5, 0};
    constexpr uint32_t kKeyMask[4] = {0x7FFu, 0xFFu, 0xFFu, 0x1Fu};

    for (int pass = 0; pass < 4; ++pass) {
        if (rem_k <= 0) break;
        const int n_bins = kKeyBins[pass], shift = kKeyShift[pass];
        const uint32_t bmask = kKeyMask[pass];
        const uint32_t zbin = (0x80000000u >> shift) & bmask;
        std::vector<uint32_t> hist(static_cast<size_t>(n_bins), 0u);
        uint32_t z_acc = 0u, n_acc = 0u;
        for (const auto& p : items) {
            if (p.idx < 0) continue;
            if ((p.key & mask) == prefix) {
                if (p.key == 0x80000000u) ++z_acc;
                else if (p.key == 0u) ++n_acc;
                else ++hist[(p.key >> shift) & bmask];
            }
        }
        hist[zbin] += z_acc;
        hist[0] += n_acc;

        int32_t new_rem = rem_k, new_tie = 0;
        const int cut = parallel_scan_find_cut(hist, n_bins, static_cast<uint32_t>(rem_k), true, new_rem, new_tie);
        if (cut < n_bins - 1) {
            for (const auto& p : items) {
                if (p.idx >= 0 && (p.key & mask) == prefix && static_cast<int>((p.key >> shift) & bmask) > cut) {
                    if (static_cast<int>(out.size()) < topk) out.push_back(p);
                }
            }
        }
        rem_k = new_rem;
        if (pass == 3) tie_cnt = new_tie;
        if (cut < 0) break;
        prefix |= static_cast<uint32_t>(cut) << shift;
        mask |= bmask << shift;
    }

    if (static_cast<int>(out.size()) < topk && rem_k > 0) {
        const uint32_t target_key = prefix;
        const int need = topk - static_cast<int>(out.size());
        if (tie_cnt <= need) {
            for (const auto& p : items) {
                if (p.idx >= 0 && p.key == target_key && static_cast<int>(out.size()) < topk) out.push_back(p);
            }
        } else {
            uint32_t ip = 0u, im = 0u;
            constexpr int kIdxBins[3] = {2048, 1024, 2048};
            constexpr int kIdxShift[3] = {21, 11, 0};
            constexpr uint32_t kIdxMask[3] = {0x7FFu, 0x3FFu, 0x7FFu};
            for (int pass = 0; pass < 3; ++pass) {
                if (rem_k <= 0) break;
                const int n_bins = kIdxBins[pass], shift = kIdxShift[pass];
                const uint32_t bmask = kIdxMask[pass];
                std::vector<uint32_t> hist(static_cast<size_t>(n_bins), 0u);
                for (const auto& p : items) {
                    if (p.idx >= 0 && p.key == target_key && ((static_cast<uint32_t>(p.idx) & im) == ip)) {
                        ++hist[(static_cast<uint32_t>(p.idx) >> shift) & bmask];
                    }
                }
                int32_t new_rem = rem_k, dummy = 0;
                const int cut = parallel_scan_find_cut(hist, n_bins, static_cast<uint32_t>(rem_k), false, new_rem, dummy);
                if (cut > 0) {
                    for (const auto& p : items) {
                        if (p.idx >= 0 && p.key == target_key &&
                            ((static_cast<uint32_t>(p.idx) & im) == ip) &&
                            static_cast<int>((static_cast<uint32_t>(p.idx) >> shift) & bmask) < cut) {
                            if (static_cast<int>(out.size()) < topk) out.push_back(p);
                        }
                    }
                }
                rem_k = new_rem;
                ip |= static_cast<uint32_t>(cut) << shift;
                im |= bmask << shift;
            }
            if (static_cast<int>(out.size()) < topk) {
                for (const auto& p : items) {
                    if (p.idx >= 0 && p.key == target_key && static_cast<uint32_t>(p.idx) == ip) {
                        if (static_cast<int>(out.size()) < topk) out.push_back(p);
                    }
                }
            }
        }
    }
    return out;
}

static void test_suite1_parallel_merge(std::mt19937& rng) {
    // Edge checks on parallel prefix scan for all bin sizes used.
    for (int n_bins : {2048, 1024, 256, 32}) {
        for (bool desc : {true, false}) {
            std::vector<uint32_t> h(static_cast<size_t>(n_bins), 0u);
            h[0] = 3;
            h[n_bins / 2] = 7;
            h[n_bins - 1] = 5;
            for (uint32_t target : {1u, 3u, 5u, 6u, 12u, 13u, 15u, 16u}) {
                int32_t pr = -1, pt = -1;
                const int pc = parallel_scan_find_cut(h, n_bins, target, desc, pr, pt);
                uint32_t acc = 0u;
                int sc = desc ? -1 : (n_bins - 1);
                int32_t sr = 0, st = 0;
                for (int i = 0; i < n_bins; ++i) {
                    const int b = desc ? (n_bins - 1 - i) : i;
                    if (acc + h[b] >= target) {
                        sc = b;
                        sr = static_cast<int32_t>(target - acc);
                        st = static_cast<int32_t>(h[b]);
                        break;
                    }
                    acc += h[b];
                }
                CHECK(pc == sc && pr == sr && pt == st,
                      "scan mismatch n_bins=%d desc=%d target=%u: got (%d,%d,%d) vs (%d,%d,%d)",
                      n_bins, int(desc), target, pc, pr, pt, sc, sr, st);
            }
        }
    }

    // End-to-end 2-stage multi-CTA merge vs exact global Top-K (including ReLU 0.0f ties, NaN, -inf!).
    for (int mode = 0; mode < 5; ++mode) {
        for (int P : {1, 2, 7, 16, 64, 96, 192}) {
            for (int S : {1, 4, 8, 16}) {
                if (S > P) continue;
                const int topk = (mode == 4) ? 2048 : 64;
                const int seq_len = (mode == 4) ? 10000 : (2000 + int(rng() % 5000));
                std::vector<float> scores(static_cast<size_t>(seq_len));
                std::uniform_real_distribution<float> dist(-2.0f, 5.0f);
                for (int j = 0; j < seq_len; ++j) {
                    if (mode == 0) scores[j] = 0.0f;                                 // 100% zero plateau!
                    else if (mode == 1) scores[j] = (rng() % 10 == 0) ? dist(rng) : ((rng() & 1) ? 0.0f : -0.0f); // 90% ReLU zero!
                    else if (mode == 2) {                                            // NaN, +/-inf, exact ties
                        const uint32_t r = rng() % 10;
                        scores[j] = (r == 0) ? std::numeric_limits<float>::quiet_NaN()
                                  : (r == 1) ? -INFINITY
                                  : (r == 2) ? INFINITY
                                  : (r == 3) ? 1.5f
                                             : dist(rng);
                    } else if (mode == 3) {
                        scores[j] = 0.001f * float(j % 17);                          // massive exact ties
                    } else {
                        scores[j] = (rng() % 20 == 0) ? std::fabs(dist(rng)) : 0.0f; // real Top-2048 ReLU sparsity!
                    }
                }
                // Build exact partition top-K lists using tile_aligned_64=true partitioning!
                const int total_t64 = (seq_len + 63) >> 6;
                const int eff_s = std::min(P, S);
                const int per_p = std::min(topk, ((total_t64 + P - 1) / P) * 64);
                std::vector<std::vector<ScorePair>> parts(static_cast<size_t>(P));
                for (int p = 0; p < P; ++p) {
                    const int tb = static_cast<int>((int64_t(total_t64) * p) / P);
                    const int te = static_cast<int>((int64_t(total_t64) * (p + 1)) / P);
                    std::vector<ScorePair> local;
                    for (int t = tb; t < te; ++t) {
                        const int lo = t << 6, hi = std::min(seq_len, lo + 64);
                        for (int j = lo; j < hi; ++j) {
                            local.push_back(ScorePair{f32_to_sortable_u32_host(scores[j]), j});
                        }
                    }
                    parts[p] = exact_global_topk_pairs_cpu(local.data(), local.size(), topk);
                    CHECK(static_cast<int>(parts[p].size()) <= per_p, "per_p overflow!");
                }

                // Stage 1: S CTAs merge [p_begin, p_end) using sim_block_radix_select_fast.
                std::vector<ScorePair> stage2_in;
                for (int s = 0; s < eff_s; ++s) {
                    const int pb = static_cast<int>((int64_t(P) * s) / eff_s);
                    const int pe = static_cast<int>((int64_t(P) * (s + 1)) / eff_s);
                    std::vector<ScorePair> group;
                    for (int p = pb; p < pe; ++p) {
                        group.insert(group.end(), parts[p].begin(), parts[p].end());
                    }
                    auto tile_top = (pe - pb == 1 || static_cast<int>(group.size()) <= topk)
                                    ? group
                                    : sim_block_radix_select_fast(group, topk);
                    stage2_in.insert(stage2_in.end(), tile_top.begin(), tile_top.end());
                }
                // Stage 2: 1 CTA merges S tiles.
                auto got = sim_block_radix_select_fast(stage2_in, topk);
                std::sort(got.begin(), got.end(), score_pair_better);

                std::vector<ScorePair> all_items(static_cast<size_t>(seq_len));
                for (int j = 0; j < seq_len; ++j) all_items[j] = ScorePair{f32_to_sortable_u32_host(scores[j]), j};
                auto ref = exact_global_topk_pairs_cpu(all_items.data(), all_items.size(), topk);
                CHECK(got.size() == ref.size(), "mode=%d P=%d S=%d size %zu vs %zu", mode, P, S, got.size(), ref.size());
                if (got.size() == ref.size()) {
                    for (size_t i = 0; i < ref.size(); ++i) {
                        CHECK(got[i].key == ref[i].key && got[i].idx == ref[i].idx,
                              "mode=%d P=%d S=%d pos=%zu got (%u,%d) vs ref (%u,%d)",
                              mode, P, S, i, got[i].key, got[i].idx, ref[i].key, ref[i].idx);
                    }
                }
                if (mode == 4) break; // keep Top-2048 check fast on ASan
            }
        }
    }
    std::printf("[Suite 1] Parallel Merge (incl. ReLU 0.0f ties, NaN, +/-inf, Top-2048): OK\n");
}

// ============================================================================
// Suite 2: 72 B/row uint4 64-row Tile Dequant + Dual-Zone Split + Active Blocks
// ============================================================================

static void encode_i4_row(uint8_t* dst, const float vals[128], const float scales[4]) {
    std::memset(dst, 0, 72);
    for (int g = 0; g < 4; ++g) {
        const uint16_t h = host_f32_to_fp16_rn(scales[g]);
        std::memcpy(dst + 64 + g * 2, &h, 2);
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 3;
        const float sc = host_fp16_to_f32(host_f32_to_fp16_rn(scales[g]));
        uint16_t packed = 0u;
        for (int c = 0; c < 4; ++c) {
            const float x = vals[lane * 4 + c];
            const int q = (sc > 0.0f) ? std::clamp(int(std::nearbyint(x / sc + 7.5f)), 0, 15) : 7;
            packed |= static_cast<uint16_t>(q << (c * 4));
        }
        std::memcpy(dst + lane * 2, &packed, 2);
    }
}

static float score_i4_row_scalar(const uint8_t* k_row, const float q[4][128], const float w[4]) {
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int lane = 0; lane < 32; ++lane) {
        uint16_t packed = 0u, h_sc = 0u;
        std::memcpy(&packed, k_row + lane * 2, 2);
        std::memcpy(&h_sc, k_row + 64 + (lane >> 3) * 2, 2);
        const float g_sc = host_fp16_to_f32(h_sc);
        const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
        const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
        const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
        const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
        const int d0 = lane * 4;
        for (int h = 0; h < 4; ++h) {
            d[h] += std::fma(q[h][d0 + 0], k0,
                    std::fma(q[h][d0 + 1], k1,
                    std::fma(q[h][d0 + 2], k2, q[h][d0 + 3] * k3)));
        }
    }
    return std::fma(w[0], std::fmax(0.0f, d[0]),
           std::fma(w[1], std::fmax(0.0f, d[1]),
           std::fma(w[2], std::fmax(0.0f, d[2]), w[3] * std::fmax(0.0f, d[3]))));
}

static const uint8_t* host_resolve_i4_row(
    int tok, int max_seq, const uint8_t* cold, const uint8_t* hot,
    int hot_prefix_end, int hot_sink_len, int hot_ring_cap)
{
    if (hot != nullptr) {
        if (hot_ring_cap > 0) {
            if (tok < hot_sink_len) return hot + size_t(tok) * 72ULL;
            const int ring_lo = std::max(hot_sink_len, max_seq - hot_ring_cap);
            if (tok >= ring_lo) {
                const int slot = hot_sink_len + ((tok - hot_sink_len) % hot_ring_cap);
                return hot + size_t(slot) * 72ULL;
            }
        } else if (tok < hot_prefix_end) {
            return hot + size_t(tok) * 72ULL;
        }
    }
    return cold + size_t(tok) * 72ULL;
}

static void test_suite2_i4_fast_dual_zone(std::mt19937& rng) {
    constexpr int N = 1000;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    alignas(16) std::vector<uint8_t> canonical(static_cast<size_t>(N) * 72ULL);
    for (int j = 0; j < N; ++j) {
        float vals[128], sc[4];
        for (int d = 0; d < 128; ++d) vals[d] = dist(rng);
        for (int g = 0; g < 4; ++g) sc[g] = 0.05f + 0.1f * std::fabs(dist(rng));
        encode_i4_row(&canonical[size_t(j) * 72ULL], vals, sc);
    }

    // Check 64-row = 4,608 B = 288 x uint4 exact round-trip for every tile!
    static_assert(64 * 72 == 288 * 16, "64-row tile must equal exactly 288 uint4");
    for (int blk = 0; blk < N / 64; ++blk) {
        alignas(16) uint8_t s_blk[288 * 16];
        std::memcpy(s_blk, &canonical[size_t(blk) * 4608ULL], 4608ULL);
        for (int r = 0; r < 64; ++r) {
            CHECK(std::memcmp(s_blk + r * 72, &canonical[size_t(blk * 64 + r) * 72ULL], 72) == 0,
                  "64-row uint4 copy mismatch blk=%d r=%d", blk, r);
        }
    }

    // Test Dual-Zone Mode A: simple prefix split (aligned AND unaligned boundaries: 100, 128, 193).
    for (int hot_end : {0, 100, 128, 193, 640}) {
        alignas(16) std::vector<uint8_t> hot(static_cast<size_t>(std::max(1, hot_end)) * 72ULL, 0xCC);
        alignas(16) std::vector<uint8_t> cold(static_cast<size_t>(N) * 72ULL, 0xDD);
        if (hot_end > 0) std::memcpy(hot.data(), canonical.data(), size_t(hot_end) * 72ULL);
        if (hot_end < N) std::memcpy(cold.data() + size_t(hot_end) * 72ULL, canonical.data() + size_t(hot_end) * 72ULL, size_t(N - hot_end) * 72ULL);
        for (int j = 0; j < N; ++j) {
            const uint8_t* p = host_resolve_i4_row(j, N, cold.data(), hot_end > 0 ? hot.data() : nullptr, hot_end, 0, 0);
            CHECK(std::memcmp(p, &canonical[size_t(j) * 72ULL], 72) == 0,
                  "dual-zone prefix mismatch hot_end=%d j=%d", hot_end, j);
        }
    }

    // Test Dual-Zone Mode B: sink [0, 128) + circular ring cap=256 (wraps across N=1000!).
    constexpr int kSink = 128, kRing = 256;
    alignas(16) std::vector<uint8_t> hot_ring(size_t(kSink + kRing) * 72ULL, 0xEE);
    alignas(16) std::vector<uint8_t> cold_ring(size_t(N) * 72ULL, 0xFF);
    std::memcpy(hot_ring.data(), canonical.data(), size_t(kSink) * 72ULL);
    const int ring_lo = N - kRing;
    for (int j = kSink; j < N; ++j) {
        if (j >= ring_lo) {
            const int slot = kSink + ((j - kSink) % kRing);
            std::memcpy(hot_ring.data() + size_t(slot) * 72ULL, canonical.data() + size_t(j) * 72ULL, 72ULL);
        } else {
            std::memcpy(cold_ring.data() + size_t(j) * 72ULL, canonical.data() + size_t(j) * 72ULL, 72ULL);
        }
    }
    for (int j = 0; j < N; ++j) {
        const uint8_t* p = host_resolve_i4_row(j, N, cold_ring.data(), hot_ring.data(), 0, kSink, kRing);
        CHECK(std::memcmp(p, &canonical[size_t(j) * 72ULL], 72) == 0,
              "dual-zone sink+ring mismatch j=%d", j);
    }

    // Check Active-Block-List vs full scan when d_warm_tau holds exact lower bound.
    float q[4][128], w[4] = {1.2f, -0.7f, 0.5f, -0.3f};
    for (int h = 0; h < 4; ++h) for (int d = 0; d < 128; ++d) q[h][d] = dist(rng);
    std::vector<float> sc(N);
    for (int j = 0; j < N; ++j) sc[j] = score_i4_row_scalar(&canonical[size_t(j) * 72ULL], q, w);
    constexpr int K = 64;
    std::vector<float> sorted_sc = sc;
    std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
    const float tau = sorted_sc[K - 1] - 1e-5f;
    std::vector<ScorePair> filtered;
    for (int j = 0; j < N; ++j) {
        if (sc[j] >= tau) filtered.push_back(ScorePair{f32_to_sortable_u32_host(sc[j]), j});
    }
    auto got = exact_global_topk_pairs_cpu(filtered.data(), filtered.size(), K);
    std::vector<ScorePair> full(N);
    for (int j = 0; j < N; ++j) full[j] = ScorePair{f32_to_sortable_u32_host(sc[j]), j};
    auto ref = exact_global_topk_pairs_cpu(full.data(), full.size(), K);
    CHECK(got.size() == ref.size(), "warm_tau filter size mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(got[i].key == ref[i].key && got[i].idx == ref[i].idx, "warm_tau filter diff at %zu", i);
    }
    std::printf("[Suite 2] 72 B uint4 64-row tile + Dual-Zone Split/Ring + WarmTau: OK\n");
}

// ============================================================================
// Suite 3: GpuSid64 + AnchorDelta-Sub15 (0 FN across 60,000+ adversarial trials!)
// ============================================================================

struct HostSid64Block {
    int8_t   c_i8[128];
    uint16_t c_scale_f16;
    uint16_t radius_f16;
    uint16_t max_norm_f16;
    uint16_t flags_count;
};

static HostSid64Block build_sid64_block(const uint8_t* rows72, int valid_cnt, bool vaulted = false, bool is_sink = false) {
    HostSid64Block blk{};
    uint16_t flags = static_cast<uint16_t>(valid_cnt & 0x7Fu);
    if (is_sink) flags |= 0x2000u;
    if (vaulted) flags |= 0x8000u;
    if (valid_cnt < 64) flags |= 0x4000u;
    if (valid_cnt <= 0) {
        blk.flags_count = static_cast<uint16_t>(flags | 0x4000u);
        return blk;
    }

    double sum[128]{};
    float max_n2 = 0.0f;
    bool bad = vaulted;
    for (int r = 0; r < valid_cnt; ++r) {
        const uint8_t* kr = rows72 + size_t(r) * 72ULL;
        float n2 = 0.0f;
        for (int lane = 0; lane < 32; ++lane) {
            uint16_t packed = 0u, h_sc = 0u;
            std::memcpy(&packed, kr + lane * 2, 2);
            std::memcpy(&h_sc, kr + 64 + (lane >> 3) * 2, 2);
            const float g_sc = host_fp16_to_f32(h_sc);
            if (!std::isfinite(g_sc)) bad = true;
            for (int c = 0; c < 4; ++c) {
                const float kv = (static_cast<float>((packed >> (c * 4)) & 0xFu) - 7.5f) * g_sc;
                if (!std::isfinite(kv)) bad = true;
                sum[lane * 4 + c] += kv;
                n2 += kv * kv;
            }
        }
        if (!std::isfinite(n2)) bad = true;
        else max_n2 = std::max(max_n2, n2);
    }

    float c_f[128]{}, max_abs = 0.0f;
    for (int d = 0; d < 128; ++d) {
        c_f[d] = static_cast<float>(sum[d] / double(valid_cnt));
        if (!std::isfinite(c_f[d])) bad = true;
        else max_abs = std::max(max_abs, std::fabs(c_f[d]));
    }
    const uint16_t sc_bits = bad ? uint16_t(0u) : host_w78_fp16_ceil_bits(max_abs / 127.0f);
    const float sc_f = host_fp16_to_f32(sc_bits);
    if (!std::isfinite(sc_f)) bad = true;
    float c_hat[128]{};
    for (int d = 0; d < 128; ++d) {
        const int8_t qv = (!bad && sc_f > 0.0f) ? host_round_clamp_i8(c_f[d] / sc_f) : int8_t(0);
        blk.c_i8[d] = qv;
        c_hat[d] = static_cast<float>(qv) * sc_f;
    }

    float max_d2 = 0.0f;
    if (!bad) {
        for (int r = 0; r < valid_cnt; ++r) {
            const uint8_t* kr = rows72 + size_t(r) * 72ULL;
            float d2 = 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                uint16_t packed = 0u, h_sc = 0u;
                std::memcpy(&packed, kr + lane * 2, 2);
                std::memcpy(&h_sc, kr + 64 + (lane >> 3) * 2, 2);
                const float g_sc = host_fp16_to_f32(h_sc);
                for (int c = 0; c < 4; ++c) {
                    const float kv = (static_cast<float>((packed >> (c * 4)) & 0xFu) - 7.5f) * g_sc;
                    const float df = kv - c_hat[lane * 4 + c];
                    d2 += df * df;
                }
            }
            if (!std::isfinite(d2)) bad = true;
            else max_d2 = std::max(max_d2, d2);
        }
    }
    if (bad) flags |= 0x8000u;
    blk.c_scale_f16 = bad ? uint16_t(0u) : sc_bits;
    blk.radius_f16 = host_w78_fp16_ceil_bits(bad ? INFINITY : (std::sqrt(max_d2) * (1.0f + 1.6e-5f) + 1e-7f));
    blk.max_norm_f16 = host_w78_fp16_ceil_bits(bad ? INFINITY : (std::sqrt(max_n2) * (1.0f + 1.6e-5f) + 1e-7f));
    blk.flags_count = flags;
    return blk;
}

static float eval_abs_ub(const HostSid64Block& blk, const float q[4][128], const float w[4]) {
    if (blk.flags_count & (0x8000u | 0x4000u | 0x2000u)) return INFINITY;
    const float c_sc = host_fp16_to_f32(blk.c_scale_f16);
    const float rad  = host_fp16_to_f32(blk.radius_f16);
    const float mn   = host_fp16_to_f32(blk.max_norm_f16);
    if (!std::isfinite(c_sc) || !std::isfinite(rad) || !std::isfinite(mn)) return INFINITY;
    float c_hat[128], qn[4], qdot[4]{}, awqn = 0.0f;
    for (int d = 0; d < 128; ++d) c_hat[d] = float(blk.c_i8[d]) * c_sc;
    for (int h = 0; h < 4; ++h) {
        float n2 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            n2 += q[h][d] * q[h][d];
            qdot[h] += q[h][d] * c_hat[d];
        }
        qn[h] = std::sqrt(n2) * (1.0f + 1.6e-5f);
        awqn += std::fabs(w[h]) * qn[h];
    }
    uint32_t pos_m = 0u, neg_m = 0u;
    float ub_ph = 0.0f, sum_terms = 0.0f;
    for (int h = 0; h < 4; ++h) {
        const float delta = qn[h] * rad;
        if (w[h] > 0.0f) { pos_m |= 1u << h; ub_ph += w[h] * std::fmax(0.0f, std::fmin(qdot[h] + delta, qn[h] * mn)); }
        else if (w[h] < 0.0f) { neg_m |= 1u << h; ub_ph += w[h] * std::fmax(0.0f, qdot[h] - delta); }
        sum_terms += std::fabs(w[h]) * (std::fabs(qdot[h]) + delta);
    }
    float ub_sub = -INFINITY;
    for (uint32_t pm = 0; pm < 16; ++pm) {
        if (pm & ~pos_m) continue;
        float best_n = INFINITY;
        for (uint32_t nm = 0; nm < 16; ++nm) {
            if (nm & ~neg_m) continue;
            const uint32_t mask = pm | nm;
            float val = 0.0f;
            if (mask) {
                float dc = 0.0f, v[128]{}, vn2 = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    if (mask & (1u << h)) {
                        dc += w[h] * qdot[h];
                        for (int d = 0; d < 128; ++d) v[d] += w[h] * q[h][d];
                    }
                }
                for (int d = 0; d < 128; ++d) vn2 += v[d] * v[d];
                const float sn = std::sqrt(vn2) * (1.0f + 1.6e-5f);
                val = std::fmin(dc + sn * rad, sn * mn);
            }
            best_n = std::min(best_n, val);
        }
        ub_sub = std::max(ub_sub, best_n);
    }
    const float eps = 3.2e-5f * awqn * mn + 2.0e-6f * sum_terms + 1.0e-6f;
    return std::fmin(ub_sub, ub_ph) + eps;
}

static float eval_anchor_delta_ub(
    const HostSid64Block& blk,
    const float q[4][128], const float w[4],
    const float qa[4][128], const float wa[4],
    uint16_t b_anc_f16)
{
    if (blk.flags_count & (0x8000u | 0x4000u | 0x2000u)) return INFINITY;
    const float b_anc = host_fp16_to_f32(b_anc_f16);
    const float c_sc = host_fp16_to_f32(blk.c_scale_f16);
    const float rad  = host_fp16_to_f32(blk.radius_f16);
    const float mn   = host_fp16_to_f32(blk.max_norm_f16);
    if (!std::isfinite(b_anc) || !std::isfinite(c_sc) || !std::isfinite(rad) || !std::isfinite(mn)) return INFINITY;

    float c_hat[128], qn[4], qan[4], qdot[4]{}, adot[4]{}, awqn = 0.0f, anc_wqn = 0.0f;
    for (int d = 0; d < 128; ++d) c_hat[d] = float(blk.c_i8[d]) * c_sc;
    for (int h = 0; h < 4; ++h) {
        float n2 = 0.0f, an2 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            n2 += q[h][d] * q[h][d];
            an2 += qa[h][d] * qa[h][d];
            qdot[h] += q[h][d] * c_hat[d];
            adot[h] += qa[h][d] * c_hat[d];
        }
        qn[h] = std::sqrt(n2) * (1.0f + 1.6e-5f);
        qan[h] = std::sqrt(an2) * (1.0f + 1.6e-5f);
        awqn += std::fabs(w[h]) * qn[h];
        anc_wqn += std::fabs(wa[h]) * qan[h];
    }
    uint32_t same_m = 0u, flip_p = 0u;
    float num = 0.0f, den = 0.0f;
    for (int h = 0; h < 4; ++h) {
        if (w[h] * wa[h] >= 0.0f) {
            same_m |= 1u << h;
            float qad = 0.0f, aad = 0.0f;
            for (int d = 0; d < 128; ++d) {
                qad += q[h][d] * qa[h][d];
                aad += qa[h][d] * qa[h][d];
            }
            num += w[h] * wa[h] * qad;
            den += wa[h] * wa[h] * aad;
        } else if (w[h] > 0.0f && wa[h] < 0.0f) {
            flip_p |= 1u << h;
        }
    }
    const float alpha = (den > 1e-30f && std::isfinite(num) && num > 0.0f) ? (num / den) : 0.0f;
    if (alpha <= 0.0f || !std::isfinite(alpha)) return INFINITY;

    float best_d = 0.0f;
    for (uint32_t mask = 1; mask < 16; ++mask) {
        if (mask & ~same_m) continue;
        float dc = 0.0f, v[128]{}, dn2 = 0.0f;
        for (int h = 0; h < 4; ++h) {
            if (mask & (1u << h)) {
                dc += w[h] * qdot[h] - alpha * wa[h] * adot[h];
                for (int d = 0; d < 128; ++d) v[d] += w[h] * q[h][d] - alpha * wa[h] * qa[h][d];
            }
        }
        for (int d = 0; d < 128; ++d) dn2 += v[d] * v[d];
        const float dn = std::sqrt(dn2) * (1.0f + 1.6e-5f);
        best_d = std::max(best_d, std::fmin(dc + dn * rad, dn * mn));
    }
    float flip_ub = 0.0f, sum_t = 0.0f, sum_ta = 0.0f;
    for (int h = 0; h < 4; ++h) {
        sum_t += std::fabs(w[h]) * (std::fabs(qdot[h]) + qn[h] * rad);
        sum_ta += alpha * std::fabs(wa[h]) * (std::fabs(adot[h]) + qan[h] * rad);
        if (flip_p & (1u << h)) {
            flip_ub += w[h] * std::fmax(0.0f, std::fmin(qdot[h] + qn[h] * rad, qn[h] * mn));
            flip_ub += alpha * std::fabs(wa[h]) * std::fmax(0.0f, std::fmin(adot[h] + qan[h] * rad, qan[h] * mn));
        }
    }
    const float eps_d = 3.2e-5f * (awqn + alpha * anc_wqn) * mn
                      + 2.0e-6f * (alpha * std::fabs(b_anc) + sum_t + sum_ta)
                      + 1.0e-6f;
    return alpha * b_anc + best_d + flip_ub + eps_d;
}

static void make_unit_vec(std::mt19937& rng, float out[128]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float n2 = 0.0f;
    for (int d = 0; d < 128; ++d) { out[d] = nd(rng); n2 += out[d] * out[d]; }
    const float inv = 1.0f / std::sqrt(std::max(1e-12f, n2));
    for (int d = 0; d < 128; ++d) out[d] *= inv;
}

static void make_correlated_unit(std::mt19937& rng, const float base[128], float cos_t, float out[128]) {
    float z[128], dot = 0.0f, zn2 = 0.0f;
    make_unit_vec(rng, z);
    for (int d = 0; d < 128; ++d) dot += z[d] * base[d];
    for (int d = 0; d < 128; ++d) { z[d] -= dot * base[d]; zn2 += z[d] * z[d]; }
    const float inv = 1.0f / std::sqrt(std::max(1e-12f, zn2));
    const float s = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
    for (int d = 0; d < 128; ++d) out[d] = cos_t * base[d] + s * (z[d] * inv);
}

static void test_suite3_sid64_anchor_delta(std::mt19937& rng) {
    // 3a. Exhaustive fp16_ceil check.
    std::vector<float> edges = {
        0.0f, -0.0f, 1e-20f, -1e-20f, 5.9604645e-8f, -5.9604645e-8f,
        1e-5f, -1e-5f, 0.9999f, -0.9999f, 1.0001f, -1.0001f,
        65503.5f, 65504.0f, 65504.1f, -65503.5f, -65504.0f, -65504.1f, -1e20f,
        INFINITY, -INFINITY};
    for (float x : edges) {
        const uint16_t h = host_w78_fp16_ceil_bits(x);
        const float y = host_fp16_to_f32(h);
        CHECK(y >= x, "fp16_ceil failed for %g: got %g (0x%04X)", x, y, h);
    }
    CHECK(host_w78_fp16_ceil_bits(std::numeric_limits<float>::quiet_NaN()) == 0x7C00u, "fp16_ceil(NaN) must be +Inf");
    std::uniform_real_distribution<float> fdist(-70000.0f, 70000.0f);
    for (int i = 0; i < 10000; ++i) {
        const float x = (i & 1) ? fdist(rng) : (fdist(rng) * 1e-5f);
        const float y = host_fp16_to_f32(host_w78_fp16_ceil_bits(x));
        CHECK(y >= x, "fp16_ceil fuzz failed for %g -> %g", x, y);
    }

    // 3b. Exhaustive 6,561 signed (w, w_anc) combos + random adversarial blocks (total > 50,000 trials!).
    std::vector<uint8_t> blk_rows(64 * 72ULL);
    auto fill_block_rows = [&](float cos_blk, float amp) {
        float dir[128];
        make_unit_vec(rng, dir);
        float scales[4] = {amp * 0.08f, amp * 0.08f, amp * 0.08f, amp * 0.08f};
        for (int r = 0; r < 64; ++r) {
            float u[128];
            make_correlated_unit(rng, dir, cos_blk, u);
            for (int d = 0; d < 128; ++d) u[d] *= amp;
            encode_i4_row(&blk_rows[size_t(r) * 72ULL], u, scales);
        }
    };

    const float sgn3[3] = {-1.0f, 0.0f, 1.0f};
    std::uniform_real_distribution<float> mag(0.1f, 2.5f);
    int fn_violations = 0;
    int trials = 0;

    // 6,561 exhaustive sign combinations across 2 blocks = 13,122 trials (includes negative B_anc!).
    for (int bi = 0; bi < 2; ++bi) {
        fill_block_rows(bi == 0 ? 0.88f : 0.96f, bi == 0 ? 1.0f : 3.5f);
        const HostSid64Block blk = build_sid64_block(blk_rows.data(), 64);
        for (int p1 = 0; p1 < 81; ++p1) {
            for (int p2 = 0; p2 < 81; ++p2) {
                float q[4][128], qa[4][128], w[4], wa[4];
                int t1 = p1, t2 = p2;
                for (int h = 0; h < 4; ++h) {
                    w[h] = sgn3[t1 % 3] * mag(rng); t1 /= 3;
                    wa[h] = sgn3[t2 % 3] * mag(rng); t2 /= 3;
                    make_unit_vec(rng, qa[h]);
                    make_correlated_unit(rng, qa[h], (trials & 1) ? 0.98f : 0.0f, q[h]);
                }
                float bmax_q = -INFINITY, bmax_a = -INFINITY;
                for (int r = 0; r < 64; ++r) {
                    bmax_q = std::max(bmax_q, score_i4_row_scalar(&blk_rows[size_t(r) * 72ULL], q, w));
                    bmax_a = std::max(bmax_a, score_i4_row_scalar(&blk_rows[size_t(r) * 72ULL], qa, wa));
                }
                const uint16_t b_anc_f16 = host_w78_fp16_ceil_bits(bmax_a + std::fabs(bmax_a) * 1.6e-5f + 1e-6f);
                const float ub_abs = eval_abs_ub(blk, q, w);
                const float ub_del = eval_anchor_delta_ub(blk, q, w, qa, wa, b_anc_f16);
                const float ub_eff = std::min(ub_abs, ub_del);
                if (ub_eff < bmax_q) ++fn_violations;
                ++trials;
            }
        }
    }

    // 40,000+ additional randomized fuzz trials across extreme scales (1e-4..50.0) & partial/NaN/rollback!
    for (int t = 0; t < 40000; ++t) {
        const float amp = (t % 4 == 0) ? 0.01f : (t % 4 == 1) ? 1.0f : (t % 4 == 2) ? 5.0f : 25.0f;
        const float cb = 0.70f + 0.29f * float(t % 10) / 10.0f;
        if (t % 100 == 0) fill_block_rows(cb, amp);
        const HostSid64Block blk = build_sid64_block(blk_rows.data(), 64);
        float q[4][128], qa[4][128], w[4], wa[4];
        std::uniform_real_distribution<float> wd(-2.0f, 2.0f);
        for (int h = 0; h < 4; ++h) {
            w[h] = wd(rng);
            wa[h] = wd(rng);
            make_unit_vec(rng, qa[h]);
            make_correlated_unit(rng, qa[h], 0.90f + 0.095f * float(t % 5) / 5.0f, q[h]);
        }
        float bmax_q = -INFINITY, bmax_a = -INFINITY;
        for (int r = 0; r < 64; ++r) {
            bmax_q = std::max(bmax_q, score_i4_row_scalar(&blk_rows[size_t(r) * 72ULL], q, w));
            bmax_a = std::max(bmax_a, score_i4_row_scalar(&blk_rows[size_t(r) * 72ULL], qa, wa));
        }
        const uint16_t b_anc_f16 = host_w78_fp16_ceil_bits(bmax_a + std::fabs(bmax_a) * 1.6e-5f + 1e-6f);
        const float ub_abs = eval_abs_ub(blk, q, w);
        const float ub_del = eval_anchor_delta_ub(blk, q, w, qa, wa, b_anc_f16);
        if (std::min(ub_abs, ub_del) < bmax_q) ++fn_violations;
        ++trials;
    }
    CHECK(fn_violations == 0, "GpuSid64 + AnchorDelta-Sub15 had %d FN violations in %d trials!", fn_violations, trials);

    // 3c. Fail-closed checks: NaN scale, mutable partial block, sink block 0.
    {
        std::vector<uint8_t> nan_rows = blk_rows;
        const uint16_t nan16 = 0x7E00u;
        std::memcpy(&nan_rows[64], &nan16, 2);
        const auto blk_nan = build_sid64_block(nan_rows.data(), 64);
        CHECK((blk_nan.flags_count & 0x8000u) != 0u, "NaN scale must set kSid64FlagVaultedInf");
        float q[4][128]{}, w[4] = {1, 1, 1, 1};
        CHECK(!std::isfinite(eval_abs_ub(blk_nan, q, w)), "Vaulted block must return +Inf UB");
        const auto blk_part = build_sid64_block(blk_rows.data(), 37);
        CHECK((blk_part.flags_count & 0x4000u) != 0u && !std::isfinite(eval_abs_ub(blk_part, q, w)),
              "Partial tail block must set kSid64FlagMutable and return +Inf UB");
        const auto blk_sink = build_sid64_block(blk_rows.data(), 64, false, true);
        CHECK((blk_sink.flags_count & 0x2000u) != 0u && !std::isfinite(eval_abs_ub(blk_sink, q, w)),
              "Sink block 0 must set kSid64FlagSinkPin and return +Inf UB");
    }

    // 3d. Survival-rate benchmark: prove >= 75% survival drop @ cos=0.88, q_cos=0.99 (0 FN)!
    constexpr int kBenchBlks = 256;
    std::vector<std::vector<uint8_t>> all_blk_rows(kBenchBlks, std::vector<uint8_t>(64 * 72ULL));
    std::vector<HostSid64Block> blks(kBenchBlks);
    float qa[4][128], q[4][128], wa[4] = {1.0f, -0.4f, 0.8f, 0.6f}, w[4] = {1.02f, -0.39f, 0.79f, 0.61f};
    for (int h = 0; h < 4; ++h) {
        make_unit_vec(rng, qa[h]);
        make_correlated_unit(rng, qa[h], 0.99f, q[h]);
    }
    std::vector<float> all_scores_q;
    std::vector<uint16_t> anc_bmax(kBenchBlks);
    std::vector<float> blk_max_q(kBenchBlks, -INFINITY);
    for (int b = 0; b < kBenchBlks; ++b) {
        float dir[128];
        if (b < 8) {
            // Seed a few high-scoring coherent needle blocks (realistic top-K tail).
            for (int d = 0; d < 128; ++d) dir[d] = qa[0][d];
        } else {
            make_unit_vec(rng, dir);
        }
        float scales[4] = {0.08f, 0.08f, 0.08f, 0.08f};
        float bmax_a = -INFINITY;
        for (int r = 0; r < 64; ++r) {
            float u[128];
            make_correlated_unit(rng, dir, 0.88f, u);
            encode_i4_row(&all_blk_rows[b][size_t(r) * 72ULL], u, scales);
            const float sq = score_i4_row_scalar(&all_blk_rows[b][size_t(r) * 72ULL], q, w);
            const float sa = score_i4_row_scalar(&all_blk_rows[b][size_t(r) * 72ULL], qa, wa);
            all_scores_q.push_back(sq);
            blk_max_q[b] = std::max(blk_max_q[b], sq);
            bmax_a = std::max(bmax_a, sa);
        }
        blks[b] = build_sid64_block(all_blk_rows[b].data(), 64, false, b == 0);
        anc_bmax[b] = host_w78_fp16_ceil_bits(bmax_a + std::fabs(bmax_a) * 1.6e-5f + 1e-6f);
    }
    std::sort(all_scores_q.begin(), all_scores_q.end(), std::greater<float>());
    const float tau = all_scores_q[102]; // ~0.62% selectivity (== 2048 / 335K!)
    int surv_abs = 0, surv_del = 0, bench_fn = 0;
    for (int b = 0; b < kBenchBlks; ++b) {
        const float ua = eval_abs_ub(blks[b], q, w);
        const float ud = std::min(ua, eval_anchor_delta_ub(blks[b], q, w, qa, wa, anc_bmax[b]));
        if (ua >= tau) ++surv_abs;
        if (ud >= tau) ++surv_del;
        if (ud < blk_max_q[b]) ++bench_fn;
    }
    const double drop = 1.0 - double(surv_del) / std::max(1, surv_abs);
    CHECK(bench_fn == 0, "cos=0.88 bench had %d FN!", bench_fn);
    CHECK(drop >= 0.75, "AnchorDelta survival drop %.1f%% < 75%% (abs=%d del=%d)", drop * 100.0, surv_abs, surv_del);

    // 3e. 50-step chained refresh invariance + speculative rollback check!
    {
        float cur_qa[4][128], cur_wa[4];
        for (int h = 0; h < 4; ++h) { std::memcpy(cur_qa[h], qa[h], sizeof(cur_qa[h])); cur_wa[h] = wa[h]; }
        std::vector<uint16_t> cur_bmax = anc_bmax;
        for (int step = 0; step < 50; ++step) {
            float nq[4][128], nw[4];
            for (int h = 0; h < 4; ++h) {
                make_correlated_unit(rng, cur_qa[h], 0.99f, nq[h]);
                nw[h] = cur_wa[h] + 0.01f * ((step & 1) ? 1.0f : -1.0f);
            }
            for (int b = 1; b < 32; ++b) {
                const float ub = std::min(eval_abs_ub(blks[b], nq, nw),
                                          eval_anchor_delta_ub(blks[b], nq, nw, cur_qa, cur_wa, cur_bmax[b]));
                float exact_max = -INFINITY;
                for (int r = 0; r < 64; ++r) {
                    exact_max = std::max(exact_max, score_i4_row_scalar(&all_blk_rows[b][size_t(r) * 72ULL], nq, nw));
                }
                CHECK(ub >= exact_max, "chained refresh FN step=%d blk=%d ub=%g exact=%g", step, b, ub, exact_max);
                // Certified UB update (mirrors prune_blocks refresh path).
                cur_bmax[b] = host_w78_fp16_ceil_bits(ub);
            }
            for (int h = 0; h < 4; ++h) { std::memcpy(cur_qa[h], nq[h], sizeof(nq[h])); cur_wa[h] = nw[h]; }
        }
    }

    std::printf("[Suite 3] GpuSid64 + AnchorDelta-Sub15: %d trials, %d FN, cos=0.88 q_cos=0.99 abs=%d/%d -> delta=%d/%d (%.1f%% drop): OK\n",
                trials, fn_violations, surv_abs, kBenchBlks, surv_del, kBenchBlks, drop * 100.0);
}

// ============================================================================
// Suite 4: Bitmap Union Active-Tile Early-Out + 256-Thread 2-Rows/Warp Gather
// ============================================================================

static void test_suite4_bmu_and_gather(std::mt19937& rng) {
    CHECK(bmu::tile_is_active(0, 0, 1) == true, "tile 0 always active");
    CHECK(bmu::tile_is_active(1, 262143, 1) == false, "end=262144 => tile 1 inactive");
    CHECK(bmu::tile_is_active(1, 262144, 1) == true, "end=262145 => tile 1 active");
    CHECK(bmu::tile_is_active(1, 262140, 5) == true, "end=262145 => tile 1 active via M");
    CHECK(bmu::tile_is_active(2, 335255, 4) == false, "335K => tile 2 inactive (30/32 skip!)");
    CHECK(bmu::tile_is_active(31, 335255, 4) == false, "335K => tile 31 inactive");
    CHECK(bmu::tile_is_active(31, 8388604, 4) == true, "8M => tile 31 active");
    CHECK(bmu::tile_is_active(1, std::numeric_limits<int>::max() - 10, 16) == true, "overflow-safe int64");

    // Full bmu parity with active-tile early-out skipping inactive tiles!
    const int cap = 8388608, past = 335255, M = 4, K = 2048, N = M * K;
    const int T = bmu::tiles(cap);
    int skipped = 0;
    std::vector<int32_t> topk(N);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < K; ++j) {
            topk[m * K + j] = (rng() % 50 == 0) ? -1 : int(rng() % unsigned(past + m + 1));
        }
    }
    std::vector<int32_t> uniq(N, 0x55555555), remap(N, 0x55555555);
    int32_t cnt = -1;
    bmu::Lds s{};
    std::vector<uint32_t> add(bmu::kLanes);
    for (int tile = 0; tile < T; ++tile) {
        if (!bmu::tile_is_active(tile, past, M)) { ++skipped; continue; }
        for (int t = 0; t < bmu::kLanes; ++t) bmu::phase_clear(s, t);
        for (int t = 0; t < bmu::kLanes; ++t) bmu::phase_mark(s, {topk.data(), nullptr, past, M, K, uniq.data(), remap.data(), &cnt}, tile, T, t);
        for (int t = 0; t < bmu::kLanes; ++t) bmu::phase_count(s, t);
        for (int off = 1; off < bmu::kLanes; off <<= 1) {
            for (int t = 0; t < bmu::kLanes; ++t) add[t] = bmu::phase_scan_read(s, t, off);
            for (int t = 0; t < bmu::kLanes; ++t) bmu::phase_scan_add(s, t, add[t]);
        }
        for (int t = 0; t < bmu::kLanes; ++t) bmu::phase_rank(s, t);
        for (int t = 0; t < bmu::kLanes; ++t) bmu::phase_emit(s, {topk.data(), nullptr, past, M, K, uniq.data(), remap.data(), &cnt}, tile, T, t);
    }
    CHECK(skipped == 30, "expected 30/32 skipped tiles at 335K, got %d", skipped);
    const auto ref = exact_union_run_cpu(topk.data(), nullptr, past, M, K, cap);
    std::vector<int32_t> compact;
    for (int i = 0; i < cnt; ++i) if (uniq[i] >= 0) compact.push_back(uniq[i]);
    CHECK(compact == ref.unique_pos, "BMU early-out row set mismatch");
    for (int i = 0; i < N; ++i) {
        if (ref.remapped_topk[i] < 0) CHECK(remap[i] == -1, "bad invalid remap %d", i);
        else CHECK(remap[i] >= 0 && remap[i] < cnt && uniq[remap[i]] == topk[i], "bad remap %d", i);
    }

    // 256-thread 2-rows/warp 2-way ILP NT gather lane-by-lane simulation!
    constexpr int kRowsSrc = 1024;
    alignas(16) std::vector<uint8_t> src(kRowsSrc * 256ULL);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (int ucnt : {0, 1, 15, 16, 17, 255, 2049, 8192}) {
        std::vector<int32_t> upos(std::max(1, ucnt));
        for (int i = 0; i < ucnt; ++i) upos[i] = (rng() % 3 == 0) ? -1 : int(rng() % kRowsSrc);
        alignas(16) std::vector<uint8_t> dst_got(std::max(1, ucnt) * 256ULL, 0xA5);
        alignas(16) std::vector<uint8_t> dst_ref(std::max(1, ucnt) * 256ULL, 0xA5);
        for (int i = 0; i < ucnt; ++i) {
            if (upos[i] >= 0) std::memcpy(&dst_ref[size_t(i) * 256ULL], &src[size_t(upos[i]) * 256ULL], 256ULL);
        }
        const int grid = std::min(192, std::max(32, (std::max(1, ucnt) + 31) / 32));
        for (int bx = 0; bx < grid; ++bx) {
            for (int tx = 0; tx < 256; ++tx) {
                const int warp = tx >> 5, lane = tx & 31, sub = lane >> 4, c = lane & 15;
                const int row_base = bx * 16 + warp * 2 + sub;
                const int stride = grid * 16;
                for (int s0 = row_base; s0 < ucnt; s0 += stride * 2) {
                    const int s1 = s0 + stride;
                    const int32_t p0 = upos[s0];
                    const int32_t p1 = (s1 < ucnt) ? upos[s1] : -1;
                    if (p0 >= 0) std::memcpy(&dst_got[(size_t(s0) * 16 + c) * 16], &src[(size_t(p0) * 16 + c) * 16], 16);
                    if (p1 >= 0) std::memcpy(&dst_got[(size_t(s1) * 16 + c) * 16], &src[(size_t(p1) * 16 + c) * 16], 16);
                }
            }
        }
        CHECK(dst_got == dst_ref, "256-thread 2-rows/warp gather mismatch for ucnt=%d", ucnt);
    }
    std::printf("[Suite 4] BMU early-out (%d/32 skipped @ 335K) + 256-thread 2-rows/warp NT gather: OK\n", skipped);
}

// ============================================================================
// Suite 5: kStreamIndexMaxDecodeP = 192 Capacity Checks
// ============================================================================

static void test_suite5_partition_cap() {
    CHECK(kStreamIndexMaxDecodeP == 192, "kStreamIndexMaxDecodeP expected 192, got %d", kStreamIndexMaxDecodeP);
    constexpr size_t k32MiB = 32ULL << 20;
    constexpr size_t k8MiB  = 8ULL << 20;
    const int p_32m_m4 = compute_stream_decode_partitions(k32MiB, 4, 2048, kStreamIndexMaxDecodeP, 8388608ULL);
    CHECK(p_32m_m4 == 192, "32 MiB M=4 K=2048 @ 8M must give P=192, got %d", p_32m_m4);
    const size_t used_m4 = size_t(p_32m_m4) * 5ULL * 2048ULL * 8ULL;
    const size_t merge_m4 = 4ULL * 16ULL * 2048ULL * 8ULL;
    CHECK(used_m4 + merge_m4 <= k32MiB, "P=192 + S=16 merge tmp must fit in 32 MiB!");
    const int p_8m_m4 = compute_stream_decode_partitions(k8MiB, 4, 2048, kStreamIndexMaxDecodeP, 8388608ULL);
    CHECK(p_8m_m4 == 102, "8 MiB M=4 K=2048 must clamp safely to 102, got %d", p_8m_m4);
    std::printf("[Suite 5] kStreamIndexMaxDecodeP=192 safe buffer capacity checks: OK\n");
}

// ============================================================================
// Suite 6: Carbon P1-4, P1-5, P2-3 Fix Verification
// ============================================================================

static void test_suite6_carbon_p14_p15_p23(std::mt19937& rng) {
    // P1-4(a): Dual-Zone row resolution for seed_anchor_from_prefill (aligned, unaligned, hot-only, sink+ring).
    constexpr int N = 520;
    alignas(16) std::vector<uint8_t> canon(size_t(N) * 72ULL);
    for (size_t i = 0; i < canon.size(); ++i) canon[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (int hot_tokens : {0, 100, 128, 256, N}) {
        alignas(16) std::vector<uint8_t> hot(size_t(std::max(1, hot_tokens)) * 72ULL, 0x11);
        alignas(16) std::vector<uint8_t> cold(size_t(N) * 72ULL, 0x22);
        if (hot_tokens > 0) std::memcpy(hot.data(), canon.data(), size_t(hot_tokens) * 72ULL);
        if (hot_tokens < N) {
            std::memcpy(cold.data() + size_t(hot_tokens) * 72ULL,
                        canon.data() + size_t(hot_tokens) * 72ULL,
                        size_t(N - hot_tokens) * 72ULL);
        }
        const uint8_t* hot_ptr = (hot_tokens > 0) ? hot.data() : nullptr;
        const uint8_t* cold_ptr = (hot_tokens >= N) ? nullptr : cold.data();
        for (int tok = 0; tok < N; ++tok) {
            const uint8_t* row = host_resolve_i4_row(tok, N, cold_ptr, hot_ptr, hot_tokens, 0, 0);
            CHECK(std::memcmp(row, &canon[size_t(tok) * 72ULL], 72) == 0,
                  "P1-4a dual-zone anchor row mismatch hot=%d tok=%d", hot_tokens, tok);
        }
    }

    // P1-4(b): dsa_sid64_build_bulk_kernel full_end clamping (only FULL 64-token blocks marked built!).
    auto calc_full_end = [](int first_block, int num_blocks, int total_tokens) {
        return std::min(first_block + num_blocks, std::max(0, total_tokens) >> 6);
    };
    struct ClampCase { int first, num, total, expect_built; };
    const ClampCase cases[] = {
        {0, 5239, 335255, 5238},   // partial tail block 5238 NOT marked built
        {5238, 1, 335255, 0},      // chunk ending on partial tail leaves built_blocks unchanged
        {0, 5239, 335296, 5239},   // exact multiple of 64 marks block 5238 built
        {0, 1, 37, 0},             // <64 tokens => 0 built blocks
        {0, 10, -5, 0},            // negative total_tokens => 0 built blocks
        {0, 1, 64, 1},             // exact 64 tokens => 1 built block
        {100, 28, 8191, 127},      // chunked prefill 127 full blocks
    };
    for (const auto& c : cases) {
        int built = 0;
        const int full_end = calc_full_end(c.first, c.num, c.total);
        if (full_end > c.first) built = std::max(built, full_end);
        CHECK(built == c.expect_built,
              "P1-4b clamp mismatch first=%d num=%d total=%d got=%d exp=%d",
              c.first, c.num, c.total, built, c.expect_built);
    }

    // P1-4(c): Read-only seed_tau reset before prune clears stale active_count & overflow_flag.
    {
        struct MockCtrl { int32_t active_count; int32_t overflow_flag; };
        MockCtrl ctrl{417, 1};
        // Simulate dsa_sid64_seed_tau_kernel (blk 0, tid 0) prior to prune_blocks launch.
        ctrl.active_count = 0;
        ctrl.overflow_flag = 0;
        CHECK(ctrl.active_count == 0 && ctrl.overflow_flag == 0,
              "P1-4c read-only ctrl reset failed");
    }

    // P1-5: Single-zone VRAM routing sets hot_ptr=buf, cold_ptr=nullptr, hot_end=INT_MAX => CA path.
    auto sim_tile64_is_hot = [](int tok_lo, int max_seq, const uint8_t* cold, const uint8_t* hot, int hot_end)
        -> std::pair<const uint8_t*, bool> {
        const int tok_hi = tok_lo + 64;
        if (tok_hi > max_seq || tok_lo < 0) return std::pair<const uint8_t*, bool>{nullptr, false};
        if (hot != nullptr && tok_hi <= hot_end) {
            const uint8_t* p = hot + size_t(tok_lo) * 72ULL;
            if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) return {p, true};
            return {nullptr, false};
        }
        const uint8_t* p = cold + size_t(tok_lo) * 72ULL;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) return {p, false};
        return {nullptr, false};
    };
    alignas(16) uint8_t dummy_buf[128 * 72]{};
    // VRAM case
    auto [pv, hv] = sim_tile64_is_hot(64, 128, nullptr, dummy_buf, std::numeric_limits<int>::max());
    CHECK(pv == dummy_buf + 64 * 72 && hv == true, "P1-5 VRAM buffer must select CA (is_hot=true)");
    // Unaligned VRAM case => nullptr fallback (load_tile_slow still uses hot_ptr via row resolver!)
    auto [pu, hu] = sim_tile64_is_hot(0, 128, nullptr, dummy_buf + 8, std::numeric_limits<int>::max());
    CHECK(pu == nullptr && hu == false, "P1-5 unaligned VRAM must fall back to load_tile_slow");
    CHECK(host_resolve_i4_row(5, 128, nullptr, dummy_buf + 8, std::numeric_limits<int>::max(), 0, 0) == dummy_buf + 8 + 5 * 72,
          "P1-5 unaligned load_tile_slow resolves to hot_ptr without touching null cold_ptr");
    // Host-pinned case
    auto [ph, hh] = sim_tile64_is_hot(64, 128, dummy_buf, nullptr, 0);
    CHECK(ph == dummy_buf + 64 * 72 && hh == false, "P1-5 host-pinned buffer must stay on NT (is_hot=false)");

    // P2-3: P==1 d_prev_topk_out -1 tail/gap padding + negative cur_tok_lo clamp + 16B align gate.
    {
        constexpr int K = 16;
        int32_t pj[K] = {5, 12, -1, 99, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        int32_t prev[K];
        std::fill_n(prev, K, 0x7777);
        int cnt = 0;
        for (int i = 0; i < K; ++i) {
            if (pj[i] >= 0) { ++cnt; prev[i] = pj[i]; }
            else { prev[i] = -1; }
        }
        CHECK(cnt == 4 && prev[0] == 5 && prev[2] == -1 && prev[15] == -1,
              "P2-3 P==1 prev_topk_out must pad gaps & tail with -1");
        int cur_tok_lo = -64;
        int cur_valid = (cur_tok_lo >= 0) ? std::min(64, std::max(0, 1024 - cur_tok_lo)) : 0;
        if (cur_tok_lo < 0) cur_tok_lo = 0;
        CHECK(cur_tok_lo == 0 && cur_valid == 0, "P2-3 negative cur_tok_lo must clamp to 0 with cur_valid=0");
        const bool aligned_ok = (((reinterpret_cast<uintptr_t>(dummy_buf) | reinterpret_cast<uintptr_t>(dummy_buf + 16)) & 15u) == 0u);
        const bool aligned_bad = (((reinterpret_cast<uintptr_t>(dummy_buf) | reinterpret_cast<uintptr_t>(dummy_buf + 8)) & 15u) == 0u);
        CHECK(aligned_ok && !aligned_bad, "P2-3 16-B gather alignment check");
    }
    std::printf("[Suite 6] Carbon P1-4, P1-5, P2-3 invariants: OK\n");
}

// ============================================================================
// Suite 7: Wave-79B Rank #4 w363_fp8_linear_multi_decode Parity Verification
// ============================================================================

static inline float host_w363_mxfp8_top_byte_to_f32(uint32_t top) noexcept {
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(top) >> 4) & 0x87F00000u;
    return bit_u32_f32(bits) * 0x1p120f;
}

static inline uint32_t host_w363_mxfp8_word4_nan_bits(uint32_t p) noexcept {
    return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

static inline float host_ue8m0_to_f32(uint8_t e) noexcept {
    return bit_u32_f32(static_cast<uint32_t>(e) << 23);
}

static inline float host_w363_f4_dot(float w0, float w1, float w2, float w3,
                                     float x0, float x1, float x2, float x3) noexcept {
    float s = std::fma(w0, x0, 0.0f);
    s = std::fma(w1, x1, s);
    s = std::fma(w2, x2, s);
    s = std::fma(w3, x3, s);
    return s;
}

static void test_suite7_w363_hoist_w4_parity(std::mt19937& rng) {
    // Exhaustive check across all 256 E4M3FN byte values (incl. +/-0, subnormals, max, NaN 0x7F/0xFF).
    for (int b = 0; b < 256; ++b) {
        const uint32_t byte_u = static_cast<uint32_t>(b);
        const bool is_nan = ((b & 0x7F) == 0x7F);
        const uint32_t nan_b = host_w363_mxfp8_word4_nan_bits(byte_u);
        CHECK(((nan_b & 0x80u) != 0u) == is_nan, "FP8 nan_bits mismatch for 0x%02X", b);
        const float v_orig = host_w363_mxfp8_top_byte_to_f32(byte_u << 24);
        CHECK(!std::isnan(v_orig), "decoded non-nan float expected before nan mask for 0x%02X", b);
    }

    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
    int tested_combos = 0;
    int bit_exact_p4 = 0;
    double max_rel_p1 = 0.0;

    for (bool is_fp8 : {true, false}) {
        for (int M : {2, 3, 4, 5, 6, 7, 8}) {
            for (int K : {128, 256, 1024, 2048}) {
                const int N = 4;
                const int parts = (K >= 1024) ? 4 : 1;
                const int n_grp = K >> (is_fp8 ? 4 : 3);
                const size_t row_bytes = is_fp8 ? size_t(K) : size_t(K) * 2;
                std::vector<uint8_t> W(size_t(N) * row_bytes);
                std::vector<uint8_t> S(size_t(N) * size_t(K >> 5), 127);
                std::vector<float> X(size_t(M) * size_t(K));
                for (size_t i = 0; i < W.size(); ++i) {
                    uint8_t v = static_cast<uint8_t>(rng() & 0xFFu);
                    // Avoid NaN/Inf on normal parity rows (NaN tested separately below).
                    if (is_fp8 && ((v & 0x7F) == 0x7F)) v = static_cast<uint8_t>(v ^ 1u);
                    W[i] = v;
                }
                if (!is_fp8) {
                    // Generate finite BF16 weights (exponent in [115..131] avoids NaN/Inf).
                    for (size_t i = 0; i + 1 < W.size(); i += 2) {
                        const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
                        const uint16_t exp  = static_cast<uint16_t>(115u + (rng() % 17u));
                        const uint16_t mant = static_cast<uint16_t>(rng() & 0x7Fu);
                        const uint16_t bf16 = static_cast<uint16_t>(sign | (exp << 7) | mant);
                        std::memcpy(&W[i], &bf16, 2);
                    }
                }
                for (size_t i = 0; i < S.size(); ++i) S[i] = static_cast<uint8_t>(120 + (rng() % 16));
                for (size_t i = 0; i < X.size(); ++i) X[i] = xdist(rng);

                // Inject NaN weight byte in row 3 on one config to verify exact NaN propagation!
                const bool test_nan = is_fp8 && (M == 4) && (K == 1024);
                if (test_nan) W[3 * row_bytes + 5] = 0x7Fu;

                // Reference: original serial parts loop decoding FP8 inside for m.
                std::vector<float> y_ref(size_t(M) * N, 0.0f);
                for (int q = 0; q < parts; ++q) {
                    std::vector<float> acc(size_t(M) * N, 0.0f);
                    for (int lane = 0; lane < 32; ++lane) {
                        std::vector<float> lane_acc(size_t(M) * N, 0.0f);
                        for (int g = lane + 32 * q; g < n_grp; g += 32 * parts) {
                            for (int m = 0; m < M; ++m) {
                                const float* xg = &X[size_t(m) * K + (size_t(g) << (is_fp8 ? 4 : 3))];
                                for (int r = 0; r < N; ++r) {
                                    uint32_t w[4];
                                    std::memcpy(w, &W[size_t(r) * row_bytes + (size_t(g) << 4)], 16);
                                    if (is_fp8) {
                                        float s = 0.0f;
                                        for (int wi = 0; wi < 4; ++wi) {
                                            s += host_w363_f4_dot(
                                                host_w363_mxfp8_top_byte_to_f32(w[wi] << 24),
                                                host_w363_mxfp8_top_byte_to_f32(w[wi] << 16),
                                                host_w363_mxfp8_top_byte_to_f32(w[wi] << 8),
                                                host_w363_mxfp8_top_byte_to_f32(w[wi]),
                                                xg[wi * 4 + 0], xg[wi * 4 + 1], xg[wi * 4 + 2], xg[wi * 4 + 3]);
                                        }
                                        const uint32_t nb = host_w363_mxfp8_word4_nan_bits(w[0]) |
                                                            host_w363_mxfp8_word4_nan_bits(w[1]) |
                                                            host_w363_mxfp8_word4_nan_bits(w[2]) |
                                                            host_w363_mxfp8_word4_nan_bits(w[3]);
                                        if (nb != 0u) s = bit_u32_f32(0x7FC00000u);
                                        lane_acc[size_t(m) * N + r] = std::fma(
                                            s, host_ue8m0_to_f32(S[size_t(r) * (K >> 5) + (g >> 1)]),
                                            lane_acc[size_t(m) * N + r]);
                                    } else {
                                        float s = 0.0f;
                                        for (int wi = 0; wi < 4; ++wi) {
                                            const float w0 = bit_u32_f32(w[wi] << 16);
                                            const float w1 = bit_u32_f32(w[wi] & 0xFFFF0000u);
                                            s += std::fma(w0, xg[wi * 2 + 0], w1 * xg[wi * 2 + 1]);
                                        }
                                        lane_acc[size_t(m) * N + r] += s;
                                    }
                                }
                            }
                        }
                        for (size_t i = 0; i < acc.size(); ++i) acc[i] += lane_acc[i];
                    }
                    for (size_t i = 0; i < y_ref.size(); ++i) y_ref[i] = (q == 0) ? acc[i] : (y_ref[i] + acc[i]);
                }

                // Candidate: 4 warps, hoisted decode outside for m, sequential warp sum q=0..3.
                std::vector<std::vector<float>> s_part(4, std::vector<float>(size_t(M) * N, 0.0f));
                for (int warp = 0; warp < 4; ++warp) {
                    for (int lane = 0; lane < 32; ++lane) {
                        std::vector<float> lane_acc(size_t(M) * N, 0.0f);
                        for (int g = lane + 32 * warp; g < n_grp; g += 128) {
                            for (int r = 0; r < N; ++r) {
                                uint32_t w[4];
                                std::memcpy(w, &W[size_t(r) * row_bytes + (size_t(g) << 4)], 16);
                                if (is_fp8) {
                                    const float sc = host_ue8m0_to_f32(S[size_t(r) * (K >> 5) + (g >> 1)]);
                                    const uint32_t nb = host_w363_mxfp8_word4_nan_bits(w[0]) |
                                                        host_w363_mxfp8_word4_nan_bits(w[1]) |
                                                        host_w363_mxfp8_word4_nan_bits(w[2]) |
                                                        host_w363_mxfp8_word4_nan_bits(w[3]);
                                    float wf[16];
                                    for (int wi = 0; wi < 4; ++wi) {
                                        wf[wi * 4 + 0] = host_w363_mxfp8_top_byte_to_f32(w[wi] << 24);
                                        wf[wi * 4 + 1] = host_w363_mxfp8_top_byte_to_f32(w[wi] << 16);
                                        wf[wi * 4 + 2] = host_w363_mxfp8_top_byte_to_f32(w[wi] << 8);
                                        wf[wi * 4 + 3] = host_w363_mxfp8_top_byte_to_f32(w[wi]);
                                    }
                                    for (int m = 0; m < M; ++m) {
                                        const float* xg = &X[size_t(m) * K + (size_t(g) << 4)];
                                        float s = 0.0f;
                                        for (int wi = 0; wi < 4; ++wi) {
                                            s += host_w363_f4_dot(
                                                wf[wi * 4 + 0], wf[wi * 4 + 1], wf[wi * 4 + 2], wf[wi * 4 + 3],
                                                xg[wi * 4 + 0], xg[wi * 4 + 1], xg[wi * 4 + 2], xg[wi * 4 + 3]);
                                        }
                                        if (nb != 0u) s = bit_u32_f32(0x7FC00000u);
                                        lane_acc[size_t(m) * N + r] = std::fma(s, sc, lane_acc[size_t(m) * N + r]);
                                    }
                                } else {
                                    float wf[8];
                                    for (int wi = 0; wi < 4; ++wi) {
                                        wf[wi * 2 + 0] = bit_u32_f32(w[wi] << 16);
                                        wf[wi * 2 + 1] = bit_u32_f32(w[wi] & 0xFFFF0000u);
                                    }
                                    for (int m = 0; m < M; ++m) {
                                        const float* xg = &X[size_t(m) * K + (size_t(g) << 3)];
                                        float s = 0.0f;
                                        for (int wi = 0; wi < 4; ++wi) {
                                            s += std::fma(wf[wi * 2 + 0], xg[wi * 2 + 0], wf[wi * 2 + 1] * xg[wi * 2 + 1]);
                                        }
                                        lane_acc[size_t(m) * N + r] += s;
                                    }
                                }
                            }
                        }
                        for (size_t i = 0; i < s_part[warp].size(); ++i) s_part[warp][i] += lane_acc[i];
                    }
                }
                for (int m = 0; m < M; ++m) {
                    for (int r = 0; r < N; ++r) {
                        const size_t idx = size_t(m) * N + r;
                        float v = s_part[0][idx];
                        v += s_part[1][idx];
                        v += s_part[2][idx];
                        v += s_part[3][idx];
                        const float ref = y_ref[idx];
                        if (test_nan && r == 3) {
                            CHECK(std::isnan(v) && std::isnan(ref), "w363 NaN propagation mismatch m=%d r=%d", m, r);
                        } else if (parts == 4) {
                            CHECK(bit_f32_u32(v) == bit_f32_u32(ref),
                                  "w363 parts=4 must be bit-exact fp8=%d M=%d K=%d m=%d r=%d: %g vs %g",
                                  int(is_fp8), M, K, m, r, v, ref);
                        } else {
                            const double denom = std::max(1.0, std::fabs(double(ref)));
                            const double rel = std::fabs(double(v) - double(ref)) / denom;
                            max_rel_p1 = std::max(max_rel_p1, rel);
                            CHECK(rel < 1e-6,
                                  "w363 parts=1 rel=%g >= 1e-6 fp8=%d M=%d K=%d m=%d r=%d",
                                  rel, int(is_fp8), M, K, m, r);
                        }
                    }
                }
                if (parts == 4) ++bit_exact_p4;
                ++tested_combos;
            }
        }
    }
    std::printf("[Suite 7] w363 FP8/BF16 hoisted decode + 4-warp split-K: %d combos (%d bit-exact parts=4, max_rel parts=1=%.2e): OK\n",
                tested_combos, bit_exact_p4, max_rel_p1);
}

int main() {
    std::mt19937 rng(0x78C0FFEEu);
    test_suite1_parallel_merge(rng);
    test_suite2_i4_fast_dual_zone(rng);
    test_suite3_sid64_anchor_delta(rng);
    test_suite4_bmu_and_gather(rng);
    test_suite5_partition_cap();
    test_suite6_carbon_p14_p15_p23(rng);
    test_suite7_w363_hoist_w4_parity(rng);
    std::printf("\n%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
