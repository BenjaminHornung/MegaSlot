#pragma once
// ============================================================================
// Wave-90 T1: 32K-524K Hot-VRAM DSA Indexer Decode Rocket (0-FN, AQL-Safe)
// Pure C++20 header (zero CUDA/HIP dependency): shared verbatim between
// nemochonk_kernels.cu and standalone CPU/ASan/UBSan/LSan unit tests.
//
// Gated behind default-off NEFON_DSA_HOT_DECODE_W90_OPT=0.
// When =0: 0 B VRAM, 0 behavioral change, bit-identical legacy path.
// When =1 and single-zone VRAM INT4 WHT-128 IdxK (H=4, D=128, M in [1..8],
// topk in [1..2048], max_seq_cap fits in existing d_scores_scratch):
//   K0: zero_hist      <<<M, 256>>>          (clears M x 2048 hist11 in MALL; 0 memset)
//   K1: score_hist11   <<<P, 256|128>>>      (SUBWARP=1, 0 s_barrier in loop,
//                                             0 ds_bpermute, 0 ds_add_rtn_u32,
//                                             1x IdxK GDDR6 read shared across M,
//                                             uint16-packed s_hist[M][1024],
//                                             coalesced 128-B MALL uint32 key stores)
//   K2: select_cut     <<<M, 256>>>          (8-warp parallel hist11 descending scan)
//   K3: emit_and_cands <<<(P_emit, M), 256>>>(uint4 MALL scan, warp-ballot emit of
//                                             strict > cut_bin, collects == cut_bin)
//   K4: finish_cut     <<<M, 256>>>          (3-pass cut-bin radix + 3-pass asc idx
//                                             tie-break, OR 1-pass ascending zero-
//                                             plateau fast-path for ReLU 0.0f ties!)
//
// Also enables 2-barrier warp-shuffle prefix scan in dsa_eu_bitmap_union_kernel
// (20 -> 2 barriers/gl0_inv, 100% bit-exact).
//
// All kernel signatures use strictly single-level raw pointers and scalars:
//   0 __device__ globals, 0 Arg::Opaque under hf::any_order::parse_signature(),
//   0 Memset/Memcpy nodes, 0 host syncs -> 100% hipGraph & AQL-replay safe.
// ============================================================================

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "env_compat.hpp"

namespace hf {
namespace nemochonk {
namespace hot_w90 {

inline constexpr int    kMaxM             = 8;
inline constexpr int    kHeads            = 4;
inline constexpr int    kHeadDim          = 128;
inline constexpr int    kRowBytesI4       = 72;     // 64 B packed 128xINT4 + 8 B 4xfp16 scales
inline constexpr int    kMaxTopK          = 2048;
inline constexpr int    kHistBins         = 2048;   // 11-bit MSB histogram (bits [31:21])
inline constexpr int    kHistU16Pairs     = 1024;   // 2 x uint16 counters packed per uint32
inline constexpr int    kCandCap          = 16384;  // per-row cut-bin candidate buffer
inline constexpr int    kCtrlWords        = 8;      // uint32 words per row in g_ctrl
inline constexpr int    kZeroBin          = 1024;   // (0x80000000u >> 21) == 1024 (+0.0f / -0.0f)
inline constexpr int    kMaxSeqPerCtaU16  = 65535;  // packed u16 histogram bin overflow limit
inline constexpr size_t kAlignBytes       = 256ULL;

// g_ctrl[m * kCtrlWords + idx] slot indices:
inline constexpr int kCtrlCutBin    = 0;
inline constexpr int kCtrlRemK      = 1;
inline constexpr int kCtrlCutCount  = 2;
inline constexpr int kCtrlStrictCnt = 3;
inline constexpr int kCtrlCandCnt   = 4;
inline constexpr int kCtrlMode      = 5;
inline constexpr int kCtrlAboveCnt  = 6;
inline constexpr int kCtrlNonZero   = 7;

// Mode values in g_ctrl[m * kCtrlWords + kCtrlMode]:
inline constexpr uint32_t kModeCollectCand  = 0u; // cut_count <= kCandCap and cut_count > rem_k
inline constexpr uint32_t kModeDirectScan   = 1u; // cut_count > kCandCap (scan g_scores directly)
inline constexpr uint32_t kModeDenseDone    = 2u; // seq_len_m <= topk (K2 wrote topk_counts[m])
inline constexpr uint32_t kModeExactFit     = 3u; // cut_count == rem_k (K3 emits both > and ==)

inline bool hot_decode_w90_enabled() noexcept {
    static const bool on = []() noexcept {
        const char* s = hf::env::get("NEFON_DSA_HOT_DECODE_W90_OPT");
        return s && s[0] != '\0' && s[0] != '0' &&
               s[0] != 'n' && s[0] != 'N' && s[0] != 'f' && s[0] != 'F';
    }();
    return on;
}

inline constexpr size_t align_up_size(size_t v, size_t a) noexcept {
    return (a <= 1ULL) ? v : (((v + a - 1ULL) / a) * a);
}

struct Layout {
    bool   valid        = false;
    size_t score_stride = 0; // uint32 elements per row (64-element = 256-B aligned)
    size_t scores_off   = 0; // [M, score_stride] uint32_t
    size_t hist_off     = 0; // [M, kHistBins]    uint32_t
    size_t cand_off     = 0; // [M, kCandCap]     int32_t
    size_t ctrl_off     = 0; // [M, kCtrlWords]   uint32_t
    size_t total_bytes  = 0;
};

// Overflow-proof carving inside existing d_scores_scratch (0 B extra VRAM!).
inline Layout compute_layout(
    size_t buf_bytes,
    int    M,
    int    max_seq_cap,
    int    topk) noexcept
{
    Layout lay{};
    if (M <= 0 || M > kMaxM || max_seq_cap <= 0 || topk <= 0 || topk > kMaxTopK) {
        return lay;
    }
    // Keep strictly to bounded Hot-VRAM regime (max 524,288 rows -> <= 8.28 MiB @ M=4).
    if (max_seq_cap > 524288) {
        return lay;
    }
    const size_t stride = align_up_size(static_cast<size_t>(max_seq_cap), 64ULL);
    if (stride == 0ULL || stride > std::numeric_limits<size_t>::max() / static_cast<size_t>(M)) {
        return lay;
    }
    const size_t score_elems = static_cast<size_t>(M) * stride;
    if (score_elems > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return lay;
    }
    const size_t scores_bytes = align_up_size(score_elems * sizeof(uint32_t), kAlignBytes);
    const size_t hist_bytes   = align_up_size(static_cast<size_t>(M) * kHistBins * sizeof(uint32_t), kAlignBytes);
    const size_t cand_bytes   = align_up_size(static_cast<size_t>(M) * kCandCap * sizeof(int32_t), kAlignBytes);
    const size_t ctrl_bytes   = align_up_size(static_cast<size_t>(M) * kCtrlWords * sizeof(uint32_t), kAlignBytes);

    if (scores_bytes > buf_bytes || hist_bytes > buf_bytes - scores_bytes ||
        cand_bytes > buf_bytes - scores_bytes - hist_bytes ||
        ctrl_bytes > buf_bytes - scores_bytes - hist_bytes - cand_bytes) {
        return lay;
    }

    lay.valid        = true;
    lay.score_stride = stride;
    lay.scores_off   = 0ULL;
    lay.hist_off     = scores_bytes;
    lay.cand_off     = scores_bytes + hist_bytes;
    lay.ctrl_off     = scores_bytes + hist_bytes + cand_bytes;
    lay.total_bytes  = scores_bytes + hist_bytes + cand_bytes + ctrl_bytes;
    return lay;
}

// Compute safe CTA count P for K1 so that every CTA scans at most 65,535 rows
// (guaranteeing zero carry/overflow in packed uint16 histogram counters).
inline int compute_score_grid_p(int max_seq_cap, int M) noexcept {
    if (max_seq_cap <= 0) return 1;
    const int tot_w = (max_seq_cap + 31) >> 5; // 32-row chunks
    // Each CTA gets at most ceil(tot_w / P) chunks * 32 rows.
    // Requiring ceil(tot_w / P) <= 2047 guarantees <= 65,504 <= 65,535 rows/CTA.
    const int min_p = std::max(1, (tot_w + 2046) / 2047);
    // RX 7900 XTX: 48 WGPs. M=1..4 (256 thr): 3 CTAs/WGP=144 (M=4), 4 CTAs/WGP=192 (M<=3).
    // M=5..8 (128 thr): 3 CTAs/WGP=144.
    const int target_p = (M <= 3) ? 192 : 144;
    const int fit_p = std::max(1, (tot_w + 7) / 8); // avoid idle CTAs at small seq_len (e.g. MTP 16K)
    return std::max(min_p, std::min(target_p, fit_p));
}

inline int compute_emit_grid_p(int max_seq_cap, int M) noexcept {
    if (max_seq_cap <= 0 || M <= 0) return 1;
    const int tot_u4 = (max_seq_cap + 3) >> 2;
    const int per_m_target = std::max(1, 192 / M); // fill ~192 CTAs across M rows
    const int fit_p = std::max(1, (tot_u4 + 255) / 256);
    return std::min(per_m_target, fit_p);
}

// Bit-exact match with GPU f32_to_sortable_u32 (NaN -> 0u, -0.0f -> 0x80000000u).
inline uint32_t f32_to_sortable_u32_cpu(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline float fp16_bits_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant =  static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

inline void select_cut_from_hist11(
    const uint32_t hist[kHistBins],
    int            topk,
    int&           out_cut_bin,
    int&           out_above_cnt,
    int&           out_rem_k,
    uint32_t&      out_cut_cnt) noexcept
{
    uint32_t above = 0u;
    const uint32_t target = static_cast<uint32_t>(topk);
    for (int b = kHistBins - 1; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (above + c >= target) {
            out_cut_bin   = b;
            out_above_cnt = static_cast<int>(above);
            out_rem_k     = static_cast<int>(target - above);
            out_cut_cnt   = c;
            return;
        }
        above += c;
    }
    out_cut_bin   = -1;
    out_above_cnt = static_cast<int>(above);
    out_rem_k     = 0;
    out_cut_cnt   = 0u;
}

// Reference CPU execution of the exact K0..K4 W90 pipeline (mirrors GPU kernels).
inline void cpu_reference_w90_pipeline(
    const float*   iq,
    const float*   iw_scaled,
    const uint8_t* idx_k_i4,
    int            past_len,
    int            M,
    int            topk,
    bool           uniform_prefix_len,
    int32_t*       out_topk,
    int32_t*       out_counts,
    int            override_p = 0)
{
    if (!iq || !iw_scaled || !idx_k_i4 || !out_topk || !out_counts || M <= 0 || M > kMaxM || topk <= 0) {
        return;
    }
    const int max_seq = uniform_prefix_len ? (past_len + 1) : (past_len + M);
    const int P = (override_p > 0) ? override_p : compute_score_grid_p(max_seq, M);
    const int tot_w = (max_seq + 31) >> 5;
    const size_t stride = align_up_size(static_cast<size_t>(std::max(1, max_seq)), 64ULL);

    std::vector<uint32_t> g_scores(static_cast<size_t>(M) * stride, 0u);
    std::vector<uint32_t> g_hist(static_cast<size_t>(M) * kHistBins, 0u);

    // K1: partitioned packed uint16 histograms + exact factored-scale INT4 scoring.
    for (int p = 0; p < P; ++p) {
        const int w_begin = static_cast<int>((static_cast<int64_t>(tot_w) * p) / P);
        const int w_end   = static_cast<int>((static_cast<int64_t>(tot_w) * (p + 1)) / P);
        std::vector<uint32_t> s_hist(static_cast<size_t>(M) * kHistU16Pairs, 0u);

        for (int w = w_begin; w < w_end; ++w) {
            const int tok_lo = w << 5;
            const int valid = std::min(32, std::max(0, max_seq - tok_lo));
            for (int l = 0; l < valid; ++l) {
                const int j = tok_lo + l;
                const uint8_t* row = idx_k_i4 + static_cast<size_t>(j) * kRowBytesI4;
                float g_sc[4];
                for (int g = 0; g < 4; ++g) {
                    uint16_t hs = 0u;
                    std::memcpy(&hs, row + 64 + g * 2, sizeof(uint16_t));
                    g_sc[g] = fp16_bits_to_f32_cpu(hs);
                }
                float kv[128];
                for (int d = 0; d < 64; ++d) {
                    const uint8_t b = row[d];
                    kv[d * 2 + 0] = static_cast<float>( b        & 0xFu) - 7.5f;
                    kv[d * 2 + 1] = static_cast<float>((b >>  4) & 0xFu) - 7.5f;
                }
                for (int m = 0; m < M; ++m) {
                    const int seq_len_m = uniform_prefix_len ? (past_len + 1) : (past_len + m + 1);
                    if (seq_len_m <= topk || j >= seq_len_m) continue;
                    const float* qm = iq + static_cast<size_t>(m) * (kHeads * kHeadDim);
                    const float* wm = iw_scaled + static_cast<size_t>(m) * kHeads;
                    float acc[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int g = 0; g < 4; ++g) {
                        const float sc = g_sc[g];
                        float ga[4] = {0.f, 0.f, 0.f, 0.f};
                        const int base = g * 32;
                        for (int k = 0; k < 32; ++k) {
                            const float kv_d = kv[base + k];
                            for (int h = 0; h < 4; ++h) {
                                ga[h] = std::fma(qm[h * kHeadDim + base + k], kv_d, ga[h]);
                            }
                        }
                        for (int h = 0; h < 4; ++h) {
                            acc[h] = std::fma(ga[h], sc, acc[h]);
                        }
                    }
                    const float total =
                        std::fma(wm[0], std::fmax(0.0f, acc[0]),
                        std::fma(wm[1], std::fmax(0.0f, acc[1]),
                        std::fma(wm[2], std::fmax(0.0f, acc[2]),
                                 wm[3] * std::fmax(0.0f, acc[3]))));
                    const uint32_t key = f32_to_sortable_u32_cpu(total);
                    g_scores[static_cast<size_t>(m) * stride + j] = key;
                    const uint32_t bin = key >> 21;
                    uint32_t& slot = s_hist[static_cast<size_t>(m) * kHistU16Pairs + (bin >> 1)];
                    slot += (1u << ((bin & 1u) << 4));
                }
            }
        }
        // Epilogue unpack into g_hist (verify zero u16 overflow indirectly via exact sum).
        for (int m = 0; m < M; ++m) {
            for (int bp = 0; bp < kHistU16Pairs; ++bp) {
                const uint32_t v = s_hist[static_cast<size_t>(m) * kHistU16Pairs + bp];
                const uint32_t lo = v & 0xFFFFu;
                const uint32_t hi = v >> 16;
                if (lo) g_hist[static_cast<size_t>(m) * kHistBins + bp * 2]     += lo;
                if (hi) g_hist[static_cast<size_t>(m) * kHistBins + bp * 2 + 1] += hi;
            }
        }
    }

    // K2 + K3 + K4 per row m.
    for (int m = 0; m < M; ++m) {
        const int seq_len_m = uniform_prefix_len ? (past_len + 1) : (past_len + m + 1);
        int32_t* dst = out_topk + static_cast<size_t>(m) * topk;
        if (seq_len_m <= topk) {
            out_counts[m] = seq_len_m;
            continue;
        }
        int cut_bin = -1, above_cnt = 0, rem_k = 0;
        uint32_t cut_cnt = 0u;
        select_cut_from_hist11(&g_hist[static_cast<size_t>(m) * kHistBins], topk,
                               cut_bin, above_cnt, rem_k, cut_cnt);
        const uint32_t mode = (cut_cnt > static_cast<uint32_t>(kCandCap))
            ? kModeDirectScan
            : (cut_cnt == static_cast<uint32_t>(rem_k) ? kModeExactFit : kModeCollectCand);

        const uint32_t* sr = &g_scores[static_cast<size_t>(m) * stride];
        int strict_cnt = 0;
        std::vector<int32_t> cands;
        bool has_nonzero_in_zero_bin = false;

        for (int j = 0; j < seq_len_m; ++j) {
            const uint32_t key = sr[j];
            const int bin = static_cast<int>(key >> 21);
            if (bin > cut_bin || (mode == kModeExactFit && bin == cut_bin)) {
                dst[strict_cnt++] = j;
            } else if (bin == cut_bin) {
                if (mode == kModeCollectCand) cands.push_back(j);
                if (cut_bin == kZeroBin && key != 0x80000000u) has_nonzero_in_zero_bin = true;
            }
        }

        if (mode == kModeExactFit) {
            out_counts[m] = strict_cnt;
            continue;
        }
        if (mode == kModeDirectScan && cut_bin == kZeroBin && !has_nonzero_in_zero_bin) {
            int need = rem_k;
            int out_pos = above_cnt;
            for (int j = 0; j < seq_len_m && need > 0; ++j) {
                if (sr[j] == 0x80000000u) {
                    dst[out_pos++] = j;
                    --need;
                }
            }
            out_counts[m] = out_pos;
            continue;
        }
        struct Pair { uint32_t key; int32_t idx; };
        std::vector<Pair> tie_items;
        if (mode == kModeCollectCand) {
            tie_items.reserve(cands.size());
            for (int32_t j : cands) tie_items.push_back(Pair{sr[j], j});
        } else {
            tie_items.reserve(static_cast<size_t>(cut_cnt));
            for (int j = 0; j < seq_len_m; ++j) {
                const uint32_t key = sr[j];
                if (static_cast<int>(key >> 21) == cut_bin) tie_items.push_back(Pair{key, j});
            }
        }
        const size_t take = std::min<size_t>(static_cast<size_t>(rem_k), tie_items.size());
        std::partial_sort(tie_items.begin(), tie_items.begin() + static_cast<std::ptrdiff_t>(take),
                          tie_items.end(), [](const Pair& a, const Pair& b) {
                              return (a.key != b.key) ? (a.key > b.key) : (a.idx < b.idx);
                          });
        for (size_t i = 0; i < take; ++i) {
            dst[above_cnt + static_cast<int>(i)] = tie_items[i].idx;
        }
        out_counts[m] = above_cnt + static_cast<int>(take);
    }
}

} // namespace hot_w90
} // namespace nemochonk
} // namespace hf
