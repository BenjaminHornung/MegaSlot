#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {

// ============================================================================
// Block-3: Exact Union Verify (3A) & Trunk-Seeded MTP Candidate Union (3B)
// Pure C++20 header (zero CUDA/HIP dependency): shared by engine, kernels,
// and standalone CPU unit/stress tests.
//
// Sizing natively supports M in [2..11] (and M == 1 for MTP seed dedup) and
// K in [1..4096], with NO 4M context ceiling (3 radix passes <= 16,777,215,
// 4 radix passes up to 2^31 - 1).
// ============================================================================

inline constexpr int      kExactUnionMinM          = 2;
inline constexpr int      kExactUnionMaxM          = 11;
inline constexpr int      kExactUnionMaxK          = 4096;
inline constexpr int      kExactUnionMaxN          = kExactUnionMaxM * kExactUnionMaxK; // 45,056
inline constexpr int      kExactUnionBlockThreads  = 256;
inline constexpr int      kExactUnionMaxBlocks     = (kExactUnionMaxN + kExactUnionBlockThreads - 1) / kExactUnionBlockThreads; // 176
inline constexpr int      kExactUnionRadixBits     = 8;
inline constexpr int      kExactUnionRadixBins     = 1 << kExactUnionRadixBits; // 256
inline constexpr uint32_t kExactUnionSentinel      = 0xFFFFFFFFu;
inline constexpr int      kExactUnion3PassMaxSeq   = 16777215; // 0x00FFFFFF: max valid p <= 0x00FFFFFE < 0x00FFFFFF (sentinel low 24b)
inline constexpr int      kMtpSeedWindowTokens     = 256;
inline constexpr int      kMtpSeedFutureSlack      = kExactUnionMaxM; // 11 (covers post-verify accepted steps)
inline constexpr int      kMtpSeedMaxCap           = kExactUnionMaxN + kMtpSeedWindowTokens + kMtpSeedFutureSlack; // 45,323
inline constexpr int      kVerifyRegimeAllSparseBit = (1 << 14); // unused bit in v_regime (bits 0..1, 4..10, 12..13 used)

inline constexpr size_t exact_union_align_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline constexpr int exact_union_radix_passes(int max_seq_len) noexcept {
    return (max_seq_len >= 0 && max_seq_len <= kExactUnion3PassMaxSeq) ? 3 : 4;
}

inline constexpr int exact_union_gather_grid_blocks(int N) noexcept {
    if (N <= 0) return 64;
    const int want = (N + 3) / 4;
    if (want < 64) return 64;
    if (want > 512) return 512;
    return want;
}

struct ExactUnionLayout {
    bool   valid            = false;
    int    M                = 0;
    int    K                = 0;
    int    N                = 0;
    int    P                = 0;
    int    radix_passes     = 3;
    size_t row_bytes        = 0;
    size_t max_unique_cap   = 0;

    // 256-byte-aligned offsets inside caller-supplied staging buffer (d_scratch_bf16_)
    size_t keys_a_off        = 0;
    size_t keys_b_off        = 0;
    size_t vals_a_off        = 0;
    size_t vals_b_off        = 0;
    size_t keys_final_off    = 0;
    size_t vals_final_off    = 0;
    size_t block_hist_off    = 0; // 256 * P * uint32_t (reused in-place as block_offsets)
    size_t flags_off         = 0; // N * uint32_t
    size_t scan_incl_off     = 0; // N * uint32_t (inclusive scan within block)
    size_t block_sums_off    = 0; // P * uint32_t (reused in-place as block_offsets)
    size_t unique_pos_off    = 0; // N * int32_t
    size_t remapped_topk_off = 0; // N * int32_t
    size_t union_count_off   = 0; // 1 * int32_t
    size_t meta_bytes        = 0;
    size_t compact_kv_off    = 0; // >= N * row_bytes when require_compact_kv == true
    size_t min_total_bytes   = 0; // meta_bytes + (require_compact_kv ? N * row_bytes : 0)
};

// Computes overflow-proof 256-byte-aligned buffer layout inside `staging_bytes`.
// Allows M in [1..kExactUnionMaxM] (M=1 used only when require_compact_kv == false for MTP seed dedup).
inline ExactUnionLayout exact_union_layout(
    int    M,
    int    K,
    int    max_seq_len,
    size_t row_bytes,
    size_t staging_bytes,
    bool   require_compact_kv = true) noexcept
{
    ExactUnionLayout l{};
    if (M < 1 || M > kExactUnionMaxM || K < 1 || K > kExactUnionMaxK) {
        return l;
    }
    if (require_compact_kv && row_bytes == 0) {
        return l;
    }
    const size_t N_sz = static_cast<size_t>(M) * static_cast<size_t>(K);
    if (N_sz == 0 || N_sz > static_cast<size_t>(kExactUnionMaxN)) {
        return l;
    }
    const size_t P_sz = (N_sz + static_cast<size_t>(kExactUnionBlockThreads) - 1ULL) /
                        static_cast<size_t>(kExactUnionBlockThreads);
    if (P_sz == 0 || P_sz > static_cast<size_t>(kExactUnionMaxBlocks)) {
        return l;
    }

    const int passes = exact_union_radix_passes(max_seq_len);
    size_t off = 0;
    l.keys_a_off        = off; off += exact_union_align_256(N_sz * sizeof(uint32_t));
    l.keys_b_off        = off; off += exact_union_align_256(N_sz * sizeof(uint32_t));
    l.vals_a_off        = off; off += exact_union_align_256(N_sz * sizeof(uint32_t));
    l.vals_b_off        = off; off += exact_union_align_256(N_sz * sizeof(uint32_t));
    l.block_hist_off    = off; off += exact_union_align_256(static_cast<size_t>(kExactUnionRadixBins) * P_sz * sizeof(uint32_t));
    l.flags_off         = off; off += exact_union_align_256(N_sz * sizeof(uint32_t));
    l.scan_incl_off     = off; off += exact_union_align_256(N_sz * sizeof(uint32_t));
    l.block_sums_off    = off; off += exact_union_align_256(P_sz * sizeof(uint32_t));
    l.unique_pos_off    = off; off += exact_union_align_256(N_sz * sizeof(int32_t));
    l.remapped_topk_off = off; off += exact_union_align_256(N_sz * sizeof(int32_t));
    l.union_count_off   = off; off += exact_union_align_256(sizeof(int32_t));

    l.M              = M;
    l.K              = K;
    l.N              = static_cast<int>(N_sz);
    l.P              = static_cast<int>(P_sz);
    l.radix_passes   = passes;
    l.row_bytes      = row_bytes;
    l.keys_final_off = (passes & 1) ? l.keys_b_off : l.keys_a_off;
    l.vals_final_off = (passes & 1) ? l.vals_b_off : l.vals_a_off;
    l.meta_bytes     = off;
    l.compact_kv_off = off;

    const size_t kv_need = require_compact_kv ? (N_sz * row_bytes) : 0ULL;
    if (kv_need > std::numeric_limits<size_t>::max() - l.meta_bytes) {
        return l;
    }
    l.min_total_bytes = l.meta_bytes + kv_need;
    if (staging_bytes < l.min_total_bytes) {
        return l;
    }
    if (require_compact_kv) {
        l.max_unique_cap = (staging_bytes - l.meta_bytes) / row_bytes;
        if (l.max_unique_cap < N_sz) {
            return l;
        }
    } else {
        l.max_unique_cap = N_sz;
    }
    l.valid = true;
    return l;
}

// ============================================================================
// Pure-CPU Reference Mirrors (Exact Step-by-Step Mirror of GPU Kernels)
// ============================================================================

inline float exact_union_fp8_e4m3fn_to_f32_host(uint8_t v) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(v) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(v) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(v) & 0x07u;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int e = -6;
            while ((m & 0x08u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x07u;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 20);
        }
    } else if (exp == 15u && mant == 7u) {
        f_bits = 0u;
    } else {
        f_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

inline float exact_union_fp16_bits_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

inline uint32_t exact_union_f32_to_sortable_u32_host(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline void exact_union_pack_cpu(
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    int            eff_past,
    int            M,
    int            K,
    uint32_t*      keys_out,
    uint32_t*      vals_out) noexcept
{
    const int N = M * K;
    for (int idx = 0; idx < N; ++idx) {
        const int m = idx / K;
        const int j = idx - m * K;
        const int seq_len = eff_past + m + 1;
        const int n_sel = topk_counts ? std::min(topk_counts[m], K) : K;
        const int32_t p = topk_idx[static_cast<size_t>(idx)];
        const bool ok = (j < n_sel && p >= 0 && p < seq_len);
        keys_out[idx] = ok ? static_cast<uint32_t>(p) : kExactUnionSentinel;
        vals_out[idx] = static_cast<uint32_t>(idx);
    }
}

// Exact CPU mirror of the 3/4-pass Wave32-safe LSD 8-bit stable radix sort:
//   - Pass hist:   block-local s_dig[256] counts per bucket b in [0..255]
//   - Pass scan:   exclusive prefix across p in [0..P-1] per bucket + block scan of bucket totals
//   - Pass scatter: local_rank = sum_{t < tid} (s_dig[t] == my_dig)
inline void exact_union_radix_sort_pairs_cpu(
    uint32_t* keys_a,
    uint32_t* keys_b,
    uint32_t* vals_a,
    uint32_t* vals_b,
    uint32_t* block_hist,
    int       N,
    int       num_passes) noexcept
{
    const int P = (N + kExactUnionBlockThreads - 1) / kExactUnionBlockThreads;
    uint32_t* k_in = keys_a;
    uint32_t* v_in = vals_a;
    uint32_t* k_out = keys_b;
    uint32_t* v_out = vals_b;

    uint16_t s_dig[kExactUnionBlockThreads];
    uint32_t s_tot[kExactUnionRadixBins];

    for (int pass = 0; pass < num_passes; ++pass) {
        const int shift = pass * kExactUnionRadixBits;

        // 1. Histogram (zero atomics: s_dig[256] linear count)
        for (int p = 0; p < P; ++p) {
            const int base = p * kExactUnionBlockThreads;
            for (int tid = 0; tid < kExactUnionBlockThreads; ++tid) {
                const int idx = base + tid;
                s_dig[tid] = (idx < N)
                    ? static_cast<uint16_t>((k_in[idx] >> shift) & 0xFFu)
                    : static_cast<uint16_t>(0xFFFFu);
            }
            for (int b = 0; b < kExactUnionRadixBins; ++b) {
                uint32_t cnt = 0u;
                for (int t = 0; t < kExactUnionBlockThreads; ++t) {
                    cnt += (s_dig[t] == static_cast<uint16_t>(b)) ? 1u : 0u;
                }
                block_hist[static_cast<size_t>(b) * static_cast<size_t>(P) + static_cast<size_t>(p)] = cnt;
            }
        }

        // 2. In-place exclusive scan across blocks per bucket, then across buckets
        for (int b = 0; b < kExactUnionRadixBins; ++b) {
            uint32_t run = 0u;
            for (int p = 0; p < P; ++p) {
                const size_t pos = static_cast<size_t>(b) * static_cast<size_t>(P) + static_cast<size_t>(p);
                const uint32_t c = block_hist[pos];
                block_hist[pos] = run;
                run += c;
            }
            s_tot[b] = run;
        }
        uint32_t bucket_acc = 0u;
        for (int b = 0; b < kExactUnionRadixBins; ++b) {
            const uint32_t tot = s_tot[b];
            for (int p = 0; p < P; ++p) {
                block_hist[static_cast<size_t>(b) * static_cast<size_t>(P) + static_cast<size_t>(p)] += bucket_acc;
            }
            bucket_acc += tot;
        }

        // 3. Stable scatter (zero atomics: local_rank = sum_{t < tid} (s_dig[t] == my_dig))
        for (int p = 0; p < P; ++p) {
            const int base = p * kExactUnionBlockThreads;
            for (int tid = 0; tid < kExactUnionBlockThreads; ++tid) {
                const int idx = base + tid;
                s_dig[tid] = (idx < N)
                    ? static_cast<uint16_t>((k_in[idx] >> shift) & 0xFFu)
                    : static_cast<uint16_t>(0xFFFFu);
            }
            for (int tid = 0; tid < kExactUnionBlockThreads; ++tid) {
                const int idx = base + tid;
                if (idx >= N) continue;
                const uint16_t my_dig = s_dig[tid];
                uint32_t local_rank = 0u;
                for (int t = 0; t < tid; ++t) {
                    local_rank += (s_dig[t] == my_dig) ? 1u : 0u;
                }
                const uint32_t dst =
                    block_hist[static_cast<size_t>(my_dig) * static_cast<size_t>(P) + static_cast<size_t>(p)] +
                    local_rank;
                k_out[dst] = k_in[idx];
                v_out[dst] = v_in[idx];
            }
        }

        std::swap(k_in, k_out);
        std::swap(v_in, v_out);
    }
}

// Exact CPU mirror of flags + block-inclusive scan + block prefix + finalize.
// CRITICAL: uid = scan_incl[i] - 1 (NOT scan_excl[i]!) so duplicate runs map to their run's first slot.
inline int32_t exact_union_flags_scan_finalize_cpu(
    const uint32_t* keys_sorted,
    const uint32_t* vals_sorted,
    uint32_t*       flags,
    uint32_t*       scan_incl,
    uint32_t*       block_sums,
    int32_t*        unique_pos,
    int32_t*        remapped_topk,
    int             N) noexcept
{
    const int P = (N + kExactUnionBlockThreads - 1) / kExactUnionBlockThreads;
    for (int p = 0; p < P; ++p) {
        const int base = p * kExactUnionBlockThreads;
        uint32_t run = 0u;
        for (int tid = 0; tid < kExactUnionBlockThreads; ++tid) {
            const int idx = base + tid;
            uint32_t f = 0u;
            if (idx < N) {
                const uint32_t k = keys_sorted[idx];
                const bool sent = (k == kExactUnionSentinel);
                f = (!sent && (idx == 0 || k != keys_sorted[idx - 1])) ? 1u : 0u;
                flags[idx] = f;
                run += f;
                scan_incl[idx] = run;
            }
        }
        block_sums[p] = run;
    }

    uint32_t total = 0u;
    for (int p = 0; p < P; ++p) {
        const uint32_t s = block_sums[p];
        block_sums[p] = total; // exclusive block offset
        total += s;
    }

    for (int p = 0; p < P; ++p) {
        const int base = p * kExactUnionBlockThreads;
        const uint32_t boff = block_sums[p];
        for (int tid = 0; tid < kExactUnionBlockThreads; ++tid) {
            const int idx = base + tid;
            if (idx >= N) continue;
            const uint32_t k = keys_sorted[idx];
            const uint32_t v = vals_sorted[idx];
            if (k == kExactUnionSentinel) {
                remapped_topk[v] = -1;
            } else {
                const uint32_t uid = boff + scan_incl[idx] - 1u;
                if (flags[idx] != 0u) {
                    unique_pos[uid] = static_cast<int32_t>(k);
                }
                remapped_topk[v] = static_cast<int32_t>(uid);
            }
        }
    }
    return static_cast<int32_t>(total);
}

inline void exact_union_gather_rows_cpu(
    const uint8_t* kv_cache,
    const int32_t* unique_pos,
    uint8_t*       compact_kv,
    int32_t        union_count,
    size_t         row_bytes) noexcept
{
    for (int32_t slot = 0; slot < union_count; ++slot) {
        const int32_t src_p = unique_pos[slot];
        std::memcpy(
            compact_kv + static_cast<size_t>(slot) * row_bytes,
            kv_cache + static_cast<size_t>(src_p) * row_bytes,
            row_bytes);
    }
}

struct ExactUnionCpuResult {
    int32_t              union_count = 0;
    int                  radix_passes = 3;
    std::vector<int32_t> unique_pos;
    std::vector<int32_t> remapped_topk;
    std::vector<uint8_t> compact_kv;
};

inline ExactUnionCpuResult exact_union_run_cpu(
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    int            eff_past,
    int            M,
    int            K,
    int            max_seq_len,
    const uint8_t* kv_cache = nullptr,
    size_t         row_bytes = 0)
{
    ExactUnionCpuResult res{};
    const int N = M * K;
    if (M <= 0 || K <= 0 || N <= 0) return res;
    const int P = (N + kExactUnionBlockThreads - 1) / kExactUnionBlockThreads;
    const int passes = exact_union_radix_passes(max_seq_len);
    res.radix_passes = passes;

    std::vector<uint32_t> keys_a(static_cast<size_t>(N));
    std::vector<uint32_t> keys_b(static_cast<size_t>(N));
    std::vector<uint32_t> vals_a(static_cast<size_t>(N));
    std::vector<uint32_t> vals_b(static_cast<size_t>(N));
    std::vector<uint32_t> block_hist(static_cast<size_t>(kExactUnionRadixBins) * static_cast<size_t>(P));
    std::vector<uint32_t> flags(static_cast<size_t>(N));
    std::vector<uint32_t> scan_incl(static_cast<size_t>(N));
    std::vector<uint32_t> block_sums(static_cast<size_t>(P));

    exact_union_pack_cpu(topk_idx, topk_counts, eff_past, M, K, keys_a.data(), vals_a.data());
    exact_union_radix_sort_pairs_cpu(
        keys_a.data(), keys_b.data(), vals_a.data(), vals_b.data(),
        block_hist.data(), N, passes);

    const uint32_t* keys_final = (passes & 1) ? keys_b.data() : keys_a.data();
    const uint32_t* vals_final = (passes & 1) ? vals_b.data() : vals_a.data();

    res.unique_pos.assign(static_cast<size_t>(N), -1);
    res.remapped_topk.assign(static_cast<size_t>(N), -1);
    res.union_count = exact_union_flags_scan_finalize_cpu(
        keys_final, vals_final, flags.data(), scan_incl.data(), block_sums.data(),
        res.unique_pos.data(), res.remapped_topk.data(), N);
    res.unique_pos.resize(static_cast<size_t>(res.union_count));

    if (kv_cache && row_bytes > 0 && res.union_count > 0) {
        res.compact_kv.resize(static_cast<size_t>(res.union_count) * row_bytes);
        exact_union_gather_rows_cpu(
            kv_cache, res.unique_pos.data(), res.compact_kv.data(), res.union_count, row_bytes);
    }
    return res;
}

// Checks invariants I1..I4 directly on any Exact Union output (CPU or GPU readback!).
inline bool exact_union_verify_invariants(
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    int            eff_past,
    int            M,
    int            K,
    const int32_t* unique_pos,
    int32_t        union_count,
    const int32_t* remapped_topk,
    const char**   out_err = nullptr) noexcept
{
    auto fail = [&](const char* msg) -> bool {
        if (out_err) *out_err = msg;
        return false;
    };
    if (union_count < 0 || union_count > M * K) {
        return fail("union_count out of [0, M*K]");
    }
    // I2: strictly ascending U
    for (int32_t i = 0; i < union_count; ++i) {
        if (unique_pos[i] < 0) return fail("negative entry in U");
        if (i > 0 && unique_pos[i] <= unique_pos[i - 1]) {
            return fail("U is not strictly ascending");
        }
    }
    // I3 & I4: remap exactness + 0 <= uid <= U[uid] < seq_len_m
    for (int m = 0; m < M; ++m) {
        const int seq_len = eff_past + m + 1;
        const int n_sel = topk_counts ? std::min(topk_counts[m], K) : K;
        for (int j = 0; j < K; ++j) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(j);
            const int32_t p = topk_idx[idx];
            const bool valid = (j < n_sel && p >= 0 && p < seq_len);
            const int32_t uid = remapped_topk[idx];
            if (!valid) {
                if (uid != -1) return fail("invalid entry did not remap to -1");
            } else {
                if (uid < 0 || uid >= union_count) return fail("valid entry remapped out of range");
                if (unique_pos[uid] != p) return fail("U[remap[m,j]] != topk_idx[m,j]");
                if (uid > unique_pos[uid]) return fail("monotonic compression violated (uid > U[uid])");
                if (uid >= seq_len) return fail("causal bound violated (uid >= seq_len_m)");
            }
        }
    }
    return true;
}

// ============================================================================
// Part 3B: Trunk-Seeded MTP Candidate Union CPU Reference Helpers
// ============================================================================

// Exact mirror of dsa_mtp_seed_build_from_union_kernel:
// Given strictly ascending unique_pos[0..ucnt-1] (all < eff_past + M), outputs
// strictly ascending deduplicated U union [max(0, eff_past + M - 256), eff_past + M).
inline int32_t exact_union_build_mtp_seed_cpu(
    const int32_t* unique_pos,
    int32_t        ucnt,
    int            eff_past,
    int            M,
    int            window_tokens,
    int            max_cap,
    int32_t*       out_seed) noexcept
{
    if (!out_seed || max_cap <= 0) return 0;
    const int clamped_ucnt = std::max(0, static_cast<int>(ucnt));
    const int win_base_hi = std::max(0, eff_past + M);
    const int win_hi = std::max(0, eff_past + M + kMtpSeedFutureSlack);
    const int win_lo = std::max(0, win_base_hi - std::max(0, window_tokens));
    const int win_len = win_hi - win_lo;

    // lower_bound in strictly ascending unique_pos[0..clamped_ucnt)
    int lo = 0, hi = clamped_ucnt;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (unique_pos[mid] < win_lo) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int split = std::min(lo, max_cap);
    for (int i = 0; i < split; ++i) {
        out_seed[i] = unique_pos[i];
    }
    const int copy_win = std::min(win_len, max_cap - split);
    for (int w = 0; w < copy_win; ++w) {
        out_seed[split + w] = win_lo + w;
    }
    return static_cast<int32_t>(split + copy_win);
}

// Exact mirror of launch_dsa_idx_score_topk_candidates[_dpos]:
// Note: i4 offset is EXACTLY -7.5f (NOT -8.0f)!
inline int32_t exact_union_mtp_candidate_topk_cpu(
    const float*   iq,
    const float*   iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    const int32_t* cand_idx,
    int32_t        cand_cnt,
    int            max_cand_cap,
    int            eff_past,
    int            idx_h,
    int            idx_d,
    int            topk,
    bool           idx_int4,
    int32_t*       out_topk_idx,
    float*         out_scores = nullptr)
{
    const int seq_len = eff_past + 1;
    if (!out_topk_idx || topk <= 0 || seq_len <= 0) return 0;
    const int n_cand = std::min(std::max(static_cast<int>(cand_cnt), 0), max_cand_cap);
    if (n_cand == 0) {
        const int cnt = std::min(seq_len, topk);
        for (int i = 0; i < cnt; ++i) {
            out_topk_idx[i] = seq_len - cnt + i;
        }
        return static_cast<int32_t>(cnt);
    }

    const size_t row_bytes = idx_int4
        ? (static_cast<size_t>((idx_d + 1) / 2) + static_cast<size_t>((idx_d + 31) / 32) * sizeof(uint16_t))
        : (static_cast<size_t>(idx_d) + sizeof(float));

    struct CandItem {
        uint32_t key;
        int32_t  pos;
    };
    std::vector<CandItem> valid;
    valid.reserve(static_cast<size_t>(n_cand));

    for (int c = 0; c < n_cand; ++c) {
        const int32_t j = cand_idx[c];
        if (j < 0 || j >= seq_len) {
            if (out_scores) out_scores[c] = -std::numeric_limits<float>::infinity();
            continue;
        }
        const uint8_t* k_row = idx_k_cache_bytes + static_cast<size_t>(j) * row_bytes;
        float total = 0.0f;
        if (idx_int4 && idx_d == 128) {
            for (int h = 0; h < idx_h; ++h) {
                const float* q_h = iq + static_cast<size_t>(h) * 128ULL;
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    const uint8_t packed = k_row[d >> 1];
                    const uint32_t nib = (d & 1) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
                    uint16_t h_sc = 0u;
                    std::memcpy(&h_sc, k_row + 64 + static_cast<size_t>(d >> 5) * 2ULL, sizeof(uint16_t));
                    const float kv = (static_cast<float>(nib) - 7.5f) * exact_union_fp16_bits_to_f32_host(h_sc);
                    dot += q_h[d] * kv;
                }
                total += iw_scaled[h] * std::max(0.0f, dot);
            }
        } else {
            float k_scale = 0.0f;
            std::memcpy(&k_scale, k_row + idx_d, sizeof(float));
            for (int h = 0; h < idx_h; ++h) {
                const float* q_h = iq + static_cast<size_t>(h) * static_cast<size_t>(idx_d);
                float dot = 0.0f;
                for (int d = 0; d < idx_d; ++d) {
                    dot += q_h[d] * exact_union_fp8_e4m3fn_to_f32_host(k_row[d]);
                }
                total += iw_scaled[h] * std::max(0.0f, dot * k_scale);
            }
        }
        if (out_scores) out_scores[c] = total;
        valid.push_back(CandItem{exact_union_f32_to_sortable_u32_host(total), j});
    }

    if (static_cast<int>(valid.size()) <= topk) {
        for (size_t i = 0; i < valid.size(); ++i) {
            out_topk_idx[i] = valid[i].pos;
        }
        return static_cast<int32_t>(valid.size());
    }

    std::partial_sort(
        valid.begin(),
        valid.begin() + topk,
        valid.end(),
        [](const CandItem& a, const CandItem& b) {
            if (a.key != b.key) return a.key > b.key;
            return a.pos < b.pos;
        });
    for (int i = 0; i < topk; ++i) {
        out_topk_idx[i] = valid[static_cast<size_t>(i)].pos;
    }
    return static_cast<int32_t>(topk);
}

} // namespace nemochonk
} // namespace hf
