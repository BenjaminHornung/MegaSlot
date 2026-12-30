#pragma once
// ============================================================================
// Native-Linux pack / C: exact row union in ONE kernel (NEFON_DSA_UNION_BITMAP=1).
//
// The sort-based union (nemochonk_exact_union.hpp) is a chain of 13 dependent kernels per DSA layer: pack,
// 3 x (histogram, scan, scatter), flags, prefix, finalize. The keys are row numbers, so a bitmap does the same
// job in one step: 262,144 rows are 32 KiB of LDS. One workgroup of 1,024 lanes marks the rows, ranks them with a
// popcount prefix sum and writes both result lists.
//
//   rows <= 262,144 (every hot-tier setup): one workgroup, output identical to the sort-based path, bit for bit.
//   more rows: one workgroup per 262,144 rows, with no communication between them. Tile t starts at the number of
//   valid entries (duplicates included) that lie below it. That bound needs no other tile's result, stays <= N, and
//   leaves gaps in the row list. Gaps hold -1, the gather skips them, and d_union_count is the last used slot + 1.
//
// The phases below are the kernel body between two barriers. The device kernel and the CPU test run the same source.
// ============================================================================
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define BMU_FN __host__ __device__ __forceinline__
#else
#define BMU_FN inline
#endif

#if defined(__clang__)
#define BMU_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define BMU_NO_UNROLL
#endif

namespace hf {
namespace nemochonk {
namespace bmu {

inline constexpr int kTileBits = 18;
inline constexpr int kTileRows = 1 << kTileBits;      // 262,144 rows per workgroup
inline constexpr int kWords    = kTileRows / 32;      // 8,192 words = 32 KiB of LDS
inline constexpr int kLanes    = 1024;                // 32 waves of 32 lanes on one WGP
inline constexpr int kWordsPerLane = kWords / kLanes; // 8

inline constexpr int tiles(int max_rows) noexcept { return max_rows <= kTileRows ? 1 : (max_rows + kTileRows - 1) / kTileRows; }

// Active-tile early-out (tile 0 always runs to write *d_union_count and invalid-entry -1 remaps).
BMU_FN bool tile_is_active(int tile, int eff_past, int M) noexcept {
    if (tile <= 0) return true;
    const int64_t end_tok = static_cast<int64_t>(eff_past) + static_cast<int64_t>(M);
    return end_tok > (static_cast<int64_t>(tile) << kTileBits);
}

struct Lds {                                          // 32 + 16 + 4 KiB + 12 B = 53,260 B of the 64 KiB limit
    uint32_t bits[kWords];
    uint16_t rank[kWords];                            // set bits below this word, inside the tile (N <= 45,056)
    uint32_t scan[kLanes];
    uint32_t below, mine, valid;                      // entries below this tile, inside it, and in total
};
static_assert(sizeof(Lds) <= 65536);

struct Args {
    const int32_t* topk;                              // [M * K]
    const int32_t* counts;                            // [M] or null
    int past, M, K;
    int32_t* unique_pos;                              // [M * K]
    int32_t* remap;                                   // [M * K]: slot in unique_pos, or -1
    int32_t* count;                                   // slots in use
};

struct Lane {                                         // private registers that live across barriers
    uint32_t u = 0;
};

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
BMU_FN void lds_or(uint32_t* p, uint32_t v) { atomicOr(p, v); }
BMU_FN void lds_add(uint32_t* p, uint32_t v) { atomicAdd(p, v); }
BMU_FN int popc(uint32_t v) { return __popc(v); }
BMU_FN int lsb(uint32_t v) { return __ffs(static_cast<int>(v)) - 1; }
#else
BMU_FN void lds_or(uint32_t* p, uint32_t v) { *p |= v; }
BMU_FN void lds_add(uint32_t* p, uint32_t v) { *p += v; }
BMU_FN int popc(uint32_t v) { return __builtin_popcount(v); }
BMU_FN int lsb(uint32_t v) { return __builtin_ctz(v); }
#endif

inline constexpr int kBatch = 8;                      // needs K >= 8: a batch then touches at most two lists

// Rows of the entries [i0, min(i0 + 8, e)); -1 marks an entry that is beyond its list's count, negative or not yet
// part of the sequence. All eight loads are in flight together: with K = 2048 and M = 4 a lane needs one round trip.
BMU_FN void load_rows(const Args& a, int i0, int e, int cap, int32_t (&v)[kBatch]) {
    for (int k = 0; k < kBatch; ++k) v[k] = a.topk[i0 + k < e ? i0 + k : e - 1];
    const int m = i0 / a.K, m1 = m + 1 < a.M ? m + 1 : m;
    const int j = i0 - m * a.K, left = a.K - j;       // the first `left` entries belong to list m, the rest to m + 1
    int n0 = a.K, n1 = a.K;
    if (a.counts) {
        n0 = a.counts[m] < n0 ? a.counts[m] : n0;
        n1 = a.counts[m1] < n1 ? a.counts[m1] : n1;
    }
    const int hi0 = a.past + m + 1 < cap ? a.past + m + 1 : cap, hi1 = a.past + m + 2 < cap ? a.past + m + 2 : cap;
    for (int k = 0; k < kBatch; ++k) {                // no short-circuit: this has to stay branch-free on the device
        const bool next = k >= left;
        const int jj = next ? k - left : j + k, n = next ? n1 : n0, hi = next ? hi1 : hi0;
        const bool ok = (jj < n) & (i0 + k < e) & (static_cast<uint32_t>(v[k]) < static_cast<uint32_t>(hi));
        v[k] = ok ? v[k] : -1;
    }
}

BMU_FN void phase_clear(Lds& s, int t) {
    for (int w = t; w < kWords; w += kLanes) s.bits[w] = 0u;
    if (t == 0) { s.below = 0u; s.mine = 0u; s.valid = 0u; }
}

// Each lane takes a run of consecutive entries, so lanes of a wave rarely hit the same word. Straight-line code: an
// entry of another tile (or no entry) ors a zero.
BMU_FN void phase_mark(Lds& s, const Args& a, int tile, int n_tiles, int t) {
    const int N = a.M * a.K, per = (N + kLanes - 1) / kLanes, cap = n_tiles << kTileBits;
    uint32_t below = 0u, mine = 0u, valid = 0u;
    BMU_NO_UNROLL
    for (int i = t * per, e = (i + per < N) ? i + per : N; i < e; i += kBatch) {
        int32_t v[kBatch];
        load_rows(a, i, e, cap, v);
        for (int k = 0; k < kBatch; ++k) {
            const int pt = v[k] >> kTileBits;                         // -1 for no entry
            const uint32_t in = pt == tile ? 1u : 0u;
            valid += v[k] >= 0 ? 1u : 0u;
            below += ((v[k] >= 0) & (pt < tile)) ? 1u : 0u;
            mine += in;
            if (in) {
                lds_or(&s.bits[(v[k] & (kTileRows - 1)) >> 5], 1u << (v[k] & 31));
            }
        }
    }
    lds_add(&s.below, below);
    lds_add(&s.mine, mine);
    lds_add(&s.valid, valid);
}

BMU_FN void phase_count(Lds& s, int t) {
    uint32_t run = 0u;
    for (int w = t * kWordsPerLane; w < (t + 1) * kWordsPerLane; ++w) {
        s.rank[w] = static_cast<uint16_t>(run);
        run += static_cast<uint32_t>(popc(s.bits[w]));
    }
    s.scan[t] = run;
}

// Hillis-Steele over the lanes: read, barrier, add, barrier for off = 1, 2, 4, ... < kLanes.
BMU_FN uint32_t phase_scan_read(const Lds& s, int t, int off) { return t >= off ? s.scan[t - off] : 0u; }
BMU_FN void phase_scan_add(Lds& s, int t, uint32_t v) { s.scan[t] += v; }

BMU_FN void phase_rank(Lds& s, int t) {
    const uint32_t base = t > 0 ? s.scan[t - 1] : 0u;
    if (base)
        for (int w = t * kWordsPerLane; w < (t + 1) * kWordsPerLane; ++w)
            s.rank[w] = static_cast<uint16_t>(s.rank[w] + base);
}

// Wave-90 T1: 2-barrier warp-shuffle rank helper (100% bit-exact to Hillis-Steele + phase_rank).
BMU_FN void phase_rank_from_base(Lds& s, int t, uint32_t base) {
    if (base)
        for (int w = t * kWordsPerLane; w < (t + 1) * kWordsPerLane; ++w)
            s.rank[w] = static_cast<uint16_t>(s.rank[w] + base);
}

BMU_FN void phase_emit(const Lds& s, const Args& a, int tile, int n_tiles, int t) {
    const uint32_t uniq = s.scan[kLanes - 1];
    const int base = static_cast<int>(s.below);
    // Neighbouring words go to different lanes: dense runs of recent rows spread over the workgroup.
    BMU_NO_UNROLL
    for (int w = t; w < kWords; w += kLanes) {
        uint32_t b = s.bits[w];
        int slot = base + s.rank[w];
        while (b) {
            a.unique_pos[slot++] = (tile << kTileBits) + w * 32 + lsb(b);
            b &= b - 1u;
        }
    }
    if (n_tiles > 1)
        for (uint32_t i = uniq + static_cast<uint32_t>(t); i < s.mine; i += kLanes) a.unique_pos[base + static_cast<int>(i)] = -1;
    if (t == 0 && tile == 0) *a.count = static_cast<int32_t>(n_tiles > 1 ? s.valid : uniq);

    const int N = a.M * a.K, per = (N + kLanes - 1) / kLanes, cap = n_tiles << kTileBits;
    BMU_NO_UNROLL
    for (int i = t * per, e = (i + per < N) ? i + per : N; i < e; i += kBatch) {
        int32_t v[kBatch];
        load_rows(a, i, e, cap, v);
        for (int k = 0; k < kBatch; ++k) {
            const int w = (v[k] & (kTileRows - 1)) >> 5;
            const int slot = base + s.rank[w] + popc(s.bits[w] & ((1u << (v[k] & 31)) - 1u));
            const int owner = v[k] < 0 ? 0 : v[k] >> kTileBits;       // tile 0 writes the -1 of invalid entries
            if (owner == tile && i + k < e) a.remap[i + k] = v[k] < 0 ? -1 : slot;
        }
    }
}

} // namespace bmu
} // namespace nemochonk
} // namespace hf
