#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hf {
namespace nemochonk {
namespace pca_dsa {

// ============================================================================
// PF-3: Real-data 4M/8M DSA prefill breakthroughs (pure C++20, stdlib only).
//   A. Wide Key-Outer StreamIndex sweep planner  (P1: "128x" idx_k PCIe cut)
//   B. AdaptivePca0FnScreener                    (Theorem 5: max(K-PCA, Q-PCA) 0-FN)
//   C. Tile-Union sparse FA2 planner             (M=64 exact 0-ULP KV reuse)
// Every per-query / per-key / per-tile entry point is allocation-free.
// ============================================================================

// Core-v6 geometry (params.json): idx_dim=128, idx_heads=4, topk=2048, 8 DSA layers.
inline constexpr int    kIdxDim          = 128;
inline constexpr int    kIdxHeads        = 4;
inline constexpr int    kTopK            = 2048;
inline constexpr size_t kDsaLayers       = 8;
inline constexpr size_t kIdxKBytesPerTok = 72;             // INT4 WHT-128 idx_k row
inline constexpr size_t kIdxQBytesPerTok = size_t(kIdxHeads) * kIdxDim * 2;  // FP16 q_h (1024 B)
inline constexpr size_t kKvRowBytes      = 240;            // K4V2 per token per layer
inline constexpr size_t kMallBytes       = 96ULL << 20;    // RX 7900 XTX MALL
inline constexpr size_t kMallBudgetBytes = 16ULL << 20;    // resident budget for the wide sweep
inline constexpr double kPcieReadBps     = 25e9;           // PCIe 4.0 x16 host->device read (WSL2 /dev/dxg)

// ---------------------------------------------------------------------------
// Part A: Wide Key-Outer StreamIndex sweep planner (PF-3 P1)
// ---------------------------------------------------------------------------
inline constexpr int    kWideSbMin            = 1024;
inline constexpr int    kWideSbMax            = 4096;
inline constexpr int    kWideQuerySubTile     = 64;     // WMMA M_Q sub-tile inside the super-batch
inline constexpr size_t kWideKeyChunk         = 16384;  // streamed idx_k chunk (x 72 B = 1.125 MiB)
inline constexpr size_t kLegacyQueriesPerLoad = 32;     // MT=2: 32 queries per idx_k key load
inline constexpr size_t kLegacyKeyChunk       = 65536;  // == kStreamIndexKeyBlock (8 MiB BF16 scores)

// Causal rule (Core-v6 prefill): query q scores keys k <= q (inclusive diagonal).
inline bool causal_key_scored(size_t q, size_t k) noexcept { return k <= q; }

// A key block is needed by a query block iff at least one of its pairs is causal (k_lo <= q_hi - 1).
inline bool causal_block_needed(size_t q_lo, size_t q_hi, size_t k_lo, size_t k_hi) noexcept {
    return q_lo < q_hi && k_lo < k_hi && k_lo < q_hi;
}

// Exact number of causal (q, k) pairs, q in [q_lo, q_hi), k in [k_lo, k_hi), k <= q.
inline size_t causal_scored_pairs(size_t q_lo, size_t q_hi, size_t k_lo, size_t k_hi) noexcept {
    if (!causal_block_needed(q_lo, q_hi, k_lo, k_hi)) return 0;
    const size_t len        = k_hi - k_lo;
    const size_t q_full_lo  = std::max(q_lo, k_hi - 1);   // q >= k_hi - 1 scores the whole block
    const size_t q_part_lo  = std::max(q_lo, k_lo);       // k_lo <= q <  k_hi - 1 scores q + 1 - k_lo keys
    const size_t q_part_hi  = std::min(q_hi, k_hi - 1);
    size_t n = (q_hi > q_full_lo) ? (q_hi - q_full_lo) * len : 0;
    if (q_part_hi > q_part_lo) {
        const size_t m = q_part_hi - q_part_lo;
        const size_t a = q_part_lo + 1 - k_lo;            // first partial count
        const size_t b = q_part_hi - k_lo;                // last partial count
        n += (a + b) * m / 2;                             // a + b = 2a + m - 1 -> product is even
    }
    return n;
}

// Keys [0, keys_read) that a query tile ending at q_hi (exclusive) must stream: every key chunk holding a
// key <= q_hi - 1, read whole (the diagonal chunk is masked inside the kernel). Never a future chunk.
inline size_t causal_keys_read(size_t q_hi, size_t key_chunk, size_t L) noexcept {
    if (q_hi == 0) return 0;
    const size_t chunks = (q_hi - 1) / key_chunk + 1;
    return std::min(chunks * key_chunk, L);
}

struct KeyOuterSweepEstimate {
    size_t L                = 0;
    size_t queries_per_tile = 0;   // 32 (legacy MT=2) or S_sb (wide)
    size_t key_chunk        = 0;
    size_t tiles            = 0;
    size_t idx_k_bytes      = 0;   // exact causal idx_k PCIe reads over all layers
    size_t q_h2d_bytes      = 0;   // FP16 q_h upload over all layers (identical for every tiling)
    double wall_s           = 0.0; // idx_k_bytes / kPcieReadBps
};

// Exact causal PCIe estimator for a key-outer sweep. O(L / queries_per_tile), allocation-free.
inline KeyOuterSweepEstimate estimate_key_outer_sweep(
    size_t L, size_t queries_per_tile, size_t key_chunk,
    size_t num_layers = kDsaLayers, double pcie_read_bps = kPcieReadBps) noexcept
{
    KeyOuterSweepEstimate e{};
    e.L = L;
    e.queries_per_tile = queries_per_tile;
    e.key_chunk = key_chunk;
    if (L == 0 || queries_per_tile == 0 || key_chunk == 0) return e;
    e.tiles = (L + queries_per_tile - 1) / queries_per_tile;
    size_t keys = 0;
    for (size_t t = 0; t < e.tiles; ++t) {
        const size_t q_hi = std::min((t + 1) * queries_per_tile, L);
        keys += causal_keys_read(q_hi, key_chunk, L);
    }
    e.idx_k_bytes = keys * kIdxKBytesPerTok * num_layers;
    e.q_h2d_bytes = L * kIdxQBytesPerTok * num_layers;
    e.wall_s      = static_cast<double>(e.idx_k_bytes) / pcie_read_bps;
    return e;
}

// PF-3 headline closed form for the legacy path: 8 * 0.5 * (L/32) * L * 72 = 9 L^2 bytes.
inline double legacy_mt2_report_bytes(size_t L) noexcept {
    return 9.0 * static_cast<double>(L) * static_cast<double>(L);
}

struct WideKeyOuterSweepPlan {
    bool        valid          = false;
    const char* invalid_reason = "";
    size_t      L              = 0;
    size_t      S_sb           = 0;
    size_t      key_chunk      = 0;
    // Exact MALL footprint of one super-batch sweep (resident Q + w + one streamed idx_k chunk + one BF16 score sub-tile).
    size_t mall_q_bytes           = 0;
    size_t mall_w_bytes           = 0;
    size_t mall_key_chunk_bytes   = 0;
    size_t mall_score_tile_bytes  = 0;
    size_t mall_footprint_bytes   = 0;
    bool   mall_ok                = false;   // footprint <= 16 MiB <= MALL capacity
    size_t vram_running_topk_bytes = 0;      // S_sb * topk * (idx + f32): VRAM state, not MALL-resident
    KeyOuterSweepEstimate legacy;            // MT=2: 32 queries / key load, 64K key chunks
    KeyOuterSweepEstimate wide;              // S_sb queries / key load, kWideKeyChunk chunks
    double idx_k_reduction_x = 0.0;          // legacy.idx_k_bytes / wide.idx_k_bytes
};

// Plan the wide key-outer sweep for context length L and super-batch size S_sb in [1024, 4096]
// (multiple of the 64-query WMMA sub-tile). Allocation-free.
inline WideKeyOuterSweepPlan plan_wide_key_outer_sweep(size_t L, size_t S_sb = kWideSbMax) noexcept {
    WideKeyOuterSweepPlan p{};
    p.L = L;
    p.S_sb = S_sb;
    p.key_chunk = kWideKeyChunk;
    if (L == 0)                                { p.invalid_reason = "L must be > 0"; return p; }
    if (S_sb < kWideSbMin || S_sb > kWideSbMax) { p.invalid_reason = "S_sb must be in [1024, 4096]"; return p; }
    if (S_sb % kWideQuerySubTile != 0)          { p.invalid_reason = "S_sb must be a multiple of 64"; return p; }
    p.valid = true;

    p.mall_q_bytes          = S_sb * kIdxQBytesPerTok;                                          // 1..4 MiB FP16 q_h
    p.mall_w_bytes          = S_sb * kIdxHeads * sizeof(float);                                 // signed fp32 w_h
    p.mall_key_chunk_bytes  = kWideKeyChunk * kIdxKBytesPerTok;                                 // streamed once per super-batch
    p.mall_score_tile_bytes = size_t(kWideQuerySubTile) * kWideKeyChunk * sizeof(uint16_t);      // BF16 sub-tile
    p.mall_footprint_bytes  = p.mall_q_bytes + p.mall_w_bytes + p.mall_key_chunk_bytes + p.mall_score_tile_bytes;
    p.mall_ok               = p.mall_footprint_bytes <= kMallBudgetBytes && kMallBudgetBytes <= kMallBytes;
    p.vram_running_topk_bytes = S_sb * kTopK * (sizeof(int32_t) + sizeof(float));

    p.legacy = estimate_key_outer_sweep(L, kLegacyQueriesPerLoad, kLegacyKeyChunk);
    p.wide   = estimate_key_outer_sweep(L, S_sb, kWideKeyChunk);
    p.idx_k_reduction_x = (p.wide.idx_k_bytes > 0)
        ? static_cast<double>(p.legacy.idx_k_bytes) / static_cast<double>(p.wide.idx_k_bytes) : 0.0;
    return p;
}

// ---------------------------------------------------------------------------
// Part B: Theorem 5 adaptive max(K-PCA, Q-PCA) 0-FN signed-ReLU screener
// ---------------------------------------------------------------------------
inline constexpr int kPcaMaxRank = 96;                 // r in {32, 64, 96}

enum class PcaMode : uint8_t { K_PCA = 0, Q_PCA = 1 };

// Higham rounding constant gamma_n = n u / (1 - n u) for unit roundoff u.
constexpr double gamma_n(int n, double u) noexcept {
    const double nu = static_cast<double>(n) * u;
    return nu / (1.0 - nu);
}
inline constexpr double kUnitRoundoffF64 = 0x1p-53;
inline constexpr double kUnitRoundoffF32 = 0x1p-24;
inline constexpr double kGamma128F64     = gamma_n(kIdxDim, kUnitRoundoffF64);   // ~1.42e-14
inline constexpr double kGamma128F32     = gamma_n(kIdxDim, kUnitRoundoffF32);   // ~7.63e-6

inline double round_up(double x) noexcept {
    return std::nextafter(x, std::numeric_limits<double>::infinity());
}

// Theorem 1A (signedReluHeadUB): given |<q_h,k> - z_h| <= e_h and ANY signed w_h,
//   w_h * ReLU(<q_h,k>) <= w_h >= 0 ? w_h * ReLU(z_h + e_h) : w_h * ReLU(z_h - e_h).
inline double signed_relu_head_ub(double w, double z, double e) noexcept {
    const double zz = (w >= 0.0) ? (z + e) : (z - e);
    return w * (zz > 0.0 ? zz : 0.0);
}

// Per-layer offline-calibrated top-r orthonormal basis (rows U[0..r)). K_PCA is centred on the key
// mean (mu), Q_PCA is uncentred (mu must be all-zero).
struct PcaBasis {
    int     r    = 64;
    PcaMode mode = PcaMode::K_PCA;
    double  mu[kIdxDim]              = {};
    double  U[kPcaMaxRank][kIdxDim]  = {};
};

struct KeyProj {                       // stored with every idx_k row (r + 2 doubles here; fp32 on device)
    int    r    = 0;                   // rank the projections were fitted at
    double proj[kPcaMaxRank] = {};     // k_parallel
    double par_norm         = 0.0;     // ||k_parallel||, upward-rounded
    double perp             = 0.0;     // ||k_perp|| at rank r, upward-rounded
    // ||k_perp|| when screening at rank s <= r (Pythagoras: dropped projection energy re-joins the residual).
    [[nodiscard]] double perp_at(int s) const noexcept {
        if (s >= r) return perp;
        double tail2 = 0.0;
        for (int j = s; j < r; ++j) tail2 += proj[j] * proj[j];
        return round_up(std::sqrt(perp * perp + tail2) * (1.0 + kGamma128F64));
    }
};

struct QueryProj {                     // built once per query (all H heads share the key basis)
    int    r = 0;                      // rank the projections were fitted at
    double proj[kIdxHeads][kPcaMaxRank] = {};
    double par_norm[kIdxHeads]          = {};
    double perp[kIdxHeads]              = {};
    double mu_dot[kIdxHeads]            = {};   // <q_h, mu> (0 for Q_PCA)
    double w[kIdxHeads]                 = {};   // signed head weights
    [[nodiscard]] double perp_at(int h, int s) const noexcept {
        if (s >= r) return perp[h];
        double tail2 = 0.0;
        for (int j = s; j < r; ++j) tail2 += proj[h][j] * proj[h][j];
        return round_up(std::sqrt(perp[h] * perp[h] + tail2) * (1.0 + kGamma128F64));
    }
};

struct ScreenerConfig {
    double gamma   = kGamma128F32;   // relative guard: covers fp32 storage of the projected norms
    double abs_eps = 1e-9;           // absolute floor for last-bit / basis-orthogonality slack
};
// Project a raw D-vector onto the basis rows: v = v_parallel + v_perp (v is NOT centred).
inline void project_raw(const double* v, const PcaBasis& b, KeyProj& out) noexcept {
    out.r = b.r;
    for (int j = 0; j < kPcaMaxRank; ++j) out.proj[j] = 0.0;
    for (int j = 0; j < b.r; ++j) {
        double d = 0.0;
        for (int i = 0; i < kIdxDim; ++i) d += b.U[j][i] * v[i];
        out.proj[j] = d;
    }
    double perp2 = 0.0;
    for (int i = 0; i < kIdxDim; ++i) {
        double rec = 0.0;
        for (int j = 0; j < b.r; ++j) rec += out.proj[j] * b.U[j][i];
        const double e = v[i] - rec;
        perp2 += e * e;
    }
    double par2 = 0.0;
    for (int j = 0; j < b.r; ++j) par2 += out.proj[j] * out.proj[j];
    out.par_norm = round_up(std::sqrt(par2) * (1.0 + kGamma128F64));
    out.perp     = round_up(std::sqrt(perp2) * (1.0 + kGamma128F64));
}

// Project one key: k = mu + k_parallel + k_perp (K_PCA, centred) or k = k_parallel + k_perp (Q_PCA).
inline void project_key(const double* k, const PcaBasis& b, KeyProj& out) noexcept {
    double resid[kIdxDim];
    for (int i = 0; i < kIdxDim; ++i) resid[i] = k[i] - b.mu[i];
    project_raw(resid, b, out);
}

// Project one query (NEVER centred: <q_h, k> = <q_h, mu> + <q_h, k_tilde>) and keep its signed weights.
inline void project_query(const double (*q)[kIdxDim], const double* w, const PcaBasis& b, QueryProj& out) noexcept {
    out.r = b.r;
    for (int h = 0; h < kIdxHeads; ++h) {
        KeyProj t{};
        project_raw(q[h], b, t);
        for (int j = 0; j < kPcaMaxRank; ++j) out.proj[h][j] = t.proj[j];
        out.par_norm[h] = t.par_norm;
        out.perp[h]     = t.perp;
        double md = 0.0;
        for (int i = 0; i < kIdxDim; ++i) md += q[h][i] * b.mu[i];
        out.mu_dot[h] = md;
        out.w[h] = w[h];
    }
}
// Theorem 5 + Theorem 1A: certified, upward-rounded upper bound on sum_h w_h * ReLU(<q_h, k>).
//   <q_h, k> = <q_h, mu> + <q_par_h, k_par> + <q_perp_h, k_perp>      (orthogonality of the split)
//   |<q_perp_h, k_perp>| <= ||q_perp_h|| * ||k_perp||                  (Cauchy-Schwarz)
//   |dot rounding|       <= gamma * ||q_par_h|| * ||k_par||            (Higham gamma_n)
// Screening rank r may be <= the rank the projections were fitted at: the dropped projection energy is
// folded back into the residual (Pythagoras), so the split stays exact. r above the fitted rank is safe
// (those projections are zero).
inline double certified_score_ub(const QueryProj& q, const KeyProj& k, int r, const ScreenerConfig& c) noexcept {
    const int rr = std::min(r, k.r);
    double ub = 0.0;
    for (int h = 0; h < kIdxHeads; ++h) {
        double z = q.mu_dot[h];
        for (int j = 0; j < rr; ++j) z += q.proj[h][j] * k.proj[j];
        const double e = round_up(q.perp_at(h, rr) * k.perp_at(rr) * (1.0 + c.gamma)
                                  + c.gamma * q.par_norm[h] * k.par_norm + c.abs_eps);
        ub += signed_relu_head_ub(q.w[h], z, e);
    }
    return round_up(ub);
}

class AdaptivePca0FnScreener {
public:
    int             r   = 64;
    PcaMode         mode = PcaMode::K_PCA;
    ScreenerConfig  cfg{};

    constexpr AdaptivePca0FnScreener() = default;
    constexpr explicit AdaptivePca0FnScreener(int rank, PcaMode m, ScreenerConfig c = ScreenerConfig{}) noexcept
        : r(rank), mode(m), cfg(c) {}

    // Exact double-precision, upward-rounded certified upper bound on sum_h w_h ReLU(<q_h, k>).
    [[nodiscard]] double certified_ub(const QueryProj& q, const KeyProj& k) const noexcept {
        return certified_score_ub(q, k, r, cfg);
    }

    // 0-FN keep rule against tau <= true K-th best score: prune iff ub < tau.
    [[nodiscard]] bool keep(const QueryProj& q, const KeyProj& k, double tau) const noexcept {
        return certified_ub(q, k) >= tau;
    }

    // Screen n keys (row stride `stride` KeyProj entries); keep_mask[i] = 1 iff key i survives.
    // Returns the number of pruned keys. Allocation-free.
    size_t screen(const QueryProj& q, const KeyProj* keys, size_t n, size_t stride, double tau, uint8_t* keep_mask) const noexcept {
        size_t pruned = 0;
        for (size_t i = 0; i < n; ++i) {
            const bool kp = keep(q, keys[i * stride], tau);
            keep_mask[i] = kp ? 1u : 0u;
            pruned += kp ? 0u : 1u;
        }
        return pruned;
    }

    // Per-layer adaptive choice: the side with the larger measured mean skip wins.
    [[nodiscard]] static PcaMode adaptive_mode(double mean_skip_k, double mean_skip_q) noexcept {
        return (mean_skip_q > mean_skip_k) ? PcaMode::Q_PCA : PcaMode::K_PCA;
    }
};

// Reference exact Core-v6 score sum_h w_h ReLU(<q_h, k>) in double (independent of any basis).
inline double exact_signed_relu_score(const double (*q)[kIdxDim], const double* w, const double* k) noexcept {
    double s = 0.0;
    for (int h = 0; h < kIdxHeads; ++h) {
        double d = 0.0;
        for (int i = 0; i < kIdxDim; ++i) d += q[h][i] * k[i];
        s += w[h] * (d > 0.0 ? d : 0.0);
    }
    return s;
}

// ---------------------------------------------------------------------------
// Part C: Tile-Union sparse FA2 planner (M=64 adjacent queries, exact 0-ULP reuse)
// ---------------------------------------------------------------------------
inline constexpr int    kFa2TileQueries       = 64;
inline constexpr size_t kFa2ScratchBudgetBytes = 15ULL << 20;   // fits inside the 82.75 MiB exl3_ws scratch

// Exact deduplicated union of M Top-K index lists (K entries each, row-major). `scratch` must hold M*K
// int32 (512 KiB @ M=64, K=2048); on return scratch[0..n) is the sorted union and every input index is
// present. Allocation-free, O(M K log(M K)). The gather + injective remap of these rows is 0-ULP exact.
inline size_t tile_union_exact(const int32_t* lists, int M, int K, int32_t* scratch) noexcept {
    if (!lists || !scratch || M <= 0 || K <= 0) return 0;
    const size_t n = static_cast<size_t>(M) * static_cast<size_t>(K);
    std::copy(lists, lists + n, scratch);
    std::sort(scratch, scratch + n);
    return static_cast<size_t>(std::unique(scratch, scratch + n) - scratch);
}

// PF-3 first-order model for pairwise adjacent overlap p: E[|U_M|] <= K * (1 + (M - 1) * (1 - p)).
inline double expected_union_upper_bound(int K, int M, double p) noexcept {
    return static_cast<double>(K) * (1.0 + static_cast<double>(M - 1) * (1.0 - p));
}

struct TileUnionPlan {
    int    M = 0, K = 0;
    size_t L = 0;
    size_t union_rows   = 0;     // |U_M|
    double reuse_x      = 0.0;   // M * K / |U_M|
    size_t gather_bytes = 0;     // |U_M| * kKvRowBytes (exact H2D traffic for the tile)
    size_t naive_bytes  = 0;     // M * K * kKvRowBytes (no reuse)
    bool   fits_scratch = false; // gather_bytes <= budget (independent of L: only |U_M| matters)
};

inline TileUnionPlan plan_tile_union(size_t L, int M, int K, size_t union_rows,
                                     size_t budget_bytes = kFa2ScratchBudgetBytes) noexcept {
    TileUnionPlan p{};
    p.M = M;
    p.K = K;
    p.L = L;
    p.union_rows   = union_rows;
    p.naive_bytes  = static_cast<size_t>(M) * static_cast<size_t>(K) * kKvRowBytes;
    p.gather_bytes = union_rows * kKvRowBytes;
    p.reuse_x      = (union_rows > 0) ? static_cast<double>(p.naive_bytes) / static_cast<double>(p.gather_bytes) : 0.0;
    p.fits_scratch = p.gather_bytes <= budget_bytes;
    return p;
}

} // namespace pca_dsa
} // namespace nemochonk
} // namespace hf
