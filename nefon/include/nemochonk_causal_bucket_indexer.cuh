#pragma once
// ============================================================================
// nemochonk_causal_bucket_indexer.cuh
// W32C-4 / WP#11 + WP#12 Track 4:
//   - 64K-epoch (65,536-token) 6-bit SimHash causal semantic packer
//   - Certified FN=0 Stage-1 Ball-CS upper bound for arbitrary signed w_h
//   - Certified FN=0 Stage-2 U_split upper bound for arbitrary signed w_h
//   - HIP device kernels + host launch wrappers
//
// Exact model:
//   S(q, k) = sum_{h=0..3} w_h * ReLU(q_h . k),  ANY signed w_h.
// Zero false negatives (FN = 0) and zero causal leaks (k.pos <= q_pos).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define CAUSAL_BUCKET_DEVICE 1
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#define CAUSAL_BUCKET_DEVICE 1
#else
#define CAUSAL_BUCKET_DEVICE 0
#endif

namespace hf::nemochonk::causal_bucket {

inline constexpr int      kDim              = 128;
inline constexpr int      kHeads            = 4;
inline constexpr uint32_t kEpochTokens      = 65536u; // 64K complete epoch
inline constexpr uint32_t kSimHashBits      = 6u;     // 64 semantic buckets
inline constexpr uint32_t kSimHashBuckets   = 1u << kSimHashBits;
inline constexpr uint32_t kMicroBlockKeys   = 64u;    // <=64 keys per micro-block
inline constexpr double   kDefaultFpGuard   = 1e-4;

// Metadata fields listed by WP#12/W32C-4:
//   128 B centroid + 4 B c_scale + 4 B radius + 4 B min_pos + 4 B max_pos
//   = 144 B total (aligned to 8 B). No extra padding.
struct alignas(8) EpochBucketMeta {
    int8_t  centroid[kDim];
    float   c_scale;
    float   radius;
    int32_t min_pos;
    int32_t max_pos;
};
inline constexpr std::size_t kEpochBucketMetaBytes = sizeof(EpochBucketMeta);
static_assert(sizeof(EpochBucketMeta) == 144,
              "EpochBucketMeta: 128+4+4+4+4 = 144 B (136 in brief is arithmetic slip)");

// ----------------------------------------------------------------------------
// Exact score + certified bounds (host double accumulation, signed w_h).
// ----------------------------------------------------------------------------
inline double exact_relu_score_signed_flat(
    const float* q_flat, const float* w, const float* k) noexcept
{
    double s = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q_flat + h * kDim;
        double dot = 0.0;
        for (int d = 0; d < kDim; ++d) {
            dot += static_cast<double>(qh[d]) * static_cast<double>(k[d]);
        }
        if (dot > 0.0) s += static_cast<double>(w[h]) * dot;
    }
    return s;
}

inline double exact_relu_score_signed_2d(
    const float q[kHeads][kDim], const float w[kHeads], const float k[kDim]) noexcept
{
    return exact_relu_score_signed_flat(&q[0][0], w, k);
}

inline double exact_relu_score_signed(
    const float* q_flat, const float* w, const float* k) noexcept
{
    return exact_relu_score_signed_flat(q_flat, w, k);
}

inline double exact_relu_score_signed(
    const float q[kHeads][kDim], const float w[kHeads], const float k[kDim]) noexcept
{
    return exact_relu_score_signed_flat(&q[0][0], w, k);
}

// Stage-1 Ball-CS: exact FN=0 upper bound for arbitrary signed w_h.
// For each head: dot_k = q_h.k = dot_c + q_h.(k-c), |q_h.(k-c)| <= ||q_h|| * radius.
//   w_h >= 0: w_h * max(0, dot_c + ||q_h||*radius)
//   w_h <  0: w_h * max(0, dot_c - ||q_h||*radius)
// err >= fp guard covers double dot rounding plus q/c/radius error.
inline double ball_cs_upper_bound_core(
    const float* q_flat, const float* w, const double* c,
    double radius, double fp_eps_guard) noexcept
{
    const double r = (radius > 0.0) ? radius : 0.0;
    double c_norm2 = 0.0;
    for (int d = 0; d < kDim; ++d) c_norm2 += c[d] * c[d];
    const double c_norm = std::sqrt(c_norm2);
    double ub = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q_flat + h * kDim;
        double dot = 0.0, q_norm2 = 0.0, abs_qc = 0.0;
        for (int d = 0; d < kDim; ++d) {
            const double qd = static_cast<double>(qh[d]);
            dot += qd * c[d];
            q_norm2 += qd * qd;
            abs_qc += std::fabs(qd * c[d]);
        }
        const double q_norm = std::sqrt(q_norm2);
        const double err = fp_eps_guard * (abs_qc + q_norm * (r + c_norm) + 1.0);
        const double hi = dot + q_norm * r + err;
        const double lo = dot - q_norm * r - err;
        const double wh = static_cast<double>(w[h]);
        if (wh >= 0.0) ub += wh * (hi > 0.0 ? hi : 0.0);
        else           ub += wh * (lo > 0.0 ? lo : 0.0);
    }
    return ub;
}

inline double ball_cs_upper_bound_signed(
    const float* q_flat, const float* w, const float* c,
    double radius, double fp_eps_guard = kDefaultFpGuard) noexcept
{
    double cd[kDim];
    for (int d = 0; d < kDim; ++d) cd[d] = static_cast<double>(c[d]);
    return ball_cs_upper_bound_core(q_flat, w, cd, radius, fp_eps_guard);
}

inline double ball_cs_upper_bound_signed(
    const float q[kHeads][kDim], const float w[kHeads], const float c[kDim],
    double radius, double fp_eps_guard = kDefaultFpGuard) noexcept
{
    return ball_cs_upper_bound_signed(&q[0][0], w, c, radius, fp_eps_guard);
}

inline double ball_cs_upper_bound_signed(
    const float* q_flat, const float* w, const EpochBucketMeta& bm,
    double fp_eps_guard = kDefaultFpGuard) noexcept
{
    double cd[kDim];
    const double scale = static_cast<double>(bm.c_scale);
    for (int d = 0; d < kDim; ++d) {
        cd[d] = static_cast<double>(bm.centroid[d]) * scale;
    }
    return ball_cs_upper_bound_core(
        q_flat, w, cd, static_cast<double>(bm.radius), fp_eps_guard);
}

inline double ball_cs_upper_bound_signed(
    const float q[kHeads][kDim], const float w[kHeads],
    const EpochBucketMeta& bm, double fp_eps_guard = kDefaultFpGuard) noexcept
{
    return ball_cs_upper_bound_signed(&q[0][0], w, bm, fp_eps_guard);
}

// Stage-2 U_split: exact FN=0 upper bound for ANY signed w_h.
//   q_pos[d] = sum_{h:w_h>=0} w_h q_h[d]
//   q_abs[d] = sum_{h:w_h>=0} w_h |q_h[d]|
//   q_neg[d] = sum_{h:w_h<0} (-w_h) q_h[d]
//   UB(q,k) = 0.5*(q_pos.k + q_abs.|k|) - ReLU(q_neg.k)
struct SplitSignQueries {
    double q_pos[kDim]{};
    double q_abs[kDim]{};
    double q_neg_sum[kDim]{};
};

inline SplitSignQueries build_split_sign_queries(
    const float* q_flat, const float* w) noexcept
{
    SplitSignQueries s;
    for (int d = 0; d < kDim; ++d) {
        double qp = 0.0, qa = 0.0, qn = 0.0;
        for (int h = 0; h < kHeads; ++h) {
            const double qd = static_cast<double>(q_flat[h * kDim + d]);
            const double wh = static_cast<double>(w[h]);
            if (wh >= 0.0) {
                qp += wh * qd;
                qa += wh * std::fabs(qd);
            } else {
                qn += (-wh) * qd;
            }
        }
        s.q_pos[d] = qp;
        s.q_abs[d] = qa;
        s.q_neg_sum[d] = qn;
    }
    return s;
}

inline SplitSignQueries build_split_sign_queries(
    const float q[kHeads][kDim], const float w[kHeads]) noexcept
{
    return build_split_sign_queries(&q[0][0], w);
}

inline double u_split_upper_bound_signed(
    const SplitSignQueries& s, const float* k,
    double fp_eps_guard = kDefaultFpGuard) noexcept
{
    double dp = 0.0, da = 0.0, dn = 0.0;
    double adp = 0.0, ada = 0.0, adn = 0.0;
    for (int d = 0; d < kDim; ++d) {
        const double kd = static_cast<double>(k[d]);
        const double vp = s.q_pos[d] * kd;
        const double va = s.q_abs[d] * std::fabs(kd);
        const double vn = s.q_neg_sum[d] * kd;
        dp += vp; da += va; dn += vn;
        adp += std::fabs(vp); ada += std::fabs(va); adn += std::fabs(vn);
    }
    const double ep = fp_eps_guard * (adp + 1.0);
    const double ea = fp_eps_guard * (ada + 1.0);
    const double en = fp_eps_guard * (adn + 1.0);
    const double pos_ub = 0.5 * ((dp + ep) + (da + ea));
    const double dn_lo = dn - en;
    return pos_ub - (dn_lo > 0.0 ? dn_lo : 0.0);
}

inline double u_split_upper_bound_signed(
    const float* q_flat, const float* w, const float* k,
    double fp_eps_guard = kDefaultFpGuard) noexcept
{
    return u_split_upper_bound_signed(
        build_split_sign_queries(q_flat, w), k, fp_eps_guard);
}

inline double u_split_upper_bound_signed(
    const float q[kHeads][kDim], const float w[kHeads], const float k[kDim],
    double fp_eps_guard = kDefaultFpGuard) noexcept
{
    return u_split_upper_bound_signed(&q[0][0], w, k, fp_eps_guard);
}

// ----------------------------------------------------------------------------
// Causal state helpers (completed epochs: zero per-key branches).
// ----------------------------------------------------------------------------
inline int epoch_causal_state(const EpochBucketMeta& bm, uint32_t q_pos) noexcept {
    if (q_pos < static_cast<uint32_t>(bm.min_pos)) return -1; // future
    if (static_cast<uint32_t>(bm.max_pos) <= q_pos) return 1; // fully causal
    return 0;                                                  // boundary mask
}

// ----------------------------------------------------------------------------
// 64K-Epoch 6-bit SimHash Semantic Packer
// ----------------------------------------------------------------------------
using SimHashPlanes =
    std::array<std::array<float, kDim>, kSimHashBits>;

struct PackedCorpus {
    std::vector<EpochBucketMeta> metas;
    std::vector<uint32_t> key_offsets;
    std::vector<uint32_t> key_counts;
    std::vector<uint32_t> block_epochs;
    std::vector<uint32_t> block_buckets;
    std::vector<uint8_t>  block_epoch_completed;
    std::vector<int32_t>  key_positions; // packed key positions
    std::vector<float>    keys;          // packed [n_keys, kDim]
    uint32_t n_completed_epochs = 0;
    uint32_t n_epochs_present   = 0;

    std::size_t n_blocks() const noexcept { return metas.size(); }
    std::size_t n_keys() const noexcept { return key_positions.size(); }
};

class Epoch64kSemanticPacker {
public:
    explicit Epoch64kSemanticPacker(uint64_t seed = 0x9e3779b97f4a7c15ULL) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (uint32_t b = 0; b < kSimHashBits; ++b) {
            for (int d = 0; d < kDim; ++d) planes_[b][d] = nd(rng);
        }
    }

    const SimHashPlanes& planes() const noexcept { return planes_; }
    void set_planes(const SimHashPlanes& p) noexcept { planes_ = p; }

    uint32_t bucket_for_key(const float* k) const noexcept {
        uint32_t code = 0u;
        for (uint32_t b = 0; b < kSimHashBits; ++b) {
            double acc = 0.0;
            for (int d = 0; d < kDim; ++d) {
                acc += static_cast<double>(k[d]) * static_cast<double>(planes_[b][d]);
            }
            if (acc >= 0.0) code |= (1u << b);
        }
        return code;
    }

    // positions.size() must equal keys.size() / kDim.
    // Keys are grouped by (epoch = pos / 65536, simhash6 bucket), ordered by
    // ascending position within each bucket, then split into <=64-key micro-blocks.
    PackedCorpus pack(const std::vector<int32_t>& positions,
                      const std::vector<float>&   keys) const {
        PackedCorpus out;
        if (positions.empty() || keys.size() != positions.size() * static_cast<std::size_t>(kDim)) {
            return out;
        }
        const std::size_t n = positions.size();
        int32_t max_pos_i32 = positions[0];
        for (std::size_t i = 1; i < n; ++i) {
            if (positions[i] > max_pos_i32) max_pos_i32 = positions[i];
        }
        const uint32_t n_epochs =
            static_cast<uint32_t>(max_pos_i32 >= 0 ? max_pos_i32 : 0) / kEpochTokens + 1u;
        out.n_epochs_present = n_epochs;

        std::vector<std::vector<uint32_t>> buckets(
            static_cast<std::size_t>(n_epochs) * kSimHashBuckets);
        std::vector<uint32_t> epoch_count(n_epochs, 0u);
        std::vector<int32_t> epoch_min(n_epochs, std::numeric_limits<int32_t>::max());
        std::vector<int32_t> epoch_max(n_epochs, std::numeric_limits<int32_t>::min());

        for (std::size_t i = 0; i < n; ++i) {
            const int32_t p = positions[i];
            const uint32_t e = static_cast<uint32_t>(p >= 0 ? p : 0) / kEpochTokens;
            const uint32_t b = bucket_for_key(keys.data() + i * static_cast<std::size_t>(kDim));
            buckets[static_cast<std::size_t>(e) * kSimHashBuckets + b]
                .push_back(static_cast<uint32_t>(i));
            ++epoch_count[e];
            if (p < epoch_min[e]) epoch_min[e] = p;
            if (p > epoch_max[e]) epoch_max[e] = p;
        }

        std::vector<uint8_t> epoch_completed(n_epochs, 0u);
        for (uint32_t e = 0; e < n_epochs; ++e) {
            const int32_t lo = static_cast<int32_t>(e * kEpochTokens);
            const int32_t hi = static_cast<int32_t>((e + 1u) * kEpochTokens - 1u);
            if (epoch_count[e] == kEpochTokens && epoch_min[e] == lo && epoch_max[e] == hi) {
                epoch_completed[e] = 1u;
                ++out.n_completed_epochs;
            }
        }

        out.keys.reserve(keys.size());
        out.key_positions.reserve(n);
        out.metas.reserve(n / (kMicroBlockKeys / 2u) + 8u);

        for (uint32_t e = 0; e < n_epochs; ++e) {
            for (uint32_t b = 0; b < kSimHashBuckets; ++b) {
                auto& cell = buckets[static_cast<std::size_t>(e) * kSimHashBuckets + b];
                if (cell.empty()) continue;
                std::sort(cell.begin(), cell.end(), [&](uint32_t a, uint32_t c) {
                    if (positions[a] != positions[c]) return positions[a] < positions[c];
                    return a < c;
                });
                for (std::size_t beg = 0; beg < cell.size(); beg += kMicroBlockKeys) {
                    const std::size_t cnt = std::min<std::size_t>(
                        kMicroBlockKeys, cell.size() - beg);
                    EpochBucketMeta meta{};
                    double mean[kDim]{};
                    for (std::size_t j = 0; j < cnt; ++j) {
                        const uint32_t idx = cell[beg + j];
                        const float* kp = keys.data() + static_cast<std::size_t>(idx) * kDim;
                        for (int d = 0; d < kDim; ++d) {
                            mean[d] += static_cast<double>(kp[d]);
                        }
                    }
                    const double inv_cnt = 1.0 / static_cast<double>(cnt);
                    double max_abs = 0.0;
                    for (int d = 0; d < kDim; ++d) {
                        mean[d] *= inv_cnt;
                        const double av = std::fabs(mean[d]);
                        if (av > max_abs) max_abs = av;
                    }
                    double scale = (max_abs > 0.0) ? (max_abs / 127.0) : 1.0;
                    if (!(scale > 0.0) || !std::isfinite(scale)) scale = 1.0;
                    meta.c_scale = static_cast<float>(scale);
                    const double scale_stored = static_cast<double>(meta.c_scale);
                    double c_deq[kDim];
                    for (int d = 0; d < kDim; ++d) {
                        long long qi = static_cast<long long>(
                            std::llround(mean[d] / scale_stored));
                        if (qi > 127) qi = 127;
                        if (qi < -127) qi = -127;
                        meta.centroid[d] = static_cast<int8_t>(qi);
                        c_deq[d] = static_cast<double>(qi) * scale_stored;
                    }
                    double max_r2 = 0.0;
                    int32_t mn = std::numeric_limits<int32_t>::max();
                    int32_t mx = std::numeric_limits<int32_t>::min();
                    for (std::size_t j = 0; j < cnt; ++j) {
                        const uint32_t idx = cell[beg + j];
                        const float* kp = keys.data() + static_cast<std::size_t>(idx) * kDim;
                        double r2 = 0.0;
                        for (int d = 0; d < kDim; ++d) {
                            const double diff = static_cast<double>(kp[d]) - c_deq[d];
                            r2 += diff * diff;
                        }
                        if (r2 > max_r2) max_r2 = r2;
                        if (positions[idx] < mn) mn = positions[idx];
                        if (positions[idx] > mx) mx = positions[idx];
                    }
                    double radius = std::sqrt(max_r2);
                    float rf = static_cast<float>(radius);
                    if (!(static_cast<double>(rf) >= radius)) {
                        rf = std::nextafterf(rf, std::numeric_limits<float>::infinity());
                    }
                    rf = std::nextafterf(rf, std::numeric_limits<float>::infinity());
                    if (!std::isfinite(rf)) rf = std::numeric_limits<float>::max();
                    meta.radius = rf;
                    meta.min_pos = mn;
                    meta.max_pos = mx;

                    const uint32_t k_off = static_cast<uint32_t>(out.key_positions.size());
                    out.metas.push_back(meta);
                    out.key_offsets.push_back(k_off);
                    out.key_counts.push_back(static_cast<uint32_t>(cnt));
                    out.block_epochs.push_back(e);
                    out.block_buckets.push_back(b);
                    out.block_epoch_completed.push_back(epoch_completed[e]);
                    for (std::size_t j = 0; j < cnt; ++j) {
                        const uint32_t idx = cell[beg + j];
                        out.key_positions.push_back(positions[idx]);
                        const float* kp = keys.data() + static_cast<std::size_t>(idx) * kDim;
                        out.keys.insert(out.keys.end(), kp, kp + kDim);
                    }
                }
            }
        }
        return out;
    }

private:
    SimHashPlanes planes_{};
};

// Block-level causal classification:
//   completed epoch (epoch < q_pos / 65536): full causal WITHOUT consulting
//   per-key positions (zero per-key causal branches);
//   active epoch: exact (min_pos, max_pos) guard (-1 future, 0 boundary, 1 full).
inline int block_causal_state(
    const PackedCorpus& corpus, std::size_t bi, uint32_t q_pos) noexcept
{
    const uint32_t q_epoch = q_pos / kEpochTokens;
    if (corpus.block_epochs[bi] < q_epoch) return 1;
    return epoch_causal_state(corpus.metas[bi], q_pos);
}

// ----------------------------------------------------------------------------
// HIP / CUDA device kernels (ready to wire into opus_k2 scan in Wave-33).
// ----------------------------------------------------------------------------
#if CAUSAL_BUCKET_DEVICE

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define CB_SHFL_XOR(v, m) __shfl_xor((v), (m))
#else
#define CB_SHFL_XOR(v, m) __shfl_xor_sync(0xFFFFFFFFu, (v), (m))
#endif

__device__ __forceinline__ float cb_warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += CB_SHFL_XOR(v, off);
    return v;
}

// Stage-1: one warp per <=64-key semantic micro-block. 256 threads = 8 warps/CTA.
// Completed epoch blocks (block_epoch < q_pos / 65536) are full causal with ZERO
// per-key causal branches; active-epoch blocks consult exact (min_pos,max_pos).
__global__ __launch_bounds__(256)
void causal_bucket_ball_screen_kernel(
    const float* __restrict__ iq,                  // [4, 128]
    const float* __restrict__ iw,                  // [4] signed weights
    const EpochBucketMeta* __restrict__ meta,      // [n_blocks]
    const uint32_t* __restrict__ block_epochs,     // [n_blocks]
    int n_blocks,
    uint32_t q_pos,
    float tau,
    float fp_eps_guard,
    uint32_t* __restrict__ out_full_blocks,
    uint32_t* __restrict__ out_boundary_blocks,
    uint32_t* __restrict__ counts2)                // [0]=full, [1]=boundary
{
    const int warp_global = static_cast<int>(blockIdx.x) * 8 +
                            (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= n_blocks) return;
    const uint32_t bi = static_cast<uint32_t>(warp_global);
    const EpochBucketMeta& bm = meta[bi];

    const uint32_t q_epoch = q_pos / kEpochTokens;
    bool full_causal = false;
    if (block_epochs[bi] < q_epoch) {
        full_causal = true; // completed epoch: max_pos <= q_pos guaranteed
    } else {
        if (q_pos < static_cast<uint32_t>(bm.min_pos)) return; // future block
        full_causal = (static_cast<uint32_t>(bm.max_pos) <= q_pos);
    }

    const int d0 = lane << 2;
    const int8_t* cp = bm.centroid + d0;
    const float sc = bm.c_scale;
    const float c0 = static_cast<float>(cp[0]) * sc;
    const float c1 = static_cast<float>(cp[1]) * sc;
    const float c2 = static_cast<float>(cp[2]) * sc;
    const float c3 = static_cast<float>(cp[3]) * sc;
    const float rb = fmaxf(bm.radius, 0.0f);
    float local_c2 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
    const float cnorm = sqrtf(cb_warp_sum_f32(local_c2));

    float ub = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(
            iq + static_cast<std::size_t>(h) * kDim + d0);
        const float ldot = qv.x * c0 + qv.y * c1 + qv.z * c2 + qv.w * c3;
        const float labs = fabsf(qv.x * c0) + fabsf(qv.y * c1) +
                           fabsf(qv.z * c2) + fabsf(qv.w * c3);
        const float lq2  = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        const float dotc = cb_warp_sum_f32(ldot);
        const float absqc = cb_warp_sum_f32(labs);
        const float qnorm = sqrtf(cb_warp_sum_f32(lq2));
        const float err = fp_eps_guard * (absqc + qnorm * (rb + cnorm) + 1.0f);
        const float wh = iw[h];
        if (wh >= 0.0f) {
            const float hi = dotc + qnorm * rb + err;
            ub += wh * fmaxf(0.0f, hi);
        } else {
            const float lo = dotc - qnorm * rb - err;
            ub += wh * fmaxf(0.0f, lo);
        }
    }

    if (lane == 0 && ub >= tau) {
        const uint32_t pos = atomicAdd(full_causal ? (counts2 + 0) : (counts2 + 1), 1u);
        if (full_causal) out_full_blocks[pos] = bi;
        else             out_boundary_blocks[pos] = bi;
    }
}

// Stage-2: exact U_split screen + exact 4-head ReLU rescore for selected blocks.
// One CTA (256 threads = 64 keys x 4 lanes/key) per selected block.
__global__ __launch_bounds__(256)
void causal_bucket_usplit_rescore_kernel(
    const float* __restrict__ iq,                  // [4, 128]
    const float* __restrict__ iw,                  // [4] signed weights
    const float* __restrict__ packed_keys,         // [n_keys, 128]
    const int32_t* __restrict__ packed_positions,  // [n_keys]
    const EpochBucketMeta* __restrict__ meta,      // [n_blocks]
    const uint32_t* __restrict__ key_offsets,      // [n_blocks]
    const uint32_t* __restrict__ key_counts,       // [n_blocks]
    const uint32_t* __restrict__ block_epochs,     // [n_blocks]
    const uint32_t* __restrict__ selected_blocks,  // full + boundary
    int n_selected,
    uint32_t q_pos,
    float tau,
    float fp_eps_guard,
    int32_t* __restrict__ out_keys,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_count,
    uint32_t out_cap)
{
    const int bslot = static_cast<int>(blockIdx.x);
    if (bslot >= n_selected) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_qp[kDim];
    __shared__ float s_qa[kDim];
    __shared__ float s_qn[kDim];

    if (tid < kDim) {
        float qp = 0.0f, qa = 0.0f, qn = 0.0f;
        for (int h = 0; h < kHeads; ++h) {
            const float qd = iq[static_cast<std::size_t>(h) * kDim + tid];
            const float wh = iw[h];
            if (wh >= 0.0f) {
                qp += wh * qd;
                qa += wh * fabsf(qd);
            } else {
                qn += (-wh) * qd;
            }
        }
        s_qp[tid] = qp;
        s_qa[tid] = qa;
        s_qn[tid] = qn;
    }
    __syncthreads();

    const uint32_t bi = selected_blocks[bslot];
    const EpochBucketMeta& bm = meta[bi];
    const uint32_t q_epoch = q_pos / kEpochTokens;
    bool full_block = false;
    if (block_epochs[bi] < q_epoch) {
        full_block = true; // completed epoch: zero per-key causal branches
    } else {
        if (q_pos < static_cast<uint32_t>(bm.min_pos)) return;
        full_block = (static_cast<uint32_t>(bm.max_pos) <= q_pos);
    }

    const int slot = tid >> 2;
    const int sub = tid & 3;
    const bool slot_ok = static_cast<uint32_t>(slot) < key_counts[bi];
    uint32_t off = 0u;
    if (slot_ok) off = key_offsets[bi] + static_cast<uint32_t>(slot);
    bool key_live = slot_ok;
    if (key_live && !full_block) {
        key_live = (static_cast<uint32_t>(packed_positions[off]) <= q_pos);
    }

    float dp = 0.0f, da = 0.0f, dn = 0.0f;
    float adp = 0.0f, ada = 0.0f, adn = 0.0f;
    if (key_live) {
        const float* kp = packed_keys + static_cast<std::size_t>(off) * kDim;
        const int d0 = sub * 32;
        for (int d = d0; d < d0 + 32; ++d) {
            const float kd = kp[d];
            const float vp = s_qp[d] * kd;
            const float va = s_qa[d] * fabsf(kd);
            const float vn = s_qn[d] * kd;
            dp += vp; da += va; dn += vn;
            adp += fabsf(vp); ada += fabsf(va); adn += fabsf(vn);
        }
    }
    for (int m = 1; m < 4; m <<= 1) {
        dp += CB_SHFL_XOR(dp, m);
        da += CB_SHFL_XOR(da, m);
        dn += CB_SHFL_XOR(dn, m);
        adp += CB_SHFL_XOR(adp, m);
        ada += CB_SHFL_XOR(ada, m);
        adn += CB_SHFL_XOR(adn, m);
    }

    if (key_live && sub == 0) {
        const float ep = fp_eps_guard * (adp + 1.0f);
        const float ea = fp_eps_guard * (ada + 1.0f);
        const float en = fp_eps_guard * (adn + 1.0f);
        const float ub = 0.5f * ((dp + ep) + (da + ea)) - fmaxf(0.0f, dn - en);
        if (ub >= tau) {
            const float* kp = packed_keys + static_cast<std::size_t>(off) * kDim;
            float exact = 0.0f;
            for (int h = 0; h < kHeads; ++h) {
                const float* qh = iq + static_cast<std::size_t>(h) * kDim;
                float dot = 0.0f;
                for (int d = 0; d < kDim; ++d) dot = fmaf(qh[d], kp[d], dot);
                if (dot > 0.0f) exact += iw[h] * dot;
            }
            if (exact >= tau) {
                const uint32_t pos = atomicAdd(out_count, 1u);
                if (pos < out_cap) {
                    out_keys[pos] = packed_positions[off];
                    out_scores[pos] = exact;
                }
            }
        }
    }
}

#undef CB_SHFL_XOR

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
inline int launch_causal_bucket_ball_screen(
    const float* iq, const float* iw,
    const EpochBucketMeta* meta, const uint32_t* block_epochs,
    int n_blocks, uint32_t q_pos, float tau,
    uint32_t* out_full_blocks, uint32_t* out_boundary_blocks,
    uint32_t* counts2, hipStream_t stream, float fp_eps_guard = 1e-4f)
{
    if (n_blocks <= 0) return 0;
    const unsigned int grid = static_cast<unsigned int>((n_blocks + 7) / 8);
    hipLaunchKernelGGL(
        causal_bucket_ball_screen_kernel, dim3(grid), dim3(256u), 0, stream,
        iq, iw, meta, block_epochs, n_blocks, q_pos, tau, fp_eps_guard,
        out_full_blocks, out_boundary_blocks, counts2);
    return static_cast<int>(hipGetLastError());
}

inline int launch_causal_bucket_usplit_rescore(
    const float* iq, const float* iw,
    const float* packed_keys, const int32_t* packed_positions,
    const EpochBucketMeta* meta, const uint32_t* key_offsets,
    const uint32_t* key_counts, const uint32_t* block_epochs,
    const uint32_t* selected_blocks, int n_selected,
    uint32_t q_pos, float tau,
    int32_t* out_keys, float* out_scores, uint32_t* out_count, uint32_t out_cap,
    hipStream_t stream, float fp_eps_guard = 1e-4f)
{
    if (n_selected <= 0) return 0;
    hipLaunchKernelGGL(
        causal_bucket_usplit_rescore_kernel,
        dim3(static_cast<unsigned int>(n_selected)), dim3(256u), 0, stream,
        iq, iw, packed_keys, packed_positions, meta, key_offsets, key_counts,
        block_epochs, selected_blocks, n_selected, q_pos, tau, fp_eps_guard,
        out_keys, out_scores, out_count, out_cap);
    return static_cast<int>(hipGetLastError());
}
#elif defined(__CUDACC__)
inline int launch_causal_bucket_ball_screen(
    const float* iq, const float* iw,
    const EpochBucketMeta* meta, const uint32_t* block_epochs,
    int n_blocks, uint32_t q_pos, float tau,
    uint32_t* out_full_blocks, uint32_t* out_boundary_blocks,
    uint32_t* counts2, cudaStream_t stream, float fp_eps_guard = 1e-4f)
{
    if (n_blocks <= 0) return 0;
    const unsigned int grid = static_cast<unsigned int>((n_blocks + 7) / 8);
    causal_bucket_ball_screen_kernel<<<grid, 256, 0, stream>>>(
        iq, iw, meta, block_epochs, n_blocks, q_pos, tau, fp_eps_guard,
        out_full_blocks, out_boundary_blocks, counts2);
    return static_cast<int>(cudaGetLastError());
}

inline int launch_causal_bucket_usplit_rescore(
    const float* iq, const float* iw,
    const float* packed_keys, const int32_t* packed_positions,
    const EpochBucketMeta* meta, const uint32_t* key_offsets,
    const uint32_t* key_counts, const uint32_t* block_epochs,
    const uint32_t* selected_blocks, int n_selected,
    uint32_t q_pos, float tau,
    int32_t* out_keys, float* out_scores, uint32_t* out_count, uint32_t out_cap,
    cudaStream_t stream, float fp_eps_guard = 1e-4f)
{
    if (n_selected <= 0) return 0;
    causal_bucket_usplit_rescore_kernel<<<n_selected, 256, 0, stream>>>(
        iq, iw, packed_keys, packed_positions, meta, key_offsets, key_counts,
        block_epochs, selected_blocks, n_selected, q_pos, tau, fp_eps_guard,
        out_keys, out_scores, out_count, out_cap);
    return static_cast<int>(cudaGetLastError());
}
#endif

#endif // CAUSAL_BUCKET_DEVICE

} // namespace hf::nemochonk::causal_bucket


