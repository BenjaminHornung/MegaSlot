// nemochonk_mqa_hot_cold.cuh — Wave-56B P4: exact key-centric hot/cold split for DSA sparse MQA.
//
// Standalone header. Nothing in the engine includes it yet; Phase-B wires it in behind
// NEFON_DSA_MQA_HOT_COLD (default 0) with ~20 lines at the final !mqa_dispatched gate.
//
// WHY THIS EXISTS
//   dsa_sparse_mqa_k4v2_eden_d256_wmma_fa2_fast_k4_kernel is query-centric: every query tile
//   re-fetches each of its top-2048 K4V2 rows. With a Zipf-shaped selection distribution the
//   same physical key is fetched by hundreds of queries. This header builds, in one pass, an
//   inverted CSR over the selection and lets a key's row be unpacked once.
//
// TWO MODES, AND WHY BOTH ARE HERE
//   NC_MQA_HC_MODE_ROWCACHE (1, DEFAULT) — "strict". Uses the histogram + hot list ONLY to cache
//       hot rows contiguously; the consumer keeps its original 128-key tiling, score order,
//       per-tile maxima, half rounding, PV order and final inverse, and merely redirects its row
//       base pointer. Output is BIT-IDENTICAL to the baseline. Safe to ship once measured.
//   NC_MQA_HC_MODE_SPLIT (2) — "fast". Hot keys are scored once per panel into per-(query,head)
//       online-LSE partials; the cold remainder runs the original kernel; the two are combined by
//       the order-preserving epilogue below. Exact in REAL arithmetic (see the proof in
//       nc_mqa_hc_merge2), and CPU-verified to <= 1e-6 against an FP32 single-pass reference --
//       but NOT bit-identical to the baseline, because the baseline rounds P to half per 128-key
//       tile and any re-partition changes that rounding. See the counterexample in
//       C:/AI/scratch/w54_hot_cold_flash_sparse_mqa_blueprint.md section 5 (6.73e-4 DC error after
//       WHT). Do not claim baseline parity for this mode.
//
// PERFORMANCE IS NOT YET PROVEN. The source blueprint measured that SPLIT mode introduces
// 39.62 GiB/chunk of repeated Q and O traffic (865,481 panel/query visits at Zipf 1.1, 19.95%
// 16-key panel utilization) which can exceed the KV re-read it removes. Measure the section-5
// stop conditions -- union density, repeated Q traffic, lock contention, completion rate -- on
// real traces BEFORE crediting any ms. The launcher defaults to ROWCACHE for that reason.
//
// K4V2 Eden D=256 row layout (mirrors nemochonk_kernels.cu:11203-11219 exactly, 256 B/row):
//   [  0..127] K: 4-bit, k_raw = u32 at (lane<<2); k[i*32+lane] = ((k_raw >> (i*4)) & 0xF) - 8) * ks
//   [128..191] V: 2-bit, v_raw = u16 at 128 + (lane<<1); v[i*32+lane] = fma((v_raw>>(i*2)) & 3, vs, vz)
//   [192..207] ks[8] fp16, [208..223] vs[8] fp16, [224..239] vz[8] fp16, grp = lane >> 2
//   [240..255] reserved
#ifndef NEFON_NEMOCHONK_MQA_HOT_COLD_CUH
#define NEFON_NEMOCHONK_MQA_HOT_COLD_CUH

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NC_MQA_HC_HD   __host__ __device__ inline
#define NC_MQA_HC_DEV  __device__ __forceinline__
#define NC_MQA_HC_HAS_DEVICE 1
#else
#define NC_MQA_HC_HD   inline
#define NC_MQA_HC_DEV  inline
#define NC_MQA_HC_HAS_DEVICE 0
#endif

namespace hf {
namespace mqa_hc {

// ---------------------------------------------------------------------------------------------
// Fixed shape contract. v1 handles exactly the Core v7++ prefill shape; everything else must fall
// back to the original dispatch. These are compile-time so the scratch ABI below is a constant.
// ---------------------------------------------------------------------------------------------
static constexpr int      kRowBytes   = 256;      // K4V2 Eden D=256
static constexpr int      kDim        = 256;
static constexpr int      kHeads      = 16;
static constexpr int      kQueries    = 2048;     // M per chunk
static constexpr int      kTopK       = 2048;
static constexpr int      kMaxPos     = 138240;   // 135 * 1024
static constexpr uint32_t kHotMinFreq = 64u;      // "hot" threshold
// A key needs >= kHotMinFreq occurrences, and there are kQueries*kTopK occurrences in total.
static constexpr int      kMaxHot     = (kQueries * kTopK) / (int)kHotMinFreq;  // 65536
static constexpr int      kCtlWords   = 64;

static constexpr int kCtlHotCount = 0;  // ctl[0] = number of hot keys
static constexpr int kCtlFallback = 1;  // ctl[1] = 1 -> partition invalid, caller must not split
static constexpr int kCtlLockFail = 2;  // ctl[2] = 1 -> a lock acquisition exceeded its bound

enum : int {
    NC_MQA_HC_MODE_OFF      = 0,
    NC_MQA_HC_MODE_ROWCACHE = 1,  // strict, bit-identical
    NC_MQA_HC_MODE_SPLIT    = 2   // exact in reals, not bit-identical
};

// ---------------------------------------------------------------------------------------------
// Scratch ABI. Byte offsets from a 256 B-aligned base. No allocation: the caller passes the free
// tail of d_scratch_bf16_ (26.10 MiB), which is dead between index scoring and MQA.
// ---------------------------------------------------------------------------------------------
struct Offsets {
    static constexpr size_t freq   = 0;
    static constexpr size_t off    = freq   + (size_t)kMaxPos * sizeof(uint32_t);          //    552,960
    static constexpr size_t cursor = off    + (size_t)(kMaxPos + 1) * sizeof(uint32_t);    //  1,106,180 -> pad
    static constexpr size_t cursorA = (cursor + 255u) & ~(size_t)255u;
    static constexpr size_t keys   = cursorA + (size_t)kMaxPos * sizeof(uint32_t);
    static constexpr size_t refs   = keys   + (size_t)kMaxHot * sizeof(int32_t);
    static constexpr size_t cold   = refs   + (size_t)kQueries * kTopK * sizeof(uint16_t);
    static constexpr size_t nc     = cold   + (size_t)kQueries * kTopK * sizeof(int32_t);
    static constexpr size_t lock   = nc     + (size_t)kQueries * sizeof(int32_t);
    static constexpr size_t ctl    = lock   + (size_t)kQueries * sizeof(uint32_t);
    static constexpr size_t mh     = ctl    + (size_t)kCtlWords * sizeof(uint32_t);
    static constexpr size_t lh     = mh     + (size_t)kQueries * kHeads * sizeof(float);
    static constexpr size_t total  = lh     + (size_t)kQueries * kHeads * sizeof(float);
};

// 26.10 MiB. The hot numerator O does NOT live here: it reuses the caller's dead attention-output
// buffer (kQueries * kHeads * kDim * 4 = 33,554,432 B), per the blueprint's section 1.
static constexpr size_t kScratchBytes = (Offsets::total + 255u) & ~(size_t)255u;
static_assert(kScratchBytes <= (27ull << 20) + (1ull << 20), "hot/cold scratch grew past 28 MiB");
static_assert(kMaxHot == 65536, "kMaxHot must stay 65536 so keys[] fits 256 KiB");

NC_MQA_HC_HD size_t required_scratch_bytes() noexcept { return kScratchBytes; }
// ROWCACHE additionally packs up to kMaxHot cached rows into the cold[] region (16 MiB), which is
// unused in that mode. 65536 * 256 B = 16,777,216 B -- exactly its size, so no extra bytes.
static_assert((size_t)kQueries * kTopK * sizeof(int32_t) >= (size_t)kMaxHot * kRowBytes,
              "cold[] region cannot host the ROWCACHE row cache");

struct View {
    uint32_t* freq;    // [kMaxPos]      occurrence count per physical key
    uint32_t* off;     // [kMaxPos + 1]  exclusive CSR offsets over HOT keys only
    uint32_t* cursor;  // [kMaxPos]      ROWCACHE: hot rank; SPLIT: running append cursor
    int32_t*  keys;    // [kMaxHot]      ascending hot key ids
    uint16_t* refs;    // [kQueries * kTopK]  inverted CSR payload: query id per hot occurrence
    uint8_t*  cold;    // [kQueries * kTopK * 4] cold ids, or the ROWCACHE packed rows
    int32_t*  nc;      // [kQueries]     cold count per query
    uint32_t* lock;    // [kQueries]     SPLIT: per-query accumulate lock
    uint32_t* ctl;     // [kCtlWords]
    float*    mh;      // [kQueries * kHeads]  hot running max, base-2
    float*    lh;      // [kQueries * kHeads]  hot running denominator, base-2
};

NC_MQA_HC_HD View view(void* base) noexcept {
    uint8_t* s = static_cast<uint8_t*>(base);
    View v;
    v.freq   = reinterpret_cast<uint32_t*>(s + Offsets::freq);
    v.off    = reinterpret_cast<uint32_t*>(s + Offsets::off);
    v.cursor = reinterpret_cast<uint32_t*>(s + Offsets::cursorA);
    v.keys   = reinterpret_cast<int32_t*>(s + Offsets::keys);
    v.refs   = reinterpret_cast<uint16_t*>(s + Offsets::refs);
    v.cold   = s + Offsets::cold;
    v.nc     = reinterpret_cast<int32_t*>(s + Offsets::nc);
    v.lock   = reinterpret_cast<uint32_t*>(s + Offsets::lock);
    v.ctl    = reinterpret_cast<uint32_t*>(s + Offsets::ctl);
    v.mh     = reinterpret_cast<float*>(s + Offsets::mh);
    v.lh     = reinterpret_cast<float*>(s + Offsets::lh);
    return v;
}

NC_MQA_HC_HD int32_t* cold_ids(const View& v) noexcept {
    return reinterpret_cast<int32_t*>(v.cold);
}
NC_MQA_HC_HD uint8_t* cached_row(const View& v, uint32_t hot_rank) noexcept {
    return v.cold + (size_t)hot_rank * (size_t)kRowBytes;
}

// ---------------------------------------------------------------------------------------------
// Shared math. Host and device call the SAME functions, so test_mqa_hot_cold_cpu.cpp verifies the
// code the GPU runs rather than a re-implementation of it.
// ---------------------------------------------------------------------------------------------

NC_MQA_HC_HD bool is_hot(uint32_t freq) noexcept { return freq >= kHotMinFreq; }

// exp2 for host builds (the CPU test). Device builds use __builtin_amdgcn_exp2f, which is the
// same instruction the consumer's dsa_mqa_exp2f emits, so the two agree bit-for-bit on GPU.
NC_MQA_HC_HD float exp2_host(float x) noexcept { return __builtin_exp2f(x); }

// Serial exclusive scan over hot keys. Returns the hot count h, writes off[0..end] and the
// ascending hot-key list. cursor[] is seeded per mode:
//   SPLIT:    cursor[k] = off[k]  (append position for the inverted CSR)
//   ROWCACHE: cursor[k] = hot rank (row-cache slot)
// Deliberately serial: a device-side hierarchical scan would need a library scratch allocation,
// and this runs once per layer per chunk over <= 138,241 entries.
NC_MQA_HC_HD uint32_t scan_serial(const uint32_t* freq, uint32_t* off, uint32_t* cursor,
                                  int32_t* keys, int end, bool rowcache_cursor) noexcept {
    uint32_t n = 0u;   // running hot-edge total
    uint32_t h = 0u;   // running hot-key count
    for (int k = 0; k < end; ++k) {
        off[k] = n;
        if (is_hot(freq[k])) {
            if (h < (uint32_t)kMaxHot) keys[h] = k;
            cursor[k] = rowcache_cursor ? h : n;
            ++h;
            n += freq[k];
        } else {
            cursor[k] = rowcache_cursor ? 0xFFFFFFFFu : n;
        }
    }
    off[end] = n;
    return h;
}

// Order-preserving combination of two online-LSE states over a DISJOINT, EXHAUSTIVE partition of
// one (query, head)'s selected keys. All states are base-2 (exp2/log2), matching the consumer's
// dsa_mqa_exp2f convention, and both numerators are UNNORMALIZED.
//
// Proof. For a subset S let m_S = max_{k in S} x_k, l_S = sum_{k in S} 2^(x_k - m_S) and
// O_S = sum_{k in S} 2^(x_k - m_S) V_k. For m = max(m_A, m_B), scaling state S by 2^(m_S - m)
// re-expresses every summand relative to m. Because A and B partition the key set exactly once
// (see scan_serial + scatter: each occurrence satisfies exactly one of freq>=64 / freq<64, the
// exclusive offsets give disjoint [off[k], off[k+1]) ranges, and atomicAdd hands out a distinct
// slot per hot occurrence), the scaled sums equal the full numerator and denominator. An empty
// set contributes zero mass and is skipped. A single final linear inverse and sign mask therefore
// preserves equality -- in REAL arithmetic. It does not make the result bit-identical to a
// consumer that rounds intermediate probabilities to half per 128-key tile.
NC_MQA_HC_HD void merge2(float m_a, float l_a, const float* o_a,
                         float m_b, float l_b, const float* o_b,
                         float* m_out, float* l_out, float* o_out, int dim) noexcept {
    const bool ha = (l_a > 0.0f);
    const bool hb = (l_b > 0.0f);
    if (!ha && !hb) {
        *m_out = 0.0f;
        *l_out = 0.0f;
        for (int j = 0; j < dim; ++j) o_out[j] = 0.0f;
        return;
    }
    if (!hb) {
        *m_out = m_a; *l_out = l_a;
        if (o_out != o_a) { for (int j = 0; j < dim; ++j) o_out[j] = o_a[j]; }
        return;
    }
    if (!ha) {
        *m_out = m_b; *l_out = l_b;
        if (o_out != o_b) { for (int j = 0; j < dim; ++j) o_out[j] = o_b[j]; }
        return;
    }
    const float m = (m_a > m_b) ? m_a : m_b;
#if NC_MQA_HC_HAS_DEVICE && defined(__HIP_DEVICE_COMPILE__)
    const float wa = __builtin_amdgcn_exp2f(m_a - m);
    const float wb = __builtin_amdgcn_exp2f(m_b - m);
#else
    const float wa = exp2_host(m_a - m);
    const float wb = exp2_host(m_b - m);
#endif
    for (int j = 0; j < dim; ++j) o_out[j] = wa * o_a[j] + wb * o_b[j];
    *m_out = m;
    *l_out = wa * l_a + wb * l_b;
}

// Single-key online update, base-2, unnormalized numerator (the device inner loop's step).
NC_MQA_HC_HD void absorb(float x, const float* v, float* m, float* l, float* o, int dim) noexcept {
    const float mn = (*l > 0.0f) ? ((x > *m) ? x : *m) : x;
#if NC_MQA_HC_HAS_DEVICE && defined(__HIP_DEVICE_COMPILE__)
    const float al = (*l > 0.0f) ? __builtin_amdgcn_exp2f(*m - mn) : 0.0f;
    const float pw = __builtin_amdgcn_exp2f(x - mn);
#else
    const float al = (*l > 0.0f) ? exp2_host(*m - mn) : 0.0f;
    const float pw = exp2_host(x - mn);
#endif
    for (int j = 0; j < dim; ++j) o[j] = pw * v[j] + o[j] * al;
    *l = *l * al + pw;
    *m = mn;
}

// ---------------------------------------------------------------------------------------------
// K4V2 Eden row decode -- byte-for-byte the formula at nemochonk_kernels.cu:11203-11219.
// ---------------------------------------------------------------------------------------------
NC_MQA_HC_HD float fp16_bits_to_f32_ref(uint16_t h) noexcept {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) { bits = s; }
        else {
            uint32_t ee = 127u - 15u + 1u;
            uint32_t mm = m;
            while ((mm & 0x400u) == 0u) { mm <<= 1; --ee; }
            mm &= 0x3FFu;
            bits = s | (ee << 23) | (mm << 13);
        }
    } else if (e == 0x1Fu) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 127u - 15u) << 23) | (m << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

// Decodes the 8 K and 8 V components owned by `lane` (dims i*32 + lane, i in [0,8)).
NC_MQA_HC_HD void decode_row_lane(const uint8_t* row, int lane, float (&k)[8], float (&v)[8]) noexcept {
    const int grp = lane >> 2;
    uint32_t k_raw;
    uint16_t v_raw, ks_b, vs_b, vz_b;
    __builtin_memcpy(&k_raw, row + (lane << 2), sizeof(k_raw));
    __builtin_memcpy(&v_raw, row + 128 + (lane << 1), sizeof(v_raw));
    __builtin_memcpy(&ks_b,  row + 192 + grp * 2, sizeof(ks_b));
    __builtin_memcpy(&vs_b,  row + 208 + grp * 2, sizeof(vs_b));
    __builtin_memcpy(&vz_b,  row + 224 + grp * 2, sizeof(vz_b));
    const float ks = fp16_bits_to_f32_ref(ks_b);
    const float vs = fp16_bits_to_f32_ref(vs_b);
    const float vz = fp16_bits_to_f32_ref(vz_b);
    for (int i = 0; i < 8; ++i) {
        k[i] = ((float)((k_raw >> (i * 4)) & 0xFu) - 8.0f) * ks;
        v[i] = (float)((v_raw >> (i * 2)) & 3u) * vs + vz;
    }
}

}  // namespace mqa_hc
}  // namespace hf

// =============================================================================================
// Device side
// =============================================================================================
#if NC_MQA_HC_HAS_DEVICE

namespace hf {
namespace mqa_hc {

// ---- Phase 1: occurrence histogram ----------------------------------------------------------
// One thread per (query, slot). Any illegal count or out-of-causal-range id raises the fallback
// flag; the caller must then run the original dispatch for ALL queries.
__global__ __launch_bounds__(256)
void hc_hist_kernel(View a, const int32_t* __restrict__ ids, const int32_t* __restrict__ cnt,
                    int past_len) {
    const int i = (int)(blockIdx.x * 256u + threadIdx.x);
    if (i >= kQueries * kTopK) return;
    const int q = i >> 11;                       // kTopK == 2048
    if (cnt[q] != kTopK) { atomicExch(a.ctl + kCtlFallback, 1u); return; }
    const int k = ids[i];
    // Causal bound: query q may only see keys [0, past_len + q].
    if ((unsigned)k >= (unsigned)(past_len + q + 1) || (unsigned)k >= (unsigned)kMaxPos) {
        atomicExch(a.ctl + kCtlFallback, 1u);
        return;
    }
    atomicAdd(a.freq + k, 1u);
}

// ---- Phase 2: serial exclusive scan over hot keys --------------------------------------------
__global__ __launch_bounds__(64)
void hc_scan_kernel(View a, int end, int rowcache) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (a.ctl[kCtlFallback]) return;
    const uint32_t h = scan_serial(a.freq, a.off, a.cursor, a.keys, end, rowcache != 0);
    a.ctl[kCtlHotCount] = h;
    // No hot key, or more hot keys than keys[] can hold -> nothing to gain, take the original path.
    if (h == 0u || h > (uint32_t)kMaxHot) a.ctl[kCtlFallback] = 1u;
}

// ---- Phase 3: scatter into cold list + inverted CSR ------------------------------------------
// One wave32 per query. The ballot gives a stable cold rank, so the cold list preserves the
// original selection order exactly -- required for the strict consumer.
__global__ __launch_bounds__(32)
void hc_scatter_kernel(View a, const int32_t* __restrict__ ids, int split) {
    if (a.ctl[kCtlFallback]) return;
    const int q = (int)blockIdx.x;
    const int l = (int)threadIdx.x;
    int32_t* cold = cold_ids(a);
    int n = 0;
    for (int j = 0; j < kTopK; j += 32) {
        const int k = ids[(size_t)q * kTopK + j + l];
        const bool cold_edge = !is_hot(a.freq[k]);
        const uint64_t bits = __ballot(cold_edge);
        const int rank = __popcll(bits & ((1ull << l) - 1ull));
        if (cold_edge) {
            cold[(size_t)q * kTopK + n + rank] = k;
        } else if (split) {
            a.refs[atomicAdd(a.cursor + k, 1u)] = (uint16_t)q;
        }
        n += __popcll(bits);
    }
    if (l == 0) a.nc[q] = n;
}

// ---- Phase 4a (ROWCACHE, strict): pack hot rows contiguously ---------------------------------
// One wave32 per hot key copies the 256 B row as 16 uint4 words. The consumer then redirects its
// row base through row_ptr() and is otherwise untouched -> bit-identical output.
__global__ __launch_bounds__(64)
void hc_rowcache_kernel(View a, const uint8_t* __restrict__ kv_cache_bytes) {
    if (a.ctl[kCtlFallback]) return;
    const uint32_t h = a.ctl[kCtlHotCount];
    const int idx = (int)(blockIdx.x * 2u + (threadIdx.x >> 5));
    if ((uint32_t)idx >= h) return;
    const int lane = (int)(threadIdx.x & 31u);
    if (lane >= 16) return;
    const int k = a.keys[idx];
    const uint4* src = reinterpret_cast<const uint4*>(kv_cache_bytes + (size_t)k * kRowBytes);
    uint4* dst = reinterpret_cast<uint4*>(cached_row(a, a.cursor[k]));
    dst[lane] = src[lane];
}

// Row base redirect for the strict consumer. Replaces EVERY row base in the clone -- prefetch,
// ks/vs/vz and both V-lookahead variants. Preserves physical key ids and validity masks.
NC_MQA_HC_DEV const uint8_t* row_ptr(const View& a, const uint8_t* kv_cache_bytes, int p) {
    const int k = (p >= 0) ? p : 0;
    const uint32_t c = a.cursor[k];
    return (c != 0xFFFFFFFFu) ? (const uint8_t*)cached_row(a, c)
                              : (kv_cache_bytes + (size_t)k * kRowBytes);
}

// ---- Phase 4b (SPLIT): hot panel partials ----------------------------------------------------
// One CTA owns kPanel adjacent hot keys and streams the queries that reference them, so each hot
// row is decoded ONCE per panel instead of once per referencing query.
//
// LDS: kPanel * kDim FP32 for K and V = 2 * 16 * 256 * 4 = 32 KiB (+128 B of panel reference
// bounds) = 32,896 B measured -> 3 CTAs/WGP in gfx11 WGP mode (128 KiB/WGP), which the measured
// 54 VGPR does not reduce. FP32 staging rather than half is deliberate: the hot partial must be
// summed in FP32 for the <= 1e-6 merge bound.
//
// Accumulation is per (query, head) and several panels touch the same query, so the online-LSE
// update runs under a per-query spin lock. THIS IS THE DESIGN'S COST CENTRE: at Zipf 1.1 the
// blueprint measured 865,481 panel/query visits per chunk, i.e. ~422 lock acquisitions per query
// each rewriting 16 KiB of O. Measure contention before crediting any speedup.
static constexpr int kPanel = 16;
static constexpr int kLockSpinMax = 1 << 20;

__global__ __launch_bounds__(256, 2)
void hc_hot_panel_kernel(View a,
                         const uint8_t* __restrict__ kv_cache_bytes,
                         const float* __restrict__ q_f32,   // [kQueries, kHeads, kDim]
                         float* __restrict__ o_hot,         // [kQueries, kHeads, kDim] unnormalized
                         float scale, float head_alpha) {
    if (a.ctl[kCtlFallback]) return;
    const uint32_t h_total = a.ctl[kCtlHotCount];
    const int k_lo = (int)blockIdx.x * kPanel;
    if ((uint32_t)k_lo >= h_total) return;
    const int k_hi = ((uint32_t)(k_lo + kPanel) <= h_total) ? (k_lo + kPanel) : (int)h_total;
    const int n_key = k_hi - k_lo;

    __shared__ float s_k[kPanel][kDim];
    __shared__ float s_v[kPanel][kDim];
    __shared__ uint32_t s_ref_lo[kPanel];
    __shared__ uint32_t s_ref_hi[kPanel];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Decode the panel's rows once. One wave per key for the first 8, then a second round.
    for (int kk = warp; kk < n_key; kk += 8) {
        const int key = a.keys[k_lo + kk];
        float kv[8], vv[8];
        decode_row_lane(kv_cache_bytes + (size_t)key * kRowBytes, lane, kv, vv);
        for (int i = 0; i < 8; ++i) {
            s_k[kk][i * 32 + lane] = kv[i];
            s_v[kk][i * 32 + lane] = vv[i];
        }
        if (lane == 0) {
            s_ref_lo[kk] = a.off[key];
            s_ref_hi[kk] = a.off[key] + a.freq[key];
        }
    }
    __syncthreads();

    // Stream references. Each wave takes one (key, reference) pair at a time; the 32 lanes of the
    // wave cooperate on the 256-dim dot product and on the 256-dim numerator update.
    for (int kk = 0; kk < n_key; ++kk) {
        const uint32_t lo = s_ref_lo[kk];
        const uint32_t hi = s_ref_hi[kk];
        for (uint32_t r = lo + (uint32_t)warp; r < hi; r += 8u) {
            const int q = (int)a.refs[r];
            if ((unsigned)q >= (unsigned)kQueries) continue;
            for (int qh = 0; qh < kHeads; ++qh) {
                const size_t slot = (size_t)q * kHeads + (size_t)qh;
                const float* qp = q_f32 + slot * kDim;
                // 256-dim dot product across the wave: 8 strided elements per lane.
                float acc = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    acc = __builtin_fmaf(qp[d], s_k[kk][d], acc);
                }
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
                // Base-2 logit, matching the consumer's dsa_mqa_exp2f convention.
                const float x = acc * scale * head_alpha * 1.4426950408889634f;
                // Serialise the per-(query, head) online update.
                int abort_i = 0;
                int got_lock_i = 0;
                if (lane == 0) {
                    int spin = 0;
                    while (atomicCAS(a.lock + q, 0u, 1u) != 0u) {
                        if (++spin > kLockSpinMax) { atomicExch(a.ctl + kCtlLockFail, 1u); break; }
                    }
                    got_lock_i = (spin <= kLockSpinMax) ? 1 : 0;
                }
                // Wave32 runs in lockstep, so every lane is past the acquire here; the fence
                // orders the mh/lh/o_hot loads below against lane 0's successful CAS.
                __threadfence();
                if (lane == 0) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
                    const uint32_t lf = __scoped_atomic_load_n(a.ctl + kCtlLockFail, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
                    const uint32_t lf = atomicAdd(a.ctl + kCtlLockFail, 0u);
#endif
                    abort_i = (lf != 0u || got_lock_i == 0) ? 1 : 0;
                }
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
                abort_i = __shfl(abort_i, 0, 32);
#else
                abort_i = __shfl_sync(0xFFFFFFFFu, abort_i, 0);
#endif
                if (abort_i != 0) {
                    // Only the wave that actually acquired a.lock[q] may release it.
                    if (lane == 0 && got_lock_i != 0) atomicExch(a.lock + q, 0u);
                    return;
                }
                float* op = o_hot + slot * kDim;
                const float m_old = a.mh[slot];
                const float l_old = a.lh[slot];
                const float mn = (l_old > 0.0f) ? ((x > m_old) ? x : m_old) : x;
                const float al = (l_old > 0.0f) ? __builtin_amdgcn_exp2f(m_old - mn) : 0.0f;
                const float pw = __builtin_amdgcn_exp2f(x - mn);
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    op[d] = __builtin_fmaf(pw, s_v[kk][d], op[d] * al);
                }
                if (lane == 0) {
                    a.mh[slot] = mn;
                    a.lh[slot] = l_old * al + pw;
                    __threadfence();
                    atomicExch(a.lock + q, 0u);
                }
            }
        }
    }
}

// ---- Consumer epilogue (SPLIT) ---------------------------------------------------------------
// Drop-in for the tail of the cold kernel, replacing the stretch from wht256_warp_inplace(ov,lane)
// through the two stores. `ov` carries the UNNORMALIZED cold numerator and `den` the cold
// denominator; both must still be pre-WHT and pre-sign. Combine first, THEN rotate and sign once
// -- never merge two separately rotated outputs.
NC_MQA_HC_DEV void merge_epilogue(const View& a, bool split, int slot,
                                  const float* __restrict__ o_hot,
                                  float (&ov)[8], float& den, float cold_m, int d0) {
    if (!split) return;
    const float lh = a.lh[slot];
    if (!(lh > 0.0f)) return;
    const float hm = a.mh[slot];
    const float m  = (den > 0.0f) ? ((hm > cold_m) ? hm : cold_m) : hm;
    const float wh = __builtin_amdgcn_exp2f(hm - m);
    const float wc = (den > 0.0f) ? __builtin_amdgcn_exp2f(cold_m - m) : 0.0f;
    const float* hp = o_hot + (size_t)slot * kDim + d0;
    for (int j = 0; j < 8; ++j) ov[j] = wh * hp[j] + wc * ov[j];
    den = wh * lh + wc * den;
}

NC_MQA_HC_DEV bool split_active(const View& a) { return a.ctl[kCtlFallback] == 0u; }

}  // namespace mqa_hc
}  // namespace hf
#endif  // NC_MQA_HC_HAS_DEVICE

// =============================================================================================
// Host launcher -- Phase-B wires this in with ~20 lines at the final !mqa_dispatched gate.
// =============================================================================================
#if NC_MQA_HC_HAS_DEVICE
namespace hf {
namespace mqa_hc {

// Enqueues the whole sequence on `stream` and returns true only if every launch was queued.
// Makes no allocation, copies no counters to the host and never synchronises. On `false` the
// caller must fall through to the original dispatch; nothing outside [scratch, scratch+bytes)
// and o_hot has been written in that case.
//
//   mode       NC_MQA_HC_MODE_ROWCACHE (bit-identical) or NC_MQA_HC_MODE_SPLIT (exact in reals)
//   o_hot      dead attention-output buffer, kQueries*kHeads*kDim floats; SPLIT only
//   After the call the consumer reads split_active(view(scratch)) on device to decide, per launch,
//   whether to use the cold list or the original ids.
inline bool launch_dsa_mqa_hot_cold_prefill(
    const float*   q_f32,
    const uint8_t* kv_cache_bytes,
    const int32_t* topk_ids,
    const int32_t* topk_counts,
    float*         o_hot,
    int            past_len,
    int            total_pos,
    float          scale,
    float          head_alpha,
    void*          scratch,
    size_t         scratch_bytes,
    int            mode,
    cudaStream_t    stream) noexcept
{
    if (mode != NC_MQA_HC_MODE_ROWCACHE && mode != NC_MQA_HC_MODE_SPLIT) return false;
    if (!q_f32 || !kv_cache_bytes || !topk_ids || !topk_counts || !scratch) return false;
    if (mode == NC_MQA_HC_MODE_SPLIT && !o_hot) return false;
    if (scratch_bytes < kScratchBytes) return false;
    if ((reinterpret_cast<uintptr_t>(scratch) & 255u) != 0u) return false;
    if (past_len < 0 || total_pos <= 0 || total_pos > kMaxPos) return false;
    if (past_len + kQueries > total_pos) return false;

    const View a = view(scratch);
    const bool split = (mode == NC_MQA_HC_MODE_SPLIT);

    // Zero only what the phases read before writing. freq/cursor/lock/ctl always; mh/lh/o_hot for
    // SPLIT (a zero denominator is the "empty" marker, so zeroing mh is enough).
    if (cudaMemsetAsync(a.freq, 0, (size_t)total_pos * sizeof(uint32_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(a.cursor, 0, (size_t)total_pos * sizeof(uint32_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(a.lock, 0, (size_t)kQueries * sizeof(uint32_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(a.ctl, 0, (size_t)kCtlWords * sizeof(uint32_t), stream) != cudaSuccess) return false;
    if (split) {
        if (cudaMemsetAsync(a.mh, 0, (size_t)kQueries * kHeads * sizeof(float), stream) != cudaSuccess) return false;
        if (cudaMemsetAsync(a.lh, 0, (size_t)kQueries * kHeads * sizeof(float), stream) != cudaSuccess) return false;
        if (cudaMemsetAsync(o_hot, 0, (size_t)kQueries * kHeads * kDim * sizeof(float), stream) != cudaSuccess) return false;
    }

    const int hist_blocks = (kQueries * kTopK + 255) / 256;
    hc_hist_kernel<<<(unsigned)hist_blocks, 256, 0, stream>>>(a, topk_ids, topk_counts, past_len);
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    hc_scan_kernel<<<1, 64, 0, stream>>>(a, total_pos, split ? 0 : 1);
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    hc_scatter_kernel<<<(unsigned)kQueries, 32, 0, stream>>>(a, topk_ids, split ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    if (split) {
        const int panels = (kMaxHot + kPanel - 1) / kPanel;   // 4096; CTAs exit uniformly past ctl[0]
        hc_hot_panel_kernel<<<(unsigned)panels, 256, 0, stream>>>(
            a, kv_cache_bytes, q_f32, o_hot, scale, head_alpha);
    } else {
        const int blocks = (kMaxHot + 1) / 2;                 // 2 keys per 64-thread CTA
        hc_rowcache_kernel<<<(unsigned)blocks, 64, 0, stream>>>(a, kv_cache_bytes);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace mqa_hc
}  // namespace hf
#endif  // host launcher

#endif  // NEFON_NEMOCHONK_MQA_HOT_COLD_CUH
