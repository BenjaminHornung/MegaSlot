#pragma once
// Wave-120 Track A: LastKV device plan, fail-closed gate and the exact CPU mirror of the
// gfx1100 projection kernel. Host-only C++20 (no GPU includes) so every decision is unit
// testable on a CPU-only build. The kernel itself lives in
// csrc/nemochonk/nemochonk_lastkv_device.cu (sole __global__ TU, repo invariant).

#include "nemochonk_lastkv_adapter.hpp"
#include "nemochonk_lastkv_lse.cuh"
#include "nemochonk_lastkv_v2_contract.hpp"
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hf::nemochonk::lastkv {

// Fixed Core v8 NoPE-DSA geometry (contract_lastkv_nope_dsa_v1.json geometry.*).
inline constexpr int kHeads = 16;
inline constexpr int kHeadDim = 256;
inline constexpr int kMatrixElems = kHeadDim * kHeadDim;             // 65,536 BF16 = 128 KiB
inline constexpr uint64_t kMatrixPairBytes = 2ull * kMatrixElems * 2; // 256 KiB per consumer

// Decode/verify projection rows the pre-allocated scratch holds (covers NEFON_B4_M16_SPLITK).
inline constexpr int kMaxM = 16;
inline constexpr uint64_t kScratchBytes = uint64_t(kMaxM) * kHeads * kHeadDim * 4; // 256 KiB (f32)

// Fixed XTX hot-tier budget and per-row cost shared with plan() in the adapter header.
inline constexpr uint64_t kHotBudgetBytes = 343932928;
inline constexpr uint64_t kHotRowBytes = kHeadDim + 72;  // 328 B: K4V2 row + INT4 indexer row
inline constexpr uint32_t kLocalWindowRows = 1024 + 2 * 2048;  // sink + trans(c-1) + local(c)

inline constexpr uint64_t kNoOffset = ~0ull;

struct EngineFacts {
    int n_heads = 0;
    int head_dim = 0;
    int num_dsa_layers = 0;
    bool kv_is_k4v2 = false;
};

// ---------------------------------------------------------------------------
// 1. Device matrix buffer: ONE allocation, [consumer q][ m_k^T | m_v ], each 256x256 BF16.
//    Both matrices are stored row-major [k][n] so the kernel sees a single opB=N layout:
//    m_k is transposed on the host at pack time (project_query uses m_k[j*256+i]).
// ---------------------------------------------------------------------------
struct MatrixBuffer {
    Mode mode = Mode::full_8l;
    uint64_t matrix_bytes = 0;                    // <= 1.75 MiB (1,835,008 B for 8to1l)
    std::array<uint64_t, 8> m_k_t_offset{};       // byte offset of m_k^T per qo, kNoOffset for donors
    std::array<uint64_t, 8> m_v_offset{};         // byte offset of m_v per qo, kNoOffset for donors
    std::array<int, 8> donor_of{};                // consumer qo -> donor qo (identity for donors)
};

inline constexpr MatrixBuffer matrix_buffer(Mode mode) {
    MatrixBuffer mb;
    mb.mode = mode;
    uint64_t next = 0;
    for (int q = 0; q < 8; ++q) {
        mb.donor_of[q] = donor(mode, q);
        if (mb.donor_of[q] == q) {
            mb.m_k_t_offset[q] = kNoOffset;
            mb.m_v_offset[q] = kNoOffset;
            continue;
        }
        mb.m_k_t_offset[q] = next;
        mb.m_v_offset[q] = next + kMatrixElems * 2;
        next += kMatrixPairBytes;
    }
    mb.matrix_bytes = next;
    return mb;
}

// Total single outside-arena allocation: matrices + d_lastkv_q_proj_ + d_lastkv_o_proj_.
inline constexpr uint64_t device_buffer_bytes(Mode mode) {
    return matrix_buffer(mode).matrix_bytes + 2 * kScratchBytes;
}

// Pack the host adapter into the device layout. Throws if a consumer layer lacks matrices
// or any BF16 payload is non-finite (defensive; load() already validated the step-0 bits).
inline std::vector<uint16_t> pack_device_matrices(const Adapter& a) {
    const auto mb = matrix_buffer(a.mode);
    std::vector<uint16_t> out(size_t(mb.matrix_bytes) / 2, 0);
    auto finite_bf16 = [](uint16_t b) {
        const uint32_t bits = uint32_t(b) << 16;
        return (bits & 0x7f80'0000u) != 0x7f80'0000u;  // reject inf / nan
    };
    for (int q = 0; q < 8; ++q) {
        if (mb.donor_of[q] == q) continue;
        const auto& layer = a.layers[q];
        if (layer.m_k.size() != kMatrixElems || layer.m_v.size() != kMatrixElems)
            throw std::logic_error("LastKV: consumer layer without matrices");
        uint16_t* mk_t = out.data() + mb.m_k_t_offset[q] / 2;
        uint16_t* mv = out.data() + mb.m_v_offset[q] / 2;
        for (int k = 0; k < kHeadDim; ++k) {
            for (int n = 0; n < kHeadDim; ++n) {
                const uint16_t t = layer.m_k[size_t(n) * kHeadDim + k];  // m_k^T[k][n] = m_k[n][k]
                const uint16_t v = layer.m_v[size_t(k) * kHeadDim + n];
                if (!finite_bf16(t) || !finite_bf16(v))
                    throw std::runtime_error("LastKV: non-finite adapter matrix");
                mk_t[size_t(k) * kHeadDim + n] = t;
                mv[size_t(k) * kHeadDim + n] = v;
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1b. Wave-121 v2 buffer: the v1 matrix block, then one M_idx^T (128x128 BF16, [k][n]) per consumer,
//     then the FP32 scratch [q_proj | o_proj | idx_proj]. Still one outside-arena allocation, at most
//     2.50 MiB. M_idx is never charged to the hot-tier KV budget (contract design finding).
// ---------------------------------------------------------------------------
namespace v2c = ::hf::core_v8::lastkv_v2;  // certified contract header, vendored byte-identically

constexpr v2c::Mode contract_mode(Mode m) noexcept {
    return m == Mode::two ? v2c::Mode::to2l : m == Mode::one ? v2c::Mode::to1l : v2c::Mode::full_8l;
}

inline constexpr int kIdxDim = 128;
inline constexpr int kIdxHeads = 4;  // engine indexer: d_idx_q_ is [M, 4, 128]
inline constexpr int kIdxMatrixElems = kIdxDim * kIdxDim;
inline constexpr int kIdxScratchRows = kMaxM * kIdxHeads;
inline constexpr uint64_t kIdxScratchBytes = uint64_t(kIdxScratchRows) * kIdxDim * 4;
static_assert(kIdxScratchBytes == v2c::kIdxScratchBytes);

constexpr bool idx_rows_fit_scratch(int M, int idx_heads) noexcept {
    return M > 0 && idx_heads > 0 && M <= kIdxScratchRows / idx_heads;
}

struct MatrixBufferV2 {
    MatrixBuffer core{};
    std::array<uint64_t, 8> m_idx_t_offset{};  // kNoOffset for donors
    uint64_t matrix_bytes = 0;                 // core + M_idx
    uint64_t q_proj_offset = 0, o_proj_offset = 0, idx_proj_offset = 0;
    uint64_t total_bytes = 0;
};

// contract_version 1 yields the v1 layout without M_idx and idx_proj.
inline constexpr MatrixBufferV2 matrix_buffer_v2(Mode mode, int contract_version = 2) {
    MatrixBufferV2 mb;
    mb.core = matrix_buffer(mode);
    uint64_t next = mb.core.matrix_bytes;
    const bool v2 = contract_version >= 2;
    for (int q = 0; q < 8; ++q) {
        const bool has = v2 && mb.core.donor_of[q] != q;
        mb.m_idx_t_offset[q] = has ? next : kNoOffset;
        if (has) next += kIdxMatrixElems * 2;
    }
    mb.matrix_bytes = next;
    mb.q_proj_offset = next;
    mb.o_proj_offset = next + kScratchBytes;
    mb.idx_proj_offset = v2 ? next + 2 * kScratchBytes : kNoOffset;
    mb.total_bytes = next + 2 * kScratchBytes + (v2 ? kIdxScratchBytes : 0);
    return mb;
}

static_assert(matrix_buffer_v2(Mode::two).total_bytes == v2c::device_buffer_bytes(v2c::Mode::to2l));
static_assert(matrix_buffer_v2(Mode::one).total_bytes == v2c::device_buffer_bytes(v2c::Mode::to1l));
static_assert(matrix_buffer_v2(Mode::one).total_bytes <= v2c::kV2CapBytes);
static_assert(matrix_buffer_v2(Mode::two, 1).total_bytes == device_buffer_bytes(Mode::two));
static_assert(matrix_buffer_v2(Mode::one, 1).total_bytes == device_buffer_bytes(Mode::one));

// Matrix block for either contract version. Throws on a missing or non-finite matrix.
inline std::vector<uint16_t> pack_device_matrices_v2(const Adapter& a) {
    auto out = pack_device_matrices(a);
    const auto mb = matrix_buffer_v2(a.mode, a.contract_version);
    out.resize(size_t(mb.matrix_bytes) / 2, 0);
    for (int q = 0; q < 8; ++q) {
        if (mb.m_idx_t_offset[q] == kNoOffset) continue;
        const auto& m = a.layers[q].m_idx;
        if (m.size() != size_t(kIdxMatrixElems)) throw std::logic_error("LastKV: consumer layer without m_idx");
        uint16_t* dst = out.data() + mb.m_idx_t_offset[q] / 2;
        for (int k = 0; k < kIdxDim; ++k)
            for (int n = 0; n < kIdxDim; ++n) {
                const uint16_t b = m[size_t(n) * kIdxDim + k];  // m_idx^T[k][n] = m_idx[n][k]
                if ((b & 0x7f80u) == 0x7f80u) throw std::runtime_error("LastKV: non-finite m_idx");
                dst[size_t(k) * kIdxDim + n] = b;
            }
    }
    return out;
}

// Exact CPU mirror of lastkv_project_128_kernel.
inline void cpu_project_idx_rows(const float* x, int rows, const uint16_t* b, float* y) {
    if (rows <= 0) throw std::invalid_argument("LastKV: rows must be positive");
    v2c::cpu_project_rows_f32_bf16(x, rows, b, y, kIdxDim);
}

// Exact CPU mirror of lastkv_online_lse_merge_kernel; row r belongs to head r % 16.
inline void cpu_merge_rows(const float* o_local, const float* lse_local, const float* o_donor,
                           const float* lse_donor, const std::array<float, 16>& far_bias, int rows,
                           float* o_out, float* lse_out) {
    for (int r = 0; r < rows; ++r) {
        const MergeRow w = merge_row(lse_local[r], lse_donor[r], far_bias[size_t(r) & 15u]);
        for (size_t i = size_t(r) * kHeadDim, e = i + kHeadDim; i < e; ++i)
            o_out[i] = merge_value(w, o_local[i], o_donor[i]);
        lse_out[r] = w.lse;
    }
}

// ---------------------------------------------------------------------------
// 2. Exact CPU mirror of lastkv_project_kernel (gfx1100): Y[r][n] = sum_k X[r][k] * B[k][n],
//    X f32, B BF16 ([k][n]), Y f32, one sequential IEEE FMA chain per output in rising k.
//    The kernel uses the same single-dependency fmaf chain and never reassociates, so this
//    reference is bit-exact against the device and doubles as the init-time self-check oracle.
// ---------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;  // round to nearest even on the low 16 bits
    return uint16_t(bits >> 16);
}

inline void cpu_project_rows(const float* x, int rows, const uint16_t* b, float* y) {
    if (rows <= 0) throw std::invalid_argument("LastKV: rows must be positive");
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + size_t(r) * kHeadDim;
        for (int n = 0; n < kHeadDim; ++n) {
            float acc = 0.f;
            for (int k = 0; k < kHeadDim; ++k)
                acc = std::fmaf(xr[k], bf16_to_f32(b[size_t(k) * kHeadDim + n]), acc);
            y[size_t(r) * kHeadDim + n] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Compact hot-tier layout: donors keep the full hot cap, consumers only the local window.
//    Budget planner; the live per-layer tables are in nemochonk_lastkv_reclaim.hpp.
// ---------------------------------------------------------------------------
struct CompactLayout {
    std::array<uint64_t, 8> layer_byte_offset{};  // byte offset of layer qo inside the hot budget
    std::array<uint32_t, 8> layer_row_cap{};      // rows stored for layer qo
    uint64_t matrix_bytes = 0;                    // adapter bytes charged to the same budget
    uint64_t total_bytes = 0;                     // matrix_bytes + sum(row_cap * kHotRowBytes)
    bool within_budget = false;                   // total_bytes <= kHotBudgetBytes
};

inline constexpr CompactLayout compact_layout(Mode mode, uint32_t donor_hot_rows) {
    CompactLayout cl;
    cl.matrix_bytes = matrix_buffer(mode).matrix_bytes;
    uint64_t next = cl.matrix_bytes;  // matrices are charged first, exactly like plan()
    for (int q = 0; q < 8; ++q) {
        const bool is_donor = donor(mode, q) == q;
        cl.layer_row_cap[q] = is_donor ? donor_hot_rows : kLocalWindowRows;
        cl.layer_byte_offset[q] = next;
        next += uint64_t(cl.layer_row_cap[q]) * kHotRowBytes;
    }
    cl.total_bytes = next;
    cl.within_budget = cl.total_bytes <= kHotBudgetBytes;
    return cl;
}

// ---------------------------------------------------------------------------
// 4. Eager hot decode can open after device probes. All other paths stay gated.
//    Capacity reclaim additionally needs the compact per-layer tables (plan_reclaim).
// ---------------------------------------------------------------------------
enum class Path : uint8_t { B4K4V2Decode, SoloK4V2Decode, PrefillK4V2, Pro7Remote, Pageable8M, CpuMqaAvx512, Fp8Kv, CapacityReclaim };

struct PathGate {
    Path path;
    const char* name;
    bool supported;      // false for every path up to W121
    const char* reason;
};

inline constexpr std::array<PathGate, 8> routing_paths(bool active = false, bool compact = false) {
    return {{
    {Path::B4K4V2Decode, "b4_k4v2_decode", active,
     "requires v2 routing opt-in, passed probes and eager disjoint hot slots"},
    {Path::SoloK4V2Decode, "solo_k4v2_decode", active,
     "requires v2 routing opt-in, passed probes and eager hot decode"},
    {Path::PrefillK4V2, "prefill_k4v2", compact,
     compact ? "compact tier only: consumers hold just the local window, so prefill rows past it use the donor branch"
             : "prefill staging paths unverified"},
    {Path::Pro7Remote, "pro7_remote", false,
     "remote scan owns the far branch on spilled contexts; donor bank not resident"},
    {Path::Pageable8M, "pageable_8m", false,
     "hot tier spilled to pageable 8M; donor bank not resident in the hot tier"},
    {Path::CpuMqaAvx512, "cpu_mqa_avx512", false,
     "host AVX-512 MQA path; device projection would cross a D2H boundary per layer"},
    {Path::Fp8Kv, "fp8_kv", false,
     "kv_mode != K4V2; adapter contract is K4V2 EDEN only"},
    {Path::CapacityReclaim, "capacity_reclaim", compact,
     compact ? "donors linear to slot_hot_cap, consumers 5,120-row rings; no spill, prefix restore or session export"
             : "compact hot layout inactive: needs NEFON_LASTKV_RECLAIM=1, active routing and a certified "
               "131,072-token hot tier (see reclaim_reason)"},
    }};
}

struct Gate {
    bool flag_enable = false;
    bool flag_reclaim = false;
    bool adapter_loaded = false;
    bool geometry_ok = false;
    bool device_upload_ok = false;  // matrices may be uploaded and the kernel self-checked
    bool routing_ok = false;        // always false up to W121
    bool reclaim_ok = false;        // always false up to W121
    std::vector<std::string> blocked_reasons;
};

inline Gate can_enable_lastkv_device(bool flag_enable, bool flag_reclaim, const Adapter* a,
                                     const EngineFacts& facts) {
    Gate g;
    g.flag_enable = flag_enable;
    g.flag_reclaim = flag_reclaim;
    g.adapter_loaded = a != nullptr;
    if (!flag_enable) g.blocked_reasons.emplace_back("NEFON_LASTKV_DEVICE_ENABLE=0");
    if (!a) g.blocked_reasons.emplace_back("no adapter: NEFON_LASTKV_ADAPTER_PATH empty or invalid");
    g.geometry_ok = a && facts.n_heads == kHeads && facts.head_dim == kHeadDim &&
                    facts.num_dsa_layers == 8 && facts.kv_is_k4v2;
    if (a && !g.geometry_ok)
        g.blocked_reasons.emplace_back("geometry: need n_heads=16, head_dim=256, 8 DSA layers, K4V2 KV");
    g.device_upload_ok = flag_enable && a && g.geometry_ok;
    for (const auto& p : routing_paths()) {
        if (p.path == Path::CapacityReclaim) {
            if (flag_reclaim) g.blocked_reasons.emplace_back(std::string("NEFON_LASTKV_RECLAIM=1 refused: ") + p.reason);
            continue;
        }
        g.blocked_reasons.emplace_back(std::string(p.name) + ": " + p.reason);
    }
    g.routing_ok = false;  // no path supported up to W121
    g.reclaim_ok = false;  // decided after the routing probes by plan_reclaim (Wave-123)
    return g;
}

// ---------------------------------------------------------------------------
// 5. The HTTP handler copies DeviceState while decode advances the counters.
// ---------------------------------------------------------------------------
struct RoutingCounts {
    std::atomic<uint64_t> cold{0}, warm{0};
    std::atomic<uint64_t> refused{0};  // compact tier: requests stopped by a ledger or capacity guard
    RoutingCounts() = default;
    RoutingCounts(const RoutingCounts& other) noexcept
        : cold(other.cold.load(std::memory_order_relaxed)), warm(other.warm.load(std::memory_order_relaxed)),
          refused(other.refused.load(std::memory_order_relaxed)) {}
};

struct DeviceState {
    bool device_active = false;     // matrices on device AND kernel self-check passed
    bool routing_active = false;
    RoutingCounts counts;
    bool reclaim_enabled = false;   // the compact hot layout is live (Wave-123)
    const char* reclaim_reason = "NEFON_LASTKV_RECLAIM=0";  // static string: why it is (not) live
    uint64_t reclaim_stage_bytes = 0;  // staging VRAM outside the arena
    uint64_t reclaim_undo_bytes = 0;   // pinned host undo rings
    bool self_check_run = false;    // the on-device bit-exact parity gate was executed
    bool self_check_pass = false;
    uint64_t device_bytes = 0;      // actual single allocation size (0 when inactive)
    uint32_t slot_hot_cap = 0;      // live value (plan value when reclaim is not wired)
    uint32_t hot_tokens_cap = 0;
    uint32_t donor_hot_rows = 0;    // rows the compact planner would give each donor
    // Wave-121 v2. Each flag means "implemented and its own init check passed", not "in use".
    bool has_m_idx = false;           // M_idx on device, projection bit-exact
    bool merge_self_check_pass = false;
    bool lse_export_ready = false;    // K4V2 out_lse probe returned the analytic values on device
    bool causal_split_ready = false;  // v2 adapter and the host validator sweep passed
};

inline bool routing_ready(const DeviceState& s, bool requested = false) noexcept {
    return requested && s.device_active && s.self_check_pass && s.has_m_idx &&
           s.merge_self_check_pass && s.lse_export_ready && s.causal_split_ready && !s.reclaim_enabled;
}

// Each packet row is a separate one-query dispatch, including M=16 disjoint-slot verify.
inline bool hot_row_split(int t, int base, int cap, int hot_rows, int block_start,
                          v2c::CausalSplit& split) noexcept {
    if (t < 0 || t >= cap || base < 0 || cap > hot_rows || base > hot_rows - cap ||
        block_start < 0 || block_start > t) return false;
    split = v2c::decode_split(uint32_t(t));
    return v2c::is_valid_causal_split(split) && split.far_count <= uint32_t(block_start) &&
           split.far_count <= kScratchBytes / sizeof(float);
}

// Routing decision for one DSA layer inside run_mixer.
struct Route {
    bool active = false;
    int donor_qo = -1;
};

inline Route route_for_layer(const DeviceState& s, Mode mode, int qo) {
    if (!s.routing_active || qo < 0 || qo >= 8) return {};
    const int d = donor(mode, qo);
    return d == qo ? Route{} : Route{true, d};
}

// Causal split of a block of `rows` query rows t0 .. t0+rows-1. On top of the contract's per-row
// validator this enforces the block rule: no row may read a donor position the donor has not stored
// before the block started (t0 in decode, chunk_start in prefill).
struct RoutePlan {
    Route route{};                 // active only when the live gate is open AND the split is legal
    v2c::SplitError error = v2c::SplitError::none;
    bool split_ok = false;
    v2c::CausalSplit first{}, last{};
};

inline v2c::SplitError validate_block_split(const v2c::CausalSplit& s, uint32_t block_start) noexcept {
    const auto e = v2c::validate_causal_split(s);
    if (e != v2c::SplitError::none) return e;
    return s.far_count > block_start ? v2c::SplitError::same_step_donor_read : v2c::SplitError::none;
}

// Decode: rows = MTP block length 1..8 starting at t0. Prefill: rows = chunk length, t0 = chunk_start.
inline RoutePlan plan_route(const DeviceState& s, Mode mode, int qo, uint32_t t0, uint32_t rows,
                            bool prefill, uint32_t s_recent = v2c::kSRecent) noexcept {
    RoutePlan p;
    const uint32_t mtp = prefill ? 1u : rows;
    if (rows == 0 || mtp > v2c::kMtpBlockMax || t0 > 0xFFFFFFFFu - rows) {
        p.error = v2c::SplitError::mtp_block_out_of_range;
        return p;
    }
    auto split = [&](uint32_t t) {
        return prefill ? v2c::prefill_split(t0, t, s_recent, mtp) : v2c::decode_split(t, s_recent, mtp);
    };
    p.first = split(t0);
    p.last = split(t0 + rows - 1);
    // far_count is non-decreasing in t, so the two end rows bound every row of the block.
    p.error = validate_block_split(p.first, t0);
    if (p.error == v2c::SplitError::none) p.error = validate_block_split(p.last, t0);
    p.split_ok = p.error == v2c::SplitError::none;
    if (p.split_ok && s.causal_split_ready) p.route = route_for_layer(s, mode, qo);
    return p;
}

// Host sweep behind causal_split_ready: cold start, window edge, long context, rejected splits.
inline bool causal_split_self_test() noexcept {
    const DeviceState off;
    for (uint32_t t : {0u, 1u, 5111u, 5112u, 5119u, 5120u, 5121u, 131071u, 8388607u})
        for (uint32_t m = 1; m <= v2c::kMtpBlockMax; ++m)
            if (!plan_route(off, Mode::two, 0, t, m, false).split_ok) return false;
    for (uint32_t c : {0u, 2048u, 5120u, 5121u, 131072u})
        if (!plan_route(off, Mode::two, 0, c, 2048, true).split_ok) return false;
    return !plan_route(off, Mode::two, 0, 6000, 9, false).split_ok &&
           v2c::validate_causal_split({6000, 881, 882, 5120, 1, false}) == v2c::SplitError::donor_overlap &&
           v2c::validate_causal_split({6000, 881, 880, 5120, 1, false}) == v2c::SplitError::causal_gap &&
           v2c::validate_causal_split({6000, 6001, 6001, 1, 1, false}) == v2c::SplitError::same_step_donor_read;
}

// Deterministic FP32 self-check rows in [-0.5, 0.5) on a 2^-20 grid (up to 20-bit integer mantissa),
// so products with 8-bit-mantissa BF16 matrices (28 bits) need rounding and the init-time on-device
// check exercises the IEEE-FMA path rather than exact products.
inline void self_check_rows(int rows, uint32_t seed, std::vector<float>& x_f32) {
    x_f32.resize(size_t(rows) * kHeadDim);
    uint64_t z = 0x9E3779B97F4A7C15ull ^ seed;
    for (int i = 0; i < rows * kHeadDim; ++i) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        x_f32[size_t(i)] = float(int(z & 0xfffffu) - 524288) / 1048576.f;
    }
}

// ---------------------------------------------------------------------------
// 6. /health.lastkv schema. Extends the base adapter schema (enabled, device_active, plan_only,
//    mode, donor_layers, adapter_bytes, slot_hot_cap, hot_tokens_cap, reclaim_mib) with the live
//    device state and an explicit supported/gated path table.
// ---------------------------------------------------------------------------
inline nlohmann::json health(const Adapter* a, const DeviceState& s) {
    auto j = health(a);
    j["device_active"] = s.device_active;
    j["plan_only"] = !s.device_active;
    j["routing_active"] = s.routing_active;
    const auto cold = s.counts.cold.load(std::memory_order_relaxed);
    const auto warm = s.counts.warm.load(std::memory_order_relaxed);
    j["routing_steps"] = cold + warm;
    j["routing_cold_steps"] = cold;
    j["routing_two_branch_steps"] = warm;
    j["reclaim_enabled"] = s.reclaim_enabled;
    j["self_check_run"] = s.self_check_run;
    j["self_check_pass"] = s.self_check_pass;
    j["device_bytes"] = s.device_bytes;
    const int version = a ? a->contract_version : 0;
    j["contract_version"] = version;  // of the loaded adapter, 0 = none
    j["contract_version_supported"] = 2;
    j["step0_identity"] = a ? nlohmann::json(a->step0_identity) : nlohmann::json(nullptr);
    j["has_m_idx"] = s.has_m_idx;
    j["merge_self_check_pass"] = s.merge_self_check_pass;
    j["lse_export_ready"] = s.lse_export_ready;
    j["causal_split_ready"] = s.causal_split_ready;
    j["s_recent"] = v2c::kSRecent;
    j["device_bytes_planned"] = a ? matrix_buffer_v2(a->mode, version).total_bytes : uint64_t(0);
    auto supported = nlohmann::json::array();
    auto gated = nlohmann::json::array();
    const bool compact = s.reclaim_enabled && s.routing_active;
    j["reclaim_reason"] = s.reclaim_reason;
    if (compact) {
        // Live caps of the compact tier (the base schema shows the plan values).
        j["slot_hot_cap"] = s.slot_hot_cap;
        j["hot_tokens_cap"] = s.hot_tokens_cap;
        j["reclaim_stage_bytes"] = s.reclaim_stage_bytes;
        j["reclaim_undo_host_bytes"] = s.reclaim_undo_bytes;
        j["reclaim_refusals"] = s.counts.refused.load(std::memory_order_relaxed);
    }
    for (const auto& p : routing_paths(s.routing_active, compact)) {
        nlohmann::json entry = {{"path", p.name}, {"supported", p.supported}};
        if (p.supported) entry["scope"] = p.reason;
        if (!p.supported) entry["reason"] = p.reason;
        (p.supported ? supported : gated).push_back(entry);
    }
    j["supported_paths"] = supported;
    j["gated_paths"] = gated;
    if (a && a->mode != Mode::full_8l) {
        const auto cl = compact_layout(a->mode, plan(a->mode).hot_tokens_cap);
        j["compact_layout"] = {{"total_bytes", cl.total_bytes}, {"within_budget", cl.within_budget}};
    }
    return j;
}

} // namespace hf::nemochonk::lastkv
