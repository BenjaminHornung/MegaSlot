#pragma once
// Wave-120 Track A: LastKV device plan, fail-closed gate and the exact CPU mirror of the
// gfx1100 projection kernel. Host-only C++20 (no GPU includes) so every decision is unit
// testable on a CPU-only build. The kernel itself lives in
// csrc/nemochonk/nemochonk_lastkv_device.cu (sole __global__ TU, repo invariant).

#include "nemochonk_lastkv_adapter.hpp"
#include <array>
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
// 3. Compact hot-tier layout (Wave-121 target): donors keep the full hot cap, consumers only
//    the local window. Pure planner; NOT wired into the allocator in W120-A because every
//    hot-tier reader/writer indexes with a uniform qo * layer_bytes stride (54 KV + 70 idx
//    sites in nemochonk_engine.cu plus dsa_kv_layer_dev(), kv_mirror_, prefix ring, batch
//    slots, pageable spill and the Pro VII sidecar).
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
// 4. Fail-closed gate. Every run_mixer DSA path is listed with its W120-A status. Routing is
//    blocked for all of them: donors 3/7 run AFTER their consumers in each forward pass so no
//    current-step donor top-K exists, the indexer uses a separate idx_wq query (no M_k for it),
//    launch_dsa_sparse_mqa_k4v2_dpos exports no LSE for a branch merge, and no kernel restricts
//    attention to the S_recent local window. Capacity reclaim is blocked until the uniform-stride
//    sites above take a per-layer offset/row-cap table. Device upload + projection self-check
//    is the only supported device activity.
// ---------------------------------------------------------------------------
enum class Path : uint8_t { B4K4V2Decode, SoloK4V2Decode, PrefillK4V2, Pro7Remote, Pageable8M, CpuMqaAvx512, Fp8Kv, CapacityReclaim };

struct PathGate {
    Path path;
    const char* name;
    bool supported;      // W120-A: false for every path
    const char* reason;
};

inline constexpr std::array<PathGate, 8> routing_paths() {
    return {{
    {Path::B4K4V2Decode, "b4_k4v2_decode", false,
     "no current-step donor top-K: donors 3/7 run after consumers 0-2/4-6 in each forward pass; "
     "no donor-index stash contract; K4V2 dpos kernel exports no LSE for branch merge"},
    {Path::SoloK4V2Decode, "solo_k4v2_decode", false,
     "same donor-index gap as b4_k4v2_decode; no S_recent local-window MQA variant"},
    {Path::PrefillK4V2, "prefill_k4v2", false,
     "same donor-index gap; M exceeds kMaxM scratch; prefill staging paths unverified"},
    {Path::Pro7Remote, "pro7_remote", false,
     "remote scan owns the far branch on spilled contexts; donor bank not resident"},
    {Path::Pageable8M, "pageable_8m", false,
     "hot tier spilled to pageable 8M; donor bank not resident in the hot tier"},
    {Path::CpuMqaAvx512, "cpu_mqa_avx512", false,
     "host AVX-512 MQA path; device projection would cross a D2H boundary per layer"},
    {Path::Fp8Kv, "fp8_kv", false,
     "kv_mode != K4V2; adapter contract is K4V2 EDEN only"},
    {Path::CapacityReclaim, "capacity_reclaim", false,
     "compact per-layer hot layout not wired: 54 KV + 70 idx uniform-stride sites in "
     "nemochonk_engine.cu plus kv_mirror/prefix-ring/batch-slot/pageable/pro7 readers"},
    }};
}

struct Gate {
    bool flag_enable = false;
    bool flag_reclaim = false;
    bool adapter_loaded = false;
    bool geometry_ok = false;
    bool device_upload_ok = false;  // matrices may be uploaded and the kernel self-checked
    bool routing_ok = false;        // always false in W120-A
    bool reclaim_ok = false;        // always false in W120-A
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
    g.routing_ok = false;  // no path supported in W120-A
    g.reclaim_ok = false;  // gated behind verified wiring (Wave-121)
    return g;
}

// ---------------------------------------------------------------------------
// 5. Live device state owned by NemoChonkEngine (POD; pointers stay in the engine).
// ---------------------------------------------------------------------------
struct DeviceState {
    bool device_active = false;     // matrices on device AND kernel self-check passed
    bool routing_active = false;    // always false in W120-A
    bool reclaim_enabled = false;   // always false in W120-A
    bool self_check_run = false;    // the on-device bit-exact parity gate was executed
    bool self_check_pass = false;
    uint64_t device_bytes = 0;      // actual single allocation size (0 when inactive)
    uint32_t slot_hot_cap = 0;      // live value (plan value when reclaim is not wired)
    uint32_t hot_tokens_cap = 0;
    uint32_t donor_hot_rows = 0;    // rows the compact planner would give each donor
};

// Routing decision for one DSA layer inside run_mixer. Always inactive in W120-A.
struct Route {
    bool active = false;
    int donor_qo = -1;
};

inline Route route_for_layer(const DeviceState& s, Mode mode, int qo) {
    if (!s.routing_active || qo < 0 || qo >= 8) return {};
    const int d = donor(mode, qo);
    return d == qo ? Route{} : Route{true, d};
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
    j["reclaim_enabled"] = s.reclaim_enabled;
    j["self_check_run"] = s.self_check_run;
    j["self_check_pass"] = s.self_check_pass;
    j["device_bytes"] = s.device_bytes;
    auto supported = nlohmann::json::array();
    auto gated = nlohmann::json::array();
    for (const auto& p : routing_paths()) {
        nlohmann::json entry = {{"path", p.name}, {"supported", p.supported}};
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
