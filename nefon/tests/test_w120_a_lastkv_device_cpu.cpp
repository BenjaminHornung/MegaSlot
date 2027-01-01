// Standalone Linux CPU test for Wave-120 Track A (LastKV device plan, kernel mirror, gate,
// health). Runs self-contained with synthetic adapters; pass the v1 contract directory as
// argv[1] to additionally validate the two certified step-0 safetensors.
#include "nemochonk_lastkv_adapter.hpp"
#include "nemochonk_lastkv_device.hpp"
#include "nemochonk_lastkv_device.cuh"
#include "settings_registry.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#ifdef NDEBUG
#error Run the LastKV device test with assertions enabled
#endif

namespace lk = hf::nemochonk::lastkv;
using Json = nlohmann::json;

static uint64_t g_checks = 0;
#define CHECK(c) do { ++g_checks; assert(c); } while (0)

// ---------------------------------------------------------------------------
// Deterministic random BF16 (finite, modest exponent) and FP32 in [-2, 2).
// ---------------------------------------------------------------------------
static uint16_t rand_bf16(uint64_t& s) {
    s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull;
    s = (s ^ (s >> 27)) * 0x94D049BB133111EBull;
    s ^= s >> 31;
    // Exponent in [126-6, 126+6] keeps products and 256-term sums far from FP32 overflow/underflow.
    const uint32_t sign = uint32_t(s & 1u) << 15;
    const uint32_t exp = 120u + ((s >> 8) & 15u);  // 120..135
    const uint32_t mant = (s >> 20) & 0x7fu;
    return uint16_t(sign | (exp << 7) | mant);
}

static float rand_f32(uint64_t& s) { return lk::bf16_to_f32(rand_bf16(s)); }

static std::unique_ptr<lk::Adapter> make_identity(lk::Mode mode) {
    auto a = std::make_unique<lk::Adapter>();
    a->mode = mode;
    for (int q = 0; q < 8; ++q) {
        if (lk::donor(mode, q) == q) continue;
        a->layers[q].m_k.assign(256 * 256, 0);
        a->layers[q].m_v.assign(256 * 256, 0);
        for (int i = 0; i < 256; ++i) {
            a->layers[q].m_k[size_t(i) * 256 + i] = 0x3f80;
            a->layers[q].m_v[size_t(i) * 256 + i] = 0x3f80;
        }
    }
    return a;
}

static void randomize_asymmetric(lk::Adapter& a, uint64_t seed) {
    for (int q = 0; q < 8; ++q) {
        if (lk::donor(a.mode, q) == q) continue;
        // m_k gets a distinct stream from m_v so a swap is detectable.
        for (auto& b : a.layers[q].m_k) b = rand_bf16(seed);
        seed ^= 0xA5A5A5A5A5A5A5A5ull;
        for (auto& b : a.layers[q].m_v) b = rand_bf16(seed);
    }
}

// Independent naive oracle: explicit triple loop, IEEE FMA in rising k.
static void naive_fma_gemm(const float* x, int rows, const uint16_t* b, float* y) {
    for (int r = 0; r < rows; ++r)
        for (int n = 0; n < 256; ++n) {
            float acc = 0.f;
            for (int k = 0; k < 256; ++k)
                acc = std::fmaf(x[r * 256 + k], lk::bf16_to_f32(b[k * 256 + n]), acc);
            y[r * 256 + n] = acc;
        }
}

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// ---------------------------------------------------------------------------
// 1. Q @ M_k^T and O_donor @ M_v: step-0 identity (<= 1e-6) AND random asymmetric BF16.
//    Proves the device layout (m_k pre-transposed, m_v direct) matches the host references.
// ---------------------------------------------------------------------------
static void check_projection_parity(const lk::Adapter& a, const char* tag, uint64_t seed) {
    const auto mb = lk::matrix_buffer(a.mode);
    const auto packed = lk::pack_device_matrices(a);
    CHECK(packed.size() * 2 == mb.matrix_bytes);
    // Device pack is read-only: every consumer pair is 256 KiB and donors have no bytes.
    for (int q = 0; q < 8; ++q) {
        if (mb.donor_of[q] == q) { CHECK(mb.m_k_t_offset[q] == lk::kNoOffset); continue; }
        CHECK(mb.m_v_offset[q] - mb.m_k_t_offset[q] == lk::kMatrixElems * 2);
        // Pack layout: m_k^T[k][n] = m_k[n][k], m_v[k][n] = m_v[k][n].
        for (int probe = 0; probe < 8; ++probe) {
            const int k = (probe * 37 + q) & 255, n = (probe * 91 + 3 * q) & 255;
            CHECK(packed[(mb.m_k_t_offset[q] / 2) + k * 256 + n] == a.layers[q].m_k[n * 256 + k]);
            CHECK(packed[(mb.m_v_offset[q] / 2) + k * 256 + n] == a.layers[q].m_v[k * 256 + n]);
        }
    }
    // Rows = 2 tokens x 16 heads = 32 rows, exactly how run_mixer would feed d_dsa_q_.
    const int rows = 32;
    std::vector<float> x(size_t(rows) * 256);
    for (auto& v : x) v = rand_f32(seed);
    std::vector<float> y_q(size_t(rows) * 256), y_o(size_t(rows) * 256), y_naive(size_t(rows) * 256);
    double max_abs_dev_q = 0, max_abs_dev_o = 0;
    for (int q = 0; q < 8; ++q) {
        if (mb.donor_of[q] == q) continue;
        const uint16_t* mk_t = packed.data() + mb.m_k_t_offset[q] / 2;
        const uint16_t* mv = packed.data() + mb.m_v_offset[q] / 2;
        lk::cpu_project_rows(x.data(), rows, mk_t, y_q.data());
        lk::cpu_project_rows(x.data(), rows, mv, y_o.data());
        // (a) Bit-exact against the independent naive FMA oracle (the property the device shares).
        naive_fma_gemm(x.data(), rows, mk_t, y_naive.data());
        CHECK(same_bits(y_q, y_naive));
        naive_fma_gemm(x.data(), rows, mv, y_naive.data());
        CHECK(same_bits(y_o, y_naive));
        // (b) Within tolerance of the adapter's mul+add host references (different rounding).
        for (int r = 0; r < rows; ++r) {
            lk::Head hr{}, qp{}, op{}, qr{}, orr{};
            for (int i = 0; i < 256; ++i) hr[i] = x[r * 256 + i];
            qp = a.layers[q].project_query(hr);
            op = a.layers[q].project_output(hr);
            for (int i = 0; i < 256; ++i) { qr[i] = y_q[r * 256 + i]; orr[i] = y_o[r * 256 + i]; }
            double scale_q = 0, scale_o = 0;
            for (int i = 0; i < 256; ++i) {
                scale_q = std::max(scale_q, double(std::abs(qp[i])));
                scale_o = std::max(scale_o, double(std::abs(op[i])));
            }
            for (int i = 0; i < 256; ++i) {
                const double dq = std::abs(qr[i] - qp[i]);
                const double dou = std::abs(orr[i] - op[i]);
                CHECK(dq <= 1e-6 + 2e-6 * scale_q);
                CHECK(dou <= 1e-6 + 2e-6 * scale_o);
                max_abs_dev_q = std::max(max_abs_dev_q, dq);
                max_abs_dev_o = std::max(max_abs_dev_o, dou);
            }
        }
        if (tag == std::string("identity")) {
            // Step-0: Y == x exactly per element (BF16 1.0 on the diagonal, exact zeros elsewhere).
            for (int i = 0; i < rows * 256; ++i) {
                CHECK(y_q[i] == x[i]);
                CHECK(y_o[i] == x[i]);
            }
        }
    }
    std::printf("  [%s/%s] rows=%d consumers=%d max|dev| vs mul+add ref: Q=%.3g O=%.3g; bit-exact vs naive-FMA PASS\n",
                tag, a.mode == lk::Mode::two ? "8to2l" : "8to1l", rows, int(mb.matrix_bytes / lk::kMatrixPairBytes),
                max_abs_dev_q, max_abs_dev_o);
}

// Asymmetric matrices must expose a transposed m_k or a swapped pair, so the parity test above
// could not pass with the wrong orientation. Reference for the WRONG (non-transposed) read:
// y[j] = sum_i x[i] * m_k[i*256 + j].
static void check_asymmetry_is_detectable() {
    auto a = make_identity(lk::Mode::two);
    randomize_asymmetric(*a, 0x1234'5678'9abc'def0ull);
    lk::Head x{};
    uint64_t seed = 7;
    for (int i = 0; i < 256; ++i) x[i] = rand_f32(seed);
    const auto& layer = a->layers[0];
    const lk::Head qp = layer.project_query(x), op = layer.project_output(x);
    lk::Head wrong{};
    for (int j = 0; j < 256; ++j)
        for (int i = 0; i < 256; ++i)
            wrong[j] += x[i] * lk::bf16_to_f32(layer.m_k[size_t(i) * 256 + j]);
    double d_wrong = 0, pq = 0, mag = 0;
    for (int i = 0; i < 256; ++i) {
        d_wrong = std::max(d_wrong, double(std::abs(wrong[i] - qp[i])));
        pq = std::max(pq, double(std::abs(qp[i] - op[i])));
        mag = std::max(mag, double(std::abs(qp[i])));
    }
    CHECK(mag > 1e-2);    // the probe itself is non-degenerate
    CHECK(d_wrong > 1e-3);  // the transposed read differs materially
    CHECK(pq > 1e-3);      // m_k and m_v streams differ
}

// ---------------------------------------------------------------------------
// 2. Donor mapping.
// ---------------------------------------------------------------------------
static void check_donor_mapping() {
    for (int q = 0; q < 8; ++q) CHECK(lk::donor(lk::Mode::full_8l, q) == q);
    for (int q = 0; q < 8; ++q) CHECK(lk::donor(lk::Mode::two, q) == (q < 4 ? 3 : 7));
    for (int q = 0; q < 8; ++q) CHECK(lk::donor(lk::Mode::one, q) == 7);
    const auto t = lk::matrix_buffer(lk::Mode::two), o = lk::matrix_buffer(lk::Mode::one);
    CHECK(t.matrix_bytes == 1572864ull);   // 1.50 MiB
    CHECK(o.matrix_bytes == 1835008ull);   // 1.75 MiB
    CHECK(lk::device_buffer_bytes(lk::Mode::two) == 1572864ull + 2 * lk::kScratchBytes);
    CHECK(lk::device_buffer_bytes(lk::Mode::one) == 1835008ull + 2 * lk::kScratchBytes);
    CHECK(lk::kScratchBytes == 16 * 16 * 256 * 4);
    CHECK(lk::device_buffer_bytes(lk::Mode::one) <= 1835008ull + 524288ull);  // <= 2.25 MiB total
    for (int q = 0; q < 8; ++q) CHECK(t.donor_of[q] == lk::donor(lk::Mode::two, q));
}

// ---------------------------------------------------------------------------
// 3. Compact per-layer hot-VRAM offset table: plan caps, zero overlap, budget bound.
// ---------------------------------------------------------------------------
static void check_compact_layout() {
    for (auto mode : {lk::Mode::two, lk::Mode::one}) {
        const auto p = lk::plan(mode);
        // Solo: donors hold hot_tokens_cap rows, consumers 5,120 rows each.
        const auto cl = lk::compact_layout(mode, p.hot_tokens_cap);
        uint64_t cursor = cl.matrix_bytes;
        for (int q = 0; q < 8; ++q) {
            CHECK(cl.layer_byte_offset[q] == cursor);           // contiguous, zero overlap, no gap
            CHECK(cl.layer_row_cap[q] == (lk::donor(mode, q) == q ? p.hot_tokens_cap : 5120u));
            cursor += uint64_t(cl.layer_row_cap[q]) * lk::kHotRowBytes;
        }
        CHECK(cursor == cl.total_bytes);
        CHECK(cl.total_bytes + lk::kHotRowBytes > lk::kHotBudgetBytes);  // tight: one more row would overflow
        CHECK(cl.total_bytes <= lk::kHotBudgetBytes);                    // but it fits
        CHECK(cl.within_budget);
        CHECK(cl.matrix_bytes == p.adapter_bytes);
        // B=4: the table describes ONE batch slot; four disjoint slot windows plus the shared
        // matrices must fit the budget exactly like plan() derives slot_hot_cap.
        const auto b4 = lk::compact_layout(mode, p.slot_hot_cap);
        CHECK(b4.layer_row_cap[lk::donor(mode, 0)] == p.slot_hot_cap);
        CHECK(b4.layer_row_cap[lk::donor(mode, 7)] == p.slot_hot_cap);
        // Every per-layer window lies inside the budget and never overlaps its neighbour.
        for (int q = 0; q < 7; ++q) {
            const uint64_t end_q = b4.layer_byte_offset[q] + uint64_t(b4.layer_row_cap[q]) * lk::kHotRowBytes;
            CHECK(end_q <= b4.layer_byte_offset[q + 1]);
            CHECK(b4.layer_byte_offset[q + 1] < lk::kHotBudgetBytes);
        }
        CHECK(b4.total_bytes <= lk::kHotBudgetBytes);
        const uint64_t four_slots = 4 * (b4.total_bytes - b4.matrix_bytes) + b4.matrix_bytes;
        const uint64_t num_donors = mode == lk::Mode::one ? 1u : 2u;
        CHECK(four_slots <= lk::kHotBudgetBytes);
        // plan() floors slot_hot_cap over 4 slots x donors x 328 B units: the leftover is below one
        // more donor row in every slot, and adding exactly that overflows (the table is tight).
        CHECK(lk::kHotBudgetBytes - four_slots < 4 * num_donors * lk::kHotRowBytes);
        CHECK(four_slots + 4 * num_donors * lk::kHotRowBytes > lk::kHotBudgetBytes);
        std::printf("  [%s] solo total=%llu B (slack %llu B) | per-slot total=%llu B, 4 slots+matrices=%llu B "
                    "(slack %llu B) | hot_tokens_cap=%llu slot_hot_cap=%llu\n",
                    mode == lk::Mode::two ? "8to2l" : "8to1l",
                    (unsigned long long)cl.total_bytes, (unsigned long long)(lk::kHotBudgetBytes - cl.total_bytes),
                    (unsigned long long)b4.total_bytes, (unsigned long long)four_slots,
                    (unsigned long long)(lk::kHotBudgetBytes - four_slots),
                    (unsigned long long)p.hot_tokens_cap, (unsigned long long)p.slot_hot_cap);
    }
    // A donor cap beyond the plan must be flagged out of budget (the planner never fakes).
    const auto over = lk::compact_layout(lk::Mode::one, lk::plan(lk::Mode::one).hot_tokens_cap + 1);
    CHECK(!over.within_budget && over.total_bytes > lk::kHotBudgetBytes);
    // full_8l: all 8 layers are donors; the legacy layout is exactly 131,072 rows * 328 B.
    const auto full = lk::compact_layout(lk::Mode::full_8l, 131072);
    CHECK(full.matrix_bytes == 0 && full.total_bytes == lk::kHotBudgetBytes && full.within_budget);
    for (int q = 0; q < 8; ++q) CHECK(full.layer_row_cap[q] == 131072u);
}

// ---------------------------------------------------------------------------
// 4. Fail-closed gate.
// ---------------------------------------------------------------------------
static void check_gate() {
    const lk::EngineFacts good{16, 256, 8, true};
    auto a = make_identity(lk::Mode::two);
    // OFF: nothing is allowed, regardless of adapter presence.
    auto g = lk::can_enable_lastkv_device(false, false, a.get(), good);
    CHECK(!g.device_upload_ok && !g.routing_ok && !g.reclaim_ok);
    CHECK(!g.flag_enable && g.adapter_loaded && g.geometry_ok);
    CHECK(!g.blocked_reasons.empty());
    // ON but no adapter (path empty or load failed -> nullptr).
    g = lk::can_enable_lastkv_device(true, false, nullptr, good);
    CHECK(!g.device_upload_ok && !g.routing_ok && !g.reclaim_ok && !g.adapter_loaded);
    // ON + valid adapter: upload allowed, routing and reclaim still refused.
    g = lk::can_enable_lastkv_device(true, false, a.get(), good);
    CHECK(g.device_upload_ok && !g.routing_ok && !g.reclaim_ok);
    CHECK(g.blocked_reasons.size() == lk::routing_paths().size() - 1);  // 7 routing reasons, reclaim not requested
    // Reclaim requested: refused with the explicit reason, never silently honoured.
    g = lk::can_enable_lastkv_device(true, true, a.get(), good);
    CHECK(g.device_upload_ok && !g.reclaim_ok && g.flag_reclaim);
    CHECK(g.blocked_reasons.size() == lk::routing_paths().size());
    bool found_reclaim_refusal = false;
    for (const auto& r : g.blocked_reasons) found_reclaim_refusal |= r.rfind("NEFON_LASTKV_RECLAIM=1 refused", 0) == 0;
    CHECK(found_reclaim_refusal);
    // Geometry mismatch blocks the upload too.
    for (const auto& bad : {lk::EngineFacts{16, 128, 8, true}, lk::EngineFacts{8, 256, 8, true},
                            lk::EngineFacts{16, 256, 4, true}, lk::EngineFacts{16, 256, 8, false}}) {
        g = lk::can_enable_lastkv_device(true, false, a.get(), bad);
        CHECK(!g.device_upload_ok && !g.geometry_ok);
    }
    // Every routing path is gated in W120-A and carries a non-empty reason.
    for (const auto& p : lk::routing_paths()) { CHECK(!p.supported); CHECK(p.name && *p.name); CHECK(p.reason && *p.reason); }
    // route_for_layer is inactive for every layer even if a state claimed routing were active.
    lk::DeviceState s;
    CHECK(!lk::route_for_layer(s, lk::Mode::two, 0).active);
    s.routing_active = true;  // defensive: an inconsistent state still cannot route donors or bad qo
    CHECK(!lk::route_for_layer(s, lk::Mode::two, 3).active);   // donor layer
    CHECK(!lk::route_for_layer(s, lk::Mode::two, -1).active && !lk::route_for_layer(s, lk::Mode::two, 8).active);
    const auto r = lk::route_for_layer(s, lk::Mode::two, 0);   // the only reachable shape, for Wave-121
    CHECK(r.active && r.donor_qo == 3);
}

// ---------------------------------------------------------------------------
// 5. /health.lastkv schema.
// ---------------------------------------------------------------------------
static void check_health() {
    auto a = make_identity(lk::Mode::one);
    lk::DeviceState inactive;
    const auto h0 = lk::health(a.get(), inactive);
    CHECK(h0.at("enabled") == true && h0.at("mode") == "8to1l");
    CHECK(h0.at("device_active") == false && h0.at("plan_only") == true);
    CHECK(h0.at("routing_active") == false && h0.at("reclaim_enabled") == false);
    CHECK(h0.at("self_check_pass") == false && h0.at("device_bytes") == 0);
    CHECK(h0.at("supported_paths").is_array() && h0.at("supported_paths").empty());
    CHECK(h0.at("gated_paths").size() == lk::routing_paths().size());
    CHECK(h0.at("compact_layout").at("within_budget") == true);
    CHECK(h0.at("adapter_bytes") == 1835008 && h0.at("slot_hot_cap") == 224905 && h0.at("hot_tokens_cap") == 1007141);
    for (const auto& e : h0.at("gated_paths")) { CHECK(e.at("supported") == false); CHECK(e.at("reason").get<std::string>().size() > 10); }
    // Active device state (what Wave-121 would see after a passing self-check).
    lk::DeviceState active;
    active.device_active = true; active.self_check_pass = true;
    active.device_bytes = lk::device_buffer_bytes(lk::Mode::one);
    const auto h1 = lk::health(a.get(), active);
    CHECK(h1.at("device_active") == true && h1.at("plan_only") == false);
    CHECK(h1.at("routing_active") == false && h1.at("reclaim_enabled") == false);
    CHECK(h1.at("device_bytes") == 1835008 + 2 * 262144);
    // No adapter: schema still complete, never throws.
    const auto hn = lk::health(nullptr, inactive);
    CHECK(hn.at("enabled") == false && hn.at("mode") == "full_8l" && hn.at("device_active") == false);
    CHECK(hn.at("supported_paths").empty() && !hn.contains("compact_layout"));
    // Base 1-arg schema is unchanged (W119b-C contract).
    const auto base = lk::health(a.get());
    CHECK(base.at("device_active") == false && base.at("plan_only") == true && !base.contains("routing_active"));
}

// ---------------------------------------------------------------------------
// 6. Launcher argument contract (CPU stub) + pack defences.
// ---------------------------------------------------------------------------
static void check_launcher_contract() {
    float x[256], y[256];
    alignas(8) uint16_t b[256 * 256];
    CHECK(lk::lastkv_project_args_valid(x, b, y, 1));
    CHECK(lk::lastkv_project_args_valid(x, b, y, lk::kProjectMaxRows));
    CHECK(!lk::lastkv_project_args_valid(x, b, y, 0));
    CHECK(!lk::lastkv_project_args_valid(x, b, y, lk::kProjectMaxRows + 1));
    CHECK(!lk::lastkv_project_args_valid(nullptr, b, y, 1));
    CHECK(!lk::lastkv_project_args_valid(x, nullptr, y, 1));
    CHECK(!lk::lastkv_project_args_valid(x, b, nullptr, 1));
    CHECK(!lk::lastkv_project_args_valid(x, b + 1, y, 1));  // misaligned for uint2 loads
    CHECK(lk::lastkv_project_args_valid(x, b + 4, y, 1));    // +4 BF16 = 8 B: still aligned
    CHECK(!lk::launch_lastkv_project(x, b, y, 1, nullptr));  // CPU stub: never launches
    // Per-layer offsets are 8-byte aligned by construction (128 KiB multiples).
    const auto mb = lk::matrix_buffer(lk::Mode::one);
    for (int q = 0; q < 8; ++q) {
        if (mb.donor_of[q] == q) continue;
        CHECK(mb.m_k_t_offset[q] % 8 == 0 && mb.m_v_offset[q] % 8 == 0);
    }
    // pack rejects a consumer layer without matrices.
    auto broken = make_identity(lk::Mode::two);
    broken->layers[0].m_v.clear();
    bool threw = false;
    try { (void)lk::pack_device_matrices(*broken); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    // pack rejects non-finite payload.
    auto nan = make_identity(lk::Mode::two);
    nan->layers[5].m_k[10] = 0x7fc0;
    threw = false;
    try { (void)lk::pack_device_matrices(*nan); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    // Self-check rows are finite and on the documented grid.
    std::vector<float> rows;
    lk::self_check_rows(32, 42, rows);
    CHECK(rows.size() == 32 * 256);
    for (float v : rows) { CHECK(std::isfinite(v)); CHECK(v >= -0.5f && v < 0.5f); CHECK(v * 1048576.f == std::floor(v * 1048576.f)); }
    // The oracle must be discriminating: with these rows a random BF16 matrix makes the IEEE-FMA
    // result differ from separate multiply-then-add in at least one output, so a device build that
    // reassociated or skipped the FMA would fail the init-time bit-exact check.
    {
        std::vector<uint16_t> mat(256 * 256);
        uint64_t s = 0x5eed'5eed'5eed'5eedull;
        for (auto& v : mat) v = rand_bf16(s);
        std::vector<float> y_fma(rows.size(), 0.f), y_muladd(rows.size(), 0.f);
        lk::cpu_project_rows(rows.data(), 32, mat.data(), y_fma.data());
        for (int r = 0; r < 32; ++r) {
            for (int n = 0; n < 256; ++n) {
                float acc = 0.f;
                for (int k = 0; k < 256; ++k) {
                    volatile float prod = rows[r * 256 + k] * lk::bf16_to_f32(mat[k * 256 + n]);
                    acc += prod;
                }
                y_muladd[r * 256 + n] = acc;
            }
        }
        size_t differing = 0;
        for (size_t i = 0; i < y_fma.size(); ++i) differing += std::memcmp(&y_fma[i], &y_muladd[i], 4) != 0;
        CHECK(differing > 0);
        std::printf("  self-check oracle: %zu / %zu outputs need FMA rounding (discriminating)\n", differing, y_fma.size());
    }
}

// ---------------------------------------------------------------------------
// 7. Registry: flags exist, default OFF, unique names.
// ---------------------------------------------------------------------------
static void check_registry() {
    const auto& specs = hf::settings::registry();
    int seen_enable = 0, seen_reclaim = 0, seen_path = 0;
    std::vector<std::string_view> names;
    for (const auto& s : specs) {
        names.emplace_back(s.name);
        if (std::string_view(s.name) == "NEFON_LASTKV_DEVICE_ENABLE") {
            ++seen_enable;
            CHECK(s.type == hf::settings::Type::Bool && std::string_view(s.default_value) == "0");
            CHECK(!s.reserved);
        } else if (std::string_view(s.name) == "NEFON_LASTKV_RECLAIM") {
            ++seen_reclaim;
            CHECK(s.type == hf::settings::Type::Bool && std::string_view(s.default_value) == "0");
            CHECK(!s.reserved);
        } else if (std::string_view(s.name) == "NEFON_LASTKV_ADAPTER_PATH") {
            ++seen_path;
            CHECK(std::string_view(s.default_value) == "");
        }
    }
    CHECK(seen_enable == 1 && seen_reclaim == 1 && seen_path == 1);
    std::sort(names.begin(), names.end());
    CHECK(std::adjacent_find(names.begin(), names.end()) == names.end());  // 0 duplicates
}

// ---------------------------------------------------------------------------
// 8. Certified step-0 artifacts (optional, argv[1]).
// ---------------------------------------------------------------------------
static void check_certified(const std::string& dir) {
    for (const char* fn : {"lastkv_nope_dsa_v1_step0_8to2l.safetensors", "lastkv_nope_dsa_v1_step0_8to1l.safetensors"}) {
        auto a = lk::load((dir + fn).c_str());
        CHECK(a && a->mode != lk::Mode::full_8l);
        check_projection_parity(*a, "identity", 99);
        // Device upload gate opens for the certified files under production geometry.
        const auto g = lk::can_enable_lastkv_device(true, false, a.get(), lk::EngineFacts{16, 256, 8, true});
        CHECK(g.device_upload_ok && !g.routing_ok && !g.reclaim_ok);
        std::printf("  certified %s: mode=%s matrix_bytes=%llu PASS\n", fn,
                    a->mode == lk::Mode::two ? "8to2l" : "8to1l", (unsigned long long)lk::matrix_buffer(a->mode).matrix_bytes);
    }
}

int main(int argc, char** argv) {
    assert(argc == 1 || argc == 2);
    check_donor_mapping();
    check_compact_layout();
    {
        auto id2 = make_identity(lk::Mode::two);
        check_projection_parity(*id2, "identity", 1);
        auto id1 = make_identity(lk::Mode::one);
        check_projection_parity(*id1, "identity", 2);
    }
    {
        uint64_t seed = 0x0ddba11'c0ffee42ull;
        auto r2 = make_identity(lk::Mode::two); randomize_asymmetric(*r2, seed);
        check_projection_parity(*r2, "random-asymmetric", seed + 1);
        auto r1 = make_identity(lk::Mode::one); randomize_asymmetric(*r1, seed ^ 0xffff);
        check_projection_parity(*r1, "random-asymmetric", seed + 2);
    }
    check_asymmetry_is_detectable();
    check_gate();
    check_health();
    check_launcher_contract();
    check_registry();
    if (argc == 2) check_certified(std::string(argv[1]) + "/");
    std::printf("[W120-A LastKV device CPU] PASS checks=%llu%s\n", (unsigned long long)g_checks,
                argc == 2 ? " (+certified step-0 artifacts)" : "");
    return 0;
}
