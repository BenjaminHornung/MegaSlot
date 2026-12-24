#include "nemochonk_opticpak_reentry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace op = hf::nemochonk::opticpak;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         #cond);                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

namespace {

struct TestRng {
    uint64_t state = 0x123456789ABCDEF0ULL;
    explicit TestRng(uint64_t s) : state(s) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

std::vector<uint8_t> build_safetensors_bytes(
    const std::string& header_json,
    const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out(8u + header_json.size() + payload.size());
    const uint64_t hlen = static_cast<uint64_t>(header_json.size());
    std::memcpy(out.data(), &hlen, 8u);
    std::memcpy(out.data() + 8u, header_json.data(), header_json.size());
    if (!payload.empty()) {
        std::memcpy(out.data() + 8u + header_json.size(), payload.data(), payload.size());
    }
    return out;
}

std::vector<uint8_t> make_synthetic_reentry_st(
    uint32_t R, uint32_t H,
    const std::vector<uint16_t>& down_bf16,
    const std::vector<uint16_t>& mu_bf16,
    const std::vector<uint16_t>& up_bf16,
    const std::string& fmt = "opticpak_anchored_reentry_v1",
    const std::string& dtype = "BF16") {
    const uint64_t d_bytes = static_cast<uint64_t>(down_bf16.size()) * 2u;
    const uint64_t m_bytes = static_cast<uint64_t>(mu_bf16.size()) * 2u;
    const uint64_t u_bytes = static_cast<uint64_t>(up_bf16.size()) * 2u;
    std::vector<uint8_t> payload(static_cast<size_t>(d_bytes + m_bytes + u_bytes));
    size_t off = 0;
    std::memcpy(payload.data() + off, down_bf16.data(), static_cast<size_t>(d_bytes));
    off += static_cast<size_t>(d_bytes);
    std::memcpy(payload.data() + off, mu_bf16.data(), static_cast<size_t>(m_bytes));
    off += static_cast<size_t>(m_bytes);
    std::memcpy(payload.data() + off, up_bf16.data(), static_cast<size_t>(u_bytes));

    std::string hdr = "{";
    if (!fmt.empty()) {
        hdr += "\"__metadata__\":{\"format\":\"" + fmt +
               "\",\"trained_steps\":\"174\",\"ema_decay\":\"0.99\"},";
    }
    hdr += "\"down.weight\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
           std::to_string(R) + "," + std::to_string(H) + "],\"data_offsets\":[0," +
           std::to_string(d_bytes) + "]},";
    hdr += "\"mu\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
           std::to_string(H) + "],\"data_offsets\":[" +
           std::to_string(d_bytes) + "," + std::to_string(d_bytes + m_bytes) + "]},";
    hdr += "\"up.weight\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
           std::to_string(H) + "," + std::to_string(R) + "],\"data_offsets\":[" +
           std::to_string(d_bytes + m_bytes) + "," +
           std::to_string(d_bytes + m_bytes + u_bytes) + "]}}";
    return build_safetensors_bytes(hdr, payload);
}

// ============================================================================
// Suite 1: BF16 <-> FP32 helpers
// ============================================================================
void test_bf16_helpers() {
    CHECK(op::bf16_is_finite(0x0000u));
    CHECK(op::bf16_is_finite(0x3F80u));  // 1.0
    CHECK(op::bf16_is_finite(0xBF80u));  // -1.0
    CHECK(!op::bf16_is_finite(0x7F80u)); // +Inf
    CHECK(!op::bf16_is_finite(0xFF80u)); // -Inf
    CHECK(!op::bf16_is_finite(0x7FC0u)); // qNaN
    CHECK(!op::bf16_is_finite(0x7F81u)); // sNaN

    CHECK(op::bf16_to_f32(op::f32_to_bf16_rne(0.0f)) == 0.0f);
    CHECK(op::bf16_to_f32(op::f32_to_bf16_rne(1.0f)) == 1.0f);
    CHECK(op::bf16_to_f32(op::f32_to_bf16_rne(-2.5f)) == -2.5f);
    CHECK(std::isinf(op::bf16_to_f32(op::f32_to_bf16_rne(std::numeric_limits<float>::infinity()))));
    CHECK(std::isnan(op::bf16_to_f32(op::f32_to_bf16_rne(std::numeric_limits<float>::quiet_NaN()))));

    // Round-to-nearest-even tie case: 1.0 + 0.5 ULP(bf16) -> rounds to even (1.0)
    const float one_plus_half_ulp = 1.0f + std::ldexp(1.0f, -8);
    CHECK(op::f32_to_bf16_rne(one_plus_half_ulp) == 0x3F80u);
}

// ============================================================================
// Suite 2: Dormant 0-overhead state
// ============================================================================
void test_dormant_state() {
    op::OpticPakReentryWeights w;
    CHECK(!w.loaded);
    CHECK(!w.is_active());
    CHECK(w.payload_bytes_bf16() == 0u);

    std::vector<float> x(2u * op::kHiddenDim, 3.25f);
    std::vector<float> y(2u * op::kHiddenDim, -1.0f);
    CHECK(op::apply_anchored_reentry(w, x.data(), y.data(), 2u));
    CHECK(y[0] == 3.25f && y.back() == 3.25f);

    // In-place dormant call succeeds cleanly.
    CHECK(op::apply_anchored_reentry(w, x.data(), x.data(), 2u));
    CHECK(x[0] == 3.25f);
}

// ============================================================================
// Suite 3: Synthetic round-trip & exact rank-64 vs dense parity
// ============================================================================
void test_synthetic_roundtrip_and_parity() {
    constexpr uint32_t R = 8u;
    constexpr uint32_t H = 32u;
    TestRng rng(42ULL);

    std::vector<uint16_t> down_b(R * H), up_b(H * R), mu_b(H);
    for (auto& v : down_b) v = op::f32_to_bf16_rne(rng.uniform(-0.25f, 0.25f));
    for (auto& v : up_b)   v = op::f32_to_bf16_rne(rng.uniform(-0.25f, 0.25f));
    for (auto& v : mu_b)   v = op::f32_to_bf16_rne(rng.uniform(-5.0f, 5.0f));

    auto st = make_synthetic_reentry_st(R, H, down_b, mu_b, up_b);
    op::OpticPakReentryWeights w;
    op::LoadOptions opts;
    opts.expected_rank = R;
    opts.expected_hidden_dim = H;
    auto res = op::load_reentry_from_bytes(st.data(), st.size(), w, opts, "synthetic");
    CHECK(res.ok);
    CHECK(w.loaded);
    CHECK(w.rank == R && w.hidden_dim == H);
    CHECK(w.trained_steps == 174u);
    CHECK(std::abs(w.ema_decay - 0.99) < 1e-12);
    CHECK(w.payload_bytes_bf16() == (2u * R * H + H) * 2u);

    // Fixed-point test: x == mu -> h(mu) == mu exactly.
    std::vector<float> y_mu(H, 0.0f);
    CHECK(op::apply_anchored_reentry(w, w.mu_f32.data(), y_mu.data(), 1u, 1.0f));
    float max_mu_err = 0.0f;
    for (uint32_t i = 0; i < H; ++i) {
        max_mu_err = std::max(max_mu_err, std::abs(y_mu[i] - w.mu_f32[i]));
    }
    CHECK(max_mu_err == 0.0f);

    // Rank-64 (R=8) vs explicit dense M = W_up @ W_down parity.
    constexpr size_t NTOK = 5u;
    std::vector<float> x(NTOK * H), y_rank(NTOK * H), y_dense(NTOK * H), y_inplace(NTOK * H);
    for (auto& v : x) v = rng.uniform(-10.0f, 10.0f);
    y_inplace = x;

    CHECK(op::apply_anchored_reentry(w, x.data(), y_rank.data(), NTOK, 1.0f));
    CHECK(op::apply_dense_reference(w, x.data(), y_dense.data(), NTOK));
    CHECK(op::apply_anchored_reentry(w, y_inplace.data(), y_inplace.data(), NTOK, 1.0f));

    float max_abs = 0.0f;
    float max_inplace = 0.0f;
    for (size_t i = 0; i < NTOK * H; ++i) {
        max_abs = std::max(max_abs, std::abs(y_rank[i] - y_dense[i]));
        max_inplace = std::max(max_inplace, std::abs(y_rank[i] - y_inplace[i]));
    }
    CHECK(max_abs < 1e-5f);
    CHECK(max_inplace == 0.0f);

    // Residual blend alpha = 0.0 / 0.5 / 1.0.
    std::vector<float> y_a0(NTOK * H), y_a05(NTOK * H);
    CHECK(op::apply_anchored_reentry(w, x.data(), y_a0.data(), NTOK, 0.0f));
    CHECK(op::apply_anchored_reentry(w, x.data(), y_a05.data(), NTOK, 0.5f));
    float max_blend_err = 0.0f;
    for (size_t i = 0; i < NTOK * H; ++i) {
        CHECK(y_a0[i] == x[i]);
        const float expected = 0.5f * x[i] + 0.5f * y_rank[i];
        max_blend_err = std::max(max_blend_err, std::abs(y_a05[i] - expected));
    }
    CHECK(max_blend_err < 1e-5f);

    // Non-finite input must fail cleanly.
    std::vector<float> x_nan = x;
    x_nan[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!op::apply_anchored_reentry(w, x_nan.data(), y_rank.data(), NTOK, 1.0f));
}

// ============================================================================
// Suite 4: Fail-closed rejection suite
// ============================================================================
void test_fail_closed_rejections() {
    constexpr uint32_t R = 4u;
    constexpr uint32_t H = 8u;
    op::LoadOptions opts;
    opts.expected_rank = R;
    opts.expected_hidden_dim = H;
    op::OpticPakReentryWeights w;

    // Tiny/truncated buffers.
    CHECK(!op::load_reentry_from_bytes(nullptr, 0, w, opts).ok);
    const uint8_t tiny[4] = {1, 2, 3, 4};
    CHECK(!op::load_reentry_from_bytes(tiny, sizeof(tiny), w, opts).ok);

    // Oversized header length.
    {
        uint8_t bad[16] = {};
        const uint64_t huge = op::kMaxSafetensorsHeader + 1u;
        std::memcpy(bad, &huge, 8u);
        CHECK(!op::load_reentry_from_bytes(bad, sizeof(bad), w, opts).ok);
        CHECK(!w.loaded);
    }

    // Wrong JSON.
    {
        auto b = build_safetensors_bytes("{not valid json", {});
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
    }

    // Base valid tensors.
    std::vector<uint16_t> down_b(R * H, 0x3C00u);
    std::vector<uint16_t> mu_b(H, 0x3F80u);
    std::vector<uint16_t> up_b(H * R, 0x3C00u);

    // Wrong format tag.
    {
        auto b = make_synthetic_reentry_st(R, H, down_b, mu_b, up_b, "wrong_format_v9");
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
        CHECK(!w.loaded);
    }

    // Missing format tag when required.
    {
        auto b = make_synthetic_reentry_st(R, H, down_b, mu_b, up_b, "");
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
        CHECK(!w.loaded);
    }

    // Wrong dtype (F32).
    {
        auto b = make_synthetic_reentry_st(R, H, down_b, mu_b, up_b, "opticpak_anchored_reentry_v1", "F32");
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
        CHECK(!w.loaded);
    }

    // Shape mismatch vs expected_rank.
    {
        auto b = make_synthetic_reentry_st(R, H, down_b, mu_b, up_b);
        op::LoadOptions bad_opts = opts;
        bad_opts.expected_rank = 64u;
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, bad_opts).ok);
        CHECK(!w.loaded);
    }

    // NaN in down.weight.
    {
        auto d_nan = down_b;
        d_nan[5] = 0x7FC0u;
        auto b = make_synthetic_reentry_st(R, H, d_nan, mu_b, up_b);
        auto res = op::load_reentry_from_bytes(b.data(), b.size(), w, opts);
        CHECK(!res.ok);
        CHECK(!w.loaded);
    }

    // +Inf in up.weight.
    {
        auto u_inf = up_b;
        u_inf[0] = 0x7F80u;
        auto b = make_synthetic_reentry_st(R, H, down_b, mu_b, u_inf);
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
        CHECK(!w.loaded);
    }

    // -Inf in mu.
    {
        auto m_inf = mu_b;
        m_inf[H - 1] = 0xFF80u;
        auto b = make_synthetic_reentry_st(R, H, down_b, m_inf, up_b);
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
        CHECK(!w.loaded);
    }

    // Overlapping offsets.
    {
        std::string hdr =
            "{\"__metadata__\":{\"format\":\"opticpak_anchored_reentry_v1\"},"
            "\"down.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,64]},"
            "\"mu\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[32,48]},"
            "\"up.weight\":{\"dtype\":\"BF16\",\"shape\":[8,4],\"data_offsets\":[64,128]}}";
        std::vector<uint8_t> pay(128, 0);
        auto b = build_safetensors_bytes(hdr, pay);
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
        CHECK(!w.loaded);
    }

    // Extra unexpected tensor.
    {
        std::string hdr =
            "{\"__metadata__\":{\"format\":\"opticpak_anchored_reentry_v1\"},"
            "\"down.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,64]},"
            "\"mu\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[64,80]},"
            "\"up.weight\":{\"dtype\":\"BF16\",\"shape\":[8,4],\"data_offsets\":[80,144]},"
            "\"extra\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[144,146]}}";
        std::vector<uint8_t> pay(146, 0);
        auto b = build_safetensors_bytes(hdr, pay);
        CHECK(!op::load_reentry_from_bytes(b.data(), b.size(), w, opts).ok);
        CHECK(!w.loaded);
    }
}

// ============================================================================
// Suite 5: BF16 Layer-Streaming Double-Buffer Planner
// ============================================================================
void test_stream_plan() {
    auto plan = op::build_stream_plan(
        op::kNumVitLayers,
        op::kVitLayerBytesBf16,
        op::kStreamPingPongSlots,
        op::kStreamVramCapBytes,
        true,
        op::kReentryTargetLayer);

    CHECK(plan.within_vram_cap);
    CHECK(plan.slot_buffer_bytes == 218120192ULL);  // 208.02 MiB
    CHECK(plan.slot_buffer_bytes <= (212ULL << 20));
    CHECK(plan.peak_vram_bytes == plan.slot_buffer_bytes);
    CHECK(plan.schedule.size() == 30u);
    CHECK(plan.source_layer == 30u && plan.target_layer == 22u);

    for (size_t i = 0; i < plan.schedule.size(); ++i) {
        const auto& ev = plan.schedule[i];
        CHECK(ev.layer_idx == i);
        CHECK(ev.slot == (i % 2u));
        if (i + 1u < plan.schedule.size()) {
            CHECK(ev.has_prefetch);
            CHECK(ev.prefetch_layer == i + 1u);
            CHECK((ev.prefetch_layer % 2u) != ev.slot);  // never clobber active slot
            CHECK(!ev.apply_reentry_after);
        } else {
            CHECK(!ev.has_prefetch);
            CHECK(ev.apply_reentry_after);
        }
    }

    // Over-cap rejection: 2 x 110 MiB = 220 MiB > 212 MiB.
    auto over = op::build_stream_plan(30u, 110ULL << 20, 2u, 212ULL << 20, false);
    CHECK(!over.within_vram_cap);

    // 274 -> 276 splice tensor count check.
    CHECK(op::is_valid_mmproj_tensor_count(274u));
    CHECK(op::is_valid_mmproj_tensor_count(276u));
    CHECK(!op::is_valid_mmproj_tensor_count(275u));
}

// ============================================================================
// Suite 6: Real Local Downloaded Artifacts
// ============================================================================
void test_real_artifacts() {
    const std::string base =
        "/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/companion/opticpak_c2b_756";
    const std::string ema_path = base + "/opticpak_anchored_reentry_ema_bf16.safetensors";
    const std::string raw_path = base + "/opticpak_anchored_reentry_bf16.safetensors";
    const std::string init_path = base + "/ey_gate/anchored_reentry_init.safetensors";

    if (!std::filesystem::exists(ema_path)) {
        std::fprintf(stderr, "FAIL: real artifact not found: %s\n", ema_path.c_str());
        ++g_failed;
        return;
    }

    op::OpticPakReentryWeights w;
    auto res = op::load_reentry_safetensors(ema_path, w);
    CHECK(res.ok);
    if (!res.ok) {
        std::fprintf(stderr, "  load error: %s\n", res.error.c_str());
        return;
    }
    CHECK(w.loaded);
    CHECK(w.format == "opticpak_anchored_reentry_v1");
    CHECK(w.trained_steps == 174u);
    CHECK(std::abs(w.ema_decay - 0.99) < 1e-12);
    CHECK(w.rank == 64u && w.hidden_dim == 2048u);
    CHECK(w.down_bf16.size() == 64u * 2048u);
    CHECK(w.up_bf16.size() == 2048u * 64u);
    CHECK(w.mu_bf16.size() == 2048u);

    auto l2_norm = [](const std::vector<float>& v) -> double {
        double s = 0.0;
        for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
        return std::sqrt(s);
    };
    const double d_l2 = l2_norm(w.down_f32);
    const double u_l2 = l2_norm(w.up_f32);
    const double m_l2 = l2_norm(w.mu_f32);
    CHECK(std::isfinite(d_l2) && d_l2 > 7.0 && d_l2 < 9.0);
    CHECK(std::isfinite(u_l2) && u_l2 > 1.0 && u_l2 < 2.0);
    CHECK(std::isfinite(m_l2) && m_l2 > 1000.0);

    // Fixed-point on real mu anchor.
    std::vector<float> y_mu(op::kHiddenDim, 0.0f);
    CHECK(op::apply_anchored_reentry(w, w.mu_f32.data(), y_mu.data(), 1u));
    float max_mu_err = 0.0f;
    for (size_t i = 0; i < op::kHiddenDim; ++i) {
        max_mu_err = std::max(max_mu_err, std::abs(y_mu[i] - w.mu_f32[i]));
    }
    CHECK(max_mu_err == 0.0f);

    // Non-degenerate finite output on synthetic patch token + dense parity.
    TestRng rng(1337ULL);
    std::vector<float> x(op::kHiddenDim);
    for (float& v : x) v = rng.uniform(-5.0f, 5.0f);
    std::vector<float> y_rank(op::kHiddenDim), y_dense(op::kHiddenDim);
    CHECK(op::apply_anchored_reentry(w, x.data(), y_rank.data(), 1u));
    CHECK(op::apply_dense_reference(w, x.data(), y_dense.data(), 1u));

    float max_parity = 0.0f;
    float max_delta_from_mu = 0.0f;
    for (size_t i = 0; i < op::kHiddenDim; ++i) {
        CHECK(std::isfinite(y_rank[i]));
        max_parity = std::max(max_parity, std::abs(y_rank[i] - y_dense[i]));
        max_delta_from_mu = std::max(max_delta_from_mu, std::abs(y_rank[i] - w.mu_f32[i]));
    }
    CHECK(max_parity < 1e-4f);
    CHECK(max_delta_from_mu > 1e-3f);  // genuinely non-degenerate projection

    // Also verify non-EMA checkpoint loads cleanly.
    if (std::filesystem::exists(raw_path)) {
        op::OpticPakReentryWeights w_raw;
        CHECK(op::load_reentry_safetensors(raw_path, w_raw).ok);
        CHECK(w_raw.loaded && w_raw.trained_steps == 174u);
    }

    // F32 init artifact (missing up.weight) MUST be rejected fail-closed.
    if (std::filesystem::exists(init_path)) {
        op::OpticPakReentryWeights w_init;
        auto r_init = op::load_reentry_safetensors(init_path, w_init);
        CHECK(!r_init.ok);
        CHECK(!w_init.loaded);
    }

    std::printf("REAL_EMA_STATS down_l2=%.5f up_l2=%.5f mu_l2=%.2f max_parity=%.2e max_delta_mu=%.5f\n",
                d_l2, u_l2, m_l2, max_parity, max_delta_from_mu);
}

}  // namespace

int main() {
    test_bf16_helpers();
    test_dormant_state();
    test_synthetic_roundtrip_and_parity();
    test_fail_closed_rejections();
    test_stream_plan();
    test_real_artifacts();

    std::printf("test_opticpak_reentry_cpu: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
