#include "nemochonk_w153_b_dualsink_and_oculink_alprd.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace hf::nemochonk::w153b;

// Deterministic SplitMix64 PRNG (zero <random> overhead, bit-reproducible).
struct SplitMix64 {
    uint64_t state;
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}
    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double next_u01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    float next_uniform(float lo, float hi) noexcept {
        return lo + static_cast<float>(next_u01()) * (hi - lo);
    }
    float next_normal() noexcept {
        // Box-Muller using SplitMix64.
        const double u1 = std::max(1e-12, next_u01());
        const double u2 = next_u01();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

static int g_checks = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);                 \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

// Symmetric K4 (int4 in [-7,7]) + uniform V2 (2-bit in [0..3]) with FP16 scales.
static void quantize_dequant_k4_row(const float* in, float* out, uint16_t& scale_h) noexcept {
    float max_abs = 0.0f;
    for (uint32_t c = 0u; c < kHeadDim; ++c) {
        max_abs = std::max(max_abs, std::abs(in[c]));
    }
    const float raw_scale = max_abs > 1e-12f ? (max_abs / 7.0f) : 1.0f;
    scale_h = f32_to_f16_bits(raw_scale);
    const float scale = std::max(1e-12f, f16_bits_to_f32(scale_h));
    const float inv_s = 1.0f / scale;
    for (uint32_t c = 0u; c < kHeadDim; ++c) {
        const float q = std::clamp(std::round(in[c] * inv_s), -7.0f, 7.0f);
        out[c] = q * scale;
    }
}

static void quantize_dequant_v2_row(const float* in, float* out, uint16_t& scale_h, uint16_t& zp_h) noexcept {
    float vmin = in[0];
    float vmax = in[0];
    for (uint32_t c = 1u; c < kHeadDim; ++c) {
        vmin = std::min(vmin, in[c]);
        vmax = std::max(vmax, in[c]);
    }
    const float raw_scale = (vmax - vmin) > 1e-12f ? ((vmax - vmin) / 3.0f) : 1.0f;
    scale_h = f32_to_f16_bits(raw_scale);
    zp_h    = f32_to_f16_bits(vmin);
    const float scale = std::max(1e-12f, f16_bits_to_f32(scale_h));
    const float zp    = f16_bits_to_f32(zp_h);
    const float inv_s = 1.0f / scale;
    for (uint32_t c = 0u; c < kHeadDim; ++c) {
        const float q = std::clamp(std::round((in[c] - zp) * inv_s), 0.0f, 3.0f);
        out[c] = zp + q * scale;
    }
}

static double snr_db(const std::vector<float>& ref, const std::vector<float>& test) noexcept {
    double sig = 0.0;
    double err = 0.0;
    for (size_t i = 0u; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double d = static_cast<double>(test[i]) - r;
        sig += r * r;
        err += d * d;
    }
    if (err <= 1e-30) return 120.0;
    return 10.0 * std::log10(sig / err);
}

static int test_abi_and_budgets() {
    CHECK(sizeof(AppendChunkHdr) == 64u);
    CHECK(alignof(AppendChunkHdr) == 64u);
    CHECK(sizeof(SinkLayerTracker) == 1024u);
    CHECK(sizeof(DualSinkFp16AnchorBank<4u>)  ==  80u * 1024u);
    CHECK(sizeof(DualSinkFp16AnchorBank<8u>)  == 112u * 1024u);
    CHECK(sizeof(DualSinkFp16AnchorBank<12u>) == 144u * 1024u);
    CHECK(dual_sink_budget_bytes(4u)  <=  80u * 1024u);
    CHECK(dual_sink_budget_bytes(8u)  <= 112u * 1024u);
    CHECK(dual_sink_budget_bytes(12u) <= 144u * 1024u);

    // Match pro7_ipc_protocol.hpp wire example: n=4096, 1L = 1,278,528 B, 8L = 10,228,224 B.
    const uint64_t one_layer = append_payload_bytes(4096u, 0u, false);
    CHECK(one_layer == 1278528ull);
    CHECK(one_layer * kDsaLayers == 10228224ull);

    std::printf("[PASS] ABI & byte budgets: K4=%zu B, K8=%zu B, K12=%zu B, chunk4096=%llu B/L\n",
                sizeof(DualSinkFp16AnchorBank<4u>),
                sizeof(DualSinkFp16AnchorBank<8u>),
                sizeof(DualSinkFp16AnchorBank<12u>),
                static_cast<unsigned long long>(one_layer));
    return 0;
}

static int test_f16_converter_exhaustive() {
    // Every single binary16 bit pattern roundtrips bit-exact (non-NaN) or stays NaN.
    for (uint32_t h = 0u; h <= 0xFFFFu; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const float f = f16_bits_to_f32(bits);
        const uint16_t back = f32_to_f16_bits(f);
        const uint16_t exp = (bits >> 10) & 0x1Fu;
        const uint16_t mant = bits & 0x03FFu;
        if (exp == 31u && mant != 0u) {
            CHECK(((back >> 10) & 0x1Fu) == 31u && (back & 0x03FFu) != 0u);
            CHECK((back & 0x8000u) == (bits & 0x8000u));
        } else {
            CHECK(back == bits);
        }
    }
    // Overflow & underflow edge cases.
    CHECK(f32_to_f16_bits(1.0e20f) == 0x7C00u);
    CHECK(f32_to_f16_bits(-1.0e20f) == 0xFC00u);
    CHECK(f32_to_f16_bits(1.0e-12f) == 0x0000u);
    CHECK(f32_to_f16_bits(-1.0e-12f) == 0x8000u);
    CHECK(f32_to_f16_bits(std::numeric_limits<float>::quiet_NaN()) != 0u);
    std::printf("[PASS] IEEE-754 f32<->f16 converter exhaustive 65,536-pattern check\n");
    return 0;
}

static int test_settings_registry_flags() {
    const auto* f_en   = hf::settings::find_spec("NEFON_DSA_DUAL_SINK_FP16_ANCHORS");
    const auto* f_k    = hf::settings::find_spec("NEFON_DSA_DUAL_SINK_K_DYNAMIC");
    const auto* f_alp  = hf::settings::find_spec("NEFON_PRO7_OCULINK_ALPRD_SCALES");
    const auto* f_coal = hf::settings::find_spec("NEFON_PRO7_OCULINK_COALESCE_MSTEP");
    CHECK(f_en != nullptr && f_en->type == hf::settings::Type::Bool);
    CHECK(std::strcmp(f_en->default_value, "0") == 0);
    CHECK(f_k != nullptr && f_k->type == hf::settings::Type::Int);
    CHECK(std::strcmp(f_k->default_value, "8") == 0);
    CHECK(f_k->has_range && f_k->min_value == 0.0 && f_k->max_value == 12.0);
    CHECK(f_alp != nullptr && f_alp->type == hf::settings::Type::Bool);
    CHECK(std::strcmp(f_alp->default_value, "0") == 0);
    CHECK(f_coal != nullptr && f_coal->type == hf::settings::Type::Bool);
    CHECK(std::strcmp(f_coal->default_value, "0") == 0);
    std::printf("[PASS] settings_registry.hpp: 4 opt-in W153-B flags verified\n");
    return 0;
}

static int test_dualsink_heap_and_ruiz() {
    SplitMix64 rng(0x51A7C0DE2027ull);
    auto bank = std::make_unique<DualSinkFp16AnchorBank<8u>>();
    bank->reset(8u, kRecentWindow);

    std::array<float, kHeadDim> k{};
    std::array<float, kHeadDim> v{};
    for (uint32_t s = 0u; s < kBosSinks; ++s) {
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            k[c] = rng.next_normal();
            v[c] = rng.next_normal();
        }
        CHECK(bank->set_bos_anchor(0u, s, s, k, v));
    }

    // BOS [0..3] and recent window [L-128, L) must be rejected by dynamic tracker.
    const uint32_t seq_len = 16384u;
    CHECK(!bank->observe_token(0u, 2u, 999.0f, seq_len, k, v));
    CHECK(!bank->observe_token(0u, seq_len - 10u, 999.0f, seq_len, k, v));
    CHECK(!bank->observe_token(0u, 500u, std::numeric_limits<float>::quiet_NaN(), seq_len, k, v));
    CHECK(!bank->observe_token(0u, 500u, -1.0f, seq_len, k, v));

    // Feed 500 candidate tokens including 8 known heavy hitters outside BOS/recent.
    std::array<uint32_t, 8u> top_pos{1024u, 2048u, 3333u, 4567u, 6000u, 8192u, 11111u, 14000u};
    for (uint32_t i = 0u; i < 500u; ++i) {
        const uint32_t pos = 200u + i * 25u;
        const float mass = 0.01f + rng.next_uniform(0.0f, 0.25f);
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            k[c] = rng.next_normal();
            v[c] = rng.next_normal();
        }
        bank->observe_token(0u, pos, mass, seq_len, k, v);
        CHECK(bank->verify_heap_invariant(0u));
    }
    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            k[c] = 10.0f + static_cast<float>(idx);
            v[c] = -5.0f - static_cast<float>(idx);
        }
        CHECK(bank->observe_token(0u, top_pos[idx], 5.0f + static_cast<float>(idx), seq_len, k, v));
        CHECK(bank->verify_heap_invariant(0u));
    }
    CHECK(bank->tracker(0u).active_count == 8u);
    CHECK(bank->tracker(0u).evictions > 0u);
    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        CHECK(bank->is_anchored(0u, top_pos[idx]));
        std::array<float, kHeadDim> lk{}, lv{};
        CHECK(bank->load_anchor_f32(0u, top_pos[idx], lk, lv));
        CHECK(std::abs(lk[0] - (10.0f + static_cast<float>(idx))) < 1e-2f);
    }

    // Ruiz diagonal equalization dot-product invariance & dynamic range reduction.
    constexpr size_t n_cal = 256u;
    std::vector<float> cal_k(n_cal * kHeadDim);
    for (size_t r = 0u; r < n_cal; ++r) {
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            float val = rng.next_normal() * 0.5f;
            if (c == 3u || c == 77u || c == 199u) val *= 80.0f; // extreme channel outliers
            cal_k[r * kHeadDim + c] = val;
        }
    }
    const RuizStats rst = bank->fit_ruiz_from_keys(0u, cal_k, n_cal);
    std::printf("  [diag] Ruiz: before=%.3f after=%.3f ratio=%.3f max_log2=%d iters=%d\n",
                static_cast<double>(rst.dynamic_range_before),
                static_cast<double>(rst.dynamic_range_after),
                static_cast<double>(rst.dynamic_range_after / std::max(1e-6f, rst.dynamic_range_before)),
                rst.max_abs_log2, rst.iters_run);
    CHECK(rst.max_abs_log2 <= kRuizMaxLog2);
    CHECK(rst.dynamic_range_after < rst.dynamic_range_before * 0.35f);

    std::array<float, kHeadDim> q{}, q_eq{}, k_orig{}, k_eq{};
    double dot_orig = 0.0;
    double dot_eq   = 0.0;
    for (uint32_t c = 0u; c < kHeadDim; ++c) {
        q[c]      = rng.next_normal();
        q_eq[c]   = q[c];
        k_orig[c] = cal_k[c];
        k_eq[c]   = cal_k[c];
    }
    bank->equalize_query_inplace(0u, q_eq);
    bank->equalize_key_inplace(0u, k_eq);
    for (uint32_t c = 0u; c < kHeadDim; ++c) {
        dot_orig += static_cast<double>(q[c]) * static_cast<double>(k_orig[c]);
        dot_eq   += static_cast<double>(q_eq[c]) * static_cast<double>(k_eq[c]);
    }
    const double rel_err = std::abs(dot_orig - dot_eq) / std::max(1e-12, std::abs(dot_orig));
    CHECK(rel_err < 1e-6);

    std::printf("[PASS] Dynamic min-heap & Ruiz equalization: range %.2f->%.2f, max_log2=%d, dot_rel_err=%.2e\n",
                static_cast<double>(rst.dynamic_range_before),
                static_cast<double>(rst.dynamic_range_after),
                rst.max_abs_log2,
                rel_err);
    return 0;
}

static constexpr float c_sign(uint32_t x) noexcept {
    return (x & 1u) ? -1.0f : 1.0f;
}

// Numerical Proof Test at L = 16,384: K4V2-only vs K4V2 + 4 BOS + K8/K12 Dual-Sink Ruiz FP16-Anchors.
template <size_t KDynamic>
static int run_dualsink_needle_eval(uint32_t n_secondary_sinks,
                                    double min_snr_lift_db,
                                    double& out_plain_snr,
                                    double& out_dual_snr,
                                    int& out_needle_plain,
                                    int& out_needle_dual,
                                    uint32_t& out_tracked_sinks) {
    constexpr uint32_t L = 16384u;
    constexpr uint32_t n_queries = 8u;
    constexpr uint32_t n_outlier_ch = 4u;
    const std::array<uint32_t, n_outlier_ch> outlier_ch{5u, 42u, 131u, 223u};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    SplitMix64 rng(0x16384BEEF000ull + n_secondary_sinks);
    std::vector<float> K(size_t{L} * kHeadDim);
    std::vector<float> V(size_t{L} * kHeadDim);

    // Base haystack with 15x K-channel outliers (classic NoPE-DSA heavy-tail channels).
    for (uint32_t r = 0u; r < L; ++r) {
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            K[size_t{r} * kHeadDim + c] = rng.next_normal() * 0.6f;
            V[size_t{r} * kHeadDim + c] = rng.next_normal() * 0.35f;
        }
        for (uint32_t ch : outlier_ch) {
            K[size_t{r} * kHeadDim + ch] *= 20.0f;
        }
    }

    // 4 static BOS sinks with 100x spikes on K and V.
    std::vector<uint8_t> is_sink_row(L, 0u);
    for (uint32_t s = 0u; s < kBosSinks; ++s) {
        is_sink_row[s] = 1u;
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            K[size_t{s} * kHeadDim + c] = rng.next_normal() * 1.4f;
            V[size_t{s} * kHeadDim + c] = rng.next_normal() * 35.0f; // 100x V outlier spike
        }
        for (uint32_t ch : outlier_ch) {
            K[size_t{s} * kHeadDim + ch] = (c_sign(s + ch) * 60.0f);
        }
    }

    // Secondary dynamic sinks outside BOS [0..3] and recent [L-128, L).
    std::vector<uint32_t> sec_pos(n_secondary_sinks);
    for (uint32_t s = 0u; s < n_secondary_sinks; ++s) {
        const uint32_t pos = 512u + s * ((L - 1024u) / std::max(1u, n_secondary_sinks));
        sec_pos[s] = pos;
        is_sink_row[pos] = 1u;
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            K[size_t{pos} * kHeadDim + c] = rng.next_normal() * 1.3f;
            V[size_t{pos} * kHeadDim + c] = rng.next_normal() * 35.0f; // 100x V outlier spike
        }
        for (uint32_t ch : outlier_ch) {
            K[size_t{pos} * kHeadDim + ch] = (c_sign(s + 3u + ch) * 60.0f);
        }
    }

    // Plant 8 distinct deep-context needles (non-outlier unit-ish signatures).
    std::vector<uint32_t> needle_pos(n_queries);
    std::vector<std::array<float, kHeadDim>> needle_key(n_queries);
    for (uint32_t qi = 0u; qi < n_queries; ++qi) {
        uint32_t pos = 4096u + qi * 1280u + 17u;
        while (is_sink_row[pos]) ++pos;
        needle_pos[qi] = pos;
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            needle_key[qi][c] = rng.next_normal() * 0.55f;
        }
        // Keep needle free of outlier channels so K4 dynamic range distortion hurts plain K4V2 severely.
        for (uint32_t ch : outlier_ch) {
            needle_key[qi][ch] = 0.0f;
        }
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            K[size_t{pos} * kHeadDim + c] = needle_key[qi][c];
            V[size_t{pos} * kHeadDim + c] = (c == (qi * 17u) % kHeadDim) ? 6.0f : rng.next_normal() * 0.25f;
        }
        // Inject 20x outlier channel on needle row too so plain K4 crushes non-outlier needle signal!
        for (uint32_t ch : outlier_ch) {
            K[size_t{pos} * kHeadDim + ch] = 18.0f * (qi & 1u ? -1.0f : 1.0f);
        }
    }

    // Fit Ruiz diagonal equalization on first 256 non-sink calibration rows.
    auto bank = std::make_unique<DualSinkFp16AnchorBank<KDynamic>>();
    bank->reset(static_cast<uint32_t>(KDynamic), kRecentWindow);
    std::vector<float> cal(256u * kHeadDim);
    for (uint32_t r = 0u; r < 256u; ++r) {
        std::memcpy(cal.data() + size_t{r} * kHeadDim,
                    K.data() + size_t{r + 16u} * kHeadDim,
                    kHeadDim * sizeof(float));
    }
    const RuizStats rst = bank->fit_ruiz_from_keys(0u, cal, 256u);
    CHECK(rst.max_abs_log2 <= kRuizMaxLog2);

    // Populate 4 BOS anchors and feed secondary sinks into the online tracker.
    for (uint32_t s = 0u; s < kBosSinks; ++s) {
        CHECK(bank->set_bos_anchor(0u, s, s,
                                   std::span<const float>(K.data() + size_t{s} * kHeadDim, kHeadDim),
                                   std::span<const float>(V.data() + size_t{s} * kHeadDim, kHeadDim)));
    }
    for (uint32_t s = 0u; s < n_secondary_sinks; ++s) {
        const uint32_t pos = sec_pos[s];
        const float mass = 4.0f + 0.1f * static_cast<float>(s);
        bank->observe_token(0u, pos, mass, L,
                            std::span<const float>(K.data() + size_t{pos} * kHeadDim, kHeadDim),
                            std::span<const float>(V.data() + size_t{pos} * kHeadDim, kHeadDim));
    }
    CHECK(bank->verify_heap_invariant(0u));
    out_tracked_sinks = 0u;
    for (uint32_t s = 0u; s < n_secondary_sinks; ++s) {
        if (bank->is_anchored(0u, sec_pos[s])) ++out_tracked_sinks;
    }

    // Pre-quantize plain K4V2 rows and Ruiz-equalized K4V2 rows (for non-anchored tokens).
    std::vector<float> K_plain(size_t{L} * kHeadDim);
    std::vector<float> V_plain(size_t{L} * kHeadDim);
    std::vector<float> K_ruiz(size_t{L} * kHeadDim);
    std::vector<float> V_ruiz(size_t{L} * kHeadDim);
    std::array<float, kHeadDim> tmp_k{};
    uint16_t dummy_s = 0u, dummy_z = 0u;

    for (uint32_t r = 0u; r < L; ++r) {
        const float* k_src = K.data() + size_t{r} * kHeadDim;
        const float* v_src = V.data() + size_t{r} * kHeadDim;
        quantize_dequant_k4_row(k_src, K_plain.data() + size_t{r} * kHeadDim, dummy_s);
        quantize_dequant_v2_row(v_src, V_plain.data() + size_t{r} * kHeadDim, dummy_s, dummy_z);

        std::memcpy(tmp_k.data(), k_src, kHeadDim * sizeof(float));
        bank->equalize_key_inplace(0u, tmp_k);
        quantize_dequant_k4_row(tmp_k.data(), K_ruiz.data() + size_t{r} * kHeadDim, dummy_s);
        // Same V2 quantization on non-anchored rows (zero extra bytes in K4V2 row!).
        std::memcpy(V_ruiz.data() + size_t{r} * kHeadDim,
                    V_plain.data() + size_t{r} * kHeadDim,
                    kHeadDim * sizeof(float));
    }

    double sum_plain_snr = 0.0;
    double sum_dual_snr  = 0.0;
    out_needle_plain = 0;
    out_needle_dual  = 0;

    std::vector<float> out_ref(kHeadDim), out_plain(kHeadDim), out_dual(kHeadDim);
    std::array<float, kHeadDim> q{}, q_eq{};

    for (uint32_t qi = 0u; qi < n_queries; ++qi) {
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            q[c] = needle_key[qi][c] * 1.45f; // targets planted needle signature
            q_eq[c] = q[c];
        }
        // Give query strong affinity to BOS & secondary sink key directions (real heavy-hitter behavior).
        for (uint32_t ch : outlier_ch) {
            q[ch] = 0.0f;
            q_eq[ch] = 0.0f;
        }
        // Add small overlap with one sink's non-outlier components so sinks receive real attention mass.
        const uint32_t active_sink = sec_pos[qi % n_secondary_sinks];
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            if (c != 5u && c != 42u && c != 131u && c != 223u) {
                q[c] += 0.35f * K[size_t{active_sink} * kHeadDim + c];
                q_eq[c] = q[c];
            }
        }
        bank->equalize_query_inplace(0u, q_eq);

        // Online softmax helper over all L rows.
        auto eval_attn = [&](const std::vector<float>& K_mat,
                             const std::vector<float>& V_mat,
                             const std::array<float, kHeadDim>& qv,
                             bool use_anchor_bank,
                             std::vector<float>& out,
                             uint32_t& best_non_sink_pos) noexcept {
            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            std::fill(out.begin(), out.end(), 0.0f);
            float best_non_sink_logit = -std::numeric_limits<float>::infinity();
            best_non_sink_pos = 0u;

            if (use_anchor_bank) {
                bank->accumulate_anchors_online_softmax(0u, q, inv_sqrt_d, m, l, out);
            }

            for (uint32_t r = 0u; r < L; ++r) {
                if (use_anchor_bank && bank->is_anchored(0u, r)) {
                    continue; // already accumulated in exact FP16!
                }
                const float* kr = K_mat.data() + size_t{r} * kHeadDim;
                const float* vr = V_mat.data() + size_t{r} * kHeadDim;
                double dot = 0.0;
                for (uint32_t c = 0u; c < kHeadDim; ++c) {
                    dot += static_cast<double>(qv[c]) * static_cast<double>(kr[c]);
                }
                const float logit = static_cast<float>(dot * static_cast<double>(inv_sqrt_d));
                if (!is_sink_row[r] && logit > best_non_sink_logit) {
                    best_non_sink_logit = logit;
                    best_non_sink_pos = r;
                }
                const float new_m = std::max(m, logit);
                const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - new_m);
                const float p = std::exp(logit - new_m);
                l = l * alpha + p;
                for (uint32_t c = 0u; c < kHeadDim; ++c) {
                    out[c] = out[c] * alpha + p * vr[c];
                }
                m = new_m;
            }
            const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
            for (uint32_t c = 0u; c < kHeadDim; ++c) {
                out[c] *= inv_l;
            }
        };

        uint32_t top_ref = 0u, top_plain = 0u, top_dual = 0u;
        eval_attn(K, V, q, false, out_ref, top_ref);
        CHECK(top_ref == needle_pos[qi]);
        eval_attn(K_plain, V_plain, q, false, out_plain, top_plain);
        eval_attn(K_ruiz, V_ruiz, q_eq, true, out_dual, top_dual);

        if (top_plain == needle_pos[qi]) ++out_needle_plain;
        if (top_dual  == needle_pos[qi]) ++out_needle_dual;
        sum_plain_snr += snr_db(out_ref, out_plain);
        sum_dual_snr  += snr_db(out_ref, out_dual);
    }

    out_plain_snr = sum_plain_snr / static_cast<double>(n_queries);
    out_dual_snr  = sum_dual_snr  / static_cast<double>(n_queries);
    std::printf("  [diag] L=16384 K=%zu S=%u: plain=%.2f dB (n@1=%d/8) dual=%.2f dB (n@1=%d/8) lift=%.2f dB tracked=%u/%u\n",
                KDynamic, n_secondary_sinks, out_plain_snr, out_needle_plain,
                out_dual_snr, out_needle_dual, out_dual_snr - out_plain_snr,
                out_tracked_sinks, n_secondary_sinks);
    CHECK((out_dual_snr - out_plain_snr) >= min_snr_lift_db);
    CHECK(out_needle_dual == static_cast<int>(n_queries));
    return 0;
}

static int test_dualsink_l16384_numerical_proof() {
    double plain_k8 = 0.0, dual_k8 = 0.0;
    int np_k8 = 0, nd_k8 = 0;
    uint32_t tracked_k8 = 0u;
    CHECK(run_dualsink_needle_eval<8u>(8u, 25.0, plain_k8, dual_k8, np_k8, nd_k8, tracked_k8) == 0);
    CHECK(tracked_k8 == 8u);
    std::printf("[PASS] L=16384 Dual-Sink K8 (112 KiB): plain=%.2f dB (n@1=%d/8) -> dual=%.2f dB (+%.2f dB, n@1=%d/8)\n",
                plain_k8, np_k8, dual_k8, dual_k8 - plain_k8, nd_k8);

    double plain_k12 = 0.0, dual_k12 = 0.0;
    int np_k12 = 0, nd_k12 = 0;
    uint32_t tracked_k12 = 0u;
    CHECK(run_dualsink_needle_eval<12u>(12u, 25.0, plain_k12, dual_k12, np_k12, nd_k12, tracked_k12) == 0);
    CHECK(tracked_k12 == 12u);
    std::printf("[PASS] L=16384 Dual-Sink K12 burst (144 KiB): plain=%.2f dB (n@1=%d/8) -> dual=%.2f dB (+%.2f dB, n@1=%d/8)\n",
                plain_k12, np_k12, dual_k12, dual_k12 - plain_k12, nd_k12);

    // K8 under 12-sink burst drops 4 secondary sinks (demonstrating why K12 headroom matters!).
    double plain_k8b = 0.0, dual_k8b = 0.0;
    int np_k8b = 0, nd_k8b = 0;
    uint32_t tracked_k8b = 0u;
    CHECK(run_dualsink_needle_eval<8u>(12u, -5.0, plain_k8b, dual_k8b, np_k8b, nd_k8b, tracked_k8b) == 0);
    CHECK(tracked_k8b == 8u);
    CHECK(dual_k12 > dual_k8b + 10.0);
    std::printf("[PASS] 12-sink burst comparison: K8=%.2f dB (8/12 tracked) vs K12=%.2f dB (12/12 tracked, +%.2f dB)\n",
                dual_k8b, dual_k12, dual_k12 - dual_k8b);
    return 0;
}

static int test_alprd_codec_0ulp_and_throughput() {
    std::vector<uint8_t> enc;
    std::vector<uint16_t> dec;

    // 1. Exhaustive all 65,536 uint16_t bit patterns (normal, subnormal, +/-0, +/-Inf, qNaN, sNaN).
    std::vector<uint16_t> all_bits(65536u);
    for (uint32_t i = 0u; i < 65536u; ++i) all_bits[i] = static_cast<uint16_t>(i);
    const AlpRdEncodeStats st_all = OcuLinkAlpRdCodec::encode(all_bits, enc);
    CHECK(OcuLinkAlpRdCodec::decode(enc, dec));
    CHECK(dec.size() == all_bits.size());
    CHECK(std::memcmp(dec.data(), all_bits.data(), all_bits.size() * 2u) == 0);
    CHECK(st_all.mode == OcuLinkAlpRdCodec::kModeRaw); // zero bloat fallback!

    // 2. Explicit edge-case IEEE-754 special stream repeated with clustering.
    std::vector<uint16_t> specials{
        0x0000u, 0x8000u, // +0.0, -0.0
        0x0001u, 0x8001u, 0x03FFu, 0x83FFu, // subnormals
        0x7C00u, 0xFC00u, // +Inf, -Inf
        0x7E00u, 0xFE00u, 0x7C01u, 0x7FFFu, 0xFFFFu // qNaN & sNaN payloads
    };
    const size_t base_sz = specials.size();
    for (size_t i = 0u; i < 4096u - base_sz; ++i) {
        specials.push_back(f32_to_f16_bits(0.125f + static_cast<float>(i % 64u) * 0.002f));
    }
    const AlpRdEncodeStats st_sp = OcuLinkAlpRdCodec::encode(specials, enc);
    CHECK(OcuLinkAlpRdCodec::decode(enc, dec));
    CHECK(std::memcmp(dec.data(), specials.data(), specials.size() * 2u) == 0);
    CHECK(st_sp.compression_ratio > 1.35);

    // 3. Adversarial random FP16 noise -> RAW fallback, 0% payload bloat, 0-ULP exact.
    SplitMix64 rng(0xA19AD2027ull);
    std::vector<uint16_t> noise(4096u);
    for (size_t i = 0u; i < noise.size(); ++i) {
        noise[i] = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
    }
    const AlpRdEncodeStats st_noise = OcuLinkAlpRdCodec::encode(noise, enc);
    CHECK(st_noise.mode == OcuLinkAlpRdCodec::kModeRaw);
    CHECK(st_noise.encoded_bytes == sizeof(AlpRdHeader) + noise.size() * 2u);
    CHECK(OcuLinkAlpRdCodec::decode(enc, dec));
    CHECK(std::memcmp(dec.data(), noise.data(), noise.size() * 2u) == 0);

    // 4. Realistic K4V2 EDEN log-clustered FP16 scales across 8 layers x 4096 rows = 32,768 scales.
    constexpr size_t n_scales = size_t{kDsaLayers} * 4096u;
    std::vector<uint16_t> kv_scales(n_scales);
    std::vector<uint16_t> sink_scales(n_scales);
    for (size_t l = 0u; l < kDsaLayers; ++l) {
        const float layer_base = 0.04f * static_cast<float>(1u << (l % 4u));
        for (size_t r = 0u; r < 4096u; ++r) {
            const float jitter = std::exp(rng.next_normal() * 0.14f);
            float val = layer_base * jitter;
            if ((r & 511u) == 0u) val *= 8.0f; // rare outlier exception!
            kv_scales[l * 4096u + r] = f32_to_f16_bits(val);
            sink_scales[l * 4096u + r] = f32_to_f16_bits(2.0f + rng.next_uniform(0.0f, 0.05f));
        }
    }
    const AlpRdEncodeStats st_kv = OcuLinkAlpRdCodec::encode(kv_scales, enc);
    CHECK(OcuLinkAlpRdCodec::decode(enc, dec));
    CHECK(std::memcmp(dec.data(), kv_scales.data(), kv_scales.size() * 2u) == 0);
    std::printf("  [diag] ALP_RD kv_mixed=%.3fx (mode=%u lb=%u cb=%u exc=%u) sp=%.3fx\n",
                st_kv.compression_ratio, st_kv.mode, st_kv.left_bits, st_kv.code_bits, st_kv.exc_count,
                st_sp.compression_ratio);
    CHECK(st_kv.mode == OcuLinkAlpRdCodec::kModeAlpRd);
    CHECK(st_kv.compression_ratio > 1.25);

    // Per-layer 4096-row K4V2 chunks (exact kMaxAppendChunkTokens unit in pro7_ipc_protocol.hpp).
    size_t kv_per_layer_enc = 0u;
    size_t kv_per_layer_raw = 0u;
    for (size_t l = 0u; l < kDsaLayers; ++l) {
        std::span<const uint16_t> slice(kv_scales.data() + l * 4096u, 4096u);
        const AlpRdEncodeStats st_l = OcuLinkAlpRdCodec::encode(slice, enc);
        CHECK(OcuLinkAlpRdCodec::decode(enc, dec));
        CHECK(std::memcmp(dec.data(), slice.data(), slice.size() * 2u) == 0);
        kv_per_layer_enc += st_l.encoded_bytes;
        kv_per_layer_raw += st_l.raw_bytes;
    }
    const double kv_layer_ratio = static_cast<double>(kv_per_layer_raw) /
                                  static_cast<double>(std::max<size_t>(1u, kv_per_layer_enc));
    std::printf("  [diag] ALP_RD kv_per_layer(8x4096)=%.3fx (%zu -> %zu B)\n",
                kv_layer_ratio, kv_per_layer_raw, kv_per_layer_enc);
    CHECK(kv_layer_ratio > 1.45);

    const AlpRdEncodeStats st_sink = OcuLinkAlpRdCodec::encode(sink_scales, enc);
    CHECK(OcuLinkAlpRdCodec::decode(enc, dec));
    CHECK(std::memcmp(dec.data(), sink_scales.data(), sink_scales.size() * 2u) == 0);
    std::printf("  [diag] ALP_RD sink=%.3fx (mode=%u lb=%u cb=%u exc=%u)\n",
                st_sink.compression_ratio, st_sink.mode, st_sink.left_bits, st_sink.code_bits, st_sink.exc_count);
    CHECK(st_sink.mode == OcuLinkAlpRdCodec::kModeAlpRd);
    CHECK(st_sink.compression_ratio > 1.80);

    // 5. Fail-closed malformed buffer checks.
    std::vector<uint8_t> bad = enc;
    bad[0] ^= 0xFFu;
    CHECK(!OcuLinkAlpRdCodec::decode(bad, dec));
    CHECK(!OcuLinkAlpRdCodec::decode(std::span<const uint8_t>(enc.data(), 4u), dec));
    bad = enc;
    bad.pop_back();
    CHECK(!OcuLinkAlpRdCodec::decode(bad, dec));

    // 6. Throughput benchmark (encode + decode on 32,768 realistic KV scales).
    OcuLinkAlpRdCodec::encode(kv_scales, enc);
    constexpr int iters = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        OcuLinkAlpRdCodec::encode(kv_scales, enc);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        const bool ok = OcuLinkAlpRdCodec::decode(enc, dec);
        CHECK(ok);
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double total_scales = static_cast<double>(n_scales) * static_cast<double>(iters);
    const double enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double enc_mps = total_scales / (enc_ms * 1e3);
    const double dec_mps = total_scales / (dec_ms * 1e3);

    std::printf("[PASS] ALP_RD 0-ULP codec: kv=%.3fx (lb=%u,cb=%u,exc=%u), sink=%.3fx (lb=%u,cb=%u), "
                "enc=%.1fM/s, dec=%.1fM/s\n",
                st_kv.compression_ratio, st_kv.left_bits, st_kv.code_bits, st_kv.exc_count,
                st_sink.compression_ratio, st_sink.left_bits, st_sink.code_bits,
                enc_mps, dec_mps);
    return 0;
}

static int test_mstep_append_coalescer() {
    // Prepare realistic FP16 scale stream to measure real ALP_RD byte savings (0% fake constants).
    SplitMix64 rng(0xC0A1E5CE2027ull);
    constexpr size_t n_scales = 8u * 4096u;
    std::vector<uint16_t> scales(n_scales);
    for (size_t i = 0u; i < n_scales; ++i) {
        const float base = 0.08f * static_cast<float>(1u << ((i / 4096u) % 4u));
        scales[i] = f32_to_f16_bits(base * std::exp(rng.next_normal() * 0.12f));
    }

    // Measure real per-layer ALP_RD savings on realistic K4V2 FP16 scale blocks (24 FP16 scales = 48 B/tok/L).
    std::vector<uint8_t> enc_tmp;
    size_t total_raw_s = 0u, total_enc_s = 0u;
    for (uint32_t l = 0u; l < kDsaLayers; ++l) {
        std::span<const uint16_t> slice(scales.data() + size_t{l} * 4096u, 4096u);
        const AlpRdEncodeStats st_l = OcuLinkAlpRdCodec::encode(slice, enc_tmp);
        total_raw_s += st_l.raw_bytes;
        total_enc_s += st_l.encoded_bytes;
    }
    const double measured_alprd_ratio = static_cast<double>(total_raw_s) /
                                        static_cast<double>(std::max<size_t>(1u, total_enc_s));
    CHECK(measured_alprd_ratio > 1.45);
    // K4V2 row holds 48 B of scales/pad + IdxI4 holds 8 B of FP16 scales = 56 B/tok/L scale budget.
    // Convert measured ALP_RD ratio to exact integer bytes saved per (token, layer).
    const uint64_t saved_per_tok_layer = static_cast<uint64_t>(
        std::floor(56.0 * (1.0 - 1.0 / measured_alprd_ratio)));

    auto run_trace = [&](uint32_t batch_size, uint32_t m_draft, uint32_t n_steps,
                         bool high_accept, double min_fp16_cut) -> int {
        MstepAppendCoalescer coal(kMaxAppendChunkTokens, kDsaLayers);
        uint64_t expected_committed = 0u;
        uint32_t pos = 0u;
        for (uint32_t s = 0u; s < n_steps; ++s) {
            // high_accept: ~75% committed (avg 3.0/4); normal: ~56.25% committed (avg 2.25/4, H258A regime).
            uint32_t n_acc = 0u;
            if (high_accept) {
                n_acc = (s % 4u == 0u) ? (m_draft - 1u)
                      : (s % 4u == 1u) ? (m_draft / 2u)
                      : (s % 4u == 2u) ? (m_draft / 2u - (m_draft > 2u ? 1u : 0u))
                                       : (m_draft - 2u);
            } else {
                // Pattern n_acc = {0, 1, 2, 2} -> committed = {1, 2, 3, 3} -> avg 2.25 / 4.
                n_acc = (s % 4u == 0u) ? 0u : (s % 4u == 1u) ? 1u : 2u;
            }
            CommittedStepRecord rec{};
            rec.batch_size = batch_size;
            rec.m_drafted  = m_draft;
            rec.n_accepted = std::min(n_acc, m_draft - 1u);
            rec.base_pos   = pos;
            coal.record_committed_step(rec, saved_per_tok_layer);
            expected_committed += uint64_t{batch_size} * uint64_t{rec.n_accepted + 1u};
            pos += rec.n_accepted + 1u;
        }
        coal.flush();

        const auto& st = coal.stats();
        CHECK(st.committed_tokens_total == expected_committed);
        CHECK(st.speculative_dropped > 0u);
        CHECK(st.truncate_rpcs_eliminated > 0u);

        uint64_t emitted_tok = 0u;
        for (const auto& ch : coal.flushed_chunks()) {
            CHECK(ch.n_tokens > 0u && ch.n_tokens <= kMaxAppendChunkTokens);
            CHECK(ch.hdr.n_tok == ch.n_tokens);
            CHECK(ch.hdr.n_skv == 0u);
            CHECK(ch.layer_count == kDsaLayers);
            CHECK(ch.wire_bytes == kDsaLayers * append_payload_bytes(ch.n_tokens, 0u, false));
            for (uint32_t p : ch.hdr.pad) CHECK(p == 0u);
            emitted_tok += ch.n_tokens;
        }
        CHECK(emitted_tok == expected_committed);

        const double fp16_cut = st.wire_reduction_vs_fp16_naive();
        const double k4v2_cut = st.wire_reduction_vs_k4v2_naive();
        const double rpc_cut  = st.rpc_reduction_vs_naive();
        std::printf("  [diag] Coalescer B=%u M=%u (%s): fp16_cut=%.2fx k4v2_cut=%.2fx rpc_cut=%.1fx alprd=%.3fx saved=%lluB/tok/L\n",
                    batch_size, m_draft, high_accept ? "75%" : "56%", fp16_cut, k4v2_cut, rpc_cut,
                    measured_alprd_ratio, static_cast<unsigned long long>(saved_per_tok_layer));
        CHECK(fp16_cut >= min_fp16_cut);
        CHECK(k4v2_cut >= 1.3);
        CHECK(rpc_cut >= 100.0);

        std::printf("[PASS] MstepAppendCoalescer B=%u M=%u (%u steps): FP16_wire_cut=%.2fx, "
                    "K4V2_wire_cut=%.2fx, RPC_cut=%.1fx, chunks=%zu, dropped=%llu, trunc_elim=%llu\n",
                    batch_size, m_draft, n_steps, fp16_cut, k4v2_cut, rpc_cut,
                    coal.flushed_chunks().size(),
                    static_cast<unsigned long long>(st.speculative_dropped),
                    static_cast<unsigned long long>(st.truncate_rpcs_eliminated));
        return 0;
    };

    CHECK(run_trace(4u, 4u, 512u, true,  4.5) == 0);
    CHECK(run_trace(4u, 4u, 512u, false, 6.5) == 0);
    CHECK(run_trace(8u, 4u, 512u, false, 6.5) == 0);
    return 0;
}

} // namespace

int main() {
    if (test_abi_and_budgets() != 0) return 1;
    if (test_f16_converter_exhaustive() != 0) return 1;
    if (test_settings_registry_flags() != 0) return 1;
    if (test_dualsink_heap_and_ruiz() != 0) return 1;
    if (test_dualsink_l16384_numerical_proof() != 0) return 1;
    if (test_alprd_codec_0ulp_and_throughput() != 0) return 1;
    if (test_mstep_append_coalescer() != 0) return 1;

    std::printf("\nW153-B ALL PASS: %d checks executed, 0 failures.\n", g_checks);
    return 0;
}
