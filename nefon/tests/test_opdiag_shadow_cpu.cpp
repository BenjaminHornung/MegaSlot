// ============================================================================
// P2-A Standalone CPU Verification Suite: OP-Diag EXL3 FP32-Base-Shadow Hot-Swap
// Compiles zero-GPU with:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror test_opdiag_shadow_cpu.cpp -o ...
// ============================================================================

#include "nemochonk_opdiag_shadow.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_checks_passed = 0;
int g_checks_failed = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_checks_passed;
    } else {
        ++g_checks_failed;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

int32_t fp16_signed_ulp_diff(uint16_t a, uint16_t b) noexcept {
    // Maps IEEE-754 binary16 finite values into monotonic signed integers.
    auto to_ord = [](uint16_t h) noexcept -> int32_t {
        if (h & 0x8000u) return -static_cast<int32_t>(h & 0x7FFFu);
        return static_cast<int32_t>(h);
    };
    return to_ord(a) - to_ord(b);
}

std::vector<uint8_t> build_safetensors_blob(
    const std::string& json_hdr,
    const std::vector<uint8_t>& payload)
{
    std::vector<uint8_t> out(8 + json_hdr.size() + payload.size());
    const uint64_t hlen = static_cast<uint64_t>(json_hdr.size());
    std::memcpy(out.data(), &hlen, 8);
    std::memcpy(out.data() + 8, json_hdr.data(), json_hdr.size());
    if (!payload.empty()) {
        std::memcpy(out.data() + 8 + json_hdr.size(), payload.data(), payload.size());
    }
    return out;
}

uint16_t f32_to_bf16_trunc(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>(u >> 16);
}

// ----------------------------------------------------------------------------
// Test 1: Bit-exact base identity & exhaustive FP16 <-> FP32 roundtrip
// ----------------------------------------------------------------------------
void test_base_identity_and_fp16_roundtrip() {
    std::printf("[Test 1] Bit-exact base identity & exhaustive FP16 roundtrip...\n");
    int finite_checked = 0;
    int inf_clamped = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t hb = static_cast<uint16_t>(h);
        // Zero-delta fast path must preserve every single one of 65,536 bit patterns.
        CHECK(opdiag_recompose_scalar(hb, 0.0f, kDefaultOpDiagCapLt) == hb);
        CHECK(opdiag_recompose_scalar(hb, -0.0f, kDefaultOpDiagCapLt) == hb);

        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        if (exp == 31u && mant != 0u) {
            // NaN payloads left untouched by opdiag_recompose_scalar.
            CHECK(opdiag_recompose_scalar(hb, 0.1f, kDefaultOpDiagCapLt) == hb);
            continue;
        }
        const float f = fp16_bits_to_f32(hb);
        const uint16_t rt = f32_to_fp16_rn_clamped(f);
        if (exp == 31u && mant == 0u) {
            const uint16_t expected_clamp = static_cast<uint16_t>((h & 0x8000u) | kOpDiagFp16MaxFiniteBits);
            CHECK(rt == expected_clamp);
            CHECK(opdiag_recompose_scalar(hb, 0.1f, kDefaultOpDiagCapLt) == hb);
            ++inf_clamped;
        } else {
            CHECK(rt == hb);
            ++finite_checked;
        }
    }
    CHECK(finite_checked == 63488);
    CHECK(inf_clamped == 2);

    // Exact cancellation across two active slots must yield 0 bit flips vs base.
    constexpr uint32_t L = 768;
    OpDiagShadowState shadow;
    shadow.configure({4}, L);
    std::vector<uint16_t> suh1(L), svh2(L);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (uint32_t i = 0; i < L; ++i) {
        if (i == 0) { suh1[i] = 0x8000u; svh2[i] = 0x0000u; } // -0.0 and +0.0
        else if (i == 1) { suh1[i] = 0x0001u; svh2[i] = 0x8001u; } // +/- smallest subnormal
        else if (i == 2) { suh1[i] = 0x3C00u; svh2[i] = 0xBC00u; } // +1.0 and -1.0
        else {
            suh1[i] = f32_to_fp16_rn_clamped(dist(rng));
            svh2[i] = f32_to_fp16_rn_clamped(dist(rng));
        }
    }
    CHECK(shadow.capture_expert(0, 1, suh1.data(), svh2.data()));
    shadow.finalize_capture();

    OpDiagCartridge c0, c1;
    c0.num_layers = 1; c0.latent_dim = L;
    c1.num_layers = 1; c1.latent_dim = L;
    OpDiagDeltaEntry e0{0, 1, OpDiagScaleKind::Suh1, OpDiagStorage::DenseF32, {}, {}, {}, {}};
    OpDiagDeltaEntry e1{0, 1, OpDiagScaleKind::Suh1, OpDiagStorage::DenseF32, {}, {}, {}, {}};
    e0.values_f32.resize(L);
    e1.values_f32.resize(L);
    for (uint32_t i = 0; i < L; ++i) {
        const float dv = 0.05f * static_cast<float>((static_cast<int>(i) % 17) - 8);
        e0.values_f32[i] = dv;
        e1.values_f32[i] = -dv;
    }
    c0.entries.push_back(std::move(e0));
    c1.entries.push_back(std::move(e1));
    c0.rebuild_index();
    c1.rebuild_index();

    OpDiagActiveSet active;
    active.set_slot(kOpDiagSlotOpsdc, &c0, 0.75f);
    active.set_slot(kOpDiagSlotLivingCore, &c1, 0.75f);
    std::vector<OpDiagShadowState::UploadItem> uploads;
    std::string err;
    CHECK(shadow.recompose_active(active, uploads, nullptr, 0, &err));
    CHECK(uploads.size() == 1);
    CHECK(shadow.dirty_vector_count() == 0);
    int bit_flips = 0;
    for (uint32_t i = 0; i < L; ++i) {
        if (uploads[0].host_src[i] != suh1[i]) ++bit_flips;
    }
    CHECK(bit_flips == 0);

    // Apply non-zero delta, then reset to base and verify exact restoration.
    active.clear();
    active.set_slot(kOpDiagSlotOpsdc, &c0, 1.0f);
    CHECK(shadow.recompose_active(active, uploads, nullptr, 0, &err));
    CHECK(shadow.dirty_vector_count() == 1);
    CHECK(std::memcmp(uploads[0].host_src, suh1.data(), L * 2) != 0);

    // Applying empty active set must emit restore upload for dirty vector only.
    active.clear();
    CHECK(shadow.recompose_active(active, uploads, nullptr, 0, &err));
    CHECK(uploads.size() == 1);
    CHECK(shadow.dirty_vector_count() == 0);
    CHECK(std::memcmp(uploads[0].host_src, suh1.data(), L * 2) == 0);

    // build_reset_to_base restores dirty vectors identically.
    active.set_slot(kOpDiagSlotOpsdc, &c0, 1.0f);
    CHECK(shadow.recompose_active(active, uploads, nullptr, 0, &err));
    CHECK(shadow.dirty_vector_count() == 1);
    CHECK(shadow.build_reset_to_base(uploads));
    CHECK(uploads.size() == 1);
    CHECK(shadow.dirty_vector_count() == 0);
    CHECK(std::memcmp(uploads[0].host_src, suh1.data(), L * 2) == 0);

    std::printf("  PASS (63,488 finite + 2 Inf clamped + 65,536 zero-delta + cancellation + reset)\n");
}

// ----------------------------------------------------------------------------
// Test 2: 10,000 random multi-slot hot-swaps -> 0 ULP drift vs naive FP16 drift
// ----------------------------------------------------------------------------
void test_10k_hot_swaps_zero_drift() {
    std::printf("[Test 2] 10,000 random multi-slot hot-swaps (0-ULP drift proof)...\n");
    constexpr uint32_t kLayers = 4;
    constexpr uint32_t kExpPerLayer = 16;
    constexpr uint32_t L = 768;
    const std::vector<uint32_t> e_per_layer(kLayers, kExpPerLayer);

    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> scale_dist(0.25f, 3.0f);
    std::uniform_real_distribution<float> delta_dist(-0.22f, 0.22f);

    OpDiagShadowState shadow;
    shadow.configure(e_per_layer, L);

    // Simulated "VRAM" mirror storing exact resident FP16 scales.
    std::vector<uint16_t> sim_vram_suh1(kLayers * kExpPerLayer * L);
    std::vector<uint16_t> sim_vram_svh2(kLayers * kExpPerLayer * L);
    std::vector<uint16_t> base_vram_suh1, base_vram_svh2;

    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExpPerLayer; ++e) {
            const size_t base_off = (static_cast<size_t>(l) * kExpPerLayer + e) * L;
            for (uint32_t i = 0; i < L; ++i) {
                const float sgn1 = ((rng() & 1u) != 0u) ? 1.0f : -1.0f;
                const float sgn2 = ((rng() & 1u) != 0u) ? 1.0f : -1.0f;
                // Mix exact +/-1.0 Hadamard signs with arbitrary FP16 magnitudes.
                const float v1 = ((i & 3u) == 0u) ? sgn1 : (sgn1 * scale_dist(rng));
                const float v2 = ((i & 3u) == 0u) ? sgn2 : (sgn2 * scale_dist(rng));
                sim_vram_suh1[base_off + i] = f32_to_fp16_rn_clamped(v1);
                sim_vram_svh2[base_off + i] = f32_to_fp16_rn_clamped(v2);
            }
            CHECK(shadow.capture_expert(
                l, e,
                sim_vram_suh1.data() + base_off,
                sim_vram_svh2.data() + base_off,
                sim_vram_suh1.data() + base_off,
                sim_vram_svh2.data() + base_off));
        }
    }
    shadow.finalize_capture();
    base_vram_suh1 = sim_vram_suh1;
    base_vram_svh2 = sim_vram_svh2;

    auto make_cart = [&](uint32_t seed_off, OpDiagStorage st, uint32_t n_entries, uint32_t nnz) {
        std::mt19937 crng(1000u + seed_off);
        OpDiagCartridge c;
        c.num_layers = kLayers;
        c.latent_dim = L;
        c.default_alpha = 1.0f;
        c.default_cap_lt = kDefaultOpDiagCapLt;
        std::vector<uint64_t> used;
        for (uint32_t k = 0; k < n_entries; ++k) {
            const uint32_t l = crng() % kLayers;
            const uint32_t e = crng() % kExpPerLayer;
            const OpDiagScaleKind kind = ((crng() & 1u) != 0u) ? OpDiagScaleKind::Suh1 : OpDiagScaleKind::Svh2;
            const uint64_t key = opdiag_pack_key(l, e, kind);
            if (std::find(used.begin(), used.end(), key) != used.end()) continue;
            used.push_back(key);

            OpDiagDeltaEntry de;
            de.layer_idx = l;
            de.expert_idx = e;
            de.kind = kind;
            de.storage = st;
            if (de.is_sparse()) {
                std::vector<uint16_t> idxs(L);
                for (uint32_t i = 0; i < L; ++i) idxs[i] = static_cast<uint16_t>(i);
                std::shuffle(idxs.begin(), idxs.end(), crng);
                idxs.resize(nnz);
                std::sort(idxs.begin(), idxs.end());
                de.indices = std::move(idxs);
                if (de.is_fp16()) {
                    de.values_f16.resize(nnz);
                    for (uint32_t j = 0; j < nnz; ++j) de.values_f16[j] = f32_to_fp16_rn_clamped(delta_dist(crng));
                } else {
                    de.values_f32.resize(nnz);
                    for (uint32_t j = 0; j < nnz; ++j) de.values_f32[j] = delta_dist(crng);
                }
            } else {
                if (de.is_fp16()) {
                    de.values_f16.resize(L);
                    for (uint32_t j = 0; j < L; ++j) de.values_f16[j] = f32_to_fp16_rn_clamped(delta_dist(crng));
                } else {
                    de.values_f32.resize(L);
                    for (uint32_t j = 0; j < L; ++j) de.values_f32[j] = delta_dist(crng);
                }
            }
            c.entries.push_back(std::move(de));
        }
        c.rebuild_index();
        return c;
    };

    const OpDiagCartridge slot0_opsdc = make_cart(1, OpDiagStorage::DenseF32, 10, L);
    const OpDiagCartridge slot1_living = make_cart(2, OpDiagStorage::SparseF32, 14, 48);
    std::vector<OpDiagCartridge> domains;
    domains.reserve(16);
    for (uint32_t d = 0; d < 16; ++d) {
        const OpDiagStorage st = static_cast<OpDiagStorage>(d % 4);
        domains.push_back(make_cart(100 + d, st, 8 + (d % 6), 24 + (d % 5) * 16));
    }

    auto apply_to_sim_vram = [&](const OpDiagActiveSet& active) -> bool {
        std::vector<OpDiagShadowState::UploadItem> uploads;
        std::string err;
        if (!shadow.recompose_active(active, uploads, nullptr, 0, &err)) return false;
        for (const auto& u : uploads) {
            std::memcpy(u.dev_dst, u.host_src, u.bytes);
        }
        return true;
    };

    auto make_cfg = [&](int cfg_id) -> OpDiagActiveSet {
        OpDiagActiveSet a;
        if (cfg_id < 0) return a; // base
        a.set_slot(kOpDiagSlotOpsdc, &slot0_opsdc, 0.85f);
        a.set_slot(kOpDiagSlotLivingCore, &slot1_living, 0.65f);
        a.set_slot(kOpDiagSlotDomain, &domains[static_cast<size_t>(cfg_id)], 0.5f + 0.05f * static_cast<float>(cfg_id % 7));
        return a;
    };

    // Record golden first-application snapshots for all 16 domain configs.
    std::vector<std::vector<uint16_t>> golden_suh1(16), golden_svh2(16);
    for (int d = 0; d < 16; ++d) {
        CHECK(apply_to_sim_vram(make_cfg(d)));
        golden_suh1[static_cast<size_t>(d)] = sim_vram_suh1;
        golden_svh2[static_cast<size_t>(d)] = sim_vram_svh2;
    }

    // Perform 10,000 random hot-swaps across all 16 cartridges + periodic base resets.
    int max_ulp_drift = 0;
    int mismatch_count = 0;
    int base_checks = 0;
    std::uniform_int_distribution<int> cfg_dist(-1, 15);
    for (int step = 0; step < 10000; ++step) {
        const int cfg_id = (step == 9999) ? -1 : cfg_dist(rng);
        CHECK(apply_to_sim_vram(make_cfg(cfg_id)));
        const auto& exp1 = (cfg_id < 0) ? base_vram_suh1 : golden_suh1[static_cast<size_t>(cfg_id)];
        const auto& exp2 = (cfg_id < 0) ? base_vram_svh2 : golden_svh2[static_cast<size_t>(cfg_id)];
        if (cfg_id < 0) {
            ++base_checks;
            CHECK(shadow.dirty_vector_count() == 0);
        }
        // Check full VRAM mirror on every 50th step + final step (200+ full audits, 0 mismatches).
        if ((step % 50) == 0 || step == 9999) {
            for (size_t i = 0; i < sim_vram_suh1.size(); ++i) {
                if (sim_vram_suh1[i] != exp1[i]) {
                    ++mismatch_count;
                    max_ulp_drift = std::max(max_ulp_drift, std::abs(fp16_signed_ulp_diff(sim_vram_suh1[i], exp1[i])));
                }
                if (sim_vram_svh2[i] != exp2[i]) {
                    ++mismatch_count;
                    max_ulp_drift = std::max(max_ulp_drift, std::abs(fp16_signed_ulp_diff(sim_vram_svh2[i], exp2[i])));
                }
            }
        }
    }
    CHECK(mismatch_count == 0);
    CHECK(max_ulp_drift == 0);
    CHECK(base_checks > 100);

    // Transactional error safety: invalid alpha or dim mismatch leaves state unchanged.
    CHECK(apply_to_sim_vram(make_cfg(3)));
    const size_t dirty_before = shadow.dirty_vector_count();
    CHECK(dirty_before > 0);
    OpDiagActiveSet bad = make_cfg(3);
    bad.alphas[kOpDiagSlotDomain] = std::numeric_limits<float>::quiet_NaN();
    std::vector<OpDiagShadowState::UploadItem> bad_uploads;
    std::string bad_err;
    CHECK(!shadow.recompose_active(bad, bad_uploads, nullptr, 0, &bad_err));
    CHECK(shadow.dirty_vector_count() == dirty_before);
    CHECK(bad_uploads.empty());

    OpDiagCartridge bad_dim;
    bad_dim.num_layers = kLayers;
    bad_dim.latent_dim = L / 2;
    bad = make_cfg(3);
    bad.set_slot(kOpDiagSlotDomain, &bad_dim, 1.0f);
    CHECK(!shadow.recompose_active(bad, bad_uploads, nullptr, 0, &bad_err));
    CHECK(shadow.dirty_vector_count() == dirty_before);

    // Quantitative naive in-place FP16 drift counterexample over 10,000 swaps.
    std::mt19937 nrng(42);
    std::uniform_real_distribution<float> ndist(-0.25f, 0.25f);
    uint16_t naive_bits = 0x3C00u; // 1.0 in FP16
    for (int i = 0; i < 10000; ++i) {
        const float dv = ndist(nrng);
        const float up = fp16_bits_to_f32(naive_bits) * std::exp(dv);
        naive_bits = f32_to_fp16_rn_clamped(up);
        const float dn = fp16_bits_to_f32(naive_bits) * std::exp(-dv);
        naive_bits = f32_to_fp16_rn_clamped(dn);
    }
    const int32_t naive_ulp_shift = fp16_signed_ulp_diff(naive_bits, 0x3C00u);
    const float naive_final = fp16_bits_to_f32(naive_bits);
    CHECK(naive_ulp_shift != 0);
    std::printf(
        "  PASS (10,000 swaps: shadow max_ulp_drift=%d, base_checks=%d | naive FP16 drift=%+d ULPs, 1.0->%.6f, rel=%.4f%%)\n",
        max_ulp_drift, base_checks, naive_ulp_shift, naive_final, (naive_final - 1.0f) * 100.0f);
}

// ----------------------------------------------------------------------------
// Test 3: L_t=0.28 tanh cap, sign preservation, clamp, NaN/Inf & loaders
// ----------------------------------------------------------------------------
void test_cap_signs_and_loaders() {
    std::printf("[Test 3] L_t=0.28 tanh cap, sign preservation, clamp & loaders...\n");
    constexpr float Lt = kDefaultOpDiagCapLt;
    float prev = -1.0f;
    for (int i = -10000; i <= 10000; ++i) {
        const float d = static_cast<float>(i) * 0.002f;
        float eff = 0.0f;
        float eff_neg = 0.0f;
        CHECK(opdiag_soft_cap(d, Lt, eff));
        CHECK(opdiag_soft_cap(-d, Lt, eff_neg));
        CHECK(eff >= prev);
        CHECK(std::fabs(eff) <= Lt);
        CHECK(std::fabs(eff + eff_neg) <= 1e-7f);
        prev = eff;
    }

    // Saturation bounds & disabled cap (L_t <= 0).
    float eff_hi = 0.0f, eff_lo = 0.0f, eff_off = 0.0f;
    CHECK(opdiag_soft_cap(1e6f, Lt, eff_hi));
    CHECK(opdiag_soft_cap(-1e6f, Lt, eff_lo));
    CHECK(std::fabs(eff_hi - Lt) <= 1e-7f);
    CHECK(std::fabs(eff_lo + Lt) <= 1e-7f);
    CHECK(std::fabs(std::exp(eff_hi) - std::exp(Lt)) <= 1e-6f);
    CHECK(std::fabs(std::exp(eff_lo) - std::exp(-Lt)) <= 1e-6f);
    CHECK(opdiag_soft_cap(0.75f, 0.0f, eff_off));
    CHECK(eff_off == 0.75f);

    // Non-finite rejection.
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    float dummy = 0.0f;
    CHECK(!opdiag_soft_cap(nan_v, Lt, dummy));
    CHECK(!opdiag_soft_cap(inf_v, Lt, dummy));
    CHECK(!opdiag_soft_cap(-inf_v, Lt, dummy));
    CHECK(!opdiag_soft_cap(0.1f, nan_v, dummy));
    CHECK(!opdiag_soft_cap(0.1f, inf_v, dummy));

    // Sign preservation & +/-65504.0f finite clamp (never NaN/Inf).
    const uint16_t pos1 = opdiag_recompose_scalar(0x3C00u, 100.0f, Lt);
    const uint16_t neg1 = opdiag_recompose_scalar(0xBC00u, 100.0f, Lt);
    CHECK((pos1 & 0x8000u) == 0u && fp16_bits_to_f32(pos1) > 1.32f);
    CHECK((neg1 & 0x8000u) != 0u && fp16_bits_to_f32(neg1) < -1.32f);
    CHECK((pos1 & 0x7FFFu) == (neg1 & 0x7FFFu));
    CHECK(opdiag_recompose_scalar(0x7BFFu, 100.0f, Lt) == 0x7BFFu); // +65504 clamped
    CHECK(opdiag_recompose_scalar(0xFBFFu, 100.0f, Lt) == 0xFBFFu); // -65504 clamped
    CHECK(opdiag_recompose_scalar(0x0000u, 100.0f, Lt) == 0x0000u); // +0 preserved
    CHECK(opdiag_recompose_scalar(0x8000u, 100.0f, Lt) == 0x8000u); // -0 preserved
    CHECK(opdiag_recompose_scalar(0x0001u, -100.0f, Lt) == 0x0001u); // smallest +subnormal
    CHECK(opdiag_recompose_scalar(0x8001u, -100.0f, Lt) == 0x8001u); // smallest -subnormal

    // Binary `.opdiag` round-trip (SparseF32, DenseF32, SparseF16, DenseF16 + top8 metadata).
    constexpr uint32_t L = 128;
    OpDiagCartridge orig;
    orig.num_layers = 2;
    orig.latent_dim = L;
    orig.default_alpha = 0.9f;
    orig.default_cap_lt = 0.28f;
    orig.strict_top8_guard = false;
    {
        OpDiagDeltaEntry a{0, 2, OpDiagScaleKind::Suh1, OpDiagStorage::SparseF32, {10, 20, 30}, {0.01f, -0.02f, 0.03f}, {}, {0, 1, 2}};
        OpDiagDeltaEntry b{0, 2, OpDiagScaleKind::Svh2, OpDiagStorage::DenseF32, {}, std::vector<float>(L, 0.005f), {}, {}};
        b.values_f32[3] = -0.04f;
        OpDiagDeltaEntry c{1, 0, OpDiagScaleKind::Suh1, OpDiagStorage::SparseF16, {5, 11}, {}, {0x2C00u, 0xAC00u}, {0, 1}};
        OpDiagDeltaEntry d{1, 1, OpDiagScaleKind::Svh2, OpDiagStorage::DenseF16, {}, {}, std::vector<uint16_t>(L, 0x2800u), {}};
        orig.entries = {std::move(a), std::move(b), std::move(c), std::move(d)};
        orig.rebuild_index();
    }
    const std::string tmp_path = "/tmp/megaslot_opdiag_roundtrip.opdiag";
    std::string err;
    CHECK(save_opdiag_cartridge_binary(orig, tmp_path, &err));
    OpDiagCartridge loaded;
    CHECK(load_opdiag_cartridge(tmp_path, loaded, true, &err)); // protected modes {0,1,2} untouched -> OK!
    CHECK(loaded.num_layers == 2 && loaded.latent_dim == L && loaded.entries.size() == 4);
    CHECK(loaded.find(0, 2, OpDiagScaleKind::Suh1) != nullptr);
    CHECK(loaded.find(1, 1, OpDiagScaleKind::Svh2) != nullptr);
    CHECK(loaded.find(0, 2, OpDiagScaleKind::Suh1)->top8_protected_modes.size() == 3);
    CHECK(std::fabs(loaded.default_alpha - 0.9f) <= 1e-6f);

    // Negative binary checks: top-8 violation, bad magic, truncation, trailing byte, NaN.
    OpDiagCartridge violated = orig;
    violated.entries[0].top8_protected_modes.push_back(10); // collides with sparse index 10!
    CHECK(!violated.validate(&err, true));
    const std::string bad_top8_path = "/tmp/megaslot_opdiag_badtop8.opdiag";
    CHECK(save_opdiag_cartridge_binary(violated, bad_top8_path, &err));
    OpDiagCartridge tmp_out;
    CHECK(!load_opdiag_cartridge_binary(bad_top8_path, tmp_out, true, &err));

    std::vector<uint8_t> raw_bin;
    CHECK(opdiag_detail::read_file_bytes(tmp_path, raw_bin, &err));
    auto bad_magic = raw_bin; bad_magic[0] = 'X';
    CHECK(!load_opdiag_cartridge_binary_bytes(bad_magic.data(), bad_magic.size(), tmp_out, false, &err));
    CHECK(!load_opdiag_cartridge_binary_bytes(raw_bin.data(), raw_bin.size() - 1, tmp_out, false, &err));
    auto with_tail = raw_bin; with_tail.push_back(0);
    CHECK(!load_opdiag_cartridge_binary_bytes(with_tail.data(), with_tail.size(), tmp_out, false, &err));

    // SafeTensors loader test (F32 + F16 + BF16 + I32 top8_modes + __metadata__).
    std::vector<uint8_t> st_payload;
    auto append = [&](const void* p, size_t n) -> std::pair<size_t, size_t> {
        const size_t begin = st_payload.size();
        st_payload.resize(begin + n);
        std::memcpy(st_payload.data() + begin, p, n);
        return {begin, begin + n};
    };
    std::vector<float> st_f32(L, 0.0f);
    st_f32[12] = 0.07f;
    std::vector<uint16_t> st_f16(L, f32_to_fp16_rn_clamped(-0.03f));
    std::vector<uint16_t> st_bf16(L, f32_to_bf16_trunc(0.02f));
    std::vector<int32_t> st_top8 = {0, 1};
    const auto r_f32 = append(st_f32.data(), st_f32.size() * 4);
    const auto r_f16 = append(st_f16.data(), st_f16.size() * 2);
    const auto r_bf16 = append(st_bf16.data(), st_bf16.size() * 2);
    const auto r_t8 = append(st_top8.data(), st_top8.size() * 4);
    const std::string hdr =
        "{\"__metadata__\":{\"alpha\":\"0.8\",\"cap_lt\":\"0.28\",\"strict_top8_guard\":\"true\"},"
        "\"model.layers.0.mlp.experts.3.w1.suh_delta\":{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[" +
        std::to_string(r_f32.first) + "," + std::to_string(r_f32.second) + "]},"
        "\"model.layers.0.mlp.experts.3.w1.top8_modes\":{\"dtype\":\"I32\",\"shape\":[2],\"data_offsets\":[" +
        std::to_string(r_t8.first) + "," + std::to_string(r_t8.second) + "]},"
        "\"layers.1.experts.4.w2.svh_delta\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[" +
        std::to_string(r_f16.first) + "," + std::to_string(r_f16.second) + "]},"
        "\"layer.2.expert.5.suh1\":{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[" +
        std::to_string(r_bf16.first) + "," + std::to_string(r_bf16.second) + "]}}";
    const auto st_blob = build_safetensors_blob(hdr, st_payload);
    OpDiagCartridge st_cart;
    CHECK(load_opdiag_cartridge_safetensors_bytes(st_blob.data(), st_blob.size(), st_cart, true, &err));
    CHECK(st_cart.num_layers == 3 && st_cart.latent_dim == L && st_cart.entries.size() == 3);
    CHECK(st_cart.strict_top8_guard);
    CHECK(std::fabs(st_cart.default_alpha - 0.8f) <= 1e-6f);
    CHECK(st_cart.find(0, 3, OpDiagScaleKind::Suh1)->top8_protected_modes.size() == 2);

    // SafeTensors NaN rejection.
    auto bad_st_payload = st_payload;
    std::memcpy(bad_st_payload.data(), &nan_v, 4);
    const auto bad_st_blob = build_safetensors_blob(hdr, bad_st_payload);
    CHECK(!load_opdiag_cartridge_safetensors_bytes(bad_st_blob.data(), bad_st_blob.size(), st_cart, false, &err));

    // SafeTensors top-8 violation rejection.
    auto bad_t8_payload = st_payload;
    const float bad_val = 0.05f;
    std::memcpy(bad_t8_payload.data(), &bad_val, 4); // mode 0 is protected!
    const auto bad_t8_blob = build_safetensors_blob(hdr, bad_t8_payload);
    CHECK(!load_opdiag_cartridge_safetensors_bytes(bad_t8_blob.data(), bad_t8_blob.size(), st_cart, true, &err));

    std::filesystem::remove(tmp_path);
    std::filesystem::remove(bad_top8_path);
    std::printf("  PASS (20,001-pt monotonicity, bounds, signs, +/-65504 clamp, binary & SafeTensors loaders)\n");
}

// ----------------------------------------------------------------------------
// Test 4: Core-v6-scale layout (9,856 experts x suh1+svh2 x L=768)
// ----------------------------------------------------------------------------
void test_core_v6_scale_and_perf() {
    std::printf("[Test 4] Core-v6-scale layout (9,856 experts x suh1+svh2 x L=768)...\n");
    constexpr uint32_t kLayers = 77;
    constexpr uint32_t kExpPerLayer = 128; // 77 * 128 = 9,856 experts exact
    constexpr uint32_t L = 768;
    constexpr size_t kExpectedExperts = 9856ULL;
    constexpr size_t kExpectedShadowBytes = kExpectedExperts * 2ULL * L * sizeof(uint16_t); // 30,277,632 B = 28.875 MiB

    const std::vector<uint32_t> e_per_layer(kLayers, kExpPerLayer);
    OpDiagShadowState shadow;
    shadow.configure(e_per_layer, L);

    std::vector<uint16_t> proto_suh1(L), proto_svh2(L);
    for (uint32_t i = 0; i < L; ++i) {
        proto_suh1[i] = ((i & 1u) == 0u) ? 0x3C00u : 0xBC00u; // +1 / -1
        proto_svh2[i] = ((i & 3u) < 2u)  ? 0x3C00u : 0xBC00u;
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExpPerLayer; ++e) {
            CHECK(shadow.capture_expert(l, e, proto_suh1.data(), proto_svh2.data()));
        }
    }
    shadow.finalize_capture();

    CHECK(shadow.total_experts() == kExpectedExperts);
    CHECK(shadow.captured_experts() == kExpectedExperts);
    CHECK(shadow.base_shadow_bytes() == kExpectedShadowBytes);
    CHECK(kExpectedShadowBytes == 30277632ULL); // exact 28.875 MiB

    // Benchmark 1: Sparse hot-swap (128 experts x 2 tensors x 16 modes).
    OpDiagCartridge sp_cart;
    sp_cart.num_layers = kLayers;
    sp_cart.latent_dim = L;
    for (uint32_t i = 0; i < 128; ++i) {
        const uint32_t l = (i * 7u) % kLayers;
        const uint32_t e = (i * 13u) % kExpPerLayer;
        for (int k = 0; k < 2; ++k) {
            OpDiagDeltaEntry de;
            de.layer_idx = l;
            de.expert_idx = e;
            de.kind = (k == 0) ? OpDiagScaleKind::Suh1 : OpDiagScaleKind::Svh2;
            de.storage = OpDiagStorage::SparseF32;
            for (uint16_t j = 0; j < 16; ++j) {
                de.indices.push_back(static_cast<uint16_t>(j * 40u + (i % 8u)));
                de.values_f32.push_back(0.01f * static_cast<float>(j + 1u));
            }
            sp_cart.entries.push_back(std::move(de));
        }
    }
    sp_cart.rebuild_index();

    OpDiagActiveSet sp_active;
    sp_active.set_slot(kOpDiagSlotDomain, &sp_cart, 1.0f);
    std::vector<OpDiagShadowState::UploadItem> uploads;
    std::string err;
    // Warm up then time 20 iterations.
    CHECK(shadow.recompose_active(sp_active, uploads, nullptr, 0, &err));
    const auto t_sp0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        CHECK(shadow.recompose_active(sp_active, uploads, nullptr, 0, &err));
    }
    const auto t_sp1 = std::chrono::steady_clock::now();
    const double sp_ms = std::chrono::duration<double, std::milli>(t_sp1 - t_sp0).count() / 20.0;
    CHECK(uploads.size() == 256);

    // Benchmark 2: Full-density 3-slot recomposition across all 9,856 experts (15,138,816 elems).
    OpDiagCartridge dense0, dense1, dense2;
    dense0.num_layers = kLayers; dense0.latent_dim = L;
    dense1.num_layers = kLayers; dense1.latent_dim = L;
    dense2.num_layers = kLayers; dense2.latent_dim = L;
    dense0.entries.reserve(kExpectedExperts * 2ULL);
    dense1.entries.reserve(kExpectedExperts * 2ULL);
    dense2.entries.reserve(kExpectedExperts * 2ULL);
    const std::vector<float> v0(L, 0.02f);
    const std::vector<float> v1(L, -0.01f);
    const std::vector<uint16_t> v2(L, f32_to_fp16_rn_clamped(0.03f));
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExpPerLayer; ++e) {
            for (int k = 0; k < 2; ++k) {
                const OpDiagScaleKind kind = (k == 0) ? OpDiagScaleKind::Suh1 : OpDiagScaleKind::Svh2;
                dense0.entries.push_back({l, e, kind, OpDiagStorage::DenseF32, {}, v0, {}, {}});
                dense1.entries.push_back({l, e, kind, OpDiagStorage::DenseF32, {}, v1, {}, {}});
                dense2.entries.push_back({l, e, kind, OpDiagStorage::DenseF16, {}, {}, v2, {}});
            }
        }
    }
    dense0.rebuild_index();
    dense1.rebuild_index();
    dense2.rebuild_index();

    OpDiagActiveSet full_active;
    full_active.set_slot(kOpDiagSlotOpsdc, &dense0, 1.0f);
    full_active.set_slot(kOpDiagSlotLivingCore, &dense1, 0.5f);
    full_active.set_slot(kOpDiagSlotDomain, &dense2, 0.8f);
    CHECK(shadow.recompose_active(full_active, uploads, nullptr, 0, &err));
    const auto t_fl0 = std::chrono::steady_clock::now();
    CHECK(shadow.recompose_active(full_active, uploads, nullptr, 0, &err));
    const auto t_fl1 = std::chrono::steady_clock::now();
    const double full_ms = std::chrono::duration<double, std::milli>(t_fl1 - t_fl0).count();
    CHECK(uploads.size() == kExpectedExperts * 2ULL);

    // Benchmark 3: Full-model reset to base (exact 28.875 MiB).
    const auto t_rs0 = std::chrono::steady_clock::now();
    CHECK(shadow.build_reset_to_base(uploads));
    const auto t_rs1 = std::chrono::steady_clock::now();
    const double reset_ms = std::chrono::duration<double, std::milli>(t_rs1 - t_rs0).count();
    CHECK(uploads.size() == kExpectedExperts * 2ULL);
    CHECK(shadow.dirty_vector_count() == 0);
    for (size_t i = 0; i < 64; ++i) {
        CHECK(std::memcmp(uploads[i].host_src, (uploads[i].kind == OpDiagScaleKind::Suh1) ? proto_suh1.data() : proto_svh2.data(), L * 2) == 0);
    }

    const double base_mib = static_cast<double>(shadow.base_shadow_bytes()) / (1024.0 * 1024.0);
    const double stage_mib = static_cast<double>(shadow.staging_bytes()) / (1024.0 * 1024.0);
    const double pcie_ms_dec = static_cast<double>(shadow.base_shadow_bytes()) / 25e9 * 1e3;
    const double pcie_ms_bin = static_cast<double>(shadow.base_shadow_bytes()) / (25.0 * 1024.0 * 1024.0 * 1024.0) * 1e3;

    shadow.clear();
    CHECK(shadow.total_host_bytes() == 0);
    CHECK(!shadow.ready());

    std::printf(
        "  PASS (base=%.3f MiB exact, stage=%.3f MiB | sparse 128-exp=%.3f ms | full 3-slot 9,856-exp=%.2f ms | reset=%.3f ms | PCIe4 @25GB/s=%.3f ms / @25GiB/s=%.3f ms)\n",
        base_mib, stage_mib, sp_ms, full_ms, reset_ms, pcie_ms_dec, pcie_ms_bin);
}

void test_transactional_pending_dirty_state() {
    std::printf("[Test 5] Transactional deferred dirty-state commit & partial-write marking...\n");
    constexpr uint32_t L = 64;
    OpDiagShadowState shadow;
    shadow.configure({2}, L);
    std::vector<uint16_t> base0(L, 0x3C00u), base1(L, 0xBC00u);
    CHECK(shadow.capture_expert(0, 0, base0.data(), base1.data()));
    CHECK(shadow.capture_expert(0, 1, base0.data(), base1.data()));
    shadow.finalize_capture();

    OpDiagCartridge cart;
    cart.num_layers = 1;
    cart.latent_dim = L;
    OpDiagDeltaEntry de;
    de.layer_idx = 0;
    de.expert_idx = 0;
    de.kind = OpDiagScaleKind::Suh1;
    de.storage = OpDiagStorage::SparseF32;
    de.indices.push_back(5);
    de.values_f32.push_back(0.1f);
    cart.entries.push_back(std::move(de));
    cart.rebuild_index();

    OpDiagActiveSet active;
    active.set_slot(0, &cart, 1.0f);
    std::vector<OpDiagShadowState::UploadItem> uploads;
    OpDiagShadowState::PendingDirtyUpdate pending;
    std::string err;

    // Deferred recompose must NOT mutate dirty state before commit_dirty_update().
    CHECK(shadow.recompose_active(active, uploads, nullptr, 0, &err, &pending));
    CHECK(uploads.size() == 1 && pending.valid && !pending.is_reset);
    CHECK(shadow.dirty_vector_count() == 0);
    CHECK(shadow.expert_slot(0, 0)->dirty_suh1 == 0u);

    // Partial failure marking records only the issued item as dirty (without calling commit_dirty_update).
    OpDiagShadowState partial_shadow;
    partial_shadow.configure({2}, L);
    CHECK(partial_shadow.capture_expert(0, 0, base0.data(), base1.data()));
    CHECK(partial_shadow.capture_expert(0, 1, base0.data(), base1.data()));
    partial_shadow.finalize_capture();
    partial_shadow.mark_item_dirty(0, 1, OpDiagScaleKind::Svh2);
    CHECK(partial_shadow.dirty_vector_count() == 1);
    CHECK(partial_shadow.expert_slot(0, 1)->dirty_svh2 == 1u);
    CHECK(partial_shadow.expert_slot(0, 0)->dirty_suh1 == 0u);

    // Committing pending apply updates dirty state atomically.
    shadow.commit_dirty_update(pending);
    CHECK(shadow.dirty_vector_count() == 1);
    CHECK(shadow.expert_slot(0, 0)->dirty_suh1 == 1u);

    // Deferred reset must NOT clear dirty state until commit_dirty_update().
    OpDiagShadowState::PendingDirtyUpdate reset_pending;
    CHECK(shadow.build_reset_to_base(uploads, nullptr, 0, false, &reset_pending));
    CHECK(uploads.size() == 1 && reset_pending.valid && reset_pending.is_reset);
    CHECK(shadow.dirty_vector_count() == 1);
    shadow.commit_dirty_update(reset_pending);
    CHECK(shadow.dirty_vector_count() == 0);
    CHECK(shadow.expert_slot(0, 0)->dirty_suh1 == 0u);
    std::printf("  PASS (deferred apply/reset commit & partial-write mark_item_dirty)\n");
}

// ----------------------------------------------------------------------------
// Test 6: Real Core-v6 Phase B1 exl3_gains_delta.safetensors loader & parity
// ----------------------------------------------------------------------------
void test_real_phase_b1_safetensors() {
    std::printf("[Test 6] Real Core-v6 Phase B1 exl3_gains_delta.safetensors...\n");
    const std::string real_path =
        "/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/"
        "companion/slot1_super_living_core/exl3_gains_delta.safetensors";
    if (!std::filesystem::exists(real_path)) {
        std::printf("  [SKIP] Real Phase B1 asset not present on this host: %s\n", real_path.c_str());
        return;
    }

    OpDiagDelta delta;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(load_opdiag_delta_safetensors(real_path, delta, kDefaultOpDiagDeltaClamp, &err));
    const auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(delta.num_tensors == 56u);
    CHECK(delta.num_moe_layers == 28u);
    CHECK(delta.num_experts == 352u);
    CHECK(delta.latent_dim == 768u);
    CHECK(!delta.has_4_scales);
    CHECK(delta.has_json_metadata);
    CHECK(std::fabs(delta.outer_limit - 0.12f) <= 1e-6f);
    CHECK(std::fabs(delta.clamp_limit - 0.12f) <= 1e-6f);
    CHECK(delta.content_hash != 0ULL);
    CHECK(delta.meta_scales == "2");
    CHECK(delta.total_params == 15138816ULL);
    CHECK(delta.payload_bytes == 30277632ULL);
    CHECK(delta.max_abs > 0.0f && delta.max_abs < 0.01f);

    const std::vector<uint32_t> expect_layers = {
        5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
        36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66
    };
    const auto got_layers = delta.layer_indices();
    CHECK(got_layers == expect_layers);

    // Loading without sibling `.json` must still succeed identically.
    const std::string no_json_path = "/tmp/megaslot_opdiag_b1_nojson.safetensors";
    std::filesystem::copy_file(real_path, no_json_path, std::filesystem::copy_options::overwrite_existing);
    OpDiagDelta delta_no_json;
    CHECK(load_opdiag_delta_safetensors(no_json_path, delta_no_json, 0.25f, &err));
    CHECK(!delta_no_json.has_json_metadata);
    CHECK(delta_no_json.num_tensors == 56u);
    CHECK(std::fabs(delta_no_json.clamp_limit - 0.25f) <= 1e-6f);
    CHECK(delta_no_json.content_hash == delta.content_hash);
    CHECK(delta_no_json.max_abs == delta.max_abs);
    std::filesystem::remove(no_json_path);

    // Recompose full 28x352 = 9,856-expert shadow with real Phase B1 delta and verify exact parity.
    std::unordered_map<uint32_t, uint32_t> sub_map;
    for (uint32_t i = 0; i < expect_layers.size(); ++i) {
        sub_map[expect_layers[i]] = i;
    }
    const std::vector<uint32_t> e_per_layer(28, 352u);
    OpDiagShadowState shadow;
    shadow.configure(e_per_layer, 768u);
    std::vector<uint16_t> proto_suh1(768), proto_svh2(768);
    for (uint32_t i = 0; i < 768; ++i) {
        proto_suh1[i] = f32_to_fp16_rn_clamped(((i & 1u) ? -1.0f : 1.0f) * (0.75f + 0.001f * static_cast<float>(i)));
        proto_svh2[i] = f32_to_fp16_rn_clamped(((i & 2u) ? -1.0f : 1.0f) * (0.5f + 0.002f * static_cast<float>(i)));
    }
    for (uint32_t l = 0; l < 28; ++l) {
        for (uint32_t e = 0; e < 352; ++e) {
            CHECK(shadow.capture_expert(l, e, proto_suh1.data(), proto_svh2.data()));
        }
    }
    shadow.finalize_capture();
    CHECK(shadow.base_shadow_bytes() == 30277632ULL); // exact 28.875 MiB
    CHECK(!shadow.ff_ready());
    CHECK(shadow.ff_base_shadow_bytes() == 0ULL);

    std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots> slots{};
    slots[kOpDiagSlotLivingCore] = OpDiagDeltaActiveSlot{&delta, 1.0f};
    std::vector<OpDiagShadowState::UploadItem> uploads;
    CHECK(shadow.recompose_delta_slots(slots, 0.25f, &sub_map, uploads, nullptr, 0, false, &err));
    CHECK(uploads.size() == 19712ULL); // 56 * 352

    // Verify exact bit-level formula parity across all 56 tensors on representative experts.
    int parity_checked = 0;
    for (const auto& u : uploads) {
        if (u.expert_idx != 0u && u.expert_idx != 175u && u.expert_idx != 351u) continue;
        const uint32_t ckpt_l = expect_layers[u.layer_idx];
        const auto* td = delta.find(ckpt_l, u.kind);
        CHECK(td != nullptr);
        const auto& base = (u.kind == OpDiagScaleKind::Suh1) ? proto_suh1 : proto_svh2;
        for (uint32_t i = 0; i < 768u; ++i) {
            const float th = std::clamp(td->value_at(u.expert_idx, i), -0.25f, 0.25f);
            const uint16_t expect_h = (th == 0.0f)
                ? base[i]
                : f32_to_fp16_rn_clamped(fp16_bits_to_f32(base[i]) * std::exp(th));
            CHECK(u.host_src[i] == expect_h);
            ++parity_checked;
        }
    }
    CHECK(parity_checked == 56 * 3 * 768);

    // Clear slot back to base -> exact 0-bit diff restoration.
    slots[kOpDiagSlotLivingCore] = {};
    CHECK(shadow.recompose_delta_slots(slots, 0.25f, &sub_map, uploads, nullptr, 0, false, &err));
    CHECK(shadow.dirty_vector_count() == 0);
    CHECK(shadow.ram_override_bytes() == 0);

    std::printf(
        "  PASS (56 tensors, 28 layers, [352,768], F16, max_abs=%.6f, outer_limit=%.2f, base=28.875 MiB, parity=%d elems, load=%.2f ms)\n",
        delta.max_abs, delta.outer_limit, parity_checked, load_ms);
}

// ----------------------------------------------------------------------------
// Test 7: Synthetic 4-scale (112 tensors), narrowed-FF, 1,000x swaps & rollback
// ----------------------------------------------------------------------------
void test_4scale_narrowed_ff_and_1k_swaps() {
    std::printf("[Test 7] Synthetic 4-scale (112 tensors), narrowed-FF, 1,000x swaps & rollback...\n");
    const std::vector<uint32_t> ckpt_layers = {
        5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
        36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66
    };
    constexpr uint32_t kLayers = 28;
    constexpr uint32_t E = 4;
    constexpr uint32_t L = 32;
    // Mirror Core v6's 5 narrowed layers (ordinals 0,1,2,3,6) scaled to fast test dims.
    std::vector<uint32_t> ff_dims(kLayers, 64u);
    ff_dims[0] = 52u; // akin to 3328 < 4096
    ff_dims[1] = 62u; // akin to 3968 < 4096
    ff_dims[2] = 60u; // akin to 3840 < 4096
    ff_dims[3] = 58u; // akin to 3712 < 4096
    ff_dims[6] = 62u; // akin to 3968 < 4096

    std::unordered_map<uint32_t, uint32_t> sub_map;
    for (uint32_t l = 0; l < kLayers; ++l) sub_map[ckpt_layers[l]] = l;

    auto make_delta_st = [&](uint32_t seed, bool four_scale, bool unnarrowed_layer0 = false,
                             bool force_f32 = false, float amp = 0.14f) -> std::vector<uint8_t> {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-amp, amp);
        std::vector<uint8_t> payload;
        std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"},";
        bool first = true;
        auto add_tensor = [&](uint32_t ckpt_l, const char* suffix, uint32_t dim, const char* dtype) {
            const size_t n = static_cast<size_t>(E) * static_cast<size_t>(dim);
            const size_t b0 = payload.size();
            if (std::strcmp(dtype, "F16") == 0) {
                payload.resize(b0 + n * 2);
                for (size_t i = 0; i < n; ++i) {
                    const uint16_t h = f32_to_fp16_rn_clamped(dist(rng));
                    std::memcpy(payload.data() + b0 + i * 2, &h, 2);
                }
            } else if (std::strcmp(dtype, "BF16") == 0) {
                payload.resize(b0 + n * 2);
                for (size_t i = 0; i < n; ++i) {
                    const uint16_t b = f32_to_bf16_trunc(dist(rng));
                    std::memcpy(payload.data() + b0 + i * 2, &b, 2);
                }
            } else {
                payload.resize(b0 + n * 4);
                for (size_t i = 0; i < n; ++i) {
                    const float v = dist(rng);
                    std::memcpy(payload.data() + b0 + i * 4, &v, 4);
                }
            }
            const size_t b1 = payload.size();
            if (!first) hdr += ",";
            first = false;
            hdr += "\"exl3_gains." + std::to_string(ckpt_l) + "." + suffix +
                   "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
                   std::to_string(E) + "," + std::to_string(dim) +
                   "],\"data_offsets\":[" + std::to_string(b0) + "," + std::to_string(b1) + "]}";
        };
        for (uint32_t l = 0; l < kLayers; ++l) {
            const char* dt = force_f32 ? "F32" : ((l % 3 == 0) ? "F16" : ((l % 3 == 1) ? "BF16" : "F32"));
            add_tensor(ckpt_layers[l], "theta_suh1", L, dt);
            add_tensor(ckpt_layers[l], "theta_svh2", L, dt);
            if (four_scale) {
                const uint32_t ff = (unnarrowed_layer0 && l == 0) ? 64u : ff_dims[l];
                add_tensor(ckpt_layers[l], "theta_svh1", ff, dt);
                add_tensor(ckpt_layers[l], "theta_suh2", ff, dt);
            }
        }
        hdr += "}";
        return build_safetensors_blob(hdr, payload);
    };

    OpDiagDelta d0_2s, d1_4s, d2_4s, d_unnarrowed;
    std::string err;
    const auto b0 = make_delta_st(101, false, false, false, 0.14f);
    const auto b1 = make_delta_st(202, true,  false, false, 0.14f);
    const auto b2 = make_delta_st(303, true,  false, true,  0.14f);
    const auto bu = make_delta_st(404, true,  true,  false, 0.05f);
    CHECK(load_opdiag_delta_safetensors_bytes(b0.data(), b0.size(), d0_2s, 0.25f, &err));
    CHECK(load_opdiag_delta_safetensors_bytes(b1.data(), b1.size(), d1_4s, 0.25f, &err));
    CHECK(load_opdiag_delta_safetensors_bytes(b2.data(), b2.size(), d2_4s, 0.25f, &err));
    CHECK(load_opdiag_delta_safetensors_bytes(bu.data(), bu.size(), d_unnarrowed, 0.25f, &err));
    CHECK(d0_2s.num_tensors == 56u && !d0_2s.has_4_scales);
    CHECK(d1_4s.num_tensors == 112u && d1_4s.has_4_scales && d1_4s.max_ff_dim == 64u);
    CHECK(d2_4s.num_tensors == 112u && d2_4s.has_4_scales);

    // Build shadow with mixed VRAM-like experts (dev ptrs) and RAM-cached experts (nullptr on e==3).
    std::mt19937 srng(777);
    std::uniform_real_distribution<float> sdist(0.25f, 2.5f);
    std::vector<uint32_t> e_per_layer(kLayers, E);
    OpDiagShadowState shadow;
    shadow.configure(e_per_layer, L);
    CHECK(shadow.configure_ff_shadow(ff_dims));

    std::vector<std::vector<uint16_t>> base_vecs(kLayers * E * 4);
    std::vector<std::vector<uint16_t>> sim_vecs(kLayers * E * 4);
    auto vec_idx = [](uint32_t l, uint32_t e, OpDiagScaleKind k) {
        return (static_cast<size_t>(l) * E + e) * 4 + static_cast<size_t>(k);
    };
    for (uint32_t l = 0; l < kLayers; ++l) {
        const uint32_t ff = ff_dims[l];
        for (uint32_t e = 0; e < E; ++e) {
            for (int ki = 0; ki < 4; ++ki) {
                const auto kind = static_cast<OpDiagScaleKind>(ki);
                const size_t dim = opdiag_is_ff_kind(kind) ? ff : L;
                auto& bv = base_vecs[vec_idx(l, e, kind)];
                bv.resize(dim);
                for (size_t i = 0; i < dim; ++i) {
                    const float sgn = ((srng() & 1u) != 0u) ? 1.0f : -1.0f;
                    bv[i] = f32_to_fp16_rn_clamped(sgn * sdist(srng));
                }
                sim_vecs[vec_idx(l, e, kind)] = bv;
            }
            const bool is_ram_only = (e == 3u);
            CHECK(shadow.capture_expert(
                l, e,
                base_vecs[vec_idx(l, e, OpDiagScaleKind::Suh1)].data(),
                base_vecs[vec_idx(l, e, OpDiagScaleKind::Svh2)].data(),
                is_ram_only ? nullptr : sim_vecs[vec_idx(l, e, OpDiagScaleKind::Suh1)].data(),
                is_ram_only ? nullptr : sim_vecs[vec_idx(l, e, OpDiagScaleKind::Svh2)].data()));
            CHECK(shadow.capture_expert_ff(
                l, e,
                base_vecs[vec_idx(l, e, OpDiagScaleKind::Svh1)].data(),
                base_vecs[vec_idx(l, e, OpDiagScaleKind::Suh2)].data(),
                is_ram_only ? nullptr : sim_vecs[vec_idx(l, e, OpDiagScaleKind::Svh1)].data(),
                is_ram_only ? nullptr : sim_vecs[vec_idx(l, e, OpDiagScaleKind::Suh2)].data()));
        }
    }
    shadow.finalize_capture();
    shadow.finalize_ff_capture();
    CHECK(shadow.ff_ready());

    // Narrowing validation: strict mode rejects 64 != 52; explicit prefix-slice clamps cleanly to 52.
    std::vector<OpDiagShadowState::UploadItem> uploads;
    std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots> un_slots{};
    un_slots[0] = OpDiagDeltaActiveSlot{&d_unnarrowed, 1.0f};
    CHECK(!shadow.recompose_delta_slots(un_slots, 0.25f, &sub_map, uploads, nullptr, 0, false, &err));
    CHECK(shadow.dirty_vector_count() == 0);
    CHECK(shadow.recompose_delta_slots(un_slots, 0.25f, &sub_map, uploads, nullptr, 0, true, &err));
    CHECK(uploads.size() == kLayers * E * 4);
    for (const auto& u : uploads) {
        if (u.layer_idx == 0 && opdiag_is_ff_kind(u.kind)) {
            CHECK(u.bytes == size_t(52) * sizeof(uint16_t));
        }
    }
    // Reset back to base before 1,000x hot-swap test.
    std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots> empty_slots{};
    CHECK(shadow.recompose_delta_slots(empty_slots, 0.25f, &sub_map, uploads, nullptr, 0, false, &err));
    CHECK(shadow.dirty_vector_count() == 0);
    CHECK(shadow.ram_override_bytes() == 0);

    // Build golden snapshots for 3 configs + base (-1).
    auto make_slots = [&](int cfg) {
        std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots> s{};
        if (cfg == 0) {
            s[0] = {&d0_2s, 1.0f};
        } else if (cfg == 1) {
            s[0] = {&d0_2s, 0.8f};
            s[1] = {&d1_4s, 1.0f};
        } else if (cfg == 2) {
            s[0] = {&d0_2s, 1.0f};
            s[1] = {&d1_4s, 1.0f};
            s[2] = {&d2_4s, 1.0f}; // max raw sum up to 0.42 > 0.25 -> exercises hard clamp!
        }
        return s;
    };
    auto apply_cfg = [&](int cfg) -> bool {
        auto s = make_slots(cfg);
        if (!shadow.recompose_delta_slots(s, 0.25f, &sub_map, uploads, nullptr, 0, false, &err)) {
            return false;
        }
        for (const auto& u : uploads) {
            if (u.dev_dst != nullptr) std::memcpy(u.dev_dst, u.host_src, u.bytes);
        }
        return true;
    };

    std::vector<std::vector<std::vector<uint16_t>>> golden(3);
    for (int c = 0; c < 3; ++c) {
        CHECK(apply_cfg(c));
        golden[static_cast<size_t>(c)] = sim_vecs;
    }
    // Check RAM-cached expert e==3 has active override when cfg==2.
    CHECK(shadow.ram_override_ptr(0, 3, OpDiagScaleKind::Suh1) != nullptr);
    CHECK(shadow.ram_override_ptr(0, 3, OpDiagScaleKind::Svh1) != nullptr);

    // 1,000 randomized hot-swaps -> 0 ULP drift!
    std::mt19937 crng(999);
    std::uniform_int_distribution<int> cdist(-1, 2);
    int drift_mismatches = 0;
    for (int step = 0; step < 1000; ++step) {
        const int cfg = (step == 999) ? -1 : cdist(crng);
        CHECK(apply_cfg(cfg));
        if (cfg == -1) {
            CHECK(shadow.dirty_vector_count() == 0);
            CHECK(shadow.ram_override_bytes() == 0);
            CHECK(shadow.ram_override_ptr(0, 3, OpDiagScaleKind::Suh1) == nullptr);
        }
        if ((step % 50) == 0 || step == 999) {
            const auto& exp = (cfg < 0) ? base_vecs : golden[static_cast<size_t>(cfg)];
            for (size_t i = 0; i < sim_vecs.size(); ++i) {
                if (sim_vecs[i] != exp[i]) ++drift_mismatches;
            }
        }
    }
    CHECK(drift_mismatches == 0);

    // Verify transactional rollback on bad slot (active state & dirty flags preserved).
    CHECK(apply_cfg(2));
    const size_t dirty_before = shadow.dirty_vector_count();
    const auto vram_before = sim_vecs;
    auto bad_slots = make_slots(2);
    bad_slots[2].scale = std::numeric_limits<float>::quiet_NaN();
    CHECK(!shadow.recompose_delta_slots(bad_slots, 0.25f, &sub_map, uploads, nullptr, 0, false, &err));
    CHECK(shadow.dirty_vector_count() == dirty_before);
    CHECK(sim_vecs == vram_before);

    // Bad unmapped checkpoint layer in sub_map -> rejected transactionally.
    OpDiagDelta d_bad_layer;
    const auto bad_layer_blob = build_safetensors_blob(
        "{\"exl3_gains.99.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[4,32],\"data_offsets\":[0,256]}}",
        std::vector<uint8_t>(256, 0));
    CHECK(load_opdiag_delta_safetensors_bytes(bad_layer_blob.data(), bad_layer_blob.size(), d_bad_layer, 0.25f, &err));
    bad_slots = make_slots(2);
    bad_slots[2] = {&d_bad_layer, 1.0f};
    CHECK(!shadow.recompose_delta_slots(bad_slots, 0.25f, &sub_map, uploads, nullptr, 0, false, &err));
    CHECK(shadow.dirty_vector_count() == dirty_before);

    // Delta FF smaller than pool narrowed FF_l -> rejected.
    OpDiagDelta d_too_small;
    const auto small_blob = build_safetensors_blob(
        "{\"exl3_gains.5.theta_svh1\":{\"dtype\":\"F16\",\"shape\":[4,48],\"data_offsets\":[0,384]}}",
        std::vector<uint8_t>(384, 0));
    CHECK(load_opdiag_delta_safetensors_bytes(small_blob.data(), small_blob.size(), d_too_small, 0.25f, &err));
    bad_slots = make_slots(2);
    bad_slots[2] = {&d_too_small, 1.0f};
    CHECK(!shadow.recompose_delta_slots(bad_slots, 0.25f, &sub_map, uploads, nullptr, 0, true, &err));
    CHECK(shadow.dirty_vector_count() == dirty_before);

    std::printf("  PASS (112 tensors, F16/BF16/F32, 5 narrowed layers, RAM overrides, 1,000 swaps 0-ULP drift, rollback)\n");
}

// ----------------------------------------------------------------------------
// Test 8: Strict rejection of corrupted / NaN / Inf / mismatched delta files
// ----------------------------------------------------------------------------
void test_delta_safetensors_rejections() {
    std::printf("[Test 8] Strict rejection of corrupted/NaN/Inf/mismatched delta safetensors...\n");
    OpDiagDelta out;
    std::string err;

    // Missing file, too small, zero hdr_len, truncated header, truncated payload, trailing JSON.
    CHECK(!load_opdiag_delta_safetensors("/tmp/does_not_exist_opdiag_12345.safetensors", out, 0.25f, &err));
    CHECK(!load_opdiag_delta_safetensors_bytes(nullptr, 0, out, 0.25f, &err));
    const std::vector<uint8_t> tiny(4, 0);
    CHECK(!load_opdiag_delta_safetensors_bytes(tiny.data(), tiny.size(), out, 0.25f, &err));
    const std::vector<uint8_t> zero_hdr(8, 0);
    CHECK(!load_opdiag_delta_safetensors_bytes(zero_hdr.data(), zero_hdr.size(), out, 0.25f, &err));

    const std::string ok_hdr = "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
    const auto ok_blob = build_safetensors_blob(ok_hdr, std::vector<uint8_t>(16, 0));
    CHECK(load_opdiag_delta_safetensors_bytes(ok_blob.data(), ok_blob.size(), out, 0.25f, &err));
    CHECK(!load_opdiag_delta_safetensors_bytes(ok_blob.data(), ok_blob.size() - 1, out, 0.25f, &err)); // truncated payload
    CHECK(!load_opdiag_delta_safetensors_bytes(ok_blob.data(), 12, out, 0.25f, &err)); // truncated header
    CHECK(!load_opdiag_delta_safetensors_bytes(ok_blob.data(), ok_blob.size(), out, 0.0f, &err)); // invalid clamp
    CHECK(!load_opdiag_delta_safetensors_bytes(ok_blob.data(), ok_blob.size(), out, std::numeric_limits<float>::quiet_NaN(), &err));

    // Trailing JSON garbage, bad tensor name, 1-D shape, dup key, wrong dtype, wrong byte size.
    auto bad_tail = build_safetensors_blob(ok_hdr + "x", std::vector<uint8_t>(16, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(bad_tail.data(), bad_tail.size(), out, 0.25f, &err));
    auto bad_name = build_safetensors_blob(
        "{\"bad.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}",
        std::vector<uint8_t>(16, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(bad_name.data(), bad_name.size(), out, 0.25f, &err));
    auto bad_1d = build_safetensors_blob(
        "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[8],\"data_offsets\":[0,16]}}",
        std::vector<uint8_t>(16, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(bad_1d.data(), bad_1d.size(), out, 0.25f, &err));
    auto bad_dup = build_safetensors_blob(
        "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]},"
        "\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}",
        std::vector<uint8_t>(16, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(bad_dup.data(), bad_dup.size(), out, 0.25f, &err));
    auto bad_dt = build_safetensors_blob(
        "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"I32\",\"shape\":[2,4],\"data_offsets\":[0,32]}}",
        std::vector<uint8_t>(32, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(bad_dt.data(), bad_dt.size(), out, 0.25f, &err));
    auto bad_sz = build_safetensors_blob(
        "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,14]}}",
        std::vector<uint8_t>(16, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(bad_sz.data(), bad_sz.size(), out, 0.25f, &err));

    // Shape mismatches: num_experts, latent_dim, and svh1/suh2 FF dim at same layer.
    auto mm_e = build_safetensors_blob(
        "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]},"
        "\"exl3_gains.5.theta_svh2\":{\"dtype\":\"F16\",\"shape\":[3,4],\"data_offsets\":[16,40]}}",
        std::vector<uint8_t>(40, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(mm_e.data(), mm_e.size(), out, 0.25f, &err));
    auto mm_l = build_safetensors_blob(
        "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]},"
        "\"exl3_gains.5.theta_svh2\":{\"dtype\":\"F16\",\"shape\":[2,8],\"data_offsets\":[16,48]}}",
        std::vector<uint8_t>(48, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(mm_l.data(), mm_l.size(), out, 0.25f, &err));
    auto mm_ff = build_safetensors_blob(
        "{\"exl3_gains.5.theta_svh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]},"
        "\"exl3_gains.5.theta_suh2\":{\"dtype\":\"F16\",\"shape\":[2,8],\"data_offsets\":[16,48]}}",
        std::vector<uint8_t>(48, 0));
    CHECK(!load_opdiag_delta_safetensors_bytes(mm_ff.data(), mm_ff.size(), out, 0.25f, &err));

    // NaN / +Inf / -Inf rejection in F16, BF16, and F32.
    for (uint16_t bad_h : {uint16_t(0x7E00u), uint16_t(0x7C00u), uint16_t(0xFC00u)}) {
        std::vector<uint8_t> pl(16, 0);
        std::memcpy(pl.data() + 4, &bad_h, 2);
        auto bl = build_safetensors_blob(ok_hdr, pl);
        CHECK(!load_opdiag_delta_safetensors_bytes(bl.data(), bl.size(), out, 0.25f, &err));
    }
    const std::string bf16_hdr = "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
    for (uint16_t bad_b : {uint16_t(0x7FC0u), uint16_t(0x7F80u), uint16_t(0xFF80u)}) {
        std::vector<uint8_t> pl(16, 0);
        std::memcpy(pl.data() + 2, &bad_b, 2);
        auto bl = build_safetensors_blob(bf16_hdr, pl);
        CHECK(!load_opdiag_delta_safetensors_bytes(bl.data(), bl.size(), out, 0.25f, &err));
    }
    const std::string f32_hdr = "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]}}";
    for (float bad_f : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        std::vector<uint8_t> pl(32, 0);
        std::memcpy(pl.data() + 8, &bad_f, 4);
        auto bl = build_safetensors_blob(f32_hdr, pl);
        CHECK(!load_opdiag_delta_safetensors_bytes(bl.data(), bl.size(), out, 0.25f, &err));
    }

    std::printf("  PASS (all header/shape/dtype/truncation/NaN/Inf rejections)\n");
}

// ----------------------------------------------------------------------------
// Test 9: P1-2 prefix-spill identity XOR, outer_limit clamp & ff_shadow_bytes
// ----------------------------------------------------------------------------
void test_prefix_seed_xor_outer_limit_and_ff_bytes() {
    std::printf("[Test 9] Prefix-spill seed XOR, outer_limit clamp & ff_shadow_bytes...\n");

    // 1. Dormant OP-Diag status MUST yield 0ULL (100% bit-exact unchanged prefix hash).
    OpDiagPoolStatus st{};
    CHECK(compute_opdiag_prefix_seed_xor(st) == 0ULL);
    st.enabled = true;
    CHECK(compute_opdiag_prefix_seed_xor(st) == 0ULL);
    st.slots[0].active = true;
    st.slots[0].scale = 0.0f;
    st.slots[0].content_hash = 0x123456789ABCDEF0ULL;
    st.slots[0].clamp_limit = 0.25f;
    CHECK(compute_opdiag_prefix_seed_xor(st) == 0ULL);
    st.slots[0].scale = -0.0f;
    CHECK(compute_opdiag_prefix_seed_xor(st) == 0ULL);

    // 2. Active slot yields non-zero XOR; changing slot/content_hash/scale/clamp alters it.
    st.slots[0].scale = 1.0f;
    const uint64_t x0 = compute_opdiag_prefix_seed_xor(st);
    CHECK(x0 != 0ULL);

    auto st_diff_hash = st;
    st_diff_hash.slots[0].content_hash ^= 1ULL;
    CHECK(compute_opdiag_prefix_seed_xor(st_diff_hash) != x0);

    auto st_diff_scale = st;
    st_diff_scale.slots[0].scale = 0.5f;
    CHECK(compute_opdiag_prefix_seed_xor(st_diff_scale) != x0);

    auto st_diff_clamp = st;
    st_diff_clamp.slots[0].clamp_limit = 0.12f;
    CHECK(compute_opdiag_prefix_seed_xor(st_diff_clamp) != x0);

    OpDiagPoolStatus st_slot1{};
    st_slot1.enabled = true;
    st_slot1.slots[1] = st.slots[0];
    CHECK(compute_opdiag_prefix_seed_xor(st_slot1) != x0);

    // Verify dormant XOR leaves seed unchanged while active changes it.
    const uint64_t base_seed = 0xDEADBEEFCAFEBABEULL;
    OpDiagPoolStatus dormant{};
    CHECK((base_seed ^ compute_opdiag_prefix_seed_xor(dormant)) == base_seed);
    CHECK((base_seed ^ x0) != base_seed);

    // 3. Raw safetensors payload content_hash sensitivity & sibling .json outer_limit clamp.
    const std::string hdr = "{\"exl3_gains.5.theta_suh1\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
    std::vector<uint8_t> pl_a(16, 0);
    std::vector<uint8_t> pl_b(16, 0);
    const uint16_t one_eighth = f32_to_fp16_rn_clamped(0.125f);
    std::memcpy(pl_b.data(), &one_eighth, 2);
    const auto blob_a = build_safetensors_blob(hdr, pl_a);
    const auto blob_b = build_safetensors_blob(hdr, pl_b);

    OpDiagDelta da, db;
    std::string err;
    CHECK(load_opdiag_delta_safetensors_bytes(blob_a.data(), blob_a.size(), da, 0.25f, &err));
    CHECK(load_opdiag_delta_safetensors_bytes(blob_b.data(), blob_b.size(), db, 0.25f, &err));
    CHECK(da.content_hash == opdiag_fnv1a_64(pl_a.data(), pl_a.size()));
    CHECK(db.content_hash == opdiag_fnv1a_64(pl_b.data(), pl_b.size()));
    CHECK(da.content_hash != db.content_hash);

    // Test outer_limit tightening from sibling .json (0.12 < 0.25 -> 0.12; 0.50 > 0.25 -> 0.25).
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string st_path = (tmp_dir / "opdiag_outer_limit_test.safetensors").string();
    const std::string js_path = (tmp_dir / "opdiag_outer_limit_test.json").string();
    auto write_file = [](const std::string& p, const void* data, size_t n) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    };
    write_file(st_path, blob_b.data(), blob_b.size());

    // Without sibling .json
    std::filesystem::remove(js_path);
    OpDiagDelta d_nojs;
    CHECK(load_opdiag_delta_safetensors(st_path, d_nojs, 0.25f, &err));
    CHECK(!d_nojs.has_json_metadata);
    CHECK(std::fabs(d_nojs.clamp_limit - 0.25f) <= 1e-6f);

    // With outer_limit = 0.12 (< clamp_limit 0.25) -> clamped to 0.12
    const std::string js_tight = "{\"outer_limit\": 0.12, \"scales\": 2}";
    write_file(js_path, js_tight.data(), js_tight.size());
    OpDiagDelta d_tight;
    CHECK(load_opdiag_delta_safetensors(st_path, d_tight, 0.25f, &err));
    CHECK(d_tight.has_json_metadata);
    CHECK(std::fabs(d_tight.outer_limit - 0.12f) <= 1e-6f);
    CHECK(std::fabs(d_tight.clamp_limit - 0.12f) <= 1e-6f);
    CHECK(d_tight.content_hash == db.content_hash);

    // With outer_limit = 0.50 (> clamp_limit 0.25) -> stays 0.25 (never widens)
    const std::string js_wide = "{\"outer_limit\": 0.50, \"scales\": 4}";
    write_file(js_path, js_wide.data(), js_wide.size());
    OpDiagDelta d_wide;
    CHECK(load_opdiag_delta_safetensors(st_path, d_wide, 0.25f, &err));
    CHECK(d_wide.has_json_metadata);
    CHECK(std::fabs(d_wide.outer_limit - 0.50f) <= 1e-6f);
    CHECK(std::fabs(d_wide.clamp_limit - 0.25f) <= 1e-6f);

    std::filesystem::remove(st_path);
    std::filesystem::remove(js_path);

    // 4. Verify outer_limit tightening (d_tight.clamp_limit == 0.12f) is actually
    //    enforced during GPU/host recomposition even when global clamp_limit == 0.25f!
    {
        OpDiagShadowState cshadow;
        cshadow.configure({2}, 4u);
        std::vector<uint16_t> base_ones(4u, f32_to_fp16_rn_clamped(1.0f));
        std::vector<uint16_t> dev_s0(4u, 0), dev_s1(4u, 0), dev_s2(4u, 0), dev_s3(4u, 0);
        CHECK(cshadow.capture_expert(0, 0, base_ones.data(), base_ones.data(), dev_s0.data(), dev_s1.data()));
        CHECK(cshadow.capture_expert(0, 1, base_ones.data(), base_ones.data(), dev_s2.data(), dev_s3.data()));
        cshadow.finalize_capture();

        // d_tight has non-zero positive/negative values; scale=100.0f saturates above both 0.12 and 0.25.
        std::unordered_map<uint32_t, uint32_t> smap{{5u, 0u}};
        std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots> cslots{};
        cslots[0] = OpDiagDeltaActiveSlot{&d_tight, 100.0f};
        std::vector<OpDiagShadowState::UploadItem> cuploads;
        CHECK(cshadow.recompose_delta_slots(cslots, 0.25f, &smap, cuploads, nullptr, 0, false, &err));
        CHECK(!cuploads.empty());
        const uint16_t exp_pos_012 = opdiag_recompose_scalar_clamped(base_ones[0], 0.12f, 0.12f);
        const uint16_t exp_neg_012 = opdiag_recompose_scalar_clamped(base_ones[0], -0.12f, 0.12f);
        const uint16_t exp_pos_025 = opdiag_recompose_scalar_clamped(base_ones[0], 0.25f, 0.25f);
        CHECK(exp_pos_012 != exp_pos_025);
        int checked_clamped = 0;
        for (const auto& u : cuploads) {
            for (size_t i = 0; i < u.bytes / sizeof(uint16_t); ++i) {
                const uint16_t got = u.host_src[i];
                if (got != base_ones[0]) {
                    CHECK(got == exp_pos_012 || got == exp_neg_012);
                    ++checked_clamped;
                }
            }
        }
        CHECK(checked_clamped > 0);
    }

    // 5. OpDiagPoolStatus::ff_shadow_bytes field mirrors ff_base_shadow_bytes().
    OpDiagShadowState shadow;
    shadow.configure({2}, 16u);
    CHECK(shadow.configure_ff_shadow({32u}));
    OpDiagPoolStatus pst{};
    pst.ff_shadow_bytes = shadow.ff_base_shadow_bytes();
    CHECK(pst.ff_shadow_bytes == size_t(2) * 2ULL * 32ULL * sizeof(uint16_t));
    CHECK(pst.ff_shadow_bytes == 256ULL);

    std::printf("  PASS (dormant=0, active!=0, hash/scale/clamp/slot sensitive, outer_limit clamp, ff_shadow_bytes)\n");
}

} // namespace

int main() {
    test_base_identity_and_fp16_roundtrip();
    test_10k_hot_swaps_zero_drift();
    test_cap_signs_and_loaders();
    test_core_v6_scale_and_perf();
    test_transactional_pending_dirty_state();
    test_real_phase_b1_safetensors();
    test_4scale_narrowed_ff_and_1k_swaps();
    test_delta_safetensors_rejections();
    test_prefix_seed_xor_outer_limit_and_ff_bytes();

    std::printf("\nSUMMARY: %d checks passed, %d failed\n", g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0) ? 0 : 1;
}
