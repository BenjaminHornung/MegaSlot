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
    de.indices = {5};
    de.values_f32 = {0.1f};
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

} // namespace

int main() {
    test_base_identity_and_fp16_roundtrip();
    test_10k_hot_swaps_zero_drift();
    test_cap_signs_and_loaders();
    test_core_v6_scale_and_perf();
    test_transactional_pending_dirty_state();

    std::printf("\nSUMMARY: %d checks passed, %d failed\n", g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0) ? 0 : 1;
}
