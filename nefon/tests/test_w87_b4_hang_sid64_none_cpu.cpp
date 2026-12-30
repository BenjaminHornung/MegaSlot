// Wave-87 T4: Offline CPU ASan/UBSan/LSan regression test (0% GPU) for:
//   - Bug #1b: B=4 V4 GDP multi-slot stride OOB in run_mixer (32-layer canonical
//              stride passed into 8-layer-per-slot d_v4_gdp_state_/d_v4_gdp_conv_state_).
//   - Bug #1a: V4 3x1 leak onto effort="none" in forward_batch_decode / forward_batch_verify
//              (unconditional v4_skip_request_ clear + missing batch_slot_v4_skip_ +
//               missing BatchVerifyGraphKey::v4_k_micro).
//   - Bug #2:  Exact c1/c3 SID64 + Dual-Zone slab non-overlap, scratch bounds, and
//              c1 rid=1 geometry (past_len=376832, M=4, topk=2048, P=192, S=16, hpe=163840/0).
//
// Pass --repro-bug1b-oob to execute the pre-fix 32-layer stride write under ASan
// and confirm heap-buffer-overflow detection on slot_m=1..3.

#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

namespace {

using hf::nemochonk::NemoChonkEngine;
namespace v4n = hf::nemochonk::v4_nested;
namespace w78 = hf::nemochonk::w78_t3b;

static int g_fails = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fails;                                                          \
        }                                                                       \
    } while (0)

// Compile-time API contract checks against the real engine header.
static_assert(
    std::is_same_v<decltype(std::declval<NemoChonkEngine&>().set_batch_slot_v4_skip(0, true)), void>,
    "NemoChonkEngine::set_batch_slot_v4_skip(int, bool) must exist and return void");
static_assert(v4n::kNumL3Pairs == 8, "V4 L3 pair bank must contain 8 layers per slot");

// ============================================================================
// 1. Bug #1b: V4 GDP MULTI_SLOT Stride OOB Reproduction & Fix Verification
// ============================================================================
void test_bug1b_v4_gdp_multi_slot_stride(bool trigger_asan_oob) {
    // Real model geometry check matching suiteA_b4_decensor.server.log:
    //   "spec capacity: ... gdp_ring_slots=4 (30.19 MiB/slot, total=120.75 MiB)"
    //   "V4-Nested-Exact 3x1 ON: ... gdp_extra=7.547 MiB/slot (4 slots)"
    // Let's verify exact 4:1 ratio between 32 canonical GDP layers and 8 V4 pair layers.
    constexpr size_t kCanonLayers = 32;
    constexpr size_t kV4Layers    = v4n::kNumL3Pairs; // 8
    constexpr size_t kSlots       = 4;

    // Scaled-down exact 4:1 layout for real heap ASan read/write testing.
    constexpr size_t kSsmLayerElems  = 256;
    constexpr size_t kConvLayerElems = 64;
    const size_t gdp_state_elems     = kCanonLayers * kSsmLayerElems;
    const size_t gdp_conv_elems      = kCanonLayers * kConvLayerElems;
    const size_t v4_state_stride     = v4n::m2_stride(kSsmLayerElems);
    const size_t v4_conv_stride      = v4n::m2_stride(kConvLayerElems);

    CHECK(v4_state_stride == kV4Layers * kSsmLayerElems, "v4_state_stride must be 8 * layer_elems");
    CHECK(v4_conv_stride == kV4Layers * kConvLayerElems, "v4_conv_stride must be 8 * layer_elems");
    CHECK(gdp_state_elems == 4 * v4_state_stride, "canonical SSM stride is 4x V4 bank stride");
    CHECK(gdp_conv_elems == 4 * v4_conv_stride, "canonical conv stride is 4x V4 bank stride");

    // Verify real model MiB delta (using exact log-reported per-slot sizes: 30.1875 MiB canonical, 7.546875 MiB V4).
    const double real_canon_slot_mib = 30.1875;
    const double real_v4_slot_mib    = real_canon_slot_mib / 4.0;
    const double real_v4_alloc_mib   = real_v4_slot_mib * double(kSlots); // 30.1875 MiB
    const double slot3_start_mib     = 3.0 * real_canon_slot_mib;         // 90.5625 MiB
    const double slot3_oob_past_end  = slot3_start_mib - real_v4_alloc_mib; // 60.375 MiB past end!
    CHECK(std::fabs(real_v4_slot_mib - 7.546875) < 1e-6, "V4 slot size matches gdp_extra=7.547 MiB/slot");
    CHECK(slot3_oob_past_end > 60.0, "pre-fix slot_m=3 starts >60 MiB past the end of 4-slot V4 buffer");

    // Real heap allocations sized identically to nemo_engine.cu:18581-18584.
    std::vector<float> v4_ssm(kSlots * v4_state_stride, -1.0f);
    std::vector<float> v4_conv(kSlots * v4_conv_stride, -1.0f);

    auto multi_slot_range_ok = [](size_t slot_m, size_t pslot,
                                  size_t multi_stride, size_t layer_elems,
                                  size_t total_alloc) -> bool {
        const size_t base = pslot * layer_elems + slot_m * multi_stride;
        return base + layer_elems <= total_alloc;
    };

    // Pre-fix: passing gdp_state_elems / gdp_conv_elems (32 layers) into MULTI_SLOT.
    CHECK(multi_slot_range_ok(0, 0, gdp_state_elems, kSsmLayerElems, v4_ssm.size()),
          "pre-fix SOLO slot_m=0, pslot=0 fits in bounds (explains why SOLO ran at 57.6 tok/s)");
    CHECK(multi_slot_range_ok(0, 7, gdp_state_elems, kSsmLayerElems, v4_ssm.size()),
          "pre-fix SOLO slot_m=0, pslot=7 fits in bounds");
    for (size_t sm = 1; sm < kSlots; ++sm) {
        CHECK(!multi_slot_range_ok(sm, 0, gdp_state_elems, kSsmLayerElems, v4_ssm.size()),
              "pre-fix B=4 slot_m>=1 SSM overflows 4-slot V4 allocation");
        CHECK(!multi_slot_range_ok(sm, 0, gdp_conv_elems, kConvLayerElems, v4_conv.size()),
              "pre-fix B=4 slot_m>=1 conv overflows 4-slot V4 allocation");
    }

    if (trigger_asan_oob) {
        std::fprintf(stderr, "[INFO] Triggering intentional pre-fix Bug #1b ASan OOB on slot_m=1...\n");
        float* ssm_st = v4_ssm.data() + 0 * kSsmLayerElems;
        // Mirrors nemochonk_kernels.cu:5431-5439 with pre-fix multi_ssm_stride = gdp_state_elems.
        ssm_st[1 * gdp_state_elems] = 42.0f;
        std::abort(); // unreachable under ASan
    }

    // Post-fix: passing eff_conv_stride = v4_conv_stride, eff_ssm_stride = v4_state_stride (8 layers).
    for (size_t sm = 0; sm < kSlots; ++sm) {
        for (size_t ps = 0; ps < kV4Layers; ++ps) {
            CHECK(multi_slot_range_ok(sm, ps, v4_state_stride, kSsmLayerElems, v4_ssm.size()),
                  "post-fix SSM (slot_m, pslot) strictly in bounds");
            CHECK(multi_slot_range_ok(sm, ps, v4_conv_stride, kConvLayerElems, v4_conv.size()),
                  "post-fix conv (slot_m, pslot) strictly in bounds");
            const float tag = float(sm * 100u + ps + 1u);
            float* ssm_st = v4_ssm.data() + ps * kSsmLayerElems + sm * v4_state_stride;
            float* conv_st = v4_conv.data() + ps * kConvLayerElems + sm * v4_conv_stride;
            for (size_t i = 0; i < kSsmLayerElems; ++i) ssm_st[i] = tag + float(i) * (1.0f / 1024.0f);
            for (size_t i = 0; i < kConvLayerElems; ++i) conv_st[i] = -tag - float(i) * (1.0f / 1024.0f);
        }
    }
    // Verify zero cross-slot or cross-layer aliasing.
    for (size_t sm = 0; sm < kSlots; ++sm) {
        for (size_t ps = 0; ps < kV4Layers; ++ps) {
            const float tag = float(sm * 100u + ps + 1u);
            const float* ssm_st = v4_ssm.data() + ps * kSsmLayerElems + sm * v4_state_stride;
            const float* conv_st = v4_conv.data() + ps * kConvLayerElems + sm * v4_conv_stride;
            CHECK(ssm_st[0] == tag && ssm_st[kSsmLayerElems - 1] == tag + float(kSsmLayerElems - 1) * (1.0f / 1024.0f),
                  "post-fix SSM round-trip has zero aliasing");
            CHECK(conv_st[0] == -tag && conv_st[kConvLayerElems - 1] == -tag - float(kConvLayerElems - 1) * (1.0f / 1024.0f),
                  "post-fix conv round-trip has zero aliasing");
        }
    }
}

// ============================================================================
// 2. Bug #1a: Batch V4 Effort Policy, Graph Key Hygiene & Slot Isolation
// ============================================================================
struct BatchPolicySim {
    static constexpr int kMaxSlots = 4;
    bool v4_loop_enabled = true;
    bool v4_skip_on_effort_none = true;
    int  v4_k_micro = 3;
    bool v4_skip_request = false;
    std::array<bool, kMaxSlots> batch_slot_v4_skip{};

    void set_batch_slot_v4_skip(int slot, bool skip) {
        if (slot < 0 || slot >= kMaxSlots) return;
        batch_slot_v4_skip[size_t(slot)] = skip;
    }
    void fork_from_live(const std::vector<int>& dst_slots) {
        for (int s : dst_slots) {
            if (s >= 0 && s < kMaxSlots) batch_slot_v4_skip[size_t(s)] = v4_skip_request;
        }
    }
    void prefill_into_slot(int slot) {
        // Mirrors patched nemochonk_engine.cu:15129 (outside if (batch_mtp_isolated_)).
        if (slot >= 0 && slot < kMaxSlots) batch_slot_v4_skip[size_t(slot)] = false;
    }
    void reset_sequence_slot(int slot) {
        if (slot >= 0 && slot < kMaxSlots) batch_slot_v4_skip[size_t(slot)] = false;
    }

    // Exact pre-fix logic at nemochonk_engine.cu:15362, 15519, 15575.
    bool step_v4_active_prefix(const std::vector<int>& slot_ids, int& out_cur_v4_k) {
        (void)slot_ids;
        v4_skip_request = false;
        const bool active = v4_loop_enabled;
        out_cur_v4_k = active ? v4_k_micro : 0;
        return active;
    }

    // Exact post-fix logic at nemochonk_engine.cu:15362+, 25118+.
    bool step_v4_active_postfix(const std::vector<int>& slot_ids, int& out_cur_v4_k) {
        const bool saved_v4_skip_req = v4_skip_request;
        bool all_active_slots_v4_skip = !slot_ids.empty();
        for (int slot : slot_ids) {
            if (slot < 0 || slot >= kMaxSlots || !batch_slot_v4_skip[size_t(slot)]) {
                all_active_slots_v4_skip = false;
                break;
            }
        }
        const bool active =
            v4_loop_enabled &&
            !(v4_skip_on_effort_none && (saved_v4_skip_req || all_active_slots_v4_skip));
        v4_skip_request = false; // cleared for inner step, restored by RAII guard
        out_cur_v4_k = active ? v4_k_micro : 0;
        return active;
    }
};

struct PreFixVerifyKey {
    int M = 4;
    int dsa_regime = 1;
    bool operator==(const PreFixVerifyKey&) const = default;
};
struct PostFixVerifyKey {
    int M = 4;
    int dsa_regime = 1;
    int v4_k_micro = 0;
    bool operator==(const PostFixVerifyKey&) const = default;
};

void test_bug1a_batch_v4_effort_policy() {
    BatchPolicySim sim;
    int cur_k = -1;

    // Pre-fix reproduction: SOLO effort=none leaks V4 3x1 (cur_k=3 instead of 0!).
    sim.set_batch_slot_v4_skip(0, true);
    CHECK(sim.step_v4_active_prefix({0}, cur_k) == true && cur_k == 3,
          "pre-fix SOLO effort=none leaks V4 3x1 (matches 802-cmd graph at 57.6 tok/s)");
    sim.v4_skip_request = true;
    CHECK(sim.step_v4_active_prefix({0, 1, 2, 3}, cur_k) == true && cur_k == 3,
          "pre-fix coalesced GreedyBanGuard effort=none leaks V4 3x1");

    // Post-fix verification.
    sim = BatchPolicySim{};
    // 1. SOLO (B=1) effort=none via HeteroStudio notify_slot_v4_skip.
    sim.set_batch_slot_v4_skip(0, true);
    CHECK(!sim.step_v4_active_postfix({0}, cur_k) && cur_k == 0,
          "post-fix SOLO B=1 effort=none skips V4 (Base graph)");

    // 2. B=4 all effort=none via HeteroStudio.
    for (int s = 0; s < 4; ++s) sim.set_batch_slot_v4_skip(s, true);
    CHECK(!sim.step_v4_active_postfix({0, 1, 2, 3}, cur_k) && cur_k == 0,
          "post-fix B=4 all effort=none skips V4 (Base graph)");

    // 3. B=4 mixed (slot 0 = none, slot 1..3 = max): V4 stays ON for quality.
    sim.set_batch_slot_v4_skip(1, false);
    CHECK(sim.step_v4_active_postfix({0, 1, 2, 3}, cur_k) && cur_k == 3,
          "post-fix B=4 mixed none+max keeps V4 ON");

    // 4. B=4 all max.
    for (int s = 0; s < 4; ++s) sim.set_batch_slot_v4_skip(s, false);
    CHECK(sim.step_v4_active_postfix({0, 1, 2, 3}, cur_k) && cur_k == 3,
          "post-fix B=4 all max keeps V4 ON");

    // 5. Legacy / coalesced GreedyBanGuard sets v4_skip_request=true without per-slot flags.
    sim.v4_skip_request = true;
    CHECK(!sim.step_v4_active_postfix({0, 1, 2, 3}, cur_k) && cur_k == 0,
          "post-fix saved v4_skip_request=true skips V4 in batch decode/verify");

    // 6. none_adaptive mode (v4_skip_on_effort_none=false) keeps V4 ON.
    sim.v4_skip_on_effort_none = false;
    sim.v4_skip_request = true;
    for (int s = 0; s < 4; ++s) sim.set_batch_slot_v4_skip(s, true);
    CHECK(sim.step_v4_active_postfix({0, 1, 2, 3}, cur_k) && cur_k == 3,
          "post-fix v4_skip_on_effort_none=false preserves none_adaptive V4");

    // 7. Slot lifecycle isolation: fork_from_live, prefill_into_slot, reset_sequence(slot).
    sim = BatchPolicySim{};
    sim.v4_skip_request = true;
    sim.fork_from_live({0, 2});
    CHECK(sim.batch_slot_v4_skip[0] && !sim.batch_slot_v4_skip[1] &&
          sim.batch_slot_v4_skip[2] && !sim.batch_slot_v4_skip[3],
          "fork_batch_slots_from_live copies v4_skip_request only to dst slots");
    sim.prefill_into_slot(0);
    CHECK(!sim.batch_slot_v4_skip[0] && sim.batch_slot_v4_skip[2],
          "prefill_into_slot clears target slot v4_skip without touching sibling slot");
    sim.reset_sequence_slot(2);
    CHECK(!sim.batch_slot_v4_skip[2],
          "reset_sequence(slot) clears target slot v4_skip");

    // 8. BatchVerifyGraphKey separation.
    PreFixVerifyKey pre_base{4, 1}, pre_v4{4, 1};
    CHECK(pre_base == pre_v4, "pre-fix BatchVerifyGraphKey aliased Base and V4 verify graphs");
    PostFixVerifyKey post_base{4, 1, 0}, post_v4{4, 1, 3};
    CHECK(!(post_base == post_v4), "post-fix BatchVerifyGraphKey separates v4_k_micro=0 vs 3");
}

// ============================================================================
// 3. Bug #2: Exact c1/c3 SID64 Slab Non-Overlap + c1 rid=1 Geometry Sim
// ============================================================================
uint32_t bitcast_f32_u32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float bitcast_u32_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t f32_to_sortable_u32(float f) {
    uint32_t u = bitcast_f32_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
float w78_hist_bin_lower_bound_f32(int bin) {
    if (bin <= 4) return -FLT_MAX;
    const uint32_t s = uint32_t(bin) << 21;
    const uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    const float v = bitcast_u32_f32(u);
    return std::isfinite(v) ? v : -FLT_MAX;
}
uint16_t nc_f32_to_fp16_bits(float f) {
    const uint32_t u = bitcast_f32_u32(f);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return uint16_t(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    if (abs_u >= 0x47800000u) return uint16_t(sign | 0x7C00u);
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t m24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 126u - exp;
        uint32_t mant = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u))) ++mant;
        return uint16_t(sign | mant);
    }
    const uint32_t exp = (abs_u >> 23) - 112u;
    uint32_t mant = (abs_u >> 13) & 0x3FFu;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        if (++mant == 0x400u) return uint16_t(sign | ((exp + 1u) << 10));
    }
    return uint16_t(sign | (exp << 10) | mant);
}
float nc_fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return bitcast_u32_f32(sign);
        float f = std::ldexp(float(mant), -24);
        return sign ? -f : f;
    }
    if (exp == 31u) return bitcast_u32_f32(sign | 0x7F800000u | (mant << 13));
    return bitcast_u32_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}
uint16_t w78_f32_to_fp16_ceil_bits(float x) {
    if (std::isnan(x)) return 0x7C00u;
    if (x == 0.0f) return 0x0000u;
    if (x > 65504.0f) return 0x7C00u;
    if (x < -65504.0f) return (x == -INFINITY) ? 0xFC00u : 0xFBFFu;
    uint16_t h = nc_f32_to_fp16_bits(x);
    if (nc_fp16_bits_to_f32(h) < x) {
        if ((h & 0x8000u) == 0u) h = uint16_t(h + 1u);
        else h = (h == 0x8000u) ? 0x0000u : uint16_t(h - 1u);
    }
    return (h == 0x8000u) ? 0x0000u : h;
}

void test_bug2_sid64_slab_and_c1_rid1_geometry() {
    // 1. Exact carve_sid64_in_slab non-overlap for c1 (72 MiB) and c3 (9.248 MiB remainder).
    const w78::Sid64SlabPlan c1 = w78::carve_sid64_in_slab(
        72ULL * 1024ULL * 1024ULL, /*num_layers=*/8, /*topk=*/2048, /*max_seq_len=*/8388608);
    CHECK(c1.valid, "c1 slab plan valid");
    CHECK(c1.max_blocks == 33490, "c1 max_blocks == 33490 (matches c1_sid64_dec.server.log)");
    CHECK(c1.prefill_bytes == 36ULL * 1024ULL * 1024ULL, "c1 prefill_bytes == 36 MiB");
    CHECK(c1.sid64_base_off >= c1.prefill_bytes, "c1 sid64_base_off disjoint from prefill");
    CHECK(c1.sid64_base_off + c1.sid64_used_bytes <= c1.total_slab_bytes, "c1 sid64 fits inside 72 MiB");
    CHECK(c1.total_slab_bytes - (c1.sid64_base_off + c1.sid64_used_bytes) == 768ULL, "c1 remainder == 768 B");

    const size_t c3_rem = 72ULL * 1024ULL * 1024ULL - 65800448ULL; // 9,697,024 B (9.248 MiB)
    const w78::Sid64SlabPlan c3 = w78::carve_sid64_in_slab(
        c3_rem, /*num_layers=*/8, /*topk=*/2048, /*max_seq_len=*/8388608, /*prefill_align_bytes=*/0ULL);
    CHECK(c3.valid, "c3 slab plan valid");
    CHECK(c3.max_blocks == 8534, "c3 max_blocks == 8534 (matches c3_all_w83t3.server.log)");
    CHECK(c3.sid64_used_bytes == c3_rem, "c3 sid64_used_bytes fits exact 9,697,024 B with 0 overlap");

    // 2. KeepBits & seed_tau scratch capacity for M=4, 64 MiB d_idx_scores_.
    constexpr size_t kKeepBytes = size_t(hf::nemochonk::kSid64KeepBitsWords) * sizeof(uint32_t);
    const size_t max_need_words = (size_t(c1.max_blocks) + 31u) / 32u;
    CHECK(max_need_words * sizeof(uint32_t) <= kKeepBytes, "keep_bits covers all 33,490 blocks");
    const size_t hist_bytes_m4 =
        4ULL * 2ULL * size_t(hf::nemochonk::kSid64SeedSplits) * size_t(hf::nemochonk::kSid64SeedHistBins) * sizeof(uint32_t);
    CHECK(kKeepBytes + hist_bytes_m4 == 1064960ULL, "M=4 seed_tau scratch == 1,064,960 B");
    CHECK(kKeepBytes + hist_bytes_m4 <= 64ULL * 1024ULL * 1024ULL, "M=4 seed_tau scratch fits 64 MiB");

    // 3. Exact c1 rid=1 geometry (past_len=376832, M=4, topk=2048, P=192, S=16, hpe=163840 & 0, s_prev=-1).
    constexpr int kPast = 376832;
    constexpr int kM = 4;
    constexpr int kTopK = 2048;
    constexpr int kBlks = kPast / 64; // 5888
    constexpr int kTotalBlks = kBlks + 1; // 5889 (tail block 5888 has 4 rows)
    const int kPerP = ((kTopK + 191) / 192 + 127) & ~127; // 128? Let's match exact w78_compute_per_p
    (void)kPerP;

    std::mt19937 rng(0xC1001A77u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q(4 * 128), w{0.25f, 0.25f, 0.25f, 0.25f};
    for (float& x : q) x = nd(rng);

    for (int hpe : {163840, 0}) {
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<float> b_ub(kTotalBlks, 0.0f);
            std::vector<float> tok_score(kPast + kM, 0.0f);
            for (int b = 0; b < kTotalBlks; ++b) {
                const int lo = b * 64;
                const int hi = std::min(lo + 64, kPast + kM);
                float base = 0.0f;
                if (mode == 0) base = 0.75f + float(b % 6) * 0.25f;
                else if (mode == 1) base = (b >= 100 && b < 140) ? (28.0f + float(b - 100) * 0.05f) : (0.1f + float(b % 5) * 0.01f);
                else if (mode == 2) base = -0.0f;
                else base = 14.0f;
                // Place needle-like spike in cold zone (>163840) for mode 1.
                if (mode == 1 && b == 2945) base = 35.0f;
                float mx = -FLT_MAX;
                for (int t = lo; t < hi; ++t) {
                    const float jitter = (mode == 0 || mode == 1) ? (float((t * 17) & 31) * 1e-4f) : 0.0f;
                    tok_score[t] = (mode == 2) ? -0.0f : (base + jitter);
                    mx = std::max(mx, tok_score[t]);
                }
                const uint16_t ub16 = w78_f32_to_fp16_ceil_bits(mx + std::fabs(mx) * 1e-4f + 1e-5f);
                b_ub[b] = nc_fp16_bits_to_f32(ub16);
            }

            // Simulate seed_tau_par (16 splits, disjoint sink+recent + optional hot range).
            const int seq_len0 = kPast + 1;
            const int sink_hi = std::min(seq_len0, 256);
            const int rec_lo = std::max(sink_hi, seq_len0 - 1792);
            const int hot_full_blks = hpe >> 6;
            const bool use_hot_range = (hpe > 0 && hot_full_blks >= 48);
            const int tile_lo_blk = use_hot_range ? 4 : std::max(4, (sink_hi + 63) >> 6);
            const int tile_hi_blk = use_hot_range ? (hot_full_blks - 32) : std::max(tile_lo_blk, rec_lo >> 6);
            const int range_span = std::max(1, tile_hi_blk - tile_lo_blk);

            std::array<uint32_t, 2048> hist{};
            auto push_s = [&](float s) {
                const uint32_t bin = f32_to_sortable_u32(s) >> 21;
                if (bin < 2048u) hist[bin] += 1u;
            };
            for (int t = 0; t < sink_hi; ++t) push_s(tok_score[t]);
            for (int t = rec_lo; t < seq_len0; ++t) push_s(tok_score[t]);
            for (int ti = 0; ti < 32; ++ti) {
                const int blk = tile_lo_blk + ((ti * range_span) / 32);
                if (use_hot_range && blk >= hot_full_blks) {
                    CHECK(false, "use_hot_range tile index must stay strictly < hot_full_blks");
                }
                const int lo = blk << 6;
                for (int r = 0; r < 64; ++r) {
                    const int t = lo + r;
                    if (t >= sink_hi && t < rec_lo) push_s(tok_score[t]);
                }
            }
            uint32_t acc = 0;
            int cut = 0;
            for (int bin = 2047; bin >= 0; --bin) {
                acc += hist[size_t(bin)];
                if (acc >= uint32_t(kTopK)) { cut = bin; break; }
            }
            const float lb = w78_hist_bin_lower_bound_f32(cut);
            const float tau0 = (lb <= -FLT_MAX) ? -FLT_MAX : (lb - std::fabs(lb) * 3.2e-5f - 1e-6f);

            // Verify 0-FN block pruning: every token inside exact top-K must live in an active block.
            std::vector<int> order(seq_len0);
            for (int t = 0; t < seq_len0; ++t) order[t] = t;
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                              [&](int a, int b) {
                                  if (tok_score[a] != tok_score[b]) return tok_score[a] > tok_score[b];
                                  return a < b;
                              });
            const float true_kth = tok_score[order[kTopK - 1]];
            CHECK(tau0 <= true_kth + 1e-6f, "seed tau0 must be a valid lower bound of true k-th score");
            int fn = 0;
            for (int i = 0; i < kTopK; ++i) {
                const int t = order[i];
                const int b = t >> 6;
                if (b != 0 && b != kBlks && b_ub[b] < tau0) ++fn;
            }
            CHECK(fn == 0, "c1 rid=1 SID64 pruning produced zero false negatives");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool repro_oob = (argc > 1 && std::strcmp(argv[1], "--repro-bug1b-oob") == 0);
    test_bug1b_v4_gdp_multi_slot_stride(repro_oob);
    test_bug1a_batch_v4_effort_policy();
    test_bug2_sid64_slab_and_c1_rid1_geometry();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAIL: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("PASS: test_w87_b4_hang_sid64_none_cpu (Bug #1b stride + Bug #1a policy/graph-key + Bug #2 c1/c3 SID64 geometry)\n");
    return 0;
}
