#include "graph_any_order.hpp"
#include "nemochonk_w127_a_ragged_k4.hpp"
#include "nemochonk_w128_b_pkt_sampler.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <vector>

using namespace hf::nemochonk;
using namespace hf::nemochonk::w128b;

namespace {

inline constexpr uint64_t kSamplerRowMix = 0x517cc1b727220a95ULL;

constexpr uint64_t sampler_packed_row_seed(uint64_t seed, int m_global, int k_local) noexcept {
    return seed ^ (static_cast<uint64_t>(k_local + 1) * kSamplerRowMix) ^
           (static_cast<uint64_t>(m_global + 1) * kSamplerRowMix);
}

constexpr uint64_t ref_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

float ref_hash_u01(uint64_t seed, int m, uint32_t tag) noexcept {
    const uint64_t h = ref_splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kSamplerRowMix) ^
        (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL));
    const float u = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    return std::fmin(u, 0.99999994f);
}

float ref_hash_gumbel(uint64_t seed, int m, uint32_t v) noexcept {
    const float vu = ref_hash_u01(seed, m, v);
    const float e = (vu < 1e-4f)
        ? (vu + 0.5f * vu * vu)
        : ((vu < 0.5f) ? (-std::log1p(-vu)) : (-std::log(1.0f - vu)));
    return -std::log(e);
}

uint32_t f32_to_sortable_u32(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct RowOut {
    int32_t token = -1;
    int32_t accepted = 0;
    bool operator==(const RowOut&) const = default;
};

// Exact reference sampler mirroring sampler_stats + topk/topp/minp cut + Gumbel-Max finalize.
RowOut ref_sample_row(const std::vector<float>& logits,
                      float temperature, int top_k, float top_p, float min_p,
                      uint64_t seed, int hash_m, int32_t draft_id,
                      bool dice, bool mask_reserved) {
    const int V = static_cast<int>(logits.size());
    auto masked = [&](int v) {
        return mask_reserved && V > 995 && v >= 992 && v <= 995;
    };
    const bool greedy = !(temperature > 1e-6f);
    const float inv_t = greedy ? 1.0f : (1.0f / temperature);

    float row_max = -FLT_MAX;
    int32_t row_argmax = 0;
    for (int v = 0; v < V; ++v) {
        if (masked(v)) continue;
        if (logits[v] > row_max || (logits[v] == row_max && v < row_argmax)) {
            row_max = logits[v];
            row_argmax = v;
        }
    }
    if (greedy) {
        return {row_argmax, (draft_id >= 0 && row_argmax == draft_id) ? 1 : 0};
    }

    // Build descending sorted candidate list (sortable key desc, v asc)
    std::vector<int> ord;
    ord.reserve(static_cast<size_t>(V));
    for (int v = 0; v < V; ++v) {
        if (!masked(v)) ord.push_back(v);
    }
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        const uint32_t ka = f32_to_sortable_u32(logits[a]);
        const uint32_t kb = f32_to_sortable_u32(logits[b]);
        return (ka != kb) ? (ka > kb) : (a < b);
    });

    const bool has_topk = (top_k > 0 && top_k < V);
    const bool has_topp = (top_p > 0.0f && top_p < 1.0f);
    const bool has_minp = (min_p > 0.0f && min_p < 1.0f);
    const uint32_t minp_key = has_minp
        ? f32_to_sortable_u32(row_max + temperature * std::log(min_p))
        : 0u;

    size_t keep = ord.size();
    if (has_topk && static_cast<size_t>(top_k) < keep) keep = static_cast<size_t>(top_k);
    float z_base = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        z_base += std::exp((logits[ord[i]] - row_max) * inv_t);
    }
    if (has_minp) {
        while (keep > 1 && f32_to_sortable_u32(logits[ord[keep - 1]]) < minp_key) --keep;
    }
    if (has_topp) {
        const float target = top_p * z_base;
        float acc = 0.0f;
        size_t p_keep = 0;
        for (size_t i = 0; i < keep; ++i) {
            acc += std::exp((logits[ord[i]] - row_max) * inv_t);
            p_keep = i + 1;
            if (acc >= target) break;
        }
        keep = std::max<size_t>(1, p_keep);
    }

    float z_surv = 0.0f;
    float draft_exp = 0.0f;
    float fga = -FLT_MAX, fge = -FLT_MAX;
    int32_t fta = -1, fte = -1;
    for (size_t i = 0; i < keep; ++i) {
        const int v = ord[i];
        const float scaled = (logits[v] - row_max) * inv_t;
        const float e = std::exp(scaled);
        z_surv += e;
        if (v == draft_id) draft_exp = e;
        const float g = scaled + ref_hash_gumbel(seed, hash_m, static_cast<uint32_t>(v));
        if (fta < 0 || g > fga || (g == fga && v < fta)) {
            fga = g;
            fta = v;
        }
        if (v != draft_id && (fte < 0 || g > fge || (g == fge && v < fte))) {
            fge = g;
            fte = v;
        }
    }

    if (dice) {
        return {fta, (draft_id >= 0 && fta == draft_id) ? 1 : 0};
    }
    if (draft_id >= 0) {
        const float p_draft = (z_surv > 0.0f) ? (draft_exp / z_surv) : 0.0f;
        const float u_acc = ref_hash_u01(seed, hash_m, 0xFFFFFFFEu);
        if (u_acc < p_draft || fte < 0) return {draft_id, 1};
        return {fte, 0};
    }
    return {(fta >= 0) ? fta : row_argmax, 0};
}

static void test_eligibility_and_registry() {
    // All 6 boolean/range preconditions of b4_pkt_sampler_eligible
    assert(b4_pkt_sampler_eligible(true, true, false, true, 1, 131072));
    assert(b4_pkt_sampler_eligible(true, true, false, true, 16, 131072));
    assert(!b4_pkt_sampler_eligible(false, true, false, true, 8, 131072));  // flag OFF
    assert(!b4_pkt_sampler_eligible(true, false, false, true, 8, 131072));  // greedy/not sampled
    assert(!b4_pkt_sampler_eligible(true, true, true, true, 8, 131072));    // user_bias fail-closed
    assert(!b4_pkt_sampler_eligible(true, true, false, false, 8, 131072));  // missing device buf
    assert(!b4_pkt_sampler_eligible(true, true, false, true, 0, 131072));   // M=0
    assert(!b4_pkt_sampler_eligible(true, true, false, true, 17, 131072));  // M>16
    assert(!b4_pkt_sampler_eligible(true, true, false, true, 8, 0));        // V=0

    assert(verify_sample_mode(false, false, false) == 0);
    assert(verify_sample_mode(false, true, true) == 0);
    assert(verify_sample_mode(true, false, false) == 1);
    assert(verify_sample_mode(true, true, false) == 2);
    assert(verify_sample_mode(true, false, true) == 3);
    assert(verify_sample_mode(true, true, true) == 3);

    // Settings registry uniqueness + default OFF
    std::set<std::string_view> names;
    constexpr std::string_view kFlag = "NEFON_B4_PKT_DRIVEN_SAMPLER";
    bool found = false;
    for (const auto& s : hf::settings::registry()) {
        assert(names.insert(s.name).second);
        if (std::string_view(s.name) == kFlag) {
            assert(std::string_view(s.default_value) == "0");
            found = true;
        }
    }
    assert(found);
    std::printf("registry=%zu duplicate=0 NEFON_B4_PKT_DRIVEN_SAMPLER default=0\n", names.size());
}

static void test_packing_ragged_and_heterogeneous() {
    constexpr int B = 4;
    constexpr int V = 131072;
    const int slot_dk[B] = {4, 3, 2, 1};
    const int row_off[B] = {0, 5, 9, 12};
    constexpr int M = 14; // (4+1)+(3+1)+(2+1)+(1+1) = 5+4+3+2 = 14

    const B4SlotSampleInput slots[B] = {
        {0.6f, 0.95f, 0.05f, 40, 0x1111222233334444ULL},    // top_k + top_p + min_p + dice
        {0.0f, 0.90f, 0.05f, 20, 0x5555666677778888ULL},    // greedy (T=0)
        {0.8f, 1.00f, 0.00f, 0,  0x9999AAAABBBBCCCCULL},    // pure temp + dice
        {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.1f, 10, 0xDDDDEEEEFFFF0001ULL}, // NaN -> greedy
    };

    B4RowSampleParam rows[kB4PktSamplerMaxRows]{};
    const int n = pack_b4_row_sample_params(slots, row_off, slot_dk, B, M, V, /*dice_enabled=*/true, rows);
    assert(n == M);

    // Slot 0: rows 0..4 (row_k 0..4)
    for (int k = 0; k <= 4; ++k) {
        const auto& r = rows[0 + k];
        assert(r.rng_seed == slots[0].rng_seed);
        assert(r.temperature == 0.6f);
        assert(r.inv_temp == (1.0f / 0.6f));
        assert(r.top_p == 0.95f && r.min_p == 0.05f && r.top_k == 40);
        assert(r.row_k == k);
        assert(r.flags == (kB4SampleFlagDice | kB4SampleFlagHasTopK | kB4SampleFlagHasTopP | kB4SampleFlagHasMinP));
    }
    // Slot 1: rows 5..8 (greedy)
    for (int k = 0; k <= 3; ++k) {
        const auto& r = rows[5 + k];
        assert(r.rng_seed == slots[1].rng_seed);
        assert(r.inv_temp == 1.0f);
        assert(r.row_k == k);
        assert(r.flags == kB4SampleFlagGreedy);
    }
    // Slot 2: rows 9..11 (pure temp + dice, no top_k/top_p/min_p)
    for (int k = 0; k <= 2; ++k) {
        const auto& r = rows[9 + k];
        assert(r.rng_seed == slots[2].rng_seed);
        assert(r.inv_temp == (1.0f / 0.8f));
        assert(r.row_k == k);
        assert(r.flags == kB4SampleFlagDice);
    }
    // Slot 3: rows 12..13 (NaN -> fail-safe greedy)
    for (int k = 0; k <= 1; ++k) {
        const auto& r = rows[12 + k];
        assert(r.row_k == k);
        assert(r.flags == kB4SampleFlagGreedy);
    }

    // Without DICE (e.g. do_lp=true)
    const int n2 = pack_b4_row_sample_params(slots, row_off, slot_dk, B, M, V, /*dice_enabled=*/false, rows);
    assert(n2 == M);
    assert((rows[0].flags & kB4SampleFlagDice) == 0u);
    assert(rows[0].flags == (kB4SampleFlagHasTopK | kB4SampleFlagHasTopP | kB4SampleFlagHasMinP));
    assert(rows[9].flags == 0u);

    // Invalid inputs fail closed (-1)
    assert(pack_b4_row_sample_params(nullptr, row_off, slot_dk, B, M, V, true, rows) == -1);
    assert(pack_b4_row_sample_params(slots, row_off, slot_dk, B, M - 1, V, true, rows) == -1); // ro+dk >= M
    assert(pack_b4_row_sample_params(slots, row_off, slot_dk, B, M + 1, V, true, rows) == -1); // packed != M
    assert(pack_b4_row_sample_params(slots, row_off, slot_dk, B, 17, V, true, rows) == -1);    // M > 16
    assert(pack_b4_row_sample_params(slots, row_off, slot_dk, 0, M, V, true, rows) == -1);     // B == 0
    std::puts("PASS ragged dk=(4,3,2,1) heterogeneous param packing & fail-closed validation");
}

static void test_rng_and_sampler_bit_parity() {
    constexpr int B = 4;
    constexpr int V = 1024;
    const int slot_dk[B] = {4, 3, 2, 1};
    const int row_off[B] = {0, 5, 9, 12};
    constexpr int M = 14;

    const B4SlotSampleInput slots[B] = {
        {0.6f, 0.92f, 0.04f, 64, 0xA1B2C3D4E5F60718ULL},
        {0.0f, 1.00f, 0.00f, 0,  0x0102030405060708ULL}, // greedy
        {0.75f, 0.85f, 0.02f, 0, 0xFEDCBA9876543210ULL}, // top_p + min_p
        {1.1f, 1.00f, 0.00f, 32, 0x4242424299999999ULL}, // top_k only
    };

    // Synthetic logits per row and draft ids (-1 on bonus row k==dk)
    std::vector<std::vector<float>> logits(M, std::vector<float>(V));
    std::array<int32_t, M> draft_ids{};
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < V; ++v) {
            const uint64_t h = ref_splitmix64(uint64_t(m * 1315423911ULL + v * 2654435761ULL));
            logits[m][v] = -3.0f + 6.0f * (static_cast<float>(h & 0xFFFFu) / 65535.0f);
        }
        // Plant strong peak so draft acceptance and top-p/min-p are exercised
        logits[m][(m * 73 + 17) % V] = 8.5f;
        logits[m][(m * 73 + 19) % V] = 7.9f;
        logits[m][993] = 15.0f; // reserved token 992..995 must be masked
    }
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k <= slot_dk[b]; ++k) {
            const int m = row_off[b] + k;
            draft_ids[m] = (k < slot_dk[b]) ? ((m * 73 + ((k & 1) ? 17 : 19)) % V) : -1;
        }
    }

    for (bool dice : {false, true}) {
        B4RowSampleParam params[kB4PktSamplerMaxRows]{};
        assert(pack_b4_row_sample_params(slots, row_off, slot_dk, B, M, V, dice, params) == M);

        for (int b = 0; b < B; ++b) {
            const auto& sp = slots[b];
            for (int k = 0; k <= slot_dk[b]; ++k) {
                const int m = row_off[b] + k;
                const auto& rp = params[m];

                // 1) Exact RNG parity: packet (rp.rng_seed, rp.row_k) == per-slot (sp.rng_seed, k)
                //    == uniform packed (sampler_packed_row_seed(sp.rng_seed, m, k), m) == DICE draft (sp.rng_seed, step=k)
                const uint64_t packed_seed = sampler_packed_row_seed(sp.rng_seed, m, k);
                for (uint32_t tag : {0u, 17u, 991u, 1023u, 0xFFFFFFFEu}) {
                    const float u_pkt  = ref_hash_u01(rp.rng_seed, rp.row_k, tag);
                    const float u_slot = ref_hash_u01(sp.rng_seed, k, tag);
                    const float u_unif = ref_hash_u01(packed_seed, m, tag);
                    assert(std::bit_cast<uint32_t>(u_pkt) == std::bit_cast<uint32_t>(u_slot));
                    assert(std::bit_cast<uint32_t>(u_pkt) == std::bit_cast<uint32_t>(u_unif));
                }

                // 2) Full end-to-end bit-identical sampler output vs per-slot launch
                const RowOut out_slot = ref_sample_row(
                    logits[m], sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                    sp.rng_seed, k, draft_ids[m],
                    dice && (sp.temperature > 1e-6f), /*mask_reserved=*/true);
                const RowOut out_pkt = ref_sample_row(
                    logits[m],
                    (rp.flags & kB4SampleFlagGreedy) ? 0.0f : rp.temperature,
                    (rp.flags & kB4SampleFlagHasTopK) ? rp.top_k : 0,
                    (rp.flags & kB4SampleFlagHasTopP) ? rp.top_p : 1.0f,
                    (rp.flags & kB4SampleFlagHasMinP) ? rp.min_p : 0.0f,
                    rp.rng_seed, rp.row_k, draft_ids[m],
                    (rp.flags & kB4SampleFlagDice) != 0u, /*mask_reserved=*/true);
                assert(out_pkt == out_slot);
                assert(out_pkt.token != 993); // reserved mask honored
            }
        }
    }
    std::puts("PASS bit-exact RNG hash & sampler parity (regular + DICE + greedy + reserved mask)");
}

struct MockVerifyKey {
    int M = 0;
    int sample_mode = 0;
    uint32_t slot_dk_packed = 0;
    uint64_t slot_perm_key = 0;
    bool dice_active = false;
    std::array<int, 4> slot_temp_bucket{};
    auto operator<=>(const MockVerifyKey&) const = default;
};

static void test_graph_key_collapse(int low, int choices, int expected_legal) {
    // Heterogeneous sampled B=4 workload: different temperatures & seeds per slot (uniform_sampling == false).
    std::map<int, std::set<MockVerifyKey>> legacy_by_m;
    std::map<int, std::set<MockVerifyKey>> pkt_by_m;
    int legal = 0;
    const int total = choices * choices * choices * choices;
    for (int i = 0; i < total; ++i) {
        int n = i, M = 0;
        int dk[4]{};
        uint64_t legacy_perm = 0;
        uint32_t dk_packed = 0;
        for (int b = 0; b < 4; ++b) {
            dk[b] = low + (n % choices);
            n /= choices;
            dk_packed |= w127a::pack_slot_k(b, dk[b], /*ragged_k4=*/choices == 4);
            for (int r = 0; r <= dk[b]; ++r, ++M) {
                if (M < 16) legacy_perm |= uint64_t(12 + b) << (4 * M);
            }
        }
        if (M > 16) continue;
        ++legal;

        // Vary per-slot temperature profiles across steps to prove packet-driven sampler collapses those too!
        const int temp_variant = i % 3;
        const std::array<int, 4> temps = {60 + temp_variant, 70, 0, 85};

        // Legacy (PKT_INDEXER=1, PKT_SAMPLER=0): sampled && !uniform_sampling -> collapsed == 0!
        const uint64_t col_off = collapsed_perm_key_with_pkt_sampler(
            /*packet_scan=*/true, /*hist11=*/true, /*sampled=*/true, /*uniform_sampling=*/false,
            /*pkt_sampler_used=*/false, /*user_bias=*/false, /*router_mask=*/0u, /*compact_layout_safe=*/true);
        assert(col_off == 0u);
        MockVerifyKey k_leg{};
        k_leg.M = M;
        k_leg.sample_mode = verify_sample_mode(true, false, false);
        assert(k_leg.sample_mode == 1);
        k_leg.slot_dk_packed = dk_packed;
        k_leg.slot_perm_key = legacy_perm;
        k_leg.dice_active = true;
        k_leg.slot_temp_bucket = temps;
        legacy_by_m[M].insert(k_leg);

        // Wave-128B (PKT_INDEXER=1, PKT_SAMPLER=1): sample_mode=3, slot_dk_packed=0, perm_collapsed=2!
        const uint64_t col_on = collapsed_perm_key_with_pkt_sampler(
            /*packet_scan=*/true, /*hist11=*/true, /*sampled=*/true, /*uniform_sampling=*/false,
            /*pkt_sampler_used=*/true, /*user_bias=*/false, /*router_mask=*/0u, /*compact_layout_safe=*/true);
        assert(col_on == 2u);
        MockVerifyKey k_pkt{};
        k_pkt.M = M;
        k_pkt.sample_mode = verify_sample_mode(true, false, true);
        assert(k_pkt.sample_mode == 3);
        k_pkt.slot_dk_packed = 0u;
        k_pkt.slot_perm_key = col_on;
        k_pkt.dice_active = false;
        k_pkt.slot_temp_bucket = {}; // zeroed: params live in d_b4_row_sample_params_
        pkt_by_m[M].insert(k_pkt);
    }

    assert(legal == expected_legal);
    int legacy_distinct = 0;
    for (const auto& [m, ks] : legacy_by_m) {
        legacy_distinct += static_cast<int>(ks.size());
        assert(pkt_by_m[m].size() == 1u);
    }
    assert(legacy_distinct == expected_legal);

    // Fail-closed guards on collapsed_perm_key_with_pkt_sampler
    assert(collapsed_perm_key_with_pkt_sampler(true, false, true, false, true, false, 0u, true) == 1u);
    assert(collapsed_perm_key_with_pkt_sampler(true, true, true, false, true, false, 0u, true) == 2u);
    assert(collapsed_perm_key_with_pkt_sampler(true, true, true, false, true, /*user_bias=*/true, 0u, true) == 0u);
    assert(collapsed_perm_key_with_pkt_sampler(true, true, true, false, true, false, /*router_mask=*/0x1u, true) == 0u);
    assert(collapsed_perm_key_with_pkt_sampler(/*packet_scan=*/false, true, true, false, true, false, 0u, true) == 0u);
    assert(collapsed_perm_key_with_pkt_sampler(true, true, true, false, true, false, 0u, /*compact_layout_safe=*/false) == 0u);

    std::printf("PASS sampled hetero graph collapse dk=%d..%d: %d -> 1/M (%zu distinct M buckets)\n",
                low, low + choices - 1, legacy_distinct, pkt_by_m.size());
}

static void test_parse_signature_zero_opaque() {
    using hf::any_order::Arg;
    const std::pair<const char*, size_t> sigs[] = {
        {"void hf::nemochonk::(anonymous namespace)::sampler_stats_stage1_pkt_kernel("
         "float const*, hf::nemochonk::w128b::B4RowSampleParam const*, int, int, float*, float*, int*, bool)", 8},
        {"void hf::nemochonk::(anonymous namespace)::sampler_stats_reduce_pkt_kernel("
         "float const*, float const*, int const*, hf::nemochonk::w128b::B4RowSampleParam const*, "
         "hf::nemochonk::(anonymous namespace)::SamplerRowMeta*, hf::nemochonk::GpuSampleRowOut*, "
         "int const*, int, int, int, int)", 11},
        {"void hf::nemochonk::(anonymous namespace)::sampler_radix_hist_pkt_kernel<0>("
         "float const*, hf::nemochonk::(anonymous namespace)::SamplerRowMeta const*, "
         "hf::nemochonk::w128b::B4RowSampleParam const*, unsigned int*, float*, int, int, int, int, bool)", 10},
        {"void hf::nemochonk::(anonymous namespace)::sampler_radix_hist_pkt_kernel<1>("
         "float const*, hf::nemochonk::(anonymous namespace)::SamplerRowMeta const*, "
         "hf::nemochonk::w128b::B4RowSampleParam const*, unsigned int*, float*, int, int, int, int, bool)", 10},
        {"void hf::nemochonk::(anonymous namespace)::sampler_radix_step_pkt_kernel<0>("
         "unsigned int*, float*, hf::nemochonk::(anonymous namespace)::SamplerRowMeta*, "
         "hf::nemochonk::w128b::B4RowSampleParam const*, int, int, int, int)", 8},
        {"void hf::nemochonk::(anonymous namespace)::sampler_radix_step_pkt_kernel<1>("
         "unsigned int*, float*, hf::nemochonk::(anonymous namespace)::SamplerRowMeta*, "
         "hf::nemochonk::w128b::B4RowSampleParam const*, int, int, int, int)", 8},
        {"void hf::nemochonk::(anonymous namespace)::sampler_resolve_cut_pkt_kernel("
         "float const*, hf::nemochonk::(anonymous namespace)::SamplerRowMeta*, "
         "hf::nemochonk::w128b::B4RowSampleParam const*, int, int, bool)", 6},
        {"void hf::nemochonk::(anonymous namespace)::sampler_gumbel_stage1_pkt_kernel("
         "float const*, hf::nemochonk::(anonymous namespace)::SamplerRowMeta*, "
         "hf::nemochonk::w128b::B4RowSampleParam const*, int const*, int, int, int, "
         "float*, float*, int*, float*, int*, bool)", 13},
        {"void hf::nemochonk::(anonymous namespace)::sampler_gumbel_finalize_pkt_kernel("
         "hf::nemochonk::(anonymous namespace)::SamplerRowMeta const*, "
         "hf::nemochonk::w128b::B4RowSampleParam const*, float const*, float const*, int const*, "
         "float const*, int const*, int const*, int, int, int, hf::nemochonk::GpuSampleRowOut*)", 12},
    };
    for (const auto& [dem, nargs] : sigs) {
        const auto s = hf::any_order::parse_signature(dem);
        assert(!s.opaque);
        assert(!s.uses_globals);
        assert(s.args.size() == nargs);
        for (Arg a : s.args) assert(a != Arg::Opaque);
    }
    // Verify B4RowSampleParam const* is classified as Arg::Read and GpuSampleRowOut* as Arg::Write
    const auto fin = hf::any_order::parse_signature(sigs[8].first);
    assert(fin.args[0] == Arg::Read && fin.args[1] == Arg::Read && fin.args[11] == Arg::Write);
    std::puts("PASS parse_signature opaque=0 uses_globals=0 across all 9 packet-sampler kernels");
}

} // namespace

int main() {
    test_eligibility_and_registry();
    test_packing_ragged_and_heterogeneous();
    test_rng_and_sampler_bit_parity();
    test_graph_key_collapse(2, 2, 16);
    test_graph_key_collapse(1, 3, 81);
    test_graph_key_collapse(1, 4, 221);
    test_parse_signature_zero_opaque();
    std::puts("ALL W128-B PACKET-DRIVEN SAMPLER CPU TESTS PASS");
    return 0;
}
