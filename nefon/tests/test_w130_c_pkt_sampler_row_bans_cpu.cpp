#include "graph_any_order.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w124_decode.hpp"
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
#include <utility>
#include <vector>

using namespace hf::nemochonk;
using namespace hf::nemochonk::w128b;

namespace {

inline constexpr uint64_t kSamplerRowMix = 0x517cc1b727220a95ULL;
inline constexpr int kReservedLo = 992;
inline constexpr int kReservedHi = 995;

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

// Exact CPU mirror of mask_banned_and_reserved_logits_pkt_kernel.
void cpu_mask_banned_and_reserved_pkt(
    std::vector<std::vector<float>>& logits,
    const B4RowSampleParam* params,
    int M, int V, bool mask_reserved,
    std::vector<std::array<float, 2>>* saved)
{
    if (saved) saved->assign(static_cast<size_t>(M), {0.0f, 0.0f});
    for (int m = 0; m < M; ++m) {
        const int32_t ba = params[m].ban_a;
        const int32_t bb_raw = params[m].ban_b;
        const int32_t bb = (bb_raw == ba) ? -1 : bb_raw;
        const int32_t ts[2] = {ba, bb};
        float orig[2] = {0.0f, 0.0f};
        for (int lane = 0; lane < 2; ++lane) {
            if (ts[lane] >= 0 && ts[lane] < V && saved) {
                orig[lane] = logits[static_cast<size_t>(m)][static_cast<size_t>(ts[lane])];
            }
        }
        for (int lane = 0; lane < 2; ++lane) {
            if (ts[lane] >= 0 && ts[lane] < V) {
                if (saved) (*saved)[static_cast<size_t>(m)][static_cast<size_t>(lane)] = orig[lane];
                logits[static_cast<size_t>(m)][static_cast<size_t>(ts[lane])] = -std::numeric_limits<float>::infinity();
            }
        }
        if (mask_reserved && V > kReservedHi) {
            for (int r = kReservedLo; r <= kReservedHi; ++r) {
                logits[static_cast<size_t>(m)][static_cast<size_t>(r)] = -std::numeric_limits<float>::infinity();
            }
        }
    }
}

// Exact CPU mirror of restore_banned_logits_pkt_kernel.
void cpu_restore_banned_pkt(
    std::vector<std::vector<float>>& logits,
    const B4RowSampleParam* params,
    int M, int V,
    const std::vector<std::array<float, 2>>& saved)
{
    for (int m = 0; m < M; ++m) {
        const int32_t ba = params[m].ban_a;
        const int32_t bb_raw = params[m].ban_b;
        const int32_t bb = (bb_raw == ba) ? -1 : bb_raw;
        const int32_t ts[2] = {ba, bb};
        for (int lane = 0; lane < 2; ++lane) {
            if (ts[lane] >= 0 && ts[lane] < V) {
                logits[static_cast<size_t>(m)][static_cast<size_t>(ts[lane])] =
                    saved[static_cast<size_t>(m)][static_cast<size_t>(lane)];
            }
        }
    }
}

// Exact CPU mirror of nemochonk_apply_static_bias_per_row_kernel.
void cpu_apply_nowait_per_row(
    std::vector<std::vector<float>>& logits,
    const std::vector<int32_t>& nw_ids,
    const std::vector<float>& row_strengths,
    int M, int V, int32_t ban_a, int32_t ban_b)
{
    for (int m = 0; m < M; ++m) {
        const float s = row_strengths[static_cast<size_t>(m)];
        if (s == 0.0f) continue;
        for (int32_t id : nw_ids) {
            if (id >= 0 && id < V && id != ban_a && id != ban_b) {
                logits[static_cast<size_t>(m)][static_cast<size_t>(id)] += s;
            }
        }
    }
}

// Exact CPU mirror of sampler_apply_bias_kernel (eager legacy user-bias path writing -1e30f).
void cpu_apply_eager_bias(
    std::vector<float>& row,
    const std::vector<int32_t>& ids,
    const std::vector<float>& vals,
    bool mask_reserved)
{
    const int V = static_cast<int>(row.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t tok = ids[i];
        if (tok >= 0 && tok < V) {
            const float b = vals[i];
            row[static_cast<size_t>(tok)] = (b <= kB4HardBanThreshold) ? -1e30f : (row[static_cast<size_t>(tok)] + b);
        }
    }
    if (mask_reserved && V > kReservedHi) {
        for (int r = kReservedLo; r <= kReservedHi; ++r) {
            row[static_cast<size_t>(r)] = -std::numeric_limits<float>::infinity();
        }
    }
}

// Exact CPU mirror of sampler_stats + radix top-k/top-p/min-p + Gumbel-Max finalize.
RowOut ref_sample_row(
    const std::vector<float>& logits,
    float temperature, int top_k, float top_p, float min_p,
    uint64_t seed, int hash_m, int32_t draft_id,
    bool dice, bool mask_reserved)
{
    const int V = static_cast<int>(logits.size());
    auto is_res = [&](int v) {
        return mask_reserved && V > kReservedHi && v >= kReservedLo && v <= kReservedHi;
    };
    const bool greedy = !(temperature > 1e-6f);
    const float inv_t = greedy ? 1.0f : (1.0f / temperature);

    float row_max = -FLT_MAX;
    int32_t row_argmax = 0;
    for (int v = 0; v < V; ++v) {
        if (is_res(v)) continue;
        const float lv = logits[static_cast<size_t>(v)];
        if (lv > row_max || (lv == row_max && v < row_argmax)) {
            row_max = lv;
            row_argmax = v;
        }
    }
    if (greedy) {
        return {row_argmax, (draft_id >= 0 && row_argmax == draft_id) ? 1 : 0};
    }

    std::vector<int> ord;
    ord.reserve(static_cast<size_t>(V));
    for (int v = 0; v < V; ++v) {
        if (!is_res(v)) ord.push_back(v);
    }
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        const uint32_t ka = f32_to_sortable_u32(logits[static_cast<size_t>(a)]);
        const uint32_t kb = f32_to_sortable_u32(logits[static_cast<size_t>(b)]);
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
        z_base += std::exp((logits[static_cast<size_t>(ord[i])] - row_max) * inv_t);
    }
    if (has_minp) {
        while (keep > 1 && f32_to_sortable_u32(logits[static_cast<size_t>(ord[keep - 1])]) < minp_key) --keep;
    }
    if (has_topp) {
        const float target = top_p * z_base;
        float acc = 0.0f;
        size_t p_keep = 0;
        for (size_t i = 0; i < keep; ++i) {
            acc += std::exp((logits[static_cast<size_t>(ord[i])] - row_max) * inv_t);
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
        const float lv = logits[static_cast<size_t>(v)];
        const float scaled = (lv - row_max) * inv_t;
        const float e = std::exp(scaled);
        z_surv += e;
        if (v == draft_id) draft_exp = e;
        const float g = scaled + ref_hash_gumbel(seed, hash_m, static_cast<uint32_t>(v));
        if (g > fga || (g == fga && (fta < 0 || v < fta))) {
            fga = g;
            fta = v;
        }
        if (v != draft_id && (g > fge || (g == fge && (fte < 0 || v < fte)))) {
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

std::pair<std::vector<int32_t>, std::vector<float>> make_slot_bias(
    const std::vector<int32_t>& nw_table,
    bool with_nw, float nw_val,
    std::initializer_list<int32_t> hard_bans,
    std::initializer_list<std::pair<int32_t, float>> extra = {})
{
    std::vector<int32_t> ids;
    std::vector<float> vals;
    std::set<int32_t> banned_set;
    for (int32_t b : hard_bans) {
        ids.push_back(b);
        vals.push_back(-1e30f);
        banned_set.insert(b);
    }
    if (with_nw) {
        for (int32_t id : nw_table) {
            if (banned_set.count(id)) continue;
            ids.push_back(id);
            vals.push_back(nw_val);
        }
    }
    for (const auto& [tid, val] : extra) {
        ids.push_back(tid);
        vals.push_back(val);
    }
    return {std::move(ids), std::move(vals)};
}

void test_struct_layout_and_registry() {
    static_assert(sizeof(B4RowSampleParam) == 48u);
    static_assert(alignof(B4RowSampleParam) == 16u);
    static_assert(std::is_trivially_copyable_v<B4RowSampleParam>);

    B4RowSampleParam def{};
    assert(def.ban_a == -1);
    assert(def.ban_b == -1);
    assert(def._pad0 == 0u);

    std::set<std::string_view> names;
    bool found_row_bans = false;
    bool found_pkt_sampler = false;
    for (const auto& s : hf::settings::registry()) {
        assert(names.insert(s.name).second);
        if (std::string_view(s.name) == "NEFON_B4_PKT_SAMPLER_ROW_BANS") {
            assert(std::string_view(s.default_value) == "0");
            found_row_bans = true;
        }
        if (std::string_view(s.name) == "NEFON_B4_PKT_DRIVEN_SAMPLER") {
            assert(std::string_view(s.default_value) == "0");
            found_pkt_sampler = true;
        }
    }
    assert(found_row_bans && found_pkt_sampler);

    // Gate truth table: flag OFF or PKT_SAMPLER OFF => false (100% legacy behavior)
    assert(!b4_pkt_row_bans_active(false, true, true, true, 4, 12, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, false, true, true, 4, 12, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, true, false, true, 4, 12, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, true, true, false, 4, 12, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, true, true, true, 0, 12, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, true, true, true, 9, 12, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, true, true, true, 4, 0, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, true, true, true, 4, 17, 131072, false, true));
    assert(!b4_pkt_row_bans_active(true, true, true, true, 4, 12, 0, false, true));
    assert(!b4_pkt_row_bans_active(true, true, true, true, 4, 12, 131072, true, false)); // do_lp without save buf
    assert(b4_pkt_row_bans_active(true, true, true, true, 4, 12, 131072, true, true));
    assert(b4_pkt_row_bans_active(true, true, true, true, 1, 1, 131072, false, false));
    assert(b4_pkt_row_bans_active(true, true, true, true, 4, 16, 131072, false, false));
    std::printf("PASS layout (48B/16B) + registry (%zu unique, 0 dup) + gate truth table\n", names.size());
}

void test_planner_hetero_bans_and_fail_closed() {
    const std::vector<int32_t> nw_table = {101, 205, 317, 419, 521, 633};
    constexpr int32_t kTokToolCalls = 9;
    constexpr int32_t kTokThinkOpen = 34;
    constexpr int32_t kTokThinkClose = 35;

    // 1) Mixed <think> first-32 + <think> post-32 + Answer (ban [THINK]) + Answer (no ban), WITH nowait
    {
        auto s0 = make_slot_bias(nw_table, true, -1.0f, {kTokToolCalls, kTokThinkClose});
        auto s1 = make_slot_bias(nw_table, true, -1.0f, {kTokToolCalls});
        auto s2 = make_slot_bias(nw_table, false, 0.0f, {kTokThinkOpen});
        auto s3 = make_slot_bias(nw_table, false, 0.0f, {});
        const B4SlotBiasInput in[4] = {
            {s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())},
            {s1.first.data(), s1.second.data(), static_cast<int>(s1.first.size())},
            {s2.first.data(), s2.second.data(), static_cast<int>(s2.first.size())},
            {s3.first.data(), s3.second.data(), static_cast<int>(s3.first.size())},
        };
        // Legacy W111 planner MUST fail on this real-world batch (exact root cause!)
        const w111::B4PerRowNowaitSlotInput leg_in[4] = {
            {in[0].bias_ids, in[0].bias_vals, in[0].num_bias},
            {in[1].bias_ids, in[1].bias_vals, in[1].num_bias},
            {in[2].bias_ids, in[2].bias_vals, in[2].num_bias},
            {in[3].bias_ids, in[3].bias_vals, in[3].num_bias},
        };
        const auto leg_p = w111::plan_b4_per_row_nowait_bias(
            leg_in, 4, nw_table.data(), static_cast<int>(nw_table.size()));
        assert(!leg_p.ingraph_ok);

        // Wave-130C planner promotes ALL 4 slots cleanly!
        const auto p = plan_b4_pkt_row_bans_and_nowait(
            in, 4, /*allow_nowait=*/true, nw_table.data(), static_cast<int>(nw_table.size()));
        assert(p.ingraph_ok);
        assert(p.any_hard_ban);
        assert(p.hetero_hard_bans);
        assert(p.any_nowait_nonzero);
        assert(!p.nowait_uniform);
        assert(p.slot_ban_a[0] == kTokToolCalls && p.slot_ban_b[0] == kTokThinkClose);
        assert(p.slot_ban_a[1] == -1 && p.slot_ban_b[1] == kTokToolCalls);
        assert(p.slot_ban_a[2] == -1 && p.slot_ban_b[2] == kTokThinkOpen);
        assert(p.slot_ban_a[3] == -1 && p.slot_ban_b[3] == -1);
        assert(p.slot_nowait_strength[0] == -1.0f);
        assert(p.slot_nowait_strength[1] == -1.0f);
        assert(p.slot_nowait_strength[2] == 0.0f);
        assert(p.slot_nowait_strength[3] == 0.0f);
    }

    // 2) Pure heterogeneous hard bans with ZERO nowait_bias (even with allow_nowait=false & null table!)
    {
        auto s0 = make_slot_bias(nw_table, false, 0.0f, {kTokThinkClose, kTokToolCalls}); // unsorted order -> sorted
        auto s1 = make_slot_bias(nw_table, false, 0.0f, {kTokThinkOpen});
        auto s2 = make_slot_bias(nw_table, false, 0.0f, {});
        auto s3 = make_slot_bias(nw_table, false, 0.0f, {0}); // explicit ban of token ID 0!
        const B4SlotBiasInput in[4] = {
            {s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())},
            {s1.first.data(), s1.second.data(), static_cast<int>(s1.first.size())},
            {s2.first.data(), s2.second.data(), static_cast<int>(s2.first.size())},
            {s3.first.data(), s3.second.data(), static_cast<int>(s3.first.size())},
        };
        const auto p = plan_b4_pkt_row_bans_and_nowait(in, 4, /*allow_nowait=*/false, nullptr, 0);
        assert(p.ingraph_ok);
        assert(p.any_hard_ban);
        assert(p.hetero_hard_bans);
        assert(!p.any_nowait_nonzero);
        assert(!p.nowait_uniform);
        assert(p.slot_ban_a[0] == kTokToolCalls && p.slot_ban_b[0] == kTokThinkClose);
        assert(p.slot_ban_a[1] == -1 && p.slot_ban_b[1] == kTokThinkOpen);
        assert(p.slot_ban_a[2] == -1 && p.slot_ban_b[2] == -1);
        assert(p.slot_ban_a[3] == -1 && p.slot_ban_b[3] == 0);
    }

    // 3) Hard-banned token overlapping nowait_table (omitted from slot's nowait list by NoWaitBiasController)
    {
        auto s0 = make_slot_bias(nw_table, true, -0.75f, {205, kTokToolCalls});
        auto s1 = make_slot_bias(nw_table, true, -0.75f, {kTokToolCalls});
        const B4SlotBiasInput in[2] = {
            {s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())},
            {s1.first.data(), s1.second.data(), static_cast<int>(s1.first.size())},
        };
        const auto p = plan_b4_pkt_row_bans_and_nowait(
            in, 2, true, nw_table.data(), static_cast<int>(nw_table.size()));
        assert(p.ingraph_ok);
        assert(p.any_hard_ban && p.hetero_hard_bans);
        assert(p.any_nowait_nonzero && p.nowait_uniform);
        assert(p.nowait_uniform_strength == -0.75f);
        assert(p.slot_ban_a[0] == kTokToolCalls && p.slot_ban_b[0] == 205);
        assert(p.slot_ban_a[1] == -1 && p.slot_ban_b[1] == kTokToolCalls);
    }

    // 4) Duplicate ban ID within a single slot -> canonicalized to single ban
    {
        auto s0 = make_slot_bias(nw_table, false, 0.0f, {kTokThinkOpen, kTokThinkOpen});
        const B4SlotBiasInput in[1] = {{s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())}};
        const auto p = plan_b4_pkt_row_bans_and_nowait(in, 1, false, nullptr, 0);
        assert(p.ingraph_ok && p.any_hard_ban && !p.hetero_hard_bans);
        assert(p.slot_ban_a[0] == -1 && p.slot_ban_b[0] == kTokThinkOpen);
    }

    // 5) Zero bans + zero nowait across all slots
    {
        const B4SlotBiasInput in[4] = {};
        const auto p = plan_b4_pkt_row_bans_and_nowait(in, 4, true, nw_table.data(), static_cast<int>(nw_table.size()));
        assert(p.ingraph_ok && !p.any_hard_ban && !p.hetero_hard_bans && !p.any_nowait_nonzero);
    }

    // 6) Fail-closed: >2 hard bans in any slot
    {
        auto s0 = make_slot_bias(nw_table, false, 0.0f, {kTokToolCalls, kTokThinkOpen, kTokThinkClose});
        auto s1 = make_slot_bias(nw_table, false, 0.0f, {kTokToolCalls});
        const B4SlotBiasInput in[2] = {
            {s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())},
            {s1.first.data(), s1.second.data(), static_cast<int>(s1.first.size())},
        };
        assert(!plan_b4_pkt_row_bans_and_nowait(in, 2, true, nw_table.data(), static_cast<int>(nw_table.size())).ingraph_ok);
    }

    // 7) Fail-closed: custom non-hard-ban user logit_bias outside nowait table
    {
        auto s0 = make_slot_bias(nw_table, false, 0.0f, {kTokToolCalls}, {{7777, -3.0f}});
        const B4SlotBiasInput in[1] = {{s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())}};
        assert(!plan_b4_pkt_row_bans_and_nowait(in, 1, true, nw_table.data(), static_cast<int>(nw_table.size())).ingraph_ok);
    }

    // 8) Fail-closed: positive think_close_ramp boost (even on nowait token or arbitrary token)
    {
        auto s0 = make_slot_bias(nw_table, true, -1.0f, {kTokToolCalls}, {{kTokThinkClose, +2.0f}});
        const B4SlotBiasInput in[1] = {{s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())}};
        assert(!plan_b4_pkt_row_bans_and_nowait(in, 1, true, nw_table.data(), static_cast<int>(nw_table.size())).ingraph_ok);
    }

    // 9) Fail-closed: NaN or +Inf bias value
    {
        const int32_t ids[1] = {42};
        const float v_nan[1] = {std::numeric_limits<float>::quiet_NaN()};
        const float v_inf[1] = {std::numeric_limits<float>::infinity()};
        const B4SlotBiasInput in_nan[1] = {{ids, v_nan, 1}};
        const B4SlotBiasInput in_inf[1] = {{ids, v_inf, 1}};
        assert(!plan_b4_pkt_row_bans_and_nowait(in_nan, 1, true, nw_table.data(), static_cast<int>(nw_table.size())).ingraph_ok);
        assert(!plan_b4_pkt_row_bans_and_nowait(in_inf, 1, true, nw_table.data(), static_cast<int>(nw_table.size())).ingraph_ok);
    }

    // 10) Fail-closed: valid nowait_bias when allow_nowait == false (e.g. do_lp == true)
    {
        auto s0 = make_slot_bias(nw_table, true, -1.0f, {kTokToolCalls});
        const B4SlotBiasInput in[1] = {{s0.first.data(), s0.second.data(), static_cast<int>(s0.first.size())}};
        assert(!plan_b4_pkt_row_bans_and_nowait(in, 1, /*allow_nowait=*/false, nw_table.data(), static_cast<int>(nw_table.size())).ingraph_ok);
    }

    // 11) Fail-closed: invalid B or null slots
    assert(!plan_b4_pkt_row_bans_and_nowait(nullptr, 4, true, nw_table.data(), static_cast<int>(nw_table.size())).ingraph_ok);
    {
        const B4SlotBiasInput in[1] = {};
        assert(!plan_b4_pkt_row_bans_and_nowait(in, 0, false, nullptr, 0).ingraph_ok);
        assert(!plan_b4_pkt_row_bans_and_nowait(in, kB4PktSamplerMaxSlots + 1, false, nullptr, 0).ingraph_ok);
    }

    std::puts("PASS planner hetero <think>/Answer bans + pure hetero bans + all fail-closed guards");
}

void test_pack_and_bit_exact_masking_parity() {
    constexpr int V = 1024;
    const std::vector<int32_t> nw_table = {101, 205, 317, 419};

    // Test M=1 (dk={0}), M=4 (all dk=0), M=10 (ragged with dk=0), M=16 (full K=3)
    struct Shape { int B; std::array<int, 4> dk; };
    const Shape shapes[] = {
        {1, {0, 0, 0, 0}},
        {4, {0, 0, 0, 0}},
        {4, {0, 3, 1, 2}},
        {4, {3, 3, 3, 3}},
    };

    for (const auto& sh : shapes) {
        const int B = sh.B;
        int row_off[4]{};
        int M = 0;
        for (int b = 0; b < B; ++b) {
            row_off[b] = M;
            M += 1 + sh.dk[static_cast<size_t>(b)];
        }

        // Mix: slot0=<think> 2 bans + nowait + top_k/top_p/min_p,
        //      slot1=greedy + 1 ban (including ban of token 0 on M==1!),
        //      slot2=pure temp + 1 ban overlapping nw_table,
        //      slot3=no bans + no nowait + min_p only
        const std::array<std::pair<std::vector<int32_t>, std::vector<float>>, 4> biases = {{
            make_slot_bias(nw_table, true, -1.25f, {9, 35}),
            make_slot_bias(nw_table, false, 0.0f, {0}),
            make_slot_bias(nw_table, true, -0.50f, {205}),
            make_slot_bias(nw_table, false, 0.0f, {}),
        }};
        B4SlotBiasInput b_in[4]{};
        for (int b = 0; b < B; ++b) {
            b_in[b] = {biases[static_cast<size_t>(b)].first.data(),
                       biases[static_cast<size_t>(b)].second.data(),
                       static_cast<int>(biases[static_cast<size_t>(b)].first.size())};
        }

        const auto plan = plan_b4_pkt_row_bans_and_nowait(
            b_in, B, /*allow_nowait=*/true, nw_table.data(), static_cast<int>(nw_table.size()));
        assert(plan.ingraph_ok);

        const B4SlotSampleInput base_slots[4] = {
            {0.6f, 0.92f, 0.04f, 64, 0x1111222233334444ULL, plan.slot_ban_a[0], plan.slot_ban_b[0]},
            {0.0f, 1.00f, 0.00f, 0,  0x5555666677778888ULL, plan.slot_ban_a[1], plan.slot_ban_b[1]},
            {0.8f, 1.00f, 0.00f, 0,  0x9999AAAABBBBCCCCULL, plan.slot_ban_a[2], plan.slot_ban_b[2]},
            {0.7f, 1.00f, 0.05f, 0,  0xDDDDEEEEFFFF0001ULL, plan.slot_ban_a[3], plan.slot_ban_b[3]},
        };

        // Construct adversarial logits where banned tokens AND reserved 992..995 have HUGE peaks (+25.0f)!
        std::vector<std::vector<float>> raw_logits(static_cast<size_t>(M), std::vector<float>(V));
        std::vector<int32_t> draft_ids(static_cast<size_t>(M), -1);
        std::vector<float> row_nw(static_cast<size_t>(M), 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k <= sh.dk[static_cast<size_t>(b)]; ++k) {
                const int m = row_off[b] + k;
                row_nw[static_cast<size_t>(m)] = plan.slot_nowait_strength[b];
                for (int v = 0; v < V; ++v) {
                    const uint64_t h = ref_splitmix64(uint64_t(m * 1315423911ULL + v * 2654435761ULL + M));
                    raw_logits[static_cast<size_t>(m)][static_cast<size_t>(v)] =
                        -2.0f + 5.0f * (static_cast<float>(h & 0xFFFFu) / 65535.0f);
                }
                // Plant overwhelming peaks on every candidate banned token + reserved + legitimate runner-up
                raw_logits[static_cast<size_t>(m)][0] = 24.0f;
                raw_logits[static_cast<size_t>(m)][9] = 25.0f;
                raw_logits[static_cast<size_t>(m)][35] = 24.5f;
                raw_logits[static_cast<size_t>(m)][205] = 26.0f;
                raw_logits[static_cast<size_t>(m)][993] = 30.0f;
                raw_logits[static_cast<size_t>(m)][(m * 47 + 500) % 900] = 10.0f;
                raw_logits[static_cast<size_t>(m)][(m * 47 + 503) % 900] = 9.8f;
                // Deliberately test drafting a banned token on k==0!
                if (k < sh.dk[static_cast<size_t>(b)]) {
                    draft_ids[static_cast<size_t>(m)] =
                        (k == 0 && plan.slot_ban_b[b] >= 0) ? plan.slot_ban_b[b] : ((m * 47 + 500) % 900);
                }
            }
        }

        for (bool dice : {false, true}) {
            B4RowSampleParam params[kB4PktSamplerMaxRows]{};
            assert(pack_b4_row_sample_params(
                base_slots, row_off, sh.dk.data(), B, M, V, dice, params) == M);

            // Verify no memset(0) leak: slot 3 (no bans) MUST have ban_a == -1, ban_b == -1!
            if (B == 4) {
                for (int k = 0; k <= sh.dk[3]; ++k) {
                    const auto& p3 = params[row_off[3] + k];
                    assert(p3.ban_a == -1 && p3.ban_b == -1 && p3._pad0 == 0u);
                }
            }

            // Path A: Wave-130C in-graph packet row-ban mask + per-row nowait + W128-B sampler
            auto logits_pkt = raw_logits;
            cpu_mask_banned_and_reserved_pkt(logits_pkt, params, M, V, /*mask_reserved=*/true, nullptr);
            cpu_apply_nowait_per_row(logits_pkt, nw_table, row_nw, M, V, -1, -1);

            // Path B: Legacy eager per-slot sampler_apply_bias_kernel (-1e30f) + per-slot sampler
            auto logits_eager = raw_logits;
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k <= sh.dk[static_cast<size_t>(b)]; ++k) {
                    const int m = row_off[b] + k;
                    cpu_apply_eager_bias(
                        logits_eager[static_cast<size_t>(m)],
                        biases[static_cast<size_t>(b)].first,
                        biases[static_cast<size_t>(b)].second,
                        /*mask_reserved=*/true);
                }
            }

            // Path C: Legacy per-slot shared mask_banned_and_reserved_logits (-INFINITY) + nowait
            auto logits_shared = raw_logits;
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k <= sh.dk[static_cast<size_t>(b)]; ++k) {
                    const int m = row_off[b] + k;
                    const int32_t ba = plan.slot_ban_a[b];
                    const int32_t bb = plan.slot_ban_b[b];
                    if (ba >= 0) logits_shared[static_cast<size_t>(m)][static_cast<size_t>(ba)] = -std::numeric_limits<float>::infinity();
                    if (bb >= 0) logits_shared[static_cast<size_t>(m)][static_cast<size_t>(bb)] = -std::numeric_limits<float>::infinity();
                    for (int r = kReservedLo; r <= kReservedHi; ++r) {
                        logits_shared[static_cast<size_t>(m)][static_cast<size_t>(r)] = -std::numeric_limits<float>::infinity();
                    }
                    if (plan.slot_nowait_strength[b] != 0.0f) {
                        for (int32_t id : nw_table) {
                            if (id != ba && id != bb) {
                                logits_shared[static_cast<size_t>(m)][static_cast<size_t>(id)] += plan.slot_nowait_strength[b];
                            }
                        }
                    }
                }
            }

            // Assert exact float-bit parity between Path A and Path C on EVERY single logit!
            for (int m = 0; m < M; ++m) {
                for (int v = 0; v < V; ++v) {
                    assert(std::bit_cast<uint32_t>(logits_pkt[static_cast<size_t>(m)][static_cast<size_t>(v)]) ==
                           std::bit_cast<uint32_t>(logits_shared[static_cast<size_t>(m)][static_cast<size_t>(v)]));
                }
            }

            // Assert 100% bit-identical sampler outputs across Path A, Path B (-1e30f), and Path C (-INFINITY)!
            for (int b = 0; b < B; ++b) {
                const auto& sp = base_slots[b];
                for (int k = 0; k <= sh.dk[static_cast<size_t>(b)]; ++k) {
                    const int m = row_off[b] + k;
                    const auto& rp = params[m];
                    const RowOut out_pkt = ref_sample_row(
                        logits_pkt[static_cast<size_t>(m)],
                        (rp.flags & kB4SampleFlagGreedy) ? 0.0f : rp.temperature,
                        (rp.flags & kB4SampleFlagHasTopK) ? rp.top_k : 0,
                        (rp.flags & kB4SampleFlagHasTopP) ? rp.top_p : 1.0f,
                        (rp.flags & kB4SampleFlagHasMinP) ? rp.min_p : 0.0f,
                        rp.rng_seed, rp.row_k, draft_ids[static_cast<size_t>(m)],
                        (rp.flags & kB4SampleFlagDice) != 0u, /*mask_reserved=*/true);
                    const RowOut out_eager = ref_sample_row(
                        logits_eager[static_cast<size_t>(m)],
                        sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                        sp.rng_seed, k, draft_ids[static_cast<size_t>(m)],
                        dice && (sp.temperature > 1e-6f), /*mask_reserved=*/true);
                    const RowOut out_shared = ref_sample_row(
                        logits_shared[static_cast<size_t>(m)],
                        sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                        sp.rng_seed, k, draft_ids[static_cast<size_t>(m)],
                        dice && (sp.temperature > 1e-6f), /*mask_reserved=*/true);
                    assert(out_pkt == out_eager);
                    assert(out_pkt == out_shared);
                    // Banned and reserved tokens are NEVER emitted and banned drafts are NEVER accepted!
                    assert(out_pkt.token != rp.ban_a && out_pkt.token != rp.ban_b);
                    assert(out_pkt.token < kReservedLo || out_pkt.token > kReservedHi);
                    if (draft_ids[static_cast<size_t>(m)] >= 0 &&
                        (draft_ids[static_cast<size_t>(m)] == rp.ban_a ||
                         draft_ids[static_cast<size_t>(m)] == rp.ban_b)) {
                        assert(out_pkt.accepted == 0);
                    }
                    // Slot 3 has NO ban on token 0/9/35/205 -> surviving min_p support is {0, 9, 35, 205}!
                    if (b == 3) {
                        assert(out_pkt.token == 0 || out_pkt.token == 9 ||
                               out_pkt.token == 35 || out_pkt.token == 205);
                    }
                    // Slot 1 is greedy and banned token 0 (24.0), NOT token 205 (26.0) -> picks 205!
                    if (b == 1) assert(out_pkt.token == 205);
                }
            }
        }

        // Verify do_lp save + restore recovers EVERY original raw banned logit bit-for-bit!
        {
            B4RowSampleParam params[kB4PktSamplerMaxRows]{};
            assert(pack_b4_row_sample_params(
                base_slots, row_off, sh.dk.data(), B, M, V, /*dice=*/false, params) == M);
            auto logits_lp = raw_logits;
            std::vector<std::array<float, 2>> saved;
            cpu_mask_banned_and_reserved_pkt(logits_lp, params, M, V, /*mask_reserved=*/false, &saved);
            for (int m = 0; m < M; ++m) {
                if (params[m].ban_a >= 0) assert(std::isinf(logits_lp[static_cast<size_t>(m)][static_cast<size_t>(params[m].ban_a)]));
                if (params[m].ban_b >= 0) assert(std::isinf(logits_lp[static_cast<size_t>(m)][static_cast<size_t>(params[m].ban_b)]));
            }
            cpu_restore_banned_pkt(logits_lp, params, M, V, saved);
            for (int m = 0; m < M; ++m) {
                for (int v = 0; v < V; ++v) {
                    assert(std::bit_cast<uint32_t>(logits_lp[static_cast<size_t>(m)][static_cast<size_t>(v)]) ==
                           std::bit_cast<uint32_t>(raw_logits[static_cast<size_t>(m)][static_cast<size_t>(v)]));
                }
            }
        }
    }

    // Out-of-range bans (>= V or < 0) sanitized to -1 (never token 0)
    {
        const B4SlotSampleInput s[1] = {{0.6f, 1.0f, 0.0f, 0, 1ULL, -5, 999999}};
        const int ro[1] = {0}, dk[1] = {0};
        B4RowSampleParam out[1]{};
        assert(pack_b4_row_sample_params(s, ro, dk, 1, 1, 1024, false, out) == 1);
        assert(out[0].ban_a == -1 && out[0].ban_b == -1);
    }

    std::puts("PASS bit-exact row-ban masking + nowait + do_lp restore parity (M=1,4,10,16; greedy+DICE+non-DICE)");
}

struct MockGraphKey {
    int M = 0;
    bool prefix_only = false;
    int sample_mode = 0;
    uint32_t slot_dk_packed = 0;
    uint64_t slot_perm_key = 0;
    int32_t banned_tok = -1;
    int32_t banned_tok2 = -1;
    bool pkt_row_bans = false;
    bool nowait_in_graph = false;
    bool nowait_per_row = false;
    auto operator<=>(const MockGraphKey&) const = default;
};

void test_live_workload_collapse_and_flag_off_parity() {
    // Replays a realistic 566-step B=4 multi-turn workload mirroring Wave-128+129A live silicon:
    // ~13% homogeneous-ban steps + ~87% heterogeneous <think>/Answer/think-exit-32 steps.
    const std::vector<int32_t> nw_table = {101, 205, 317, 419};
    constexpr int32_t kTool = 9, kThink = 34, kEndThink = 35;

    enum class Phase { ThinkFirst32, ThinkPost32, AnswerBanThink, AnswerNoBan };
    auto bias_for = [&](Phase ph) {
        switch (ph) {
            case Phase::ThinkFirst32:   return make_slot_bias(nw_table, true, -1.0f, {kTool, kEndThink});
            case Phase::ThinkPost32:    return make_slot_bias(nw_table, true, -1.0f, {kTool});
            case Phase::AnswerBanThink: return make_slot_bias(nw_table, false, 0.0f, {kThink});
            case Phase::AnswerNoBan:    return make_slot_bias(nw_table, false, 0.0f, {});
        }
        return make_slot_bias(nw_table, false, 0.0f, {});
    };

    const std::array<std::array<Phase, 4>, 8> patterns = {{
        {Phase::ThinkFirst32,   Phase::ThinkFirst32,   Phase::ThinkFirst32,   Phase::ThinkFirst32},   // homo
        {Phase::ThinkFirst32,   Phase::ThinkPost32,    Phase::ThinkFirst32,   Phase::ThinkPost32},    // hetero
        {Phase::ThinkPost32,    Phase::ThinkPost32,    Phase::AnswerBanThink, Phase::ThinkFirst32},   // hetero
        {Phase::ThinkPost32,    Phase::AnswerNoBan,    Phase::AnswerBanThink, Phase::ThinkPost32},    // hetero
        {Phase::AnswerBanThink, Phase::AnswerNoBan,    Phase::ThinkPost32,    Phase::AnswerBanThink}, // hetero
        {Phase::AnswerNoBan,    Phase::AnswerBanThink, Phase::AnswerNoBan,    Phase::AnswerBanThink}, // hetero
        {Phase::ThinkFirst32,   Phase::AnswerNoBan,    Phase::ThinkPost32,    Phase::AnswerNoBan},    // hetero
        {Phase::AnswerNoBan,    Phase::AnswerNoBan,    Phase::AnswerNoBan,    Phase::AnswerNoBan},    // homo
    }};

    for (bool row_bans_flag : {false, true}) {
        int pkt_calls = 0, pkt_fallbacks = 0, row_bans_steps = 0, perm_collapsed_cnt = 0, full_graph_cnt = 0;
        std::map<int, std::set<MockGraphKey>> keys_by_m;

        for (int step = 0; step < 566; ++step) {
            // Mix of ragged dk in [0..3], M in [4..16] covering all 4^4 = 256 dk tuples
            const int dk[4] = {step % 4, (step / 4) % 4, (step / 16) % 4, (step / 64) % 4};
            int M = 0;
            uint64_t legacy_perm = 0;
            uint32_t dk_packed = 0;
            for (int b = 0; b < 4; ++b) {
                dk_packed |= w127a::pack_slot_k(b, dk[b], /*ragged_k4=*/true);
                for (int k = 0; k <= dk[b]; ++k, ++M) {
                    legacy_perm |= uint64_t(12 + b) << (4 * M);
                }
            }

            // Pick pattern (~13.3% homogeneous on steps where step%8 == 0, ~86.7% heterogeneous)
            const int pat_idx = (step % 8 == 0) ? ((step / 8) % 2 == 0 ? 0 : 7) : (1 + (step % 6));
            const auto& pat = patterns[static_cast<size_t>(pat_idx)];

            std::array<std::pair<std::vector<int32_t>, std::vector<float>>, 4> sb;
            B4SlotBiasInput b_in[4]{};
            w111::B4PerRowNowaitSlotInput w111_in[4]{};
            for (int b = 0; b < 4; ++b) {
                sb[static_cast<size_t>(b)] = bias_for(pat[static_cast<size_t>(b)]);
                b_in[b] = {sb[static_cast<size_t>(b)].first.data(),
                           sb[static_cast<size_t>(b)].second.data(),
                           static_cast<int>(sb[static_cast<size_t>(b)].first.size())};
                w111_in[b] = {b_in[b].bias_ids, b_in[b].bias_vals, b_in[b].num_bias};
            }

            // Legacy lines 38734-38786
            auto slot_bans = [&](int b, int32_t (&out)[2]) -> bool {
                out[0] = out[1] = -1;
                const int n = b_in[b].num_bias;
                if (n > 2) return false;
                for (int k = 0; k < n; ++k) {
                    if (!(b_in[b].bias_vals[k] <= kB4HardBanThreshold)) return false;
                    out[k] = b_in[b].bias_ids[k];
                }
                if (out[0] > out[1]) std::swap(out[0], out[1]);
                return true;
            };
            int32_t first[2], cur[2];
            bool has_user_bias = !slot_bans(0, first);
            for (int b = 1; b < 4 && !has_user_bias; ++b) {
                has_user_bias = !slot_bans(b, cur) || cur[0] != first[0] || cur[1] != first[1];
            }
            int32_t ban_a = has_user_bias ? -1 : first[0];
            int32_t ban_b = has_user_bias ? -1 : first[1];
            bool nw_in_graph = false, nw_per_row = false;
            if (has_user_bias) {
                const auto nw_p = w111::plan_b4_per_row_nowait_bias(
                    w111_in, 4, nw_table.data(), static_cast<int>(nw_table.size()));
                if (nw_p.ingraph_ok && nw_p.any_nonzero) {
                    has_user_bias = false;
                    nw_in_graph = true;
                    nw_per_row = !nw_p.uniform;
                    ban_a = nw_p.ban_a;
                    ban_b = nw_p.ban_b;
                }
            }

            // Wave-130C promotion vs flag OFF
            bool pkt_used = false;
            bool row_bans_used = false;
            if (b4_pkt_row_bans_active(row_bans_flag, true, true, true, 4, M, 131072, false, true)) {
                const auto rb = plan_b4_pkt_row_bans_and_nowait(
                    b_in, 4, true, nw_table.data(), static_cast<int>(nw_table.size()));
                assert(rb.ingraph_ok);
                pkt_used = true;
                row_bans_used = true;
                has_user_bias = false;
                ban_a = -1;
                ban_b = -1;
                nw_in_graph = rb.any_nowait_nonzero;
                nw_per_row = rb.any_nowait_nonzero;
                ++pkt_calls;
                if (rb.any_hard_ban) ++row_bans_steps;
            } else {
                if (b4_pkt_sampler_eligible(true, true, has_user_bias, true, M, 131072)) {
                    pkt_used = true;
                    ++pkt_calls;
                } else {
                    ++pkt_fallbacks;
                }
            }

            const auto gm = w124::verify_graph(/*eligible=*/true, has_user_bias, /*fix=*/true);
            if (gm == w124::VerifyGraph::full) ++full_graph_cnt;

            const uint64_t collapsed = collapsed_perm_key_with_pkt_sampler(
                /*packet_scan=*/true, /*hist11=*/true, /*sampled=*/true, /*uniform=*/false,
                pkt_used, has_user_bias, /*router_mask=*/0u, /*compact_layout_safe=*/true);
            if (collapsed) ++perm_collapsed_cnt;

            MockGraphKey k{};
            k.M = M;
            k.prefix_only = (gm == w124::VerifyGraph::prefix);
            k.sample_mode = verify_sample_mode(true, false, pkt_used);
            k.slot_dk_packed = pkt_used ? 0u : dk_packed;
            k.slot_perm_key = collapsed ? collapsed : legacy_perm;
            k.banned_tok = ban_a;
            k.banned_tok2 = ban_b;
            k.pkt_row_bans = row_bans_used;
            k.nowait_in_graph = nw_in_graph;
            k.nowait_per_row = nw_per_row;
            keys_by_m[M].insert(k);
        }

        int total_distinct_keys = 0;
        for (const auto& [m, ks] : keys_by_m) {
            total_distinct_keys += static_cast<int>(ks.size());
            if (row_bans_flag) {
                // At most 2 keys per M: (nowait=false) and (nowait=true, per_row=true), ZERO ban explosion!
                assert(ks.size() <= 2u);
                for (const auto& k : ks) {
                    assert(!k.prefix_only);
                    assert(k.sample_mode == 3);
                    assert(k.slot_dk_packed == 0u);
                    assert(k.slot_perm_key == 2u);
                    assert(k.banned_tok == -1 && k.banned_tok2 == -1);
                    assert(k.pkt_row_bans);
                }
            }
        }

        if (!row_bans_flag) {
            // Reproduces live-silicon 7330681 behavior: only ~12.5% collapsed, massive fallback & graph explosion
            assert(pkt_calls == 71);
            assert(pkt_fallbacks == 495);
            assert(perm_collapsed_cnt == 71);
            assert(full_graph_cnt == 71);
            assert(row_bans_steps == 0);
            assert(total_distinct_keys > 100);
            std::printf("PASS flag OFF (7330681 baseline): calls=%d/566 fallbacks=%d perm_collapsed=%d full_graph=%d distinct_keys=%d\n",
                        pkt_calls, pkt_fallbacks, perm_collapsed_cnt, full_graph_cnt, total_distinct_keys);
        } else {
            // Wave-130C ON: 100.0% pkt_sampler, 0 fallbacks, 100.0% perm_collapsed, 100.0% full graph!
            assert(pkt_calls == 566);
            assert(pkt_fallbacks == 0);
            assert(perm_collapsed_cnt == 566);
            assert(full_graph_cnt == 566);
            assert(row_bans_steps > 500 && row_bans_steps < 566); // pure AnswerNoBan steps don't inflate row_bans_steps
            assert(total_distinct_keys <= static_cast<int>(keys_by_m.size()) * 2);
            std::printf("PASS flag ON  (Wave-130C):        calls=%d/566 fallbacks=%d perm_collapsed=%d full_graph=%d row_bans_steps=%d distinct_keys=%d (across %zu M)\n",
                        pkt_calls, pkt_fallbacks, perm_collapsed_cnt, full_graph_cnt, row_bans_steps,
                        total_distinct_keys, keys_by_m.size());
        }
    }
}

void test_parse_signature_zero_opaque() {
    using hf::any_order::Arg;
    const auto s_mask = hf::any_order::parse_signature(
        "void hf::nemochonk::(anonymous namespace)::mask_banned_and_reserved_logits_pkt_kernel("
        "float*, hf::nemochonk::w128b::B4RowSampleParam const*, int, int, bool, float*)");
    assert(!s_mask.opaque && !s_mask.uses_globals);
    assert(s_mask.args.size() == 6u);
    assert(s_mask.args[0] == Arg::Write);
    assert(s_mask.args[1] == Arg::Read);
    assert(s_mask.args[2] == Arg::Value);
    assert(s_mask.args[3] == Arg::Value);
    assert(s_mask.args[4] == Arg::Value);
    assert(s_mask.args[5] == Arg::Write);

    const auto s_rest = hf::any_order::parse_signature(
        "void hf::nemochonk::(anonymous namespace)::restore_banned_logits_pkt_kernel("
        "float*, hf::nemochonk::w128b::B4RowSampleParam const*, int, int, float const*)");
    assert(!s_rest.opaque && !s_rest.uses_globals);
    assert(s_rest.args.size() == 5u);
    assert(s_rest.args[0] == Arg::Write);
    assert(s_rest.args[1] == Arg::Read);
    assert(s_rest.args[2] == Arg::Value);
    assert(s_rest.args[3] == Arg::Value);
    assert(s_rest.args[4] == Arg::Read);

    std::puts("PASS parse_signature opaque=0 uses_globals=0 for mask/restore pkt row-ban kernels");
}

} // namespace

int main() {
    test_struct_layout_and_registry();
    test_planner_hetero_bans_and_fail_closed();
    test_pack_and_bit_exact_masking_parity();
    test_live_workload_collapse_and_flag_off_parity();
    test_parse_signature_zero_opaque();
    std::puts("ALL W130-C PKT SAMPLER ROW-BANS CPU TESTS PASS");
    return 0;
}
