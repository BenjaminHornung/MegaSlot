// ============================================================================
// Wave-123 Track F (Astra 6.3 High, Rank C) -- NEFON_B4_SPILLED_VERIFY_GRAPH
// Standalone C++20 CPU verification suite (0 % GPU, ASan+UBSan, -Werror).
//
// Covers:
//   1. settings_registry.hpp: NEFON_B4_SPILLED_VERIFY_GRAPH registered, default "0", validates.
//   2. Default OFF: exhaustive sweep => the gate rejects with `Disabled` for EVERY other input,
//      and the legacy d6f3021 remote-intent bit is reproduced verbatim (100 % identical reject).
//   3. Eligibility gate matrix (fail closed): spilled W49A + W117 GPU idx eligible for THIS packet +
//      mapped pointers + no CPU MQA + no tier transition + Pro VII would NOT really dispatch.
//      M=12 above the crossover passes, M=4 above the crossover fails closed (pro7_would_dispatch),
//      M=4 below the W114 crossover passes; every reject reason is reachable exactly once.
//   4. Actual-dispatch predicate vs legacy bit: they differ exactly where Astra says (M>4, below
//      crossover), and agree everywhere else.
//   5. Graph key: hot vs spilled never collide; bucket / M / slot_mask / adapter / depth / stride /
//      gen each produce distinct keys; LRU eviction + rearm/stride invalidation (model of
//      find_or_evict_graph_entry E 34619-34632 with the REAL key type).
//   6. Telemetry atomics.
//   7. Static no-sync / capture-safety audit of nemochonk_engine.cu (source contracts; SKIP if the
//      source tree is not reachable from __FILE__).
// ============================================================================

#include "nemochonk_w123_b4_spill_graphs.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_fail = 0;
int g_skip = 0;

void check_impl(bool ok, const char* expr, int line, const char* detail = nullptr) noexcept {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        if (detail && detail[0]) std::fprintf(stderr, "[FAIL] line %d: %s (%s)\n", line, expr, detail);
        else std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)
#define CHECK_MSG(expr, msg) check_impl((expr), #expr, __LINE__, (msg))

using hf::nemochonk::w123::B4SpillGraphEligibility;
using hf::nemochonk::w123::B4SpillGraphEligibilityInput;
using hf::nemochonk::w123::B4SpillGraphKeyExt;
using hf::nemochonk::w123::B4SpillGraphReject;
using hf::nemochonk::w123::Pro7B4LayerDispatchInput;
using R = B4SpillGraphReject;

// Live-like W49A spilled layout ([M] Live 145-149: stride 2,097,152, 4 slots, INT4 idx 72 B rows).
constexpr int kStride = 2097152;              // pageable_slot_cap_ == batch_active_slot_phys_stride()
constexpr int kSlots = 4;
constexpr size_t kIdxRowBytes = 72;           // dsa_idx_k_row_bytes_ (INT4 WHT-128 + scales)
constexpr size_t kIdxLayerBytes = size_t(kSlots) * size_t(kStride) * kIdxRowBytes;  // 576 MiB
constexpr int kTopk = 2048;
constexpr uint32_t kPro7Slots = 4;
constexpr uint64_t kPro7Stride = 1550208ull;  // 4 partitions x 1,550,208 rows on the Pro VII
constexpr int kNativeAutoMinPos = 393216;     // W114: NEFON_PRO7_NATIVE_AUTO_MIN_POS
constexpr int kHotCap = 32768;                // slot_hot_vram_cap_

// A fully eligible verify packet: B=4, K=2 drafts -> M=12 rows at 50K..183K, all below the crossover.
struct Packet {
    int32_t gdp_slots[16] = {};
    int32_t slot_phys_base[16] = {};
    int32_t row_lens[16] = {};
    int32_t row_last_pos[16] = {};
    int M = 12;
};

Packet make_packet(int M, int base_len, int step /*rows per slot*/) {
    Packet p{};
    p.M = M;
    for (int m = 0; m < M; ++m) {
        const int slot = (step > 0) ? (m / step) : (m % kSlots);
        const int len = base_len + ((step > 0) ? (m % step) : 0) + m;  // strictly causal within a slot
        p.gdp_slots[m] = slot;
        p.slot_phys_base[m] = slot * kStride;
        p.row_lens[m] = len;
        p.row_last_pos[m] = len - 1;
    }
    return p;
}

B4SpillGraphEligibilityInput eligible_input(const Packet& pkt) {
    B4SpillGraphEligibilityInput in{};
    in.opt_in = true;
    in.w49a_spilled_active = true;
    in.hot_vram_tier_active = false;
    in.batch_slab_mode = false;
    in.pkt_slab_mode = true;
    in.audit_enabled = false;
    in.cpu_mqa_runtime = false;
    in.max_batch_slots = kSlots;
    in.batch_slot_cap = kStride;
    in.max_spec_m = 16;
    in.gpu_idx_opt_in = true;
    in.idx_int4 = true;
    in.dev_kv_ptr_ok = true;
    in.dev_idx_ptr_ok = true;
    in.kv_row_offset = 0;
    in.pageable_slot_cap = kStride;
    in.idx_layer_bytes = kIdxLayerBytes;
    in.idx_row_bytes = kIdxRowBytes;
    in.gdp_slots = pkt.gdp_slots;
    in.slot_phys_base = pkt.slot_phys_base;
    in.row_lens = pkt.row_lens;
    in.row_last_pos = pkt.row_last_pos;
    in.M = pkt.M;
    // Pro VII connected, multi-slot ready, native-auto crossover (W114). Rows below it stay local.
    Pro7B4LayerDispatchInput& p = in.pro7;
    p.pro7_b4_multi_slot_active = true;
    p.pkt_slab_mode = true;
    p.kv_mode_k4v2 = true;
    p.idx_int4 = true;
    p.shape_ok = true;
    p.M = pkt.M;
    p.mapped_ptrs_ok = true;
    p.call_site_ok = true;
    p.dev_scratch_ok = true;
    p.slot_phys_stride = static_cast<uint64_t>(kStride);
    p.gdp_slots = pkt.gdp_slots;
    p.row_lens = pkt.row_lens;
    p.dsa_topk = kTopk;
    p.slot_hot_vram_cap = kHotCap;
    p.pro7_min_pos = kNativeAutoMinPos;
    p.pro7_num_slots = kPro7Slots;
    p.pro7_slot_stride = kPro7Stride;
    p.hot_vram_tier_active = false;
    return in;
}

B4SpillGraphEligibility resolve(const B4SpillGraphEligibilityInput& in) {
    return hf::nemochonk::w123::resolve_b4_spilled_graph_eligibility(in);
}

// ---------------------------------------------------------------------------
// 1. Settings registry
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    const hf::settings::Spec* s = nullptr;
    std::unordered_set<std::string> seen;
    for (const auto& sp : reg) {
        CHECK_MSG(seen.insert(std::string(sp.name)).second, sp.name);  // unique names
        if (std::string_view(sp.name) == "NEFON_B4_SPILLED_VERIFY_GRAPH") s = &sp;
    }
    CHECK(s != nullptr);
    if (!s) return;
    CHECK(s->type == hf::settings::Type::Bool);
    CHECK(std::string(s->default_value) == "0");   // default OFF
    CHECK(!s->reserved);                           // wired to a code path
    CHECK(std::string_view(s->doc).find("Wave-123 F") != std::string_view::npos);
    const auto rep = hf::settings::validate({"NEFON_B4_SPILLED_VERIFY_GRAPH=1"});
    CHECK(rep.ok());
    CHECK(rep.unknown.empty());
    const auto rep0 = hf::settings::validate({"NEFON_B4_SPILLED_VERIFY_GRAPH=0"});
    CHECK(rep0.ok());
    // Sibling flags this feature depends on are registered too.
    bool has_gpu_idx = false, has_unlock = false, has_w49a = false;
    for (const auto& sp : reg) {
        const std::string_view n(sp.name);
        if (n == "NEFON_B4_SPILL_GPU_IDX") has_gpu_idx = true;
        if (n == "NEFON_BATCH_HUGEPAGE_AND_UNLOCK") has_unlock = true;
        if (n == "NEFON_W49A_BATCH_DECODE") has_w49a = true;
    }
    CHECK(has_gpu_idx && has_unlock && has_w49a);
}

// ---------------------------------------------------------------------------
// 2. Default OFF: exhaustive equivalence with the d6f3021 eager path
// ---------------------------------------------------------------------------
void test_default_off_exhaustive() {
    const Packet pkt = make_packet(12, 50800, 3);
    B4SpillGraphEligibilityInput base = eligible_input(pkt);
    // Flip every boolean of the input (except opt_in) through all 2^11 combinations and vary M: with
    // opt_in=false the gate must ALWAYS answer Disabled and never touch any other branch.
    bool all_disabled = true;
    int combos = 0;
    for (uint32_t mask = 0; mask < (1u << 11); ++mask) {
        B4SpillGraphEligibilityInput in = base;
        in.opt_in = false;
        in.w49a_spilled_active = (mask >> 0) & 1u;
        in.hot_vram_tier_active = (mask >> 1) & 1u;
        in.batch_slab_mode = (mask >> 2) & 1u;
        in.pkt_slab_mode = (mask >> 3) & 1u;
        in.audit_enabled = (mask >> 4) & 1u;
        in.cpu_mqa_runtime = (mask >> 5) & 1u;
        in.gpu_idx_opt_in = (mask >> 6) & 1u;
        in.idx_int4 = (mask >> 7) & 1u;
        in.dev_kv_ptr_ok = (mask >> 8) & 1u;
        in.dev_idx_ptr_ok = (mask >> 9) & 1u;
        in.pro7.pro7_b4_multi_slot_active = (mask >> 10) & 1u;
        in.M = (mask % 3 == 0) ? 12 : ((mask % 3 == 1) ? 4 : 1);
        const auto e = resolve(in);
        ++combos;
        if (e.eligible || e.reject != R::Disabled || e.phys_stride != 0) all_disabled = false;
    }
    CHECK(all_disabled);
    CHECK(combos == 2048);
    // Even a deliberately hostile packet (CPU-idx-shaped, Pro VII above crossover) is still "Disabled".
    B4SpillGraphEligibilityInput bad = base;
    bad.opt_in = false;
    bad.slot_phys_base = nullptr;
    bad.row_lens = nullptr;
    bad.pro7.pro7_min_pos = 0;   // legacy 32K gate => would route to Pro VII
    const auto e = resolve(bad);
    CHECK(!e.eligible && e.reject == R::Disabled);

    // The default value of the env helper is OFF when unset.
    CHECK(!hf::nemochonk::w123::parse_env_bool_default("NEFON_W123_UNSET_PROBE", false));
    CHECK(hf::nemochonk::w123::parse_env_bool_default("NEFON_W123_UNSET_PROBE", true));
    // The opt-in is read through the exact env name used by the registry.
    CHECK(std::string_view(hf::nemochonk::w123::kB4SpilledVerifyGraphEnv) == "NEFON_B4_SPILLED_VERIFY_GRAPH");

    // Legacy d6f3021 remote-intent bit reproduced verbatim (E 36746-36747 / E 19494-19495):
    //   pro7_b4_multi_slot_active() && disjoint_slot_mode && w49a_spilled_batch_ok && (max_row_len > topk_cap)
    CHECK(!hf::nemochonk::w123::legacy_b4_remote_intent(true, true, true, 2048, 2048));
    CHECK(hf::nemochonk::w123::legacy_b4_remote_intent(true, true, true, 2049, 2048));
    CHECK(!hf::nemochonk::w123::legacy_b4_remote_intent(false, true, true, 183000, 2048));
    CHECK(!hf::nemochonk::w123::legacy_b4_remote_intent(true, false, true, 183000, 2048));
    CHECK(!hf::nemochonk::w123::legacy_b4_remote_intent(true, true, false, 183000, 2048));
    // ... and it ignores M entirely (the Astra finding: it tests sparse length + readiness only).
    CHECK(hf::nemochonk::w123::legacy_b4_remote_intent(true, true, true, 183000, 2048));  // M=12 or M=4 alike
}

// ---------------------------------------------------------------------------
// 3. Eligibility gate matrix
// ---------------------------------------------------------------------------
void test_gate_matrix() {
    const Packet pkt = make_packet(12, 50800, 3);   // 4 slots x 3 rows, 50,800..183,000-ish, all < 393,216
    const B4SpillGraphEligibilityInput base = eligible_input(pkt);
    {
        const auto e = resolve(base);
        CHECK(e.eligible);
        CHECK(e.reject == R::None);
        CHECK(e.phys_stride == kStride);
    }
    // Each reject reason is reachable exactly by breaking exactly one precondition.
    struct Case { const char* name; B4SpillGraphReject want; void (*mut)(B4SpillGraphEligibilityInput&); };
    const Case cases[] = {
        {"opt_in=0", R::Disabled, [](auto& i) { i.opt_in = false; }},
        {"not spilled", R::NotSpilled, [](auto& i) { i.w49a_spilled_active = false; }},
        {"hot tier active", R::HotTierActive, [](auto& i) { i.hot_vram_tier_active = true; }},
        {"audit dumper", R::AuditDumper, [](auto& i) { i.audit_enabled = true; }},
        {"legacy slab", R::SlabMode, [](auto& i) { i.batch_slab_mode = true; }},
        {"pkt not disjoint", R::NotDisjointPkt, [](auto& i) { i.pkt_slab_mode = false; }},
        {"kv ptr null", R::MappedPtrNull, [](auto& i) { i.dev_kv_ptr_ok = false; }},
        {"idx ptr null", R::MappedPtrNull, [](auto& i) { i.dev_idx_ptr_ok = false; }},
        {"cpu mqa", R::CpuMqaRuntime, [](auto& i) { i.cpu_mqa_runtime = true; }},
        {"M=0", R::BadM, [](auto& i) { i.M = 0; }},
        {"M>max", R::BadM, [](auto& i) { i.M = 17; i.max_spec_m = 16; }},
        {"gpu idx off", R::GpuIdxDisabled, [](auto& i) { i.gpu_idx_opt_in = false; }},
        {"fp8 idx", R::StrideMismatch, [](auto& i) { i.idx_int4 = false; }},
        {"stride != cap", R::StrideMismatch, [](auto& i) { i.batch_slot_cap = kStride / 2; }},
        {"pageable cap 0", R::StrideMismatch, [](auto& i) { i.pageable_slot_cap = 0; }},
        {"kv_row_offset", R::StrideMismatch, [](auto& i) { i.kv_row_offset = 1; }},
        {"pool too small", R::StrideMismatch, [](auto& i) { i.idx_layer_bytes = kIdxRowBytes * 100; }},
        {"1 slot", R::StrideMismatch, [](auto& i) { i.max_batch_slots = 1; }},
        {"phys base mismatch", R::CpuIdxFallback, [](auto& i) { i.slot_phys_base = nullptr; }},
        {"row_len 0", R::CpuIdxFallback, [](auto& i) { i.row_lens = nullptr; }},
    };
    for (const auto& c : cases) {
        B4SpillGraphEligibilityInput in = base;
        c.mut(in);
        const auto e = resolve(in);
        CHECK_MSG(!e.eligible, c.name);
        CHECK_MSG(e.reject == c.want, c.name);
        CHECK_MSG(e.phys_stride == 0, c.name);
    }
    // Packet-level CPU-idx fallbacks with real arrays (W117 packet contract).
    {
        auto expect_fallback = [&](Packet p, const char* name) {
            B4SpillGraphEligibilityInput in = eligible_input(p);
            const auto e = resolve(in);
            CHECK_MSG(!e.eligible && e.reject == R::CpuIdxFallback, name);
        };
        Packet q = pkt; q.slot_phys_base[5] += 1; expect_fallback(q, "slot_phys_base off by one");
        q = pkt; q.gdp_slots[7] = -1; expect_fallback(q, "gdp_slots -1");
        q = pkt; q.gdp_slots[7] = kSlots; expect_fallback(q, "gdp_slots out of range");
        q = pkt; q.row_lens[2] = 0; expect_fallback(q, "row_len 0");
        q = pkt; q.row_lens[2] = kStride + 1; expect_fallback(q, "row_len > stride");
        q = pkt; q.row_last_pos[3] = q.row_lens[3]; expect_fallback(q, "row_last_pos != len-1");
        q = pkt; q.slot_phys_base[9] = 2 * kStride; q.gdp_slots[9] = 3; expect_fallback(q, "base/slot disagree");
    }
    // Precedence: a step that breaks several preconditions reports the FIRST one in the documented order.
    {
        B4SpillGraphEligibilityInput in = base;
        in.hot_vram_tier_active = true; in.audit_enabled = true; in.dev_kv_ptr_ok = false;
        CHECK(resolve(in).reject == R::HotTierActive);
        in = base; in.audit_enabled = true; in.dev_kv_ptr_ok = false;
        CHECK(resolve(in).reject == R::AuditDumper);
        in = base; in.dev_kv_ptr_ok = false; in.cpu_mqa_runtime = true;
        CHECK(resolve(in).reject == R::MappedPtrNull);
        in = base; in.cpu_mqa_runtime = true; in.gpu_idx_opt_in = false;
        CHECK(resolve(in).reject == R::CpuMqaRuntime);
        in = base; in.gpu_idx_opt_in = false; in.batch_slot_cap = 7;
        CHECK(resolve(in).reject == R::GpuIdxDisabled);
        in = base; in.batch_slot_cap = 7; in.row_lens = nullptr;
        CHECK(resolve(in).reject == R::StrideMismatch);
    }
    // Exhaustive necessity sweep: with opt_in=true, NO combination can reach `eligible` while any
    // precondition is broken (the gate is a pure conjunction of the documented conditions).
    {
        bool leak = false;
        for (uint32_t mask = 0; mask < (1u << 10); ++mask) {
            B4SpillGraphEligibilityInput in = base;
            in.hot_vram_tier_active = (mask >> 0) & 1u;
            in.batch_slab_mode = (mask >> 1) & 1u;
            in.pkt_slab_mode = ((mask >> 2) & 1u) == 0u;
            in.audit_enabled = (mask >> 3) & 1u;
            in.cpu_mqa_runtime = (mask >> 4) & 1u;
            in.dev_kv_ptr_ok = ((mask >> 5) & 1u) != 0;
            in.dev_idx_ptr_ok = ((mask >> 6) & 1u) != 0;
            in.gpu_idx_opt_in = ((mask >> 7) & 1u) != 0;
            in.pro7.pro7_b4_multi_slot_active = ((mask >> 8) & 1u) != 0;
            in.pro7.pro7_min_pos = ((mask >> 9) & 1u) ? 0 : kNativeAutoMinPos;  // 0 => legacy max(hot,topk)=32K gate
            const auto e = resolve(in);
            const bool all_ok = !in.hot_vram_tier_active && !in.batch_slab_mode && in.pkt_slab_mode &&
                                !in.audit_enabled && !in.cpu_mqa_runtime && in.dev_kv_ptr_ok && in.dev_idx_ptr_ok &&
                                in.gpu_idx_opt_in;
            const bool remote_would = hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7);
            if (e.eligible != (all_ok && !remote_would)) leak = true;
        }
        CHECK(!leak);
    }
}

// ---------------------------------------------------------------------------
// 4. Actual-dispatch predicate vs legacy bit (M=12 passes, M=4 above crossover fails closed)
// ---------------------------------------------------------------------------
void test_pro7_actual_dispatch_vs_legacy() {
    // (a) M=12 (B=4, K=2) with every row far above the crossover: the legacy bit says "remote", the
    //     actual-dispatch predicate says "never" (M > kMaxPro7Slots == 4 => RPC refuses) => graph eligible.
    {
        Packet p = make_packet(12, 400000, 3);
        for (int m = 0; m < 12; ++m) { p.row_lens[m] = 416179; p.row_last_pos[m] = 416178; }
        B4SpillGraphEligibilityInput in = eligible_input(p);
        const int max_len = 416179;
        CHECK(hf::nemochonk::w123::legacy_b4_remote_intent(true, true, true, max_len, kTopk));
        CHECK(!hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
        const auto e = resolve(in);
        CHECK(e.eligible);
        CHECK(e.reject == R::None);
    }
    // (b) M=4 (B=4, no drafts) with rows above the crossover: the RPC WOULD serve them => fail closed.
    {
        Packet p = make_packet(4, 416179, 0);
        B4SpillGraphEligibilityInput in = eligible_input(p);
        in.pro7.pro7_slot_stride = 1550208ull;  // rows fit the Pro VII partition
        CHECK(hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
        const auto e = resolve(in);
        CHECK(!e.eligible);
        CHECK(e.reject == R::Pro7WouldDispatch);
    }
    // (c) M=4 with rows at 183K: below the W114 native-auto crossover (393,216) => local => eligible ...
    {
        Packet p = make_packet(4, 183000, 0);
        B4SpillGraphEligibilityInput in = eligible_input(p);
        CHECK(!hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
        CHECK(resolve(in).eligible);
        // ... but the legacy bit still says "remote" (it only tests max_row_len > topk_cap): the exact
        // false reject the Astra zoom-out flags for 4x50K-183K spilled cohorts.
        CHECK(hf::nemochonk::w123::legacy_b4_remote_intent(true, true, true, 183003, kTopk));
    }
    // (d) The same 183K M=4 packet under the pre-W114 32K gate routes to Pro VII => fail closed.
    {
        Packet p = make_packet(4, 183000, 0);
        B4SpillGraphEligibilityInput in = eligible_input(p);
        in.pro7.pro7_min_pos = 0;  // legacy: gate = max(slot_hot_vram_cap=32,768, topk) = 32,768
        CHECK(hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
        CHECK(resolve(in).reject == R::Pro7WouldDispatch);
    }
    // (e) One long row among four is enough (any_spilled semantics of E 32555).
    {
        Packet p = make_packet(4, 183000, 0);
        p.row_lens[3] = 416179; p.row_last_pos[3] = 416178;
        B4SpillGraphEligibilityInput in = eligible_input(p);
        CHECK(hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
        CHECK(resolve(in).reject == R::Pro7WouldDispatch);
    }
    // (f) Preconditions mirror the RPC body: sidecar off / not slab / M=0 / ptrs / scratch / call-site.
    {
        Packet p = make_packet(4, 416179, 0);
        auto expect_no_dispatch = [&](const char* name, void (*mut)(Pro7B4LayerDispatchInput&)) {
            B4SpillGraphEligibilityInput in = eligible_input(p);
            mut(in.pro7);
            CHECK_MSG(!hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7), name);
        };
        expect_no_dispatch("sidecar off", [](auto& x) { x.pro7_b4_multi_slot_active = false; });
        expect_no_dispatch("pkt not slab", [](auto& x) { x.pkt_slab_mode = false; });
        expect_no_dispatch("hsr vram only", [](auto& x) { x.hsr_vram_only_dsa_mode = true; });
        expect_no_dispatch("per head alpha", [](auto& x) { x.has_per_head_alpha = true; });
        expect_no_dispatch("logm merges", [](auto& x) { x.kv_logm_has_active_merges = true; });
        expect_no_dispatch("cycle mask", [](auto& x) { x.dsa_cycle_span_mask_armed = true; });
        expect_no_dispatch("tombstone", [](auto& x) { x.dsa_tool_tombstone_armed = true; });
        expect_no_dispatch("audit", [](auto& x) { x.audit_enabled = true; });
        expect_no_dispatch("not k4v2", [](auto& x) { x.kv_mode_k4v2 = false; });
        expect_no_dispatch("fp8", [](auto& x) { x.idx_int4 = false; });
        expect_no_dispatch("shape", [](auto& x) { x.shape_ok = false; });
        expect_no_dispatch("M=0", [](auto& x) { x.M = 0; });
        expect_no_dispatch("M=5", [](auto& x) { x.M = 5; });
        expect_no_dispatch("M=12", [](auto& x) { x.M = 12; });
        expect_no_dispatch("mapped ptrs", [](auto& x) { x.mapped_ptrs_ok = false; });
        expect_no_dispatch("call site (dense)", [](auto& x) { x.call_site_ok = false; });
        expect_no_dispatch("scratch", [](auto& x) { x.dev_scratch_ok = false; });
        expect_no_dispatch("stride 0", [](auto& x) { x.slot_phys_stride = 0; });
        expect_no_dispatch("null arrays", [](auto& x) { x.gdp_slots = nullptr; });
        // Row beyond the Pro VII partition => the RPC returns false before routing (local path).
        expect_no_dispatch("row > pro7 stride", [](auto& x) { x.pro7_slot_stride = 1000; });
        // Exact boundary: row_len == gate is NOT remote (strict greater-than, E 18532-18560 / 32506-32535).
        {
            Packet q = make_packet(4, kNativeAutoMinPos, 0);
            B4SpillGraphEligibilityInput in = eligible_input(q);
            for (int m = 0; m < 4; ++m) { q.row_lens[m] = kNativeAutoMinPos; q.row_last_pos[m] = kNativeAutoMinPos - 1; }
            in = eligible_input(q);
            CHECK(!hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
            for (int m = 0; m < 4; ++m) { q.row_lens[m] = kNativeAutoMinPos + 1; q.row_last_pos[m] = kNativeAutoMinPos; }
            in = eligible_input(q);
            CHECK(hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
        }
    }
    // (g) Top-k clamp: dsa_topk above kMaxTopK is clamped inside the predicate (same as the RPC body).
    {
        Packet p = make_packet(4, 416179, 0);
        B4SpillGraphEligibilityInput in = eligible_input(p);
        in.pro7.dsa_topk = 99999;
        CHECK(hf::nemochonk::w123::pro7_b4_layer_would_dispatch(in.pro7));
    }
}

// ---------------------------------------------------------------------------
// 5. Graph key uniqueness / collision / LRU eviction / rearm & stride invalidation
// ---------------------------------------------------------------------------
struct TestKey {
    int M = 0;
    int dsa_regime = 0;
    B4SpillGraphKeyExt w123{};
    bool operator==(const TestKey&) const = default;
};

// Byte-for-byte model of find_or_evict_graph_entry (E 34619-34632) with the REAL key type. `exec` is
// a non-zero id instead of a cudaGraphExec_t; `destroy` is counted.
template <size_t N>
struct TestCache {
    struct Entry { int exec = 0; TestKey key{}; uint64_t last_use = 0; };
    Entry c[N]{};
    int destroyed = 0;
    Entry& find_or_evict(const TestKey& key, bool use_cache) {
        const size_t cap = use_cache ? N : 1;
        size_t pick = 0;
        for (size_t s = 0; s < cap; ++s) {
            Entry& e = c[s];
            if (e.exec && e.key == key) return e;
            const Entry& p = c[pick];
            if (p.exec && (!e.exec || e.last_use < p.last_use)) pick = s;
        }
        Entry& e = c[pick];
        if (e.exec) ++destroyed;
        e = {};
        e.key = key;
        return e;
    }
    int live() const { int n = 0; for (auto& e : c) n += (e.exec != 0); return n; }
};

TestKey spilled_key(int M, int bucket, uint32_t slot_mask, uint64_t adapter, bool v4_base, int stride, uint32_t gen) {
    TestKey k{};
    k.M = M;
    k.dsa_regime = 0x13;  // sparse | hist11 | splits
    k.w123.tier_spilled = true;
    k.w123.phys_stride = stride;
    k.w123.active_len_bucket = bucket;
    k.w123.active_slot_mask = slot_mask;
    k.w123.adapter_hash = adapter;
    k.w123.v4_base = v4_base;
    k.w123.gdp_commit = (M > 4);
    k.w123.graph_gen = gen;
    return k;
}

void test_graph_key_and_lru() {
    constexpr uint32_t kSlotsMask = 0xF;
    const uint64_t kAdapter = hf::nemochonk::w123::b4_adapter_hash("slot3a", 0);
    const uint64_t kBase = hf::nemochonk::w123::b4_adapter_hash("", 0);

    // Field helpers.
    CHECK(hf::nemochonk::w123::b4_active_slot_mask(nullptr, 4) == 0);
    {
        const int32_t slots[6] = {0, 1, 2, 3, 1, 0};
        CHECK(hf::nemochonk::w123::b4_active_slot_mask(slots, 6) == 0xF);
        CHECK(hf::nemochonk::w123::b4_active_slot_mask(slots, 2) == 0x3);
        const int32_t bad[3] = {0, -1, 40};
        CHECK(hf::nemochonk::w123::b4_active_slot_mask(bad, 3) == 0x1);
    }
    CHECK(hf::nemochonk::w123::b4_adapter_hash("", 0) != 0);
    CHECK(kAdapter != kBase);
    CHECK(hf::nemochonk::w123::b4_adapter_hash("a", 1) != hf::nemochonk::w123::b4_adapter_hash("a", 2));
    CHECK(hf::nemochonk::w123::fnv1a64("") == 0xcbf29ce484222325ull);
    CHECK(hf::nemochonk::w123::fnv1a64("abc") == 0xe71fa2190541574bull);  // FNV-1a 64 reference vector

    // Hot vs spilled never collide even when every other field is identical.
    {
        TestKey hot = spilled_key(12, 17, kSlotsMask, kAdapter, false, kStride, 5);
        hot.w123.tier_spilled = false;
        TestKey spilled = hot;
        spilled.w123.tier_spilled = true;
        CHECK(!(hot == spilled));
        // Both coexist in the same cache (B-bucketed cache is shared by tiers in the engine).
        TestCache<16> cache{};
        auto& eh = cache.find_or_evict(hot, true);
        eh.exec = 1; eh.last_use = 1;
        auto& es = cache.find_or_evict(spilled, true);
        es.exec = 2; es.last_use = 2;
        CHECK(cache.live() == 2);
        CHECK(&cache.find_or_evict(hot, true) == &eh);
        CHECK(&cache.find_or_evict(spilled, true) == &es);
        CHECK(cache.destroyed == 0);
    }
    // Each documented field alone changes the key.
    {
        const TestKey a = spilled_key(12, 17, kSlotsMask, kAdapter, false, kStride, 5);
        TestKey b = a; b.M = 4;                                   CHECK(!(a == b));
        b = a; b.w123.active_len_bucket = 18;                     CHECK(!(a == b));
        b = a; b.w123.active_slot_mask = 0x7;                     CHECK(!(a == b));
        b = a; b.w123.adapter_hash = kBase;                       CHECK(!(a == b));
        b = a; b.w123.v4_base = true;                             CHECK(!(a == b));
        b = a; b.w123.gdp_commit = !a.w123.gdp_commit;            CHECK(!(a == b));
        b = a; b.w123.phys_stride = kStride / 2;                  CHECK(!(a == b));
        b = a; b.w123.graph_gen = 6;                              CHECK(!(a == b));
        b = a; b.w123.tier_spilled = false;                       CHECK(!(a == b));
        b = a; b.dsa_regime = 0x12;                               CHECK(!(a == b));
        b = a;                                                   CHECK(a == b);
        // Verify (M=12, gdp_commit) and decode (M=4, no commit) keys differ for the same slots/bucket.
        const TestKey verify = spilled_key(12, 17, kSlotsMask, kAdapter, false, kStride, 5);
        TestKey decode = spilled_key(4, 17, kSlotsMask, kAdapter, false, kStride, 5);
        decode.w123.gdp_commit = false;
        CHECK(!(verify == decode));
    }
    // Bucket boundaries follow the live length ladder (32K..262K).
    {
        const int lens[] = {32768, 50800, 65535, 65536, 68000, 131072, 183000, 262143, 262144};
        const int want[] = {16, 16, 16, 17, 17, 18, 18, 18, 19};
        for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); ++i) {
            CHECK_MSG(hf::nemochonk::w123::b4_active_len_bucket(lens[i]) == want[i], "ladder");
        }
        // Monotone non-decreasing and never exceeding 19 over the whole spilled range (bounded bucket).
        bool mono = true;
        for (int x = 1; x <= 262144; ++x) {
            const int b = hf::nemochonk::w123::b4_active_len_bucket(x);
            if (b < hf::nemochonk::w123::b4_active_len_bucket(x - 1) || b > 19) mono = false;
        }
        CHECK(mono);
        CHECK(hf::nemochonk::w123::b4_active_len_bucket(262145) == 19);
    }
    // LRU: 16 slots fill, the 17th distinct key evicts the least-recently-used entry, re-touching a key
    // moves it to the back. Rearm (graph_gen bump + tier flip) and stride change each produce fresh keys,
    // so a stale spilled graph is never replayed after a tier transition or a capacity change.
    {
        TestCache<16> cache{};
        uint64_t clock = 0;
        std::vector<TestKey> keys;
        for (int i = 0; i < 16; ++i) {  // 16 distinct (M=12, bucket 10+i)
            TestKey k = spilled_key(12, 10 + i, kSlotsMask, kAdapter, false, kStride, 1);
            keys.push_back(k);
            auto& e = cache.find_or_evict(k, true);
            CHECK(e.exec == 0);  // miss -> capture
            e.exec = 100 + i;
            e.last_use = ++clock;
        }
        CHECK(cache.live() == 16);
        CHECK(cache.destroyed == 0);
        // Re-touch keys[0] (LRU) so keys[1] becomes the LRU.
        auto& e0 = cache.find_or_evict(keys[0], true);
        CHECK(e0.exec == 100);
        e0.last_use = ++clock;
        // 17th distinct key evicts keys[1].
        TestKey k17 = spilled_key(12, 26, kSlotsMask, kAdapter, false, kStride, 1);
        auto& e17 = cache.find_or_evict(k17, true);
        CHECK(e17.exec == 0);
        e17.exec = 200; e17.last_use = ++clock;
        CHECK(cache.destroyed == 1);
        CHECK(cache.live() == 16);
        auto& gone = cache.find_or_evict(keys[1], true);  // was evicted -> miss
        CHECK(gone.exec == 0);
        CHECK(&cache.find_or_evict(keys[0], true) == &e0);  // still resident
        CHECK(&cache.find_or_evict(k17, true) == &e17);
        // Same key with the generation bumped (rearm/spill/swap/reset => destroy_batch_graphs) is a MISS.
        TestKey rearm = keys[0];
        rearm.w123.graph_gen = 2;
        CHECK(&cache.find_or_evict(rearm, true) != &e0);
        CHECK(cache.find_or_evict(rearm, true).exec == 0);
        // Tier flip after rearm: hot twin of keys[0] is a different key and coexists.
        TestKey hot_twin = keys[0];
        hot_twin.w123.tier_spilled = false;
        CHECK(!(hot_twin == keys[0]));
        // Stride change (capacity re-plan) is a different key too.
        TestKey stride2 = keys[0];
        stride2.w123.phys_stride = kStride * 2;
        CHECK(!(stride2 == keys[0]));
        // use_cache=false => capacity 1 => every other key evicts.
        TestCache<16> single{};
        auto& s1 = single.find_or_evict(keys[0], false);
        s1.exec = 1;
        auto& s2 = single.find_or_evict(keys[2], false);
        CHECK(s2.exec == 0);
        CHECK(single.destroyed == 1);
        CHECK(&s1 == &s2);
    }
}

// ---------------------------------------------------------------------------
// 6. Telemetry
// ---------------------------------------------------------------------------
void test_stats() {
    hf::nemochonk::w123::B4SpillGraphStats st{};
    CHECK(st.attempts == 0 && st.hits == 0 && st.captures == 0 && st.rejects == 0);
    B4SpillGraphEligibility ok{true, R::None, kStride};
    B4SpillGraphEligibility r1{false, R::Pro7WouldDispatch, 0};
    B4SpillGraphEligibility r2{false, R::Disabled, 0};
    st.record_eligibility(ok);
    st.record_hit();
    st.record_eligibility(r1);
    st.record_eligibility(r2);
    st.record_eligibility(r2);
    st.record_capture();
    CHECK(st.attempts.load() == 4);
    CHECK(st.rejects.load() == 3);
    CHECK(st.hits.load() == 1);
    CHECK(st.captures.load() == 1);
    CHECK(st.reject_count(static_cast<int>(R::Pro7WouldDispatch)) == 1);
    CHECK(st.reject_count(static_cast<int>(R::Disabled)) == 2);
    CHECK(st.reject_count(static_cast<int>(R::None)) == 0);
    CHECK(st.reject_count(999) == 0);
    CHECK(st.reject_count(-1) == 0);
    CHECK(st.last_reject.load() == static_cast<int>(R::Disabled));
    CHECK(std::string_view(hf::nemochonk::w123::kB4SpillGraphRejectStr[static_cast<int>(R::Pro7WouldDispatch)]) == "pro7_would_dispatch");
    CHECK(std::string_view(hf::nemochonk::w123::kB4SpillGraphRejectStr[1]) == "disabled");
    for (int i = 0; i < hf::nemochonk::w123::kB4SpillGraphRejectCount; ++i) {
        CHECK(hf::nemochonk::w123::kB4SpillGraphRejectStr[i] != nullptr);
        CHECK(hf::nemochonk::w123::kB4SpillGraphRejectStr[i][0] != '\0');
    }
    st.reset();
    CHECK(st.attempts == 0 && st.rejects == 0 && st.hits == 0 && st.captures == 0 && st.last_reject == 0);
    // Concurrent writers never lose a count.
    {
        hf::nemochonk::w123::B4SpillGraphStats c{};
        std::atomic<int> go{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < 4; ++t) ts.emplace_back([&]() { while (go.load() == 0) {} for (int i = 0; i < 1000; ++i) c.record_hit(); });
        go.store(1);
        for (auto& th : ts) th.join();
        CHECK(c.hits.load() == 4000);
    }
}

// ---------------------------------------------------------------------------
// 7. Static no-sync / capture-safety audit of the engine source (documented line-by-line)
// ---------------------------------------------------------------------------
std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string_view body_of(std::string_view src, std::string_view head) {
    const size_t a = src.find(head);
    if (a == std::string_view::npos) return {};
    const size_t b = src.find("\n}\n", a);
    if (b == std::string_view::npos) return {};
    return src.substr(a, b - a);
}

bool contains(std::string_view hay, std::string_view needle) { return hay.find(needle) != std::string_view::npos; }

void test_static_capture_safety_audit() {
    const std::filesystem::path here(__FILE__);
    const std::filesystem::path eng = here.parent_path().parent_path() / "csrc" / "nemochonk" / "nemochonk_engine.cu";
    const std::filesystem::path hpp = here.parent_path().parent_path() / "include" / "nemochonk_engine.hpp";
    const std::string src = read_file(eng);
    const std::string hdr = read_file(hpp);
    if (src.empty() || hdr.empty()) {
        ++g_skip;
        std::fprintf(stderr, "[SKIP] static audit: %s not readable\n", eng.c_str());
        return;
    }
    std::printf("[audit] %s (%zu bytes)\n", eng.c_str(), src.size());
    struct Row { const char* what; bool ok; };
    std::vector<Row> rows;
    auto audit = [&](const char* what, bool ok) { rows.push_back({what, ok}); CHECK_MSG(ok, what); };

    // A. Pro VII multi-slot RPC refuses M > kMaxPro7Slots and fails closed under stream capture.
    {
        const std::string_view b = body_of(src, "bool NemoChonkEngine::pro7_try_attend_batch_slots_layer(");
        audit("A0 pro7_try_attend_batch_slots_layer body located", !b.empty());
        const std::string_view first_if = b.substr(0, b.find("return false;"));
        audit("A1 RPC refuses M > kMaxPro7Slots", contains(first_if, "M > static_cast<int>(hf::pro7_sidecar::kMaxPro7Slots)"));
        audit("A2 RPC fails closed while capturing (w51_stream_is_capturing)", contains(first_if, "w51_stream_is_capturing(stream_)"));
        // Its only cudaStreamSynchronize sits AFTER the precondition block (never reached during capture).
        const size_t sync = b.find("cudaStreamSynchronize(stream_)");
        audit("A3 RPC sync is after the capture guard", sync != std::string_view::npos && sync > first_if.size());
    }
    // B. CPU AVX-512 idx fallback is only taken when the W117 GPU route is NOT eligible.
    {
        const std::string_view b = body_of(src, "void NemoChonkEngine::run_mixer(");
        audit("B0 run_mixer body located", !b.empty());
        const size_t g = b.find("bool w117_gpu_idx = false;");
        // The batch-slab-branch CPU fallback is the run_avx512_slab_batch_idx call AFTER the W117 gate
        // (an earlier one at ~E 39908 belongs to the prefill path and is irrelevant here).
        const size_t f = (g == std::string_view::npos) ? std::string_view::npos : b.find("run_avx512_slab_batch_idx(", g);
        audit("B1 w117 gate precedes the batch-branch CPU fallback", g != std::string_view::npos && f != std::string_view::npos && g < f);
        audit("B2 batch-branch CPU fallback is guarded by !w117_gpu_idx", f != std::string_view::npos && f >= 400 &&
              contains(b.substr(f - 400, 400), "if (!w117_gpu_idx &&"));
        // The GPU route reads idx rows at slot_phys_base (device packet) with batch_slot_cap as the cap.
        audit("B3 GPU scan uses slot_phys_base + batch_slot_cap",
              contains(b, "idx_k_cache + size_t(run.slot_phys_base) * idx_rb") &&
              contains(b, "/*sparse_mode=*/true, run.hist11, batch_slot_cap,"));
        // Every cudaStreamSynchronize inside run_mixer is in a solo / CPU-MQA / stride / audit branch.
        // Counted and documented; the batch (d_batch_pkt != nullptr, dsa_use_dpos, batch_native_2mib)
        // path has none: kv_pageable/idx_pageable are false because kv_native/idx_native are true.
        int syncs = 0;
        for (size_t p = b.find("cudaStreamSynchronize(stream_)"); p != std::string_view::npos; p = b.find("cudaStreamSynchronize(stream_)", p + 1)) ++syncs;
        audit("B4 run_mixer cudaStreamSynchronize(stream_) count == 26 (all solo/CPU-MQA/stride/audit)", syncs == 26);
        audit("B5 kv_native/idx_native forced true for batch_native_2mib",
              contains(b, "const bool kv_native = (d_batch_pkt == nullptr && kv_native_rows(M)) || batch_native_2mib;") &&
              contains(b, "const bool idx_native = (d_batch_pkt == nullptr && idx_native_rows(M)) || batch_native_2mib;"));
        audit("B6 CPU-MQA paths require kv_pageable (false when kv_native)",
              contains(b, "const bool kv_pageable = pageable_8m_runtime_active() && (h_dsa_kv_pageable_ != nullptr) && dsa_kv_is_host_ && !kv_native;") &&
              contains(b, "kv_pageable && dsa_mqa_cpu_avx512_ &&"));
        audit("B7 stride-KV cosine sync requires !longctx_pageable_8m_active_ eligibility (solo only)",
              contains(body_of(src, "bool NemoChonkEngine::dsa_stride_eligible_for_step("), "(d_batch_pkt == nullptr) &&"));
        // Pro VII solo decode paths require d_batch_pkt == nullptr.
        audit("B8 solo Pro VII decode stage requires d_batch_pkt == nullptr",
              contains(b, "!hsr_vram_only_dsa_mode_ && !batch_slab_mode_ && d_batch_pkt == nullptr &&"));
        // Batch MQA attention is a single GPU kernel reading the device packet.
        audit("B9 batch MQA is launch_dsa_sparse_mqa_k4v2_dpos over d_batch_pkt rows",
              contains(b, "launch_dsa_sparse_mqa_k4v2_dpos(") &&
              contains(b, "d_batch_pkt->row_lens, d_batch_pkt->prefix_lens, d_batch_pkt->slot_phys_base, batch_kv_row_cap);"));
    }
    // C. Fixed boot-registered mapped pointers after the W108-A spill.
    {
        const std::string_view act = body_of(src, "void NemoChonkEngine::activate_pageable_8m_pointers() noexcept {");
        audit("C0 activate_pageable_8m_pointers body located", !act.empty());
        audit("C1 spill flips hot_vram_tier_active_=false / spilled=true / dsa_idx_is_host_=true",
              contains(act, "hot_vram_tier_active_  = false;") && contains(act, "hot_vram_tier_spilled_ = true;") &&
              contains(act, "dsa_idx_is_host_       = true;"));
        audit("C2 spill + rearm both destroy graphs (destroy_m1_graphs) before repointing",
              contains(body_of(src, "void NemoChonkEngine::spill_hot_tier_multislot_to_pageable() {"), "destroy_m1_graphs(") &&
              contains(body_of(src, "void NemoChonkEngine::rearm_hot_vram_tier_from_spilled() {"), "destroy_m1_graphs("));
        audit("C3 destroy_batch_graphs wipes all batch caches and bumps batch_graph_gen_",
              contains(body_of(src, "void NemoChonkEngine::destroy_batch_graphs() {"), "for (auto& per_b : batch_verify_graph_cache_)") &&
              contains(body_of(src, "void NemoChonkEngine::destroy_batch_graphs() {"), "++batch_graph_gen_;"));
        audit("C4 d_batch_pkt_ is one boot-time cudaMalloc (fixed device address)",
              contains(src, "HF_CUDA_CHECK(cudaMalloc(&d_batch_pkt_, sizeof(BatchDecodePacket)));"));
    }
    // D. The W123-F gate is wired into verify AND decode, default OFF, and the packet is uploaded before launch.
    {
        const std::string_view v = body_of(src, "NemoChonkEngine::BatchMtpVerifyResult NemoChonkEngine::forward_batch_verify(");
        audit("D0 forward_batch_verify body located", !v.empty());
        audit("D1 verify: tier_safe(...) || w123_spilled_graph_ok",
              contains(v, "w49a_spilled_batch_ok, pro7_b4_step_wants_remote) || w123_spilled_graph_ok) &&"));
        audit("D2 verify: gate evaluates the actual dispatch for THIS packet",
              contains(v, "w123_elig = w123_b4_spilled_graph_eligibility(M, use_sparse_mqa);"));
        audit("D3 verify: H2D packet upload precedes the graph section",
              v.find("d_batch_pkt_, h_batch_pkt_, sizeof(BatchDecodePacket), cudaMemcpyHostToDevice, stream_") <
                  v.find("BatchVerifyGraphKey key{};"));
        audit("D4 verify: key carries the W123 extension",
              contains(v, "key.w123.tier_spilled = w49a_spilled_batch_ok;") && contains(v, "key.w123.graph_gen = batch_graph_gen_;"));
        const std::string_view d = body_of(src, "void NemoChonkEngine::forward_batch_decode(");
        audit("D5 decode: ((!spilled && !remote) || w123_spilled_graph_ok) && turbo-gate || w123",
              contains(d, "|| w123_spilled_graph_ok) &&") && contains(d, "(!longctx_pageable_8m_active_ || w123_spilled_graph_ok ||"));
        audit("D6 decode: gate evaluates the actual dispatch for M=B",
              contains(d, "w123_elig = w123_b4_spilled_graph_eligibility(B, use_sparse_mqa);"));
        audit("D7 decode: entry compare + store include e.w123",
              contains(d, "e.banned_tok2 == bd_key_banned2 &&") && contains(d, "e.w123 == w123_ext) {") &&
              contains(d, "b_entry->w123 = w123_ext;"));
        audit("D8 decode: H2D packet upload precedes the graph section",
              d.find("d_batch_pkt_, h_batch_pkt_, sizeof(BatchDecodePacket), cudaMemcpyHostToDevice, stream_") <
                  d.find("BatchGraphEntry* b_entry = nullptr;"));
        // Default OFF: the opt-in is read once at init from the registered env name with default false.
        audit("D9 init reads NEFON_B4_SPILLED_VERIFY_GRAPH with default false",
              contains(src, "w123_b4_spilled_verify_graph_ = resolve_bool_env(hf::nemochonk::w123::kB4SpilledVerifyGraphEnv, false);"));
        // The legacy remote-intent bit is untouched (still present verbatim in both functions).
        audit("D10 legacy remote-intent bit preserved verbatim in verify and decode",
              contains(v, "pro7_b4_multi_slot_active() && disjoint_slot_mode && w49a_spilled_batch_ok && (max_row_len > topk_cap);") &&
              contains(d, "pro7_b4_multi_slot_active() && disjoint_slot_mode && w49a_spilled_batch_ok && (max_row_len > topk_cap);"));
        // Header: key structs embed the extension with defaulted operator==.
        audit("H1 BatchVerifyGraphKey embeds B4SpillGraphKeyExt before defaulted ==",
              contains(hdr, "hf::nemochonk::w123::B4SpillGraphKeyExt w123{};") &&
              contains(hdr, "bool operator==(const BatchVerifyGraphKey&) const = default;"));
        const size_t ge = hdr.find("struct BatchGraphEntry {");
        audit("H2 BatchGraphEntry (decode) embeds B4SpillGraphKeyExt", ge != std::string::npos &&
              contains(hdr.substr(ge, 1200), "B4SpillGraphKeyExt w123{};"));
    }
    int bad = 0;
    for (auto& r : rows) { if (!r.ok) ++bad; }
    std::printf("[audit] %zu rows, %d failed\n", rows.size(), bad);
    CHECK(bad == 0);
}

}  // namespace

int main() {
    test_settings_registry();
    test_default_off_exhaustive();
    test_gate_matrix();
    test_pro7_actual_dispatch_vs_legacy();
    test_graph_key_and_lru();
    test_stats();
    test_static_capture_safety_audit();
    std::printf("test_w123_f_b4_spilled_graphs_cpu: checks=%d fail=%d skip=%d\n", g_checks, g_fail, g_skip);
    return g_fail == 0 ? 0 : 1;
}
