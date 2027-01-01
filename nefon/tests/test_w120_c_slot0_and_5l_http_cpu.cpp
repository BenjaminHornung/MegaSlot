// ============================================================================
// Wave-120 Track C - CPU (0% GPU) regression suite, ASan+UBSan, -Werror.
//
//   Part 1  nemochonk_w120_c_batch_rearm_guard.hpp
//     A. the legacy deferred Hot-VRAM re-arm hook (W78 T3A / W110-C) fires inside a W49A batch
//        slot prefill after a spilled solo turn: FAILS BEFORE the fix (slot >= 1 root stores
//        2,097,152 rows past a 131,072-row hot layer; slot 0 re-arms mid-cohort and the W119-A
//        scrub fires inside the root chunk = the live 0 -> 2 signature), PASSES AFTER.
//     B. solo requests are bit-identical (legacy == w110c::should_rearm_hot_vram_now == W120-C
//        for every depth-0 input), fresh boots are untouched (legacy trace == fixed trace).
//     C. the runner's real admission rule (w111::resolve_b4_cohort_hot_vram_action) agrees with
//        the fixed hook and is contradicted by the legacy one for a 4 x 68K cohort.
//   Part 2  nemochonk_repo_kv_slab_5l_wiring.hpp (+ bridge summary)
//     D. gate resolution (default OFF), default-OFF deterministic 200 {"enabled":false} on every
//        route x method, 405 matrix, KILL-1 400, KILL-3 409, 404s, full mount/acquire/release/
//        tombstone/compact round trip, /health + /api/stats summary, foreign path fall-through.
// ============================================================================

#include "nemochonk_repo_kv_slab_5l_wiring.hpp"
#include "nemochonk_w110_b4_spec_revive.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w120_c_batch_rearm_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace w110c = hf::nemochonk::w110c;
namespace w111 = hf::nemochonk::w111;
namespace w120c = hf::nemochonk::w120c;
namespace s5 = hf::nemochonk::repo_kv_slab_5l;
namespace h5 = hf::nemochonk::repo_kv_slab_5l::http;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }
bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

// ---------------------------------------------------------------------------
// A. cohort simulation: the engine's tier / stride control flow for a CoW B=4 cohort
// ---------------------------------------------------------------------------
enum class Hook { Legacy, W120C };

constexpr int kHotTierTokens = 131072;   // hot_vram_tier_tokens_ (live)
constexpr int kSlotHotCap = 32768;       // slot_hot_vram_cap_   (live)
constexpr int kPageableCap = 2097152;    // pageable_slot_cap_   (live)
constexpr int kSlots = 4;
constexpr int kMirrorRows = 24576;       // KV scratch mirror rows / layer (live boot log)

struct Step {
    enum Kind { Prefill, Fork } kind;
    int slot;
    int src;
    int start;
    int end;
};

struct Trace {
    int  scrubs = 0;              // rearm_hot_vram_tier_from_spilled() entries (w119_rearm_scrub_count)
    int  rearm_in_chunk = 0;      // ... that fired inside a batch-slot forward_chunk (the legacy hook)
    int  spills = 0;              // spill_hot_tier_multislot_to_pageable()
    bool hot_store_oob = false;   // a chunk stored past one hot layer
    size_t oob_row_offset = 0;    // the offending kv_row_offset_ (rows)
    int  oob_slot = -1;
    bool mirror_root = false;     // the KV scratch mirror entered during the root chunk
    bool tier_hot_at_drain = false;
};

struct State {
    bool rearm_pending;
    bool tier_active;
};

Trace run_cohort(Hook hook, State st, const Step* steps, size_t n) {
    Trace t{};
    for (size_t i = 0; i < n; ++i) {
        const Step& s = steps[i];
        if (s.kind == Step::Fork) {
            // copy_slot_prefix_from(): kv_mirror_release() flushes the root rows to host, host/dev
            // copy of [0, prefix) -- the tier is left as it is.
            continue;
        }
        // prefill_slot_range(slot, start, end): ensure_w49a_batch_slot_capacity(end) first ...
        if (st.tier_active && s.end > kSlotHotCap) {       // needs_multislot_spill (W108-A)
            st.tier_active = false;
            ++t.spills;
        }
        // ... whose returned stride prefill_slot_range() bakes into kv_row_offset_ BEFORE any chunk runs.
        const int stride = w120c::entry_slot_stride(st.tier_active, kSlotHotCap, kPageableCap);
        if (s.start == 0) {
            // first forward_chunk(): past_len == 0 -> the deferred re-arm hook.
            const w120c::RearmHookInput in{st.rearm_pending, st.tier_active, std::max(256, s.end),
                                           kHotTierTokens, /*w49a_batch_decode=*/true, kSlots,
                                           /*batch_slot_prefill_depth=*/1};
            const bool fires = (hook == Hook::Legacy) ? w120c::legacy_rearm_hook_fires(in)
                                                      : w120c::rearm_hook_fires(in);
            if (fires) {
                st.tier_active = true;        // activate_hot_vram_tier_pointers()
                st.rearm_pending = false;
                ++t.scrubs;                   // scrub_solo_spill_state_for_rearm() inside rearm
                ++t.rearm_in_chunk;
            }
            const w120c::HotStoreCheck hs = w120c::hot_store_check(s.slot, stride, st.tier_active, kHotTierTokens);
            if (hs.out_of_bounds && !t.hot_store_oob) {
                t.hot_store_oob = true;
                t.oob_row_offset = hs.row_offset;
                t.oob_slot = s.slot;
            }
            // kv_mirror_step(0, 256): RowOffset for slot != 0, Pageable8m while spilled.
            if (w120c::kv_mirror_can_enter(/*mirror_enabled=*/true, st.tier_active, s.slot,
                                           /*other_batch_slot_active=*/false, kSlots) &&
                0 + 256 <= kMirrorRows) {
                t.mirror_root = true;
            }
        }
    }
    // runner drain: reset_sequence() (was_spilled -> rearm pending) then rearm_hot_vram_on_drain().
    const bool was_spilled = !st.tier_active;
    if (was_spilled) st.rearm_pending = true;
    if (w110c::should_rearm_on_runner_drain(st.rearm_pending, st.tier_active, /*env_enabled=*/true)) {
        // try_rearm_hot_vram_for_batch(slot_hot_vram_cap) -> can_rearm (32768 <= 32768) -> rearm
        st.tier_active = true;
        ++t.scrubs;
    }
    t.tier_hot_at_drain = st.tier_active;
    return t;
}

// CoW plan (nemochonk_batch_cow_prefix.hpp): PrefillSharedRoot(rep) -> ForkSlotAlias(rep -> others)
// -> PrefillUniqueSuffix(non-rep members, ascending) -> PrefillUniqueSuffix(rep) last.
std::vector<Step> cow_plan(const int* order, size_t n, int shared, int full) {
    std::vector<Step> p;
    const int rep = order[0];
    p.push_back({Step::Prefill, rep, -1, 0, shared});
    for (size_t i = 1; i < n; ++i) p.push_back({Step::Fork, order[i], rep, 0, shared});
    std::vector<int> others(order + 1, order + n);
    std::sort(others.begin(), others.end());
    for (int s : others) p.push_back({Step::Prefill, s, -1, shared, full});
    p.push_back({Step::Prefill, rep, -1, shared, full});
    return p;
}

void test_rearm_guard() {
    const int order0123[4] = {0, 1, 2, 3};
    const int order1230[4] = {1, 2, 3, 0};
    const int shared = 256, full = 68285;   // live: 4 x 68,285-token prompts, 256-token shared root
    auto plan0123 = cow_plan(order0123, 4, shared, full);
    auto plan1230 = cow_plan(order1230, 4, shared, full);
    // Plan shape itself (what the live W119b cohort executed).
    CHECK(plan0123.size() == 8 && plan0123[0].slot == 0 && plan0123[7].slot == 0 &&
          plan0123[1].kind == Step::Fork && plan0123[3].kind == Step::Fork &&
          plan0123[4].slot == 1 && plan0123[5].slot == 2 && plan0123[6].slot == 3);
    // W118 fresh rotated: rep = 1, non-rep suffixes ascending (0, 2, 3), rep's own suffix last.
    CHECK(plan1230.size() == 8 && plan1230[0].slot == 1 && plan1230[7].slot == 1);
    CHECK(plan1230[4].slot == 0 && plan1230[5].slot == 2 && plan1230[6].slot == 3);

    const State after_solo{/*rearm_pending=*/true, /*tier_active=*/false};   // solo 432K spilled the tier
    const State fresh_boot{false, true};                                      // W118 fresh: hot from boot

    // ---- BEFORE the fix (legacy hook) ------------------------------------------------
    {
        // [0,1,2,3] after a solo 432K = the live W119b run.
        const Trace t = run_cohort(Hook::Legacy, after_solo, plan0123.data(), plan0123.size());
        // The scrub fired inside slot 0's root chunk (before any fork/suffix) and once at drain: 0 -> 2 [M].
        CHECK(t.rearm_in_chunk == 1);
        CHECK(t.scrubs == 2);
        // Admission had said ReadyAsIs (stay spilled), yet the root ran hot, through the KV scratch
        // mirror (slot 0 only), and the first suffix forced a hot -> pageable re-spill mid-cohort.
        CHECK(t.mirror_root);
        CHECK(t.spills == 1);
        CHECK(!t.hot_store_oob);           // slot 0 is offset 0 under either stride: no OOB, but the tier flipped
        CHECK(t.tier_hot_at_drain);
    }
    {
        // [1,2,3,0] after a solo 432K (W119-A's pending discriminating run 2): the root lands in slot 1
        // with kv_row_offset_ = 1 x 2,097,152 from the spilled stride, then the hook flips the tier hot.
        const Trace t = run_cohort(Hook::Legacy, after_solo, plan1230.data(), plan1230.size());
        CHECK(t.hot_store_oob);                                       // FAIL-before: out-of-bounds hot stores
        CHECK(t.oob_slot == 1 && t.oob_row_offset == 2097152u);       // 512 MiB (KV) / 144 MiB (idx) past the layer
        CHECK(t.rearm_in_chunk == 1 && !t.mirror_root);
    }
    // ---- AFTER the fix ----------------------------------------------------------------
    for (const auto& plan : {&plan0123, &plan1230}) {
        const Trace t = run_cohort(Hook::W120C, after_solo, plan->data(), plan->size());
        CHECK(t.rearm_in_chunk == 0);                 // the hook never fires in a batch slot prefill
        CHECK(!t.hot_store_oob && t.oob_slot == -1);  // tier stays spilled: partition stride == store stride
        CHECK(!t.mirror_root);                        // spilled => Pageable8m blocks the mirror
        CHECK(t.spills == 0);                         // ReadyAsIs: nothing to re-spill
        CHECK(t.scrubs == 1 && t.tier_hot_at_drain);  // exactly the runner's drain-time re-arm
    }
    // Suppression counter: one per would-be legacy re-arm inside the cohort.
    {
        const w120c::RearmHookInput in{true, false, 256, kHotTierTokens, true, kSlots, 1};
        CHECK(w120c::rearm_hook_suppressed(in) && !w120c::rearm_hook_fires(in));
        CHECK(w120c::rearm_hook_suppressed({true, false, 256, kHotTierTokens, true, kSlots, 0}) == false);
        CHECK(w120c::rearm_hook_suppressed({true, false, 432281, kHotTierTokens, true, kSlots, 1}) == false); // not wanted anyway
        CHECK(w120c::rearm_hook_suppressed({true, true, 256, kHotTierTokens, true, kSlots, 1}) == false);    // tier already hot
    }

    // ---- B. fresh boot: the fix is a no-op (legacy trace == fixed trace) ------------------
    for (const auto& plan : {&plan0123, &plan1230}) {
        const Trace a = run_cohort(Hook::Legacy, fresh_boot, plan->data(), plan->size());
        const Trace b = run_cohort(Hook::W120C, fresh_boot, plan->data(), plan->size());
        CHECK(a.rearm_in_chunk == 0 && b.rearm_in_chunk == 0);  // nothing pending: the hook never fires
        CHECK(!a.hot_store_oob && !b.hot_store_oob);
        CHECK(a.spills == 1 && b.spills == 1);                  // hot root -> W108-A spill at the first suffix
        CHECK(a.scrubs == 1 && b.scrubs == 1);                  // drain re-arm only
        CHECK(a.mirror_root == b.mirror_root);
        CHECK(a.tier_hot_at_drain == b.tier_hot_at_drain);
        // W118 fresh rotated [1,2,3,0]: root in slot 1 never touches the mirror (RowOffset).
        if (plan == &plan1230) CHECK(!a.mirror_root && !b.mirror_root);
    }

    // ---- B. solo requests: bit-identical decision for every depth-0 input ----------------
    {
        int compared = 0;
        const bool pend[] = {false, true};
        const bool act[] = {false, true};
        const int toks[] = {-1, 0, 1, 255, 256, 32768, 32769, 68285, 131071, 131072, 131073, 432281};
        const int hot[] = {0, 65536, 131072, 393216};
        const bool w49a[] = {false, true};
        const int slots[] = {1, 2, 4};
        for (bool p : pend) for (bool a : act) for (int tk : toks) for (int h : hot)
        for (bool w : w49a) for (int ms : slots) {
            const w120c::RearmHookInput in{p, a, tk, h, w, ms, /*depth=*/0};
            const bool legacy = w120c::legacy_rearm_hook_fires(in);
            const bool fixed = w120c::rearm_hook_fires(in);
            const bool shipped = w110c::should_rearm_hot_vram_now(p, a, tk, h);
            CHECK(legacy == shipped);      // the model is the cf400f4 predicate, verbatim
            CHECK(fixed == shipped);       // and the fix does not move one solo decision
            CHECK(!w120c::rearm_hook_suppressed(in));
            ++compared;
        }
        CHECK(compared == 2 * 2 * 12 * 4 * 2 * 3);
    }

    // ---- C. the runner's real admission rule ----------------------------------------------
    {
        const size_t needed_68k = 68286u, needed_short = 32768u;
        // 4 x 68K cohort after a solo: admission keeps the spilled tier (ReadyAsIs), ...
        const auto act68 = w111::resolve_b4_cohort_hot_vram_action(
            /*batch_slab_mode=*/false, /*hot_vram_configured=*/true, /*hot_vram_active=*/false,
            /*batch_disjoint_ready=*/true, needed_68k, kSlotHotCap);
        CHECK(act68 == w111::B4CohortHotVramAction::ReadyAsIs);
        // ... so the legacy hook (fires) contradicts it and the fixed hook (no fire) agrees.
        const w120c::RearmHookInput in68{true, false, 256, kHotTierTokens, true, kSlots, 1};
        CHECK(w120c::legacy_rearm_hook_fires(in68));
        CHECK(!w120c::rearm_hook_fires(in68));
        // A short cohort: admission itself re-arms before any prefill, so the tier is already hot
        // when the root chunk runs and neither hook fires.
        const auto act_short = w111::resolve_b4_cohort_hot_vram_action(false, true, false, true, needed_short, kSlotHotCap);
        CHECK(act_short == w111::B4CohortHotVramAction::RearmHotVram);
        const w120c::RearmHookInput in_short{false /*cleared by the re-arm*/, true, 256, kHotTierTokens, true, kSlots, 1};
        CHECK(!w120c::legacy_rearm_hook_fires(in_short) && !w120c::rearm_hook_fires(in_short));
        // can_rearm_hot_vram_for_batch() bound (needed <= slot_hot_vram_cap_) is what admission uses.
        CHECK(needed_68k > static_cast<size_t>(kSlotHotCap) && needed_short <= static_cast<size_t>(kSlotHotCap));
        // Drain-time re-arm is the runner's own path and is untouched by the fix.
        CHECK(w110c::should_rearm_on_runner_drain(true, false, true));
        CHECK(!w110c::should_rearm_on_runner_drain(true, true, true));
        CHECK(!w110c::should_rearm_on_runner_drain(true, false, false));
    }

    // ---- stride arithmetic ----------------------------------------------------------------
    CHECK(w120c::entry_slot_stride(true, kSlotHotCap, kPageableCap) == kSlotHotCap);
    CHECK(w120c::entry_slot_stride(false, kSlotHotCap, kPageableCap) == kPageableCap);
    CHECK(w120c::hot_store_check(2, 2097152, true, kHotTierTokens).row_offset == 4194304u);
    CHECK(w120c::hot_store_check(1, 32768, true, kHotTierTokens).row_offset == 32768u);
    CHECK(!w120c::hot_store_check(3, 32768, true, kHotTierTokens).out_of_bounds);   // fresh boot: fits
    CHECK(w120c::kv_mirror_can_enter(true, true, 0, false, 4));
    CHECK(!w120c::kv_mirror_can_enter(true, true, 1, false, 4));   // RowOffset
    CHECK(!w120c::kv_mirror_can_enter(true, false, 0, false, 4));  // Pageable8m
    CHECK(!w120c::kv_mirror_can_enter(true, true, 0, true, 4));    // OtherSlotActive
    CHECK(!w120c::kv_mirror_can_enter(false, true, 0, false, 4));  // Disabled
}

// ---------------------------------------------------------------------------
// D. 5L Repo-KV Slab HTTP wiring
// ---------------------------------------------------------------------------
h5::HttpResponse call(h5::RepoKvSlab5lHttpBridge& b, std::string_view method, std::string_view path,
                      std::string_view body = {}) {
    h5::HttpResponse out{};
    out.status = -1;
    const bool ours = h5::serve(b, method, path, body, out);
    if (!ours) out.status = -1;
    return out;
}

void test_5l_wiring() {
    const std::string disabled_body = "{" + h5::js_str("schema", h5::kSchemaTag) + "," + h5::js_bool("enabled", false) + "}";

    // ---- gate ---------------------------------------------------------------
    CHECK(!h5::resolve_wiring(nullptr, nullptr).enabled);
    CHECK(!h5::resolve_wiring("", "500000").enabled);
    CHECK(!h5::resolve_wiring("0", "500000").enabled);
    CHECK(!h5::resolve_wiring("no", nullptr).enabled);
    CHECK(h5::resolve_wiring("1", nullptr).enabled);
    CHECK(h5::resolve_wiring("t", nullptr).enabled && h5::resolve_wiring("Y", nullptr).enabled);
    CHECK(h5::resolve_wiring("1", nullptr).default_repo_tokens == s5::kTokens2m);
    CHECK(h5::resolve_wiring("1", "0").default_repo_tokens == s5::kTokens2m);
    CHECK(h5::resolve_wiring("1", "").default_repo_tokens == s5::kTokens2m);
    CHECK(h5::resolve_wiring("1", "abc").default_repo_tokens == s5::kTokens2m);
    CHECK(h5::resolve_wiring("1", "500000").default_repo_tokens == 500000u);
    CHECK(h5::resolve_wiring("1", " 65536x").default_repo_tokens == 65536u);   // strtoull semantics, as the sidecar
    CHECK(h5::resolve_wiring("0", "500000").default_repo_tokens == s5::kTokens2m); // OFF ignores tokens

    // ---- route table ---------------------------------------------------------
    CHECK(h5::kRouteCount == 6u);
    CHECK(h5::route_path(0) == "/api/repo_kv_slab_5l/status");
    CHECK(h5::route_path(1) == "/api/repo_kv_slab_5l/mount");
    CHECK(h5::route_path(2) == "/api/repo_kv_slab_5l/acquire");
    CHECK(h5::route_path(3) == "/api/repo_kv_slab_5l/release");
    CHECK(h5::route_path(4) == "/api/repo_kv_slab_5l/tombstone");
    CHECK(h5::route_path(5) == "/api/repo_kv_slab_5l/compact");
    for (size_t i = 0u; i < h5::kRouteCount; ++i) {
        const std::string p = h5::route_path(i);
        CHECK(p.rfind(h5::kRoutePrefix) == 0u && p.size() > h5::kRoutePrefix.size());
        CHECK(p.substr(h5::kRoutePrefix.size()) == h5::kRoutes[i]);
    }
    CHECK(sizeof(h5::kMethods) / sizeof(h5::kMethods[0]) == 5u && h5::kMethods[0] == "GET" && h5::kMethods[1] == "POST");

    // ---- default OFF: deterministic 200 on every route x method, no state ------------------
    {
        const h5::WiringConfig off = h5::resolve_wiring(nullptr, nullptr);
        h5::RepoKvSlab5lHttpBridge b;      // configure_bridge() must be a no-op when OFF
        h5::configure_bridge(b, off);
        CHECK(!b.enabled());
        int calls = 0;
        for (size_t i = 0u; i < h5::kRouteCount; ++i) {
            for (const std::string_view m : h5::kMethods) {
                const h5::HttpResponse r = call(b, m, h5::route_path(i), "garbage {{{ not json");
                CHECK(r.status == 200);
                CHECK(r.body == disabled_body);
                CHECK(std::string_view(r.content_type) == "application/json");
                ++calls;
            }
        }
        CHECK(calls == 30);
        CHECK(h5::summary_json(b, off) == "{\"enabled\":false}");
        // Foreign paths are never ours (httplib's 404 applies).
        int touched = 0;
        h5::HttpResponse out{};
        CHECK(!h5::serve(b, "GET", "/api/other", "", out));
        CHECK(!h5::serve(b, "GET", "/api/repo_kv_slab_5l/", "", out));
        CHECK(!h5::serve(b, "POST", "/api/repo_kv_slab_5l/status/x", "", out));
        CHECK(!h5::serve(b, "POST", "/api/repo_kv_slab_5l/mount/", "", out));
        CHECK(!h5::serve_into(b, "GET", "/v1/chat/completions", "", [&](int) { ++touched; }, [&](std::string, const char*) { ++touched; }));
        CHECK(touched == 0);
    }

    // ---- enabled: 405 matrix ------------------------------------------------------
    {
        const h5::WiringConfig on = h5::resolve_wiring("1", nullptr);
        h5::RepoKvSlab5lHttpBridge b;
        h5::configure_bridge(b, on);
        CHECK(b.enabled());
        // status is GET-only
        for (const std::string_view m : {"POST", "PUT", "DELETE", "PATCH"}) {
            const h5::HttpResponse r = call(b, m, "/api/repo_kv_slab_5l/status", "{}");
            CHECK(r.status == 405 && contains(r.body, "\"error\":\"method_not_allowed\"") && contains(r.body, "\"status\":405"));
        }
        // the five control routes are POST-only
        for (size_t i = 1u; i < h5::kRouteCount; ++i) {
            for (const std::string_view m : {"GET", "PUT", "DELETE", "PATCH"}) {
                const h5::HttpResponse r = call(b, m, h5::route_path(i), "{}");
                CHECK(r.status == 405 && contains(r.body, "method_not_allowed"));
            }
        }
        // OFF + wrong method still answers the deterministic 200 (gate precedes method dispatch).
        h5::RepoKvSlab5lHttpBridge b2;
        CHECK(call(b2, "DELETE", "/api/repo_kv_slab_5l/status", "x").body == disabled_body);
    }

    // ---- enabled: full round trip through the wiring -------------------------------
    {
        const h5::WiringConfig on = h5::resolve_wiring("1", "500000");
        CHECK(on.default_repo_tokens == 500000u);
        h5::RepoKvSlab5lHttpBridge b;
        h5::configure_bridge(b, on);
        CHECK(b.enabled());
        {
            const h5::HttpResponse s = call(b, "GET", "/api/repo_kv_slab_5l/status");
            CHECK(s.status == 200 && contains(s.body, "\"enabled\":true") && contains(s.body, "\"live_slabs\":0"));
            CHECK(contains(s.body, "\"default_repo_tokens\":500000"));
        }
        // KILL-1: cold mount with an unstripped BOS (explicit false / absent) => 400, nothing mounted.
        {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/mount",
                R"({"repo_tokens":500000,"bos_stripped":false,"warm":false,"repo_map_tokens":4096,"fingerprint":11})");
            CHECK(r.status == 400 && contains(r.body, "\"error\":\"cold_unstripped_bos\"") && contains(r.body, "\"kill\":\"KILL-1\""));
            const h5::HttpResponse r2 = call(b, "POST", "/api/repo_kv_slab_5l/mount", R"({"repo_tokens":500000,"fingerprint":11})");
            CHECK(r2.status == 400 && contains(r2.body, "unstripped_bos") && contains(r2.body, "KILL-1"));
            const h5::HttpResponse r3 = call(b, "POST", "/api/repo_kv_slab_5l/mount",
                R"({"repo_tokens":500000,"bos_stripped":false,"warm":true,"fingerprint":11})");
            CHECK(r3.status == 400 && contains(r3.body, "\"error\":\"unstripped_bos\""));
        }
        CHECK(contains(call(b, "GET", "/api/repo_kv_slab_5l/status").body, "\"rejects\":3"));
        int64_t slab_id = -1;
        {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/mount",
                R"({"bos_stripped":true,"layer_mask":248,"warm":false,"repo_map_tokens":4096,"fingerprint":11})");
            CHECK(r.status == 200 && contains(r.body, "\"status\":\"mounted\"") && contains(r.body, "\"reused_shared\":false"));
            CHECK(contains(r.body, "\"repo_tokens\":500000") && contains(r.body, "\"fits_pro7_arena\":true"));
            slab_id = std::strtoll(r.body.c_str() + r.body.find("\"slab_id\":") + 10u, nullptr, 10);
            CHECK(slab_id >= 0);
        }
        const std::string id = std::to_string(slab_id);
        for (int s = 0; s < 2; ++s) {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/acquire", R"({"slab_id":)" + id + ",\"slot\":" + std::to_string(s) + "}");
            CHECK(r.status == 200 && contains(r.body, "\"acquired\":true") && contains(r.body, "\"refcount\":" + std::to_string(s + 1)));
        }
        CHECK(call(b, "POST", "/api/repo_kv_slab_5l/acquire", R"({"slab_id":42,"slot":0})").status == 404);
        CHECK(call(b, "POST", "/api/repo_kv_slab_5l/acquire", R"({"slot":0})").status == 400);
        {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/tombstone",
                R"({"slab_id":)" + id + R"(,"start_tok":256,"end_tok":512})");
            CHECK(r.status == 200 && contains(r.body, "\"ok\":true") && contains(r.body, "\"spans\":1"));
        }
        {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/compact", R"({"slab_id":)" + id + "}");
            CHECK(r.status == 200 && contains(r.body, "\"triggered\":true") && contains(r.body, "\"tokens_after\":499744"));
        }
        {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/release", R"({"slab_id":)" + id + ",\"slot\":1})");
            CHECK(r.status == 200 && contains(r.body, "\"released\":true") && contains(r.body, "\"freed\":false") && contains(r.body, "\"refcount\":1"));
        }
        CHECK(call(b, "POST", "/api/repo_kv_slab_5l/release", R"({"slab_id":)" + id + ",\"slot\":3})").status == 400);  // not held
        CHECK(call(b, "POST", "/api/repo_kv_slab_5l/release", R"({"slab_id":42,\"slot\":0})").status == 404);
        {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/release", R"({"slab_id":)" + id + R"(,"all_slots":true})");
            CHECK(r.status == 200 && contains(r.body, "\"freed\":true"));
        }
        CHECK(call(b, "POST", "/api/repo_kv_slab_5l/compact", R"({"slab_id":)" + id + "}").status == 404);  // freed
        // /health + /api/stats summary mirrors the status counters.
        {
            const std::string sum = h5::summary_json(b, on);
            CHECK(sum.front() == '{' && sum.back() == '}');
            CHECK(contains(sum, "\"enabled\":true") && contains(sum, "\"schema\":\"" + std::string(h5::kSchemaTag) + "\""));
            CHECK(contains(sum, "\"default_repo_tokens\":500000") && contains(sum, "\"live_slabs\":0") && contains(sum, "\"total_refs\":0"));
            CHECK(contains(sum, "\"mounts\":1") && contains(sum, "\"rejects\":3") && contains(sum, "\"budget_rejects\":0"));
            CHECK(contains(sum, "\"tombstones\":1") && contains(sum, "\"compactions\":1"));
            const h5::HttpResponse s = call(b, "GET", "/api/repo_kv_slab_5l/status");
            for (const char* k : {"\"mounts\":1", "\"rejects\":3", "\"tombstones\":1", "\"compactions\":1", "\"live_slabs\":0", "\"total_refs\":0"}) {
                CHECK(contains(s.body, k) && contains(sum, k));
            }
        }
        // KILL-3 through the wiring: a valid mount against a budget-starved bridge => 409.
        b.configure(true, 500000u, 1u << 20);
        {
            const h5::HttpResponse r = call(b, "POST", "/api/repo_kv_slab_5l/mount",
                R"({"repo_tokens":500000,"bos_stripped":true,"warm":false,"repo_map_tokens":4096,"fingerprint":3})");
            CHECK(r.status == 409 && contains(r.body, "\"error\":\"hbm2_budget_oom\"") && contains(r.body, "\"kill\":\"KILL-3\""));
            CHECK(contains(h5::summary_json(b, on), "\"budget_rejects\":1"));
        }
        // Body size cap is the bridge's (413) and passes through serve().
        {
            const std::string big(h5::kMaxJsonBodyBytes + 1u, 'a');
            h5::RepoKvSlab5lHttpBridge b3;
            h5::configure_bridge(b3, on);
            const h5::HttpResponse r = call(b3, "POST", "/api/repo_kv_slab_5l/mount", big);
            CHECK(r.status == 413);
        }
        // serve_into() adapts to a framework response.
        {
            int status = 0;
            std::string body;
            std::string ctype;
            h5::RepoKvSlab5lHttpBridge b4;
            h5::configure_bridge(b4, on);
            CHECK(h5::serve_into(b4, "GET", "/api/repo_kv_slab_5l/status", "", [&](int s) { status = s; },
                                 [&](std::string bd, const char* ct) { body = std::move(bd); ctype = ct; }));
            CHECK(status == 200 && contains(body, "\"enabled\":true") && ctype == "application/json");
            CHECK(h5::serve_into(b4, "PUT", "/api/repo_kv_slab_5l/status", "", [&](int s) { status = s; },
                                 [&](std::string, const char*) {}));
            CHECK(status == 405);
        }
        // A gate that is ON in config but a bridge left disabled (configure_bridge skipped) stays a no-op.
        {
            h5::RepoKvSlab5lHttpBridge b5;
            CHECK(h5::summary_json(b5, on) == "{\"enabled\":false}");
            CHECK(call(b5, "POST", "/api/repo_kv_slab_5l/mount", "{}").body == disabled_body);
        }
    }
}

} // namespace

int main() {
    test_rearm_guard();
    test_5l_wiring();
    std::printf("test_w120_c_slot0_and_5l_http_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
