// Wave-77B Track 1 CPU-only ASan/UBSan test: AQL replay wiring policy of nemochonk_engine (0% GPU, no HIP).
//
// The policy lives in nemochonk_engine.hpp between the markers [W77B_AQL_WIRE_BEGIN] and [W77B_AQL_WIRE_END] as pure
// C++ (the header itself pulls in cuda_runtime.h, so it cannot be included here). The build extracts that block verbatim
// into w77b_aql_wire_block.inc, which this file includes: the test runs the real engine code, not a copy.
//
// Build & run (pure CPU). The sed step writes the header block next to the test as w77b_aql_wire_block.inc:
//   cd nefon
//   sed -n '/\[W77B_AQL_WIRE_BEGIN\]/,/\[W77B_AQL_WIRE_END\]/p' include/nemochonk_engine.hpp > /tmp/w77b_aql_wire_block.inc
//   g++ -std=gnu++20 -O2 -Wall -Wextra -fsanitize=address,undefined -I include -I /tmp
//       tests/test_w77b_engine_aql_wire_cpu.cpp csrc/nemochonk/nemochonk_aql_replay.cpp -o /tmp/test_w77b_engine_aql_wire_cpu
//   /tmp/test_w77b_engine_aql_wire_cpu
//
// Covers: NEFON_AQL_REPLAY mode resolution (0..3, clamp), draft_mtp Tier-3 -> Tier-2, NEFON_AQL_MTP_DRAFT default and
// gating, PCI BDF formatting/matching (and the HSA BDFID packing the queues bind with), the per-entry fallback state
// machine on build and replay failure, and clean teardown (no leaked or double-destroyed session).

#include "nemochonk_aql_replay.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace hf {
namespace nemochonk {
namespace aql_wire {
#include "w77b_aql_wire_block.inc"
} // namespace aql_wire
} // namespace nemochonk
} // namespace hf
namespace {

using hf::nemochonk::aql_wire::AqlReplayMode;
using hf::nemochonk::aql_wire::Kind;
using hf::nemochonk::aql_wire::Policy;
using hf::nemochonk::aql_wire::Slot;
using hf::nemochonk::aql_replay::PciBdf;
using hf::nemochonk::aql_replay::pack_hsa_bdfid;

long g_checks = 0;
long g_fails = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// Stands in for AqlReplaySession: counts constructions and destructions.
struct MockSession {
    static inline long live = 0;
    static inline long destroyed = 0;
    MockSession() { ++live; }
    ~MockSession() { --live; ++destroyed; }
};

void test_mode_resolution() {
    check(hf::nemochonk::aql_wire::clamp_mode(0) == AqlReplayMode::Off, "0 -> Off");
    check(hf::nemochonk::aql_wire::clamp_mode(1) == AqlReplayMode::Tier1System, "1 -> Tier1System");
    check(hf::nemochonk::aql_wire::clamp_mode(2) == AqlReplayMode::Tier2Coalesced, "2 -> Tier2Coalesced");
    check(hf::nemochonk::aql_wire::clamp_mode(3) == AqlReplayMode::Tier3DualQueue, "3 -> Tier3DualQueue");
    check(hf::nemochonk::aql_wire::clamp_mode(4) == AqlReplayMode::Off, "4 -> Off");
    check(hf::nemochonk::aql_wire::clamp_mode(99) == AqlReplayMode::Off, "99 -> Off");
    check(hf::nemochonk::aql_wire::clamp_mode(-1) == AqlReplayMode::Off, "-1 -> Off");
    // The same answer as the string parser the aql_replay tools use, for every documented value and for garbage.
    const char* vals[] = {"0", "1", "2", "3", "4", "-1", "abc", ""};
    for (const char* v : vals) {
        const int as_int = (v[0] == '\0') ? 0 : std::atoi(v);
        check(hf::nemochonk::aql_wire::clamp_mode(as_int) ==
                  hf::nemochonk::aql_replay::parse_aql_replay_mode_env(v),
              "clamp_mode agrees with parse_aql_replay_mode_env");
    }
    // An unset NEFON_AQL_REPLAY resolves to the default 0, which is Off: the untouched cudaGraphLaunch path.
    check(hf::nemochonk::aql_wire::clamp_mode(0) == AqlReplayMode::Off, "default 0 is Off");
}

void test_draft_clamp_and_gate() {
    check(hf::nemochonk::aql_wire::mode_for(Kind::Draft, AqlReplayMode::Tier3DualQueue) == AqlReplayMode::Tier2Coalesced,
          "draft_mtp: Tier3 -> Tier2");
    check(hf::nemochonk::aql_wire::mode_for(Kind::Draft, AqlReplayMode::Tier2Coalesced) == AqlReplayMode::Tier2Coalesced,
          "draft_mtp: Tier2 stays Tier2");
    check(hf::nemochonk::aql_wire::mode_for(Kind::Draft, AqlReplayMode::Tier1System) == AqlReplayMode::Tier1System,
          "draft_mtp: Tier1 stays Tier1");
    check(hf::nemochonk::aql_wire::mode_for(Kind::Draft, AqlReplayMode::Off) == AqlReplayMode::Off, "draft_mtp: Off stays Off");
    for (Kind k : {Kind::Verify, Kind::M1, Kind::MacroR2}) {
        check(hf::nemochonk::aql_wire::mode_for(k, AqlReplayMode::Tier3DualQueue) == AqlReplayMode::Tier3DualQueue,
              "verify/m1/macro_r2 keep Tier3");
    }
    Policy p;
    p.mode = AqlReplayMode::Tier3DualQueue;
    check(p.build_mode(Kind::Verify) == AqlReplayMode::Tier3DualQueue, "policy: verify builds Tier3");
    check(p.build_mode(Kind::M1) == AqlReplayMode::Tier3DualQueue, "policy: m1 builds Tier3");
    check(p.build_mode(Kind::MacroR2) == AqlReplayMode::Tier3DualQueue, "policy: macro_r2 builds Tier3");
    check(p.build_mode(Kind::Draft) == AqlReplayMode::Tier2Coalesced, "policy: draft builds Tier2 under NEFON_AQL_REPLAY=3");
    p.mode = AqlReplayMode::Tier1System;
    check(p.build_mode(Kind::Draft) == AqlReplayMode::Tier1System, "policy: draft builds Tier1 under NEFON_AQL_REPLAY=1");

    check(!hf::nemochonk::aql_wire::mtp_draft_default(AqlReplayMode::Off), "mtp draft default: Off -> false");
    for (auto m : {AqlReplayMode::Tier1System, AqlReplayMode::Tier2Coalesced, AqlReplayMode::Tier3DualQueue}) {
        check(hf::nemochonk::aql_wire::mtp_draft_default(m), "mtp draft default: on when AQL replay is on");
    }
}

void test_policy_gating() {
    Policy off; // default: NEFON_AQL_REPLAY unset
    check(off.mode == AqlReplayMode::Off && !off.mtp_draft && !off.disabled && off.kind_disabled == 0, "default policy is off");
    for (Kind k : {Kind::Verify, Kind::M1, Kind::MacroR2, Kind::Draft, Kind::Count}) {
        check(!off.want_build(k), "Off: nothing is built, no HSA queue or catalog");
    }
    Policy on;
    on.mode = AqlReplayMode::Tier3DualQueue;
    check(on.want_build(Kind::Verify) && on.want_build(Kind::M1) && on.want_build(Kind::MacroR2), "Tier3: decode graphs build");
    check(!on.want_build(Kind::Draft), "Tier3: draft waits for NEFON_AQL_MTP_DRAFT");
    check(!on.want_build(Kind::Count), "unknown kind never builds");
    on.mtp_draft = true; // the default when NEFON_AQL_REPLAY > 0
    check(on.want_build(Kind::Draft), "Tier3 + mtp_draft: draft builds");
    // A build failure keeps exactly that kind on cudaGraphLaunch.
    on.on_build_failed(Kind::Verify);
    check(!on.want_build(Kind::Verify), "build failure disables verify");
    check(on.want_build(Kind::MacroR2) && on.want_build(Kind::M1) && on.want_build(Kind::Draft),
          "build failure of verify leaves the other kinds alone");
    on.on_build_failed(Kind::Draft);
    check(!on.want_build(Kind::Draft) && on.want_build(Kind::M1), "second failure disables only draft");
    // An environment failure (no catalog) stops everything.
    on.on_env_failed();
    check(on.disabled, "env failure sets disabled");
    for (Kind k : {Kind::Verify, Kind::M1, Kind::MacroR2, Kind::Draft}) check(!on.want_build(k), "disabled: nothing builds");
    check(hf::nemochonk::aql_wire::kind_name(Kind::Verify) == std::string("verify_whole") &&
              hf::nemochonk::aql_wire::kind_name(Kind::M1) == std::string("m1_whole") &&
              hf::nemochonk::aql_wire::kind_name(Kind::MacroR2) == std::string("verify_macro_r2") &&
              hf::nemochonk::aql_wire::kind_name(Kind::Draft) == std::string("draft_mtp"),
          "log names");
}

void test_pci_bdf() {
    PciBdf b{0, 0x03, 0x00, 0, true};
    check(hf::nemochonk::aql_wire::format_pci_bdf(b) == "0000:03:00.0", "format 0000:03:00.0");
    check(hf::nemochonk::aql_wire::format_pci_bdf(PciBdf{0, 0x0a, 0x00, 0x1, true}) == "0000:0a:00.1", "format function .1");
    check(hf::nemochonk::aql_wire::format_pci_bdf(PciBdf{0x1234, 0xff, 0x1f, 0x7, true}) == "1234:ff:1f.7", "format wide fields");
    check(hf::nemochonk::aql_wire::format_pci_bdf(PciBdf{0x12345678, 1, 2, 3, true}) == "12345678:01:02.3", "domain wider than 16 bit");
    // The engine's PCI BDF is also what the HSA agent lookup compares: domain + (bus<<8)|(dev<<3)|func.
    check(pack_hsa_bdfid(b) == 0x0300u, "hsa bdfid of 0000:03:00.0");
    check(pack_hsa_bdfid(PciBdf{0, 0x0a, 0x00, 0x1, true}) == 0x0a01u, "hsa bdfid with function");
    PciBdf parsed{};
    check(hf::nemochonk::aql_replay::parse_pci_bus_id("0000:03:00.0", &parsed) && parsed.valid, "parse 0000:03:00.0");
    check(hf::nemochonk::aql_wire::pci_bdf_matches(parsed, b), "parsed BDF matches the attribute-built one");
    check(hf::nemochonk::aql_wire::format_pci_bdf(parsed) == "0000:03:00.0", "format(parse(x)) == x");
    check(!hf::nemochonk::aql_wire::pci_bdf_matches(parsed, PciBdf{0, 0x04, 0x00, 0, true}), "other bus does not match");
    check(!hf::nemochonk::aql_wire::pci_bdf_matches(parsed, PciBdf{1, 0x03, 0x00, 0, true}), "other domain does not match");
    check(!hf::nemochonk::aql_wire::pci_bdf_matches(parsed, PciBdf{0, 0x03, 0x00, 0x1, true}), "other function does not match");
    check(!hf::nemochonk::aql_replay::parse_pci_bus_id("0000:03:00.0 junk", &parsed) || parsed.valid, "parser is lenient or fails closed");
}

void test_slot_state_machine_and_teardown() {
    const long destroyed0 = MockSession::destroyed;
    {
        // Fresh cache entry: no session, so the launch is cudaGraphLaunch (the pre-Wave-77B path).
        Slot<MockSession> entry;
        check(!entry.want_replay(), "fresh entry has no session");
        check(entry.on_replay(false) == false && !entry.want_replay(), "replay result on an empty entry is harmless");
        // Build failed: the engine never attaches a session, the entry stays on cudaGraphLaunch.
        check(!entry.want_replay(), "after a failed build the entry still has no session");
        // Build succeeded: the session is attached and replays.
        entry.attach(std::make_unique<MockSession>());
        check(entry.want_replay() && MockSession::live == 1, "attached session is live");
        check(entry.on_replay(true) && entry.want_replay(), "ok replay keeps the session");
        check(entry.on_replay(true) && entry.want_replay(), "second ok replay keeps the session");
        // Replay failed: the session is dropped for good (a poisoned queue is never retried).
        check(!entry.on_replay(false), "failed replay reports false");
        check(!entry.want_replay(), "failed replay drops the session");
        check(MockSession::live == 0 && MockSession::destroyed == destroyed0 + 1, "dropped session destroyed exactly once");
        check(!entry.on_replay(false) && !entry.want_replay(), "second failure on an empty entry is a no-op");
        check(MockSession::destroyed == destroyed0 + 1, "no double destroy");
        // A new session can be attached later (a rebuilt cache entry); the slot itself is reset with the entry.
        entry.attach(std::make_unique<MockSession>());
        check(entry.want_replay(), "re-attached");
    }
    check(MockSession::live == 0 && MockSession::destroyed == destroyed0 + 2, "entry destructor destroys the session (clean teardown)");

    // What destroy_*_graphs() does: `*entry = {}` on a cache slot.
    {
        Slot<MockSession> e;
        e.attach(std::make_unique<MockSession>());
        e = {};
        check(!e.want_replay() && MockSession::live == 0, "*entry = {} destroys the session");
    }
    // Cache entries are moved, never copied.
    {
        Slot<MockSession> a;
        a.attach(std::make_unique<MockSession>());
        Slot<MockSession> b = std::move(a);
        check(!a.want_replay() && b.want_replay() && MockSession::live == 1, "moved-from slot is empty, one live session");
    }
    check(MockSession::live == 0, "no session leaks out of the test");
}

void test_engine_flow_simulation() {
    // Build failure of verify_whole, then a successful verify_macro_r2 build, a failed replay, and the graph fallback.
    Policy p;
    p.mode = AqlReplayMode::Tier2Coalesced;
    p.mtp_draft = true;
    Slot<MockSession> verify, r2;
    const bool verify_build_wanted = p.want_build(Kind::Verify);
    check(verify_build_wanted, "verify build attempted");
    p.on_build_failed(Kind::Verify); // build_from_exported_plan returned false
    check(!p.want_build(Kind::Verify) && !verify.want_replay(), "failed build: no session, kind disabled");
    check(p.want_build(Kind::MacroR2), "macro_r2 still builds after a verify failure");
    r2.attach(std::make_unique<MockSession>()); // build succeeded
    check(r2.want_replay(), "macro_r2 replays");
    check(!r2.on_replay(false), "replay failed");
    check(!r2.want_replay(), "macro_r2 falls back to cudaGraphLaunch for good");
    check(p.want_build(Kind::M1) && p.want_build(Kind::Draft), "replay failure does not touch other kinds");
    // Catalog failure: every later build is skipped without touching HSA again.
    p.on_env_failed();
    check(!p.want_build(Kind::MacroR2) && !p.want_build(Kind::M1) && !p.want_build(Kind::Draft), "catalog failure stops all builds");
}

} // namespace

int main() {
    test_mode_resolution();
    test_draft_clamp_and_gate();
    test_policy_gating();
    test_pci_bdf();
    test_slot_state_machine_and_teardown();
    test_engine_flow_simulation();
    std::printf("%s: %ld checks, %ld failures\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
