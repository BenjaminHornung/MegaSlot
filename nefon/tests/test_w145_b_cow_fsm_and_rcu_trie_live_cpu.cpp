// ============================================================================
// WAVE-145-B CPU-only verification suite (0 % GPU, zero :4481/:4482 contact, ASan+UBSan clean)
//
//  Pillar 1 (N96-H41A) -- Guarded CoW-under-Interleave 4-State FSM (256-tok blocks):
//   A. deterministic FSM unit proofs: every transition OWNER_PREFILLING -> SEALED_RO -> SHARED ->
//      COW_SPLIT -> FREED, exact-cursor attach, OWNER_PREFILLING raw-block (I1), seal only after a
//      FULL block and below the W124 aligned() V4-tail boundary (I2), deferred free with an
//      in-flight reader (I3), owner cancel touches unsealed blocks only (I4), contiguous-prefix
//      only / no 0-RoPE non-prefix dedup (I5), compat (LoRA/effort) isolation, ABA stale handles.
//   B. >= 2,000 adversarial interleaved multi-slot trials on a modelled KV + GDP-H3 backend:
//      concurrent prefill/decode interleave with random 256-aligned budgets, mid-slice and
//      mid-prefill cancellation (owner AND source mid-copy), mixed LoRA/effort classes, V4-tail
//      seal limits, divergence at pos < 256 and > 256, stale-candidate injection, sharer
//      mutation (CoW) -> 0 RAW, 0 UAF, 0 leak, 0 TVD mismatch on every slot.
//   C. LIVE server wiring: HeteroStreamBatchRunner<ModelBackend> on the resumable interleave
//      prefill path. FSM ON: forks only at exact sealed cursors, every slot bit-exact (TVD=0) vs
//      an independent prefill, tokens_saved > 0. FSM OFF: zero forks, identical emitted streams
//      (bit-identical legacy).
//
//  Pillar 2 (INV-H30B) -- CCD0 48 MiB EPOCH_TAGGED_RCU shared repo suffix-trie live wiring:
//   D. exact 96 MiB L3 budget guard through the live bridge (48 MiB DELTA_10% with the W143-A
//      9.03 MiB base -> ws 79.03 / peak 83.83 / margin +12.17 MiB; hard-rejects >= 64 MiB and
//      FULL_COPY_2x >= 32 MiB), 4-slot cross-agent publish/commit/propose (background writer
//      thread), prefix-change gen_epoch bump -> 0.00 % stale hits, TVD=0 under 100 % poisoned
//      drafts, 0 heap allocs on the on_commit()/propose() hot path, 3 readers + 1 writer RCU.
//   E. LIVE zero-sync wiring: runner + W143-A drafter + bridge -> W144-B hybrid and W144-E RCU
//      candidates published through the PRE-MTP W137-B override channel, fused by a modelled
//      engine (decide_trie_fusion cascade), attributed through note_hybrid_verify / RCU
//      note_verify; emitted token streams are bit-identical with the feature ON vs OFF (TVD=0);
//      flag OFF publishes nothing (legacy).
//
//  Settings registry: NEFON_BATCH_COW_INTERLEAVE_FSM is a Bool defaulting to "0", 0 duplicate names.
// ============================================================================

#ifdef NDEBUG
#error "This standalone regression test requires assertions"
#endif
#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk;
using namespace std::chrono_literals;

// ---------------------------------------------------------------------------
// Global allocation counter (0-heap-alloc proof for the RCU hot path).
// ---------------------------------------------------------------------------
static std::atomic<uint64_t> g_alloc_count{0};
static std::atomic<bool> g_count_allocs{false};

void* operator new(size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](size_t sz) { return ::operator new(sz); }
void* operator new(size_t sz, const std::nothrow_t&) noexcept {
    if (g_count_allocs.load(std::memory_order_relaxed)) g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(sz ? sz : 1);
}
void* operator new[](size_t sz, const std::nothrow_t&) noexcept { return ::operator new(sz, std::nothrow); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line, const std::string& msg = {}) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s %s\n", line, expr, msg.c_str());
    }
}
#define CHECK(cond) check_impl((cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

namespace bc = hf::nemochonk::batch_cow;
namespace w144e = hf::nemochonk::w144e;
namespace w143a = hf::nemochonk::w143a;
namespace w144b = hf::nemochonk::w144b;
namespace w135c = hf::nemochonk::w135c;

// ---------------------------------------------------------------------------
// Modelled KV + GDP-H3 backend
// ---------------------------------------------------------------------------
constexpr uint64_t kSeedGdp = 0x9e3779b97f4a7c15ull;

inline uint64_t mix64(uint64_t x) noexcept { return bc::splitmix64_mix(x); }

// Ground truth of a token sequence: pre[i] = recurrent state after i tokens, row[i] = KV row i.
struct GroundTruth {
    std::vector<uint64_t> pre;
    std::vector<uint64_t> row;
};
inline GroundTruth make_gt(const std::vector<int64_t>& toks) {
    GroundTruth gt;
    gt.pre.resize(toks.size() + 1u);
    gt.pre[0] = kSeedGdp;
    for (size_t i = 0; i < toks.size(); ++i) gt.pre[i + 1u] = mix64(gt.pre[i] ^ static_cast<uint64_t>(toks[i]));
    gt.row.resize(toks.size());
    for (size_t i = 0; i < toks.size(); ++i)
        gt.row[i] = mix64(gt.pre[i + 1u] ^ (static_cast<uint64_t>(i) + 1u) * 0x100000001b3ull);
    return gt;
}

// TVD between two 64-bit words seen as 8-bin distributions over their bytes (exactly 0 iff equal).
inline double tvd_word(uint64_t a, uint64_t b) noexcept {
    if (a == b) return 0.0;
    double sa[8] = {}, sb[8] = {};
    double ta = 0, tb = 0;
    for (int i = 0; i < 8; ++i) {
        sa[i] = static_cast<double>((a >> (8 * i)) & 0xffu);
        sb[i] = static_cast<double>((b >> (8 * i)) & 0xffu);
        ta += sa[i];
        tb += sb[i];
    }
    if (ta <= 0 || tb <= 0) return 1.0;
    double d = 0;
    for (int i = 0; i < 8; ++i) d += std::fabs(sa[i] / ta - sb[i] / tb);
    return 0.5 * d;
}

struct HazardCounters {
    uint64_t raw = 0;     // read of rows never computed / being written
    uint64_t uaf = 0;     // reference to a block the FSM already freed
    uint64_t tvd_bad = 0; // slots whose final state != ground truth
    double max_tvd = 0.0;
};

struct ModelSlot {
    std::vector<int64_t> toks;
    GroundTruth gt;
    std::vector<uint64_t> rows;
    uint64_t gdp = 0; // live recurrent state (position == cursor)
    size_t cursor = 0;
    bool in_flight = false;
    size_t wlo = 0, whi = 0;
    bool live = false;
};

struct Model {
    std::array<ModelSlot, 16> s{};
    HazardCounters hz{};
    uint64_t copies = 0, prefill_calls = 0, prefill_tokens = 0;

    void reset_slot(int slot, const std::vector<int64_t>& toks) {
        ModelSlot& m = s[static_cast<size_t>(slot)];
        m = ModelSlot{};
        m.toks = toks;
        m.gt = make_gt(toks);
        m.gdp = kSeedGdp;
        m.live = true;
    }
    // The backend runs [start, end) for `slot`. `cancel_at` (< end) models a cancelled slice.
    void prefill(int slot, size_t start, size_t end, size_t cancel_at = SIZE_MAX) {
        ModelSlot& m = s[static_cast<size_t>(slot)];
        assert(m.live && start == m.cursor && start < end && end <= m.toks.size());
        m.in_flight = true;
        m.wlo = start;
        m.whi = end;
        ++prefill_calls;
        const size_t stop = std::min(end, cancel_at);
        for (size_t i = start; i < stop; ++i) m.rows.push_back(m.gt.row[i]);
        m.gdp = m.gt.pre[stop];
        m.cursor = stop;
        m.in_flight = false;
        prefill_tokens += stop - start;
        if (cancel_at < end) throw std::runtime_error("modelled slice cancel");
    }
    // NemoChonkEngine::copy_slot_prefix_from: KV rows [0, n) + the LIVE GDP state of src.
    void copy(int src, int dst, size_t n) {
        ModelSlot& a = s[static_cast<size_t>(src)];
        ModelSlot& b = s[static_cast<size_t>(dst)];
        assert(a.live && b.live && src != dst);
        if (n > a.cursor) ++hz.raw;              // rows never computed
        if (a.in_flight && n > a.wlo) ++hz.raw; // rows being written right now
        if (n > b.cursor) b.rows.assign(a.rows.begin(), a.rows.begin() + static_cast<std::ptrdiff_t>(n));
        else for (size_t i = 0; i < n; ++i) b.rows[i] = a.rows[i];
        b.gdp = a.gdp; // at a.cursor: bit-exact ONLY when n == a.cursor
        b.cursor = n;
        ++copies;
    }
    // Final-state check vs the ground truth of this slot's own tokens (rows + GDP state).
    double verify_tvd(int slot) {
        ModelSlot& m = s[static_cast<size_t>(slot)];
        assert(m.live && m.cursor == m.toks.size());
        double worst = tvd_word(m.gdp, m.gt.pre.back());
        for (size_t i = 0; i < m.cursor; ++i) worst = std::max(worst, tvd_word(m.rows[i], m.gt.row[i]));
        hz.max_tvd = std::max(hz.max_tvd, worst);
        if (worst != 0.0) ++hz.tvd_bad;
        return worst;
    }
};

std::vector<int64_t> random_tokens(size_t n, std::mt19937_64& rng, int vmin = 16, int vmax = 200000) {
    std::vector<int64_t> t(n);
    for (auto& x : t) x = static_cast<int64_t>(vmin + static_cast<int>(rng() % static_cast<uint64_t>(vmax - vmin)));
    return t;
}

// ---------------------------------------------------------------------------
// FSM-driven interleave scheduler (mirrors HeteroStreamBatchRunner::process_one_prefill)
// ---------------------------------------------------------------------------
struct FsmSlotPlan {
    std::vector<int64_t> toks;
    uint64_t compat = 0;
    size_t seal_limit = 0; // W124 aligned()
    size_t budget = 2048;  // 256-aligned slice budget
    bool registered = false;
    bool done = false;
    bool released = false;
    size_t cursor = 0;
};

struct FsmHarness {
    bc::GuardedCowInterleaveFsm& fsm;
    Model& model;
    std::vector<int> slot_ids;
    std::array<FsmSlotPlan, 16> plan{};
    std::mt19937_64& rng;
    size_t stale_attacks = 0, cow_mutations = 0, src_midcopy_cancels = 0, owner_cancels = 0;
    size_t raw_blocked_events = 0, attaches = 0, nested_queries = 0;

    FsmHarness(bc::GuardedCowInterleaveFsm& f, Model& m, std::mt19937_64& r) : fsm(f), model(m), rng(r) {}
    bool live(int slot) const { return plan[static_cast<size_t>(slot)].registered; }

    // Fresh slot: register + try to attach to a sealed sibling chain (exact cursor).
    void start(int slot) {
        FsmSlotPlan& p = plan[static_cast<size_t>(slot)];
        assert(!p.registered);
        model.reset_slot(slot, p.toks);
        CHECK(fsm.register_slot(slot, p.toks.data(), p.toks.size(), p.compat, p.seal_limit));
        p.registered = true;
        p.cursor = 0;
        p.done = false;
        p.released = false;
        CHECK(fsm.check_invariants());
        try_attach(slot);
    }
    void try_attach(int slot) {
        FsmSlotPlan& p = plan[static_cast<size_t>(slot)];
        if (!p.registered || p.done || p.cursor != 0u) return;
        const bc::AttachCandidate c = fsm.find_attachable_prefix(slot, 0u, p.seal_limit);
        if (!c.ok) return;
        // A candidate must only ever point at sealed read-only blocks (SEALED_RO / SHARED / COW_SPLIT)
        // ending at the source's cursor.
        for (size_t k = 0; k < c.blocks; ++k) {
            const bc::GuardedBlock* b = fsm.chain_block(c.src_slot, k);
            CHECK(b != nullptr);
            CHECK(b->state == bc::GuardedState::SEALED_RO || b->state == bc::GuardedState::SHARED ||
                  b->state == bc::GuardedState::COW_SPLIT);
        }
        CHECK(c.tokens == fsm.slot_cursor(c.src_slot));
        CHECK(plan[static_cast<size_t>(c.src_slot)].compat == p.compat); // LoRA/effort class must match
        CHECK(fsm.begin_read(slot, c));
        const bool src_cancel = (rng() % 50u) == 0u; // adversarial: cancel the SOURCE mid-copy
        if (src_cancel) {
            ++src_midcopy_cancels;
            // Source slot released in FSM while reader holds pin (I3 deferred free);
            // modelled KV rows remain pinned until end_read().
            fsm.release_slot(c.src_slot);
            plan[static_cast<size_t>(c.src_slot)].registered = false;
            plan[static_cast<size_t>(c.src_slot)].released = true;
            CHECK(fsm.check_invariants());
        }
        model.copy(c.src_slot, slot, c.tokens);
        fsm.end_read(slot);
        if (src_cancel) {
            model.s[static_cast<size_t>(c.src_slot)].live = false;
            CHECK(!fsm.attach(slot, c, 0u)); // source gone -> blocked (no UAF)
            // Keep model/plan cursor at the pinned copy boundary (bit-exact rows + GDP).
        } else {
            CHECK(fsm.attach(slot, c, 0u));
            ++attaches;
        }
        p.cursor = c.tokens;
        if (p.cursor >= p.toks.size()) {
            p.done = true;
            fsm.on_prefill_complete(slot);
            CHECK(model.verify_tvd(slot) == 0.0);
        }
        CHECK(fsm.check_invariants());
    }
    // One prefill slice [cursor, min(cursor+budget, n)) under FSM bracketing.
    void slice(int slot) {
        FsmSlotPlan& p = plan[static_cast<size_t>(slot)];
        if (!p.registered || p.done) return;
        const size_t n = p.toks.size();
        if (p.cursor >= n) {
            p.done = true;
            fsm.on_prefill_complete(slot);
            CHECK(model.verify_tvd(slot) == 0.0);
            return;
        }
        const size_t end = std::min(n, p.cursor + p.budget);
        fsm.on_slice_begin(slot, p.cursor, end);
        CHECK(fsm.check_invariants());
        // Nested adversarial query from INSIDE the in-flight slice: a hash-matching block that is
        // still OWNER_PREFILLING must never be offered (I1) -> counted as raw_blocked instead.
        for (int other : slot_ids) {
            if (other == slot || !live(other) || plan[static_cast<size_t>(other)].done) continue;
            if ((rng() % 3u) != 0u) continue;
            ++nested_queries;
            const bc::AttachCandidate c =
                fsm.find_attachable_prefix(other, 0u, plan[static_cast<size_t>(other)].seal_limit);
            CHECK(!c.ok || c.src_slot != slot || c.tokens <= p.cursor); // never the in-flight region
        }
        const bool cancel = (rng() % 37u) == 0u; // adversarial: owner cancelled mid-slice
        size_t cancel_at = SIZE_MAX;
        if (cancel && end - p.cursor > 1u) cancel_at = p.cursor + 1u + static_cast<size_t>(rng() % (end - p.cursor - 1u));
        try {
            model.prefill(slot, p.cursor, end, cancel_at);
        } catch (const std::runtime_error&) {
            fsm.on_slice_abort(slot);
            ++owner_cancels;
            CHECK(fsm.check_invariants());
            release(slot); // finalize_slot(): unsealed dropped, sealed ancestors untouched
            return;
        }
        const size_t before = fsm.stats().raw_blocked;
        (void)fsm.on_slice_end(slot, end);
        if (fsm.stats().raw_blocked != before) ++raw_blocked_events;
        p.cursor = end;
        CHECK(fsm.check_invariants());
        if (p.cursor >= n) {
            p.done = true;
            fsm.on_prefill_complete(slot);
            CHECK(model.verify_tvd(slot) == 0.0); // bit-exact vs an independent prefill
        }
    }
    // Stale-handle attack: re-use a candidate after the source chain changed (ABA).
    void stale_attack(int slot) {
        FsmSlotPlan& p = plan[static_cast<size_t>(slot)];
        if (!p.registered || p.done || p.cursor != 0u) return;
        const bc::AttachCandidate c = fsm.find_attachable_prefix(slot, 0u, p.seal_limit);
        if (!c.ok) return;
        const int src = c.src_slot;
        FsmSlotPlan& sp = plan[static_cast<size_t>(src)];
        const bc::GuardedBlock* last = fsm.chain_block(src, static_cast<size_t>(c.blocks - 1u));
        if (last && last->refcount > 1u) {
            uint32_t nid = 0;
            CHECK(fsm.cow_split(src, c.blocks - 1u, &nid)); // chain_version bump
        } else if (!sp.done) {
            slice(src); // advances the source cursor -> the candidate no longer ends at its cursor
        } else {
            return;
        }
        const uint64_t blocked_before = fsm.stats().uaf_blocked;
        CHECK(!fsm.begin_read(slot, c)); // refused (chain_version / exact-cursor ABA guard)
        CHECK(!fsm.attach(slot, c));
        CHECK(fsm.stats().uaf_blocked >= blocked_before + 1u);
        ++stale_attacks;
        CHECK(fsm.check_invariants());
    }
    // Sharer mutation: the CoW fork must leave every other sharer's bytes bit-identical.
    void mutate(int slot) {
        FsmSlotPlan& p = plan[static_cast<size_t>(slot)];
        if (!p.registered || p.done) return;
        const std::vector<uint32_t>* chain = fsm.slot_chain(slot);
        if (!chain) return;
        for (size_t k = 0; k < chain->size(); ++k) {
            const bc::GuardedBlock* b = fsm.chain_block(slot, k);
            if (!b || b->state != bc::GuardedState::SHARED) continue;
            std::vector<std::pair<int, std::vector<uint8_t>>> others;
            for (int o : slot_ids) {
                if (o == slot || !live(o)) continue;
                const std::vector<uint8_t>* pl = fsm.block_payload(o, k);
                if (pl) others.emplace_back(o, *pl);
            }
            const uint32_t old_id = b->id;
            const uint32_t old_gen = b->generation;
            const uint8_t pay[4] = {uint8_t(slot + 1), 0x5a, 0xa5, uint8_t(k)};
            CHECK(fsm.write_block_payload(slot, k, pay, sizeof pay));
            const bc::GuardedBlock* nb = fsm.chain_block(slot, k);
            CHECK(nb && nb->state == bc::GuardedState::SEALED_RO && nb->refcount == 1u && nb->payload.size() == 4u);
            CHECK(nb->id != old_id);
            // The old block is COW_SPLIT and keeps the ORIGINAL bytes for every other sharer.
            for (const auto& [o, bytes] : others) {
                const std::vector<uint8_t>* pl = fsm.block_payload(o, k);
                CHECK(pl && *pl == bytes);
            }
            if (fsm.block(old_id, old_gen)) {
                const bc::GuardedBlock* ob = fsm.block(old_id, old_gen);
                CHECK(ob->state == bc::GuardedState::COW_SPLIT);
                CHECK(ob->payload.size() != 4u || ob->payload != nb->payload);
            }
            ++cow_mutations;
            CHECK(fsm.check_invariants());
            break;
        }
    }
    void release(int slot) {
        FsmSlotPlan& p = plan[static_cast<size_t>(slot)];
        if (!p.registered || p.released) return;
        fsm.release_slot(slot);
        p.registered = false;
        p.released = true;
        model.s[static_cast<size_t>(slot)].live = false;
        CHECK(fsm.check_invariants());
    }
};

// ---------------------------------------------------------------------------
// A. Deterministic FSM unit proofs
// ---------------------------------------------------------------------------
void test_fsm_unit() {
    constexpr uint64_t kCompatA = 0x1111ull, kCompatB = 0x2222ull;
    std::mt19937_64 root_rng(7);
    const std::vector<int64_t> root = random_tokens(1024u, root_rng);
    std::vector<int64_t> pa = root; pa.insert(pa.end(), 700, 501);  // 4 full blocks + 444 tail (1724)
    std::vector<int64_t> pb = root; pb.insert(pb.end(), 300, 777);  // 4 full blocks + 300 tail (1324)
    std::vector<int64_t> pc = root; pc.resize(900); pc.insert(pc.end(), 500, 999); // diverges at 900 (> 256)
    std::vector<int64_t> pd(root.begin() + 256, root.end());        // 3 blocks = pa's blocks 1..3, at pos 0

    bc::GuardedCowInterleaveFsm fsm(256u);
    CHECK(fsm.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
    CHECK(fsm.register_slot(1, pb.data(), pb.size(), kCompatA, pb.size()));
    CHECK(fsm.register_slot(2, pc.data(), pc.size(), kCompatA, pc.size()));
    CHECK(fsm.check_invariants());

    // I2: a block seals only after the FULL 256 tokens were covered.
    fsm.on_slice_begin(0, 0, 300);
    CHECK(fsm.chain_block(0, 0)->state == bc::GuardedState::OWNER_PREFILLING);
    CHECK(fsm.chain_block(0, 1)->state == bc::GuardedState::OWNER_PREFILLING);
    CHECK(fsm.stats().blocks_sealed == 0u);
    fsm.on_slice_end(0, 200); // mid-block: nothing sealed
    CHECK(fsm.stats().blocks_sealed == 0u && fsm.chain_block(0, 0)->state == bc::GuardedState::OWNER_PREFILLING);
    fsm.on_slice_end(0, 300);
    CHECK(fsm.stats().blocks_sealed == 1u && fsm.chain_block(0, 0)->state == bc::GuardedState::SEALED_RO);
    CHECK(fsm.chain_block(0, 1)->state == bc::GuardedState::OWNER_PREFILLING); // still in flight
    CHECK(fsm.check_invariants());

    // I1: slot 1 shares block 0 but the source cursor (300) is not on the 256 boundary -> no attach;
    // block 1 is hash-matching but OWNER_PREFILLING -> raw_blocked.
    CHECK(!fsm.find_attachable_prefix(1, 0u, pb.size()).ok);
    CHECK(fsm.stats().raw_blocked == 1u);

    // Exact cursor: the owner advances to exactly 512 -> the follower attaches 2 blocks.
    fsm.on_slice_begin(0, 300, pa.size());
    fsm.on_slice_end(0, 512);
    CHECK(fsm.stats().blocks_sealed == 2u);
    {
        const bc::AttachCandidate c = fsm.find_attachable_prefix(1, 0u, pb.size());
        CHECK(c.ok && c.src_slot == 0 && c.blocks == 2u && c.tokens == 512u);
        CHECK(fsm.begin_read(1, c));
        fsm.end_read(1);
        CHECK(fsm.attach(1, c));
        CHECK(fsm.chain_block(1, 0)->state == bc::GuardedState::SHARED && fsm.chain_block(1, 0)->refcount == 2u);
        CHECK(fsm.stats().blocks_shared == 2u && fsm.stats().tokens_saved == 512u && fsm.stats().attaches == 1u);
        CHECK(fsm.slot_cursor(1) == 512u);
        CHECK(fsm.check_invariants());
    }
    // I5: the same 768 tokens at a NON-prefix position never match (chain hash starts at position 0).
    {
        bc::GuardedCowInterleaveFsm f_i5(256u);
        CHECK(f_i5.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
        CHECK(f_i5.register_slot(1, pd.data(), pd.size(), kCompatA, pd.size()));
        f_i5.on_slice_begin(0, 0, 768);
        f_i5.on_slice_end(0, 768);
        CHECK(!f_i5.find_attachable_prefix(1, 0u, pd.size()).ok);
    }
    // Compat isolation: identical tokens but a different LoRA/effort class never attaches.
    {
        bc::GuardedCowInterleaveFsm f2(256u);
        CHECK(f2.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
        CHECK(f2.register_slot(1, pb.data(), pb.size(), kCompatB, pb.size()));
        f2.on_slice_begin(0, 0, 512);
        f2.on_slice_end(0, 512);
        CHECK(!f2.find_attachable_prefix(1, 0u, pb.size()).ok);
        CHECK(f2.stats().raw_blocked == 0u); // not even counted: a different class is not a RAW hazard
    }
    // Divergence > 256 (slot 2 diverges at 900 = inside block 3): shares blocks 0..2 only.
    {
        bc::GuardedCowInterleaveFsm f2(256u);
        CHECK(f2.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
        CHECK(f2.register_slot(1, pc.data(), pc.size(), kCompatA, pc.size()));
        f2.on_slice_begin(0, 0, 1024);
        f2.on_slice_end(0, 1024);
        f2.on_slice_begin(1, 0, pc.size());
        f2.on_slice_end(1, 768); // slot 1 prefilled 768 on its own
        const bc::AttachCandidate c = f2.find_attachable_prefix(1, 768u, pc.size());
        CHECK(!c.ok); // cursor mismatch; a mid-prefill follower attaches only at ITS cursor (0) when fresh
        f2.on_slice_abort(1);
        f2.release_slot(1);
        CHECK(f2.register_slot(1, pc.data(), pc.size(), kCompatA, pc.size()));
        const bc::AttachCandidate c2 = f2.find_attachable_prefix(1, 0u, pc.size());
        CHECK(!c2.ok || c2.blocks <= 3u); // never the diverging block
    }
    // I3: CoW split of a shared block: old -> COW_SPLIT (rc 2 -> 1), sharer gets an exclusive copy,
    // other sharer's bytes untouched; a second write does not re-split.
    {
        const uint8_t pay[3] = {1, 2, 3};
        CHECK(fsm.write_block_payload(0, 0, pay, 3)); // owner writes while shared -> split
        CHECK(fsm.stats().cow_splits == 1u);
        CHECK(fsm.chain_block(0, 0)->state == bc::GuardedState::SEALED_RO && fsm.chain_block(0, 0)->refcount == 1u);
        CHECK(fsm.chain_block(1, 0)->state == bc::GuardedState::COW_SPLIT); // the old block, held by slot 1
        CHECK(fsm.block_payload(1, 0)->empty());
        CHECK(fsm.write_block_payload(0, 0, pay, 3)); // exclusive now: no further split
        CHECK(fsm.stats().cow_splits == 1u);
        CHECK(fsm.check_invariants());
    }
    // I3 (UAF guard): pin a chain with a reader; releasing every owner must NOT free the pinned
    // blocks; the last end_read() frees them (0 leak, 0 UAF). Stale handles are refused.
    {
        bc::GuardedCowInterleaveFsm f3(256u);
        CHECK(f3.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
        CHECK(f3.register_slot(1, pb.data(), pb.size(), kCompatA, pb.size()));
        CHECK(f3.register_slot(2, pb.data(), pb.size(), kCompatA, pb.size()));
        f3.on_slice_begin(0, 0, 512);
        f3.on_slice_end(0, 512);
        const bc::AttachCandidate c = f3.find_attachable_prefix(1, 0u, pb.size());
        CHECK(c.ok && c.blocks == 2u);
        CHECK(f3.begin_read(1, c));
        CHECK(f3.attach(1, c));   // [b0,b1] rc 2 each
        CHECK(f3.begin_read(2, c)); // slot 2 pins the same chain (reader #2)
        f3.release_slot(1); // drops one ref on b0/b1 (still rc 1 from owner 0)
        CHECK(f3.check_invariants());
        f3.release_slot(0); // owner gone: b0/b1 rc 0 but pinned by slot 2's read -> must NOT be freed
        CHECK(f3.live_blocks() == 2u);
        CHECK(f3.check_invariants());
        CHECK(!f3.attach(2, c)); // re-validation fails (source gone) -> blocked, never a UAF
        CHECK(f3.stats().uaf_blocked >= 1u);
        f3.end_read(2); // last reader leaves -> deferred free
        CHECK(f3.live_blocks() == 0u);
        CHECK(f3.stats().blocks_allocated == f3.stats().blocks_freed);
        CHECK(f3.check_invariants());
    }
    // I4: owner cancelled mid-block: unsealed blocks freed, sealed shared ancestor + sharer untouched.
    {
        bc::GuardedCowInterleaveFsm f4(256u);
        CHECK(f4.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
        CHECK(f4.register_slot(1, pb.data(), pb.size(), kCompatA, pb.size()));
        f4.on_slice_begin(0, 0, 512);
        f4.on_slice_end(0, 512);
        const bc::AttachCandidate c = f4.find_attachable_prefix(1, 0u, pb.size());
        CHECK(c.ok && f4.attach(1, c));
        f4.on_slice_begin(0, 512, pa.size()); // full blocks 2..5 created (tail < 256 has no block)
        f4.on_slice_end(0, 800);               // block 2 [512,768) sealed; 3..5 stay OWNER_PREFILLING
        CHECK(f4.chain_block(0, 2)->state == bc::GuardedState::SEALED_RO);
        CHECK(f4.chain_block(0, 3)->state == bc::GuardedState::OWNER_PREFILLING);
        f4.on_slice_abort(0);                  // cancel: drop blocks 3..5 only
        CHECK(f4.stats().cancelled_unsealed == 3u);
        CHECK(f4.chain_block(0, 3) == nullptr);
        CHECK(f4.chain_block(1, 0)->state == bc::GuardedState::SHARED && f4.chain_block(1, 0)->refcount == 2u);
        CHECK(f4.check_invariants());
        f4.release_slot(0);
        CHECK(f4.chain_block(1, 0)->state == bc::GuardedState::SEALED_RO && f4.chain_block(1, 0)->refcount == 1u);
        f4.release_slot(1);
        CHECK(f4.live_blocks() == 0u && f4.stats().blocks_allocated == f4.stats().blocks_freed);
        CHECK(f4.check_invariants());
    }
    // Decoding slots are never attach sources (their live GDP state advanced with decode).
    {
        bc::GuardedCowInterleaveFsm f5(256u);
        CHECK(f5.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
        f5.on_slice_begin(0, 0, 512);
        f5.on_slice_end(0, 512);
        f5.on_prefill_complete(0);
        CHECK(f5.register_slot(1, pb.data(), pb.size(), kCompatA, pb.size()));
        CHECK(!f5.find_attachable_prefix(1, 0u, pb.size()).ok);
    }
    // Seal limit (W124 aligned() with a V4 tail): blocks beyond the limit never seal / share.
    {
        bc::GuardedCowInterleaveFsm f6(256u);
        const size_t limit = 512u;
        CHECK(f6.register_slot(0, pa.data(), pa.size(), kCompatA, limit));
        CHECK(f6.register_slot(1, pb.data(), pb.size(), kCompatA, limit));
        f6.on_slice_begin(0, 0, pa.size());
        f6.on_slice_end(0, pa.size());
        CHECK(f6.chain_block(0, 2) == nullptr); // only 2 blocks are sealable below the limit
        CHECK(!f6.find_attachable_prefix(1, 0u, limit).ok); // completed slot: cursor (1724) != any boundary
        f6.on_prefill_complete(0);
        CHECK(!f6.find_attachable_prefix(1, 0u, limit).ok);
    }
    // min_tokens / already_restored: a follower that restored 512 tokens from the slot cache.
    {
        bc::GuardedCowInterleaveFsm f7(256u);
        CHECK(f7.register_slot(0, pa.data(), pa.size(), kCompatA, pa.size()));
        CHECK(f7.register_slot(1, pb.data(), pb.size(), kCompatA, pb.size()));
        f7.on_slice_begin(0, 0, 512);
        f7.on_slice_end(0, 512);
        CHECK(!f7.find_attachable_prefix(1, 513u, pb.size()).ok);
        const bc::AttachCandidate c = f7.find_attachable_prefix(1, 512u, pb.size());
        CHECK(c.ok && c.blocks == 2u);
        CHECK(f7.begin_read(1, c));
        f7.end_read(1);
        CHECK(f7.attach(1, c, 512u)); // already restored 512 -> nothing counted as saved
        CHECK(f7.stats().tokens_saved == 0u);
    }
    CHECK(fsm.check_invariants());
    fsm.clear();
    CHECK(fsm.live_blocks() == 0u && fsm.live_slots() == 0u);
    std::printf("[OK] fsm_unit: every transition + invariants I1..I5 verified\n");
}

// ---------------------------------------------------------------------------
// B. Adversarial interleaved multi-slot trials
// ---------------------------------------------------------------------------
void test_fsm_adversarial(int trials) {
    uint64_t tot_attaches = 0, tot_tokens = 0, tot_raw_blocked = 0, tot_releases = 0, tot_stale = 0;
    uint64_t tot_cow = 0, tot_src_midcopy = 0, tot_slots_done = 0, tot_slices = 0, tot_owner_cancels = 0, tot_nested = 0;
    double worst_tvd = 0.0;
    uint64_t raw = 0, uaf = 0, leaks = 0, tvd_bad = 0;
    for (int t = 0; t < trials; ++t) {
        std::mt19937_64 rng(static_cast<uint64_t>(t) * 1000003ull + 17ull);
        bc::GuardedCowInterleaveFsm fsm(256u);
        Model model;
        FsmHarness h(fsm, model, rng);
        const int nslots = 2 + static_cast<int>(rng() % 3u); // 2..4
        const size_t root_blocks = rng() % 7u;               // 0..6 full blocks
        const size_t root_len = root_blocks * 256u + ((rng() % 3u) == 0u ? 0u : 1u + rng() % 255u);
        const std::vector<int64_t> root = random_tokens(root_len, rng);
        const uint64_t compat_a = 0xaaaaull, compat_b = 0xbbbbull;
        for (int i = 0; i < nslots; ++i) {
            std::vector<int64_t> toks;
            if (root_len >= 256u && (rng() % 4u) == 0u) {
                // diverge inside block 0 (< 256): the shared prefix is shorter than one block
                const size_t cut = rng() % 256u;
                toks.assign(root.begin(), root.begin() + static_cast<std::ptrdiff_t>(cut));
                toks.insert(toks.end(), root.begin() + static_cast<std::ptrdiff_t>(cut + 1u), root.end());
                toks[cut] = 7 + static_cast<int64_t>(rng() % 1000u);
            } else {
                toks = root;
                const size_t extra_blocks = rng() % 5u;
                const size_t extra = extra_blocks * 256u + (rng() % 2u) * (1u + rng() % 255u);
                const std::vector<int64_t> tail = random_tokens(extra, rng);
                toks.insert(toks.end(), tail.begin(), tail.end());
            }
            // I5 attack: append ANOTHER slot's exact text at a non-prefix position
            if (i > 0 && (rng() % 5u) == 0u && !h.plan[0].toks.empty() && !toks.empty()) {
                const size_t take = std::min<size_t>(512u, h.plan[0].toks.size());
                toks.insert(toks.end(), h.plan[0].toks.end() - static_cast<std::ptrdiff_t>(take), h.plan[0].toks.end());
            }
            FsmSlotPlan& p = h.plan[static_cast<size_t>(i)];
            p.toks = std::move(toks);
            p.compat = (rng() % 3u) == 0u ? compat_b : compat_a; // mixed LoRA/effort classes
            const bool turbo_tail = (rng() % 3u) == 0u;          // W124-D V4 tail lowers aligned()
            p.seal_limit = turbo_tail && p.toks.size() > 256u ? ((p.toks.size() - 256u) / 256u) * 256u : p.toks.size();
            static const size_t budgets[] = {256u, 512u, 1024u, 2048u, 4096u};
            p.budget = budgets[rng() % 5u];
            p.registered = false;
            h.slot_ids.push_back(i);
        }
        const uint64_t alloc0 = fsm.stats().blocks_allocated;
        size_t ticks = 0;
        for (;;) {
            if (++ticks > 4000 || g_failures > 0) break;
            bool any_live = false;
            for (int s : h.slot_ids) if (!h.plan[static_cast<size_t>(s)].released) any_live = true;
            if (!any_live) break;
            const uint64_t r = rng();
            const int s = h.slot_ids[r % static_cast<uint64_t>(h.slot_ids.size())];
            FsmSlotPlan& p = h.plan[static_cast<size_t>(s)];
            if (p.released) continue;
            if (!p.registered) {
                if ((r / 7u) % 4u != 0u) h.start(s); else continue;
            } else if (!p.done) {
                const uint64_t a = (r / 11u) % 20u;
                if (a < 14u) h.slice(s);
                else if (a == 14u) h.try_attach(s);
                else if (a == 15u) h.stale_attack(s);
                else if (a == 16u) h.mutate(s);
                else if (a == 17u) { h.release(s); ++tot_releases; } // out-of-order completion / abort
                else h.slice(s);
            } else {
                h.release(s); // decode finished -> finalize_slot()
            }
            CHECK(fsm.check_invariants());
        }
        // drain: finish every remaining slot and release it
        for (int s : h.slot_ids) {
            FsmSlotPlan& p = h.plan[static_cast<size_t>(s)];
            if (!p.registered || p.released) continue;
            size_t guard = 0;
            while (!p.done && guard++ < 10000) h.slice(s);
            if (p.done) {
                CHECK(model.verify_tvd(s) == 0.0);
                ++tot_slots_done;
            }
            h.release(s);
        }
        CHECK(fsm.live_blocks() == 0u);
        CHECK(fsm.stats().blocks_allocated - alloc0 == fsm.stats().blocks_freed);
        CHECK(fsm.check_invariants());
        raw += model.hz.raw;
        uaf += model.hz.uaf;
        tvd_bad += model.hz.tvd_bad;
        worst_tvd = std::max(worst_tvd, model.hz.max_tvd);
        tot_attaches += h.attaches;
        tot_tokens += fsm.stats().tokens_saved;
        tot_raw_blocked += fsm.stats().raw_blocked;
        tot_stale += h.stale_attacks;
        tot_cow += h.cow_mutations;
        tot_src_midcopy += h.src_midcopy_cancels;
        tot_owner_cancels += h.owner_cancels;
        tot_nested += h.nested_queries;
        tot_slices += model.prefill_calls;
        if (g_failures > 0) break;
    }
    CHECK(raw == 0u && uaf == 0u && leaks == 0u && tvd_bad == 0u);
    CHECK(tot_attaches > 100u && tot_raw_blocked > 0u && tot_stale > 0u && tot_cow > 0u);
    CHECK(tot_src_midcopy > 0u && tot_owner_cancels > 0u && tot_nested > 0u);
    std::printf("[OK] fsm_adversarial: trials=%d slots_done=%llu slices=%llu attaches=%llu tokens_saved=%llu "
                "raw_blocked=%llu nested_inflight_queries=%llu stale_attacks=%llu cow_mutations=%llu "
                "owner_mid_slice_cancels=%llu src_midcopy_cancels=%llu ooo_releases=%llu | RAW=%llu UAF=%llu "
                "LEAK=%llu TVD_BAD=%llu max_tvd=%.3f\n",
                trials, (unsigned long long)tot_slots_done, (unsigned long long)tot_slices,
                (unsigned long long)tot_attaches, (unsigned long long)tot_tokens,
                (unsigned long long)tot_raw_blocked, (unsigned long long)tot_nested,
                (unsigned long long)tot_stale, (unsigned long long)tot_cow,
                (unsigned long long)tot_owner_cancels, (unsigned long long)tot_src_midcopy,
                (unsigned long long)tot_releases, (unsigned long long)raw, (unsigned long long)uaf,
                (unsigned long long)leaks, (unsigned long long)tvd_bad, worst_tvd);
}

// ---------------------------------------------------------------------------
// Live runner backend: modelled KV/GDP prefill + modelled zero-sync engine
// ---------------------------------------------------------------------------
constexpr int kVocab = 4096;
constexpr int64_t kEos = 2;
// 16-token cycle: the modelled "target" continuation. Bigrams are unique -> learnable by the W143-A
// suffix index AND by the RCU repo trie; every rotation shares the same (a, b) -> next mapping, so
// agents decoding at different offsets still help each other (cross-agent repo sharing).
constexpr int64_t kCycle[16] = {101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616};

struct FakeEngine;

struct ModelBackend {
    struct Slot {
        std::vector<int64_t> toks;
        GroundTruth gt;
        std::vector<uint64_t> rows;
        uint64_t gdp = 0;
        size_t cursor = 0;
        bool in_flight = false;
        size_t wlo = 0, whi = 0;
        int decode_steps = 0;
        int offset = 0;
        int max_new = 0;
        bool tvd_checked = false;
        bool live = false;
    };
    struct Override { bool valid = false; int B = 0; bool trie_fusion = false; int32_t k[8] = {}; int32_t ids[8][4] = {}; };
    std::array<Slot, 8> s{};
    int default_max_new = 6;
    uint64_t copies = 0, raw = 0, prefill_calls = 0, prefill_tokens = 0, tvd_bad = 0;
    double max_tvd = 0.0;
    std::vector<std::string> call_log;
    std::vector<std::vector<int64_t>> emitted_by_slot;
    // modelled zero-sync engine
    bool live_phase = true;
    bool trie_fusion_flag = true;
    Override published;
    uint64_t publish_calls = 0, zs_steps = 0, zs_trie_fused = 0, zs_mtp_highconf = 0, k0_steps = 0;
    int mtp_k = 2;
    float mtp_p0 = 0.5f; // below w137b_mtp_prob_max (0.75) -> the trie front is used when present
    w143a::VCacheGrammarDrafter* drafter = nullptr; // driven synchronously (spawn_worker=false)
    int verify_sleep_us = 0;

    static int64_t target_token(const Slot& sl, size_t pos) noexcept {
        return kCycle[(pos + static_cast<size_t>(sl.offset)) % 16u];
    }
    static void commit(Slot& sl, int64_t tok) {
        sl.toks.push_back(tok);
        sl.rows.push_back(mix64(sl.gdp ^ static_cast<uint64_t>(tok)));
        sl.gdp = mix64(sl.gdp ^ static_cast<uint64_t>(tok) * 3u);
    }

    // ---- capabilities (same shape as the W113 fake backend) ----
    int vocab_size() const { return kVocab; }
    int slot_cap() const { return 1 << 20; }
    int max_batch_slots() const { return 4; }
    int batch_mtp_max_k() const { return 4; }
    int slot_prefill_v4_tail_tokens() const { return 256; }
    bool slot_prefill_resumable() const noexcept { return true; }
    bool slot_prefix_enabled() const { return false; }
    bool has_effective_runtime_lora() const { return false; }
    bool has_active_runtime_lora() const { return false; }
    bool acquire_lease(RequestPriority, const std::function<bool()>&, std::atomic<bool>*) { return true; }
    void on_worker_thread_init() {}
    void clear_session_on_error() {}
    void invalidate_live_exact() {}
    void reset_sequence() {}
    void record_preemption() {}
    void set_active_slots(int) {}
    bool is_stop_token(int64_t tok) const { return tok == kEos; }
    const float* host_verify_logits_row(int) const { return nullptr; }
    void reset_slot(int) {}
    void set_batch_slot_phase(int, uint8_t) {}
    void set_batch_slot_stop_tok(int, int32_t) {}
    void set_lora_expect_think(bool) {}
    void record_batch_success() {}
    void record_batch_failure() { assert(false); }
    void record_batch_step(int, double) {}
    void set_last_batch_mode(bool, int) {}
    // Slot-cache API (compiled-in by the resumable prefill branch; slot_prefix_enabled()==false so
    // none of it runs).
    int restore_longest_prefix_into_slot(int, const int64_t*, int, int) { assert(false); return 0; }
    int restore_longest_prefix_into_slot(int, const int64_t*, int, int, uint64_t, int) { assert(false); return 0; }
    void checkpoint_slot_prefix(int, const int64_t*, int, int) { assert(false); }
    void checkpoint_slot_prefix(int, const int64_t*, int, int, uint64_t, std::shared_ptr<std::vector<uint8_t>>) { assert(false); }

    Slot& slot(int id) { return s[static_cast<size_t>(id)]; }

    void bind_prompt(int id, const int64_t* t, int n) {
        Slot& sl = slot(id);
        sl = Slot{};
        sl.toks.assign(t, t + n);
        sl.gt = make_gt(sl.toks);
        sl.live = true;
        sl.max_new = default_max_new;
        sl.offset = static_cast<int>(mix64(static_cast<uint64_t>(n) ^ static_cast<uint64_t>(t[0])) % 16u);
    }
    void prefill_slot_range(int id, const int64_t* t, int start, int end, w124::Prefill* p) {
        Slot& sl = slot(id);
        if (!sl.live) {
            // Preserve a prefix copied into this slot before its first prefill slice.
            std::vector<uint64_t> prev_rows = std::move(sl.rows);
            const uint64_t prev_gdp = sl.gdp;
            const size_t prev_cursor = sl.cursor;
            bind_prompt(id, t, p ? p->total : end);
            if (prev_cursor > 0) {
                sl.rows = std::move(prev_rows);
                sl.gdp = prev_gdp;
                sl.cursor = prev_cursor;
            }
        }
        assert(start == static_cast<int>(sl.cursor));
        assert(start < end && end <= static_cast<int>(sl.toks.size()));
        sl.in_flight = true;
        sl.wlo = static_cast<size_t>(start);
        sl.whi = static_cast<size_t>(end);
        ++prefill_calls;
        prefill_tokens += static_cast<uint64_t>(end - start);
        char buf[96];
        std::snprintf(buf, sizeof buf, "P %d %d %d", id, start, end);
        call_log.emplace_back(buf);
        for (int i = start; i < end; ++i) sl.rows.push_back(sl.gt.row[static_cast<size_t>(i)]);
        sl.gdp = sl.gt.pre[static_cast<size_t>(end)];
        sl.cursor = static_cast<size_t>(end);
        sl.in_flight = false;
        if (p && p->aligned() > 0 && p->aligned() < p->total && end >= p->aligned() && !p->aligned_state) {
            // W124-D: the engine captures the recurrent state at the aligned boundary.
            p->aligned_state = std::make_shared<std::vector<uint8_t>>(8);
            std::memcpy(p->aligned_state->data(), &sl.gdp, 8);
        }
    }
    void prefill_slot_range(int id, const int64_t* t, int start, int end) { prefill_slot_range(id, t, start, end, nullptr); }
    void prefill_into_slot(int id, const int64_t* t, int n) {
        bind_prompt(id, t, n);
        prefill_slot_range(id, t, 0, n, nullptr);
    }
    void copy_slot_prefix_from(int src, int dst, int n) {
        Slot& a = slot(src);
        Slot& b = slot(dst);
        assert(a.live && src != dst);
        if (static_cast<size_t>(n) > a.cursor) ++raw;              // rows never computed
        if (a.in_flight && static_cast<size_t>(n) > a.wlo) ++raw; // rows being written right now
        if (!b.live) b.rows.clear();
        if (static_cast<size_t>(n) > b.cursor || !b.live) b.rows.assign(a.rows.begin(), a.rows.begin() + n);
        else for (int i = 0; i < n; ++i) b.rows[static_cast<size_t>(i)] = a.rows[static_cast<size_t>(i)];
        b.gdp = a.gdp;
        b.cursor = static_cast<size_t>(n);
        ++copies;
        char buf[96];
        std::snprintf(buf, sizeof buf, "C %d %d %d", src, dst, n);
        call_log.emplace_back(buf);
    }
    // Exact final-state check of a slot at its first decode step (prefill done).
    void verify_prefill_exact(int id) {
        Slot& sl = slot(id);
        if (sl.tvd_checked || !sl.live) return;
        sl.tvd_checked = true;
        assert(sl.cursor == sl.toks.size());
        double worst = tvd_word(sl.gdp, sl.gt.pre.back());
        for (size_t i = 0; i < sl.cursor; ++i) worst = std::max(worst, tvd_word(sl.rows[i], sl.gt.row[i]));
        max_tvd = std::max(max_tvd, worst);
        if (worst != 0.0) ++tvd_bad;
    }
    int64_t decode_step(int id) {
        Slot& sl = slot(id);
        verify_prefill_exact(id);
        const int64_t tok = target_token(sl, sl.toks.size());
        commit(sl, tok);
        ++sl.decode_steps;
        emitted_by_slot.resize(8);
        emitted_by_slot[static_cast<size_t>(id)].push_back(tok);
        if (sl.decode_steps >= sl.max_new) return kEos;
        return tok;
    }
    // ---- legacy non-MTP decode (Pillar 1 live test) ----
    void forward_batch_decode(const int32_t* slots, const int64_t*, const int32_t*, int, int B, bool,
                              const NemoChonkSampleParams*, int32_t* out, bool) {
        for (int b = 0; b < B; ++b) out[b] = static_cast<int32_t>(decode_step(slots[b]));
    }
    // ---- modelled zero-sync engine (Pillar 2 live test) ----
    FakeEngine& splice_engine() noexcept;
    NemoChonkEngine::BatchMtpDraftResult draft_mtp_batch(
        const int32_t*, const int64_t*, const int32_t*, int, int, int, const int32_t*) {
        // W134-C zero-sync: the host receives no ids. The modelled FastMTP draft is always WRONG
        // (token 3000+) so acceptance can be attributed to host drafts unambiguously.
        NemoChonkEngine::BatchMtpDraftResult r{};
        r.zero_sync = true;
        return r;
    }
    NemoChonkEngine::BatchMtpVerifyResult forward_batch_verify(
        const int32_t* slots, const int64_t* pending, const int64_t (*draft_ids)[4], const int32_t* draft_k,
        const int32_t*, const int32_t*, int, int B, const NemoChonkSampleParams*, bool, int) {
        (void)pending;
        NemoChonkEngine::BatchMtpVerifyResult v{};
        const Override ov = published;
        published = Override{}; // consumed one-shot (the engine's w135c_splice_ contract)
        const bool host_step = (draft_ids != nullptr) && (draft_k != nullptr);
        if (host_step) ++k0_steps;
        for (int b = 0; b < B; ++b) {
            Slot& sl = slot(slots[b]);
            verify_prefill_exact(slots[b]);
            int k = 0;
            int64_t merged[4] = {};
            if (host_step) { // certified K=0 step: the exact host draft ids feed the unchanged verify
                k = std::clamp(draft_k[b], 0, 4);
                for (int j = 0; j < k; ++j) merged[j] = draft_ids[b][j];
            } else {
                k = mtp_k;
                for (int j = 0; j < k; ++j) merged[j] = 3000 + j; // FastMTP padding: always wrong
                if (ov.valid && ov.trie_fusion) {
                    // Exact engine cascade: decide_trie_fusion(true, trie_k, p0, k_mtp, mtp_prob_max).
                    const auto pick = w135c::decide_trie_fusion(true, ov.k[b], mtp_p0, k, 0.75f);
                    if (pick.mtp_highconf_skip) {
                        v.trie_mtp_highconf_skip[b] = 1;
                        ++zs_mtp_highconf;
                    } else if (pick.use_trie) {
                        v.trie_k[b] = pick.trie_use;
                        for (int j = 0; j < pick.trie_use; ++j) merged[j] = ov.ids[b][j];
                        ++zs_trie_fused;
                    }
                }
            }
            int64_t target[5] = {};
            for (int j = 0; j <= k; ++j) target[j] = target_token(sl, sl.toks.size() + static_cast<size_t>(j));
            int n_acc = 0;
            while (n_acc < k && merged[n_acc] == target[n_acc]) ++n_acc;
            for (int j = 0; j <= n_acc; ++j) commit(sl, target[j]); // exact continuation only
            sl.decode_steps += n_acc + 1;
            emitted_by_slot.resize(8);
            for (int j = 0; j <= n_acc; ++j)
                emitted_by_slot[static_cast<size_t>(slots[b])].push_back(target[j]);
            v.emitted[b][0] = target[0];
            for (int j = 1; j <= n_acc; ++j) v.emitted[b][j] = target[j];
            v.n_accepted[b] = n_acc;
            v.n_emitted[b] = n_acc + 1;
            v.draft_k[b] = k;
            v.splice_k[b] = 0;
            v.mtp_ok = true;
        }
        ++zs_steps;
        if (verify_sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(verify_sleep_us));
        if (drafter) { // the live CCD0 worker runs off the critical path; here it runs synchronously
            for (int b = 0; b < B; ++b) drafter->drain_now(slots[b]);
        }
        return v;
    }
};

struct FakeEngine {
    ModelBackend* self = nullptr;
    w135c::Telemetry w135c_b4_zero_sync_live_phase_telemetry() const noexcept {
        w135c::Telemetry t{};
        t.enabled = self->live_phase;
        t.dv_trie_fusion_enabled = self->trie_fusion_flag;
        t.steps = self->zs_steps;
        t.trie_fused_slots = self->zs_trie_fused;
        t.trie_mtp_highconf_skips = self->zs_mtp_highconf;
        return t;
    }
    void publish_b4_zero_sync_trie_override(const int32_t* slots, int B, float, const int32_t* trie_k,
                                            const int32_t (*trie_ids)[4]) noexcept {
        (void)slots;
        ModelBackend::Override ov{};
        ov.valid = true;
        ov.B = B;
        ov.trie_fusion = true;
        for (int b = 0; b < B; ++b) {
            ov.k[b] = trie_k[b];
            for (int j = 0; j < 4; ++j) ov.ids[b][j] = trie_ids[b][j];
        }
        self->published = ov;
        ++self->publish_calls;
    }
    // SpecSplice / SpecDepth surface: compiled-in by the runner's splice branch (NEFON_B4_SPECSPLICE_K4
    // is unset in this test, so the branch never executes).
    bool b4_specdepth_enabled() const { return false; }
    int b4_splice_budget(int B) const { return 2 * B; }
    int b4_splice_limit(int, int mtp_suffix_len, bool guard) const { return guard ? 0 : std::min(2, mtp_suffix_len); }
    void clear_spliced_draft_prob(int) noexcept {}
    bool last_batch_draft_prob_valid(int) const { return false; }
    float last_batch_draft_prob(int) const { return 0.0f; }
};
FakeEngine& ModelBackend::splice_engine() noexcept {
    static FakeEngine eng;
    eng.self = this;
    return eng;
}

std::vector<int64_t> make_prompt(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    return random_tokens(n, rng, 16, 32000);
}

template <typename Runner>
void drain_mailbox(std::shared_ptr<SlotMailbox>& box, int guard_max, std::chrono::milliseconds to) {
    HeteroTokenEvent e{};
    for (int guard = 0; guard < guard_max; ++guard) {
        const auto st = box->wait_pop_for(e, to);
        if (st == SlotMailbox::WaitStatus::Finished) return;
        CHECK(st == SlotMailbox::WaitStatus::Event);
    }
    CHECK_MSG(false, "mailbox did not finish");
}

// ---------------------------------------------------------------------------
// C. LIVE runner wiring (Pillar 1): FSM ON vs OFF on the resumable interleave path
// ---------------------------------------------------------------------------
struct LiveResult {
    std::vector<std::vector<int64_t>> emitted;
    uint64_t copies = 0, raw = 0, tvd_bad = 0, prefill_tokens = 0;
    double max_tvd = 0.0;
    bool fs_enabled = false;
    uint64_t fs_blocks_sealed = 0, fs_blocks_shared = 0, fs_tokens_saved = 0, fs_attaches = 0, fs_raw_blocked = 0;
    uint64_t fs_live_blocks = 0, fs_blocks_allocated = 0, fs_blocks_freed = 0, fs_uaf_blocked = 0;
};

LiveResult run_live_fsm(bool fsm_on, bool turbo, int interleave_tokens) {
    ModelBackend be;
    using Runner = HeteroStreamBatchRunner<ModelBackend>;
    Runner::Options opt{};
    opt.slot_cap = be.slot_cap();
    opt.max_slots = 4;
    opt.batch_shared_cow_prefix = true;
    opt.batch_cow_interleave_fsm = fsm_on;
    opt.prefill_superbatch = turbo; // turbo: aligned() excludes the 256-token V4 tail
    opt.interleave_tokens = interleave_tokens;
    opt.interleave_adaptive = true;
    opt.coalesce_ms_override = 0;
    Runner runner(be, opt);
    // 4 agents: a shared 10K repo root (39 full blocks) + per-agent divergence (> 256) and one
    // agent that diverges inside block 0 (< 256).
    const std::vector<int64_t> root = make_prompt(10000u, 42u);
    std::vector<int64_t> p0 = root; p0.insert(p0.end(), 3000, 901);
    std::vector<int64_t> p1 = root; p1.insert(p1.end(), 5000, 902);
    std::vector<int64_t> p2 = root; p2.resize(9500); p2.insert(p2.end(), 2500, 903);
    std::vector<int64_t> p3(root.begin() + 200, root.end()); p3.insert(p3.end(), 1000, 904);
    const std::vector<int64_t>* prompts[4] = {&p0, &p1, &p2, &p3};
    std::shared_ptr<SlotMailbox> boxes[4];
    for (int i = 0; i < 4; ++i) {
        Runner::Request r{};
        r.rid = i + 2;
        r.prompt = *prompts[i];
        r.prompt.push_back(kEos + 1); // last prompt token = first decode input
        r.max_new = 6;
        r.params.temperature = 0;
        r.params.repetition_penalty = 1;
        r.effort_plan.effective_effort = turbo ? "max" : "none"; // identical class across the cohort
        r.eos_id = kEos;
        CHECK(runner.submit(std::move(r), boxes[i]));
    }
    be.default_max_new = 64; // > r.max_new (6) so the runner stops with finish_reason == "length"
    runner.start();
    for (int i = 0; i < 4; ++i) drain_mailbox<Runner>(boxes[i], 64, 2000ms);
    runner.stop();
    for (int i = 0; i < 4; ++i) CHECK(boxes[i]->finished() && boxes[i]->finish_info().finish_reason == "length");
    LiveResult res;
    res.emitted = be.emitted_by_slot;
    res.copies = be.copies;
    res.raw = be.raw;
    res.tvd_bad = be.tvd_bad;
    res.max_tvd = be.max_tvd;
    res.prefill_tokens = be.prefill_tokens;
    const bc::GuardedFsmStats fs = runner.batch_cow_fsm_stats();
    res.fs_enabled = fs.enabled;
    res.fs_blocks_sealed = fs.blocks_sealed;
    res.fs_blocks_shared = fs.blocks_shared;
    res.fs_tokens_saved = fs.tokens_saved;
    res.fs_attaches = fs.attaches;
    res.fs_raw_blocked = fs.raw_blocked;
    res.fs_live_blocks = fs.live_blocks;
    res.fs_blocks_allocated = fs.blocks_allocated;
    res.fs_blocks_freed = fs.blocks_freed;
    res.fs_uaf_blocked = fs.uaf_blocked;
    return res;
}

void test_runner_cow_fsm_live() {
    const LiveResult off = run_live_fsm(false, false, 2048);
    const LiveResult on = run_live_fsm(true, false, 2048);
    const LiveResult off_turbo = run_live_fsm(false, true, 1024);
    const LiveResult on_turbo = run_live_fsm(true, true, 1024);
    // OFF: legacy bit-identical -> no forks at all, every slot bit-exact.
    CHECK(off.copies == 0u && off_turbo.copies == 0u);
    CHECK(off.raw == 0u && off_turbo.raw == 0u);
    CHECK(off.tvd_bad == 0u && off_turbo.tvd_bad == 0u);
    CHECK(!off.fs_enabled && off.fs_attaches == 0u && off.fs_tokens_saved == 0u && off.fs_blocks_sealed == 0u);
    CHECK(!off_turbo.fs_enabled && off_turbo.fs_blocks_allocated == 0u);
    // ON: forks happen at exact sealed cursors, 0 RAW, every slot bit-exact, 0 leaked blocks.
    CHECK(on.fs_enabled && on_turbo.fs_enabled);
    CHECK_MSG(on.fs_attaches >= 2u, "at least two followers attached to the shared 10K root");
    CHECK(on.fs_tokens_saved >= 2u * 4096u);
    CHECK(on.fs_blocks_shared >= on.fs_attaches);
    CHECK(on.copies == on.fs_attaches && on.fs_uaf_blocked == 0u);
    CHECK(on.raw == 0u);
    CHECK(on.tvd_bad == 0u && on_turbo.tvd_bad == 0u);
    CHECK(on.max_tvd == 0.0 && on_turbo.max_tvd == 0.0);
    CHECK(on.fs_live_blocks == 0u && on.fs_blocks_allocated == on.fs_blocks_freed);
    CHECK(on_turbo.fs_live_blocks == 0u && on_turbo.fs_blocks_allocated == on_turbo.fs_blocks_freed);
    CHECK(on_turbo.fs_attaches >= 1u);
    // The followers' own compute shrinks by exactly the attached tokens.
    CHECK(off.prefill_tokens == off_turbo.prefill_tokens);
    CHECK(on.prefill_tokens + on.fs_tokens_saved == off.prefill_tokens);
    CHECK(on_turbo.prefill_tokens + on_turbo.fs_tokens_saved == off.prefill_tokens);
    // Emitted streams are bit-identical ON vs OFF (TVD=0 end to end).
    for (const LiveResult* x : {&on, &on_turbo}) {
        CHECK(x->emitted.size() == off.emitted.size() && off.emitted.size() >= 4u);
        for (size_t i = 0; i < off.emitted.size(); ++i) CHECK(x->emitted[i] == off.emitted[i]);
    }
    std::printf("[OK] runner_cow_fsm_live: OFF copies=%llu prefill_tokens=%llu | ON copies=%llu attaches=%llu "
                "sealed=%llu shared=%llu saved=%llu raw_blocked=%llu prefill_tokens=%llu | turbo ON attaches=%llu "
                "saved=%llu sealed=%llu | RAW=%llu TVD_BAD=%llu max_tvd=%.3f streams_bit_identical=1\n",
                (unsigned long long)off.copies, (unsigned long long)off.prefill_tokens,
                (unsigned long long)on.copies, (unsigned long long)on.fs_attaches,
                (unsigned long long)on.fs_blocks_sealed, (unsigned long long)on.fs_blocks_shared,
                (unsigned long long)on.fs_tokens_saved, (unsigned long long)on.fs_raw_blocked,
                (unsigned long long)on.prefill_tokens, (unsigned long long)on_turbo.fs_attaches,
                (unsigned long long)on_turbo.fs_tokens_saved, (unsigned long long)on_turbo.fs_blocks_sealed,
                (unsigned long long)(on.raw + on_turbo.raw), (unsigned long long)(on.tvd_bad + on_turbo.tvd_bad),
                std::max(on.max_tvd, on_turbo.max_tvd));
}

// ---------------------------------------------------------------------------
// D. RCU repo-trie bridge (Pillar 2 header-level live wiring)
// ---------------------------------------------------------------------------
void test_rcu_bridge() {
    // Exact CCD0 budget guard through the live bridge (compact byte overrides, clamped to the cap).
    w144e::VcacheRcuBudgetRequest req{};
    req.requested_cap_mib = w144e::kRcuOptimalSharedCapMiB; // 48
    req.w143a_base_mib = w144e::kW143ABaseSharedMiB;       // 9.03
    req.w143a_per_slot = false;
    req.mode = w144e::RcuUpdateMode::Delta10Pct;
    w144e::RcuRepoTrieBridge b;
    constexpr size_t kBaseBytes = 32u * 1024u * 1024u;
    constexpr size_t kDeltaBytes = 2u * 1024u * 1024u; // 6.25% <= DELTA_10%, <0.1% 2-way collision rate
    const auto dec = b.arm(req, kBaseBytes, kDeltaBytes);
    CHECK(dec.ok && b.armed());
    CHECK(std::fabs(dec.effective_cap_mib - 48.0) < 1e-9);
    CHECK(std::fabs(dec.working_set_mib - 79.03) < 1e-6);
    CHECK(std::fabs(dec.peak_ws_mib - 83.83) < 1e-6);
    CHECK(dec.margin_mib > 12.0 && dec.margin_mib < 12.3);
    CHECK(b.budget_bytes() == kBaseBytes + 2u * kDeltaBytes);
    // Hard rejects (fail-closed: never armed).
    {
        w144e::RcuRepoTrieBridge r;
        auto q = req;
        q.requested_cap_mib = 64.0;
        const auto d1 = r.arm(q);
        CHECK(!d1.ok && d1.status == w144e::RcuCapStatus::L3ThrashCapRejected && !r.armed());
        w144e::RcuRepoTrieBridge r2;
        q = req;
        q.mode = w144e::RcuUpdateMode::FullCopy2x;
        q.requested_cap_mib = 32.0;
        const auto d2 = r2.arm(q);
        CHECK(!d2.ok && d2.status == w144e::RcuCapStatus::FullCopyThrashRejected && !r2.armed());
    }
    // Cross-agent: 4 slots, 2 sessions; the 16-token cycle is published from every slot's commits.
    std::vector<int64_t> prompt_a = make_prompt(3000u, 1u);
    std::vector<int64_t> prompt_b = make_prompt(2500u, 2u);
    for (size_t i = 0; i < 64u; ++i) prompt_a[2000u + i] = kCycle[i % 16u]; // repo text with the cycle
    const uint64_t key_a = w144e::RcuRepoTrieBridge::hash_tokens(prompt_a.data(), 256u);
    const uint64_t key_b = w144e::RcuRepoTrieBridge::hash_tokens(prompt_b.data(), 256u);
    CHECK(b.on_prompt(0, 0xA1u, key_a, prompt_a.data(), prompt_a.size()) != w144e::kRcuInvalidFile);
    CHECK(b.on_prompt(1, 0xA1u, key_a, prompt_a.data(), prompt_a.size()) == b.slot_file(0)); // same session+prefix
    CHECK(b.on_prompt(2, 0xB2u, key_b, prompt_b.data(), prompt_b.size()) != w144e::kRcuInvalidFile);
    CHECK(b.on_prompt(3, 0xB2u, key_b, prompt_b.data(), prompt_b.size()) == b.slot_file(2));
    CHECK(b.stats().bumps == 0u && b.stats().files_used == 2u);
    auto feed = [&](int slot, int offset, int steps) {
        for (int i = 0; i < steps; ++i) b.on_commit(slot, static_cast<int32_t>(kCycle[(offset + i) % 16u]));
    };
    feed(0, 0, 64);
    feed(1, 3, 64);
    CHECK(b.stats().pushed > 0u && b.stats().commits == 128u);
    // The real background writer thread drains the lock-free ring.
    b.start_writer(0);
    for (int i = 0; i < 2000 && (b.stats().publishes == 0u || b.stats().ring_used > 0u); ++i)
        std::this_thread::sleep_for(1ms);
    CHECK(b.stats().publishes >= 1u && b.stats().applied > 0u && b.stats().ring_used == 0u);
    // Propose from a COLD slot (slot 2 never committed anything the trie saw beyond its prompt).
    int32_t ids[4] = {};
    b.on_commit(2, static_cast<int32_t>(kCycle[5]));
    b.on_commit(2, static_cast<int32_t>(kCycle[6]));
    const int k = b.propose(2, ids, 0, 4);
    CHECK(k >= 2);
    CHECK(ids[0] == kCycle[7] && ids[1] == kCycle[8] && (k < 3 || ids[2] == kCycle[9]));
    CHECK(b.stats().hits >= static_cast<uint64_t>(k));
    b.stop_writer();
    // Prefix change -> gen_epoch bump -> every older entry for that file is stale-filtered (0.00 % stale).
    std::vector<int64_t> prompt_a2 = prompt_a;
    for (size_t i = 0; i < 64u; ++i) prompt_a2[2000u + i] = 7000 + (i % 16u); // edited repo text
    prompt_a2[10] += 1;                                                           // leading prefix changes
    const uint64_t key_a3 = w144e::RcuRepoTrieBridge::hash_tokens(prompt_a2.data(), 256u);
    CHECK(key_a3 != key_a);
    const uint16_t fa = b.slot_file(0);
    const uint16_t ep0 = b.file_epoch(fa);
    CHECK(b.on_prompt(0, 0xA1u, key_a3, prompt_a2.data(), prompt_a2.size()) == fa);
    CHECK(b.stats().bumps == 1u);
    CHECK(b.drain_writer() > 0u); // publishes the bump
    CHECK(b.file_epoch(fa) == ep0 + 1u);
    // The OLD cycle entries are now stale: a lookup that would have hit is filtered, never emitted.
    {
        const uint64_t stale0 = b.stats().stale_filtered;
        const uint64_t hits0 = b.stats().hits;
        b.on_commit(1, static_cast<int32_t>(kCycle[7]));
        b.on_commit(1, static_cast<int32_t>(kCycle[8]));
        int32_t ids2[4] = {};
        const int k2 = b.propose(1, ids2, 0, 4); // (c7, c8) -> c9 existed before the edit
        CHECK(k2 == 0);
        CHECK(b.stats().stale_filtered > stale0);
        CHECK(b.stats().hits == hits0);
        // The unpublished commits above now carry the NEW epoch: publish (c7,c8)->c9 and (c8,c9)->c10,
        // then step slot 1 back onto (c7,c8) so propose() hits the new epoch 2 entries (not stale epoch 1).
        CHECK(b.drain_writer() > 0u);
        b.on_commit(1, static_cast<int32_t>(kCycle[9]));
        b.on_commit(1, static_cast<int32_t>(kCycle[10]));
        b.drain_writer();
        b.on_commit(1, static_cast<int32_t>(kCycle[7]));
        b.on_commit(1, static_cast<int32_t>(kCycle[8]));
        int32_t ids3[4] = {};
        CHECK(b.propose(1, ids3, 0, 4) >= 2 && ids3[0] == kCycle[9] && ids3[1] == kCycle[10]);
    }
    // Every proposal still passes the exact-verify contract (TVD=0 even for 100 % poisoned drafts).
    for (int i = 0; i < 2000; ++i) {
        const int32_t poison = (i % 3u == 0u) ? -1 : 2999 + i;
        const auto r = w144e::verify_draft_token_tvd0(true, poison, 1234);
        CHECK(r.emitted_token == 1234);
        CHECK(r.accepted == (poison == 1234));
    }
    // 0 heap allocations on the hot path (on_commit + propose) after warm-up.
    {
        b.on_commit(3, static_cast<int32_t>(kCycle[1]));
        int32_t warm[4] = {};
        (void)b.propose(3, warm, 0, 4);
        g_alloc_count.store(0u, std::memory_order_relaxed);
        g_count_allocs.store(true, std::memory_order_relaxed);
        for (int i = 0; i < 10000; ++i) {
            b.on_commit(3, static_cast<int32_t>(kCycle[i % 16u]));
            int32_t tmp[4] = {};
            (void)b.propose(3, tmp, 0, 4);
        }
        g_count_allocs.store(false, std::memory_order_relaxed);
        CHECK(g_alloc_count.load() == 0u);
    }
    CHECK(b.drain_writer() > 0u);
    // 3 readers + 1 writer concurrently (RCU contract): readers use their own reader ids and slots.
    {
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> reader_hits{0};
        auto reader = [&](int rid, int slot) {
            int32_t tmp[4] = {};
            while (!stop.load(std::memory_order_acquire)) {
                const int n = b.propose_with_reader(rid, slot, tmp, 0, 4);
                reader_hits.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
            }
        };
        std::thread r1(reader, 2, 0), r2(reader, 3, 1), r3(reader, 4, 2);
        for (int i = 0; i < 4000; ++i) {
            b.on_commit(3, static_cast<int32_t>(kCycle[(i * 7) % 16u]));
            if ((i % 16u) == 0u) b.drain_writer(); // the single writer publishes while readers look up
        }
        stop.store(true, std::memory_order_release);
        r1.join();
        r2.join();
        r3.join();
        CHECK(reader_hits.load() > 0u);
    }
    b.drain_writer();
    const auto st = b.stats();
    CHECK(st.armed && st.publishes > 0u && st.hits > 0u && st.lookups > 0u && st.stale_filtered > 0u);
    std::printf("[OK] rcu_bridge: cap=%.2f MiB ws=%.2f peak=%.2f margin=%.2f budget=%zu B | publishes=%llu "
                "hits=%llu lookups=%llu stale_filtered=%llu bumps=%llu dropped=%llu files=%zu | "
                "hot_path_allocs=0 readers=3 writer=1\n",
                dec.effective_cap_mib, dec.working_set_mib, dec.peak_ws_mib, dec.margin_mib, st.budget_bytes,
                (unsigned long long)st.publishes, (unsigned long long)st.hits, (unsigned long long)st.lookups,
                (unsigned long long)st.stale_filtered, (unsigned long long)st.bumps,
                (unsigned long long)st.dropped, st.files_used);
}

// ---------------------------------------------------------------------------
// E. LIVE zero-sync wiring: runner + drafter + bridge (hybrid + RCU through the W137-B channel)
// ---------------------------------------------------------------------------
struct ZsResult {
    std::vector<std::vector<int64_t>> emitted;
    uint64_t zs_steps = 0, zs_fused = 0, publish_calls = 0, k0_steps = 0;
    uint64_t hybrid_armed = 0, hybrid_fused = 0, steps_injected = 0, steps_eligible = 0;
    uint64_t rcu_armed = 0, rcu_fused = 0, rcu_accepted = 0, rcu_backoffs = 0;
    uint64_t t_vc_wins = 0, t_probes = 0, t_mtp_wins = 0;
    double p_vc0 = 0, p_mtp0 = 0;
    int n_vc0 = 0, n_mtp0 = 0;
    uint64_t k0_skips = 0;
};

// hybrid_on: W144-B hybrid fill through the zero-sync channel. rcu_on: W144-E RCU repo-trie.
// k0_on: certified K=0 host path with RCU augmentation. cycle_tokens: how much cycle text the
// prompts carry (large -> the W143-A suffix index is strong; small -> only the cross-agent RCU
// repo trie knows the continuation).
ZsResult run_live_zero_sync(bool hybrid_on, bool rcu_on, bool k0_on, int cycle_tokens, int max_new) {
    ModelBackend be;
    be.default_max_new = max_new;
    be.verify_sleep_us = 150; // lets the real background writer publish between decode steps
    w143a::VCacheGrammarDrafter drafter;
    {
        w143a::VCacheGrammarDrafter::Config cfg;
        cfg.enabled = true;
        cfg.k0_enabled = k0_on;
        cfg.k0.enabled = k0_on;
        cfg.spawn_worker = false;
        cfg.suffix_min_count = 2;
        cfg.suffix_long_ctx = 6;
        cfg.suffix_min_conf = 0.30;
        cfg.hybrid_enabled = hybrid_on;
        cfg.hybrid.enabled = hybrid_on;
        cfg.hybrid.margin = 0.0;
        cfg.hybrid.min_samples = 2;
        cfg.hybrid.bootstrap_samples = 4;
        cfg.hybrid.probe_every = 2;
        cfg.hybrid.explore_every = 8;
        cfg.k0.ema_floor = 0.1;
        cfg.k0.min_draft_k = 1;
        cfg.k0.min_confidence = 0.3;
        cfg.k0.domain_gate = false;
        drafter.start(cfg);
    }
    w144e::RcuRepoTrieBridge bridge;
    if (rcu_on) {
        w144e::VcacheRcuBudgetRequest req{};
        req.requested_cap_mib = w144e::kRcuOptimalSharedCapMiB;
        req.w143a_base_mib = w144e::kW143ABaseSharedMiB;
        req.mode = w144e::RcuUpdateMode::Delta10Pct;
        CHECK(bridge.arm(req, 8u * 1024u * 1024u, 512u * 1024u).ok);
        bridge.start_writer(0);
    }
    be.drafter = (hybrid_on || k0_on) ? &drafter : nullptr;
    using Runner = HeteroStreamBatchRunner<ModelBackend>;
    Runner::Options opt{};
    opt.slot_cap = be.slot_cap();
    opt.max_slots = 4;
    opt.studio_mode = opt.b4_studio_turbo = true; // Batch-MTP verify path (zero-sync steps)
    opt.coalesce_ms_override = 0;
    Runner runner(be, opt);
    runner.set_vcache_drafter((hybrid_on || k0_on) ? &drafter : nullptr);
    runner.set_rcu_repo_trie(rcu_on ? &bridge : nullptr);
    // Two agents on the same repo (same prompt -> same cycle offset) + one on another repo
    // (different prompt -> different offset): cross-agent n-grams still help (shared cycle ring).
    std::vector<int64_t> pa = make_prompt(3000u, 11u);
    std::vector<int64_t> pb = make_prompt(2600u, 12u);
    for (int i = 0; i < cycle_tokens; ++i) pa[2000u + static_cast<size_t>(i)] = kCycle[i % 16u];
    for (int i = 0; i < cycle_tokens; ++i) pb[1500u + static_cast<size_t>(i)] = kCycle[(i + 6) % 16u];
    const std::vector<int64_t>* prompts[3] = {&pa, &pa, &pb};
    std::shared_ptr<SlotMailbox> boxes[3];
    for (int i = 0; i < 3; ++i) {
        Runner::Request r{};
        r.rid = i + 2;
        r.prompt = *prompts[i];
        r.prompt.push_back(kEos + 1);
        r.max_new = max_new;
        r.params.temperature = 0;
        r.params.repetition_penalty = 1;
        r.effort_plan.effective_effort = "max";
        r.has_tools = true; // Json domain -> hybrid / K0 may certify
        r.eos_id = kEos;
        r.session_id = (i == 2) ? "repo-b" : "repo-a";
        CHECK(runner.submit(std::move(r), boxes[i]));
    }
    runner.start();
    for (int i = 0; i < 3; ++i) drain_mailbox<Runner>(boxes[i], 4 * max_new + 16, 3000ms);
    runner.stop();
    for (int i = 0; i < 3; ++i) CHECK(boxes[i]->finished());
    if (rcu_on) bridge.stop_writer();
    ZsResult z;
    z.emitted = be.emitted_by_slot;
    z.zs_steps = be.zs_steps;
    z.zs_fused = be.zs_trie_fused;
    z.publish_calls = be.publish_calls;
    z.k0_steps = be.k0_steps;
    const auto wz = runner.w145b_zero_sync_stats();
    z.hybrid_armed = wz.hybrid_armed_rows;
    z.hybrid_fused = wz.hybrid_fused_rows;
    z.steps_injected = wz.steps_injected;
    z.steps_eligible = wz.steps_eligible;
    z.t_vc_wins = w143a::telemetry().hybrid_vc_wins.load();
    z.t_probes = w143a::telemetry().hybrid_probes.load();
    z.t_mtp_wins = w143a::telemetry().hybrid_mtp_wins.load();
    z.p_vc0 = drafter.hybrid_state(0).p_vc;
    z.p_mtp0 = drafter.hybrid_state(0).p_mtp;
    z.n_vc0 = drafter.hybrid_state(0).n_vc;
    z.n_mtp0 = drafter.hybrid_state(0).n_mtp;
    z.k0_skips = w143a::telemetry().k0_skips.load();
    if (rcu_on) {
        const auto st = bridge.stats();
        z.rcu_armed = st.zs_armed_rows;
        z.rcu_fused = st.zs_fused_rows;
        z.rcu_accepted = st.zs_rcu_accepted;
        z.rcu_backoffs = st.backoffs;
    }
    w143a::telemetry().hybrid_vc_wins.store(0);
    w143a::telemetry().hybrid_probes.store(0);
    w143a::telemetry().hybrid_mtp_wins.store(0);
    w143a::telemetry().k0_skips.store(0);
    drafter.stop();
    return z;
}

void test_runner_zero_sync_live() {
    // Legacy: nothing armed -> the modelled engine never receives a trie override; pure FastMTP.
    const ZsResult off = run_live_zero_sync(false, false, false, 128, 40);
    CHECK(off.zs_steps > 0u && off.zs_fused == 0u && off.publish_calls == 0u && off.steps_injected == 0u);
    CHECK(off.steps_eligible > 0u); // the runner recognises the zero-sync-capable engine
    // Hybrid ON (W144-B) through the zero-sync channel (strong W143-A suffix index).
    const ZsResult hy = run_live_zero_sync(true, false, false, 128, 40);
    CHECK(hy.zs_steps > 0u && hy.publish_calls > 0u);
    CHECK_MSG(hy.hybrid_armed > 0u, "W144-B hybrid candidates published pre-MTP");
    CHECK_MSG(hy.hybrid_fused > 0u, "engine fused the V-Cache front on zero-sync steps");
    CHECK(hy.zs_fused == hy.hybrid_fused + hy.rcu_fused); // every fusion is attributed to a host row
    CHECK(hy.t_vc_wins + hy.t_probes > 0u); // the counters the soak reported as 0 are live now
    CHECK(hy.n_vc0 > 0 && hy.n_mtp0 > 0);   // note_hybrid_verify fed BOTH EMAs on zero-sync steps
    CHECK(hy.p_vc0 > hy.p_mtp0);            // host drafts beat the (always wrong) FastMTP
    // Hybrid + RCU (W144-E): a weak suffix index, so the cross-agent repo trie supplies the tail.
    const ZsResult hr = run_live_zero_sync(true, true, false, 20, 40);
    CHECK(hr.hybrid_armed > 0u && hr.hybrid_fused > 0u);
    CHECK_MSG(hr.rcu_armed > 0u, "RCU repo-trie candidates published through the zero-sync channel");
    CHECK_MSG(hr.rcu_fused > 0u, "engine fused an RCU front on zero-sync steps");
    CHECK(hr.rcu_accepted > 0u); // cross-agent repo n-grams were accepted by the exact verify
    CHECK(hr.zs_fused == hr.hybrid_fused + hr.rcu_fused);
    // RCU only (hybrid OFF): the trie alone feeds the channel, gated behind its own flag.
    const ZsResult ro = run_live_zero_sync(false, true, false, 20, 40);
    CHECK(ro.rcu_armed > 0u && ro.rcu_fused > 0u && ro.rcu_accepted > 0u);
    CHECK(ro.hybrid_armed == 0u && ro.hybrid_fused == 0u);
    CHECK(ro.t_vc_wins + ro.t_probes + ro.t_mtp_wins == 0u); // hybrid OFF: no hybrid decisions at all
    // K=0 host path with RCU augmentation (cross-agent repo fallback on the certified-K0 site).
    const ZsResult k0 = run_live_zero_sync(false, true, true, 20, 40);
    CHECK(k0.k0_skips > 0u && k0.k0_steps > 0u);
    // TVD=0 end to end: emitted streams are bit-identical whatever draft source fired.
    for (const ZsResult* z : {&hy, &hr, &ro, &k0}) {
        CHECK(z->emitted.size() == off.emitted.size());
        for (size_t i = 0; i < z->emitted.size(); ++i) {
            CHECK_MSG(z->emitted[i] == off.emitted[i], "slot " + std::to_string(i) + " stream differs");
        }
    }
    std::printf("[OK] runner_zero_sync_live: zs_steps=%llu fused(legacy)=%llu publishes(legacy)=%llu | hybrid "
                "armed=%llu fused=%llu vc_wins+probes=%llu n_vc=%d n_mtp=%d p_vc=%.3f p_mtp=%.3f | hybrid+rcu "
                "armed=%llu fused=%llu rcu_armed=%llu rcu_fused=%llu rcu_acc=%llu | rcu-only armed=%llu fused=%llu "
                "acc=%llu backoffs=%llu | k0_skips=%llu k0_steps=%llu | streams bit-identical ON vs OFF\n",
                (unsigned long long)off.zs_steps, (unsigned long long)off.zs_fused,
                (unsigned long long)off.publish_calls, (unsigned long long)hy.hybrid_armed,
                (unsigned long long)hy.hybrid_fused, (unsigned long long)(hy.t_vc_wins + hy.t_probes),
                hy.n_vc0, hy.n_mtp0, hy.p_vc0, hy.p_mtp0, (unsigned long long)hr.hybrid_armed,
                (unsigned long long)hr.hybrid_fused, (unsigned long long)hr.rcu_armed,
                (unsigned long long)hr.rcu_fused, (unsigned long long)hr.rcu_accepted,
                (unsigned long long)ro.rcu_armed, (unsigned long long)ro.rcu_fused,
                (unsigned long long)ro.rcu_accepted, (unsigned long long)ro.rcu_backoffs,
                (unsigned long long)k0.k0_skips, (unsigned long long)k0.k0_steps);
}

// ---------------------------------------------------------------------------
// Settings registry
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    const hf::settings::Spec* fsm = nullptr;
    const hf::settings::Spec* rcu = nullptr;
    for (const auto& sp : specs) {
        if (!seen.insert(sp.name).second) ++dupes;
        const std::string name(sp.name);
        if (name == "NEFON_BATCH_COW_INTERLEAVE_FSM") fsm = &sp;
        if (name == "NEFON_B4_VCACHE_SHARED_RCU_TRIE") rcu = &sp;
    }
    CHECK(dupes == 0);
    CHECK(fsm != nullptr && fsm->type == hf::settings::Type::Bool && std::string(fsm->default_value) == "0");
    CHECK(rcu != nullptr && rcu->type == hf::settings::Type::Bool && std::string(rcu->default_value) == "0");
    CHECK(!parse_batch_cow_interleave_fsm_env(nullptr) && !parse_batch_cow_interleave_fsm_env("0") &&
          !parse_batch_cow_interleave_fsm_env(""));
    CHECK(parse_batch_cow_interleave_fsm_env("1") && parse_batch_cow_interleave_fsm_env("true") &&
          parse_batch_cow_interleave_fsm_env("on"));
    CHECK(!parse_b4_vcache_shared_rcu_trie_env(nullptr) && parse_b4_vcache_shared_rcu_trie_env("1"));
    std::printf("[OK] settings_registry: total=%zu dupes=%d (NEFON_BATCH_COW_INTERLEAVE_FSM Bool \"0\")\n",
                specs.size(), dupes);
}

} // namespace

int main() {
    // The runner's legacy zero-sync / splice / fusion switches read the environment once: make
    // sure none of them leaks into this CPU model (the test arms the model engine explicitly).
    for (const char* var : {"NEFON_B4_SPECSPLICE_K4", "NEFON_B4_ZERO_SYNC_TRIE_FUSION",
                            "NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE", "NEFON_B4_ZERO_SYNC_DRAFT_VERIFY",
                            "NEFON_B4_THREEWAY_DRAFT_FUSION", "NEFON_B4_SPECSPLICE_SKIP_MTP_WITH_EMA",
                            "NEFON_B4_VCACHE_ACCEPT_GATED_HYBRID", "NEFON_B4_VCACHE_GRAMMAR_DRAFTER",
                            "NEFON_B4_VCACHE_K0_MTP_BYPASS"}) unsetenv(var);
    test_settings_registry();
    test_fsm_unit();
    test_fsm_adversarial(2200);
    test_runner_cow_fsm_live();
    test_rcu_bridge();
    test_runner_zero_sync_live();
    std::printf("%s: checks=%d failures=%d\n", g_failures == 0 ? "W145-B PASS" : "W145-B FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
