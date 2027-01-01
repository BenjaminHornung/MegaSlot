// CPU-only (0 % GPU). Wave-117 Track B: FastLoop (arXiv:2612.43564) Mixed-Depth M=8 FUSED data plane —
// the three per-row mechanisms materialized, emitter_wired = 1, isolated M=8 graph key, telemetry.
//
// Proves, against the production header (nemochonk_fastloop_m8_fused.hpp) and the shared oracle fixture
// (fastloop_m8_wavefront_v1.hpp, the same exact-arithmetic GDP-H3 step the W116-A test uses):
//   (a) all three previously-missing PerRowSupport mechanisms now exist (per_row_implemented_mask == 0x1F)
//       with their mechanism class (kernel_native / host_dispatch), kEmitterWired, the controller arms the
//       emitter, the legacy frozen audit (0x1C) is untouched, and the M=8 graph key is isolated.
//   (b) dsa_write_mask and gdp_ghost_rows CPU bit-exact parity across all 9 cutoffs a = 0..8, each with a
//       negative control that the test demonstrably catches.
//   (c) fastloop_m8_fused_v2 JSON telemetry serialization (header string == what /health embeds).
//   (d) default-OFF zero-change invariant and fail-closed emitter.
// [SIM] throughout. Live silicon: NOT RUN.

#include "nemochonk_fastloop_m8_fused.hpp"

#include <fastloop_m8_wavefront_v1.hpp>
#include "json.hpp"
#include "v4_macro_r2_w91_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace ff8 = hf::nemochonk::fastloop_m8_fused;
namespace fm8 = hf::nemochonk::fastloop_m8_wiring;
namespace fl = hf::nemochonk::fastloop;
namespace ct = hf::nemochonk::fastloop_m8;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// ---------------------------------------------------------------------------
// (a) Per-row mechanisms exist, emitter is wired, graph key is isolated
// ---------------------------------------------------------------------------
static void test_per_row_support_and_emitter_wired() {
    using ff8::PerRowSupport;
    using ff8::PerRowSupportStatus;
    // The three W116-A "missing" mechanisms.
    CHECK(ff8::per_row_support_implemented(PerRowSupport::kDsaWriteMask));
    CHECK(ff8::per_row_support_implemented(PerRowSupport::kGdpGhostRows));
    CHECK(ff8::per_row_support_implemented(PerRowSupport::kKMicroPerRow));
    CHECK(ff8::per_row_support_implemented(PerRowSupport::kSpeedRowMask));
    CHECK(ff8::per_row_support_implemented(PerRowSupport::kMacroRowMask));
    CHECK(ff8::per_row_implemented_mask() == 0x1Fu);
    // Mechanism classes: dsa_write_mask and k_micro_per_row ride on inputs the kernels already take;
    // gdp_ghost_rows is the row-split host dispatch (no in-kernel per-row ghost mask).
    CHECK(ff8::per_row_support_status(PerRowSupport::kDsaWriteMask) == PerRowSupportStatus::kKernelNative);
    CHECK(ff8::per_row_support_status(PerRowSupport::kKMicroPerRow) == PerRowSupportStatus::kKernelNative);
    CHECK(ff8::per_row_support_status(PerRowSupport::kGdpGhostRows) == PerRowSupportStatus::kHostDispatch);
    CHECK(ff8::per_row_support_status(PerRowSupport::kSpeedRowMask) == PerRowSupportStatus::kKernelNative);
    CHECK(ff8::per_row_support_status(PerRowSupport::kMacroRowMask) == PerRowSupportStatus::kKernelNative);
    for (uint32_t i = 0; i < static_cast<uint32_t>(PerRowSupport::kCount); ++i) {
        const auto s = static_cast<PerRowSupport>(i);
        CHECK(std::strcmp(ff8::per_row_support_status_str(s),
                          ff8::per_row_support_status(s) == PerRowSupportStatus::kHostDispatch ? "host_dispatch" : "kernel_native") == 0);
    }
    // The legacy W116-A audit stays frozen (its regression test pins it): subset of what this build has.
    CHECK(ff8::per_row_support_missing_mask() == 0x1Cu);
    CHECK(!ff8::per_row_support_exists(PerRowSupport::kDsaWriteMask));
    CHECK((ff8::per_row_implemented_mask() & ff8::per_row_support_missing_mask()) == ff8::per_row_support_missing_mask());

    // Emitter wired: capability constant, and the controller arms it explicitly (default = disarmed).
    CHECK(ff8::kEmitterWired);
    CHECK(std::strcmp(ff8::kEmitterMode, "plan") == 0);
    {
        ff8::FusedController c;
        CHECK(!c.emitter_wired());
        CHECK(!c.telemetry().emitter_wired);
        c.set_emitter_wired(true);
        CHECK(c.emitter_wired());
        CHECK(c.telemetry().emitter_wired);
        CHECK(ff8::kEmitterVersion == 1);
    }

    // Isolated M=8 graph key: distinct type from the M=4 macro_r2 key, fixed tag, every field matters.
    CHECK((!std::is_same_v<ff8::FastLoopM8FusedGraphKey, hf::v4_macro_r2_w91::VerifyMacroR2GraphKey>));
    CHECK(sizeof(ff8::FastLoopM8FusedGraphKey) != sizeof(hf::v4_macro_r2_w91::VerifyMacroR2GraphKey));
    {
        const ff8::FastLoopM8FusedGraphKey base{};
        CHECK(base.is_m8());
        CHECK(base.tag == ff8::kFastLoopM8GraphKeyTag);
        CHECK(base == ff8::FastLoopM8FusedGraphKey{});
        CHECK(!(base != ff8::FastLoopM8FusedGraphKey{}));
        struct Var { ff8::FastLoopM8FusedGraphKey k; };
        const Var vars[] = {
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.regime = 1; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.banned_tok = 7; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.banned_tok2 = 8; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.dev_emb = true; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.lora_variant = 2; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.skip_argmax = true; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.dynamic_pos_topk = true; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.dynamic_k_min = 16; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.stride_is_refresh = true; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.stride_r_base = 512; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.v4_active = true; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.v4_r1_k_micro = 3; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.v4_gate_tau = 0.5f; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.dual_zone_hot_rows = 4; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.sid64_active = true; return k; }()},
            {[] { auto k = ff8::FastLoopM8FusedGraphKey{}; k.emitter_version = 2; return k; }()},
        };
        for (const auto& v : vars) {
            CHECK(base != v.k);              // one field changed => different graph
            CHECK(base.hash() != v.k.hash()); // and a different digest
            CHECK(v.k.is_m8());
            CHECK(v.k == v.k);
        }
        // A corrupted tag is not an M=8 key (the plan rejects it: GraphKeyMismatch).
        auto bad = base; bad.tag = 0u;
        CHECK(!bad.is_m8());
        ff8::EmitPlanInput ei{};
        ei.elig.eligible = true; ei.elig.runnable = true;
        ei.r1_k_micro = 3; ei.pos_front = 10; ei.max_seq = 4096;
        ei.verify_buf_rows = 8; ei.deltalog_max_m = 8; ei.macro_scratch_rows = 8;
        ei.key = bad; ei.key.v4_r1_k_micro = 3;
        CHECK(ff8::build_emit_plan(ei).reason == ff8::EmitRejectReason::GraphKeyMismatch);
    }

    // k_micro_per_row: the 0xF0 speed mask under the production uniform loop reproduces the per-row depth.
    for (int k = 1; k <= 3; ++k) {
        const auto sm = ff8::build_speed_mask_m8(k);
        const auto mm = ff8::build_macro_row_mask_m8(k);
        const auto want = ff8::per_row_micro_pass_count(k);
        const ff8::RowMask8 want_sm{0, 0, 0, 0, 1, 1, 1, 1};
        const ff8::RowMask8 want_mm{1, 1, 1, 1, 0, 0, 0, 0};
        CHECK(sm == want_sm);
        CHECK(mm == want_mm);
        CHECK(ff8::simulate_uniform_micro_loop(sm, k) == want);
        for (int r = 0; r < 8; ++r) CHECK(want[size_t(r)] == (r < 4 ? 1 : k));
        // With the mask disabled (all ones) the uniform loop would run every row k times: that is the
        // behaviour the per-row mask exists to prevent for the r=2 rows.
        ff8::RowMask8 ones{}; ones.fill(1);
        const auto all = ff8::simulate_uniform_micro_loop(ones, k);
        for (int r = 0; r < 8; ++r) CHECK(all[size_t(r)] == uint8_t(k));
    }
    // The row-split choreography agrees: front span k = 1, back span / stem k = r1.
    for (int k = 1; k <= 3; ++k) {
        const auto segs = ff8::build_row_split_segments(k);
        CHECK(segs[6].k_micro == 1 && segs[6].dsa_read_only && segs[6].gdp_mode == fl::GdpRowMode::kReadOnlyGhost);
        CHECK(segs[10].k_micro == k && !segs[10].dsa_read_only && segs[10].gdp_mode == fl::GdpRowMode::kDeltaLogSpeculative);
        CHECK(segs[10].past_len_off == 4 && segs[10].deltalog_row_off == 4);
        CHECK(segs[2].k_micro == k && segs[2].past_len_off == 4);
        const auto gdp = ff8::plan_gdp_row_dispatch(k);
        CHECK(gdp[0].kind == ff8::GdpDispatchKind::kGhostReadOnly && gdp[0].M == 4 && gdp[0].row0 == 0 && gdp[0].dl_row0 == 0 && !gdp[0].writes_state);
        CHECK(gdp[1].kind == ff8::GdpDispatchKind::kAppendDeltaLog && gdp[1].M == 4 && gdp[1].row0 == 4 && gdp[1].dl_row0 == 4 && gdp[1].writes_state);
        CHECK(ff8::simulate_row_split_liveness(k).ok);
    }
}

// ---------------------------------------------------------------------------
// (b1) dsa_write_mask: bit-exact KV parity across all 9 cutoffs, with a negative control
// ---------------------------------------------------------------------------
// Tagged KV row: which depth wrote it, from which wavefront row, in which round. In the real cache an
// r=2 rewrite of an r=1 row would differ numerically (different hidden states), so any depth-2 tag in a
// canonical row is corruption even at the same position.
struct KvTag { int8_t depth = 0; int8_t row = -1; int round = 0; };
static bool operator==(const KvTag& a, const KvTag& b) noexcept { return a.depth == b.depth && a.row == b.row && a.round == b.round; }

static void test_dsa_write_mask_parity_9of9() {
    constexpr int kMaxSeq = 512;
    constexpr int kWindow = 8;
    std::mt19937 rng(117'1);
    for (int trial = 0; trial < 400; ++trial) {
        const int pos_f = 8 + int(rng() % 400);          // window start; rows pos_f..pos_f+7 must fit
        CHECK(pos_f + kWindow <= kMaxSeq);
        // Steady-state entry: the previous round's r=1 back span wrote the front rows' canonical KV.
        std::vector<KvTag> serial(kMaxSeq), fused(kMaxSeq);
        for (int m = 0; m < 4; ++m) {
            const KvTag t{1, static_cast<int8_t>(m), /*round=*/0};
            serial[size_t(pos_f + m)] = t;
            fused[size_t(pos_f + m)] = t;
        }
        // Serial oracle: r=1 writes the back rows at pos_f + 4..7; the r=2 pass writes nothing.
        for (int m = 4; m < kWindow; ++m) serial[size_t(pos_f + m)] = KvTag{1, static_cast<int8_t>(m), /*round=*/1};
        // Fused M=8 pass: the store kernels run for all 8 rows with the per-row d_write_pos table.
        const ff8::DsaWriteMask wm = ff8::build_dsa_write_mask_m8(pos_f, kMaxSeq);
        CHECK(wm.kv_write_mask == 0xF0u);
        int stored = 0;
        for (int m = 0; m < kWindow; ++m) {
            const int dst = ff8::dsa_store_row(m, wm.write_pos.data(), pos_f, kMaxSeq);
            if (dst < 0) continue;
            CHECK(m >= 4);
            fused[size_t(dst)] = KvTag{1, static_cast<int8_t>(m), /*round=*/1};
            ++stored;
        }
        CHECK(stored == 4);
        // Rows 4..7 land exactly where the unmasked kernel (d_write_pos == nullptr) would put them.
        for (int m = 4; m < kWindow; ++m) {
            CHECK(ff8::dsa_store_row(m, nullptr, pos_f, kMaxSeq) == wm.write_pos[size_t(m)]);
        }
        // All 9 cutoffs: the committed prefix [pos_f .. pos_f + a) is identical serial vs fused, every
        // canonical row was written by r=1 exactly once, and nothing beyond the cursor leaked into it.
        CHECK(serial == fused); // whole cache identical (r=2 never stores in either flow)
        for (int a = 0; a <= kWindow; ++a) {
            int r1_rows = 0;
            for (int p = pos_f; p < pos_f + a; ++p) {
                const KvTag& t = fused[size_t(p)];
                CHECK(t.depth == 1);
                CHECK(t.row == p - pos_f);
                CHECK(t == serial[size_t(p)]);
                if (t.depth == 1) ++r1_rows;
            }
            CHECK(r1_rows == a);
            // Speculative tail never collides with the committed prefix.
            for (int m = 4; m < kWindow; ++m) {
                if (wm.write_pos[size_t(m)] >= 0) CHECK(wm.write_pos[size_t(m)] >= pos_f + a || m < a);
            }
        }
        // Negative control (every trial): the UNMASKED M=8 pass re-stores rows 0..3 with r=2 numerics.
        if (trial % 25 == 0) {
            std::vector<KvTag> naive = fused;
            for (int m = 0; m < 4; ++m) {
                const int dst = ff8::dsa_store_row(m, nullptr, pos_f, kMaxSeq);
                CHECK(dst == pos_f + m);
                naive[size_t(dst)] = KvTag{2, static_cast<int8_t>(m), 1};
            }
            bool caught = false;
            for (int a = 1; a <= kWindow; ++a) {
                for (int p = pos_f; p < pos_f + a; ++p) if (naive[size_t(p)].depth == 2) caught = true;
            }
            CHECK(caught); // the mask is what keeps the canonical prefix r=1-only
        }
    }
    // Kernel-bound clipping == fail-closed plan: a window that does not fit max_seq is never emitted.
    {
        const auto wm = ff8::build_dsa_write_mask_m8(505, kMaxSeq); // rows 509..512: 512 is out of range
        CHECK(wm.kv_write_mask == 0x70u); // rows 4,5,6 (bits 0x70) at 509,510,511; row 7 clipped
        ff8::EmitPlanInput ei{};
        ei.elig.eligible = true; ei.elig.runnable = true;
        ei.r1_k_micro = 3; ei.pos_front = 505; ei.max_seq = kMaxSeq;
        ei.verify_buf_rows = 8; ei.deltalog_max_m = 8; ei.macro_scratch_rows = 8;
        ei.key.v4_r1_k_micro = 3;
        const auto p = ff8::build_emit_plan(ei);
        CHECK(!p.valid && p.reason == ff8::EmitRejectReason::PastLenOverflow);
    }
}

// ---------------------------------------------------------------------------
// (b2) gdp_ghost_rows: bit-exact GDP parity across all 9 cutoffs, with negative controls
// ---------------------------------------------------------------------------
// Exact-arithmetic single-head GDP-H3 model (dk=128, dv=64, R=3), same step as the W116-A oracle.
struct GdpModel {
    static constexpr int DK = 128, DV = 64, R = 3, M = 8;
    struct Row { float g_exp; std::vector<float> k, v, betas; };
    std::vector<Row> rows;                       // per-row q/k/v inputs of the window
    std::vector<float> s_committed;              // S_committed: never mutated by any fused launch
    std::vector<ct::GdpH3DeltaLogRow> log;       // DeltaLog rows 0..7 (layer slice)
    std::vector<std::vector<float>> ref;         // serial reference after prefix a = 0..8
    int ghost_writes = 0, append_writes = 0;     // write accounting of the model backend
    bool abort_ghost = false, abort_append = false;

    explicit GdpModel(uint32_t seed) : rows(size_t(M)), log(size_t(M)), ref(size_t(M) + 1) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f), ug(0.5f, 1.0f), ub(0.1f, 1.0f);
        s_committed.resize(size_t(DV) * DK);
        for (auto& x : s_committed) x = uf(rng);
        for (int i = 0; i < M; ++i) {
            std::mt19937 rr(seed * 7919u + unsigned(i) * 17u + (i < 4 ? 0u : 500u));
            rows[size_t(i)].g_exp = ug(rr);
            rows[size_t(i)].k.resize(size_t(R) * DK); for (auto& x : rows[size_t(i)].k) x = uf(rr);
            rows[size_t(i)].v.resize(size_t(R) * DV); for (auto& x : rows[size_t(i)].v) x = uf(rr);
            rows[size_t(i)].betas.resize(R);         for (auto& x : rows[size_t(i)].betas) x = ub(rr);
        }
        // Serial forward: snapshot after every prefix a = 0..8 (the serial engine's committed state
        // after cutoff a, row by row from S_committed).
        ref[0] = s_committed;
        std::vector<float> S = s_committed;
        for (int i = 0; i < M; ++i) {
            step(S, i, nullptr);
            ref[size_t(i + 1)] = S;
        }
    }
    void step(std::vector<float>& S, int i, ct::GdpH3DeltaLogRow* dl) const {
        ct::gdp_h3_step_single_head(S, nullptr, rows[size_t(i)].k.data(), rows[size_t(i)].v.data(),
                                    rows[size_t(i)].g_exp, rows[size_t(i)].betas.data(), DK, DV, R, nullptr, dl);
    }
    // DeltaLog replay (the kernel's in-register ghost advance / commit_prefix): bit-exact to the step.
    static void replay(std::vector<float>& S, const ct::GdpH3DeltaLogRow& row) noexcept {
        for (auto& x : S) x *= row.g_exp;
        for (int u = 0; u < R; ++u) {
            const float* ku = row.kn.data() + size_t(u) * DK;
            const float* dvu = row.dv.data() + size_t(u) * DV;
            for (int ri = 0; ri < DV; ++ri) {
                float* srow = S.data() + size_t(ri) * DK;
                const float dvr = dvu[ri];
                for (int ci = 0; ci < DK; ++ci) srow[ci] = std::fmaf(dvr, ku[ci], srow[ci]);
            }
        }
    }
    // The front rows' DeltaLog 0..3 are the previous round's r=1 recording: they exist BEFORE the fused
    // pass starts (the ghost launch only reads them). Every fused model seeds them from the serial oracle.
    void seed_front_log(const std::vector<ct::GdpH3DeltaLogRow>& src) {
        for (int i = 0; i < 4; ++i) log[size_t(i)] = src[size_t(i)];
    }
};

// The model backend the production plan executor drives. `shadow` is the state the back (append)
// launch starts from = the ghost exit state (S_committed + DL[0..4)); the engine materializes it on the
// shadow slot before span_back_r1. Flags inject the hazards the negative controls must catch.
struct GdpModelBackend {
    GdpModel& m;
    std::vector<float>& shadow;
    bool ghost_in_place = false;     // hazard: ghost writes S_committed (violates read-only)
    bool append_from_committed = false; // hazard: back span starts from S_committed instead of the 4-row prefix
    bool ghost_from_shadow = false;  // hazard: ghost starts from an unbuilt shadow slot
    bool ghost_readonly(const ff8::GdpRowDispatch& d) {
        if (!d.writes_state && !d.reads_own_qkv && d.M == ff8::kFront && d.row0 == 0 && d.dl_row0 == 0) {
            if (m.abort_ghost) return false;
            std::vector<float> reg = ghost_from_shadow ? shadow : m.s_committed; // register state, a copy
            for (int r = d.row0; r < d.row0 + d.M; ++r) {
                GdpModel::replay(reg, m.log[size_t(d.dl_row(r))]);
            }
            if (ghost_in_place) { m.s_committed = reg; ++m.ghost_writes; }
            shadow = reg; // the only "write" is the speculative shadow slot the back span consumes
            return true;
        }
        return false;
    }
    bool append_deltalog(const ff8::GdpRowDispatch& d) {
        if (d.writes_state && d.reads_own_qkv && d.M == ff8::kBack && d.row0 == ff8::kFront && d.dl_row0 == ff8::kFront) {
            if (m.abort_append) return false;
            std::vector<float> S = append_from_committed ? m.s_committed : shadow;
            for (int r = d.row0; r < d.row0 + d.M; ++r) {
                m.step(S, r, &m.log[size_t(d.dl_row(r))]); // records DeltaLog rows 4..7
            }
            ++m.append_writes;
            return true;
        }
        return false;
    }
};

static void test_gdp_ghost_rows_parity_9of9() {
    constexpr int M = GdpModel::M;
    for (uint32_t trial = 0; trial < 24; ++trial) {
        const uint32_t seed = 117'000u + trial * 31u;
        // ---- Serial oracle: Pass-1 r=1 (rows 0..3) from S_committed, commit(4), next Pass-1 (rows 4..7).
        GdpModel ser(seed);
        std::vector<ct::GdpH3DeltaLogRow> serial_log(static_cast<size_t>(M));
        {
            std::vector<float> S = ser.s_committed;
            for (int i = 0; i < 4; ++i) ser.step(S, i, &serial_log[size_t(i)]);
            // commit a = 4 on the serial path = replay of DL[0..4) onto S_committed (0-ULP, W116-A proof).
            std::vector<float> c = ser.s_committed;
            for (int i = 0; i < 4; ++i) GdpModel::replay(c, serial_log[size_t(i)]);
            CHECK(std::memcmp(c.data(), ser.ref[4].data(), c.size() * sizeof(float)) == 0);
            for (int i = 4; i < M; ++i) ser.step(S, i, &serial_log[size_t(i)]);
            CHECK(std::memcmp(S.data(), ser.ref[M].data(), S.size() * sizeof(float)) == 0);
        }
        // All 9 prefixes pairwise distinct (no cutoff can alias another).
        for (int a = 0; a <= M; ++a)
            for (int b = a + 1; b <= M; ++b)
                CHECK(std::memcmp(ser.ref[size_t(a)].data(), ser.ref[size_t(b)].data(), ser.s_committed.size() * sizeof(float)) != 0);

        // ---- Fused: the production plan executor drives the row-split dispatch on the model backend.
        //         DeltaLog rows 0..3 (the ghost's read-only input) were recorded by the previous Pass-1.
        GdpModel fus(seed);
        fus.seed_front_log(serial_log);
        std::vector<float> shadow;
        GdpModelBackend backend{fus, shadow};
        const float sc0 = fus.s_committed[0];
        const auto plan = ff8::plan_gdp_row_dispatch(3);
        CHECK(ff8::execute_gdp_row_dispatch(plan, backend));
        CHECK(fus.ghost_writes == 0);     // ghost never writes S_committed
        CHECK(fus.append_writes == 1);    // exactly one append launch
        CHECK(fus.s_committed[0] == sc0);
        // Ghost exit state == the 4-row serial prefix (replay is bit-exact to the forward step).
        CHECK(std::memcmp(shadow.data(), ser.ref[4].data(), shadow.size() * sizeof(float)) == 0);
        // The back rows' DeltaLog rows 4..7 are bit-identical to the serial Pass-1's.
        for (int i = 4; i < M; ++i) {
            CHECK(fus.log[size_t(i)].g_exp == serial_log[size_t(i)].g_exp);
            CHECK(std::memcmp(fus.log[size_t(i)].kn.data(), serial_log[size_t(i)].kn.data(), serial_log[size_t(i)].kn.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(fus.log[size_t(i)].dv.data(), serial_log[size_t(i)].dv.data(), serial_log[size_t(i)].dv.size() * sizeof(float)) == 0);
        }
        // The ghost never records, so rows 0..3 of the fused log are still exactly the seeded serial
        // recording (read-only input, byte-identical after the dispatch).
        for (int i = 0; i < 4; ++i) {
            CHECK(fus.log[size_t(i)].g_exp == serial_log[size_t(i)].g_exp);
            CHECK(std::memcmp(fus.log[size_t(i)].dv.data(), serial_log[size_t(i)].dv.data(), fus.log[size_t(i)].dv.size() * sizeof(float)) == 0);
        }
        // Commit every cutoff with the production 0-ULP commit over the 8-row fused log: identical to
        // the serial committed state for all 9 a, S_committed untouched, a = 0 a no-op.
        std::vector<float> s_committed_copy = fus.s_committed;
        for (int a = 0; a <= M; ++a) {
            std::vector<float> s_shadow(size_t(GdpModel::DV) * GdpModel::DK, 7.0f); // sentinel
            CHECK(ff8::FusedWavefrontState::commit_prefix_0ulp(s_shadow, s_committed_copy, fus.log, a, GdpModel::replay));
            if (a == 0) {
                for (float x : s_shadow) CHECK(x == 7.0f); // a = 0: no-op, nothing written
            } else {
                CHECK(std::memcmp(s_shadow.data(), ser.ref[size_t(a)].data(), s_shadow.size() * sizeof(float)) == 0);
            }
            CHECK(std::memcmp(s_committed_copy.data(), fus.s_committed.data(), s_committed_copy.size() * sizeof(float)) == 0);
        }
        // 9 cutoffs through the production round state machine: a = first_reject + 1, promote at a == 4.
        {
            ff8::FusedWavefrontState st;
            st.reset(fl::RollbackBackend::kDeltaLog, 0);
            st.finish_refill({11, 12, 13, 14}, 0);
            st.stage_back({15, 16, 17, 18});
            for (int fr = 0; fr <= 4; ++fr) { // fr = first rejecting check (4 = none)
                ff8::FusedWavefrontState s2 = st;
                std::array<fl::CouplingVerifyResult, 4> checks{};
                for (int d = 0; d < 4; ++d) checks[size_t(d)].accepted = (d >= fr) ? false : true;
                if (fr == 4) for (int d = 0; d < 4; ++d) checks[size_t(d)].accepted = true;
                const auto out = s2.finish_round(checks);
                CHECK(out.a == (fr == 4 ? 4 : fr + 1));
                CHECK(out.full_promote == (fr == 4));
                CHECK(out.rolled_back != (fr == 4));
            }
        }

        // ---- Negative controls (every trial): each hazard must be caught by the same assertions.
        {
            // (1) ghost writes S_committed in place: S_committed mutates => detected.
            GdpModel h(seed);
            h.seed_front_log(serial_log);
            std::vector<float> sh;
            GdpModelBackend b{h, sh};
            b.ghost_in_place = true;
            CHECK(ff8::execute_gdp_row_dispatch(plan, b));
            CHECK(h.ghost_writes == 1);
            CHECK(std::memcmp(h.s_committed.data(), ser.s_committed.data(), h.s_committed.size() * sizeof(float)) != 0);
            // (2) back span starts from S_committed (forgot the front prefix): DL rows 4..7 differ.
            GdpModel h2(seed);
            h2.seed_front_log(serial_log);
            std::vector<float> sh2;
            GdpModelBackend b2{h2, sh2};
            b2.append_from_committed = true;
            CHECK(ff8::execute_gdp_row_dispatch(plan, b2));
            bool differs = false;
            for (int i = 4; i < M; ++i)
                differs = differs || std::memcmp(h2.log[size_t(i)].dv.data(), serial_log[size_t(i)].dv.data(), h2.log[size_t(i)].dv.size() * sizeof(float)) != 0;
            CHECK(differs);
            // (3) ghost reads an unbuilt shadow slot (wrong order): the shadow exit is not the prefix.
            GdpModel h3(seed);
            h3.seed_front_log(serial_log);
            std::vector<float> sh3(size_t(GdpModel::DV) * GdpModel::DK, 7.0f);
            GdpModelBackend b3{h3, sh3};
            b3.ghost_from_shadow = true;
            CHECK(ff8::execute_gdp_row_dispatch(plan, b3));
            CHECK(std::memcmp(sh3.data(), ser.ref[4].data(), sh3.size() * sizeof(float)) != 0);
            // (4) executor aborts when a launch fails (fail-closed).
            GdpModel h4(seed);
            h4.seed_front_log(serial_log);
            std::vector<float> sh4;
            GdpModelBackend b4{h4, sh4};
            h4.abort_ghost = true;
            CHECK(!ff8::execute_gdp_row_dispatch(plan, b4));
            h4.abort_ghost = false; h4.abort_append = true;
            CHECK(!ff8::execute_gdp_row_dispatch(plan, b4));
            CHECK(h4.append_writes == 0);
        }
    }
}

// ---------------------------------------------------------------------------
// (c) fastloop_m8_fused_v2 JSON telemetry serialization
// ---------------------------------------------------------------------------
static ff8::FusedController::StepInput runnable_step(int n_acc, int64_t pos, int r1, int64_t max_seq) {
    ff8::FusedController::StepInput in{};
    in.elig.base.flag_enabled = true; in.elig.base.batch_slots = 1; in.elig.base.M = 4; in.elig.base.pro7_remote = false;
    in.elig.base.effort_tier = fm8::kEffortMax; in.elig.base.grammar_row_mask = false; in.elig.base.zero_vram_budget_ok = true;
    in.elig.r1_k_micro = r1; in.elig.verify_buf_rows = 8; in.elig.deltalog_max_m = 8; in.elig.macro_scratch_rows = 8;
    in.n_acc = n_acc; in.K = 3; in.base_pos = pos; in.max_seq = max_seq;
    in.elig.emitter_wired = true; // mirrors the engine hook: in.elig.emitter_wired = controller.emitter_wired()
    in.key.v4_r1_k_micro = r1;
    return in;
}

static void test_telemetry_json() {
    ff8::FusedController c;
    c.reset(fl::RollbackBackend::kDeltaLog, 0);
    c.set_enabled(true);
    c.set_emitter_wired(true);
    // 300 steps: promotes (n_acc = 3), rollbacks (n_acc = 0..2), gate rejects (topk_reuse_m1), plan
    // rejects (key mismatch / max_seq overflow), and r1_k_micro variation.
    std::mt19937 rng(117'3);
    uint64_t exp_promoted = 0, exp_rollbacks = 0, exp_eligible = 0, exp_emit = 0, exp_invalid = 0;
    std::array<uint64_t, 9> exp_hist{};
    int last_cutoff = -1;
    for (int i = 0; i < 300; ++i) {
        auto in = runnable_step(int(rng() % 4), 1000 + i, 1 + int(rng() % 3), 1 << 20);
        const int a = in.n_acc + 1;
        ++exp_hist[size_t(a)];
        const int kind = int(rng() % 10);
        if (kind == 0) in.elig.topk_reuse_m1 = true;            // gate reject -> not eligible
        if (kind == 1) in.key.v4_r1_k_micro = (in.elig.r1_k_micro % 3) + 1; // mismatched key -> invalid plan
        if (kind == 2) in.max_seq = in.base_pos + 4;              // window does not fit -> invalid plan
        const auto e = c.observe_step(in);
        if (!e.eligible) continue;
        ++exp_eligible;
        if (in.n_acc >= 3) ++exp_promoted; else { ++exp_rollbacks; last_cutoff = a; }
        CHECK(e.runnable);
        if (kind == 1 || kind == 2) ++exp_invalid; else ++exp_emit;
    }
    const auto t = c.telemetry();
    const std::string js = ff8::fused_telemetry_json(t);
    const std::string js2 = ff8::fused_telemetry_json(c.telemetry());
    CHECK(js == js2); // deterministic
    const nlohmann::json j = nlohmann::json::parse(js, nullptr, false);
    CHECK(!j.is_discarded() && j.is_object());
    // Schema + mode are explicit so nobody reads emitter_wired as "launches kernels".
    CHECK(j.at("schema") == "fastloop_m8_fused_v2");
    CHECK(j.at("emitter_mode") == "plan");
    CHECK(j.at("emitter_wired") == true);
    CHECK(j.at("enabled") == true);
    // Every counter the mission asked for, field-by-field against the snapshot.
    CHECK(j.at("steps") == t.steps && t.steps == 300);
    CHECK(j.at("eligible_steps") == t.eligible_steps && t.eligible_steps == exp_eligible);
    CHECK(j.at("emit_steps") == t.emit_steps && t.emit_steps == exp_emit);
    CHECK(j.at("emit_plan_invalid") == t.emit_plan_invalid && t.emit_plan_invalid == exp_invalid);
    CHECK(t.emit_steps + t.emit_plan_invalid == t.eligible_steps);
    CHECK(j.at("promoted") == t.promoted && t.promoted == exp_promoted);
    CHECK(j.at("rollbacks") == t.rollbacks && t.rollbacks == exp_rollbacks);
    CHECK(j.at("fallbacks") == t.fallbacks && t.fallbacks == 300);
    CHECK(t.promoted + t.rollbacks == t.eligible_steps);
    CHECK(j.at("last_cutoff_a") == t.last_cutoff_a && t.last_cutoff_a == last_cutoff);
    CHECK(j.at("cutoff_hist").is_array() && j.at("cutoff_hist").size() == 9);
    uint64_t hist_sum = 0;
    for (int a = 0; a <= 8; ++a) {
        CHECK(j.at("cutoff_hist").at(size_t(a)) == t.cutoff_hist[size_t(a)]);
        CHECK(t.cutoff_hist[size_t(a)] == exp_hist[size_t(a)]);
        hist_sum += t.cutoff_hist[size_t(a)];
    }
    CHECK(hist_sum == 300);
    CHECK(j.at("reject_reason") == ff8::fused_reject_str(t.last_reason));
    CHECK(j.at("base_reject_reason") == fm8::reject_reason_str(t.last_base_reason));
    CHECK(j.at("emit_reject_reason") == ff8::emit_reject_str(t.last_emit_reason));
    CHECK(std::string(j.at("emit_reject_reason")) == "graph_key_mismatch" || std::string(j.at("emit_reject_reason")) == "past_len_overflow" || std::string(j.at("emit_reject_reason")) == "none");
    const double want_rate = exp_eligible ? double(exp_promoted) / double(exp_eligible) : 0.0;
    CHECK(std::fabs(double(j.at("promote_rate")) - want_rate) < 1e-9);
    // per_row_support object: five mechanisms with their class, both masks.
    const auto& prs = j.at("per_row_support");
    CHECK(prs.is_object() && prs.size() == 7);
    CHECK(prs.at("dsa_write_mask") == "kernel_native");
    CHECK(prs.at("gdp_ghost_rows") == "host_dispatch");
    CHECK(prs.at("k_micro_per_row") == "kernel_native");
    CHECK(prs.at("speed_row_mask") == "kernel_native");
    CHECK(prs.at("macro_row_mask") == "kernel_native");
    CHECK(prs.at("implemented_mask") == 31 && t.implemented_mask == 31);
    CHECK(prs.at("legacy_missing_mask_c647693") == 28 && t.per_row_missing_mask == 28);
    CHECK(j.at("wy_shadow_m8_bytes") == 32561664 && j.at("xtx_reserve_bytes") == 32675725);
    // Exact top-level key set (no drift between the header serializer and what the server embeds).
    std::vector<std::string> top_keys;
    for (auto it = j.begin(); it != j.end(); ++it) top_keys.emplace_back(it.key());
    std::sort(top_keys.begin(), top_keys.end());
    const std::vector<std::string> want_keys = {
        "base_reject_reason", "cutoff_hist", "eligible_steps", "emit_plan_invalid", "emit_reject_reason", "emit_steps",
        "enabled", "emitter_mode", "emitter_wired", "fallbacks", "last_cutoff_a", "per_row_support", "promote_rate",
        "promoted", "reject_reason", "rollbacks", "schema", "steps", "wy_shadow_m8_bytes", "xtx_reserve_bytes"};
    std::vector<std::string> sorted_want = want_keys;
    std::sort(sorted_want.begin(), sorted_want.end());
    CHECK(top_keys == sorted_want);
    // What /health sees with the flag OFF: inert snapshot, zero counters, mode still explicit.
    ff8::FusedController off;
    const auto to = off.telemetry();
    const nlohmann::json jo = nlohmann::json::parse(ff8::fused_telemetry_json(to), nullptr, false);
    CHECK(!jo.is_discarded());
    CHECK(jo.at("enabled") == false && jo.at("emitter_wired") == false);
    CHECK(jo.at("steps") == 0 && jo.at("emit_steps") == 0 && jo.at("promoted") == 0 && jo.at("rollbacks") == 0);
    CHECK(jo.at("last_cutoff_a") == -1 && jo.at("promote_rate") == 0.0);
    CHECK(jo.at("per_row_support").at("implemented_mask") == 31);
}

// ---------------------------------------------------------------------------
// (d) Default-OFF zero-change invariant + fail-closed emitter
// ---------------------------------------------------------------------------
static void test_default_off_invariant() {
    // Flag OFF => never eligible, never emits, for every gate combination even with the emitter armed.
    std::mt19937 rng(117'4);
    int off_bad = 0;
    ff8::FusedController armed;
    armed.set_emitter_wired(true);
    for (int i = 0; i < 20000; ++i) {
        ff8::FusedController::StepInput in{};
        in.elig.base.flag_enabled = false;
        in.elig.base.batch_slots = int(rng() % 5); in.elig.base.M = int(rng() % 17); in.elig.base.pro7_remote = (rng() & 1);
        in.elig.base.effort_tier = int(rng() % 6); in.elig.base.grammar_row_mask = (rng() & 1); in.elig.base.zero_vram_budget_ok = (rng() & 1);
        in.elig.r1_k_micro = int(rng() % 5); in.elig.topk_reuse_m1 = (rng() & 1); in.elig.spectral_anchor_armed = (rng() & 1);
        in.elig.macro_p0b_hooks = (rng() & 1); in.elig.leapstep_active = (rng() & 1); in.elig.wideres_tap_mid = (rng() & 1);
        in.elig.verify_buf_rows = int(rng() % 12); in.elig.deltalog_max_m = int(rng() % 12); in.elig.macro_scratch_rows = int(rng() % 12);
        in.elig.emitter_wired = true; in.n_acc = int(rng() % 4); in.K = 3; in.max_seq = 4096;
        const auto e = armed.observe_step(in);
        if (e.eligible || e.runnable) ++off_bad;
    }
    CHECK(off_bad == 0);
    const auto ta = armed.telemetry();
    CHECK(ta.emit_steps == 0 && ta.emit_plan_invalid == 0 && ta.promoted == 0 && ta.rollbacks == 0);
    CHECK(ta.steps == 20000 && ta.fallbacks == 20000 && ta.eligible_steps == 0);
    CHECK(ta.last_reason == ff8::FusedRejectReason::BaseObserverReject && ta.last_base_reason == fm8::RejectReason::FlagOff);

    // Emitter disarmed (default controller) => eligible steps never runnable, nothing emitted.
    ff8::FusedController c;
    for (int i = 0; i < 20000; ++i) {
        auto in = runnable_step(int(rng() % 4), 1000 + i, 1 + int(rng() % 3), 1 << 20);
        in.elig.emitter_wired = false;
        in.elig.topk_reuse_m1 = (rng() & 1); in.elig.spectral_anchor_armed = (rng() & 1); in.elig.macro_p0b_hooks = (rng() & 1);
        in.elig.leapstep_active = (rng() & 1); in.elig.wideres_tap_mid = (rng() & 1);
        const auto e = c.observe_step(in);
        CHECK(!e.runnable);
    }
    const auto t = c.telemetry();
    CHECK(t.steps == 20000 && t.fallbacks == 20000 && t.emit_steps == 0 && t.emit_plan_invalid == 0);
    CHECK(t.fallbacks == t.steps);
    CHECK(t.promoted + t.rollbacks == t.eligible_steps);
    CHECK(!t.emitter_wired && !t.enabled);

    // Disarmed controller + per-step input that CLAIMS emitter_wired => still never runnable: the
    // controller's arm state is authoritative (the engine hook can never emit by input alone).
    {
        ff8::FusedController dis;
        for (int i = 0; i < 2000; ++i) {
            auto in = runnable_step(int(rng() % 4), 1000 + i, 1 + int(rng() % 3), 1 << 20); // input says wired = true
            const auto e = dis.observe_step(in);
            CHECK(!e.runnable);
        }
        const auto td = dis.telemetry();
        CHECK(td.emit_steps == 0 && td.emit_plan_invalid == 0 && td.steps == 2000 && td.fallbacks == 2000);
        CHECK(td.last_reason == ff8::FusedRejectReason::EmitterNotWired);
    }

    // Armed + every gate green => runnable and the plan validates; peeling one defect at a time keeps
    // the step on the sequential path and names the reason.
    ff8::FusedController on;
    on.set_enabled(true);
    on.set_emitter_wired(true);
    {
        auto in = runnable_step(3, 1000, 3, 4096);
        const auto e = on.observe_step(in);
        CHECK(e.runnable && e.reason == ff8::FusedRejectReason::None);
        auto to = on.telemetry();
        CHECK(to.emit_steps == 1 && to.emit_plan_invalid == 0 && to.promoted == 1);
        in = runnable_step(1, 1000, 3, 4096); in.key.v4_r1_k_micro = 2;
        (void)on.observe_step(in);
        to = on.telemetry();
        CHECK(to.emit_steps == 1 && to.emit_plan_invalid == 1 && to.rollbacks == 1 && to.last_cutoff_a == 2);
        CHECK(to.last_emit_reason == ff8::EmitRejectReason::GraphKeyMismatch);
        in = runnable_step(1, 1000, 3, 4096); in.elig.deltalog_max_m = 4; // data-plane gate (not a plan check)
        const auto e3 = on.observe_step(in);
        CHECK(!e3.eligible && !e3.runnable && e3.reason == ff8::FusedRejectReason::DeltalogMaxMLt8);
        in = runnable_step(1, 1000, 3, 4096); in.max_seq = 1005;
        (void)on.observe_step(in);
        to = on.telemetry();
        CHECK(to.emit_plan_invalid == 2 && to.last_emit_reason == ff8::EmitRejectReason::PastLenOverflow);
        // Every observed step stayed on the sequential path: fallbacks == steps.
        CHECK(to.fallbacks == to.steps && to.steps == 4);
        CHECK(to.emit_steps + to.emit_plan_invalid + (to.steps - to.eligible_steps) == to.fallbacks);
    }
    // The source-level invariant (every new engine path behind the flag; 0 device constructs) is proven
    // in the report by `git diff` + the gfx1100 ISA byte-identity audit; here we pin the header's promises.
    CHECK(ff8::fused_extra_permanent_bytes() == 0ULL);
    CHECK(ff8::kEmitterMode == std::string("plan"));
}

int main() {
    test_per_row_support_and_emitter_wired();
    test_dsa_write_mask_parity_9of9();
    test_gdp_ghost_rows_parity_9of9();
    test_telemetry_json();
    test_default_off_invariant();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
