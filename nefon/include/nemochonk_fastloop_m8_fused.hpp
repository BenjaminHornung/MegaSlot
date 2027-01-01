#pragma once
// ============================================================================
// Wave-116 Track A: FastLoop (arXiv:2612.43564) Mixed-Depth M=8 Wavefront
// FUSED DATA-PLANE control core (opt-in NEFON_V4_FASTLOOP_M8_FUSED, default 0).
//
// 100% host-only C++20 (zero CUDA/HIP runtime dependency) so it compiles inside
// nemochonk_engine.cu and in standalone ASan+UBSan CPU tests.
//
// What this header is (read this first):
//   W114-B wired the FastLoop planner as a READ-ONLY observer behind
//   NEFON_V4_FASTLOOP_M8. Wave-115a measured lookahead_hit_rate = 47.97 % (71/148)
//   on live silicon, so the data plane is worth building. This header is the
//   data-plane CONTROL CORE: everything about the fused M=8 round that can be
//   decided, proven and regression-tested without launching a kernel:
//     1. Per-row KERNEL-MODE CONTRACT: the exact per-row inputs a true 1x M=8
//        trunk pass needs inside the V4 kernels, and which of them already exist
//        in the c647693 kernels (code-verified, see PerRowSupport).
//     2. ROW-SPLIT GRAPH CHOREOGRAPHY: a bit-exact-by-construction variant that
//        executes the two depth regimes as uniform-depth M=4 row-range
//        sub-launches inside ONE captured graph (+ ONE M=8 LM head/argmax, ONE
//        commit), re-using only DEAD rows of the existing 8-row macro scratch
//        (+0 B VRAM). A CPU liveness simulation proves it hazard-free.
//     3. CUTOFF / COMMIT state machine: front checks 0..3 -> a in {1..4}; on
//        full promote (a == 4) the back window becomes the next front with its
//        speculative DeltaLog rows shifted [4..8) -> [0..4); on rollback the
//        back rows are discarded. Combined with the next round this reaches all
//        9/9 cutoffs a = 0..8 of the 2-slot WY/DeltaLog shadow (0-ULP replay).
//     4. TVD=0 Gumbel-Max coupled 8-row verification (T=0 greedy, T>0 sampled).
//     5. Data-plane eligibility gates + telemetry.
//
// Honest scope boundary: the engine emitter that turns the row-split segment
// plan into kernel launches is NOT wired in this patch (emitter_wired = 0): with
// the flag ON the engine evaluates the data-plane gates, counts eligible steps
// and falls back to the bit-identical sequential r=1 + r=2 path. No kernel, no
// graph, no token and no VRAM changes when OFF or ON.
// ============================================================================

#include "nemochonk_fastloop_m8_wiring.hpp"
#include "nemochonk_fastloop_wavefront.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <vector>

namespace hf::nemochonk::fastloop_m8_fused {

namespace fl = hf::nemochonk::fastloop;
namespace fm8 = hf::nemochonk::fastloop_m8_wiring;

inline constexpr const char* kSchemaVersion = "fastloop_m8_fused_v1";
inline constexpr int kM = fl::kWavefrontM;      // 8
inline constexpr int kFront = fl::kFrontRows;   // 4
inline constexpr int kBack = fl::kBackRows;     // 4

// ============================================================================
// 1. Per-row kernel-mode contract for a true 1x M=8 per-row-depth trunk pass
// ============================================================================

// Which per-row mechanism a 1x M=8 kernel needs, and whether c647693 has it.
//   kSpeedRowMask    : d_v4_speed_mask_[r] == 0 => row r skips micro-pass >= 2
//                      and restores its exact m=1 snapshot (EXISTS: the V4 pair
//                      kernels take a per-row mask, engine.cu ~46613/46937+).
//   kMacroRowMask    : d_v4_macro_row_mask_[r] == 0 => bank_p2 combine leaves
//                      the row untouched (EXISTS: launch_v4_macro_combine_fp24
//                      row_mask, adapter.cuh ~5822/6036/6147).
//   kDsaWriteMask    : r=2 rows must never store K/V / idx rows. The DSA store
//                      kernels have NO write_pos < 0 sentinel (MISSING).
//   kGdpGhostRows    : GDP fused H3 kernel selects READ_ONLY_GHOST as a template
//                      bool with different state pointers (d_pre_ssm vs ssm_cur,
//                      dl_rows_in vs dl_rows_out); a mixed M=8 pass needs a
//                      per-row boundary `ghost_rows` (MISSING).
//   kKMicroPerRow    : k_micro is a HOST loop (for micro_pass = 2..eff_k_micro),
//                      uniform for all M rows (MISSING; covered by kSpeedRowMask
//                      for the "skip" direction only).
enum class PerRowSupport : uint32_t {
    kSpeedRowMask = 0,
    kMacroRowMask = 1,
    kDsaWriteMask = 2,
    kGdpGhostRows = 3,
    kKMicroPerRow = 4,
    kCount = 5,
};

[[nodiscard]] constexpr bool per_row_support_exists(PerRowSupport s) noexcept {
    return s == PerRowSupport::kSpeedRowMask || s == PerRowSupport::kMacroRowMask;
}

[[nodiscard]] constexpr const char* per_row_support_name(PerRowSupport s) noexcept {
    switch (s) {
        case PerRowSupport::kSpeedRowMask: return "speed_row_mask";
        case PerRowSupport::kMacroRowMask: return "macro_row_mask";
        case PerRowSupport::kDsaWriteMask: return "dsa_write_mask";
        case PerRowSupport::kGdpGhostRows: return "gdp_ghost_rows";
        case PerRowSupport::kKMicroPerRow: return "k_micro_per_row";
        default: return "unknown";
    }
}

// Bitmask of the per-row mechanisms that do NOT exist yet in the kernels.
[[nodiscard]] constexpr uint32_t per_row_support_missing_mask() noexcept {
    uint32_t m = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(PerRowSupport::kCount); ++i) {
        if (!per_row_support_exists(static_cast<PerRowSupport>(i))) m |= (1u << i);
    }
    return m;
}
static_assert(per_row_support_missing_mask() == 0x1Cu,
              "c647693: only speed_row_mask + macro_row_mask exist per-row");

struct PerRowKernelContract {
    uint8_t speed_mask      = 0;  // d_v4_speed_mask_[r]
    uint8_t macro_row_mask  = 0;  // d_v4_macro_row_mask_[r]
    uint8_t dsa_kv_write    = 0;  // 1 => this row stores its K/V + idx rows
    uint8_t gdp_ghost_row   = 0;  // 1 => advance S from the recorded DeltaLog row r
    uint8_t k_micro         = 1;
    uint8_t deltalog_row    = 0;  // row index inside d_gdp_deltalog_ (layer slice)
    uint8_t causal_pos_mask = 0;  // bits 0..7 over [pos_f .. pos_f + 7]
    uint8_t new_kv_mask     = 0;  // bits over intra-batch KV-writing rows [4..7]
    uint8_t depth_r         = 0;  // 2 (front) / 1 (back)
    uint8_t run_stem        = 0;  // blocks 0..1
    uint8_t lm_head_emit    = 0;
};

// Exact per-row table for the fused M=8 pass. `r1_k_micro` is the Pass-1
// (r=1) micro depth the back rows must reproduce bit-exactly.
[[nodiscard]] constexpr std::array<PerRowKernelContract, kM> build_per_row_kernel_contract(
    int r1_k_micro) noexcept {
    std::array<PerRowKernelContract, kM> t{};
    const uint8_t k1 = static_cast<uint8_t>(std::clamp(r1_k_micro, 1, 3));
    for (int r = 0; r < kM; ++r) {
        PerRowKernelContract c{};
        c.deltalog_row = static_cast<uint8_t>(r);
        c.causal_pos_mask = static_cast<uint8_t>((1u << (r + 1)) - 1u);
        if (r < kFront) {
            // r=2: bank_p2 reentry, no stem, no micro-pass >= 2, no KV write,
            // GDP state advances from Pass-1's recorded DeltaLog row r.
            c.depth_r = 2;
            c.speed_mask = 0;
            c.macro_row_mask = 1;
            c.dsa_kv_write = 0;
            c.gdp_ghost_row = 1;
            c.k_micro = 1;
            c.run_stem = 0;
            c.lm_head_emit = 1;
            c.new_kv_mask = 0;
        } else {
            // r=1: stem + k_micro micro-passes, canonical KV + DeltaLog append.
            c.depth_r = 1;
            c.speed_mask = 1;
            c.macro_row_mask = 0;
            c.dsa_kv_write = 1;
            c.gdp_ghost_row = 0;
            c.k_micro = k1;
            c.run_stem = 1;
            c.lm_head_emit = 1;
            c.new_kv_mask = fl::wavefront_new_kv_mask_row(r);
        }
        t[static_cast<size_t>(r)] = c;
    }
    return t;
}

static_assert(build_per_row_kernel_contract(3)[0].gdp_ghost_row == 1 &&
              build_per_row_kernel_contract(3)[4].gdp_ghost_row == 0);
static_assert(build_per_row_kernel_contract(3)[4].k_micro == 3 &&
              build_per_row_kernel_contract(3)[0].k_micro == 1);
static_assert(build_per_row_kernel_contract(3)[7].new_kv_mask == 0xF0u);
static_assert(build_per_row_kernel_contract(2)[5].k_micro == 2);

// ============================================================================
// 2. Row-split fused graph choreography (0 new kernels, +0 B VRAM)
// ============================================================================

// 8-row scratch buffers owned by the V4 macro path (v4_macro_scratch_rows_ >= 8)
// plus the >= 8-row d_mixed_. Everything the choreography touches already exists.
enum class Buf : uint8_t {
    kStreamsHi = 0,
    kStreamsLo = 1,
    kXEntry = 2,
    kSCur = 3,
    kDMixed = 4,
    kCount = 5,
};

[[nodiscard]] constexpr const char* buf_name(Buf b) noexcept {
    switch (b) {
        case Buf::kStreamsHi: return "streams_hi";
        case Buf::kStreamsLo: return "streams_lo";
        case Buf::kXEntry: return "x_entry";
        case Buf::kSCur: return "s_cur";
        case Buf::kDMixed: return "mixed";
        default: return "?";
    }
}

// Logical content a scratch row can hold during the fused graph.
enum class Val : uint8_t {
    kDead = 0,       // never written / no longer needed
    kFrontSnap,      // Pass-1 snapshot (x_entry, s_cur) of the front rows
    kBackSnap,       // stem(back) snapshot of the back rows
    kBackStreams,    // stem(back) FP24 stream output (block-1 exit)
    kFrontStreams,   // bank_p2 reentry output for the front rows
    kFrontMix,       // front r=2 span exit hidden (LM head input)
    kBackMix,        // back r=1 span exit hidden (LM head input)
};

enum class SegKind : uint8_t {
    kCopyRows = 0,     // D2D row copy; source rows stay live (cudaMemcpyAsync, graph-capturable)
    kMoveRows,         // D2D row copy; source rows are DEAD afterwards (redundant copy)
    kStemBack,         // embed toks_b + blocks 0..1 at M=4 (r=1)
    kReentryFront,     // bank_p2 reentry at M=4 reading rows [4..8) of x_entry/s_cur
    kSpanFrontR2,      // blocks 2..39 at M=4, k_micro=1, dsa_read_only, GDP ghost
    kSpanBackR1,       // blocks 2..39 at M=4, k_micro=r1, KV write @ past_len+4, DeltaLog rows 4..7
    kLmHeadM8,         // ONE M=8 LM head + argmax / sampler over d_mixed[0..8)
    kHostCutoff,       // host: n_f from checks 0..3 -> a in {1..4}; commit(a)
    kPromoteShift,     // on a == 4: DeltaLog rows [4..8) -> [0..4); pre-state/m0 re-anchor
};

struct Segment {
    SegKind kind = SegKind::kCopyRows;
    const char* name = "";
    int M = 0;                 // kernel rows
    int row0_in = 0;           // first input row (buffer rows)
    int row0_out = 0;          // first output row
    int past_len_off = 0;      // added to past_len for KV positions
    int k_micro = 0;
    bool dsa_read_only = true;
    fl::GdpRowMode gdp_mode = fl::GdpRowMode::kNone;
    int deltalog_row_off = 0;  // DeltaLog row offset inside the layer slice
    Buf src = Buf::kDMixed;
    Buf dst = Buf::kDMixed;
};

// The ordered plan. Segment i must be ordered before i+1 on one stream.
[[nodiscard]] inline constexpr std::array<Segment, 13> build_row_split_segments(int r1_k_micro) noexcept {
    std::array<Segment, 13> s{};
    auto set = [](Segment& g, SegKind k, const char* n, int M, int rin, int rout, int plo, int km,
                  bool ro, fl::GdpRowMode gm, int dlo, Buf sb, Buf db) {
        g.kind = k; g.name = n; g.M = M; g.row0_in = rin; g.row0_out = rout; g.past_len_off = plo;
        g.k_micro = km; g.dsa_read_only = ro; g.gdp_mode = gm; g.deltalog_row_off = dlo; g.src = sb; g.dst = db;
    };
    // S0: save Pass-1's front snapshot x_entry/s_cur [0..4) -> [4..8) (rows 4..7 dead).
    set(s[0], SegKind::kCopyRows, "save_front_xentry", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kXEntry, Buf::kXEntry);
    set(s[1], SegKind::kCopyRows, "save_front_scur", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kSCur, Buf::kSCur);
    // S1: stem(back) at M=4 -> streams[0..4), x_entry[0..4), s_cur[0..4).
    set(s[2], SegKind::kStemBack, "stem_back_r1", 4, 0, 0, 4, r1_k_micro, false, fl::GdpRowMode::kDeltaLogSpeculative, 4, Buf::kStreamsHi, Buf::kStreamsHi);
    // S2: back streams [0..4) -> [4..8).
    set(s[3], SegKind::kMoveRows, "shift_back_streams_hi", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsHi, Buf::kStreamsHi);
    set(s[4], SegKind::kMoveRows, "shift_back_streams_lo", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsLo, Buf::kStreamsLo);
    // S3: front reentry reads the saved snapshot at [4..8), writes streams [0..4).
    set(s[5], SegKind::kReentryFront, "reentry_front_r2", 4, 4, 0, 0, 1, true, fl::GdpRowMode::kReadOnlyGhost, 0, Buf::kSCur, Buf::kStreamsHi);
    // S4: front r=2 span -> d_mixed[0..4). Reads Pass-1 DeltaLog rows 0..3 (ghost), 0 writes.
    set(s[6], SegKind::kSpanFrontR2, "span_front_r2", 4, 0, 0, 0, 1, true, fl::GdpRowMode::kReadOnlyGhost, 0, Buf::kStreamsHi, Buf::kDMixed);
    // S5: stash front LM-head input into dead x_entry rows [4..8) (3072 f32 <= 9216 f32 row).
    set(s[7], SegKind::kMoveRows, "stash_front_mixed", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kXEntry);
    // S6: restore back streams [4..8) -> [0..4).
    set(s[8], SegKind::kMoveRows, "restore_back_streams_hi", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsHi, Buf::kStreamsHi);
    set(s[9], SegKind::kMoveRows, "restore_back_streams_lo", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kStreamsLo, Buf::kStreamsLo);
    // S7: back r=1 span at past_len + 4, DeltaLog rows 4..7 -> d_mixed[0..4).
    set(s[10], SegKind::kSpanBackR1, "span_back_r1", 4, 0, 0, 4, r1_k_micro, false, fl::GdpRowMode::kDeltaLogSpeculative, 4, Buf::kStreamsHi, Buf::kDMixed);
    // S8/S9: assemble d_mixed[0..8) = [front r=2 ; back r=1].
    set(s[11], SegKind::kMoveRows, "assemble_back_mixed", 4, 0, 4, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed);
    set(s[12], SegKind::kMoveRows, "assemble_front_mixed", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kXEntry, Buf::kDMixed);
    return s;
}
static_assert(build_row_split_segments(3).size() == 13);

// The LM-head / cutoff / promote segments follow the 13 device segments.
[[nodiscard]] inline constexpr std::array<Segment, 3> build_tail_segments() noexcept {
    std::array<Segment, 3> s{};
    s[0] = Segment{SegKind::kLmHeadM8, "lmhead_argmax_m8", 8, 0, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed};
    s[1] = Segment{SegKind::kHostCutoff, "host_cutoff_commit", 8, 0, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed};
    s[2] = Segment{SegKind::kPromoteShift, "promote_deltalog_shift", 4, 4, 0, 0, 0, true, fl::GdpRowMode::kNone, 0, Buf::kDMixed, Buf::kDMixed};
    return s;
}

// Liveness simulation of the 8-row scratch during the 13 device segments.
// Proves: (i) no segment reads a dead row, (ii) no segment overwrites a row
// that is still live (write-after-write clobber), (iii) the final layout is
// exactly d_mixed[0..4) = front r=2, d_mixed[4..8) = back r=1, and the back
// stem snapshot (the next round's front snapshot) sits at x_entry/s_cur[0..4).
struct LivenessResult {
    bool ok = false;
    int failed_segment = -1;
    const char* reason = "";
    size_t max_live_rows = 0; // peak live rows over all buffers (<= 5 * 8 = 40 slots)
};

[[nodiscard]] constexpr LivenessResult simulate_row_split_liveness(int r1_k_micro) noexcept {
    constexpr int kB = static_cast<int>(Buf::kCount);
    std::array<std::array<Val, kM>, kB> v{}; // all kDead
    auto live = [&](Buf b, int r0, int n, Val val) {
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(b)][static_cast<size_t>(r0 + i)] = val;
    };
    auto dead = [&](Buf b, int r0, int n) { live(b, r0, n, Val::kDead); };
    auto expect = [&](Buf b, int r0, int n, Val val) {
        for (int i = 0; i < n; ++i) {
            if (v[static_cast<size_t>(b)][static_cast<size_t>(r0 + i)] != val) return false;
        }
        return true;
    };
    auto expect_dead = [&](Buf b, int r0, int n) { return expect(b, r0, n, Val::kDead); };

    // Entry state: Pass-1 (M=4) just finished. Its front snapshot is live at
    // x_entry/s_cur[0..4). Everything else is dead (Pass-1 consumed its own
    // streams through its LM head; d_mixed[0..4) holds Pass-1's final hidden,
    // dead once this graph starts; rows [4..8) dead).
    v = {};
    live(Buf::kXEntry, 0, kFront, Val::kFrontSnap);
    live(Buf::kSCur, 0, kFront, Val::kFrontSnap);

    LivenessResult res{};
    size_t peak = 0;
    auto count_live = [&]() {
        size_t n = 0;
        for (int b = 0; b < kB; ++b) for (int r = 0; r < kM; ++r) if (v[size_t(b)][size_t(r)] != Val::kDead) ++n;
        return n;
    };
    const auto segs = build_row_split_segments(r1_k_micro);
    for (size_t i = 0; i < segs.size(); ++i) {
        const Segment& g = segs[i];
        const Buf sb = g.src, db = g.dst;
        const int n = g.M;
        bool ok = true;
        const char* why = "";
        switch (g.kind) {
            case SegKind::kCopyRows:
            case SegKind::kMoveRows: {
                // src rows must hold exactly one live value; dst rows must be dead.
                Val srcval = Val::kDead;
                for (int r = 0; r < n; ++r) {
                    const Val x = v[size_t(sb)][size_t(g.row0_in + r)];
                    if (x == Val::kDead) { ok = false; why = "copy reads dead row"; break; }
                    if (r == 0) srcval = x; else if (x != srcval) { ok = false; why = "copy src heterogeneous"; break; }
                }
                if (ok && !expect_dead(db, g.row0_out, n)) { ok = false; why = "copy clobbers live row"; }
                if (ok) live(db, g.row0_out, n, srcval);
                if (ok && g.kind == SegKind::kMoveRows) dead(sb, g.row0_in, n);
                break;
            }
            case SegKind::kStemBack: {
                // overwrites streams/x_entry/s_cur rows [0..4): the only live thing there is
                // the front snapshot at x_entry/s_cur[0..4), which S0/S1 saved to [4..8).
                if (!expect(Buf::kXEntry, 4, kFront, Val::kFrontSnap) || !expect(Buf::kSCur, 4, kFront, Val::kFrontSnap)) {
                    ok = false; why = "stem overwrites unsaved front snapshot";
                }
                if (ok && !expect_dead(Buf::kStreamsHi, 0, kFront)) { ok = false; why = "streams not dead"; }
                if (ok) {
                    dead(Buf::kXEntry, 0, kFront); dead(Buf::kSCur, 0, kFront);
                    live(Buf::kStreamsHi, 0, kFront, Val::kBackStreams);
                    live(Buf::kStreamsLo, 0, kFront, Val::kBackStreams);
                    live(Buf::kXEntry, 0, kFront, Val::kBackSnap);
                    live(Buf::kSCur, 0, kFront, Val::kBackSnap);
                }
                break;
            }
            case SegKind::kReentryFront: {
                if (!expect(Buf::kXEntry, g.row0_in, kFront, Val::kFrontSnap) ||
                    !expect(Buf::kSCur, g.row0_in, kFront, Val::kFrontSnap)) { ok = false; why = "reentry snapshot missing"; }
                if (ok && !expect_dead(Buf::kStreamsHi, 0, kFront)) { ok = false; why = "reentry clobbers live streams"; }
                if (ok) {
                    live(Buf::kStreamsHi, 0, kFront, Val::kFrontStreams); live(Buf::kStreamsLo, 0, kFront, Val::kFrontStreams);
                    // The reentry is the only reader of the saved front snapshot: those rows are dead now.
                    dead(Buf::kXEntry, g.row0_in, kFront); dead(Buf::kSCur, g.row0_in, kFront);
                }
                break;
            }
            case SegKind::kSpanFrontR2: {
                if (!expect(Buf::kStreamsHi, 0, kFront, Val::kFrontStreams)) { ok = false; why = "front span input missing"; }
                if (ok && !expect_dead(Buf::kDMixed, 0, kFront)) { ok = false; why = "front span clobbers d_mixed"; }
                // Strictly read-only: back snapshot (x_entry/s_cur [0..4)) and back streams ([4..8)) untouched.
                if (ok) live(Buf::kDMixed, 0, kFront, Val::kFrontMix);
                if (ok) { dead(Buf::kStreamsHi, 0, kFront); dead(Buf::kStreamsLo, 0, kFront); } // consumed by blocks 2..39
                if (ok && (!expect(Buf::kXEntry, 0, kFront, Val::kBackSnap) || !expect(Buf::kSCur, 0, kFront, Val::kBackSnap) ||
                           !expect(Buf::kStreamsHi, kFront, kBack, Val::kBackStreams) || !expect(Buf::kStreamsLo, kFront, kBack, Val::kBackStreams))) {
                    ok = false; why = "front r=2 span mutated back-window state";
                }
                break;
            }
            case SegKind::kSpanBackR1: {
                if (!expect(Buf::kStreamsHi, 0, kFront, Val::kBackStreams) || !expect(Buf::kStreamsLo, 0, kFront, Val::kBackStreams)) {
                    ok = false; why = "back span input missing";
                }
                if (ok && !expect_dead(Buf::kDMixed, 0, kFront)) { ok = false; why = "back span clobbers d_mixed"; }
                if (ok) { live(Buf::kDMixed, 0, kFront, Val::kBackMix); dead(Buf::kStreamsHi, 0, kFront); dead(Buf::kStreamsLo, 0, kFront); }
                break;
            }
            default: ok = false; why = "unexpected device segment"; break;
        }
        if (!ok) { res.failed_segment = int(i); res.reason = why; return res; }
        peak = std::max(peak, count_live());
    }
    if (!expect(Buf::kDMixed, 0, kFront, Val::kFrontMix) || !expect(Buf::kDMixed, kFront, kBack, Val::kBackMix)) {
        res.reason = "final d_mixed layout wrong"; return res;
    }
    if (!expect(Buf::kXEntry, 0, kFront, Val::kBackSnap) || !expect(Buf::kSCur, 0, kFront, Val::kBackSnap)) {
        res.reason = "next-round front snapshot missing"; return res;
    }
    res.max_live_rows = peak;
    res.ok = true;
    return res;
}
static_assert(simulate_row_split_liveness(3).ok, "row-split choreography must be hazard-free (k_micro=3)");
static_assert(simulate_row_split_liveness(1).ok && simulate_row_split_liveness(2).ok,
              "row-split choreography must be hazard-free for k_micro 1..3");

// +0 B permanent VRAM: every buffer the choreography touches is an existing
// macro-scratch / verify buffer with >= 8 rows. The only "new" use is the
// front-mixed stash in DEAD x_entry rows [4..8) (3072 f32 <= 9216 f32 per row).
[[nodiscard]] constexpr size_t fused_extra_permanent_bytes() noexcept { return 0ULL; }
static_assert(fused_extra_permanent_bytes() == 0ULL);
static_assert(fl::kDim * sizeof(float) <= size_t(fl::kFlatDim) * sizeof(float),
              "front-mixed stash (3072 f32) must fit one x_entry row (9216 f32)");
// Exact WY/DeltaLog shadow budget of the 2-slot M=8 design (parity with W114-B).
static_assert(fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes == 32561664ULL);
static_assert(fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes <= fm8::kXtxReserveBytesFloor);
static_assert(fm8::kXtxReserveBytesFloor - fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes == 114061ULL);
static_assert(!fm8::compute_wy_shadow_bytes(kM + 1).fits_xtx_reserve, "M=9 overflows: fail closed");

[[nodiscard]] constexpr size_t wy_shadow_bytes_m8() noexcept {
    return fm8::compute_wy_shadow_bytes(kM).total_full_cached_bytes; // 32,561,664 B = 31.053 MiB
}
[[nodiscard]] constexpr double wy_shadow_m8_mib() noexcept {
    return static_cast<double>(wy_shadow_bytes_m8()) / (1024.0 * 1024.0);
}

// ============================================================================
// 3. Fused round state machine: cutoff, promote / rollback, DeltaLog row shift
// ============================================================================

struct FusedRoundOutcome {
    int  a = 0;                 // committed rows of THIS round in {1..4} (a = n_f + 1)
    int  n_front_ok = 0;        // front checks passed in {0..4}
    bool full_promote = false;  // a == 4: back window becomes the next front
    bool rolled_back = false;
    int  cumulative_cutoff = 0; // rows committed since the last cold refill, in {0..8}
    int32_t correction_tok = -1;
    std::array<int32_t, kFront> committed_tokens{{-1, -1, -1, -1}};
};

// DeltaLog row bookkeeping of the 2-slot shadow across rounds. `row_base` is the
// first pending DeltaLog row of the current back window (4 after a cold refill,
// 0 after a promote shift). `pending` rows are speculative and never committed.
struct DeltaLogRowBook {
    int  row_base = kFront;     // 4 (cold) / 0 (steady after promote)
    int  pending = kBack;       // always 4 speculative back rows
    int64_t committed_pos = 0;  // canonical committed tokens
    // Cutoff a in {1..4}: commit a front rows. full_promote (all 4 checks passed) keeps the back
    // rows pending and shifts them down to [0..4) (row_base 4 -> 0). Any rollback -- INCLUDING
    // a == 4 with the 4th check (back[0]) rejected by r=2 -- discards the back rows; the next
    // round is then a cold M=4 refill (row_base 4). Mirrors commit_prefix(a, 8, promote_back).
    [[nodiscard]] constexpr bool apply(int a, bool full_promote) noexcept {
        if (a < 1 || a > kFront) return false;
        committed_pos += a;
        if (full_promote) { row_base = 0; pending = kBack; } else { row_base = kFront; pending = 0; }
        return true;
    }
};

class FusedWavefrontState {
public:
    void reset(fl::RollbackBackend backend, int64_t pos) noexcept {
        gdp_ = fl::WavefrontGdpRollbackState{};
        gdp_.backend = backend;
        gdp_.committed_pos = pos;
        gdp_.kv_len = pos;
        dl_ = DeltaLogRowBook{};
        dl_.committed_pos = pos;
        phase_ = fl::WavefrontPhase::kColdRefill;
        pos_front_ = pos;
        front_ = {-1, -1, -1, -1};
        back_ = {-1, -1, -1, -1};
    }

    // Enter steady state after a cold/drain M=4 r=1 refill of `toks4` at `pos`.
    void finish_refill(const std::array<int32_t, kFront>& toks4, int64_t pos) noexcept {
        gdp_.record_r1_deltas(0, kFront, toks4.data(), pos);
        gdp_.kv_len = pos + kFront;
        dl_.row_base = kFront; dl_.pending = kBack; dl_.committed_pos = pos; // refill rows are pending, unverified
        pos_front_ = pos;
        front_ = toks4;
        phase_ = fl::WavefrontPhase::kWavefrontM8;
    }

    // Stage the back window's speculative r=1 DeltaLog rows [4..8).
    void stage_back(const std::array<int32_t, kBack>& toks_b) noexcept {
        back_ = toks_b;
        gdp_.record_r1_deltas(kFront, kBack, back_.data(), pos_front_ + kFront);
    }

    [[nodiscard]] fl::WavefrontPhase phase() const noexcept { return phase_; }
    [[nodiscard]] int64_t pos_front() const noexcept { return pos_front_; }
    [[nodiscard]] const DeltaLogRowBook& deltalog() const noexcept { return dl_; }
    [[nodiscard]] const fl::WavefrontGdpRollbackState& gdp() const noexcept { return gdp_; }
    [[nodiscard]] const std::array<int32_t, kFront>& front_tokens() const noexcept { return front_; }
    [[nodiscard]] const std::array<int32_t, kBack>& back_tokens() const noexcept { return back_; }
    [[nodiscard]] int64_t back_kv_pos0() const noexcept { return pos_front_ + kFront; }

    // Complete a steady-state round from the 4 exact TVD=0 front checks.
    // Mirrors FastLoopWavefrontPlanner::finish_m8_round (a = first_reject + 1).
    [[nodiscard]] FusedRoundOutcome finish_round(
        const std::array<fl::CouplingVerifyResult, kFront>& checks) noexcept {
        FusedRoundOutcome out{};
        int first_rej = -1;
        for (int d = 0; d < kFront; ++d) {
            if (!checks[size_t(d)].accepted) { first_rej = d; break; }
        }
        out.n_front_ok = (first_rej < 0) ? kFront : first_rej;
        // a = committed front rows: first_rej + 1 on rollback, exactly 4 on a full promote
        // (the correction / next token is never a committed DeltaLog row).
        const int a = (first_rej < 0) ? kFront : (first_rej + 1);
        out.a = a;
        (void)dl_.apply(a, first_rej < 0);
        if (first_rej < 0) {
            out.full_promote = true;
            out.committed_tokens = front_;
            (void)gdp_.commit_prefix(kFront, kM, /*promote_back=*/true);
            pos_front_ += kFront;
            front_ = back_;
            phase_ = fl::WavefrontPhase::kWavefrontM8;
        } else {
            out.rolled_back = true;
            out.correction_tok = checks[size_t(first_rej)].emitted_token;
            for (int i = 0; i < a; ++i) out.committed_tokens[size_t(i)] = front_[size_t(i)];
            (void)gdp_.commit_prefix(a, kM, /*promote_back=*/false);
            pos_front_ += a;
            front_ = {-1, -1, -1, -1};
            back_ = {-1, -1, -1, -1};
            phase_ = fl::WavefrontPhase::kDrainRefill;
        }
        cumulative_ += a;
        out.cumulative_cutoff = std::min(cumulative_, kM);
        return out;
    }

    // 0-ULP commit of the accepted prefix onto S_shadow from S_committed.
    // Rows [0..a) of the 8-row window must be the exact recorded per-row
    // deltas; replay is the DeltaLog-equivalent of WY-Shadow commit(a).
    template <class DeltaLogRow, class ReplayFn>
    [[nodiscard]] static bool commit_prefix_0ulp(
        std::vector<float>& s_shadow, const std::vector<float>& s_committed,
        const std::vector<DeltaLogRow>& rows, int a, ReplayFn&& replay_row) noexcept {
        if (a < 0 || size_t(a) > rows.size()) return false;
        if (a == 0) return true; // NO-OP: S_committed untouched, 0 writes
        s_shadow = s_committed;
        for (int m = 0; m < a; ++m) replay_row(s_shadow, rows[size_t(m)]);
        return true;
    }

private:
    fl::WavefrontGdpRollbackState gdp_{};
    DeltaLogRowBook dl_{};
    fl::WavefrontPhase phase_ = fl::WavefrontPhase::kColdRefill;
    int64_t pos_front_ = 0;
    int cumulative_ = 0;
    std::array<int32_t, kFront> front_{{-1, -1, -1, -1}};
    std::array<int32_t, kBack> back_{{-1, -1, -1, -1}};
};

// ============================================================================
// 4. TVD=0 Gumbel-Max coupled 8-row verification
// ============================================================================

struct FusedVerifyInput {
    const float* const* logits = nullptr; // [8] -> [V] r=2 rows 0..3, r=1 rows 4..7
    int V = 0;
    int64_t pos_front = 0;
    std::array<int32_t, kM> toks{};       // [toks_f0..3, toks_b0..3]
    fl::SamplingConfig cfg{};
    uint64_t seed = 0;
};

struct FusedVerifyResult {
    std::array<fl::CouplingVerifyResult, kFront> checks{}; // check d: logits[d] vs toks[d + 1]
    std::array<int32_t, kM> emitted{};                       // argmax / sample of every row
    bool valid = false;
};

// Check d in {0..3} verifies toks[d + 1] against the r=2 distribution of row d:
// d=0..2 verify the front drafts, d=3 verifies back[0] (planner semantics).
// Emitted tokens never depend on the draft (exact TVD=0 for T>0).
[[nodiscard]] inline FusedVerifyResult fused_verify_rows(const FusedVerifyInput& in,
                                                         std::vector<double>& scratch) {
    FusedVerifyResult r{};
    if (in.logits == nullptr || in.V <= 0) return r;
    for (int m = 0; m < kM; ++m) {
        if (in.logits[m] == nullptr) return r;
    }
    for (int m = 0; m < kM; ++m) {
        const int32_t draft = (m + 1 < kM) ? in.toks[size_t(m + 1)] : int32_t{-1};
        const auto c = fl::verify_gumbel_max_tvd0(in.logits[m], in.V, draft, in.cfg, in.seed,
                                                  in.pos_front + m, scratch);
        r.emitted[size_t(m)] = c.emitted_token;
        if (m < kFront) r.checks[size_t(m)] = c;
    }
    r.valid = true;
    return r;
}

// ============================================================================
// 5. Data-plane eligibility gates + telemetry
// ============================================================================

enum class FusedRejectReason : uint32_t {
    None = 0,
    BaseObserverReject = 1,   // W114-B eligibility said no (reason in base_reason)
    R1KMicroInvalid = 2,      // k_micro not in {1,2,3}
    TopkReuseM1 = 3,          // v4_m2_reuse_m1_topk_: r=2 reuses slab rows the back span overwrites
    SpectralAnchorArmed = 4,  // GDP spectral anchor keyed per pass
    MacroP0bHooks = 5,        // s_reentry_in != d_v4_macro_s_cur_ (s_ar / marlin bridge)
    LeapstepActive = 6,       // macro_r1_to_r2 h_out tap on d_mixed
    WideresTapMid = 7,        // MTP wide-res tap captures d_mixed rows per block
    VerifyBufRowsLt8 = 8,     // d_mixed_ / logits need 8 rows
    DeltalogMaxMLt8 = 9,      // back rows need DeltaLog rows 4..7
    MacroScratchRowsLt8 = 10, // x_entry / s_cur stash rows [4..8)
    EmitterNotWired = 11,     // this patch: emitter_wired = 0 -> always sequential (fail-closed)
};

inline constexpr const char* kFusedRejectStr[] = {
    "none", "base_observer", "r1_k_micro_invalid", "topk_reuse_m1", "spectral_anchor_armed",
    "macro_p0b_hooks", "leapstep_active", "wideres_tap_mid", "verify_buf_rows_lt_8",
    "deltalog_max_m_lt_8", "macro_scratch_rows_lt_8", "emitter_not_wired",
};
[[nodiscard]] constexpr const char* fused_reject_str(FusedRejectReason r) noexcept {
    const auto i = static_cast<size_t>(r);
    return i < std::size(kFusedRejectStr) ? kFusedRejectStr[i] : "unknown";
}

struct FusedEligibilityInput {
    fm8::EligibilityInput base{};     // W114-B observer input (flag_enabled must be true here)
    int r1_k_micro = 1;
    bool topk_reuse_m1 = false;
    bool spectral_anchor_armed = false;
    bool macro_p0b_hooks = false;
    bool leapstep_active = false;
    bool wideres_tap_mid = false;
    int verify_buf_rows = 0;
    int deltalog_max_m = 0;
    int macro_scratch_rows = 0;
    bool emitter_wired = false;       // fixed false in this patch
};

struct FusedEligibility {
    bool eligible = false;            // all data-plane gates pass (pre-emitter)
    bool runnable = false;            // eligible && emitter_wired
    FusedRejectReason reason = FusedRejectReason::None;
    fm8::RejectReason base_reason = fm8::RejectReason::None;
    [[nodiscard]] constexpr const char* reason_str() const noexcept { return fused_reject_str(reason); }
};

// Gate order = telemetry precedence. Every gate maps to a concrete hazard in
// the row-split choreography or the per-row contract (see comments above).
[[nodiscard]] constexpr FusedEligibility evaluate_fused_eligible(const FusedEligibilityInput& in) noexcept {
    FusedEligibility e{};
    const fm8::Eligibility b = fm8::evaluate_fastloop_m8_eligible(in.base);
    if (!b.eligible) { e.reason = FusedRejectReason::BaseObserverReject; e.base_reason = b.reason; return e; }
    if (in.r1_k_micro < 1 || in.r1_k_micro > 3) { e.reason = FusedRejectReason::R1KMicroInvalid; return e; }
    if (in.topk_reuse_m1)                 { e.reason = FusedRejectReason::TopkReuseM1; return e; }
    if (in.spectral_anchor_armed)         { e.reason = FusedRejectReason::SpectralAnchorArmed; return e; }
    if (in.macro_p0b_hooks)               { e.reason = FusedRejectReason::MacroP0bHooks; return e; }
    if (in.leapstep_active)               { e.reason = FusedRejectReason::LeapstepActive; return e; }
    if (in.wideres_tap_mid)               { e.reason = FusedRejectReason::WideresTapMid; return e; }
    if (in.verify_buf_rows < kM)          { e.reason = FusedRejectReason::VerifyBufRowsLt8; return e; }
    if (in.deltalog_max_m < kM)           { e.reason = FusedRejectReason::DeltalogMaxMLt8; return e; }
    if (in.macro_scratch_rows < kM)       { e.reason = FusedRejectReason::MacroScratchRowsLt8; return e; }
    e.eligible = true;
    if (!in.emitter_wired)                { e.reason = FusedRejectReason::EmitterNotWired; return e; }
    e.runnable = true;
    return e;
}

static_assert(!evaluate_fused_eligible({}).eligible, "default input: base observer rejects (flag off)");
static_assert(!evaluate_fused_eligible({.base = {.flag_enabled = true, .M = 4, .effort_tier = fm8::kEffortMax}})
               .runnable, "emitter_wired=false => never runnable (fail-closed to sequential)");
static_assert(evaluate_fused_eligible({.base = {.flag_enabled = true, .M = 4, .effort_tier = fm8::kEffortMax},
                                       .r1_k_micro = 3, .verify_buf_rows = 8, .deltalog_max_m = 8,
                                       .macro_scratch_rows = 8, .emitter_wired = true}).runnable,
              "all gates pass + emitter => runnable");
static_assert(evaluate_fused_eligible({.base = {.flag_enabled = true, .M = 4, .effort_tier = fm8::kEffortMax},
                                       .r1_k_micro = 3, .topk_reuse_m1 = true, .verify_buf_rows = 8,
                                       .deltalog_max_m = 8, .macro_scratch_rows = 8, .emitter_wired = true})
               .reason == FusedRejectReason::TopkReuseM1);

struct FusedTelemetrySnapshot {
    bool enabled = false;
    bool emitter_wired = false;
    uint64_t steps = 0;            // verify steps seen with the flag ON
    uint64_t eligible_steps = 0;   // passed every data-plane gate (would run the fused graph)
    uint64_t fallbacks = 0;        // steps that stay on the sequential path
    uint64_t cutoff_hist[9] = {};  // a = 0..8 (observer cutoff a = n_acc + 1 over the front window)
    FusedRejectReason last_reason = FusedRejectReason::None;
    fm8::RejectReason last_base_reason = fm8::RejectReason::None;
    uint64_t wy_shadow_m8_bytes = wy_shadow_bytes_m8();
    uint64_t xtx_reserve_bytes = fm8::kXtxReserveBytesFloor;
    uint64_t per_row_missing_mask = per_row_support_missing_mask();
};

class FusedController {
public:
    void set_enabled(bool on) noexcept { enabled_.store(on, std::memory_order_relaxed); }
    [[nodiscard]] bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }
    void reset(fl::RollbackBackend backend, int64_t pos) noexcept {
        backend_ = backend;
        state_.reset(backend, pos);
        state_valid_.store(false, std::memory_order_relaxed);
    }

    struct StepInput {
        FusedEligibilityInput elig{};
        int n_acc = 0;        // engine accepted drafts (front window, M = 4)
        int K = 0;
        int64_t base_pos = 0;
        const int64_t* toks = nullptr; // [M]
        std::array<int32_t, kM> staged_toks{}; // [front 0..3 | back 0..3] speculative back = -1 when unknown
        bool have_back = false;
    };

    // One call per solo verify step. With emitter_wired == false this only
    // classifies and counts; it never changes tokens, commits or launches.
    [[nodiscard]] FusedEligibility observe_step(const StepInput& in) noexcept {
        steps_.fetch_add(1, std::memory_order_relaxed);
        FusedEligibility e = evaluate_fused_eligible(in.elig);
        last_reason_.store(static_cast<uint32_t>(e.reason), std::memory_order_relaxed);
        last_base_.store(static_cast<uint32_t>(e.base_reason), std::memory_order_relaxed);
        const int a_obs = std::clamp(in.n_acc + 1, 0, kM);
        if (a_obs >= 0 && a_obs <= kM) cutoff_hist_[size_t(a_obs)].fetch_add(1, std::memory_order_relaxed);
        if (!e.eligible) { fallbacks_.fetch_add(1, std::memory_order_relaxed); return e; }
        eligible_steps_.fetch_add(1, std::memory_order_relaxed);
        if (!e.runnable) { fallbacks_.fetch_add(1, std::memory_order_relaxed); return e; }
        // Emitter path (not reachable in this patch): shadow-track the round.
        fallbacks_.fetch_add(1, std::memory_order_relaxed);
        return e;
    }

    [[nodiscard]] FusedTelemetrySnapshot telemetry() const noexcept {
        FusedTelemetrySnapshot s{};
        s.enabled = enabled();
        s.emitter_wired = false;
        s.steps = steps_.load(std::memory_order_relaxed);
        s.eligible_steps = eligible_steps_.load(std::memory_order_relaxed);
        s.fallbacks = fallbacks_.load(std::memory_order_relaxed);
        for (int a = 0; a <= kM; ++a) s.cutoff_hist[size_t(a)] = cutoff_hist_[size_t(a)].load(std::memory_order_relaxed);
        s.last_reason = static_cast<FusedRejectReason>(last_reason_.load(std::memory_order_relaxed));
        s.last_base_reason = static_cast<fm8::RejectReason>(last_base_.load(std::memory_order_relaxed));
        return s;
    }

private:
    std::array<std::atomic<uint64_t>, kM + 1> cutoff_hist_{};
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> steps_{0};
    std::atomic<uint64_t> eligible_steps_{0};
    std::atomic<uint64_t> fallbacks_{0};
    std::atomic<uint32_t> last_reason_{0};
    std::atomic<uint32_t> last_base_{0};
    std::atomic<bool> state_valid_{false};
    fl::RollbackBackend backend_ = fl::RollbackBackend::kDeltaLog;
    FusedWavefrontState state_{};
};

} // namespace hf::nemochonk::fastloop_m8_fused
