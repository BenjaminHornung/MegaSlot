// W110-E P1 CPU-only verification test (0% GPU, ASan/UBSan/LSan clean):
//   (a) WideRes 2-Block Geometric Tension: exact unit-vector cases, brute-force cross-check, bounds,
//       degenerate conventions, and the T8/T9 property on a synthetic wrong-attractor bench
//       (residual halting AUROC == 0.5 while tension separates; gate AUROC >= 0.90).
//   (b) Slow-79-Only GDP-H3 anti-rot mask: contract constants (2,588,672 B vs 24 MiB vs AK5),
//       half-life classification, 768-head census (298/391/79, 16 pre-L05, 49 pre-L30), bit-exact
//       pack/restore touching only the 79 slow heads, rot-coverage law, ST17 loss/grad (689 exact zeros).
//   (c) Mondrian-ACI: 3-signal score, split-conformal rank k(315)=301 / k(500)=476, RCPS-CRC
//       largest-admissible-prefix threshold (brute-force parity, fail-closed), 40 B POD state, online
//       ACI update + exact telescoping identity, requantization, and synthetic 3-signal Pareto sanity.
// The audit's own simulation numbers (AUROC 0.9853 / 0.9852, ACI 5.10 %) are NOT reproduced here:
// the benches below are deterministic synthetic generators, not the audits' Repo-6M / V5 trajectories.

#include "nemochonk_n33_zero_vram_hooks.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace {

using hf::nemochonk::n33::auroc;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0xDEADBEEFCAFEBABEULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    double next_u01() { return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    float next_sym() { return static_cast<float>(next_u01() * 2.0 - 1.0); }
};

// ---------------------------------------------------------------------------
// (a) Tension
// ---------------------------------------------------------------------------
using hf::nemochonk::n33::tension::TensionResult;
using hf::nemochonk::n33::tension::wide_res_geometric_tension;

// Independent brute force: explicit residual vectors, two passes, double accumulation.
TensionResult brute_tension(std::span<const float> s0, std::span<const float> s1, std::span<const float> s2) {
    const size_t n = s0.size();
    std::vector<double> a(n), b(n), c(n);
    for (size_t i = 0; i < n; ++i) { a[i] = s0[i]; b[i] = s1[i]; c[i] = s2[i]; }
    auto dot = [&](const std::vector<double>& x, const std::vector<double>& y) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += x[i] * y[i];
        return s;
    };
    const double n0 = dot(a, a);
    auto perp_norm = [&](const std::vector<double>& x) {
        const double d = dot(a, x);
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) { const double r = x[i] - a[i] * d / n0; s += r * r; }
        return std::sqrt(s);
    };
    TensionResult r{};
    r.radial = static_cast<float>(1.0 - dot(a, c) / (std::sqrt(n0) * std::sqrt(dot(c, c))));
    r.transverse_dark = static_cast<float>(perp_norm(b) / std::sqrt(dot(b, b)));
    r.transverse_synth = static_cast<float>(perp_norm(c) / std::sqrt(dot(c, c)));
    r.tension = static_cast<float>(0.45 * r.radial + 0.35 * r.transverse_dark + 0.20 * r.transverse_synth);
    return r;
}

void normalize(std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += double(x) * double(x);
    const float inv = static_cast<float>(1.0 / std::sqrt(s));
    for (float& x : v) x *= inv;
}

void test_tension() {
    using namespace hf::nemochonk::n33::tension;
    constexpr float kWeightSum = kWeightRadialCoherence + kWeightTransverseDark + kWeightTransverseSynth;
    static_assert(kWeightSum > 0.999999f && kWeightSum < 1.000001f);
    static_assert(kAuditedL1ReadBytes == 18432);
    static_assert(kAuditedAuroc >= kMinAurocGate);

    // A1: exact unit-vector cases (eps = 1e-12 vanishes in the float rounding at norm 1).
    const float e1[2] = {1.f, 0.f}, e2[2] = {0.f, 1.f}, me1[2] = {-1.f, 0.f};
    auto r = wide_res_geometric_tension(e1, e2, e1);
    check(!r.degenerate && r.radial == 0.f && r.transverse_dark == 1.f && r.transverse_synth == 0.f &&
              r.tension == 0.35f,
          "Tension (S0,S1_dark,S2) = (e1,e2,e1): radial 0, dark 1, synth 0, T == 0.35f exactly");
    r = wide_res_geometric_tension(e1, e2, e2);
    check(r.radial == 1.f && r.transverse_dark == 1.f && r.transverse_synth == 1.f && std::fabs(r.tension - 1.f) < 1e-6f,
          "Tension (e1,e2,e2): radial 1, both transverse 1, T ~= 1.0");
    r = wide_res_geometric_tension(e1, e1, e1);
    check(!r.degenerate && r.tension == 0.f && r.radial == 0.f && r.transverse_dark == 0.f,
          "Tension (e1,e1,e1): everything on the anchor line, T == 0 exactly");
    r = wide_res_geometric_tension(me1, e2, e1);
    check(r.radial == 2.f && std::fabs(r.tension - 1.25f) < 1e-6f,
          "Tension (-e1,e2,e1): anti-aligned synthesis, radial 2, T ~= 1.25");
    const float s1[2] = {0.f, 2.f}, s2[2] = {3.f, 0.f};
    r = wide_res_geometric_tension(e1, s1, s2);
    check(r.tension == 0.35f, "Tension is scale invariant per stream (2*e2, 3*e1 == e2, e1)");
    const float four[4] = {1.f, 0.f, 0.f, 0.f};
    r = wide_res_geometric_tension(e1, e2, four);
    check(r.degenerate && r.tension == kTensionMax, "Tension with mismatched lengths: degenerate, T == kTensionMax");

    // A2/A3: random streams vs brute force, and bounds.
    XorShift64 rng(1101);
    constexpr int kN = 300;
    std::vector<float> a(kN), b(kN), c(kN);
    double max_abs = 0.0;
    float lo = 1e9f, hi = -1e9f;
    for (int rep = 0; rep < 50; ++rep) {
        for (int i = 0; i < kN; ++i) { a[i] = rng.next_sym(); b[i] = rng.next_sym(); c[i] = 0.8f * a[i] + 0.2f * rng.next_sym(); }
        const TensionResult fast = wide_res_geometric_tension(a, b, c);
        const TensionResult ref = brute_tension(a, b, c);
        max_abs = std::max(max_abs, double(std::fabs(fast.tension - ref.tension)));
        max_abs = std::max(max_abs, double(std::fabs(fast.transverse_dark - ref.transverse_dark)));
        max_abs = std::max(max_abs, double(std::fabs(fast.radial - ref.radial)));
        lo = std::min(lo, fast.tension);
        hi = std::max(hi, fast.tension);
    }
    check(max_abs < 1e-5, "Tension matches the explicit-residual brute force (max_abs < 1e-5)");
    check(lo >= 0.f && hi <= kTensionMax, "Tension stays inside [0, kTensionMax]");
    std::printf("[N33 tension] brute-force max_abs=%.3e  T range [%.3f, %.3f]\n", max_abs, lo, hi);

    // A4: degenerate conventions fail toward alarm.
    const float zero[2] = {0.f, 0.f};
    r = wide_res_geometric_tension(zero, e2, e1);
    check(r.degenerate && r.radial == 1.f && r.transverse_dark == 1.f && r.transverse_synth == 1.f &&
              std::fabs(r.tension - 1.0f) < 1e-6f,
          "Zero anchor S0: radial 1, both streams fully transverse, T ~= 1.0");
    r = wide_res_geometric_tension(e1, e2, zero);
    check(r.degenerate && r.radial == 1.f && r.transverse_synth == 0.f,
          "Zero synthesis S2: radial 1, zero transverse");
    r = wide_res_geometric_tension(e1, zero, e1);
    check(!r.degenerate && r.transverse_dark == 0.f, "Zero S1_dark: transverse 0, not degenerate");

    // A5: T8/T9 on a synthetic wrong-attractor bench (D = 3072, 300 true + 300 wrong attractors).
    // Both classes sit at exact fixed points (identical residual), so residual halting is blind.
    constexpr int kD = kAuditedStreamDim;
    std::vector<float> S0(kD), noise(kD), dark_dir(kD), synth(kD);
    std::vector<float> t_good(kN), t_bad(kN);
    for (int i = 0; i < kD; ++i) S0[i] = rng.next_sym();
    normalize(S0);
    auto project_out = [&](std::vector<float>& v) {  // remove the S0 component
        double d = 0.0;
        for (int i = 0; i < kD; ++i) d += double(v[i]) * S0[i];
        for (int i = 0; i < kD; ++i) v[i] -= static_cast<float>(d) * S0[i];
    };
    for (int rep = 0; rep < kN; ++rep) {
        for (int i = 0; i < kD; ++i) noise[i] = rng.next_sym();
        for (int i = 0; i < kD; ++i) dark_dir[i] = noise[i];
        project_out(dark_dir);
        normalize(dark_dir);
        // good: synthesis stays on the anchor (5 % noise); dark scratchpad explores transversally.
        for (int i = 0; i < kD; ++i) synth[i] = S0[i] + 0.05f * noise[i];
        normalize(synth);
        t_good[rep] = wide_res_geometric_tension(S0, dark_dir, synth).tension;
        // bad: synthesis collapses onto the dark (wrong) direction, i.e. a different fixed point.
        for (int i = 0; i < kD; ++i) synth[i] = dark_dir[i] + 0.05f * noise[i];
        normalize(synth);
        t_bad[rep] = wide_res_geometric_tension(S0, dark_dir, synth).tension;
    }
    std::vector<float> score(2 * kN), residual(2 * kN, 0.f);  // identical (zero) residual for every trajectory
    std::vector<uint8_t> label(2 * kN, 0);
    for (int i = 0; i < kN; ++i) { score[i] = t_good[i]; score[kN + i] = t_bad[i]; label[kN + i] = 1; }
    const double auc_res = auroc(residual, label);
    const double auc_t = auroc(score, label);
    int inversions = 0;
    for (int i = 0; i < kN; ++i) for (int j = 0; j < kN; ++j) inversions += (t_good[i] >= t_bad[j]) ? 1 : 0;
    check(auc_res == 0.5, "T8: residual halting at a wrong attractor is blind (AUROC == 0.5 exactly)");
    check(auc_t >= kMinAurocGate && inversions == 0, "T9: tension separates every wrong attractor (AUROC >= 0.90 gate, 0 inversions)");
    std::printf("[N33 tension] synthetic bench N=%d: residual AUROC=%.4f tension AUROC=%.6f "
                "(audited reference %.4f on V5 trajectories)\n", 2 * kN, auc_res, auc_t, double(kAuditedAuroc));

    // A6: AUROC statistic itself.
    const float s1v[2] = {2.f, 3.f}, s1l[2] = {1.f};
    const uint8_t p2[2] = {1, 1}, n1[1] = {0};
    check(auroc(s1v, p2) == 0.5 && auroc(s1l, n1) == 0.5, "AUROC with an empty class is fail-closed 0.5");
    const float sc[3] = {2.f, 3.f, 1.f};
    const uint8_t lb[3] = {1, 1, 0};
    check(auroc(sc, lb) == 1.0, "AUROC perfect separation == 1.0");
    const float sc2[3] = {1.f, 3.f, 2.f};
    check(auroc(sc2, lb) == 0.5, "AUROC with one inverted pair == 0.5");
    const float sc3[2] = {2.f, 2.f};
    const uint8_t lb3[2] = {1, 0};
    check(auroc(sc3, lb3) == 0.5, "AUROC tie counts one half");
}

// ---------------------------------------------------------------------------
// (b) Slow-79
// ---------------------------------------------------------------------------
namespace slow79 = hf::nemochonk::n33::slow79;

// A 768-entry half-life table that realises the contract: 16 slow before L05 (L0: 8, L2: 7, L4: 1),
// 33 more in L05..L29, 30 more in L30..L31; the remaining 689 split 298 fast / 391 mid.
std::vector<float> make_contract_half_lives() {
    std::vector<float> hl(size_t(slow79::kTotalHeads), 0.f);
    auto put_slow = [&](int layer, int count) {
        for (int k = 0; k < count; ++k) hl[size_t(layer * slow79::kHeadsPerLayer) + size_t(k)] = 2000.f + float(k);
    };
    put_slow(0, 8);
    put_slow(2, 7);
    put_slow(4, 1);
    for (int layer = 5, placed = 0; layer < 30 && placed < 33; ++layer) {
        const int c = std::min(2, 33 - placed);
        put_slow(layer, c);
        placed += c;
    }
    put_slow(30, 15);
    put_slow(31, 15);
    int fast = 0;
    for (int h = 0; h < slow79::kTotalHeads; ++h) {
        if (hl[size_t(h)] != 0.f) continue;
        if (fast < slow79::kFastHeadCount) { hl[size_t(h)] = 1.f + float(fast % 16); ++fast; }  // HL in [1, 16] => Fast
        else hl[size_t(h)] = 100.f;
    }
    return hl;
}

void test_slow79() {
    // B1: contract constants.
    static_assert(slow79::kFastHeadCount + slow79::kMidHeadCount + slow79::kSlowHeadCount == slow79::kTotalHeads);
    static_assert(slow79::kSlow79CheckpointBytes == 2588672ULL);
    static_assert(slow79::kFull768CheckpointBytes == 25165824ULL);
    static_assert(slow79::kFull768CheckpointBytes == 24ULL * 1024 * 1024);
    static_assert(slow79::kSlow79RingHostBytes == 10354688ULL);
    static_assert(slow79::kAk5FullCheckpointBytes == 31653888ULL);
    static_assert(slow79::kFastMidHeadCount == 689);
    check(std::fabs(slow79::kSlow79CheckpointMiB - 2.46875) < 1e-12, "Slow-79 checkpoint is 2.46875 MiB (2.469 MiB)");
    check(std::fabs(slow79::kCompressionVsAk5 - 12.227848101265822) < 1e-9, "Slow-79 vs AK5 compression 12.2278x");
    check(std::fabs(slow79::kH2dMsPerSlot - 0.1204033488372093) < 1e-12, "Slow-79 H2D 0.1204 ms/slot at 21.5 GB/s");
    static_assert(sizeof(slow79::Slow79Mask) == 96 && offsetof(slow79::Slow79Mask, words) == 0);
    check(sizeof(slow79::Slow79Mask) == 96, "Slow79Mask is a 96 B POD bitset");

    // B2: half-life classification boundaries.
    check(slow79::classify_head(16.f) == slow79::HeadClass::Fast && slow79::classify_head(16.001f) == slow79::HeadClass::Mid &&
              slow79::classify_head(999.f) == slow79::HeadClass::Mid && slow79::classify_head(1000.f) == slow79::HeadClass::Slow &&
              slow79::classify_head(1e9f) == slow79::HeadClass::Slow,
          "classify_head: HL<=16 fast, 16<HL<1000 mid, HL>=1000 slow");
    check(slow79::classify_head(0.f) == slow79::HeadClass::Slow && slow79::classify_head(-1.f) == slow79::HeadClass::Slow &&
              slow79::classify_head(std::numeric_limits<float>::quiet_NaN()) == slow79::HeadClass::Slow &&
              slow79::classify_head(std::numeric_limits<float>::infinity()) == slow79::HeadClass::Slow,
          "classify_head: NaN / <=0 / +inf fall to Slow (conservative)");

    // B3: half-life <-> scalar decay identity.
    check(std::fabs(slow79::decay_alpha_from_half_life(10.f) - 0.933f) < 1e-3f, "alpha(HL=10) ~= 0.933 (audit fast-head anchor)");
    for (float hl : {10.f, 100.f, 2000.f}) {
        const float a = slow79::decay_alpha_from_half_life(hl);
        const float rt = slow79::half_life_from_decay_alpha(a);
        check(std::fabs(rt - hl) < 1e-3f * hl, "half_life(alpha(HL)) round-trips HL");
        check(std::fabs(std::pow(a, hl) - 0.5f) < 1e-7f * hl, "alpha^HL == 0.5 (fp32 base: error scales with HL)");
    }

    // B4: census of the contract table and mask queries.
    std::vector<float> hl = make_contract_half_lives();
    slow79::HeadCensus census;
    slow79::Slow79Mask mask = slow79::build_slow79_mask(hl, census);
    check(slow79::matches_contract(census), "Contract table census == 298/391/79 with 16 pre-L05 and 49 pre-L30");
    check(mask.count() == 79 && census.slow_pre_l5 == 16 && census.slow_pre_l30 == 49, "Mask holds exactly 79 slow heads");
    check(mask.slow_count_before_layer(0) == 0 && mask.slow_count_before_layer(5) == 16 && mask.slow_count_before_layer(30) == 49 &&
              mask.slow_count_before_layer(32) == 79,
          "Cumulative slow heads before L05 / L30 / end == 16 / 49 / 79");
    int first_slow = -1, first_fast = -1, prev_rank = -1;
    bool ranks_ok = true;
    for (int h = 0; h < slow79::kTotalHeads; ++h) {
        const int rk = mask.slot_rank(h);
        if (mask.test(h)) {
            if (first_slow < 0) first_slow = h;
            ranks_ok = ranks_ok && rk == prev_rank + 1;
            prev_rank = rk;
        } else {
            if (first_fast < 0) first_fast = h;
            ranks_ok = ranks_ok && rk == -1;
        }
    }
    check(first_slow == 0 && first_fast == 8 && ranks_ok && prev_rank == 78, "slot_rank is 0..78 in flat order, -1 for fast/mid");
    check(mask.test(-1) == false && mask.test(slow79::kTotalHeads) == false, "Out-of-range queries are not slow");
    hl[size_t(0)] = 5.f;  // slow head 0 (L0) demoted to fast: the census must reject the table
    slow79::Slow79Mask bad = slow79::build_slow79_mask(hl, census);
    check(!slow79::matches_contract(census) && bad.count() == 78, "Perturbed table fails the contract check (fail-closed)");
    hl.resize(767);
    slow79::HeadCensus c2;
    check(slow79::build_slow79_mask(hl, c2).count() == 0 && c2.slow == 0, "Wrong-size table yields an empty mask");

    // B5: bit-exact pack / restore touching only the 79 slow heads.
    hl = make_contract_half_lives();
    mask = slow79::build_slow79_mask(hl, census);
    constexpr size_t kStateElems = slow79::kFull768CheckpointBytes / slow79::kFp32Bytes;
    constexpr size_t kSlotElems = slow79::kSlow79CheckpointBytes / slow79::kFp32Bytes;
    std::vector<float> state(kStateElems), slot(kSlotElems, -7.f), restored(kStateElems), again(kSlotElems, 0.f);
    for (size_t i = 0; i < kStateElems; ++i) {
        state[i] = std::bit_cast<float>(static_cast<uint32_t>(0x3F800000u ^ (uint32_t(i) * 2654435761u)));
    }
    std::vector<float> slot0 = slot;
    check(!slow79::pack_slow79(state, std::span<float>(slot).subspan(1), mask) && slot[1] == slot0[1],
          "pack with a wrong-size slot is refused without writing");
    check(!slow79::restore_slow79(slot, std::span<float>(restored).first(10), mask), "restore with a wrong-size state is refused");
    const slow79::Slow79Mask not_slow = slow79::build_slow79_mask(std::vector<float>(768, 1.f), census);
    check(!slow79::pack_slow79(state, slot, not_slow), "pack with a mask that is not Slow-79 is refused");
    check(slow79::pack_slow79(state, slot, mask), "pack succeeds");
    std::vector<float> sentinel(kStateElems, 12345.f);
    restored = sentinel;
    check(slow79::restore_slow79(slot, restored, mask), "restore succeeds");
    size_t slow_mismatch = 0, other_touched = 0, slot_untouched = 0;
    for (int h = 0; h < slow79::kTotalHeads; ++h) {
        for (int dv = 0; dv < slow79::kDv; ++dv) {
            for (int dk = 0; dk < slow79::kDk; ++dk) {
                const size_t so = slow79::state_offset(h, dv, dk);
                if (mask.test(h)) {
                    slow_mismatch += (std::memcmp(&state[so], &restored[so], 4) != 0) ? 1 : 0;
                    const size_t co = slow79::checkpoint_offset(mask.slot_rank(h), dv, dk);
                    slow_mismatch += (std::memcmp(&state[so], &slot[co], 4) != 0) ? 1 : 0;
                } else {
                    other_touched += (restored[so] != 12345.f) ? 1 : 0;
                }
            }
        }
    }
    for (size_t i = 0; i < kSlotElems; ++i) slot_untouched += (slot[i] == -7.f) ? 1 : 0;
    check(slow_mismatch == 0, "Slow-79 heads are bit-exact (memcmp) through pack and restore");
    check(other_touched == 0, "The 689 fast/mid heads are never touched by restore");
    check(slot_untouched == 0, "The 2,588,672 B slot is fully written by pack");
    std::memcpy(restored.data(), sentinel.data(), sentinel.size() * 4);
    check(slow79::pack_slow79(state, again, mask) && std::memcmp(again.data(), slot.data(), slow79::kSlow79CheckpointBytes) == 0,
          "Two packs of the same state are byte-identical (deterministic layout)");

    // B6: rot-coverage law.
    for (size_t i = 0; i < slow79::kRotCoverageAge.size(); ++i) {
        check(slow79::rot_coverage_pct(float(slow79::kRotCoverageAge[i])) == slow79::kRotCoveragePct[i],
              "rot_coverage_pct is exact at every audited age anchor");
    }
    check(slow79::rot_coverage_pct(8.f) == 20.7f && slow79::rot_coverage_pct(8192.f) == 99.7f, "rot_coverage_pct clamps outside the anchors");
    const float mid = slow79::rot_coverage_pct(1448.f);  // log2(1448) is halfway between 1024 and 2048
    check(mid > 83.2f && mid < 95.5f && std::fabs(mid - 89.35f) < 0.2f, "rot_coverage_pct is log2-linear between anchors");
    check(slow79::rot_coverage_pct(0.f) == 100.f && slow79::rot_coverage_pct(std::numeric_limits<float>::quiet_NaN()) == 100.f,
          "rot_coverage_pct fails toward 100 % (Slow-79 alone insufficient) on NaN / 0");

    // B7: ST17 loss and gradient, only on the 79 slow heads.
    XorShift64 rng(3303);
    const size_t n_beta = size_t(slow79::kTotalHeads * slow79::kNumHouseholder), n_g = size_t(slow79::kTotalHeads);
    std::vector<float> beta(n_beta);
    std::vector<float> g(n_g);
    for (float& x : beta) x = 0.5f * rng.next_sym();
    for (float& x : g) x = rng.next_sym();
    const float lb = 0.7f, lg = 1.3f;
    double mb = 0.0, mg = 0.0;
    for (int h = 0; h < slow79::kTotalHeads; ++h) {
        if (!mask.test(h)) continue;
        mg += std::fabs(double(g[size_t(h)]));
        for (int u = 0; u < slow79::kNumHouseholder; ++u) { const double b = beta[size_t(h) * 3 + size_t(u)]; mb += b * b; }
    }
    mb /= 79.0 * 3.0;
    mg /= 79.0;
    const slow79::AntiRotLoss in = slow79::st17_tool_results_slow79_loss(beta, g, std::array<uint8_t, 1>{1}, mask, 3, lb, lg);
    const slow79::AntiRotLoss out = slow79::st17_tool_results_slow79_loss(beta, g, std::array<uint8_t, 1>{0}, mask, 3, lb, lg);
    check(in.pairs == 79 && std::fabs(in.loss - (lb * mb + lg * mg)) < 1e-6 && std::fabs(in.mean_beta_sq - mb) < 1e-6,
          "ST17 loss == lambda_beta mean(beta_slow^2) + lambda_g mean(|g_slow|)");
    check(out.loss == 0.f && out.pairs == 0 && out.mean_beta_sq == 0.f, "ST17 loss is exactly 0 outside [TOOL_RESULTS]");
    const slow79::AntiRotGrad gz = slow79::st17_tool_results_slow79_grad(beta, g, false, mask, 3, lb, lg);
    check(std::all_of(gz.dbeta.begin(), gz.dbeta.end(), [](float x) { return x == 0.0f && std::signbit(x) == false; }) &&
              std::all_of(gz.dg.begin(), gz.dg.end(), [](float x) { return x == 0.0f && std::signbit(x) == false; }),
          "ST17 gradient is exactly +0.0f on all 768 heads outside [TOOL_RESULTS]");
    const slow79::AntiRotGrad gi = slow79::st17_tool_results_slow79_grad(beta, g, true, mask, 3, lb, lg);
    size_t other_nonzero = 0;
    double grad_max = 0.0;
    for (int h = 0; h < slow79::kTotalHeads; ++h) {
        if (!mask.test(h)) {
            other_nonzero += (gi.dg[size_t(h)] != 0.f) ? 1 : 0;
            for (int u = 0; u < 3; ++u) other_nonzero += (gi.dbeta[size_t(h) * 3 + size_t(u)] != 0.f) ? 1 : 0;
            continue;
        }
        grad_max = std::max(grad_max, double(std::fabs(gi.dg[size_t(h)] - lg * (g[size_t(h)] > 0.f ? (1.f / 79.f) : (g[size_t(h)] < 0.f ? -(1.f / 79.f) : 0.f)))));
        for (int u = 0; u < 3; ++u) {
            grad_max = std::max(grad_max, double(std::fabs(gi.dbeta[size_t(h) * 3 + size_t(u)] - lb * 2.0f * beta[size_t(h) * 3 + size_t(u)] * (1.f / 237.f))));
        }
    }
    check(other_nonzero == 0, "ST17 gradient on the 689 fast/mid heads is exactly 0.0f (contract fast_mid_gradient = 0.0)");
    check(grad_max < 1e-9, "ST17 gradient on slow heads equals lambda*2*beta/(79*R) and lambda*sign(g)/79 (max |dev| < 1e-9)");
    // finite-difference check of the loss gradient (central differences on the scalar loss)
    double fd_max = 0.0;
    const float h = 1e-3f;
    for (int idx : {0 * 3 + 0, 1 * 3 + 1, 7 * 3 + 2, 48 * 3 + 1}) {  // heads 0, 1, 7 (L0) and 48 (L2) are slow
        auto loss_at = [&](std::vector<float> b, std::vector<float> gg) {
            return double(slow79::st17_tool_results_slow79_loss(b, gg, std::array<uint8_t, 1>{1}, mask, 3, lb, lg).loss);
        };
        std::vector<float> bp = beta, bm = beta;
        bp[size_t(idx)] += h; bm[size_t(idx)] -= h;
        const int head = idx / 3;
        if (mask.test(head)) fd_max = std::max(fd_max, std::fabs((loss_at(bp, g) - loss_at(bm, g)) / (2.0 * h) - gi.dbeta[size_t(idx)]));
        std::vector<float> gp = g, gm = g;
        gp[size_t(head)] += h; gm[size_t(head)] -= h;
        if (mask.test(head)) fd_max = std::max(fd_max, std::fabs((loss_at(beta, gp) - loss_at(beta, gm)) / (2.0 * h) - gi.dg[size_t(head)]));
    }
    check(fd_max < 2e-4, "ST17 analytic gradient agrees with central finite differences");
    // multi-token mean: T = 3 with the middle token outside the span equals the mean of tokens 0 and 2.
    std::vector<float> beta3(beta.size() * 3), g3(g.size() * 3);
    for (int t = 0; t < 3; ++t) {
        std::copy(beta.begin(), beta.end(), beta3.begin() + ptrdiff_t(t) * beta.size());
        std::copy(g.begin(), g.end(), g3.begin() + ptrdiff_t(t) * g.size());
        for (size_t i = 0; i < g.size(); ++i) g3[size_t(t) * g.size() + i] *= float(t + 1);
    }
    const std::array<uint8_t, 3> span{1, 0, 1};
    const slow79::AntiRotLoss multi = slow79::st17_tool_results_slow79_loss(beta3, g3, span, mask, 3, lb, lg);
    const slow79::AntiRotLoss t0 = slow79::st17_tool_results_slow79_loss(beta, g, std::array<uint8_t, 1>{1}, mask, 3, lb, lg);
    std::vector<float> g2(g.size());
    for (size_t i = 0; i < g.size(); ++i) g2[i] = 3.f * g[i];
    const slow79::AntiRotLoss t2 = slow79::st17_tool_results_slow79_loss(beta, g2, std::array<uint8_t, 1>{1}, mask, 3, lb, lg);
    check(multi.pairs == 158 && std::fabs(multi.loss - 0.5 * (t0.loss + t2.loss)) < 1e-6 && multi.mean_beta_sq == t0.mean_beta_sq,
          "ST17 multi-token loss is the mean over in-span (token, slow head) pairs only");
    std::printf("[N33 slow79] ST17 loss(in-span)=%.6f loss(out-of-span)=%.1f fd_max=%.2e\n", double(in.loss), double(out.loss), fd_max);
}

// ---------------------------------------------------------------------------
// (c) Mondrian-ACI
// ---------------------------------------------------------------------------
namespace conformal = hf::nemochonk::n33::conformal;

void test_conformal() {
    using conformal::Decision;
    // C1: 3-signal score, exact.
    check(conformal::nonconformity(1.f, 0.f, 0.f) == 0.34f && conformal::nonconformity(0.f, 1.f, 0.f) == 0.33f &&
              conformal::nonconformity(0.f, 0.f, 1.f) == 0.33f,
          "S = 0.34 s_q + 0.33 s_d + 0.33 s_g (each weight exact on its unit axis)");
    check(conformal::s_quant(0.f, 1.f) == 0.f && conformal::s_quant(100.f, 1.f) == 1.f, "s_quant = tanh(KL / tau_q): 0 -> 0, saturated -> 1");

    // C2: finite-sample rank theorem.
    static_assert(conformal::conformal_rank(315, 0.05) == conformal::kRankAt315);
    static_assert(conformal::conformal_rank(500, 0.05) == conformal::kRankAt500);
    check(conformal::kRankAt315 == 301 && conformal::kRankAt500 == 476, "k(315, 5 %) = 301 and k(500, 5 %) = 476");
    check(std::fabs(conformal::miscoverage_bound(315, 301) - 15.0 / 316.0) < 1e-15 &&
              std::fabs(conformal::miscoverage_bound(500, 476) - 25.0 / 501.0) < 1e-15,
          "Miscoverage <= 15/316 = 4.747 % and 25/501 = 4.990 %");
    check(conformal::conformal_rank(0, 0.05) == 0 && conformal::conformal_rank(10, 0.0) == 10 && conformal::conformal_rank(10, 1.0) == 1 &&
              conformal::conformal_rank(10, 0.05) == 10,
          "conformal_rank clamps to [1, n] and returns 0 for n <= 0 (n = 10 cannot reach 5 %)");
    bool rank_prop = true;
    for (int n = 19; n <= 1000; ++n) {  // n >= 19 is where (n+1)(1-alpha) <= n first holds at alpha = 5 %
        const int k = conformal::conformal_rank(n, 0.05);
        rank_prop = rank_prop && k >= 1 && k <= n && conformal::miscoverage_bound(n, k) <= 0.05 + 1e-12 &&
                    conformal::miscoverage_bound(n, k - 1) > 0.05;
    }
    check(rank_prop, "k = ceil((n+1)(1-alpha)) is the smallest rank with miscoverage <= alpha (all n in 19..1000)");
    check(conformal::ceil_nonneg(300.2) == 301.0 && conformal::ceil_nonneg(5.0) == 5.0 && conformal::ceil_nonneg(0.0) == 0.0,
          "ceil_nonneg == std::ceil on x >= 0");

    // C3: RCPS-CRC threshold.
    std::vector<float> scores(315);
    for (int i = 0; i < 315; ++i) scores[size_t(i)] = float(i);
    std::vector<uint8_t> clean(315, 0);
    auto rc = conformal::rcps_crc_threshold(scores, clean);
    check(rc.ok && rc.idx == 315 && rc.cum_hall == 0 && rc.tau == 314.f, "All-clean calibration: admissible prefix = n, tau = max score");
    check(conformal::evaluate(scores, clean, rc.tau).p_hall_given_ans == 0.0, "All-clean: P(hall | ans) = 0 at the calibrated tau");
    std::vector<uint8_t> tail(clean);
    for (int i = 300; i < 315; ++i) tail[size_t(i)] = 1;  // 15 hallucinations among the highest scores
    rc = conformal::rcps_crc_threshold(scores, tail);
    int bf_idx = 0, bf_cum = 0, cum = 0;
    for (int idx = 1; idx <= 315; ++idx) {  // independent brute force of the audit rule
        cum += tail[size_t(idx - 1)];
        if ((double(cum) + 1.0 + 1.645 * std::sqrt(double(cum) + 1.0)) / (double(idx) + 1.0) <= 0.05) { bf_idx = idx; bf_cum = cum; }
    }
    check(rc.ok && rc.idx == 309 && rc.idx == bf_idx && rc.cum_hall == 9 && rc.cum_hall == bf_cum && rc.tau == 308.f,
          "RCPS-CRC: largest admissible prefix = 309 (cum_hall 9) for 15 tail hallucinations, brute-force parity");
    check(std::fabs(rc.bound - 0.049038) < 1e-5 && rc.bound <= 0.05, "RCPS-CRC bound at idx 309 ~= 0.04904 <= alpha");
    const conformal::Rates r_tail = conformal::evaluate(scores, tail, rc.tau);
    check(r_tail.answered == 309 && r_tail.hallucinated == 9 && r_tail.p_hall_given_ans <= 0.05 && r_tail.p_hall_given_ans <= rc.bound,
          "Calibration P(hall | ans) = 9/309 <= bound <= 5 %");
    std::vector<uint8_t> all_bad(315, 1);
    rc = conformal::rcps_crc_threshold(scores, all_bad);
    check(!rc.ok && rc.idx == 0 && rc.tau == -std::numeric_limits<float>::infinity(), "No admissible prefix: fail-closed tau = -inf");
    rc = conformal::rcps_crc_threshold(std::span<const float>(), std::span<const uint8_t>());
    check(!rc.ok && rc.tau == -std::numeric_limits<float>::infinity(), "Empty calibration: fail-closed tau = -inf");
    // Random stress: the bound always dominates the empirical P(hall | ans) of the chosen prefix.
    XorShift64 rng(4405);
    bool dominates = true;
    for (int rep = 0; rep < 200; ++rep) {
        std::vector<uint8_t> lab(315);
        int placed = 0;
        const int want = int(rng.next_u64() % 40);
        while (placed < want) { const size_t p = size_t(rng.next_u64() % 315); if (!lab[p]) { lab[p] = 1; ++placed; } }
        const auto c = conformal::rcps_crc_threshold(scores, lab);
        if (!c.ok) continue;
        double emp = 0.0;
        for (int i = 0; i < c.idx; ++i) emp += lab[size_t(i)];
        emp /= double(c.idx);
        dominates = dominates && (emp <= c.bound) && (c.bound <= 0.05);
    }
    check(dominates, "RCPS-CRC bound >= empirical P(hall | ans) <= alpha on 200 random labelings");
    check(conformal::evaluate(scores, tail, -std::numeric_limits<float>::infinity()).answered == 0, "tau = -inf abstains everything");

    // C4: 40 B POD state.
    static_assert(sizeof(conformal::MondrianAciState) == 40);
    static_assert(std::is_trivially_copyable_v<conformal::MondrianAciState>);
    static_assert(sizeof(conformal::MondrianAciState) == 5 * (sizeof(float) + sizeof(float)));
    conformal::MondrianAciState st{};
    for (int d = 0; d < conformal::kDomains; ++d) st.tau[size_t(d)] = 0.5f + 0.01f * float(d);
    conformal::init(st);
    check(st.alpha[0] == 0.05f && st.alpha[4] == 0.05f, "init sets every ACI level to alpha = 0.05");
    check(conformal::decide(st, 0, 0.5f) == Decision::Answer && conformal::decide(st, 0, 0.51f) == Decision::Abstain &&
              conformal::decide(st, 4, 0.54f) == Decision::Answer && conformal::decide(st, 4, 0.55f) == Decision::Abstain,
          "decide answers iff score <= tau_d");
    check(conformal::decide(st, 0, std::numeric_limits<float>::quiet_NaN()) == Decision::Abstain &&
              conformal::decide(st, -1, 0.f) == Decision::Abstain && conformal::decide(st, 5, 0.f) == Decision::Abstain,
          "NaN score or bad domain abstains (fail-closed)");
    conformal::MondrianAciState copy{};
    std::memcpy(&copy, &st, sizeof(copy));
    check(copy.tau == st.tau && copy.alpha == st.alpha, "40 B state round-trips through memcpy (POD)");

    // C5: online ACI update and the exact telescoping identity.
    check(std::fabs(conformal::aci_alpha_update(0.05f, 0.f) - (0.05 + 0.025 * 0.05)) < 1e-9, "err = 0: alpha += gamma * alpha");
    check(std::fabs(conformal::aci_alpha_update(0.05f, 1.f) - (0.05 - 0.025 * 0.95)) < 1e-8, "err = 1: alpha -= gamma * (1 - alpha)");
    double worst = 0.0, worst_ratio = 0.0;
    for (int mode = 0; mode < 4; ++mode) {
        conformal::MondrianAciState s{};
        conformal::init(s);
        double sum_err = 0.0;
        float max_abs_alpha = 0.05f;
        constexpr int kT = 2000;
        for (int t = 0; t < kT; ++t) {
            const float err = (mode == 0) ? 0.f : (mode == 1) ? 1.f : (mode == 2) ? float(t & 1)
                                                              : ((rng.next_u64() % 20) == 0 ? 1.f : 0.f);
            conformal::observe(s, 2, err);
            max_abs_alpha = std::max(max_abs_alpha, std::fabs(s.alpha[2]));
            sum_err += err;
        }
        const double alpha0 = 0.05, alpha_T = s.alpha[2];
        const double dev = std::fabs((alpha_T - alpha0) - 0.025 * (kT * alpha0 - sum_err));
        // The 40 B state is fp32: every step rounds once to ulp(alpha_t). Coherent worst case over T steps
        // is T * 0.5 * eps_f32 * max|alpha| (the audit's 1.26e-15 figure is for an fp64 recursion).
        const double bound = kT * (0.5 * double(std::numeric_limits<float>::epsilon()) * max_abs_alpha + 1e-9);
        worst = std::max(worst, dev);
        worst_ratio = std::max(worst_ratio, dev / bound);
    }
    check(worst_ratio <= 1.0, "T9 telescoping: alpha_T - alpha_0 == gamma (T alpha - sum errs) within the fp32 coherent-rounding bound on 4 adversarial streams");
    conformal::MondrianAciState s{};
    conformal::init(s);
    conformal::observe(s, 7, 1.f);  // bad domain ignored
    conformal::observe(s, -1, 1.f);
    bool untouched = true;
    for (int d = 0; d < conformal::kDomains; ++d) untouched = untouched && s.alpha[size_t(d)] == 0.05f;
    check(untouched, "observe ignores out-of-range domains");
    std::printf("[N33 conformal] ACI telescoping worst |dev| = %.3e (%.1f%% of the fp32 bound) over T=2000 x 4 streams\n", worst, 100.0 * worst_ratio);

    // C6: requantization tracks the live ACI level through the k-th order statistic.
    s = conformal::MondrianAciState{};
    conformal::init(s);
    conformal::requantize(s, 0, scores);
    check(s.tau[0] == 300.f, "requantize at alpha = 0.05: tau = score[k=301] (0-based 300)");
    conformal::observe(s, 0, 0.f);  // alpha = 0.05125 -> k = ceil(316 * 0.94875) = 300
    conformal::requantize(s, 0, scores);
    check(conformal::conformal_rank(315, double(s.alpha[0])) == 300 && s.tau[0] == 299.f, "No error widens alpha: k 301 -> 300");
    conformal::observe(s, 0, 1.f);  // alpha = 0.05125 - 0.025 * 0.94875 = 0.02753125 -> k = ceil(316 * 0.97246875) = 308
    conformal::requantize(s, 0, scores);
    check(conformal::conformal_rank(315, double(s.alpha[0])) == 308 && s.tau[0] == 307.f, "An answered error lowers alpha: k -> 308");
    conformal::requantize(s, 0, std::span<const float>());
    check(s.tau[0] == -std::numeric_limits<float>::infinity(), "Empty calibration scores: tau = -inf (fail-closed)");
    const float tiny[3] = {0.1f, 0.2f, 0.3f};
    s.alpha[1] = 5.f;  // alpha >= 1: rank clamps up to 1 (abstain, fail-closed); alpha <= 0 clamps down to n
    conformal::requantize(s, 1, tiny);
    const bool hi_ok = s.tau[1] == 0.1f;
    s.alpha[1] = -1.f;
    conformal::requantize(s, 1, tiny);
    check(hi_ok && s.tau[1] == 0.3f, "requantize clamps the rank into [1, n] for any alpha (>= 1 -> 1, <= 0 -> n)");

    // C7: deterministic 3-signal Pareto table (3 hallucination modes; each single signal sees exactly one).
    // Cold signals are a constant so the blind modes tie exactly -> AUROC is exact, not a Monte-Carlo estimate
    // (random cold signals would add Mann-Whitney noise of sigma ~ 0.019 at this sample size).
    constexpr int kPerMode = 300, kTotal = 4 * kPerMode;
    constexpr float kCold = 0.15f, kHot = 0.9f;
    std::vector<float> sq(kTotal, kCold), sd(kTotal, kCold), sg(kTotal, kCold), fused(kTotal);
    std::vector<uint8_t> lab(kTotal, 0);
    for (int i = kPerMode; i < kTotal; ++i) {
        lab[size_t(i)] = 1;
        if (i < 2 * kPerMode) sq[size_t(i)] = kHot;  // mode 1: quant cliff
        else if (i < 3 * kPerMode) sd[size_t(i)] = kHot;  // mode 2: doom
        else sg[size_t(i)] = kHot;  // mode 3: ungrounded path
    }
    for (int i = 0; i < kTotal; ++i) fused[size_t(i)] = conformal::nonconformity(sq[size_t(i)], sd[size_t(i)], sg[size_t(i)]);
    auto pair_fusion = [&](const std::vector<float>& a, const std::vector<float>& b) {
        std::vector<float> out(kTotal);
        for (int i = 0; i < kTotal; ++i) out[size_t(i)] = 0.5f * a[size_t(i)] + 0.5f * b[size_t(i)];
        return out;
    };
    const double a_q = auroc(sq, lab), a_d = auroc(sd, lab), a_g = auroc(sg, lab), a_f = auroc(fused, lab);
    const double a_qd = auroc(pair_fusion(sq, sd), lab), a_qg = auroc(pair_fusion(sq, sg), lab), a_dg = auroc(pair_fusion(sd, sg), lab);
    // Single: 300 hot x 300 cold credits 1 + 600 tied x 300 credits 1/2  ->  180000/270000 = 2/3 exactly.
    check(std::fabs(a_q - 2.0 / 3.0) < 1e-12 && std::fabs(a_d - 2.0 / 3.0) < 1e-12 && std::fabs(a_g - 2.0 / 3.0) < 1e-12,
          "Each single signal is blind to exactly 2 of 3 modes (AUROC == 2/3 exactly)");
    // Pair: 600 hot x 300 credits 1 + 300 tied x 300 credits 1/2  ->  225000/270000 = 5/6 exactly.
    check(std::fabs(a_qd - 5.0 / 6.0) < 1e-12 && std::fabs(a_qg - 5.0 / 6.0) < 1e-12 && std::fabs(a_dg - 5.0 / 6.0) < 1e-12,
          "Each signal pair is blind to exactly 1 of 3 modes (AUROC == 5/6 exactly)");
    check(a_f == 1.0 && a_f > a_qd && a_f > a_qg && a_f > a_dg && a_qd > a_q && a_qd > a_d && a_qg > a_g && a_dg > a_d,
          "3-signal fusion Pareto-dominates every single signal and pair (synthetic T12, exact)");
    std::printf("[N33 conformal] deterministic AUROC: q=%.4f d=%.4f g=%.4f qd=%.4f qg=%.4f dg=%.4f fused=%.1f "
                "(audited Repo-6M: 0.6664/0.6823/0.7869/0.7106/0.9852)\n", a_q, a_d, a_g, a_qd, a_qg, a_dg, a_f);

    // Opt-in, default OFF.
    static_assert(hf::nemochonk::n33::kDefaultEnabled == false);
    check(conformal::kDomainNames.size() == 5 && std::strcmp(conformal::kDomainNames[4], "Repo-6M") == 0,
          "5 Mondrian domains, named per the audit");
}

} // namespace

int main() {
    test_tension();
    test_slow79();
    test_conformal();
    std::printf("=== W110-E N33 ZERO-VRAM HOOKS CPU TEST: %d/%d checks PASS (%d FAIL) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
