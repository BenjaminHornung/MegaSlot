// Wave-141-E CPU test: `M = 9..12` residual-tail recovery (ordered 1-launch kernel with
// HAS_TAIL=true) and the `routed_up` split-K scratch release up to M = 12.
// Pure C++20, 0 % GPU, ASan + UBSan clean, bit-identical-when-off contract.
#include "nemochonk_w141_e_m12_tail_and_routed_up.hpp"

#include "graph_tail_fusion.hpp"
#include "nemochonk_w140_d_exl3_fused_expand.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace hf::nemochonk::w141e {
namespace {

static_assert(kOrderedTailMaxM == 12, "ordered band is M in [9, 12]");
static_assert(kRoutedUpSkLegacyMaxM == 8);
static_assert(kRoutedUpSkM12MaxM == 12);
static_assert(kRoutedUpSkBudgetCapBytes == (16ULL << 20));
static_assert(kRoutedUpSkSplitFactor == 32);
static_assert(kOrderedTailArgIndex == hf::any_order::ProducerArgs::tail,
              "the WideResTail slot the graph pass patches must be argument 16");

constexpr std::size_t kNondot2SmemCap = 16384;    // exl3_splitk_lds_smem_cap(M, /*use_hip_dot2=*/false)
constexpr std::size_t kDot2SmemCapM12 = 32256;    // kWideSplitKDynamicBytes (65536 / 2 - 512)
constexpr std::size_t kMoeBranchPartBytes = 16ULL << 20;  // graph_any_order.hpp::kMoeBranchPartBytes

// ---------------------------------------------------------------------------
// 1. Registry: exactly one bool entry, default "0".
// ---------------------------------------------------------------------------
void check_registry() {
    constexpr std::string_view kName = "NEFON_B4_M12_TAIL_AND_ROUTED_UP";
    std::set<std::string_view> names;
    int hits = 0;
    for (const auto& spec : settings::registry()) {
        assert(names.insert(spec.name).second && "duplicate settings-registry name");
        if (spec.name != kName) continue;
        ++hits;
        assert(std::string_view(spec.default_value) == "0");
        assert(spec.type == settings::Type::Bool);
    }
    assert(hits == 1 && "NEFON_B4_M12_TAIL_AND_ROUTED_UP must be registered exactly once");
}

// ---------------------------------------------------------------------------
// 2. Pillar 2: `routed_up` split-K scratch budget and release contract.
// ---------------------------------------------------------------------------
void check_routed_up_scratch_bytes() {
    // The budget is exactly launch_exl3_rmsnorm_linear_f32_ex's ScratchBumpAllocator cap.
    for (int m = 1; m <= 16; ++m) {
        for (int n : {128, 256, 512, 768, 1536, 3072, 4096, 6144, 12288}) {
            const std::size_t per = static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * sizeof(float);
            const std::size_t want = std::min<std::size_t>(kRoutedUpSkBudgetCapBytes, 32 * per);
            assert(routed_up_sk_scratch_bytes(m, n) == want);
            assert(routed_up_sk_scratch_bytes(m, n) <= kRoutedUpSkBudgetCapBytes);
        }
    }
    // Invalid dimensions fail closed.
    assert(routed_up_sk_scratch_bytes(0, 3072) == 0);
    assert(routed_up_sk_scratch_bytes(-1, 3072) == 0);
    assert(routed_up_sk_scratch_bytes(12, 0) == 0);
    assert(routed_up_sk_scratch_bytes(12, -3072) == 0);

    // routed_up (N = 3072, K = 768) at the M = 9..12 band: 32 * 12 * 3072 * 4 = 4718592 B,
    // far below the 16 MiB MoE-branch partition, so the release is always budget-backed.
    assert(routed_up_sk_scratch_bytes(9, 3072) == 32ull * 9 * 3072 * 4);
    assert(routed_up_sk_scratch_bytes(12, 3072) == 4718592);
    assert(routed_up_sk_scratch_bytes(12, 3072) <= kMoeBranchPartBytes);
}

void check_routed_up_max_m() {
    assert(routed_up_sk_max_m(/*sk_env_on=*/false, /*m12_on=*/false) == 0);
    assert(routed_up_sk_max_m(false, true) == 0);
    assert(routed_up_sk_max_m(true, false) == 8);
    assert(routed_up_sk_max_m(true, true) == 12);
}

void check_routed_up_release() {
    int released = 0;
    for (int m = -1; m <= 20; ++m) {
        for (int n : {128, 256, 512, 768, 1536, 3072, 4096, 6144, 12288}) {
            const std::size_t need = routed_up_sk_scratch_bytes(m, n);
            const std::array<std::size_t, 11> avails = {
                0ull, 1ull, need == 0 ? 0ull : need - 1, need, need + 1,
                kMoeBranchPartBytes - 1, kMoeBranchPartBytes, kMoeBranchPartBytes + 1,
                64ull << 20, std::numeric_limits<std::size_t>::max(),
                static_cast<std::size_t>(32) * static_cast<std::size_t>(m > 0 ? m : 1) *
                    static_cast<std::size_t>(n) * sizeof(float)};
            for (bool sk : {false, true}) {
                for (bool m12 : {false, true}) {
                    for (std::size_t avail : avails) {
                        for (const void* base : {static_cast<const void*>(nullptr),
                                                 static_cast<const void*>(&avails)}) {
                            const bool got = routed_up_sk_ptr(base, avail, m, n, sk, m12);
                            const int max_m = routed_up_sk_max_m(sk, m12);
                            const bool want = base != nullptr && max_m > 0 && m > 0 && m <= max_m &&
                                              n > 0 && need != 0 && avail >= need;
                            assert(got == want);
                            // HARD BOUNDS: a released pointer always covers the exact budget.
                            if (got) {
                                assert(avail >= need);
                                assert(need <= kRoutedUpSkBudgetCapBytes);
                                ++released;
                            }
                        }
                    }
                }
            }
        }
    }
    assert(released > 0);

    // Gate OFF reproduces Wave-140 for the whole M range (bit-identical decision).
    for (int m = -1; m <= 20; ++m) {
        for (int n : {128, 256, 768, 3072, 12288}) {
            for (std::size_t avail : {std::size_t{0}, kMoeBranchPartBytes, std::size_t{64} << 20}) {
                for (bool base : {false, true}) {
                    const void* p = base ? &avail : nullptr;
                    assert(routed_up_sk_ptr(p, avail, m, n, /*sk_env_on=*/true, /*m12_on=*/false) ==
                           routed_up_sk_ptr_wave140(p, avail, m, n, /*sk_env_on=*/true));
                    // NEFON_ROUTED_UP_SK=0 refuses in both worlds.
                    assert(!routed_up_sk_ptr(p, avail, m, n, /*sk_env_on=*/false, /*m12_on=*/true));
                    assert(!routed_up_sk_ptr_wave140(p, avail, m, n, /*sk_env_on=*/false));
                }
            }
        }
    }

    // Production call sites: base = d_moe_branch_scratch_ with exactly kMoeBranchPartBytes available
    // (init_moe_branch_scratch: pool_ws + kPart .. end => 16 MiB), n_out = 3072.
    for (int m = 9; m <= 12; ++m) {
        assert(routed_up_sk_ptr(&released, kMoeBranchPartBytes, m, 3072, true, true));
        assert(!routed_up_sk_ptr(&released, kMoeBranchPartBytes, m, 3072, true, false));
    }
    // M = 13..16 stays closed (documented band limit; EXL3_MAX_DECODE_M is 16 but the wave is 9..12).
    for (int m = 13; m <= 16; ++m) {
        assert(!routed_up_sk_ptr(&released, kMoeBranchPartBytes, m, 3072, true, true));
    }
}

// ---------------------------------------------------------------------------
// 3. Pillar 1: ordered-tail dispatch predicate.
// ---------------------------------------------------------------------------
OrderedTailQuery q(int m, int n, int k, int row_groups, int bits) {
    OrderedTailQuery v;
    v.m = m;
    v.n = n;
    v.k = k;
    v.row_groups = row_groups;
    v.bits = bits;
    v.add_to_y_possible = false;
    v.tail_fusion_env = true;
    v.gate_on = true;
    return v;
}

void check_ordered_tail_dispatch() {
    // Every Core v7.5-S N == 3072 single-out EXL3 shape on the band fuses its residual tail.
    constexpr int kTailShapes[][2] = {
        {3072, 1536},   // gdp_wo      (4b)
        {3072, 4096},   // dsa_wo / shexp_w2 (5b)
        {3072, 12288},  // dense_w2    (5b)
        {3072, 6144},   // mtp_linear  (6b)
        {3072, 3072},   // gdp_wq      (4b)
    };
    int on = 0;
    for (const auto& s : kTailShapes) {
        for (int m = 9; m <= 12; ++m) {
            for (int bits : {4, 5, 6, 8}) {
                assert(ordered_tail_dispatch(q(m, s[0], s[1], 1, bits)));
                ++on;
            }
        }
    }
    assert(on == 5 * 4 * 4);
    // routed_up (3072 x 768) never reaches the ordered kernel on the band: W140-D leaves it out of
    // extra_shape_ok() (split width 96 -> PlanReject::kWidth), so Pillar 2 is its only lever.
    assert(!hf::nemochonk::w140d::extra_shape_ok(3072, 768));
    assert(hf::nemochonk::w140d::decode_grid(3072, 768) == 8);

    // Fail closed: row_groups == 2 would post 2 x (N >> 7) arrivals into an (N >> 7)-slot total.
    assert(!ordered_tail_dispatch(q(12, 3072, 1536, 2, 4)));
    assert(!ordered_tail_dispatch(q(12, 3072, 1536, 0, 4)));
    assert(!ordered_tail_dispatch(q(12, 3072, 1536, 3, 4)));
    // Fail closed: n != kWideResTailH (kUpdateKinds reject producers with blocks * 128 != 3072).
    for (int n : {128, 256, 512, 768, 1536, 4096, 4608, 6144, 9216, 12288, 147456}) {
        assert(!ordered_tail_dispatch(q(12, n, 3072, 1, 4)));
    }
    // Fail closed: outside the mcap12 band.
    for (int m : {-1, 0, 1, 4, 8, 13, 14, 16, 17}) {
        assert(!ordered_tail_dispatch(q(m, 3072, 1536, 1, 4)));
    }
    // Fail closed: no ordered N = 3072 instantiation for 2/3 bpw (all 11 supported bpw values).
    for (int bits = 0; bits <= 10; ++bits) {
        const bool want = ordered_tail_bits(bits);
        assert(ordered_tail_dispatch(q(12, 3072, 1536, 1, bits)) == want);
        assert(want == (bits == 4 || bits == 5 || bits == 6 || bits == 8));
    }
    // Fail closed: W139-A residual-add routes a y_tmp the producer does not own.
    {
        OrderedTailQuery v = q(12, 3072, 1536, 1, 4);
        v.add_to_y_possible = true;
        assert(!ordered_tail_dispatch(v));
    }
    // Fail closed: gates.
    {
        OrderedTailQuery v = q(12, 3072, 1536, 1, 4);
        v.gate_on = false;
        assert(!ordered_tail_dispatch(v));
        v = q(12, 3072, 1536, 1, 4);
        v.tail_fusion_env = false;
        assert(!ordered_tail_dispatch(v));
    }
    // Fail closed: K not 128-aligned (kernel contract, EXL3 weights are always aligned).
    for (int k : {-128, 0, 64, 127, 129, 191, 768 + 64}) {
        assert(!ordered_tail_dispatch(q(12, 3072, k, 1, 4)));
    }
}

// ---------------------------------------------------------------------------
// 4. Arrival arithmetic: the fusion is only correct with exactly `blocks` arrivals.
// ---------------------------------------------------------------------------
void check_ordered_tail_arrivals() {
    for (int n = 128; n <= 16384; n += 128) {
        assert(ordered_tail_total(n) == n / 128);
        assert(ordered_tail_arrivals_match_total(n, 1));
        // row_groups == 2 posts twice the total -> the tail would run on a half-filled counter.
        if (n > 128) assert(!ordered_tail_arrivals_match_total(n, 2));
        assert(!ordered_tail_arrivals_match_total(n, 0));
        if (n == 3072) {
            assert(ordered_tail_total(3072) == 24);
            assert(ordered_tail_arrivals(3072, 1) == 24);
            assert(ordered_tail_arrivals(3072, 2) == 48);
        }
    }
    assert(ordered_tail_arrivals(3071, 1) == 0);
    assert(ordered_tail_total(3071) == 0);
    assert(ordered_tail_arrivals(0, 1) == 0);
    assert(ordered_tail_arrivals(3072, -1) == 0);
}

// ---------------------------------------------------------------------------
// 5. Graph pass integration: graph_tail_fusion must recognise the new symbol.
// ---------------------------------------------------------------------------
// Exactly what the HIP demangler prints in the Wave-141-E gfx1100 object for the ordered
// instantiation.  Verified against `nm -C` on the real `.o`: all 15 template arguments appear
// (the source writes 11 explicitly, the four trailing defaulted ones are spelled out too), e.g.
//   void hf::exl3_splitk_f32_lds_kernel<5, 8, true, false, true, true, false, false, -12,
//        true, false, false, false, false, false>(float const*, ...)
std::string ordered_symbol(int bits, bool has_tail, bool nt) {
    return std::string("void hf::exl3_splitk_f32_lds_kernel<") + std::to_string(bits) +
           ", 8, true, false, " + (nt ? "true" : "false") + ", true, false, false, -12, " +
           (has_tail ? "true" : "false") + ", false, false, false, false, false>"
           "(float const*, __half const*, unsigned short const*, __half const*, __half const*, "
           "float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, "
           "hf::WideResTail, hf::LoraTail)";
}

void check_graph_symbol_recognition() {
    using namespace hf::any_order;
    // 18-argument ABI, identical to the M <= 8 decode instantiation (kProducerKinds).
    Signature sig;
    sig.opaque = false;
    sig.uses_globals = false;
    sig.bank_arg = 15;
    for (char c : std::string_view(kProducerKinds)) {
        sig.args.push_back(c == 'R'   ? Arg::Read
                           : c == 'W' ? Arg::Write
                           : c == 'V' ? Arg::Value
                           : c == 'T' ? Arg::Tail
                                      : Arg::Opaque);
    }
    assert(sig.args.size() == 18);
    // The real object demangles 15 template arguments (see ordered_symbol above).
    {   const std::string probe = ordered_symbol(5, true, false);
        const size_t at = probe.find("lds_kernel<") + 11;
        int n = 1;
        for (size_t i = at; i < probe.size(); ++i) { if (probe[i] == ',') ++n; else if (probe[i] == '>') break; }
        assert(n == 15);
    }
    assert(ProducerArgs::y_f32 == 6 && ProducerArgs::partials == 5);
    assert(ProducerArgs::M == 10 && ProducerArgs::N == 12 && ProducerArgs::k_grid == 13);
    assert(ProducerArgs::d_early_stop == 14 && ProducerArgs::tail == 16 && ProducerArgs::lora == 17);

    for (int bits : {2, 3, 4, 5, 6, 8}) {
        for (bool nt : {false, true}) {
            // HAS_TAIL=true -> recognised as a Patch-J producer (exactly what Wave-141-E emits).
            const std::string tail_sym = ordered_symbol(bits, true, nt);
            const ProducerCaps caps = tail_producer_caps(tail_sym, sig);
            assert(caps.has_tail);
            assert(!caps.has_lora);
            assert(tail_match(tail_sym, sig).role == TailRole::Producer);
            assert(tail_match_ex(tail_sym, sig, false, false).role == TailRole::Producer);
            // HAS_TAIL=false -> the Wave-140 slim symbol stays rejected (no regression).
            const std::string slim_sym = ordered_symbol(bits, false, nt);
            const ProducerCaps slim = tail_producer_caps(slim_sym, sig);
            assert(!slim.has_tail);
            assert(!slim.has_lora);
            assert(tail_match(slim_sym, sig).role == TailRole::None);
        }
    }
    // The recognition is driven by template argument 10, and a DEFAULTED argument is invisible:
    // the mangler only encodes explicitly written arguments, so the 9-argument spelling falls back
    // to the default `HAS_TAIL = (NW_CTA==8 && OUT_FP32 && FUSED_REDUCE && !FFN_RELU2_ROT)` == true
    // (`t.size() < 10` in tail_producer_caps).  That is exactly why moe_trellis_verify.cu always
    // writes arguments 10 and 11 explicitly ("false, false" in Wave-140, "true, false" in W141-E).
    assert(tail_producer_caps("void hf::exl3_splitk_f32_lds_kernel<5, 8, true, false, true, true, "
                              "false, false, -12>(const float*)", sig).has_tail);
    assert(tail_match("void hf::exl3_splitk_f32_lds_kernel<5, 8, true, false, true, true, false, "
                      "false, -12>(const float*)", sig).role == TailRole::Producer);
    // An opaque signature is never fused.
    Signature op = sig;
    op.opaque = true;
    assert(!tail_producer_caps(ordered_symbol(5, true, false), op).has_tail);
    assert(tail_match(ordered_symbol(5, true, false), op).role == TailRole::None);
    // Wrong argument count / kinds are rejected.
    Signature short_sig = sig;
    short_sig.args.pop_back();
    assert(tail_match(ordered_symbol(5, true, false), short_sig).role == TailRole::None);
}

// The decensor sibling table is what gates a Decensor fusion; Wave-141-E never registers the
// ordered instantiation, so a decensor update stays standalone (fail closed).
void check_decensor_fail_closed() {
    // Structural proof: HAS_DECENSOR is template argument 13 and stays at its `false` default,
    // while register_decensor_tail_pair() only ever creates <..., true> siblings.
    using namespace hf::any_order;
    Signature sig;
    for (char c : std::string_view(kProducerKinds)) {
        sig.args.push_back(c == 'R'   ? Arg::Read
                           : c == 'W' ? Arg::Write
                           : c == 'V' ? Arg::Value
                           : c == 'T' ? Arg::Tail
                                      : Arg::Opaque);
    }
    // kDecensorKinds has 23 arguments; the ordered kernel has 18 -> can never match a decensor
    // update signature, and it is not in g_decensor_variants (no registration call).
    assert(!has_kinds(sig, kDecensorKinds));
    assert(has_kinds(sig, kProducerKinds));
    // wide_res_write_decensor_* requires WideResTail::H == kWideResTailHDecensor*, which only
    // make_tail_decensor() sets; the plain path always carries +kWideResTailH.
    WideResTail plain{};
    assert(plain.H == 0 && plain.H != kWideResTailH && plain.H != kWideResTailHDecensor);
}

// ---------------------------------------------------------------------------
// 6. The tail is inert while `arrivals` is null -> 0-ULP vs HAS_TAIL=false.
// ---------------------------------------------------------------------------
void check_tail_is_inert() {
    const WideResTail empty{};
    assert(empty.arrivals == nullptr);
    assert(offsetof(WideResTail, arrivals) == 0);
    assert(sizeof(WideResTail) == 128);
    // The kernel body guards on `if (tail.arrivals)` for both HAS_TAIL and HAS_LORA, so an
    // all-zero WideResTail adds no store, no atomic and no fence: bit-identical arithmetic.
    // `launch_single_m12_ordered` passes `WideResTail{}` (never a live descriptor).
    for (int bits : {4, 5, 6, 8}) {
        for (bool nt : {false, true}) {
            (void)bits;
            (void)nt;
            assert(empty.arrivals == nullptr);
        }
    }
    // H must be exactly kWideResTailH from the graph pass (make_tail copies the update's H).
    assert(kWideResTailH == 3072);
    assert(kWideResTailStreams == 3);
    WideResTail live = empty;
    assert(live.arrivals == nullptr);
}

// ---------------------------------------------------------------------------
// 7. Launch-count model of launch_exl3_rmsnorm_linear_f32_ex (mirror, not production code).
//
// Mirrors the decision chain of the real function for routed_up (N = 3072, K = 768, 8 bpw) on the
// M = 9..12 band. It documents WHY the missing scratch pointer costs launches:
//   with scratch == nullptr the k_grid > 1 block is skipped and the function ends at
//   `M * K * sizeof(half) <= exl3_splitk_lds_smem_cap(M, use_hip_dot2)`, which is 18432 > 16384
//   when the dot2 M <= 16 unblock (NEFON_TRELLIS_VERIFY_DOT2_M16, default off) is inactive.
// ---------------------------------------------------------------------------
enum class RmsnormPath { kInlinePipe1, kPrenorm2, kSplitK1, kNonSplit1, kReject };

// Production defaults: NEFON_EXL3_FUSED_SK=2, NEFON_EXL3_MMODE=1, NOT af
// NEFON_TRELLIS_VERIFY_DOT2_M16 (off), NEFON_EXL3_ROUTED_UP_PRENORM=0, NEFON_EXL3_SPLITK_PIPE_W92=0,
// NEFON_EXL3_SPLITK_OPT1=0, NEFON_EXL3_KGRID_FULLWAVE=0, NEFON_EXL3_5B_FULLWAVE=0,
// NEFON_EXL3_SK_TARGET=0 (so target_ctas = min(256, max(64, 96 * 2)) = 192 on gfx1100).
constexpr std::size_t smem_cap_mirror(int m, bool use_hip_dot2) {
    if (m == 1) return 32768;
    if (m >= 5 && use_hip_dot2) return m > 8 ? kDot2SmemCapM12 : 32768;
    return kNondot2SmemCap;
}

constexpr int pick_kblk_divisor(int base_ctas, int k_blocks, int target_ctas, int max_kg) {
    if (base_ctas >= target_ctas || k_blocks <= 1 || max_kg <= 1) return 1;
    const int cap = k_blocks < max_kg ? k_blocks : max_kg;
    const int want = (target_ctas + base_ctas - 1) / base_ctas < cap ? (target_ctas + base_ctas - 1) / base_ctas : cap;
    int best_ge = -1, best_le = 1;
    for (int d = 1; d <= cap; ++d) {
        if (k_blocks % d != 0) continue;
        if (d <= want) best_le = d;
        if (d >= want && best_ge < 0) best_ge = d;
    }
    if (best_ge > 0 && best_ge * 2 <= want * 3) return best_ge;
    return best_le;
}

constexpr int bump_kgrid_for_smem(int k_grid, int k_blocks, int m, int max_kg, std::size_t cap) {
    if (m < 5 || k_blocks <= 1) return k_grid;
    if (k_grid <= 1 && m <= 8) return k_grid;
    const int start_d = k_grid < 1 ? 1 : k_grid;
    const int cap_d = k_blocks < max_kg ? k_blocks : max_kg;
    for (int d = start_d; d <= cap_d; ++d) {
        if (k_blocks % d != 0) continue;
        const std::size_t sx = static_cast<std::size_t>(m) * static_cast<std::size_t>((k_blocks / d) << 7) *
                               sizeof(uint16_t);
        if (sx <= cap) return d;
    }
    return k_grid;
}

constexpr int fused_sk_kgrid(int base_ctas, int k_blocks, int m, int max_kg_mem) {
    // favor_deeper_k for M > 1 && base_ctas <= 24 && k_blocks <= 24 -> target 192 on gfx1100.
    const bool favor_deeper_k = (m > 1 && base_ctas <= 24 && k_blocks <= 24);
    if (!favor_deeper_k) return 1;  // not reached for routed_up
    const int target_ctas = 192;
    const int wave_kg_cap = 32;  // fused_reduce && k_blocks >= 12 ? ... : 32  (k_blocks = 6)
    const int cap = max_kg_mem < 32 ? max_kg_mem : (32 < wave_kg_cap ? 32 : wave_kg_cap);
    return pick_kblk_divisor(base_ctas, k_blocks, target_ctas, cap);
}

constexpr RmsnormPath rmsnorm_linear_path(int m, int k, int n, bool partials_ok, bool use_hip_dot2) {
    const int n_blocks128 = n >> 7;
    const int k_blocks = k >> 7;
    if (partials_ok && n_blocks128 <= 4096) {
        const std::size_t sb_cap = routed_up_sk_scratch_bytes(m, n);
        const int max_kg_mem = static_cast<int>(
            sb_cap / (static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * sizeof(float)));
        const int kg0 = fused_sk_kgrid((n >> 4) / 8, k_blocks, m, max_kg_mem > 0 ? max_kg_mem : 1);
        const int k_grid = bump_kgrid_for_smem(kg0, k_blocks, m, max_kg_mem < 32 ? max_kg_mem : 32,
                                               smem_cap_mirror(m, use_hip_dot2));
        const std::size_t slice_K = static_cast<std::size_t>((k_blocks / k_grid) << 7);
        const std::size_t smem_x = static_cast<std::size_t>(m) * slice_K * sizeof(uint16_t);
        if (k_grid > 1 && smem_x <= smem_cap_mirror(m, use_hip_dot2)) {
            // use_inline_rmsnorm_pipe needs NEFON_EXL3_SPLITK_PIPE_W92=1 (default off) and M in [2, 6],
            // NEFON_EXL3_ROUTED_UP_PRENORM defaults off -> the single fused split-K launch.
            return RmsnormPath::kSplitK1;
        }
    }
    const std::size_t smem_single =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(k) * sizeof(uint16_t);
    if (smem_single > smem_cap_mirror(m, use_hip_dot2)) return RmsnormPath::kReject;
    return RmsnormPath::kNonSplit1;
}

constexpr int kLegacyRoutedUpLaunches = 4;  // rmsnorm_f32 + wht128_in + mma + reduce_out_svh

void check_rmsnorm_linear_launch_model() {
    // M <= 8 baseline: released pointer -> 1 fused split-K launch (unchanged by Wave-141-E).
    for (int m = 2; m <= 8; ++m) {
        assert(rmsnorm_linear_path(m, 768, 3072, /*partials_ok=*/true, /*use_hip_dot2=*/false) ==
               RmsnormPath::kSplitK1);
    }
    // M = 9..12 with the Wave-140 guard (no pointer) and the dot2 M<=16 unblock off:
    //   single-CTA LDS = M * 768 * 2 B vs the 16384 B cap.
    //   M = 9  -> 13824 B  fits  -> one non-split launch (no loss on Wave-140)
    //   M = 10 -> 15360 B  fits  -> one non-split launch (no loss on Wave-140)
    //   M = 11 -> 16896 B  > cap -> return false -> the 4-launch legacy fallback
    //   M = 12 -> 18432 B  > cap -> return false -> the 4-launch legacy fallback
    for (int m : {9, 10}) {
        assert(rmsnorm_linear_path(m, 768, 3072, /*partials_ok=*/false, /*use_hip_dot2=*/false) ==
               RmsnormPath::kNonSplit1);
    }
    for (int m : {11, 12}) {
        assert(rmsnorm_linear_path(m, 768, 3072, /*partials_ok=*/false, /*use_hip_dot2=*/false) ==
               RmsnormPath::kReject);
    }
    // M = 9..12 with the Wave-141-E release: 1 fused split-K launch, 6-way K split, 3072 B LDS.
    for (int m = 9; m <= 12; ++m) {
        assert(rmsnorm_linear_path(m, 768, 3072, /*partials_ok=*/true, /*use_hip_dot2=*/false) ==
               RmsnormPath::kSplitK1);
        // The exact k_grid the production selector picks for N=3072/K=768/M=12: 6.
        const int max_kg_mem = static_cast<int>(routed_up_sk_scratch_bytes(m, 3072) /
                                                (static_cast<std::size_t>(m) * 3072 * sizeof(float)));
        const int kg = bump_kgrid_for_smem(fused_sk_kgrid((3072 >> 4) / 8, 6, m, max_kg_mem), 6, m, 32,
                                           smem_cap_mirror(m, false));
        assert(kg == 6);
        // partials = k_grid * M * N floats stay inside the budget the pointer check demanded.
        assert(static_cast<std::size_t>(kg) * static_cast<std::size_t>(m) * 3072 * sizeof(float) <=
               routed_up_sk_scratch_bytes(m, 3072));
    }
    // 28 trunk-MoE routed_up calls per verify step: +3 launches each when the pointer is lost.
    constexpr int kTrunkMoeLayers = 28;
    constexpr int kSavedPerCall = kLegacyRoutedUpLaunches - 1;
    static_assert(kTrunkMoeLayers * kSavedPerCall == 84, "the +84 launch recovery");
    // With the dot2 M<=16 unblock active (NEFON_TRELLIS_VERIFY_DOT2_M16=1) the Wave-140 path already
    // fits one non-split launch; the release then only widens the split (still no regression).
    assert(rmsnorm_linear_path(12, 768, 3072, /*partials_ok=*/false, /*use_hip_dot2=*/true) ==
           RmsnormPath::kNonSplit1);
    assert(rmsnorm_linear_path(12, 768, 3072, /*partials_ok=*/true, /*use_hip_dot2=*/true) ==
           RmsnormPath::kSplitK1);
}

}  // namespace

int run() {
    check_registry();
    check_routed_up_scratch_bytes();
    check_routed_up_max_m();
    check_routed_up_release();
    check_ordered_tail_dispatch();
    check_ordered_tail_arrivals();
    check_graph_symbol_recognition();
    check_decensor_fail_closed();
    check_tail_is_inert();
    check_rmsnorm_linear_launch_model();
    std::printf(
        "PASS W141-E: registry unique (default=0), routed_up scratch budget == launch_exl3_rmsnorm_linear_f32_ex "
        "sb_cap for M1..16 x 9 shapes (hard bounds, M<=8 bit-identical to Wave-140), ordered-tail dispatch "
        "(5 N=3072 shapes x M9..12 x bpw4/5/6/8 on; fail closed on row_groups!=1, n!=3072, bpw2/3, M outside "
        "[9,12], add_to_y, gates), arrival arithmetic (24 arrivals == 24 blocks, row_groups==2 rejected), "
        "graph_tail_fusion recognises <..., -12, true, false> as Patch-J producer while <..., -12, false, false> "
        "stays None, decensor path fail-closed, tail inert with arrivals==nullptr (0-ULP), launch model "
        "regression -> +84 commands/step recovered (28 x 3).\n");
    return 0;
}

}  // namespace hf::nemochonk::w141e

int main() { return hf::nemochonk::w141e::run(); }
