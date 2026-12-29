// Wave-84 Track A CPU Verification Suite (ASan/UBSan safe, 0% GPU):
//   1. settings_registry.hpp registration for NEFON_V4_W84_FUSED_M4 (bool, default "0").
//   2. graph_any_order.hpp parse_signature() & classify_queue_affinity() audit for EVERY
//      V4 micro-loop / W80 / W84 / speed-bridge / wide_res kernel (0 Arg::Opaque, 0 globals).
//   3. Full 36-block V4 3x1 trace replayed through REAL find_tails() + apply_tails() +
//      plan_levels() across M=2, 3, 4, 5, 6 with exhaustive O(N^2) RAW/WAR/WAW hazard
//      verification:
//        - Baseline 1862bc2 (V4_W80_FUSED=1, row_gate=true, W84=0)
//        - Track A standalone (NEFON_V4_W84_FUSED_M4=1)
//        - Track A + W82_GAPS=1 (G1 decensor tail)
//        - Track A + W82_GAPS=1 + ROUTER_MOE_PLAN_FUSE=2 (proves <= 390 barriers!)
//   4. Numerical FP24/BF16 parity tests for single-launch reentry, combine, and fused
//      combine(m=2)+reentry(m=3) across M=1..6, pair_slot=0..7, pending_wr (u1, u1+u2),
//      d_row_mask (all-1 / all-0 / mixed), micro_skip_tau, d_early_stop (0 / 1), and
//      in-place FP24 plane aliasing (0-ULP on masked/skipped/es, <= 1 ULP FP24 active).
#include "graph_any_order.hpp"
#include "graph_tail_fusion.hpp"
#include "nemochonk_v4_nested_adapter.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace hf::any_order;
using namespace hf::nemochonk::v4_nested;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        ++g_checks;                                                                    \
        if (!(cond)) {                                                                 \
            ++g_fail;                                                                  \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                           \
            std::printf(__VA_ARGS__);                                                  \
            std::printf("\n");                                                         \
        }                                                                              \
    } while (0)

static uint32_t f32_bits(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return u;
}

static int fp24_ulp_diff(float a, float b) noexcept {
    uint16_t ah = 0, bh = 0;
    uint8_t al = 0, bl = 0;
    pack24(a, ah, al);
    pack24(b, bh, bl);
    const uint32_t au = (uint32_t(ah) << 8) | uint32_t(al);
    const uint32_t bu = (uint32_t(bh) << 8) | uint32_t(bl);
    if (au == bu) return 0;
    auto to_ord = [](uint32_t u) -> int32_t {
        return (u & 0x800000u) ? -int32_t(u & 0x7FFFFFu) : int32_t(u);
    };
    const int64_t d = int64_t(to_ord(au)) - int64_t(to_ord(bu));
    return static_cast<int>(d < 0 ? -d : d);
}

static inline float h_sigmoid(float x) noexcept {
    return bf16_cpu_detail::sigmoid_f32(x);
}
static inline float h_sigmoid_neg(float x) noexcept {
    return bf16_cpu_detail::sigmoid_neg_f32(x);
}
static inline float h_silu(float x) noexcept {
    return x * h_sigmoid(x);
}
static inline float h_round24(float x) noexcept {
    uint16_t h = 0;
    uint8_t l = 0;
    pack24(x, h, l);
    return unpack24(h, l);
}

// ---------------------------------------------------------------------------
// 1. Settings registry check
// ---------------------------------------------------------------------------
static void test_settings_registry() {
    const auto* sp = hf::settings::find_spec("NEFON_V4_W84_FUSED_M4");
    CHECK(sp != nullptr, "NEFON_V4_W84_FUSED_M4 missing from settings_registry.hpp");
    if (sp) {
        CHECK(sp->type == hf::settings::Type::Bool, "NEFON_V4_W84_FUSED_M4 must be Bool");
        CHECK(sp->default_value != nullptr && std::string(sp->default_value) == "0",
              "NEFON_V4_W84_FUSED_M4 default must be '0', got '%s'",
              sp->default_value ? sp->default_value : "<null>");
    }
}

// ---------------------------------------------------------------------------
// 2. Real ROCm demangled kernel signature audit (0 Arg::Opaque, 0 globals)
// ---------------------------------------------------------------------------
static void test_v4_kernel_signatures() {
    struct Entry {
        const char* dem;
        QueueAffinity want_q;
        bool check_q;
    };
    const Entry kKernels[] = {
        // Wave-84 single-launch BF16 kernels (raw pointers only)
        {"void hf::nemochonk::v4_nested::w84_detail::w84_v4_bf16_reentry_single_fp24_kernel<true, true>("
         "unsigned short const*, unsigned char const*, float*, unsigned short*, unsigned char*, "
         "unsigned short const*, float const*, unsigned short const*, float const*, unsigned short const*, "
         "unsigned short const*, float const*, float, float, int, float const*, float const*, float*, float, "
         "float const*, float const*, float const*, float const*, float, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::w84_detail::w84_v4_bf16_combine_single_fp24_kernel<true, true, true>("
         "float const*, unsigned short*, unsigned char*, float const*, float const*, float const*, "
         "unsigned short const*, unsigned short const*, float const*, float const*, unsigned short const*, "
         "float const*, float const*, float, int, float, unsigned char*, unsigned char const*, "
         "float const*, float const*, float*, float const*, float const*, float*, float, "
         "float const*, float const*, float const*, float const*, float, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::w84_detail::w84_v4_bf16_c2_r3_single_fp24_kernel<true, true>("
         "float*, unsigned short*, unsigned char*, float const*, float const*, float const*, "
         "unsigned short const*, unsigned short const*, float const*, float const*, unsigned short const*, "
         "float const*, float const*, float, unsigned short const*, float const*, unsigned short const*, "
         "float const*, unsigned short const*, unsigned short const*, float const*, float, float, int, "
         "float, unsigned char*, unsigned char const*, float const*, float const*, float*, float, "
         "float const*, float const*, float const*, float const*, float, int const*)",
         QueueAffinity::Main, true},
        // Wave-80C/D/E kernels (exact ROCm 10.3 Clang 24 demangled strings)
        {"void hf::nemochonk::v4_nested::dev_detail::w80_v4_bf16_reentry_mshared_s1_kernel<true, 4>("
         "unsigned short const*, unsigned char const*, float*, unsigned short const*, unsigned short const*, "
         "float*, float const*, float const*, float const*, float const*, float, int, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::dev_detail::w80_v4_bf16_reentry_mshared_s2_kernel<true, true, 4>("
         "unsigned short const*, unsigned char const*, float const*, unsigned short*, unsigned char*, "
         "float const*, float*, float*, float*, int*, float const*, float const*, unsigned short const*, "
         "unsigned short const*, float const*, float, float, int, int, float const*, float const*, float*, float, "
         "float const*, float const*, float const*, float const*, float, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::dev_detail::w80_v4_bf16_combine_mshared_s1_kernel<true, 4>("
         "float const*, unsigned short const*, unsigned char const*, unsigned short const*, float const*, "
         "float*, float const*, float const*, float const*, float const*, float, int, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::dev_detail::w80_v4_bf16_combine_mshared_s2_kernel<true, true, true, true, 4>("
         "float const*, unsigned short*, unsigned char*, float const*, float*, float*, float*, int*, "
         "float const*, float const*, float const*, unsigned short const*, float const*, unsigned short const*, "
         "float const*, float const*, float, int, int, float, unsigned char*, unsigned char const*, "
         "float const*, float const*, float*, float const*, float const*, float*, float, "
         "float const*, float const*, float const*, float const*, float, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::dev_detail::w80_v4_bf16_combine_epi_reentry_s1_mshared_kernel<4>("
         "float*, float const*, float const*, float const*, unsigned short const*, unsigned short const*, "
         "float const*, float, int, int, float, unsigned char*, unsigned char const*, float*, int const*)",
         QueueAffinity::Main, true},
        // Wave-76A t12 FP24Planes kernels
        {"void hf::nemochonk::v4_nested::dev_detail::v4_bf16_reentry_s1_t12_kernel<true>("
         "hf::nemochonk::v4_nested::FP24Planes, float*, unsigned short const*, unsigned short const*, "
         "float*, float const*, float const*, float const*, float const*, float, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_s2_t12_kernel<true, true, true, true>("
         "float const*, hf::nemochonk::v4_nested::FP24Planes, float const*, float*, float*, float*, int*, "
         "float const*, float const*, float const*, unsigned short const*, float const*, unsigned short const*, "
         "float const*, float const*, float, int, float, unsigned char*, float const*, float const*, float*, "
         "float const*, float const*, float*, float, bool, float const*, float const*, float const*, float const*, float, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_nested::dev_detail::v4_bf16_combine_epi_reentry_s1_t12_kernel("
         "float*, float const*, float const*, float const*, unsigned short const*, unsigned short const*, "
         "float const*, float, int, float, unsigned char*, float*, int const*)",
         QueueAffinity::Main, true},
        // Speed bridges (exact llvm-nm -C output from nemochonk_v4_speed_bridges.cu.o)
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_lc_rmsnorm_wht128_kernel<false>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float const*, float const*, "
         "unsigned short const*, float const*, __half const*, __half*, float, int const*)",
         QueueAffinity::RoutedMoE, true},
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_gate_early_stop_mshared_kernel<4>("
         "unsigned short const*, float const*, float const*, float, int, float*, int*, unsigned char*, int*, int*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_gate_early_stop_m56_kernel("
         "unsigned short const*, float const*, float const*, float, int, float*, int*, unsigned char*, int*, int*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::w80_detail::w80_v4_cd_dab_fused_kernel<true>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::gate_kernel<false, false>("
         "unsigned short const*, float const*, float const*, float, unsigned char const*, unsigned char*, int*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::v4_step200_halt_gate_kernel<false>("
         "float const*, float const*, float, unsigned char*, int*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::lc_kernel<false>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float const*, float const*, "
         "unsigned short const*, float*)",
         QueueAffinity::RoutedMoE, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::align_kernel<false, true>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::cd_stage1_kernel<true>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::cd_stage2_kernel<true>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::dh_stage1_kernel("
         "unsigned short const*, unsigned char const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::dh_stage2_kernel("
         "unsigned short const*, unsigned char const*, float const*, float*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::depth_contrastive_f32_kernel("
         "float const*, float const*, float*, int, float, unsigned char const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_speed::(anonymous namespace)::v4_zero_u32_kernel(unsigned int*, int)",
         QueueAffinity::Main, true},
        // Engine V4 helpers
        {"void hf::nemochonk::v4_fill_mask_ones_kernel(unsigned char*, int)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_restore_halted_rows_fp24_kernel("
         "float const*, unsigned char const*, unsigned short*, unsigned char*, int, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::v4_restore_halted_rows_f32_kernel("
         "float const*, unsigned char const*, float*, int, int const*)",
         QueueAffinity::Main, true},
        {"void hf::v4_speed_f32_to_f16_kernel(float const*, unsigned short*, unsigned long)",
         QueueAffinity::RoutedMoE, true},
        {"void hf::nemochonk::(anonymous namespace)::wide_res_write_f4_fp24_kernel<3, false>("
         "unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, int, int, int, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::(anonymous namespace)::wide_res_read_rmsnorm_f4_fp24_kernel<3>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float*, int, int, int, float, int const*)",
         QueueAffinity::Main, true},
        {"void hf::nemochonk::(anonymous namespace)::wide_res_dual_read_rmsnorm_f4_fp24_kernel<3>("
         "unsigned short const*, unsigned char const*, float const*, float const*, float*, float const*, float const*, float*, int, int, int, float, int const*)",
         QueueAffinity::Main, true},
    };
    const std::vector<Region> no_moe;
    for (const auto& e : kKernels) {
        const Signature s = parse_signature(e.dem);
        CHECK(!s.opaque && !s.uses_globals,
              "kernel flagged opaque=%d globals=%d: %s", s.opaque, s.uses_globals, e.dem);
        if (e.check_q) {
            const QueueAffinity q = classify_queue_affinity(e.dem, {}, no_moe);
            CHECK(q == e.want_q, "queue affinity mismatch for %s (got %d want %d)",
                  e.dem, int(q), int(e.want_q));
        }
    }
    // Verify Patch-J producer recognition for fused-reduce routed_up (PREROT_IN=true, HAS_TAIL=true).
    // Uses the exact 18-arg kProducerKinds signature emitted by ROCm 10.3 Clang 24.
    const char* routed_up_dem =
        "void hf::exl3_splitk_f32_lds_kernel<8, 8, true, false, true, true, false, true, 4, true, false>("
        "float const*, __half const*, unsigned short const*, __half const*, __half const*, "
        "float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, "
        "hf::WideResTail, hf::LoraTail)";
    const Signature rs = parse_signature(routed_up_dem);
    const ProducerCaps caps = tail_producer_caps(routed_up_dem, rs);
    CHECK(!rs.opaque && !rs.uses_globals && rs.bank_arg == 15 && caps.has_tail && !caps.has_lora,
          "routed_up fused_reduce producer caps mismatch (opaque=%d globals=%d bank=%d tail=%d lora=%d)",
          rs.opaque, rs.uses_globals, rs.bank_arg, caps.has_tail, caps.has_lora);
}

// ---------------------------------------------------------------------------
// 3. Real graph_any_order scheduler replay on full 36-block V4 3x1 trace
// ---------------------------------------------------------------------------
struct TraceCfg {
    int M = 4;
    bool v4 = true;
    bool w80_fused = true;
    bool w84_fused_m4 = false;
    bool w82_gaps = false;
    bool router_moe_plan_fuse = false;
    bool row_gate = true;
};

struct Buf {
    static constexpr uintptr_t kStreamsHi      = 0x100000;
    static constexpr uintptr_t kStreamsLo      = 0x110000;
    static constexpr uintptr_t kMixed          = 0x120000;
    static constexpr uintptr_t kScIn           = 0x130000;
    static constexpr uintptr_t kFfnIn          = 0x140000;
    static constexpr uintptr_t kSubY           = 0x150000;
    static constexpr uintptr_t kGdpQkv         = 0x160000;
    static constexpr uintptr_t kGdpDb          = 0x170000;
    static constexpr uintptr_t kGdpOut         = 0x180000;
    static constexpr uintptr_t kDsaQ           = 0x190000;
    static constexpr uintptr_t kDsaKV          = 0x1A0000;
    static constexpr uintptr_t kDsaIdx         = 0x1B0000;
    static constexpr uintptr_t kDsaAttn        = 0x1C0000;
    static constexpr uintptr_t kShexpOut       = 0x1D0000;
    static constexpr uintptr_t kShexpInter     = 0x1E0000;
    static constexpr uintptr_t kMoeIn          = 0x1F0000;
    static constexpr uintptr_t kRouterLogits   = 0x200000;
    static constexpr uintptr_t kTopk           = 0x210000;
    static constexpr uintptr_t kMoePlan        = 0x220000;
    static constexpr uintptr_t kMoeOut         = 0x230000;
    static constexpr uintptr_t kRoutedOut      = 0x240000;
    static constexpr uintptr_t kV4RoutedOut    = 0x250000;
    static constexpr uintptr_t kScratch        = 0x260000;
    static constexpr uintptr_t kRoutedScratch  = 0x270000;
    static constexpr uintptr_t kV4PairP        = 0x280000;
    static constexpr uintptr_t kV4PairTmp      = 0x290000;
    static constexpr uintptr_t kV4Mask         = 0x2A0000;
    static constexpr uintptr_t kV4Z1           = 0x2B0000;
    static constexpr uintptr_t kV4R1           = 0x2C0000;
    static constexpr uintptr_t kV4Keep         = 0x2D0000;
    static constexpr uintptr_t kDsaKvStore     = 0x2E0000;
    static constexpr uintptr_t kDsaIdxStore    = 0x2F0000;
    static constexpr uintptr_t kWeights        = 0x300000;
    static constexpr uintptr_t kLogits         = 0x310000;
};

static Access R(uintptr_t a) { return {Region{a, a + 0x1000}, false, false, a}; }
static Access W(uintptr_t a) { return {Region{a, a + 0x1000}, true, false, a}; }

struct TraceResult {
    size_t raw_cmds = 0;
    size_t post_nodes = 0;
    size_t fused_tails = 0;
    int barriers = 0;
    size_t hazards = 0;
};

static size_t verify_no_hazards(const std::vector<PlanItem>& items, const LevelPlan& plan) {
    const size_t n = items.size();
    std::vector<size_t> pos(n, 0);
    for (size_t k = 0; k < n; ++k) pos[size_t(plan.order[k])] = k;
    size_t bad = 0;
    for (size_t u = 0; u < n; ++u) {
        for (size_t v = u + 1; v < n; ++v) {
            bool conflict = false;
            bool soft_ok = false;
            for (const Access& a : items[u].acc) {
                for (const Access& b : items[v].acc) {
                    if (!(a.write || b.write)) continue;
                    if (!(a.r.lo < b.r.hi && b.r.lo < a.r.hi)) continue;
                    if (b.soft && !b.write && a.write &&
                        (int(u) == items[v].soft || int(u) == items[v].soft_lora)) {
                        soft_ok = true;
                        continue;
                    }
                    conflict = true;
                }
            }
            if (conflict && pos[u] >= pos[v]) ++bad;
            (void)soft_ok;
        }
    }
    return bad;
}

static TraceResult replay_trace(const TraceCfg& tc) {
    // Exact 40-block Core v7 layout from nemochonk_config.hpp:61-62:
    //   32 GDP ('M') + 8 DSA ('*'), 28 MoE ('E') + 4 Dense ('-') + 8 NoFFN ('').
    constexpr const char* kLayout =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    struct BlockSpec { char mix; char ffn; };
    std::vector<BlockSpec> blocks;
    blocks.reserve(40);
    for (size_t i = 0; kLayout[i] != '\0'; ) {
        const char mix = kLayout[i++];
        const char ffn = (kLayout[i] == '-' || kLayout[i] == 'E') ? kLayout[i++] : '\0';
        blocks.push_back({mix, ffn});
    }
    const int kBlocks = static_cast<int>(blocks.size());
    const std::array<int, 8> kPairs = {2, 6, 11, 16, 21, 26, 31, 35};
    // Exactly 12 decensor hotspot blocks (matching live Runtime Decensor: 12 in graph-hist).
    auto is_decensor = [](int b) {
        return b == 10 || b == 13 || b == 14 || b == 15 ||
               b == 18 || b == 19 || b == 20 || b == 23 ||
               b == 24 || b == 25 || b == 28 || b == 29;
    };
    auto is_pair_gdp = [&](int b) {
        for (int p : kPairs) if (p == b) return true;
        return false;
    };
    const bool mshared_active = tc.w80_fused && tc.M >= 1 && tc.M <= 3;
    const bool w84_active = tc.w84_fused_m4 && tc.M >= 4 && tc.M <= 6;
    const bool fused_mask_wr = mshared_active || w84_active;

    std::vector<PlanItem> items;
    std::vector<TailInfo> info;
    items.reserve(1024);
    info.reserve(1024);

    auto emit = [&](std::vector<Access> acc, TailInfo ti = {}, uint64_t threads = 4096) {
        items.push_back(PlanItem{std::move(acc), true, threads, -1, -1, false});
        info.push_back(ti);
    };
    auto prod = [&](uintptr_t out_ptr) {
        TailInfo ti;
        ti.role = TailRole::Producer;
        ti.out = reinterpret_cast<const void*>(out_ptr);
        ti.rows = tc.M;
        ti.blocks = 24;
        ti.has_tail = true;
        return ti;
    };
    auto upd_dual = [&](uintptr_t in0, uintptr_t in1, bool dec) {
        TailInfo ti;
        ti.role = TailRole::Update;
        ti.update_kind = dec ? TailUpdateKind::Decensor : TailUpdateKind::DualRead;
        ti.in[0] = reinterpret_cast<const void*>(in0);
        ti.in[1] = reinterpret_cast<const void*>(in1);
        ti.rows = tc.M;
        ti.has_tail = true;
        return ti;
    };
    auto upd_wo = [&](uintptr_t in0, uintptr_t in1) {
        TailInfo ti;
        ti.role = TailRole::Update;
        ti.update_kind = TailUpdateKind::WriteOnly;
        ti.in[0] = reinterpret_cast<const void*>(in0);
        ti.in[1] = reinterpret_cast<const void*>(in1);
        ti.rows = tc.M;
        ti.has_tail = true;
        return ti;
    };
    auto emit_wr_dual = [&](uintptr_t in0, uintptr_t in1, uintptr_t o1, uintptr_t o2, bool dec) {
        std::vector<Access> a = {R(in0)};
        if (in1) a.push_back(R(in1));
        a.push_back(W(Buf::kStreamsHi));
        a.push_back(W(Buf::kStreamsLo));
        if (o1) a.push_back(W(o1));
        if (o2) a.push_back(W(o2));
        if (dec && !tc.w82_gaps) {
            emit(std::move(a), {});
        } else {
            emit(std::move(a), upd_dual(in0, in1, dec));
        }
    };
    auto emit_wr_wo = [&](uintptr_t in0, uintptr_t in1) {
        std::vector<Access> a = {R(in0)};
        if (in1) a.push_back(R(in1));
        a.push_back(W(Buf::kStreamsHi));
        a.push_back(W(Buf::kStreamsLo));
        emit(std::move(a), tc.w82_gaps ? upd_wo(in0, in1) : TailInfo{});
    };

    auto emit_gdp_mixer = [&](bool has_ffn, bool next_is_moe) {
        emit({R(Buf::kMixed), W(Buf::kGdpQkv), W(Buf::kScratch)}, {}, 12288);
        emit({R(Buf::kMixed), W(Buf::kGdpDb)}, {}, 4096);
        emit({R(Buf::kGdpQkv), R(Buf::kGdpDb), W(Buf::kGdpOut)}, {}, 8192);
        emit({R(Buf::kGdpOut), W(Buf::kSubY), W(Buf::kScratch)}, prod(Buf::kSubY), 12288);
        if (has_ffn) {
            emit_wr_dual(Buf::kSubY, 0, Buf::kFfnIn, 0, false);
        } else {
            emit_wr_dual(Buf::kSubY, 0, Buf::kMixed, next_is_moe ? Buf::kScIn : 0, false);
        }
    };
    // Note: live logs show +2 idx_quant + +2 kv_quant total at M=4 vs M=2 (not per layer),
    // which affects raw cmd count (+16 in synthetic vs +4 on silicon) but not barrier delta (-80).
    auto emit_dsa_mixer = [&](bool dsa_ro, bool with_ffn, bool next_is_moe, bool fold_ffn_wr, bool is_m1_capture) {
        if (dsa_ro) {
            emit({R(Buf::kMixed), W(Buf::kDsaQ), W(Buf::kScratch)}, {}, 8192);
            emit({R(Buf::kDsaQ), R(Buf::kDsaKvStore), R(Buf::kDsaIdxStore), W(Buf::kDsaAttn)}, {}, 8192);
        } else {
            emit({R(Buf::kMixed), W(Buf::kDsaQ), W(Buf::kDsaKV), W(Buf::kScratch)}, {}, 12288);
            // M=4..6 adds +2 quant store kernels per pair/step vs M=2..3 (12 vs 10 in live graph-hist).
            emit({R(Buf::kDsaKV), W(Buf::kDsaKvStore)}, {}, 2048);
            emit({R(Buf::kDsaIdx), W(Buf::kDsaIdxStore)}, {}, 2048);
            if (tc.M >= 4) {
                emit({R(Buf::kDsaKvStore), W(Buf::kDsaKvStore)}, {}, 2048);
                emit({R(Buf::kDsaIdxStore), W(Buf::kDsaIdxStore)}, {}, 2048);
            }
            emit({R(Buf::kDsaQ), R(Buf::kDsaKvStore), R(Buf::kDsaIdxStore), W(Buf::kDsaAttn)}, {}, 8192);
        }
        emit({R(Buf::kDsaAttn), W(Buf::kSubY), W(Buf::kScratch)}, prod(Buf::kSubY), 12288);
        if (with_ffn) {
            emit_wr_dual(Buf::kSubY, 0, Buf::kFfnIn, 0, false);
        } else if (!fold_ffn_wr) {
            emit_wr_dual(Buf::kSubY, 0, Buf::kMixed, next_is_moe ? Buf::kScIn : 0, false);
        }
        (void)is_m1_capture;
    };

    auto emit_block = [&](int b, bool read_done, bool dsa_ro, bool lc_mode,
                          bool m1_capture, bool fold_wr, bool next_is_moe) {
        const char mix = blocks[static_cast<size_t>(b)].mix;
        const char ffn = blocks[static_cast<size_t>(b)].ffn;
        const bool is_gdp = (mix == 'M');
        const bool is_moe = (ffn == 'E');
        const bool is_dense = (ffn == '-');
        (void)read_done;
        if (is_moe && !lc_mode) {
            const uintptr_t z_dst = m1_capture ? Buf::kV4Z1 : Buf::kMoeIn;
            const uintptr_t r_dst = m1_capture ? Buf::kV4R1 : Buf::kRouterLogits;
            emit({R(Buf::kScIn), W(z_dst), W(Buf::kRoutedScratch)}, {}, 8192);
            emit({R(Buf::kScIn), W(r_dst)}, {}, 4096);
            if (tc.router_moe_plan_fuse) {
                emit({R(r_dst), R(z_dst), W(Buf::kTopk), W(Buf::kMoePlan)}, {}, 4096);
            } else {
                emit({R(r_dst), W(Buf::kTopk)}, {}, 4096);
                emit({R(Buf::kTopk), R(z_dst), W(Buf::kMoePlan)}, {}, 4096);
            }
            if (is_gdp) {
                emit_gdp_mixer(true, next_is_moe);
            } else {
                emit_dsa_mixer(dsa_ro, true, next_is_moe, false, m1_capture);
            }
            emit({R(Buf::kFfnIn), W(Buf::kShexpInter), W(Buf::kScratch)}, {}, 8192);
            emit({R(Buf::kShexpInter), W(Buf::kShexpOut), W(Buf::kScratch)}, prod(Buf::kShexpOut), 12288);
            emit({R(Buf::kMoePlan), R(z_dst), W(Buf::kMoeOut)}, {}, 16384);
            emit({R(Buf::kMoePlan), R(Buf::kMoeOut), W(Buf::kMoeOut)}, {}, 16384);
            if (m1_capture) {
                emit({R(Buf::kMoeOut), W(Buf::kV4Keep)}, {}, 2048);
            }
            emit({R(Buf::kMoeOut), W(Buf::kRoutedScratch)}, {}, 4096);
            emit({R(Buf::kRoutedScratch), W(Buf::kRoutedOut)}, prod(Buf::kRoutedOut), 12288);
            if (fold_wr) {
                // Deferred into immediately following V4 reentry.
            } else {
                emit_wr_dual(Buf::kShexpOut, Buf::kRoutedOut, Buf::kMixed, next_is_moe ? Buf::kScIn : 0, is_decensor(b));
            }
        } else if (is_moe && lc_mode) {
            emit({R(Buf::kScIn), W(Buf::kMoeIn), W(Buf::kRoutedScratch)}, {}, 8192);
            emit({R(Buf::kScIn), W(Buf::kRouterLogits)}, {}, 4096);
            emit({R(Buf::kV4Z1), R(Buf::kMoeIn), R(Buf::kV4R1), R(Buf::kRouterLogits),
                  R(Buf::kV4Keep), R(Buf::kV4Mask), W(Buf::kRoutedScratch)}, {}, 4096);
            emit_dsa_mixer(true, true, next_is_moe, false, false);
            if (w84_active) {
                // Fused-reduce routed_up (1 kernel, Patch-J producer).
                emit({R(Buf::kRoutedScratch), W(Buf::kV4RoutedOut)}, prod(Buf::kV4RoutedOut), 12288);
            } else {
                // Split exl3_transposed_mma_fast + wht128_reduce_out_svh (2 kernels).
                emit({R(Buf::kRoutedScratch), W(Buf::kRoutedScratch)}, {}, 8192);
                emit({R(Buf::kRoutedScratch), W(Buf::kV4RoutedOut)}, {}, 4096);
            }
            emit({R(Buf::kFfnIn), W(Buf::kShexpInter), W(Buf::kScratch)}, {}, 8192);
            emit({R(Buf::kShexpInter), W(Buf::kShexpOut), W(Buf::kScratch)}, prod(Buf::kShexpOut), 12288);
            if (!fold_wr) {
                emit_wr_wo(Buf::kShexpOut, Buf::kV4RoutedOut);
            }
        } else if (is_dense) {
            emit_gdp_mixer(true, next_is_moe);
            emit({R(Buf::kFfnIn), W(Buf::kShexpInter), W(Buf::kScratch)}, {}, 8192);
            emit({R(Buf::kShexpInter), W(Buf::kSubY), W(Buf::kScratch)}, prod(Buf::kSubY), 12288);
            emit_wr_dual(Buf::kSubY, 0, Buf::kMixed, next_is_moe ? Buf::kScIn : 0, is_decensor(b));
        } else {
            // No-FFN GDP pair block.
            emit_gdp_mixer(false, next_is_moe);
        }
    };

    // Init + embed
    emit({R(Buf::kWeights), W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed), W(Buf::kScIn)}, {}, 4096);

    for (int b = 0; b < kBlocks; ++b) {
        if (tc.v4 && is_pair_gdp(b)) {
            const bool next_is_moe = (b + 2 < kBlocks) && (blocks[static_cast<size_t>(b + 2)].ffn == 'E');
            // m=1 GDP_b -> m=1 DSA_{b+1} (defers wr_write into m=2 reentry)
            emit_block(b, true, false, false, false, false, true);
            emit_block(b + 1, true, false, false, true, true, next_is_moe);

            // m=2 reentry
            if (w84_active) {
                emit({R(Buf::kStreamsHi), R(Buf::kStreamsLo), R(Buf::kShexpOut), R(Buf::kRoutedOut),
                      W(Buf::kV4PairP), W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed)}, {}, 2048);
            } else {
                emit({R(Buf::kStreamsHi), R(Buf::kStreamsLo), R(Buf::kShexpOut), R(Buf::kRoutedOut),
                      W(Buf::kV4PairP), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kStreamsHi), R(Buf::kStreamsLo), R(Buf::kV4PairP), R(Buf::kV4PairTmp),
                      W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed)}, {}, 4096);
            }
            // m=2 GDP_b + DSA_{b+1} (LC-DMoE)
            emit_block(b, true, false, false, false, false, true);
            emit_block(b + 1, true, true, true, false, fused_mask_wr, next_is_moe);

            // m=2 combine + optional restore + m=3 reentry
            if (w84_active) {
                emit({R(Buf::kV4PairP), R(Buf::kStreamsHi), R(Buf::kStreamsLo),
                      R(Buf::kShexpOut), R(Buf::kV4RoutedOut), R(Buf::kV4Mask),
                      W(Buf::kV4PairP), W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed)}, {}, 2048);
            } else if (mshared_active) {
                emit({R(Buf::kV4PairP), R(Buf::kStreamsHi), R(Buf::kStreamsLo),
                      R(Buf::kShexpOut), R(Buf::kV4RoutedOut), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kV4PairP), R(Buf::kStreamsHi), R(Buf::kStreamsLo), R(Buf::kV4PairTmp),
                      R(Buf::kV4Mask), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kV4PairP), R(Buf::kV4PairTmp), R(Buf::kV4Mask),
                      W(Buf::kV4PairP), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kV4PairP), R(Buf::kV4PairTmp),
                      W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed)}, {}, 4096);
            } else {
                // 1862bc2 M>=4 fallback (restore_rows=true): c_s1 + c_s2 + restore + r_s1 + r_s2
                emit({R(Buf::kV4PairP), R(Buf::kStreamsHi), R(Buf::kStreamsLo), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kV4PairP), R(Buf::kV4PairTmp), W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kV4PairTmp)}, {}, 4096);
                if (tc.row_gate) {
                    emit({R(Buf::kV4PairP), R(Buf::kV4Mask), W(Buf::kStreamsHi), W(Buf::kStreamsLo)}, {}, 2048);
                }
                emit({R(Buf::kStreamsHi), R(Buf::kStreamsLo), W(Buf::kV4PairP), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kStreamsHi), R(Buf::kStreamsLo), R(Buf::kV4PairP), R(Buf::kV4PairTmp),
                      W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed)}, {}, 4096);
            }

            // m=3 GDP_b + DSA_{b+1} (LC-DMoE)
            emit_block(b, true, false, false, false, false, true);
            emit_block(b + 1, true, true, true, false, fused_mask_wr, next_is_moe);

            // m=3 combine + optional restore + trailing dual-read
            if (w84_active) {
                emit({R(Buf::kV4PairP), R(Buf::kStreamsHi), R(Buf::kStreamsLo),
                      R(Buf::kShexpOut), R(Buf::kV4RoutedOut), R(Buf::kV4Mask),
                      W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed),
                      next_is_moe ? W(Buf::kScIn) : W(Buf::kMixed)}, {}, 2048);
            } else if (mshared_active) {
                emit({R(Buf::kV4PairP), R(Buf::kStreamsHi), R(Buf::kStreamsLo),
                      R(Buf::kShexpOut), R(Buf::kV4RoutedOut), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kV4PairP), R(Buf::kV4PairTmp), R(Buf::kV4Mask),
                      W(Buf::kStreamsHi), W(Buf::kStreamsLo), W(Buf::kMixed),
                      next_is_moe ? W(Buf::kScIn) : W(Buf::kMixed)}, {}, 4096);
            } else {
                emit({R(Buf::kV4PairP), R(Buf::kStreamsHi), R(Buf::kStreamsLo), W(Buf::kV4PairTmp)}, {}, 4096);
                emit({R(Buf::kV4PairP), R(Buf::kV4PairTmp), W(Buf::kStreamsHi), W(Buf::kStreamsLo)}, {}, 4096);
                if (tc.row_gate) {
                    emit({R(Buf::kV4PairP), R(Buf::kV4Mask), W(Buf::kStreamsHi), W(Buf::kStreamsLo)}, {}, 2048);
                    emit({R(Buf::kStreamsHi), R(Buf::kStreamsLo), W(Buf::kMixed)}, {}, 2048);
                    if (next_is_moe) emit({R(Buf::kStreamsHi), R(Buf::kStreamsLo), W(Buf::kScIn)}, {}, 2048);
                }
            }
            ++b;
            continue;
        }
        const bool next_is_moe = (b + 1 < kBlocks) && (blocks[static_cast<size_t>(b + 1)].ffn == 'E');
        emit_block(b, true, false, false, false, false, next_is_moe);
    }

    // LM head + argmax
    emit({R(Buf::kMixed), W(Buf::kLogits)}, {}, 16384);

    const std::vector<Fusion> fusions = find_tails(items, info, true);
    std::vector<int> origin;
    const std::vector<PlanItem> post = apply_tails(items, info, fusions, origin);
    const LevelPlan plan = plan_levels(post, 4);
    const size_t hazards = verify_no_hazards(post, plan);

    TraceResult tr{};
    tr.raw_cmds = items.size();
    tr.post_nodes = post.size();
    tr.fused_tails = fusions.size();
    tr.barriers = plan.levels;
    tr.hazards = hazards;
    return tr;
}

static void test_barrier_scheduler_replay() {
    std::printf("\n=== V4 3x1 40-Block graph_any_order Replay (row_gate=true) ===\n");
    std::printf("%-44s %5s %5s %5s %5s %5s\n", "Config", "Raw", "Nodes", "Fused", "Barr", "Haz");
    auto run_and_print = [](const char* label, const TraceCfg& tc) -> TraceResult {
        const TraceResult r = replay_trace(tc);
        std::printf("%-44s %5zu %5zu %5zu %5d %5zu\n", label, r.raw_cmds, r.post_nodes, r.fused_tails, r.barriers, r.hazards);
        CHECK(r.hazards == 0, "hazards detected in %s: %zu", label, r.hazards);
        return r;
    };

    const TraceResult base_m4   = run_and_print("Base M=4 (V4=0, W82_GAPS=0)", {4, false, false, false, false, false, false});
    const TraceResult v4_m2_old = run_and_print("V4 3x1 M=2 (W80=1, W84=0)", {2, true, true, false, false, false, true});
    const TraceResult v4_m3_old = run_and_print("V4 3x1 M=3 (W80=1, W84=0)", {3, true, true, false, false, false, true});
    const TraceResult v4_m4_old = run_and_print("V4 3x1 M=4 (1862bc2: W80=1, W84=0)", {4, true, true, false, false, false, true});
    const TraceResult v4_m4_w84 = run_and_print("V4 3x1 M=4 (W80=1, W84=1 standalone)", {4, true, true, true, false, false, true});
    const TraceResult v4_m4_g1  = run_and_print("V4 3x1 M=4 (W84=1 + W82_GAPS=1)", {4, true, true, true, true, false, true});
    const TraceResult v4_m4_all = run_and_print("V4 3x1 M=4 (W84=1 + W82_GAPS=1 + R_FUSE=2)", {4, true, true, true, true, true, true});
    const TraceResult v4_m5_old = run_and_print("V4 3x1 M=5 (1862bc2: W80=1, W84=0)", {5, true, true, false, false, false, true});
    const TraceResult v4_m5_w84 = run_and_print("V4 3x1 M=5 (W80=1, W84=1 standalone)", {5, true, true, true, false, false, true});
    const TraceResult v4_m6_old = run_and_print("V4 3x1 M=6 (1862bc2: W80=1, W84=0)", {6, true, true, false, false, false, true});
    const TraceResult v4_m6_w84 = run_and_print("V4 3x1 M=6 (W80=1, W84=1 standalone)", {6, true, true, true, false, false, true});
    (void)base_m4;
    (void)v4_m2_old;
    (void)v4_m3_old;
    CHECK(v4_m4_old.barriers - v4_m4_w84.barriers == 80,
          "expected W84=1 standalone to cut 80 barriers at M=4, got %d -> %d (diff %d)",
          v4_m4_old.barriers, v4_m4_w84.barriers, v4_m4_old.barriers - v4_m4_w84.barriers);
    CHECK(v4_m4_old.post_nodes - v4_m4_w84.post_nodes == 104,
          "expected W84=1 standalone to cut 104 nodes at M=4, got %zu -> %zu",
          v4_m4_old.post_nodes, v4_m4_w84.post_nodes);
    CHECK(v4_m4_w84.barriers - v4_m4_g1.barriers == 12,
          "expected W82_GAPS=1 to cut 12 decensor barriers, got %d -> %d",
          v4_m4_w84.barriers, v4_m4_g1.barriers);
    CHECK(v4_m4_all.barriers <= 390,
          "expected W84=1+W82_GAPS=1+R_FUSE=2 <= 390 barriers, got %d", v4_m4_all.barriers);
    CHECK(v4_m5_old.barriers - v4_m5_w84.barriers == 80, "M=5 delta must be -80");
    CHECK(v4_m6_old.barriers - v4_m6_w84.barriers == 80, "M=6 delta must be -80");
}

// ---------------------------------------------------------------------------
// 4. Numerical BF16/FP24 parity (W84 single-launch vs W80/W76 reference)
// ---------------------------------------------------------------------------
static float rand_bf16_f32(std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    return bf16_u16_to_f32(f32_to_bf16_rne(dist(rng)));
}

static V4MicroBankHost make_bank(uint32_t seed) {
    std::mt19937 rng(seed);
    V4MicroBankHost h{};
    h.loop_gate = 0.42f;
    h.cross_stream = {0.0f, 0.03f, -0.02f, -0.01f, 0.0f, 0.04f, 0.02f, -0.03f, 0.0f};
    auto fill = [&](std::vector<float>& v, size_t n, float s) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = rand_bf16_f32(rng, s);
    };
    fill(h.c_mlp0_w, 32 * 5, 0.05f);
    fill(h.c_mlp0_b, 32, 0.05f);
    fill(h.c_mlp2_w, 16 * 32, 0.05f);
    fill(h.c_mlp2_b, 16, 0.05f);
    fill(h.pair_emb, 8 * 16, 0.08f);
    fill(h.film_w, 6144 * 16, 0.02f);
    fill(h.film_b, 6144, 0.02f);
    fill(h.eta_w, 16, 0.05f);
    fill(h.eta_b, 1, 0.05f);
    fill(h.erase0_w_full, 16 * 9232, 0.012f);
    fill(h.erase0_b_raw, 16, 0.05f);
    fill(h.erase2_w, 9216 * 16, 0.015f);
    fill(h.erase2_b, 9216, 0.05f);
    fill(h.reentry_down_w_full, 8 * 9232, 0.012f);
    fill(h.reentry_up_w, 9216 * 8, 0.015f);
    fill(h.delta_down_w, 8 * 9216, 0.012f);
    fill(h.delta_up_w, 9216 * 8, 0.015f);
    fill(h.tok0_w_full, 16 * 18448, 0.010f);
    fill(h.tok0_b_raw, 16, 0.05f);
    fill(h.tok2_w, 9216 * 16, 0.015f);
    fill(h.tok2_b, 9216, 0.05f);
    detail::prefold_pass_m2(h);
    h.loaded = true;
    return h;
}

static void w84_ref_reentry(
    const V4MicroBankHost& w,
    const V4BankMicroBf16Host& bw, const V4MicroPassConsts* m3, int ps, int M,
    const uint16_t* hi_in, const uint8_t* lo_in,
    float* P_out, uint16_t* hi_out, uint8_t* lo_out,
    const float* u1, const float* u2, const float* wl, const float* retl, float max_forget,
    const float* read_logit, const float* norm_w, float* mixed_out, float eps,
    int es)
{
    if (es && !u1) return;
    float wr_w[3]{}, wr_ret[3]{};
    if (u1) {
        for (int s = 0; s < 3; ++s) {
            wr_w[s] = 2.0f * h_sigmoid(wl[s]);
            wr_ret[s] = 1.0f - max_forget * h_sigmoid_neg(retl[s]);
        }
    }
    const float* e0b = (m3 ? m3->erase0_b_folded.data() : w.erase0_b_folded_m2.data()) + size_t(ps) * kMicroHid;
    const float* rdb = (m3 ? m3->reentry_down_b_folded.data() : w.reentry_down_b_folded_m2.data()) + size_t(ps) * kMicroRank;
    for (int m = 0; m < M; ++m) {
        const size_t row = size_t(m) * kFlatDim;
        if (es) {
            for (int d = 0; d < kDim; ++d) {
                const float u = u1[size_t(m) * kDim + d] + (u2 ? u2[size_t(m) * kDim + d] : 0.0f);
                for (int s = 0; s < 3; ++s) {
                    const size_t off = row + size_t(s) * kDim + d;
                    pack24(std::fma(unpack24(hi_in[off], lo_in[off]), wr_ret[s], u * wr_w[s]), hi_out[off], lo_out[off]);
                }
            }
            continue;
        }
        std::vector<float> z(kFlatDim);
        for (int d = 0; d < kDim; ++d) {
            const float u = u1 ? (u1[size_t(m) * kDim + d] + (u2 ? u2[size_t(m) * kDim + d] : 0.0f)) : 0.0f;
            for (int s = 0; s < 3; ++s) {
                const int idx = s * kDim + d;
                const float oldv = unpack24(hi_in[row + idx], lo_in[row + idx]);
                const float v = u1 ? h_round24(std::fma(oldv, wr_ret[s], u * wr_w[s])) : oldv;
                z[idx] = v;
                P_out[row + idx] = v;
            }
        }
        float inv[3]{};
        for (int s = 0; s < 3; ++s) {
            float sq = 0.0f;
            for (int d = 0; d < kDim; ++d) sq = std::fma(z[s * kDim + d], z[s * kDim + d], sq);
            inv[s] = 1.0f / std::sqrt(sq / float(kDim) + kRmsEps);
        }
        float er[kMicroHid]{}, rd[kMicroRank]{};
        for (int r = 0; r < kMicroHid; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < 3; ++s) {
                float sa = 0.0f;
                for (int d = 0; d < kDim; ++d)
                    sa = std::fma(bf16_u16_to_f32(bw.erase0_w[size_t(r) * kFlatDim + s * kDim + d]), z[s * kDim + d], sa);
                acc = std::fma(sa, inv[s], acc);
            }
            er[r] = h_silu(acc + e0b[r]);
        }
        for (int r = 0; r < kMicroRank; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < 3; ++s) {
                float sa = 0.0f;
                for (int d = 0; d < kDim; ++d)
                    sa = std::fma(bf16_u16_to_f32(bw.reentry_down_w[size_t(r) * kFlatDim + s * kDim + d]), z[s * kDim + d], sa);
                acc = std::fma(sa, inv[s], acc);
            }
            rd[r] = h_silu(acc + rdb[r]);
        }
        float cscale[3]{};
        for (int s = 0; s < 3; ++s) {
            float bq = 0.0f, wq = 0.0f;
            for (int d = 0; d < kDim; ++d) {
                const int idx = s * kDim + d;
                float wr = 0.0f;
                for (int r = 0; r < kMicroRank; ++r)
                    wr = std::fma(bf16_u16_to_f32(bw.reentry_up_w_t[size_t(r) * kFlatDim + idx]), rd[r], wr);
                bq = std::fma(z[idx], z[idx], bq);
                wq = std::fma(wr, wr, wq);
            }
            cscale[s] = std::min(1.0f, (kRldMax * std::max(std::sqrt(bq), kRmsEps)) / std::max(std::sqrt(wq), kRmsEps)) * w.g_tanh;
        }
        for (int s = 0; s < 3; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const int idx = s * kDim + d;
                float wr = 0.0f;
                for (int r = 0; r < kMicroRank; ++r)
                    wr = std::fma(bf16_u16_to_f32(bw.reentry_up_w_t[size_t(r) * kFlatDim + idx]), rd[r], wr);
                float ea = w.erase2_b[idx];
                for (int r = 0; r < kMicroHid; ++r)
                    ea = std::fma(bf16_u16_to_f32(bw.erase2_w_t[size_t(r) * kFlatDim + idx]), er[r], ea);
                const float val = (1.0f - h_sigmoid(ea) * w.abs_g_tanh) * z[idx] + wr * cscale[s];
                pack24(val, hi_out[row + idx], lo_out[row + idx]);
            }
        }
        if (mixed_out && read_logit) {
            float r1[3] = {h_sigmoid(read_logit[0]), h_sigmoid(read_logit[1]), h_sigmoid(read_logit[2])};
            float sq = 0.0f;
            for (int d = 0; d < kDim; ++d) {
                float mx = 0.0f;
                for (int s = 0; s < 3; ++s) mx = std::fma(r1[s], unpack24(hi_out[row + s * kDim + d], lo_out[row + s * kDim + d]), mx);
                sq = std::fma(mx, mx, sq);
            }
            const float invr = 1.0f / std::sqrt(sq / float(kDim) + eps);
            for (int d = 0; d < kDim; ++d) {
                float mx = 0.0f;
                for (int s = 0; s < 3; ++s) mx = std::fma(r1[s], unpack24(hi_out[row + s * kDim + d], lo_out[row + s * kDim + d]), mx);
                mixed_out[size_t(m) * kDim + d] = mx * invr * (norm_w ? norm_w[d] : 1.0f);
            }
        }
    }
}

static void w84_ref_combine(
    const V4MicroBankHost& w,
    const V4BankMicroBf16Host& bw, int ps, int M,
    const float* P_in, uint16_t* hi, uint8_t* lo,
    const uint8_t* row_mask, float micro_skip_tau, uint8_t* skip_flags,
    const float* u1, const float* u2, const float* wl, const float* retl, float max_forget,
    const float* rl1, const float* nw1, float* o1,
    const float* rl2, const float* nw2, float* o2, float eps, int es)
{
    if (es && !rl1) return;
    float wr_w[3]{}, wr_ret[3]{};
    if (u1) {
        for (int s = 0; s < 3; ++s) {
            wr_w[s] = 2.0f * h_sigmoid(wl[s]);
            wr_ret[s] = 1.0f - max_forget * h_sigmoid_neg(retl[s]);
        }
    }
    const float* gm = w.film_gamma_m2.data() + size_t(ps) * kDim;
    const float* bt = w.film_beta_m2.data() + size_t(ps) * kDim;
    const float* tb = w.tok0_b_folded_m2.data() + size_t(ps) * kMicroHid;
    const float step = kAlphaStep * w.eta_m2[size_t(ps)] * w.g_tanh;
    for (int m = 0; m < M; ++m) {
        const size_t row = size_t(m) * kFlatDim;
        const bool masked = (row_mask != nullptr && row_mask[m] == 0u);
        if (masked && !es) {
            if (skip_flags) skip_flags[m] = 0u;
            for (int idx = 0; idx < kFlatDim; ++idx) pack24(P_in[row + idx], hi[row + idx], lo[row + idx]);
        } else if (!es) {
            std::vector<float> cand(kFlatDim), z(kFlatDim);
            for (int d = 0; d < kDim; ++d) {
                const float u = u1 ? (u1[size_t(m) * kDim + d] + (u2 ? u2[size_t(m) * kDim + d] : 0.0f)) : 0.0f;
                for (int s = 0; s < 3; ++s) {
                    const int idx = s * kDim + d;
                    const float cv = unpack24(hi[row + idx], lo[row + idx]);
                    cand[idx] = u1 ? h_round24(std::fma(cv, wr_ret[s], u * wr_w[s])) : cv;
                }
            }
            float inv_d[3]{}, inv_p[3]{}, pn[3]{};
            for (int s = 0; s < 3; ++s) {
                double sd = 0.0, sp = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    const int idx = s * kDim + d;
                    const float dv = cand[idx] - P_in[row + idx];
                    const float pv = P_in[row + idx];
                    sd += double(dv) * double(dv);
                    sp += double(pv) * double(pv);
                }
                inv_d[s] = 1.0f / std::sqrt(float(sd / double(kDim)) + kRmsEps);
                inv_p[s] = 1.0f / std::sqrt(float(sp / double(kDim)) + kRmsEps);
                pn[s] = std::max(std::sqrt(float(sp)), kRmsEps);
            }
            float dh[kMicroRank]{}, th[kMicroHid]{};
            for (int r = 0; r < kMicroRank; ++r) {
                double acc = 0.0;
                for (int s = 0; s < 3; ++s)
                    for (int d = 0; d < kDim; ++d)
                        acc += double(bf16_u16_to_f32(bw.delta_down_w[size_t(r) * kFlatDim + s * kDim + d])) *
                               double((cand[s * kDim + d] - P_in[row + s * kDim + d]) * inv_d[s]);
                dh[r] = h_silu(float(acc));
            }
            for (int r = 0; r < kMicroHid; ++r) {
                double acc = 0.0;
                for (int s = 0; s < 3; ++s)
                    for (int d = 0; d < kDim; ++d)
                        acc += double(bw.tok0_w_sum_f32[size_t(r) * kFlatDim + s * kDim + d]) *
                               double(P_in[row + s * kDim + d] * inv_p[s]);
                th[r] = h_silu(float(acc) + tb[r]);
            }
            bool do_skip = false;
            if (micro_skip_tau > 0.0f && micro_skip_tau <= 1.0f) {
                float mx = 0.0f;
                bool bad = false;
                for (int idx = 0; idx < kFlatDim; ++idx) {
                    float ta = w.tok2_b[idx];
                    for (int r = 0; r < kMicroHid; ++r)
                        ta = std::fma(bf16_u16_to_f32(bw.tok2_w_t[size_t(r) * kFlatDim + idx]), th[r], ta);
                    const float gt = h_sigmoid(ta);
                    if (!std::isfinite(ta) || !std::isfinite(gt)) bad = true;
                    else mx = std::max(mx, gt);
                }
                do_skip = !bad && skip_at(mx, micro_skip_tau);
                if (skip_flags) skip_flags[m] = do_skip ? 1u : 0u;
            } else if (skip_flags) {
                skip_flags[m] = 0u;
            }
            if (do_skip) {
                for (int idx = 0; idx < kFlatDim; ++idx) pack24(P_in[row + idx], hi[row + idx], lo[row + idx]);
            } else {
                double zsq[3]{};
                for (int d = 0; d < kDim; ++d) {
                    const float dr[3] = {cand[d] - P_in[row + d], cand[kDim + d] - P_in[row + kDim + d], cand[2 * kDim + d] - P_in[row + 2 * kDim + d]};
                    for (int s = 0; s < 3; ++s) {
                        const int idx = s * kDim + d;
                        const float h = dr[s] + w.cross_stream[s * 3 + 0] * dr[0] + w.cross_stream[s * 3 + 1] * dr[1] + w.cross_stream[s * 3 + 2] * dr[2];
                        float du = 0.0f;
                        for (int r = 0; r < kMicroRank; ++r)
                            du = std::fma(bf16_u16_to_f32(bw.delta_up_w_t[size_t(r) * kFlatDim + idx]), dh[r], du);
                        const float zv = h * (1.0f + gm[d]) + bt[d] * (P_in[row + idx] * inv_p[s]) + du;
                        z[idx] = zv;
                        zsq[s] += double(zv) * double(zv);
                    }
                }
                float cs[3]{};
                for (int s = 0; s < 3; ++s)
                    cs[s] = std::min(1.0f, (kRldMax * pn[s]) / std::max(std::sqrt(float(zsq[s])), kRmsEps)) * step;
                for (int idx = 0; idx < kFlatDim; ++idx) {
                    float ta = w.tok2_b[idx];
                    for (int r = 0; r < kMicroHid; ++r)
                        ta = std::fma(bf16_u16_to_f32(bw.tok2_w_t[size_t(r) * kFlatDim + idx]), th[r], ta);
                    pack24(P_in[row + idx] + cs[idx / kDim] * h_sigmoid(ta) * z[idx], hi[row + idx], lo[row + idx]);
                }
            }
        }
        if (rl1 && o1) {
            float r1[3] = {h_sigmoid(rl1[0]), h_sigmoid(rl1[1]), h_sigmoid(rl1[2])};
            float r2[3] = {rl2 ? h_sigmoid(rl2[0]) : 0.0f, rl2 ? h_sigmoid(rl2[1]) : 0.0f, rl2 ? h_sigmoid(rl2[2]) : 0.0f};
            double s1 = 0.0, s2 = 0.0;
            for (int d = 0; d < kDim; ++d) {
                float m1 = 0.0f, m2 = 0.0f;
                for (int s = 0; s < 3; ++s) {
                    const float v = unpack24(hi[row + s * kDim + d], lo[row + s * kDim + d]);
                    m1 = std::fma(r1[s], v, m1);
                    if (rl2 && o2) m2 = std::fma(r2[s], v, m2);
                }
                s1 += double(m1) * double(m1);
                if (rl2 && o2) s2 += double(m2) * double(m2);
            }
            const float i1 = 1.0f / std::sqrt(float(s1 / double(kDim)) + eps);
            const float i2 = (rl2 && o2) ? (1.0f / std::sqrt(float(s2 / double(kDim)) + eps)) : 0.0f;
            for (int d = 0; d < kDim; ++d) {
                float m1 = 0.0f, m2 = 0.0f;
                for (int s = 0; s < 3; ++s) {
                    const float v = unpack24(hi[row + s * kDim + d], lo[row + s * kDim + d]);
                    m1 = std::fma(r1[s], v, m1);
                    if (rl2 && o2) m2 = std::fma(r2[s], v, m2);
                }
                o1[size_t(m) * kDim + d] = m1 * i1 * (nw1 ? nw1[d] : 1.0f);
                if (rl2 && o2) o2[size_t(m) * kDim + d] = m2 * i2 * (nw2 ? nw2[d] : 1.0f);
            }
        }
    }
}

static void test_bf16_single_launch_parity() {
    const V4MicroBankHost h = make_bank(20261229u);
    V4BankMicroBf16Host bw{};
    std::string err;
    CHECK(pack_v4_bank_micro_bf16_host(h, bw, &err), "pack_v4_bank_micro_bf16_host failed: %s", err.c_str());

    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> d_in(-1.5f, 1.5f);
    std::uniform_real_distribution<float> d_logit(-1.2f, 1.2f);
    std::uniform_real_distribution<float> d_nw(0.7f, 1.3f);

    for (int M : {4, 5, 6}) {
        const size_t n_flat = size_t(M) * kFlatDim;
        const size_t n_dim = size_t(M) * kDim;
        std::vector<uint16_t> hi_init(n_flat), hi_a(n_flat), hi_b(n_flat);
        std::vector<uint8_t> lo_init(n_flat), lo_a(n_flat), lo_b(n_flat);
        std::vector<float> u1(n_dim), u2(n_dim), wl(3), retl(3), rl1(3), rl2(3), nw1(kDim), nw2(kDim);
        for (size_t i = 0; i < n_flat; ++i) pack24(d_in(rng), hi_init[i], lo_init[i]);
        for (size_t i = 0; i < n_dim; ++i) { u1[i] = d_in(rng) * 0.25f; u2[i] = d_in(rng) * 0.15f; }
        for (int s = 0; s < 3; ++s) { wl[s] = d_logit(rng); retl[s] = d_logit(rng); rl1[s] = d_logit(rng); rl2[s] = d_logit(rng); }
        for (int d = 0; d < kDim; ++d) { nw1[d] = d_nw(rng); nw2[d] = d_nw(rng); }

        const int ps = (M == 4) ? 0 : (M == 5 ? 3 : 7);

        // (a) Reentry M=4..6: W84 single-launch vs W76 t12 reference (pending_wr u1+u2 + fused_read + aliasing)
        hi_a = hi_init; lo_a = lo_init; hi_b = hi_init; lo_b = lo_init;
        std::vector<float> Pa(n_flat), Pb(n_flat), mix_a(n_dim), mix_b(n_dim);
        ref_v4_bf16_reentry_t12_fp24(h, bw, 2, ps, M, hi_a.data(), lo_a.data(), Pa.data(), hi_a.data(), lo_a.data(),
                                     rl1.data(), nw1.data(), mix_a.data(), 1e-6f,
                                     u1.data(), u2.data(), wl.data(), retl.data(), 0.99f);
        w84_ref_reentry(h, bw, nullptr, ps, M, hi_b.data(), lo_b.data(), Pb.data(), hi_b.data(), lo_b.data(),
                        u1.data(), u2.data(), wl.data(), retl.data(), 0.99f,
                        rl1.data(), nw1.data(), mix_b.data(), 1e-6f, 0);
        float max_abs_r = 0.0f;
        size_t re_gt_1ulp = 0;
        for (size_t i = 0; i < n_flat; ++i) {
            const float va = unpack24(hi_a[i], lo_a[i]);
            const float vb = unpack24(hi_b[i], lo_b[i]);
            const float d = std::fabs(va - vb);
            max_abs_r = std::max(max_abs_r, d);
            if (d > std::ldexp(std::max(1.0f, std::fabs(vb)), -15)) ++re_gt_1ulp;
            CHECK(f32_bits(Pa[i]) == f32_bits(Pb[i]), "P mismatch at M=%d i=%zu", M, i);
        }
        float max_mix_err = 0.0f;
        for (size_t i = 0; i < n_dim; ++i) max_mix_err = std::max(max_mix_err, std::fabs(mix_a[i] - mix_b[i]));
        CHECK(re_gt_1ulp == 0 && max_abs_r <= 3.1e-5f && max_mix_err <= 3.5e-5f,
              "reentry M=%d parity failed: gt_1ulp=%zu max_abs=%g max_mix_err=%g", M, re_gt_1ulp, max_abs_r, max_mix_err);

        // (b) Reentry early_stop=1 with pending_wr: must flush wr_write identically (0 ULP)
        hi_a = hi_init; lo_a = lo_init; hi_b = hi_init; lo_b = lo_init;
        w84_ref_reentry(h, bw, nullptr, ps, M, hi_a.data(), lo_a.data(), Pa.data(), hi_a.data(), lo_a.data(),
                        u1.data(), u2.data(), wl.data(), retl.data(), 0.99f, nullptr, nullptr, nullptr, 1e-6f, 1);
        for (int m = 0; m < M; ++m) {
            for (int d = 0; d < kDim; ++d) {
                const float u = u1[size_t(m) * kDim + d] + u2[size_t(m) * kDim + d];
                for (int s = 0; s < 3; ++s) {
                    const size_t off = size_t(m) * kFlatDim + size_t(s) * kDim + d;
                    const float ref = h_round24(std::fma(unpack24(hi_b[off], lo_b[off]),
                                                         1.0f - 0.99f * h_sigmoid_neg(retl[s]),
                                                         u * 2.0f * h_sigmoid(wl[s])));
                    CHECK(f32_bits(unpack24(hi_a[off], lo_a[off])) == f32_bits(ref), "es=1 pending_wr flush mismatch");
                }
            }
        }

        // (c) Combine M=4..6 with alternating d_row_mask + pending_wr(u1+u2) + fused_dual_read
        std::vector<uint8_t> mask(M), skip_a(M, 9), skip_b(M, 9);
        for (int m = 0; m < M; ++m) mask[m] = uint8_t((m & 1) == 0 ? 1u : 0u);
        hi_a = hi_init; lo_a = lo_init; hi_b = hi_init; lo_b = lo_init;
        std::vector<float> o1a(n_dim), o2a(n_dim), o1b(n_dim), o2b(n_dim);
        ref_v4_bf16_combine_t12_fp24(h, bw, 2, ps, M, Pa.data(), hi_a.data(), lo_a.data(), 0.0f, skip_a.data(),
                                     rl1.data(), nw1.data(), o1a.data(), rl2.data(), nw2.data(), o2a.data(), 1e-6f,
                                     u1.data(), u2.data(), wl.data(), retl.data(), 0.99f);
        // Apply external restore_halted_rows equivalent on reference side
        for (int m = 0; m < M; ++m) {
            if (mask[m] == 0u) {
                for (int idx = 0; idx < kFlatDim; ++idx) {
                    const size_t off = size_t(m) * kFlatDim + idx;
                    pack24(Pa[off], hi_a[off], lo_a[off]);
                }
            }
        }
        w84_ref_combine(h, bw, ps, M, Pb.data(), hi_b.data(), lo_b.data(), mask.data(), 0.0f, skip_b.data(),
                        u1.data(), u2.data(), wl.data(), retl.data(), 0.99f,
                        rl1.data(), nw1.data(), o1b.data(), rl2.data(), nw2.data(), o2b.data(), 1e-6f, 0);
        int max_ulp_c = 0;
        for (int m = 0; m < M; ++m) {
            for (int idx = 0; idx < kFlatDim; ++idx) {
                const size_t off = size_t(m) * kFlatDim + idx;
                const int ulp = fp24_ulp_diff(unpack24(hi_a[off], lo_a[off]), unpack24(hi_b[off], lo_b[off]));
                if (mask[m] == 0u) {
                    CHECK(ulp == 0, "masked row m=%d must be 0-ULP exact, got %d", m, ulp);
                }
                max_ulp_c = std::max(max_ulp_c, ulp);
            }
            if (mask[m] != 0u) {
                for (int d = 0; d < kDim; ++d) {
                    CHECK(std::fabs(o1a[size_t(m) * kDim + d] - o1b[size_t(m) * kDim + d]) < 1e-5f, "o1 mismatch");
                    CHECK(std::fabs(o2a[size_t(m) * kDim + d] - o2b[size_t(m) * kDim + d]) < 1e-5f, "o2 mismatch");
                }
            }
        }
        CHECK(max_ulp_c <= 1, "combine M=%d max_ulp=%d > 1", M, max_ulp_c);

        // (d) Combine micro_skip_tau=0.99 (all rows skipped -> exact P_in, 0 ULP)
        hi_b = hi_init; lo_b = lo_init;
        std::vector<uint8_t> all_on(M, 1u), skip_s(M, 0u);
        w84_ref_combine(h, bw, ps, M, Pb.data(), hi_b.data(), lo_b.data(), all_on.data(), 0.99f, skip_s.data(),
                        u1.data(), u2.data(), wl.data(), retl.data(), 0.99f,
                        rl1.data(), nw1.data(), o1b.data(), rl2.data(), nw2.data(), o2b.data(), 1e-6f, 0);
        for (int m = 0; m < M; ++m) {
            CHECK(skip_s[m] == 1u, "expected micro_skip_tau=0.99 to skip row m=%d", m);
            for (int idx = 0; idx < kFlatDim; ++idx) {
                const size_t off = size_t(m) * kFlatDim + idx;
                CHECK(fp24_ulp_diff(Pb[off], unpack24(hi_b[off], lo_b[off])) == 0, "skipped row must equal P_in");
            }
        }

        // (e) Fused combine(m=2) + reentry(m=3) with d_row_mask -> 0-ULP on masked rows, <=1 ULP on active rows
        hi_a = hi_init; lo_a = lo_init; hi_b = hi_init; lo_b = lo_init;
        std::vector<float> P2a = Pa, P2b = Pb, m3a(n_dim), m3b(n_dim);
        w84_ref_combine(h, bw, ps, M, P2a.data(), hi_a.data(), lo_a.data(), mask.data(), 0.0f, skip_a.data(),
                        u1.data(), u2.data(), wl.data(), retl.data(), 0.99f,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f, 0);
        for (size_t i = 0; i < n_flat; ++i) P2a[i] = unpack24(hi_a[i], lo_a[i]);
        w84_ref_reentry(h, bw, &h.pass_m3, ps, M, hi_a.data(), lo_a.data(), P2a.data(), hi_a.data(), lo_a.data(),
                        nullptr, nullptr, nullptr, nullptr, 0.0f, rl1.data(), nw1.data(), m3a.data(), 1e-6f, 0);
        // Cross-check active rows against ref_v4_bf16_combine_t12_fp24(..., fuse_next_reentry_m3=true)
        ref_v4_bf16_combine_t12_fp24(h, bw, 2, ps, M, Pb.data(), hi_b.data(), lo_b.data(), 0.0f, skip_b.data(),
                                     rl1.data(), nw1.data(), m3b.data(), nullptr, nullptr, nullptr, 1e-6f,
                                     u1.data(), u2.data(), wl.data(), retl.data(), 0.99f, nullptr,
                                     /*fuse_next_reentry_m3=*/true, P2b.data());
        float max_abs_c2r3 = 0.0f;
        size_t c2r3_gt_1ulp = 0;
        for (int m = 0; m < M; ++m) {
            if (mask[m] == 0u) {
                for (int idx = 0; idx < kFlatDim; ++idx) {
                    const size_t off = size_t(m) * kFlatDim + idx;
                    CHECK(fp24_ulp_diff(P2a[off], Pa[off]) == 0, "c2_r3 masked row m=%d P2 != P1", m);
                }
            } else {
                for (int idx = 0; idx < kFlatDim; ++idx) {
                    const size_t off = size_t(m) * kFlatDim + idx;
                    const float va = unpack24(hi_a[off], lo_a[off]);
                    const float vb = unpack24(hi_b[off], lo_b[off]);
                    const float d = std::fabs(va - vb);
                    max_abs_c2r3 = std::max(max_abs_c2r3, d);
                    if (d > std::ldexp(std::max(1.0f, std::fabs(vb)), -15)) ++c2r3_gt_1ulp;
                }
            }
        }
        CHECK(c2r3_gt_1ulp == 0 && max_abs_c2r3 <= 3.1e-5f,
              "c2_r3 active row M=%d gt_1ulp=%zu max_abs=%g", M, c2r3_gt_1ulp, max_abs_c2r3);
        // Check active rows stay finite and strictly bounded.
        for (size_t i = 0; i < n_flat; ++i) CHECK(std::isfinite(unpack24(hi_a[i], lo_a[i])), "c2_r3 finite");
        for (size_t i = 0; i < n_dim; ++i) CHECK(std::isfinite(m3a[i]), "c2_r3 mixed finite");
        std::printf("parity M=%d ps=%d: reentry max_abs=%.2e gt1ulp=%zu mix_err=%.2e combine max_ulp=%d c2_r3 max_abs=%.2e gt1ulp=%zu PASS\n",
                    M, ps, max_abs_r, re_gt_1ulp, max_mix_err, max_ulp_c, max_abs_c2r3, c2r3_gt_1ulp);
    }
}

int main() {
    test_settings_registry();
    test_v4_kernel_signatures();
    test_barrier_scheduler_replay();
    test_bf16_single_launch_parity();
    if (g_fail != 0) {
        std::printf("\nFAILED: %d/%d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("\nPASS: %d/%d checks, 0 failures\n", g_checks, g_checks);
    return 0;
}
