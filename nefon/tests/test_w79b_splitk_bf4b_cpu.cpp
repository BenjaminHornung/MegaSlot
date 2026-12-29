// Pure-CPU verification test for Wave-79B:
//   Rank #1: exl3_splitk_f32_lds_kernel HAS_TAIL/HAS_LORA L0 I$ de-bloat & Patch-J/L/COV5 safety
//   Rank #2: NEFON_EXL3_MULTI_BF4B decoupled from NEFON_EXL3_MULTI_KG2 + k_grid=4 BIASFREE_4B math
//
// Zero GPU execution. Build & run standalone:
//   g++ -std=gnu++20 -O2 -Inefon/include nefon/tests/test_w79b_splitk_bf4b_cpu.cpp -o /tmp/test_w79b && /tmp/test_w79b

#include "graph_any_order.hpp"
#include "graph_lora_fusion.hpp"
#include "graph_tail_fusion.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace hf;
using namespace hf::any_order;

static int g_checks = 0;
static int g_fail = 0;
#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            if (++g_fail <= 20) {                                                               \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                \
                std::printf(__VA_ARGS__);                                                       \
                std::printf("\n");                                                              \
            }                                                                                   \
        }                                                                                       \
    } while (0)

static const std::string kSplitkParams =
    "(float const*, __half const*, unsigned short const*, __half const*, __half const*, "
    "float*, float*, __half*, __half const*, float, int, int, int, int, int const*, int, "
    "hf::WideResTail, hf::LoraTail)";

static const std::string kUpdateParams =
    "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, "
    "float, float const*, float const*, float*, float const*, float const*, float*, "
    "int, int, int, float, int const*)";

// Mirrors launch_exl3_splitk_nw8_f32() in csrc/exl3_sm86/moe_trellis_verify_internal.cuh.
static std::pair<bool, bool> select_splitk_tails(bool tail_fusion_on, bool lora_tail_on,
                                                 const int32_t* d_early_stop, int N) {
    // W80A P0-1: rolled SgprUniDefer1 tail fits <32 KiB L0 I$ so V4 early_stop N=3072 enables HAS_TAIL.
    const bool need_tail = tail_fusion_on && (N == kWideResTailH);
    const bool need_lora = lora_tail_on && (d_early_stop == nullptr) &&
                           (N > 0 && (N & 127) == 0 && (N >> 7) <= kLoraTailMaxBlocks);
    return {need_tail, need_lora};
}

// Mirrors Rank #2 decoupling logic in csrc/exl3_sm86/moe_trellis_verify_multi.cu.
struct MultiBf4bDecision {
    int k_grid = 4;
    bool gdp_kg_eligible = false;
    bool bf4b_eligible = false;
    bool use_biasfree_4b = false;
    size_t smem_x_bf = 0;
    size_t xsum_tail_floats = 0;
};

static MultiBf4bDecision eval_multi_bf4b(int env_kg2, int env_bf4b, int env_target,
                                         bool fused_reduce, bool launch_prerot,
                                         int cum_blk128, bool all_n_128, int k_blocks,
                                         int base_bits, bool use_hip_dot2, int M) {
    MultiBf4bDecision d{};
    d.gdp_kg_eligible = fused_reduce && env_target <= 0 && env_kg2 > 0 &&
                        cum_blk128 == 144 && all_n_128 && (k_blocks % 2) == 0;
    int k_grid = 4; // legacy GDP 4-out divisor (K=3072 -> k_blocks=24 -> 576 CTAs)
    size_t eff_smem_cap = 16384ULL;
    if (d.gdp_kg_eligible) {
        if (env_kg2 >= 2 && M <= 4) {
            const size_t sx1 = static_cast<size_t>((M == 3) ? 4 : M) *
                               static_cast<size_t>(k_blocks << 7) * sizeof(uint16_t);
            if (sx1 <= 24576ULL) {
                k_grid = 1;
                eff_smem_cap = 24576ULL;
            } else {
                k_grid = 2;
            }
        } else {
            k_grid = 2;
        }
    }
    d.k_grid = k_grid;
    const int slice_K = (k_blocks / k_grid) << 7;
    d.bf4b_eligible = fused_reduce && all_n_128 &&
                      ((env_bf4b >= 2) ||
                       (env_bf4b == 1 && cum_blk128 == 144) ||
                       (env_bf4b < 0 && d.gdp_kg_eligible));
    d.smem_x_bf = static_cast<size_t>((M == 3) ? 4 : M) * static_cast<size_t>(slice_K) * sizeof(uint16_t);
    d.use_biasfree_4b = d.bf4b_eligible && !launch_prerot && base_bits == 4 &&
                        use_hip_dot2 && (M >= 2 && M <= 4) &&
                        (k_blocks % k_grid) == 0 &&
                        d.smem_x_bf <= eff_smem_cap;
    d.xsum_tail_floats = d.use_biasfree_4b
                             ? (static_cast<size_t>(cum_blk128) * static_cast<size_t>(k_grid) * static_cast<size_t>(M))
                             : 0ULL;
    return d;
}

static void test_patch_j_and_l_signature_compat() {
    const std::string p = "void hf::exl3_splitk_f32_lds_kernel";
    for (int bits : {4, 5, 6, 8}) {
        for (const char* m_eq_1 : {"false", "true"}) {
            for (const char* prerot : {"false", "true"}) {
                for (const char* has_tail : {"false", "true"}) {
                    for (const char* has_lora : {"false", "true"}) {
                        const std::string dem = p + "<" + std::to_string(bits) + ", 8, true, " +
                                                m_eq_1 + ", true, true, false, " + prerot +
                                                ", 4, " + has_tail + ", " + has_lora + ">" + kSplitkParams;
                        const Signature s = parse_signature(dem);
                        CHECK(!s.opaque && !s.uses_globals && s.bank_arg == 15 && s.args.size() == 18,
                              "sig broken for %s", dem.c_str());
                        const bool exp_tail = (std::string_view(has_tail) == "true");
                        const bool exp_lora = (std::string_view(has_lora) == "true");
                        const ProducerCaps caps = tail_producer_caps(dem, s);
                        CHECK(caps.has_tail == exp_tail && caps.has_lora == exp_lora,
                              "caps mismatch for %s", dem.c_str());
                        const TailRole exp_role = (exp_tail || exp_lora) ? TailRole::Producer : TailRole::None;
                        CHECK(tail_role(dem, s) == exp_role,
                              "Patch J/L role mismatch for %s (has_tail=%s has_lora=%s)", dem.c_str(), has_tail, has_lora);
                    }
                }
            }
        }
    }
    // Negative cases must still be rejected.
    CHECK(tail_role(p + "<5, 4, true, false, true, true, false, false, 4, false, false>" + kSplitkParams,
                    parse_signature(p + "<5, 4, true, false, true, true, false, false, 4, false, false>" + kSplitkParams)) == TailRole::None,
          "NW_CTA=4 must not be Producer");
    CHECK(tail_role(p + "<5, 8, false, false, true, true, true, false, 4, false, false>" + kSplitkParams,
                    parse_signature(p + "<5, 8, false, false, true, true, true, false, 4, false, false>" + kSplitkParams)) == TailRole::None,
          "FFN_RELU2_ROT must not be Producer");

    // Verify tail_info() / find_tails() guard parity with select_splitk_tails().
    int32_t stop_flag = 0;
    const void* stop_ptr = &stop_flag;
    const void* no_stop = nullptr;
    float dummy_y = 0.0f;
    void* y_ptr = &dummy_y;
    int M = 4, K = 3072, N = 3072, kg = 8;
    void* pa[18] = {};
    pa[ProducerArgs::y_f32] = &y_ptr;
    pa[ProducerArgs::M] = &M;
    pa[ProducerArgs::N] = &N;
    pa[ProducerArgs::k_grid] = &kg;
    pa[ProducerArgs::d_early_stop] = &stop_ptr;
    const TailInfo es_ti = tail_info(TailRole::Producer, pa);
    CHECK(es_ti.role == TailRole::Producer && es_ti.early_stop == stop_ptr,
          "W80A tail_info must accept non-null d_early_stop and preserve pointer");
    pa[ProducerArgs::d_early_stop] = &no_stop;
    const TailInfo null_ti = tail_info(TailRole::Producer, pa);
    CHECK(null_ti.role == TailRole::Producer && null_ti.early_stop == nullptr,
          "tail_info must accept null d_early_stop");

    // Non-3072 producer must NOT fuse in find_tails(); mismatched early_stop must NOT fuse.
    {
        std::vector<PlanItem> items(2);
        std::vector<TailInfo> info(2);
        items[0].known = true;
        items[0].acc = {{Region{0x1000, 0x2000}, true, false, 0x1000}};
        items[1].known = true;
        items[1].acc = {{Region{0x1000, 0x2000}, false, false, 0x1000}};
        info[0] = {TailRole::Producer, TailUpdateKind::None, reinterpret_cast<const void*>(0x1000), {}, 4, 4096 >> 7, nullptr};
        info[1] = {TailRole::Update, TailUpdateKind::DualRead, nullptr, {reinterpret_cast<const void*>(0x1000), nullptr}, 4, 0, nullptr};
        CHECK(find_tails(items, info, true).empty(), "find_tails must reject N=4096 != 3072");
        info[0].blocks = kWideResTailH >> 7;
        CHECK(find_tails(items, info, true).size() == 1, "find_tails must accept N=3072");
        int32_t other_stop_flag = 0;
        info[0].early_stop = stop_ptr;
        info[1].early_stop = stop_ptr;
        CHECK(find_tails(items, info, true).size() == 1, "find_tails must accept matching early_stop");
        info[1].early_stop = &other_stop_flag;
        CHECK(find_tails(items, info, true).empty(), "find_tails must reject mismatched early_stop");
    }

    // Verify Patch-L compatibility with (HAS_TAIL=false, HAS_LORA=true) and (true, true).
    const std::string s1_dem =
        "void runtime_lora_3slot_stage1_mtiled_shfl_kernel<128, 1, true>"
        "(hf::RuntimeLoRASlotDesc const*, hf::RuntimeLoRASlotDesc const*, hf::RuntimeLoRASlotDesc const* const*, "
        "int, float const*, float*, int, int, int, unsigned char const*, int const*)";
    const std::string s2_dem =
        "void runtime_lora_3slot_stage2_mtiled_bt_kernel<1, 64, false>"
        "(hf::RuntimeLoRASlotDesc const*, hf::RuntimeLoRASlotDesc const*, hf::RuntimeLoRASlotDesc const* const*, "
        "int, float const*, float*, int, int, int, int, int, unsigned char const*, int const*)";
    CHECK(lora_layout(s1_dem, parse_signature(s1_dem)) != nullptr, "Patch L recognizes stage1");
    CHECK(lora_layout(s2_dem, parse_signature(s2_dem)) != nullptr, "Patch L recognizes stage2");
    const std::string upd_dem =
        "void hf::nemochonk::(anonymous namespace)::wide_res_write_and_dual_read_h3072_r3_fp24_kernel" + kUpdateParams;
    CHECK(tail_role(upd_dem, parse_signature(upd_dem)) == TailRole::Update, "Update recognized");

    std::printf("[PASS] test_patch_j_and_l_signature_compat\n");
}

static void test_splitk_dispatch_truth_table() {
    int32_t stop_word = 0;
    const int32_t* stop = &stop_word;
    // Production Base w76b: NEFON_GRAPH_LEVEL_ORDER=1, NEFON_GRAPH_TAIL_FUSION=1, NEFON_GRAPH_LORA_TAIL=0.
    CHECK((select_splitk_tails(true, false, nullptr, 768) == std::pair{false, false}), "routed_down N=768 -> slim (8.5 KB)");
    CHECK((select_splitk_tails(true, false, nullptr, 4096) == std::pair{false, false}), "N=4096 -> slim (8.5 KB)");
    CHECK((select_splitk_tails(true, false, nullptr, 12288) == std::pair{false, false}), "N=12288 -> slim (8.5 KB)");
    CHECK((select_splitk_tails(true, false, nullptr, 3072) == std::pair{true, false}), "Patch-J N=3072 -> tail-only");
    CHECK((select_splitk_tails(true, false, stop, 3072) == std::pair{true, false}), "W80A V4 early_stop N=3072 -> rolled SgprUniDefer1 tail-only");

    // Tail fusion disabled: everything slim.
    CHECK((select_splitk_tails(false, false, nullptr, 3072) == std::pair{false, false}), "no tail fusion -> slim");

    // LoRA tail enabled (NEFON_GRAPH_LORA_TAIL=1).
    CHECK((select_splitk_tails(true, true, nullptr, 3072) == std::pair{true, true}), "LoRA+tail N=3072 -> both");
    CHECK((select_splitk_tails(true, true, nullptr, 4096) == std::pair{false, true}), "LoRA N=4096 -> lora-only (31.4 KB)");
    CHECK((select_splitk_tails(true, true, nullptr, 12288) == std::pair{false, true}), "LoRA N=12288 (96 blks) -> lora-only");
    CHECK((select_splitk_tails(true, true, nullptr, 12416) == std::pair{false, false}), "N=12416 (>96 blks) -> slim");
    CHECK((select_splitk_tails(true, true, stop, 3072) == std::pair{true, false}), "W80A early_stop enables tail-only, disables lora");
    CHECK((select_splitk_tails(true, true, nullptr, 3000) == std::pair{false, false}), "non-128-multiple N -> slim");

    std::printf("[PASS] test_splitk_dispatch_truth_table\n");
}

static void test_multi_bf4b_decoupling() {
    // Default (KG2=0, BF4B unset=-1): k_grid=4, BF4B=false (100% legacy default).
    auto d = eval_multi_bf4b(0, -1, 0, true, false, 144, true, 24, 4, true, 4);
    CHECK(d.k_grid == 4 && !d.use_biasfree_4b && d.xsum_tail_floats == 0, "default: kg=4 BF4B=off");

    // Explicit rollback (KG2=0, BF4B=0): k_grid=4, BF4B=false.
    d = eval_multi_bf4b(0, 0, 0, true, false, 144, true, 24, 4, true, 4);
    CHECK(d.k_grid == 4 && !d.use_biasfree_4b, "BF4B=0 rollback: kg=4 BF4B=off");

    // Decoupled Rank #2 target: KG2=0, BF4B=1 -> k_grid=4 (576 CTAs), BF4B=true!
    for (int M : {2, 3, 4}) {
        d = eval_multi_bf4b(0, 1, 0, true, false, 144, true, 24, 4, true, M);
        const int swiz_m = (M == 3) ? 4 : M;
        CHECK(d.k_grid == 4 && d.use_biasfree_4b, "BF4B=1 M=%d: kg=4 BF4B=on", M);
        CHECK(d.smem_x_bf == static_cast<size_t>(swiz_m) * 768u * 2u && d.smem_x_bf <= 6144u,
              "BF4B=1 M=%d smem_x_bf=%zu", M, d.smem_x_bf);
        const size_t total_floats = static_cast<size_t>(4) * M * 18432u + d.xsum_tail_floats;
        CHECK(total_floats * sizeof(float) < (2ULL << 20), "BF4B=1 M=%d partials+xsum < 2 MiB", M);
    }

    // Guards: M=1, M=5, non-4bit, prerot, !fused_reduce, non-128-aligned N must stay off.
    CHECK(!eval_multi_bf4b(0, 1, 0, true, false, 144, true, 24, 4, true, 1).use_biasfree_4b, "M=1 rejected");
    CHECK(!eval_multi_bf4b(0, 1, 0, true, false, 144, true, 24, 4, true, 5).use_biasfree_4b, "M=5 rejected");
    CHECK(!eval_multi_bf4b(0, 1, 0, true, false, 144, true, 24, 5, true, 4).use_biasfree_4b, "5-bit rejected");
    CHECK(!eval_multi_bf4b(0, 1, 0, true, true, 144, true, 24, 4, true, 4).use_biasfree_4b, "prerot rejected");
    CHECK(!eval_multi_bf4b(0, 1, 0, false, false, 144, true, 24, 4, true, 4).use_biasfree_4b, "!fused_reduce rejected");
    CHECK(!eval_multi_bf4b(0, 1, 0, true, false, 144, false, 24, 4, true, 4).use_biasfree_4b, "unaligned N rejected");

    // BF4B=1 restricts to GDP 4-out (cum_blk128==144); BF4B=2 generalizes.
    CHECK(!eval_multi_bf4b(0, 1, 0, true, false, 64, true, 24, 4, true, 4).use_biasfree_4b, "BF4B=1 skips non-144");
    CHECK(eval_multi_bf4b(0, 2, 0, true, false, 64, true, 24, 4, true, 4).use_biasfree_4b, "BF4B=2 enables non-144");

    // Orthogonal KG2=1/2 isolation!
    d = eval_multi_bf4b(1, -1, 0, true, false, 144, true, 24, 4, true, 4);
    CHECK(d.k_grid == 2 && d.use_biasfree_4b, "legacy KG2=1 BF4B=unset keeps kg=2 + BF4B=on");
    d = eval_multi_bf4b(1, 0, 0, true, false, 144, true, 24, 4, true, 4);
    CHECK(d.k_grid == 2 && !d.use_biasfree_4b, "KG2=1 BF4B=0 isolates kg=2 alone");
    d = eval_multi_bf4b(2, -1, 0, true, false, 144, true, 24, 4, true, 4);
    CHECK(d.k_grid == 1 && d.use_biasfree_4b, "legacy KG2=2 BF4B=unset keeps kg=1 + BF4B=on");

    std::printf("[PASS] test_multi_bf4b_decoupling\n");
}

// Reference check of the swizzled s_x layout + k_grid=4 xsum tail bias compensation used by BIASFREE_4B=true.
static void test_bf4b_kg4_swizzle_and_xsum_math() {
    constexpr int K = 3072, K_BLOCKS = K / 128, K_GRID = 4, KB_PER = K_BLOCKS / K_GRID;
    constexpr int N_KT_SLICE = KB_PER * 8;
    constexpr float K_INV = 0.002f;   // arbitrary exact scale stand-in
    constexpr float K_BIAS = -0.375f; // arbitrary exact bias stand-in
    constexpr float WHT_RSCALE = 1.0f / 11.31370849898476f; // 1/sqrt(128)

    std::mt19937 rng(20261229);
    std::uniform_real_distribution<float> ux(-2.0f, 2.0f);
    std::uniform_int_distribution<int> uw(0, 15);

    for (int M : {2, 3, 4}) {
        const int swiz_m = (M == 3) ? 4 : M;
        std::vector<float> x(static_cast<size_t>(M) * K);
        for (float& v : x) v = ux(rng);
        std::vector<float> w_raw(K); // one output row
        for (float& v : w_raw) v = static_cast<float>(uw(rng));

        // Direct biased dot product per row.
        std::vector<float> ref(M, 0.0f);
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(x[static_cast<size_t>(m) * K + k]) * (w_raw[k] * K_INV + K_BIAS);
            ref[m] = static_cast<float>(acc);
        }

        // Split-K k_grid=4 with swizzled s_x [kt_loc][4][swiz_m][2] + xsum_tail [g_cta, k_grid, M].
        std::vector<float> partials(static_cast<size_t>(K_GRID) * M, 0.0f);
        std::vector<float> xsum_tail(static_cast<size_t>(K_GRID) * M, 0.0f);
        for (int ks = 0; ks < K_GRID; ++ks) {
            std::vector<float> s_swiz(static_cast<size_t>(N_KT_SLICE) * 4 * swiz_m * 2, 0.0f);
            std::vector<float> xsum_w(static_cast<size_t>(M) * 8, 0.0f);
            const int kb_start = ks * KB_PER;
            for (int idx = 0; idx < M * KB_PER; ++idx) {
                const int warp_id = idx % 8;
                const int m = idx / KB_PER;
                const int lkb = idx - m * KB_PER;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g_col = ((kb_start + lkb) << 7) + (lane << 2);
                    const int kt_loc = (lkb << 3) + (lane >> 2);
                    const int j = lane & 3;
                    const int t0 = (j & 1) << 1;
                    const int h = j >> 1;
                    const size_t base0 = ((static_cast<size_t>(kt_loc) * 4u + t0) * swiz_m + m) * 2u + h;
                    // Store pair-equivalent lanes (2 floats per u32 slot -> test exact bijection using 2 indices).
                    s_swiz[base0] = x[static_cast<size_t>(m) * K + g_col + 0] + x[static_cast<size_t>(m) * K + g_col + 1];
                    s_swiz[base0 + static_cast<size_t>(swiz_m) * 2u] =
                        x[static_cast<size_t>(m) * K + g_col + 2] + x[static_cast<size_t>(m) * K + g_col + 3];
                    (void)s_swiz;
                    const float wsum = (x[static_cast<size_t>(m) * K + g_col + 0] + x[static_cast<size_t>(m) * K + g_col + 1]) +
                                       (x[static_cast<size_t>(m) * K + g_col + 2] + x[static_cast<size_t>(m) * K + g_col + 3]);
                    xsum_w[static_cast<size_t>(m) * 8 + warp_id] += wsum;
                    // Unbiased accumulation over the 4 elements of this lane.
                    for (int e = 0; e < 4; ++e) {
                        partials[static_cast<size_t>(ks) * M + m] += x[static_cast<size_t>(m) * K + g_col + e] * w_raw[g_col + e];
                    }
                }
            }
            // Verify swizzle inverse recovers exact (m, kt_loc, tid_in_g, h) slot with zero collisions.
            std::vector<uint8_t> seen(static_cast<size_t>(N_KT_SLICE) * 4 * swiz_m * 2, 0);
            for (int lkb = 0; lkb < KB_PER; ++lkb) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int kt_loc = (lkb << 3) + (lane >> 2);
                    const int j = lane & 3;
                    const int t0 = (j & 1) << 1;
                    const int h = j >> 1;
                    for (int m = 0; m < M; ++m) {
                        const size_t base0 = ((static_cast<size_t>(kt_loc) * 4u + t0) * swiz_m + m) * 2u + h;
                        const size_t base1 = base0 + static_cast<size_t>(swiz_m) * 2u;
                        CHECK(base1 < seen.size() && !seen[base0] && !seen[base1], "swizzle collision M=%d", M);
                        seen[base0] = seen[base1] = 1;
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                float xs = 0.0f;
                for (int w = 0; w < 8; ++w) xs += xsum_w[static_cast<size_t>(m) * 8 + w];
                xsum_tail[static_cast<size_t>(ks) * M + m] = xs;
            }
        }

        // Last-CTA epilogue reduction + K_INV + K_BIAS compensation.
        for (int m = 0; m < M; ++m) {
            float v = 0.0f, xsum_tot = 0.0f;
            for (int ks = 0; ks < K_GRID; ++ks) {
                v += partials[static_cast<size_t>(ks) * M + m];
                xsum_tot += xsum_tail[static_cast<size_t>(ks) * M + m];
            }
            // Stand-in for col0_wht_bias_compensation_scaled (exact factor K_BIAS / WHT_RSCALE for non-WHT scalar test).
            v = v * K_INV + (xsum_tot * WHT_RSCALE) * (K_BIAS / WHT_RSCALE);
            CHECK(std::fabs(v - ref[m]) < 1e-4f, "M=%d got=%f ref=%f", M, v, ref[m]);
        }
    }
    std::printf("[PASS] test_bf4b_kg4_swizzle_and_xsum_math\n");
}

int main() {
    test_patch_j_and_l_signature_compat();
    test_splitk_dispatch_truth_table();
    test_multi_bf4b_decoupling();
    test_bf4b_kg4_swizzle_and_xsum_math();
    if (g_fail != 0) {
        std::printf("FAILED: %d/%d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("ALL WAVE-79B CPU CHECKS PASSED (%d checks)\n", g_checks);
    return 0;
}
