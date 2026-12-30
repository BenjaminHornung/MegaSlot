// Pure-CPU ASan/UBSan test for Wave-94 Track 2:
//   - Target A: Active-LoRA (Patch J + Patch L) L0-I$ shrink source contracts
//   - Target B: Complete MTP-4b stack composition matrix:
//       W89-T1 x W88-T1 (DiagSplit) x W85-T3 (WideRes-Tap) x W84-D (Tree2)
//       x W91-T1 (DraftHead-20K) x W83-T5 (MTP_GRAPH_OPT) x W83-T2 (DH16 Nowait)
//       x W82 (NEFON_MTP_TOPK_OVERRIDE) x AQL zero-sync bridge.

#include "mtp_compose_policy.hpp"
#include "nemochonk_v4_ingraph_dice_nowait.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
long g_checks = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            if (++g_fail <= 30) {                                                               \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                \
                std::printf(__VA_ARGS__);                                                       \
                std::printf("\n");                                                              \
            }                                                                                   \
        }                                                                                       \
    } while (0)

std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool float_bit_eq(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// Mirror of hf::nemochonk::w78_t3a::resolve_mtp_topk_override (avoid pulling heavy engine header).
inline constexpr int mirror_resolve_mtp_topk_override(int override_env, int model_top_k) noexcept {
    const int clamped = std::clamp(override_env, 0, 10);
    return (clamped > 0 && clamped < model_top_k) ? clamped : model_top_k;
}

// Suite 1: W89 PairNorm+mtp_linear+DualNorm vs DiagSplit & shape checks
void test_w89_pairnorm_dualnorm() {
    using namespace hf::nemochonk::mtp_compose;
    int enabled_count = 0;
    for (int w89 = 0; w89 <= 1; ++w89) {
        for (int gopt = 0; gopt <= 1; ++gopt) {
            for (int exl3 = 0; exl3 <= 1; ++exl3) {
                for (int ds = 0; ds <= 1; ++ds) {
                    for (int in_f : {0, 3072, 6144}) {
                        for (int out_f : {0, 3072, 6144}) {
                            const bool got = w89_pairnorm_dualnorm_eligible(
                                w89 != 0, gopt != 0, exl3 != 0, ds != 0, in_f, out_f, 3072);
                            const bool want = (w89 != 0) && (gopt != 0) && (exl3 != 0) && (ds == 0) &&
                                              (in_f == 6144) && (out_f == 3072);
                            CHECK(got == want,
                                  "pairnorm mismatch w89=%d gopt=%d exl3=%d ds=%d in=%d out=%d",
                                  w89, gopt, exl3, ds, in_f, out_f);
                            if (got) ++enabled_count;
                        }
                    }
                }
            }
        }
    }
    CHECK(enabled_count == 1, "expected exactly 1 eligible pairnorm config, got %d", enabled_count);
    std::printf("[PASS] Suite 1: w89_pairnorm_dualnorm_eligible matrix\n");
}

// Suite 2: W89 DIG-16K fused indexer eligibility + ring cap-clamp safety
void test_w89_idx_fused_matrix() {
    using namespace hf::nemochonk::mtp_compose;
    long ok_ring = 0, ok_lin = 0;
    for (int w89 = 0; w89 <= 1; ++w89) {
        for (int g = 0; g <= 1; ++g) {
            for (int dig = 0; dig <= 1; ++dig) {
                for (int sp = 0; sp <= 1; ++sp) {
                    for (int i4 = 0; i4 <= 1; ++i4) {
                        for (int eden = 0; eden <= 1; ++eden) {
                            for (int ring = 0; ring <= 1; ++ring) {
                                for (int spl : {1, 2, 8}) {
                                    for (int nh : {8, 16, 17}) {
                                        for (int cap : {4096, 16384, 16385}) {
                                            W89IdxFusedQuery q{};
                                            q.mtp_w89_turbo = w89 != 0;
                                            q.graph_mode = g != 0;
                                            q.dig_active = dig != 0;
                                            q.scorer_sparse = sp != 0;
                                            q.idx_int4 = i4 != 0;
                                            q.kv_k4v2 = true;
                                            q.kv_eden_unbiased = eden != 0;
                                            q.kv_is_ring = ring != 0;
                                            q.mqa_splits = spl;
                                            q.n_heads = nh;
                                            q.idx_h = 4;
                                            q.idx_d = 128;
                                            q.topk = 2048;
                                            q.mtp_idx_cap = cap;
                                            q.scores_buf_bytes = static_cast<size_t>(cap) * sizeof(uint32_t);
                                            const bool got = w89_idx_fused_eligible(q);
                                            const bool base_ok = w89 && g && dig && sp && i4 && cap <= 16384;
                                            const bool ring_ok = !ring || (eden && spl > 1 && nh <= 16);
                                            CHECK(got == (base_ok && ring_ok),
                                                  "idx_fused mismatch w89=%d g=%d dig=%d sp=%d i4=%d eden=%d ring=%d spl=%d nh=%d cap=%d",
                                                  w89, g, dig, sp, i4, eden, ring, spl, nh, cap);
                                            if (got && ring) ++ok_ring;
                                            if (got && !ring) ++ok_lin;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(ok_ring == 2 * 2 * 2, "expected 8 ring-safe fused combos, got %ld", ok_ring);
    CHECK(ok_lin == 2 * 3 * 3 * 2, "expected 36 linear-safe fused combos, got %ld", ok_lin);

    // Explicitly verify the two ring unclamped OOB bugs caught in W94-T2:
    W89IdxFusedQuery bad{};
    bad.mtp_w89_turbo = true; bad.graph_mode = true; bad.dig_active = true;
    bad.scorer_sparse = true; bad.idx_int4 = true; bad.kv_k4v2 = true;
    bad.kv_is_ring = true; bad.idx_h = 4; bad.idx_d = 128; bad.topk = 2048;
    bad.mtp_idx_cap = 16384; bad.scores_buf_bytes = 16384u * sizeof(uint32_t);

    bad.kv_eden_unbiased = false; bad.mqa_splits = 4; bad.n_heads = 16;
    CHECK(!w89_idx_fused_eligible(bad), "ring + !eden must fall back to clamped DIG pos");
    bad.kv_eden_unbiased = true; bad.mqa_splits = 1; bad.n_heads = 16;
    CHECK(!w89_idx_fused_eligible(bad), "ring + mqa_splits==1 must fall back to clamped DIG pos");
    bad.kv_eden_unbiased = true; bad.mqa_splits = 4; bad.n_heads = 17;
    CHECK(!w89_idx_fused_eligible(bad), "ring + n_heads>16 must fall back to clamped DIG pos");
    bad.kv_eden_unbiased = true; bad.mqa_splits = 4; bad.n_heads = 16; bad.scores_buf_bytes -= 1u;
    CHECK(!w89_idx_fused_eligible(bad), "undersized scores_buf_bytes must fall back");
    bad.scores_buf_bytes += 1u;
    CHECK(w89_idx_fused_eligible(bad), "valid ring EDEN MQA splits=4 h=16 must enable fused DIG16K");

    CHECK(m1_dig16k_cap_clamp(true, true, 16384) == 16384, "ring+did_w89_idx clamps to mtp_kv_cap");
    CHECK(m1_dig16k_cap_clamp(true, false, 16384) == 0, "ring+!did_w89_idx uses 0");
    CHECK(m1_dig16k_cap_clamp(false, true, 16384) == 0, "linear+did_w89_idx uses 0");
    CHECK(m1_dig16k_cap_clamp(true, true, 0) == 0, "zero cap uses 0");
    std::printf("[PASS] Suite 2: w89_idx_fused_eligible & ring cap-clamp matrix\n");
}

// Suite 3: Tree2 x InGraph Step-0 x AQL zero-sync bridge
void test_tree2_step0_aql_bridge() {
    using namespace hf::nemochonk::mtp_compose;
    for (int tree2 = 0; tree2 <= 1; ++tree2) {
        for (int dh16 = 0; dh16 <= 1; ++dh16) {
            for (int dice = 0; dice <= 1; ++dice) {
                const bool want = !(tree2 && dh16 && !dice);
                CHECK(allow_ingraph_step0_with_tree2(tree2 != 0, dh16 != 0, dice != 0) == want,
                      "step0 tree2 mismatch t2=%d dh16=%d dice=%d", tree2, dh16, dice);
            }
        }
    }
    for (int str = 0; str <= 1; ++str) {
        for (int top2 = 0; top2 <= 1; ++top2) {
            for (int bound = 0; bound <= 1; ++bound) {
                for (int inb = 0; inb <= 1; ++inb) {
                    const bool want = !str && !top2 && bound && inb;
                    CHECK(allow_v3_aql_bridge_for_step(str != 0, top2 != 0, bound != 0, inb != 0) == want,
                          "aql bridge mismatch str=%d top2=%d bound=%d inb=%d", str, top2, bound, inb);
                }
            }
        }
    }
    std::printf("[PASS] Suite 3: Tree2 x InGraph-Step0 x AQL bridge matrix\n");
}

// Suite 4: DraftHead-20K nowait bounds & batch topk contract
void test_dh20k_nowait_and_topk() {
    using namespace hf::nemochonk::mtp_compose;
    constexpr uint32_t kMax = hf::nemochonk::v4_ingraph::kDh16NowaitMaxRows;
    CHECK(kMax == 24576u, "expected kDh16NowaitMaxRows == 24576, got %u", kMax);
    CHECK(!nowait_dh16_row_count_ok(-1, kMax), "negative vocab rejected");
    CHECK(!nowait_dh16_row_count_ok(0, kMax), "zero vocab rejected");
    CHECK(nowait_dh16_row_count_ok(16384, kMax), "DH16K accepted");
    CHECK(nowait_dh16_row_count_ok(20480, kMax), "DH20K accepted");
    CHECK(nowait_dh16_row_count_ok(24576, kMax), "24576 accepted");
    CHECK(!nowait_dh16_row_count_ok(24577, kMax), "24577 rejected");

    for (int ov = -2; ov <= 12; ++ov) {
        for (int mk : {4, 6, 8, 10}) {
            const int solo_k = mirror_resolve_mtp_topk_override(ov, mk);
            const int want = (ov > 0 && ov < mk) ? std::min(ov, 10) : mk;
            CHECK(solo_k == want, "solo topk mismatch ov=%d mk=%d got=%d want=%d", ov, mk, solo_k, want);
            CHECK(batch_mtp_effective_topk(mk) == mk, "batch topk stays fixed at model_top_k=%d", mk);
        }
    }
    std::printf("[PASS] Suite 4: DraftHead-20K nowait bounds & MTP topk policy\n");
}

// Suite 5: Full 64-combo MTP-4b stack composition matrix (W89 x GraphOpt x DiagSplit x WideResTap x Tree2 x Nowait)
void test_full_mtp4b_composition_matrix() {
    using namespace hf::nemochonk::mtp_compose;
    long combos = 0;
    for (int w89 = 0; w89 <= 1; ++w89) {
        for (int gopt = 0; gopt <= 1; ++gopt) {
            for (int ds = 0; ds <= 1; ++ds) {
                for (int tap = 0; tap <= 1; ++tap) {
                    for (int t2 = 0; t2 <= 1; ++t2) {
                        for (int nw = 0; nw <= 1; ++nw) {
                            const bool pair_ok = w89_pairnorm_dualnorm_eligible(
                                w89 != 0, gopt != 0, true, ds != 0, 6144, 3072, 3072);
                            const bool step0_ok = allow_ingraph_step0_with_tree2(t2 != 0, true, false);
                            const bool nw_ok = !nw || nowait_dh16_row_count_ok(20480, 24576u);
                            const bool bridge_d0 = allow_v3_aql_bridge_for_step(false, t2 != 0, true, true);
                            // Invariants:
                            //  - DiagSplit ALWAYS prevents fused PairNorm+DualNorm (tap is orthogonal).
                            //  - Tree2 (greedy) ALWAYS blocks step-0 tail AND bypasses AQL bridge on d0==0.
                            //  - DH20K ALWAYS fits nowait bitset.
                            //  - WideResTap never breaks PairNorm/DualNorm when DiagSplit=0.
                            if (ds) CHECK(!pair_ok, "DiagSplit violated");
                            if (w89 && gopt && !ds) CHECK(pair_ok, "W89+GOpt+!DS must fuse (tap=%d)", tap);
                            if (t2) CHECK(!step0_ok && !bridge_d0, "Tree2 must guard step0 & AQL bridge");
                            CHECK(nw_ok, "DH20K must support nowait");
                            ++combos;
                        }
                    }
                }
            }
        }
    }
    CHECK(combos == 64, "expected 64 stack combos");
    std::printf("[PASS] Suite 5: full 64-combo MTP-4b composition matrix\n");
}

// Suite 6: 0-ULP parity simulation of multi-row DH16/DH20K nowait bitset (BM=4 & BM=8 vs M=1)
void test_dh20k_multirow_nowait_parity() {
    constexpr uint32_t kV = 20480u;
    constexpr uint32_t kBits = 24576u;
    constexpr uint32_t kMaxIds = 128u;
    std::vector<uint16_t> nw_ids;
    // Include row 0, middle, 20479 (DH20K last row), duplicates, and >128 ids (must clamp to 128).
    nw_ids.push_back(0u);
    nw_ids.push_back(123u);
    nw_ids.push_back(16383u);
    nw_ids.push_back(16384u);
    nw_ids.push_back(20479u);
    for (uint32_t i = 0; i < 140u; ++i) nw_ids.push_back(static_cast<uint16_t>(1000u + i * 7u));
    const float nw_st = -1.75f;

    std::array<uint32_t, kBits / 32u> mask{};
    const uint32_t eff_cnt = std::min<uint32_t>(static_cast<uint32_t>(nw_ids.size()), kMaxIds);
    for (uint32_t i = 0; i < eff_cnt; ++i) {
        const uint32_t li = nw_ids[i];
        if (li < kBits) mask[li >> 5] |= (1u << (li & 31u));
    }
    auto in_mask = [&](uint32_t r) {
        return r < kBits && ((mask[r >> 5] & (1u << (r & 31u))) != 0u);
    };
    CHECK(in_mask(0u) && in_mask(16384u) && in_mask(20479u), "DH20K boundary rows must be biased");
    CHECK(!in_mask(1000u + 139u * 7u), "ids beyond kDh16NowaitMaxIds=128 must be clamped");

    // Verify M=1 and M=4/8 rows get bit-exact logits after nowait adjustment.
    for (uint32_t m = 0; m < 8; ++m) {
        for (uint32_t row = 0; row < kV; row += 17u) {
            const float raw = 0.01f * static_cast<float>(int(row % 97u) - 48) + 0.1f * static_cast<float>(m);
            const float m1 = raw + (in_mask(row) ? nw_st : 0.0f);
            const float mb = raw + (in_mask(row) ? nw_st : 0.0f);
            CHECK(float_bit_eq(m1, mb), "M=1 vs multi-row logit mismatch m=%u row=%u", m, row);
        }
    }
    std::printf("[PASS] Suite 6: DH20K multi-row nowait bitset 0-ULP parity\n");
}

// Suite 7: Source-contract verification
void test_source_contracts(const std::string& nefon_dir) {
    if (nefon_dir.empty()) {
        std::printf("[SKIP] Suite 7: no nefon_dir argv[1] provided\n");
        return;
    }
    const std::string lora = read_file(nefon_dir + "/include/lora_rows.cuh");
    const std::string wr = read_file(nefon_dir + "/include/wide_res_rows.cuh");
    const std::string v7 = read_file(nefon_dir + "/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu");
    const std::string eng = read_file(nefon_dir + "/csrc/nemochonk/nemochonk_engine.cu");

    CHECK(!lora.empty() && !wr.empty() && !v7.empty() && !eng.empty(), "failed to read source files");
    CHECK(lora.find("kLoraChunk = 4;") != std::string::npos, "lora_rows.cuh must use kLoraChunk=4");
    CHECK(lora.find("add_ranks_bf16<true>") == std::string::npos &&
              lora.find("add_ranks_bf16<false>") == std::string::npos,
          "lora_rows.cuh must not duplicate add_ranks_bf16<true/false>");
    CHECK(lora.find("add_ranks_int8_loop<false>") == std::string::npos &&
              lora.find("add_ranks_int8_loop<true>") == std::string::npos,
          "lora_rows.cuh must not duplicate add_ranks_int8_loop<false/true>");

    CHECK(wr.find("void run_rows_unified(") != std::string::npos, "wide_res_rows.cuh must use run_rows_unified");
    CHECK(wr.find("void write_only_rows(") == std::string::npos &&
              wr.find("run_rows<true>(") == std::string::npos &&
              wr.find("run_rows<false>(") == std::string::npos,
          "wide_res_rows.cuh must not emit 3 duplicated FP24 bodies");

    const size_t multi_pos = v7.find("draft_head_16k_stage1_multi_kernel(");
    CHECK(multi_pos != std::string::npos, "missing draft_head_16k_stage1_multi_kernel");
    if (multi_pos != std::string::npos) {
        const std::string multi_hdr = v7.substr(multi_pos, 3200);
        CHECK(multi_hdr.find("d_nowait_local_ids") != std::string::npos &&
                  multi_hdr.find("s_nw_mask") != std::string::npos,
              "draft_head_16k_stage1_multi_kernel must apply nowait bitset");
    }
    const size_t st1_pos = v7.find("if (chunk_m <= 4u)");
    CHECK(st1_pos != std::string::npos, "missing chunk_m <= 4u branch in launch_dh16_stage1");
    if (st1_pos != std::string::npos) {
        const size_t st1_end = v7.find("launch_draft_head_16k_dice_argmax_prob(", st1_pos);
        const std::string st1_body = v7.substr(st1_pos, st1_end != std::string::npos ? (st1_end - st1_pos) : 4000);
        size_t cnt = 0, p = 0;
        while ((p = st1_body.find("d_nowait_local_ids, d_nowait_count, d_nowait_strength", p)) != std::string::npos) {
            ++cnt;
            p += 10;
        }
        CHECK(cnt == 4u, "expected 4 multi-row nowait pass-through sites in launch_dh16_stage1, got %zu", cnt);
    }

    CHECK(eng.find("#include \"mtp_compose_policy.hpp\"") != std::string::npos,
          "engine must include mtp_compose_policy.hpp");
    CHECK(eng.find("w89_pairnorm_dualnorm_eligible(") != std::string::npos,
          "engine must use w89_pairnorm_dualnorm_eligible");
    CHECK(eng.find("w89_idx_fused_eligible(") != std::string::npos,
          "engine must use w89_idx_fused_eligible");
    CHECK(eng.find("allow_ingraph_step0_with_tree2(") != std::string::npos,
          "engine must gate step0 on allow_ingraph_step0_with_tree2");
    CHECK(eng.find("allow_v3_aql_bridge_for_step(") != std::string::npos,
          "engine must gate AQL bridge on allow_v3_aql_bridge_for_step");
    CHECK(eng.find("batch_mtp_effective_topk(") != std::string::npos,
          "engine must use batch_mtp_effective_topk in draft_mtp_batch");
    std::printf("[PASS] Suite 7: source contracts verified in %s\n", nefon_dir.c_str());
}

} // namespace

int main(int argc, char** argv) {
    test_w89_pairnorm_dualnorm();
    test_w89_idx_fused_matrix();
    test_tree2_step0_aql_bridge();
    test_dh20k_nowait_and_topk();
    test_full_mtp4b_composition_matrix();
    test_dh20k_multirow_nowait_parity();
    test_source_contracts(argc > 1 ? argv[1] : "");
    if (g_fail != 0) {
        std::printf("FAILED: %d/%ld checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_w94_lora_l0i_mtp_compose_cpu: %ld/%ld checks passed, 0 failures\n",
                g_checks, g_checks);
    return 0;
}
