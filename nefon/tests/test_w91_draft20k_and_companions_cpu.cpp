// ============================================================================
// Wave-91 T1 CPU + ASan/UBSan Certification Suite:
//   - Part A: DraftHead-20K full unlock (nowait 24K bitset, V4-Speed DH delta
//             bounded stride Option A, DH16 recycling 24K, source invariants)
//   - Part B: Router-PhantomFold adaptive_mc_int8 sidecar loader + eff_mc
//             div-gamma parity (uses_x_norm == 1) + fail-closed guards
//   - Part C: Real-file certification across all materialized Core v7.5-S
//             companions (gracefully skipped if /mnt/models/companions absent)
//
// Strictly 0% GPU. Compiles cleanly with -std=gnu++20 -Wall -Wextra -Werror
// and -fsanitize=address,undefined.
// ============================================================================

#include "nemochonk_dh16_token_recycling.hpp"
#include "nemochonk_draft_head_16k.hpp"
#include "nemochonk_gdp_spectral_anchor.hpp"
#include "nemochonk_lm_head_654.hpp"
#include "nemochonk_lm_head_654_runtime.hpp"
#include "nemochonk_router_int8.hpp"
#include "nemochonk_v4_ingraph_dice_nowait.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"
#include "nemochonk_wss_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace dr = hf::nemochonk::dh16_recycling;
namespace dh = hf::nemochonk::draft_head_16k;
namespace gdp = hf::nemochonk::gdp_spectral_anchor;
namespace lm = hf::nemochonk::lm_head_654;
namespace ri = hf::nemochonk::router_int8;
namespace nw = hf::nemochonk::v4_ingraph;
namespace v7 = hf::nemochonk::v7_rdna3;
namespace wss = hf::nemochonk::wss_moe;
namespace fs = std::filesystem;

static uint64_t g_checks = 0;
static uint64_t g_fails = 0;

#define CHECK(cond, msg)                                                                    \
    do {                                                                                    \
        ++g_checks;                                                                         \
        if (!(cond)) {                                                                      \
            ++g_fails;                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));          \
        }                                                                                   \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                          \
    do {                                                                                    \
        ++g_checks;                                                                         \
        const double _va = static_cast<double>(a);                                          \
        const double _vb = static_cast<double>(b);                                          \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (tol)) {   \
            ++g_fails;                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.9g vs %.9g, diff=%.3e > %.3e)\n", \
                         __FILE__, __LINE__, (msg), _va, _vb, std::fabs(_va - _vb),         \
                         static_cast<double>(tol));                                         \
        }                                                                                   \
    } while (0)

namespace {

std::string read_text_file(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void write_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void write_safetensors_raw(const fs::path& p,
                           const std::string& json_hdr,
                           const std::vector<uint8_t>& payload) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> lenb;
    write_u64_le(lenb, static_cast<uint64_t>(json_hdr.size()));
    f.write(reinterpret_cast<const char*>(lenb.data()), 8);
    f.write(json_hdr.data(), static_cast<std::streamsize>(json_hdr.size()));
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
    }
    CHECK(static_cast<bool>(f), "write_safetensors_raw ok");
}

template <typename T>
void append_bytes(std::vector<uint8_t>& dst, const std::vector<T>& src) {
    const auto* p = reinterpret_cast<const uint8_t*>(src.data());
    dst.insert(dst.end(), p, p + src.size() * sizeof(T));
}

double compute_snr_db(const std::vector<float>& ref, const std::vector<float>& got) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double d = r - static_cast<double>(got[i]);
        sig += r * r;
        err += d * d;
    }
    return 10.0 * std::log10(std::max(sig, 1e-30) / std::max(err, 1e-30));
}

double compute_top10_overlap(const std::vector<float>& ref,
                             const std::vector<float>& got,
                             const std::vector<float>& bias,
                             uint32_t M, uint32_t E) {
    double sum = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        auto topk = [&](const std::vector<float>& z) {
            std::vector<std::pair<float, uint32_t>> sc(E);
            for (uint32_t e = 0; e < E; ++e) {
                const float zv = std::clamp(z[static_cast<size_t>(m) * E + e], -40.0f, 40.0f);
                const float sig = 1.0f / (1.0f + std::exp(-zv));
                sc[e] = {sig + (bias.empty() ? 0.0f : bias[e]), e};
            }
            std::partial_sort(sc.begin(), sc.begin() + 10, sc.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            std::array<uint32_t, 10> ids{};
            for (size_t i = 0; i < 10; ++i) ids[i] = sc[i].second;
            return ids;
        };
        const auto tr = topk(ref);
        const auto tg = topk(got);
        int hit = 0;
        for (uint32_t id : tg) {
            if (std::find(tr.begin(), tr.end(), id) != tr.end()) ++hit;
        }
        sum += static_cast<double>(hit) / 10.0;
    }
    return sum / static_cast<double>(M);
}

// ============================================================================
// PART A: DraftHead-20K Unlock Unit & ASan Bounds Checks
// ============================================================================

void test_draft20k_nowait_bitset_and_boundaries() {
    static_assert(nw::kDh16NowaitMaxRows == 24576u);
    const std::vector<int32_t> sorted_nw = {7, 42, 100, 500, 999};

    // Exercise exact boundaries: 0, 16383, 16384, 20479, 24575 (all <= 24576).
    std::vector<uint32_t> l2g(24576u, 12345u);
    l2g[0u] = 7u;
    l2g[16383u] = 42u;
    l2g[16384u] = 100u;
    l2g[20479u] = 500u;
    l2g[24575u] = 999u;

    std::vector<uint16_t> local_ids;
    nw::build_dh16_nowait_local_ids(sorted_nw, l2g, local_ids);
    const std::vector<uint16_t> expected = {0u, 16383u, 16384u, 20479u, 24575u};
    CHECK(local_ids == expected, "nowait local IDs cover 0, 16383, 16384, 20479, 24575");

    // CPU mirror of dh16_stage1_body_impl s_nw_mask[768] (exact 3 x 256 clear).
    constexpr uint32_t kBitsetRows = 24576u;
    constexpr uint32_t kBitsetWords = kBitsetRows >> 5;
    static_assert(kBitsetWords == 768u && (kBitsetWords % 256u) == 0u);
    std::array<uint32_t, kBitsetWords> mask{};
    mask.fill(0xDEADBEEFu);
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        for (uint32_t w = tid; w < kBitsetWords; w += 256u) mask[w] = 0u;
    }
    for (uint16_t li : local_ids) {
        if (li < kBitsetRows) mask[li >> 5] |= (1u << (li & 31u));
    }
    auto apply_bias = [&](uint32_t draft_vocab, uint32_t row, float base, float st) -> float {
        const bool active = (draft_vocab <= kBitsetRows);
        if (active && row < kBitsetRows && ((mask[row >> 5] & (1u << (row & 31u))) != 0u)) {
            return base + st;
        }
        return base;
    };
    const float st = -1.5f;
    for (uint32_t r : {0u, 16383u, 16384u, 20479u, 24575u}) {
        CHECK_NEAR(apply_bias(24576u, r, 3.0f, st), 1.5f, 1e-6, "bitset biases target row");
    }
    for (uint32_t r : {1u, 16382u, 16385u, 20478u, 24574u}) {
        CHECK_NEAR(apply_bias(24576u, r, 3.0f, st), 3.0f, 1e-6, "bitset leaves neighbor untouched");
    }
    CHECK_NEAR(apply_bias(24577u, 16384u, 3.0f, st), 3.0f, 1e-6, "draft_vocab=24577 disables bitset");

    // Fail-closed build_dh16_nowait_local_ids at 24577.
    l2g.push_back(7u);
    nw::build_dh16_nowait_local_ids(sorted_nw, l2g, local_ids);
    CHECK(local_ids.empty(), "nowait builder fails closed at 24577");
}

void test_draft20k_logit_delta_asan_bounds() {
    constexpr uint32_t kM = 4u;
    constexpr uint32_t kDeltaCols = 16384u;
    constexpr uint32_t kDraftVocab20k = 20480u;

    // EXACT 16384-wide heap allocation so ASan catches ANY 1-float OOB read!
    std::vector<float> delta(static_cast<size_t>(kM) * kDeltaCols, 0.0f);
    for (uint32_t m = 0; m < kM; ++m) {
        for (uint32_t r = 0; r < kDeltaCols; ++r) {
            delta[static_cast<size_t>(m) * kDeltaCols + r] =
                0.25f * static_cast<float>(m + 1u) + 1e-4f * static_cast<float>(r);
        }
    }

    auto mirror_add = [&](const float* d_delta, uint32_t draft_vocab, uint32_t delta_cols,
                          uint32_t m, uint32_t row, float base) -> float {
        const uint32_t eff = (delta_cols > 0u) ? delta_cols : draft_vocab;
        if (d_delta != nullptr && row < eff) {
            return base + d_delta[static_cast<size_t>(m) * eff + row];
        }
        return base;
    };

    // Option A on 20K head with 16K delta buffer (zero OOB, exact on [0..16383], 0.0 on [16384..20479]).
    for (uint32_t m = 0; m < kM; ++m) {
        CHECK_NEAR(mirror_add(delta.data(), kDraftVocab20k, kDeltaCols, m, 0u, 1.0f),
                   1.0f + delta[static_cast<size_t>(m) * kDeltaCols + 0u], 1e-6, "delta row 0 exact");
        CHECK_NEAR(mirror_add(delta.data(), kDraftVocab20k, kDeltaCols, m, 16383u, 1.0f),
                   1.0f + delta[static_cast<size_t>(m) * kDeltaCols + 16383u], 1e-6, "delta row 16383 exact");
        CHECK_NEAR(mirror_add(delta.data(), kDraftVocab20k, kDeltaCols, m, 16384u, 1.0f),
                   1.0f, 1e-6, "delta row 16384 clamped to 0.0f");
        CHECK_NEAR(mirror_add(delta.data(), kDraftVocab20k, kDeltaCols, m, 20479u, 1.0f),
                   1.0f, 1e-6, "delta row 20479 clamped to 0.0f");
    }

    // Legacy 16K backward compatibility (logit_delta_cols == 0 -> eff_delta_cols = draft_vocab).
    for (uint32_t m = 0; m < kM; ++m) {
        CHECK_NEAR(mirror_add(delta.data(), kDeltaCols, 0u, m, 16383u, -2.0f),
                   -2.0f + delta[static_cast<size_t>(m) * kDeltaCols + 16383u], 1e-6,
                   "legacy delta_cols=0 on 16K exact");
    }
}

void test_draft20k_recycling() {
    static_assert(dr::kDh16Vocab == 24576u);
    static_assert(sizeof(dr::Dh16AdjacencyTable) == 196608u);
    static_assert(dr::Dh16TokenRecycler::table_bytes() == 196608u);

    dr::BreakEvenGateConfig cfg{};
    cfg.min_observations = 1u;
    cfg.ema_alpha = 1.0f;
    dr::Dh16TokenRecycler rec(cfg);
    CHECK(rec.record_rejected_draft(16384u, 20479u), "record 16384->20479 ok");
    CHECK(rec.record_rejected_draft(20479u, 24575u), "record 20479->24575 ok");
    CHECK(rec.record_rejected_draft(20479u, 16383u), "record 20479->16383 ok");
    CHECK(!rec.record_rejected_draft(24576u, 0u), "reject prev=24576");
    CHECK(!rec.record_rejected_draft(0u, 24576u), "reject cand=24576");
    uint16_t out[dr::kRecycleWays]{};
    CHECK(rec.table().lookup(20479u, out) == 2u && out[0] == 16383u && out[1] == 24575u,
          "lookup 20479 MRU order exact");
    uint16_t tree[8]{};
    const size_t tn = rec.table().lookup_tree(16384u, tree, 8u);
    CHECK(tn == 3u && tree[0] == 20479u && tree[1] == 16383u && tree[2] == 24575u,
          "depth-2 BFS spans 16K..24K cleanly");
}

void test_source_invariants() {
    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path();
    const std::string kcu = read_text_file(repo_root / "csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu");
    const std::string ecu = read_text_file(repo_root / "csrc/nemochonk/nemochonk_engine.cu");
    if (kcu.empty() || ecu.empty()) return;

    CHECK(kcu.find("kDh16NowaitBitsetRows = 24576u") != std::string::npos,
          "kernels.cu bumps kDh16NowaitBitsetRows to 24576u");
    CHECK(kcu.find("kDh16NowaitBitsetRows = 16384u") == std::string::npos,
          "kernels.cu has no leftover 16384u bitset cap");
    CHECK(kcu.find("eff_delta_cols = (logit_delta_cols > 0u) ? logit_delta_cols : draft_vocab") !=
              std::string::npos,
          "kernels.cu computes eff_delta_cols");
    CHECK(kcu.find("HAS_DIV_GAMMA") != std::string::npos,
          "kernels.cu wires HAS_DIV_GAMMA for eff_mc_int8");
    CHECK(ecu.find("dh16_draft_vocab_ == 16384") == std::string::npos,
          "engine.cu has zero remaining dh16_draft_vocab_ == 16384 gates");

    size_t count = 0, pos = 0;
    const std::string pat = "dh16_draft_vocab_ >= v4_speed_dh_cols_";
    while ((pos = ecu.find(pat, pos)) != std::string::npos) {
        ++count;
        pos += pat.size();
    }
    CHECK(count == 3u, "engine.cu has exact 3 synchronized v4_speed_dh_cols_ gates");
}

// ============================================================================
// PART B: Router-PhantomFold adaptive_mc_int8 Loader & Numeric Parity Guards
// ============================================================================

void test_router_adaptive_mc_unit_and_guards() {
    // 1. Validate RouterInt8Weight::valid() fails closed when uses_x_norm==1 and norm_w_div==nullptr.
    uint32_t dummy_q = 0u;
    float dummy_sc = 1.0f;
    float dummy_g = 1.0f;
    ri::RouterInt8Weight rw{};
    rw.q_packed = &dummy_q;
    rw.row_sc = &dummy_sc;
    rw.num_experts = 1;
    rw.dim = 4;
    rw.uses_x_norm = 0u;
    CHECK(rw.valid(), "phtr_mc RouterInt8Weight valid without norm_w_div");
    rw.uses_x_norm = 1u;
    CHECK(!rw.valid(), "eff_mc RouterInt8Weight invalid without norm_w_div");
    rw.norm_w_div = &dummy_g;
    CHECK(rw.valid(), "eff_mc RouterInt8Weight valid with norm_w_div");

    // 2. Synthetic eff_mc_int8 (uses_x_norm=1) end-to-end parity with gamma range [1e-5, 2.5].
    const uint32_t E = 64u, H = 64u, M = 64u;
    std::mt19937 rng(2026u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W(E * H), gamma(H, 1.0f), xn(M * H), xsc(M * H), z_ref(M * E);
    for (uint32_t d = 0; d < H; ++d) {
        gamma[d] = (d < 4u) ? (1e-5f * static_cast<float>(d + 1u)) : (0.3f + 0.03f * static_cast<float>(d));
    }
    gamma[5] = -0.75f;
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t d = 0; d < H; ++d) {
            W[e * H + d] = (d < 4u) ? (20.0f * nd(rng)) : (0.4f * nd(rng));
        }
    }
    // Fold W_eff = W * gamma.
    std::vector<float> W_eff(E * H);
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t d = 0; d < H; ++d) W_eff[e * H + d] = W[e * H + d] * gamma[d];
    }
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t d = 0; d < H; ++d) {
            xn[m * H + d] = nd(rng);
            xsc[m * H + d] = xn[m * H + d] * gamma[d];
        }
        for (uint32_t e = 0; e < E; ++e) {
            double acc = 0.0;
            for (uint32_t d = 0; d < H; ++d) acc += double(W[e * H + d]) * double(xsc[m * H + d]);
            z_ref[m * E + e] = static_cast<float>(acc);
        }
    }
    ri::QuantizedRouterLayer ql;
    std::string err;
    CHECK(ri::quantize_router_phtr_mc_int8(W_eff.data(), nullptr, E, H, ql, 0.0f, true, &err),
          "quantize W_eff ok");
    ql.uses_x_norm = 1u;
    std::vector<float> z_cpu(M * E), z_v7(M * E), z_exact_xn(M * E);
    CHECK(ri::eval_router_int8_gemv_cpu(ql.q_packed.data(), ql.row_sc.data(), ql.mean_cone_f16.data(),
                                        xn.data(), z_exact_xn.data(), E, H, M, H, E, nullptr),
          "eval_router_int8_gemv_cpu exact x_norm ok");
    CHECK(ri::eval_router_int8_gemv_cpu(ql.q_packed.data(), ql.row_sc.data(), ql.mean_cone_f16.data(),
                                        xsc.data(), z_cpu.data(), E, H, M, H, E, gamma.data()),
          "eval_router_int8_gemv_cpu div-gamma ok");
    v7::RouterInt8GemvParams gp{};
    gp.q_packed = ql.q_packed.data();
    gp.row_sc = ql.row_sc.data();
    gp.mean_cone_f16 = ql.mean_cone_f16.data();
    gp.x_in = xsc.data();
    gp.y_out = z_v7.data();
    gp.E = E; gp.H = H; gp.M = M; gp.x_stride_elems = H; gp.y_stride_elems = E;
    gp.norm_w_div = gamma.data();
    CHECK(v7::router_int8_gemv_cpu_ref(gp), "router_int8_gemv_cpu_ref div-gamma ok");
    CHECK(z_cpu == z_v7, "div-gamma CPU helpers bit-identical");
    double max_xn_diff = 0.0;
    for (size_t i = 0; i < z_cpu.size(); ++i) {
        max_xn_diff = std::max(max_xn_diff, static_cast<double>(std::fabs(z_cpu[i] - z_exact_xn[i])));
    }
    CHECK(max_xn_diff <= 1e-4, "div-gamma matches exact pre-gamma x_norm within 1e-4");
    const double syn_snr = compute_snr_db(z_ref, z_cpu);
    const double syn_ov = compute_top10_overlap(z_ref, z_cpu, {}, M, E);
    std::fprintf(stderr, "  [CERT] synthetic eff_mc div-gamma (gamma=[1e-5,2.2]): SNR=%.2f dB top10=%.2f%% max_dxn=%.2e\n",
                 syn_snr, 100.0 * syn_ov, max_xn_diff);
    CHECK(syn_snr >= 38.0, "synthetic eff_mc div-gamma SNR >= 38 dB");
    CHECK(syn_ov >= 0.98, "synthetic eff_mc div-gamma Top-10 >= 98%");

    // Zero gamma fails closed in both helpers.
    gamma[7] = 0.0f;
    CHECK(!ri::eval_router_int8_gemv_cpu(ql.q_packed.data(), ql.row_sc.data(), ql.mean_cone_f16.data(),
                                         xsc.data(), z_cpu.data(), E, H, M, H, E, gamma.data()),
          "zero norm_w_div rejected by eval_router_int8_gemv_cpu");
    CHECK(!v7::router_int8_gemv_cpu_ref(gp), "zero norm_w_div rejected by router_int8_gemv_cpu_ref");

    // 3. Safetensors adaptive_mc_int8 negative guards.
    const fs::path tmp = fs::temp_directory_path() / "w91_adaptive_guard.safetensors";
    std::vector<int8_t> qw_i8(E * H);
    std::memcpy(qw_i8.data(), ql.q_packed.data(), E * H);
    std::vector<uint16_t> rs_f16(E);
    for (uint32_t e = 0; e < E; ++e) rs_f16[e] = ri::f32_to_f16_bits(ql.row_sc[e]);
    std::vector<uint8_t> uxn = {1u};
    std::vector<uint8_t> pay;
    const size_t o0 = pay.size(); append_bytes(pay, qw_i8);
    const size_t o1 = pay.size(); append_bytes(pay, rs_f16);
    const size_t o2 = pay.size(); append_bytes(pay, ql.mean_cone_f16);
    const size_t o3 = pay.size(); append_bytes(pay, uxn);
    const size_t o4 = pay.size();

    auto hdr = [&](bool with_mc, bool with_uxn, const std::string& mode_s, const std::string& meta_extra) {
        std::ostringstream s;
        s << "{\"__metadata__\":{\"schema_version\":\"router_phantomfold_int8_v1\",\"mode\":\""
          << mode_s << "\"" << meta_extra << "},"
          << "\"layers.5.gate.qweight\":{\"dtype\":\"I8\",\"shape\":[" << E << "," << H
          << "],\"data_offsets\":[" << o0 << "," << o1 << "]},"
          << "\"layers.5.gate.row_scale\":{\"dtype\":\"F16\",\"shape\":[" << E
          << "],\"data_offsets\":[" << o1 << "," << o2 << "]}";
        if (with_mc) {
            s << ",\"layers.5.gate.mean_col_fp16\":{\"dtype\":\"F16\",\"shape\":[" << H
              << "],\"data_offsets\":[" << o2 << "," << o3 << "]}";
        }
        if (with_uxn) {
            s << ",\"layers.5.gate.uses_x_norm\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":["
              << o3 << "," << o4 << "]}";
        }
        s << "}";
        return s.str();
    };

    ri::RouterInt8Sidecar sc;
    write_safetensors_raw(tmp, hdr(true, true, "adaptive_mc_int8", ",\"mean_center\":\"true\""), pay);
    CHECK(ri::load_router_int8_safetensors(tmp.string(), sc, &err),
          "load valid adaptive_mc_int8 sidecar");
    const auto* l5 = sc.find(5, -1);
    CHECK(l5 != nullptr && l5->uses_x_norm == 1u && l5->has_mean_cone,
          "adaptive_mc_int8 preserves uses_x_norm=1 and mean_col_fp16");

    // Missing uses_x_norm fails closed.
    write_safetensors_raw(tmp, hdr(true, false, "adaptive_mc_int8", ""), pay);
    CHECK(!ri::load_router_int8_safetensors(tmp.string(), sc, &err),
          "adaptive_mc_int8 rejects missing uses_x_norm");

    // Missing mean_col_fp16 when mean_center=true fails closed (T18).
    write_safetensors_raw(tmp, hdr(false, true, "adaptive_mc_int8", ",\"mean_center\":\"true\""), pay);
    CHECK(!ri::load_router_int8_safetensors(tmp.string(), sc, &err),
          "adaptive_mc_int8 rejects missing mean_col_fp16 when mean_center=true");

    // Invalid uses_x_norm byte (>1) fails closed.
    pay[o3] = 2u;
    write_safetensors_raw(tmp, hdr(true, true, "adaptive_mc_int8", ""), pay);
    CHECK(!ri::load_router_int8_safetensors(tmp.string(), sc, &err),
          "adaptive_mc_int8 rejects uses_x_norm=2");

    std::error_code ec;
    fs::remove(tmp, ec);
}

// ============================================================================
// PART C: Real-File Certification of All Materialized v7.5-S Companions
// ============================================================================

struct MinimalStTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0, end = 0;
};

bool read_minimal_st(const fs::path& path,
                     std::map<std::string, std::string>& meta_out,
                     std::map<std::string, MinimalStTensor>& tensors_out,
                     uint64_t& data_base_out,
                     uint64_t& fsize_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz < 8) return false;
    fsize_out = static_cast<uint64_t>(sz);
    f.seekg(0, std::ios::beg);
    uint8_t lb[8]{};
    f.read(reinterpret_cast<char*>(lb), 8);
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= static_cast<uint64_t>(lb[i]) << (8 * i);
    if (hlen == 0 || hlen > fsize_out - 8) return false;
    std::string hj(static_cast<size_t>(hlen), '\0');
    f.read(hj.data(), static_cast<std::streamsize>(hlen));
    data_base_out = 8u + hlen;

    std::vector<ri::detail::StEntry> entries;
    std::string err;
    ri::detail::StJsonReader rdr(hj);
    if (!rdr.parse(entries, meta_out, err)) return false;
    tensors_out.clear();
    for (const auto& e : entries) {
        tensors_out[e.name] = MinimalStTensor{e.dtype, e.shape, e.begin, e.end};
    }
    return true;
}

void test_real_companions() {
    const fs::path comp_dir = "/mnt/models/companions";
    if (!fs::is_directory(comp_dir)) {
        std::fprintf(stderr, "  [SKIP] /mnt/models/companions absent; skipping real-file checks\n");
        return;
    }

    // 1. Draft heads: 20K & 16K local_mix_v1 (+ prefix identity vs base16 if present).
    {
        dh::ValidationOptions opt{};
        opt.require_bitset = true;
        opt.require_global_to_local = true;
        opt.require_pinned_specials = true;
        opt.require_align_128 = true;
        opt.require_c07_33mib = true;

        dh::DraftHead16kHostImage img16, img20;
        std::string err;
        const auto s16 = dh::load_draft_head_safetensors_file(
            comp_dir / "draft_head_overlays/draft_head_16k_local_mix_v1.safetensors", img16, opt, &err);
        CHECK(s16 == dh::Status::Ok, ("load 16k_local_mix_v1: " + err).c_str());
        CHECK(img16.draft_vocab == 16384u && img16.hidden_dim == 3072u, "16k shape exact");

        const auto s20 = dh::load_draft_head_safetensors_file(
            comp_dir / "draft_head_overlays/draft_head_20k_local_mix_v1.safetensors", img20, opt, &err);
        CHECK(s20 == dh::Status::Ok, ("load 20k_local_mix_v1: " + err).c_str());
        CHECK(img20.draft_vocab == 20480u && img20.hidden_dim == 3072u, "20k shape exact");
        CHECK(img20.format == dh::WeightFormat::Exl3_4b, "20k format == EXL3-4b");

        const fs::path base16_p = "/mnt/models/core_v75s_final_exl3/draft_head_16k_exl3_4b/draft_head_16k.safetensors";
        if (fs::is_regular_file(base16_p)) {
            dh::DraftHead16kHostImage base16;
            const auto sb = dh::load_draft_head_safetensors_file(base16_p, base16, opt, &err);
            CHECK(sb == dh::Status::Ok, "load base16 ok");
            const size_t w16_bytes = 16384u * 384u * sizeof(uint32_t);
            CHECK(std::memcmp(img20.weight_bytes.data(), base16.weight_bytes.data(), w16_bytes) == 0,
                  "ov20 weight[0..16383] bit-identical to base16");
            CHECK(std::memcmp(img20.row_scale.data(), base16.row_scale.data(), 16384u * sizeof(float)) == 0,
                  "ov20 row_scale[0..16383] bit-identical to base16");
            CHECK(std::memcmp(img20.local_to_global.data(), base16.local_to_global.data(),
                              16384u * sizeof(uint32_t)) == 0,
                  "ov20 local_to_global[0..16383] bit-identical to base16");
        }
        std::fprintf(stderr, "  [CERT] draft_head 16K & 20K OK (20K prefix==base16 bit-exact)\n");
    }

    // 2. Router-PhantomFold adaptive_mc_int8 sidecar (+ parity vs real Core v7.5-S BF16 routers).
    {
        ri::RouterInt8Sidecar sc;
        std::string err;
        const fs::path rp = comp_dir / "router_phantomfold_int8_v75s/moe_routers_phantomfold_int8.safetensors";
        CHECK(ri::load_router_int8_safetensors(rp.string(), sc, &err),
              ("load moe_routers_phantomfold_int8: " + err).c_str());
        CHECK(sc.mode == "adaptive_mc_int8", "sidecar mode == adaptive_mc_int8");
        CHECK(sc.by_layer_idx.size() == 28u, "sidecar has exact 28 MoE layers");
        size_t n_eff = 0, n_phtr = 0;
        uint64_t total_dev_bytes = 0;
        for (const auto& [lidx, ql] : sc.by_layer_idx) {
            (void)lidx;
            CHECK(ql.num_experts == 512u && ql.hidden_dim == 3072u, "router shape 512x3072");
            CHECK(ql.has_mean_cone && ql.mean_cone_f16.size() == 3072u, "T18 mean_col_fp16 present");
            if (ql.uses_x_norm != 0u) ++n_eff;
            else ++n_phtr;
            total_dev_bytes += ql.device_bytes();
        }
        CHECK(n_eff == 14u && n_phtr == 14u, "exact 14 eff_mc + 14 phtr_mc layers");
        CHECK(total_dev_bytes == 44269568ULL, "28L device bytes == 44,269,568 B (FP32 row_sc)");

        // Parity check against synthetic activations & real BF16 weights on L5, L9, L57 (eff_mc) + L7 (phtr_mc).
        const fs::path model_dir = "/mnt/models/core_v75s_final_exl3";
        const fs::path idx_path = model_dir / "model.safetensors.index.json";
        if (fs::is_regular_file(idx_path)) {
            const std::string idx_txt = read_text_file(idx_path);
            auto lookup_shard = [&](const std::string& tname) -> fs::path {
                const std::string key = "\"" + tname + "\":";
                const size_t p = idx_txt.find(key);
                if (p == std::string::npos) return {};
                const size_t q1 = idx_txt.find('"', p + key.size());
                if (q1 == std::string::npos) return {};
                const size_t q2 = idx_txt.find('"', q1 + 1);
                if (q2 == std::string::npos) return {};
                return model_dir / idx_txt.substr(q1 + 1, q2 - q1 - 1);
            };
            auto read_bf16_as_f32 = [&](const std::string& tname) -> std::vector<float> {
                const fs::path sp = lookup_shard(tname);
                if (sp.empty()) return {};
                std::map<std::string, std::string> meta;
                std::map<std::string, MinimalStTensor> tens;
                uint64_t db = 0, fsz = 0;
                if (!read_minimal_st(sp, meta, tens, db, fsz)) return {};
                auto it = tens.find(tname);
                if (it == tens.end() || it->second.dtype != "BF16") return {};
                const size_t nb = static_cast<size_t>(it->second.end - it->second.begin);
                std::vector<uint16_t> raw(nb / 2u);
                std::ifstream sf(sp, std::ios::binary);
                sf.seekg(static_cast<std::streamoff>(db + it->second.begin));
                sf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nb));
                std::vector<float> out(raw.size());
                for (size_t i = 0; i < raw.size(); ++i) out[i] = ri::bf16_bits_to_f32(raw[i]);
                return out;
            };

            auto read_f32_tensor = [&](const std::string& tname) -> std::vector<float> {
                const fs::path sp = lookup_shard(tname);
                if (sp.empty()) return {};
                std::map<std::string, std::string> meta;
                std::map<std::string, MinimalStTensor> tens;
                uint64_t db = 0, fsz = 0;
                if (!read_minimal_st(sp, meta, tens, db, fsz)) return {};
                auto it = tens.find(tname);
                if (it == tens.end() || it->second.dtype != "F32") return {};
                const size_t nb = static_cast<size_t>(it->second.end - it->second.begin);
                std::vector<float> out(nb / 4u);
                std::ifstream sf(sp, std::ios::binary);
                sf.seekg(static_cast<std::streamoff>(db + it->second.begin));
                sf.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nb));
                return out;
            };

            std::mt19937 rng(0u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            constexpr uint32_t M = 64u, E = 512u, H = 3072u;
            std::vector<float> xn(M * H);
            for (uint32_t m = 0; m < M; ++m) {
                double sq = 0.0;
                for (uint32_t d = 0; d < H; ++d) {
                    const float v = nd(rng);
                    xn[m * H + d] = v;
                    sq += double(v) * double(v);
                }
                const float inv = static_cast<float>(1.0 / std::sqrt(sq / H + 1e-6));
                for (uint32_t d = 0; d < H; ++d) xn[m * H + d] *= inv;
            }
            double sum_ov = 0.0;
            size_t n_eval = 0;
            for (int l : {5, 7, 9, 57}) {
                const auto* ql = sc.find(l, -1);
                CHECK(ql != nullptr, "layer present in real router sidecar");
                const std::string pfx = "layers." + std::to_string(l) + ".";
                const auto g = read_bf16_as_f32(pfx + "shortcut_moe_pre_norm.weight");
                const auto W = read_bf16_as_f32(pfx + "gate.weight");
                auto rb = read_f32_tensor(pfx + "router_biases");
                if (rb.size() != E) rb.clear();
                if (g.size() != H || W.size() != static_cast<size_t>(E) * H) continue;
                std::vector<float> xsc(M * H), z_ref(M * E), z_got(M * E), z_exact(M * E);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t d = 0; d < H; ++d) xsc[m * H + d] = xn[m * H + d] * g[d];
                    for (uint32_t e = 0; e < E; ++e) {
                        double acc = 0.0;
                        for (uint32_t d = 0; d < H; ++d) acc += double(W[e * H + d]) * double(xsc[m * H + d]);
                        z_ref[m * E + e] = static_cast<float>(acc);
                    }
                }
                CHECK(ri::eval_router_int8_gemv_cpu(
                          ql->q_packed.data(), ql->row_sc.data(), ql->mean_cone_f16.data(),
                          xsc.data(), z_got.data(), E, H, M, H, E,
                          ql->uses_x_norm ? g.data() : nullptr),
                      "real router eval ok");
                CHECK(ri::eval_router_int8_gemv_cpu(
                          ql->q_packed.data(), ql->row_sc.data(), ql->mean_cone_f16.data(),
                          ql->uses_x_norm ? xn.data() : xsc.data(), z_exact.data(), E, H, M, H, E,
                          nullptr),
                      "real router exact x_norm eval ok");
                double max_div_err = 0.0;
                for (size_t i = 0; i < z_got.size(); ++i) {
                    max_div_err = std::max(max_div_err, static_cast<double>(std::fabs(z_got[i] - z_exact[i])));
                }
                const double snr = compute_snr_db(z_ref, z_got);
                const double ov = compute_top10_overlap(z_ref, z_got, rb, M, E);
                sum_ov += ov;
                ++n_eval;
                std::fprintf(stderr, "  [CERT] router L%d (uses_x_norm=%u): SNR=%.2f dB top10=%.2f%% max_div_err=%.2e\n",
                             l, ql->uses_x_norm, snr, 100.0 * ov, max_div_err);
                CHECK(max_div_err <= 1e-4, "div-gamma matches exact x_norm <= 1e-4");
                CHECK(snr >= 38.0, "real router SNR >= 38 dB");
                CHECK(ov >= 0.975, "real router Top-10 overlap >= 97.5% (M=64 finite-sample)");
            }
            if (n_eval > 0) {
                const double mean_ov = sum_ov / static_cast<double>(n_eval);
                std::fprintf(stderr, "  [CERT] router mean Top-10 across %zu layers: %.2f%%\n",
                             n_eval, 100.0 * mean_ov);
                CHECK(mean_ov >= 0.98, "real router mean Top-10 overlap >= 98%");
            }
        }
    }

    // 3. LM-Head companions: safe_pareto_854 & centered_654_dropin.
    {
        lm::Tiered654LmHeadHostImage m854, m654;
        std::string err;
        CHECK(lm::load_m654_safetensors_file(
                  (comp_dir / "lm_head_m854_v75s/safe_pareto_854/lm_head_safe_pareto_854.safetensors").string(),
                  m854, &err),
              ("load safe_pareto_854: " + err).c_str());
        const uint64_t b854 = m854.header.w6_bytes + m854.header.w5_bytes + m854.header.w4_bytes +
                              m854.header.row_sc_bytes + m854.header.inv_perm_bytes;
        CHECK(m854.header.is_tier8_int8_sym() && b854 == 265420800ULL,
              "safe_pareto_854 int8_sym slab == 265,420,800 B");

        CHECK(lm::load_m654_safetensors_file(
                  (comp_dir / "lm_head_m854_v75s/centered_654_dropin/lm_head_centered_654_dropin.safetensors").string(),
                  m654, &err),
              ("load centered_654_dropin: " + err).c_str());
        const uint64_t b654 = m654.header.w6_bytes + m654.header.w5_bytes + m654.header.w4_bytes +
                              m654.header.row_sc_bytes + m654.header.inv_perm_bytes;
        CHECK(!m654.header.is_tier8_int8_sym() && b654 == 284295168ULL,
              "centered_654_dropin slab == 284,295,168 B");
        std::fprintf(stderr, "  [CERT] lm_head safe_pareto_854 & centered_654_dropin OK\n");
    }

    // 4. WSS-MoE phi/nu + eps=0.35 clamp.
    {
        wss::WssMoeHostTable tbl;
        std::string err;
        CHECK(wss::load_wss_moe_table_safetensors(
                  (comp_dir / "wss_moe_v75s/wss_moe_phi_nu_v75s.safetensors").string(), tbl, err),
              ("load wss_moe_phi_nu_v75s: " + err).c_str());
        CHECK(tbl.num_layers == 28 && tbl.num_experts == 512, "wss_moe 28x512 exact");
        CHECK(tbl.phi_fp16.size() == 28u * 512u && tbl.nu_fp16.size() == 28u * 512u,
              "wss_moe phi/nu fp16 sizes exact");
        for (float v : tbl.nu_fp32) {
            CHECK(std::isfinite(v) && v > 0.0f, "wss_moe nu strictly finite positive");
        }
        CHECK_NEAR(wss::clamp_singleton_eps(-0.1f), 0.0f, 1e-7, "wss clamp lower 0.0");
        CHECK_NEAR(wss::clamp_singleton_eps(0.05f), 0.05f, 1e-7, "wss clamp mid 0.05");
        CHECK_NEAR(wss::clamp_singleton_eps(0.35f), 0.35f, 1e-7, "wss clamp upper 0.35");
        CHECK_NEAR(wss::clamp_singleton_eps(0.9f), 0.35f, 1e-7, "wss clamp >0.35 -> 0.35");
        CHECK_NEAR(wss::clamp_singleton_eps(std::numeric_limits<float>::quiet_NaN()), 0.0f, 1e-7,
                   "wss clamp NaN -> 0.0");
        std::fprintf(stderr, "  [CERT] wss_moe_phi_nu_v75s + eps=0.35 clamp OK\n");
    }

    // 5. GDP-Spectral-Anchor 96 B mask.
    {
        gdp::HeadMask mask;
        std::string err;
        CHECK(gdp::HeadMask::load_override_mask(
                  (comp_dir / "gdp_spectral_anchor_v75s/gdp_spectral_anchor_mask_96b.bin").string(),
                  32, 24, mask, err),
              ("load gdp_spectral_anchor_mask_96b.bin: " + err).c_str());
        CHECK(mask.byte_size() == 96u && mask.frozen_heads == 537,
              "gdp mask 96 B and frozen_heads == 537");
        std::fprintf(stderr, "  [CERT] gdp_spectral_anchor_mask_96b.bin OK (96 B, 537 frozen heads)\n");
    }

    // 6. Zero-LMHead V4 norms safetensors.
    {
        const fs::path zp = comp_dir / "zero_lmhead_v4_cert_v75s/zero_lmhead_v4_norms.safetensors";
        std::map<std::string, std::string> meta;
        std::map<std::string, MinimalStTensor> tens;
        uint64_t db = 0, fsz = 0;
        CHECK(read_minimal_st(zp, meta, tens, db, fsz), "parse zero_lmhead_v4_norms.safetensors");
        CHECK(meta["schema_version"] == "zero_lmhead_v4_cert_v1", "zlh schema_version exact");
        CHECK(tens.count("lm_head.row_l2_fp32") && tens.count("lm_head.centered_row_l2_fp32") &&
                  tens.count("lm_head.mean_row_fp32"),
              "zlh 3 required tensors present");
        const float r_max = std::stof(meta["R_max"]);
        CHECK_NEAR(r_max, 1.69701612f, 1e-6, "zlh R_max exact");
        const auto& rl2 = tens["lm_head.row_l2_fp32"];
        CHECK(rl2.dtype == "F32" && rl2.shape.size() == 1u && rl2.shape[0] == 147456u,
              "zlh row_l2_fp32 shape exact");
        std::vector<float> norms(147456u);
        std::ifstream f(zp, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(db + rl2.begin));
        f.read(reinterpret_cast<char*>(norms.data()), static_cast<std::streamsize>(norms.size() * 4u));
        float obs_max = 0.0f;
        bool all_ok = true;
        for (float v : norms) {
            if (!std::isfinite(v) || v < 0.0f) all_ok = false;
            if (v > obs_max) obs_max = v;
        }
        CHECK(all_ok && obs_max <= r_max + 1e-5f, "zlh row norms finite and <= R_max");
        std::fprintf(stderr, "  [CERT] zero_lmhead_v4_norms.safetensors OK (max=%.6f <= %.6f)\n",
                     obs_max, r_max);
    }
}

}  // namespace

int main() {
    test_draft20k_nowait_bitset_and_boundaries();
    test_draft20k_logit_delta_asan_bounds();
    test_draft20k_recycling();
    test_source_invariants();
    test_router_adaptive_mc_unit_and_guards();
    test_real_companions();
    std::fprintf(stderr, "W91-T1 CPU TEST SUMMARY: %llu checks, %llu failures\n",
                 static_cast<unsigned long long>(g_checks),
                 static_cast<unsigned long long>(g_fails));
    return (g_fails == 0) ? 0 : 1;
}
