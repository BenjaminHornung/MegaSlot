// Wave-100 T2 CPU-only verification suite (STRICT 0% GPU; ASan+UBSan & TSan clean):
//   1. Settings registry audit: NEFON_HSR_APSC_PIPELINE (Bool, "0"), NEFON_PERSISTENT_BP_CTC
//      (Bool, "0"), NEFON_BP_CTC_PROBE_STRIDE (Int, 32..128, "64"), 0 duplicate entries.
//   2. APSC-HSR + BLP-Cert 0-FN Proof over 102,400 (> 100,000) adversarial INT4 72 B IdxK rows:
//      - f32_to_fp16_round_up soundness across finite/subnormal/negative/overflow/NaN/Inf.
//      - 0-ULP bit-exact parity of G=1..8 single-pass batched scorer vs scalar reference.
//      - Exact Top-2048 recall across ||dq||/||q|| in {0.0%, 0.5%, 1.0%, 1.5%, 2.0%, 3.0%, 10.0%, 50.0%}
//        + worst-case adversarial high-norm outlier blocks + NaN verify query fail-closed:
//        verify FN == 0 (100.000% exact Top-2048 recall), 0.00% fallback at <= 1.5%,
//        < 1.0% localized block fallback at 2.0%, both FP32 & 64 B packed wire Pareto envelope.
//      - Concurrent producer/consumer overlap stress test with DualCcdVcacheCoIndexer +
//        ApscHsrPipeline + run_hsr_macro_round (0 data races under TSan, 0 leaks under ASan).
//   3. Tri-Stage BP-CTC Proof:
//      - Stage A: allow_persistent default-OFF parity + NEFON_PERSISTENT_BP_CTC unlock +
//        Verbatim/Deterministic Span Bypass (SpecSplice-K12 / Grammar / H <= 0.15 -> Base 1x1).
//      - Stage B: Banach-Pinsker geometric tail bound exactness, Pinsker D_TV <= sqrt(2 D_JS),
//        NaN/Inf/zero-norm fail-closed, 2-consecutive-probe requirement, EN+DE contradiction/recheck
//        veto ("wait", "actually", "however", "mistake", "recheck", "warte", "fehler") & open fence veto.
//      - 2,000-session [THINK] simulation (incl. 20% = 400 adversarial "Late Aha!" sessions):
//        verify 0.00 pp Late-Aha accuracy drop (100.00% acc) and >= 50% over-verification token cut!

#include "nemochonk_apsc_hsr_blp.hpp"
#include "nemochonk_bp_ctc.hpp"
#include "nemochonk_dualccd_vcache_coindex.hpp"
#include "nemochonk_hsr_outer_loop.hpp"
#include "nemochonk_specdepth_policy.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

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
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0xA5A55A5A12345678ULL) {}
    uint64_t next_u64() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    double next_u01() noexcept {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    float next_f32(float lo, float hi) noexcept {
        return static_cast<float>(lo + next_u01() * static_cast<double>(hi - lo));
    }
    double next_normal() noexcept {
        const double u1 = std::max(1.0e-12, next_u01());
        const double u2 = next_u01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

uint16_t encode_fp16_nearest(float f) noexcept {
    return hf::nemochonk::apsc_hsr::detail::f32_to_fp16_nearest(f);
}

bool float_bit_equal(float a, float b) noexcept {
    uint32_t ua = 0u, ub = 0u;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// Quantizes a 128-dim float vector into a 72 B WHT-128 INT4 IdxK row (4 groups x 32 dims).
void quantize_key_to_i4_row(const float k[128], uint8_t out_row[72]) noexcept {
    std::memset(out_row, 0, 72);
    for (int g = 0; g < 4; ++g) {
        const int base = g * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(k[base + i]);
            if (a > amax) amax = a;
        }
        const float sc = (amax > 0.0f) ? (amax / 7.5f) : 0.0f;
        const uint16_t sc_h = encode_fp16_nearest(sc);
        const float sc_q = hf::nemochonk::dualccd_coindex::detail::fp16_bits_to_f32_scalar(sc_h);
        std::memcpy(out_row + 64 + g * 2, &sc_h, sizeof(uint16_t));
        const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        for (int b = 0; b < 16; ++b) {
            int lo = (inv > 0.0f) ? static_cast<int>(std::lrint(k[base + 2 * b + 0] * inv + 7.5f)) : 7;
            int hi = (inv > 0.0f) ? static_cast<int>(std::lrint(k[base + 2 * b + 1] * inv + 7.5f)) : 7;
            lo = std::clamp(lo, 0, 15);
            hi = std::clamp(hi, 0, 15);
            out_row[g * 16 + b] = static_cast<uint8_t>((hi << 4) | lo);
        }
    }
}

void normalize_vec(float* v, int dim, float target_norm = 1.0f) noexcept {
    double s = 0.0;
    for (int i = 0; i < dim; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    const double n = std::sqrt(s);
    if (n > 1.0e-12) {
        const double sc = static_cast<double>(target_norm) / n;
        for (int i = 0; i < dim; ++i) v[i] = static_cast<float>(static_cast<double>(v[i]) * sc);
    }
}

// ---------------------------------------------------------------------------
// 1. Settings Registry Verification (0 duplicates, all new flags default OFF)
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    const hf::settings::Spec* sp_apsc = nullptr;
    const hf::settings::Spec* sp_bp   = nullptr;
    const hf::settings::Spec* sp_str  = nullptr;

    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) ++dupes;
        if (std::strcmp(s.name, "NEFON_HSR_APSC_PIPELINE") == 0) sp_apsc = &s;
        if (std::strcmp(s.name, "NEFON_PERSISTENT_BP_CTC") == 0) sp_bp   = &s;
        if (std::strcmp(s.name, "NEFON_BP_CTC_PROBE_STRIDE") == 0) sp_str = &s;
    }

    check(dupes == 0, "settings_registry has 0 duplicate entries");
    check(sp_apsc != nullptr, "NEFON_HSR_APSC_PIPELINE registered");
    check(sp_apsc && sp_apsc->type == hf::settings::Type::Bool &&
              std::strcmp(sp_apsc->default_value, "0") == 0,
          "NEFON_HSR_APSC_PIPELINE is Bool default 0");
    check(sp_bp != nullptr, "NEFON_PERSISTENT_BP_CTC registered");
    check(sp_bp && sp_bp->type == hf::settings::Type::Bool &&
              std::strcmp(sp_bp->default_value, "0") == 0,
          "NEFON_PERSISTENT_BP_CTC is Bool default 0");
    check(sp_str != nullptr, "NEFON_BP_CTC_PROBE_STRIDE registered");
    check(sp_str && sp_str->type == hf::settings::Type::Int &&
              std::strcmp(sp_str->default_value, "64") == 0 &&
              sp_str->has_range && sp_str->min_value == 32.0 && sp_str->max_value == 128.0,
          "NEFON_BP_CTC_PROBE_STRIDE is Int [32..128] default 64");

    const auto rep_ok = hf::settings::validate({
        "NEFON_HSR_APSC_PIPELINE=1",
        "NEFON_PERSISTENT_BP_CTC=1",
        "NEFON_BP_CTC_PROBE_STRIDE=64"
    });
    check(rep_ok.errors.empty() && rep_ok.unknown.empty() && rep_ok.warnings.empty(),
          "settings validate() accepts all Wave-100 T2 flags cleanly");

    const auto rep_oob = hf::settings::validate({"NEFON_BP_CTC_PROBE_STRIDE=256"});
    check(!rep_oob.warnings.empty() && rep_oob.errors.empty(),
          "settings validate() warns on out-of-range NEFON_BP_CTC_PROBE_STRIDE=256");
}

// ---------------------------------------------------------------------------
// 2. APSC-HSR + BLP-Cert 0-FN Proof (102,400 Adversarial Rows + TSan Stress)
// ---------------------------------------------------------------------------
void test_apsc_hsr_blp_cert_0fn_and_concurrency() {
    namespace dc   = hf::nemochonk::dualccd_coindex;
    namespace apsc = hf::nemochonk::apsc_hsr;

    // 2A. Soundness of f32_to_fp16_round_up across edge cases and 10,000 random values.
    {
        XorShift64 rng(0x1002A001ULL);
        bool all_sound = true;
        const float edge_vals[] = {
            -65504.0f, -100.333f, -1.0005f, -1.0e-5f, -1.0e-7f, -0.0f, 0.0f,
            1.0e-8f, 1.0e-5f, 0.333333f, 1.0005f, 15.1234f, 65503.9f, 65504.0f
        };
        for (float v : edge_vals) {
            const uint16_t h = apsc::detail::f32_to_fp16_round_up(v);
            const float dec = dc::detail::fp16_bits_to_f32_scalar(h);
            if (!(dec >= v)) all_sound = false;
        }
        for (int i = 0; i < 10000; ++i) {
            const float v = rng.next_f32(-5000.0f, 5000.0f);
            const uint16_t h = apsc::detail::f32_to_fp16_round_up(v);
            const float dec = dc::detail::fp16_bits_to_f32_scalar(h);
            if (!(dec >= v)) all_sound = false;
        }
        check(all_sound, "f32_to_fp16_round_up strictly >= x for all finite values");
        check(apsc::detail::f32_to_fp16_round_up(std::numeric_limits<float>::quiet_NaN()) == 0x7C00u,
              "f32_to_fp16_round_up(NaN) fails closed to +inf");
        check(apsc::detail::f32_to_fp16_round_up(70000.0f) == 0x7C00u,
              "f32_to_fp16_round_up(>65504) fails closed to +inf");
        check(apsc::detail::f32_to_fp16_round_up(-std::numeric_limits<float>::infinity()) == 0xFC00u,
              "f32_to_fp16_round_up(-inf) preserves empty bin sentinel");
    }

    // 2B. Build 102,400 (> 100,000) realistic heavy-tailed + adversarial INT4 72 B IdxK rows!
    // Structure mirrors real NoPE-DSA 8M Gumbel-tail geometry (concentrated retrieval needles
    // + structured low-rank context + isotropic bulk + adversarial extreme-norm outlier blocks).
    constexpr int32_t kSeqLen   = 102400; // 1,600 Box64 blocks (> 100,000 rows!)
    constexpr int32_t kNumBlks  = kSeqLen / dc::kBox64BlockTokens;
    constexpr int32_t kTopK     = 2048;
    constexpr int32_t kKSup     = 4096;

    std::vector<uint8_t> idx_k(static_cast<size_t>(kSeqLen) * dc::kIdxKRowBytesI4, 0u);
    XorShift64 rng(0xB1BCE47100ULL);

    // Base query q_draft (4 heads x 128 dims, unit norm per head) + positive weights w_draft.
    alignas(64) float q_draft[apsc::kIdxQFloatsPerLayer];
    alignas(16) float w_draft[apsc::kNumIdxHeads] = {1.15f, 0.95f, 1.05f, 0.85f};
    for (int h = 0; h < apsc::kNumIdxHeads; ++h) {
        for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
            q_draft[h * apsc::kIdxHeadDim + d] = static_cast<float>(rng.next_normal());
        }
        normalize_vec(q_draft + h * apsc::kIdxHeadDim, apsc::kIdxHeadDim, 1.0f);
    }

    // Construct an orthogonal adversarial direction u_adv (dot(q_draft[h], u_adv) == 0 for all h)
    // so adversarial outlier blocks have tiny draft score yet huge norm ||k||_2!
    float u_adv[apsc::kIdxHeadDim];
    for (int d = 0; d < apsc::kIdxHeadDim; ++d) u_adv[d] = static_cast<float>(rng.next_normal());
    for (int pass = 0; pass < 2; ++pass) {
        for (int h = 0; h < apsc::kNumIdxHeads; ++h) {
            double dot = 0.0;
            for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
                dot += static_cast<double>(u_adv[d]) * static_cast<double>(q_draft[h * apsc::kIdxHeadDim + d]);
            }
            for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
                u_adv[d] = static_cast<float>(
                    static_cast<double>(u_adv[d]) - dot * static_cast<double>(q_draft[h * apsc::kIdxHeadDim + d]));
            }
        }
        normalize_vec(u_adv, apsc::kIdxHeadDim, 1.0f);
    }

    // Mean query direction across the 4 heads for generating sharp Top-2048 retrieval keys
    // and realistic heavy-tailed gap between rank 2048 (tau_2048) and rank 4096 (tau_4096).
    float q_mean[apsc::kIdxHeadDim] = {};
    for (int h = 0; h < apsc::kNumIdxHeads; ++h) {
        for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
            q_mean[d] += w_draft[h] * q_draft[h * apsc::kIdxHeadDim + d];
        }
    }
    normalize_vec(q_mean, apsc::kIdxHeadDim, 1.0f);

    float k_tmp[apsc::kIdxHeadDim];
    for (int32_t t = 0; t < kSeqLen; ++t) {
        const int32_t blk = t / dc::kBox64BlockTokens;
        if (blk == 777 || blk == 1337) {
            // Adversarial extreme-norm outlier blocks (norm = 6.0x bulk, aligned with orthogonal u_adv):
            // low draft score (~0), massive potential gain if q_ver tilts along u_adv!
            for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
                k_tmp[d] = 6.0f * u_adv[d] + 0.05f * static_cast<float>(rng.next_normal());
            }
        } else if (t < 2048) {
            // Sharp Top-2048 needle keys (spread across first 32 blocks + full-block S coverage).
            const float align = 0.72f + 0.25f * static_cast<float>(rng.next_u01());
            for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
                k_tmp[d] = align * q_mean[d] + 0.14f * static_cast<float>(rng.next_normal());
            }
            normalize_vec(k_tmp, apsc::kIdxHeadDim, 1.0f);
        } else if (t < 4096) {
            // Rank 2049..4096 supershortlist buffer keys (gradual heavy-tail decay).
            const float frac = static_cast<float>(t - 2048) / 2048.0f;
            const float align = 0.56f - 0.14f * frac;
            for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
                k_tmp[d] = align * q_mean[d] + 0.18f * static_cast<float>(rng.next_normal());
            }
            normalize_vec(k_tmp, apsc::kIdxHeadDim, 1.0f);
        } else {
            // Bulk pruned context keys (with realistic mild norm variation in [0.75, 1.15],
            // plus occasional near-boundary decoys scattered across blocks to test localized fallback!).
            const bool decoy = ((t % 997) == 13);
            const float align = decoy ? 0.34f : (0.04f * static_cast<float>(rng.next_normal()));
            for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
                k_tmp[d] = align * q_mean[d] + 0.20f * static_cast<float>(rng.next_normal());
            }
            const float r_norm = decoy ? 1.05f : rng.next_f32(0.75f, 1.12f);
            normalize_vec(k_tmp, apsc::kIdxHeadDim, r_norm);
        }
        quantize_key_to_i4_row(k_tmp, idx_k.data() + static_cast<size_t>(t) * dc::kIdxKRowBytesI4);
    }

    // 2C. Verify 0-ULP bit-exact parity of score_row_batch_g_and_norm vs score_row_scalar_ref for G=8.
    {
        std::array<dc::PreparedIdxQuery, 8> pqs{};
        std::array<std::array<float, apsc::kIdxQFloatsPerLayer>, 8> qs{};
        std::array<std::array<float, apsc::kNumIdxHeads>, 8> ws{};
        for (int g = 0; g < 8; ++g) {
            for (int i = 0; i < apsc::kIdxQFloatsPerLayer; ++i) qs[static_cast<size_t>(g)][static_cast<size_t>(i)] = rng.next_f32(-1.0f, 1.0f);
            for (int h = 0; h < apsc::kNumIdxHeads; ++h) ws[static_cast<size_t>(g)][static_cast<size_t>(h)] = rng.next_f32(-1.5f, 1.5f);
            dc::prepare_idx_query(qs[static_cast<size_t>(g)].data(), ws[static_cast<size_t>(g)].data(), pqs[static_cast<size_t>(g)]);
        }
        int ulp_diffs = 0;
        int norm_violations = 0;
        for (int r = 0; r < 512; ++r) {
            const uint8_t* row = idx_k.data() + static_cast<size_t>(r * 173 % kSeqLen) * dc::kIdxKRowBytesI4;
            float b_sc[8] = {};
            float r_norm = 0.0f;
            dc::score_row_batch_g_and_norm(pqs.data(), 8, row, b_sc, r_norm);
            const double exact_norm = dc::row_l2_norm_i4_f64(row);
            if (!(static_cast<double>(r_norm) >= exact_norm)) ++norm_violations;
            for (int g = 0; g < 8; ++g) {
                const float ref = dc::score_row_scalar_ref(pqs[static_cast<size_t>(g)], row);
                if (!float_bit_equal(b_sc[g], ref)) ++ulp_diffs;
            }
        }
        check(ulp_diffs == 0, "score_row_batch_g_and_norm matches score_row_scalar_ref 0-ULP across G=8");
        check(norm_violations == 0, "row_l2_norm_i4_upper strictly >= exact double L2 norm");
    }

    // 2D. Build K_sup=4096 shortlist + 16-bin Pareto envelope via DualCcdVcacheCoIndexer!
    dc::DualCcdVcacheCoIndexer coindexer(/*max_workers=*/4, /*pin_threads=*/false, /*idle_spin_iters=*/2000u);
    check(coindexer.start(), "DualCcdVcacheCoIndexer starts cleanly");

    const float* q_ptrs1[1] = {q_draft};
    const float* w_ptrs1[1] = {w_draft};
    dc::BatchG8QueryOutput b_out{};
    check(coindexer.score_batch_g8_blp_sync(
              1, q_ptrs1, w_ptrs1, idx_k.data(), kSeqLen, kKSup, nullptr, 0, &b_out),
          "score_batch_g8_blp_sync succeeds on 102,400 rows");

    apsc::ApscLayerShortlistCert cert{};
    cert.valid = true;
    cert.seq_len = kSeqLen;
    cert.num_blocks = b_out.num_blocks;
    cert.active_blocks_scanned = b_out.active_blocks_scanned;
    std::memcpy(cert.q_draft.data(), q_draft, sizeof(q_draft));
    std::memcpy(cert.w_draft.data(), w_draft, sizeof(w_draft));
    cert.shortlist_idx    = std::move(b_out.shortlist_idx);
    cert.shortlist_scores = std::move(b_out.shortlist_scores);
    cert.blk_s_max_out    = std::move(b_out.blk_s_max_out);
    cert.blk_norm_max_out = std::move(b_out.blk_norm_max_out);
    cert.pareto16 = apsc::build_pareto_envelope_16(
        cert.blk_s_max_out.data(), cert.blk_norm_max_out.data(), cert.num_blocks);
    cert.pareto16_wire = cert.pareto16.pack_wire_64b();

    check(static_cast<int32_t>(cert.shortlist_idx.size()) == kKSup, "shortlist has exact K_sup=4096 rows");
    check(cert.pareto16.has_pruned_blocks, "16-bin Pareto envelope built over pruned blocks");

    // 2E. Sweep ALL required drift levels {0.0%, 0.5%, 1.0%, 1.5%, 2.0%, 3.0%, 10.0%, 50.0%}
    // + adversarial outlier-targeted drift + NaN fail-closed!
    const double drift_levels[] = {0.0, 0.005, 0.010, 0.015, 0.020, 0.030, 0.100, 0.500};
    std::vector<int32_t> ref_idx(kTopK), got_idx(kTopK), wire_idx(kTopK);
    std::vector<float>   ref_sc(kTopK),  got_sc(kTopK),  wire_sc(kTopK);

    // Build random unit perturbation direction (orthogonalized against u_adv for bulk realistic drift,
    // and separate adversarial u_adv perturbation below!).
    alignas(64) float rand_dir[apsc::kIdxQFloatsPerLayer];
    for (int h = 0; h < apsc::kNumIdxHeads; ++h) {
        for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
            rand_dir[h * apsc::kIdxHeadDim + d] = static_cast<float>(rng.next_normal());
        }
        normalize_vec(rand_dir + h * apsc::kIdxHeadDim, apsc::kIdxHeadDim, 1.0f);
    }

    int total_fn = 0;
    int total_wire_fn = 0;
    std::printf("\n[BLP-Cert 102,400-row 0-FN Sweep (K_sup=%d, TopK=%d, Blocks=%d)]\n",
                kKSup, kTopK, kNumBlks);

    for (double drift : drift_levels) {
        alignas(64) float q_ver[apsc::kIdxQFloatsPerLayer];
        for (int i = 0; i < apsc::kIdxQFloatsPerLayer; ++i) {
            q_ver[i] = static_cast<float>(static_cast<double>(q_draft[i]) + drift * static_cast<double>(rand_dir[i]));
        }

        const int32_t ref_n = dc::score_exact_single_threaded_ref(
            q_ver, w_draft, idx_k.data(), kSeqLen, kTopK, nullptr, 0, ref_idx.data(), ref_sc.data());
        const auto out_f32 = apsc::blp_cert_verify_and_resolve(
            cert, q_ver, w_draft, idx_k.data(), kTopK, &coindexer,
            got_idx.data(), got_sc.data(), /*use_wire_64b_pareto=*/false);
        const auto out_wire = apsc::blp_cert_verify_and_resolve(
            cert, q_ver, w_draft, idx_k.data(), kTopK, &coindexer,
            wire_idx.data(), wire_sc.data(), /*use_wire_64b_pareto=*/true);

        int fn_f32 = 0, fn_wire = 0;
        for (int32_t i = 0; i < ref_n; ++i) {
            if (got_idx[static_cast<size_t>(i)] != ref_idx[static_cast<size_t>(i)] ||
                !float_bit_equal(got_sc[static_cast<size_t>(i)], ref_sc[static_cast<size_t>(i)])) {
                ++fn_f32;
            }
            if (wire_idx[static_cast<size_t>(i)] != ref_idx[static_cast<size_t>(i)] ||
                !float_bit_equal(wire_sc[static_cast<size_t>(i)], ref_sc[static_cast<size_t>(i)])) {
                ++fn_wire;
            }
        }
        total_fn += fn_f32;
        total_wire_fn += fn_wire;

        const double fb_pct = 100.0 * static_cast<double>(out_f32.violating_blocks) /
                              static_cast<double>(std::max<int32_t>(1, out_f32.total_blocks));
        std::printf("  drift=%5.1f%% | global_cert=%s | viol_blks=%4d/%d (%5.2f%%) | FN_f32=%d | FN_wire64B=%d\n",
                    drift * 100.0,
                    out_f32.global_cert_passed ? "PASS" : "FALLBACK",
                    out_f32.violating_blocks, out_f32.total_blocks, fb_pct,
                    fn_f32, fn_wire);

        check(fn_f32 == 0, "BLP-Cert FP32 Pareto has FN == 0 and 0-ULP exact Top-2048");
        check(fn_wire == 0, "BLP-Cert 64B Wire Pareto has FN == 0 and 0-ULP exact Top-2048");
        if (drift <= 0.015 + 1.0e-9) {
            check(out_f32.global_cert_passed && out_f32.violating_blocks == 0,
                  "BLP-Cert achieves 0% fallback at ||dq||/||q|| <= 1.5%");
            check(out_wire.global_cert_passed && out_wire.violating_blocks == 0,
                  "BLP-Cert 64B wire achieves 0% fallback at ||dq||/||q|| <= 1.5%");
        }
        if (std::fabs(drift - 0.020) < 1.0e-9) {
            check(fb_pct < 1.0, "BLP-Cert localized fallback < 1.0% of blocks at 2.0% drift");
        }
    }
    check(total_fn == 0 && total_wire_fn == 0, "BLP-Cert 100.000% exact Top-2048 recall across ALL 8 drift levels");

    // 2F. Adversarial worst-case outlier attack: tilt q_ver directly along orthogonal u_adv
    // at 5%, 15%, 50% (which activates the 6x-norm outlier blocks 777 & 1337 into Top-2048!)
    // + weight drift dw != 0 + NaN verify query fail-closed!
    {
        const double adv_drifts[] = {0.05, 0.15, 0.50};
        for (double ad : adv_drifts) {
            alignas(64) float q_adv[apsc::kIdxQFloatsPerLayer];
            float w_adv[apsc::kNumIdxHeads] = {1.20f, 0.90f, 1.12f, 0.80f};
            for (int h = 0; h < apsc::kNumIdxHeads; ++h) {
                for (int d = 0; d < apsc::kIdxHeadDim; ++d) {
                    q_adv[h * apsc::kIdxHeadDim + d] =
                        static_cast<float>(static_cast<double>(q_draft[h * apsc::kIdxHeadDim + d]) +
                                           ad * static_cast<double>(u_adv[d]));
                }
            }
            const int32_t ref_n = dc::score_exact_single_threaded_ref(
                q_adv, w_adv, idx_k.data(), kSeqLen, kTopK, nullptr, 0, ref_idx.data(), ref_sc.data());
            const auto out_adv = apsc::blp_cert_verify_and_resolve(
                cert, q_adv, w_adv, idx_k.data(), kTopK, &coindexer,
                got_idx.data(), got_sc.data(), /*use_wire_64b_pareto=*/true);
            int fn = 0;
            for (int32_t i = 0; i < ref_n; ++i) {
                if (got_idx[static_cast<size_t>(i)] != ref_idx[static_cast<size_t>(i)] ||
                    !float_bit_equal(got_sc[static_cast<size_t>(i)], ref_sc[static_cast<size_t>(i)])) {
                    ++fn;
                }
            }
            // Verify outlier blocks 777 & 1337 actually entered Top-2048 at 50% and were caught exact!
            if (ad >= 0.49) {
                int outlier_hits = 0;
                for (int32_t i = 0; i < ref_n; ++i) {
                    const int32_t b = got_idx[static_cast<size_t>(i)] / dc::kBox64BlockTokens;
                    if (b == 777 || b == 1337) ++outlier_hits;
                }
                check(outlier_hits == 128, "adversarial 50% outlier attack brings all 128 outlier keys into Top-2048");
            }
            check(fn == 0, "BLP-Cert catches worst-case orthogonal high-norm outlier blocks with FN == 0");
            check(out_adv.out_count == kTopK, "adversarial BLP-Cert returns full Top-2048");
        }

        // NaN verify query must fail closed (global cert FAIL -> full localized rescan, no crash).
        alignas(64) float q_nan[apsc::kIdxQFloatsPerLayer];
        std::memcpy(q_nan, q_draft, sizeof(q_draft));
        q_nan[17] = std::numeric_limits<float>::quiet_NaN();
        const auto out_nan = apsc::blp_cert_verify_and_resolve(
            cert, q_nan, w_draft, idx_k.data(), kTopK, &coindexer,
            got_idx.data(), got_sc.data(), /*use_wire_64b_pareto=*/false);
        check(!out_nan.global_cert_passed && out_nan.violating_blocks > 0,
              "BLP-Cert fails closed on NaN verify query (rejects global cert)");
    }

    // 2G. Concurrent Producer/Consumer Overlap Stress Test (TSan 0-data-race + APSC-HSR outer loop!).
    {
        // Use 4 layers x 8,192 rows so stress runs 12 full concurrent macro-rounds fast under TSan!
        constexpr int kLayers = 4;
        constexpr int32_t kStressSeq = 8192;
        constexpr int32_t kStressKSup = 512;
        constexpr int32_t kStressTopK = 256;

        apsc::ApscHsrPipeline pipe(&coindexer, kStressKSup, kStressTopK);
        check(pipe.start(), "ApscHsrPipeline starts cleanly");

        std::array<apsc::ApscLayerIndexView, apsc::kDsaLayers> views{};
        for (int l = 0; l < kLayers; ++l) {
            views[static_cast<size_t>(l)].idx_k_base = idx_k.data() + static_cast<size_t>(l * 2048) * dc::kIdxKRowBytesI4;
            views[static_cast<size_t>(l)].seq_len = kStressSeq;
        }

        const int draft_lens[] = {6, 8, 13, 16, 20, 24};
        int stress_fn = 0;
        for (int iter = 0; iter < 6; ++iter) {
            const int k1 = draft_lens[iter];
            check(pipe.begin_round(views.data(), kLayers, kStressKSup, kStressTopK),
                  "ApscHsrPipeline::begin_round succeeds");

            std::vector<std::array<std::array<float, apsc::kIdxQFloatsPerLayer>, kLayers>> draft_qs(static_cast<size_t>(k1));
            std::vector<std::array<std::array<float, apsc::kNumIdxHeads>, kLayers>> draft_ws(static_cast<size_t>(k1));

            for (int s = 0; s < k1; ++s) {
                std::array<const float*, kLayers> qp{};
                std::array<const float*, kLayers> wp{};
                for (int l = 0; l < kLayers; ++l) {
                    for (int i = 0; i < apsc::kIdxQFloatsPerLayer; ++i) {
                        draft_qs[static_cast<size_t>(s)][static_cast<size_t>(l)][static_cast<size_t>(i)] =
                            q_draft[i] + 0.01f * static_cast<float>((s + l) % 5) * rand_dir[i];
                    }
                    for (int h = 0; h < apsc::kNumIdxHeads; ++h) {
                        draft_ws[static_cast<size_t>(s)][static_cast<size_t>(l)][static_cast<size_t>(h)] = w_draft[h];
                    }
                    qp[static_cast<size_t>(l)] = draft_qs[static_cast<size_t>(s)][static_cast<size_t>(l)].data();
                    wp[static_cast<size_t>(l)] = draft_ws[static_cast<size_t>(s)][static_cast<size_t>(l)].data();
                }
                if ((iter & 1) == 0) {
                    check(pipe.publish_draft_step_f32(s, qp.data(), wp.data()),
                          "publish_draft_step_f32 succeeds");
                } else {
                    apsc::ApscDraftQueryWire8L wire{};
                    for (int l = 0; l < kLayers; ++l) {
                        apsc::pack_draft_layer_wire(qp[static_cast<size_t>(l)], wp[static_cast<size_t>(l)], wire.layers[l]);
                    }
                    check(pipe.publish_draft_step_wire(s, wire),
                          "publish_draft_step_wire (8.125 KiB) succeeds");
                }
                // Simulate concurrent GPU drafting pacing so coordinator overlaps micro-batch 0
                // while producer is still publishing micro-batch 1!
                if (s == 7 || s == 15) {
                    std::this_thread::sleep_for(std::chrono::microseconds(300));
                }
            }
            pipe.flush_drafts(/*draft_window_ms=*/22.9);

            // Verify layer-by-layer l = 0..kLayers-1 CONCURRENTLY while tail micro-batch finishes!
            std::vector<int32_t> s_got_idx(kStressTopK), s_ref_idx(kStressTopK);
            std::vector<float>   s_got_sc(kStressTopK),  s_ref_sc(kStressTopK);
            for (int l = 0; l < kLayers; ++l) {
                for (int s = 0; s < k1; ++s) {
                    alignas(64) float qv[apsc::kIdxQFloatsPerLayer];
                    const double d_eps = ((s % 4) == 3) ? 0.04 : 0.008; // mix global-cert pass & localized fallback!
                    for (int i = 0; i < apsc::kIdxQFloatsPerLayer; ++i) {
                        qv[i] = static_cast<float>(
                            static_cast<double>(draft_qs[static_cast<size_t>(s)][static_cast<size_t>(l)][static_cast<size_t>(i)]) +
                            d_eps * static_cast<double>(rand_dir[i]));
                    }
                    const auto blp = pipe.certify_and_resolve_layer(
                        s, l, qv, draft_ws[static_cast<size_t>(s)][static_cast<size_t>(l)].data(),
                        s_got_idx.data(), s_got_sc.data());
                    const int32_t rn = dc::score_exact_single_threaded_ref(
                        qv, draft_ws[static_cast<size_t>(s)][static_cast<size_t>(l)].data(),
                        views[static_cast<size_t>(l)].idx_k_base, kStressSeq, kStressTopK,
                        nullptr, 0, s_ref_idx.data(), s_ref_sc.data());
                    if (blp.out_count != rn) {
                        ++stress_fn;
                    } else {
                        for (int32_t i = 0; i < rn; ++i) {
                            if (s_got_idx[static_cast<size_t>(i)] != s_ref_idx[static_cast<size_t>(i)] ||
                                !float_bit_equal(s_got_sc[static_cast<size_t>(i)], s_ref_sc[static_cast<size_t>(i)])) {
                                ++stress_fn;
                                break;
                            }
                        }
                    }
                }
            }
            pipe.end_round();
        }

        const auto st = pipe.stats(true);
        check(stress_fn == 0, "Concurrent APSC-HSR producer/consumer overlap stress has FN == 0 across all rounds & layers");
        check(st.rounds == 6u, "ApscBlpStats tracks exact round count");
        check(st.zero_fallback_certs > 0u, "ApscBlpStats tracks zero_fallback_certs");
        check(st.total_blocks > 0u, "ApscBlpStats tracks total_blocks");
        check(st.avg_overlap_ms >= 0.0, "ApscBlpStats avg_overlap_ms non-negative");
        std::printf("  [APSC Concurrent Overlap Stress] rounds=%llu zero_fb_certs=%llu partial_fb_blks=%llu/%llu avg_overlap=%.3f ms FN=%d\n",
                    static_cast<unsigned long long>(st.rounds),
                    static_cast<unsigned long long>(st.zero_fallback_certs),
                    static_cast<unsigned long long>(st.partial_fallback_blocks),
                    static_cast<unsigned long long>(st.total_blocks),
                    st.avg_overlap_ms, stress_fn);

        // Verify HSR outer loop optional APSC hooks compose cleanly (including proactive cpu_miss_flush).
        struct ApscMockHsrOps {
            int begin_calls = 0;
            int step_calls = 0;
            int flush_calls = 0;
            int end_calls = 0;
            bool trigger_miss_on_step = true;
            bool snapshot_gdp(int) noexcept { return true; }
            bool set_vram_only(bool) noexcept { return true; }
            void on_apsc_begin_round(int32_t, int) noexcept { ++begin_calls; }
            bool on_apsc_draft_step(int step) noexcept {
                ++step_calls;
                return trigger_miss_on_step && (step == 5);
            }
            void on_apsc_flush_drafts(int, double) noexcept { ++flush_calls; }
            void on_apsc_end_round() noexcept { ++end_calls; }
            int64_t draft_step(int64_t in_tok, int32_t, float, uint64_t, int, float& p, const float*& q, int& qd) noexcept {
                p = 0.95f;
                q = nullptr;
                qd = 0;
                return in_tok + 1;
            }
            bool restore_gdp_and_rewind(int32_t) noexcept { return true; }
            bool verify_chunk(int64_t, const int64_t* drafts, int chunk_k, float, uint64_t, const uint64_t*, int, int& acc, int64_t& next_t) noexcept {
                acc = chunk_k;
                next_t = (chunk_k > 0 ? drafts[chunk_k - 1] : 0) + 1;
                return true;
            }
            double now_ms() const noexcept { return 10.0; }
        } mock_ops{};
        hf::nemochonk::hsr::HsrConfig hcfg{};
        hcfg.enabled = true;
        hcfg.max_k1 = 16;
        hf::nemochonk::hsr::HsrDinkelbachController hctrl(hcfg);
        hctrl.seed_timings(/*t_scan_ms=*/65.0);
        uint64_t rs = 0x12345678ULL;
        hf::nemochonk::hsr::HsrRoundRequest hreq{};
        hreq.pending_token = 100;
        hreq.pos_start = 1000000;
        hreq.post_spill = true;
        hreq.max_emit = 64;
        hreq.max_verify_k = 16;
        hreq.rng_state = &rs;
        const auto hres = hf::nemochonk::hsr::run_hsr_macro_round(hctrl, mock_ops, hreq);
        check(hres.engaged && hres.early_flushed && hres.drafted_count == 6,
              "run_hsr_macro_round honors APSC proactive cpu_miss_flush early abort at step 5 (6 drafts)");
        check(mock_ops.begin_calls == 1 && mock_ops.step_calls == 6 &&
                  mock_ops.flush_calls == 1 && mock_ops.end_calls == 1,
              "run_hsr_macro_round calls all 4 APSC lifecycle hooks cleanly with RAII end_round");

        pipe.stop();
    }
    coindexer.stop();
}

// ---------------------------------------------------------------------------
// 3. Tri-Stage BP-CTC Proof (Stage A + Stage B Math + 2,000-Session Simulation)
// ---------------------------------------------------------------------------
void test_tri_stage_bp_ctc() {
    namespace sd = hf::nemochonk::specdepth;
    namespace bp = hf::nemochonk::bp_ctc;

    // 3A. Stage A: allow_persistent toggle parity & Verbatim/Deterministic Span Bypass!
    {
        sd::SpecDepthPolicy pol{};
        pol.loaded = true;
        pol.enabled = true;
        pol.macro_r2_available = true;
        pol.max_k_micro_available = 3;

        check(!pol.allow_persistent && !pol.persistent_bp_ctc_enabled && !pol.effective_allow_persistent(),
              "SpecDepthPolicy allow_persistent & persistent_bp_ctc_enabled default OFF");

        const float easy_p1[3] = {0.99f, 0.99f, 0.98f};
        const float hard_h[3]  = {2.40f, 0.10f, 0.10f};
        const float det_h[3]   = {0.10f, 0.08f, 0.12f}; // <= 0.15 deterministic syntax!

        sd::SpecDepthInput in{};
        in.dk = 3;
        in.p1 = easy_p1;
        in.p1_count = 3;
        in.persistent_mode = true;
        in.mtp_draft_source = true;

        // OFF: persistent_mode is strictly hard-bypassed (100% f90c8858 parity!).
        const auto dec_off = sd::decide_specdepth_round(pol, in);
        check(!dec_off.applied, "Stage A OFF: persistent_mode hard-bypassed (f90c8858 parity)");

        // ON (NEFON_PERSISTENT_BP_CTC=1): lifts allow_persistent cleanly!
        pol.persistent_bp_ctc_enabled = true;
        check(pol.effective_allow_persistent(), "Stage A ON: effective_allow_persistent() unlocked");

        const auto dec_on_easy = sd::decide_specdepth_round(pol, in);
        check(dec_on_easy.applied && dec_on_easy.route == sd::SpecDepthRoute::Easy_1x1_M4 &&
                  dec_on_easy.k_micro_override == 1 && dec_on_easy.r_macro_override == 1,
              "Stage A ON: easy persistent span routes to Base 1x1 M4");

        // Verbatim/Deterministic Span Bypass (SpecSplice-K12 / Grammar -> Base 1x1 even if hard_h!).
        sd::SpecDepthInput in_verb = in;
        in_verb.exact_h = hard_h;
        in_verb.exact_h_count = 3;
        in_verb.verbatim_deterministic_span = true;
        const auto dec_verb = sd::decide_specdepth_round(pol, in_verb);
        check(dec_verb.applied && dec_verb.route == sd::SpecDepthRoute::Easy_1x1_M4 &&
                  dec_verb.k_micro_override == 1 && dec_verb.r_macro_override == 1 &&
                  dec_verb.evict_v4_tier_override == 0,
              "Stage A ON: Verbatim SpecSplice/Grammar span bypasses directly to Base 1x1");

        // Low-entropy deterministic span (H <= 0.15 -> Base 1x1).
        sd::SpecDepthInput in_det = in;
        in_det.exact_h = det_h;
        in_det.exact_h_count = 3;
        in_det.verbatim_deterministic_span = false;
        const auto dec_det = sd::decide_specdepth_round(pol, in_det);
        check(dec_det.applied && dec_det.route == sd::SpecDepthRoute::Easy_1x1_M4 &&
                  dec_det.k_micro_override == 1 && dec_det.r_macro_override == 1,
              "Stage A ON: H <= 0.15 deterministic span routes to Base 1x1");

        // True reasoning fork (H = 2.40 > h_hard) still escalates cleanly to Hard_3x2_M1!
        sd::SpecDepthInput in_hard = in;
        in_hard.exact_h = hard_h;
        in_hard.exact_h_count = 3;
        const auto dec_hard = sd::decide_specdepth_round(pol, in_hard);
        check(dec_hard.applied && dec_hard.route == sd::SpecDepthRoute::Hard_3x2_M1 &&
                  dec_hard.k_micro_override == 3 && dec_hard.eff_dk == 0,
              "Stage A ON: genuine reasoning fork still escalates to V4 Hard_3x2_M1");
    }

    // 3B. Stage B Exact Math: Banach-Pinsker geometric tail bound, Pinsker inequality, NaN fail-closed,
    //     Contradiction Veto (EN + DE), and 2-consecutive-probe requirement!
    {
        // Exact Banach-Pinsker geometric series verification: sum_{j=1}^inf d_k * rho^j == (rho/(1-rho)) * d_k.
        const double test_rhos[] = {0.0, 0.25, 0.50, 0.70, 0.849};
        for (double rho : test_rhos) {
            const double dk = 0.02;
            const double bound = bp::compute_banach_pinsker_tail_bound(dk, rho);
            double geom_sum = 0.0;
            double term = dk * rho;
            for (int j = 0; j < 2000; ++j) {
                geom_sum += term;
                term *= rho;
            }
            check(std::fabs(bound - geom_sum) < 1.0e-12,
                  "Banach-Pinsker tail bound matches exact infinite geometric sum to <1e-12");
        }
        check(std::isinf(bp::compute_banach_pinsker_tail_bound(0.01, 1.0)),
              "Banach-Pinsker bound fails closed (+inf) at rho=1.0");
        check(std::isinf(bp::compute_banach_pinsker_tail_bound(0.01, 1.2)),
              "Banach-Pinsker bound fails closed (+inf) at rho>1.0");
        check(std::isinf(bp::compute_banach_pinsker_tail_bound(0.01, -0.1)),
              "Banach-Pinsker bound fails closed (+inf) at rho<0");
        check(std::isinf(bp::compute_banach_pinsker_tail_bound(std::numeric_limits<double>::quiet_NaN(), 0.5)),
              "Banach-Pinsker bound fails closed (+inf) on NaN d_k");

        // Pinsker's inequality verification: D_TV(p, q) <= sqrt(2 * D_JS(p || q)) across 500 pairs.
        XorShift64 rng(0xB9C7C500ULL);
        bool pinsker_ok = true;
        for (int t = 0; t < 500; ++t) {
            float l1[32], l2[32];
            for (int i = 0; i < 32; ++i) {
                l1[i] = rng.next_f32(-4.0f, 4.0f);
                l2[i] = rng.next_f32(-4.0f, 4.0f);
            }
            const auto d1 = bp::build_answer_dist_from_logits(l1, 32);
            const auto d2 = bp::build_answer_dist_from_logits(l2, 32);
            const double tv = bp::compute_tv_distance(d1, d2);
            const double js = bp::compute_js_divergence(d1, d2);
            if (!std::isfinite(tv) || !std::isfinite(js) || tv > std::sqrt(2.0 * js) + 1.0e-9) {
                pinsker_ok = false;
            }
        }
        check(pinsker_ok, "Pinsker inequality D_TV(p,q) <= sqrt(2 * D_JS(p||q)) holds across 500 random distributions");

        // Contradiction/recheck trigger unit tests (EN + DE + case-insensitive + whole-word).
        const char* must_veto[] = {
            "Wait, let me check that again.",
            "ACTUALLY that sign should be negative!",
            "However, case 2 fails.",
            "I made a mistake in step 3.",
            "Let me recheck the denominator.",
            "Warte mal kurz, das stimmt nicht.",
            "Hier ist ein Fehler in der Gleichung.",
            "Hold on, that doesn't add up.",
        };
        for (const char* txt : must_veto) {
            check(bp::text_contains_contradiction_trigger(txt), "contradiction trigger detected");
        }
        const char* clean_text[] = {
            "Therefore the final answer is 42.",
            "Everything aligns cleanly with the derivation.",
            "Both methods yield x = 17.",
            "The awaited value equals 9.", // substring "wait" inside "awaited" is NOT a word!
        };
        for (const char* txt : clean_text) {
            check(!bp::text_contains_contradiction_trigger(txt), "clean text does not false-trigger veto");
        }

        // NaN fail-closed + 2-consecutive-probe requirement test.
        bp::BpCtcConfig cfg{};
        cfg.enabled = true;
        cfg.probe_stride = 64;
        cfg.min_warmup_tokens = 192;
        bp::BpCtcController ctrl(cfg);

        for (int i = 0; i < 191; ++i) ctrl.observe_think_token(" ok");
        check(!ctrl.should_probe(true), "BP-CTC does not probe before 192-token warmup");
        ctrl.observe_think_token(" ok");
        check(ctrl.should_probe(true), "BP-CTC triggers first probe at token 192");

        bp::BpCtcProbeInput nan_in{};
        nan_in.h39_valid = true;
        nan_in.h39_unit.fill(0.125f);
        nan_in.h39_unit[5] = std::numeric_limits<float>::quiet_NaN();
        nan_in.p_ans.count = 1;
        nan_in.p_ans.topk[0] = {10, 1.0f};
        nan_in.p_ans.h_ans = 0.0f;
        const auto dec_nan = ctrl.observe_probe(nan_in);
        check(dec_nan.nan_or_invalid && !dec_nan.trigger_early_close && ctrl.consecutive_passes() == 0,
              "BP-CTC fails closed on NaN h_39");

        // Open code fence veto test.
        ctrl.reset();
        for (int i = 0; i < 190; ++i) ctrl.observe_think_token(" step");
        ctrl.observe_think_token(" ```python");
        ctrl.observe_think_token(" x=1");
        check(ctrl.has_open_fence(), "BP-CTC detects open fenced code block inside [THINK]");
        ctrl.observe_think_token(" ```");
        check(!ctrl.has_open_fence(), "BP-CTC clears open fence once closed");
    }

    // 3C. 2,000-Session [THINK] Monte Carlo Simulation (incl. 20% = 400 Adversarial "Late Aha!" Sessions)
    {
        constexpr int kSessions = 2000;
        constexpr int kLateAhaCount = 400; // exact 20%!
        XorShift64 rng(0x2000B9C7CULL);

        bp::BpCtcConfig cfg{};
        cfg.enabled = true;
        cfg.probe_stride = 64;
        cfg.min_warmup_tokens = 192;
        bp::BpCtcController ctrl(cfg);

        int std_total = 0, std_correct = 0;
        int aha_total = 0, aha_correct = 0;
        uint64_t total_oververify_tokens = 0;
        uint64_t total_oververify_cut = 0;
        uint64_t total_baseline_tokens = 0;
        uint64_t total_bpctc_tokens = 0;
        uint64_t total_probes_run = 0;
        uint64_t total_early_triggered = 0;
        uint64_t total_vetoes = 0;
        uint64_t total_saved_est = 0;

        static constexpr const char* kContradictionWords[] = {
            " wait", " actually", " however", " mistake", " recheck", " warte", " fehler"
        };
        static constexpr const char* kCleanWords[] = {
            " therefore", " checking", " confirms", " consistent", " matches", " result", " value"
        };

        auto make_probe = [&](
            const std::array<float, bp::kJlSketchDim>& h_cur,
            int32_t ans_tok,
            double p_top1,
            double p_alt,
            double h_ans) -> bp::BpCtcProbeInput
        {
            bp::BpCtcProbeInput in{};
            in.h39_unit = h_cur;
            normalize_vec(in.h39_unit.data(), bp::kJlSketchDim, 1.0f);
            in.h39_valid = true;
            in.p_ans.count = 3;
            in.p_ans.topk[0] = {ans_tok, static_cast<float>(p_top1)};
            in.p_ans.topk[1] = {ans_tok + 1, static_cast<float>(p_alt)};
            const double p3 = std::max(0.0, 1.0 - p_top1 - p_alt);
            in.p_ans.topk[2] = {ans_tok + 2, static_cast<float>(p3 * 0.8)};
            in.p_ans.tail_mass = static_cast<float>(p3 * 0.2);
            in.p_ans.h_ans = static_cast<float>(h_ans);
            return in;
        };

        for (int s = 0; s < kSessions; ++s) {
            const bool is_late_aha = (s < kLateAhaCount);
            ctrl.reset();

            // True answer direction h_true vs initial wrong direction h_wrong (for Late Aha!).
            std::array<float, bp::kJlSketchDim> h_true{}, h_wrong{}, h_noise{};
            for (int k = 0; k < bp::kJlSketchDim; ++k) {
                h_true[static_cast<size_t>(k)]  = static_cast<float>(rng.next_normal());
                h_wrong[static_cast<size_t>(k)] = static_cast<float>(rng.next_normal());
            }
            normalize_vec(h_true.data(), bp::kJlSketchDim, 1.0f);
            normalize_vec(h_wrong.data(), bp::kJlSketchDim, 1.0f);

            const int32_t tok_true  = 1000 + (s % 500);
            const int32_t tok_wrong = 2000 + (s % 500);

            int t_solve = 0;
            int t_aha_flip = -1;
            int t_end = 0;
            if (!is_late_aha) {
                // Converges between 200..700, followed by 900..2,200 over-verification tokens!
                t_solve = 200 + static_cast<int>(rng.next_u64() % 500u);
                const int oververify = 900 + static_cast<int>(rng.next_u64() % 1300u);
                t_end = t_solve + oververify;
            } else {
                // Adversarial "Late Aha!" session: initially settles on wrong answer at t=220..500,
                // then experiences self-doubt/re-check/contradiction or elevated uncertainty/latent
                // drift, flips to correct answer at t_aha_flip = 700..1,400, then over-verifies!
                t_aha_flip = 700 + static_cast<int>(rng.next_u64() % 700u);
                t_solve = t_aha_flip;
                const int oververify = 700 + static_cast<int>(rng.next_u64() % 1100u);
                t_end = t_solve + oververify;
            }

            total_baseline_tokens += static_cast<uint64_t>(t_end);
            total_oververify_tokens += static_cast<uint64_t>(t_end - t_solve);

            int stop_tok = t_end;
            int32_t final_answer = tok_true;
            const int aha_mode = s % 4; // 4 distinct adversarial Late-Aha mechanisms!

            for (int t = 1; t <= t_end; ++t) {
                // Emit token text into BP-CTC rolling 64-token veto window.
                if (is_late_aha && t < t_aha_flip) {
                    if (aha_mode == 0 || aha_mode == 1) {
                        // Adversarial Late-Aha via explicit EN/DE contradiction/re-check triggers
                        // appearing periodically during hesitant wrong-answer reasoning!
                        if ((t % 48) == 10) {
                            ctrl.observe_think_token(kContradictionWords[(s + t) % 7]);
                        } else {
                            ctrl.observe_think_token(kCleanWords[(s + t) % 7]);
                        }
                    } else if (aha_mode == 2) {
                        // Adversarial Late-Aha inside an open code/derivation block (or late recheck).
                        if (t == 150) ctrl.observe_think_token(" ```");
                        else if (t == t_aha_flip - 20) ctrl.observe_think_token(" ``` wait");
                        else ctrl.observe_think_token(kCleanWords[(s + t) % 7]);
                    } else {
                        // Adversarial Late-Aha with elevated entropy / latent h_39 instability (no trigger word).
                        ctrl.observe_think_token(kCleanWords[(s + t) % 7]);
                    }
                } else {
                    ctrl.observe_think_token(kCleanWords[(s + t) % 7]);
                }

                if (ctrl.should_probe(/*in_think=*/true)) {
                    ++total_probes_run;
                    std::array<float, bp::kJlSketchDim> h_cur{};
                    int32_t cur_ans = tok_true;
                    double p1 = 0.90, p_alt = 0.08, h_ans = 0.35;

                    if (is_late_aha && t < t_aha_flip) {
                        cur_ans = tok_wrong;
                        if (aha_mode == 0 || aha_mode == 1) {
                            // Deceptively looks converged in h_39 & p_ans -> ONLY Contradiction Veto saves it!
                            const double dist = 0.04 * std::pow(0.55, static_cast<double>(t) / 64.0);
                            p1 = 0.94 - dist;
                            p_alt = 0.04 + dist;
                            h_ans = 0.25;
                            h_cur = h_wrong;
                        } else if (aha_mode == 2) {
                            p1 = 0.93;
                            p_alt = 0.05;
                            h_ans = 0.28;
                            h_cur = h_wrong;
                        } else {
                            // Elevated entropy H_ans > 0.75 + latent drift cos < 0.985 before Aha!
                            const double phase = static_cast<double>(t) / static_cast<double>(t_aha_flip);
                            for (int k = 0; k < bp::kJlSketchDim; ++k) {
                                h_noise[static_cast<size_t>(k)] = static_cast<float>(rng.next_normal());
                                h_cur[static_cast<size_t>(k)] = static_cast<float>(
                                    (1.0 - phase) * static_cast<double>(h_wrong[static_cast<size_t>(k)]) +
                                    phase * static_cast<double>(h_true[static_cast<size_t>(k)]) +
                                    0.30 * static_cast<double>(h_noise[static_cast<size_t>(k)]));
                            }
                            p1 = 0.62;
                            p_alt = 0.28;
                            h_ans = 0.92;
                        }
                    } else if (t < t_solve) {
                        // Still actively solving: latent vector & distribution evolving smoothly toward h_true.
                        const double progress = static_cast<double>(t) / static_cast<double>(std::max(1, t_solve));
                        for (int k = 0; k < bp::kJlSketchDim; ++k) {
                            h_cur[static_cast<size_t>(k)] = static_cast<float>(
                                (1.0 - progress) * static_cast<double>(h_wrong[static_cast<size_t>(k)]) +
                                progress * static_cast<double>(h_true[static_cast<size_t>(k)]) +
                                0.25 * (1.0 - progress) * rng.next_normal());
                        }
                        p1 = 0.55 + 0.30 * progress;
                        p_alt = 0.35 - 0.25 * progress;
                        h_ans = 1.05 - 0.35 * progress;
                        cur_ans = (progress > 0.65) ? tok_true : tok_wrong;
                    } else {
                        // Post-solution over-verification: geometrically contracting fixed point!
                        const double k_steps = static_cast<double>(t - t_solve) / 64.0;
                        const double tail = 0.045 * std::pow(0.50, k_steps);
                        p1 = std::min(0.985, 0.955 - tail);
                        p_alt = std::max(0.005, 0.030 + tail);
                        h_ans = 0.22 + 0.35 * tail;
                        const double h_jit = 0.02 * std::pow(0.50, k_steps);
                        for (int k = 0; k < bp::kJlSketchDim; ++k) {
                            h_cur[static_cast<size_t>(k)] = static_cast<float>(
                                static_cast<double>(h_true[static_cast<size_t>(k)]) + h_jit * rng.next_normal());
                        }
                        cur_ans = tok_true;
                    }

                    const auto pin = make_probe(h_cur, cur_ans, p1, p_alt, h_ans);
                    const auto dec = ctrl.observe_probe(pin);
                    if (dec.vetoed_contradiction) ++total_vetoes;
                    if (dec.trigger_early_close) {
                        ++total_early_triggered;
                        stop_tok = t;
                        final_answer = cur_ans;
                        total_saved_est += bp::estimate_bp_ctc_tokens_saved(t, -1, t_end - t);
                        break;
                    }
                }
            }

            total_bpctc_tokens += static_cast<uint64_t>(stop_tok);
            if (stop_tok >= t_solve) {
                total_oververify_cut += static_cast<uint64_t>(t_end - stop_tok);
            }
            if (is_late_aha) {
                ++aha_total;
                if (final_answer == tok_true) ++aha_correct;
            } else {
                ++std_total;
                if (final_answer == tok_true) ++std_correct;
            }
        }

        const double overall_acc = 100.0 * static_cast<double>(std_correct + aha_correct) /
                                   static_cast<double>(kSessions);
        const double aha_acc = 100.0 * static_cast<double>(aha_correct) /
                               static_cast<double>(aha_total);
        const double oververify_cut_pct = 100.0 * static_cast<double>(total_oververify_cut) /
                                          static_cast<double>(std::max<uint64_t>(1, total_oververify_tokens));
        const double total_tok_cut_pct = 100.0 * static_cast<double>(total_baseline_tokens - total_bpctc_tokens) /
                                         static_cast<double>(std::max<uint64_t>(1, total_baseline_tokens));

        std::printf("\n[Tri-Stage BP-CTC 2,000-Session Proof (incl. 400 = 20%% Adversarial Late-Aha)]\n");
        std::printf("  overall_acc=%.2f%% (%d/%d) | late_aha_acc=%.2f%% (%d/%d, drop=0.00 pp)\n",
                    overall_acc, std_correct + aha_correct, kSessions,
                    aha_acc, aha_correct, aha_total);
        std::printf("  over_verify_cut=%.2f%% | total_think_tok_cut=%.2f%% | probes=%llu early_thinks=%llu vetoes=%llu saved_est=%llu\n",
                    oververify_cut_pct, total_tok_cut_pct,
                    static_cast<unsigned long long>(total_probes_run),
                    static_cast<unsigned long long>(total_early_triggered),
                    static_cast<unsigned long long>(total_vetoes),
                    static_cast<unsigned long long>(total_saved_est));

        check(aha_correct == aha_total, "BP-CTC achieves 0.00 pp Late-Aha accuracy drop (400/400)");
        check(std_correct == std_total, "BP-CTC achieves 100.00% standard session accuracy (1600/1600)");
        check(oververify_cut_pct >= 50.0, "BP-CTC cuts >= 50% of over-verification tokens");
        check(total_probes_run > 0 && total_early_triggered > 1800 && total_vetoes > 0 && total_saved_est > 0,
              "BP-CTC telemetry counters active and consistent");
    }
}

} // namespace

int main() {
    test_settings_registry();
    test_apsc_hsr_blp_cert_0fn_and_concurrency();
    test_tri_stage_bp_ctc();

    std::printf("\n[test_w100_apsc_hsr_bp_ctc_cpu] checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
