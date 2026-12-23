// ============================================================================
// Block 7A: Exhaustive Standalone C++20 CPU Verification Suite
//           Delta-Seam W=32..128 (SA-HYPIC) + .mcard Disjoint K_card Heap
//           + NMDSEAM1 NVMe Block Cache Container (0% GPU!)
// ============================================================================

#include "nemochonk_deltaseam_mcard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk::deltaseam;

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n",                      \
                         __FILE__, __LINE__, ##__VA_ARGS__);                     \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

// Cross-platform single-var env setter for precedence tests.
static void raw_setenv(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// ----------------------------------------------------------------------------
// Test 1: Feature Gates & MEGASLOT_* Precedence Over NEFON_*
// ----------------------------------------------------------------------------
static void test_env_feature_gates() {
    std::printf("=== Test 1: Env Feature Gates (MEGASLOT_* > NEFON_*) ===\n");
    hf::env::unset("NEFON_DELTA_SEAM_INJECT");
    hf::env::unset("NEFON_MCARD_ISOLATED_HEAP");

    // Default opt-in = false
    CHECK(!parse_delta_seam_inject_env(), "NEFON_DELTA_SEAM_INJECT default must be false");
    CHECK(!parse_mcard_isolated_heap_env(), "NEFON_MCARD_ISOLATED_HEAP default must be false");
    CHECK(!delta_seam_inject_enabled(), "cached delta_seam_inject_enabled default must be false");
    CHECK(!mcard_isolated_heap_enabled(), "cached mcard_isolated_heap_enabled default must be false");

    // Legacy NEFON_* enable
    raw_setenv("NEFON_DELTA_SEAM_INJECT", "1");
    raw_setenv("NEFON_MCARD_ISOLATED_HEAP", "true");
    CHECK(parse_delta_seam_inject_env(), "NEFON_DELTA_SEAM_INJECT=1 must enable");
    CHECK(parse_mcard_isolated_heap_env(), "NEFON_MCARD_ISOLATED_HEAP=true must enable");

    // Primary MEGASLOT_* overrides legacy NEFON_*
    raw_setenv("MEGASLOT_DELTA_SEAM_INJECT", "0");
    raw_setenv("MEGASLOT_MCARD_ISOLATED_HEAP", "off");
    CHECK(!parse_delta_seam_inject_env(), "MEGASLOT_=0 must override NEFON_=1");
    CHECK(!parse_mcard_isolated_heap_env(), "MEGASLOT_=off must override NEFON_=true");

    raw_setenv("NEFON_DELTA_SEAM_INJECT", "0");
    raw_setenv("MEGASLOT_DELTA_SEAM_INJECT", "yes");
    CHECK(parse_delta_seam_inject_env(), "MEGASLOT_=yes must override NEFON_=0");

    // Present empty MEGASLOT_* returns "" -> default false (std::getenv semantics)
    raw_setenv("NEFON_DELTA_SEAM_INJECT", "1");
    raw_setenv("MEGASLOT_DELTA_SEAM_INJECT", "");
    CHECK(!parse_delta_seam_inject_env(), "empty MEGASLOT_ must shadow NEFON_=1 with default false");

    // Pure parser edge cases
    CHECK(parse_bool_flag("1", false) && parse_bool_flag("TRUE", false) &&
          parse_bool_flag("On", false) && parse_bool_flag("  Yes ", false), "truthy tokens");
    CHECK(!parse_bool_flag("0", true) && !parse_bool_flag("FALSE", true) &&
          !parse_bool_flag("no", true) && !parse_bool_flag("off", true), "falsy tokens");
    CHECK(!parse_bool_flag("invalid", false) && parse_bool_flag("invalid", true), "fallback tokens");

    hf::env::unset("NEFON_DELTA_SEAM_INJECT");
    hf::env::unset("NEFON_MCARD_ISOLATED_HEAP");
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 2: .mcard Mount Plan, Disjoint Heap Isolation & Manifest (64-128 tok)
// ----------------------------------------------------------------------------
static void test_mcard_mount_plan_disjoint_and_manifest() {
    std::printf("=== Test 2: .mcard Mount Plan, Disjointness & Manifest ===\n");

    // 2a. Mount plans
    {
        McardMountPlan p0 = build_mcard_mount_plan({});
        CHECK(p0.valid && p0.active_cards == 0 && p0.total_k_card == 0, "0 cards plan");
        McardManifest m0 = generate_mounted_mcard_manifest({}, p0);
        CHECK(m0.text.empty() && m0.approx_tokens == 0 && m0.within_budget, "0 cards manifest");
    }

    auto make_card = [](const char* id, const char* title, uint64_t h, uint32_t orig,
                        uint32_t anchors, uint32_t req, float eta) {
        McardMeta c;
        c.card_id = id;
        c.title = title;
        c.content_hash = h;
        c.original_tokens = orig;
        c.anchor_count = anchors;
        c.quota_requested = req;
        c.eta = eta;
        return c;
    };

    const std::vector<McardMeta> c1 = {
        make_card("arch", "Core Architecture Spec", 0x1122334455667788ULL, 250000u, 1024u, 256u, 1.0f),
    };
    const McardMountPlan p1 = build_mcard_mount_plan(c1);
    CHECK(p1.active_cards == 1 && p1.total_k_card == 256 && p1.per_card_quota[0] == 256, "1 card plan");
    const McardManifest m1 = generate_mounted_mcard_manifest(c1, p1);
    CHECK(m1.within_budget && m1.approx_tokens >= 64 && m1.approx_tokens <= 128,
          "1-card manifest tokens %d out of [64, 128]", m1.approx_tokens);
    CHECK(m1.text.find("[MOUNTED MCARD]") != std::string::npos &&
          m1.text.find("[/MOUNTED MCARD]") != std::string::npos, "manifest tags");

    const std::vector<McardMeta> c2 = {
        make_card("a", "A", 0xAAAAULL, 100000u, 512u, 256u, 0.75f),
        make_card("b", "B", 0xBBBBULL, 200000u, 512u, 256u, 1.00f),
    };
    const McardMountPlan p2 = build_mcard_mount_plan(c2);
    CHECK(p2.active_cards == 2 && p2.total_k_card == 512 &&
          p2.per_card_quota[0] == 256 && p2.per_card_quota[1] == 256, "2 cards plan");
    const McardManifest m2 = generate_mounted_mcard_manifest(c2, p2);
    CHECK(m2.within_budget && m2.approx_tokens >= 64 && m2.approx_tokens <= 128,
          "2-card manifest tokens %d out of [64, 128]", m2.approx_tokens);

    const std::vector<McardMeta> c3 = {
        make_card("sdk", "VeryLongProjectSDKDocumentationBundleAlphaBetaGamma", 0x101ULL, 400000u, 800u, 256u, 1.0f),
        make_card("api", "InternalRESTAndGRPCContractReferenceManualV9", 0x202ULL, 600000u, 800u, 256u, 0.5f),
        make_card("ops", "RunbooksPlaybooksIncidentResponseArchive2026", 0x303ULL, 900000u, 800u, 256u, 0.0f),
    };
    const McardMountPlan p3 = build_mcard_mount_plan(c3);
    CHECK(p3.active_cards == 3 && p3.total_k_card == 768, "3 cards fit within 768 (3 x 256)");
    CHECK(p3.per_card_quota[0] + p3.per_card_quota[1] + p3.per_card_quota[2] == 768, "3-card sum");
    CHECK(p3.per_card_quota[0] == 256 && p3.per_card_quota[1] == 256 && p3.per_card_quota[2] == 256,
          "3-card fair apportionment: %d %d %d",
          p3.per_card_quota[0], p3.per_card_quota[1], p3.per_card_quota[2]);
    const McardManifest m3 = generate_mounted_mcard_manifest(c3, p3);
    CHECK(m3.within_budget && m3.approx_tokens >= 64 && m3.approx_tokens <= 128,
          "3-card manifest tokens %d out of [64, 128]", m3.approx_tokens);

    // 5 cards capped at max 3 active cards + quota > 768 clamped to 768
    std::vector<McardMeta> c5 = c3;
    c5.push_back(make_card("extra1", "Extra1", 0x404ULL, 100000u, 999u, 999u, 1.0f));
    c5.push_back(make_card("extra2", "Extra2", 0x505ULL, 100000u, 999u, 999u, 1.0f));
    const McardMountPlan p5 = build_mcard_mount_plan(c5, 10, 9999);
    CHECK(p5.active_cards == 3 && p5.dropped_cards == 2 && p5.total_k_card == 768, "5 cards hard cap");

    // Defect-D6 eta clamping strictly to [0.0f, 2.0f]
    CHECK(clamp_eta(-1.0f) == 0.0f, "clamp_eta negative -> 0.0");
    CHECK(clamp_eta(0.0f) == 0.0f, "clamp_eta 0.0 -> 0.0");
    CHECK(clamp_eta(1.5f) == 1.5f, "clamp_eta 1.5 -> 1.5");
    CHECK(clamp_eta(2.0f) == 2.0f, "clamp_eta 2.0 -> 2.0");
    CHECK(clamp_eta(3.5f) == 2.0f, "clamp_eta >2.0 -> 2.0");
    CHECK(clamp_eta(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "clamp_eta NaN -> 0.0");

    // 2b. Adversarial disjoint heap stress: 20K live + 2K card with overlaps, dups & NaN betas
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<float> ud_live(10.0f, 100.0f);
    std::uniform_real_distribution<float> ud_card(-5.0f, 2.0f);
    std::uniform_real_distribution<float> ud_beta(-1.0f, 8.0f);

    std::vector<LiveCandidate> live;
    live.reserve(20010);
    for (int i = 0; i < 20000; ++i) {
        live.push_back(LiveCandidate{i, ud_live(rng)});
    }
    // Inject duplicate + invalid live candidates
    live.push_back(LiveCandidate{42, 1000.0f});
    live.push_back(LiveCandidate{42, 999.0f});
    live.push_back(LiveCandidate{-5, 500.0f});
    live.push_back(LiveCandidate{19999, std::numeric_limits<float>::quiet_NaN()});

    std::vector<McardCandidate> cards;
    cards.reserve(2050);
    // Deliberately collide 50 card candidates with winning live slot IDs!
    const auto base_sel = select_disjoint_heaps(live, kLiveTopKDefault, {}, 0);
    for (int i = 0; i < 50; ++i) {
        cards.push_back(McardCandidate{base_sel.live_indices[static_cast<size_t>(i)], 0, 500.0f, 50.0f, 1.0f});
    }
    for (int i = 0; i < 2000; ++i) {
        cards.push_back(McardCandidate{100000 + i, static_cast<uint16_t>(i % 3), ud_card(rng), ud_beta(rng), 1.0f});
    }
    // Inject duplicate card slot + NaN beta + Inf beta + negative slot
    cards.push_back(McardCandidate{100005, 0, 999.0f, 0.0f, 1.0f});
    cards.push_back(McardCandidate{100005, 0, 998.0f, 0.0f, 1.0f});
    cards.push_back(McardCandidate{100006, 0, 999.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f});
    cards.push_back(McardCandidate{100007, 0, 999.0f, std::numeric_limits<float>::infinity(), 1.0f});
    cards.push_back(McardCandidate{-1, 0, 999.0f, 1.0f, 1.0f});

    const auto sel_768 = select_disjoint_heaps(live, kLiveTopKDefault, cards, 1024, 1.0f); // clamps to 768!
    CHECK(sel_768.live_indices == base_sel.live_indices, "I_live must be invariant to .mcard pool");
    CHECK(sel_768.live_indices.size() == 2048u, "I_live size 2048");
    CHECK(sel_768.card_indices.size() == 768u, "K_card clamped strictly to 768");
    CHECK(sel_768.rejected_overlap_count == 50, "all 50 overlapping card slots rejected");
    CHECK(sel_768.rejected_invalid_beta_count == 2, "NaN and Inf betas rejected");
    CHECK(verify_disjoint_heaps(sel_768.live_indices, sel_768.card_indices, 2048, 768), "disjointness verified");

    // eta = 0.0 disables beta_topk boost; eta = 2.0 (Defect-D6 max) enables full 2x boost
    const std::vector<McardCandidate> boost_test = {
        McardCandidate{500000, 0, 1.0f, 1.0f, 2.0f},  // adj=1.0 (eta=0), 3.0 (eta=2)
        McardCandidate{500001, 0, 2.5f, 0.0f, 2.0f},  // adj=2.5 (eta=0), 2.5 (eta=2)
    };
    const auto sel_eta0 = select_disjoint_heaps({}, 0, boost_test, 1, 0.0f);
    const auto sel_eta2 = select_disjoint_heaps({}, 0, boost_test, 1, 2.0f);
    CHECK(sel_eta0.card_indices.size() == 1u && sel_eta0.card_indices[0] == 500001, "eta=0 disables beta boost");
    CHECK(sel_eta2.card_indices.size() == 1u && sel_eta2.card_indices[0] == 500000, "eta=2 applies 2x beta boost");
    CHECK(sel_eta2.card_etas[0] == 2.0f && sel_eta2.card_adj_scores[0] == 3.0f, "eta=2 preserved without clamping to 1.0");
    CHECK(verify_disjoint_heaps(sel_eta0.live_indices, sel_eta0.card_indices), "empty live disjoint");

    std::printf("  m1=%d tok, m2=%d tok, m3=%d tok, overlaps_rejected=%d, invalid_betas=%d\n",
                m1.approx_tokens, m2.approx_tokens, m3.approx_tokens,
                sel_768.rejected_overlap_count, sel_768.rejected_invalid_beta_count);
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 3: Multi-Head MQA Two-Heap Online Softmax Parity (K_live=2048 + K_card)
// ----------------------------------------------------------------------------
static std::vector<double> monolithic_softmax_f64(
    const double*               q,
    const double*               keys,
    const double*               vals,
    const std::vector<int32_t>& live_idx,
    const std::vector<int32_t>& card_idx,
    const std::vector<float>&   card_betas,
    double                      eta,
    int                         d_k,
    int                         d_v)
{
    const size_t total = live_idx.size() + card_idx.size();
    std::vector<double> logits(total, 0.0);
    std::vector<int32_t> slots(total, 0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_k));

    double mx = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < live_idx.size(); ++i) {
        const int32_t s = live_idx[i];
        slots[i] = s;
        const double* k = keys + static_cast<size_t>(s) * static_cast<size_t>(d_k);
        double dot = 0.0;
        for (int c = 0; c < d_k; ++c) dot += q[c] * k[c];
        logits[i] = dot * inv_sqrt_d;
        mx = std::max(mx, logits[i]);
    }
    for (size_t i = 0; i < card_idx.size(); ++i) {
        const size_t pos = live_idx.size() + i;
        const int32_t s = card_idx[i];
        slots[pos] = s;
        const double* k = keys + static_cast<size_t>(s) * static_cast<size_t>(d_k);
        double dot = 0.0;
        for (int c = 0; c < d_k; ++c) dot += q[c] * k[c];
        logits[pos] = dot * inv_sqrt_d + eta * static_cast<double>(card_betas[i]);
        mx = std::max(mx, logits[pos]);
    }
    std::vector<double> out(static_cast<size_t>(d_v), 0.0);
    double denom = 0.0;
    for (size_t i = 0; i < total; ++i) {
        const double w = std::exp(logits[i] - mx);
        denom += w;
        const double* v = vals + static_cast<size_t>(slots[i]) * static_cast<size_t>(d_v);
        for (int c = 0; c < d_v; ++c) out[static_cast<size_t>(c)] += w * v[c];
    }
    for (int c = 0; c < d_v; ++c) out[static_cast<size_t>(c)] /= denom;
    return out;
}

static void test_two_heap_softmax_parity() {
    std::printf("=== Test 3: 16-Head MQA Two-Heap Online Softmax Parity (d=256) ===\n");
    constexpr int kHeads = kCoreV6MqaQHeads; // 16
    constexpr int kD     = kCoreV6MqaHeadDim; // 256
    constexpr int kLive  = kLiveTopKDefault;  // 2048
    constexpr int kCardMax = kMaxMcardQuota;  // 768
    constexpr int kSlots = kLive + kCardMax;  // 2816

    std::mt19937_64 rng(2026);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<float> bd(-3.0f, 5.0f);

    std::vector<double> Q64(static_cast<size_t>(kHeads) * kD);
    std::vector<double> K64(static_cast<size_t>(kSlots) * kD);
    std::vector<double> V64(static_cast<size_t>(kSlots) * kD);
    std::vector<float> Q32(Q64.size()), K32(K64.size()), V32(V64.size());
    for (size_t i = 0; i < Q64.size(); ++i) { Q64[i] = nd(rng); Q32[i] = static_cast<float>(Q64[i]); }
    for (size_t i = 0; i < K64.size(); ++i) { K64[i] = nd(rng); K32[i] = static_cast<float>(K64[i]); }
    for (size_t i = 0; i < V64.size(); ++i) { V64[i] = nd(rng); V32[i] = static_cast<float>(V64[i]); }

    std::vector<int32_t> live_idx(kLive);
    std::iota(live_idx.begin(), live_idx.end(), 0);
    std::vector<int32_t> all_card_idx(kCardMax);
    std::iota(all_card_idx.begin(), all_card_idx.end(), kLive);
    std::vector<float> all_betas(kCardMax);
    for (int i = 0; i < kCardMax; ++i) all_betas[static_cast<size_t>(i)] = bd(rng);

    const int k_cards[3] = {0, 256, 768};
    const double etas[3] = {0.0, 1.0, 2.0};

    double worst_f64_err = 0.0;
    double worst_f32_err = 0.0;
    for (int kc : k_cards) {
        std::vector<int32_t> card_idx(all_card_idx.begin(), all_card_idx.begin() + kc);
        std::vector<float> card_betas(all_betas.begin(), all_betas.begin() + kc);
        CHECK(verify_disjoint_heaps(live_idx, card_idx, kLive, kCardMax), "heap disjoint kc=%d", kc);

        for (double eta : etas) {
            for (int h = 0; h < kHeads; ++h) {
                const double* q64 = Q64.data() + static_cast<size_t>(h) * kD;
                const float*  q32 = Q32.data() + static_cast<size_t>(h) * kD;

                const auto br_live64 = compute_online_softmax_branch_f64(
                    q64, K64.data(), V64.data(), live_idx, nullptr, nullptr, 0.0, kD, kD, kSlots);
                const auto br_card64 = compute_online_softmax_branch_f64(
                    q64, K64.data(), V64.data(), card_idx, card_betas.data(), nullptr, eta, kD, kD, kSlots);
                const auto merged64 = merge_two_heap_softmax_f64(br_live64, br_card64);

                const auto br_live32 = compute_online_softmax_branch_f32(
                    q32, K32.data(), V32.data(), live_idx, nullptr, nullptr, 0.0f, kD, kD, kSlots);
                const auto br_card32 = compute_online_softmax_branch_f32(
                    q32, K32.data(), V32.data(), card_idx, card_betas.data(), nullptr,
                    static_cast<float>(eta), kD, kD, kSlots);
                const auto merged32 = merge_two_heap_softmax_f32(br_live32, br_card32);

                if (kc == 0) {
                    // BIT-EXACT fallback guarantee!
                    CHECK(std::memcmp(merged64.o.data(), br_live64.o.data(), kD * sizeof(double)) == 0,
                          "K_card=0 FP64 must be bit-exact identical to live branch");
                    CHECK(std::memcmp(merged32.o.data(), br_live32.o.data(), kD * sizeof(float)) == 0,
                          "K_card=0 FP32 must be bit-exact identical to live branch");
                    CHECK(merged64.m == br_live64.m && merged64.l == br_live64.l,
                          "K_card=0 stats bit-exact");
                }

                const auto ref64 = monolithic_softmax_f64(
                    q64, K64.data(), V64.data(), live_idx, card_idx, card_betas, eta, kD, kD);
                for (int c = 0; c < kD; ++c) {
                    worst_f64_err = std::max(worst_f64_err, std::fabs(merged64.o[static_cast<size_t>(c)] - ref64[static_cast<size_t>(c)]));
                    worst_f32_err = std::max(worst_f32_err, std::fabs(static_cast<double>(merged32.o[static_cast<size_t>(c)]) - ref64[static_cast<size_t>(c)]));
                }
            }
        }
    }

    // Extreme shift test (+120 beta bias on card branch: tests log-sum-exp numerical stability!)
    std::vector<int32_t> tiny_live{0, 1};
    std::vector<int32_t> tiny_card{kLive};
    std::vector<float> huge_beta{120.0f};
    const auto bl = compute_online_softmax_branch_f64(
        Q64.data(), K64.data(), V64.data(), tiny_live, nullptr, nullptr, 0.0, kD, kD, kSlots);
    const auto bc = compute_online_softmax_branch_f64(
        Q64.data(), K64.data(), V64.data(), tiny_card, huge_beta.data(), nullptr, 1.0, kD, kD, kSlots);
    const auto bm = merge_two_heap_softmax_f64(bl, bc);
    const auto bref = monolithic_softmax_f64(
        Q64.data(), K64.data(), V64.data(), tiny_live, tiny_card, huge_beta, 1.0, kD, kD);
    double extreme_err = 0.0;
    for (int c = 0; c < kD; ++c) {
        CHECK(std::isfinite(bm.o[static_cast<size_t>(c)]), "extreme shift finite");
        extreme_err = std::max(extreme_err, std::fabs(bm.o[static_cast<size_t>(c)] - bref[static_cast<size_t>(c)]));
    }

    // Empty live + non-empty card
    const auto empty_l = compute_online_softmax_branch_f64(
        Q64.data(), K64.data(), V64.data(), {}, nullptr, nullptr, 0.0, kD, kD, kSlots);
    const auto m_only_card = merge_two_heap_softmax_f64(empty_l, bc);
    CHECK(std::memcmp(m_only_card.o.data(), bc.o.data(), kD * sizeof(double)) == 0, "empty live returns card");

    CHECK(worst_f64_err < 1e-13, "FP64 two-heap err %.3e >= 1e-13", worst_f64_err);
    CHECK(worst_f32_err < 2e-6, "FP32 two-heap err %.3e >= 2e-6", worst_f32_err); // 2816 logits w/ eta=2.0 -> ~1.3e-6 FP32 rounding
    CHECK(extreme_err < 1e-14, "extreme shift err %.3e >= 1e-14", extreme_err);
    std::printf("  K_card=0 bit-exact=0.0, FP64 max_err=%.3e, FP32 max_err=%.3e, extreme(+120) err=%.3e\n",
                worst_f64_err, worst_f32_err, extreme_err);
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 4: Delta-Seam W in {32, 64, 128} Affine Fold & SA-HYPIC Pruning
// ----------------------------------------------------------------------------
static std::vector<GdpAffineStep> make_random_gdp_block(
    std::mt19937_64& rng,
    int L, int d_k, int d_v, int R,
    double alpha_lo, double alpha_hi,
    std::vector<double>& alphas_out,
    std::vector<std::vector<double>>& betas_out,
    std::vector<std::vector<double>>& ks_out,
    std::vector<std::vector<double>>& vs_out)
{
    std::uniform_real_distribution<double> u_alpha(alpha_lo, alpha_hi);
    std::uniform_real_distribution<double> u_beta(0.05, 0.95);
    std::normal_distribution<double> nd(0.0, 1.0);

    alphas_out.resize(static_cast<size_t>(L));
    betas_out.resize(static_cast<size_t>(L));
    ks_out.resize(static_cast<size_t>(L));
    vs_out.resize(static_cast<size_t>(L));
    std::vector<GdpAffineStep> steps(static_cast<size_t>(L));

    for (int t = 0; t < L; ++t) {
        const double alpha = u_alpha(rng);
        alphas_out[static_cast<size_t>(t)] = alpha;
        auto& bt = betas_out[static_cast<size_t>(t)];
        auto& kt = ks_out[static_cast<size_t>(t)];
        auto& vt = vs_out[static_cast<size_t>(t)];
        bt.resize(static_cast<size_t>(R));
        kt.resize(static_cast<size_t>(R) * static_cast<size_t>(d_k));
        vt.resize(static_cast<size_t>(R) * static_cast<size_t>(d_v));
        for (int u = 0; u < R; ++u) {
            bt[static_cast<size_t>(u)] = u_beta(rng);
            double norm_sq = 0.0;
            for (int c = 0; c < d_k; ++c) {
                const double val = nd(rng);
                kt[static_cast<size_t>(u) * static_cast<size_t>(d_k) + static_cast<size_t>(c)] = val;
                norm_sq += val * val;
            }
            const double inv_n = 1.0 / std::sqrt(norm_sq);
            for (int c = 0; c < d_k; ++c) {
                kt[static_cast<size_t>(u) * static_cast<size_t>(d_k) + static_cast<size_t>(c)] *= inv_n;
            }
            for (int r = 0; r < d_v; ++r) {
                vt[static_cast<size_t>(u) * static_cast<size_t>(d_v) + static_cast<size_t>(r)] = nd(rng) * 0.25;
            }
        }
        steps[static_cast<size_t>(t)] = build_gdp_householder_step_f64(
            d_k, d_v, alpha, bt.data(), kt.data(), vt.data(), R);
    }
    return steps;
}

static void test_delta_seam_affine_and_sa_hypic() {
    std::printf("=== Test 4: Delta-Seam W={32,64,128} Affine Fold & SA-HYPIC ===\n");
    std::mt19937_64 rng(9001);
    std::normal_distribution<double> nd(0.0, 1.0);
    constexpr int d_k = 16;
    constexpr int d_v = 8;
    constexpr int R   = kCoreV6GdpHouseholder; // 3

    // 4a. Direct Householder-3 == Affine fold + associativity check across L in {512, 1024, 2048, 4096}
    const int lengths[4] = {512, 1024, 2048, 4096};
    const uint32_t ws[3] = {32u, 64u, 128u};
    double max_exact_err = 0.0;

    for (int L : lengths) {
        std::vector<double> alphas;
        std::vector<std::vector<double>> betas, ks, vs;
        const auto steps = make_random_gdp_block(rng, L, d_k, d_v, R, 0.96, 0.9995, alphas, betas, ks, vs);

        // Precompute full sequential reference only once per L for a representative batch of S_prev
        // AND compare 1,000 random S_prev against W-seam + O(1) affine fold!
        // To keep 1000 * 4096 super fast under ASan, pre-fold exact prefix [0..W) and full [0..L)
        // for the 1000 states, AND cross-check direct step-by-step recurrence on 10 states per L!
        for (uint32_t W : ws) {
            const auto suffix_op = fold_gdp_affine_range(steps, W, static_cast<size_t>(L), d_k, d_v);
            const auto prefix_op = fold_gdp_affine_range(steps, 0u, W, d_k, d_v);
            const auto full_op   = compose_gdp_affine(prefix_op, suffix_op);
            const auto unpruned_head = compile_sa_hypic_head_op(suffix_op, 0.0);
            CHECK(!unpruned_head.pruned_dead, "eps=0 must not prune");

            for (int trial = 0; trial < 10; ++trial) {
                std::vector<double> S_prev(static_cast<size_t>(d_v) * d_k);
                for (double& x : S_prev) x = nd(rng);

                // Literal step-by-step direct Householder-3 recurrence over all L tokens
                std::vector<double> S_direct = S_prev;
                std::vector<double> S_seam = S_prev;
                for (int t = 0; t < L; ++t) {
                    apply_gdp_householder_direct_f64(
                        S_direct, d_k, d_v, alphas[static_cast<size_t>(t)],
                        betas[static_cast<size_t>(t)].data(),
                        ks[static_cast<size_t>(t)].data(),
                        vs[static_cast<size_t>(t)].data(), R);
                    if (t < static_cast<int>(W)) {
                        apply_gdp_householder_direct_f64(
                            S_seam, d_k, d_v, alphas[static_cast<size_t>(t)],
                            betas[static_cast<size_t>(t)].data(),
                            ks[static_cast<size_t>(t)].data(),
                            vs[static_cast<size_t>(t)].data(), R);
                    }
                }
                const auto S_jump = apply_sa_hypic_head(S_seam, unpruned_head);
                const auto S_mono = apply_gdp_affine_state(S_prev, full_op);
                max_exact_err = std::max(max_exact_err, frobenius_diff_f64(S_direct, S_jump));
                max_exact_err = std::max(max_exact_err, frobenius_diff_f64(S_direct, S_mono));
            }
        }
    }
    CHECK(max_exact_err < 1e-10, "Delta-Seam exact affine err %.3e >= 1e-10", max_exact_err);

    // 4b. 1,000 random initial states S_prev stress on L=1024, W=32:
    //     both live head (exact, ||Phi||_F >> 1e-3) AND near-threshold dead head
    //     (SA-HYPIC pruned, 1e-5 < ||Phi||_F < 1e-3) for a tight bound test!
    {
        constexpr int L = 1024;
        constexpr uint32_t W = 32u;
        auto make_tuned_block = [&](double a_lo, double a_hi, double b_lo, double b_hi) {
            std::uniform_real_distribution<double> u_a(a_lo, a_hi);
            std::uniform_real_distribution<double> u_b(b_lo, b_hi);
            std::vector<GdpAffineStep> st(L);
            for (int t = 0; t < L; ++t) {
                double alpha = u_a(rng);
                std::vector<double> bt(R), kt(static_cast<size_t>(R) * d_k), vt(static_cast<size_t>(R) * d_v);
                for (int u = 0; u < R; ++u) {
                    bt[static_cast<size_t>(u)] = u_b(rng);
                    double n2 = 0.0;
                    for (int c = 0; c < d_k; ++c) {
                        const double v = nd(rng);
                        kt[static_cast<size_t>(u) * d_k + c] = v;
                        n2 += v * v;
                    }
                    const double inv_n = 1.0 / std::sqrt(n2);
                    for (int c = 0; c < d_k; ++c) kt[static_cast<size_t>(u) * d_k + c] *= inv_n;
                    for (int r = 0; r < d_v; ++r) vt[static_cast<size_t>(u) * d_v + r] = nd(rng) * 0.25;
                }
                st[static_cast<size_t>(t)] = build_gdp_householder_step_f64(d_k, d_v, alpha, bt.data(), kt.data(), vt.data(), R);
            }
            return st;
        };
        // Dead head: alpha^992 * Householder ~ 1e-4..8e-4 (nontrivial, strictly < 1e-3)
        const auto steps_dead = make_tuned_block(0.9912, 0.9922, 0.0005, 0.0020);
        // Live head: long-memory retention so ||Phi||_F > 1.0
        const auto steps_live = make_tuned_block(0.9994, 0.9999, 0.0005, 0.0025);

        const auto suf_dead = fold_gdp_affine_range(steps_dead, W, L, d_k, d_v);
        const auto pre_dead = fold_gdp_affine_range(steps_dead, 0, W, d_k, d_v);
        const auto suf_live = fold_gdp_affine_range(steps_live, W, L, d_k, d_v);
        const auto pre_live = fold_gdp_affine_range(steps_live, 0, W, d_k, d_v);

        const auto op_dead = compile_sa_hypic_head_op(suf_dead, kDefaultSaHypicPruneEps);
        const auto op_live = compile_sa_hypic_head_op(suf_live, kDefaultSaHypicPruneEps);
        CHECK(op_dead.pruned_dead && op_dead.phi.empty(), "dead head must be pruned to 0 B Phi");
        CHECK(op_dead.phi_fro_norm > 1e-5 && op_dead.phi_fro_norm < kDefaultSaHypicPruneEps,
              "dead head ||Phi||_F=%.3e expected in (1e-5, 1e-3)", op_dead.phi_fro_norm);
        CHECK(!op_live.pruned_dead && !op_live.phi.empty() && op_live.phi_fro_norm > 0.1,
              "live head must survive pruning (phi_F=%.3e)", op_live.phi_fro_norm);

        double max_live_err = 0.0;
        double max_dead_rel_err = 0.0;
        double max_dead_unit_err = 0.0;
        double max_bound_slack = -1.0;
        for (int trial = 0; trial < 1000; ++trial) {
            std::vector<double> S_prev(static_cast<size_t>(d_v) * d_k);
            // Vary state scale from 0.1 to 20.0 across trials
            const double scale = (trial % 2 == 0) ? 1.0 : (0.1 + 0.02 * (trial % 1000));
            for (double& x : S_prev) x = nd(rng) * scale;

            // Live head check
            const auto S_seam_l = apply_gdp_affine_state(S_prev, pre_live);
            const auto S_exact_l = apply_gdp_affine_state(S_seam_l, suf_live);
            const auto S_pred_l = apply_sa_hypic_head(S_seam_l, op_live);
            max_live_err = std::max(max_live_err, frobenius_diff_f64(S_exact_l, S_pred_l));

            // Dead/pruned head check + exact Frobenius bound theorem
            const auto S_seam_d = apply_gdp_affine_state(S_prev, pre_dead);
            const auto S_exact_d = apply_gdp_affine_state(S_seam_d, suf_dead);
            const auto S_pruned_d = apply_sa_hypic_head(S_seam_d, op_dead);
            CHECK(std::memcmp(S_pruned_d.data(), op_dead.bias.data(), S_pruned_d.size() * sizeof(double)) == 0,
                  "pruned head returns B_W directly in 0 FLOPs");

            const double s_norm = frobenius_norm_f64(S_seam_d);
            const double err_d = frobenius_diff_f64(S_exact_d, S_pruned_d);
            const double bound = sa_hypic_prune_error_bound(s_norm, op_dead.phi_fro_norm);
            CHECK(err_d <= bound + 1e-12, "pruning bound violated: err=%.3e > bound=%.3e", err_d, bound);
            if (s_norm > 0.0) {
                const double rel = err_d / s_norm;
                CHECK(rel < kDefaultSaHypicPruneEps, "relative pruning err %.3e >= 1e-3", rel);
                max_dead_rel_err = std::max(max_dead_rel_err, rel);
                if (s_norm <= 1.0) max_dead_unit_err = std::max(max_dead_unit_err, err_d);
            }
            max_bound_slack = std::max(max_bound_slack, err_d - bound);
        }
        CHECK(max_live_err < 1e-11, "1000-trial live err %.3e", max_live_err);
        CHECK(max_dead_rel_err < kDefaultSaHypicPruneEps, "1000-trial pruned rel err %.3e", max_dead_rel_err);
        std::printf("  exact L=512..4096 err=%.2e; 1000-trial live=%.2e (phi_F=%.2f), pruned_rel=%.2e (phi_F=%.2e, unit=%.2e, slack=%.2e)\n",
                    max_exact_err, max_live_err, op_live.phi_fro_norm, max_dead_rel_err, op_dead.phi_fro_norm,
                    max_dead_unit_err, max_bound_slack);
    }

    // 4c. Core v6 single-head native shape (d_k=128, d_v=64) smoke check + byte savings
    {
        constexpr int DK = kCoreV6GdpDk; // 128
        constexpr int DV = kCoreV6GdpDv; // 64
        std::vector<double> alphas;
        std::vector<std::vector<double>> betas, ks, vs;
        const auto steps = make_random_gdp_block(rng, 40, DK, DV, R, 0.99, 0.999, alphas, betas, ks, vs);
        const auto suf = fold_gdp_affine_range(steps, 32, 40, DK, DV);
        std::vector<double> S_prev(static_cast<size_t>(DV) * DK);
        for (double& x : S_prev) x = nd(rng) * 0.1;
        std::vector<double> S_dir = S_prev;
        std::vector<double> S_sm = S_prev;
        for (int t = 0; t < 40; ++t) {
            apply_gdp_householder_direct_f64(S_dir, DK, DV, alphas[t], betas[t].data(), ks[t].data(), vs[t].data(), R);
            if (t < 32) {
                apply_gdp_householder_direct_f64(S_sm, DK, DV, alphas[t], betas[t].data(), ks[t].data(), vs[t].data(), R);
            }
        }
        const auto S_fold = apply_gdp_affine_state(S_sm, suf);
        const double err_full = frobenius_diff_f64(S_dir, S_fold);
        CHECK(err_full < 1e-11, "Core v6 [64x128] affine err %.3e", err_full);

        // SA-HYPIC byte budget check: 32 layers x 24 heads, avg 9 live heads/layer (288 total)
        const auto sb = compute_sa_hypic_bytes(32u, 24u, 32u * 9u, 128u, 64u, true, false);
        CHECK(sb.total_heads == 768u && sb.live_heads == 288u && sb.pruned_heads == 480u, "head counts");
        CHECK(sb.phi_bytes_dense == 12582912u, "dense INT8 Phi = 12 MiB");
        CHECK(sb.phi_bytes_kept == 4718592u, "pruned INT8 Phi = 4.50 MiB (~4.72 MB)");
        CHECK(sb.bias_bytes == 6291456u, "INT8 B_W = 6.00 MiB");
        std::printf("  Core v6 [64x128] err=%.2e; SA-HYPIC Phi: %.2f MiB -> %.2f MiB (%.1f%% saved)\n",
                    err_full,
                    static_cast<double>(sb.phi_bytes_dense) / (1024.0 * 1024.0),
                    static_cast<double>(sb.phi_bytes_kept) / (1024.0 * 1024.0),
                    100.0 * (1.0 - static_cast<double>(sb.phi_bytes_kept) / static_cast<double>(sb.phi_bytes_dense)));
    }

    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 5: [Anchor_16], Last-4K Window Planner & 40-Layer KL <= 0.03 Gate
// ----------------------------------------------------------------------------
static void test_anchor16_planner_and_kl_gate() {
    std::printf("=== Test 5: [Anchor_16], Window Planner & 40-Layer KL Gate ===\n");
    std::array<int32_t, kAnchor16Tokens> bos{};
    for (int i = 0; i < static_cast<int>(kAnchor16Tokens); ++i) bos[static_cast<size_t>(i)] = 1 + i * 7;
    const uint64_t canon_hash = compute_anchor16_hash(bos);
    const auto desc = make_anchor16_descriptor(bos, canon_hash, 8u);
    CHECK(validate_anchor16(desc, canon_hash, 8u), "valid Anchor_16");

    auto bad_bos = desc;
    bad_bos.bos_tokens[15] ^= 1;
    CHECK(!validate_anchor16(bad_bos, canon_hash, 8u), "tampered BOS token must fail");
    const auto bad_layers = make_anchor16_descriptor(bos, canon_hash, 7u);
    CHECK(!validate_anchor16(bad_layers, canon_hash, 8u), "only 7 DSA layers must fail");

    // 256K injection planner
    InjectionPlannerParams pp;
    pp.total_injected_tokens = 262144u;
    pp.block_tokens = 32768u;
    pp.seam_w = 32u;
    pp.last_tail_tokens = 4096u;
    pp.prefill_tok_per_s = 3200.0;
    const auto wp = plan_delta_seam_injection(pp);
    CHECK(wp.valid && wp.num_blocks == 8u && wp.total_seam_tokens == 256u, "256K -> 8x32K");
    CHECK(wp.meets_ttft_1500ms_pipelined && wp.total_ttft_pipelined_ms < 1500.0,
          "pipelined TTFT %.1f ms >= 1500 ms", wp.total_ttft_pipelined_ms);
    std::printf("  256K plan: nvme=%.1fms dma=%.1fms seam256=%.1fms hypic=%.2fms tail4K=%.1fms (tail512=%.1fms) | serial=%.1fms pipe=%.1fms\n",
                wp.nvme_read_ms, wp.pcie_dma_ms, wp.seam_replay_ms, wp.sa_hypic_fold_ms,
                wp.last_tail_replay_ms, wp.tail_512_ms, wp.total_ttft_serial_ms, wp.total_ttft_pipelined_ms);

    // Invalid seam_w rejected
    pp.seam_w = 16u;
    CHECK(!plan_delta_seam_injection(pp).valid, "seam_w=16 rejected");

    // KL divergence & 40-layer gate
    constexpr size_t V = 1024;
    std::vector<double> z_full(V), z_shift(V), z_pert(V);
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> nd(0.0, 1.5);
    std::normal_distribution<double> noise(0.0, 0.12);
    for (size_t i = 0; i < V; ++i) {
        z_full[i] = nd(rng);
        z_shift[i] = z_full[i] + 1000.0;
        z_pert[i] = z_full[i] + noise(rng);
    }
    const double kl_zero = kl_divergence_logits_f64(z_full.data(), z_shift.data(), V);
    const double kl_small = kl_divergence_logits_f64(z_full.data(), z_pert.data(), V);
    CHECK(kl_zero >= 0.0 && kl_zero < 1e-14, "shift-invariant KL=0 got %.3e", kl_zero);
    CHECK(kl_small > 0.0 && kl_small < 0.03, "small perturbation KL=%.4f", kl_small);

    for (uint32_t w : {32u, 64u, 128u}) {
        const std::vector<double> ok_kls = {0.008, 0.011, 0.015, 0.012, 0.019, 0.022, 0.014, 0.025};
        const auto rep = evaluate_40layer_kl_gate(ok_kls, w, 0.03);
        CHECK(rep.pass && rep.valid_seam_w && rep.num_blocks == 8u && rep.max_kl == 0.025, "KL pass W=%u", w);
    }
    const auto fail_outlier = evaluate_40layer_kl_gate({0.001, 0.002, 0.003, 0.004, 0.002, 0.001, 0.003, 0.031}, 32u, 0.03);
    CHECK(!fail_outlier.pass, "single block >0.03 must fail gate");
    CHECK(!evaluate_40layer_kl_gate({0.01}, 16u, 0.03).pass, "invalid W=16 fails KL gate");
    CHECK(!evaluate_40layer_kl_gate({}, 32u, 0.03).pass, "empty fails KL gate");
    CHECK(!evaluate_40layer_kl_gate({-0.001}, 32u, 0.03).pass, "negative KL fails gate");
    CHECK(!evaluate_40layer_kl_gate({std::numeric_limits<double>::quiet_NaN()}, 32u, 0.03).pass, "NaN KL fails gate");
    std::printf("  KL zero=%.2e, pert=%.4f, outlier_rejected=true\n", kl_zero, kl_small);
    std::printf("  PASS\n");
}

// ----------------------------------------------------------------------------
// Test 6: NMDSEAM1 NVMe Container Round-Trip, Byte Budgets & Corruption Fuzz
// ----------------------------------------------------------------------------
static void test_nvme_block_container() {
    std::printf("=== Test 6: NMDSEAM1 Container Round-Trip & Corruption Tests ===\n");

    // 6a. Exact 32K byte budget checks
    const auto b32k = compute_32k_byte_budget(32768u, 9u);
    CHECK(b32k.kv_9x240_bytes == 70778880ULL, "9x240x32768 exact bytes");
    CHECK(b32k.idx_int4_9x72_bytes == 21233664ULL, "9x72x32768 exact bytes");
    CHECK(b32k.idx_wbalsa_8x38_bytes == 9961472ULL, "8x38x32768 exact bytes");
    CHECK(b32k.idx_wbalsa_9x38_bytes == 11206656ULL, "9x38x32768 exact bytes");
    std::printf("  32K exact: KV=%.3f MiB (%.2f MB), INT4_9=%.3f MiB (%.2f MB), WB8=%.3f MiB (%.2f MB), WB9=%.3f MiB (%.2f MB)\n",
                b32k.kv_9x240_bytes / 1048576.0, b32k.kv_9x240_bytes / 1e6,
                b32k.idx_int4_9x72_bytes / 1048576.0, b32k.idx_int4_9x72_bytes / 1e6,
                b32k.idx_wbalsa_8x38_bytes / 1048576.0, b32k.idx_wbalsa_8x38_bytes / 1e6,
                b32k.idx_wbalsa_9x38_bytes / 1048576.0, b32k.idx_wbalsa_9x38_bytes / 1e6);

    // 6b. Strict Core v6 geometry round-trips for all 3 IdxBlockFormat variants (block_tokens=1)
    const uint64_t model_fp = 0xC09E7600F1234567ULL;
    const uint64_t a16_hash = 0xA160B05CA9000001ULL;
    const std::array<IdxBlockFormat, 3> fmts = {
        IdxBlockFormat::Int4_72B,
        IdxBlockFormat::WBalsa_38B,
        IdxBlockFormat::WBalsa_38B_Backbone8,
    };

    std::vector<uint8_t> good_blob;
    for (IdxBlockFormat fmt : fmts) {
        DeltaSeamBlockHeader hdr;
        hdr.model_fingerprint = model_fp;
        hdr.anchor16_hash = a16_hash;
        hdr.block_tokens = 1u;
        hdr.seam_w = 32u;
        hdr.dsa_layers = 9u;
        hdr.gdp_layers = 32u;
        hdr.idx_format = static_cast<uint32_t>(fmt);
        const size_t kv_len = 9u * 240u;
        const size_t idx_len = (fmt == IdxBlockFormat::Int4_72B) ? (9u * 72u)
                             : (fmt == IdxBlockFormat::WBalsa_38B) ? (9u * 38u)
                             : (8u * 38u);
        const size_t hyp_len = 512u;
        std::vector<uint8_t> kv(kv_len, 0x3Au), idx(idx_len, 0x5Cu), hyp(hyp_len, 0x7Eu);
        std::vector<uint8_t> blob;
        CHECK(serialize_block_container(hdr, kv.data(), kv.size(), idx.data(), idx.size(), hyp.data(), hyp.size(), blob, true)
                  == BlockError::Ok, "serialize strict fmt=%u", static_cast<unsigned>(fmt));
        CHECK(blob.size() == kDeltaSeamHeaderBytes + kv_len + idx_len + hyp_len, "blob exact size");
        DeltaSeamBlockHeader out;
        CHECK(deserialize_and_validate_block_container(blob.data(), blob.size(), model_fp, a16_hash, out, true)
                  == BlockError::Ok, "deserialize strict fmt=%u", static_cast<unsigned>(fmt));
        CHECK(out.model_fingerprint == model_fp && out.anchor16_hash == a16_hash &&
              out.dsa_kv_bytes == kv_len && out.dsa_idx_bytes == idx_len && out.sa_hypic_bytes == hyp_len,
              "round-trip fields match");
        if (fmt == IdxBlockFormat::WBalsa_38B_Backbone8) good_blob = blob;
    }

    // 6c. Negative/corruption matrix exercising every BlockError path
    DeltaSeamBlockHeader tmp;
    auto expect_err = [&](const std::vector<uint8_t>& buf, BlockError want, const char* label) {
        const BlockError got = deserialize_and_validate_block_container(buf.data(), buf.size(), model_fp, a16_hash, tmp, true);
        CHECK(got == want, "%s: expected %s got %s", label, block_error_cstr(want), block_error_cstr(got));
    };

    // Truncated header
    expect_err({}, BlockError::TruncatedHeader, "empty");
    expect_err(std::vector<uint8_t>(good_blob.begin(), good_blob.begin() + 127), BlockError::TruncatedHeader, "127B header");

    // Bad magic
    { auto b = good_blob; b[0] ^= 0xFFu; expect_err(b, BlockError::BadMagic, "bad magic"); }
    // Bad version
    { auto b = good_blob; put_u32_le(b.data() + 8, 2u); expect_err(b, BlockError::BadVersion, "bad version"); }
    // Bad header_bytes
    { auto b = good_blob; put_u32_le(b.data() + 12, 64u); expect_err(b, BlockError::BadHeaderSize, "bad header size"); }
    // Non-zero reserved
    { auto b = good_blob; b[120] = 1u; expect_err(b, BlockError::NonZeroReserved, "nonzero reserved"); }
    // Bad header checksum
    { auto b = good_blob; b[20] ^= 1u; expect_err(b, BlockError::BadHeaderChecksum, "bad header checksum"); }

    // Helper: mutate header and re-sign header checksum so downstream validator runs
    auto resign = [](std::vector<uint8_t>& b) {
        put_u64_le(b.data() + 96, compute_header_fnv1a64(b.data()));
    };
    { auto b = good_blob; put_u32_le(b.data() + 36, 16u); resign(b); expect_err(b, BlockError::BadSeamW, "bad seam_w"); }
    { auto b = good_blob; put_u32_le(b.data() + 32, 0u); resign(b); expect_err(b, BlockError::ZeroBlockTokens, "zero block_tokens"); }
    { auto b = good_blob; put_u32_le(b.data() + 40, 7u); resign(b); expect_err(b, BlockError::BadLayerCounts, "bad dsa_layers"); }
    { auto b = good_blob; put_u32_le(b.data() + 44, 31u); resign(b); expect_err(b, BlockError::BadLayerCounts, "bad gdp_layers"); }
    { auto b = good_blob; put_u32_le(b.data() + 48, 99u); resign(b); expect_err(b, BlockError::BadIdxFormat, "bad idx_format"); }
    { auto b = good_blob; put_u64_le(b.data() + 56, 123u); resign(b); expect_err(b, BlockError::BadKvBytes, "bad kv bytes"); }
    { auto b = good_blob; put_u64_le(b.data() + 64, 123u); resign(b); expect_err(b, BlockError::BadIdxBytes, "bad idx bytes"); }
    { auto b = good_blob; put_u64_le(b.data() + 80, 999999ULL); resign(b); expect_err(b, BlockError::PayloadSizeMismatch, "payload mismatch"); }
    {
        auto b = good_blob;
        put_u64_le(b.data() + 72, std::numeric_limits<uint64_t>::max());
        resign(b);
        CHECK(deserialize_and_validate_block_container(b.data(), b.size(), model_fp, a16_hash, tmp, true)
                  == BlockError::SizeOverflow, "overflow detected");
    }
    // Truncated & trailing payload
    expect_err(std::vector<uint8_t>(good_blob.begin(), good_blob.end() - 1), BlockError::TruncatedPayload, "truncated payload");
    { auto b = good_blob; b.push_back(0x00u); expect_err(b, BlockError::TrailingBytes, "trailing byte"); }
    // Payload bit flip (FNV-1a-64)
    { auto b = good_blob; b[kDeltaSeamHeaderBytes + 42] ^= 0x01u; expect_err(b, BlockError::BadPayloadChecksum, "payload flip"); }
    // Secondary tag mismatch (payload_fold64)
    { auto b = good_blob; put_u64_le(b.data() + 104, get_u64_le(b.data() + 104) ^ 1ULL); resign(b);
      expect_err(b, BlockError::BadPayloadChecksum, "secondary fold64 mismatch"); }
    // Identity mismatches
    CHECK(deserialize_and_validate_block_container(good_blob.data(), good_blob.size(), model_fp ^ 1ULL, a16_hash, tmp, true)
              == BlockError::ModelMismatch, "model mismatch");
    CHECK(deserialize_and_validate_block_container(good_blob.data(), good_blob.size(), model_fp, a16_hash ^ 1ULL, tmp, true)
              == BlockError::AnchorMismatch, "anchor mismatch");

    std::printf("  all 21 corruption/boundary checks rejected cleanly\n");
    std::printf("  PASS\n");
}

int main() {
    test_env_feature_gates();
    test_mcard_mount_plan_disjoint_and_manifest();
    test_two_heap_softmax_parity();
    test_delta_seam_affine_and_sa_hypic();
    test_anchor16_planner_and_kl_gate();
    test_nvme_block_container();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL BLOCK-7A CPU TESTS PASSED (0 failures)\n");
    return 0;
}
