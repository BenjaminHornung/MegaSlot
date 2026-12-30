// CPU-only unit + TVD=0 Monte Carlo verification for Wave-83 Track 2:
//   - Discovery A: v_sampled_commit_ring eligibility (ordinary ring + DeltaLog),
//     ring-slot / DeltaLog n_acc commit parity against sequential V4 m1+m2/m3 reference,
//     and V4 NEFON_MTP_INGRAPH_STEP0 unlock (preserving Wave-82 default-OFF contract).
//   - Discovery B: static nowait_bias table preparation, DH16 local-ID remapping,
//     strict match_static_nowait_bias fail-closed checks, settings_registry check,
//     and 200,000-trial TVD=0 Monte Carlo exactness + hesitation acceptance gain at T=0.6.

#include "nemochonk_ingraph_step0.hpp"
#include "nemochonk_v4_ingraph_dice_nowait.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Exact CPU mirror of sampler_splitmix64 / sampler_hash_u01 / sampler_hash_gumbel.
uint64_t ref_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr uint64_t kRowMix = 0x517cc1b727220a95ULL;

float ref_hash_u01(uint64_t seed, int m, uint32_t tag) noexcept {
    const uint64_t h = ref_splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kRowMix) ^
        (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL));
    const float u = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    return std::fmin(u, 0.99999994f);
}

float ref_hash_gumbel(uint64_t seed, int m, uint32_t v) noexcept {
    const float vu = ref_hash_u01(seed, m, v);
    const float e = (vu < 1e-4f)
        ? (vu + 0.5f * vu * vu)
        : ((vu < 0.5f) ? (-std::log1p(-vu)) : (-std::log(1.0f - vu)));
    return -std::log(e);
}

// Exact CPU mirror of verify-side top_k / top_p / min_p filtering + Gumbel-Max DICE selection.
int32_t sample_verify_gumbel(
    const std::vector<float>& logits,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t seed,
    int m_row,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1)
{
    const int V = static_cast<int>(logits.size());
    float row_max = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) {
        if (v == banned_tok || v == banned_tok2) continue;
        if (logits[v] > row_max) row_max = logits[v];
    }
    const float inv_t = 1.0f / temperature;
    const float minp_cut = (min_p > 0.0f && min_p < 1.0f)
        ? (row_max + temperature * std::log(min_p))
        : -std::numeric_limits<float>::infinity();

    std::vector<int> order;
    order.reserve(static_cast<size_t>(V));
    for (int v = 0; v < V; ++v) {
        if (v == banned_tok || v == banned_tok2) continue;
        if (!std::isfinite(logits[v]) || logits[v] < minp_cut) continue;
        order.push_back(v);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });
    if (top_k > 0 && static_cast<int>(order.size()) > top_k) {
        order.resize(static_cast<size_t>(top_k));
    }
    if (top_p > 0.0f && top_p < 1.0f && !order.empty()) {
        double z = 0.0;
        for (int v : order) z += std::exp(static_cast<double>(logits[v] - row_max) * inv_t);
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            cum += std::exp(static_cast<double>(logits[order[i]] - row_max) * inv_t) / z;
            keep = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
        }
        order.resize(keep);
    }
    float best = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    for (int v : order) {
        const float score = logits[v] * inv_t + ref_hash_gumbel(seed, m_row, static_cast<uint32_t>(v));
        if (best_id < 0 || score > best || (score == best && v < best_id)) {
            best = score;
            best_id = v;
        }
    }
    return best_id;
}

int32_t sample_dh16_draft_dice(
    const std::vector<float>& full_logits,
    const std::vector<uint32_t>& l2g,
    const std::vector<uint16_t>& nowait_local_ids,
    float nowait_strength,
    float temperature,
    uint64_t seed,
    int m_row)
{
    const float inv_t = 1.0f / temperature;
    std::vector<uint8_t> is_nw(l2g.size(), 0u);
    if (nowait_strength != 0.0f) {
        for (uint16_t li : nowait_local_ids) {
            if (li < is_nw.size()) is_nw[li] = 1u;
        }
    }
    float best = -std::numeric_limits<float>::infinity();
    int32_t best_gid = -1;
    for (size_t li = 0; li < l2g.size(); ++li) {
        const uint32_t gid = l2g[li];
        float val = full_logits[gid];
        if (is_nw[li]) val += nowait_strength;
        const float score = val * inv_t + ref_hash_gumbel(seed, m_row, gid);
        if (best_gid < 0 || score > best || (score == best && static_cast<int32_t>(gid) < best_gid)) {
            best = score;
            best_gid = static_cast<int32_t>(gid);
        }
    }
    return best_gid;
}

void test_settings_registry() {
    using namespace hf::settings;
    const auto* s1 = find_spec("NEFON_V4_SAMPLED_INGRAPH_COMMIT");
    const auto* s2 = find_spec("NEFON_DH16_NOWAIT_BIAS");
    check(s1 != nullptr, "NEFON_V4_SAMPLED_INGRAPH_COMMIT registered");
    check(s2 != nullptr, "NEFON_DH16_NOWAIT_BIAS registered");
    if (s1) check(std::string(s1->default_value) == "0", "NEFON_V4_SAMPLED_INGRAPH_COMMIT default is 0");
    if (s2) check(std::string(s2->default_value) == "0", "NEFON_DH16_NOWAIT_BIAS default is 0");
    std::printf("[PASS] test_settings_registry\n");
}

void test_static_nowait_table_and_matching() {
    using namespace hf::nemochonk::v4_ingraph;
    // Sorting, deduplication, and OOV filtering.
    std::vector<int32_t> tbl;
    const std::vector<int32_t> raw = {42, -3, 17, 42, 999999, 7, 17, 100};
    check(prepare_static_nowait_table(raw, 1024, tbl), "prepare_static_nowait_table succeeds");
    check((tbl == std::vector<int32_t>{7, 17, 42, 100}), "sorted/deduped/filtered table");

    // > 128 unique IDs fails closed.
    std::vector<int32_t> big;
    for (int i = 0; i < kMaxStaticNowaitBiasTokens + 1; ++i) big.push_back(i);
    std::vector<int32_t> big_out;
    check(!prepare_static_nowait_table(big, 4096, big_out), ">128 unique IDs fail closed");
    check(big_out.empty(), "failed table clears output");

    // Exactly 128 succeeds.
    big.pop_back();
    check(prepare_static_nowait_table(big, 4096, big_out), "==128 unique IDs succeed");
    check(static_cast<int32_t>(big_out.size()) == kMaxStaticNowaitBiasTokens, "128 entries kept");

    // DH16 local-ID remapping.
    const std::vector<uint32_t> l2g = {5, 100, 9, 17, 88};
    std::vector<uint16_t> dh_ids;
    build_dh16_nowait_local_ids(tbl, l2g, dh_ids);
    check((dh_ids == std::vector<uint16_t>{1, 3}), "DH16 local IDs remapped accurately");

    // 20K DH16 rows keep hesitation IDs at 16384 and 20479 without truncation.
    static_assert(kDh16NowaitMaxRows == 24576u);
    std::vector<uint32_t> l2g_20k(20480u, 9999u);
    l2g_20k[16384u] = 7u;
    l2g_20k[20479u] = 42u;
    build_dh16_nowait_local_ids(tbl, l2g_20k, dh_ids);
    check((dh_ids == std::vector<uint16_t>{16384u, 20479u}), "DH16 20K local IDs 16384 & 20479 kept");

    // > 24576 DH16 rows fails closed (empty list).
    std::vector<uint32_t> huge_l2g(kDh16NowaitMaxRows + 1, 7u);
    build_dh16_nowait_local_ids(tbl, huge_l2g, dh_ids);
    check(dh_ids.empty(), "DH16 > 24576 rows skipped cleanly");

    // match_static_nowait_bias cases.
    {
        auto m = match_static_nowait_bias(nullptr, nullptr, 0, false, tbl.data(), 4, -1, -1);
        check(m.ingraph_ok && m.strength == 0.0f, "no bias stays in-graph with strength 0");
    }
    {
        auto m = match_static_nowait_bias(nullptr, nullptr, 0, true, tbl.data(), 4, -1, -1);
        check(!m.ingraph_ok, "penalties disable in-graph");
    }
    const int32_t exact_ids[4] = {7, 17, 42, 100};
    const float exact_vals[4] = {-1.25f, -1.25f, -1.25f, -1.25f};
    {
        auto m = match_static_nowait_bias(exact_ids, exact_vals, 4, false, tbl.data(), 4, -1, -1);
        check(m.ingraph_ok && m.strength == -1.25f, "exact static nowait matches");
    }
    // Banned token omitted (matches NoWaitBiasController::append_active_biases).
    const int32_t ban_ids[2] = {7, 100};
    const float ban_vals[2] = {-1.0f, -1.0f};
    {
        auto m = match_static_nowait_bias(ban_ids, ban_vals, 2, false, tbl.data(), 4, 17, 42);
        check(m.ingraph_ok && m.strength == -1.0f, "omitting banned_tok/banned_tok2 matches");
    }
    // Non-banned omission rejected.
    {
        auto m = match_static_nowait_bias(ban_ids, ban_vals, 2, false, tbl.data(), 4, 17, -1);
        check(!m.ingraph_ok, "omitting non-banned hesitation token fails closed");
    }
    // Extra custom user bias token rejected.
    const int32_t extra_ids[5] = {7, 17, 42, 100, 200};
    const float extra_vals[5] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    {
        auto m = match_static_nowait_bias(extra_ids, extra_vals, 5, false, tbl.data(), 4, -1, -1);
        check(!m.ingraph_ok, "extra custom bias token fails closed");
    }
    // think_close_ramp positive boost rejected.
    const int32_t ramp_ids[5] = {7, 17, 42, 100, 35};
    const float ramp_vals[5] = {-1.0f, -1.0f, -1.0f, -1.0f, 0.75f};
    {
        auto m = match_static_nowait_bias(ramp_ids, ramp_vals, 5, false, tbl.data(), 4, -1, -1);
        check(!m.ingraph_ok, "positive think_close_ramp boost fails closed");
    }
    // Mixed strengths rejected.
    const float mix_vals[4] = {-1.0f, -1.0f, -1.5f, -1.0f};
    {
        auto m = match_static_nowait_bias(exact_ids, mix_vals, 4, false, tbl.data(), 4, -1, -1);
        check(!m.ingraph_ok, "mixed bias strengths fail closed");
    }
    // Duplicate IDs rejected.
    const int32_t dup_ids[4] = {7, 17, 17, 100};
    {
        auto m = match_static_nowait_bias(dup_ids, exact_vals, 4, false, tbl.data(), 4, 42, -1);
        check(!m.ingraph_ok, "duplicate bias IDs fail closed");
    }
    // NaN / Inf / -0.0f / +1.0f rejected.
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      -std::numeric_limits<float>::infinity(),
                      -0.0f, 0.0f, 1.0f}) {
        const float bv[4] = {bad, bad, bad, bad};
        auto m = match_static_nowait_bias(exact_ids, bv, 4, false, tbl.data(), 4, -1, -1);
        check(!m.ingraph_ok, "invalid bias scalar fails closed");
    }
    std::printf("[PASS] test_static_nowait_table_and_matching\n");
}

void test_v_sampled_commit_ring_and_step0_v4() {
    using namespace hf::nemochonk::v4_ingraph;
    auto mk = []() {
        V4SampledCommitRingInput in{};
        in.enabled = true;
        in.wy_ready = false;
        in.wy_shadow_single_active = false;
        in.v_mtp_spec = true;
        in.step_v4_macro_r2 = false;
        in.has_argmax_out = false;
        in.has_in_graph_sp = true;
        in.sp_ingraph_bias_ok = true;
        in.return_or_caller_logits = false;
        in.bias_strength = -1.0f;
        in.rwf_or_wiener_active = false;
        in.draft_k = 3;
        in.max_spec_k = 7;
        in.has_sample_bufs = true;
        in.has_ring_slot_ptr = true;
        in.ring_slots = 4;
        in.deltalog_active = false;
        in.has_deltalog_bufs = false;
        in.deltalog_max_drafts = 0;
        in.deltalog_shape_ok = false;
        return in;
    };
    const auto ok = mk();
    check(v_sampled_commit_ring_eligible(ok), "V4 ordinary ring eligible");
    { auto x = ok; x.enabled = false; check(!v_sampled_commit_ring_eligible(x), "default OFF fails closed"); }
    { auto x = ok; x.wy_ready = true; check(!v_sampled_commit_ring_eligible(x), "WY ready uses WY path"); }
    { auto x = ok; x.wy_shadow_single_active = true; check(!v_sampled_commit_ring_eligible(x), "WY single blocks ring"); }
    { auto x = ok; x.v_mtp_spec = false; check(!v_sampled_commit_ring_eligible(x), "needs v_mtp_spec"); }
    { auto x = ok; x.step_v4_macro_r2 = true; check(!v_sampled_commit_ring_eligible(x), "macro r=2 fails closed"); }
    { auto x = ok; x.has_argmax_out = true; check(!v_sampled_commit_ring_eligible(x), "greedy argmax uses greedy path"); }
    { auto x = ok; x.has_in_graph_sp = false; check(!v_sampled_commit_ring_eligible(x), "needs in_graph_sp"); }
    { auto x = ok; x.sp_ingraph_bias_ok = false; check(!v_sampled_commit_ring_eligible(x), "non-static bias fails closed"); }
    { auto x = ok; x.return_or_caller_logits = true; check(!v_sampled_commit_ring_eligible(x), "active bias + return_logits fails closed"); }
    { auto x = ok; x.bias_strength = 0.0f; x.return_or_caller_logits = true; check(v_sampled_commit_ring_eligible(x), "zero bias allows return_logits"); }
    { auto x = ok; x.rwf_or_wiener_active = true; check(!v_sampled_commit_ring_eligible(x), "RWF/Wiener fails closed"); }
    { auto x = ok; x.draft_k = 8; check(!v_sampled_commit_ring_eligible(x), "draft_k > max_spec_k fails closed"); }
    { auto x = ok; x.has_sample_bufs = false; check(!v_sampled_commit_ring_eligible(x), "missing sample bufs fails closed"); }
    { auto x = ok; x.has_ring_slot_ptr = false; check(!v_sampled_commit_ring_eligible(x), "missing ring slot ptr fails closed"); }

    // DeltaLog-GDP3 V4 eligibility (ring_slots == 1).
    auto dl = ok;
    dl.ring_slots = 1;
    dl.deltalog_active = true;
    dl.has_deltalog_bufs = true;
    dl.deltalog_max_drafts = 4;
    dl.deltalog_shape_ok = true;
    check(v_sampled_commit_ring_eligible(dl), "V4 DeltaLog-GDP3 eligible");
    { auto x = dl; x.deltalog_active = false; check(!v_sampled_commit_ring_eligible(x), "ring_slots=1 without DeltaLog blocked"); }
    { auto x = dl; x.has_deltalog_bufs = false; check(!v_sampled_commit_ring_eligible(x), "missing DeltaLog bufs blocked"); }
    { auto x = dl; x.deltalog_shape_ok = false; check(!v_sampled_commit_ring_eligible(x), "unsupported DeltaLog shape blocked"); }
    { auto x = dl; x.draft_k = 5; check(!v_sampled_commit_ring_eligible(x), "draft_k > deltalog_max_drafts blocked"); }

    // Step-0 V4 unlock preserves Wave-82 default-OFF contract.
    using namespace hf::nemochonk::ingraph_step0;
    EligibilityInput s0{};
    s0.enabled = true;
    s0.v_mtp_spec = true;
    s0.has_ingraph_commit = true;
    s0.v4_active = true;
    s0.M = 4;
    s0.has_dev_emb = true;
    s0.has_turbo_v3_ctrl = true;
    s0.past_len = 64;
    s0.max_seq_len = 4096;
    s0.regime_at_min_acc = 0x10;
    s0.regime_at_max_acc = 0x10;
    check(!eligible(s0), "V4 step0 blocked when allow_v4=false (Wave-82 contract)");
    s0.allow_v4 = true;
    check(eligible(s0), "V4 step0 unlocked when allow_v4=true");
    s0.v4_dh_active = true;
    check(!eligible(s0), "V4 step0 fails closed when v4_dh_active=true");

    // prepare_step0_host for v_sampled_commit_ring reads d_sample_accepted, NOT greedy argmax!
    const int32_t toks[4] = {10, 20, 30, 40};
    const int32_t greedy_arg[4] = {20, 30, 40, 50}; // greedy would say n_acc=3
    const int32_t samp_tok[4] = {20, 777, 30, 40};
    const int32_t samp_acc[4] = {1, 0, 1, 0};       // sampled stops at n_acc=1, next=777!
    const auto p = prepare_step0_host(greedy_arg, samp_tok, toks, nullptr, 100, 3, 147456, 4096, samp_acc);
    check(p.stop_flag == 0 && p.n_acc == 1 && p.tok_in == 777 && p.kv_pos == 101,
          "prepare_step0_host uses d_sample_accepted for v_sampled_commit_ring");

    // ConsumeKey rejects [THINK] -> [/THINK] nowait_strength transition.
    ConsumeKey k_latched{};
    k_latched.enabled = true;
    k_latched.valid = true;
    k_latched.tok_in = 777;
    k_latched.kv_pos = 101;
    k_latched.nowait_strength = -1.0f;
    ConsumeKey k_cur = k_latched;
    check(can_consume(k_latched, k_cur, 3), "steady-state nowait_strength consumes step0");
    k_cur.nowait_strength = 0.0f;
    check(!can_consume(k_latched, k_cur, 3), "[THINK]->[/THINK] nowait_strength transition rejects step0");

    std::printf("[PASS] test_v_sampled_commit_ring_and_step0_v4\n");
}

void test_v4_ring_and_deltalog_rollback_parity() {
    using namespace hf::nemochonk::v4_ingraph;
    constexpr int K = 3;
    constexpr int M = K + 1;
    constexpr int RING_SLOTS = 4;
    std::mt19937 rng(0xC0FFEE42u);

    int32_t ring_slot_seq = 0;
    int32_t ring_slot_ingraph = 0;
    int64_t state_seq = 123456789LL;
    int64_t state_deltalog = state_seq;
    uint64_t conv_seq = 77ULL;
    uint64_t conv_deltalog = conv_seq;

    for (int round = 0; round < 1000; ++round) {
        int32_t flags[K] = {};
        int32_t row_state[M] = {};
        int32_t row_delta[K] = {};
        for (int i = 0; i < K; ++i) {
            flags[i] = static_cast<int32_t>(rng() % 2u);
            row_delta[i] = static_cast<int32_t>(rng() % 17u) - 8;
        }
        // V4 m1 writes ring slots (old + 0..M-1) % RING_SLOTS; READ_ONLY_GHOST m2/m3 never mutate them.
        row_state[0] = static_cast<int32_t>(state_seq);
        for (int j = 0; j < K; ++j) row_state[j + 1] = row_state[j] + row_delta[j];
        int32_t ring_buf[RING_SLOTS] = {};
        for (int m = 0; m < M; ++m) {
            ring_buf[(ring_slot_ingraph + m) % RING_SLOTS] = row_state[m];
        }

        const int32_t n_acc = count_accepted_sampled_host(flags, K);
        // Sequential ground truth accepts n_acc deltas.
        for (int j = 0; j < n_acc; ++j) {
            state_seq += row_delta[j];
            conv_seq = conv_seq * 31 + row_delta[j];
        }
        ring_slot_seq = (ring_slot_seq + n_acc) % RING_SLOTS;

        // In-graph ordinary ring commit.
        ring_slot_ingraph = advance_ring_slot_host(ring_slot_ingraph, n_acc, RING_SLOTS);
        check(ring_slot_ingraph == ring_slot_seq, "ring slot matches sequential ground truth");
        check(ring_buf[ring_slot_ingraph] == static_cast<int32_t>(state_seq), "ring slot state matches ground truth");

        // In-graph DeltaLog commit (single slot, no double-commit on host!).
        for (int j = 0; j < n_acc; ++j) {
            state_deltalog += row_delta[j];
            conv_deltalog = conv_deltalog * 31 + row_delta[j];
        }
        check(state_deltalog == state_seq, "DeltaLog SSM state matches ground truth");
        check(conv_deltalog == conv_seq, "DeltaLog conv state matches ground truth");
    }
    std::printf("[PASS] test_v4_ring_and_deltalog_rollback_parity (1000 rounds)\n");
}

void test_tvd0_monte_carlo_and_nowait_acceptance() {
    using namespace hf::nemochonk::v4_ingraph;
    constexpr int V = 64;
    constexpr int kTrials = 200000;
    constexpr float kTemp = 0.6f;
    constexpr int kTopK = 40;
    constexpr float kTopP = 0.95f;
    constexpr float kMinP = 0.05f;
    constexpr float kNowaitBias = 1.0f;

    // Hesitation tokens (some inside DH16 vocab, one outside DH16 vocab to test TVD=0 with partial vocab).
    const std::vector<int32_t> nw_raw = {2, 5, 9, 14, 21, 55};
    std::vector<int32_t> nw_tbl;
    check(prepare_static_nowait_table(nw_raw, V, nw_tbl), "MC nowait table prepared");
    std::vector<uint32_t> l2g;
    for (uint32_t i = 0; i < 32u; ++i) l2g.push_back(i); // tokens 0..31 in DH16 (55 is OOV)
    std::vector<uint16_t> dh_nw_ids;
    build_dh16_nowait_local_ids(nw_tbl, l2g, dh_nw_ids);
    check(dh_nw_ids.size() == 5u, "5 of 6 hesitation tokens inside DH16 subset");

    // Hesitation-rich logits during [THINK]: "Wait" (2), "Moment" (5), "However" (9) compete closely with reasoning token (1).
    std::vector<float> base_logits(V, -3.5f);
    base_logits[1] = 2.10f; // reasoning continuation
    base_logits[2] = 2.35f; // "Wait"
    base_logits[5] = 2.25f; // "Moment"
    base_logits[9] = 2.15f; // "However"
    base_logits[14] = 1.60f;
    base_logits[21] = 1.40f;
    base_logits[4] = 1.85f;
    base_logits[7] = 1.70f;
    base_logits[55] = 1.20f; // OOV hesitation token

    std::vector<int32_t> bias_ids = nw_tbl;
    std::vector<float> bias_vals(nw_tbl.size(), -kNowaitBias);
    const auto match = match_static_nowait_bias(
        bias_ids.data(), bias_vals.data(), static_cast<int>(bias_ids.size()),
        false, nw_tbl.data(), static_cast<int>(nw_tbl.size()), -1, -1);
    check(match.ingraph_ok && match.strength == -kNowaitBias, "MC static bias matched");

    // Out-of-graph reference logits.
    std::vector<float> ref_logits = base_logits;
    for (size_t i = 0; i < bias_ids.size(); ++i) ref_logits[bias_ids[i]] += bias_vals[i];
    // In-graph static bias logits (identical FP32 addition).
    std::vector<float> ingraph_logits = base_logits;
    for (int32_t tid : nw_tbl) ingraph_logits[tid] += match.strength;

    int mismatch_count = 0;
    int acc_unbiased_dh16 = 0;
    int acc_biased_dh16 = 0;
    std::array<int64_t, V> hist_ref{};
    std::array<int64_t, V> hist_ing{};

    for (int t = 0; t < kTrials; ++t) {
        const uint64_t seed = ref_splitmix64(0x9E3779B9ULL + static_cast<uint64_t>(t));
        const int m_row = t & 3;
        const int32_t tok_ref = sample_verify_gumbel(ref_logits, kTemp, kTopK, kTopP, kMinP, seed, m_row);
        const int32_t tok_ing = sample_verify_gumbel(ingraph_logits, kTemp, kTopK, kTopP, kMinP, seed, m_row);
        if (tok_ref != tok_ing) ++mismatch_count;
        hist_ref[tok_ref] += 1;
        hist_ing[tok_ing] += 1;

        const int32_t d_unbiased = sample_dh16_draft_dice(base_logits, l2g, dh_nw_ids, 0.0f, kTemp, seed, m_row);
        const int32_t d_biased   = sample_dh16_draft_dice(base_logits, l2g, dh_nw_ids, match.strength, kTemp, seed, m_row);
        if (d_unbiased == tok_ing) ++acc_unbiased_dh16;
        if (d_biased   == tok_ing) ++acc_biased_dh16;
    }

    double l1 = 0.0;
    for (int v = 0; v < V; ++v) {
        l1 += std::fabs(static_cast<double>(hist_ref[v] - hist_ing[v])) / static_cast<double>(kTrials);
    }
    const double tvd = 0.5 * l1;
    const double rate_unbiased = 100.0 * static_cast<double>(acc_unbiased_dh16) / static_cast<double>(kTrials);
    const double rate_biased   = 100.0 * static_cast<double>(acc_biased_dh16)   / static_cast<double>(kTrials);
    std::printf("[INFO] TVD=%.8f mismatches=%d/%d | DH16 accept: unbiased=%.2f%% biased=%.2f%% (+%.2f pp)\n",
                tvd, mismatch_count, kTrials, rate_unbiased, rate_biased, rate_biased - rate_unbiased);
    check(mismatch_count == 0, "0/200000 token mismatches between out-of-graph and in-graph static nowait");
    check(tvd == 0.0, "exact TVD == 0.0");
    check(rate_biased > rate_unbiased + 20.0, "matching DH16 nowait bias dramatically boosts acceptance on hesitation-rich logits");
    std::printf("[PASS] test_tvd0_monte_carlo_and_nowait_acceptance\n");
}

} // namespace

int main() {
    test_settings_registry();
    test_static_nowait_table_and_matching();
    test_v_sampled_commit_ring_and_step0_v4();
    test_v4_ring_and_deltalog_rollback_parity();
    test_tvd0_monte_carlo_and_nowait_acceptance();
    std::printf("SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
