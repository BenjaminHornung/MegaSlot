// ============================================================================
// test_infgram_drafter_cpu.cpp — Paket #5 Problem 5 CPU Unit & Invariant Suite
//
// Tests:
//   1. Multi-scale k in {4, 8, 16, 32} indexing, 4 KiB-aligned disk file
//      serialization, and POSIX pread lookup parity vs in-memory.
//   2. Lock-free incremental git-diff LSM-Delta update + file-ID tombstone
//      invalidation (assert latency < 50 ms, new 32-gram immediately visible,
//      old tombstoned 32-gram no longer returned).
//   3. OOD fast-reject Prefilter8 check (> 98% OOD queries rejected with 0
//      disk reads).
//   4. Contract A Monte Carlo TVD test (100K samples, fixed_share_enabled=false,
//      assert TVD < 0.015 vs exact p_LM).
//   5. Contract B Monte Carlo TVD test (100K samples, fixed_share_enabled=true,
//      assert TVD < 0.015 vs exact causal p_mix, AND negative test proving
//      naive verify against p_LM breaks TVD > 0.10).
//   6. Herbster-Warmuth OOD Regret Bound test (T = 4096, K = 5, adversarial
//      p_infgram = 1e-4): stationary regret <= ln(5) + 1.0 nats AND mid-stream
//      switch (S = 1) regret <= 2*ln(5) + ln(4096) + 1.0 nats.
//   7. rollback_to_accepted exact state-parity test vs fresh sequential replay.
//
// Strict CPU-only test (0% GPU).
// ============================================================================

#define NEFON_INFGRAM_ADAPTER_ONLY
#include "../third_party/json.hpp"
#include "nemochonk_http_server.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace hf::nemochonk::infgram;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
        ++g_passed;
        std::cout << "  [PASS] " << name;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    } else {
        ++g_failed;
        std::cerr << "  [FAIL] " << name;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
    }
}

std::vector<uint32_t> make_synthetic_file(uint64_t seed, size_t len, uint32_t base = 100, uint32_t span = 4096) {
    std::mt19937_64 rng(seed);
    std::vector<uint32_t> out(len);
    for (size_t i = 0; i < len; ++i) {
        out[i] = base + static_cast<uint32_t>(rng() % span);
    }
    return out;
}

double compute_tvd(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += 0.5 * std::abs(a[i] - b[i]);
    }
    return s;
}

// ----------------------------------------------------------------------------
// Test 1: Multi-scale indexing, 4 KiB disk serialization, pread vs RAM parity
// ----------------------------------------------------------------------------
void test_multiscale_and_disk_parity() {
    std::cout << "\n[Test 1] Multi-scale {4,8,16,32} indexing & 4 KiB disk/RAM parity\n";

    std::vector<std::pair<uint16_t, std::vector<uint32_t>>> files;
    files.emplace_back(1, make_synthetic_file(101, 400, 10, 500));
    files.emplace_back(2, make_synthetic_file(202, 400, 600, 500));
    files.emplace_back(3, make_synthetic_file(303, 400, 1200, 500));

    const std::string disk_path =
        (std::filesystem::temp_directory_path() / "test_infgram_drafter_4k.bin").string();

    InfGramIndex idx;
    const double build_ms = idx.build(files, disk_path);
    check(idx.num_pages() > 0 && idx.total_entries() > 0, "index populated",
          "entries=" + std::to_string(idx.total_entries()) +
          ", pages=" + std::to_string(idx.num_pages()) +
          ", build_ms=" + std::to_string(build_ms));

    // Verify exact 4 KiB file alignment.
    const auto fsize = std::filesystem::file_size(disk_path);
    check(fsize == static_cast<uintmax_t>(idx.num_pages()) * kPageBytes && (fsize % kPageBytes == 0),
          "disk file exact 4 KiB multiple",
          "bytes=" + std::to_string(fsize));

    // Verify parity across all 4 scales {4, 8, 16, 32} + draft continuation tokens.
    bool all_parity_ok = true;
    int disk_reads_total = 0;
    int queries = 0;
    std::array<bool, 4> saw_scale = {false, false, false, false};

    for (const auto& [fid, toks] : files) {
        (void)fid;
        for (size_t si = 0; si < kScales.size(); ++si) {
            const uint32_t k = kScales[si];
            for (size_t pos = k; pos + 1 < toks.size(); pos += 37) {
                ContinuationSlot s_mem{};
                ContinuationSlot s_disk{};
                int dr_mem = 0;
                int dr_disk = 0;
                const uint32_t* ctx_ptr = toks.data() + (pos - k);
                const bool hit_mem  = idx.query_position(ctx_ptr, k, s_mem,  &dr_mem,  true);
                const bool hit_disk = idx.query_position(ctx_ptr, k, s_disk, &dr_disk, false);
                ++queries;
                disk_reads_total += dr_disk;

                if (!hit_mem || !hit_disk || dr_mem != 0 || dr_disk != 1) {
                    all_parity_ok = false;
                } else if (!s_mem.equals(s_disk)) {
                    all_parity_ok = false;
                } else if (s_disk.scale_k == k && s_disk.draft_len > 0 && s_disk.draft_tok[0] == toks[pos]) {
                    saw_scale[si] = true;
                } else {
                    all_parity_ok = false;
                }
            }
        }
    }

    check(all_parity_ok, "disk pread parity == in-memory for all queries",
          "queries=" + std::to_string(queries) + ", total_disk_reads=" + std::to_string(disk_reads_total));
    check(saw_scale[0] && saw_scale[1] && saw_scale[2] && saw_scale[3],
          "all scales {4,8,16,32} hit with exact draft token",
          "k4=" + std::to_string(saw_scale[0]) + " k8=" + std::to_string(saw_scale[1]) +
          " k16=" + std::to_string(saw_scale[2]) + " k32=" + std::to_string(saw_scale[3]));

    idx.close_disk();
    std::error_code ec;
    std::filesystem::remove(disk_path, ec);
}

// ----------------------------------------------------------------------------
// Test 2: Lock-free incremental git-diff LSM-Delta + file-ID tombstone
// ----------------------------------------------------------------------------
void test_lsm_delta_and_tombstone() {
    std::cout << "\n[Test 2] Lock-free incremental LSM-Delta update & file-ID tombstones\n";

    std::vector<std::pair<uint16_t, std::vector<uint32_t>>> files;
    auto f1_old = make_synthetic_file(1111, 500, 1000, 5000);
    auto f2_untouched = make_synthetic_file(2222, 500, 10000, 5000);
    files.emplace_back(1, f1_old);
    files.emplace_back(2, f2_untouched);

    const std::string disk_path =
        (std::filesystem::temp_directory_path() / "test_infgram_delta_4k.bin").string();

    InfGramIndex idx;
    idx.build(files, disk_path);

    // Confirm old 32-gram in file 1 hits before update.
    ContinuationSlot old_before{};
    int dr = 0;
    const bool hit_old_before = idx.query_position(f1_old.data() + 100, 32, old_before, &dr, false);
    check(hit_old_before && old_before.scale_k == 32 && old_before.file_id == 1,
          "old file 1 32-gram hits before delta");

    // Concurrent reader smoke check while applying incremental delta updates.
    std::atomic<bool> stop_readers{false};
    std::atomic<uint64_t> reader_ops{0};
    std::thread reader([&]() {
        ContinuationSlot s{};
        int r = 0;
        while (!stop_readers.load(std::memory_order_relaxed)) {
            (void)idx.query_position(f2_untouched.data() + 100, 32, s, &r, false);
            reader_ops.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // Apply incremental git-diff update replacing file 1 with disjoint tokens.
    auto f1_new = make_synthetic_file(9999, 1000, 50000, 5000);
    const double diff_ms = idx.apply_delta_update(1, f1_new, 1);

    stop_readers.store(true, std::memory_order_relaxed);
    reader.join();

    check(diff_ms < 50.0, "delta update latency < 50 ms",
          "diff_ms=" + std::to_string(diff_ms) + ", epoch=" + std::to_string(idx.delta_epoch()) +
          ", concurrent_reads=" + std::to_string(reader_ops.load()));

    // New 32-gram in file 1 must be immediately visible from RAM delta (0 disk reads).
    ContinuationSlot new_slot{};
    dr = 0;
    const bool hit_new = idx.query_position(f1_new.data() + 200, 32, new_slot, &dr, false);
    check(hit_new && new_slot.scale_k == 32 && new_slot.file_id == 1 && dr == 0 &&
              new_slot.draft_len > 0 && new_slot.draft_tok[0] == f1_new[232],
          "new file 1 32-gram immediately visible with 0 disk reads",
          "scale=" + std::to_string(new_slot.scale_k) + ", dr=" + std::to_string(dr));

    // Old 32-gram from tombstoned file 1 must NO LONGER be returned.
    ContinuationSlot old_after{};
    dr = 0;
    const bool hit_old_after = idx.query_position(f1_old.data() + 100, 32, old_after, &dr, false);
    check(!hit_old_after, "tombstoned old file 1 32-gram no longer returned",
          "hit=" + std::to_string(hit_old_after));

    // Untouched file 2 must still hit cleanly.
    ContinuationSlot f2_slot{};
    dr = 0;
    const bool hit_f2 = idx.query_position(f2_untouched.data() + 100, 32, f2_slot, &dr, false);
    check(hit_f2 && f2_slot.scale_k == 32 && f2_slot.file_id == 2,
          "untouched file 2 32-gram still hits");

    idx.close_disk();
    std::error_code ec;
    std::filesystem::remove(disk_path, ec);
}

// ----------------------------------------------------------------------------
// Test 3: OOD fast-reject Prefilter8 (> 98% OOD queries rejected with 0 disk reads)
// ----------------------------------------------------------------------------
void test_ood_prefilter() {
    std::cout << "\n[Test 3] OOD fast-reject Prefilter8 (0 disk reads)\n";

    std::vector<std::pair<uint16_t, std::vector<uint32_t>>> files;
    files.emplace_back(1, make_synthetic_file(31415, 2000, 0, 10000));
    files.emplace_back(2, make_synthetic_file(27182, 2000, 10000, 10000));

    const std::string disk_path =
        (std::filesystem::temp_directory_path() / "test_infgram_ood_4k.bin").string();

    InfGramIndex idx;
    idx.build(files, disk_path);

    constexpr int kOodQueries = 2000;
    std::mt19937_64 rng(77777);
    int zero_read_queries = 0;
    int total_disk_reads = 0;
    int false_hits = 0;

    std::vector<uint32_t> ood_ctx(32);
    for (int q = 0; q < kOodQueries; ++q) {
        for (uint32_t& t : ood_ctx) {
            t = 100000u + static_cast<uint32_t>(rng() % 47000u);
        }
        ContinuationSlot s{};
        int dr = 0;
        if (idx.query_position(ood_ctx.data(), 32, s, &dr, false)) {
            ++false_hits;
        }
        total_disk_reads += dr;
        if (dr == 0) ++zero_read_queries;
    }

    const double reject_pct = 100.0 * static_cast<double>(zero_read_queries) / kOodQueries;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "reject_rate=" << reject_pct << "%, avg_disk_reads="
        << (static_cast<double>(total_disk_reads) / kOodQueries)
        << ", false_hits=" << false_hits;
    check(reject_pct > 98.0 && false_hits == 0, "OOD fast-reject > 98% with 0 disk reads", oss.str());

    idx.close_disk();
    std::error_code ec;
    std::filesystem::remove(disk_path, ec);
}

// ----------------------------------------------------------------------------
// Test 4 & 5: Contract A & Contract B Monte Carlo TVD tests (100K samples)
// ----------------------------------------------------------------------------
void test_contracts_a_and_b_tvd() {
    std::cout << "\n[Test 4 & 5] Exact Spec-Verify Contracts A & B (100K Monte Carlo samples)\n";

    constexpr size_t V = 16;
    constexpr size_t K = 2; // Expert 0 = p_LM, Expert 1 = p_InfGram
    constexpr int N_SAMPLES = 100000;

    // Build [K][V] expert probability matrix.
    std::vector<double> mat(K * V, 0.0);
    double s0 = 0.0, s1 = 0.0;
    for (size_t v = 0; v < V; ++v) {
        mat[0 * V + v] = std::exp(-0.32 * static_cast<double>(v)) + 0.03;
        mat[1 * V + v] = (v == 2) ? 0.50 : ((v == 7) ? 0.30 : 0.20 / static_cast<double>(V - 2));
        s0 += mat[0 * V + v];
        s1 += mat[1 * V + v];
    }
    for (size_t v = 0; v < V; ++v) {
        mat[0 * V + v] /= s0;
        mat[1 * V + v] /= s1;
    }

    // Hybrid proposal distribution q_draft.
    std::vector<double> q_draft(V, 0.0);
    for (size_t v = 0; v < V; ++v) {
        q_draft[v] = 0.45 * mat[0 * V + v] + 0.55 * mat[1 * V + v];
    }

    std::mt19937_64 rng(20261224ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Contract A: fixed_share_enabled == false -> target MUST be exact p_LM.
    FixedShareMixer mixer_a(K, 4096.0, /*fixed_share_enabled=*/false);
    std::vector<double> p_target_a(V, 0.0);
    mixer_a.predict_mix(mat.data(), V, p_target_a.data());
    std::vector<double> p_lm(mat.begin(), mat.begin() + static_cast<std::ptrdiff_t>(V));

    std::vector<double> emp_a(V, 0.0);
    for (int i = 0; i < N_SAMPLES; ++i) {
        const size_t d = FixedShareMixer::sample_categorical(q_draft.data(), V, u01(rng));
        bool acc = false;
        const size_t y = FixedShareMixer::verify_draft_token(
            d, p_target_a.data(), q_draft.data(), V, u01(rng), u01(rng), acc);
        emp_a[y] += 1.0 / N_SAMPLES;
    }
    const double tvd_a = compute_tvd(emp_a, p_lm);
    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(5) << "TVD=" << tvd_a;
        check(tvd_a < 0.015, "Contract A (Fixed-Share OFF) TVD < 0.015 vs exact p_LM", oss.str());
    }

    // Contract B: fixed_share_enabled == true -> causal M-step Fixed-Share recursion
    // BEFORE speculative rejection sampling against p_mix_{t+m}.
    constexpr size_t M = 3;
    FixedShareMixer mixer_b(K, 64.0, /*fixed_share_enabled=*/true);

    // Create a fixed M-step prior history of observed tokens so weights differ
    // substantially from uniform 0.5/0.5 (makes the negative control unmistakable).
    const std::array<size_t, 5> warmup_toks = {2, 2, 7, 2, 2};
    for (size_t wt : warmup_toks) {
        mixer_b.observe_token_from_matrix(wt, mat.data(), V);
    }

    // Snapshot weights right before draft round start.
    const auto w_round_start = mixer_b.weights();

    // Advance causally through M draft positions using deterministic context tokens
    // and verify the last position t+M against exact causal p_mix_{t+M}.
    const std::array<size_t, M> prefix_toks = {2, 7, 2};
    mixer_b.begin_spec_round();
    std::vector<double> p_target_b(V, 0.0);
    for (size_t m = 0; m < M; ++m) {
        mixer_b.predict_mix(mat.data(), V, p_target_b.data());
        if (m + 1 < M) {
            mixer_b.advance_spec_step_from_matrix(prefix_toks[m], mat.data(), V);
        }
    }

    // Independently compute exact causal p_mix_{t+M-1} via fresh sequential replay.
    FixedShareMixer ref_b(K, 64.0, true);
    for (size_t wt : warmup_toks) ref_b.observe_token_from_matrix(wt, mat.data(), V);
    for (size_t m = 0; m + 1 < M; ++m) ref_b.observe_token_from_matrix(prefix_toks[m], mat.data(), V);
    std::vector<double> p_mix_exact(V, 0.0);
    ref_b.predict_mix(mat.data(), V, p_mix_exact.data());

    std::vector<double> emp_b(V, 0.0);
    for (int i = 0; i < N_SAMPLES; ++i) {
        const size_t d = FixedShareMixer::sample_categorical(q_draft.data(), V, u01(rng));
        bool acc = false;
        const size_t y = FixedShareMixer::verify_draft_token(
            d, p_target_b.data(), q_draft.data(), V, u01(rng), u01(rng), acc);
        emp_b[y] += 1.0 / N_SAMPLES;
    }

    const double tvd_b = compute_tvd(emp_b, p_mix_exact);
    // Negative test: naive verify against p_LM while claiming target is p_mix.
    const double tvd_naive = compute_tvd(emp_a, p_mix_exact);

    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(5)
            << "TVD=" << tvd_b << ", w_inf=" << ref_b.weights()[1]
            << " (start=" << w_round_start[1] << ")";
        check(tvd_b < 0.015, "Contract B (Fixed-Share ON) TVD < 0.015 vs exact causal p_mix", oss.str());
    }
    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(5) << "TVD_naive=" << tvd_naive;
        check(tvd_naive > 0.10, "Negative test: naive verify vs p_LM breaks TVD > 0.10", oss.str());
    }
}

// ----------------------------------------------------------------------------
// Test 6: Herbster-Warmuth OOD Regret Bound (T = 4096, K = 5)
// ----------------------------------------------------------------------------
void test_herbster_warmuth_regret() {
    std::cout << "\n[Test 6] Herbster-Warmuth Fixed-Share(1/T) OOD Regret Bounds (T=4096, K=5)\n";

    constexpr int T = 4096;
    constexpr size_t K = 5;
    const double bound_stat = std::log(static_cast<double>(K)) + 1.0;
    const double bound_sw   = 2.0 * std::log(static_cast<double>(K)) + std::log(static_cast<double>(T)) + 1.0;

    auto run_seq = [&](bool regime_switch) {
        FixedShareMixer mixer(K, static_cast<double>(T), true);
        double loss_mix = 0.0;
        double loss_best = 0.0;
        std::array<double, K> p_exp{};
        for (int t = 0; t < T; ++t) {
            const bool in_repo = regime_switch && (t < T / 2);
            if (in_repo) {
                p_exp = {0.45, 0.55, 0.68, 0.78, 0.85};
            } else {
                // Adversarial OOD: all 4 inf-gram experts assign 1e-4 to true token.
                p_exp = {0.35, 1e-4, 1e-4, 1e-4, 1e-4};
            }
            const double p_m = mixer.observe_token(0, p_exp.data());
            loss_mix  += -std::log(p_m);
            loss_best += -std::log(in_repo ? p_exp[4] : p_exp[0]);
        }
        return std::make_pair(loss_mix - loss_best, mixer.weights()[0]);
    };

    const auto [reg_stat, w_lm_stat] = run_seq(false);
    const auto [reg_sw,   w_lm_sw]   = run_seq(true);

    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "regret=" << reg_stat << " <= " << bound_stat << ", final_w_LM=" << w_lm_stat;
        check(reg_stat <= bound_stat, "Stationary OOD regret <= ln(5) + 1.0 nats", oss.str());
    }
    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "regret=" << reg_sw << " <= " << bound_sw << ", final_w_LM=" << w_lm_sw;
        check(reg_sw <= bound_sw, "Mid-stream switch (S=1) regret <= 2*ln(5) + ln(4096) + 1.0 nats", oss.str());
    }
}

// ----------------------------------------------------------------------------
// Test 7: rollback_to_accepted exact state parity vs fresh sequential replay
// ----------------------------------------------------------------------------
void test_rollback_exact_parity() {
    std::cout << "\n[Test 7] rollback_to_accepted exact state parity vs fresh sequential replay\n";

    constexpr size_t K = 5;
    constexpr size_t M = 6;

    std::mt19937_64 rng(424242);
    std::uniform_real_distribution<double> dist(0.05, 0.95);

    std::array<std::array<double, K>, M> step_probs{};
    for (size_t m = 0; m < M; ++m) {
        for (size_t k = 0; k < K; ++k) {
            step_probs[m][k] = dist(rng);
        }
    }

    bool all_ok = true;
    double max_err = 0.0;

    for (size_t accepted = 0; accepted <= M; ++accepted) {
        // Speculative mixer: advance all M draft tokens, then roll back to `accepted`.
        FixedShareMixer spec(K, 512.0, true);
        spec.begin_spec_round();
        for (size_t m = 0; m < M; ++m) {
            spec.advance_spec_step(m, step_probs[m].data());
        }
        spec.rollback_to_accepted(accepted);

        // Fresh sequential replay of only the `accepted` prefix tokens.
        FixedShareMixer fresh(K, 512.0, true);
        for (size_t m = 0; m < accepted; ++m) {
            fresh.observe_token(m, step_probs[m].data());
        }

        for (size_t k = 0; k < K; ++k) {
            const double err = std::abs(spec.weights()[k] - fresh.weights()[k]);
            if (err > max_err) max_err = err;
            if (err != 0.0) all_ok = false; // bitwise-identical replay expected
        }
        if (spec.spec_history_size() != 0) all_ok = false;
    }

    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << "max_abs_err=" << max_err;
    check(all_ok, "rollback_to_accepted exact bitwise parity for accepted=0..M", oss.str());
}

// ----------------------------------------------------------------------------
// Test 8: Env resolver & default-off zero-overhead contract (NEFON_INFGRAM_DRAFTER=0)
// ----------------------------------------------------------------------------
void test_server_adapter_default_off() {
    std::cout << "\n[Test 8] parse_infgram_drafter_env() & default-off zero-overhead contract\n";

    using hf::nemochonk::InfGramProposal;
    using hf::nemochonk::InfGramRequestShadow;
    using hf::nemochonk::InfGramServerAdapter;
    using hf::nemochonk::append_infgram_timings_json;
    using hf::nemochonk::parse_infgram_drafter_env;

    // Default / falsy env values
    check(!parse_infgram_drafter_env(""), "env empty -> false");
    check(!parse_infgram_drafter_env("0"), "env '0' -> false");
    check(!parse_infgram_drafter_env("false"), "env 'false' -> false");
    check(!parse_infgram_drafter_env("FALSE"), "env 'FALSE' -> false");
    check(!parse_infgram_drafter_env("off"), "env 'off' -> false");
    check(!parse_infgram_drafter_env("no"), "env 'no' -> false");
    // Truthy env values
    check(parse_infgram_drafter_env("1"), "env '1' -> true");
    check(parse_infgram_drafter_env("true"), "env 'true' -> true");
    check(parse_infgram_drafter_env("TRUE"), "env 'TRUE' -> true");
    check(parse_infgram_drafter_env("On"), "env 'On' -> true");
    check(parse_infgram_drafter_env("yes"), "env 'yes' -> true");

    // Disabled adapter: zero ingest, zero allocations, zero queries, zero hits.
    InfGramServerAdapter off(false);
    check(!off.enabled(), "adapter reports disabled");
    auto corpus = make_synthetic_file(1234, 512, 100, 300);
    const auto st = off.ingest_tokens(corpus);
    check(st.ingested_tokens == 0 && st.total_tokens == 0 && st.epoch == 0,
          "disabled ingest is no-op");
    check(off.total_tokens() == 0 && off.bloom_bytes() == 0 &&
              off.num_pages() == 0 && off.total_entries() == 0,
          "disabled adapter holds zero memory/state");

    const auto prop = off.propose_next_token(corpus.data(), 32);
    check(prop.decision == InfGramProposal::Decision::Disabled,
          "disabled propose returns Decision::Disabled");

    std::vector<int64_t> hist(corpus.begin(), corpus.begin() + 64);
    InfGramRequestShadow shadow;
    shadow.prepare_next(off, hist.data(), hist.size());
    shadow.verify_actual(hist[0]);
    check(shadow.queries == 0 && shadow.hits == 0 && shadow.ood_skips == 0 && shadow.hit_rate() == 0.0,
          "disabled shadow records zero queries/hits/skips");

    // Timings JSON stays 100% unchanged when queries == 0.
    nlohmann::json timings = {{"prompt_ms", 1.5}, {"decode_ms", 2.5}};
    append_infgram_timings_json(timings, 0, 0, 0, 0.0);
    check(!timings.contains("infgram_queries") && !timings.contains("infgram_hits") &&
              !timings.contains("infgram_ood_skips") && !timings.contains("infgram_hit_rate"),
          "timings JSON omits infgram_* keys when queries == 0");

    // Test actual env read path (default unset/0) using hf::env::set/unset.
    const char* prev_ms = std::getenv("MEGASLOT_INFGRAM_DRAFTER");
    const char* prev_nf = std::getenv("NEFON_INFGRAM_DRAFTER");
    const std::string saved_ms = prev_ms ? prev_ms : "";
    const std::string saved_nf = prev_nf ? prev_nf : "";
    hf::env::set("NEFON_INFGRAM_DRAFTER", "0");
    check(!parse_infgram_drafter_env(), "hf::env NEFON_INFGRAM_DRAFTER=0 -> false");
    hf::env::set("NEFON_INFGRAM_DRAFTER", "1");
    check(parse_infgram_drafter_env(), "hf::env NEFON_INFGRAM_DRAFTER=1 -> true");
    if (prev_ms) hf::env::set("MEGASLOT_INFGRAM_DRAFTER", saved_ms.c_str());
    else unsetenv("MEGASLOT_INFGRAM_DRAFTER");
    if (prev_nf) hf::env::set("NEFON_INFGRAM_DRAFTER", saved_nf.c_str());
    else unsetenv("NEFON_INFGRAM_DRAFTER");
}

// ----------------------------------------------------------------------------
// Test 9: Enabled server adapter — hit rate >= 0.70, OOD prefilter, RCU & eviction
// ----------------------------------------------------------------------------
void test_server_adapter_enabled_shadow_and_rcu() {
    std::cout << "\n[Test 9] Enabled InfGramServerAdapter (hit rate, OOD skip, RCU, eviction)\n";

    using hf::nemochonk::InfGramProposal;
    using hf::nemochonk::InfGramRequestShadow;
    using hf::nemochonk::InfGramServerAdapter;

    InfGramServerAdapter::Config cfg;
    cfg.max_corpus_tokens = 2048;
    cfg.max_file_slots = 4;
    cfg.compact_delta_tokens = 1024;
    cfg.initial_bloom_keys = 4096;
    InfGramServerAdapter adapter(true, cfg);
    check(adapter.enabled(), "adapter reports enabled");

    // Build a synthetic code/text corpus with unique deterministic pattern.
    auto code_corpus = make_synthetic_file(20260715ULL, 400, 1000, 4000);
    const auto st1 = adapter.ingest_tokens(code_corpus, /*explicit_file_id=*/1);
    check(st1.ingested_tokens == 400 && st1.total_tokens == 400 && st1.epoch >= 1,
          "initial corpus ingest succeeded",
          "total=" + std::to_string(st1.total_tokens) + ", ms=" + std::to_string(st1.update_ms));

    // Replay a repeated suffix from code_corpus through InfGramRequestShadow.
    std::vector<int64_t> hist(code_corpus.begin() + 50, code_corpus.begin() + 82);
    InfGramRequestShadow shadow;
    shadow.prepare_next(adapter, hist.data(), hist.size());
    for (size_t i = 82; i < 200; ++i) {
        const int64_t actual = static_cast<int64_t>(code_corpus[i]);
        shadow.verify_actual(actual);
        hist.push_back(actual);
        shadow.prepare_next(adapter, hist.data(), hist.size());
    }
    std::ostringstream hr_oss;
    hr_oss << std::fixed << std::setprecision(4)
           << "queries=" << shadow.queries << ", hits=" << shadow.hits
           << ", ood_skips=" << shadow.ood_skips << ", hit_rate=" << shadow.hit_rate();
    check(shadow.queries == 118 && shadow.hit_rate() >= 0.70 && shadow.ood_skips == 0,
          "repeated suffix hit rate >= 0.70", hr_oss.str());

    // OOD prefilter skips unrelated queries (token space disjoint from [1000, 5000)).
    std::mt19937_64 rng(888888ULL);
    uint64_t ood_total = 1000;
    uint64_t ood_skipped = 0;
    uint64_t ood_false_hits = 0;
    std::vector<uint32_t> ood_ctx(32);
    for (uint64_t q = 0; q < ood_total; ++q) {
        for (uint32_t& t : ood_ctx) {
            t = 90000u + static_cast<uint32_t>(rng() % 30000u);
        }
        const auto p = adapter.propose_next_token(ood_ctx.data(), ood_ctx.size());
        if (p.decision == InfGramProposal::Decision::OodSkip) ++ood_skipped;
        if (p.decision == InfGramProposal::Decision::Hit) ++ood_false_hits;
    }
    const double ood_skip_pct = 100.0 * static_cast<double>(ood_skipped) / static_cast<double>(ood_total);
    std::ostringstream ood_oss;
    ood_oss << std::fixed << std::setprecision(2)
            << "skip_rate=" << ood_skip_pct << "%, false_hits=" << ood_false_hits;
    check(ood_skip_pct >= 98.0 && ood_false_hits == 0,
          "OOD prefilter skips >= 98% unrelated queries with 0 false hits", ood_oss.str());

    // Incremental RCU update visibility under concurrent reader thread.
    auto delta_new = make_synthetic_file(314159ULL, 250, 20000, 4000);
    std::atomic<bool> stop_r{false};
    std::atomic<uint64_t> reads{0};
    std::thread reader([&]() {
        while (!stop_r.load(std::memory_order_relaxed)) {
            (void)adapter.propose_next_token(code_corpus.data() + 100, 32);
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });
    const auto st2 = adapter.ingest_tokens(delta_new, /*explicit_file_id=*/2);
    stop_r.store(true, std::memory_order_relaxed);
    reader.join();

    const auto p_new = adapter.propose_next_token(delta_new.data() + 60, 32);
    check(st2.epoch > st1.epoch &&
              p_new.decision == InfGramProposal::Decision::Hit &&
              p_new.proposed_token == delta_new[92],
          "incremental RCU update immediately visible to readers",
          "epoch=" + std::to_string(st2.epoch) + ", scale=" + std::to_string(p_new.matched_scale) +
          ", concurrent_reads=" + std::to_string(reads.load()));

    // Tombstone invalidation: file 1 old k-grams no longer hit.
    adapter.tombstone_file(1);
    const auto p_tomb = adapter.propose_next_token(code_corpus.data() + 100, 32);
    check(p_tomb.decision != InfGramProposal::Decision::Hit,
          "tombstoned file 1 no longer returns Hit");

    // Bounded slot eviction & corpus cap enforcement (max_file_slots = 4).
    for (uint16_t fid = 10; fid <= 16; ++fid) {
        auto f = make_synthetic_file(5000ULL + fid, 300, 40000u + fid * 5000u, 2000);
        (void)adapter.ingest_tokens(f, fid);
    }
    check(adapter.total_tokens() <= cfg.max_corpus_tokens && adapter.total_tokens() == 1200,
          "bounded max_file_slots=4 evicts oldest files cleanly",
          "total_tokens=" + std::to_string(adapter.total_tokens()));
}

// ----------------------------------------------------------------------------
// Test 10: InfGram ingest request/response & timings JSON helpers
// ----------------------------------------------------------------------------
void test_infgram_json_helpers() {
    std::cout << "\n[Test 10] InfGram JSON request/response & timings helpers\n";

    using hf::nemochonk::InfGramIngestRequest;
    using hf::nemochonk::InfGramIngestStats;
    using hf::nemochonk::append_infgram_timings_json;
    using hf::nemochonk::build_infgram_disabled_response_json;
    using hf::nemochonk::build_infgram_ingest_response_json;
    using hf::nemochonk::parse_infgram_ingest_request_json;

    InfGramIngestRequest req;
    std::string err;

    // Valid token_ids request
    check(parse_infgram_ingest_request_json(
              R"({"token_ids":[10,20,30,40,50],"file_id":7,"stride":2})", req, err) &&
              !req.has_text && req.token_ids.size() == 5 && req.file_id == 7 && req.stride == 2,
          "parse valid token_ids JSON");

    // Valid text request
    check(parse_infgram_ingest_request_json(
              R"({"text":"int main() { return 0; }"})", req, err) &&
              req.has_text && req.text == "int main() { return 0; }" && req.file_id == 0 && req.stride == 1,
          "parse valid text JSON");

    // Invalid requests
    check(!parse_infgram_ingest_request_json("{bad json", req, err), "reject malformed JSON");
    check(!parse_infgram_ingest_request_json("[]", req, err), "reject non-object JSON");
    check(!parse_infgram_ingest_request_json("{}", req, err), "reject missing text/token_ids");
    check(!parse_infgram_ingest_request_json(R"({"token_ids":[]})", req, err), "reject empty token_ids");
    check(!parse_infgram_ingest_request_json(R"({"token_ids":[-1,5]})", req, err), "reject negative token_id");
    check(!parse_infgram_ingest_request_json(R"({"text":""})", req, err), "reject empty text");
    check(!parse_infgram_ingest_request_json(R"({"text":"ok","file_id":70000})", req, err), "reject out-of-range file_id");
    check(!parse_infgram_ingest_request_json(R"({"text":"ok","stride":0})", req, err), "reject zero stride");

    // Response builders
    InfGramIngestStats st{256, 1024, 1.25, 3, 7};
    const auto ok_j = build_infgram_ingest_response_json(st);
    check(ok_j.value("status", "") == "ok" &&
              ok_j.value("ingested_tokens", 0u) == 256u &&
              ok_j.value("total_tokens", 0u) == 1024u &&
              std::abs(ok_j.value("update_ms", 0.0) - 1.25) < 1e-9 &&
              ok_j.value("epoch", 0u) == 3u &&
              ok_j.value("file_id", 0u) == 7u,
          "build_infgram_ingest_response_json fields match");

    const auto dis_j = build_infgram_disabled_response_json();
    check(dis_j.value("status", "") == "disabled" && dis_j.contains("error"),
          "build_infgram_disabled_response_json fields match");

    // Timings helper emits keys ONLY when queries > 0
    nlohmann::json t0 = {{"prompt_ms", 1.0}};
    append_infgram_timings_json(t0, 0, 0, 0, 0.0);
    check(t0.size() == 1, "append_infgram_timings_json no-op when queries == 0");

    nlohmann::json t1 = {{"prompt_ms", 1.0}};
    append_infgram_timings_json(t1, 100, 82, 5, 0.82);
    check(t1.value("infgram_queries", 0u) == 100u &&
              t1.value("infgram_hits", 0u) == 82u &&
              t1.value("infgram_ood_skips", 0u) == 5u &&
              std::abs(t1.value("infgram_hit_rate", 0.0) - 0.82) < 1e-9,
          "append_infgram_timings_json populates all 4 fields when queries > 0");
}

// ----------------------------------------------------------------------------
// Test 11: R10-6 uint32_t file_id (>65,535) & O(|diff|) RCU Delta Overlay
// ----------------------------------------------------------------------------
void test_u32_file_id_and_rcu_overlay() {
    std::cout << "\n[Test 11] R10-6 uint32_t file_id (>65,535) & O(|diff|) RCU Delta Overlay\n";

    static_assert(sizeof(ContinuationSlot) == 256, "ContinuationSlot must remain 256 bytes");
    static_assert(sizeof(ContinuationPage) == 4096, "ContinuationPage must remain 4096 bytes");
    static_assert(sizeof(ContinuationSlot::file_id) == sizeof(uint32_t), "file_id must be uint32_t");
    check(sizeof(ContinuationSlot::file_id) == 4 && sizeof(ContinuationSlot) == 256,
          "ContinuationSlot::file_id upgraded to uint32_t with exact 256B layout");

    constexpr uint32_t kFidBaseA = 70000u;       // > uint16_t max (65,535)
    constexpr uint32_t kFidBaseB = 120000u;      // 100M-token repo target file count
    constexpr uint32_t kFidHuge  = 0x12345678u;  // arbitrary 32-bit file_id

    auto fa = make_synthetic_file(70001, 200, 1000, 5000);
    auto fb = make_synthetic_file(120001, 200, 10000, 5000);
    auto fc_old = make_synthetic_file(90001, 150, 20000, 5000);
    auto fc_new = make_synthetic_file(90002, 150, 30000, 5000);
    auto fc_v3  = make_synthetic_file(90003, 150, 40000, 5000);

    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> files;
    files.emplace_back(kFidBaseA, fa);
    files.emplace_back(kFidBaseB, fb);
    files.emplace_back(kFidHuge,  fc_old);

    const std::string disk_path =
        (std::filesystem::temp_directory_path() / "test_infgram_u32_4k.bin").string();

    InfGramIndex idx;
    idx.build(files, disk_path);

    // Base lookup preserves full uint32_t file_id across disk serialization.
    ContinuationSlot sa{}, sb{}, sc{};
    int dr = 0;
    const bool ha = idx.query_position(fa.data() + 50, 32, sa, &dr, false);
    const bool hb = idx.query_position(fb.data() + 50, 32, sb, &dr, false);
    const bool hc = idx.query_position(fc_old.data() + 50, 32, sc, &dr, false);
    check(ha && sa.file_id == kFidBaseA &&
              hb && sb.file_id == kFidBaseB &&
              hc && sc.file_id == kFidHuge,
          "uint32_t file_ids (>65,535) round-trip intact through 4 KiB disk pages",
          "a=" + std::to_string(sa.file_id) + ", b=" + std::to_string(sb.file_id) +
          ", c=" + std::to_string(sc.file_id));

    // Distinct high file_ids sharing lower 16 bits MUST NOT collide on tombstone!
    constexpr uint32_t kFidAliasLo = kFidBaseA + 65536u; // same low 16 bits as 70000
    auto f_alias = make_synthetic_file(135537, 160, 50000, 5000);
    idx.apply_delta_overlay_update(kFidAliasLo, f_alias, 1);
    check(idx.delta_is_overlay() && idx.delta_chain_depth() == 1,
          "overlay publish creates depth-1 O(|diff|) delta node");

    // Repeated overlay edits on kFidHuge invalidate prior versions without copying old maps.
    idx.apply_delta_overlay_update(kFidHuge, fc_new, 1);
    idx.apply_delta_overlay_update(kFidHuge, fc_v3, 1);
    ContinuationSlot s_old{}, s_new{}, s_v3{}, s_alias{};
    check(!idx.query_position(fc_old.data() + 50, 32, s_old, &dr, false),
          "overlay tombstones base kFidHuge 32-gram");
    check(!idx.query_position(fc_new.data() + 50, 32, s_new, &dr, false),
          "newer overlay shadows prior overlay edit of same file_id");
    check(idx.query_position(fc_v3.data() + 50, 32, s_v3, &dr, false) && s_v3.file_id == kFidHuge,
          "latest overlay edit of kFidHuge visible with exact uint32_t file_id");

    // Tombstoning kFidAliasLo must NOT tombstone kFidBaseA (same low 16 bits!).
    idx.tombstone_file_overlay(kFidAliasLo);
    check(!idx.query_position(f_alias.data() + 40, 32, s_alias, &dr, false),
          "tombstoned kFidAliasLo no longer hits");
    check(idx.query_position(fa.data() + 50, 32, sa, &dr, false) && sa.file_id == kFidBaseA,
          "kFidBaseA unaffected by tombstone of kFidBaseA+65536 (no uint16 truncation)");

    // Bounded overlay chain depth + automatic flattening across > kMaxOverlayDepth edits.
    std::atomic<bool> stop_r{false};
    std::atomic<uint64_t> reads{0};
    std::thread reader([&]() {
        ContinuationSlot s{};
        int r = 0;
        while (!stop_r.load(std::memory_order_relaxed)) {
            (void)idx.query_position(fb.data() + 50, 32, s, &r, false);
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });

    bool depth_bounded = true;
    std::vector<uint32_t> last_toks;
    for (uint32_t step = 0; step < InfGramIndex::kMaxOverlayDepth + 20; ++step) {
        const uint32_t fid = 200000u + step;
        auto f = make_synthetic_file(500000ULL + step, 64, 70000u + step * 200u, 100);
        idx.apply_delta_overlay_update(fid, f, 1);
        if (idx.delta_chain_depth() > InfGramIndex::kMaxOverlayDepth) {
            depth_bounded = false;
        }
        if (step == InfGramIndex::kMaxOverlayDepth + 19) last_toks = std::move(f);
    }

    stop_r.store(true, std::memory_order_relaxed);
    reader.join();

    ContinuationSlot s_last{}, s_tomb_check{};
    check(depth_bounded, "overlay chain depth strictly <= kMaxOverlayDepth",
          "final_depth=" + std::to_string(idx.delta_chain_depth()) +
          ", concurrent_reads=" + std::to_string(reads.load()));
    check(idx.query_position(last_toks.data() + 10, 32, s_last, &dr, false) &&
              s_last.file_id == 200000u + InfGramIndex::kMaxOverlayDepth + 19,
          "latest post-flatten uint32_t entry visible");
    check(!idx.query_position(fc_old.data() + 50, 32, s_tomb_check, &dr, false) &&
              !idx.query_position(f_alias.data() + 40, 32, s_tomb_check, &dr, false),
          "tombstones persist across automatic overlay flattening (zero resurrection)");

    // Explicit compact_delta_overlays resets depth to 0 and preserves exact results.
    idx.compact_delta_overlays();
    check(!idx.delta_is_overlay() && idx.delta_chain_depth() == 0,
          "compact_delta_overlays flattens to root snapshot");
    check(idx.query_position(fb.data() + 50, 32, sb, &dr, false) && sb.file_id == kFidBaseB &&
              !idx.query_position(fc_old.data() + 50, 32, s_tomb_check, &dr, false) &&
              idx.query_position(last_toks.data() + 10, 32, s_last, &dr, false),
          "post-compaction lookup parity exact");

    idx.close_disk();
    std::error_code ec;
    std::filesystem::remove(disk_path, ec);
}

} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << "test_infgram_drafter_cpu — Paket #5 Problem 5 (CPU-Only, 0% GPU)\n";
    std::cout << "====================================================================\n";

    test_multiscale_and_disk_parity();
    test_lsm_delta_and_tombstone();
    test_ood_prefilter();
    test_contracts_a_and_b_tvd();
    test_herbster_warmuth_regret();
    test_rollback_exact_parity();
    test_server_adapter_default_off();
    test_server_adapter_enabled_shadow_and_rcu();
    test_infgram_json_helpers();
    test_u32_file_id_and_rcu_overlay();

    std::cout << "\n====================================================================\n";
    std::cout << "SUMMARY: " << g_passed << " passed, " << g_failed << " failed\n";
    std::cout << "====================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
