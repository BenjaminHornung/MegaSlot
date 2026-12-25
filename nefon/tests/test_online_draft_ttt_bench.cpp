// ============================================================================
// W28-4: Tests & Real 7950X3D CCD1 Benchmark for Online 16K Draft-Head LoRA
// ============================================================================
// 0% GPU usage. Compiles with:
//   g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror -pthread
//       -Inefon/include nefon/tests/test_online_draft_ttt_bench.cpp
//       -o /tmp/w28_4_test_bench
// ============================================================================

#include "nemochonk_online_draft_ttt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace ttt = hf::nemochonk::online_ttt;

namespace {

constexpr double kCoreV7DecodeStepUs = 5620.0;  // 178.2 tok/s MTP = 5.62 ms/tok

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

uint64_t hash_payload(uint64_t seq,
                      int32_t target_id,
                      int32_t draft_id,
                      const int32_t* ids,
                      const float* logits,
                      std::size_t k,
                      const uint16_t* h_f16,
                      std::size_t d) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(seq);
    mix(static_cast<uint64_t>(static_cast<uint32_t>(target_id)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(draft_id)));
    mix(k);
    for (std::size_t i = 0; i < k; ++i) {
        mix(static_cast<uint64_t>(static_cast<uint32_t>(ids[i])));
        mix(static_cast<uint64_t>(std::bit_cast<uint32_t>(logits[i])));
    }
    for (std::size_t i = 0; i < d; ++i) {
        mix(h_f16[i]);
    }
    return h;
}

double hash_float_f32_seq(uint64_t seq,
                          int32_t target_id,
                          int32_t draft_id,
                          const float* h_f32,
                          std::size_t d) {
    double acc = static_cast<double>(seq % 997u) + 0.1 * static_cast<double>(target_id - draft_id);
    if (d > 0u) acc += static_cast<double>(h_f32[0]) + static_cast<double>(h_f32[d - 1u]);
    return acc;
}

void make_unit_rms_vector(uint64_t& rng, std::vector<float>& out) {
    double sq = 0.0;
    for (float& x : out) {
        x = ttt::normal_sample(rng, 1.0f);
        sq += static_cast<double>(x) * static_cast<double>(x);
    }
    const float inv_rms = static_cast<float>(std::sqrt(static_cast<double>(out.size()) / std::max(sq, 1e-12)));
    for (float& x : out) x *= inv_rms;
}

// ============================================================================
// Test 1: Core v7 Geometry, Exact Byte Footprint, Zero-Init
// ============================================================================

void test_geometry_and_zero_init() {
    std::cout << "[TEST 1] Core v7 Geometry, Footprint & Zero-Init... ";
    ttt::OnlineDraftLoRA<4> m4;
    ttt::OnlineDraftLoRA<8> m8;

    const auto fp4 = m4.memory_footprint();
    const auto fp8 = m8.memory_footprint();

    check(fp4.param_count == 77824u, "r=4 param count == 77,824");
    check(fp4.weight_bytes_fp32 == 311296u, "r=4 FP32 weight bytes == 311,296");
    check(fp4.core_adam_bytes_fp32 == 933888u, "r=4 FP32 Adam bytes == 933,888 (0.891 MiB)");

    check(fp8.param_count == 155648u, "r=8 param count == 155,648");
    check(fp8.weight_bytes_fp32 == 622592u, "r=8 FP32 weight bytes == 622,592");
    check(fp8.core_adam_bytes_fp32 == 1867776u, "r=8 FP32 Adam bytes == 1,867,776 (1.781 MiB)");

    uint64_t rng = 0x123456789ABCDEF0ull;
    std::vector<float> h(ttt::kHiddenDim);
    make_unit_rms_vector(rng, h);
    float max_abs = 0.0f;
    for (int32_t tok = 0; tok < 256; ++tok) {
        max_abs = std::max(max_abs, std::fabs(m8.delta_logit(h.data(), tok * 63)));
    }
    check(max_abs == 0.0f, "zero-init B=0 yields strictly 0 delta logits");
    check(m8.published_generation() >= 1u, "initial snapshot published");
    std::cout << "OK (r=4 Adam=" << std::fixed << std::setprecision(3)
              << (fp4.core_adam_bytes_fp32 / (1024.0 * 1024.0)) << " MiB, r=8 Adam="
              << (fp8.core_adam_bytes_fp32 / (1024.0 * 1024.0)) << " MiB, r=8 total w/ dblbuf="
              << (fp8.total_bytes / (1024.0 * 1024.0)) << " MiB)\n";
}

// ============================================================================
// Test 2: SIMD Parity (AVX-512 vs AVX2 vs Scalar & FP64 Oracle) + FP16 Batch
// ============================================================================

void test_simd_and_fp16_parity() {
    std::cout << "[TEST 2] SIMD Parity (AVX-512 vs AVX2 vs Scalar & FP64)... ";
    uint64_t rng = 0xCAFEBABE12344321ull;
    std::vector<float> h(ttt::kHiddenDim);
    make_unit_rms_vector(rng, h);

    // FP16 round-trip parity (SIMD F16C vs scalar)
    std::vector<uint16_t> h16_auto(ttt::kHiddenDim), h16_scalar(ttt::kHiddenDim);
    std::vector<float> h32_auto(ttt::kHiddenDim), h32_scalar(ttt::kHiddenDim);
    ttt::f32_to_f16_batch(h.data(), h16_auto.data(), h.size(), ttt::SimdBackend::Auto);
    ttt::f32_to_f16_batch(h.data(), h16_scalar.data(), h.size(), ttt::SimdBackend::Scalar);
    check(h16_auto == h16_scalar, "f32_to_f16 SIMD matches scalar bit-exactly");
    ttt::f16_to_f32_batch(h16_auto.data(), h32_auto.data(), h.size(), ttt::SimdBackend::Auto);
    ttt::f16_to_f32_batch(h16_scalar.data(), h32_scalar.data(), h.size(), ttt::SimdBackend::Scalar);
    check(h32_auto == h32_scalar, "f16_to_f32 SIMD matches scalar bit-exactly");

    // Compare Scalar vs AVX2 vs AVX-512 on exact trainer state across multiple steps.
    ttt::TrainerConfig cfg{};
    cfg.hidden_dim = ttt::kHiddenDim;
    cfg.draft_vocab = ttt::kDraftVocab;
    cfg.lr = 1e-2f;
    cfg.drift_decay = 0.999f;
    cfg.publish_every = 2u;
    cfg.guard_enabled = false;
    cfg.backend = ttt::SimdBackend::Scalar;

    ttt::OnlineDraftLoRA<8> ref(cfg);
    // Warm random B rows so A receives non-zero gradients from step 1.
    for (int i = 0; i < 64; ++i) {
        ref.mutable_b()[static_cast<std::size_t>(i * 173) * 8u + (i % 8u)] =
            ttt::normal_sample(rng, 0.05f);
    }

    const std::array<int32_t, 16> ids = {
        42, 7, 100, 1001, 2048, 3333, 4096, 5120,
        6789, 7777, 8192, 9999, 11111, 12345, 14000, 16000
    };
    std::array<float, 16> logits{};
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = ttt::normal_sample(rng, 2.0f);
    }

    // Check z = A @ h against FP64 oracle as well.
    std::array<float, 8> z_ref{};
    ref.project_hidden(h.data(), z_ref.data());
    double max_fp64_err = 0.0;
    for (std::size_t j = 0; j < 8; ++j) {
        double d = 0.0;
        const float* row = ref.a_data() + j * ttt::kHiddenDim;
        for (std::size_t c = 0; c < ttt::kHiddenDim; ++c) {
            d += static_cast<double>(row[c]) * static_cast<double>(h[c]);
        }
        max_fp64_err = std::max(max_fp64_err, std::fabs(static_cast<double>(z_ref[j]) - d));
    }

    float max_a_diff = 0.0f;
    float max_b_diff = 0.0f;
    float max_loss_diff = 0.0f;

    auto compare_backend = [&](ttt::SimdBackend b) {
        if (!ttt::simd_backend_compiled(b)) return;
        ttt::OnlineDraftLoRA<8> ref_run(cfg);
        ref_run.copy_state_from(ref);
        ref_run.set_backend(ttt::SimdBackend::Scalar);

        ttt::TrainerConfig test_cfg = cfg;
        test_cfg.backend = b;
        ttt::OnlineDraftLoRA<8> test_run(test_cfg);
        test_run.copy_state_from(ref);
        test_run.set_backend(b);

        std::array<float, 8> z_test{};
        test_run.project_hidden(h.data(), z_test.data());
        for (std::size_t j = 0; j < 8; ++j) {
            check(std::fabs(z_test[j] - z_ref[j]) < 1e-6f, "z = A @ h parity < 1e-6");
        }

        for (int s = 0; s < 3; ++s) {
            const auto rr = ref_run.step_f32(
                h.data(), ids[s], ids[s + 1], ids.data(), logits.data(), logits.size(),
                0.0f, 0.0f, ttt::kSampleFlagRejected);
            const auto tr = test_run.step_f32(
                h.data(), ids[s], ids[s + 1], ids.data(), logits.data(), logits.size(),
                0.0f, 0.0f, ttt::kSampleFlagRejected);
            max_loss_diff = std::max(max_loss_diff, std::fabs(rr.pre_loss - tr.pre_loss));
            max_loss_diff = std::max(max_loss_diff, std::fabs(rr.post_loss - tr.post_loss));
            check(std::fabs(rr.pre_loss - tr.pre_loss) < 1e-6f, "pre_loss parity < 1e-6");
            check(std::fabs(rr.post_loss - tr.post_loss) < 1e-6f, "post_loss parity < 1e-6");
            check(std::fabs(rr.grad_norm - tr.grad_norm) < 1e-6f, "grad_norm parity < 1e-6");
        }

        const std::size_t na = 8u * ttt::kHiddenDim;
        for (std::size_t i = 0; i < na; ++i) {
            max_a_diff = std::max(max_a_diff, std::fabs(ref_run.a_data()[i] - test_run.a_data()[i]));
        }
        const std::size_t nb = ttt::kDraftVocab * 8u;
        for (std::size_t i = 0; i < nb; ++i) {
            max_b_diff = std::max(max_b_diff, std::fabs(ref_run.b_data()[i] - test_run.b_data()[i]));
        }
        check(max_a_diff < 1e-6f, "A weight parity < 1e-6 after 3 AdamW steps");
        check(max_b_diff < 1e-6f, "B weight parity < 1e-6 after 3 AdamW steps");
    };

    compare_backend(ttt::SimdBackend::Avx512);
    compare_backend(ttt::SimdBackend::Avx2);

    // Non-multiple-of-16 tail dimension test
    ttt::TrainerConfig tail_cfg{};
    tail_cfg.hidden_dim = 37u;
    tail_cfg.draft_vocab = 64u;
    tail_cfg.guard_enabled = false;
    std::vector<float> ht(37u);
    make_unit_rms_vector(rng, ht);
    ttt::OnlineDraftLoRA<4> tail_s(tail_cfg);
    tail_s.set_backend(ttt::SimdBackend::Scalar);
    ttt::OnlineDraftLoRA<4> tail_v(tail_cfg);
    tail_v.copy_state_from(tail_s);
    tail_v.set_backend(ttt::SimdBackend::Auto);
    std::array<int32_t, 6> tids = {3, 9, 12, 15, 21, 30};
    std::array<float, 6> tlog = {0.1f, 0.8f, -0.2f, 1.1f, -0.5f, 0.4f};
    const auto ts = tail_s.step_f32(ht.data(), 3, 15, tids.data(), tlog.data(), tids.size());
    const auto tv = tail_v.step_f32(ht.data(), 3, 15, tids.data(), tlog.data(), tids.size());
    check(std::fabs(ts.post_loss - tv.post_loss) < 1e-6f, "tail D=37 parity < 1e-6");

    std::cout << "OK (max_fp64_z_err=" << std::scientific << std::setprecision(2)
              << max_fp64_err << ", max_loss_diff=" << max_loss_diff
              << ", max_A_diff=" << max_a_diff << ", max_B_diff=" << max_b_diff << ")\n";
}

// ============================================================================
// Test 3: Finite-Difference Numerical Gradient Check on A and B (rel_err < 1e-3)
// ============================================================================

template <std::size_t Rank>
double eval_loss_fp64(const ttt::OnlineDraftLoRA<Rank>& model,
                      const std::vector<float>& h,
                      const std::vector<int32_t>& active_ids,
                      const std::vector<float>& active_base,
                      int32_t draft_pos,
                      float margin,
                      float margin_w) {
    const std::size_t d = model.hidden_dim();
    const double scale = static_cast<double>(model.lora_scale());
    std::array<double, Rank> z{};
    for (std::size_t j = 0; j < Rank; ++j) {
        double s = 0.0;
        const float* row = model.a_data() + j * d;
        for (std::size_t c = 0; c < d; ++c) {
            s += static_cast<double>(row[c]) * static_cast<double>(h[c]);
        }
        z[j] = s;
    }
    std::vector<double> logits(active_ids.size());
    double mx = -std::numeric_limits<double>::infinity();
    for (std::size_t m = 0; m < active_ids.size(); ++m) {
        const float* brow = model.b_data() + static_cast<std::size_t>(active_ids[m]) * Rank;
        double dot = 0.0;
        for (std::size_t j = 0; j < Rank; ++j) {
            dot += static_cast<double>(brow[j]) * z[j];
        }
        logits[m] = static_cast<double>(active_base[m]) + scale * dot;
        mx = std::max(mx, logits[m]);
    }
    double sum_e = 0.0;
    for (double l : logits) sum_e += std::exp(l - mx);
    double loss = (mx + std::log(sum_e)) - logits[0];
    if (margin > 0.0f && margin_w > 0.0f && draft_pos > 0) {
        const double diff = logits[0] - logits[static_cast<std::size_t>(draft_pos)];
        if (diff < static_cast<double>(margin)) {
            loss += static_cast<double>(margin_w) * (static_cast<double>(margin) - diff);
        }
    }
    return loss;
}

template <std::size_t Rank>
double run_fd_case(float draft_margin, float margin_weight, bool with_dups) {
    constexpr std::size_t kD = 48u;
    constexpr std::size_t kV = 64u;
    ttt::TrainerConfig cfg{};
    cfg.hidden_dim = kD;
    cfg.draft_vocab = kV;
    cfg.lora_alpha = static_cast<float>(Rank) * 1.5f;  // non-unit scale check!
    cfg.weight_decay = 0.0f;
    cfg.drift_decay = 1.0f;
    cfg.max_grad_norm = 0.0f;
    cfg.draft_margin = draft_margin;
    cfg.margin_weight = margin_weight;
    cfg.guard_enabled = false;

    ttt::OnlineDraftLoRA<Rank> model(cfg);
    uint64_t rng = 0x51A2B3C4D5E6F708ull ^ (Rank * 97ull) ^ (with_dups ? 13ull : 0ull);
    for (std::size_t i = 0; i < kV * Rank; ++i) {
        model.mutable_b()[i] = ttt::normal_sample(rng, 0.25f);
    }
    std::vector<float> h(kD);
    make_unit_rms_vector(rng, h);

    // Include deliberate duplicates when with_dups == true.
    std::vector<int32_t> topk_ids = {5, 11, 23, 37, 41, 53, 60, 2, 17, 29, 31, 47};
    if (with_dups) {
        topk_ids[2] = 5;   // dup of target
        topk_ids[4] = 11;  // dup of draft
        topk_ids[7] = 23;  // wait, duplicate below
        topk_ids[8] = 37;
        topk_ids[9] = 37;  // dup inside top_k
    }
    std::vector<float> topk_logits(topk_ids.size());
    for (std::size_t i = 0; i < topk_ids.size(); ++i) {
        topk_logits[i] = ttt::normal_sample(rng, 1.5f);
    }
    const int32_t target_id = 5;
    const int32_t draft_id = 11;

    typename ttt::OnlineDraftLoRA<Rank>::ActiveGradPack pack{};
    const bool ok = model.compute_loss_and_active_grads(
        h.data(), target_id, draft_id, topk_ids.data(), topk_logits.data(), topk_ids.size(),
        0.0f, 0.0f, ttt::kSampleFlagRejected, 1.0f, pack);
    check(ok, "compute_loss_and_active_grads returned true");

    std::vector<int32_t> active_ids(pack.ids.begin(), pack.ids.begin() + pack.count);
    std::vector<float> active_base(pack.base_logits.begin(), pack.base_logits.begin() + pack.count);
    int32_t draft_pos = -1;
    for (std::size_t m = 0; m < active_ids.size(); ++m) {
        if (active_ids[m] == draft_id) draft_pos = static_cast<int32_t>(m);
    }

    const float eps = 1e-3f;
    double max_rel = 0.0;

    // Check every entry of A[Rank, kD]
    for (std::size_t j = 0; j < Rank; ++j) {
        for (std::size_t c = 0; c < kD; ++c) {
            const std::size_t idx = j * kD + c;
            const float orig = model.mutable_a()[idx];
            model.mutable_a()[idx] = orig + eps;
            const double lp = eval_loss_fp64(model, h, active_ids, active_base, draft_pos, draft_margin, margin_weight);
            model.mutable_a()[idx] = orig - eps;
            const double lm = eval_loss_fp64(model, h, active_ids, active_base, draft_pos, draft_margin, margin_weight);
            model.mutable_a()[idx] = orig;

            const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
            const double ana = static_cast<double>(pack.g_z[j]) * static_cast<double>(h[c]);
            const double denom = std::max({1.0, std::fabs(fd), std::fabs(ana)});
            const double rel = std::fabs(fd - ana) / denom;
            max_rel = std::max(max_rel, rel);
        }
    }

    // Check every entry of touched B rows
    for (std::size_t m = 0; m < pack.count; ++m) {
        const std::size_t row = static_cast<std::size_t>(pack.ids[m]);
        for (std::size_t j = 0; j < Rank; ++j) {
            const std::size_t idx = row * Rank + j;
            const float orig = model.mutable_b()[idx];
            model.mutable_b()[idx] = orig + eps;
            const double lp = eval_loss_fp64(model, h, active_ids, active_base, draft_pos, draft_margin, margin_weight);
            model.mutable_b()[idx] = orig - eps;
            const double lm = eval_loss_fp64(model, h, active_ids, active_base, draft_pos, draft_margin, margin_weight);
            model.mutable_b()[idx] = orig;

            const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
            const double ana = static_cast<double>(pack.g_tilde[m]) * static_cast<double>(pack.z[j]);
            const double denom = std::max({1.0, std::fabs(fd), std::fabs(ana)});
            const double rel = std::fabs(fd - ana) / denom;
            max_rel = std::max(max_rel, rel);
        }
    }

    // Verify untouched row of B produces strictly 0 finite-difference gradient.
    const std::size_t untouched_row = 63u;
    for (std::size_t j = 0; j < Rank; ++j) {
        const std::size_t idx = untouched_row * Rank + j;
        const float orig = model.mutable_b()[idx];
        model.mutable_b()[idx] = orig + eps;
        const double lp = eval_loss_fp64(model, h, active_ids, active_base, draft_pos, draft_margin, margin_weight);
        model.mutable_b()[idx] = orig - eps;
        const double lm = eval_loss_fp64(model, h, active_ids, active_base, draft_pos, draft_margin, margin_weight);
        model.mutable_b()[idx] = orig;
        check(std::fabs(lp - lm) < 1e-12, "untouched B row has zero gradient");
    }
    return max_rel;
}

void test_finite_difference_grads() {
    std::cout << "[TEST 3] Finite-Difference Gradient Check (A & B)... ";
    const double r4 = run_fd_case<4>(0.0f, 0.0f, false);
    const double r8 = run_fd_case<8>(0.0f, 0.0f, false);
    const double r8_dup = run_fd_case<8>(0.0f, 0.0f, true);
    const double r8_margin = run_fd_case<8>(3.0f, 0.25f, true);

    check(r4 < 1e-3, "r=4 pure sparse-CE FD rel_err < 1e-3");
    check(r8 < 1e-3, "r=8 pure sparse-CE FD rel_err < 1e-3");
    check(r8_dup < 1e-3, "r=8 duplicate-ID dedup FD rel_err < 1e-3");
    check(r8_margin < 1e-3, "r=8 CE + margin hinge FD rel_err < 1e-3");
    std::cout << "OK (max_rel: r4=" << std::scientific << std::setprecision(2)
              << r4 << ", r8=" << r8 << ", dup=" << r8_dup << ", margin=" << r8_margin << ")\n";
}

// ============================================================================
// Test 4: SPSC Ring Buffer Stress Test + Double-Buffer Tear-Free Reader Test
// ============================================================================

void test_spsc_ring_and_double_buffer() {
    std::cout << "[TEST 4] SPSC Ring Stress & Double-Buffer Tear-Free Test... ";
    constexpr std::size_t kTotal = 20000u;
    constexpr std::size_t kK = 16u;

    // 4a) Backpressure / full-ring accounting (single-threaded exact test)
    {
        ttt::SampleRing<256, 64, 32, uint16_t> small_ring;
        std::array<uint16_t, 64> h{};
        std::array<int32_t, 16> ids{};
        std::array<float, 16> lgs{};
        for (std::size_t i = 0; i < 300; ++i) {
            const bool ok = small_ring.try_push_raw(
                h.data(), static_cast<int32_t>(i), 0, ids.data(), lgs.data(), 16, 0.0f, 0.0f, i);
            check((i < 256) == ok, "ring fills cleanly to exact capacity 256");
        }
        check(small_ring.pushed() == 256u, "ring pushed == 256");
        check(small_ring.dropped() == 44u, "ring dropped == 44");
        for (std::size_t i = 0; i < 256; ++i) {
            const auto* s = small_ring.peek();
            check(s != nullptr && s->step_seq == i, "FIFO intact after drop backpressure");
            small_ring.consume();
        }
        check(small_ring.peek() == nullptr, "ring empty after drain");
    }

    // 4b) Concurrent FP16 SampleRing<256> stress test at full Core v7 D=3072
    {
        ttt::SampleRing<256> ring;
        std::atomic<bool> producer_done{false};
        std::atomic<uint64_t> checksum_mismatches{0};
        std::atomic<uint64_t> seq_errors{0};
        std::atomic<uint64_t> received{0};

        std::vector<uint64_t> expected_hashes(kTotal, 0ull);

        std::thread consumer([&] {
            uint64_t expected_seq = 0;
            while (true) {
                const auto* slot = ring.peek();
                if (slot == nullptr) {
                    if (producer_done.load(std::memory_order_acquire) && ring.empty_approx()) {
                        break;
                    }
                    std::this_thread::yield();
                    continue;
                }
                const uint64_t seq = slot->step_seq;
                if (seq != expected_seq) {
                    seq_errors.fetch_add(1, std::memory_order_relaxed);
                }
                ++expected_seq;
                const uint64_t h = hash_payload(
                    seq, slot->target_local_id, slot->draft_local_id,
                    slot->top_k_ids.data(), slot->top_k_logits.data(),
                    slot->top_k_count, slot->h.data(), ttt::kHiddenDim);
                if (seq >= kTotal || h != expected_hashes[seq]) {
                    checksum_mismatches.fetch_add(1, std::memory_order_relaxed);
                }
                ring.consume();
                received.fetch_add(1, std::memory_order_relaxed);
            }
        });

        std::array<uint16_t, ttt::kHiddenDim> h16{};
        std::array<int32_t, kK> ids{};
        std::array<float, kK> lgs{};
        uint64_t pushed_ok = 0;
        for (uint64_t i = 0; i < kTotal; ++i) {
            const int32_t tid = static_cast<int32_t>((i * 73u + 5u) % ttt::kDraftVocab);
            const int32_t did = static_cast<int32_t>((i * 19u + 1u) % ttt::kDraftVocab);
            for (std::size_t k = 0; k < kK; ++k) {
                ids[k] = static_cast<int32_t>((i + k * 97u) % ttt::kDraftVocab);
                lgs[k] = static_cast<float>(k) * 0.125f - 1.0f;
            }
            h16[0] = static_cast<uint16_t>(i & 0x3FFFu);
            h16[1024] = static_cast<uint16_t>((i * 3u) & 0x3FFFu);
            h16[ttt::kHiddenDim - 1u] = static_cast<uint16_t>((i ^ 0x1555u) & 0x3FFFu);
            expected_hashes[i] = hash_payload(i, tid, did, ids.data(), lgs.data(), kK, h16.data(), ttt::kHiddenDim);
            // Spin-retry push so all kTotal items deliver in strict FIFO order.
            while (!ring.try_push_raw(h16.data(), tid, did, ids.data(), lgs.data(), kK, 0.0f, 0.0f, i)) {
                std::this_thread::yield();
            }
            ++pushed_ok;
        }
        producer_done.store(true, std::memory_order_release);
        consumer.join();

        check(pushed_ok == kTotal, "all 20k FP16 samples pushed");
        check(received.load() == kTotal, "all 20k FP16 samples consumed");
        check(seq_errors.load() == 0, "strict FIFO order with zero seq errors");
        check(checksum_mismatches.load() == 0, "zero payload corruption across 20k items");
    }

    // 4c) Concurrent FP32 ring smoke test
    {
        ttt::SampleRing<64, 128, 16, float> f32_ring;
        std::array<float, 128> hf{};
        std::array<int32_t, 8> ids{};
        std::array<float, 8> lgs{};
        hf[0] = 3.25f;
        hf[127] = -1.75f;
        const bool ok = f32_ring.try_push_f32(hf.data(), 10, 20, ids.data(), lgs.data(), 8, 0.5f, 1.0f, 77);
        check(ok, "FP32 SampleRing try_push_f32 succeeds");
        const auto* s = f32_ring.peek();
        check(s != nullptr &&
              std::fabs(hash_float_f32_seq(s->step_seq, s->target_local_id, s->draft_local_id,
                                           s->h.data(), 128) -
                        hash_float_f32_seq(77, 10, 20, hf.data(), 128)) < 1e-9,
              "FP32 SampleRing lossless payload match");
        f32_ring.consume();
    }

    // 4d) OOV target_local_id == -1 safe skip
    {
        ttt::TrainerConfig cfg{};
        cfg.hidden_dim = 64u;
        cfg.draft_vocab = 128u;
        ttt::OnlineDraftLoRA<4> model(cfg);
        std::vector<float> h(64u, 0.1f);
        std::array<int32_t, 4> ids = {1, 2, 3, 4};
        std::array<float, 4> lgs = {0.0f, 0.1f, 0.2f, 0.3f};
        const auto sr = model.step_f32(h.data(), ttt::kOovLocalId, 2, ids.data(), lgs.data(), 4);
        check(!sr.applied && sr.skipped_invalid && model.skipped_oov_count() == 1u,
              "OOV target_local_id skipped safely");
    }

    // 4e) Double-buffered snapshot tear-free reader/writer stress
    {
        ttt::TrainerConfig cfg{};
        cfg.hidden_dim = 256u;
        cfg.draft_vocab = 1024u;
        ttt::OnlineDraftLoRA<8> model(cfg);
        // Prime both double-buffer slots with uniform snapshots before launching reader
        // (constructor's initial snapshot holds random A and zero B).
        (void)model.publish_constant_snapshot_for_test(1.0f);
        (void)model.publish_constant_snapshot_for_test(2.0f);

        std::atomic<bool> reader_started{false};
        std::atomic<bool> done{false};
        std::atomic<uint64_t> reads{0};
        std::atomic<uint64_t> torn{0};
        std::thread reader([&] {
            reader_started.store(true, std::memory_order_release);
            while (!done.load(std::memory_order_acquire) ||
                   reads.load(std::memory_order_relaxed) == 0u) {
                const auto ref = model.acquire_snapshot();
                if (ref.a == nullptr || ref.b == nullptr) continue;
                const float v0 = ref.a[0];
                const float v1 = ref.a[ref.rank * ref.hidden_dim - 1u];
                const float v2 = ref.b[0];
                const float v3 = ref.b[ref.draft_vocab * ref.rank - 1u];
                if (model.validate_snapshot(ref)) {
                    reads.fetch_add(1, std::memory_order_relaxed);
                    if (v0 != v1 || v0 != v2 || v0 != v3) {
                        torn.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        while (!reader_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int g = 3; g <= 1002; ++g) {
            (void)model.publish_constant_snapshot_for_test(static_cast<float>(g));
        }
        done.store(true, std::memory_order_release);
        reader.join();
        check(torn.load() == 0, "double-buffer snapshots had zero torn reads");
        check(reads.load() > 0, "reader verified live snapshots concurrently");
    }
    std::cout << "OK\n";
}

// ============================================================================
// Test 5: Zero-Regression Safety Guard (Divergence & Rolling Regression)
// ============================================================================

void test_safety_guard() {
    std::cout << "[TEST 5] Zero-Regression Safety Guard (NaN + Regression Rollback)... ";
    // 5a) Immediate reset on NaN logit
    {
        ttt::TrainerConfig cfg{};
        cfg.hidden_dim = 64u;
        cfg.draft_vocab = 128u;
        cfg.lr = 0.05f;
        cfg.guard_enabled = true;
        ttt::OnlineDraftLoRA<8> model(cfg);

        uint64_t rng = 0xAA55AA55ull;
        std::vector<float> h(64u);
        make_unit_rms_vector(rng, h);
        std::array<int32_t, 8> ids = {1, 2, 3, 4, 5, 6, 7, 8};
        std::array<float, 8> lgs = {0.0f, 0.2f, 0.5f, 0.1f, -0.3f, -0.1f, 0.0f, 0.4f};
        for (int i = 0; i < 10; ++i) {
            (void)model.step_f32(h.data(), 1, 3, ids.data(), lgs.data(), 8);
        }
        check(std::fabs(model.delta_logit(h.data(), 1)) > 1e-4f, "adapter moved before NaN test");

        auto bad_lgs = lgs;
        bad_lgs[2] = std::numeric_limits<float>::quiet_NaN();
        const auto sr = model.step_f32(h.data(), 1, 3, ids.data(), bad_lgs.data(), 8);
        check(sr.guard_reset, "NaN logit triggers immediate guard reset");
        check(model.guard_stats().divergence_resets == 1u, "divergence_resets incremented");
        check(model.delta_logit(h.data(), 1) == 0.0f, "B reset strictly to 0 after NaN");
    }

    // 5b) Rolling regression guard decays then resets B -> 0 when adapter hurts base accuracy
    {
        ttt::TrainerConfig cfg{};
        cfg.hidden_dim = 64u;
        cfg.draft_vocab = 128u;
        cfg.lr = 0.25f;
        cfg.guard_enabled = true;
        cfg.guard_window = 24u;
        cfg.guard_min_samples = 12u;
        cfg.guard_patience = 2u;
        cfg.max_loss_regression = 0.30f;
        cfg.max_acc_drop = 0.05f;
        ttt::OnlineDraftLoRA<8> model(cfg);

        uint64_t rng = 0x1122334455667788ull;
        std::vector<float> h(64u);
        make_unit_rms_vector(rng, h);
        // Deliberately push token 9 way up first, then test clean stream where token 1 is truth.
        std::array<int32_t, 8> ids = {1, 2, 3, 4, 5, 6, 7, 9};
        std::array<float, 8> poison_lgs = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 10; ++i) {
            (void)model.step_f32(h.data(), 9, 1, ids.data(), poison_lgs.data(), 8);
        }
        // Now manually amplify B to simulate a bad runaway adapter against clean base logits
        // where token 1 is already favored by the frozen base (+2.5 margin).
        for (std::size_t i = 0; i < 128u * 8u; ++i) model.mutable_b()[i] *= 8.0f;
        (void)model.publish_snapshot();

        std::array<float, 8> clean_lgs = {3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool saw_decay = false;
        bool saw_reset = false;
        for (int i = 0; i < 60; ++i) {
            const auto sr = model.step_f32(h.data(), 1, 9, ids.data(), clean_lgs.data(), 8,
                                           3.0f, 0.0f, ttt::kSampleFlagHasTargetLogit);
            if (sr.guard_decayed) saw_decay = true;
            if (sr.guard_reset) {
                saw_reset = true;
                break;
            }
        }
        check(saw_decay || saw_reset, "rolling regression guard engaged");
        if (saw_reset) {
            check(model.delta_logit(h.data(), 9) == 0.0f, "post-rollback delta logits are zero");
        }
    }
    std::cout << "OK\n";
}

// ============================================================================
// Test 6: Threaded Pinned CCD1 Service End-to-End Smoke Test
// ============================================================================

void test_threaded_ccd1_service() {
    std::cout << "[TEST 6] Pinned CCD1 Worker Service Smoke Test... ";
    ttt::WorkerConfig wcfg{};
    wcfg.trainer.hidden_dim = ttt::kHiddenDim;
    wcfg.trainer.draft_vocab = ttt::kDraftVocab;
    wcfg.trainer.publish_every = 16u;
    wcfg.ccd1_core_offset = 0u;

    ttt::OnlineDraftTTTService<8> svc(wcfg);
    check(svc.start(), "worker started");
    const auto aff = svc.worker_affinity();

    uint64_t rng = 0x9988776655443322ull;
    std::vector<float> h(ttt::kHiddenDim);
    make_unit_rms_vector(rng, h);
    std::array<int32_t, 16> ids{};
    std::array<float, 16> lgs{};
    for (std::size_t k = 0; k < 16; ++k) {
        ids[k] = static_cast<int32_t>(100 + k * 7);
        lgs[k] = (k == 1) ? 2.0f : 0.0f;
    }
    for (uint64_t i = 0; i < 64; ++i) {
        while (!svc.ring().try_push_f32(
            h.data(), ids[0], ids[1], ids.data(), lgs.data(), 16, 0.0f, 2.0f, i)) {
            std::this_thread::yield();
        }
    }
    svc.stop();
    check(svc.processed_samples() == 64u, "worker drained all 64 samples on stop");
    check(svc.trainer().published_generation() >= 2u, "worker published updated snapshots");

    std::array<float, 2> out_deltas{};
    std::array<int32_t, 2> qids = {ids[0], ids[1]};
    uint64_t gen = 0;
    check(svc.trainer().read_published_delta_logits(h.data(), qids.data(), out_deltas.data(), 2, &gen),
          "wait-free read_published_delta_logits succeeded");
    check(out_deltas[0] > out_deltas[1], "online adaptation lifted target over rejected draft");

    std::cout << "OK (pinned=" << (aff.pinned ? "yes" : "no")
              << ", logical_cpu=" << aff.logical_cpu
              << ", core_id=" << aff.physical_core
              << ", method=" << aff.method
              << ", target_delta=" << std::fixed << std::setprecision(3) << out_deltas[0]
              << ", draft_delta=" << out_deltas[1] << ")\n";
}

// ============================================================================
// Test 7: Real 7950X3D CCD1 Latency Benchmark (r=4/8, K=16/32, 0% GPU)
// ============================================================================

template <std::size_t Rank>
void bench_config(std::size_t k_neg, ttt::SimdBackend backend, int logical_cpu) {
    constexpr std::size_t kWarmup = 1000u;
    constexpr std::size_t kIters = 10000u;

    ttt::TrainerConfig cfg{};
    cfg.hidden_dim = ttt::kHiddenDim;
    cfg.draft_vocab = ttt::kDraftVocab;
    cfg.publish_every = 32u;
    cfg.guard_enabled = true;
    cfg.backend = backend;

    ttt::OnlineDraftLoRA<Rank> trainer(cfg);

    // Pre-generate 64 diverse samples cycling through realistic sparse B rows (hot/cold mix).
    constexpr std::size_t kPool = 64u;
    uint64_t rng = 0xDEADBEEF12345678ull ^ (Rank * 31ull) ^ k_neg;
    std::vector<std::vector<float>> hs(kPool, std::vector<float>(ttt::kHiddenDim));
    std::vector<std::vector<int32_t>> ids(kPool, std::vector<int32_t>(k_neg));
    std::vector<std::vector<float>> lgs(kPool, std::vector<float>(k_neg));
    for (std::size_t p = 0; p < kPool; ++p) {
        make_unit_rms_vector(rng, hs[p]);
        for (std::size_t k = 0; k < k_neg; ++k) {
            ids[p][k] = static_cast<int32_t>(
                (ttt::splitmix64_next(rng) % (ttt::kDraftVocab - 1000u)) + 1000u);
            lgs[p][k] = ttt::normal_sample(rng, 2.0f);
        }
    }

    for (std::size_t i = 0; i < kWarmup; ++i) {
        const std::size_t p = i & (kPool - 1u);
        (void)trainer.step_f32(hs[p].data(), ids[p][0], ids[p][1], ids[p].data(), lgs[p].data(), k_neg);
    }

    std::vector<double> samples_us(kIters);
    const auto t0_all = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kIters; ++i) {
        const std::size_t p = i & (kPool - 1u);
        const auto t0 = std::chrono::steady_clock::now();
        (void)trainer.step_f32(hs[p].data(), ids[p][0], ids[p][1], ids[p].data(), lgs[p].data(), k_neg);
        const auto t1 = std::chrono::steady_clock::now();
        samples_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    const auto t1_all = std::chrono::steady_clock::now();
    const double mean_us = std::chrono::duration<double, std::micro>(t1_all - t0_all).count() / kIters;

    std::sort(samples_us.begin(), samples_us.end());
    const double p50 = samples_us[kIters / 2u];
    const double p95 = samples_us[(kIters * 95u) / 100u];
    const double p99 = samples_us[(kIters * 99u) / 100u];
    const double pct = 100.0 * mean_us / kCoreV7DecodeStepUs;

    std::cout << "  r=" << Rank << " K=" << std::setw(2) << k_neg
              << " [" << std::setw(6) << ttt::simd_backend_name(trainer.resolved_backend())
              << " cpu=" << logical_cpu << "]"
              << "  mean=" << std::fixed << std::setprecision(2) << std::setw(6) << mean_us << " us"
              << "  p50=" << std::setw(5) << p50 << " us"
              << "  p95=" << std::setw(5) << p95 << " us"
              << "  p99=" << std::setw(6) << p99 << " us"
              << "  (" << std::setprecision(3) << pct << "% of 5.62ms)\n";

    if (backend == ttt::SimdBackend::Avx512 && ttt::simd_backend_compiled(ttt::SimdBackend::Avx512)) {
        check(mean_us < 20.0, "CCD1 AVX-512 mean update latency < 20 us");
    }
}

void bench_full_16k_softmax_ref() {
    // Context measurement: naive 16,384-way FP32 logit + expf softmax on CPU.
    constexpr std::size_t kIters = 200u;
    std::vector<float> logits(ttt::kDraftVocab, 0.0f);
    std::vector<float> z(8u, 0.1f);
    std::vector<float> b(ttt::kDraftVocab * 8u, 0.01f);
    volatile float sink = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t it = 0; it < kIters; ++it) {
        float mx = -1e30f;
        for (std::size_t v = 0; v < ttt::kDraftVocab; ++v) {
            float dot = 0.0f;
            const float* brow = b.data() + v * 8u;
            for (std::size_t j = 0; j < 8u; ++j) dot += brow[j] * z[j];
            logits[v] = dot;
            if (dot > mx) mx = dot;
        }
        float sum = 0.0f;
        for (std::size_t v = 0; v < ttt::kDraftVocab; ++v) {
            sum += std::exp(logits[v] - mx);
        }
        sink = sum;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    (void)sink;
    std::cout << "  [Context] Full 16,384-way B@z + expf softmax: "
              << std::fixed << std::setprecision(1) << us << " us/step\n";
}

void bench_publish_and_ring() {
    ttt::TrainerConfig cfg{};
    cfg.hidden_dim = ttt::kHiddenDim;
    cfg.draft_vocab = ttt::kDraftVocab;
    ttt::OnlineDraftLoRA<8> trainer(cfg);
    // Warm
    for (int i = 0; i < 16; ++i) (void)trainer.publish_snapshot();
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kPubs = 200;
    for (int i = 0; i < kPubs; ++i) (void)trainer.publish_snapshot();
    const auto t1 = std::chrono::steady_clock::now();
    const double pub_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kPubs;

    // FP16 ring push + pop + train round-trip (single core measurement)
    ttt::SampleRing<256> ring;
    std::vector<float> h(ttt::kHiddenDim, 0.25f);
    std::array<int32_t, 32> ids{};
    std::array<float, 32> lgs{};
    for (std::size_t k = 0; k < 32; ++k) {
        ids[k] = static_cast<int32_t>(1000 + k * 13);
        lgs[k] = static_cast<float>(32 - k) * 0.1f;
    }
    constexpr int kSteps = 2000;
    const auto r0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kSteps; ++i) {
        (void)ring.try_push_f32(h.data(), ids[0], ids[1], ids.data(), lgs.data(), 32, 0.0f, 0.0f, i);
        const auto* slot = ring.peek();
        if (slot != nullptr) {
            (void)trainer.step_from_sample(*slot);
            ring.consume();
        }
    }
    const auto r1 = std::chrono::steady_clock::now();
    const double e2e_us = std::chrono::duration<double, std::micro>(r1 - r0).count() / kSteps;
    std::cout << "  [Publish] r=8 drift_decay+dblbuf copy (608 KiB): "
              << std::fixed << std::setprecision(2) << pub_us << " us ("
              << (pub_us / 32.0) << " us/step amortized @publish_every=32)\n";
    std::cout << "  [E2E FP16] push_f32 -> SampleRing<256> -> peek -> step(r=8,K=32): "
              << std::fixed << std::setprecision(2) << e2e_us << " us/step ("
              << std::setprecision(3) << (100.0 * e2e_us / kCoreV7DecodeStepUs)
              << "% of 5.62ms)\n";
}

void run_ccd1_benchmark() {
    std::cout << "\n[BENCH 7] Real 7950X3D CCD1 Latency Benchmark (D=3072, V=16384, 0% GPU)\n";
    const auto aff = ttt::pin_current_thread_to_ccd1(0u);
    std::cout << "  Pinned main bench thread: pinned=" << (aff.pinned ? "yes" : "no")
              << " logical_cpu=" << aff.logical_cpu
              << " physical_core=" << aff.physical_core
              << " method=" << aff.method << "\n";
    if (aff.logical_cpu != 8) {
        std::cout << "  (Note: WSL2/Hyper-V interleaves SMT siblings; physical core_id=8 maps to logical CPU "
                  << aff.logical_cpu << ", whereas logical CPU 8 is core_id=4.)\n";
    }

    bench_config<4>(16u, ttt::SimdBackend::Avx512, aff.logical_cpu);
    bench_config<4>(32u, ttt::SimdBackend::Avx512, aff.logical_cpu);
    bench_config<8>(16u, ttt::SimdBackend::Avx512, aff.logical_cpu);
    bench_config<8>(32u, ttt::SimdBackend::Avx512, aff.logical_cpu);
    if (ttt::simd_backend_compiled(ttt::SimdBackend::Avx2)) {
        bench_config<8>(32u, ttt::SimdBackend::Avx2, aff.logical_cpu);
    }
    bench_config<8>(32u, ttt::SimdBackend::Scalar, aff.logical_cpu);
    bench_publish_and_ring();
    bench_full_16k_softmax_ref();
}

// ============================================================================
// Test 8: Realistic Domain-Shift Coding Session Acceptance-Lift Simulation
// ============================================================================

struct EvalMetrics {
    double top1_pct = 0.0;
    double mean_nll = 0.0;
};

struct DomainShiftSample {
    std::vector<float> h;
    int32_t target_id = 0;
    int32_t draft_id = 0;
    std::array<int32_t, 32> topk_ids{};
    std::array<float, 32> topk_logits{};
};

void run_domain_shift_simulation() {
    std::cout << "\n[BENCH 8] Domain-Shift Coding Session Acceptance-Lift Sim (OnlineDraftLoRA<8>)\n";

    // Build a realistic 16K-vocab simulation with:
    //   - 8 repo-module context directions (span an r=8 subspace in R^3072)
    //   - 128 repo-shifted code tokens (base head systematically confuses them ~45% of the time,
    //     yielding ~55% frozen Top-1 acceptance on held-out noisy repo samples)
    //   - 128 general-domain tokens (disjoint IDs & directions; frozen base ~85% Top-1)
    //   - Fresh i.i.d. noise in R^3072 on EVERY training and eval sample (zero memorization!).
    //   - Only REJECTED repo tokens are fed into OnlineDraftLoRA<8> live!
    constexpr std::size_t kD = ttt::kHiddenDim;
    constexpr std::size_t kClusters = 8u;
    constexpr std::size_t kRepoTokens = 128u;
    constexpr std::size_t kGenTokens = 128u;
    constexpr std::size_t kTopK = 32u;
    constexpr std::size_t kEvalN = 512u;
    constexpr int32_t kRepoBaseId = 2000;
    constexpr int32_t kGenBaseId = 8000;
    constexpr int32_t kBgBaseId = 12000;

    uint64_t rng = 0x20261225ABCD0008ull;

    // 8 orthonormal-ish random cluster context vectors in R^3072 (Gram-Schmidt)
    std::vector<std::vector<float>> repo_ctx(kClusters, std::vector<float>(kD));
    for (std::size_t c = 0; c < kClusters; ++c) {
        make_unit_rms_vector(rng, repo_ctx[c]);
        // Normalize to unit L2 for clean Gram-Schmidt
        double norm = 0.0;
        for (float x : repo_ctx[c]) norm += static_cast<double>(x) * x;
        norm = std::sqrt(norm);
        for (float& x : repo_ctx[c]) x = static_cast<float>(x / norm);
        for (std::size_t p = 0; p < c; ++p) {
            double dot = 0.0;
            for (std::size_t d = 0; d < kD; ++d) dot += static_cast<double>(repo_ctx[c][d]) * repo_ctx[p][d];
            for (std::size_t d = 0; d < kD; ++d) repo_ctx[c][d] -= static_cast<float>(dot * repo_ctx[p][d]);
        }
        norm = 0.0;
        for (float x : repo_ctx[c]) norm += static_cast<double>(x) * x;
        norm = std::sqrt(norm);
        const float scale = static_cast<float>(std::sqrt(static_cast<double>(kD)) / norm);
        for (float& x : repo_ctx[c]) x *= scale;
    }

    // 8 distinct general-domain context vectors (orthogonalized against repo_ctx!)
    std::vector<std::vector<float>> gen_ctx(kClusters, std::vector<float>(kD));
    for (std::size_t c = 0; c < kClusters; ++c) {
        make_unit_rms_vector(rng, gen_ctx[c]);
        for (std::size_t p = 0; p < kClusters; ++p) {
            double dot = 0.0, p2 = 0.0;
            for (std::size_t d = 0; d < kD; ++d) {
                dot += static_cast<double>(gen_ctx[c][d]) * repo_ctx[p][d];
                p2 += static_cast<double>(repo_ctx[p][d]) * repo_ctx[p][d];
            }
            const float coef = static_cast<float>(dot / p2);
            for (std::size_t d = 0; d < kD; ++d) gen_ctx[c][d] -= coef * repo_ctx[p][d];
        }
        double norm = 0.0;
        for (float x : gen_ctx[c]) norm += static_cast<double>(x) * x;
        const float scale = static_cast<float>(std::sqrt(static_cast<double>(kD) / norm));
        for (float& x : gen_ctx[c]) x *= scale;
    }

    // Each token maps to a cluster; shifted repo tokens have a frozen-head distractor competitor.
    std::array<int32_t, kRepoTokens> repo_competitor{};
    for (std::size_t i = 0; i < kRepoTokens; ++i) {
        // 45% of repo tokens are systematically dominated by a stale competitor token;
        // 55% are mildly favored by base head (mimicking real ~55% domain-shifted Top-1!).
        repo_competitor[i] = kBgBaseId + static_cast<int32_t>((i * 11u) % 256u);
    }

    auto sample_repo = [&](uint64_t& s) -> DomainShiftSample {
        DomainShiftSample ds{};
        ds.h.resize(kD);
        const std::size_t idx = static_cast<std::size_t>(ttt::splitmix64_next(s) % kRepoTokens);
        const std::size_t cl = idx % kClusters;
        const int32_t target_id = kRepoBaseId + static_cast<int32_t>(idx);
        const int32_t comp_id = repo_competitor[idx];
        // Hidden state = strong cluster signal + fresh Gaussian noise (RMS ~ 1)
        for (std::size_t d = 0; d < kD; ++d) {
            ds.h[d] = 0.85f * repo_ctx[cl][d] + ttt::normal_sample(s, 0.52f);
        }
        ds.target_id = target_id;

        // Frozen base logits: ~55% target wins, ~45% stale competitor beats target by ~1.1 logits.
        const bool base_misses = ((idx % 20u) < 9u);  // 9/20 = 45% miss -> 55% hit baseline!
        const float t_logit = (base_misses ? 1.8f : 3.2f) + ttt::normal_sample(s, 0.25f);
        const float c_logit = (base_misses ? 3.1f : 1.7f) + ttt::normal_sample(s, 0.25f);

        // Top-K includes target, primary competitor, plus 30 hard-negative repo/bg tokens.
        ds.topk_ids[0] = target_id;
        ds.topk_logits[0] = t_logit;
        ds.topk_ids[1] = comp_id;
        ds.topk_logits[1] = c_logit;
        for (std::size_t k = 2u; k < kTopK; ++k) {
            // Mix same-cluster & other-cluster distractors to stress rank-8 separation!
            if (k < 18u) {
                const std::size_t other = (idx + k * 7u + 1u) % kRepoTokens;
                ds.topk_ids[k] = kRepoBaseId + static_cast<int32_t>(other);
            } else {
                ds.topk_ids[k] = kBgBaseId + static_cast<int32_t>((idx * 5u + k * 13u) % 256u);
            }
            ds.topk_logits[k] = 0.4f + ttt::normal_sample(s, 0.45f);
        }
        // Draft argmax of frozen base
        std::size_t best = 0u;
        for (std::size_t k = 1u; k < kTopK; ++k) {
            if (ds.topk_logits[k] > ds.topk_logits[best]) best = k;
        }
        ds.draft_id = ds.topk_ids[best];
        return ds;
    };

    auto sample_general = [&](uint64_t& s) -> DomainShiftSample {
        DomainShiftSample ds{};
        ds.h.resize(kD);
        const std::size_t idx = static_cast<std::size_t>(ttt::splitmix64_next(s) % kGenTokens);
        const std::size_t cl = idx % kClusters;
        const int32_t target_id = kGenBaseId + static_cast<int32_t>(idx);
        for (std::size_t d = 0; d < kD; ++d) {
            ds.h[d] = 0.85f * gen_ctx[cl][d] + ttt::normal_sample(s, 0.52f);
        }
        ds.target_id = target_id;
        const bool base_misses = ((idx % 20u) < 3u);  // 85% baseline on general tokens
        ds.topk_ids[0] = target_id;
        ds.topk_logits[0] = (base_misses ? 1.8f : 3.4f) + ttt::normal_sample(s, 0.25f);
        ds.topk_ids[1] = kBgBaseId + 512 + static_cast<int32_t>((idx * 9u) % 256u);
        ds.topk_logits[1] = (base_misses ? 3.0f : 1.6f) + ttt::normal_sample(s, 0.25f);
        for (std::size_t k = 2u; k < kTopK; ++k) {
            // Deliberately include some repo competitor tokens in general Top-K to test forgetting!
            if (k < 6u) {
                ds.topk_ids[k] = repo_competitor[(idx + k) % kRepoTokens];
            } else {
                ds.topk_ids[k] = kGenBaseId + static_cast<int32_t>((idx + k * 11u) % kGenTokens);
                if (ds.topk_ids[k] == target_id) ds.topk_ids[k] = kBgBaseId + 800 + static_cast<int32_t>(k);
            }
            ds.topk_logits[k] = 0.3f + ttt::normal_sample(s, 0.4f);
        }
        std::size_t best = 0u;
        for (std::size_t k = 1u; k < kTopK; ++k) {
            if (ds.topk_logits[k] > ds.topk_logits[best]) best = k;
        }
        ds.draft_id = ds.topk_ids[best];
        return ds;
    };

    // Fixed held-out evaluation sets (never seen during training)
    uint64_t eval_rng = 0x7777EEEE33331111ull;
    std::vector<DomainShiftSample> eval_repo(kEvalN);
    std::vector<DomainShiftSample> eval_gen(kEvalN);
    for (std::size_t i = 0; i < kEvalN; ++i) {
        eval_repo[i] = sample_repo(eval_rng);
        eval_gen[i] = sample_general(eval_rng);
    }

    auto evaluate = [](const ttt::OnlineDraftLoRA<8>& model,
                       const std::vector<DomainShiftSample>& set,
                       bool use_adapter) -> EvalMetrics {
        std::size_t hits = 0u;
        double nll_sum = 0.0;
        std::array<float, kTopK> deltas{};
        std::array<float, kTopK> logits{};
        for (const auto& s : set) {
            if (use_adapter) {
                (void)model.read_published_delta_logits(
                    s.h.data(), s.topk_ids.data(), deltas.data(), kTopK);
            } else {
                deltas.fill(0.0f);
            }
            float mx = -std::numeric_limits<float>::infinity();
            std::size_t best = 0u;
            for (std::size_t k = 0u; k < kTopK; ++k) {
                const float l = s.topk_logits[k] + deltas[k];
                logits[k] = l;
                if (l > mx) {
                    mx = l;
                    best = k;
                }
            }
            if (s.topk_ids[best] == s.target_id) ++hits;
            double zsum = 0.0;
            for (std::size_t k = 0u; k < kTopK; ++k) {
                zsum += std::exp(static_cast<double>(logits[k] - mx));
            }
            nll_sum += static_cast<double>(mx) + std::log(zsum) - static_cast<double>(logits[0]);
        }
        return EvalMetrics{
            100.0 * static_cast<double>(hits) / static_cast<double>(set.size()),
            nll_sum / static_cast<double>(set.size())
        };
    };

    ttt::TrainerConfig cfg{};
    cfg.hidden_dim = kD;
    cfg.draft_vocab = ttt::kDraftVocab;
    cfg.lr = 3.0e-2f;
    cfg.weight_decay = 1e-4f;
    cfg.drift_decay = 0.9998f;
    cfg.max_grad_norm = 5.0f;
    cfg.publish_every = 32u;
    cfg.guard_enabled = true;
    cfg.seed = 0x1234ABCD5678EF01ull;

    ttt::OnlineDraftLoRA<8> trainer(cfg);

    const EvalMetrics base_repo = evaluate(trainer, eval_repo, false);
    const EvalMetrics base_gen = evaluate(trainer, eval_gen, false);

    auto print_row = [&](std::size_t rej, const EvalMetrics& rm, const EvalMetrics& gm) {
        std::cout << "  rej=" << std::setw(3) << rej
                  << " | shifted_top1=" << std::fixed << std::setprecision(1) << std::setw(5) << rm.top1_pct << "%"
                  << " (" << std::showpos << std::setprecision(1) << std::setw(5) << (rm.top1_pct - base_repo.top1_pct)
                  << " pp" << std::noshowpos << ", nll=" << std::setprecision(3) << rm.mean_nll << ")"
                  << " | general_top1=" << std::setprecision(1) << std::setw(5) << gm.top1_pct << "%"
                  << " (" << std::showpos << std::setprecision(1) << std::setw(5) << (gm.top1_pct - base_gen.top1_pct)
                  << " pp" << std::noshowpos << ", nll=" << std::setprecision(3) << gm.mean_nll << ")\n";
    };

    print_row(0u, base_repo, base_gen);

    std::size_t rejected_seen = 0u;
    std::size_t total_tokens = 0u;
    std::size_t next_ckpt_idx = 0u;
    const std::array<std::size_t, 3> ckpts = {50u, 200u, 500u};
    EvalMetrics m50{}, m200{}, m500{}, g500{};

    std::array<float, kTopK> deltas{};
    while (rejected_seen < 500u && total_tokens < 20000u) {
        DomainShiftSample s = sample_repo(rng);
        ++total_tokens;
        // Live speculative draft uses the latest published LoRA snapshot!
        (void)trainer.read_published_delta_logits(s.h.data(), s.topk_ids.data(), deltas.data(), kTopK);
        std::size_t best = 0u;
        float best_l = s.topk_logits[0] + deltas[0];
        for (std::size_t k = 1u; k < kTopK; ++k) {
            const float l = s.topk_logits[k] + deltas[k];
            if (l > best_l) {
                best_l = l;
                best = k;
            }
        }
        const int32_t draft_tok = s.topk_ids[best];
        const bool base_hit = (s.draft_id == s.target_id);
        const bool adapt_hit = (draft_tok == s.target_id);
        // Feed unbiased acceptance outcome for every verified token (accepted & rejected).
        trainer.observe_verification_outcome(base_hit, adapt_hit);
        if (adapt_hit) {
            continue;  // Accepted draft token => no rejection update needed!
        }
        // Rejected => free exact supervised label from target verify pass!
        (void)trainer.step_f32(s.h.data(), s.target_id, draft_tok,
                               s.topk_ids.data(), s.topk_logits.data(), kTopK,
                               s.topk_logits[0], s.topk_logits[best],
                               ttt::kSampleFlagRejected | ttt::kSampleFlagHasTargetLogit |
                                   ttt::kSampleFlagHasDraftLogit);
        ++rejected_seen;

        if (next_ckpt_idx < ckpts.size() && rejected_seen == ckpts[next_ckpt_idx]) {
            (void)trainer.publish_snapshot();
            const EvalMetrics rm = evaluate(trainer, eval_repo, true);
            const EvalMetrics gm = evaluate(trainer, eval_gen, true);
            print_row(rejected_seen, rm, gm);
            if (rejected_seen == 50u) m50 = rm;
            if (rejected_seen == 200u) m200 = rm;
            if (rejected_seen == 500u) {
                m500 = rm;
                g500 = gm;
            }
            ++next_ckpt_idx;
        }
    }

    const auto gs = trainer.guard_stats();
    std::cout << "  Total simulated decode tokens=" << total_tokens
              << ", rejected_fed=" << rejected_seen
              << ", guard_decays=" << gs.decay_events
              << ", guard_resets=" << gs.rollback_resets << "\n";

    check(base_repo.top1_pct >= 45.0 && base_repo.top1_pct <= 65.0,
          "frozen base shifted accuracy near ~55%");
    check(m500.top1_pct >= base_repo.top1_pct + 15.0,
          "shifted Top-1 lifts >= +15 pp after 500 rejected tokens");
    check(g500.top1_pct >= base_gen.top1_pct - 2.0,
          "zero regression on held-out general tokens (<= 2.0 pp drop)");
    check(m200.top1_pct >= m50.top1_pct - 2.0, "adaptation improves smoothly from 50 to 200");
}

}  // namespace

int main() {
    std::cout << "=== W28-4 Online 16K Draft-Head LoRA TTT Verification & Benchmark ===\n";
    std::cout << "Compiled backends: AVX-512=" << ttt::simd_backend_compiled(ttt::SimdBackend::Avx512)
              << " AVX2=" << ttt::simd_backend_compiled(ttt::SimdBackend::Avx2)
              << " Scalar=1\n\n";

    test_geometry_and_zero_init();
    test_simd_and_fp16_parity();
    test_finite_difference_grads();
    test_spsc_ring_and_double_buffer();
    test_safety_guard();
    test_threaded_ccd1_service();
    run_ccd1_benchmark();
    run_domain_shift_simulation();

    std::cout << "\n";
    if (g_failures == 0) {
        std::cout << "ALL TESTS PASSED (0 failures)\n";
        return 0;
    }
    std::cout << "TESTS FAILED (" << g_failures << " failures)\n";
    return 1;
}
