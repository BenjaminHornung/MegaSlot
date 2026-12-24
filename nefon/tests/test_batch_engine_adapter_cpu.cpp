#include "nemochonk_batch_engine_adapter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unordered_map>
#include <vector>

// Optional global allocation counter (disabled under ASan so ASan's allocator
// interceptors remain unmodified).
#if !defined(__SANITIZE_ADDRESS__)
namespace {
std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};
}  // namespace

#if defined(__GNUC__)
#define TEST_NOINLINE __attribute__((noinline))
#else
#define TEST_NOINLINE
#endif

TEST_NOINLINE void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (void* p = std::malloc(sz ? sz : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
TEST_NOINLINE void* operator new[](std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (void* p = std::malloc(sz ? sz : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#undef TEST_NOINLINE
#endif

namespace {

using namespace hf::nemochonk::batch_adapter;
namespace bs = hf::nemochonk::batch_sched;

constexpr uint32_t kTestGdpLayers = kGdpLayers;  // 32 exact GDP-H3 layers
constexpr uint32_t kTestDimK = 8;
constexpr uint32_t kTestDimV = 8;
constexpr uint32_t kTestSlotElems = kTestGdpLayers * kTestDimK * kTestDimV;
constexpr double kMaxFp16DriftBound = 5e-3;

using TestBank = BatchGdpStateBank<kTestGdpLayers, kTestDimK, kTestDimV>;
using TestDriver = BatchDecodeDriver<kTestGdpLayers, kTestDimK, kTestDimV>;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

bool approx(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

// ============================================================================
// Test 1: Dispatch Table POD Layout, Size, Alignment & Staging Round-Trip
// ============================================================================

void test_dispatch_table_pod_and_roundtrip() {
    std::printf("=== Test 1: BatchTokenDispatchTable POD Layout & Staging ===\n");
    std::printf("  sizeof(BatchTokenDispatchTable) = %zu bytes (limit <= 256 B)\n",
                sizeof(BatchTokenDispatchTable));
    std::printf("  alignof(BatchTokenDispatchTable) = %zu bytes\n",
                alignof(BatchTokenDispatchTable));

    check(std::is_trivially_copyable_v<BatchTokenDispatchTable>,
          "BatchTokenDispatchTable is trivially copyable");
    check(std::is_standard_layout_v<BatchTokenDispatchTable>,
          "BatchTokenDispatchTable is standard layout");
    check(sizeof(BatchTokenDispatchTable) <= 256,
          "sizeof(BatchTokenDispatchTable) <= 256 bytes");

    bs::SchedulerConfig cfg{};
    cfg.max_active_slots = 8;
    cfg.stream0_fp32_anchor = true;
    bs::ContinuousBatchScheduler sched(cfg);

    for (uint64_t id = 1; id <= 8; ++id) {
        bs::BatchRequestSpec spec{};
        spec.request_id = id;
        spec.priority = (id <= 2) ? bs::RequestPriority::Interactive
                                  : bs::RequestPriority::Background;
        spec.prefix_hash = (id <= 4) ? 0xCAFE0001ULL : (0xBEEF0000ULL + id);
        spec.prompt_len = static_cast<uint32_t>(64 + id * 16);
        spec.max_new_tokens = 12;
        spec.alpha_est = 0.72;
        check(sched.submit_request(spec) == bs::AdmitStatus::AdmittedImmediate,
              "admit initial 8 requests");
    }

    const bs::BatchDecodeStepPlan plan = sched.plan_decode_step();
    check(plan.valid && plan.active_count == 8 && plan.verify_m == 1,
          "plan is valid (B=8, M=1)");

    std::array<int32_t, kMaxBatchSlots> toks{};
    std::array<uint32_t, kMaxBatchSlots> dsa_bases{};
    for (uint32_t i = 0; i < 8; ++i) {
        toks[i] = static_cast<int32_t>(2000 + i);
        dsa_bases[i] = (i < 4) ? 0u : (4096u * i);
    }

    const BatchTokenDispatchTable tbl =
        build_dispatch_table(plan, toks, dsa_bases, /*stream0_fp32_anchor=*/true);
    check(validate_dispatch_table(tbl), "built dispatch table passes validation");
    check(tbl.active_b == 8u && tbl.verify_m == 1u && tbl.total_tokens == 8u,
          "dispatch table counts match B=8, M=1, total=8");

    uint32_t anchor_count = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        check(tbl.token_ids[i] == toks[i], "token_ids match input");
        check(tbl.kv_positions[i] == plan.seq_positions[i], "kv_positions match plan");
        check(tbl.gdp_slot_idx[i] == plan.gdp_slot_indices[i], "gdp_slot_idx match plan");
        check(tbl.dsa_kv_base_offset[i] == dsa_bases[i], "dsa_kv_base_offset matches input");
        check(tbl.logit_row_out[i] == i, "logit_row_out == i for M=1");
        if (tbl.is_fp32_anchor[i] == 1u) {
            ++anchor_count;
            check(tbl.gdp_slot_idx[i] == 0u, "only gdp_slot_idx 0 is FP32 anchor");
        }
    }
    check(anchor_count == 1u, "exactly 1 FP32 anchor slot in B=8 dispatch table");

    // Raw staging byte-buffer memcpy round-trip (simulates constant/staging upload).
    std::array<uint8_t, 256> staging{};
    staging.fill(0xA5);
    std::memcpy(staging.data(), &tbl, sizeof(tbl));
    BatchTokenDispatchTable rt{};
    std::memcpy(&rt, staging.data(), sizeof(rt));
    check(std::memcmp(&tbl, &rt, sizeof(tbl)) == 0,
          "memcpy round-trip through 256B staging buffer is bit-exact");

    // Negative validation checks.
    BatchTokenDispatchTable bad_dup = tbl;
    bad_dup.gdp_slot_idx[3] = bad_dup.gdp_slot_idx[2];
    check(!validate_dispatch_table(bad_dup), "validator rejects duplicate gdp_slot_idx");

    BatchTokenDispatchTable bad_total = tbl;
    bad_total.total_tokens = 9;
    check(!validate_dispatch_table(bad_total), "validator rejects mismatched total_tokens");

    BatchTokenDispatchTable bad_anchor = tbl;
    bad_anchor.is_fp32_anchor[1] = 2u;
    check(!validate_dispatch_table(bad_anchor), "validator rejects invalid is_fp32_anchor flag");

    BatchTokenDispatchTable bad_logit = tbl;
    bad_logit.logit_row_out[4] = bad_logit.logit_row_out[1];
    check(!validate_dispatch_table(bad_logit), "validator rejects duplicate logit_row_out");
}

// ============================================================================
// Test 2: Portable IEEE-754 FP16 Round-Trip & Edge Cases
// ============================================================================

void test_fp16_conversion_exactness() {
    std::printf("=== Test 2: Portable IEEE-754 FP16 Round-Trip ===\n");

    uint32_t finite_tested = 0;
    bool all_exact = true;
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        const uint32_t exp = (h >> 10) & 0x1Fu;
        if (exp == 31u) {
            continue;  // Skip Inf/NaN
        }
        const uint16_t h16 = static_cast<uint16_t>(h);
        const float f = fp16_to_fp32(h16);
        const uint16_t back = fp32_to_fp16_bits(f);
        if (back != h16) {
            all_exact = false;
            std::fprintf(stderr, "  FP16 round-trip mismatch: 0x%04X -> %g -> 0x%04X\n",
                         h16, static_cast<double>(f), back);
            break;
        }
        ++finite_tested;
    }
    check(all_exact && finite_tested == 63488u,
          "all 63,488 finite FP16 encodings round-trip bit-exactly via FP32");

    // Overflow & Inf/NaN checks.
    check(fp32_to_fp16_bits(70000.0f) == 0x7C00u, "FP16 overflow maps to +Inf");
    check(fp32_to_fp16_bits(-70000.0f) == 0xFC00u, "FP16 neg overflow maps to -Inf");
    check((fp32_to_fp16_bits(std::numeric_limits<float>::quiet_NaN()) & 0x7C00u) == 0x7C00u &&
              (fp32_to_fp16_bits(std::numeric_limits<float>::quiet_NaN()) & 0x03FFu) != 0u,
          "FP16 NaN preserves NaN classification");
}

// ============================================================================
// Test 3: VRAM Budget Accounting (B=4/8, M=1 vs Legacy 7-Slot FP32 Ring)
// ============================================================================

void test_vram_budgets_and_speedup_envelope() {
    std::printf("=== Test 3: GDP-H3 VRAM Budget & B=8, M=1 Throughput Lift ===\n");

    const double vram_b8 = TestBank::bank_vram_mib(8, true);
    const double vram_b4 = TestBank::bank_vram_mib(4, true);
    const double save_b8 = TestBank::legacy_ring_savings_mib(8, true);
    const double save_b4 = TestBank::legacy_ring_savings_mib(4, true);

    std::printf("  (B=4, M=1): %.2f MiB (saves %.2f MiB vs %.2f MiB legacy 7-slot FP32 ring)\n",
                vram_b4, save_b4, kLegacyGdpRing7SlotMiB);
    std::printf("  (B=8, M=1): %.2f MiB (saves %.2f MiB vs %.2f MiB legacy 7-slot FP32 ring)\n",
                vram_b8, save_b8, kLegacyGdpRing7SlotMiB);

    check(approx(TestBank::slot_vram_mib(0, true), 30.19, 1e-6),
          "slot 0 FP32 anchor == 30.19 MiB");
    for (uint8_t s = 1; s < 8; ++s) {
        check(approx(TestBank::slot_vram_mib(s, true), 16.10, 1e-6),
              "shadow slots 1..7 == 16.10 MiB each");
    }
    check(approx(vram_b4, 78.49, 1e-6), "(B=4, M=1) GDP bank == 78.49 MiB");
    check(approx(vram_b8, 142.89, 1e-6), "(B=8, M=1) GDP bank == 142.89 MiB");
    check(vram_b8 < kLegacyGdpRing7SlotMiB, "(B=8, M=1) 142.89 MiB < 211.31 MiB 7-slot FP32 ring");
    check(approx(save_b8, 68.42, 1e-6), "(B=8, M=1) saves exactly 68.42 MiB");

    const auto dec8 = bs::choose_batch_verify_width(8, 0.72, true);
    std::printf("  (B=8, M=1) Core-v6 speedup vs (B=1, M=1) = %.2fx (U_512=%.2f)\n",
                dec8.speedup_vs_b1_m1, dec8.predicted_moe_union_e512);
    check(dec8.verify_m == 1u, "(B=8) enforces M=1");
    check(dec8.speedup_vs_b1_m1 >= 3.0, "(B=8, M=1) aggregate throughput lift >= 3.0x");
}

// ============================================================================
// Test 4: 32-Sequence Concurrent Equivalence vs Single-Sequence Golden Runs
//         (B=8, M=1, mixed priorities, mid-stream aborts, shared prefixes,
//          slot recycling, atomic resets, drift bounds, >= 3.0x lift)
// ============================================================================

struct SequenceTrace {
    uint64_t request_id = 0;
    bs::RequestPriority priority = bs::RequestPriority::Background;
    uint64_t prefix_hash = 0;
    uint32_t prompt_len = 0;
    uint32_t max_new_tokens = 0;
    uint32_t eos_after_tokens = 0;
    int32_t initial_token = 1024;
    uint32_t abort_after_seq_steps = 0; // 0 = never abort; >0 = abort mid-stream after N steps

    // Captured at finalization (right before atomic recycle).
    bool finalized = false;
    uint8_t last_gdp_slot = 0xFF;
    bool was_fp32_anchor = false;
    bs::FinishReason finish_reason = bs::FinishReason::None;
    uint32_t steps_executed = 0;
    std::vector<int32_t> batched_tokens;
    std::vector<uint32_t> batched_kv_positions;
    std::vector<uint32_t> batched_dsa_bases;
    std::array<float, kTestSlotElems> final_gdp_state{};
    std::array<float, kDsaLayers> final_dsa_accum{};
    double bank_max_abs_drift = 0.0;
};

struct FinalizeCaptureCtx {
    std::unordered_map<uint64_t, SequenceTrace>* traces = nullptr;
};

void on_slot_finalize_capture(
    void* user_ctx,
    uint64_t request_id,
    uint8_t gdp_slot_idx,
    bool is_fp32_anchor,
    bs::FinishReason reason,
    const TestBank& bank,
    const DsaSlotState& dsa_state) noexcept
{
    auto* ctx = static_cast<FinalizeCaptureCtx*>(user_ctx);
    auto it = ctx->traces->find(request_id);
    if (it == ctx->traces->end()) {
        return;
    }
    SequenceTrace& t = it->second;
    t.finalized = true;
    t.last_gdp_slot = gdp_slot_idx;
    t.was_fp32_anchor = is_fp32_anchor;
    t.finish_reason = reason;
    t.bank_max_abs_drift = bank.metrics(gdp_slot_idx).max_abs_drift;
    bank.snapshot_slot(gdp_slot_idx, t.final_gdp_state);
    t.final_dsa_accum = dsa_state.layer_accum;
}

void run_single_sequence_golden(
    const SequenceTrace& tr,
    bool fp32_mode,
    std::array<float, kTestSlotElems>& out_gdp_state,
    std::array<float, kDsaLayers>& out_dsa_accum,
    std::vector<int32_t>& out_tokens)
{
    out_gdp_state.fill(0.0f);
    out_dsa_accum.fill(0.0f);
    out_tokens.clear();
    out_tokens.reserve(tr.batched_kv_positions.size());

    std::array<float, kTestDimK> k_vec{};
    std::array<float, kTestDimV> v_vec{};
    int32_t cur_tok = tr.initial_token;

    for (size_t s = 0; s < tr.batched_kv_positions.size(); ++s) {
        const uint32_t kv_pos = tr.batched_kv_positions[s];
        for (uint32_t l = 0; l < kTestGdpLayers; ++l) {
            float alpha = 0.0f;
            generate_gdp_step_kv<kTestDimK, kTestDimV>(
                tr.request_id, l, kv_pos, cur_tok, alpha, k_vec, v_vec);
            const size_t base = static_cast<size_t>(l) * kTestDimK * kTestDimV;
            for (uint32_t i = 0; i < kTestDimK; ++i) {
                const float ki = k_vec[i];
                const size_t row_off = base + static_cast<size_t>(i) * kTestDimV;
                for (uint32_t j = 0; j < kTestDimV; ++j) {
                    const size_t idx = row_off + j;
                    const float updated = alpha * out_gdp_state[idx] + ki * v_vec[j];
                    out_gdp_state[idx] = fp32_mode
                                             ? updated
                                             : fp16_to_fp32(fp32_to_fp16_bits(updated));
                }
            }
        }
        for (uint32_t dl = 0; dl < kDsaLayers; ++dl) {
            out_dsa_accum[dl] += compute_dsa_layer_delta(tr.request_id, dl, kv_pos, cur_tok);
        }
        const int32_t sampled = deterministic_next_token(tr.request_id, kv_pos, cur_tok);
        out_tokens.push_back(sampled);
        cur_tok = sampled;
    }
}

void test_32_sequence_concurrent_equivalence() {
    std::printf("=== Test 4: 32-Sequence (B=8, M=1) Concurrent Equivalence ===\n");

    bs::SchedulerConfig cfg{};
    cfg.max_active_slots = 8;
    cfg.stream0_fp32_anchor = true;
    cfg.allow_background_preemption = false; // Keep slot residence deterministic for exact golden replay
    cfg.enable_prefix_grouping = true;
    cfg.fairness_age_threshold = 6;

    TestDriver driver(cfg, /*track_fp32_reference=*/true);

    std::unordered_map<uint64_t, SequenceTrace> traces;
    constexpr uint32_t kTotalSeqs = 32;

    // 4 shared-prefix groups (plus ungrouped sequences), mixed priorities,
    // variable lengths [8..44], EOS exits, and 4 mid-stream aborts.
    const std::array<uint64_t, 5> prefixes = {
        0ULL, 0x1111AAAULL, 0x2222BBBULL, 0x3333CCCULL, 0x4444DDDULL
    };

    for (uint32_t idx = 0; idx < kTotalSeqs; ++idx) {
        const uint64_t req_id = 1000ULL + idx;
        SequenceTrace tr{};
        tr.request_id = req_id;
        tr.priority = (idx % 3 == 0) ? bs::RequestPriority::Interactive
                                     : bs::RequestPriority::Background;
        tr.prefix_hash = prefixes[idx % prefixes.size()];
        tr.prompt_len = 32u + (idx % 7u) * 24u;
        tr.max_new_tokens = 14u + (idx % 6u) * 5u; // 14..39 tokens
        // Trigger explicit EOS on every 5th sequence before max_new_tokens.
        tr.eos_after_tokens = (idx % 5 == 0) ? (8u + (idx % 4u) * 2u) : 0u;
        tr.initial_token = static_cast<int32_t>(1500u + idx * 37u);
        // Trigger mid-stream aborts on 4 distinct active requests after 3..6 steps.
        if (idx == 2 || idx == 7 || idx == 13 || idx == 21) {
            tr.abort_after_seq_steps = 3u + (idx % 4u);
        }
        traces.emplace(req_id, std::move(tr));
    }

    FinalizeCaptureCtx cap_ctx{&traces};
    driver.set_finalize_callback(&on_slot_finalize_capture, &cap_ctx);

    // Submit first 12 requests at t=0 (fills B=8 + queues 4).
    for (uint32_t idx = 0; idx < 12; ++idx) {
        const auto& tr = traces.at(1000ULL + idx);
        bs::BatchRequestSpec spec{};
        spec.request_id = tr.request_id;
        spec.priority = tr.priority;
        spec.prefix_hash = tr.prefix_hash;
        spec.prompt_len = tr.prompt_len;
        spec.max_new_tokens = tr.max_new_tokens;
        spec.alpha_est = 0.72;
        const auto st = driver.submit_request(spec, tr.initial_token, tr.eos_after_tokens);
        check(st == bs::AdmitStatus::AdmittedImmediate || st == bs::AdmitStatus::Queued,
              "initial request admitted or queued");
    }

    // Track next unsubmitted request to feed continuously.
    uint32_t next_submit = 12;
    uint32_t global_step = 0;
    uint32_t aborts_issued = 0;

    // Zero-allocation hot loop verification (non-ASan builds).
#if !defined(__SANITIZE_ADDRESS__)
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
#endif
    while ((!driver.is_idle() || next_submit < kTotalSeqs) && global_step < 500) {
        ++global_step;

        // Feed remaining requests gradually to keep B=8 saturated.
        if (next_submit < kTotalSeqs && (global_step % 2 == 0 || driver.queued_count() < 4)) {
            const auto& tr = traces.at(1000ULL + next_submit);
            bs::BatchRequestSpec spec{};
            spec.request_id = tr.request_id;
            spec.priority = tr.priority;
            spec.prefix_hash = tr.prefix_hash;
            spec.prompt_len = tr.prompt_len;
            spec.max_new_tokens = tr.max_new_tokens;
            spec.alpha_est = 0.72;
            const auto st = driver.submit_request(spec, tr.initial_token, tr.eos_after_tokens);
            check(st == bs::AdmitStatus::AdmittedImmediate || st == bs::AdmitStatus::Queued,
                  "streamed request admitted or queued");
            ++next_submit;
        }

        // Issue scheduled mid-stream aborts once the target sequence is active and
        // has executed `abort_after_seq_steps` steps (so live GDP+DSA state is non-zero).
        for (uint32_t idx = 0; idx < kTotalSeqs; ++idx) {
            const uint64_t req_id = 1000ULL + idx;
            auto& tr = traces.at(req_id);
            if (tr.abort_after_seq_steps > 0 &&
                tr.steps_executed >= tr.abort_after_seq_steps &&
                !tr.finalized) {
                const bool aborted = driver.abort_request(req_id);
                if (aborted) {
                    ++aborts_issued;
                    check(tr.last_gdp_slot < kMaxBatchSlots,
                          "mid-stream abort hit an active GDP slot");
                    if (tr.last_gdp_slot < kMaxBatchSlots) {
                        check(driver.gdp_bank().is_slot_zeroed(tr.last_gdp_slot),
                              "aborted active GDP slot is atomically zeroed");
                    }
                }
            }
        }

        const DriverStepResult res = driver.step();
        if (!res.executed) {
            continue;
        }

        // Record step outputs outside allocation-tracked region only via pre-sized push.
#if !defined(__SANITIZE_ADDRESS__)
        g_track_allocs.store(false, std::memory_order_relaxed);
#endif
        check(validate_dispatch_table(res.dispatch), "dispatch table valid every step");
        check(driver.scheduler().verify_invariants(), "scheduler invariants hold every step");

        // Record per-token trace for each active sequence.
        for (uint32_t i = 0; i < res.dispatch.active_b; ++i) {
            const uint64_t req_id = res.plan.request_ids[i];
            auto& tr = traces.at(req_id);
            tr.batched_kv_positions.push_back(res.dispatch.kv_positions[i]);
            tr.batched_tokens.push_back(res.sampled_tokens[i]);
            tr.batched_dsa_bases.push_back(res.dispatch.dsa_kv_base_offset[i]);
            ++tr.steps_executed;
        }

        // Any slot recycled this step MUST be identically zero.
        if (res.recycled_slots > 0) {
            for (uint8_t s = 0; s < kMaxBatchSlots; ++s) {
                if (!driver.scheduler().slot(s).active) {
                    check(driver.gdp_bank().is_slot_zeroed(s),
                          "recycled/idle GDP slot is identically zero");
                }
            }
        }
#if !defined(__SANITIZE_ADDRESS__)
        g_track_allocs.store(true, std::memory_order_relaxed);
#endif
    }
#if !defined(__SANITIZE_ADDRESS__)
    g_track_allocs.store(false, std::memory_order_relaxed);
    const uint64_t hot_allocs = g_alloc_count.load(std::memory_order_relaxed);
    std::printf("  Hot-loop heap allocations (driver.step): %llu\n",
                static_cast<unsigned long long>(hot_allocs));
    check(hot_allocs == 0, "zero heap allocations inside decode hot loop");
#endif

    check(next_submit == kTotalSeqs, "all 32 sequences submitted");
    check(driver.is_idle(), "all 32 sequences drained cleanly");
    check(aborts_issued == 4u, "all 4 mid-stream aborts executed");
    check(driver.stats().max_active_b == 8u, "batch reached full B=8 capacity");

    // Verify slot recycling occurred heavily (32 seqs across 8 slots).
    uint64_t total_recycles = 0;
    for (uint8_t s = 0; s < kMaxBatchSlots; ++s) {
        total_recycles += driver.gdp_bank().metrics(s).recycle_count;
    }
    check(total_recycles >= 32u, "all 8 GDP slots recycled across 32 sequences");

    // Compare every finalized sequence against independent single-sequence golden runs.
    double max_fp32_vs_golden = 0.0;
    double max_fp16_vs_fp16_golden = 0.0;
    double max_fp16_vs_fp32_golden = 0.0;
    double max_dsa_err = 0.0;
    uint32_t fp32_anchor_seqs = 0;
    uint32_t fp16_shadow_seqs = 0;
    uint32_t token_mismatches = 0;

    std::array<float, kTestSlotElems> golden_fp32{};
    std::array<float, kTestSlotElems> golden_fp16{};
    std::array<float, kDsaLayers> golden_dsa_fp32{};
    std::array<float, kDsaLayers> golden_dsa_fp16{};
    std::vector<int32_t> golden_toks_fp32;
    std::vector<int32_t> golden_toks_fp16;

    for (uint32_t idx = 0; idx < kTotalSeqs; ++idx) {
        const auto& tr = traces.at(1000ULL + idx);
        check(tr.finalized, "sequence reached finalization callback");
        if (!tr.finalized) {
            continue;
        }

        // Verify shared-prefix sequences shared the exact same DSA base offset.
        if (tr.prefix_hash != 0u && !tr.batched_dsa_bases.empty()) {
            const uint32_t b0 = tr.batched_dsa_bases.front();
            for (uint32_t b : tr.batched_dsa_bases) {
                check(b == b0, "shared-prefix DSA base offset stayed stable");
            }
        }

        run_single_sequence_golden(tr, /*fp32_mode=*/true, golden_fp32, golden_dsa_fp32, golden_toks_fp32);
        run_single_sequence_golden(tr, /*fp32_mode=*/false, golden_fp16, golden_dsa_fp16, golden_toks_fp16);

        // Exact token agreement.
        if (tr.batched_tokens != golden_toks_fp32) {
            ++token_mismatches;
        }

        // DSA 8-layer exact equivalence (0 cross-slot contamination).
        for (uint32_t dl = 0; dl < kDsaLayers; ++dl) {
            const double d_err = std::fabs(static_cast<double>(tr.final_dsa_accum[dl]) -
                                           static_cast<double>(golden_dsa_fp32[dl]));
            if (d_err > max_dsa_err) {
                max_dsa_err = d_err;
            }
        }

        if (tr.was_fp32_anchor) {
            ++fp32_anchor_seqs;
            for (size_t e = 0; e < kTestSlotElems; ++e) {
                const double err = std::fabs(static_cast<double>(tr.final_gdp_state[e]) -
                                             static_cast<double>(golden_fp32[e]));
                if (err > max_fp32_vs_golden) {
                    max_fp32_vs_golden = err;
                }
            }
        } else {
            ++fp16_shadow_seqs;
            for (size_t e = 0; e < kTestSlotElems; ++e) {
                const double err_fp16 = std::fabs(static_cast<double>(tr.final_gdp_state[e]) -
                                                  static_cast<double>(golden_fp16[e]));
                const double err_fp32 = std::fabs(static_cast<double>(tr.final_gdp_state[e]) -
                                                  static_cast<double>(golden_fp32[e]));
                if (err_fp16 > max_fp16_vs_fp16_golden) {
                    max_fp16_vs_fp16_golden = err_fp16;
                }
                if (err_fp32 > max_fp16_vs_fp32_golden) {
                    max_fp16_vs_fp32_golden = err_fp32;
                }
            }
        }
    }

    // Verify all shared-prefix sequences mapped to identical DSA base offsets.
    std::unordered_map<uint64_t, uint32_t> prefix_to_base;
    bool prefix_bases_match = true;
    for (uint32_t idx = 0; idx < kTotalSeqs; ++idx) {
        const auto& tr = traces.at(1000ULL + idx);
        if (tr.prefix_hash == 0u || tr.batched_dsa_bases.empty()) {
            continue;
        }
        auto [it, inserted] = prefix_to_base.emplace(tr.prefix_hash, tr.batched_dsa_bases[0]);
        if (!inserted && it->second != tr.batched_dsa_bases[0]) {
            prefix_bases_match = false;
        }
    }

    const double avg_b = driver.scheduler().average_batch_size();
    const double speedup = driver.aggregate_speedup_vs_serial_b1();

    std::printf("  Steps=%llu  SlotSteps=%llu  GDPUpdates=%llu  DSAUpdates=%llu\n",
                static_cast<unsigned long long>(driver.stats().total_steps),
                static_cast<unsigned long long>(driver.stats().total_slot_steps),
                static_cast<unsigned long long>(driver.stats().total_gdp_layer_updates),
                static_cast<unsigned long long>(driver.stats().total_dsa_layer_updates));
    std::printf("  FP32 anchor seqs=%u  FP16 shadow seqs=%u  Recycles=%llu  Aborts=%llu\n",
                fp32_anchor_seqs, fp16_shadow_seqs,
                static_cast<unsigned long long>(total_recycles),
                static_cast<unsigned long long>(driver.stats().total_requests_aborted));
    std::printf("  Avg batch=%.2f  Max batch=%u  Speedup vs serial B=1=%.2fx\n",
                avg_b, driver.stats().max_active_b, speedup);
    std::printf("  max_abs(FP32 vs FP32 golden)   = %.3e (exact 0.0 required)\n",
                max_fp32_vs_golden);
    std::printf("  max_abs(FP16 vs FP16 golden)   = %.3e (exact 0.0 required)\n",
                max_fp16_vs_fp16_golden);
    std::printf("  max_abs(FP16 vs FP32 golden)   = %.3e (bound < %.3e)\n",
                max_fp16_vs_fp32_golden, kMaxFp16DriftBound);
    std::printf("  max_abs(DSA 8L vs golden)      = %.3e (exact 0.0 required)\n",
                max_dsa_err);
    std::printf("  Driver tracked max FP16 drift  = %.3e\n",
                driver.stats().max_shadow_fp16_drift);

    check(fp32_anchor_seqs >= 1u && fp16_shadow_seqs >= 1u,
          "both FP32 anchor slot and FP16 shadow slots executed sequences");
    check(max_fp32_vs_golden == 0.0, "FP32 anchor slot matches golden bit-for-bit (0.0)");
    check(max_fp16_vs_fp16_golden == 0.0,
          "FP16 shadow slots match FP16 golden bit-for-bit (0.0 cross-slot leakage)");
    check(max_fp16_vs_fp32_golden < kMaxFp16DriftBound,
          "FP16 shadow vs FP32 golden drift strictly < 5e-3");
    check(driver.stats().max_shadow_fp16_drift < kMaxFp16DriftBound,
          "driver-tracked FP16 shadow drift strictly < 5e-3");
    check(driver.stats().max_anchor_fp32_drift == 0.0,
          "driver-tracked FP32 anchor drift == 0.0");
    check(max_dsa_err == 0.0, "8-layer DSA accumulator matches golden bit-for-bit (0.0)");
    check(token_mismatches == 0u, "0 token mismatches across all 32 sequences");
    check(prefix_bases_match, "shared-prefix sequences share identical DSA base offsets");
    check(speedup >= 3.0, "32-sequence aggregate speedup vs serial B=1 >= 3.0x");
}

// ============================================================================
// Test 5: Interactive Preemption Atomic Slot Wipe (Zero Stale Leakage)
// ============================================================================

void test_preemption_atomic_slot_wipe() {
    std::printf("=== Test 5: Interactive Preemption Atomic Slot Wipe ===\n");

    bs::SchedulerConfig cfg{};
    cfg.max_active_slots = 8;
    cfg.allow_background_preemption = true;
    cfg.stream0_fp32_anchor = true;
    cfg.max_preemptions = 2;

    TestDriver driver(cfg, /*track_fp32_reference=*/true);

    // Fill all 8 slots with long Background requests.
    for (uint64_t id = 1; id <= 8; ++id) {
        bs::BatchRequestSpec spec{};
        spec.request_id = id;
        spec.priority = bs::RequestPriority::Background;
        spec.prefix_hash = 0x55550000ULL + id;
        spec.prompt_len = 64;
        spec.max_new_tokens = 20;
        spec.alpha_est = 0.72;
        check(driver.submit_request(spec, static_cast<int32_t>(3000 + id)) ==
                  bs::AdmitStatus::AdmittedImmediate,
              "fill background slot");
    }

    // Advance 3 steps so every slot has non-zero GDP state.
    for (int s = 0; s < 3; ++s) {
        const auto r = driver.step();
        check(r.executed && r.dispatch.active_b == 8u, "background B=8 step executed");
    }

    // Submit an Interactive request that preempts a Background slot.
    bs::BatchRequestSpec inter{};
    inter.request_id = 999;
    inter.priority = bs::RequestPriority::Interactive;
    inter.prefix_hash = 0x99990000ULL;
    inter.prompt_len = 64;
    inter.max_new_tokens = 1;
    inter.alpha_est = 0.72;
    check(driver.submit_request(inter, 4999) == bs::AdmitStatus::Queued,
          "interactive request queued");

    // Capture callback for interactive request #999 and compare against fresh 1-step golden!
    std::unordered_map<uint64_t, SequenceTrace> cap_map;
    SequenceTrace inter_trace{};
    inter_trace.request_id = 999;
    inter_trace.initial_token = 4999;
    inter_trace.batched_kv_positions = {64u};
    cap_map.emplace(999, inter_trace);
    FinalizeCaptureCtx ctx{&cap_map};
    driver.set_finalize_callback(&on_slot_finalize_capture, &ctx);

    const auto pre_res = driver.step();
    check(pre_res.executed && pre_res.plan.preempted_this_step == 1u,
          "interactive request preempted 1 background slot");
    const auto& captured = cap_map.at(999);
    check(captured.finalized, "interactive request finalized after 1 step");

    std::array<float, kTestSlotElems> golden_fp32{};
    std::array<float, kTestSlotElems> golden_fp16{};
    std::array<float, kDsaLayers> golden_dsa_fp32{};
    std::array<float, kDsaLayers> golden_dsa_fp16{};
    std::vector<int32_t> gt32, gt16;
    run_single_sequence_golden(captured, true, golden_fp32, golden_dsa_fp32, gt32);
    run_single_sequence_golden(captured, false, golden_fp16, golden_dsa_fp16, gt16);

    double max_err = 0.0;
    const auto& golden_ref = captured.was_fp32_anchor ? golden_fp32 : golden_fp16;
    for (size_t e = 0; e < kTestSlotElems; ++e) {
        max_err = std::max(max_err,
                           std::fabs(static_cast<double>(captured.final_gdp_state[e]) -
                                     static_cast<double>(golden_ref[e])));
    }
    check(max_err == 0.0,
          "preempted slot was wiped cleanly before interactive request (0.0 state leak)");
    check(driver.scheduler().verify_invariants(),
          "scheduler invariants hold after preemption test");

    // Drain remaining requests cleanly.
    driver.set_finalize_callback(nullptr, nullptr);
    int guard = 0;
    while (!driver.is_idle() && guard++ < 100) {
        (void)driver.step();
    }
    check(driver.is_idle(), "all requests drained after preemption");
    for (uint8_t s = 0; s < kMaxBatchSlots; ++s) {
        check(driver.gdp_bank().is_slot_zeroed(s), "all slots zeroed after drain");
    }
}

}  // namespace

int main() {
    test_dispatch_table_pod_and_roundtrip();
    test_fp16_conversion_exactness();
    test_vram_budgets_and_speedup_envelope();
    test_32_sequence_concurrent_equivalence();
    test_preemption_atomic_slot_wipe();

    std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
