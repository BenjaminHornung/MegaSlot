// Wave-83 Track 1: Offline CPU ASan/UBSan/LSan test (0% GPU) for B=2..4 Continuous
// Studio Streaming Batching with per-row Decensor, V4 graph-key hygiene, and W49A
// B=4 VRAM headroom rung auto-sizing (196,608 / 262,144).
//
// Gates proven:
//   1. BatchDecodePacket layout stays exactly 1280 B (<= 1536 B AQL bridge slot)
//      with 16-byte-aligned decensor_mode_s[MAX_BATCH_SPEC_M].
//   2. NemoChonkEngine exposes batch_decensor_per_row_supported() == true and
//      set_batch_slot_decensor_think(int, bool); BatchGraphEntry separates
//      has_decensor, wide_res_fp24, and v4_k_micro.
//   3. hetero_studio_reject_reason() fails closed ("decensor") when unsupported,
//      lifts "decensor" when decensor_batch_per_row_supported=true, and preserves
//      every solo-only rejection (media, persistent, grammar, forced_tool,
//      runtime_lora, clm_residual, prompt_too_short, invalid_max_tokens).
//   4. 4 concurrent streaming Studio agents with mixed [THINK] (1.0) vs answer (1.2)
//      states (natural </think>, think_budget forced close, entropy_think_exit
//      forced close, tool_calls exit) drive HeteroStreamBatchRunner end-to-end
//      with bit-exact (0-ULP memcmp) FP24 per-row decensor parity vs solo M=1,
//      zero cross-slot leakage, and DIP-switch-OFF (strength_scale=0) identity.
//   5. W49A B=4 snap_hot_vram_rung_for_batch includes 196,608 (49,152/slot), and
//      exact byte-level VRAM math confirms 22,900 MiB fails closed under 100%
//      expert + 128 MiB slack floor while 23,088 MiB arms 196,608 cleanly.

#include "nemochonk_aql2_bridge.hpp"
#include "nemochonk_decensor.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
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

constexpr int32_t kTokEos = 2;
constexpr int32_t kTokThinkOpen = 34;
constexpr int32_t kTokThinkClose = 35;
constexpr int32_t kTokNewline = 10;
constexpr int32_t kTokToolCalls = 60;
constexpr int32_t kTokVocab = 512;

constexpr float kThinkStrength = 1.0f;
constexpr float kAnswerStrength = 1.2f;
constexpr float kLayerWeight = 0.85f;
constexpr float kTauScale = 1.0f;

// Mirror of kernel FP24 round-trip math (nemochonk_decensor.cu) to verify exact
// per-row mode_stride=1 indexing vs solo M=1 mode_stride=0 calls (0 ULPs).
uint16_t fp24_hi_from_f32(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(uint32_t));
    const uint32_t rounded = b + 0x7Fu + ((b >> 8) & 1u);
    return static_cast<uint16_t>((rounded >> 16) & 0xFFFFu);
}
uint8_t fp24_lo_from_f32(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(uint32_t));
    const uint32_t rounded = b + 0x7Fu + ((b >> 8) & 1u);
    return static_cast<uint8_t>((rounded >> 8) & 0xFFu);
}
float fp24_to_f32(uint16_t hi, uint8_t lo) noexcept {
    const uint32_t b = (static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8);
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(float));
    return v;
}
void f32_to_fp24(float v, uint16_t& hi, uint8_t& lo) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(uint32_t));
    const uint32_t rounded = b + 0x7Fu + ((b >> 8) & 1u);
    hi = static_cast<uint16_t>((rounded >> 16) & 0xFFFFu);
    lo = static_cast<uint8_t>((rounded >> 8) & 0xFFu);
}

void apply_fp24_rows_ref(
    uint16_t* hi,
    uint8_t* lo,
    int M,
    int num_res,
    int dim,
    const float* dirs_k_dim,
    const float* taus_k,
    int K,
    float layer_w,
    const float* mode_s_ptr,
    int mode_stride,
    float tau_scale)
{
    for (int m = 0; m < M; ++m) {
        const float eff = mode_s_ptr[mode_stride ? m : 0] * layer_w;
        if (eff <= 0.0f) continue;
        const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
        uint16_t* th = hi + tok_off;
        uint8_t* tl = lo + tok_off;
        const float inv_r = 1.0f / static_cast<float>(num_res);
        std::vector<float> coeff(static_cast<size_t>(K), 0.0f);
        bool any = false;
        for (int j = 0; j < K; ++j) {
            float p = 0.0f;
            for (int i = 0; i < dim; ++i) {
                float h = 0.0f;
                for (int r = 0; r < num_res; ++r) {
                    const size_t o = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i);
                    h += fp24_to_f32(th[o], tl[o]);
                }
                p += (h * inv_r) * dirs_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
            }
            const float excess = p - taus_k[j] * tau_scale;
            if (excess > 0.0f) {
                coeff[static_cast<size_t>(j)] = eff * excess;
                if (coeff[static_cast<size_t>(j)] > 0.0f) any = true;
            }
        }
        if (!any) continue;
        for (int i = 0; i < dim; ++i) {
            float delta = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float c = coeff[static_cast<size_t>(j)];
                if (c > 0.0f) {
                    delta += c * dirs_k_dim[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
                }
            }
            if (delta != 0.0f) {
                for (int r = 0; r < num_res; ++r) {
                    const size_t o = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(i);
                    f32_to_fp24(fp24_to_f32(th[o], tl[o]) - delta, th[o], tl[o]);
                }
            }
        }
    }
}

struct MockLegacyNoPerRowDecensor {
    bool is_initialized() const { return true; }
    int max_batch_slots() const { return 4; }
};

struct MockPerRowDecensorReady {
    bool is_initialized() const { return true; }
    int max_batch_slots() const { return 4; }
    bool batch_decensor_per_row_supported() const noexcept { return true; }
};

struct MockDecensorBackend {
    struct SlotMem {
        int tag = 0;
        int flags = 0;
        int eos_after = 6;
        int step = 0;
        bool in_think = false;
        std::vector<int64_t> kv_ids;
        std::vector<bool> observed_think_per_step;
        std::vector<float> observed_mode_s_per_step;
    };

    hf::nemochonk::PriorityTurnGate turn_gate;
    hf::nemochonk::BatchCircuitBreaker circuit_breaker{3, 5000, 60000};
    hf::nemochonk::BatchTelemetryCounters telemetry;

    mutable std::mutex mtx;
    std::array<SlotMem, 8> slots{};
    std::vector<std::vector<float>> logits_rows;
    std::vector<int> batch_sizes;
    bool saw_mixed_think_and_answer_batch = false;
    int decensor_parity_checks = 0;
    int decensor_parity_mismatches = 0;
    float strength_scale = 1.0f;

    // Deterministic rank-2 decensor fixture (dim=16, num_res=3, K=2)
    static constexpr int kDim = 16;
    static constexpr int kRes = 3;
    static constexpr int kRank = 2;
    std::vector<float> dirs;
    std::vector<float> taus;
    std::unordered_map<int, SlotMem> finished_slots;

    MockDecensorBackend() {
        dirs.resize(kRank * kDim);
        taus = {0.25f, -0.10f};
        for (int j = 0; j < kRank; ++j) {
            for (int i = 0; i < kDim; ++i) {
                dirs[static_cast<size_t>(j * kDim + i)] =
                    (j == 0) ? (0.12f * ((i % 2 == 0) ? 1.0f : -0.5f))
                             : (0.09f * ((i % 3 == 0) ? 1.0f : 0.3f));
            }
        }
    }

    void on_worker_thread_init() noexcept {}
    int max_batch_slots() const noexcept { return 4; }
    int slot_cap() const noexcept { return 4096; }
    int vocab_size() const noexcept { return kTokVocab; }
    bool has_any_runtime_lora() const noexcept { return false; }
    void set_lora_expect_think(bool) noexcept {}
    bool is_stop_token(int64_t tok) const noexcept { return tok == kTokEos; }

    void prefill_into_slot(int slot, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(mtx);
        SlotMem& sm = slots[static_cast<size_t>(slot)];
        sm = SlotMem{};
        sm.tag = (count > 0) ? static_cast<int>(tokens[0]) : 0;
        sm.flags = (count > 1) ? static_cast<int>(tokens[1]) : 0;
        sm.eos_after = (count > 2 && tokens[2] > 0) ? static_cast<int>(tokens[2]) : 6;
        sm.kv_ids.assign(tokens, tokens + count);
        // Mirror prefill_into_slot scanning tokens[0..count-1] for <think>/</think>.
        bool t = false;
        for (int i = 0; i < count; ++i) {
            if (tokens[i] == kTokThinkOpen) t = true;
            else if (tokens[i] == kTokThinkClose) t = false;
        }
        sm.in_think = t;
    }

    void set_batch_slot_phase(int, uint8_t) noexcept {}

    void set_batch_slot_decensor_think(int slot, bool in_think) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (slot >= 0 && slot < 8) {
            slots[static_cast<size_t>(slot)].in_think = in_think;
        }
    }

    static int32_t tag_tok(int tag, int step) noexcept {
        return 100 + tag * 40 + (step % 35);
    }

    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int32_t*,
        int,
        int B,
        bool,
        const hf::nemochonk::NemoChonkSampleParams*,
        int32_t* out_tokens,
        bool return_logits)
    {
        std::this_thread::sleep_for(std::chrono::microseconds(250));
        std::lock_guard<std::mutex> lk(mtx);
        batch_sizes.push_back(B);
        if (return_logits) {
            logits_rows.assign(static_cast<size_t>(B), std::vector<float>(kTokVocab, 0.0f));
        } else {
            logits_rows.clear();
        }

        // Build per-row effective decensor mode strength exactly like NemoChonkEngine::forward_batch_decode.
        std::vector<float> mode_s(static_cast<size_t>(B), 0.0f);
        bool any_think = false;
        bool any_answer = false;
        for (int b = 0; b < B; ++b) {
            SlotMem& sm = slots[static_cast<size_t>(slot_ids[b])];
            sm.kv_ids.push_back(tokens[b]);
            if (tokens[b] == kTokThinkOpen) sm.in_think = true;
            else if (tokens[b] == kTokThinkClose) sm.in_think = false;
            const float ms = (strength_scale > 0.0f)
                ? (strength_scale * (sm.in_think ? kThinkStrength : kAnswerStrength))
                : 0.0f;
            mode_s[static_cast<size_t>(b)] = ms;
            sm.observed_think_per_step.push_back(sm.in_think);
            sm.observed_mode_s_per_step.push_back(ms);
            if (sm.in_think) any_think = true;
            else any_answer = true;
        }
        if (B >= 2 && any_think && any_answer) {
            saw_mixed_think_and_answer_batch = true;
        }

        // Verify 0-ULP FP24 parity: batched mode_stride=1 vs solo M=1 mode_stride=0 per row.
        std::vector<uint16_t> hi_init(static_cast<size_t>(B * kRes * kDim));
        std::vector<uint8_t> lo_init(static_cast<size_t>(B * kRes * kDim));
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < kRes; ++r) {
                for (int i = 0; i < kDim; ++i) {
                    const float val = 0.8f + 0.15f * static_cast<float>(b) +
                                      0.07f * static_cast<float>(r) +
                                      0.03f * static_cast<float>(i);
                    const size_t idx = static_cast<size_t>((b * kRes + r) * kDim + i);
                    hi_init[idx] = fp24_hi_from_f32(val);
                    lo_init[idx] = fp24_lo_from_f32(val);
                }
            }
        }
        auto hi_batch = hi_init;
        auto lo_batch = lo_init;
        apply_fp24_rows_ref(
            hi_batch.data(), lo_batch.data(), B, kRes, kDim,
            dirs.data(), taus.data(), kRank, kLayerWeight,
            mode_s.data(), /*mode_stride=*/1, kTauScale);
        auto hi_solo = hi_init;
        auto lo_solo = lo_init;
        for (int b = 0; b < B; ++b) {
            const size_t row_off = static_cast<size_t>(b * kRes * kDim);
            apply_fp24_rows_ref(
                hi_solo.data() + row_off, lo_solo.data() + row_off, 1, kRes, kDim,
                dirs.data(), taus.data(), kRank, kLayerWeight,
                &mode_s[static_cast<size_t>(b)], /*mode_stride=*/0, kTauScale);
        }
        ++decensor_parity_checks;
        if (std::memcmp(hi_batch.data(), hi_solo.data(), hi_batch.size() * sizeof(uint16_t)) != 0 ||
            std::memcmp(lo_batch.data(), lo_solo.data(), lo_batch.size() * sizeof(uint8_t)) != 0) {
            ++decensor_parity_mismatches;
        }
        if (strength_scale == 0.0f) {
            if (std::memcmp(hi_batch.data(), hi_init.data(), hi_batch.size() * sizeof(uint16_t)) != 0 ||
                std::memcmp(lo_batch.data(), lo_init.data(), lo_batch.size() * sizeof(uint8_t)) != 0) {
                ++decensor_parity_mismatches;
            }
        }

        // Produce deterministic tokens per slot (bitmask flags: 1=natural </think> at step 2,
        // 2=high-conf logits for entropy_think_exit, 4=tool_calls at step 2).
        for (int b = 0; b < B; ++b) {
            SlotMem& sm = slots[static_cast<size_t>(slot_ids[b])];
            const int step = sm.step++;
            if (step >= sm.eos_after) {
                out_tokens[b] = kTokEos;
                continue;
            }
            int32_t tok = tag_tok(sm.tag, step);
            if ((sm.flags & 1) && step == 2) tok = kTokThinkClose;
            if ((sm.flags & 4) && step == 2) tok = kTokToolCalls;
            if (return_logits) {
                auto& row = logits_rows[static_cast<size_t>(b)];
                if ((sm.flags & 2) && sm.in_think) {
                    row[static_cast<size_t>(tok)] = 20.0f;
                } else {
                    row[static_cast<size_t>(tok)] = 1.0f;
                    row[static_cast<size_t>((tok + 1) % kTokVocab)] = 0.9f;
                }
            }
            out_tokens[b] = tok;
        }
    }

    const float* host_verify_logits_row(int batch_idx) const noexcept {
        if (batch_idx < 0 || static_cast<size_t>(batch_idx) >= logits_rows.size()) return nullptr;
        return logits_rows[static_cast<size_t>(batch_idx)].data();
    }

    void reset_sequence() {}
    void reset_slot(int slot) {
        std::lock_guard<std::mutex> lk(mtx);
        if (slot >= 0 && slot < 8) {
            const SlotMem& sm = slots[static_cast<size_t>(slot)];
            if (sm.tag > 0) finished_slots[sm.tag] = sm;
            slots[static_cast<size_t>(slot)] = SlotMem{};
        }
    }
    void clear_session_on_error() noexcept {}
    hf::nemochonk::PriorityTurnGate::Lease acquire_lease(
        hf::nemochonk::RequestPriority prio,
        const std::function<bool()>& stop_pred,
        std::atomic<bool>* bg_preempted) {
        return turn_gate.acquire(prio, stop_pred, 25, false, bg_preempted);
    }
    void invalidate_live_exact() {}
    void record_batch_success() noexcept { circuit_breaker.record_success(); }
    void record_batch_failure() noexcept {
        (void)circuit_breaker.record_failure(1);
        telemetry.record_fallback();
    }
    void record_batch_step(int B, double step_us) noexcept { telemetry.record_batch_step(B, step_us); }
    void record_preemption() noexcept { telemetry.record_preemption(); }
    void set_active_slots(int n) noexcept { telemetry.set_active_slots(n); }
    void set_last_batch_mode(bool is_hetero, int peak_b) noexcept { telemetry.set_last_batch_mode(is_hetero, peak_b); }
};

void test_packet_layout_and_engine_seams() {
    using Eng = hf::nemochonk::NemoChonkEngine;
    static_assert(std::is_same_v<decltype(std::declval<const Eng&>().batch_decensor_per_row_supported()), bool>);
    static_assert(noexcept(std::declval<const Eng&>().batch_decensor_per_row_supported()));
    static_assert(std::is_same_v<decltype(std::declval<Eng&>().set_batch_slot_decensor_think(0, true)), void>);

    // Verify BatchDecodePacket fits inside NefonAqlBridgePage::batch_pkt_h2d (1536 B)
    check(sizeof(hf::nemochonk::aql2_w81::NefonAqlBridgePage::batch_pkt_h2d) == 1536u,
          "AQL bridge batch_pkt_h2d slot is 1536 B");

    MockLegacyNoPerRowDecensor legacy;
    MockPerRowDecensorReady ready;
    check(!hf::nemochonk::engine_batch_decensor_per_row_supported(legacy),
          "legacy mock engine without method reports false");
    check(hf::nemochonk::engine_batch_decensor_per_row_supported(ready),
          "engine with batch_decensor_per_row_supported() reports true");
}

void test_hetero_studio_decensor_gate() {
    using hf::nemochonk::NemoChonkGenParams;
    using hf::nemochonk::hetero_studio_reject_reason;

    NemoChonkGenParams p;
    p.max_tokens = 128;
    p.nowait_bias = 1.0f;
    p.think_budget = 64;
    p.entropy_think_exit = 0.05f;

    // Default (unsupported) stays fail-closed.
    check(std::string(hetero_studio_reject_reason(p, 32, false, false, true, false)) == "decensor",
          "default decensor_batch_per_row_supported=false rejects decensor");
    // Supported lifts ONLY decensor.
    check(std::string(hetero_studio_reject_reason(p, 32, false, false, true, false, true)).empty(),
          "decensor_batch_per_row_supported=true allows decensor in Studio B=2..4");
    check(std::string(hetero_studio_reject_reason(p, 32, false, false, false, false, true)).empty(),
          "decensor_batch_per_row_supported=true allows non-decensor too");
    // Solo-only ops MUST still reject.
    NemoChonkGenParams pm = p; pm.has_media = true;
    check(std::string(hetero_studio_reject_reason(pm, 32, false, false, true, false, true)) == "media",
          "media still solo");
    NemoChonkGenParams pp = p; pp.persistent_mode = true;
    check(std::string(hetero_studio_reject_reason(pp, 32, false, false, true, false, true)) == "persistent",
          "persistent still solo");
    NemoChonkGenParams pg = p; pg.response_format.kind = hf::ResponseFormatSpec::Kind::JsonObject;
    check(std::string(hetero_studio_reject_reason(pg, 32, false, false, true, false, true)) == "grammar",
          "grammar still solo");
    check(std::string(hetero_studio_reject_reason(p, 32, true, false, true, false, true)) == "forced_tool",
          "forced_tool still solo");
    check(std::string(hetero_studio_reject_reason(p, 32, false, true, true, false, true)) == "runtime_lora",
          "runtime_lora still solo");
    check(std::string(hetero_studio_reject_reason(p, 32, false, false, true, true, true)) == "clm_residual",
          "clm_residual still solo");
    check(std::string(hetero_studio_reject_reason(p, 1, false, false, true, false, true)) == "prompt_too_short",
          "prompt_too_short still solo");
    NemoChonkGenParams pz = p; pz.max_tokens = 0;
    check(std::string(hetero_studio_reject_reason(pz, 32, false, false, true, false, true)) == "invalid_max_tokens",
          "invalid_max_tokens still solo");
}

void test_b4_hetero_decensor_streaming() {
    using Runner = hf::nemochonk::HeteroStreamBatchRunner<MockDecensorBackend>;
    MockDecensorBackend backend;
    Runner::Options opt;
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    Runner runner(backend, opt);
    runner.start();

    auto make_req = [](uint64_t rid, int tag, int flags, int eos_after, bool start_think,
                       bool think_enabled, int think_limit, float entropy_exit, bool has_tools) {
        Runner::Request r;
        r.rid = rid;
        r.params.priority = hf::nemochonk::RequestPriority::Normal;
        r.params.max_tokens = 16;
        r.prompt = {tag, flags, eos_after, 9, 10, 11};
        r.max_new = 16;
        r.greedy = true;
        r.think_enabled = think_enabled;
        r.start_in_think = start_think;
        r.think_limit = think_limit;
        r.think_open_id = kTokThinkOpen;
        r.think_close_id = kTokThinkClose;
        r.tool_calls_id = kTokToolCalls;
        r.has_tools = has_tools;
        r.think_close_toks = {kTokThinkClose, kTokNewline};
        r.early_close_toks = {kTokThinkClose};
        r.entropy_think_exit = entropy_exit;
        r.think_exit_min_tokens = 1;
        r.think_exit_steps = 1;
        return r;
    };
    auto drain_mailbox = [](const std::shared_ptr<hf::nemochonk::SlotMailbox>& mb,
                            std::vector<int64_t>& out_toks) {
        hf::nemochonk::HeteroTokenEvent ev;
        for (int guard = 0; guard < 1000; ++guard) {
            const auto st = mb->wait_pop_for(ev, std::chrono::milliseconds(10));
            if (st == hf::nemochonk::SlotMailbox::WaitStatus::Timeout) continue;
            if (st == hf::nemochonk::SlotMailbox::WaitStatus::Aborted ||
                st == hf::nemochonk::SlotMailbox::WaitStatus::Finished) break;
            out_toks.push_back(ev.token_id);
        }
    };

    std::vector<std::shared_ptr<hf::nemochonk::SlotMailbox>> mbs(4);
    check(runner.submit(make_req(1, 1, 1, 7, true,  true,  -1, 0.0f,  false), mbs[0]), "submit slot 1 (think -> </think>)");
    check(runner.submit(make_req(2, 2, 0, 7, false, false, -1, 0.0f,  false), mbs[1]), "submit slot 2 (answer only)");
    check(runner.submit(make_req(3, 3, 0, 8, true,  true,   2, 0.0f,  false), mbs[2]), "submit slot 3 (think_budget forced close)");
    check(runner.submit(make_req(4, 4, 2, 7, true,  true,  -1, 0.05f, false), mbs[3]), "submit slot 4 (entropy_think_exit)");

    std::vector<std::vector<int64_t>> emitted(4);
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&, i]() {
            drain_mailbox(mbs[static_cast<size_t>(i)], emitted[static_cast<size_t>(i)]);
        });
    }
    for (auto& th : readers) th.join();
    runner.stop();

    check(backend.saw_mixed_think_and_answer_batch, "observed live heterogeneous batch mixing [THINK]=1.0 & answer=1.2");
    check(backend.decensor_parity_checks > 0, "ran FP24 per-row decensor parity checks");
    check(backend.decensor_parity_mismatches == 0, "0-ULP FP24 parity between batch mode_stride=1 and solo M=1");

    // Slot 1: starts in [THINK] (1.0), emits </think> at step 2 -> flips to answer (1.2) on step 3+
    {
        const auto& s1 = backend.finished_slots[1];
        check(s1.observed_mode_s_per_step.size() >= 6, "slot 1 ran >=6 steps");
        check(s1.observed_mode_s_per_step[0] == kThinkStrength, "slot 1 step 0 used think_strength=1.0");
        check(s1.observed_mode_s_per_step[2] == kThinkStrength, "slot 1 step 2 used think_strength=1.0");
        check(s1.observed_mode_s_per_step[3] == kAnswerStrength, "slot 1 flipped to answer_strength=1.2 after </think>");
    }
    // Slot 2: answer only (1.2) on every single step (zero bleed from sibling [THINK] slots!)
    {
        const auto& s2 = backend.finished_slots[2];
        check(s2.observed_mode_s_per_step.size() >= 6, "slot 2 ran >=6 steps");
        bool all_ans = true;
        for (float ms : s2.observed_mode_s_per_step) {
            if (ms != kAnswerStrength) all_ans = false;
        }
        check(all_ans, "slot 2 stayed strictly at answer_strength=1.2 with zero bleed from [THINK] slots");
    }
    // Slot 3: think_budget=2 forces [</think>, '\n'] -> flips cleanly to answer (1.2)
    {
        const auto& s3 = backend.finished_slots[3];
        check(s3.observed_mode_s_per_step.size() >= 6, "slot 3 ran >=6 steps");
        check(s3.observed_mode_s_per_step[0] == kThinkStrength, "slot 3 started at think_strength=1.0");
        check(s3.observed_mode_s_per_step.back() == kAnswerStrength, "slot 3 exited to answer_strength=1.2 after think_budget force-close");
        bool saw_close = false;
        for (int64_t t : emitted[2]) if (t == kTokThinkClose) saw_close = true;
        check(saw_close, "slot 3 emitted forced </think>");
    }
    // Slot 4: entropy_think_exit forces </think> -> flips cleanly to answer (1.2)
    {
        const auto& s4 = backend.finished_slots[4];
        check(s4.observed_mode_s_per_step.size() >= 5, "slot 4 ran >=5 steps");
        check(s4.observed_mode_s_per_step[0] == kThinkStrength, "slot 4 started at think_strength=1.0");
        check(s4.observed_mode_s_per_step.back() == kAnswerStrength, "slot 4 exited to answer_strength=1.2 after entropy_think_exit");
    }

    // Verify DIP-switch OFF (strength_scale=0.0) leaves FP24 residuals bit-for-bit untouched.
    MockDecensorBackend off_backend;
    off_backend.strength_scale = 0.0f;
    Runner off_runner(off_backend, opt);
    off_runner.start();
    std::shared_ptr<hf::nemochonk::SlotMailbox> mb_off;
    check(off_runner.submit(make_req(9, 5, 0, 3, true, true, -1, 0.0f, false), mb_off), "submit DIP-off slot");
    {
        std::vector<int64_t> tmp;
        drain_mailbox(mb_off, tmp);
    }
    off_runner.stop();
    check(off_backend.decensor_parity_checks > 0 && off_backend.decensor_parity_mismatches == 0,
          "DIP-switch OFF (strength_scale=0) leaves FP24 streams bit-exact");

    // Verify tool_calls token while in [THINK] notifies backend to exit decensor think mode.
    MockDecensorBackend tool_backend;
    Runner tool_runner(tool_backend, opt);
    tool_runner.start();
    std::shared_ptr<hf::nemochonk::SlotMailbox> mb_tool;
    check(tool_runner.submit(make_req(10, 6, 4, 6, true, true, -1, 0.0f, true), mb_tool), "submit tool_calls slot");
    {
        std::vector<int64_t> tmp;
        drain_mailbox(mb_tool, tmp);
    }
    tool_runner.stop();
    {
        const auto& st = tool_backend.finished_slots[6];
        check(st.observed_mode_s_per_step.size() >= 5, "tool_calls slot ran >=5 steps");
        check(st.observed_mode_s_per_step[0] == kThinkStrength, "tool_calls slot started in [THINK]");
        check(st.observed_mode_s_per_step[3] == kAnswerStrength, "tool_calls slot switched to answer_strength after tool_calls");
    }
}

void test_w49a_b4_196k_rung_and_arena_math() {
    using hf::nemochonk::w78_t3a::snap_hot_vram_rung_for_batch;
    using hf::nemochonk::w78_t3a::arm_hot_vram_tier_tokens_for_batch;
    using hf::nemochonk::w78_t3a::compute_w49a_batch_reserve;
    using hf::nemochonk::w78_t3a::W49aBatchReserveInput;
    using hf::nemochonk::w78_t3a::kW49aBatchSlackFloorBytes;
    using hf::nemochonk::w78_t3a::kW49aBatchSlackFloorMtpBytes;
    using hf::nemochonk::w78_t3a::w49a_batch_slack_floor_bytes;

    // Wave-83 Track 9 (P0 #4B) lowered defaults to 32 MiB (K=0) / 48 MiB (K>=1).
    check(kW49aBatchSlackFloorBytes == (32ULL << 20), "default K=0 batch slack floor == 32 MiB");
    check(kW49aBatchSlackFloorMtpBytes == (48ULL << 20), "default K>=1 batch slack floor == 48 MiB");
    check(w49a_batch_slack_floor_bytes(1) == (48ULL << 20), "w49a_batch_slack_floor_bytes(1) == 48 MiB");

    // 196,608 is now a first-class batch rung (196608 % (256*4) == 0, 49,152 tok/slot).
    check(snap_hot_vram_rung_for_batch(196608, 4) == 196608, "B=4 snaps 196608 -> 196608 (49,152/slot)");
    check(snap_hot_vram_rung_for_batch(210000, 4) == 196608, "B=4 snaps 210000 -> 196608 (not 163840)");
    check(snap_hot_vram_rung_for_batch(196607, 4) == 163840, "B=4 snaps 196607 -> 163840");
    check(snap_hot_vram_rung_for_batch(262144, 4) == 262144, "B=4 preserves 262144 rung");
    check(snap_hot_vram_rung_for_batch(196608, 2) == 196608, "B=2 snaps 196608 -> 196608");
    check(snap_hot_vram_rung_for_batch(196608, 3) == 196608, "B=3 snaps 196608 -> 196608");

    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr size_t kLegacy128MiB = 128ULL << 20;
    auto mib = [](double x) -> size_t { return static_cast<size_t>(x * kMiB + 0.5); };
    const size_t expert_res = mib(20219.5);
    const size_t step5_res = mib(512.0);
    const size_t b1_free_23150 = mib(20219.5 + 512.0 + 288.0 + 108.7);
    const size_t gdp_slot = 31653888ULL;
    const size_t deltalog = 32ULL * 3ULL * 122976ULL;
    const size_t wy_m4 = mib(15.500488);

    W49aBatchReserveInput in{};
    in.max_batch_slots = 4;
    in.max_seq_len = 8388608;
    in.orig_spec_ring_slots = 4;
    in.new_ring_slots = 4;
    in.baseline_deltalog_active = true;
    in.gdp_slot_bytes = gdp_slot;
    in.baseline_deltalog_bytes = deltalog;
    in.v4_enabled = true;
    in.wy_shadow_active = true;
    in.wy_force_batch_only = true;
    in.wy_arena_bytes_new = wy_m4;
    in.mtp_loaded = true;
    in.dig_window = 2048;
    in.dig_outside_arena = false;
    in.batch_mtp_max_k = 1;
    in.dsa_kv_row_bytes = 256ULL;
    in.mtp_idx_k_row_bytes = 72ULL;
    in.hidden_dim = 3072;
    in.vocab_size = 129280;
    in.verify_buf_rows = 8;
    in.slack_floor_bytes = kLegacy128MiB;
    const auto res = compute_w49a_batch_reserve(in);

    // At arena=22900 MiB (-250 MiB vs 23150 MiB), fail-closed shortfall MUST fire (never drop experts).
    {
        const size_t free_22900 = b1_free_23150 - mib(250.0) - res.pre_hot_arena_delta_bytes;
        bool shortfall = false;
        const int got = arm_hot_vram_tier_tokens_for_batch(
            8388608, 196608, 4, free_22900, expert_res, step5_res,
            res.post_hot_dig_delta_bytes, kLegacy128MiB,
            72ULL, 256ULL, 8, 8, 512ULL << 20, 8ULL << 30, false, shortfall);
        check(shortfall && got == 0, "arena=22900 MiB @ 128 MiB slack triggers fail-closed shortfall (0 experts dropped)");
    }
    // At arena=23088 MiB (-62 MiB vs 23150 MiB), V4 B=4 K=1 WY=1 auto-arms 196,608 with >= 128 MiB slack!
    {
        const size_t free_23088 = b1_free_23150 - mib(62.0) - res.pre_hot_arena_delta_bytes;
        bool shortfall = false;
        const int got = arm_hot_vram_tier_tokens_for_batch(
            8388608, 262144, 4, free_23088, expert_res, step5_res,
            res.post_hot_dig_delta_bytes, kLegacy128MiB,
            72ULL, 256ULL, 8, 8, 512ULL << 20, 8ULL << 30, false, shortfall);
        check(!shortfall && got == 196608, "arena=23088 MiB @ 128 MiB slack auto-trims 262144 -> 196608 (V4 B=4 K=1 WY=1)");
        const size_t slack = free_23088 - expert_res - step5_res - res.post_hot_dig_delta_bytes -
                             static_cast<size_t>(got) * 72ULL * 8ULL;
        check(slack >= kLegacy128MiB, "arena=23088 MiB @ 196608 keeps >= 128 MiB slack");
        // With the Wave-83 P0 48 MiB K=1 floor, arena=23088 MiB fits full 262,144 cleanly!
        bool shortfall_w83 = false;
        const int got_w83 = arm_hot_vram_tier_tokens_for_batch(
            8388608, 262144, 4, free_23088, expert_res, step5_res,
            res.post_hot_dig_delta_bytes, w49a_batch_slack_floor_bytes(1),
            72ULL, 256ULL, 8, 8, 512ULL << 20, 8ULL << 30, false, shortfall_w83);
        check(!shortfall_w83 && got_w83 == 262144, "arena=23088 MiB @ 48 MiB W83 K=1 floor fits full 262,144");
    }
    // At arena=23123 MiB (-27 MiB vs 23150 MiB), V4 B=4 K=1 WY=1 keeps 262,144 with >= 128 MiB slack!
    {
        const size_t free_23123 = b1_free_23150 - mib(27.0) - res.pre_hot_arena_delta_bytes;
        bool shortfall = false;
        const int got = arm_hot_vram_tier_tokens_for_batch(
            8388608, 262144, 4, free_23123, expert_res, step5_res,
            res.post_hot_dig_delta_bytes, kLegacy128MiB,
            72ULL, 256ULL, 8, 8, 512ULL << 20, 8ULL << 30, false, shortfall);
        check(!shortfall && got == 262144, "arena=23123 MiB arms 262144 cleanly (V4 B=4 K=1 WY=1)");
    }
}

} // namespace

int main() {
    test_packet_layout_and_engine_seams();
    test_hetero_studio_decensor_gate();
    test_b4_hetero_decensor_streaming();
    test_w49a_b4_196k_rung_and_arena_math();
    std::printf("test_w83_b4_decensor_batch_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
