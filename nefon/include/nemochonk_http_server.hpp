#pragma once

#include "http_server.hpp"
#include "json.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_engine.hpp"
#include "prefix_telemetry.hpp"
#include "tekken_tokenizer.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {

struct NemoChonkGenParams {
    int max_tokens = 4096;
    float temperature = 0.0f;
    float top_p = 0.95f;
    float min_p = 0.0f;
    int top_k = 0; // <= 0 disables top_k truncation (OpenAI behavior)
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int think_budget = -1;
    int client_think_budget = 0;
    std::string reasoning_effort;
    bool start_in_think = false;
    bool allow_parallel_tools = true;
    std::vector<std::string> stop_sequences;
    std::unordered_map<int32_t, float> logit_bias;
    std::vector<int64_t> forced_after_think;
};

struct NemoChonkGenResult {
    std::vector<int64_t> gen_ids;
    std::string finish_reason = "length";
    std::string matched_stop_sequence;
    size_t prefix_hit = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t spec_steps = 0;
    uint64_t spec_accepted = 0;
    uint64_t m1_steps = 0;
    bool aborted = false;
    bool think_forced = false;
};

struct NemoChonkMetricsSnapshot {
    uint64_t requests_total = 0;
    uint64_t requests_completed_total = 0;
    uint64_t errors_total = 0;
    uint64_t requests_cancelled_total = 0;
    uint64_t requests_zero_output_total = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t prefix_hit_tokens_total = 0;
    uint64_t prefix_full_hits_total = 0;
    uint64_t prefix_cold_total = 0;
    uint64_t prefix_mismatch_early_total = 0;
    uint64_t prefix_mismatch_late_total = 0;
    uint64_t output_tokens_total = 0;
    uint64_t reasoning_tokens_total = 0;
    double prefill_seconds_total = 0.0;
    double decode_seconds_total = 0.0;
    uint64_t decode_tokens_total = 0;
    uint64_t spec_steps_total = 0;
    uint64_t spec_accepted_tokens_total = 0;
    uint64_t m1_steps_total = 0;
    uint64_t think_budget_forced_total = 0;
    bool busy = false;
    int seq_len = 0;
    int effective_max_context_tokens = 0;
    size_t device_memory_used_bytes = 0;
    size_t device_memory_total_bytes = 0;
    NemoChonkKvMode kv_mode = NemoChonkKvMode::Auto;
    bool statetier_int8 = false;
    NemoChonkMoeStats moe{};
    NemoChonkPrefixCacheStats prefix_cache{};
};

/// Format NemoChonk Prometheus text exposition (`/metrics`).
std::string format_nemochonk_prometheus_metrics(const NemoChonkMetricsSnapshot& snap);

/// Pure prefill plan helper so prefix-cache hits never exceed current_seq_len() or
/// cause eval_prefill() to throw `start_pos > current_seq_len`.
struct NemoChonkPrefillPlan {
    size_t prefix_hit = 0;
    size_t eval_start = 0;
    bool reset_before_prefill = false;
};

inline NemoChonkPrefillPlan plan_nemochonk_prefill(
    size_t prompt_len,
    size_t raw_prefix_hit,
    int current_seq_len) noexcept
{
    NemoChonkPrefillPlan plan{};
    if (prompt_len == 0) {
        return plan;
    }
    plan.prefix_hit = (raw_prefix_hit >= prompt_len) ? (prompt_len - 1) : raw_prefix_hit;
    const size_t cur_len = (current_seq_len > 0) ? static_cast<size_t>(current_seq_len) : 0;
    // Always pass full prompt at eval_start=0 so NemoChonkEngine::eval_prefill either reuses
    // matching live history or restores the cached prefix snapshot via restore_longest_prefix().
    // When cached prefix_hit exceeds live current_seq_len(), reset first so eval_prefill
    // restores the longer cached snapshot instead of only keeping the shorter live prefix.
    plan.eval_start = 0;
    plan.reset_before_prefill = (plan.prefix_hit > cur_len);
    return plan;
}

/// Serialize JSON safely, replacing truncated or invalid UTF-8 sequences with U+FFFD
/// instead of throwing nlohmann::json::type_error.
inline std::string safe_json_dump(const nlohmann::json& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

// Standalone OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/1.1 + SSE server
// backed by NemoChonkEngine (Mistral-5 hybrid GDP + DSA + Shortcut-MoE + MTP).
class NemoChonkHttpServer {
public:
    NemoChonkHttpServer(NemoChonkEngine& engine,
                        const TekkenTokenizer& tok,
                        const ServerConfig& cfg,
                        std::string session_file = {},
                        int mtp_draft_k = 0);
    ~NemoChonkHttpServer();

    NemoChonkHttpServer(const NemoChonkHttpServer&) = delete;
    NemoChonkHttpServer& operator=(const NemoChonkHttpServer&) = delete;

    void run();
    void stop();

private:
    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        const NemoChonkGenParams& params,
        const std::vector<int64_t>& gen_ids,
        uint64_t& rng_state,
        int32_t banned_tok = -1) const;

    NemoChonkGenResult run_generation(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const NemoChonkGenParams& params,
        const nlohmann::json& tools,
        const std::string& forced_tool_name,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool is_anthropic,
        bool is_stream,
        const std::function<bool()>& cancel_check = nullptr);

    int effective_max_ctx() const;

    NemoChonkEngine& engine_;
    const TekkenTokenizer& tok_;
    Mistral5ChatEncoder chat_;
    ServerConfig cfg_;
    std::string session_file_;
    int mtp_draft_k_ = 3;
    std::mutex gen_mtx_;

    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<uint64_t> cancelled_{0};
    std::atomic<uint64_t> zero_output_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_prefix_hit_tokens_{0};
    std::atomic<uint64_t> total_output_tokens_{0};
    std::atomic<uint64_t> total_reasoning_tokens_{0};
    std::atomic<uint64_t> total_prefill_us_{0};
    std::atomic<uint64_t> total_decode_us_{0};
    std::atomic<uint64_t> total_decode_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_m1_steps_{0};
    std::atomic<uint64_t> total_think_forced_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_requested_{false};

    PrefixHitTelemetry prefix_telemetry_;
    LiveTelemetry telemetry_;
    void* svr_ptr_ = nullptr;
};

} // namespace nemochonk
} // namespace hf
