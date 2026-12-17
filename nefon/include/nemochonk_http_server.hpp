#pragma once

#include "http_server.hpp"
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
    int top_k = 40;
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

// Standalone OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/1.1 + SSE server
// backed by NemoChonkEngine (Mistral-5 hybrid GDP + DSA + Shortcut-MoE + MTP).
class NemoChonkHttpServer {
public:
    NemoChonkHttpServer(NemoChonkEngine& engine,
                        const TekkenTokenizer& tok,
                        const ServerConfig& cfg,
                        std::string session_file = {});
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
        uint64_t& rng_state) const;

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
