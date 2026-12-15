#pragma once

#include "chat_encoder.hpp"
#include "http_server.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_engine.hpp"
#include "tokenizer.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace hf {
namespace qwen4exp {

struct Qwen4ExpGenParams {
    int max_tokens = 4096;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    int think_budget = -1;
    bool start_in_think = false;
    std::vector<std::string> stop_sequences;
};

struct Qwen4ExpGenResult {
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
// backed by Qwen4ExpEngine (3-tier VRAM / Host-RAM / NVMe MoE offloading).
class Qwen4ExpHttpServer {
public:
    Qwen4ExpHttpServer(Qwen4ExpEngine& engine,
                       const Qwen4Tokenizer& tokenizer,
                       const ServerConfig& cfg,
                       Qwen4ExpDraftModel* draft_model = nullptr,
                       int draft_k = 5,
                       std::string session_file = {});
    ~Qwen4ExpHttpServer();

    void run();
    void stop();

private:
    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state) const;

    // Runs prefill (reusing exact history prefix if prompt extends current engine sequence)
    // and token-by-token decode under gen_mtx_. `on_token(tok_id)` returns false to abort.
    Qwen4ExpGenResult run_generation(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const Qwen4ExpGenParams& params,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool is_anthropic,
        bool is_stream);

    int effective_max_ctx() const;

    Qwen4ExpEngine& engine_;
    const Qwen4Tokenizer& tok_;
    Qwen4ChatEncoder chat_;
    ServerConfig cfg_;
    Qwen4ExpDraftModel* draft_ = nullptr;
    int draft_k_ = 5;
    std::string session_file_;
    std::mutex gen_mtx_;

    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<uint64_t> cancelled_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_prefix_hit_tokens_{0};
    std::atomic<uint64_t> total_output_tokens_{0};
    std::atomic<uint64_t> total_prefill_us_{0};
    std::atomic<uint64_t> total_decode_us_{0};
    std::atomic<uint64_t> total_decode_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_requested_{false};
    LiveTelemetry telemetry_;
    void* svr_ptr_ = nullptr;

    std::vector<int64_t> forced_close_think_;
};

} // namespace qwen4exp
} // namespace hf
