#pragma once

#include "http_server.hpp"
#include "inkling2_chat.hpp"
#include "inkling2_dflash2.cuh"
#include "inkling2_dspark.cuh"
#include "inkling2_engine.hpp"
#include <atomic>
#include <mutex>

namespace hf {
namespace inkling2 {

// OpenAI-compatible HTTP/1.1 + SSE server backed by Inkling2Engine.
class Inkling2HttpServer {
public:
    Inkling2HttpServer(Inkling2Engine& engine,
                       const Inkling2Tokenizer& tokenizer,
                       const ServerConfig& cfg,
                       DSparkDrafter* dspark = nullptr,
                       DFlash2Drafter* dflash2 = nullptr,
                       bool is_igpu = false);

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

    // Lossless multi-turn prefix cache helper (must be called under gen_mtx_).
    // Returns number of prefix tokens reused without recomputation.
    size_t prefill_with_prefix_cache(
        const std::vector<int32_t>& prompt_ids,
        const std::string& prompt_text,
        float* logits_out);

    void update_cached_tokens(const std::vector<int32_t>& history);

    Inkling2Engine& engine_;
    const Inkling2Tokenizer& tok_;
    ServerConfig cfg_;
    DSparkDrafter* dspark_ = nullptr;
    DFlash2Drafter* dflash2_ = nullptr;
    bool is_igpu_ = false;
    std::mutex gen_mtx_;
    std::vector<int32_t> cached_tokens_;
    std::vector<int32_t> snap_tokens_[Inkling2Engine::NUM_PREFIX_SNAPS];
    std::atomic<uint64_t> req_count_{0};
    void* svr_ptr_ = nullptr;
};

} // namespace inkling2
} // namespace hf
