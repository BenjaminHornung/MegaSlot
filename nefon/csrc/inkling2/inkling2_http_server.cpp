#include "inkling2_http_server.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <httplib.h>
#include <json.hpp>
#include <numeric>
#include <random>

namespace hf {
namespace inkling2 {

namespace {

uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

} // namespace

Inkling2HttpServer::Inkling2HttpServer(
    Inkling2Engine& engine,
    const Inkling2Tokenizer& tokenizer,
    const ServerConfig& cfg)
    : engine_(engine), tok_(tokenizer), cfg_(cfg) {}

void Inkling2HttpServer::stop() {
    if (svr_ptr_) {
        static_cast<httplib::Server*>(svr_ptr_)->stop();
    }
}

int32_t Inkling2HttpServer::sample_logits(
    const std::vector<float>& logits,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state) const
{
    const int V = int(logits.size());
    if (temperature <= 1e-5f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    const int K = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(K);

    const float inv_t = 1.0f / temperature;
    const float max_l = logits[idx[0]] * inv_t;
    std::vector<float> probs(K);
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = std::exp(logits[idx[i]] * inv_t - max_l);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    int cut = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float r = float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u);
    float total_cut = 0.0f;
    for (int i = 0; i < cut; ++i) total_cut += probs[i];
    r *= total_cut;

    float cum = 0.0f;
    for (int i = 0; i < cut; ++i) {
        cum += probs[i];
        if (r <= cum) return idx[i];
    }
    return idx[cut - 1];
}

void Inkling2HttpServer::run() {
    httplib::Server svr;
    svr_ptr_ = &svr;

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok","arch":"inkling2_loop"})", "application/json");
    });

    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        nlohmann::json body = {
            {"object", "list"},
            {"data", {{
                {"id", cfg_.model_id},
                {"object", "model"},
                {"owned_by", "nefon-inkling2"}
            }}}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", e.what()}}).dump(), "application/json");
            return;
        }

        const auto messages = body.contains("messages") ? body["messages"] : nlohmann::json::array();
        const auto tools    = body.contains("tools") ? body["tools"] : nlohmann::json();
        const std::string effort = body.value("reasoning_effort", "high");
        const float temperature = body.value("temperature", 0.0f);
        const float top_p = body.value("top_p", 0.95f);
        const int top_k = body.value("top_k", 40);
        const int max_tokens = std::min(body.value("max_tokens", cfg_.default_max_tokens), cfg_.cap_max_tokens);
        const bool stream = body.value("stream", false);

        const std::string prompt = format_inkling2_chat_prompt(messages, tools, effort);
        const std::vector<int32_t> prompt_ids = tok_.encode(prompt, true);

        const uint64_t rid = ++req_count_;
        const std::string req_id = "chatcmpl-inkling2-" + std::to_string(rid);
        uint64_t rng = 0x517CC1B727220A95ULL ^ rid;

        if (!stream) {
            std::lock_guard<std::mutex> lk(gen_mtx_);
            const auto t0 = std::chrono::steady_clock::now();
            engine_.reset_cache();
            std::vector<float> logits(engine_.vocab_size());
            engine_.forward(prompt_ids.data(), int(prompt_ids.size()), logits.data());
            const auto t_prefill = std::chrono::steady_clock::now();

            std::vector<int32_t> gen_ids;
            gen_ids.reserve(size_t(max_tokens));
            std::string finish_reason = "length";

            for (int step = 0; step < max_tokens; ++step) {
                int32_t next_tok = sample_logits(logits, temperature, top_p, top_k, rng);
                if (tok_.is_stop_token(next_tok)) {
                    finish_reason = "stop";
                    break;
                }
                gen_ids.push_back(next_tok);
                if (step + 1 < max_tokens) {
                    engine_.forward(&next_tok, 1, logits.data());
                }
            }
            const auto t_end = std::chrono::steady_clock::now();
            const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();
            const double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
            const double dec_tps    = (decode_ms > 0.0 && !gen_ids.empty()) ? (1000.0 * double(gen_ids.size()) / decode_ms) : 0.0;

            std::printf("[Inkling2 Req #%llu] in=%zu out=%zu | prefill=%.1fms | dec=%.2f tok/s\n",
                        static_cast<unsigned long long>(rid), prompt_ids.size(), gen_ids.size(), prefill_ms, dec_tps);

            const std::string raw = tok_.decode(gen_ids, false);
            const auto parsed = parse_inkling2_response(raw);
            if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";

            nlohmann::json msg = {{"role", "assistant"}, {"content", parsed.content}};
            if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = parsed.reasoning_content;
            if (!parsed.tool_calls.empty()) msg["tool_calls"] = parsed.tool_calls;

            nlohmann::json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"model", cfg_.model_id},
                {"choices", {{
                    {"index", 0},
                    {"message", msg},
                    {"finish_reason", finish_reason}
                }}},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + gen_ids.size()}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE mode
        res.set_chunked_content_provider("text/event-stream",
            [this, prompt_ids, max_tokens, temperature, top_p, top_k, req_id, rng](size_t, httplib::DataSink& sink) mutable {
                std::lock_guard<std::mutex> lk(gen_mtx_);
                engine_.reset_cache();
                std::vector<float> logits(engine_.vocab_size());
                engine_.forward(prompt_ids.data(), int(prompt_ids.size()), logits.data());

                std::string finish_reason = "length";
                for (int step = 0; step < max_tokens; ++step) {
                    int32_t next_tok = sample_logits(logits, temperature, top_p, top_k, rng);
                    if (tok_.is_stop_token(next_tok)) {
                        finish_reason = "stop";
                        break;
                    }
                    std::string piece = tok_.decode_one(next_tok, true);
                    if (!piece.empty()) {
                        nlohmann::json chunk = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"model", cfg_.model_id},
                            {"choices", {{
                                {"index", 0},
                                {"delta", {{"content", piece}}},
                                {"finish_reason", nullptr}
                            }}}
                        };
                        std::string line = "data: " + chunk.dump() + "\n\n";
                        if (!sink.write(line.data(), line.size())) return false;
                    }
                    if (step + 1 < max_tokens) {
                        engine_.forward(&next_tok, 1, logits.data());
                    }
                }
                nlohmann::json done_chunk = {
                    {"id", req_id},
                    {"object", "chat.completion.chunk"},
                    {"model", cfg_.model_id},
                    {"choices", {{
                        {"index", 0},
                        {"delta", nlohmann::json::object()},
                        {"finish_reason", finish_reason}
                    }}}
                };
                std::string end_str = "data: " + done_chunk.dump() + "\n\ndata: [DONE]\n\n";
                sink.write(end_str.data(), end_str.size());
                sink.done();
                return true;
            });
    });

    std::printf("[Server] Nefon Inkling-2-Mini (48-pass Looped MoE) listening on http://%s:%d/v1 (model=%s)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str());
    svr.listen(cfg_.host, cfg_.port);
    svr_ptr_ = nullptr;
}

} // namespace inkling2
} // namespace hf
