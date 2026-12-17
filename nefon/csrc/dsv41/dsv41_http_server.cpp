#include "dsv41_http_server.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <httplib.h>
#include <json.hpp>
#include <thread>

namespace hf {
namespace dsv41 {

namespace {

using json = nlohmann::json;

int64_t now_epoch_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string extract_text_content(const json& msg) {
    if (!msg.contains("content") || msg["content"].is_null()) return {};
    if (msg["content"].is_string()) return msg["content"].get<std::string>();
    if (msg["content"].is_array()) {
        std::string out;
        for (const auto& part : msg["content"]) {
            if (part.is_object() && part.value("type", "") == "text") {
                out += part.value("text", "");
            }
        }
        return out;
    }
    return {};
}

void split_think_content(const std::string& raw, std::string& reasoning, std::string& content) {
    reasoning.clear();
    content = raw;
    const std::string open_tag = "<think>";
    const std::string close_tag = "</think>";
    const size_t cpos = raw.find(close_tag);
    if (cpos != std::string::npos) {
        size_t opos = raw.find(open_tag);
        size_t rstart = (opos != std::string::npos && opos < cpos) ? (opos + open_tag.size()) : 0;
        reasoning = raw.substr(rstart, cpos - rstart);
        content = raw.substr(cpos + close_tag.size());
    }
}

bool match_stop_sequence(const std::string& text, const std::vector<std::string>& stops, size_t& cut_pos) {
    cut_pos = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        const size_t p = text.find(s);
        if (p != std::string::npos && (cut_pos == std::string::npos || p < cut_pos)) {
            cut_pos = p;
        }
    }
    return cut_pos != std::string::npos;
}

} // namespace

Dsv41HttpServer::Dsv41HttpServer(
    Dsv41Engine& engine,
    const Dsv41Tokenizer& tokenizer,
    const ServerConfig& cfg
)
    : engine_(engine), tok_(tokenizer), cfg_(cfg), svr_(std::make_unique<httplib::Server>()) {
    if (cfg_.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
        cfg_.model_id = "deepseek-v4.1-flash-1214";
    }
}

Dsv41HttpServer::~Dsv41HttpServer() {
    stop();
}

void Dsv41HttpServer::stop() {
    stop_requested_.store(true, std::memory_order_release);
    if (svr_) svr_->stop();
}

void Dsv41HttpServer::run() {
    svr_->Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        json j = {
            {"status", "ok"},
            {"model", cfg_.model_id},
            {"arch", "deepseek_v41"},
            {"requests", total_requests_.load()},
            {"prompt_tokens", total_prompt_tokens_.load()},
            {"output_tokens", total_output_tokens_.load()},
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        uint64_t vh = 0, lh = 0, cm = 0;
        engine_.get_moe_stats(vh, lh, cm);
        std::string txt;
        txt += "nefon_dsv41_requests_total " + std::to_string(total_requests_.load()) + "\n";
        txt += "nefon_dsv41_prompt_tokens_total " + std::to_string(total_prompt_tokens_.load()) + "\n";
        txt += "nefon_dsv41_output_tokens_total " + std::to_string(total_output_tokens_.load()) + "\n";
        txt += "nefon_dsv41_moe_static_hits_total " + std::to_string(vh) + "\n";
        txt += "nefon_dsv41_moe_lru_hits_total " + std::to_string(lh) + "\n";
        txt += "nefon_dsv41_moe_cold_misses_total " + std::to_string(cm) + "\n";
        res.set_content(txt, "text/plain; version=0.0.4");
    });

    svr_->Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json j = {
            {"object", "list"},
            {"data", json::array({{
                {"id", cfg_.model_id},
                {"object", "model"},
                {"created", now_epoch_s()},
                {"owned_by", "nefon"},
                {"max_model_len", engine_.options().max_seq_len}
            }})}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON body\"}}", "application/json");
            return;
        }

        std::vector<Dsv41ChatMessage> msgs;
        if (body.contains("messages") && body["messages"].is_array()) {
            for (const auto& m : body["messages"]) {
                Dsv41ChatMessage cm;
                cm.role = m.value("role", "user");
                cm.content = extract_text_content(m);
                msgs.push_back(std::move(cm));
            }
        }
        if (msgs.empty()) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"messages array is required\"}}", "application/json");
            return;
        }

        bool enable_thinking = body.value("enable_thinking", true);
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
            enable_thinking = body["chat_template_kwargs"].value("thinking", enable_thinking);
        }
        const std::string prompt_str = tok_.format_chat(msgs, true, enable_thinking);
        const std::vector<int32_t> prompt_ids = tok_.encode(prompt_str, false);

        Dsv41GenParams params;
        params.max_tokens = std::clamp(body.value("max_tokens", cfg_.default_max_tokens), 1, cfg_.cap_max_tokens);
        params.temperature = body.value("temperature", 0.0f);
        params.top_p = body.value("top_p", 0.95f);
        params.top_k = body.value("top_k", 40);
        params.use_dspark = engine_.options().enable_dspark;

        std::vector<std::string> stops;
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) {
                for (const auto& s : body["stop"]) if (s.is_string()) stops.push_back(s.get<std::string>());
            }
        }

        const bool stream = body.value("stream", false);
        const std::string model_name = body.value("model", cfg_.model_id);
        const std::string req_id = "chatcmpl-" + std::to_string(total_requests_.fetch_add(1) + 1);

        if (!stream) {
            Dsv41GenResult r;
            std::string raw_out;
            {
                std::lock_guard<std::mutex> lk(gen_mtx_);
                params.on_token = [&](int32_t tid) -> bool {
                    if (stop_requested_.load(std::memory_order_acquire)) return false;
                    raw_out += tok_.decode_token(tid);
                    size_t cut = std::string::npos;
                    if (!stops.empty() && match_stop_sequence(raw_out, stops, cut)) {
                        raw_out.resize(cut);
                        return false;
                    }
                    return true;
                };
                r = engine_.generate(prompt_ids, params);
            }
            total_prompt_tokens_.fetch_add(prompt_ids.size());
            total_output_tokens_.fetch_add(r.gen_ids.size());

            std::string reasoning, content;
            split_think_content(raw_out, reasoning, content);
            json msg_obj = {{"role", "assistant"}, {"content", content}};
            if (!reasoning.empty()) msg_obj["reasoning_content"] = reasoning;

            json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", now_epoch_s()},
                {"model", model_name},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", msg_obj},
                    {"finish_reason", r.finish_reason}
                }})},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", r.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + r.gen_ids.size()}
                }},
                {"timings", {
                    {"prefill_ms", r.prefill_ms},
                    {"decode_ms", r.decode_ms},
                    {"used_photon", r.used_photon},
                    {"spec_steps", r.spec_steps},
                    {"spec_accepted", r.spec_accepted}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE
        res.set_chunked_content_provider("text/event-stream",
            [this, prompt_ids, params, stops, model_name, req_id](size_t, httplib::DataSink& sink) mutable {
                struct StreamState {
                    std::mutex mtx;
                    std::condition_variable cv;
                    std::deque<std::string> chunks;
                    bool done = false;
                    bool aborted = false;
                };
                auto st = std::make_shared<StreamState>();
                std::thread worker([this, st, prompt_ids, params, stops, model_name, req_id]() mutable {
                    std::lock_guard<std::mutex> lk(gen_mtx_);
                    std::string raw_acc;
                    params.on_token = [&](int32_t tid) -> bool {
                        if (stop_requested_.load(std::memory_order_acquire) || st->aborted) return false;
                        const std::string piece = tok_.decode_token(tid);
                        raw_acc += piece;
                        size_t cut = std::string::npos;
                        if (!stops.empty() && match_stop_sequence(raw_acc, stops, cut)) {
                            return false;
                        }
                        if (!piece.empty()) {
                            json ev = {
                                {"id", req_id},
                                {"object", "chat.completion.chunk"},
                                {"created", now_epoch_s()},
                                {"model", model_name},
                                {"choices", json::array({{
                                    {"index", 0},
                                    {"delta", {{"content", piece}}},
                                    {"finish_reason", nullptr}
                                }})}
                            };
                            std::lock_guard<std::mutex> qlk(st->mtx);
                            st->chunks.push_back("data: " + ev.dump() + "\n\n");
                            st->cv.notify_one();
                        }
                        return true;
                    };
                    auto r = engine_.generate(prompt_ids, params);
                    total_prompt_tokens_.fetch_add(prompt_ids.size());
                    total_output_tokens_.fetch_add(r.gen_ids.size());
                    json end_ev = {
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"created", now_epoch_s()},
                        {"model", model_name},
                        {"choices", json::array({{
                            {"index", 0},
                            {"delta", json::object()},
                            {"finish_reason", r.finish_reason}
                        }})}
                    };
                    {
                        std::lock_guard<std::mutex> qlk(st->mtx);
                        st->chunks.push_back("data: " + end_ev.dump() + "\n\n");
                        st->chunks.push_back("data: [DONE]\n\n");
                        st->done = true;
                        st->cv.notify_all();
                    }
                });

                while (true) {
                    std::string out;
                    {
                        std::unique_lock<std::mutex> qlk(st->mtx);
                        st->cv.wait(qlk, [&] { return !st->chunks.empty() || st->done; });
                        if (!st->chunks.empty()) {
                            out = std::move(st->chunks.front());
                            st->chunks.pop_front();
                        } else if (st->done) {
                            break;
                        }
                    }
                    if (!out.empty() && !sink.write(out.data(), out.size())) {
                        st->aborted = true;
                        break;
                    }
                }
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
    });

    std::printf("[nefon-serve] DeepSeek-V4.1 HTTP server listening on http://%s:%d\n",
                cfg_.host.c_str(), cfg_.port);
    std::fflush(stdout);
    svr_->listen(cfg_.host, cfg_.port);
}

} // namespace dsv41
} // namespace hf
