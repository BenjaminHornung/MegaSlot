#include "muse_glimmer_http_server.hpp"
#include "orbital_memory.hpp"
#include "tool_schema_index.hpp"
#include "http_common.hpp"
#include "server_helpers.hpp"
#include "ngram_draft_matcher.hpp"
#include "web_tools.hpp"
#include "web_ui.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <deque>
#include <httplib.h>
#include <json.hpp>
#include <numeric>
#include <random>
#include <unordered_map>

namespace hf {
namespace muse_glimmer {

namespace {
using hf::http_common::valid_utf8_prefix_len;
using hf::http_common::format_sse_data;
using hf::http_common::format_anthropic_sse;
using hf::http_common::anthropic_to_oai_messages;

bool const_time_eq_str(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

// Per-turn orbital span rehydration for opt-in Fixed-Frame Global KV mode.
// Reuses Phase 1 BM25+MMR and Phase 2 atomic `<tools>` indexing to refresh the
// `[recalled]` band with verbatim passages before final query decoding.
template <typename TokT>
void maybe_rehydrate_fixed_frame_slot(
    MuseGlimmerEngine& engine,
    const TokT& tok,
    int slot,
    const std::vector<int64_t>& prompt_ids)
{
    if (!engine.fixed_frame_enabled()) return;
    const auto& cfg = engine.fixed_frame_config();
    if (cfg.recalled_cap <= 0 || prompt_ids.size() <= static_cast<size_t>(cfg.frame_cap())) return;

    const int n_tok = static_cast<int>(prompt_ids.size());
    const int tail_len = std::min(512, std::max(64, cfg.window_cap / 2));
    const int query_start = std::max(0, n_tok - tail_len);
    std::string query_text;
    query_text.reserve(static_cast<size_t>(n_tok - query_start) * 4);
    std::vector<int64_t> query_toks(prompt_ids.begin() + query_start, prompt_ids.end());
    for (int i = query_start; i < n_tok; ++i) {
        query_text += tok.decode_one(prompt_ids[static_cast<size_t>(i)], false);
    }

    const int64_t exclude_after = std::max<int64_t>(0, static_cast<int64_t>(n_tok) - cfg.window_cap);
    hf::OrbitalMemoryStore store;
    const int step = 192;
    for (int off = 0; off < exclude_after; off += step) {
        const int end = std::min(static_cast<int>(exclude_after), off + step);
        std::string ptext;
        ptext.reserve(static_cast<size_t>(end - off) * 4);
        std::vector<int64_t> ptoks(prompt_ids.begin() + off, prompt_ids.begin() + end);
        for (int i = off; i < end; ++i) {
            ptext += tok.decode_one(prompt_ids[static_cast<size_t>(i)], false);
        }
        if (off == 0 && ptext.find("<tool") != std::string::npos) {
            store.ingest_segment(ptext, ptoks, off, step);
        } else {
            store.add_passage(std::move(ptext), std::move(ptoks), off);
        }
    }
    auto plan = store.rehydrate_for_query(query_text, cfg.recalled_cap, exclude_after, query_toks);
    if (plan.total_tokens > 0) {
        engine.rehydrate_fixed_frame_recalled(slot, plan.tokens.data(), plan.total_tokens);
    }
}

std::string extract_req_api_key(const httplib::Request& req) {
    if (req.has_header("x-api-key")) return req.get_header_value("x-api-key");
    if (req.has_header("Authorization")) {
        std::string v = req.get_header_value("Authorization");
        if (v.rfind("Bearer ", 0) == 0) return v.substr(7);
        return v;
    }
    return {};
}

void parse_gen_params_common(const nlohmann::json& body, MuseGlimmerGenParams& params) {
    params.temperature       = body.value("temperature", 1.0f);
    params.top_p             = body.value("top_p", 0.95f);
    params.top_k             = body.value("top_k", 64);
    params.min_p             = body.value("min_p", 0.0f);
    params.repeat_penalty    = body.value("repeat_penalty", 1.0f);
    params.presence_penalty  = body.value("presence_penalty", 0.0f);
    params.frequency_penalty = body.value("frequency_penalty", 0.0f);
    if (body.contains("logprobs") && body["logprobs"].is_boolean()) {
        params.return_logprobs = body["logprobs"].get<bool>();
    } else if (body.contains("logprobs") && body["logprobs"].is_number_integer()) {
        params.return_logprobs = true;
        params.top_logprobs = std::clamp(body["logprobs"].get<int>(), 0, 20);
    }
    if (body.contains("top_logprobs") && body["top_logprobs"].is_number_integer()) {
        params.top_logprobs = std::clamp(body["top_logprobs"].get<int>(), 0, 20);
    }
    if (body.contains("response_format") && body["response_format"].is_object()) {
        const auto& rf = body["response_format"];
        params.response_format_type = rf.value("type", "");
        if (rf.contains("json_schema") && rf["json_schema"].is_object()) {
            params.response_format_schema = rf["json_schema"].dump();
        }
    }
}

int resolve_think_budget(const nlohmann::json& body, const ServerConfig& cfg, const std::string& effort, int max_tokens) {
    int tb = body.value("thinking_budget", body.value("think_budget", cfg.think_budget));
    if (tb <= 0 && cfg.think_budget_from_effort) {
        if (effort == "low") tb = std::max(64, std::min(256, max_tokens / 2));
        else if (effort == "medium") tb = std::max(128, std::min(1024, max_tokens / 2));
        else if (effort == "high") tb = std::min(4096, max_tokens);
    }
    if (tb < 0 && cfg.think_budget_ratio > 0.0f && max_tokens > 0) {
        tb = std::max(64, static_cast<int>(static_cast<float>(max_tokens) * cfg.think_budget_ratio));
    }
    return tb;
}

std::string apply_response_format_hint(std::string prompt, const MuseGlimmerGenParams& params) {
    if (params.response_format_type == "json_object") {
        prompt += "\nRespond strictly with a valid JSON object.";
    } else if (params.response_format_type == "json_schema" && !params.response_format_schema.empty()) {
        prompt += "\nRespond strictly with valid JSON matching this schema: " + params.response_format_schema;
    }
    return prompt;
}

uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

std::string resolve_reasoning_effort(const nlohmann::json& j) {
    if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
        return j["reasoning_effort"].get<std::string>();
    }
    if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
        const auto& kw = j["chat_template_kwargs"];
        if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
            return kw["reasoning_effort"].get<std::string>();
        }
    }
    if (j.contains("enable_thinking") && j["enable_thinking"].is_boolean() && !j["enable_thinking"].get<bool>()) {
        return "low";
    }
    return "xhigh";
}

std::vector<std::string> parse_stop_sequences(const nlohmann::json& j, const char* key) {
    std::vector<std::string> out;
    if (!j.contains(key)) return out;
    const auto& v = j[key];
    if (v.is_string()) {
        const auto s = v.get<std::string>();
        if (!s.empty()) out.push_back(s);
    } else if (v.is_array()) {
        for (const auto& item : v) {
            if (item.is_string()) {
                const auto s = item.get<std::string>();
                if (!s.empty()) out.push_back(s);
            }
        }
    }
    return out;
}

} // namespace

struct MuseGlimmerHttpServer::BatchRequest {
    uint64_t rid = 0;
    const std::vector<int64_t>* prompt_ids = nullptr;
    const MuseGlimmerGenParams* params = nullptr;
    uint64_t rng_state = 1;
    std::function<bool(int64_t)> on_token;
    MuseGlimmerGenResult res;
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
};

MuseGlimmerHttpServer::MuseGlimmerHttpServer(
    MuseGlimmerEngine& engine,
    const MuseGlimmerTokenizer& tokenizer,
    const ServerConfig& cfg,
    MuseGlimmerDFlash2* dflash,
    MuseGlimmerMtp1* mtp1)
    : engine_(engine), tok_(tokenizer), cfg_(cfg), dflash_(dflash), mtp1_(mtp1)
{
    svr_ = std::make_unique<httplib::Server>();
    if (engine_.max_batch_slots() > 1) {
        batch_thread_ = std::thread(&MuseGlimmerHttpServer::batch_loop, this);
    }
}

MuseGlimmerHttpServer::~MuseGlimmerHttpServer() {
    stop();
    if (batch_thread_.joinable()) {
        batch_thread_.join();
    }
}

void MuseGlimmerHttpServer::stop() {
    if (svr_) {
        svr_->stop();
    }
    {
        std::lock_guard<std::mutex> lk(batch_mtx_);
        batch_stop_ = true;
    }
    batch_cv_.notify_all();
}

MuseGlimmerGenResult MuseGlimmerHttpServer::run_batched_generation(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const MuseGlimmerGenParams& params,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token)
{
    BatchRequest req;
    req.rid = rid;
    req.prompt_ids = &prompt_ids;
    req.params = &params;
    req.rng_state = rng_state;
    req.on_token = on_token;
    {
        std::lock_guard<std::mutex> lk(batch_mtx_);
        batch_queue_.push_back(&req);
    }
    batch_cv_.notify_one();
    std::unique_lock<std::mutex> lk(req.mtx);
    req.cv.wait(lk, [&] { return req.done; });
    rng_state = req.rng_state;
    return std::move(req.res);
}

void MuseGlimmerHttpServer::batch_loop() {
    (void)cudaSetDevice(engine_.device_id());
    const int max_slots = engine_.max_batch_slots();
    const int vocab_size = engine_.config().vocab_size;

    struct ActiveSlot {
        bool occupied = false;
        BatchRequest* req = nullptr;
        int64_t next_tok = 0;
        int limit = 0;
        std::string generated_text;
        std::chrono::steady_clock::time_point t_decode_start;
    };
    std::vector<ActiveSlot> slots(static_cast<size_t>(max_slots));
    std::vector<float> logits_single(static_cast<size_t>(vocab_size));
    std::vector<float> logits_batch(static_cast<size_t>(max_slots) * static_cast<size_t>(vocab_size));

    auto finish_slot = [&](int s, const std::string& reason, const std::string& stop_seq, bool aborted) {
        auto& as = slots[static_cast<size_t>(s)];
        const auto t_end = std::chrono::steady_clock::now();
        as.req->res.decode_ms = std::chrono::duration<double, std::milli>(t_end - as.t_decode_start).count();
        as.req->res.finish_reason = reason;
        as.req->res.matched_stop_sequence = stop_seq;
        as.req->res.aborted = aborted;
        total_prompt_tokens_ += as.req->prompt_ids->size();
        total_gen_tokens_ += as.req->res.gen_ids.size();
        {
            std::lock_guard<std::mutex> lk(as.req->mtx);
            as.req->done = true;
        }
        as.req->cv.notify_one();
        as.occupied = false;
        as.req = nullptr;
        as.generated_text.clear();
        engine_.reset_slot(s);
    };

    auto try_emit = [&](int s, int64_t tok) -> bool {
        auto& as = slots[static_cast<size_t>(s)];
        if (tok_.is_stop_token(tok)) {
            finish_slot(s, "stop", "", false);
            return false;
        }
        as.req->res.gen_ids.push_back(tok);
        as.generated_text += tok_.decode_one(tok, false);
        for (const auto& st : as.req->params->stop_sequences) {
            if (!st.empty() && as.generated_text.size() >= st.size() &&
                as.generated_text.compare(as.generated_text.size() - st.size(), st.size(), st) == 0) {
                finish_slot(s, "stop", st, false);
                return false;
            }
        }
        if (as.req->on_token && !as.req->on_token(tok)) {
            finish_slot(s, "abort", "", true);
            return false;
        }
        if (static_cast<int>(as.req->res.gen_ids.size()) >= as.limit) {
            finish_slot(s, "length", "", false);
            return false;
        }
        return true;
    };

    while (true) {
        int active_count = 0;
        for (const auto& as : slots) {
            if (as.occupied) ++active_count;
        }
        {
            std::unique_lock<std::mutex> lk(batch_mtx_);
            if (active_count == 0 && batch_queue_.empty()) {
                batch_cv_.wait(lk, [&] { return batch_stop_ || !batch_queue_.empty(); });
            }
            if (batch_stop_ && active_count == 0 && batch_queue_.empty()) break;

            if (active_count == 0 && batch_queue_.size() == 1 && dflash_ != nullptr) {
                batch_cv_.wait_for(lk, std::chrono::milliseconds(2),
                                   [&] { return batch_stop_ || batch_queue_.size() > 1; });
            }
            if (active_count == 0 && batch_queue_.size() == 1 && dflash_ != nullptr) {
                BatchRequest* r = batch_queue_.front();
                batch_queue_.pop_front();
                lk.unlock();
                r->res = run_generation(r->rid, *r->prompt_ids, *r->params, r->rng_state, r->on_token, false);
                {
                    std::lock_guard<std::mutex> rlk(r->mtx);
                    r->done = true;
                }
                r->cv.notify_one();
                continue;
            }

            for (int s = 0; s < max_slots && !batch_queue_.empty(); ++s) {
                if (slots[static_cast<size_t>(s)].occupied) continue;
                BatchRequest* r = batch_queue_.front();
                const int est_kv = engine_.estimate_prefill_kv_tokens(static_cast<int>(r->prompt_ids->size()));
                if (!slots[0].occupied && s != 0 && !engine_.can_allocate_tokens(est_kv + 16)) {
                    engine_.reset_slot(0);
                }
                if (active_count > 0 && !engine_.can_allocate_tokens(est_kv + 16)) {
                    break;
                }
                batch_queue_.pop_front();
                ++active_count;
                lk.unlock();

                auto& as = slots[static_cast<size_t>(s)];
                as.occupied = true;
                as.req = r;
                as.generated_text.clear();

                if (r->prompt_ids->empty() || static_cast<int>(r->prompt_ids->size()) >= engine_.max_seq_len()) {
                    as.t_decode_start = std::chrono::steady_clock::now();
                    finish_slot(s, "length", "", false);
                } else {
                    engine_.reset_slot(s);
                    const bool greedy = (r->params->temperature <= 0.0f);
                    const auto t0 = std::chrono::steady_clock::now();
                    int32_t tok = engine_.prefill_slot(
                        s, r->prompt_ids->data(), static_cast<int>(r->prompt_ids->size()),
                        greedy ? nullptr : logits_single.data());
                    const auto t1 = std::chrono::steady_clock::now();
                    r->res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (!greedy) {
                        tok = sample_logits(logits_single.data(), vocab_size,
                                            r->params->temperature, r->params->top_p, r->params->top_k, r->rng_state);
                    }
                    const int max_avail = std::max(0, engine_.max_seq_len() - engine_.slot_pos(s) - 1);
                    as.limit = std::min(r->params->max_tokens, max_avail);
                    as.t_decode_start = std::chrono::steady_clock::now();
                    if (as.limit <= 0) {
                        finish_slot(s, "length", "", false);
                    } else if (try_emit(s, tok)) {
                        as.next_tok = tok;
                    }
                }
                lk.lock();
            }
        }

        std::vector<int> b_slots;
        std::vector<int64_t> b_toks;
        bool all_greedy = true;
        for (int s = 0; s < max_slots; ++s) {
            if (!slots[static_cast<size_t>(s)].occupied) continue;
            b_slots.push_back(s);
            b_toks.push_back(slots[static_cast<size_t>(s)].next_tok);
            if (slots[static_cast<size_t>(s)].req->params->temperature > 0.0f) {
                all_greedy = false;
            }
        }
        const int B = static_cast<int>(b_slots.size());
        if (B == 0) continue;

        std::vector<int32_t> out_toks(static_cast<size_t>(B));
        engine_.batched_decode_step(b_slots.data(), b_toks.data(), B, out_toks.data(),
                                    all_greedy ? nullptr : logits_batch.data());
        for (int i = 0; i < B; ++i) {
            const int s = b_slots[static_cast<size_t>(i)];
            auto& as = slots[static_cast<size_t>(s)];
            int32_t tok = out_toks[static_cast<size_t>(i)];
            if (as.req->params->temperature > 0.0f) {
                tok = sample_logits(logits_batch.data() + static_cast<size_t>(i) * static_cast<size_t>(vocab_size),
                                    vocab_size, as.req->params->temperature, as.req->params->top_p,
                                    as.req->params->top_k, as.req->rng_state);
            }
            ++as.req->res.m1_steps;
            if (try_emit(s, tok)) {
                as.next_tok = tok;
            }
        }
    }
}

int32_t sample_topk_candidates(
    const int32_t* ids,
    const float* vals,
    int K,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state)
{
    if (K <= 0) return 0;
    if (temperature <= 0.0f || K == 1) return ids[0];
    const int n = std::min(64, (top_k > 0 && top_k < K) ? top_k : K);
    const float inv_t = 1.0f / temperature;
    const float max_v = vals[0];
    float probs[64];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float p = std::exp((vals[i] - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0f) return ids[0];
    const float inv_sum = 1.0f / sum;
    int active = n;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < n; ++i) {
            cum += probs[i] * inv_sum;
            if (cum >= top_p) {
                active = i + 1;
                break;
            }
        }
    }
    float sub_sum = 0.0f;
    for (int i = 0; i < active; ++i) sub_sum += probs[i];
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const float u = static_cast<float>((rng_state >> 11) * (1.0 / 9007199254740992.0)) * sub_sum;
    float acc = 0.0f;
    for (int i = 0; i < active; ++i) {
        acc += probs[i];
        if (acc >= u) return ids[i];
    }
    return ids[active - 1];
}

int32_t MuseGlimmerHttpServer::sample_logits(
    const float* logits,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state,
    float min_p,
    float repeat_penalty,
    float presence_penalty,
    float frequency_penalty,
    const std::vector<int64_t>* recent_tokens,
    TokenLogprobEntry* logprob_out,
    int top_logprobs) const
{
    std::vector<float> penalized;
    const float* src = logits;
    const bool use_penalties = (recent_tokens != nullptr && !recent_tokens->empty() &&
                                (repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f));
    if (use_penalties) {
        penalized.assign(logits, logits + vocab_size);
        std::unordered_map<int32_t, int> counts;
        const size_t start = (recent_tokens->size() > 256) ? (recent_tokens->size() - 256) : 0;
        for (size_t i = start; i < recent_tokens->size(); ++i) {
            const int32_t tid = static_cast<int32_t>((*recent_tokens)[i]);
            if (tid >= 0 && tid < vocab_size) ++counts[tid];
        }
        for (const auto& kv : counts) {
            float& l = penalized[static_cast<size_t>(kv.first)];
            if (repeat_penalty != 1.0f) {
                l = (l > 0.0f) ? (l / repeat_penalty) : (l * repeat_penalty);
            }
            if (presence_penalty != 0.0f) l -= presence_penalty;
            if (frequency_penalty != 0.0f) l -= frequency_penalty * float(kv.second);
        }
        src = penalized.data();
    }

    auto fill_logprob = [&](int32_t chosen, const std::vector<std::pair<float, int32_t>>& sorted_cand) {
        if (!logprob_out) return;
        float max_all = src[0];
        for (int i = 1; i < vocab_size; ++i) max_all = std::max(max_all, src[i]);
        double lse = 0.0;
        for (int i = 0; i < vocab_size; ++i) lse += std::exp(double(src[i] - max_all));
        const float log_z = max_all + static_cast<float>(std::log(lse));
        logprob_out->token_id = chosen;
        logprob_out->logprob = src[chosen] - log_z;
        logprob_out->top.clear();
        if (top_logprobs > 0) {
            const int nt = std::min<int>(top_logprobs, static_cast<int>(sorted_cand.size()));
            for (int i = 0; i < nt; ++i) {
                logprob_out->top.emplace_back(sorted_cand[static_cast<size_t>(i)].second,
                                              sorted_cand[static_cast<size_t>(i)].first - log_z);
            }
        }
    };

    if (temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = src[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (src[i] > best_v) {
                best_v = src[i];
                best = i;
            }
        }
        if (logprob_out) {
            std::vector<std::pair<float, int32_t>> topc;
            if (top_logprobs > 0) {
                topc.reserve(static_cast<size_t>(vocab_size));
                for (int i = 0; i < vocab_size; ++i) topc.emplace_back(src[i], i);
                const int nt = std::min(top_logprobs, vocab_size);
                std::partial_sort(topc.begin(), topc.begin() + nt, topc.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                topc.resize(static_cast<size_t>(nt));
            }
            fill_logprob(best, topc);
        }
        return best;
    }

    const int k = (top_k > 0 && top_k < vocab_size) ? top_k : std::min(vocab_size, 256);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        cand.emplace_back(src[i], i);
    }
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(static_cast<size_t>(k));

    const float inv_t = 1.0f / temperature;
    const float max_l = cand[0].first;
    std::vector<float> probs(static_cast<size_t>(k));
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const float p = std::exp((cand[static_cast<size_t>(i)].first - max_l) * inv_t);
        probs[static_cast<size_t>(i)] = p;
        sum += p;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    const float p_thresh = (min_p > 0.0f && min_p < 1.0f) ? (min_p * probs[0] * static_cast<float>(inv_sum)) : 0.0f;
    double cum = 0.0;
    int keep = k;
    for (int i = 0; i < k; ++i) {
        probs[static_cast<size_t>(i)] *= static_cast<float>(inv_sum);
        if (p_thresh > 0.0f && i > 0 && probs[static_cast<size_t>(i)] < p_thresh) {
            keep = i;
            break;
        }
        cum += probs[static_cast<size_t>(i)];
        if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) {
            keep = i + 1;
            break;
        }
    }

    double sub_sum = 0.0;
    for (int i = 0; i < keep; ++i) sub_sum += probs[static_cast<size_t>(i)];
    const double u = (double(xorshift64(rng_state) >> 11) / double(1ULL << 53)) * sub_sum;
    double acc = 0.0;
    int32_t chosen = cand[0].second;
    for (int i = 0; i < keep; ++i) {
        acc += probs[static_cast<size_t>(i)];
        if (acc >= u) {
            chosen = cand[static_cast<size_t>(i)].second;
            break;
        }
    }
    if (logprob_out) fill_logprob(chosen, cand);
    return chosen;
}

static std::string resolve_session_id(const httplib::Request& req, const nlohmann::json& body) {
    std::string sid = req.get_header_value("X-Nefon-Session-Id");
    if (sid.empty()) sid = req.get_header_value("X-Session-Id");
    if (sid.empty() && body.contains("session_id") && body["session_id"].is_string()) {
        sid = body["session_id"].get<std::string>();
    }
    if (sid.empty() && body.contains("user") && body["user"].is_string()) {
        sid = body["user"].get<std::string>();
    }
    return sid.empty() ? std::string("default") : sid;
}

struct SseStreamBridge {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::string> chunks;
    bool done = false;
    std::atomic<bool> aborted{false};
    std::atomic<bool> started{false};

    void push(std::string frame) {
        if (frame.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            chunks.push_back(std::move(frame));
        }
        cv.notify_one();
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            done = true;
        }
        cv.notify_one();
    }
};

static bool drain_sse_bridge(
    httplib::DataSink& sink,
    SseStreamBridge& bridge,
    const char* pre_start_ping,
    const char* active_ping,
    int64_t ping_interval_ms = 2000)
{
    auto last_write = std::chrono::steady_clock::now();
    const auto ping_interval = std::chrono::milliseconds(ping_interval_ms);

    while (!bridge.aborted.load(std::memory_order_acquire)) {
        std::string batch;
        bool need_ping = false;
        {
            std::unique_lock<std::mutex> lk(bridge.mtx);
            if (bridge.chunks.empty() && !bridge.done) {
                bridge.cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                    return !bridge.chunks.empty() || bridge.done ||
                           bridge.aborted.load(std::memory_order_acquire);
                });
            }
            if (!bridge.chunks.empty()) {
                while (!bridge.chunks.empty()) {
                    batch += bridge.chunks.front();
                    bridge.chunks.pop_front();
                }
            } else if (bridge.done) {
                break;
            } else if (!sink.is_writable()) {
                bridge.aborted.store(true, std::memory_order_release);
                break;
            } else if (std::chrono::steady_clock::now() - last_write >= ping_interval) {
                need_ping = true;
            }
        }
        if (!batch.empty()) {
            if (!sink.write(batch.data(), batch.size())) {
                bridge.aborted.store(true, std::memory_order_release);
                break;
            }
            last_write = std::chrono::steady_clock::now();
        } else if (need_ping) {
            const char* ping = bridge.started.load(std::memory_order_acquire) ? active_ping : pre_start_ping;
            const size_t ping_len = std::char_traits<char>::length(ping);
            if (!sink.write(ping, ping_len)) {
                bridge.aborted.store(true, std::memory_order_release);
                break;
            }
            last_write = std::chrono::steady_clock::now();
        }
    }
    return !bridge.aborted.load(std::memory_order_acquire);
}

MuseGlimmerGenResult MuseGlimmerHttpServer::run_generation(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const MuseGlimmerGenParams& params,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token,
    bool allow_batch,
    const std::function<bool()>& should_abort,
    const std::string& session_id)
{
    if (allow_batch && engine_.max_batch_slots() > 1) {
        return run_batched_generation(rid, prompt_ids, params, rng_state, on_token);
    }
    struct QueueGuard {
        std::atomic<uint64_t>& q;
        bool armed = true;
        explicit QueueGuard(std::atomic<uint64_t>& q_) : q(q_) { q.fetch_add(1, std::memory_order_relaxed); }
        void disarm() { if (armed) { q.fetch_sub(1, std::memory_order_relaxed); armed = false; } }
        ~QueueGuard() { disarm(); }
    } q_guard(queue_depth_);
    std::lock_guard<std::mutex> lk(gen_mtx_);
    q_guard.disarm();
    const std::string eff_sid = session_id.empty() ? std::string("default") : session_id;
    {
        std::lock_guard<std::mutex> slk(stats_mtx_);
        active_session_id_ = eff_sid;
    }
    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    cudaSetDevice(engine_.device_id());

    MuseGlimmerGenResult res;
    if (prompt_ids.empty()) {
        res.finish_reason = "stop";
        return res;
    }

    const bool use_df2 = (dflash_ != nullptr && dflash_->is_initialized());
    const size_t prev_hist_size = engine_.history_ids().size();

    auto compute_lcp_for_engine = [&](size_t& out_raw_lcp, bool& out_swa_clamped, bool& out_photon_cleared) -> size_t {
        const auto& hist = engine_.history_ids();
        size_t lcp = 0;
        const size_t max_lcp = std::min(hist.size(), prompt_ids.size());
        while (lcp < max_lcp && hist[lcp] == prompt_ids[lcp]) {
            ++lcp;
        }
        out_raw_lcp = lcp;
        // Keep at least 1 token to prefill so we obtain logits for the final prompt token.
        if (lcp == prompt_ids.size() && lcp > 0) {
            --lcp;
        }
        // If PHOTON is enabled and prompt is large, avoid tiny prefix hits (< 512) so PHOTON compresses cleanly from 0.
        out_photon_cleared = false;
        if (engine_.photon_enabled() &&
            static_cast<int>(prompt_ids.size()) >= engine_.photon_min_tokens() &&
            lcp < 512) {
            if (lcp > 0) out_photon_cleared = true;
            lcp = 0;
        }
        if (engine_.last_prefill_compressed_from() >= 0 &&
            static_cast<int>(lcp) > engine_.last_prefill_compressed_from() &&
            static_cast<int>(prompt_ids.size()) < 4096) {
            lcp = static_cast<size_t>(engine_.last_prefill_compressed_from());
        }
        out_swa_clamped = false;
        if (engine_.swa_ckpt_raw_pos() > 0 &&
            static_cast<int>(lcp) > engine_.swa_ckpt_raw_pos() &&
            (static_cast<int>(hist.size()) - static_cast<int>(lcp)) > engine_.swa_slack()) {
            lcp = static_cast<size_t>(engine_.swa_ckpt_raw_pos());
            out_swa_clamped = true;
        }
        if (engine_.use_kvarn_global() && lcp > 0) {
            // Align the compressed KV position (not raw token position) to a 128-token KVarN page
            // boundary when rewinding across pages, so PHOTON-compressed turns still hit the cache.
            const int compressed_delta = static_cast<int>(hist.size()) - engine_.cur_pos();
            const int target_pos = static_cast<int>(lcp) - compressed_delta;
            if (target_pos <= 0) {
                lcp = 0;
            } else if ((target_pos & 127) != 0 && (engine_.cur_pos() >> 7) != (target_pos >> 7)) {
                const int aligned_pos = target_pos & ~127;
                lcp = (aligned_pos > 0) ? static_cast<size_t>(aligned_pos + compressed_delta) : 0;
            }
        }
        return lcp;
    };

    auto stash_current_to_host = [&](uint64_t protect_snap_id = 0) {
        if (engine_.host_prefix_budget_bytes() == 0 || engine_.cur_pos() < 512) return;
        std::vector<uint8_t> df2_kv, df2_ckpt_kv;
        int df2_pos = 0, df2_ckpt_pos = 0;
        if (use_df2) {
            (void)dflash_->export_kv_snapshot(df2_kv, df2_pos, df2_ckpt_kv, df2_ckpt_pos);
        }
        (void)engine_.stash_active_prefix(
            df2_kv.empty() ? nullptr : &df2_kv, df2_pos,
            df2_ckpt_kv.empty() ? nullptr : &df2_ckpt_kv, df2_ckpt_pos,
            protect_snap_id);
    };

    size_t raw_lcp = 0;
    bool swa_clamped = false;
    bool photon_cleared = false;
    size_t lcp = compute_lcp_for_engine(raw_lcp, swa_clamped, photon_cleared);
    bool reuse_failed = false;
    bool host_restored = false;
    const bool no_cache = no_cache_req_.load(std::memory_order_relaxed);
    if (no_cache) {
        // Stash any long live conversation before resetting so one-shot no-cache probes don't evict it.
        stash_current_to_host();
        engine_.reset();
        res.prefix_hit = 0;
        res.prefix_miss_reason = "no_cache_opt_out";
    } else {
        const size_t min_host_lcp = (engine_.photon_enabled() &&
                                     static_cast<int>(prompt_ids.size()) >= engine_.photon_min_tokens())
                                        ? 512 : 256;
        uint64_t host_snap_id = 0;
        size_t host_snap_lcp = 0;
        const bool has_host_match = engine_.find_best_host_prefix(prompt_ids, min_host_lcp, host_snap_id, host_snap_lcp);
        const bool prefer_host = has_host_match && (lcp == 0 || host_snap_lcp > raw_lcp + 512);

        if (!prefer_host && lcp > 0) {
            if (engine_.can_reuse_prefix(static_cast<int>(lcp))) {
                // If a branched/sub-agent prompt shares an early system prompt and would rewind a long
                // live conversation by >= 8K tokens, snapshot the live state before truncating KV.
                if (engine_.cur_pos() >= 16384 &&
                    (engine_.cur_pos() - static_cast<int>(lcp)) >= 8192) {
                    stash_current_to_host(has_host_match ? host_snap_id : 0);
                }
                if (engine_.try_reuse_prefix(static_cast<int>(lcp))) {
                    res.prefix_hit = lcp;
                } else {
                    reuse_failed = true;
                }
            } else {
                reuse_failed = true;
            }
        }
        if (res.prefix_hit == 0) {
            // Note: when can_reuse_prefix() returned false, try_reuse_prefix() was NOT called,
            // so the live GPU KV state is still intact and can be stashed cleanly before reset().
            stash_current_to_host(has_host_match ? host_snap_id : 0);
            if (has_host_match) {
                std::vector<uint8_t> df2_kv, df2_ckpt_kv;
                int df2_pos = 0, df2_ckpt_pos = 0;
                if (engine_.restore_host_prefix(host_snap_id,
                                                use_df2 ? &df2_kv : nullptr, use_df2 ? &df2_pos : nullptr,
                                                use_df2 ? &df2_ckpt_kv : nullptr, use_df2 ? &df2_ckpt_pos : nullptr)) {
                    if (use_df2 && !df2_kv.empty() && df2_pos > 0) {
                        (void)dflash_->import_kv_snapshot(
                            df2_kv, df2_pos,
                            df2_ckpt_kv.empty() ? nullptr : &df2_ckpt_kv, df2_ckpt_pos);
                    }
                    size_t h_raw_lcp = 0;
                    bool h_swa_clamped = false;
                    bool h_photon_cleared = false;
                    const size_t h_lcp = compute_lcp_for_engine(h_raw_lcp, h_swa_clamped, h_photon_cleared);
                    if (h_lcp > 0 && engine_.try_reuse_prefix(static_cast<int>(h_lcp))) {
                        res.prefix_hit = h_lcp;
                        raw_lcp = h_raw_lcp;
                        swa_clamped = h_swa_clamped;
                        photon_cleared = h_photon_cleared;
                        reuse_failed = false;
                        host_restored = true;
                    } else {
                        engine_.reset();
                        res.prefix_hit = 0;
                    }
                } else {
                    engine_.reset();
                    res.prefix_hit = 0;
                }
            } else {
                engine_.reset();
                res.prefix_hit = 0;
            }
        }
    }
    if (!no_cache) {
        res.prefix_miss_reason = hf::classify_prefix_miss_reason(
            prev_hist_size, raw_lcp, res.prefix_hit, swa_clamped, photon_cleared, reuse_failed,
            session_switched_.load(std::memory_order_relaxed), host_restored);
    }
    if (const char* pd = std::getenv("NEFON_PREFIX_DIFF_LOG"); pd && pd[0] != '\0' && std::atoi(pd) != 0) {
        const auto& cur_hist = engine_.history_ids();
        std::string ctx_h, ctx_p;
        if (raw_lcp < cur_hist.size() && raw_lcp < prompt_ids.size()) {
            const size_t s = (raw_lcp > 8) ? (raw_lcp - 8) : 0;
            const size_t eh = std::min(cur_hist.size(), raw_lcp + 8);
            const size_t ep = std::min(prompt_ids.size(), raw_lcp + 8);
            for (size_t i = s; i < eh; ++i) ctx_h += tok_.decode_one(cur_hist[i], false);
            for (size_t i = s; i < ep; ++i) ctx_p += tok_.decode_one(prompt_ids[i], false);
        }
        std::fprintf(stderr,
            "[PrefixDiff] rid=%llu hist=%zu prompt=%zu raw_lcp=%zu hit=%zu cur_pos=%d host_restored=%d\n"
            "  hist@diff:   %s\n"
            "  prompt@diff: %s\n",
            static_cast<unsigned long long>(rid), cur_hist.size(), prompt_ids.size(),
            raw_lcp, res.prefix_hit, engine_.cur_pos(), int(host_restored),
            ctx_h.c_str(), ctx_p.c_str());
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            last_prefix_diff_snippet_ = "pos=" + std::to_string(raw_lcp) +
                " hist=[" + ctx_h.substr(0, 64) + "] prompt=[" + ctx_p.substr(0, 64) + "]";
        }
    }

    const int vocab_size = engine_.config().vocab_size;
    std::vector<float> logits(static_cast<size_t>(vocab_size));
    const bool greedy = (params.temperature <= 0.0f && !params.return_logprobs &&
                         params.repeat_penalty == 1.0f && params.presence_penalty == 0.0f &&
                         params.frequency_penalty == 0.0f);

    active_req_id_.store(rid);
    active_prompt_tokens_.store(prompt_ids.size());
    active_prefix_hit_.store(res.prefix_hit);
    active_output_tokens_.store(0);
    active_start_ = std::chrono::steady_clock::now();
    active_phase_.store(1);
    active_busy_.store(true);

    const auto t0 = std::chrono::steady_clock::now();
    const int rem_len = static_cast<int>(prompt_ids.size() - res.prefix_hit);
    auto check_prefill_abort = [&]() -> bool {
        if (should_abort && should_abort()) {
            res.aborted = true;
            res.finish_reason = "abort";
            active_busy_.store(false);
            active_phase_.store(0);
            last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
            return true;
        }
        return false;
    };
    int32_t next_tok = 0;
    if (use_df2) {
        if (res.prefix_hit == 0 || !dflash_->restore_checkpoint(engine_.cur_pos())) {
            dflash_->reset();
        }
        const int tap_window = std::min(rem_len, (rem_len >= 4096) ? 1024 : 512);
        const int head_no_tap = rem_len - tap_window;
        if (head_no_tap > 0) {
            if (check_prefill_abort()) return res;
            if (res.prefix_hit == 0 && hf::atomic_tool_schema_enabled() && prompt_ids.size() >= 4096) {
                engine_.set_slot_pinned_exact_ranges(
                    0,
                    hf::build_atomic_tool_pin_ranges_from_tokens(
                        prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                        [&](int64_t id) { return tok_.decode_one(id, false); },
                        /*front_exact_tokens=*/512));
            }
            engine_.prefill(prompt_ids.data() + res.prefix_hit, head_no_tap, nullptr);
            if (engine_.fixed_frame_enabled()) {
                maybe_rehydrate_fixed_frame_slot(engine_, tok_, 0, prompt_ids);
            }
        }
        if (check_prefill_abort()) return res;
        next_tok = engine_.prefill_with_taps(
            prompt_ids.data() + res.prefix_hit + head_no_tap,
            tap_window,
            dflash_->taps_buffer(),
            [&](int past_len, int chunk_len, const float* d_taps) {
                dflash_->accept_context(past_len, chunk_len, d_taps);
            },
            greedy ? nullptr : logits.data());
        dflash_->save_checkpoint(engine_.cur_pos());
    } else {
        if (check_prefill_abort()) return res;
        if (engine_.fixed_frame_enabled() &&
            prompt_ids.size() > static_cast<size_t>(engine_.fixed_frame_config().frame_cap()) &&
            rem_len > 256) {
            const int tail_q = std::min(256, rem_len / 4);
            const int head_len = rem_len - tail_q;
            (void)engine_.prefill(prompt_ids.data() + res.prefix_hit, head_len, nullptr);
            if (check_prefill_abort()) return res;
            maybe_rehydrate_fixed_frame_slot(engine_, tok_, 0, prompt_ids);
            next_tok = engine_.prefill(
                prompt_ids.data() + res.prefix_hit + head_len,
                tail_q,
                greedy ? nullptr : logits.data());
        } else {
            next_tok = engine_.prefill(
                prompt_ids.data() + res.prefix_hit,
                rem_len,
                greedy ? nullptr : logits.data());
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    engine_.save_prefill_checkpoint();
    active_start_ = t1;
    active_phase_.store(2);

    TokenLogprobEntry pending_lp;
    bool has_pending_lp = false;
    if (!greedy) {
        next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                 params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                 &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
        has_pending_lp = params.return_logprobs;
    }

    std::string generated_text;
    const int max_avail = std::max(0, engine_.max_seq_len() - engine_.cur_pos() - 1);
    const int limit = std::min(params.max_tokens, max_avail);
    bool think_budget_hit = false;

    auto emit_tok = [&](int64_t tok) -> int {
        if (has_pending_lp) {
            res.token_logprobs.push_back(std::move(pending_lp));
            has_pending_lp = false;
        }
        const bool in_reasoning =
            (generated_text.find("to=user<|message|>") == std::string::npos &&
             generated_text.find("<atem:function_calls>") == std::string::npos &&
             generated_text.find("<|call|>") == std::string::npos);
        // Returns: 0 = continue, 1 = stop/hit_stop, 2 = abort, 3 = length, 4 = think_budget_hit
        if (tok_.is_stop_token(tok)) {
            if (!think_budget_hit && in_reasoning &&
                static_cast<int>(res.gen_ids.size()) + 64 < limit) {
                think_budget_hit = true;
                return 4;
            }
            res.finish_reason = "stop";
            return 1;
        }
        res.gen_ids.push_back(tok);
        active_output_tokens_.store(res.gen_ids.size());
        generated_text += tok_.decode_one(tok, false);
        for (const auto& s : params.stop_sequences) {
            if (!s.empty() && generated_text.size() >= s.size() &&
                generated_text.compare(generated_text.size() - s.size(), s.size(), s) == 0) {
                res.finish_reason = "stop";
                res.matched_stop_sequence = s;
                return 1;
            }
        }
        if (on_token && !on_token(tok)) {
            res.aborted = true;
            res.finish_reason = "abort";
            return 2;
        }
        if (static_cast<int>(res.gen_ids.size()) >= limit) {
            res.finish_reason = "length";
            return 3;
        }
        if (params.think_budget > 0 && !think_budget_hit &&
            static_cast<int>(res.gen_ids.size()) >= params.think_budget &&
            generated_text.find("to=user<|message|>") == std::string::npos &&
            generated_text.find("<atem:function_calls>") == std::string::npos &&
            generated_text.find("<|call|>") == std::string::npos) {
            think_budget_hit = true;
            return 4;
        }
        // Degenerate periodic token-loop breaker (periods 1..16, e.g. `.\n\n` x N or repeated phrases)
        if (hf::has_token_repeat_loop(res.gen_ids)) {
            if (!think_budget_hit && in_reasoning) {
                think_budget_hit = true;
                return 4;
            }
            res.finish_reason = "stop";
            return 1;
        }
        return 0;
    };

    const auto t2 = std::chrono::steady_clock::now();
    const bool use_topk64 = (!greedy && !params.return_logprobs &&
                             params.repeat_penalty == 1.0f && params.presence_penalty == 0.0f &&
                             params.frequency_penalty == 0.0f &&
                             params.top_k <= 64);
    bool df2_fallback_m1 = false;
    if (use_df2 && limit > 1) {
        const int B = dflash_->block_size();
        std::vector<int64_t> draft_block(static_cast<size_t>(B));
        std::vector<int32_t> argmax_all(static_cast<size_t>(B));
        std::vector<int32_t> topk_ids(use_topk64 ? size_t(B) * 64ULL : 0);
        std::vector<float> topk_vals(use_topk64 ? size_t(B) * 64ULL : 0);
        std::vector<float> logits_all((!greedy && !use_topk64) ? size_t(B) * size_t(vocab_size) : 0);
        const bool df2_dbg = (std::getenv("NEFON_DF2_DEBUG") != nullptr);
        const bool use_ngram = (std::getenv("NEFON_NO_DF2_NGRAM") == nullptr);
        const bool use_df2_tree = (std::getenv("NEFON_NO_DF2_TREE") == nullptr);
        NgramDraftMatcher ngram;
        if (use_ngram) {
            ngram.seed_prompt(prompt_ids.data(), prompt_ids.size());
        }
        double dbg_draft_ms = 0.0, dbg_verify_ms = 0.0, dbg_accept_ms = 0.0;
        int mtp_hidden_row = -1;

        while (static_cast<int>(res.gen_ids.size()) < limit) {
            if (tok_.is_stop_token(next_tok)) {
                res.finish_reason = "stop";
                break;
            }
            if (engine_.cur_pos() + B > engine_.max_seq_len()) {
                res.finish_reason = "length";
                break;
            }

            const int base_pos = engine_.cur_pos();
            const auto td0 = std::chrono::steady_clock::now();
            const bool ngram_hit = use_ngram &&
                ngram.try_match_fastpath(next_tok, B, draft_block.data(), /*min_avail=*/8);
            const bool can_tree = (B == 16) && !ngram_hit && use_df2_tree && (base_pos >= 64) &&
                                  (!engine_.use_kvarn_global() || ((base_pos & 127) + B < 128));
            if (!ngram_hit) {
                int64_t mtp1_tok = -1;
                if (mtp1_ && mtp1_->is_initialized() && mtp_hidden_row >= 0) {
                    const float* h_ptr = engine_.hidden_buffer() +
                        size_t(mtp_hidden_row) * size_t(engine_.config().hidden_size);
                    mtp1_tok = mtp1_->predict_next(next_tok, h_ptr);
                }
                int64_t top2_01[4] = {-1, -1, -1, -1};
                dflash_->draft_block(next_tok, base_pos, draft_block.data(), mtp1_tok,
                                     can_tree ? top2_01 : nullptr);
                if (use_ngram) {
                    (void)ngram.try_splice_tail(next_tok, B, draft_block.data(), /*min_avail=*/4);
                }
                if (can_tree) {
                    // Fixed 3-branch 16-slot tree:
                    //   Branch A (slots 1..10):  linear top-1 chain
                    //   Branch B (slots 11..13): 0 -> top2(row0) -> top1(row1) -> top1(row2)
                    //   Branch C (slots 14..15): 0 -> 1 -> top2(row1) -> top1(row2)
                    draft_block[11] = (top2_01[1] >= 0) ? top2_01[1] : draft_block[1];
                    draft_block[12] = (top2_01[2] >= 0) ? top2_01[2] : draft_block[2];
                    draft_block[13] = draft_block[3];
                    draft_block[14] = (top2_01[3] >= 0) ? top2_01[3] : draft_block[2];
                    draft_block[15] = draft_block[3];
                }
            }
            const auto td1 = std::chrono::steady_clock::now();
            engine_.set_tree_mode(can_tree);
            if (use_topk64) {
                engine_.verify_block_topk64(draft_block.data(), B, argmax_all.data(),
                                            topk_ids.data(), topk_vals.data(), dflash_->taps_buffer());
            } else {
                engine_.verify_block(draft_block.data(), B, argmax_all.data(),
                                     greedy ? nullptr : logits_all.data(), dflash_->taps_buffer());
            }
            engine_.set_tree_mode(false);
            const auto td2 = std::chrono::steady_clock::now();
            if (df2_dbg) {
                dbg_draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
                dbg_verify_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();
            }
            ++res.spec_steps;
            if (res.spec_steps <= 2 && std::getenv("NEFON_DF2_DEBUG") != nullptr) {
                std::fprintf(stderr, "[DF2 step=%llu] draft:", (unsigned long long)res.spec_steps);
                for (int j = 0; j < 6; ++j) std::fprintf(stderr, " %lld", (long long)draft_block[j]);
                std::fprintf(stderr, " | target:");
                for (int j = 0; j < 5; ++j) std::fprintf(stderr, " %d", argmax_all[j]);
                std::fprintf(stderr, "\n");
            }

            auto sample_row = [&](int slot) -> int32_t {
                if (greedy) return argmax_all[size_t(slot)];
                if (use_topk64) {
                    return sample_topk_candidates(topk_ids.data() + size_t(slot) * 64ULL,
                                                  topk_vals.data() + size_t(slot) * 64ULL,
                                                  64, params.temperature, params.top_p, params.top_k, rng_state);
                }
                return sample_logits(logits_all.data() + size_t(slot) * size_t(vocab_size),
                                     vocab_size, params.temperature, params.top_p, params.top_k, rng_state);
            };

            int k_acc = 1;
            int accepted_slots[16] = {0};
            int64_t accepted_toks[16] = {draft_block[0]};
            int64_t bonus_tok = 0;
            bool stopped = false;

            if (can_tree) {
                const int32_t t0 = sample_row(0);
                if (t0 == draft_block[1]) {
                    accepted_slots[k_acc] = 1;
                    accepted_toks[k_acc] = t0;
                    ++k_acc;
                    const int32_t t1 = sample_row(1);
                    if (t1 == draft_block[2]) {
                        accepted_slots[k_acc] = 2;
                        accepted_toks[k_acc] = t1;
                        ++k_acc;
                        for (int j = 2; j <= 9; ++j) {
                            const int32_t tj = sample_row(j);
                            if (tj == draft_block[size_t(j + 1)]) {
                                accepted_slots[k_acc] = j + 1;
                                accepted_toks[k_acc] = tj;
                                ++k_acc;
                                if (j == 9) bonus_tok = sample_row(10);
                            } else {
                                bonus_tok = tj;
                                break;
                            }
                        }
                    } else if (t1 == draft_block[14]) {
                        accepted_slots[k_acc] = 14;
                        accepted_toks[k_acc] = t1;
                        ++k_acc;
                        const int32_t t14 = sample_row(14);
                        if (t14 == draft_block[15]) {
                            accepted_slots[k_acc] = 15;
                            accepted_toks[k_acc] = t14;
                            ++k_acc;
                            bonus_tok = sample_row(15);
                        } else {
                            bonus_tok = t14;
                        }
                    } else {
                        bonus_tok = t1;
                    }
                } else if (t0 == draft_block[11]) {
                    accepted_slots[k_acc] = 11;
                    accepted_toks[k_acc] = t0;
                    ++k_acc;
                    const int32_t t11 = sample_row(11);
                    if (t11 == draft_block[12]) {
                        accepted_slots[k_acc] = 12;
                        accepted_toks[k_acc] = t11;
                        ++k_acc;
                        const int32_t t12 = sample_row(12);
                        if (t12 == draft_block[13]) {
                            accepted_slots[k_acc] = 13;
                            accepted_toks[k_acc] = t12;
                            ++k_acc;
                            bonus_tok = sample_row(13);
                        } else {
                            bonus_tok = t12;
                        }
                    } else {
                        bonus_tok = t11;
                    }
                } else {
                    bonus_tok = t0;
                }

                int emitted = 0;
                for (int i = 0; i < k_acc; ++i) {
                    if (i > 0) ++res.spec_accepted;
                    if (use_ngram) ngram.push_token(accepted_toks[i]);
                    ++emitted;
                    if (emit_tok(accepted_toks[i]) != 0) {
                        stopped = true;
                        break;
                    }
                }
                k_acc = emitted;
                engine_.commit_tree_slots(base_pos, accepted_slots, k_acc, accepted_toks,
                                          dflash_->taps_buffer(), B);
                mtp_hidden_row = accepted_slots[k_acc - 1];
            } else {
                if (use_ngram) ngram.push_token(draft_block[0]);
                int status = emit_tok(draft_block[0]);
                if (status != 0) {
                    engine_.rewind_to(base_pos + k_acc);
                    break;
                }
                for (int j = 0; j < B - 1; ++j) {
                    const int32_t t_tok = sample_row(j);
                    if (t_tok == draft_block[size_t(j + 1)]) {
                        ++k_acc;
                        ++res.spec_accepted;
                        if (use_ngram) ngram.push_token(t_tok);
                        status = emit_tok(t_tok);
                        if (status != 0) {
                            stopped = true;
                            break;
                        }
                    } else {
                        bonus_tok = t_tok;
                        break;
                    }
                    if (j == B - 2) {
                        bonus_tok = sample_row(B - 1);
                    }
                }
                mtp_hidden_row = k_acc - 1;
            }

            engine_.rewind_to(base_pos + k_acc);
            if (ngram_hit) ngram.note_fastpath_result(k_acc);
            if (stopped) break;
            const auto td3 = std::chrono::steady_clock::now();
            dflash_->accept_context(base_pos, k_acc, dflash_->taps_buffer(), B);
            const auto td4 = std::chrono::steady_clock::now();
            if (df2_dbg) {
                dbg_accept_ms += std::chrono::duration<double, std::milli>(td4 - td3).count();
            }
            next_tok = bonus_tok;
            if (B >= 8 && res.spec_steps >= 6 &&
                double(res.spec_accepted) < 0.4 * double(res.spec_steps) &&
                std::getenv("NEFON_DF2_ADAPTIVE") != nullptr) {
                df2_fallback_m1 = true;
                break;
            }
        }
        if (df2_dbg && res.spec_steps > 0) {
            std::fprintf(stderr,
                "[DF2 summary] steps=%llu gen=%zu avg_acc=%.2f (%.2f%%) draft=%.1fms/step verify=%.1fms/step accept=%.1fms/step\n",
                (unsigned long long)res.spec_steps, res.gen_ids.size(),
                double(res.gen_ids.size()) / double(res.spec_steps),
                100.0 * double(res.spec_accepted) / double(res.spec_steps * (B - 1)),
                dbg_draft_ms / double(res.spec_steps),
                dbg_verify_ms / double(res.spec_steps),
                dbg_accept_ms / double(res.spec_steps));
        }
    }
    if (!use_df2 || limit <= 1 || df2_fallback_m1) {
        while (static_cast<int>(res.gen_ids.size()) < limit) {
            const int status = emit_tok(next_tok);
            if (status != 0) break;
            ++res.m1_steps;
            next_tok = engine_.decode_step(next_tok, greedy ? nullptr : logits.data());
            if (!greedy) {
                next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                         params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                         &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
                has_pending_lp = params.return_logprobs;
            }
        }
    }
    if (think_budget_hit && !res.aborted && static_cast<int>(res.gen_ids.size()) < limit) {
        const std::vector<int64_t> switch_ids =
            tok_.encode("<|eom|><|start|>assistant to=user<|message|>", true);
        if (!switch_ids.empty() && engine_.cur_pos() + static_cast<int>(switch_ids.size()) < engine_.max_seq_len()) {
            for (int64_t st : switch_ids) {
                res.gen_ids.push_back(st);
                generated_text += tok_.decode_one(st, false);
                if (on_token && !on_token(st)) {
                    res.aborted = true;
                    res.finish_reason = "abort";
                    break;
                }
            }
            if (!res.aborted) {
                next_tok = engine_.prefill(switch_ids.data(), static_cast<int>(switch_ids.size()),
                                           greedy ? nullptr : logits.data());
                if (!greedy) {
                    next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                             params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                             &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
                    has_pending_lp = params.return_logprobs;
                }
                while (static_cast<int>(res.gen_ids.size()) < limit) {
                    const int status = emit_tok(next_tok);
                    if (status != 0) break;
                    ++res.m1_steps;
                    next_tok = engine_.decode_step(next_tok, greedy ? nullptr : logits.data());
                    if (!greedy) {
                        next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                                 params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                                 &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
                        has_pending_lp = params.return_logprobs;
                    }
                }
            }
        }
    }
    const auto t3 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    active_busy_.store(false);
    active_phase_.store(0);
    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    total_prompt_tokens_ += prompt_ids.size();
    total_prefix_hit_tokens_ += res.prefix_hit;
    total_gen_tokens_ += res.gen_ids.size();
    total_spec_steps_ += res.spec_steps;
    total_spec_accepted_ += res.spec_accepted;
    total_prefill_us_ += static_cast<uint64_t>(res.prefill_ms * 1000.0);
    total_decode_us_ += static_cast<uint64_t>(res.decode_ms * 1000.0);
    {
        const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        const uint64_t min_idx = static_cast<uint64_t>(std::max(0.0, up_s) / 60.0);
        std::lock_guard<std::mutex> lk(stats_mtx_);
        RecentRecord rec;
        rec.id = rid;
        rec.uptime_s = up_s;
        rec.api = "oai";
        rec.session_id = eff_sid;
        rec.in_tokens = prompt_ids.size();
        rec.prefix_hit = res.prefix_hit;
        rec.prefix_miss_reason = res.prefix_miss_reason;
        rec.out_tokens = res.gen_ids.size();
        rec.prefill_ms = res.prefill_ms;
        rec.decode_tps = (res.decode_ms > 0.0) ? (double(res.gen_ids.size()) * 1000.0 / res.decode_ms) : 0.0;
        rec.finish_reason = res.finish_reason;
        last_prefix_miss_reason_ = res.prefix_miss_reason;
        const nlohmann::json ev = {
            {"rid", rid},
            {"in_tokens", rec.in_tokens},
            {"prefix_hit", rec.prefix_hit},
            {"miss_reason", rec.prefix_miss_reason},
            {"out_tokens", rec.out_tokens},
            {"prefill_ms", rec.prefill_ms},
            {"decode_tps", rec.decode_tps},
            {"finish_reason", rec.finish_reason}
        };
        log_ring_.push("request", ev);
        if (http_common::is_json_log_format()) {
            http_common::log_json_event("request", ev);
        }
        recent_records_.push_front(std::move(rec));
        if (recent_records_.size() > 64) recent_records_.pop_back();

        if (history_buckets_.empty() || history_buckets_.back().minute != min_idx) {
            LifetimeBucket b;
            b.minute = min_idx;
            history_buckets_.push_back(b);
            if (history_buckets_.size() > 120) history_buckets_.pop_front();
        }
        auto& cur_b = history_buckets_.back();
        cur_b.reqs += 1;
        cur_b.in_tokens += prompt_ids.size();
        cur_b.prefix_hit += res.prefix_hit;
        cur_b.out_tokens += res.gen_ids.size();
        cur_b.prefill_ms += res.prefill_ms;
        cur_b.decode_ms += res.decode_ms;

        auto& ss = session_stats_[eff_sid];
        ss.session_id = eff_sid;
        ss.requests += 1;
        ss.prompt_tokens += prompt_ids.size();
        ss.prefix_hit_tokens += res.prefix_hit;
        ss.output_tokens += res.gen_ids.size();
        ss.prefill_ms += res.prefill_ms;
        ss.decode_ms += res.decode_ms;
        ss.spec_steps += res.spec_steps;
        ss.spec_accepted += res.spec_accepted;
        ss.last_uptime_s = up_s;
    }
    return res;
}

void MuseGlimmerHttpServer::run() {
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    svr_->set_read_timeout(600, 0);
    svr_->set_write_timeout(600, 0);
    svr_->set_keep_alive_timeout(30);
    svr_->set_payload_max_length(64ULL << 20); // 64 MiB JSON body for long contexts

    std::string required_api_key;
    if (const char* ak = std::getenv("NEFON_API_KEY"); ak && ak[0] != 0) {
        required_api_key = ak;
    }

    svr_->set_pre_routing_handler([required_api_key](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        const std::string req_hdrs = req.has_header("Access-Control-Request-Headers")
            ? req.get_header_value("Access-Control-Request-Headers")
            : "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta";
        res.set_header("Access-Control-Allow-Headers", req_hdrs);
        if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!required_api_key.empty() && req.path != "/health" && req.path != "/" && req.path != "/ui") {
            const std::string got = extract_req_api_key(req);
            if (!const_time_eq_str(got, required_api_key)) {
                res.status = 401;
                res.set_header("WWW-Authenticate", "Bearer");
                res.set_content(
                    "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}",
                    "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    auto serve_web_ui = [&](const httplib::Request&, httplib::Response& res) {
        const auto html = web_ui_html();
        res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    };
    svr_->Get("/", serve_web_ui);
    svr_->Get("/ui", serve_web_ui);
    web_tools::register_web_tool_routes(*svr_, cfg_.web_fetch_enabled, cfg_.web_search_enabled, cfg_.ext_tools_path);

    svr_->Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(engine_.device_id());
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        const double uptime_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        const int ph = active_phase_.load();
        const char* ph_str = (ph == 1) ? "prefill" : ((ph == 2) ? "decode" : "idle");
        const double act_elapsed_ms = active_busy_.load()
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - active_start_).count()
            : 0.0;
        const size_t act_out = active_output_tokens_.load();
        const double live_tps = (ph == 2 && act_elapsed_ms > 0.0) ? (double(act_out) * 1000.0 / act_elapsed_ms) : 0.0;

        nlohmann::json recent_arr = nlohmann::json::array();
        nlohmann::json buckets_arr = nlohmann::json::array();
        nlohmann::json sessions_arr = nlohmann::json::array();
        nlohmann::json cur_sess_json = nlohmann::json::object();
        std::string cur_sid;
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            cur_sid = active_busy_.load() ? active_session_id_
                                          : (last_session_id_.empty() ? active_session_id_ : last_session_id_);
            auto make_sess_json = [](const SessionStats& s) {
                const uint64_t new_tok = (s.prompt_tokens > s.prefix_hit_tokens) ? (s.prompt_tokens - s.prefix_hit_tokens) : 0;
                const double pre_tps = (s.prefill_ms > 0.0 && new_tok > 0) ? (double(new_tok) * 1000.0 / s.prefill_ms) : 0.0;
                const double dec_tps = (s.decode_ms > 0.0 && s.output_tokens > 0) ? (double(s.output_tokens) * 1000.0 / s.decode_ms) : 0.0;
                const double hit_pct = (s.prompt_tokens > 0) ? (100.0 * double(s.prefix_hit_tokens) / double(s.prompt_tokens)) : 0.0;
                const double spec_avg = (s.spec_steps > 0) ? (double(s.spec_accepted) / double(s.spec_steps)) : 0.0;
                return nlohmann::json{
                    {"session_id", s.session_id},
                    {"requests", s.requests},
                    {"prompt_tokens", s.prompt_tokens},
                    {"prefix_hit_tokens", s.prefix_hit_tokens},
                    {"new_prefill_tokens", new_tok},
                    {"output_tokens", s.output_tokens},
                    {"prefill_s", s.prefill_ms / 1000.0},
                    {"decode_s", s.decode_ms / 1000.0},
                    {"avg_prefill_tps", pre_tps},
                    {"avg_decode_tps", dec_tps},
                    {"hit_pct", hit_pct},
                    {"spec_steps", s.spec_steps},
                    {"spec_accepted", s.spec_accepted},
                    {"spec_avg", spec_avg},
                    {"last_uptime_s", s.last_uptime_s}
                };
            };
            auto it_cur = session_stats_.find(cur_sid);
            if (it_cur != session_stats_.end()) {
                cur_sess_json = make_sess_json(it_cur->second);
            } else {
                SessionStats empty_ss;
                empty_ss.session_id = cur_sid;
                cur_sess_json = make_sess_json(empty_ss);
            }
            std::vector<const SessionStats*> slist;
            slist.reserve(session_stats_.size());
            for (const auto& kv : session_stats_) slist.push_back(&kv.second);
            std::sort(slist.begin(), slist.end(), [](const SessionStats* a, const SessionStats* b) {
                return a->last_uptime_s > b->last_uptime_s;
            });
            for (size_t i = 0; i < std::min<size_t>(slist.size(), 16); ++i) {
                sessions_arr.push_back(make_sess_json(*slist[i]));
            }
            for (const auto& r : recent_records_) {
                recent_arr.push_back({
                    {"id", r.id},
                    {"uptime_s", r.uptime_s},
                    {"api", r.api},
                    {"session_id", r.session_id},
                    {"in_tokens", r.in_tokens},
                    {"prefix_hit", r.prefix_hit},
                    {"prefix_miss_reason", r.prefix_miss_reason},
                    {"out_tokens", r.out_tokens},
                    {"prefill_ms", r.prefill_ms},
                    {"decode_tps", r.decode_tps},
                    {"finish_reason", r.finish_reason}
                });
            }
            for (const auto& b : history_buckets_) {
                const uint64_t new_tok = (b.in_tokens > b.prefix_hit) ? (b.in_tokens - b.prefix_hit) : 0;
                const double pre_tps = (b.prefill_ms > 0.0 && new_tok > 0) ? (double(new_tok) * 1000.0 / b.prefill_ms) : 0.0;
                const double dec_tps = (b.decode_ms > 0.0 && b.out_tokens > 0) ? (double(b.out_tokens) * 1000.0 / b.decode_ms) : 0.0;
                const double hit_pct = (b.in_tokens > 0) ? (100.0 * double(b.prefix_hit) / double(b.in_tokens)) : 0.0;
                buckets_arr.push_back({
                    {"minute", b.minute},
                    {"reqs", b.reqs},
                    {"in_tokens", b.in_tokens},
                    {"prefix_hit", b.prefix_hit},
                    {"out_tokens", b.out_tokens},
                    {"prefill_tps", pre_tps},
                    {"decode_tps", dec_tps},
                    {"hit_pct", hit_pct}
                });
            }
        }
        const double used_mib = std::round((tot_b - free_b) / 104857.6) / 10.0;
        const double total_mib = std::round(tot_b / 104857.6) / 10.0;
        const double arena_mib = std::round(double(engine_.vram_bytes()) / 104857.6) / 10.0;

        nlohmann::json j = {
            {"engine", "muse-glimmer"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"model_id", cfg_.model_id},
            {"kv_cache", engine_.use_kvarn_global() ? "kvarn-k4v4" : (engine_.kv_cache_int8() ? "int8" : "fp16")},
            {"max_seq_len", engine_.max_seq_len()},
            {"max_batch_slots", engine_.max_batch_slots()},
            {"global_kv_tokens", engine_.total_kv_capacity_tokens()},
            {"drafter", (dflash_ && dflash_->is_initialized()) ? "dflash2" : "none"},
            {"photon_enabled", engine_.photon_enabled()},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", active_busy_.load()},
            {"queue_depth", queue_depth_.load(std::memory_order_relaxed)},
            {"last_session_id", [&]() { std::lock_guard<std::mutex> lk(stats_mtx_); return last_session_id_; }()},
            {"uptime_s", uptime_s},
            {"active", {
                {"phase", ph_str},
                {"req_id", active_req_id_.load()},
                {"session_id", cur_sid},
                {"api", "oai"},
                {"prompt_tokens", active_prompt_tokens_.load()},
                {"output_tokens", act_out},
                {"elapsed_ms", act_elapsed_ms},
                {"live_decode_tps", live_tps},
                {"prefix_hit", active_prefix_hit_.load()}
            }},
            {"totals", {
                {"requests", req_count_.load()},
                {"errors", error_count_.load()},
                {"prompt_tokens", total_prompt_tokens_.load()},
                {"prefix_hit_tokens", total_prefix_hit_tokens_.load()},
                {"last_prefix_miss_reason", [&]() { std::lock_guard<std::mutex> lk(stats_mtx_); return last_prefix_miss_reason_; }()},
                {"last_prefix_diff", [&]() { std::lock_guard<std::mutex> lk(stats_mtx_); return last_prefix_diff_snippet_; }()},
                {"output_tokens", total_gen_tokens_.load()},
                {"decode_tokens", total_gen_tokens_.load()},
                {"prefill_s", double(total_prefill_us_.load()) / 1e6},
                {"decode_s", double(total_decode_us_.load()) / 1e6},
                {"spec_steps", total_spec_steps_.load()},
                {"spec_accepted", total_spec_accepted_.load()},
                {"tool_calls", total_tool_calls_.load()}
            }},
            {"vram", {
                {"used_mib", used_mib},
                {"total_mib", total_mib},
                {"arena_mib", arena_mib}
            }},
            {"context", {
                {"seq_len", engine_.cur_pos()},
                {"max_context", engine_.max_seq_len()}
            }},
            {"host_prefix_cache", {
                {"entries", engine_.host_prefix_cache_count()},
                {"used_mib", std::round(double(engine_.host_prefix_cache_bytes()) / 104857.6) / 10.0},
                {"budget_mib", std::round(double(engine_.host_prefix_budget_bytes()) / 104857.6) / 10.0}
            }},
            {"current_session", cur_sess_json},
            {"sessions", sessions_arr},
            {"recent", recent_arr},
            {"history_buckets", buckets_arr}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/api/queue", [&](const httplib::Request&, httplib::Response& res) {
        const int ph = active_phase_.load();
        const char* ph_str = (ph == 1) ? "prefill" : ((ph == 2) ? "decode" : "idle");
        std::string sess;
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            sess = last_session_id_;
        }
        nlohmann::json j = {
            {"busy", active_busy_.load()},
            {"queue_depth", queue_depth_.load(std::memory_order_relaxed)},
            {"active_req_id", active_req_id_.load()},
            {"active_phase", ph_str},
            {"last_session_id", sess}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/api/logs", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = {{"events", log_ring_.snapshot()}};
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = {
            {"status", "ok"},
            {"model", cfg_.model_id},
            {"arch", "muse-glimmer"},
            {"cur_pos", engine_.cur_pos()},
            {"max_seq_len", engine_.max_seq_len()}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = {
            {"object", "list"},
            {"data", nlohmann::json::array({{
                {"id", cfg_.model_id},
                {"object", "model"},
                {"created", 1735689600},
                {"owned_by", "meta-models"},
                {"max_model_len", engine_.max_seq_len()}
            }})}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get(R"(/v1/models/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string req_id = req.matches[1];
        if (req_id != cfg_.model_id) {
            res.status = 404;
            res.set_content(nlohmann::json({{"error", {{"message", "Model not found: " + req_id}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            return;
        }
        nlohmann::json j = {
            {"id", cfg_.model_id},
            {"object", "model"},
            {"created", 1735689600},
            {"owned_by", "meta-models"},
            {"max_model_len", engine_.max_seq_len()},
            {"capabilities", {{"vision", true}, {"tools", true}, {"reasoning", true}}}
        };
        res.set_content(j.dump(), "application/json");
    });

    http_common::register_tokenize_endpoints(*svr_, tok_);

    svr_->Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        std::string body;
        body += "# TYPE nefon_requests_total counter\n";
        body += "nefon_requests_total " + std::to_string(req_count_.load()) + "\n";
        body += "# TYPE nefon_prompt_tokens_total counter\n";
        body += "nefon_prompt_tokens_total " + std::to_string(total_prompt_tokens_.load()) + "\n";
        body += "# TYPE nefon_prefix_hit_tokens_total counter\n";
        body += "nefon_prefix_hit_tokens_total " + std::to_string(total_prefix_hit_tokens_.load()) + "\n";
        body += "# TYPE nefon_tool_calls_total counter\n";
        body += "nefon_tool_calls_total " + std::to_string(total_tool_calls_.load()) + "\n";
        body += "# TYPE nefon_queue_depth gauge\n";
        body += "nefon_queue_depth " + std::to_string(queue_depth_.load(std::memory_order_relaxed)) + "\n";
        body += "# TYPE nefon_gen_tokens_total counter\n";
        body += "nefon_gen_tokens_total " + std::to_string(total_gen_tokens_.load()) + "\n";
        res.set_content(body, "text/plain; version=0.0.4");
    });

    svr_->Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        try {
        if (cfg_.max_queue > 0 &&
            queue_depth_.load(std::memory_order_relaxed) >= static_cast<uint64_t>(cfg_.max_queue)) {
            res.status = 429;
            res.set_header("Retry-After", "2");
            res.set_content(nlohmann::json({{"error", {
                {"type", "rate_limit_error"},
                {"code", "server_busy"},
                {"message", "Server queue is full (max_queue=" + std::to_string(cfg_.max_queue) + "); retry shortly."}
            }}}).dump(), "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
            return;
        }

        const std::string nc_hdr = req.get_header_value("X-Nefon-No-Cache");
        const bool no_cache = (nc_hdr == "1" || nc_hdr == "true");
        no_cache_req_.store(no_cache, std::memory_order_relaxed);
        const std::string sid = resolve_session_id(req, body);
        if (!no_cache && !sid.empty()) {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            session_switched_.store(!last_session_id_.empty() && last_session_id_ != sid, std::memory_order_relaxed);
            last_session_id_ = sid;
        } else {
            session_switched_.store(false, std::memory_order_relaxed);
        }
        const uint64_t rid = ++req_count_;
        const std::string model = body.value("model", cfg_.model_id);
        const bool stream = body.value("stream", false);
        const nlohmann::json messages = body.value("messages", nlohmann::json::array());
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());
        const std::string effort = resolve_reasoning_effort(body);

        MuseGlimmerGenParams params;
        if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
            params.max_tokens = body["max_completion_tokens"].get<int>();
        } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            params.max_tokens = body["max_tokens"].get<int>();
        }
        params.max_tokens = std::clamp(params.max_tokens, 1, 65536);
        params.think_budget = resolve_think_budget(body, cfg_, effort, params.max_tokens);
        parse_gen_params_common(body, params);
        params.stop_sequences = parse_stop_sequences(body, "stop");

        const bool disable_thinking =
            (body.contains("enable_thinking") && body["enable_thinking"].is_boolean() && !body["enable_thinking"].get<bool>());
        std::string prompt_text = format_muse_glimmer_chat_prompt(messages, tools, effort, true);
        prompt_text = apply_response_format_hint(std::move(prompt_text), params);
        if (disable_thinking) {
            prompt_text += " to=user<|message|>";
        }
        std::vector<int64_t> prompt_ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_token_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_token_id());
        }
        if (static_cast<int>(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {
                {"type", "invalid_request_error"},
                {"code", "context_length_exceeded"},
                {"message", "Prompt exceeds max_context (" + std::to_string(prompt_ids.size()) + " >= " + std::to_string(engine_.max_seq_len()) + ")"},
                {"prompt_tokens", prompt_ids.size()},
                {"max_context", engine_.max_seq_len()}
            }}}).dump(), "application/json");
            return;
        }
        uint64_t rng = 0x517CC1B727220A95ULL ^ (rid * 0x9E3779B97F4A7C15ULL);
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = body["seed"].get<uint64_t>() | 1ULL;
        }

        if (!stream) {
            if (req.is_connection_closed && req.is_connection_closed()) {
                res.status = 499;
                return;
            }
            const auto gr = run_generation(rid, prompt_ids, params, rng, nullptr, true,
                                          [&req]() { return req.is_connection_closed && req.is_connection_closed(); }, sid);
            std::string raw = tok_.decode(gr.gen_ids, false);
            if (!gr.matched_stop_sequence.empty() && raw.size() >= gr.matched_stop_sequence.size()) {
                raw.resize(raw.size() - gr.matched_stop_sequence.size());
            }
            if (disable_thinking) {
                raw = " to=user<|message|>" + raw;
            }
            const auto parsed = parse_muse_glimmer_response(raw);

            nlohmann::json msg = {{"role", "assistant"}};
            if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = parsed.reasoning_content;
            if (!parsed.tool_calls.empty()) {
                total_tool_calls_.fetch_add(parsed.tool_calls.size());
                msg["content"] = parsed.content.empty() ? nlohmann::json(nullptr) : nlohmann::json(parsed.content);
                msg["tool_calls"] = parsed.tool_calls;
            } else {
                msg["content"] = parsed.content;
            }

            const std::string finish_reason = !parsed.tool_calls.empty() ? "tool_calls" : gr.finish_reason;
            const double prompt_tps = (gr.prefill_ms > 0.0)
                ? (double(prompt_ids.size() - gr.prefix_hit) * 1000.0 / gr.prefill_ms)
                : 0.0;
            const double decode_tps = (gr.decode_ms > 0.0)
                ? (double(gr.gen_ids.size()) * 1000.0 / gr.decode_ms)
                : 0.0;
            nlohmann::json choice0 = {
                {"index", 0},
                {"message", msg},
                {"finish_reason", finish_reason}
            };
            if (params.return_logprobs && !gr.token_logprobs.empty()) {
                nlohmann::json content_lp = nlohmann::json::array();
                for (const auto& entry : gr.token_logprobs) {
                    nlohmann::json top_arr = nlohmann::json::array();
                    for (const auto& tp : entry.top) {
                        top_arr.push_back({{"token", tok_.decode_one(tp.first, false)}, {"logprob", tp.second}});
                    }
                    content_lp.push_back({
                        {"token", tok_.decode_one(entry.token_id, false)},
                        {"logprob", entry.logprob},
                        {"top_logprobs", top_arr}
                    });
                }
                choice0["logprobs"] = {{"content", content_lp}};
            }
            nlohmann::json resp = {
                {"id", "chatcmpl-muse-" + std::to_string(rid)},
                {"object", "chat.completion"},
                {"created", 1735689600},
                {"model", model},
                {"choices", nlohmann::json::array({choice0})},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gr.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + gr.gen_ids.size()},
                    {"prompt_tokens_details", {{"cached_tokens", gr.prefix_hit}}}
                }},
                {"timings", {
                    {"prompt_ms", gr.prefill_ms},
                    {"prompt_per_second", prompt_tps},
                    {"predicted_ms", gr.decode_ms},
                    {"predicted_per_second", decode_tps},
                    {"spec_steps", gr.spec_steps},
                    {"m1_steps", gr.m1_steps},
                    {"avg_accepted", (gr.spec_steps > 0) ? (double(gr.spec_accepted) / double(gr.spec_steps)) : 0.0},
                    {"prefill_ms", gr.prefill_ms},
                    {"decode_ms", gr.decode_ms},
                    {"decode_tok_per_s", decode_tps}
                }}
            };
            http_common::set_nefon_telemetry_headers(
                res, gr.prefix_hit, gr.prefix_miss_reason, gr.spec_accepted, gr.spec_steps);
            res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, rid, model, prompt_ids, params, rng, sid, disable_thinking](size_t, httplib::DataSink& sink) mutable {
                const std::string cid = "chatcmpl-muse-" + std::to_string(rid);
                {
                    nlohmann::json first = {
                        {"id", cid},
                        {"object", "chat.completion.chunk"},
                        {"created", 1735689600},
                        {"model", model},
                        {"choices", nlohmann::json::array({{
                            {"index", 0},
                            {"delta", {{"role", "assistant"}}},
                            {"finish_reason", nullptr}
                        }})}
                    };
                    const auto s = format_sse_data(first);
                    if (!sink.write(s.data(), s.size())) return false;
                }

                SseStreamBridge bridge;
                bridge.started.store(true, std::memory_order_release);

                std::thread worker([&]() {
                    try {
                        auto push_oai_delta = [&](const nlohmann::json& delta) {
                            nlohmann::json chunk = {
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", 1735689600},
                                {"model", model},
                                {"choices", nlohmann::json::array({{
                                    {"index", 0},
                                    {"delta", delta},
                                    {"finish_reason", nullptr}
                                }})}
                            };
                            bridge.push(format_sse_data(chunk));
                        };

                        MuseGlimmerStreamCallbacks cbs;
                        cbs.on_reasoning = [&](std::string_view sv) {
                            push_oai_delta({{"reasoning_content", std::string(sv)}});
                        };
                        cbs.on_content = [&](std::string_view sv) {
                            push_oai_delta({{"content", std::string(sv)}});
                        };
                        cbs.on_tool_call_start = [&](size_t idx, const std::string& id, const std::string& name) {
                            push_oai_delta({{"tool_calls", nlohmann::json::array({{
                                {"index", idx},
                                {"id", id},
                                {"type", "function"},
                                {"function", {{"name", name}, {"arguments", ""}}}
                            }})}});
                        };
                        cbs.on_tool_call_args = [&](size_t idx, std::string_view delta) {
                            push_oai_delta({{"tool_calls", nlohmann::json::array({{
                                {"index", idx},
                                {"function", {{"arguments", std::string(delta)}}}
                            }})}});
                        };

                        MuseGlimmerStreamParser parser(std::move(cbs));
                        if (disable_thinking) {
                            parser.feed(" to=user<|message|>");
                        }
                        auto should_abort = [&]() -> bool {
                            return bridge.aborted.load(std::memory_order_acquire) ||
                                   (svr_ && !svr_->is_running());
                        };

                        const auto gr = run_generation(
                            rid, prompt_ids, params, rng,
                            [&](int64_t tok_id) -> bool {
                                if (should_abort()) return false;
                                parser.feed(tok_.decode_one(tok_id, false));
                                return !bridge.aborted.load(std::memory_order_acquire);
                            },
                            true, should_abort, sid);

                        if (!bridge.aborted.load(std::memory_order_acquire)) {
                            parser.finish();
                            if (parser.tool_call_count() > 0) {
                                total_tool_calls_.fetch_add(parser.tool_call_count());
                            }
                            const std::string finish_reason =
                                (parser.tool_call_count() > 0) ? "tool_calls" : gr.finish_reason;
                            nlohmann::json last = {
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", 1735689600},
                                {"model", model},
                                {"choices", nlohmann::json::array({{
                                    {"index", 0},
                                    {"delta", nlohmann::json::object()},
                                    {"finish_reason", finish_reason}
                                }})},
                                {"usage", {
                                    {"prompt_tokens", prompt_ids.size()},
                                    {"completion_tokens", gr.gen_ids.size()},
                                    {"total_tokens", prompt_ids.size() + gr.gen_ids.size()},
                                    {"prompt_tokens_details", {{"cached_tokens", gr.prefix_hit}}}
                                }}
                            };
                            bridge.push(format_sse_data(last) + "data: [DONE]\n\n");
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/chat/completions stream error: %s\n", e.what());
                    }
                    bridge.finish();
                });

                drain_sse_bridge(
                    sink, bridge,
                    hf::SseKeepAlive::openai_ping_frame(),
                    hf::SseKeepAlive::openai_ping_frame(),
                    2000);
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/chat/completions error: %s\n", e.what());
            res.status = 500;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
        }
    });

    svr_->Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        if (cfg_.max_queue > 0 &&
            queue_depth_.load(std::memory_order_relaxed) >= static_cast<uint64_t>(cfg_.max_queue)) {
            res.status = 429;
            res.set_header("Retry-After", "2");
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {
                {"type", "rate_limit_error"},
                {"message", "Server queue is full (max_queue=" + std::to_string(cfg_.max_queue) + "); retry shortly."}
            }}}).dump(), "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(),
                            "application/json");
            return;
        }

        const std::string nc_hdr = req.get_header_value("X-Nefon-No-Cache");
        const bool no_cache = (nc_hdr == "1" || nc_hdr == "true");
        no_cache_req_.store(no_cache, std::memory_order_relaxed);
        const std::string sid = resolve_session_id(req, body);
        if (!no_cache && !sid.empty()) {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            session_switched_.store(!last_session_id_.empty() && last_session_id_ != sid, std::memory_order_relaxed);
            last_session_id_ = sid;
        } else {
            session_switched_.store(false, std::memory_order_relaxed);
        }
        const uint64_t rid = ++req_count_;
        const std::string model = body.value("model", cfg_.model_id);
        const bool stream = body.value("stream", false);

        const nlohmann::json oai_msgs = anthropic_to_oai_messages(body);
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());
        const std::string effort = resolve_reasoning_effort(body);

        MuseGlimmerGenParams params;
        params.max_tokens = std::clamp(body.value("max_tokens", 4096), 1, 65536);
        params.think_budget = resolve_think_budget(body, cfg_, effort, params.max_tokens);
        params.temperature = body.value("temperature", 1.0f);
        params.top_p = body.value("top_p", 0.95f);
        params.top_k = body.value("top_k", 64);
        params.stop_sequences = parse_stop_sequences(body, "stop_sequences");

        const std::string prompt_text = format_muse_glimmer_chat_prompt(oai_msgs, tools, effort, true);
        std::vector<int64_t> prompt_ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_token_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_token_id());
        }
        if (prompt_ids.empty()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", "Empty prompt"}}}}).dump(), "application/json");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {
                {"type", "invalid_request_error"},
                {"code", "context_length_exceeded"},
                {"message", "Prompt exceeds max_context (" + std::to_string(prompt_ids.size()) + " >= " + std::to_string(engine_.max_seq_len()) + ")"},
                {"prompt_tokens", prompt_ids.size()},
                {"max_context", engine_.max_seq_len()}
            }}}).dump(), "application/json");
            return;
        }
        uint64_t rng = 0x517CC1B727220A95ULL ^ (rid * 0x9E3779B97F4A7C15ULL);

        if (!stream) {
            if (req.is_connection_closed && req.is_connection_closed()) {
                res.status = 499;
                return;
            }
            const auto gr = run_generation(rid, prompt_ids, params, rng, nullptr, true,
                                          [&req]() { return req.is_connection_closed && req.is_connection_closed(); }, sid);
            const std::string raw = tok_.decode(gr.gen_ids, false);
            const auto parsed = parse_muse_glimmer_response(raw);
            if (!parsed.tool_calls.empty()) {
                total_tool_calls_.fetch_add(parsed.tool_calls.size());
            }

            nlohmann::json content = nlohmann::json::array();
            if (!parsed.reasoning_content.empty()) {
                content.push_back({{"type", "thinking"}, {"thinking", parsed.reasoning_content}});
            }
            if (!parsed.content.empty()) {
                content.push_back({{"type", "text"}, {"text", parsed.content}});
            }
            for (const auto& tc : parsed.tool_calls) {
                nlohmann::json inp = nlohmann::json::object();
                try {
                    inp = nlohmann::json::parse(tc["function"]["arguments"].get<std::string>());
                } catch (...) {}
                content.push_back({
                    {"type", "tool_use"},
                    {"id", tc.value("id", "toolu_muse")},
                    {"name", tc["function"].value("name", "")},
                    {"input", inp}
                });
            }
            const std::string stop_reason = !parsed.tool_calls.empty() ? "tool_use"
                                          : (gr.finish_reason == "stop" ? "end_turn" : "max_tokens");

            http_common::set_nefon_telemetry_headers(
                res, gr.prefix_hit, gr.prefix_miss_reason, gr.spec_accepted, gr.spec_steps);

            nlohmann::json resp = {
                {"id", "msg_muse_" + std::to_string(rid)},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model},
                {"content", content},
                {"stop_reason", stop_reason},
                {"stop_sequence", nullptr},
                {"usage", {
                    {"input_tokens", prompt_ids.size()},
                    {"output_tokens", gr.gen_ids.size()},
                    {"cache_read_input_tokens", gr.prefix_hit}
                }}
            };
            res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, rid, model, prompt_ids, params, rng, sid](size_t, httplib::DataSink& sink) mutable {
                const std::string msg_id = "msg_muse_" + std::to_string(rid);
                // Flush HTTP 200 SSE headers immediately with an SSE comment so clients never stall on prefill
                static constexpr char kInitComment[] = ": ok\n\n";
                if (!sink.write(kInitComment, sizeof(kInitComment) - 1)) return false;

                SseStreamBridge bridge;

                std::thread worker([&]() {
                    try {
                        bool sent_msg_start = false;
                        auto ensure_msg_start = [&](size_t cached_tokens) {
                            if (sent_msg_start) return;
                            sent_msg_start = true;
                            bridge.push(format_anthropic_sse("message_start", {
                                {"type", "message_start"},
                                {"message", {
                                    {"id", msg_id}, {"type", "message"}, {"role", "assistant"},
                                    {"model", model}, {"content", nlohmann::json::array()},
                                    {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                    {"usage", {
                                        {"input_tokens", prompt_ids.size()},
                                        {"cache_read_input_tokens", cached_tokens},
                                        {"output_tokens", 0}
                                    }}
                                }}
                            }));
                            bridge.started.store(true, std::memory_order_release);
                        };

                        enum class BlkKind { None, Thinking, Text, ToolUse };
                        BlkKind cur_blk = BlkKind::None;
                        size_t cur_blk_idx = 0;
                        size_t next_blk_idx = 0;

                        auto close_blk = [&]() {
                            if (cur_blk == BlkKind::None) return;
                            if (cur_blk == BlkKind::Thinking) {
                                bridge.push(format_anthropic_sse("content_block_delta", {
                                    {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                    {"delta", {{"type", "signature_delta"}, {"signature", "hf-local"}}}
                                }));
                            }
                            bridge.push(format_anthropic_sse("content_block_stop", {
                                {"type", "content_block_stop"}, {"index", cur_blk_idx}
                            }));
                            cur_blk = BlkKind::None;
                        };

                        MuseGlimmerStreamCallbacks cbs;
                        cbs.on_reasoning = [&](std::string_view sv) {
                            ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                            if (cur_blk != BlkKind::Thinking) {
                                close_blk();
                                cur_blk_idx = next_blk_idx++;
                                cur_blk = BlkKind::Thinking;
                                bridge.push(format_anthropic_sse("content_block_start", {
                                    {"type", "content_block_start"}, {"index", cur_blk_idx},
                                    {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                                }));
                            }
                            bridge.push(format_anthropic_sse("content_block_delta", {
                                {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                {"delta", {{"type", "thinking_delta"}, {"thinking", std::string(sv)}}}
                            }));
                        };
                        cbs.on_content = [&](std::string_view sv) {
                            ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                            if (cur_blk != BlkKind::Text) {
                                close_blk();
                                cur_blk_idx = next_blk_idx++;
                                cur_blk = BlkKind::Text;
                                bridge.push(format_anthropic_sse("content_block_start", {
                                    {"type", "content_block_start"}, {"index", cur_blk_idx},
                                    {"content_block", {{"type", "text"}, {"text", ""}}}
                                }));
                            }
                            bridge.push(format_anthropic_sse("content_block_delta", {
                                {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                {"delta", {{"type", "text_delta"}, {"text", std::string(sv)}}}
                            }));
                        };
                        cbs.on_tool_call_start = [&](size_t, const std::string& id, const std::string& name) {
                            ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                            close_blk();
                            cur_blk_idx = next_blk_idx++;
                            cur_blk = BlkKind::ToolUse;
                            bridge.push(format_anthropic_sse("content_block_start", {
                                {"type", "content_block_start"}, {"index", cur_blk_idx},
                                {"content_block", {{"type", "tool_use"}, {"id", id}, {"name", name}, {"input", nlohmann::json::object()}}}
                            }));
                        };
                        cbs.on_tool_call_args = [&](size_t, std::string_view delta) {
                            if (cur_blk != BlkKind::ToolUse) return;
                            bridge.push(format_anthropic_sse("content_block_delta", {
                                {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                {"delta", {{"type", "input_json_delta"}, {"partial_json", std::string(delta)}}}
                            }));
                        };
                        cbs.on_tool_call_end = [&](size_t) {
                            if (cur_blk == BlkKind::ToolUse) close_blk();
                        };

                        MuseGlimmerStreamParser parser(std::move(cbs));
                        auto should_abort = [&]() -> bool {
                            return bridge.aborted.load(std::memory_order_acquire) ||
                                   (svr_ && !svr_->is_running());
                        };

                        const auto gr = run_generation(
                            rid, prompt_ids, params, rng,
                            [&](int64_t tok_id) -> bool {
                                if (should_abort()) return false;
                                ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                                parser.feed(tok_.decode_one(tok_id, false));
                                return !bridge.aborted.load(std::memory_order_acquire);
                            },
                            true, should_abort, sid);

                        if (!bridge.aborted.load(std::memory_order_acquire)) {
                            ensure_msg_start(gr.prefix_hit);
                            parser.finish();
                            close_blk();
                            if (parser.tool_call_count() > 0) {
                                total_tool_calls_.fetch_add(parser.tool_call_count());
                            }
                            const std::string stop_reason = (parser.tool_call_count() > 0)
                                ? "tool_use"
                                : (gr.finish_reason == "stop" ? "end_turn" : "max_tokens");
                            bridge.push(
                                format_anthropic_sse("message_delta", {
                                    {"type", "message_delta"},
                                    {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                                    {"usage", {{"output_tokens", gr.gen_ids.size()}}}
                                }) +
                                format_anthropic_sse("message_stop", {{"type", "message_stop"}}));
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/messages stream error: %s\n", e.what());
                    }
                    bridge.finish();
                });

                drain_sse_bridge(
                    sink, bridge,
                    hf::SseKeepAlive::openai_ping_frame(),
                    hf::SseKeepAlive::anthropic_ping_frame(),
                    2000);
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
    });

    svr_->Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(),
                            "application/json");
            return;
        }
        const nlohmann::json oai_msgs = anthropic_to_oai_messages(body);
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());
        const std::string effort = resolve_reasoning_effort(body);
        const std::string prompt_text = format_muse_glimmer_chat_prompt(oai_msgs, tools, effort, true);
        std::vector<int64_t> ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (ids.empty() || ids[0] != tok_.bos_token_id())) {
            ids.insert(ids.begin(), tok_.bos_token_id());
        }
        res.set_content(nlohmann::json({{"input_tokens", ids.size()}}).dump(), "application/json");
    });

    svr_->Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
            return;
        }
        const std::string nc_hdr = req.get_header_value("X-Nefon-No-Cache");
        const bool no_cache = (nc_hdr == "1" || nc_hdr == "true");
        no_cache_req_.store(no_cache, std::memory_order_relaxed);
        const std::string sid = resolve_session_id(req, body);
        if (!no_cache && !sid.empty()) {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            session_switched_.store(!last_session_id_.empty() && last_session_id_ != sid, std::memory_order_relaxed);
            last_session_id_ = sid;
        } else {
            session_switched_.store(false, std::memory_order_relaxed);
        }
        const uint64_t rid = ++req_count_;
        const std::string model = body.value("model", cfg_.model_id);
        const bool stream = body.value("stream", false);
        std::string prompt_text;
        if (body.contains("prompt") && body["prompt"].is_string()) {
            prompt_text = body["prompt"].get<std::string>();
        }
        MuseGlimmerGenParams params;
        params.max_tokens = std::clamp(body.value("max_tokens", 256), 1, 65536);
        parse_gen_params_common(body, params);
        params.stop_sequences = parse_stop_sequences(body, "stop");

        std::vector<int64_t> prompt_ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_token_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_token_id());
        }
        if (static_cast<int>(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {
                {"type", "invalid_request_error"},
                {"code", "context_length_exceeded"},
                {"message", "Prompt exceeds max_context (" + std::to_string(prompt_ids.size()) + " >= " + std::to_string(engine_.max_seq_len()) + ")"},
                {"prompt_tokens", prompt_ids.size()},
                {"max_context", engine_.max_seq_len()}
            }}}).dump(), "application/json");
            return;
        }
        uint64_t rng = 0x517CC1B727220A95ULL ^ (rid * 0x9E3779B97F4A7C15ULL);
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = body["seed"].get<uint64_t>() | 1ULL;
        }

        if (!stream) {
            if (req.is_connection_closed && req.is_connection_closed()) {
                res.status = 499;
                return;
            }
            const auto gr = run_generation(rid, prompt_ids, params, rng, nullptr, true,
                                          [&req]() { return req.is_connection_closed && req.is_connection_closed(); }, sid);
            std::string raw = tok_.decode(gr.gen_ids, false);
            if (!gr.matched_stop_sequence.empty() && raw.size() >= gr.matched_stop_sequence.size()) {
                raw.resize(raw.size() - gr.matched_stop_sequence.size());
            }
            nlohmann::json resp = {
                {"id", "cmpl-muse-" + std::to_string(rid)},
                {"object", "text_completion"},
                {"created", 1735689600},
                {"model", model},
                {"choices", nlohmann::json::array({{
                    {"text", raw},
                    {"index", 0},
                    {"finish_reason", gr.finish_reason}
                }})},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gr.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + gr.gen_ids.size()}
                }}
            };
            res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, rid, model, prompt_ids, params, rng, sid](size_t, httplib::DataSink& sink) mutable {
                const std::string cid = "cmpl-muse-" + std::to_string(rid);
                static constexpr char kInitComment[] = ": ok\n\n";
                if (!sink.write(kInitComment, sizeof(kInitComment) - 1)) return false;

                SseStreamBridge bridge;
                bridge.started.store(true, std::memory_order_release);

                std::thread worker([&]() {
                    try {
                        auto should_abort = [&]() -> bool {
                            return bridge.aborted.load(std::memory_order_acquire) ||
                                   (svr_ && !svr_->is_running());
                        };
                        const auto gr = run_generation(
                            rid, prompt_ids, params, rng,
                            [&](int64_t tok_id) -> bool {
                                if (should_abort()) return false;
                                nlohmann::json chunk = {
                                    {"id", cid},
                                    {"object", "text_completion"},
                                    {"created", 1735689600},
                                    {"model", model},
                                    {"choices", nlohmann::json::array({{
                                        {"text", tok_.decode_one(tok_id, false)},
                                        {"index", 0},
                                        {"finish_reason", nullptr}
                                    }})}
                                };
                                bridge.push(format_sse_data(chunk));
                                return !bridge.aborted.load(std::memory_order_acquire);
                            },
                            true, should_abort, sid);
                        if (!bridge.aborted.load(std::memory_order_acquire)) {
                            nlohmann::json fin = {
                                {"id", cid},
                                {"object", "text_completion"},
                                {"created", 1735689600},
                                {"model", model},
                                {"choices", nlohmann::json::array({{
                                    {"text", ""},
                                    {"index", 0},
                                    {"finish_reason", gr.finish_reason}
                                }})}
                            };
                            bridge.push(format_sse_data(fin) + "data: [DONE]\n\n");
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/completions stream error: %s\n", e.what());
                    }
                    bridge.finish();
                });

                drain_sse_bridge(
                    sink, bridge,
                    hf::SseKeepAlive::openai_ping_frame(),
                    hf::SseKeepAlive::openai_ping_frame(),
                    2000);
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
    });

    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    std::atomic<bool> idle_stop{false};
    std::thread idle_th;
    if (cfg_.idle_exit_s > 0) {
        idle_th = std::thread([this, &idle_stop]() {
            while (!idle_stop.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                if (idle_stop.load(std::memory_order_relaxed)) break;
                if (!active_busy_.load(std::memory_order_relaxed) &&
                    queue_depth_.load(std::memory_order_relaxed) == 0) {
                    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
                    const int64_t last_s = last_activity_s_.load(std::memory_order_relaxed);
                    if (last_s > 0 && (now_s - last_s) >= cfg_.idle_exit_s) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] Idle for %ds; shutting down cleanly.\n", cfg_.idle_exit_s);
                        svr_->stop();
                        break;
                    }
                }
            }
        });
    }
    std::fprintf(stderr, "[MuseGlimmerHttpServer] Listening on http://%s:%d (model_id='%s')\n",
                 cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str());
    svr_->listen(cfg_.host, cfg_.port);
    idle_stop.store(true, std::memory_order_relaxed);
    if (idle_th.joinable()) idle_th.join();
    {
        std::lock_guard<std::mutex> lk(batch_mtx_);
        batch_stop_ = true;
    }
    batch_cv_.notify_all();
    if (batch_thread_.joinable()) {
        batch_thread_.join();
    }
}

} // namespace muse_glimmer
} // namespace hf
