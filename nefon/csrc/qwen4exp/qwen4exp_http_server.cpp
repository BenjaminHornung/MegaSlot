#include "qwen4exp_http_server.hpp"
#include "server_helpers.hpp"
#include "think_budget.hpp"
#ifndef NEFON_VERSION
#define NEFON_VERSION "dev"
#endif
#define CPPHTTPLIB_TCP_NODELAY true
#include "httplib.h"
#include "json.hpp"
#include "web_tools.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <numeric>
#include <string>
#include <vector>

namespace hf {
namespace qwen4exp {

namespace {

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(uint64_t& rng) {
    return static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static std::string make_req_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "chatcmpl-q38-%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

static std::string make_anthropic_msg_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "msg_q38_%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

static float json_float_or(const nlohmann::json& obj, const char* key, float def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number()) return it->get<float>();
    return def;
}

static int json_int_or(const nlohmann::json& obj, const char* key, int def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number_integer()) return it->get<int>();
    return def;
}

static bool has_stop_match(const std::string& text, const std::vector<std::string>& stops,
                           size_t& cut_pos, std::string& matched) {
    cut_pos = std::string::npos;
    matched.clear();
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && (cut_pos == std::string::npos || pos < cut_pos)) {
            cut_pos = pos;
            matched = s;
        }
    }
    return cut_pos != std::string::npos;
}

struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true); }
    ~BusyGuard() { flag.store(false); }
};

static std::vector<std::string> parse_stops(const nlohmann::json& body, const char* key) {
    std::vector<std::string> out;
    if (!body.contains(key)) return out;
    const auto& s = body[key];
    if (s.is_string()) {
        if (!s.get<std::string>().empty()) out.push_back(s.get<std::string>());
    } else if (s.is_array()) {
        for (const auto& item : s) {
            if (item.is_string() && !item.get<std::string>().empty()) {
                out.push_back(item.get<std::string>());
            }
        }
    }
    return out;
}

} // namespace

Qwen4ExpHttpServer::Qwen4ExpHttpServer(
    Qwen4ExpEngine& engine,
    const Qwen4Tokenizer& tokenizer,
    const ServerConfig& cfg,
    Qwen4ExpDraftModel* draft_model,
    int draft_k,
    std::string session_file)
    : engine_(engine), tok_(tokenizer), chat_(tokenizer), cfg_(cfg),
      draft_(draft_model), draft_k_(std::clamp(draft_k, 1, Qwen4ExpEngine::MAX_SPEC_K)),
      session_file_(std::move(session_file))
{
    forced_close_think_ = tok_.tokenize_segment("\n</think>\n\n", /*allow_special=*/true);
    if (!session_file_.empty()) {
        (void)engine_.load_prefix_ring_disk(session_file_);
    }
}

Qwen4ExpHttpServer::~Qwen4ExpHttpServer() {
    stop();
    if (!session_file_.empty()) {
        std::lock_guard<std::mutex> lk(gen_mtx_);
        (void)engine_.save_prefix_ring_disk(session_file_);
    }
}

void Qwen4ExpHttpServer::stop() {
    stop_requested_.store(true);
    if (svr_ptr_) {
        static_cast<httplib::Server*>(svr_ptr_)->stop();
    }
}

int Qwen4ExpHttpServer::effective_max_ctx() const {
    const int kv_cap = engine_.max_seq_len();
    if (engine_.photon_enabled()) {
        return std::min(engine_.config().context_length, kv_cap * engine_.photon_compress());
    }
    if (cfg_.max_context_override > 0) return std::min(kv_cap, cfg_.max_context_override);
    return kv_cap;
}

int32_t Qwen4ExpHttpServer::sample_logits(
    const float* logits, int vocab_size,
    float temperature, float top_p, int top_k, uint64_t& rng_state) const
{
    if (temperature <= 1e-6f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    const int K = (top_k > 0 && top_k < vocab_size) ? top_k : std::min(vocab_size, 256);
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(size_t(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        top.emplace_back(logits[i], i);
    }
    std::nth_element(top.begin(), top.begin() + K, top.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    top.resize(size_t(K));
    std::sort(top.begin(), top.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float max_l = top[0].first;
    const float inv_t = 1.0f / temperature;
    std::vector<float> probs(static_cast<size_t>(K));
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        const float p = std::exp((top[i].first - max_l) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0)) return top[0].second;
    const double inv_sum = 1.0 / sum;

    int keep = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < K; ++i) {
            cum += probs[i] * inv_sum;
            if (cum >= double(top_p)) { keep = i + 1; break; }
        }
    }
    double sub_sum = 0.0;
    for (int i = 0; i < keep; ++i) sub_sum += probs[i];
    const double r = uniform01(rng_state) * sub_sum;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= r) return top[i].second;
    }
    return top[keep - 1].second;
}

Qwen4ExpGenResult Qwen4ExpHttpServer::run_generation(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const Qwen4ExpGenParams& params,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token,
    bool is_anthropic,
    bool is_stream)
{
    std::lock_guard<std::mutex> lk(gen_mtx_);
    BusyGuard busy(busy_);
    LiveTelemetry::ActiveGuard active(telemetry_);
    (void)cudaSetDevice(cfg_.device_id);

    Qwen4ExpGenResult res;
    const int V = engine_.config().vocab_size;
    const bool greedy = (params.temperature <= 1e-6f);
    std::vector<float> h_logits;
    if (!greedy) h_logits.resize(size_t(Qwen4ExpEngine::MAX_SPEC_M) * size_t(V));

    telemetry_.begin_prefill(rid, is_anthropic, prompt_ids.size());

    // Exact multi-turn + Host-RAM Prefix State Ring Cache reuse:
    // 1. Live in-VRAM continuation (0 ms): if prompt_ids strictly extends engine_.history_ids().
    // 2. Host-RAM Prefix Ring restore (~6 ms for 4K prefix, 0 B VRAM): restores longest cached prefix!
    const auto& hist = engine_.history_ids();
    size_t prefix_hit = 0;
    if (!hist.empty() && prompt_ids.size() > hist.size() &&
        std::equal(hist.begin(), hist.end(), prompt_ids.begin())) {
        prefix_hit = hist.size();
    } else {
        prefix_hit = engine_.restore_longest_prefix(prompt_ids.data(), prompt_ids.size());
        if (prefix_hit == 0) {
            engine_.reset();
        }
    }
    res.prefix_hit = prefix_hit;

    const auto tp0 = std::chrono::steady_clock::now();
    // Dual-point prefix snapshotting: if a shared system/turn boundary (<|im_end|>) sits inside the
    // new suffix, prefill up to that boundary first and snapshot it so independent conversations
    // sharing the same system prompt or tool definitions get an instant prefix hit on turn 1!
    size_t prefill_start = prefix_hit;
    if (engine_.prefix_cache_stats().enabled && prompt_ids.size() >= 192) {
        // Find the second-to-last stop/turn-end token (<|im_end|>)
        size_t split_pos = 0;
        int end_seen = 0;
        for (size_t i = prompt_ids.size(); i-- > prefix_hit; ) {
            if (tok_.is_stop_token(prompt_ids[i])) {
                ++end_seen;
                if (end_seen == 2) {
                    split_pos = i + 1;
                    break;
                }
            }
        }
        if (split_pos > prefix_hit && split_pos >= 128 && split_pos + 4 < prompt_ids.size()) {
            engine_.prefill_no_logits(prompt_ids.data() + prefix_hit,
                                      static_cast<int>(split_pos - prefix_hit));
            (void)engine_.save_prefix_snapshot();
            prefill_start = split_pos;
        }
    }

    const int64_t* suf_ptr = prompt_ids.data() + prefill_start;
    const int suf_len = static_cast<int>(prompt_ids.size() - prefill_start);
    int32_t first_argmax = engine_.prefill(suf_ptr, suf_len, greedy ? nullptr : h_logits.data());
    if (prompt_ids.size() >= 128) {
        (void)engine_.save_prefix_snapshot();
    }
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    int64_t next_tok = greedy ? int64_t(first_argmax)
                              : int64_t(sample_logits(h_logits.data(), V, params.temperature,
                                                      params.top_p, params.top_k, rng_state));

    telemetry_.mark_prefill_done(prefix_hit, 1);

    const int think_cap = compute_think_budget_limit(params.start_in_think, params.think_budget, params.max_tokens);
    bool in_think = params.start_in_think;
    int think_tokens = 0;
    std::string raw_text;
    std::string tail_check;
    const int max_new = std::max(1, std::min(params.max_tokens, engine_.max_seq_len() - engine_.cur_pos() - 1));

    const auto td0 = std::chrono::steady_clock::now();
    int emitted = 0;
    auto emit_one = [&](int64_t tok_id) -> bool {
        if (stop_requested_.load(std::memory_order_relaxed)) {
            res.aborted = true;
            res.finish_reason = "stop";
            return false;
        }
        if (tok_.is_stop_token(tok_id)) {
            res.finish_reason = "stop";
            return false;
        }
        res.gen_ids.push_back(tok_id);
        ++emitted;
        const std::string piece = tok_.decode_one(tok_id, /*skip_special=*/false);
        raw_text += piece;
        if (in_think) {
            ++think_tokens;
            if (raw_text.find("</think>") != std::string::npos) in_think = false;
        }
        telemetry_.add_output_tokens(1, in_think ? 1 : 0);

        if (on_token && !on_token(tok_id)) {
            res.aborted = true;
            res.finish_reason = "stop";
            return false;
        }
        if (!params.stop_sequences.empty()) {
            size_t cut_pos = std::string::npos;
            std::string matched;
            if (has_stop_match(raw_text, params.stop_sequences, cut_pos, matched)) {
                res.finish_reason = "stop";
                res.matched_stop_sequence = matched;
                return false;
            }
        }
        if (emitted >= max_new) {
            res.finish_reason = "length";
            return false;
        }
        return true;
    };

    const bool use_ngram = cfg_.ngram_draft && engine_.has_spec_verify();
    const bool use_draft_model = (draft_ != nullptr && draft_->is_initialized() && engine_.has_spec_verify());
    uint64_t req_spec_steps = 0;
    uint64_t req_spec_accepted = 0;
    uint64_t req_m1_steps = 0;
    while (emitted < max_new) {
        if (!emit_one(next_tok)) break;

        // Enforce thinking budget cleanly by injecting "\n</think>\n\n"
        if (in_think && think_cap > 0 && think_tokens >= think_cap && !forced_close_think_.empty()) {
            in_think = false;
            res.think_forced = true;
            (void)engine_.decode_step(next_tok, nullptr);
            int32_t last_am = 0;
            for (size_t fi = 0; fi < forced_close_think_.size(); ++fi) {
                const int64_t ft = forced_close_think_[fi];
                res.gen_ids.push_back(ft);
                ++emitted;
                raw_text += tok_.decode_one(ft, false);
                if (on_token && !on_token(ft)) {
                    res.aborted = true;
                    res.finish_reason = "stop";
                    break;
                }
                const bool is_last = (fi + 1 == forced_close_think_.size());
                last_am = engine_.decode_step(ft, (is_last && !greedy) ? h_logits.data() : nullptr);
            }
            if (res.aborted) break;
            next_tok = greedy ? int64_t(last_am)
                              : int64_t(sample_logits(h_logits.data(), V, params.temperature,
                                                      params.top_p, params.top_k, rng_state));
            continue;
        }

        // Lossless speculative decode: try zero-cost 4-gram/3-gram prompt lookup first,
        // then fall back to optional compact GPU GGUF draft model (--draft-model)!
        const int rem_toks = max_new - emitted;
        const int think_headroom = (in_think && think_cap > 0) ? std::max(0, think_cap - think_tokens) : rem_toks;
        const int max_dk = std::min({Qwen4ExpEngine::MAX_SPEC_K, rem_toks - 1, think_headroom - 1});
        int64_t draft_ids[Qwen4ExpEngine::MAX_SPEC_K] = {};
        int dk = (use_ngram && max_dk >= 2) ? engine_.lookup_ngram_draft(next_tok, max_dk, draft_ids) : 0;
        if (dk < 2 && use_draft_model && max_dk >= 1) {
            draft_->sync_history(engine_.history_ids());
            dk = draft_->draft_k_tokens(next_tok, std::min(max_dk, draft_k_), draft_ids);
        }

        if (dk >= 1 && (dk >= 2 || use_draft_model)) {
            if (greedy) {
                const auto vr = engine_.verify_draft_tokens(next_tok, draft_ids, dk);
                if (use_draft_model) draft_->rewind_to(engine_.cur_pos());
                ++req_spec_steps;
                req_spec_accepted += static_cast<uint64_t>(vr.n_accepted);
                total_spec_steps_.fetch_add(1, std::memory_order_relaxed);
                total_spec_accepted_.fetch_add(static_cast<uint64_t>(vr.n_accepted), std::memory_order_relaxed);
                bool done = false;
                for (int i = 0; i < vr.count - 1; ++i) {
                    if (!emit_one(vr.tokens[i])) {
                        done = true;
                        break;
                    }
                }
                if (done) break;
                next_tok = vr.tokens[vr.count - 1];
                continue;
            } else {
                // Exact lossless stochastic verification: sample s_i ~ p_i, accept while s_i == draft_ids[i]
                const int base_pos = engine_.cur_pos();
                engine_.forward_verify_logits(next_tok, draft_ids, dk, h_logits.data(), nullptr);
                int n_acc = 0;
                int64_t out_toks[Qwen4ExpEngine::MAX_SPEC_M] = {};
                while (n_acc < dk) {
                    const int64_t s = sample_logits(h_logits.data() + size_t(n_acc) * size_t(V), V,
                                                    params.temperature, params.top_p, params.top_k, rng_state);
                    out_toks[n_acc] = s;
                    if (s != draft_ids[n_acc]) break;
                    ++n_acc;
                }
                if (n_acc == dk) {
                    out_toks[dk] = sample_logits(h_logits.data() + size_t(dk) * size_t(V), V,
                                                 params.temperature, params.top_p, params.top_k, rng_state);
                }
                engine_.commit_verify_accept(n_acc, dk, base_pos);
                if (use_draft_model) draft_->rewind_to(engine_.cur_pos());
                ++req_spec_steps;
                req_spec_accepted += static_cast<uint64_t>(n_acc);
                total_spec_steps_.fetch_add(1, std::memory_order_relaxed);
                total_spec_accepted_.fetch_add(static_cast<uint64_t>(n_acc), std::memory_order_relaxed);
                bool done = false;
                for (int i = 0; i < n_acc; ++i) {
                    if (!emit_one(out_toks[i])) {
                        done = true;
                        break;
                    }
                }
                if (done) break;
                next_tok = out_toks[n_acc];
                continue;
            }
        }

        // Standard single-token decode step (when no N-gram match)
        int32_t am = engine_.decode_step(next_tok, greedy ? nullptr : h_logits.data());
        ++req_m1_steps;
        next_tok = greedy ? int64_t(am)
                          : int64_t(sample_logits(h_logits.data(), V, params.temperature,
                                                  params.top_p, params.top_k, rng_state));
    }
    const auto td1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.spec_steps = req_spec_steps;
    res.spec_accepted = req_spec_accepted;
    res.m1_steps = req_m1_steps;

    // Record cumulative counters & telemetry
    total_prompt_tokens_.fetch_add(prompt_ids.size());
    total_prefix_hit_tokens_.fetch_add(prefix_hit);
    total_output_tokens_.fetch_add(res.gen_ids.size());
    total_prefill_us_.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0));
    total_decode_us_.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0));
    if (res.gen_ids.size() > 1) {
        total_decode_tokens_.fetch_add(res.gen_ids.size() - 1);
    }
    if (res.aborted) cancelled_.fetch_add(1);
    else             completed_.fetch_add(1);

    LiveTelemetry::RequestRecord rec;
    rec.id = rid;
    rec.ts_ms = LiveTelemetry::now_ms();
    rec.api = is_anthropic ? "anthropic" : "openai";
    rec.in_tokens = prompt_ids.size();
    rec.prefix_hit = prefix_hit;
    rec.out_tokens = res.gen_ids.size();
    rec.prefill_ms = res.prefill_ms;
    rec.decode_ms = res.decode_ms;
    rec.spec_steps = req_spec_steps;
    rec.spec_accepted = req_spec_accepted;
    rec.finish_reason = res.finish_reason;
    rec.stream = is_stream;
    telemetry_.record_history(std::move(rec));

    return res;
}

void Qwen4ExpHttpServer::run() {
    httplib::Server svr;
    svr_ptr_ = &svr;

    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_keep_alive_max_count(128);
    svr.set_payload_max_length(64 * 1024 * 1024);

    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"}
    });
    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) { res.status = 204; });

    auto serve_web_ui = [&](const httplib::Request&, httplib::Response& res) {
        const auto html = web_ui_html();
        res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    };
    svr.Get("/", serve_web_ui);
    svr.Get("/ui", serve_web_ui);
    web_tools::register_web_tool_routes(svr, cfg_.web_fetch_enabled, cfg_.web_search_enabled);

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        nlohmann::json j = {
            {"status", "ok"},
            {"engine", "qwen4exp"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"features", engine_.photon_enabled()
                             ? nlohmann::json::array({"cancel", "think_budget", "moe_3tier_offload", "photon"})
                             : nlohmann::json::array({"cancel", "think_budget", "moe_3tier_offload"})},
            {"model_id", cfg_.model_id},
            {"vram_used_mib", std::round((tot_b - free_b) / 104857.6) / 10.0},
            {"vram_total_mib", std::round(tot_b / 104857.6) / 10.0}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(make_models_response(cfg_.model_id, effective_max_ctx(),
                                             0,
                                             static_cast<int64_t>(std::time(nullptr))).dump(),
                        "application/json");
    });

    svr.Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        const auto ms = engine_.moe_stats();
        const uint64_t tot_lookups = ms.vram_hits + ms.ram_misses + ms.nvme_misses;
        const double hit_rate = (tot_lookups > 0) ? (double(ms.vram_hits) / double(tot_lookups)) : 0.0;

        nlohmann::json j = {
            {"engine", "qwen4exp"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"model_id", cfg_.model_id},
            {"kv_cache", engine_.kv_cache_mode()},
            {"max_batch_slots", 1},
            {"drafter", (draft_ && draft_->is_initialized() && engine_.has_spec_verify())
                            ? (cfg_.ngram_draft ? "draft-model+ngram" : "draft-model")
                            : ((cfg_.ngram_draft && engine_.has_spec_verify()) ? "ngram" : "none")},
            {"photon_enabled", engine_.photon_enabled()},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", busy_.load()},
            {"uptime_s", telemetry_.uptime_seconds()},
            {"vram", {
                {"used_mib", std::round((tot_b - free_b) / 104857.6) / 10.0},
                {"total_mib", std::round(tot_b / 104857.6) / 10.0},
                {"arena_mib", std::round((engine_.arena_capacity_bytes() / 1048576.0) * 10.0) / 10.0},
                {"weights_mib", std::round((engine_.dense_vram_bytes() / 1048576.0) * 10.0) / 10.0}
            }},
            {"moe_cache", {
                {"vram_mib", std::round((ms.vram_bytes / 1048576.0) * 10.0) / 10.0},
                {"ram_mib", std::round((ms.ram_bytes / 1048576.0) * 10.0) / 10.0},
                {"nvme_mib", std::round((ms.nvme_bytes / 1048576.0) * 10.0) / 10.0},
                {"vram_slots", ms.vram_slots},
                {"total_experts", ms.total_experts},
                {"vram_hits", ms.vram_hits},
                {"ram_misses", ms.ram_misses},
                {"nvme_misses", ms.nvme_misses},
                {"vram_hit_rate", std::round(hit_rate * 1000.0) / 1000.0},
                {"dma_gib", std::round((double(ms.dma_bytes) / (1024.0 * 1024.0 * 1024.0)) * 100.0) / 100.0}
            }},
            {"context", {
                {"seq_len", engine_.cur_pos()},
                {"max_context", effective_max_ctx()}
            }},
            {"prefix_ring", [&]() {
                const auto ps = engine_.prefix_cache_stats();
                return nlohmann::json{
                    {"enabled", ps.enabled},
                    {"kv_live", ps.live_slots}, {"kv_slots", ps.max_slots},
                    {"state_live", ps.live_slots}, {"state_slots", ps.max_slots},
                    {"spill_enabled", ps.enabled},
                    {"l3_hits", ps.hits}, {"l3_spills", ps.saves},
                    {"spill_mib", std::round((double(ps.ram_bytes) / (1024.0 * 1024.0)) * 10.0) / 10.0}
                };
            }()},
            {"totals", {
                {"requests", req_count_.load()},
                {"completed", completed_.load()},
                {"errors", err_count_.load()},
                {"cancelled", cancelled_.load()},
                {"prompt_tokens", total_prompt_tokens_.load()},
                {"prefix_hit_tokens", total_prefix_hit_tokens_.load()},
                {"output_tokens", total_output_tokens_.load()},
                {"reasoning_tokens", 0},
                {"prefill_s", total_prefill_us_.load() / 1e6},
                {"decode_s", total_decode_us_.load() / 1e6},
                {"decode_tokens", total_decode_tokens_.load()},
                {"spec_steps", total_spec_steps_.load()},
                {"spec_accepted", total_spec_accepted_.load()}
            }},
            {"active", telemetry_.active_json()},
            {"recent", telemetry_.recent_json()}
        };
        res.set_content(j.dump(), "application/json");
    });

    // =========================================================================
    // POST /v1/chat/completions (OpenAI-Compatible Streaming & Non-Streaming)
    // =========================================================================
    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        const uint64_t rid = ++req_count_;
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", std::string("Invalid JSON: ") + e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        const bool stream = body.value("stream", false);
        const bool include_usage = body.contains("stream_options") && body["stream_options"].is_object() &&
                                   body["stream_options"].value("include_usage", false);
        const nlohmann::json messages = body.value("messages", nlohmann::json::array());
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());

        ToolChoiceSpec tc_spec;
        try {
            tc_spec = parse_tool_choice(body, tools, false);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }
        const nlohmann::json eff_tools = (tc_spec.mode == ToolChoiceMode::None) ? nlohmann::json::array() : tools;

        ChatEncodeOptions copts;
        copts.add_generation_prompt = true;
        if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
            copts.enable_thinking = body["enable_thinking"].get<bool>();
        } else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
                   body["chat_template_kwargs"].contains("enable_thinking") &&
                   body["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
            copts.enable_thinking = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
        }
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            copts.reasoning_effort = body["reasoning_effort"].get<std::string>();
        }

        std::vector<int64_t> prompt_ids;
        try {
            prompt_ids = chat_.render_tokens(messages, eff_tools, copts);
            if (tc_spec.forces_tool()) {
                for (const auto& seg : tc_spec.forced_segments()) {
                    auto extra = tok_.tokenize_segment(seg.text, seg.allow_special);
                    prompt_ids.insert(prompt_ids.end(), extra.begin(), extra.end());
                }
            }
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        if (int(prompt_ids.size()) >= effective_max_ctx() - 2) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "Prompt exceeds max_context"}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        Qwen4ExpGenParams params;
        int req_max = json_int_or(body, "max_completion_tokens",
                                  json_int_or(body, "max_tokens", cfg_.default_max_tokens));
        params.max_tokens = std::clamp(req_max, 1, cfg_.cap_max_tokens);
        params.temperature = json_float_or(body, "temperature", 0.0f);
        params.top_p = json_float_or(body, "top_p", 0.95f);
        params.top_k = json_int_or(body, "top_k", 40);
        params.stop_sequences = parse_stops(body, "stop");

        const std::string norm_eff = Qwen4ChatEncoder::normalize_thinking_controls(copts.enable_thinking, copts.reasoning_effort);
        params.start_in_think = (!tc_spec.forces_tool()) && (norm_eff != "off");

        int req_tb = json_int_or(body, "think_budget", -1);
        if (req_tb <= 0 && cfg_.think_budget_from_effort && !norm_eff.empty()) {
            const int eb = effort_think_budget(norm_eff, params.max_tokens);
            if (eb > 0) req_tb = eb;
        }
        params.think_budget = (req_tb > 0) ? req_tb : cfg_.think_budget;

        uint64_t rng = parse_request_seed(body, rid * 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(std::time(nullptr)));
        const std::string req_id = make_req_id(rid);
        const std::string model_out = body.value("model", cfg_.model_id);
        const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
        const std::string forced_prefix = tc_spec.forced_prefix();
        const bool tools_enabled = eff_tools.is_array() && !eff_tools.empty();

        if (!stream) {
            auto gres = run_generation(rid, prompt_ids, params, rng, nullptr, false, false);
            std::string full_raw = forced_prefix + tok_.decode(gres.gen_ids, /*skip_special=*/false);
            if (!gres.matched_stop_sequence.empty()) {
                size_t p = full_raw.find(gres.matched_stop_sequence);
                if (p != std::string::npos) full_raw.resize(p);
            }

            ThinkSplit ts(params.start_in_think);
            auto [r1, c1] = ts.feed(full_raw);
            auto [r2, c2] = ts.finish();
            std::string reasoning = trim_ascii_ws(r1 + r2);
            std::string content_raw = c1 + c2;

            std::string clean_content;
            nlohmann::json parsed_calls;
            parse_tool_calls_if_enabled(content_raw, clean_content, parsed_calls, eff_tools, "call_" + std::to_string(rid) + "_");

            std::string finish = gres.finish_reason;
            if (parsed_calls.is_array() && !parsed_calls.empty()) finish = "tool_calls";

            nlohmann::json msg = {{"role", "assistant"}};
            if (!clean_content.empty() || !parsed_calls.is_array() || parsed_calls.empty()) {
                msg["content"] = clean_content;
            } else {
                msg["content"] = nullptr;
            }
            if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
            if (parsed_calls.is_array() && !parsed_calls.empty()) msg["tool_calls"] = parsed_calls;

            const size_t new_prompt = (prompt_ids.size() > gres.prefix_hit) ? (prompt_ids.size() - gres.prefix_hit) : 0;
            const double prompt_tps = (gres.prefill_ms > 0.0 && new_prompt > 0)
                                          ? (double(new_prompt) / (gres.prefill_ms * 1e-3))
                                          : 0.0;
            const double tps = (gres.decode_ms > 0.0 && gres.gen_ids.size() > 1)
                                   ? (double(gres.gen_ids.size() - 1) / (gres.decode_ms * 1e-3))
                                   : 0.0;
            const double avg_acc = (gres.spec_steps > 0)
                                       ? (double(gres.spec_accepted) / double(gres.spec_steps))
                                       : 0.0;
            nlohmann::json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", created_ts},
                {"model", model_out},
                {"choices", {{
                    {"index", 0},
                    {"message", std::move(msg)},
                    {"finish_reason", finish}
                }}},
                {"usage", make_openai_usage(prompt_ids.size(), int(gres.gen_ids.size()), int(gres.prefix_hit))},
                {"timings", {
                    {"prompt_ms", gres.prefill_ms},
                    {"prompt_per_second", prompt_tps},
                    {"decode_ms", gres.decode_ms},
                    {"predicted_ms", gres.decode_ms},
                    {"tokens_per_second", tps},
                    {"predicted_per_second", tps},
                    {"spec_steps", gres.spec_steps},
                    {"m1_steps", gres.m1_steps},
                    {"avg_accepted", avg_acc}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE
        res.set_chunked_content_provider(
            "text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) mutable -> bool {
                auto send_chunk = [&](const nlohmann::json& delta, const nlohmann::json& finish_reason,
                                      const nlohmann::json* usage = nullptr) -> bool {
                    nlohmann::json j = {
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created_ts},
                        {"model", model_out},
                        {"choices", {{
                            {"index", 0},
                            {"delta", delta},
                            {"finish_reason", finish_reason}
                        }}}
                    };
                    if (usage) j["usage"] = *usage;
                    std::string line = "data: " + j.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };

                if (!send_chunk(nlohmann::json{{"role", "assistant"}}, nullptr)) {
                    sink.done();
                    return false;
                }

                ThinkSplit ts(params.start_in_think);
                ToolCallStreamParser tc_parser(eff_tools, "call_" + std::to_string(rid) + "_", tools_enabled, 0);
                bool any_tool = false;
                auto emit_content = [&](const std::string& s) {
                    if (!s.empty()) (void)send_chunk(nlohmann::json{{"content", s}}, nullptr);
                };
                auto emit_tool = [&](const nlohmann::json& tc) {
                    any_tool = true;
                    (void)send_chunk(nlohmann::json{{"tool_calls", nlohmann::json::array({tc})}}, nullptr);
                };

                if (!forced_prefix.empty()) {
                    auto [rd, cd] = ts.feed(forced_prefix);
                    if (!rd.empty()) (void)send_chunk(nlohmann::json{{"reasoning_content", rd}}, nullptr);
                    if (!cd.empty()) tc_parser.feed(cd, emit_content, emit_tool);
                }

                auto gres = run_generation(
                    rid, prompt_ids, params, rng,
                    [&](int64_t tok_id) -> bool {
                        if (!sink.is_writable()) return false;
                        const std::string piece = tok_.decode_one(tok_id, /*skip_special=*/false);
                        auto [rd, cd] = ts.feed(piece);
                        if (!rd.empty() && !send_chunk(nlohmann::json{{"reasoning_content", rd}}, nullptr)) return false;
                        if (!cd.empty()) tc_parser.feed(cd, emit_content, emit_tool);
                        return sink.is_writable();
                    },
                    false, true);

                auto [rf, cf] = ts.finish();
                if (!rf.empty()) (void)send_chunk(nlohmann::json{{"reasoning_content", rf}}, nullptr);
                if (!cf.empty()) tc_parser.feed(cf, emit_content, emit_tool);
                tc_parser.finish(emit_content, emit_tool);

                const std::string finish = any_tool ? "tool_calls" : gres.finish_reason;
                (void)send_chunk(nlohmann::json::object(), finish);
                if (include_usage) {
                    nlohmann::json usage = make_openai_usage(prompt_ids.size(), int(gres.gen_ids.size()), int(gres.prefix_hit));
                    nlohmann::json uj = {
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created_ts},
                        {"model", model_out},
                        {"choices", nlohmann::json::array()},
                        {"usage", usage}
                    };
                    std::string uline = "data: " + uj.dump() + "\n\n";
                    (void)sink.write(uline.data(), uline.size());
                }
                const std::string done = "data: [DONE]\n\n";
                (void)sink.write(done.data(), done.size());
                sink.done();
                return false;
            });
    });

    // =========================================================================
    // POST /v1/messages (Anthropic Messages API Streaming & Non-Streaming)
    // =========================================================================
    svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        const uint64_t rid = ++req_count_;
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}.dump(), "application/json");
            return;
        }

        nlohmann::json o_msgs, o_tools;
        convert_anthropic_to_openai(body, o_msgs, o_tools);
        preserve_anthropic_tool_input_order(req.body, o_msgs);

        ToolChoiceSpec tc_spec;
        try {
            tc_spec = parse_tool_choice(body, o_tools, true);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}.dump(), "application/json");
            return;
        }
        const nlohmann::json eff_tools = (tc_spec.mode == ToolChoiceMode::None) ? nlohmann::json::array() : o_tools;

        ChatEncodeOptions copts = parse_anthropic_think_opts(body);
        std::vector<int64_t> prompt_ids;
        try {
            prompt_ids = chat_.render_tokens(o_msgs, eff_tools, copts);
            if (tc_spec.forces_tool()) {
                for (const auto& seg : tc_spec.forced_segments()) {
                    auto extra = tok_.tokenize_segment(seg.text, seg.allow_special);
                    prompt_ids.insert(prompt_ids.end(), extra.begin(), extra.end());
                }
            }
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}.dump(), "application/json");
            return;
        }

        const bool stream = body.value("stream", false);
        Qwen4ExpGenParams params;
        params.max_tokens = std::clamp(json_int_or(body, "max_tokens", cfg_.default_max_tokens), 1, cfg_.cap_max_tokens);
        params.temperature = json_float_or(body, "temperature", 0.0f);
        params.top_p = json_float_or(body, "top_p", 0.95f);
        params.top_k = json_int_or(body, "top_k", 40);
        params.stop_sequences = parse_stops(body, "stop_sequences");

        const std::string norm_eff = Qwen4ChatEncoder::normalize_thinking_controls(copts.enable_thinking, copts.reasoning_effort);
        params.start_in_think = (!tc_spec.forces_tool()) && (norm_eff != "off");
        params.think_budget = resolve_anthropic_think_budget(body, cfg_.think_budget);

        uint64_t rng = parse_request_seed(body, rid * 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(std::time(nullptr)));
        const std::string msg_id = make_anthropic_msg_id(rid);
        const std::string model_out = body.value("model", cfg_.model_id);
        const std::string forced_prefix = tc_spec.forced_prefix();
        const bool tools_enabled = eff_tools.is_array() && !eff_tools.empty();

        if (!stream) {
            auto gres = run_generation(rid, prompt_ids, params, rng, nullptr, true, false);
            std::string full_raw = forced_prefix + tok_.decode(gres.gen_ids, false);
            if (!gres.matched_stop_sequence.empty()) {
                size_t p = full_raw.find(gres.matched_stop_sequence);
                if (p != std::string::npos) full_raw.resize(p);
            }

            ThinkSplit ts(params.start_in_think);
            auto [r1, c1] = ts.feed(full_raw);
            auto [r2, c2] = ts.finish();
            std::string reasoning = trim_ascii_ws(r1 + r2);
            std::string clean_content;
            nlohmann::json parsed_calls;
            parse_tool_calls_if_enabled(c1 + c2, clean_content, parsed_calls, eff_tools, "toolu_" + std::to_string(rid) + "_");

            nlohmann::json blocks = nlohmann::json::array();
            if (!reasoning.empty()) blocks.push_back({{"type", "thinking"}, {"thinking", reasoning}});
            if (!clean_content.empty()) blocks.push_back({{"type", "text"}, {"text", clean_content}});
            bool has_tools = false;
            if (parsed_calls.is_array()) {
                for (const auto& tc : parsed_calls) {
                    has_tools = true;
                    nlohmann::json inp = nlohmann::json::object();
                    if (tc.contains("function") && tc["function"].contains("arguments")) {
                        try { inp = nlohmann::json::parse(tc["function"]["arguments"].get<std::string>()); } catch (...) {}
                    }
                    blocks.push_back({
                        {"type", "tool_use"},
                        {"id", tc.value("id", "toolu_1")},
                        {"name", tc["function"].value("name", "")},
                        {"input", inp}
                    });
                }
            }
            std::string stop_reason = has_tools ? "tool_use"
                                                : (gres.finish_reason == "length" ? "max_tokens" : "end_turn");
            nlohmann::json resp = {
                {"id", msg_id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model_out},
                {"content", blocks},
                {"stop_reason", stop_reason},
                {"stop_sequence", gres.matched_stop_sequence.empty() ? nlohmann::json(nullptr) : nlohmann::json(gres.matched_stop_sequence)},
                {"usage", {
                    {"input_tokens", prompt_ids.size()},
                    {"output_tokens", gres.gen_ids.size()},
                    {"cache_read_input_tokens", gres.prefix_hit}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Anthropic Streaming SSE
        res.set_chunked_content_provider(
            "text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) mutable -> bool {
                auto send_ev = [&](const char* ev, const nlohmann::json& data) -> bool {
                    std::string s = std::string("event: ") + ev + "\ndata: " + data.dump() + "\n\n";
                    return sink.write(s.data(), s.size());
                };

                if (!send_ev("message_start", {
                    {"type", "message_start"},
                    {"message", {
                        {"id", msg_id}, {"type", "message"}, {"role", "assistant"},
                        {"model", model_out}, {"content", nlohmann::json::array()},
                        {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                        {"usage", {{"input_tokens", prompt_ids.size()}, {"output_tokens", 0}, {"cache_read_input_tokens", 0}}}
                    }}
                })) {
                    sink.done();
                    return false;
                }

                int block_idx = 0;
                int open_type = 0; // 0=none, 1=thinking, 2=text
                auto close_open = [&]() {
                    if (open_type != 0) {
                        (void)send_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx++}});
                        open_type = 0;
                    }
                };
                auto emit_thinking = [&](const std::string& s) {
                    if (s.empty()) return;
                    if (open_type != 1) {
                        close_open();
                        (void)send_ev("content_block_start", {
                            {"type", "content_block_start"}, {"index", block_idx},
                            {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                        });
                        open_type = 1;
                    }
                    (void)send_ev("content_block_delta", {
                        {"type", "content_block_delta"}, {"index", block_idx},
                        {"delta", {{"type", "thinking_delta"}, {"thinking", s}}}
                    });
                };
                auto emit_text = [&](const std::string& s) {
                    if (s.empty()) return;
                    if (open_type != 2) {
                        close_open();
                        (void)send_ev("content_block_start", {
                            {"type", "content_block_start"}, {"index", block_idx},
                            {"content_block", {{"type", "text"}, {"text", ""}}}
                        });
                        open_type = 2;
                    }
                    (void)send_ev("content_block_delta", {
                        {"type", "content_block_delta"}, {"index", block_idx},
                        {"delta", {{"type", "text_delta"}, {"text", s}}}
                    });
                };
                bool any_tool = false;
                auto emit_tool = [&](const nlohmann::json& tc) {
                    any_tool = true;
                    close_open();
                    const int idx = block_idx++;
                    const std::string args = tc["function"].value("arguments", "{}");
                    (void)send_ev("content_block_start", {
                        {"type", "content_block_start"}, {"index", idx},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", tc.value("id", "toolu_1")},
                            {"name", tc["function"].value("name", "")},
                            {"input", nlohmann::json::object()}
                        }}
                    });
                    (void)send_ev("content_block_delta", {
                        {"type", "content_block_delta"}, {"index", idx},
                        {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}
                    });
                    (void)send_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", idx}});
                };

                ThinkSplit ts(params.start_in_think);
                ToolCallStreamParser tc_parser(eff_tools, "toolu_" + std::to_string(rid) + "_", tools_enabled, 0);
                if (!forced_prefix.empty()) {
                    auto [rd, cd] = ts.feed(forced_prefix);
                    emit_thinking(rd);
                    if (!cd.empty()) tc_parser.feed(cd, emit_text, emit_tool);
                }

                auto gres = run_generation(
                    rid, prompt_ids, params, rng,
                    [&](int64_t tok_id) -> bool {
                        if (!sink.is_writable()) return false;
                        const std::string piece = tok_.decode_one(tok_id, false);
                        auto [rd, cd] = ts.feed(piece);
                        emit_thinking(rd);
                        if (!cd.empty()) tc_parser.feed(cd, emit_text, emit_tool);
                        return sink.is_writable();
                    },
                    true, true);

                auto [rf, cf] = ts.finish();
                emit_thinking(rf);
                if (!cf.empty()) tc_parser.feed(cf, emit_text, emit_tool);
                tc_parser.finish(emit_text, emit_tool);
                close_open();

                const std::string stop_reason = any_tool ? "tool_use"
                                                         : (gres.finish_reason == "length" ? "max_tokens" : "end_turn");
                (void)send_ev("message_delta", {
                    {"type", "message_delta"},
                    {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                    {"usage", {{"output_tokens", gres.gen_ids.size()}}}
                });
                (void)send_ev("message_stop", {{"type", "message_stop"}});
                sink.done();
                return false;
            });
    });

    std::printf("[Qwen4ExpServer] Listening on http://%s:%d (model=%s, max_ctx=%d)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str(), effective_max_ctx());
    std::fflush(stdout);
    svr.listen(cfg_.host, cfg_.port);
    svr_ptr_ = nullptr;
}

} // namespace qwen4exp
} // namespace hf
