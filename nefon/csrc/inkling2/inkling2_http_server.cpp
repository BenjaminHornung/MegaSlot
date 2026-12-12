#include "inkling2_http_server.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <httplib.h>
#include <json.hpp>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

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

// Stage-3 Question-Probed Sparse Exact Span Refresh for PHOTON C=4:
// Scores 64-token spans in `middle` [mid_begin .. mid_end) against the query at the end of `tail`
// using IDF-weighted unigram + bigram overlap, returning up to `max_tokens` exact tokens.
std::vector<int32_t> select_photon_refresh_tokens(
    const std::vector<int32_t>& prompt_ids,
    size_t mid_begin,
    size_t mid_end,
    size_t max_spans,
    size_t max_tokens = 320)
{
    if (max_spans == 0 || mid_end <= mid_begin + 64 || mid_end >= prompt_ids.size()) return {};

    constexpr int32_t kSpecialStart = 200000;
    const size_t tail_len = prompt_ids.size() - mid_end;
    const size_t q_begin = prompt_ids.size() - std::min(tail_len, size_t(160));

    std::unordered_set<int32_t> q_unigrams;
    std::unordered_set<uint64_t> q_bigrams;
    int32_t prev_tok = -1;
    for (size_t i = q_begin; i < prompt_ids.size(); ++i) {
        const int32_t tok = prompt_ids[i];
        if (tok < 0 || tok >= kSpecialStart) {
            prev_tok = -1;
            continue;
        }
        q_unigrams.insert(tok);
        if (prev_tok >= 0) {
            q_bigrams.insert((uint64_t(uint32_t(prev_tok)) << 32) | uint32_t(tok));
        }
        prev_tok = tok;
    }
    if (q_unigrams.empty()) return {};

    constexpr size_t kSpanSize = 64;
    const size_t mid_len = mid_end - mid_begin;
    const size_t num_spans = (mid_len + kSpanSize - 1) / kSpanSize;

    std::unordered_map<int32_t, uint32_t> df;
    df.reserve(q_unigrams.size() * 2);

    std::vector<std::vector<int32_t>> span_uni(num_spans);
    std::vector<std::vector<uint64_t>> span_bi(num_spans);
    std::unordered_set<int32_t> seen_u;
    std::unordered_set<uint64_t> seen_b;

    for (size_t s = 0; s < num_spans; ++s) {
        const size_t sb = mid_begin + s * kSpanSize;
        const size_t se = std::min(mid_end, sb + kSpanSize);
        seen_u.clear();
        seen_b.clear();
        int32_t prev = -1;
        for (size_t i = sb; i < se; ++i) {
            const int32_t tok = prompt_ids[i];
            if (tok < 0 || tok >= kSpecialStart) {
                prev = -1;
                continue;
            }
            if (q_unigrams.count(tok) && seen_u.insert(tok).second) {
                span_uni[s].push_back(tok);
                df[tok] += 1;
            }
            if (prev >= 0) {
                const uint64_t bg = (uint64_t(uint32_t(prev)) << 32) | uint32_t(tok);
                if (q_bigrams.count(bg) && seen_b.insert(bg).second) {
                    span_bi[s].push_back(bg);
                }
            }
            prev = tok;
        }
    }

    auto idf_of = [&](int32_t tok) -> float {
        auto it = df.find(tok);
        if (it == df.end() || it->second == 0 || it->second >= num_spans) return 0.0f;
        return std::log((float(num_spans) + 1.0f) / (float(it->second) + 1.0f));
    };

    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(num_spans);
    for (size_t s = 0; s < num_spans; ++s) {
        if (span_uni[s].empty()) continue;
        float sc = 0.0f;
        for (int32_t tok : span_uni[s]) sc += idf_of(tok);
        for (uint64_t bg : span_bi[s]) {
            const int32_t a = int32_t(uint32_t(bg >> 32));
            const int32_t b = int32_t(uint32_t(bg & 0xFFFFFFFFu));
            sc += 2.0f * (idf_of(a) + idf_of(b));
        }
        if (sc > 1.5f) scored.emplace_back(sc, s);
    }
    if (scored.empty()) return {};

    const size_t take = std::min(max_spans, scored.size());
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<std::pair<size_t, size_t>> intervals;
    intervals.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        const size_t s = scored[i].second;
        const size_t sb = mid_begin + s * kSpanSize;
        const size_t se = std::min(mid_end, sb + kSpanSize);
        const size_t eb = (sb >= mid_begin + 16) ? (sb - 16) : mid_begin;
        const size_t ee = std::min(mid_end, se + 16);
        intervals.emplace_back(eb, ee);
    }
    std::sort(intervals.begin(), intervals.end());

    std::vector<int32_t> out;
    out.reserve(max_tokens);
    size_t cur_b = intervals[0].first;
    size_t cur_e = intervals[0].second;
    auto flush_iv = [&](size_t b, size_t e) {
        for (size_t i = b; i < e && out.size() < max_tokens; ++i) {
            out.push_back(prompt_ids[i]);
        }
    };
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_e) {
            cur_e = std::max(cur_e, intervals[i].second);
        } else {
            flush_iv(cur_b, cur_e);
            cur_b = intervals[i].first;
            cur_e = intervals[i].second;
        }
    }
    flush_iv(cur_b, cur_e);
    return out;
}

// Prompt-lookup N-gram drafter: searches `history` backwards for the longest match (n=4,3,2)
// ending with the current suffix, and proposes up to `max_draft` continuation tokens.
int draft_ngram_tokens(
    const std::vector<int32_t>& history,
    int max_draft,
    int32_t* out_draft)
{
    const int n_hist = int(history.size());
    if (n_hist < 3 || max_draft <= 0) return 0;
    for (int ng = 4; ng >= 3; --ng) {
        if (n_hist < ng + 1) continue;
        // Search from most recent occurrence backwards (capped to last 4096 tokens for speed)
        const int start_i = std::max(0, n_hist - 4096);
        for (int i = n_hist - ng - 1; i >= start_i; --i) {
            bool match = true;
            for (int j = 0; j < ng; ++j) {
                if (history[size_t(i + j)] != history[size_t(n_hist - ng + j)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                int avail = std::min(max_draft, n_hist - (i + ng));
                for (int k = 0; k < avail; ++k) {
                    out_draft[k] = history[size_t(i + ng + k)];
                }
                return avail;
            }
        }
    }
    return 0;
}

// Choose adaptive draft length n_draft in {0, 2..max_d} maximizing E[tokens] / verify_cost(1 + n_draft).
int choose_adaptive_draft_len(const float conf[7], int max_d, bool is_igpu) {
    if (max_d < 2) return 0;
    const int limit = std::min(7, max_d);
    const float slope = is_igpu ? 0.28f : 0.08f;
    float best_rate = 1.0f; // T=1 baseline (1.0 token / 1.0 cost)
    int best_n = 0;
    float cum_p = 1.0f;
    float exp_tok = 1.0f;
    for (int d = 0; d < limit; ++d) {
        cum_p *= std::max(0.0f, std::min(1.0f, conf[d]));
        exp_tok += cum_p;
        if (d + 1 >= 2) {
            const float cost = 1.0f + slope * float(d + 1);
            const float rate = exp_tok / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_n = d + 1;
            }
        }
    }
    return best_n;
}

} // namespace

Inkling2HttpServer::Inkling2HttpServer(
    Inkling2Engine& engine,
    const Inkling2Tokenizer& tokenizer,
    const ServerConfig& cfg,
    DSparkDrafter* dspark,
    DFlash2Drafter* dflash2,
    bool is_igpu)
    : engine_(engine), tok_(tokenizer), cfg_(cfg), dspark_(dspark), dflash2_(dflash2), is_igpu_(is_igpu) {}

void Inkling2HttpServer::stop() {
    if (svr_ptr_) {
        static_cast<httplib::Server*>(svr_ptr_)->stop();
    }
}

size_t Inkling2HttpServer::prefill_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids,
    const std::string& prompt_text,
    float* logits_out)
{
    const bool allow_cache = (std::getenv("NEFON_NO_PREFIX_CACHE") == nullptr);
    const bool use_photon  = (std::getenv("NEFON_INK2_PHOTON") != nullptr);
    size_t photon_thresh = 4096;
    if (const char* th_env = std::getenv("NEFON_INK2_PHOTON_THRESHOLD")) {
        int v = std::atoi(th_env);
        if (v >= 1024) photon_thresh = size_t(v);
    }
    size_t photon_refresh_spans = 4;
    if (const char* rs_env = std::getenv("NEFON_INK2_PHOTON_REFRESH_SPANS")) {
        int v = std::atoi(rs_env);
        photon_refresh_spans = (v <= 0) ? 0 : size_t(std::min(v, 16));
    }
    constexpr size_t kExactTail = 512;
    const size_t N = prompt_ids.size();

    auto run_suffix = [&](size_t start_idx) {
        const size_t rem = N - start_idx;
        if (use_photon && rem >= photon_thresh && rem > kExactTail + 256) {
            const size_t raw_mid = rem - kExactTail;
            const size_t mid_len = raw_mid & ~size_t(3);
            const size_t tail_start = start_idx + mid_len;
            engine_.forward_photon_middle(prompt_ids.data() + start_idx, int(mid_len));
            if (photon_refresh_spans > 0) {
                auto refresh_toks = select_photon_refresh_tokens(
                    prompt_ids, start_idx, tail_start, photon_refresh_spans);
                if (!refresh_toks.empty()) {
                    engine_.forward(refresh_toks.data(), int(refresh_toks.size()), nullptr);
                }
            }
            engine_.forward(prompt_ids.data() + tail_start, int(N - tail_start), logits_out);
        } else {
            engine_.forward(prompt_ids.data() + start_idx, int(rem), logits_out);
        }
    };

    if (allow_cache && N > 1) {
        // 1. Exact multi-turn continuation: prompt_ids strictly extends cached_tokens_
        if (!cached_tokens_.empty() &&
            cached_tokens_.size() == size_t(engine_.seq_len()) &&
            N > cached_tokens_.size() &&
            std::equal(cached_tokens_.begin(), cached_tokens_.end(), prompt_ids.begin()))
        {
            const size_t hit = cached_tokens_.size();
            run_suffix(hit);
            if (!use_photon && N > 64) {
                engine_.save_prefix_snapshot(1);
                snap_tokens_[1] = prompt_ids;
            }
            return hit;
        }

        // 2. Snapshot hit (slot 1 = last prefill, slot 0 = system/tools prefix).
        // Valid iff global KV [0..snap_len-1] is intact (cached_tokens_ also begins with snap_tokens_[s]).
        int best_slot = -1;
        size_t best_len = 0;
        for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
            const auto& st = snap_tokens_[s];
            if (!st.empty() && st.size() > best_len && N > st.size() &&
                cached_tokens_.size() >= st.size() &&
                std::equal(st.begin(), st.end(), cached_tokens_.begin()) &&
                std::equal(st.begin(), st.end(), prompt_ids.begin()))
            {
                best_slot = s;
                best_len = st.size();
            }
        }
        if (best_slot >= 0) {
            engine_.restore_prefix_snapshot(best_slot);
            run_suffix(best_len);
            if (!use_photon && N > 64 && best_slot != 1) {
                engine_.save_prefix_snapshot(1);
                snap_tokens_[1] = prompt_ids;
            }
            return best_len;
        }
    }

    // 3. Cache miss: full reset + optional system/tools boundary snapshot (slot 0)
    engine_.reset_cache();
    if (dspark_) dspark_->reset();
    if (dflash2_) dflash2_->reset();
    cached_tokens_.clear();
    for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) snap_tokens_[s].clear();

    size_t sys_toks = 0;
    if (allow_cache) {
        const size_t user_pos = prompt_text.find("<|message_user|>");
        if (user_pos != std::string::npos && user_pos > 32) {
            auto sys_ids = tok_.encode(prompt_text.substr(0, user_pos), true);
            if (sys_ids.size() >= 32 && sys_ids.size() < N &&
                std::equal(sys_ids.begin(), sys_ids.end(), prompt_ids.begin()))
            {
                sys_toks = sys_ids.size();
            }
        }
    }

    if (use_photon && N >= photon_thresh && N > sys_toks + kExactTail + 256) {
        const size_t prefix_len = (sys_toks > 0) ? sys_toks : 64;
        engine_.forward(prompt_ids.data(), int(prefix_len), nullptr);
        if (sys_toks > 0) {
            engine_.save_prefix_snapshot(0);
            snap_tokens_[0].assign(prompt_ids.begin(), prompt_ids.begin() + sys_toks);
        }
        run_suffix(prefix_len);
        return 0;
    }

    if (sys_toks > 0) {
        engine_.forward(prompt_ids.data(), int(sys_toks), nullptr);
        engine_.save_prefix_snapshot(0);
        snap_tokens_[0].assign(prompt_ids.begin(), prompt_ids.begin() + sys_toks);
        engine_.forward(prompt_ids.data() + sys_toks, int(N - sys_toks), logits_out);
    } else {
        engine_.forward(prompt_ids.data(), int(N), logits_out);
    }
    if (allow_cache && N > 64) {
        engine_.save_prefix_snapshot(1);
        snap_tokens_[1] = prompt_ids;
    }
    return 0;
}

void Inkling2HttpServer::update_cached_tokens(const std::vector<int32_t>& history) {
    const size_t n = std::min(history.size(), size_t(std::max(0, engine_.seq_len())));
    cached_tokens_.assign(history.begin(), history.begin() + n);
}

int32_t Inkling2HttpServer::sample_logits(
    const float* logits,
    int V,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state) const
{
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
        const bool disable_thinking =
            body.contains("enable_thinking") && body["enable_thinking"].is_boolean() &&
            !body["enable_thinking"].get<bool>();
        std::string effort = body.value("reasoning_effort", disable_thinking ? "none" : "high");
        const float temperature = body.value("temperature", 0.0f);
        const float top_p = body.value("top_p", 0.95f);
        const int top_k = body.value("top_k", 40);
        const int max_tokens = std::min(body.value("max_tokens", cfg_.default_max_tokens), cfg_.cap_max_tokens);
        const bool stream = body.value("stream", false);

        std::string prompt = format_inkling2_chat_prompt(messages, tools, effort);
        if (disable_thinking) {
            prompt += "<|message_model|><|content_text|>";
        }
        const std::vector<int32_t> prompt_ids = tok_.encode(prompt, true);

        const uint64_t rid = ++req_count_;
        const std::string req_id = "chatcmpl-inkling2-" + std::to_string(rid);
        uint64_t rng = 0x517CC1B727220A95ULL ^ rid;

        if (!stream) {
            std::lock_guard<std::mutex> lk(gen_mtx_);
            const auto t0 = std::chrono::steady_clock::now();
            const int V = engine_.vocab_size();
            std::vector<float> logits(V);
            const size_t prefix_hit = prefill_with_prefix_cache(prompt_ids, prompt, logits.data());
            const auto t_prefill = std::chrono::steady_clock::now();

            std::vector<int32_t> gen_ids;
            gen_ids.reserve(size_t(max_tokens));
            std::vector<int32_t> history = prompt_ids;
            history.reserve(prompt_ids.size() + size_t(max_tokens));
            std::string finish_reason = "length";

            const bool has_dflash2 = (dflash2_ != nullptr && dflash2_->is_ready());
            const bool has_dspark  = (dspark_ != nullptr && dspark_->is_ready());
            const bool use_spec = (has_dflash2 || has_dspark || cfg_.ngram_draft) && (temperature <= 1e-5f);
            std::vector<float> verify_logits;
            if (use_spec) verify_logits.resize(size_t(Inkling2Engine::MAX_VERIFY_K) * V);
            int spec_steps = 0, spec_accepted_total = 0;

            int32_t pending_tok = sample_logits(logits.data(), V, temperature, top_p, top_k, rng);
            while (int(gen_ids.size()) < max_tokens) {
                if (tok_.is_stop_token(pending_tok)) {
                    finish_reason = "stop";
                    break;
                }
                gen_ids.push_back(pending_tok);
                history.push_back(pending_tok);
                if (int(gen_ids.size()) >= max_tokens) break;

                int32_t draft[Inkling2Engine::MAX_VERIFY_K];
                int n_draft = 0;
                const bool dec_prof = (std::getenv("NEFON_INK2_DEC_PROF") != nullptr && spec_steps < 5);
                const auto td0 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (use_spec) {
                    int max_d = std::min(Inkling2Engine::MAX_VERIFY_K - 1, max_tokens - int(gen_ids.size()));
                    if (has_dflash2 && max_d >= 2) {
                        int32_t d7[7];
                        float c7[7];
                        int nd = dflash2_->draft_block8(pending_tok, engine_.seq_len(), d7, c7);
                        int adapt = choose_adaptive_draft_len(c7, std::min(nd, max_d), is_igpu_);
                        if (adapt >= 2) {
                            n_draft = adapt;
                            for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                        } else if (cfg_.ngram_draft) {
                            n_draft = draft_ngram_tokens(history, max_d, draft + 1);
                        }
                    } else if (has_dspark && max_d >= 2) {
                        int32_t d7[7];
                        int nd = dspark_->draft_block8(pending_tok, engine_.seq_len(), d7);
                        n_draft = std::min(nd, max_d);
                        for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                    } else if (cfg_.ngram_draft) {
                        n_draft = draft_ngram_tokens(history, max_d, draft + 1);
                    }
                }
                const auto td1 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

                if (n_draft >= 2) {
                    // Speculative parallel verification: [pending_tok, draft[1..n_draft]]
                    draft[0] = pending_tok;
                    const int K = 1 + n_draft;
                    engine_.forward_verify(draft, K, verify_logits.data());
                    const auto td2 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

                    int accepted_drafts = 0;
                    int32_t bonus_tok = 0;
                    for (int i = 0; i < K; ++i) {
                        const float* row = verify_logits.data() + (size_t)i * V;
                        int32_t target_tok = sample_logits(row, V, temperature, top_p, top_k, rng);
                        if (i < n_draft && target_tok == draft[i + 1]) {
                            accepted_drafts++;
                        } else {
                            bonus_tok = target_tok;
                            break;
                        }
                        if (i == n_draft) {
                            bonus_tok = target_tok;
                        }
                    }

                    // Commit 1 (pending_tok) + accepted_drafts into KV & conv state
                    engine_.commit_verify(1 + accepted_drafts);
                    const auto td3 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (dec_prof) {
                        double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                        double v_ms = std::chrono::duration<double, std::milli>(td2 - td1).count();
                        double c_ms = std::chrono::duration<double, std::milli>(td3 - td2).count();
                        std::printf("[INK2 DEC_PROF step=%d pos=%d K=%d acc=%d] draft=%.1fms verify=%.1fms commit=%.1fms total=%.1fms\n",
                                    spec_steps, engine_.seq_len(), K, 1 + accepted_drafts, d_ms, v_ms, c_ms, d_ms + v_ms + c_ms);
                        std::fflush(stdout);
                    }
                    spec_steps++;
                    spec_accepted_total += 1 + accepted_drafts;

                    bool hit_stop = false;
                    for (int a = 0; a < accepted_drafts && int(gen_ids.size()) < max_tokens; ++a) {
                        int32_t t = draft[1 + a];
                        if (tok_.is_stop_token(t)) {
                            finish_reason = "stop";
                            hit_stop = true;
                            break;
                        }
                        gen_ids.push_back(t);
                        history.push_back(t);
                    }
                    if (hit_stop) break;
                    pending_tok = bonus_tok;
                } else {
                    engine_.forward(&pending_tok, 1, logits.data());
                    pending_tok = sample_logits(logits.data(), V, temperature, top_p, top_k, rng);
                }
            }
            const auto t_end = std::chrono::steady_clock::now();
            update_cached_tokens(history);
            const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();
            const double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
            const double dec_tps    = (decode_ms > 0.0 && !gen_ids.empty()) ? (1000.0 * double(gen_ids.size()) / decode_ms) : 0.0;
            const double avg_acc    = (spec_steps > 0) ? (double(spec_accepted_total) / double(spec_steps)) : 1.0;

            std::printf("[Inkling2 Req #%llu] in=%zu(hit=%zu) out=%zu | prefill=%.1fms | dec=%.2f tok/s | spec=%d acc=%.2f\n",
                        static_cast<unsigned long long>(rid), prompt_ids.size(), prefix_hit, gen_ids.size(),
                        prefill_ms, dec_tps, spec_steps, avg_acc);

            const std::string raw = tok_.decode(gen_ids, false);
            const auto parsed = parse_inkling2_response(raw);
            if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";

            nlohmann::json msg = {{"role", "assistant"}, {"content", parsed.content}};
            if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = parsed.reasoning_content;
            if (!parsed.tool_calls.empty()) msg["tool_calls"] = parsed.tool_calls;

            const double prefill_tps = (prefill_ms > 0.0) ? (1000.0 * double(prompt_ids.size()) / prefill_ms) : 0.0;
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
                }},
                {"timings", {
                    {"prompt_ms", prefill_ms},
                    {"prompt_per_second", prefill_tps},
                    {"prefix_hit_tokens", prefix_hit},
                    {"predicted_ms", decode_ms},
                    {"predicted_per_second", dec_tps},
                    {"spec_steps", spec_steps},
                    {"m1_steps", 0},
                    {"avg_accepted", avg_acc}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE mode
        res.set_chunked_content_provider("text/event-stream",
            [this, prompt_ids, prompt, max_tokens, temperature, top_p, top_k, req_id, rng](size_t, httplib::DataSink& sink) mutable {
                std::lock_guard<std::mutex> lk(gen_mtx_);
                const int V = engine_.vocab_size();
                std::vector<float> logits(V);
                (void)prefill_with_prefix_cache(prompt_ids, prompt, logits.data());

                auto emit_tok = [&](int32_t tok_id) -> bool {
                    std::string piece = tok_.decode_one(tok_id, true);
                    if (piece.empty()) return true;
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
                    return sink.write(line.data(), line.size());
                };

                std::vector<int32_t> history = prompt_ids;
                history.reserve(prompt_ids.size() + size_t(max_tokens));
                const bool has_dflash2 = (dflash2_ != nullptr && dflash2_->is_ready());
                const bool has_dspark  = (dspark_ != nullptr && dspark_->is_ready());
                const bool use_spec = (has_dflash2 || has_dspark || cfg_.ngram_draft) && (temperature <= 1e-5f);
                std::vector<float> verify_logits;
                if (use_spec) verify_logits.resize(size_t(Inkling2Engine::MAX_VERIFY_K) * V);

                std::string finish_reason = "length";
                int emitted = 0;
                int32_t pending_tok = sample_logits(logits.data(), V, temperature, top_p, top_k, rng);
                while (emitted < max_tokens) {
                    if (tok_.is_stop_token(pending_tok)) {
                        finish_reason = "stop";
                        break;
                    }
                    if (!emit_tok(pending_tok)) return false;
                    history.push_back(pending_tok);
                    ++emitted;
                    if (emitted >= max_tokens) break;

                    int32_t draft[Inkling2Engine::MAX_VERIFY_K];
                    int n_draft = 0;
                    if (use_spec) {
                        int max_d = std::min(Inkling2Engine::MAX_VERIFY_K - 1, max_tokens - emitted);
                        if (has_dflash2 && max_d >= 2) {
                            int32_t d7[7];
                            float c7[7];
                            int nd = dflash2_->draft_block8(pending_tok, engine_.seq_len(), d7, c7);
                            int adapt = choose_adaptive_draft_len(c7, std::min(nd, max_d), is_igpu_);
                            if (adapt >= 2) {
                                n_draft = adapt;
                                for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                            } else if (cfg_.ngram_draft) {
                                n_draft = draft_ngram_tokens(history, max_d, draft + 1);
                            }
                        } else if (has_dspark && max_d >= 2) {
                            int32_t d7[7];
                            int nd = dspark_->draft_block8(pending_tok, engine_.seq_len(), d7);
                            n_draft = std::min(nd, max_d);
                            for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                        } else if (cfg_.ngram_draft) {
                            n_draft = draft_ngram_tokens(history, max_d, draft + 1);
                        }
                    }
                    if (n_draft >= 2) {
                        draft[0] = pending_tok;
                        const int K = 1 + n_draft;
                        engine_.forward_verify(draft, K, verify_logits.data());
                        int accepted_drafts = 0;
                        int32_t bonus_tok = 0;
                        for (int i = 0; i < K; ++i) {
                            const float* row = verify_logits.data() + (size_t)i * V;
                            int32_t target_tok = sample_logits(row, V, temperature, top_p, top_k, rng);
                            if (i < n_draft && target_tok == draft[i + 1]) {
                                accepted_drafts++;
                            } else {
                                bonus_tok = target_tok;
                                break;
                            }
                            if (i == n_draft) bonus_tok = target_tok;
                        }
                        engine_.commit_verify(1 + accepted_drafts);
                        bool hit_stop = false;
                        for (int a = 0; a < accepted_drafts && emitted < max_tokens; ++a) {
                            int32_t t = draft[1 + a];
                            if (tok_.is_stop_token(t)) {
                                finish_reason = "stop";
                                hit_stop = true;
                                break;
                            }
                            if (!emit_tok(t)) return false;
                            history.push_back(t);
                            ++emitted;
                        }
                        if (hit_stop) break;
                        pending_tok = bonus_tok;
                    } else {
                        engine_.forward(&pending_tok, 1, logits.data());
                        pending_tok = sample_logits(logits.data(), V, temperature, top_p, top_k, rng);
                    }
                }
                update_cached_tokens(history);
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
