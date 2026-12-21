#pragma once

#include "constrained_grammar.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_engine.hpp"
#include "prefix_telemetry.hpp"
#include "server_helpers.hpp"
#include "tekken_tokenizer.hpp"
#include "web_ui.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {

// ============================================================================
// 1. Anthropic cache_control: ephemeral & Usage Helpers (Pi, Claude Code, Cline, OpenCode)
// ============================================================================

struct AnthropicCacheControlInfo {
    bool has_any = false;
    bool top_level_marked = false;
    bool system_marked = false;
    bool tools_marked = false;
    std::vector<int> message_indices; // indices into rendered OpenAI-style messages array
};

inline AnthropicCacheControlInfo extract_anthropic_cache_control(
    const nlohmann::json& body,
    const std::vector<int>& converted_msg_breaks = {})
{
    AnthropicCacheControlInfo info;
    if (!body.is_object()) return info;

    if (block_wants_cache(body)) {
        info.top_level_marked = true;
        info.has_any = true;
    }

    if (body.contains("system")) {
        const auto& sys = body["system"];
        if (sys.is_array()) {
            for (const auto& blk : sys) {
                if (block_wants_cache(blk)) {
                    info.system_marked = true;
                    info.has_any = true;
                    break;
                }
            }
        }
    }

    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            if (block_wants_cache(t)) {
                info.tools_marked = true;
                info.has_any = true;
                break;
            }
            if (t.is_object() && t.contains("function") && block_wants_cache(t["function"])) {
                info.tools_marked = true;
                info.has_any = true;
                break;
            }
        }
    }

    info.message_indices = converted_msg_breaks;
    if (converted_msg_breaks.empty() && body.contains("messages") && body["messages"].is_array()) {
        // Also support OpenAI-style messages where clients (e.g. Pi / Cline) attach cache_control
        // to message objects or content array blocks.
        int idx = 0;
        for (const auto& m : body["messages"]) {
            bool marked = block_wants_cache(m);
            if (!marked && m.is_object() && m.contains("content") && m["content"].is_array()) {
                for (const auto& blk : m["content"]) {
                    if (block_wants_cache(blk)) {
                        marked = true;
                        break;
                    }
                }
            }
            if (marked) {
                info.message_indices.push_back(idx);
                if (m.is_object() && m.value("role", "") == "system") {
                    info.system_marked = true;
                }
            }
            ++idx;
        }
    }
    if (!info.message_indices.empty()) {
        std::sort(info.message_indices.begin(), info.message_indices.end());
        info.message_indices.erase(
            std::unique(info.message_indices.begin(), info.message_indices.end()),
            info.message_indices.end());
        info.has_any = true;
    }
    return info;
}

inline std::vector<int> resolve_cache_control_offsets(
    const AnthropicCacheControlInfo& info,
    const std::vector<int>& msg_end_tokens,
    int tools_end_token,
    int prompt_tokens)
{
    std::vector<int> offsets;
    if (!info.has_any || prompt_tokens <= 0) return offsets;

    for (int mi : info.message_indices) {
        if (mi >= 0 && mi < static_cast<int>(msg_end_tokens.size())) {
            const int off = std::min(msg_end_tokens[static_cast<size_t>(mi)], prompt_tokens);
            if (off > 0) offsets.push_back(off);
        }
    }
    if (info.tools_marked && tools_end_token > 0) {
        offsets.push_back(std::min(tools_end_token, prompt_tokens));
    }
    if (info.top_level_marked) {
        offsets.push_back(prompt_tokens);
    }
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
    return offsets;
}

struct AnthropicUsage {
    size_t input_tokens = 0;
    size_t cache_creation_input_tokens = 0;
    size_t cache_read_input_tokens = 0;
    size_t output_tokens = 0;

    nlohmann::json to_json() const {
        return {
            {"input_tokens", input_tokens},
            {"cache_creation_input_tokens", cache_creation_input_tokens},
            {"cache_read_input_tokens", cache_read_input_tokens},
            {"output_tokens", output_tokens}
        };
    }
};

// Official Anthropic Messages API usage breakdown:
//   prompt_tokens == input_tokens + cache_creation_input_tokens + cache_read_input_tokens
//   - cache_read_input_tokens     = prefix_hit_tokens (restored from PrefixRing / live KV)
//   - cache_creation_input_tokens = newly prefilled tokens up to the furthest cache_control
//                                   breakpoint (when cache_control is active & prefix cache enabled)
//   - input_tokens                = remaining uncached prompt tokens
inline AnthropicUsage compute_anthropic_usage(
    size_t prompt_tokens,
    size_t prefix_hit_tokens,
    size_t output_tokens,
    bool has_cache_control,
    size_t max_cache_breakpoint_tokens,
    bool prefix_cache_enabled) noexcept
{
    AnthropicUsage u;
    u.output_tokens = output_tokens;
    const size_t read_toks = std::min(prefix_hit_tokens, prompt_tokens);
    u.cache_read_input_tokens = read_toks;
    if (has_cache_control && prefix_cache_enabled) {
        const size_t bp = (max_cache_breakpoint_tokens > 0)
            ? std::min(max_cache_breakpoint_tokens, prompt_tokens)
            : prompt_tokens;
        if (bp > read_toks) {
            u.cache_creation_input_tokens = bp - read_toks;
        }
    }
    const size_t accounted = u.cache_read_input_tokens + u.cache_creation_input_tokens;
    u.input_tokens = (prompt_tokens > accounted) ? (prompt_tokens - accounted) : 0;
    return u;
}

// ============================================================================
// 2. Interactive 3-Level Priority Queue + /api/warm Format Detection
// ============================================================================

enum class RequestPriority : int {
    High       = 0, // "high" | "interactive" | "urgent"
    Normal     = 1, // "normal" | "default"
    Background = 2, // "background" | "batch" | "low" | "warm"
};

inline const char* request_priority_name(RequestPriority p) noexcept {
    switch (p) {
        case RequestPriority::High:       return "high";
        case RequestPriority::Normal:     return "normal";
        case RequestPriority::Background: return "background";
    }
    return "normal";
}

inline bool parse_priority_string(std::string s, RequestPriority& out) noexcept {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    s = s.substr(b, e - b);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "high" || s == "interactive" || s == "urgent") {
        out = RequestPriority::High;
        return true;
    }
    if (s == "normal" || s == "default") {
        out = RequestPriority::Normal;
        return true;
    }
    if (s == "background" || s == "batch" || s == "low" || s == "warm") {
        out = RequestPriority::Background;
        return true;
    }
    return false;
}

inline RequestPriority parse_request_priority(
    const std::string& header_value,
    const nlohmann::json& body,
    RequestPriority default_prio = RequestPriority::Normal) noexcept
{
    RequestPriority parsed = default_prio;
    if (!header_value.empty() && parse_priority_string(header_value, parsed)) {
        return parsed;
    }
    if (body.is_object() && body.contains("priority") && body["priority"].is_string()) {
        if (parse_priority_string(body["priority"].get<std::string>(), parsed)) {
            return parsed;
        }
    }
    return default_prio;
}

// Deadlock-free 3-level priority turn gate (High > Normal > Background) with:
//   - strict FIFO ordering within the same priority level,
//   - bounded anti-starvation promotion (after `anti_starvation_limit` consecutive higher-prio
//     grants while a lower-prio waiter is queued, promotes the oldest lower-prio waiter once),
//   - clean cancellation if a queued client disconnects before receiving its slot.
class PriorityTurnGate {
public:
    struct QueueCounts {
        size_t high = 0;
        size_t normal = 0;
        size_t background = 0;
        size_t total() const noexcept { return high + normal + background; }
    };

    class Lease {
    public:
        Lease() = default;
        explicit Lease(PriorityTurnGate* g) noexcept : gate_(g) {}
        ~Lease() { release(); }

        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept : gate_(o.gate_) { o.gate_ = nullptr; }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                release();
                gate_ = o.gate_;
                o.gate_ = nullptr;
            }
            return *this;
        }

        bool acquired() const noexcept { return gate_ != nullptr; }
        explicit operator bool() const noexcept { return acquired(); }

        void release() {
            if (gate_) {
                PriorityTurnGate* g = gate_;
                gate_ = nullptr;
                g->release_slot();
            }
        }

    private:
        PriorityTurnGate* gate_ = nullptr;
    };

    explicit PriorityTurnGate(int anti_starvation_limit = 4) noexcept
        : anti_starvation_limit_(std::max(0, anti_starvation_limit)) {}

    Lease acquire(RequestPriority prio,
                  const std::function<bool()>& cancel_check = nullptr,
                  int poll_ms = 25,
                  bool allow_after_stop = false)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        auto is_cancelled = [&]() -> bool {
            if (!allow_after_stop && stop_requested_) return true;
            return cancel_check && cancel_check();
        };
        if (is_cancelled()) return Lease{};

        if (!occupied_ && waiters_.empty()) {
            occupied_ = true;
            high_streak_ = 0;
            normal_streak_ = 0;
            return Lease(this);
        }

        Waiter w;
        w.seq = ++next_seq_;
        w.prio = prio;
        w.granted = false;
        waiters_.push_back(&w);

        while (!w.granted) {
            if (is_cancelled()) {
                erase_waiter_locked(&w);
                return Lease{};
            }
            if (cancel_check) {
                cv_.wait_for(lk, std::chrono::milliseconds(std::max(1, poll_ms)), [&] {
                    return w.granted || (!allow_after_stop && stop_requested_);
                });
            } else {
                cv_.wait(lk, [&] {
                    return w.granted || (!allow_after_stop && stop_requested_);
                });
            }
        }

        if (is_cancelled()) {
            release_slot_locked();
            return Lease{};
        }
        return Lease(this);
    }

    void notify_stop() {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_requested_ = true;
        cv_.notify_all();
    }

    QueueCounts queue_counts() const {
        std::lock_guard<std::mutex> lk(mtx_);
        QueueCounts c;
        for (const Waiter* w : waiters_) {
            if (w->prio == RequestPriority::High) ++c.high;
            else if (w->prio == RequestPriority::Normal) ++c.normal;
            else ++c.background;
        }
        return c;
    }

private:
    struct Waiter {
        uint64_t seq = 0;
        RequestPriority prio = RequestPriority::Normal;
        bool granted = false;
    };

    void erase_waiter_locked(Waiter* target) {
        auto it = std::find(waiters_.begin(), waiters_.end(), target);
        if (it != waiters_.end()) waiters_.erase(it);
    }

    void release_slot() {
        std::lock_guard<std::mutex> lk(mtx_);
        release_slot_locked();
    }

    void release_slot_locked() {
        if (waiters_.empty()) {
            occupied_ = false;
            high_streak_ = 0;
            normal_streak_ = 0;
            cv_.notify_all();
            return;
        }

        Waiter* best[3] = {nullptr, nullptr, nullptr};
        for (Waiter* w : waiters_) {
            const int idx = static_cast<int>(w->prio);
            if (!best[idx] || w->seq < best[idx]->seq) {
                best[idx] = w;
            }
        }

        Waiter* chosen = nullptr;
        const bool lower_than_high = (best[1] != nullptr || best[2] != nullptr);
        const bool lower_than_normal = (best[2] != nullptr);

        if (best[0] != nullptr) {
            if (anti_starvation_limit_ > 0 && lower_than_high && high_streak_ >= anti_starvation_limit_) {
                chosen = best[1] ? best[1] : best[2];
                high_streak_ = 0;
                if (chosen == best[1]) {
                    normal_streak_ = lower_than_normal ? (normal_streak_ + 1) : 0;
                } else {
                    normal_streak_ = 0;
                }
            } else {
                chosen = best[0];
                high_streak_ = lower_than_high ? (high_streak_ + 1) : 0;
            }
        } else if (best[1] != nullptr) {
            high_streak_ = 0;
            if (anti_starvation_limit_ > 0 && lower_than_normal && normal_streak_ >= anti_starvation_limit_) {
                chosen = best[2];
                normal_streak_ = 0;
            } else {
                chosen = best[1];
                normal_streak_ = lower_than_normal ? (normal_streak_ + 1) : 0;
            }
        } else {
            chosen = best[2];
            high_streak_ = 0;
            normal_streak_ = 0;
        }

        erase_waiter_locked(chosen);
        chosen->granted = true;
        occupied_ = true;
        cv_.notify_all();
    }

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    bool occupied_ = false;
    bool stop_requested_ = false;
    uint64_t next_seq_ = 0;
    int high_streak_ = 0;
    int normal_streak_ = 0;
    int anti_starvation_limit_ = 4;
    std::vector<Waiter*> waiters_;
};

enum class WarmRequestFormat : uint8_t {
    OpenAI    = 0,
    Anthropic = 1,
    RawPrompt = 2,
};

inline WarmRequestFormat detect_warm_request_format(const nlohmann::json& body) {
    if (!body.is_object()) {
        throw std::runtime_error("POST /api/warm expects a JSON object");
    }
    if (body.contains("prompt") && body["prompt"].is_string()) {
        return WarmRequestFormat::RawPrompt;
    }
    if (!body.contains("messages") || !body["messages"].is_array()) {
        throw std::runtime_error("POST /api/warm requires \"messages\" or \"prompt\"");
    }
    if (body.contains("format") && body["format"].is_string()) {
        const std::string fmt = body["format"].get<std::string>();
        if (fmt == "anthropic") return WarmRequestFormat::Anthropic;
        if (fmt == "openai")    return WarmRequestFormat::OpenAI;
    }
    if (body.contains("system")) {
        return WarmRequestFormat::Anthropic;
    }
    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            if (t.is_object() && t.contains("input_schema")) {
                return WarmRequestFormat::Anthropic;
            }
        }
    }
    for (const auto& m : body["messages"]) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        for (const auto& blk : m["content"]) {
            if (!blk.is_object()) continue;
            const std::string bt = blk.value("type", "");
            if (bt == "tool_use" || bt == "tool_result" || bt == "thinking") {
                return WarmRequestFormat::Anthropic;
            }
        }
    }
    return WarmRequestFormat::OpenAI;
}

// ============================================================================
// 3. Reasoning-Aware Constrained Decoding (free in [THINK], active on [/THINK])
// ============================================================================

inline std::shared_ptr<const GrammarVocabIndex> build_tekken_grammar_vocab(const TekkenTokenizer& tok) {
    const int V = tok.vocab_size();
    auto decoded = std::make_shared<std::vector<std::string>>(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        (*decoded)[static_cast<size_t>(i)] = tok.decode_one(i, /*skip_special_tokens=*/false);
    }
    return GrammarVocabIndex::from_decoder(
        V,
        static_cast<int>(tok.eos_token_id()),
        [decoded](int64_t id) -> std::string {
            if (id < 0 || static_cast<size_t>(id) >= decoded->size()) return {};
            return (*decoded)[static_cast<size_t>(id)];
        },
        [&tok](int64_t id) -> bool {
            return tok.is_special_token(id);
        });
}

class ReasoningAwareGrammar {
public:
    enum class Phase : uint8_t {
        Disabled = 0,
        AwaitThinkOrBody = 1,
        InThink = 2,
        Constrained = 3,
        FailedOpen = 4,
    };

    ReasoningAwareGrammar() = default;

    void configure(const ResponseFormatSpec& rf,
                   const std::shared_ptr<const GrammarVocabIndex>& vocab,
                   bool thinking_enabled,
                   int64_t think_open_id = 34,
                   int64_t think_close_id = 35)
    {
        grammar_.reset();
        mask_.clear();
        phase_ = Phase::Disabled;
        think_open_id_ = think_open_id;
        think_close_id_ = think_close_id;
        if (!rf.active() || !vocab || !constrained_grammar_enabled()) return;

        if (rf.kind == ResponseFormatSpec::Kind::JsonObject) {
            grammar_ = ConstrainedGrammar::json_object(vocab);
        } else if (rf.kind == ResponseFormatSpec::Kind::JsonSchema) {
            grammar_ = ConstrainedGrammar::json_schema(vocab, rf.schema);
        } else if (rf.kind == ResponseFormatSpec::Kind::Regex) {
            grammar_ = ConstrainedGrammar::regex(vocab, rf.pattern);
        }
        if (!grammar_) return;

        mask_.assign(static_cast<size_t>(grammar_->mask_words()), 0u);
        phase_ = thinking_enabled ? Phase::AwaitThinkOrBody : Phase::Constrained;
    }

    bool has_grammar() const noexcept { return grammar_ != nullptr; }
    Phase phase() const noexcept { return phase_; }

    // True when the NEXT sampled token must be masked by the grammar.
    // Returns false when Disabled, InThink (100% free thinking!), FailedOpen, or finished.
    bool should_mask() const noexcept {
        if (!grammar_ || grammar_->finished()) return false;
        return phase_ == Phase::Constrained || phase_ == Phase::AwaitThinkOrBody;
    }

    // Observe every emitted token (including forced tokens from ThinkBudget::force_close).
    void observe(int64_t tok_id) {
        if (!grammar_ || phase_ == Phase::Disabled || phase_ == Phase::FailedOpen) return;

        if (phase_ == Phase::AwaitThinkOrBody) {
            if (tok_id == think_open_id_) {
                phase_ = Phase::InThink;
                return;
            }
            phase_ = Phase::Constrained;
            if (!grammar_->accept_token(tok_id)) {
                phase_ = Phase::FailedOpen;
            }
            return;
        }
        if (phase_ == Phase::InThink) {
            if (tok_id == think_close_id_) {
                phase_ = Phase::Constrained;
            }
            return;
        }
        if (phase_ == Phase::Constrained) {
            if (!grammar_->accept_token(tok_id)) {
                phase_ = Phase::FailedOpen;
            }
        }
    }

    // Fill current allowed-token bitmask. When AwaitThinkOrBody, also permits `[THINK]`.
    const uint32_t* current_mask() {
        if (!should_mask()) return nullptr;
        grammar_->fill_mask(mask_.data());
        if (phase_ == Phase::AwaitThinkOrBody &&
            think_open_id_ >= 0 &&
            think_open_id_ < grammar_->vocab().vocab_size) {
            const int tid = static_cast<int>(think_open_id_);
            mask_[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
        }
        return mask_.data();
    }

    // Preview the body grammar mask directly (used when ThinkBudget::force_close evaluates
    // [/THINK] immediately before emitting the forced tokens into observe()).
    const uint32_t* body_mask_preview() {
        if (!grammar_ || grammar_->finished() || phase_ == Phase::FailedOpen) return nullptr;
        grammar_->fill_mask(mask_.data());
        return mask_.data();
    }

    // Check deterministic single-token forced fast-path (only in Constrained phase).
    bool try_forced_token(const uint32_t* m, int64_t& out_tok) const {
        if (phase_ != Phase::Constrained || !grammar_ || !m) return false;
        return grammar_->forced_token_of(m, out_tok) == 1;
    }

    const ConstrainedGrammar* grammar() const noexcept { return grammar_.get(); }

private:
    ConstrainedGrammar::Ptr grammar_;
    std::vector<uint32_t> mask_;
    Phase phase_ = Phase::Disabled;
    int64_t think_open_id_ = 34;
    int64_t think_close_id_ = 35;
};

// ============================================================================
// 4. Opt-In NoWait Hesitation-Suppression + [/THINK] Prior-Ramp (Default OFF)
// ============================================================================

inline const std::vector<std::string>& default_nowait_hesitation_strings() {
    static const std::vector<std::string> kStrings = {
        "Wait", " Wait",
        "Actually", " Actually",
        "Hmm", " Hmm",
        "Alternatively", " Alternatively"
    };
    return kStrings;
}

inline std::vector<int32_t> resolve_nowait_token_ids(const TekkenTokenizer& tok) {
    std::vector<int32_t> ids;
    const int V = tok.vocab_size();
    const auto& targets = default_nowait_hesitation_strings();
    for (const std::string& w : targets) {
        auto enc = tok.tokenize_segment(w, /*allow_special=*/false);
        if (enc.size() == 1 && enc[0] >= 0 && enc[0] < V && !tok.is_special_token(enc[0])) {
            ids.push_back(static_cast<int32_t>(enc[0]));
        }
    }
    for (int i = 0; i < V; ++i) {
        if (tok.is_special_token(i)) continue;
        const std::string d = tok.decode_one(i, /*skip_special_tokens=*/false);
        if (d.empty() || d.size() > 16) continue;
        if (std::find(targets.begin(), targets.end(), d) != targets.end()) {
            ids.push_back(static_cast<int32_t>(i));
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

struct NoWaitBiasController {
    float nowait_bias = 0.0f;      // > 0: subtract from hesitation tokens during in_think
    float think_close_ramp = 0.0f; // > 0: linear boost on [/THINK] from 50%..100% think budget
    int32_t think_close_id = 35;
    const std::vector<int32_t>* hesitation_ids = nullptr;

    bool configured() const noexcept {
        return (nowait_bias > 0.0f && hesitation_ids && !hesitation_ids->empty()) ||
               (think_close_ramp > 0.0f && think_close_id >= 0);
    }

    float compute_close_boost(bool in_think, int think_used, int think_limit) const noexcept {
        if (!in_think || think_close_ramp <= 0.0f || think_limit <= 0) return 0.0f;
        const float half = 0.5f * static_cast<float>(think_limit);
        const float u = static_cast<float>(think_used);
        if (u <= half) return 0.0f;
        const float denom = std::max(1.0f, static_cast<float>(think_limit) - half);
        const float frac = std::clamp((u - half) / denom, 0.0f, 1.0f);
        return think_close_ramp * frac;
    }

    bool active_now(bool in_think, int think_used, int think_limit) const noexcept {
        if (!in_think) return false;
        if (nowait_bias > 0.0f && hesitation_ids && !hesitation_ids->empty()) return true;
        return compute_close_boost(in_think, think_used, think_limit) > 0.0f;
    }

    void append_active_biases(
        bool in_think,
        int think_used,
        int think_limit,
        int vocab_size,
        int32_t banned_tok,
        std::vector<int32_t>& out_ids,
        std::vector<float>& out_vals) const
    {
        if (!in_think) return;
        if (nowait_bias > 0.0f && hesitation_ids) {
            const float neg = -std::fabs(nowait_bias);
            for (int32_t tid : *hesitation_ids) {
                if (tid >= 0 && tid < vocab_size && tid != banned_tok) {
                    out_ids.push_back(tid);
                    out_vals.push_back(neg);
                }
            }
        }
        const float boost = compute_close_boost(in_think, think_used, think_limit);
        if (boost > 0.0f && think_close_id >= 0 && think_close_id < vocab_size && think_close_id != banned_tok) {
            out_ids.push_back(think_close_id);
            out_vals.push_back(boost);
        }
    }

    void apply_to_host_logits(
        float* logits,
        int vocab_size,
        bool in_think,
        int think_used,
        int think_limit) const noexcept
    {
        if (!logits || !in_think || vocab_size <= 0) return;
        if (nowait_bias > 0.0f && hesitation_ids) {
            const float neg = -std::fabs(nowait_bias);
            for (int32_t tid : *hesitation_ids) {
                if (tid >= 0 && tid < vocab_size) {
                    logits[tid] += neg;
                }
            }
        }
        const float boost = compute_close_boost(in_think, think_used, think_limit);
        if (boost > 0.0f && think_close_id >= 0 && think_close_id < vocab_size) {
            logits[think_close_id] += boost;
        }
    }
};

// ============================================================================
// 5. Opt-In SwiReasoning + SpecReason [/THINK] Early-Exit (Default OFF = 0.0)
// ============================================================================

struct ThinkEarlyExitController {
    float mtp_think_exit_prob = 0.0f; // 0.0 = OFF; (0, 1] triggers on MTP d=0 [/THINK]
    float entropy_think_exit = 0.0f;  // 0.0 = OFF; (0, 2] triggers after N low-uncertainty steps
    int min_think_tokens = 32;        // minimum [THINK] tokens before early-exit can fire
    int entropy_steps = 8;            // consecutive low-uncertainty steps required
    int64_t think_close_id = 35;

    int low_entropy_streak = 0;
    bool triggered_mtp = false;
    bool triggered_entropy = false;

    bool enabled() const noexcept {
        return mtp_think_exit_prob > 0.0f || entropy_think_exit > 0.0f;
    }

    void reset() noexcept {
        low_entropy_streak = 0;
        triggered_mtp = false;
        triggered_entropy = false;
    }

    bool eligible(bool in_think, int think_used) const noexcept {
        return enabled() && in_think && think_used >= std::max(0, min_think_tokens);
    }

    // SpecReason-style probe: if MTP d=0 draft head predicts [/THINK] with
    // probability >= mtp_think_exit_prob after min_think_tokens, trigger exit.
    bool check_mtp_draft(bool in_think, int think_used, int64_t d0_tok, float d0_prob) noexcept {
        if (mtp_think_exit_prob <= 0.0f || !in_think || think_used < std::max(0, min_think_tokens)) {
            return false;
        }
        if (d0_tok == think_close_id && d0_prob >= mtp_think_exit_prob && !std::isnan(d0_prob)) {
            triggered_mtp = true;
            return true;
        }
        return false;
    }

    // SwiReasoning-style low-entropy collapse: uncertainty (e.g. 1 - top1_prob or H)
    // stays <= entropy_think_exit for `entropy_steps` consecutive think tokens after min_think_tokens.
    bool observe_uncertainty(bool in_think, int think_used, float uncertainty) noexcept {
        if (entropy_think_exit <= 0.0f) return false;
        if (!in_think || think_used < std::max(0, min_think_tokens) ||
            !(uncertainty >= 0.0f) || std::isnan(uncertainty)) {
            low_entropy_streak = 0;
            return false;
        }
        if (uncertainty <= entropy_think_exit) {
            ++low_entropy_streak;
            if (low_entropy_streak >= std::max(1, entropy_steps)) {
                triggered_entropy = true;
                return true;
            }
        } else {
            low_entropy_streak = 0;
        }
        return false;
    }

    bool observe_top1_prob(bool in_think, int think_used, float top1_prob) noexcept {
        if (!(top1_prob >= 0.0f && top1_prob <= 1.0001f) || std::isnan(top1_prob)) {
            low_entropy_streak = 0;
            return false;
        }
        const float u = std::max(0.0f, 1.0f - std::min(1.0f, top1_prob));
        return observe_uncertainty(in_think, think_used, u);
    }
};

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
    RequestPriority priority = RequestPriority::Normal;
    std::vector<int> cache_breakpoints;
    ResponseFormatSpec response_format;
    float nowait_bias = 0.0f;
    float think_close_ramp = 0.0f;
    float mtp_think_exit_prob = 0.0f;
    float entropy_think_exit = 0.0f;
    int think_exit_min_tokens = 32;
    int entropy_think_exit_steps = 8;
    std::string lora_adapter;
    int lora_phase_override = -1; // -1 = adapter default, 0=all, 1=think, 2=answer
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

struct NemoChonkWarmResult {
    bool ok = false;
    bool aborted = false;
    bool cached = false;
    size_t prompt_tokens = 0;
    size_t prefix_hit_tokens = 0;
    double prefill_ms = 0.0;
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
inline bool resolve_requested_lora_phase(
    const nlohmann::json& body,
    int& out_phase_override,
    std::string& out_err)
{
    out_phase_override = -1;
    out_err.clear();
    if (!body.is_object() || !body.contains("lora_phase")) {
        return true;
    }
    const auto& v = body["lora_phase"];
    if (v.is_null()) {
        return true;
    }
    if (!v.is_string()) {
        out_err = "\"lora_phase\" must be a string (\"all\", \"think\", \"answer\") or null";
        return false;
    }
    const std::string raw = v.get<std::string>();
    if (raw.empty()) {
        return true;
    }
    uint8_t gate = 0u;
    if (!try_parse_lora_phase_gate(raw, gate)) {
        out_err = "Invalid \"lora_phase\" '" + raw + "' (expected \"all\", \"think\", or \"answer\")";
        return false;
    }
    out_phase_override = static_cast<int>(gate);
    return true;
}

inline bool resolve_requested_lora_adapter(
    const nlohmann::json& body,
    const std::string& base_model_id,
    const std::vector<std::string>& loaded_names,
    std::string& out_adapter,
    std::string& out_err)
{
    out_adapter.clear();
    out_err.clear();

    auto is_loaded = [&](const std::string& n) -> bool {
        return std::find(loaded_names.begin(), loaded_names.end(), n) != loaded_names.end();
    };
    auto format_available = [&]() -> std::string {
        std::string s = "loaded: [";
        for (size_t i = 0; i < loaded_names.size(); ++i) {
            if (i > 0) s += ", ";
            s += loaded_names[i];
        }
        s += "]";
        return s;
    };

    // Priority 1: explicit "lora_adapter" field
    if (body.is_object() && body.contains("lora_adapter")) {
        const auto& v = body["lora_adapter"];
        if (v.is_null()) {
            return true;
        }
        if (!v.is_string()) {
            out_err = "\"lora_adapter\" must be a string or null";
            return false;
        }
        const std::string req = v.get<std::string>();
        if (req.empty()) {
            return true;
        }
        if (!is_loaded(req)) {
            out_err = "Unknown lora_adapter '" + req + "' (" + format_available() + ")";
            return false;
        }
        out_adapter = req;
        return true;
    }

    // Priority 2: "model" field (<base>:<adapter>, <anything>:<adapter>, or exact <adapter>)
    if (body.is_object() && body.contains("model") && body["model"].is_string()) {
        const std::string req_model = body["model"].get<std::string>();
        if (req_model.empty() || req_model == base_model_id) {
            return true;
        }
        if (is_loaded(req_model)) {
            out_adapter = req_model;
            return true;
        }
        const size_t colon = req_model.rfind(':');
        if (colon != std::string::npos) {
            const std::string suffix = req_model.substr(colon + 1);
            if (!suffix.empty() && is_loaded(suffix)) {
                out_adapter = suffix;
                return true;
            }
            if (!loaded_names.empty()) {
                out_err = "Unknown runtime LoRA adapter '" + suffix + "' in model '" + req_model +
                          "' (" + format_available() + ")";
                return false;
            }
        }
    }
    return true;
}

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
    std::shared_ptr<const GrammarVocabIndex> ensure_grammar_vocab();
    const std::vector<int32_t>& ensure_nowait_tokens();

    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        const NemoChonkGenParams& params,
        const std::vector<int64_t>& gen_ids,
        uint64_t& rng_state,
        int32_t banned_tok = -1,
        const uint32_t* grammar_mask = nullptr) const;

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
        const std::function<bool()>& cancel_check = nullptr,
        const std::function<bool(size_t)>& on_prefill_done = nullptr);

    NemoChonkWarmResult run_prefill_only(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        RequestPriority prio,
        const std::vector<int>& cache_breakpoints,
        const std::function<bool()>& cancel_check = nullptr,
        const std::string& lora_adapter = {},
        int lora_phase_override = -1);

    int effective_max_ctx() const;

    NemoChonkEngine& engine_;
    const TekkenTokenizer& tok_;
    Mistral5ChatEncoder chat_;
    ServerConfig cfg_;
    std::string session_file_;
    int mtp_draft_k_ = 3;
    PriorityTurnGate turn_gate_;

    std::once_flag grammar_vocab_once_;
    std::shared_ptr<const GrammarVocabIndex> grammar_vocab_;
    std::once_flag nowait_tokens_once_;
    std::vector<int32_t> nowait_tokens_;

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
