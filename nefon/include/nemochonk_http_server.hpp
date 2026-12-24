#pragma once

#include "constrained_grammar.hpp"
#include "effort_log.hpp"
#include "evict_planner.hpp"
#include "gpu_telemetry.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_clm_sidecar.hpp"
#include "nemochonk_deltaseam_service.hpp"
#include "nemochonk_engine.hpp"
#include "prefix_telemetry.hpp"
#include "server_helpers.hpp"
#include "session_parking.hpp"
#include "nemochonk_session_scheduler.hpp"
#include "tekken_tokenizer.hpp"
#include "think_budget.hpp"
#include "web_ui.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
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

inline RequestPriority parse_request_priority_headers(
    const std::string& megaslot_header_value,
    const std::string& nefon_header_value,
    const nlohmann::json& body,
    RequestPriority default_prio = RequestPriority::Normal) noexcept
{
    RequestPriority parsed = default_prio;
    if (!megaslot_header_value.empty() && parse_priority_string(megaslot_header_value, parsed)) {
        return parsed;
    }
    if (!nefon_header_value.empty() && parse_priority_string(nefon_header_value, parsed)) {
        return parsed;
    }
    if (body.is_object() && body.contains("priority") && body["priority"].is_string()) {
        if (parse_priority_string(body["priority"].get<std::string>(), parsed)) {
            return parsed;
        }
    }
    return default_prio;
}

struct CachedVramSnapshot {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    size_t used_bytes = 0;
};

inline CachedVramSnapshot decode_cached_vram(size_t free_bytes, size_t total_bytes) noexcept {
    CachedVramSnapshot snap;
    snap.total_bytes = total_bytes;
    snap.free_bytes = (free_bytes <= total_bytes) ? free_bytes : total_bytes;
    snap.used_bytes = (total_bytes >= snap.free_bytes) ? (total_bytes - snap.free_bytes) : 0;
    return snap;
}

struct SseStateKey {
    bool busy = false;
    uint64_t active_turn_seq = 0;
    int phase = 0; // 0=idle, 1=prefill, 2=decode

    bool operator==(const SseStateKey& o) const noexcept {
        return busy == o.busy && active_turn_seq == o.active_turn_seq && phase == o.phase;
    }
    bool operator!=(const SseStateKey& o) const noexcept { return !(*this == o); }
};

// Coalesces high-frequency SSE snapshot notifications to at most 1 frame per `min_interval`
// (default 100 ms / 10 Hz) during steady-state generation, while flushing immediately on
// phase changes, turn start/completion, and idle wakeups after cooldown.
class SseFrameCoalescer {
public:
    using Clock = std::chrono::steady_clock;

    explicit SseFrameCoalescer(std::chrono::milliseconds min_interval = std::chrono::milliseconds(100)) noexcept
        : min_interval_(min_interval) {}

    void mark_emitted(Clock::time_point now, const SseStateKey& state) noexcept {
        has_emitted_ = true;
        pending_dirty_ = false;
        last_emit_ = now;
        last_state_ = state;
    }

    bool should_emit(Clock::time_point now, const SseStateKey& state, bool has_new_version) noexcept {
        if (!has_emitted_) {
            return true;
        }
        if (state != last_state_) {
            return true;
        }
        if (!has_new_version && !pending_dirty_) {
            return false;
        }
        if ((now - last_emit_) >= min_interval_) {
            return true;
        }
        pending_dirty_ = true;
        return false;
    }

    std::chrono::milliseconds next_wait(
        Clock::time_point now,
        std::chrono::milliseconds idle_timeout = std::chrono::milliseconds(250)) const noexcept {
        if (!pending_dirty_ || !has_emitted_) {
            return idle_timeout;
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_emit_);
        if (elapsed >= min_interval_) {
            return std::chrono::milliseconds(1);
        }
        const auto rem = min_interval_ - elapsed;
        return (rem < idle_timeout) ? std::max(std::chrono::milliseconds(1), rem) : idle_timeout;
    }

    bool pending_dirty() const noexcept { return pending_dirty_; }

private:
    std::chrono::milliseconds min_interval_;
    bool has_emitted_ = false;
    bool pending_dirty_ = false;
    Clock::time_point last_emit_{};
    SseStateKey last_state_{};
};

// Deadlock-free 3-level priority turn gate (High > Normal > Background) with:
//   - strict FIFO ordering within the same priority level,
//   - bounded anti-starvation promotion with fair alternation across Normal & Background,
//   - time-based aging so Background waiters aged >= `bg_aging_timeout` are always promoted,
//   - safe preemptible Background generation (entering High/Normal signals the active
//     Background holder's atomic cancel flag; cleared safely on release before return),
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

    explicit PriorityTurnGate(
        int anti_starvation_limit = 4,
        std::chrono::milliseconds bg_aging_timeout = std::chrono::milliseconds(60000)) noexcept
        : anti_starvation_limit_(std::max(0, anti_starvation_limit)),
          bg_aging_timeout_(bg_aging_timeout) {}

    // `preempt_flag` MUST outlive the returned Lease (guaranteed when declared before Lease).
    Lease acquire(RequestPriority prio,
                  const std::function<bool()>& cancel_check = nullptr,
                  int poll_ms = 25,
                  bool allow_after_stop = false,
                  std::atomic<bool>* preempt_flag = nullptr)
    {
        return acquire_impl(prio, cancel_check, /*has_timeout=*/false, 0, poll_ms, allow_after_stop, preempt_flag);
    }

    Lease acquire_for(RequestPriority prio,
                      const std::function<bool()>& cancel_check,
                      int timeout_ms,
                      int poll_ms = 25,
                      bool allow_after_stop = false,
                      std::atomic<bool>* preempt_flag = nullptr)
    {
        return acquire_impl(prio, cancel_check, /*has_timeout=*/true, std::max(0, timeout_ms), poll_ms, allow_after_stop, preempt_flag);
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
    Lease acquire_impl(RequestPriority prio,
                       const std::function<bool()>& cancel_check,
                       bool has_timeout,
                       int timeout_ms,
                       int poll_ms,
                       bool allow_after_stop,
                       std::atomic<bool>* preempt_flag)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        std::unique_lock<std::mutex> lk(mtx_);
        auto is_cancelled = [&]() -> bool {
            if (!allow_after_stop && stop_requested_) return true;
            return cancel_check && cancel_check();
        };
        if (is_cancelled()) return Lease{};

        if (!occupied_ && waiters_.empty()) {
            occupied_ = true;
            holder_prio_ = prio;
            holder_preempt_flag_ = (prio == RequestPriority::Background) ? preempt_flag : nullptr;
            high_streak_ = 0;
            normal_streak_ = 0;
            return Lease(this);
        }

        if (has_timeout && timeout_ms <= 0) {
            return Lease{};
        }

        // Preempt active Background generation cleanly when High or Normal arrives.
        if (occupied_ && prio != RequestPriority::Background &&
            holder_prio_ == RequestPriority::Background && holder_preempt_flag_ != nullptr) {
            holder_preempt_flag_->store(true, std::memory_order_release);
        }

        Waiter w;
        w.seq = ++next_seq_;
        w.prio = prio;
        w.preempt_flag = (prio == RequestPriority::Background) ? preempt_flag : nullptr;
        w.enqueued_at = std::chrono::steady_clock::now();
        w.granted = false;
        waiters_.push_back(&w);

        while (!w.granted) {
            if (is_cancelled()) {
                erase_waiter_locked(&w);
                return Lease{};
            }
            if (has_timeout) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    erase_waiter_locked(&w);
                    return Lease{};
                }
                const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
                const auto wait_dur = cancel_check
                    ? std::min(rem, std::chrono::milliseconds(std::max(1, poll_ms)))
                    : rem;
                const auto capped_wait = (wait_dur.count() <= 0) ? std::chrono::milliseconds(1) : wait_dur;
                cv_.wait_for(lk, capped_wait, [&] {
                    return w.granted || (!allow_after_stop && stop_requested_);
                });
                if (!w.granted && std::chrono::steady_clock::now() >= deadline) {
                    erase_waiter_locked(&w);
                    return Lease{};
                }
            } else if (cancel_check) {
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

    struct Waiter {
        uint64_t seq = 0;
        RequestPriority prio = RequestPriority::Normal;
        std::atomic<bool>* preempt_flag = nullptr;
        std::chrono::steady_clock::time_point enqueued_at{};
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
        // Always clear holder preemption pointer before the previous holder's Lease returns.
        holder_preempt_flag_ = nullptr;

        if (waiters_.empty()) {
            occupied_ = false;
            holder_prio_ = RequestPriority::Normal;
            high_streak_ = 0;
            normal_streak_ = 0;
            last_promoted_bg_ = false;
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
        const auto now = std::chrono::steady_clock::now();
        const bool bg_aged =
            (best[2] != nullptr) &&
            (bg_aging_timeout_.count() > 0) &&
            ((now - best[2]->enqueued_at) >= bg_aging_timeout_);
        const bool lower_than_high = (best[1] != nullptr || best[2] != nullptr);
        const bool lower_than_normal = (best[2] != nullptr);

        if (bg_aged) {
            // Time-based aging guarantees Background never starves under continuous High+Normal traffic.
            chosen = best[2];
            high_streak_ = 0;
            normal_streak_ = 0;
            last_promoted_bg_ = true;
        } else if (best[0] != nullptr) {
            if (anti_starvation_limit_ > 0 && lower_than_high && high_streak_ >= anti_starvation_limit_) {
                if (best[1] != nullptr && best[2] != nullptr) {
                    // Fair alternation across waiting lower tiers (fixes Background starvation!).
                    chosen = last_promoted_bg_ ? best[1] : best[2];
                    last_promoted_bg_ = (chosen == best[2]);
                } else {
                    chosen = best[1] ? best[1] : best[2];
                    last_promoted_bg_ = (chosen == best[2]);
                }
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
                last_promoted_bg_ = true;
            } else {
                chosen = best[1];
                normal_streak_ = lower_than_normal ? (normal_streak_ + 1) : 0;
            }
        } else {
            chosen = best[2];
            high_streak_ = 0;
            normal_streak_ = 0;
            last_promoted_bg_ = true;
        }

        erase_waiter_locked(chosen);
        chosen->granted = true;
        occupied_ = true;
        holder_prio_ = chosen->prio;
        holder_preempt_flag_ = (chosen->prio == RequestPriority::Background) ? chosen->preempt_flag : nullptr;
        cv_.notify_all();
    }

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    bool occupied_ = false;
    bool stop_requested_ = false;
    RequestPriority holder_prio_ = RequestPriority::Normal;
    std::atomic<bool>* holder_preempt_flag_ = nullptr;
    uint64_t next_seq_ = 0;
    int high_streak_ = 0;
    int normal_streak_ = 0;
    bool last_promoted_bg_ = false;
    int anti_starvation_limit_ = 4;
    std::chrono::milliseconds bg_aging_timeout_{60000};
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
// 2b. HTTP Security Helpers (Host rebinding guard, same-origin CORS, API key exemption, pool sizing)
// ============================================================================

inline size_t parse_http_thread_count() {
    const char* v = hf::env::get("NEFON_HTTP_THREADS");
    if (!v || v[0] == '\0') return 32;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || n <= 0) return 32;
    return static_cast<size_t>(std::clamp<long>(n, 1, 256));
}

inline bool is_api_key_exempt_path(std::string_view path) noexcept {
    return path == "/health" || path == "/" || path == "/ui";
}

struct HostOriginPolicy {
    std::vector<std::string> allowed_hosts;   // lowercase hostnames without port (IPv6 bracketed or bare)
    std::vector<std::string> allowed_origins; // lowercase exact origin URLs
    bool wildcard_bind = false;               // true when binding 0.0.0.0, ::, [::], or empty
    bool allow_any_origin = false;            // explicit rollback switch: MEGASLOT_ALLOW_ANY_ORIGIN=1

    static std::string to_lower_trim(std::string_view sv) {
        size_t b = 0;
        while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
        size_t e = sv.size();
        while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
        std::string out(sv.substr(b, e - b));
        for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    static std::vector<std::string> split_csv_lower(const char* raw) {
        std::vector<std::string> out;
        if (!raw || raw[0] == '\0') return out;
        std::string_view sv(raw);
        while (!sv.empty()) {
            const size_t comma = sv.find(',');
            const std::string_view tok = (comma == std::string_view::npos) ? sv : sv.substr(0, comma);
            std::string item = to_lower_trim(tok);
            while (!item.empty() && item.back() == '/') item.pop_back();
            if (!item.empty()) out.push_back(std::move(item));
            if (comma == std::string_view::npos) break;
            sv.remove_prefix(comma + 1);
        }
        return out;
    }

    static bool is_valid_port(std::string_view port) noexcept {
        if (port.empty() || port.size() > 5) return false;
        unsigned long val = 0;
        for (char c : port) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            val = val * 10ul + static_cast<unsigned long>(c - '0');
        }
        return val >= 1ul && val <= 65535ul;
    }

    // Strict parser for HTTP Host / Origin authority (`host` or `host:port`, `[ipv6]` or `[ipv6]:port`).
    static bool parse_authority(std::string_view raw, std::string& out_host_lc, std::string& out_port) {
        out_host_lc.clear();
        out_port.clear();
        std::string s = to_lower_trim(raw);
        if (s.empty() || s.find('/') != std::string::npos ||
            s.find('@') != std::string::npos ||
            s.find('?') != std::string::npos ||
            s.find('#') != std::string::npos ||
            s.find(' ') != std::string::npos ||
            s.find('\t') != std::string::npos) {
            return false;
        }
        if (s.front() == '[') {
            const size_t rb = s.find(']');
            if (rb == std::string::npos) return false;
            out_host_lc = s.substr(0, rb + 1);
            const std::string_view tail = std::string_view(s).substr(rb + 1);
            if (tail.empty()) return true;
            if (tail.front() != ':') return false;
            const std::string_view port = tail.substr(1);
            if (!is_valid_port(port)) return false;
            out_port.assign(port);
            return true;
        }
        const size_t colon = s.find(':');
        if (colon == std::string::npos) {
            out_host_lc = std::move(s);
            return !out_host_lc.empty();
        }
        if (s.find(':', colon + 1) != std::string::npos) {
            // Bare IPv6 (e.g. "::1" when passed as bind_host without brackets); no port allowed.
            out_host_lc = std::move(s);
            return true;
        }
        out_host_lc = s.substr(0, colon);
        const std::string_view port = std::string_view(s).substr(colon + 1);
        if (out_host_lc.empty() || !is_valid_port(port)) return false;
        out_port.assign(port);
        return true;
    }

    static bool is_valid_ipv4(std::string_view s) noexcept {
        int octets = 0;
        size_t i = 0;
        while (i < s.size()) {
            if (octets == 4) return false;
            const size_t dot = s.find('.', i);
            const std::string_view part = (dot == std::string_view::npos) ? s.substr(i) : s.substr(i, dot - i);
            if (part.empty() || part.size() > 3) return false;
            if (part.size() > 1 && part.front() == '0') return false;
            int val = 0;
            for (char c : part) {
                if (!std::isdigit(static_cast<unsigned char>(c))) return false;
                val = val * 10 + (c - '0');
            }
            if (val > 255) return false;
            ++octets;
            if (dot == std::string_view::npos) break;
            i = dot + 1;
            if (i == s.size()) return false; // trailing dot
        }
        return octets == 4;
    }

    static bool is_hex_digit(char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static bool is_valid_ipv6_inner(std::string_view inner) noexcept {
        if (inner.size() < 2) return false;
        // Optional RFC 6874 zone ID (%25<zone> or %<zone>).
        if (const size_t pct = inner.find('%'); pct != std::string_view::npos) {
            std::string_view zone = inner.substr(pct + 1);
            if (zone.size() >= 2 && zone[0] == '2' && zone[1] == '5') zone.remove_prefix(2);
            if (zone.empty()) return false;
            for (char c : zone) {
                const bool ok = std::isalnum(static_cast<unsigned char>(c)) ||
                                c == '-' || c == '.' || c == '_' || c == '~';
                if (!ok) return false;
            }
            inner = inner.substr(0, pct);
            if (inner.size() < 2) return false;
        }
        if (inner.find(':') == std::string_view::npos) return false;

        int groups = 0;
        bool seen_double_colon = false;
        size_t i = 0;
        if (inner[0] == ':') {
            if (inner.size() < 2 || inner[1] != ':') return false;
            seen_double_colon = true;
            i = 2;
            if (i == inner.size()) return true; // "::"
        }
        while (i < inner.size()) {
            const size_t colon = inner.find(':', i);
            const std::string_view tok =
                (colon == std::string_view::npos) ? inner.substr(i) : inner.substr(i, colon - i);
            if (tok.find('.') != std::string_view::npos) {
                // IPv4-mapped suffix must be the final segment and counts as 2 groups.
                if (colon != std::string_view::npos) return false;
                if (!is_valid_ipv4(tok)) return false;
                groups += 2;
                break;
            }
            if (tok.empty() || tok.size() > 4) return false;
            for (char c : tok) {
                if (!is_hex_digit(c)) return false;
            }
            ++groups;
            if (colon == std::string_view::npos) break;
            if (colon + 1 < inner.size() && inner[colon + 1] == ':') {
                if (seen_double_colon) return false;
                seen_double_colon = true;
                i = colon + 2;
                if (i == inner.size()) break;
            } else {
                i = colon + 1;
                if (i == inner.size()) return false; // trailing single colon
            }
        }
        return seen_double_colon ? (groups < 8) : (groups == 8);
    }

    // DNS rebinding requires a hostname; IPv4 / bracketed IPv6 literals are immune.
    static bool is_ip_literal(std::string_view host_lc) noexcept {
        if (host_lc.empty()) return false;
        if (host_lc.front() == '[') {
            if (host_lc.back() != ']' || host_lc.size() < 4) return false;
            return is_valid_ipv6_inner(host_lc.substr(1, host_lc.size() - 2));
        }
        return is_valid_ipv4(host_lc);
    }

    static bool is_loopback_host(std::string_view host_lc) noexcept {
        return host_lc == "127.0.0.1" || host_lc == "localhost" ||
               host_lc == "[::1]" || host_lc == "::1";
    }

    static std::string extract_host_no_port(std::string_view host_hdr) {
        std::string h = to_lower_trim(host_hdr);
        if (h.empty()) return h;
        if (h.front() == '[') {
            const size_t rb = h.find(']');
            if (rb != std::string::npos) return h.substr(0, rb + 1);
            return h;
        }
        const size_t colon = h.find(':');
        if (colon != std::string::npos && h.find(':', colon + 1) == std::string::npos) {
            return h.substr(0, colon);
        }
        return h;
    }

    static bool parse_origin(std::string_view origin_lc,
                             std::string& out_scheme,
                             std::string& out_host,
                             std::string& out_port_norm) {
        out_scheme.clear();
        out_host.clear();
        out_port_norm.clear();
        std::string_view rest;
        std::string_view default_port;
        if (origin_lc.size() >= 7 && origin_lc.substr(0, 7) == "http://") {
            out_scheme = "http";
            default_port = "80";
            rest = origin_lc.substr(7);
        } else if (origin_lc.size() >= 8 && origin_lc.substr(0, 8) == "https://") {
            out_scheme = "https";
            default_port = "443";
            rest = origin_lc.substr(8);
        } else {
            return false;
        }
        std::string port;
        if (!parse_authority(rest, out_host, port)) return false;
        // Reject bare unbracketed IPv6 in Origin.
        if (out_host.front() != '[' && out_host.find(':') != std::string::npos) return false;
        out_port_norm = (port.empty() || port == default_port) ? std::string() : std::move(port);
        return true;
    }

    static bool is_loopback_origin(std::string_view origin_lc) noexcept {
        std::string scheme, host, port;
        if (!parse_origin(origin_lc, scheme, host, port)) return false;
        return host == "127.0.0.1" || host == "localhost" || host == "[::1]";
    }

    static HostOriginPolicy from_env(const std::string& bind_host) {
        HostOriginPolicy p;
        p.allowed_hosts = {"127.0.0.1", "localhost", "[::1]", "::1"};
        const std::string bh = extract_host_no_port(bind_host);
        p.wildcard_bind = bh.empty() || bh == "0.0.0.0" || bh == "::" || bh == "[::]";
        auto add_host = [&](const std::string& host) {
            if (host.empty()) return;
            if (std::find(p.allowed_hosts.begin(), p.allowed_hosts.end(), host) == p.allowed_hosts.end()) {
                p.allowed_hosts.push_back(host);
            }
            // Bare IPv6 address (e.g. "fd00::5") is sent bracketed ("[fd00::5]") by browsers in Host headers.
            if (host.front() != '[' && host.find(':') != std::string::npos) {
                const std::string bracketed = "[" + host + "]";
                if (std::find(p.allowed_hosts.begin(), p.allowed_hosts.end(), bracketed) == p.allowed_hosts.end()) {
                    p.allowed_hosts.push_back(bracketed);
                }
            }
        };
        if (!p.wildcard_bind) {
            add_host(bh);
        }
        for (auto& h : split_csv_lower(hf::env::get("NEFON_ALLOWED_HOSTS"))) {
            add_host(extract_host_no_port(h));
        }
        p.allowed_origins = split_csv_lower(hf::env::get("NEFON_ALLOWED_ORIGINS"));
        if (const char* ao = hf::env::get("NEFON_ALLOW_ANY_ORIGIN"); ao && ao[0] != '\0') {
            const std::string s = to_lower_trim(ao);
            p.allow_any_origin = (s == "1" || s == "true" || s == "on" || s == "yes");
        }
        return p;
    }

    bool host_allowed(std::string_view host_hdr) const {
        if (allow_any_origin) return true;
        if (host_hdr.empty()) return true; // HTTP/1.0 health checks may omit Host
        std::string host, port;
        if (!parse_authority(host_hdr, host, port)) return false;
        if (host.empty()) return false;
        if (is_loopback_host(host)) return true;
        if (wildcard_bind && is_ip_literal(host)) return true;
        return std::find(allowed_hosts.begin(), allowed_hosts.end(), host) != allowed_hosts.end();
    }

    // Returns true if origin is absent (non-browser client) or allowed.
    // Sets `echo_origin` to the exact Origin string to echo in Access-Control-Allow-Origin.
    // When `host_hdr` is non-empty and passes `host_allowed(host_hdr)`, also accepts true
    // same-origin requests whose authority (host + effective port) matches the Host header.
    bool check_origin(std::string_view origin_hdr,
                      std::string_view host_hdr,
                      std::string& echo_origin) const {
        echo_origin.clear();
        if (allow_any_origin) {
            echo_origin = "*";
            return true;
        }
        if (origin_hdr.empty()) {
            return true;
        }
        std::string orig_lc = to_lower_trim(origin_hdr);
        while (!orig_lc.empty() && orig_lc.back() == '/') orig_lc.pop_back();
        if (orig_lc.empty() || orig_lc == "null") return false;
        std::string orig_scheme, orig_host, orig_port_norm;
        const bool parsed_orig = parse_origin(orig_lc, orig_scheme, orig_host, orig_port_norm);
        if (parsed_orig && (orig_host == "127.0.0.1" || orig_host == "localhost" || orig_host == "[::1]")) {
            echo_origin = std::string(origin_hdr);
            return true;
        }
        if (parsed_orig && !host_hdr.empty() && host_allowed(host_hdr)) {
            std::string hdr_host, hdr_port;
            if (parse_authority(host_hdr, hdr_host, hdr_port)) {
                const std::string_view default_port = (orig_scheme == "https") ? "443" : "80";
                const std::string hdr_port_norm =
                    (hdr_port.empty() || hdr_port == default_port) ? std::string() : std::move(hdr_port);
                if (orig_host == hdr_host && orig_port_norm == hdr_port_norm) {
                    echo_origin = std::string(origin_hdr);
                    return true;
                }
            }
        }
        if (std::find(allowed_origins.begin(), allowed_origins.end(), orig_lc) != allowed_origins.end()) {
            echo_origin = std::string(origin_hdr);
            return true;
        }
        return false;
    }

    bool check_origin(std::string_view origin_hdr, std::string& echo_origin) const {
        return check_origin(origin_hdr, std::string_view{}, echo_origin);
    }
};

// Shared pre-routing security handler used directly by BOTH NemoChonkHttpServer::run()
// and test_sprint_a_hardening so tests always exercise the exact production logic.
template <typename ResponseT>
inline void reject_and_close(ResponseT& res, int status, const char* json_body) {
    res.status = status;
    res.set_header("Connection", "close");
    res.set_content(json_body, "application/json");
}

template <typename RequestT, typename ResponseT>
inline bool apply_pre_routing_policy(
    const RequestT& req,
    ResponseT& res,
    const HostOriginPolicy& host_origin_policy,
    const std::string& required_api_key)
{
    const std::string host_hdr = req.has_header("Host") ? req.get_header_value("Host") : std::string();
    if (!host_origin_policy.host_allowed(host_hdr)) {
        reject_and_close(
            res,
            403,
            "{\"error\":{\"message\":\"Forbidden Host header; set MEGASLOT_ALLOWED_HOSTS to allow custom hostnames\",\"type\":\"forbidden\"}}");
        return true;
    }
    const std::string origin_hdr = req.has_header("Origin") ? req.get_header_value("Origin") : std::string();
    std::string echo_origin;
    if (!host_origin_policy.check_origin(origin_hdr, host_hdr, echo_origin)) {
        reject_and_close(
            res,
            403,
            "{\"error\":{\"message\":\"Forbidden Origin; set MEGASLOT_ALLOWED_ORIGINS to allow cross-origin clients\",\"type\":\"forbidden\"}}");
        return true;
    }
    if (!echo_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", echo_origin);
        if (echo_origin != "*") {
            res.set_header("Vary", "Origin");
        }
    }
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    const std::string req_hdrs = req.has_header("Access-Control-Request-Headers")
        ? req.get_header_value("Access-Control-Request-Headers")
        : "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, X-MegaSlot-Priority, X-Nefon-Priority, X-MegaSlot-Client, X-MegaSlot-Workspace, X-MegaSlot-Effort-Switch";
    res.set_header("Access-Control-Allow-Headers", req_hdrs);
    if (req.method == "OPTIONS") {
        res.status = 204;
        if (req.has_header("Content-Length") || req.has_header("Transfer-Encoding")) {
            res.set_header("Connection", "close");
        }
        return true;
    }
    if (!required_api_key.empty() && !is_api_key_exempt_path(req.path)) {
        const std::string got = extract_api_key_headers(
            req.has_header("Authorization") ? req.get_header_value("Authorization") : std::string(),
            req.has_header("x-api-key") ? req.get_header_value("x-api-key") : std::string());
        if (!const_time_str_eq(got, required_api_key)) {
            res.set_header("WWW-Authenticate", "Bearer");
            reject_and_close(
                res,
                401,
                "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}");
            return true;
        }
    }
    return false;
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

// ============================================================================
// 5b. Persistent Thinking / True Continuous Self-Verification (Astra-Style)
// ============================================================================
// Triggered by `reasoning_effort: "persistent"` (or `"infinity"` / `"unlimited"`),
// `"persistent": true`, `"reasoning": {"persistent": true}`, or OpenAI
// Responses-style `"reasoning": {"experimental": {"persistent": {...}}}`.
// Disables artificial thinking brakes (`think_budget = -1`, `nowait_bias = 0`,
// `early_exit = 0`) and runs inside a single continuous `[THINK] ... [/THINK] <answer>`
// generation with:
//   - optional wall-clock deadline (`persistent_timeout_s` / `reasoning.experimental.persistent.deadline`)
//   - optional periodic clock reminder cue (`[Time remaining: Ns]`)
//   - autonomous continuous goal-satisfaction verification (until `[VERIFIED]` / `[GOAL_MET]`
//     emitted AFTER a cue, or `max_checks`, or deadline, or anti-loop)
//   - backwards-compatible fixed `persistent_verify_passes >= 0` override
//   - zero-allocation anti-loop degeneration guard inside `[THINK]`
inline bool is_persistent_effort_string(const std::string& raw) noexcept {
    return raw == "persistent" || raw == "infinity" || raw == "unlimited";
}

inline double parse_duration_seconds(const std::string& raw) noexcept {
    constexpr double kMaxSeconds = 86400.0; // 24h cap
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b >= e) return 0.0;
    if (raw[b] == '-' || raw[b] == '+') return 0.0;

    // Parse unsigned decimal number (digits, optional '.' and fractional digits).
    // Cap accumulator against overflow to inf while preserving precision for ms units.
    constexpr double kAccumCap = kMaxSeconds * 1000.0;
    size_t p = b;
    bool any_digit = false;
    double value = 0.0;
    while (p < e && std::isdigit(static_cast<unsigned char>(raw[p]))) {
        if (value <= kAccumCap) {
            value = value * 10.0 + static_cast<double>(raw[p] - '0');
            if (value > kAccumCap) value = kAccumCap + 1.0;
        }
        any_digit = true;
        ++p;
    }
    if (p < e && raw[p] == '.') {
        ++p;
        double scale = 0.1;
        while (p < e && std::isdigit(static_cast<unsigned char>(raw[p]))) {
            if (value <= kAccumCap) {
                value += static_cast<double>(raw[p] - '0') * scale;
            }
            scale *= 0.1;
            any_digit = true;
            ++p;
        }
    }
    if (!any_digit || !std::isfinite(value) || value <= 0.0) return 0.0;

    // Optional whitespace between number and unit.
    while (p < e && std::isspace(static_cast<unsigned char>(raw[p]))) ++p;
    std::string unit;
    unit.reserve(e - p);
    for (size_t i = p; i < e; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (!std::isalpha(c)) return 0.0;
        unit.push_back(static_cast<char>(std::tolower(c)));
    }

    double mult = 1.0;
    if (unit.empty() || unit == "s" || unit == "sec" || unit == "secs" ||
        unit == "second" || unit == "seconds") {
        mult = 1.0;
    } else if (unit == "ms" || unit == "msec" || unit == "msecs" ||
               unit == "millisecond" || unit == "milliseconds") {
        mult = 0.001;
    } else if (unit == "m" || unit == "min" || unit == "mins" ||
               unit == "minute" || unit == "minutes") {
        mult = 60.0;
    } else if (unit == "h" || unit == "hr" || unit == "hrs" ||
               unit == "hour" || unit == "hours") {
        mult = 3600.0;
    } else if (unit == "d" || unit == "day" || unit == "days") {
        mult = 86400.0;
    } else {
        return 0.0;
    }

    const double secs = value * mult;
    if (!std::isfinite(secs) || secs <= 0.0) return 0.0;
    return std::min(secs, kMaxSeconds);
}

inline double parse_duration_json_seconds(const nlohmann::json& v) noexcept {
    constexpr double kMaxSeconds = 86400.0;
    if (v.is_number()) {
        const double s = v.get<double>();
        if (!std::isfinite(s) || s <= 0.0) return 0.0;
        return std::min(s, kMaxSeconds);
    }
    if (v.is_string()) {
        return parse_duration_seconds(v.get<std::string>());
    }
    return 0.0;
}

inline double extract_persistent_deadline_seconds(const nlohmann::json& body) noexcept {
    if (!body.is_object()) return 0.0;
    if (body.contains("persistent_timeout_s")) {
        return parse_duration_json_seconds(body["persistent_timeout_s"]);
    }
    if (body.contains("max_think_seconds")) {
        return parse_duration_json_seconds(body["max_think_seconds"]);
    }
    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        const auto& r = body["reasoning"];
        if (r.contains("experimental") && r["experimental"].is_object()) {
            const auto& exp = r["experimental"];
            if (exp.contains("persistent") && exp["persistent"].is_object()) {
                const auto& p = exp["persistent"];
                if (p.contains("deadline")) {
                    return parse_duration_json_seconds(p["deadline"]);
                }
            }
        }
    }
    return 0.0;
}

inline double extract_persistent_clock_interval_seconds(const nlohmann::json& body) noexcept {
    if (!body.is_object()) return 0.0;
    if (body.contains("persistent_clock_interval_s")) {
        return parse_duration_json_seconds(body["persistent_clock_interval_s"]);
    }
    return 0.0;
}

inline bool is_persistent_reasoning_request(
    const nlohmann::json& body,
    const std::string& raw_effort) noexcept
{
    if (is_persistent_effort_string(raw_effort)) return true;
    if (!body.is_object()) return false;
    if (body.contains("persistent") && body["persistent"].is_boolean() &&
        body["persistent"].get<bool>()) {
        return true;
    }
    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        const auto& r = body["reasoning"];
        if (r.contains("persistent") && r["persistent"].is_boolean() && r["persistent"].get<bool>()) {
            return true;
        }
        if (r.contains("effort") && r["effort"].is_string() &&
            is_persistent_effort_string(r["effort"].get<std::string>())) {
            return true;
        }
        if (r.contains("experimental") && r["experimental"].is_object()) {
            const auto& exp = r["experimental"];
            if (exp.contains("persistent")) {
                if (exp["persistent"].is_object()) return true;
                if (exp["persistent"].is_boolean() && exp["persistent"].get<bool>()) return true;
            }
        }
    }
    return false;
}

inline const char* default_persistent_verify_cue() noexcept {
    return "\nWait, let me double-check every step, edge case, and calculation before finalizing.\n";
}

inline const char* default_persistent_continuous_cue() noexcept {
    return "\nWait — before finalizing, strictly verify every requirement, edge case, and calculation against the original prompt. If any gap or mistake remains, fix it now and re-verify; ONLY once everything is 100% verified, write [VERIFIED] and close thinking.\n";
}

inline const char* default_persistent_tool_verify_cue() noexcept {
    return "\nWait — before finalizing, strictly verify every number, contradiction, and requirement against all evidence. If any gap, discrepancy, or unverified claim remains, close your reasoning first and call the appropriate tool, or re-check carefully; ONLY once 100% verified emit [VERIFIED] and give the final answer.\n";
}

inline std::string select_persistent_verify_cue(
    bool has_active_tools,
    bool continuous,
    const std::string& custom_cue)
{
    if (!custom_cue.empty()) return custom_cue;
    if (has_active_tools) return std::string(default_persistent_tool_verify_cue());
    return std::string(continuous
        ? default_persistent_continuous_cue()
        : default_persistent_verify_cue());
}

inline bool contains_ascii_ci(const std::string& haystack, const char* needle) noexcept {
    if (!needle || !needle[0]) return false;
    size_t nlen = 0;
    while (needle[nlen] != '\0') ++nlen;
    if (haystack.size() < nlen) return false;
    const size_t limit = haystack.size() - nlen;
    for (size_t i = 0; i <= limit; ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            const unsigned char hc = static_cast<unsigned char>(haystack[i + j]);
            const unsigned char nc = static_cast<unsigned char>(needle[j]);
            if (std::tolower(hc) != std::tolower(nc)) break;
        }
        if (j == nlen) return true;
    }
    return false;
}

// Count non-overlapping ASCII-case-insensitive occurrences of `needle` in `haystack`.
inline int count_ascii_ci_occurrences(const std::string& haystack, const char* needle) noexcept {
    if (!needle || !needle[0]) return 0;
    size_t nlen = 0;
    while (needle[nlen] != '\0') ++nlen;
    if (haystack.size() < nlen) return 0;
    int hits = 0;
    size_t i = 0;
    const size_t limit = haystack.size() - nlen;
    while (i <= limit) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            const unsigned char hc = static_cast<unsigned char>(haystack[i + j]);
            const unsigned char nc = static_cast<unsigned char>(needle[j]);
            if (std::tolower(hc) != std::tolower(nc)) break;
        }
        if (j == nlen) {
            ++hits;
            i += nlen; // non-overlapping
        } else {
            ++i;
        }
    }
    return hits;
}

// B4 negation guard: true when a lowercased word preceding a goal-met marker negates
// it ("not", "yet", "never", "without", "unverified", or an "n't" contraction).
inline bool persistent_marker_word_is_negation(const char* word, size_t wlen) noexcept {
    static constexpr const char* kNegations[] = {
        "not", "yet", "never", "without", "unverified",
    };
    for (const char* n : kNegations) {
        size_t nlen = 0;
        while (n[nlen] != '\0') ++nlen;
        if (nlen != wlen) continue;
        bool eq = true;
        for (size_t i = 0; i < wlen; ++i) {
            if (word[i] != n[i]) { eq = false; break; }
        }
        if (eq) return true;
    }
    return wlen >= 3 && word[wlen - 3] == 'n' && word[wlen - 2] == '\'' && word[wlen - 1] == 't';
}

// B4 (Opus Window #1) + B-3.4b (Opus Window #1 re-audit P2): exact goal-met
// marker rule. A bracketed marker ([VERIFIED] / [GOAL_MET], ASCII
// case-insensitive) counts ONLY when, after right-trimming trailing whitespace
// and repeatedly stripping trailing sentence punctuation ('.', '!', ',', ';',
// ':') and markdown/emphasis wrappers ('*', '_', backtick, '"', '\'', ')')
// interleaved with whitespace, the text ENDS with the marker. This covers both
// accepted shapes: the marker as the last token ("... all verified [VERIFIED]")
// and the marker on a line by itself as the last non-empty line ("...\n[VERIFIED]\n"),
// plus wrapped forms ("**[VERIFIED]**", "`[VERIFIED]`", "\"[VERIFIED]\"").
// B-3.4b: '?' is deliberately NOT stripped — "Is this [VERIFIED]?" asks about
// the marker instead of declaring it, so it must NOT count as goal met. A marker
// embedded mid-sentence with text after it never counts, so restating the
// instructions (both default cues contain "[VERIFIED]" mid-text) or writing
// "I will emit [VERIFIED] later" cannot false-trigger goal_met. Negation guard:
// when one of the up-to-two words preceding the marker on the SAME line and the
// SAME sentence is a negation (see persistent_marker_word_is_negation), the
// marker does not count, so "Not yet [VERIFIED]" is not a goal-met signal;
// B-3.4b: the backward scan stops at sentence boundaries ('.', '!', '?', ';'),
// so "No open issues yet. [VERIFIED]" IS accepted (the negation belongs
// to the previous sentence). B4 (Opus Window #2 P2): ':' is deliberately NOT
// a boundary — "Not yet: [VERIFIED]" keeps the negation in the SAME sentence
// and must NOT count as goal met. (This end-anchored rule subsumes the old 64-char
// tail-window substring check: an end-anchored marker always lies within it.)
inline bool has_persistent_goal_met_marker(const std::string& text) noexcept {
    size_t end = text.size();
    for (;;) {
        while (end > 0 && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
        if (end == 0) return false;
        const char c = text[end - 1];
        if (c == '.' || c == '!' || c == ',' || c == ';' || c == ':' ||
            c == '*' || c == '_' || c == '`' || c == '"' || c == '\'' ||
            c == ')') {
            --end;
            continue;
        }
        break;
    }
    static constexpr const char* kMarkers[] = {"[VERIFIED]", "[GOAL_MET]"};
    for (const char* m : kMarkers) {
        size_t mlen = 0;
        while (m[mlen] != '\0') ++mlen;
        if (end < mlen) continue;
        const size_t mstart = end - mlen;
        bool eq = true;
        for (size_t i = 0; i < mlen; ++i) {
            if (std::tolower(static_cast<unsigned char>(text[mstart + i])) !=
                std::tolower(static_cast<unsigned char>(m[i]))) {
                eq = false;
                break;
            }
        }
        if (!eq) continue;
        // Negation guard: scan back up to 2 words on the same line (never cross
        // '\n') and never across a sentence boundary ('.', '!', '?', ';' — B4:
        // ':' is NOT a boundary, so "Not yet: [VERIFIED]" stays negated),
        // so "No open issues yet. [VERIFIED]" is accepted while
        // "Not yet [VERIFIED]" is still rejected.
        size_t pos = mstart;
        for (int w = 0; w < 2; ++w) {
            bool sentence_boundary = false;
            while (pos > 0 && text[pos - 1] != '\n' &&
                   !std::isalnum(static_cast<unsigned char>(text[pos - 1])) &&
                   text[pos - 1] != '\'') {
                const char c = text[pos - 1];
                // B4 (Opus Window #2 P2): ':' is NOT a sentence boundary here —
                // "Not yet: [VERIFIED]" must keep its negation (same sentence).
                if (c == '.' || c == '!' || c == '?' || c == ';') {
                    sentence_boundary = true;
                    break;
                }
                --pos;
            }
            if (sentence_boundary) break;
            if (pos == 0 || text[pos - 1] == '\n') break;
            size_t wend = pos;
            while (pos > 0 && text[pos - 1] != '\n' &&
                   (std::isalnum(static_cast<unsigned char>(text[pos - 1])) ||
                    text[pos - 1] == '\'')) {
                --pos;
            }
            const size_t wlen = wend - pos;
            if (wlen == 0 || wlen > 15) continue;
            char word[16];
            for (size_t i = 0; i < wlen; ++i) {
                word[i] = static_cast<char>(
                    std::tolower(static_cast<unsigned char>(text[pos + i])));
            }
            if (persistent_marker_word_is_negation(word, wlen)) return false;
        }
        return true;
    }
    return false;
}

// P1 (Opus Packet #8): lenient read of the request's tool_choice — true when the client
// explicitly disabled tools for this round ("none" string or {"type":"none"} object).
// Used ONLY for persistent-verifier cue selection; full validation/throwing still happens
// in parse_tool_choice (server_helpers.hpp), so this never changes tool handling itself.
inline bool tool_choice_json_is_none(const nlohmann::json& body) noexcept
{
    try {
        if (!body.is_object()) return false;
        const auto it = body.find("tool_choice");
        if (it == body.end() || it->is_null()) return false;
        std::string s;
        if (it->is_string()) {
            s = it->get<std::string>();
        } else if (it->is_object()) {
            const auto t = it->find("type");
            if (t == it->end() || !t->is_string()) return false;
            s = t->get<std::string>();
        } else {
            return false;
        }
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s == "none";
    } catch (...) {
        return false;
    }
}

// P1 (Opus Packet #8) + B3 (Opus Window #1): true when one of the last 2 role=="tool"
// messages AFTER the last role=="user" message carries the client's tool-budget
// exhaustion notice ("[STUDIO NOTICE: Tool budget ... further tool calls are disabled").
// The backwards scan stops at the first user message, so a stale notice from an
// earlier turn (before a new user message) is ignored. When set, the persistent
// verifier must NOT keep
// nudging the model to "call the appropriate tool" — that instruction contradicts the
// notice and was the root cause of the 2026-12-23 21:42 CET persist echo-loop (50K chars
// of alternating cue/NOTICE echo persisted into the visible answer). OpenAI-shaped
// messages; content may be a string or an array of content parts. Defensive: never throws.
inline bool messages_indicate_tool_budget_exhausted(const nlohmann::json& body) noexcept
{
    try {
        if (!body.is_object()) return false;
        const auto mit = body.find("messages");
        if (mit == body.end() || !mit->is_array()) return false;
        const auto& msgs = *mit;
        int tool_msgs_seen = 0;
        for (size_t i = msgs.size(); i-- > 0 && tool_msgs_seen < 2;) {
            const auto& m = msgs[i];
            if (!m.is_object()) continue;
            const auto rit = m.find("role");
            if (rit == m.end() || !rit->is_string()) continue;
            const std::string role = rit->get<std::string>();
            // B3: stop at the first role=="user" message — only tool messages after
            // the last user message are considered (stale notices are ignored).
            if (role == "user") break;
            if (role != "tool") continue;
            ++tool_msgs_seen;
            const auto cit = m.find("content");
            if (cit == m.end() || cit->is_null()) continue;
            std::string content;
            if (cit->is_string()) {
                content = cit->get<std::string>();
            } else {
                content = cit->dump();
            }
            if (contains_ascii_ci(content, "[STUDIO NOTICE: Tool budget")) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

// Zero-allocation degenerate loop detection over chronological recent think token IDs.
// Returns true if the trailing `ngram_len`-token sequence contains at least
// `min_distinct` distinct token IDs (ignoring horizontal rules / padding / zeros)
// and occurs >= `min_repeats` non-overlapping times within `tokens[0..count-1]`.
inline bool detect_think_loop(
    const int64_t* tokens,
    int count,
    int ngram_len = 24,
    int min_repeats = 3,
    int min_distinct = 4) noexcept
{
    if (!tokens || count <= 0 || ngram_len <= 0 || min_repeats < 2) return false;
    if (count < ngram_len * min_repeats) return false;
    const int pat_start = count - ngram_len;
    const int64_t* pat = tokens + pat_start;
    if (min_distinct > 1) {
        int distinct = 0;
        for (int i = 0; i < ngram_len; ++i) {
            bool seen = false;
            for (int j = 0; j < i; ++j) {
                if (pat[j] == pat[i]) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                ++distinct;
                if (distinct >= min_distinct) break;
            }
        }
        if (distinct < min_distinct) return false;
    }
    int hits = 1;
    int pos = pat_start - ngram_len;
    while (pos >= 0) {
        bool eq = true;
        for (int j = 0; j < ngram_len; ++j) {
            if (tokens[pos + j] != pat[j]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            ++hits;
            if (hits >= min_repeats) return true;
            pos -= ngram_len;
        } else {
            --pos;
        }
    }
    return false;
}

struct ThinkLoopDetector {
    static constexpr int kWindowCap = 1024;
    static constexpr int kDefaultNGram = 24;
    static constexpr int kDefaultMinRepeats = 3;
    static constexpr int kPromptQuoteMinRepeats = 6;
    static constexpr int kDefaultMinDistinct = 4;
    static constexpr size_t kPromptSeedTailCap = 4096;

    std::array<int64_t, kWindowCap> ring{};
    int head = 0;
    int count = 0;
    std::unordered_set<uint64_t> prompt_ngrams;
    int prompt_ngram_len = 0;

    static uint64_t hash_ngram(const int64_t* toks, int len) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < len; ++i) {
            const uint64_t u = static_cast<uint64_t>(toks[i]);
            for (int shift = 0; shift < 64; shift += 8) {
                h ^= (u >> shift) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        }
        return h;
    }

    void reset() noexcept {
        head = 0;
        count = 0;
        prompt_ngrams.clear();
        prompt_ngram_len = 0;
    }

    void seed_prompt_tokens(
        const int64_t* prompt_toks,
        size_t n,
        int ngram_len = kDefaultNGram)
    {
        prompt_ngrams.clear();
        prompt_ngram_len = 0;
        if (!prompt_toks || ngram_len <= 0 || n < static_cast<size_t>(ngram_len)) {
            return;
        }
        const size_t start = (n > kPromptSeedTailCap) ? (n - kPromptSeedTailCap) : 0;
        const size_t span = n - start;
        if (span < static_cast<size_t>(ngram_len)) {
            return;
        }
        const size_t windows = span - static_cast<size_t>(ngram_len) + 1;
        prompt_ngrams.reserve(windows);
        for (size_t i = 0; i < windows; ++i) {
            prompt_ngrams.insert(hash_ngram(prompt_toks + start + i, ngram_len));
        }
        prompt_ngram_len = ngram_len;
    }

    void push(int64_t tok) noexcept {
        ring[static_cast<size_t>(head)] = tok;
        head = (head + 1) % kWindowCap;
        if (count < kWindowCap) ++count;
    }

    bool is_looping(
        int ngram_len = kDefaultNGram,
        int min_repeats = kDefaultMinRepeats,
        int min_distinct = kDefaultMinDistinct,
        bool apply_prompt_quote_raise = true) const noexcept
    {
        if (count < ngram_len * min_repeats) return false;
        int64_t linear[kWindowCap];
        const int start = (count < kWindowCap) ? 0 : head;
        for (int i = 0; i < count; ++i) {
            linear[i] = ring[static_cast<size_t>((start + i) % kWindowCap)];
        }
        int eff_min_repeats = min_repeats;
        if (apply_prompt_quote_raise && !prompt_ngrams.empty() && ngram_len == prompt_ngram_len && count >= ngram_len) {
            const uint64_t pat_h = hash_ngram(linear + count - ngram_len, ngram_len);
            if (prompt_ngrams.find(pat_h) != prompt_ngrams.end()) {
                eff_min_repeats = std::max(min_repeats * 2, kPromptQuoteMinRepeats);
            }
        }
        return detect_think_loop(linear, count, ngram_len, eff_min_repeats, min_distinct);
    }
};

// Speculative Phase-Barrier: truncate any draft chain (MTP, suffix, hybrid, n-gram, GAAD)
// immediately before its first phase-changing token ([THINK], [/THINK], [EOS], or extra stop).
// Returns safe draft length in [0, draft_k] so phase transitions are evaluated cleanly as the
// single pending token without triggering expensive truncate_to() full-history replays.
template <typename IsStopFn>
inline int apply_speculative_phase_barrier(
    const int32_t* draft_ids,
    int draft_k,
    int64_t think_open_id,
    int64_t think_close_id,
    int64_t eos_id,
    IsStopFn&& is_stop) noexcept
{
    if (!draft_ids || draft_k <= 0) return 0;
    for (int i = 0; i < draft_k; ++i) {
        const int64_t tid = static_cast<int64_t>(draft_ids[i]);
        if ((think_open_id >= 0 && tid == think_open_id) ||
            (think_close_id >= 0 && tid == think_close_id) ||
            (eos_id >= 0 && tid == eos_id) ||
            is_stop(tid)) {
            return i;
        }
    }
    return draft_k;
}

inline int apply_speculative_phase_barrier(
    const int32_t* draft_ids,
    int draft_k,
    int64_t think_open_id,
    int64_t think_close_id,
    int64_t eos_id) noexcept
{
    return apply_speculative_phase_barrier(
        draft_ids, draft_k, think_open_id, think_close_id, eos_id,
        [](int64_t) noexcept { return false; });
}

// B1 (Opus Window #1): known cue/notice fragments whose repeated echo inside the
// visible content text indicates the persistent-verifier echo loop (2026-12-23
// incident: 50K chars of alternating cue / STUDIO NOTICE echo) rather than valid
// structured output. Matched ASCII-case-insensitively against recent content text;
// returns the maximum occurrence count over all fragments.
inline int count_cue_notice_fragment_repeats(const std::string& recent_content_text) noexcept {
    static constexpr const char* kFragments[] = {
        "strictly verify every number",
        "strictly verify every requirement",
        "STUDIO NOTICE: Tool budget",
        "Wait — before finalizing",
        "ONLY once 100% verified emit [VERIFIED]",
    };
    int best = 0;
    for (const char* f : kFragments) {
        const int c = count_ascii_ci_occurrences(recent_content_text, f);
        if (c > best) best = c;
    }
    return best;
}

// B3 (Opus Window #2 P2): Unicode-aware letter detection for the content loop
// guard's lexical-density metric. The old byte scan counted only ASCII a-z/A-Z,
// so paragraph loops in Cyrillic, CJK, Hangul, kana or Latin-1 text never
// reached the 300‰ lexical gate and were never cut. Decodes UTF-8 properly
// (invalid/truncated sequences are skipped and never count as letters) and
// treats these code-point ranges as alphabetic:
//   - ASCII A-Z / a-z
//   - Latin-1 letters U+00C0..U+00D6, U+00D8..U+00F6, U+00F8..U+00FF (excl. x/div)
//   - Latin Extended-A/B U+0100..U+024F
//   - Greek U+0391..U+03A9, U+03B1..U+03C9
//   - Cyrillic U+0400..U+04FF
//   - Armenian U+0531..U+0556, Hebrew U+05D0..U+05EA, Arabic U+0621..U+064A
//   - Hangul Jamo U+1100..U+11FF, Hangul syllables U+AC00..U+D7AF
//   - Hiragana U+3041..U+3096, Katakana U+30A1..U+30FA
//   - CJK Ext-A U+3400..U+4DBF, CJK unified ideographs U+4E00..U+9FFF
inline bool is_unicode_letter_cp(uint32_t cp) noexcept {
    if (cp < 0x80) {
        return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    }
    return (cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) ||
           (cp >= 0x00F8 && cp <= 0x00FF) || (cp >= 0x0100 && cp <= 0x024F) ||
           (cp >= 0x0391 && cp <= 0x03A9) || (cp >= 0x03B1 && cp <= 0x03C9) ||
           (cp >= 0x0400 && cp <= 0x04FF) || (cp >= 0x0531 && cp <= 0x0556) ||
           (cp >= 0x05D0 && cp <= 0x05EA) || (cp >= 0x0621 && cp <= 0x064A) ||
           (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3041 && cp <= 0x3096) ||
           (cp >= 0x30A1 && cp <= 0x30FA) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7AF);
}

// True when the decoded piece contains at least one letter (ASCII or Unicode;
// see is_unicode_letter_cp). UTF-8 is decoded sequence by sequence; malformed
// bytes are skipped and never count as letters (fail-open per byte).
inline bool piece_contains_letter(const std::string& piece) noexcept {
    for (size_t i = 0; i < piece.size();) {
        const unsigned char c = static_cast<unsigned char>(piece[i]);
        if (c < 0x80) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t len = 0;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else { ++i; continue; } // stray continuation byte: not a letter
        if (i + len > piece.size()) break; // truncated sequence at piece end
        bool ok = true;
        for (size_t j = 1; j < len; ++j) {
            const unsigned char cc = static_cast<unsigned char>(piece[i + j]);
            if ((cc & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) { ++i; continue; }
        // Reject overlong forms, surrogates and out-of-range code points.
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) ||
            (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
            (cp >= 0xD800 && cp <= 0xDFFF)) {
            ++i;
            continue;
        }
        if (is_unicode_letter_cp(cp)) return true;
        i += len;
    }
    return false;
}

// B1 (Opus Window #1, Scope 3) + B-3.1a/b/c (Opus Window #1 re-audit P2):
// content-phase anti-loop guard with UNION window-coverage semantics.
// Replaces the old "trailing 24-gram repeated 4x anywhere in the window"
// rule, which cut valid structured output (zero matrices, identical JSON rows,
// Markdown tables, boilerplate test functions) once 1024 content tokens elapsed,
// and the first window-coverage version whose metric took the MAX coverage of a
// SINGLE n-gram (~24/P for repeat period P), which missed longer-period loops
// (P=33 -> 73%, P=100 -> 26%, P=256 -> 9% -> never stopped).
//
// Exact stop rule, evaluated at check points (callers gate the every-kCheckEvery
// content-token cadence):
//  1. Tool-call latch: once a tool-call start marker was observed in the content
//     stream, the guard is suspended for the rest of the generation (never cut
//     inside a tool call). One-way, fail-open latch.
//  2. Warm-up: fewer than kMinTokensWarmup content tokens -> never stop.
//  3. Cue/notice prong: any known cue/notice fragment occurring >= kMinRepeats
//     times in the recent content text stops immediately once the window is
//     saturated (no coverage or streak requirement). The scanned text is the
//     guard's own bounded kCueNoticeTailCap (8 KiB) recent-content tail, fed
//     from every observed piece (B-3.1b: the old 2048-byte caller tail held
//     exactly 4 repeats of Studio's 265-byte STUDIO NOTICE, so one extra
//     sentence per cycle dropped the count below threshold and the echo loop
//     never stopped), plus any caller-passed text (max of both counts).
//  4. Coverage prong (B-3.1a + B-3.1c + B3): stop when the UNION window coverage
//     metric (below) is >= kCoveragePermille AND the window's natural-language
//     lexical density (letter-token ratio, below) is >= kMinLexicalPermille,
//     sustained for kConsecutiveChecks consecutive check points (~2048 tokens);
//     the streak resets whenever a check falls below either threshold. The
//     lexical-density gate exempts digit/punctuation-heavy structured output
//     (zero/identity matrices, JSON rows whose letter ratio stays below 300‰)
//     from the coverage prong while still cutting natural-language paragraph
//     loops of any period <= ~256 tokens. B3 (Opus Window #2 P2): the exemption
//     is NOT absolute — identical JSON rows with alphabetic keys at >= 300‰
//     letter ratio satisfy BOTH thresholds and are cut after the sustained
//     window (documented behavior, pinned by tests). B3 also (a) normalizes
//     ASCII digit runs before n-gram hashing so counter loops with incrementing
//     numbers read as exact repeats, and (b) counts Unicode letters (Cyrillic,
//     CJK, Hangul, kana, Latin-1, ...) toward the lexical density, so
//     non-ASCII paragraph loops are cut too.
//
// Union window coverage metric (deterministic, O(window), zero-allocation):
// over the sliding window of the last kWindowCap content tokens, hash every
// kNGramLen-token n-gram (FNV-1a, ThinkLoopDetector::hash_ngram) of the ring's
// token ids. B3 (Opus Window #2 P2): observe() stores digit-normalized ids —
// any piece containing an ASCII digit is mapped to a placeholder id derived
// from the piece with every maximal digit run collapsed to a single '#'
// (normalized_ring_token), so a counter loop ("Step 1 ... Step 2 ...") reads
// as an exact repeat instead of all-distinct ids; pieces without digits and
// tokens pushed without text keep their raw ids. For each
// distinct n-gram hash occurring >= kMinRepeats times, mark every window token
// position covered by ANY of its occurrence spans; the metric is the fraction
// of window tokens covered by the union over ALL such repeated n-grams, in
// permille of the window size. For a pure period-P loop every position is
// covered whenever P <= ~kWindowCap/kMinRepeats (256 for 1024/4), so periods
// 8..256 all read ~1000‰ (the old single-n-gram max read only ~24/P); the
// coverage collapses for P > ~256, exactly recovering the period range the
// original trailing-n-gram rule caught. The metric never consults prompt
// n-grams, so the old prompt-quote raise bypass (raise=false) is inherent:
// echoed prompt text can never desensitize the guard. (64-bit FNV-1a hash
// collisions are neglected; probability ~1e-19 per pair.)
//
// Lexical density metric: fraction of window tokens whose decoded piece
// contains at least one letter — ASCII a-z/A-Z or a Unicode letter per
// piece_contains_letter (Latin-1, Greek, Cyrillic, Hebrew/Arabic/Armenian,
// kana, CJK, Hangul; B3) — in permille. Fed from the
// same pieces as the token ring (observe()), so it stays aligned with the
// coverage window; tokens pushed without text count as non-alphabetic.
struct PersistentContentLoopGuard {
    static constexpr int kWindowCap = 1024;
    static constexpr int kNGramLen = 24;
    static constexpr int kMinRepeats = 4;
    static constexpr int kMinTokensWarmup = 1024;
    static constexpr int kCheckEvery = 64;
    static constexpr int kCoveragePermille = 990; // 99.0% union coverage
    static constexpr int kConsecutiveChecks = 32; // ~2048 sustained tokens
    // B-3.1c + B3: minimum letter-token ratio for the coverage prong (0.30).
    // Digit/punctuation-heavy structured output (matrices, JSON rows with few
    // alphabetic pieces) sits below; natural language — including Cyrillic,
    // CJK, Hangul and kana text (B3 Unicode letter counting) — sits above.
    // NOT an absolute exemption: identical JSON rows whose alphabetic-key ratio
    // reaches 300‰ satisfy both thresholds and stop after the sustained window.
    static constexpr int kMinLexicalPermille = 300;
    // B-3.1b: bounded recent-content text tail feeding the cue/notice prong.
    static constexpr size_t kCueNoticeTailCap = 8192;
    static constexpr size_t kMaxMarkerLen = 12; // "[TOOL_CALLS]" / "</parameter>"

    std::array<int64_t, kWindowCap> ring{};
    // B-3.1c + B3: per-token flag — the token's decoded piece contains >= 1
    // letter (ASCII or Unicode, see piece_contains_letter; natural-language
    // lexical density source). Kept in lockstep with ring (same head/count).
    std::array<uint8_t, kWindowCap> alpha_ring{};
    int head = 0;
    int count = 0;
    int64_t tokens_seen = 0;
    int coverage_streak = 0;
    bool tool_call_active = false;
    std::string marker_probe;
    // B-3.1b: bounded recent-content text tail (<= kCueNoticeTailCap bytes)
    // feeding the cue/notice fragment prong, appended from observed pieces.
    std::string cue_notice_tail;

    void reset() noexcept {
        head = 0;
        count = 0;
        tokens_seen = 0;
        coverage_streak = 0;
        tool_call_active = false;
        marker_probe.clear();
        alpha_ring.fill(0);
        cue_notice_tail.clear();
    }

    void push(int64_t tok) noexcept {
        ring[static_cast<size_t>(head)] = tok;
        alpha_ring[static_cast<size_t>(head)] = 0;
        head = (head + 1) % kWindowCap;
        if (count < kWindowCap) ++count;
        ++tokens_seen;
    }

    bool warmed_up() const noexcept { return tokens_seen >= kMinTokensWarmup; }

    // One-way latch: suspend the guard for the rest of the generation.
    void note_tool_call_started() noexcept { tool_call_active = true; }

    // Scan one decoded content piece for tool-call start markers. Boundary-safe:
    // the last kMaxMarkerLen-1 chars of earlier content are prepended, so a marker
    // split across two pieces is still seen. Fail-open: any marker latches.
    void observe_piece(const std::string& piece) noexcept {
        if (tool_call_active || piece.empty()) return;
        static constexpr const char* kMarkers[] = {
            "[TOOL_CALLS]", "[ARGS]", "<invoke", "</invoke>",
            "<tool_call", "</tool_call>", "<function=", "</parameter>",
        };
        std::string probe;
        probe.reserve(marker_probe.size() + piece.size());
        probe += marker_probe;
        probe += piece;
        for (const char* m : kMarkers) {
            if (probe.find(m) != std::string::npos) {
                note_tool_call_started();
                marker_probe.clear();
                return;
            }
        }
        if (probe.size() >= kMaxMarkerLen) {
            marker_probe = probe.substr(probe.size() - (kMaxMarkerLen - 1));
        } else {
            marker_probe = probe;
        }
    }

    // B3 (Opus Window #2 P2): digit-run normalization for the coverage metric.
    // A counter loop ("Step 1 ... Step 2 ... Step 3 ...") emits a different
    // token id per counter value, so no kNGramLen-gram ever repeats and union
    // coverage stays ~0 — the loop would never stop. observe() therefore maps
    // any piece containing an ASCII digit to a placeholder token id derived
    // from the piece text with every maximal digit run collapsed to a single
    // '#' (FNV-1a over the normalized bytes): counter values then hash
    // identically (" 1" / " 42" -> " #") while pieces that differ in non-digit
    // bytes still hash differently. Pieces without digits keep their raw token
    // id, so ordinary text is unaffected. Placeholder ids are negative (vocab
    // ids are >= 0) and can never collide with a raw id; two distinct
    // normalized pieces collide with probability ~2^-63 per pair (same order
    // as the accepted 64-bit n-gram hash collision risk). Tokens pushed
    // without text (push()) are never normalized.
    static int64_t normalized_ring_token(int64_t tok, const std::string& piece) noexcept {
        bool has_digit = false;
        for (const unsigned char ch : piece) {
            if (ch >= '0' && ch <= '9') { has_digit = true; break; }
        }
        if (!has_digit) return tok;
        uint64_t h = 14695981039346656037ULL;
        bool in_digit_run = false;
        for (const unsigned char ch : piece) {
            if (ch >= '0' && ch <= '9') {
                if (!in_digit_run) {
                    h ^= static_cast<uint64_t>('#');
                    h *= 1099511628211ULL;
                    in_digit_run = true;
                }
            } else {
                in_digit_run = false;
                h ^= static_cast<uint64_t>(ch);
                h *= 1099511628211ULL;
            }
        }
        return -1 - static_cast<int64_t>(h & 0x7FFFFFFFFFFFFFFFULL);
    }

    // Feeds one decoded content token: pushes the (B3 digit-normalized) token
    // id, records whether its piece contains a letter (lexical density),
    // appends the piece to the bounded cue/notice tail, and scans for
    // tool-call start markers.
    void observe(int64_t tok, const std::string& piece) noexcept {
        push(normalized_ring_token(tok, piece));
        if (!piece.empty()) {
            const size_t slot =
                static_cast<size_t>((head + kWindowCap - 1) % kWindowCap);
            if (piece_contains_letter(piece)) {
                alpha_ring[slot] = 1;
            }
            cue_notice_tail += piece;
            if (cue_notice_tail.size() > kCueNoticeTailCap) {
                cue_notice_tail.erase(0, cue_notice_tail.size() - kCueNoticeTailCap);
            }
        }
        observe_piece(piece);
    }

    // Linearize the ring chronologically into out[0..count-1]; returns count.
    int linearize(int64_t* out) const noexcept {
        const int start = (count < kWindowCap) ? 0 : head;
        for (int i = 0; i < count; ++i) {
            out[i] = ring[static_cast<size_t>((start + i) % kWindowCap)];
        }
        return count;
    }

    // Deterministic UNION window coverage metric in permille [0, 1000] (see
    // struct doc): two passes over the window's n-gram positions. Pass 1 counts
    // occurrences per distinct n-gram hash; pass 2 marks every token position
    // covered by any occurrence span of a hash occurring >= kMinRepeats times.
    // Fixed open-addressing table; 2048 slots > max 1001 distinct n-grams, so
    // probing always terminates. Zero-initialized per call (count == 0 = empty).
    int window_coverage_permille() const noexcept {
        const int W = count;
        if (W < kNGramLen) return 0;
        int64_t linear[kWindowCap];
        linearize(linear);
        const int positions = W - kNGramLen + 1;
        struct Slot {
            uint64_t key;
            int count;
        };
        Slot table[2048] = {};
        for (int i = 0; i < positions; ++i) {
            const uint64_t h = ThinkLoopDetector::hash_ngram(linear + i, kNGramLen);
            size_t slot = static_cast<size_t>(h) & 2047u;
            while (table[slot].count != 0 && table[slot].key != h) {
                slot = (slot + 1) & 2047u;
            }
            if (table[slot].count == 0) {
                table[slot].key = h;
                table[slot].count = 1;
            } else {
                ++table[slot].count;
            }
        }
        uint8_t covered[kWindowCap] = {};
        for (int i = 0; i < positions; ++i) {
            const uint64_t h = ThinkLoopDetector::hash_ngram(linear + i, kNGramLen);
            size_t slot = static_cast<size_t>(h) & 2047u;
            while (table[slot].count != 0 && table[slot].key != h) {
                slot = (slot + 1) & 2047u;
            }
            if (table[slot].count >= kMinRepeats) {
                for (int j = 0; j < kNGramLen; ++j) {
                    covered[i + j] = 1;
                }
            }
        }
        int covered_tokens = 0;
        for (int i = 0; i < W; ++i) {
            covered_tokens += covered[i] != 0 ? 1 : 0;
        }
        return static_cast<int>(
            (static_cast<int64_t>(covered_tokens) * 1000) / W);
    }

    // B-3.1c + B3: natural-language lexical density of the window in permille
    // [0, 1000] — fraction of window tokens whose decoded piece contains at
    // least one letter (ASCII or Unicode, see piece_contains_letter).
    int window_lexical_permille() const noexcept {
        const int W = count;
        if (W <= 0) return 0;
        const int start = (count < kWindowCap) ? 0 : head;
        int alpha = 0;
        for (int i = 0; i < count; ++i) {
            alpha += alpha_ring[static_cast<size_t>((start + i) % kWindowCap)] != 0
                         ? 1
                         : 0;
        }
        return static_cast<int>((static_cast<int64_t>(alpha) * 1000) / W);
    }

    // Check point (callers gate the every-kCheckEvery cadence). Returns true
    // when the guard demands a stop. The cue/notice prong scans the guard's own
    // bounded kCueNoticeTailCap recent-content tail (fed from observed pieces)
    // plus the caller-passed `recent_content_text` (max of both counts; pass an
    // empty string to add nothing). The coverage prong requires BOTH union
    // coverage >= kCoveragePermille AND lexical density >= kMinLexicalPermille,
    // sustained for kConsecutiveChecks consecutive checks.
    bool check(const std::string& recent_content_text) noexcept {
        if (tool_call_active) return false; // never cut inside a tool call
        if (!warmed_up()) return false;
        const int tail_repeats =
            count_cue_notice_fragment_repeats(cue_notice_tail);
        const int passed_repeats =
            count_cue_notice_fragment_repeats(recent_content_text);
        if (std::max(tail_repeats, passed_repeats) >= kMinRepeats) {
            return true; // cue/notice echo: kMinRepeats repeats suffice at saturation
        }
        if (window_coverage_permille() >= kCoveragePermille &&
            window_lexical_permille() >= kMinLexicalPermille) {
            ++coverage_streak;
            return coverage_streak >= kConsecutiveChecks;
        }
        coverage_streak = 0;
        return false;
    }
};

struct PersistentVerifyController {
    static constexpr size_t kThinkTailCap = 2048;
    static constexpr int kDefaultMaxContinuousNudges = 6;
    static constexpr int kDefaultMaxToolNudges = 3;
    static constexpr int kMaxToolNudgesCap = 8;
    static constexpr size_t kSegmentDigestCap = 4;
    static constexpr int kMinInterNudgeTokens = 16;
    static constexpr size_t kMinInterNudgeNonWsBytes = 24;
    static constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
    static constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

    struct SegmentDigest {
        uint64_t text_hash = kFnv1aOffsetBasis;
        uint64_t tok_hash = kFnv1aOffsetBasis;
        size_t non_ws_bytes = 0;
        int tokens = 0;
        bool has_text = false;
    };

    static void fnv1a_byte(uint64_t& h, uint8_t b) noexcept {
        h ^= static_cast<uint64_t>(b);
        h *= kFnv1aPrime;
    }

    static void fnv1a_i64(uint64_t& h, int64_t v) noexcept {
        const uint64_t u = static_cast<uint64_t>(v);
        for (int shift = 0; shift < 64; shift += 8) {
            fnv1a_byte(h, static_cast<uint8_t>((u >> shift) & 0xFFu));
        }
    }

    bool continuous = false;
    bool has_active_tools = false;
    bool disabled_for_turn = false;
    int passes_remaining = 0;
    int passes_used = 0;
    int max_checks = 8;
    int max_continuous_nudges = kDefaultMaxContinuousNudges;
    int max_tool_nudges = kDefaultMaxToolNudges;
    int min_headroom = 256;
    int64_t think_close_id = 35;
    std::vector<int64_t> cue_ids;

    // Wall-clock deadline and periodic reminder (0.0 = disabled)
    double timeout_s = 0.0;
    double clock_interval_s = 0.0;
    double next_clock_reminder_s = 0.0;
    std::chrono::steady_clock::time_point start_time{};
    bool clock_started = false;

    // Model thinking text emitted after the last injected cue
    std::string think_tail;
    size_t since_last_cue_chars = 0;
    bool in_cue_injection = false;

    // O(1) inter-nudge repetition guard (catches arbitrary period lengths)
    std::array<SegmentDigest, kSegmentDigestCap> recent_segment_digests{};
    size_t segment_digest_head = 0;
    size_t segment_digest_count = 0;
    SegmentDigest current_segment{};
    int consecutive_short_or_repeat_nudges = 0;

    // Zero-allocation degenerate loop guard
    bool anti_loop_enabled = false;
    ThinkLoopDetector loop_detector;

    // P1 telemetry: the request carried a client tool-exhaustion signal (Studio
    // "[STUDIO NOTICE: Tool budget" in a latest tool message, or tool_choice=="none"), so
    // the verifier runs with the no-tool cue even when a tool schema is attached.
    bool tools_budget_notice = false;

    // P2 (Opus Packet #8): verbatim cue-echo hard stop. cue_text holds the exact cue string
    // configured for this turn (default or custom). When the model's thinking echoes
    // >= kCueEchoWindow contiguous chars of it without a goal-met marker at the tail, the
    // verifier disarms ("cue_echo") instead of injecting the cue again — injecting into an
    // echoing model is what fed the 2026-12-23 persist echo-loop.
    std::string cue_text;
    static constexpr size_t kCueEchoWindow = 48;

    // P3/B1 (Opus Packet #8 + Opus Window #1) + B3 (Opus Window #2 P2):
    // content-phase degenerate-loop guard (persistent mode only). The
    // think-phase loop_detector never sees answer tokens, so a model that moves
    // the echo loop into the visible content phase previously generated until
    // max_tokens. B1 refined the stop rule to window-coverage semantics (see
    // PersistentContentLoopGuard): structured output below the lexical gate is
    // no longer cut, tool-call streams suspend the guard, and cue/notice echo
    // text still hard-stops. B3: digit runs are normalized before n-gram
    // hashing (counter loops now stop) and Unicode letters count toward the
    // lexical density (non-ASCII loops now stop); identical JSON rows with
    // alphabetic keys at >= 300‰ letter ratio still satisfy both thresholds
    // and stop after the sustained window (documented behavior). The guard
    // never consults prompt n-grams, so the old prompt-quote raise bypass
    // (raise=false) is inherent.
    bool content_anti_loop_enabled = false;
    PersistentContentLoopGuard content_loop_guard;
    static constexpr int kContentAntiLoopMinTokens = PersistentContentLoopGuard::kMinTokensWarmup;
    static constexpr int kContentAntiLoopMinRepeats = PersistentContentLoopGuard::kMinRepeats;
    static constexpr int kContentAntiLoopCheckEvery = PersistentContentLoopGuard::kCheckEvery;

    // Telemetry
    std::string stop_reason;
    double elapsed_s = 0.0;

    int effective_tool_nudge_cap() const noexcept {
        return std::clamp(max_tool_nudges, 0, kMaxToolNudgesCap);
    }

    int effective_max_checks() const noexcept {
        int cap = std::min(std::max(0, max_checks), std::max(0, max_continuous_nudges));
        if (has_active_tools) {
            cap = std::min(cap, effective_tool_nudge_cap());
        }
        return cap;
    }

    void disable_for_turn(const char* reason = "disabled") noexcept {
        disabled_for_turn = true;
        passes_remaining = 0;
        if (stop_reason.empty() && reason && reason[0]) {
            stop_reason = reason;
        }
    }

    // One-way latch: once the initial thinking phase exits (normal [/THINK],
    // close-think, budget close, or early exit), permanently disarm the
    // verifier so a stray [THINK] inside delta.content can never inject a
    // verification cue into the answer/tool-call stream.
    void observe_think_phase(bool in_think) noexcept {
        if (!in_think && !disabled_for_turn) {
            disable_for_turn("think_closed");
        }
    }

    void reset_current_segment() noexcept {
        current_segment = SegmentDigest{};
    }

    void record_current_segment_digest() noexcept {
        recent_segment_digests[segment_digest_head] = current_segment;
        segment_digest_head = (segment_digest_head + 1) % kSegmentDigestCap;
        if (segment_digest_count < kSegmentDigestCap) {
            ++segment_digest_count;
        }
        reset_current_segment();
    }

    bool current_segment_is_near_empty() const noexcept {
        if (current_segment.tokens == 0) return true;
        if (current_segment.has_text) {
            if (current_segment.non_ws_bytes == 0) return true;
            return current_segment.tokens < kMinInterNudgeTokens &&
                   current_segment.non_ws_bytes < kMinInterNudgeNonWsBytes;
        }
        return current_segment.tokens < kMinInterNudgeTokens;
    }

    bool current_segment_matches_recent() const noexcept {
        if (segment_digest_count == 0 || current_segment.tokens == 0) return false;
        if (current_segment.has_text && current_segment.non_ws_bytes == 0) return false;
        for (size_t i = 0; i < segment_digest_count; ++i) {
            const SegmentDigest& prev = recent_segment_digests[i];
            if (prev.tokens == 0) continue;
            if (current_segment.has_text && prev.has_text) {
                if (prev.non_ws_bytes > 0 &&
                    current_segment.non_ws_bytes == prev.non_ws_bytes &&
                    current_segment.text_hash == prev.text_hash) {
                    return true;
                }
            } else if (!current_segment.has_text && !prev.has_text) {
                if (current_segment.tokens == prev.tokens &&
                    current_segment.tok_hash == prev.tok_hash) {
                    return true;
                }
            }
        }
        return false;
    }

    bool active() const noexcept {
        if (disabled_for_turn || cue_ids.empty() || think_close_id < 0) return false;
        if (has_active_tools && passes_used >= effective_tool_nudge_cap()) return false;
        return continuous ? (passes_used < effective_max_checks()) : (passes_remaining > 0);
    }

    void start_clock(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        start_time = now;
        clock_started = true;
        elapsed_s = 0.0;
        next_clock_reminder_s = (clock_interval_s > 0.0) ? clock_interval_s : 0.0;
    }

    double update_elapsed(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        if (!clock_started) return elapsed_s;
        const double dt = std::chrono::duration<double>(now - start_time).count();
        elapsed_s = (dt > 0.0) ? dt : 0.0;
        return elapsed_s;
    }

    bool deadline_exceeded(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept {
        if (timeout_s <= 0.0 || !clock_started) return false;
        return update_elapsed(now) >= timeout_s;
    }

    bool clock_reminder_due(
        bool in_think,
        const std::string& last_piece,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept
    {
        if (disabled_for_turn || !in_think || clock_interval_s <= 0.0 || !clock_started) return false;
        const double el = update_elapsed(now);
        if (timeout_s > 0.0 && el >= timeout_s) return false;
        if (el < next_clock_reminder_s) return false;
        return !last_piece.empty() && last_piece.back() == '\n';
    }

    std::string peek_clock_reminder_text() const {
        if (timeout_s > 0.0) {
            const long long rem_s = std::max(0LL, static_cast<long long>(std::llround(timeout_s - elapsed_s)));
            return "[Time remaining: " + std::to_string(rem_s) + "s]\n";
        }
        const long long el_s = std::max(0LL, static_cast<long long>(std::llround(elapsed_s)));
        return "[Elapsed thinking time: " + std::to_string(el_s) + "s]\n";
    }

    void advance_clock_reminder() noexcept {
        while (next_clock_reminder_s <= elapsed_s && clock_interval_s > 0.0) {
            next_clock_reminder_s += clock_interval_s;
        }
    }

    std::string consume_clock_reminder_text() {
        advance_clock_reminder();
        return peek_clock_reminder_text();
    }

    void observe_think_token(int64_t tok_id, const std::string& piece, int64_t think_open_id) {
        if (in_cue_injection || disabled_for_turn) return;
        if (tok_id == think_open_id || tok_id == think_close_id) return;
        loop_detector.push(tok_id);
        ++current_segment.tokens;
        fnv1a_i64(current_segment.tok_hash, tok_id);
        if (!piece.empty()) {
            current_segment.has_text = true;
            for (unsigned char ch : piece) {
                if (!std::isspace(ch)) {
                    fnv1a_byte(current_segment.text_hash, ch);
                    ++current_segment.non_ws_bytes;
                }
            }
            think_tail += piece;
            since_last_cue_chars += piece.size();
            if (think_tail.size() > kThinkTailCap) {
                think_tail.erase(0, think_tail.size() - kThinkTailCap);
            }
        }
    }

    // P2: true when think_tail contains a verbatim >= kCueEchoWindow-char window of the
    // configured cue. Bounded scan that runs only at [/THINK] interception points; no
    // allocation (std::string::find (const char*, pos, count) overload).
    bool think_tail_echoes_cue() const noexcept
    {
        if (cue_text.size() < kCueEchoWindow || think_tail.size() < kCueEchoWindow) return false;
        for (size_t i = 0; i + kCueEchoWindow <= cue_text.size(); ++i) {
            if (think_tail.find(cue_text.data() + i, 0, kCueEchoWindow) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

    // P3/B1: feed one answer-phase (post-[/THINK]) token into the content loop guard.
    // `piece` is the token's decoded text: it feeds the tool-call marker latch
    // (never cut inside a tool call).
    void observe_content_token(int64_t tok_id, const std::string& piece = {}) noexcept
    {
        if (!content_anti_loop_enabled) return;
        content_loop_guard.observe(tok_id, piece);
    }

    // P3/B1: check-point query — true when the content phase has degenerated into a
    // loop per the PersistentContentLoopGuard rule. Callers check at most every
    // kContentAntiLoopCheckEvery content tokens. `recent_content_text` is the recent
    // decoded content tail feeding the cue/notice echo prong (empty disables it).
    bool content_loop_detected(const std::string& recent_content_text = {}) noexcept
    {
        if (!content_anti_loop_enabled) return false;
        return content_loop_guard.check(recent_content_text);
    }

    bool should_force_close_mid_think(
        bool in_think,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept
    {
        if (disabled_for_turn || !in_think) return false;
        if (deadline_exceeded(now)) {
            if (stop_reason.empty()) stop_reason = "deadline_exceeded";
            return true;
        }
        if ((continuous || anti_loop_enabled) && loop_detector.is_looping()) {
            if (stop_reason.empty()) stop_reason = "anti_loop";
            disabled_for_turn = true;
            return true;
        }
        return false;
    }

    static bool has_raw_tool_markup_in_think_tail(const std::string& tail) noexcept {
        return tail.find("</parameter>") != std::string::npos ||
               tail.find("</invoke>") != std::string::npos ||
               tail.find("<invoke") != std::string::npos ||
               tail.find("<function=") != std::string::npos ||
               tail.find("<tool_call") != std::string::npos ||
               tail.find("</tool_call>") != std::string::npos ||
               tail.find("[TOOL_CALLS]") != std::string::npos;
    }

    bool should_intercept(
        bool in_think,
        int64_t candidate_tok,
        int remaining_output_budget,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) noexcept
    {
        if (disabled_for_turn) return false;
        if (!in_think || candidate_tok != think_close_id) return false;
        if (cue_ids.empty() || think_close_id < 0) return false;
        if (has_raw_tool_markup_in_think_tail(think_tail)) {
            disable_for_turn("tool_xml_in_think");
            return false;
        }
        // P2/B4 (Opus Packet #8 + Opus Window #1): verbatim cue-echo hard stop, evaluated
        // BEFORE every goal-met check and unconditionally. The model is repeating the
        // injected cue instead of verifying; injecting it again would feed the echo loop.
        // A tail echoing >= kCueEchoWindow contiguous chars of the cue is an echo loop
        // even when it ends with [VERIFIED]/[GOAL_MET]: both default cues contain the
        // marker mid-text, so an echo cut at the marker must not read as compliant
        // (goal_met is only reported by the checks below when there is NO cue echo).
        if (think_tail_echoes_cue()) {
            disable_for_turn("cue_echo");
            return false;
        }
        if (has_active_tools && effective_tool_nudge_cap() <= 0) {
            if (stop_reason.empty()) stop_reason = "active_tools_round";
            return false;
        }

        // Inter-nudge repetition / near-empty guard (O(1) memory, arbitrary period length).
        if (passes_used > 0 && segment_digest_count > 0) {
            if (continuous && has_persistent_goal_met_marker(think_tail)) {
                stop_reason = "goal_met";
                return false;
            }
            if (current_segment_matches_recent()) {
                ++consecutive_short_or_repeat_nudges;
                stop_reason = "inter_nudge_repeat";
                disabled_for_turn = true;
                return false;
            }
            if (current_segment_is_near_empty()) {
                ++consecutive_short_or_repeat_nudges;
                stop_reason = "inter_nudge_short";
                disabled_for_turn = true;
                return false;
            }
        }

        const int need = static_cast<int>(cue_ids.size()) + std::max(64, min_headroom);

        if (!continuous) {
            if (has_active_tools && passes_used >= effective_tool_nudge_cap()) {
                if (stop_reason.empty()) stop_reason = "max_checks";
                return false;
            }
            if (passes_remaining <= 0) {
                if (passes_used > 0 && stop_reason.empty()) stop_reason = "fixed_passes";
                return false;
            }
            if (remaining_output_budget < need) {
                if (stop_reason.empty()) stop_reason = "headroom";
                return false;
            }
            stop_reason.clear();
            return true;
        }

        if (deadline_exceeded(now)) {
            if (stop_reason.empty()) stop_reason = "deadline_exceeded";
            return false;
        }
        // Goal-met marker counts even before the first cue (passes_used == 0): with the
        // persist contract in the prompt the model can finish small tasks at the FIRST
        // think-close instead of burning verify nudges (faster than max on easy tasks).
        if (has_persistent_goal_met_marker(think_tail)) {
            stop_reason = "goal_met";
            return false;
        }
        const int eff_max = effective_max_checks();
        if (passes_used >= eff_max) {
            if (stop_reason.empty()) {
                stop_reason = (has_active_tools && effective_tool_nudge_cap() <= 0)
                    ? "active_tools_round"
                    : "max_checks";
            }
            return false;
        }
        if (loop_detector.is_looping()) {
            if (stop_reason.empty()) stop_reason = "anti_loop";
            disabled_for_turn = true;
            return false;
        }
        if (remaining_output_budget < need) {
            if (stop_reason.empty()) stop_reason = "headroom";
            return false;
        }
        stop_reason.clear();
        return true;
    }

    template <typename EngineT, typename EvalFn, typename EmitFn>
    bool inject_cue(
        EngineT& engine,
        int64_t& next_tok,
        int ctx_cap,
        EvalFn&& eval_next,
        EmitFn&& emit_one)
    {
        if (!active()) return true;
        if (!continuous) --passes_remaining;
        ++passes_used;
        record_current_segment_digest();
        think_tail.clear();
        since_last_cue_chars = 0;

        struct CueFlagGuard {
            bool& flag;
            ~CueFlagGuard() noexcept { flag = false; }
        } guard{in_cue_injection};
        in_cue_injection = true;

        for (size_t i = 0; i < cue_ids.size(); ++i) {
            const int64_t ctok = cue_ids[i];
            if (!emit_one(ctok)) return false;
            const int cur_pos = engine.current_seq_len();
            if (cur_pos >= ctx_cap) return false;
            const bool is_last = (i + 1 == cue_ids.size());
            next_tok = eval_next(ctok, cur_pos, is_last);
        }
        return true;
    }

    template <typename EngineT, typename EvalFn, typename EmitFn>
    bool inject_inline_after_emitted(
        EngineT& engine,
        int64_t& pending,
        int ctx_cap,
        const std::vector<int64_t>& inline_ids,
        EvalFn&& eval_next,
        EmitFn&& emit_one)
    {
        if (inline_ids.empty()) return true;
        const int p0 = engine.current_seq_len();
        if (p0 + static_cast<int>(inline_ids.size()) + 1 >= ctx_cap) return false;

        struct CueFlagGuard {
            bool& flag;
            ~CueFlagGuard() noexcept { flag = false; }
        } guard{in_cue_injection};
        in_cue_injection = true;

        // `pending` was already emitted into output history but not yet evaluated by the engine.
        (void)eval_next(pending, p0, false);
        for (size_t i = 0; i < inline_ids.size(); ++i) {
            const int64_t rtok = inline_ids[i];
            if (!emit_one(rtok)) return false;
            const int cur_pos = engine.current_seq_len();
            if (cur_pos >= ctx_cap) return false;
            const bool is_last = (i + 1 == inline_ids.size());
            pending = eval_next(rtok, cur_pos, is_last);
        }
        return true;
    }
};

inline int resolve_persistent_max_nudges_from_env() noexcept {
    const char* s = hf::env::get("NEFON_PERSISTENT_MAX_NUDGES");
    if (!s || !s[0]) return PersistentVerifyController::kDefaultMaxContinuousNudges;
    int v = 0;
    bool any = false;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return PersistentVerifyController::kDefaultMaxContinuousNudges;
        any = true;
        v = std::min(32, v * 10 + (*p - '0'));
    }
    return any ? v : PersistentVerifyController::kDefaultMaxContinuousNudges;
}

// P3 (Opus Packet #8): content-phase anti-loop gate. Default ON (applied only when
// persistent mode is active); "0"/"off"/"false" (case-insensitive) disables.
// Zero-allocation parse, read once per generation in run_generation.
inline bool resolve_persistent_content_anti_loop_from_env() noexcept
{
    const char* s = hf::env::get("NEFON_PERSISTENT_CONTENT_ANTI_LOOP");
    if (!s || !s[0]) return true;
    char buf[8];
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    const auto equals = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return !(equals("0") || equals("off") || equals("false"));
}

inline bool parse_persistent_tool_nudges_from_json(
    const nlohmann::json& body,
    int& out_val,
    std::string& out_err)
{
    out_err.clear();
    out_val = PersistentVerifyController::kDefaultMaxToolNudges;
    if (!body.is_object()) return true;
    auto it = body.find("persistent_tool_nudges");
    if (it == body.end() || it->is_null()) return true;
    if (it->is_number_unsigned()) {
        const uint64_t u = it->get<uint64_t>();
        out_val = static_cast<int>(std::min<uint64_t>(
            u, static_cast<uint64_t>(PersistentVerifyController::kMaxToolNudgesCap)));
        return true;
    }
    if (it->is_number_integer()) {
        const int64_t v = it->get<int64_t>();
        out_val = static_cast<int>(std::clamp<int64_t>(
            v, 0, PersistentVerifyController::kMaxToolNudgesCap));
        return true;
    }
    if (it->is_number_float()) {
        const double d = it->get<double>();
        if (!std::isfinite(d) || std::trunc(d) != d) {
            out_err = "persistent_tool_nudges must be an integer (or null) in [0, 8]";
            return false;
        }
        if (d <= 0.0) {
            out_val = 0;
        } else if (d >= static_cast<double>(PersistentVerifyController::kMaxToolNudgesCap)) {
            out_val = PersistentVerifyController::kMaxToolNudgesCap;
        } else {
            out_val = static_cast<int>(d);
        }
        return true;
    }
    out_err = "persistent_tool_nudges must be an integer (or null) in [0, 8]";
    return false;
}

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
    bool persistent_mode = false;
    int persistent_verify_passes = -1; // -1 = autonomous continuous mode when persistent_mode=true; >=0 = fixed passes
    int persistent_max_checks = 8;     // max checks in autonomous continuous mode (1..32)
    int persistent_tool_nudges = PersistentVerifyController::kDefaultMaxToolNudges; // max nudges when tools schema is active (0..8)
    int persistent_min_headroom = 256;
    double persistent_timeout_s = 0.0;        // 0 = no wall-clock deadline (max 86400s)
    double persistent_clock_interval_s = 0.0; // 0 = off or auto (>=60s timeout)
    std::string persistent_verify_cue;
    // P1 (Opus Packet #8): set from the request in configure_persistent_params — the latest
    // tool message carries Studio's "[STUDIO NOTICE: Tool budget" exhaustion notice, or the
    // client sent tool_choice=="none". Both force the no-tool persistent cue in run_generation.
    bool persistent_tools_budget_exhausted = false;
    bool persistent_tool_choice_none = false;
    uint8_t clm_scope_id = 0;                 // optional per-request .clm namespace (0..255)
};

// [THINK] opener to hard-ban for this request, or -1. Keyed on the REQUESTED effort, so a
// "none" served under a cached higher-effort header (cap/hybrid/append) is guarded as well.
// Purely a sampler mask: prompt tokens and prefix cache are untouched.
inline int32_t resolve_think_open_ban(
    const std::string& requested_effort, int64_t think_open_id, int vocab_size) noexcept
{
    return (requested_effort == "none" && think_open_id >= 0 && think_open_id < vocab_size)
        ? static_cast<int32_t>(think_open_id)
        : -1;
}

// Builds the per-request GPU-sampler bias list. Client biases on a banned token are dropped
// so they can never lift it back above the -1e30 ban.
inline void build_base_logit_bias(
    const std::unordered_map<int32_t, float>& client_bias,
    int vocab_size,
    int32_t banned_tok,
    int32_t banned_tok2,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_vals)
{
    out_ids.clear();
    out_vals.clear();
    for (const auto& [tok, bias] : client_bias) {
        if (tok >= 0 && tok < vocab_size && tok != banned_tok && tok != banned_tok2) {
            out_ids.push_back(tok);
            out_vals.push_back(bias);
        }
    }
    auto add_ban = [&](int32_t tok) {
        if (tok >= 0 && tok < vocab_size) {
            out_ids.push_back(tok);
            out_vals.push_back(-1e30f);
        }
    };
    add_ban(banned_tok);
    if (banned_tok2 != banned_tok) add_ban(banned_tok2);
}

// CPU sampler behind NemoChonkHttpServer::sample_logits (engine-free, unit-testable).
int32_t sample_logits_host(
    const float* logits,
    int vocab_size,
    const NemoChonkGenParams& params,
    const std::vector<int64_t>& gen_ids,
    uint64_t& rng_state,
    int32_t banned_tok,
    int32_t banned_tok2,
    const uint32_t* grammar_mask,
    bool mask_reserved_992_995,
    int32_t eos_id);

struct NemoChonkGenResult {
    std::vector<int64_t> gen_ids;
    std::string finish_reason = "length";
    std::string matched_stop_sequence;
    size_t prefix_hit = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t spec_steps = 0;
    uint64_t spec_verified = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_consumed = 0;
    double mean_draft_k = 0.0;
    uint64_t injected_tokens = 0;
    uint64_t m1_steps = 0;
    int reasoning_tokens = 0;
    int persistent_verify_passes_used = 0;
    std::string persistent_stop_reason;
    // B2 (Opus Window #1): separate telemetry flag for the client tool-budget notice
    // (Studio budget notice / tool_choice=="none"). persistent_stop_reason itself is
    // never suffixed — Studio compares it exactly (e.g. == "deadline_exceeded").
    bool persistent_budget_notice = false;
    double persistent_elapsed_s = 0.0;
    double persistent_timeout_s = 0.0;
    bool aborted = false;
    bool preempted = false;
    bool console_aborted = false;
    bool think_forced = false;
    double clm_hit_pct = 0.0;
    size_t mtp_accepted_tokens = 0;
    size_t clm_accepted_tokens = 0;
    size_t actual_reused_tokens = 0;
};

struct NemoChonkWarmResult {
    bool ok = false;
    bool aborted = false;
    bool cached = false;
    bool chunk_preempted = false;
    size_t prompt_tokens = 0;
    size_t prefix_hit_tokens = 0;
    size_t committed_tokens = 0;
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
    uint64_t clm_draft_hits_total = 0;
    uint64_t clm_draft_accepts_total = 0;
    uint64_t clm_residual_fires_total = 0;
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
    std::string& out_err,
    const std::string& pinned_adapter = {})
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

    // Priority 1: explicit "lora_adapter" field (null or "" explicitly forces base model!)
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
        if (req_model == base_model_id) {
            // Base/default model name without explicit lora_adapter inherits pinned adapter if set.
            if (!pinned_adapter.empty() && is_loaded(pinned_adapter)) {
                out_adapter = pinned_adapter;
            }
            return true;
        }
        if (!req_model.empty()) {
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
    }

    // Priority 3: untagged request inherits server-level pinned adapter (--lora-pinned).
    if (!pinned_adapter.empty() && is_loaded(pinned_adapter)) {
        out_adapter = pinned_adapter;
    }
    return true;
}

inline std::string safe_json_dump(const nlohmann::json& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

inline uint8_t parse_clm_scope_id(const nlohmann::json& body) noexcept {
    if (!body.is_object() || !body.contains("clm_scope_id")) return 0;
    const auto& v = body["clm_scope_id"];
    if (!v.is_number_integer()) return 0;
    return static_cast<uint8_t>(std::clamp(v.get<int64_t>(), int64_t{0}, int64_t{255}));
}

inline ClmControlDenylist build_clm_control_denylist(const TekkenTokenizer& tok) {
    ClmControlDenylist dl;
    auto add_id = [&](int64_t id) {
        if (id >= 0 && id <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            dl.add(static_cast<int32_t>(id));
        }
    };
    add_id(tok.bos_token_id());
    add_id(tok.eos_token_id());
    add_id(tok.think_open_id());
    add_id(tok.think_close_id());
    add_id(tok.inst_open_id());
    add_id(tok.inst_close_id());
    add_id(tok.tool_calls_id());
    add_id(tok.args_id());
    add_id(tok.available_tools_open_id());
    add_id(tok.available_tools_close_id());
    add_id(tok.tool_results_open_id());
    add_id(tok.tool_results_close_id());
    add_id(tok.system_prompt_open_id());
    add_id(tok.system_prompt_close_id());
    add_id(tok.model_settings_open_id());
    add_id(tok.model_settings_close_id());
    const int V = tok.vocab_size();
    for (int i = 0; i < V; ++i) {
        if (tok.is_special_token(i)) {
            dl.add(static_cast<int32_t>(i));
        }
    }
    return dl;
}

// ============================================================================
// Sprint C: Immutable RuntimeConfig Snapshot, ActiveCtl CAS, SSE Cap & Helpers
// ============================================================================

inline constexpr uint64_t kActiveCtlAbortBit      = 1ULL;
inline constexpr uint64_t kActiveCtlCloseThinkBit = 2ULL;
inline constexpr int      kMaxSseViewers          = 4;
inline constexpr size_t   kClmIngestMaxTokens     = 32768u;
inline constexpr size_t   kClmIngestMaxFiles      = 256u;
inline constexpr size_t   kClmIngestMaxRawBytes   = 256u * 1024u;
inline constexpr size_t   kMaxClmIngestQueue      = 256u;
inline constexpr size_t   kClmIngestSliceTokens   = 2048u;

inline int resolve_initial_turbo_tier(bool ngram_draft,
                                      bool clm_spec_enabled,
                                      bool has_clm_files) noexcept {
    const bool clm_on = clm_spec_enabled && has_clm_files;
    return (ngram_draft || clm_on) ? 2 : 1;
}

template <typename ChatOpts>
inline void apply_live_default_effort(ChatOpts& copts,
                                      const std::string& live_default_effort) {
    if (copts.reasoning_effort.empty() && !live_default_effort.empty()) {
        copts.reasoning_effort = live_default_effort;
    }
}

inline bool apply_active_ctl_command(std::atomic<uint64_t>& active_ctl,
                                     uint64_t want_turn_seq,
                                     uint64_t bit) noexcept {
    if (want_turn_seq == 0 || bit == 0) return false;
    uint64_t cur = active_ctl.load(std::memory_order_acquire);
    while (true) {
        if ((cur >> 2) != want_turn_seq) return false;
        if (active_ctl.compare_exchange_weak(
                cur, cur | bit, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
}

inline bool consume_active_ctl_bit(std::atomic<uint64_t>& active_ctl,
                                   uint64_t turn_seq,
                                   uint64_t bit) noexcept {
    if (turn_seq == 0 || bit == 0) return false;
    uint64_t cur = active_ctl.load(std::memory_order_acquire);
    while ((cur >> 2) == turn_seq && (cur & bit) != 0) {
        if (active_ctl.compare_exchange_weak(
                cur, cur & ~bit, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

inline bool check_active_ctl_bit(const std::atomic<uint64_t>& active_ctl,
                                 uint64_t turn_seq,
                                 uint64_t bit) noexcept {
    if (turn_seq == 0) return false;
    const uint64_t cur = active_ctl.load(std::memory_order_relaxed);
    return ((cur >> 2) == turn_seq) && ((cur & bit) != 0);
}

inline bool try_apply_close_think_override(
    std::atomic<uint64_t>& active_ctl,
    uint64_t live_turn_seq,
    bool in_think,
    bool persistent_enabled,
    PersistentVerifyController& persistent_ctrl) noexcept
{
    if (!consume_active_ctl_bit(active_ctl, live_turn_seq, kActiveCtlCloseThinkBit)) {
        return false;
    }
    if (persistent_enabled) {
        persistent_ctrl.disable_for_turn("close_think");
    }
    if (!in_think) return false;
    return true;
}

inline bool try_acquire_sse_viewer(std::atomic<int>& viewers, int max_viewers = kMaxSseViewers) noexcept {
    int cur = viewers.load(std::memory_order_acquire);
    while (cur < max_viewers) {
        if (viewers.compare_exchange_weak(
                cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

class SseViewerGuard {
public:
    SseViewerGuard() = default;
    SseViewerGuard(std::atomic<int>& counter, int max_viewers = kMaxSseViewers) noexcept
        : counter_(try_acquire_sse_viewer(counter, max_viewers) ? &counter : nullptr) {}
    ~SseViewerGuard() noexcept {
        if (counter_) counter_->fetch_sub(1, std::memory_order_acq_rel);
    }
    SseViewerGuard(const SseViewerGuard&) = delete;
    SseViewerGuard& operator=(const SseViewerGuard&) = delete;
    SseViewerGuard(SseViewerGuard&& o) noexcept : counter_(o.counter_) { o.counter_ = nullptr; }
    SseViewerGuard& operator=(SseViewerGuard&& o) noexcept {
        if (this != &o) {
            if (counter_) counter_->fetch_sub(1, std::memory_order_acq_rel);
            counter_ = o.counter_;
            o.counter_ = nullptr;
        }
        return *this;
    }
    bool acquired() const noexcept { return counter_ != nullptr; }
    explicit operator bool() const noexcept { return acquired(); }
private:
    std::atomic<int>* counter_ = nullptr;
};

struct RuntimeConfig {
    uint64_t gen = 1;
    int turbo = 2;                          // 0=T0 M=1, 1=T1 FastMTP, 2=T2 FastMTP+.clm
    bool evict = true;
    bool clm_spec = true;
    bool clm_autosave = true;
    int think_budget = 0;                   // 0 = OFF/unlimited
    std::string default_effort = "high";    // "none"|"low"|"high"|"max"|"persistent"
    std::string effort_switch_mode = "exact"; // "exact"|"append"|"cap"|"hybrid"
    uint64_t spill_limit_gib = 0;
    std::string pinned_lora;
    bool living_core_readonly = false;      // strictly ONE-WAY: false -> true only

    nlohmann::json to_json() const {
        return {
            {"gen", gen},
            {"turbo", turbo},
            {"evict", evict},
            {"clm_spec", clm_spec},
            {"clm_autosave", clm_autosave},
            {"think_budget", think_budget},
            {"default_effort", default_effort},
            {"effort_switch_mode", effort_switch_mode},
            {"spill_limit_gib", spill_limit_gib},
            {"pinned_lora", pinned_lora},
            {"living_core_readonly", living_core_readonly}
        };
    }
};

class RuntimeConfigStore {
public:
    explicit RuntimeConfigStore(RuntimeConfig initial = {})
        : snap_(std::make_shared<const RuntimeConfig>(std::move(initial))) {}

    std::shared_ptr<const RuntimeConfig> load() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return snap_;
    }

    void store(RuntimeConfig next) {
        std::lock_guard<std::mutex> lk(mtx_);
        next.gen = (snap_ ? snap_->gen : 0) + 1;
        snap_ = std::make_shared<const RuntimeConfig>(std::move(next));
    }

    // Validates and merges a partial JSON patch into current snapshot.
    // Returns HTTP status (200 ok, 400 validation error, 403 one-way readonly violation).
    static int validate_and_merge(const RuntimeConfig& cur,
                                  const nlohmann::json& patch,
                                  const std::vector<std::string>& loaded_loras,
                                  RuntimeConfig& out,
                                  std::string& err,
                                  bool& pinned_lora_changed,
                                  bool& spill_limit_changed) {
        out = cur;
        err.clear();
        pinned_lora_changed = false;
        spill_limit_changed = false;
        if (!patch.is_object()) {
            err = "Expected JSON object";
            return 400;
        }
        if (patch.contains("turbo")) {
            int64_t tv = 0;
            if (!parse_checked_int(patch["turbo"], 0, 2, tv)) {
                err = "'turbo' must be integer 0 (T0 M=1), 1 (T1 FastMTP), or 2 (T2 FastMTP+.clm)";
                return 400;
            }
            out.turbo = static_cast<int>(tv);
        }
        if (patch.contains("evict")) {
            if (!patch["evict"].is_boolean()) { err = "'evict' must be boolean"; return 400; }
            out.evict = patch["evict"].get<bool>();
        }
        if (patch.contains("clm_spec")) {
            if (!patch["clm_spec"].is_boolean()) { err = "'clm_spec' must be boolean"; return 400; }
            out.clm_spec = patch["clm_spec"].get<bool>();
        }
        if (patch.contains("clm_autosave")) {
            if (!patch["clm_autosave"].is_boolean()) { err = "'clm_autosave' must be boolean"; return 400; }
            out.clm_autosave = patch["clm_autosave"].get<bool>();
        }
        if (patch.contains("think_budget")) {
            int64_t tb = 0;
            if (!parse_checked_int(patch["think_budget"], 0, 65536, tb)) {
                err = "'think_budget' must be integer in [0, 65536] (0 = OFF/unlimited)";
                return 400;
            }
            out.think_budget = static_cast<int>(tb);
        }
        if (patch.contains("default_effort")) {
            if (!patch["default_effort"].is_string()) {
                err = "'default_effort' must be string";
                return 400;
            }
            std::string ef = patch["default_effort"].get<std::string>();
            for (char& c : ef) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ef != "none" && ef != "low" && ef != "high" && ef != "max" && ef != "persistent") {
                err = "'default_effort' must be one of: none, low, high, max, persistent";
                return 400;
            }
            out.default_effort = std::move(ef);
        }
        if (patch.contains("effort_switch_mode")) {
            if (!patch["effort_switch_mode"].is_string()) {
                err = "'effort_switch_mode' must be string";
                return 400;
            }
            std::string em = patch["effort_switch_mode"].get<std::string>();
            for (char& c : em) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (em != "exact" && em != "append" && em != "cap" && em != "hybrid") {
                err = "'effort_switch_mode' must be one of: exact, append, cap, hybrid";
                return 400;
            }
            out.effort_switch_mode = std::move(em);
        }
        if (patch.contains("spill_limit_gib")) {
            int64_t sg = 0;
            if (!parse_checked_int(patch["spill_limit_gib"], 1, 16384, sg)) {
                err = "'spill_limit_gib' must be integer in [1, 16384]";
                return 400;
            }
            if (static_cast<uint64_t>(sg) != cur.spill_limit_gib) {
                out.spill_limit_gib = static_cast<uint64_t>(sg);
                spill_limit_changed = true;
            }
        }
        if (patch.contains("pinned_lora")) {
            if (!patch["pinned_lora"].is_string() && !patch["pinned_lora"].is_null()) {
                err = "'pinned_lora' must be string or null";
                return 400;
            }
            const std::string nl = patch["pinned_lora"].is_null() ? std::string{} : patch["pinned_lora"].get<std::string>();
            if (!nl.empty() &&
                std::find(loaded_loras.begin(), loaded_loras.end(), nl) == loaded_loras.end()) {
                err = "Unknown runtime LoRA adapter '" + nl + "'";
                return 400;
            }
            if (nl != cur.pinned_lora) {
                out.pinned_lora = nl;
                pinned_lora_changed = true;
            }
        }
        if (patch.contains("living_core_readonly")) {
            if (!patch["living_core_readonly"].is_boolean()) {
                err = "'living_core_readonly' must be boolean";
                return 400;
            }
            const bool want_ro = patch["living_core_readonly"].get<bool>();
            if (cur.living_core_readonly && !want_ro) {
                err = "living_core_readonly is strictly one-way (cannot unlock true -> false live)";
                return 403;
            }
            out.living_core_readonly = cur.living_core_readonly || want_ro;
        }
        return 200;
    }

private:
    static bool parse_checked_int(const nlohmann::json& v, int64_t lo, int64_t hi, int64_t& out) noexcept {
        if (v.is_number_unsigned()) {
            const uint64_t uv = v.get<uint64_t>();
            if (hi < 0 || uv > static_cast<uint64_t>(hi)) return false;
            const int64_t sv = static_cast<int64_t>(uv);
            if (sv < lo) return false;
            out = sv;
            return true;
        }
        if (v.is_number_integer()) {
            const int64_t sv = v.get<int64_t>();
            if (sv < lo || sv > hi) return false;
            out = sv;
            return true;
        }
        return false;
    }

    mutable std::mutex mtx_;
    std::shared_ptr<const RuntimeConfig> snap_;
};

// Bounded per-file tag registry for workspace -> .clm rev invalidation (spec_len = 0).
class ClmWorkspaceIngestTracker {
public:
    struct FileState {
        std::string rev;
        std::vector<ClmRecordKey> keys;
    };

    static constexpr size_t kMaxTrackedFiles = 4096;
    static constexpr size_t kMaxKeysPerFile = 32768;

    // Replaces tracked keys for (scope_id, path). Returns keys that were in the prior
    // revision (when `rev` changed) and were NOT rewritten in `new_keys`.
    std::vector<ClmRecordKey> update_file(uint8_t scope_id,
                                          const std::string& path,
                                          const std::string& rev,
                                          std::vector<ClmRecordKey> new_keys) {
        auto dedup_and_cap = [](std::vector<ClmRecordKey>& vec) {
            std::vector<ClmRecordKey> out;
            out.reserve(std::min(vec.size(), kMaxKeysPerFile));
            std::unordered_map<uint64_t, std::vector<uint8_t>> seen;
            seen.reserve(std::min(vec.size(), kMaxKeysPerFile) + 1);
            for (const auto& k : vec) {
                auto& lens = seen[k.tag64];
                bool dup = false;
                for (uint8_t l : lens) {
                    if (l == k.suffix_len) { dup = true; break; }
                }
                if (dup) continue;
                lens.push_back(k.suffix_len);
                out.push_back(k);
            }
            if (out.size() > kMaxKeysPerFile) {
                const size_t drop = out.size() - kMaxKeysPerFile;
                out.erase(out.begin(), out.begin() + static_cast<ptrdiff_t>(drop));
            }
            vec = std::move(out);
        };

        std::lock_guard<std::mutex> lk(mtx_);
        const std::string key = std::to_string(scope_id) + ':' + path;
        std::vector<ClmRecordKey> stale;
        auto it = files_.find(key);
        if (it != files_.end()) {
            const bool rev_changed = !rev.empty() && it->second.rev != rev;
            if (rev_changed && !it->second.keys.empty()) {
                std::unordered_map<uint64_t, std::vector<uint8_t>> kept;
                kept.reserve(new_keys.size() + 1);
                for (const auto& nk : new_keys) kept[nk.tag64].push_back(nk.suffix_len);
                for (const auto& ok : it->second.keys) {
                    auto kit = kept.find(ok.tag64);
                    bool found = false;
                    if (kit != kept.end()) {
                        for (uint8_t l : kit->second) {
                            if (l == ok.suffix_len) { found = true; break; }
                        }
                    }
                    if (!found) {
                        stale.push_back(ok);
                    }
                }
            }
            it->second.rev = rev;
            if (rev_changed) {
                dedup_and_cap(new_keys);
                it->second.keys = std::move(new_keys);
            } else {
                it->second.keys.insert(it->second.keys.end(), new_keys.begin(), new_keys.end());
                dedup_and_cap(it->second.keys);
            }
        } else {
            if (files_.size() >= kMaxTrackedFiles) {
                files_.erase(files_.begin());
            }
            dedup_and_cap(new_keys);
            files_.emplace(key, FileState{rev, std::move(new_keys)});
        }
        return stale;
    }

private:
    std::mutex mtx_;
    std::unordered_map<std::string, FileState> files_;
};

// Shared testable helpers for Pillar #3 / M1 HTTP contracts.
inline bool resolve_per_request_effort_mode(
    const std::string& header_value,
    const nlohmann::json& body,
    std::optional<EffortSwitchMode>& out_mode,
    std::string& err_out)
{
    out_mode.reset();
    err_out.clear();
    if (!header_value.empty()) {
        EffortSwitchMode m = EffortSwitchMode::Exact;
        if (!try_parse_effort_switch_mode(header_value, m)) {
            err_out = "Invalid X-MegaSlot-Effort-Switch header (expected exact|cap|append|hybrid)";
            return false;
        }
        out_mode = m;
        return true;
    }
    if (body.is_object() && body.contains("effort_switch_mode")) {
        if (!body["effort_switch_mode"].is_string()) {
            err_out = "'effort_switch_mode' must be a string (exact|cap|append|hybrid)";
            return false;
        }
        EffortSwitchMode m = EffortSwitchMode::Exact;
        if (!try_parse_effort_switch_mode(body["effort_switch_mode"].get<std::string>(), m)) {
            err_out = "Invalid 'effort_switch_mode' (expected exact|cap|append|hybrid)";
            return false;
        }
        out_mode = m;
    }
    return true;
}

template <typename ServerT>
inline void register_web_ui_routes(ServerT& svr, bool no_web_ui) {
    if (no_web_ui) {
        auto disabled_ui = [](const auto&, auto& res) {
            res.status = 404;
            res.set_content("{\"error\":\"web_ui_disabled\"}", "application/json");
        };
        svr.Get("/", disabled_ui);
        svr.Get("/ui", disabled_ui);
    } else {
        auto serve_web_ui = [](const auto&, auto& res) {
            const auto html = web_ui_html();
            res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
        };
        svr.Get("/", serve_web_ui);
        svr.Get("/ui", serve_web_ui);
    }
}

struct Slot0HttpResult {
    int http_status = 200;
    nlohmann::json body;
};

template <typename StatusFn, typename ApplyFn>
inline Slot0HttpResult handle_slot0_post(
    const std::string& raw_body,
    bool loaded,
    float saved_alpha,
    PriorityTurnGate& gate,
    int busy_timeout_ms,
    StatusFn&& status_fn,
    ApplyFn&& apply_fn)
{
    if (!loaded) {
        return {400, nlohmann::json{
            {"ok", false},
            {"error", "No --lora-slot0 adapter loaded at startup"},
            {"slot0", status_fn()}
        }};
    }
    nlohmann::json body = nlohmann::json::object();
    if (!raw_body.empty()) {
        try {
            body = nlohmann::json::parse(raw_body);
        } catch (const std::exception& e) {
            return {400, nlohmann::json{{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}};
        }
    }
    if (!body.is_object()) {
        return {400, nlohmann::json{{"ok", false}, {"error", "Expected JSON object"}}};
    }
    bool has_enabled = body.contains("enabled");
    bool has_alpha = body.contains("alpha");
    if (!has_enabled && !has_alpha) {
        return {400, nlohmann::json{{"ok", false}, {"error", "Expected 'alpha' and/or 'enabled'"}}};
    }
    bool enabled = true;
    if (has_enabled) {
        if (!body["enabled"].is_boolean()) {
            return {400, nlohmann::json{{"ok", false}, {"error", "'enabled' must be a boolean"}}};
        }
        enabled = body["enabled"].get<bool>();
    }
    float target_alpha = 0.0f;
    if (has_alpha) {
        if (!body["alpha"].is_number()) {
            return {400, nlohmann::json{{"ok", false}, {"error", "'alpha' must be a number in [0.0, 1.15]"}}};
        }
        const double dv = body["alpha"].get<double>();
        const float av = static_cast<float>(dv);
        if (!std::isfinite(dv) || !is_valid_slot0_alpha(av)) {
            return {400, nlohmann::json{{"ok", false}, {"error", "'alpha' must be in [0.0, 1.15]"}}};
        }
        target_alpha = enabled ? av : 0.0f;
    } else {
        target_alpha = enabled ? (saved_alpha > 0.0f ? saved_alpha : 1.0f) : 0.0f;
    }
    auto lease = gate.acquire_for(RequestPriority::High, nullptr, busy_timeout_ms);
    if (!lease) {
        return {409, nlohmann::json{
            {"ok", false},
            {"pending", false},
            {"error", "Engine busy — retry slot0 update"}
        }};
    }
    const bool ok = apply_fn(target_alpha);
    return {ok ? 200 : 400, nlohmann::json{{"ok", ok}, {"slot0", status_fn()}}};
}

// Standalone testable EffortSwitch resolution helper (mirrors NemoChonkHttpServer).
struct EffortSwitchOutcome {
    std::vector<uint8_t> layout;
    std::string effective_effort;
    std::string header_value;
    int cap_think_budget = 0;
    bool used_exact_fallback = false;
};

inline EffortSwitchOutcome resolve_effort_switch_policy(
    EffortLog& log,
    const std::vector<uint64_t>& keys,
    const std::string& eff_norm,
    EffortSwitchMode mode,
    int max_tokens,
    int max_to_high_cap = -1)
{
    EffortSwitchOutcome er;
    er.effective_effort = eff_norm;
    if (mode == EffortSwitchMode::Exact) {
        log.record_exact_layout(keys, effort_string_to_id(eff_norm));
        er.header_value = format_effort_response_header(eff_norm, "exact");
        return er;
    }

    const uint8_t want_id = effort_string_to_id(eff_norm);
    const int eff_max_to_high = (max_to_high_cap > 0) ? max_to_high_cap : resolve_max_to_high_cap_tokens();
    auto compute_cap_budget = [&](uint8_t want, uint8_t active) -> int {
        if (want >= active) return 0;
        if (want == 0u) return 1; // 0 means unlimited in ThinkBudget
        if (want == 1u) return kEffortLowThinkCapTokens;
        if (active == 3u && want == 2u) return eff_max_to_high;
        return std::max(1, hf::effort_think_budget(eff_norm, max_tokens));
    };

    if (mode == EffortSwitchMode::Hybrid) {
        EffortLog::Layout existing;
        if (!log.peek_latest_layout(keys, existing) || existing.empty()) {
            log.record_exact_layout(keys, want_id);
            er.layout.assign(keys.size(), want_id);
            er.header_value = format_effort_response_header(eff_norm, "exact");
            return er;
        }
        const uint8_t latest_id = existing.back();
        if (want_id > latest_id) {
            // Exceeds active header effort: fall back cleanly to exact re-prefill!
            log.record_exact_layout(keys, want_id);
            er.used_exact_fallback = true;
            er.header_value = format_effort_response_header(eff_norm, "exact");
            return er;
        }
        er.layout = existing;
        er.layout.resize(keys.size(), latest_id);
        if (want_id < latest_id) {
            er.cap_think_budget = compute_cap_budget(want_id, latest_id);
            er.header_value = format_effort_response_header(eff_norm, "capped");
        } else {
            er.header_value = format_effort_response_header(eff_norm, "unchanged");
        }
        return er;
    }

    // EffortSwitchMode::Cap: compare against LATEST effort header (l.back()), report truthfully!
    er.layout = log.lookup_cap_layout(keys, want_id);
    const uint8_t latest_id = er.layout.empty() ? want_id : er.layout.back();
    if (want_id < latest_id) {
        er.cap_think_budget = compute_cap_budget(want_id, latest_id);
        er.header_value = format_effort_response_header(eff_norm, "capped");
    } else if (want_id == latest_id) {
        er.header_value = format_effort_response_header(eff_norm, "unchanged");
    } else {
        er.effective_effort = effort_id_to_string(latest_id);
        er.header_value = format_effort_response_header(eff_norm, "re-prefill-required");
    }
    return er;
}

// Pure testable helpers for Session-Slots Stufe 1 HTTP integration.
inline std::string make_scheduler_session_key(
    const std::string& client_name,
    bool is_anthropic,
    const std::vector<int64_t>& prompt_ids)
{
    const std::string base = client_name.empty()
        ? (is_anthropic ? "anthropic-api" : "openai-api")
        : client_name;
    const size_t prefix_n = std::min(prompt_ids.size(), size_t{256});
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < prefix_n; ++i) {
        uint64_t v = static_cast<uint64_t>(prompt_ids[i]);
        for (int b = 0; b < 8; ++b) {
            h ^= (v & 0xFFu);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string suffix(16, '0');
    for (int i = 15; i >= 0; --i) {
        suffix[static_cast<size_t>(i)] = kHex[h & 0xFu];
        h >>= 4;
    }
    return base + ":" + suffix;
}

struct ToolWaitGuestOutcome {
    bool run_as_guest = false;
    bool protect_primary = false;
    bool is_primary_resume = false;
    bool slot_admitted = false;
    int slot_id = -1;
    uint64_t evicted_primary_bytes = 0;
    ArbitrateDecision decision = ArbitrateDecision::RunPrimary;
};

inline ToolWaitGuestOutcome evaluate_tool_wait_guest_policy(
    ToolWaitArbitrator& arb,
    const std::string& session_id,
    bool is_primary_continuation,
    bool is_guest_eligible,
    uint64_t estimated_budget_bytes,
    uint64_t now_ms,
    size_t total_tokens = 0)
{
    ToolWaitGuestOutcome out;
    const auto pre = arb.status(now_ms);
    if (!pre.enabled || !pre.tool_wait_hot || pre.primary_session_id.empty()) {
        return out;
    }
    if (is_primary_continuation || session_id == pre.primary_session_id) {
        out.is_primary_resume = true;
        out.protect_primary = true;
        out.evicted_primary_bytes = 0;
        out.decision = ArbitrateDecision::ResumePrimary;
        return out;
    }
    const bool fits_guest_token_cap =
        (total_tokens <= static_cast<size_t>(SessionParkingPolicy::kGuestMaxTotalTokens));
    ToolWaitArbitrator::IncomingRequest req;
    req.session_id = session_id;
    req.label = session_id;
    req.priority = is_guest_eligible ? SessionPriorityClass::Background : SessionPriorityClass::Interactive;
    req.is_tool_continuation = false;
    req.is_guest_eligible = is_guest_eligible && fits_guest_token_cap;
    req.estimated_budget_bytes = estimated_budget_bytes;
    const auto ar = arb.admit_request(req, now_ms);
    out.decision = ar.decision;
    out.slot_id = ar.slot_id;
    out.slot_admitted = (ar.slot_id >= 0);
    out.protect_primary = ar.primary_protected;
    out.evicted_primary_bytes = ar.evicted_primary_bytes;
    // Only route genuinely small, guest-eligible requests (<= kGuestMaxTotalTokens) through
    // guest mode. Oversized or non-eligible requests fall through cleanly to ResumeParked /
    // StartNew, which park the primary losslessly without dropping the secondary's prefill.
    out.run_as_guest =
        (ar.decision == ArbitrateDecision::RunNonEvictingGuest) && fits_guest_token_cap;
    return out;
}

template <typename Eng, typename EvalPrefillFn>
inline void run_warm_prefill_once(
    Eng& eng,
    const std::vector<int32_t>& prompt_ids32,
    const std::vector<int64_t>& prompt_ids,
    const NemoChonkPrefillPlan& prefill_plan,
    const std::vector<int>& cache_breakpoints,
    bool boundary_cancel_only,
    const std::function<bool()>& cancel_check,
    EvalPrefillFn&& eval_prefill_fn,
    NemoChonkWarmResult& wres)
{
    const int suf_len = static_cast<int>(prompt_ids.size() - prefill_plan.eval_start);
    if (suf_len <= 0) {
        eng.capture_prefix_snapshot();
        if (!cache_breakpoints.empty()) {
            (void)eng.pin_prefix_boundaries(prompt_ids.data(), prompt_ids.size(), cache_breakpoints);
        }
        wres.committed_tokens = prompt_ids.size();
        return;
    }

    try {
        eval_prefill_fn(
            prompt_ids32.data() + prefill_plan.eval_start,
            prompt_ids.data() + prefill_plan.eval_start,
            suf_len,
            static_cast<int>(prefill_plan.eval_start),
            cancel_check,
            boundary_cancel_only);
        const size_t reused = static_cast<size_t>(std::max(0, eng.last_prefill_reused()));
        wres.prefix_hit_tokens = std::max(wres.prefix_hit_tokens, std::min(reused, prompt_ids.size()));
        wres.committed_tokens = prompt_ids.size();
        eng.capture_prefix_snapshot();
        if (!cache_breakpoints.empty()) {
            (void)eng.pin_prefix_boundaries(prompt_ids.data(), prompt_ids.size(), cache_breakpoints);
        }
    } catch (const NemoChonkCancelled&) {
        const size_t reused = static_cast<size_t>(std::max(0, eng.last_prefill_reused()));
        wres.prefix_hit_tokens = std::max(wres.prefix_hit_tokens, std::min(reused, prompt_ids.size()));
        if (boundary_cancel_only) {
            const int cur_i = eng.current_seq_len();
            const size_t committed = (cur_i > 0) ? static_cast<size_t>(cur_i) : 0;
            if (committed > 0) {
                eng.capture_prefix_snapshot();
                if (!cache_breakpoints.empty()) {
                    std::vector<int> done_bps;
                    for (int bp : cache_breakpoints) {
                        if (bp > 0 && static_cast<size_t>(bp) <= committed) {
                            done_bps.push_back(bp);
                        }
                    }
                    if (!done_bps.empty()) {
                        (void)eng.pin_prefix_boundaries(prompt_ids.data(), committed, done_bps);
                    }
                }
            }
            wres.committed_tokens = committed;
            wres.chunk_preempted = true;
            wres.cached = (committed > 0);
        }
        wres.aborted = true;
    }
}

template <typename EvalChunkFn, typename CaptureFn>
inline size_t run_chunk_granular_warm(
    size_t start_pos,
    size_t total_end,
    size_t chunk_size,
    const std::function<bool()>& cancel_check,
    EvalChunkFn&& eval_chunk,
    CaptureFn&& capture_boundary,
    WarmChunkPreemptGuard* out_guard = nullptr)
{
    WarmChunkPreemptGuard local_guard(chunk_size);
    WarmChunkPreemptGuard& g = out_guard ? *out_guard : local_guard;
    g.begin(start_pos, total_end);
    while (true) {
        if (cancel_check && cancel_check()) {
            g.request_cancel();
        }
        const size_t chunk_len = g.begin_next_chunk();
        if (chunk_len == 0) {
            break;
        }
        const size_t chunk_start = g.committed_end();
        const bool ok = eval_chunk(chunk_start, chunk_len);
        if (cancel_check && cancel_check()) {
            g.request_cancel();
        }
        const WarmChunkAction act = g.on_chunk_completed(chunk_len, ok);
        if (act == WarmChunkAction::CommitAndYield || act == WarmChunkAction::CommitAndFinish) {
            break;
        }
    }
    if (g.gdp_valid_at_boundary() && g.committed_end() > start_pos) {
        capture_boundary(g.committed_end());
    }
    return g.committed_end();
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

    // Queries cudaMemGetInfo ONLY at safe idle boundaries (startup before listen,
    // or engine thread after work finishes while TurnGate is still held and busy_ == false).
    // NEVER call from HTTP GET or SSE worker threads.
    void refresh_vram_snapshot() noexcept;
    CachedVramSnapshot cached_vram_snapshot() const noexcept {
        return decode_cached_vram(
            cached_vram_free_bytes_.load(std::memory_order_relaxed),
            cached_vram_total_bytes_.load(std::memory_order_relaxed));
    }

    // Runtime setter/getter for server-level pinned Slot-2 LoRA adapter (Sprint C /api/config hook).
    void set_pinned_lora(const std::string& name) {
        std::lock_guard<std::mutex> cfg_lk(cfg_mut_mtx_);
        {
            std::lock_guard<std::mutex> lk(pinned_lora_mtx_);
            pinned_lora_ = name;
        }
        auto rc = *rt_cfg_.load();
        rc.pinned_lora = name;
        rt_cfg_.store(std::move(rc));
    }
    std::string pinned_lora() const {
        std::lock_guard<std::mutex> lk(pinned_lora_mtx_);
        return pinned_lora_;
    }

    static bool guest_preempt_enabled() noexcept {
        const char* v = hf::env::get("NEFON_GUEST_PREEMPT");
        if (!v || v[0] == '\0') return false;
        return std::string(v) == "1" || std::string(v) == "true" || std::string(v) == "on";
    }

    static bool toolwait_preempt_enabled() noexcept {
        const char* v = hf::env::get("NEFON_TOOLWAIT_PREEMPT");
        if (!v || v[0] == '\0') return true;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0);
    }

    static uint64_t toolwait_ttl_ms_from_env() noexcept {
        const char* v = hf::env::get("NEFON_TOOLWAIT_TTL_MS");
        if (!v || v[0] == '\0') return kDefaultToolWaitTtlMs;
        char* end = nullptr;
        const unsigned long long ms = std::strtoull(v, &end, 10);
        if (end == v || ms == 0) return kDefaultToolWaitTtlMs;
        return static_cast<uint64_t>(std::clamp<unsigned long long>(ms, 1000ULL, 300000ULL));
    }

    static bool warm_chunk_preempt_enabled() noexcept {
        const char* v = hf::env::get("NEFON_WARM_CHUNK_PREEMPT");
        if (!v || v[0] == '\0') return true;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0);
    }

    static uint64_t scheduler_now_ms() noexcept {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    ToolWaitArbitrator::Status tool_wait_status() const noexcept {
        return tool_wait_arb_.status(scheduler_now_ms());
    }

    bool is_tool_wait_hot() const noexcept {
        return tool_wait_arb_.status(scheduler_now_ms()).tool_wait_hot;
    }

    void record_tool_wait_finish(uint64_t rid, std::string_view finish_reason) {
        std::string sess_key;
        bool was_guest = false;
        {
            std::lock_guard<std::mutex> lk(last_turn_sess_mtx_);
            auto it = last_turn_sess_.find(rid);
            if (it == last_turn_sess_.end()) return;
            sess_key = std::move(it->second.first);
            was_guest = it->second.second;
            last_turn_sess_.erase(it);
        }
        if (was_guest || !toolwait_preempt_enabled() || !is_tool_call_finish_reason(finish_reason)) {
            return;
        }
        (void)tool_wait_arb_.promote_to_tool_wait(sess_key, scheduler_now_ms(), toolwait_ttl_ms_from_env());
    }

    // Helper for preemptible /api/warm checks (exposed for unit tests).
    static bool should_preempt_warm(bool stop_requested, int waiting_real_requests, bool conn_closed) noexcept {
        return stop_requested || waiting_real_requests > 0 || conn_closed;
    }

    struct EffortResolution {
        std::string effective_effort;
        std::string header_value;
        int cap_think_budget = 0; // > 0 forces immediate ThinkBudget cap (e.g. 768 for "low")
    };

private:
    EffortResolution resolve_effort_for_request(
        const nlohmann::json& messages,
        const nlohmann::json& tools,
        ChatEncodeOptions& copts,
        int max_tokens,
        const std::string& eff_norm,
        const RuntimeConfig* rc = nullptr,
        std::optional<EffortSwitchMode> mode_override = std::nullopt);
    std::shared_ptr<const GrammarVocabIndex> ensure_grammar_vocab();
    const std::vector<int32_t>& ensure_nowait_tokens();

    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        const NemoChonkGenParams& params,
        const std::vector<int64_t>& gen_ids,
        uint64_t& rng_state,
        int32_t banned_tok = -1,
        int32_t banned_tok2 = -1,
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
        const std::function<bool(size_t)>& on_prefill_done = nullptr,
        uint64_t live_turn_seq = 0,
        const std::shared_ptr<const RuntimeConfig>& rc = nullptr,
        const std::string& client_name = {});

    NemoChonkWarmResult run_prefill_only(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        RequestPriority prio,
        const std::vector<int>& cache_breakpoints,
        const std::function<bool()>& cancel_check = nullptr,
        const std::string& lora_adapter = {},
        int lora_phase_override = -1);

    int effective_max_ctx() const;
    void save_clm_tier1_on_shutdown();
    struct ClmIngestJob {
        uint8_t scope_id = 0;
        std::string path;
        std::string rev;
        std::vector<int32_t> raw_tokens;
        std::vector<int32_t> esc_tokens;
    };

    void start_clm_save_worker();
    void stop_clm_save_worker();
    void trigger_clm_async_save();
    bool enqueue_clm_ingest_jobs(std::vector<ClmIngestJob> jobs, bool* shutting_down = nullptr);
    void process_clm_ingest_job(ClmIngestJob& job);

    NemoChonkEngine& engine_;
    const TekkenTokenizer& tok_;
    Mistral5ChatEncoder chat_;
    ServerConfig cfg_;
    std::string session_file_;
    int mtp_draft_k_ = 3;
    PriorityTurnGate turn_gate_;
    std::atomic<int> waiting_real_requests_{0};
    mutable std::mutex pinned_lora_mtx_;
    std::string pinned_lora_;
    std::atomic<float> slot0_saved_alpha_{1.0f};
    EffortLog effort_log_;
    std::string effort_log_path_;

    std::unique_ptr<ClmSidecar> clm_;
    ClmControlDenylist clm_denylist_;
    std::atomic<uint64_t> clm_draft_hits_{0};
    std::atomic<uint64_t> clm_draft_accepts_{0};
    std::atomic<uint64_t> clm_residual_fires_{0};
    std::atomic<uint64_t> clm_ingest_replaced_{0};
    std::atomic<int> clm_requests_since_save_{0};
    std::atomic<bool> clm_saved_on_stop_{false};
    bool clm_save_disabled_ = false;
    CostBasedDraftPlanner evict_planner_; // P2-4: persists learned costs across requests (turn_gate_ serialized)
    ClmWorkspaceIngestTracker clm_ingest_tracker_;
    std::mutex clm_save_mtx_;
    std::condition_variable clm_save_cv_;
    bool clm_save_pending_ = false;
    bool clm_save_stop_ = false;
    std::deque<ClmIngestJob> clm_ingest_queue_;
    std::thread clm_save_thread_;

    mutable std::mutex cfg_mut_mtx_;
    RuntimeConfigStore rt_cfg_;
    mutable ToolWaitArbitrator tool_wait_arb_;
    std::mutex last_turn_sess_mtx_;
    std::unordered_map<uint64_t, std::pair<std::string, bool>> last_turn_sess_;
    std::atomic<uint64_t> active_ctl_{0};      // (turn_seq << 2) | bits (1=abort, 2=close_think)
    std::atomic<uint64_t> active_turn_seq_{0};
    std::atomic<int> sse_viewers_{0};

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
    std::atomic<uint64_t> total_spec_verified_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_m1_steps_{0};
    std::atomic<uint64_t> total_think_forced_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<size_t> cached_vram_free_bytes_{0};
    std::atomic<size_t> cached_vram_total_bytes_{0};

    static deltaseam_service::DeltaSeamServiceConfig make_deltaseam_service_config() noexcept {
        auto cfg = deltaseam_service::DeltaSeamServiceConfig::from_env();
        if (const char* dir = hf::env::get("NEFON_DELTA_SEAM_DIR"); dir && dir[0] != '\0') {
            cfg.allowed_block_dir = dir;
        }
        return cfg;
    }

    PrefixHitTelemetry prefix_telemetry_;
    LiveTelemetry telemetry_;
    LiveSessionMonitor live_monitor_;
    LivingCoreApi living_core_;
    deltaseam_service::DeltaSeamService deltaseam_svc_{make_deltaseam_service_config()};
    GpuTelemetryMonitor gpu_telemetry_;
    std::atomic<void*> svr_ptr_{nullptr};
};

} // namespace nemochonk
} // namespace hf
