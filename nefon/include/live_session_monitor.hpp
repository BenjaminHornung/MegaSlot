#pragma once

#include "env_compat.hpp"
#include <json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {

// Lightweight, bounded, thread-safe live external-client session observer.
// Zero pinned SSE sockets: polled via non-blocking GET /api/live-session?since_seq=N.
// Controlled by MEGASLOT_UI_LIVE_MONITOR / NEFON_UI_LIVE_MONITOR (default true;
// when false, strips prompt/reasoning/content/tool-arg text while keeping numeric telemetry).
class LiveSessionMonitor {
public:
    static constexpr size_t kMaxTurns = 16;
    static constexpr size_t kMaxActiveTurns = 128;
    static constexpr size_t kMaxSessionIdBytes = 128;
    static constexpr size_t kMaxTrace = 48;
    static constexpr size_t kMaxTextBytes = 16384; // 16 KiB cap per text field
    static constexpr size_t kMaxToolCallsPerTurn = 16;
    static constexpr size_t kMaxIncomingTools = 16;
    static constexpr size_t kMaxSessionPromptEntries = 64;
    static constexpr size_t kMaxPromptsPerSession = 8;
    static constexpr size_t kMaxPromptTokensPerEntry = 262144;
    static constexpr size_t kMaxTotalRingTokens = 16u * 1024u * 1024u; // 64 MiB hard cap (int32_t)
    static constexpr size_t kMinTrackedPromptTokens = 4096;
    static constexpr size_t kFlushTokenThreshold = 8;
    static constexpr int64_t kFlushIntervalMs = 150;
    static constexpr double kDefaultPrefillA = 2.95e-4; // RX 7900 XTX Sprint B baseline (s/tok)
    static constexpr double kDefaultPrefillB = 2.4e-10; // RX 7900 XTX Sprint B quadratic term (s/tok^2)
    static constexpr double kDefaultTM1Ms = 6.98;       // RX 7900 XTX fallback M=1 step time (ms)

    struct PrefixXray {
        enum class Cause : uint8_t { None, ClientEdit, NoCheckpoint, Evicted, NewSession };
        Cause cause = Cause::None;
        int first_diff = -1;
        int reused = 0;
        int prompt = 0;
        float lost_s = 0.0f;
        std::string before; // +-12 decoded tokens; strictly empty when capture_text is off
        std::string after;  // +-12 decoded tokens; strictly empty when capture_text is off

        static const char* cause_name(Cause c) noexcept {
            switch (c) {
                case Cause::None:         return "ok";
                case Cause::ClientEdit:   return "client edit";
                case Cause::NoCheckpoint: return "no checkpoint";
                case Cause::Evicted:      return "evicted";
                case Cause::NewSession:   return "new session";
            }
            return "ok";
        }

        static const char* cause_code(Cause c) noexcept {
            switch (c) {
                case Cause::None:         return "none";
                case Cause::ClientEdit:   return "client_edit";
                case Cause::NoCheckpoint: return "no_checkpoint";
                case Cause::Evicted:      return "evicted";
                case Cause::NewSession:   return "new_session";
            }
            return "none";
        }

        bool is_bust() const noexcept {
            return cause == Cause::ClientEdit || cause == Cause::NoCheckpoint || cause == Cause::Evicted;
        }

        nlohmann::json to_json() const {
            return {
                {"cause", cause_code(cause)},
                {"cause_label", cause_name(cause)},
                {"first_diff", first_diff},
                {"reused", reused},
                {"prompt", prompt},
                {"lost_s", std::round(double(lost_s) * 100.0) / 100.0},
                {"before", before},
                {"after", after},
                {"is_bust", is_bust()}
            };
        }
    };

    struct LedgerRow {
        uint64_t turns = 0;
        uint64_t reused = 0;
        uint64_t prompt = 0;
        uint64_t out = 0;
        uint64_t mtp_accepted = 0;
        uint64_t clm_accepted = 0;
        double s_prefix = 0.0;
        double s_spec = 0.0;
    };

    struct ToolCallEntry {
        std::string name;
        std::string args_preview;
    };

    struct IncomingToolEntry {
        std::string name;
        size_t count = 1;
        size_t chars = 0;
    };

    struct QueuedRequestInfo {
        uint64_t req_id = 0;
        std::string session_id;
        std::string client;
        std::string effort;
        size_t queue_position = 0; // 1..N assigned in to_json() if 0
        double waiting_s = 0.0;
        size_t prompt_tokens = 0;
    };

    struct TurnSnapshot {
        uint64_t seq = 0;
        uint64_t req_id = 0;
        int slot_id = 0;
        int64_t ts_ms = 0;
        int64_t prefill_start_ms = 0;
        int64_t prefill_done_ms = 0;
        bool active = false;
        std::string phase = "idle"; // idle|queued|admitted|prefill|thinking|generating|tool_call|done
        std::string session_id;
        std::string client = "openai-api";
        std::string endpoint;
        std::string model;
        std::string effort;
        std::string active_lora;
        std::string prompt_preview;
        std::vector<IncomingToolEntry> incoming_tools;
        std::string reasoning;
        std::string content;
        std::vector<ToolCallEntry> tool_calls;
        size_t prompt_tokens = 0;
        size_t prev_prompt_tokens = 0;
        size_t prefix_hit = 0;
        size_t prefill_base_pos = 0;
        size_t prefill_done_toks = 0;
        size_t prefill_total_toks = 0;
        bool has_explicit_prefill_progress = false;
        bool pending_prefill_input = false;
        size_t reasoning_tokens = 0;
        size_t answer_tokens = 0;
        size_t spec_verified = 0;
        size_t spec_accepted = 0;
        double prefill_tps = 0.0;
        double live_decode_tps = 0.0;
        double spec_accept_pct = 0.0;
        double clm_hit_pct = 0.0;
        std::string finish_reason;
        std::string loop_guard_reason;
        std::string loop_guard_detail;
        bool loop_guard_alert = false;
        bool think_open = false;
        bool think_closed = false;
        bool is_linear_followup = false;
        std::string session_key;
        bool has_xray = false;
        PrefixXray xray;
    };

    struct TraceEntry {
        uint64_t seq = 0;
        int64_t ts_ms = 0;
        std::string ts_str;
        std::string tag;
        std::string detail;
        std::string metric;
        std::string status = "ok"; // ok|warn|alert|info
    };

    struct CircuitBreakerState {
        std::string status = "ok"; // ok|warn|alert
        std::string detail = "OK";
    };

    struct CircuitBreakers {
        CircuitBreakerState prefix_bust;
        CircuitBreakerState ctx_rot;
        CircuitBreakerState mtp_collapse;
        CircuitBreakerState loop_warn;
    };

    struct BeginTurnInfo {
        uint64_t req_id = 0;
        int slot_id = 0;
        std::string session_id;
        std::string client;
        std::string endpoint;
        std::string model;
        std::string effort;
        std::string active_lora;
        std::string prompt_preview;
        std::vector<IncomingToolEntry> incoming_tools;
        size_t prompt_tokens = 0;
        bool is_linear_followup = true;
        bool starts_in_think = false;
        std::string session_key;
    };

    // Per-request uncontended batch buffer for zero-overhead decode hot-path updates.
    struct StreamBatch {
        LiveSessionMonitor* mon = nullptr;
        uint64_t turn_seq = 0;
        std::string pending_reasoning;
        std::string pending_content;
        size_t pending_reasoning_toks = 0;
        size_t pending_answer_toks = 0;
        size_t pending_total_toks = 0;
        size_t pending_spec_verified = 0;
        size_t pending_spec_accepted = 0;
        int64_t last_flush_ms = 0;

        StreamBatch() = default;
        StreamBatch(LiveSessionMonitor* m, uint64_t seq)
            : mon(m), turn_seq(seq), last_flush_ms(now_ms()) {}

        void push(std::string_view reasoning_delta,
                  std::string_view content_delta,
                  size_t n_reasoning_toks,
                  size_t n_answer_toks,
                  bool force = false,
                  size_t n_spec_verified = 0,
                  size_t n_spec_accepted = 0) {
            if (!mon || turn_seq == 0) return;
            const bool head_cap = read_head_cap_env();
            if (!reasoning_delta.empty()) {
                if (head_cap) append_capped_utf8(pending_reasoning, reasoning_delta, kMaxTextBytes);
                else append_tail_utf8(pending_reasoning, reasoning_delta, kMaxTextBytes);
            }
            if (!content_delta.empty()) {
                if (head_cap) append_capped_utf8(pending_content, content_delta, kMaxTextBytes);
                else append_tail_utf8(pending_content, content_delta, kMaxTextBytes);
            }
            pending_reasoning_toks += n_reasoning_toks;
            pending_answer_toks += n_answer_toks;
            pending_total_toks += (n_reasoning_toks + n_answer_toks);
            pending_spec_verified += n_spec_verified;
            pending_spec_accepted += n_spec_accepted;

            const int64_t tnow = now_ms();
            if (force || pending_total_toks >= kFlushTokenThreshold || (tnow - last_flush_ms) >= kFlushIntervalMs) {
                flush(tnow);
            }
        }

        void push_spec(size_t n_spec_verified, size_t n_spec_accepted, bool force = false) {
            if (!mon || turn_seq == 0 || (n_spec_verified == 0 && n_spec_accepted == 0)) return;
            pending_spec_verified += n_spec_verified;
            pending_spec_accepted += n_spec_accepted;
            const int64_t tnow = now_ms();
            if (force || (tnow - last_flush_ms) >= kFlushIntervalMs) {
                flush(tnow);
            }
        }

        void flush(int64_t tnow = 0) {
            if (!mon || turn_seq == 0) return;
            if (pending_total_toks == 0 && pending_reasoning.empty() && pending_content.empty() &&
                pending_spec_verified == 0 && pending_spec_accepted == 0) return;
            if (tnow == 0) tnow = now_ms();
            mon->append_stream_delta(
                turn_seq,
                pending_reasoning,
                pending_content,
                pending_reasoning_toks,
                pending_answer_toks,
                pending_spec_verified,
                pending_spec_accepted);
            pending_reasoning.clear();
            pending_content.clear();
            pending_reasoning_toks = 0;
            pending_answer_toks = 0;
            pending_total_toks = 0;
            pending_spec_verified = 0;
            pending_spec_accepted = 0;
            last_flush_ms = tnow;
        }
    };

    // RAII scope guard guaranteeing active turns are always finished on cancel, abort, or throw.
    class TurnGuard {
    public:
        TurnGuard() = default;
        TurnGuard(LiveSessionMonitor* mon, uint64_t seq, std::string reason = "cancelled") noexcept
            : mon_(mon), seq_(seq), reason_(std::move(reason)) {}
        ~TurnGuard() {
            if (mon_ && seq_ > 0) {
                mon_->finish_turn_if_active(seq_, reason_);
            }
        }
        TurnGuard(const TurnGuard&) = delete;
        TurnGuard& operator=(const TurnGuard&) = delete;
        TurnGuard(TurnGuard&& o) noexcept : mon_(o.mon_), seq_(o.seq_), reason_(std::move(o.reason_)) {
            o.mon_ = nullptr;
            o.seq_ = 0;
        }
        TurnGuard& operator=(TurnGuard&& o) noexcept {
            if (this != &o) {
                if (mon_ && seq_ > 0) mon_->finish_turn_if_active(seq_, reason_);
                mon_ = o.mon_;
                seq_ = o.seq_;
                reason_ = std::move(o.reason_);
                o.mon_ = nullptr;
                o.seq_ = 0;
            }
            return *this;
        }
        void set_reason(std::string reason) { reason_ = std::move(reason); }
        void dismiss() noexcept { mon_ = nullptr; seq_ = 0; }
    private:
        LiveSessionMonitor* mon_ = nullptr;
        uint64_t seq_ = 0;
        std::string reason_;
    };

    LiveSessionMonitor()
        : capture_text_(read_capture_text_env()),
          head_cap_(read_head_cap_env()) {}

    static bool read_head_cap_env() {
        const char* v = hf::env::get("NEFON_MONITOR_HEAD_CAP");
        if (!v || v[0] == '\0') return false;
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return (s == "1" || s == "true" || s == "on" || s == "yes");
    }

    void set_max_context(size_t max_ctx) noexcept {
        max_context_.store(max_ctx, std::memory_order_release);
    }

    size_t max_context() const noexcept {
        return max_context_.load(std::memory_order_acquire);
    }

    void set_max_batch_slots(int slots) noexcept {
        max_batch_slots_.store(std::max(1, slots), std::memory_order_release);
    }

    int max_batch_slots() const noexcept {
        return max_batch_slots_.load(std::memory_order_acquire);
    }

    static std::string sanitize_session_id(std::string_view raw) {
        size_t lo = 0;
        size_t hi = raw.size();
        while (lo < hi && static_cast<unsigned char>(raw[lo]) <= ' ') ++lo;
        while (hi > lo && static_cast<unsigned char>(raw[hi - 1]) <= ' ') --hi;
        std::string out;
        out.reserve(std::min<size_t>(hi - lo, kMaxSessionIdBytes));
        for (size_t i = lo; i < hi && out.size() < kMaxSessionIdBytes; ++i) {
            const unsigned char ch = static_cast<unsigned char>(raw[i]);
            if (ch >= 0x20u && ch <= 0x7Eu) {
                out.push_back(static_cast<char>(ch));
            }
        }
        return out;
    }

    static bool read_capture_text_env() {
        const char* v = hf::env::get("NEFON_UI_LIVE_MONITOR");
        if (!v || v[0] == '\0') return true;
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "false" || s == "off" || s == "no") return false;
        return true;
    }

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static std::string format_hms(int64_t ts_ms) {
        const std::time_t tt = static_cast<std::time_t>(ts_ms / 1000);
        std::tm tm_buf{};
#if defined(_WIN32)
        localtime_s(&tm_buf, &tt);
#else
        localtime_r(&tt, &tm_buf);
#endif
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d",
                      tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
        return std::string(buf);
    }

    // UTF-8 safe byte-length cap so truncated strings are always valid JSON.
    static std::string cap_utf8(std::string_view s, size_t max_bytes = kMaxTextBytes) {
        if (s.size() <= max_bytes) return std::string(s);
        size_t cut = max_bytes;
        while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) {
            --cut;
        }
        return std::string(s.substr(0, cut));
    }

    static std::string append_capped_utf8(std::string& dst, std::string_view delta, size_t max_bytes = kMaxTextBytes) {
        if (delta.empty() || dst.size() >= max_bytes) return dst;
        const size_t avail = max_bytes - dst.size();
        if (delta.size() <= avail) {
            dst.append(delta.data(), delta.size());
        } else {
            size_t cut = avail;
            while (cut > 0 && (static_cast<unsigned char>(delta[cut]) & 0xC0u) == 0x80u) {
                --cut;
            }
            dst.append(delta.data(), cut);
        }
        return dst;
    }

    // UTF-8 safe sliding tail window: retains the most recent `max_bytes` bytes.
    static std::string cap_tail_utf8(std::string_view s, size_t max_bytes = kMaxTextBytes) {
        if (s.size() <= max_bytes) return std::string(s);
        size_t start = s.size() - max_bytes;
        while (start < s.size() && (static_cast<unsigned char>(s[start]) & 0xC0u) == 0x80u) {
            ++start;
        }
        return std::string(s.substr(start));
    }

    static std::string append_tail_utf8(std::string& dst, std::string_view delta, size_t max_bytes = kMaxTextBytes) {
        if (delta.empty() || max_bytes == 0) return dst;
        if (delta.size() >= max_bytes) {
            dst = cap_tail_utf8(delta, max_bytes);
            return dst;
        }
        dst.append(delta.data(), delta.size());
        if (dst.size() > max_bytes) {
            size_t start = dst.size() - max_bytes;
            while (start < dst.size() && (static_cast<unsigned char>(dst[start]) & 0xC0u) == 0x80u) {
                ++start;
            }
            dst.erase(0, start);
        }
        return dst;
    }

    static std::string lower_ascii(std::string_view s) {
        std::string out(s);
        for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    static std::string detect_client_name(std::string_view x_client,
                                          std::string_view user_agent,
                                          std::string_view endpoint) {
        const auto match_token = [](const std::string& hay) -> std::string {
            if (hay.find("megaslot-chat") != std::string::npos || hay.find("megaslot-web") != std::string::npos)
                return "megaslot-chat";
            if (hay.find("claude-code") != std::string::npos || hay.find("claude code") != std::string::npos ||
                hay.find("claude-cli") != std::string::npos || hay.find("anthropic-cli") != std::string::npos)
                return "claude-code";
            if (hay.find("cursor") != std::string::npos)
                return "cursor";
            if (hay == "pi" || hay.find("pi/") != std::string::npos ||
                hay.find("pi-coding") != std::string::npos || hay.find("pi-agent") != std::string::npos ||
                hay.find("pi ") != std::string::npos)
                return "pi";
            return {};
        };

        if (!x_client.empty()) {
            const std::string lx = lower_ascii(x_client);
            if (auto m = match_token(lx); !m.empty()) return m;
            // Respect explicit sanitized header value.
            std::string clean;
            clean.reserve(std::min<size_t>(x_client.size(), 32));
            for (char c : x_client) {
                if (clean.size() >= 32) break;
                if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') {
                    clean.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                }
            }
            if (!clean.empty()) return clean;
        }
        if (!user_agent.empty()) {
            if (auto m = match_token(lower_ascii(user_agent)); !m.empty()) return m;
        }
        if (endpoint.find("/v1/messages") != std::string_view::npos) return "anthropic-api";
        return "openai-api";
    }

    static std::string extract_text_from_content(const nlohmann::json& content) {
        if (content.is_string()) return content.get<std::string>();
        if (!content.is_array()) return {};
        std::string out;
        for (const auto& blk : content) {
            if (!blk.is_object()) continue;
            if (blk.value("type", "") == "text" && blk.contains("text") && blk["text"].is_string()) {
                if (!out.empty()) out.push_back('\n');
                out += blk["text"].get<std::string>();
                if (out.size() >= kMaxTextBytes) break;
            }
        }
        return cap_utf8(out, kMaxTextBytes);
    }

    static std::string extract_prompt_preview(const nlohmann::json& messages) {
        if (!messages.is_array()) return {};
        for (size_t i = messages.size(); i-- > 0;) {
            const auto& m = messages[i];
            if (!m.is_object()) continue;
            if (m.value("role", "") == "user" && m.contains("content")) {
                std::string txt = extract_text_from_content(m["content"]);
                if (!txt.empty()) return cap_utf8(txt, 2048);
            }
        }
        return {};
    }

    static std::vector<IncomingToolEntry> extract_incoming_tools(const nlohmann::json& messages) {
        std::vector<IncomingToolEntry> out;
        if (!messages.is_array()) return out;
        std::unordered_map<std::string, size_t> id_to_idx;
        std::unordered_map<std::string, std::string> tool_use_names;

        const size_t start = (messages.size() > 24) ? (messages.size() - 24) : 0;
        for (size_t i = start; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (!m.is_object()) continue;
            const std::string role = m.value("role", "");
            if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    const std::string id = tc.value("id", "");
                    if (tc.contains("function") && tc["function"].is_object()) {
                        const std::string nm = tc["function"].value("name", "");
                        if (!id.empty() && !nm.empty()) tool_use_names[id] = nm;
                    }
                }
            }
            if (role == "tool") {
                std::string nm = m.value("name", "");
                if (nm.empty()) {
                    const std::string tcid = m.value("tool_call_id", "");
                    if (auto it = tool_use_names.find(tcid); it != tool_use_names.end()) nm = it->second;
                }
                if (nm.empty()) nm = "tool_result";
                size_t chars = 0;
                if (m.contains("content")) {
                    if (m["content"].is_string()) chars = m["content"].get<std::string>().size();
                    else chars = m["content"].dump().size();
                }
                if (auto it = id_to_idx.find(nm); it != id_to_idx.end()) {
                    out[it->second].count += 1;
                    out[it->second].chars += chars;
                } else if (out.size() < kMaxIncomingTools) {
                    id_to_idx[nm] = out.size();
                    out.push_back(IncomingToolEntry{nm, 1, chars});
                }
            } else if (m.contains("content") && m["content"].is_array()) {
                for (const auto& blk : m["content"]) {
                    if (!blk.is_object()) continue;
                    const std::string bt = blk.value("type", "");
                    if (bt == "tool_use") {
                        const std::string id = blk.value("id", "");
                        const std::string nm = blk.value("name", "");
                        if (!id.empty() && !nm.empty()) tool_use_names[id] = nm;
                    } else if (bt == "tool_result") {
                        std::string nm = "tool_result";
                        const std::string tuid = blk.value("tool_use_id", "");
                        if (auto it = tool_use_names.find(tuid); it != tool_use_names.end()) nm = it->second;
                        size_t chars = blk.contains("content")
                            ? (blk["content"].is_string() ? blk["content"].get<std::string>().size() : blk["content"].dump().size())
                            : 0;
                        if (auto it = id_to_idx.find(nm); it != id_to_idx.end()) {
                            out[it->second].count += 1;
                            out[it->second].chars += chars;
                        } else if (out.size() < kMaxIncomingTools) {
                            id_to_idx[nm] = out.size();
                            out.push_back(IncomingToolEntry{nm, 1, chars});
                        }
                    }
                }
            }
        }
        return out;
    }

    // Returns true for divider/ruler runs made of one repeated non-whitespace char
    // (e.g., "----", "====", "####", "    ", or "// --------...").
    static bool is_single_char_run(std::string_view s) noexcept {
        size_t counts[256] = {};
        size_t non_ws = 0;
        size_t distinct = 0;
        size_t max_count = 0;
        for (unsigned char c : s) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            ++non_ws;
            if (counts[c] == 0) ++distinct;
            ++counts[c];
            if (counts[c] > max_count) max_count = counts[c];
        }
        if (non_ws == 0 || distinct <= 1) return true;
        return (max_count * 100 >= non_ws * 85);
    }

    // Detects high line/chunk repetition (looping) inside text or reasoning.
    static bool has_repetition_loop(std::string_view text) {
        if (text.size() < 240) return false;
        // 1. Check repeated trailing 48-byte chunk (>= 4 occurrences in last 1024 bytes).
        const size_t tail_len = std::min<size_t>(text.size(), 1024);
        const std::string_view tail = text.substr(text.size() - tail_len);
        constexpr size_t kChunk = 48;
        if (tail.size() >= kChunk * 4) {
            const std::string_view needle = tail.substr(tail.size() - kChunk);
            if (!is_single_char_run(needle)) {
                size_t count = 0;
                size_t pos = 0;
                while ((pos = tail.find(needle, pos)) != std::string_view::npos) {
                    ++count;
                    pos += kChunk / 2;
                    if (count >= 4) return true;
                }
            }
        }
        // 2. Check identical non-trivial lines repeated >= 5 times in the tail.
        std::unordered_map<std::string_view, int> line_counts;
        size_t i = 0;
        while (i < tail.size()) {
            size_t nl = tail.find('\n', i);
            std::string_view line = (nl == std::string_view::npos) ? tail.substr(i) : tail.substr(i, nl - i);
            while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r'))
                line.remove_prefix(1);
            while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r'))
                line.remove_suffix(1);
            if (line.size() >= 18 && !is_single_char_run(line)) {
                if (++line_counts[line] >= 5) return true;
            }
            if (nl == std::string_view::npos) break;
            i = nl + 1;
        }
        return false;
    }

    static int local_day_key(int64_t ts_ms = 0) noexcept {
        if (ts_ms <= 0) ts_ms = now_ms();
        const std::time_t tt = static_cast<std::time_t>(ts_ms / 1000);
        std::tm tm_buf{};
#if defined(_WIN32)
        localtime_s(&tm_buf, &tt);
#else
        localtime_r(&tt, &tm_buf);
#endif
        return (tm_buf.tm_year + 1900) * 10000 + (tm_buf.tm_mon + 1) * 100 + tm_buf.tm_mday;
    }

    static std::string format_day_key(int day_key) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                      day_key / 10000, (day_key / 100) % 100, day_key % 100);
        return std::string(buf);
    }

    static std::string format_commas(int v) {
        if (v < 0) return std::to_string(v);
        std::string s = std::to_string(v);
        std::string out;
        out.reserve(s.size() + s.size() / 3);
        for (size_t i = 0; i < s.size(); ++i) {
            if (i > 0 && (s.size() - i) % 3 == 0) out.push_back(',');
            out.push_back(s[i]);
        }
        return out;
    }

    static std::string format_xray_banner(const PrefixXray& x) {
        if (!x.is_bust()) return {};
        char lost_buf[32];
        std::snprintf(lost_buf, sizeof(lost_buf), "%.1f s", double(x.lost_s));
        std::string s = "BUST @ tok " + format_commas(std::max(0, x.first_diff)) +
                        " · " + PrefixXray::cause_name(x.cause);
        if (!x.before.empty() || !x.after.empty()) {
            s += " · \"" + x.before + "\" → \"" + x.after + "\"";
        }
        s += " · ";
        s += lost_buf;
        return s;
    }

    static CircuitBreakers evaluate_circuit_breakers(const TurnSnapshot* t,
                                                     size_t live_seq_len,
                                                     size_t max_context = 0,
                                                     const CircuitBreakerState* latched_prefix_bust = nullptr) {
        CircuitBreakers cb;
        cb.prefix_bust = {"ok", "OK"};
        cb.ctx_rot = {"ok", "OK"};
        cb.mtp_collapse = {"ok", "OK"};
        cb.loop_warn = {"ok", "OK"};

        const size_t ctx_warn_thresh = (max_context > 0) ? ((max_context * 70u) / 100u) : 65536u;
        const size_t ctx_alert_thresh = (max_context > 0) ? ((max_context * 88u) / 100u) : 81920u;

        if (live_seq_len >= ctx_alert_thresh) {
            cb.ctx_rot.status = "alert";
            cb.ctx_rot.detail = "ctx=" + std::to_string(live_seq_len) + " (>=" + std::to_string(ctx_alert_thresh) + ")";
        } else if (live_seq_len >= ctx_warn_thresh) {
            cb.ctx_rot.status = "warn";
            cb.ctx_rot.detail = "ctx=" + std::to_string(live_seq_len) + " (>=" + std::to_string(ctx_warn_thresh) + ")";
        }

        if (latched_prefix_bust && latched_prefix_bust->status != "ok") {
            cb.prefix_bust = *latched_prefix_bust;
        }

        if (!t) return cb;

        // 1. PREFIX_BUST: driven by PrefixXray cause when available (never false-alarms on new sessions or clean append-only turns).
        if (!latched_prefix_bust || latched_prefix_bust->status == "ok") {
            if (t->has_xray) {
                cb.prefix_bust = breaker_from_xray(t->xray);
            } else if (t->is_linear_followup && t->prompt_tokens > 8192 && (t->prefill_done_ms > 0 || !t->active)) {
                const size_t hit = std::min(t->prefix_hit, t->prompt_tokens);
                const size_t uncached = t->prompt_tokens - hit;
                const double ratio = double(hit) / double(t->prompt_tokens);
                const bool new_session = (hit == 0 && t->prev_prompt_tokens == 0);
                const bool append_only = (t->prev_prompt_tokens > 0 && hit + 256 >= t->prev_prompt_tokens);
                if (new_session) {
                    cb.prefix_bust.status = "ok";
                    cb.prefix_bust.detail = "new session";
                } else if (append_only) {
                    cb.prefix_bust.status = "ok";
                    cb.prefix_bust.detail = "append-only";
                } else if (uncached > 32768) {
                    cb.prefix_bust.status = "alert";
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "uncached=%zu (%.1f%% hit)", uncached, ratio * 100.0);
                    cb.prefix_bust.detail = buf;
                } else if (ratio < 0.95) {
                    cb.prefix_bust.status = "warn";
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "hit=%.1f%% (<95%%)", ratio * 100.0);
                    cb.prefix_bust.detail = buf;
                }
            }
        }

        // Also check turn prompt+out for ctx_rot if live_seq_len wasn't larger.
        const size_t turn_ctx = t->prompt_tokens + t->reasoning_tokens + t->answer_tokens;
        if (turn_ctx >= ctx_alert_thresh) {
            cb.ctx_rot.status = "alert";
            cb.ctx_rot.detail = "ctx=" + std::to_string(turn_ctx) + " (>=" + std::to_string(ctx_alert_thresh) + ")";
        } else if (turn_ctx >= ctx_warn_thresh && cb.ctx_rot.status == "ok") {
            cb.ctx_rot.status = "warn";
            cb.ctx_rot.detail = "ctx=" + std::to_string(turn_ctx) + " (>=" + std::to_string(ctx_warn_thresh) + ")";
        }

        // 3. MTP_COLLAPSE: over >= 16 verified tokens, warn < 0.45, alert < 0.32
        if (t->spec_verified >= 16) {
            const double acc = double(t->spec_accepted) / double(t->spec_verified);
            if (acc < 0.32) {
                cb.mtp_collapse.status = "alert";
                char buf[64];
                std::snprintf(buf, sizeof(buf), "accept=%.1f%% (<32%%)", acc * 100.0);
                cb.mtp_collapse.detail = buf;
            } else if (acc < 0.45) {
                cb.mtp_collapse.status = "warn";
                char buf[64];
                std::snprintf(buf, sizeof(buf), "accept=%.1f%% (<45%%)", acc * 100.0);
                cb.mtp_collapse.detail = buf;
            }
        }

        // 4. LOOP_WARN: high repetition, finish_reason == "length", or unclosed [THINK] runaway
        if (t->finish_reason == "length") {
            cb.loop_warn.status = "warn";
            cb.loop_warn.detail = "finish_reason=length";
        }
        if (t->think_open && !t->think_closed && t->reasoning_tokens >= 4096) {
            cb.loop_warn.status = (t->reasoning_tokens >= 8192) ? "alert" : "warn";
            cb.loop_warn.detail = "unclosed [THINK] (" + std::to_string(t->reasoning_tokens) + "t)";
        }
        if (has_repetition_loop(t->content) || has_repetition_loop(t->reasoning)) {
            cb.loop_warn.status = "alert";
            cb.loop_warn.detail = "high text repetition detected";
        }
        if (!t->loop_guard_reason.empty()) {
            const bool want_alert = t->loop_guard_alert;
            if (want_alert || cb.loop_warn.status != "alert") {
                cb.loop_warn.status = want_alert ? "alert" : "warn";
                cb.loop_warn.detail = t->loop_guard_detail.empty()
                    ? ("guard=" + t->loop_guard_reason)
                    : (t->loop_guard_reason + " (" + t->loop_guard_detail + ")");
            }
        }

        return cb;
    }

    static void strip_xray_snippets_inplace(std::string& s) {
        const std::string_view start_marker = " · \"";
        const std::string_view end_marker = "\" · ";
        const size_t p0 = s.find(start_marker);
        if (p0 == std::string::npos) return;
        const size_t p1 = s.rfind(end_marker);
        if (p1 != std::string::npos && p1 >= p0 + start_marker.size()) {
            s.erase(p0, (p1 + 1) - p0);
        } else {
            s.erase(p0);
        }
    }

    void set_capture_text(bool enabled) {
        capture_text_.store(enabled, std::memory_order_release);
        if (!enabled) {
            std::lock_guard<std::mutex> lk(mtx_);
            auto strip_turn = [](TurnSnapshot& t) {
                t.prompt_preview.clear();
                t.reasoning.clear();
                t.content.clear();
                for (auto& tc : t.tool_calls) tc.args_preview.clear();
                for (auto& it : t.incoming_tools) it.chars = 0;
                t.xray.before.clear();
                t.xray.after.clear();
            };
            for (auto& [_, t] : active_turns_) strip_turn(t);
            for (auto& t : turns_) strip_turn(t);
            for (auto& [_, ss] : last_prompt_by_session_) {
                strip_xray_snippets_inplace(ss.latched_bust.detail);
            }
            for (auto& tr : trace_) {
                if (tr.tag == "XRAY") {
                    strip_xray_snippets_inplace(tr.detail);
                }
            }
            notify_update_locked();
        }
    }

    bool capture_text() const {
        return capture_text_.load(std::memory_order_acquire);
    }

    uint64_t begin_turn(const BeginTurnInfo& info) {
        const bool keep_text = capture_text_.load(std::memory_order_acquire);
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t seq = ++next_seq_;

        TurnSnapshot ts;
        ts.seq = seq;
        ts.req_id = info.req_id;
        ts.slot_id = std::max(0, info.slot_id);
        ts.ts_ms = tnow;
        ts.prefill_start_ms = 0;
        ts.active = true;
        ts.phase = "queued";
        ts.session_id = sanitize_session_id(info.session_id);
        ts.client = info.client.empty() ? "openai-api" : info.client;
        ts.endpoint = info.endpoint;
        ts.model = info.model;
        ts.effort = info.effort;
        ts.active_lora = info.active_lora;
        ts.prompt_tokens = info.prompt_tokens;
        ts.prefill_base_pos = 0;
        ts.prefill_done_toks = 0;
        ts.prefill_total_toks = info.prompt_tokens;
        ts.has_explicit_prefill_progress = false;
        const std::string default_sess_key = ts.session_id.empty()
            ? (ts.client + "|" + ts.endpoint)
            : (ts.client + "|" + ts.endpoint + "|" + ts.session_id);
        const std::string sess_key = info.session_key.empty() ? default_sess_key : info.session_key;
        ts.session_key = sess_key;
        if (auto it = last_prompt_by_session_.find(sess_key); it != last_prompt_by_session_.end()) {
            ts.prev_prompt_tokens = it->second.prompt_tokens;
        }
        // Ignore small side/guest calls (e.g. title generation) so they cannot mask a large prefix bust,
        // and bound the map at kMaxSessionPromptEntries evicting the oldest entry.
        if (info.prompt_tokens >= kMinTrackedPromptTokens && info.is_linear_followup) {
            SessionState& ss = touch_or_create_session_locked(sess_key, seq);
            ss.prompt_tokens = info.prompt_tokens;
            ss.last_seq = seq;
        }
        ts.is_linear_followup = info.is_linear_followup;
        ts.think_open = info.starts_in_think;
        if (keep_text) {
            ts.prompt_preview = cap_utf8(info.prompt_preview, kMaxTextBytes);
            ts.incoming_tools = info.incoming_tools;
            if (ts.incoming_tools.size() > kMaxIncomingTools) {
                ts.incoming_tools.resize(kMaxIncomingTools);
            }
        } else {
            for (const auto& it : info.incoming_tools) {
                if (ts.incoming_tools.size() >= kMaxIncomingTools) break;
                ts.incoming_tools.push_back(IncomingToolEntry{it.name, it.count, 0});
            }
        }

        if (active_turns_.size() >= kMaxActiveTurns) {
            auto oldest = active_turns_.begin();
            for (auto it = active_turns_.begin(); it != active_turns_.end(); ++it) {
                if (it->first < oldest->first) oldest = it;
            }
            TurnSnapshot evicted = std::move(oldest->second);
            active_turns_.erase(oldest);
            evicted.active = false;
            evicted.phase = "done";
            if (evicted.finish_reason.empty()) evicted.finish_reason = "evicted";
            push_finished_locked(std::move(evicted));
        }
        active_turns_.emplace(seq, std::move(ts));

        add_trace_locked(tnow, "REQ", ts_tag_detail(info), std::to_string(info.prompt_tokens) + "t", "info");
        notify_update_locked();
        return seq;
    }

    void assign_slot(uint64_t turn_seq, int slot_id, bool mark_prefill = false) {
        if (turn_seq == 0) return;
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        auto ait = active_turns_.find(turn_seq);
        if (ait == active_turns_.end()) return;
        TurnSnapshot& t = ait->second;
        t.slot_id = std::max(0, slot_id);
        if (t.phase == "queued") {
            t.phase = mark_prefill ? "prefill" : "admitted";
            if (mark_prefill && t.prefill_start_ms == 0) {
                t.prefill_start_ms = tnow;
            }
        } else if (mark_prefill && t.phase == "admitted") {
            t.phase = "prefill";
            if (t.prefill_start_ms == 0) {
                t.prefill_start_ms = tnow;
            }
        }
        notify_update_locked();
    }

    void update_prefill_progress(uint64_t turn_seq,
                                 size_t done_toks,
                                 size_t total_toks = 0,
                                 size_t prefix_hit = 0,
                                 bool update_prefix_hit = false) {
        if (turn_seq == 0) return;
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        if (update_prefix_hit) {
            t->prefix_hit = std::min(prefix_hit, t->prompt_tokens);
            t->prefill_base_pos = t->prefix_hit;
        }
        if (total_toks > 0) {
            t->prefill_total_toks = total_toks;
        }
        t->prefill_done_toks = done_toks;
        t->has_explicit_prefill_progress = true;
        if (t->phase == "queued" || t->phase == "admitted") {
            t->phase = "prefill";
            if (t->prefill_start_ms == 0) t->prefill_start_ms = tnow;
        }
        notify_update_locked();
    }

    void record_token(uint64_t turn_seq,
                      std::string_view reasoning_delta,
                      std::string_view content_delta,
                      bool is_reasoning,
                      size_t n_tokens = 1) {
        append_stream_delta(
            turn_seq,
            reasoning_delta,
            content_delta,
            is_reasoning ? n_tokens : 0,
            is_reasoning ? 0 : n_tokens);
    }

    void record_spec_step(uint64_t turn_seq, size_t n_verified, size_t n_accepted) {
        if (turn_seq == 0 || (n_verified == 0 && n_accepted == 0)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        t->spec_verified += n_verified;
        t->spec_accepted += n_accepted;
        if (t->spec_verified > 0) {
            t->spec_accept_pct = std::min(100.0, (double(t->spec_accepted) / double(t->spec_verified)) * 100.0);
        }
        notify_update_locked();
    }

    // Record exact actual reused tokens from NemoChonkEngine::eval_prefill, compute PrefixXray
    // against this session's 8-prompt ring, recalibrate T(c,n) on cold prefills, and latch/clear
    // this session's PREFIX_BUST breaker.
    PrefixXray record_prefix_xray(uint64_t turn_seq,
                                  const int64_t* prompt_ids,
                                  size_t prompt_len,
                                  size_t actual_reused,
                                  bool checkpoint_evicted,
                                  const std::function<std::string(int64_t)>& decode_tok_fn = nullptr,
                                  double prefill_ms = 0.0) {
        const bool keep_text = capture_text_.load(std::memory_order_acquire);
        const int64_t tnow = now_ms();
        PrefixXray xr;
        xr.reused = static_cast<int>(std::min(actual_reused, prompt_len));
        xr.prompt = static_cast<int>(prompt_len);

        // Extract snippets outside the lock once we know diff position + matched prior tokens.
        std::vector<int32_t> before_ids;
        std::vector<int32_t> after_ids;
        std::string sess_key;
        bool should_decode = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            TurnSnapshot* t = find_turn_locked(turn_seq);
            if (!t) return xr;
            sess_key = t->session_key.empty() ? (t->client + "|" + t->endpoint) : t->session_key;
            t->prefix_hit = std::min(actual_reused, prompt_len);
            t->prefill_base_pos = t->prefix_hit;
            t->prefill_total_toks = (prompt_len > t->prefix_hit) ? (prompt_len - t->prefix_hit) : 0;

            if (actual_reused == 0 && prompt_len >= kMinTrackedPromptTokens && prefill_ms >= 50.0) {
                recalibrate_prefill_cost_locked(static_cast<double>(prompt_len), prefill_ms / 1000.0);
            }

            const bool is_tracked_turn = (prompt_len >= kMinTrackedPromptTokens && t->is_linear_followup && prompt_ids != nullptr);
            auto sit = last_prompt_by_session_.find(sess_key);
            if (!is_tracked_turn) {
                xr.cause = PrefixXray::Cause::None;
                xr.first_diff = -1;
                xr.lost_s = 0.0f;
            } else if (sit == last_prompt_by_session_.end() || sit->second.prompt_ring.empty()) {
                xr.cause = PrefixXray::Cause::NewSession;
                xr.first_diff = -1;
                xr.lost_s = 0.0f;
            } else {
                // Find the prior prompt with the largest LCP (tie-breaking toward most recent).
                size_t best_lcp = 0;
                const std::vector<int32_t>* best_prev = nullptr;
                for (auto rit = sit->second.prompt_ring.rbegin(); rit != sit->second.prompt_ring.rend(); ++rit) {
                    const auto& prev = *rit;
                    const size_t lim = std::min(prev.size(), prompt_len);
                    size_t lcp = 0;
                    if (prompt_ids) {
                        while (lcp < lim && prev[lcp] == static_cast<int32_t>(prompt_ids[lcp])) ++lcp;
                    }
                    if (!best_prev || lcp > best_lcp) {
                        best_lcp = lcp;
                        best_prev = &prev;
                    }
                }
                const size_t prev_len = best_prev ? best_prev->size() : 0;
                const size_t eff_reused = std::min(actual_reused, prompt_len);
                if (best_prev && best_lcp + 256u < prev_len) {
                    xr.cause = PrefixXray::Cause::ClientEdit;
                    xr.first_diff = static_cast<int>(best_lcp);
                    xr.lost_s = static_cast<float>(estimate_prefill_seconds_locked(best_lcp, prev_len));
                    if (keep_text && decode_tok_fn) {
                        const size_t b0 = (best_lcp > 12) ? (best_lcp - 12) : 0;
                        const size_t b1 = std::min(prev_len, best_lcp + 12);
                        before_ids.assign(best_prev->begin() + static_cast<ptrdiff_t>(b0),
                                          best_prev->begin() + static_cast<ptrdiff_t>(b1));
                        const size_t a0 = (best_lcp > 12) ? (best_lcp - 12) : 0;
                        const size_t a1 = std::min(prompt_len, best_lcp + 12);
                        for (size_t i = a0; i < a1; ++i) after_ids.push_back(static_cast<int32_t>(prompt_ids[i]));
                        should_decode = true;
                    }
                } else if (eff_reused + 256u < best_lcp) {
                    xr.cause = checkpoint_evicted ? PrefixXray::Cause::Evicted : PrefixXray::Cause::NoCheckpoint;
                    xr.first_diff = static_cast<int>(eff_reused);
                    xr.lost_s = static_cast<float>(estimate_prefill_seconds_locked(eff_reused, best_lcp));
                    if (keep_text && decode_tok_fn && best_prev) {
                        const size_t b0 = (eff_reused > 12) ? (eff_reused - 12) : 0;
                        const size_t b1 = std::min(best_prev->size(), eff_reused + 12);
                        before_ids.assign(best_prev->begin() + static_cast<ptrdiff_t>(b0),
                                          best_prev->begin() + static_cast<ptrdiff_t>(b1));
                        const size_t a0 = (eff_reused > 12) ? (eff_reused - 12) : 0;
                        const size_t a1 = std::min(prompt_len, eff_reused + 12);
                        for (size_t i = a0; i < a1; ++i) after_ids.push_back(static_cast<int32_t>(prompt_ids[i]));
                        should_decode = true;
                    }
                } else {
                    xr.cause = PrefixXray::Cause::None;
                    xr.first_diff = -1;
                    xr.lost_s = 0.0f;
                }
            }

            // Push tracked prompt into this session's bounded 8-prompt ring.
            if (is_tracked_turn) {
                SessionState& ss = touch_or_create_session_locked(sess_key, turn_seq);
                const size_t store_n = std::min(prompt_len, kMaxPromptTokensPerEntry);
                std::vector<int32_t> stored(store_n);
                for (size_t i = 0; i < store_n; ++i) stored[i] = static_cast<int32_t>(prompt_ids[i]);
                total_ring_tokens_ += stored.size();
                ss.prompt_ring.push_back(std::move(stored));
                while (ss.prompt_ring.size() > kMaxPromptsPerSession) {
                    total_ring_tokens_ -= ss.prompt_ring.front().size();
                    ss.prompt_ring.pop_front();
                }
                ss.prompt_tokens = prompt_len;
                ss.last_seq = turn_seq;
                prune_global_ring_locked(sess_key);

                // Latch/clear breaker per session key — only a clean turn on THIS session clears it!
                const CircuitBreakerState cb = breaker_from_xray(xr);
                if (xr.is_bust()) {
                    ss.latched_bust = cb;
                    ss.latched_seq = turn_seq;
                } else if (xr.cause == PrefixXray::Cause::None) {
                    ss.latched_bust = {"ok", "OK"};
                    ss.latched_seq = 0;
                }
            }

            t->has_xray = is_tracked_turn;
            if (is_tracked_turn) {
                t->xray = xr;
            } else {
                t->xray = PrefixXray{};
            }
        }

        if (should_decode && keep_text && decode_tok_fn) {
            auto decode_snippet = [&](const std::vector<int32_t>& ids) -> std::string {
                std::string s;
                s.reserve(ids.size() * 4);
                for (int32_t id : ids) {
                    s += decode_tok_fn(static_cast<int64_t>(id));
                    if (s.size() >= 192) break;
                }
                for (char& c : s) {
                    if (c == '\n' || c == '\r' || c == '\t') c = ' ';
                }
                return cap_utf8(s, 192);
            };
            xr.before = decode_snippet(before_ids);
            xr.after = decode_snippet(after_ids);
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            const bool keep_now = capture_text_.load(std::memory_order_acquire);
            if (!keep_now) {
                xr.before.clear();
                xr.after.clear();
            }
            TurnSnapshot* t = find_turn_locked(turn_seq);
            if (t && t->has_xray) {
                t->xray.before = xr.before;
                t->xray.after = xr.after;
            }
            if (xr.is_bust()) {
                add_trace_locked(tnow, "XRAY", format_xray_banner(xr),
                                 "-" + std::to_string(static_cast<int>(std::llround(double(xr.lost_s)))) + "s",
                                 (breaker_from_xray(xr).status));
            }
            notify_update_locked();
        }
        return xr;
    }

    void record_ledger_turn(const std::string& client,
                            uint64_t reused,
                            uint64_t prompt,
                            uint64_t out,
                            double decode_s,
                            double t_m1_ms = kDefaultTM1Ms,
                            uint64_t mtp_accepted = 0,
                            uint64_t clm_accepted = 0,
                            int override_day = -1) {
        const int day = (override_day >= 0) ? override_day : local_day_key();
        std::lock_guard<std::mutex> lk(mtx_);
        if (ledger_day_ != day) {
            today_.clear();
            ledger_day_ = day;
        }
        const std::string key = client.empty() ? "openai-api" : client;
        LedgerRow& row = today_[key];
        row.turns += 1;
        row.reused += reused;
        row.prompt += prompt;
        row.out += out;
        row.mtp_accepted += mtp_accepted;
        row.clm_accepted += clm_accepted;
        const double rd = static_cast<double>(reused);
        row.s_prefix += prefill_a_ * rd + prefill_b_ * rd * rd;
        const double eff_tm1 = (std::isfinite(t_m1_ms) && t_m1_ms > 0.1) ? t_m1_ms : kDefaultTM1Ms;
        row.s_spec += std::max(0.0, static_cast<double>(out) * eff_tm1 / 1000.0 - std::max(0.0, decode_s));
        notify_update_locked();
    }

    nlohmann::json ledger_json(int override_day = -1) const {
        const int day = (override_day >= 0) ? override_day : local_day_key();
        std::lock_guard<std::mutex> lk(mtx_);
        const bool same_day = (ledger_day_ == day);
        nlohmann::json clients = nlohmann::json::array();
        uint64_t tot_turns = 0, tot_reused = 0, tot_prompt = 0, tot_out = 0;
        uint64_t tot_mtp = 0, tot_clm = 0;
        double tot_sp = 0.0, tot_ss = 0.0;
        if (same_day) {
            for (const auto& [name, r] : today_) {
                const double hit_pct = (r.prompt > 0) ? (100.0 * double(r.reused) / double(r.prompt)) : 0.0;
                const uint64_t tot_acc = r.mtp_accepted + r.clm_accepted;
                const double s_spec_mtp = (tot_acc > 0) ? (r.s_spec * double(r.mtp_accepted) / double(tot_acc)) : r.s_spec;
                const double s_spec_clm = (tot_acc > 0) ? (r.s_spec * double(r.clm_accepted) / double(tot_acc)) : 0.0;
                clients.push_back({
                    {"client", name},
                    {"turns", r.turns},
                    {"reused", r.reused},
                    {"prompt", r.prompt},
                    {"out", r.out},
                    {"hit_pct", std::round(hit_pct * 10.0) / 10.0},
                    {"s_prefix", std::round(r.s_prefix * 100.0) / 100.0},
                    {"s_spec", std::round(r.s_spec * 100.0) / 100.0},
                    {"mtp_accepted", r.mtp_accepted},
                    {"clm_accepted", r.clm_accepted},
                    {"s_spec_mtp", std::round(s_spec_mtp * 100.0) / 100.0},
                    {"s_spec_clm", std::round(s_spec_clm * 100.0) / 100.0}
                });
                tot_turns += r.turns;
                tot_reused += r.reused;
                tot_prompt += r.prompt;
                tot_out += r.out;
                tot_mtp += r.mtp_accepted;
                tot_clm += r.clm_accepted;
                tot_sp += r.s_prefix;
                tot_ss += r.s_spec;
            }
        }
        const double tot_hit = (tot_prompt > 0) ? (100.0 * double(tot_reused) / double(tot_prompt)) : 0.0;
        return {
            {"date", format_day_key(day)},
            {"totals", {
                {"turns", tot_turns},
                {"reused", tot_reused},
                {"prompt", tot_prompt},
                {"out", tot_out},
                {"hit_pct", std::round(tot_hit * 10.0) / 10.0},
                {"s_prefix", std::round(tot_sp * 100.0) / 100.0},
                {"s_spec", std::round(tot_ss * 100.0) / 100.0},
                {"mtp_accepted", tot_mtp},
                {"clm_accepted", tot_clm}
            }},
            {"clients", std::move(clients)},
            {"prefill_model", {
                {"a_s_per_tok", prefill_a_},
                {"b_s_per_tok2", prefill_b_}
            }}
        };
    }

    double prefill_cost_a() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return prefill_a_;
    }
    double prefill_cost_b() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return prefill_b_;
    }
    double estimate_prefill_seconds(size_t c, size_t n) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return estimate_prefill_seconds_locked(c, n);
    }

    uint64_t version() const noexcept {
        return version_.load(std::memory_order_acquire);
    }

    void notify_update() {
        std::lock_guard<std::mutex> lk(mtx_);
        notify_update_locked();
    }

    void notify_stop() {
        std::lock_guard<std::mutex> lk(mtx_);
        version_.fetch_add(1, std::memory_order_release);
        update_cv_.notify_all();
    }

    // Waits until monitor version advances past `last_version`, `stop_flag` becomes true, or `timeout` elapses.
    bool wait_for_update(uint64_t last_version,
                         std::chrono::milliseconds timeout,
                         const std::atomic<bool>& stop_flag) {
        std::unique_lock<std::mutex> lk(mtx_);
        return update_cv_.wait_for(lk, timeout, [&]() {
            return stop_flag.load(std::memory_order_relaxed) ||
                   version_.load(std::memory_order_acquire) != last_version;
        });
    }

    void mark_prefill_base(uint64_t turn_seq, size_t prefix_hit, int64_t start_ms_override = 0,
                           bool pending_input = false) {
        const int64_t tnow = (start_ms_override > 0) ? start_ms_override : now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        t->phase = "prefill";
        t->prefix_hit = std::min(prefix_hit, t->prompt_tokens);
        t->prefill_base_pos = t->prefix_hit;
        t->prefill_done_toks = 0;
        t->pending_prefill_input = pending_input;
        t->prefill_total_toks = (t->prompt_tokens > t->prefix_hit) ? (t->prompt_tokens - t->prefix_hit - pending_input) : 0;
        t->has_explicit_prefill_progress = false;
        t->prefill_start_ms = tnow;
        notify_update_locked();
    }

    void mark_prefill_done(uint64_t turn_seq, size_t prefix_hit, double prefill_ms, bool starts_in_think = false,
                           bool pending_input = false) {
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        t->prefix_hit = std::min(prefix_hit, t->prompt_tokens);
        t->prefill_base_pos = t->prefix_hit;
        t->prefill_total_toks = (t->prompt_tokens > t->prefix_hit) ? (t->prompt_tokens - t->prefix_hit - pending_input) : 0;
        t->pending_prefill_input = pending_input;
        t->prefill_done_toks = t->prefill_total_toks;
        t->has_explicit_prefill_progress = true;
        t->prefill_done_ms = tnow;
        const size_t new_tok = t->prefill_total_toks;
        t->prefill_tps = (prefill_ms > 0.5 && new_tok > 0)
            ? (double(new_tok) / (prefill_ms / 1000.0))
            : 0.0;
        t->phase = starts_in_think ? "thinking" : "generating";
        if (starts_in_think) t->think_open = true;

        char metric[48];
        if (t->prompt_tokens > 0) {
            const double pct = (double(t->prefix_hit) / double(t->prompt_tokens)) * 100.0;
            std::snprintf(metric, sizeof(metric), "%.1f%%", pct);
            const std::string sess_key = t->session_key.empty() ? (t->client + "|" + t->endpoint) : t->session_key;
            if (!t->has_xray && t->is_linear_followup && t->prompt_tokens >= kMinTrackedPromptTokens) {
                const bool new_session = (t->prefix_hit == 0 && t->prev_prompt_tokens == 0);
                const bool append_only = (t->prev_prompt_tokens > 0 && t->prefix_hit + 256 >= t->prev_prompt_tokens);
                const size_t uncached = t->prompt_tokens - t->prefix_hit;
                CircuitBreakerState st_cb{"ok", "OK"};
                if (new_session) {
                    st_cb = {"ok", "new session"};
                } else if (append_only) {
                    st_cb = {"ok", "append-only"};
                } else if (t->prompt_tokens > 8192 && uncached > 32768) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "uncached=%zu (%.1f%% hit)", uncached, pct);
                    st_cb = {"alert", buf};
                } else if (t->prompt_tokens > 8192 && pct < 95.0) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "hit=%.1f%% (<95%%)", pct);
                    st_cb = {"warn", buf};
                }
                if (auto sit = last_prompt_by_session_.find(sess_key); sit != last_prompt_by_session_.end()) {
                    if (st_cb.status != "ok") {
                        sit->second.latched_bust = st_cb;
                        sit->second.latched_seq = turn_seq;
                    } else if (!new_session) {
                        sit->second.latched_bust = {"ok", "OK"};
                        sit->second.latched_seq = 0;
                    }
                }
            }
            const bool new_session = (t->prefix_hit == 0 && t->prev_prompt_tokens == 0);
            const bool append_only = (t->prev_prompt_tokens > 0 && t->prefix_hit + 256 >= t->prev_prompt_tokens);
            const std::string st = t->has_xray
                ? breaker_from_xray(t->xray).status
                : std::string((new_session || append_only)
                    ? "ok"
                    : ((t->prompt_tokens > 8192 && (t->prompt_tokens - t->prefix_hit) > 32768)
                        ? "alert"
                        : ((t->prompt_tokens > 8192 && pct < 95.0) ? "warn" : "ok")));
            add_trace_locked(tnow, "PREFIX",
                             std::to_string(t->prefix_hit) + "/" + std::to_string(t->prompt_tokens) + " hit",
                             metric, st);
        }
        notify_update_locked();
    }

    void append_stream_delta(uint64_t turn_seq,
                             std::string_view reasoning_delta,
                             std::string_view content_delta,
                             size_t n_reasoning_toks,
                             size_t n_answer_toks,
                             size_t n_spec_verified = 0,
                             size_t n_spec_accepted = 0) {
        const bool keep_text = capture_text_.load(std::memory_order_acquire);
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        if (keep_text) {
            if (head_cap_) {
                if (!reasoning_delta.empty()) append_capped_utf8(t->reasoning, reasoning_delta, kMaxTextBytes);
                if (!content_delta.empty()) append_capped_utf8(t->content, content_delta, kMaxTextBytes);
            } else {
                if (!reasoning_delta.empty()) append_tail_utf8(t->reasoning, reasoning_delta, kMaxTextBytes);
                if (!content_delta.empty()) append_tail_utf8(t->content, content_delta, kMaxTextBytes);
            }
        }
        t->reasoning_tokens += n_reasoning_toks;
        t->answer_tokens += n_answer_toks;
        if (n_spec_verified > 0 || n_spec_accepted > 0) {
            t->spec_verified += n_spec_verified;
            t->spec_accepted += n_spec_accepted;
            if (t->spec_verified > 0) {
                t->spec_accept_pct = std::min(100.0, (double(t->spec_accepted) / double(t->spec_verified)) * 100.0);
            }
        }
        if (n_reasoning_toks > 0 && n_answer_toks == 0) {
            t->think_open = true;
            if (t->phase != "tool_call") t->phase = "thinking";
        } else if (n_answer_toks > 0) {
            if (t->think_open) t->think_closed = true;
            if (t->phase != "tool_call") t->phase = "generating";
        }
        const size_t total_out = t->reasoning_tokens + t->answer_tokens;
        if (t->prefill_done_ms > 0 && tnow > t->prefill_done_ms && total_out > 1) {
            t->live_decode_tps = double(total_out - 1) / (double(tnow - t->prefill_done_ms) / 1000.0);
        }
        notify_update_locked();
    }

    void record_tool_call(uint64_t turn_seq, std::string_view name, std::string_view args_preview) {
        const bool keep_text = capture_text_.load(std::memory_order_acquire);
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        if (t->tool_calls.size() < kMaxToolCallsPerTurn) {
            ToolCallEntry e;
            e.name = std::string(name);
            e.args_preview = keep_text ? cap_utf8(args_preview, 1024) : std::string{};
            t->tool_calls.push_back(std::move(e));
        }
        t->phase = "tool_call";
        add_trace_locked(tnow, "TOOL", std::string(name), "CALL", "info");
        notify_update_locked();
    }

    void record_loop_guard(uint64_t turn_seq,
                           std::string_view reason,
                           std::string_view detail = {},
                           bool alert = true) {
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (t) {
            // Never downgrade an existing alert to a warn on the same turn.
            if (alert || !t->loop_guard_alert) {
                t->loop_guard_reason = std::string(reason);
                t->loop_guard_detail = std::string(detail);
                t->loop_guard_alert = alert;
            }
        }
        const std::string msg = detail.empty()
            ? std::string(reason)
            : (std::string(reason) + ": " + std::string(detail));
        add_trace_locked(tnow, "LOOP", msg, alert ? "GUARD" : "WARN", alert ? "alert" : "warn");
        notify_update_locked();
    }

    void finish_turn(uint64_t turn_seq,
                     const std::string& finish_reason,
                     double prefill_ms,
                     double decode_ms,
                     size_t total_out_tokens,
                     size_t reasoning_tokens,
                     size_t spec_verified,
                     size_t spec_accepted,
                     double clm_hit_pct = 0.0,
                     std::string_view final_reasoning = {},
                     std::string_view final_content = {}) {
        const bool keep_text = capture_text_.load(std::memory_order_acquire);
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;

        if (keep_text) {
            if (!final_reasoning.empty()) {
                t->reasoning = head_cap_
                    ? cap_utf8(final_reasoning, kMaxTextBytes)
                    : cap_tail_utf8(final_reasoning, kMaxTextBytes);
            }
            if (!final_content.empty()) {
                t->content = head_cap_
                    ? cap_utf8(final_content, kMaxTextBytes)
                    : cap_tail_utf8(final_content, kMaxTextBytes);
            }
        }
        t->active = false;
        t->phase = "done";
        t->finish_reason = finish_reason;
        t->reasoning_tokens = std::max(t->reasoning_tokens, reasoning_tokens);
        if (total_out_tokens >= t->reasoning_tokens) {
            t->answer_tokens = total_out_tokens - t->reasoning_tokens;
        }
        if (!t->content.empty() && t->think_open) {
            t->think_closed = true;
        }
        const size_t new_tok = (t->prompt_tokens > t->prefix_hit) ? (t->prompt_tokens - t->prefix_hit) : 0;
        if (prefill_ms > 0.5 && new_tok > 0) {
            t->prefill_tps = double(new_tok) / (prefill_ms / 1000.0);
        }
        if (decode_ms > 0.5 && total_out_tokens > 1) {
            t->live_decode_tps = double(total_out_tokens - 1) / (decode_ms / 1000.0);
        }
        t->spec_verified = spec_verified;
        t->spec_accepted = spec_accepted;
        t->spec_accept_pct = (spec_verified > 0)
            ? std::min(100.0, (double(spec_accepted) / double(spec_verified)) * 100.0)
            : 0.0;
        t->clm_hit_pct = std::clamp(clm_hit_pct, 0.0, 100.0);

        char m[48];
        std::snprintf(m, sizeof(m), "%.1f t/s", t->live_decode_tps);
        const char* st = (finish_reason == "length") ? "warn" : "ok";
        add_trace_locked(tnow, "DONE",
                         t->client + " " + std::to_string(total_out_tokens) + "t (" + finish_reason + ")",
                         m, st);
        if (auto ait = active_turns_.find(turn_seq); ait != active_turns_.end()) {
            TurnSnapshot finished = std::move(ait->second);
            active_turns_.erase(ait);
            push_finished_locked(std::move(finished));
        }
        notify_update_locked();
    }

    bool finish_turn_if_active(uint64_t turn_seq, const std::string& finish_reason) {
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        auto ait = active_turns_.find(turn_seq);
        if (ait == active_turns_.end() || !ait->second.active) return false;
        TurnSnapshot finished = std::move(ait->second);
        active_turns_.erase(ait);
        finished.active = false;
        finished.phase = "done";
        finished.finish_reason = finish_reason;
        add_trace_locked(tnow, "DONE",
                         finished.client + " (" + finish_reason + ")",
                         "abort",
                         (finish_reason == "error") ? "alert" : "warn");
        push_finished_locked(std::move(finished));
        notify_update_locked();
        return true;
    }

    void add_trace(std::string_view tag,
                   std::string_view detail,
                   std::string_view metric = {},
                   std::string_view status = "ok") {
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        add_trace_locked(tnow, tag, detail, metric, status);
        notify_update_locked();
    }

    nlohmann::json to_json(uint64_t since_seq = 0,
                           size_t live_seq_len = 0,
                           std::optional<uint64_t> since_trace = std::nullopt,
                           size_t max_context = 0,
                           const std::vector<QueuedRequestInfo>& queued_snapshot = {},
                           std::string_view session_id_filter = {}) const {
        const size_t eff_max_ctx = (max_context > 0) ? max_context : max_context_.load(std::memory_order_acquire);
        const int eff_max_batch_slots = std::max(1, max_batch_slots_.load(std::memory_order_acquire));
        const std::string sess_filter = sanitize_session_id(session_id_filter);
        std::lock_guard<std::mutex> lk(mtx_);

        std::vector<const TurnSnapshot*> active_all;
        active_all.reserve(active_turns_.size());
        std::vector<const TurnSnapshot*> active_slots;
        active_slots.reserve(active_turns_.size());
        for (const auto& [_, t] : active_turns_) {
            active_all.push_back(&t);
            if (t.active && t.phase != "queued") {
                active_slots.push_back(&t);
            }
        }
        std::sort(active_all.begin(), active_all.end(),
                  [](const TurnSnapshot* a, const TurnSnapshot* b) { return a->seq > b->seq; });
        std::sort(active_slots.begin(), active_slots.end(),
                  [](const TurnSnapshot* a, const TurnSnapshot* b) {
                      if (a->slot_id != b->slot_id) return a->slot_id < b->slot_id;
                      return a->seq < b->seq;
                  });

        const bool allow_global_seq_len = (active_slots.size() <= 1);

        auto matches_filter = [&](const TurnSnapshot& t) -> bool {
            return sess_filter.empty() || t.session_id == sess_filter;
        };

        const TurnSnapshot* latest = nullptr;
        for (const TurnSnapshot* t : active_all) {
            if (t->active && t->phase != "queued" && matches_filter(*t)) {
                latest = t;
                break;
            }
        }
        if (!latest) {
            for (const TurnSnapshot* t : active_all) {
                if (t->active && matches_filter(*t)) {
                    latest = t;
                    break;
                }
            }
        }
        if (!latest) {
            for (const auto& t : turns_) {
                if (matches_filter(t)) {
                    latest = &t;
                    break;
                }
            }
        }

        // Surface any latched PREFIX_BUST alarm across tracked sessions (so a small guest/title
        // call NEVER clears the main session's alarm!).
        CircuitBreakerState latched_pb{"ok", "OK"};
        uint64_t latched_seq = 0;
        nlohmann::json latched_sessions = nlohmann::json::array();
        for (const auto& [sk, ss] : last_prompt_by_session_) {
            if (ss.latched_bust.status != "ok") {
                latched_sessions.push_back({
                    {"session_key", sk},
                    {"status", ss.latched_bust.status},
                    {"detail", ss.latched_bust.detail},
                    {"seq", ss.latched_seq}
                });
                const bool more_severe =
                    (ss.latched_bust.status == "alert" && latched_pb.status != "alert") ||
                    (ss.latched_bust.status == latched_pb.status && ss.latched_seq > latched_seq);
                if (latched_pb.status == "ok" || more_severe) {
                    latched_pb = ss.latched_bust;
                    latched_seq = ss.latched_seq;
                }
            }
        }
        const CircuitBreakers cb = evaluate_circuit_breakers(
            latest, live_seq_len, eff_max_ctx, (latched_pb.status != "ok") ? &latched_pb : nullptr);

        const int64_t tnow = now_ms();
        nlohmann::json slots_arr = nlohmann::json::array();
        for (const TurnSnapshot* t : active_slots) {
            slots_arr.push_back(turn_to_json(*t, live_seq_len, tnow, allow_global_seq_len));
        }

        std::vector<QueuedRequestInfo> q_sorted = queued_snapshot;
        std::vector<size_t> q_idx(q_sorted.size());
        for (size_t i = 0; i < q_idx.size(); ++i) q_idx[i] = i;
        std::stable_sort(q_idx.begin(), q_idx.end(), [&](size_t a, size_t b) {
            const size_t pa = (q_sorted[a].queue_position > 0) ? q_sorted[a].queue_position : static_cast<size_t>(-1);
            const size_t pb = (q_sorted[b].queue_position > 0) ? q_sorted[b].queue_position : static_cast<size_t>(-1);
            return pa < pb;
        });
        nlohmann::json queued_arr = nlohmann::json::array();
        for (size_t i = 0; i < q_idx.size(); ++i) {
            const QueuedRequestInfo& q = q_sorted[q_idx[i]];
            const double wait_s = (std::isfinite(q.waiting_s) && q.waiting_s > 0.0)
                ? (std::round(q.waiting_s * 100.0) / 100.0)
                : 0.0;
            queued_arr.push_back({
                {"req_id", q.req_id},
                {"session_id", sanitize_session_id(q.session_id)},
                {"client", q.client.empty() ? "openai-api" : q.client},
                {"effort", q.effort},
                {"queue_position", i + 1},
                {"waiting_s", wait_s},
                {"prompt_tokens", q.prompt_tokens}
            });
        }

        std::vector<const TurnSnapshot*> merged_turns;
        merged_turns.reserve(active_all.size() + turns_.size());
        for (const TurnSnapshot* t : active_all) {
            merged_turns.push_back(t);
        }
        for (const auto& t : turns_) {
            if (since_seq > 0 && t.seq <= since_seq) continue;
            merged_turns.push_back(&t);
        }
        std::sort(merged_turns.begin(), merged_turns.end(),
                  [](const TurnSnapshot* a, const TurnSnapshot* b) { return a->seq > b->seq; });
        const size_t max_emit = std::max(kMaxTurns, active_all.size());
        nlohmann::json turns_arr = nlohmann::json::array();
        for (const TurnSnapshot* t : merged_turns) {
            if (since_seq == 0 && !t->active && turns_arr.size() >= max_emit) continue;
            turns_arr.push_back(turn_to_json(*t, live_seq_len, tnow, allow_global_seq_len));
        }

        nlohmann::json trace_arr = nlohmann::json::array();
        const bool skip_traces = (!since_trace.has_value() && since_seq > 0);
        if (!skip_traces) {
            const uint64_t tr_cursor = since_trace.value_or(0);
            for (const auto& tr : trace_) {
                if (tr_cursor > 0 && tr.seq <= tr_cursor) continue;
                trace_arr.push_back({
                    {"seq", tr.seq},
                    {"ts_ms", tr.ts_ms},
                    {"ts_str", tr.ts_str},
                    {"tag", tr.tag},
                    {"detail", tr.detail},
                    {"metric", tr.metric},
                    {"status", tr.status}
                });
            }
        }

        const bool keep_text = capture_text_.load(std::memory_order_acquire);
        const TurnSnapshot* xray_turn = nullptr;
        for (const TurnSnapshot* t : merged_turns) {
            if (t->has_xray && t->prompt_tokens >= kMinTrackedPromptTokens && t->is_linear_followup) {
                xray_turn = t;
                break;
            }
        }
        nlohmann::json xray_j = nullptr;
        if (xray_turn) {
            xray_j = xray_turn->xray.to_json();
            xray_j["banner"] = format_xray_banner(xray_turn->xray);
        }
        return {
            {"capture_text", keep_text},
            {"latest_seq", next_seq_},
            {"latest_trace_seq", trace_seq_},
            {"max_context", eff_max_ctx},
            {"max_batch_slots", eff_max_batch_slots},
            {"active_slot_count", active_slots.size()},
            {"slots", std::move(slots_arr)},
            {"queued", std::move(queued_arr)},
            {"active", latest ? latest->active : false},
            {"phase", latest ? latest->phase : "idle"},
            {"turns", std::move(turns_arr)},
            {"current", latest ? turn_to_json(*latest, live_seq_len, tnow, allow_global_seq_len) : nlohmann::json(nullptr)},
            {"prefix_xray", std::move(xray_j)},
            {"prefix_bust_sessions", std::move(latched_sessions)},
            {"router_trace", std::move(trace_arr)},
            {"circuit_breakers", {
                {"prefix_bust",  {{"status", cb.prefix_bust.status},  {"detail", cb.prefix_bust.detail}}},
                {"ctx_rot",      {{"status", cb.ctx_rot.status},      {"detail", cb.ctx_rot.detail}}},
                {"mtp_collapse", {{"status", cb.mtp_collapse.status}, {"detail", cb.mtp_collapse.detail}}},
                {"loop_warn",    {{"status", cb.loop_warn.status},    {"detail", cb.loop_warn.detail}}}
            }}
        };
    }

private:
    static std::string ts_tag_detail(const BeginTurnInfo& info) {
        std::string s = info.client.empty() ? "openai-api" : info.client;
        s += " ";
        s += info.endpoint;
        if (!info.active_lora.empty()) {
            s += " [";
            s += info.active_lora;
            s += "]";
        }
        return s;
    }

    static nlohmann::json turn_to_json(const TurnSnapshot& t,
                                       size_t live_seq_len = 0,
                                       int64_t tnow_ms = 0,
                                       bool allow_global_seq_len = true) {
        nlohmann::json inc = nlohmann::json::array();
        for (const auto& it : t.incoming_tools) {
            inc.push_back({{"name", it.name}, {"count", it.count}, {"chars", it.chars}});
        }
        nlohmann::json tcs = nlohmann::json::array();
        for (const auto& tc : t.tool_calls) {
            tcs.push_back({{"name", tc.name}, {"args_preview", tc.args_preview}});
        }
        const double hit_ratio = (t.prompt_tokens > 0)
            ? (double(t.prefix_hit) / double(t.prompt_tokens))
            : 0.0;
        const size_t pre_total = t.pending_prefill_input || t.prefill_total_toks > 0
            ? t.prefill_total_toks
            : ((t.prompt_tokens > t.prefix_hit) ? (t.prompt_tokens - t.prefix_hit) : 0);
        size_t pre_done = 0;
        double pre_elapsed_s = 0.0;
        double live_pre_tps = t.prefill_tps;
        double pre_pct = 0.0;
        double pre_eta_s = 0.0;
        if (t.active && t.phase == "prefill") {
            const int64_t now = (tnow_ms > 0) ? tnow_ms : now_ms();
            if (t.has_explicit_prefill_progress) {
                pre_done = std::min(t.prefill_done_toks, pre_total);
            } else if (allow_global_seq_len && live_seq_len > t.prefill_base_pos) {
                pre_done = std::min(live_seq_len - t.prefill_base_pos, pre_total);
            } else {
                pre_done = 0;
            }
            pre_elapsed_s = (t.prefill_start_ms > 0 && now >= t.prefill_start_ms)
                ? std::max(0.05, double(now - t.prefill_start_ms) / 1000.0)
                : 0.05;
            live_pre_tps = (pre_done > 0) ? (double(pre_done) / pre_elapsed_s) : 0.0;
            pre_pct = (pre_total > 0)
                ? std::clamp(100.0 * double(pre_done) / double(pre_total), 0.0, 100.0)
                : 100.0;
            pre_eta_s = (live_pre_tps > 1.0 && pre_total > pre_done)
                ? (double(pre_total - pre_done) / live_pre_tps)
                : 0.0;
        } else if (t.prefill_done_ms > 0 || !t.active) {
            pre_done = pre_total;
            pre_elapsed_s = (t.prefill_done_ms > t.prefill_start_ms && t.prefill_start_ms > 0)
                ? (double(t.prefill_done_ms - t.prefill_start_ms) / 1000.0)
                : 0.0;
            pre_pct = (pre_total > 0 || t.prompt_tokens > 0) ? 100.0 : 0.0;
            pre_eta_s = 0.0;
        }
        return {
            {"seq", t.seq},
            {"req_id", t.req_id},
            {"slot_id", t.slot_id},
            {"session_id", t.session_id},
            {"ts_ms", t.ts_ms},
            {"active", t.active},
            {"phase", t.phase},
            {"client", t.client},
            {"endpoint", t.endpoint},
            {"model", t.model},
            {"effort", t.effort},
            {"active_lora", t.active_lora},
            {"prompt_preview", t.prompt_preview},
            {"incoming_tools", std::move(inc)},
            {"reasoning", t.reasoning},
            {"content", t.content},
            {"tool_calls", std::move(tcs)},
            {"prompt_tokens", t.prompt_tokens},
            {"prefix_hit", t.prefix_hit},
            {"prefix_hit_ratio", std::round(hit_ratio * 1000.0) / 10.0},
            {"prefill_base_pos", t.prefill_base_pos},
            {"prefill_total_toks", pre_total},
            {"prefill_done_toks", pre_done},
            {"prefill_elapsed_s", std::round(pre_elapsed_s * 100.0) / 100.0},
            {"live_prefill_tps", std::round(live_pre_tps * 10.0) / 10.0},
            {"prefill_pct", std::round(pre_pct * 10.0) / 10.0},
            {"prefill_eta_s", std::round(pre_eta_s * 10.0) / 10.0},
            {"reasoning_tokens", t.reasoning_tokens},
            {"answer_tokens", t.answer_tokens},
            {"spec_verified", t.spec_verified},
            {"spec_accepted", t.spec_accepted},
            {"prefill_tps", std::round(t.prefill_tps * 10.0) / 10.0},
            {"live_decode_tps", std::round(t.live_decode_tps * 10.0) / 10.0},
            {"spec_accept_pct", std::round(t.spec_accept_pct * 10.0) / 10.0},
            {"clm_hit_pct", std::round(t.clm_hit_pct * 10.0) / 10.0},
            {"finish_reason", t.finish_reason},
            {"loop_guard_reason", t.loop_guard_reason},
            {"session_key", t.session_key},
            {"prefix_xray", t.has_xray ? t.xray.to_json() : nlohmann::json(nullptr)},
            {"prefix_xray_banner", t.has_xray ? format_xray_banner(t.xray) : std::string{}}
        };
    }

    TurnSnapshot* find_turn_locked(uint64_t seq) {
        if (auto it = active_turns_.find(seq); it != active_turns_.end()) {
            return &it->second;
        }
        for (auto& t : turns_) {
            if (t.seq == seq) return &t;
        }
        return nullptr;
    }

    void push_finished_locked(TurnSnapshot&& ts) {
        turns_.push_front(std::move(ts));
        while (turns_.size() > kMaxTurns) {
            turns_.pop_back();
        }
    }

    void add_trace_locked(int64_t tnow,
                          std::string_view tag,
                          std::string_view detail,
                          std::string_view metric,
                          std::string_view status) {
        TraceEntry tr;
        tr.seq = ++trace_seq_;
        tr.ts_ms = tnow;
        tr.ts_str = format_hms(tnow);
        tr.tag = std::string(tag);
        tr.detail = cap_utf8(detail, 256);
        tr.metric = cap_utf8(metric, 64);
        tr.status = std::string(status);
        trace_.push_front(std::move(tr));
        while (trace_.size() > kMaxTrace) {
            trace_.pop_back();
        }
    }

    struct SessionState {
        size_t prompt_tokens = 0;
        uint64_t last_seq = 0;
        std::deque<std::vector<int32_t>> prompt_ring;
        CircuitBreakerState latched_bust{"ok", "OK"};
        uint64_t latched_seq = 0;
    };

    static CircuitBreakerState breaker_from_xray(const PrefixXray& xr) {
        if (xr.cause == PrefixXray::Cause::NewSession) return {"ok", "new session"};
        if (xr.cause == PrefixXray::Cause::None) return {"ok", "OK"};
        const size_t uncached = (xr.prompt > xr.reused) ? static_cast<size_t>(xr.prompt - xr.reused) : 0u;
        const bool is_alert = (uncached > 32768u || xr.lost_s >= 10.0f);
        return {is_alert ? "alert" : "warn", format_xray_banner(xr)};
    }

    double estimate_prefill_seconds_locked(size_t c, size_t n) const noexcept {
        if (n <= c) return 0.0;
        const double dn = static_cast<double>(n - c);
        const double dq = static_cast<double>(n) * static_cast<double>(n) -
                          static_cast<double>(c) * static_cast<double>(c);
        const double t = prefill_a_ * dn + prefill_b_ * dq;
        return (std::isfinite(t) && t > 0.0) ? t : 0.0;
    }

    void recalibrate_prefill_cost_locked(double n, double t_s) noexcept {
        if (!(n >= 4096.0 && t_s >= 0.05 && std::isfinite(n) && std::isfinite(t_s))) return;
        cold_samples_.emplace_back(n, t_s);
        while (cold_samples_.size() > 32) cold_samples_.pop_front();
        if (cold_samples_.size() < 2) {
            const double est_a = (t_s - prefill_b_ * n * n) / n;
            if (std::isfinite(est_a) && est_a > 5e-5 && est_a < 2e-3) {
                prefill_a_ = 0.75 * prefill_a_ + 0.25 * est_a;
            }
            return;
        }
        // Weighted least squares fit for T(n) = a*n + b*n^2 with weight 1/T.
        double s11 = 0.0, s12 = 0.0, s22 = 0.0, r1 = 0.0, r2 = 0.0;
        for (const auto& [ni, ti] : cold_samples_) {
            const double w = 1.0 / (ti * ti);
            const double x1 = ni;
            const double x2 = ni * ni;
            s11 += w * x1 * x1;
            s12 += w * x1 * x2;
            s22 += w * x2 * x2;
            r1 += w * x1 * ti;
            r2 += w * x2 * ti;
        }
        const double det = s11 * s22 - s12 * s12;
        if (std::fabs(det) > 1e-12 * s11 * s22 && std::fabs(det) > 1e-20) {
            const double fit_a = (s22 * r1 - s12 * r2) / det;
            const double fit_b = (s11 * r2 - s12 * r1) / det;
            if (std::isfinite(fit_a) && std::isfinite(fit_b) &&
                fit_a >= 5e-5 && fit_a <= 2e-3 && fit_b >= 0.0 && fit_b <= 5e-9) {
                prefill_a_ = fit_a;
                prefill_b_ = fit_b;
                return;
            }
        }
        const double est_a = (t_s - prefill_b_ * n * n) / n;
        if (std::isfinite(est_a) && est_a > 5e-5 && est_a < 2e-3) {
            prefill_a_ = 0.75 * prefill_a_ + 0.25 * est_a;
        }
    }

    SessionState& touch_or_create_session_locked(const std::string& sess_key, uint64_t seq) {
        auto it = last_prompt_by_session_.find(sess_key);
        if (it != last_prompt_by_session_.end()) {
            return it->second;
        }
        if (last_prompt_by_session_.size() >= kMaxSessionPromptEntries) {
            auto oldest = std::min_element(
                last_prompt_by_session_.begin(), last_prompt_by_session_.end(),
                [](const auto& a, const auto& b) { return a.second.last_seq < b.second.last_seq; });
            if (oldest != last_prompt_by_session_.end()) {
                for (const auto& p : oldest->second.prompt_ring) {
                    if (total_ring_tokens_ >= p.size()) total_ring_tokens_ -= p.size();
                    else total_ring_tokens_ = 0;
                }
                last_prompt_by_session_.erase(oldest);
            }
        }
        auto [ins, _] = last_prompt_by_session_.emplace(sess_key, SessionState{});
        ins->second.last_seq = seq;
        return ins->second;
    }

    void prune_global_ring_locked(const std::string& keep_key) {
        while (total_ring_tokens_ > kMaxTotalRingTokens) {
            std::string victim_key;
            uint64_t victim_seq = ~uint64_t{0};
            for (const auto& [k, ss] : last_prompt_by_session_) {
                if (ss.prompt_ring.empty()) continue;
                if (k == keep_key && last_prompt_by_session_.size() > 1) continue;
                if (ss.last_seq < victim_seq) {
                    victim_seq = ss.last_seq;
                    victim_key = k;
                }
            }
            if (victim_key.empty()) break;
            auto& ring = last_prompt_by_session_[victim_key].prompt_ring;
            if (ring.empty()) break;
            const size_t n = ring.front().size();
            total_ring_tokens_ = (total_ring_tokens_ >= n) ? (total_ring_tokens_ - n) : 0;
            ring.pop_front();
        }
    }

    void notify_update_locked() {
        version_.fetch_add(1, std::memory_order_release);
        update_cv_.notify_all();
    }

    std::atomic<bool> capture_text_{true};
    bool head_cap_ = false;
    std::atomic<size_t> max_context_{0};
    std::atomic<int> max_batch_slots_{1};
    std::atomic<uint64_t> version_{0};
    mutable std::mutex mtx_;
    std::condition_variable update_cv_;
    uint64_t next_seq_ = 0;
    uint64_t trace_seq_ = 0;
    size_t total_ring_tokens_ = 0;
    double prefill_a_ = kDefaultPrefillA;
    double prefill_b_ = kDefaultPrefillB;
    std::deque<std::pair<double, double>> cold_samples_;
    int ledger_day_ = 0;
    std::map<std::string, LedgerRow> today_;
    std::unordered_map<std::string, SessionState> last_prompt_by_session_;
    std::unordered_map<uint64_t, TurnSnapshot> active_turns_;
    std::deque<TurnSnapshot> turns_;
    std::deque<TraceEntry> trace_;
};

} // namespace hf
