#pragma once

#include "env_compat.hpp"
#include <json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <deque>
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
    static constexpr size_t kMaxTrace = 48;
    static constexpr size_t kMaxTextBytes = 16384; // 16 KiB cap per text field
    static constexpr size_t kMaxToolCallsPerTurn = 16;
    static constexpr size_t kMaxIncomingTools = 16;
    static constexpr size_t kMaxSessionPromptEntries = 64;
    static constexpr size_t kMinTrackedPromptTokens = 4096;
    static constexpr size_t kFlushTokenThreshold = 8;
    static constexpr int64_t kFlushIntervalMs = 150;

    struct ToolCallEntry {
        std::string name;
        std::string args_preview;
    };

    struct IncomingToolEntry {
        std::string name;
        size_t count = 1;
        size_t chars = 0;
    };

    struct TurnSnapshot {
        uint64_t seq = 0;
        uint64_t req_id = 0;
        int64_t ts_ms = 0;
        int64_t prefill_start_ms = 0;
        int64_t prefill_done_ms = 0;
        bool active = false;
        std::string phase = "idle"; // idle|prefill|thinking|generating|tool_call|done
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
        size_t prefill_total_toks = 0;
        size_t reasoning_tokens = 0;
        size_t answer_tokens = 0;
        size_t spec_verified = 0;
        size_t spec_accepted = 0;
        double prefill_tps = 0.0;
        double live_decode_tps = 0.0;
        double spec_accept_pct = 0.0;
        double clm_hit_pct = 0.0;
        std::string finish_reason;
        bool think_open = false;
        bool think_closed = false;
        bool is_linear_followup = false;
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

    static CircuitBreakers evaluate_circuit_breakers(const TurnSnapshot* t,
                                                     size_t live_seq_len,
                                                     size_t max_context = 0) {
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

        if (!t) return cb;

        // 1. PREFIX_BUST: skip brand-new sessions and append-only turns that reused the prior prompt.
        if (t->is_linear_followup && t->prompt_tokens > 8192 && (t->prefill_done_ms > 0 || !t->active)) {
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

        return cb;
    }

    void set_capture_text(bool enabled) {
        capture_text_.store(enabled, std::memory_order_release);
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
        ts.ts_ms = tnow;
        ts.prefill_start_ms = 0;
        ts.active = true;
        ts.phase = "queued";
        ts.client = info.client.empty() ? "openai-api" : info.client;
        ts.endpoint = info.endpoint;
        ts.model = info.model;
        ts.effort = info.effort;
        ts.active_lora = info.active_lora;
        ts.prompt_tokens = info.prompt_tokens;
        ts.prefill_base_pos = 0;
        ts.prefill_total_toks = info.prompt_tokens;
        const std::string sess_key = ts.client + "|" + ts.endpoint;
        if (auto it = last_prompt_by_session_.find(sess_key); it != last_prompt_by_session_.end()) {
            ts.prev_prompt_tokens = it->second.prompt_tokens;
        }
        // Ignore small side/guest calls (e.g. title generation) so they cannot mask a large prefix bust,
        // and bound the map at kMaxSessionPromptEntries evicting the oldest entry.
        if (info.prompt_tokens >= kMinTrackedPromptTokens && info.is_linear_followup) {
            auto it = last_prompt_by_session_.find(sess_key);
            if (it != last_prompt_by_session_.end()) {
                it->second = SessionPromptEntry{info.prompt_tokens, seq};
            } else {
                if (last_prompt_by_session_.size() >= kMaxSessionPromptEntries) {
                    auto oldest = std::min_element(
                        last_prompt_by_session_.begin(), last_prompt_by_session_.end(),
                        [](const auto& a, const auto& b) { return a.second.last_seq < b.second.last_seq; });
                    if (oldest != last_prompt_by_session_.end()) {
                        last_prompt_by_session_.erase(oldest);
                    }
                }
                last_prompt_by_session_.emplace(sess_key, SessionPromptEntry{info.prompt_tokens, seq});
            }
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

        turns_.push_front(std::move(ts));
        while (turns_.size() > kMaxTurns) {
            turns_.pop_back();
        }

        add_trace_locked(tnow, "REQ", ts_tag_detail(info), std::to_string(info.prompt_tokens) + "t", "info");
        return seq;
    }

    void mark_prefill_base(uint64_t turn_seq, size_t prefix_hit, int64_t start_ms_override = 0) {
        const int64_t tnow = (start_ms_override > 0) ? start_ms_override : now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        t->phase = "prefill";
        t->prefix_hit = std::min(prefix_hit, t->prompt_tokens);
        t->prefill_base_pos = t->prefix_hit;
        t->prefill_total_toks = (t->prompt_tokens > t->prefix_hit) ? (t->prompt_tokens - t->prefix_hit) : 0;
        t->prefill_start_ms = tnow;
    }

    void mark_prefill_done(uint64_t turn_seq, size_t prefix_hit, double prefill_ms, bool starts_in_think = false) {
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t) return;
        t->prefix_hit = std::min(prefix_hit, t->prompt_tokens);
        t->prefill_base_pos = t->prefix_hit;
        t->prefill_total_toks = (t->prompt_tokens > t->prefix_hit) ? (t->prompt_tokens - t->prefix_hit) : 0;
        t->prefill_done_ms = tnow;
        const size_t new_tok = (t->prompt_tokens > t->prefix_hit) ? (t->prompt_tokens - t->prefix_hit) : 0;
        t->prefill_tps = (prefill_ms > 0.5 && new_tok > 0)
            ? (double(new_tok) / (prefill_ms / 1000.0))
            : 0.0;
        t->phase = starts_in_think ? "thinking" : "generating";
        if (starts_in_think) t->think_open = true;

        char metric[48];
        if (t->prompt_tokens > 0) {
            const double pct = (double(t->prefix_hit) / double(t->prompt_tokens)) * 100.0;
            std::snprintf(metric, sizeof(metric), "%.1f%%", pct);
            const bool new_session = (t->prefix_hit == 0 && t->prev_prompt_tokens == 0);
            const bool append_only = (t->prev_prompt_tokens > 0 && t->prefix_hit + 256 >= t->prev_prompt_tokens);
            const char* st = (new_session || append_only)
                ? "ok"
                : ((t->prompt_tokens > 8192 && (t->prompt_tokens - t->prefix_hit) > 32768)
                    ? "alert"
                    : ((t->prompt_tokens > 8192 && pct < 95.0) ? "warn" : "ok"));
            add_trace_locked(tnow, "PREFIX",
                             std::to_string(t->prefix_hit) + "/" + std::to_string(t->prompt_tokens) + " hit",
                             metric, st);
        }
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
    }

    bool finish_turn_if_active(uint64_t turn_seq, const std::string& finish_reason) {
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        TurnSnapshot* t = find_turn_locked(turn_seq);
        if (!t || !t->active) return false;
        t->active = false;
        t->phase = "done";
        t->finish_reason = finish_reason;
        add_trace_locked(tnow, "DONE",
                         t->client + " (" + finish_reason + ")",
                         "abort",
                         (finish_reason == "error") ? "alert" : "warn");
        return true;
    }

    void add_trace(std::string_view tag,
                   std::string_view detail,
                   std::string_view metric = {},
                   std::string_view status = "ok") {
        const int64_t tnow = now_ms();
        std::lock_guard<std::mutex> lk(mtx_);
        add_trace_locked(tnow, tag, detail, metric, status);
    }

    nlohmann::json to_json(uint64_t since_seq = 0,
                           size_t live_seq_len = 0,
                           std::optional<uint64_t> since_trace = std::nullopt,
                           size_t max_context = 0) const {
        const size_t eff_max_ctx = (max_context > 0) ? max_context : max_context_.load(std::memory_order_acquire);
        std::lock_guard<std::mutex> lk(mtx_);
        const TurnSnapshot* latest = nullptr;
        for (const auto& t : turns_) {
            if (t.active && t.phase != "queued") {
                latest = &t;
                break;
            }
        }
        if (!latest && !turns_.empty()) {
            latest = &turns_.front();
        }
        const CircuitBreakers cb = evaluate_circuit_breakers(latest, live_seq_len, eff_max_ctx);

        const int64_t tnow = now_ms();
        nlohmann::json turns_arr = nlohmann::json::array();
        for (const auto& t : turns_) {
            if (since_seq > 0 && t.seq <= since_seq && !t.active) continue;
            turns_arr.push_back(turn_to_json(t, live_seq_len, tnow));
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
        return {
            {"capture_text", keep_text},
            {"latest_seq", next_seq_},
            {"latest_trace_seq", trace_seq_},
            {"max_context", eff_max_ctx},
            {"active", latest ? latest->active : false},
            {"phase", latest ? latest->phase : "idle"},
            {"turns", std::move(turns_arr)},
            {"current", latest ? turn_to_json(*latest, live_seq_len, tnow) : nlohmann::json(nullptr)},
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

    static nlohmann::json turn_to_json(const TurnSnapshot& t, size_t live_seq_len = 0, int64_t tnow_ms = 0) {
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
        const size_t pre_total = t.prefill_total_toks > 0
            ? t.prefill_total_toks
            : ((t.prompt_tokens > t.prefix_hit) ? (t.prompt_tokens - t.prefix_hit) : 0);
        size_t pre_done = 0;
        double pre_elapsed_s = 0.0;
        double live_pre_tps = t.prefill_tps;
        double pre_pct = 0.0;
        double pre_eta_s = 0.0;
        if (t.active && t.phase == "prefill") {
            const int64_t now = (tnow_ms > 0) ? tnow_ms : now_ms();
            pre_done = (live_seq_len > t.prefill_base_pos)
                ? std::min(live_seq_len - t.prefill_base_pos, pre_total)
                : 0;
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
            {"finish_reason", t.finish_reason}
        };
    }

    TurnSnapshot* find_turn_locked(uint64_t seq) {
        for (auto& t : turns_) {
            if (t.seq == seq) return &t;
        }
        return nullptr;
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

    struct SessionPromptEntry {
        size_t prompt_tokens = 0;
        uint64_t last_seq = 0;
    };

    std::atomic<bool> capture_text_{true};
    bool head_cap_ = false;
    std::atomic<size_t> max_context_{0};
    mutable std::mutex mtx_;
    uint64_t next_seq_ = 0;
    uint64_t trace_seq_ = 0;
    std::unordered_map<std::string, SessionPromptEntry> last_prompt_by_session_;
    std::deque<TurnSnapshot> turns_;
    std::deque<TraceEntry> trace_;
};

} // namespace hf
