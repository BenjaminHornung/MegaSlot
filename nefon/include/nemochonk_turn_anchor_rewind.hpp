#pragma once

// ============================================================================
// Wave-101 [S2]: 8-Slot Rolling pre_gen_pos Turn-Anchor Rewind & Prefix Diff
// Diagnostics (Pure C++20, Zero CUDA/HIP Dependencies)
//
// Complements hf::ReasoningRestoreCache (nefon/include/reasoning_restore_cache.hpp):
//   - Semantic JSON tool-argument canonicalization (key-order invariant, "" == "{}",
//     null == "{}", whitespace-normalized outside quotes).
//   - 8-entry rolling ring of {session_key, msg_count, pre_gen_pos, effort, tools_hash, msgs}
//     turn anchors recorded immediately prior to assistant generation.
//   - When a coding harness mutates/rewrites the last assistant turn (e.g. tool name
//     rewrite websearch -> web), walks backward through the 8 anchors and rescues
//     the exact pre_gen_pos prefix instead of cold re-prefilling 130K+ tokens.
//   - Structured last_miss_reason diagnostics exposed in /api/stats "prefix_rescue".
//
// Strictly gated behind NEFON_REASONING_RESTORE_CACHE=1 (default "0").
// ============================================================================

#include "env_compat.hpp"
#include "json.hpp"
#include "reasoning_restore_cache.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {
namespace turn_anchor {

inline constexpr size_t kMaxTurnAnchors = 8u;

inline bool reasoning_restore_cache_env_enabled() noexcept {
    const char* s = hf::env::get("NEFON_REASONING_RESTORE_CACHE");
    if (!s || !s[0]) return false;
    return s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T';
}

enum class PrefixMissReason : uint8_t {
    None = 0,
    Disabled,
    NoAnchor,
    ToolsSchemaMismatch,
    EffortMismatch,
    LengthShorter,
    RoleMismatch,
    ContentMismatch,
    ReasoningMismatch,
    ToolCallCountMismatch,
    ToolCallNameMismatch,
    ToolCallArgsMismatch,
    SystemChanged,
    Unknown
};

inline const char* prefix_miss_reason_name(PrefixMissReason r) noexcept {
    switch (r) {
        case PrefixMissReason::None:                  return "none";
        case PrefixMissReason::Disabled:              return "disabled";
        case PrefixMissReason::NoAnchor:              return "no_anchor";
        case PrefixMissReason::ToolsSchemaMismatch:   return "tools_schema_mismatch";
        case PrefixMissReason::EffortMismatch:        return "effort_mismatch";
        case PrefixMissReason::LengthShorter:         return "length_shorter";
        case PrefixMissReason::RoleMismatch:          return "role_mismatch";
        case PrefixMissReason::ContentMismatch:       return "content_mismatch";
        case PrefixMissReason::ReasoningMismatch:     return "reasoning_mismatch";
        case PrefixMissReason::ToolCallCountMismatch: return "tool_call_count_mismatch";
        case PrefixMissReason::ToolCallNameMismatch:  return "tool_call_name_mismatch";
        case PrefixMissReason::ToolCallArgsMismatch:  return "tool_call_args_mismatch";
        case PrefixMissReason::SystemChanged:         return "system_changed";
        case PrefixMissReason::Unknown:               return "unknown";
    }
    return "unknown";
}

struct PrefixDiffDetail {
    PrefixMissReason reason = PrefixMissReason::None;
    int msg_index = -1;
    std::string summary;

    std::string format_compact() const {
        std::string out = prefix_miss_reason_name(reason);
        if (msg_index >= 0) {
            out += "@msg[";
            out += std::to_string(msg_index);
            out += "]";
        }
        return out;
    }
};

// Strip ASCII whitespace outside JSON double-quoted strings.
inline std::string strip_json_ws_outside_quotes(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    bool in_str = false;
    bool esc = false;
    for (char c : in) {
        if (in_str) {
            out.push_back(c);
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
            out.push_back(c);
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            continue;
        }
        out.push_back(c);
    }
    return out;
}

// Canonicalize tool-call arguments ("" == "{}", null == "{}", recursively key-sorted JSON).
inline std::string canonicalize_tool_args(const nlohmann::json& args) {
    if (args.is_null()) return "{}";
    if (args.is_string()) {
        const std::string stripped = strip_json_ws_outside_quotes(args.get<std::string>());
        if (stripped.empty() || stripped == "{}") return "{}";
        try {
            const nlohmann::json parsed = nlohmann::json::parse(stripped);
            if (parsed.is_null()) return "{}";
            // nlohmann::json stores object keys in std::map (sorted lexicographically).
            return parsed.dump();
        } catch (...) {
            return ReasoningRestoreCache::normalize_text(args.get<std::string>());
        }
    }
    return args.dump();
}

inline bool semantic_json_args_equal(const nlohmann::json& a, const nlohmann::json& b) {
    return canonicalize_tool_args(a) == canonicalize_tool_args(b);
}

inline uint64_t fnv1a_64_mix(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}

inline uint64_t compute_session_key(std::string_view session_id) noexcept {
    if (session_id.empty()) return 0ULL;
    uint64_t h = 0xcbf29ce484222325ULL;
    h = fnv1a_64_mix(h, session_id.data(), session_id.size());
    return (h == 0ULL) ? 1ULL : h;
}

inline uint64_t compute_canonical_tools_hash(const nlohmann::json& tools) noexcept {
    if (!tools.is_array() || tools.empty()) return 0ULL;
    try {
        // nlohmann::json::dump() recursively sorts object keys lexicographically.
        const std::string dumped = tools.dump();
        uint64_t h = 0xcbf29ce484222325ULL;
        h = fnv1a_64_mix(h, dumped.data(), dumped.size());
        return h;
    } catch (...) {
        return 0ULL;
    }
}

inline std::string extract_reasoning_text(const nlohmann::json& m) {
    if (!m.is_object()) return {};
    for (const char* key : {"reasoning_content", "reasoning"}) {
        auto it = m.find(key);
        if (it != m.end() && it->is_string()) {
            std::string norm = ReasoningRestoreCache::normalize_text(it->get<std::string>());
            if (!norm.empty()) return norm;
        }
    }
    return {};
}

inline bool extract_tool_call_pair(
    const nlohmann::json& tc,
    std::string& out_name,
    nlohmann::json& out_args) noexcept
{
    if (!tc.is_object()) return false;
    const nlohmann::json* fn = nullptr;
    if (tc.contains("function") && tc["function"].is_object()) fn = &tc["function"];
    if (fn != nullptr) {
        out_name = fn->value("name", "");
        out_args = fn->contains("arguments") ? (*fn)["arguments"] : nlohmann::json();
    } else {
        out_name = tc.value("name", "");
        out_args = tc.contains("arguments") ? tc["arguments"] : nlohmann::json();
    }
    return true;
}

inline bool canonical_tool_calls_match(
    const nlohmann::json& a,
    const nlohmann::json& b,
    int msg_index,
    PrefixDiffDetail& out_diff)
{
    const bool a_empty = !a.is_array() || a.empty();
    const bool b_empty = !b.is_array() || b.empty();
    if (a_empty && b_empty) return true;
    if (a_empty != b_empty || a.size() != b.size()) {
        out_diff.reason = PrefixMissReason::ToolCallCountMismatch;
        out_diff.msg_index = msg_index;
        out_diff.summary = "tool_calls count changed";
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        std::string na, nb;
        nlohmann::json aa, ab;
        if (!extract_tool_call_pair(a[i], na, aa) || !extract_tool_call_pair(b[i], nb, ab)) {
            out_diff.reason = PrefixMissReason::ToolCallArgsMismatch;
            out_diff.msg_index = msg_index;
            out_diff.summary = "malformed tool_call object";
            return false;
        }
        if (na != nb) {
            out_diff.reason = PrefixMissReason::ToolCallNameMismatch;
            out_diff.msg_index = msg_index;
            out_diff.summary = "tool_call name changed: " + na + " -> " + nb;
            return false;
        }
        if (!semantic_json_args_equal(aa, ab)) {
            out_diff.reason = PrefixMissReason::ToolCallArgsMismatch;
            out_diff.msg_index = msg_index;
            out_diff.summary = "tool_call args changed for " + na;
            return false;
        }
    }
    return true;
}

// Compare `prev_msgs[0..prev_msgs.size())` as a prefix of `cur_msgs`.
// When `tolerate_missing_reasoning == true`, a missing reasoning field in `cur_msgs[i]`
// is tolerated (assuming ReasoningRestoreCache re-attaches it before tokenization).
inline PrefixDiffDetail compare_messages_prefix(
    const nlohmann::json& prev_msgs,
    const nlohmann::json& cur_msgs,
    const std::string& prev_effort,
    const std::string& cur_effort,
    uint64_t prev_tools_hash,
    uint64_t cur_tools_hash,
    bool tolerate_missing_reasoning,
    size_t* out_matched_msgs = nullptr)
{
    PrefixDiffDetail diff{};
    if (out_matched_msgs) *out_matched_msgs = 0u;
    if (prev_tools_hash != cur_tools_hash) {
        diff.reason = PrefixMissReason::ToolsSchemaMismatch;
        diff.msg_index = -1;
        diff.summary = "tools schema hash changed";
        return diff;
    }
    if (prev_effort != cur_effort) {
        diff.reason = PrefixMissReason::EffortMismatch;
        diff.msg_index = -1;
        diff.summary = "reasoning effort changed: " + prev_effort + " -> " + cur_effort;
        return diff;
    }
    if (!prev_msgs.is_array() || !cur_msgs.is_array()) {
        diff.reason = PrefixMissReason::Unknown;
        diff.msg_index = -1;
        diff.summary = "messages is not an array";
        return diff;
    }
    const size_t n_prev = prev_msgs.size();
    const size_t n_cur = cur_msgs.size();
    const size_t lim = std::min(n_prev, n_cur);
    for (size_t i = 0; i < lim; ++i) {
        const auto& pm = prev_msgs[i];
        const auto& cm = cur_msgs[i];
        if (!pm.is_object() || !cm.is_object()) {
            diff.reason = PrefixMissReason::Unknown;
            diff.msg_index = static_cast<int>(i);
            diff.summary = "non-object message entry";
            return diff;
        }
        const std::string pr = pm.value("role", "");
        const std::string cr = cm.value("role", "");
        if (pr != cr) {
            diff.reason = (i == 0 && (pr == "system" || cr == "system"))
                ? PrefixMissReason::SystemChanged
                : PrefixMissReason::RoleMismatch;
            diff.msg_index = static_cast<int>(i);
            diff.summary = "role changed: " + pr + " -> " + cr;
            return diff;
        }
        const std::string pc = pm.contains("content") ? ReasoningRestoreCache::canonical_text(pm["content"]) : std::string{};
        const std::string cc = cm.contains("content") ? ReasoningRestoreCache::canonical_text(cm["content"]) : std::string{};
        if (pc != cc) {
            diff.reason = (i == 0 && pr == "system")
                ? PrefixMissReason::SystemChanged
                : PrefixMissReason::ContentMismatch;
            diff.msg_index = static_cast<int>(i);
            diff.summary = "content changed";
            return diff;
        }
        if (pr == "assistant") {
            const std::string prsn = extract_reasoning_text(pm);
            const std::string crsn = extract_reasoning_text(cm);
            if (prsn != crsn) {
                const bool missing_stripped = tolerate_missing_reasoning && !prsn.empty() && crsn.empty();
                if (!missing_stripped) {
                    diff.reason = PrefixMissReason::ReasoningMismatch;
                    diff.msg_index = static_cast<int>(i);
                    diff.summary = "reasoning_content diverged";
                    return diff;
                }
            }
            const nlohmann::json ptc = pm.contains("tool_calls") ? pm["tool_calls"] : nlohmann::json();
            const nlohmann::json ctc = cm.contains("tool_calls") ? cm["tool_calls"] : nlohmann::json();
            if (!canonical_tool_calls_match(ptc, ctc, static_cast<int>(i), diff)) {
                return diff;
            }
        }
        if (out_matched_msgs) *out_matched_msgs = i + 1u;
    }
    if (n_cur < n_prev) {
        diff.reason = PrefixMissReason::LengthShorter;
        diff.msg_index = static_cast<int>(n_cur);
        diff.summary = "request shorter than anchor";
        return diff;
    }
    return diff;
}

struct TurnAnchor {
    uint64_t session_key = 0ULL;
    size_t msg_count = 0u;
    size_t pre_gen_pos = 0u;
    std::string effort;
    uint64_t tools_hash = 0ULL;
    nlohmann::json msgs;
    uint64_t seq = 0ULL;
};

struct RewindLookupResult {
    bool matched = false;
    bool exact_continue = false;
    bool rewound = false;
    size_t anchor_msg_count = 0u;
    size_t rewind_pre_gen_pos = 0u;
    size_t matched_prefix_msgs = 0u;
    uint64_t anchor_seq = 0ULL;
    PrefixDiffDetail miss_reason{};
};

// Bounded 8-slot rolling turn-anchor ring for pre_gen_pos rewind & miss diagnostics.
class TurnAnchorRewindRing {
public:
    static constexpr size_t kCapacity = kMaxTurnAnchors;

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        count_ = 0u;
        head_ = 0u;
        seq_ = 0u;
        lookups_ = 0u;
        exact_continue_hits_ = 0u;
        rewind_hits_ = 0u;
        misses_ = 0u;
        rewound_tokens_total_ = 0u;
        reasoning_restored_turns_ = 0u;
        last_miss_ = PrefixDiffDetail{};
    }

    void record_anchor(
        uint64_t session_key,
        const nlohmann::json& msgs,
        size_t pre_gen_pos,
        const std::string& effort,
        uint64_t tools_hash)
    {
        if (!msgs.is_array()) return;
        std::lock_guard<std::mutex> lk(mu_);
        TurnAnchor& slot = ring_[head_];
        slot.session_key = session_key;
        slot.msg_count = msgs.size();
        slot.pre_gen_pos = pre_gen_pos;
        slot.effort = effort;
        slot.tools_hash = tools_hash;
        slot.msgs = msgs;
        slot.seq = ++seq_;
        head_ = (head_ + 1u) % kCapacity;
        if (count_ < kCapacity) ++count_;
    }

    void note_reasoning_restored(size_t count) noexcept {
        if (count == 0u) return;
        std::lock_guard<std::mutex> lk(mu_);
        reasoning_restored_turns_ += static_cast<uint64_t>(count);
    }

    RewindLookupResult lookup(
        uint64_t session_key,
        const nlohmann::json& cur_msgs,
        const std::string& cur_effort,
        uint64_t cur_tools_hash,
        bool tolerate_missing_reasoning = true)
    {
        RewindLookupResult res{};
        std::lock_guard<std::mutex> lk(mu_);
        ++lookups_;

        if (count_ == 0u) {
            res.miss_reason.reason = PrefixMissReason::NoAnchor;
            res.miss_reason.msg_index = -1;
            res.miss_reason.summary = "no turn anchors recorded";
            last_miss_ = res.miss_reason;
            ++misses_;
            return res;
        }

        bool saw_session_anchor = false;
        size_t best_partial_msgs = 0u;
        PrefixDiffDetail newest_diff{};
        bool have_newest_diff = false;
        size_t session_idx = 0u;

        // Walk freshest -> oldest.
        for (size_t k = 0u; k < count_; ++k) {
            const size_t idx = (head_ + kCapacity - 1u - k) % kCapacity;
            const TurnAnchor& a = ring_[idx];
            if (a.session_key != session_key) continue;
            saw_session_anchor = true;
            const size_t cur_session_rank = session_idx++;

            size_t matched_msgs = 0u;
            PrefixDiffDetail diff = compare_messages_prefix(
                a.msgs, cur_msgs, a.effort, cur_effort, a.tools_hash, cur_tools_hash,
                tolerate_missing_reasoning, &matched_msgs);
            if (diff.reason == PrefixMissReason::None) {
                res.matched = true;
                res.anchor_msg_count = a.msg_count;
                res.rewind_pre_gen_pos = a.pre_gen_pos;
                res.matched_prefix_msgs = matched_msgs;
                res.anchor_seq = a.seq;
                if (cur_session_rank == 0u) {
                    res.exact_continue = true;
                    ++exact_continue_hits_;
                } else {
                    res.rewound = true;
                    ++rewind_hits_;
                    rewound_tokens_total_ += static_cast<uint64_t>(a.pre_gen_pos);
                }
                return res;
            }
            if (!have_newest_diff || matched_msgs > best_partial_msgs) {
                best_partial_msgs = matched_msgs;
                newest_diff = std::move(diff);
                have_newest_diff = true;
            }
        }

        if (!saw_session_anchor) {
            res.miss_reason.reason = PrefixMissReason::NoAnchor;
            res.miss_reason.msg_index = -1;
            res.miss_reason.summary = "no anchor for session";
        } else {
            res.miss_reason = std::move(newest_diff);
            res.matched_prefix_msgs = best_partial_msgs;
        }
        last_miss_ = res.miss_reason;
        ++misses_;
        return res;
    }

    size_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return count_;
    }

    PrefixDiffDetail last_miss_reason() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_miss_;
    }

    nlohmann::json stats_json(bool enabled, const ReasoningRestoreCache& rrc) const {
        const auto rc = rrc.counters();
        std::lock_guard<std::mutex> lk(mu_);
        return nlohmann::json{
            {"enabled", enabled},
            {"anchor_capacity", kCapacity},
            {"anchors_live", count_},
            {"lookups", lookups_},
            {"exact_continue_hits", exact_continue_hits_},
            {"rewind_hits", rewind_hits_},
            {"misses", misses_},
            {"rewound_tokens_total", rewound_tokens_total_},
            {"reasoning_restored_turns", reasoning_restored_turns_},
            {"reasoning_cache_entries", rrc.size()},
            {"reasoning_cache_capacity", rrc.capacity()},
            {"reasoning_cache_restored", rc.restored},
            {"reasoning_cache_missed", rc.missed},
            {"reasoning_cache_recorded", rc.recorded},
            {"reasoning_cache_evicted", rc.evicted},
            {"last_miss_reason", prefix_miss_reason_name(last_miss_.reason)},
            {"last_miss_msg_index", last_miss_.msg_index},
            {"last_miss_summary", last_miss_.summary}
        };
    }

private:
    mutable std::mutex mu_;
    std::array<TurnAnchor, kCapacity> ring_{};
    size_t head_ = 0u;
    size_t count_ = 0u;
    uint64_t seq_ = 0u;
    uint64_t lookups_ = 0u;
    uint64_t exact_continue_hits_ = 0u;
    uint64_t rewind_hits_ = 0u;
    uint64_t misses_ = 0u;
    uint64_t rewound_tokens_total_ = 0u;
    uint64_t reasoning_restored_turns_ = 0u;
    PrefixDiffDetail last_miss_{};
};

} // namespace turn_anchor
} // namespace nemochonk
} // namespace hf
