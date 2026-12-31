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
#include "nemochonk_chat.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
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
    nlohmann::json& out_args)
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

// Compare the exact renderer inputs. Trimming content, ignoring tool IDs
// (result ordering), or tolerating missing thinking is unsafe for token reuse.
inline nlohmann::json render_keys(const nlohmann::json& messages) {
    using json = nlohmann::json;
    json keys = json::array();
    for (const auto& m : messages) {
        json fields = json::array({m.contains("reasoning_content")});
        for (const auto* name : {"id", "tool_call_id", "reasoning", "reasoning_content"})
            fields.push_back(m.contains(name) ? m[name] : json());
        if (m.contains("content")) {
            const auto& c = m["content"];
            if (c.is_array()) {
                for (const auto& p : c) {
                    const auto type = rrc_detail::string_field(p, "type");
                    if (type == "image" || type == "image_url" || type == "input_image")
                        fields.push_back({"image", rrc_detail::image_digest(p)});
                    else
                        fields.push_back({"part", p});
                }
            } else if (c.is_string()) {
                fields.push_back({"text", rrc_detail::sha256_hex(c.get_ref<const std::string&>())});
            } else fields.push_back({"value", c});
        }
        json key = {{"role", m.value("role", "")}};
        if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
            key["tool_calls"] = m["tool_calls"];
            for (const auto& tc : m["tool_calls"])
                fields.push_back({tc.contains("id") ? tc["id"] : json(),
                                  tc.contains("call_id") ? tc["call_id"] : json()});
        }
        key["content"] = rrc_detail::sha256_hex(fields.dump());
        keys.push_back(std::move(key));
    }
    return keys;
}

struct ImageSlot {
    size_t pos, index, length;
};

struct TurnAnchor {
    uint64_t session_key = 0ULL;
    size_t msg_count = 0u;
    size_t pre_gen_pos = 0u;
    std::string effort;
    uint64_t tools_hash = 0ULL;
    std::string msgs;
    std::vector<int32_t> ids;
    std::vector<ImageSlot> images;
    std::vector<uint8_t> layout;
    uint64_t seq = 0ULL;
};

struct RewindLookupResult {
    std::vector<int64_t> ids;
    std::vector<ImageSlot> images;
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
    static constexpr size_t kMaxTokens = 1000000;
    static constexpr size_t kMaxMetadata = 4000000;

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        ring_ = {};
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
        uint64_t tools_hash,
        const std::vector<int64_t>& ids = {},
        const std::vector<uint8_t>& layout = {},
        const std::vector<ImageSlot>& images = {})
    {
        if (!msgs.is_array() || ids.size() > kMaxTokens ||
            (!ids.empty() && ids.size() != pre_gen_pos) ||
            std::any_of(ids.begin(), ids.end(), [](int64_t id) { return id < 0 || id > INT32_MAX; })) return;
        const auto serialized = msgs.dump();
        const size_t bytes = serialized.size() + effort.size() + layout.size() + images.size() * sizeof(ImageSlot);
        if (bytes > kMaxMetadata) return;
        std::lock_guard<std::mutex> lk(mu_);
        size_t tokens = ids.size(), metadata = bytes;
        for (const auto& a : ring_) {
            tokens += a.ids.size();
            metadata += a.msgs.size() + a.effort.size() + a.layout.size() + a.images.size() * sizeof(ImageSlot);
        }
        while (count_ && (count_ == kCapacity || tokens > kMaxTokens || metadata > kMaxMetadata)) {
            auto& old = ring_[(head_ + kCapacity - count_) % kCapacity];
            tokens -= old.ids.size();
            metadata -= old.msgs.size() + old.effort.size() + old.layout.size() + old.images.size() * sizeof(ImageSlot);
            old = {};
            --count_;
        }
        TurnAnchor& slot = ring_[head_];
        slot.session_key = session_key;
        slot.msg_count = msgs.size();
        slot.pre_gen_pos = pre_gen_pos;
        slot.effort = effort;
        slot.tools_hash = tools_hash;
        slot.msgs = serialized;
        slot.ids.assign(ids.begin(), ids.end());
        slot.layout = layout;
        slot.images = images;
        slot.seq = ++seq_;
        head_ = (head_ + 1u) % kCapacity;
        if (count_ < kCapacity) ++count_;
    }

    void note_reasoning_restored(size_t count) noexcept {
        if (count == 0u) return;
        std::lock_guard<std::mutex> lk(mu_);
        reasoning_restored_turns_ += static_cast<uint64_t>(count);
    }

    template<class Tokenizer = void>
    RewindLookupResult lookup(
        uint64_t session_key,
        const nlohmann::json& cur_msgs,
        const std::string& cur_effort,
        uint64_t cur_tools_hash,
        bool tolerate_missing_reasoning = true,
        const ChatEncodeOptions* opts = nullptr,
        const Tokenizer* tok = nullptr)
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
            const auto previous = nlohmann::json::parse(a.msgs);
            PrefixDiffDetail diff = compare_messages_prefix(
                previous, cur_msgs, a.effort, cur_effort, a.tools_hash, cur_tools_hash,
                tolerate_missing_reasoning, &matched_msgs);
            if constexpr (!std::is_void_v<Tokenizer>) {
                if (opts && diff.reason == PrefixMissReason::None) {
                    if (a.ids.empty() || !tok || !safe_cut(a, cur_msgs, *opts)) {
                        diff.reason = PrefixMissReason::Unknown;
                    } else {
                        res.ids.assign(a.ids.begin(), a.ids.end());
                        res.images = a.images;
                        if (!refresh_arguments(previous, cur_msgs, *tok, res) ||
                            (cur_session_rank && !std::equal(a.ids.begin(), a.ids.end(),
                                                             res.ids.begin(), res.ids.end()))) {
                            diff.reason = PrefixMissReason::ToolCallArgsMismatch;
                            res.ids.clear();
                            res.images.clear();
                        }
                    }
                }
            }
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

    // Called after prefill, when the engine has actually kept or restored
    // this many matching tokens. A lookup alone is only a candidate.
    bool confirm_rewind(const RewindLookupResult& rw, size_t reused) {
        if (!rw.rewound || !rw.rewind_pre_gen_pos || reused < rw.rewind_pre_gen_pos) return false;
        std::lock_guard<std::mutex> lk(mu_);
        ++rewind_hits_;
        rewound_tokens_total_ += rw.rewind_pre_gen_pos;
        return true;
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
    static bool safe_cut(const TurnAnchor& a, const nlohmann::json& cur,
                         const ChatEncodeOptions& opts) {
        if (!opts.preserve_thinking || a.msg_count >= cur.size() ||
            a.layout.empty() != opts.effort_layout.empty() ||
            a.layout.size() > opts.effort_layout.size() ||
            !std::equal(a.layout.begin(), a.layout.end(), opts.effort_layout.begin())) return false;
        size_t users = 0;
        for (size_t i = 0; i < a.msg_count; ++i) users += cur[i]["role"] == "user";
        if (!users || (!a.layout.empty() && users > a.layout.size())) return false;
        // A new result could reorder the preceding run across the cut.
        return cur[a.msg_count - 1]["role"] != "tool" || cur[a.msg_count]["role"] != "tool";
    }

    // The full renderer preserves argument spelling. Semantic equivalence
    // permits reuse of all other segments, never stale argument bytes.
    static bool refresh_arguments(const nlohmann::json& prev, const nlohmann::json& cur,
                                  const TekkenTokenizer& tok, RewindLookupResult& rw) {
        size_t pos = 0;
        for (size_t i = 0; i < prev.size(); ++i) {
            if (prev[i]["role"] != "assistant" || !prev[i].contains("tool_calls")) continue;
            const auto& calls = prev[i]["tool_calls"];
            for (size_t j = 0; j < calls.size(); ++j) {
                while (pos < rw.ids.size() && rw.ids[pos] != tok.args_id()) ++pos;
                if (pos == rw.ids.size()) return false;
                const size_t begin = ++pos;
                while (pos < rw.ids.size() && !tok.is_special_token(rw.ids[pos])) ++pos;
                const auto& next = cur[i]["tool_calls"][j];
                if (calls[j].dump() == next.dump()) continue;
                if (pos == rw.ids.size()) return false;
                std::string name;
                nlohmann::json args;
                if (!extract_tool_call_pair(next, name, args)) return false;
                std::string raw = args.is_string() ? args.get<std::string>() : args.dump();
                if (args.is_null() || raw.empty()) raw = "{}";
                const auto piece = tok.tokenize_segment(raw, false);
                for (auto& image : rw.images)
                    if (image.pos >= pos) image.pos = image.pos - (pos - begin) + piece.size();
                rw.ids.erase(rw.ids.begin() + begin, rw.ids.begin() + pos);
                rw.ids.insert(rw.ids.begin() + begin, piece.begin(), piece.end());
                pos = begin + piece.size();
            }
        }
        return true;
    }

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

// Per-request state shared by streaming and non-streaming handlers.
struct TurnRender {
    uint64_t session = 0, tools_hash = 0;
    std::string options;
    nlohmann::json keys;
    std::vector<uint8_t> layout;
    RewindLookupResult hit;
    bool eligible = false;

    void prepare(TurnAnchorRewindRing& ring, const TekkenTokenizer& tok,
                 const nlohmann::json& messages, const nlohmann::json& tools,
                 const ChatEncodeOptions& opts, std::string_view session_id,
                 bool vision) {
        eligible = opts.preserve_thinking;
        if (!eligible) return;
        session = session_id.empty() ? ReasoningRestoreCache::fallback_session_hash(messages)
                                     : compute_session_key(session_id);
        tools_hash = compute_canonical_tools_hash(tools);
        options = nlohmann::json::array({opts.reasoning_effort, opts.enable_thinking.value_or(true),
                                         opts.enable_thinking.has_value(), opts.add_generation_prompt,
                                         opts.preserve_thinking, vision}).dump();
        layout = opts.effort_layout;
        keys = render_keys(messages);
        hit = ring.lookup(session, keys, options, tools_hash, false, &opts, &tok);
    }

    std::vector<int64_t> render(const Mistral5ChatEncoder& chat, const nlohmann::json& messages,
                                const nlohmann::json& tools, const ChatEncodeOptions& opts) {
        auto tail = chat.render_tokens(messages, tools, opts, hit.anchor_msg_count);
        if (!hit.matched) return tail;
        auto ids = std::move(hit.ids);
        ids.insert(ids.end(), tail.begin(), tail.end());
        return ids;
    }

    void record(TurnAnchorRewindRing& ring, const std::vector<int64_t>& ids) const {
        if (eligible) ring.record_anchor(session, keys, ids.size(), options, tools_hash, ids, layout, hit.images);
    }
};

template<class ImageLength, class AppendImage, class Special>
void render_vision_tokens(const Mistral5ChatEncoder& chat, const TekkenTokenizer& tok,
                          const nlohmann::json& sanitized_msgs, const nlohmann::json& prompt_tools,
                          const ChatEncodeOptions& copts, const std::string& sentinel_prefix,
                          TurnRender* turn, std::vector<int64_t>& out_prompt_ids,
                          ImageLength image_length, AppendImage append_image, Special on_special) {
    // Rebuild every embedding override from this request. Only text token
    // ranges are copied. A new resize plan invalidates the cached cut.
    if (turn && turn->hit.matched) {
        auto& hit = turn->hit;
        bool valid = true;
        size_t end = 0;
        for (const auto& slot : hit.images) {
            if (!slot.length || slot.pos < end || slot.pos > hit.ids.size() ||
                slot.length > hit.ids.size() - slot.pos || image_length(slot.index) != slot.length) {
                valid = false;
                break;
            }
            end = slot.pos + slot.length;
        }
        if (!valid) hit = {};
        auto slots = std::move(hit.images);
        hit.images.clear();
        size_t pos = 0;
        for (const auto& slot : slots) {
            out_prompt_ids.insert(out_prompt_ids.end(), hit.ids.begin() + pos, hit.ids.begin() + slot.pos);
            append_image(slot.index);
            pos = slot.pos + slot.length;
        }
        out_prompt_ids.insert(out_prompt_ids.end(), hit.ids.begin() + pos, hit.ids.end());
        hit.ids = {};
    }
    const auto segs = chat.encode_segments(sanitized_msgs, prompt_tools, copts,
                                           turn ? turn->hit.anchor_msg_count : 0);
    for (const auto& seg : segs) {
        if (seg.allow_special) {
            auto piece = tok.tokenize_segment(seg.text, true);
            out_prompt_ids.insert(out_prompt_ids.end(), piece.begin(), piece.end());
            on_special(seg.text);
            continue;
        }
        size_t pos = 0;
        while (pos < seg.text.size()) {
            const size_t hit = seg.text.find(sentinel_prefix, pos);
            if (hit == std::string::npos) {
                auto piece = tok.tokenize_segment(std::string_view(seg.text).substr(pos), false);
                out_prompt_ids.insert(out_prompt_ids.end(), piece.begin(), piece.end());
                break;
            }
            if (hit > pos) {
                auto piece = tok.tokenize_segment(
                    std::string_view(seg.text).substr(pos, hit - pos), false);
                out_prompt_ids.insert(out_prompt_ids.end(), piece.begin(), piece.end());
            }
            const size_t num_start = hit + sentinel_prefix.size();
            const size_t end_delim = seg.text.find('\x1e', num_start);
            if (end_delim == std::string::npos) {
                throw std::runtime_error("opticpak: malformed internal image sentinel");
            }
            const size_t img_idx = static_cast<size_t>(
                std::stoull(seg.text.substr(num_start, end_delim - num_start)));
            append_image(img_idx);
            pos = end_delim + 1u;
        }
    }
}

} // namespace turn_anchor
} // namespace nemochonk
} // namespace hf
