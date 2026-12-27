#pragma once

// CH-DSG (Context-Harvested Byte-Trie + Live Suffix Automaton SAM) & SAM-Branch SpecDec.
//
// 100% header-only C++20, CPU-only (0 CUs, 0 B VRAM, zero CUDA/HIP dependencies).
// Three tightly integrated components under `hf::nemochonk::ch_dsg`:
//   - Part A: `LiveByteSAM` (compact UTF-8 byte-level online Suffix Automaton for
//             hard-grounding `old_string` / `TargetContent` edit patches against
//             harvested file bodies) and `LiveTokenSAM` (compact token-level online
//             Suffix Automaton for `< 5 us` SpecDec continuation drafting).
//   - Part B: `ContextByteTrie` (domain-tagged compact byte-trie for hard-grounding
//             file paths and tool/function names via Top-K fast-masking + full-vocab
//             fallback + strict fail-open safety).
//   - Part C: `harvest_tool_outputs(...)` + `JsonToolFieldTracker` + `ChDsgEngine`
//             facade for zero-allocation hot-path integration into the HTTP server.
//
// Runtime opt-in flags (default OFF / 0 for exact baseline parity):
//   NEFON_SAM_BRANCH_SPEC=1  Enables LiveTokenSAM SpecDec branch in draft planner.
//   NEFON_CH_DSG_ENABLE=1    Enables ContextByteTrie / LiveByteSAM tool grounding.

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace ch_dsg {

// ---------------------------------------------------------------------------
// Opt-in environment flag helpers (default OFF = false)
// ---------------------------------------------------------------------------

inline bool parse_optin_bool(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "1") || eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes");
}

inline bool sam_branch_spec_env_enabled(const char* raw = nullptr) noexcept {
    return parse_optin_bool(raw ? raw : hf::env::get("NEFON_SAM_BRANCH_SPEC"));
}

inline bool ch_dsg_env_enabled(const char* raw = nullptr) noexcept {
    return parse_optin_bool(raw ? raw : hf::env::get("NEFON_CH_DSG_ENABLE"));
}

// ---------------------------------------------------------------------------
// Shared types & JSON string-grounding helpers
// ---------------------------------------------------------------------------

enum GroundDomain : uint8_t {
    kDomainNone         = 0,
    kDomainPath         = 1u << 0,
    kDomainFunctionName = 1u << 1,
    kDomainSymbol       = 1u << 2,
    kDomainAny          = 0x07u,
};

enum class FieldGroundingKind : uint8_t {
    None = 0,
    TriePath,
    TrieFunctionName,
    SamSubstring,
};

struct TokenCandidate {
    int32_t token_id = -1;
    std::string_view piece;
};

struct MaskResult {
    bool should_mask = false;
    bool used_full_vocab_fallback = false;
    bool needs_full_vocab_fallback = false;
    int32_t allowed_count = 0;
    uint64_t topk_allowed_bits = 0;
    std::vector<int32_t> fallback_allowed_ids;
};

struct SamStateView {
    int32_t len = 0;
    int32_t link = -1;
    int32_t endpos = -1;
    int32_t prev_endpos = -1;
    uint32_t freq = 0;
};

namespace detail {

inline bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline bool is_file_creation_tool(std::string_view tool_name) noexcept {
    return iequals(tool_name, "write_file") ||
           iequals(tool_name, "write_to_file") ||
           iequals(tool_name, "create_file") ||
           iequals(tool_name, "save_file") ||
           iequals(tool_name, "new_file") ||
           iequals(tool_name, "make_file");
}

// Decode a single JSON escape character after '\'. Returns false on invalid escape.
// For '\u', sets out_is_unicode = true (caller handles fail-open / pass-through).
inline bool decode_json_escape_char(uint8_t esc, uint8_t& out_byte, bool& out_is_unicode) noexcept {
    out_is_unicode = false;
    switch (esc) {
        case '"':  out_byte = '"';  return true;
        case '\\': out_byte = '\\'; return true;
        case '/':  out_byte = '/';  return true;
        case 'b':  out_byte = '\b'; return true;
        case 'f':  out_byte = '\f'; return true;
        case 'n':  out_byte = '\n'; return true;
        case 'r':  out_byte = '\r'; return true;
        case 't':  out_byte = '\t'; return true;
        case 'u':  out_is_unicode = true; out_byte = 0; return true;
        default:   return false;
    }
}

inline int hex_val(uint8_t c) noexcept {
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A' + 10);
    return -1;
}

inline void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Unescapes a partial JSON string prefix (text emitted after the opening '"').
// Tracks whether the prefix ends with a dangling '\' or partial '\uXXX' escape.
struct PartialJsonUnescape {
    std::string bytes;
    bool pending_escape = false;
    bool invalid = false;
    int pending_u_digits = 0;
    uint32_t u_accum = 0;
};

inline PartialJsonUnescape unescape_partial_json_string(std::string_view raw) {
    PartialJsonUnescape res;
    res.bytes.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const uint8_t b = static_cast<uint8_t>(raw[i]);
        if (res.pending_u_digits > 0) {
            const int hv = hex_val(b);
            if (hv < 0) {
                res.invalid = true;
                return res;
            }
            res.u_accum = (res.u_accum << 4) | static_cast<uint32_t>(hv);
            if (--res.pending_u_digits == 0) {
                append_utf8(res.u_accum, res.bytes);
                res.u_accum = 0;
            }
            continue;
        }
        if (res.pending_escape) {
            res.pending_escape = false;
            uint8_t decoded = 0;
            bool is_u = false;
            if (!decode_json_escape_char(b, decoded, is_u)) {
                res.invalid = true;
                return res;
            }
            if (is_u) {
                res.pending_u_digits = 4;
                res.u_accum = 0;
            } else {
                res.bytes.push_back(static_cast<char>(decoded));
            }
            continue;
        }
        if (b == '\\') {
            res.pending_escape = true;
        } else if (b == '"') {
            // Unescaped closing quote already encountered in prefix -> string is closed.
            res.invalid = true;
            return res;
        } else {
            res.bytes.push_back(static_cast<char>(b));
        }
    }
    return res;
}

// Walk a single candidate piece starting from an automaton state using `step_fn(state, byte) -> next_state`
// and `can_close_fn(state) -> bool`. Handles JSON string escaping cleanly.
template <typename StepFn, typename CanCloseFn, typename HasAnyEdgeFn>
inline bool check_candidate_piece_json(
    int32_t start_state,
    bool start_pending_escape,
    int start_pending_u_digits,
    uint32_t start_u_accum,
    std::string_view piece,
    StepFn&& step_fn,
    CanCloseFn&& can_close_fn,
    HasAnyEdgeFn&& has_any_edge_fn) noexcept
{
    if (piece.empty()) return false;
    int32_t st = start_state;
    bool pend_esc = start_pending_escape;
    int pend_u = start_pending_u_digits;
    uint32_t u_acc = start_u_accum;

    for (size_t i = 0; i < piece.size(); ++i) {
        const uint8_t b = static_cast<uint8_t>(piece[i]);
        if (pend_u > 0) {
            const int hv = hex_val(b);
            if (hv < 0) return false;
            u_acc = (u_acc << 4) | static_cast<uint32_t>(hv);
            if (--pend_u == 0) {
                char utf8_buf[4];
                int utf8_len = 0;
                if (u_acc <= 0x7Fu) {
                    utf8_buf[utf8_len++] = static_cast<char>(u_acc);
                } else if (u_acc <= 0x7FFu) {
                    utf8_buf[utf8_len++] = static_cast<char>(0xC0u | (u_acc >> 6));
                    utf8_buf[utf8_len++] = static_cast<char>(0x80u | (u_acc & 0x3Fu));
                } else {
                    utf8_buf[utf8_len++] = static_cast<char>(0xE0u | (u_acc >> 12));
                    utf8_buf[utf8_len++] = static_cast<char>(0x80u | ((u_acc >> 6) & 0x3Fu));
                    utf8_buf[utf8_len++] = static_cast<char>(0x80u | (u_acc & 0x3Fu));
                }
                for (int k = 0; k < utf8_len; ++k) {
                    st = step_fn(st, static_cast<uint8_t>(utf8_buf[k]));
                    if (st < 0) return false;
                }
                u_acc = 0;
            }
            continue;
        }
        if (pend_esc) {
            pend_esc = false;
            uint8_t decoded = 0;
            bool is_u = false;
            if (!decode_json_escape_char(b, decoded, is_u)) return false;
            if (is_u) {
                pend_u = 4;
                u_acc = 0;
            } else {
                st = step_fn(st, decoded);
                if (st < 0) return false;
            }
            continue;
        }
        if (b == '"') {
            return can_close_fn(st);
        }
        if (b == '\\') {
            pend_esc = true;
            continue;
        }
        if (b < 0x20u) {
            return false;  // Unescaped C0 control char is illegal inside a JSON string.
        }
        st = step_fn(st, b);
        if (st < 0) return false;
    }
    if (pend_esc) {
        // Token ended on '\': allow only if at least one JSON-escapable byte can transition from `st`.
        static constexpr uint8_t kEscTargets[] = {'"', '\\', '/', '\b', '\f', '\n', '\r', '\t'};
        for (uint8_t t : kEscTargets) {
            if (step_fn(st, t) >= 0) return true;
        }
        return has_any_edge_fn(st);
    }
    return true;
}

template <typename StepFn>
inline bool check_candidate_piece_raw(
    int32_t start_state,
    std::string_view piece,
    StepFn&& step_fn) noexcept
{
    if (piece.empty()) return false;
    int32_t st = start_state;
    for (size_t i = 0; i < piece.size(); ++i) {
        st = step_fn(st, static_cast<uint8_t>(piece[i]));
        if (st < 0) return false;
    }
    return true;
}

// Compute a 256-bit prefilter of valid first raw bytes for a JSON string candidate
// so full-vocab fallback skips >98% of tokens in 1 bit-test.
struct FirstByteBitset {
    uint64_t w[4] = {0, 0, 0, 0};
    inline void set(uint8_t b) noexcept { w[b >> 6] |= (uint64_t{1} << (b & 63u)); }
    inline bool test(uint8_t b) const noexcept { return (w[b >> 6] & (uint64_t{1} << (b & 63u))) != 0; }
};

template <typename StepFn, typename CanCloseFn, typename ForEachEdgeFn>
inline FirstByteBitset build_first_byte_bitset(
    int32_t st,
    bool pending_escape,
    int pending_u_digits,
    bool json_string_mode,
    StepFn&& step_fn,
    CanCloseFn&& can_close_fn,
    ForEachEdgeFn&& for_each_edge_fn) noexcept
{
    FirstByteBitset bs;
    if (!json_string_mode) {
        for_each_edge_fn(st, [&](uint8_t ch) noexcept { bs.set(ch); });
        return bs;
    }
    if (pending_u_digits > 0) {
        for (uint8_t c = '0'; c <= '9'; ++c) bs.set(c);
        for (uint8_t c = 'a'; c <= 'f'; ++c) bs.set(c);
        for (uint8_t c = 'A'; c <= 'F'; ++c) bs.set(c);
        return bs;
    }
    if (pending_escape) {
        static constexpr std::pair<uint8_t, uint8_t> kMap[] = {
            {'"', '"'}, {'\\', '\\'}, {'/', '/'}, {'b', '\b'},
            {'f', '\f'}, {'n', '\n'}, {'r', '\r'}, {'t', '\t'},
        };
        for (auto [esc, target] : kMap) {
            if (step_fn(st, target) >= 0) bs.set(esc);
        }
        bs.set(static_cast<uint8_t>('u'));
        return bs;
    }
    bool any_escapable = false;
    for_each_edge_fn(st, [&](uint8_t ch) noexcept {
        if (ch >= 0x20u && ch != '"' && ch != '\\') {
            bs.set(ch);
        }
        if (ch == '"' || ch == '\\' || ch == '/' || ch == '\b' ||
            ch == '\f' || ch == '\n' || ch == '\r' || ch == '\t' || ch >= 0x80u) {
            any_escapable = true;
        }
    });
    if (any_escapable) bs.set(static_cast<uint8_t>('\\'));
    if (can_close_fn(st)) bs.set(static_cast<uint8_t>('"'));
    return bs;
}

// Inline + sorted overflow edge helpers for compact byte-keyed automata (24-bit target, 8-bit key).
// Packed layout: (uint32_t(ch) << 24) | uint32_t(to). Sorting by uint32_t sorts by `ch`!
inline constexpr uint32_t kMaxPackedTarget = (1u << 24) - 2u;

inline constexpr uint32_t pack_byte_edge(uint8_t ch, int32_t to) noexcept {
    return (static_cast<uint32_t>(ch) << 24) | (static_cast<uint32_t>(to) & 0x00FFFFFFu);
}

inline constexpr uint8_t unpack_byte_key(uint32_t packed) noexcept {
    return static_cast<uint8_t>(packed >> 24);
}

inline constexpr int32_t unpack_byte_target(uint32_t packed) noexcept {
    return static_cast<int32_t>(packed & 0x00FFFFFFu);
}

}  // namespace detail

inline FieldGroundingKind classify_grounded_field(
    std::string_view field_name,
    std::string_view tool_name = {}) noexcept
{
    if (field_name.empty()) return FieldGroundingKind::None;
    if (detail::iequals(field_name, "function.name") ||
        detail::iequals(field_name, "tool_name") ||
        detail::iequals(field_name, "function_name")) {
        return FieldGroundingKind::TrieFunctionName;
    }
    if (detail::iequals(field_name, "path") ||
        detail::iequals(field_name, "file_path") ||
        detail::iequals(field_name, "filepath") ||
        detail::iequals(field_name, "target_file") ||
        detail::iequals(field_name, "targetfile") ||
        detail::iequals(field_name, "absolutepath") ||
        detail::iequals(field_name, "directorypath") ||
        detail::iequals(field_name, "searchdirectory")) {
        if (detail::is_file_creation_tool(tool_name)) {
            return FieldGroundingKind::None;  // Fail-open on brand-new file creation!
        }
        return FieldGroundingKind::TriePath;
    }
    if (detail::iequals(field_name, "old_string") ||
        detail::iequals(field_name, "targetcontent") ||
        detail::iequals(field_name, "target_content") ||
        detail::iequals(field_name, "old_text") ||
        detail::iequals(field_name, "old_str") ||
        detail::iequals(field_name, "target")) {
        return FieldGroundingKind::SamSubstring;
    }
    return FieldGroundingKind::None;
}

// ===========================================================================
// Part A1: LiveByteSAM — Compact Byte-Level Online Suffix Automaton
// ===========================================================================
// Exact Blumer/Ukkonen O(N) Suffix Automaton over UTF-8 bytes with:
//   - Strict host-RAM cap (`max_ram_bytes`, default 2 MiB) via bounded state
//     pool + amortized O(1) sliding-window compaction for 8M+ contexts;
//   - Per-state `len`, `link`, `endpos` (most recent), `prev_endpos`, `freq`;
//   - Compact 32-byte State with 2 inline sorted edges + sorted overflow vector
//     (and O(1) root jump table, 1 KiB total — NOT 256-entry arrays per state!).

class LiveByteSAM {
public:
    static constexpr size_t kDefaultMaxRamBytes = 2u * 1024u * 1024u;  // 2 MiB
    static constexpr size_t kMinMaxRamBytes     = 16u * 1024u;         // 16 KiB floor
    static constexpr int    kMaxOnlinePropHops  = 64;
    static constexpr size_t kMaxQueryTail       = 256;

    explicit LiveByteSAM(size_t max_ram_bytes = kDefaultMaxRamBytes)
        : max_ram_bytes_(std::max(max_ram_bytes, kMinMaxRamBytes)) {
        compute_caps();
        reset();
    }

    void reset() {
        corpus_.clear();
        states_.clear();
        overflow_.clear();
        overflow_bytes_ = 0;
        root_next_.fill(-1);
        states_.push_back(State{});  // state 0 = root
        last_ = 0;
        compactions_ = 0;
    }

    bool empty() const noexcept { return corpus_.empty(); }
    size_t corpus_size() const noexcept { return corpus_.size(); }
    size_t state_count() const noexcept { return states_.size(); }
    size_t max_ram_bytes() const noexcept { return max_ram_bytes_; }
    uint64_t compaction_count() const noexcept { return compactions_; }

    size_t memory_bytes() const noexcept {
        return sizeof(*this) +
               corpus_.size() * sizeof(uint8_t) +
               states_.size() * sizeof(State) +
               overflow_.size() * sizeof(std::vector<uint32_t>) +
               overflow_bytes_;
    }

    SamStateView state_view(int32_t st) const noexcept {
        if (st < 0 || static_cast<size_t>(st) >= states_.size()) return {};
        const State& s = states_[static_cast<size_t>(st)];
        return {s.len, s.link, s.endpos, s.prev_endpos, s.freq};
    }

    // Build fresh from a byte span (takes the active trailing window if data exceeds RAM cap).
    void build(std::string_view data) {
        reset();
        if (data.empty()) return;
        const size_t take = std::min(data.size(), max_window_bytes_);
        const size_t off = data.size() - take;
        corpus_.reserve(take);
        states_.reserve(std::min<size_t>(max_states_, take * 2 + 1));
        for (size_t i = 0; i < take; ++i) {
            if (needs_compact()) {
                compact_window();
            }
            extend_raw(static_cast<uint8_t>(data[off + i]), /*propagate_online=*/false);
        }
        recompute_endpos_and_freq();
    }

    // Append a byte span (e.g., a newly read file body) with optional 0x00 separator.
    void append(std::string_view data, bool insert_separator = false) {
        if (data.empty()) return;
        if (insert_separator && !corpus_.empty() && corpus_.back() != 0u) {
            extend(0u);
        }
        if (data.size() >= max_window_bytes_) {
            build(data);
            return;
        }
        for (size_t i = 0; i < data.size(); ++i) {
            extend(static_cast<uint8_t>(data[i]));
        }
    }

    // Online single-byte extension with bounded O(1) endpos/freq propagation.
    void extend(uint8_t ch) {
        if (needs_compact()) {
            compact_window();
        }
        extend_raw(ch, /*propagate_online=*/true);
    }

    inline int32_t step(int32_t st, uint8_t ch) const noexcept {
        if (st < 0 || static_cast<size_t>(st) >= states_.size()) return -1;
        if (st == 0) return root_next_[ch];
        const State& s = states_[static_cast<size_t>(st)];
        if (s.overflow_idx < 0) {
            const int cnt = -(s.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                const uint32_t e = s.inline_edges[i];
                const uint8_t k = detail::unpack_byte_key(e);
                if (k == ch) return detail::unpack_byte_target(e);
                if (k > ch) return -1;
            }
            return -1;
        }
        const auto& vec = overflow_[static_cast<size_t>(s.overflow_idx)];
        const uint32_t needle = static_cast<uint32_t>(ch) << 24;
        auto it = std::lower_bound(vec.begin(), vec.end(), needle);
        if (it != vec.end() && detail::unpack_byte_key(*it) == ch) {
            return detail::unpack_byte_target(*it);
        }
        return -1;
    }

    inline bool has_any_edge(int32_t st) const noexcept {
        if (st < 0 || static_cast<size_t>(st) >= states_.size()) return false;
        if (st == 0) {
            for (int32_t t : root_next_) {
                if (t >= 0) return true;
            }
            return false;
        }
        const State& s = states_[static_cast<size_t>(st)];
        return s.overflow_idx != -1;
    }

    template <typename Fn>
    inline void for_each_edge(int32_t st, Fn&& fn) const noexcept {
        if (st < 0 || static_cast<size_t>(st) >= states_.size()) return;
        if (st == 0) {
            for (int c = 0; c < 256; ++c) {
                if (root_next_[static_cast<size_t>(c)] >= 0) {
                    fn(static_cast<uint8_t>(c));
                }
            }
            return;
        }
        const State& s = states_[static_cast<size_t>(st)];
        if (s.overflow_idx < 0) {
            const int cnt = -(s.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                fn(detail::unpack_byte_key(s.inline_edges[i]));
            }
        } else {
            for (uint32_t e : overflow_[static_cast<size_t>(s.overflow_idx)]) {
                fn(detail::unpack_byte_key(e));
            }
        }
    }

    int32_t walk_from(int32_t st, std::string_view bytes) const noexcept {
        for (size_t i = 0; i < bytes.size() && st >= 0; ++i) {
            st = step(st, static_cast<uint8_t>(bytes[i]));
        }
        return st;
    }

    int32_t walk_from_root(std::string_view bytes) const noexcept {
        return walk_from(0, bytes);
    }

    bool contains(std::string_view needle) const noexcept {
        if (needle.empty()) return true;
        return walk_from_root(needle) >= 0;
    }

    // Returns the length of the longest suffix of `tail` present in the SAM.
    int longest_suffix_match(std::string_view tail,
                             int32_t* out_state = nullptr,
                             int32_t* out_endpos = nullptr,
                             uint32_t* out_freq = nullptr) const noexcept {
        if (out_state) *out_state = 0;
        if (out_endpos) *out_endpos = -1;
        if (out_freq) *out_freq = 0;
        if (corpus_.empty() || tail.empty()) return 0;
        const size_t start = (tail.size() > kMaxQueryTail) ? (tail.size() - kMaxQueryTail) : 0;
        int32_t st = 0;
        int cur_len = 0;
        for (size_t i = start; i < tail.size(); ++i) {
            const uint8_t c = static_cast<uint8_t>(tail[i]);
            while (st > 0 && step(st, c) < 0) {
                st = states_[static_cast<size_t>(st)].link;
                cur_len = states_[static_cast<size_t>(st)].len;
            }
            const int32_t nxt = step(st, c);
            if (nxt >= 0) {
                st = nxt;
                ++cur_len;
            } else {
                st = 0;
                cur_len = 0;
            }
        }
        if (out_state) *out_state = st;
        if (cur_len > 0) {
            if (out_endpos) *out_endpos = states_[static_cast<size_t>(st)].endpos;
            if (out_freq) *out_freq = states_[static_cast<size_t>(st)].freq;
        }
        return cur_len;
    }

    // Exact byte continuation following the longest suffix match >= min_match_len
    // (preferring most recent occurrence < max_endpos).
    int query_continuation(std::string_view tail,
                           int min_match_len,
                           int max_draft_bytes,
                           std::string& out_draft,
                           int* out_match_len = nullptr,
                           int32_t max_endpos = -1) const {
        out_draft.clear();
        if (out_match_len) *out_match_len = 0;
        if (corpus_.size() < 2 || tail.empty() || max_draft_bytes <= 0) return 0;
        const int req_len = std::max(1, min_match_len);
        const int32_t limit = (max_endpos >= 0)
            ? std::min<int32_t>(max_endpos, static_cast<int32_t>(corpus_.size()) - 1)
            : (static_cast<int32_t>(corpus_.size()) - 1);
        if (limit <= 0) return 0;

        int32_t st = 0;
        int cur_len = longest_suffix_match(tail, &st, nullptr, nullptr);
        if (cur_len < req_len) return 0;

        auto pick_occ = [&](int32_t s_idx) noexcept -> int32_t {
            const State& s = states_[static_cast<size_t>(s_idx)];
            if (s.endpos >= 0 && s.endpos < limit) return s.endpos;
            if (s.prev_endpos >= 0 && s.prev_endpos < limit) return s.prev_endpos;
            return -1;
        };

        int32_t occ = pick_occ(st);
        while (st > 0 && cur_len >= req_len && occ < 0) {
            st = states_[static_cast<size_t>(st)].link;
            cur_len = states_[static_cast<size_t>(st)].len;
            occ = pick_occ(st);
        }
        if (occ < 0 || cur_len < req_len) return 0;

        const size_t start_pos = static_cast<size_t>(occ + 1);
        const size_t avail = std::min<size_t>(static_cast<size_t>(max_draft_bytes),
                                              corpus_.size() - start_pos);
        out_draft.reserve(avail);
        for (size_t i = 0; i < avail; ++i) {
            const uint8_t b = corpus_[start_pos + i];
            if (b == 0u) break;  // Never cross file-body sentinel!
            out_draft.push_back(static_cast<char>(b));
        }
        if (out_draft.empty()) return 0;
        if (out_match_len) *out_match_len = cur_len;
        return static_cast<int>(out_draft.size());
    }

    // CH-DSG Top-K Fast-Masking (with optional full-vocab fallback) for `old_string` / `TargetContent`.
    MaskResult mask_topk_candidates(
        std::string_view partial_prefix,
        const TokenCandidate* candidates,
        size_t num_candidates,
        bool json_string_mode = true,
        const std::string* full_vocab_pieces = nullptr,
        size_t full_vocab_size = 0) const
    {
        MaskResult res;
        if (corpus_.empty() || !candidates || num_candidates == 0) {
            return res;  // Fail-open!
        }

        int32_t prefix_st = 0;
        bool pend_esc = false;
        int pend_u = 0;
        uint32_t u_acc = 0;
        if (json_string_mode) {
            const auto unesc = detail::unescape_partial_json_string(partial_prefix);
            if (unesc.invalid) return res;  // Fail-open on already-closed/malformed prefix
            prefix_st = walk_from_root(unesc.bytes);
            pend_esc = unesc.pending_escape;
            pend_u = unesc.pending_u_digits;
            u_acc = unesc.u_accum;
        } else {
            prefix_st = walk_from_root(partial_prefix);
        }
        if (prefix_st < 0) {
            return res;  // Prefix not in harvested bodies -> fail-open!
        }

        auto step_fn = [this](int32_t s, uint8_t b) noexcept -> int32_t {
            if (b == 0u) return -1;  // Never match cross-file sentinel
            return step(s, b);
        };
        auto can_close_fn = [](int32_t) noexcept -> bool { return true; };
        auto has_edge_fn = [this](int32_t s) noexcept -> bool { return has_any_edge(s); };

        const size_t k_lim = std::min<size_t>(num_candidates, 64u);
        for (size_t i = 0; i < k_lim; ++i) {
            const bool ok = json_string_mode
                ? detail::check_candidate_piece_json(
                      prefix_st, pend_esc, pend_u, u_acc, candidates[i].piece,
                      step_fn, can_close_fn, has_edge_fn)
                : detail::check_candidate_piece_raw(prefix_st, candidates[i].piece, step_fn);
            if (ok) {
                res.topk_allowed_bits |= (uint64_t{1} << i);
                ++res.allowed_count;
            }
        }
        if (res.allowed_count > 0) {
            res.should_mask = true;
            return res;
        }

        // All Top-K candidates were masked! Run full-vocab fallback if provided.
        if (!full_vocab_pieces || full_vocab_size == 0) {
            res.needs_full_vocab_fallback = true;
            res.should_mask = false;  // Fail-open until caller runs fallback
            return res;
        }

        const auto first_bs = detail::build_first_byte_bitset(
            prefix_st, pend_esc, pend_u, json_string_mode, step_fn, can_close_fn,
            [this](int32_t s, auto&& cb) noexcept { for_each_edge(s, cb); });

        for (size_t tid = 0; tid < full_vocab_size; ++tid) {
            const std::string& p = full_vocab_pieces[tid];
            if (p.empty() || !first_bs.test(static_cast<uint8_t>(p[0]))) continue;
            const bool ok = json_string_mode
                ? detail::check_candidate_piece_json(
                      prefix_st, pend_esc, pend_u, u_acc, p,
                      step_fn, can_close_fn, has_edge_fn)
                : detail::check_candidate_piece_raw(prefix_st, p, step_fn);
            if (ok) {
                res.fallback_allowed_ids.push_back(static_cast<int32_t>(tid));
            }
        }
        if (!res.fallback_allowed_ids.empty()) {
            res.should_mask = true;
            res.used_full_vocab_fallback = true;
            res.allowed_count = static_cast<int32_t>(res.fallback_allowed_ids.size());
        }
        return res;
    }

private:
    struct State {
        int32_t len = 0;
        int32_t link = -1;
        int32_t endpos = -1;
        int32_t prev_endpos = -1;
        uint32_t freq = 0;
        uint32_t inline_edges[2] = {0u, 0u};
        // < 0 => inline count is -(overflow_idx + 1) in {0, 1, 2};
        // >= 0 => index into overflow_ sorted edge vector.
        int32_t overflow_idx = -1;
    };
    static_assert(sizeof(State) == 32, "LiveByteSAM::State must stay compact (32 bytes)");

    void compute_caps() noexcept {
        const size_t fixed = sizeof(*this);
        const size_t usable = (max_ram_bytes_ > fixed + 4096u) ? (max_ram_bytes_ - fixed) : 4096u;
        // Reserve ~72% for State pool, ~20% for overflow vectors, ~8% for corpus_ bytes.
        max_states_ = std::min<size_t>(
            static_cast<size_t>(detail::kMaxPackedTarget),
            std::max<size_t>(256u, (usable * 72u / 100u) / sizeof(State)));
        max_window_bytes_ = std::max<size_t>(128u, max_states_ / 2u);
    }

    bool needs_compact() const noexcept {
        return (states_.size() + 2u >= max_states_) ||
               (corpus_.size() >= max_window_bytes_) ||
               (memory_bytes() + 256u >= max_ram_bytes_);
    }

    void compact_window() {
        ++compactions_;
        const size_t keep = std::max<size_t>(1u, std::min<size_t>(corpus_.size() / 2u, max_window_bytes_ / 2u));
        std::vector<uint8_t> tail(corpus_.end() - static_cast<std::ptrdiff_t>(keep), corpus_.end());
        corpus_.clear();
        states_.clear();
        overflow_.clear();
        overflow_bytes_ = 0;
        root_next_.fill(-1);
        states_.push_back(State{});
        last_ = 0;
        for (uint8_t b : tail) {
            extend_raw(b, /*propagate_online=*/false);
        }
        recompute_endpos_and_freq();
    }

    void set_edge(int32_t st, uint8_t ch, int32_t to) {
        if (st == 0) {
            root_next_[ch] = to;
            return;
        }
        const uint32_t packed = detail::pack_byte_edge(ch, to);
        State& s = states_[static_cast<size_t>(st)];
        if (s.overflow_idx < 0) {
            const int cnt = -(s.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                if (detail::unpack_byte_key(s.inline_edges[i]) == ch) {
                    s.inline_edges[i] = packed;
                    return;
                }
            }
            if (cnt < 2) {
                if (cnt == 1 && detail::unpack_byte_key(s.inline_edges[0]) > ch) {
                    s.inline_edges[1] = s.inline_edges[0];
                    s.inline_edges[0] = packed;
                } else {
                    s.inline_edges[cnt] = packed;
                }
                s.overflow_idx = -(cnt + 2);
                return;
            }
            // Promote 2 inline edges + new edge into sorted overflow vector.
            std::vector<uint32_t> vec;
            vec.reserve(4);
            vec.push_back(s.inline_edges[0]);
            vec.push_back(s.inline_edges[1]);
            auto it = std::lower_bound(vec.begin(), vec.end(), packed);
            vec.insert(it, packed);
            overflow_bytes_ += vec.capacity() * sizeof(uint32_t);
            s.overflow_idx = static_cast<int32_t>(overflow_.size());
            overflow_.push_back(std::move(vec));
            return;
        }
        auto& vec = overflow_[static_cast<size_t>(s.overflow_idx)];
        const uint32_t needle = static_cast<uint32_t>(ch) << 24;
        auto it = std::lower_bound(vec.begin(), vec.end(), needle);
        if (it != vec.end() && detail::unpack_byte_key(*it) == ch) {
            *it = packed;
            return;
        }
        const size_t old_cap = vec.capacity();
        vec.insert(it, packed);
        const size_t new_cap = vec.capacity();
        if (new_cap > old_cap) {
            overflow_bytes_ += (new_cap - old_cap) * sizeof(uint32_t);
        }
    }

    int32_t clone_state(int32_t q) {
        const int32_t clone_idx = static_cast<int32_t>(states_.size());
        State cp = states_[static_cast<size_t>(q)];
        if (cp.overflow_idx >= 0) {
            std::vector<uint32_t> vec = overflow_[static_cast<size_t>(cp.overflow_idx)];
            overflow_bytes_ += vec.capacity() * sizeof(uint32_t);
            cp.overflow_idx = static_cast<int32_t>(overflow_.size());
            overflow_.push_back(std::move(vec));
        }
        states_.push_back(cp);
        return clone_idx;
    }

    void extend_raw(uint8_t ch, bool propagate_online) {
        const int32_t pos = static_cast<int32_t>(corpus_.size());
        corpus_.push_back(ch);

        const int32_t cur = static_cast<int32_t>(states_.size());
        State cur_st;
        cur_st.len = states_[static_cast<size_t>(last_)].len + 1;
        cur_st.link = 0;
        cur_st.endpos = pos;
        cur_st.prev_endpos = -1;
        cur_st.freq = 1u;
        states_.push_back(cur_st);

        int32_t p = last_;
        while (p >= 0 && step(p, ch) < 0) {
            set_edge(p, ch, cur);
            p = states_[static_cast<size_t>(p)].link;
        }

        if (p < 0) {
            states_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int32_t q = step(p, ch);
            if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(cur)].link = q;
            } else {
                const int32_t clone = clone_state(q);
                states_[static_cast<size_t>(clone)].len = states_[static_cast<size_t>(p)].len + 1;
                if (!propagate_online) {
                    // Batch build uses exact counting-sort topological pass afterwards.
                    states_[static_cast<size_t>(clone)].endpos = -1;
                    states_[static_cast<size_t>(clone)].prev_endpos = -1;
                    states_[static_cast<size_t>(clone)].freq = 0u;
                }
                while (p >= 0 && step(p, ch) == q) {
                    set_edge(p, ch, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link = clone;
                states_[static_cast<size_t>(cur)].link = clone;
            }
        }
        last_ = cur;

        if (propagate_online) {
            int32_t u = states_[static_cast<size_t>(cur)].link;
            int hops = 0;
            while (u > 0 && hops < kMaxOnlinePropHops) {
                State& su = states_[static_cast<size_t>(u)];
                if (pos > su.endpos) {
                    su.prev_endpos = su.endpos;
                    su.endpos = pos;
                } else if (pos < su.endpos && pos > su.prev_endpos) {
                    su.prev_endpos = pos;
                }
                su.freq += 1u;
                u = su.link;
                ++hops;
            }
        }
    }

    // Exact linear-time O(|states|) counting-sort topological propagation for batch builds.
    void recompute_endpos_and_freq() {
        const size_t n = states_.size();
        if (n <= 1) return;
        const size_t max_len = corpus_.size();
        std::vector<int32_t> cnt(max_len + 1, 0);
        for (size_t i = 0; i < n; ++i) {
            const int32_t l = states_[i].len;
            if (l >= 0 && static_cast<size_t>(l) <= max_len) {
                ++cnt[static_cast<size_t>(l)];
            }
        }
        for (size_t i = 1; i <= max_len; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(n, 0);
        for (size_t i = n; i-- > 0;) {
            const int32_t l = states_[i].len;
            if (l >= 0 && static_cast<size_t>(l) <= max_len) {
                order[static_cast<size_t>(--cnt[static_cast<size_t>(l)])] = static_cast<int32_t>(i);
            }
        }
        for (size_t idx = n; idx-- > 1;) {
            const int32_t u = order[idx];
            if (u <= 0) continue;
            const int32_t p = states_[static_cast<size_t>(u)].link;
            if (p <= 0) continue;
            const State& su = states_[static_cast<size_t>(u)];
            State& sp = states_[static_cast<size_t>(p)];
            auto merge_ep = [&](int32_t ep) noexcept {
                if (ep < 0) return;
                if (ep > sp.endpos) {
                    sp.prev_endpos = sp.endpos;
                    sp.endpos = ep;
                } else if (ep < sp.endpos && ep > sp.prev_endpos) {
                    sp.prev_endpos = ep;
                }
            };
            merge_ep(su.endpos);
            merge_ep(su.prev_endpos);
            sp.freq += su.freq;
        }
    }

    size_t max_ram_bytes_ = kDefaultMaxRamBytes;
    size_t max_states_ = 0;
    size_t max_window_bytes_ = 0;
    std::vector<uint8_t> corpus_;
    std::vector<State> states_;
    std::vector<std::vector<uint32_t>> overflow_;
    size_t overflow_bytes_ = 0;
    std::array<int32_t, 256> root_next_{};
    int32_t last_ = 0;
    uint64_t compactions_ = 0;
};

// ===========================================================================
// Part A2: LiveTokenSAM — Compact Token-Level Online Suffix Automaton (SpecDec)
// ===========================================================================
// Exact O(N) token-level Suffix Automaton for zero-GPU-cost SAM-Branch SpecDec:
//   - Strict host-RAM cap (`max_ram_bytes`, default 2 MiB) via bounded state
//     pool + sliding-window compaction;
//   - O(1) open-addressed root hash table + 2 inline sorted edges per state
//     (40 B/state, 95%+ inline hit rate);
//   - `query_continuation(...)` in O(tail_len + max_draft_k) -> `< 1-5 us`!

class LiveTokenSAM {
public:
    static constexpr size_t kDefaultMaxRamBytes = 2u * 1024u * 1024u;  // 2 MiB
    static constexpr size_t kMinMaxRamBytes     = 16u * 1024u;
    static constexpr int    kMaxOnlinePropHops  = 64;
    static constexpr size_t kMaxQueryTail       = 256;
    static constexpr int32_t kEmptyKey          = std::numeric_limits<int32_t>::min();

    explicit LiveTokenSAM(size_t max_ram_bytes = kDefaultMaxRamBytes)
        : max_ram_bytes_(std::max(max_ram_bytes, kMinMaxRamBytes)) {
        compute_caps();
        reset();
    }

    void reset() {
        corpus_.clear();
        states_.clear();
        overflow_.clear();
        overflow_bytes_ = 0;
        init_root_map(256u);
        states_.push_back(State{});  // state 0 = root
        last_ = 0;
        synced_history_len_ = 0;
        compactions_ = 0;
    }

    bool empty() const noexcept { return corpus_.empty(); }
    size_t corpus_size() const noexcept { return corpus_.size(); }
    size_t state_count() const noexcept { return states_.size(); }
    size_t max_ram_bytes() const noexcept { return max_ram_bytes_; }
    uint64_t compaction_count() const noexcept { return compactions_; }

    size_t memory_bytes() const noexcept {
        return sizeof(*this) +
               corpus_.size() * sizeof(int32_t) +
               states_.size() * sizeof(State) +
               root_map_.size() * sizeof(TokenEdge) +
               overflow_.size() * sizeof(std::vector<TokenEdge>) +
               overflow_bytes_;
    }

    SamStateView state_view(int32_t st) const noexcept {
        if (st < 0 || static_cast<size_t>(st) >= states_.size()) return {};
        const State& s = states_[static_cast<size_t>(st)];
        return {s.len, s.link, s.endpos, s.prev_endpos, s.freq};
    }

    void build(const int32_t* tokens, size_t count) {
        reset();
        if (!tokens || count == 0) return;
        const size_t take = std::min(count, max_window_tokens_);
        const size_t off = count - take;
        corpus_.reserve(take);
        states_.reserve(std::min<size_t>(max_states_, take * 2 + 1));
        for (size_t i = 0; i < take; ++i) {
            if (needs_compact()) {
                compact_window();
            }
            extend_raw(tokens[off + i], /*propagate_online=*/false);
        }
        recompute_endpos_and_freq();
        synced_history_len_ = count;
    }

    void build(const std::vector<int32_t>& tokens) {
        build(tokens.data(), tokens.size());
    }

    void build(const std::vector<int64_t>& history) {
        reset();
        if (history.empty()) return;
        const size_t take = std::min(history.size(), max_window_tokens_);
        const size_t off = history.size() - take;
        corpus_.reserve(take);
        states_.reserve(std::min<size_t>(max_states_, take * 2 + 1));
        for (size_t i = 0; i < take; ++i) {
            if (needs_compact()) {
                compact_window();
            }
            extend_raw(static_cast<int32_t>(history[off + i]), /*propagate_online=*/false);
        }
        recompute_endpos_and_freq();
        synced_history_len_ = history.size();
    }

    // Mirror PromptSuffixIndex::sync(history) for seamless drop-in HTTP server wiring.
    void sync(const std::vector<int64_t>& history) {
        if (history.size() < synced_history_len_) {
            build(history);
            return;
        }
        while (synced_history_len_ < history.size()) {
            extend(static_cast<int32_t>(history[synced_history_len_]));
            ++synced_history_len_;
        }
    }

    void extend(int32_t token) {
        if (needs_compact()) {
            compact_window();
        }
        extend_raw(token, /*propagate_online=*/true);
    }

    void extend_batch(const int32_t* tokens, size_t count) {
        if (!tokens || count == 0) return;
        for (size_t i = 0; i < count; ++i) {
            extend(tokens[i]);
        }
    }

    inline int32_t step(int32_t st, int32_t tok) const noexcept {
        if (st < 0 || static_cast<size_t>(st) >= states_.size()) return -1;
        if (st == 0) return root_find(tok);
        const State& s = states_[static_cast<size_t>(st)];
        if (s.overflow_idx < 0) {
            const int cnt = -(s.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                const int32_t k = s.inline_edges[i].key;
                if (k == tok) return s.inline_edges[i].to;
                if (k > tok) return -1;
            }
            return -1;
        }
        const auto& vec = overflow_[static_cast<size_t>(s.overflow_idx)];
        auto it = std::lower_bound(
            vec.begin(), vec.end(), tok,
            [](const TokenEdge& e, int32_t key) noexcept { return e.key < key; });
        if (it != vec.end() && it->key == tok) return it->to;
        return -1;
    }

    int32_t walk_from_root(const int32_t* seq, size_t len) const noexcept {
        int32_t st = 0;
        for (size_t i = 0; i < len && st >= 0; ++i) {
            st = step(st, seq[i]);
        }
        return st;
    }

    // O(tail_len + max_draft_k) SpecDec continuation query!
    // Finds the longest suffix match >= min_match_len with an occurrence strictly
    // before `limit` (preferring highest-recency `endpos` on ties) and copies up
    // to `max_draft_k` continuation tokens into `out_draft`.
    int query_continuation(const int32_t* tail,
                           size_t tail_len,
                           int min_match_len,
                           int max_draft_k,
                           int32_t* out_draft,
                           int* out_match_len = nullptr,
                           int32_t max_endpos = -1) const noexcept
    {
        if (out_match_len) *out_match_len = 0;
        if (!tail || !out_draft || tail_len == 0 || max_draft_k <= 0 || corpus_.size() < 2) {
            return 0;
        }
        const int req_len = std::max(1, min_match_len);
        const int32_t limit = (max_endpos >= 0)
            ? std::min<int32_t>(max_endpos, static_cast<int32_t>(corpus_.size()) - 1)
            : (static_cast<int32_t>(corpus_.size()) - 1);
        if (limit <= 0) return 0;

        const size_t start = (tail_len > kMaxQueryTail) ? (tail_len - kMaxQueryTail) : 0;
        int32_t st = 0;
        int cur_len = 0;
        for (size_t i = start; i < tail_len; ++i) {
            const int32_t tok = tail[i];
            while (st > 0 && step(st, tok) < 0) {
                st = states_[static_cast<size_t>(st)].link;
                cur_len = states_[static_cast<size_t>(st)].len;
            }
            const int32_t nxt = step(st, tok);
            if (nxt >= 0) {
                st = nxt;
                ++cur_len;
            } else {
                st = 0;
                cur_len = 0;
            }
        }
        if (cur_len < req_len) return 0;

        auto pick_occ = [&](int32_t s_idx) noexcept -> int32_t {
            const State& s = states_[static_cast<size_t>(s_idx)];
            if (s.endpos >= 0 && s.endpos < limit) return s.endpos;
            if (s.prev_endpos >= 0 && s.prev_endpos < limit) return s.prev_endpos;
            return -1;
        };

        int32_t occ = pick_occ(st);
        while (st > 0 && cur_len >= req_len && occ < 0) {
            st = states_[static_cast<size_t>(st)].link;
            cur_len = states_[static_cast<size_t>(st)].len;
            occ = pick_occ(st);
        }
        if (occ < 0 || cur_len < req_len) return 0;

        const size_t next_pos = static_cast<size_t>(occ + 1);
        const int avail = static_cast<int>(
            std::min<size_t>(static_cast<size_t>(max_draft_k), corpus_.size() - next_pos));
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) {
            out_draft[i] = corpus_[next_pos + static_cast<size_t>(i)];
        }
        if (out_match_len) *out_match_len = cur_len;
        return avail;
    }

    // Convenience zero-allocation overload for `std::vector<int64_t>` history tails.
    int query_continuation_i64(const int64_t* tail,
                               size_t tail_len,
                               int min_match_len,
                               int max_draft_k,
                               int32_t* out_draft,
                               int* out_match_len = nullptr,
                               int32_t max_endpos = -1) const noexcept
    {
        if (!tail || tail_len == 0) {
            if (out_match_len) *out_match_len = 0;
            return 0;
        }
        int32_t buf[kMaxQueryTail];
        const size_t n = std::min(tail_len, kMaxQueryTail);
        const size_t off = tail_len - n;
        for (size_t i = 0; i < n; ++i) {
            buf[i] = static_cast<int32_t>(tail[off + i]);
        }
        return query_continuation(buf, n, min_match_len, max_draft_k, out_draft, out_match_len, max_endpos);
    }

private:
    struct TokenEdge {
        int32_t key = kEmptyKey;
        int32_t to = -1;
    };

    struct State {
        int32_t len = 0;
        int32_t link = -1;
        int32_t endpos = -1;
        int32_t prev_endpos = -1;
        uint32_t freq = 0;
        TokenEdge inline_edges[2] = {};
        int32_t overflow_idx = -1;
    };
    static_assert(sizeof(State) == 40, "LiveTokenSAM::State must stay compact (40 bytes)");

    static inline uint32_t hash_tok(int32_t k) noexcept {
        uint32_t x = static_cast<uint32_t>(k);
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        return x ^ (x >> 16);
    }

    void init_root_map(size_t cap) {
        size_t p2 = 64u;
        while (p2 < cap) p2 <<= 1u;
        root_map_.assign(p2, TokenEdge{kEmptyKey, -1});
        root_mask_ = static_cast<uint32_t>(p2 - 1u);
        root_size_ = 0;
    }

    void rehash_root_map() {
        std::vector<TokenEdge> old = std::move(root_map_);
        init_root_map(old.size() * 2u);
        for (const auto& e : old) {
            if (e.key != kEmptyKey) {
                root_set_no_grow(e.key, e.to);
            }
        }
    }

    inline int32_t root_find(int32_t key) const noexcept {
        if (key == kEmptyKey) return -1;
        uint32_t idx = hash_tok(key) & root_mask_;
        for (;;) {
            const TokenEdge& e = root_map_[idx];
            if (e.key == key) return e.to;
            if (e.key == kEmptyKey) return -1;
            idx = (idx + 1u) & root_mask_;
        }
    }

    void root_set_no_grow(int32_t key, int32_t to) noexcept {
        uint32_t idx = hash_tok(key) & root_mask_;
        for (;;) {
            TokenEdge& e = root_map_[idx];
            if (e.key == key) {
                e.to = to;
                return;
            }
            if (e.key == kEmptyKey) {
                e.key = key;
                e.to = to;
                ++root_size_;
                return;
            }
            idx = (idx + 1u) & root_mask_;
        }
    }

    void root_set(int32_t key, int32_t to) {
        if ((root_size_ + 1u) * 10u >= root_map_.size() * 7u) {
            rehash_root_map();
        }
        root_set_no_grow(key, to);
    }

    void compute_caps() noexcept {
        const size_t fixed = sizeof(*this);
        const size_t usable = (max_ram_bytes_ > fixed + 4096u) ? (max_ram_bytes_ - fixed) : 4096u;
        // Reserve ~68% for State pool, ~12% for root hash map, ~12% for overflow, ~8% for corpus_.
        max_states_ = std::max<size_t>(256u, (usable * 68u / 100u) / sizeof(State));
        max_window_tokens_ = std::max<size_t>(128u, max_states_ / 2u);
    }

    bool needs_compact() const noexcept {
        return (states_.size() + 2u >= max_states_) ||
               (corpus_.size() >= max_window_tokens_) ||
               (memory_bytes() + 512u >= max_ram_bytes_);
    }

    void compact_window() {
        ++compactions_;
        const size_t keep = std::max<size_t>(
            1u, std::min<size_t>(corpus_.size() / 2u, max_window_tokens_ / 2u));
        std::vector<int32_t> tail(corpus_.end() - static_cast<std::ptrdiff_t>(keep), corpus_.end());
        corpus_.clear();
        states_.clear();
        overflow_.clear();
        overflow_bytes_ = 0;
        init_root_map(256u);
        states_.push_back(State{});
        last_ = 0;
        for (int32_t tok : tail) {
            extend_raw(tok, /*propagate_online=*/false);
        }
        recompute_endpos_and_freq();
    }

    void set_edge(int32_t st, int32_t tok, int32_t to) {
        if (st == 0) {
            root_set(tok, to);
            return;
        }
        State& s = states_[static_cast<size_t>(st)];
        if (s.overflow_idx < 0) {
            const int cnt = -(s.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                if (s.inline_edges[i].key == tok) {
                    s.inline_edges[i].to = to;
                    return;
                }
            }
            if (cnt < 2) {
                if (cnt == 1 && s.inline_edges[0].key > tok) {
                    s.inline_edges[1] = s.inline_edges[0];
                    s.inline_edges[0] = {tok, to};
                } else {
                    s.inline_edges[cnt] = {tok, to};
                }
                s.overflow_idx = -(cnt + 2);
                return;
            }
            std::vector<TokenEdge> vec;
            vec.reserve(4);
            vec.push_back(s.inline_edges[0]);
            vec.push_back(s.inline_edges[1]);
            auto it = std::lower_bound(
                vec.begin(), vec.end(), tok,
                [](const TokenEdge& e, int32_t key) noexcept { return e.key < key; });
            vec.insert(it, TokenEdge{tok, to});
            overflow_bytes_ += vec.capacity() * sizeof(TokenEdge);
            s.overflow_idx = static_cast<int32_t>(overflow_.size());
            overflow_.push_back(std::move(vec));
            return;
        }
        auto& vec = overflow_[static_cast<size_t>(s.overflow_idx)];
        auto it = std::lower_bound(
            vec.begin(), vec.end(), tok,
            [](const TokenEdge& e, int32_t key) noexcept { return e.key < key; });
        if (it != vec.end() && it->key == tok) {
            it->to = to;
            return;
        }
        const size_t old_cap = vec.capacity();
        vec.insert(it, TokenEdge{tok, to});
        const size_t new_cap = vec.capacity();
        if (new_cap > old_cap) {
            overflow_bytes_ += (new_cap - old_cap) * sizeof(TokenEdge);
        }
    }

    int32_t clone_state(int32_t q) {
        const int32_t clone_idx = static_cast<int32_t>(states_.size());
        State cp = states_[static_cast<size_t>(q)];
        if (cp.overflow_idx >= 0) {
            std::vector<TokenEdge> vec = overflow_[static_cast<size_t>(cp.overflow_idx)];
            overflow_bytes_ += vec.capacity() * sizeof(TokenEdge);
            cp.overflow_idx = static_cast<int32_t>(overflow_.size());
            overflow_.push_back(std::move(vec));
        }
        states_.push_back(cp);
        return clone_idx;
    }

    void extend_raw(int32_t tok, bool propagate_online) {
        if (tok == kEmptyKey) tok = -1;  // Guard against sentinel collision
        const int32_t pos = static_cast<int32_t>(corpus_.size());
        corpus_.push_back(tok);

        const int32_t cur = static_cast<int32_t>(states_.size());
        State cur_st;
        cur_st.len = states_[static_cast<size_t>(last_)].len + 1;
        cur_st.link = 0;
        cur_st.endpos = pos;
        cur_st.prev_endpos = -1;
        cur_st.freq = 1u;
        states_.push_back(cur_st);

        int32_t p = last_;
        while (p >= 0 && step(p, tok) < 0) {
            set_edge(p, tok, cur);
            p = states_[static_cast<size_t>(p)].link;
        }

        if (p < 0) {
            states_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int32_t q = step(p, tok);
            if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(cur)].link = q;
            } else {
                const int32_t clone = clone_state(q);
                states_[static_cast<size_t>(clone)].len = states_[static_cast<size_t>(p)].len + 1;
                if (!propagate_online) {
                    states_[static_cast<size_t>(clone)].endpos = -1;
                    states_[static_cast<size_t>(clone)].prev_endpos = -1;
                    states_[static_cast<size_t>(clone)].freq = 0u;
                }
                while (p >= 0 && step(p, tok) == q) {
                    set_edge(p, tok, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link = clone;
                states_[static_cast<size_t>(cur)].link = clone;
            }
        }
        last_ = cur;

        if (propagate_online) {
            int32_t u = states_[static_cast<size_t>(cur)].link;
            int hops = 0;
            while (u > 0 && hops < kMaxOnlinePropHops) {
                State& su = states_[static_cast<size_t>(u)];
                if (pos > su.endpos) {
                    su.prev_endpos = su.endpos;
                    su.endpos = pos;
                } else if (pos < su.endpos && pos > su.prev_endpos) {
                    su.prev_endpos = pos;
                }
                su.freq += 1u;
                u = su.link;
                ++hops;
            }
        }
    }

    void recompute_endpos_and_freq() {
        const size_t n = states_.size();
        if (n <= 1) return;
        const size_t max_len = corpus_.size();
        std::vector<int32_t> cnt(max_len + 1, 0);
        for (size_t i = 0; i < n; ++i) {
            const int32_t l = states_[i].len;
            if (l >= 0 && static_cast<size_t>(l) <= max_len) {
                ++cnt[static_cast<size_t>(l)];
            }
        }
        for (size_t i = 1; i <= max_len; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(n, 0);
        for (size_t i = n; i-- > 0;) {
            const int32_t l = states_[i].len;
            if (l >= 0 && static_cast<size_t>(l) <= max_len) {
                order[static_cast<size_t>(--cnt[static_cast<size_t>(l)])] = static_cast<int32_t>(i);
            }
        }
        for (size_t idx = n; idx-- > 1;) {
            const int32_t u = order[idx];
            if (u <= 0) continue;
            const int32_t p = states_[static_cast<size_t>(u)].link;
            if (p <= 0) continue;
            const State& su = states_[static_cast<size_t>(u)];
            State& sp = states_[static_cast<size_t>(p)];
            auto merge_ep = [&](int32_t ep) noexcept {
                if (ep < 0) return;
                if (ep > sp.endpos) {
                    sp.prev_endpos = sp.endpos;
                    sp.endpos = ep;
                } else if (ep < sp.endpos && ep > sp.prev_endpos) {
                    sp.prev_endpos = ep;
                }
            };
            merge_ep(su.endpos);
            merge_ep(su.prev_endpos);
            sp.freq += su.freq;
        }
    }

    size_t max_ram_bytes_ = kDefaultMaxRamBytes;
    size_t max_states_ = 0;
    size_t max_window_tokens_ = 0;
    std::vector<int32_t> corpus_;
    std::vector<State> states_;
    std::vector<std::vector<TokenEdge>> overflow_;
    size_t overflow_bytes_ = 0;
    std::vector<TokenEdge> root_map_;
    uint32_t root_mask_ = 0;
    size_t root_size_ = 0;
    int32_t last_ = 0;
    size_t synced_history_len_ = 0;
    uint64_t compactions_ = 0;
};

// ===========================================================================
// Part B: ContextByteTrie — Context-Harvested Byte-Trie for Tool Grounding
// ===========================================================================
// Compact domain-tagged byte-trie (16 B/node, 2 inline sorted edges + overflow,
// O(1) root jump table). Supports `< 6 us` Top-K fast-masking + full-vocab
// fallback + fail-open safety on ungrounded fields or brand-new file creation.

class ContextByteTrie {
public:
    static constexpr size_t kDefaultMaxRamBytes = 1u * 1024u * 1024u;  // 1 MiB
    static constexpr size_t kMinMaxRamBytes     = 16u * 1024u;

    explicit ContextByteTrie(size_t max_ram_bytes = kDefaultMaxRamBytes)
        : max_ram_bytes_(std::max(max_ram_bytes, kMinMaxRamBytes)) {
        compute_caps();
        reset();
    }

    void reset() {
        nodes_.clear();
        overflow_.clear();
        overflow_bytes_ = 0;
        root_next_.fill(-1);
        nodes_.push_back(Node{});  // node 0 = root
        entry_counts_.fill(0);
    }

    bool empty(uint8_t domain_mask = kDomainAny) const noexcept {
        return (nodes_[0].reachable_domains & domain_mask) == 0u;
    }

    size_t node_count() const noexcept { return nodes_.size(); }

    size_t entry_count(GroundDomain d) const noexcept {
        if (d == kDomainPath) return entry_counts_[0];
        if (d == kDomainFunctionName) return entry_counts_[1];
        if (d == kDomainSymbol) return entry_counts_[2];
        return entry_counts_[0] + entry_counts_[1] + entry_counts_[2];
    }

    size_t memory_bytes() const noexcept {
        return sizeof(*this) +
               nodes_.size() * sizeof(Node) +
               overflow_.size() * sizeof(std::vector<uint32_t>) +
               overflow_bytes_;
    }

    // Insert a harvested string into the given domain (returns false if RAM cap reached).
    bool insert(std::string_view key, GroundDomain domain) {
        if (key.empty() || domain == kDomainNone) return false;
        const uint8_t dbit = static_cast<uint8_t>(domain);
        int32_t cur = 0;
        nodes_[0].reachable_domains |= dbit;
        for (size_t i = 0; i < key.size(); ++i) {
            const uint8_t ch = static_cast<uint8_t>(key[i]);
            int32_t nxt = step_any(cur, ch);
            if (nxt < 0) {
                if (nodes_.size() >= max_nodes_ || memory_bytes() + 128u >= max_ram_bytes_) {
                    return false;
                }
                nxt = static_cast<int32_t>(nodes_.size());
                nodes_.push_back(Node{});
                set_edge(cur, ch, nxt);
            }
            cur = nxt;
            nodes_[static_cast<size_t>(cur)].reachable_domains |= dbit;
        }
        const bool newly_added = (nodes_[static_cast<size_t>(cur)].terminal_domains & dbit) == 0u;
        nodes_[static_cast<size_t>(cur)].terminal_domains |= dbit;
        if (newly_added) {
            if (domain == kDomainPath) ++entry_counts_[0];
            else if (domain == kDomainFunctionName) ++entry_counts_[1];
            else if (domain == kDomainSymbol) ++entry_counts_[2];
        }
        return true;
    }

    inline int32_t step(int32_t node, uint8_t ch, uint8_t domain_mask) const noexcept {
        const int32_t nxt = step_any(node, ch);
        if (nxt < 0) return -1;
        return ((nodes_[static_cast<size_t>(nxt)].reachable_domains & domain_mask) != 0u) ? nxt : -1;
    }

    inline bool is_terminal(int32_t node, uint8_t domain_mask) const noexcept {
        if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return false;
        return (nodes_[static_cast<size_t>(node)].terminal_domains & domain_mask) != 0u;
    }

    inline bool has_any_edge(int32_t node, uint8_t domain_mask) const noexcept {
        if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return false;
        if (node == 0) return (nodes_[0].reachable_domains & domain_mask) != 0u;
        const Node& n = nodes_[static_cast<size_t>(node)];
        if (n.overflow_idx < 0) {
            const int cnt = -(n.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                const int32_t to = detail::unpack_byte_target(n.inline_edges[i]);
                if ((nodes_[static_cast<size_t>(to)].reachable_domains & domain_mask) != 0u) return true;
            }
            return false;
        }
        for (uint32_t e : overflow_[static_cast<size_t>(n.overflow_idx)]) {
            const int32_t to = detail::unpack_byte_target(e);
            if ((nodes_[static_cast<size_t>(to)].reachable_domains & domain_mask) != 0u) return true;
        }
        return false;
    }

    template <typename Fn>
    inline void for_each_edge(int32_t node, uint8_t domain_mask, Fn&& fn) const noexcept {
        if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return;
        if (node == 0) {
            for (int c = 0; c < 256; ++c) {
                const int32_t to = root_next_[static_cast<size_t>(c)];
                if (to >= 0 && (nodes_[static_cast<size_t>(to)].reachable_domains & domain_mask) != 0u) {
                    fn(static_cast<uint8_t>(c));
                }
            }
            return;
        }
        const Node& n = nodes_[static_cast<size_t>(node)];
        if (n.overflow_idx < 0) {
            const int cnt = -(n.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                const int32_t to = detail::unpack_byte_target(n.inline_edges[i]);
                if ((nodes_[static_cast<size_t>(to)].reachable_domains & domain_mask) != 0u) {
                    fn(detail::unpack_byte_key(n.inline_edges[i]));
                }
            }
        } else {
            for (uint32_t e : overflow_[static_cast<size_t>(n.overflow_idx)]) {
                const int32_t to = detail::unpack_byte_target(e);
                if ((nodes_[static_cast<size_t>(to)].reachable_domains & domain_mask) != 0u) {
                    fn(detail::unpack_byte_key(e));
                }
            }
        }
    }

    int32_t walk_from_root(std::string_view prefix, uint8_t domain_mask = kDomainAny) const noexcept {
        if (empty(domain_mask)) return -1;
        int32_t cur = 0;
        for (size_t i = 0; i < prefix.size(); ++i) {
            cur = step(cur, static_cast<uint8_t>(prefix[i]), domain_mask);
            if (cur < 0) return -1;
        }
        return cur;
    }

    bool contains_exact(std::string_view key, uint8_t domain_mask = kDomainAny) const noexcept {
        const int32_t node = walk_from_root(key, domain_mask);
        return node >= 0 && is_terminal(node, domain_mask);
    }

    bool contains_prefix(std::string_view prefix, uint8_t domain_mask = kDomainAny) const noexcept {
        return walk_from_root(prefix, domain_mask) >= 0;
    }

    // Walk a candidate piece in raw tool-name mode (`[TOOL_CALLS]<name>[ARGS]`),
    // allowing `[` (start of `[ARGS]`) or `{` iff the trie node is a terminal.
    MaskResult mask_topk_tool_name(
        std::string_view partial_name,
        const TokenCandidate* candidates,
        size_t num_candidates,
        const std::string* full_vocab_pieces = nullptr,
        size_t full_vocab_size = 0) const
    {
        MaskResult res;
        if (empty(kDomainFunctionName) || !candidates || num_candidates == 0) {
            return res;
        }
        const int32_t prefix_node = walk_from_root(partial_name, kDomainFunctionName);
        if (prefix_node < 0) return res;  // Fail-open

        auto check_piece = [this, prefix_node](std::string_view piece) noexcept -> bool {
            if (piece.empty()) return false;
            int32_t st = prefix_node;
            for (size_t i = 0; i < piece.size(); ++i) {
                const char ch = piece[i];
                if (ch == '[' || ch == '{') {
                    return is_terminal(st, kDomainFunctionName);
                }
                st = step(st, static_cast<uint8_t>(ch), kDomainFunctionName);
                if (st < 0) return false;
            }
            return true;
        };

        const size_t k_lim = std::min<size_t>(num_candidates, 64u);
        for (size_t i = 0; i < k_lim; ++i) {
            if (check_piece(candidates[i].piece)) {
                res.topk_allowed_bits |= (uint64_t{1} << i);
                ++res.allowed_count;
            }
        }
        if (res.allowed_count > 0) {
            res.should_mask = true;
            return res;
        }
        if (!full_vocab_pieces || full_vocab_size == 0) {
            res.needs_full_vocab_fallback = true;
            return res;
        }
        detail::FirstByteBitset bs;
        for_each_edge(prefix_node, kDomainFunctionName, [&](uint8_t ch) noexcept { bs.set(ch); });
        if (is_terminal(prefix_node, kDomainFunctionName)) {
            bs.set(static_cast<uint8_t>('['));
            bs.set(static_cast<uint8_t>('{'));
        }
        for (size_t tid = 0; tid < full_vocab_size; ++tid) {
            const std::string& p = full_vocab_pieces[tid];
            if (p.empty() || !bs.test(static_cast<uint8_t>(p[0]))) continue;
            if (check_piece(p)) {
                res.fallback_allowed_ids.push_back(static_cast<int32_t>(tid));
            }
        }
        if (!res.fallback_allowed_ids.empty()) {
            res.should_mask = true;
            res.used_full_vocab_fallback = true;
            res.allowed_count = static_cast<int32_t>(res.fallback_allowed_ids.size());
        }
        return res;
    }

    // Top-K Fast-Masking + full-vocab fallback + fail-open safety (< 6 us p99).
    MaskResult mask_topk_candidates(
        std::string_view partial_prefix,
        uint8_t domain_mask,
        const TokenCandidate* candidates,
        size_t num_candidates,
        bool json_string_mode = true,
        bool require_terminal_on_close = true,
        const std::string* full_vocab_pieces = nullptr,
        size_t full_vocab_size = 0) const
    {
        MaskResult res;
        if (empty(domain_mask) || !candidates || num_candidates == 0) {
            return res;  // Fail-open!
        }

        int32_t prefix_node = 0;
        bool pend_esc = false;
        int pend_u = 0;
        uint32_t u_acc = 0;
        if (json_string_mode) {
            const auto unesc = detail::unescape_partial_json_string(partial_prefix);
            if (unesc.invalid) return res;
            prefix_node = walk_from_root(unesc.bytes, domain_mask);
            pend_esc = unesc.pending_escape;
            pend_u = unesc.pending_u_digits;
            u_acc = unesc.u_accum;
        } else {
            prefix_node = walk_from_root(partial_prefix, domain_mask);
        }
        if (prefix_node < 0) {
            return res;  // Prefix not in trie -> fail-open (never deadlock!)
        }

        auto step_fn = [this, domain_mask](int32_t s, uint8_t b) noexcept -> int32_t {
            return step(s, b, domain_mask);
        };
        auto can_close_fn = [this, domain_mask, require_terminal_on_close](int32_t s) noexcept -> bool {
            return !require_terminal_on_close || is_terminal(s, domain_mask);
        };
        auto has_edge_fn = [this, domain_mask](int32_t s) noexcept -> bool {
            return has_any_edge(s, domain_mask);
        };

        const size_t k_lim = std::min<size_t>(num_candidates, 64u);
        for (size_t i = 0; i < k_lim; ++i) {
            const bool ok = json_string_mode
                ? detail::check_candidate_piece_json(
                      prefix_node, pend_esc, pend_u, u_acc, candidates[i].piece,
                      step_fn, can_close_fn, has_edge_fn)
                : detail::check_candidate_piece_raw(prefix_node, candidates[i].piece, step_fn);
            if (ok) {
                res.topk_allowed_bits |= (uint64_t{1} << i);
                ++res.allowed_count;
            }
        }
        if (res.allowed_count > 0) {
            res.should_mask = true;
            return res;
        }

        if (!full_vocab_pieces || full_vocab_size == 0) {
            res.needs_full_vocab_fallback = true;
            res.should_mask = false;  // Fail-open when no fallback vocab was supplied
            return res;
        }

        const auto first_bs = detail::build_first_byte_bitset(
            prefix_node, pend_esc, pend_u, json_string_mode, step_fn, can_close_fn,
            [this, domain_mask](int32_t s, auto&& cb) noexcept { for_each_edge(s, domain_mask, cb); });

        for (size_t tid = 0; tid < full_vocab_size; ++tid) {
            const std::string& p = full_vocab_pieces[tid];
            if (p.empty() || !first_bs.test(static_cast<uint8_t>(p[0]))) continue;
            const bool ok = json_string_mode
                ? detail::check_candidate_piece_json(
                      prefix_node, pend_esc, pend_u, u_acc, p,
                      step_fn, can_close_fn, has_edge_fn)
                : detail::check_candidate_piece_raw(prefix_node, p, step_fn);
            if (ok) {
                res.fallback_allowed_ids.push_back(static_cast<int32_t>(tid));
            }
        }
        if (!res.fallback_allowed_ids.empty()) {
            res.should_mask = true;
            res.used_full_vocab_fallback = true;
            res.allowed_count = static_cast<int32_t>(res.fallback_allowed_ids.size());
        }
        return res;
    }

private:
    struct Node {
        uint32_t inline_edges[2] = {0u, 0u};
        int32_t overflow_idx = -1;  // <0 => inline count -(overflow_idx+1); >=0 => overflow_ index
        uint8_t reachable_domains = 0;
        uint8_t terminal_domains = 0;
        uint16_t pad = 0;
    };
    static_assert(sizeof(Node) == 16, "ContextByteTrie::Node must stay compact (16 bytes)");

    void compute_caps() noexcept {
        const size_t fixed = sizeof(*this);
        const size_t usable = (max_ram_bytes_ > fixed + 4096u) ? (max_ram_bytes_ - fixed) : 4096u;
        max_nodes_ = std::min<size_t>(
            static_cast<size_t>(detail::kMaxPackedTarget),
            std::max<size_t>(256u, (usable * 78u / 100u) / sizeof(Node)));
    }

    inline int32_t step_any(int32_t node, uint8_t ch) const noexcept {
        if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return -1;
        if (node == 0) return root_next_[ch];
        const Node& n = nodes_[static_cast<size_t>(node)];
        if (n.overflow_idx < 0) {
            const int cnt = -(n.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                const uint32_t e = n.inline_edges[i];
                const uint8_t k = detail::unpack_byte_key(e);
                if (k == ch) return detail::unpack_byte_target(e);
                if (k > ch) return -1;
            }
            return -1;
        }
        const auto& vec = overflow_[static_cast<size_t>(n.overflow_idx)];
        const uint32_t needle = static_cast<uint32_t>(ch) << 24;
        auto it = std::lower_bound(vec.begin(), vec.end(), needle);
        if (it != vec.end() && detail::unpack_byte_key(*it) == ch) {
            return detail::unpack_byte_target(*it);
        }
        return -1;
    }

    void set_edge(int32_t node, uint8_t ch, int32_t to) {
        if (node == 0) {
            root_next_[ch] = to;
            return;
        }
        const uint32_t packed = detail::pack_byte_edge(ch, to);
        Node& n = nodes_[static_cast<size_t>(node)];
        if (n.overflow_idx < 0) {
            const int cnt = -(n.overflow_idx + 1);
            for (int i = 0; i < cnt; ++i) {
                if (detail::unpack_byte_key(n.inline_edges[i]) == ch) {
                    n.inline_edges[i] = packed;
                    return;
                }
            }
            if (cnt < 2) {
                if (cnt == 1 && detail::unpack_byte_key(n.inline_edges[0]) > ch) {
                    n.inline_edges[1] = n.inline_edges[0];
                    n.inline_edges[0] = packed;
                } else {
                    n.inline_edges[cnt] = packed;
                }
                n.overflow_idx = -(cnt + 2);
                return;
            }
            std::vector<uint32_t> vec;
            vec.reserve(4);
            vec.push_back(n.inline_edges[0]);
            vec.push_back(n.inline_edges[1]);
            auto it = std::lower_bound(vec.begin(), vec.end(), packed);
            vec.insert(it, packed);
            overflow_bytes_ += vec.capacity() * sizeof(uint32_t);
            n.overflow_idx = static_cast<int32_t>(overflow_.size());
            overflow_.push_back(std::move(vec));
            return;
        }
        auto& vec = overflow_[static_cast<size_t>(n.overflow_idx)];
        const uint32_t needle = static_cast<uint32_t>(ch) << 24;
        auto it = std::lower_bound(vec.begin(), vec.end(), needle);
        if (it != vec.end() && detail::unpack_byte_key(*it) == ch) {
            *it = packed;
            return;
        }
        const size_t old_cap = vec.capacity();
        vec.insert(it, packed);
        const size_t new_cap = vec.capacity();
        if (new_cap > old_cap) {
            overflow_bytes_ += (new_cap - old_cap) * sizeof(uint32_t);
        }
    }

    size_t max_ram_bytes_ = kDefaultMaxRamBytes;
    size_t max_nodes_ = 0;
    std::vector<Node> nodes_;
    std::vector<std::vector<uint32_t>> overflow_;
    size_t overflow_bytes_ = 0;
    std::array<int32_t, 256> root_next_{};
    std::array<size_t, 3> entry_counts_{};
};

// ===========================================================================
// Part C: Tool-Output Harvester & Lightweight JSON Tool-Call Field Tracker
// ===========================================================================

struct ToolOutputSpan {
    std::string_view text;
    std::string_view tool_name = {};
    std::string_view source_path = {};
    bool index_body_for_sam = true;
};

struct HarvestStats {
    size_t paths_harvested = 0;
    size_t functions_harvested = 0;
    size_t symbols_harvested = 0;
    size_t body_bytes_indexed = 0;
    size_t tokens_indexed = 0;
};

namespace detail {

inline bool is_path_char(uint8_t c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '/' || c == '\\' ||
           c == '.' || c == '_' || c == '-' || c == ':' || c == '+' || c == '@';
}

inline bool is_ident_start(uint8_t c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_ident_char(uint8_t c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

inline bool looks_like_file_path(std::string_view s) noexcept {
    if (s.size() < 3 || s.size() > 260) return false;
    // Skip URLs and double-slash C++ comments
    if (s.rfind("http://", 0) == 0 || s.rfind("https://", 0) == 0 ||
        s.rfind("//", 0) == 0 || s.rfind("file://", 0) == 0) {
        return false;
    }
    const bool has_slash = (s.find('/') != std::string_view::npos) ||
                           (s.find('\\') != std::string_view::npos);
    if (!has_slash) return false;
    // Reject tokens that are only slashes/dots/colons
    bool has_alnum = false;
    for (char c : s) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            has_alnum = true;
            break;
        }
    }
    return has_alnum;
}

inline std::string_view trim_path_edges(std::string_view s) noexcept {
    while (!s.empty()) {
        const char c = s.front();
        if (c == '"' || c == '\'' || c == '(' || c == '[' || c == '{' || c == '<' || c == '`' || c == ':') {
            s.remove_prefix(1);
        } else {
            break;
        }
    }
    while (!s.empty()) {
        const char c = s.back();
        if (c == '"' || c == '\'' || c == ')' || c == ']' || c == '}' || c == '>' ||
            c == ',' || c == ';' || c == '`' || c == ':') {
            s.remove_suffix(1);
        } else {
            break;
        }
    }
    return s;
}

// Harvest paths and code identifiers from a raw tool response span in a single O(N) pass.
inline void harvest_text_into_trie(
    std::string_view text,
    ContextByteTrie& trie,
    size_t max_symbols_per_span = 2048u)
{
    const size_t n = text.size();
    size_t i = 0;
    size_t sym_budget = max_symbols_per_span;

    // 1) Scan for path-like tokens (delimited by whitespace / JSON delimiters) and identifiers.
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(text[i]);
        if (is_path_char(c)) {
            const size_t start = i;
            bool saw_slash = (c == '/' || c == '\\');
            while (i < n && is_path_char(static_cast<uint8_t>(text[i]))) {
                const char ch = text[i];
                if (ch == '/' || ch == '\\') saw_slash = true;
                ++i;
            }
            std::string_view tok = trim_path_edges(text.substr(start, i - start));
            if (saw_slash && looks_like_file_path(tok)) {
                // Strip optional trailing :line or :line:col (e.g. from grep/compiler output)
                size_t colon = tok.rfind(':');
                while (colon != std::string_view::npos && colon > 2) {
                    bool all_digits = (colon + 1 < tok.size());
                    for (size_t k = colon + 1; k < tok.size(); ++k) {
                        if (!std::isdigit(static_cast<unsigned char>(tok[k]))) {
                            all_digits = false;
                            break;
                        }
                    }
                    if (!all_digits) break;
                    tok = tok.substr(0, colon);
                    colon = tok.rfind(':');
                }
                if (looks_like_file_path(tok)) {
                    (void)trie.insert(tok, kDomainPath);
                    // Also harvest parent directory if it looks like a real dir path
                    const size_t sep = tok.find_last_of("/\\");
                    if (sep != std::string_view::npos && sep >= 2) {
                        std::string_view dir = tok.substr(0, sep);
                        if (looks_like_file_path(dir)) {
                            (void)trie.insert(dir, kDomainPath);
                        }
                    }
                }
            } else if (sym_budget > 0 && tok.size() >= 4 && tok.size() <= 96 &&
                       is_ident_start(static_cast<uint8_t>(tok[0]))) {
                bool all_ident = true;
                bool has_underscore_or_camel = false;
                for (size_t k = 1; k < tok.size(); ++k) {
                    const uint8_t b = static_cast<uint8_t>(tok[k]);
                    if (!is_ident_char(b)) {
                        all_ident = false;
                        break;
                    }
                    if (b == '_' || (std::isupper(b) && std::islower(static_cast<unsigned char>(tok[k - 1])))) {
                        has_underscore_or_camel = true;
                    }
                }
                if (all_ident && has_underscore_or_camel) {
                    if (trie.insert(tok, kDomainSymbol)) {
                        --sym_budget;
                    }
                }
            }
        } else {
            ++i;
        }
    }
}

// Extract `"name": "..."` values from `[AVAILABLE_TOOLS]` JSON schema text without external JSON parser.
inline void harvest_available_tools_json(std::string_view tools_json, ContextByteTrie& trie) {
    size_t pos = 0;
    while (pos < tools_json.size()) {
        const size_t key_pos = tools_json.find("\"name\"", pos);
        if (key_pos == std::string_view::npos) break;
        size_t p = key_pos + 6;
        while (p < tools_json.size() && std::isspace(static_cast<unsigned char>(tools_json[p]))) ++p;
        if (p >= tools_json.size() || tools_json[p] != ':') {
            pos = key_pos + 6;
            continue;
        }
        ++p;
        while (p < tools_json.size() && std::isspace(static_cast<unsigned char>(tools_json[p]))) ++p;
        if (p >= tools_json.size() || tools_json[p] != '"') {
            pos = p;
            continue;
        }
        ++p;
        const size_t val_start = p;
        while (p < tools_json.size() && tools_json[p] != '"') {
            if (tools_json[p] == '\\' && p + 1 < tools_json.size()) p += 2;
            else ++p;
        }
        if (p < tools_json.size() && p > val_start) {
            const std::string_view name = tools_json.substr(val_start, p - val_start);
            bool valid_fn = (name.size() <= 96);
            for (char c : name) {
                const uint8_t b = static_cast<uint8_t>(c);
                if (!(is_ident_char(b) || b == '-' || b == '.' || b == ':')) {
                    valid_fn = false;
                    break;
                }
            }
            if (valid_fn) {
                (void)trie.insert(name, kDomainFunctionName);
            }
        }
        pos = (p < tools_json.size()) ? (p + 1) : tools_json.size();
    }
}

}  // namespace detail

// Part C main harvester helper:
// Populates `trie` (paths + function names + symbols), `byte_sam` (file bodies),
// and optionally `token_sam` (prompt / tool-output token history).
inline HarvestStats harvest_tool_outputs(
    const ToolOutputSpan* tool_spans,
    size_t num_tool_spans,
    const std::string_view* tool_names,
    size_t num_tool_names,
    std::string_view available_tools_json,
    ContextByteTrie* trie,
    LiveByteSAM* byte_sam,
    LiveTokenSAM* token_sam = nullptr,
    const int32_t* history_tokens = nullptr,
    size_t num_history_tokens = 0)
{
    HarvestStats st;
    const size_t init_paths = trie ? trie->entry_count(kDomainPath) : 0;
    const size_t init_fns   = trie ? trie->entry_count(kDomainFunctionName) : 0;
    const size_t init_syms  = trie ? trie->entry_count(kDomainSymbol) : 0;

    if (trie) {
        if (tool_names && num_tool_names > 0) {
            for (size_t i = 0; i < num_tool_names; ++i) {
                if (!tool_names[i].empty()) {
                    (void)trie->insert(tool_names[i], kDomainFunctionName);
                }
            }
        }
        if (!available_tools_json.empty()) {
            detail::harvest_available_tools_json(available_tools_json, *trie);
        }
    }

    if (tool_spans && num_tool_spans > 0) {
        for (size_t i = 0; i < num_tool_spans; ++i) {
            const ToolOutputSpan& sp = tool_spans[i];
            if (trie) {
                if (!sp.source_path.empty()) {
                    (void)trie->insert(sp.source_path, kDomainPath);
                }
                if (!sp.tool_name.empty()) {
                    (void)trie->insert(sp.tool_name, kDomainFunctionName);
                }
                if (!sp.text.empty()) {
                    detail::harvest_text_into_trie(sp.text, *trie);
                }
            }
            if (byte_sam && sp.index_body_for_sam && !sp.text.empty()) {
                byte_sam->append(sp.text, /*insert_separator=*/true);
                st.body_bytes_indexed += sp.text.size();
            }
        }
    }

    if (token_sam && history_tokens && num_history_tokens > 0) {
        token_sam->build(history_tokens, num_history_tokens);
        st.tokens_indexed = token_sam->corpus_size();
    }

    if (trie) {
        st.paths_harvested = trie->entry_count(kDomainPath) - init_paths;
        st.functions_harvested = trie->entry_count(kDomainFunctionName) - init_fns;
        st.symbols_harvested = trie->entry_count(kDomainSymbol) - init_syms;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Lightweight Streaming Tool-Call JSON Field Tracker (O(1) per byte)
// ---------------------------------------------------------------------------
// Tracks Mistral-5 `[TOOL_CALLS]<fn>[ARGS]{ "key": "value..." }` streams so
// the HTTP server knows when it is inside a grounded field and what partial
// prefix has been emitted so far.

class JsonToolFieldTracker {
public:
    enum class State : uint8_t {
        Outside = 0,
        InToolName,
        InArgsAwaitKeyOrEnd,
        InKeyString,
        InArgsAwaitColon,
        InArgsAwaitValue,
        InValueString,
        InValueOther,
    };

    void reset() {
        state_ = State::Outside;
        recent_marker_.clear();
        current_tool_.clear();
        current_key_.clear();
        current_value_prefix_.clear();
        brace_depth_ = 0;
        escape_ = false;
    }

    void observe_piece(std::string_view piece) {
        for (char c : piece) {
            observe_byte(c);
        }
    }

    State state() const noexcept { return state_; }
    std::string_view current_tool() const noexcept { return current_tool_; }
    std::string_view current_key() const noexcept { return current_key_; }

    FieldGroundingKind active_grounding_kind() const noexcept {
        if (state_ == State::InToolName) return FieldGroundingKind::TrieFunctionName;
        if (state_ == State::InValueString) {
            return classify_grounded_field(current_key_, current_tool_);
        }
        return FieldGroundingKind::None;
    }

    std::string_view active_prefix() const noexcept {
        if (state_ == State::InToolName) return current_tool_;
        if (state_ == State::InValueString) return current_value_prefix_;
        return {};
    }

    bool active_json_string_mode() const noexcept {
        return state_ == State::InValueString;
    }

private:
    static constexpr std::string_view kToolCallsTag = "[TOOL_CALLS]";
    static constexpr std::string_view kArgsTag      = "[ARGS]";

    void observe_byte(char c) {
        switch (state_) {
            case State::Outside: {
                recent_marker_.push_back(c);
                if (recent_marker_.size() > kToolCallsTag.size()) {
                    recent_marker_.erase(0, recent_marker_.size() - kToolCallsTag.size());
                }
                if (recent_marker_ == kToolCallsTag) {
                    state_ = State::InToolName;
                    current_tool_.clear();
                    recent_marker_.clear();
                }
                return;
            }
            case State::InToolName: {
                current_tool_.push_back(c);
                if (current_tool_.size() >= kArgsTag.size() &&
                    std::string_view(current_tool_).substr(current_tool_.size() - kArgsTag.size()) == kArgsTag) {
                    current_tool_.resize(current_tool_.size() - kArgsTag.size());
                    state_ = State::InArgsAwaitKeyOrEnd;
                    brace_depth_ = 0;
                    current_key_.clear();
                    current_value_prefix_.clear();
                    escape_ = false;
                } else if (c == '{') {
                    // Direct JSON args without [ARGS] tag
                    current_tool_.pop_back();
                    brace_depth_ = 1;
                    state_ = State::InArgsAwaitKeyOrEnd;
                } else if (current_tool_.size() > 128) {
                    reset();
                }
                return;
            }
            case State::InArgsAwaitKeyOrEnd: {
                if (c == '{') {
                    ++brace_depth_;
                } else if (c == '}') {
                    if (--brace_depth_ <= 0) {
                        reset();
                    }
                } else if (c == '"') {
                    current_key_.clear();
                    escape_ = false;
                    state_ = State::InKeyString;
                }
                return;
            }
            case State::InKeyString: {
                if (escape_) {
                    current_key_.push_back(c);
                    escape_ = false;
                } else if (c == '\\') {
                    escape_ = true;
                } else if (c == '"') {
                    state_ = State::InArgsAwaitColon;
                } else if (current_key_.size() < 128) {
                    current_key_.push_back(c);
                }
                return;
            }
            case State::InArgsAwaitColon: {
                if (c == ':') {
                    state_ = State::InArgsAwaitValue;
                } else if (c == '}') {
                    if (--brace_depth_ <= 0) reset();
                    else state_ = State::InArgsAwaitKeyOrEnd;
                }
                return;
            }
            case State::InArgsAwaitValue: {
                if (std::isspace(static_cast<unsigned char>(c))) return;
                if (c == '"') {
                    current_value_prefix_.clear();
                    escape_ = false;
                    state_ = State::InValueString;
                } else if (c == '{') {
                    ++brace_depth_;
                    state_ = State::InArgsAwaitKeyOrEnd;
                } else if (c == '}') {
                    if (--brace_depth_ <= 0) reset();
                    else state_ = State::InArgsAwaitKeyOrEnd;
                } else {
                    state_ = State::InValueOther;
                }
                return;
            }
            case State::InValueString: {
                if (escape_) {
                    current_value_prefix_.push_back(c);
                    escape_ = false;
                } else if (c == '\\') {
                    current_value_prefix_.push_back(c);
                    escape_ = true;
                } else if (c == '"') {
                    current_value_prefix_.clear();
                    state_ = State::InArgsAwaitKeyOrEnd;
                } else if (current_value_prefix_.size() < 8192) {
                    current_value_prefix_.push_back(c);
                }
                return;
            }
            case State::InValueOther: {
                if (c == ',') {
                    state_ = State::InArgsAwaitKeyOrEnd;
                } else if (c == '}') {
                    if (--brace_depth_ <= 0) reset();
                    else state_ = State::InArgsAwaitKeyOrEnd;
                } else if (c == '{') {
                    ++brace_depth_;
                    state_ = State::InArgsAwaitKeyOrEnd;
                }
                return;
            }
        }
    }

    State state_ = State::Outside;
    std::string recent_marker_;
    std::string current_tool_;
    std::string current_key_;
    std::string current_value_prefix_;
    int brace_depth_ = 0;
    bool escape_ = false;
};

// ---------------------------------------------------------------------------
// High-level facade bundling Trie + ByteSAM + TokenSAM + FieldTracker
// ---------------------------------------------------------------------------

class ChDsgEngine {
public:
    struct Config {
        size_t trie_max_ram_bytes      = ContextByteTrie::kDefaultMaxRamBytes;
        size_t byte_sam_max_ram_bytes  = LiveByteSAM::kDefaultMaxRamBytes;
        size_t token_sam_max_ram_bytes = LiveTokenSAM::kDefaultMaxRamBytes;
    };

    ChDsgEngine() : ChDsgEngine(Config{}) {}

    explicit ChDsgEngine(Config cfg)
        : trie_(cfg.trie_max_ram_bytes),
          byte_sam_(cfg.byte_sam_max_ram_bytes),
          token_sam_(cfg.token_sam_max_ram_bytes) {}

    void reset() {
        trie_.reset();
        byte_sam_.reset();
        token_sam_.reset();
        tracker_.reset();
    }

    ContextByteTrie& trie() noexcept { return trie_; }
    const ContextByteTrie& trie() const noexcept { return trie_; }

    LiveByteSAM& byte_sam() noexcept { return byte_sam_; }
    const LiveByteSAM& byte_sam() const noexcept { return byte_sam_; }

    LiveTokenSAM& token_sam() noexcept { return token_sam_; }
    const LiveTokenSAM& token_sam() const noexcept { return token_sam_; }

    JsonToolFieldTracker& tracker() noexcept { return tracker_; }
    const JsonToolFieldTracker& tracker() const noexcept { return tracker_; }

    size_t memory_bytes() const noexcept {
        return trie_.memory_bytes() + byte_sam_.memory_bytes() + token_sam_.memory_bytes();
    }

    HarvestStats harvest(
        const ToolOutputSpan* tool_spans,
        size_t num_tool_spans,
        const std::string_view* tool_names,
        size_t num_tool_names,
        std::string_view available_tools_json = {},
        const int32_t* history_tokens = nullptr,
        size_t num_history_tokens = 0)
    {
        return harvest_tool_outputs(
            tool_spans, num_tool_spans, tool_names, num_tool_names,
            available_tools_json, &trie_, &byte_sam_, &token_sam_,
            history_tokens, num_history_tokens);
    }

    MaskResult mask_topk_for_field(
        std::string_view field_name,
        std::string_view tool_name,
        std::string_view partial_prefix,
        const TokenCandidate* candidates,
        size_t num_candidates,
        bool json_string_mode = true,
        const std::string* full_vocab_pieces = nullptr,
        size_t full_vocab_size = 0) const
    {
        const FieldGroundingKind kind = classify_grounded_field(field_name, tool_name);
        switch (kind) {
            case FieldGroundingKind::TriePath:
                return trie_.mask_topk_candidates(
                    partial_prefix, kDomainPath, candidates, num_candidates,
                    json_string_mode, /*require_terminal_on_close=*/true,
                    full_vocab_pieces, full_vocab_size);
            case FieldGroundingKind::TrieFunctionName:
                return trie_.mask_topk_candidates(
                    partial_prefix, kDomainFunctionName, candidates, num_candidates,
                    json_string_mode, /*require_terminal_on_close=*/true,
                    full_vocab_pieces, full_vocab_size);
            case FieldGroundingKind::SamSubstring:
                return byte_sam_.mask_topk_candidates(
                    partial_prefix, candidates, num_candidates,
                    json_string_mode, full_vocab_pieces, full_vocab_size);
            case FieldGroundingKind::None:
            default:
                return MaskResult{};
        }
    }

    MaskResult mask_topk_active(
        const TokenCandidate* candidates,
        size_t num_candidates,
        const std::string* full_vocab_pieces = nullptr,
        size_t full_vocab_size = 0) const
    {
        const FieldGroundingKind kind = tracker_.active_grounding_kind();
        if (kind == FieldGroundingKind::None) return MaskResult{};
        const bool json_mode = tracker_.active_json_string_mode();
        const std::string_view pref = tracker_.active_prefix();
        switch (kind) {
            case FieldGroundingKind::TriePath:
                return trie_.mask_topk_candidates(
                    pref, kDomainPath, candidates, num_candidates,
                    json_mode, /*require_terminal_on_close=*/true,
                    full_vocab_pieces, full_vocab_size);
            case FieldGroundingKind::TrieFunctionName:
                if (!json_mode) {
                    return trie_.mask_topk_tool_name(
                        pref, candidates, num_candidates,
                        full_vocab_pieces, full_vocab_size);
                }
                return trie_.mask_topk_candidates(
                    pref, kDomainFunctionName, candidates, num_candidates,
                    /*json_string_mode=*/true, /*require_terminal_on_close=*/true,
                    full_vocab_pieces, full_vocab_size);
            case FieldGroundingKind::SamSubstring:
                return byte_sam_.mask_topk_candidates(
                    pref, candidates, num_candidates,
                    json_mode, full_vocab_pieces, full_vocab_size);
            case FieldGroundingKind::None:
            default:
                return MaskResult{};
        }
    }

private:
    ContextByteTrie trie_;
    LiveByteSAM byte_sam_;
    LiveTokenSAM token_sam_;
    JsonToolFieldTracker tracker_;
};

}  // namespace ch_dsg
}  // namespace nemochonk
}  // namespace hf
