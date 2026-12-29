#pragma once

// ResidentMap + ParkedSession Guest Isolation & Multi-Agent Policy Helpers (Sprint B).
// Header-only so CPU unit tests exercise the exact production state machine and rounding math.

#include "prefix_hash.hpp"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {

// Checkpoint kind stored in PrefixStateEntry (Design B).
enum class CkptKind : uint8_t {
    Prompt = 0,
    Ladder = 1,
    Decode = 2,
};

// Tracks which prefix chain hash currently occupies KV/indexer rows [256*b, 256*b + 256).
// 16 KiB at 256K context (1024 blocks * 16 B).
struct ResidentMap {
    static constexpr int kBlockTokens = 256;
    std::vector<Hash128> h;

    void init(int max_seq_len) {
        const size_t n = (max_seq_len > 0) ? size_t((max_seq_len + kBlockTokens - 1) / kBlockTokens) : 0u;
        h.assign(n, Hash128{});
    }

    void clear() noexcept {
        std::fill(h.begin(), h.end(), Hash128{});
    }

    // Call BEFORE any kernel/path that writes main KV/indexer rows [pos, pos + m).
    void dirty(int pos, int m) noexcept {
        if (m <= 0 || h.empty()) return;
        const int b0 = std::max(0, pos >> 8);
        const int b1 = std::min(static_cast<int>(h.size()) - 1, (pos + m - 1) >> 8);
        for (int b = b0; b <= b1; ++b) {
            h[static_cast<size_t>(b)] = Hash128{};
        }
    }

    // MTP rows are stored 1 position early (block b owns MTP rows [256*b - 1, 256*b + 254]).
    // Mark every block whose MTP row in [kv_pos, kv_pos + m) is written.
    void dirty_mtp_write(int kv_pos, int m) noexcept {
        if (m <= 0 || h.empty()) return;
        const int r0 = std::max(0, kv_pos);
        const int r1 = r0 + m - 1;
        const int b0 = std::max(0, (r0 + 1) >> 8);
        const int b1 = std::min(static_cast<int>(h.size()) - 1, (r1 + 1) >> 8);
        for (int b = b0; b <= b1; ++b) {
            h[static_cast<size_t>(b)] = Hash128{};
        }
    }

    // Round a guest write extent [0, extent) up with (extent + 1 + 255) / 256 to cover
    // MTP rows stored 1 position early.
    static constexpr int mtp_clobber_blocks(int extent) noexcept {
        return (extent <= 0) ? 0 : ((extent + 1 + (kBlockTokens - 1)) / kBlockTokens);
    }

    void dirty_mtp_extent(int extent) noexcept {
        if (extent <= 0 || h.empty()) return;
        const int n = std::min(static_cast<int>(h.size()), mtp_clobber_blocks(extent));
        for (int b = 0; b < n; ++b) {
            h[static_cast<size_t>(b)] = Hash128{};
        }
    }

    void mark_block(int b, Hash128 hash) noexcept {
        if (b >= 0 && static_cast<size_t>(b) < h.size()) {
            h[static_cast<size_t>(b)] = hash;
        }
    }

    bool matches(int b, Hash128 hash) const noexcept {
        return !hash.is_zero() && b >= 0 && static_cast<size_t>(b) < h.size() &&
               h[static_cast<size_t>(b)] == hash;
    }

    size_t count_blocks_to_copy(const std::vector<Hash128>& chain, int n_blocks = -1) const noexcept {
        const int lim = (n_blocks < 0)
            ? static_cast<int>(chain.size())
            : std::min(n_blocks, static_cast<int>(chain.size()));
        size_t need = 0;
        for (int b = 0; b < lim; ++b) {
            if (!matches(b, chain[static_cast<size_t>(b)])) ++need;
        }
        return need;
    }
};

// Design B helper: reverse-order chain stamping so block 0 (the root) gets the newest timestamp
// and is evicted LAST in RAM.
template <typename StampFn>
inline void stamp_chain_root_last(int n_blocks, StampFn&& stamp_block) {
    for (int b = n_blocks - 1; b >= 0; --b) {
        stamp_block(b);
    }
}

// Design B helper: given sorted candidate block indices with valid state and the index of the
// first missing/corrupt KV block (`first_bad_kv`, or INT32_MAX if all KV blocks loaded),
// return the highest candidate block j < first_bad_kv (or -1 if none exists).
inline int select_fallback_state_block(
    const std::vector<int>& candidate_state_blocks,
    int first_bad_kv,
    int max_allowed_block = 0x7fffffff) noexcept
{
    int best = -1;
    for (int j : candidate_state_blocks) {
        if (j >= first_bad_kv || j > max_allowed_block) continue;
        if (j > best) best = j;
    }
    return best;
}

// Wave-80 GAP-03: Exact committed media span identity stored in ParkedSession so
// multimodal sessions (Playwright / Studio screenshots) park & resume across Guest
// / Tool-Wait turns and never collide between distinct images with identical token IDs.
struct ParkedMediaSpan {
    int32_t seq_start = 0;
    int32_t seq_len = 0;
    Hash128 content_hash{};
    Hash128 projector_hash{};
    bool operator==(const ParkedMediaSpan& o) const noexcept {
        return seq_start == o.seq_start && seq_len == o.seq_len &&
               content_hash == o.content_hash && projector_hash == o.projector_hash;
    }
};

// Pinned-DDR5 snapshot of a parked session (~31 MiB DDR5 each, 0 B VRAM).
struct ParkedSession {
    Hash128 adapter{};
    Hash128 decensor{};
    Hash128 rolling{};
    std::vector<Hash128> chain;      // full-block hashes 0..n-1
    std::vector<Hash128> omni_digests;          // 256-tok block media digests (empty for pure text)
    std::vector<ParkedMediaSpan> media_spans;   // committed media spans in [0, cur_pos)
    std::vector<int64_t> history;
    int cur_pos = 0;
    int mtp_kv_pos = 0;
    uint8_t* h_state_fp32 = nullptr; // one exact GDP + conv FP32 slot (pinned via cudaHostAlloc)
    size_t h_state_bytes = 0;
    std::vector<float> trunk_hidden; // cfg_.dim floats for MTP
    std::vector<uint8_t> tail_rows;  // partial last block (<= 702 KiB)
    int tail_tokens = 0;
    uint32_t lora_phase = 0;
    bool decensor_think = false;
    uint64_t last_use = 0;
    bool valid = false;

    Hash128 first_block_hash() const noexcept {
        return chain.empty() ? Hash128{} : chain.front();
    }
};

struct SessionKey {
    Hash128 adapter{};
    Hash128 decensor{};
    Hash128 first_block{};

    bool operator==(const SessionKey& o) const noexcept {
        return adapter == o.adapter && decensor == o.decensor && first_block == o.first_block;
    }
};

enum class SessionAction : uint8_t {
    HotExtend    = 0,
    ResumeParked = 1,
    RunGuest     = 2,
    StartNew     = 3,
};

struct SessionDecision {
    SessionAction action = SessionAction::StartNew;
    int parked_slot = -1;
    int matched_tokens = 0;
    bool promoted_from_guest = false;
};

// Unified current-session leaf transition helper so every switch releases the old
// leaf's in_use pin and pins the new non-zero leaf atomically in the caller's flow.
template <typename SetInUseFn>
inline void transition_session_leaf(Hash128& current_leaf, Hash128 next_leaf, SetInUseFn&& set_in_use) {
    if (!current_leaf.is_zero() && current_leaf != next_leaf) {
        set_in_use(current_leaf, false);
    }
    current_leaf = next_leaf;
    if (!next_leaf.is_zero()) {
        set_in_use(next_leaf, true);
    }
}

// Pure state-machine classifier for HOT / PARKED / Guest / COLD transitions.
struct SessionParkingPolicy {
    static constexpr int kMaxParkedSlots = 4;
    static constexpr int kGuestMaxTotalTokens = 8192;
    static constexpr int kDefaultMaxConsecutiveGuests = 4;

    int consecutive_guests = 0;
    int max_consecutive_guests = kDefaultMaxConsecutiveGuests;

    static int common_prefix_len(const std::vector<int64_t>& a, const int64_t* b, size_t b_len) noexcept {
        const size_t lim = std::min(a.size(), b_len);
        size_t i = 0;
        while (i < lim && a[i] == b[i]) ++i;
        return static_cast<int>(i);
    }

    static bool media_prefix_matches(
        const std::vector<Hash128>* parked_omni,
        const std::vector<ParkedMediaSpan>* parked_spans,
        int prefix_len,
        const std::vector<Hash128>* req_omni,
        const std::vector<ParkedMediaSpan>* req_spans) noexcept
    {
        auto count_spans_before = [](const std::vector<ParkedMediaSpan>* spans, int limit) noexcept -> size_t {
            if (!spans) return 0u;
            size_t c = 0u;
            for (const auto& s : *spans) {
                if (s.seq_start < limit) ++c;
            }
            return c;
        };
        const int n_full = (prefix_len > 0) ? (prefix_len / ResidentMap::kBlockTokens) : 0;
        bool p_has = count_spans_before(parked_spans, prefix_len) > 0u;
        bool r_has = count_spans_before(req_spans, prefix_len) > 0u;
        if (!p_has && parked_omni) {
            for (int b = 0; b < n_full && static_cast<size_t>(b) < parked_omni->size(); ++b) {
                if (!(*parked_omni)[static_cast<size_t>(b)].is_zero()) { p_has = true; break; }
            }
        }
        if (!r_has && req_omni) {
            for (int b = 0; b < n_full && static_cast<size_t>(b) < req_omni->size(); ++b) {
                if (!(*req_omni)[static_cast<size_t>(b)].is_zero()) { r_has = true; break; }
            }
        }
        if (!p_has && !r_has) return true;
        if (p_has != r_has) return false;
        for (int b = 0; b < n_full; ++b) {
            const Hash128 pm = (parked_omni && static_cast<size_t>(b) < parked_omni->size())
                ? (*parked_omni)[static_cast<size_t>(b)] : Hash128{};
            const Hash128 rm = (req_omni && static_cast<size_t>(b) < req_omni->size())
                ? (*req_omni)[static_cast<size_t>(b)] : Hash128{};
            if (!(pm == rm)) return false;
        }
        const size_t p_cnt = count_spans_before(parked_spans, prefix_len);
        const size_t r_cnt = count_spans_before(req_spans, prefix_len);
        if (p_cnt != r_cnt) return false;
        if (p_cnt == 0u) return true;
        size_t ri = 0u;
        for (const auto& ps : *parked_spans) {
            if (ps.seq_start >= prefix_len) continue;
            while (ri < req_spans->size() && (*req_spans)[ri].seq_start >= prefix_len) ++ri;
            if (ri >= req_spans->size()) return false;
            const auto& rs = (*req_spans)[ri++];
            const int p_end = std::min(ps.seq_start + ps.seq_len, prefix_len);
            const int r_end = std::min(rs.seq_start + rs.seq_len, prefix_len);
            if (ps.seq_start != rs.seq_start || p_end != r_end ||
                !(ps.content_hash == rs.content_hash) ||
                !(ps.projector_hash == rs.projector_hash)) {
                return false;
            }
        }
        return true;
    }

    static bool is_exact_live_extension(
        const std::vector<int64_t>& live_history,
        const Hash128& live_adapter,
        const Hash128& live_decensor,
        const int64_t* prompt_tokens,
        size_t prompt_len,
        const Hash128& req_adapter,
        const Hash128& req_decensor,
        const std::vector<Hash128>* live_omni = nullptr,
        const std::vector<ParkedMediaSpan>* live_spans = nullptr,
        const std::vector<Hash128>* req_omni = nullptr,
        const std::vector<ParkedMediaSpan>* req_spans = nullptr) noexcept
    {
        if (live_history.empty() || live_history.size() >= prompt_len) return false;
        if (!(live_adapter == req_adapter) || !(live_decensor == req_decensor)) return false;
        if (std::memcmp(live_history.data(), prompt_tokens, live_history.size() * sizeof(int64_t)) != 0) {
            return false;
        }
        return media_prefix_matches(
            live_omni, live_spans, static_cast<int>(live_history.size()), req_omni, req_spans);
    }

    // Choose best parked slot matching (adapter, decensor, first_block_hash) by longest common prefix.
    static int find_best_parked(
        const std::array<ParkedSession, kMaxParkedSlots>& slots,
        const SessionKey& key,
        const int64_t* prompt_tokens,
        size_t prompt_len,
        int* out_match_tokens = nullptr,
        const std::vector<Hash128>* req_omni = nullptr,
        const std::vector<ParkedMediaSpan>* req_spans = nullptr) noexcept
    {
        int best_slot = -1;
        int best_match = -1;
        uint64_t best_use = 0;
        const bool req_has_media = (req_omni && !req_omni->empty()) || (req_spans && !req_spans->empty());
        for (int i = 0; i < kMaxParkedSlots; ++i) {
            const auto& ps = slots[static_cast<size_t>(i)];
            if (!ps.valid || ps.cur_pos <= 0) continue;
            if (!(ps.adapter == key.adapter) || !(ps.decensor == key.decensor)) continue;
            if (!key.first_block.is_zero() && !(ps.first_block_hash() == key.first_block)) continue;
            const int lcp = common_prefix_len(ps.history, prompt_tokens, prompt_len);
            if (key.first_block.is_zero() && lcp == 0) continue;
            const bool ps_has_media = !ps.omni_digests.empty() || !ps.media_spans.empty();
            if (ps_has_media || req_has_media) {
                const int cmp_len = std::min(lcp, ps.cur_pos);
                if (!media_prefix_matches(&ps.omni_digests, &ps.media_spans, cmp_len, req_omni, req_spans)) {
                    continue;
                }
            }
            if (lcp > best_match || (lcp == best_match && ps.last_use > best_use)) {
                best_slot = i;
                best_match = lcp;
                best_use = ps.last_use;
            }
        }
        if (out_match_tokens) *out_match_tokens = (best_match < 0) ? 0 : best_match;
        return best_slot;
    }

    static int choose_evict_slot(
        const std::array<ParkedSession, kMaxParkedSlots>& slots,
        int exclude_slot = -1) noexcept
    {
        for (int i = 0; i < kMaxParkedSlots; ++i) {
            if (i == exclude_slot) continue;
            if (!slots[static_cast<size_t>(i)].valid) return i;
        }
        int victim = -1;
        uint64_t oldest = 0;
        for (int i = 0; i < kMaxParkedSlots; ++i) {
            if (i == exclude_slot) continue;
            if (victim < 0 || slots[static_cast<size_t>(i)].last_use < oldest) {
                oldest = slots[static_cast<size_t>(i)].last_use;
                victim = i;
            }
        }
        return (victim >= 0) ? victim : 0;
    }

    SessionDecision classify(
        const SessionKey& key,
        int max_tokens,
        const int64_t* prompt_tokens,
        size_t prompt_len,
        bool live_active,
        const std::vector<int64_t>& live_history,
        const Hash128& live_adapter,
        const Hash128& live_decensor,
        const std::array<ParkedSession, kMaxParkedSlots>& slots,
        bool has_pending_hot_resume = false,
        const std::vector<Hash128>* live_omni = nullptr,
        const std::vector<ParkedMediaSpan>* live_spans = nullptr,
        const std::vector<Hash128>* req_omni = nullptr,
        const std::vector<ParkedMediaSpan>* req_spans = nullptr) noexcept
    {
        SessionDecision dec;
        if (live_active && is_exact_live_extension(
                live_history, live_adapter, live_decensor,
                prompt_tokens, prompt_len, key.adapter, key.decensor,
                live_omni, live_spans, req_omni, req_spans)) {
            consecutive_guests = 0;
            dec.action = SessionAction::HotExtend;
            dec.matched_tokens = static_cast<int>(live_history.size());
            return dec;
        }

        int match_toks = 0;
        const int slot = find_best_parked(
            slots, key, prompt_tokens, prompt_len, &match_toks, req_omni, req_spans);
        if (slot >= 0 && match_toks >= ResidentMap::kBlockTokens) {
            consecutive_guests = 0;
            dec.action = SessionAction::ResumeParked;
            dec.parked_slot = slot;
            dec.matched_tokens = match_toks;
            return dec;
        }

        const bool small_unrelated = (static_cast<int64_t>(prompt_len) + static_cast<int64_t>(std::max(0, max_tokens))) <= kGuestMaxTotalTokens;
        if ((live_active || has_pending_hot_resume) && small_unrelated) {
            if (consecutive_guests < max_consecutive_guests) {
                ++consecutive_guests;
                dec.action = SessionAction::RunGuest;
                return dec;
            }
            // Too many consecutive guests: promote to regular parked session!
            consecutive_guests = 0;
            dec.action = SessionAction::StartNew;
            dec.promoted_from_guest = true;
            return dec;
        }

        consecutive_guests = 0;
        dec.action = SessionAction::StartNew;
        return dec;
    }
};

// Normalize a workspace path for consistent `.clm` scope hashing.
inline std::string normalize_workspace_root(std::string_view raw) {
    size_t b = 0;
    while (b < raw.size() && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    size_t e = raw.size();
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        char c = raw[i];
        if (c == '\\') c = '/';
        // Strip surrounding quotes if present in header or system prompt.
        if ((i == b || i + 1 == e) && (c == '"' || c == '\'' || c == '`')) continue;
        if (c == '/' && !out.empty() && out.back() == '/') continue;
        out.push_back(c);
    }
    while (out.size() > 1 && out.back() == '/') out.pop_back();
    return out;
}

inline uint8_t hash_workspace_to_clm_scope(std::string_view workspace_root) noexcept {
    const std::string norm = normalize_workspace_root(workspace_root);
    if (norm.empty()) return 0u;
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : norm) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return static_cast<uint8_t>(1u + (h % 255u));
}

inline std::string extract_workspace_from_system_text(std::string_view text) {
    auto ieq_prefix = [](std::string_view line, std::string_view prefix) -> bool {
        if (line.size() < prefix.size()) return false;
        for (size_t i = 0; i < prefix.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(line[i])) !=
                std::tolower(static_cast<unsigned char>(prefix[i]))) {
                return false;
            }
        }
        return true;
    };
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        std::string_view line = (nl == std::string_view::npos)
            ? text.substr(pos)
            : text.substr(pos, nl - pos);
        size_t b = 0;
        while (b < line.size() && (line[b] == ' ' || line[b] == '\t' || line[b] == '-' || line[b] == '*')) ++b;
        line.remove_prefix(b);
        for (std::string_view prefix : {
                 std::string_view("Working directory:"),
                 std::string_view("cwd:"),
                 std::string_view("Workspace:")}) {
            if (ieq_prefix(line, prefix)) {
                const std::string norm = normalize_workspace_root(line.substr(prefix.size()));
                if (!norm.empty()) return norm;
            }
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    return {};
}

// Derive .clm scope ID:
//   1. Explicit integer "clm_scope_id" in request body wins (clamped 0..255).
//   2. Else hash `X-MegaSlot-Workspace` header -> 1 + (hash % 255).
//   3. Else extract Working directory:/cwd:/Workspace: from system/developer messages -> 1 + (hash % 255).
//   4. Else fallback to 0.
inline uint8_t derive_workspace_clm_scope(
    const nlohmann::json& body,
    std::string_view workspace_hdr,
    const nlohmann::json& messages) noexcept
{
    if (body.is_object() && body.contains("clm_scope_id") && body["clm_scope_id"].is_number_integer()) {
        return static_cast<uint8_t>(std::clamp(body["clm_scope_id"].get<int64_t>(), int64_t{0}, int64_t{255}));
    }
    if (!workspace_hdr.empty()) {
        const uint8_t s = hash_workspace_to_clm_scope(workspace_hdr);
        if (s != 0u) return s;
    }
    if (messages.is_array()) {
        for (const auto& m : messages) {
            if (!m.is_object()) continue;
            const std::string role = m.value("role", "");
            if (role != "system" && role != "developer") continue;
            if (!m.contains("content")) continue;
            const auto& c = m["content"];
            if (c.is_string()) {
                const std::string ws = extract_workspace_from_system_text(c.get<std::string>());
                if (!ws.empty()) return hash_workspace_to_clm_scope(ws);
            } else if (c.is_array()) {
                for (const auto& part : c) {
                    if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                        const std::string ws = extract_workspace_from_system_text(part["text"].get<std::string>());
                        if (!ws.empty()) return hash_workspace_to_clm_scope(ws);
                    }
                }
            }
        }
    }
    return 0u;
}

} // namespace nemochonk
} // namespace hf
