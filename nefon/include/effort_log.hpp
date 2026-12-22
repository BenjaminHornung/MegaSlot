#pragma once

// Append-only effort block log for MegaSlot / NemoChonk (Design C).
// Remembers which [MODEL_SETTINGS] effort block stands in front of each user message
// so a stateless client that resends the full chat always gets the exact same prefix back.
// Old text never changes; effort switches append a new [MODEL_SETTINGS] block instead.

#include "env_compat.hpp"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {

enum class EffortSwitchMode : uint8_t {
    Exact  = 0, // default until GPU quality gate verifies append
    Append = 1, // leave old effort header untouched; append new block where effort changes
    Cap    = 2, // keep old effort header; enforce lower think budget via ThinkBudget
    Hybrid = 3, // cap when <= latest header effort; fall back to exact only when exceeding it
};

inline const char* effort_switch_mode_name(EffortSwitchMode m) noexcept {
    switch (m) {
        case EffortSwitchMode::Exact:  return "exact";
        case EffortSwitchMode::Append: return "append";
        case EffortSwitchMode::Cap:    return "cap";
        case EffortSwitchMode::Hybrid: return "hybrid";
    }
    return "exact";
}

inline bool try_parse_effort_switch_mode(std::string_view raw, EffortSwitchMode& out) noexcept {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (s == "exact") { out = EffortSwitchMode::Exact; return true; }
    if (s == "append" || s == "appended") { out = EffortSwitchMode::Append; return true; }
    if (s == "cap" || s == "capped") { out = EffortSwitchMode::Cap; return true; }
    if (s == "hybrid") { out = EffortSwitchMode::Hybrid; return true; }
    return false;
}

inline EffortSwitchMode parse_effort_switch_mode(std::string_view raw) noexcept {
    EffortSwitchMode out = EffortSwitchMode::Exact;
    (void)try_parse_effort_switch_mode(raw, out);
    return out;
}

inline EffortSwitchMode resolve_effort_switch_mode_from_env() noexcept {
    const char* v = hf::env::get("NEFON_EFFORT_SWITCH_MODE");
    if (!v || v[0] == '\0') return EffortSwitchMode::Exact;
    return parse_effort_switch_mode(v);
}

inline uint8_t effort_string_to_id(std::string_view eff) noexcept {
    if (eff == "none" || eff == "off") return 0u;
    if (eff == "low" || eff == "minimal") return 1u;
    if (eff == "high" || eff == "medium") return 2u;
    if (eff == "max" || eff == "xhigh" || eff == "persistent" ||
        eff == "infinity" || eff == "unlimited") return 3u;
    return 2u;
}

inline const char* effort_id_to_string(uint8_t id) noexcept {
    switch (id) {
        case 0u: return "none";
        case 1u: return "low";
        case 2u: return "high";
        case 3u: return "max";
        default: return "high";
    }
}

// Wiki-recommended immediate cap when lowering to "low" (instead of max_tokens / 4).
constexpr int kEffortLowThinkCapTokens = 768;
// Fixed cap when lowering max -> high (instead of 75% of max_tokens).
constexpr int kEffortMaxToHighCapTokens = 4096;

inline int resolve_max_to_high_cap_tokens() noexcept {
    const char* v = hf::env::get("NEFON_EFFORT_MAX_TO_HIGH_CAP");
    if (!v || v[0] == '\0') return kEffortMaxToHighCapTokens;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || n <= 0) return kEffortMaxToHighCapTokens;
    return static_cast<int>(std::clamp<long>(n, 1, 65536));
}

inline std::string format_effort_response_header(
    const std::string& want_effort,
    const char* tag)
{
    return want_effort + " (" + (tag ? tag : "exact") + ")";
}

// Deterministic 64-bit FNV-1a hash (stable across compilers/restarts).
inline uint64_t effort_fnv1a_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Compute keys[i] = hash of system, tools, and all client messages up to and including user message i.
// Sets out_in_tool_loop = true when assistant/tool messages appear after the last user message.
inline std::vector<uint64_t> compute_effort_user_keys(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    bool* out_in_tool_loop = nullptr)
{
    std::vector<uint64_t> keys;
    uint64_t h = 14695981039346656037ULL;
    if (tools.is_array() && !tools.empty()) {
        const std::string td = tools.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        h = effort_fnv1a_update(h, "T:", 2);
        h = effort_fnv1a_update(h, td.data(), td.size());
        h = effort_fnv1a_update(h, "\n", 1);
    }
    bool in_tool_loop = false;
    bool seen_user = false;
    if (messages.is_array()) {
        for (const auto& m : messages) {
            if (!m.is_object()) continue;
            const std::string role = m.value("role", "");
            h = effort_fnv1a_update(h, role.data(), role.size());
            h = effort_fnv1a_update(h, ":", 1);
            if (m.contains("content")) {
                const std::string cd = m["content"].is_string()
                    ? m["content"].get<std::string>()
                    : m["content"].dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                h = effort_fnv1a_update(h, cd.data(), cd.size());
            }
            if (role == "assistant") {
                if (m.contains("reasoning_content")) {
                    const std::string rc = m["reasoning_content"].is_string()
                        ? m["reasoning_content"].get<std::string>()
                        : m["reasoning_content"].dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                    h = effort_fnv1a_update(h, "|r:", 3);
                    h = effort_fnv1a_update(h, rc.data(), rc.size());
                } else if (m.contains("reasoning")) {
                    const std::string rc = m["reasoning"].is_string()
                        ? m["reasoning"].get<std::string>()
                        : m["reasoning"].dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                    h = effort_fnv1a_update(h, "|r:", 3);
                    h = effort_fnv1a_update(h, rc.data(), rc.size());
                }
                if (m.contains("tool_calls")) {
                    const std::string tc = m["tool_calls"].dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                    h = effort_fnv1a_update(h, "|tc:", 4);
                    h = effort_fnv1a_update(h, tc.data(), tc.size());
                }
                if (seen_user) in_tool_loop = true;
            } else if (role == "tool") {
                if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    const std::string id = m["tool_call_id"].get<std::string>();
                    h = effort_fnv1a_update(h, "|id:", 4);
                    h = effort_fnv1a_update(h, id.data(), id.size());
                }
                if (seen_user) in_tool_loop = true;
            }
            h = effort_fnv1a_update(h, "\n", 1);
            if (role == "user") {
                seen_user = true;
                in_tool_loop = false;
                keys.push_back(h);
            }
        }
    }
    if (out_in_tool_loop) *out_in_tool_loop = in_tool_loop;
    return keys;
}

struct EffortLog {
    using Layout = std::vector<uint8_t>;                  // effort per user message; a block is written where it changes
    struct Plan {
        Layout layout;
        bool pending = false;                             // pending: takes effect with the next user message
        bool switched = false;                            // true if layout contains an appended effort change
    };

    static constexpr size_t kMaxKeys = 4096;
    static constexpr size_t kMaxLayoutsPerKey = 4;

    // keys[i] = hash of system, tools and all client messages up to and including user message i.
    // in_tool_loop = the request holds assistant or tool messages after the last user message.
    // cached(layout) = how many tokens of the prompt rendered with this layout are already cached.
    template <class F>
    Plan plan(const std::vector<uint64_t>& keys, uint8_t want, bool in_tool_loop, F&& cached) {
        std::lock_guard<std::mutex> lk(mu_);
        if (keys.empty()) {
            return Plan{{want}, false, false};
        }
        auto best = [&](uint64_t key, bool only_want) -> const Layout* {
            const Layout* b = nullptr;
            long len = -1;
            if (auto it = log_.find(key); it != log_.end()) {
                for (auto& l : it->second) {
                    if (l.empty()) continue;
                    if (only_want && l.back() != want) continue;
                    Layout t = l;
                    t.resize(keys.size(), want);
                    const long n = 2 * long(cached(t)) + (l.back() == want ? 1 : 0);
                    if (n > len) {
                        len = n;
                        b = &l;
                    }
                }
            }
            return b;
        };
        const int k = int(keys.size()) - 1;
        if (const Layout* l = best(keys[size_t(k)], !in_tool_loop)) {
            touch_lru_locked(keys[size_t(k)]);
            bool has_sw = false;
            for (size_t i = 1; i < l->size(); ++i) {
                if ((*l)[i] != (*l)[i - 1]) { has_sw = true; break; }
            }
            return Plan{*l, l->back() != want, has_sw};
        }
        Plan p;
        for (int j = k - 1; j >= 0 && p.layout.empty(); --j) {
            if (const Layout* l = best(keys[size_t(j)], false)) {
                p.layout = *l;
            }
        }
        p.layout.resize(keys.size(), want); // new chat: plain header, as today
        for (size_t i = 1; i < p.layout.size(); ++i) {
            if (p.layout[i] != p.layout[i - 1]) { p.switched = true; break; }
        }
        insert_locked(keys[size_t(k)], p.layout);
        return p;
    }

    // Lookup existing layout (used by `cap` mode to keep latest header untouched).
    // Compares against the LATEST effort header in history (`l.back()`, not `l.front()`).
    // Records extended layouts so subsequent turns (e.g. HIGH -> NONE -> MAX) see the kept header.
    Layout lookup_cap_layout(const std::vector<uint64_t>& keys, uint8_t want) {
        std::lock_guard<std::mutex> lk(mu_);
        if (keys.empty()) return Layout{want == 0u ? uint8_t(2) : want};
        for (int j = int(keys.size()) - 1; j >= 0; --j) {
            if (auto it = log_.find(keys[size_t(j)]); it != log_.end() && !it->second.empty()) {
                Layout l = it->second.front();
                const uint8_t keep = l.empty() ? (want == 0u ? uint8_t(2) : want) : l.back();
                l.resize(keys.size(), keep);
                if (j + 1 < int(keys.size())) insert_locked(keys.back(), l);
                return l;
            }
        }
        Layout fresh(keys.size(), want == 0u ? uint8_t(2) : want);
        insert_locked(keys.back(), fresh);
        return fresh;
    }

    // Read-only lookup of the most recent history layout (returns false if no prior history exists).
    bool peek_latest_layout(const std::vector<uint64_t>& keys, Layout& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (keys.empty()) return false;
        for (int j = int(keys.size()) - 1; j >= 0; --j) {
            if (auto it = log_.find(keys[size_t(j)]); it != log_.end() && !it->second.empty()) {
                out = it->second.front();
                return !out.empty();
            }
        }
        return false;
    }

    // Record a fresh uniform exact-mode header so subsequent cap/hybrid turns see the new active header.
    void record_exact_layout(const std::vector<uint64_t>& keys, uint8_t want) {
        if (keys.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        Layout fresh(keys.size(), want);
        insert_locked(keys.back(), fresh);
    }

    static bool block_before(const Layout& l, size_t i) noexcept {
        return i == 0 || (i < l.size() && l[i] != l[i - 1]);
    }

    size_t key_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return log_.size();
    }

    bool save_to_file(const std::string& path) const {
        if (path.empty()) return false;
        std::lock_guard<std::mutex> save_lk(save_mu_);
        std::vector<std::pair<uint64_t, std::vector<Layout>>> snap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            snap.reserve(lru_.size());
            for (uint64_t k : lru_) {
                auto it = log_.find(k);
                if (it == log_.end()) continue;
                std::vector<Layout> ls(it->second.begin(), it->second.end());
                snap.emplace_back(k, std::move(ls));
            }
        }
        std::string tmp;
        try {
            const std::filesystem::path p(path);
            if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
            static std::atomic<uint64_t> tmp_seq{0};
            tmp = path + ".tmp." + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            const uint32_t magic = 0x45464C47u; // "EFLG"
            const uint32_t ver = 1u;
            const uint32_t n_keys = static_cast<uint32_t>(snap.size());
            out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            out.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
            out.write(reinterpret_cast<const char*>(&n_keys), sizeof(n_keys));
            for (const auto& [k, ls] : snap) {
                out.write(reinterpret_cast<const char*>(&k), sizeof(k));
                const uint32_t nl = static_cast<uint32_t>(ls.size());
                out.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
                for (const auto& l : ls) {
                    const uint32_t sz = static_cast<uint32_t>(l.size());
                    out.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
                    if (sz > 0) out.write(reinterpret_cast<const char*>(l.data()), sz);
                }
            }
            out.flush();
            if (!out.good()) {
                out.close();
                std::error_code rm_ec;
                std::filesystem::remove(tmp, rm_ec);
                return false;
            }
            out.close();
            std::error_code ec;
            std::filesystem::rename(tmp, path, ec);
            if (ec) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp, rm_ec);
                return false;
            }
            return true;
        } catch (...) {
            if (!tmp.empty()) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp, rm_ec);
            }
            return false;
        }
    }

    bool load_from_file(const std::string& path) {
        if (path.empty()) return false;
        try {
            std::ifstream in(path, std::ios::binary);
            if (!in) return false;
            uint32_t magic = 0, ver = 0, n_keys = 0;
            in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
            in.read(reinterpret_cast<char*>(&ver), sizeof(ver));
            in.read(reinterpret_cast<char*>(&n_keys), sizeof(n_keys));
            if (!in || magic != 0x45464C47u || ver != 1u || n_keys > kMaxKeys * 2) return false;
            std::unordered_map<uint64_t, std::list<Layout>> loaded;
            std::list<uint64_t> loaded_lru;
            std::unordered_map<uint64_t, std::list<uint64_t>::iterator> loaded_lru_pos;
            for (uint32_t i = 0; i < n_keys; ++i) {
                uint64_t k = 0;
                uint32_t nl = 0;
                in.read(reinterpret_cast<char*>(&k), sizeof(k));
                in.read(reinterpret_cast<char*>(&nl), sizeof(nl));
                if (!in || nl > kMaxLayoutsPerKey * 4) return false;
                std::list<Layout> ls;
                for (uint32_t j = 0; j < nl; ++j) {
                    uint32_t sz = 0;
                    in.read(reinterpret_cast<char*>(&sz), sizeof(sz));
                    if (!in || sz > 65536u) return false;
                    Layout l(sz);
                    if (sz > 0) in.read(reinterpret_cast<char*>(l.data()), sz);
                    if (!in) return false;
                    if (ls.size() < kMaxLayoutsPerKey) ls.push_back(std::move(l));
                }
                if (loaded.size() < kMaxKeys && !ls.empty() && loaded.find(k) == loaded.end()) {
                    loaded.emplace(k, std::move(ls));
                    loaded_lru.push_back(k);
                    loaded_lru_pos[k] = std::prev(loaded_lru.end());
                }
            }
            std::lock_guard<std::mutex> lk(mu_);
            log_ = std::move(loaded);
            lru_ = std::move(loaded_lru);
            lru_pos_ = std::move(loaded_lru_pos);
            return true;
        } catch (...) {
            return false;
        }
    }

private:
    void touch_lru_locked(uint64_t key) {
        auto it = lru_pos_.find(key);
        if (it != lru_pos_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
        }
    }

    void insert_locked(uint64_t key, const Layout& l) {
        auto& v = log_[key];
        v.push_front(l);
        if (v.size() > kMaxLayoutsPerKey) v.pop_back();
        auto pit = lru_pos_.find(key);
        if (pit != lru_pos_.end()) {
            lru_.splice(lru_.begin(), lru_, pit->second);
        } else {
            lru_.push_front(key);
            lru_pos_[key] = lru_.begin();
            while (log_.size() > kMaxKeys && !lru_.empty()) {
                const uint64_t ev = lru_.back();
                lru_.pop_back();
                lru_pos_.erase(ev);
                log_.erase(ev);
            }
        }
    }

    mutable std::mutex save_mu_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::list<Layout>> log_; // saved next to session/cache files; losing it costs one replay
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> lru_pos_;
};

} // namespace nemochonk
} // namespace hf
