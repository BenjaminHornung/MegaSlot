#pragma once
// ============================================================================
// Wave-116 Track B - 5L Late-Mount Repo-KV Slab HTTP control-plane bridge
// Framework-agnostic (no httplib / nlohmann), same pattern as W4D-4
// nemochonk_tombstone_http.hpp: plain request/response structs + hand-built JSON.
//
// Opt-in: NEFON_PRO7_REPO_KV_SLAB_5L (default OFF). Disabled => strict no-op: the
// deterministic 200 {"enabled":false} body is returned BEFORE the request body is looked
// at (no state, no mutex, no allocation beyond the response string).
//
// Routes (schema tag "nemochonk.repo-kv-slab-5l-http/v1"):
//   GET  /api/repo_kv_slab_5l/status     -> 200 status JSON
//   POST /api/repo_kv_slab_5l/mount      -> 200 | 400 (bad json / KILL-1 unstripped BOS) | 409 (KILL-3 budget)
//   POST /api/repo_kv_slab_5l/acquire    -> 200 | 400 | 404 unknown_slab
//   POST /api/repo_kv_slab_5l/release    -> 200 (freed:true when the last ref drops) | 400 | 404
//   POST /api/repo_kv_slab_5l/tombstone  -> 200 (Age-0 span insert + compaction report) | 400 | 404
//   POST /api/repo_kv_slab_5l/compact    -> 200 | 404
//   wrong method on a known route        -> 405 method_not_allowed
//   any other path                       -> std::nullopt (caller's own 404)
// ============================================================================

#include "nemochonk_repo_kv_slab_5l.hpp"

#include <atomic>
#include <charconv>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace hf::nemochonk::repo_kv_slab_5l {

namespace http {

inline constexpr std::string_view kSchemaTag = "nemochonk.repo-kv-slab-5l-http/v1";
inline constexpr size_t kMaxJsonBodyBytes = 256u * 1024u;
inline constexpr std::string_view kRoutePrefix = "/api/repo_kv_slab_5l/";

struct HttpRequest {
    std::string_view method;
    std::string_view path;
    std::string_view body;
};

struct HttpResponse {
    int         status = 200;
    std::string body;
    const char* content_type = "application/json";
};

inline constexpr std::string_view http_status_text(int s) noexcept {
    switch (s) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        default:  return "";
    }
}

// ---- minimal JSON token finder -------------------------------------------
inline bool json_find(std::string_view body, std::string_view key, std::string_view& out) noexcept {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t p = body.find(needle);
    if (p == std::string_view::npos) return false;
    p += needle.size();
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) ++p;
    if (p >= body.size() || body[p] != ':') return false;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) ++p;
    if (p >= body.size()) return false;
    const char c = body[p];
    if (c == '"') {
        const size_t e = body.find('"', p + 1u);
        if (e == std::string_view::npos) return false;
        out = body.substr(p + 1u, e - p - 1u);
        return true;
    }
    size_t e = p;
    while (e < body.size() && body[e] != ',' && body[e] != '}' && body[e] != ']' &&
           body[e] != ' ' && body[e] != '\n' && body[e] != '\r' && body[e] != '\t') ++e;
    if (e == p) return false;
    out = body.substr(p, e - p);
    return true;
}

inline bool json_u64(std::string_view body, std::string_view key, uint64_t& out) noexcept {
    std::string_view tok;
    if (!json_find(body, key, tok)) return false;
    uint64_t v = 0u;
    const auto* first = tok.data();
    const auto* last = tok.data() + tok.size();
    const auto res = std::from_chars(first, last, v);
    if (res.ec != std::errc() || res.ptr != last) return false;
    out = v;
    return true;
}

inline bool json_bool(std::string_view body, std::string_view key, bool& out) noexcept {
    std::string_view tok;
    if (!json_find(body, key, tok)) return false;
    if (tok == "true") { out = true; return true; }
    if (tok == "false") { out = false; return true; }
    return false;
}

inline std::string js_u64(std::string_view key, uint64_t v) {
    return "\"" + std::string(key) + "\":" + std::to_string(v);
}
inline std::string js_str(std::string_view key, std::string_view v) {
    return "\"" + std::string(key) + "\":\"" + std::string(v) + "\"";
}
inline std::string js_bool(std::string_view key, bool v) {
    return "\"" + std::string(key) + "\":" + (v ? "true" : "false");
}

inline HttpResponse make_response(int status, std::string body) {
    HttpResponse r{};
    r.status = status;
    r.body = std::move(body);
    return r;
}

inline std::string error_body(std::string_view error, const char* kill, int status) {
    std::string s = "{";
    s += js_str("schema", kSchemaTag) + "," + js_str("error", error) + "," + js_u64("status", static_cast<uint64_t>(status));
    if (kill) s += "," + js_str("kill", kill);
    s += "}";
    return s;
}

// ---- the bridge -------------------------------------------------------------
class RepoKvSlab5lHttpBridge {
public:
    void configure(bool enabled, uint64_t default_repo_tokens = kTokens2m,
                   uint64_t budget_bytes = SharedSlabRegistry::default_budget_bytes()) {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_.store(enabled, std::memory_order_release);
        default_repo_tokens_ = default_repo_tokens;
        registry_ = SharedSlabRegistry(budget_bytes);
        mounts_ = 0u; rejects_ = 0u; tombstones_ = 0u; compactions_ = 0u; budget_rejects_ = 0u;
    }

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }

    // Wave-120 C: concise read-only counters for /health and /api/stats (one mutex acquisition).
    // Callers that may be disabled must check enabled() first so no mutex is taken when OFF.
    struct Summary {
        uint64_t default_repo_tokens = 0u;
        uint64_t live_slabs = 0u;
        uint64_t shared_bytes_in_use = 0u;
        uint64_t overlay_bytes_in_use = 0u;
        uint64_t total_refs = 0u;
        uint64_t mounts = 0u;
        uint64_t rejects = 0u;
        uint64_t budget_rejects = 0u;
        uint64_t tombstones = 0u;
        uint64_t compactions = 0u;
    };
    Summary summary() {
        std::lock_guard<std::mutex> lk(mu_);
        Summary s{};
        s.default_repo_tokens = default_repo_tokens_;
        s.live_slabs = registry_.live_slabs();
        s.shared_bytes_in_use = registry_.shared_bytes_in_use();
        s.overlay_bytes_in_use = registry_.overlay_bytes_in_use();
        s.total_refs = registry_.total_refs();
        s.mounts = mounts_;
        s.rejects = rejects_;
        s.budget_rejects = budget_rejects_;
        s.tombstones = tombstones_;
        s.compactions = compactions_;
        return s;
    }

    // Returns std::nullopt for unknown paths (caller 404s).
    std::optional<HttpResponse> route_dispatch(const HttpRequest& req) {
        if (req.path.size() < kRoutePrefix.size() || req.path.compare(0u, kRoutePrefix.size(), kRoutePrefix) != 0) {
            return std::nullopt;
        }
        const std::string_view route = req.path.substr(kRoutePrefix.size());
        if (route.rfind('/') != std::string_view::npos) return std::nullopt;
        static constexpr std::string_view kKnown[] = {"status", "mount", "acquire", "release", "tombstone", "compact"};
        bool known = false;
        for (auto k : kKnown) known = known || (route == k);
        if (!known) return std::nullopt;

        if (!enabled()) {
            // Strict no-op: deterministic body BEFORE looking at the request body.
            return make_response(200, "{" + js_str("schema", kSchemaTag) + "," + js_bool("enabled", false) + "}");
        }
        const bool get = (req.method == "GET");
        const bool post = (req.method == "POST");
        if (route == "status") {
            if (!get) return make_response(405, error_body("method_not_allowed", nullptr, 405));
            return handle_status();
        }
        if (!post) return make_response(405, error_body("method_not_allowed", nullptr, 405));
        if (req.body.size() > kMaxJsonBodyBytes) return make_response(413, error_body("body_too_large", nullptr, 413));

        std::lock_guard<std::mutex> lk(mu_);
        if (route == "mount")    return handle_mount(req.body);
        if (route == "acquire")  return handle_acquire(req.body);
        if (route == "release")  return handle_release(req.body);
        if (route == "tombstone") return handle_tombstone(req.body);
        return handle_compact(req.body);
    }

private:
    std::optional<HttpResponse> handle_status() {
        std::lock_guard<std::mutex> lk(mu_);
        const Hbm2Plan p = plan_hbm2_contract_5l_shared(default_repo_tokens_);
        std::string slabs = "[";
        for (size_t i = 0u; i < SharedSlabRegistry::kMaxSlabs; ++i) {
            const int32_t id = static_cast<int32_t>(i);
            const SharedSlab* s = registry_.slab(id);
            if (!s || !s->live) continue;
            if (slabs.size() > 1u) slabs += ",";
            slabs += "{" + js_u64("slab_id", static_cast<uint64_t>(id)) + "," + js_u64("fingerprint", s->fingerprint) +
                     "," + js_u64("repo_tokens", s->repo_tokens) + "," + js_u64("refcount", registry_.refcount(id)) +
                     "," + js_u64("slab_bytes", s->slab_bytes) + "," + js_u64("tombstone_spans", s->tomb.n_spans()) +
                     "," + js_u64("dead_tokens", s->tomb.dead_tokens()) + "," + js_u64("rebase_epoch", s->tomb.rebase_epoch()) + "}";
        }
        slabs += "]";
        std::string b = "{";
        b += js_str("schema", kSchemaTag) + "," + js_bool("enabled", true);
        b += "," + js_str("mode", kMode) + "," + js_str("layers", kLayers) + "," + js_u64("layer_mask", kLayerMask5L);
        b += "," + js_u64("default_repo_tokens", default_repo_tokens_);
        b += "," + js_u64("slab_bytes_500k", kBytesAt500k) + "," + js_u64("slab_bytes_2m", kBytesAt2m);
        b += "," + js_u64("livemem_module_bytes", br::kLiveMemHbm2Bytes);
        b += "," + js_u64("arena_bytes", kArenaBytes) + "," + js_u64("fixed_bytes", kFixedBytes) +
             "," + js_u64("e1_brain_bytes", kBudgetE1BrainBytes);
        b += "," + js_bool("plan_fits", p.fits_alloc) + "," + js_u64("plan_total_bytes", p.total_alloc_bytes) +
             "," + js_u64("plan_headroom_bytes", p.headroom_alloc_bytes);
        b += "," + js_u64("live_slabs", registry_.live_slabs()) + "," + js_u64("shared_bytes_in_use", registry_.shared_bytes_in_use()) +
             "," + js_u64("overlay_bytes_in_use", registry_.overlay_bytes_in_use()) + "," + js_u64("total_refs", registry_.total_refs());
        b += "," + js_u64("mounts", mounts_) + "," + js_u64("rejects", rejects_) + "," + js_u64("budget_rejects", budget_rejects_) +
             "," + js_u64("tombstones", tombstones_) + "," + js_u64("compactions", compactions_);
        b += ",\"slabs\":" + slabs + "}";
        return make_response(200, std::move(b));
    }

    std::optional<HttpResponse> handle_mount(std::string_view body) {
        MountRequest r{};
        r.repo_tokens = default_repo_tokens_;
        bool has_bos = false;
        uint64_t lm = kLayerMask5L;
        if (!json_u64(body, "repo_tokens", r.repo_tokens)) r.repo_tokens = default_repo_tokens_;
        if (json_u64(body, "layer_mask", lm)) r.layer_mask = static_cast<uint32_t>(lm);
        if (json_bool(body, "bos_stripped", r.bos_stripped)) has_bos = true;
        if (!json_bool(body, "warm", r.warm)) r.warm = false;
        if (!json_u64(body, "repo_map_tokens", r.repo_map_tokens)) r.repo_map_tokens = r.repo_tokens;
        if (!json_u64(body, "fingerprint", r.fingerprint)) {
            ++rejects_;
            return make_response(400, error_body("invalid_field", nullptr, 400));
        }
        if (!has_bos) {
            // KILL-1: an absent bos_stripped field is treated as unstripped (fail closed).
            r.bos_stripped = false;
        }
        // A cold mount whose repo map already covers the slab counts as warmed for the guard only.
        const MountStatus v = validate_mount(r);
        if (v == MountStatus::RejectColdUnstrippedBos || v == MountStatus::RejectUnstrippedBosWarm) {
            ++rejects_;
            return make_response(400, error_body(
                (v == MountStatus::RejectColdUnstrippedBos) ? "cold_unstripped_bos" : "unstripped_bos", "KILL-1", 400));
        }
        if (v != MountStatus::Ok) {
            ++rejects_;
            return make_response(400, error_body(std::string(mount_status_name(v)), nullptr, 400));
        }
        Hbm2PlanInput pin{};
        pin.repo_tokens = r.repo_tokens;
        const uint64_t tail_bytes = bytes_5l_cacheline(kPrivateTailTokensPerSlot) * kBatchB4;
        const MountResult m = registry_.mount(r, tail_bytes);
        if (m.status == MountStatus::RejectBudgetOom) {
            ++budget_rejects_; ++rejects_;
            return make_response(409, error_body("hbm2_budget_oom", "KILL-3", 409));
        }
        if (m.status != MountStatus::Ok) {
            ++rejects_;
            return make_response(400, error_body(std::string(mount_status_name(m.status)), nullptr, 400));
        }
        ++mounts_;
        const Hbm2Plan p = plan_hbm2(pin);
        std::string b = "{" + js_str("schema", kSchemaTag) + "," + js_str("status", "mounted");
        b += "," + js_u64("slab_id", static_cast<uint64_t>(m.slab_id)) + "," + js_bool("reused_shared", m.reused_shared);
        b += "," + js_u64("repo_tokens", r.repo_tokens) + "," + js_u64("slab_bytes", bytes_5l_cacheline(r.repo_tokens));
        b += "," + js_u64("cards", static_cast<uint64_t>(registry_.slab(m.slab_id)->cards.size()));
        b += "," + js_bool("zero_copy", m.reused_shared) + "," + js_bool("fits_pro7_arena", p.fits_alloc) + "}";
        return make_response(200, std::move(b));
    }

    std::optional<HttpResponse> handle_acquire(std::string_view body) {
        uint64_t id = 0u, slot = 0u;
        if (!json_u64(body, "slab_id", id) || !json_u64(body, "slot", slot)) return make_response(400, error_body("invalid_field", nullptr, 400));
        const SharedSlab* s = registry_.slab(static_cast<int32_t>(id));
        if (!s || !s->live) return make_response(404, error_body("unknown_slab", nullptr, 404));
        if (slot >= SharedSlab::kMaxSlots) return make_response(400, error_body("invalid_field", nullptr, 400));
        const bool ok = registry_.acquire(static_cast<int32_t>(id), static_cast<uint32_t>(slot));
        std::string b = "{" + js_str("schema", kSchemaTag) + "," + js_bool("acquired", ok) +
                        "," + js_u64("slab_id", id) + "," + js_u64("slot", slot) +
                        "," + js_u64("refcount", registry_.refcount(static_cast<int32_t>(id))) + "}";
        return make_response(200, std::move(b));
    }

    std::optional<HttpResponse> handle_release(std::string_view body) {
        uint64_t id = 0u, slot = 0u;
        bool all = false;
        if (!json_u64(body, "slab_id", id)) return make_response(400, error_body("invalid_field", nullptr, 400));
        const SharedSlab* s = registry_.slab(static_cast<int32_t>(id));
        if (!s || !s->live) return make_response(404, error_body("unknown_slab", nullptr, 404));
        (void)json_bool(body, "all_slots", all);
        bool freed = false;
        if (all) {
            for (uint32_t sl = 0u; sl < SharedSlab::kMaxSlots; ++sl) {
                if (registry_.slot_holds(static_cast<int32_t>(id), sl)) freed = registry_.release(static_cast<int32_t>(id), sl) || freed;
            }
        } else {
            if (!json_u64(body, "slot", slot) || slot >= SharedSlab::kMaxSlots) return make_response(400, error_body("invalid_field", nullptr, 400));
            if (!registry_.slot_holds(static_cast<int32_t>(id), static_cast<uint32_t>(slot))) {
                return make_response(400, error_body("slot_not_held", nullptr, 400));
            }
            freed = registry_.release(static_cast<int32_t>(id), static_cast<uint32_t>(slot));
        }
        std::string b = "{" + js_str("schema", kSchemaTag) + "," + js_bool("released", true) + "," + js_bool("freed", freed) +
                        "," + js_u64("slab_id", id) + "," + js_u64("refcount", registry_.refcount(static_cast<int32_t>(id))) + "}";
        return make_response(200, std::move(b));
    }

    std::optional<HttpResponse> handle_tombstone(std::string_view body) {
        uint64_t id = 0u, s = 0u, e = 0u;
        if (!json_u64(body, "slab_id", id)) return make_response(400, error_body("invalid_field", nullptr, 400));
        const SharedSlab* sl = registry_.slab(static_cast<int32_t>(id));
        if (!sl || !sl->live) return make_response(404, error_body("unknown_slab", nullptr, 404));
        if (!json_u64(body, "start_tok", s) || !json_u64(body, "end_tok", e)) return make_response(400, error_body("invalid_field", nullptr, 400));
        const TombstoneInsertResult r = registry_.tombstone(static_cast<int32_t>(id), static_cast<uint32_t>(s), static_cast<uint32_t>(e));
        if (!r.ok) return make_response(400, error_body(r.reject, nullptr, 400));
        ++tombstones_;
        if (r.compacted) ++compactions_;
        const SharedSlab* s2 = registry_.slab(static_cast<int32_t>(id));
        std::string b = "{" + js_str("schema", kSchemaTag) + "," + js_bool("ok", true) + "," + js_bool("merged", r.merged_with_existing) +
                        "," + js_bool("compacted", r.compacted) + std::string(",\"trigger\":\"") + r.compact_trigger + "\"" +
                        "," + js_u64("slab_id", id) + "," + js_u64("spans", s2->tomb.n_spans()) +
                        "," + js_u64("dead_tokens", s2->tomb.dead_tokens()) + ",\"dead_ratio\":" +
                        std::to_string(s2->tomb.dead_ratio()) + "," + js_u64("repo_tokens", s2->tomb.repo_tokens()) + "}";
        return make_response(200, std::move(b));
    }

    std::optional<HttpResponse> handle_compact(std::string_view body) {
        uint64_t id = 0u;
        if (!json_u64(body, "slab_id", id)) return make_response(400, error_body("invalid_field", nullptr, 400));
        const SharedSlab* s = registry_.slab(static_cast<int32_t>(id));
        if (!s || !s->live) return make_response(404, error_body("unknown_slab", nullptr, 404));
        const CompactionResult c = registry_.slab_mutable(static_cast<int32_t>(id))->tomb.compact("manual");
        if (c.triggered) ++compactions_;
        std::string b = "{" + js_str("schema", kSchemaTag) + "," + js_bool("triggered", c.triggered) +
                        "," + js_u64("slab_id", id) + "," + js_u64("dead_tokens_before", c.dead_tokens_before) +
                        "," + js_u64("tokens_before", c.tokens_before) + "," + js_u64("tokens_after", c.tokens_after) +
                        "," + js_u64("freed_bytes", c.freed_bytes) + "}";
        return make_response(200, std::move(b));
    }

    std::mutex mu_;
    std::atomic<bool> enabled_{false};
    uint64_t default_repo_tokens_ = kTokens2m;
    SharedSlabRegistry registry_{SharedSlabRegistry::default_budget_bytes()};
    uint64_t mounts_ = 0u, rejects_ = 0u, tombstones_ = 0u, compactions_ = 0u, budget_rejects_ = 0u;
};

} // namespace http
} // namespace hf::nemochonk::repo_kv_slab_5l
