#pragma once
// ============================================================================
// Wave-120 Track C - live HTTP wiring for the 5L Late-Mount Repo-KV Slab control plane
// (nemochonk_repo_kv_slab_5l_http.hpp). Framework-agnostic: megaslot-serve's
// NemoChonkHttpServer::run() adapts httplib::Request -> serve() -> httplib::Response, and the
// CPU test drives exactly this code path without httplib or a GPU.
//
// Gate: NEFON_PRO7_REPO_KV_SLAB_5L (default OFF, settings_registry.hpp). When OFF nothing is
// configured and every route answers the bridge's deterministic 200 {"enabled":false} body
// before the request body is looked at; summary_json() returns {"enabled":false} without
// touching the bridge (no mutex, no registry access).
//
// Routing contract (http_server.hpp:13281-style registration order is irrelevant):
//   * every method on the six known routes goes through the bridge, so a wrong method is the
//     bridge's own 405 (GET on /mount, POST on /status, PUT/DELETE/PATCH anywhere);
//   * any other path is NOT ours: serve() returns false and the caller's 404 applies;
//   * the request body is never parsed by megaslot-serve (the bridge owns its JSON).
// ============================================================================

#include "nemochonk_repo_kv_slab_5l_http.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace hf::nemochonk::repo_kv_slab_5l::http {

// The six routes, in the order megaslot-serve registers them. Index 0 is the only GET route.
inline constexpr std::string_view kRoutes[] = {"status", "mount", "acquire", "release", "tombstone", "compact"};
inline constexpr size_t kRouteCount = sizeof(kRoutes) / sizeof(kRoutes[0]);
static_assert(kRouteCount == 6u, "six 5L routes");
static_assert(kRoutes[0] == "status", "status must stay the first (GET) route");

// Every method the server forwards to the bridge (so 405 comes from the bridge, not httplib's 404).
inline constexpr std::string_view kMethods[] = {"GET", "POST", "PUT", "DELETE", "PATCH"};

inline std::string route_path(size_t i) { return std::string(kRoutePrefix) + std::string(kRoutes[i]); }

struct WiringConfig {
    bool     enabled             = false;
    uint64_t default_repo_tokens = kTokens2m;
};

// Resolved once at server start. `flag_env` = NEFON_PRO7_REPO_KV_SLAB_5L, `tokens_env` =
// NEFON_PRO7_REPO_KV_SLAB_5L_TOKENS (absent / 0 / unparsable => default 2M, same truth as the
// sidecar's resolve_sidecar_ctl()). Default OFF.
inline WiringConfig resolve_wiring(const char* flag_env, const char* tokens_env) noexcept {
    WiringConfig c{};
    if (!slab5l_env_enabled(flag_env)) return c;
    c.enabled = true;
    if (tokens_env && tokens_env[0] != '\0') {
        char* end = nullptr;
        const unsigned long long t = std::strtoull(tokens_env, &end, 10);
        if (end && end != tokens_env && t > 0ull) c.default_repo_tokens = static_cast<uint64_t>(t);
    }
    return c;
}

// Applies the gate to a bridge. OFF => the bridge is left untouched (no registry build, no lock).
inline void configure_bridge(RepoKvSlab5lHttpBridge& bridge, const WiringConfig& c) {
    if (!c.enabled) return;
    bridge.configure(true, c.default_repo_tokens);
}

// One bridge dispatch. Returns false for a foreign path (caller 404s); otherwise fills `out`.
inline bool serve(RepoKvSlab5lHttpBridge& bridge, std::string_view method, std::string_view path,
                  std::string_view body, HttpResponse& out) {
    HttpRequest req{};
    req.method = method;
    req.path = path;
    req.body = body;
    std::optional<HttpResponse> r = bridge.route_dispatch(req);
    if (!r) return false;
    out = std::move(*r);
    return true;
}

// Applies a bridge response to a framework response through two callbacks:
// set_status(int) and set_body(std::string body, const char* content_type).
template <class SetStatus, class SetBody>
inline bool serve_into(RepoKvSlab5lHttpBridge& bridge, std::string_view method, std::string_view path,
                       std::string_view body, SetStatus&& set_status, SetBody&& set_body) {
    HttpResponse out{};
    if (!serve(bridge, method, path, body, out)) return false;
    set_status(static_cast<int>(out.status));
    set_body(std::move(out.body), out.content_type);
    return true;
}

// Concise read-only summary for /health and /api/stats: {"enabled":false} when OFF (no bridge
// access at all), otherwise enabled + counters + the registry occupancy the status route reports.
inline std::string summary_json(RepoKvSlab5lHttpBridge& bridge, const WiringConfig& c) {
    if (!c.enabled || !bridge.enabled()) return "{" + js_bool("enabled", false) + "}";
    const RepoKvSlab5lHttpBridge::Summary s = bridge.summary();
    std::string b = "{" + js_bool("enabled", true) + "," + js_str("schema", kSchemaTag);
    b += "," + js_u64("default_repo_tokens", s.default_repo_tokens);
    b += "," + js_u64("live_slabs", s.live_slabs) + "," + js_u64("total_refs", s.total_refs);
    b += "," + js_u64("shared_bytes_in_use", s.shared_bytes_in_use) + "," + js_u64("overlay_bytes_in_use", s.overlay_bytes_in_use);
    b += "," + js_u64("mounts", s.mounts) + "," + js_u64("rejects", s.rejects) + "," + js_u64("budget_rejects", s.budget_rejects);
    b += "," + js_u64("tombstones", s.tombstones) + "," + js_u64("compactions", s.compactions) + "}";
    return b;
}

} // namespace hf::nemochonk::repo_kv_slab_5l::http
