#pragma once
// ============================================================================
// Wave-123 Track B - POST /api/repo_kv_slab_5l/ingest, the additive 7th route.
//
// Request : {"repo_id": <slab_id of /mount>, "repo_fingerprint": <fingerprint of /mount>,
//            "text": "..."} or {..., "tokens": [...]}. Both ids accept a JSON integer or a decimal string.
// Response: schema nemochonk.repo-kv-slab-5l-http/v1
//   200 ok | 200 {"enabled":false} when the flag is 0 | 400 bad request / KILL-1 / token count |
//   404 nothing mounted | 405 | 409 other repo, rows resident, concurrent ingest, slab replaced |
//   413 | 500 prefill failed | 503 sidecar or engine unavailable, cancelled
//
// The bridge mutex is NOT held while the prefill runs: /status, /health and /api/stats stay
// responsive. Releasing or remounting meanwhile changes the generation and aborts the stream.
// ============================================================================

#include "nemochonk_repo_kv_slab_5l_http.hpp"
#include "nemochonk_repo_kv_slab_5l_producer.hpp"
#include "json.hpp"

#include <charconv>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace hf::nemochonk::repo_kv_slab_5l::http {

inline constexpr std::string_view kIngestPath = "/api/repo_kv_slab_5l/ingest";
inline constexpr size_t kMaxIngestBodyBytes = 64u * 1024u * 1024u;

inline int ingest_http_status(IngestError e) noexcept {
    switch (e) {
        case IngestError::None:
        case IngestError::Disabled:           return 200;
        case IngestError::EmptyTokens:
        case IngestError::UnstrippedBos:
        case IngestError::ExceedsCapacity:
        case IngestError::TokenCountMismatch:
        case IngestError::InvalidToken:       return 400;
        case IngestError::NotMounted:         return 404;
        case IngestError::NotEmpty:
        case IngestError::GenerationMismatch: return 409;
        case IngestError::PrefillFailed:      return 500;
        default:                              return 503;
    }
}

inline HttpResponse ingest_response(const IngestResult& r) {
    const int status = ingest_http_status(r.error);
    char ms[32];
    std::snprintf(ms, sizeof(ms), "%.3f", r.ingest_ms);
    std::string b = "{" + js_str("schema", kSchemaTag) + "," + js_bool("ok", r.ok());
    if (!r.ok()) {
        b += "," + js_str("error", ingest_error_name(r.error)) + "," + js_u64("status", static_cast<uint64_t>(status));
        b += ",\"failed_layer\":" + std::to_string(r.failed_layer) + ",\"failed_row\":" + std::to_string(r.failed_row);
    }
    b += "," + js_u64("rows_ingested", r.rows_ingested) + "," + js_u64("generation", r.generation);
    b += "," + js_u64("valid_layers_mask", r.valid_layers_mask) + "," + js_u64("query_layers_mask", r.query_layers_mask);
    b += "," + js_u64("append_rpcs", r.append_rpcs) + ",\"ingest_ms\":" + ms + "}";
    return make_response(status, std::move(b));
}

inline bool ingest_id(const nlohmann::json& body, const char* key, uint64_t& out) {
    const auto it = body.find(key);
    if (it == body.end()) return false;
    if (it->is_number_unsigned()) {
        out = it->get<uint64_t>();
        return true;
    }
    if (!it->is_string()) return false;
    const auto& s = it->get_ref<const std::string&>();
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return !s.empty() && r.ec == std::errc() && r.ptr == s.data() + s.size();
}

// encode(std::string_view) -> std::vector<int64_t>, called with add_bos = false by contract.
// run(const RepoSlab5LMeta&, std::span<const int32_t>) -> IngestResult, owns engine serialization.
template <class Encode, class Run>
HttpResponse serve_ingest(RepoKvSlab5lHttpBridge& bridge, std::string_view method, std::string_view raw,
                          int64_t bos_token_id, int64_t vocab_size, Encode&& encode, Run&& run) {
    if (!bridge.enabled())
        return make_response(200, "{" + js_str("schema", kSchemaTag) + "," + js_bool("enabled", false) + "}");
    if (method != "POST") return make_response(405, error_body("method_not_allowed", nullptr, 405));
    if (!bridge.sidecar_capable()) return make_response(503, error_body("repo_slab_5l_unavailable", nullptr, 503));
    if (raw.size() > kMaxIngestBodyBytes) return make_response(413, error_body("body_too_large", nullptr, 413));

    const auto invalid = [] { return make_response(400, error_body("invalid_field", nullptr, 400)); };
    const auto body = nlohmann::json::parse(raw, nullptr, /*allow_exceptions=*/false);
    uint64_t id = 0u, fingerprint = 0u;
    if (!body.is_object() || !ingest_id(body, "repo_id", id) ||
        !ingest_id(body, "repo_fingerprint", fingerprint) ||
        body.contains("text") == body.contains("tokens")) return invalid();

    std::vector<int32_t> tokens;
    const auto push = [&](int64_t t) {
        if (t < 0 || t > std::numeric_limits<int32_t>::max()) return false;
        tokens.push_back(static_cast<int32_t>(t));
        return true;
    };
    if (body.contains("text")) {
        if (!body["text"].is_string()) return invalid();
        for (const int64_t t : encode(std::string_view(body["text"].get_ref<const std::string&>())))
            if (!push(t)) return invalid();
    } else {
        if (!body["tokens"].is_array()) return invalid();
        tokens.reserve(body["tokens"].size());
        for (const auto& t : body["tokens"])
            if (!t.is_number_unsigned() || t.get<uint64_t>() > uint64_t{INT32_MAX} ||
                !push(t.get<int64_t>())) return invalid();
    }
    // KILL-1 is reported before any mount state, as on /mount.
    if (!tokens.empty() && tokens[0] == bos_token_id)
        return make_response(400, error_body("unstripped_bos", "KILL-1", 400));

    RepoSlab5LMeta meta{};
    if (auto refused = bridge.begin_ingest(id, fingerprint, meta)) return std::move(*refused);
    struct End {
        RepoKvSlab5lHttpBridge& b;
        ~End() { b.end_ingest(); }
    } end{bridge};

    IngestResult r;
    r.generation = meta.generation;
    r.error = validate_ingest(meta, tokens, bos_token_id, vocab_size);
    if (r.error == IngestError::TokenCountMismatch || r.error == IngestError::ExceedsCapacity) {
        // Tell a "text" caller which repo_tokens to mount.
        return make_response(400, "{" + js_str("schema", kSchemaTag) + "," + js_bool("ok", false) + "," +
            js_str("error", ingest_error_name(r.error)) + "," + js_u64("status", 400u) + "," +
            js_u64("tokens", tokens.size()) + "," + js_u64("mounted_tokens", meta.num_tokens) + "}");
    }
    if (r.ok()) {
        try {
            r = run(meta, std::span<const int32_t>(tokens));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[nemochonk] repo_kv_slab_5l ingest failed: %s\n", e.what());
            r.error = IngestError::PrefillFailed;
        }
    }
    return ingest_response(r);
}

} // namespace hf::nemochonk::repo_kv_slab_5l::http
