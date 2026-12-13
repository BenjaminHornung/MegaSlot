#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <httplib.h>
#include <json.hpp>

#if defined(NEFON_HAS_CURL)
#include <curl/curl.h>
#endif

namespace hf {
namespace web_tools {

inline std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline std::string url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int h1 = hex_val(s[i + 1]);
            int h2 = hex_val(s[i + 2]);
            if (h1 >= 0 && h2 >= 0) {
                out.push_back(static_cast<char>((h1 << 4) | h2));
                i += 2;
                continue;
            }
        } else if (s[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(s[i]);
    }
    return out;
}

inline std::string url_encode(std::string_view s) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else if (c == ' ') {
            out.push_back('+');
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

// Basic SSRF guard: allow only public http:// and https:// URLs.
// Rejects non-HTTP schemes, embedded credentials, loopback, link-local, and RFC1918 private hosts.
inline bool is_safe_public_http_url(std::string_view url, std::string* reason = nullptr) {
    auto fail = [&](const char* msg) {
        if (reason) *reason = msg;
        return false;
    };
    if (url.empty() || url.size() > 4096) return fail("URL is empty or too long");
    for (unsigned char c : url) {
        if (c <= 0x1F || c == 0x7F || std::isspace(c)) return fail("URL contains whitespace or control characters");
    }
    size_t scheme_end = url.find("://");
    if (scheme_end == std::string_view::npos) return fail("Missing URL scheme (must start with http:// or https://)");
    std::string scheme = to_lower_ascii(url.substr(0, scheme_end));
    if (scheme != "http" && scheme != "https") return fail("Only http:// and https:// URLs are allowed");

    std::string_view rest = url.substr(scheme_end + 3);
    size_t auth_end = rest.find_first_of("/?#");
    std::string_view authority = (auth_end == std::string_view::npos) ? rest : rest.substr(0, auth_end);
    if (authority.empty()) return fail("Missing host in URL");
    if (authority.find('@') != std::string_view::npos) return fail("Credentials in URL are not allowed");

    std::string host;
    if (authority.front() == '[') {
        size_t rb = authority.find(']');
        if (rb == std::string_view::npos) return fail("Malformed IPv6 host");
        host = to_lower_ascii(authority.substr(1, rb - 1));
    } else {
        size_t colon = authority.rfind(':');
        host = to_lower_ascii(colon == std::string_view::npos ? authority : authority.substr(0, colon));
    }
    if (host.empty()) return fail("Empty host");

    if (host == "localhost" || host == "localhost.localdomain" ||
        host.ends_with(".localhost") || host.ends_with(".local") ||
        host == "::1" || host == "0:0:0:0:0:0:0:1" || host == "::" ||
        host.starts_with("fe80:") || host.starts_with("fc") || host.starts_with("fd")) {
        return fail("Access to loopback or local network hosts is blocked");
    }

    // Check IPv4 dotted quad for private/loopback/link-local ranges
    unsigned a = 0, b = 0, c = 0, d = 0;
    char extra = 0;
    if (std::sscanf(host.c_str(), "%u.%u.%u.%u%c", &a, &b, &c, &d, &extra) == 4 &&
        a <= 255 && b <= 255 && c <= 255 && d <= 255) {
        if (a == 0 || a == 10 || a == 127 ||
            (a == 169 && b == 254) ||
            (a == 172 && b >= 16 && b <= 31) ||
            (a == 192 && b == 168) ||
            (a == 100 && b >= 64 && b <= 127)) {
            return fail("Access to private, loopback, or link-local IP addresses is blocked");
        }
    }
    return true;
}

inline std::string decode_html_entities(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '&') {
            out.push_back(s[i]);
            continue;
        }
        size_t semi = s.find(';', i + 1);
        if (semi == std::string_view::npos || semi - i > 10) {
            out.push_back('&');
            continue;
        }
        std::string_view ent = s.substr(i + 1, semi - i - 1);
        if (ent == "amp") out.push_back('&');
        else if (ent == "lt") out.push_back('<');
        else if (ent == "gt") out.push_back('>');
        else if (ent == "quot") out.push_back('"');
        else if (ent == "apos" || ent == "#39" || ent == "#x27") out.push_back('\'');
        else if (ent == "nbsp") out.push_back(' ');
        else if (ent.size() >= 2 && ent[0] == '#') {
            unsigned long cp = 0;
            try {
                cp = (ent[1] == 'x' || ent[1] == 'X')
                    ? std::stoul(std::string(ent.substr(2)), nullptr, 16)
                    : std::stoul(std::string(ent.substr(1)), nullptr, 10);
            } catch (...) {
                cp = 0;
            }
            if (cp >= 32 && cp < 127) {
                out.push_back(static_cast<char>(cp));
            } else if (cp == 10 || cp == 13 || cp == 9) {
                out.push_back(' ');
            } else {
                out.append(s.substr(i, semi - i + 1));
            }
        } else {
            out.append(s.substr(i, semi - i + 1));
        }
        i = semi;
    }
    return out;
}

// Extract inner HTML of the first non-empty <tag ...>...</tag> block (handles nesting).
inline std::string_view extract_tag_inner(std::string_view html, const std::string& lower, std::string_view tag_name) {
    const std::string open_pat = "<" + std::string(tag_name);
    const std::string close_pat = "</" + std::string(tag_name);
    size_t pos = 0;
    while (pos < lower.size()) {
        size_t start = lower.find(open_pat, pos);
        if (start == std::string::npos) return {};
        size_t after_name = start + open_pat.size();
        if (after_name < lower.size() &&
            !std::isspace(static_cast<unsigned char>(lower[after_name])) &&
            lower[after_name] != '>' && lower[after_name] != '/') {
            pos = after_name;
            continue;
        }
        size_t gt = lower.find('>', after_name);
        if (gt == std::string::npos) return {};
        if (gt > start && lower[gt - 1] == '/') {
            pos = gt + 1;
            continue;
        }
        // Walk forward tracking nested occurrences of <tag_name> ... </tag_name>
        int depth = 1;
        size_t scan = gt + 1;
        while (scan < lower.size() && depth > 0) {
            size_t next_open = lower.find(open_pat, scan);
            size_t next_close = lower.find(close_pat, scan);
            if (next_close == std::string::npos) return html.substr(gt + 1);
            if (next_open != std::string::npos && next_open < next_close) {
                size_t an = next_open + open_pat.size();
                if (an < lower.size() && (std::isspace(static_cast<unsigned char>(lower[an])) || lower[an] == '>')) {
                    ++depth;
                }
                scan = an;
            } else {
                size_t cn = next_close + close_pat.size();
                if (cn < lower.size() && (std::isspace(static_cast<unsigned char>(lower[cn])) || lower[cn] == '>')) {
                    --depth;
                    if (depth == 0) {
                        return html.substr(gt + 1, next_close - (gt + 1));
                    }
                }
                scan = cn;
            }
        }
        return {};
    }
    return {};
}

// Convert HTML (or plain text) into compact readable text with script/style/nav boilerplate stripped.
// When a substantial <main> or <article> region exists, extracts it (with <title> prepended) so
// mega-menu navigation headers do not crowd out the actual page content.
inline std::string html_to_readable_text(std::string_view html, size_t max_chars = 12000) {
    auto render_fragment = [](std::string_view frag, size_t limit) -> std::string {
        std::string lower = to_lower_ascii(frag);
        std::string raw;
        raw.reserve(std::min(frag.size(), limit * 2 + 1024));

        auto is_block_tag = [](std::string_view tag) -> bool {
            return tag == "p" || tag == "/p" || tag == "div" || tag == "/div" ||
                   tag == "br" || tag == "br/" || tag == "li" || tag == "/li" ||
                   tag == "tr" || tag == "/tr" || tag == "section" || tag == "/section" ||
                   tag == "article" || tag == "/article" || tag == "pre" || tag == "/pre" ||
                   (tag.size() == 2 && tag[0] == 'h' && tag[1] >= '1' && tag[1] <= '6') ||
                   (tag.size() == 3 && tag[0] == '/' && tag[1] == 'h' && tag[2] >= '1' && tag[2] <= '6');
        };
        auto is_skip_tag = [](std::string_view tag) -> bool {
            return tag == "script" || tag == "style" || tag == "noscript" ||
                   tag == "svg" || tag == "template" || tag == "iframe" ||
                   tag == "nav" || tag == "footer" || tag == "head";
        };

        size_t i = 0;
        const size_t n = frag.size();
        while (i < n) {
            if (frag[i] == '<') {
                if (lower.compare(i, 4, "<!--") == 0) {
                    size_t end = lower.find("-->", i + 4);
                    i = (end == std::string::npos) ? n : (end + 3);
                    continue;
                }
                size_t gt = frag.find('>', i + 1);
                if (gt == std::string_view::npos) break;
                size_t ts = i + 1;
                while (ts < gt && std::isspace(static_cast<unsigned char>(frag[ts]))) ++ts;
                size_t te = ts;
                while (te < gt && !std::isspace(static_cast<unsigned char>(frag[te])) && frag[te] != '/') ++te;
                if (te < gt && frag[ts] == '/' && te == ts) {
                    ++te;
                    while (te < gt && !std::isspace(static_cast<unsigned char>(frag[te]))) ++te;
                }
                std::string tag = lower.substr(ts, te - ts);
                if (is_skip_tag(tag)) {
                    std::string close_tag = "</" + tag;
                    size_t close_pos = lower.find(close_tag, gt + 1);
                    if (close_pos == std::string::npos) {
                        i = gt + 1;
                        continue;
                    }
                    size_t close_gt = lower.find('>', close_pos + close_tag.size());
                    i = (close_gt == std::string::npos) ? n : (close_gt + 1);
                    continue;
                }
                if (is_block_tag(tag)) {
                    raw.push_back('\n');
                } else {
                    raw.push_back(' ');
                }
                i = gt + 1;
            } else {
                raw.push_back(frag[i]);
                ++i;
            }
        }

        std::string decoded = decode_html_entities(raw);
        std::string clean;
        clean.reserve(std::min(decoded.size(), limit + 64));
        bool last_space = true;
        int newline_run = 0;
        for (char c : decoded) {
            if (c == '\r') continue;
            if (c == '\n') {
                if (newline_run < 2 && !clean.empty()) {
                    clean.push_back('\n');
                    ++newline_run;
                }
                last_space = true;
            } else if (std::isspace(static_cast<unsigned char>(c))) {
                if (!last_space) {
                    clean.push_back(' ');
                    last_space = true;
                }
            } else {
                clean.push_back(c);
                last_space = false;
                newline_run = 0;
            }
            if (clean.size() >= limit) break;
        }
        while (!clean.empty() && std::isspace(static_cast<unsigned char>(clean.back()))) {
            clean.pop_back();
        }
        if (clean.size() >= limit) {
            clean += "\n... [truncated]";
        }
        return clean;
    };

    std::string lower_full = to_lower_ascii(html);
    std::string title;
    if (auto t_inner = extract_tag_inner(html, lower_full, "title"); !t_inner.empty()) {
        title = render_fragment(t_inner, 256);
    }

    // Prefer <main> or <article> when it contains meaningful content
    for (std::string_view landmark : {"main", "article"}) {
        auto inner = extract_tag_inner(html, lower_full, landmark);
        if (inner.size() >= 120) {
            std::string body_txt = render_fragment(inner, max_chars);
            if (body_txt.size() >= 80) {
                if (!title.empty() && body_txt.find(title) == std::string::npos) {
                    return "Title: " + title + "\n\n" + body_txt;
                }
                return body_txt;
            }
        }
    }

    std::string full_txt = render_fragment(html, max_chars);
    if (!title.empty() && full_txt.find(title) == std::string::npos && full_txt.size() + title.size() + 10 <= max_chars + 64) {
        return "Title: " + title + "\n\n" + full_txt;
    }
    return full_txt;
}

// Parse DuckDuckGo HTML lite search results into structured JSON array.
inline nlohmann::json parse_ddg_html_results(std::string_view html, int max_results = 5) {
    nlohmann::json results = nlohmann::json::array();
    if (max_results < 1) max_results = 1;
    if (max_results > 10) max_results = 10;

    size_t pos = 0;
    while (pos < html.size() && static_cast<int>(results.size()) < max_results) {
        size_t a_cls = html.find("class=\"result__a\"", pos);
        if (a_cls == std::string_view::npos) break;
        size_t tag_start = html.rfind('<', a_cls);
        size_t tag_end = html.find('>', a_cls);
        if (tag_start == std::string_view::npos || tag_end == std::string_view::npos) break;

        std::string_view a_tag = html.substr(tag_start, tag_end - tag_start + 1);
        std::string href;
        size_t hp = a_tag.find("href=\"");
        if (hp != std::string_view::npos) {
            size_t he = a_tag.find('"', hp + 6);
            if (he != std::string_view::npos) {
                href = decode_html_entities(a_tag.substr(hp + 6, he - (hp + 6)));
            }
        }
        // Unwrap DuckDuckGo redirect URL (`//duckduckgo.com/l/?uddg=...`)
        size_t uddg = href.find("uddg=");
        if (uddg != std::string::npos) {
            size_t amp = href.find('&', uddg + 5);
            std::string enc = (amp == std::string::npos) ? href.substr(uddg + 5) : href.substr(uddg + 5, amp - (uddg + 5));
            href = url_decode(enc);
        } else if (href.starts_with("//")) {
            href = "https:" + href;
        }

        size_t a_close = html.find("</a>", tag_end + 1);
        if (a_close == std::string_view::npos) break;
        std::string title = html_to_readable_text(html.substr(tag_end + 1, a_close - (tag_end + 1)), 300);

        // Look for matching snippet before next result__a
        size_t next_a = html.find("class=\"result__a\"", a_close + 4);
        size_t snip_cls = html.find("class=\"result__snippet\"", a_close + 4);
        std::string snippet;
        if (snip_cls != std::string_view::npos && (next_a == std::string_view::npos || snip_cls < next_a)) {
            size_t s_gt = html.find('>', snip_cls);
            if (s_gt != std::string_view::npos) {
                size_t s_end = html.find("</a>", s_gt + 1);
                size_t s_end_div = html.find("</div>", s_gt + 1);
                size_t close_s = std::min(s_end, s_end_div);
                if (close_s != std::string_view::npos && close_s > s_gt) {
                    snippet = html_to_readable_text(html.substr(s_gt + 1, close_s - (s_gt + 1)), 500);
                }
            }
        }

        if (!title.empty() && !href.empty()) {
            results.push_back({
                {"title", title},
                {"url", href},
                {"snippet", snippet}
            });
        }
        pos = a_close + 4;
    }
    return results;
}

struct HttpFetchResult {
    bool ok = false;
    long status_code = 0;
    std::string content_type;
    std::string final_url;
    std::string body;
    std::string error;
};

inline HttpFetchResult http_get_url(const std::string& url, size_t max_bytes = (2u << 20)) {
    HttpFetchResult out;
    std::string reason;
    if (!is_safe_public_http_url(url, &reason)) {
        out.error = reason;
        return out;
    }
#if defined(NEFON_HAS_CURL)
    struct CurlWriteCtx {
        std::string* dst;
        size_t limit;
    };
    auto write_cb = [](char* ptr, size_t size, size_t nmemb, void* userdata) -> size_t {
        auto* ctx = static_cast<CurlWriteCtx*>(userdata);
        const size_t total = size * nmemb;
        if (ctx->dst->size() >= ctx->limit) return 0; // abort cleanly when cap hit
        const size_t take = std::min(total, ctx->limit - ctx->dst->size());
        ctx->dst->append(ptr, take);
        return total;
    };

    CURL* curl = curl_easy_init();
    if (!curl) {
        out.error = "Failed to initialize libcurl";
        return out;
    }
    CurlWriteCtx wctx{&out.body, max_bytes};
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 8L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "Nefon-WebFetch/1.0 (+https://github.com/abbra/nefon)");
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
#if defined(CURLOPT_PROTOCOLS_STR)
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
#endif
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, +write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &wctx);

    CURLcode rc = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &out.status_code);
    char* ct = nullptr;
    if (curl_easy_getinfo(curl, CURLINFO_CONTENT_TYPE, &ct) == CURLE_OK && ct) {
        out.content_type = ct;
    }
    char* eff = nullptr;
    if (curl_easy_getinfo(curl, CURLINFO_EFFECTIVE_URL, &eff) == CURLE_OK && eff) {
        out.final_url = eff;
    } else {
        out.final_url = url;
    }
    curl_easy_cleanup(curl);

    if (rc != CURLE_OK && !(rc == CURLE_WRITE_ERROR && out.body.size() >= max_bytes)) {
        out.error = curl_easy_strerror(rc);
        return out;
    }
    if (!is_safe_public_http_url(out.final_url, &reason)) {
        out.body.clear();
        out.error = "Redirect blocked: " + reason;
        return out;
    }
    out.ok = (out.status_code >= 200 && out.status_code < 400);
    if (!out.ok && out.error.empty()) {
        out.error = "HTTP status " + std::to_string(out.status_code);
    }
    return out;
#else
    (void)max_bytes;
    out.error = "Server was built without libcurl support";
    return out;
#endif
}

// Mount POST /api/tools/web_fetch and POST /api/tools/web_search on the given server.
inline void register_web_tool_routes(httplib::Server& svr, bool web_search_enabled = true) {
    svr.Post("/api/tools/web_fetch", [](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content(nlohmann::json({{"ok", false}, {"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }
        const std::string url = body.value("url", "");
        size_t max_chars = 12000;
        if (body.contains("max_chars") && body["max_chars"].is_number_integer()) {
            int mc = body["max_chars"].get<int>();
            max_chars = static_cast<size_t>(std::clamp(mc, 500, 32000));
        }

        auto fetched = http_get_url(url);
        if (!fetched.ok) {
            res.set_content(nlohmann::json({
                {"ok", false},
                {"url", url},
                {"status", fetched.status_code},
                {"error", fetched.error}
            }).dump(), "application/json");
            return;
        }

        const std::string ct_low = to_lower_ascii(fetched.content_type);
        std::string text;
        if (ct_low.find("html") != std::string::npos || ct_low.find("xml") != std::string::npos) {
            text = html_to_readable_text(fetched.body, max_chars);
        } else {
            text = fetched.body.size() > max_chars
                ? (fetched.body.substr(0, max_chars) + "\n... [truncated]")
                : fetched.body;
        }

        res.set_content(nlohmann::json({
            {"ok", true},
            {"url", fetched.final_url},
            {"status", fetched.status_code},
            {"content_type", fetched.content_type},
            {"content", text}
        }).dump(), "application/json");
    });

    svr.Post("/api/tools/web_search", [web_search_enabled](const httplib::Request& req, httplib::Response& res) {
        if (!web_search_enabled) {
            res.status = 403;
            res.set_content(nlohmann::json({
                {"ok", false},
                {"error", "web_search is disabled by server configuration (--no-web-search)"}
            }).dump(), "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content(nlohmann::json({{"ok", false}, {"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }
        const std::string query = body.value("query", "");
        if (query.empty() || query.size() > 512) {
            res.status = 400;
            res.set_content(nlohmann::json({{"ok", false}, {"error", "Query must be 1..512 characters"}}).dump(), "application/json");
            return;
        }
        int max_results = 5;
        if (body.contains("max_results") && body["max_results"].is_number_integer()) {
            max_results = std::clamp(body["max_results"].get<int>(), 1, 10);
        }
        const std::string ddg_url = "https://html.duckduckgo.com/html/?q=" + url_encode(query);
        auto fetched = http_get_url(ddg_url, 512u << 10);
        if (!fetched.ok) {
            res.set_content(nlohmann::json({
                {"ok", false},
                {"query", query},
                {"error", fetched.error}
            }).dump(), "application/json");
            return;
        }
        auto results = parse_ddg_html_results(fetched.body, max_results);
        res.set_content(nlohmann::json({
            {"ok", true},
            {"query", query},
            {"results", results}
        }).dump(), "application/json");
    });
}

} // namespace web_tools
} // namespace hf
