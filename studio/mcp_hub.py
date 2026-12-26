"""Generic Web-Search & Streamable-HTTP MCP Hub for MegaSlot Studio Chat (Stage M4).

Pure Python 3 standard library — zero pip dependencies, zero hardcoded keys.
Features:
  - Fixed canonical tool schemas (web_search, web_fetch) so switching providers
    never breaks KV prefix caches.
  - Pluggable providers:
      * builtin (DuckDuckGo HTML/Lite + SSRF-safe fetch, zero API key!)
      * tinyfish (Streamable HTTP MCP https://agent.tinyfish.ai/mcp, STRICT
        allowlist: ONLY 'search' and 'fetch_content' — paid tools hard-blocked!)
      * searxng, brave, tavily, custom Streamable HTTP MCP
  - Strict SSRF guard (IPv4 + IPv6 private/loopback/link-local/CGNAT/multicast
    blocked on initial URL and every redirect).
  - Safe verified image proxy helper (magic-byte check, 5 MiB cap, <=2x2
    anti-tracker pixel block, Cookie/Referer stripped).
"""

from __future__ import annotations

import hashlib
import html
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import tempfile
import threading
import time
import urllib.parse
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from studio.attachments import _extract_pdf, detect_image_mime_and_size
from studio.recall import CANONICAL_RECALL_TOOLS  # noqa: F401 (re-export canonical fixed schemas)

DEFAULT_CONFIG_PATH = Path.home() / ".megaslot" / "mcp_config.json"
TINYFISH_DEFAULT_URL = "https://agent.tinyfish.ai/mcp"
TINYFISH_ALLOWED_TOOLS = frozenset({"search", "fetch_content"})
MCP_PROTOCOL_VERSION = "2026-07-28"

VALID_WEB_MODES = ("off", "auto", "tinyfish", "ddg")
MAX_TOOL_CALLS_PER_TURN = 6
EFFORT_MAX_TOOL_CALLS: Dict[str, Optional[int]] = {
    "none": 0,
    "low": 6,
    "high": 12,
    "max": 18,
    "persist": None,  # Unlimited tool calls (bounded by loop guard, dedup & max_runtime_s)
}
TOOL_TIMEOUT_SEC = 45.0
MAX_TOOL_RESULT_CHARS = 4_000
MAX_TOTAL_TOOL_CHARS_PER_TURN = 24_000
MAX_TOOL_RESULT_BYTES_PERSIST = 32_768
PERSIST_REPEAT_ERROR_NOTICE_THRESHOLD = 3


def cap_tool_result_bytes(text: str, max_bytes: int = MAX_TOOL_RESULT_BYTES_PERSIST) -> str:
    """Cap a single tool result to at most `max_bytes` UTF-8 bytes (32 KB default in PERSIST v3)."""
    s = str(text or "")
    limit = max(256, int(max_bytes or MAX_TOOL_RESULT_BYTES_PERSIST))
    raw = s.encode("utf-8", errors="replace")
    if len(raw) <= limit:
        return s
    suffix = "\n...[truncated at 32 KB tool-result limit]"
    suffix_b = suffix.encode("utf-8")
    keep = max(0, limit - len(suffix_b))
    trimmed = raw[:keep].decode("utf-8", errors="ignore")
    # If original was JSON object, preserve valid JSON envelope when possible.
    if s.lstrip().startswith("{"):
        env = json.dumps(
            {
                "truncated": True,
                "max_bytes": limit,
                "preview": trimmed[: max(0, keep - 96)],
            },
            ensure_ascii=False,
        )
        if len(env.encode("utf-8")) <= limit:
            return env
    return trimmed + suffix


def append_tool_time_field(
    content: str,
    *,
    elapsed_s: float,
    remaining_s: Optional[float] = None,
) -> str:
    """Attach a timing field to the *new* tool result (append-only, never mutates prior messages)."""
    time_obj: Dict[str, Any] = {"elapsed_s": round(max(0.0, float(elapsed_s)), 1)}
    if remaining_s is not None:
        time_obj["remaining_s"] = round(max(0.0, float(remaining_s)), 1)
    s = str(content or "")
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict) and "_turn_time" not in parsed:
            parsed["_turn_time"] = time_obj
            return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        pass
    rem_txt = f", remaining={time_obj['remaining_s']}s" if "remaining_s" in time_obj else ""
    return f"{s}\n[turn_time: elapsed={time_obj['elapsed_s']}s{rem_txt}]"


def format_repeated_error_notice(tool_name: str, error_text: str, repeat_count: int) -> Optional[str]:
    """In PERSIST v3, 3+ identical tool errors add a concise hint instead of stopping the turn."""
    if int(repeat_count) < PERSIST_REPEAT_ERROR_NOTICE_THRESHOLD:
        return None
    short_err = str(error_text or "error").strip()[:160]
    return (
        f"[Tool hint: '{tool_name}' returned the same error {int(repeat_count)} times "
        f"({short_err}). Adjust arguments or try a different approach.]"
    )


def resolve_tool_budget_for_effort(
    effort_used: str,
    *,
    include_corpus: bool = False,
    ctx_max: int = 0,
) -> Tuple[Optional[int], int]:
    """Return `(max_tool_calls, max_total_tool_chars)` for the active effort mode.

    - `none`:    0 tool calls (tools disabled via tool_choice='none')
    - `low`:     6 tool calls (24K chars; 48K with corpus)
    - `high`:   12 tool calls (48K chars; 64K with corpus)
    - `max`:    18 tool calls (72K chars; 96K with corpus)
    - `persist`: unlimited tool calls (`None`), generous context-scaled char ceiling
    """
    key = str(effort_used or "high").strip().lower()
    if key == "none":
        return 0, 0
    if key == "low":
        return 6, 48_000 if include_corpus else 24_000
    if key == "high":
        return 12, 64_000 if include_corpus else 48_000
    if key == "max":
        return 18, 96_000 if include_corpus else 72_000
    if key == "persist":
        # Generous safety ceiling tied to engine context (~25% of ctx in chars, >= 256K chars)
        # so multi-step deep research never hits an artificial 24K wall while staying safe in VRAM/ctx.
        ctx_ceiling = max(256_000, min(1_000_000, int(ctx_max or 0)))
        return None, ctx_ceiling
    return MAX_TOOL_CALLS_PER_TURN, (48_000 if include_corpus else MAX_TOTAL_TOOL_CHARS_PER_TURN)
MAX_REDIRECTS = 5
MAX_IMAGE_PROXY_BYTES = 5 * 1024 * 1024
MAX_IMAGE_MEGAPIXELS = 40_000_000
MIN_SEARCH_STRIP_IMAGE_DIM = 160
MAX_IMAGE_CACHE_BYTES = 200 * 1024 * 1024
_STUDIO_USER_AGENT = "MegaSlotStudio/0.1 (+https://github.com/BenjaminHornung/MegaSlot; local-desktop-client)"
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")

_SUSPICIOUS_QUERY_KEYS = frozenset(
    {"token", "key", "api_key", "apikey", "secret", "auth", "cookie", "session", "data", "b64", "exfil", "leak"}
)

# Canonical FIXED tool schemas — NEVER mutate when switching providers (0 ms KV cache break!).
WEB_SEARCH_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the public web and return concise ranked results (title, URL, snippet).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (1-10, default 5).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}

WEB_FETCH_SCHEMA_V1: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_fetch",
        "description": "Fetch a public HTTP(S) web page and extract clean readable text.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL to fetch."},
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to return (default and cap 4000).",
                    "default": 4000,
                },
            },
            "required": ["url"],
        },
    },
}

WEB_FETCH_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_fetch",
        "description": (
            "Fetch a public HTTP(S) web page or PDF and extract clean readable text. "
            "Pages are cached in memory: use `offset` or `find` to read further slices of long pages/PDFs "
            "without re-downloading."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL to fetch."},
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to return (default and cap 4000).",
                    "default": 4000,
                },
                "offset": {
                    "type": "integer",
                    "description": "Optional 0-based character offset into the cached full page text (default 0).",
                    "default": 0,
                },
                "find": {
                    "type": "string",
                    "description": "Optional case-insensitive keyword/phrase to jump straight to matching text in the page.",
                },
            },
            "required": ["url"],
        },
    },
}

CANONICAL_WEB_TOOLS_V1: List[Dict[str, Any]] = [WEB_SEARCH_SCHEMA, WEB_FETCH_SCHEMA_V1]
CANONICAL_WEB_TOOLS: List[Dict[str, Any]] = [WEB_SEARCH_SCHEMA, WEB_FETCH_SCHEMA]
MAX_WEB_PAGE_CACHE_ENTRIES = 32
MAX_WEB_PAGE_CACHE_CHARS = 500_000
MAX_WEB_PDF_BYTES = 15 * 1024 * 1024


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return True
    return False


def validate_public_url(
    url: str,
    resolver: Optional[Callable[..., List[Any]]] = None,
) -> Tuple[urllib.parse.SplitResult, List[str]]:
    """Strictly validate that URL is public HTTP(S) with zero private/loopback/link-local IPs."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("URL is empty")
    parsed = urllib.parse.urlsplit(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Blocked URL scheme: {scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("Blocked URL containing embedded credentials")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing hostname")

    # Fast-reject literal IPs before DNS lookup.
    try:
        lit_ip = ipaddress.ip_address(host)
        if _is_forbidden_ip(lit_ip):
            raise ValueError(f"Blocked non-public IP address: {host}")
        return parsed, [str(lit_ip)]
    except ValueError as exc:
        if "Blocked non-public" in str(exc):
            raise

    port = parsed.port or (443 if scheme == "https" else 80)
    getaddr = resolver or socket.getaddrinfo
    try:
        infos = getaddr(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"DNS lookup failed for {host}: {exc}") from exc
    if not infos:
        raise ValueError(f"DNS returned no addresses for {host}")

    resolved_ips: List[str] = []
    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if _is_forbidden_ip(ip_obj):
            raise ValueError(f"SSRF guard blocked non-public IP {ip_str} for host {host}")
        if ip_str not in resolved_ips:
            resolved_ips.append(ip_str)
    return parsed, resolved_ips


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower().strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def validate_tinyfish_url(url: str) -> str:
    """Strictly pin TinyFish MCP URL to https://agent.tinyfish.ai/..."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("TinyFish URL is empty")
    parsed = urllib.parse.urlsplit(raw)
    if (parsed.scheme or "").lower() != "https":
        raise ValueError("TinyFish URL must use https://")
    if parsed.username or parsed.password:
        raise ValueError("TinyFish URL cannot include embedded credentials")
    host = (parsed.hostname or "").lower()
    if host != "agent.tinyfish.ai":
        raise ValueError(f"TinyFish URL host must be agent.tinyfish.ai (got {host!r})")
    if parsed.port not in (None, 443):
        raise ValueError(f"TinyFish URL port must be 443 (got {parsed.port})")
    return raw


def _connect_pinned_socket(
    pinned_ip: str,
    port: int,
    timeout: float,
    source_address: Optional[Tuple[str, int]] = None,
) -> socket.socket:
    ip_obj = ipaddress.ip_address(pinned_ip)
    family = socket.AF_INET6 if isinstance(ip_obj, ipaddress.IPv6Address) else socket.AF_INET
    addr = (str(ip_obj), int(port), 0, 0) if family == socket.AF_INET6 else (str(ip_obj), int(port))
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        if source_address is not None:
            sock.bind(source_address)
        sock.connect(addr)
        return sock
    except Exception:
        sock.close()
        raise


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection connecting strictly to a pre-validated IP while keeping Host header."""

    def __init__(self, host: str, port: int, pinned_ip: str, timeout: float = 20.0) -> None:
        self._pinned_ip = pinned_ip
        super().__init__(host, port=port, timeout=timeout)

    def connect(self) -> None:
        self.sock = _connect_pinned_socket(
            self._pinned_ip,
            int(self.port),
            self.timeout if self.timeout is not None else 20.0,
            source_address=self.source_address,
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection connecting to a pre-validated IP while preserving SNI + cert verification."""

    def __init__(
        self,
        host: str,
        port: int,
        pinned_ip: str,
        timeout: float = 20.0,
        context: Optional[ssl.SSLContext] = None,
    ) -> None:
        self._pinned_ip = pinned_ip
        super().__init__(host, port=port, timeout=timeout, context=context)

    def connect(self) -> None:
        raw_sock = _connect_pinned_socket(
            self._pinned_ip,
            int(self.port),
            self.timeout if self.timeout is not None else 20.0,
            source_address=self.source_address,
        )
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            raw_sock.close()
            raise


def _check_image_query_exfil(parsed: urllib.parse.SplitResult, user_clicked: bool) -> None:
    if not user_clicked and parsed.query:
        if len(parsed.query) > 64:
            raise ValueError("Blocked remote image URL with long query string (>64 chars)")
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        for key in qs:
            if key.lower() in _SUSPICIOUS_QUERY_KEYS:
                raise ValueError(f"Blocked remote image URL with suspicious query param: {key}")


def _http_request(
    parsed: urllib.parse.SplitResult,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 20.0,
    max_bytes: int = 2 * 1024 * 1024,
    pinned_ip: Optional[str] = None,
    deadline: Optional[float] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    scheme = parsed.scheme.lower()
    host = parsed.hostname or ""
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    eff_timeout = float(timeout)
    if deadline is not None:
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            raise TimeoutError("Total request deadline exceeded")
        eff_timeout = min(eff_timeout, rem)

    hdrs = {
        "User-Agent": _STUDIO_USER_AGENT,
        "Accept-Encoding": "identity",
    }
    if headers:
        hdrs.update(headers)
    if body is not None:
        hdrs.setdefault("Content-Length", str(len(body)))

    if scheme == "https":
        ctx = ssl.create_default_context()
        if pinned_ip:
            conn: http.client.HTTPConnection = _PinnedHTTPSConnection(
                host, port, pinned_ip=pinned_ip, timeout=eff_timeout, context=ctx
            )
        else:
            conn = http.client.HTTPSConnection(host, port, timeout=eff_timeout, context=ctx)
    else:
        if pinned_ip:
            conn = _PinnedHTTPConnection(host, port, pinned_ip=pinned_ip, timeout=eff_timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=eff_timeout)
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        chunks: List[bytes] = []
        total = 0
        while True:
            if deadline is not None:
                rem_loop = deadline - time.monotonic()
                if rem_loop <= 0.0:
                    raise TimeoutError("Total request deadline exceeded")
                if conn.sock is not None:
                    try:
                        conn.sock.settimeout(min(eff_timeout, rem_loop))
                    except OSError:
                        pass
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Response exceeded {max_bytes} byte limit")
            chunks.append(chunk)
        return resp.status, resp_headers, b"".join(chunks)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def ssrf_safe_fetch(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 20.0,
    max_bytes: int = 2 * 1024 * 1024,
    max_redirects: int = MAX_REDIRECTS,
    resolver: Optional[Callable[..., List[Any]]] = None,
    hop_validator: Optional[Callable[[urllib.parse.SplitResult], None]] = None,
    deadline: Optional[float] = None,
) -> Tuple[str, int, Dict[str, str], bytes]:
    """Fetch a public HTTP(S) URL with DNS-pinned IP connections on every redirect hop."""
    cur_url = url
    cur_method = method
    cur_body = body
    eff_deadline = deadline if deadline is not None else (time.monotonic() + float(timeout))
    for _ in range(max_redirects + 1):
        parsed, resolved_ips = validate_public_url(cur_url, resolver=resolver)
        if hop_validator is not None:
            hop_validator(parsed)
        # Strip Cookie, Referer, and Authorization on outbound hops to prevent session leaks.
        safe_hdrs = {
            k: v
            for k, v in (headers or {}).items()
            if k.lower() not in ("cookie", "referer", "authorization")
        }
        status, resp_hdrs, data = _http_request(
            parsed,
            method=cur_method,
            headers=safe_hdrs,
            body=cur_body,
            timeout=timeout,
            max_bytes=max_bytes,
            pinned_ip=resolved_ips[0],
            deadline=eff_deadline,
        )
        if status in (301, 302, 303, 307, 308):
            loc = resp_hdrs.get("location")
            if not loc:
                return cur_url, status, resp_hdrs, data
            cur_url = urllib.parse.urljoin(cur_url, loc)
            if status == 303:
                cur_method = "GET"
                cur_body = None
            continue
        return cur_url, status, resp_hdrs, data
    raise ValueError(f"Exceeded max redirects ({max_redirects})")


class _HtmlTextExtractor(HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "head", "iframe", "template"})
    _BLOCK_TAGS = frozenset({"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self.parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def html_to_clean_text(raw_html: str, max_chars: int = MAX_TOOL_RESULT_CHARS) -> str:
    parser = _HtmlTextExtractor()
    parser.feed(raw_html or "")
    parser.close()
    text = parser.get_text()
    cap = max(100, min(int(max_chars or MAX_TOOL_RESULT_CHARS), MAX_TOOL_RESULT_CHARS))
    if len(text) > cap:
        return text[:cap] + "\n[... truncated ...]"
    return text


def _unwrap_ddg_url(href: str) -> str:
    href = html.unescape(href or "").strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlsplit(href)
    if "duckduckgo.com" in (parsed.hostname or "") and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        target = qs.get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return href


def _parse_ddg_html(raw_html: str, max_results: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    # Match result links + optional snippets from html.duckduckgo.com
    link_re = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.I | re.S,
    )
    snip_re = re.compile(
        r'<(?:a|div)[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div)>',
        re.I | re.S,
    )
    links = list(link_re.finditer(raw_html))
    snips = [html_to_clean_text(m.group(1), 400) for m in snip_re.finditer(raw_html)]
    for idx, m in enumerate(links):
        if len(results) >= max_results:
            break
        url = _unwrap_ddg_url(m.group(1))
        if not url.startswith(("http://", "https://")):
            continue
        title = html_to_clean_text(m.group(2), 200)
        snippet = snips[idx] if idx < len(snips) else ""
        results.append({"title": title, "url": url, "snippet": snippet})
    return results


def _parse_sse_jsonrpc(raw_text: str) -> Optional[Dict[str, Any]]:
    last_obj: Optional[Dict[str, Any]] = None
    for frame in raw_text.replace("\r\n", "\n").split("\n\n"):
        data_lines: List[str] = []
        for line in frame.split("\n"):
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if not data_lines:
            continue
        joined = "\n".join(data_lines)
        if joined == "[DONE]":
            continue
        try:
            obj = json.loads(joined)
            if isinstance(obj, dict):
                last_obj = obj
                if "result" in obj or "error" in obj:
                    return obj
        except json.JSONDecodeError:
            continue
    return last_obj


class StreamableMcpClient:
    """Minimal Streamable HTTP JSON-RPC 2.0 MCP client with strict tool allowlist."""

    def __init__(
        self,
        url: str,
        api_key: str,
        allowed_tools: frozenset[str],
        timeout: float = TOOL_TIMEOUT_SEC,
        allow_localhost: bool = False,
        resolver: Optional[Callable[..., List[Any]]] = None,
    ) -> None:
        self.url = url.strip()
        self.api_key = (api_key or "").strip()
        self.allowed_tools = allowed_tools
        self.timeout = float(timeout)
        self.allow_localhost = bool(allow_localhost)
        self._resolver = resolver
        self._session_id: Optional[str] = None
        self._req_id = 0
        self._lock = threading.Lock()

    def _next_id(self) -> int:
        with self._lock:
            self._req_id += 1
            return self._req_id

    def _post_rpc(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, str], Optional[Dict[str, Any]]]:
        parsed = urllib.parse.urlsplit(self.url)
        scheme = (parsed.scheme or "").lower()
        host = parsed.hostname or ""
        if scheme not in ("http", "https") or not host:
            raise ValueError(f"Invalid MCP endpoint URL: {self.url!r}")
        pinned_ip: Optional[str] = None
        if self.allow_localhost and _is_loopback_host(host):
            parsed = parsed
        else:
            if scheme != "https":
                raise ValueError(f"Remote MCP endpoint must use HTTPS: {self.url!r}")
            parsed, resolved_ips = validate_public_url(self.url, resolver=self._resolver)
            pinned_ip = resolved_ips[0]

        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        body = json.dumps(payload).encode("utf-8")
        status, resp_hdrs, data = _http_request(
            parsed,
            method="POST",
            headers=headers,
            body=body,
            timeout=self.timeout,
            pinned_ip=pinned_ip,
        )
        sid = resp_hdrs.get("mcp-session-id")
        if sid:
            self._session_id = sid
        text = data.decode("utf-8", errors="replace").strip()
        ctype = (resp_hdrs.get("content-type") or "").lower()
        parsed_rpc: Optional[Dict[str, Any]] = None
        if "text/event-stream" in ctype:
            parsed_rpc = _parse_sse_jsonrpc(text)
        elif text:
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    parsed_rpc = obj
            except json.JSONDecodeError:
                parsed_rpc = _parse_sse_jsonrpc(text)
        return status, resp_hdrs, parsed_rpc

    def _initialize(self) -> None:
        init_payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "megaslot-studio", "version": "0.1.0-m4"},
            },
        }
        status, _, rpc = self._post_rpc(init_payload)
        if status >= 400:
            raise RuntimeError(f"MCP initialize HTTP {status}")
        if isinstance(rpc, dict) and "error" in rpc:
            raise RuntimeError(f"MCP initialize error: {rpc['error']}")
        try:
            self._post_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except Exception:
            pass

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        # HARD ALLOWLIST CHECK — paid/destructive tools are permanently blocked!
        if tool_name not in self.allowed_tools:
            raise PermissionError(f"Tool '{tool_name}' is hard-blocked by MegaSlot MCP allowlist")

        rpc_req = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        status, _, rpc = self._post_rpc(rpc_req)

        # Fallback: stateful MCP session handshake if stateless call asks for session init.
        needs_init = status in (400, 404) or (
            isinstance(rpc, dict)
            and "error" in rpc
            and re.search(r"session|init", json.dumps(rpc["error"]), re.I) is not None
        )
        if needs_init and not self._session_id:
            self._initialize()
            rpc_req["id"] = self._next_id()
            status, _, rpc = self._post_rpc(rpc_req)

        if status < 200 or status >= 300:
            raise RuntimeError(f"MCP HTTP {status} calling {tool_name}")
        if not isinstance(rpc, dict):
            raise RuntimeError(f"Invalid MCP response calling {tool_name}")
        if "error" in rpc:
            raise RuntimeError(f"MCP error calling {tool_name}: {rpc['error']}")
        result = rpc.get("result")
        if not isinstance(result, dict):
            return {"raw": str(result)}
        return result


def _extract_mcp_result_text(result: Dict[str, Any]) -> str:
    content = result.get("content")
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts).strip()
    if "structuredContent" in result:
        return json.dumps(result["structuredContent"], ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)


def _cap_result_text(text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[... truncated ...]"


class _WebPageCache:
    """Bounded in-memory LRU cache for full extracted web page / PDF text (`offset`/`find`)."""

    def __init__(self, max_entries: int = MAX_WEB_PAGE_CACHE_ENTRIES) -> None:
        self._max_entries = max(4, int(max_entries))
        self._lock = threading.Lock()
        self._store: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._order: List[Tuple[str, str]] = []

    def get(self, provider: str, url: str) -> Optional[Dict[str, Any]]:
        key = (provider, url.strip())
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                if key in self._order:
                    self._order.remove(key)
                self._order.append(key)
            return val

    def put(self, provider: str, url: str, entry: Dict[str, Any]) -> None:
        key = (provider, url.strip())
        with self._lock:
            self._store[key] = entry
            if key in self._order:
                self._order.remove(key)
            self._order.append(key)
            while len(self._order) > self._max_entries:
                old = self._order.pop(0)
                self._store.pop(old, None)


def _slice_page_text(
    full_text: str,
    *,
    offset: int = 0,
    find: str = "",
    max_chars: int = MAX_TOOL_RESULT_CHARS,
) -> Dict[str, Any]:
    """Slice a cached web page / PDF cleanly by `offset` or case-insensitive `find`."""
    total = len(full_text)
    cap = max(100, min(MAX_TOOL_RESULT_CHARS - 260, int(max_chars or MAX_TOOL_RESULT_CHARS)))
    start = max(0, min(total, int(offset or 0)))
    needle = str(find or "").strip()
    match_offset: Optional[int] = None

    if needle:
        idx = full_text.lower().find(needle.lower(), start)
        if idx == -1 and start > 0:
            idx = full_text.lower().find(needle.lower(), 0)
        if idx >= 0:
            match_offset = idx
            start = max(0, idx - 320)
        else:
            return {
                "text": "",
                "offset": start,
                "total_chars": total,
                "has_more": start < total,
                "next_offset": start,
                "find": needle,
                "found": False,
            }

    end = min(total, start + cap)
    chunk = full_text[start:end]
    out: Dict[str, Any] = {
        "text": chunk,
        "offset": start,
        "total_chars": total,
        "has_more": end < total,
        "next_offset": end,
    }
    if needle:
        out["find"] = needle
        out["found"] = True
        out["match_offset"] = match_offset
    return out


def fetch_safe_image(
    url: str,
    max_bytes: int = MAX_IMAGE_PROXY_BYTES,
    user_clicked: bool = False,
    timeout: float = 15.0,
    resolver: Optional[Callable[..., List[Any]]] = None,
    *,
    skip_query_exfil: bool = False,
    min_dim: int = 0,
) -> Tuple[str, bytes, int, int]:
    """Safely fetch and verify an external image (DNS-pinned SSRF, decompression-bomb & anti-tracker)."""
    def _hop_guard(hop_parsed: urllib.parse.SplitResult) -> None:
        if not skip_query_exfil:
            _check_image_query_exfil(hop_parsed, user_clicked=user_clicked)

    parsed, _ = validate_public_url(url, resolver=resolver)
    _hop_guard(parsed)

    final_url, status, _, data = ssrf_safe_fetch(
        url,
        method="GET",
        headers={"Accept": "image/png,image/jpeg,image/webp,image/gif,*/*;q=0.1"},
        timeout=timeout,
        max_bytes=max_bytes,
        resolver=resolver,
        hop_validator=_hop_guard,
        deadline=time.monotonic() + float(timeout),
    )
    if status < 200 or status >= 300:
        raise ValueError(f"Remote image HTTP {status}")
    detected = detect_image_mime_and_size(data)
    if detected is None:
        raise ValueError(f"Remote resource at {final_url} is not a valid PNG/JPEG/WEBP/GIF image")
    mime, width, height = detected
    if width <= 0 or height <= 0:
        raise ValueError("Blocked remote image with unknown or zero dimensions")
    # NEVER let user_clicked bypass <=2x2 tracking-pixel rejection!
    if width <= 2 and height <= 2:
        raise ValueError(f"Blocked {width}x{height} tracking pixel")
    if (width * height) > MAX_IMAGE_MEGAPIXELS:
        raise ValueError(f"Blocked oversized image ({width}x{height} exceeds {MAX_IMAGE_MEGAPIXELS} px limit)")
    if min_dim > 0 and max(width, height) < min_dim:
        raise ValueError(f"Image too small for gallery ({width}x{height} < {min_dim}px)")
    return mime, data, width, height


class ImageDiskCache:
    """Bounded disk LRU cache (~200 MiB) for verified proxied search thumbnails.

    Keyed by SHA-256 of the verified URL. Old chats read from cache (`cache_only=1`)
    without silently phoning remote hosts.
    """

    def __init__(self, cache_dir: Path, max_bytes: int = MAX_IMAGE_CACHE_BYTES) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()

    @staticmethod
    def _safe_key(sha_hex: str) -> str:
        clean = re.sub(r"[^0-9a-fA-F]", "", str(sha_hex or "")).lower()[:64]
        return clean

    def get(self, sha_hex: str) -> Optional[Tuple[str, bytes, int, int]]:
        key = self._safe_key(sha_hex)
        if len(key) < 16:
            return None
        bin_p = self.cache_dir / f"{key}.bin"
        meta_p = self.cache_dir / f"{key}.json"
        with self._lock:
            if not bin_p.is_file() or not meta_p.is_file():
                return None
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                data = bin_p.read_bytes()
                mime = str(meta.get("mime") or "")
                w = int(meta.get("width") or 0)
                h = int(meta.get("height") or 0)
                if not mime or not data:
                    return None
                try:
                    os.utime(meta_p, None)
                except OSError:
                    pass
                return mime, data, w, h
            except (OSError, json.JSONDecodeError, ValueError):
                return None

    def put(self, sha_hex: str, mime: str, data: bytes, width: int, height: int) -> None:
        key = self._safe_key(sha_hex)
        if len(key) < 16 or not data or len(data) > self.max_bytes:
            return
        with self._lock:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                bin_p = self.cache_dir / f"{key}.bin"
                meta_p = self.cache_dir / f"{key}.json"
                tmp_b = self.cache_dir / f".{key}.bin.tmp"
                tmp_m = self.cache_dir / f".{key}.json.tmp"
                tmp_b.write_bytes(data)
                os.replace(tmp_b, bin_p)
                now = time.time()
                tmp_m.write_text(
                    json.dumps(
                        {
                            "mime": str(mime),
                            "width": int(width),
                            "height": int(height),
                            "size": len(data),
                            "fetched_at": now,
                        }
                    ),
                    encoding="utf-8",
                )
                os.replace(tmp_m, meta_p)
                self._evict_locked()
            except OSError:
                pass

    def _evict_locked(self) -> None:
        try:
            entries: List[Tuple[float, int, Path, Path]] = []
            total = 0
            for meta_p in self.cache_dir.glob("*.json"):
                bin_p = meta_p.with_suffix(".bin")
                if not bin_p.is_file():
                    try:
                        meta_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                try:
                    st_m = meta_p.stat()
                    st_b = bin_p.stat()
                    sz = int(st_b.st_size) + int(st_m.st_size)
                    total += sz
                    entries.append((float(st_m.st_mtime), sz, meta_p, bin_p))
                except OSError:
                    continue
            if total <= self.max_bytes:
                return
            entries.sort(key=lambda x: x[0])  # oldest accessed first
            for _mt, sz, meta_p, bin_p in entries:
                if total <= self.max_bytes:
                    break
                try:
                    bin_p.unlink(missing_ok=True)
                    meta_p.unlink(missing_ok=True)
                    total -= sz
                except OSError:
                    pass
        except OSError:
            pass


_OG_IMG_META_RE = re.compile(
    r'<meta\b[^>]*(?:property|name)\s*=\s*["\'](?:og:image|twitter:image)["\'][^>]*>',
    re.I,
)
_META_CONTENT_RE = re.compile(r'content\s*=\s*["\']([^"\']+)["\']', re.I)


def _extract_og_image(raw_html: str, base_url: str, page_title: str = "") -> List[Dict[str, str]]:
    """Extract og:image / twitter:image from already-fetched HTML (0 extra network requests)."""
    if not raw_html:
        return []
    head_slice = raw_html[:65536]
    m = _OG_IMG_META_RE.search(head_slice)
    if not m:
        return []
    cm = _META_CONTENT_RE.search(m.group(0))
    if not cm:
        return []
    cand = html.unescape(cm.group(1)).strip()
    if not cand:
        return []
    abs_url = urllib.parse.urljoin(base_url, cand)
    if not abs_url.lower().startswith(("http://", "https://")):
        return []
    dom = (urllib.parse.urlsplit(base_url).hostname or "").lower()
    return [
        {
            "url": abs_url,
            "title": (page_title or dom or "Web image")[:160],
            "source_url": base_url,
            "domain": dom,
            "kind": "og_image",
        }
    ]


def _extract_tinyfish_search_images(raw_text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Parse TinyFish search JSON BEFORE the 4K cap, move `thumbnail_url` into a separate
    `images` list, and strip thumbnail URLs from LLM text (saves tokens + KV-neutral!)."""
    if not raw_text:
        return raw_text, []
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return raw_text, []
    if not isinstance(parsed, dict) or not isinstance(parsed.get("results"), list):
        return raw_text, []

    images: List[Dict[str, str]] = []
    seen_urls: Set[str] = set()
    cleaned_results: List[Any] = []
    changed = False
    for item in parsed["results"]:
        if not isinstance(item, dict):
            cleaned_results.append(item)
            continue
        it_copy = dict(item)
        thumb = it_copy.pop("thumbnail_url", None)
        if thumb is not None:
            changed = True
        if isinstance(thumb, str):
            thumb_clean = thumb.strip()
            if thumb_clean.lower().startswith(("http://", "https://")) and thumb_clean not in seen_urls:
                seen_urls.add(thumb_clean)
                src_u = str(it_copy.get("url") or "").strip()
                dom = str(it_copy.get("site_name") or "").strip()
                if not dom and src_u:
                    dom = (urllib.parse.urlsplit(src_u).hostname or "").lower()
                images.append(
                    {
                        "url": thumb_clean,
                        "title": str(it_copy.get("title") or dom or "Image").strip()[:160],
                        "source_url": src_u,
                        "domain": dom[:80],
                        "kind": "search_thumbnail",
                    }
                )
        cleaned_results.append(it_copy)

    if not changed:
        return raw_text, images
    out_obj = dict(parsed)
    out_obj["results"] = cleaned_results
    return json.dumps(out_obj, ensure_ascii=False), images


def _tinyfish_search_result_urls(raw_text: str) -> List[str]:
    """Trusted provenance URLs from a TinyFish search payload.

    ONLY structured `results[].url` http/https values are learned (dedup, cap 20).
    Non-JSON or wrong-shaped payloads yield NO urls: URLs embedded in free text
    (snippets/descriptions/bodies) must never enter the provenance allow set.
    The search content itself remains available to the model either way.
    """
    try:
        parsed = json.loads(raw_text or "")
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict) or not isinstance(parsed.get("results"), list):
        return []
    out: List[str] = []
    for item in parsed["results"]:
        if not isinstance(item, dict):
            continue
        u = str(item.get("url") or "").strip()
        if u.lower().startswith(("http://", "https://")) and u not in out:
            out.append(u)
        if len(out) >= 20:
            break
    return out


def _format_fetched_at(tz_name: str = "") -> str:
    tz_obj = None
    clean_tz = re.sub(r"[\r\n\t]+", " ", str(tz_name or "")).strip()[:80]
    if clean_tz:
        try:
            from zoneinfo import ZoneInfo

            tz_obj = ZoneInfo(clean_tz)
        except Exception:
            tz_obj = None
    now = datetime.now(tz_obj) if tz_obj is not None else datetime.now().astimezone()
    tz_lbl = now.tzname() or clean_tz or "local"
    return now.strftime(f"%Y-%m-%d %H:%M {tz_lbl}")


def _stamp_fetched_at(text: str, fetched_at: str) -> str:
    raw = str(text or "")
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            stamped: Dict[str, Any] = {"fetched_at": fetched_at}
            for k, v in parsed.items():
                if k != "fetched_at":
                    stamped[k] = v
            out = json.dumps(stamped, ensure_ascii=False)
            if len(out) <= MAX_TOOL_RESULT_CHARS:
                return out
            # Keep fetched_at intact while capping large payload fields.
            return _cap_result_text(out, MAX_TOOL_RESULT_CHARS)
    except json.JSONDecodeError:
        pass
    prefix = f"[Fetched at: {fetched_at}]\n"
    return prefix + _cap_result_text(raw, max(100, MAX_TOOL_RESULT_CHARS - len(prefix)))


_ALLOWED_TOP_CONFIG_KEYS = frozenset({"default_provider", "tinyfish_api_key", "providers", "context_prefs"})
_ALLOWED_CONTEXT_PREF_KEYS = frozenset({"inject_date_location", "location", "timezone", "auto_compaction"})
_ALLOWED_PROVIDER_KEYS: Dict[str, frozenset[str]] = {
    "tinyfish": frozenset({"url", "api_key"}),
    "searxng": frozenset({"url", "api_key"}),
    "brave": frozenset({"api_key"}),
    "tavily": frozenset({"api_key"}),
    "custom": frozenset({"url", "api_key", "allowed_tools"}),
}


class McpHub:
    """Configurable local Web-Search & MCP hub with cache-safe provider switching."""

    def __init__(
        self,
        enabled: bool = True,
        config_path: Path = DEFAULT_CONFIG_PATH,
        resolver: Optional[Callable[..., List[Any]]] = None,
        allow_localhost_mcp: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.config_path = Path(config_path).expanduser()
        self._resolver = resolver
        self._allow_localhost_mcp = bool(allow_localhost_mcp)
        self._lock = threading.RLock()
        self._page_cache = _WebPageCache()
        self._config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        default_cfg: Dict[str, Any] = {
            "default_provider": "auto",
            "context_prefs": {
                "inject_date_location": True,
                "location": "",
                "timezone": "",
                "auto_compaction": True,
            },
            "providers": {
                "tinyfish": {"url": TINYFISH_DEFAULT_URL, "api_key": ""},
                "searxng": {"url": "", "api_key": ""},
                "brave": {"api_key": ""},
                "tavily": {"api_key": ""},
                "custom": {"url": "", "api_key": "", "allowed_tools": []},
            },
        }
        try:
            if self.config_path.is_file():
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    if loaded.get("default_provider") in VALID_WEB_MODES:
                        default_cfg["default_provider"] = loaded["default_provider"]
                    if isinstance(loaded.get("context_prefs"), dict):
                        cp_loaded = loaded["context_prefs"]
                        cp_dst = default_cfg["context_prefs"]
                        if isinstance(cp_loaded.get("inject_date_location"), bool):
                            cp_dst["inject_date_location"] = cp_loaded["inject_date_location"]
                        if isinstance(cp_loaded.get("location"), str):
                            cp_dst["location"] = re.sub(r"[\r\n\t]+", " ", cp_loaded["location"]).strip()[:120]
                        if isinstance(cp_loaded.get("timezone"), str):
                            cp_dst["timezone"] = re.sub(r"[\r\n\t]+", " ", cp_loaded["timezone"]).strip()[:80]
                        if isinstance(cp_loaded.get("auto_compaction"), bool):
                            cp_dst["auto_compaction"] = cp_loaded["auto_compaction"]
                    if isinstance(loaded.get("providers"), dict):
                        for pname, pcfg in loaded["providers"].items():
                            allowed_k = _ALLOWED_PROVIDER_KEYS.get(pname)
                            if not allowed_k or not isinstance(pcfg, dict):
                                continue
                            base = default_cfg["providers"].setdefault(pname, {})
                            for k, v in pcfg.items():
                                if k not in allowed_k:
                                    continue
                                if pname == "tinyfish" and k == "url":
                                    try:
                                        base["url"] = validate_tinyfish_url(str(v))
                                    except ValueError:
                                        base["url"] = TINYFISH_DEFAULT_URL
                                else:
                                    base[k] = v
        except (OSError, json.JSONDecodeError):
            pass
        return default_cfg

    def save_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError("Config patch must be a JSON object")
        unknown_top = set(patch.keys()) - _ALLOWED_TOP_CONFIG_KEYS
        if unknown_top:
            raise ValueError(f"Disallowed config key(s): {sorted(unknown_top)}")

        with self._lock:
            new_cfg = json.loads(json.dumps(self._config))
            if "default_provider" in patch:
                dp = str(patch["default_provider"] or "auto").strip().lower()
                if dp not in VALID_WEB_MODES:
                    raise ValueError(f"Invalid default_provider: {dp!r}")
                new_cfg["default_provider"] = dp
            if "tinyfish_api_key" in patch:
                if not isinstance(patch["tinyfish_api_key"], str):
                    raise ValueError("tinyfish_api_key must be a string")
                new_cfg["providers"].setdefault("tinyfish", {"url": TINYFISH_DEFAULT_URL})["api_key"] = (
                    patch["tinyfish_api_key"].strip()
                )
            if "context_prefs" in patch:
                cp = patch["context_prefs"]
                if not isinstance(cp, dict):
                    raise ValueError("context_prefs must be an object")
                unknown_cp = set(cp.keys()) - _ALLOWED_CONTEXT_PREF_KEYS
                if unknown_cp:
                    raise ValueError(f"Disallowed context_prefs key(s): {sorted(unknown_cp)}")
                dst_cp = new_cfg.setdefault(
                    "context_prefs",
                    {"inject_date_location": True, "location": "", "timezone": "", "auto_compaction": True},
                )
                if "inject_date_location" in cp:
                    if not isinstance(cp["inject_date_location"], bool):
                        raise ValueError("context_prefs.inject_date_location must be a boolean")
                    dst_cp["inject_date_location"] = cp["inject_date_location"]
                if "auto_compaction" in cp:
                    if not isinstance(cp["auto_compaction"], bool):
                        raise ValueError("context_prefs.auto_compaction must be a boolean")
                    dst_cp["auto_compaction"] = cp["auto_compaction"]
                if "location" in cp:
                    if not isinstance(cp["location"], str):
                        raise ValueError("context_prefs.location must be a string")
                    dst_cp["location"] = re.sub(r"[\r\n\t]+", " ", cp["location"]).strip()[:120]
                if "timezone" in cp:
                    if not isinstance(cp["timezone"], str):
                        raise ValueError("context_prefs.timezone must be a string")
                    dst_cp["timezone"] = re.sub(r"[\r\n\t]+", " ", cp["timezone"]).strip()[:80]
            if "providers" in patch:
                provs = patch["providers"]
                if not isinstance(provs, dict):
                    raise ValueError("providers must be an object")
                for pname, pcfg in provs.items():
                    allowed_k = _ALLOWED_PROVIDER_KEYS.get(pname)
                    if allowed_k is None:
                        raise ValueError(f"Unknown provider: {pname!r}")
                    if not isinstance(pcfg, dict):
                        raise ValueError(f"Provider config for {pname!r} must be an object")
                    unknown_pk = set(pcfg.keys()) - allowed_k
                    if unknown_pk:
                        raise ValueError(f"Disallowed key(s) for provider {pname!r}: {sorted(unknown_pk)}")
                    dst = new_cfg["providers"].setdefault(pname, {})
                    for k, v in pcfg.items():
                        if pname == "tinyfish" and k == "url":
                            raw_url = str(v or "").strip()
                            parsed_u = urllib.parse.urlsplit(raw_url)
                            if self._allow_localhost_mcp and _is_loopback_host(parsed_u.hostname or ""):
                                dst["url"] = raw_url
                            else:
                                dst["url"] = validate_tinyfish_url(raw_url)
                        elif k == "allowed_tools":
                            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                                raise ValueError("allowed_tools must be a list of strings")
                            dst[k] = list(v)
                        elif k in ("url", "api_key"):
                            if not isinstance(v, str):
                                raise ValueError(f"{pname}.{k} must be a string")
                            dst[k] = v.strip()

            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            raw = json.dumps(new_cfg, indent=2) + "\n"
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.config_path.parent,
                    prefix=f".{self.config_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_path = Path(fh.name)
                    fh.write(raw)
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
                os.replace(tmp_path, self.config_path)
                tmp_path = None
                try:
                    os.chmod(self.config_path, 0o600)
                except OSError:
                    pass
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            self._config = new_cfg
        return self.get_status()

    def _tinyfish_key_info(self) -> Tuple[str, str]:
        env_key = (os.environ.get("TINYFISH_API_KEY") or "").strip()
        if env_key:
            return env_key, "env"
        cfg_key = str(self._config["providers"].get("tinyfish", {}).get("api_key") or "").strip()
        if cfg_key:
            return cfg_key, "config"
        return "", "none"

    def _tinyfish_url(self) -> str:
        return str(self._config["providers"].get("tinyfish", {}).get("url") or TINYFISH_DEFAULT_URL).strip()

    def resolve_provider(self, web_mode: str = "auto") -> str:
        mode = (web_mode or self._config.get("default_provider") or "auto").strip().lower()
        if not self.enabled or mode == "off":
            return "off"
        if mode == "ddg":
            return "builtin"
        if mode == "tinyfish":
            key, _ = self._tinyfish_key_info()
            return "tinyfish" if key else "builtin"
        # auto: prefer tinyfish if key configured, else builtin DuckDuckGo
        key, _ = self._tinyfish_key_info()
        return "tinyfish" if key else "builtin"

    def get_context_prefs(self) -> Dict[str, Any]:
        with self._lock:
            cp = self._config.get("context_prefs") or {}
            return {
                "inject_date_location": bool(cp.get("inject_date_location", True)),
                "location": str(cp.get("location") or ""),
                "timezone": str(cp.get("timezone") or ""),
                "auto_compaction": bool(cp.get("auto_compaction", True)),
            }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            tf_key, tf_src = self._tinyfish_key_info()
            brave_cfg = bool((os.environ.get("BRAVE_API_KEY") or self._config["providers"].get("brave", {}).get("api_key") or "").strip())
            tavily_cfg = bool((os.environ.get("TAVILY_API_KEY") or self._config["providers"].get("tavily", {}).get("api_key") or "").strip())
            searx_url = bool((os.environ.get("SEARXNG_URL") or self._config["providers"].get("searxng", {}).get("url") or "").strip())
            return {
                "enabled": self.enabled,
                "default_provider": self._config.get("default_provider", "auto"),
                "active_provider": self.resolve_provider(self._config.get("default_provider", "auto")),
                "config_path": str(self.config_path),
                "context_prefs": {
                    "inject_date_location": bool((self._config.get("context_prefs") or {}).get("inject_date_location", True)),
                    "location": str((self._config.get("context_prefs") or {}).get("location") or ""),
                    "timezone": str((self._config.get("context_prefs") or {}).get("timezone") or ""),
                    "auto_compaction": bool((self._config.get("context_prefs") or {}).get("auto_compaction", True)),
                },
                "providers": {
                    "builtin": {"label": "DuckDuckGo (builtin)", "ready": self.enabled, "configured": True, "source": "builtin"},
                    "tinyfish": {
                        "label": "TinyFish MCP",
                        "url": self._tinyfish_url(),
                        "ready": bool(self.enabled and tf_key),
                        "configured": bool(tf_key),
                        "source": tf_src,
                        "allowed_tools": sorted(TINYFISH_ALLOWED_TOOLS),
                    },
                    "searxng": {"label": "SearXNG", "ready": bool(self.enabled and searx_url), "configured": searx_url},
                    "brave": {"label": "Brave Search", "ready": bool(self.enabled and brave_cfg), "configured": brave_cfg},
                    "tavily": {"label": "Tavily", "ready": bool(self.enabled and tavily_cfg), "configured": tavily_cfg},
                },
            }

    def execute_tool(
        self,
        canonical_name: str,
        arguments: Dict[str, Any],
        web_mode: str = "auto",
    ) -> Dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "provider": "off", "error": "mcp_hub_disabled", "content": '{"error": "mcp_hub_disabled"}', "urls": []}
        if (web_mode or "").strip().lower() == "off":
            return {"ok": False, "provider": "off", "error": "web_tools_disabled_by_user", "content": '{"error": "web_tools_disabled_by_user"}', "urls": []}

        if canonical_name not in ("web_search", "web_fetch"):
            msg = f"Unknown/blocked tool: {canonical_name}"
            return {"ok": False, "provider": "blocked", "error": msg, "content": json.dumps({"error": msg}), "urls": []}

        provider = self.resolve_provider(web_mode)
        if provider == "tinyfish":
            res = self._exec_tinyfish(canonical_name, arguments)
            # In 'auto' mode, fall back cleanly to builtin SSRF-safe fetch if TinyFish fetch_content
            # fails (e.g. HTTP 4xx/5xx or remote schema error) — never bypass SSRF validation errors!
            if (
                not res.get("ok")
                and canonical_name == "web_fetch"
                and (web_mode or "auto").strip().lower() == "auto"
                and not res.get("ssrf_blocked")
            ):
                fallback = self._exec_builtin("web_fetch", arguments)
                if fallback.get("ok"):
                    fallback["fallback_from"] = "tinyfish"
                    return fallback
            return res
        return self._exec_builtin(canonical_name, arguments)

    def _exec_tinyfish(self, canonical_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        api_key, _ = self._tinyfish_key_info()
        if not api_key:
            return self._exec_builtin(canonical_name, arguments)
        remote_tool = "search" if canonical_name == "web_search" else "fetch_content"
        label = "TinyFish (search)" if canonical_name == "web_search" else "TinyFish (fetch_content)"
        ssrf_blocked = False
        # Provenance-trusted URLs only: SSRF-validated request URL + structured result URLs.
        # NEVER URLs regex-extracted from fetched page body text (injection vector!).
        trusted_urls: List[str] = []
        try:
            tf_url = self._tinyfish_url()
            parsed_tf = urllib.parse.urlsplit(tf_url)
            if not (self._allow_localhost_mcp and _is_loopback_host(parsed_tf.hostname or "")):
                tf_url = validate_tinyfish_url(tf_url)
            client = StreamableMcpClient(
                url=tf_url,
                api_key=api_key,
                allowed_tools=TINYFISH_ALLOWED_TOOLS,
                timeout=TOOL_TIMEOUT_SEC,
                allow_localhost=self._allow_localhost_mcp,
                resolver=self._resolver,
            )
            max_chars = MAX_TOOL_RESULT_CHARS
            if canonical_name == "web_search":
                query = str(arguments.get("query") or "").strip()
                if not query:
                    raise ValueError("Empty query")
                max_res_raw = arguments.get("max_results", 5)
                max_res = max(1, min(10, int(max_res_raw if max_res_raw is not None else 5)))
                remote_args: Dict[str, Any] = {
                    "query": query,
                    "max_results": max_res,
                    "include_thumbnail": "true",
                }
            else:
                url = str(arguments.get("url") or "").strip()
                try:
                    validate_public_url(url, resolver=self._resolver)
                except ValueError:
                    ssrf_blocked = True
                    raise
                trusted_urls.append(url)  # trusted: SSRF-validated request URL
                mc_raw = arguments.get("max_chars", MAX_TOOL_RESULT_CHARS)
                max_chars = max(100, min(MAX_TOOL_RESULT_CHARS, int(mc_raw if mc_raw is not None else MAX_TOOL_RESULT_CHARS)))
                try:
                    offset = max(0, int(arguments.get("offset", 0) or 0))
                except (TypeError, ValueError):
                    offset = 0
                find_q = str(arguments.get("find") or "").strip()
                cached_p = self._page_cache.get("tinyfish", url)
                if cached_p is not None and (offset > 0 or find_q):
                    sliced = _slice_page_text(cached_p["full_text"], offset=offset, find=find_q, max_chars=max_chars)
                    payload_c: Dict[str, Any] = {
                        "fetched_at": cached_p["fetched_at"],
                        "cached": True,
                        "url": cached_p["url"],
                        "title": cached_p.get("title", ""),
                        **sliced,
                    }
                    return {
                        "ok": True,
                        "provider": "tinyfish",
                        "provider_label": label,
                        "tool": canonical_name,
                        "remote_tool": remote_tool,
                        "fetched_at": cached_p["fetched_at"],
                        "content": _cap_result_text(json.dumps(payload_c, ensure_ascii=False), MAX_TOOL_RESULT_CHARS),
                        "urls": [cached_p["url"]],
                        "images": [],
                    }
                # TinyFish MCP `fetch_content` requires `"urls": [url]` (array) and `"format": "markdown"`.
                remote_args = {"urls": [url], "format": "markdown"}

            raw = client.call_tool(remote_tool, remote_args)
            if isinstance(raw, dict) and raw.get("isError"):
                err_txt = _extract_mcp_result_text(raw) or "MCP tool returned isError"
                raise RuntimeError(err_txt[:300])
            extracted = _extract_mcp_result_text(raw)
            extracted_images: List[Dict[str, str]] = []
            fetched_at = _format_fetched_at(self.get_context_prefs().get("timezone", ""))
            if canonical_name == "web_search" and extracted:
                extracted, extracted_images = _extract_tinyfish_search_images(extracted)
                trusted_urls = _tinyfish_search_result_urls(extracted)
            elif canonical_name == "web_fetch" and extracted:
                try:
                    offset_tf = max(0, int(arguments.get("offset", 0) or 0))
                except (TypeError, ValueError):
                    offset_tf = 0
                find_tf = str(arguments.get("find") or "").strip()
                try:
                    parsed_fc = json.loads(extracted)
                    if isinstance(parsed_fc, dict) and isinstance(parsed_fc.get("results"), list) and parsed_fc["results"]:
                        first_r = parsed_fc["results"][0]
                        if isinstance(first_r, dict):
                            if first_r.get("error") and not (first_r.get("content") or first_r.get("text") or first_r.get("markdown")):
                                raise RuntimeError(str(first_r.get("error"))[:300])
                            body_txt = first_r.get("content") or first_r.get("markdown") or first_r.get("text")
                            if isinstance(body_txt, str) and body_txt.strip():
                                full_body = body_txt[:MAX_WEB_PAGE_CACHE_CHARS]
                                res_url = str(first_r.get("url") or arguments.get("url") or "")
                                if res_url.lower().startswith(("http://", "https://")) and res_url not in trusted_urls:
                                    trusted_urls.append(res_url)  # trusted: structured result URL
                                res_title = str(first_r.get("title") or "")
                                self._page_cache.put(
                                    "tinyfish",
                                    str(arguments.get("url") or res_url),
                                    {"url": res_url, "title": res_title, "full_text": full_body, "fetched_at": fetched_at},
                                )
                                sliced_tf = _slice_page_text(full_body, offset=offset_tf, find=find_tf, max_chars=max_chars)
                                extracted = json.dumps(
                                    {
                                        "url": res_url,
                                        "title": res_title,
                                        **sliced_tf,
                                    },
                                    ensure_ascii=False,
                                )
                except json.JSONDecodeError:
                    full_body = extracted[:MAX_WEB_PAGE_CACHE_CHARS]
                    res_url = str(arguments.get("url") or "").strip()
                    if res_url and res_url not in trusted_urls:
                        trusted_urls.append(res_url)
                    self._page_cache.put(
                        "tinyfish",
                        res_url,
                        {"url": res_url, "title": "", "full_text": full_body, "fetched_at": fetched_at},
                    )
                    if offset_tf > 0 or find_tf:
                        sliced_tf = _slice_page_text(full_body, offset=offset_tf, find=find_tf, max_chars=max_chars)
                        extracted = json.dumps({"url": res_url, **sliced_tf}, ensure_ascii=False)
            text = _stamp_fetched_at(_cap_result_text(extracted, max_chars), fetched_at)
            return {
                "ok": True,
                "provider": "tinyfish",
                "provider_label": label,
                "tool": canonical_name,
                "remote_tool": remote_tool,
                "fetched_at": fetched_at,
                "content": text,
                "urls": trusted_urls,
                "images": extracted_images,
            }
        except Exception as exc:
            out_err: Dict[str, Any] = {
                "ok": False,
                "provider": "tinyfish",
                "provider_label": label,
                "tool": canonical_name,
                "error": str(exc),
                "content": json.dumps({"error": str(exc)}),
                "urls": [],
            }
            if ssrf_blocked:
                out_err["ssrf_blocked"] = True
            return out_err

    def _exec_builtin(self, canonical_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if canonical_name == "web_search":
            try:
                query = str(arguments.get("query") or "").strip()
                if not query:
                    return {"ok": False, "provider": "builtin", "provider_label": "DuckDuckGo", "error": "Empty query", "content": '{"error":"Empty query"}', "urls": []}
                max_res_raw = arguments.get("max_results", 5)
                max_res = max(1, min(10, int(max_res_raw if max_res_raw is not None else 5)))
                encoded = urllib.parse.urlencode({"q": query}).encode("utf-8")
                _, status, _, body = ssrf_safe_fetch(
                    "https://html.duckduckgo.com/html/",
                    method="POST",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    body=encoded,
                    timeout=TOOL_TIMEOUT_SEC,
                    resolver=self._resolver,
                )
                results = _parse_ddg_html(body.decode("utf-8", errors="replace"), max_results=max_res)
                fetched_at = _format_fetched_at(self.get_context_prefs().get("timezone", ""))
                payload = {"fetched_at": fetched_at, "provider": "DuckDuckGo", "query": query, "count": len(results), "results": results}
                text = _cap_result_text(json.dumps(payload, ensure_ascii=False, indent=2), MAX_TOOL_RESULT_CHARS)
                return {
                    "ok": 200 <= status < 300,
                    "provider": "builtin",
                    "provider_label": "DuckDuckGo",
                    "tool": "web_search",
                    "fetched_at": fetched_at,
                    "count": len(results),
                    "results": results,
                    "content": text,
                    "urls": [r["url"] for r in results],
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "provider": "builtin",
                    "provider_label": "DuckDuckGo",
                    "tool": "web_search",
                    "error": str(exc),
                    "content": json.dumps({"error": str(exc)}),
                    "urls": [],
                }

        # web_fetch (with in-memory full-page cache, offset/find slicing, and native PDF extraction!)
        try:
            url = str(arguments.get("url") or "").strip()
            mc_raw = arguments.get("max_chars", MAX_TOOL_RESULT_CHARS)
            max_chars = max(100, min(MAX_TOOL_RESULT_CHARS, int(mc_raw if mc_raw is not None else MAX_TOOL_RESULT_CHARS)))
            try:
                offset = max(0, int(arguments.get("offset", 0) or 0))
            except (TypeError, ValueError):
                offset = 0
            find_q = str(arguments.get("find") or "").strip()

            cached_b = self._page_cache.get("builtin", url)
            if cached_b is not None and (offset > 0 or find_q):
                sliced_b = _slice_page_text(cached_b["full_text"], offset=offset, find=find_q, max_chars=max_chars)
                payload_b: Dict[str, Any] = {
                    "fetched_at": cached_b["fetched_at"],
                    "cached": True,
                    "provider": "builtin",
                    "url": cached_b["url"],
                    "status": cached_b.get("status", 200),
                    **sliced_b,
                }
                return {
                    "ok": True,
                    "provider": "builtin",
                    "provider_label": "Web Fetch",
                    "tool": "web_fetch",
                    "fetched_at": cached_b["fetched_at"],
                    "content": _cap_result_text(json.dumps(payload_b, ensure_ascii=False), MAX_TOOL_RESULT_CHARS),
                    "urls": [cached_b["url"]],
                    "images": [],
                }

            final_url, status, resp_hdrs, body = ssrf_safe_fetch(
                url,
                method="GET",
                timeout=TOOL_TIMEOUT_SEC,
                max_bytes=MAX_WEB_PDF_BYTES,
                resolver=self._resolver,
            )
            ctype = (resp_hdrs.get("content-type") or "").lower()
            is_pdf = (
                "application/pdf" in ctype
                or body.startswith(b"%PDF-")
                or final_url.lower().split("?", 1)[0].endswith(".pdf")
            )
            og_imgs: List[Dict[str, str]] = []
            if is_pdf:
                full_clean, _pdf_warn = _extract_pdf(body)
                full_clean = (full_clean or "")[:MAX_WEB_PAGE_CACHE_CHARS]
            else:
                raw_text = body.decode("utf-8", errors="replace")
                is_html = "html" in ctype or "<html" in raw_text[:400].lower()
                if is_html:
                    og_imgs = _extract_og_image(raw_text, final_url)
                    full_clean = html_to_clean_text(raw_text, max_chars=MAX_WEB_PAGE_CACHE_CHARS)
                else:
                    full_clean = raw_text[:MAX_WEB_PAGE_CACHE_CHARS]

            fetched_at = _format_fetched_at(self.get_context_prefs().get("timezone", ""))
            if 200 <= status < 300 and full_clean:
                entry_b = {"url": final_url, "status": status, "full_text": full_clean, "fetched_at": fetched_at}
                self._page_cache.put("builtin", url, entry_b)
                if final_url != url:
                    self._page_cache.put("builtin", final_url, entry_b)

            sliced = _slice_page_text(full_clean, offset=offset, find=find_q, max_chars=max_chars)
            payload: Dict[str, Any] = {
                "fetched_at": fetched_at,
                "provider": "builtin",
                "url": final_url,
                "status": status,
                "content_kind": "pdf" if is_pdf else "web",
                **sliced,
            }
            return {
                "ok": 200 <= status < 300,
                "provider": "builtin",
                "provider_label": "Web Fetch (PDF)" if is_pdf else "Web Fetch",
                "tool": "web_fetch",
                "fetched_at": fetched_at,
                "content": _cap_result_text(json.dumps(payload, ensure_ascii=False), MAX_TOOL_RESULT_CHARS),
                "urls": [final_url],
                "images": og_imgs,
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": "builtin",
                "provider_label": "Web Fetch",
                "tool": "web_fetch",
                "error": str(exc),
                "content": json.dumps({"error": str(exc)}),
                "urls": [],
            }
