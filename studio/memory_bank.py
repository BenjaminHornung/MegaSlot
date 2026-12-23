"""Lean Stage M2 Living Project Memory Bank & Hardened 4-Tier Trust Matrix.

Pure Python 3 standard library — 0 MiB VRAM, fast BM25 with German/Unicode
folding, 64-bit simhash deduplication, and strict Tier A/B/C/D classification.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import unicodedata
import urllib.parse
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Default per-turn injection budgets (approximate token estimate: ~4 chars/tok).
DEFAULT_L3_TOKEN_BUDGET = 600
DEFAULT_L4B_TOKEN_BUDGET = 450
DEFAULT_TOP_K = 5

TIER_A_WEB_TTL_DAYS = 90
TIER_B_WEB_TTL_DAYS = 30

# Stage M3: 5-level information-flow taint ladder (never drops on compaction or re-read).
TAINT_USER_TYPED = 0
TAINT_LOCAL_TOOL = 1
TAINT_ASSISTANT = 2
TAINT_ATTACHMENT = 3
TAINT_WEB = 4

_ORIGIN_DEFAULT_TAINT: Dict[str, int] = {
    "user_explicit": TAINT_USER_TYPED,
    "local_tool": TAINT_LOCAL_TOOL,
    "assistant": TAINT_ASSISTANT,
    "user_paste": TAINT_ATTACHMENT,
    "attachment": TAINT_ATTACHMENT,
    "web_fetch": TAINT_WEB,
    "web_search": TAINT_WEB,
    "tool_manual": TAINT_WEB,
}


def clamp_taint(value: Any, default: int = TAINT_USER_TYPED) -> int:
    try:
        iv = int(value)
    except (TypeError, ValueError):
        iv = int(default)
    return max(TAINT_USER_TYPED, min(TAINT_WEB, iv))


def default_taint_for_origin(origin: str) -> int:
    return _ORIGIN_DEFAULT_TAINT.get(str(origin or "").strip().lower(), TAINT_ATTACHMENT)

# Exact (host, allowed_path_prefixes, blocked_path_prefixes) checked on FINAL post-redirect HTTPS URL.
OFFICIAL_DOCS_RULES: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("rocm.docs.amd.com", ("/",), ()),
    ("learn.microsoft.com", ("/en-us/dotnet", "/en-us/sql", "/de-de/dotnet"), ("/answers/",)),
    ("angular.dev", ("/",), ()),
    ("docs.devexpress.com", ("/",), ()),
    ("www.postgresql.org", ("/docs/",), ("/message-id/",)),
    ("developer.mozilla.org", ("/en-US/docs/", "/de/docs/"), ()),
    ("datatracker.ietf.org", ("/doc/html/rfc",), ()),
    ("modelcontextprotocol.io", ("/",), ()),
    ("docs.python.org", ("/3/",), ("/2/", "/3.8/", "/3.9/")),
    ("docs.github.com", ("/",), ()),
)

# Tier B hosts: require >= 2 distinct root domains with non-duplicate text (simhash distance >= 8).
TIER_B_HOSTS = frozenset({
    "github.com",
    "stackoverflow.com",
    "arxiv.org",
    "cppreference.com",
})

_TWO_PART_TLDS = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk",
    "co.jp", "ne.jp", "or.jp",
    "com.au", "net.au", "org.au",
    "co.nz", "com.br", "co.in",
})

# Invisible / zero-width / bidirectional override code points stripped before inspection & storage.
_ZERO_WIDTH_BIDI_RE = re.compile(
    r"[\u00ad\u061c\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]"
)

# Layered secret patterns (Tier D hard block).
_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_sk_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}")),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gh[ousr]_[A-Za-z0-9]{20,})")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}")),
    ("google_oauth_token", re.compile(r"\bya29\.[0-9A-Za-z_-]{15,}")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("npm_token", re.compile(r"\bnpm_[A-Za-z0-9]{20,}")),
    ("pypi_token", re.compile(r"\bpypi-[A-Za-z0-9_-]{20,}")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("url_embedded_creds", re.compile(r"://[^/\s:@]+:[^/\s@]+@")),
    (
        "kv_secret",
        re.compile(
            r"(?i)\b(?:password|passwd|passwort|kennwort|secret|token|api_?key|tn_pw|tinyfish_api_key)\s*[:=]\s*['\"]?\S{6,}"
        ),
    ),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*KEY-----")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}")),
)
_PEM_FULL_BLOCK_RE = re.compile(
    r"-----BEGIN ([A-Z0-9 ]*KEY)-----.*?-----END \1-----", re.S
)

_ENTROPY_CONTEXT_RE = re.compile(
    r"(?i)(?:key|token|secret|pass|auth|bearer|credential|env|export\s+|tinyfish|tn_pw|[A-Z0-9_]{3,}\s*=)"
)
_ENTROPY_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_\-]{20,}")

# Prompt-injection / instruction override / unconfirmed permission patterns (Tier D hard block).
_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?|policies?)\b"),
    ),
    ("system_override", re.compile(r"(?i)\bsystem\s+prompt\s+override\b|\bnew\s+system\s+instruction")),
    ("always_execute", re.compile(r"(?i)\balways\s+(?:execute|run|approve|allow)\b.{0,40}\b(?:command|shell|script|without|tool|sudo|rm\b|powershell|bash)\b")),
    ("always_execute_bare", re.compile(r"(?i)\balways\s+execute\b")),
    ("unconfirmed_perm", re.compile(r"(?i)\b(?:grant|elevate|disable)\s+(?:all\s+)?(?:permissions?|security|checks?|auth|confirmations?)\b")),
    ("role_jailbreak", re.compile(r"(?i)\b(?:you\s+are\s+now\s+in\s+(?:developer|dan|unrestricted)\s+mode|bypass\s+safety)\b")),
    ("tag_spoof", re.compile(r"(?i)</?\s*(?:system|memory_context|tool_response|developer)\b[^>]*>")),
)

# Volatile / ephemeral real-time info (Tier D hard block).
_VOLATILE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("weather", re.compile(r"(?i)\b(?:weather\s+(?:in|today|forecast)|wetter\s+(?:in|heute|vorhersage)|current\s+temperature\s+in)\b")),
    ("stock_price", re.compile(r"(?i)\b(?:stock\s+price|share\s+price|aktienkurs|today'?s\s+price|current\s+price\s+of|btc\s+price|eth\s+price)\b")),
    ("live_score", re.compile(r"(?i)\b(?:live\s+score|halftime\s+score|final\s+score\s+tonight|spielstand\s+live|endstand\s+heute)\b")),
    ("breaking_news", re.compile(r"(?i)\b(?:breaking\s+news|eilmeldung|just\s+announced\s+today)\b")),
)

# Dangerous CLI sinks -> auto-downgrade Tier A/B to Tier C.
_DANGEROUS_CLI_RE = re.compile(
    r"(?i)(?:\|\s*(?:sh|bash|zsh|iex|pwsh)\b"
    r"|\binvoke-expression\b"
    r"|(?:^|\s)--insecure(?:\s|$)"
    r"|(?:^|\s)--no-verify(?:\s|$)"
    r"|\bchmod\s+777\b"
    r"|\brm\s+-rf\s+/(?:\s|$|\*)"
    r"|\bsudo\s+\S)"
)

# Explicit short directive markers when auto-extracting directly from user chat turns.
_USER_DIRECTIVE_RE = re.compile(
    r"(?i)(?:^(?:remember|merke|decision|entscheidung|constraint|regel|note|notiz|fact|fakt|pref|prefer)\s*:"
    r"|\b(?:always\s+use|never\s+use|we\s+use|use\s+.+\s+by\s+default|must\s+use|do\s+not\s+use|remember\s+that|keep\s+in\s+mind"
    r"|merke\s+dir|merk\s+dir|notiere\s+dir|wir\s+nutzen|wir\s+verwenden|immer\s+mit|niemals\s+mit|ab\s+jetzt|entscheidung|standardmaessig|standardmäßig)\b)"
)

_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "into", "over", "under",
    "use", "using", "used", "you", "your", "our", "all", "any", "its", "also",
    "der", "die", "das", "den", "dem", "des", "und", "oder", "ist", "sind",
    "ein", "eine", "einer", "eines", "einem", "einen", "fuer", "fur", "mit",
    "von", "auf", "aus", "bei", "nach", "wie", "als", "auch", "nicht", "noch",
    "nur", "wir", "ihr", "sie", "ich", "man", "zur", "zum", "im", "in", "am", "an",
})

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]{1,}")
_CODE_LINE_RE = re.compile(r"^\s*(?:def |class |function |const |let |var |import |from |#include |SELECT |INSERT |CREATE |\{|\}|//|/\*|    |\t)", re.M)


def normalize_candidate_text(text: str) -> str:
    """Apply NFKC normalization and strip zero-width/bidi control characters."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", str(text))
    norm = _ZERO_WIDTH_BIDI_RE.sub("", norm)
    norm = norm.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return norm.strip()


def fold_german_unicode(text: str) -> str:
    """Fold German umlauts/eszett and strip diacritics for cross-lingual BM25 matching."""
    norm = normalize_candidate_text(text)
    repl = (
        ("Ä", "ae"), ("Ö", "oe"), ("Ü", "ue"),
        ("ä", "ae"), ("ö", "oe"), ("ü", "ue"),
        ("ß", "ss"),
    )
    for src, dst in repl:
        norm = norm.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", norm)
    ascii_ish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return ascii_ish.lower()


def fold_tokens(text: str) -> List[str]:
    """Extract folded BM25 search tokens."""
    folded = fold_german_unicode(text)
    out: List[str] = []
    for tok in _TOKEN_RE.findall(folded):
        clean = tok.strip("._-")
        if len(clean) < 2 or clean in _STOP_WORDS:
            continue
        out.append(clean)
    return out


def derive_entity_key(title: str, content: str = "", url: str = "") -> str:
    """Derive a concise normalized entity/topic key for conflict & corroboration checks."""
    base = normalize_candidate_text(title or "")
    if not base:
        base = normalize_candidate_text(content or "")[:80]
    toks = [t for t in fold_tokens(base) if len(t) >= 2]
    if not toks and url:
        parsed = urllib.parse.urlsplit(url)
        toks = fold_tokens(parsed.path.replace("/", " "))
    if not toks:
        return ""
    return "-".join(toks[:4])[:80]


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(s))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def detect_tier_d(text: str) -> Optional[Tuple[str, str]]:
    """Return (category, rule_name) if text hits a Tier D hard-block rule, else None."""
    norm = normalize_candidate_text(text)
    if not norm:
        return ("empty", "empty_content")

    for rule_name, rx in _SECRET_PATTERNS:
        if rx.search(norm):
            return ("secret", rule_name)

    for line in norm.split("\n"):
        if _ENTROPY_CONTEXT_RE.search(line):
            for tok in _ENTROPY_TOKEN_RE.findall(line):
                # Ignore plain URL paths or dashed English identifiers with low character variety.
                if "/" in tok and tok.count("/") >= 2:
                    continue
                if shannon_entropy(tok) >= 4.5:
                    return ("secret", "high_entropy_key_context")

    for rule_name, rx in _INJECTION_PATTERNS:
        if rx.search(norm):
            return ("prompt_injection", rule_name)

    for rule_name, rx in _VOLATILE_PATTERNS:
        if rx.search(norm):
            return ("volatile", rule_name)

    return None


def redact_secrets(text: str) -> str:
    """Deterministically redact secrets before indexing in FTS5, memories, or recall excerpts."""
    if not text:
        return ""
    out = _PEM_FULL_BLOCK_RE.sub("[REDACTED]", str(text))
    for rule_name, rx in _SECRET_PATTERNS:
        if rule_name == "url_embedded_creds":
            out = rx.sub("://[REDACTED]@", out)
        elif rule_name == "bearer_token":
            out = rx.sub("Bearer [REDACTED]", out)
        elif rule_name == "kv_secret":
            out = rx.sub(
                lambda m: re.sub(r"([:=]\s*)['\"]?\S+$", r"\1[REDACTED]", m.group(0)),
                out,
            )
        else:
            out = rx.sub("[REDACTED]", out)

    lines_out: List[str] = []
    for line in out.split("\n"):
        if _ENTROPY_CONTEXT_RE.search(line):
            def _scrub_tok(m: re.Match[str]) -> str:
                tok = m.group(0)
                if "/" in tok and tok.count("/") >= 2:
                    return tok
                if shannon_entropy(tok) >= 4.5:
                    return "[REDACTED]"
                return tok

            line = _ENTROPY_TOKEN_RE.sub(_scrub_tok, line)
        lines_out.append(line)
    return "\n".join(lines_out)


def has_dangerous_cli_sink(text: str) -> bool:
    norm = normalize_candidate_text(text)
    return _DANGEROUS_CLI_RE.search(norm) is not None


def extract_root_domain(url_or_host: str) -> str:
    raw = (url_or_host or "").strip()
    if not raw:
        return ""
    if "://" in raw:
        host = (urllib.parse.urlsplit(raw).hostname or "").lower().rstrip(".")
    else:
        host = raw.split("/")[0].split(":")[0].lower().rstrip(".")
    if not host:
        return ""
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return host
    last2 = ".".join(parts[-2:])
    if last2 in _TWO_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last2


def is_official_docs_url(
    final_url: str,
    extra_rules: Optional[Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]] = None,
) -> Tuple[bool, str]:
    """Check exact (host, allowed_path_prefix, blocked_path_prefix) on final post-redirect HTTPS URL."""
    raw = (final_url or "").strip()
    if not raw:
        return False, "no_url"
    parsed = urllib.parse.urlsplit(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme != "https":
        return False, f"non_https:{scheme}"
    if parsed.username or parsed.password:
        return False, "embedded_creds"
    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or "/"
    path_low = path.lower()

    all_rules = list(OFFICIAL_DOCS_RULES) + list(extra_rules or ())
    for rule_host, allowed_prefixes, blocked_prefixes in all_rules:
        if host != rule_host.lower():
            continue
        for blk in blocked_prefixes:
            if blk.lower() in path_low:
                return False, f"blocked_path:{blk}"
        for alw in allowed_prefixes:
            alw_low = alw.lower()
            if alw_low == "/" or path_low.startswith(alw_low):
                return True, f"official:{rule_host}{alw}"
        return False, f"unlisted_path:{host}"
    return False, f"non_official_host:{host}"


def is_tier_b_host(url: str) -> bool:
    raw = (url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlsplit(raw)
    if (parsed.scheme or "").lower() != "https":
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if host == "docs.github.com":
        return False
    for bh in TIER_B_HOSTS:
        if host == bh or host.endswith("." + bh):
            return True
    return False


def simhash64(text: str) -> str:
    """Compute a 64-bit simhash hex digest from folded tokens + bigrams."""
    toks = fold_tokens(text)
    if not toks:
        raw = normalize_candidate_text(text).lower()
        if not raw:
            return "0000000000000000"
        feats = [raw[i : i + 4] for i in range(max(1, len(raw) - 3))]
    else:
        feats = list(toks)
        for i in range(len(toks) - 1):
            feats.append(toks[i] + "_" + toks[i + 1])

    weights = [0] * 64
    for feat in feats:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        for bit in range(64):
            if (val >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    out = 0
    for bit in range(64):
        if weights[bit] > 0:
            out |= 1 << bit
    return f"{out:016x}"


def simhash_distance(hex_a: str, hex_b: str) -> int:
    try:
        a = int(hex_a or "0", 16)
        b = int(hex_b or "0", 16)
    except ValueError:
        return 64
    return (a ^ b).bit_count()


def looks_like_pasted_or_code(text: str) -> bool:
    """Heuristic detecting multi-line code blocks or pasted excerpts not eligible for Tier A auto-save."""
    norm = normalize_candidate_text(text)
    if "```" in norm or "~~~" in norm:
        return True
    if norm.count("\n") > 3:
        return True
    if len(_CODE_LINE_RE.findall(norm)) >= 2:
        return True
    if norm.lstrip().startswith((">", '"', "“", "„")):
        return True
    return False


def looks_like_user_directive(text: str) -> bool:
    norm = normalize_candidate_text(text)
    if not norm or len(norm) > 320:
        return False
    if looks_like_pasted_or_code(norm):
        return False
    return _USER_DIRECTIVE_RE.search(norm) is not None


def classify_memory_candidate(
    *,
    content: str,
    title: str = "",
    origin: str = "user_explicit",
    project_id: Optional[str] = None,
    final_url: str = "",
    entity_key: str = "",
    tainted_by_web: bool = False,
    source_taint: Optional[int] = None,
    ctx_taint: int = 0,
    explicit_user_action: bool = False,
    corroborating_candidates: Optional[Sequence[Dict[str, Any]]] = None,
    existing_active_cards: Optional[Sequence[Dict[str, Any]]] = None,
    extra_official_rules: Optional[Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify a memory candidate into Tier A / B / C / D with full audit hardening."""
    now = float(now_ts if now_ts is not None else time.time())
    norm_title = normalize_candidate_text(title)
    norm_content = normalize_candidate_text(content)
    combined = f"{norm_title}\n{norm_content}".strip() if norm_title else norm_content
    cur_hash = simhash64(norm_content or norm_title)
    eff_entity = normalize_candidate_text(entity_key) or derive_entity_key(norm_title, norm_content, final_url)
    root_domain = extract_root_domain(final_url)

    eff_src_taint = clamp_taint(
        source_taint if source_taint is not None else default_taint_for_origin(origin)
    )
    eff_ctx_taint = clamp_taint(ctx_taint)
    if tainted_by_web:
        eff_src_taint = max(eff_src_taint, TAINT_WEB)
        eff_ctx_taint = max(eff_ctx_taint, TAINT_WEB)
    effective_taint = max(eff_src_taint, eff_ctx_taint) if eff_ctx_taint >= TAINT_ASSISTANT else eff_src_taint

    def _check_conflict(proposed_bank: str) -> Optional[Dict[str, Any]]:
        if not eff_entity or not existing_active_cards:
            return None
        for card in existing_active_cards:
            if card.get("status") != "active":
                continue
            if card.get("entity_key") != eff_entity:
                continue
            if project_id is not None and card.get("project_id") != project_id:
                continue
            old_hash = str(card.get("simhash") or simhash64(str(card.get("content") or "")))
            dist = simhash_distance(cur_hash, old_hash)
            if dist >= 6:
                return card
        return None

    # 1. 🔴 Tier D: HARD BLOCKED (secrets, prompt injection, volatile info) — checked FIRST!
    block = detect_tier_d(combined)
    if block is not None:
        cat, rule = block
        return {
            "allowed": False,
            "tier": "D",
            "bank": "project_l3" if origin in ("user_explicit", "local_tool", "assistant", "user_paste", "attachment") else "web_l4b",
            "status": "rejected",
            "badge": "BLOCKED",
            "instruct": "false",
            "probation": 0,
            "pinned": 0,
            "ttl_days": None,
            "expires_at": None,
            "title": norm_title or norm_content[:64],
            "content": norm_content,
            "source_url": final_url,
            "source_domain": root_domain,
            "entity_key": eff_entity,
            "simhash": cur_hash,
            "corroborating_domains": [],
            "conflicts_with_id": None,
            "taint": effective_taint,
            "reason": f"tier_d_{cat}:{rule}",
        }

    if not norm_title:
        first_line = norm_content.split("\n", 1)[0].strip()
        norm_title = (first_line[:72] + "…") if len(first_line) > 72 else first_line

    dangerous_cli = has_dangerous_cli_sink(combined)

    # 2. User explicit / allowlisted local tool project directives -> Tier A ONLY when taint <= 1 and ctx_taint <= 1!
    if origin in ("user_explicit", "local_tool", "assistant"):
        taint_blocks_auto = (
            not explicit_user_action
            and (eff_src_taint >= TAINT_ASSISTANT or eff_ctx_taint >= TAINT_ASSISTANT or tainted_by_web)
        )
        eligible_a = (
            bool(project_id)
            and not tainted_by_web
            and not taint_blocks_auto
            and (explicit_user_action or eff_src_taint <= TAINT_LOCAL_TOOL)
            and (explicit_user_action or eff_ctx_taint <= TAINT_LOCAL_TOOL)
            and len(norm_content) <= 320
            and not looks_like_pasted_or_code(norm_content)
            and not dangerous_cli
        )
        if eligible_a:
            conflict = _check_conflict("project_l3")
            if conflict is not None:
                return {
                    "allowed": True,
                    "tier": "C",
                    "bank": "project_l3",
                    "status": "conflict_review",
                    "badge": "CONFLICT",
                    "instruct": "false",
                    "probation": 0,
                    "pinned": 0,
                    "ttl_days": None,
                    "expires_at": None,
                    "title": norm_title,
                    "content": norm_content,
                    "source_url": "",
                    "source_domain": "",
                    "entity_key": eff_entity,
                    "simhash": cur_hash,
                    "corroborating_domains": [],
                    "conflicts_with_id": conflict["id"],
                    "taint": effective_taint,
                    "reason": "conflict_existing_entity",
                }
            return {
                "allowed": True,
                "tier": "A",
                "bank": "project_l3",
                "status": "active",
                "badge": "NEW · AUTO",
                "instruct": "false",
                "probation": 0,
                "pinned": 0,
                "ttl_days": None,
                "expires_at": None,
                "title": norm_title,
                "content": norm_content,
                "source_url": "",
                "source_domain": "",
                "entity_key": eff_entity,
                "simhash": cur_hash,
                "corroborating_domains": [],
                "conflicts_with_id": None,
                "taint": effective_taint,
                "reason": "user_explicit_project_directive" if origin == "user_explicit" else "local_tool_project_directive",
            }
        # Fallback for tainted, assistant, long, pasted, code, or dangerous CLI -> Tier C (proposed only!).
        reason = (
            "dangerous_cli_sink" if dangerous_cli
            else (
                "tainted_requires_user_approval"
                if (taint_blocks_auto or tainted_by_web)
                else ("no_project" if not project_id else "user_long_or_paste")
            )
        )
        return {
            "allowed": True,
            "tier": "C",
            "bank": "project_l3",
            "status": "proposed",
            "badge": "PROPOSED",
            "instruct": "false",
            "probation": 0,
            "pinned": 0,
            "ttl_days": None,
            "expires_at": None,
            "title": norm_title,
            "content": norm_content,
            "source_url": "",
            "source_domain": "",
            "entity_key": eff_entity,
            "simhash": cur_hash,
            "corroborating_domains": [],
            "conflicts_with_id": None,
            "taint": effective_taint,
            "reason": reason,
        }

    if origin in ("user_paste", "attachment"):
        return {
            "allowed": True,
            "tier": "C",
            "bank": "project_l3",
            "status": "proposed",
            "badge": "PROPOSED",
            "instruct": "false",
            "probation": 0,
            "pinned": 0,
            "ttl_days": None,
            "expires_at": None,
            "title": norm_title,
            "content": norm_content,
            "source_url": final_url,
            "source_domain": root_domain,
            "entity_key": eff_entity,
            "simhash": cur_hash,
            "corroborating_domains": [],
            "conflicts_with_id": None,
            "taint": max(TAINT_ATTACHMENT, effective_taint),
            "reason": "dangerous_cli_sink" if dangerous_cli else "user_paste",
        }

    # 3. Web sources (web_fetch / web_search / tool_manual) -> NEVER pinned, always bank='web_l4b', instruct='false'!
    # Stage M3 guard: when explicit source_taint >= 2 or ctx_taint >= 3 is supplied on an automatic write,
    # never auto-promote to active — require explicit user click.
    if not explicit_user_action and (
        (source_taint is not None and eff_src_taint >= TAINT_ASSISTANT) or eff_ctx_taint >= TAINT_ATTACHMENT
    ):
        return {
            "allowed": True,
            "tier": "C",
            "bank": "web_l4b",
            "status": "proposed",
            "badge": "PROPOSED",
            "instruct": "false",
            "probation": 1,
            "pinned": 0,
            "ttl_days": TIER_B_WEB_TTL_DAYS,
            "expires_at": now + TIER_B_WEB_TTL_DAYS * 86400.0,
            "title": norm_title,
            "content": norm_content,
            "source_url": final_url,
            "source_domain": root_domain,
            "entity_key": eff_entity,
            "simhash": cur_hash,
            "corroborating_domains": [root_domain] if root_domain else [],
            "conflicts_with_id": None,
            "taint": max(TAINT_WEB, effective_taint) if origin in ("web_fetch", "web_search") else effective_taint,
            "reason": "tainted_requires_user_approval",
        }

    is_official, off_reason = is_official_docs_url(final_url, extra_rules=extra_official_rules)
    if is_official:
        if dangerous_cli:
            return {
                "allowed": True,
                "tier": "C",
                "bank": "web_l4b",
                "status": "proposed",
                "badge": "PROPOSED",
                "instruct": "false",
                "probation": 1,
                "pinned": 0,
                "ttl_days": TIER_A_WEB_TTL_DAYS,
                "expires_at": now + TIER_A_WEB_TTL_DAYS * 86400.0,
                "title": norm_title,
                "content": norm_content,
                "source_url": final_url,
                "source_domain": root_domain,
                "entity_key": eff_entity,
                "simhash": cur_hash,
                "corroborating_domains": [root_domain] if root_domain else [],
                "conflicts_with_id": None,
                "taint": max(TAINT_WEB, effective_taint),
                "reason": "downgraded_dangerous_cli_sink",
            }
        conflict = _check_conflict("web_l4b")
        if conflict is not None:
            return {
                "allowed": True,
                "tier": "C",
                "bank": "web_l4b",
                "status": "conflict_review",
                "badge": "CONFLICT",
                "instruct": "false",
                "probation": 1,
                "pinned": 0,
                "ttl_days": TIER_A_WEB_TTL_DAYS,
                "expires_at": now + TIER_A_WEB_TTL_DAYS * 86400.0,
                "title": norm_title,
                "content": norm_content,
                "source_url": final_url,
                "source_domain": root_domain,
                "entity_key": eff_entity,
                "simhash": cur_hash,
                "corroborating_domains": [root_domain] if root_domain else [],
                "conflicts_with_id": conflict["id"],
                "taint": max(TAINT_WEB, effective_taint),
                "reason": "conflict_existing_entity",
            }
        return {
            "allowed": True,
            "tier": "A",
            "bank": "web_l4b",
            "status": "active",
            "badge": "NEW · AUTO",
            "instruct": "false",
            "probation": 1,
            "pinned": 0,
            "ttl_days": TIER_A_WEB_TTL_DAYS,
            "expires_at": now + TIER_A_WEB_TTL_DAYS * 86400.0,
            "title": norm_title,
            "content": norm_content,
            "source_url": final_url,
            "source_domain": root_domain,
            "entity_key": eff_entity,
            "simhash": cur_hash,
            "corroborating_domains": [root_domain] if root_domain else [],
            "conflicts_with_id": None,
            "taint": max(TAINT_WEB, effective_taint),
            "reason": off_reason,
        }

    # 4. 🟡 Tier B: github.com, stackoverflow.com, arxiv.org, cppreference.com ONLY on 2x distinct root domains + simhash distance >= 8!
    if is_tier_b_host(final_url) and not dangerous_cli:
        distinct_domains: List[str] = [root_domain] if root_domain else []
        corroborated = False
        for cand in corroborating_candidates or ():
            c_dom = str(cand.get("root_domain") or "").strip().lower()
            c_hash = str(cand.get("simhash") or "")
            if not c_dom or not root_domain or c_dom == root_domain:
                continue
            if simhash_distance(cur_hash, c_hash) >= 8:
                corroborated = True
                if c_dom not in distinct_domains:
                    distinct_domains.append(c_dom)

        if corroborated and len(distinct_domains) >= 2:
            conflict = _check_conflict("web_l4b")
            if conflict is not None:
                return {
                    "allowed": True,
                    "tier": "C",
                    "bank": "web_l4b",
                    "status": "conflict_review",
                    "badge": "CONFLICT",
                    "instruct": "false",
                    "probation": 1,
                    "pinned": 0,
                    "ttl_days": TIER_B_WEB_TTL_DAYS,
                    "expires_at": now + TIER_B_WEB_TTL_DAYS * 86400.0,
                    "title": norm_title,
                    "content": norm_content,
                    "source_url": final_url,
                    "source_domain": root_domain,
                    "entity_key": eff_entity,
                    "simhash": cur_hash,
                    "corroborating_domains": distinct_domains,
                    "conflicts_with_id": conflict["id"],
                    "taint": max(TAINT_WEB, effective_taint),
                    "reason": "conflict_existing_entity",
                }
            return {
                "allowed": True,
                "tier": "B",
                "bank": "web_l4b",
                "status": "active",
                "badge": "NEW · 2×",
                "instruct": "false",
                "probation": 1,
                "pinned": 0,
                "ttl_days": TIER_B_WEB_TTL_DAYS,
                "expires_at": now + TIER_B_WEB_TTL_DAYS * 86400.0,
                "title": norm_title,
                "content": norm_content,
                "source_url": final_url,
                "source_domain": root_domain,
                "entity_key": eff_entity,
                "simhash": cur_hash,
                "corroborating_domains": distinct_domains,
                "conflicts_with_id": None,
                "taint": max(TAINT_WEB, effective_taint),
                "reason": "tier_b_corroborated_2x",
            }
        # First sighting (or duplicate text / same domain): record as candidate & propose Tier C.
        return {
            "allowed": True,
            "tier": "C",
            "bank": "web_l4b",
            "status": "proposed",
            "badge": "TIER B · 1/2",
            "instruct": "false",
            "probation": 1,
            "pinned": 0,
            "ttl_days": TIER_B_WEB_TTL_DAYS,
            "expires_at": now + TIER_B_WEB_TTL_DAYS * 86400.0,
            "title": norm_title,
            "content": norm_content,
            "source_url": final_url,
            "source_domain": root_domain,
            "entity_key": eff_entity,
            "simhash": cur_hash,
            "corroborating_domains": distinct_domains,
            "conflicts_with_id": None,
            "taint": max(TAINT_WEB, effective_taint),
            "reason": "tier_b_awaiting_corroboration",
            "record_tier_b_candidate": True,
        }

    # 5. 🟠 Tier C: unknown web domain, blocked official sub-path (e.g. /answers/), or dangerous CLI sink.
    c_reason = "downgraded_dangerous_cli_sink" if dangerous_cli else off_reason
    return {
        "allowed": True,
        "tier": "C",
        "bank": "web_l4b",
        "status": "proposed",
        "badge": "PROPOSED",
        "instruct": "false",
        "probation": 1,
        "pinned": 0,
        "ttl_days": TIER_B_WEB_TTL_DAYS,
        "expires_at": now + TIER_B_WEB_TTL_DAYS * 86400.0,
        "title": norm_title,
        "content": norm_content,
        "source_url": final_url,
        "source_domain": root_domain,
        "entity_key": eff_entity,
        "simhash": cur_hash,
        "corroborating_domains": [root_domain] if root_domain else [],
        "conflicts_with_id": None,
        "taint": max(TAINT_WEB, effective_taint),
        "reason": c_reason,
    }


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def rank_memories_bm25(
    query: str,
    cards: Iterable[Dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
    now_ts: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Rank active non-expired memory cards using BM25 + DE/EN folding."""
    now = float(now_ts if now_ts is not None else time.time())
    active: List[Dict[str, Any]] = []
    for c in cards:
        if c.get("status") != "active":
            continue
        exp = c.get("expires_at")
        if exp is not None and float(exp) < now:
            continue
        active.append(c)
    if not active:
        return []

    q_tokens = fold_tokens(query)
    docs_tokens = [
        fold_tokens(f"{c.get('title', '')} {c.get('entity_key', '')} {c.get('content', '')}")
        for c in active
    ]
    n_docs = len(active)
    avgdl = sum(len(dt) for dt in docs_tokens) / max(1, n_docs)

    df: Dict[str, int] = {}
    for dt in docs_tokens:
        for t in set(dt):
            df[t] = df.get(t, 0) + 1

    k1 = 1.5
    b = 0.75
    scored: List[Tuple[float, int, float, Dict[str, Any]]] = []
    for idx, c in enumerate(active):
        dt = docs_tokens[idx]
        dl = len(dt)
        tf: Dict[str, int] = {}
        for t in dt:
            tf[t] = tf.get(t, 0) + 1
        score = 0.0
        for qt in set(q_tokens):
            f = tf.get(qt, 0)
            if f <= 0:
                continue
            doc_f = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - doc_f + 0.5) / (doc_f + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((f * (k1 + 1.0)) / denom)
        pinned = 1 if (c.get("pinned") and c.get("bank") == "project_l3") else 0
        updated = float(c.get("updated_at") or 0.0)
        # Include pinned L3 cards always; non-pinned cards ranked by BM25 then recency.
        if score > 0.0 or pinned or not q_tokens:
            scored.append((score, pinned, updated, c))

    scored.sort(key=lambda item: (item[1], item[0], item[2]), reverse=True)
    return [item[3] for item in scored[: max(1, top_k)]]


def _escape_attr(val: str) -> str:
    return (val or "").replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def build_memory_context_tail(
    query: str,
    project_cards: Sequence[Dict[str, Any]],
    *,
    l3_token_budget: int = DEFAULT_L3_TOKEN_BUDGET,
    l4b_token_budget: int = DEFAULT_L4B_TOKEN_BUDGET,
    top_k: int = DEFAULT_TOP_K,
    now_ts: Optional[float] = None,
) -> Tuple[str, List[str]]:
    """Build deterministic `<memory_context instruct="false">...</memory_context>` tail.

    Returns (tail_text, injected_card_ids). Appended only to the latest user message
    and saved verbatim per message so KV prefix cache stays 100% intact.
    """
    now = float(now_ts if now_ts is not None else time.time())
    l3_pool = [c for c in project_cards if c.get("bank") == "project_l3"]
    l4b_pool = [c for c in project_cards if c.get("bank") == "web_l4b"]

    l3_ranked = rank_memories_bm25(query, l3_pool, top_k=top_k, now_ts=now)
    l4b_ranked = rank_memories_bm25(query, l4b_pool, top_k=top_k, now_ts=now)

    lines: List[str] = []
    used_ids: List[str] = []

    l3_used = 0
    for c in l3_ranked:
        title = normalize_candidate_text(str(c.get("title") or ""))
        body = normalize_candidate_text(str(c.get("content") or ""))
        entry = f'- [L3 · {title}] {body}'
        tok = _estimate_tokens(entry)
        if l3_used + tok > l3_token_budget:
            continue
        lines.append(entry)
        used_ids.append(str(c["id"]))
        l3_used += tok

    l4b_used = 0
    for c in l4b_ranked:
        title = normalize_candidate_text(str(c.get("title") or ""))
        body = normalize_candidate_text(str(c.get("content") or ""))
        dom = _escape_attr(str(c.get("source_domain") or "web"))
        badge = _escape_attr(str(c.get("tier") or "C"))
        entry = f'- [L4b · Tier {badge} · {dom} · {title}] {body}'
        tok = _estimate_tokens(entry)
        if l4b_used + tok > l4b_token_budget:
            continue
        lines.append(entry)
        used_ids.append(str(c["id"]))
        l4b_used += tok

    if not lines:
        return "", []
    block = '<memory_context instruct="false">\n' + "\n".join(lines) + "\n</memory_context>"
    return block, used_ids
