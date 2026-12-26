"""Windows-Native Block-7B Document Corpus Engine for MegaSlot Studio (Pure Stdlib + SQLite FTS5).

Architecture contracts (aligned with Engine Core v6 Block 7A `nemochonk_deltaseam_mcard.hpp`
and External Carbon GO WITH EDITS constraints D1-D7):
  - Windows-native SQLite WAL + FTS5 storage (zero WSL2 9P stalls, zero precomputed KV dumps).
  - ZERO background CPU LLM worker (D1: preserves DDR5 bandwidth for kv_host=ON).
  - ZERO mid-[THINK] prefetching (D2): `doc_search` and `doc_read_range` run strictly
    during Tool-Wait (0 MB/s GPU-PCIe, 0% VRAM).
  - Deterministic zero-overlap lossless partitioning (~1.5K-token / ~6K-char chunks) with
    exact char offsets, UTF-8 byte offsets, SHA-256 checksums, and logical `block_8k_idx` /
    `block_32k_idx` indices aligned 1-to-1 with Engine Block 7A `kDefaultBlockTokens = 32768`.
  - Server-scoped isolation (current chat or project only; zero cross-project leakage)
    and mandatory `taint >= TAINT_ATTACHMENT` (3) propagation against memory laundering.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from studio.memory_bank import TAINT_ATTACHMENT, clamp_taint, fold_german_unicode

# Block-7A alignment constants (matches Engine `nemochonk_deltaseam_mcard.hpp`).
BLOCK_8K_TOKENS = 8_192
BLOCK_32K_TOKENS = 32_768

# Deterministic chunking parameters (~1,500 tokens per search chunk).
TARGET_CHUNK_CHARS = 6_000
MAX_CHUNK_CHARS = 7_500
MIN_CHUNK_CHARS = 800

# Tool output bounds (keeps tool turns compact while delivering rich verbatim excerpts).
MAX_CORPUS_SEARCH_RESULT_CHARS = 6_000
MAX_CORPUS_EXCERPT_CHARS = 900
MAX_CORPUS_READ_CHARS = 8_000
MANIFEST_PREVIEW_CHARS = 1_200
DEFAULT_RRF_K = 60

# Canonical FIXED corpus tool schemas — never mutate mid-chat (0 ms KV cache break!).
DOC_SEARCH_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "doc_search",
        "description": (
            "Search attached documents indexed in the local document corpus (hybrid BM25/FTS5 + "
            "exact symbol search) and return ranked verbatim excerpts with doc_id, chunk_idx, "
            "and char/block coordinates. Use doc_read_range to read surrounding chunks verbatim."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 4,
                    "description": "1 to 4 search queries (include EN/DE variants or exact identifiers/numbers).",
                },
                "doc_id": {
                    "type": "string",
                    "description": "Optional doc_id or filename filter to restrict search to one attached document.",
                },
                "scope": {
                    "type": "string",
                    "enum": ["current", "project"],
                    "description": "Search scope: 'current' chat only, or 'project' (default inside a project).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum chunks to return (1-12, default 5).",
                    "default": 5,
                },
            },
            "required": ["queries"],
        },
    },
}

DOC_READ_RANGE_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "doc_read_range",
        "description": (
            "Read an exact verbatim range from an attached corpus-indexed document by chunk index "
            "(chunk_start..chunk_end) or character offset (char_start..char_end), up to 8,000 chars per call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Document doc_id from the attachment manifest or doc_search result (or exact filename).",
                },
                "chunk_start": {
                    "type": "integer",
                    "description": "0-based starting chunk index (default 0).",
                    "default": 0,
                },
                "chunk_end": {
                    "type": "integer",
                    "description": "Optional inclusive ending chunk index (defaults to chunk_start).",
                },
                "char_start": {
                    "type": "integer",
                    "description": "Optional 0-based character start offset (overrides chunk_start when provided).",
                },
                "char_end": {
                    "type": "integer",
                    "description": "Optional exclusive character end offset (clamped to char_start + 8000).",
                },
            },
            "required": ["doc_id"],
        },
    },
}

CANONICAL_CORPUS_TOOLS: List[Dict[str, Any]] = [DOC_SEARCH_SCHEMA, DOC_READ_RANGE_SCHEMA]
CORPUS_TOOL_NAMES = frozenset({"doc_search", "doc_read_range"})

_WORD_RE = re.compile(r"[0-9A-Za-z_\u00C0-\u024F]{2,}")
_EXACT_SYMBOL_RE = re.compile(
    r"(?:--[a-zA-Z0-9][a-zA-Z0-9_-]{1,}|"
    r"\b[A-Z][A-Z0-9_]{2,}\b|"
    r"\b(?:0x)?[0-9a-fA-F]{7,64}\b|"
    r"[A-Za-z0-9_.-]+(?:/|\\)[A-Za-z0-9_./\\-]{2,}|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*\b|"
    r"\b\d+(?:\.\d+){1,3}\b|"
    r"\b\d{4,}\b)"
)
_FTS_SAFE_TOK_RE = re.compile(r"[0-9A-Za-z_\u00C0-\u024F]{2,}")


def normalize_corpus_text(raw_text: str) -> str:
    """Normalize line endings deterministically so byte/char offsets are platform-invariant."""
    if not raw_text:
        return ""
    return raw_text.replace("\r\n", "\n").replace("\r", "\n")


def estimate_chunk_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _find_split_pos(text: str, start: int, target_end: int, max_end: int) -> int:
    """Choose a clean boundary near target_end without splitting words/paragraphs awkwardly."""
    n = len(text)
    if target_end >= n:
        return n
    min_pos = min(n, start + MIN_CHUNK_CHARS)
    hi = min(n, max_end)

    # 1. Paragraph break (\n\n) in [min_pos, hi], preferring closest to target_end.
    p_before = text.rfind("\n\n", min_pos, target_end + 1)
    if p_before >= min_pos and (target_end - p_before) <= 1800:
        return p_before + 2
    p_after = text.find("\n\n", target_end, hi)
    if p_after != -1:
        return p_after + 2

    # 2. Single newline near target_end.
    nl_before = text.rfind("\n", min_pos, target_end + 1)
    if nl_before >= min_pos and (target_end - nl_before) <= 1200:
        return nl_before + 1
    nl_after = text.find("\n", target_end, hi)
    if nl_after != -1:
        return nl_after + 1

    # 3. Whitespace boundary near target_end.
    sp_before = text.rfind(" ", min_pos, target_end + 1)
    if sp_before >= min_pos and (target_end - sp_before) <= 400:
        return sp_before + 1
    sp_after = text.find(" ", target_end, hi)
    if sp_after != -1:
        return sp_after + 1

    return min(n, target_end)


def chunk_document_text(
    raw_text: str,
    *,
    target_chars: int = TARGET_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
) -> List[Dict[str, Any]]:
    """Deterministically partition document text into lossless, Block-7A-aligned chunks.

    Concatenating `[c["text"] for c in chunks]` reproduces `normalize_corpus_text(raw_text)`
    byte-for-byte with zero overlap and exact UTF-8 byte offsets.
    """
    norm = normalize_corpus_text(raw_text)
    if not norm:
        return []
    t_chars = max(MIN_CHUNK_CHARS, int(target_chars))
    m_chars = max(t_chars, int(max_chars))

    chunks: List[Dict[str, Any]] = []
    n = len(norm)
    pos = 0
    byte_cursor = 0
    cum_tokens = 0
    idx = 0

    while pos < n:
        end = _find_split_pos(norm, pos, pos + t_chars, pos + m_chars)
        if end <= pos:
            end = min(n, pos + t_chars)
        piece = norm[pos:end]
        piece_bytes = piece.encode("utf-8")
        est_tok = estimate_chunk_tokens(piece)
        chunks.append(
            {
                "chunk_idx": idx,
                "char_start": pos,
                "char_end": end,
                "byte_offset": byte_cursor,
                "byte_length": len(piece_bytes),
                "est_tokens": est_tok,
                "block_8k_idx": cum_tokens // BLOCK_8K_TOKENS,
                "block_32k_idx": cum_tokens // BLOCK_32K_TOKENS,
                "sha256": hashlib.sha256(piece_bytes).hexdigest(),
                "text": piece,
            }
        )
        pos = end
        byte_cursor += len(piece_bytes)
        cum_tokens += est_tok
        idx += 1

    return chunks


def build_corpus_manifest_block(att: Dict[str, Any]) -> str:
    """Build a compact, deterministic KV-cache-safe manifest for a large corpus-indexed document.

    Uses stable `corpus_doc_id` (preserved across Fork/branch_chat) so forked chats keep
    100% byte-identical prompt prefixes.
    """
    fname = str(att.get("filename") or "attachment").replace('"', "'")
    mime = str(att.get("mime_type") or "application/octet-stream").replace('"', "'")
    doc_id = str(att.get("corpus_doc_id") or att.get("id") or "").replace('"', "'")
    full_chars = int(att.get("full_chars") or len(str(att.get("extracted_text") or "")))
    chunk_count = int(att.get("chunk_count") or 0)
    block_32k = int(att.get("block_32k_count") or (1 if full_chars > 0 else 0))
    est_tokens = max(1, (full_chars + 3) // 4) if full_chars > 0 else 0
    preview_src = normalize_corpus_text(str(att.get("extracted_text") or ""))
    preview = preview_src[:MANIFEST_PREVIEW_CHARS].rstrip()
    if len(preview_src) > MANIFEST_PREVIEW_CHARS or full_chars > len(preview):
        preview = preview + "\n[... preview truncated — full text indexed in corpus ...]"

    header = (
        f'<attachment name="{fname}" type="{mime}" doc_id="{doc_id}" mode="corpus" '
        f'chars="{full_chars}" est_tokens="{est_tokens}" chunks="{chunk_count}" blocks_32k="{block_32k}">'
    )
    body_lines = [
        f"[CORPUS DOCUMENT INDEXED: doc_id={doc_id} | {full_chars:,} chars (~{est_tokens:,} tok) | "
        f"{chunk_count} chunks | {block_32k} x 32K blocks]",
        "Full text is stored losslessly in the local document corpus. Use `doc_search` to locate "
        "relevant passages and `doc_read_range` to inspect exact verbatim slices.",
    ]
    if preview:
        body_lines.append("")
        body_lines.append("Preview (opening lines):")
        body_lines.append(preview)
    return header + "\n" + "\n".join(body_lines) + "\n</attachment>"


def _tokenize_folded(text: str) -> List[str]:
    if not text:
        return []
    folded = fold_german_unicode(text)
    raw_toks = _WORD_RE.findall(folded)
    out: List[str] = []
    for tok in raw_toks:
        out.append(tok)
        if "_" in tok:
            for sub in tok.split("_"):
                if len(sub) >= 2:
                    out.append(sub)
    return out


def _extract_exact_symbols(text: str) -> List[str]:
    if not text:
        return []
    seen: Set[str] = set()
    out: List[str] = []
    for m in _EXACT_SYMBOL_RE.findall(text):
        key = m.lower()
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def _build_fts_or_query(queries: Sequence[str]) -> str:
    tokens: List[str] = []
    seen: Set[str] = set()
    for q in queries:
        for raw in (q, fold_german_unicode(q)):
            for tok in _FTS_SAFE_TOK_RE.findall(raw):
                low = tok.lower()
                if low not in seen:
                    seen.add(low)
                    tokens.append(tok)
                    if len(tokens) >= 16:
                        break
            if len(tokens) >= 16:
                break
        if len(tokens) >= 16:
            break
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"*' for t in tokens)


def _center_excerpt(text: str, query_terms: Sequence[str], max_chars: int = MAX_CORPUS_EXCERPT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    low = text.lower()
    low_folded = fold_german_unicode(text)
    best_pos = -1
    for term in query_terms:
        t = term.strip().lower()
        if len(t) < 2:
            continue
        p = low.find(t)
        if p == -1:
            p = low_folded.find(fold_german_unicode(t))
        if p != -1 and (best_pos == -1 or p < best_pos):
            best_pos = p
    if best_pos == -1:
        return text[:max_chars].rstrip() + "…"
    half = max_chars // 2
    start = max(0, best_pos - half)
    end = min(len(text), start + max_chars)
    if end - start < max_chars:
        start = max(0, end - max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end].strip() + suffix


def _normalize_queries(raw_queries: Any) -> List[str]:
    if isinstance(raw_queries, str):
        q = raw_queries.strip()
        return [q] if q else []
    if not isinstance(raw_queries, list):
        return []
    out: List[str] = []
    for item in raw_queries[:4]:
        s = str(item or "").strip()
        if s:
            out.append(s)
    return out


def execute_doc_search(
    db: Any,
    args: Dict[str, Any],
    *,
    chat_id: str,
    project_id: Optional[str],
) -> Dict[str, Any]:
    """Execute server-scoped hybrid search across indexed corpus chunks (Tool-Wait only)."""
    queries = _normalize_queries(args.get("queries") or args.get("query"))
    if not queries:
        return {
            "ok": False,
            "provider": "local_corpus",
            "provider_label": "Doc Search",
            "tool": "doc_search",
            "error": "queries must contain at least one non-empty string",
            "content": json.dumps({"error": "queries must contain at least one non-empty string"}),
            "urls": [],
            "results": [],
            "taint": TAINT_ATTACHMENT,
        }

    req_scope = str(args.get("scope") or ("project" if project_id else "current")).strip().lower()
    effective_scope = "project" if (project_id and req_scope == "project") else "current"
    doc_filter = str(args.get("doc_id") or "").strip() or None
    try:
        limit = max(1, min(12, int(args.get("limit") or 5)))
    except (TypeError, ValueError):
        limit = 5

    # 1. Candidate fetch: FTS5 shortlist + metadata fallback (handles exact symbols/punctuation FTS ignores).
    fts_query = _build_fts_or_query(queries)
    fts_hits = (
        db.search_corpus_fts(
            fts_query,
            chat_id=chat_id,
            project_id=project_id if effective_scope == "project" else None,
            doc_filter=doc_filter,
            limit=48,
        )
        if fts_query
        else []
    )
    cand_by_id: Dict[int, Dict[str, Any]] = {}
    fts_rank: Dict[int, int] = {}
    for rank_i, row in enumerate(fts_hits, start=1):
        rid = int(row["id"])
        cand_by_id[rid] = row
        fts_rank[rid] = rank_i

    # Always scan up to 240 scoped chunks when FTS returned few hits (supports exact symbols, German umlauts, short corpora).
    if len(cand_by_id) < max(limit * 3, 24):
        fallback_rows = db.get_corpus_chunks_in_scope(
            chat_id=chat_id,
            project_id=project_id if effective_scope == "project" else None,
            doc_filter=doc_filter,
            limit=240,
        )
        for row in fallback_rows:
            rid = int(row["id"])
            if rid not in cand_by_id:
                cand_by_id[rid] = row

    if not cand_by_id:
        docs_avail = db.list_corpus_docs(
            chat_id=chat_id,
            project_id=project_id if effective_scope == "project" else None,
        )
        payload = {
            "scope": effective_scope,
            "queries": queries,
            "count": 0,
            "results": [],
            "available_docs": [
                {
                    "doc_id": d["corpus_doc_id"],
                    "filename": d["filename"],
                    "chunks": d["chunk_count"],
                    "chars": d["full_chars"],
                }
                for d in docs_avail[:20]
            ],
        }
        return {
            "ok": True,
            "provider": "local_corpus",
            "provider_label": "Doc Search",
            "tool": "doc_search",
            "content": json.dumps(payload, ensure_ascii=False),
            "urls": [],
            "results": [],
            "count": 0,
            "taint": TAINT_ATTACHMENT,
        }

    # 2. Pure-stdlib BM25F + exact symbol + FTS5 Reciprocal Rank Fusion (RRF).
    q_terms: List[str] = []
    q_symbols: List[str] = []
    for q in queries:
        q_terms.extend(_tokenize_folded(q))
        q_symbols.extend(_extract_exact_symbols(q))
    q_term_set = set(q_terms)
    q_sym_low = [s.lower() for s in q_symbols]
    q_raw_low = [q.lower() for q in queries]

    candidates = list(cand_by_id.values())
    n_docs = max(1, len(candidates))
    doc_toks: Dict[int, List[str]] = {}
    df: Dict[str, int] = {}
    total_len = 0
    for row in candidates:
        rid = int(row["id"])
        toks = _tokenize_folded(f"{row['filename']} {row['text']}")
        doc_toks[rid] = toks
        total_len += len(toks)
        for t in set(toks):
            if t in q_term_set:
                df[t] = df.get(t, 0) + 1
    avgdl = max(1.0, total_len / n_docs)

    bm25_scores: List[Tuple[int, float]] = []
    sym_scores: List[Tuple[int, float]] = []
    for row in candidates:
        rid = int(row["id"])
        toks = doc_toks[rid]
        dl = max(1, len(toks))
        tf: Dict[str, int] = {}
        for t in toks:
            if t in q_term_set:
                tf[t] = tf.get(t, 0) + 1
        fname_toks = set(_tokenize_folded(str(row["filename"] or "")))
        score_bm = 0.0
        for t, freq in tf.items():
            idf = math.log(1.0 + (n_docs - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
            boost = 2.2 if t in fname_toks else 1.0
            score_bm += boost * idf * ((freq * 2.5) / (freq + 1.5 * (1.0 - 0.75 + 0.75 * (dl / avgdl))))
        if score_bm > 0.0:
            bm25_scores.append((rid, score_bm))

        low_txt = str(row["text"] or "").lower()
        low_fn = str(row["filename"] or "").lower()
        s_score = 0.0
        for sym in q_sym_low:
            if sym in low_txt or sym in low_fn:
                s_score += 3.0
        for rq in q_raw_low:
            if len(rq) >= 4 and (rq in low_txt or rq in low_fn):
                s_score += 4.0
        if s_score > 0.0:
            sym_scores.append((rid, s_score))

    bm25_scores.sort(key=lambda x: (-x[1], x[0]))
    sym_scores.sort(key=lambda x: (-x[1], x[0]))

    rrf: Dict[int, float] = {}
    for rank_i, (rid, _s) in enumerate(bm25_scores, start=1):
        rrf[rid] = rrf.get(rid, 0.0) + 1.0 / (DEFAULT_RRF_K + rank_i)
    for rank_i, (rid, _s) in enumerate(sym_scores, start=1):
        rrf[rid] = rrf.get(rid, 0.0) + 1.5 / (DEFAULT_RRF_K + rank_i)
    for rid, rank_i in fts_rank.items():
        rrf[rid] = rrf.get(rid, 0.0) + 1.0 / (DEFAULT_RRF_K + rank_i)

    ranked_ids = [
        rid
        for rid, _score in sorted(
            rrf.items(),
            key=lambda kv: (-kv[1], int(cand_by_id[kv[0]]["chunk_idx"]), kv[0]),
        )
    ]

    excerpt_terms = list(queries) + list(q_symbols) + list(q_terms[:8])
    results: List[Dict[str, Any]] = []
    max_taint = TAINT_ATTACHMENT
    approx_chars = 160
    for rid in ranked_ids[:limit]:
        row = cand_by_id[rid]
        c_taint = max(TAINT_ATTACHMENT, clamp_taint(row.get("taint", TAINT_ATTACHMENT)))
        max_taint = max(max_taint, c_taint)
        excerpt = _center_excerpt(str(row["text"] or ""), excerpt_terms, max_chars=MAX_CORPUS_EXCERPT_CHARS)
        item = {
            "doc_id": str(row["corpus_doc_id"]),
            "filename": str(row["filename"]),
            "chunk_idx": int(row["chunk_idx"]),
            "block_32k_idx": int(row["block_32k_idx"]),
            "char_start": int(row["char_start"]),
            "char_end": int(row["char_end"]),
            "byte_offset": int(row["byte_offset"]),
            "est_tokens": int(row["est_tokens"]),
            "score": round(float(rrf.get(rid, 0.0)), 4),
            "excerpt": excerpt,
        }
        item_len = len(json.dumps(item, ensure_ascii=False))
        if results and approx_chars + item_len > MAX_CORPUS_SEARCH_RESULT_CHARS:
            break
        results.append(item)
        approx_chars += item_len

    payload = {
        "scope": effective_scope,
        "queries": queries,
        "count": len(results),
        "results": results,
    }
    return {
        "ok": True,
        "provider": "local_corpus",
        "provider_label": "Doc Search",
        "tool": "doc_search",
        "content": json.dumps(payload, ensure_ascii=False),
        "urls": [],
        "results": results,
        "count": len(results),
        "taint": max_taint,
    }


def execute_doc_read_range(
    db: Any,
    args: Dict[str, Any],
    *,
    chat_id: str,
    project_id: Optional[str],
) -> Dict[str, Any]:
    """Read an exact verbatim range from a corpus-indexed document (strictly server-scoped)."""
    doc_ref = str(args.get("doc_id") or args.get("filename") or "").strip()
    if not doc_ref:
        return {
            "ok": False,
            "provider": "local_corpus",
            "provider_label": "Doc Read",
            "tool": "doc_read_range",
            "error": "doc_id is required",
            "content": json.dumps({"error": "doc_id is required"}),
            "urls": [],
            "taint": TAINT_ATTACHMENT,
        }

    doc_meta = db.resolve_corpus_doc(doc_ref, chat_id=chat_id, project_id=project_id)
    if doc_meta is None:
        return {
            "ok": False,
            "provider": "local_corpus",
            "provider_label": "Doc Read",
            "tool": "doc_read_range",
            "error": f"Document not found in current scope: {doc_ref}",
            "content": json.dumps({"error": f"Document not found in current scope: {doc_ref}"}),
            "urls": [],
            "taint": TAINT_ATTACHMENT,
        }

    att_id = str(doc_meta["attachment_id"])
    corpus_doc_id = str(doc_meta["corpus_doc_id"])
    filename = str(doc_meta["filename"])
    total_chunks = int(doc_meta["chunk_count"])
    total_chars = int(doc_meta["total_chars"])

    has_char_mode = args.get("char_start") is not None
    if has_char_mode:
        try:
            c_start = max(0, int(args.get("char_start") or 0))
        except (TypeError, ValueError):
            c_start = 0
        raw_end = args.get("char_end")
        try:
            c_end = int(raw_end) if raw_end is not None else (c_start + MAX_CORPUS_READ_CHARS)
        except (TypeError, ValueError):
            c_end = c_start + MAX_CORPUS_READ_CHARS
        c_end = max(c_start, min(total_chars, c_start + MAX_CORPUS_READ_CHARS, c_end))
        chunks = db.get_corpus_chunks_by_char_range(att_id, c_start, c_end)
        if not chunks:
            slice_text = ""
            chunk_start = 0
            chunk_end = 0
            b32_lo, b32_hi = 0, 0
            max_taint = TAINT_ATTACHMENT
        else:
            chunk_start = int(chunks[0]["chunk_idx"])
            chunk_end = int(chunks[-1]["chunk_idx"])
            b32_lo = min(int(c["block_32k_idx"]) for c in chunks)
            b32_hi = max(int(c["block_32k_idx"]) for c in chunks)
            max_taint = max([TAINT_ATTACHMENT] + [clamp_taint(c.get("taint", TAINT_ATTACHMENT)) for c in chunks])
            parts: List[str] = []
            for c in chunks:
                cs = int(c["char_start"])
                ce = int(c["char_end"])
                lo = max(0, c_start - cs)
                hi = min(ce - cs, c_end - cs)
                if hi > lo:
                    parts.append(str(c["text"])[lo:hi])
            slice_text = "".join(parts)
        has_more = c_end < total_chars
        payload = {
            "doc_id": corpus_doc_id,
            "filename": filename,
            "total_chunks": total_chunks,
            "total_chars": total_chars,
            "chunk_start": chunk_start,
            "chunk_end": chunk_end,
            "char_start": c_start,
            "char_end": c_start + len(slice_text),
            "block_32k_range": [b32_lo, b32_hi],
            "has_more": has_more,
            "text": slice_text,
        }
    else:
        try:
            ch_start = max(0, int(args.get("chunk_start") or 0))
        except (TypeError, ValueError):
            ch_start = 0
        raw_ch_end = args.get("chunk_end")
        try:
            ch_end = int(raw_ch_end) if raw_ch_end is not None else ch_start
        except (TypeError, ValueError):
            ch_end = ch_start
        ch_end = max(ch_start, min(max(0, total_chunks - 1), ch_end, ch_start + 3))
        chunks = db.get_corpus_chunks_by_index_range(att_id, ch_start, ch_end)
        parts = []
        used = 0
        actual_end = ch_start
        char_lo = int(chunks[0]["char_start"]) if chunks else 0
        char_hi = char_lo
        b32_lo = int(chunks[0]["block_32k_idx"]) if chunks else 0
        b32_hi = b32_lo
        max_taint = TAINT_ATTACHMENT
        truncated = False
        for c in chunks:
            txt = str(c["text"] or "")
            max_taint = max(max_taint, clamp_taint(c.get("taint", TAINT_ATTACHMENT)))
            if used + len(txt) > MAX_CORPUS_READ_CHARS:
                rem = MAX_CORPUS_READ_CHARS - used
                if rem > 0:
                    parts.append(txt[:rem])
                    char_hi = int(c["char_start"]) + rem
                    actual_end = int(c["chunk_idx"])
                    b32_hi = max(b32_hi, int(c["block_32k_idx"]))
                truncated = True
                break
            parts.append(txt)
            used += len(txt)
            char_hi = int(c["char_end"])
            actual_end = int(c["chunk_idx"])
            b32_hi = max(b32_hi, int(c["block_32k_idx"]))
        slice_text = "".join(parts)
        has_more = truncated or (actual_end + 1 < total_chunks)
        payload = {
            "doc_id": corpus_doc_id,
            "filename": filename,
            "total_chunks": total_chunks,
            "total_chars": total_chars,
            "chunk_start": ch_start,
            "chunk_end": actual_end,
            "char_start": char_lo,
            "char_end": char_hi,
            "block_32k_range": [b32_lo, b32_hi],
            "has_more": has_more,
            "text": slice_text,
        }

    return {
        "ok": True,
        "provider": "local_corpus",
        "provider_label": "Doc Read",
        "tool": "doc_read_range",
        "content": json.dumps(payload, ensure_ascii=False),
        "urls": [],
        "count": 1 if payload["text"] else 0,
        "taint": max_taint,
    }
