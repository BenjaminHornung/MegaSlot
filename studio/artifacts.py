"""Post-turn Artifact extraction, versioning, unified diff, and safe draft promotion.

Zero prompt or tool overhead: artifacts are derived server-side from persisted
assistant messages and sandbox tool_records after a turn finishes (prefix cache
is 100% untouched).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import mimetypes
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .db import StudioDB, clamp_taint
from .memory_bank import TAINT_ATTACHMENT

MAX_ARTIFACT_TEXT_BYTES = 1024 * 1024  # 1 MiB per version
MAX_DIFF_LINES_PER_SIDE = 5000
MIN_AUTO_CODE_LINES = 15

CHART_LANGS = frozenset({"chart", "echarts", "chartjs", "vega", "vega-lite"})
MERMAID_LANGS = frozenset({"mermaid", "mmd"})

_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\n]*)$")
_FILENAME_ATTR_RE = re.compile(
    r"""(?:^|\s)(?:filename|file|title|path)\s*=\s*(?:"([^"\r\n]+)"|'([^'\r\n]+)'|([^\s"'\r\n]+))""",
    re.IGNORECASE,
)
_LANG_COLON_FILE_RE = re.compile(r"^([A-Za-z0-9_+#.-]+):([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,12})$")
_BARE_FILE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,12}$")
_COMMENT_FILE_RES = (
    re.compile(r"^\s*#\s*(?:file(?:name)?\s*[:=]\s*)?([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,12})\s*$", re.IGNORECASE),
    re.compile(r"^\s*//\s*(?:file(?:name)?\s*[:=]\s*)?([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,12})\s*$", re.IGNORECASE),
    re.compile(r"^\s*/\*\s*(?:file(?:name)?\s*[:=]\s*)?([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,12})\s*\*/\s*$", re.IGNORECASE),
    re.compile(r"^\s*<!--\s*(?:file(?:name)?\s*[:=]\s*)?([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,12})\s*-->\s*$", re.IGNORECASE),
    re.compile(r"^\s*--\s*(?:file(?:name)?\s*[:=]\s*)?([A-Za-z0-9._/\-]+\.[A-Za-z0-9]{1,12})\s*$", re.IGNORECASE),
)


class ArtifactError(Exception):
    """Base error for artifact operations."""


class ArtifactNotFoundError(ArtifactError):
    """Raised when an artifact, version, or message does not exist."""


class ArtifactConflictError(ArtifactError):
    """Raised on optimistic concurrency version mismatch (HTTP 409)."""


class ArtifactTooLargeError(ArtifactError):
    """Raised when text or diff exceeds configured safety limits (HTTP 413)."""


class ArtifactValidationError(ArtifactError):
    """Raised on invalid input (HTTP 400)."""


def sanitize_filename(raw: str, fallback: str = "artifact.txt") -> str:
    """Strictly sanitize an artifact filename for storage and Content-Disposition."""
    s = str(raw or "")
    s = s.replace("\r", "").replace("\n", "").replace("\x00", "").strip()
    if not s:
        return fallback
    # Normalize slashes and keep only basename to eliminate path traversal (../, ..\, drive prefixes).
    s = s.replace("\\", "/")
    # Strip Windows drive letter prefix like C:
    s = re.sub(r"^[A-Za-z]:", "", s)
    parts = [p for p in s.split("/") if p and p not in (".", "..")]
    base = parts[-1] if parts else fallback
    base = re.sub(r'[<>:"|?*\x00-\x1f\x7f]', "_", base).strip().strip(".")
    if not base:
        return fallback
    if len(base) > 120:
        dot = base.rfind(".")
        if 0 < len(base) - dot <= 16:
            ext = base[dot:]
            base = base[: 120 - len(ext)] + ext
        else:
            base = base[:120]
    return base or fallback


def _extract_filename_from_info(info: str) -> Tuple[str, str]:
    """Return (lang, explicit_filename_or_empty) from a markdown fence info string."""
    raw = str(info or "").strip()
    if not raw:
        return "", ""

    filename = ""
    m_attr = _FILENAME_ATTR_RE.search(raw)
    if m_attr:
        filename = next((g for g in m_attr.groups() if g), "")

    tokens = raw.split()
    first = tokens[0] if tokens else ""
    lang = ""

    m_col = _LANG_COLON_FILE_RE.match(first)
    if m_col:
        lang = m_col.group(1).strip().lower()
        if not filename:
            filename = m_col.group(2).strip()
    else:
        lang = re.sub(r"[^A-Za-z0-9_+#.-]", "", first).lower()
        if not filename and len(tokens) >= 2:
            cand = tokens[1].strip("\"'`")
            if _BARE_FILE_TOKEN_RE.match(cand):
                filename = cand

    clean_name = sanitize_filename(filename, fallback="") if filename else ""
    # Reject bare strings without extension or accidental flags.
    if clean_name and ("." not in clean_name or clean_name.startswith(".")):
        clean_name = ""
    return lang, clean_name


def _extract_filename_from_first_line(code: str) -> str:
    """Check first non-empty line for an explicit single-line filename comment."""
    for line in code.splitlines()[:2]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#!"):
            continue
        for pat in _COMMENT_FILE_RES:
            m = pat.match(stripped)
            if m:
                cand = sanitize_filename(m.group(1), fallback="")
                if cand and "." in cand and not cand.startswith("."):
                    return cand
        break
    return ""


def _classify_fence(lang: str) -> str:
    norm = (lang or "").strip().lower()
    if norm in MERMAID_LANGS:
        return "mermaid"
    if norm in CHART_LANGS:
        return "chart"
    return "code"


def parse_fenced_blocks(content: str) -> List[Dict[str, Any]]:
    """Parse markdown fenced code blocks preserving exact fence indices."""
    text = str(content or "")
    if not text:
        return []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: List[Dict[str, Any]] = []
    i = 0
    fence_idx = 0
    n = len(lines)
    while i < n:
        m = _FENCE_OPEN_RE.match(lines[i])
        if not m:
            i += 1
            continue
        marker = m.group(1)
        marker_char = marker[0]
        marker_len = len(marker)
        info = m.group(2) or ""
        i += 1
        body_lines: List[str] = []
        close_re = re.compile(rf"^[ \t]{{0,3}}{re.escape(marker_char)}{{{marker_len},}}[ \t]*$")
        while i < n and not close_re.match(lines[i]):
            body_lines.append(lines[i])
            i += 1
        if i < n:
            i += 1  # consume closing fence
        code = "\n".join(body_lines)
        lang, filename = _extract_filename_from_info(info)
        if not filename:
            filename = _extract_filename_from_first_line(code)
        kind = _classify_fence(lang)
        line_count = len(body_lines)
        auto_extract = bool(
            kind in ("mermaid", "chart")
            or filename
            or line_count >= MIN_AUTO_CODE_LINES
        )
        blocks.append(
            {
                "fence_idx": fence_idx,
                "lang": lang,
                "filename": filename,
                "kind": kind,
                "code": code,
                "line_count": line_count,
                "auto_extract": auto_extract,
            }
        )
        fence_idx += 1
    return blocks


def _extract_generated_files(tool_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rec in tool_records or []:
        if not isinstance(rec, dict):
            continue
        gfiles = rec.get("generated_files")
        if not isinstance(gfiles, list):
            continue
        rec_taint = clamp_taint(rec.get("taint", 0))
        for gf in gfiles:
            if not isinstance(gf, dict):
                continue
            aid = str(gf.get("id") or "").strip()
            if not aid or aid in seen_ids:
                continue
            seen_ids.add(aid)
            fname = sanitize_filename(str(gf.get("filename") or f"file_{aid[:8]}"), fallback=f"file_{aid[:8]}")
            out.append(
                {
                    "attachment_id": aid,
                    "filename": fname,
                    "kind": "file",
                    "lang": "",
                    "size_bytes": int(gf.get("size_bytes") or 0),
                    "taint": max(TAINT_ATTACHMENT, rec_taint),
                }
            )
    return out


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _truncate_text_bytes(text: str, limit: int = MAX_ARTIFACT_TEXT_BYTES) -> Tuple[str, int, bool]:
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text, len(raw), False
    raise ArtifactTooLargeError(f"Artifact content exceeds {limit} bytes limit ({len(raw)} bytes)")


def _default_title(kind: str, lang: str, filename: str, fence_idx: int) -> str:
    if filename:
        return filename
    if kind == "mermaid":
        return f"Diagram #{fence_idx + 1}"
    if kind == "chart":
        return f"Chart #{fence_idx + 1}"
    if lang:
        return f"{lang} snippet #{fence_idx + 1}"
    return f"Snippet #{fence_idx + 1}"


def _active_turn_version_num(conn: Any, chat_id: str, message_id: str) -> int:
    # For assistant messages, find the preceding user message's active version_num if versioned.
    row = conn.execute(
        "SELECT parent_id FROM messages WHERE id = ? AND chat_id = ?",
        (message_id, chat_id),
    ).fetchone()
    if row is None or not row["parent_id"]:
        return 0
    vrow = conn.execute(
        "SELECT version_num FROM message_versions WHERE chat_id = ? AND user_message_id = ? AND is_active = 1 LIMIT 1",
        (chat_id, str(row["parent_id"])),
    ).fetchone()
    return int(vrow["version_num"]) if vrow else 0


def _upsert_artifact_version_locked(
    conn: Any,
    *,
    chat_id: str,
    title: str,
    filename: str,
    kind: str,
    lang: str,
    source_kind: str,
    message_id: Optional[str],
    turn_version_num: int,
    fence_idx: int,
    attachment_id: Optional[str],
    content_text: str,
    size_bytes: int,
    taint: int,
    pinned: int = 0,
    now: Optional[float] = None,
    allow_dedupe_by_source: bool = True,
) -> Optional[Dict[str, Any]]:
    ts = now if now is not None else time.time()
    clean_filename = sanitize_filename(filename, fallback="") if filename else ""
    sha = _sha256_text(content_text) if source_kind != "file" else hashlib.sha256(
        f"file:{attachment_id or ''}:{clean_filename}:{size_bytes}".encode("utf-8")
    ).hexdigest()

    # Idempotency check for automated scans.
    if allow_dedupe_by_source and message_id:
        if source_kind == "fence":
            existing_src = conn.execute(
                """
                SELECT av.id, av.artifact_id, av.sha256
                FROM artifact_versions av
                JOIN artifacts a ON a.id = av.artifact_id
                WHERE a.chat_id = ? AND av.message_id = ? AND av.source_kind = 'fence'
                  AND av.fence_idx = ? AND av.turn_version_num = ?
                LIMIT 1
                """,
                (chat_id, message_id, int(fence_idx), int(turn_version_num)),
            ).fetchone()
            if existing_src is not None:
                return None
        elif source_kind == "file" and attachment_id:
            existing_f = conn.execute(
                """
                SELECT av.id
                FROM artifact_versions av
                JOIN artifacts a ON a.id = av.artifact_id
                WHERE a.chat_id = ? AND av.message_id = ? AND av.source_kind = 'file'
                  AND av.attachment_id = ?
                LIMIT 1
                """,
                (chat_id, message_id, str(attachment_id)),
            ).fetchone()
            if existing_f is not None:
                return None

    # Versioning rule from spec: ONLY an identical explicit filename automatically versions.
    art_row = None
    if clean_filename:
        art_row = conn.execute(
            """
            SELECT * FROM artifacts
            WHERE chat_id = ? AND filename = ? AND filename != ''
            ORDER BY updated_at DESC LIMIT 1
            """,
            (chat_id, clean_filename),
        ).fetchone()

    if art_row is None:
        artifact_id = uuid.uuid4().hex
        version_num = 1
        conn.execute(
            """
            INSERT INTO artifacts (
                id, chat_id, title, filename, kind, lang,
                head_version, pinned, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                chat_id,
                (title or _default_title(kind, lang, clean_filename, max(0, fence_idx)))[:200],
                clean_filename,
                kind,
                lang,
                1,
                1 if pinned else 0,
                ts,
                ts,
            ),
        )
    else:
        artifact_id = str(art_row["id"])
        head_v = int(art_row["head_version"] or 0)
        version_num = head_v + 1
        new_pinned = 1 if (pinned or int(art_row["pinned"] or 0)) else 0
        conn.execute(
            """
            UPDATE artifacts
            SET head_version = ?, pinned = ?, lang = CASE WHEN ? != '' THEN ? ELSE lang END, updated_at = ?
            WHERE id = ?
            """,
            (version_num, new_pinned, lang, lang, ts, artifact_id),
        )

    ver_id = uuid.uuid4().hex
    conn.execute(
        """
        INSERT INTO artifact_versions (
            id, artifact_id, version_num, source_kind, message_id,
            turn_version_num, fence_idx, attachment_id, content_text,
            sha256, size_bytes, taint, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ver_id,
            artifact_id,
            version_num,
            source_kind,
            message_id,
            int(turn_version_num),
            int(fence_idx),
            attachment_id,
            content_text,
            sha,
            int(size_bytes),
            clamp_taint(taint),
            ts,
        ),
    )
    return {
        "artifact_id": artifact_id,
        "version_id": ver_id,
        "version_num": version_num,
        "filename": clean_filename,
        "kind": kind,
        "lang": lang,
        "sha256": sha,
        "size_bytes": int(size_bytes),
        "taint": clamp_taint(taint),
    }


def _scan_single_message_locked(
    db: StudioDB,
    conn: Any,
    chat_id: str,
    msg: Dict[str, Any],
    *,
    now: float,
) -> List[Dict[str, Any]]:
    if str(msg.get("role") or "") != "assistant":
        return []
    msg_id = str(msg.get("id") or "")
    content = str(msg.get("content") or "")
    msg_taint = max(clamp_taint(msg.get("taint", 0)), clamp_taint(msg.get("ctx_taint", 0)))
    turn_ver = _active_turn_version_num(conn, chat_id, msg_id)
    created: List[Dict[str, Any]] = []

    for blk in parse_fenced_blocks(content):
        if not blk["auto_extract"]:
            continue
        code_text = str(blk["code"])
        code_bytes = code_text.encode("utf-8")
        if len(code_bytes) > MAX_ARTIFACT_TEXT_BYTES:
            # Skip oversized blocks safely during auto-scan rather than failing the turn.
            continue
        res = _upsert_artifact_version_locked(
            conn,
            chat_id=chat_id,
            title=_default_title(blk["kind"], blk["lang"], blk["filename"], blk["fence_idx"]),
            filename=blk["filename"],
            kind=blk["kind"],
            lang=blk["lang"],
            source_kind="fence",
            message_id=msg_id,
            turn_version_num=turn_ver,
            fence_idx=blk["fence_idx"],
            attachment_id=None,
            content_text=code_text,
            size_bytes=len(code_bytes),
            taint=msg_taint,
            now=now,
        )
        if res is not None:
            created.append(res)

    tool_records = msg.get("tool_records")
    if not isinstance(tool_records, list):
        raw_tc = str(msg.get("tool_calls_json") or "").strip()
        if raw_tc:
            try:
                parsed = json.loads(raw_tc)
                tool_records = parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                tool_records = []
        else:
            tool_records = []

    for gf in _extract_generated_files(tool_records):
        res = _upsert_artifact_version_locked(
            conn,
            chat_id=chat_id,
            title=gf["filename"],
            filename=gf["filename"],
            kind="file",
            lang="",
            source_kind="file",
            message_id=msg_id,
            turn_version_num=turn_ver,
            fence_idx=-1,
            attachment_id=gf["attachment_id"],
            content_text="",
            size_bytes=gf["size_bytes"],
            taint=max(msg_taint, gf["taint"]),
            now=now,
        )
        if res is not None:
            created.append(res)

    return created


def scan_message_artifacts(db: StudioDB, chat_id: str, message_id: str) -> List[Dict[str, Any]]:
    """Extract artifacts for one persisted assistant message (post-turn or post-edit hook)."""
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        row = conn.execute(
            "SELECT * FROM messages WHERE id = ? AND chat_id = ?",
            (str(message_id), str(chat_id)),
        ).fetchone()
        if row is None:
            return []
        msg = dict(row)
        db._hydrate_message_dicts(chat_id, [msg], parse_tools=True)
        conn.execute("BEGIN IMMEDIATE")
        try:
            created = _scan_single_message_locked(db, conn, str(chat_id), msg, now=now)
            msg_seq = int(msg.get("seq") or 0)
            if msg_seq > 0:
                conn.execute(
                    "UPDATE chats SET artifacts_scanned_seq = MAX(artifacts_scanned_seq, ?) WHERE id = ?",
                    (msg_seq, str(chat_id)),
                )
            conn.execute("COMMIT")
            return created
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def scan_chat_artifacts(db: StudioDB, chat_id: str) -> List[Dict[str, Any]]:
    """Lazily scan unscanned assistant messages (handles legacy chats on first panel open)."""
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        chat_row = conn.execute(
            "SELECT id, artifacts_scanned_seq FROM chats WHERE id = ?",
            (str(chat_id),),
        ).fetchone()
        if chat_row is None:
            raise ArtifactNotFoundError("Chat not found")
        scanned_seq = int(chat_row["artifacts_scanned_seq"] or 0)
        rows = conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND seq > ?
            ORDER BY seq ASC
            """,
            (str(chat_id), scanned_seq),
        ).fetchall()
        if not rows:
            return []
        msgs = [dict(r) for r in rows]
        db._hydrate_message_dicts(str(chat_id), msgs, parse_tools=True)
        max_seq = max(int(m.get("seq") or 0) for m in msgs)
        created: List[Dict[str, Any]] = []
        conn.execute("BEGIN IMMEDIATE")
        try:
            for msg in msgs:
                if str(msg.get("role") or "") == "assistant":
                    created.extend(_scan_single_message_locked(db, conn, str(chat_id), msg, now=now))
            conn.execute(
                "UPDATE chats SET artifacts_scanned_seq = MAX(artifacts_scanned_seq, ?) WHERE id = ?",
                (max_seq, str(chat_id)),
            )
            conn.execute("COMMIT")
            return created
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def list_artifacts(db: StudioDB, chat_id: str, *, auto_scan: bool = True) -> List[Dict[str, Any]]:
    if auto_scan:
        scan_chat_artifacts(db, chat_id)
    conn = db._get_conn()
    chat_row = conn.execute("SELECT id FROM chats WHERE id = ?", (str(chat_id),)).fetchone()
    if chat_row is None:
        raise ArtifactNotFoundError("Chat not found")
    rows = conn.execute(
        """
        SELECT a.*,
               av.version_num AS latest_version_num,
               av.source_kind AS latest_source_kind,
               av.message_id AS latest_message_id,
               av.attachment_id AS latest_attachment_id,
               av.sha256 AS latest_sha256,
               av.size_bytes AS latest_size_bytes,
               av.taint AS latest_taint,
               av.created_at AS latest_created_at
        FROM artifacts a
        LEFT JOIN artifact_versions av
          ON av.artifact_id = a.id AND av.version_num = a.head_version
        WHERE a.chat_id = ?
        ORDER BY a.pinned DESC, a.updated_at DESC
        """,
        (str(chat_id),),
    ).fetchall()
    items: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["pinned"] = bool(d.get("pinned"))
        d["head_version"] = int(d.get("head_version") or 0)
        d["latest_size_bytes"] = int(d.get("latest_size_bytes") or 0)
        d["latest_taint"] = clamp_taint(d.get("latest_taint", 0))
        items.append(d)
    return items


def get_artifact_detail(db: StudioDB, chat_id: str, artifact_id: str) -> Dict[str, Any]:
    conn = db._get_conn()
    row = conn.execute(
        "SELECT * FROM artifacts WHERE id = ? AND chat_id = ?",
        (str(artifact_id), str(chat_id)),
    ).fetchone()
    if row is None:
        raise ArtifactNotFoundError("Artifact not found")
    out = dict(row)
    out["pinned"] = bool(out.get("pinned"))
    out["head_version"] = int(out.get("head_version") or 0)
    vers = conn.execute(
        """
        SELECT id, artifact_id, version_num, source_kind, message_id, turn_version_num,
               fence_idx, attachment_id, sha256, size_bytes, taint, created_at
        FROM artifact_versions
        WHERE artifact_id = ?
        ORDER BY version_num ASC
        """,
        (str(artifact_id),),
    ).fetchall()
    out["versions"] = [dict(v) for v in vers]
    return out


def get_artifact_version(
    db: StudioDB, chat_id: str, artifact_id: str, version_num: int
) -> Dict[str, Any]:
    conn = db._get_conn()
    art = conn.execute(
        "SELECT * FROM artifacts WHERE id = ? AND chat_id = ?",
        (str(artifact_id), str(chat_id)),
    ).fetchone()
    if art is None:
        raise ArtifactNotFoundError("Artifact not found")
    vrow = conn.execute(
        "SELECT * FROM artifact_versions WHERE artifact_id = ? AND version_num = ?",
        (str(artifact_id), int(version_num)),
    ).fetchone()
    if vrow is None:
        raise ArtifactNotFoundError("Artifact version not found")
    out = dict(vrow)
    out["title"] = str(art["title"])
    out["filename"] = str(art["filename"])
    out["kind"] = str(art["kind"])
    out["lang"] = str(art["lang"])
    out["head_version"] = int(art["head_version"] or 0)
    out["pinned"] = bool(art["pinned"])
    out["taint"] = clamp_taint(out.get("taint", 0))
    if out.get("source_kind") == "file" and out.get("attachment_id"):
        att = db.get_attachment(str(out["attachment_id"]), include_blob=False)
        if att is not None:
            out["filename"] = out["filename"] or sanitize_filename(str(att.get("filename") or ""))
            out["mime_type"] = str(att.get("mime_type") or "application/octet-stream")
            out["download_url"] = f"/api/attachments/{out['attachment_id']}"
    return out


def get_artifact_raw_bytes(
    db: StudioDB, chat_id: str, artifact_id: str, version_num: int
) -> Tuple[bytes, str]:
    """Return (raw_bytes, safe_download_filename) for safe attachment download."""
    ver = get_artifact_version(db, chat_id, artifact_id, version_num)
    if ver.get("source_kind") == "file" and ver.get("attachment_id"):
        att = db.get_attachment(str(ver["attachment_id"]), include_blob=True)
        if att is None:
            raise ArtifactNotFoundError("Referenced file attachment not found")
        blob = att.get("blob") or b""
        fname = sanitize_filename(ver.get("filename") or str(att.get("filename") or "artifact.bin"), "artifact.bin")
        return bytes(blob), fname

    text = str(ver.get("content_text") or "")
    ext = _guess_extension(ver.get("lang", ""), ver.get("kind", "code"))
    fallback = f"{sanitize_filename(ver.get('title') or 'artifact', 'artifact')}{ext}"
    if "." in sanitize_filename(ver.get("filename") or "", ""):
        fname = sanitize_filename(ver["filename"], fallback)
    else:
        fname = sanitize_filename(fallback, "artifact.txt")
    return text.encode("utf-8"), fname


def _guess_extension(lang: str, kind: str) -> str:
    if kind == "mermaid":
        return ".mmd"
    if kind == "chart":
        return ".json"
    mapping = {
        "python": ".py",
        "py": ".py",
        "javascript": ".js",
        "js": ".js",
        "typescript": ".ts",
        "ts": ".ts",
        "tsx": ".tsx",
        "jsx": ".jsx",
        "html": ".html",
        "css": ".css",
        "json": ".json",
        "yaml": ".yaml",
        "yml": ".yml",
        "toml": ".toml",
        "markdown": ".md",
        "md": ".md",
        "sql": ".sql",
        "bash": ".sh",
        "sh": ".sh",
        "powershell": ".ps1",
        "ps1": ".ps1",
        "rust": ".rs",
        "rs": ".rs",
        "go": ".go",
        "c": ".c",
        "cpp": ".cpp",
        "svg": ".svg",
        "xml": ".xml",
        "csv": ".csv",
    }
    return mapping.get((lang or "").strip().lower(), ".txt")


def pin_fence_artifact(
    db: StudioDB,
    chat_id: str,
    message_id: str,
    fence_idx: int,
    *,
    title: Optional[str] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Manually pin any fenced code/diagram block from a message as an artifact."""
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        row = conn.execute(
            "SELECT * FROM messages WHERE id = ? AND chat_id = ?",
            (str(message_id), str(chat_id)),
        ).fetchone()
        if row is None:
            raise ArtifactNotFoundError("Message not found")
        msg = dict(row)
        db._hydrate_message_dicts(str(chat_id), [msg], parse_tools=False)
        blocks = parse_fenced_blocks(str(msg.get("content") or ""))
        target = next((b for b in blocks if b["fence_idx"] == int(fence_idx)), None)
        if target is None:
            raise ArtifactNotFoundError(f"Code block fence_idx={fence_idx} not found in message")
        code_text, size_bytes, _ = _truncate_text_bytes(str(target["code"]))
        msg_taint = max(clamp_taint(msg.get("taint", 0)), clamp_taint(msg.get("ctx_taint", 0)))
        eff_filename = sanitize_filename(filename or target["filename"], fallback="") if (filename or target["filename"]) else ""
        eff_title = (str(title).strip() if title else "") or _default_title(
            target["kind"], target["lang"], eff_filename, target["fence_idx"]
        )
        turn_ver = _active_turn_version_num(conn, str(chat_id), str(message_id))

        conn.execute("BEGIN IMMEDIATE")
        try:
            # If already extracted from this exact fence, just pin it and return it.
            existing = conn.execute(
                """
                SELECT av.artifact_id, av.version_num
                FROM artifact_versions av
                JOIN artifacts a ON a.id = av.artifact_id
                WHERE a.chat_id = ? AND av.message_id = ? AND av.source_kind = 'fence' AND av.fence_idx = ?
                ORDER BY av.version_num DESC LIMIT 1
                """,
                (str(chat_id), str(message_id), int(fence_idx)),
            ).fetchone()
            if existing is not None:
                art_id = str(existing["artifact_id"])
                conn.execute(
                    "UPDATE artifacts SET pinned = 1, title = ?, updated_at = ? WHERE id = ?",
                    (eff_title[:200], now, art_id),
                )
                conn.execute("COMMIT")
                return get_artifact_detail(db, chat_id, art_id)

            res = _upsert_artifact_version_locked(
                conn,
                chat_id=str(chat_id),
                title=eff_title,
                filename=eff_filename,
                kind=target["kind"],
                lang=target["lang"],
                source_kind="fence",
                message_id=str(message_id),
                turn_version_num=turn_ver,
                fence_idx=int(fence_idx),
                attachment_id=None,
                content_text=code_text,
                size_bytes=size_bytes,
                taint=msg_taint,
                pinned=1,
                now=now,
                allow_dedupe_by_source=False,
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    assert res is not None
    return get_artifact_detail(db, chat_id, res["artifact_id"])


def create_user_edit_version(
    db: StudioDB,
    chat_id: str,
    artifact_id: str,
    *,
    base_version: int,
    content_text: str,
) -> Dict[str, Any]:
    """Create a user-edited version with optimistic concurrency check (409 on mismatch)."""
    text, size_bytes, _ = _truncate_text_bytes(str(content_text))
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            art = conn.execute(
                "SELECT * FROM artifacts WHERE id = ? AND chat_id = ?",
                (str(artifact_id), str(chat_id)),
            ).fetchone()
            if art is None:
                conn.execute("ROLLBACK")
                raise ArtifactNotFoundError("Artifact not found")
            head_v = int(art["head_version"] or 0)
            if int(base_version) != head_v:
                conn.execute("ROLLBACK")
                raise ArtifactConflictError(
                    f"Version conflict: base_version={base_version}, current head_version={head_v}"
                )
            base_row = conn.execute(
                "SELECT taint, message_id, turn_version_num FROM artifact_versions WHERE artifact_id = ? AND version_num = ?",
                (str(artifact_id), head_v),
            ).fetchone()
            # Security invariant: edit ALWAYS inherits max taint of the base version!
            max_taint_row = conn.execute(
                "SELECT COALESCE(MAX(taint), 0) AS mt FROM artifact_versions WHERE artifact_id = ?",
                (str(artifact_id),),
            ).fetchone()
            base_taint = clamp_taint(base_row["taint"]) if base_row else 0
            eff_taint = max(base_taint, clamp_taint(max_taint_row["mt"]) if max_taint_row else 0)
            base_msg_id = base_row["message_id"] if base_row else None
            base_turn_ver = int(base_row["turn_version_num"] or 0) if base_row else 0
            new_v = head_v + 1
            sha = _sha256_text(text)
            ver_id = uuid.uuid4().hex
            conn.execute(
                """
                INSERT INTO artifact_versions (
                    id, artifact_id, version_num, source_kind, message_id,
                    turn_version_num, fence_idx, attachment_id, content_text,
                    sha256, size_bytes, taint, created_at
                ) VALUES (?, ?, ?, 'edit', ?, ?, -1, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    ver_id,
                    str(artifact_id),
                    new_v,
                    base_msg_id,
                    base_turn_ver,
                    text,
                    sha,
                    size_bytes,
                    eff_taint,
                    now,
                ),
            )
            conn.execute(
                "UPDATE artifacts SET head_version = ?, updated_at = ? WHERE id = ?",
                (new_v, now, str(artifact_id)),
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return get_artifact_version(db, chat_id, artifact_id, new_v)


def compute_unified_diff(
    db: StudioDB,
    chat_id: str,
    artifact_id: str,
    from_version: int,
    to_version: int,
) -> Dict[str, Any]:
    """Return structured unified diff lines (enforces MAX_DIFF_LINES_PER_SIDE -> 413)."""
    v_from = get_artifact_version(db, chat_id, artifact_id, int(from_version))
    v_to = get_artifact_version(db, chat_id, artifact_id, int(to_version))
    a_text = str(v_from.get("content_text") or "")
    b_text = str(v_to.get("content_text") or "")
    a_lines = a_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    b_lines = b_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    if len(a_lines) > MAX_DIFF_LINES_PER_SIDE or len(b_lines) > MAX_DIFF_LINES_PER_SIDE:
        raise ArtifactTooLargeError(
            f"Diff exceeds {MAX_DIFF_LINES_PER_SIDE} lines per side ({len(a_lines)} vs {len(b_lines)})"
        )

    diff_iter = difflib.unified_diff(
        a_lines,
        b_lines,
        fromfile=f"v{int(from_version)}",
        tofile=f"v{int(to_version)}",
        lineterm="",
        n=3,
    )
    rows: List[Dict[str, Any]] = []
    add_count = 0
    del_count = 0
    old_ln = 0
    new_ln = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for line in diff_iter:
        if line.startswith("---") or line.startswith("+++"):
            continue
        if line.startswith("@@"):
            m = hunk_re.match(line)
            if m:
                old_ln = int(m.group(1))
                new_ln = int(m.group(2))
            rows.append({"op": "hunk", "old_line": None, "new_line": None, "text": line})
        elif line.startswith("+"):
            add_count += 1
            rows.append({"op": "add", "old_line": None, "new_line": new_ln, "text": line[1:]})
            new_ln += 1
        elif line.startswith("-"):
            del_count += 1
            rows.append({"op": "del", "old_line": old_ln, "new_line": None, "text": line[1:]})
            old_ln += 1
        else:
            text_part = line[1:] if line.startswith(" ") else line
            rows.append({"op": "equal", "old_line": old_ln, "new_line": new_ln, "text": text_part})
            old_ln += 1
            new_ln += 1
    return {
        "artifact_id": str(artifact_id),
        "from_version": int(from_version),
        "to_version": int(to_version),
        "added": add_count,
        "deleted": del_count,
        "lines": rows,
    }


def patch_artifact(
    db: StudioDB,
    chat_id: str,
    artifact_id: str,
    *,
    title: Optional[str] = None,
    pinned: Optional[bool] = None,
    merge_into_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Rename, pin/unpin, or merge this artifact's versions into another artifact."""
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            src = conn.execute(
                "SELECT * FROM artifacts WHERE id = ? AND chat_id = ?",
                (str(artifact_id), str(chat_id)),
            ).fetchone()
            if src is None:
                conn.execute("ROLLBACK")
                raise ArtifactNotFoundError("Artifact not found")

            if merge_into_id:
                target_id = str(merge_into_id).strip()
                if target_id == str(artifact_id):
                    conn.execute("ROLLBACK")
                    raise ArtifactValidationError("Cannot merge an artifact into itself")
                dst = conn.execute(
                    "SELECT * FROM artifacts WHERE id = ? AND chat_id = ?",
                    (target_id, str(chat_id)),
                ).fetchone()
                if dst is None:
                    conn.execute("ROLLBACK")
                    raise ArtifactNotFoundError("Target artifact for merge not found")
                dst_head = int(dst["head_version"] or 0)
                src_vers = conn.execute(
                    "SELECT * FROM artifact_versions WHERE artifact_id = ? ORDER BY version_num ASC",
                    (str(artifact_id),),
                ).fetchall()
                next_v = dst_head
                for sv in src_vers:
                    next_v += 1
                    conn.execute(
                        "UPDATE artifact_versions SET artifact_id = ?, version_num = ? WHERE id = ?",
                        (target_id, next_v, str(sv["id"])),
                    )
                new_pin = 1 if (int(dst["pinned"] or 0) or int(src["pinned"] or 0)) else 0
                conn.execute(
                    "UPDATE artifacts SET head_version = ?, pinned = ?, updated_at = ? WHERE id = ?",
                    (next_v, new_pin, now, target_id),
                )
                conn.execute("DELETE FROM artifacts WHERE id = ?", (str(artifact_id),))
                conn.execute("COMMIT")
                return get_artifact_detail(db, chat_id, target_id)

            updates: List[str] = ["updated_at = ?"]
            params: List[Any] = [now]
            if title is not None:
                clean_title = str(title).replace("\r", "").replace("\n", "").strip()[:200]
                if not clean_title:
                    conn.execute("ROLLBACK")
                    raise ArtifactValidationError("title cannot be empty")
                updates.append("title = ?")
                params.append(clean_title)
            if pinned is not None:
                updates.append("pinned = ?")
                params.append(1 if pinned else 0)
            params.extend([str(artifact_id), str(chat_id)])
            conn.execute(
                f"UPDATE artifacts SET {', '.join(updates)} WHERE id = ? AND chat_id = ?",
                params,
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return get_artifact_detail(db, chat_id, artifact_id)


def delete_artifact(db: StudioDB, chat_id: str, artifact_id: str) -> bool:
    """Delete an artifact record (and its version rows), leaving the source message untouched."""
    with db.write_operation_lock():
        conn = db._get_conn()
        cur = conn.execute(
            "DELETE FROM artifacts WHERE id = ? AND chat_id = ?",
            (str(artifact_id), str(chat_id)),
        )
        return cur.rowcount > 0


def artifact_to_draft(
    db: StudioDB,
    chat_id: str,
    artifact_id: str,
    *,
    version_num: Optional[int] = None,
) -> Dict[str, Any]:
    """Promote an artifact version to a composer draft attachment while preserving taint."""
    if version_num is None:
        detail = get_artifact_detail(db, chat_id, artifact_id)
        target_ver = int(detail["head_version"] or 1)
    else:
        target_ver = int(version_num)

    ver = get_artifact_version(db, chat_id, artifact_id, target_ver)
    raw_bytes, safe_name = get_artifact_raw_bytes(db, chat_id, artifact_id, target_ver)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    # Security invariant: record blob taint BEFORE returning draft so send path inherits max(taint, 3).
    eff_taint = db.record_blob_taint(sha, max(TAINT_ATTACHMENT, clamp_taint(ver.get("taint", 0))))
    mime, _ = mimetypes.guess_type(safe_name)
    mime_type = mime or "text/plain"
    if ver.get("source_kind") != "file":
        text = raw_bytes.decode("utf-8", errors="replace")
    else:
        text = raw_bytes.decode("utf-8", errors="replace") if mime_type.startswith("text/") else ""

    att = db.create_attachment(
        filename=safe_name,
        mime_type=mime_type,
        kind="document",
        size_bytes=len(raw_bytes),
        sha256=sha,
        extracted_text=text[:65536],
        full_text=text,
        blob=raw_bytes,
        chat_id=None,
        message_id=None,
        taint=eff_taint,
    )
    out = {k: v for k, v in att.items() if k != "blob"}
    out["taint"] = eff_taint
    out["extracted_chars"] = len(str(out.get("extracted_text") or ""))
    out["source_artifact_id"] = str(artifact_id)
    out["source_version_num"] = target_ver
    return out
