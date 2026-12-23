"""SQLite WAL + FTS5 storage layer for MegaSlot Studio Chat (pure stdlib)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from studio.memory_bank import clamp_taint, redact_secrets

VALID_EFFORTS = ("none", "low", "high", "max", "persist")
VALID_WEB_MODES = ("off", "auto", "tinyfish", "ddg")


class CompactionBusyError(Exception):
    """Raised when an active compaction job already exists for a chat."""


class PlanConflictError(Exception):
    """Raised when a rollback plan token no longer matches live DB state."""

    def __init__(self, preview: Dict[str, Any]) -> None:
        super().__init__("Rollback plan changed")
        self.preview = preview

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    pinned_summary TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    header_effort TEXT NOT NULL DEFAULT 'high',
    current_effort TEXT NOT NULL DEFAULT 'high',
    temperature REAL NOT NULL DEFAULT 0.6,
    max_runtime_s REAL NOT NULL DEFAULT 0,
    web_mode TEXT NOT NULL DEFAULT 'auto',
    web_tools_ever_enabled INTEGER NOT NULL DEFAULT 0,
    system_prompt TEXT NOT NULL DEFAULT '',
    title_source TEXT NOT NULL DEFAULT 'heuristic',
    pinned INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    project_id TEXT DEFAULT NULL,
    parent_chat_id TEXT DEFAULT NULL,
    branch_from_msg_id TEXT DEFAULT NULL,
    history_rev INTEGER NOT NULL DEFAULT 0,
    context_header TEXT NOT NULL DEFAULT '',
    active_epoch_id TEXT DEFAULT NULL,
    compaction_enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    parent_id TEXT,
    origin_message_id TEXT NOT NULL DEFAULT '',
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    reasoning_content TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '',
    effort_used TEXT NOT NULL DEFAULT '',
    think_tokens INTEGER NOT NULL DEFAULT 0,
    answer_tokens INTEGER NOT NULL DEFAULT 0,
    think_ms REAL NOT NULL DEFAULT 0,
    tool_ms REAL NOT NULL DEFAULT 0,
    total_ms REAL NOT NULL DEFAULT 0,
    decode_tps REAL NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    memory_tail TEXT NOT NULL DEFAULT '',
    taint INTEGER NOT NULL DEFAULT 0,
    ctx_taint INTEGER NOT NULL DEFAULT 0,
    blob_sha TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
    bank TEXT NOT NULL DEFAULT 'project_l3',
    entity_key TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source_url TEXT NOT NULL DEFAULT '',
    source_domain TEXT NOT NULL DEFAULT '',
    source_chat_id TEXT DEFAULT NULL,
    source_message_id TEXT DEFAULT NULL,
    origin TEXT NOT NULL DEFAULT 'user_explicit',
    tier TEXT NOT NULL DEFAULT 'C',
    status TEXT NOT NULL DEFAULT 'proposed',
    badge TEXT NOT NULL DEFAULT '',
    instruct TEXT NOT NULL DEFAULT 'false',
    probation INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    ttl_days INTEGER DEFAULT NULL,
    expires_at REAL DEFAULT NULL,
    simhash TEXT NOT NULL DEFAULT '',
    corroborating_domains_json TEXT NOT NULL DEFAULT '[]',
    conflicts_with_id TEXT DEFAULT NULL,
    reason TEXT NOT NULL DEFAULT '',
    taint INTEGER NOT NULL DEFAULT 0,
    evidence_quote TEXT NOT NULL DEFAULT '',
    valid_from REAL DEFAULT NULL,
    valid_to REAL DEFAULT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS epochs (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL,
    parent_id TEXT DEFAULT NULL,
    cut_seq INTEGER NOT NULL,
    cut_message_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'building',
    header_effort TEXT NOT NULL DEFAULT 'high',
    prefix_sha TEXT NOT NULL DEFAULT '',
    rendered_prefix TEXT NOT NULL DEFAULT '',
    items_json TEXT NOT NULL DEFAULT '[]',
    overflow_count INTEGER NOT NULL DEFAULT 0,
    ctx_taint INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS epoch_ops (
    epoch_id TEXT NOT NULL,
    ord INTEGER NOT NULL,
    op TEXT NOT NULL,
    item_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    src_seq INTEGER NOT NULL DEFAULT 0,
    quote TEXT NOT NULL DEFAULT '',
    taint INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(epoch_id, ord)
);

CREATE TABLE IF NOT EXISTS compaction_jobs (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL,
    base_epoch_id TEXT DEFAULT NULL,
    expected_last_seq INTEGER NOT NULL DEFAULT 0,
    expected_history_rev INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_audit (
    id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target_id TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS blob_taint (
    sha256 TEXT PRIMARY KEY,
    taint INTEGER NOT NULL,
    first_seen_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_candidates (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
    topic_key TEXT NOT NULL,
    root_domain TEXT NOT NULL,
    source_url TEXT NOT NULL DEFAULT '',
    source_message_id TEXT DEFAULT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    simhash TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS attachments (
    id TEXT PRIMARY KEY,
    chat_id TEXT,
    message_id TEXT,
    sort_order INTEGER NOT NULL DEFAULT 0,
    filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    kind TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    extracted_text TEXT NOT NULL DEFAULT '',
    blob BLOB,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS studio_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_chat_seq ON messages(chat_id, seq);
CREATE INDEX IF NOT EXISTS idx_chats_order ON chats(archived, pinned DESC, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_attachments_chat ON attachments(chat_id);
CREATE INDEX IF NOT EXISTS idx_memories_project_status ON memories(project_id, status, bank, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_entity ON memories(project_id, entity_key, status);
CREATE INDEX IF NOT EXISTS idx_memcand_topic ON memory_candidates(project_id, topic_key);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    reasoning_content,
    chat_id UNINDEXED,
    message_id UNINDEXED
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_vocab USING fts5vocab(messages_fts, 'row');

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    DELETE FROM messages_fts WHERE message_id = old.id;
END;

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    title,
    content,
    entity_key,
    evidence_quote,
    project_id UNINDEXED,
    memory_id UNINDEXED
);

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memories_fts WHERE memory_id = old.id;
END;
"""

_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-z_\u00C0-\u024F]+")


def _build_fts_query(raw: str) -> str:
    """Convert arbitrary user search text into a safe FTS5 MATCH query."""
    tokens = _FTS_TOKEN_RE.findall(raw or "")
    if not tokens:
        return ""
    # Prefix-match each alphanumeric token so partial words match instantly.
    parts = [f'"{tok}"*' for tok in tokens[:12]]
    return " ".join(parts)


def _auto_title(text: str, max_len: int = 96) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return "New Chat"
    if len(clean) <= max_len:
        return clean
    clipped = clean[: max_len - 1].rsplit(" ", 1)[0]
    if len(clipped) < 16:
        clipped = clean[: max_len - 1]
    return clipped.rstrip(".,;:-") + "…"


def _sanitize_filename(title: str, chat_id: str, ext: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (title or "").strip()).strip("-._")
    if not slug:
        slug = f"chat-{chat_id[:8]}"
    return f"{slug[:60]}.{ext}"


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return dict(row)


class StudioDB:
    """Thread-safe SQLite database with WAL journaling and FTS5 message search."""

    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conns: List[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._closed = False
        self._fts_version = 1
        self._vocab_index: Any = None
        try:
            self._init_schema()
            self.recover_incomplete_compaction_jobs()
        except Exception:
            self.close()
            raise

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        self._local.conn = conn
        with self._conn_lock:
            self._conns.append(conn)
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            conn = self._get_conn()
            conn.executescript(_SCHEMA_SQL)
            # Forward-compatible migration check if DB existed without project_id.
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(chats)").fetchall()
            }
            if "project_id" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN project_id TEXT DEFAULT NULL;")
            if "max_runtime_s" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN max_runtime_s REAL NOT NULL DEFAULT 0;")
            if "web_mode" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN web_mode TEXT NOT NULL DEFAULT 'off';")
            if "web_tools_ever_enabled" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN web_tools_ever_enabled INTEGER NOT NULL DEFAULT 0;")
            if "parent_chat_id" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN parent_chat_id TEXT DEFAULT NULL;")
            if "branch_from_msg_id" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN branch_from_msg_id TEXT DEFAULT NULL;")
            if "history_rev" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN history_rev INTEGER NOT NULL DEFAULT 0;")
            if "context_header" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN context_header TEXT NOT NULL DEFAULT '';")
            if "active_epoch_id" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN active_epoch_id TEXT DEFAULT NULL;")
            if "compaction_enabled" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN compaction_enabled INTEGER NOT NULL DEFAULT 1;")
            if "title_source" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN title_source TEXT NOT NULL DEFAULT 'heuristic';")
            msg_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if msg_cols and "tool_calls_json" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_calls_json TEXT NOT NULL DEFAULT '';")
            if msg_cols and "memory_tail" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN memory_tail TEXT NOT NULL DEFAULT '';")
            if msg_cols and "origin_message_id" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN origin_message_id TEXT NOT NULL DEFAULT '';")
            if msg_cols and "taint" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN taint INTEGER NOT NULL DEFAULT 0;")
            if msg_cols and "ctx_taint" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN ctx_taint INTEGER NOT NULL DEFAULT 0;")
            if msg_cols and "blob_sha" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN blob_sha TEXT NOT NULL DEFAULT '';")
            if msg_cols and "tool_ms" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_ms REAL NOT NULL DEFAULT 0;")
            if msg_cols and "total_ms" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN total_ms REAL NOT NULL DEFAULT 0;")
            if msg_cols:
                conn.execute("UPDATE messages SET origin_message_id = id WHERE origin_message_id = '';")
            mem_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            if mem_cols and "taint" not in mem_cols:
                conn.execute("ALTER TABLE memories ADD COLUMN taint INTEGER NOT NULL DEFAULT 0;")
            if mem_cols and "evidence_quote" not in mem_cols:
                conn.execute("ALTER TABLE memories ADD COLUMN evidence_quote TEXT NOT NULL DEFAULT '';")
            if mem_cols and "valid_from" not in mem_cols:
                conn.execute("ALTER TABLE memories ADD COLUMN valid_from REAL DEFAULT NULL;")
            if mem_cols and "valid_to" not in mem_cols:
                conn.execute("ALTER TABLE memories ADD COLUMN valid_to REAL DEFAULT NULL;")
            if mem_cols:
                conn.execute("UPDATE memories SET valid_from = created_at WHERE valid_from IS NULL;")
            att_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(attachments)").fetchall()
            }
            if att_cols and "sort_order" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0;")
            cand_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(memory_candidates)").fetchall()
            }
            if cand_cols and "source_message_id" not in cand_cols:
                conn.execute("ALTER TABLE memory_candidates ADD COLUMN source_message_id TEXT DEFAULT NULL;")
            # Post-migration indexes (safe on legacy DBs that lacked migrated columns).
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chats_project ON chats(project_id, archived, pinned DESC, updated_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_attachments_msg ON attachments(message_id, sort_order, created_at);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_origin ON messages(origin_message_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_src_msg ON memories(source_message_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_valid ON memories(project_id, valid_from, valid_to);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_epochs_chat_cut ON epochs(chat_id, cut_seq);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_compaction_jobs_chat ON compaction_jobs(chat_id, updated_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memory_audit_target ON memory_audit(target_id, ts DESC);")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_compaction_job "
                "ON compaction_jobs(chat_id) WHERE state NOT IN ('done', 'failed');"
            )
            # Backfill sanitized memories_fts entries for any pre-M3 rows missing from FTS.
            self._sync_missing_memories_fts(conn)
            # One-time migration v2: close FTS secret leak (triggers, re-index via _index_message,
            # redact existing titles, and backfill title_source).
            uv_row = conn.execute("PRAGMA user_version;").fetchone()
            user_ver = int(uv_row[0]) if uv_row else 0
            if user_ver < 2:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute("DROP TRIGGER IF EXISTS messages_ai;")
                    conn.execute("DROP TRIGGER IF EXISTS messages_au;")
                    conn.execute("DROP TABLE IF EXISTS messages_vocab;")
                    conn.execute("DROP TABLE IF EXISTS messages_fts;")
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE messages_fts USING fts5(
                            content,
                            reasoning_content,
                            chat_id UNINDEXED,
                            message_id UNINDEXED
                        );
                        """
                    )
                    conn.execute(
                        "CREATE VIRTUAL TABLE messages_vocab USING fts5vocab(messages_fts, 'row');"
                    )
                    all_msgs = conn.execute(
                        "SELECT id, chat_id, content, reasoning_content FROM messages"
                    ).fetchall()
                    for m in all_msgs:
                        self._index_message(
                            conn,
                            str(m["id"]),
                            str(m["chat_id"]),
                            str(m["content"] or ""),
                            str(m["reasoning_content"] or ""),
                        )
                    all_chats = conn.execute("SELECT id, title FROM chats").fetchall()
                    for ch in all_chats:
                        cid_m = str(ch["id"])
                        orig_title = str(ch["title"] or "")
                        safe_title = redact_secrets(orig_title)
                        first_u = conn.execute(
                            "SELECT content FROM messages WHERE chat_id = ? AND role = 'user' ORDER BY seq ASC LIMIT 1",
                            (cid_m,),
                        ).fetchone()
                        is_heur = orig_title == "New Chat"
                        if not is_heur and first_u is not None:
                            fu_raw = str(first_u["content"] or "")
                            fu_safe = redact_secrets(fu_raw)
                            heur_candidates = {
                                _auto_title(fu_raw, 48),
                                _auto_title(fu_safe, 48),
                                _auto_title(fu_raw, 96),
                                _auto_title(fu_safe, 96),
                            }
                            if orig_title in heur_candidates or safe_title in heur_candidates:
                                is_heur = True
                        new_src = "heuristic" if is_heur else "user"
                        conn.execute(
                            "UPDATE chats SET title = ?, title_source = ? WHERE id = ?",
                            (safe_title, new_src, cid_m),
                        )
                    conn.execute("PRAGMA user_version = 2;")
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise

    @staticmethod
    def _index_message(
        conn: sqlite3.Connection,
        message_id: str,
        chat_id: str,
        content: str,
        reasoning: str = "",
    ) -> None:
        """Single authorized writer to messages_fts: always redacts secrets."""
        conn.execute("DELETE FROM messages_fts WHERE message_id = ?", (message_id,))
        conn.execute(
            "INSERT INTO messages_fts(content, reasoning_content, chat_id, message_id) VALUES (?, ?, ?, ?)",
            (
                redact_secrets(str(content or "")),
                redact_secrets(str(reasoning or "")),
                chat_id,
                message_id,
            ),
        )

    def get_vocab_index(self) -> Any:
        if self._vocab_index is None:
            from studio.search import VocabIndex

            self._vocab_index = VocabIndex()
        return self._vocab_index

    def fts_version(self) -> int:
        return self._fts_version

    def _bump_fts_version(self) -> None:
        self._fts_version += 1

    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Close all tracked SQLite connections (safe for Windows temp cleanup)."""
        self._closed = True
        vi = self._vocab_index
        if vi is not None:
            try:
                vi.wait_idle(timeout=2.0)
            except Exception:
                pass
        with self._conn_lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")

    def create_chat(
        self,
        title: str = "New Chat",
        system_prompt: str = "",
        header_effort: str = "high",
        current_effort: Optional[str] = None,
        temperature: float = 0.6,
        max_runtime_s: float = 0.0,
        project_id: Optional[str] = None,
        web_mode: str = "auto",
    ) -> Dict[str, Any]:
        norm_header = (header_effort or "high").strip().lower()
        if norm_header not in VALID_EFFORTS:
            raise ValueError(f"Invalid header_effort: {header_effort!r}")
        norm_current = (current_effort or norm_header).strip().lower()
        if norm_current not in VALID_EFFORTS:
            raise ValueError(f"Invalid current_effort: {current_effort!r}")
        norm_web = (web_mode or "auto").strip().lower()
        if norm_web not in VALID_WEB_MODES:
            raise ValueError(f"Invalid web_mode: {web_mode!r}")
        temp = max(0.0, min(2.0, float(temperature)))
        max_rt = float(max_runtime_s or 0.0)
        if not (0.0 <= max_rt <= 86400.0):
            raise ValueError("max_runtime_s must be between 0 and 86400")
        clean_title = (title or "New Chat").strip() or "New Chat"
        title_source = "heuristic" if clean_title == "New Chat" else "user"
        chat_id = uuid.uuid4().hex
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO chats (
                    id, title, title_source, created_at, updated_at,
                    header_effort, current_effort, temperature, max_runtime_s,
                    web_mode, system_prompt, pinned, archived, project_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
                """,
                (
                    chat_id,
                    clean_title[:200],
                    title_source,
                    now,
                    now,
                    norm_header,
                    norm_current,
                    temp,
                    max_rt,
                    norm_web,
                    str(system_prompt or ""),
                    project_id,
                ),
            )
            row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        out = _row_to_dict(row)
        assert out is not None
        out["message_count"] = 0
        out["snippet"] = ""
        out["matched_message_id"] = None
        out["project_name"] = ""
        if out.get("project_id"):
            p = self.get_project(str(out["project_id"]))
            if p:
                out["project_name"] = p["name"]
        return out

    def create_project(
        self,
        name: str,
        description: str = "",
        pinned_summary: str = "",
    ) -> Dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Project name cannot be empty")
        proj_id = uuid.uuid4().hex
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO projects (id, name, description, pinned_summary, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    proj_id,
                    clean_name[:120],
                    str(description or "").strip()[:500],
                    str(pinned_summary or "").strip()[:2000],
                    now,
                    now,
                ),
            )
        out = self.get_project(proj_id)
        assert out is not None
        return out

    def list_projects(self) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        now = time.time()
        rows = conn.execute(
            """
            SELECT
                p.*,
                (SELECT COUNT(*) FROM chats c WHERE c.project_id = p.id AND c.archived = 0) AS chat_count,
                (SELECT COUNT(*) FROM memories m
                    WHERE m.project_id = p.id AND m.status = 'active'
                      AND (m.expires_at IS NULL OR m.expires_at >= ?)) AS memory_count,
                (SELECT COUNT(*) FROM memories m
                    WHERE m.project_id = p.id AND m.status IN ('proposed', 'conflict_review')) AS proposed_count
            FROM projects p
            ORDER BY p.updated_at DESC, p.created_at DESC
            """,
            (now,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        now = time.time()
        row = conn.execute(
            """
            SELECT
                p.*,
                (SELECT COUNT(*) FROM chats c WHERE c.project_id = p.id AND c.archived = 0) AS chat_count,
                (SELECT COUNT(*) FROM memories m
                    WHERE m.project_id = p.id AND m.status = 'active'
                      AND (m.expires_at IS NULL OR m.expires_at >= ?)) AS memory_count,
                (SELECT COUNT(*) FROM memories m
                    WHERE m.project_id = p.id AND m.status IN ('proposed', 'conflict_review')) AS proposed_count
            FROM projects p
            WHERE p.id = ?
            """,
            (now, project_id),
        ).fetchone()
        return _row_to_dict(row)

    def update_project(self, project_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {"name", "description", "pinned_summary"}
        updates: List[str] = []
        params: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "name":
                clean = str(v or "").strip()
                if not clean:
                    raise ValueError("Project name cannot be empty")
                updates.append("name = ?")
                params.append(clean[:120])
            elif k == "description":
                updates.append("description = ?")
                params.append(str(v or "").strip()[:500])
            elif k == "pinned_summary":
                updates.append("pinned_summary = ?")
                params.append(str(v or "").strip()[:2000])
        with self._write_lock:
            conn = self._get_conn()
            if conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone() is None:
                return None
            if updates:
                updates.append("updated_at = ?")
                params.append(time.time())
                params.append(project_id)
                conn.execute(f"UPDATE projects SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> bool:
        """Delete project & its memories, detaching chats safely to free standalone chats."""
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("UPDATE chats SET project_id = NULL WHERE project_id = ?", (project_id,))
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return cur.rowcount > 0

    def list_chats(
        self,
        q: str = "",
        include_archived: bool = False,
        project_filter: str = "all",
    ) -> List[Dict[str, Any]]:
        query = (q or "").strip()
        conn = self._get_conn()
        clauses: List[str] = []
        filter_params: List[Any] = []
        if not include_archived:
            clauses.append("c.archived = 0")
        pf = (project_filter or "all").strip()
        if pf == "free":
            clauses.append("c.project_id IS NULL")
        elif pf and pf != "all":
            clauses.append("c.project_id = ?")
            filter_params.append(pf)
        where_extra = ("AND " + " AND ".join(clauses)) if clauses else ""

        if not query:
            rows = conn.execute(
                f"""
                SELECT
                    c.*,
                    COALESCE(p.name, '') AS project_name,
                    (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count,
                    '' AS snippet,
                    NULL AS matched_message_id
                FROM chats c
                LEFT JOIN projects p ON p.id = c.project_id
                WHERE 1=1 {where_extra}
                ORDER BY c.pinned DESC, c.updated_at DESC
                """,
                filter_params,
            ).fetchall()
            return [dict(r) for r in rows]

        from studio.search import search_chats

        scope = pf if pf in ("all", "free") or pf else "all"
        sr = search_chats(self, query, scope=scope, limit=200, include_archived=include_archived)
        out: List[Dict[str, Any]] = []
        for item in sr.get("results") or []:
            chat_row = self.get_chat(str(item["chat_id"]), include_messages=False)
            if chat_row is None:
                continue
            hits = item.get("hits") or []
            first_hit = hits[0] if hits else None
            raw_snip = str(first_hit.get("snippet") or "") if first_hit else ""
            chat_row["project_name"] = str(item.get("project_name") or "")
            chat_row["snippet"] = raw_snip.replace("\x02", "[").replace("\x03", "]")
            chat_row["matched_message_id"] = first_hit.get("message_id") if first_hit else None
            out.append(chat_row)
        return out

    def get_chat(self, chat_id: str, include_messages: bool = True) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None:
            return None
        chat = dict(row)
        if include_messages:
            msg_rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq ASC, created_at ASC",
                (chat_id,),
            ).fetchall()
            att_map = self.get_attachments_for_chat(chat_id)
            msgs: List[Dict[str, Any]] = []
            for r in msg_rows:
                d = dict(r)
                d["attachments"] = att_map.get(d["id"], [])
                raw_tc = d.get("tool_calls_json") or ""
                if raw_tc:
                    try:
                        d["tool_records"] = json.loads(raw_tc)
                    except json.JSONDecodeError:
                        d["tool_records"] = []
                else:
                    d["tool_records"] = []
                msgs.append(d)
            chat["messages"] = msgs
            chat["message_count"] = len(msgs)
        else:
            cnt = conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            chat["message_count"] = int(cnt["n"]) if cnt else 0
        return chat

    def update_chat(self, chat_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {
            "title",
            "header_effort",
            "current_effort",
            "temperature",
            "max_runtime_s",
            "web_mode",
            "web_tools_ever_enabled",
            "system_prompt",
            "pinned",
            "archived",
            "project_id",
            "context_header",
            "active_epoch_id",
            "compaction_enabled",
        }
        updates: List[str] = []
        params: List[Any] = []
        pending_title: Optional[str] = None
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k in ("header_effort", "current_effort"):
                norm = str(v).strip().lower()
                if norm not in VALID_EFFORTS:
                    raise ValueError(f"Invalid {k}: {v!r}")
                updates.append(f"{k} = ?")
                params.append(norm)
            elif k == "temperature":
                temp = float(v)
                if not (0.0 <= temp <= 2.0):
                    raise ValueError("temperature must be between 0.0 and 2.0")
                updates.append("temperature = ?")
                params.append(round(temp, 4))
            elif k == "max_runtime_s":
                max_rt = float(v if v is not None else 0.0)
                if not (0.0 <= max_rt <= 86400.0):
                    raise ValueError("max_runtime_s must be between 0 and 86400")
                updates.append("max_runtime_s = ?")
                params.append(max_rt)
            elif k == "web_mode":
                wm = str(v or "off").strip().lower()
                if wm not in VALID_WEB_MODES:
                    raise ValueError(f"Invalid web_mode: {v!r}")
                updates.append("web_mode = ?")
                params.append(wm)
                if wm != "off":
                    updates.append("web_tools_ever_enabled = 1")
            elif k == "web_tools_ever_enabled":
                updates.append("web_tools_ever_enabled = ?")
                params.append(1 if v else 0)
            elif k in ("pinned", "archived"):
                updates.append(f"{k} = ?")
                params.append(1 if v else 0)
            elif k == "title":
                clean = str(v).strip()
                if not clean:
                    raise ValueError("title cannot be empty")
                pending_title = clean[:200]
            elif k == "system_prompt":
                updates.append("system_prompt = ?")
                params.append(str(v if v is not None else ""))
            elif k == "project_id":
                updates.append("project_id = ?")
                params.append(None if v is None else str(v))
            elif k == "context_header":
                updates.append("context_header = ?")
                params.append(str(v if v is not None else ""))
            elif k == "active_epoch_id":
                updates.append("active_epoch_id = ?")
                params.append(None if v is None else str(v))
            elif k == "compaction_enabled":
                updates.append("compaction_enabled = ?")
                params.append(1 if v else 0)

        with self._write_lock:
            conn = self._get_conn()
            existing = conn.execute("SELECT id, title FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if existing is None:
                return None
            if pending_title is not None and pending_title != str(existing["title"] or ""):
                updates.append("title = ?")
                params.append(pending_title)
                updates.append("title_source = 'user'")
            if updates:
                updates.append("updated_at = ?")
                params.append(time.time())
                params.append(chat_id)
                conn.execute(f"UPDATE chats SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_chat(chat_id, include_messages=False)

    def set_llm_title(self, chat_id: str, title: str, expected_history_rev: int) -> bool:
        """Atomically save an LLM-generated title without touching updated_at or user titles."""
        clean = str(title or "").strip()[:200]
        if not clean:
            return False
        with self._write_lock:
            conn = self._get_conn()
            cur = conn.execute(
                "UPDATE chats SET title = ?, title_source = 'llm' "
                "WHERE id = ? AND title_source = 'heuristic' AND history_rev = ?",
                (clean, chat_id, int(expected_history_rev)),
            )
            return cur.rowcount > 0

    def reset_title_source_heuristic(self, chat_id: str) -> bool:
        """Explicitly mark a chat's title_source back to 'heuristic' for forced retitling."""
        with self._write_lock:
            conn = self._get_conn()
            cur = conn.execute(
                "UPDATE chats SET title_source = 'heuristic' WHERE id = ?",
                (chat_id,),
            )
            return cur.rowcount > 0

    def get_setting(self, key: str, default: str = "") -> str:
        """Fetch a persisted Studio setting value, or default if absent."""
        k = str(key or "").strip()
        if not k:
            return default
        conn = self._get_conn()
        row = conn.execute("SELECT value FROM studio_settings WHERE key = ?", (k,)).fetchone()
        if row is None:
            return default
        return str(row["value"])

    def set_setting(self, key: str, value: str) -> None:
        """Persist a Studio setting key/value pair."""
        k = str(key or "").strip()
        if not k:
            raise ValueError("Setting key cannot be empty")
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                "INSERT INTO studio_settings(key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (k, str(value if value is not None else ""), now),
            )

    def delete_chat(self, chat_id: str) -> bool:
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM attachments WHERE chat_id = ?", (chat_id,))
            ep_ids = [r["id"] for r in conn.execute("SELECT id FROM epochs WHERE chat_id = ?", (chat_id,)).fetchall()]
            for eid in ep_ids:
                conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (eid,))
            conn.execute("DELETE FROM epochs WHERE chat_id = ?", (chat_id,))
            conn.execute("DELETE FROM compaction_jobs WHERE chat_id = ?", (chat_id,))
            conn.execute("DELETE FROM messages_fts WHERE chat_id = ?", (chat_id,))
            cur = conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            if cur.rowcount > 0:
                self._bump_fts_version()
            return cur.rowcount > 0

    def create_attachment(
        self,
        filename: str,
        mime_type: str,
        kind: str,
        size_bytes: int,
        sha256: str,
        extracted_text: str = "",
        blob: Optional[bytes] = None,
        chat_id: Optional[str] = None,
        message_id: Optional[str] = None,
        sort_order: int = 0,
    ) -> Dict[str, Any]:
        att_id = uuid.uuid4().hex
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO attachments (
                    id, chat_id, message_id, sort_order, filename, mime_type,
                    kind, size_bytes, sha256, extracted_text, blob, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    att_id,
                    chat_id,
                    message_id,
                    int(sort_order),
                    str(filename),
                    str(mime_type),
                    str(kind),
                    int(size_bytes),
                    str(sha256),
                    str(extracted_text or ""),
                    blob,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT id, chat_id, message_id, sort_order, filename, mime_type,
                       kind, size_bytes, sha256, extracted_text, created_at
                FROM attachments WHERE id = ?
                """,
                (att_id,),
            ).fetchone()
        assert row is not None
        return dict(row)

    def get_attachment(self, attachment_id: str, include_blob: bool = False) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        if include_blob:
            row = conn.execute("SELECT * FROM attachments WHERE id = ?", (attachment_id,)).fetchone()
        else:
            row = conn.execute(
                """
                SELECT id, chat_id, message_id, sort_order, filename, mime_type,
                       kind, size_bytes, sha256, extracted_text, created_at
                FROM attachments WHERE id = ?
                """,
                (attachment_id,),
            ).fetchone()
        return _row_to_dict(row)

    def get_attachments_for_chat(self, chat_id: str) -> Dict[str, List[Dict[str, Any]]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT id, chat_id, message_id, sort_order, filename, mime_type,
                   kind, size_bytes, sha256, extracted_text, created_at
            FROM attachments
            WHERE chat_id = ? AND message_id IS NOT NULL
            ORDER BY sort_order ASC, created_at ASC
            """,
            (chat_id,),
        ).fetchall()
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            mid = d["message_id"]
            grouped.setdefault(mid, []).append(d)
        return grouped

    def link_attachments_to_message(
        self,
        attachment_ids: List[str],
        chat_id: str,
        message_id: str,
    ) -> List[Dict[str, Any]]:
        if not attachment_ids:
            return []
        unique_ids = list(dict.fromkeys(str(aid) for aid in attachment_ids if aid))
        linked: List[Dict[str, Any]] = []
        with self._write_lock:
            conn = self._get_conn()
            for idx, aid in enumerate(unique_ids):
                row = conn.execute(
                    "SELECT id, message_id FROM attachments WHERE id = ?", (aid,)
                ).fetchone()
                if row is None:
                    raise ValueError(f"Attachment not found: {aid}")
                if row["message_id"] is not None and row["message_id"] != message_id:
                    raise ValueError(f"Attachment already linked to another message: {aid}")
                conn.execute(
                    "UPDATE attachments SET chat_id = ?, message_id = ?, sort_order = ? WHERE id = ?",
                    (chat_id, message_id, idx, aid),
                )
            for aid in unique_ids:
                meta = self.get_attachment(aid, include_blob=False)
                if meta is not None:
                    linked.append(meta)
        return linked

    def delete_attachment(self, attachment_id: str, only_unattached: bool = True) -> Tuple[bool, str]:
        with self._write_lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT id, message_id FROM attachments WHERE id = ?", (attachment_id,)
            ).fetchone()
            if row is None:
                return False, "not_found"
            if only_unattached and row["message_id"] is not None:
                return False, "attached"
            conn.execute("DELETE FROM attachments WHERE id = ?", (attachment_id,))
            return True, "deleted"

    def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        reasoning_content: str = "",
        tool_calls_json: str = "",
        parent_id: Optional[str] = None,
        effort_used: str = "",
        think_tokens: int = 0,
        answer_tokens: int = 0,
        think_ms: float = 0.0,
        tool_ms: float = 0.0,
        total_ms: float = 0.0,
        decode_tps: float = 0.0,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        memory_tail: str = "",
        message_id: Optional[str] = None,
        auto_title_first_user: bool = False,
        taint: int = 0,
        ctx_taint: int = 0,
        blob_sha: str = "",
    ) -> Dict[str, Any]:
        msg_id = message_id or uuid.uuid4().hex
        now = time.time()
        eff_taint = clamp_taint(taint)
        eff_ctx_taint = max(eff_taint, clamp_taint(ctx_taint))
        clean_blob_sha = str(blob_sha or "").strip()[:128]
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                chat_row = conn.execute(
                    "SELECT title, title_source FROM chats WHERE id = ?", (chat_id,)
                ).fetchone()
                if chat_row is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Chat not found: {chat_id}")
                seq_row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
                seq = int(seq_row["max_seq"]) + 1 if seq_row else 1
                if parent_id is None and seq > 1:
                    prev = conn.execute(
                        "SELECT id FROM messages WHERE chat_id = ? AND seq = ?",
                        (chat_id, seq - 1),
                    ).fetchone()
                    if prev is not None:
                        parent_id = prev["id"]

                conn.execute(
                    """
                    INSERT INTO messages (
                        id, chat_id, parent_id, origin_message_id, seq, role, content, reasoning_content,
                        tool_calls_json, effort_used, think_tokens, answer_tokens,
                        think_ms, tool_ms, total_ms, decode_tps, prompt_tokens, cached_tokens, memory_tail,
                        taint, ctx_taint, blob_sha, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        msg_id,
                        chat_id,
                        parent_id,
                        msg_id,
                        seq,
                        str(role),
                        str(content),
                        str(reasoning_content),
                        str(tool_calls_json or ""),
                        str(effort_used or ""),
                        int(think_tokens or 0),
                        int(answer_tokens or 0),
                        float(think_ms or 0.0),
                        float(tool_ms or 0.0),
                        float(total_ms or 0.0),
                        float(decode_tps or 0.0),
                        int(prompt_tokens or 0),
                        int(cached_tokens or 0),
                        str(memory_tail or ""),
                        eff_taint,
                        eff_ctx_taint,
                        clean_blob_sha,
                        now,
                    ),
                )
                # Only _index_message may write to messages_fts; it always redacts secrets.
                self._index_message(conn, msg_id, chat_id, str(content), str(reasoning_content))
                if (
                    auto_title_first_user
                    and role == "user"
                    and seq == 1
                    and (chat_row["title"] == "New Chat" or str(chat_row["title_source"] or "heuristic") == "heuristic")
                    and str(chat_row["title_source"] or "heuristic") != "user"
                ):
                    conn.execute(
                        "UPDATE chats SET title = ?, title_source = 'heuristic', updated_at = ? WHERE id = ?",
                        (_auto_title(redact_secrets(str(content))), now, chat_id),
                    )
                else:
                    conn.execute(
                        "UPDATE chats SET updated_at = ? WHERE id = ?",
                        (now, chat_id),
                    )
                conn.execute("COMMIT")
                self._bump_fts_version()
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        assert row is not None
        return dict(row)

    def update_message(self, message_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {
            "content",
            "reasoning_content",
            "tool_calls_json",
            "effort_used",
            "think_tokens",
            "answer_tokens",
            "think_ms",
            "tool_ms",
            "total_ms",
            "decode_tps",
            "prompt_tokens",
            "cached_tokens",
            "memory_tail",
            "taint",
            "ctx_taint",
            "blob_sha",
        }
        updates: List[str] = []
        params: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            if k in ("think_tokens", "answer_tokens", "prompt_tokens", "cached_tokens"):
                params.append(int(v or 0))
            elif k in ("taint", "ctx_taint"):
                params.append(clamp_taint(v))
            elif k in ("think_ms", "tool_ms", "total_ms", "decode_tps"):
                params.append(float(v or 0.0))
            else:
                params.append(str(v))
        if not updates:
            conn = self._get_conn()
            return _row_to_dict(
                conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
            )
        params.append(message_id)
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(f"UPDATE messages SET {', '.join(updates)} WHERE id = ?", params)
                row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
                if row is not None:
                    if "content" in fields or "reasoning_content" in fields:
                        self._index_message(
                            conn,
                            message_id,
                            str(row["chat_id"]),
                            str(row["content"] or ""),
                            str(row["reasoning_content"] or ""),
                        )
                        self._bump_fts_version()
                    conn.execute(
                        "UPDATE chats SET updated_at = ? WHERE id = ?",
                        (time.time(), row["chat_id"]),
                    )
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        return _row_to_dict(row)

    def export_chat(self, chat_id: str, fmt: str = "md") -> Optional[Tuple[str, str, str]]:
        chat = self.get_chat(chat_id, include_messages=True)
        if chat is None:
            return None
        norm_fmt = (fmt or "md").strip().lower()
        if norm_fmt == "json":
            filename = _sanitize_filename(chat["title"], chat_id, "json")
            payload = {
                "format": "megaslot-studio-chat-v1",
                "chat": {k: v for k, v in chat.items() if k != "messages"},
                "messages": chat["messages"],
            }
            return (
                "application/json; charset=utf-8",
                filename,
                json.dumps(payload, ensure_ascii=False, indent=2),
            )

        filename = _sanitize_filename(chat["title"], chat_id, "md")
        lines: List[str] = [
            f"# {chat['title']}",
            "",
            f"- **Chat ID:** `{chat['id']}`",
            f"- **Header Effort:** `{chat['header_effort']}`",
            f"- **Current Effort:** `{chat['current_effort']}`",
            f"- **Temperature:** `{chat['temperature']}`",
        ]
        if float(chat.get("max_runtime_s") or 0.0) > 0.0:
            lines.append(f"- **Max Runtime:** `{chat['max_runtime_s']}s`")
        if chat.get("system_prompt"):
            lines.extend(["", "## System Prompt", "", chat["system_prompt"]])
        lines.append("")
        for msg in chat["messages"]:
            role_label = msg["role"].upper()
            meta_bits: List[str] = []
            if msg.get("effort_used"):
                meta_bits.append(f"effort={msg['effort_used']}")
            if msg.get("think_tokens"):
                meta_bits.append(f"think={msg['think_tokens']}t")
            if msg.get("answer_tokens"):
                meta_bits.append(f"ans={msg['answer_tokens']}t")
            if msg.get("decode_tps"):
                meta_bits.append(f"{float(msg['decode_tps']):.1f} tok/s")
            meta_suffix = f" ({', '.join(meta_bits)})" if meta_bits else ""
            lines.append(f"## {role_label}{meta_suffix}")
            lines.append("")
            if msg.get("reasoning_content"):
                lines.append("<details>")
                lines.append(f"<summary>Thinking ({msg.get('think_tokens', 0)}t)</summary>")
                lines.append("")
                lines.append(msg["reasoning_content"])
                lines.append("")
                lines.append("</details>")
                lines.append("")
            lines.append(msg.get("content", ""))
            lines.append("")
        return ("text/markdown; charset=utf-8", filename, "\n".join(lines).rstrip() + "\n")

    # ---- Stage M2: Living Project Memories (L3) & Web MemCards (L4b) ----

    @staticmethod
    def _decorate_memory(row: sqlite3.Row, now: float) -> Dict[str, Any]:
        d = dict(row)
        raw_doms = d.pop("corroborating_domains_json", "[]") or "[]"
        try:
            d["corroborating_domains"] = json.loads(raw_doms)
        except json.JSONDecodeError:
            d["corroborating_domains"] = []
        exp = d.get("expires_at")
        if d.get("status") == "active" and exp is not None and float(exp) < now:
            d["status"] = "stale"
            d["badge"] = "STALE"
        return d

    @staticmethod
    def _resolve_origin_message_id(
        conn: sqlite3.Connection, message_id: Optional[str]
    ) -> Optional[str]:
        if not message_id:
            return None
        row = conn.execute(
            "SELECT origin_message_id FROM messages WHERE id = ?", (str(message_id),)
        ).fetchone()
        if row is None:
            return str(message_id)
        orig = str(row["origin_message_id"] or "")
        return orig or str(message_id)

    @staticmethod
    def _collect_restorable_predecessors(
        conn: sqlite3.Connection,
        cards: List[sqlite3.Row],
        undo_ids: set[str],
    ) -> set[str]:
        restore: set[str] = set()
        for c in cards:
            if c["status"] not in ("active", "stale"):
                continue
            pid = c["conflicts_with_id"]
            seen: set[str] = set()
            while pid and pid not in seen:
                seen.add(pid)
                p = conn.execute("SELECT * FROM memories WHERE id = ?", (pid,)).fetchone()
                if p is None:
                    break
                if p["id"] in undo_ids or p["status"] == "undone":
                    pid = p["conflicts_with_id"]
                    continue
                succ = conn.execute(
                    "SELECT id FROM memories WHERE conflicts_with_id = ? AND status = 'active'",
                    (pid,),
                ).fetchall()
                if p["badge"] == "SUPERSEDED" and all(s["id"] in undo_ids for s in succ):
                    restore.add(pid)
                break
        return restore

    @staticmethod
    def _restore_superseded_cards(
        conn: sqlite3.Connection, restore_ids: set[str], now: float
    ) -> None:
        for rid in restore_ids:
            p = conn.execute("SELECT tier, project_id FROM memories WHERE id = ?", (rid,)).fetchone()
            if p is None:
                continue
            new_badge = f"TIER {p['tier']}" if p["tier"] in ("A", "B") else "SAVED"
            conn.execute(
                "UPDATE memories SET status = 'active', badge = ?, valid_to = NULL, updated_at = ? WHERE id = ?",
                (new_badge, now, rid),
            )
            if p["project_id"]:
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, p["project_id"]))

    def _rollback_plan(
        self, conn: sqlite3.Connection, chat_id: str, message_id: str
    ) -> Dict[str, Any]:
        t = conn.execute(
            "SELECT * FROM messages WHERE id = ? AND chat_id = ? AND role = 'user'",
            (message_id, chat_id),
        ).fetchone()
        if t is None:
            raise KeyError("Prompt not found")
        msgs = conn.execute(
            "SELECT id, origin_message_id AS o FROM messages WHERE chat_id = ? AND seq >= ? ORDER BY seq ASC",
            (chat_id, t["seq"]),
        ).fetchall()
        gone = [
            m["o"]
            for m in msgs
            if not conn.execute(
                "SELECT 1 FROM messages WHERE origin_message_id = ? "
                "AND NOT (chat_id = ? AND seq >= ?) LIMIT 1",
                (m["o"], chat_id, t["seq"]),
            ).fetchone()
        ]
        cards = [
            c
            for o in gone
            for c in conn.execute(
                "SELECT * FROM memories WHERE source_message_id = ? AND status <> 'undone'",
                (o,),
            ).fetchall()
        ]
        undo = {c["id"] for c in cards}
        restore = self._collect_restorable_predecessors(conn, cards, undo)
        ids = sorted(m["id"] for m in msgs) + sorted(undo) + sorted(restore)
        return {
            "target": t,
            "msgs": msgs,
            "gone": gone,
            "undo": undo,
            "restore": restore,
            "visible": sum(1 for c in cards if c["status"] != "dropped"),
            "plan": hashlib.sha256("|".join(ids).encode("utf-8")).hexdigest()[:16],
        }

    def preview_rollback(self, chat_id: str, message_id: str) -> Dict[str, Any]:
        conn = self._get_conn()
        p = self._rollback_plan(conn, chat_id, message_id)
        return {
            "messages": len(p["msgs"]),
            "memories": p["visible"],
            "restored": len(p["restore"]),
            "plan": p["plan"],
        }

    def rollback_chat(
        self, chat_id: str, message_id: str, expected_plan: str
    ) -> Dict[str, Any]:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                p = self._rollback_plan(conn, chat_id, message_id)
                preview = {
                    "messages": len(p["msgs"]),
                    "memories": p["visible"],
                    "restored": len(p["restore"]),
                    "plan": p["plan"],
                }
                if str(expected_plan or "") != p["plan"]:
                    conn.execute("ROLLBACK")
                    raise PlanConflictError(preview)

                target = p["target"]
                undo_ids: set[str] = p["undo"]
                restore_ids: set[str] = p["restore"]
                gone: List[str] = p["gone"]

                for mid in undo_ids:
                    row_m = conn.execute("SELECT project_id FROM memories WHERE id = ?", (mid,)).fetchone()
                    conn.execute(
                        "UPDATE memories SET status = 'undone', badge = 'UNDONE', pinned = 0, updated_at = ? WHERE id = ?",
                        (now, mid),
                    )
                    if row_m and row_m["project_id"]:
                        conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, row_m["project_id"]))

                self._restore_superseded_cards(conn, restore_ids, now)

                for orig_id in gone:
                    conn.execute(
                        "DELETE FROM memory_candidates WHERE source_message_id = ?",
                        (orig_id,),
                    )

                # Detach target prompt attachments so the composer can reuse them.
                target_att_rows = conn.execute(
                    """
                    SELECT id, sort_order, filename, mime_type, kind, size_bytes,
                           sha256, extracted_text, created_at
                    FROM attachments
                    WHERE message_id = ?
                    ORDER BY sort_order ASC, created_at ASC
                    """,
                    (target["id"],),
                ).fetchall()
                draft_atts: List[Dict[str, Any]] = []
                for r in target_att_rows:
                    d = dict(r)
                    d["chat_id"] = None
                    d["message_id"] = None
                    d["extracted_chars"] = len(d.get("extracted_text") or "")
                    draft_atts.append(d)
                conn.execute(
                    "UPDATE attachments SET chat_id = NULL, message_id = NULL WHERE message_id = ?",
                    (target["id"],),
                )

                # Delete attachments of strictly later rolled-back messages explicitly (no FK cascade).
                for m in p["msgs"]:
                    if m["id"] != target["id"]:
                        conn.execute("DELETE FROM attachments WHERE message_id = ?", (m["id"],))

                conn.execute(
                    "DELETE FROM messages WHERE chat_id = ? AND seq >= ?",
                    (chat_id, target["seq"]),
                )
                # Stage M3: remove epochs reaching target.seq or beyond; restore newest surviving epoch < target.seq.
                del_ep_ids = [
                    r["id"]
                    for r in conn.execute(
                        "SELECT id FROM epochs WHERE chat_id = ? AND cut_seq >= ?",
                        (chat_id, target["seq"]),
                    ).fetchall()
                ]
                for eid in del_ep_ids:
                    conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (eid,))
                if del_ep_ids:
                    conn.execute(
                        "DELETE FROM epochs WHERE chat_id = ? AND cut_seq >= ?",
                        (chat_id, target["seq"]),
                    )
                surviving = conn.execute(
                    """
                    SELECT id, status FROM epochs
                    WHERE chat_id = ? AND cut_seq < ? AND status IN ('active', 'ready', 'retired')
                    ORDER BY cut_seq DESC, created_at DESC LIMIT 1
                    """,
                    (chat_id, target["seq"]),
                ).fetchone()
                new_active_ep: Optional[str] = None
                if surviving is not None:
                    new_active_ep = str(surviving["id"])
                    conn.execute(
                        "UPDATE epochs SET status = 'active' WHERE id = ?",
                        (new_active_ep,),
                    )
                conn.execute(
                    """
                    UPDATE compaction_jobs
                    SET state = 'failed', error = 'rolled_back', updated_at = ?
                    WHERE chat_id = ? AND state NOT IN ('done', 'failed')
                    """,
                    (now, chat_id),
                )
                if int(target["seq"]) == 1:
                    t_src_row = conn.execute(
                        "SELECT title_source FROM chats WHERE id = ?", (chat_id,)
                    ).fetchone()
                    if t_src_row is not None and str(t_src_row["title_source"] or "heuristic") != "user":
                        conn.execute(
                            "UPDATE chats SET title = 'New Chat', title_source = 'heuristic', "
                            "history_rev = history_rev + 1, active_epoch_id = ?, updated_at = ? WHERE id = ?",
                            (new_active_ep, now, chat_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE chats SET history_rev = history_rev + 1, active_epoch_id = ?, updated_at = ? WHERE id = ?",
                            (new_active_ep, now, chat_id),
                        )
                else:
                    conn.execute(
                        "UPDATE chats SET history_rev = history_rev + 1, active_epoch_id = ?, updated_at = ? WHERE id = ?",
                        (new_active_ep, now, chat_id),
                    )
                conn.execute("COMMIT")
                self._bump_fts_version()
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

        return {
            "chat": self.get_chat(chat_id, include_messages=True),
            "draft": {"content": str(target["content"] or ""), "attachments": draft_atts},
        }

    def branch_chat(self, chat_id: str, message_id: str) -> Dict[str, Any]:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                src_chat = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
                if src_chat is None:
                    conn.execute("ROLLBACK")
                    raise KeyError("Chat not found")
                target = conn.execute(
                    "SELECT * FROM messages WHERE id = ? AND chat_id = ?",
                    (message_id, chat_id),
                ).fetchone()
                if target is None:
                    conn.execute("ROLLBACK")
                    raise KeyError("Message not found")

                src_title = str(src_chat["title"] or "New Chat").strip() or "New Chat"
                branch_title = src_title if src_title.endswith(" (branch)") else f"{src_title} (branch)"
                branch_title = branch_title[:200]
                new_chat_id = uuid.uuid4().hex

                src_title_source = str(src_chat["title_source"] or "heuristic") if "title_source" in src_chat.keys() else "heuristic"
                conn.execute(
                    """
                    INSERT INTO chats (
                        id, title, title_source, created_at, updated_at,
                        header_effort, current_effort, temperature, max_runtime_s,
                        web_mode, web_tools_ever_enabled, system_prompt, pinned, archived,
                        project_id, parent_chat_id, branch_from_msg_id, history_rev,
                        context_header, active_epoch_id, compaction_enabled
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, 0, ?, NULL, ?)
                    """,
                    (
                        new_chat_id,
                        branch_title,
                        src_title_source,
                        now,
                        now,
                        src_chat["header_effort"],
                        src_chat["current_effort"],
                        src_chat["temperature"],
                        src_chat["max_runtime_s"],
                        src_chat["web_mode"],
                        src_chat["web_tools_ever_enabled"],
                        src_chat["system_prompt"],
                        src_chat["project_id"],
                        chat_id,
                        message_id,
                        src_chat["context_header"] or "",
                        src_chat["compaction_enabled"] if "compaction_enabled" in src_chat.keys() else 1,
                    ),
                )

                is_user_target = target["role"] == "user"
                op = "<" if is_user_target else "<="
                branch_cut_seq = (int(target["seq"]) - 1) if is_user_target else int(target["seq"])
                src_msgs = conn.execute(
                    f"SELECT * FROM messages WHERE chat_id = ? AND seq {op} ? ORDER BY seq ASC, created_at ASC",
                    (chat_id, target["seq"]),
                ).fetchall()

                id_map: Dict[str, str] = {}
                for m in src_msgs:
                    new_mid = uuid.uuid4().hex
                    id_map[m["id"]] = new_mid
                    new_parent = id_map.get(m["parent_id"]) if m["parent_id"] else None
                    orig_mid = str(m["origin_message_id"] or "") or str(m["id"])
                    m_keys = m.keys()
                    conn.execute(
                        """
                        INSERT INTO messages (
                            id, chat_id, parent_id, origin_message_id, seq, role, content,
                            reasoning_content, tool_calls_json, effort_used, think_tokens,
                            answer_tokens, think_ms, tool_ms, total_ms, decode_tps, prompt_tokens, cached_tokens,
                            memory_tail, taint, ctx_taint, blob_sha, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_mid,
                            new_chat_id,
                            new_parent,
                            orig_mid,
                            m["seq"],
                            m["role"],
                            m["content"],
                            m["reasoning_content"],
                            m["tool_calls_json"],
                            m["effort_used"],
                            m["think_tokens"],
                            m["answer_tokens"],
                            m["think_ms"],
                            m["tool_ms"] if "tool_ms" in m_keys else 0.0,
                            m["total_ms"] if "total_ms" in m_keys else 0.0,
                            m["decode_tps"],
                            m["prompt_tokens"],
                            m["cached_tokens"],
                            m["memory_tail"],
                            m["taint"] if "taint" in m_keys else 0,
                            m["ctx_taint"] if "ctx_taint" in m_keys else 0,
                            m["blob_sha"] if "blob_sha" in m_keys else "",
                            m["created_at"],
                        ),
                    )
                    self._index_message(
                        conn,
                        new_mid,
                        new_chat_id,
                        str(m["content"] or ""),
                        str(m["reasoning_content"] or ""),
                    )
                    src_atts = conn.execute(
                        "SELECT * FROM attachments WHERE message_id = ? ORDER BY sort_order ASC, created_at ASC",
                        (m["id"],),
                    ).fetchall()
                    for a in src_atts:
                        conn.execute(
                            """
                            INSERT INTO attachments (
                                id, chat_id, message_id, sort_order, filename, mime_type,
                                kind, size_bytes, sha256, extracted_text, blob, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                uuid.uuid4().hex,
                                new_chat_id,
                                new_mid,
                                a["sort_order"],
                                a["filename"],
                                a["mime_type"],
                                a["kind"],
                                a["size_bytes"],
                                a["sha256"],
                                a["extracted_text"],
                                a["blob"],
                                a["created_at"],
                            ),
                        )

                # Stage M3: copy epochs ending <= branch_cut_seq byte-for-byte with new IDs & remapped parent_id.
                if branch_cut_seq > 0:
                    src_epochs = conn.execute(
                        """
                        SELECT * FROM epochs
                        WHERE chat_id = ? AND cut_seq <= ? AND status IN ('active', 'ready', 'retired')
                        ORDER BY cut_seq ASC, created_at ASC
                        """,
                        (chat_id, branch_cut_seq),
                    ).fetchall()
                    ep_id_map: Dict[str, str] = {}
                    for ep in src_epochs:
                        new_eid = uuid.uuid4().hex
                        ep_id_map[ep["id"]] = new_eid
                        new_ep_parent = ep_id_map.get(ep["parent_id"]) if ep["parent_id"] else None
                        new_cut_mid = id_map.get(ep["cut_message_id"], "") if ep["cut_message_id"] else ""
                        conn.execute(
                            """
                            INSERT INTO epochs (
                                id, chat_id, parent_id, cut_seq, cut_message_id, status,
                                header_effort, prefix_sha, rendered_prefix, items_json,
                                overflow_count, ctx_taint, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                new_eid,
                                new_chat_id,
                                new_ep_parent,
                                ep["cut_seq"],
                                new_cut_mid,
                                ep["status"],
                                ep["header_effort"],
                                ep["prefix_sha"],
                                ep["rendered_prefix"],
                                ep["items_json"],
                                ep["overflow_count"],
                                ep["ctx_taint"],
                                ep["created_at"],
                            ),
                        )
                        src_ops = conn.execute(
                            "SELECT * FROM epoch_ops WHERE epoch_id = ? ORDER BY ord ASC",
                            (ep["id"],),
                        ).fetchall()
                        for op_row in src_ops:
                            conn.execute(
                                """
                                INSERT INTO epoch_ops (
                                    epoch_id, ord, op, item_id, kind, text, src_seq, quote, taint
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    new_eid,
                                    op_row["ord"],
                                    op_row["op"],
                                    op_row["item_id"],
                                    op_row["kind"],
                                    op_row["text"],
                                    op_row["src_seq"],
                                    op_row["quote"],
                                    op_row["taint"],
                                ),
                            )
                    if src_epochs:
                        src_active_eid = src_chat["active_epoch_id"] if "active_epoch_id" in src_chat.keys() else None
                        if src_active_eid and src_active_eid in ep_id_map:
                            new_active_eid = ep_id_map[src_active_eid]
                        else:
                            new_active_eid = ep_id_map[src_epochs[-1]["id"]]
                        conn.execute(
                            "UPDATE epochs SET status = 'active' WHERE id = ?",
                            (new_active_eid,),
                        )
                        conn.execute(
                            "UPDATE chats SET active_epoch_id = ? WHERE id = ?",
                            (new_active_eid, new_chat_id),
                        )

                draft: Optional[Dict[str, Any]] = None
                if is_user_target:
                    draft_atts: List[Dict[str, Any]] = []
                    t_atts = conn.execute(
                        "SELECT * FROM attachments WHERE message_id = ? ORDER BY sort_order ASC, created_at ASC",
                        (target["id"],),
                    ).fetchall()
                    for a in t_atts:
                        copy_id = uuid.uuid4().hex
                        conn.execute(
                            """
                            INSERT INTO attachments (
                                id, chat_id, message_id, sort_order, filename, mime_type,
                                kind, size_bytes, sha256, extracted_text, blob, created_at
                            ) VALUES (?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                copy_id,
                                a["sort_order"],
                                a["filename"],
                                a["mime_type"],
                                a["kind"],
                                a["size_bytes"],
                                a["sha256"],
                                a["extracted_text"],
                                a["blob"],
                                now,
                            ),
                        )
                        draft_atts.append(
                            {
                                "id": copy_id,
                                "chat_id": None,
                                "message_id": None,
                                "sort_order": a["sort_order"],
                                "filename": a["filename"],
                                "mime_type": a["mime_type"],
                                "kind": a["kind"],
                                "size_bytes": a["size_bytes"],
                                "sha256": a["sha256"],
                                "extracted_text": a["extracted_text"],
                                "extracted_chars": len(a["extracted_text"] or ""),
                                "created_at": now,
                            }
                        )
                    draft = {"content": str(target["content"] or ""), "attachments": draft_atts}

                conn.execute("COMMIT")
                if src_msgs:
                    self._bump_fts_version()
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

        return {
            "chat": self.get_chat(new_chat_id, include_messages=True),
            "draft": draft,
        }

    def record_memory_candidate(
        self,
        *,
        project_id: Optional[str],
        topic_key: str,
        root_domain: str,
        source_url: str,
        title: str,
        content: str,
        simhash: str,
        source_message_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cand_id = uuid.uuid4().hex
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            orig_mid = self._resolve_origin_message_id(conn, source_message_id)
            conn.execute(
                """
                INSERT INTO memory_candidates (
                    id, project_id, topic_key, root_domain, source_url, source_message_id,
                    title, content, simhash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cand_id,
                    project_id,
                    str(topic_key or ""),
                    str(root_domain or ""),
                    str(source_url or ""),
                    orig_mid,
                    str(title or ""),
                    str(content or ""),
                    str(simhash or ""),
                    now,
                ),
            )
        return {"id": cand_id, "topic_key": topic_key, "root_domain": root_domain, "simhash": simhash}

    def list_memory_candidates(self, project_id: Optional[str], topic_key: str) -> List[Dict[str, Any]]:
        if not topic_key:
            return []
        conn = self._get_conn()
        cutoff = time.time() - (30 * 86400.0)
        if project_id is None:
            rows = conn.execute(
                """
                SELECT * FROM memory_candidates
                WHERE project_id IS NULL AND topic_key = ? AND created_at >= ?
                ORDER BY created_at DESC LIMIT 50
                """,
                (topic_key, cutoff),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM memory_candidates
                WHERE project_id = ? AND topic_key = ? AND created_at >= ?
                ORDER BY created_at DESC LIMIT 50
                """,
                (project_id, topic_key, cutoff),
            ).fetchall()
        return [dict(r) for r in rows]

    def create_memory(
        self,
        *,
        project_id: Optional[str],
        bank: str,
        entity_key: str,
        title: str,
        content: str,
        source_url: str = "",
        source_domain: str = "",
        source_chat_id: Optional[str] = None,
        source_message_id: Optional[str] = None,
        origin: str = "user_explicit",
        tier: str = "C",
        status: str = "proposed",
        badge: str = "",
        instruct: str = "false",
        probation: int = 0,
        pinned: int = 0,
        ttl_days: Optional[int] = None,
        expires_at: Optional[float] = None,
        simhash: str = "",
        corroborating_domains: Optional[List[str]] = None,
        conflicts_with_id: Optional[str] = None,
        reason: str = "",
        taint: int = 0,
        evidence_quote: str = "",
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
    ) -> Dict[str, Any]:
        if tier == "D" or status == "rejected":
            raise ValueError("Refusing to persist Tier D rejected memory")
        eff_pinned = 0 if bank == "web_l4b" else (1 if pinned else 0)
        mem_id = uuid.uuid4().hex
        now = time.time()
        eff_valid_from = float(valid_from) if valid_from is not None else now
        eff_valid_to = float(valid_to) if valid_to is not None else None
        safe_title = redact_secrets(str(title or "")[:200])
        safe_content = redact_secrets(str(content or ""))
        safe_quote = redact_secrets(str(evidence_quote or ""))
        eff_taint = clamp_taint(taint)
        with self._write_lock:
            conn = self._get_conn()
            orig_mid = self._resolve_origin_message_id(conn, source_message_id)
            conn.execute(
                """
                INSERT INTO memories (
                    id, project_id, bank, entity_key, title, content,
                    source_url, source_domain, source_chat_id, source_message_id,
                    origin, tier, status, badge, instruct, probation, pinned,
                    ttl_days, expires_at, simhash, corroborating_domains_json,
                    conflicts_with_id, reason, taint, evidence_quote,
                    valid_from, valid_to, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    project_id,
                    str(bank),
                    str(entity_key or ""),
                    safe_title,
                    safe_content,
                    str(source_url or ""),
                    str(source_domain or ""),
                    source_chat_id,
                    orig_mid,
                    str(origin or "user_explicit"),
                    str(tier or "C"),
                    str(status or "proposed"),
                    str(badge or ""),
                    "false" if str(instruct).lower() != "true" else "true",
                    1 if probation else 0,
                    eff_pinned,
                    ttl_days,
                    expires_at,
                    str(simhash or ""),
                    json.dumps(list(corroborating_domains or []), ensure_ascii=False),
                    conflicts_with_id,
                    str(reason or ""),
                    eff_taint,
                    safe_quote,
                    eff_valid_from,
                    eff_valid_to,
                    now,
                    now,
                ),
            )
            self._upsert_memory_fts(conn, mem_id, project_id, safe_title, safe_content, str(entity_key or ""), safe_quote)
            if project_id:
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        assert row is not None
        return self._decorate_memory(row, now)

    def get_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        return self._decorate_memory(row, time.time())

    def list_memories(
        self,
        *,
        project_id: Optional[str] = None,
        all_projects: bool = False,
        bank: str = "",
        status: str = "",
        q: str = "",
        include_undone: bool = False,
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        now = time.time()
        clauses: List[str] = []
        params: List[Any] = []
        if not all_projects:
            if project_id is None or project_id == "" or project_id == "free":
                clauses.append("project_id IS NULL")
            else:
                clauses.append("project_id = ?")
                params.append(project_id)
        if bank:
            clauses.append("bank = ?")
            params.append(bank)
        if status:
            if status == "active":
                clauses.append("status = 'active'")
                clauses.append("(expires_at IS NULL OR expires_at >= ?)")
                params.append(now)
            else:
                clauses.append("status = ?")
                params.append(status)
        elif not include_undone:
            clauses.append("status NOT IN ('undone', 'dropped')")
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"""
            SELECT * FROM memories
            {where_sql}
            ORDER BY pinned DESC, updated_at DESC, created_at DESC
            LIMIT 500
            """,
            params,
        ).fetchall()
        items = [self._decorate_memory(r, now) for r in rows]
        # Auto-persist stale transition if expired TTL found.
        stale_ids = [m["id"] for m in items if m["status"] == "stale"]
        if stale_ids:
            with self._write_lock:
                for sid in stale_ids:
                    conn.execute(
                        "UPDATE memories SET status = 'stale', badge = 'STALE' WHERE id = ? AND status = 'active'",
                        (sid,),
                    )
        if q.strip():
            q_low = q.strip().lower()
            items = [
                m
                for m in items
                if q_low in (m.get("title") or "").lower()
                or q_low in (m.get("content") or "").lower()
                or q_low in (m.get("source_domain") or "").lower()
                or q_low in (m.get("entity_key") or "").lower()
            ]
        return items

    def update_memory(self, memory_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {"title", "content", "pinned", "entity_key"}
        with self._write_lock:
            conn = self._get_conn()
            cur_row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if cur_row is None:
                return None
            updates: List[str] = []
            params: List[Any] = []
            for k, v in fields.items():
                if k not in allowed:
                    continue
                if k == "pinned":
                    if cur_row["bank"] == "web_l4b" and v:
                        raise ValueError("Web MemCards (L4b) can never be pinned")
                    updates.append("pinned = ?")
                    params.append(1 if v else 0)
                elif k == "title":
                    clean = redact_secrets(str(v or "").strip())
                    if not clean:
                        raise ValueError("Memory title cannot be empty")
                    updates.append("title = ?")
                    params.append(clean[:200])
                elif k == "content":
                    clean = redact_secrets(str(v or "").strip())
                    if not clean:
                        raise ValueError("Memory content cannot be empty")
                    updates.append("content = ?")
                    params.append(clean)
                elif k == "entity_key":
                    updates.append("entity_key = ?")
                    params.append(str(v or "").strip()[:80])
            if updates:
                updates.append("updated_at = ?")
                params.append(time.time())
                params.append(memory_id)
                conn.execute(f"UPDATE memories SET {', '.join(updates)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if row is not None and any(k in fields for k in ("title", "content", "entity_key")):
                self._upsert_memory_fts(
                    conn,
                    memory_id,
                    row["project_id"],
                    row["title"],
                    row["content"],
                    row["entity_key"],
                    row["evidence_quote"] if "evidence_quote" in row.keys() else "",
                )
        return self._decorate_memory(row, time.time()) if row is not None else None

    def approve_memory(
        self, memory_id: str, resolution: str = "use_new", actor: str = "user"
    ) -> Optional[Dict[str, Any]]:
        res = (resolution or "use_new").strip().lower()
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            cur_row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if cur_row is None:
                return None
            if res == "keep_old":
                conn.execute(
                    "UPDATE memories SET status = 'dropped', badge = 'DROPPED', valid_to = COALESCE(valid_to, ?), updated_at = ? WHERE id = ?",
                    (now, now, memory_id),
                )
                audit_action = "approve_keep_old"
            elif res == "drop":
                conn.execute(
                    "UPDATE memories SET status = 'dropped', badge = 'DROPPED', valid_to = COALESCE(valid_to, ?), updated_at = ? WHERE id = ?",
                    (now, now, memory_id),
                )
                audit_action = "approve_drop"
            else:
                conflict_id = cur_row["conflicts_with_id"]
                if conflict_id:
                    conn.execute(
                        "UPDATE memories SET status = 'dropped', badge = 'SUPERSEDED', valid_to = ?, updated_at = ? WHERE id = ?",
                        (now, now, conflict_id),
                    )
                new_badge = f"TIER {cur_row['tier']}" if cur_row["tier"] in ("A", "B") else "SAVED"
                if conflict_id:
                    conn.execute(
                        "UPDATE memories SET status = 'active', badge = ?, valid_from = ?, valid_to = NULL, updated_at = ? WHERE id = ?",
                        (new_badge, now, now, memory_id),
                    )
                else:
                    conn.execute(
                        "UPDATE memories SET status = 'active', badge = ?, valid_to = NULL, updated_at = ? WHERE id = ?",
                        (new_badge, now, memory_id),
                    )
                audit_action = "approve_memory"
            self._insert_audit(
                conn,
                actor=str(actor or "user"),
                action=audit_action,
                target_id=memory_id,
                detail=json.dumps(
                    {
                        "resolution": res,
                        "project_id": cur_row["project_id"],
                        "taint": cur_row["taint"] if "taint" in cur_row.keys() else 0,
                        "conflicts_with_id": cur_row["conflicts_with_id"],
                    },
                    ensure_ascii=False,
                ),
            )
            if cur_row["project_id"]:
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, cur_row["project_id"]))
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._decorate_memory(row, now) if row is not None else None

    def undo_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
                if cur_row is None:
                    conn.execute("ROLLBACK")
                    return None
                conn.execute(
                    "UPDATE memories SET status = 'undone', badge = 'UNDONE', pinned = 0, updated_at = ? WHERE id = ?",
                    (now, memory_id),
                )
                restore_ids = self._collect_restorable_predecessors(conn, [cur_row], {memory_id})
                self._restore_superseded_cards(conn, restore_ids, now)
                if cur_row["project_id"]:
                    conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, cur_row["project_id"]))
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._decorate_memory(row, now) if row is not None else None

    def delete_memory(self, memory_id: str) -> bool:
        with self._write_lock:
            conn = self._get_conn()
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    # ---- Stage M3: FTS Sync, Audit, Blob Taint, Epochs & Compaction Jobs ----

    @staticmethod
    def _upsert_memory_fts(
        conn: sqlite3.Connection,
        memory_id: str,
        project_id: Optional[str],
        title: str,
        content: str,
        entity_key: str,
        evidence_quote: str,
    ) -> None:
        conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
        conn.execute(
            """
            INSERT INTO memories_fts(title, content, entity_key, evidence_quote, project_id, memory_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                redact_secrets(str(title or "")),
                redact_secrets(str(content or "")),
                str(entity_key or ""),
                redact_secrets(str(evidence_quote or "")),
                str(project_id or ""),
                memory_id,
            ),
        )

    def _sync_missing_memories_fts(self, conn: sqlite3.Connection) -> None:
        missing = conn.execute(
            """
            SELECT m.id, m.project_id, m.title, m.content, m.entity_key,
                   COALESCE(m.evidence_quote, '') AS evidence_quote
            FROM memories m
            WHERE NOT EXISTS (SELECT 1 FROM memories_fts f WHERE f.memory_id = m.id)
            """
        ).fetchall()
        for r in missing:
            self._upsert_memory_fts(
                conn,
                r["id"],
                r["project_id"],
                r["title"],
                r["content"],
                r["entity_key"],
                r["evidence_quote"],
            )

    @staticmethod
    def _insert_audit(
        conn: sqlite3.Connection,
        *,
        actor: str,
        action: str,
        target_id: str,
        detail: str = "",
    ) -> Dict[str, Any]:
        aid = uuid.uuid4().hex
        ts = time.time()
        safe_detail = redact_secrets(str(detail or ""))
        conn.execute(
            """
            INSERT INTO memory_audit (id, ts, actor, action, target_id, detail)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (aid, ts, str(actor or "system"), str(action or ""), str(target_id or ""), safe_detail),
        )
        return {
            "id": aid,
            "ts": ts,
            "actor": str(actor or "system"),
            "action": str(action or ""),
            "target_id": str(target_id or ""),
            "detail": safe_detail,
        }

    def record_audit(
        self, actor: str, action: str, target_id: str, detail: str = ""
    ) -> Dict[str, Any]:
        with self._write_lock:
            conn = self._get_conn()
            return self._insert_audit(
                conn, actor=actor, action=action, target_id=target_id, detail=detail
            )

    def list_memory_audit(
        self, target_id: Optional[str] = None, limit: int = 200
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        cap = max(1, min(1000, int(limit or 200)))
        if target_id:
            rows = conn.execute(
                "SELECT * FROM memory_audit WHERE target_id = ? ORDER BY ts DESC LIMIT ?",
                (str(target_id), cap),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM memory_audit ORDER BY ts DESC LIMIT ?",
                (cap,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_blob_taint(self, sha256: str, taint: int) -> int:
        digest = str(sha256 or "").strip().lower()
        if not digest:
            return clamp_taint(taint)
        incoming = clamp_taint(taint)
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT taint FROM blob_taint WHERE sha256 = ?", (digest,)
                ).fetchone()
                if row is None:
                    eff = incoming
                    conn.execute(
                        "INSERT INTO blob_taint (sha256, taint, first_seen_at) VALUES (?, ?, ?)",
                        (digest, eff, now),
                    )
                else:
                    eff = max(clamp_taint(row["taint"]), incoming)
                    if eff != row["taint"]:
                        conn.execute(
                            "UPDATE blob_taint SET taint = ? WHERE sha256 = ?",
                            (eff, digest),
                        )
                conn.execute("COMMIT")
                return eff
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def get_blob_taint(self, sha256: str, default: int = 0) -> int:
        digest = str(sha256 or "").strip().lower()
        if not digest:
            return clamp_taint(default)
        conn = self._get_conn()
        row = conn.execute(
            "SELECT taint FROM blob_taint WHERE sha256 = ?", (digest,)
        ).fetchone()
        if row is None:
            return clamp_taint(default)
        return clamp_taint(row["taint"])

    def recover_incomplete_compaction_jobs(self) -> Dict[str, int]:
        """Crash recovery called on startup: fail unfinished jobs and drop building epochs."""
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_jobs = conn.execute(
                    """
                    UPDATE compaction_jobs
                    SET state = 'failed', error = 'interrupted_on_restart', updated_at = ?
                    WHERE state NOT IN ('done', 'failed')
                    """,
                    (now,),
                )
                bld_ids = [
                    r["id"]
                    for r in conn.execute("SELECT id FROM epochs WHERE status = 'building'").fetchall()
                ]
                for eid in bld_ids:
                    conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (eid,))
                cur_eps = conn.execute("DELETE FROM epochs WHERE status = 'building'")
                conn.execute("COMMIT")
                return {"jobs_failed": cur_jobs.rowcount, "epochs_deleted": cur_eps.rowcount}
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def create_epoch(
        self,
        *,
        chat_id: str,
        parent_id: Optional[str],
        cut_seq: int,
        cut_message_id: str = "",
        status: str = "building",
        header_effort: str = "high",
        prefix_sha: str = "",
        rendered_prefix: str = "",
        items: Optional[Sequence[Dict[str, Any]]] = None,
        overflow_count: int = 0,
        ctx_taint: int = 0,
        ops: Optional[Sequence[Dict[str, Any]]] = None,
        epoch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        eid = epoch_id or uuid.uuid4().hex
        now = time.time()
        items_json = json.dumps(list(items or []), ensure_ascii=False)
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO epochs (
                        id, chat_id, parent_id, cut_seq, cut_message_id, status,
                        header_effort, prefix_sha, rendered_prefix, items_json,
                        overflow_count, ctx_taint, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        chat_id,
                        parent_id,
                        int(cut_seq),
                        str(cut_message_id or ""),
                        str(status or "building"),
                        str(header_effort or "high"),
                        str(prefix_sha or ""),
                        str(rendered_prefix or ""),
                        items_json,
                        max(0, int(overflow_count or 0)),
                        clamp_taint(ctx_taint),
                        now,
                    ),
                )
                for idx, op in enumerate(ops or ()):
                    conn.execute(
                        """
                        INSERT INTO epoch_ops (
                            epoch_id, ord, op, item_id, kind, text, src_seq, quote, taint
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            eid,
                            idx,
                            str(op.get("op") or ""),
                            str(op.get("item_id") or ""),
                            str(op.get("kind") or ""),
                            redact_secrets(str(op.get("text") or "")),
                            int(op.get("src_seq") or 0),
                            redact_secrets(str(op.get("quote") or "")),
                            clamp_taint(op.get("taint", 0)),
                        ),
                    )
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        out = self.get_epoch(eid)
        assert out is not None
        return out

    @staticmethod
    def _decorate_epoch(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        raw_items = d.get("items_json") or "[]"
        try:
            d["items"] = json.loads(raw_items)
        except json.JSONDecodeError:
            d["items"] = []
        return d

    def get_epoch(self, epoch_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM epochs WHERE id = ?", (epoch_id,)).fetchone()
        return self._decorate_epoch(row) if row is not None else None

    def get_active_epoch(self, chat_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT e.* FROM chats c
            JOIN epochs e ON e.id = c.active_epoch_id
            WHERE c.id = ?
            """,
            (chat_id,),
        ).fetchone()
        return self._decorate_epoch(row) if row is not None else None

    def list_epochs(self, chat_id: str, include_ops: bool = False) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM epochs WHERE chat_id = ? ORDER BY cut_seq ASC, created_at ASC",
            (chat_id,),
        ).fetchall()
        out = [self._decorate_epoch(r) for r in rows]
        if include_ops:
            for ep in out:
                ep["ops"] = self.get_epoch_ops(ep["id"])
        return out

    def get_epoch_ops(self, epoch_id: str) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM epoch_ops WHERE epoch_id = ? ORDER BY ord ASC",
            (epoch_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def update_epoch_status(
        self, epoch_id: str, status: str, *, ctx_taint: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        with self._write_lock:
            conn = self._get_conn()
            if ctx_taint is not None:
                conn.execute(
                    "UPDATE epochs SET status = ?, ctx_taint = MAX(ctx_taint, ?) WHERE id = ?",
                    (str(status), clamp_taint(ctx_taint), epoch_id),
                )
            else:
                conn.execute(
                    "UPDATE epochs SET status = ? WHERE id = ?",
                    (str(status), epoch_id),
                )
        return self.get_epoch(epoch_id)

    def delete_epoch(self, epoch_id: str) -> bool:
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (epoch_id,))
            cur = conn.execute("DELETE FROM epochs WHERE id = ?", (epoch_id,))
            return cur.rowcount > 0

    def create_compaction_job(
        self,
        chat_id: str,
        base_epoch_id: Optional[str],
        expected_last_seq: int,
        expected_history_rev: int,
        state: str = "queued",
    ) -> Dict[str, Any]:
        jid = uuid.uuid4().hex
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO compaction_jobs (
                        id, chat_id, base_epoch_id, expected_last_seq,
                        expected_history_rev, state, attempts, error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, '', ?, ?)
                    """,
                    (
                        jid,
                        chat_id,
                        base_epoch_id,
                        int(expected_last_seq),
                        int(expected_history_rev),
                        str(state or "queued"),
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise CompactionBusyError(f"Compaction job already active for chat {chat_id}") from exc
            row = conn.execute("SELECT * FROM compaction_jobs WHERE id = ?", (jid,)).fetchone()
        assert row is not None
        return dict(row)

    def update_compaction_job(self, job_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {"state", "attempts", "error", "expected_last_seq", "expected_history_rev"}
        updates: List[str] = []
        params: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            if k in ("attempts", "expected_last_seq", "expected_history_rev"):
                params.append(int(v or 0))
            else:
                params.append(str(v or ""))
        if not updates:
            conn = self._get_conn()
            return _row_to_dict(
                conn.execute("SELECT * FROM compaction_jobs WHERE id = ?", (job_id,)).fetchone()
            )
        updates.append("updated_at = ?")
        params.append(time.time())
        params.append(job_id)
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(f"UPDATE compaction_jobs SET {', '.join(updates)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM compaction_jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_dict(row)

    def get_latest_compaction_job(self, chat_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM compaction_jobs WHERE chat_id = ? ORDER BY updated_at DESC, created_at DESC LIMIT 1",
            (chat_id,),
        ).fetchone()
        return _row_to_dict(row)

    def get_active_compaction_job(self, chat_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM compaction_jobs WHERE chat_id = ? AND state NOT IN ('done', 'failed') LIMIT 1",
            (chat_id,),
        ).fetchone()
        return _row_to_dict(row)

    def has_active_compaction_job(self) -> bool:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT 1 FROM compaction_jobs WHERE state NOT IN ('done', 'failed') LIMIT 1"
        ).fetchone()
        return row is not None

    def get_chat_last_seq(self, chat_id: str) -> int:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        return int(row["max_seq"]) if row else 0

    def get_chat_max_ctx_taint(self, chat_id: str) -> int:
        conn = self._get_conn()
        m_row = conn.execute(
            "SELECT COALESCE(MAX(ctx_taint), 0) AS mt, COALESCE(MAX(taint), 0) AS mtt FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        e_row = conn.execute(
            "SELECT COALESCE(MAX(ctx_taint), 0) AS et FROM epochs WHERE chat_id = ? AND status IN ('active', 'ready')",
            (chat_id,),
        ).fetchone()
        mt = int(m_row["mt"]) if m_row else 0
        mtt = int(m_row["mtt"]) if m_row else 0
        et = int(e_row["et"]) if e_row else 0
        return clamp_taint(max(mt, mtt, et))

    def get_messages_range(
        self,
        chat_id: str,
        seq_from: int = 1,
        seq_to: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        if seq_to is not None:
            rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? AND seq >= ? AND seq <= ? ORDER BY seq ASC",
                (chat_id, int(seq_from), int(seq_to)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? AND seq >= ? ORDER BY seq ASC",
                (chat_id, int(seq_from)),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_messages_for_chats(
        self,
        chat_ids: Sequence[str],
        seq_from: Optional[int] = None,
        seq_to: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        ids = [str(cid) for cid in chat_ids if cid]
        if not ids:
            return []
        conn = self._get_conn()
        placeholders = ",".join("?" for _ in ids)
        clauses = [f"m.chat_id IN ({placeholders})"]
        params: List[Any] = list(ids)
        if seq_from is not None:
            clauses.append("m.seq >= ?")
            params.append(int(seq_from))
        if seq_to is not None:
            clauses.append("m.seq <= ?")
            params.append(int(seq_to))
        where_sql = " AND ".join(clauses)
        rows = conn.execute(
            f"""
            SELECT m.*, c.title AS chat_title
            FROM messages m
            JOIN chats c ON c.id = m.chat_id
            WHERE {where_sql}
            ORDER BY m.chat_id ASC, m.seq ASC
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def list_project_chat_ids(self, project_id: str) -> List[str]:
        if not project_id:
            return []
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT id FROM chats WHERE project_id = ? ORDER BY updated_at DESC",
            (project_id,),
        ).fetchall()
        return [str(r["id"]) for r in rows]

    def list_memories_for_recall(
        self,
        project_id: str,
        *,
        as_of_ts: Optional[float] = None,
        include_superseded: bool = False,
    ) -> List[Dict[str, Any]]:
        if not project_id:
            return []
        conn = self._get_conn()
        now = time.time()
        rows = conn.execute(
            """
            SELECT m.*,
                   COALESCE((SELECT msg.seq FROM messages msg WHERE msg.origin_message_id = m.source_message_id AND msg.chat_id = m.source_chat_id LIMIT 1), 0) AS src_seq
            FROM memories m
            WHERE m.project_id = ?
              AND m.status NOT IN ('undone', 'rejected', 'proposed', 'conflict_review')
            ORDER BY m.valid_from DESC, m.updated_at DESC
            """,
            (project_id,),
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = self._decorate_memory(r, now)
            vf = d.get("valid_from")
            vt = d.get("valid_to")
            if vf is None:
                vf = d.get("created_at")
                d["valid_from"] = vf
            if as_of_ts is not None:
                if vf is not None and float(vf) > as_of_ts:
                    continue
                if vt is not None and float(vt) <= as_of_ts:
                    continue
                if d.get("status") == "dropped" and d.get("badge") != "SUPERSEDED":
                    continue
            elif not include_superseded:
                if d.get("status") != "active" or vt is not None:
                    continue
            else:
                if d.get("status") != "active" and d.get("badge") != "SUPERSEDED":
                    continue
            out.append(d)
        return out

    def search_messages_fts(
        self,
        fts_query: str,
        allowed_chat_ids: Sequence[str],
        limit: int = 50,
    ) -> List[Tuple[str, float]]:
        if not fts_query or not allowed_chat_ids:
            return []
        ids = [str(c) for c in allowed_chat_ids if c]
        placeholders = ",".join("?" for _ in ids)
        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""
                SELECT message_id, bm25(messages_fts) AS rank
                FROM messages_fts
                WHERE messages_fts MATCH ? AND chat_id IN ({placeholders})
                ORDER BY rank ASC
                LIMIT ?
                """,
                [fts_query] + ids + [max(1, int(limit))],
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(str(r["message_id"]), 1.0 / (1.0 + max(0.0, -float(r["rank"]) * -1.0 if float(r["rank"]) > 0 else 0.0))) if float(r["rank"]) >= 0 else (str(r["message_id"]), 1.0 + min(100.0, -float(r["rank"]))) for r in rows]

    def search_memories_fts(
        self,
        fts_query: str,
        project_id: str,
        limit: int = 50,
    ) -> List[Tuple[str, float]]:
        if not fts_query or not project_id:
            return []
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """
                SELECT memory_id, bm25(memories_fts) AS rank
                FROM memories_fts
                WHERE memories_fts MATCH ? AND project_id = ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, project_id, max(1, int(limit))),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            (str(r["memory_id"]), (1.0 + min(100.0, -float(r["rank"]))) if float(r["rank"]) < 0 else 1.0 / (1.0 + float(r["rank"])))
            for r in rows
        ]

    def cas_swap_epoch(
        self,
        *,
        chat_id: str,
        job_id: str,
        new_epoch_id: str,
        base_epoch_id: Optional[str],
        expected_last_seq: int,
        expected_history_rev: int,
    ) -> Dict[str, Any]:
        """Atomic Step-6 CAS swap inside a single BEGIN IMMEDIATE transaction."""
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                chat_row = conn.execute(
                    "SELECT id, active_epoch_id, history_rev FROM chats WHERE id = ?",
                    (chat_id,),
                ).fetchone()
                if chat_row is None:
                    conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (new_epoch_id,))
                    conn.execute("DELETE FROM epochs WHERE id = ?", (new_epoch_id,))
                    conn.execute(
                        "UPDATE compaction_jobs SET state = 'failed', error = 'chat_deleted', updated_at = ? WHERE id = ?",
                        (now, job_id),
                    )
                    conn.execute("COMMIT")
                    return {"status": "discarded", "reason": "chat_deleted"}

                cur_rev = int(chat_row["history_rev"] or 0)
                if cur_rev != int(expected_history_rev):
                    conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (new_epoch_id,))
                    conn.execute("DELETE FROM epochs WHERE id = ?", (new_epoch_id,))
                    conn.execute(
                        "UPDATE compaction_jobs SET state = 'failed', error = 'history_rev_changed', updated_at = ? WHERE id = ?",
                        (now, job_id),
                    )
                    conn.execute("COMMIT")
                    return {"status": "discarded", "reason": "history_rev_changed"}

                if (chat_row["active_epoch_id"] or None) != (base_epoch_id or None):
                    conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (new_epoch_id,))
                    conn.execute("DELETE FROM epochs WHERE id = ?", (new_epoch_id,))
                    conn.execute(
                        "UPDATE compaction_jobs SET state = 'failed', error = 'base_epoch_changed', updated_at = ? WHERE id = ?",
                        (now, job_id),
                    )
                    conn.execute("COMMIT")
                    return {"status": "discarded", "reason": "base_epoch_changed"}

                seq_row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
                last_seq = int(seq_row["max_seq"]) if seq_row else 0
                if last_seq < int(expected_last_seq):
                    conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (new_epoch_id,))
                    conn.execute("DELETE FROM epochs WHERE id = ?", (new_epoch_id,))
                    conn.execute(
                        "UPDATE compaction_jobs SET state = 'failed', error = 'history_shrunk', updated_at = ? WHERE id = ?",
                        (now, job_id),
                    )
                    conn.execute("COMMIT")
                    return {"status": "discarded", "reason": "history_shrunk"}

                if last_seq > int(expected_last_seq):
                    conn.execute("COMMIT")
                    return {"status": "rebase", "last_seq": last_seq}

                if base_epoch_id:
                    conn.execute(
                        "UPDATE epochs SET status = 'retired' WHERE id = ? AND chat_id = ?",
                        (base_epoch_id, chat_id),
                    )
                conn.execute(
                    "UPDATE epochs SET status = 'active' WHERE id = ? AND chat_id = ?",
                    (new_epoch_id, chat_id),
                )
                conn.execute(
                    "UPDATE chats SET active_epoch_id = ?, updated_at = ? WHERE id = ?",
                    (new_epoch_id, now, chat_id),
                )
                conn.execute(
                    "UPDATE compaction_jobs SET state = 'done', error = '', updated_at = ? WHERE id = ?",
                    (now, job_id),
                )
                conn.execute("COMMIT")
                return {
                    "status": "swapped",
                    "active_epoch_id": new_epoch_id,
                    "last_seq": last_seq,
                }
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def compute_turn_log_hash(self, chat_id: str) -> str:
        """SHA-256 hash over the full lossless turn log for verifying zero-loss invariants."""
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT seq, id, role, content, reasoning_content, tool_calls_json,
                   memory_tail, taint, ctx_taint, blob_sha
            FROM messages WHERE chat_id = ? ORDER BY seq ASC
            """,
            (chat_id,),
        ).fetchall()
        payload = json.dumps([dict(r) for r in rows], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
