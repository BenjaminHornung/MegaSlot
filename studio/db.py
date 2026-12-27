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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from studio.archive import (
    CORPUS_SOLID_BLOCK_CHUNKS,
    DEFAULT_COMPRESSION_PROFILE,
    DEFAULT_HOT_TAIL_MESSAGES,
    KIND_ATTACHMENT_BLOB,
    KIND_ATTACHMENT_INLINE,
    KIND_CORPUS_BLOCK,
    KIND_MESSAGE_PAGE,
    MESSAGE_ARCHIVE_PAGE_SIZE,
    ChatArchiveStore,
)
from studio.corpus import chunk_document_text, normalize_corpus_text
from studio.memory_bank import TAINT_ATTACHMENT, clamp_taint, redact_secrets
from studio.system_prompt import CURRENT_PROMPT_VERSION

VALID_EFFORTS = ("none", "low", "high", "max", "persist")
VALID_WEB_MODES = ("off", "auto", "tinyfish", "ddg")


class CompactionBusyError(Exception):
    """Raised when an active compaction job already exists for a chat."""


class AttachmentLinkConflictError(ValueError):
    """Raised when an attachment is not eligible for draft promotion."""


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
    corpus_tools_ever_enabled INTEGER NOT NULL DEFAULT 0,
    table_tools_ever_enabled INTEGER NOT NULL DEFAULT 0,
    compute_tools_ever_enabled INTEGER NOT NULL DEFAULT 0,
    prompt_version INTEGER NOT NULL DEFAULT 1,
    mounted_folders_json TEXT NOT NULL DEFAULT '[]',
    approved_fetch_urls_json TEXT NOT NULL DEFAULT '[]',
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
    compaction_enabled INTEGER NOT NULL DEFAULT 1,
    lora_adapter TEXT DEFAULT NULL,
    artifacts_scanned_seq INTEGER NOT NULL DEFAULT 0,
    ab_run_id TEXT DEFAULT NULL,
    import_batch_id TEXT DEFAULT NULL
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
    archive_offset INTEGER NOT NULL DEFAULT 0,
    archive_length INTEGER NOT NULL DEFAULT 0,
    archive_item_idx INTEGER NOT NULL DEFAULT 0,
    is_archived INTEGER NOT NULL DEFAULT 0,
    persist_status TEXT NOT NULL DEFAULT '',
    persist_open_items TEXT NOT NULL DEFAULT '',
    job_id TEXT DEFAULT NULL,
    temperature REAL DEFAULT NULL,
    lora_adapter TEXT DEFAULT NULL,
    turn_status TEXT NOT NULL DEFAULT '',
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
    import_batch_id TEXT DEFAULT NULL,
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

CREATE TABLE IF NOT EXISTS chat_images (
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    img_num INTEGER NOT NULL,
    message_id TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL,
    url_sha256 TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    domain TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'search_thumbnail',
    created_at REAL NOT NULL,
    PRIMARY KEY(chat_id, img_num)
);
CREATE INDEX IF NOT EXISTS idx_chat_images_chat_url ON chat_images(chat_id, url_sha256);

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
    corpus_doc_id TEXT NOT NULL DEFAULT '',
    full_chars INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    block_32k_count INTEGER NOT NULL DEFAULT 0,
    render_mode TEXT NOT NULL DEFAULT '',
    inline_text TEXT NOT NULL DEFAULT '',
    blob_archive_offset INTEGER NOT NULL DEFAULT 0,
    blob_archive_length INTEGER NOT NULL DEFAULT 0,
    blob_compressed_bytes INTEGER NOT NULL DEFAULT 0,
    blob_archive_codec TEXT NOT NULL DEFAULT '',
    inline_archive_offset INTEGER NOT NULL DEFAULT 0,
    inline_archive_length INTEGER NOT NULL DEFAULT 0,
    preload_full INTEGER NOT NULL DEFAULT 0,
    blob BLOB,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    attachment_id TEXT NOT NULL REFERENCES attachments(id) ON DELETE CASCADE,
    corpus_doc_id TEXT NOT NULL,
    chat_id TEXT DEFAULT NULL,
    project_id TEXT DEFAULT NULL,
    filename TEXT NOT NULL,
    chunk_idx INTEGER NOT NULL,
    block_8k_idx INTEGER NOT NULL DEFAULT 0,
    block_32k_idx INTEGER NOT NULL DEFAULT 0,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    byte_offset INTEGER NOT NULL,
    byte_length INTEGER NOT NULL,
    est_tokens INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    taint INTEGER NOT NULL DEFAULT 3,
    text TEXT NOT NULL DEFAULT '',
    archive_offset INTEGER NOT NULL DEFAULT 0,
    archive_length INTEGER NOT NULL DEFAULT 0,
    archive_item_idx INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS corpus_chunks_fts USING fts5(
    filename,
    text,
    content='',
    contentless_delete=1
);

CREATE TRIGGER IF NOT EXISTS corpus_chunks_ad AFTER DELETE ON corpus_chunks BEGIN
    DELETE FROM corpus_chunks_fts WHERE rowid = old.id;
END;

CREATE TABLE IF NOT EXISTS studio_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS prompt_templates (
    id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS message_versions (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    user_message_id TEXT NOT NULL,
    version_num INTEGER NOT NULL,
    user_content TEXT NOT NULL DEFAULT '',
    user_effort TEXT NOT NULL DEFAULT '',
    user_memory_tail TEXT NOT NULL DEFAULT '',
    user_taint INTEGER NOT NULL DEFAULT 0,
    user_ctx_taint INTEGER NOT NULL DEFAULT 0,
    assistant_content TEXT NOT NULL DEFAULT '',
    assistant_reasoning TEXT NOT NULL DEFAULT '',
    assistant_tool_calls_json TEXT NOT NULL DEFAULT '',
    assistant_effort TEXT NOT NULL DEFAULT '',
    think_tokens INTEGER NOT NULL DEFAULT 0,
    answer_tokens INTEGER NOT NULL DEFAULT 0,
    think_ms REAL NOT NULL DEFAULT 0,
    tool_ms REAL NOT NULL DEFAULT 0,
    total_ms REAL NOT NULL DEFAULT 0,
    decode_tps REAL NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    assistant_taint INTEGER NOT NULL DEFAULT 0,
    assistant_ctx_taint INTEGER NOT NULL DEFAULT 0,
    assistant_temperature REAL DEFAULT NULL,
    assistant_lora_adapter TEXT DEFAULT NULL,
    assistant_turn_status TEXT NOT NULL DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS ab_runs (
    id TEXT PRIMARY KEY,
    source_chat_id TEXT NOT NULL,
    source_message_id TEXT DEFAULT NULL,
    prompt_text TEXT NOT NULL DEFAULT '',
    frozen_memory_tail TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'preparing',
    winner_arm_id TEXT DEFAULT NULL,
    error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS ab_arms (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES ab_runs(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    chat_id TEXT DEFAULT NULL,
    job_id TEXT DEFAULT NULL,
    effort TEXT NOT NULL DEFAULT 'high',
    temperature REAL DEFAULT NULL,
    lora_adapter TEXT DEFAULT NULL,
    is_existing_answer INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'queued',
    error TEXT NOT NULL DEFAULT '',
    assistant_message_id TEXT DEFAULT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    cache_hint TEXT NOT NULL DEFAULT 'warm',
    created_at REAL NOT NULL,
    finished_at REAL DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS import_batches (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'staged',
    manifest_sha TEXT NOT NULL DEFAULT '',
    trusted INTEGER NOT NULL DEFAULT 0,
    counts_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    committed_at REAL DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS import_id_map (
    batch_id TEXT NOT NULL REFERENCES import_batches(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    old_id TEXT NOT NULL,
    new_id TEXT NOT NULL,
    PRIMARY KEY(batch_id, kind, old_id)
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'code',
    lang TEXT NOT NULL DEFAULT '',
    head_version INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact_versions (
    id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE CASCADE,
    version_num INTEGER NOT NULL,
    source_kind TEXT NOT NULL DEFAULT 'fence',
    message_id TEXT DEFAULT NULL,
    turn_version_num INTEGER NOT NULL DEFAULT 0,
    fence_idx INTEGER NOT NULL DEFAULT -1,
    attachment_id TEXT DEFAULT NULL,
    content_text TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    taint INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    UNIQUE(artifact_id, version_num)
);

CREATE TABLE IF NOT EXISTS turn_jobs (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    position INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT 'prompt',
    state TEXT NOT NULL DEFAULT 'queued',
    spec_json TEXT NOT NULL DEFAULT '{}',
    not_before REAL DEFAULT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    auto_continue_left INTEGER NOT NULL DEFAULT 0,
    turn_id TEXT DEFAULT NULL,
    user_message_id TEXT DEFAULT NULL,
    result_message_id TEXT DEFAULT NULL,
    result_status TEXT NOT NULL DEFAULT '',
    open_items_json TEXT NOT NULL DEFAULT '[]',
    error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    started_at REAL DEFAULT NULL,
    finished_at REAL DEFAULT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_chat_seq ON messages(chat_id, seq);
CREATE UNIQUE INDEX IF NOT EXISTS idx_msg_versions_num ON message_versions(user_message_id, version_num);
CREATE INDEX IF NOT EXISTS idx_msg_versions_chat ON message_versions(chat_id, user_message_id, version_num);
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

    def __init__(
        self,
        db_path: str | os.PathLike[str],
        *,
        archive_dir: Optional[str | os.PathLike[str]] = None,
        compression_profile: str = DEFAULT_COMPRESSION_PROFILE,
        hot_tail_messages: int = DEFAULT_HOT_TAIL_MESSAGES,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_arc = (
            Path(archive_dir).expanduser().resolve()
            if archive_dir is not None and str(archive_dir).strip()
            else (self.db_path.parent / "archives")
        )
        self.archive_store = ChatArchiveStore(
            resolved_arc,
            compression_profile=compression_profile,
        )
        self.hot_tail_messages = max(4, min(200, int(hot_tail_messages)))
        self._local = threading.local()
        self._conn_epoch = 0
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
        ep = getattr(self._local, "conn_epoch", -1)
        if conn is not None and ep == self._conn_epoch:
            return conn
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None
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
        self._local.conn_epoch = self._conn_epoch
        with self._conn_lock:
            self._conns.append(conn)
        return conn

    def reset_connections_after_restore(self) -> None:
        """Close all pooled SQLite connections and bump epoch so threads re-open the restored DB."""
        with self._conn_lock:
            self._conn_epoch += 1
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")
        self._closed = False
        self._bump_fts_version()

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
            if "corpus_tools_ever_enabled" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN corpus_tools_ever_enabled INTEGER NOT NULL DEFAULT 0;")
            if "table_tools_ever_enabled" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN table_tools_ever_enabled INTEGER NOT NULL DEFAULT 0;")
            if "compute_tools_ever_enabled" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN compute_tools_ever_enabled INTEGER NOT NULL DEFAULT 0;")
            if "prompt_version" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN prompt_version INTEGER NOT NULL DEFAULT 1;")
            if "mounted_folders_json" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN mounted_folders_json TEXT NOT NULL DEFAULT '[]';")
            if "approved_fetch_urls_json" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN approved_fetch_urls_json TEXT NOT NULL DEFAULT '[]';")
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
            if "lora_adapter" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN lora_adapter TEXT DEFAULT NULL;")
            if "artifacts_scanned_seq" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN artifacts_scanned_seq INTEGER NOT NULL DEFAULT 0;")
            if "ab_run_id" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN ab_run_id TEXT DEFAULT NULL;")
            if "import_batch_id" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN import_batch_id TEXT DEFAULT NULL;")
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
            if msg_cols and "archive_offset" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN archive_offset INTEGER NOT NULL DEFAULT 0;")
            if msg_cols and "archive_length" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN archive_length INTEGER NOT NULL DEFAULT 0;")
            if msg_cols and "archive_item_idx" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN archive_item_idx INTEGER NOT NULL DEFAULT 0;")
            if msg_cols and "is_archived" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN is_archived INTEGER NOT NULL DEFAULT 0;")
            if msg_cols and "persist_status" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN persist_status TEXT NOT NULL DEFAULT '';")
            if msg_cols and "persist_open_items" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN persist_open_items TEXT NOT NULL DEFAULT '';")
            if msg_cols and "job_id" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN job_id TEXT DEFAULT NULL;")
            if msg_cols and "temperature" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN temperature REAL DEFAULT NULL;")
            if msg_cols and "lora_adapter" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN lora_adapter TEXT DEFAULT NULL;")
            if msg_cols and "turn_status" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN turn_status TEXT NOT NULL DEFAULT '';")
            mv_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(message_versions)").fetchall()
            }
            if mv_cols and "assistant_temperature" not in mv_cols:
                conn.execute("ALTER TABLE message_versions ADD COLUMN assistant_temperature REAL DEFAULT NULL;")
            if mv_cols and "assistant_lora_adapter" not in mv_cols:
                conn.execute("ALTER TABLE message_versions ADD COLUMN assistant_lora_adapter TEXT DEFAULT NULL;")
            if mv_cols and "assistant_turn_status" not in mv_cols:
                conn.execute("ALTER TABLE message_versions ADD COLUMN assistant_turn_status TEXT NOT NULL DEFAULT '';")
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
            if mem_cols and "import_batch_id" not in mem_cols:
                conn.execute("ALTER TABLE memories ADD COLUMN import_batch_id TEXT DEFAULT NULL;")
            if mem_cols:
                conn.execute("UPDATE memories SET valid_from = created_at WHERE valid_from IS NULL;")
            att_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(attachments)").fetchall()
            }
            if att_cols and "sort_order" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "corpus_doc_id" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN corpus_doc_id TEXT NOT NULL DEFAULT '';")
            if att_cols and "full_chars" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN full_chars INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "chunk_count" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "block_32k_count" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN block_32k_count INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "render_mode" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN render_mode TEXT NOT NULL DEFAULT '';")
            if att_cols and "inline_text" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN inline_text TEXT NOT NULL DEFAULT '';")
            if att_cols and "blob_archive_offset" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN blob_archive_offset INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "blob_archive_length" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN blob_archive_length INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "blob_compressed_bytes" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN blob_compressed_bytes INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "blob_archive_codec" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN blob_archive_codec TEXT NOT NULL DEFAULT '';")
            if att_cols and "inline_archive_offset" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN inline_archive_offset INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "inline_archive_length" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN inline_archive_length INTEGER NOT NULL DEFAULT 0;")
            if att_cols and "preload_full" not in att_cols:
                conn.execute("ALTER TABLE attachments ADD COLUMN preload_full INTEGER NOT NULL DEFAULT 0;")
            if att_cols:
                conn.execute("UPDATE attachments SET corpus_doc_id = id WHERE corpus_doc_id = '';")
                conn.execute("UPDATE attachments SET full_chars = length(extracted_text) WHERE full_chars = 0 AND kind = 'document' AND length(extracted_text) > 0;")
            cc_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(corpus_chunks)").fetchall()
            }
            if cc_cols and "archive_offset" not in cc_cols:
                conn.execute("ALTER TABLE corpus_chunks ADD COLUMN archive_offset INTEGER NOT NULL DEFAULT 0;")
            if cc_cols and "archive_length" not in cc_cols:
                conn.execute("ALTER TABLE corpus_chunks ADD COLUMN archive_length INTEGER NOT NULL DEFAULT 0;")
            if cc_cols and "archive_item_idx" not in cc_cols:
                conn.execute("ALTER TABLE corpus_chunks ADD COLUMN archive_item_idx INTEGER NOT NULL DEFAULT 0;")
            # Migrate legacy non-contentless corpus_chunks_fts to contentless FTS5 (zero duplicate raw text!).
            fts_meta = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'corpus_chunks_fts'"
            ).fetchone()
            if fts_meta is not None and "content=''" not in str(fts_meta["sql"] or "").replace('"', "'"):
                conn.execute("DROP TRIGGER IF EXISTS corpus_chunks_ad;")
                conn.execute("DROP TABLE IF EXISTS corpus_chunks_fts;")
                conn.execute(
                    "CREATE VIRTUAL TABLE corpus_chunks_fts USING fts5(filename, text, content='', contentless_delete=1);"
                )
                conn.execute(
                    "CREATE TRIGGER corpus_chunks_ad AFTER DELETE ON corpus_chunks BEGIN "
                    "DELETE FROM corpus_chunks_fts WHERE rowid = old.id; END;"
                )
                existing_cc = conn.execute("SELECT id, filename, text FROM corpus_chunks WHERE text != ''").fetchall()
                for row_cc in existing_cc:
                    conn.execute(
                        "INSERT INTO corpus_chunks_fts(rowid, filename, text) VALUES (?, ?, ?)",
                        (int(row_cc["id"]), str(row_cc["filename"]), redact_secrets(str(row_cc["text"]))),
                    )
            cand_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(memory_candidates)").fetchall()
            }
            if cand_cols and "source_message_id" not in cand_cols:
                conn.execute("ALTER TABLE memory_candidates ADD COLUMN source_message_id TEXT DEFAULT NULL;")
            # Post-migration indexes (safe on legacy DBs that lacked migrated columns).
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chats_project ON chats(project_id, archived, pinned DESC, updated_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_attachments_msg ON attachments(message_id, sort_order, created_at);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_corpus_chunks_att ON corpus_chunks(attachment_id, chunk_idx);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_corpus_chunks_chat ON corpus_chunks(chat_id, corpus_doc_id, chunk_idx);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_corpus_chunks_proj ON corpus_chunks(project_id, corpus_doc_id, chunk_idx);")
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
            conn.execute("CREATE INDEX IF NOT EXISTS idx_artifacts_chat ON artifacts(chat_id, updated_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_artifacts_chat_filename ON artifacts(chat_id, filename);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_artifact_versions_art ON artifact_versions(artifact_id, version_num);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_artifact_versions_msg ON artifact_versions(message_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_turn_jobs_queue ON turn_jobs(state, position ASC, created_at ASC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_turn_jobs_chat ON turn_jobs(chat_id, position ASC, created_at ASC);")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_running_turn_job "
                "ON turn_jobs(state) WHERE state = 'running';"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_job_id ON messages(job_id) WHERE job_id IS NOT NULL;")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chats_parent ON chats(parent_chat_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chats_ab_run ON chats(ab_run_id) WHERE ab_run_id IS NOT NULL;")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ab_arms_run ON ab_arms(run_id, label);")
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

    def write_operation_lock(self) -> threading.RLock:
        """Return the reentrant lock serializing DB references with archive frame writes.

        Lock ordering is StudioDB write lock -> ChatArchiveStore directory lock ->
        per-scope lock. Callers must never acquire those archive locks in reverse order.
        Hydration refreshes DB references and holds this lock through frame reads. Compaction
        keeps it until recovery backups are restored or discarded, excluding the backup guard.
        """
        return self._write_lock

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
        prompt_version: int = CURRENT_PROMPT_VERSION,
        compute_tools_ever_enabled: int = 0,
        lora_adapter: Optional[str] = None,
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
        norm_lora: Optional[str] = None
        if lora_adapter is not None:
            norm_lora = str(lora_adapter).strip()[:120]
        chat_id = uuid.uuid4().hex
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO chats (
                    id, title, title_source, created_at, updated_at,
                    header_effort, current_effort, temperature, max_runtime_s,
                    web_mode, prompt_version, compute_tools_ever_enabled,
                    system_prompt, pinned, archived, project_id, lora_adapter
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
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
                    max(1, int(prompt_version or CURRENT_PROMPT_VERSION)),
                    1 if compute_tools_ever_enabled else 0,
                    str(system_prompt or ""),
                    project_id,
                    norm_lora,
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
        include_ab_arms: bool = False,
    ) -> List[Dict[str, Any]]:
        query = (q or "").strip()
        conn = self._get_conn()
        clauses: List[str] = []
        filter_params: List[Any] = []
        if not include_archived:
            clauses.append("c.archived = 0")
        if not include_ab_arms:
            clauses.append("c.ab_run_id IS NULL")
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

    # ------------------------------------------------------------------
    # Transparent on-the-fly hydration from per-chat MSARC1 archives
    # ------------------------------------------------------------------
    def _hydrate_message_dicts(
        self, chat_id: str, msgs: List[Dict[str, Any]], *, parse_tools: bool = False
    ) -> List[Dict[str, Any]]:
        """Hydrate offloaded messages after refreshing their references under the write lock."""
        if not msgs:
            return msgs
        archived = [d for d in msgs if int(d.get("is_archived") or 0)]
        if archived:
            frame_cache: Dict[Tuple[int, int], Any] = {}
            # Lock order: StudioDB write lock -> archive directory lock -> per-scope lock.
            # Refreshing after the caller's unlocked snapshot prevents stale-offset reads.
            with self.write_operation_lock():
                conn = self._get_conn()
                for d in archived:
                    msg_id = str(d.get("id") or "")
                    if not msg_id:
                        raise RuntimeError("Archived message hydration requires a message id")
                    row = conn.execute(
                        "SELECT * FROM messages WHERE id = ? AND chat_id = ?",
                        (msg_id, str(chat_id)),
                    ).fetchone()
                    if row is None:
                        raise RuntimeError(f"Message row missing during archive hydration: {msg_id}")
                    d.update(dict(row))
                    if not int(d.get("is_archived") or 0):
                        continue
                    archive_length = int(d.get("archive_length") or 0)
                    if archive_length <= 0:
                        raise RuntimeError(f"Archived message has no archive span: {msg_id}")
                    span = (int(d["archive_offset"]), archive_length)
                    if span not in frame_cache:
                        frame_cache[span] = self.archive_store.read_json_frame("chat", str(chat_id), span[0], span[1])
                    page = frame_cache[span]
                    idx = int(d.get("archive_item_idx") or 0)
                    if not isinstance(page, list) or not 0 <= idx < len(page) or not isinstance(page[idx], dict):
                        raise RuntimeError(f"Archived message page item missing during hydration: {msg_id}")
                    item = page[idx]
                    d["content"] = str(item.get("content") or "")
                    d["reasoning_content"] = str(item.get("reasoning_content") or "")
                    d["tool_calls_json"] = str(item.get("tool_calls_json") or "")
                    d["memory_tail"] = str(item.get("memory_tail") or "")
        if parse_tools:
            for d in msgs:
                raw_tc = d.get("tool_calls_json") or ""
                if raw_tc:
                    try:
                        d["tool_records"] = json.loads(raw_tc)
                    except json.JSONDecodeError:
                        d["tool_records"] = []
                else:
                    d["tool_records"] = []
        for d in msgs:
            d["persist_status"] = str(d.get("persist_status") or "")
            raw_poi = d.get("persist_open_items")
            if isinstance(raw_poi, list):
                d["persist_open_items"] = [str(x) for x in raw_poi]
            elif isinstance(raw_poi, str) and raw_poi.strip():
                try:
                    parsed_poi = json.loads(raw_poi)
                    d["persist_open_items"] = [str(x) for x in parsed_poi] if isinstance(parsed_poi, list) else []
                except json.JSONDecodeError:
                    d["persist_open_items"] = []
            else:
                d["persist_open_items"] = []
        return msgs

    def _hydrate_attachment_dict(self, d: Dict[str, Any], *, include_blob: bool = False) -> Dict[str, Any]:
        needs_blob = include_blob and d.get("blob") is None
        needs_inline = not d.get("inline_text") and int(d.get("inline_archive_length") or 0) > 0
        if not (needs_blob or needs_inline):
            return d
        with self.write_operation_lock():
            att_id = str(d.get("id") or "")
            if not att_id:
                raise RuntimeError("Attachment archive hydration requires an attachment id")
            row = self._get_conn().execute(
                """
                SELECT chat_id, blob, inline_text,
                       blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                       inline_archive_offset, inline_archive_length
                FROM attachments WHERE id = ?
                """,
                (att_id,),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"Attachment row missing during archive hydration: {att_id}")
            fresh = dict(row)
            # Preserve the caller's key set (notably no blob key for metadata-only reads).
            for key in (
                "chat_id", "inline_text",
                "blob_archive_offset", "blob_archive_length", "blob_compressed_bytes", "blob_archive_codec",
                "inline_archive_offset", "inline_archive_length",
            ):
                if key in d:
                    d[key] = fresh[key]
            if include_blob or "blob" in d:
                d["blob"] = fresh["blob"]
            scope = "chat" if d.get("chat_id") else "draft"
            scope_id = str(d["chat_id"]) if d.get("chat_id") else att_id
            if include_blob and d.get("blob") is None and int(d.get("blob_archive_length") or 0) > 0:
                d["blob"] = self.archive_store.read_frame_bytes(
                    scope, scope_id, int(d["blob_archive_offset"]), int(d["blob_archive_length"])
                )
            if not d.get("inline_text") and int(d.get("inline_archive_length") or 0) > 0:
                raw_inline = self.archive_store.read_frame_bytes(
                    scope, scope_id, int(d["inline_archive_offset"]), int(d["inline_archive_length"])
                )
                d["inline_text"] = raw_inline.decode("utf-8", errors="replace")
        return d

    def _hydrate_corpus_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not chunks:
            return chunks
        candidates = [c for c in chunks if not c.get("text")]
        if candidates:
            frame_cache: Dict[Tuple[str, str, int, int], Any] = {}
            with self.write_operation_lock():
                conn = self._get_conn()
                for c in candidates:
                    chunk_id = c.get("id")
                    if chunk_id is None:
                        raise RuntimeError("Corpus archive hydration requires a chunk id")
                    row = conn.execute(
                        "SELECT * FROM corpus_chunks WHERE id = ?",
                        (int(chunk_id),),
                    ).fetchone()
                    if row is None:
                        raise RuntimeError(f"Corpus chunk row missing during archive hydration: {chunk_id}")
                    c.update(dict(row))
                    if c.get("text"):
                        continue
                    archive_length = int(c.get("archive_length") or 0)
                    if archive_length <= 0:
                        continue
                    scope = "chat" if c.get("chat_id") else "draft"
                    scope_id = str(c["chat_id"]) if c.get("chat_id") else str(c["attachment_id"])
                    key = (scope, scope_id, int(c["archive_offset"]), archive_length)
                    if key not in frame_cache:
                        frame_cache[key] = self.archive_store.read_json_frame(scope, scope_id, key[2], key[3])
                    arr = frame_cache[key]
                    idx = int(c.get("archive_item_idx") or 0)
                    if not isinstance(arr, list) or not 0 <= idx < len(arr):
                        raise RuntimeError(f"Corpus archive item missing during hydration: {chunk_id}")
                    c["text"] = str(arr[idx])
        return chunks

    def get_chat(
        self,
        chat_id: str,
        include_messages: bool = True,
        *,
        message_limit: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None:
            return None
        chat = dict(row)
        cnt_row = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(is_archived), 0) AS arch_n FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        total_messages = int(cnt_row["n"]) if cnt_row else 0
        archived_count = int(cnt_row["arch_n"]) if cnt_row else 0
        chat["message_count"] = total_messages
        chat["total_messages"] = total_messages
        chat["archived_count"] = archived_count

        if include_messages:
            if message_limit is not None and int(message_limit) > 0:
                lim = max(1, min(500, int(message_limit)))
                msg_rows = list(
                    reversed(
                        conn.execute(
                            "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq DESC, created_at DESC LIMIT ?",
                            (chat_id, lim),
                        ).fetchall()
                    )
                )
            else:
                msg_rows = conn.execute(
                    "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq ASC, created_at ASC",
                    (chat_id,),
                ).fetchall()
            msgs = [dict(r) for r in msg_rows]
            self._hydrate_message_dicts(chat_id, msgs, parse_tools=True)
            msg_ids = [m["id"] for m in msgs]
            att_map = self.get_attachments_for_chat(chat_id, message_ids=msg_ids if message_limit else None)
            for m in msgs:
                m["attachments"] = att_map.get(m["id"], [])
            self._attach_version_meta(chat_id, msgs)
            chat["messages"] = msgs
            oldest_seq = int(msgs[0]["seq"]) if msgs else 0
            chat["oldest_loaded_seq"] = oldest_seq
            if message_limit is not None and int(message_limit) > 0 and msgs:
                older_row = conn.execute(
                    "SELECT 1 FROM messages WHERE chat_id = ? AND seq < ? LIMIT 1",
                    (chat_id, oldest_seq),
                ).fetchone()
                chat["has_more_before"] = older_row is not None
            else:
                chat["has_more_before"] = False
            chat["archive_stats"] = self.archive_store.get_chat_archive_stats(chat_id)
        return chat

    def get_messages_page(
        self,
        chat_id: str,
        *,
        before_seq: Optional[int] = None,
        limit: int = 30,
        target_message_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Lazily fetch & decompress an older slice of messages on the fly (scroll-up or Ctrl+K jump)."""
        conn = self._get_conn()
        chat_row = conn.execute("SELECT id FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if chat_row is None:
            return None
        lim = max(1, min(200, int(limit or 30)))
        cnt_row = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(is_archived), 0) AS arch_n FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        total_messages = int(cnt_row["n"]) if cnt_row else 0
        archived_count = int(cnt_row["arch_n"]) if cnt_row else 0

        contiguous = True
        if target_message_id:
            t_row = conn.execute(
                "SELECT seq FROM messages WHERE id = ? AND chat_id = ?",
                (str(target_message_id), chat_id),
            ).fetchone()
            if t_row is None:
                return {
                    "messages": [],
                    "has_more_before": False,
                    "has_more_after": False,
                    "oldest_loaded_seq": int(before_seq or 0),
                    "total_messages": total_messages,
                    "archived_count": archived_count,
                    "contiguous": True,
                }
            target_seq = int(t_row["seq"])
            start_seq = max(1, target_seq - 6)
            if before_seq is not None and int(before_seq) > target_seq and (int(before_seq) - start_seq) <= 200:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE chat_id = ? AND seq >= ? AND seq < ? ORDER BY seq ASC",
                    (chat_id, start_seq, int(before_seq)),
                ).fetchall()
            else:
                contiguous = False
                rows = conn.execute(
                    "SELECT * FROM messages WHERE chat_id = ? AND seq >= ? ORDER BY seq ASC LIMIT ?",
                    (chat_id, start_seq, max(lim, 30)),
                ).fetchall()
        elif before_seq is not None:
            rows = list(
                reversed(
                    conn.execute(
                        "SELECT * FROM messages WHERE chat_id = ? AND seq < ? ORDER BY seq DESC LIMIT ?",
                        (chat_id, int(before_seq), lim),
                    ).fetchall()
                )
            )
        else:
            rows = list(
                reversed(
                    conn.execute(
                        "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq DESC LIMIT ?",
                        (chat_id, lim),
                    ).fetchall()
                )
            )

        msgs = [dict(r) for r in rows]
        self._hydrate_message_dicts(chat_id, msgs, parse_tools=True)
        att_map = self.get_attachments_for_chat(chat_id, message_ids=[m["id"] for m in msgs])
        for m in msgs:
            m["attachments"] = att_map.get(m["id"], [])
        self._attach_version_meta(chat_id, msgs)

        oldest_seq = int(msgs[0]["seq"]) if msgs else 0
        newest_seq = int(msgs[-1]["seq"]) if msgs else 0
        has_more_before = (
            conn.execute(
                "SELECT 1 FROM messages WHERE chat_id = ? AND seq < ? LIMIT 1",
                (chat_id, oldest_seq),
            ).fetchone()
            is not None
            if msgs
            else False
        )
        has_more_after = (
            conn.execute(
                "SELECT 1 FROM messages WHERE chat_id = ? AND seq > ? LIMIT 1",
                (chat_id, newest_seq),
            ).fetchone()
            is not None
            if (msgs and not contiguous)
            else False
        )
        return {
            "messages": msgs,
            "has_more_before": has_more_before,
            "has_more_after": has_more_after,
            "oldest_loaded_seq": oldest_seq,
            "newest_loaded_seq": newest_seq,
            "total_messages": total_messages,
            "archived_count": archived_count,
            "contiguous": contiguous,
            "archive_stats": self.archive_store.get_chat_archive_stats(chat_id),
        }

    def update_chat(self, chat_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {
            "title",
            "header_effort",
            "current_effort",
            "temperature",
            "max_runtime_s",
            "web_mode",
            "web_tools_ever_enabled",
            "corpus_tools_ever_enabled",
            "table_tools_ever_enabled",
            "compute_tools_ever_enabled",
            "prompt_version",
            "mounted_folders_json",
            "approved_fetch_urls_json",
            "system_prompt",
            "pinned",
            "archived",
            "project_id",
            "context_header",
            "active_epoch_id",
            "compaction_enabled",
            "lora_adapter",
            "ab_run_id",
            "import_batch_id",
        }
        updates: List[str] = []
        params: List[Any] = []
        pending_title: Optional[str] = None
        project_scope_update = False
        new_project_id: Optional[str] = None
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
            elif k == "corpus_tools_ever_enabled":
                updates.append("corpus_tools_ever_enabled = ?")
                params.append(1 if v else 0)
            elif k in ("table_tools_ever_enabled", "compute_tools_ever_enabled"):
                updates.append(f"{k} = ?")
                params.append(1 if v else 0)
            elif k == "prompt_version":
                updates.append("prompt_version = ?")
                params.append(max(1, int(v or 1)))
            elif k in ("mounted_folders_json", "approved_fetch_urls_json"):
                updates.append(f"{k} = ?")
                params.append(str(v or "[]"))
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
                project_scope_update = True
                new_project_id = None if v is None else str(v)
                updates.append("project_id = ?")
                params.append(new_project_id)
            elif k == "context_header":
                updates.append("context_header = ?")
                params.append(str(v if v is not None else ""))
            elif k == "active_epoch_id":
                updates.append("active_epoch_id = ?")
                params.append(None if v is None else str(v))
            elif k == "compaction_enabled":
                updates.append("compaction_enabled = ?")
                params.append(1 if v else 0)
            elif k == "lora_adapter":
                updates.append("lora_adapter = ?")
                params.append(None if v is None else str(v).strip()[:120])
            elif k in ("ab_run_id", "import_batch_id"):
                updates.append(f"{k} = ?")
                params.append(None if v is None else str(v).strip()[:120])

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
                if project_scope_update:
                    # SAVEPOINT works both in autocommit mode and inside a caller's transaction.
                    conn.execute("SAVEPOINT update_chat_project_scope")
                    try:
                        conn.execute(f"UPDATE chats SET {', '.join(updates)} WHERE id = ?", params)
                        conn.execute(
                            "UPDATE corpus_chunks SET project_id = ? WHERE chat_id = ?",
                            (new_project_id, chat_id),
                        )
                        conn.execute("RELEASE SAVEPOINT update_chat_project_scope")
                    except Exception:
                        try:
                            conn.execute("ROLLBACK TO SAVEPOINT update_chat_project_scope")
                        finally:
                            conn.execute("RELEASE SAVEPOINT update_chat_project_scope")
                        raise
                else:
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
            att_ids = [
                r["id"]
                for r in conn.execute("SELECT id FROM attachments WHERE chat_id = ?", (chat_id,)).fetchall()
            ]
            for aid in att_ids:
                conn.execute("DELETE FROM corpus_chunks WHERE attachment_id = ?", (aid,))
            conn.execute("DELETE FROM corpus_chunks WHERE chat_id = ?", (chat_id,))
            conn.execute("DELETE FROM attachments WHERE chat_id = ?", (chat_id,))
            ep_ids = [r["id"] for r in conn.execute("SELECT id FROM epochs WHERE chat_id = ?", (chat_id,)).fetchall()]
            for eid in ep_ids:
                conn.execute("DELETE FROM epoch_ops WHERE epoch_id = ?", (eid,))
            conn.execute("DELETE FROM epochs WHERE chat_id = ?", (chat_id,))
            conn.execute("DELETE FROM compaction_jobs WHERE chat_id = ?", (chat_id,))
            conn.execute("DELETE FROM message_versions WHERE chat_id = ?", (chat_id,))
            conn.execute("DELETE FROM chat_images WHERE chat_id = ?", (chat_id,))
            conn.execute("DELETE FROM messages_fts WHERE chat_id = ?", (chat_id,))
            cur = conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            if cur.rowcount > 0:
                self._bump_fts_version()
                self.archive_store.delete_chat_archive(chat_id)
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
        full_text: Optional[str] = None,
        project_id: Optional[str] = None,
        taint: int = TAINT_ATTACHMENT,
    ) -> Dict[str, Any]:
        """Serialize the complete frame-append + DB-reference critical section."""
        with self.write_operation_lock():
            return self._create_attachment_locked(
                filename=filename,
                mime_type=mime_type,
                kind=kind,
                size_bytes=size_bytes,
                sha256=sha256,
                extracted_text=extracted_text,
                blob=blob,
                chat_id=chat_id,
                message_id=message_id,
                sort_order=sort_order,
                full_text=full_text,
                project_id=project_id,
                taint=taint,
            )

    def _create_attachment_locked(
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
        full_text: Optional[str] = None,
        project_id: Optional[str] = None,
        taint: int = TAINT_ATTACHMENT,
    ) -> Dict[str, Any]:
        att_id = uuid.uuid4().hex
        now = time.time()
        clean_kind = str(kind)
        ext_str = str(extracted_text or "")
        lossless_text = str(full_text) if full_text is not None else (ext_str if clean_kind == "document" else "")
        chunks = chunk_document_text(lossless_text) if (clean_kind == "document" and lossless_text) else []
        full_chars = len(lossless_text) if clean_kind == "document" else 0
        chunk_count = len(chunks)
        block_32k_count = (max(int(c["block_32k_idx"]) for c in chunks) + 1) if chunks else 0
        eff_taint = max(TAINT_ATTACHMENT, clamp_taint(taint))

        # Compress raw attachment blob & solid corpus chunk blocks straight into `.msarc` (zero SQLite bloat!).
        arc_scope = "chat" if chat_id else "draft"
        arc_scope_id = str(chat_id) if chat_id else att_id
        blob_off = 0
        blob_len = 0
        blob_comp = 0
        blob_codec = ""
        if blob:
            finfo = self.archive_store.append_frame(
                arc_scope,
                arc_scope_id,
                KIND_ATTACHMENT_BLOB,
                blob,
                key=str(sha256 or att_id),
                filename=str(filename),
                mime_type=str(mime_type),
            )
            blob_off = int(finfo["offset"])
            blob_len = int(finfo["length"])
            blob_comp = int(finfo["compressed_bytes"])
            blob_codec = str(finfo["codec"])

        # Pack lossless corpus chunks in solid LZMA2 blocks of 16 chunks (~96 KiB raw per solid block!).
        chunk_spans: List[Tuple[int, int, int]] = []
        for blk_start in range(0, len(chunks), CORPUS_SOLID_BLOCK_CHUNKS):
            blk = chunks[blk_start : blk_start + CORPUS_SOLID_BLOCK_CHUNKS]
            blk_bytes = json.dumps([str(c["text"]) for c in blk], ensure_ascii=False).encode("utf-8")
            binfo = self.archive_store.append_frame(
                arc_scope,
                arc_scope_id,
                KIND_CORPUS_BLOCK,
                blk_bytes,
                key=f"{att_id}:{blk_start}",
            )
            for item_i in range(len(blk)):
                chunk_spans.append((int(binfo["offset"]), int(binfo["length"]), item_i))

        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO attachments (
                        id, chat_id, message_id, sort_order, filename, mime_type,
                        kind, size_bytes, sha256, extracted_text,
                        corpus_doc_id, full_chars, chunk_count, block_32k_count,
                        render_mode, inline_text,
                        blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                        inline_archive_offset, inline_archive_length, blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', ?, ?, ?, ?, 0, 0, NULL, ?)
                    """,
                    (
                        att_id,
                        chat_id,
                        message_id,
                        int(sort_order),
                        str(filename),
                        str(mime_type),
                        clean_kind,
                        int(size_bytes),
                        str(sha256),
                        ext_str,
                        att_id,
                        full_chars,
                        chunk_count,
                        block_32k_count,
                        blob_off,
                        blob_len,
                        blob_comp,
                        blob_codec,
                        now,
                    ),
                )
                for idx_ch, ch in enumerate(chunks):
                    c_off, c_len, c_item = chunk_spans[idx_ch]
                    cur = conn.execute(
                        """
                        INSERT INTO corpus_chunks (
                            attachment_id, corpus_doc_id, chat_id, project_id, filename,
                            chunk_idx, block_8k_idx, block_32k_idx, char_start, char_end,
                            byte_offset, byte_length, est_tokens, sha256, taint, text,
                            archive_offset, archive_length, archive_item_idx, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?)
                        """,
                        (
                            att_id,
                            att_id,
                            chat_id,
                            project_id,
                            str(filename),
                            int(ch["chunk_idx"]),
                            int(ch["block_8k_idx"]),
                            int(ch["block_32k_idx"]),
                            int(ch["char_start"]),
                            int(ch["char_end"]),
                            int(ch["byte_offset"]),
                            int(ch["byte_length"]),
                            int(ch["est_tokens"]),
                            str(ch["sha256"]),
                            eff_taint,
                            c_off,
                            c_len,
                            c_item,
                            now,
                        ),
                    )
                    row_id = int(cur.lastrowid or 0)
                    conn.execute(
                        "INSERT INTO corpus_chunks_fts (rowid, filename, text) VALUES (?, ?, ?)",
                        (row_id, str(filename), redact_secrets(str(ch["text"]))),
                    )
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                if not chat_id:
                    self.archive_store.delete_draft_archive(att_id)
                raise
            row = conn.execute(
                """
                SELECT id, chat_id, message_id, sort_order, filename, mime_type,
                       kind, size_bytes, sha256, extracted_text,
                       corpus_doc_id, full_chars, chunk_count, block_32k_count,
                       render_mode, inline_text,
                       blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                       inline_archive_offset, inline_archive_length, created_at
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
                       kind, size_bytes, sha256, extracted_text,
                       corpus_doc_id, full_chars, chunk_count, block_32k_count,
                       render_mode, inline_text,
                       blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                       inline_archive_offset, inline_archive_length, created_at
                FROM attachments WHERE id = ?
                """,
                (attachment_id,),
            ).fetchone()
        d = _row_to_dict(row)
        if d is None:
            return None
        return self._hydrate_attachment_dict(d, include_blob=include_blob)

    def get_attachments_for_chat(
        self, chat_id: str, *, message_ids: Optional[Sequence[str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        conn = self._get_conn()
        if message_ids is not None:
            mids = [str(m) for m in message_ids if m]
            if not mids:
                return {}
            ph = ",".join("?" for _ in mids)
            rows = conn.execute(
                f"""
                SELECT id, chat_id, message_id, sort_order, filename, mime_type,
                       kind, size_bytes, sha256, extracted_text,
                       corpus_doc_id, full_chars, chunk_count, block_32k_count,
                       render_mode, inline_text,
                       blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                       inline_archive_offset, inline_archive_length, created_at
                FROM attachments
                WHERE chat_id = ? AND message_id IN ({ph})
                ORDER BY sort_order ASC, created_at ASC
                """,
                [chat_id] + mids,
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, chat_id, message_id, sort_order, filename, mime_type,
                       kind, size_bytes, sha256, extracted_text,
                       corpus_doc_id, full_chars, chunk_count, block_32k_count,
                       render_mode, inline_text,
                       blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                       inline_archive_offset, inline_archive_length, created_at
                FROM attachments
                WHERE chat_id = ? AND message_id IS NOT NULL
                ORDER BY sort_order ASC, created_at ASC
                """,
                (chat_id,),
            ).fetchall()
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            d = self._hydrate_attachment_dict(dict(r), include_blob=False)
            mid = d["message_id"]
            grouped.setdefault(mid, []).append(d)
        return grouped

    def link_attachments_to_message(
        self,
        attachment_ids: List[str],
        chat_id: str,
        message_id: str,
        *,
        inline_char_budget: int = 0,
        project_id: Optional[str] = None,
        taint_by_att: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        from studio.attachments import MAX_EXTRACTED_CHARS

        if not attachment_ids:
            return []
        unique_ids = list(dict.fromkeys(str(aid) for aid in attachment_ids if aid))
        linked: List[Dict[str, Any]] = []
        remaining_budget = max(0, int(inline_char_budget or 0))
        use_budget = int(inline_char_budget or 0) > 0
        drafts_to_delete: List[str] = []
        with self._write_lock:
            conn = self._get_conn()
            preflight_rows: Dict[str, sqlite3.Row] = {}
            idempotent_ids = set()
            # Validate the complete batch before any frame copy or DB mutation. Only genuine
            # drafts (both ownership columns NULL) may be promoted; folder anchors never may.
            for aid in unique_ids:
                if aid.startswith("fld_"):
                    raise AttachmentLinkConflictError(f"Folder attachment cannot be linked to a message: {aid}")
                row = conn.execute(
                    """
                    SELECT id, chat_id, message_id, kind, sha256, filename, mime_type,
                           extracted_text, full_chars, chunk_count,
                           blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                           blob
                    FROM attachments WHERE id = ?
                    """,
                    (aid,),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Attachment not found: {aid}")
                preflight_rows[aid] = row
                row_chat_id = row["chat_id"]
                row_message_id = row["message_id"]
                if row_chat_id is None and row_message_id is None:
                    continue
                if row_chat_id == chat_id and row_message_id == message_id:
                    idempotent_ids.add(aid)
                    continue
                if row_message_id is not None and row_message_id != message_id:
                    raise AttachmentLinkConflictError(f"Attachment already linked to another message: {aid}")
                raise AttachmentLinkConflictError(f"Attachment is chat-bound and cannot be promoted: {aid}")

            for idx, aid in enumerate(unique_ids):
                if aid in idempotent_ids:
                    continue
                row = preflight_rows[aid]
                was_draft = row["chat_id"] is None and row["message_id"] is None
                new_blob_off = int(row["blob_archive_offset"] or 0)
                new_blob_len = int(row["blob_archive_length"] or 0)
                new_blob_comp = int(row["blob_compressed_bytes"] or 0)
                new_blob_codec = str(row["blob_archive_codec"] or "")

                # Promote raw blob frame from draft -> chat `.msarc` (deduplicating identical SHA-256 within chat!).
                if was_draft and new_blob_len > 0:
                    existing_sha = conn.execute(
                        """
                        SELECT blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec
                        FROM attachments
                        WHERE chat_id = ? AND sha256 = ? AND blob_archive_length > 0
                        LIMIT 1
                        """,
                        (chat_id, str(row["sha256"] or "")),
                    ).fetchone()
                    if existing_sha is not None and str(row["sha256"] or ""):
                        new_blob_off = int(existing_sha["blob_archive_offset"])
                        new_blob_len = int(existing_sha["blob_archive_length"])
                        new_blob_comp = int(existing_sha["blob_compressed_bytes"])
                        new_blob_codec = str(existing_sha["blob_archive_codec"] or "")
                    else:
                        new_blob_off, new_blob_len = self.archive_store.copy_raw_frame(
                            "draft", aid, new_blob_off, new_blob_len, "chat", chat_id
                        )
                elif row["blob"] is not None and new_blob_len == 0:
                    finfo = self.archive_store.append_frame(
                        "chat",
                        chat_id,
                        KIND_ATTACHMENT_BLOB,
                        bytes(row["blob"]),
                        key=str(row["sha256"] or aid),
                        filename=str(row["filename"] or ""),
                        mime_type=str(row["mime_type"] or ""),
                    )
                    new_blob_off = int(finfo["offset"])
                    new_blob_len = int(finfo["length"])
                    new_blob_comp = int(finfo["compressed_bytes"])
                    new_blob_codec = str(finfo["codec"])

                # Promote corpus chunk solid frames from draft -> chat `.msarc` (raw-frame zero re-compression!).
                ch_rows = conn.execute(
                    """
                    SELECT id, archive_offset, archive_length, archive_item_idx, text
                    FROM corpus_chunks WHERE attachment_id = ? ORDER BY chunk_idx ASC
                    """,
                    (aid,),
                ).fetchall()
                copied_chunk_frames: Dict[Tuple[int, int], Tuple[int, int]] = {}
                att_taint = max(
                    TAINT_ATTACHMENT,
                    clamp_taint((taint_by_att or {}).get(aid, TAINT_ATTACHMENT)),
                )
                for cr in ch_rows:
                    co = int(cr["archive_offset"] or 0)
                    cl = int(cr["archive_length"] or 0)
                    if was_draft and cl > 0:
                        span = (co, cl)
                        if span not in copied_chunk_frames:
                            copied_chunk_frames[span] = self.archive_store.copy_raw_frame(
                                "draft", aid, co, cl, "chat", chat_id
                            )
                        no, nl = copied_chunk_frames[span]
                        conn.execute(
                            """
                            UPDATE corpus_chunks
                            SET chat_id = ?, project_id = ?, taint = MAX(taint, ?),
                                archive_offset = ?, archive_length = ?
                            WHERE id = ?
                            """,
                            (chat_id, project_id, att_taint, no, nl, int(cr["id"])),
                        )
                    else:
                        conn.execute(
                            "UPDATE corpus_chunks SET chat_id = ?, project_id = ?, taint = MAX(taint, ?) WHERE id = ?",
                            (chat_id, project_id, att_taint, int(cr["id"])),
                        )

                render_mode = ""
                inline_off = 0
                inline_len = 0
                if use_budget and str(row["kind"] or "") == "document":
                    full_chars = int(row["full_chars"] or len(str(row["extracted_text"] or "")))
                    if full_chars <= remaining_budget:
                        render_mode = "inline"
                        if full_chars > MAX_EXTRACTED_CHARS and int(row["chunk_count"] or 0) > 0:
                            full_chunks = self.get_corpus_chunks_by_index_range(aid, 0, int(row["chunk_count"]) + 1)
                            inline_full = "".join(str(c["text"]) for c in full_chunks)
                            if inline_full:
                                iinfo = self.archive_store.append_frame(
                                    "chat",
                                    chat_id,
                                    KIND_ATTACHMENT_INLINE,
                                    inline_full.encode("utf-8"),
                                    key=f"inline:{aid}",
                                )
                                inline_off = int(iinfo["offset"])
                                inline_len = int(iinfo["length"])
                        remaining_budget = max(0, remaining_budget - full_chars)
                    else:
                        render_mode = "manifest"

                conn.execute(
                    """
                    UPDATE attachments
                    SET chat_id = ?, message_id = ?, sort_order = ?, render_mode = ?, inline_text = '',
                        blob = NULL,
                        blob_archive_offset = ?, blob_archive_length = ?,
                        blob_compressed_bytes = ?, blob_archive_codec = ?,
                        inline_archive_offset = ?, inline_archive_length = ?
                    WHERE id = ?
                    """,
                    (
                        chat_id,
                        message_id,
                        idx,
                        render_mode,
                        new_blob_off,
                        new_blob_len,
                        new_blob_comp,
                        new_blob_codec,
                        inline_off,
                        inline_len,
                        aid,
                    ),
                )
                if was_draft:
                    drafts_to_delete.append(aid)
            for aid in drafts_to_delete:
                self.archive_store.delete_draft_archive(aid)
            for aid in unique_ids:
                meta = self.get_attachment(aid, include_blob=False)
                if meta is not None:
                    linked.append(meta)
        return linked

    def delete_attachment(self, attachment_id: str, only_unattached: bool = True) -> Tuple[bool, str]:
        with self._write_lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT id, chat_id, message_id FROM attachments WHERE id = ?", (attachment_id,)
            ).fetchone()
            if row is None:
                return False, "not_found"
            if only_unattached and row["message_id"] is not None:
                return False, "attached"
            conn.execute("DELETE FROM corpus_chunks WHERE attachment_id = ?", (attachment_id,))
            conn.execute("DELETE FROM attachments WHERE id = ?", (attachment_id,))
            if not row["chat_id"]:
                self.archive_store.delete_draft_archive(attachment_id)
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
        persist_status: str = "",
        persist_open_items: Optional[Sequence[str]] = None,
        job_id: Optional[str] = None,
        temperature: Optional[float] = None,
        lora_adapter: Optional[str] = None,
        turn_status: str = "",
    ) -> Dict[str, Any]:
        msg_id = message_id or uuid.uuid4().hex
        now = time.time()
        eff_taint = clamp_taint(taint)
        eff_ctx_taint = max(eff_taint, clamp_taint(ctx_taint))
        clean_blob_sha = str(blob_sha or "").strip()[:128]
        clean_persist_status = str(persist_status or "").strip()
        if isinstance(persist_open_items, str):
            raw_poi_s = persist_open_items.strip()
            try:
                parsed_in = json.loads(raw_poi_s) if raw_poi_s else []
                poi_list = [str(x) for x in parsed_in] if isinstance(parsed_in, list) else []
            except json.JSONDecodeError:
                poi_list = []
        elif persist_open_items:
            poi_list = [str(x) for x in persist_open_items]
        else:
            poi_list = []
        poi_json = json.dumps(poi_list, ensure_ascii=False) if poi_list else ""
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
                        taint, ctx_taint, blob_sha, persist_status, persist_open_items, job_id,
                        temperature, lora_adapter, turn_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        clean_persist_status,
                        poi_json,
                        (str(job_id) if job_id else None),
                        (float(temperature) if temperature is not None else None),
                        (str(lora_adapter).strip()[:120] if lora_adapter is not None else None),
                        str(turn_status or "").strip()[:40],
                        now,
                    ),
                )
                if job_id and role == "user":
                    conn.execute(
                        "UPDATE turn_jobs SET user_message_id = ? WHERE id = ?",
                        (msg_id, str(job_id)),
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
        out_msg = dict(row)
        out_msg["persist_status"] = clean_persist_status
        out_msg["persist_open_items"] = poi_list
        return out_msg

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
            "persist_status",
            "persist_open_items",
            "temperature",
            "lora_adapter",
            "turn_status",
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
            elif k == "temperature":
                params.append(float(v) if v is not None else None)
            elif k == "lora_adapter":
                params.append(str(v).strip()[:120] if v is not None else None)
            elif k == "turn_status":
                params.append(str(v or "").strip()[:40])
            elif k == "persist_open_items":
                if isinstance(v, (list, tuple)):
                    params.append(json.dumps([str(x) for x in v], ensure_ascii=False) if v else "")
                else:
                    params.append(str(v or ""))
            else:
                params.append(str(v))
        if not updates:
            conn = self._get_conn()
            raw_row = _row_to_dict(
                conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
            )
            if raw_row is not None:
                self._hydrate_message_dicts(str(raw_row["chat_id"]), [raw_row])
            return raw_row
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
                if cur_row is None:
                    conn.execute("COMMIT")
                    return None
                cur_d = dict(cur_row)
                if int(cur_d.get("is_archived") or 0):
                    # Hydrate archived message back into SQLite before applying edits so nothing is lost!
                    self._hydrate_message_dicts(str(cur_d["chat_id"]), [cur_d])
                    for col_h in ("content", "reasoning_content", "tool_calls_json", "memory_tail"):
                        if col_h not in fields:
                            updates.append(f"{col_h} = ?")
                            params.append(str(cur_d.get(col_h) or ""))
                    updates.extend(["is_archived = 0", "archive_offset = 0", "archive_length = 0", "archive_item_idx = 0"])
                params.append(message_id)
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

                target = dict(p["target"])
                self._hydrate_message_dicts(chat_id, [target])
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

                # Detach target prompt attachments so the composer can reuse them (move frames back to draft archive!).
                target_att_rows = conn.execute(
                    """
                    SELECT id, sort_order, filename, mime_type, kind, size_bytes,
                           sha256, extracted_text, corpus_doc_id, full_chars, chunk_count,
                           block_32k_count, blob_archive_offset, blob_archive_length,
                           blob_compressed_bytes, blob_archive_codec, created_at
                    FROM attachments
                    WHERE message_id = ?
                    ORDER BY sort_order ASC, created_at ASC
                    """,
                    (target["id"],),
                ).fetchall()
                draft_atts: List[Dict[str, Any]] = []
                for r in target_att_rows:
                    d = dict(r)
                    aid_d = str(d["id"])
                    new_b_off = int(d.get("blob_archive_offset") or 0)
                    new_b_len = int(d.get("blob_archive_length") or 0)
                    if new_b_len > 0:
                        new_b_off, new_b_len = self.archive_store.copy_raw_frame(
                            "chat", chat_id, new_b_off, new_b_len, "draft", aid_d
                        )
                    ch_rows_rb = conn.execute(
                        "SELECT id, archive_offset, archive_length FROM corpus_chunks WHERE attachment_id = ? ORDER BY chunk_idx ASC",
                        (aid_d,),
                    ).fetchall()
                    rb_frame_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
                    for cr in ch_rows_rb:
                        co = int(cr["archive_offset"] or 0)
                        cl = int(cr["archive_length"] or 0)
                        if cl > 0:
                            span = (co, cl)
                            if span not in rb_frame_map:
                                rb_frame_map[span] = self.archive_store.copy_raw_frame(
                                    "chat", chat_id, co, cl, "draft", aid_d
                                )
                            no, nl = rb_frame_map[span]
                            conn.execute(
                                "UPDATE corpus_chunks SET chat_id = NULL, project_id = NULL, archive_offset = ?, archive_length = ? WHERE id = ?",
                                (no, nl, int(cr["id"])),
                            )
                        else:
                            conn.execute(
                                "UPDATE corpus_chunks SET chat_id = NULL, project_id = NULL WHERE id = ?",
                                (int(cr["id"]),),
                            )
                    conn.execute(
                        """
                        UPDATE attachments
                        SET chat_id = NULL, message_id = NULL, render_mode = '', inline_text = '',
                            inline_archive_offset = 0, inline_archive_length = 0,
                            blob_archive_offset = ?, blob_archive_length = ?
                        WHERE id = ?
                        """,
                        (new_b_off, new_b_len, aid_d),
                    )
                    d["chat_id"] = None
                    d["message_id"] = None
                    d["blob_archive_offset"] = new_b_off
                    d["blob_archive_length"] = new_b_len
                    d["extracted_chars"] = len(d.get("extracted_text") or "")
                    draft_atts.append(d)

                # Delete attachments of strictly later rolled-back messages explicitly (no FK cascade).
                for m in p["msgs"]:
                    if m["id"] != target["id"]:
                        later_aids = [
                            r["id"]
                            for r in conn.execute("SELECT id FROM attachments WHERE message_id = ?", (m["id"],)).fetchall()
                        ]
                        for aid in later_aids:
                            conn.execute("DELETE FROM corpus_chunks WHERE attachment_id = ?", (aid,))
                        conn.execute("DELETE FROM attachments WHERE message_id = ?", (m["id"],))

                for m_rb in p["msgs"]:
                    conn.execute(
                        "DELETE FROM message_versions WHERE chat_id = ? AND user_message_id = ?",
                        (chat_id, m_rb["id"]),
                    )
                # Tier 2A artifact hook: remove versions derived from rolled-back messages & rewind scan seq.
                gone_mids = [str(m_rb["id"]) for m_rb in p["msgs"]]
                if gone_mids:
                    ph_gm = ",".join("?" for _ in gone_mids)
                    affected_art_ids = [
                        str(r["artifact_id"])
                        for r in conn.execute(
                            f"SELECT DISTINCT artifact_id FROM artifact_versions WHERE message_id IN ({ph_gm})",
                            gone_mids,
                        ).fetchall()
                    ]
                    conn.execute(
                        f"DELETE FROM artifact_versions WHERE message_id IN ({ph_gm})",
                        gone_mids,
                    )
                    for aid_rb in affected_art_ids:
                        max_v = conn.execute(
                            "SELECT COALESCE(MAX(version_num), 0) AS mv FROM artifact_versions WHERE artifact_id = ?",
                            (aid_rb,),
                        ).fetchone()
                        new_head = int(max_v["mv"]) if max_v else 0
                        if new_head <= 0:
                            conn.execute("DELETE FROM artifacts WHERE id = ?", (aid_rb,))
                        else:
                            conn.execute(
                                "UPDATE artifacts SET head_version = ?, updated_at = ? WHERE id = ?",
                                (new_head, now, aid_rb),
                            )
                conn.execute(
                    "UPDATE chats SET artifacts_scanned_seq = MIN(artifacts_scanned_seq, ?) WHERE id = ?",
                    (max(0, int(target["seq"]) - 1), chat_id),
                )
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

    def branch_chat(
        self,
        chat_id: str,
        message_id: str,
        *,
        title: Optional[str] = None,
        lora_adapter: Any = ...,
        ab_run_id: Optional[str] = None,
        include_target_message: Optional[bool] = None,
    ) -> Dict[str, Any]:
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
                if title is not None and str(title).strip():
                    branch_title = str(title).strip()[:200]
                else:
                    branch_title = src_title if src_title.endswith(" (branch)") else f"{src_title} (branch)"
                    branch_title = branch_title[:200]
                new_chat_id = uuid.uuid4().hex

                src_keys = src_chat.keys()
                src_title_source = str(src_chat["title_source"] or "heuristic") if "title_source" in src_keys else "heuristic"
                src_corpus_ever = int(src_chat["corpus_tools_ever_enabled"] or 0) if "corpus_tools_ever_enabled" in src_keys else 0
                src_table_ever = int(src_chat["table_tools_ever_enabled"] or 0) if "table_tools_ever_enabled" in src_keys else 0
                src_compute_ever = int(src_chat["compute_tools_ever_enabled"] or 0) if "compute_tools_ever_enabled" in src_keys else 0
                src_prompt_ver = int(src_chat["prompt_version"] or 1) if "prompt_version" in src_keys else 1
                src_folders_json = str(src_chat["mounted_folders_json"] or "[]") if "mounted_folders_json" in src_keys else "[]"
                src_approved_json = str(src_chat["approved_fetch_urls_json"] or "[]") if "approved_fetch_urls_json" in src_keys else "[]"
                if lora_adapter is ...:
                    src_lora = src_chat["lora_adapter"] if "lora_adapter" in src_keys else None
                else:
                    src_lora = None if lora_adapter is None else str(lora_adapter).strip()[:120]
                conn.execute(
                    """
                    INSERT INTO chats (
                        id, title, title_source, created_at, updated_at,
                        header_effort, current_effort, temperature, max_runtime_s,
                        web_mode, web_tools_ever_enabled, corpus_tools_ever_enabled,
                        table_tools_ever_enabled, compute_tools_ever_enabled,
                        prompt_version, mounted_folders_json, approved_fetch_urls_json,
                        system_prompt, pinned, archived,
                        project_id, parent_chat_id, branch_from_msg_id, history_rev,
                        context_header, active_epoch_id, compaction_enabled, lora_adapter, ab_run_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, 0, ?, NULL, ?, ?, ?)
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
                        src_corpus_ever,
                        src_table_ever,
                        src_compute_ever,
                        src_prompt_ver,
                        src_folders_json,
                        src_approved_json,
                        src_chat["system_prompt"],
                        src_chat["project_id"],
                        chat_id,
                        message_id,
                        src_chat["context_header"] or "",
                        src_chat["compaction_enabled"] if "compaction_enabled" in src_keys else 1,
                        src_lora,
                        (str(ab_run_id).strip()[:120] if ab_run_id else None),
                    ),
                )

                is_user_target = target["role"] == "user"
                if include_target_message is None:
                    op = "<" if is_user_target else "<="
                    branch_cut_seq = (int(target["seq"]) - 1) if is_user_target else int(target["seq"])
                else:
                    op = "<=" if include_target_message else "<"
                    branch_cut_seq = int(target["seq"]) if include_target_message else (int(target["seq"]) - 1)
                src_msgs = conn.execute(
                    f"SELECT * FROM messages WHERE chat_id = ? AND seq {op} ? ORDER BY seq ASC, created_at ASC",
                    (chat_id, target["seq"]),
                ).fetchall()

                copied_chat_frames: Dict[Tuple[int, int], Tuple[int, int]] = {}

                def _copy_chat_frame(old_o: int, old_l: int) -> Tuple[int, int]:
                    if old_l <= 0:
                        return 0, 0
                    span = (old_o, old_l)
                    if span not in copied_chat_frames:
                        copied_chat_frames[span] = self.archive_store.copy_raw_frame(
                            "chat", chat_id, old_o, old_l, "chat", new_chat_id
                        )
                    return copied_chat_frames[span]

                id_map: Dict[str, str] = {}
                for m in src_msgs:
                    new_mid = uuid.uuid4().hex
                    id_map[m["id"]] = new_mid
                    new_parent = id_map.get(m["parent_id"]) if m["parent_id"] else None
                    orig_mid = str(m["origin_message_id"] or "") or str(m["id"])
                    m_keys = m.keys()
                    m_is_arch = int(m["is_archived"] or 0) if "is_archived" in m_keys else 0
                    m_off = int(m["archive_offset"] or 0) if "archive_offset" in m_keys else 0
                    m_len = int(m["archive_length"] or 0) if "archive_length" in m_keys else 0
                    m_item = int(m["archive_item_idx"] or 0) if "archive_item_idx" in m_keys else 0
                    new_m_off, new_m_len = _copy_chat_frame(m_off, m_len) if (m_is_arch and m_len > 0) else (0, 0)

                    # Hydrate archived text only for messages_fts indexing; keep archived row compact!
                    if m_is_arch and m_len > 0:
                        m_hyd = dict(m)
                        self._hydrate_message_dicts(chat_id, [m_hyd])
                        fts_ct = str(m_hyd.get("content") or "")
                        fts_rc = str(m_hyd.get("reasoning_content") or "")
                    else:
                        fts_ct = str(m["content"] or "")
                        fts_rc = str(m["reasoning_content"] or "")

                    conn.execute(
                        """
                        INSERT INTO messages (
                            id, chat_id, parent_id, origin_message_id, seq, role, content,
                            reasoning_content, tool_calls_json, effort_used, think_tokens,
                            answer_tokens, think_ms, tool_ms, total_ms, decode_tps, prompt_tokens, cached_tokens,
                            memory_tail, taint, ctx_taint, blob_sha,
                            archive_offset, archive_length, archive_item_idx, is_archived,
                            persist_status, persist_open_items, temperature, lora_adapter, turn_status,
                            created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                            new_m_off,
                            new_m_len,
                            m_item,
                            m_is_arch,
                            m["persist_status"] if "persist_status" in m_keys else "",
                            m["persist_open_items"] if "persist_open_items" in m_keys else "",
                            m["temperature"] if "temperature" in m_keys else None,
                            m["lora_adapter"] if "lora_adapter" in m_keys else None,
                            m["turn_status"] if "turn_status" in m_keys else "",
                            m["created_at"],
                        ),
                    )
                    self._index_message(
                        conn,
                        new_mid,
                        new_chat_id,
                        fts_ct,
                        fts_rc,
                    )
                    src_atts = conn.execute(
                        "SELECT * FROM attachments WHERE message_id = ? ORDER BY sort_order ASC, created_at ASC",
                        (m["id"],),
                    ).fetchall()
                    for a in src_atts:
                        a_keys = a.keys()
                        cloned_aid = uuid.uuid4().hex
                        stable_doc_id = (
                            str(a["corpus_doc_id"] or "") if "corpus_doc_id" in a_keys else ""
                        ) or str(a["id"])
                        b_off_old = int(a["blob_archive_offset"] or 0) if "blob_archive_offset" in a_keys else 0
                        b_len_old = int(a["blob_archive_length"] or 0) if "blob_archive_length" in a_keys else 0
                        new_b_off, new_b_len = _copy_chat_frame(b_off_old, b_len_old)
                        in_off_old = int(a["inline_archive_offset"] or 0) if "inline_archive_offset" in a_keys else 0
                        in_len_old = int(a["inline_archive_length"] or 0) if "inline_archive_length" in a_keys else 0
                        new_in_off, new_in_len = _copy_chat_frame(in_off_old, in_len_old)
                        conn.execute(
                            """
                            INSERT INTO attachments (
                                id, chat_id, message_id, sort_order, filename, mime_type,
                                kind, size_bytes, sha256, extracted_text,
                                corpus_doc_id, full_chars, chunk_count, block_32k_count,
                                render_mode, inline_text,
                                blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                                inline_archive_offset, inline_archive_length, blob, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                cloned_aid,
                                new_chat_id,
                                new_mid,
                                a["sort_order"],
                                a["filename"],
                                a["mime_type"],
                                a["kind"],
                                a["size_bytes"],
                                a["sha256"],
                                a["extracted_text"],
                                stable_doc_id,
                                int(a["full_chars"] or 0) if "full_chars" in a_keys else 0,
                                int(a["chunk_count"] or 0) if "chunk_count" in a_keys else 0,
                                int(a["block_32k_count"] or 0) if "block_32k_count" in a_keys else 0,
                                str(a["render_mode"] or "") if "render_mode" in a_keys else "",
                                str(a["inline_text"] or "") if "inline_text" in a_keys else "",
                                new_b_off,
                                new_b_len,
                                int(a["blob_compressed_bytes"] or 0) if "blob_compressed_bytes" in a_keys else 0,
                                str(a["blob_archive_codec"] or "") if "blob_archive_codec" in a_keys else "",
                                new_in_off,
                                new_in_len,
                                a["blob"],
                                a["created_at"],
                            ),
                        )
                        src_chunks_raw = conn.execute(
                            "SELECT * FROM corpus_chunks WHERE attachment_id = ? ORDER BY chunk_idx ASC",
                            (a["id"],),
                        ).fetchall()
                        src_chunks_hyd = self._hydrate_corpus_chunks([dict(r) for r in src_chunks_raw])
                        for ch_orig, ch_hyd in zip(src_chunks_raw, src_chunks_hyd):
                            ch_o = int(ch_orig["archive_offset"] or 0)
                            ch_l = int(ch_orig["archive_length"] or 0)
                            ch_i = int(ch_orig["archive_item_idx"] or 0)
                            new_ch_o, new_ch_l = _copy_chat_frame(ch_o, ch_l)
                            cur_ch = conn.execute(
                                """
                                INSERT INTO corpus_chunks (
                                    attachment_id, corpus_doc_id, chat_id, project_id, filename,
                                    chunk_idx, block_8k_idx, block_32k_idx, char_start, char_end,
                                    byte_offset, byte_length, est_tokens, sha256, taint, text,
                                    archive_offset, archive_length, archive_item_idx, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    cloned_aid,
                                    stable_doc_id,
                                    new_chat_id,
                                    src_chat["project_id"],
                                    ch_orig["filename"],
                                    ch_orig["chunk_idx"],
                                    ch_orig["block_8k_idx"],
                                    ch_orig["block_32k_idx"],
                                    ch_orig["char_start"],
                                    ch_orig["char_end"],
                                    ch_orig["byte_offset"],
                                    ch_orig["byte_length"],
                                    ch_orig["est_tokens"],
                                    ch_orig["sha256"],
                                    ch_orig["taint"],
                                    ch_orig["text"],
                                    new_ch_o,
                                    new_ch_l,
                                    ch_i,
                                    ch_orig["created_at"],
                                ),
                            )
                            conn.execute(
                                "INSERT INTO corpus_chunks_fts (rowid, filename, text) VALUES (?, ?, ?)",
                                (int(cur_ch.lastrowid or 0), str(ch_orig["filename"]), redact_secrets(str(ch_hyd["text"]))),
                            )

                # Copy message_versions for any copied user messages in the forked prefix.
                for old_mid, new_mid in id_map.items():
                    v_rows = conn.execute(
                        "SELECT * FROM message_versions WHERE chat_id = ? AND user_message_id = ? ORDER BY version_num ASC",
                        (chat_id, old_mid),
                    ).fetchall()
                    for vr in v_rows:
                        vr_keys = vr.keys()
                        conn.execute(
                            """
                            INSERT INTO message_versions (
                                id, chat_id, user_message_id, version_num,
                                user_content, user_effort, user_memory_tail, user_taint, user_ctx_taint,
                                assistant_content, assistant_reasoning, assistant_tool_calls_json, assistant_effort,
                                think_tokens, answer_tokens, think_ms, tool_ms, total_ms, decode_tps,
                                prompt_tokens, cached_tokens, assistant_taint, assistant_ctx_taint,
                                assistant_temperature, assistant_lora_adapter, assistant_turn_status,
                                is_active, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                uuid.uuid4().hex,
                                new_chat_id,
                                new_mid,
                                vr["version_num"],
                                vr["user_content"],
                                vr["user_effort"],
                                vr["user_memory_tail"],
                                vr["user_taint"],
                                vr["user_ctx_taint"],
                                vr["assistant_content"],
                                vr["assistant_reasoning"],
                                vr["assistant_tool_calls_json"],
                                vr["assistant_effort"],
                                vr["think_tokens"],
                                vr["answer_tokens"],
                                vr["think_ms"],
                                vr["tool_ms"],
                                vr["total_ms"],
                                vr["decode_tps"],
                                vr["prompt_tokens"],
                                vr["cached_tokens"],
                                vr["assistant_taint"],
                                vr["assistant_ctx_taint"],
                                vr["assistant_temperature"] if "assistant_temperature" in vr_keys else None,
                                vr["assistant_lora_adapter"] if "assistant_lora_adapter" in vr_keys else None,
                                vr["assistant_turn_status"] if "assistant_turn_status" in vr_keys else "",
                                vr["is_active"],
                                vr["created_at"],
                            ),
                        )

                # Tier 2A artifact hook: copy artifacts & versions belonging to forked prefix in the same transaction.
                src_arts = conn.execute(
                    "SELECT * FROM artifacts WHERE chat_id = ? ORDER BY created_at ASC",
                    (chat_id,),
                ).fetchall()
                if src_arts and id_map:
                    ph_idmap = ",".join("?" for _ in id_map)
                    src_mids_list = list(id_map.keys())
                    for sa in src_arts:
                        sa_vers = conn.execute(
                            f"""
                            SELECT * FROM artifact_versions
                            WHERE artifact_id = ? AND message_id IN ({ph_idmap})
                            ORDER BY version_num ASC
                            """,
                            [sa["id"]] + src_mids_list,
                        ).fetchall()
                        if not sa_vers:
                            continue
                        new_aid_br = uuid.uuid4().hex
                        conn.execute(
                            """
                            INSERT INTO artifacts (
                                id, chat_id, title, filename, kind, lang,
                                head_version, pinned, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                new_aid_br,
                                new_chat_id,
                                sa["title"],
                                sa["filename"],
                                sa["kind"],
                                sa["lang"],
                                len(sa_vers),
                                sa["pinned"],
                                sa["created_at"],
                                sa["updated_at"],
                            ),
                        )
                        for v_idx, sav in enumerate(sa_vers, start=1):
                            mapped_mid = id_map.get(str(sav["message_id"] or ""), None)
                            conn.execute(
                                """
                                INSERT INTO artifact_versions (
                                    id, artifact_id, version_num, source_kind, message_id,
                                    turn_version_num, fence_idx, attachment_id, content_text,
                                    sha256, size_bytes, taint, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    uuid.uuid4().hex,
                                    new_aid_br,
                                    v_idx,
                                    sav["source_kind"],
                                    mapped_mid,
                                    sav["turn_version_num"],
                                    sav["fence_idx"],
                                    sav["attachment_id"],
                                    sav["content_text"],
                                    sav["sha256"],
                                    sav["size_bytes"],
                                    sav["taint"],
                                    sav["created_at"],
                                ),
                            )
                conn.execute(
                    "UPDATE chats SET artifacts_scanned_seq = ? WHERE id = ?",
                    (max(0, branch_cut_seq), new_chat_id),
                )

                # Copy server-registered chat_images so forked chats keep all grounded photos!
                img_rows = conn.execute(
                    "SELECT * FROM chat_images WHERE chat_id = ? ORDER BY img_num ASC",
                    (chat_id,),
                ).fetchall()
                for ir in img_rows:
                    conn.execute(
                        """
                        INSERT INTO chat_images (
                            chat_id, img_num, message_id, url, url_sha256,
                            title, source_url, domain, kind, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_chat_id,
                            int(ir["img_num"]),
                            id_map.get(str(ir["message_id"] or ""), str(ir["message_id"] or "")),
                            str(ir["url"]),
                            str(ir["url_sha256"]),
                            str(ir["title"]),
                            str(ir["source_url"]),
                            str(ir["domain"]),
                            str(ir["kind"]),
                            float(ir["created_at"]),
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
                    target_hyd = dict(target)
                    self._hydrate_message_dicts(chat_id, [target_hyd])
                    draft_atts: List[Dict[str, Any]] = []
                    t_atts = conn.execute(
                        "SELECT * FROM attachments WHERE message_id = ? ORDER BY sort_order ASC, created_at ASC",
                        (target["id"],),
                    ).fetchall()
                    for a in t_atts:
                        a_keys = a.keys()
                        copy_id = uuid.uuid4().hex
                        b_off_old = int(a["blob_archive_offset"] or 0) if "blob_archive_offset" in a_keys else 0
                        b_len_old = int(a["blob_archive_length"] or 0) if "blob_archive_length" in a_keys else 0
                        new_db_off, new_db_len = (
                            self.archive_store.copy_raw_frame("chat", chat_id, b_off_old, b_len_old, "draft", copy_id)
                            if b_len_old > 0
                            else (0, 0)
                        )
                        conn.execute(
                            """
                            INSERT INTO attachments (
                                id, chat_id, message_id, sort_order, filename, mime_type,
                                kind, size_bytes, sha256, extracted_text,
                                corpus_doc_id, full_chars, chunk_count, block_32k_count,
                                render_mode, inline_text,
                                blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                                inline_archive_offset, inline_archive_length, blob, created_at
                            ) VALUES (?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', ?, ?, ?, ?, 0, 0, ?, ?)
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
                                copy_id,
                                int(a["full_chars"] or 0) if "full_chars" in a_keys else 0,
                                int(a["chunk_count"] or 0) if "chunk_count" in a_keys else 0,
                                int(a["block_32k_count"] or 0) if "block_32k_count" in a_keys else 0,
                                new_db_off,
                                new_db_len,
                                int(a["blob_compressed_bytes"] or 0) if "blob_compressed_bytes" in a_keys else 0,
                                str(a["blob_archive_codec"] or "") if "blob_archive_codec" in a_keys else "",
                                a["blob"],
                                now,
                            ),
                        )
                        src_draft_chunks_raw = conn.execute(
                            "SELECT * FROM corpus_chunks WHERE attachment_id = ? ORDER BY chunk_idx ASC",
                            (a["id"],),
                        ).fetchall()
                        src_draft_chunks_hyd = self._hydrate_corpus_chunks([dict(r) for r in src_draft_chunks_raw])
                        draft_ch_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
                        for ch_orig, ch_hyd in zip(src_draft_chunks_raw, src_draft_chunks_hyd):
                            ch_o = int(ch_orig["archive_offset"] or 0)
                            ch_l = int(ch_orig["archive_length"] or 0)
                            ch_i = int(ch_orig["archive_item_idx"] or 0)
                            if ch_l > 0:
                                span = (ch_o, ch_l)
                                if span not in draft_ch_map:
                                    draft_ch_map[span] = self.archive_store.copy_raw_frame(
                                        "chat", chat_id, ch_o, ch_l, "draft", copy_id
                                    )
                                new_ch_o, new_ch_l = draft_ch_map[span]
                            else:
                                new_ch_o, new_ch_l = 0, 0
                            cur_ch = conn.execute(
                                """
                                INSERT INTO corpus_chunks (
                                    attachment_id, corpus_doc_id, chat_id, project_id, filename,
                                    chunk_idx, block_8k_idx, block_32k_idx, char_start, char_end,
                                    byte_offset, byte_length, est_tokens, sha256, taint, text,
                                    archive_offset, archive_length, archive_item_idx, created_at
                                ) VALUES (?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    copy_id,
                                    copy_id,
                                    ch_orig["filename"],
                                    ch_orig["chunk_idx"],
                                    ch_orig["block_8k_idx"],
                                    ch_orig["block_32k_idx"],
                                    ch_orig["char_start"],
                                    ch_orig["char_end"],
                                    ch_orig["byte_offset"],
                                    ch_orig["byte_length"],
                                    ch_orig["est_tokens"],
                                    ch_orig["sha256"],
                                    ch_orig["taint"],
                                    ch_orig["text"],
                                    new_ch_o,
                                    new_ch_l,
                                    ch_i,
                                    now,
                                ),
                            )
                            conn.execute(
                                "INSERT INTO corpus_chunks_fts (rowid, filename, text) VALUES (?, ?, ?)",
                                (int(cur_ch.lastrowid or 0), str(ch_orig["filename"]), redact_secrets(str(ch_hyd["text"]))),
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
                                "corpus_doc_id": copy_id,
                                "full_chars": int(a["full_chars"] or 0) if "full_chars" in a_keys else 0,
                                "chunk_count": int(a["chunk_count"] or 0) if "chunk_count" in a_keys else 0,
                                "block_32k_count": int(a["block_32k_count"] or 0) if "block_32k_count" in a_keys else 0,
                                "created_at": now,
                            }
                        )
                    draft = {"content": str(target_hyd.get("content") or ""), "attachments": draft_atts}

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
        msgs = [dict(r) for r in rows]
        return self._hydrate_message_dicts(chat_id, msgs)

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
        out = [dict(r) for r in rows]
        by_cid: Dict[str, List[Dict[str, Any]]] = {}
        for m in out:
            if int(m.get("is_archived") or 0):
                by_cid.setdefault(str(m["chat_id"]), []).append(m)
        for cid_k, grp in by_cid.items():
            self._hydrate_message_dicts(cid_k, grp)
        return out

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
                   memory_tail, taint, ctx_taint, blob_sha,
                   archive_offset, archive_length, archive_item_idx, is_archived
            FROM messages WHERE chat_id = ? ORDER BY seq ASC
            """,
            (chat_id,),
        ).fetchall()
        hydrated = self._hydrate_message_dicts(chat_id, [dict(r) for r in rows])
        keep_keys = (
            "seq", "id", "role", "content", "reasoning_content",
            "tool_calls_json", "memory_tail", "taint", "ctx_taint", "blob_sha",
        )
        clean = [{k: m.get(k) for k in keep_keys} for m in hydrated]
        payload = json.dumps(clean, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Per-Chat Ultra-Compressed Archive Lifecycle & Storage Stats
    # ------------------------------------------------------------------
    def archive_old_messages(
        self,
        chat_id: str,
        *,
        hot_tail: Optional[int] = None,
        force_partial: bool = False,
    ) -> Dict[str, Any]:
        """Pack older messages past `hot_tail` into solid LZMA2 pages inside `<chat_id>.msarc`."""
        eff_tail = max(0, int(self.hot_tail_messages if hot_tail is None else hot_tail))
        archived_msgs = 0
        pages_written = 0
        raw_total = 0
        comp_total = 0

        with self._write_lock:
            conn = self._get_conn()
            unarch = conn.execute(
                """
                SELECT id, seq, content, reasoning_content, tool_calls_json, memory_tail
                FROM messages
                WHERE chat_id = ? AND is_archived = 0
                ORDER BY seq ASC
                """,
                (chat_id,),
            ).fetchall()
            eligible_n = len(unarch) - eff_tail
            if eligible_n <= 0:
                return {"archived_messages": 0, "pages_written": 0, "raw_bytes": 0, "compressed_bytes": 0}
            if not force_partial and eligible_n < MESSAGE_ARCHIVE_PAGE_SIZE:
                return {"archived_messages": 0, "pages_written": 0, "raw_bytes": 0, "compressed_bytes": 0}

            pack_count = eligible_n if force_partial else (eligible_n // MESSAGE_ARCHIVE_PAGE_SIZE) * MESSAGE_ARCHIVE_PAGE_SIZE
            to_pack = unarch[:pack_count]

            conn.execute("BEGIN IMMEDIATE")
            try:
                for p_start in range(0, len(to_pack), MESSAGE_ARCHIVE_PAGE_SIZE):
                    batch = to_pack[p_start : p_start + MESSAGE_ARCHIVE_PAGE_SIZE]
                    page_items = [
                        {
                            "id": str(r["id"]),
                            "seq": int(r["seq"]),
                            "content": str(r["content"] or ""),
                            "reasoning_content": str(r["reasoning_content"] or ""),
                            "tool_calls_json": str(r["tool_calls_json"] or ""),
                            "memory_tail": str(r["memory_tail"] or ""),
                        }
                        for r in batch
                    ]
                    raw_bytes = json.dumps(page_items, ensure_ascii=False).encode("utf-8")
                    finfo = self.archive_store.append_frame(
                        "chat",
                        chat_id,
                        KIND_MESSAGE_PAGE,
                        raw_bytes,
                        key=f"msgs:{batch[0]['seq']}-{batch[-1]['seq']}",
                    )
                    for idx_i, r in enumerate(batch):
                        conn.execute(
                            """
                            UPDATE messages
                            SET content = '', reasoning_content = '', tool_calls_json = '', memory_tail = '',
                                archive_offset = ?, archive_length = ?, archive_item_idx = ?, is_archived = 1
                            WHERE id = ?
                            """,
                            (int(finfo["offset"]), int(finfo["length"]), idx_i, str(r["id"])),
                        )
                    archived_msgs += len(batch)
                    pages_written += 1
                    raw_total += int(finfo["raw_bytes"])
                    comp_total += int(finfo["compressed_bytes"])
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        return {
            "archived_messages": archived_msgs,
            "pages_written": pages_written,
            "raw_bytes": raw_total,
            "compressed_bytes": comp_total,
        }

    def maybe_archive_old_messages(self, chat_id: str) -> Dict[str, Any]:
        """Fast check triggered after turns — archives full 20-message solid pages past hot tail."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE chat_id = ? AND is_archived = 0",
            (chat_id,),
        ).fetchone()
        if row is None or int(row["n"]) < (self.hot_tail_messages + MESSAGE_ARCHIVE_PAGE_SIZE):
            return {"archived_messages": 0, "pages_written": 0, "raw_bytes": 0, "compressed_bytes": 0}
        return self.archive_old_messages(chat_id, force_partial=False)

    def compact_chat_archive(self, chat_id: str, *, force_messages: bool = True) -> Dict[str, Any]:
        """Archive any remaining SQLite blobs/chunks/older messages for `chat_id` and compact dead `.msarc` frames."""
        msg_res = self.archive_old_messages(chat_id, force_partial=force_messages)
        migrated_blobs = 0
        migrated_chunks = 0

        with self._write_lock:
            conn = self._get_conn()
            # 1. Offload any legacy attachments still carrying SQLite blob or inline_text!
            legacy_atts = conn.execute(
                """
                SELECT id, filename, mime_type, sha256, blob, inline_text,
                       blob_archive_length, inline_archive_length
                FROM attachments
                WHERE chat_id = ? AND (blob IS NOT NULL OR inline_text != '')
                """,
                (chat_id,),
            ).fetchall()
            if legacy_atts:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for a in legacy_atts:
                        if a["blob"] is not None and int(a["blob_archive_length"] or 0) == 0:
                            finfo = self.archive_store.append_frame(
                                "chat",
                                chat_id,
                                KIND_ATTACHMENT_BLOB,
                                bytes(a["blob"]),
                                key=str(a["sha256"] or a["id"]),
                                filename=str(a["filename"] or ""),
                                mime_type=str(a["mime_type"] or ""),
                            )
                            conn.execute(
                                """
                                UPDATE attachments
                                SET blob = NULL, blob_archive_offset = ?, blob_archive_length = ?,
                                    blob_compressed_bytes = ?, blob_archive_codec = ?
                                WHERE id = ?
                                """,
                                (
                                    int(finfo["offset"]),
                                    int(finfo["length"]),
                                    int(finfo["compressed_bytes"]),
                                    str(finfo["codec"]),
                                    str(a["id"]),
                                ),
                            )
                            migrated_blobs += 1
                        if a["inline_text"] and int(a["inline_archive_length"] or 0) == 0:
                            iinfo = self.archive_store.append_frame(
                                "chat",
                                chat_id,
                                KIND_ATTACHMENT_INLINE,
                                str(a["inline_text"]).encode("utf-8"),
                                key=f"inline:{a['id']}",
                            )
                            conn.execute(
                                """
                                UPDATE attachments
                                SET inline_text = '', inline_archive_offset = ?, inline_archive_length = ?
                                WHERE id = ?
                                """,
                                (int(iinfo["offset"]), int(iinfo["length"]), str(a["id"])),
                            )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise

            # 2. Offload any legacy corpus_chunks still carrying inline SQLite `text`.
            legacy_cc = conn.execute(
                """
                SELECT id, attachment_id, chunk_idx, text
                FROM corpus_chunks
                WHERE chat_id = ? AND text != '' AND archive_length = 0
                ORDER BY attachment_id ASC, chunk_idx ASC
                """,
                (chat_id,),
            ).fetchall()
            if legacy_cc:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for blk_start in range(0, len(legacy_cc), CORPUS_SOLID_BLOCK_CHUNKS):
                        blk = legacy_cc[blk_start : blk_start + CORPUS_SOLID_BLOCK_CHUNKS]
                        blk_bytes = json.dumps([str(r["text"]) for r in blk], ensure_ascii=False).encode("utf-8")
                        binfo = self.archive_store.append_frame(
                            "chat",
                            chat_id,
                            KIND_CORPUS_BLOCK,
                            blk_bytes,
                            key=f"mig:{blk[0]['attachment_id']}:{blk[0]['chunk_idx']}",
                        )
                        for idx_i, r in enumerate(blk):
                            conn.execute(
                                "UPDATE corpus_chunks SET text = '', archive_offset = ?, archive_length = ?, archive_item_idx = ? WHERE id = ?",
                                (int(binfo["offset"]), int(binfo["length"]), idx_i, int(r["id"])),
                            )
                            migrated_chunks += 1
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise

            # 3. Collect all live frame spans for this chat and rewrite `.msarc` without dead frames!
            live_spans: List[Tuple[int, int]] = []
            for r in conn.execute(
                "SELECT DISTINCT archive_offset, archive_length FROM messages WHERE chat_id = ? AND is_archived = 1 AND archive_length > 0",
                (chat_id,),
            ).fetchall():
                live_spans.append((int(r["archive_offset"]), int(r["archive_length"])))
            for r in conn.execute(
                "SELECT blob_archive_offset, blob_archive_length, inline_archive_offset, inline_archive_length FROM attachments WHERE chat_id = ?",
                (chat_id,),
            ).fetchall():
                if int(r["blob_archive_length"] or 0) > 0:
                    live_spans.append((int(r["blob_archive_offset"]), int(r["blob_archive_length"])))
                if int(r["inline_archive_length"] or 0) > 0:
                    live_spans.append((int(r["inline_archive_offset"]), int(r["inline_archive_length"])))
            for r in conn.execute(
                "SELECT DISTINCT archive_offset, archive_length FROM corpus_chunks WHERE chat_id = ? AND archive_length > 0",
                (chat_id,),
            ).fetchall():
                live_spans.append((int(r["archive_offset"]), int(r["archive_length"])))

            # Sort & deduplicate spans by ascending offset so compaction remaps are monotonic
            # and can never chain A -> B when an earlier span collides with a later frame's offset.
            live_spans = sorted(set(live_spans))
            # Hard-crash atomicity is not claimed between rewrite's os.replace and DB
            # commit/backup cleanup. The preserved .bak blocks further compaction/migration
            # until that interval is resolved manually; injected DB errors restore it below.
            backup_created = self.archive_store.backup_chat_archive(chat_id)
            try:
                remap = self.archive_store.rewrite_chat_archive(chat_id, live_spans)
                if remap:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        for (old_o, old_l), (new_o, new_l) in remap.items():
                            if old_o == new_o and old_l == new_l:
                                continue
                            conn.execute(
                                "UPDATE messages SET archive_offset = ?, archive_length = ? WHERE chat_id = ? AND archive_offset = ? AND archive_length = ?",
                                (new_o, new_l, chat_id, old_o, old_l),
                            )
                            conn.execute(
                                "UPDATE attachments SET blob_archive_offset = ?, blob_archive_length = ? WHERE chat_id = ? AND blob_archive_offset = ? AND blob_archive_length = ?",
                                (new_o, new_l, chat_id, old_o, old_l),
                            )
                            conn.execute(
                                "UPDATE attachments SET inline_archive_offset = ?, inline_archive_length = ? WHERE chat_id = ? AND inline_archive_offset = ? AND inline_archive_length = ?",
                                (new_o, new_l, chat_id, old_o, old_l),
                            )
                            conn.execute(
                                "UPDATE corpus_chunks SET archive_offset = ?, archive_length = ? WHERE chat_id = ? AND archive_offset = ? AND archive_length = ?",
                                (new_o, new_l, chat_id, old_o, old_l),
                            )
                        conn.execute("COMMIT")
                    except Exception:
                        try:
                            if conn.in_transaction:
                                conn.execute("ROLLBACK")
                        except Exception:
                            pass
                        raise
            except Exception as remap_exc:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                if backup_created:
                    try:
                        restored = self.archive_store.restore_chat_archive(chat_id)
                    except Exception as restore_exc:
                        backup_path = self.archive_store.chat_archive_backup_path(chat_id)
                        raise RuntimeError(
                            f"Archive remap failed ({remap_exc}); archive restore failed ({restore_exc}). "
                            f"Recovery backup preserved at {backup_path}"
                        ) from remap_exc
                    if not restored:
                        raise RuntimeError(
                            f"Archive remap failed ({remap_exc}); expected recovery backup is missing for chat {chat_id}"
                        ) from remap_exc
                raise
            else:
                if backup_created:
                    self.archive_store.discard_chat_archive_backup(chat_id)
        return {
            "chat_id": chat_id,
            "archived_messages": msg_res["archived_messages"],
            "migrated_blobs": migrated_blobs,
            "migrated_chunks": migrated_chunks,
            "archive_stats": self.archive_store.get_chat_archive_stats(chat_id),
        }

    def archive_all_data(self, *, vacuum: bool = True) -> Dict[str, Any]:
        """Archive & compact every chat on disk and optionally VACUUM SQLite to reclaim SSD space."""
        conn = self._get_conn()
        chat_ids = [str(r["id"]) for r in conn.execute("SELECT id FROM chats ORDER BY updated_at DESC").fetchall()]
        total_msgs = 0
        total_blobs = 0
        total_chunks = 0
        for cid in chat_ids:
            res = self.compact_chat_archive(cid, force_messages=True)
            total_msgs += int(res["archived_messages"])
            total_blobs += int(res["migrated_blobs"])
            total_chunks += int(res["migrated_chunks"])
        if vacuum:
            with self._write_lock:
                c = self._get_conn()
                try:
                    c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    c.execute("VACUUM;")
                except sqlite3.OperationalError:
                    pass
        return {
            "chats_processed": len(chat_ids),
            "archived_messages": total_msgs,
            "migrated_blobs": total_blobs,
            "migrated_chunks": total_chunks,
            "storage": self.get_storage_stats(),
        }

    def backup_db_to(self, target_db_path: str | os.PathLike[str]) -> Dict[str, Any]:
        """Online-consistent SQLite backup to a new DB path (applied on next Studio restart)."""
        dest = Path(target_db_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest == self.db_path:
            return {"copied": False, "path": str(dest), "bytes": dest.stat().st_size if dest.is_file() else 0}
        tmp_dest = dest.with_suffix(dest.suffix + ".bktmp")
        with self._write_lock:
            src_conn = self._get_conn()
            dst_conn = sqlite3.connect(str(tmp_dest))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
            os.replace(tmp_dest, dest)
        return {"copied": True, "path": str(dest), "bytes": dest.stat().st_size}

    def get_storage_stats(self) -> Dict[str, Any]:
        conn = self._get_conn()
        db_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0
        wal_path = Path(str(self.db_path) + "-wal")
        wal_bytes = wal_path.stat().st_size if wal_path.is_file() else 0
        c_row = conn.execute("SELECT COUNT(*) AS n FROM chats").fetchone()
        m_row = conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(is_archived), 0) AS arch FROM messages").fetchone()
        a_row = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(size_bytes), 0) AS raw_b, COALESCE(SUM(blob_compressed_bytes), 0) AS comp_b FROM attachments"
        ).fetchone()
        cc_row = conn.execute("SELECT COUNT(*) AS n FROM corpus_chunks").fetchone()
        arc = self.archive_store.get_total_stats()
        return {
            "db_path": str(self.db_path),
            "db_bytes": db_bytes,
            "wal_bytes": wal_bytes,
            "archive_dir": arc["archive_dir"],
            "compression_profile": arc["compression_profile"],
            "hot_tail_messages": self.hot_tail_messages,
            "total_chats": int(c_row["n"]) if c_row else 0,
            "total_messages": int(m_row["n"]) if m_row else 0,
            "archived_messages": int(m_row["arch"]) if m_row else 0,
            "total_attachments": int(a_row["n"]) if a_row else 0,
            "attachments_raw_bytes": int(a_row["raw_b"]) if a_row else 0,
            "attachments_compressed_bytes": int(a_row["comp_b"]) if a_row else 0,
            "total_corpus_chunks": int(cc_row["n"]) if cc_row else 0,
            "chat_archive_count": arc["chat_archive_count"],
            "draft_archive_count": arc["draft_archive_count"],
            "archive_file_bytes": arc["archive_file_bytes"],
            "archive_raw_bytes": arc["archive_raw_bytes"],
            "draft_bytes": arc["draft_bytes"],
            "frame_count": arc["frame_count"],
            "compression_ratio": arc["compression_ratio"],
            "saved_pct": arc["saved_pct"],
        }

    # ------------------------------------------------------------------
    # Block-7B Windows-native Document Corpus Store helpers (server-scoped)
    # ------------------------------------------------------------------
    def _corpus_scope_sql(
        self,
        chat_id: str,
        project_id: Optional[str],
        doc_filter: Optional[str] = None,
        alias: str = "c",
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if project_id:
            clauses.append(f"({alias}.chat_id = ? OR {alias}.project_id = ?)")
            params.extend([str(chat_id), str(project_id)])
        else:
            clauses.append(f"{alias}.chat_id = ?")
            params.append(str(chat_id))
        if doc_filter:
            df = str(doc_filter).strip()
            clauses.append(
                f"({alias}.corpus_doc_id = ? OR {alias}.attachment_id = ? OR LOWER({alias}.filename) LIKE LOWER(?))"
            )
            params.extend([df, df, f"%{df}%"])
        return " AND ".join(clauses), params

    def search_corpus_fts(
        self,
        fts_query: str,
        *,
        chat_id: str,
        project_id: Optional[str] = None,
        doc_filter: Optional[str] = None,
        limit: int = 48,
    ) -> List[Dict[str, Any]]:
        if not (fts_query or "").strip():
            return []
        where_sql, scope_params = self._corpus_scope_sql(chat_id, project_id, doc_filter=doc_filter, alias="c")
        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""
                SELECT c.*
                FROM corpus_chunks_fts f
                JOIN corpus_chunks c ON c.id = f.rowid
                WHERE corpus_chunks_fts MATCH ? AND {where_sql}
                ORDER BY bm25(corpus_chunks_fts, 2.0, 1.0)
                LIMIT ?
                """,
                [fts_query, *scope_params, max(1, min(200, int(limit)))],
            ).fetchall()
            return self._hydrate_corpus_chunks([dict(r) for r in rows])
        except sqlite3.OperationalError:
            return []

    def get_corpus_chunks_in_scope(
        self,
        *,
        chat_id: str,
        project_id: Optional[str] = None,
        doc_filter: Optional[str] = None,
        limit: int = 240,
    ) -> List[Dict[str, Any]]:
        where_sql, scope_params = self._corpus_scope_sql(chat_id, project_id, doc_filter=doc_filter, alias="c")
        conn = self._get_conn()
        rows = conn.execute(
            f"""
            SELECT c.*
            FROM corpus_chunks c
            WHERE {where_sql}
            ORDER BY c.created_at DESC, c.chunk_idx ASC
            LIMIT ?
            """,
            [*scope_params, max(1, min(1000, int(limit)))],
        ).fetchall()
        return self._hydrate_corpus_chunks([dict(r) for r in rows])

    def resolve_corpus_doc(
        self,
        doc_ref: str,
        *,
        chat_id: str,
        project_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        ref = str(doc_ref or "").strip()
        if not ref:
            return None
        where_sql, scope_params = self._corpus_scope_sql(chat_id, project_id, doc_filter=None, alias="c")
        conn = self._get_conn()
        # Prefer exact corpus_doc_id / attachment_id inside current chat first, then project, then filename match.
        row = conn.execute(
            f"""
            SELECT c.attachment_id, c.corpus_doc_id, c.filename,
                   COUNT(*) AS chunk_count,
                   COALESCE(MAX(c.char_end), 0) AS total_chars
            FROM corpus_chunks c
            WHERE {where_sql}
              AND (c.corpus_doc_id = ? OR c.attachment_id = ? OR LOWER(c.filename) = LOWER(?))
            GROUP BY c.attachment_id
            ORDER BY
                CASE WHEN c.chat_id = ? THEN 0 ELSE 1 END,
                CASE WHEN c.corpus_doc_id = ? OR c.attachment_id = ? THEN 0 ELSE 1 END,
                MAX(c.created_at) DESC
            LIMIT 1
            """,
            [*scope_params, ref, ref, ref, str(chat_id), ref, ref],
        ).fetchone()
        return _row_to_dict(row)

    def get_corpus_chunks_by_index_range(
        self, attachment_id: str, chunk_start: int, chunk_end: int
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT * FROM corpus_chunks
            WHERE attachment_id = ? AND chunk_idx >= ? AND chunk_idx <= ?
            ORDER BY chunk_idx ASC
            """,
            (str(attachment_id), int(chunk_start), int(chunk_end)),
        ).fetchall()
        return self._hydrate_corpus_chunks([dict(r) for r in rows])

    def get_corpus_chunks_by_char_range(
        self, attachment_id: str, char_start: int, char_end: int
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT * FROM corpus_chunks
            WHERE attachment_id = ? AND char_end > ? AND char_start < ?
            ORDER BY chunk_idx ASC
            """,
            (str(attachment_id), int(char_start), int(char_end)),
        ).fetchall()
        return self._hydrate_corpus_chunks([dict(r) for r in rows])

    def list_corpus_docs(
        self,
        *,
        chat_id: str,
        project_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        where_sql, scope_params = self._corpus_scope_sql(chat_id, project_id, doc_filter=None, alias="c")
        conn = self._get_conn()
        rows = conn.execute(
            f"""
            SELECT c.attachment_id, c.corpus_doc_id, c.filename, c.chat_id,
                   COUNT(*) AS chunk_count,
                   COALESCE(MAX(c.char_end), 0) AS full_chars,
                   COALESCE(MAX(c.block_32k_idx), 0) + 1 AS block_32k_count
            FROM corpus_chunks c
            WHERE {where_sql}
            GROUP BY c.attachment_id
            ORDER BY MAX(c.created_at) DESC
            """,
            scope_params,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_chat_corpus_overview(self, *, chat_id: str) -> List[Dict[str, Any]]:
        """Read-only per-document corpus inventory for the /docs inspector.

        Current-chat scope only (never project-wide), one row per indexed corpus
        document with chunk/32K-block/byte/token totals. `source` is 'folder' for
        internal mounted-folder anchors (attachments row with message_id NULL) and
        'attachment' for message-linked uploads. Metadata only, no hydration.
        """
        where_sql, scope_params = self._corpus_scope_sql(chat_id, None, doc_filter=None, alias="c")
        conn = self._get_conn()
        rows = conn.execute(
            f"""
            SELECT c.corpus_doc_id, c.attachment_id, c.filename,
                   COUNT(*) AS chunk_count,
                   COALESCE(MAX(c.char_end), 0) AS full_chars,
                   COALESCE(MAX(c.block_32k_idx), 0) + 1 AS block_32k_count,
                   COALESCE(SUM(c.byte_length), 0) AS total_bytes,
                   COALESCE(SUM(c.est_tokens), 0) AS est_tokens,
                   CASE WHEN a.id IS NOT NULL AND a.message_id IS NULL THEN 'folder'
                        ELSE 'attachment' END AS source
            FROM corpus_chunks c
            LEFT JOIN attachments a ON a.id = c.attachment_id
            WHERE {where_sql}
            GROUP BY c.corpus_doc_id, c.attachment_id, c.filename
            ORDER BY MAX(c.created_at) DESC
            """,
            scope_params,
        ).fetchall()
        return [dict(r) for r in rows]

    def has_corpus_manifest_or_large_docs(
        self,
        *,
        chat_id: str,
        project_id: Optional[str] = None,
        min_chars: int = 32_000,
    ) -> bool:
        """True when any linked attachment in scope is manifest-mode or exceeds min_chars."""
        conn = self._get_conn()
        if project_id:
            row = conn.execute(
                """
                SELECT 1
                FROM attachments a
                JOIN chats ch ON ch.id = a.chat_id
                WHERE a.message_id IS NOT NULL
                  AND a.kind = 'document'
                  AND (a.chat_id = ? OR ch.project_id = ?)
                  AND (a.render_mode = 'manifest' OR a.full_chars > ?)
                LIMIT 1
                """,
                (str(chat_id), str(project_id), int(min_chars)),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT 1
                FROM attachments a
                WHERE a.message_id IS NOT NULL
                  AND a.kind = 'document'
                  AND a.chat_id = ?
                  AND (a.render_mode = 'manifest' OR a.full_chars > ?)
                LIMIT 1
                """,
                (str(chat_id), int(min_chars)),
            ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Last-User Edit & Multi-Version A/B Answer Switching (`message_versions`)
    # ------------------------------------------------------------------
    def _build_version_meta_map(
        self,
        chat_id: str,
        user_message_ids: Sequence[str],
        *,
        include_content: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        uids = [str(u) for u in user_message_ids if u]
        if not uids:
            return {}
        conn = self._get_conn()
        ph = ",".join("?" for _ in uids)
        extra_cols = ", assistant_content, assistant_reasoning" if include_content else ""
        rows = conn.execute(
            f"""
            SELECT user_message_id, version_num, user_effort, assistant_effort,
                   decode_tps, total_ms, think_tokens, answer_tokens,
                   prompt_tokens, cached_tokens,
                   assistant_temperature, assistant_lora_adapter, assistant_turn_status,
                   is_active, created_at{extra_cols}
            FROM message_versions
            WHERE chat_id = ? AND user_message_id IN ({ph})
            ORDER BY user_message_id ASC, version_num ASC
            """,
            [str(chat_id)] + uids,
        ).fetchall()
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            grouped.setdefault(str(r["user_message_id"]), []).append(dict(r))

        meta_map: Dict[str, Dict[str, Any]] = {}
        for uid, items in grouped.items():
            if len(items) <= 1 and not include_content:
                continue
            active_num = items[-1]["version_num"]
            for it in items:
                if int(it.get("is_active") or 0):
                    active_num = int(it["version_num"])
            versions_list: List[Dict[str, Any]] = []
            for it in items:
                entry: Dict[str, Any] = {
                    "version_num": int(it["version_num"]),
                    "user_effort": str(it.get("user_effort") or ""),
                    "assistant_effort": str(it.get("assistant_effort") or ""),
                    "decode_tps": float(it.get("decode_tps") or 0.0),
                    "total_ms": float(it.get("total_ms") or 0.0),
                    "think_tokens": int(it.get("think_tokens") or 0),
                    "answer_tokens": int(it.get("answer_tokens") or 0),
                    "prompt_tokens": int(it.get("prompt_tokens") or 0),
                    "cached_tokens": int(it.get("cached_tokens") or 0),
                    "assistant_temperature": it.get("assistant_temperature"),
                    "assistant_lora_adapter": it.get("assistant_lora_adapter"),
                    "assistant_turn_status": str(it.get("assistant_turn_status") or ""),
                    "is_active": int(it.get("is_active") or 0),
                    "created_at": float(it.get("created_at") or 0.0),
                }
                if include_content:
                    entry["assistant_content"] = str(it.get("assistant_content") or "")
                    entry["assistant_reasoning"] = str(it.get("assistant_reasoning") or "")
                versions_list.append(entry)
            meta_map[uid] = {
                "user_message_id": uid,
                "active_version": int(active_num),
                "version_count": len(items),
                "versions": versions_list,
            }
        return meta_map

    def _attach_version_meta(self, chat_id: str, msgs: List[Dict[str, Any]]) -> None:
        user_ids = [str(m["id"]) for m in msgs if m.get("role") == "user"]
        if not user_ids:
            return
        meta_map = self._build_version_meta_map(chat_id, user_ids)
        if not meta_map:
            return
        user_by_id = {str(m["id"]): m for m in msgs if m.get("role") == "user"}
        for idx, m in enumerate(msgs):
            if m.get("role") == "user" and str(m["id"]) in meta_map:
                m["version_meta"] = meta_map[str(m["id"])]
            elif m.get("role") == "assistant":
                pid = str(m.get("parent_id") or "")
                if pid in meta_map:
                    m["version_meta"] = meta_map[pid]
                elif idx > 0 and msgs[idx - 1].get("role") == "user" and str(msgs[idx - 1]["id"]) in meta_map:
                    m["version_meta"] = meta_map[str(msgs[idx - 1]["id"])]

    def get_last_turn_pair(
        self, chat_id: str, user_message_id: str
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """Validate `user_message_id` is the LAST user message in `chat_id` and return hydrated `(user, assistant)`."""
        conn = self._get_conn()
        u_row = conn.execute(
            "SELECT * FROM messages WHERE id = ? AND chat_id = ?",
            (str(user_message_id), str(chat_id)),
        ).fetchone()
        if u_row is None:
            raise KeyError("Message not found")
        if str(u_row["role"]) != "user":
            raise ValueError("Only user messages can be edited")
        later_user = conn.execute(
            "SELECT id FROM messages WHERE chat_id = ? AND role = 'user' AND seq > ? LIMIT 1",
            (str(chat_id), int(u_row["seq"])),
        ).fetchone()
        if later_user is not None:
            raise ValueError("not_last_user")

        u_dict = dict(u_row)
        self._hydrate_message_dicts(chat_id, [u_dict], parse_tools=False)
        att_map = self.get_attachments_for_chat(chat_id, message_ids=[u_dict["id"]])
        u_dict["attachments"] = att_map.get(u_dict["id"], [])

        a_row = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? AND role = 'assistant' AND seq > ? ORDER BY seq ASC LIMIT 1",
            (str(chat_id), int(u_row["seq"])),
        ).fetchone()
        a_dict: Optional[Dict[str, Any]] = None
        if a_row is not None:
            a_dict = dict(a_row)
            self._hydrate_message_dicts(chat_id, [a_dict], parse_tools=True)
        return u_dict, a_dict

    def snapshot_initial_turn_version(self, chat_id: str, user_message_id: str) -> int:
        """Ensure the current `(U_last, A_last)` pair is safely snapshotted as version 1 before first edit."""
        u_dict, a_dict = self.get_last_turn_pair(chat_id, user_message_id)
        with self._write_lock:
            conn = self._get_conn()
            cnt_row = conn.execute(
                "SELECT COUNT(*) AS n FROM message_versions WHERE chat_id = ? AND user_message_id = ?",
                (str(chat_id), str(user_message_id)),
            ).fetchone()
            existing_n = int(cnt_row["n"]) if cnt_row else 0
            if existing_n > 0:
                return existing_n
            now = float(a_dict["created_at"]) if a_dict else float(u_dict.get("created_at") or time.time())
            conn.execute(
                """
                INSERT INTO message_versions (
                    id, chat_id, user_message_id, version_num,
                    user_content, user_effort, user_memory_tail, user_taint, user_ctx_taint,
                    assistant_content, assistant_reasoning, assistant_tool_calls_json, assistant_effort,
                    think_tokens, answer_tokens, think_ms, tool_ms, total_ms, decode_tps,
                    prompt_tokens, cached_tokens, assistant_taint, assistant_ctx_taint,
                    assistant_temperature, assistant_lora_adapter, assistant_turn_status,
                    is_active, created_at
                ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    uuid.uuid4().hex,
                    str(chat_id),
                    str(user_message_id),
                    str(u_dict.get("content") or ""),
                    str(u_dict.get("effort_used") or ""),
                    str(u_dict.get("memory_tail") or ""),
                    int(u_dict.get("taint") or 0),
                    int(u_dict.get("ctx_taint") or 0),
                    str(a_dict.get("content") or "") if a_dict else "",
                    str(a_dict.get("reasoning_content") or "") if a_dict else "",
                    str(a_dict.get("tool_calls_json") or "") if a_dict else "",
                    str(a_dict.get("effort_used") or "") if a_dict else "",
                    int(a_dict.get("think_tokens") or 0) if a_dict else 0,
                    int(a_dict.get("answer_tokens") or 0) if a_dict else 0,
                    float(a_dict.get("think_ms") or 0.0) if a_dict else 0.0,
                    float(a_dict.get("tool_ms") or 0.0) if a_dict else 0.0,
                    float(a_dict.get("total_ms") or 0.0) if a_dict else 0.0,
                    float(a_dict.get("decode_tps") or 0.0) if a_dict else 0.0,
                    int(a_dict.get("prompt_tokens") or 0) if a_dict else 0,
                    int(a_dict.get("cached_tokens") or 0) if a_dict else 0,
                    int(a_dict.get("taint") or 0) if a_dict else 0,
                    int(a_dict.get("ctx_taint") or 0) if a_dict else 0,
                    a_dict.get("temperature") if a_dict else None,
                    a_dict.get("lora_adapter") if a_dict else None,
                    str(a_dict.get("turn_status") or "") if a_dict else "",
                    now,
                ),
            )
            return 1

    def commit_edited_turn_version(
        self,
        chat_id: str,
        user_message_id: str,
        *,
        user_content: str,
        user_effort: str,
        user_memory_tail: str,
        user_taint: int,
        user_ctx_taint: int,
        assistant_content: str,
        assistant_reasoning: str,
        assistant_tool_calls_json: str,
        assistant_effort: str,
        think_tokens: int,
        answer_tokens: int,
        think_ms: float,
        tool_ms: float,
        total_ms: float,
        decode_tps: float,
        prompt_tokens: int,
        cached_tokens: int,
        assistant_taint: int,
        assistant_ctx_taint: int,
        fallback_assistant_id: Optional[str] = None,
        persist_status: str = "",
        persist_open_items: Optional[Sequence[str]] = None,
        assistant_temperature: Optional[float] = None,
        assistant_lora_adapter: Optional[str] = None,
        assistant_turn_status: str = "",
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """Persist edited turn as the newest active version (auto-selected) while preserving all prior versions."""
        now = time.time()
        clean_persist_status = str(persist_status or "").strip()
        clean_temp = float(assistant_temperature) if assistant_temperature is not None else None
        clean_lora = str(assistant_lora_adapter).strip()[:120] if assistant_lora_adapter is not None else None
        clean_tstatus = str(assistant_turn_status or "").strip()[:40]
        poi_list = [str(x) for x in persist_open_items] if persist_open_items else []
        poi_json = json.dumps(poi_list, ensure_ascii=False) if poi_list else ""
        with self._write_lock:
            u_cur, a_cur = self.get_last_turn_pair(chat_id, user_message_id)
            self.snapshot_initial_turn_version(chat_id, user_message_id)
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                max_row = conn.execute(
                    "SELECT COALESCE(MAX(version_num), 0) AS mv FROM message_versions WHERE chat_id = ? AND user_message_id = ?",
                    (str(chat_id), str(user_message_id)),
                ).fetchone()
                next_ver = int(max_row["mv"]) + 1 if max_row else 1

                conn.execute(
                    "UPDATE message_versions SET is_active = 0 WHERE chat_id = ? AND user_message_id = ?",
                    (str(chat_id), str(user_message_id)),
                )
                conn.execute(
                    """
                    INSERT INTO message_versions (
                        id, chat_id, user_message_id, version_num,
                        user_content, user_effort, user_memory_tail, user_taint, user_ctx_taint,
                        assistant_content, assistant_reasoning, assistant_tool_calls_json, assistant_effort,
                        think_tokens, answer_tokens, think_ms, tool_ms, total_ms, decode_tps,
                        prompt_tokens, cached_tokens, assistant_taint, assistant_ctx_taint,
                        assistant_temperature, assistant_lora_adapter, assistant_turn_status,
                        is_active, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        str(chat_id),
                        str(user_message_id),
                        next_ver,
                        str(user_content),
                        str(user_effort),
                        str(user_memory_tail),
                        clamp_taint(user_taint),
                        clamp_taint(user_ctx_taint),
                        str(assistant_content),
                        str(assistant_reasoning),
                        str(assistant_tool_calls_json),
                        str(assistant_effort),
                        int(think_tokens or 0),
                        int(answer_tokens or 0),
                        float(think_ms or 0.0),
                        float(tool_ms or 0.0),
                        float(total_ms or 0.0),
                        float(decode_tps or 0.0),
                        int(prompt_tokens or 0),
                        int(cached_tokens or 0),
                        clamp_taint(assistant_taint),
                        clamp_taint(assistant_ctx_taint),
                        clean_temp,
                        clean_lora,
                        clean_tstatus,
                        now,
                    ),
                )

                # Update active user message row in place (preserving id, seq, attachments).
                conn.execute(
                    """
                    UPDATE messages
                    SET content = ?, effort_used = ?, memory_tail = ?, taint = ?, ctx_taint = ?,
                        is_archived = 0, archive_offset = 0, archive_length = 0, archive_item_idx = 0
                    WHERE id = ?
                    """,
                    (
                        str(user_content),
                        str(user_effort),
                        str(user_memory_tail),
                        clamp_taint(user_taint),
                        clamp_taint(user_ctx_taint),
                        str(user_message_id),
                    ),
                )
                self._index_message(conn, str(user_message_id), str(chat_id), str(user_content), "")

                # Update paired assistant message row (or create if missing).
                if a_cur is not None:
                    asst_id = str(a_cur["id"])
                    conn.execute(
                        """
                        UPDATE messages
                        SET content = ?, reasoning_content = ?, tool_calls_json = ?, effort_used = ?,
                            think_tokens = ?, answer_tokens = ?, think_ms = ?, tool_ms = ?, total_ms = ?,
                            decode_tps = ?, prompt_tokens = ?, cached_tokens = ?, taint = ?, ctx_taint = ?,
                            persist_status = ?, persist_open_items = ?,
                            temperature = ?, lora_adapter = ?, turn_status = ?,
                            is_archived = 0, archive_offset = 0, archive_length = 0, archive_item_idx = 0,
                            created_at = ?
                        WHERE id = ?
                        """,
                        (
                            str(assistant_content),
                            str(assistant_reasoning),
                            str(assistant_tool_calls_json),
                            str(assistant_effort),
                            int(think_tokens or 0),
                            int(answer_tokens or 0),
                            float(think_ms or 0.0),
                            float(tool_ms or 0.0),
                            float(total_ms or 0.0),
                            float(decode_tps or 0.0),
                            int(prompt_tokens or 0),
                            int(cached_tokens or 0),
                            clamp_taint(assistant_taint),
                            clamp_taint(assistant_ctx_taint),
                            clean_persist_status,
                            poi_json,
                            clean_temp,
                            clean_lora,
                            clean_tstatus,
                            now,
                            asst_id,
                        ),
                    )
                else:
                    asst_id = fallback_assistant_id or uuid.uuid4().hex
                    asst_seq = int(u_cur["seq"]) + 1
                    conn.execute(
                        """
                        INSERT INTO messages (
                            id, chat_id, parent_id, origin_message_id, seq, role, content, reasoning_content,
                            tool_calls_json, effort_used, think_tokens, answer_tokens,
                            think_ms, tool_ms, total_ms, decode_tps, prompt_tokens, cached_tokens, memory_tail,
                            taint, ctx_taint, blob_sha, persist_status, persist_open_items,
                            temperature, lora_adapter, turn_status, created_at
                        ) VALUES (?, ?, ?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, '', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            asst_id,
                            str(chat_id),
                            str(user_message_id),
                            asst_id,
                            asst_seq,
                            str(assistant_content),
                            str(assistant_reasoning),
                            str(assistant_tool_calls_json),
                            str(assistant_effort),
                            int(think_tokens or 0),
                            int(answer_tokens or 0),
                            float(think_ms or 0.0),
                            float(tool_ms or 0.0),
                            float(total_ms or 0.0),
                            float(decode_tps or 0.0),
                            int(prompt_tokens or 0),
                            int(cached_tokens or 0),
                            clamp_taint(assistant_taint),
                            clamp_taint(assistant_ctx_taint),
                            clean_persist_status,
                            poi_json,
                            clean_temp,
                            clean_lora,
                            clean_tstatus,
                            now,
                        ),
                    )
                self._index_message(conn, asst_id, str(chat_id), str(assistant_content), str(assistant_reasoning))
                conn.execute(
                    "UPDATE chats SET history_rev = history_rev + 1, updated_at = ? WHERE id = ?",
                    (now, str(chat_id)),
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

        u_out, a_out = self.get_last_turn_pair(chat_id, user_message_id)
        assert a_out is not None
        v_meta = self._build_version_meta_map(chat_id, [user_message_id]).get(str(user_message_id), {})
        u_out["version_meta"] = v_meta
        a_out["version_meta"] = v_meta
        return u_out, a_out, v_meta

    def select_turn_version(
        self,
        chat_id: str,
        user_message_id: str,
        *,
        version_num: Optional[int] = None,
        delta: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Switch active version (`1..N`) on the last user turn and persist as active history."""
        now = time.time()
        with self._write_lock:
            u_cur, a_cur = self.get_last_turn_pair(chat_id, user_message_id)
            conn = self._get_conn()
            all_vers = conn.execute(
                "SELECT * FROM message_versions WHERE chat_id = ? AND user_message_id = ? ORDER BY version_num ASC",
                (str(chat_id), str(user_message_id)),
            ).fetchall()
            if not all_vers:
                raise KeyError("No versions found for this message")

            cur_active = int(all_vers[-1]["version_num"])
            for r in all_vers:
                if int(r["is_active"] or 0):
                    cur_active = int(r["version_num"])
                    break
            if version_num is not None:
                target_num = int(version_num)
            elif delta is not None:
                target_num = cur_active + int(delta)
            else:
                target_num = cur_active

            target_row = next((r for r in all_vers if int(r["version_num"]) == target_num), None)
            if target_row is None:
                raise ValueError(f"Version {target_num} out of range (1..{len(all_vers)})")

            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE message_versions SET is_active = 0 WHERE chat_id = ? AND user_message_id = ?",
                    (str(chat_id), str(user_message_id)),
                )
                conn.execute(
                    "UPDATE message_versions SET is_active = 1 WHERE id = ?",
                    (str(target_row["id"]),),
                )
                conn.execute(
                    """
                    UPDATE messages
                    SET content = ?, effort_used = ?, memory_tail = ?, taint = ?, ctx_taint = ?,
                        is_archived = 0, archive_offset = 0, archive_length = 0, archive_item_idx = 0
                    WHERE id = ?
                    """,
                    (
                        str(target_row["user_content"] or ""),
                        str(target_row["user_effort"] or ""),
                        str(target_row["user_memory_tail"] or ""),
                        int(target_row["user_taint"] or 0),
                        int(target_row["user_ctx_taint"] or 0),
                        str(user_message_id),
                    ),
                )
                self._index_message(conn, str(user_message_id), str(chat_id), str(target_row["user_content"] or ""), "")

                if a_cur is not None:
                    asst_id = str(a_cur["id"])
                    t_keys = target_row.keys()
                    conn.execute(
                        """
                        UPDATE messages
                        SET content = ?, reasoning_content = ?, tool_calls_json = ?, effort_used = ?,
                            think_tokens = ?, answer_tokens = ?, think_ms = ?, tool_ms = ?, total_ms = ?,
                            decode_tps = ?, prompt_tokens = ?, cached_tokens = ?, taint = ?, ctx_taint = ?,
                            temperature = ?, lora_adapter = ?, turn_status = ?,
                            is_archived = 0, archive_offset = 0, archive_length = 0, archive_item_idx = 0,
                            created_at = ?
                        WHERE id = ?
                        """,
                        (
                            str(target_row["assistant_content"] or ""),
                            str(target_row["assistant_reasoning"] or ""),
                            str(target_row["assistant_tool_calls_json"] or ""),
                            str(target_row["assistant_effort"] or ""),
                            int(target_row["think_tokens"] or 0),
                            int(target_row["answer_tokens"] or 0),
                            float(target_row["think_ms"] or 0.0),
                            float(target_row["tool_ms"] or 0.0),
                            float(target_row["total_ms"] or 0.0),
                            float(target_row["decode_tps"] or 0.0),
                            int(target_row["prompt_tokens"] or 0),
                            int(target_row["cached_tokens"] or 0),
                            int(target_row["assistant_taint"] or 0),
                            int(target_row["assistant_ctx_taint"] or 0),
                            target_row["assistant_temperature"] if "assistant_temperature" in t_keys else None,
                            target_row["assistant_lora_adapter"] if "assistant_lora_adapter" in t_keys else None,
                            str(target_row["assistant_turn_status"] or "") if "assistant_turn_status" in t_keys else "",
                            float(target_row["created_at"] or now),
                            asst_id,
                        ),
                    )
                    self._index_message(
                        conn,
                        asst_id,
                        str(chat_id),
                        str(target_row["assistant_content"] or ""),
                        str(target_row["assistant_reasoning"] or ""),
                    )
                conn.execute(
                    "UPDATE chats SET history_rev = history_rev + 1, updated_at = ? WHERE id = ?",
                    (now, str(chat_id)),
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

        u_out, a_out = self.get_last_turn_pair(chat_id, user_message_id)
        v_meta = self._build_version_meta_map(chat_id, [user_message_id]).get(str(user_message_id), {})
        u_out["version_meta"] = v_meta
        if a_out is not None:
            a_out["version_meta"] = v_meta
        return {
            "user_message": u_out,
            "assistant_message": a_out,
            "version_meta": v_meta,
        }

    def list_turn_versions(self, chat_id: str, user_message_id: str) -> Dict[str, Any]:
        meta = self._build_version_meta_map(
            chat_id, [user_message_id], include_content=True
        ).get(str(user_message_id))
        if meta is None:
            return {
                "user_message_id": str(user_message_id),
                "active_version": 1,
                "version_count": 1,
                "versions": [],
            }
        return meta

    def get_turn_version(self, chat_id: str, user_message_id: str, version_num: int) -> Optional[Dict[str, Any]]:
        """Return full content + telemetry for a single message_versions entry."""
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT * FROM message_versions
            WHERE chat_id = ? AND user_message_id = ? AND version_num = ?
            """,
            (str(chat_id), str(user_message_id), int(version_num)),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["prefix_hit_pct"] = (
            round(100.0 * float(d["cached_tokens"]) / float(d["prompt_tokens"]), 1)
            if int(d.get("prompt_tokens") or 0) > 0
            else 0.0
        )
        return d

    # ---- Per-chat verified image registry (/api/img/<chat_id>/<n>) ----

    def register_chat_images(
        self,
        chat_id: str,
        message_id: str,
        raw_images: List[Dict[str, Any]],
        *,
        max_per_call: int = 8,
    ) -> List[Dict[str, Any]]:
        """Register tool-returned image URLs under monotonic per-chat integer handles (`img:1..N`).

        Deduplicates by SHA-256 within the same chat (reusing existing img_num). Never exposes
        or accepts arbitrary LLM-authored URLs.
        """
        if not chat_id or not raw_images:
            return []
        out: List[Dict[str, Any]] = []
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            max_row = conn.execute(
                "SELECT COALESCE(MAX(img_num), 0) AS mn FROM chat_images WHERE chat_id = ?",
                (str(chat_id),),
            ).fetchone()
            next_num = int(max_row["mn"]) if max_row else 0
            seen_batch: Set[str] = set()
            for item in raw_images:
                if len(out) >= max_per_call:
                    break
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                if not url.lower().startswith(("http://", "https://")):
                    continue
                sha = hashlib.sha256(url.encode("utf-8")).hexdigest()
                if sha in seen_batch:
                    continue
                seen_batch.add(sha)
                existing = conn.execute(
                    "SELECT img_num, title, source_url, domain, kind FROM chat_images WHERE chat_id = ? AND url_sha256 = ? LIMIT 1",
                    (str(chat_id), sha),
                ).fetchone()
                title = str(item.get("title") or "").strip()[:160]
                src_u = str(item.get("source_url") or "").strip()[:500]
                dom = str(item.get("domain") or "").strip()[:80]
                kind = str(item.get("kind") or "search_thumbnail").strip()[:40]
                if existing is not None:
                    num = int(existing["img_num"])
                    title = title or str(existing["title"] or "")
                    src_u = src_u or str(existing["source_url"] or "")
                    dom = dom or str(existing["domain"] or "")
                    kind = str(existing["kind"] or kind)
                else:
                    next_num += 1
                    num = next_num
                    conn.execute(
                        """
                        INSERT INTO chat_images (
                            chat_id, img_num, message_id, url, url_sha256,
                            title, source_url, domain, kind, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(chat_id),
                            num,
                            str(message_id or ""),
                            url,
                            sha,
                            title,
                            src_u,
                            dom,
                            kind,
                            now,
                        ),
                    )
                out.append(
                    {
                        "img_num": num,
                        "handle": f"img:{num}",
                        "proxy_path": f"/api/img/{chat_id}/{num}",
                        "title": title,
                        "source_url": src_u,
                        "domain": dom,
                        "kind": kind,
                    }
                )
        return out

    def get_chat_image(self, chat_id: str, img_num: int) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM chat_images WHERE chat_id = ? AND img_num = ?",
            (str(chat_id), int(img_num)),
        ).fetchone()
        return dict(row) if row is not None else None

    # ---- Blocks A/B/C helpers: tabular attachments, folder corpus docs, approved fetch URLs ----

    def list_all_attachments_for_chat(self, chat_id: str) -> List[Dict[str, Any]]:
        """Message-linked attachments of a chat, oldest first.

        Excludes internal folder-corpus anchor rows (id=fld_..., kind='document',
        message_id NULL): they are storage bookkeeping, not user/sandbox/table
        attachments, and must not trigger e.g. the table auto-latch. Cleanup paths
        (delete_chat, delete_corpus_docs) use direct SQL and still remove anchors.
        """
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT id, chat_id, message_id, filename, mime_type, kind, size_bytes, sha256
            FROM attachments
            WHERE chat_id = ? AND message_id IS NOT NULL
            ORDER BY created_at ASC, sort_order ASC
            """,
            (str(chat_id),),
        ).fetchall()
        return [dict(r) for r in rows]

    def list_tabular_attachments_for_chat(self, chat_id: str) -> List[Dict[str, Any]]:
        all_rows = self.list_all_attachments_for_chat(chat_id)
        return [
            r
            for r in all_rows
            if Path(str(r.get("filename") or "")).suffix.lower() in (".csv", ".tsv", ".xlsx")
        ]

    def chat_has_tabular_attachments(self, chat_id: str) -> bool:
        return len(self.list_tabular_attachments_for_chat(chat_id)) > 0

    def get_chat_mounted_folders(self, chat_id: str) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute("SELECT mounted_folders_json FROM chats WHERE id = ?", (str(chat_id),)).fetchone()
        if row is None:
            return []
        try:
            val = json.loads(str(row["mounted_folders_json"] or "[]"))
            return val if isinstance(val, list) else []
        except json.JSONDecodeError:
            return []

    def set_chat_mounted_folders(self, chat_id: str, folders: List[Dict[str, Any]]) -> None:
        raw = json.dumps(folders if isinstance(folders, list) else [], ensure_ascii=False)
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                "UPDATE chats SET mounted_folders_json = ?, updated_at = ? WHERE id = ?",
                (raw, time.time(), str(chat_id)),
            )

    def get_chat_approved_urls(self, chat_id: str) -> List[str]:
        conn = self._get_conn()
        row = conn.execute("SELECT approved_fetch_urls_json FROM chats WHERE id = ?", (str(chat_id),)).fetchone()
        if row is None:
            return []
        try:
            val = json.loads(str(row["approved_fetch_urls_json"] or "[]"))
            return [str(u) for u in val if isinstance(u, str)] if isinstance(val, list) else []
        except json.JSONDecodeError:
            return []

    def add_chat_approved_url(self, chat_id: str, url: str) -> List[str]:
        clean = str(url or "").strip()
        if not clean:
            return self.get_chat_approved_urls(chat_id)
        with self._write_lock:
            cur = self.get_chat_approved_urls(chat_id)
            if clean not in cur:
                cur.append(clean)
                cur = cur[-100:]
                conn = self._get_conn()
                conn.execute(
                    "UPDATE chats SET approved_fetch_urls_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(cur, ensure_ascii=False), time.time(), str(chat_id)),
                )
            return cur

    def upsert_folder_corpus_doc(
        self,
        *,
        chat_id: str,
        project_id: Optional[str],
        doc_id: str,
        filename: str,
        full_text: str,
    ) -> int:
        """Serialize folder frame appends with their DB references and compaction."""
        with self.write_operation_lock():
            return self._upsert_folder_corpus_doc_locked(
                chat_id=chat_id,
                project_id=project_id,
                doc_id=doc_id,
                filename=filename,
                full_text=full_text,
            )

    def _upsert_folder_corpus_doc_locked(
        self,
        *,
        chat_id: str,
        project_id: Optional[str],
        doc_id: str,
        filename: str,
        full_text: str,
    ) -> int:
        """Replace corpus chunks for one mounted-folder file (lossless FTS5 + MSARC1 solid blocks).

        Folder docs are keyed by `doc_id` (fld_*): `attachment_id` == `corpus_doc_id` == `doc_id`.
        A minimal `attachments` anchor row (message_id NULL, no blob) keeps the
        `corpus_chunks.attachment_id` foreign key satisfied (PRAGMA foreign_keys=ON).
        Chunk text lives in KIND_CORPUS_BLOCK solid frames inside `<chat_id>.msarc` exactly like
        `create_attachment` (zero SQLite bloat); `_hydrate_corpus_chunks` reads them back via the
        archive spans. Dead frames of older versions are reclaimed by `compact_chat_archive`.
        """
        chat_id = str(chat_id or "").strip()
        doc_id = str(doc_id or "").strip()
        if not chat_id or not doc_id:
            raise ValueError("chat_id and doc_id are required for folder corpus docs")
        norm_text = normalize_corpus_text(str(full_text or ""))
        chunks = chunk_document_text(norm_text)
        now = time.time()
        full_chars = len(norm_text)
        chunk_count = len(chunks)
        block_32k_count = (max(int(c["block_32k_idx"]) for c in chunks) + 1) if chunks else 0
        doc_sha = hashlib.sha256(norm_text.encode("utf-8")).hexdigest() if norm_text else ""

        # Pack lossless chunk text into solid LZMA2 blocks (same frame format as create_attachment).
        chunk_spans: List[Tuple[int, int, int]] = []
        for blk_start in range(0, len(chunks), CORPUS_SOLID_BLOCK_CHUNKS):
            blk = chunks[blk_start : blk_start + CORPUS_SOLID_BLOCK_CHUNKS]
            blk_bytes = json.dumps([str(c["text"]) for c in blk], ensure_ascii=False).encode("utf-8")
            binfo = self.archive_store.append_frame(
                "chat",
                chat_id,
                KIND_CORPUS_BLOCK,
                blk_bytes,
                key=f"{doc_id}:{blk_start}",
            )
            for item_i in range(len(blk)):
                chunk_spans.append((int(binfo["offset"]), int(binfo["length"]), item_i))

        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                # Replace the previous version of this doc (FTS rows removed explicitly; the
                # corpus_chunks_ad trigger fires again on the chunk DELETE — harmless no-op).
                old_rows = conn.execute(
                    "SELECT id FROM corpus_chunks WHERE chat_id = ? AND corpus_doc_id = ?",
                    (chat_id, doc_id),
                ).fetchall()
                for r in old_rows:
                    conn.execute("DELETE FROM corpus_chunks_fts WHERE rowid = ?", (int(r["id"]),))
                conn.execute(
                    "DELETE FROM corpus_chunks WHERE chat_id = ? AND corpus_doc_id = ?",
                    (chat_id, doc_id),
                )
                # FK anchor row for this folder doc (never linked to a message, never a blob).
                conn.execute(
                    """
                    INSERT INTO attachments (
                        id, chat_id, message_id, sort_order, filename, mime_type,
                        kind, size_bytes, sha256, extracted_text,
                        corpus_doc_id, full_chars, chunk_count, block_32k_count,
                        render_mode, inline_text,
                        blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                        inline_archive_offset, inline_archive_length, blob, created_at
                    ) VALUES (?, ?, NULL, 0, ?, 'application/octet-stream',
                              'document', ?, ?, '',
                              ?, ?, ?, ?, '', '',
                              0, 0, 0, '', 0, 0, NULL, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        chat_id = excluded.chat_id,
                        filename = excluded.filename,
                        size_bytes = excluded.size_bytes,
                        sha256 = excluded.sha256,
                        corpus_doc_id = excluded.corpus_doc_id,
                        full_chars = excluded.full_chars,
                        chunk_count = excluded.chunk_count,
                        block_32k_count = excluded.block_32k_count
                    """,
                    (
                        doc_id,
                        chat_id,
                        str(filename),
                        len(norm_text.encode("utf-8")),
                        doc_sha,
                        doc_id,
                        full_chars,
                        chunk_count,
                        block_32k_count,
                        now,
                    ),
                )
                for idx_ch, ch in enumerate(chunks):
                    c_off, c_len, c_item = chunk_spans[idx_ch]
                    cur = conn.execute(
                        """
                        INSERT INTO corpus_chunks (
                            attachment_id, corpus_doc_id, chat_id, project_id, filename,
                            chunk_idx, block_8k_idx, block_32k_idx, char_start, char_end,
                            byte_offset, byte_length, est_tokens, sha256, taint, text,
                            archive_offset, archive_length, archive_item_idx, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            doc_id,
                            chat_id,
                            project_id,
                            str(filename),
                            int(ch["chunk_idx"]),
                            int(ch["block_8k_idx"]),
                            int(ch["block_32k_idx"]),
                            int(ch["char_start"]),
                            int(ch["char_end"]),
                            int(ch["byte_offset"]),
                            int(ch["byte_length"]),
                            int(ch["est_tokens"]),
                            str(ch["sha256"]),
                            TAINT_ATTACHMENT,
                            c_off,
                            c_len,
                            c_item,
                            now,
                        ),
                    )
                    conn.execute(
                        "INSERT INTO corpus_chunks_fts (rowid, filename, text) VALUES (?, ?, ?)",
                        (int(cur.lastrowid or 0), str(filename), redact_secrets(str(ch["text"]))),
                    )
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        return len(chunks)

    def delete_corpus_docs(self, chat_id: str, doc_ids: Sequence[str]) -> int:
        """Delete all corpus chunks (+FTS) and folder anchor rows for `doc_ids` in `chat_id`.

        Archive frames stay append-only; dead frames are reclaimed by `compact_chat_archive`.
        Real message attachments are never touched (folder anchors always have message_id NULL).
        """
        ids = [str(d) for d in doc_ids if d]
        if not ids:
            return 0
        chat_id = str(chat_id or "")
        removed = 0
        with self._write_lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                ph = ",".join("?" for _ in ids)
                old_rows = conn.execute(
                    f"SELECT id FROM corpus_chunks WHERE chat_id = ? AND corpus_doc_id IN ({ph})",
                    [chat_id, *ids],
                ).fetchall()
                for r in old_rows:
                    conn.execute("DELETE FROM corpus_chunks_fts WHERE rowid = ?", (int(r["id"]),))
                cur = conn.execute(
                    f"DELETE FROM corpus_chunks WHERE chat_id = ? AND corpus_doc_id IN ({ph})",
                    [chat_id, *ids],
                )
                removed = int(cur.rowcount or 0)
                # Drop the FK anchor rows of the removed folder docs (guarded so real
                # message attachments and drafts can never match).
                conn.execute(
                    f"DELETE FROM attachments WHERE id IN ({ph}) AND message_id IS NULL AND chat_id = ?",
                    [*ids, chat_id],
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        return removed

    # ------------------------------------------------------------------
    # Mounted-folder preload_full helpers (Tier 1.5)
    # ------------------------------------------------------------------
    @staticmethod
    def _folder_id_for_path(raw_path: str) -> str:
        norm = os.path.normcase(str(raw_path or "").strip()).lower()
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]

    def set_folder_preload_full(
        self, chat_id: str, folder_id_or_path: str, enabled: bool
    ) -> Optional[Dict[str, Any]]:
        """Toggle `preload_full` on a mounted folder entry and its anchor attachment rows."""
        target = str(folder_id_or_path or "").strip()
        target_low = target.lower()
        flag = 1 if enabled else 0
        with self._write_lock:
            folders = self.get_chat_mounted_folders(chat_id)
            matched: Optional[Dict[str, Any]] = None
            doc_ids: List[str] = []
            for entry in folders:
                p_str = str(entry.get("path") or "")
                fid = str(entry.get("id") or self._folder_id_for_path(p_str))
                entry["id"] = fid
                if fid.lower() == target_low or p_str.lower() == target_low:
                    entry["preload_full"] = flag
                    matched = dict(entry)
                    fmap = entry.get("files") if isinstance(entry.get("files"), dict) else {}
                    for meta in fmap.values():
                        if isinstance(meta, dict) and meta.get("doc_id"):
                            doc_ids.append(str(meta["doc_id"]))
            if matched is None:
                return None
            self.set_chat_mounted_folders(chat_id, folders)
            if doc_ids:
                conn = self._get_conn()
                ph = ",".join("?" for _ in doc_ids)
                conn.execute(
                    f"UPDATE attachments SET preload_full = ? "
                    f"WHERE chat_id = ? AND message_id IS NULL AND id IN ({ph})",
                    [flag, str(chat_id), *doc_ids],
                )
            return matched

    def get_folder_token_stats(self, chat_id: str, doc_ids: Sequence[str]) -> Dict[str, int]:
        """Metadata-only sum of chunks/chars/est_tokens for a folder's indexed corpus docs."""
        ids = [str(d) for d in doc_ids if d]
        if not ids:
            return {"est_tokens": 0, "full_chars": 0, "chunk_count": 0, "doc_count": 0}
        conn = self._get_conn()
        ph = ",".join("?" for _ in ids)
        row = conn.execute(
            f"""
            SELECT
                COUNT(DISTINCT corpus_doc_id) AS doc_count,
                COUNT(*) AS chunk_count,
                COALESCE(SUM(est_tokens), 0) AS est_tokens,
                COALESCE(SUM(char_end - char_start), 0) AS full_chars
            FROM corpus_chunks
            WHERE chat_id = ? AND corpus_doc_id IN ({ph})
            """,
            [str(chat_id), *ids],
        ).fetchone()
        if row is None:
            return {"est_tokens": 0, "full_chars": 0, "chunk_count": 0, "doc_count": 0}
        est_tok = int(row["est_tokens"] or 0)
        full_chars = int(row["full_chars"] or 0)
        if est_tok <= 0 and full_chars > 0:
            est_tok = max(1, (full_chars + 3) // 4)
        return {
            "est_tokens": est_tok,
            "full_chars": full_chars,
            "chunk_count": int(row["chunk_count"] or 0),
            "doc_count": int(row["doc_count"] or 0),
        }

    def get_folder_full_docs(self, chat_id: str, doc_ids: Sequence[str]) -> Tuple[List[Dict[str, str]], int]:
        """Hydrate full ordered text for all `doc_ids` belonging to a preloaded mounted folder."""
        ids = [str(d) for d in doc_ids if d]
        if not ids:
            return [], 0
        conn = self._get_conn()
        ph = ",".join("?" for _ in ids)
        rows = conn.execute(
            f"""
            SELECT * FROM corpus_chunks
            WHERE chat_id = ? AND corpus_doc_id IN ({ph})
            ORDER BY filename ASC, chunk_idx ASC
            """,
            [str(chat_id), *ids],
        ).fetchall()
        hydrated = self._hydrate_corpus_chunks([dict(r) for r in rows])
        by_doc: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        total_tokens = 0
        for ch in hydrated:
            did = str(ch.get("corpus_doc_id") or "")
            if did not in by_doc:
                by_doc[did] = {"doc_id": did, "filename": str(ch.get("filename") or ""), "parts": []}
                order.append(did)
            by_doc[did]["parts"].append(str(ch.get("text") or ""))
            total_tokens += int(ch.get("est_tokens") or 0)
        docs_out: List[Dict[str, str]] = []
        for did in order:
            entry = by_doc[did]
            joined = "".join(entry["parts"])
            docs_out.append({"doc_id": did, "filename": entry["filename"], "text": joined})
        if total_tokens <= 0 and docs_out:
            total_tokens = max(1, (sum(len(d["text"]) for d in docs_out) + 3) // 4)
        return docs_out, total_tokens

    # ------------------------------------------------------------------
    # Prompt Templates CRUD (Tier 1.4)
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_prompt_slug(raw_slug: str) -> str:
        s = re.sub(r"[^a-z0-9_-]+", "-", str(raw_slug or "").strip().lower().lstrip("/")).strip("-_")
        if not s:
            raise ValueError("Prompt slug must contain letters or digits")
        return s[:64]

    @staticmethod
    def _iso_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def list_prompt_templates(self) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT id, slug, title, body, created_at, updated_at FROM prompt_templates ORDER BY slug ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_prompt_template(self, template_id_or_slug: str) -> Optional[Dict[str, Any]]:
        key = str(template_id_or_slug or "").strip()
        if not key:
            return None
        conn = self._get_conn()
        row = conn.execute(
            "SELECT id, slug, title, body, created_at, updated_at FROM prompt_templates WHERE id = ? OR LOWER(slug) = LOWER(?) LIMIT 1",
            (key, key.lstrip("/")),
        ).fetchone()
        return _row_to_dict(row)

    def create_prompt_template(self, *, slug: str, title: str, body: str) -> Dict[str, Any]:
        norm_slug = self._normalize_prompt_slug(slug)
        clean_title = str(title or "").strip()[:120]
        if not clean_title:
            raise ValueError("Prompt title cannot be empty")
        clean_body = str(body or "")
        if not clean_body.strip():
            raise ValueError("Prompt body cannot be empty")
        tpl_id = uuid.uuid4().hex
        now_iso = self._iso_now()
        with self._write_lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO prompt_templates (id, slug, title, body, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (tpl_id, norm_slug, clean_title, clean_body, now_iso, now_iso),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Prompt slug '{norm_slug}' already exists") from exc
            row = conn.execute(
                "SELECT id, slug, title, body, created_at, updated_at FROM prompt_templates WHERE id = ?",
                (tpl_id,),
            ).fetchone()
        out = _row_to_dict(row)
        assert out is not None
        return out

    def update_prompt_template(self, template_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {"slug", "title", "body"}
        updates: List[str] = []
        params: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "slug":
                updates.append("slug = ?")
                params.append(self._normalize_prompt_slug(str(v or "")))
            elif k == "title":
                clean = str(v or "").strip()[:120]
                if not clean:
                    raise ValueError("Prompt title cannot be empty")
                updates.append("title = ?")
                params.append(clean)
            elif k == "body":
                clean_b = str(v if v is not None else "")
                if not clean_b.strip():
                    raise ValueError("Prompt body cannot be empty")
                updates.append("body = ?")
                params.append(clean_b)
        with self._write_lock:
            conn = self._get_conn()
            if conn.execute("SELECT id FROM prompt_templates WHERE id = ?", (str(template_id),)).fetchone() is None:
                return None
            if updates:
                updates.append("updated_at = ?")
                params.append(self._iso_now())
                params.append(str(template_id))
                try:
                    conn.execute(f"UPDATE prompt_templates SET {', '.join(updates)} WHERE id = ?", params)
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Prompt slug already exists") from exc
            row = conn.execute(
                "SELECT id, slug, title, body, created_at, updated_at FROM prompt_templates WHERE id = ?",
                (str(template_id),),
            ).fetchone()
        return _row_to_dict(row)

    def delete_prompt_template(self, template_id: str) -> bool:
        with self._write_lock:
            conn = self._get_conn()
            cur = conn.execute("DELETE FROM prompt_templates WHERE id = ?", (str(template_id),))
            return cur.rowcount > 0
