"""Persistent sequential Job Queue & background JobRunner for MegaSlot Studio.

Single path to engine: JobRunner ONLY invokes the handler-free `start_turn_fn`
callback (StudioState.start_turn). Zero polling of the engine when the queue is
empty or paused. Restart-safe: stale `running` jobs become `interrupted` so
prompts are never silently sent twice.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from .db import StudioDB

JOB_QUEUE_SETTING_KEY = "job_queue"
VALID_JOB_KINDS = frozenset({"prompt", "continue", "ab_arm"})
VALID_JOB_STATES = frozenset(
    {"queued", "running", "done", "incomplete", "failed", "cancelled", "interrupted", "blocked"}
)
VALID_PRIORITIES = frozenset({"background", "normal"})
_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")

DEFAULT_QUEUE_SETTINGS: Dict[str, Any] = {
    "paused": False,
    "window_start": "",
    "window_end": "",
    "rev": 0,
}


class JobQueueError(Exception):
    """Base error for job queue operations."""


class JobNotFoundError(JobQueueError):
    """Raised when a job or chat does not exist (HTTP 404)."""


class JobStateError(JobQueueError):
    """Raised when a job transition is invalid for its current state (HTTP 409)."""


class JobRevConflictError(JobQueueError):
    """Raised when reorder rev is stale (HTTP 409)."""


class JobValidationError(JobQueueError):
    """Raised on invalid queue parameters (HTTP 400)."""


def _parse_hhmm(raw: str) -> Optional[int]:
    s = str(raw or "").strip()
    if not s:
        return None
    m = _HHMM_RE.match(s)
    if not m:
        raise JobValidationError(f"Invalid HH:MM time value: {raw!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def is_in_time_window(now_dt: _dt.datetime, window_start: str, window_end: str) -> bool:
    """Return True if local wall-clock time `now_dt` falls within [window_start, window_end).

    Supports empty window (always open), same-day range (09:00-17:00), and
    overnight wrap (22:00-07:00). Uses wall-clock hours/minutes so DST changes
    always compare against the local schedule cleanly.
    """
    ws = str(window_start or "").strip()
    we = str(window_end or "").strip()
    if not ws and not we:
        return True
    if not ws or not we:
        return True
    start_min = _parse_hhmm(ws)
    end_min = _parse_hhmm(we)
    if start_min is None or end_min is None or start_min == end_min:
        return True
    cur_min = now_dt.hour * 60 + now_dt.minute
    if start_min < end_min:
        return start_min <= cur_min < end_min
    # Overnight window wrapping past midnight (e.g. 22:00 -> 07:00)
    return cur_min >= start_min or cur_min < end_min


def get_queue_settings(db: StudioDB) -> Dict[str, Any]:
    raw = db.get_setting(JOB_QUEUE_SETTING_KEY, "")
    if not raw:
        return dict(DEFAULT_QUEUE_SETTINGS)
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return dict(DEFAULT_QUEUE_SETTINGS)
    except json.JSONDecodeError:
        return dict(DEFAULT_QUEUE_SETTINGS)
    return {
        "paused": bool(obj.get("paused", False)),
        "window_start": str(obj.get("window_start") or "").strip(),
        "window_end": str(obj.get("window_end") or "").strip(),
        "rev": max(0, int(obj.get("rev") or 0)),
    }


def _save_queue_settings_locked(conn: Any, settings: Dict[str, Any], now: float) -> Dict[str, Any]:
    payload = {
        "paused": bool(settings.get("paused", False)),
        "window_start": str(settings.get("window_start") or "").strip(),
        "window_end": str(settings.get("window_end") or "").strip(),
        "rev": max(0, int(settings.get("rev") or 0)),
    }
    conn.execute(
        "INSERT INTO studio_settings(key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (JOB_QUEUE_SETTING_KEY, json.dumps(payload, ensure_ascii=False), now),
    )
    return payload


def update_queue_settings(
    db: StudioDB,
    *,
    paused: Optional[bool] = None,
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
) -> Dict[str, Any]:
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        cur = get_queue_settings(db)
        if paused is not None:
            cur["paused"] = bool(paused)
        new_ws = str(window_start).strip() if window_start is not None else cur["window_start"]
        new_we = str(window_end).strip() if window_end is not None else cur["window_end"]
        if new_ws:
            _parse_hhmm(new_ws)
        if new_we:
            _parse_hhmm(new_we)
        if bool(new_ws) != bool(new_we):
            raise JobValidationError("Both window_start and window_end must be set (or both empty)")
        cur["window_start"] = new_ws
        cur["window_end"] = new_we
        cur["rev"] = int(cur["rev"]) + 1
        return _save_queue_settings_locked(conn, cur, now)


def _deserialize_job(row: Any, chat_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    d = dict(row)
    try:
        spec = json.loads(str(d.get("spec_json") or "{}"))
        if not isinstance(spec, dict):
            spec = {}
    except json.JSONDecodeError:
        spec = {}
    try:
        open_items = json.loads(str(d.get("open_items_json") or "[]"))
        if not isinstance(open_items, list):
            open_items = []
    except json.JSONDecodeError:
        open_items = []
    d["spec"] = spec
    d["open_items"] = open_items
    d["position"] = int(d.get("position") or 0)
    d["attempts"] = int(d.get("attempts") or 0)
    d["auto_continue_left"] = int(d.get("auto_continue_left") or 0)
    if chat_meta is not None:
        d["chat_title"] = str(chat_meta.get("title") or "New Chat")
        # Warn when this job will newly latch web tools (prefix cache cold start!).
        job_web = str(spec.get("web_mode") or "").strip().lower()
        chat_web_ever = bool(chat_meta.get("web_tools_ever_enabled"))
        d["cold_warning"] = bool(job_web and job_web != "off" and not chat_web_ever)
    else:
        d["chat_title"] = ""
        d["cold_warning"] = False
    return d


def list_jobs(db: StudioDB) -> Dict[str, Any]:
    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT j.*, c.title AS _chat_title, c.web_tools_ever_enabled AS _chat_web_ever
        FROM turn_jobs j
        LEFT JOIN chats c ON c.id = j.chat_id
        ORDER BY
            CASE j.state
                WHEN 'running' THEN 0
                WHEN 'queued' THEN 1
                WHEN 'interrupted' THEN 2
                WHEN 'incomplete' THEN 3
                WHEN 'blocked' THEN 4
                WHEN 'failed' THEN 5
                WHEN 'done' THEN 6
                ELSE 7
            END ASC,
            j.position ASC,
            j.created_at ASC
        """
    ).fetchall()
    jobs: List[Dict[str, Any]] = []
    for r in rows:
        meta = {"title": r["_chat_title"], "web_tools_ever_enabled": r["_chat_web_ever"]}
        jd = _deserialize_job(r, meta)
        jd.pop("_chat_title", None)
        jd.pop("_chat_web_ever", None)
        jobs.append(jd)
    settings = get_queue_settings(db)
    return {"jobs": jobs, "settings": settings, "rev": int(settings["rev"])}


def get_job(db: StudioDB, job_id: str) -> Optional[Dict[str, Any]]:
    conn = db._get_conn()
    row = conn.execute(
        """
        SELECT j.*, c.title AS _chat_title, c.web_tools_ever_enabled AS _chat_web_ever
        FROM turn_jobs j
        LEFT JOIN chats c ON c.id = j.chat_id
        WHERE j.id = ?
        """,
        (str(job_id),),
    ).fetchone()
    if row is None:
        return None
    meta = {"title": row["_chat_title"], "web_tools_ever_enabled": row["_chat_web_ever"]}
    jd = _deserialize_job(row, meta)
    jd.pop("_chat_title", None)
    jd.pop("_chat_web_ever", None)
    return jd


def _normalize_job_spec(spec: Dict[str, Any], *, allow_internal: bool = False) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise JobValidationError("Job spec must be an object")
    content = str(spec.get("content") or "")
    att_ids = spec.get("attachment_ids") or []
    if not isinstance(att_ids, list):
        raise JobValidationError("attachment_ids must be a list")
    clean_atts = [str(a) for a in att_ids if a]
    if not content.strip() and not clean_atts:
        raise JobValidationError("Job content cannot be empty")
    out: Dict[str, Any] = {
        "content": content,
        "attachment_ids": clean_atts,
    }
    if "effort" in spec and spec["effort"] is not None:
        eff = str(spec["effort"]).strip().lower()
        if eff not in ("none", "low", "high", "max", "persist"):
            raise JobValidationError(f"Invalid effort: {spec['effort']!r}")
        out["effort"] = eff
    if "temperature" in spec and spec["temperature"] is not None:
        try:
            temp = float(spec["temperature"])
        except (TypeError, ValueError) as exc:
            raise JobValidationError("temperature must be numeric") from exc
        if not (0.0 <= temp <= 2.0):
            raise JobValidationError("temperature must be between 0.0 and 2.0")
        out["temperature"] = temp
    if "max_runtime_s" in spec and spec["max_runtime_s"] is not None:
        try:
            mrt = float(spec["max_runtime_s"])
        except (TypeError, ValueError) as exc:
            raise JobValidationError("max_runtime_s must be numeric") from exc
        if not (0.0 <= mrt <= 86400.0):
            raise JobValidationError("max_runtime_s must be between 0 and 86400")
        out["max_runtime_s"] = mrt
    if "web_mode" in spec and spec["web_mode"] is not None:
        wm = str(spec["web_mode"]).strip().lower()
        if wm not in ("off", "auto", "tinyfish", "ddg"):
            raise JobValidationError(f"Invalid web_mode: {spec['web_mode']!r}")
        out["web_mode"] = wm
    prio = str(spec.get("priority") or "background").strip().lower()
    if prio not in VALID_PRIORITIES:
        prio = "background"
    out["priority"] = prio
    if allow_internal:
        for key in ("frozen_memory_tail", "suppress_auto_memory"):
            if key in spec:
                out[key] = spec[key]
    return out


def enqueue_job(
    db: StudioDB,
    chat_id: str,
    spec: Dict[str, Any],
    *,
    kind: str = "prompt",
    auto_continue_limit: int = 0,
    not_before: Optional[float] = None,
    allow_internal: bool = False,
) -> Dict[str, Any]:
    if kind not in VALID_JOB_KINDS:
        raise JobValidationError(f"Invalid job kind: {kind!r}")
    clean_spec = _normalize_job_spec(spec, allow_internal=allow_internal)
    auto_cont = max(0, min(3, int(auto_continue_limit or 0)))
    job_id = uuid.uuid4().hex
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        chat_row = conn.execute("SELECT id FROM chats WHERE id = ?", (str(chat_id),)).fetchone()
        if chat_row is None:
            raise JobNotFoundError("Chat not found")
        conn.execute("BEGIN IMMEDIATE")
        try:
            pos_row = conn.execute(
                "SELECT COALESCE(MAX(position), 0) AS mp FROM turn_jobs WHERE state IN ('queued', 'running')"
            ).fetchone()
            next_pos = (int(pos_row["mp"]) if pos_row else 0) + 1
            conn.execute(
                """
                INSERT INTO turn_jobs (
                    id, chat_id, position, kind, state, spec_json,
                    not_before, attempts, auto_continue_left, created_at
                ) VALUES (?, ?, ?, ?, 'queued', ?, ?, 0, ?, ?)
                """,
                (
                    job_id,
                    str(chat_id),
                    next_pos,
                    kind,
                    json.dumps(clean_spec, ensure_ascii=False),
                    float(not_before) if not_before is not None else None,
                    auto_cont,
                    now,
                ),
            )
            cur_settings = get_queue_settings(db)
            cur_settings["rev"] = int(cur_settings["rev"]) + 1
            _save_queue_settings_locked(conn, cur_settings, now)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    job = get_job(db, job_id)
    assert job is not None
    return job


def patch_job(db: StudioDB, job_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT * FROM turn_jobs WHERE id = ?", (str(job_id),)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise JobNotFoundError("Job not found")
            if str(row["state"]) != "queued":
                conn.execute("ROLLBACK")
                raise JobStateError(f"Only queued jobs can be edited (state={row['state']})")
            cur_spec = json.loads(str(row["spec_json"] or "{}"))
            merged = dict(cur_spec)
            for k in ("content", "attachment_ids", "effort", "temperature", "max_runtime_s", "web_mode", "priority"):
                if k in updates:
                    merged[k] = updates[k]
            clean_spec = _normalize_job_spec(merged, allow_internal=False)
            auto_cont = int(row["auto_continue_left"] or 0)
            if "auto_continue_limit" in updates and updates["auto_continue_limit"] is not None:
                auto_cont = max(0, min(3, int(updates["auto_continue_limit"])))
            not_before = row["not_before"]
            if "not_before" in updates:
                not_before = float(updates["not_before"]) if updates["not_before"] is not None else None
            conn.execute(
                "UPDATE turn_jobs SET spec_json = ?, auto_continue_left = ?, not_before = ? WHERE id = ?",
                (json.dumps(clean_spec, ensure_ascii=False), auto_cont, not_before, str(job_id)),
            )
            cur_settings = get_queue_settings(db)
            cur_settings["rev"] = int(cur_settings["rev"]) + 1
            _save_queue_settings_locked(conn, cur_settings, now)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    job = get_job(db, job_id)
    assert job is not None
    return job


def reorder_jobs(db: StudioDB, ordered_ids: List[str], expected_rev: int) -> Dict[str, Any]:
    now = time.time()
    clean_ids = [str(x) for x in (ordered_ids or []) if x]
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            cur_settings = get_queue_settings(db)
            if int(expected_rev) != int(cur_settings["rev"]):
                conn.execute("ROLLBACK")
                raise JobRevConflictError(
                    f"Queue revision conflict: expected {expected_rev}, current {cur_settings['rev']}"
                )
            for idx, jid in enumerate(clean_ids, start=1):
                conn.execute(
                    "UPDATE turn_jobs SET position = ? WHERE id = ? AND state = 'queued'",
                    (idx, jid),
                )
            cur_settings["rev"] = int(cur_settings["rev"]) + 1
            _save_queue_settings_locked(conn, cur_settings, now)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return list_jobs(db)


def cancel_job(
    db: StudioDB,
    job_id: str,
    *,
    stop_turn_fn: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    now = time.time()
    chat_to_stop = ""
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT * FROM turn_jobs WHERE id = ?", (str(job_id),)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise JobNotFoundError("Job not found")
            st_cur = str(row["state"])
            if st_cur in ("done", "cancelled"):
                conn.execute("ROLLBACK")
                raise JobStateError(f"Job already {st_cur}")
            if st_cur == "running":
                chat_to_stop = str(row["chat_id"])
            conn.execute(
                "UPDATE turn_jobs SET state = 'cancelled', finished_at = ? WHERE id = ?",
                (now, str(job_id)),
            )
            cur_settings = get_queue_settings(db)
            cur_settings["rev"] = int(cur_settings["rev"]) + 1
            _save_queue_settings_locked(conn, cur_settings, now)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    if chat_to_stop and stop_turn_fn is not None:
        try:
            stop_turn_fn(chat_to_stop)
        except Exception:
            pass
    job = get_job(db, job_id)
    assert job is not None
    return job


def retry_job(db: StudioDB, job_id: str) -> Dict[str, Any]:
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT * FROM turn_jobs WHERE id = ?", (str(job_id),)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise JobNotFoundError("Job not found")
            st_cur = str(row["state"])
            if st_cur not in ("failed", "cancelled", "blocked", "interrupted"):
                conn.execute("ROLLBACK")
                raise JobStateError(f"Cannot retry job in state={st_cur}")
            conn.execute(
                """
                UPDATE turn_jobs
                SET state = 'queued', not_before = NULL, turn_id = NULL,
                    user_message_id = NULL, result_message_id = NULL, result_status = '',
                    open_items_json = '[]', error = '', started_at = NULL, finished_at = NULL
                WHERE id = ?
                """,
                (str(job_id),),
            )
            cur_settings = get_queue_settings(db)
            cur_settings["rev"] = int(cur_settings["rev"]) + 1
            _save_queue_settings_locked(conn, cur_settings, now)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    job = get_job(db, job_id)
    assert job is not None
    return job


def continue_job(db: StudioDB, job_id: str, *, dismiss: bool = False) -> Dict[str, Any]:
    """Continue an incomplete/interrupted job safely without duplicating the initial prompt."""
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT * FROM turn_jobs WHERE id = ?", (str(job_id),)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise JobNotFoundError("Job not found")
            st_cur = str(row["state"])
            if st_cur not in ("incomplete", "interrupted"):
                conn.execute("ROLLBACK")
                raise JobStateError(f"Cannot continue job in state={st_cur}")
            if dismiss:
                conn.execute(
                    "UPDATE turn_jobs SET state = 'cancelled', finished_at = ? WHERE id = ?",
                    (now, str(job_id)),
                )
                cur_settings = get_queue_settings(db)
                cur_settings["rev"] = int(cur_settings["rev"]) + 1
                _save_queue_settings_locked(conn, cur_settings, now)
                conn.execute("COMMIT")
                out = get_job(db, job_id)
                assert out is not None
                return out

            try:
                open_items = json.loads(str(row["open_items_json"] or "[]"))
                if not isinstance(open_items, list):
                    open_items = []
            except json.JSONDecodeError:
                open_items = []

            user_msg_saved = bool(row["user_message_id"])
            if user_msg_saved:
                # Original prompt is already in DB -> NEVER resend it! Enqueue a continuation.
                items_txt = "\n".join(f"- {it}" for it in open_items[:12])
                cont_prompt = (
                    "Bitte führe die unterbrochene bzw. unvollständige Aufgabe ab dem aktuellen Stand fort."
                    + (f"\nOffene Punkte:\n{items_txt}" if items_txt else "")
                )
                try:
                    prev_spec = json.loads(str(row["spec_json"] or "{}"))
                except json.JSONDecodeError:
                    prev_spec = {}
                new_spec = {
                    "content": cont_prompt,
                    "attachment_ids": [],
                    "effort": prev_spec.get("effort") or "persist",
                    "priority": prev_spec.get("priority") or "background",
                }
                if prev_spec.get("max_runtime_s"):
                    new_spec["max_runtime_s"] = prev_spec["max_runtime_s"]
                pos_row = conn.execute(
                    "SELECT COALESCE(MAX(position), 0) AS mp FROM turn_jobs WHERE state IN ('queued', 'running')"
                ).fetchone()
                next_pos = (int(pos_row["mp"]) if pos_row else 0) + 1
                new_id = uuid.uuid4().hex
                conn.execute(
                    """
                    INSERT INTO turn_jobs (
                        id, chat_id, position, kind, state, spec_json,
                        attempts, auto_continue_left, created_at
                    ) VALUES (?, ?, ?, 'continue', 'queued', ?, 0, ?, ?)
                    """,
                    (
                        new_id,
                        str(row["chat_id"]),
                        next_pos,
                        json.dumps(new_spec, ensure_ascii=False),
                        max(0, int(row["auto_continue_left"] or 0)),
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE turn_jobs SET state = 'done', result_status = 'continued', finished_at = ? WHERE id = ?",
                    (now, str(job_id)),
                )
                target_id = new_id
            else:
                # Crash happened BEFORE user message was persisted -> safe to re-queue original job.
                conn.execute(
                    """
                    UPDATE turn_jobs
                    SET state = 'queued', not_before = NULL, turn_id = NULL, error = '',
                        started_at = NULL, finished_at = NULL
                    WHERE id = ?
                    """,
                    (str(job_id),),
                )
                target_id = str(job_id)

            cur_settings = get_queue_settings(db)
            cur_settings["rev"] = int(cur_settings["rev"]) + 1
            _save_queue_settings_locked(conn, cur_settings, now)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    job = get_job(db, target_id)
    assert job is not None
    return job


class JobRunner:
    """Single-thread sequential queue worker riding on StudioState.start_turn."""

    def __init__(
        self,
        *,
        db: StudioDB,
        start_turn_fn: Callable[..., Tuple[Any, int, Optional[Dict[str, Any]]]],
        has_any_active_turn_fn: Callable[[], bool],
        is_compacting_fn: Callable[[], bool],
        is_engine_ready_fn: Callable[[], Tuple[bool, bool]],
        clock_fn: Optional[Callable[[], _dt.datetime]] = None,
        poll_interval_s: float = 0.25,
        backoff_base_s: float = 2.0,
    ) -> None:
        self.db = db
        self._start_turn_fn = start_turn_fn
        self._has_any_active_turn_fn = has_any_active_turn_fn
        self._is_compacting_fn = is_compacting_fn
        self._is_engine_ready_fn = is_engine_ready_fn
        self._clock_fn = clock_fn or (lambda: _dt.datetime.now())
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.backoff_base_s = max(0.1, float(backoff_base_s))
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def recover_interrupted(self) -> int:
        """Mark any leftover `running` jobs from a previous process as `interrupted`."""
        now = time.time()
        with self.db.write_operation_lock():
            conn = self.db._get_conn()
            cur = conn.execute(
                """
                UPDATE turn_jobs
                SET state = 'interrupted',
                    error = CASE WHEN error = '' THEN 'studio_restarted' ELSE error END,
                    finished_at = ?
                WHERE state = 'running'
                """,
                (now,),
            )
            return int(cur.rowcount or 0)

    def start(self) -> None:
        self.recover_interrupted()
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                name="megaslot-job-runner",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            th = self._thread
        if th is not None:
            th.join(timeout=timeout)

    def wake(self) -> None:
        self._wake_event.set()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.tick_once()
            except Exception:
                pass
            self._wake_event.wait(timeout=self.poll_interval_s)
            self._wake_event.clear()

    def tick_once(self) -> bool:
        """Attempt to start at most one due queued job. Returns True if a job was dispatched."""
        settings = get_queue_settings(self.db)
        if settings.get("paused"):
            return False

        now_dt = self._clock_fn()
        if not is_in_time_window(now_dt, settings.get("window_start", ""), settings.get("window_end", "")):
            return False

        now_ts = time.time()
        conn = self.db._get_conn()
        # Fast exit: ZERO engine calls if there are no due queued jobs!
        due_row = conn.execute(
            """
            SELECT * FROM turn_jobs
            WHERE state = 'queued' AND (not_before IS NULL OR not_before <= ?)
            ORDER BY position ASC, created_at ASC
            LIMIT 1
            """,
            (now_ts,),
        ).fetchone()
        if due_row is None:
            return False

        # Sequential gate: wait for any active turn or compaction.
        if self._has_any_active_turn_fn() or self._is_compacting_fn():
            return False

        # Only check engine now that a job is actually due and Studio is idle.
        online, busy = self._is_engine_ready_fn()
        if not online:
            attempts = int(due_row["attempts"] or 0) + 1
            delay = min(300.0, self.backoff_base_s * (2 ** min(attempts - 1, 6)))
            with self.db.write_operation_lock():
                c2 = self.db._get_conn()
                c2.execute(
                    "UPDATE turn_jobs SET attempts = ?, not_before = ?, error = 'engine_offline' WHERE id = ? AND state = 'queued'",
                    (attempts, now_ts + delay, str(due_row["id"])),
                )
            return False
        if busy:
            return False

        job_id = str(due_row["id"])
        chat_id = str(due_row["chat_id"])
        attempts = int(due_row["attempts"] or 0) + 1

        # Atomically claim running slot (partial unique index enforces max 1 running job).
        with self.db.write_operation_lock():
            c3 = self.db._get_conn()
            c3.execute("BEGIN IMMEDIATE")
            try:
                cur = c3.execute(
                    """
                    UPDATE turn_jobs
                    SET state = 'running', attempts = ?, started_at = ?, error = ''
                    WHERE id = ? AND state = 'queued'
                    """,
                    (attempts, now_ts, job_id),
                )
                if cur.rowcount != 1:
                    c3.execute("ROLLBACK")
                    return False
                c3.execute("COMMIT")
            except Exception:
                if c3.in_transaction:
                    c3.execute("ROLLBACK")
                return False

        try:
            spec = json.loads(str(due_row["spec_json"] or "{}"))
            if not isinstance(spec, dict):
                spec = {}
        except json.JSONDecodeError:
            spec = {}
        spec["priority"] = str(spec.get("priority") or "background")

        def _on_finished(outcome: Dict[str, Any]) -> None:
            self._handle_job_finished(job_id, chat_id, outcome)

        turn, status_code, err_payload = self._start_turn_fn(
            chat_id,
            spec,
            source="queue",
            job_id=job_id,
            on_finished=_on_finished,
        )
        if turn is None:
            err_text = str((err_payload or {}).get("error") or f"start_turn failed ({status_code})")
            with self.db.write_operation_lock():
                c4 = self.db._get_conn()
                row_check = c4.execute(
                    "SELECT state, user_message_id FROM turn_jobs WHERE id = ?",
                    (job_id,),
                ).fetchone()
                if row_check is None or str(row_check["state"]) != "running":
                    return False
                user_saved = bool(row_check["user_message_id"])
                if status_code in (502, 503, 0) and not user_saved:
                    delay = min(300.0, self.backoff_base_s * (2 ** min(attempts - 1, 6)))
                    c4.execute(
                        "UPDATE turn_jobs SET state = 'queued', not_before = ?, error = ?, started_at = NULL WHERE id = ?",
                        (time.time() + delay, err_text, job_id),
                    )
                elif status_code == 409 and not user_saved:
                    c4.execute(
                        "UPDATE turn_jobs SET state = 'queued', not_before = ?, error = 'busy_retry', started_at = NULL WHERE id = ?",
                        (time.time() + 0.5, job_id),
                    )
                else:
                    self._mark_failed_and_block_followers_locked(c4, job_id, chat_id, err_text)
            return False

        with self.db.write_operation_lock():
            c5 = self.db._get_conn()
            c5.execute(
                "UPDATE turn_jobs SET turn_id = ? WHERE id = ?",
                (str(getattr(turn, "turn_id", "") or ""), job_id),
            )
        return True

    def _mark_failed_and_block_followers_locked(
        self, conn: Any, job_id: str, chat_id: str, error_text: str
    ) -> None:
        now_f = time.time()
        conn.execute(
            """
            UPDATE turn_jobs
            SET state = 'failed', error = ?, finished_at = ?
            WHERE id = ? AND state = 'running'
            """,
            (str(error_text)[:500], now_f, job_id),
        )
        # Chain-failure isolation: block subsequent queued jobs ONLY in the same chat!
        conn.execute(
            """
            UPDATE turn_jobs
            SET state = 'blocked', error = ?, finished_at = ?
            WHERE chat_id = ? AND state = 'queued'
            """,
            (f"blocked_by_previous_failure:{job_id}", now_f, chat_id),
        )

    def _handle_job_finished(
        self, job_id: str, chat_id: str, outcome: Dict[str, Any]
    ) -> None:
        now_f = time.time()
        err_msg = str(outcome.get("error") or "").strip()
        persist_status = str(outcome.get("persist_status") or "").strip().lower()
        open_items = outcome.get("open_items")
        if not isinstance(open_items, list):
            open_items = []
        clean_items = [str(x) for x in open_items if x]
        approval_urls = outcome.get("requires_approval_urls") or []
        if approval_urls:
            for u in approval_urls:
                note = f"Approval required (denied unattended): {u}"
                if note not in clean_items:
                    clean_items.append(note)
        result_msg_id = str(outcome.get("message_id") or "") or None
        cancelled_by_user = bool(outcome.get("cancelled", False))

        with self.db.write_operation_lock():
            conn = self.db._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute("SELECT * FROM turn_jobs WHERE id = ?", (job_id,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return
                if str(row["state"]) == "cancelled" or cancelled_by_user:
                    conn.execute(
                        "UPDATE turn_jobs SET state = 'cancelled', result_message_id = ?, finished_at = ? WHERE id = ?",
                        (result_msg_id, now_f, job_id),
                    )
                    conn.execute("COMMIT")
                elif err_msg:
                    self._mark_failed_and_block_followers_locked(conn, job_id, chat_id, err_msg)
                    conn.execute(
                        "UPDATE turn_jobs SET result_message_id = ?, open_items_json = ? WHERE id = ?",
                        (result_msg_id, json.dumps(clean_items, ensure_ascii=False), job_id),
                    )
                    conn.execute("COMMIT")
                elif persist_status == "incomplete":
                    auto_left = int(row["auto_continue_left"] or 0)
                    conn.execute(
                        """
                        UPDATE turn_jobs
                        SET state = 'incomplete', result_message_id = ?, result_status = 'incomplete',
                            open_items_json = ?, auto_continue_left = ?, finished_at = ?
                        WHERE id = ?
                        """,
                        (
                            result_msg_id,
                            json.dumps(clean_items, ensure_ascii=False),
                            max(0, auto_left - 1) if auto_left > 0 else 0,
                            now_f,
                            job_id,
                        ),
                    )
                    if auto_left > 0:
                        items_txt = "\n".join(f"- {it}" for it in clean_items[:12])
                        cont_prompt = (
                            "Bitte fahre mit den offenen Punkten fort."
                            + (f"\nOffene Punkte:\n{items_txt}" if items_txt else "")
                        )
                        try:
                            prev_spec = json.loads(str(row["spec_json"] or "{}"))
                        except json.JSONDecodeError:
                            prev_spec = {}
                        c_spec = {
                            "content": cont_prompt,
                            "attachment_ids": [],
                            "effort": prev_spec.get("effort") or "persist",
                            "priority": prev_spec.get("priority") or "background",
                        }
                        if prev_spec.get("max_runtime_s"):
                            c_spec["max_runtime_s"] = prev_spec["max_runtime_s"]
                        pos_row = conn.execute(
                            "SELECT COALESCE(MAX(position), 0) AS mp FROM turn_jobs WHERE state IN ('queued', 'running')"
                        ).fetchone()
                        next_pos = (int(pos_row["mp"]) if pos_row else 0) + 1
                        conn.execute(
                            """
                            INSERT INTO turn_jobs (
                                id, chat_id, position, kind, state, spec_json,
                                attempts, auto_continue_left, created_at
                            ) VALUES (?, ?, ?, 'continue', 'queued', ?, 0, ?, ?)
                            """,
                            (
                                uuid.uuid4().hex,
                                chat_id,
                                next_pos,
                                json.dumps(c_spec, ensure_ascii=False),
                                auto_left - 1,
                                now_f,
                            ),
                        )
                    conn.execute("COMMIT")
                else:
                    conn.execute(
                        """
                        UPDATE turn_jobs
                        SET state = 'done', result_message_id = ?, result_status = ?,
                            open_items_json = ?, finished_at = ?
                        WHERE id = ?
                        """,
                        (
                            result_msg_id,
                            persist_status or "completed",
                            json.dumps(clean_items, ensure_ascii=False),
                            now_f,
                            job_id,
                        ),
                    )
                    conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        self.wake()
