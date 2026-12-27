#!/usr/bin/env python3
"""Offline 0%-GPU tests for Tier 2A: Artifacts sidepanel & sequential Job Queue."""

from __future__ import annotations

import datetime as _dt
import http.client
import http.server
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MEGASLOT_STUDIO_QUIET", "1")

from studio.artifacts import sanitize_filename
from studio.db import StudioDB
from studio.memory_bank import TAINT_WEB
from studio.jobs import JobRunner, enqueue_job, get_job, is_in_time_window, list_jobs, continue_job
from studio.mcp_hub import McpHub
from studio.megaslot_studio import create_server


class _NullTitler:
    def stop(self, timeout: float = 2.0) -> None:
        return None

    def has_attempted(self, chat_id: str) -> bool:
        return False

    def schedule_once_per_session(self, chat_id: str) -> bool:
        return False

    def schedule(self, chat_id: str) -> bool:
        return False

    def cancel(self, chat_id: str) -> None:
        return None

    def last_title_event(self) -> Optional[Dict[str, Any]]:
        return None


class _UnverifiedSandbox:
    def verify_sandbox_isolation(self, *, force: bool = False) -> Tuple[bool, Dict[str, Any]]:
        return False, {"verified": False, "error": "offline test sandbox"}

    def execute(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise AssertionError("run_python must not execute in offline tests")


class _MockQueueEngine:
    """CPU-only OpenAI SSE mock recording payloads, headers, concurrency, and poll counts."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.req_headers: List[Dict[str, str]] = []
        self.live_polls = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        self.replies: List[str] = []
        self.default_reply = "OK"
        self.delay_s = 0.05
        self.fail_next_status = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def _write_json(self, status: int, data: Dict[str, Any]) -> None:
                body = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

            def do_GET(self) -> None:  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                if path in ("/api/live-session", "/api/ui-snapshot"):
                    with outer._lock:
                        outer.live_polls += 1
                        busy = outer.in_flight > 0
                    if path == "/api/live-session":
                        self._write_json(
                            200,
                            {
                                "latest_seq": 1,
                                "max_context": 262144,
                                "active": busy,
                                "queued": [],
                                "current": {"seq": 1, "active": busy, "client": "megaslot-studio", "phase": "idle"},
                            },
                        )
                    else:
                        self._write_json(
                            200,
                            {
                                "health": {"status": "ok", "model_id": "mock"},
                                "stats": {
                                    "model_id": "mock",
                                    "backend": "cpu",
                                    "busy": busy,
                                    "vram": {"used_mib": 0, "total_mib": 0},
                                    "context": {"seq_len": 0, "max_context": 262144},
                                    "active": {"phase": "idle", "req_id": 1, "live_decode_tps": 0},
                                },
                                "active_turn_seq": 1,
                            },
                        )
                    return
                if path == "/health":
                    self._write_json(200, {"status": "ok", "model_id": "mock"})
                    return
                self._write_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if path == "/api/active/abort":
                    self._write_json(200, {"ok": True})
                    return
                if path != "/v1/chat/completions":
                    self._write_json(404, {"error": "not found"})
                    return

                with outer._lock:
                    if outer.fail_next_status:
                        code = outer.fail_next_status
                        outer.fail_next_status = 0
                        self._write_json(code, {"error": "simulated failure"})
                        return
                    outer.requests.append(payload)
                    outer.req_headers.append({k.lower(): v for k, v in self.headers.items()})
                    outer.in_flight += 1
                    outer.max_in_flight = max(outer.max_in_flight, outer.in_flight)
                    reply = outer.replies.pop(0) if outer.replies else outer.default_reply

                try:
                    if outer.delay_s > 0:
                        time.sleep(outer.delay_s)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in (reply,):
                        evt = {"choices": [{"delta": {"content": chunk}}]}
                        self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    done = {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 64,
                            "completion_tokens": max(1, len(reply) // 4),
                            "prompt_tokens_details": {"cached_tokens": 32},
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(done)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with outer._lock:
                        outer.in_flight -= 1
                self.close_connection = True

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        assert self.port not in (4481, 4482)
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "_MockQueueEngine":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=3.0)


def _req(
    port: int,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, str], bytes]:
    assert port not in (4481, 4482), "Refusing to hit live ports :4481/:4482!"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs: Dict[str, str] = {"Host": f"127.0.0.1:{port}"}
    body: Optional[bytes] = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(body))
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        raw = resp.read()
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _req_json(
    port: int,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, str], Any]:
    status, hdrs, raw = _req(port, method, path, payload)
    text = raw.decode("utf-8", errors="replace")
    return status, hdrs, (json.loads(text) if text else {})


def _wait_until(pred, timeout: float = 6.0, interval: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()


class StudioArtifactsAndJobsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ms_t2a_")
        self.db_path = Path(self.tmp.name) / "studio.db"
        self.engine = _MockQueueEngine().start()
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            engine_url=self.engine.url,
            mcp_hub=McpHub(enabled=False, config_path=Path(self.tmp.name) / "mcp.json"),
            compaction_enabled=False,
            titler=_NullTitler(),
            python_sandbox=_UnverifiedSandbox(),
        )
        self.port = int(self.server.server_address[1])
        assert self.port not in (4481, 4482)
        self._srv_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._srv_thread.start()

    def tearDown(self) -> None:
        _wait_until(lambda: not self.server.studio_state.has_any_active_turn(), timeout=3.0)
        self.server.shutdown()
        self.server.server_close()
        self._srv_thread.join(timeout=3.0)
        try:
            self.server.studio_state.db.close()
        except Exception:
            pass
        self.engine.stop()
        self.tmp.cleanup()

    def _create_chat(self, title: str = "T2A Chat") -> str:
        st, _, data = _req_json(self.port, "POST", "/api/chats", {"title": title})
        self.assertEqual(st, 201, data)
        return str(data["id"])

    def test_legacy_db_migration_adds_tier2a_schema(self) -> None:
        legacy_path = Path(self.tmp.name) / "legacy.db"
        conn = sqlite3.connect(str(legacy_path))
        conn.executescript(
            """
            CREATE TABLE chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                header_effort TEXT NOT NULL DEFAULT 'high',
                current_effort TEXT NOT NULL DEFAULT 'high',
                temperature REAL NOT NULL DEFAULT 0.6,
                system_prompt TEXT NOT NULL DEFAULT '',
                pinned INTEGER NOT NULL DEFAULT 0,
                archived INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                parent_id TEXT,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                reasoning_content TEXT NOT NULL DEFAULT '',
                effort_used TEXT NOT NULL DEFAULT '',
                think_tokens INTEGER NOT NULL DEFAULT 0,
                answer_tokens INTEGER NOT NULL DEFAULT 0,
                think_ms REAL NOT NULL DEFAULT 0,
                decode_tps REAL NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            INSERT INTO chats (id, title, created_at, updated_at) VALUES ('c1', 'Old Chat', 1.0, 1.0);
            """
        )
        conn.commit()
        conn.close()

        db = StudioDB(legacy_path)
        try:
            c2 = db._get_conn()
            chat_cols = {r["name"] for r in c2.execute("PRAGMA table_info(chats)").fetchall()}
            msg_cols = {r["name"] for r in c2.execute("PRAGMA table_info(messages)").fetchall()}
            tables = {
                r["name"]
                for r in c2.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            self.assertIn("artifacts_scanned_seq", chat_cols)
            self.assertIn("job_id", msg_cols)
            self.assertTrue({"artifacts", "artifact_versions", "turn_jobs"}.issubset(tables))
        finally:
            db.close()

    def test_artifact_extraction_versioning_diff_pin_download_and_taint(self) -> None:
        cid = self._create_chat("Artifact Test")

        # Turn 1: named file train.py (v1), >=15-line unnamed code, mermaid diagram, and short unnamed snippet.
        long_block = "\n".join(f"line_{i} = {i}" for i in range(18))
        reply_1 = (
            "Here is your training script:\n\n"
            "```python train.py\nprint('v1')\nval = 1\n```\n\n"
            f"```python\n{long_block}\n```\n\n"
            "```mermaid\ngraph TD;\n  A-->B;\n```\n\n"
            "```python\nx = 1\n```\n"
        )
        self.engine.replies = [reply_1]
        st1, _, _ = _req(self.port, "POST", f"/api/chats/{cid}/messages", {"content": "turn 1"})
        self.assertEqual(st1, 200)

        st_l1, _, l1 = _req_json(self.port, "GET", f"/api/chats/{cid}/artifacts")
        self.assertEqual(st_l1, 200)
        arts1 = l1["artifacts"]
        # train.py + 18-line unnamed + mermaid = 3 (short unnamed 'x = 1' excluded!)
        self.assertEqual(len(arts1), 3, arts1)
        by_name = {a["filename"]: a for a in arts1 if a["filename"]}
        self.assertIn("train.py", by_name)
        train_id = by_name["train.py"]["id"]
        self.assertEqual(by_name["train.py"]["head_version"], 1)
        kinds = {a["kind"] for a in arts1}
        self.assertIn("mermaid", kinds)
        self.assertIn("code", kinds)

        # Turn 2: updated train.py (must become v2 on SAME artifact!) + another unnamed 16-line block (NEW artifact!)
        long_block_2 = "\n".join(f"line_{i} = {i}" for i in range(18))  # identical content, unnamed -> still separate!
        reply_2 = (
            "```python title=\"../evil/train.py\"\nprint('v2')\nval = 2\nextra = 3\n```\n\n"
            f"```python\n{long_block_2}\n```\n"
        )
        self.engine.replies = [reply_2]
        st2, _, _ = _req(self.port, "POST", f"/api/chats/{cid}/messages", {"content": "turn 2"})
        self.assertEqual(st2, 200)

        st_l2, _, l2 = _req_json(self.port, "GET", f"/api/chats/{cid}/artifacts")
        self.assertEqual(st_l2, 200)
        arts2 = l2["artifacts"]
        # Previous 3 + 1 new unnamed block = 4 (train.py stayed 1 artifact with v2!)
        self.assertEqual(len(arts2), 4, arts2)
        train_after = next(a for a in arts2 if a["id"] == train_id)
        self.assertEqual(train_after["head_version"], 2)

        # Unified diff v1 -> v2
        st_d, _, diff = _req_json(self.port, "GET", f"/api/chats/{cid}/artifacts/{train_id}/diff?from=1&to=2")
        self.assertEqual(st_d, 200)
        self.assertGreater(diff["added"], 0)
        self.assertGreater(diff["deleted"], 0)
        self.assertTrue(any(ln["op"] == "add" and "v2" in ln["text"] for ln in diff["lines"]))

        # Diff > 5000 lines per side -> 413
        huge_text = "\n".join(f"x = {i}" for i in range(5010))
        st_hv, _, _ = _req_json(
            self.port,
            "POST",
            f"/api/chats/{cid}/artifacts/{train_id}/versions",
            {"base_version": 2, "content_text": huge_text},
        )
        self.assertEqual(st_hv, 201)
        st_413, _, _ = _req_json(self.port, "GET", f"/api/chats/{cid}/artifacts/{train_id}/diff?from=1&to=3")
        self.assertEqual(st_413, 413)

        # Optimistic concurrency conflict (stale base_version -> 409)
        st_409, _, _ = _req_json(
            self.port,
            "POST",
            f"/api/chats/{cid}/artifacts/{train_id}/versions",
            {"base_version": 2, "content_text": "stale"},
        )
        self.assertEqual(st_409, 409)

        # Raw download safety headers + sanitized filename
        st_raw, hdrs_raw, raw_bytes = _req(self.port, "GET", f"/api/chats/{cid}/artifacts/{train_id}/versions/2/raw")
        self.assertEqual(st_raw, 200)
        self.assertEqual(hdrs_raw.get("content-type"), "application/octet-stream")
        self.assertEqual(hdrs_raw.get("x-content-type-options"), "nosniff")
        self.assertIn("attachment", hdrs_raw.get("content-disposition", ""))
        self.assertIn("train.py", hdrs_raw.get("content-disposition", ""))
        self.assertIn(b"print('v2')", raw_bytes)
        self.assertEqual(sanitize_filename("../../evil\r\n.sh"), "evil.sh")

        # Manual [PIN] of the short unnamed snippet (fence_idx=3 in turn 1 assistant message)
        chat_data = self.server.studio_state.db.get_chat(cid, include_messages=True)
        asst_1 = next(m for m in chat_data["messages"] if m["role"] == "assistant")
        st_pin, _, pinned = _req_json(
            self.port,
            "POST",
            f"/api/chats/{cid}/artifacts",
            {"message_id": asst_1["id"], "fence_idx": 3, "title": "Short Snippet"},
        )
        self.assertEqual(st_pin, 201, pinned)
        self.assertTrue(pinned["pinned"])

        # Web taint (4) survives edit -> to-draft -> record_blob_taint
        db = self.server.studio_state.db
        conn = db._get_conn()
        conn.execute(
            "UPDATE artifact_versions SET taint = ? WHERE artifact_id = ? AND version_num = 3",
            (TAINT_WEB, train_id),
        )
        st_ed, _, v4 = _req_json(
            self.port,
            "POST",
            f"/api/chats/{cid}/artifacts/{train_id}/versions",
            {"base_version": 3, "content_text": "print('edited taint')"},
        )
        self.assertEqual(st_ed, 201)
        self.assertEqual(v4["taint"], TAINT_WEB)
        st_dr, _, draft = _req_json(
            self.port,
            "POST",
            f"/api/chats/{cid}/artifacts/{train_id}/to-draft",
            {"version_num": 4},
        )
        self.assertEqual(st_dr, 201)
        self.assertEqual(draft["taint"], TAINT_WEB)
        self.assertIsNone(draft["chat_id"])
        self.assertEqual(db.get_blob_taint(draft["sha256"]), TAINT_WEB)

        # Rollback & branch hooks
        br = db.branch_chat(cid, asst_1["id"])
        br_cid = br["chat"]["id"]
        st_brl, _, brl = _req_json(self.port, "GET", f"/api/chats/{br_cid}/artifacts")
        self.assertEqual(st_brl, 200)
        self.assertGreaterEqual(len(brl["artifacts"]), 3)

        # Delete artifact leaves source message intact
        st_del, _, _ = _req_json(self.port, "DELETE", f"/api/chats/{cid}/artifacts/{pinned['id']}")
        self.assertEqual(st_del, 200)
        msg_row = conn.execute("SELECT id FROM messages WHERE id = ?", (asst_1["id"],)).fetchone()
        self.assertIsNotNone(msg_row)

        # Rollback hook: rolling back turn 2 removes train.py v2..v4 and rewinds artifacts_scanned_seq
        u2 = next(m for m in chat_data["messages"] if m["role"] == "user" and m["seq"] > asst_1["seq"])
        prev_rb = db.preview_rollback(cid, u2["id"])
        db.rollback_chat(cid, u2["id"], prev_rb["plan"])
        train_after_rb = next(
            a for a in _req_json(self.port, "GET", f"/api/chats/{cid}/artifacts")[2]["artifacts"] if a["id"] == train_id
        )
        self.assertEqual(train_after_rb["head_version"], 1)

    def test_unused_artifact_feature_keeps_upstream_payload_byte_identical(self) -> None:
        cid1 = self._create_chat("Baseline")
        cid2 = self._create_chat("WithArtifactsList")
        self.engine.replies = ["plain answer 1", "plain answer 2"]

        _req(self.port, "POST", f"/api/chats/{cid1}/messages", {"content": "Compare payload", "effort": "high", "temperature": 0.0})
        _req_json(self.port, "GET", f"/api/chats/{cid2}/artifacts")
        _req(self.port, "POST", f"/api/chats/{cid2}/messages", {"content": "Compare payload", "effort": "high", "temperature": 0.0})

        p1 = json.dumps(self.engine.requests[-2], sort_keys=True, ensure_ascii=False)
        p2 = json.dumps(self.engine.requests[-1], sort_keys=True, ensure_ascii=False)
        self.assertEqual(p1, p2)

    def test_job_queue_crud_sequential_pause_cancel_reorder_and_chain_block(self) -> None:
        # Pause queue first so we can safely test CRUD, reorder, and cancel before running.
        st_p, _, pset = _req_json(self.port, "PUT", "/api/jobs/settings", {"paused": True})
        self.assertEqual(st_p, 200)
        self.assertTrue(pset["paused"])

        cid_a = self._create_chat("Queue Chat A")
        cid_b = self._create_chat("Queue Chat B")

        # Enqueue 3 jobs while paused
        st_j1, _, j1 = _req_json(self.port, "POST", f"/api/chats/{cid_a}/jobs", {"content": "Job 1 A", "effort": "high"})
        st_j2, _, j2 = _req_json(self.port, "POST", f"/api/chats/{cid_a}/jobs", {"content": "Job 2 A", "effort": "high"})
        st_j3, _, j3 = _req_json(self.port, "POST", f"/api/chats/{cid_b}/jobs", {"content": "Job 3 B", "effort": "low"})
        self.assertEqual((st_j1, st_j2, st_j3), (201, 201, 201))

        # Patch queued job succeeds
        st_patch, _, j2p = _req_json(self.port, "PATCH", f"/api/jobs/{j2['id']}", {"content": "Job 2 A edited"})
        self.assertEqual(st_patch, 200)
        self.assertEqual(j2p["spec"]["content"], "Job 2 A edited")

        # Reorder with stale rev -> 409; with current rev -> 200
        _, _, cur_q = _req_json(self.port, "GET", "/api/jobs")
        stale_rev = cur_q["rev"] - 1
        st_re_bad, _, _ = _req_json(self.port, "POST", "/api/jobs/reorder", {"ordered_ids": [j2["id"], j1["id"]], "rev": stale_rev})
        self.assertEqual(st_re_bad, 409)
        st_re_ok, _, re_ok = _req_json(
            self.port,
            "POST",
            "/api/jobs/reorder",
            {"ordered_ids": [j1["id"], j3["id"], j2["id"]], "rev": cur_q["rev"]},
        )
        self.assertEqual(st_re_ok, 200)

        # Cancel j2 (queued)
        st_cn, _, cn = _req_json(self.port, "POST", f"/api/jobs/{j2['id']}/cancel")
        self.assertEqual(st_cn, 200)
        self.assertEqual(cn["state"], "cancelled")

        # Zero engine live polls while paused!
        polls_before = self.engine.live_polls
        self.server.studio_state.job_runner.tick_once()
        self.assertEqual(self.engine.live_polls, polls_before)

        # Resume -> j1 and j3 run STRICTLY sequentially with X-MegaSlot-Priority: background
        self.engine.delay_s = 0.08
        self.engine.replies = ["reply 1", "reply 3"]
        st_res, _, _ = _req_json(self.port, "PUT", "/api/jobs/settings", {"paused": False})
        self.assertEqual(st_res, 200)

        ok = _wait_until(
            lambda: (
                (get_job(self.server.studio_state.db, j1["id"]) or {}).get("state") == "done"
                and (get_job(self.server.studio_state.db, j3["id"]) or {}).get("state") == "done"
            ),
            timeout=6.0,
        )
        self.assertTrue(ok, list_jobs(self.server.studio_state.db))
        self.assertEqual(self.engine.max_in_flight, 1)
        self.assertEqual(len(self.engine.requests), 2)
        self.assertEqual(self.engine.req_headers[0].get("x-megaslot-priority"), "background")
        self.assertEqual(self.engine.req_headers[1].get("x-megaslot-priority"), "background")

        # Patch non-queued job -> 409
        st_p409, _, _ = _req_json(self.port, "PATCH", f"/api/jobs/{j1['id']}", {"content": "nope"})
        self.assertEqual(st_p409, 409)

        # Chain failure isolation: failing job in chat A blocks follower in chat A, chat B still runs!
        _req_json(self.port, "PUT", "/api/jobs/settings", {"paused": True})
        _, _, jf = _req_json(self.port, "POST", f"/api/chats/{cid_a}/jobs", {"content": "Will fail"})
        _, _, jb = _req_json(self.port, "POST", f"/api/chats/{cid_a}/jobs", {"content": "Should be blocked"})
        _, _, jok = _req_json(self.port, "POST", f"/api/chats/{cid_b}/jobs", {"content": "Chat B ok"})
        self.engine.fail_next_status = 500
        self.engine.replies = ["Chat B survived"]
        _req_json(self.port, "PUT", "/api/jobs/settings", {"paused": False})
        ok_chain = _wait_until(
            lambda: (
                (get_job(self.server.studio_state.db, jf["id"]) or {}).get("state") == "failed"
                and (get_job(self.server.studio_state.db, jb["id"]) or {}).get("state") == "blocked"
                and (get_job(self.server.studio_state.db, jok["id"]) or {}).get("state") == "done"
            ),
            timeout=6.0,
        )
        self.assertTrue(ok_chain, list_jobs(self.server.studio_state.db))

    def test_job_queue_time_window_and_restart_idempotency(self) -> None:
        # Overnight window wrap: 22:00 - 07:00
        self.assertTrue(is_in_time_window(_dt.datetime(2026, 12, 26, 23, 30), "22:00", "07:00"))
        self.assertTrue(is_in_time_window(_dt.datetime(2026, 12, 27, 2, 15), "22:00", "07:00"))
        self.assertFalse(is_in_time_window(_dt.datetime(2026, 12, 27, 12, 0), "22:00", "07:00"))
        self.assertTrue(is_in_time_window(_dt.datetime(2026, 12, 27, 12, 0), "", ""))

        # Empty queue makes ZERO engine polls!
        polls0 = self.engine.live_polls
        self.server.studio_state.job_runner.tick_once()
        self.assertEqual(self.engine.live_polls, polls0)

        # Restart idempotency: simulate a job left 'running' AFTER user_message was already persisted.
        cid = self._create_chat("Restart Idempotency")
        db = self.server.studio_state.db
        j = enqueue_job(db, cid, {"content": "Original prompt once"})
        umsg = db.add_message(cid, "user", "Original prompt once", job_id=j["id"])
        conn = db._get_conn()
        conn.execute("UPDATE turn_jobs SET state = 'running' WHERE id = ?", (j["id"],))
        self.assertEqual(self.server.studio_state.job_runner.recover_interrupted(), 1)
        j_int = get_job(db, j["id"])
        assert j_int is not None
        self.assertEqual(j_int["state"], "interrupted")
        self.assertEqual(j_int["user_message_id"], umsg["id"])

        # Continuing an interrupted job with saved user_message_id NEVER re-sends original prompt!
        cont = continue_job(db, j["id"])
        self.assertNotEqual(cont["id"], j["id"])
        self.assertEqual(cont["kind"], "continue")
        self.assertNotIn("Original prompt once", cont["spec"]["content"])


if __name__ == "__main__":
    unittest.main()
