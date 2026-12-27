#!/usr/bin/env python3
"""Offline 0%-GPU tests for Tier 2B: Branch Tree, A/B Runs, Full Backup/Restore & Bundles."""

from __future__ import annotations

import http.client
import http.server
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MEGASLOT_STUDIO_QUIET", "1")

from studio.bundle import (
    BUNDLE_FORMAT,
    BundleConflictError,
    BundleSecurityError,
    create_full_backup,
    export_chat_bundle,
    import_bundle,
    restore_full_backup,
)
from studio.db import StudioDB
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


class _MockABEngine:
    """CPU-only OpenAI SSE mock recording payloads, concurrency, and cache hits."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        self.replies: List[str] = []
        self.delay_s = 0.04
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
                if path == "/health":
                    self._write_json(200, {"status": "ok", "model_id": "mock-ab"})
                    return
                if path == "/v1/models":
                    self._write_json(
                        200,
                        {"data": [{"id": "mock-ab", "object": "model"}], "adapters": ["coder-v2"]},
                    )
                    return
                if path == "/api/live-session":
                    with outer._lock:
                        busy = outer.in_flight > 0
                    self._write_json(200, {"latest_seq": 1, "max_context": 262144, "active": busy, "queued": []})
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
                    outer.requests.append(payload)
                    outer.in_flight += 1
                    outer.max_in_flight = max(outer.max_in_flight, outer.in_flight)
                    reply = outer.replies.pop(0) if outer.replies else f"Reply effort={payload.get('reasoning_effort')} T={payload.get('temperature')}"
                try:
                    if outer.delay_s > 0:
                        time.sleep(outer.delay_s)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    evt = {"choices": [{"delta": {"reasoning_content": "Thinking step.", "content": reply}}]}
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    done = {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 120,
                            "completion_tokens": max(2, len(reply) // 3),
                            "prompt_tokens_details": {"cached_tokens": 96},
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(done)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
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

    def start(self) -> "_MockABEngine":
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
    *,
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    host: Optional[str] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, str], bytes]:
    assert port not in (4481, 4482), "Refusing to hit live ports :4481/:4482!"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs: Dict[str, str] = {"Host": host or f"127.0.0.1:{port}"}
    if headers:
        hdrs.update(headers)
    if body is not None and "Content-Length" not in hdrs:
        hdrs["Content-Length"] = str(len(body))
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _req_json(
    port: int,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    host: Optional[str] = None,
) -> Tuple[int, Dict[str, str], Any]:
    raw_body = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {})
    if raw_body is not None:
        hdrs.setdefault("Content-Type", "application/json")
    st, rh, raw = _req(port, method, path, body=raw_body, headers=hdrs, host=host)
    txt = raw.decode("utf-8", errors="replace")
    return st, rh, (json.loads(txt) if txt else {})


class StudioBranchAndBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="ms_t2b_")
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "studio.db"
        self.arc_dir = self.tmp_dir / "archives"
        self.engine = _MockABEngine().start()
        self.mcp = McpHub(enabled=False)
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            engine_url=self.engine.url,
            archive_dir=self.arc_dir,
            mcp_hub=self.mcp,
            compaction_enabled=False,
        )
        self.server.studio_state.titler = _NullTitler()  # type: ignore[assignment]
        self.port = int(self.server.server_address[1])
        assert self.port not in (4481, 4482)
        self._srv_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._srv_thread.start()

    def tearDown(self) -> None:
        try:
            self.server.studio_state.job_runner.stop()
        except Exception:
            pass
        self.server.shutdown()
        self.server.server_close()
        self._srv_thread.join(timeout=3.0)
        try:
            self.server.studio_state.db.close()
        except Exception:
            pass
        self.engine.stop()
        self._tmp.cleanup()

    def test_01_legacy_db_migration_adds_g2_and_t2b_schema(self) -> None:
        leg_path = self.tmp_dir / "legacy.db"
        conn = sqlite3.connect(str(leg_path))
        conn.executescript(
            """
            CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
                pinned_summary TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL);
            CREATE TABLE chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
                header_effort TEXT NOT NULL DEFAULT 'high', current_effort TEXT NOT NULL DEFAULT 'high',
                temperature REAL NOT NULL DEFAULT 0.6, system_prompt TEXT NOT NULL DEFAULT '',
                pinned INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE messages (id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, parent_id TEXT, seq INTEGER NOT NULL,
                role TEXT NOT NULL, content TEXT NOT NULL, reasoning_content TEXT NOT NULL DEFAULT '',
                effort_used TEXT NOT NULL DEFAULT '', think_tokens INTEGER NOT NULL DEFAULT 0,
                answer_tokens INTEGER NOT NULL DEFAULT 0, think_ms REAL NOT NULL DEFAULT 0,
                decode_tps REAL NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
            CREATE TABLE message_versions (id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, user_message_id TEXT NOT NULL,
                version_num INTEGER NOT NULL, user_content TEXT NOT NULL DEFAULT '', user_effort TEXT NOT NULL DEFAULT '',
                user_memory_tail TEXT NOT NULL DEFAULT '', user_taint INTEGER NOT NULL DEFAULT 0,
                user_ctx_taint INTEGER NOT NULL DEFAULT 0, assistant_content TEXT NOT NULL DEFAULT '',
                assistant_reasoning TEXT NOT NULL DEFAULT '', assistant_tool_calls_json TEXT NOT NULL DEFAULT '',
                assistant_effort TEXT NOT NULL DEFAULT '', think_tokens INTEGER NOT NULL DEFAULT 0,
                answer_tokens INTEGER NOT NULL DEFAULT 0, think_ms REAL NOT NULL DEFAULT 0,
                tool_ms REAL NOT NULL DEFAULT 0, total_ms REAL NOT NULL DEFAULT 0,
                decode_tps REAL NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0, assistant_taint INTEGER NOT NULL DEFAULT 0,
                assistant_ctx_taint INTEGER NOT NULL DEFAULT 0, is_active INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL);
            CREATE TABLE memories (id TEXT PRIMARY KEY, project_id TEXT, bank TEXT NOT NULL DEFAULT 'project_l3',
                entity_key TEXT NOT NULL DEFAULT '', title TEXT NOT NULL, content TEXT NOT NULL,
                source_url TEXT NOT NULL DEFAULT '', source_domain TEXT NOT NULL DEFAULT '',
                source_chat_id TEXT DEFAULT NULL, source_message_id TEXT DEFAULT NULL,
                origin TEXT NOT NULL DEFAULT 'user_explicit', tier TEXT NOT NULL DEFAULT 'C',
                status TEXT NOT NULL DEFAULT 'proposed', badge TEXT NOT NULL DEFAULT '',
                instruct TEXT NOT NULL DEFAULT 'false', probation INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0, ttl_days INTEGER DEFAULT NULL, expires_at REAL DEFAULT NULL,
                simhash TEXT NOT NULL DEFAULT '', corroborating_domains_json TEXT NOT NULL DEFAULT '[]',
                conflicts_with_id TEXT DEFAULT NULL, reason TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL, updated_at REAL NOT NULL);
            """
        )
        conn.commit()
        conn.close()

        db = StudioDB(leg_path, archive_dir=self.tmp_dir / "leg_arc")
        try:
            c = db._get_conn()
            chat_cols = {r["name"] for r in c.execute("PRAGMA table_info(chats)").fetchall()}
            msg_cols = {r["name"] for r in c.execute("PRAGMA table_info(messages)").fetchall()}
            mv_cols = {r["name"] for r in c.execute("PRAGMA table_info(message_versions)").fetchall()}
            tables = {r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertIn("ab_run_id", chat_cols)
            self.assertIn("import_batch_id", chat_cols)
            self.assertTrue({"temperature", "lora_adapter", "turn_status"}.issubset(msg_cols))
            self.assertTrue({"assistant_temperature", "assistant_lora_adapter", "assistant_turn_status"}.issubset(mv_cols))
            self.assertTrue({"ab_runs", "ab_arms", "import_batches", "import_id_map"}.issubset(tables))
        finally:
            db.close()

    def test_02_branch_tree_hierarchy_and_missing_parent(self) -> None:
        db = self.server.studio_state.db
        root = db.create_chat(title="Root Chat", current_effort="high")
        u1 = db.add_message(root["id"], "user", "Hello root")
        a1 = db.add_message(root["id"], "assistant", "Hi from root")
        u2 = db.add_message(root["id"], "user", "Follow up")
        a2 = db.add_message(root["id"], "assistant", "Answer 2")

        fork_a = db.branch_chat(root["id"], a1["id"], title="Fork A")["chat"]
        fa_u = db.add_message(fork_a["id"], "user", "Branch A step")
        fa_a = db.add_message(fork_a["id"], "assistant", "Branch A answer")
        fork_a1 = db.branch_chat(fork_a["id"], fa_a["id"], title="Fork A1", lora_adapter="coder-v2")["chat"]
        fork_b = db.branch_chat(root["id"], u2["id"], title="Fork B")["chat"]

        st, _, data = _req_json(self.port, "GET", f"/api/chats/{fork_a1['id']}/tree")
        self.assertEqual(st, 200)
        self.assertEqual(data["root_id"], root["id"])
        self.assertEqual(data["node_count"], 4)
        by_id = {n["id"]: n for n in data["nodes"]}
        self.assertEqual(set(by_id.keys()), {root["id"], fork_a["id"], fork_a1["id"], fork_b["id"]})
        self.assertEqual(by_id[fork_a["id"]]["parent_chat_id"], root["id"])
        self.assertEqual(by_id[fork_a["id"]]["parent_message_id"], a1["id"])
        self.assertEqual(by_id[fork_a1["id"]]["parent_chat_id"], fork_a["id"])
        self.assertEqual(by_id[fork_a1["id"]]["lora_adapter"], "coder-v2")
        self.assertTrue(by_id[fork_a1["id"]]["is_current"])
        self.assertEqual(by_id[fork_b["id"]]["parent_chat_id"], root["id"])
        self.assertEqual(by_id[fork_b["id"]]["parent_message_id"], u2["id"])
        self.assertEqual(len(data["tree"]["children"]), 2)

        # Simulate deleted parent chat -> child still survives with parent_deleted=True.
        with db.write_operation_lock():
            db._get_conn().execute("DELETE FROM chats WHERE id = ?", (root["id"],))
        st2, _, data2 = _req_json(self.port, "GET", f"/api/chats/{fork_a1['id']}/tree")
        self.assertEqual(st2, 200)
        self.assertEqual(data2["root_id"], fork_a["id"])
        self.assertTrue(data2["tree"]["parent_deleted"])

    def test_03_ab_run_sequential_shared_prefix_telemetry_and_adopt(self) -> None:
        db = self.server.studio_state.db
        proj = db.create_project(name="AB Proj")
        chat = db.create_chat(title="Source Chat", project_id=proj["id"], header_effort="high", web_mode="off")
        db.add_message(chat["id"], "user", "Prefix question")
        db.add_message(chat["id"], "assistant", "Prefix answer")
        u2 = db.add_message(
            chat["id"],
            "user",
            "Compare this carefully",
            memory_tail="FROZEN_MEM_TAG_123",
        )
        db.add_message(chat["id"], "assistant", "Original answer")
        orig_rev = int(db.get_chat(chat["id"], include_messages=False)["history_rev"])

        self.engine.replies = ["Variant A short reply.", "Variant B much longer detailed reply text."]
        st, _, run = _req_json(
            self.port,
            "POST",
            f"/api/chats/{chat['id']}/ab-run",
            {
                "message_id": u2["id"],
                "async": False,
                "variants": [
                    {"label": "A", "effort": "high", "temperature": 0.0},
                    {"label": "B", "effort": "max", "temperature": 0.7},
                ],
            },
        )
        self.assertEqual(st, 200, run)
        self.assertEqual(run["state"], "ready")
        self.assertEqual(len(run["arms"]), 2)
        self.assertEqual(self.engine.max_in_flight, 1, "A/B arms must execute strictly sequentially")
        self.assertEqual(len(self.engine.requests), 2)

        # Shared prefix must be byte-identical across both arms; only effort/temp differ!
        r0, r1 = self.engine.requests[0], self.engine.requests[1]
        self.assertEqual(r0["messages"], r1["messages"])
        self.assertIn("FROZEN_MEM_TAG_123", json.dumps(r0["messages"]))
        self.assertNotEqual(r0["temperature"], r1["temperature"])

        # Telemetry & pairwise comparison populated.
        arm_a, arm_b = run["arms"][0], run["arms"][1]
        self.assertEqual(arm_a["state"], "done")
        self.assertEqual(arm_b["state"], "done")
        self.assertEqual(arm_a["metrics"]["prefix_hit_pct"], 80.0)
        self.assertGreater(arm_a["metrics"]["answer_tokens"], 0)
        self.assertEqual(arm_b["n_note"], "n=1")
        self.assertEqual(len(run["comparisons"]), 1)
        self.assertGreater(run["comparisons"][0]["char_delta"], 0)

        # Source chat untouched.
        src_after = db.get_chat(chat["id"], include_messages=True)
        self.assertEqual(int(src_after["history_rev"]), orig_rev)
        self.assertEqual(len(src_after["messages"]), 4)

        # A/B arms hidden from default chat list before decision.
        hidden_ids = {c["id"] for c in db.list_chats()}
        self.assertNotIn(arm_a["chat_id"], hidden_ids)
        self.assertNotIn(arm_b["chat_id"], hidden_ids)

        # Adopt winner B -> visible normal chat; loser A -> archived (never deleted!).
        st_w, _, w_res = _req_json(self.port, "POST", f"/api/ab/{run['id']}/winner", {"arm_id": arm_b["id"]})
        self.assertEqual(st_w, 200)
        self.assertEqual(w_res["state"], "decided")
        self.assertEqual(w_res["winner_chat_id"], arm_b["chat_id"])
        win_ch = db.get_chat(arm_b["chat_id"], include_messages=False)
        lose_ch = db.get_chat(arm_a["chat_id"], include_messages=False)
        self.assertIsNotNone(win_ch)
        self.assertIsNotNone(lose_ch)
        self.assertEqual(int(win_ch["archived"]), 0)
        self.assertIsNone(win_ch["ab_run_id"])
        self.assertEqual(int(lose_ch["archived"]), 1)
        self.assertIsNone(lose_ch["ab_run_id"])

        # Also check version single-GET endpoint returns full content + G2 fields.
        db.commit_edited_turn_version(
            chat["id"],
            u2["id"],
            user_content="Compare this carefully",
            user_effort="high",
            user_memory_tail="FROZEN_MEM_TAG_123",
            user_taint=0,
            user_ctx_taint=0,
            assistant_content="Version 2 full answer text",
            assistant_reasoning="V2 reasoning",
            assistant_tool_calls_json="",
            assistant_effort="max",
            think_tokens=10,
            answer_tokens=20,
            think_ms=5.0,
            tool_ms=0.0,
            total_ms=50.0,
            decode_tps=40.0,
            prompt_tokens=100,
            cached_tokens=80,
            assistant_taint=1,
            assistant_ctx_taint=1,
            assistant_temperature=0.3,
            assistant_lora_adapter="coder-v2",
            assistant_turn_status="completed",
        )
        st_v, _, v2 = _req_json(self.port, "GET", f"/api/chats/{chat['id']}/messages/{u2['id']}/versions/2")
        self.assertEqual(st_v, 200)
        self.assertEqual(v2["assistant_content"], "Version 2 full answer text")
        self.assertEqual(v2["assistant_temperature"], 0.3)
        self.assertEqual(v2["assistant_lora_adapter"], "coder-v2")
        self.assertEqual(v2["prefix_hit_pct"], 80.0)

    def test_04_backup_create_download_restore_and_guards(self) -> None:
        db = self.server.studio_state.db
        ch = db.create_chat(title="Before Backup")
        db.add_message(ch["id"], "user", "Important note")
        db.set_setting("fake_api_key", "sk-TOP-SECRET-12345")

        st, _, bak = _req_json(self.port, "POST", "/api/backup/create", {})
        self.assertEqual(st, 201, bak)
        self.assertEqual(bak["integrity"], "ok")
        bname = bak["name"]

        # List & download.
        st_l, _, lst = _req_json(self.port, "GET", "/api/backup/list")
        self.assertEqual(st_l, 200)
        self.assertTrue(any(b["name"] == bname for b in lst["backups"]))

        st_d, _, raw_zip = _req(self.port, "GET", f"/api/backup/{bname}/download")
        self.assertEqual(st_d, 200)
        self.assertNotIn(b"sk-TOP-SECRET-12345", raw_zip)
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            self.assertIn("studio.db", zf.namelist())
            self.assertIn("manifest.json", zf.namelist())
            tmp_db = self.tmp_dir / "verify_bak.db"
            tmp_db.write_bytes(zf.read("studio.db"))
            vc = sqlite3.connect(str(tmp_db))
            self.assertEqual(vc.execute("PRAGMA integrity_check;").fetchone()[0], "ok")
            self.assertEqual(vc.execute("SELECT COUNT(*) FROM studio_settings WHERE key='fake_api_key'").fetchone()[0], 0)
            vc.close()

        # Traversal download blocked.
        st_trav, _, _ = _req(self.port, "GET", "/api/backup/..%2Fstudio.db/download")
        self.assertIn(st_trav, (400, 403, 404))

        # Active-turn 409 guard on backup & restore.
        with patch.object(self.server.studio_state, "has_any_active_turn", return_value=True):
            st_409, _, _ = _req_json(self.port, "POST", "/api/backup/create", {})
            self.assertEqual(st_409, 409)
            st_409r, _, _ = _req_json(self.port, "POST", "/api/backup/restore", {"name": bname})
            self.assertEqual(st_409r, 409)

        # Reject bad / trigger-injected backup DB.
        evil_db_path = self.tmp_dir / "evil.db"
        sh_src = sqlite3.connect(str(self.tmp_dir / "verify_bak.db"))
        sh_dst = sqlite3.connect(str(evil_db_path))
        sh_src.backup(sh_dst)
        sh_src.close()
        sh_dst.execute("CREATE TRIGGER evil_trig AFTER INSERT ON chats BEGIN SELECT 1; END;")
        sh_dst.commit()
        sh_dst.close()
        st_bad, _, _ = _req(self.port, "POST", "/api/backup/restore", body=evil_db_path.read_bytes())
        self.assertEqual(st_bad, 400)

        # Mutate live DB and restore -> original state returns!
        extra = db.create_chat(title="After Backup Only")
        self.assertIsNotNone(db.get_chat(extra["id"], include_messages=False))
        st_res, _, res_obj = _req_json(self.port, "POST", "/api/backup/restore", {"name": bname})
        self.assertEqual(st_res, 200, res_obj)
        self.assertTrue(res_obj["ok"])
        self.assertIsNone(db.get_chat(extra["id"], include_messages=False))
        self.assertIsNotNone(db.get_chat(ch["id"], include_messages=False))
        self.assertTrue((self.db_path.parent / res_obj["safety_backup"]).is_file())

    def test_05_bundle_export_import_roundtrip_untrusted_and_zipslip(self) -> None:
        db = self.server.studio_state.db
        proj = db.create_project(name="Bundle Proj", pinned_summary="Summary text")
        ch = db.create_chat(
            title="Portable Chat",
            project_id=proj["id"],
            system_prompt="Be concise.",
            web_mode="auto",
        )
        u1 = db.add_message(ch["id"], "user", "Explain bundle", memory_tail="MEM_TAIL_ORIG")
        a1 = db.add_message(ch["id"], "assistant", "Original bundle reply", reasoning_content="deep thought")
        db.commit_edited_turn_version(
            ch["id"],
            u1["id"],
            user_content="Explain bundle",
            user_effort="high",
            user_memory_tail="MEM_TAIL_ORIG",
            user_taint=0,
            user_ctx_taint=0,
            assistant_content="Updated v2 bundle reply",
            assistant_reasoning="v2 reasoning",
            assistant_tool_calls_json="",
            assistant_effort="max",
            think_tokens=5,
            answer_tokens=10,
            think_ms=1.0,
            tool_ms=0.0,
            total_ms=20.0,
            decode_tps=50.0,
            prompt_tokens=60,
            cached_tokens=48,
            assistant_taint=1,
            assistant_ctx_taint=1,
        )
        mem = db.create_memory(
            project_id=proj["id"],
            bank="project_l3",
            entity_key="bundle_fact_1",
            title="Fact 1",
            content="Bundle memory fact",
            status="active",
            source_chat_id=ch["id"],
            source_message_id=u1["id"],
        )
        with db.write_operation_lock():
            conn = db._get_conn()
            conn.execute(
                "INSERT INTO epochs (id, chat_id, cut_seq, status, rendered_prefix, created_at) VALUES (?, ?, 2, 'active', 'EPOCH_PREFIX', ?)",
                ("ep_orig_1", ch["id"], time.time()),
            )
            conn.execute(
                "INSERT INTO artifacts (id, chat_id, title, filename, kind, lang, head_version, pinned, created_at, updated_at) "
                "VALUES (?, ?, 'demo.py', 'demo.py', 'code', 'python', 1, 1, ?, ?)",
                ("art_orig_1", ch["id"], time.time(), time.time()),
            )
            conn.execute(
                "INSERT INTO artifact_versions (id, artifact_id, version_num, source_kind, message_id, content_text, sha256, size_bytes, taint, created_at) "
                "VALUES (?, ?, 1, 'fence', ?, 'print(42)\n', 'abc', 10, 0, ?)",
                ("av_orig_1", "art_orig_1", a1["id"], time.time()),
            )

        # Export chat bundle via HTTP.
        st_e, hdrs_e, bundle_zip = _req(self.port, "GET", f"/api/chats/{ch['id']}/bundle")
        self.assertEqual(st_e, 200)
        self.assertIn("application/zip", hdrs_e.get("content-type", ""))

        # Re-import signed (trusted) bundle -> fresh UUIDs, everything preserved!
        st_i, _, imp = _req(
            self.port,
            "POST",
            "/api/import/bundle",
            body=bundle_zip,
            headers={"Content-Type": "application/zip"},
        )
        self.assertEqual(st_i, 201, imp)
        imp_data = json.loads(imp.decode("utf-8"))
        self.assertTrue(imp_data["trusted"])
        new_cid = imp_data["imported_chat_ids"][0]
        self.assertNotEqual(new_cid, ch["id"])
        self.assertEqual(imp_data["counts"]["messages"], 2)
        self.assertEqual(imp_data["counts"]["message_versions"], 2)
        self.assertEqual(imp_data["counts"]["memories"], 1)
        self.assertEqual(imp_data["counts"]["epochs"], 1)
        self.assertEqual(imp_data["counts"]["artifacts"], 1)
        self.assertEqual(imp_data["counts"]["artifact_versions"], 1)

        new_chat = db.get_chat(new_cid, include_messages=True)
        self.assertEqual(new_chat["messages"][0]["content"], "Explain bundle")
        self.assertEqual(new_chat["messages"][1]["content"], "Updated v2 bundle reply")
        self.assertEqual(new_chat["mounted_folders_json"], "[]")
        self.assertEqual(new_chat["approved_fetch_urls_json"], "[]")

        # Tamper HMAC signature -> untrusted import: taint >= 3, epochs discarded, memories proposed, web off!
        buf_u = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(bundle_zip), "r") as zin, zipfile.ZipFile(buf_u, "w") as zout:
            for item in zin.infolist():
                raw = zin.read(item.filename)
                if item.filename == "manifest.json":
                    m = json.loads(raw.decode("utf-8"))
                    m["hmac_sha256"] = "0" * 64
                    raw = json.dumps(m).encode("utf-8")
                zout.writestr(item.filename, raw)
        res_u = import_bundle(db, buf_u.getvalue())
        self.assertFalse(res_u["trusted"])
        self.assertEqual(res_u["counts"]["epochs"], 0)
        untrusted_cid = res_u["imported_chat_ids"][0]
        u_chat = db.get_chat(untrusted_cid, include_messages=True)
        self.assertEqual(u_chat["web_mode"], "off")
        self.assertEqual(int(u_chat["web_tools_ever_enabled"]), 0)
        self.assertGreaterEqual(int(u_chat["messages"][0]["taint"]), 3)
        imp_mems = db._get_conn().execute(
            "SELECT status, taint FROM memories WHERE import_batch_id = ?", (res_u["batch_id"],)
        ).fetchall()
        self.assertEqual(len(imp_mems), 1)
        self.assertEqual(imp_mems[0]["status"], "proposed")
        self.assertGreaterEqual(int(imp_mems[0]["taint"]), 3)

        # Legacy megaslot-studio-chat-v1 JSON roundtrip.
        st_j, _, legacy_json = _req(self.port, "GET", f"/api/chats/{ch['id']}/export?format=json")
        self.assertEqual(st_j, 200)
        res_j = import_bundle(db, legacy_json)
        self.assertFalse(res_j["trusted"])
        self.assertEqual(res_j["counts"]["messages"], 2)

        # Reject zip-slip!
        slip_buf = io.BytesIO()
        with zipfile.ZipFile(slip_buf, "w") as zf:
            zf.writestr("../../evil.txt", b"pwned")
        with self.assertRaises(BundleSecurityError):
            import_bundle(db, slip_buf.getvalue())

        # Reject LAN request without auth when MEGASLOT_LAN_AUTH_ENABLED=1 (loopback still allowed!).
        with patch.dict(os.environ, {"MEGASLOT_LAN_AUTH_ENABLED": "1", "MEGASLOT_LAN_AUTH_TOKEN": "tok123"}):
            st_loop, _, _ = _req_json(self.port, "GET", "/api/backup/list")
            self.assertEqual(st_loop, 200)
            st_lan_no, _, _ = _req_json(self.port, "GET", "/api/backup/list", host="192.168.1.50")
            self.assertIn(st_lan_no, (401, 403))


if __name__ == "__main__":
    unittest.main()
