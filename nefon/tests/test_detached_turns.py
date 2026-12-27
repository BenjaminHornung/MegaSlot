#!/usr/bin/env python3
"""Offline 0%-GPU tests for Tier 1.1 detached turns, re-attach, STOP, busy-lock, LAN auth & DB persistence."""

from __future__ import annotations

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
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MEGASLOT_STUDIO_QUIET", "1")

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


class _UnverifiedSandbox:
    def verify_sandbox_isolation(self, *, force: bool = False) -> Tuple[bool, Dict[str, Any]]:
        return False, {"verified": False, "error": "offline test sandbox"}

    def execute(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise AssertionError("run_python must not execute in offline tests")


class _ControlledMockEngine:
    """CPU-only OpenAI-compatible SSE mock with controllable gate and abort recording."""

    def __init__(self) -> None:
        self.first_chunk_sent = threading.Event()
        self.release_stream = threading.Event()
        self.abort_calls: List[Dict[str, Any]] = []
        self.active_seq = 42
        self.chunks: List[str] = ["Hello ", "detached ", "world!"]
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
                if path == "/api/live-session":
                    self._write_json(
                        200,
                        {
                            "latest_seq": outer.active_seq,
                            "max_context": 262144,
                            "active": not outer.release_stream.is_set(),
                            "queued": [],
                            "current": {
                                "seq": outer.active_seq,
                                "active": not outer.release_stream.is_set(),
                                "client": "megaslot-studio",
                                "phase": "decoding",
                                "prompt_tokens": 128,
                            },
                        },
                    )
                    return
                if path == "/api/ui-snapshot":
                    self._write_json(
                        200,
                        {
                            "health": {"status": "ok", "model_id": "offline-mock"},
                            "stats": {
                                "model_id": "offline-mock",
                                "backend": "cpu",
                                "busy": not outer.release_stream.is_set(),
                                "vram": {"used_mib": 0, "total_mib": 0},
                                "context": {"seq_len": 0, "max_context": 262144},
                                "active": {"phase": "idle", "req_id": outer.active_seq, "live_decode_tps": 0},
                            },
                            "active_turn_seq": outer.active_seq,
                        },
                    )
                    return
                if path == "/health":
                    self._write_json(200, {"status": "ok", "model_id": "offline-mock"})
                    return
                self._write_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if path == "/api/active/abort":
                    outer.abort_calls.append(payload)
                    outer.release_stream.set()
                    self._write_json(200, {"ok": True, "aborted": True})
                    return
                if path != "/v1/chat/completions":
                    self._write_json(404, {"error": "not found"})
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(data: Dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(data)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                try:
                    if outer.chunks:
                        emit({"choices": [{"delta": {"content": outer.chunks[0]}}]})
                    outer.first_chunk_sent.set()
                    outer.release_stream.wait(timeout=10.0)
                    for piece in outer.chunks[1:]:
                        emit({"choices": [{"delta": {"content": piece}}]})
                    emit(
                        {
                            "choices": [{"delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": 128,
                                "completion_tokens": len(outer.chunks),
                                "prompt_tokens_details": {"cached_tokens": 64},
                            },
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                self.close_connection = True

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "_ControlledMockEngine":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.release_stream.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=3.0)


def _req(
    port: int,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, str], str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs: Dict[str, str] = {"Host": f"127.0.0.1:{port}"}
    body: Optional[bytes] = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(body))
    if headers:
        hdrs.update(headers)
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _parse_sse_events(raw: str) -> List[Tuple[Optional[int], str, Dict[str, Any]]]:
    events: List[Tuple[Optional[int], str, Dict[str, Any]]] = []
    norm = raw.replace("\r\n", "\n")
    for frame in norm.split("\n\n"):
        eid: Optional[int] = None
        ename = "message"
        data_lines: List[str] = []
        for line in frame.split("\n"):
            if line.startswith("id:"):
                try:
                    eid = int(line[3:].strip())
                except ValueError:
                    eid = None
            elif line.startswith("event:"):
                ename = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            try:
                events.append((eid, ename, json.loads("\n".join(data_lines))))
            except json.JSONDecodeError:
                pass
    return events


def _wait_until(pred, timeout: float = 5.0, interval: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()


class DetachedTurnsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "MEGASLOT_LAN_AUTH_ENABLED",
                "MEGASLOT_LAN_AUTH_TOKEN",
                "MEGASLOT_ALLOWED_HOSTS",
                "MEGASLOT_CONSOLE_PUBLIC_URL",
            )
        }
        for k in self._env_backup:
            os.environ.pop(k, None)

        self.tmp = tempfile.TemporaryDirectory(prefix="ms_detached_")
        self.db_path = Path(self.tmp.name) / "studio.db"
        self.engine = _ControlledMockEngine().start()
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
        self._srv_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._srv_thread.start()

    def tearDown(self) -> None:
        self.engine.release_stream.set()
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
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _create_chat(self) -> str:
        status, _, raw = _req(self.port, "POST", "/api/chats", {"title": "Test Chat", "web_mode": "off"})
        self.assertEqual(status, 201, raw)
        return str(json.loads(raw)["id"])

    def _open_send_stream(self, chat_id: str, content: str = "Hi", effort: str = "none") -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        body = json.dumps({"content": content, "effort": effort}).encode("utf-8")
        conn.request(
            "POST",
            f"/api/chats/{chat_id}/messages",
            body=body,
            headers={
                "Host": f"127.0.0.1:{self.port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                "Accept": "text/event-stream",
            },
        )
        return conn

    def test_concurrent_send_returns_409(self) -> None:
        chat_id = self._create_chat()
        conn1 = self._open_send_stream(chat_id, "First")
        try:
            resp1 = conn1.getresponse()
            self.assertEqual(resp1.status, 200)
            self.assertTrue(self.engine.first_chunk_sent.wait(timeout=5.0))

            # Active turn discovery checks while running.
            st_c, _, raw_c = _req(self.port, "GET", f"/api/chats/{chat_id}")
            self.assertEqual(st_c, 200)
            chat_obj = json.loads(raw_c)
            self.assertIsNotNone(chat_obj["active_turn"])
            self.assertGreaterEqual(int(chat_obj["active_turn"]["last_event_id"]), 1)

            st_ls, _, raw_ls = _req(self.port, "GET", "/api/chats")
            self.assertEqual(st_ls, 200)
            chats_list = json.loads(raw_ls)["chats"]
            self.assertTrue(any(c["id"] == chat_id and c["has_active_turn"] is True for c in chats_list))

            st_act, _, raw_act = _req(self.port, "GET", "/api/turns/active")
            self.assertEqual(st_act, 200)
            turns = json.loads(raw_act)["turns"]
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0]["chat_id"], chat_id)

            # Second concurrent send MUST get 409 Conflict immediately.
            st2, _, raw2 = _req(self.port, "POST", f"/api/chats/{chat_id}/messages", {"content": "Second", "effort": "none"})
            self.assertEqual(st2, 409, raw2)
            self.assertEqual(json.loads(raw2)["error"], "Chat already has an active turn")

            # Also concurrent edit MUST get 409 Conflict.
            user_msg_id = chat_obj["messages"][0]["id"]
            st_e, _, raw_e = _req(
                self.port,
                "POST",
                f"/api/chats/{chat_id}/messages/{user_msg_id}/edit",
                {"content": "Edited", "effort": "none"},
            )
            self.assertEqual(st_e, 409, raw_e)
            self.assertEqual(json.loads(raw_e)["error"], "Chat already has an active turn")

            self.engine.release_stream.set()
            _ = resp1.read()
        finally:
            conn1.close()

    def test_subscriber_disconnect_does_not_abort_turn(self) -> None:
        chat_id = self._create_chat()
        conn = self._open_send_stream(chat_id, "Keep going after reload")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertTrue(self.engine.first_chunk_sent.wait(timeout=5.0))
        # Simulate browser reload / laptop lid-close by abruptly closing HTTP socket!
        conn.close()

        time.sleep(0.1)
        self.assertTrue(self.server.studio_state.has_active_turn(chat_id))

        # Now let engine finish the detached turn.
        self.engine.release_stream.set()
        self.assertTrue(
            _wait_until(lambda: not self.server.studio_state.has_active_turn(chat_id), timeout=5.0),
            "Detached turn should complete after subscriber disconnect",
        )

        # Verify assistant message was saved cleanly to SQLite.
        st_c, _, raw_c = _req(self.port, "GET", f"/api/chats/{chat_id}")
        self.assertEqual(st_c, 200)
        chat_obj = json.loads(raw_c)
        self.assertIsNone(chat_obj["active_turn"])
        asst_msgs = [m for m in chat_obj["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(asst_msgs), 1)
        self.assertEqual(asst_msgs[0]["content"], "Hello detached world!")

    def test_stream_reattach_replays_after_n_and_404_when_none(self) -> None:
        chat_id = self._create_chat()
        st404, _, _ = _req(self.port, "GET", f"/api/chats/{chat_id}/stream?after=0")
        self.assertEqual(st404, 404)

        conn1 = self._open_send_stream(chat_id, "Replay test")
        try:
            resp1 = conn1.getresponse()
            self.assertEqual(resp1.status, 200)
            self.assertTrue(self.engine.first_chunk_sent.wait(timeout=5.0))

            # Wait until at least meta (id=1) + first content_delta (id=2) are buffered.
            self.assertTrue(
                _wait_until(
                    lambda: (
                        self.server.studio_state.get_active_turn(chat_id) is not None
                        and self.server.studio_state.get_active_turn(chat_id).last_event_id >= 2
                    ),
                    timeout=5.0,
                )
            )

            # Attach second subscriber from after=1 (skips meta id=1, gets delta id=2 + live tail + done).
            conn2 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
            try:
                conn2.request(
                    "GET",
                    f"/api/chats/{chat_id}/stream?after=1",
                    headers={"Host": f"127.0.0.1:{self.port}", "Accept": "text/event-stream"},
                )
                resp2 = conn2.getresponse()
                self.assertEqual(resp2.status, 200)

                self.engine.release_stream.set()
                raw2 = resp2.read().decode("utf-8", errors="replace")
            finally:
                conn2.close()

            evts = _parse_sse_events(raw2)
            self.assertTrue(all(eid is not None and eid > 1 for eid, _, _ in evts), evts)
            names = [name for _, name, _ in evts]
            self.assertNotIn("meta", names)
            self.assertIn("content_delta", names)
            self.assertIn("done", names)
            combined = "".join(data.get("delta", "") for _, name, data in evts if name == "content_delta")
            self.assertEqual(combined, "Hello detached world!")
            _ = resp1.read()
        finally:
            conn1.close()

        # After completion, recent TTL map still serves final stream cleanly.
        st_ttl, _, raw_ttl = _req(self.port, "GET", f"/api/chats/{chat_id}/stream?after=0")
        self.assertEqual(st_ttl, 200)
        ttl_names = [name for _, name, _ in _parse_sse_events(raw_ttl)]
        self.assertIn("meta", ttl_names)
        self.assertIn("done", ttl_names)

    def test_explicit_stop_cancels_active_turn(self) -> None:
        chat_id = self._create_chat()

        # Idle chat returns stopped: False.
        st_idle, _, raw_idle = _req(self.port, "POST", f"/api/chats/{chat_id}/stop")
        self.assertEqual(st_idle, 200)
        self.assertEqual(json.loads(raw_idle), {"ok": True, "stopped": False})

        conn = self._open_send_stream(chat_id, "Stop me")
        try:
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertTrue(self.engine.first_chunk_sent.wait(timeout=5.0))

            # Wait briefly so turn captures active_engine_seq from /api/live-session if present, or set it explicitly.
            turn = self.server.studio_state.get_active_turn(chat_id)
            self.assertIsNotNone(turn)
            turn.set_active_engine_seq(self.engine.active_seq)

            st_stop, _, raw_stop = _req(self.port, "POST", f"/api/chats/{chat_id}/stop")
            self.assertEqual(st_stop, 200, raw_stop)
            self.assertEqual(json.loads(raw_stop), {"ok": True, "stopped": True})

            self.assertTrue(
                _wait_until(lambda: not self.server.studio_state.has_active_turn(chat_id), timeout=5.0),
                "Stopped turn should exit promptly",
            )
            self.assertTrue(any(c.get("turn_seq") == self.engine.active_seq for c in self.engine.abort_calls))
            _ = resp.read()
        finally:
            conn.close()

    def test_persist_status_and_open_items_survive_db_reload_and_migration(self) -> None:
        legacy_db_path = Path(self.tmp.name) / "legacy.db"
        conn = sqlite3.connect(str(legacy_db_path))
        conn.execute("CREATE TABLE chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, header_effort TEXT NOT NULL DEFAULT 'high', current_effort TEXT NOT NULL DEFAULT 'high', temperature REAL NOT NULL DEFAULT 0.6, system_prompt TEXT NOT NULL DEFAULT '', pinned INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0)")
        conn.execute("CREATE TABLE messages (id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, parent_id TEXT, seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, reasoning_content TEXT NOT NULL DEFAULT '', effort_used TEXT NOT NULL DEFAULT '', think_tokens INTEGER NOT NULL DEFAULT 0, answer_tokens INTEGER NOT NULL DEFAULT 0, think_ms REAL NOT NULL DEFAULT 0, decode_tps REAL NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0, cached_tokens INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL)")
        conn.commit()
        conn.close()

        db1 = StudioDB(legacy_db_path)
        try:
            chat = db1.create_chat(title="Persist Reload")
            db1.add_message(chat_id=chat["id"], role="user", content="Do 3 things")
            db1.add_message(
                chat_id=chat["id"],
                role="assistant",
                content="Partial answer",
                effort_used="persist",
                persist_status="incomplete",
                persist_open_items=["Finish step 2", "Verify step 3"],
            )
            chat_id = chat["id"]
        finally:
            db1.close()

        db2 = StudioDB(legacy_db_path)
        try:
            reloaded = db2.get_chat(chat_id, include_messages=True)
            self.assertIsNotNone(reloaded)
            asst = [m for m in reloaded["messages"] if m["role"] == "assistant"][0]
            self.assertEqual(asst["persist_status"], "incomplete")
            self.assertEqual(asst["persist_open_items"], ["Finish step 2", "Verify step 3"])
        finally:
            db2.close()

        # Also verify GET /api/chats/<id> returns both fields from live server DB.
        live_cid = self._create_chat()
        self.server.studio_state.db.add_message(
            chat_id=live_cid,
            role="assistant",
            content="Partial API",
            persist_status="incomplete",
            persist_open_items=["Open A"],
        )
        st_c, _, raw_c = _req(self.port, "GET", f"/api/chats/{live_cid}")
        self.assertEqual(st_c, 200)
        asst_api = json.loads(raw_c)["messages"][0]
        self.assertEqual(asst_api["persist_status"], "incomplete")
        self.assertEqual(asst_api["persist_open_items"], ["Open A"])

    def test_optional_lan_auth_and_console_public_url(self) -> None:
        os.environ["MEGASLOT_ALLOWED_HOSTS"] = "lan.test"
        os.environ["MEGASLOT_CONSOLE_PUBLIC_URL"] = "https://console.example.local/"

        # Default OFF: non-loopback allowed host works without any token.
        st_cfg, _, raw_cfg = _req(
            self.port,
            "GET",
            "/api/config",
            headers={"Host": f"lan.test:{self.port}"},
        )
        self.assertEqual(st_cfg, 200, raw_cfg)
        cfg = json.loads(raw_cfg)
        self.assertEqual(cfg["console_public_url"], "https://console.example.local")
        self.assertFalse(cfg["lan_auth_enabled"])

        # Enable LAN auth with token.
        os.environ["MEGASLOT_LAN_AUTH_ENABLED"] = "1"
        os.environ["MEGASLOT_LAN_AUTH_TOKEN"] = "s3cr3t-token-xyz"

        # Loopback still works without auth!
        st_lb, _, _ = _req(self.port, "GET", "/api/chats")
        self.assertEqual(st_lb, 200)

        # /health still works unauthenticated on LAN.
        st_h, _, _ = _req(self.port, "GET", "/health", headers={"Host": f"lan.test:{self.port}"})
        self.assertEqual(st_h, 200)

        # Non-loopback /api/* without token -> 401 auth_required.
        st_401, _, raw_401 = _req(self.port, "GET", "/api/chats", headers={"Host": f"lan.test:{self.port}"})
        self.assertEqual(st_401, 401)
        self.assertEqual(json.loads(raw_401)["error"], "auth_required")

        # Bearer token succeeds.
        st_b, _, _ = _req(
            self.port,
            "GET",
            "/api/chats",
            headers={"Host": f"lan.test:{self.port}", "Authorization": "Bearer s3cr3t-token-xyz"},
        )
        self.assertEqual(st_b, 200)

        # Wrong token on login -> 401.
        st_bad, _, _ = _req(
            self.port,
            "POST",
            "/api/auth/login",
            {"token": "wrong"},
            headers={"Host": f"lan.test:{self.port}"},
        )
        self.assertEqual(st_bad, 401)

        # Valid login sets HttpOnly cookie and grants access.
        st_ok, hdrs_ok, _ = _req(
            self.port,
            "POST",
            "/api/auth/login",
            {"token": "s3cr3t-token-xyz"},
            headers={"Host": f"lan.test:{self.port}"},
        )
        self.assertEqual(st_ok, 200)
        set_cookie = hdrs_ok.get("set-cookie", "")
        self.assertIn("megaslot_lan_session=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        cookie_pair = set_cookie.split(";", 1)[0]

        st_ck, _, _ = _req(
            self.port,
            "GET",
            "/api/chats",
            headers={"Host": f"lan.test:{self.port}", "Cookie": cookie_pair},
        )
        self.assertEqual(st_ck, 200)

        # Logout revokes cookie session.
        st_lo, _, _ = _req(
            self.port,
            "POST",
            "/api/auth/logout",
            headers={"Host": f"lan.test:{self.port}", "Cookie": cookie_pair},
        )
        self.assertEqual(st_lo, 200)

        st_after, _, _ = _req(
            self.port,
            "GET",
            "/api/chats",
            headers={"Host": f"lan.test:{self.port}", "Cookie": cookie_pair},
        )
        self.assertEqual(st_after, 401)


if __name__ == "__main__":
    unittest.main()
