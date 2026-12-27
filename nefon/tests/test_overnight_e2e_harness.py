#!/usr/bin/env python3
"""Dual-mode E2E harness for MegaSlot Studio & NemoChonk engine.

Mode 1 (default / ``unittest`` / ``--self-test`` — 0% GPU, strictly offline):
  Spins up a local MockEngine + real StudioServer on ephemeral loopback ports.
  NEVER contacts :4481 or :4482!
  1. Verifies mid-stream HTTP 200 SSE ``{"error": {"message": ...}}`` surfaces as
     an SSE ``error`` event with the exact message (never silent empty completion).
  2. Verifies folder mount ``progress_cb`` + ``GET /api/chats/<id>/folders/mount-status``
     + ``doc_search`` / ``doc_read_range`` tool-call roundtrip.
  3. Verifies file upload + attachment parsing + multi-turn ``tool_choice: auto/none``
     + ``POST /api/chats/<id>/stop`` + detach/re-attach (``GET /api/chats/<id>/stream``).

Mode 2 (``--live --engine-url http://127.0.0.1:4481 --studio-url http://127.0.0.1:4482``):
  ONLY executes when explicitly invoked with ``--live``. Runs full E2E checks against
  real engine + Studio endpoints and prints a JSON + Markdown pass/fail report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import http.server
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MEGASLOT_STUDIO_QUIET", "1")

from studio.folder_mount import mount_folder_for_chat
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


def _http_req(
    base_url: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    headers: Optional[Dict[str, str]] = None,
    raw_body: Optional[bytes] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], str]:
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    hdrs: Dict[str, str] = {"Host": f"{host}:{port}"}
    body: Optional[bytes] = raw_body
    if payload is not None and raw_body is None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if body is not None:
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


def _parse_sse(raw: str) -> List[Tuple[Optional[int], str, Dict[str, Any]]]:
    events: List[Tuple[Optional[int], str, Dict[str, Any]]] = []
    for frame in raw.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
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
            raw_d = "\n".join(data_lines)
            if raw_d == "[DONE]":
                continue
            try:
                events.append((eid, ename, json.loads(raw_d)))
            except json.JSONDecodeError:
                pass
    return events


def _post_sse(base_url: str, path: str, payload: Dict[str, Any], timeout: float = 20.0) -> List[Tuple[Optional[int], str, Dict[str, Any]]]:
    status, _, raw = _http_req(
        base_url,
        "POST",
        path,
        payload,
        headers={"Accept": "text/event-stream"},
        timeout=timeout,
    )
    if status != 200:
        raise AssertionError(f"Expected 200 SSE from {path}, got {status}: {raw[:400]}")
    return _parse_sse(raw)


def _encode_multipart(filename: str, content: bytes, content_type: str = "text/plain") -> Tuple[str, bytes]:
    boundary = "----MegaSlotHarnessBoundary7d9e3f"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return f"multipart/form-data; boundary={boundary}", body


def _wait_until(pred: Callable[[], bool], timeout: float = 5.0, interval: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()


class _ScriptedMockEngine:
    """Offline OpenAI-compatible SSE mock engine supporting scripted error, tool, and gated streams."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.abort_calls: List[Dict[str, Any]] = []
        self.active_seq = 101
        self.first_chunk_sent = threading.Event()
        self.release_stream = threading.Event()
        self.release_stream.set()
        self.handler_fn: Optional[Callable[[Dict[str, Any], Callable[[Dict[str, Any]], None]], None]] = None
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
                    self._write_json(200, {"status": "ok", "model_id": "offline-harness"})
                    return
                if path == "/api/live-session":
                    self._write_json(
                        200,
                        {
                            "latest_seq": outer.active_seq,
                            "max_context": 524288,
                            "active": not outer.release_stream.is_set(),
                            "queued": [],
                            "current": {
                                "seq": outer.active_seq,
                                "active": not outer.release_stream.is_set(),
                                "client": "megaslot-studio",
                                "phase": "decoding",
                            },
                        },
                    )
                    return
                if path == "/api/ui-snapshot":
                    self._write_json(
                        200,
                        {
                            "health": {"status": "ok", "model_id": "offline-harness"},
                            "stats": {
                                "model_id": "offline-harness",
                                "backend": "cpu",
                                "busy": not outer.release_stream.is_set(),
                                "vram": {"used_mib": 0, "total_mib": 0},
                                "context": {"seq_len": 0, "max_context": 524288},
                                "active": {"phase": "idle", "req_id": outer.active_seq, "live_decode_tps": 0},
                            },
                            "active_turn_seq": outer.active_seq,
                        },
                    )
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
                outer.requests.append(payload)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(data: Dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(data)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                try:
                    if outer.handler_fn is not None:
                        outer.handler_fn(payload, emit)
                    else:
                        emit({"choices": [{"delta": {"content": "Hello "}}]})
                        outer.first_chunk_sent.set()
                        outer.release_stream.wait(timeout=10.0)
                        emit({"choices": [{"delta": {"content": "world!"}}]})
                        emit(
                            {
                                "choices": [{"delta": {}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 64, "completion_tokens": 2},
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

    def start(self) -> "_ScriptedMockEngine":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.release_stream.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=3.0)


class OvernightE2EOfflineTests(unittest.TestCase):
    """Offline 0%-GPU self-test suite for Studio overnight fixes."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="ms_overnight_")
        self.root = Path(self._tmp.name)
        self.engine = _ScriptedMockEngine().start()
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            engine_url=self.engine.url,
            db_path=self.root / "studio.db",
            archive_dir=self.root / "archives",
            storage_config_path=self.root / "storage.json",
            mcp_hub=McpHub(enabled=False, config_path=self.root / "mcp.json"),
            compaction_enabled=False,
            titler=_NullTitler(),
            python_sandbox=_UnverifiedSandbox(),
            enable_compute_by_default=False,
        )
        self.port = int(self.server.server_address[1])
        self.base = f"http://127.0.0.1:{self.port}"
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
        self._tmp.cleanup()

    def _create_chat(self, title: str = "Harness Chat") -> str:
        st, _, raw = _http_req(self.base, "POST", "/api/chats", {"title": title, "web_mode": "off"})
        self.assertEqual(st, 201, raw)
        return str(json.loads(raw)["id"])

    def test_mid_stream_sse_error_surfaces_and_never_completes_silently(self) -> None:
        err_text = "NemoChonkEngine: decensor requires NEFON_WIDE_RES_FP24=0"

        def _err_stream(payload: Dict[str, Any], emit: Callable[[Dict[str, Any]], None]) -> None:
            emit({"error": {"message": err_text, "type": "config_error"}})

        self.engine.handler_fn = _err_stream
        cid = self._create_chat("SSE Error Test")

        events = _post_sse(self.base, f"/api/chats/{cid}/messages", {"content": "Hi", "effort": "none"})
        names = [name for _, name, _ in events]
        self.assertIn("error", names, events)
        self.assertNotIn("done", names, events)
        err_evt = next(data for _, name, data in events if name == "error")
        self.assertIn(err_text, str(err_evt.get("error") or ""))
        self.assertIn(err_text, str(err_evt.get("message") or ""))
        self.assertEqual(int(err_evt.get("status") or 0), 502)

        # Verify empty failed turn is NOT persisted as a silent completed assistant message.
        st_c, _, raw_c = _http_req(self.base, "GET", f"/api/chats/{cid}")
        self.assertEqual(st_c, 200)
        chat_obj = json.loads(raw_c)
        asst_msgs = [m for m in chat_obj["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(asst_msgs), 0, asst_msgs)

        # Also verify bare string `"error": "..."` form.
        def _str_err_stream(payload: Dict[str, Any], emit: Callable[[Dict[str, Any]], None]) -> None:
            emit({"error": "Plain string engine failure"})

        self.engine.handler_fn = _str_err_stream
        events2 = _post_sse(self.base, f"/api/chats/{cid}/messages", {"content": "Retry", "effort": "none"})
        names2 = [name for _, name, _ in events2]
        self.assertIn("error", names2, events2)
        self.assertNotIn("done", names2, events2)
        err_evt2 = next(data for _, name, data in events2 if name == "error")
        self.assertIn("Plain string engine failure", str(err_evt2.get("error") or ""))

    def test_folder_mount_progress_callback_status_endpoint_and_doc_tools_roundtrip(self) -> None:
        docs_dir = self.root / "knowledge_pack"
        docs_dir.mkdir()
        sentinel = "OVERNIGHT_HARNESS_FACT_98765"
        (docs_dir / "alpha.md").write_text(f"# Alpha\nKey token: {sentinel}\nLine two.\n", encoding="utf-8")
        (docs_dir / "beta.txt").write_text("Beta notes for indexing progress.\n", encoding="utf-8")
        (docs_dir / "gamma.py").write_text("def hello():\n    return 'gamma'\n", encoding="utf-8")

        cid_direct = self._create_chat("Direct Progress CB")
        progress_events: List[Dict[str, Any]] = []
        stats = mount_folder_for_chat(
            self.server.studio_state.db,
            cid_direct,
            str(docs_dir),
            progress_cb=progress_events.append,
        )
        self.assertEqual(stats["total_files"], 3)
        phases = [e.get("phase") for e in progress_events]
        self.assertIn("scanning", phases, progress_events)
        self.assertIn("indexing", phases, progress_events)
        self.assertEqual(phases[-1], "done", progress_events)
        last_evt = progress_events[-1]
        self.assertEqual(last_evt["done_files"], 3)
        self.assertEqual(last_evt["total_files"], 3)
        self.assertEqual(last_evt["pct"], 100)
        self.assertGreater(last_evt["bytes_read"], 0)
        self.assertTrue(any(e.get("current_file") == "alpha.md" for e in progress_events))

        # HTTP endpoint mount + mount-status verification
        cid = self._create_chat("HTTP Mount Status")
        st_idle, _, raw_idle = _http_req(self.base, "GET", f"/api/chats/{cid}/folders/mount-status")
        self.assertEqual(st_idle, 200, raw_idle)
        idle_data = json.loads(raw_idle)
        self.assertFalse(idle_data["active"])
        self.assertEqual(idle_data["phase"], "idle")

        st_m, _, raw_m = _http_req(self.base, "POST", f"/api/chats/{cid}/folders", {"path": str(docs_dir)})
        self.assertEqual(st_m, 200, raw_m)

        st_done, _, raw_done = _http_req(self.base, "GET", f"/api/chats/{cid}/folders/mount-status")
        self.assertEqual(st_done, 200, raw_done)
        done_data = json.loads(raw_done)
        self.assertFalse(done_data["active"])
        self.assertEqual(done_data["phase"], "done")
        self.assertEqual(done_data["done_files"], 3)
        self.assertEqual(done_data["total_files"], 3)
        self.assertEqual(done_data["pct"], 100)

        # Tool-call roundtrip: round 1 -> doc_search, round 2 -> doc_read_range, round 3 -> final answer
        round_counter = {"n": 0}
        captured_tool_results: List[str] = []

        def _doc_tools_handler(payload: Dict[str, Any], emit: Callable[[Dict[str, Any]], None]) -> None:
            round_counter["n"] += 1
            for m in payload.get("messages") or []:
                if m.get("role") == "tool":
                    captured_tool_results.append(str(m.get("content") or ""))
            if round_counter["n"] == 1:
                self.assertEqual(payload.get("tool_choice"), "auto")
                emit(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_ds_1",
                                            "function": {
                                                "name": "doc_search",
                                                "arguments": json.dumps({"queries": [sentinel], "limit": 3}),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                )
            elif round_counter["n"] == 2:
                emit(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_dr_2",
                                            "function": {
                                                "name": "doc_read_range",
                                                "arguments": json.dumps(
                                                    {
                                                        "doc_id": "knowledge_pack/alpha.md",
                                                        "chunk_start": 0,
                                                        "chunk_end": 0,
                                                    }
                                                ),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                )
            else:
                emit({"choices": [{"delta": {"content": f"Found token: {sentinel}"}}]})
                emit(
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 8},
                    }
                )

        self.engine.handler_fn = _doc_tools_handler
        events = _post_sse(
            self.base,
            f"/api/chats/{cid}/messages",
            {"content": "Find the fact token in my mounted folder", "effort": "high"},
        )
        tool_results = [d for _, n, d in events if n == "tool_result"]
        self.assertEqual(len(tool_results), 2, tool_results)
        self.assertEqual(tool_results[0]["name"], "doc_search")
        self.assertTrue(tool_results[0]["ok"], tool_results[0])
        self.assertEqual(tool_results[1]["name"], "doc_read_range")
        self.assertTrue(tool_results[1]["ok"], tool_results[1])
        self.assertTrue(any(sentinel in r for r in captured_tool_results), captured_tool_results)
        done_evt = next(d for _, n, d in events if n == "done")
        self.assertIn(sentinel, done_evt["message"]["content"])

    def test_upload_multiturn_tool_choice_stop_and_reattach(self) -> None:
        # 1. Multipart file upload + attachment parsing
        att_token = "UPLOADED_ATTACHMENT_TOKEN_5544"
        ctype, raw_mp = _encode_multipart(
            "spec_notes.md",
            f"# Spec\nSecret marker: {att_token}\n".encode("utf-8"),
            "text/markdown",
        )
        st_up, _, raw_up = _http_req(
            self.base,
            "POST",
            "/api/attachments",
            headers={"Content-Type": ctype},
            raw_body=raw_mp,
        )
        self.assertEqual(st_up, 201, raw_up)
        att_obj = json.loads(raw_up)
        self.assertTrue(att_obj.get("id"))
        self.assertEqual(att_obj.get("filename"), "spec_notes.md")

        # 2. Multi-turn with attachment + mounted folder (corpus tools active):
        #    - effort="high" sends tool_choice="auto"
        #    - effort="none" sends tool_choice="none" (KV-cache-preserving tool disable!)
        cid = self._create_chat("Upload & Stop & Reattach")
        fld_dir = self.root / "tc_docs"
        fld_dir.mkdir()
        (fld_dir / "readme.md").write_text("# Tools Test\nCorpus tools active.\n", encoding="utf-8")
        st_fld, _, raw_fld = _http_req(self.base, "POST", f"/api/chats/{cid}/folders", {"path": str(fld_dir)})
        self.assertEqual(st_fld, 200, raw_fld)
        self.engine.requests.clear()

        def _plain_reply(payload: Dict[str, Any], emit: Callable[[Dict[str, Any]], None]) -> None:
            emit({"choices": [{"delta": {"content": "Ack " + str(len(self.engine.requests))}}]})
            emit(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 3},
                }
            )

        self.engine.handler_fn = _plain_reply
        ev1 = _post_sse(
            self.base,
            f"/api/chats/{cid}/messages",
            {"content": "Summarize spec", "effort": "high", "attachment_ids": [att_obj["id"]]},
        )
        self.assertTrue(any(n == "done" for _, n, _ in ev1))
        self.assertEqual(self.engine.requests[-1].get("tool_choice"), "auto")
        req_msgs_json = json.dumps(self.engine.requests[-1]["messages"])
        self.assertIn(att_token, req_msgs_json)

        # Turn 2: effort="none" keeps tools schema intact for KV-cache prefix stability with tool_choice="none"
        ev2 = _post_sse(
            self.base,
            f"/api/chats/{cid}/messages",
            {"content": "Follow up turn", "effort": "none"},
        )
        self.assertTrue(any(n == "done" for _, n, _ in ev2))
        self.assertEqual(self.engine.requests[-1].get("tool_choice"), "none")

        # 3. Stop active turn via POST /api/chats/<id>/stop
        self.engine.handler_fn = None
        self.engine.first_chunk_sent.clear()
        self.engine.release_stream.clear()
        self.engine.abort_calls.clear()

        conn_stop = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        body_stop = json.dumps({"content": "Long stream to stop", "effort": "none"}).encode("utf-8")
        conn_stop.request(
            "POST",
            f"/api/chats/{cid}/messages",
            body=body_stop,
            headers={
                "Host": f"127.0.0.1:{self.port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(body_stop)),
                "Accept": "text/event-stream",
            },
        )
        try:
            resp_stop = conn_stop.getresponse()
            self.assertEqual(resp_stop.status, 200)
            self.assertTrue(self.engine.first_chunk_sent.wait(timeout=5.0))
            turn = self.server.studio_state.get_active_turn(cid)
            self.assertIsNotNone(turn)
            turn.set_active_engine_seq(self.engine.active_seq)

            st_stop, _, raw_stop = _http_req(self.base, "POST", f"/api/chats/{cid}/stop")
            self.assertEqual(st_stop, 200, raw_stop)
            self.assertEqual(json.loads(raw_stop).get("stopped"), True)
            self.assertTrue(_wait_until(lambda: not self.server.studio_state.has_active_turn(cid), timeout=5.0))
            self.assertTrue(any(c.get("turn_seq") == self.engine.active_seq for c in self.engine.abort_calls))
            _ = resp_stop.read()
        finally:
            conn_stop.close()

        # 4. Detach / re-attach via GET /api/chats/<id>/stream?after=N
        self.engine.first_chunk_sent.clear()
        self.engine.release_stream.clear()
        conn1 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        body_det = json.dumps({"content": "Detached stream", "effort": "none"}).encode("utf-8")
        conn1.request(
            "POST",
            f"/api/chats/{cid}/messages",
            body=body_det,
            headers={
                "Host": f"127.0.0.1:{self.port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(body_det)),
                "Accept": "text/event-stream",
            },
        )
        resp1 = conn1.getresponse()
        self.assertEqual(resp1.status, 200)
        self.assertTrue(self.engine.first_chunk_sent.wait(timeout=5.0))
        self.assertTrue(
            _wait_until(
                lambda: (
                    self.server.studio_state.get_active_turn(cid) is not None
                    and self.server.studio_state.get_active_turn(cid).last_event_id >= 2
                ),
                timeout=5.0,
            )
        )
        # Drop client 1 abruptly
        conn1.close()

        conn2 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            conn2.request(
                "GET",
                f"/api/chats/{cid}/stream?after=1",
                headers={"Host": f"127.0.0.1:{self.port}", "Accept": "text/event-stream"},
            )
            resp2 = conn2.getresponse()
            self.assertEqual(resp2.status, 200)
            self.engine.release_stream.set()
            raw2 = resp2.read().decode("utf-8", errors="replace")
        finally:
            conn2.close()

        evts_r = _parse_sse(raw2)
        self.assertTrue(all(eid is not None and eid > 1 for eid, _, _ in evts_r), evts_r)
        r_names = [n for _, n, _ in evts_r]
        self.assertIn("content_delta", r_names)
        self.assertIn("done", r_names)
        combined = "".join(d.get("delta", "") for _, n, d in evts_r if n == "content_delta")
        self.assertEqual(combined, "Hello world!")


def _run_live_suite(engine_url: str, studio_url: str) -> Dict[str, Any]:
    """Live E2E suite against running engine & Studio servers (ONLY invoked with --live)."""
    engine_url = engine_url.rstrip("/")
    studio_url = studio_url.rstrip("/")
    checks: List[Dict[str, Any]] = []

    def run_check(name: str, fn: Callable[[], str]) -> None:
        t0 = time.monotonic()
        try:
            detail = fn()
            checks.append(
                {
                    "name": name,
                    "ok": True,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "detail": detail,
                }
            )
        except Exception as exc:
            checks.append(
                {
                    "name": name,
                    "ok": False,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )

    def _chk_webui() -> str:
        st, _, raw = _http_req(studio_url if False else engine_url, "GET", "/", timeout=10.0)
        if st != 200:
            raise AssertionError(f"GET / returned HTTP {st}")
        if "web_ui_disabled" in raw:
            raise AssertionError("Response contains web_ui_disabled")
        return f"HTTP 200 ({len(raw)} bytes)"

    def _chk_stats() -> str:
        st, _, raw = _http_req(engine_url, "GET", "/api/stats", timeout=10.0)
        if st != 200:
            raise AssertionError(f"GET /api/stats returned HTTP {st}")
        data = json.loads(raw)
        ctx_max = (data.get("context") or {}).get("max_context") if isinstance(data.get("context"), dict) else None
        if ctx_max is None:
            ctx_max = data.get("ctx_max")
        missing = [k for k in ("medians", "context_buckets") if k not in data]
        if ctx_max is None:
            missing.append("context.max_context|ctx_max")
        if missing:
            raise AssertionError(f"Missing keys in /api/stats: {missing}")
        return f"ctx_max={ctx_max}, buckets={len(data.get('context_buckets') or [])}"

    def _chk_openai_stream() -> str:
        evts = _post_sse(
            engine_url,
            "/v1/chat/completions",
            {
                "model": "megaslot",
                "messages": [{"role": "user", "content": "Reply with OK only."}],
                "reasoning_effort": "none",
                "max_tokens": 16,
                "stream": True,
            },
            timeout=60.0,
        )
        text = "".join(
            str(
                ((d.get("choices") or [{}])[0].get("delta") or {}).get("content")
                or ((d.get("choices") or [{}])[0].get("delta") or {}).get("reasoning_content")
                or ""
            )
            for _, _, d in evts
            if isinstance(d, dict) and d.get("choices")
        )
        if not text.strip():
            raise AssertionError(f"Empty stream content ({len(evts)} events)")
        return f"received {len(evts)} frames: {text.strip()[:80]!r}"

    def _chk_anthropic_smoke() -> str:
        st, _, raw = _http_req(
            engine_url,
            "POST",
            "/v1/messages",
            {
                "model": "megaslot",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Reply with OK only."}],
            },
            timeout=60.0,
        )
        if st != 200:
            raise AssertionError(f"POST /v1/messages returned HTTP {st}: {raw[:300]}")
        data = json.loads(raw)
        if not data.get("content"):
            raise AssertionError(f"No content in /v1/messages response: {raw[:300]}")
        return f"HTTP 200 stop_reason={data.get('stop_reason')}"

    def _chk_studio_full() -> str:
        with tempfile.TemporaryDirectory(prefix="ms_live_fld_") as tmpd:
            td = Path(tmpd)
            token = "LIVE_HARNESS_MARKER_7319"
            (td / "notes.md").write_text(f"# Live Test\nMarker: {token}\n", encoding="utf-8")

            st_c, _, raw_c = _http_req(
                studio_url, "POST", "/api/chats", {"title": "Live Harness Check", "web_mode": "off"}
            )
            if st_c != 201:
                raise AssertionError(f"Create chat failed: {st_c} {raw_c[:200]}")
            cid = json.loads(raw_c)["id"]

            ctype, mp = _encode_multipart("live_att.txt", b"Attachment check 42.\n", "text/plain")
            st_u, _, raw_u = _http_req(
                studio_url, "POST", "/api/attachments", headers={"Content-Type": ctype}, raw_body=mp
            )
            if st_u != 201:
                raise AssertionError(f"Upload failed: {st_u} {raw_u[:200]}")
            att_id = json.loads(raw_u)["id"]

            st_f, _, raw_f = _http_req(studio_url, "POST", f"/api/chats/{cid}/folders", {"path": str(td)})
            if st_f != 200:
                raise AssertionError(f"Folder mount failed: {st_f} {raw_f[:200]}")
            st_ms, _, raw_ms = _http_req(studio_url, "GET", f"/api/chats/{cid}/folders/mount-status")
            if st_ms != 200:
                raise AssertionError(f"mount-status failed: {st_ms} {raw_ms[:200]}")

            evts = _post_sse(
                studio_url,
                f"/api/chats/{cid}/messages",
                {
                    "content": f"Use doc_search for {token} and doc_read_range to confirm it verbatim.",
                    "effort": "high",
                    "attachment_ids": [att_id],
                },
                timeout=120.0,
            )
            names = [n for _, n, _ in evts]
            if "error" in names:
                err_d = next(d for _, n, d in evts if n == "error")
                raise AssertionError(f"Studio SSE error: {err_d}")
            tool_names = [d.get("name") for _, n, d in evts if n == "tool_result"]
            done_d = next((d for _, n, d in evts if n == "done"), {})
            ans = str((done_d.get("message") or {}).get("content") or "")
            return f"tools={tool_names}, answer_len={len(ans)}"

    def _chk_parallel_b2() -> str:
        def _one(idx: int) -> str:
            evts = _post_sse(
                engine_url,
                "/v1/chat/completions",
                {
                    "model": "megaslot",
                    "messages": [{"role": "user", "content": f"Say P{idx} only."}],
                    "reasoning_effort": "none",
                    "max_tokens": 16,
                    "stream": True,
                },
                timeout=90.0,
            )
            txt = "".join(
                str(((d.get("choices") or [{}])[0].get("delta") or {}).get("content") or "")
                for _, _, d in evts
                if isinstance(d, dict) and d.get("choices")
            )
            if not txt.strip():
                raise AssertionError(f"B=2 slot {idx} returned empty stream")
            return txt.strip()[:40]

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_one, 1), pool.submit(_one, 2)]
            results = [f.result() for f in futs]
        return f"B=2 results={results}"

    run_check("engine_webui_root", _chk_webui)
    run_check("engine_api_stats", _chk_stats)
    run_check("engine_openai_stream", _chk_openai_stream)
    run_check("engine_anthropic_messages", _chk_anthropic_smoke)
    run_check("studio_chat_upload_folder_tools", _chk_studio_full)
    run_check("engine_parallel_b2", _chk_parallel_b2)

    passed = sum(1 for c in checks if c["ok"])
    failed = len(checks) - passed
    return {
        "mode": "live",
        "engine_url": engine_url,
        "studio_url": studio_url,
        "passed": passed,
        "failed": failed,
        "checks": checks,
    }


def _print_report(report: Dict[str, Any]) -> None:
    print("=== JSON REPORT ===")
    print(json.dumps(report, indent=2))
    print("\n=== MARKDOWN REPORT ===")
    print(f"| Check | Status | Time (ms) | Detail |")
    print(f"|---|---|---:|---|")
    for c in report["checks"]:
        status = "PASS" if c["ok"] else "FAIL"
        detail = str(c["detail"]).replace("|", "\\|").replace("\n", " ")[:120]
        print(f"| `{c['name']}` | **{status}** | {c['elapsed_ms']} | {detail} |")
    print(f"\nTotal: **{report['passed']} passed, {report['failed']} failed**")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MegaSlot Studio overnight E2E test harness")
    parser.add_argument("--self-test", action="store_true", help="Run offline 0%-GPU MockEngine self-tests")
    parser.add_argument("--live", action="store_true", help="Run live E2E checks against running engine + Studio")
    parser.add_argument("--engine-url", default="http://127.0.0.1:4481", help="Live engine base URL")
    parser.add_argument("--studio-url", default="http://127.0.0.1:4482", help="Live Studio base URL")
    args, remaining = parser.parse_known_args(argv)

    if args.live:
        report = _run_live_suite(args.engine_url, args.studio_url)
        _print_report(report)
        return 0 if report["failed"] == 0 else 1

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(OvernightE2EOfflineTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
