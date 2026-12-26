#!/usr/bin/env python3
"""Offline 0%-GPU tests for the MegaSlot UX cockpit backend additions."""

from __future__ import annotations

import base64
import hashlib
import http.client
import http.server
import json
import os
import sys
import tempfile
import threading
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

from studio.mcp_hub import McpHub
from studio.megaslot_studio import _chat_corpus_doc_count, create_server


PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
SVG_BYTES = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
CSV_BYTES = b"name,value\nalpha,1\n"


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
        raise AssertionError("run_python must not execute in these offline tests")


class _MockEngine:
    """Small CPU-only OpenAI-compatible SSE engine used by the HTTP tests."""

    def __init__(self) -> None:
        self.prompt_tokens = 200
        self.cached_tokens = 51
        self.requests: List[Dict[str, Any]] = []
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
                            "latest_seq": 1,
                            "max_context": 262144,
                            "active": False,
                            "queued": [],
                            "current": {
                                "seq": 1,
                                "active": False,
                                "client": "",
                                "phase": "idle",
                                "prompt_tokens": outer.prompt_tokens,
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
                                "kv_cache": "",
                                "busy": False,
                                "vram": {"used_mib": 0, "total_mib": 0},
                                "context": {"seq_len": 0, "max_context": 262144},
                                "active": {"phase": "idle", "req_id": 1, "live_decode_tps": 0},
                            },
                            "active_turn_seq": 1,
                            "gpu_telemetry": {"available": False},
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
                if path != "/v1/chat/completions":
                    self._write_json(404, {"error": "not found"})
                    return
                outer.requests.append(json.loads(raw.decode("utf-8")) if raw else {})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(data: Dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(data)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                emit({"choices": [{"delta": {"content": "Done"}}]})
                emit(
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": outer.prompt_tokens,
                            "completion_tokens": 1,
                            "prompt_tokens_details": {"cached_tokens": outer.cached_tokens},
                        },
                    }
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "_MockEngine":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=3.0)


def _http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=10.0) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
        return error.code, parsed


def _post_sse(url: str, payload: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    parsed = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)
    body = json.dumps(payload).encode("utf-8")
    connection.request(
        "POST",
        parsed.path,
        body=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    response = connection.getresponse()
    if response.status != 200:
        raw_error = response.read().decode("utf-8", errors="replace")
        connection.close()
        raise AssertionError(f"Unexpected SSE status {response.status}: {raw_error}")
    raw = response.read().decode("utf-8")
    connection.close()
    events: List[Tuple[str, Dict[str, Any]]] = []
    for frame in raw.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data_lines: List[str] = []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _done_event(events: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
    return next(data for name, data in events if name == "done")


class TestUXCockpitHelpers(unittest.TestCase):
    def test_corpus_doc_count_supports_totals_list_and_failures(self) -> None:
        class PositionalTotals:
            def get_chat_corpus_overview(self, chat_id: str) -> Dict[str, Any]:
                return {"totals": {"doc_count": 7}}

        class KeywordList:
            def get_chat_corpus_overview(self, *, chat_id: str) -> List[Dict[str, Any]]:
                return [{"id": "one"}, {"id": "two"}]

        class Broken:
            def get_chat_corpus_overview(self, *, chat_id: str) -> List[Dict[str, Any]]:
                raise RuntimeError("broken overview")

        self.assertEqual(_chat_corpus_doc_count(PositionalTotals(), "chat"), 7)
        self.assertEqual(_chat_corpus_doc_count(KeywordList(), "chat"), 2)
        self.assertEqual(_chat_corpus_doc_count(Broken(), "chat"), 0)


class TestUXCockpitHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_dir = tempfile.TemporaryDirectory()
        root = Path(self._temporary_dir.name)
        self.engine = _MockEngine().start()
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            engine_url=self.engine.url,
            db_path=root / "studio.db",
            archive_dir=root / "archives",
            storage_config_path=root / "storage.json",
            mcp_hub=McpHub(enabled=False, config_path=root / "mcp.json"),
            compaction_enabled=False,
            titler=_NullTitler(),
            python_sandbox=_UnverifiedSandbox(),
            enable_compute_by_default=False,
        )
        self.port = int(self.server.server_address[1])
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.studio_state.db.close()
        self._thread.join(timeout=3.0)
        self.engine.stop()
        self._temporary_dir.cleanup()

    def _create_chat(self) -> Dict[str, Any]:
        status, chat = _http_json(
            f"{self.base}/api/chats", method="POST", payload={"title": "UX Cockpit"}
        )
        self.assertEqual(status, 201, chat)
        return chat

    def _add_attachment(
        self,
        chat_id: str,
        filename: str,
        mime_type: str,
        kind: str,
        blob: bytes,
        *,
        full_text: str = "",
        message_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.server.studio_state.db.create_attachment(
            filename=filename,
            mime_type=mime_type,
            kind=kind,
            size_bytes=len(blob),
            sha256=hashlib.sha256(blob).hexdigest(),
            extracted_text=full_text,
            full_text=full_text,
            blob=blob,
            chat_id=chat_id,
            message_id=message_id,
        )

    def _get_attachment(self, attachment_id: str, query: str = "") -> Tuple[int, Dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        connection.request("GET", f"/api/attachments/{attachment_id}{query}")
        response = connection.getresponse()
        body = response.read()
        headers = {key.lower(): value for key, value in response.getheaders()}
        status = response.status
        connection.close()
        return status, headers, body

    def test_png_inline_and_nosniff(self) -> None:
        chat = self._create_chat()
        attachment = self._add_attachment(chat["id"], "pixel.png", "image/png", "image", PNG_BYTES)
        for query in ("", "?inline=1"):
            with self.subTest(query=query):
                status, headers, body = self._get_attachment(attachment["id"], query)
                self.assertEqual(status, 200)
                self.assertEqual(headers["content-type"], "image/png")
                self.assertTrue(headers["content-disposition"].lower().startswith("inline"))
                self.assertEqual(headers["x-content-type-options"], "nosniff")
                self.assertEqual(body, PNG_BYTES)

    def test_svg_inline_request_is_forced_download(self) -> None:
        chat = self._create_chat()
        attachment = self._add_attachment(chat["id"], "active.svg", "image/svg+xml", "image", SVG_BYTES)
        status, headers, body = self._get_attachment(attachment["id"], "?inline=1")
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-disposition"].lower().startswith("attachment"))
        self.assertEqual(headers["content-type"], "application/octet-stream")
        self.assertEqual(headers["x-content-type-options"], "nosniff")
        self.assertEqual(body, SVG_BYTES)

    def test_csv_inline_request_stays_attachment(self) -> None:
        chat = self._create_chat()
        attachment = self._add_attachment(
            chat["id"], "data.csv", "text/csv", "document", CSV_BYTES, full_text=CSV_BYTES.decode("utf-8")
        )
        status, headers, body = self._get_attachment(attachment["id"], "?inline=1")
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-disposition"].lower().startswith("attachment"))
        self.assertEqual(headers["content-type"], "text/csv")
        self.assertEqual(headers["x-content-type-options"], "nosniff")
        self.assertEqual(body, CSV_BYTES)

    def test_chat_metadata_and_corpus_count(self) -> None:
        created = self._create_chat()
        chat_id = created["id"]
        self.assertIn("active_packs", created)
        self.assertEqual(created["corpus_doc_count"], 0)
        self.assertEqual(created["approved_urls"], [])

        db = self.server.studio_state.db
        db.update_chat(
            chat_id,
            web_tools_ever_enabled=1,
            compute_tools_ever_enabled=1,
            table_tools_ever_enabled=1,
            corpus_tools_ever_enabled=1,
        )
        approved = "https://example.com/approved"
        db.add_chat_approved_url(chat_id, approved)
        user_message = db.add_message(chat_id, "user", "Documents")
        for filename, text in (("one.txt", "first document"), ("two.txt", "second document")):
            blob = text.encode("utf-8")
            self._add_attachment(
                chat_id,
                filename,
                "text/plain",
                "document",
                blob,
                full_text=text,
                message_id=user_message["id"],
            )

        status, loaded = _http_json(f"{self.base}/api/chats/{chat_id}")
        self.assertEqual(status, 200)
        self.assertEqual(
            loaded["active_packs"],
            {"web": True, "compute": True, "table": True, "corpus": True},
        )
        self.assertEqual(loaded["corpus_doc_count"], 2)
        self.assertEqual(loaded["approved_urls"], [approved])

    def test_sse_cache_hit_pct_and_saved_message_tokens(self) -> None:
        chat = self._create_chat()
        chat_id = chat["id"]
        self.engine.prompt_tokens = 200
        self.engine.cached_tokens = 51
        events = _post_sse(f"{self.base}/api/chats/{chat_id}/messages", {"content": "Hello", "effort": "high"})
        done = _done_event(events)
        self.assertEqual(done["cache_hit_pct"], 26)
        self.assertEqual(done["message"]["prompt_tokens"], 200)
        self.assertEqual(done["message"]["cached_tokens"], 51)

        status, loaded = _http_json(f"{self.base}/api/chats/{chat_id}")
        self.assertEqual(status, 200)
        assistant_messages = [message for message in loaded["messages"] if message["role"] == "assistant"]
        self.assertEqual(assistant_messages[-1]["prompt_tokens"], 200)
        self.assertEqual(assistant_messages[-1]["cached_tokens"], 51)

        self.engine.prompt_tokens = 0
        self.engine.cached_tokens = 0
        zero_events = _post_sse(
            f"{self.base}/api/chats/{chat_id}/messages", {"content": "Again", "effort": "high"}
        )
        self.assertIsNone(_done_event(zero_events)["cache_hit_pct"])

    def test_from_tool_unwraps_web_fetch_json_slice_and_markdown(self) -> None:
        st_p, proj = _http_json(f"{self.base}/api/projects", method="POST", payload={"name": "FetchProj"})
        self.assertEqual(st_p, 201, proj)
        pid = proj["id"]
        # TinyFish/cached slice JSON envelope without a top-level "text" key must unwrap cleanly!
        slice_env = json.dumps({"url": "https://example.org/docs", "slice": "Clean extracted documentation fact about Core v6."})
        st1, res1 = _http_json(
            f"{self.base}/api/memories/from-tool",
            method="POST",
            payload={"project_id": pid, "title": "", "content": slice_env, "source_url": "https://example.org/docs", "origin": "web_fetch"},
        )
        self.assertEqual(st1, 201, res1)
        self.assertIn("Clean extracted documentation fact", res1["memory"]["content"])
        self.assertEqual(res1["memory"]["title"], "example.org")

        md_env = json.dumps({"results": [{"markdown": "Markdown body from TinyFish web_fetch."}]})
        st2, res2 = _http_json(
            f"{self.base}/api/memories/from-tool",
            method="POST",
            payload={"project_id": pid, "title": "TF Doc", "content": md_env, "source_url": "https://example.org/tf", "origin": "web_fetch"},
        )
        self.assertEqual(st2, 201, res2)
        self.assertIn("Markdown body from TinyFish", res2["memory"]["content"])

    def test_bulk_review_memories_approve_and_reject(self) -> None:
        st_p, proj = _http_json(f"{self.base}/api/projects", method="POST", payload={"name": "BulkProj"})
        self.assertEqual(st_p, 201, proj)
        pid = proj["id"]
        db = self.server.studio_state.db
        m1 = db.create_memory(project_id=pid, bank="web_l4b", tier="C", status="proposed", title="P1", content="Proposed fact 1", entity_key="p1")
        m2 = db.create_memory(project_id=pid, bank="web_l4b", tier="C", status="proposed", title="P2", content="Proposed fact 2", entity_key="p2")
        m3 = db.create_memory(project_id=pid, bank="web_l4b", tier="C", status="proposed", title="P3", content="Proposed fact 3", entity_key="p3")
        m_act = db.create_memory(project_id=pid, bank="project_l3", tier="A", status="active", title="KeepMe", content="Active fact", entity_key="keep")

        # Bulk approve m1, m2
        st_a, res_a = _http_json(
            f"{self.base}/api/memories/bulk-review",
            method="POST",
            payload={"action": "approve", "ids": [m1["id"], m2["id"]]},
        )
        self.assertEqual(st_a, 200, res_a)
        self.assertEqual(res_a["processed"], 2)
        self.assertEqual(db.get_memory(m1["id"])["status"], "active")
        self.assertEqual(db.get_memory(m2["id"])["status"], "active")

        # Bulk reject m3 + active m_act (active memory MUST NOT be touched by bulk-review!)
        st_r, res_r = _http_json(
            f"{self.base}/api/memories/bulk-review",
            method="POST",
            payload={"action": "reject", "ids": [m3["id"], m_act["id"]]},
        )
        self.assertEqual(st_r, 200, res_r)
        self.assertEqual(res_r["processed"], 1)
        self.assertEqual(db.get_memory(m_act["id"])["status"], "active")


if __name__ == "__main__":
    unittest.main()
