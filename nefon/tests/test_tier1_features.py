#!/usr/bin/env python3
"""Offline 0%-GPU tests for Tier 1.3 + Tier 1.4 + Tier 1.5 features in MegaSlot Studio."""

from __future__ import annotations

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
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MEGASLOT_STUDIO_QUIET", "1")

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


class _MockEngine:
    """CPU-only mock OpenAI-compatible engine recording completions, /api/warm, and /v1/models."""

    def __init__(self, *, max_context: int = 524288) -> None:
        self.max_context = max_context
        self.requests: List[Dict[str, Any]] = []
        self.warm_requests: List[Dict[str, Any]] = []
        self.warm_event = threading.Event()
        self.reply_text = "Mock reply"
        self.reply_reasoning = "Mock thought"
        self.adapters: List[str] = ["c1_software", "legal_de"]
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
                    self._write_json(200, {"status": "ok", "model_id": "offline-mock"})
                    return
                if path == "/v1/models":
                    self._write_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": "megaslot", "object": "model"}],
                            "adapters": list(outer.adapters),
                        },
                    )
                    return
                if path == "/api/live-session":
                    self._write_json(
                        200,
                        {
                            "latest_seq": 1,
                            "max_context": outer.max_context,
                            "active": False,
                            "queued": [],
                            "current": {"seq": 1, "active": False, "client": "", "phase": "idle"},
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
                                "busy": False,
                                "vram": {"used_mib": 0, "total_mib": 0},
                                "context": {"seq_len": 0, "max_context": outer.max_context},
                                "active": {"phase": "idle", "req_id": 1, "live_decode_tps": 0},
                            },
                            "active_turn_seq": 1,
                            "gpu_telemetry": {"available": False},
                        },
                    )
                    return
                self._write_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if path == "/api/warm":
                    outer.warm_requests.append(payload)
                    outer.warm_event.set()
                    self._write_json(200, {"ok": True, "warmed": True})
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

                if outer.reply_reasoning:
                    emit({"choices": [{"delta": {"reasoning_content": outer.reply_reasoning}}]})
                emit({"choices": [{"delta": {"content": outer.reply_text}}]})
                emit(
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 120,
                            "completion_tokens": 4,
                            "prompt_tokens_details": {"cached_tokens": 0},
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
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
        return err.code, parsed


def _post_sse(url: str, payload: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    parsed = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)
    body = json.dumps(payload).encode("utf-8")
    conn.request(
        "POST",
        parsed.path,
        body=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err_raw = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise AssertionError(f"Unexpected SSE status {resp.status}: {err_raw}")
    raw = resp.read().decode("utf-8")
    conn.close()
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


class TestTier1Features(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.engine = _MockEngine(max_context=524288).start()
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
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.studio_state.db.close()
        self._thread.join(timeout=3.0)
        self.engine.stop()
        self._tmp.cleanup()

    def test_versions_endpoint_returns_assistant_content_and_reasoning(self) -> None:
        st, chat = _http_json(f"{self.base}/api/chats", "POST", {"title": "VersionsTest"})
        self.assertEqual(st, 201, chat)
        cid = chat["id"]

        self.engine.reply_text = "Answer version one"
        self.engine.reply_reasoning = "Reasoning version one"
        ev1 = _post_sse(f"{self.base}/api/chats/{cid}/messages", {"content": "First prompt", "effort": "high"})
        meta1 = next(d for e, d in ev1 if e == "meta")
        uid = meta1["user_message"]["id"]

        self.engine.reply_text = "Answer version two"
        self.engine.reply_reasoning = "Reasoning version two"
        _post_sse(f"{self.base}/api/chats/{cid}/messages/{uid}/edit", {"content": "Edited prompt", "effort": "high"})

        st_v, vdata = _http_json(f"{self.base}/api/chats/{cid}/messages/{uid}/versions")
        self.assertEqual(st_v, 200, vdata)
        self.assertEqual(vdata["version_count"], 2)
        vers = vdata["versions"]
        self.assertEqual(len(vers), 2)
        self.assertEqual(vers[0]["assistant_content"], "Answer version one")
        self.assertEqual(vers[0]["assistant_reasoning"], "Reasoning version one")
        self.assertEqual(vers[1]["assistant_content"], "Answer version two")
        self.assertEqual(vers[1]["assistant_reasoning"], "Reasoning version two")

    def test_prompt_templates_crud(self) -> None:
        # List initially empty
        st0, d0 = _http_json(f"{self.base}/api/prompts")
        self.assertEqual(st0, 200, d0)
        self.assertEqual(d0["prompts"], [])

        # Create
        st1, tpl = _http_json(
            f"{self.base}/api/prompts",
            "POST",
            {"slug": "Review Check", "title": "Code Review", "body": "Please check edge cases."},
        )
        self.assertEqual(st1, 201, tpl)
        self.assertEqual(tpl["slug"], "review-check")
        self.assertEqual(tpl["title"], "Code Review")
        self.assertEqual(tpl["body"], "Please check edge cases.")
        tid = tpl["id"]

        # Duplicate slug rejected
        st_dup, _ = _http_json(
            f"{self.base}/api/prompts",
            "POST",
            {"slug": "review-check", "title": "Dup", "body": "Body"},
        )
        self.assertEqual(st_dup, 400)

        # Read list
        st2, d2 = _http_json(f"{self.base}/api/prompts")
        self.assertEqual(st2, 200)
        self.assertEqual(len(d2["prompts"]), 1)

        # Patch
        st3, updated = _http_json(
            f"{self.base}/api/prompts/{tid}",
            "PATCH",
            {"title": "Strict Code Review", "body": "Check edge cases and tests."},
        )
        self.assertEqual(st3, 200, updated)
        self.assertEqual(updated["title"], "Strict Code Review")
        self.assertEqual(updated["body"], "Check edge cases and tests.")

        # Delete
        st4, deleted = _http_json(f"{self.base}/api/prompts/{tid}", "DELETE")
        self.assertEqual(st4, 200, deleted)
        self.assertTrue(deleted["ok"])

        st5, d5 = _http_json(f"{self.base}/api/prompts")
        self.assertEqual(st5, 200)
        self.assertEqual(d5["prompts"], [])

    def test_project_pinned_summary_frozen_in_context_header(self) -> None:
        st_p, proj = _http_json(
            f"{self.base}/api/projects",
            "POST",
            {"name": "Alpha", "pinned_summary": "UNIQUE_FROZEN_SUMMARY_42"},
        )
        self.assertEqual(st_p, 201, proj)
        pid = proj["id"]

        st_c, chat = _http_json(f"{self.base}/api/chats", "POST", {"title": "SummaryChat", "project_id": pid})
        self.assertEqual(st_c, 201, chat)
        cid = chat["id"]

        # Turn 1 freezes pinned_summary into context_header
        _post_sse(f"{self.base}/api/chats/{cid}/messages", {"content": "Hello", "effort": "high"})
        self.assertEqual(len(self.engine.requests), 1)
        sys_t1 = self.engine.requests[0]["messages"][0]["content"]
        self.assertIn("UNIQUE_FROZEN_SUMMARY_42", sys_t1)

        # Mutating the project summary after Turn 1 must NOT break the frozen chat prefix!
        st_patch, _ = _http_json(
            f"{self.base}/api/projects/{pid}",
            "PATCH",
            {"pinned_summary": "UPDATED_SUMMARY_99"},
        )
        self.assertEqual(st_patch, 200)
        _post_sse(f"{self.base}/api/chats/{cid}/messages", {"content": "Follow-up", "effort": "high"})
        sys_t2 = self.engine.requests[1]["messages"][0]["content"]
        self.assertIn("UNIQUE_FROZEN_SUMMARY_42", sys_t2)
        self.assertNotIn("UPDATED_SUMMARY_99", sys_t2)

    def test_lora_adapter_three_states_and_adapters_endpoint(self) -> None:
        # GET /api/adapters proxies mock engine /v1/models
        st_a, ad = _http_json(f"{self.base}/api/adapters")
        self.assertEqual(st_a, 200, ad)
        self.assertTrue(ad["online"])
        self.assertEqual(ad["adapters"], ["c1_software", "legal_de"])

        # State 1: NULL -> omit lora_adapter key from upstream payload
        st1, c_null = _http_json(f"{self.base}/api/chats", "POST", {"title": "NullLora"})
        self.assertEqual(st1, 201, c_null)
        self.assertIsNone(c_null["lora_adapter"])
        _post_sse(f"{self.base}/api/chats/{c_null['id']}/messages", {"content": "Hi", "effort": "high"})
        self.assertNotIn("lora_adapter", self.engine.requests[-1])

        # State 2: "" -> force base-only, send lora_adapter == ""
        st2, c_base = _http_json(f"{self.base}/api/chats", "POST", {"title": "BaseLora", "lora_adapter": ""})
        self.assertEqual(st2, 201, c_base)
        self.assertEqual(c_base["lora_adapter"], "")
        _post_sse(f"{self.base}/api/chats/{c_base['id']}/messages", {"content": "Hi", "effort": "high"})
        self.assertIn("lora_adapter", self.engine.requests[-1])
        self.assertEqual(self.engine.requests[-1]["lora_adapter"], "")

        # State 3: "c1_software" -> send lora_adapter == "c1_software"
        st3, c_named = _http_json(
            f"{self.base}/api/chats",
            "POST",
            {"title": "NamedLora", "lora_adapter": "c1_software"},
        )
        self.assertEqual(st3, 201, c_named)
        self.assertEqual(c_named["lora_adapter"], "c1_software")
        _post_sse(f"{self.base}/api/chats/{c_named['id']}/messages", {"content": "Hi", "effort": "high"})
        self.assertEqual(self.engine.requests[-1]["lora_adapter"], "c1_software")

        # Fork override to base-only ""
        st_l, loaded = _http_json(f"{self.base}/api/chats/{c_named['id']}")
        self.assertEqual(st_l, 200)
        asst_id = next(m["id"] for m in loaded["messages"] if m["role"] == "assistant")
        st_b, branched = _http_json(
            f"{self.base}/api/chats/{c_named['id']}/branch",
            "POST",
            {"message_id": asst_id, "lora_adapter": ""},
        )
        self.assertEqual(st_b, 201, branched)
        self.assertEqual(branched["chat"]["lora_adapter"], "")

    def test_folder_preload_toggle_stats_warm_and_prompt_injection(self) -> None:
        docs_dir = self.root / "sample_docs"
        docs_dir.mkdir()
        sentinel = "PRELOAD_FOLDER_SENTINEL_XYZ_7788"
        (docs_dir / "notes.md").write_text(f"# Notes\n{sentinel}\n" + ("Detail line.\n" * 20), encoding="utf-8")

        st_c, chat = _http_json(
            f"{self.base}/api/chats",
            "POST",
            {"title": "FolderPreload", "lora_adapter": "c1_software"},
        )
        self.assertEqual(st_c, 201, chat)
        cid = chat["id"]

        st_m, mounted = _http_json(f"{self.base}/api/chats/{cid}/folders", "POST", {"path": str(docs_dir)})
        self.assertEqual(st_m, 200, mounted)
        folders = mounted["mounted_folders"]
        self.assertEqual(len(folders), 1)
        fid = folders[0]["id"]
        self.assertFalse(folders[0]["preload_full"])
        self.assertGreater(folders[0]["est_tokens"], 0)

        # Turn before preload: sentinel must NOT be preloaded in system messages
        _post_sse(f"{self.base}/api/chats/{cid}/messages", {"content": "Check notes", "effort": "high"})
        pre_sys = "\n".join(
            str(m.get("content") or "") for m in self.engine.requests[-1]["messages"] if m.get("role") == "system"
        )
        self.assertNotIn(sentinel, pre_sys)

        # Enable preload_full -> accurate stats + fits_context + non-blocking /api/warm
        self.engine.warm_event.clear()
        st_on, p_on = _http_json(
            f"{self.base}/api/chats/{cid}/folders/{fid}/preload",
            "POST",
            {"enabled": True},
        )
        self.assertEqual(st_on, 200, p_on)
        self.assertTrue(p_on["ok"])
        self.assertTrue(p_on["enabled"])
        self.assertEqual(p_on["file_count"], 1)
        self.assertGreater(p_on["est_tokens"], 0)
        self.assertEqual(p_on["ctx_max"], 524288)
        self.assertTrue(p_on["fits_context"])

        self.assertTrue(self.engine.warm_event.wait(timeout=3.0), "Expected best-effort POST /api/warm")
        self.assertEqual(self.engine.warm_requests[-1].get("lora_adapter"), "c1_software")

        # Turn after preload: sentinel MUST be injected in a leading system message, while doc tools stay available!
        _post_sse(f"{self.base}/api/chats/{cid}/messages", {"content": "Summarize notes", "effort": "high"})
        last_req = self.engine.requests[-1]
        post_sys = "\n".join(
            str(m.get("content") or "") for m in last_req["messages"] if m.get("role") == "system"
        )
        self.assertIn(sentinel, post_sys)
        tool_names = [
            t["function"]["name"] for t in (last_req.get("tools") or []) if isinstance(t, dict) and t.get("function")
        ]
        self.assertIn("doc_search", tool_names)
        self.assertIn("doc_read_range", tool_names)

        # Disable preload_full
        st_off, p_off = _http_json(
            f"{self.base}/api/chats/{cid}/folders/{fid}/preload",
            "POST",
            {"enabled": False},
        )
        self.assertEqual(st_off, 200, p_off)
        self.assertFalse(p_off["enabled"])

    def test_epoch_inspector_data_in_compaction_endpoint(self) -> None:
        st_c, chat = _http_json(f"{self.base}/api/chats", "POST", {"title": "EpochInsp"})
        self.assertEqual(st_c, 201, chat)
        cid = chat["id"]

        db = self.server.studio_state.db
        db.add_message(cid, "user", "Keep this requirement.")
        db.add_message(cid, "assistant", "Noted.")
        db.create_epoch(
            chat_id=cid,
            parent_id=None,
            cut_seq=2,
            cut_message_id="",
            status="active",
            header_effort="high",
            prefix_sha="abc",
            rendered_prefix="[Compacted State]",
            items=[{"id": "it_1", "kind": "goal", "text": "Keep this requirement", "src_seq": 1, "taint": 0}],
            ops=[
                {"op": "ADD", "item_id": "it_1", "kind": "goal", "text": "Keep this requirement", "src_seq": 1, "quote": "", "taint": 0},
                {"op": "DROP", "item_id": "it_0", "kind": "note", "text": "Dropped obsolete detail", "src_seq": 1, "quote": "", "taint": 0},
            ],
            overflow_count=1,
            ctx_taint=0,
        )
        st_cmp, cmp_data = _http_json(f"{self.base}/api/chats/{cid}/compaction")
        self.assertEqual(st_cmp, 200, cmp_data)
        self.assertEqual(len(cmp_data["epochs"]), 1)
        ep = cmp_data["epochs"][0]
        self.assertEqual(len(ep["items"]), 1)
        self.assertEqual(ep["items"][0]["text"], "Keep this requirement")
        ops_types = [o["op"] for o in ep["ops"]]
        self.assertIn("DROP", ops_types)


if __name__ == "__main__":
    unittest.main()
