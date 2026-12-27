#!/usr/bin/env python3
"""Offline 0%-GPU tests for Codex-style Composer Autocomplete (Phase 1 Local + Phase 2 Hybrid Guest)."""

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
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MEGASLOT_STUDIO_QUIET", "1")

from studio.mcp_hub import McpHub
from studio.megaslot_studio import create_server
from studio.prompt_suggest import (
    LocalPromptSuggester,
    NextPromptSuggester,
    SUGGEST_CLIENT_NAME,
    SUGGEST_MAX_EXCERPT_BYTES,
)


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


class _MockSuggestEngine:
    """CPU-only mock engine recording headers/payloads for guest suggestion calls."""

    def __init__(self, reply_text: str = "Run the unit tests and show any failures") -> None:
        self.reply_text = reply_text
        self.busy = False
        self.online = True
        self.calls: List[Dict[str, Any]] = []
        self.call_event = threading.Event()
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
                if path == "/api/ui-snapshot":
                    self._write_json(
                        200,
                        {
                            "health": {"status": "ok", "model_id": "offline-mock"},
                            "stats": {
                                "model_id": "offline-mock",
                                "backend": "cpu",
                                "busy": outer.busy,
                                "vram": {"used_mib": 0, "total_mib": 0},
                                "context": {"seq_len": 0, "max_context": 262144},
                                "active": {"phase": "decoding" if outer.busy else "idle", "req_id": 1, "live_decode_tps": 0},
                            },
                            "active_turn_seq": 1 if outer.busy else 0,
                        },
                    )
                    return
                if path == "/api/live-session":
                    self._write_json(
                        200,
                        {
                            "latest_seq": 1,
                            "max_context": 262144,
                            "active": outer.busy,
                            "queued": [],
                            "current": {"seq": 1, "active": outer.busy, "phase": "idle"},
                        },
                    )
                    return
                self._write_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if path != "/v1/chat/completions":
                    self._write_json(404, {"error": "not found"})
                    return

                hdrs = {k.lower(): v for k, v in self.headers.items()}
                outer.calls.append({"headers": hdrs, "payload": payload})
                outer.call_event.set()

                if payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in ("All done ", "with analysis."):
                        data = json.dumps({"choices": [{"delta": {"content": chunk}}]})
                        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    end_data = json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
                    self.wfile.write(f"data: {end_data}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return

                self._write_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": outer.reply_text},
                                "finish_reason": "stop",
                            }
                        ]
                    },
                )

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "_MockSuggestEngine":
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
) -> Tuple[int, Dict[str, str], str]:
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
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _wait_until(pred, timeout: float = 5.0, interval: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return pred()


class ComposerAutocompleteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ms_ac_")
        self.db_path = Path(self.tmp.name) / "studio.db"
        self.engine = _MockSuggestEngine().start()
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
        # Speed up delay slightly in unit tests while still verifying delayed trigger semantics.
        self.server.studio_state.next_suggester.delay_s = 0.15
        self.port = int(self.server.server_address[1])
        self._srv_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._srv_thread.start()

    def tearDown(self) -> None:
        try:
            self.server.studio_state.next_suggester.stop(timeout=2.0)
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
        self.tmp.cleanup()

    def test_default_setting_is_local_and_persists(self) -> None:
        st, _, raw = _req(self.port, "GET", "/api/config")
        self.assertEqual(st, 200, raw)
        cfg = json.loads(raw)
        self.assertEqual(cfg.get("composer_autocomplete"), "local")

        # Invalid mode rejected with 400.
        st_bad, _, _ = _req(self.port, "POST", "/api/settings/autocomplete", {"mode": "turbo"})
        self.assertEqual(st_bad, 400)

        # Switch to hybrid and verify config + DB setting persistence.
        st_h, _, raw_h = _req(self.port, "POST", "/api/settings/autocomplete", {"mode": "hybrid"})
        self.assertEqual(st_h, 200, raw_h)
        self.assertEqual(json.loads(raw_h)["mode"], "hybrid")
        self.assertEqual(self.server.studio_state.db.get_setting("composer_autocomplete"), "hybrid")

        st_cfg2, _, raw_cfg2 = _req(self.port, "GET", "/api/config")
        self.assertEqual(st_cfg2, 200)
        self.assertEqual(json.loads(raw_cfg2)["composer_autocomplete"], "hybrid")

        # Switch to off.
        st_o, _, raw_o = _req(self.port, "POST", "/api/settings/autocomplete", {"mode": "off"})
        self.assertEqual(st_o, 200, raw_o)
        self.assertEqual(json.loads(raw_o)["composer_autocomplete"], "off")
        self.assertEqual(self.server.studio_state.db.get_setting("composer_autocomplete"), "off")

    def test_local_prefix_project_weighting_template_and_ngram(self) -> None:
        db = self.server.studio_state.db
        proj_a = db.create_project(name="Alpha")
        proj_b = db.create_project(name="Beta")

        chat_a = db.create_chat(title="Alpha Chat", project_id=proj_a["id"])
        chat_b = db.create_chat(title="Beta Chat", project_id=proj_b["id"])

        db.add_message(chat_id=chat_b["id"], role="user", content="Analyze the memory leak in worker beta")
        time.sleep(0.01)
        db.add_message(chat_id=chat_a["id"], role="user", content="Analyze the memory leak in worker alpha")
        db.add_message(chat_id=chat_a["id"], role="user", content="Please benchmark the tokenizer latency across batch sizes")
        db.add_message(chat_id=chat_a["id"], role="user", content="Review the tokenizer latency histogram carefully")

        st_tpl, _, raw_tpl = _req(
            self.port,
            "POST",
            "/api/prompts",
            {
                "slug": "code-audit",
                "title": "Code Audit",
                "body": "Audit the security boundaries and error handling thoroughly",
            },
        )
        self.assertEqual(st_tpl, 201, raw_tpl)

        # Prefix match prefers current project A over project B.
        q = urllib.parse.quote("Analyze the memory")
        st_a, _, raw_a = _req(
            self.port,
            "GET",
            f"/api/composer/suggest?q={q}&chat_id={chat_a['id']}&project_id={proj_a['id']}&mode=prefix",
        )
        self.assertEqual(st_a, 200, raw_a)
        res_a = json.loads(raw_a)
        self.assertEqual(res_a["mode"], "local")
        self.assertEqual(res_a["source"], "history")
        self.assertIn("worker alpha", res_a["suggestion"])

        # Same prefix in project B resolves to beta.
        st_b, _, raw_b = _req(
            self.port,
            "GET",
            f"/api/composer/suggest?q={q}&chat_id={chat_b['id']}&project_id={proj_b['id']}&mode=prefix",
        )
        self.assertEqual(st_b, 200, raw_b)
        res_b = json.loads(raw_b)
        self.assertEqual(res_b["source"], "history")
        self.assertIn("worker beta", res_b["suggestion"])

        # Template match returns source="template".
        qt = urllib.parse.quote("Audit the security")
        st_t, _, raw_t = _req(self.port, "GET", f"/api/composer/suggest?q={qt}&mode=prefix")
        self.assertEqual(st_t, 200, raw_t)
        res_t = json.loads(raw_t)
        self.assertEqual(res_t["source"], "template")
        self.assertIn("boundaries and error handling", res_t["suggestion"])

        # Mid-sentence 2-gram / 3-gram continuation (not a full prefix match).
        qn = urllib.parse.quote("Check the tokenizer ")
        st_n, _, raw_n = _req(
            self.port,
            "GET",
            f"/api/composer/suggest?q={qn}&chat_id={chat_a['id']}&mode=prefix",
        )
        self.assertEqual(st_n, 200, raw_n)
        res_n = json.loads(raw_n)
        self.assertEqual(res_n["source"], "ngram")
        self.assertTrue(res_n["suggestion"].lower().startswith("latency"))

        # Slash command prefixes never return ghost text.
        qs = urllib.parse.quote("/web")
        st_s, _, raw_s = _req(self.port, "GET", f"/api/composer/suggest?q={qs}&mode=prefix")
        self.assertEqual(st_s, 200, raw_s)
        self.assertEqual(json.loads(raw_s)["suggestion"], "")

        # Local mode performs ZERO calls to engine.
        self.assertEqual(len(self.engine.calls), 0)

    def test_secret_redaction_never_leaks_api_keys_or_tokens(self) -> None:
        db = self.server.studio_state.db
        chat = db.create_chat(title="Secrets Test")
        secret_sk = "sk-proj-ABCDEF1234567890SECRETKEY999"
        secret_ghp = "ghp_1234567890abcdefghijklmnopQRSTUV"
        secret_pw = "SuperSecretPass123!"

        db.add_message(chat_id=chat["id"], role="user", content=f"Configure OpenAI with {secret_sk} for staging")
        db.add_message(chat_id=chat["id"], role="user", content=f"Push using GitHub token {secret_ghp} now")
        db.add_message(chat_id=chat["id"], role="user", content=f"Connect db password={secret_pw} on localhost")

        sug = LocalPromptSuggester(db)
        for prefix in ("Configure OpenAI", "Push using GitHub", "Connect db "):
            suffix, _source = sug.suggest(prefix)
            self.assertNotIn(secret_sk, suffix)
            self.assertNotIn("ABCDEF1234567890", suffix)
            self.assertNotIn(secret_ghp, suffix)
            self.assertNotIn("abcdefghijklmnop", suffix)
            self.assertNotIn(secret_pw, suffix)
            self.assertNotIn("[REDACTED]", suffix)

    def test_hybrid_post_turn_guest_headers_idle_guard_and_empty_composer(self) -> None:
        # Switch to hybrid mode.
        st_m, _, _ = _req(self.port, "POST", "/api/settings/autocomplete", {"mode": "hybrid"})
        self.assertEqual(st_m, 200)

        db = self.server.studio_state.db
        chat = db.create_chat(title="Hybrid Chat")
        chat_id = chat["id"]
        db.add_message(chat_id=chat_id, role="user", content="Explain why the queue stalled")
        db.add_message(chat_id=chat_id, role="assistant", content="The queue stalled because the lock was held.")

        # 1. Idle guard: when engine reports busy, guest suggestion MUST NOT fire.
        self.engine.busy = True
        self.server.studio_state.next_suggester.idle_wait_s = 0.25
        self.assertTrue(self.server.studio_state.next_suggester.schedule(chat_id))
        time.sleep(0.55)
        self.assertEqual(len(self.engine.calls), 0)

        # 2. When engine becomes idle, detached guest request fires with exact KV-safe headers.
        self.engine.busy = False
        self.server.studio_state.next_suggester.idle_wait_s = 2.0
        self.assertTrue(self.server.studio_state.next_suggester.schedule(chat_id))
        self.assertTrue(self.engine.call_event.wait(timeout=4.0), "Expected guest suggestion call")

        call = self.engine.calls[-1]
        hdrs = call["headers"]
        payload = call["payload"]

        self.assertEqual(hdrs.get("x-megaslot-priority"), "background")
        self.assertEqual(hdrs.get("x-megaslot-effort-switch"), "exact")
        self.assertEqual(hdrs.get("x-megaslot-client"), SUGGEST_CLIENT_NAME)
        self.assertNotIn("x-megaslot-session", hdrs)

        self.assertEqual(payload.get("reasoning_effort"), "none")
        self.assertEqual(payload.get("thinking_budget"), 1)
        self.assertEqual(payload.get("max_tokens"), 28)
        self.assertAlmostEqual(float(payload.get("temperature")), 0.2)
        self.assertFalse(payload.get("stream"))
        user_prompt = payload["messages"][0]["content"]
        self.assertLessEqual(len(user_prompt.encode("utf-8")), SUGGEST_MAX_EXCERPT_BYTES)

        # Wait for worker to store suggestion in memory.
        self.assertTrue(
            _wait_until(
                lambda: bool(self.server.studio_state.next_suggester.get_suggestion(chat_id)),
                timeout=3.0,
            )
        )

        # Empty composer query returns the stored post_turn suggestion.
        st_nxt, _, raw_nxt = _req(
            self.port,
            "GET",
            f"/api/composer/suggest?q=&chat_id={chat_id}&mode=next",
        )
        self.assertEqual(st_nxt, 200, raw_nxt)
        nxt = json.loads(raw_nxt)
        self.assertEqual(nxt["mode"], "hybrid")
        self.assertEqual(nxt["source"], "post_turn")
        self.assertEqual(nxt["suggestion"], "Run the unit tests and show any failures")

        # Switching away from hybrid clears stored post-turn suggestion.
        _req(self.port, "POST", "/api/settings/autocomplete", {"mode": "local"})
        st_after, _, raw_after = _req(
            self.port,
            "GET",
            f"/api/composer/suggest?q=&chat_id={chat_id}&mode=next",
        )
        self.assertEqual(st_after, 200)
        self.assertEqual(json.loads(raw_after)["suggestion"], "")

    def test_hybrid_respects_persist_and_compaction_and_queue_guards(self) -> None:
        db = self.server.studio_state.db
        chat = db.create_chat(title="Guard Chat")
        db.add_message(chat_id=chat["id"], role="user", content="Run verification")
        db.add_message(chat_id=chat["id"], role="assistant", content="Still checking.")

        flags = {"persist": True, "compact": False, "queue": False}
        ns = NextPromptSuggester(
            db,
            self.engine.url,
            get_mode_fn=lambda: "hybrid",
            is_idle_fn=lambda: True,
            is_persist_active_fn=lambda: flags["persist"],
            is_compacting_fn=lambda: flags["compact"],
            is_queue_active_fn=lambda: flags["queue"],
            delay_s=0.05,
            idle_wait_s=0.15,
        )
        try:
            for key in ("persist", "compact", "queue"):
                flags["persist"] = key == "persist"
                flags["compact"] = key == "compact"
                flags["queue"] = key == "queue"
                ns.schedule(chat["id"])
                time.sleep(0.28)
                self.assertEqual(len(self.engine.calls), 0, f"Must block guest call while {key} active")
        finally:
            ns.stop(timeout=2.0)

    def test_mode_off_returns_empty_and_zero_engine_calls(self) -> None:
        db = self.server.studio_state.db
        chat = db.create_chat(title="Off Mode Chat")
        db.add_message(chat_id=chat["id"], role="user", content="Hello from offline autocomplete test")
        db.add_message(chat_id=chat["id"], role="assistant", content="Hi there!")

        st_m, _, _ = _req(self.port, "POST", "/api/settings/autocomplete", {"mode": "off"})
        self.assertEqual(st_m, 200)

        for query in ("Hello from", ""):
            q_enc = urllib.parse.quote(query)
            req_mode = "next" if not query else "prefix"
            st, _, raw = _req(
                self.port,
                "GET",
                f"/api/composer/suggest?q={q_enc}&chat_id={chat['id']}&mode={req_mode}",
            )
            self.assertEqual(st, 200, raw)
            data = json.loads(raw)
            self.assertEqual(data, {"suggestion": "", "source": "none", "mode": "off"})

        self.assertFalse(self.server.studio_state.next_suggester.schedule(chat["id"]))
        time.sleep(0.25)
        self.assertEqual(len(self.engine.calls), 0)


if __name__ == "__main__":
    unittest.main()
