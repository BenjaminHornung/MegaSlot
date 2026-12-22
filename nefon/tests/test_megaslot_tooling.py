#!/usr/bin/env python3
"""Pure CPU/offline verification suite for MegaSlot Pillar #4 daily tooling (0% GPU).

Tests:
  1. scripts/megaslot_clm_sync.py
     - Unified diff hunk extraction with up to 12 lines of leading context
     - Binary file & >512 KiB oversized file skipping
     - .gitignore filtering
     - Deleted & emptied file emission (hunks: [] with non-empty rev)
     - Chunking under server 256 KiB raw / 32K token limits
     - Real localhost mock HTTP server receiving POST /v1/clm/ingest_workspace
       with Authorization: Bearer ... and exact JSON schema
     - --best-effort offline exit code 0 (and non-zero without --best-effort)
     - --watch detecting a live file edit and sending only the edited hunk
     - --install-hook installing/updating .git/hooks/post-commit without clobbering
  2. scripts/start_megaslot.ps1
     - PowerShell AST syntax validation (ParseFile) on pwsh and Windows PowerShell 5.1
     - -DryRun and -DryRun -Monitor2 -WatchRepo ... exit 0
     - /mnt/c/... Windows-to-WSL path translation and --gpu-telemetry-file wiring
"""

from __future__ import annotations

import http.server
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
CLM_SYNC_PATH = SCRIPTS_DIR / "megaslot_clm_sync.py"
LAUNCHER_PS1_PATH = SCRIPTS_DIR / "start_megaslot.ps1"


def _load_clm_sync_module():
    spec = importlib.util.spec_from_file_location("megaslot_clm_sync", CLM_SYNC_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "MegaSlot Test")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@megaslot.local")
    env.setdefault("GIT_COMMITTER_NAME", "MegaSlot Test")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@megaslot.local")
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        env=env,
    )


def _init_temp_git_repo(root: Path) -> None:
    _run_git(root, "init")
    _run_git(root, "config", "user.name", "MegaSlot Test")
    _run_git(root, "config", "user.email", "test@megaslot.local")
    _run_git(root, "config", "core.autocrlf", "false")


def _find_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockIngestServer:
    def __init__(self) -> None:
        self.requests: List[Tuple[str, Dict[str, str], Any]] = []
        self.lock = threading.Lock()
        self.event = threading.Event()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    parsed = None
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer.lock:
                    outer.requests.append((self.path, hdrs, parsed))
                    outer.event.set()
                resp = json.dumps(
                    {"ok": True, "queued": True, "scope_id": 1, "tokens": 12, "replaced": 0}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockIngestServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=3.0)

    def wait_for_requests(self, min_count: int = 1, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if len(self.requests) >= min_count:
                    return True
                self.event.clear()
            remaining = max(0.01, min(0.2, deadline - time.monotonic()))
            self.event.wait(timeout=remaining)
        with self.lock:
            return len(self.requests) >= min_count


class TestMegaslotClmSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_clm_sync_module()

    def test_unified_diff_leading_context_and_special_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            _init_temp_git_repo(repo)

            (repo / ".gitignore").write_text("*.ignored\n", encoding="utf-8")
            lines = [f"line_{i:02d} = {i}\n" for i in range(1, 31)]
            (repo / "sample.py").write_text("".join(lines), encoding="utf-8")
            (repo / "to_delete.py").write_text("def gone():\n    return 1\n", encoding="utf-8")
            (repo / "to_empty.py").write_text("def empty_me():\n    return 2\n", encoding="utf-8")
            (repo / "bin.dat").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")
            _run_git(repo, "add", ".")
            _run_git(repo, "commit", "-m", "initial")

            # Edit line 20 in sample.py (19 leading lines -> git diff --unified=12 keeps lines 8..19).
            lines[19] = "line_20 = 2000  # edited\n"
            (repo / "sample.py").write_text("".join(lines), encoding="utf-8")
            (repo / "to_delete.py").unlink()
            (repo / "to_empty.py").write_text("", encoding="utf-8")
            (repo / "bin.dat").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dMOD!")
            (repo / "huge.txt").write_text("A" * (520 * 1024), encoding="utf-8")
            (repo / "secret.ignored").write_text("ignored content\n", encoding="utf-8")
            _run_git(repo, "add", "-A")
            _run_git(repo, "add", "-f", "huge.txt", "secret.ignored")
            _run_git(repo, "commit", "-m", "second")

            repo_root, entries = self.mod.collect_git_diff_entries(repo, context_lines=12)
            self.assertEqual(repo_root.resolve(), repo.resolve())
            by_path = {e.path: e for e in entries}

            # Sample edit has 12 lines of leading context (line_08..line_19) + edited line_20.
            self.assertIn("sample.py", by_path)
            hunk = by_path["sample.py"].hunks[0]
            self.assertTrue(by_path["sample.py"].rev)
            self.assertNotIn("line_07 =", hunk)
            self.assertIn("line_08 = 8\n", hunk)
            self.assertIn("line_19 = 19\n", hunk)
            self.assertIn("line_20 = 2000  # edited\n", hunk)
            self.assertNotIn("line_20 = 20\n", hunk)

            # Deleted & emptied files emit hunks: [] with non-empty rev.
            self.assertIn("to_delete.py", by_path)
            self.assertEqual(by_path["to_delete.py"].hunks, [])
            self.assertTrue(by_path["to_delete.py"].rev)

            self.assertIn("to_empty.py", by_path)
            self.assertEqual(by_path["to_empty.py"].hunks, [])
            self.assertTrue(by_path["to_empty.py"].rev)

            # Binary, >512 KiB, and .gitignore'd files are skipped.
            self.assertNotIn("bin.dat", by_path)
            self.assertNotIn("huge.txt", by_path)
            self.assertNotIn("secret.ignored", by_path)

    def test_files_mode_chunking_under_server_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            big = root / "big.py"
            # ~310 KiB file (> 256 KiB server raw limit, < 512 KiB per-file skip cap).
            content = "".join(f"def fn_{i:04d}(x): return x + {i}  # padding text here\n" for i in range(6000))
            self.assertGreater(len(content.encode("utf-8")), 256 * 1024)
            self.assertLess(len(content.encode("utf-8")), 512 * 1024)
            big.write_text(content, encoding="utf-8")

            entries = self.mod.collect_file_entries([str(big)], workspace_dir=root)
            self.assertEqual(len(entries), 1)

            batches = self.mod.chunk_file_entries(entries)
            self.assertGreater(len(batches), 1)
            reconstructed = ""
            for b in batches:
                raw_bytes = sum(len(h.encode("utf-8")) for e in b for h in e.hunks)
                est_toks = sum(self.mod.estimate_hunk_tokens(h) for e in b for h in e.hunks)
                self.assertLess(raw_bytes, 256 * 1024)
                self.assertLess(est_toks, 32768)
                self.assertLessEqual(len(b), 256)
                for e in b:
                    self.assertEqual(e.rev, entries[0].rev)
                    reconstructed += "".join(e.hunks)
            self.assertEqual(reconstructed, content)

            # Also confirm CLI --dry-run outputs valid JSON list of batches.
            proc = subprocess.run(
                [sys.executable, str(CLM_SYNC_PATH), "--files", str(big), "--repo", str(root), "--dry-run"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payloads = json.loads(proc.stdout)
            self.assertIsInstance(payloads, list)
            self.assertGreater(len(payloads), 1)
            for p in payloads:
                self.assertIn("workspace", p)
                self.assertIn("files", p)

    def test_mock_http_server_auth_and_schema(self) -> None:
        with _MockIngestServer() as srv, tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "hello.cpp"
            f.write_text("int add(int a, int b) {\n    return a + b;\n}\n", encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLM_SYNC_PATH),
                    "--files",
                    str(f),
                    "--repo",
                    str(root),
                    "--workspace",
                    "test-ws",
                    "--url",
                    srv.url,
                    "--api-key",
                    "secret-token-123",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(srv.wait_for_requests(1, timeout=3.0))
            path, hdrs, body = srv.requests[0]
            self.assertEqual(path, "/v1/clm/ingest_workspace")
            self.assertEqual(hdrs.get("authorization"), "Bearer secret-token-123")
            self.assertEqual(hdrs.get("content-type"), "application/json")
            self.assertEqual(body["workspace"], "test-ws")
            self.assertIsInstance(body["files"], list)
            self.assertEqual(len(body["files"]), 1)
            entry = body["files"][0]
            self.assertEqual(entry["path"], "hello.cpp")
            self.assertTrue(isinstance(entry["rev"], str) and len(entry["rev"]) == 64)
            self.assertEqual(entry["hunks"], ["int add(int a, int b) {\n    return a + b;\n}\n"])

    def test_best_effort_offline_exit_code(self) -> None:
        dead_port = _find_unused_port()
        dead_url = f"http://127.0.0.1:{dead_port}"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "a.py"
            f.write_text("x = 1\n", encoding="utf-8")

            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(CLM_SYNC_PATH),
                    "--files",
                    str(f),
                    "--repo",
                    str(root),
                    "--url",
                    dead_url,
                    "--timeout",
                    "1",
                    "--best-effort",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)

            fail_proc = subprocess.run(
                [
                    sys.executable,
                    str(CLM_SYNC_PATH),
                    "--files",
                    str(f),
                    "--repo",
                    str(root),
                    "--url",
                    dead_url,
                    "--timeout",
                    "1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertNotEqual(fail_proc.returncode, 0)

    def test_watch_detects_live_edit_and_sends_only_hunk(self) -> None:
        with _MockIngestServer() as srv, tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "live.py"
            lines = [f"v_{i:02d} = {i}\n" for i in range(1, 51)]
            target.write_text("".join(lines), encoding="utf-8")

            # Add an ignored build/ dir file that watcher must ignore.
            build_dir = root / "build_tmp"
            build_dir.mkdir()
            (build_dir / "gen.py").write_text("ignored = True\n", encoding="utf-8")

            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(CLM_SYNC_PATH),
                    "--watch",
                    str(root),
                    "--interval",
                    "0.1",
                    "--url",
                    srv.url,
                    "--api-key",
                    "watch-key",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                banner = proc.stdout.readline()
                self.assertIn("Watching", banner, f"unexpected banner: {banner!r}")
                self.assertIn("1 files indexed", banner)

                # Wait briefly so filesystem mtime advances cleanly on Windows/NTFS.
                time.sleep(0.15)
                lines[34] = "v_35 = 99999  # live edit\n"
                target.write_text("".join(lines), encoding="utf-8")
                (build_dir / "gen.py").write_text("ignored = False\n", encoding="utf-8")

                self.assertTrue(srv.wait_for_requests(1, timeout=5.0))
                self.assertEqual(len(srv.requests), 1)
                path, hdrs, body = srv.requests[0]
                self.assertEqual(path, "/v1/clm/ingest_workspace")
                self.assertEqual(hdrs.get("authorization"), "Bearer watch-key")
                self.assertEqual(len(body["files"]), 1)
                fentry = body["files"][0]
                self.assertEqual(fentry["path"], "live.py")
                self.assertEqual(len(fentry["hunks"]), 1)
                hk = fentry["hunks"][0]
                self.assertIn("v_35 = 99999  # live edit\n", hk)
                self.assertIn("v_23 = 23\n", hk)  # 12 lines before line 35
                self.assertNotIn("v_01 = 1\n", hk)  # full file NOT re-sent
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

    def test_install_hook_preserves_existing_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            _init_temp_git_repo(repo)
            hook_path = repo / ".git" / "hooks" / "post-commit"
            hook_path.parent.mkdir(parents=True, exist_ok=True)
            hook_path.write_text("#!/bin/sh\necho existing-hook\n", encoding="utf-8", newline="\n")

            for _ in range(2):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(CLM_SYNC_PATH),
                        "--install-hook",
                        str(repo),
                        "--url",
                        "http://127.0.0.1:4481",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            text = hook_path.read_text(encoding="utf-8")
            self.assertIn("echo existing-hook", text)
            self.assertEqual(text.count("# >>> megaslot-clm-sync >>>"), 1)
            self.assertEqual(text.count("# <<< megaslot-clm-sync <<<"), 1)
            self.assertIn("--git-diff", text)
            self.assertIn("--best-effort --timeout 3", text)
            self.assertIn("&)", text)
            self.assertNotIn("MEGASLOT_API_KEY=", text)


class TestStartMegaslotLauncher(unittest.TestCase):
    @staticmethod
    def _available_shells() -> List[str]:
        shells: List[str] = []
        for name in ("pwsh", "powershell"):
            found = shutil.which(name)
            if found:
                shells.append(found)
        return shells

    def test_syntax_and_dry_run(self) -> None:
        shells = self._available_shells()
        self.assertTrue(shells, "Neither pwsh nor powershell found in PATH")

        for shell in shells:
            # 1. PowerShell AST syntax check via Language.Parser::ParseFile.
            parse_cmd = (
                "$t = $null; $e = $null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{LAUNCHER_PS1_PATH}', [ref]$t, [ref]$e); "
                "if ($e -and $e.Count -gt 0) { $e | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
            )
            p_parse = subprocess.run(
                [shell, "-NoProfile", "-Command", parse_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(p_parse.returncode, 0, f"{shell} parse failed: {p_parse.stderr}")

            # 2. Default -DryRun
            p_dry = subprocess.run(
                [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(LAUNCHER_PS1_PATH), "-DryRun"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(p_dry.returncode, 0, f"{shell} dry-run failed: {p_dry.stderr}")
            out = p_dry.stdout
            self.assertIn("UiUrl:            http://127.0.0.1:4481/", out)
            self.assertNotIn("?mode=monitor2", out)
            self.assertIn("TelemetryWslPath: /mnt/", out)
            self.assertIn("--gpu-telemetry-file", out)
            self.assertIn("win_gpu_telemetry_bridge.py", out)
            self.assertIn("--interval 0.5", out)
            self.assertNotIn("--interval-ms", out)
            self.assertIn("StudioUrl:        http://127.0.0.1:4482/", out)
            self.assertIn("megaslot_studio.py", out)
            self.assertIn("--port 4482 --engine-url http://127.0.0.1:4481 --no-gpu-bridge", out)
            self.assertIn("ClmWatcherCommand: (disabled)", out)
            self.assertIn("--mslot-cache", out)
            self.assertIn("/home/hornung/AI/nemochonk/cache/", out)
            self.assertIn("mkdir -p '/home/hornung/AI/nemochonk/cache/'", out)
            ps1_src = Path(LAUNCHER_PS1_PATH).read_text(encoding="utf-8")
            self.assertIn('"bash", "-c"', ps1_src)
            self.assertIn("config.json", ps1_src)
            self.assertIn("*.safetensors", ps1_src)
            self.assertIn("num_nextn_predict_layers", ps1_src)
            self.assertNotIn('"bash", "-lc"', ps1_src.split("$BashParts")[0])
            if "Core-v6" in out:
                self.assertNotIn("--mtp", out)
            self.assertIn("HIP_VISIBLE_DEVICES='1'", out)

            p_noms = subprocess.run(
                [
                    shell,
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(LAUNCHER_PS1_PATH),
                    "-DryRun",
                    "-NoMslotCache",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(p_noms.returncode, 0, f"{shell} no-mslot dry-run failed: {p_noms.stderr}")
            self.assertNotIn("--mslot-cache", p_noms.stdout)

            # 2b. -DryRun -Studio -StudioPort 4490 and -DryRun -NoStudio
            p_studio = subprocess.run(
                [
                    shell,
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(LAUNCHER_PS1_PATH),
                    "-DryRun",
                    "-Studio",
                    "-StudioPort",
                    "4490",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(p_studio.returncode, 0, f"{shell} studio dry-run failed: {p_studio.stderr}")
            self.assertIn("UiUrl:            http://127.0.0.1:4490/", p_studio.stdout)
            self.assertIn("StudioUrl:        http://127.0.0.1:4490/", p_studio.stdout)
            self.assertIn("--port 4490 --engine-url http://127.0.0.1:4481", p_studio.stdout)

            p_nostudio = subprocess.run(
                [
                    shell,
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(LAUNCHER_PS1_PATH),
                    "-DryRun",
                    "-NoStudio",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(p_nostudio.returncode, 0, f"{shell} nostudio dry-run failed: {p_nostudio.stderr}")
            self.assertIn("StudioUrl:        (disabled)", p_nostudio.stdout)
            self.assertIn("StudioCommand:    (disabled)", p_nostudio.stdout)

            # 3. -DryRun -Monitor2 -WatchRepo C:\AI\pr-worktrees\feat-nemochonk
            p_mon = subprocess.run(
                [
                    shell,
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(LAUNCHER_PS1_PATH),
                    "-DryRun",
                    "-Monitor2",
                    "-WatchRepo",
                    str(REPO_ROOT),
                    "-MslotCache",
                    "/tmp/test.mslot",
                    "-HipVisibleDevices",
                    "",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(p_mon.returncode, 0, f"{shell} monitor2 dry-run failed: {p_mon.stderr}")
            out2 = p_mon.stdout
            self.assertIn("http://127.0.0.1:4481/?mode=monitor2", out2)
            self.assertIn("megaslot_clm_sync.py", out2)
            self.assertIn("--watch", out2)
            self.assertIn("--mslot-cache", out2)
            self.assertIn("HipVisibleDev:    (inherit)", out2)
            self.assertNotIn("export HIP_VISIBLE_DEVICES=", out2)
            self.assertIn("/mnt/", out2)
            self.assertIn("--gpu-telemetry-file", out2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
