#!/usr/bin/env python3
"""Zero-dependency workspace -> .clm hunk sync client for MegaSlot.

Posts changed source hunks (with up to 12 lines of leading context) to
POST /v1/clm/ingest_workspace so the server's 2-tier .clm sidecar stays warm
with draft-only edits, raw + JSON-escaped.

Modes:
  --git-diff (default)   Sync HEAD~1..HEAD (or --staged, --working-tree, --range).
  --files <f1> ...       Ingest specific edited files (chunked cleanly under limits).
  --watch <dir>          Pure-Python polling watcher sending live unified diff hunks.
  --install-hook <repo>  Install/update a non-blocking .git/hooks/post-commit hook.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_URL = "http://127.0.0.1:4481"
INGEST_ENDPOINT_PATH = "/v1/clm/ingest_workspace"

# Server-side safe ceilings from nefon/include/nemochonk_http_server.hpp:
#   kClmIngestMaxFiles    = 256
#   kClmIngestMaxRawBytes = 256 * 1024
#   kClmIngestMaxTokens   = 32768  (raw + JSON-escaped tokens combined)
SERVER_MAX_FILES = 256
SERVER_MAX_RAW_BYTES = 256 * 1024
SERVER_MAX_TOKENS = 32768

# Conservative client chunk limits leaving headroom under the server ceilings.
DEFAULT_MAX_FILE_BYTES = 512 * 1024
DEFAULT_MAX_RAW_BYTES = 240 * 1024
DEFAULT_MAX_EST_TOKENS = 28000
DEFAULT_CONTEXT_LINES = 12
DEFAULT_WATCH_INTERVAL = 2.0
DEFAULT_TIMEOUT_SEC = 10.0

WATCH_EXTENSIONS = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cu",
        ".cuh",
        ".h",
        ".hpp",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".rs",
        ".go",
        ".cs",
        ".md",
        ".json",
        ".yaml",
        ".yml",
        ".sql",
        ".html",
        ".css",
        ".sh",
        ".ps1",
    }
)

SKIP_DIR_NAMES = frozenset({".git", "node_modules", "target", "__pycache__", ".venv"})

HOOK_BEGIN_MARKER = "# >>> megaslot-clm-sync >>>"
HOOK_END_MARKER = "# <<< megaslot-clm-sync <<<"

EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


@dataclass
class FileEntry:
    path: str
    rev: str
    hunks: List[str]


def _normalize_rel_path(path_str: str) -> str:
    return path_str.replace("\\", "/").lstrip("./") if path_str.startswith("./") else path_str.replace("\\", "/")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_skipped_dir(name: str) -> bool:
    return name in SKIP_DIR_NAMES or name.startswith("build")


def _looks_binary_bytes(data: bytes) -> bool:
    if not data:
        return False
    sample = data[:8192]
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        # Tolerate truncated multi-byte UTF-8 sequence at the 8192-byte cut boundary.
        try:
            data.decode("utf-8")
            return False
        except UnicodeDecodeError:
            return True


def clm_json_escape(raw: str) -> str:
    """Matches hf::nemochonk::clm_json_escape() byte-for-byte."""
    out: List[str] = []
    for ch in raw:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _estimate_single_tokens(text: str) -> int:
    """Conservative zero-dep token count upper bound for BPE/Tekken tokenizers."""
    if not text:
        return 0
    tokens = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        o = ord(ch)
        if o >= 0x80:
            tokens += len(ch.encode("utf-8"))
            i += 1
        elif ch.isalnum() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            # ~3 chars/token conservatively bounds identifiers and numeric literals.
            tokens += max(1, (j - i + 2) // 3)
            i = j
        elif ch in " \t":
            j = i + 1
            while j < n and text[j] in " \t":
                j += 1
            tokens += max(1, (j - i + 3) // 4)
            i = j
        else:
            tokens += 1
            i += 1
    return tokens


def estimate_hunk_tokens(raw: str) -> int:
    """Conservative estimate of raw_ids + json_escaped_ids counted by the server."""
    esc = clm_json_escape(raw)
    return _estimate_single_tokens(raw) + _estimate_single_tokens(esc)


def _split_long_line_utf8(line: str, max_raw_bytes: int, max_est_tokens: int) -> List[str]:
    pieces: List[str] = []
    if not line:
        return pieces
    # Fast path
    if len(line.encode("utf-8")) <= max_raw_bytes and estimate_hunk_tokens(line) <= max_est_tokens:
        return [line]

    cur: List[str] = []
    cur_bytes = 0
    cur_toks = 0
    for ch in line:
        ch_b = len(ch.encode("utf-8"))
        ch_t = max(1, estimate_hunk_tokens(ch))
        if cur and (cur_bytes + ch_b > max_raw_bytes or cur_toks + ch_t > max_est_tokens):
            pieces.append("".join(cur))
            cur = [ch]
            cur_bytes = ch_b
            cur_toks = ch_t
        else:
            cur.append(ch)
            cur_bytes += ch_b
            cur_toks += ch_t
    if cur:
        pieces.append("".join(cur))
    return pieces


def split_hunk_to_limits(text: str, max_raw_bytes: int, max_est_tokens: int) -> List[str]:
    """Splits a single oversized hunk on line boundaries (and codepoints if needed)."""
    if not text:
        return []
    if len(text.encode("utf-8")) <= max_raw_bytes and estimate_hunk_tokens(text) <= max_est_tokens:
        return [text]

    parts: List[str] = []
    cur_lines: List[str] = []
    cur_bytes = 0
    cur_toks = 0

    for line in text.splitlines(keepends=True):
        lb = len(line.encode("utf-8"))
        lt = estimate_hunk_tokens(line)
        if lb > max_raw_bytes or lt > max_est_tokens:
            if cur_lines:
                parts.append("".join(cur_lines))
                cur_lines = []
                cur_bytes = 0
                cur_toks = 0
            parts.extend(_split_long_line_utf8(line, max_raw_bytes, max_est_tokens))
            continue
        if cur_lines and (cur_bytes + lb > max_raw_bytes or cur_toks + lt > max_est_tokens):
            parts.append("".join(cur_lines))
            cur_lines = [line]
            cur_bytes = lb
            cur_toks = lt
        else:
            cur_lines.append(line)
            cur_bytes += lb
            cur_toks += lt
    if cur_lines:
        parts.append("".join(cur_lines))
    return [p for p in parts if p]


def chunk_file_entries(
    entries: Sequence[FileEntry],
    max_raw_bytes: int = DEFAULT_MAX_RAW_BYTES,
    max_est_tokens: int = DEFAULT_MAX_EST_TOKENS,
    max_files: int = SERVER_MAX_FILES,
) -> List[List[FileEntry]]:
    """Packs FileEntry objects into POST batches respecting byte, token, and file limits."""
    safe_raw = max(1, min(max_raw_bytes, SERVER_MAX_RAW_BYTES))
    safe_toks = max(1, min(max_est_tokens, SERVER_MAX_TOKENS))
    safe_files = max(1, min(max_files, SERVER_MAX_FILES))

    batches: List[List[FileEntry]] = []
    cur_batch: List[FileEntry] = []
    cur_bytes = 0
    cur_toks = 0

    def flush_batch() -> None:
        nonlocal cur_batch, cur_bytes, cur_toks
        if cur_batch:
            batches.append(cur_batch)
            cur_batch = []
            cur_bytes = 0
            cur_toks = 0

    for entry in entries:
        if not entry.hunks:
            if len(cur_batch) >= safe_files:
                flush_batch()
            cur_batch.append(FileEntry(path=entry.path, rev=entry.rev, hunks=[]))
            continue

        split_hunks: List[str] = []
        for hk in entry.hunks:
            if hk:
                split_hunks.extend(split_hunk_to_limits(hk, safe_raw, safe_toks))

        if not split_hunks:
            if len(cur_batch) >= safe_files:
                flush_batch()
            cur_batch.append(FileEntry(path=entry.path, rev=entry.rev, hunks=[]))
            continue

        cur_file_hunks: List[str] = []

        def flush_file_part() -> None:
            nonlocal cur_file_hunks
            if cur_file_hunks:
                cur_batch.append(FileEntry(path=entry.path, rev=entry.rev, hunks=cur_file_hunks))
                cur_file_hunks = []

        for hk in split_hunks:
            hb = len(hk.encode("utf-8"))
            ht = estimate_hunk_tokens(hk)
            need_new_file_slot = len(cur_file_hunks) == 0 and len(cur_batch) >= safe_files
            if need_new_file_slot or (
                (cur_batch or cur_file_hunks)
                and (cur_bytes + hb > safe_raw or cur_toks + ht > safe_toks)
            ):
                flush_file_part()
                flush_batch()
            cur_file_hunks.append(hk)
            cur_bytes += hb
            cur_toks += ht

        flush_file_part()

    flush_batch()
    return batches


def _unquote_git_path(raw: str) -> str:
    """Decodes git's C-quoted paths (e.g. \"dir/my file.py\")."""
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        out = bytearray()
        i = 0
        n = len(inner)
        esc_map = {
            "n": 0x0A,
            "r": 0x0D,
            "t": 0x09,
            "b": 0x08,
            "f": 0x0C,
            "\\": 0x5C,
            '"': 0x22,
        }
        while i < n:
            if inner[i] == "\\" and i + 1 < n:
                nxt = inner[i + 1]
                if nxt in "01234567" and i + 3 < n and all(c in "01234567" for c in inner[i + 1 : i + 4]):
                    out.append(int(inner[i + 1 : i + 4], 8))
                    i += 4
                elif nxt in esc_map:
                    out.append(esc_map[nxt])
                    i += 2
                else:
                    out.extend(nxt.encode("utf-8"))
                    i += 2
            else:
                out.extend(inner[i].encode("utf-8"))
                i += 1
        return out.decode("utf-8", errors="replace")
    return s


def _strip_git_prefix(path: str, prefix: str) -> str:
    p = _unquote_git_path(path)
    if p.startswith(prefix):
        p = p[len(prefix) :]
    return _normalize_rel_path(p)


def _parse_diff_git_paths(header_line: str) -> Tuple[Optional[str], Optional[str]]:
    rest = header_line[len("diff --git ") :]
    # Quoted form(s): "a/..." "b/..."
    if rest.startswith('"'):
        m = re.match(r'^("(?:\\.|[^"])*")\s+("(?:\\.|[^"])*"|\S+)$', rest)
        if m:
            return _strip_git_prefix(m.group(1), "a/"), _strip_git_prefix(m.group(2), "b/")
    m_b_quoted = re.match(r'^(\S+)\s+("(?:\\.|[^"])*")$', rest)
    if m_b_quoted:
        return _strip_git_prefix(m_b_quoted.group(1), "a/"), _strip_git_prefix(m_b_quoted.group(2), "b/")
    # Unquoted fallback: split around " b/" when paths do not contain literal " b/".
    if " b/" in rest:
        left, right = rest.rsplit(" b/", 1)
        if left.startswith("a/"):
            return _normalize_rel_path(left[2:]), _normalize_rel_path(right)
    parts = rest.split(" ", 1)
    if len(parts) == 2:
        return _strip_git_prefix(parts[0], "a/"), _strip_git_prefix(parts[1], "b/")
    return None, None


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_INDEX_RE = re.compile(r"^index ([0-9a-fA-F]+)\.\.([0-9a-fA-F]+)")
_ALL_ZERO_RE = re.compile(r"^0+$")


def parse_unified_diff(
    diff_text: str,
    context_lines: int = DEFAULT_CONTEXT_LINES,
    default_deleted_rev: str = "deleted",
) -> List[FileEntry]:
    """Parses unified diff text into per-file FileEntry objects with leading context.

    For each hunk, emits clean post-image code lines (context ' ' + added '+')
    keeping up to `context_lines` lines of leading context before the first edit.
    Deleted files, binary files are skipped (binary) or emitted as hunks=[] (deleted).
    """
    diff_text = diff_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = diff_text.splitlines(keepends=True)
    sections: List[List[str]] = []
    cur_sec: List[str] = []

    for line in lines:
        if line.startswith("diff --git "):
            if cur_sec:
                sections.append(cur_sec)
            cur_sec = [line]
        elif line.startswith("--- ") and not cur_sec:
            cur_sec = [line]
        elif line.startswith("--- ") and cur_sec and cur_sec[0].startswith("--- ") and any(
            l.startswith("@@ ") for l in cur_sec
        ):
            sections.append(cur_sec)
            cur_sec = [line]
        else:
            cur_sec.append(line)
    if cur_sec:
        sections.append(cur_sec)

    entries: List[FileEntry] = []
    for sec in sections:
        if not sec:
            continue
        old_path: Optional[str] = None
        new_path: Optional[str] = None
        old_blob = ""
        new_blob = ""
        is_deleted = False
        is_binary = False
        rename_from: Optional[str] = None
        rename_to: Optional[str] = None
        hunks: List[str] = []
        in_hunk = False
        hunk_entries: List[Tuple[str, str]] = []  # (tag: ' '|'+'|'-', line_without_prefix)

        def flush_hunk() -> None:
            nonlocal hunk_entries
            if not hunk_entries:
                return
            # Find first edited line so we keep at most `context_lines` leading context lines.
            first_edit_idx: Optional[int] = None
            for idx, (tag, _) in enumerate(hunk_entries):
                if tag in ("+", "-"):
                    first_edit_idx = idx
                    break
            if first_edit_idx is None:
                start_idx = max(0, len(hunk_entries) - context_lines)
            else:
                start_idx = max(0, first_edit_idx - context_lines)

            kept_lines = [text for (tag, text) in hunk_entries[start_idx:] if tag in (" ", "+")]
            if kept_lines:
                hunks.append("".join(kept_lines))
            hunk_entries = []

        for raw_line in sec:
            stripped_nl = raw_line.rstrip("\r\n")
            if raw_line.startswith("diff --git "):
                old_path, new_path = _parse_diff_git_paths(stripped_nl)
                in_hunk = False
                continue
            if not in_hunk:
                if stripped_nl.startswith("deleted file mode"):
                    is_deleted = True
                    continue
                if stripped_nl.startswith("rename from "):
                    rename_from = _normalize_rel_path(_unquote_git_path(stripped_nl[len("rename from ") :]))
                    continue
                if stripped_nl.startswith("rename to "):
                    rename_to = _normalize_rel_path(_unquote_git_path(stripped_nl[len("rename to ") :]))
                    continue
                if stripped_nl == "GIT binary patch" or (
                    stripped_nl.startswith("Binary files ") and stripped_nl.endswith(" differ")
                ):
                    is_binary = True
                    continue
                m_idx = _INDEX_RE.match(stripped_nl)
                if m_idx:
                    old_blob, new_blob = m_idx.group(1), m_idx.group(2)
                    if _ALL_ZERO_RE.match(new_blob):
                        is_deleted = True
                    continue
                if stripped_nl.startswith("--- "):
                    p_raw = stripped_nl[4:].split("\t", 1)[0]
                    if p_raw != "/dev/null":
                        old_path = _strip_git_prefix(p_raw, "a/")
                    continue
                if stripped_nl.startswith("+++ "):
                    p_raw = stripped_nl[4:].split("\t", 1)[0]
                    if p_raw == "/dev/null":
                        is_deleted = True
                    else:
                        new_path = _strip_git_prefix(p_raw, "b/")
                    continue
            if _HUNK_HEADER_RE.match(stripped_nl):
                flush_hunk()
                in_hunk = True
                continue
            if in_hunk:
                if stripped_nl.startswith("\\ No newline at end of file"):
                    continue
                if raw_line.startswith(" "):
                    hunk_entries.append((" ", raw_line[1:]))
                elif raw_line.startswith("+"):
                    hunk_entries.append(("+", raw_line[1:]))
                elif raw_line.startswith("-"):
                    hunk_entries.append(("-", raw_line[1:]))
                else:
                    # Unknown line terminates current hunk (e.g. git footer or next header).
                    flush_hunk()
                    in_hunk = False

        flush_hunk()

        if rename_from and rename_to and rename_from != rename_to:
            # Clear stale drafts registered under the previous path.
            entries.append(FileEntry(path=rename_from, rev=f"deleted:{old_blob or default_deleted_rev}", hunks=[]))

        if is_binary:
            continue

        target_path = rename_to or new_path or old_path
        if not target_path:
            continue

        if is_deleted:
            del_path = old_path or target_path
            rev = f"deleted:{old_blob}" if old_blob and not _ALL_ZERO_RE.match(old_blob) else default_deleted_rev
            entries.append(FileEntry(path=del_path, rev=rev, hunks=[]))
            continue

        if hunks:
            if new_blob and not _ALL_ZERO_RE.match(new_blob):
                rev = new_blob
            else:
                rev = _sha256_hex("".join(hunks).encode("utf-8"))[:16]
            entries.append(FileEntry(path=target_path, rev=rev, hunks=hunks))
        else:
            # File had a diff header + deletion-only hunk leaving no post-image lines (emptied).
            if old_blob or new_blob:
                rev = new_blob if (new_blob and not _ALL_ZERO_RE.match(new_blob)) else _sha256_hex(b"")[:16]
                entries.append(FileEntry(path=target_path, rev=rev, hunks=[]))

    return entries


def _run_git(repo_dir: Path, args: Sequence[str], stdin_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def _resolve_repo_root(repo_hint: Path) -> Optional[Path]:
    res = _run_git(repo_hint, ["rev-parse", "--show-toplevel"])
    if res.returncode != 0:
        return None
    text = res.stdout.decode("utf-8", errors="replace").strip()
    return Path(text) if text else None


def _filter_gitignored(repo_root: Optional[Path], rel_paths: Sequence[str]) -> set:
    if repo_root is None or not rel_paths:
        return set()
    payload = ("\0".join(rel_paths) + "\0").encode("utf-8")
    res = _run_git(repo_root, ["check-ignore", "--no-index", "--stdin", "-z"], stdin_bytes=payload)
    if res.returncode not in (0, 1):
        return set()
    ignored: set = set()
    for raw in res.stdout.split(b"\x00"):
        if raw:
            ignored.add(_normalize_rel_path(raw.decode("utf-8", errors="replace")))
    return ignored


def collect_git_diff_entries(
    repo_dir: Path,
    staged: bool = False,
    working_tree: bool = False,
    diff_range: str = "",
    context_lines: int = DEFAULT_CONTEXT_LINES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> Tuple[Path, List[FileEntry]]:
    repo_root = _resolve_repo_root(repo_dir)
    if repo_root is None:
        raise RuntimeError(f"Not a git repository: {repo_dir}")

    head_sha = ""
    hr = _run_git(repo_root, ["rev-parse", "--short=12", "HEAD"])
    if hr.returncode == 0:
        head_sha = hr.stdout.decode("utf-8", errors="replace").strip()
    deleted_rev_default = f"deleted:{head_sha}" if head_sha else "deleted"

    base_flags = ["--unified=" + str(max(0, context_lines)), "--no-color", "--no-ext-diff", "--find-renames"]
    if staged:
        res = _run_git(repo_root, ["diff", "--cached", *base_flags])
    elif working_tree:
        res = _run_git(repo_root, ["diff", *base_flags])
    elif diff_range:
        res = _run_git(repo_root, ["diff", diff_range, *base_flags])
    else:
        has_parent = _run_git(repo_root, ["rev-parse", "--verify", "HEAD~1"]).returncode == 0
        if has_parent:
            res = _run_git(repo_root, ["diff", "HEAD~1..HEAD", *base_flags])
        else:
            res = _run_git(repo_root, ["diff", EMPTY_TREE_SHA, "HEAD", *base_flags])

    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff failed (rc={res.returncode}): {err}")

    diff_text = res.stdout.decode("utf-8", errors="replace")
    parsed = parse_unified_diff(diff_text, context_lines=context_lines, default_deleted_rev=deleted_rev_default)
    if not parsed:
        return repo_root, []

    ignored = _filter_gitignored(repo_root, [e.path for e in parsed])
    filtered: List[FileEntry] = []
    for entry in parsed:
        if entry.path in ignored:
            continue
        is_deletion = entry.rev.startswith("deleted") and not entry.hunks
        disk_path = repo_root / entry.path
        if not is_deletion and disk_path.is_file():
            try:
                sz = disk_path.stat().st_size
            except OSError:
                sz = 0
            if sz > max_file_bytes:
                continue
            if sz == 0 and entry.hunks:
                # Working file has since been emptied.
                filtered.append(FileEntry(path=entry.path, rev=_sha256_hex(b""), hunks=[]))
                continue
            if sz == 0:
                filtered.append(FileEntry(path=entry.path, rev=_sha256_hex(b""), hunks=[]))
                continue
            # Double-check content for binary bytes (and compute SHA-256 rev for working-tree).
            try:
                content = disk_path.read_bytes()
            except OSError:
                content = None
            if content is not None:
                if _looks_binary_bytes(content):
                    continue
                if working_tree:
                    entry = FileEntry(path=entry.path, rev=_sha256_hex(content), hunks=entry.hunks)
        elif not is_deletion:
            # Check raw hunk size fallback (e.g. historical commit range where file moved/deleted later).
            if sum(len(h.encode("utf-8")) for h in entry.hunks) > max_file_bytes:
                continue
        filtered.append(entry)

    return repo_root, filtered


def _rel_path_for_entry(file_path: Path, base_dir: Path) -> str:
    try:
        return _normalize_rel_path(str(file_path.resolve().relative_to(base_dir.resolve())))
    except ValueError:
        return _normalize_rel_path(file_path.name)


def collect_file_entries(
    paths: Sequence[str],
    workspace_dir: Path,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> List[FileEntry]:
    repo_root = _resolve_repo_root(workspace_dir)
    resolved_items: List[Tuple[Path, str]] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_absolute():
            p = workspace_dir / p
        p_res = p.resolve()
        if not p_res.exists():
            print(f"[clm-sync] Skipping missing file: {raw}", file=sys.stderr)
            continue
        if not p_res.is_file():
            print(f"[clm-sync] Skipping non-file path: {raw}", file=sys.stderr)
            continue
        rel = _rel_path_for_entry(p_res, repo_root if repo_root else workspace_dir)
        resolved_items.append((p_res, rel))

    ignored = _filter_gitignored(repo_root, [rel for _, rel in resolved_items])
    entries: List[FileEntry] = []
    for p_res, rel in resolved_items:
        if rel in ignored:
            continue
        try:
            st = p_res.stat()
        except OSError:
            continue
        if st.st_size > max_file_bytes:
            print(f"[clm-sync] Skipping oversized file ({st.st_size} B > {max_file_bytes} B): {rel}", file=sys.stderr)
            continue
        try:
            data = p_res.read_bytes()
        except OSError as exc:
            print(f"[clm-sync] Could not read {rel}: {exc}", file=sys.stderr)
            continue
        if _looks_binary_bytes(data):
            print(f"[clm-sync] Skipping binary file: {rel}", file=sys.stderr)
            continue
        rev = _sha256_hex(data)
        if not data:
            entries.append(FileEntry(path=rel, rev=rev, hunks=[]))
        else:
            text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
            entries.append(FileEntry(path=rel, rev=rev, hunks=[text]))
    return entries


def build_payload(workspace: str, batch: Sequence[FileEntry]) -> Dict[str, object]:
    return {
        "workspace": workspace,
        "files": [{"path": e.path, "rev": e.rev, "hunks": e.hunks} for e in batch],
    }


def post_ingest_batch(
    url: str,
    payload: Dict[str, object],
    api_key: str = "",
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> Tuple[int, str]:
    endpoint = url.rstrip("/") + INGEST_ENDPOINT_PATH
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.getcode()), resp.read().decode("utf-8", errors="replace")


def emit_batches(
    workspace: str,
    entries: Sequence[FileEntry],
    url: str,
    api_key: str,
    dry_run: bool,
    best_effort: bool,
    timeout: float,
    max_raw_bytes: int,
    max_est_tokens: int,
    max_files: int,
) -> int:
    batches = chunk_file_entries(
        entries,
        max_raw_bytes=max_raw_bytes,
        max_est_tokens=max_est_tokens,
        max_files=max_files,
    )
    if dry_run:
        payloads = [build_payload(workspace, b) for b in batches]
        if not payloads:
            print(json.dumps({"workspace": workspace, "files": []}, indent=2))
        elif len(payloads) == 1:
            print(json.dumps(payloads[0], indent=2))
        else:
            print(json.dumps(payloads, indent=2))
        return 0

    if not batches:
        return 0

    for idx, batch in enumerate(batches, 1):
        payload = build_payload(workspace, batch)
        try:
            code, resp_text = post_ingest_batch(url, payload, api_key=api_key, timeout=timeout)
            if code < 200 or code >= 300:
                msg = f"[clm-sync] HTTP {code} on batch {idx}/{len(batches)}: {resp_text.strip()}"
                print(msg, file=sys.stderr)
                if not best_effort:
                    return 1
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            msg = f"[clm-sync] POST failed on batch {idx}/{len(batches)} ({url}): {exc}"
            print(msg, file=sys.stderr)
            if best_effort:
                return 0
            return 1
    return 0


def _scan_watch_tree(
    watch_dir: Path,
    repo_root: Optional[Path],
    ignore_cache: Dict[str, bool],
) -> Dict[str, Tuple[Path, int, int]]:
    found: Dict[str, Tuple[Path, int, int]] = {}
    candidates: List[Tuple[str, Path, int, int]] = []
    unchecked_rels: List[str] = []

    for dirpath, dirnames, filenames in os.walk(watch_dir):
        dirnames[:] = sorted(d for d in dirnames if not _is_skipped_dir(d))
        dp = Path(dirpath)
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in WATCH_EXTENSIONS:
                continue
            full = dp / fname
            try:
                st = full.stat()
            except OSError:
                continue
            rel = _rel_path_for_entry(full, repo_root if repo_root else watch_dir)
            if rel in ignore_cache:
                if ignore_cache[rel]:
                    continue
            elif repo_root is not None:
                unchecked_rels.append(rel)
            candidates.append((rel, full, st.st_mtime_ns, st.st_size))

    if repo_root is not None and unchecked_rels:
        ignored_now = _filter_gitignored(repo_root, unchecked_rels)
        for r in unchecked_rels:
            ignore_cache[r] = r in ignored_now

    for rel, full, mtime_ns, size in candidates:
        if ignore_cache.get(rel, False):
            continue
        found[rel] = (full, mtime_ns, size)
    return found


def watch_directory(
    watch_dir: Path,
    workspace: str,
    url: str,
    api_key: str,
    interval: float,
    context_lines: int,
    max_file_bytes: int,
    max_raw_bytes: int,
    max_est_tokens: int,
    max_files: int,
    timeout: float,
    dry_run: bool,
    best_effort: bool,
) -> int:
    root = watch_dir.resolve()
    if not root.is_dir():
        print(f"[clm-sync] Watch directory does not exist: {watch_dir}", file=sys.stderr)
        return 1

    repo_root = _resolve_repo_root(root)
    ignore_cache: Dict[str, bool] = {}
    meta: Dict[str, Tuple[int, int]] = {}
    snapshots: Dict[str, List[str]] = {}
    revs: Dict[str, str] = {}

    initial = _scan_watch_tree(root, repo_root, ignore_cache)
    for rel, (full, mtime_ns, size) in initial.items():
        meta[rel] = (mtime_ns, size)
        if size > max_file_bytes:
            continue
        try:
            data = full.read_bytes()
        except OSError:
            continue
        if _looks_binary_bytes(data):
            continue
        revs[rel] = _sha256_hex(data)
        norm_text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n") if data else ""
        snapshots[rel] = norm_text.splitlines(keepends=True) if norm_text else []

    poll_interval = max(0.1, float(interval))
    print(
        f"[clm-sync] Watching {root} ({len(meta)} files indexed, interval={poll_interval:.2f}s) -> {url}",
        flush=True,
    )

    try:
        while True:
            time.sleep(poll_interval)
            current = _scan_watch_tree(root, repo_root, ignore_cache)
            changed_entries: List[FileEntry] = []

            # Deleted files
            for rel in sorted(list(meta.keys())):
                if rel not in current:
                    prev_rev = revs.pop(rel, _sha256_hex(rel.encode("utf-8"))[:16])
                    snapshots.pop(rel, None)
                    meta.pop(rel, None)
                    changed_entries.append(FileEntry(path=rel, rev=f"deleted:{prev_rev[:16]}", hunks=[]))

            # Added / modified files
            for rel, (full, mtime_ns, size) in sorted(current.items()):
                prev_meta = meta.get(rel)
                if prev_meta == (mtime_ns, size):
                    continue
                meta[rel] = (mtime_ns, size)
                if size > max_file_bytes:
                    snapshots.pop(rel, None)
                    revs.pop(rel, None)
                    continue
                try:
                    data = full.read_bytes()
                except OSError:
                    continue
                if _looks_binary_bytes(data):
                    snapshots.pop(rel, None)
                    revs.pop(rel, None)
                    continue
                new_rev = _sha256_hex(data)
                if revs.get(rel) == new_rev:
                    continue
                new_text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n") if data else ""
                new_lines = new_text.splitlines(keepends=True) if new_text else []
                old_lines = snapshots.get(rel)
                snapshots[rel] = new_lines
                revs[rel] = new_rev

                if not new_text:
                    changed_entries.append(FileEntry(path=rel, rev=new_rev, hunks=[]))
                elif old_lines is None:
                    changed_entries.append(FileEntry(path=rel, rev=new_rev, hunks=[new_text]))
                else:
                    diff_text = "".join(
                        difflib.unified_diff(
                            old_lines,
                            new_lines,
                            fromfile=f"a/{rel}",
                            tofile=f"b/{rel}",
                            n=max(0, context_lines),
                        )
                    )
                    parsed = parse_unified_diff(
                        diff_text,
                        context_lines=context_lines,
                        default_deleted_rev=f"deleted:{new_rev[:16]}",
                    )
                    if parsed:
                        for pe in parsed:
                            changed_entries.append(FileEntry(path=rel, rev=new_rev, hunks=pe.hunks))

            if changed_entries:
                rc = emit_batches(
                    workspace=workspace,
                    entries=changed_entries,
                    url=url,
                    api_key=api_key,
                    dry_run=dry_run,
                    best_effort=True if not dry_run else best_effort,
                    timeout=timeout,
                    max_raw_bytes=max_raw_bytes,
                    max_est_tokens=max_est_tokens,
                    max_files=max_files,
                )
                if rc == 0 and not dry_run:
                    print(f"[clm-sync] Synced {len(changed_entries)} updated file(s).", flush=True)
    except KeyboardInterrupt:
        return 0


def _sh_single_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def install_post_commit_hook(repo_dir: Path, url: str) -> Path:
    repo_root = _resolve_repo_root(repo_dir)
    if repo_root is None:
        raise RuntimeError(f"Not a git repository: {repo_dir}")

    hooks_res = _run_git(repo_root, ["rev-parse", "--git-path", "hooks"])
    if hooks_res.returncode == 0 and hooks_res.stdout.strip():
        raw_hooks = Path(hooks_res.stdout.decode("utf-8", errors="replace").strip())
        hooks_dir = raw_hooks if raw_hooks.is_absolute() else (repo_root / raw_hooks)
    else:
        hooks_dir = repo_root / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "post-commit"

    script_posix = Path(__file__).resolve().as_posix()
    repo_posix = repo_root.resolve().as_posix()
    py_posix = Path(sys.executable).resolve().as_posix() if sys.executable else ""

    lines = [
        HOOK_BEGIN_MARKER,
        f"_MS_PY={_sh_single_quote(py_posix)}",
        'if [ -z "$_MS_PY" ] || [ ! -x "$_MS_PY" ]; then',
        "  if command -v python >/dev/null 2>&1; then _MS_PY=python;",
        "  elif command -v python3 >/dev/null 2>&1; then _MS_PY=python3;",
        '  else _MS_PY=""; fi',
        "fi",
        'if [ -n "$_MS_PY" ]; then',
        (
            f'  ("$_MS_PY" {_sh_single_quote(script_posix)} --git-diff '
            f"--repo {_sh_single_quote(repo_posix)} --url {_sh_single_quote(url)} "
            "--best-effort --timeout 3 </dev/null >/dev/null 2>&1 &)"
        ),
        "fi",
        HOOK_END_MARKER,
    ]
    block = "\n".join(lines) + "\n"

    if hook_path.exists():
        existing = hook_path.read_text(encoding="utf-8", errors="replace")
        pattern = re.compile(
            re.escape(HOOK_BEGIN_MARKER) + r".*?" + re.escape(HOOK_END_MARKER) + r"\r?\n?",
            flags=re.S,
        )
        if pattern.search(existing):
            updated = pattern.sub(block, existing, count=1)
        else:
            sep = "" if (not existing or existing.endswith("\n")) else "\n"
            updated = existing + sep + "\n" + block
    else:
        updated = "#!/bin/sh\n\n" + block

    hook_path.write_text(updated, encoding="utf-8", newline="\n")
    try:
        mode = hook_path.stat().st_mode
        hook_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass
    return hook_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-dependency workspace -> .clm hunk sync client for MegaSlot"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--git-diff",
        action="store_true",
        help="Sync unified diff hunks from git (default mode: HEAD~1..HEAD)",
    )
    mode.add_argument(
        "--files",
        nargs="+",
        metavar="FILE",
        help="Ingest specific edited files (chunked cleanly under server limits)",
    )
    mode.add_argument(
        "--watch",
        metavar="DIR",
        help="Watch directory with pure-Python polling and send edited hunks live",
    )
    mode.add_argument(
        "--install-hook",
        metavar="REPO_DIR",
        help="Install or update a non-blocking .git/hooks/post-commit hook",
    )

    ap.add_argument("--repo", default=".", help="Git repository directory for --git-diff (default: .)")
    ap.add_argument("--staged", action="store_true", help="Diff staged changes (--cached) in --git-diff mode")
    ap.add_argument("--working-tree", action="store_true", help="Diff unstaged working tree changes in --git-diff mode")
    ap.add_argument("--range", dest="diff_range", default="", help="Explicit git diff range (default: HEAD~1..HEAD)")
    ap.add_argument("--interval", type=float, default=DEFAULT_WATCH_INTERVAL, help="Polling interval seconds for --watch (default: 2.0)")
    ap.add_argument("--url", default=os.environ.get("MEGASLOT_URL", DEFAULT_URL), help="MegaSlot server base URL (default: %(default)s)")
    ap.add_argument("--api-key", default=os.environ.get("MEGASLOT_API_KEY", ""), help="Optional Bearer API key (or MEGASLOT_API_KEY env)")
    ap.add_argument("--workspace", default="", help="Workspace label for scope hashing (default: resolved repo/watch dir)")
    ap.add_argument("--context-lines", type=int, default=DEFAULT_CONTEXT_LINES, help="Leading context lines per hunk (default: 12)")
    ap.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES, help="Skip files larger than this many bytes (default: 524288)")
    ap.add_argument("--max-raw-bytes", type=int, default=DEFAULT_MAX_RAW_BYTES, help="Per-POST raw byte ceiling (<= 262144, default: 245760)")
    ap.add_argument("--max-est-tokens", type=int, default=DEFAULT_MAX_EST_TOKENS, help="Per-POST raw+escaped token ceiling (<= 32768, default: 28000)")
    ap.add_argument("--max-files", type=int, default=SERVER_MAX_FILES, help="Per-POST file ceiling (<= 256, default: 256)")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC, help="HTTP POST timeout seconds (default: 10.0)")
    ap.add_argument("--dry-run", action="store_true", help="Print JSON payload(s) without making HTTP POST requests")
    ap.add_argument("--best-effort", action="store_true", help="Exit 0 with a warning if server is unreachable")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.install_hook:
        try:
            hook_path = install_post_commit_hook(Path(args.install_hook), args.url)
        except Exception as exc:
            print(f"[clm-sync] Failed to install hook: {exc}", file=sys.stderr)
            return 1
        print(f"[clm-sync] Installed post-commit hook: {hook_path}")
        return 0

    if args.watch:
        watch_path = Path(args.watch).resolve()
        repo_root = _resolve_repo_root(watch_path)
        ws = _normalize_rel_path(args.workspace or str(repo_root if repo_root else watch_path))
        return watch_directory(
            watch_dir=watch_path,
            workspace=ws,
            url=args.url,
            api_key=args.api_key,
            interval=args.interval,
            context_lines=args.context_lines,
            max_file_bytes=args.max_file_bytes,
            max_raw_bytes=args.max_raw_bytes,
            max_est_tokens=args.max_est_tokens,
            max_files=args.max_files,
            timeout=args.timeout,
            dry_run=args.dry_run,
            best_effort=args.best_effort,
        )

    if args.files:
        base_dir = Path(args.repo).resolve()
        repo_root = _resolve_repo_root(base_dir)
        ws = _normalize_rel_path(args.workspace or str(repo_root if repo_root else base_dir))
        entries = collect_file_entries(args.files, workspace_dir=base_dir, max_file_bytes=args.max_file_bytes)
        return emit_batches(
            workspace=ws,
            entries=entries,
            url=args.url,
            api_key=args.api_key,
            dry_run=args.dry_run,
            best_effort=args.best_effort,
            timeout=args.timeout,
            max_raw_bytes=args.max_raw_bytes,
            max_est_tokens=args.max_est_tokens,
            max_files=args.max_files,
        )

    # Default mode: --git-diff
    repo_hint = Path(args.repo).resolve()
    try:
        repo_root, entries = collect_git_diff_entries(
            repo_dir=repo_hint,
            staged=args.staged,
            working_tree=args.working_tree,
            diff_range=args.diff_range,
            context_lines=args.context_lines,
            max_file_bytes=args.max_file_bytes,
        )
    except Exception as exc:
        print(f"[clm-sync] {exc}", file=sys.stderr)
        return 0 if args.best_effort else 1

    ws = _normalize_rel_path(args.workspace or str(repo_root))
    return emit_batches(
        workspace=ws,
        entries=entries,
        url=args.url,
        api_key=args.api_key,
        dry_run=args.dry_run,
        best_effort=args.best_effort,
        timeout=args.timeout,
        max_raw_bytes=args.max_raw_bytes,
        max_est_tokens=args.max_est_tokens,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    sys.exit(main())
