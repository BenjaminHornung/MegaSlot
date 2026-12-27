#!/usr/bin/env python3
"""MegaSlot Studio Chat — zero-dependency Python 3 stdlib server & SSE proxy.

Serves the SNES Pixel Chat Cockpit UI and proxies streaming SSE completions
to megaslot-serve while persisting full byte-exact reasoning_content in SQLite
(WAL + FTS5) and enforcing cache-safe high-header effort switching.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import hmac
import http.client
from http.cookies import SimpleCookie
import json
import mimetypes
import os
import re
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Support both `python studio/megaslot_studio.py` and `import studio.megaslot_studio`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio import __version__
from studio.archive import (
    DEFAULT_COMPRESSION_PROFILE,
    DEFAULT_HOT_TAIL_MESSAGES,
    VALID_COMPRESSION_PROFILES,
    load_storage_config,
    save_storage_config,
    validate_writable_directory,
)
from studio.attachments import (
    MAX_ATTACHMENTS_PER_MSG,
    MAX_EXTRACTED_CHARS,
    MAX_FILE_BYTES,
    MAX_IMAGE_BYTES,
    compute_inline_char_budget,
    format_attachment_prompt_content,
    parse_multipart_file,
    process_attachment,
)
from studio.artifacts import (
    ArtifactConflictError,
    ArtifactNotFoundError,
    ArtifactTooLargeError,
    ArtifactValidationError,
    artifact_to_draft,
    compute_unified_diff,
    create_user_edit_version,
    delete_artifact,
    get_artifact_detail,
    get_artifact_raw_bytes,
    get_artifact_version,
    list_artifacts,
    patch_artifact,
    pin_fence_artifact,
    scan_message_artifacts,
)
from studio.compaction import (
    CompactionManager,
    DEFAULT_COMPACT_TRIGGER_RATIO,
    DEFAULT_COMPACT_TRIGGER_TOKENS,
    DEFAULT_TAIL_ROUNDS,
)
from studio.ab_runs import (
    ABConflictError,
    ABNotFoundError,
    ABValidationError,
    cancel_ab_run,
    cleanup_stale_ab_runs,
    create_and_start_ab_run,
    get_ab_run,
    get_branch_tree,
    list_ab_runs,
    select_ab_winner,
)
from studio.bundle import (
    BundleConflictError,
    BundleError,
    BundleNotFoundError,
    BundleSecurityError,
    BundleValidationError,
    create_full_backup,
    export_chat_bundle,
    export_project_bundle,
    import_bundle,
    list_backups,
    resolve_backup_path,
    restore_full_backup,
)
from studio.jobs import (
    JobNotFoundError,
    JobRevConflictError,
    JobRunner,
    JobStateError,
    JobValidationError,
    cancel_job,
    continue_job,
    enqueue_job,
    get_job,
    list_jobs,
    patch_job,
    reorder_jobs,
    retry_job,
    update_queue_settings,
)
from studio.corpus import (
    CANONICAL_CORPUS_TOOLS,
    CORPUS_TOOL_NAMES,
    execute_doc_read_range,
    execute_doc_search,
)
from studio.db import AttachmentLinkConflictError, PlanConflictError, StudioDB, VALID_EFFORTS, VALID_WEB_MODES
from studio.folder_mount import (
    build_mounted_folders_summary,
    build_preloaded_folders_block,
    effective_folder_ctx_max,
    fits_folder_context,
    make_folder_id,
    mount_folder_for_chat,
    sync_mounted_folders,
    unmount_folder_for_chat,
)
from studio.mcp_hub import (
    CANONICAL_RECALL_TOOLS,
    CANONICAL_WEB_TOOLS,
    CANONICAL_WEB_TOOLS_V1,
    EFFORT_MAX_TOOL_CALLS,
    MAX_TOOL_CALLS_PER_TURN,
    MAX_TOOL_RESULT_BYTES_PERSIST,
    MAX_TOTAL_TOOL_CHARS_PER_TURN,
    MIN_SEARCH_STRIP_IMAGE_DIM,
    ImageDiskCache,
    McpHub,
    append_tool_time_field,
    cap_tool_result_bytes,
    fetch_safe_image,
    format_repeated_error_notice,
    resolve_tool_budget_for_effort,
)
from studio.persist_controller import (
    PersistController,
    classify_task_type,
    compute_round_max_tokens,
    should_compact_context,
    should_deepen_after_turn0,
)
from studio.memory_bank import (
    TAINT_ASSISTANT,
    TAINT_ATTACHMENT,
    TAINT_USER_TYPED,
    TAINT_WEB,
    build_memory_context_tail,
    clamp_taint,
    classify_memory_candidate,
    looks_like_user_directive,
    normalize_candidate_text,
)
from studio.python_sandbox import (
    CANONICAL_COMPUTE_TOOLS,
    COMPUTE_TOOL_NAMES,
    WindowsAppContainerSandbox,
    get_python_sandbox,
)
from studio.recall import (
    RECALL_TOOL_NAMES,
    execute_chat_recall,
    execute_memory_recall,
)
from studio.search import search_chats
from studio.prompt_suggest import (
    COMPOSER_AUTOCOMPLETE_SETTING_KEY,
    DEFAULT_AUTOCOMPLETE_MODE,
    LocalPromptSuggester,
    NextPromptSuggester,
    VALID_AUTOCOMPLETE_MODES,
    normalize_autocomplete_mode,
)
from studio.system_prompt import BASE_PROMPT, CURRENT_PROMPT_VERSION, build_system_content
from studio.table_engine import (
    CANONICAL_TABLE_TOOLS,
    TABLE_TOOL_NAMES,
    execute_table_query,
    is_tabular_filename,
)
from studio.titler import ChatTitler

_LEADING_VERIFIED_RE = re.compile(r"^\s*\[(?:VERIFIED|GOAL_MET)\]\s*")

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_BRIDGE_SCRIPT = REPO_ROOT / "scripts" / "win_gpu_telemetry_bridge.py"
GPU_TELEMETRY_STALE_SEC = 5.0
GPU_BRIDGE_INTERVAL_SEC = 0.5
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _allowed_request_hosts() -> frozenset:
    raw = os.environ.get("MEGASLOT_ALLOWED_HOSTS", "")
    if not raw.strip():
        return ALLOWED_LOOPBACK_HOSTS
    extra = set()
    for part in raw.split(","):
        h = part.strip().lower()
        if h.startswith("[") and h.endswith("]"):
            h = h[1:-1]
        if h:
            extra.add(h)
    return ALLOWED_LOOPBACK_HOSTS | frozenset(extra)


def _allowed_request_ports(bound_port: int) -> frozenset:
    ports = {bound_port}
    raw = os.environ.get("MEGASLOT_ALLOWED_PORTS", "")
    for part in raw.split(","):
        s = part.strip()
        if s.isdigit():
            p = int(s)
            if 1 <= p <= 65535:
                ports.add(p)
    return frozenset(ports)


def _console_public_url() -> str:
    return os.environ.get("MEGASLOT_CONSOLE_PUBLIC_URL", "").strip().rstrip("/")


def _lan_auth_enabled() -> bool:
    return os.environ.get("MEGASLOT_LAN_AUTH_ENABLED", "0").strip() == "1"


def _lan_auth_token() -> str:
    return os.environ.get("MEGASLOT_LAN_AUTH_TOKEN", "").strip()


def _is_loopback_host(host_header: str) -> bool:
    hostname, _ = _parse_host_header(host_header)
    return hostname in ALLOWED_LOOPBACK_HOSTS


def _extract_cookie_value(cookie_header: str, name: str) -> str:
    if not cookie_header:
        return ""
    try:
        jar = SimpleCookie()
        jar.load(cookie_header)
        morsel = jar.get(name)
        return str(morsel.value) if morsel is not None else ""
    except Exception:
        for part in cookie_header.split(";"):
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            if k.strip() == name:
                return v.strip().strip('"')
        return ""


LAN_AUTH_COOKIE_NAME = "megaslot_lan_session"

EFFORT_THINK_BUDGET: Dict[str, Optional[int]] = {
    "none": 1,
    "low": 768,
    "high": None,
    "max": None,
    "persist": None,
}
DEFAULT_RUNTIME_CAP_GRACE_SEC = 15.0

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}

def _build_csp_header(engine_url: str) -> str:
    engine_origin = ""
    try:
        parsed = urllib.parse.urlsplit((engine_url or "").strip())
        if parsed.scheme in ("http", "https") and parsed.netloc:
            engine_origin = f" {parsed.scheme}://{parsed.netloc}"
    except ValueError:
        engine_origin = ""
    return (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        f"connect-src 'self'{engine_origin}; "
        "font-src 'self'; "
        "frame-ancestors 'self'; "
        "base-uri 'none'; "
        "form-action 'none'"
    )


ALLOWED_CHAT_PATCH_FIELDS = frozenset(
    {
        "title",
        "header_effort",
        "current_effort",
        "temperature",
        "max_runtime_s",
        "web_mode",
        "system_prompt",
        "pinned",
        "archived",
        "project_id",
        "compaction_enabled",
        "lora_adapter",
    }
)
ALLOWED_PROJECT_PATCH_FIELDS = frozenset({"name", "description", "pinned_summary"})
ALLOWED_MEMORY_PATCH_FIELDS = frozenset({"title", "content", "pinned", "entity_key"})
ALLOWED_PROMPT_PATCH_FIELDS = frozenset({"slug", "title", "body"})


def _safe_download_content_type(filename: str, stored_mime: str, kind: str) -> str:
    """Prevent active browser rendering of uploaded HTML/SVG/XML attachments."""
    if kind == "image":
        return stored_mime
    ext = Path(filename or "").suffix.lower()
    low_mime = (stored_mime or "").lower()
    if ext in (".html", ".htm", ".xhtml") or low_mime in ("text/html", "application/xhtml+xml"):
        return "text/plain; charset=utf-8"
    if ext in (".xml", ".svg") or low_mime in ("application/xml", "text/xml", "image/svg+xml"):
        return "application/octet-stream"
    return stored_mime or "application/octet-stream"


_INLINE_ATTACHMENT_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})


_INT_SEQ_RE = re.compile(r"\b\d{1,6}\b")
_PERSIST_NUDGE_RE = re.compile(
    r"Wait\s+[—\-]\s+before\s+finalizing,\s+strictly\s+verify\s+every\s+requirement",
    re.I,
)


_PREAMBLE_ONLY_INTENT_RE = re.compile(
    r"(?:"
    r"ich\s+(?:prüfe|suche|recherchiere|schaue|hole|ermittle|sammle|wähle\s+dafür|berücksichtige\s+dabei)\b"
    r"|let\s+me\s+(?:check|search|look\s+up|verify|fetch|find)\b"
    r"|i(?:'ll|\s+will|\s+need\s+to)\s+(?:check|search|look\s+up|verify|fetch|gather|find)\b"
    r")",
    re.IGNORECASE,
)


def _dedup_repeated_preamble(text: str) -> Tuple[str, bool]:
    """Collapse exact or near-exact verbatim doubled preambles (e.g. 'A...stellt.A...stellt.')."""
    s = (text or "").strip()
    if len(s) < 120:
        return s, False
    # Check if the first ~60-char prefix repeats later in the text (e.g. 2x identical preamble glued together).
    anchor = s[:60]
    second_idx = s.find(anchor, 60)
    if second_idx > 0:
        first_chunk = s[:second_idx].strip()
        rest = s[second_idx:].strip()
        if first_chunk and (rest.startswith(first_chunk[: min(len(first_chunk), 120)]) or rest == first_chunk):
            return first_chunk, True
    return s, False


def _is_unfinished_tool_preamble(text: str) -> bool:
    """Detect when a model stops after emitting only a search/planning preamble (even if repeated) with no real answer."""
    raw = (text or "").strip()
    if not raw:
        return False
    if "```" in raw or "\n|" in raw or "\n- " in raw or "\n1." in raw:
        return False
    core, was_repeated = _dedup_repeated_preamble(raw)
    if len(core) >= 750:
        return False
    if was_repeated and len(core) >= 80:
        return True
    return bool(_PREAMBLE_ONLY_INTENT_RE.search(core))


def _detect_think_loop(text: str) -> Optional[str]:
    """Detect degenerate counting, n-gram, nudge-storm, or long-period block loops inside [THINK] traces."""
    if not text or len(text) < 280:
        return None
    tail = text[-1200:]
    # 1. Monotonic integer counting loop (e.g. '2001? 2002? 2003? ... 2014?').
    nums = [int(m.group(0)) for m in _INT_SEQ_RE.finditer(tail[-500:])]
    if len(nums) >= 12:
        run = 1
        for i in range(1, len(nums)):
            if nums[i] == nums[i - 1] + 1:
                run += 1
                if run >= 12:
                    return "counting-loop"
            else:
                run = 1
    # 2. High 8-gram repetition ratio over recent reasoning tokens (short periods <= ~600 chars).
    if len(text) >= 1400:
        words = tail.lower().split()
        if len(words) >= 80:
            grams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
            if grams:
                unique_ratio = len(set(grams)) / float(len(grams))
                if unique_ratio <= 0.45:
                    return "repeat-loop"
    # 3. Persistent-mode verifier nudge storm (>= 3 identical verifier injections in one round).
    if len(_PERSIST_NUDGE_RE.findall(text[-24000:])) >= 3:
        return "persist-nudge-loop"
    # 4. Long-period verbatim block repeat (catches 1.2K–5K char loops repeated >= 3x in last 16 KB).
    if len(text) >= 2400:
        win = text[-16000:]
        for start_off, end_off in ((-160, -40), (-360, -240)):
            if len(win) >= abs(start_off):
                anchor = win[start_off:end_off]
                if len(anchor.strip()) >= 80 and win.count(anchor) >= 3:
                    return "long-repeat-loop"
    return None


_WS_COLLAPSE_RE = re.compile(r"\s+")
_DIGITS_NORM_RE = re.compile(r"\d+")
_TRAILING_ORPHAN_HEADING_RE = re.compile(r"(?:\n\s*)+#{1,6}\s+[^\n]*$")
_EDIT_INTENT_RE = re.compile(
    r"(?:korrektur|proofread|editier|überarbeite|umschreib|rewrite|verbatim|wörtlich|"
    r"kopier|zitiere|formatier|format\s+this|fix\s+typos|grammar\s+check)",
    re.IGNORECASE,
)


def _trim_content_loop_slice(text: str, trim_idx: int) -> str:
    """Trim a looped round slice cleanly without leaving an open code fence or dangling heading."""
    cut = max(0, min(len(text), int(trim_idx)))
    trimmed = text[:cut].rstrip()
    # Drop a trailing orphan Markdown heading that belonged to the start of the cut repeat cycle.
    trimmed = _TRAILING_ORPHAN_HEADING_RE.sub("", trimmed).rstrip()
    # Close any unclosed triple-backtick code fence cleanly so Markdown rendering stays intact.
    if trimmed.count("```") % 2 == 1:
        trimmed += "\n```"
    return trimmed


def _detect_content_loop(
    text: str,
    user_prompt: str = "",
    *,
    check_tool_markup: bool = False,
) -> Optional[Tuple[str, int]]:
    """Detect degenerate repetition loops inside `delta.content` (all effort modes).

    Returns `(reason, trim_idx)` where `trim_idx` is the clean raw char offset in `text`
    at the end of the first clean cycle (or before leaked markup/prompt echo), or `None`.
    Empirically tuned (0/329 FP on real code/MD/JSON files) using smallest fundamental period `p <= 64`:
      - Guard D: raw `[TOOL_CALLS]` text leak >= 3x when tool parsing is disabled (`tool_choice="none"`).
      - Guard B1 (Prose Normalized): `p <= 64`, >= 4 cycles, cycle >= 600 chars (catches `#### 14..133` loops).
      - Guard B2 (Prose Exact): `p <= 64`, >= 4 cycles, cycle >= 200 chars, span >= 2,400 chars.
      - Guard B3 (Universal Exact — code/tables/JSON too): `p <= 64`, >= 8 cycles, span >= 6,000 chars.
      - Char fallback: no-newline single-line repeat (160-char anchor >= 5x in last 4,000 chars).
      - Guard C (Strict Hard Prompt Echo): >= 4,000 contiguous chars copied verbatim from prompt start
        within first 200 answer chars (exempts explicit edit/proofread/quote prompts).
    """
    if not text:
        return None

    # Guard D: raw [TOOL_CALLS] text leak when engine tool parser is disabled.
    if check_tool_markup and text.count("[TOOL_CALLS]") >= 3:
        first_tc = text.find("[TOOL_CALLS]")
        cut = text.rfind("\n", 0, first_tc)
        return ("tool-markup-loop", cut if cut >= 0 else first_tc)

    if len(text) < 1600:
        return None

    # Guard B: line-based fundamental-period detector (p = 1..64).
    # Track exact raw offsets and whether each non-blank line is inside a code fence or table.
    nonblank: List[Tuple[int, int, str, str, bool]] = []
    in_fence = False
    pos = 0
    for raw_line in text.splitlines(keepends=True):
        l_start = pos
        pos += len(raw_line)
        l_end = pos
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            nonblank.append((l_start, l_end, stripped, stripped, True))
            continue
        if not stripped:
            continue
        is_table = stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2
        in_struct = in_fence or is_table
        exact_k = _WS_COLLAPSE_RE.sub(" ", stripped)
        norm_k = exact_k if in_struct else _DIGITS_NORM_RE.sub("#", exact_k)
        nonblank.append((l_start, l_end, exact_k, norm_k, in_struct))

    n_lines = len(nonblank)
    if n_lines >= 4:
        max_p = min(64, n_lines // 4)
        for p in range(1, max_p + 1):
            # Count consecutive trailing exact cycles of period p.
            k_exact = 1
            while (k_exact + 1) * p <= n_lines:
                base_a = n_lines - k_exact * p
                base_b = n_lines - (k_exact + 1) * p
                if all(nonblank[base_a + j][2] == nonblank[base_b + j][2] for j in range(p)):
                    k_exact += 1
                else:
                    break

            # Count consecutive trailing digit-normalized cycles of period p (prose only!).
            k_norm = 1
            if not any(nonblank[n_lines - 1 - j][4] for j in range(p)):
                while (k_norm + 1) * p <= n_lines:
                    base_a = n_lines - k_norm * p
                    base_b = n_lines - (k_norm + 1) * p
                    if (
                        not any(nonblank[base_b + j][4] for j in range(p))
                        and all(nonblank[base_a + j][3] == nonblank[base_b + j][3] for j in range(p))
                    ):
                        k_norm += 1
                    else:
                        break

            if k_exact < 4 and k_norm < 4:
                continue

            # Fundamental (smallest) repeating period `p` found — evaluate thresholds ONLY here
            # so multiples (2*p, 3*p) can never spoof the minimum cycle length!
            cycle_chars = nonblank[n_lines - 1][1] - nonblank[n_lines - p][0]
            if k_exact >= 8:
                exact_span = nonblank[n_lines - 1][1] - nonblank[n_lines - k_exact * p][0]
                if exact_span >= 6000:
                    first_cycle_end = nonblank[n_lines - (k_exact - 1) * p - 1][1]
                    return ("content-repeat-loop", first_cycle_end)
            if k_exact >= 4:
                exact_prose = not any(nonblank[idx][4] for idx in range(n_lines - k_exact * p, n_lines))
                exact_span = nonblank[n_lines - 1][1] - nonblank[n_lines - k_exact * p][0]
                if exact_prose and cycle_chars >= 200 and exact_span >= 2400:
                    first_cycle_end = nonblank[n_lines - (k_exact - 1) * p - 1][1]
                    return ("content-repeat-loop", first_cycle_end)
            if k_norm >= 4 and cycle_chars >= 600:
                first_cycle_end = nonblank[n_lines - (k_norm - 1) * p - 1][1]
                return ("content-periodic-loop", first_cycle_end)
            break

    # Character-level fallback for single-line / no-newline runaway loops.
    if len(text) >= 2000:
        win_len = min(len(text), 4000)
        win_start = len(text) - win_len
        win = text[win_start:]
        if win.count("\n") <= 4 and len(win) >= 1000:
            anchor = win[-200:-40]
            if len(anchor.strip()) >= 80:
                occ: List[int] = []
                sf = 0
                while True:
                    idx = win.find(anchor, sf)
                    if idx < 0:
                        break
                    occ.append(idx)
                    sf = idx + len(anchor)
                if len(occ) >= 5:
                    return ("content-char-loop", win_start + occ[0] + len(anchor))

    # Guard C: strict hard prompt-echo stop (catches seq=22 copying 18K prompt verbatim).
    if user_prompt and len(user_prompt) >= 4200 and len(text) >= 4200:
        head_tail_u = user_prompt[:600] + "\n" + user_prompt[-600:]
        if not _EDIT_INTENT_RE.search(head_tail_u):
            norm_u = _WS_COLLAPSE_RE.sub(" ", user_prompt).strip()
            norm_t = _WS_COLLAPSE_RE.sub(" ", text).strip()
            if len(norm_u) >= 4000 and len(norm_t) >= 4000:
                # Require prompt-start copy appearing within first ~200 chars of the answer!
                u_head = norm_u[:1200]
                for t_off in (0, 60, 120, 180):
                    probe = norm_t[t_off : t_off + 120]
                    if len(probe) < 120:
                        continue
                    u_pos = u_head.find(probe)
                    if u_pos >= 0 and (u_pos + 4000) <= len(norm_u) and (t_off + 4000) <= len(norm_t):
                        if norm_t[t_off : t_off + 4000] == norm_u[u_pos : u_pos + 4000]:
                            return ("prompt-echo-loop", 0)

    return None


def build_replay_assistant_messages(prev: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rebuild byte-exact grouped assistant(tool_calls)+tool replay messages for KV cache hits."""
    full_ct = str(prev.get("content") or "")
    full_rc = str(prev.get("reasoning_content") or "")
    t_recs = prev.get("tool_records") or []
    if not isinstance(t_recs, list) or not t_recs:
        item: Dict[str, Any] = {"role": "assistant", "content": full_ct}
        if full_rc:
            item["reasoning_content"] = full_rc
        return [item]

    has_round_meta = any(isinstance(tr, dict) and "round_idx" in tr for tr in t_recs)
    groups: List[List[Dict[str, Any]]] = []
    if has_round_meta:
        by_round: Dict[int, List[Dict[str, Any]]] = {}
        order: List[int] = []
        for idx, tr in enumerate(t_recs):
            if not isinstance(tr, dict):
                continue
            r_key = int(tr.get("round_idx", idx))
            if r_key not in by_round:
                by_round[r_key] = []
                order.append(r_key)
            by_round[r_key].append(tr)
        for r_key in order:
            groups.append(by_round[r_key])
    else:
        for tr in t_recs:
            if isinstance(tr, dict):
                groups.append([tr])

    out: List[Dict[str, Any]] = []
    consumed_rc_parts: List[str] = []
    consumed_ct_parts: List[str] = []
    for grp in groups:
        r_rc = str(grp[0].get("round_reasoning_content") or "") if has_round_meta else ""
        r_ct = str(grp[0].get("round_content") or "") if has_round_meta else ""
        consumed_rc_parts.append(r_rc)
        consumed_ct_parts.append(r_ct)

        tc_payload: List[Dict[str, Any]] = []
        tool_msgs: List[Dict[str, Any]] = []
        for tr in grp:
            tc_id = str(tr.get("id") or "")
            tc_name = str(tr.get("name") or "")
            tc_args = tr.get("arguments_raw")
            if not isinstance(tc_args, str):
                tc_args = json.dumps(tr.get("arguments") or {}, ensure_ascii=False)
            tc_payload.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": tc_name, "arguments": tc_args},
                }
            )
            tool_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": tc_name,
                    "content": str(tr.get("content") or "{}"),
                }
            )
        asst_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": r_ct,
            "tool_calls": tc_payload,
        }
        if r_rc:
            asst_msg["reasoning_content"] = r_rc
        out.append(asst_msg)
        out.extend(tool_msgs)

    if has_round_meta:
        # P1-2: Prefer explicitly recorded final-round strings (immune to inter-round "\n"/"\n\n"
        # join separators that otherwise broke `startswith` and duplicated all earlier rounds!).
        last_rec = groups[-1][-1] if (groups and groups[-1]) else {}
        if isinstance(last_rec, dict) and ("turn_final_content" in last_rec or "turn_final_reasoning" in last_rec):
            final_rc = str(last_rec.get("turn_final_reasoning") or "")
            final_ct = str(last_rec.get("turn_final_content") or "")
        else:
            # Backwards-compatible fallback for legacy DB rows saved without turn_final_* fields:
            # try both raw concat and inter-round separator concat ("\n" for reasoning, "\n\n" for content).
            rc_raw = "".join(consumed_rc_parts)
            rc_sep = "\n".join(p for p in consumed_rc_parts if p)
            if rc_raw and full_rc.startswith(rc_raw):
                final_rc = full_rc[len(rc_raw) :].lstrip("\n")
            elif rc_sep and full_rc.startswith(rc_sep):
                final_rc = full_rc[len(rc_sep) :].lstrip("\n")
            elif not rc_raw:
                final_rc = full_rc
            else:
                final_rc = ""

            ct_raw = "".join(consumed_ct_parts)
            ct_sep = "\n\n".join(p for p in consumed_ct_parts if p)
            if ct_raw and full_ct.startswith(ct_raw):
                final_ct = full_ct[len(ct_raw) :].lstrip("\n")
            elif ct_sep and full_ct.startswith(ct_sep):
                final_ct = full_ct[len(ct_sep) :].lstrip("\n")
            elif not ct_raw:
                final_ct = full_ct
            else:
                final_ct = full_ct
    else:
        final_rc = full_rc
        final_ct = full_ct

    final_item: Dict[str, Any] = {"role": "assistant", "content": final_ct}
    if final_rc:
        final_item["reasoning_content"] = final_rc
    out.append(final_item)
    return out


def apply_ephemeral_cache_controls(
    messages: List[Dict[str, Any]],
    *,
    max_breakpoints: int = 4,
) -> List[Dict[str, Any]]:
    """Attach `cache_control: {"type": "ephemeral"}` at up to `max_breakpoints` turn boundaries.

    Engine Core v6 (`extract_anthropic_cache_control` + `pin_prefix_boundaries`) pins exact
    prefix checkpoints at these boundaries on `/v1/chat/completions` and `/api/warm`:
      1. The final leading `system` message (covers system prompt + optional compacted epoch).
      2. The last `max_breakpoints - 1` (up to 3) completed `assistant` messages (no `tool_calls`).

    Returns shallow-copied message dicts so subsequent tool rounds never leak stale markers.
    """
    copied: List[Dict[str, Any]] = []
    for msg in messages:
        d = dict(msg)
        d.pop("cache_control", None)
        copied.append(d)

    cap = max(0, int(max_breakpoints))
    if not copied or cap == 0:
        return copied

    pinned_indices: List[int] = []
    # 1. Pin last leading system message (idx 0, or idx 1 when active compacted epoch is present).
    last_leading_sys = -1
    for i, m in enumerate(copied):
        if m.get("role") == "system":
            last_leading_sys = i
        else:
            break
    if last_leading_sys >= 0:
        pinned_indices.append(last_leading_sys)

    # 2. Pin up to (cap - len(pinned_indices)) most recent completed assistant turn boundaries.
    rem = cap - len(pinned_indices)
    if rem > 0:
        final_asst_indices = [
            i
            for i, m in enumerate(copied)
            if m.get("role") == "assistant" and not m.get("tool_calls")
        ]
        pinned_indices.extend(final_asst_indices[-rem:])

    for idx in pinned_indices:
        copied[idx]["cache_control"] = {"type": "ephemeral"}
    return copied


EFFORT_PLAN: Dict[str, Tuple[str, Optional[int], str, bool]] = {
    # button -> (reasoning_effort, thinking_budget, X-MegaSlot-Effort-Switch, persistent)
    "none": ("none", 1, "cap", False),
    "low": ("high", 768, "append", False),
    "high": ("high", None, "append", False),
    "max": ("max", None, "append", False),
    "persist": ("max", None, "append", True),
}


def resolve_effort_params(header_effort: str, target_effort: str) -> Dict[str, Any]:
    """Compute zero-cache-break reasoning_effort + switch-header + persistent parameters.

    Uses 'append' for low/high/max/persist (never rewrites the opening header) and
    'cap' for none. 'persist' maps to native 'max' + persistent=True (never sends 'persist').
    """
    hdr = (header_effort or "high").strip().lower()
    if hdr not in VALID_EFFORTS:
        hdr = "high"
    tgt = (target_effort or hdr).strip().lower()
    if tgt not in VALID_EFFORTS:
        raise ValueError(f"Invalid effort: {target_effort!r}")

    eff, budget, mode, persistent = EFFORT_PLAN[tgt]
    return {
        "reasoning_effort": eff,
        "thinking_budget": budget,
        "cache_kept": True,
        "effort_used": tgt,
        "header_effort": hdr,
        "effort_switch_header": mode,
        "persistent": persistent,
    }


def _build_context_header(
    context_prefs: Dict[str, Any],
    *,
    override_tz: str = "",
    override_loc: str = "",
) -> str:
    """Build a date-only (never HH:MM) cache-safe system-prompt context line."""
    tz_name = re.sub(r"[\r\n\t]+", " ", str(override_tz or context_prefs.get("timezone") or "")).strip()[:80]
    loc = re.sub(r"[\r\n\t]+", " ", str(override_loc if override_loc != "" else (context_prefs.get("location") or ""))).strip()[:120]
    tz_obj = None
    if tz_name:
        try:
            from zoneinfo import ZoneInfo

            tz_obj = ZoneInfo(tz_name)
        except Exception:
            tz_obj = None
    now = datetime.now(tz_obj) if tz_obj is not None else datetime.now().astimezone()
    eff_tz = tz_name or (now.tzname() or "local")
    header = f"Current date: {now.strftime('%A')}, {now.strftime('%Y-%m-%d')} ({eff_tz})."
    if loc:
        header += f" User location: {loc}."
    return header


# Central tool-name -> pack registry (single source of truth for Phase-1 dispatch).
# Unknown tool names are blocked immediately and NEVER fall through to the web hub!
_TOOL_REGISTRY: Dict[str, str] = {
    "web_search": "web",
    "web_fetch": "web",
    "chat_recall": "recall",
    "memory_recall": "recall",
    "doc_search": "corpus",
    "doc_read_range": "corpus",
    "table_query": "table",
    "run_python": "compute",
}

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
_DATE_IN_HEADER_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def _normalize_provenance_url(raw_url: str) -> str:
    """Canonicalize a URL for provenance comparison: scheme+host+path+query, fragment stripped."""
    try:
        parsed = urllib.parse.urlsplit(str(raw_url or "").strip())
        port = parsed.port
    except ValueError:
        return ""
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return ""
    host = (parsed.hostname or "").lower()
    if not host:
        return ""
    netloc = host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    return urllib.parse.urlunsplit((scheme, netloc, parsed.path or "/", parsed.query or "", ""))


def _extract_urls_from_text(text: str) -> List[str]:
    """Extract http(s) URLs from raw user message text (NEVER from attachment texts!).

    Yields both raw matches and trailing-punctuation-trimmed variants (e.g. `https://a.de/foo.` ->
    `https://a.de/foo`) as well as balanced-parenthesis Wikipedia URLs so prose punctuation never
    triggers false provenance blocks.
    """
    raw_text = str(text or "")
    out: List[str] = []
    seen: Set[str] = set()
    for m in re.finditer(r"https?://[^\s<>\"'\]]+", raw_text, re.IGNORECASE):
        cand = m.group(0)
        variants = [cand]
        trimmed = cand.rstrip(".,;:!?")
        if trimmed and trimmed != cand:
            variants.append(trimmed)
        # Balance trailing ')' so Markdown links `[x](https://en.wikipedia.org/wiki/Foo_(bar))` keep `(bar)`.
        bal = trimmed
        while bal.endswith(")") and bal.count(")") > bal.count("("):
            bal = bal[:-1].rstrip(".,;:!?")
        if bal and bal not in variants:
            variants.append(bal)
        for v in variants:
            if v not in seen:
                seen.add(v)
                out.append(v)
    return out


def _maybe_build_date_tail(ctx_header: str, context_prefs: Dict[str, Any], override_tz: str = "") -> str:
    """Return a `[Current date: ...]` tail when the frozen context_header date is stale vs. today.

    Cache-safe: the tail is appended to the persisted memory_tail (byte-exact KV replay) instead
    of mutating the frozen context_header, so prefix caches stay intact across days.
    """
    m = _DATE_IN_HEADER_RE.search(str(ctx_header or ""))
    if not m:
        return ""
    header_date = m.group(1)
    tz_name = re.sub(r"[\r\n\t]+", " ", str(override_tz or context_prefs.get("timezone") or "")).strip()[:80]
    tz_obj = None
    if tz_name:
        try:
            from zoneinfo import ZoneInfo

            tz_obj = ZoneInfo(tz_name)
        except Exception:
            tz_obj = None
    now = datetime.now(tz_obj) if tz_obj is not None else datetime.now().astimezone()
    today = now.strftime("%Y-%m-%d")
    if today == header_date:
        return ""
    eff_tz = tz_name or (now.tzname() or "local")
    return f"[Current date: {now.strftime('%A')}, {today} ({eff_tz})]"


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class _ThinkTagSplitter:
    """Zero-lag streaming router for leaked [THINK]...[/THINK] tags inside delta.content."""

    _OPEN = "[THINK]"
    _CLOSE = "[/THINK]"
    _MAX_TAIL = 7  # len("[/THINK]") - 1

    def __init__(self) -> None:
        self.in_think = False
        self.stripped_stray_close = False
        self._buf = ""

    def _pending_prefix_len(self, text: str) -> int:
        max_n = min(len(text), self._MAX_TAIL)
        for n in range(max_n, 0, -1):
            suf = text[-n:]
            if self._OPEN.startswith(suf) or self._CLOSE.startswith(suf):
                return n
        return 0

    def feed(self, chunk: str, *, finalize: bool = False) -> List[Tuple[str, str]]:
        if chunk:
            self._buf += chunk
        out: List[Tuple[str, str]] = []
        while self._buf:
            if self.in_think:
                idx = self._buf.find(self._CLOSE)
                if idx != -1:
                    if idx > 0:
                        out.append(("think", self._buf[:idx]))
                    self._buf = self._buf[idx + len(self._CLOSE):]
                    self.in_think = False
                    out.append(("think_close", ""))
                    continue
                if finalize:
                    out.append(("think", self._buf))
                    self._buf = ""
                    break
                hold = self._pending_prefix_len(self._buf)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    out.append(("think", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
            else:
                idx_o = self._buf.find(self._OPEN)
                idx_c = self._buf.find(self._CLOSE)
                if idx_o != -1 and (idx_c == -1 or idx_o < idx_c):
                    if idx_o > 0:
                        out.append(("content", self._buf[:idx_o]))
                    self._buf = self._buf[idx_o + len(self._OPEN):]
                    self.in_think = True
                    continue
                if idx_c != -1:
                    if idx_c > 0:
                        out.append(("content", self._buf[:idx_c]))
                    self._buf = self._buf[idx_c + len(self._CLOSE):]
                    self.stripped_stray_close = True
                    out.append(("think_close", ""))
                    continue
                if finalize:
                    out.append(("content", self._buf))
                    self._buf = ""
                    break
                hold = self._pending_prefix_len(self._buf)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    out.append(("content", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break
        return out


def _parse_host_header(host_header: str) -> Tuple[Optional[str], Optional[int]]:
    raw = (host_header or "").strip()
    if not raw or any(ch.isspace() for ch in raw) or "/" in raw or "@" in raw:
        return None, None
    try:
        parsed = urllib.parse.urlsplit(f"//{raw}")
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None, None
    if not hostname:
        return None, None
    return hostname.lower(), port


def _validate_loopback_request(
    host_header: str,
    origin_header: Optional[str],
    bound_port: int,
) -> Tuple[bool, str]:
    allowed_hosts = _allowed_request_hosts()
    allowed_ports = _allowed_request_ports(bound_port)
    hostname, host_port = _parse_host_header(host_header)
    if hostname not in allowed_hosts:
        return False, f"Forbidden Host: {host_header!r}"
    if host_port is not None and host_port not in allowed_ports:
        return False, f"Host port mismatch: expected {bound_port}, got {host_port}"

    if origin_header is not None and origin_header.strip() != "":
        orig = origin_header.strip()
        if orig.lower() == "null":
            return False, "Forbidden null Origin"
        try:
            parsed = urllib.parse.urlsplit(orig)
            o_scheme = (parsed.scheme or "").lower()
            o_host = (parsed.hostname or "").lower()
            o_port = parsed.port
        except ValueError:
            return False, f"Malformed Origin: {orig!r}"
        if o_scheme not in ("http", "https"):
            return False, f"Forbidden Origin scheme: {o_scheme!r}"
        if o_host not in allowed_hosts:
            return False, f"Forbidden Origin host: {o_host!r}"
        eff_port = o_port if o_port is not None else (443 if o_scheme == "https" else 80)
        if eff_port not in allowed_ports:
            return False, f"Forbidden Origin port: {eff_port} (expected {bound_port})"

    return True, ""


def _open_engine_connection(engine_url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(engine_url.rstrip("/"))
    scheme = (parsed.scheme or "http").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported engine URL scheme: {scheme!r}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    if scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ssl.create_default_context()
        )
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, base_path


def default_gpu_telemetry_path() -> Path:
    temp_root = os.environ.get("TEMP") or tempfile.gettempdir()
    return Path(temp_root) / "megaslot_gpu_telemetry.json"


def is_telemetry_stale(path: Path, max_age_s: float = GPU_TELEMETRY_STALE_SEC) -> bool:
    try:
        st = path.stat()
    except OSError:
        return True
    age = time.time() - st.st_mtime
    return age > max_age_s


def read_fresh_gpu_telemetry(path: Optional[Path], max_age_s: float = GPU_TELEMETRY_STALE_SEC) -> Optional[Dict[str, Any]]:
    if path is None or is_telemetry_stale(path, max_age_s=max_age_s):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


class GpuBridgeManager:
    """Manages optional auto-spawned Windows AMD ADL2 GPU telemetry bridge."""

    def __init__(
        self,
        telemetry_path: Path,
        bridge_script: Path = GPU_BRIDGE_SCRIPT,
        enabled: bool = True,
        interval_s: float = GPU_BRIDGE_INTERVAL_SEC,
        stale_sec: float = GPU_TELEMETRY_STALE_SEC,
        platform_name: Optional[str] = None,
        popen_fn: Any = None,
    ) -> None:
        self.telemetry_path = Path(telemetry_path)
        self.bridge_script = Path(bridge_script)
        self.enabled = bool(enabled)
        self.interval_s = float(interval_s)
        self.stale_sec = float(stale_sec)
        self.platform_name = platform_name if platform_name is not None else sys.platform
        self._popen = popen_fn or subprocess.Popen
        self.proc: Any = None

    def maybe_start(self) -> bool:
        if not self.enabled:
            return False
        if self.platform_name != "win32":
            return False
        if not self.bridge_script.is_file():
            return False
        if not is_telemetry_stale(self.telemetry_path, max_age_s=self.stale_sec):
            return False
        cmd = [
            sys.executable,
            str(self.bridge_script),
            "--out",
            str(self.telemetry_path),
            "--interval",
            str(self.interval_s),
        ]
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window and self.platform_name == "win32":
            kwargs["creationflags"] = create_no_window
        try:
            self.proc = self._popen(cmd, **kwargs)
            return True
        except OSError:
            self.proc = None
            return False

    def stop(self, timeout_s: float = 2.0) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=timeout_s)
        except Exception:
            pass


class ActiveTurnSession:
    """Server-owned detached generation turn with replayable SSE event log."""

    MAX_EVENTS = 50000

    def __init__(
        self,
        *,
        chat_id: str,
        assistant_message_id: str,
        effort_used: str,
        turn_id: Optional[str] = None,
        finish_now_event: Optional[threading.Event] = None,
    ) -> None:
        self.turn_id = turn_id or uuid.uuid4().hex
        self.chat_id = str(chat_id)
        self.assistant_message_id = str(assistant_message_id)
        self.started_at = time.time()
        self.effort_used = str(effort_used or "high")
        self.cancel_event = threading.Event()
        self.finish_now_event = finish_now_event if finish_now_event is not None else threading.Event()
        self.done = False
        self.finished_at: float = 0.0
        self.cond = threading.Condition(threading.Lock())
        self.events: deque[Tuple[int, str, Dict[str, Any]]] = deque()
        self._next_event_id = 1
        self.active_engine_seq = 0
        self._sock_lock = threading.Lock()
        self._active_sock: Optional[Any] = None

    @property
    def last_event_id(self) -> int:
        with self.cond:
            return self._next_event_id - 1

    def emit(self, event: str, data: Dict[str, Any]) -> int:
        with self.cond:
            eid = self._next_event_id
            self._next_event_id += 1
            if len(self.events) >= self.MAX_EVENTS:
                # Preserve initial meta event if present so re-attaching clients keep metadata.
                if len(self.events) > 1 and self.events[0][1] == "meta":
                    meta_ev = self.events.popleft()
                    self.events.popleft()
                    self.events.appendleft(meta_ev)
                else:
                    self.events.popleft()
            self.events.append((eid, event, data))
            self.cond.notify_all()
            return eid

    def finish(self) -> None:
        with self.cond:
            if not self.done:
                self.done = True
                self.finished_at = time.time()
            self.cond.notify_all()

    def get_events_after(self, after_id: int) -> Tuple[List[Tuple[int, str, Dict[str, Any]]], bool]:
        target = max(0, int(after_id))
        with self.cond:
            batch = [ev for ev in self.events if ev[0] > target]
            return batch, self.done

    def wait_for_events(
        self, after_id: int, timeout: float = 15.0
    ) -> Tuple[List[Tuple[int, str, Dict[str, Any]]], bool]:
        target = max(0, int(after_id))
        with self.cond:
            batch = [ev for ev in self.events if ev[0] > target]
            if batch or self.done:
                return batch, self.done
            self.cond.wait(timeout=timeout)
            batch = [ev for ev in self.events if ev[0] > target]
            return batch, self.done

    def set_active_engine_seq(self, seq: int) -> None:
        with self.cond:
            self.active_engine_seq = max(0, int(seq or 0))

    def get_active_engine_seq(self) -> int:
        with self.cond:
            return int(self.active_engine_seq or 0)

    def set_active_sock(self, sock: Optional[Any]) -> None:
        with self._sock_lock:
            self._active_sock = sock

    def abort_active_sock(self) -> None:
        with self._sock_lock:
            sock = self._active_sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def to_active_dict(self) -> Dict[str, Any]:
        with self.cond:
            return {
                "turn_id": self.turn_id,
                "assistant_message_id": self.assistant_message_id,
                "started_at": self.started_at,
                "effort_used": self.effort_used,
                "last_event_id": self._next_event_id - 1,
            }

    def to_summary(self) -> Dict[str, Any]:
        with self.cond:
            return {
                "turn_id": self.turn_id,
                "chat_id": self.chat_id,
                "assistant_message_id": self.assistant_message_id,
                "started_at": self.started_at,
                "effort_used": self.effort_used,
                "last_event_id": self._next_event_id - 1,
                "done": self.done,
            }


class StudioState:
    """Shared runtime state injected into request handlers."""

    def __init__(
        self,
        db: StudioDB,
        engine_url: str,
        api_key: str = "",
        static_dir: Path = STATIC_DIR,
        telemetry_path: Optional[Path] = None,
        vision_passthrough: bool = False,
        mcp_hub: Optional[McpHub] = None,
        image_fetcher: Optional[Any] = None,
        compaction_enabled: bool = True,
        compaction_manager: Optional[CompactionManager] = None,
        titler: Optional[ChatTitler] = None,
        prompt_suggester: Optional[LocalPromptSuggester] = None,
        next_suggester: Optional[NextPromptSuggester] = None,
        compact_trigger_ratio: float = DEFAULT_COMPACT_TRIGGER_RATIO,
        compact_trigger_tokens: int = DEFAULT_COMPACT_TRIGGER_TOKENS,
        storage_config_path: Optional[Path] = None,
        python_sandbox: Optional[WindowsAppContainerSandbox] = None,
        enable_compute_by_default: bool = False,
    ) -> None:
        self.db = db
        self.engine_url = engine_url.rstrip("/")
        self.api_key = (api_key or "").strip()
        self.static_dir = Path(static_dir).resolve()
        self.telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
        self.storage_config_path = Path(storage_config_path) if storage_config_path is not None else None
        self.vision_passthrough = bool(vision_passthrough)
        self.python_sandbox = python_sandbox if python_sandbox is not None else get_python_sandbox()
        self.enable_compute_by_default = bool(enable_compute_by_default)
        self.mcp_hub = mcp_hub if mcp_hub is not None else McpHub(enabled=True)
        self.image_fetcher = image_fetcher or fetch_safe_image
        self.image_cache = ImageDiskCache(self.db.db_path.parent / "img_cache")
        self.compaction_enabled = bool(compaction_enabled)
        self._live_cache_lock = threading.Lock()
        self._live_cache_ts = 0.0
        self._live_cache_val: Optional[Dict[str, Any]] = None
        self._adapters_cache_lock = threading.Lock()
        self._adapters_cache_ts = 0.0
        self._adapters_cache_val: Optional[Dict[str, Any]] = None
        self._cached_vram_used_gib: Optional[float] = None
        self._cached_vram_total_gib: Optional[float] = None
        self._cached_vision_enabled: bool = bool(vision_passthrough)
        self._cached_ctx_max: int = 0
        self._turn_guard_lock = threading.Lock()
        self._active_turns_by_chat: Dict[str, int] = {}
        self._active_turn_sessions: Dict[str, ActiveTurnSession] = {}
        self._recent_turn_sessions: Dict[str, ActiveTurnSession] = {}
        self._turn_ttl_sec: float = 60.0
        self._persist_finish_events: Dict[str, threading.Event] = {}
        self._lan_sessions_lock = threading.Lock()
        self._lan_sessions: Set[str] = set()
        self._folder_mount_progress_lock = threading.Lock()
        self._folder_mount_progress: Dict[str, Dict[str, Any]] = {}
        self.compaction_manager = (
            compaction_manager
            if compaction_manager is not None
            else CompactionManager(
                db=self.db,
                engine_url=self.engine_url,
                api_key=self.api_key,
                trigger_ratio=compact_trigger_ratio,
                trigger_tokens=compact_trigger_tokens,
                enabled=self.compaction_enabled,
                mcp_enabled=bool(self.mcp_hub.enabled),
                is_chat_busy_fn=self.is_chat_busy,
            )
        )
        self.titler = (
            titler
            if titler is not None
            else ChatTitler(
                db=self.db,
                engine_url=self.engine_url,
                api_key=self.api_key,
                is_idle_fn=self._is_engine_idle_for_titler,
                is_compacting_fn=self.compaction_manager.is_any_active,
            )
        )
        self.prompt_suggester = (
            prompt_suggester if prompt_suggester is not None else LocalPromptSuggester(self.db)
        )
        self.next_suggester = (
            next_suggester
            if next_suggester is not None
            else NextPromptSuggester(
                db=self.db,
                engine_url=self.engine_url,
                api_key=self.api_key,
                get_mode_fn=self.get_autocomplete_mode,
                is_idle_fn=self._is_engine_idle_for_titler,
                is_compacting_fn=self.compaction_manager.is_any_active,
                is_persist_active_fn=self._is_persist_turn_active,
                is_queue_active_fn=self._is_job_queue_active,
            )
        )
        self.job_runner = JobRunner(
            db=self.db,
            start_turn_fn=self.start_turn,
            has_any_active_turn_fn=self.has_any_active_turn,
            is_compacting_fn=self.compaction_manager.is_any_active,
            is_engine_ready_fn=self._is_engine_ready_for_queue,
        )
        try:
            cleanup_stale_ab_runs(self.db)
        except Exception:
            pass

    def _is_engine_ready_for_queue(self) -> Tuple[bool, bool]:
        live = self.get_engine_live(force_refresh=True)
        return bool(live.get("online")), bool(live.get("busy"))

    def start_turn(
        self,
        chat_id: str,
        spec: Dict[str, Any],
        *,
        source: str = "http",
        job_id: Optional[str] = None,
        edit_user_msg_id: Optional[str] = None,
        on_finished: Optional[Any] = None,
    ) -> Tuple[Optional[ActiveTurnSession], int, Optional[Dict[str, Any]]]:
        """Handler-free turn entry point shared by HTTP send, edit, queue runner, and future A/B arms."""
        raw_body = dict(spec) if isinstance(spec, dict) else {}
        if source == "http":
            # Never allow HTTP callers to spoof internal scheduling/cache-control fields (G1).
            for internal_k in ("frozen_memory_tail", "suppress_auto_memory", "priority"):
                raw_body.pop(internal_k, None)

        with self._turn_guard_lock:
            sess = self._active_turn_sessions.get(chat_id)
            if (sess is not None and not sess.done) or self._active_turns_by_chat.get(chat_id, 0) > 0:
                return None, 409, {"error": "Chat already has an active turn"}
            self._active_turns_by_chat[chat_id] = 1

        self.titler.cancel(chat_id)
        self.next_suggester.cancel(chat_id, clear_stored=True)
        err_box: List[Tuple[int, Dict[str, Any]]] = []

        def _sink(code: int, payload: Dict[str, Any]) -> None:
            err_box.append((int(code), dict(payload)))

        shim = object.__new__(StudioRequestHandler)
        turn: Optional[ActiveTurnSession] = None
        try:
            turn = shim._handle_send_message_guarded(
                chat_id,
                raw_body,
                edit_user_msg_id=edit_user_msg_id,
                state_override=self,
                error_sink=_sink,
                job_id=job_id,
                source=source,
                on_finished=on_finished,
            )
        except Exception:
            if turn is None:
                with self._turn_guard_lock:
                    rem = self._active_turns_by_chat.get(chat_id, 1) - 1
                    if rem <= 0:
                        self._active_turns_by_chat.pop(chat_id, None)
                    else:
                        self._active_turns_by_chat[chat_id] = rem
            raise

        if turn is None:
            with self._turn_guard_lock:
                rem = self._active_turns_by_chat.get(chat_id, 1) - 1
                if rem <= 0:
                    self._active_turns_by_chat.pop(chat_id, None)
                else:
                    self._active_turns_by_chat[chat_id] = rem
            if err_box:
                return None, err_box[-1][0], err_box[-1][1]
            return None, 400, {"error": "Turn could not be started"}
        return turn, 200, None

    def _prune_recent_turns_locked(self, now: Optional[float] = None) -> None:
        cur = now if now is not None else time.time()
        expired = [
            cid
            for cid, sess in self._recent_turn_sessions.items()
            if (cur - (sess.finished_at or sess.started_at)) > self._turn_ttl_sec
        ]
        for cid in expired:
            self._recent_turn_sessions.pop(cid, None)

    def has_active_turn(self, chat_id: str) -> bool:
        with self._turn_guard_lock:
            sess = self._active_turn_sessions.get(chat_id)
            if sess is not None and not sess.done:
                return True
            return self._active_turns_by_chat.get(chat_id, 0) > 0

    def is_chat_busy(self, chat_id: str) -> bool:
        return self.has_active_turn(chat_id)

    def attach_turn_session(self, session: ActiveTurnSession) -> None:
        with self._turn_guard_lock:
            self._active_turn_sessions[session.chat_id] = session
            self._recent_turn_sessions.pop(session.chat_id, None)
            self._prune_recent_turns_locked()

    def finish_turn_session(self, session: ActiveTurnSession) -> None:
        session.finish()
        with self._turn_guard_lock:
            if self._active_turn_sessions.get(session.chat_id) is session:
                self._active_turn_sessions.pop(session.chat_id, None)
            self._recent_turn_sessions[session.chat_id] = session
            rem = self._active_turns_by_chat.get(session.chat_id, 1) - 1
            if rem <= 0:
                self._active_turns_by_chat.pop(session.chat_id, None)
            else:
                self._active_turns_by_chat[session.chat_id] = rem
            self._prune_recent_turns_locked()

    def get_active_turn(self, chat_id: str) -> Optional[ActiveTurnSession]:
        with self._turn_guard_lock:
            sess = self._active_turn_sessions.get(chat_id)
            if sess is not None and not sess.done:
                return sess
            return None

    def get_turn_for_stream(self, chat_id: str) -> Optional[ActiveTurnSession]:
        with self._turn_guard_lock:
            self._prune_recent_turns_locked()
            sess = self._active_turn_sessions.get(chat_id)
            if sess is not None:
                return sess
            return self._recent_turn_sessions.get(chat_id)

    def list_active_turns(self) -> List[Dict[str, Any]]:
        with self._turn_guard_lock:
            sessions = [s for s in self._active_turn_sessions.values() if not s.done]
        return [s.to_summary() for s in sessions]

    def stop_turn(self, chat_id: str) -> Tuple[bool, int]:
        with self._turn_guard_lock:
            sess = self._active_turn_sessions.get(chat_id)
        if sess is None or sess.done:
            return False, 0
        sess.cancel_event.set()
        seq_val = sess.get_active_engine_seq()
        if seq_val > 0:
            try:
                self.engine_request_json(
                    "POST",
                    "/api/active/abort",
                    payload={"turn_seq": seq_val},
                    timeout=1.5,
                )
            except Exception:
                pass
        sess.abort_active_sock()
        return True, seq_val

    def create_lan_session(self) -> str:
        sid = secrets.token_urlsafe(32)
        with self._lan_sessions_lock:
            if len(self._lan_sessions) > 256:
                self._lan_sessions.clear()
            self._lan_sessions.add(sid)
        return sid

    def is_valid_lan_session(self, sid: str) -> bool:
        if not sid:
            return False
        with self._lan_sessions_lock:
            return sid in self._lan_sessions

    def revoke_lan_session(self, sid: str) -> None:
        if not sid:
            return
        with self._lan_sessions_lock:
            self._lan_sessions.discard(sid)

    def register_finish_now_event(self, chat_id: str) -> threading.Event:
        ev = threading.Event()
        with self._turn_guard_lock:
            self._persist_finish_events[chat_id] = ev
        return ev

    def unregister_finish_now_event(self, chat_id: str, ev: threading.Event) -> None:
        with self._turn_guard_lock:
            if self._persist_finish_events.get(chat_id) is ev:
                self._persist_finish_events.pop(chat_id, None)

    def trigger_finish_now(self, chat_id: str) -> bool:
        with self._turn_guard_lock:
            ev = self._persist_finish_events.get(chat_id)
        if ev is not None:
            ev.set()
            return True
        return False

    def has_any_active_turn(self) -> bool:
        with self._turn_guard_lock:
            if any(not s.done for s in self._active_turn_sessions.values()):
                return True
            return any(v > 0 for v in self._active_turns_by_chat.values())

    def get_autocomplete_mode(self) -> str:
        try:
            raw = self.db.get_setting(COMPOSER_AUTOCOMPLETE_SETTING_KEY, DEFAULT_AUTOCOMPLETE_MODE)
        except Exception:
            return DEFAULT_AUTOCOMPLETE_MODE
        return normalize_autocomplete_mode(raw, default=DEFAULT_AUTOCOMPLETE_MODE)

    def set_autocomplete_mode(self, mode: str) -> str:
        clean = str(mode or "").strip().lower()
        if clean not in VALID_AUTOCOMPLETE_MODES:
            raise ValueError(f"mode must be one of: {', '.join(VALID_AUTOCOMPLETE_MODES)}")
        self.db.set_setting(COMPOSER_AUTOCOMPLETE_SETTING_KEY, clean)
        if clean != "hybrid":
            self.next_suggester.cancel(clear_stored=True)
        return clean

    def _is_persist_turn_active(self) -> bool:
        with self._turn_guard_lock:
            return any(
                (not s.done and str(getattr(s, "effort_used", "")).lower() == "persist")
                for s in self._active_turn_sessions.values()
            )

    def _is_job_queue_active(self) -> bool:
        try:
            if self.db.is_closed():
                return False
            conn = self.db._get_conn()
            row = conn.execute(
                "SELECT 1 FROM turn_jobs WHERE state = 'running' LIMIT 1"
            ).fetchone()
            if row is not None:
                return True
            q_row = conn.execute(
                "SELECT 1 FROM turn_jobs WHERE state = 'queued' LIMIT 1"
            ).fetchone()
            if q_row is not None:
                paused_val = str(self.db.get_setting("queue_paused", "0") or "0").strip().lower()
                if paused_val not in ("1", "true", "yes", "on"):
                    return True
        except Exception:
            return False
        return False

    def _is_engine_idle_for_titler(self) -> bool:
        if self.has_any_active_turn():
            return False
        live = self.get_engine_live()
        return bool(live.get("online")) and not bool(live.get("busy"))

    def engine_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"X-MegaSlot-Client": "megaslot-studio"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def engine_request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 2.5,
    ) -> Tuple[int, Optional[Dict[str, Any]], str]:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, base_path = _open_engine_connection(self.engine_url, timeout=timeout)
            headers = self.engine_headers({"Accept": "application/json"})
            body_bytes: Optional[bytes] = None
            if payload is not None:
                body_bytes = json.dumps(payload).encode("utf-8")
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(len(body_bytes))
            conn.request(method, f"{base_path}{path}", body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            text = raw.decode("utf-8", errors="replace")
            try:
                parsed = json.loads(text) if text else {}
            except json.JSONDecodeError:
                parsed = None
            return resp.status, parsed if isinstance(parsed, dict) else None, text
        except Exception as exc:
            return 0, None, str(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def get_engine_status(self, timeout: float = 1.8) -> Dict[str, Any]:
        status, snap, _ = self.engine_request_json("GET", "/api/ui-snapshot", timeout=timeout)
        if status >= 200 and status < 300 and isinstance(snap, dict):
            health = snap.get("health") if isinstance(snap.get("health"), dict) else {}
            stats = snap.get("stats") if isinstance(snap.get("stats"), dict) else {}
            vram = stats.get("vram") if isinstance(stats.get("vram"), dict) else {}
            ctx = stats.get("context") if isinstance(stats.get("context"), dict) else {}
            active = stats.get("active") if isinstance(stats.get("active"), dict) else {}
            ls = snap.get("live_session") if isinstance(snap.get("live_session"), dict) else {}
            cur = ls.get("current") if isinstance(ls.get("current"), dict) else {}
            gpu = snap.get("gpu_telemetry") if isinstance(snap.get("gpu_telemetry"), dict) else {}
            if not gpu.get("available"):
                local_gpu = read_fresh_gpu_telemetry(self.telemetry_path)
                if local_gpu:
                    gpu = dict(local_gpu)
                    gpu["available"] = True

            active_seq = snap.get("active_turn_seq")
            if not isinstance(active_seq, int):
                active_seq = stats.get("active_turn_seq")
            if not isinstance(active_seq, int):
                active_seq = cur.get("seq") if cur.get("active") else 0
            if not isinstance(active_seq, int):
                active_seq = 0

            active_session = str(
                cur.get("session_id")
                or cur.get("chat_id")
                or active.get("session_id")
                or active.get("chat_id")
                or ls.get("session_id")
                or ""
            )

            engine_caps = stats.get("capabilities") if isinstance(stats.get("capabilities"), dict) else {}
            engine_vision = bool(
                health.get("vision")
                or stats.get("vision")
                or stats.get("supports_vision")
                or engine_caps.get("vision")
                or self.vision_passthrough
            )
            used_mib = float(vram.get("used_mib") or 0.0)
            total_mib = float(vram.get("total_mib") or 0.0)
            ctx_max_val = int(ctx.get("max_context") or 0)
            with self._live_cache_lock:
                if total_mib > 0.0:
                    self._cached_vram_used_gib = round(used_mib / 1024.0, 2)
                    self._cached_vram_total_gib = round(total_mib / 1024.0, 2)
                self._cached_vision_enabled = engine_vision
                if ctx_max_val > 0:
                    self._cached_ctx_max = ctx_max_val
            return {
                "online": True,
                "engine_url": self.engine_url,
                "has_api_key": bool(self.api_key),
                "vision_enabled": engine_vision,
                "model_id": stats.get("model_id") or health.get("model_id") or "megaslot",
                "backend": stats.get("backend") or health.get("backend") or "",
                "kv_cache": stats.get("kv_cache") or "",
                "busy": bool(stats.get("busy") or ls.get("active") or cur.get("active")),
                "active_turn_seq": active_seq,
                "active_req_id": active.get("req_id") or 0,
                "active_session_id": active_session,
                "active_phase": cur.get("phase") or active.get("phase") or "idle",
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
                "ctx_seq_len": int(ctx.get("seq_len") or 0),
                "ctx_max": int(ctx.get("max_context") or 0),
                "live_decode_tps": float(cur.get("live_decode_tps") or active.get("live_decode_tps") or 0.0),
                "gpu_available": bool(gpu.get("available")),
                "gpu_source": str(gpu.get("source") or ""),
                "gpu_util_pct": float(gpu.get("gpu_util_pct") or gpu.get("duty_busy_pct") or 0.0),
                "gpu_power_w": float(gpu.get("power_w") or 0.0),
                "gpu_temp_edge_c": float(gpu.get("temp_edge_c") or 0.0),
                "gpu_temp_hotspot_c": float(gpu.get("temp_hotspot_c") or 0.0),
                "gpu_fan_pct": float(gpu.get("fan_pct") or 0.0),
            }

        # Fallback to bare /health for minimal servers.
        h_status, h_json, _ = self.engine_request_json("GET", "/health", timeout=timeout)
        online = 200 <= h_status < 300
        local_gpu = read_fresh_gpu_telemetry(self.telemetry_path)
        return {
            "online": online,
            "engine_url": self.engine_url,
            "has_api_key": bool(self.api_key),
            "vision_enabled": bool((h_json or {}).get("vision") or self.vision_passthrough),
            "model_id": (h_json or {}).get("model_id") or ("megaslot" if online else "OFFLINE"),
            "backend": (h_json or {}).get("backend") or "",
            "kv_cache": "",
            "busy": False,
            "active_turn_seq": 0,
            "active_req_id": 0,
            "active_session_id": "",
            "active_phase": "idle",
            "vram_used_mib": 0.0,
            "vram_total_mib": 0.0,
            "ctx_seq_len": 0,
            "ctx_max": 0,
            "live_decode_tps": 0.0,
            "gpu_available": bool(local_gpu),
            "gpu_source": str((local_gpu or {}).get("source") or ""),
            "gpu_util_pct": float((local_gpu or {}).get("gpu_util_pct") or 0.0),
            "gpu_power_w": float((local_gpu or {}).get("power_w") or 0.0),
            "gpu_temp_edge_c": float((local_gpu or {}).get("temp_edge_c") or 0.0),
            "gpu_temp_hotspot_c": float((local_gpu or {}).get("temp_hotspot_c") or 0.0),
            "gpu_fan_pct": float((local_gpu or {}).get("fan_pct") or 0.0),
        }

    def get_engine_live(
        self,
        since_seq: int = 0,
        force_refresh: bool = False,
        *,
        include_internal_session: bool = False,
    ) -> Dict[str, Any]:
        """Pure-CPU live telemetry poll via /api/live-session (cached 300ms, zero /api/ui-snapshot)."""
        now_m = time.monotonic()
        with self._live_cache_lock:
            if (
                not force_refresh
                and not include_internal_session
                and self._live_cache_val is not None
                and (now_m - self._live_cache_ts) < 0.300
            ):
                cached = dict(self._live_cache_val)
                te = self.titler.last_title_event()
                if te is not None:
                    cached["title_event"] = te
                return cached
            cached_vram_used_gib = self._cached_vram_used_gib
            cached_vram_total_gib = self._cached_vram_total_gib

        seq_param = max(0, int(since_seq or 0))
        status, ls, _ = self.engine_request_json(
            "GET", f"/api/live-session?since_seq={seq_param}", timeout=0.8
        )
        local_gpu = read_fresh_gpu_telemetry(self.telemetry_path)
        internal_session_id = ""
        if 200 <= status < 300 and isinstance(ls, dict):
            c = ls.get("current") if isinstance(ls.get("current"), dict) else {}
            on = bool(c.get("active"))
            internal_session_id = str(
                c.get("session_id")
                or c.get("chat_id")
                or ls.get("session_id")
                or ""
            ) if on else ""
            raw_queued = ls.get("queued")
            queued = [t for t in raw_queued if isinstance(t, dict)] if isinstance(raw_queued, list) else []
            ls_gpu = ls.get("gpu_telemetry")
            if isinstance(ls_gpu, dict) and ls_gpu.get("available"):
                gpu = ls_gpu
            else:
                gpu = local_gpu or {}
            gpu_util = gpu.get("gpu_util_pct")
            if gpu_util is None:
                gpu_util = gpu.get("duty_busy_pct")
            # Explicit allowlist: NEVER forward reasoning, content, prompt_preview, or session_key.
            result: Dict[str, Any] = {
                "online": True,
                "busy": on,
                "latest_seq": ls.get("latest_seq", 0),
                "seq": c.get("seq") if on else None,
                "client": c.get("client") if on else None,
                "phase": c.get("phase") if on else "idle",
                "prefill_tps": c.get("live_prefill_tps") if on else None,
                "prefill_pct": c.get("prefill_pct") if on else None,
                "prefill_eta_s": c.get("prefill_eta_s") if on else None,
                "prefill_done": c.get("prefill_done_toks") if on else None,
                "prefill_total": c.get("prefill_total_toks") if on else None,
                "decode_tps": c.get("live_decode_tps") if on else None,
                "think_tokens": c.get("reasoning_tokens") if on else None,
                "answer_tokens": c.get("answer_tokens") if on else None,
                "prompt_tokens": c.get("prompt_tokens"),
                "prefix_hit": c.get("prefix_hit"),
                "prefix_hit_pct": c.get("prefix_hit_ratio"),
                "mtp_accept_pct": c.get("spec_accept_pct") if c.get("spec_verified") else None,
                "ctx_max": ls.get("max_context", 0),
                "queue_depth": len(queued),
                "own_queued": any(t.get("client") == "megaslot-studio" for t in queued),
                "gpu_util_pct": gpu_util,
                "gpu_power_w": gpu.get("power_w"),
                "gpu_temp_hotspot_c": gpu.get("temp_hotspot_c"),
                "gpu_temp_edge_c": gpu.get("temp_edge_c"),
                "gpu_fan_pct": gpu.get("fan_pct"),
                "vram_used_gib": cached_vram_used_gib,
                "vram_total_gib": cached_vram_total_gib,
            }
        else:
            gpu = local_gpu or {}
            gpu_util = gpu.get("gpu_util_pct")
            if gpu_util is None:
                gpu_util = gpu.get("duty_busy_pct")
            result = {
                "online": False,
                "busy": False,
                "latest_seq": 0,
                "seq": None,
                "client": None,
                "phase": "offline",
                "prefill_tps": None,
                "prefill_pct": None,
                "prefill_eta_s": None,
                "prefill_done": None,
                "prefill_total": None,
                "decode_tps": None,
                "think_tokens": None,
                "answer_tokens": None,
                "prompt_tokens": None,
                "prefix_hit": None,
                "prefix_hit_pct": None,
                "mtp_accept_pct": None,
                "ctx_max": 0,
                "queue_depth": 0,
                "own_queued": False,
                "gpu_util_pct": gpu_util,
                "gpu_power_w": gpu.get("power_w"),
                "gpu_temp_hotspot_c": gpu.get("temp_hotspot_c"),
                "gpu_temp_edge_c": gpu.get("temp_edge_c"),
                "gpu_fan_pct": gpu.get("fan_pct"),
                "vram_used_gib": cached_vram_used_gib,
                "vram_total_gib": cached_vram_total_gib,
            }

        with self._live_cache_lock:
            self._live_cache_ts = time.monotonic()
            self._live_cache_val = dict(result)
        out = dict(result)
        if include_internal_session:
            out["_internal_session_id"] = internal_session_id
        te = self.titler.last_title_event()
        if te is not None:
            out["title_event"] = te
        return out

    def get_adapters(self, timeout: float = 1.5, *, force_refresh: bool = False) -> Dict[str, Any]:
        """Proxy & cache LoRA adapters from engine GET /v1/models with safe offline fallback."""
        now = time.monotonic()
        if not force_refresh:
            with self._adapters_cache_lock:
                if self._adapters_cache_val is not None and (now - self._adapters_cache_ts) < 15.0:
                    return dict(self._adapters_cache_val)
        status, parsed, _ = self.engine_request_json("GET", "/v1/models", timeout=timeout)
        adapters: List[str] = []
        default_model = ""
        online = False
        source = "fallback"
        if 200 <= status < 300 and isinstance(parsed, dict):
            online = True
            source = "engine"
            seen: Set[str] = set()

            def _add_adapter(val: Any) -> None:
                name = ""
                if isinstance(val, str):
                    name = val.strip()
                elif isinstance(val, dict):
                    name = str(val.get("id") or val.get("name") or "").strip()
                if name and name not in seen:
                    seen.add(name)
                    adapters.append(name)

            raw_top = parsed.get("adapters") or parsed.get("lora_adapters")
            if isinstance(raw_top, list):
                for item in raw_top:
                    _add_adapter(item)
            raw_data = parsed.get("data")
            if isinstance(raw_data, list):
                for entry in raw_data:
                    if not isinstance(entry, dict):
                        continue
                    eid = str(entry.get("id") or "").strip()
                    obj_type = str(entry.get("object") or "").strip().lower()
                    if not default_model and eid and obj_type != "adapter":
                        default_model = eid
                    if obj_type == "adapter" or entry.get("is_adapter") is True:
                        _add_adapter(eid)
                    sub_adapters = entry.get("adapters") or entry.get("lora_adapters")
                    if isinstance(sub_adapters, list):
                        for sa in sub_adapters:
                            _add_adapter(sa)
        result: Dict[str, Any] = {
            "adapters": adapters,
            "default_model": default_model,
            "online": online,
            "source": source,
        }
        with self._adapters_cache_lock:
            self._adapters_cache_ts = time.monotonic()
            self._adapters_cache_val = dict(result)
        return result

    def warm_chat_prefix_async(
        self,
        *,
        chat: Dict[str, Any],
        messages: List[Dict[str, Any]],
        timeout: float = 2.0,
    ) -> None:
        """Best-effort non-blocking POST /api/warm for preloaded folder prefixes."""
        payload: Dict[str, Any] = {
            "model": "megaslot",
            "messages": apply_ephemeral_cache_controls(messages, max_breakpoints=4),
        }
        if chat.get("lora_adapter") is not None:
            payload["lora_adapter"] = str(chat["lora_adapter"])

        def _worker() -> None:
            try:
                self.engine_request_json("POST", "/api/warm", payload=payload, timeout=timeout)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()


def _serialize_mounted_folders(
    st: StudioState, chat_id: str, folders: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    ctx_max = effective_folder_ctx_max(int(st._cached_ctx_max or 0))
    out: List[Dict[str, Any]] = []
    for f in folders or []:
        p_str = str(f.get("path") or "")
        fid = str(f.get("id") or make_folder_id(p_str))
        fmap = f.get("files") if isinstance(f.get("files"), dict) else {}
        doc_ids = [
            str(m["doc_id"])
            for m in fmap.values()
            if isinstance(m, dict) and m.get("doc_id")
        ]
        t_stats = st.db.get_folder_token_stats(chat_id, doc_ids) if doc_ids else {"est_tokens": 0}
        est_tok = int(t_stats.get("est_tokens") or 0)
        out.append(
            {
                "id": fid,
                "path": p_str,
                "name": Path(p_str).name,
                "file_count": len(fmap),
                "preload_full": bool(f.get("preload_full", 0)),
                "est_tokens": est_tok,
                "ctx_max": ctx_max,
                "fits_context": fits_folder_context(est_tok, ctx_max),
            }
        )
    return out


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, SO_REUSEADDR allows silent double-binding of an occupied port.
    allow_reuse_address = (sys.platform != "win32")

    def __init__(self, server_address: Tuple[str, int], state: StudioState) -> None:
        self.studio_state = state
        super().__init__(server_address, StudioRequestHandler)
        try:
            self.studio_state.job_runner.start()
        except Exception:
            pass

    def server_close(self) -> None:
        try:
            self.studio_state.job_runner.stop(timeout=2.0)
        except Exception:
            pass
        try:
            self.studio_state.titler.stop(timeout=1.5)
        except Exception:
            pass
        try:
            self.studio_state.next_suggester.stop(timeout=1.5)
        except Exception:
            pass
        super().server_close()


_CHAT_ITEM_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)$")
_CHAT_EXPORT_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/export$")
_CHAT_MSGS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/messages$")
_CHAT_STOP_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/stop$")
_CHAT_STREAM_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/stream$")
_CHAT_MSG_EDIT_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/messages/([A-Za-z0-9_-]+)/edit$")
_CHAT_MSG_VERS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/messages/([A-Za-z0-9_-]+)/versions$")
_CHAT_MSG_VER_ONE_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/messages/([A-Za-z0-9_-]+)/versions/(\d+)$")
_CHAT_MSG_VERS_SELECT_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/messages/([A-Za-z0-9_-]+)/versions/select$")
_CHAT_TREE_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/tree$")
_CHAT_AB_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/(?:ab|ab-run|ab-runs)$")
_AB_ITEM_RE = re.compile(r"^/api/ab/([A-Za-z0-9_-]+)$")
_AB_CANCEL_RE = re.compile(r"^/api/ab/([A-Za-z0-9_-]+)/cancel$")
_AB_WINNER_RE = re.compile(r"^/api/ab/([A-Za-z0-9_-]+)/(?:winner|adopt)$")
_BACKUP_DOWNLOAD_RE = re.compile(r"^/api/backups?/([A-Za-z0-9._-]+)/download$")
_CHAT_BUNDLE_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/(?:bundle|package)$")
_PROJ_BUNDLE_RE = re.compile(r"^/api/projects/([A-Za-z0-9_-]+)/(?:bundle|package)$")
_CHAT_ROLLBACK_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/rollback$")
_CHAT_FINISH_NOW_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/finish-now$")
_CHAT_BRANCH_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/branch$")
_CHAT_COMPACT_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/compact$")
_CHAT_COMPACTION_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/compaction$")
_CHAT_ARCHIVE_COMPACT_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/archive/compact$")
_CHAT_RETITLE_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/retitle$")
_CHAT_FOLDERS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/folders$")
_CHAT_FOLDER_MOUNT_STATUS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/folders/mount-status$")
_CHAT_FOLDER_PRELOAD_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/folders/([A-Za-z0-9_-]+)/preload$")
_CHAT_APPROVE_URL_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/approve-url$")
_CHAT_TOOLS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/tools$")
_CHAT_CORPUS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/corpus$")
_CHAT_ARTIFACTS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/artifacts$")
_CHAT_ARTIFACT_ITEM_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/artifacts/([A-Za-z0-9_-]+)$")
_CHAT_ARTIFACT_VER_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/artifacts/([A-Za-z0-9_-]+)/versions/(\d+)$")
_CHAT_ARTIFACT_VER_RAW_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/artifacts/([A-Za-z0-9_-]+)/versions/(\d+)/raw$")
_CHAT_ARTIFACT_VERS_POST_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/artifacts/([A-Za-z0-9_-]+)/versions$")
_CHAT_ARTIFACT_DIFF_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/artifacts/([A-Za-z0-9_-]+)/diff$")
_CHAT_ARTIFACT_DRAFT_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/artifacts/([A-Za-z0-9_-]+)/to-draft$")
_CHAT_JOBS_RE = re.compile(r"^/api/chats/([A-Za-z0-9_-]+)/jobs$")
_JOB_ITEM_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)$")
_JOB_ACTION_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)/(cancel|retry|continue)$")
_PROMPT_ITEM_RE = re.compile(r"^/api/prompts/([A-Za-z0-9_-]+)$")
_SYS_PROMPT_SCOPE_NOTE = (
    "Studio Chat only — external engine API (/v1/chat/completions, pi, etc.) is unaffected."
)
_SYS_PROMPT_SETTING_KEY = "studio_system_prompt"
_SYS_PROMPT_MAX_CHARS = 32_000


def _system_prompt_settings_payload(db: StudioDB) -> Dict[str, Any]:
    custom = db.get_setting(_SYS_PROMPT_SETTING_KEY, "").strip()
    is_custom = bool(custom) and custom != BASE_PROMPT.strip()
    if not is_custom:
        custom = ""
    return {
        "default_prompt": BASE_PROMPT,
        "custom_prompt": custom,
        "effective_prompt": custom if is_custom else BASE_PROMPT,
        "is_custom": is_custom,
        "scope_note": _SYS_PROMPT_SCOPE_NOTE,
    }
_ATT_ITEM_RE = re.compile(r"^/api/attachments/([A-Za-z0-9_-]+)$")
_CHAT_IMG_RE = re.compile(r"^/api/img/([A-Za-z0-9_-]+)/(\d+)$")
_PROJ_ITEM_RE = re.compile(r"^/api/projects/([A-Za-z0-9_-]+)$")
_MEM_ITEM_RE = re.compile(r"^/api/memories/([A-Za-z0-9_-]+)$")
_MEM_APPROVE_RE = re.compile(r"^/api/memories/([A-Za-z0-9_-]+)/approve$")
_MEM_UNDO_RE = re.compile(r"^/api/memories/([A-Za-z0-9_-]+)/undo$")


def _chat_tool_pack_flags(st: StudioState, chat: Dict[str, Any]) -> Dict[str, bool]:
    """Active tool packs for a chat (mirrors CompactionManager._chat_tool_flags + live latches)."""
    chat_id = str(chat.get("id") or "")
    web_mode = str(chat.get("web_mode") or "off").strip().lower()
    web_ever = bool(chat.get("web_tools_ever_enabled")) or (web_mode != "off" and st.mcp_hub.enabled)
    return {
        "web": bool(st.mcp_hub.enabled and web_ever),
        "recall": bool(st.compaction_enabled and chat.get("compaction_enabled", 1)),
        "docs": bool(chat.get("corpus_tools_ever_enabled")) or bool(st.db.get_chat_mounted_folders(chat_id)),
        "table": bool(chat.get("table_tools_ever_enabled")) or st.db.chat_has_tabular_attachments(chat_id),
        "compute": bool(chat.get("compute_tools_ever_enabled")),
    }


def _chat_corpus_doc_count(db: StudioDB, chat_id: str) -> int:
    """Return the corpus document count without making chat reloads fragile."""
    try:
        try:
            overview = db.get_chat_corpus_overview(chat_id=chat_id)
        except TypeError:
            # Older/test doubles may expose a positional-only signature.
            overview = db.get_chat_corpus_overview(chat_id)
        if isinstance(overview, dict):
            totals = overview.get("totals") or {}
            if isinstance(totals, dict) and totals.get("doc_count") is not None:
                return max(0, int(totals["doc_count"]))
            docs = overview.get("docs") or overview.get("documents") or []
            return len(docs) if isinstance(docs, list) else 0
        if isinstance(overview, list):
            # Current StudioDB returns one row per indexed corpus document.
            return len(overview)
    except Exception:
        return 0
    return 0


def _chat_ux_metadata(st: StudioState, chat: Dict[str, Any]) -> Dict[str, Any]:
    """Add compact, backward-compatible cockpit metadata to a chat payload."""
    chat_id = str(chat.get("id") or "")
    try:
        approved_urls = st.db.get_chat_approved_urls(chat_id)
        if not isinstance(approved_urls, list):
            approved_urls = []
    except Exception:
        approved_urls = []
    return {
        "active_packs": {
            "web": bool(chat.get("web_tools_ever_enabled")),
            "compute": bool(chat.get("compute_tools_ever_enabled")),
            "table": bool(chat.get("table_tools_ever_enabled")),
            "corpus": bool(chat.get("corpus_tools_ever_enabled")),
        },
        "corpus_doc_count": _chat_corpus_doc_count(st.db, chat_id),
        "approved_urls": approved_urls,
    }


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30.0
    server: StudioServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("MEGASLOT_STUDIO_QUIET") == "1":
            return
        super().log_message(format, *args)

    def _state(self) -> StudioState:
        return self.server.studio_state

    def _bound_port(self) -> int:
        return int(self.server.server_address[1])

    def _validate_request_framing(self) -> Tuple[bool, str]:
        if self.headers.get("Transfer-Encoding") is not None:
            return False, "Transfer-Encoding request header rejected"
        cl_vals = self.headers.get_all("Content-Length") or []
        if len(cl_vals) > 1:
            norm = {v.strip() for v in cl_vals}
            if len(norm) > 1:
                return False, "Conflicting Content-Length headers rejected"
        for raw_v in cl_vals:
            stripped = raw_v.strip()
            if "," in stripped or not stripped.isdigit():
                return False, "Invalid Content-Length header"
        return True, ""

    def _health_cors_origin(self) -> Optional[str]:
        """Allow safe cross-origin read-only probes ONLY on /health (e.g. :4481 Console -> :4482/health)."""
        origin_hdr = (self.headers.get("Origin") or "").strip()
        if not origin_hdr:
            return None
        try:
            parsed = urllib.parse.urlsplit(origin_hdr)
        except ValueError:
            return None
        if parsed.scheme not in ("http", "https"):
            return None
        if (parsed.hostname or "").lower() not in _allowed_request_hosts():
            return None
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            return None
        return origin_hdr

    def _security_ok(self) -> bool:
        frame_ok, frame_reason = self._validate_request_framing()
        if not frame_ok:
            self._send_json(400, {"error": frame_reason}, force_close=True)
            return False
        path = urllib.parse.urlsplit(self.path).path
        host_hdr = self.headers.get("Host", "")
        origin_hdr = self.headers.get("Origin")
        # Read-only /health allows loopback cross-port probes from MegaSlot Console (:4481).
        if path == "/health" and self.command in ("GET", "HEAD", "OPTIONS") and self._health_cors_origin():
            ok, reason = _validate_loopback_request(host_hdr, None, self._bound_port())
        else:
            ok, reason = _validate_loopback_request(host_hdr, origin_hdr, self._bound_port())
        if not ok:
            self._send_json(403, {"error": reason}, force_close=True)
            return False
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if path.startswith("/api/") and sec_fetch_site == "cross-site":
            self._send_json(403, {"error": "Forbidden cross-site API request"}, force_close=True)
            return False
        if not self._lan_auth_ok(path):
            return False
        return True

    def _lan_auth_ok(self, path: str) -> bool:
        if not _lan_auth_enabled():
            return True
        if _is_loopback_host(self.headers.get("Host", "")):
            return True
        if not path.startswith("/api/") or path in ("/api/auth/login", "/api/auth/logout"):
            return True
        expected = _lan_auth_token()
        if expected:
            auth_hdr = (self.headers.get("Authorization") or "").strip()
            if auth_hdr.lower().startswith("bearer "):
                supplied = auth_hdr[7:].strip()
                if supplied and hmac.compare_digest(supplied, expected):
                    return True
        cookie_val = _extract_cookie_value(self.headers.get("Cookie", ""), LAN_AUTH_COOKIE_NAME)
        if cookie_val and self._state().is_valid_lan_session(cookie_val):
            return True
        self._send_json(401, {"error": "auth_required"}, force_close=True)
        return False

    def _send_common_headers(self, force_close: bool = True) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Content-Security-Policy", _build_csp_header(self._state().engine_url))
        if force_close:
            self.send_header("Connection", "close")
            self.close_connection = True

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: Optional[Dict[str, str]] = None,
        force_close: bool = True,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self._send_common_headers(force_close=force_close)
        try:
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        force_close: bool = True,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs: Dict[str, str] = {"Cache-Control": "no-store"}
        if extra_headers:
            hdrs.update(extra_headers)
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            body,
            extra_headers=hdrs,
            force_close=force_close,
        )

    def _read_json_body(self, max_bytes: int = 16 * 1024 * 1024) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        try:
            length = int(raw_len)
        except ValueError:
            raise ValueError("Invalid Content-Length header")
        if length < 0 or length > max_bytes:
            raise ValueError("Request body too large")
        if length == 0:
            return {}
        data = self.rfile.read(length)
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _send_chunked_bytes(self, data: bytes) -> None:
        if not data:
            return
        frame = f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"
        self.wfile.write(frame)
        self.wfile.flush()

    def _finish_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _send_sse_event(self, event: str, data: Dict[str, Any], event_id: Optional[int] = None) -> None:
        id_line = f"id: {event_id}\n" if event_id is not None else ""
        frame = f"{id_line}event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
        self._send_chunked_bytes(frame)

    def _stream_turn_session(self, turn: ActiveTurnSession, after_id: int = 0) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self._send_common_headers(force_close=True)
        try:
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

        last_id = max(0, int(after_id))
        try:
            while True:
                batch, is_done = turn.wait_for_events(last_id, timeout=15.0)
                for eid, evt_name, evt_data in batch:
                    self._send_sse_event(evt_name, evt_data, event_id=eid)
                    last_id = eid
                if is_done:
                    tail, _ = turn.get_events_after(last_id)
                    for eid, evt_name, evt_data in tail:
                        self._send_sse_event(evt_name, evt_data, event_id=eid)
                        last_id = eid
                    break
                if not batch:
                    self._send_chunked_bytes(b": keepalive\n\n")
            self._finish_chunked()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            # Subscriber disconnected; detached turn worker continues undisturbed.
            return

    def _serve_static(self, rel_path: str) -> None:
        static_dir = self._state().static_dir
        clean = rel_path.lstrip("/")
        if clean in ("", "index.html"):
            target = static_dir / "index.html"
        elif clean.startswith("static/"):
            target = static_dir / clean[len("static/") :]
        else:
            self._send_json(404, {"error": "Not found"})
            return
        try:
            resolved = target.resolve()
            resolved.relative_to(static_dir)
        except (ValueError, OSError):
            self._send_json(403, {"error": "Forbidden path"})
            return
        if not resolved.is_file():
            self._send_json(404, {"error": "Static file not found"})
            return
        ctype = _CONTENT_TYPES.get(resolved.suffix.lower())
        if not ctype:
            ctype = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        data = resolved.read_bytes()
        self._send_bytes(
            200,
            ctype,
            data,
            extra_headers={"Cache-Control": "no-cache"},
        )

    def _read_upload_bytes(self, *, max_bytes: int = 256 * 1024 * 1024) -> Tuple[str, bytes]:
        """Read raw binary body or multipart/form-data file upload with strict size cap."""
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length <= 0:
            raise ValueError("Empty upload body")
        if length > max_bytes:
            raise ValueError(f"Upload exceeds size limit ({max_bytes} bytes)")
        raw = self.rfile.read(length)
        ctype = (self.headers.get("Content-Type") or "").strip()
        if "multipart/form-data" in ctype.lower():
            fname, _part_ctype, data = parse_multipart_file(ctype, raw)
            if not isinstance(data, (bytes, bytearray)):
                raise ValueError("Invalid multipart file data")
            return str(fname or "upload"), bytes(data)
        return "", raw

    def do_OPTIONS(self) -> None:  # noqa: N802
        if not self._security_ok():
            return
        extra: Dict[str, str] = {}
        if urllib.parse.urlsplit(self.path).path == "/health":
            cors_origin = self._health_cors_origin()
            if cors_origin:
                extra["Access-Control-Allow-Origin"] = cors_origin
                extra["Access-Control-Allow-Methods"] = "GET, HEAD, OPTIONS"
                extra["Vary"] = "Origin"
        self._send_bytes(204, "text/plain; charset=utf-8", b"", extra_headers=extra or None)

    def do_GET(self) -> None:  # noqa: N802
        if not self._security_ok():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        st = self._state()

        if path == "/favicon.ico":
            self._send_bytes(204, "image/x-icon", b"", extra_headers={"Cache-Control": "public, max-age=86400"})
            return

        if path == "/health":
            eng = st.get_engine_status(timeout=1.2)
            body = json.dumps(
                {
                    "status": "ok",
                    "service": "megaslot-studio",
                    "version": __version__,
                    "engine_url": st.engine_url,
                    "engine_online": bool(eng["online"]),
                },
                ensure_ascii=False,
            ).encode("utf-8")
            extra_hdrs: Dict[str, str] = {"Cache-Control": "no-store"}
            cors_origin = self._health_cors_origin()
            if cors_origin:
                extra_hdrs["Access-Control-Allow-Origin"] = cors_origin
                extra_hdrs["Vary"] = "Origin"
            self._send_bytes(200, "application/json; charset=utf-8", body, extra_headers=extra_hdrs)
            return

        if path == "/api/config":
            self._send_json(
                200,
                {
                    "version": __version__,
                    "engine_url": st.engine_url,
                    "has_api_key": bool(st.api_key),
                    "vision_passthrough": bool(st.vision_passthrough),
                    "mcp_enabled": bool(st.mcp_hub.enabled),
                    "compaction_enabled": bool(st.compaction_enabled),
                    "max_attachments_per_msg": MAX_ATTACHMENTS_PER_MSG,
                    "max_file_bytes": MAX_FILE_BYTES,
                    "max_image_bytes": MAX_IMAGE_BYTES,
                    "effort_tool_limits": dict(EFFORT_MAX_TOOL_CALLS),
                    "prompt_version_current": CURRENT_PROMPT_VERSION,
                    "compute_default_enabled": bool(st.enable_compute_by_default),
                    "console_public_url": _console_public_url(),
                    "lan_auth_enabled": _lan_auth_enabled(),
                    "composer_autocomplete": st.get_autocomplete_mode(),
                },
            )
            return

        if path == "/api/composer/suggest":
            ac_mode = st.get_autocomplete_mode()
            if ac_mode == "off":
                self._send_json(200, {"suggestion": "", "source": "none", "mode": "off"})
                return
            q = (qs.get("q") or [""])[0]
            chat_id = (qs.get("chat_id") or [""])[0].strip()
            project_id = (qs.get("project_id") or [""])[0].strip()
            req_mode = (qs.get("mode") or [""])[0].strip().lower()
            if req_mode not in ("prefix", "next"):
                req_mode = "next" if not q else "prefix"
            if q:
                st.next_suggester.cancel(chat_id or None)
            if req_mode == "next" or not q:
                if ac_mode == "hybrid" and chat_id:
                    sug = st.next_suggester.get_suggestion(chat_id)
                    if sug:
                        self._send_json(200, {"suggestion": sug, "source": "post_turn", "mode": ac_mode})
                        return
                self._send_json(200, {"suggestion": "", "source": "none", "mode": ac_mode})
                return
            if not project_id and chat_id:
                try:
                    c_meta = st.db.get_chat(chat_id, include_messages=False)
                    if c_meta:
                        project_id = str(c_meta.get("project_id") or "")
                except Exception:
                    project_id = ""
            suggestion, source = st.prompt_suggester.suggest(q, project_id=project_id)
            self._send_json(200, {"suggestion": suggestion, "source": source, "mode": ac_mode})
            return

        if path == "/api/turns/active":
            self._send_json(200, {"turns": st.list_active_turns()})
            return

        if path == "/api/jobs":
            self._send_json(200, list_jobs(st.db))
            return

        if path == "/api/mcp/status":
            self._send_json(200, st.mcp_hub.get_status())
            return

        if path == "/api/settings/system-prompt":
            self._send_json(200, _system_prompt_settings_payload(st.db))
            return

        if path == "/api/settings/storage":
            cfg_file = st.storage_config_path
            has_saved_cfg = bool(
                (cfg_file is not None and cfg_file.is_file())
                or (cfg_file is None and (Path(os.environ.get("MEGASLOT_STORAGE_CONFIG", "").strip()).expanduser().is_file() if os.environ.get("MEGASLOT_STORAGE_CONFIG", "").strip() else (Path.home() / ".megaslot" / "storage_config.json").is_file()))
            )
            cfg = load_storage_config(cfg_file) if has_saved_cfg else {}
            stats = st.db.get_storage_stats()
            active_db = str(st.db.db_path)
            cfg_db = str(cfg.get("db_path") or active_db)
            stats["configured_db_path"] = cfg_db
            stats["configured_archive_dir"] = str(st.db.archive_store.archive_dir)
            stats["db_restart_required"] = (Path(cfg_db).resolve() != Path(active_db).resolve())
            stats["compression_profiles"] = list(VALID_COMPRESSION_PROFILES)
            self._send_json(200, stats)
            return

        if path == "/api/image-proxy":
            # Hardened against zero-click Markdown <img src="/api/image-proxy?..."> exfiltration:
            # manual click-to-load MUST use POST /api/image-proxy with JSON body.
            self._send_json(405, {"error": "Method not allowed; use POST /api/image-proxy"})
            return

        m_cimg = _CHAT_IMG_RE.match(path)
        if m_cimg:
            cimg_chat_id = m_cimg.group(1)
            cimg_num = int(m_cimg.group(2))
            cache_only = qs.get("cache_only", ["0"])[0] in ("1", "true", "yes")
            rec_img = st.db.get_chat_image(cimg_chat_id, cimg_num)
            if rec_img is None:
                self._send_json(404, {"error": "Registered chat image not found"})
                return
            url_sha = str(rec_img.get("url_sha256") or "")
            cached = st.image_cache.get(url_sha)
            if cached is not None:
                mime, img_bytes, w, h = cached
                self._send_bytes(
                    200,
                    mime,
                    img_bytes,
                    extra_headers={
                        "Cache-Control": "private, max-age=86400",
                        "X-MegaSlot-Img-Width": str(w),
                        "X-MegaSlot-Img-Height": str(h),
                        "X-MegaSlot-Img-Cache": "hit",
                    },
                )
                return
            if cache_only:
                self._send_json(404, {"error": "not_cached"})
                return
            min_d = MIN_SEARCH_STRIP_IMAGE_DIM if rec_img.get("kind") == "search_thumbnail" else 120
            try:
                if st.image_fetcher is fetch_safe_image:
                    mime, img_bytes, w, h = fetch_safe_image(
                        str(rec_img["url"]),
                        user_clicked=False,
                        skip_query_exfil=True,
                        min_dim=min_d,
                    )
                else:
                    mime, img_bytes, w, h = st.image_fetcher(str(rec_img["url"]), user_clicked=False)
            except ValueError as exc:
                msg = str(exc)
                code = 403 if any(k in msg.lower() for k in ("ssrf", "blocked", "tracking")) else 422
                self._send_json(code, {"error": msg})
                return
            except Exception as exc:
                self._send_json(502, {"error": f"Image proxy error: {exc}"})
                return
            st.image_cache.put(url_sha, mime, img_bytes, w, h)
            self._send_bytes(
                200,
                mime,
                img_bytes,
                extra_headers={
                    "Cache-Control": "private, max-age=86400",
                    "X-MegaSlot-Img-Width": str(w),
                    "X-MegaSlot-Img-Height": str(h),
                    "X-MegaSlot-Img-Cache": "miss",
                },
            )
            return

        m_att = _ATT_ITEM_RE.match(path)
        if m_att:
            att = st.db.get_attachment(m_att.group(1), include_blob=True)
            if att is None:
                self._send_json(404, {"error": "Attachment not found"})
                return
            if qs.get("meta", ["0"])[0] == "1":
                att_meta = {k: v for k, v in att.items() if k != "blob"}
                att_meta["extracted_chars"] = len(att.get("extracted_text") or "")
                self._send_json(200, att_meta)
                return
            if qs.get("preview", ["0"])[0] == "1":
                text_bytes = (att.get("extracted_text") or "").encode("utf-8")
                self._send_bytes(
                    200,
                    "text/plain; charset=utf-8",
                    text_bytes,
                    extra_headers={"Cache-Control": "private, max-age=3600"},
                )
                return
            blob = att.get("blob") or b""
            safe_name = str(att["filename"]).replace('"', "'")
            extra_hdrs = {"Cache-Control": "private, max-age=3600"}
            stored_mime = str(att.get("mime_type") or "").split(";", 1)[0].strip().lower()
            is_svg = stored_mime == "image/svg+xml" or Path(str(att["filename"])).suffix.lower() in (".svg", ".svgz")
            if is_svg:
                # SVG can contain active script; never render it unsandboxed, even with ?inline=1.
                dl_ctype = "application/octet-stream"
                extra_hdrs["Content-Disposition"] = "attachment"
            elif att.get("kind") == "image" and stored_mime in _INLINE_ATTACHMENT_MIME_TYPES:
                # Safe raster images render directly, with or without ?inline=1.
                dl_ctype = stored_mime
                extra_hdrs["Content-Disposition"] = "inline"
            else:
                # Explicit inline requests never make active/non-image formats renderable.
                dl_ctype = _safe_download_content_type(att["filename"], att["mime_type"], att["kind"])
                extra_hdrs["Content-Disposition"] = f'attachment; filename="{safe_name}"'
            self._send_bytes(200, dl_ctype, blob, extra_headers=extra_hdrs)
            return

        if path == "/api/engine/status":
            self._send_json(200, st.get_engine_status(timeout=1.8))
            return

        if path == "/api/engine/live":
            raw_since = qs.get("since_seq", ["0"])[0]
            try:
                since_seq = max(0, int(raw_since))
            except (TypeError, ValueError):
                since_seq = 0
            self._send_json(200, st.get_engine_live(since_seq=since_seq))
            return

        if path in ("/api/adapters", "/api/engine/adapters"):
            force_r = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
            self._send_json(200, st.get_adapters(force_refresh=force_r))
            return

        if path in ("/api/backup/list", "/api/backups"):
            self._send_json(200, {"backups": list_backups(st.db)})
            return

        m_bak_dl = _BACKUP_DOWNLOAD_RE.match(path)
        if m_bak_dl:
            bname = m_bak_dl.group(1)
            try:
                bpath = resolve_backup_path(st.db, bname)
            except BundleSecurityError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except BundleNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            raw_b = bpath.read_bytes()
            ctype = "application/zip" if bpath.suffix.lower() == ".zip" else "application/octet-stream"
            self._send_bytes(
                200,
                ctype,
                raw_b,
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{bpath.name}"',
                    "Cache-Control": "no-store",
                },
            )
            return

        m_chat_bundle = _CHAT_BUNDLE_RE.match(path)
        if m_chat_bundle:
            cid = m_chat_bundle.group(1)
            try:
                ctype, fname, raw_b = export_chat_bundle(st.db, cid)
            except BundleNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_bytes(
                200,
                ctype,
                raw_b,
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{fname}"',
                    "Cache-Control": "no-store",
                },
            )
            return

        m_proj_bundle = _PROJ_BUNDLE_RE.match(path)
        if m_proj_bundle:
            pid = m_proj_bundle.group(1)
            try:
                ctype, fname, raw_b = export_project_bundle(st.db, pid)
            except BundleNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_bytes(
                200,
                ctype,
                raw_b,
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{fname}"',
                    "Cache-Control": "no-store",
                },
            )
            return

        m_tree = _CHAT_TREE_RE.match(path)
        if m_tree:
            cid = m_tree.group(1)
            try:
                self._send_json(200, get_branch_tree(st.db, cid))
            except ABNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            return

        m_chat_ab_get = _CHAT_AB_RE.match(path)
        if m_chat_ab_get:
            cid = m_chat_ab_get.group(1)
            if st.db.get_chat(cid, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            self._send_json(200, {"runs": list_ab_runs(st.db, chat_id=cid)})
            return

        m_ab_get = _AB_ITEM_RE.match(path)
        if m_ab_get:
            rid = m_ab_get.group(1)
            try:
                self._send_json(200, get_ab_run(st.db, rid))
            except ABNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            return

        if path == "/api/prompts":
            self._send_json(200, {"prompts": st.db.list_prompt_templates()})
            return

        if path == "/api/projects":
            self._send_json(200, {"projects": st.db.list_projects()})
            return

        m_proj = _PROJ_ITEM_RE.match(path)
        if m_proj:
            proj = st.db.get_project(m_proj.group(1))
            if proj is None:
                self._send_json(404, {"error": "Project not found"})
                return
            self._send_json(200, proj)
            return

        if path == "/api/memories":
            proj_q = qs.get("project_id", [""])[0].strip()
            all_proj = proj_q == "all"
            pid: Optional[str] = None if (not proj_q or proj_q in ("free", "all")) else proj_q
            bank_q = qs.get("bank", [""])[0].strip()
            status_q = qs.get("status", [""])[0].strip()
            search_q = qs.get("q", [""])[0].strip()
            inc_undone = qs.get("include_undone", ["0"])[0] in ("1", "true", "yes")
            items = st.db.list_memories(
                project_id=pid,
                all_projects=all_proj,
                bank=bank_q,
                status=status_q,
                q=search_q,
                include_undone=inc_undone,
            )
            self._send_json(200, {"memories": items, "project_id": proj_q or "free"})
            return

        m_mem = _MEM_ITEM_RE.match(path)
        if m_mem:
            mem = st.db.get_memory(m_mem.group(1))
            if mem is None:
                self._send_json(404, {"error": "Memory not found"})
                return
            self._send_json(200, mem)
            return

        if path == "/api/chats":
            q = qs.get("q", [""])[0]
            include_archived = qs.get("archived", ["0"])[0] in ("1", "true", "yes")
            project_filter = qs.get("project_id", ["all"])[0]
            chats = st.db.list_chats(q=q, include_archived=include_archived, project_filter=project_filter)
            for c_row in chats:
                c_row["has_active_turn"] = st.has_active_turn(str(c_row["id"]))
            self._send_json(200, {"chats": chats, "query": q, "project_id": project_filter})
            return

        m_folder_status = _CHAT_FOLDER_MOUNT_STATUS_RE.match(path)
        if m_folder_status:
            chat_id = m_folder_status.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            with st._folder_mount_progress_lock:
                cur_prog = dict(st._folder_mount_progress.get(chat_id) or {})
            if not cur_prog:
                self._send_json(
                    200,
                    {
                        "active": False,
                        "phase": "idle",
                        "root_name": "",
                        "done_files": 0,
                        "total_files": 0,
                        "pct": 0,
                        "bytes_read": 0,
                        "current_file": "",
                        "error": "",
                    },
                )
                return
            phase = str(cur_prog.get("phase") or "idle")
            self._send_json(
                200,
                {
                    "active": phase in ("scanning", "indexing"),
                    "phase": phase,
                    "root_name": str(cur_prog.get("root_name") or ""),
                    "done_files": int(cur_prog.get("done_files") or 0),
                    "total_files": int(cur_prog.get("total_files") or 0),
                    "pct": int(cur_prog.get("pct") or 0),
                    "bytes_read": int(cur_prog.get("bytes_read") or 0),
                    "current_file": str(cur_prog.get("current_file") or ""),
                    "error": str(cur_prog.get("error") or ""),
                },
            )
            return

        m_folders_get = _CHAT_FOLDERS_RE.match(path)
        if m_folders_get:
            chat_id = m_folders_get.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            folders = st.db.get_chat_mounted_folders(chat_id)
            self._send_json(200, {"folders": _serialize_mounted_folders(st, chat_id, folders)})
            return

        m_art_raw = _CHAT_ARTIFACT_VER_RAW_RE.match(path)
        if m_art_raw:
            chat_id, art_id, ver_s = m_art_raw.group(1), m_art_raw.group(2), m_art_raw.group(3)
            try:
                raw_bytes, safe_name = get_artifact_raw_bytes(st.db, chat_id, art_id, int(ver_s))
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            disp_name = safe_name.replace('"', "'")
            self._send_bytes(
                200,
                "application/octet-stream",
                raw_bytes,
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{disp_name}"',
                    "X-Content-Type-Options": "nosniff",
                    "Cache-Control": "no-store",
                },
            )
            return

        m_art_ver = _CHAT_ARTIFACT_VER_RE.match(path)
        if m_art_ver:
            chat_id, art_id, ver_s = m_art_ver.group(1), m_art_ver.group(2), m_art_ver.group(3)
            try:
                self._send_json(200, get_artifact_version(st.db, chat_id, art_id, int(ver_s)))
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            return

        m_art_diff = _CHAT_ARTIFACT_DIFF_RE.match(path)
        if m_art_diff:
            chat_id, art_id = m_art_diff.group(1), m_art_diff.group(2)
            try:
                from_v = int(qs.get("from", ["1"])[0])
                to_v = int(qs.get("to", ["1"])[0])
            except (TypeError, ValueError):
                self._send_json(400, {"error": "Invalid from/to version parameters"})
                return
            try:
                self._send_json(200, compute_unified_diff(st.db, chat_id, art_id, from_v, to_v))
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except ArtifactTooLargeError as exc:
                self._send_json(413, {"error": str(exc)})
            return

        m_art_item = _CHAT_ARTIFACT_ITEM_RE.match(path)
        if m_art_item:
            chat_id, art_id = m_art_item.group(1), m_art_item.group(2)
            try:
                self._send_json(200, get_artifact_detail(st.db, chat_id, art_id))
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            return

        m_arts_get = _CHAT_ARTIFACTS_RE.match(path)
        if m_arts_get:
            chat_id = m_arts_get.group(1)
            try:
                items = list_artifacts(st.db, chat_id, auto_scan=True)
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, {"chat_id": chat_id, "artifacts": items})
            return

        m_corpus_get = _CHAT_CORPUS_RE.match(path)
        if m_corpus_get:
            chat_id = m_corpus_get.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            docs = st.db.get_chat_corpus_overview(chat_id=chat_id)
            folders = st.db.get_chat_mounted_folders(chat_id)
            totals = {
                "docs": len(docs),
                "chunks": sum(int(d.get("chunk_count") or 0) for d in docs),
                "blocks_32k": sum(int(d.get("block_32k_count") or 0) for d in docs),
                "chars": sum(int(d.get("full_chars") or 0) for d in docs),
                "bytes": sum(int(d.get("total_bytes") or 0) for d in docs),
                "est_tokens": sum(int(d.get("est_tokens") or 0) for d in docs),
            }
            self._send_json(
                200,
                {
                    "chat_id": chat_id,
                    "docs": docs,
                    "folders": _serialize_mounted_folders(st, chat_id, folders),
                    "totals": totals,
                    "ctx_max": effective_folder_ctx_max(int(st._cached_ctx_max or 0)),
                },
            )
            return

        m_tools_get = _CHAT_TOOLS_RE.match(path)
        if m_tools_get:
            chat_id = m_tools_get.group(1)
            chat = st.db.get_chat(chat_id, include_messages=False)
            if chat is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            packs = _chat_tool_pack_flags(st, chat)
            try:
                sandbox_verified = bool(st.python_sandbox.verify_sandbox_isolation()[0])
            except Exception:
                sandbox_verified = False
            est_hist_chars = 0
            last_seq = st.db.get_chat_last_seq(chat_id)
            if last_seq > 0:
                try:
                    for m_row in st.db.get_messages_range(chat_id, seq_from=1, seq_to=last_seq):
                        est_hist_chars += len(str(m_row.get("content") or "")) + len(
                            str(m_row.get("reasoning_content") or "")
                        )
                except Exception:
                    est_hist_chars = 0
            prompt_ver = int(chat.get("prompt_version") or 1)
            sys_est = build_system_content(
                context_header=str(chat.get("context_header") or ""),
                include_web=packs["web"],
                include_recall=packs["recall"],
                include_corpus=packs["docs"],
                include_table=packs["table"],
                include_compute=packs["compute"],
                prompt_version=prompt_ver,
                user_prompt=str(chat.get("system_prompt") or ""),
                base_prompt=st.db.get_setting(_SYS_PROMPT_SETTING_KEY, ""),
            )
            tools_est: List[Dict[str, Any]] = []
            if packs["web"]:
                tools_est.extend(CANONICAL_WEB_TOOLS_V1 if prompt_ver <= 1 else CANONICAL_WEB_TOOLS)
            if packs["recall"]:
                tools_est.extend(CANONICAL_RECALL_TOOLS)
            if packs["docs"]:
                tools_est.extend(CANONICAL_CORPUS_TOOLS)
            if packs["table"]:
                tools_est.extend(CANONICAL_TABLE_TOOLS)
            if packs["compute"]:
                tools_est.extend(CANONICAL_COMPUTE_TOOLS)
            estimated_reprefill_tokens = int(
                _estimate_tokens(sys_est)
                + _estimate_tokens(json.dumps(tools_est, ensure_ascii=False))
                + max(0, (est_hist_chars + 3) // 4)
            )
            self._send_json(
                200,
                {
                    "chat_id": chat_id,
                    "packs": packs,
                    "prompt_version": prompt_ver,
                    "sandbox_verified": sandbox_verified,
                    "estimated_reprefill_tokens": estimated_reprefill_tokens,
                },
            )
            return

        m_rb_get = _CHAT_ROLLBACK_RE.match(path)
        if m_rb_get:
            chat_id = m_rb_get.group(1)
            msg_id = qs.get("message_id", [""])[0].strip()
            if not msg_id:
                self._send_json(400, {"error": "Missing message_id query parameter"})
                return
            try:
                preview = st.db.preview_rollback(chat_id, msg_id)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, preview)
            return

        m_cmp_get = _CHAT_COMPACTION_RE.match(path)
        if m_cmp_get:
            chat_id = m_cmp_get.group(1)
            auto_cmp = bool(st.mcp_hub.get_context_prefs().get("auto_compaction", True))
            info = st.compaction_manager.get_compaction_status(chat_id, auto_compaction=auto_cmp)
            if info is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            info["epochs"] = st.db.list_epochs(chat_id, include_ops=True)
            self._send_json(200, info)
            return

        m_exp = _CHAT_EXPORT_RE.match(path)
        if m_exp:
            chat_id = m_exp.group(1)
            fmt = qs.get("format", ["md"])[0]
            exported = st.db.export_chat(chat_id, fmt=fmt)
            if exported is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            ctype, filename, text = exported
            self._send_bytes(
                200,
                ctype,
                text.encode("utf-8"),
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "Cache-Control": "no-store",
                },
            )
            return

        m_mver_one = _CHAT_MSG_VER_ONE_RE.match(path)
        if m_mver_one:
            chat_id, msg_id, ver_num_s = m_mver_one.group(1), m_mver_one.group(2), m_mver_one.group(3)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            ver_obj = st.db.get_turn_version(chat_id, msg_id, int(ver_num_s))
            if ver_obj is None:
                self._send_json(404, {"error": "Version not found"})
                return
            self._send_json(200, ver_obj)
            return

        m_mvers_get = _CHAT_MSG_VERS_RE.match(path)
        if m_mvers_get:
            chat_id, msg_id = m_mvers_get.group(1), m_mvers_get.group(2)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            self._send_json(200, st.db.list_turn_versions(chat_id, msg_id))
            return

        m_msgs_get = _CHAT_MSGS_RE.match(path)
        if m_msgs_get:
            chat_id = m_msgs_get.group(1)
            raw_before = qs.get("before_seq", [""])[0].strip()
            raw_lim = qs.get("limit", ["30"])[0].strip()
            target_mid = qs.get("target_message_id", [""])[0].strip() or None
            before_seq: Optional[int] = None
            if raw_before:
                try:
                    before_seq = int(raw_before)
                except ValueError:
                    self._send_json(400, {"error": "Invalid before_seq"})
                    return
            try:
                lim_val = max(1, min(200, int(raw_lim or "30")))
            except ValueError:
                self._send_json(400, {"error": "Invalid limit"})
                return
            page = st.db.get_messages_page(
                chat_id,
                before_seq=before_seq,
                limit=lim_val,
                target_message_id=target_mid,
            )
            if page is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            self._send_json(200, page)
            return

        m_stream = _CHAT_STREAM_RE.match(path)
        if m_stream:
            chat_id = m_stream.group(1)
            raw_after = qs.get("after", ["0"])[0].strip()
            try:
                after_id = max(0, int(raw_after or "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid after parameter"})
                return
            turn = st.get_turn_for_stream(chat_id)
            if turn is None:
                self._send_json(404, {"error": "No active or recent turn for chat"})
                return
            self._stream_turn_session(turn, after_id=after_id)
            return

        m_chat = _CHAT_ITEM_RE.match(path)
        if m_chat:
            chat_id = m_chat.group(1)
            raw_lim = qs.get("limit", [""])[0].strip()
            msg_limit: Optional[int] = None
            if raw_lim:
                try:
                    msg_limit = max(1, min(500, int(raw_lim)))
                except ValueError:
                    self._send_json(400, {"error": "Invalid limit"})
                    return
            chat = st.db.get_chat(chat_id, include_messages=True, message_limit=msg_limit)
            if chat is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            if (
                str(chat.get("title_source") or "heuristic") == "heuristic"
                and not st.titler.has_attempted(chat_id)
            ):
                msgs = chat.get("messages") or []
                has_asst = any(
                    m.get("role") == "assistant" and str(m.get("content") or "").strip()
                    for m in msgs
                )
                has_user = any(
                    m.get("role") == "user" and str(m.get("content") or "").strip()
                    for m in msgs
                )
                if has_user and has_asst:
                    st.titler.schedule_once_per_session(chat_id)
            chat.update(_chat_ux_metadata(st, chat))
            active_turn = st.get_active_turn(chat_id)
            chat["active_turn"] = active_turn.to_active_dict() if active_turn is not None else None
            self._send_json(200, chat)
            return

        if path in ("/", "/index.html") or path.startswith("/static/"):
            self._serve_static(path)
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._security_ok():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        st = self._state()

        if path == "/api/auth/login":
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not _lan_auth_enabled():
                self._send_json(200, {"ok": True, "auth_enabled": False})
                return
            expected = _lan_auth_token()
            supplied = str(body.get("token") or "").strip()
            if not expected or not supplied or not hmac.compare_digest(supplied, expected):
                self._send_json(401, {"error": "auth_required"})
                return
            sid = st.create_lan_session()
            cookie_hdr = f"{LAN_AUTH_COOKIE_NAME}={sid}; HttpOnly; SameSite=Lax; Path=/"
            self._send_json(200, {"ok": True}, extra_headers={"Set-Cookie": cookie_hdr})
            return

        if path == "/api/auth/logout":
            sid = _extract_cookie_value(self.headers.get("Cookie", ""), LAN_AUTH_COOKIE_NAME)
            if sid:
                st.revoke_lan_session(sid)
            cookie_hdr = f"{LAN_AUTH_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"
            self._send_json(200, {"ok": True}, extra_headers={"Set-Cookie": cookie_hdr})
            return

        if path == "/api/search":
            try:
                body = self._read_json_body()
                q = str(body.get("q") or "")
                scope = str(body.get("scope") or "all").strip() or "all"
                raw_lim = body.get("limit", 30)
                limit = max(1, min(100, int(raw_lim if raw_lim is not None else 30)))
                raw_ap = body.get("active_project_id")
                active_pid = str(raw_ap).strip() if raw_ap else None
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            res = search_chats(
                st.db,
                q,
                scope=scope,
                limit=limit,
                active_project_id=active_pid,
            )
            self._send_json(200, res)
            return

        if path == "/api/settings/autocomplete":
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            raw_mode = body.get("mode")
            if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in VALID_AUTOCOMPLETE_MODES:
                self._send_json(
                    400,
                    {"error": f"mode must be one of: {', '.join(VALID_AUTOCOMPLETE_MODES)}"},
                )
                return
            mode = st.set_autocomplete_mode(raw_mode)
            self._send_json(200, {"mode": mode, "composer_autocomplete": mode})
            return

        if path == "/api/prompts":
            try:
                body = self._read_json_body()
                tpl = st.db.create_prompt_template(
                    slug=str(body.get("slug") or ""),
                    title=str(body.get("title") or ""),
                    body=str(body.get("body") or ""),
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            st.prompt_suggester.mark_dirty()
            self._send_json(201, tpl)
            return

        if path == "/api/projects":
            try:
                body = self._read_json_body()
                proj = st.db.create_project(
                    name=str(body.get("name") or ""),
                    description=str(body.get("description") or ""),
                    pinned_summary=str(body.get("pinned_summary") or ""),
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(201, proj)
            return

        if path == "/api/memories":
            try:
                body = self._read_json_body()
                raw_pid = body.get("project_id")
                pid = None if (raw_pid is None or str(raw_pid).strip() in ("", "free", "null")) else str(raw_pid).strip()
                if pid is not None and st.db.get_project(pid) is None:
                    self._send_json(404, {"error": "Project not found"})
                    return
                mem, cls_res = _classify_and_store_memory(
                    st.db,
                    content=str(body.get("content") or ""),
                    title=str(body.get("title") or ""),
                    origin=str(body.get("origin") or "user_explicit"),
                    project_id=pid,
                    final_url=str(body.get("source_url") or ""),
                    entity_key=str(body.get("entity_key") or ""),
                    tainted_by_web=bool(body.get("tainted_by_web", False)),
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not cls_res.get("allowed"):
                self._send_json(422, {"error": f"Blocked by Tier D trust policy: {cls_res['reason']}", "classification": cls_res})
                return
            self._send_json(201, {"memory": mem, "classification": cls_res})
            return

        if path == "/api/memories/from-tool":
            try:
                body = self._read_json_body()
                raw_pid = body.get("project_id")
                pid = None if (raw_pid is None or str(raw_pid).strip() in ("", "free", "null")) else str(raw_pid).strip()
                if pid is not None and st.db.get_project(pid) is None:
                    self._send_json(404, {"error": "Project not found"})
                    return
                src_url = str(body.get("source_url") or body.get("url") or "").strip()
                origin = str(body.get("origin") or "tool_manual").strip()
                if origin not in ("web_fetch", "web_search", "tool_manual"):
                    origin = "tool_manual"
                raw_content = str(body.get("content") or "")
                # Unwrap JSON envelopes from web_fetch / TinyFish / cached slices cleanly.
                if raw_content.lstrip().startswith("{"):
                    try:
                        parsed_c = json.loads(raw_content)
                        if isinstance(parsed_c, dict):
                            unwrapped = (
                                parsed_c.get("text")
                                or parsed_c.get("slice")
                                or parsed_c.get("markdown")
                                or parsed_c.get("content")
                            )
                            if not unwrapped and isinstance(parsed_c.get("results"), list) and parsed_c["results"]:
                                r0 = parsed_c["results"][0]
                                if isinstance(r0, dict):
                                    unwrapped = r0.get("markdown") or r0.get("text") or r0.get("snippet") or r0.get("content")
                            if isinstance(unwrapped, str) and unwrapped.strip():
                                raw_content = unwrapped.strip()
                    except Exception:
                        pass
                raw_title = str(body.get("title") or "").strip()
                if not raw_title:
                    raw_title = (urllib.parse.urlsplit(src_url).hostname or raw_content[:80] or "Web Result").strip()
                mem, cls_res = _classify_and_store_memory(
                    st.db,
                    content=raw_content,
                    title=raw_title,
                    origin=origin,
                    project_id=pid,
                    final_url=src_url,
                    entity_key=str(body.get("entity_key") or ""),
                    source_chat_id=body.get("chat_id"),
                    source_message_id=body.get("message_id"),
                    source_taint=TAINT_WEB if origin in ("web_fetch", "web_search") else TAINT_ATTACHMENT,
                    explicit_user_action=True,
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not cls_res.get("allowed"):
                self._send_json(422, {"error": f"Blocked by Tier D trust policy: {cls_res['reason']}", "classification": cls_res})
                return
            if mem is not None:
                st.db.record_audit(
                    actor="user",
                    action="save_from_tool",
                    target_id=mem["id"],
                    detail=json.dumps(
                        {"origin": origin, "project_id": pid, "taint": mem.get("taint", TAINT_WEB)},
                        ensure_ascii=False,
                    ),
                )
            self._send_json(201, {"memory": mem, "classification": cls_res})
            return

        if path == "/api/memories/bulk-review":
            try:
                body = self._read_json_body()
                action = str(body.get("action") or "").strip().lower()
                if action not in ("approve", "reject"):
                    raise ValueError("action must be 'approve' or 'reject'")
                raw_ids = body.get("ids")
                if not isinstance(raw_ids, list) or not raw_ids:
                    raise ValueError("ids must be a non-empty list")
                ids = [str(x).strip() for x in raw_ids if str(x).strip()][:500]
                if not ids:
                    raise ValueError("ids must be a non-empty list")
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            resolution = "use_new" if action == "approve" else "keep_old"
            processed_ids: List[str] = []
            with st.db.write_operation_lock():
                for mid in ids:
                    cur_mem = st.db.get_memory(mid)
                    if cur_mem is None:
                        continue
                    if str(cur_mem.get("status") or "") not in ("proposed", "conflict_review"):
                        continue
                    upd = st.db.approve_memory(mid, resolution=resolution)
                    if upd is not None:
                        processed_ids.append(mid)
            self._send_json(
                200,
                {
                    "ok": True,
                    "action": action,
                    "processed": len(processed_ids),
                    "ids": processed_ids,
                },
            )
            return

        m_mem_app = _MEM_APPROVE_RE.match(path)
        if m_mem_app:
            try:
                body = self._read_json_body()
                resolution = str(body.get("resolution") or "use_new")
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            updated = st.db.approve_memory(m_mem_app.group(1), resolution=resolution)
            if updated is None:
                self._send_json(404, {"error": "Memory not found"})
                return
            self._send_json(200, updated)
            return

        m_mem_undo = _MEM_UNDO_RE.match(path)
        if m_mem_undo:
            updated = st.db.undo_memory(m_mem_undo.group(1))
            if updated is None:
                self._send_json(404, {"error": "Memory not found"})
                return
            self._send_json(200, updated)
            return

        if path == "/api/chats":
            try:
                body = self._read_json_body()
                raw_pid = body.get("project_id")
                pid = None if (raw_pid is None or str(raw_pid).strip() in ("", "free", "null")) else str(raw_pid).strip()
                if pid is not None and st.db.get_project(pid) is None:
                    self._send_json(404, {"error": "Project not found"})
                    return
                default_wm = "auto" if st.mcp_hub.enabled else "off"
                # Compute pack default: explicit body flag OR server-wide default (live :4482),
                # but ONLY when the AppContainer sandbox passes its real isolation self-test!
                compute_requested = bool(body.get("compute_tools", False)) or (
                    "compute_tools" not in body and bool(st.enable_compute_by_default)
                )
                compute_ever = 0
                if compute_requested:
                    try:
                        compute_ever = 1 if bool(st.python_sandbox.verify_sandbox_isolation()[0]) else 0
                    except Exception:
                        compute_ever = 0
                raw_lora = body.get("lora_adapter") if "lora_adapter" in body else None
                norm_lora: Optional[str] = None
                if raw_lora is not None:
                    if not isinstance(raw_lora, str):
                        raise ValueError("lora_adapter must be a string or null")
                    norm_lora = raw_lora.strip()[:120]
                chat = st.db.create_chat(
                    title=str(body.get("title") or "New Chat"),
                    system_prompt=str(body.get("system_prompt") or ""),
                    header_effort=str(body.get("header_effort") or "high"),
                    current_effort=body.get("current_effort"),
                    temperature=float(body.get("temperature", 0.6)),
                    max_runtime_s=float(body.get("max_runtime_s", 0.0)),
                    project_id=pid,
                    web_mode=str(body.get("web_mode") or default_wm),
                    compute_tools_ever_enabled=compute_ever,
                    lora_adapter=norm_lora,
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            chat.update(_chat_ux_metadata(st, chat))
            self._send_json(201, chat)
            return

        m_folders_post = _CHAT_FOLDERS_RE.match(path)
        if m_folders_post:
            chat_id = m_folders_post.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            raw_folder = str(body.get("path") or "").strip()
            if not raw_folder:
                self._send_json(400, {"error": "Missing path"})
                return

            def _on_mount_progress(info: Dict[str, Any]) -> None:
                p_phase = str(info.get("phase") or "indexing")
                with st._folder_mount_progress_lock:
                    st._folder_mount_progress[chat_id] = {
                        "active": p_phase in ("scanning", "indexing"),
                        "phase": p_phase,
                        "root_name": str(info.get("root_name") or ""),
                        "done_files": int(info.get("done_files") or 0),
                        "total_files": int(info.get("total_files") or 0),
                        "pct": int(info.get("pct") or 0),
                        "bytes_read": int(info.get("bytes_read") or 0),
                        "current_file": str(info.get("current_file") or ""),
                        "error": str(info.get("error") or ""),
                    }

            _on_mount_progress(
                {
                    "phase": "scanning",
                    "root_name": Path(raw_folder.strip('"').strip("'")).name,
                    "done_files": 0,
                    "total_files": 0,
                    "pct": 0,
                    "bytes_read": 0,
                    "current_file": "",
                    "error": "",
                }
            )
            try:
                mount_stats = mount_folder_for_chat(
                    st.db,
                    chat_id,
                    raw_folder,
                    progress_cb=_on_mount_progress,
                )
            except ValueError as exc:
                _on_mount_progress(
                    {
                        "phase": "error",
                        "root_name": Path(raw_folder.strip('"').strip("'")).name,
                        "done_files": 0,
                        "total_files": 0,
                        "pct": 0,
                        "bytes_read": 0,
                        "current_file": "",
                        "error": str(exc),
                    }
                )
                self._send_json(400, {"error": str(exc)})
                return
            except Exception as exc:
                _on_mount_progress(
                    {
                        "phase": "error",
                        "root_name": Path(raw_folder.strip('"').strip("'")).name,
                        "done_files": 0,
                        "total_files": 0,
                        "pct": 0,
                        "bytes_read": 0,
                        "current_file": "",
                        "error": str(exc),
                    }
                )
                self._send_json(500, {"error": f"Folder mount failed: {exc}"})
                return
            with st._folder_mount_progress_lock:
                prev_prog = dict(st._folder_mount_progress.get(chat_id) or {})
                done_tot = int(prev_prog.get("total_files") or mount_stats.get("total_files") or 0)
                st._folder_mount_progress[chat_id] = {
                    "active": False,
                    "phase": "done",
                    "root_name": str(prev_prog.get("root_name") or Path(raw_folder.strip('"').strip("'")).name),
                    "done_files": done_tot,
                    "total_files": done_tot,
                    "pct": 100,
                    "bytes_read": int(prev_prog.get("bytes_read") or 0),
                    "current_file": "",
                    "error": "",
                }
            mount_stats["mounted_folders"] = _serialize_mounted_folders(
                st, chat_id, st.db.get_chat_mounted_folders(chat_id)
            )
            self._send_json(200, mount_stats)
            return

        m_folder_preload = _CHAT_FOLDER_PRELOAD_RE.match(path)
        if m_folder_preload:
            chat_id, folder_id = m_folder_preload.group(1), m_folder_preload.group(2)
            chat = st.db.get_chat(chat_id, include_messages=False)
            if chat is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            enabled = bool(body.get("enabled", False))
            matched = st.db.set_folder_preload_full(chat_id, folder_id, enabled)
            if matched is None:
                self._send_json(404, {"error": "Mounted folder not found"})
                return
            fmap = matched.get("files") if isinstance(matched.get("files"), dict) else {}
            doc_ids = [
                str(m["doc_id"])
                for m in fmap.values()
                if isinstance(m, dict) and m.get("doc_id")
            ]
            t_stats = st.db.get_folder_token_stats(chat_id, doc_ids) if doc_ids else {"est_tokens": 0}
            est_tokens = int(t_stats.get("est_tokens") or 0)
            ctx_max_val = int(st._cached_ctx_max or 0)
            if ctx_max_val <= 0:
                eng_live = st.get_engine_live(timeout=0.8)
                ctx_max_val = int(eng_live.get("ctx_max") or st._cached_ctx_max or 0)
            eff_ctx_max = effective_folder_ctx_max(ctx_max_val)
            fits = fits_folder_context(est_tokens, eff_ctx_max)
            if enabled and fits:
                try:
                    folders_now = st.db.get_chat_mounted_folders(chat_id)
                    preload_blk, _, preload_fits = build_preloaded_folders_block(
                        st.db, chat_id, folders_now, ctx_max=eff_ctx_max
                    )
                    if preload_blk and preload_fits:
                        packs_now = _chat_tool_pack_flags(st, chat)
                        sys_txt = build_system_content(
                            context_header=str(chat.get("context_header") or ""),
                            include_web=packs_now["web"],
                            include_recall=packs_now["recall"],
                            include_corpus=packs_now["docs"],
                            include_table=packs_now["table"],
                            include_compute=packs_now["compute"],
                            prompt_version=int(chat.get("prompt_version") or CURRENT_PROMPT_VERSION),
                            user_prompt=str(chat.get("system_prompt") or ""),
                            base_prompt=st.db.get_setting(_SYS_PROMPT_SETTING_KEY, ""),
                        )
                        st.warm_chat_prefix_async(
                            chat=chat,
                            messages=[
                                {"role": "system", "content": sys_txt},
                                {"role": "system", "content": preload_blk},
                            ],
                        )
                except Exception:
                    pass
            self._send_json(
                200,
                {
                    "ok": True,
                    "folder_id": str(matched.get("id") or folder_id),
                    "enabled": enabled,
                    "est_tokens": est_tokens,
                    "file_count": len(fmap),
                    "ctx_max": eff_ctx_max,
                    "fits_context": fits,
                },
            )
            return

        m_approve_url = _CHAT_APPROVE_URL_RE.match(path)
        if m_approve_url:
            chat_id = m_approve_url.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            norm_url = _normalize_provenance_url(str(body.get("url") or ""))
            if not norm_url:
                self._send_json(400, {"error": "Only valid http/https URLs can be approved"})
                return
            approved = st.db.add_chat_approved_url(chat_id, norm_url)
            self._send_json(200, {"ok": True, "url": norm_url, "approved_urls": approved})
            return

        m_tools_post = _CHAT_TOOLS_RE.match(path)
        if m_tools_post:
            chat_id = m_tools_post.group(1)
            chat = st.db.get_chat(chat_id, include_messages=False)
            if chat is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            pack = str(body.get("pack") or "").strip().lower()
            enabled = bool(body.get("enabled", False))
            mode = str(body.get("mode") or "now").strip().lower() or "now"
            if pack not in ("web", "docs", "table", "compute"):
                self._send_json(400, {"error": f"Unknown pack: {pack!r}"})
                return
            if mode not in ("now", "fork"):
                self._send_json(400, {"error": f"Invalid mode: {mode!r}"})
                return
            if pack == "compute" and enabled:
                # Compute pack ONLY when the AppContainer sandbox passes its real escape self-test!
                try:
                    sandbox_ok = bool(st.python_sandbox.verify_sandbox_isolation()[0])
                except Exception:
                    sandbox_ok = False
                if not sandbox_ok:
                    self._send_json(400, {"error": "Python sandbox isolation unverified; compute pack refused"})
                    return
            flag_fields: Dict[str, Any] = {}
            if pack == "web":
                flag_fields["web_tools_ever_enabled"] = 1 if enabled else 0
                cur_wm = str(chat.get("web_mode") or "off").strip().lower()
                if enabled and cur_wm == "off":
                    flag_fields["web_mode"] = "auto"
                elif not enabled:
                    flag_fields["web_mode"] = "off"
            elif pack == "docs":
                flag_fields["corpus_tools_ever_enabled"] = 1 if enabled else 0
            elif pack == "table":
                flag_fields["table_tools_ever_enabled"] = 1 if enabled else 0
            elif pack == "compute":
                flag_fields["compute_tools_ever_enabled"] = 1 if enabled else 0
            if mode == "fork":
                last_seq = st.db.get_chat_last_seq(chat_id)
                last_msgs = (
                    st.db.get_messages_range(chat_id, seq_from=last_seq, seq_to=last_seq) if last_seq > 0 else []
                )
                if last_msgs:
                    # Fork first, then set the pack flag on the NEW fork only (original KV prefix untouched!).
                    try:
                        br_res = st.db.branch_chat(chat_id, str(last_msgs[-1]["id"]))
                    except KeyError as exc:
                        self._send_json(404, {"error": str(exc)})
                        return
                    new_chat_id = str(br_res["chat"]["id"])
                    st.db.update_chat(new_chat_id, **flag_fields)
                    fork_chat = st.db.get_chat(new_chat_id, include_messages=False)
                    self._send_json(
                        201,
                        {
                            "ok": True,
                            "mode": "fork",
                            "forked_from": chat_id,
                            "chat": fork_chat,
                            "packs": _chat_tool_pack_flags(st, fork_chat or {}),
                        },
                    )
                    return
            updated = st.db.update_chat(chat_id, **flag_fields)
            self._send_json(
                200,
                {
                    "ok": True,
                    "mode": "now",
                    "chat": updated,
                    "packs": _chat_tool_pack_flags(st, updated or chat),
                },
            )
            return

        if path == "/api/mcp/config":
            try:
                body = self._read_json_body()
                status_obj = st.mcp_hub.save_config(body)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, status_obj)
            return

        if path == "/api/image-proxy":
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            img_url = str(body.get("url") or "").strip()
            user_clicked = bool(body.get("clicked", False))
            if not img_url:
                self._send_json(400, {"error": "Missing url field"})
                return
            try:
                mime, img_bytes, _, _ = st.image_fetcher(img_url, user_clicked=user_clicked)
            except ValueError as exc:
                msg = str(exc)
                code = 403 if any(k in msg.lower() for k in ("ssrf", "blocked", "tracking")) else 400
                self._send_json(code, {"error": msg})
                return
            except Exception as exc:
                self._send_json(502, {"error": f"Image proxy error: {exc}"})
                return
            self._send_bytes(
                200,
                mime,
                img_bytes,
                extra_headers={"Cache-Control": "private, max-age=3600"},
            )
            return

        if path == "/api/attachments":
            self._handle_upload_attachment()
            return

        if path in ("/api/engine/abort", "/api/engine/close-think"):
            self._handle_engine_ctl("abort" if path.endswith("/abort") else "close-think")
            return

        m_fin_now = _CHAT_FINISH_NOW_RE.match(path)
        if m_fin_now:
            chat_id = m_fin_now.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            triggered = st.trigger_finish_now(chat_id)
            self._send_json(200, {"ok": True, "chat_id": chat_id, "triggered": triggered})
            return

        m_rb_post = _CHAT_ROLLBACK_RE.match(path)
        if m_rb_post:
            chat_id = m_rb_post.group(1)
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            msg_id = str(body.get("message_id") or "").strip()
            expected_plan = str(body.get("plan") or "").strip()
            if not msg_id or not expected_plan:
                self._send_json(400, {"error": "Missing message_id or plan"})
                return
            with st._turn_guard_lock:
                if st._active_turns_by_chat.get(chat_id, 0) > 0:
                    self._send_json(409, {"error": "busy"})
                    return
                try:
                    res = st.db.rollback_chat(chat_id, msg_id, expected_plan=expected_plan)
                except PlanConflictError as exc:
                    payload_c = {"error": "changed"}
                    payload_c.update(exc.preview)
                    self._send_json(409, payload_c)
                    return
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
            self._send_json(200, res)
            return

        m_branch = _CHAT_BRANCH_RE.match(path)
        if m_branch:
            chat_id = m_branch.group(1)
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            msg_id = str(body.get("message_id") or "").strip()
            if not msg_id:
                self._send_json(400, {"error": "Missing message_id"})
                return
            try:
                res = st.db.branch_chat(chat_id, msg_id)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            if "lora_adapter" in body:
                raw_la = body.get("lora_adapter")
                if raw_la is not None and not isinstance(raw_la, str):
                    self._send_json(400, {"error": "lora_adapter must be a string or null"})
                    return
                updated_br = st.db.update_chat(
                    str(res["chat"]["id"]),
                    lora_adapter=None if raw_la is None else raw_la.strip()[:120],
                )
                if updated_br is not None:
                    res["chat"] = updated_br
            self._send_json(201, res)
            return

        m_compact = _CHAT_COMPACT_RE.match(path)
        if m_compact:
            chat_id = m_compact.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            do_sync = bool(body.get("sync", False))
            raw_tail = body.get("tail_rounds", DEFAULT_TAIL_ROUNDS)
            try:
                tail_rounds = max(1, int(raw_tail if raw_tail is not None else DEFAULT_TAIL_ROUNDS))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "Invalid tail_rounds"})
                return
            if do_sync:
                res = st.compaction_manager.compact_chat(chat_id, tail_rounds=tail_rounds)
                code = 200 if res.get("status") in ("done", "noop", "disabled") else (409 if res.get("status") == "busy" else 500)
                self._send_json(code, res)
            else:
                res = st.compaction_manager.schedule_async(chat_id, tail_rounds=tail_rounds)
                code = 202 if res.get("status") in ("queued", "already_running") else 200
                self._send_json(code, res)
            return

        if path == "/api/settings/storage/archive-all":
            try:
                body = self._read_json_body() if int(self.headers.get("Content-Length") or "0") > 0 else {}
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            do_vac = bool(body.get("vacuum", True))
            res = st.db.archive_all_data(vacuum=do_vac)
            self._send_json(200, res)
            return

        m_arc_cmp = _CHAT_ARCHIVE_COMPACT_RE.match(path)
        if m_arc_cmp:
            chat_id = m_arc_cmp.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            res = st.db.compact_chat_archive(chat_id, force_messages=True)
            self._send_json(200, res)
            return

        m_retitle = _CHAT_RETITLE_RE.match(path)
        if m_retitle:
            chat_id = m_retitle.group(1)
            chat = st.db.get_chat(chat_id, include_messages=True)
            if chat is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            force = bool(body.get("force", False))
            cur_source = str(chat.get("title_source") or "heuristic")
            if cur_source != "heuristic" and not force:
                self._send_json(
                    200,
                    {
                        "ok": False,
                        "scheduled": False,
                        "chat_id": chat_id,
                        "reason": "title_locked",
                        "title_source": cur_source,
                    },
                )
                return
            if cur_source != "heuristic" and force:
                st.db.reset_title_source_heuristic(chat_id)
                cur_source = "heuristic"
            st.titler.reset_attempts(chat_id)
            scheduled = st.titler.schedule(chat_id)
            self._send_json(
                202 if scheduled else 200,
                {
                    "ok": True,
                    "scheduled": bool(scheduled),
                    "chat_id": chat_id,
                    "title_source": cur_source,
                },
            )
            return

        m_stop = _CHAT_STOP_RE.match(path)
        if m_stop:
            chat_id = m_stop.group(1)
            stopped, _ = st.stop_turn(chat_id)
            if not stopped and st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            self._send_json(200, {"ok": True, "stopped": bool(stopped)})
            return

        m_medit = _CHAT_MSG_EDIT_RE.match(path)
        if m_medit:
            chat_id, msg_id = m_medit.group(1), m_medit.group(2)
            if st.has_active_turn(chat_id):
                self._send_json(409, {"error": "Chat already has an active turn"})
                return
            self._handle_send_message(chat_id, edit_user_msg_id=msg_id)
            return

        m_mvers_sel = _CHAT_MSG_VERS_SELECT_RE.match(path)
        if m_mvers_sel:
            chat_id, msg_id = m_mvers_sel.group(1), m_mvers_sel.group(2)
            if st.has_active_turn(chat_id):
                self._send_json(409, {"error": "Chat already has an active turn"})
                return
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            v_num = body.get("version_num")
            v_delta = body.get("delta")
            try:
                res = st.db.select_turn_version(
                    chat_id,
                    msg_id,
                    version_num=int(v_num) if v_num is not None else None,
                    delta=int(v_delta) if v_delta is not None else None,
                )
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ValueError as exc:
                msg_e = str(exc)
                code = 409 if msg_e == "not_last_user" else 400
                self._send_json(code, {"error": msg_e})
                return
            self._send_json(200, res)
            return

        if path in ("/api/backup/create", "/api/backups"):
            try:
                body = self._read_json_body() if int(self.headers.get("Content-Length") or "0") > 0 else {}
                keep_n = int(body.get("keep_count", 7)) if isinstance(body, dict) else 7
                res = create_full_backup(
                    st.db,
                    has_active_turn_fn=st.has_any_active_turn,
                    is_compacting_fn=st.compaction_manager.is_any_active,
                    keep_count=keep_n,
                )
            except BundleConflictError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            except (BundleSecurityError, BundleValidationError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(201, res)
            return

        if path in ("/api/backup/restore", "/api/restores"):
            ctype = (self.headers.get("Content-Type") or "").strip().lower()
            try:
                if "application/json" in ctype:
                    body = self._read_json_body()
                    bname = str(body.get("name") or body.get("backup_name") or "").strip()
                    if not bname:
                        raise BundleValidationError("Missing backup name")
                    res = restore_full_backup(
                        st.db,
                        backup_name=bname,
                        has_active_turn_fn=st.has_any_active_turn,
                        is_compacting_fn=st.compaction_manager.is_any_active,
                    )
                else:
                    _fname, raw_b = self._read_upload_bytes(max_bytes=512 * 1024 * 1024)
                    res = restore_full_backup(
                        st.db,
                        raw_bytes=raw_b,
                        has_active_turn_fn=st.has_any_active_turn,
                        is_compacting_fn=st.compaction_manager.is_any_active,
                    )
            except BundleConflictError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            except BundleNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except (BundleSecurityError, BundleValidationError, BundleError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, res)
            return

        if path in ("/api/import/bundle", "/api/imports"):
            try:
                fname, raw_b = self._read_upload_bytes(max_bytes=512 * 1024 * 1024)
                post_qs = urllib.parse.parse_qs(parsed.query)
                confirm_sp = post_qs.get("confirm_system_prompt", ["1"])[0] not in ("0", "false", "no")
                res = import_bundle(st.db, raw_b, filename=fname, confirm_system_prompt=confirm_sp)
            except (BundleSecurityError, BundleValidationError, BundleError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(201, res)
            return

        m_chat_ab_post = _CHAT_AB_RE.match(path)
        if m_chat_ab_post:
            cid = m_chat_ab_post.group(1)
            try:
                body = self._read_json_body()
                variants = body.get("variants") or body.get("arms")
                msg_id = str(body.get("message_id") or "").strip() or None
                prompt_in = str(body.get("prompt") or body.get("content") or "").strip() or None
                inc_ex = bool(body.get("include_existing", False))
                run_async = bool(body.get("async", True))
                res = create_and_start_ab_run(
                    st.db,
                    st.start_turn,
                    cid,
                    variants=variants,
                    message_id=msg_id,
                    prompt=prompt_in,
                    include_existing=inc_ex,
                    run_async=run_async,
                )
            except ABNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ABConflictError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            except (ABValidationError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(202 if run_async else 200, res)
            return

        m_ab_cancel = _AB_CANCEL_RE.match(path)
        if m_ab_cancel:
            rid = m_ab_cancel.group(1)
            try:
                res = cancel_ab_run(st.db, rid, cancel_turn_fn=st.stop_turn)
            except ABNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, res)
            return

        m_ab_win = _AB_WINNER_RE.match(path)
        if m_ab_win:
            rid = m_ab_win.group(1)
            try:
                body = self._read_json_body()
                arm_id = str(body.get("arm_id") or body.get("winner_arm_id") or "").strip()
                if not arm_id:
                    raise ABValidationError("Missing arm_id")
                res = select_ab_winner(st.db, rid, arm_id)
            except ABNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ABConflictError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            except (ABValidationError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, res)
            return

        if path == "/api/jobs/reorder":
            try:
                body = self._read_json_body()
                ordered_ids = body.get("ordered_ids")
                if not isinstance(ordered_ids, list):
                    raise JobValidationError("ordered_ids must be a list")
                if "rev" not in body:
                    raise JobValidationError("Missing rev")
                res = reorder_jobs(st.db, ordered_ids, int(body["rev"]))
            except (ValueError, json.JSONDecodeError, JobValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except JobRevConflictError as exc:
                self._send_json(409, {"error": str(exc), "state": list_jobs(st.db)})
                return
            self._send_json(200, res)
            return

        m_job_act = _JOB_ACTION_RE.match(path)
        if m_job_act:
            job_id, action = m_job_act.group(1), m_job_act.group(2)
            try:
                if action == "cancel":
                    out = cancel_job(st.db, job_id, stop_turn_fn=st.stop_turn)
                elif action == "retry":
                    out = retry_job(st.db, job_id)
                    st.job_runner.wake()
                else:
                    body = self._read_json_body() if int(self.headers.get("Content-Length") or "0") > 0 else {}
                    out = continue_job(st.db, job_id, dismiss=bool(body.get("dismiss", False)))
                    if not body.get("dismiss", False):
                        st.job_runner.wake()
            except (ValueError, json.JSONDecodeError, JobValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except JobNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except JobStateError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(200, out)
            return

        m_chat_jobs = _CHAT_JOBS_RE.match(path)
        if m_chat_jobs:
            chat_id = m_chat_jobs.group(1)
            try:
                body = self._read_json_body()
                # Never allow HTTP callers to spoof internal cache/memory fields.
                for internal_k in ("frozen_memory_tail", "suppress_auto_memory"):
                    body.pop(internal_k, None)
                kind = str(body.get("kind") or "prompt").strip().lower()
                auto_cont = int(body.get("auto_continue_limit") or 0)
                not_before = float(body["not_before"]) if body.get("not_before") is not None else None
                job = enqueue_job(
                    st.db,
                    chat_id,
                    body,
                    kind=kind,
                    auto_continue_limit=auto_cont,
                    not_before=not_before,
                    allow_internal=False,
                )
            except (ValueError, json.JSONDecodeError, JobValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except JobNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            st.job_runner.wake()
            self._send_json(201, job)
            return

        m_art_draft = _CHAT_ARTIFACT_DRAFT_RE.match(path)
        if m_art_draft:
            chat_id, art_id = m_art_draft.group(1), m_art_draft.group(2)
            try:
                body = self._read_json_body() if int(self.headers.get("Content-Length") or "0") > 0 else {}
                ver_num = int(body["version_num"]) if body.get("version_num") is not None else None
                att = artifact_to_draft(st.db, chat_id, art_id, version_num=ver_num)
            except (ValueError, json.JSONDecodeError, ArtifactValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(201, att)
            return

        m_art_vers_post = _CHAT_ARTIFACT_VERS_POST_RE.match(path)
        if m_art_vers_post:
            chat_id, art_id = m_art_vers_post.group(1), m_art_vers_post.group(2)
            try:
                body = self._read_json_body()
                if "base_version" not in body:
                    raise ArtifactValidationError("Missing base_version")
                if "content_text" not in body:
                    raise ArtifactValidationError("Missing content_text")
                ver = create_user_edit_version(
                    st.db,
                    chat_id,
                    art_id,
                    base_version=int(body["base_version"]),
                    content_text=str(body["content_text"]),
                )
            except (ValueError, json.JSONDecodeError, ArtifactValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ArtifactConflictError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            except ArtifactTooLargeError as exc:
                self._send_json(413, {"error": str(exc)})
                return
            self._send_json(201, ver)
            return

        m_arts_post = _CHAT_ARTIFACTS_RE.match(path)
        if m_arts_post:
            chat_id = m_arts_post.group(1)
            try:
                body = self._read_json_body()
                msg_id = str(body.get("message_id") or "").strip()
                if not msg_id:
                    raise ArtifactValidationError("Missing message_id")
                fence_idx = int(body.get("fence_idx", 0))
                art = pin_fence_artifact(
                    st.db,
                    chat_id,
                    msg_id,
                    fence_idx,
                    title=body.get("title"),
                    filename=body.get("filename"),
                )
            except (ValueError, json.JSONDecodeError, ArtifactValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ArtifactTooLargeError as exc:
                self._send_json(413, {"error": str(exc)})
                return
            self._send_json(201, art)
            return

        m_msgs = _CHAT_MSGS_RE.match(path)
        if m_msgs:
            chat_id = m_msgs.group(1)
            if st.has_active_turn(chat_id):
                self._send_json(409, {"error": "Chat already has an active turn"})
                return
            self._handle_send_message(chat_id)
            return

        self._send_json(404, {"error": "Not found"})

    def do_PUT(self) -> None:  # noqa: N802
        if not self._security_ok():
            return
        parsed = urllib.parse.urlsplit(self.path)
        st = self._state()
        if parsed.path == "/api/jobs/settings":
            try:
                body = self._read_json_body()
                res = update_queue_settings(
                    st.db,
                    paused=body.get("paused") if "paused" in body else None,
                    window_start=body.get("window_start") if "window_start" in body else None,
                    window_end=body.get("window_end") if "window_end" in body else None,
                )
            except (ValueError, json.JSONDecodeError, JobValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            st.job_runner.wake()
            self._send_json(200, res)
            return
        if parsed.path == "/api/settings/system-prompt":
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if bool(body.get("reset", False)):
                st.db.set_setting(_SYS_PROMPT_SETTING_KEY, "")
            else:
                raw_custom = body.get("custom_prompt", "")
                if raw_custom is None:
                    raw_custom = ""
                if not isinstance(raw_custom, str):
                    self._send_json(400, {"error": "custom_prompt must be a string"})
                    return
                if len(raw_custom) > _SYS_PROMPT_MAX_CHARS:
                    self._send_json(
                        400,
                        {"error": f"custom_prompt exceeds {_SYS_PROMPT_MAX_CHARS} chars"},
                    )
                    return
                cleaned = raw_custom.strip()
                if not cleaned or cleaned == BASE_PROMPT.strip():
                    st.db.set_setting(_SYS_PROMPT_SETTING_KEY, "")
                else:
                    st.db.set_setting(_SYS_PROMPT_SETTING_KEY, cleaned)
            self._send_json(200, _system_prompt_settings_payload(st.db))
            return
        if parsed.path == "/api/settings/storage":
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            migration_info: Dict[str, Any] = {}
            db_backup_info: Dict[str, Any] = {}
            cfg_updates: Dict[str, Any] = {}
            try:
                # Validate EVERY requested change up front before moving any files on disk (P1-8).
                new_prof: Optional[str] = None
                if "compression_profile" in body and body["compression_profile"] is not None:
                    cand_prof = str(body["compression_profile"]).strip().lower()
                    if cand_prof not in VALID_COMPRESSION_PROFILES:
                        raise ValueError(f"Invalid compression_profile: {cand_prof!r}")
                    new_prof = cand_prof
                new_ht: Optional[int] = None
                if "hot_tail_messages" in body and body["hot_tail_messages"] is not None:
                    new_ht = max(4, min(200, int(body["hot_tail_messages"])))
                new_arc_path: Optional[Path] = None
                if "archive_dir" in body and str(body["archive_dir"] or "").strip():
                    new_arc_path = validate_writable_directory(str(body["archive_dir"]).strip())
                new_db_path: Optional[Path] = None
                if "db_path" in body and str(body["db_path"] or "").strip():
                    cand_db = Path(str(body["db_path"]).strip()).expanduser().resolve()
                    if cand_db.is_dir():
                        cand_db = cand_db / "studio.db"
                    validate_writable_directory(str(cand_db.parent))
                    new_db_path = cand_db

                if new_prof is not None:
                    prof = st.db.archive_store.set_compression_profile(new_prof)
                    cfg_updates["compression_profile"] = prof
                if new_ht is not None:
                    st.db.hot_tail_messages = new_ht
                    cfg_updates["hot_tail_messages"] = new_ht
                if new_arc_path is not None:
                    move_existing = bool(body.get("move_existing", True))
                    with st.db.write_operation_lock():
                        migration_info = st.db.archive_store.migrate_archive_dir(
                            str(new_arc_path), move_files=move_existing
                        )
                    cfg_updates["archive_dir"] = str(st.db.archive_store.archive_dir)
                    # Persist immediately after archive migration so a later DB copy error
                    # can never leave storage_config pointing at the old empty directory.
                    save_storage_config({"archive_dir": cfg_updates["archive_dir"]}, st.storage_config_path)
                if new_db_path is not None:
                    if bool(body.get("copy_db", True)) and new_db_path != st.db.db_path:
                        db_backup_info = st.db.backup_db_to(new_db_path)
                    cfg_updates["db_path"] = str(new_db_path)
                saved_cfg = save_storage_config(cfg_updates, st.storage_config_path)
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            except (ValueError, OSError) as exc:
                self._send_json(400, {"error": str(exc)})
                return

            stats = st.db.get_storage_stats()
            stats["configured_db_path"] = str(saved_cfg.get("db_path") or st.db.db_path)
            stats["configured_archive_dir"] = str(st.db.archive_store.archive_dir)
            stats["db_restart_required"] = (
                Path(stats["configured_db_path"]).resolve() != Path(st.db.db_path).resolve()
            )
            stats["compression_profiles"] = list(VALID_COMPRESSION_PROFILES)
            stats["migration"] = migration_info
            stats["db_backup"] = db_backup_info
            self._send_json(200, stats)
            return
        self._send_json(404, {"error": "Not found"})

    def do_PATCH(self) -> None:  # noqa: N802
        if not self._security_ok():
            return
        parsed = urllib.parse.urlsplit(self.path)
        st = self._state()

        m_job_patch = _JOB_ITEM_RE.match(parsed.path)
        if m_job_patch:
            try:
                body = self._read_json_body()
                updated = patch_job(st.db, m_job_patch.group(1), body)
            except (ValueError, json.JSONDecodeError, JobValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except JobNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except JobStateError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(200, updated)
            return

        m_art_patch = _CHAT_ARTIFACT_ITEM_RE.match(parsed.path)
        if m_art_patch:
            chat_id, art_id = m_art_patch.group(1), m_art_patch.group(2)
            try:
                body = self._read_json_body()
                updated = patch_artifact(
                    st.db,
                    chat_id,
                    art_id,
                    title=body.get("title") if "title" in body else None,
                    pinned=bool(body["pinned"]) if "pinned" in body else None,
                    merge_into_id=body.get("merge_into_id") if "merge_into_id" in body else None,
                )
            except (ValueError, json.JSONDecodeError, ArtifactValidationError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except ArtifactNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, updated)
            return

        m_prompt_patch = _PROMPT_ITEM_RE.match(parsed.path)
        if m_prompt_patch:
            try:
                body = self._read_json_body()
                unknown = set(body.keys()) - ALLOWED_PROMPT_PATCH_FIELDS
                if unknown:
                    self._send_json(400, {"error": f"Disallowed prompt patch field(s): {sorted(unknown)}"})
                    return
                updated = st.db.update_prompt_template(m_prompt_patch.group(1), **body)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if updated is None:
                self._send_json(404, {"error": "Prompt template not found"})
                return
            st.prompt_suggester.mark_dirty()
            self._send_json(200, updated)
            return

        m_proj = _PROJ_ITEM_RE.match(parsed.path)
        if m_proj:
            try:
                body = self._read_json_body()
                unknown = set(body.keys()) - ALLOWED_PROJECT_PATCH_FIELDS
                if unknown:
                    self._send_json(400, {"error": f"Disallowed project patch field(s): {sorted(unknown)}"})
                    return
                updated = st.db.update_project(m_proj.group(1), **body)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if updated is None:
                self._send_json(404, {"error": "Project not found"})
                return
            self._send_json(200, updated)
            return

        m_mem = _MEM_ITEM_RE.match(parsed.path)
        if m_mem:
            try:
                body = self._read_json_body()
                unknown = set(body.keys()) - ALLOWED_MEMORY_PATCH_FIELDS
                if unknown:
                    self._send_json(400, {"error": f"Disallowed memory patch field(s): {sorted(unknown)}"})
                    return
                updated = st.db.update_memory(m_mem.group(1), **body)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if updated is None:
                self._send_json(404, {"error": "Memory not found"})
                return
            self._send_json(200, updated)
            return

        m_chat = _CHAT_ITEM_RE.match(parsed.path)
        if not m_chat:
            self._send_json(404, {"error": "Not found"})
            return
        try:
            body = self._read_json_body()
            unknown = set(body.keys()) - ALLOWED_CHAT_PATCH_FIELDS
            if unknown:
                self._send_json(400, {"error": f"Disallowed chat patch field(s): {sorted(unknown)}"})
                return
            if "project_id" in body and body["project_id"] is not None:
                pid_raw = str(body["project_id"]).strip()
                if pid_raw in ("", "free", "null"):
                    body["project_id"] = None
                elif st.db.get_project(pid_raw) is None:
                    self._send_json(404, {"error": "Project not found"})
                    return
                else:
                    body["project_id"] = pid_raw
            updated = st.db.update_chat(m_chat.group(1), **body)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        if updated is None:
            self._send_json(404, {"error": "Chat not found"})
            return
        self._send_json(200, updated)

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._security_ok():
            return
        parsed = urllib.parse.urlsplit(self.path)
        st = self._state()
        m_art_del = _CHAT_ARTIFACT_ITEM_RE.match(parsed.path)
        if m_art_del:
            chat_id, art_id = m_art_del.group(1), m_art_del.group(2)
            if not delete_artifact(st.db, chat_id, art_id):
                self._send_json(404, {"error": "Artifact not found"})
                return
            self._send_json(200, {"ok": True, "deleted": art_id})
            return
        m_prompt_del = _PROMPT_ITEM_RE.match(parsed.path)
        if m_prompt_del:
            if not st.db.delete_prompt_template(m_prompt_del.group(1)):
                self._send_json(404, {"error": "Prompt template not found"})
                return
            st.prompt_suggester.mark_dirty()
            self._send_json(200, {"ok": True, "deleted": m_prompt_del.group(1)})
            return
        m_proj = _PROJ_ITEM_RE.match(parsed.path)
        if m_proj:
            if not st.db.delete_project(m_proj.group(1)):
                self._send_json(404, {"error": "Project not found"})
                return
            self._send_json(200, {"ok": True, "deleted": m_proj.group(1)})
            return
        m_mem = _MEM_ITEM_RE.match(parsed.path)
        if m_mem:
            if not st.db.delete_memory(m_mem.group(1)):
                self._send_json(404, {"error": "Memory not found"})
                return
            self._send_json(200, {"ok": True, "deleted": m_mem.group(1)})
            return
        m_att = _ATT_ITEM_RE.match(parsed.path)
        if m_att:
            att_id = m_att.group(1)
            ok, reason = st.db.delete_attachment(att_id, only_unattached=True)
            if not ok:
                status = 409 if reason == "attached" else 404
                err = "Cannot delete attachment already linked to a message" if reason == "attached" else "Attachment not found"
                self._send_json(status, {"error": err})
                return
            self._send_json(200, {"ok": True, "deleted": att_id})
            return
        m_folders_del = _CHAT_FOLDERS_RE.match(parsed.path)
        if m_folders_del:
            chat_id = m_folders_del.group(1)
            if st.db.get_chat(chat_id, include_messages=False) is None:
                self._send_json(404, {"error": "Chat not found"})
                return
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            raw_folder = str(body.get("path") or qs.get("path", [""])[0] or "").strip()
            if bool(body.get("all", False)):
                removed_files = 0
                try:
                    for f_entry in st.db.get_chat_mounted_folders(chat_id):
                        f_res = unmount_folder_for_chat(st.db, chat_id, str(f_entry.get("path") or ""))
                        removed_files += int(f_res.get("removed_files") or 0)
                except Exception as exc:
                    self._send_json(500, {"error": f"Folder unmount failed: {exc}"})
                    return
                self._send_json(200, {"ok": True, "removed_files": removed_files, "mounted_folders": []})
                return
            if not raw_folder:
                self._send_json(400, {"error": "Missing path (or all=true)"})
                return
            try:
                self._send_json(200, unmount_folder_for_chat(st.db, chat_id, raw_folder))
            except Exception as exc:
                self._send_json(500, {"error": f"Folder unmount failed: {exc}"})
            return
        m_chat = _CHAT_ITEM_RE.match(parsed.path)
        if not m_chat:
            self._send_json(404, {"error": "Not found"})
            return
        chat_id = m_chat.group(1)
        if not st.db.delete_chat(chat_id):
            self._send_json(404, {"error": "Chat not found"})
            return
        self._send_json(200, {"ok": True, "deleted": chat_id})

    def _handle_upload_attachment(self) -> None:
        st = self._state()
        ctype = (self.headers.get("Content-Type") or "").lower()
        try:
            raw_len = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return
        max_req = int(MAX_FILE_BYTES * 1.4) + 131072
        if raw_len <= 0 or raw_len > max_req:
            max_mib = MAX_FILE_BYTES // (1024 * 1024)
            self._send_json(
                413 if raw_len > max_req else 400,
                {"error": f"Attachment payload size out of bounds (max {max_mib} MiB)"},
            )
            return
        raw_body = self.rfile.read(raw_len)
        try:
            if ctype.startswith("multipart/form-data"):
                filename, mime, file_bytes = parse_multipart_file(self.headers.get("Content-Type", ""), raw_body)
            else:
                obj = json.loads(raw_body.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON body must be an object")
                filename = str(obj.get("filename") or "attachment")
                mime = str(obj.get("mime_type") or "")
                b64 = str(obj.get("data_base64") or "")
                if not b64:
                    raise ValueError("Missing data_base64")
                if "," in b64 and b64.startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                file_bytes = base64.b64decode(b64, validate=True)
            processed = process_attachment(filename, file_bytes, claimed_mime=mime)
        except Exception as exc:
            msg = str(exc)
            status = 413 if "too large" in msg.lower() else 400
            self._send_json(status, {"error": msg})
            return

        rec = st.db.create_attachment(
            filename=processed["filename"],
            mime_type=processed["mime_type"],
            kind=processed["kind"],
            size_bytes=processed["size_bytes"],
            sha256=processed["sha256"],
            extracted_text=processed["extracted_text"],
            full_text=processed.get("full_text"),
            blob=processed["blob"],
        )
        self._send_json(
            201,
            {
                "id": rec["id"],
                "corpus_doc_id": rec.get("corpus_doc_id") or rec["id"],
                "filename": rec["filename"],
                "kind": rec["kind"],
                "mime_type": rec["mime_type"],
                "size_bytes": rec["size_bytes"],
                "extracted_chars": len(processed["extracted_text"]),
                "full_chars": int(rec.get("full_chars") or processed.get("full_chars") or 0),
                "chunk_count": int(rec.get("chunk_count") or 0),
                "block_32k_count": int(rec.get("block_32k_count") or 0),
                "preview": processed["preview"],
                "warning": processed["warning"],
                "width": processed["width"],
                "height": processed["height"],
            },
        )

    def _handle_engine_ctl(self, action: str) -> None:
        st = self._state()
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        seq_raw = body.get("turn_seq")
        if seq_raw is None:
            seq_raw = body.get("req_id")
        if seq_raw is None:
            eng = st.get_engine_live(force_refresh=True)
            if not eng["online"]:
                self._send_json(502, {"ok": False, "error": "Engine offline"})
                return
            seq_raw = eng.get("seq") or 0

        try:
            turn_seq = int(seq_raw)
        except (TypeError, ValueError):
            self._send_json(400, {"ok": False, "error": "Invalid turn_seq/req_id"})
            return

        if turn_seq <= 0:
            self._send_json(409, {"ok": False, "error": "No active turn to control"})
            return

        status, parsed, raw_text = st.engine_request_json(
            "POST",
            f"/api/active/{action}",
            payload={"turn_seq": turn_seq},
            timeout=3.0,
        )
        if status == 0:
            self._send_json(502, {"ok": False, "error": f"Engine unreachable: {raw_text}"})
            return
        if parsed is not None:
            self._send_json(status, parsed)
        else:
            self._send_json(status, {"ok": 200 <= status < 300, "raw": raw_text[:400]})

    def _handle_send_message(self, chat_id: str, *, edit_user_msg_id: Optional[str] = None) -> None:
        st = self._state()
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        turn, status_code, err_payload = st.start_turn(
            chat_id,
            body,
            source="http",
            edit_user_msg_id=edit_user_msg_id,
        )
        if turn is None:
            self._send_json(status_code, err_payload or {"error": "Turn rejected"})
            return
        self._stream_turn_session(turn, after_id=0)

    def _handle_send_message_guarded(
        self,
        chat_id: str,
        body: Dict[str, Any],
        *,
        edit_user_msg_id: Optional[str] = None,
        state_override: Optional[StudioState] = None,
        error_sink: Optional[Any] = None,
        job_id: Optional[str] = None,
        source: str = "http",
        on_finished: Optional[Any] = None,
    ) -> Optional[ActiveTurnSession]:
        turn_started_at = time.monotonic()
        st = state_override if state_override is not None else self._state()

        def _fail(code: int, payload: Dict[str, Any]) -> None:
            if error_sink is not None:
                error_sink(code, payload)
            else:
                self._send_json(code, payload)

        chat = st.db.get_chat(chat_id, include_messages=False)
        if chat is None:
            _fail(404, {"error": "Chat not found"})
            return None

        is_edit_mode = bool(edit_user_msg_id)
        orig_edit_user: Optional[Dict[str, Any]] = None
        orig_edit_asst: Optional[Dict[str, Any]] = None
        if is_edit_mode:
            try:
                orig_edit_user, orig_edit_asst = st.db.get_last_turn_pair(chat_id, str(edit_user_msg_id))
            except KeyError as exc:
                _fail(404, {"error": str(exc)})
                return None
            except ValueError as exc:
                _fail(409, {"error": str(exc)})
                return None

        content = str(body.get("content") or "")
        attachment_ids_raw = body.get("attachment_ids") or []
        if not isinstance(attachment_ids_raw, list):
            _fail(400, {"error": "attachment_ids must be a list"})
            return None
        attachment_ids = [str(x) for x in attachment_ids_raw if x]
        if len(attachment_ids) > MAX_ATTACHMENTS_PER_MSG:
            _fail(400, {"error": f"Too many attachments (max {MAX_ATTACHMENTS_PER_MSG})"})
            return None
        existing_edit_atts = list((orig_edit_user or {}).get("attachments") or []) if is_edit_mode else []
        if not content.strip() and not attachment_ids and not existing_edit_atts:
            _fail(400, {"error": "Message content cannot be empty"})
            return None

        # Pre-validate the complete batch before taint writes or user-message creation.
        # Only genuine drafts (chat_id IS NULL AND message_id IS NULL) may be promoted.
        def _promotion_conflict(att_row: Dict[str, Any]) -> str:
            aid = str(att_row.get("id") or "")
            if aid.startswith("fld_"):
                return f"Folder attachment cannot be linked to a message: {aid}"
            if att_row.get("chat_id") is not None or att_row.get("message_id") is not None:
                return f"Attachment is not a reusable draft: {aid}"
            return ""

        attachment_shas: List[str] = []
        att_rows_pre: List[Dict[str, Any]] = []
        taint_by_att: Dict[str, int] = {}
        turn_user_taint = int((orig_edit_user or {}).get("taint") or TAINT_USER_TYPED) if is_edit_mode else TAINT_USER_TYPED
        for aid in attachment_ids:
            if aid.startswith("fld_"):
                _fail(409, {"error": f"Folder attachment cannot be linked to a message: {aid}"})
                return None
            att_row = st.db.get_attachment(aid, include_blob=False)
            if att_row is None:
                _fail(404, {"error": f"Attachment not found: {aid}"})
                return None
            conflict = _promotion_conflict(att_row)
            if conflict:
                _fail(409, {"error": conflict})
                return None
            att_rows_pre.append(att_row)

        for aid, att_row in zip(attachment_ids, att_rows_pre):
            att_sha = str(att_row.get("sha256") or "").strip().lower()
            if not att_sha and att_row.get("extracted_text"):
                att_sha = hashlib.sha256(str(att_row["extracted_text"]).encode("utf-8")).hexdigest()
            if att_sha:
                attachment_shas.append(att_sha)
                # Inherit max(existing_blob_taint, 3): prevents web->file->re-read laundering!
                eff_att_taint = st.db.record_blob_taint(att_sha, TAINT_ATTACHMENT)
                taint_by_att[aid] = eff_att_taint
                turn_user_taint = max(turn_user_taint, eff_att_taint)
            else:
                taint_by_att[aid] = TAINT_ATTACHMENT
                turn_user_taint = max(turn_user_taint, TAINT_ATTACHMENT)
        first_blob_sha = attachment_shas[0] if attachment_shas else str((orig_edit_user or {}).get("blob_sha") or "")

        # Block B pre-turn: incrementally re-index mounted read-only folders into the corpus.
        # Mounted folder files are external data -> latch turn taint + corpus pack for this turn!
        mounted_folders_pre = st.db.get_chat_mounted_folders(chat_id)
        folder_tail = ""
        if mounted_folders_pre:
            mounted_files_pre = sum(
                len(f.get("files") or {}) if isinstance(f.get("files"), dict) else 0
                for f in mounted_folders_pre
            )
            try:
                sync_res = sync_mounted_folders(st.db, chat_id)
            except Exception:
                sync_res = {}
            mounted_folders_post = st.db.get_chat_mounted_folders(chat_id)
            mounted_files_post = sum(
                len(f.get("files") or {}) if isinstance(f.get("files"), dict) else 0
                for f in mounted_folders_post
            )
            if (
                mounted_files_pre > 0
                or mounted_files_post > 0
                or int(sync_res.get("total_files") or 0) > 0
                or int(sync_res.get("indexed") or 0) > 0
                or int(sync_res.get("updated") or 0) > 0
            ):
                turn_user_taint = max(turn_user_taint, TAINT_ATTACHMENT)
            folder_tail = build_mounted_folders_summary(mounted_folders_post)

        effort_req = str(body.get("effort") or chat["current_effort"] or "high").strip().lower()
        try:
            effort_plan = resolve_effort_params(chat["header_effort"], effort_req)
        except ValueError as exc:
            _fail(400, {"error": str(exc)})
            return None

        temp_raw = body.get("temperature", chat["temperature"])
        try:
            temperature = float(temp_raw)
            if not (0.0 <= temperature <= 2.0):
                raise ValueError("temperature must be between 0.0 and 2.0")
        except (TypeError, ValueError) as exc:
            _fail(400, {"error": str(exc)})
            return None

        max_rt_raw = body.get("max_runtime_s", chat.get("max_runtime_s", 0.0))
        try:
            max_runtime_s = float(max_rt_raw if max_rt_raw is not None else 0.0)
            if not (0.0 <= max_runtime_s <= 86400.0):
                raise ValueError("max_runtime_s must be between 0 and 86400")
        except (TypeError, ValueError) as exc:
            _fail(400, {"error": str(exc)})
            return None

        # PERSIST deadline wiring: fix the turn deadline ONCE (absolute wall-clock, like
        # gpt-6.3-astra persistent reasoning) and hand the REMAINING seconds to the engine
        # on every round via `persistent_timeout_s` (engine parses that field, hpp:
        # extract_persistent_deadline_seconds). 0/None = no deadline (unchanged behavior).
        persist_turn_deadline_mono = (
            turn_started_at + max_runtime_s
            if (max_runtime_s > 0.0 and bool(effort_plan.get("persistent")))
            else None
        )

        grace_env = os.environ.get("MEGASLOT_RUNTIME_CAP_GRACE_S")
        try:
            grace_s = float(grace_env) if grace_env is not None else DEFAULT_RUNTIME_CAP_GRACE_SEC
            if grace_s < 0.05:
                grace_s = 0.05
        except ValueError:
            grace_s = DEFAULT_RUNTIME_CAP_GRACE_SEC

        web_mode_raw = body.get("web_mode", chat.get("web_mode", "off"))
        web_mode = str(web_mode_raw or "off").strip().lower()
        if web_mode not in VALID_WEB_MODES:
            _fail(400, {"error": f"Invalid web_mode: {web_mode_raw!r}"})
            return None

        project_id: Optional[str] = chat.get("project_id") or None

        # Check engine vision capability & ctx_max early so dynamic inline budget scales with 262K / 1M / 4M!
        eng_live_pre = st.get_engine_live()
        if eng_live_pre.get("busy"):
            vision_enabled = bool(st._cached_vision_enabled or st.vision_passthrough)
            pre_turn_seq = int(eng_live_pre.get("seq") or 0)
            eng_pre_busy = True
            eng_ctx_max_pre = int(eng_live_pre.get("ctx_max") or st._cached_ctx_max or 0)
        else:
            eng_now = st.get_engine_status(timeout=1.2)
            vision_enabled = bool(eng_now.get("vision_enabled") or st.vision_passthrough)
            pre_turn_seq = int(eng_now.get("active_turn_seq") or eng_now.get("active_req_id") or 0)
            eng_pre_busy = bool(eng_now.get("busy"))
            eng_ctx_max_pre = int(eng_now.get("ctx_max") or st._cached_ctx_max or 0)

        inline_char_budget = compute_inline_char_budget(eng_ctx_max_pre)
        turn_doc_chars_sum = sum(
            int(a.get("full_chars") or len(str(a.get("extracted_text") or "")))
            for a in att_rows_pre
            if str(a.get("kind") or "") == "document"
        )
        turn_has_large_or_manifest_doc = any(
            str(a.get("kind") or "") == "document"
            and int(a.get("full_chars") or len(str(a.get("extracted_text") or ""))) > MAX_EXTRACTED_CHARS
            for a in att_rows_pre
        ) or (turn_doc_chars_sum > inline_char_budget)

        corpus_ever = (
            bool(chat.get("corpus_tools_ever_enabled"))
            or bool(mounted_folders_pre)
            or turn_has_large_or_manifest_doc
            or st.db.has_corpus_manifest_or_large_docs(chat_id=chat_id, project_id=project_id)
        )
        # Tabular auto-latch: any CSV/TSV/XLSX in this turn or anywhere in the chat activates table_query!
        table_ever = (
            bool(chat.get("table_tools_ever_enabled"))
            or any(is_tabular_filename(a.get("filename", "")) for a in att_rows_pre)
            or st.db.chat_has_tabular_attachments(chat_id)
        )
        compute_ever = bool(chat.get("compute_tools_ever_enabled"))
        prompt_ver = int(chat.get("prompt_version") or 1)
        web_ever = bool(chat.get("web_tools_ever_enabled")) or (web_mode != "off" and st.mcp_hub.enabled)
        include_web_tools = bool(st.mcp_hub.enabled and web_ever)
        include_recall_tools = bool(st.compaction_enabled and chat.get("compaction_enabled", 1))
        include_corpus_tools = bool(corpus_ever)
        include_table_tools = bool(table_ever)
        include_compute_tools = bool(compute_ever)
        has_any_tools = (
            include_web_tools
            or include_recall_tools
            or include_corpus_tools
            or include_table_tools
            or include_compute_tools
        )
        # Upstream tool order MUST mirror studio/compaction.py::_build_warm_tools byte-exactly (KV prefix)!
        upstream_tools: List[Dict[str, Any]] = []
        if include_web_tools:
            upstream_tools.extend(CANONICAL_WEB_TOOLS_V1 if prompt_ver <= 1 else CANONICAL_WEB_TOOLS)
        if include_recall_tools:
            upstream_tools.extend(CANONICAL_RECALL_TOOLS)
        if include_corpus_tools:
            upstream_tools.extend(CANONICAL_CORPUS_TOOLS)
        if include_table_tools:
            upstream_tools.extend(CANONICAL_TABLE_TOOLS)
        if include_compute_tools:
            upstream_tools.extend(CANONICAL_COMPUTE_TOOLS)

        # Persist updated effort/temperature/max_runtime_s/web_mode/corpus preference on chat (keep header_effort intact!).
        patch_fields: Dict[str, Any] = {
            "current_effort": effort_plan["effort_used"],
            "temperature": temperature,
            "max_runtime_s": max_runtime_s,
            "web_mode": web_mode,
            "web_tools_ever_enabled": 1 if web_ever else 0,
            "corpus_tools_ever_enabled": 1 if corpus_ever else 0,
            "table_tools_ever_enabled": 1 if table_ever else 0,
            "compute_tools_ever_enabled": 1 if compute_ever else 0,
        }
        ctx_prefs = st.mcp_hub.get_context_prefs()
        ctx_header = str(chat.get("context_header") or "")
        if not ctx_header:
            header_parts: List[str] = []
            if ctx_prefs.get("inject_date_location", True):
                saved_loc = str(ctx_prefs.get("location") or "").strip()
                saved_tz = str(ctx_prefs.get("timezone") or "").strip()
                eff_loc = saved_loc or str(body.get("client_location") or "").strip()
                eff_tz = saved_tz or str(body.get("client_timezone") or "").strip()
                header_parts.append(_build_context_header(ctx_prefs, override_tz=eff_tz, override_loc=eff_loc))
            if project_id:
                proj_obj = st.db.get_project(project_id)
                proj_summary = str((proj_obj or {}).get("pinned_summary") or "").strip()
                if proj_summary:
                    header_parts.append(f"Project summary:\n{proj_summary}")
            if header_parts:
                ctx_header = "\n\n".join(header_parts)
                patch_fields["context_header"] = ctx_header
        st.db.update_chat(chat_id, **patch_fields)

        # Cache-safe date tail: if the frozen context_header date is stale vs. today (effective TZ),
        # append a [Current date: ...] line to the persisted memory_tail (byte-exact KV replay)!
        date_tz_override = str(ctx_prefs.get("timezone") or "").strip() or str(body.get("client_timezone") or "").strip()
        date_tail = _maybe_build_date_tail(ctx_header, ctx_prefs, override_tz=date_tz_override)

        # Stage M2: cache-safe project memory injection (isolated: free chats get zero project memories!).
        frozen_tail_in = body.get("frozen_memory_tail") if source != "http" else None
        suppress_auto_mem = bool(body.get("suppress_auto_memory")) if source != "http" else False
        req_priority = str(body.get("priority") or "").strip().lower() if source != "http" else ""
        memory_tail = ""
        injected_memory_ids: List[str] = []
        injected_mem_taint = 0
        if frozen_tail_in is not None:
            memory_tail = str(frozen_tail_in)
        elif project_id:
            proj_active_cards = st.db.list_memories(project_id=project_id, status="active")
            memory_tail, injected_memory_ids = build_memory_context_tail(content, proj_active_cards)
            if injected_memory_ids:
                inj_set = set(injected_memory_ids)
                for card in proj_active_cards:
                    if str(card.get("id")) in inj_set:
                        c_taint = clamp_taint(card.get("taint", 0))
                        if card.get("bank") == "web_l4b":
                            c_taint = max(c_taint, TAINT_WEB)
                        if c_taint >= TAINT_ATTACHMENT:
                            injected_mem_taint = max(injected_mem_taint, c_taint)

        # PERSIST v3 Rule 1: Turn 0 is byte-identical to `max` — NO contract line or [VERIFIED]
        # marker in memory_tail and NO extra clock() tool! Only cache-safe date & folder tails.
        # For A/B arms with a frozen_memory_tail, keep memory_tail verbatim for exact shared prefix!
        if not (source == "ab_arm" and frozen_tail_in is not None):
            for tail_part in (date_tail, folder_tail):
                if tail_part:
                    memory_tail = f"{memory_tail}\n\n{tail_part}" if memory_tail else tail_part

        # Stage M3: snapshot prior ctx_taint BEFORE saving/editing the current user message.
        if is_edit_mode:
            assert orig_edit_user is not None
            prior_taint_rows = st.db.get_messages_range(chat_id, seq_from=1, seq_to=max(0, int(orig_edit_user["seq"]) - 1))
            prev_ctx_taint = max([0] + [max(clamp_taint(m.get("ctx_taint", 0)), clamp_taint(m.get("taint", 0))) for m in prior_taint_rows])
            user_ctx_taint = max(prev_ctx_taint, turn_user_taint, injected_mem_taint)
            # Snapshot existing (user, assistant) as v1 before generating a new version!
            st.db.snapshot_initial_turn_version(chat_id, str(orig_edit_user["id"]))
            linked_atts = existing_edit_atts
            user_msg = dict(orig_edit_user)
            user_msg["content"] = content
            user_msg["effort_used"] = effort_plan["effort_used"]
            user_msg["memory_tail"] = memory_tail
            user_msg["taint"] = turn_user_taint
            user_msg["ctx_taint"] = user_ctx_taint
            user_msg["attachments"] = linked_atts
        else:
            prev_ctx_taint = st.db.get_chat_max_ctx_taint(chat_id)
            user_ctx_taint = max(prev_ctx_taint, turn_user_taint, injected_mem_taint)
            # Close the validation/promotion race with the same reentrant lock used by DB writers.
            with st.db.write_operation_lock():
                for aid in attachment_ids:
                    if aid.startswith("fld_"):
                        _fail(409, {"error": f"Folder attachment cannot be linked to a message: {aid}"})
                        return None
                    att_row = st.db.get_attachment(aid, include_blob=False)
                    if att_row is None:
                        _fail(404, {"error": f"Attachment not found: {aid}"})
                        return None
                    conflict = _promotion_conflict(att_row)
                    if conflict:
                        _fail(409, {"error": conflict})
                        return None

                # Persist user message + exact rendered memory_tail immediately for KV-safe future replay.
                user_msg = st.db.add_message(
                    chat_id=chat_id,
                    role="user",
                    content=content,
                    parent_id=body.get("parent_id"),
                    effort_used=effort_plan["effort_used"],
                    memory_tail=memory_tail,
                    auto_title_first_user=True,
                    taint=turn_user_taint,
                    ctx_taint=user_ctx_taint,
                    blob_sha=first_blob_sha,
                    job_id=job_id,
                )
                st.prompt_suggester.mark_dirty()
                try:
                    linked_atts = st.db.link_attachments_to_message(
                        attachment_ids,
                        chat_id,
                        user_msg["id"],
                        inline_char_budget=inline_char_budget,
                        project_id=project_id,
                        taint_by_att=taint_by_att,
                    )
                except AttachmentLinkConflictError as exc:
                    _fail(409, {"error": str(exc)})
                    return None
            user_msg["attachments"] = linked_atts
        updated_chat = st.db.get_chat(chat_id, include_messages=False)

        def _load_blob(aid: str) -> Optional[bytes]:
            row = st.db.get_attachment(aid, include_blob=True)
            return row.get("blob") if row else None

        def _append_tail(base_content: Any, tail: str) -> Any:
            if not tail:
                return base_content
            if isinstance(base_content, list):
                parts_copy = list(base_content)
                for idx_p, part in enumerate(parts_copy):
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts_copy[idx_p] = {"type": "text", "text": f"{part.get('text', '')}\n\n{tail}"}
                        return parts_copy
                parts_copy.append({"type": "text", "text": tail})
                return parts_copy
            return f"{base_content}\n\n{tail}" if base_content else tail

        # Build OpenAI message history with exact byte-for-byte reasoning_content, grouped tool rounds, & memory tails!
        # Stage M3: when an active compacted epoch exists, replace prefix messages <= cut_seq with rendered_prefix
        # while the lossless messages table remains completely untouched.
        active_epoch = st.db.get_active_epoch(chat_id) if include_recall_tools else None
        epoch_cut_seq = int(active_epoch.get("cut_seq") or 0) if active_epoch is not None else 0
        if active_epoch is not None:
            prev_ctx_taint = max(prev_ctx_taint, clamp_taint(active_epoch.get("ctx_taint", 0)))

        mounted_folders_now = st.db.get_chat_mounted_folders(chat_id) if mounted_folders_pre else []
        preloaded_folder_block = ""
        if mounted_folders_now:
            preloaded_folder_block, _preload_toks, _preload_fits = build_preloaded_folders_block(
                st.db, chat_id, mounted_folders_now, ctx_max=eng_ctx_max_pre
            )
            if preloaded_folder_block:
                prev_ctx_taint = max(prev_ctx_taint, TAINT_ATTACHMENT)

        upstream_messages: List[Dict[str, Any]] = []
        upstream_messages.append({
            "role": "system",
            "content": build_system_content(
                context_header=ctx_header,
                include_web=include_web_tools,
                include_recall=include_recall_tools,
                include_corpus=include_corpus_tools,
                include_table=include_table_tools,
                include_compute=include_compute_tools,
                prompt_version=prompt_ver,
                user_prompt=str(chat.get("system_prompt") or ""),
                base_prompt=st.db.get_setting(_SYS_PROMPT_SETTING_KEY, ""),
            ),
        })
        if preloaded_folder_block:
            upstream_messages.append({"role": "system", "content": preloaded_folder_block})
        if active_epoch is not None and active_epoch.get("rendered_prefix"):
            upstream_messages.append({"role": "system", "content": str(active_epoch["rendered_prefix"])})
        # Hydrate ONLY live uncompacted history (seq > epoch_cut_seq and < current user_msg.seq)
        # so compacted & archived turns in `<chat_id>.msarc` are NEVER unnecessarily decompressed!
        prior_end_seq = int(user_msg["seq"]) - 1
        prev_msgs: List[Dict[str, Any]] = []
        if prior_end_seq > epoch_cut_seq:
            prev_msgs = st.db.get_messages_range(
                chat_id,
                seq_from=epoch_cut_seq + 1,
                seq_to=prior_end_seq,
            )
            prev_att_map = st.db.get_attachments_for_chat(chat_id, message_ids=[m["id"] for m in prev_msgs])
            for pm in prev_msgs:
                pm["attachments"] = prev_att_map.get(pm["id"], [])
                raw_tc = pm.get("tool_calls_json") or ""
                if raw_tc:
                    try:
                        pm["tool_records"] = json.loads(raw_tc)
                    except json.JSONDecodeError:
                        pm["tool_records"] = []
                else:
                    pm["tool_records"] = []

        # Provenance allow-list for the web_fetch gate (tainted chats): URLs the user typed in any
        # user message (including compacted history), URLs seen in prior tool results, and approved URLs.
        # NEVER extracted from attachment texts! Hydrate the compacted prefix only when the gate can fire.
        allowed_fetch_urls: Set[str] = set()
        provenance_msgs = prev_msgs
        if (
            include_web_tools
            and max(prev_ctx_taint, turn_user_taint, injected_mem_taint) >= TAINT_ATTACHMENT
            and epoch_cut_seq > 0
            and prior_end_seq > 0
        ):
            compacted_end_seq = min(epoch_cut_seq, prior_end_seq)
            compacted_provenance_msgs = st.db.get_messages_range(
                chat_id,
                seq_from=1,
                seq_to=compacted_end_seq,
            )
            provenance_msgs = compacted_provenance_msgs + prev_msgs
        for prev in provenance_msgs:
            if prev.get("role") == "user":
                for u_raw in _extract_urls_from_text(str(prev.get("content") or "")):
                    nu = _normalize_provenance_url(u_raw)
                    if nu:
                        allowed_fetch_urls.add(nu)
            prev_tool_records = prev.get("tool_records")
            if prev_tool_records is None:
                try:
                    prev_tool_records = json.loads(str(prev.get("tool_calls_json") or "[]"))
                except json.JSONDecodeError:
                    prev_tool_records = []
            if not isinstance(prev_tool_records, list):
                prev_tool_records = []
            for tr in prev_tool_records:
                if isinstance(tr, dict):
                    for u_raw in tr.get("urls") or []:
                        if isinstance(u_raw, str):
                            nu = _normalize_provenance_url(u_raw)
                            if nu:
                                allowed_fetch_urls.add(nu)
        for u_raw in _extract_urls_from_text(content):
            nu = _normalize_provenance_url(u_raw)
            if nu:
                allowed_fetch_urls.add(nu)
        for u_raw in st.db.get_chat_approved_urls(chat_id):
            nu = _normalize_provenance_url(u_raw)
            if nu:
                allowed_fetch_urls.add(nu)

        for prev in prev_msgs:
            if prev["role"] == "assistant":
                upstream_messages.extend(build_replay_assistant_messages(prev))
            elif prev["role"] == "user":
                p_atts = prev.get("attachments") or []
                p_content = format_attachment_prompt_content(
                    prev["content"], p_atts, vision_enabled=vision_enabled, blob_loader=_load_blob
                )
                p_content = _append_tail(p_content, str(prev.get("memory_tail") or ""))
                upstream_messages.append({"role": "user", "content": p_content})
            else:
                upstream_messages.append({"role": prev["role"], "content": prev["content"]})
        cur_content = format_attachment_prompt_content(
            content, linked_atts, vision_enabled=vision_enabled, blob_loader=_load_blob
        )
        cur_content = _append_tail(cur_content, memory_tail)
        upstream_messages.append({"role": "user", "content": cur_content})

        upstream_payload: Dict[str, Any] = {
            "model": str(body.get("model") or "megaslot"),
            "messages": apply_ephemeral_cache_controls(upstream_messages, max_breakpoints=4),
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": temperature,
            "reasoning_effort": effort_plan["reasoning_effort"],
            # Always preserve prior [THINK] blocks across effort switches (e.g. persist -> low),
            # Rewinds, and cross-session Forks so Engine Core v6 keeps 99%+ prefix cache hits!
            "preserve_thinking": True,
        }
        if chat.get("lora_adapter") is not None:
            upstream_payload["lora_adapter"] = str(chat["lora_adapter"])
        if temperature > 0.0:
            upstream_payload["top_p"] = 0.95
        if upstream_tools:
            upstream_payload["tools"] = upstream_tools
            upstream_payload["parallel_tool_calls"] = True
        if effort_plan["thinking_budget"] is not None:
            upstream_payload["thinking_budget"] = effort_plan["thinking_budget"]
        is_persist_turn = bool(effort_plan.get("persistent"))
        persist_tool_nudges_raw = body.get("persistent_tool_nudges")
        if persist_tool_nudges_raw is None:
            persist_tool_nudges_raw = os.environ.get("MEGASLOT_PERSIST_TOOL_NUDGES", "0")
        try:
            persist_tool_nudges = max(0, min(8, int(persist_tool_nudges_raw)))
        except (TypeError, ValueError):
            persist_tool_nudges = 0

        if effort_plan["persistent"]:
            upstream_payload["persistent"] = True
            upstream_payload["persistent_tool_nudges"] = persist_tool_nudges
        est_turn0_prompt_tokens = _estimate_tokens(json.dumps(upstream_messages, ensure_ascii=False))
        if is_persist_turn:
            # PERSIST v3: derive max_tokens from free context instead of a rigid 32K cap.
            upstream_payload["max_tokens"] = compute_round_max_tokens(
                eng_ctx_max_pre, est_turn0_prompt_tokens
            )
        elif effort_plan["effort_used"] == "max":
            upstream_payload["max_tokens"] = 32768

        persist_ctrl: Optional[PersistController] = (
            PersistController(
                task_type=classify_task_type(
                    content,
                    has_executable_tools=(include_compute_tools or include_table_tools),
                ),
                deadline_mono=persist_turn_deadline_mono,
            )
            if is_persist_turn
            else None
        )
        finish_now_ev: Optional[threading.Event] = (
            st.register_finish_now_event(chat_id) if is_persist_turn else None
        )

        turn_max_tool_calls, turn_tool_char_budget = resolve_tool_budget_for_effort(
            effort_plan["effort_used"],
            include_corpus=include_corpus_tools,
            ctx_max=eng_ctx_max_pre,
        )

        assistant_id = (
            str(orig_edit_asst["id"])
            if (is_edit_mode and orig_edit_asst is not None)
            else uuid.uuid4().hex
        )
        turn = ActiveTurnSession(
            chat_id=chat_id,
            assistant_message_id=assistant_id,
            effort_used=str(effort_plan["effort_used"]),
            finish_now_event=finish_now_ev,
        )

        def emit_sse(event: str, data: Dict[str, Any]) -> bool:
            turn.emit(event, data)
            return True

        emit_sse(
            "meta",
            {
                "chat_id": chat_id,
                "title": (updated_chat or chat)["title"],
                "user_message": user_msg,
                "assistant_message_id": assistant_id,
                "is_edit": is_edit_mode,
                "effort_used": effort_plan["effort_used"],
                "header_effort": effort_plan["header_effort"],
                "sent_reasoning_effort": effort_plan["reasoning_effort"],
                "effort_switch_header": effort_plan.get("effort_switch_header"),
                "persistent": effort_plan["persistent"],
                "thinking_budget": effort_plan["thinking_budget"],
                "cache_kept": effort_plan["cache_kept"],
                "max_runtime_s": max_runtime_s,
                "runtime_cap_grace_s": grace_s,
                "vision_enabled": vision_enabled,
                "web_mode": web_mode,
                "web_provider": st.mcp_hub.resolve_provider(web_mode) if include_web_tools else "off",
                "max_tool_calls": turn_max_tool_calls,
                "project_id": project_id,
                "injected_memory_ids": injected_memory_ids,
            },
        )

        def _is_client_alive() -> bool:
            return not turn.cancel_event.is_set()

        st.attach_turn_session(turn)

        def _run_turn_worker() -> None:
            self._execute_detached_turn(
                turn=turn,
                emit_sse=emit_sse,
                _is_client_alive=_is_client_alive,
                chat_id=chat_id,
                chat=chat,
                updated_chat=updated_chat,
                user_msg=user_msg,
                assistant_id=assistant_id,
                is_edit_mode=is_edit_mode,
                content=content,
                effort_plan=effort_plan,
                max_runtime_s=max_runtime_s,
                grace_s=grace_s,
                memory_tail=memory_tail,
                turn_user_taint=turn_user_taint,
                user_ctx_taint=user_ctx_taint,
                prev_ctx_taint=prev_ctx_taint,
                injected_mem_taint=injected_mem_taint,
                injected_memory_ids=injected_memory_ids,
                project_id=project_id,
                upstream_messages=upstream_messages,
                upstream_payload=upstream_payload,
                est_turn0_prompt_tokens=est_turn0_prompt_tokens,
                eng_ctx_max_pre=eng_ctx_max_pre,
                eng_pre_busy=eng_pre_busy,
                pre_turn_seq=pre_turn_seq,
                turn_started_at=turn_started_at,
                persist_ctrl=persist_ctrl,
                finish_now_ev=finish_now_ev,
                persist_turn_deadline_mono=persist_turn_deadline_mono,
                turn_max_tool_calls=turn_max_tool_calls,
                turn_tool_char_budget=turn_tool_char_budget,
                include_web_tools=include_web_tools,
                include_recall_tools=include_recall_tools,
                include_corpus_tools=include_corpus_tools,
                include_table_tools=include_table_tools,
                include_compute_tools=include_compute_tools,
                web_mode=web_mode,
                ctx_prefs=ctx_prefs,
                allowed_fetch_urls=allowed_fetch_urls,
                vision_enabled=vision_enabled,
                has_any_tools=has_any_tools,
                is_persist_turn=is_persist_turn,
                state_override=st,
                suppress_auto_memory=suppress_auto_mem,
                request_priority=req_priority,
                on_finished=on_finished,
            )

        threading.Thread(
            target=_run_turn_worker,
            name=f"megaslot-turn-{chat_id[:8]}",
            daemon=True,
        ).start()
        return turn

    def _execute_detached_turn(
        self,
        *,
        turn: ActiveTurnSession,
        emit_sse: Any,
        _is_client_alive: Any,
        chat_id: str,
        chat: Dict[str, Any],
        updated_chat: Optional[Dict[str, Any]],
        user_msg: Dict[str, Any],
        assistant_id: str,
        is_edit_mode: bool,
        content: str,
        effort_plan: Dict[str, Any],
        max_runtime_s: float,
        grace_s: float,
        memory_tail: str,
        turn_user_taint: int,
        user_ctx_taint: int,
        prev_ctx_taint: int,
        injected_mem_taint: int,
        injected_memory_ids: List[str],
        project_id: Optional[str],
        upstream_messages: List[Dict[str, Any]],
        upstream_payload: Dict[str, Any],
        est_turn0_prompt_tokens: int,
        eng_ctx_max_pre: int,
        eng_pre_busy: bool,
        pre_turn_seq: int,
        turn_started_at: float,
        persist_ctrl: Optional[PersistController],
        finish_now_ev: Optional[threading.Event],
        persist_turn_deadline_mono: Optional[float],
        turn_max_tool_calls: Optional[int],
        turn_tool_char_budget: int,
        include_web_tools: bool,
        include_recall_tools: bool,
        include_corpus_tools: bool,
        include_table_tools: bool,
        include_compute_tools: bool,
        web_mode: str,
        ctx_prefs: Dict[str, Any],
        allowed_fetch_urls: Any,
        vision_enabled: bool,
        has_any_tools: bool,
        is_persist_turn: bool,
        state_override: Optional[StudioState] = None,
        suppress_auto_memory: bool = False,
        request_priority: str = "",
        on_finished: Optional[Any] = None,
    ) -> None:
        st = state_override if state_override is not None else self._state()
        should_title = False

        reasoning_parts: List[str] = []
        content_parts: List[str] = []
        tool_records: List[Dict[str, Any]] = []
        seen_tool_calls: set[Tuple[str, str]] = set()
        total_tool_chars = 0
        tool_call_count = 0
        failed_tool_calls = 0
        consecutive_no_progress_rounds = 0
        max_failed_tool_calls = 12 if turn_max_tool_calls is not None else 24
        max_tool_taint = 0
        think_ms_accum = 0.0
        tool_ms_accum = 0.0
        total_think_tokens = 0
        total_answer_tokens = 0
        total_gen_tokens = 0
        total_gen_s = 0.0
        upstream_tps_weighted_num = 0.0
        upstream_tps_weighted_den = 0
        saved_msg: Optional[Dict[str, Any]] = None
        finish_reason = ""
        upstream_usage: Dict[str, Any] = {}
        error_msg = ""
        error_status = 0
        runtime_cap_fired = ""
        persist_deadline_hit = False
        persist_status = ""
        persist_incomplete_reason = ""
        persist_open_items: List[str] = []
        persist_timings_meta: Dict[str, Any] = {}
        persist_error_counts: Dict[Tuple[str, str], int] = {}
        persist_loop_restarts = 0
        last_prompt_tokens = est_turn0_prompt_tokens
        round_history_checkpoints: List[int] = [len(upstream_messages)]
        stream_start_t = turn_started_at
        cap_stop = threading.Event()
        cap_thread: Optional[threading.Thread] = None
        captured_seq_lock = threading.Lock()
        captured_turn_seq = 0
        round_min_seq = pre_turn_seq

        def _capture_turn_seq_from_snap(eng: Dict[str, Any]) -> int:
            nonlocal captured_turn_seq
            if not eng.get("online"):
                return 0
            seq_val = int(eng.get("seq") or eng.get("active_turn_seq") or eng.get("active_req_id") or 0)
            if seq_val <= 0:
                return 0
            client_val = str(eng.get("client") or "")
            if client_val and client_val != "megaslot-studio":
                return 0
            sess_val = str(eng.get("_internal_session_id") or eng.get("active_session_id") or "")
            with captured_seq_lock:
                if captured_turn_seq > 0:
                    return captured_turn_seq
                if sess_val:
                    # Strict session match when engine reports session_id/chat_id.
                    if sess_val == chat_id:
                        captured_turn_seq = seq_val
                        turn.set_active_engine_seq(captured_turn_seq)
                        return captured_turn_seq
                    return 0
                if seq_val > round_min_seq:
                    captured_turn_seq = seq_val
                    turn.set_active_engine_seq(captured_turn_seq)
                    return captured_turn_seq
                if not eng_pre_busy and round_min_seq == pre_turn_seq:
                    # Engine was idle before our turn (or static mock without busy/session_id).
                    captured_turn_seq = seq_val
                    turn.set_active_engine_seq(captured_turn_seq)
                    return captured_turn_seq
                return 0

        def _invoke_engine_ctl(action: str) -> None:
            nonlocal captured_turn_seq
            if cap_stop.is_set():
                return
            for attempt in range(2):
                with captured_seq_lock:
                    seq_val = captured_turn_seq
                if seq_val <= 0:
                    eng = st.get_engine_live(force_refresh=True, include_internal_session=True)
                    seq_val = _capture_turn_seq_from_snap(eng)
                if cap_stop.is_set() or seq_val <= 0:
                    return
                ctl_status, _, _ = st.engine_request_json(
                    "POST",
                    f"/api/active/{action}",
                    payload={"turn_seq": seq_val},
                    timeout=2.0,
                )
                # P1-1: If the engine moved to a newer turn_seq (HTTP 409), clear cache & re-resolve once!
                if ctl_status == 409 and attempt == 0:
                    with captured_seq_lock:
                        captured_turn_seq = 0
                    continue
                return

        if max_runtime_s > 0.0:
            def _runtime_cap_watcher() -> None:
                nonlocal runtime_cap_fired
                if cap_stop.wait(timeout=max_runtime_s):
                    return
                elapsed = round(time.monotonic() - stream_start_t, 2)
                runtime_cap_fired = "close-think"
                emit_sse(
                    "runtime_cap",
                    {
                        "phase": "close-think",
                        "elapsed_s": elapsed,
                        "max_runtime_s": max_runtime_s,
                        "grace_s": grace_s,
                        "message": "MAX RUN reached — forcing </THINK> to wrap up cleanly.",
                    },
                )
                _invoke_engine_ctl("close-think")
                if cap_stop.wait(timeout=grace_s):
                    return
                elapsed2 = round(time.monotonic() - stream_start_t, 2)
                runtime_cap_fired = "abort"
                emit_sse(
                    "runtime_cap",
                    {
                        "phase": "abort",
                        "elapsed_s": elapsed2,
                        "max_runtime_s": max_runtime_s,
                        "grace_s": grace_s,
                        "message": "Grace period expired — aborting active turn.",
                    },
                )
                _invoke_engine_ctl("abort")

            cap_thread = threading.Thread(target=_runtime_cap_watcher, daemon=True)
            cap_thread.start()

        conn: Optional[http.client.HTTPConnection] = None
        try:
            upstream_timeout = max(300.0, max_runtime_s + grace_s + 60.0) if max_runtime_s > 0.0 else 300.0
            max_rounds: Optional[int] = (
                (turn_max_tool_calls + 2) if turn_max_tool_calls is not None else None
            )
            # In 'none' effort mode (turn_max_tool_calls == 0), disable tool calls via tool_choice='none'
            # while keeping tool schemas intact for 99%+ KV prefix cache compatibility.
            force_final_answer = (turn_max_tool_calls == 0)
            synthesis_fallback_used = False
            pending_synthesis_fallback = False
            final_round_reasoning = ""
            final_round_content = ""
            _round = -1
            while (max_rounds is None or (_round + 1) < max_rounds) or pending_synthesis_fallback:
                # Finish-now / deadline / runtime-cap check before starting a new round.
                if finish_now_ev is not None and finish_now_ev.is_set():
                    if persist_ctrl is not None and persist_ctrl.incumbent is not None:
                        persist_ctrl.request_finish_now()
                        fin = persist_ctrl.finalize("finish_now")
                        persist_status = fin.status
                        persist_incomplete_reason = fin.reason
                        persist_open_items = list(fin.open_items)
                        finish_reason = "finish_now"
                    else:
                        runtime_cap_fired = runtime_cap_fired or "finish_now"
                    break
                if runtime_cap_fired or persist_deadline_hit:
                    if persist_ctrl is not None and persist_ctrl.incumbent is not None:
                        fin = persist_ctrl.finalize("deadline")
                        persist_status = fin.status
                        persist_incomplete_reason = fin.reason
                        persist_open_items = list(fin.open_items)
                    break
                if persist_turn_deadline_mono is not None and time.monotonic() >= persist_turn_deadline_mono:
                    runtime_cap_fired = runtime_cap_fired or "deadline"
                    if persist_ctrl is not None and persist_ctrl.incumbent is not None:
                        fin = persist_ctrl.finalize("deadline")
                        persist_status = fin.status
                        persist_incomplete_reason = fin.reason
                        persist_open_items = list(fin.open_items)
                    break
                _round += 1
                pending_synthesis_fallback = False
                # P1-1: Each round gets a fresh Engine turn_seq — reset captured_turn_seq per round!
                with captured_seq_lock:
                    if captured_turn_seq > round_min_seq:
                        round_min_seq = captured_turn_seq
                    captured_turn_seq = 0
                turn.set_active_engine_seq(0)
                if not _is_client_alive():
                    break
                round_tool_calls: Dict[int, Dict[str, str]] = {}
                round_seen_tc_keys: Set[Tuple[str, str]] = set()
                round_checked_tc_indices: Set[int] = set()
                round_dup_tc_count = 0
                round_tool_flood_guard = False
                round_reasoning_parts: List[str] = []
                round_leaked_reasoning_parts: List[str] = []
                round_content_parts: List[str] = []
                round_content_after_last_think: List[str] = []
                round_reasoning_start_idx = len(reasoning_parts)
                round_content_start_idx = len(content_parts)
                round_finish = ""
                round_loop_guard_fired = False
                round_loop_guard_at_chars = 0
                round_force_abort_for_synthesis = False
                round_content_loop_stopped = False
                round_content_loop_reason = ""
                round_content_loop_trim_idx = -1
                round_content_chars = 0
                next_content_loop_check_chars = 1600
                round_think_chars = 0
                next_loop_check_chars = 320
                round_think_start: Optional[float] = None
                round_think_end: Optional[float] = None
                round_think_done_sent = False
                round_gen_start: Optional[float] = None
                round_gen_end: Optional[float] = None
                round_usage: Dict[str, Any] = {}
                round_persistent_stop_reason = ""
                round_tps = 0.0
                round_splitter = _ThinkTagSplitter()

                def _close_round_think(end_t: float) -> None:
                    nonlocal round_think_start, round_think_end, round_think_done_sent, think_ms_accum
                    if round_think_start is not None and not round_think_done_sent:
                        think_ms_accum += max(0.0, (end_t - round_think_start) * 1000.0)
                        round_think_done_sent = True
                        round_think_start = None
                        round_think_end = None
                        t_tok_now = total_think_tokens + _estimate_tokens("".join(round_reasoning_parts))
                        emit_sse(
                            "think_done",
                            {"think_tokens": t_tok_now, "think_ms": round(think_ms_accum, 1)},
                        )

                def _on_think_piece(rc_s: str) -> bool:
                    nonlocal round_think_start, round_think_end, round_think_done_sent
                    nonlocal round_gen_start, round_gen_end
                    nonlocal round_loop_guard_fired, round_loop_guard_at_chars
                    nonlocal round_force_abort_for_synthesis, round_think_chars, next_loop_check_chars
                    now_t = time.monotonic()
                    if round_think_start is None:
                        round_think_start = now_t
                        round_think_done_sent = False
                        if reasoning_parts and not reasoning_parts[-1].endswith("\n"):
                            reasoning_parts.append("\n")
                            emit_sse("think_delta", {"delta": "\n"})
                    round_think_end = now_t
                    if round_gen_start is None:
                        round_gen_start = now_t
                    round_gen_end = now_t
                    round_reasoning_parts.append(rc_s)
                    reasoning_parts.append(rc_s)
                    round_content_after_last_think.clear()
                    if not emit_sse("think_delta", {"delta": rc_s}):
                        return False
                    # Live [THINK] loop guard: close </think> cleanly, and escalate to abort+synthesis if ignored.
                    round_think_chars += len(rc_s)
                    if not round_loop_guard_fired:
                        if round_think_chars >= next_loop_check_chars:
                            next_loop_check_chars = round_think_chars + 160
                            loop_reason = _detect_think_loop("".join(round_reasoning_parts))
                            if loop_reason:
                                round_loop_guard_fired = True
                                round_loop_guard_at_chars = round_think_chars
                                emit_sse(
                                    "status",
                                    {
                                        "phase": "loop_guard",
                                        "message": f"Thinking loop detected ({loop_reason}) — closing </think> cleanly.",
                                    },
                                )
                                threading.Thread(
                                    target=_invoke_engine_ctl,
                                    args=("close-think",),
                                    daemon=True,
                                ).start()
                    else:
                        escalate_chars = 1200 if round_leaked_reasoning_parts else 2800
                        short_preamble_only = len("".join(round_content_parts).strip()) < 350
                        if (
                            not round_force_abort_for_synthesis
                            and short_preamble_only
                            and not round_tool_calls
                            and (round_think_chars - round_loop_guard_at_chars) >= escalate_chars
                        ):
                            round_force_abort_for_synthesis = True
                            emit_sse(
                                "status",
                                {
                                    "phase": "loop_guard_abort",
                                    "message": "Thinking loop persisted after </think> — switching to clean synthesis pass.",
                                },
                            )
                            return False
                    return True

                def _on_content_piece(ct_s: str) -> bool:
                    nonlocal round_gen_start, round_gen_end
                    nonlocal round_content_chars, next_content_loop_check_chars
                    nonlocal round_content_loop_stopped, round_content_loop_reason, round_content_loop_trim_idx
                    now_t = time.monotonic()
                    if round_gen_start is None:
                        round_gen_start = now_t
                    round_gen_end = now_t
                    _close_round_think(now_t)
                    if not content_parts and not round_content_parts and round_splitter.stripped_stray_close:
                        ct_s = ct_s.lstrip(" \t\r\n")
                        round_splitter.stripped_stray_close = False
                        if not ct_s:
                            return True
                    if not round_content_parts and content_parts:
                        prev_tail = "".join(content_parts[-2:])
                        if prev_tail and not prev_tail.endswith("\n") and not ct_s.startswith("\n"):
                            sep = "\n\n"
                            content_parts.append(sep)
                            if not emit_sse("content_delta", {"delta": sep}):
                                return False
                    round_content_parts.append(ct_s)
                    round_content_after_last_think.append(ct_s)
                    content_parts.append(ct_s)
                    if not emit_sse("content_delta", {"delta": ct_s}):
                        return False
                    # Live delta.content Anti-Loop Guard (Guards B, C, D): runs across ALL effort modes!
                    round_content_chars += len(ct_s)
                    check_markup = bool(force_final_answer or upstream_payload.get("tool_choice") == "none")
                    if round_content_chars >= next_content_loop_check_chars or (
                        check_markup and "[TOOL_CALLS]" in ct_s
                    ):
                        next_content_loop_check_chars = round_content_chars + 240
                        hit = _detect_content_loop(
                            "".join(round_content_parts),
                            content,
                            check_tool_markup=check_markup,
                        )
                        if hit is not None:
                            round_content_loop_stopped = True
                            round_content_loop_reason, round_content_loop_trim_idx = hit
                            return False
                    return True
                upstream_payload["messages"] = apply_ephemeral_cache_controls(
                    upstream_messages, max_breakpoints=4
                )
                if has_any_tools:
                    # PERSIST v3 KV-Cache Contract: ALWAYS keep `tools` intact in upstream_payload
                    # even when setting `tool_choice="none"` so Engine renders the tool block
                    # byte-identically (99%+ prefix cache hit) and masks [TOOL_CALLS] via logits!
                    if force_final_answer or (max_rounds is not None and _round >= max_rounds - 1):
                        upstream_payload["tool_choice"] = "none"
                    else:
                        upstream_payload["tool_choice"] = "auto"
                if persist_ctrl is not None:
                    dl_budget = persist_ctrl.compute_deadline_budget(
                        time.monotonic(),
                        ctx_max=eng_ctx_max_pre,
                        prompt_tokens=last_prompt_tokens,
                    )
                    upstream_payload["max_tokens"] = dl_budget.max_tokens
                    if dl_budget.has_deadline:
                        upstream_payload["persistent_timeout_s"] = dl_budget.round_timeout_s
                elif persist_turn_deadline_mono is not None:
                    remaining_s = persist_turn_deadline_mono - time.monotonic()
                    upstream_payload["persistent_timeout_s"] = round(max(remaining_s, 0.001), 3)
                conn, base_path = _open_engine_connection(st.engine_url, timeout=upstream_timeout)
                req_bytes = json.dumps(upstream_payload, ensure_ascii=False).encode("utf-8")
                extra_req_hdrs: Dict[str, str] = {
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "Content-Length": str(len(req_bytes)),
                    "X-MegaSlot-Session": chat_id,
                }
                if effort_plan.get("effort_switch_header"):
                    extra_req_hdrs["X-MegaSlot-Effort-Switch"] = str(effort_plan["effort_switch_header"])
                if request_priority == "background":
                    extra_req_hdrs["X-MegaSlot-Priority"] = "background"
                req_headers = st.engine_headers(extra_req_hdrs)
                conn.request("POST", f"{base_path}/v1/chat/completions", body=req_bytes, headers=req_headers)
                turn.set_active_sock(getattr(conn, "sock", None))
                resp = conn.getresponse()

                if resp.status < 200 or resp.status >= 300:
                    err_body = resp.read().decode("utf-8", errors="replace")
                    error_status = resp.status
                    error_msg = f"Engine HTTP {resp.status}: {err_body[:400]}"
                    break

                buf = ""
                stream_done = False
                while not stream_done and _is_client_alive():
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(256)
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    buf = buf.replace("\r\n", "\n")
                    while "\n\n" in buf:
                        frame, buf = buf.split("\n\n", 1)
                        for line in frame.split("\n"):
                            if not line.startswith("data:"):
                                continue
                            raw_data = line[5:].strip()
                            if not raw_data:
                                continue
                            if raw_data == "[DONE]":
                                stream_done = True
                                break
                            try:
                                evt = json.loads(raw_data)
                            except json.JSONDecodeError:
                                continue
                            err_obj = evt.get("error")
                            if err_obj:
                                if isinstance(err_obj, dict):
                                    msg = str(err_obj.get("message") or err_obj)
                                    try:
                                        error_status = int(err_obj.get("status") or 502)
                                    except (TypeError, ValueError):
                                        error_status = 502
                                else:
                                    msg = str(err_obj)
                                    error_status = 502
                                error_msg = f"Engine error: {msg}"
                                stream_done = True
                                break
                            if isinstance(evt.get("usage"), dict):
                                round_usage = evt["usage"]
                                upstream_usage = round_usage
                            timings = evt.get("timings")
                            if isinstance(timings, dict):
                                dec_rate = timings.get("decode_tok_s") or timings.get("predicted_per_second")
                                pre_rate = timings.get("prefill_tok_s") or timings.get("prompt_per_second")
                                if dec_rate:
                                    round_tps = float(dec_rate)
                                if persist_ctrl is not None and (dec_rate or pre_rate):
                                    persist_ctrl.update_rates(
                                        decode_tok_s=float(dec_rate) if dec_rate else None,
                                        prefill_tok_s=float(pre_rate) if pre_rate else None,
                                    )
                                if timings.get("persistent_stop_reason"):
                                    round_persistent_stop_reason = str(timings["persistent_stop_reason"])
                                for tk_key in (
                                    "think_exit_score",
                                    "think_exit_triggered",
                                    "think_entropy_32",
                                    "draft_accept_rate",
                                    "think_brake_margin",
                                    "think_brake_ema_margin",
                                    "think_tokens",
                                    "decode_tok_s",
                                    "prefill_tok_s",
                                    "loop_stop_reason",
                                    "tool_flood_stopped",
                                    "prompt_echo_warn",
                                    "loop_active",
                                    "loop_shape",
                                    "loop_depth",
                                    "loop_halt_pct",
                                    "memcards_injected",
                                    "rag_100m_hits",
                                ):
                                    if tk_key in timings:
                                        persist_timings_meta[tk_key] = timings[tk_key]
                            choices = evt.get("choices")
                            if not isinstance(choices, list) or not choices:
                                continue
                            ch0 = choices[0] or {}
                            if ch0.get("finish_reason"):
                                round_finish = str(ch0["finish_reason"])
                                finish_reason = round_finish
                            delta = ch0.get("delta") or {}
                            if not isinstance(delta, dict):
                                continue

                            rc_piece = delta.get("reasoning_content")
                            if rc_piece:
                                if not _on_think_piece(str(rc_piece)):
                                    stream_done = True
                                    break

                            tc_deltas = delta.get("tool_calls")
                            if isinstance(tc_deltas, list):
                                now_tc = time.monotonic()
                                if round_gen_start is None:
                                    round_gen_start = now_tc
                                round_gen_end = now_tc
                                _close_round_think(now_tc)
                                for tc in tc_deltas:
                                    if not isinstance(tc, dict):
                                        continue
                                    t_idx = int(tc.get("index", 0))
                                    slot = round_tool_calls.setdefault(
                                        t_idx, {"id": "", "name": "", "arguments": ""}
                                    )
                                    if tc.get("id"):
                                        slot["id"] = str(tc["id"])
                                    fn = tc.get("function") or {}
                                    if isinstance(fn, dict):
                                        if fn.get("name"):
                                            slot["name"] += str(fn["name"])
                                        if fn.get("arguments"):
                                            slot["arguments"] += str(fn["arguments"])
                                    # Guard A: Live per-generation tool-call duplicate & flood detector!
                                    # Catches 180x duplicate [TOOL_CALLS] storms (seq=23) by call #3 (< 1s).
                                    s_name = slot["name"].strip()
                                    s_args = slot["arguments"].strip()
                                    if t_idx not in round_checked_tc_indices and s_name and s_args.endswith("}"):
                                        try:
                                            parsed_s = json.loads(s_args)
                                        except json.JSONDecodeError:
                                            parsed_s = None
                                        if isinstance(parsed_s, dict):
                                            round_checked_tc_indices.add(t_idx)
                                            ck = (s_name, json.dumps(parsed_s, sort_keys=True, ensure_ascii=False))
                                            if ck in round_seen_tc_keys:
                                                round_dup_tc_count += 1
                                            else:
                                                round_seen_tc_keys.add(ck)
                                    if round_dup_tc_count >= 3 or len(round_tool_calls) > 16:
                                        round_tool_flood_guard = True
                                        stream_done = True
                                        break
                                if stream_done:
                                    break

                            ct_piece = delta.get("content")
                            if ct_piece:
                                for kind, seg in round_splitter.feed(str(ct_piece)):
                                    if kind == "think":
                                        round_leaked_reasoning_parts.append(seg)
                                        if not _on_think_piece(seg):
                                            stream_done = True
                                            break
                                    elif kind == "think_close":
                                        _close_round_think(time.monotonic())
                                    elif kind == "content":
                                        if not _on_content_piece(seg):
                                            stream_done = True
                                            break
                                if stream_done:
                                    break
                        if stream_done:
                            break

                # Flush any trailing buffered bytes in the [THINK] tag splitter at end of round
                # (Trap #8: skip finalize flush when a loop/flood guard or engine error already halted the stream!).
                if error_msg:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    break
                if not round_content_loop_stopped and not round_tool_flood_guard:
                    for kind, seg in round_splitter.feed("", finalize=True):
                        if kind == "think":
                            round_leaked_reasoning_parts.append(seg)
                            _on_think_piece(seg)
                        elif kind == "think_close":
                            _close_round_think(time.monotonic())
                        elif kind == "content":
                            _on_content_piece(seg)

                round_end_t = time.monotonic()
                _close_round_think(round_think_end or round_end_t)

                # Trap #5: Close upstream socket immediately (cleanly cancels engine generation on
                # content_loop_stopped / tool_flood_guard WITHOUT injecting "[Stopped from MegaSlot console]").
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None

                # Guard B/C/D post-stream handling:
                # In PERSIST v3, loops NEVER end the turn — discard the looped round and restart
                # from the last clean checkpoint (1: new seed, 2: rewind 1 round, 3: compact+protocol).
                if round_content_loop_stopped and persist_ctrl is not None and not (
                    finish_now_ev is not None and finish_now_ev.is_set()
                ):
                    persist_loop_restarts += 1
                    dl_now_loop = persist_ctrl.compute_deadline_budget(
                        time.monotonic(), ctx_max=eng_ctx_max_pre, prompt_tokens=last_prompt_tokens
                    )
                    can_restart = (
                        not dl_now_loop.deadline_expired
                        and (dl_now_loop.has_deadline or persist_loop_restarts <= 12)
                    )
                    if can_restart:
                        content_parts[round_content_start_idx:] = []
                        reasoning_parts[round_reasoning_start_idx:] = []
                        emit_sse("content_replace", {"content": "".join(content_parts)})
                        esc = persist_ctrl.record_loop_event(
                            round_content_loop_reason or "content_loop", round_idx=_round
                        )
                        upstream_payload["seed"] = esc.seed
                        if esc.rewind_rounds > 0 and len(round_history_checkpoints) >= 2:
                            target_idx = round_history_checkpoints[-2]
                            if target_idx >= round_history_checkpoints[0]:
                                del upstream_messages[target_idx:]
                                round_history_checkpoints.pop()
                        if esc.needs_compaction and len(upstream_messages) > round_history_checkpoints[0]:
                            del upstream_messages[round_history_checkpoints[0] :]
                            round_history_checkpoints = [round_history_checkpoints[0]]
                            upstream_messages.append(
                                {
                                    "role": "user",
                                    "content": persist_ctrl.build_review_message(
                                        persist_ctrl.open_items
                                        or [f"Vorherige Runde verworfen ({esc.reason}); bitte sauber neu ansetzen."]
                                    )["content"],
                                }
                            )
                            round_history_checkpoints.append(len(upstream_messages))
                        emit_sse(
                            "status",
                            {
                                "phase": "persist_checkpoint_restart",
                                "level": esc.level,
                                "strategy": esc.strategy,
                                "seed": esc.seed,
                                "reason": esc.reason,
                                "message": (
                                    f"Loop detected ({esc.reason}) — checkpoint restart L{esc.level} "
                                    f"({esc.strategy}, seed={esc.seed})."
                                ),
                            },
                        )
                        continue

                # Non-persist (or deadline reached): cut ONLY this round's looped tail (Trap #2/#3/#4/#7/#9).
                if round_content_loop_stopped:
                    raw_round_ct = "".join(round_content_parts)
                    trimmed_round_ct = _trim_content_loop_slice(raw_round_ct, round_content_loop_trim_idx)
                    round_content_parts = [trimmed_round_ct] if trimmed_round_ct else []
                    round_content_after_last_think = [trimmed_round_ct] if trimmed_round_ct else []
                    content_parts[round_content_start_idx:] = (
                        [trimmed_round_ct] if trimmed_round_ct else []
                    )
                    finish_reason = "loop_guard"
                    round_finish = "loop_guard"
                    emit_sse("content_replace", {"content": "".join(content_parts)})
                    emit_sse(
                        "status",
                        {
                            "phase": "content_loop_guard",
                            "reason": round_content_loop_reason,
                            "message": f"Repetition loop detected ({round_content_loop_reason}) — stopped & trimmed cleanly.",
                        },
                    )

                # Accumulate per-round pure LLM tokens & decode duration (excluding tool network I/O!).
                if round_usage.get("prompt_tokens"):
                    last_prompt_tokens = int(round_usage["prompt_tokens"])
                r_comp_details = round_usage.get("completion_tokens_details") or {}
                r_rc_str = "".join(round_reasoning_parts)
                r_leaked_rc_str = "".join(round_leaked_reasoning_parts)
                r_ct_str = "".join(round_content_parts)
                eng_r_think = int(r_comp_details.get("reasoning_tokens") or 0)
                if eng_r_think > 0:
                    r_think_tok = eng_r_think + (_estimate_tokens(r_leaked_rc_str) if r_leaked_rc_str else 0)
                else:
                    r_think_tok = _estimate_tokens(r_rc_str) if r_rc_str else 0
                if round_usage.get("completion_tokens") is not None:
                    r_comp_total = int(round_usage["completion_tokens"])
                    r_ans_tok = max(0, r_comp_total - r_think_tok) if r_ct_str else 0
                else:
                    r_ans_tok = _estimate_tokens(r_ct_str) if r_ct_str else 0
                    r_comp_total = r_think_tok + r_ans_tok
                total_think_tokens += r_think_tok
                total_answer_tokens += r_ans_tok
                total_gen_tokens += max(r_comp_total, r_think_tok + r_ans_tok)
                if round_gen_start is not None:
                    total_gen_s += max(0.0, (round_gen_end or round_end_t) - round_gen_start)
                if round_tps > 0.0 and r_comp_total > 0:
                    upstream_tps_weighted_num += round_tps * r_comp_total
                    upstream_tps_weighted_den += r_comp_total

                if round_force_abort_for_synthesis:
                    _invoke_engine_ctl("abort")
                    if persist_ctrl is not None and not (finish_now_ev is not None and finish_now_ev.is_set()):
                        persist_loop_restarts += 1
                        dl_now_t = persist_ctrl.compute_deadline_budget(
                            time.monotonic(), ctx_max=eng_ctx_max_pre, prompt_tokens=last_prompt_tokens
                        )
                        if not dl_now_t.deadline_expired and (dl_now_t.has_deadline or persist_loop_restarts <= 12):
                            content_parts[round_content_start_idx:] = []
                            reasoning_parts[round_reasoning_start_idx:] = []
                            emit_sse("content_replace", {"content": "".join(content_parts)})
                            esc = persist_ctrl.record_loop_event("think_loop", round_idx=_round)
                            upstream_payload["seed"] = esc.seed
                            emit_sse(
                                "status",
                                {
                                    "phase": "persist_checkpoint_restart",
                                    "level": esc.level,
                                    "strategy": esc.strategy,
                                    "seed": esc.seed,
                                    "reason": esc.reason,
                                    "message": f"Think loop detected — checkpoint restart L{esc.level} ({esc.strategy}).",
                                },
                            )
                            continue

                if not _is_client_alive():
                    break

                # Trap #9: Never run synthesis_fallback after a content-loop stop (answer is already trimmed!).
                if round_content_loop_stopped:
                    final_round_reasoning = r_rc_str
                    final_round_content = r_ct_str
                    if persist_ctrl is not None and r_ct_str.strip():
                        persist_ctrl.record_turn0_answer(r_ct_str, r_rc_str, round_idx=_round)
                        persist_ctrl.reset_escalation()
                        dl_end = persist_ctrl.compute_deadline_budget(
                            time.monotonic(), ctx_max=eng_ctx_max_pre, prompt_tokens=last_prompt_tokens
                        )
                        emit_sse(
                            "persist_progress",
                            {
                                "incumbent_ready": True,
                                "elapsed_s": round(time.monotonic() - turn_started_at, 1),
                                "remaining_s": dl_end.remaining_s if dl_end.has_deadline else None,
                                "think_tokens": total_think_tokens,
                                "answer_tokens": total_answer_tokens,
                                "swap_count": persist_ctrl.swap_count,
                                "task_type": persist_ctrl.task_type,
                            },
                        )
                        if finish_now_ev is not None and finish_now_ev.is_set():
                            fin = persist_ctrl.finalize("finish_now")
                        elif persist_deadline_hit or (dl_end.has_deadline and dl_end.deadline_expired):
                            fin = persist_ctrl.finalize("deadline")
                        else:
                            fin = persist_ctrl.finalize("goal_met:direct")
                        persist_status = fin.status
                        persist_incomplete_reason = "" if fin.status == "completed" else fin.reason
                        persist_open_items = list(fin.open_items)
                    break

                if round_persistent_stop_reason == "deadline_exceeded":
                    # Engine hit the wall-clock deadline this round: finish this round's tool
                    # calls, then end the turn (no new rounds past the deadline).
                    persist_deadline_hit = True
                    runtime_cap_fired = runtime_cap_fired or "deadline_exceeded"

                # Execute accumulated tool calls if present and loop back to stream grounded answer!
                # Guard A (Self-Healing + Trap #6): deduplicate within-round identical calls and drop
                # incomplete/malformed JSON fragments after a tool-flood cutoff.
                ordered_calls_raw = [round_tool_calls[k] for k in sorted(round_tool_calls.keys())]
                ordered_calls: List[Dict[str, str]] = []
                dedup_in_round: Set[Tuple[str, str]] = set()
                for tc_raw in ordered_calls_raw:
                    t_nm = tc_raw["name"].strip()
                    t_ar = tc_raw["arguments"].strip() or "{}"
                    try:
                        p_ar = json.loads(t_ar)
                        valid_obj = isinstance(p_ar, dict)
                    except json.JSONDecodeError:
                        p_ar = None
                        valid_obj = False
                    if round_tool_flood_guard and (not t_nm or not valid_obj):
                        continue
                    if valid_obj and t_nm:
                        ck_r = (t_nm, json.dumps(p_ar, sort_keys=True, ensure_ascii=False))
                        if ck_r in dedup_in_round:
                            continue
                        dedup_in_round.add(ck_r)
                    ordered_calls.append(tc_raw)
                if round_tool_flood_guard:
                    emit_sse(
                        "status",
                        {
                            "phase": "tool_flood_guard",
                            "message": (
                                f"Duplicate tool-call storm stopped (deduped to {len(ordered_calls)} "
                                f"{'call' if len(ordered_calls) == 1 else 'calls'}) — continuing cleanly."
                            ),
                        },
                    )
                if not ordered_calls or not has_any_tools:
                    # 1-shot clean synthesis fallback when:
                    #   (a) [THINK] loop guard aborted,
                    #   (b) round stalled in leaked [THINK] after only a short preamble,
                    #   (c) [THINK] hit max_tokens with empty content, OR
                    #   (d) force_final_answer (tool_choice="none") hit thinking budget / EOS after
                    #       emitting only a short search-intent preamble (e.g. "Ich prüfe noch...").
                    after_last_think = "".join(round_content_after_last_think).strip()
                    stalled_in_leaked_think = (
                        not after_last_think
                        and len(r_ct_str.strip()) < 400
                        and (
                            round_loop_guard_fired
                            or (bool(r_leaked_rc_str.strip()) and bool(effort_plan.get("persistent")))
                        )
                    )
                    stalled_in_tool_preamble = (
                        bool(tool_records)
                        and (not r_ct_str.strip() or _is_unfinished_tool_preamble(r_ct_str))
                    )
                    if not synthesis_fallback_used and (
                        round_force_abort_for_synthesis
                        or stalled_in_leaked_think
                        or stalled_in_tool_preamble
                        or (
                            not r_ct_str.strip()
                            and round_finish == "length"
                            and (bool(tool_records) or bool(effort_plan.get("persistent")))
                        )
                    ):
                        synthesis_fallback_used = True
                        pending_synthesis_fallback = True
                        force_final_answer = True
                        upstream_payload.pop("persistent", None)
                        upstream_payload["reasoning_effort"] = "high"
                        upstream_payload["thinking_budget"] = 1024
                        upstream_payload["max_tokens"] = 8192
                        if stalled_in_tool_preamble and r_ct_str.strip():
                            # Replace ONLY this round's broken/repeated preamble (Trap #2: preserve prior rounds!).
                            dedup_preamble, _ = _dedup_repeated_preamble(r_ct_str)
                            content_parts[round_content_start_idx:] = []
                            emit_sse("content_replace", {"content": "".join(content_parts)})
                            upstream_messages.append({"role": "assistant", "content": dedup_preamble})
                            upstream_messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "No more searches are available. Using only the tool results already "
                                        "gathered above, write the complete final answer now (including any "
                                        "requested chart, table, or diagram) in the user's language. Clearly note "
                                        "any years or facts that were not found."
                                    ),
                                }
                            )
                        elif stalled_in_leaked_think and r_ct_str.strip():
                            content_parts[round_content_start_idx:] = []
                            emit_sse("content_replace", {"content": "".join(content_parts)})
                        emit_sse(
                            "status",
                            {
                                "phase": "synthesis_fallback",
                                "message": "Completing final answer from gathered results — running clean synthesis pass.",
                            },
                        )
                        continue
                    final_round_reasoning = r_rc_str
                    final_round_content = r_ct_str
                    if persist_ctrl is not None and r_ct_str.strip():
                        persist_ctrl.record_turn0_answer(r_ct_str, r_rc_str, round_idx=_round)
                        persist_ctrl.reset_escalation()
                        dl_end = persist_ctrl.compute_deadline_budget(
                            time.monotonic(), ctx_max=eng_ctx_max_pre, prompt_tokens=last_prompt_tokens
                        )
                        emit_sse(
                            "persist_progress",
                            {
                                "incumbent_ready": True,
                                "elapsed_s": round(time.monotonic() - turn_started_at, 1),
                                "remaining_s": dl_end.remaining_s if dl_end.has_deadline else None,
                                "think_tokens": total_think_tokens,
                                "answer_tokens": total_answer_tokens,
                                "swap_count": persist_ctrl.swap_count,
                                "task_type": persist_ctrl.task_type,
                            },
                        )
                        if finish_now_ev is not None and finish_now_ev.is_set():
                            fin = persist_ctrl.finalize("finish_now")
                        elif persist_deadline_hit or (dl_end.has_deadline and dl_end.deadline_expired):
                            fin = persist_ctrl.finalize("deadline")
                        else:
                            fin = persist_ctrl.finalize("goal_met:direct")
                        persist_status = fin.status
                        persist_incomplete_reason = "" if fin.status == "completed" else fin.reason
                        persist_open_items = list(fin.open_items)
                    break

                round_rc = "".join(round_reasoning_parts)
                round_ct = "".join(round_content_parts)
                assistant_tc_payload: List[Dict[str, Any]] = []
                tool_msg_payloads: List[Dict[str, Any]] = []

                # Phase 1: deterministically prepare calls, reserve budgets/dedup, and emit live tool_call events.
                prepared_calls: List[Dict[str, Any]] = []
                runnable_indices: List[int] = []
                for idx_c, tc in enumerate(ordered_calls):
                    tc_id = tc["id"] or f"call_{uuid.uuid4().hex[:10]}_{idx_c}"
                    tc_name = tc["name"].strip()
                    raw_args = tc["arguments"].strip() or "{}"
                    try:
                        parsed_args = json.loads(raw_args)
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                    canon_key = (tc_name, json.dumps(parsed_args, sort_keys=True, ensure_ascii=False))
                    # Phase 1 dispatch via central _TOOL_REGISTRY: unknown tool names are blocked
                    # immediately (NEVER taint=0, NEVER fall through to the web hub!).
                    pack = _TOOL_REGISTRY.get(tc_name)
                    is_unknown_tool = pack is None
                    is_recall_tool = tc_name in RECALL_TOOL_NAMES
                    is_corpus_tool = tc_name in CORPUS_TOOL_NAMES
                    is_table_tool = tc_name in TABLE_TOOL_NAMES
                    is_compute_tool = tc_name in COMPUTE_TOOL_NAMES
                    is_web_tool = pack == "web"
                    is_local_tool = is_recall_tool or is_corpus_tool or is_table_tool or is_compute_tool
                    eff_taint_now = max(prev_ctx_taint, turn_user_taint, injected_mem_taint, max_tool_taint)
                    if is_recall_tool:
                        prov = "local_recall"
                        prov_lbl = "Chat Recall" if tc_name == "chat_recall" else "Memory Recall"
                    elif is_corpus_tool:
                        prov = "local_corpus"
                        prov_lbl = "Doc Search" if tc_name == "doc_search" else "Doc Read"
                    elif is_table_tool:
                        prov = "local_table"
                        prov_lbl = "Table SQL"
                    elif is_compute_tool:
                        prov = "local_python"
                        prov_lbl = "Python Sandbox"
                    elif is_unknown_tool:
                        prov = "unknown"
                        prov_lbl = "Unknown Tool"
                    else:
                        prov = st.mcp_hub.resolve_provider(web_mode)
                        prov_lbl = "TinyFish (search)" if (prov == "tinyfish" and tc_name == "web_search") else (
                            "TinyFish (fetch_content)" if (prov == "tinyfish" and tc_name == "web_fetch") else (
                                "DuckDuckGo" if tc_name == "web_search" else "Web Fetch"
                            )
                        )
                    emit_sse(
                        "tool_call",
                        {
                            "id": tc_id,
                            "name": tc_name,
                            "arguments": parsed_args,
                            "provider": prov,
                            "provider_label": prov_lbl,
                        },
                    )

                    immediate_res: Optional[Dict[str, Any]] = None
                    if turn_max_tool_calls is not None and tool_call_count >= turn_max_tool_calls:
                        force_final_answer = True
                        immediate_res = {
                            "ok": False,
                            "provider": prov,
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": f"max_tool_calls_per_turn ({turn_max_tool_calls}) reached",
                            "content": json.dumps({
                                "error": "max_tool_calls_per_turn_reached",
                                "notice": "Tool budget reached. Provide your complete final answer now using the tool results already gathered above.",
                            }),
                            "urls": [],
                        }
                    elif (not is_persist_turn) and failed_tool_calls >= max_failed_tool_calls:
                        force_final_answer = True
                        immediate_res = {
                            "ok": False,
                            "provider": prov,
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": f"max_failed_tool_calls ({max_failed_tool_calls}) reached",
                            "content": json.dumps({
                                "error": "max_failed_tool_calls_reached",
                                "notice": "Too many failed tool calls. Provide your final answer now using the results gathered above.",
                            }),
                            "urls": [],
                        }
                    elif canon_key in seen_tool_calls:
                        immediate_res = {
                            "ok": False,
                            "provider": prov,
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": "duplicate_tool_call_blocked",
                            "content": json.dumps({"error": "duplicate_tool_call_blocked"}),
                            "urls": [],
                        }
                    elif (not is_persist_turn) and total_tool_chars >= turn_tool_char_budget:
                        force_final_answer = True
                        immediate_res = {
                            "ok": False,
                            "provider": prov,
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": "max_total_tool_chars_reached",
                            "content": json.dumps({
                                "error": "max_total_tool_chars_reached",
                                "notice": "Tool output budget reached. Provide your complete final answer now using the results above.",
                            }),
                            "urls": [],
                        }
                    elif is_unknown_tool:
                        immediate_res = {
                            "ok": False,
                            "provider": "unknown",
                            "provider_label": "Unknown Tool",
                            "tool": tc_name,
                            "error": "unknown_tool",
                            "content": json.dumps({"error": "unknown_tool", "tool": tc_name}),
                            "urls": [],
                            "taint": max(TAINT_ATTACHMENT, eff_taint_now),
                        }
                    elif is_recall_tool and not include_recall_tools:
                        immediate_res = {
                            "ok": False,
                            "provider": "local_recall",
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": "recall_disabled",
                            "content": '{"error": "recall_disabled"}',
                            "urls": [],
                            "taint": 0,
                        }
                    elif is_corpus_tool and not include_corpus_tools:
                        immediate_res = {
                            "ok": False,
                            "provider": "local_corpus",
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": "corpus_disabled",
                            "content": '{"error": "corpus_disabled"}',
                            "urls": [],
                            "taint": TAINT_ATTACHMENT,
                        }
                    elif is_table_tool and not include_table_tools:
                        immediate_res = {
                            "ok": False,
                            "provider": "local_table",
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": "table_disabled",
                            "content": '{"error": "table_disabled"}',
                            "urls": [],
                            "taint": TAINT_ATTACHMENT,
                        }
                    elif is_compute_tool and not include_compute_tools:
                        immediate_res = {
                            "ok": False,
                            "provider": "local_python",
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": "compute_disabled",
                            "content": '{"error": "compute_disabled"}',
                            "urls": [],
                            "taint": max(TAINT_ATTACHMENT, eff_taint_now),
                        }
                    elif is_web_tool and not include_web_tools:
                        immediate_res = {
                            "ok": False,
                            "provider": prov,
                            "provider_label": prov_lbl,
                            "tool": tc_name,
                            "error": "web_disabled",
                            "content": '{"error": "web_disabled"}',
                            "urls": [],
                            "taint": 0,
                        }
                    elif tc_name == "web_fetch" and eff_taint_now >= TAINT_ATTACHMENT:
                        # Provenance gate: in tainted chats web_fetch only allows URLs the user
                        # typed, URLs seen in prior tool results, or explicitly approved URLs!
                        raw_url = str(parsed_args.get("url") or "").strip()
                        norm_url = _normalize_provenance_url(raw_url)
                        fresh_approved = {
                            _normalize_provenance_url(u) for u in st.db.get_chat_approved_urls(chat_id)
                        }
                        if norm_url and (norm_url in allowed_fetch_urls or norm_url in fresh_approved):
                            seen_tool_calls.add(canon_key)
                            tool_call_count += 1
                            runnable_indices.append(idx_c)
                        else:
                            immediate_res = {
                                "ok": False,
                                "provider": prov,
                                "provider_label": prov_lbl,
                                "tool": tc_name,
                                "error": "url_requires_user_approval",
                                "requires_approval_url": raw_url,
                                "content": json.dumps(
                                    {
                                        "error": "url_requires_user_approval",
                                        "url": raw_url,
                                        "notice": "This chat contains external/attached data. Ask the user to click [ALLOW FETCH] before fetching unverified URLs.",
                                    },
                                    ensure_ascii=False,
                                ),
                                "urls": [],
                                "taint": eff_taint_now,
                            }
                    else:
                        seen_tool_calls.add(canon_key)
                        tool_call_count += 1
                        runnable_indices.append(idx_c)

                    prepared_calls.append(
                        {
                            "tc_id": tc_id,
                            "tc_name": tc_name,
                            "raw_args": raw_args,
                            "parsed_args": parsed_args,
                            "is_recall_tool": is_recall_tool,
                            "is_corpus_tool": is_corpus_tool,
                            "is_table_tool": is_table_tool,
                            "is_compute_tool": is_compute_tool,
                            "is_web_tool": is_web_tool,
                            "is_local_tool": is_local_tool,
                            "prov": prov,
                            "prov_lbl": prov_lbl,
                            "exec_res": immediate_res,
                            "was_blocked": immediate_res is not None,
                            "eff_taint_now": eff_taint_now,
                            "duration_ms": 0.0,
                        }
                    )

                # Phase 2: execute runnable tool calls concurrently (up to 4 workers), preserving deterministic order!
                # Block-7B D1/D2: corpus tools execute strictly here during Tool-Wait (0 MB/s GPU-PCIe, 0 CPU LLM worker).
                def _run_one_tool(item: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
                    t0_item = time.monotonic()
                    try:
                        if item["is_recall_tool"]:
                            if item["tc_name"] == "chat_recall":
                                r_out = execute_chat_recall(
                                    st.db,
                                    item["parsed_args"],
                                    chat_id=chat_id,
                                    project_id=project_id,
                                )
                            else:
                                r_out = execute_memory_recall(
                                    st.db,
                                    item["parsed_args"],
                                    project_id=project_id,
                                )
                        elif item["is_corpus_tool"]:
                            if item["tc_name"] == "doc_search":
                                r_out = execute_doc_search(
                                    st.db,
                                    item["parsed_args"],
                                    chat_id=chat_id,
                                    project_id=project_id,
                                )
                            else:
                                r_out = execute_doc_read_range(
                                    st.db,
                                    item["parsed_args"],
                                    chat_id=chat_id,
                                    project_id=project_id,
                                )
                        elif item["is_table_tool"]:
                            r_out = execute_table_query(st.db, item["parsed_args"], chat_id=chat_id)
                        elif item["is_compute_tool"]:
                            r_out = st.python_sandbox.execute(
                                st.db,
                                item["parsed_args"],
                                chat_id=chat_id,
                                message_id=assistant_id,
                                ctx_taint=int(item.get("eff_taint_now") or 0),
                            )
                        else:
                            r_out = st.mcp_hub.execute_tool(
                                item["tc_name"], item["parsed_args"], web_mode=web_mode
                            )
                    except Exception as exc_t:
                        r_out = {
                            "ok": False,
                            "provider": item["prov"],
                            "provider_label": item["prov_lbl"],
                            "tool": item["tc_name"],
                            "error": str(exc_t),
                            "content": json.dumps({"error": str(exc_t)}),
                            "urls": [],
                        }
                    dur_item = round(max(0.0, (time.monotonic() - t0_item) * 1000.0), 1)
                    return r_out, dur_item

                if runnable_indices:
                    t_batch_start = time.monotonic()
                    if len(runnable_indices) == 1:
                        i0 = runnable_indices[0]
                        r0, d0 = _run_one_tool(prepared_calls[i0])
                        prepared_calls[i0]["exec_res"] = r0
                        prepared_calls[i0]["duration_ms"] = d0
                    else:
                        max_w = min(4, len(runnable_indices))
                        with ThreadPoolExecutor(max_workers=max_w) as pool:
                            futs = {
                                i_run: pool.submit(_run_one_tool, prepared_calls[i_run])
                                for i_run in runnable_indices
                            }
                            for i_run in runnable_indices:
                                r_i, d_i = futs[i_run].result()
                                prepared_calls[i_run]["exec_res"] = r_i
                                prepared_calls[i_run]["duration_ms"] = d_i
                    batch_dur_ms = round(max(0.0, (time.monotonic() - t_batch_start) * 1000.0), 1)
                    tool_ms_accum += batch_dur_ms
                    # Do not charge failed tool calls against the successful tool-call budget;
                    # track failed_tool_calls separately so broken endpoints cannot loop indefinitely.
                    round_failed = sum(
                        1
                        for i_run in runnable_indices
                        if not (prepared_calls[i_run].get("exec_res") or {}).get("ok")
                    )
                    if round_failed > 0:
                        tool_call_count = max(0, tool_call_count - round_failed)
                        failed_tool_calls += round_failed
                    consecutive_no_progress_rounds = 0
                else:
                    consecutive_no_progress_rounds += 1
                    if (not is_persist_turn) and consecutive_no_progress_rounds >= 2:
                        force_final_answer = True

                # Phase 3: apply fair char budgets, taint tracking, SSE events & KV-exact payloads in exact index order.
                batch_n = max(1, len(prepared_calls))
                for idx_p, item in enumerate(prepared_calls):
                    tc_id = item["tc_id"]
                    tc_name = item["tc_name"]
                    raw_args = item["raw_args"]
                    parsed_args = item["parsed_args"]
                    is_recall_tool = item["is_recall_tool"]
                    is_corpus_tool = item["is_corpus_tool"]
                    is_table_tool = item["is_table_tool"]
                    is_compute_tool = item["is_compute_tool"]
                    is_web_tool = item["is_web_tool"]
                    is_local_tool = item["is_local_tool"]
                    was_blocked = bool(item.get("was_blocked"))
                    eff_taint_now = int(item.get("eff_taint_now") or 0)
                    prov = item["prov"]
                    prov_lbl = item["prov_lbl"]
                    exec_res = item["exec_res"] or {"ok": False, "content": "{}", "urls": []}
                    tool_dur_ms = float(item["duration_ms"] or 0.0)

                    res_text = str(exec_res.get("content") or "{}")
                    if is_persist_turn:
                        # PERSIST v3: 32 KB per-tool-result limit (NO 256K total cap, NO fail cap!).
                        # 3+ identical errors append a concise hint text instead of stopping the turn.
                        res_text = cap_tool_result_bytes(res_text, MAX_TOOL_RESULT_BYTES_PERSIST)
                        if not exec_res.get("ok"):
                            err_s = str(exec_res.get("error") or "tool_error").strip()[:160]
                            ek = (tc_name, err_s)
                            persist_error_counts[ek] = persist_error_counts.get(ek, 0) + 1
                            hint_txt = format_repeated_error_notice(tc_name, err_s, persist_error_counts[ek])
                            if hint_txt:
                                res_text = f"{res_text}\n{hint_txt}"
                        # Append timing field to the *new* tool result (append-only, never mutates prior turns).
                        rem_tool_s = (
                            max(0.0, persist_turn_deadline_mono - time.monotonic())
                            if persist_turn_deadline_mono is not None
                            else None
                        )
                        res_text = append_tool_time_field(
                            res_text,
                            elapsed_s=time.monotonic() - turn_started_at,
                            remaining_s=rem_tool_s,
                        )
                    else:
                        remaining_budget = max(0, turn_tool_char_budget - total_tool_chars)
                        remaining_slots = max(1, batch_n - idx_p)
                        # Fair per-call share prevents early calls in a parallel batch from starving later calls to 0 chars!
                        fair_cap = remaining_budget if remaining_slots == 1 else max(remaining_budget // remaining_slots, min(remaining_budget, 1200))
                        if len(res_text) > fair_cap:
                            if fair_cap <= 0:
                                res_text = json.dumps(
                                    {
                                        "truncated": True,
                                        "notice": "Tool output budget reached; answer using the results already returned.",
                                    }
                                )
                            else:
                                res_text = res_text[:fair_cap]
                    total_tool_chars += len(res_text)

                    if was_blocked:
                        # Blocked/unknown tools inherit exactly the taint Phase 1 assigned
                        # (unknown_tool carries max(TAINT_ATTACHMENT, eff_taint_now) — NEVER 0!).
                        t_from_tool = clamp_taint(exec_res.get("taint", 0))
                    elif is_recall_tool:
                        t_from_tool = clamp_taint(exec_res.get("taint", 0))
                    elif is_corpus_tool or is_table_tool:
                        t_from_tool = max(TAINT_ATTACHMENT, clamp_taint(exec_res.get("taint", TAINT_ATTACHMENT)))
                    elif is_compute_tool:
                        t_from_tool = max(
                            TAINT_ATTACHMENT, eff_taint_now, clamp_taint(exec_res.get("taint", TAINT_ATTACHMENT))
                        )
                    elif is_web_tool and exec_res.get("ok"):
                        t_from_tool = TAINT_WEB
                        # Anti-laundering: record SHA-256 of fetched web payloads as taint=4!
                        raw_web_text = str(exec_res.get("content") or "")
                        if raw_web_text:
                            st.db.record_blob_taint(
                                hashlib.sha256(raw_web_text.encode("utf-8")).hexdigest(),
                                TAINT_WEB,
                            )
                            try:
                                parsed_web = json.loads(raw_web_text)
                                if isinstance(parsed_web, dict) and parsed_web.get("text"):
                                    body_txt = str(parsed_web["text"])
                                    st.db.record_blob_taint(
                                        hashlib.sha256(body_txt.encode("utf-8")).hexdigest(),
                                        TAINT_WEB,
                                    )
                            except json.JSONDecodeError:
                                pass
                        # Live provenance learning: URLs returned by successful web tools become
                        # fetchable for the rest of this turn (search -> fetch result URLs)!
                        for u_live in exec_res.get("urls") or []:
                            if isinstance(u_live, str):
                                nu_live = _normalize_provenance_url(u_live)
                                if nu_live:
                                    allowed_fetch_urls.add(nu_live)
                    else:
                        t_from_tool = 0
                    max_tool_taint = max(max_tool_taint, t_from_tool)

                    raw_imgs = exec_res.get("images") if isinstance(exec_res.get("images"), list) else []
                    reg_imgs = (
                        st.db.register_chat_images(chat_id, assistant_id, raw_imgs, max_per_call=8)
                        if (raw_imgs and exec_res.get("ok"))
                        else []
                    )
                    rec = {
                        "id": tc_id,
                        "name": tc_name,
                        "arguments": parsed_args,
                        "arguments_raw": raw_args,
                        "round_idx": _round,
                        "round_reasoning_content": round_rc,
                        "round_content": round_ct,
                        "provider": exec_res.get("provider", prov),
                        "provider_label": exec_res.get("provider_label", prov_lbl),
                        "ok": bool(exec_res.get("ok")),
                        "content": res_text,
                        "urls": exec_res.get("urls") or [],
                        "images": reg_imgs,
                        "count": len(exec_res.get("results") or []) if isinstance(exec_res.get("results"), list) else exec_res.get("count", 0),
                        "error": exec_res.get("error", ""),
                        "taint": t_from_tool,
                        "duration_ms": tool_dur_ms,
                        "can_save_memcard": bool(is_web_tool and exec_res.get("ok") and res_text.strip()),
                    }
                    if exec_res.get("requires_approval_url"):
                        rec["requires_approval_url"] = str(exec_res["requires_approval_url"])
                    gen_files = exec_res.get("generated_files")
                    if isinstance(gen_files, list) and gen_files:
                        rec["generated_files"] = [
                            {
                                "id": str(g.get("id") or ""),
                                "filename": str(g.get("filename") or ""),
                                "kind": str(g.get("kind") or ""),
                                "size_bytes": int(g.get("size_bytes") or 0),
                                "url": str(g.get("url") or ""),
                            }
                            for g in gen_files
                            if isinstance(g, dict)
                        ]
                    tool_records.append(rec)
                    emit_sse("tool_result", rec)

                    # Stage M2/M3 hook on successful web tool results (taint=4 -> proposed only, NEVER auto-promoted!).
                    if is_web_tool and exec_res.get("ok") and project_id and not suppress_auto_memory:
                        auto_mems = _auto_distill_tool_result(
                            st.db,
                            project_id=project_id,
                            chat_id=chat_id,
                            message_id=assistant_id,
                            tool_name=tc_name,
                            exec_res=exec_res,
                        )
                        for am in auto_mems:
                            if am.get("status") == "active":
                                emit_sse("memory_saved", {"memory": am, "auto": True})

                    assistant_tc_payload.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": tc_name, "arguments": raw_args},
                        }
                    )
                    tool_msg_payloads.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tc_name,
                            "content": res_text,
                        }
                    )

                hit_call_cap = (
                    turn_max_tool_calls is not None and tool_call_count >= turn_max_tool_calls
                )
                hit_char_cap = (not is_persist_turn) and (total_tool_chars >= turn_tool_char_budget)
                hit_fail_cap = (not is_persist_turn) and (failed_tool_calls >= max_failed_tool_calls)
                if hit_call_cap or hit_char_cap or hit_fail_cap:
                    force_final_answer = True
                    if tool_msg_payloads:
                        studio_notice = (
                            "\n\n[STUDIO NOTICE: Tool budget for this turn is now reached; further tool calls are disabled. "
                            "Write your complete, grounded final answer now — including any requested chart, table, or diagram — "
                            "using the results gathered above. Do NOT announce further searches.]"
                        )
                        tool_msg_payloads[-1]["content"] = (
                            str(tool_msg_payloads[-1].get("content") or "") + studio_notice
                        )
                        # Mirror STUDIO NOTICE into tool_records[-1] so next-turn replay stays KV-exact!
                        if tool_records:
                            tool_records[-1]["content"] = (
                                str(tool_records[-1].get("content") or "") + studio_notice
                            )
                asst_round_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": round_ct,
                    "tool_calls": assistant_tc_payload,
                }
                if round_rc:
                    asst_round_msg["reasoning_content"] = round_rc
                upstream_messages.append(asst_round_msg)
                upstream_messages.extend(tool_msg_payloads)
                round_history_checkpoints.append(len(upstream_messages))
                if is_persist_turn and persist_ctrl is not None:
                    # Emit live persist progress (elapsed/remaining/tokens) after every tool round.
                    dl_p = persist_ctrl.compute_deadline_budget(
                        time.monotonic(), ctx_max=eng_ctx_max_pre, prompt_tokens=last_prompt_tokens
                    )
                    emit_sse(
                        "persist_progress",
                        {
                            "incumbent_ready": persist_ctrl.incumbent is not None,
                            "round": _round + 1,
                            "elapsed_s": round(time.monotonic() - turn_started_at, 1),
                            "remaining_s": dl_p.remaining_s if dl_p.has_deadline else None,
                            "think_tokens": total_think_tokens,
                            "answer_tokens": total_answer_tokens,
                            "tool_calls": tool_call_count,
                            "swap_count": persist_ctrl.swap_count,
                        },
                    )
                    # PERSIST v3: replace 256K/fail caps with context compaction at >= 75% of ctx_max!
                    est_ctx_now = _estimate_tokens(json.dumps(upstream_messages, ensure_ascii=False))
                    if should_compact_context(est_ctx_now, eng_ctx_max_pre) and len(round_history_checkpoints) >= 4:
                        base_idx = round_history_checkpoints[0]
                        keep_from = round_history_checkpoints[-3]
                        if keep_from > base_idx:
                            dropped_count = keep_from - base_idx
                            tail_msgs = upstream_messages[keep_from:]
                            del upstream_messages[base_idx:]
                            upstream_messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"[PERSIST Compaction: {dropped_count} frühere Tool-Nachrichten "
                                        f"komprimiert bei >=75% Kontext ({est_ctx_now} tok). "
                                        f"Bisherige Tool-Aufrufe: {tool_call_count}.]"
                                    ),
                                }
                            )
                            upstream_messages.extend(tail_msgs)
                            round_history_checkpoints = [base_idx, len(upstream_messages)]
                            emit_sse(
                                "status",
                                {
                                    "phase": "persist_compaction",
                                    "dropped_messages": dropped_count,
                                    "est_ctx_tokens": est_ctx_now,
                                    "message": f"PERSIST context compacted at 75% ({dropped_count} earlier messages folded).",
                                },
                            )
                if round_finish != "tool_calls" and not ordered_calls:
                    break
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            if turn.cancel_event.is_set():
                finish_reason = finish_reason or "stopped"
                runtime_cap_fired = runtime_cap_fired or "stopped"
            else:
                error_status = error_status or 502
                error_msg = error_msg or f"Engine connection error: {exc}"
        except Exception as exc:
            if turn.cancel_event.is_set():
                finish_reason = finish_reason or "stopped"
                runtime_cap_fired = runtime_cap_fired or "stopped"
            else:
                error_status = error_status or 500
                error_msg = error_msg or str(exc)
        finally:
            turn.set_active_sock(None)
            cap_stop.set()
            if finish_now_ev is not None:
                st.unregister_finish_now_event(chat_id, finish_now_ev)
            if cap_thread is not None:
                cap_thread.join(timeout=1.5)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if turn.cancel_event.is_set() and not finish_reason:
                finish_reason = "stopped"
                runtime_cap_fired = runtime_cap_fired or "stopped"

            full_reasoning = "".join(reasoning_parts)
            full_content = "".join(content_parts)
            if not tool_records:
                full_content = _LEADING_VERIFIED_RE.sub("", full_content)
            else:
                # P1-2: Store exact final-round text on last tool record so multi-round replay
                # never duplicates earlier rounds due to inter-round "\n"/"\n\n" separators!
                tool_records[-1]["turn_final_reasoning"] = final_round_reasoning
                tool_records[-1]["turn_final_content"] = final_round_content
            now_end = time.monotonic()

            think_ms = round(max(0.0, think_ms_accum), 1)
            tool_ms = round(max(0.0, tool_ms_accum), 1)
            total_ms = round(max(0.0, (now_end - turn_started_at) * 1000.0), 1)

            prompt_details = upstream_usage.get("prompt_tokens_details") or {}
            prompt_tokens = int(upstream_usage.get("prompt_tokens") or 0)
            cached_tokens = int(
                prompt_details.get("cached_tokens")
                or upstream_usage.get("cached_tokens")
                or upstream_usage.get("prefix_hit")
                or 0
            )
            think_tokens = total_think_tokens if total_think_tokens > 0 else _estimate_tokens(full_reasoning)
            answer_tokens = total_answer_tokens if (total_answer_tokens > 0 or not full_content) else _estimate_tokens(full_content)

            if upstream_tps_weighted_den > 0:
                decode_tps = round(upstream_tps_weighted_num / upstream_tps_weighted_den, 1)
            elif total_gen_tokens > 0 and total_gen_s > 0.0:
                decode_tps = round(total_gen_tokens / max(0.05, total_gen_s), 1)
            else:
                decode_tps = 0.0

            # Finalize PERSIST status BEFORE persisting to SQLite so status & open items survive reloads!
            if persist_ctrl is not None and not persist_status and not error_msg:
                if finish_now_ev is not None and finish_now_ev.is_set():
                    fin_f = persist_ctrl.finalize("finish_now")
                elif persist_deadline_hit or runtime_cap_fired:
                    fin_f = persist_ctrl.finalize("deadline")
                else:
                    fin_f = persist_ctrl.finalize("goal_met:direct")
                persist_status = fin_f.status
                persist_incomplete_reason = "" if fin_f.status == "completed" else fin_f.reason
                persist_open_items = list(fin_f.open_items)

            # Always persist assistant output verbatim even on abort/partial stream.
            assistant_taint = max(TAINT_ASSISTANT, max_tool_taint)
            assistant_ctx_taint = max(prev_ctx_taint, turn_user_taint, injected_mem_taint, assistant_taint)
            saved_user_after_edit: Optional[Dict[str, Any]] = None
            saved_version_meta: Optional[Dict[str, Any]] = None
            if full_reasoning or full_content or tool_records or not error_msg:
                if is_edit_mode:
                    saved_user_after_edit, saved_msg, saved_version_meta = st.db.commit_edited_turn_version(
                        chat_id=chat_id,
                        user_message_id=str(user_msg["id"]),
                        user_content=content,
                        user_effort=effort_plan["effort_used"],
                        user_memory_tail=memory_tail,
                        user_taint=turn_user_taint,
                        user_ctx_taint=user_ctx_taint,
                        assistant_content=full_content,
                        assistant_reasoning=full_reasoning,
                        assistant_tool_calls_json=json.dumps(tool_records, ensure_ascii=False) if tool_records else "",
                        assistant_effort=effort_plan["effort_used"],
                        think_tokens=think_tokens,
                        answer_tokens=answer_tokens,
                        think_ms=think_ms,
                        tool_ms=tool_ms,
                        total_ms=total_ms,
                        decode_tps=decode_tps,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        assistant_taint=assistant_taint,
                        assistant_ctx_taint=assistant_ctx_taint,
                        fallback_assistant_id=assistant_id,
                        persist_status=persist_status,
                        persist_open_items=persist_open_items,
                        assistant_temperature=upstream_payload.get("temperature"),
                        assistant_lora_adapter=chat.get("lora_adapter"),
                        assistant_turn_status=("cancelled" if turn.cancel_event.is_set() else ("error" if error_msg else (persist_status or "completed"))),
                    )
                    saved_msg["tool_records"] = tool_records
                else:
                    saved_msg = st.db.add_message(
                        chat_id=chat_id,
                        role="assistant",
                        content=full_content,
                        reasoning_content=full_reasoning,
                        tool_calls_json=json.dumps(tool_records, ensure_ascii=False) if tool_records else "",
                        parent_id=user_msg["id"],
                        effort_used=effort_plan["effort_used"],
                        think_tokens=think_tokens,
                        answer_tokens=answer_tokens,
                        think_ms=think_ms,
                        tool_ms=tool_ms,
                        total_ms=total_ms,
                        decode_tps=decode_tps,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        message_id=assistant_id,
                        taint=assistant_taint,
                        ctx_taint=assistant_ctx_taint,
                        persist_status=persist_status,
                        persist_open_items=persist_open_items,
                        temperature=upstream_payload.get("temperature"),
                        lora_adapter=chat.get("lora_adapter"),
                        turn_status=("cancelled" if turn.cancel_event.is_set() else ("error" if error_msg else (persist_status or "completed"))),
                    )
                    saved_msg["tool_records"] = tool_records

        # Stage M2/M3: auto-save explicit short user project directives ONLY when source taint <= 1 AND effective ctx_taint <= 1!
        eff_prev_ctx_taint = max(prev_ctx_taint, injected_mem_taint)
        if (
            project_id
            and not suppress_auto_memory
            and not tool_records
            and not error_msg
            and looks_like_user_directive(content)
            and turn_user_taint <= 1
            and eff_prev_ctx_taint <= 1
        ):
            auto_u, cls_u = _classify_and_store_memory(
                st.db,
                content=content,
                title="",
                origin="user_explicit",
                project_id=project_id,
                source_chat_id=chat_id,
                source_message_id=user_msg["id"],
                tainted_by_web=False,
                source_taint=turn_user_taint,
                ctx_taint=eff_prev_ctx_taint,
            )
            if auto_u is not None and cls_u.get("status") in ("active", "conflict_review"):
                emit_sse("memory_saved", {"memory": auto_u, "auto": True})

        # Stage M3: schedule background zero-loss compaction when estimated context crosses threshold.
        if (
            not error_msg
            and include_recall_tools
            and ctx_prefs.get("auto_compaction", True)
        ):
            est_ctx = prompt_tokens if prompt_tokens > 0 else _estimate_tokens(
                json.dumps(upstream_messages, ensure_ascii=False) + full_reasoning + full_content
            )
            with st._live_cache_lock:
                eng_ctx_max = int(st._cached_ctx_max or 0)
            if st.compaction_manager.should_auto_compact(est_ctx, engine_ctx_max=eng_ctx_max):
                st.compaction_manager.schedule_async(chat_id)

        artifacts_created_count = 0
        if not error_msg and saved_msg is not None and saved_msg.get("id"):
            try:
                created_arts = scan_message_artifacts(st.db, chat_id, str(saved_msg["id"]))
                artifacts_created_count = len(created_arts)
            except Exception:
                artifacts_created_count = 0

        try:
            if error_msg:
                err_payload: Dict[str, Any] = {
                    "message": error_msg,
                    "error": error_msg,
                    "status": error_status,
                    "saved_message": saved_msg,
                }
                if saved_user_after_edit is not None:
                    err_payload["user_message"] = saved_user_after_edit
                if saved_version_meta is not None:
                    err_payload["version_meta"] = saved_version_meta
                emit_sse("error", err_payload)
            else:
                final_chat = st.db.get_chat(chat_id, include_messages=False)
                done_payload: Dict[str, Any] = {
                    "message": saved_msg,
                    "chat": final_chat,
                    "finish_reason": finish_reason or (runtime_cap_fired or "stop"),
                    "runtime_cap": runtime_cap_fired or None,
                    "stopped": bool(turn.cancel_event.is_set()),
                    "usage": upstream_usage,
                    "cache_hit_pct": (
                        max(0, min(100, round(100 * cached_tokens / prompt_tokens)))
                        if prompt_tokens > 0
                        else None
                    ),
                }
                if artifacts_created_count > 0:
                    done_payload["artifacts_created"] = artifacts_created_count
                if persist_ctrl is not None:
                    done_payload["persist_status"] = persist_status
                    done_payload["incomplete_reason"] = persist_incomplete_reason or None
                    done_payload["persist_open_items"] = persist_open_items
                    done_payload["persist_swap_count"] = persist_ctrl.swap_count
                if persist_timings_meta:
                    done_payload["persist_timings"] = persist_timings_meta
                if injected_memory_ids:
                    done_payload["memcards_injected"] = len(injected_memory_ids)
                if saved_user_after_edit is not None:
                    done_payload["user_message"] = saved_user_after_edit
                if saved_version_meta is not None:
                    done_payload["version_meta"] = saved_version_meta
                emit_sse("done", done_payload)
            # Auto-pack full 20-message solid LZMA2 pages past hot tail after streaming finishes (0 ms TTFT impact!).
            if not error_msg:
                try:
                    st.db.maybe_archive_old_messages(chat_id)
                except Exception:
                    pass
            should_title = bool(not error_msg and not turn.cancel_event.is_set() and full_content.strip())
        finally:
            st.finish_turn_session(turn)
        if on_finished is not None:
            try:
                approval_urls = [
                    str(r.get("requires_approval_url"))
                    for r in tool_records
                    if isinstance(r, dict) and r.get("requires_approval_url")
                ]
                on_finished(
                    {
                        "status": "error" if error_msg else (finish_reason or "stop"),
                        "error": error_msg,
                        "error_status": error_status,
                        "persist_status": persist_status,
                        "open_items": list(persist_open_items),
                        "message_id": str(saved_msg["id"]) if (saved_msg and saved_msg.get("id")) else "",
                        "requires_approval_urls": approval_urls,
                        "cancelled": bool(turn.cancel_event.is_set()),
                        "artifacts_created": artifacts_created_count,
                    }
                )
            except Exception:
                pass
        if should_title:
            try:
                st.titler.schedule(chat_id)
            except Exception:
                pass
            try:
                if st.get_autocomplete_mode() == "hybrid":
                    st.next_suggester.schedule(chat_id)
            except Exception:
                pass


def _classify_and_store_memory(
    db: StudioDB,
    *,
    content: str,
    title: str = "",
    origin: str = "user_explicit",
    project_id: Optional[str] = None,
    final_url: str = "",
    entity_key: str = "",
    source_chat_id: Optional[str] = None,
    source_message_id: Optional[str] = None,
    tainted_by_web: bool = False,
    source_taint: Optional[int] = None,
    ctx_taint: int = 0,
    explicit_user_action: bool = False,
    evidence_quote: str = "",
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    norm_content = normalize_candidate_text(content)
    norm_title = normalize_candidate_text(title)
    if not norm_content:
        raise ValueError("Memory content cannot be empty")
    existing_active = db.list_memories(project_id=project_id, status="active")
    # Compute candidate entity key before lookup so Tier B corroboration matches reliably.
    probe = classify_memory_candidate(
        content=norm_content,
        title=norm_title,
        origin=origin,
        project_id=project_id,
        final_url=final_url,
        entity_key=entity_key,
        tainted_by_web=tainted_by_web,
        source_taint=source_taint,
        ctx_taint=ctx_taint,
        explicit_user_action=explicit_user_action,
        existing_active_cards=existing_active,
    )
    if not probe.get("allowed"):
        return None, probe

    cands = db.list_memory_candidates(project_id=project_id, topic_key=probe["entity_key"])
    cls_res = classify_memory_candidate(
        content=norm_content,
        title=norm_title,
        origin=origin,
        project_id=project_id,
        final_url=final_url,
        entity_key=entity_key,
        tainted_by_web=tainted_by_web,
        source_taint=source_taint,
        ctx_taint=ctx_taint,
        explicit_user_action=explicit_user_action,
        corroborating_candidates=cands,
        existing_active_cards=existing_active,
    )
    if not cls_res.get("allowed"):
        return None, cls_res

    if cls_res.get("record_tier_b_candidate") and cls_res.get("source_domain"):
        db.record_memory_candidate(
            project_id=project_id,
            topic_key=cls_res["entity_key"],
            root_domain=cls_res["source_domain"],
            source_url=cls_res["source_url"],
            title=cls_res["title"],
            content=cls_res["content"],
            simhash=cls_res["simhash"],
            source_message_id=source_message_id,
        )

    mem = db.create_memory(
        project_id=project_id,
        bank=cls_res["bank"],
        entity_key=cls_res["entity_key"],
        title=cls_res["title"],
        content=cls_res["content"],
        source_url=cls_res["source_url"],
        source_domain=cls_res["source_domain"],
        source_chat_id=source_chat_id,
        source_message_id=source_message_id,
        origin=origin,
        tier=cls_res["tier"],
        status=cls_res["status"],
        badge=cls_res["badge"],
        instruct=cls_res["instruct"],
        probation=cls_res["probation"],
        pinned=cls_res["pinned"],
        ttl_days=cls_res["ttl_days"],
        expires_at=cls_res["expires_at"],
        simhash=cls_res["simhash"],
        corroborating_domains=cls_res["corroborating_domains"],
        conflicts_with_id=cls_res["conflicts_with_id"],
        reason=cls_res["reason"],
        taint=cls_res.get("taint", 0),
        evidence_quote=evidence_quote or norm_content[:240],
    )
    return mem, cls_res


def _auto_distill_tool_result(
    db: StudioDB,
    *,
    project_id: str,
    chat_id: str,
    message_id: str,
    tool_name: str,
    exec_res: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Stage M3-guarded web tool candidate recorder (taint=4 -> proposed only, never auto-active)."""
    saved: List[Dict[str, Any]] = []
    urls = exec_res.get("urls") or []
    if not urls:
        return saved
    if tool_name == "web_fetch":
        raw_content = str(exec_res.get("content") or "")
        title = ""
        text = raw_content
        try:
            obj = json.loads(raw_content)
            if isinstance(obj, dict):
                text = str(obj.get("text") or obj.get("content") or raw_content)
                title = str(obj.get("title") or "")
        except json.JSONDecodeError:
            pass
        snippet = normalize_candidate_text(text)[:600]
        if snippet:
            mem, _cls_res = _classify_and_store_memory(
                db,
                content=snippet,
                title=title,
                origin="web_fetch",
                project_id=project_id,
                final_url=str(urls[0]),
                source_chat_id=chat_id,
                source_message_id=message_id,
                source_taint=TAINT_WEB,
                ctx_taint=TAINT_WEB,
                explicit_user_action=False,
            )
            if mem is not None:
                saved.append(mem)
        return saved

    results = exec_res.get("results") or []
    if isinstance(results, list):
        for r in results[:3]:
            if not isinstance(r, dict):
                continue
            r_url = str(r.get("url") or "").strip()
            r_title = str(r.get("title") or "").strip()
            r_snip = str(r.get("snippet") or "").strip()
            if not r_url or not r_snip:
                continue
            mem, _cls_res = _classify_and_store_memory(
                db,
                content=r_snip,
                title=r_title,
                origin="web_search",
                project_id=project_id,
                final_url=r_url,
                source_chat_id=chat_id,
                source_message_id=message_id,
                source_taint=TAINT_WEB,
                ctx_taint=TAINT_WEB,
                explicit_user_action=False,
            )
            if mem is not None:
                saved.append(mem)
    return saved


def create_server(
    host: str = "127.0.0.1",
    port: int = 4482,
    engine_url: str = "http://127.0.0.1:4481",
    db_path: str | os.PathLike[str] = "~/.megaslot/studio.db",
    archive_dir: Optional[str | os.PathLike[str]] = None,
    compression_profile: str = DEFAULT_COMPRESSION_PROFILE,
    hot_tail_messages: int = DEFAULT_HOT_TAIL_MESSAGES,
    storage_config_path: Optional[Path] = None,
    api_key: str = "",
    telemetry_path: Optional[Path] = None,
    vision_passthrough: bool = False,
    mcp_hub: Optional[McpHub] = None,
    image_fetcher: Optional[Any] = None,
    compaction_enabled: bool = True,
    compaction_manager: Optional[CompactionManager] = None,
    titler: Optional[ChatTitler] = None,
    prompt_suggester: Optional[LocalPromptSuggester] = None,
    next_suggester: Optional[NextPromptSuggester] = None,
    python_sandbox: Optional[WindowsAppContainerSandbox] = None,
    enable_compute_by_default: bool = False,
) -> StudioServer:
    db = StudioDB(
        db_path,
        archive_dir=archive_dir,
        compression_profile=compression_profile,
        hot_tail_messages=hot_tail_messages,
    )
    state = StudioState(
        db=db,
        engine_url=engine_url,
        api_key=api_key,
        telemetry_path=telemetry_path,
        vision_passthrough=vision_passthrough,
        mcp_hub=mcp_hub,
        image_fetcher=image_fetcher,
        compaction_enabled=compaction_enabled,
        compaction_manager=compaction_manager,
        titler=titler,
        prompt_suggester=prompt_suggester,
        next_suggester=next_suggester,
        storage_config_path=storage_config_path,
        python_sandbox=python_sandbox,
        enable_compute_by_default=enable_compute_by_default,
    )
    return StudioServer((host, port), state)


def build_arg_parser() -> argparse.ArgumentParser:
    cfg = load_storage_config()
    env_port_raw = os.environ.get("MEGASLOT_STUDIO_PORT", "4482")
    try:
        default_port = int(env_port_raw)
    except ValueError:
        default_port = 4482
    default_engine = os.environ.get("MEGASLOT_ENGINE_URL", "http://127.0.0.1:4481")
    default_db = os.environ.get("MEGASLOT_STUDIO_DB") or str(cfg.get("db_path") or (Path.home() / ".megaslot" / "studio.db"))
    default_arc = os.environ.get("MEGASLOT_STUDIO_ARCHIVE_DIR") or str(cfg.get("archive_dir") or (Path.home() / ".megaslot" / "archives"))
    default_key = os.environ.get("MEGASLOT_API_KEY") or os.environ.get("NEFON_API_KEY") or ""
    default_tel = str(default_gpu_telemetry_path())

    p = argparse.ArgumentParser(description="MegaSlot Studio Chat server (zero-dependency stdlib)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=default_port, help="Bind port (env MEGASLOT_STUDIO_PORT, default: 4482)")
    p.add_argument("--engine-url", default=default_engine, help="megaslot-serve base URL (env MEGASLOT_ENGINE_URL)")
    p.add_argument("--db-path", default=default_db, help="SQLite DB path (env MEGASLOT_STUDIO_DB)")
    p.add_argument("--archive-dir", default=default_arc, help="Per-chat compressed archive directory (env MEGASLOT_STUDIO_ARCHIVE_DIR)")
    p.add_argument("--api-key", default=default_key, help="Server-side API key (env MEGASLOT_API_KEY / NEFON_API_KEY)")
    p.add_argument(
        "--gpu-telemetry-file",
        default=default_tel,
        help="Windows GPU telemetry JSON path (default: %%TEMP%%\\megaslot_gpu_telemetry.json)",
    )
    p.add_argument(
        "--no-gpu-bridge",
        action="store_true",
        help="Do not auto-spawn scripts/win_gpu_telemetry_bridge.py on Windows",
    )
    p.add_argument(
        "--vision-passthrough",
        action="store_true",
        help="Send OpenAI image_url multimodal arrays to engine for attached images",
    )
    p.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable Stage M4 Web-Search & MCP Hub completely (no outbound calls)",
    )
    p.add_argument(
        "--no-compaction",
        action="store_true",
        help="Disable Stage M3 zero-loss context compaction and recall tools",
    )
    p.add_argument(
        "--no-compute-default",
        action="store_true",
        help="Do not enable the run_python compute pack by default on new chats (live default: enabled after sandbox verification)",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.port < 0 or args.port > 65535:
        print(f"[megaslot-studio] Invalid port: {args.port}", file=sys.stderr)
        return 2
    telemetry_path = Path(args.gpu_telemetry_file) if args.gpu_telemetry_file else None
    bridge = GpuBridgeManager(
        telemetry_path=telemetry_path or default_gpu_telemetry_path(),
        enabled=(not args.no_gpu_bridge),
    )
    if bridge.maybe_start():
        print(
            f"[megaslot-studio] Auto-started GPU telemetry bridge -> {bridge.telemetry_path} "
            f"(interval {bridge.interval_s:.1f}s)",
            flush=True,
        )
    cfg = load_storage_config()
    server = create_server(
        host=args.host,
        port=args.port,
        engine_url=args.engine_url,
        db_path=args.db_path,
        archive_dir=args.archive_dir,
        compression_profile=str(cfg.get("compression_profile") or DEFAULT_COMPRESSION_PROFILE),
        hot_tail_messages=int(cfg.get("hot_tail_messages") or DEFAULT_HOT_TAIL_MESSAGES),
        api_key=args.api_key,
        telemetry_path=telemetry_path,
        vision_passthrough=bool(args.vision_passthrough),
        mcp_hub=McpHub(enabled=(not args.no_mcp)),
        compaction_enabled=(not args.no_compaction),
        enable_compute_by_default=(not args.no_compute_default),
    )
    bound_host, bound_port = server.server_address[:2]
    print(
        f"[megaslot-studio] v{__version__} listening on http://{bound_host}:{bound_port} "
        f"(engine: {server.studio_state.engine_url}, db: {server.studio_state.db.db_path}, "
        f"archives: {server.studio_state.db.archive_store.archive_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[megaslot-studio] Shutting down...", flush=True)
    finally:
        server.server_close()
        server.studio_state.db.close()
        bridge.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
