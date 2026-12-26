"""6-Step Asynchronous APEC Zero-Loss Context Compaction Engine (Stage M3).

Pure Python 3 standard library — zero external deps, zero VRAM.
Guarantees:
  - Lossless append-only messages table is never modified or deleted.
  - Pure-CPU APEC op verifier (< 5 ms target): schema, verbatim quote match,
    literal grounding of numbers/paths/SHAs/identifiers, constraint DROP guard.
  - Strict 5-level taint inheritance (ctx_taint never drops on compaction).
  - Never summarizes a summary: LLM only inspects newly frozen raw span
    (prev_cut_seq..cut_seq] alongside structured existing items.
  - Atomic Step-6 CAS swap with automatic rebase when new rounds arrive.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import ssl
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from studio.db import CompactionBusyError, StudioDB
from studio.memory_bank import clamp_taint, redact_secrets

APEC_OPS = ("ADD", "SUPERSEDE", "DROP")
APEC_KINDS = ("goal", "constraint", "decision", "fact", "artifact", "open_task")

DEFAULT_TAIL_ROUNDS = 4
DEFAULT_MAX_STATE_CHARS = 12_000
DEFAULT_COMPACT_TRIGGER_RATIO = 0.65
DEFAULT_COMPACT_TRIGGER_TOKENS = 24_000
MAX_REJECT_RATIO = 0.20

_WS_RE = re.compile(r"\s+")
_NUM_CHECK_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)*\b|\b\d{2,}\b")
_PATH_CHECK_RE = re.compile(
    r"(?:[A-Za-z]:\\|/|(?:\.{1,2}/))[\w.\-/\\]+\.[A-Za-z0-9]{1,8}"
    r"|\b[\w\-]+(?:/[\w\-]+)+\.[A-Za-z0-9]{1,8}\b"
    r"|\b[\w\-]+\.(?:py|cpp|hpp|cu|cuh|c|h|js|mjs|ts|tsx|json|yaml|yml|toml|md|sql|ps1|sh|db|txt|cfg|ini|html|css|onnx|gguf|xml|csv|log)\b",
    re.I,
)
_SHA_CHECK_RE = re.compile(r"(?<![A-Za-z0-9])(?:0x[0-9a-fA-F]{7,64}|[0-9a-fA-F]{7,64})(?![A-Za-z0-9])")
_FLAG_IDENT_RE = re.compile(
    r"(?<![\w])--[A-Za-z0-9][A-Za-z0-9_\-]*"
    r"|\b[A-Z][A-Z0-9_]{3,}\b"
    r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b"
)

_KIND_PRIORITY: Dict[str, int] = {
    "constraint": 0,
    "goal": 1,
    "decision": 2,
    "open_task": 3,
    "artifact": 4,
    "fact": 5,
}


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", str(text or "").strip())


def _turn_evidence_text(turn: Dict[str, Any]) -> str:
    parts = [str(turn.get("content") or "")]
    raw_tc = turn.get("tool_calls_json") or ""
    if raw_tc:
        try:
            recs = json.loads(raw_tc) if isinstance(raw_tc, str) else raw_tc
            if isinstance(recs, list):
                for r in recs:
                    if isinstance(r, dict) and r.get("content"):
                        parts.append(str(r["content"]))
        except (json.JSONDecodeError, TypeError):
            pass
    return "\n".join(parts)


def verify_apec_ops(
    raw_ops: Any,
    *,
    turns_by_seq: Dict[int, Dict[str, Any]],
    existing_items: Dict[str, Dict[str, Any]],
    cut_seq: int,
) -> Dict[str, Any]:
    """Pure-CPU verifier for APEC operations (target < 5 ms)."""
    t0 = time.perf_counter()
    if not isinstance(raw_ops, list):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {
            "accepted": [],
            "rejected": [{"index": -1, "reason": "ops_not_a_list"}],
            "total": 1,
            "reject_ratio": 1.0,
            "retryable": True,
            "elapsed_ms": round(elapsed, 3),
        }

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    norm_cache: Dict[int, Tuple[str, str]] = {}

    def _get_norm(seq: int) -> Tuple[str, str]:
        cached = norm_cache.get(seq)
        if cached is not None:
            return cached
        raw_ev = _turn_evidence_text(turns_by_seq[seq])
        n_ws = _norm_ws(raw_ev)
        n_path = n_ws.replace("\\", "/")
        pair = (n_ws, n_path)
        norm_cache[seq] = pair
        return pair

    for idx, op_obj in enumerate(raw_ops):
        if not isinstance(op_obj, dict):
            rejected.append({"index": idx, "reason": "op_not_object"})
            continue

        op_type = str(op_obj.get("op") or "").strip().upper()
        if op_type not in APEC_OPS:
            rejected.append({"index": idx, "reason": f"invalid_op:{op_type}"})
            continue

        src_seq = op_obj.get("src_seq")
        if isinstance(src_seq, bool) or not isinstance(src_seq, int):
            rejected.append({"index": idx, "reason": "invalid_src_seq"})
            continue
        if src_seq > cut_seq or src_seq not in turns_by_seq:
            rejected.append({"index": idx, "reason": f"src_seq_out_of_range:{src_seq}"})
            continue

        quote = op_obj.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            rejected.append({"index": idx, "reason": "missing_quote"})
            continue

        turn = turns_by_seq[src_seq]
        turn_taint = max(clamp_taint(turn.get("taint", 0)), clamp_taint(turn.get("ctx_taint", 0)))
        norm_turn, norm_turn_path = _get_norm(src_seq)
        norm_quote = _norm_ws(quote)
        if norm_quote not in norm_turn:
            rejected.append({"index": idx, "reason": "quote_not_found_verbatim"})
            continue

        item_id = str(op_obj.get("item_id") or "").strip()

        if op_type == "DROP":
            if not item_id or item_id not in existing_items:
                rejected.append({"index": idx, "reason": f"drop_unknown_item:{item_id}"})
                continue
            reason = str(op_obj.get("reason") or "").strip()
            if not reason:
                rejected.append({"index": idx, "reason": "drop_missing_reason"})
                continue
            target_item = existing_items[item_id]
            if (target_item.get("kind") == "constraint" or target_item.get("pinned")) and turn_taint != 0:
                rejected.append({"index": idx, "reason": "constraint_drop_requires_user_typed_quote"})
                continue
            accepted.append(
                {
                    "op": "DROP",
                    "item_id": item_id,
                    "kind": str(target_item.get("kind") or ""),
                    "text": "",
                    "src_seq": src_seq,
                    "quote": norm_quote,
                    "reason": reason,
                    "taint": max(turn_taint, clamp_taint(target_item.get("taint", 0))),
                }
            )
            continue

        # ADD or SUPERSEDE
        text = op_obj.get("text")
        if not isinstance(text, str) or not text.strip():
            rejected.append({"index": idx, "reason": "missing_text"})
            continue
        clean_text = text.strip()

        if op_type == "SUPERSEDE":
            if not item_id or item_id not in existing_items:
                rejected.append({"index": idx, "reason": f"supersede_unknown_item:{item_id}"})
                continue
            base_item = existing_items[item_id]
            if (base_item.get("kind") == "constraint" or base_item.get("pinned")) and turn_taint != 0:
                rejected.append({"index": idx, "reason": "constraint_supersede_requires_user_typed_quote"})
                continue
            kind = str(op_obj.get("kind") or base_item.get("kind") or "").strip().lower()
            if base_item.get("kind") == "constraint" and kind != "constraint" and turn_taint != 0:
                kind = str(base_item["kind"])
            inherited_taint = max(turn_taint, clamp_taint(base_item.get("taint", 0)))
        else:
            kind = str(op_obj.get("kind") or "").strip().lower()
            inherited_taint = turn_taint

        if kind not in APEC_KINDS:
            rejected.append({"index": idx, "reason": f"invalid_kind:{kind}"})
            continue

        # Verify every number (>=2 digits or decimal), path, hex SHA (>=7), flag, and code identifier exists in cited turn.
        missing_token: Optional[str] = None
        for m in _NUM_CHECK_RE.finditer(clean_text):
            tok = m.group(0)
            if tok not in norm_turn:
                missing_token = f"number:{tok}"
                break
        if missing_token is None:
            for m in _PATH_CHECK_RE.finditer(clean_text):
                tok = m.group(0).replace("\\", "/")
                if tok not in norm_turn_path and tok.lower() not in norm_turn_path.lower():
                    missing_token = f"path:{tok}"
                    break
        if missing_token is None:
            for m in _SHA_CHECK_RE.finditer(clean_text):
                tok = m.group(0)
                if tok.lower().startswith("0x") or any(ch.isdigit() for ch in tok):
                    if tok.lower() not in norm_turn.lower():
                        missing_token = f"sha:{tok}"
                        break
        if missing_token is None:
            for m in _FLAG_IDENT_RE.finditer(clean_text):
                tok = m.group(0)
                if tok not in norm_turn:
                    missing_token = f"symbol:{tok}"
                    break

        if missing_token is not None:
            rejected.append({"index": idx, "reason": f"ungrounded_{missing_token}"})
            continue

        accepted.append(
            {
                "op": op_type,
                "item_id": item_id,
                "kind": kind,
                "text": redact_secrets(clean_text),
                "src_seq": src_seq,
                "quote": redact_secrets(norm_quote),
                "pinned": bool(op_obj.get("pinned", False)) if op_type == "ADD" else bool(existing_items[item_id].get("pinned", False)),
                "taint": inherited_taint,
            }
        )

    total = len(raw_ops)
    reject_ratio = (len(rejected) / float(total)) if total > 0 else 0.0
    elapsed = (time.perf_counter() - t0) * 1000.0
    return {
        "accepted": accepted,
        "rejected": rejected,
        "total": total,
        "reject_ratio": reject_ratio,
        "retryable": reject_ratio > MAX_REJECT_RATIO,
        "elapsed_ms": round(elapsed, 3),
    }


def _format_item_line(item: Dict[str, Any]) -> str:
    pin = " [PIN]" if item.get("pinned") else ""
    return (
        f"- [{item['id']}] ({item['kind']}{pin}, seq={item['src_seq']}, taint={item['taint']}): "
        f"{item['text']}"
    )


def render_epoch_prefix(
    active_items: Sequence[Dict[str, Any]],
    overflow_count: int,
    ctx_taint: int,
) -> Tuple[str, str]:
    """Deterministically render an epoch's compacted state prefix and return (text, sha256)."""
    header = (
        f"[Compacted State: {len(active_items)} items active, "
        f"{int(overflow_count)} older items available via chat_recall | ctx_taint={clamp_taint(ctx_taint)}]"
    )
    lines = [header] + [_format_item_line(it) for it in active_items]
    rendered = "\n".join(lines)
    prefix_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    return rendered, prefix_sha


def fold_apec_ops(
    existing_items: Dict[str, Dict[str, Any]],
    accepted_ops: Sequence[Dict[str, Any]],
    cut_seq: int,
    *,
    max_state_chars: int = DEFAULT_MAX_STATE_CHARS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, List[Dict[str, Any]]]:
    """Fold accepted APEC ops onto prior state; returns (active_items, overflow_items, overflow_count, recorded_ops)."""
    state: Dict[str, Dict[str, Any]] = {
        k: dict(v) for k, v in existing_items.items() if isinstance(v, dict)
    }
    recorded_ops: List[Dict[str, Any]] = []
    for ord_idx, op in enumerate(accepted_ops):
        op_type = op["op"]
        if op_type == "ADD":
            iid = str(op.get("item_id") or "").strip()
            if not iid or iid in state:
                iid = f"it_{cut_seq}_{ord_idx}"
                while iid in state:
                    iid += "x"
            rec_op = dict(op)
            rec_op["item_id"] = iid
            recorded_ops.append(rec_op)
            state[iid] = {
                "id": iid,
                "kind": op["kind"],
                "text": redact_secrets(op["text"]),
                "src_seq": int(op["src_seq"]),
                "quote": redact_secrets(op["quote"]),
                "taint": clamp_taint(op["taint"]),
                "pinned": bool(op.get("pinned", False)),
                "updated_seq": int(op["src_seq"]),
            }
        elif op_type == "SUPERSEDE":
            iid = op["item_id"]
            if iid not in state:
                continue
            old = state[iid]
            recorded_ops.append(dict(op))
            state[iid] = {
                "id": iid,
                "kind": op["kind"],
                "text": redact_secrets(op["text"]),
                "src_seq": int(op["src_seq"]),
                "quote": redact_secrets(op["quote"]),
                "taint": max(clamp_taint(old.get("taint", 0)), clamp_taint(op["taint"])),
                "pinned": bool(old.get("pinned", False)),
                "updated_seq": int(op["src_seq"]),
            }
        elif op_type == "DROP":
            iid = op["item_id"]
            if iid not in state:
                continue
            recorded_ops.append(dict(op))
            state.pop(iid, None)

    ordered = sorted(
        state.values(),
        key=lambda it: (
            0 if it.get("pinned") else 1,
            _KIND_PRIORITY.get(str(it.get("kind")), 9),
            -int(it.get("updated_seq") or it.get("src_seq") or 0),
            str(it.get("id") or ""),
        ),
    )

    active: List[Dict[str, Any]] = []
    overflow: List[Dict[str, Any]] = []
    used_chars = 128  # Reserve space for header line.
    budget = max(256, int(max_state_chars))
    for it in ordered:
        line_len = len(_format_item_line(it)) + 1
        if used_chars + line_len <= budget:
            active.append(it)
            used_chars += line_len
        else:
            overflow.append(it)
    return active, overflow, len(overflow), recorded_ops


def group_complete_rounds(messages: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group messages into complete (user, ...assistant) rounds."""
    rounds: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            if cur:
                rounds.append(cur)
                cur = []
            cur.append(m)
        else:
            cur.append(m)
    if cur:
        rounds.append(cur)
    return rounds


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    s = (raw_text or "").strip()
    # Strip any leaked pre-[/THINK] / pre-</think> reasoning prose cleanly.
    for tag in ("[/THINK]", "</think>"):
        idx = s.rfind(tag)
        if idx >= 0:
            s = s[idx + len(tag) :].strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Scan for valid JSON dict objects (prefer the last dict containing "ops").
    decoder = json.JSONDecoder()
    best_with_ops: Optional[Dict[str, Any]] = None
    best_any: Optional[Dict[str, Any]] = None
    pos = 0
    while True:
        brace = s.find("{", pos)
        if brace < 0:
            break
        try:
            cand, end_idx = decoder.raw_decode(s, brace)
            if isinstance(cand, dict):
                best_any = cand
                if isinstance(cand.get("ops"), list):
                    best_with_ops = cand
            pos = max(brace + 1, end_idx)
        except json.JSONDecodeError:
            pos = brace + 1
    if best_with_ops is not None:
        return best_with_ops
    if best_any is not None:
        return best_any
    raise ValueError("Compaction LLM did not return a valid JSON object")


def _default_http_caller(
    engine_url: str,
    api_key: str,
    method: str,
    path: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 120.0,
) -> Tuple[int, Optional[Dict[str, Any]], str]:
    parsed = urllib.parse.urlsplit(engine_url.rstrip("/"))
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    conn: Optional[http.client.HTTPConnection] = None
    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Content-Length": str(len(body_bytes)),
            "X-MegaSlot-Client": "megaslot-studio-compactor",
        }
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        if headers:
            hdrs.update(headers)
        conn.request(method, f"{base_path}{path}", body=body_bytes, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            obj = None
        return resp.status, obj if isinstance(obj, dict) else None, raw
    except Exception as exc:
        return 0, None, str(exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _effort_switch_for_header(effort: str) -> str:
    return "cap" if (effort or "").strip().lower() == "none" else "append"


def _build_compaction_messages(
    existing_items: Dict[str, Dict[str, Any]],
    new_span: Sequence[Dict[str, Any]],
    *,
    retry_feedback: str = "",
) -> List[Dict[str, Any]]:
    sys_msg = (
        "You are a zero-loss structured state compactor. Output STRICT JSON only matching:\n"
        '{"ops": [{"op": "ADD", "kind": "constraint|decision|fact|artifact|goal|open_task", "src_seq": 1, "text": "...", "quote": "..."}]}\n'
        "Allowed ops: ADD, SUPERSEDE (also include \"item_id\"), DROP (also include \"item_id\" and \"reason\").\n"
        "Allowed kinds: goal, constraint, decision, fact, artifact, open_task.\n"
        "Rules:\n"
        "- Every op MUST cite an existing integer src_seq from the provided turns and an exact verbatim quote substring from that turn.\n"
        "- Copy every number, file path, hex SHA, CLI flag, and symbol verbatim into text.\n"
        "- Items not mentioned carry over unchanged.\n"
        "- DROP on a constraint or pinned item requires a user-typed (taint=0) quote.\n"
        "- Never invent facts, never drop constraints without user confirmation, never emit prose outside JSON."
    )
    existing_list = [
        {
            "item_id": it["id"],
            "kind": it["kind"],
            "text": it["text"],
            "src_seq": it["src_seq"],
            "taint": it["taint"],
            "pinned": bool(it.get("pinned", False)),
        }
        for it in existing_items.values()
    ]
    turn_blocks = []
    for m in new_span:
        raw_ct = str(m.get("content") or "")
        # Neutralize raw Mistral [THINK]/[/THINK] special-token strings inside prompt blocks
        # so the tokenizer never interprets historical text as live control tokens.
        safe_ct = raw_ct.replace("[/THINK]", " ").replace("[THINK]", " ").strip()
        turn_blocks.append(
            f"[seq={m['seq']}] (role={m['role']}, taint={clamp_taint(m.get('taint', 0))})\n{safe_ct}"
        )
    user_parts = [
        "EXISTING STRUCTURED ITEMS (carry over unless SUPERSEDE or DROP):",
        json.dumps(existing_list, ensure_ascii=False, indent=2),
        "",
        "NEWLY FROZEN TURNS (only cite src_seq from these turns):",
        "\n\n".join(turn_blocks),
    ]
    if retry_feedback:
        user_parts.extend(["", f"RETRY NOTE: previous output had invalid ops: {retry_feedback}"])
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


class CompactionManager:
    """Orchestrates the 6-step asynchronous APEC zero-loss compaction pipeline."""

    def __init__(
        self,
        db: StudioDB,
        engine_url: str,
        api_key: str = "",
        *,
        tail_rounds: int = DEFAULT_TAIL_ROUNDS,
        max_state_chars: int = DEFAULT_MAX_STATE_CHARS,
        trigger_ratio: float = DEFAULT_COMPACT_TRIGGER_RATIO,
        trigger_tokens: int = DEFAULT_COMPACT_TRIGGER_TOKENS,
        retry_backoff_s: float = 0.05,
        max_retries: int = 3,
        max_rebase_attempts: int = 5,
        enabled: bool = True,
        mcp_enabled: bool = True,
        is_chat_busy_fn: Optional[Callable[[str], bool]] = None,
        http_caller: Optional[Callable[..., Tuple[int, Optional[Dict[str, Any]], str]]] = None,
    ) -> None:
        self.db = db
        self.engine_url = engine_url.rstrip("/")
        self.api_key = (api_key or "").strip()
        self.tail_rounds = max(1, int(tail_rounds))
        self.max_state_chars = max(256, int(max_state_chars))
        self.trigger_ratio = float(trigger_ratio)
        self.trigger_tokens = max(512, int(trigger_tokens))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.max_retries = max(1, int(max_retries))
        self.max_rebase_attempts = max(1, int(max_rebase_attempts))
        self.enabled = bool(enabled)
        self.mcp_enabled = bool(mcp_enabled)
        self._is_chat_busy_fn = is_chat_busy_fn
        self._http_caller = http_caller
        self._workers_lock = threading.Lock()
        self._workers: Dict[str, threading.Thread] = {}

    def is_any_active(self) -> bool:
        with self._workers_lock:
            if any(th.is_alive() for th in self._workers.values()):
                return True
        try:
            return self.db.has_active_compaction_job()
        except Exception:
            return False

    def _call_engine(
        self,
        path: str,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 120.0,
    ) -> Tuple[int, Optional[Dict[str, Any]], str]:
        if self._http_caller is not None:
            return self._http_caller(path, payload, headers or {})
        return _default_http_caller(
            self.engine_url, self.api_key, "POST", path, payload, headers=headers, timeout=timeout
        )

    def _warm_with_retry(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        header_effort: str,
        target_effort: Optional[str] = None,
        effort_switch_mode: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        chat_id: str,
    ) -> Tuple[bool, str]:
        from studio.megaslot_studio import apply_ephemeral_cache_controls, resolve_effort_params

        eff_target = str(target_effort or header_effort or "high").strip().lower()
        plan = resolve_effort_params(header_effort, eff_target)
        warm_effort = plan["reasoning_effort"]
        eff_switch = (
            effort_switch_mode
            if effort_switch_mode is not None
            else plan["effort_switch_header"]
        )
        hdrs = {
            "X-MegaSlot-Priority": "background",
            "X-MegaSlot-Effort-Switch": eff_switch,
            "X-MegaSlot-Session": chat_id,
        }
        payload: Dict[str, Any] = {
            "model": "megaslot",
            "messages": apply_ephemeral_cache_controls(list(messages), max_breakpoints=4),
            "reasoning_effort": warm_effort,
            "preserve_thinking": True,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["parallel_tool_calls"] = True
        for attempt in range(self.max_retries):
            status, _parsed, raw = self._call_engine("/api/warm", payload, headers=hdrs, timeout=60.0)
            if 200 <= status < 300:
                return True, ""
            if status in (404, 405, 501):
                # Older/mock servers may not expose /api/warm — degrade gracefully.
                return True, "warm_unsupported"
            if status in (409, 503):
                if attempt + 1 < self.max_retries and self.retry_backoff_s > 0:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                continue
            if status == 0:
                return False, f"warm_unreachable:{raw[:120]}"
            return False, f"warm_http_{status}"
        return False, "warm_retries_exhausted"

    def _compact_llm_with_retry(
        self,
        compaction_messages: Sequence[Dict[str, Any]],
        *,
        chat_id: str,
    ) -> Tuple[Optional[List[Dict[str, Any]]], str]:
        hdrs = {
            "X-MegaSlot-Priority": "background",
            "X-MegaSlot-Effort-Switch": "cap",
            "X-MegaSlot-Session": chat_id,
        }
        payload = {
            "model": "megaslot",
            "messages": list(compaction_messages),
            "reasoning_effort": "none",
            "thinking_budget": 1,
            "temperature": 0.0,
            "max_tokens": 2048,
            "stream": False,
        }
        for attempt in range(self.max_retries):
            status, parsed, raw = self._call_engine("/v1/chat/completions", payload, headers=hdrs, timeout=180.0)
            if status in (409, 503):
                if attempt + 1 < self.max_retries and self.retry_backoff_s > 0:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                continue
            if status < 200 or status >= 300:
                return None, f"compact_http_{status}:{raw[:160]}"
            try:
                content_str = ""
                if isinstance(parsed, dict):
                    choices = parsed.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        msg = choices[0].get("message") or {}
                        content_str = str(msg.get("content") or "")
                if not content_str:
                    return None, "compact_empty_response"
                obj = _extract_json_object(content_str)
                ops = obj.get("ops")
                if not isinstance(ops, list):
                    return None, "compact_missing_ops_array"
                return ops, ""
            except Exception as exc:
                return None, f"compact_parse_error:{exc}"
        return None, "compact_retries_exhausted"

    def compact_chat(
        self,
        chat_id: str,
        *,
        tail_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run the full 6-step compaction pipeline synchronously for chat_id."""
        if not self.enabled:
            return {"status": "disabled"}

        eff_tail_rounds = max(1, int(tail_rounds if tail_rounds is not None else self.tail_rounds))

        # ---- Step 1: Freeze ----
        chat = self.db.get_chat(chat_id, include_messages=True)
        if chat is None:
            return {"status": "error", "reason": "chat_not_found"}
        if not chat.get("compaction_enabled", 1):
            return {"status": "disabled"}

        messages: List[Dict[str, Any]] = list(chat.get("messages") or [])
        if not messages:
            return {"status": "noop", "reason": "no_messages"}

        base_epoch = self.db.get_active_epoch(chat_id)
        base_epoch_id = base_epoch["id"] if base_epoch is not None else None
        prev_cut_seq = int(base_epoch["cut_seq"]) if base_epoch is not None else 0
        base_ctx_taint = clamp_taint(base_epoch.get("ctx_taint", 0)) if base_epoch is not None else 0

        existing_items: Dict[str, Dict[str, Any]] = {}
        if base_epoch is not None:
            for it in base_epoch.get("items") or []:
                if isinstance(it, dict) and it.get("id"):
                    existing_items[str(it["id"])] = dict(it)

        rounds = group_complete_rounds(messages)
        # Keep last eff_tail_rounds complete rounds as raw tail.
        complete_prefix_rounds = rounds[:-eff_tail_rounds] if len(rounds) > eff_tail_rounds else []
        if not complete_prefix_rounds:
            return {"status": "noop", "reason": "insufficient_rounds"}

        cut_msg = complete_prefix_rounds[-1][-1]
        cut_seq = int(cut_msg["seq"])
        cut_message_id = str(cut_msg["id"])
        if cut_seq <= prev_cut_seq:
            return {"status": "noop", "reason": "nothing_new_to_compact"}

        new_span = [m for m in messages if prev_cut_seq < int(m["seq"]) <= cut_seq]
        tail_messages = [m for m in messages if int(m["seq"]) > cut_seq]
        expected_last_seq = int(messages[-1]["seq"])
        expected_history_rev = int(chat.get("history_rev") or 0)
        header_effort = str(chat.get("header_effort") or "high")
        cur_effort = str(chat.get("current_effort") or header_effort)

        try:
            job = self.db.create_compaction_job(
                chat_id=chat_id,
                base_epoch_id=base_epoch_id,
                expected_last_seq=expected_last_seq,
                expected_history_rev=expected_history_rev,
                state="frozen",
            )
        except CompactionBusyError:
            return {"status": "busy", "reason": "job_already_active"}

        job_id = job["id"]
        new_epoch_id: Optional[str] = None
        warm_tools = self._build_warm_tools(chat)
        try:
            # ---- Step 2: Warm old prefix ----
            self.db.update_compaction_job(job_id, state="warming_old")
            old_prefix_msgs = self._assemble_old_prefix_messages(chat, base_epoch, messages)
            ok_w1, err_w1 = self._warm_with_retry(
                old_prefix_msgs,
                header_effort=header_effort,
                target_effort=cur_effort,
                tools=warm_tools,
                chat_id=chat_id,
            )
            if not ok_w1:
                self.db.update_compaction_job(job_id, state="failed", error=err_w1)
                return {"status": "failed", "reason": err_w1, "job_id": job_id}

            # ---- Step 3 + Step 4: Compact via LLM & Pure-CPU Verify (retry once if >20% fail) ----
            turns_by_seq = {int(m["seq"]): m for m in messages if int(m["seq"]) <= cut_seq}
            verify_res: Optional[Dict[str, Any]] = None
            retry_feedback = ""
            attempts = 0
            for _v_try in range(2):
                attempts += 1
                self.db.update_compaction_job(job_id, state="compacting", attempts=attempts)
                comp_msgs = _build_compaction_messages(existing_items, new_span, retry_feedback=retry_feedback)
                raw_ops, err_c = self._compact_llm_with_retry(comp_msgs, chat_id=chat_id)
                if raw_ops is None:
                    if _v_try == 0 and (
                        err_c.startswith("compact_parse_error")
                        or err_c in ("compact_missing_ops_array", "compact_empty_response")
                    ):
                        retry_feedback = (
                            "Previous output was not valid JSON. Return ONLY a single valid JSON object "
                            'starting with {"ops": [...]} and zero extra prose.'
                        )
                        continue
                    self.db.update_compaction_job(job_id, state="failed", error=err_c)
                    return {"status": "failed", "reason": err_c, "job_id": job_id}

                self.db.update_compaction_job(job_id, state="verifying")
                verify_res = verify_apec_ops(
                    raw_ops,
                    turns_by_seq=turns_by_seq,
                    existing_items=existing_items,
                    cut_seq=cut_seq,
                )
                if not verify_res["retryable"]:
                    break
                retry_feedback = "; ".join(r["reason"] for r in verify_res["rejected"][:6])

            assert verify_res is not None
            if verify_res["retryable"]:
                self.db.update_compaction_job(job_id, state="failed", error="verification_failed")
                return {
                    "status": "failed",
                    "reason": "verification_failed",
                    "verify": verify_res,
                    "job_id": job_id,
                }

            active_items, overflow_items, overflow_count, recorded_ops = fold_apec_ops(
                existing_items,
                verify_res["accepted"],
                cut_seq,
                max_state_chars=self.max_state_chars,
            )
            all_taints = (
                [base_ctx_taint]
                + [clamp_taint(it.get("taint", 0)) for it in active_items]
                + [clamp_taint(it.get("taint", 0)) for it in overflow_items]
                + [max(clamp_taint(m.get("taint", 0)), clamp_taint(m.get("ctx_taint", 0))) for m in tail_messages]
                + [max(clamp_taint(m.get("taint", 0)), clamp_taint(m.get("ctx_taint", 0))) for m in new_span]
            )
            epoch_ctx_taint = max(all_taints) if all_taints else 0
            rendered_prefix, prefix_sha = render_epoch_prefix(
                active_items, overflow_count, epoch_ctx_taint
            )

            # Persist ALL live items (active + overflow) in items_json so later SUPERSEDE/DROP ops
            # can still reference overflowed items while rendered_prefix stays strictly within max_state_chars!
            stored_items = [dict(it, overflow=False) for it in active_items] + [
                dict(it, overflow=True) for it in overflow_items
            ]
            # Persist new epoch in 'building' state (cleaned up automatically on crash recovery).
            new_epoch = self.db.create_epoch(
                chat_id=chat_id,
                parent_id=base_epoch_id,
                cut_seq=cut_seq,
                cut_message_id=cut_message_id,
                status="building",
                header_effort=header_effort,
                prefix_sha=prefix_sha,
                rendered_prefix=rendered_prefix,
                items=stored_items,
                overflow_count=overflow_count,
                ctx_taint=epoch_ctx_taint,
                ops=recorded_ops,
            )
            new_epoch_id = new_epoch["id"]

            # ---- Step 5: Warm new epoch ----
            self.db.update_compaction_job(job_id, state="warming_new")
            new_prefix_msgs = self._assemble_new_prefix_messages(chat, rendered_prefix)
            ok_w2, err_w2 = self._warm_with_retry(
                new_prefix_msgs,
                header_effort=header_effort,
                target_effort=header_effort,
                tools=warm_tools,
                chat_id=chat_id,
            )
            if not ok_w2:
                self.db.delete_epoch(new_epoch_id)
                new_epoch_id = None
                self.db.update_compaction_job(job_id, state="failed", error=err_w2)
                return {"status": "failed", "reason": err_w2, "job_id": job_id}

            self.db.update_epoch_status(new_epoch_id, "ready")

            # ---- Step 6: Atomic CAS + Rebase Swap ----
            self.db.update_compaction_job(job_id, state="swapping")
            for _rb in range(self.max_rebase_attempts):
                if self._is_chat_busy_fn is not None:
                    wait_loops = 0
                    while self._is_chat_busy_fn(chat_id) and wait_loops < 20:
                        time.sleep(max(0.01, self.retry_backoff_s))
                        wait_loops += 1

                swap_res = self.db.cas_swap_epoch(
                    chat_id=chat_id,
                    job_id=job_id,
                    new_epoch_id=new_epoch_id,
                    base_epoch_id=base_epoch_id,
                    expected_last_seq=expected_last_seq,
                    expected_history_rev=expected_history_rev,
                )
                if swap_res["status"] == "swapped":
                    return {
                        "status": "done",
                        "job_id": job_id,
                        "epoch_id": new_epoch_id,
                        "cut_seq": cut_seq,
                        "prefix_sha": prefix_sha,
                        "ctx_taint": epoch_ctx_taint,
                        "overflow_count": overflow_count,
                        "active_items": len(active_items),
                        "verify": verify_res,
                    }
                if swap_res["status"] == "discarded":
                    new_epoch_id = None
                    return {
                        "status": "discarded",
                        "reason": swap_res["reason"],
                        "job_id": job_id,
                    }
                # Rebase: new rounds appended while history_rev unchanged -> warm delta & retry CAS.
                new_last_seq = int(swap_res["last_seq"])
                delta_msgs = self.db.get_messages_range(chat_id, seq_from=expected_last_seq + 1, seq_to=new_last_seq)
                if delta_msgs:
                    delta_taint = max(
                        max(clamp_taint(m.get("taint", 0)), clamp_taint(m.get("ctx_taint", 0)))
                        for m in delta_msgs
                    )
                    if delta_taint > epoch_ctx_taint:
                        epoch_ctx_taint = delta_taint
                        self.db.update_epoch_status(new_epoch_id, "ready", ctx_taint=epoch_ctx_taint)
                    delta_payload = self._replay_messages(chat_id, delta_msgs)
                    ok_wr, err_wr = self._warm_with_retry(
                        new_prefix_msgs + delta_payload,
                        header_effort=header_effort,
                        target_effort=header_effort,
                        tools=warm_tools,
                        chat_id=chat_id,
                    )
                    if not ok_wr:
                        self.db.delete_epoch(new_epoch_id)
                        new_epoch_id = None
                        self.db.update_compaction_job(job_id, state="failed", error=err_wr)
                        return {"status": "failed", "reason": err_wr, "job_id": job_id}
                expected_last_seq = new_last_seq
                self.db.update_compaction_job(job_id, expected_last_seq=expected_last_seq)

            if new_epoch_id is not None:
                self.db.delete_epoch(new_epoch_id)
                new_epoch_id = None
            self.db.update_compaction_job(job_id, state="failed", error="rebase_exhausted")
            return {"status": "failed", "reason": "rebase_exhausted", "job_id": job_id}
        except Exception as exc:
            if new_epoch_id is not None:
                try:
                    self.db.delete_epoch(new_epoch_id)
                except Exception:
                    pass
            try:
                self.db.update_compaction_job(job_id, state="failed", error=str(exc)[:240])
            except Exception:
                pass
            return {"status": "failed", "reason": str(exc), "job_id": job_id}

    def _chat_tool_flags(self, chat: Dict[str, Any]) -> Tuple[bool, bool, bool, bool, bool, int]:
        web_mode = str(chat.get("web_mode") or "off").strip().lower()
        web_ever = bool(chat.get("web_tools_ever_enabled")) or (
            web_mode != "off" and self.mcp_enabled
        )
        include_web = bool(self.mcp_enabled and web_ever)
        include_recall = bool(self.enabled and chat.get("compaction_enabled", 1))
        include_corpus = bool(chat.get("corpus_tools_ever_enabled"))
        include_table = bool(chat.get("table_tools_ever_enabled"))
        include_compute = bool(chat.get("compute_tools_ever_enabled"))
        prompt_ver = int(chat.get("prompt_version") or 1)
        return include_web, include_recall, include_corpus, include_table, include_compute, prompt_ver

    def _build_warm_tools(self, chat: Dict[str, Any]) -> List[Dict[str, Any]]:
        from studio.corpus import CANONICAL_CORPUS_TOOLS
        from studio.mcp_hub import CANONICAL_RECALL_TOOLS, CANONICAL_WEB_TOOLS, CANONICAL_WEB_TOOLS_V1
        from studio.python_sandbox import CANONICAL_COMPUTE_TOOLS
        from studio.table_engine import CANONICAL_TABLE_TOOLS

        include_web, include_recall, include_corpus, include_table, include_compute, prompt_ver = self._chat_tool_flags(chat)
        tools: List[Dict[str, Any]] = []
        if include_web:
            tools.extend(CANONICAL_WEB_TOOLS_V1 if prompt_ver <= 1 else CANONICAL_WEB_TOOLS)
        if include_recall:
            tools.extend(CANONICAL_RECALL_TOOLS)
        if include_corpus:
            tools.extend(CANONICAL_CORPUS_TOOLS)
        if include_table:
            tools.extend(CANONICAL_TABLE_TOOLS)
        if include_compute:
            tools.extend(CANONICAL_COMPUTE_TOOLS)
        return tools

    def _assemble_system_content(self, chat: Dict[str, Any]) -> str:
        from studio.system_prompt import build_system_content

        include_web, include_recall, include_corpus, include_table, include_compute, prompt_ver = self._chat_tool_flags(chat)
        return build_system_content(
            context_header=str(chat.get("context_header") or ""),
            include_web=include_web,
            include_recall=include_recall,
            include_corpus=include_corpus,
            include_table=include_table,
            include_compute=include_compute,
            prompt_version=prompt_ver,
            user_prompt=str(chat.get("system_prompt") or ""),
            base_prompt=self.db.get_setting("studio_system_prompt", ""),
        )

    def _replay_messages(
        self, chat_id: str, messages: Sequence[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Replay messages with reasoning_content, grouped tool rounds, attachments, and memory_tail."""
        from studio.attachments import format_attachment_prompt_content
        from studio.megaslot_studio import build_replay_assistant_messages

        att_map = self.db.get_attachments_for_chat(chat_id)
        out: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                msg_copy = dict(m)
                if "tool_records" not in msg_copy:
                    raw_tc = msg_copy.get("tool_calls_json") or ""
                    if raw_tc:
                        try:
                            msg_copy["tool_records"] = json.loads(raw_tc)
                        except json.JSONDecodeError:
                            msg_copy["tool_records"] = []
                    else:
                        msg_copy["tool_records"] = []
                out.extend(build_replay_assistant_messages(msg_copy))
            elif role == "user":
                atts = m.get("attachments")
                if atts is None:
                    atts = att_map.get(m.get("id", ""), [])
                ct = format_attachment_prompt_content(
                    str(m.get("content") or ""), atts, vision_enabled=False
                )
                tail = str(m.get("memory_tail") or "")
                if tail:
                    ct = f"{ct}\n\n{tail}" if ct else tail
                out.append({"role": "user", "content": ct})
            else:
                out.append({"role": str(role or "user"), "content": str(m.get("content") or "")})
        return out

    def _assemble_old_prefix_messages(
        self,
        chat: Dict[str, Any],
        base_epoch: Optional[Dict[str, Any]],
        messages: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        sys_ct = self._assemble_system_content(chat)
        if sys_ct:
            out.append({"role": "system", "content": sys_ct})
        cut_seq = 0
        if base_epoch is not None and base_epoch.get("rendered_prefix"):
            out.append({"role": "system", "content": str(base_epoch["rendered_prefix"])})
            cut_seq = int(base_epoch.get("cut_seq") or 0)
        tail = [m for m in messages if int(m["seq"]) > cut_seq]
        out.extend(self._replay_messages(str(chat["id"]), tail))
        return out

    def _assemble_new_prefix_messages(
        self,
        chat: Dict[str, Any],
        rendered_prefix: str,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        sys_ct = self._assemble_system_content(chat)
        if sys_ct:
            out.append({"role": "system", "content": sys_ct})
        out.append({"role": "system", "content": rendered_prefix})
        return out

    def schedule_async(
        self,
        chat_id: str,
        *,
        tail_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Schedule compaction in a background daemon thread without blocking the active turn."""
        if not self.enabled:
            return {"status": "disabled"}
        if self.db.get_active_compaction_job(chat_id) is not None:
            return {"status": "already_running"}
        with self._workers_lock:
            existing = self._workers.get(chat_id)
            if existing is not None and existing.is_alive():
                return {"status": "already_running"}

            def _runner() -> None:
                try:
                    self.compact_chat(chat_id, tail_rounds=tail_rounds)
                finally:
                    with self._workers_lock:
                        if self._workers.get(chat_id) is threading.current_thread():
                            self._workers.pop(chat_id, None)

            th = threading.Thread(target=_runner, daemon=True, name=f"compact-{chat_id[:8]}")
            self._workers[chat_id] = th
            th.start()
        return {"status": "queued", "chat_id": chat_id}

    def get_compaction_status(
        self, chat_id: str, *, auto_compaction: bool = True
    ) -> Optional[Dict[str, Any]]:
        chat = self.db.get_chat(chat_id, include_messages=False)
        if chat is None:
            return None
        active_ep = self.db.get_active_epoch(chat_id)
        epochs = self.db.list_epochs(chat_id, include_ops=False)
        job = self.db.get_latest_compaction_job(chat_id)
        ctx_taint = self.db.get_chat_max_ctx_taint(chat_id)
        return {
            "active_epoch": active_ep,
            "epoch_count": len(epochs),
            "overflow_count": int(active_ep.get("overflow_count") or 0) if active_ep else 0,
            "job": job,
            "ctx_taint": ctx_taint,
            "enabled": bool(self.enabled and chat.get("compaction_enabled", 1)),
            "auto_compaction": bool(auto_compaction),
        }

    def should_auto_compact(self, estimated_tokens: int, engine_ctx_max: int = 0) -> bool:
        if not self.enabled:
            return False
        threshold = (
            int(engine_ctx_max * self.trigger_ratio)
            if engine_ctx_max > 0
            else self.trigger_tokens
        )
        return estimated_tokens >= max(256, threshold)
