"""Branch tree graph builder & sequential multi-variant A/B runs for MegaSlot Studio.

Every A/B arm is a real isolated branch created via `StudioDB.branch_chat` from
the exact same prefix. Arms run strictly sequentially through the handler-free
`start_turn_fn` callback (`StudioState.start_turn`) with:
  - identical `frozen_memory_tail` (same context across all arms)
  - `suppress_auto_memory=True` (no cross-arm memory contamination)
  - source-chat adapter ordered first so shared KV prefix stays warm.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .db import StudioDB, VALID_EFFORTS

DEFAULT_MAX_TREE_NODES = 200
DEFAULT_MAX_TREE_DEPTH = 32
MIN_AB_VARIANTS = 2
MAX_AB_VARIANTS = 4
_ARM_LABELS = ("A", "B", "C", "D")

_ACTIVE_CANCELS_LOCK = threading.Lock()
_ACTIVE_RUN_CANCELS: Dict[str, threading.Event] = {}
_ACTIVE_RUN_TURNS: Dict[str, str] = {}


class ABError(Exception):
    """Base error for branch tree / A/B run operations."""


class ABNotFoundError(ABError):
    """Raised when a chat, message, run, or arm is missing (HTTP 404)."""


class ABValidationError(ABError):
    """Raised on invalid A/B run parameters (HTTP 400)."""


class ABConflictError(ABError):
    """Raised when an A/B run transition is invalid (HTTP 409)."""


def _word_count(text: str) -> int:
    return len((text or "").split())


def _compute_prefix_hit_pct(prompt_tokens: int, cached_tokens: int) -> float:
    pt = int(prompt_tokens or 0)
    ct = int(cached_tokens or 0)
    if pt <= 0:
        return 0.0
    return round(min(100.0, max(0.0, (100.0 * float(ct)) / float(pt))), 1)


def _normalize_lora_adapter(val: Any) -> Optional[str]:
    """Preserve G2 three-state adapter semantics: None=omit, ''=base model, name=adapter."""
    if val is None:
        return None
    if not isinstance(val, str):
        raise ABValidationError("lora_adapter must be a string or null")
    cleaned = val.strip()[:120]
    return cleaned


def _estimate_tokens_fast(text: str) -> int:
    return max(0, (len(text or "") + 3) // 4)


def get_branch_tree(
    db: StudioDB,
    chat_id: str,
    *,
    max_nodes: int = DEFAULT_MAX_TREE_NODES,
    max_depth: int = DEFAULT_MAX_TREE_DEPTH,
) -> Dict[str, Any]:
    """Return the full ancestor/descendant fork tree for the family containing `chat_id`.

    Cycle-safe, bounded to `max_nodes` (default 200) and `max_depth` (default 32).
    If a parent chat was deleted, the highest surviving node is marked `parent_deleted=True`.
    """
    node_cap = max(1, min(500, int(max_nodes)))
    depth_cap = max(1, min(64, int(max_depth)))

    conn = db._get_conn()
    cur_row = conn.execute(
        """
        SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count
        FROM chats c WHERE c.id = ?
        """,
        (str(chat_id),),
    ).fetchone()
    if cur_row is None:
        raise ABNotFoundError(f"Chat not found: {chat_id}")

    # 1. Walk upward to locate family root (cycle-safe).
    root_row = cur_row
    seen_up: Set[str] = {str(cur_row["id"])}
    steps_up = 0
    parent_deleted = False
    missing_parent_id: Optional[str] = None
    while steps_up < depth_cap:
        pid = root_row["parent_chat_id"]
        if not pid:
            break
        pid_s = str(pid)
        if pid_s in seen_up:
            # Cycle guard: treat current row as effective root.
            break
        p_row = conn.execute(
            """
            SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count
            FROM chats c WHERE c.id = ?
            """,
            (pid_s,),
        ).fetchone()
        if p_row is None:
            parent_deleted = True
            missing_parent_id = pid_s
            break
        seen_up.add(pid_s)
        root_row = p_row
        steps_up += 1

    # 2. BFS downward from root collecting full family.
    nodes_by_id: Dict[str, Dict[str, Any]] = {}
    children_map: Dict[str, List[str]] = {}
    edges: List[Dict[str, Any]] = []
    truncated = False

    def _serialize_node(row: Any, depth: int, is_missing_parent: bool = False, missing_pid: Optional[str] = None) -> Dict[str, Any]:
        keys = row.keys()
        cid = str(row["id"])
        parent_id = str(row["parent_chat_id"]) if row["parent_chat_id"] else None
        branch_msg_id = str(row["branch_from_msg_id"]) if row["branch_from_msg_id"] else None
        return {
            "id": cid,
            "title": str(row["title"] or "New Chat"),
            "parent_chat_id": parent_id,
            "parent_message_id": branch_msg_id,
            "branch_from_msg_id": branch_msg_id,
            "effort": str(row["current_effort"] or "high"),
            "header_effort": str(row["header_effort"] or "high"),
            "temperature": float(row["temperature"] if row["temperature"] is not None else 0.6),
            "lora_adapter": row["lora_adapter"] if "lora_adapter" in keys else None,
            "message_count": int(row["message_count"] or 0),
            "archived": bool(int(row["archived"] or 0)),
            "ab_run_id": row["ab_run_id"] if "ab_run_id" in keys else None,
            "parent_deleted": bool(is_missing_parent),
            "missing_parent_id": missing_pid,
            "is_current": cid == str(chat_id),
            "depth": depth,
            "created_at": float(row["created_at"] or 0.0),
            "updated_at": float(row["updated_at"] or 0.0),
        }

    root_id = str(root_row["id"])
    nodes_by_id[root_id] = _serialize_node(
        root_row, 0, is_missing_parent=parent_deleted, missing_pid=missing_parent_id
    )
    children_map[root_id] = []
    frontier: List[Tuple[str, int]] = [(root_id, 0)]

    while frontier:
        parent_id, parent_depth = frontier.pop(0)
        if parent_depth >= depth_cap:
            # Check if there are deeper children to flag truncation accurately.
            has_more = conn.execute(
                "SELECT 1 FROM chats WHERE parent_chat_id = ? LIMIT 1", (parent_id,)
            ).fetchone()
            if has_more is not None:
                truncated = True
            continue
        child_rows = conn.execute(
            """
            SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count
            FROM chats c
            WHERE c.parent_chat_id = ?
            ORDER BY c.created_at ASC, c.id ASC
            """,
            (parent_id,),
        ).fetchall()
        for ch in child_rows:
            cid = str(ch["id"])
            if cid in nodes_by_id:
                continue
            if len(nodes_by_id) >= node_cap:
                truncated = True
                break
            nodes_by_id[cid] = _serialize_node(ch, parent_depth + 1)
            children_map.setdefault(parent_id, []).append(cid)
            children_map.setdefault(cid, [])
            edges.append(
                {
                    "from": parent_id,
                    "to": cid,
                    "parent_message_id": nodes_by_id[cid]["parent_message_id"],
                }
            )
            frontier.append((cid, parent_depth + 1))
        if truncated and len(nodes_by_id) >= node_cap:
            break

    # 3. Build nested tree dict.
    def _build_nested(nid: str) -> Dict[str, Any]:
        node = dict(nodes_by_id[nid])
        node["children"] = [_build_nested(ch_id) for ch_id in children_map.get(nid, [])]
        return node

    return {
        "root_id": root_id,
        "current_chat_id": str(chat_id),
        "node_count": len(nodes_by_id),
        "truncated": truncated,
        "max_nodes": node_cap,
        "max_depth": depth_cap,
        "nodes": list(nodes_by_id.values()),
        "edges": edges,
        "tree": _build_nested(root_id),
    }


def _arm_row_to_dict(db: StudioDB, row: Any) -> Dict[str, Any]:
    raw_metrics = str(row["metrics_json"] or "{}")
    try:
        metrics = json.loads(raw_metrics)
        if not isinstance(metrics, dict):
            metrics = {}
    except json.JSONDecodeError:
        metrics = {}

    content = ""
    reasoning = ""
    asst_msg_id = row["assistant_message_id"]
    arm_chat_id = row["chat_id"]
    if asst_msg_id and arm_chat_id:
        conn = db._get_conn()
        m_row = conn.execute(
            "SELECT * FROM messages WHERE id = ? AND chat_id = ?",
            (str(asst_msg_id), str(arm_chat_id)),
        ).fetchone()
        if m_row is not None:
            m_dict = dict(m_row)
            db._hydrate_message_dicts(str(arm_chat_id), [m_dict], parse_tools=False)
            content = str(m_dict.get("content") or "")
            reasoning = str(m_dict.get("reasoning_content") or "")
            metrics = {
                "think_tokens": int(m_dict.get("think_tokens") or 0),
                "answer_tokens": int(m_dict.get("answer_tokens") or 0),
                "think_ms": float(m_dict.get("think_ms") or 0.0),
                "tool_ms": float(m_dict.get("tool_ms") or 0.0),
                "total_ms": float(m_dict.get("total_ms") or 0.0),
                "decode_tps": float(m_dict.get("decode_tps") or 0.0),
                "prompt_tokens": int(m_dict.get("prompt_tokens") or 0),
                "cached_tokens": int(m_dict.get("cached_tokens") or 0),
                "prefix_hit_pct": _compute_prefix_hit_pct(
                    int(m_dict.get("prompt_tokens") or 0),
                    int(m_dict.get("cached_tokens") or 0),
                ),
            }
    elif "prefix_hit_pct" not in metrics and (metrics.get("prompt_tokens") or metrics.get("cached_tokens")):
        metrics["prefix_hit_pct"] = _compute_prefix_hit_pct(
            int(metrics.get("prompt_tokens") or 0),
            int(metrics.get("cached_tokens") or 0),
        )

    temp_val = row["temperature"]
    return {
        "id": str(row["id"]),
        "run_id": str(row["run_id"]),
        "label": str(row["label"]),
        "chat_id": str(arm_chat_id) if arm_chat_id else None,
        "job_id": str(row["job_id"]) if row["job_id"] else None,
        "effort": str(row["effort"] or "high"),
        "temperature": float(temp_val) if temp_val is not None else None,
        "lora_adapter": row["lora_adapter"],
        "is_existing_answer": bool(int(row["is_existing_answer"] or 0)),
        "state": str(row["state"] or "queued"),
        "error": str(row["error"] or ""),
        "cache_hint": str(row["cache_hint"] or "warm"),
        "assistant_message_id": str(asst_msg_id) if asst_msg_id else None,
        "content": content,
        "reasoning_content": reasoning,
        "metrics": metrics,
        "char_count": len(content),
        "word_count": _word_count(content),
        "n_note": "n=1" if (temp_val is not None and float(temp_val) > 0.0) else "",
        "created_at": float(row["created_at"] or 0.0),
        "finished_at": float(row["finished_at"]) if row["finished_at"] is not None else None,
    }


def _attach_pairwise_diffs(arms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not arms:
        return []
    base = arms[0]
    base_chars = int(base.get("char_count") or 0)
    base_words = int(base.get("word_count") or 0)
    comparisons: List[Dict[str, Any]] = []
    for arm in arms:
        dc = int(arm.get("char_count") or 0) - base_chars
        dw = int(arm.get("word_count") or 0) - base_words
        arm["delta_chars_vs_base"] = dc
        arm["delta_words_vs_base"] = dw
        if arm["id"] != base["id"]:
            comparisons.append(
                {
                    "base_label": base["label"],
                    "target_label": arm["label"],
                    "char_delta": dc,
                    "word_delta": dw,
                    "same_text": (arm.get("content") or "") == (base.get("content") or ""),
                }
            )
    return comparisons


def get_ab_run(db: StudioDB, run_id: str) -> Dict[str, Any]:
    conn = db._get_conn()
    run = conn.execute("SELECT * FROM ab_runs WHERE id = ?", (str(run_id),)).fetchone()
    if run is None:
        raise ABNotFoundError(f"A/B run not found: {run_id}")
    arm_rows = conn.execute(
        "SELECT * FROM ab_arms WHERE run_id = ? ORDER BY label ASC, created_at ASC",
        (str(run_id),),
    ).fetchall()
    arms = [_arm_row_to_dict(db, r) for r in arm_rows]
    comparisons = _attach_pairwise_diffs(arms)
    return {
        "id": str(run["id"]),
        "source_chat_id": str(run["source_chat_id"]),
        "source_message_id": str(run["source_message_id"]) if run["source_message_id"] else None,
        "prompt_text": str(run["prompt_text"] or ""),
        "frozen_memory_tail": str(run["frozen_memory_tail"] or ""),
        "state": str(run["state"] or "preparing"),
        "winner_arm_id": str(run["winner_arm_id"]) if run["winner_arm_id"] else None,
        "error": str(run["error"] or ""),
        "created_at": float(run["created_at"] or 0.0),
        "updated_at": float(run["updated_at"] or 0.0),
        "arms": arms,
        "comparisons": comparisons,
    }


def list_ab_runs(db: StudioDB, chat_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
    conn = db._get_conn()
    lim = max(1, min(100, int(limit)))
    if chat_id:
        rows = conn.execute(
            "SELECT id FROM ab_runs WHERE source_chat_id = ? ORDER BY created_at DESC LIMIT ?",
            (str(chat_id), lim),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id FROM ab_runs ORDER BY created_at DESC LIMIT ?", (lim,)
        ).fetchall()
    return [get_ab_run(db, str(r["id"])) for r in rows]


def cleanup_stale_ab_runs(db: StudioDB) -> int:
    """Mark any stuck `preparing` / `running` A/B runs after restart as `failed`."""
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        cur = conn.execute(
            "UPDATE ab_runs SET state = 'failed', error = 'Interrupted by restart', updated_at = ? "
            "WHERE state IN ('preparing', 'running')",
            (now,),
        )
        conn.execute(
            "UPDATE ab_arms SET state = 'failed', error = 'Interrupted by restart', finished_at = ? "
            "WHERE state IN ('queued', 'running')",
            (now,),
        )
        return int(cur.rowcount or 0)


def _normalize_variants(raw_variants: Any, src_chat: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(raw_variants, list):
        raise ABValidationError("variants must be a list of 2-4 variant configs")
    if len(raw_variants) < MIN_AB_VARIANTS or len(raw_variants) > MAX_AB_VARIANTS:
        raise ABValidationError(f"Expected {MIN_AB_VARIANTS}-{MAX_AB_VARIANTS} variants, got {len(raw_variants)}")

    src_effort = str(src_chat.get("current_effort") or "high").lower()
    src_temp = float(src_chat.get("temperature") if src_chat.get("temperature") is not None else 0.6)
    src_adapter = src_chat.get("lora_adapter")

    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_variants):
        if not isinstance(item, dict):
            raise ABValidationError(f"Variant #{idx + 1} must be an object")
        eff = str(item.get("effort") or src_effort).strip().lower()
        if eff not in VALID_EFFORTS:
            raise ABValidationError(f"Invalid effort in variant #{idx + 1}: {eff!r}")
        raw_temp = item.get("temperature", src_temp)
        if raw_temp is None:
            temp = src_temp
        else:
            try:
                temp = float(raw_temp)
            except (TypeError, ValueError) as exc:
                raise ABValidationError(f"Invalid temperature in variant #{idx + 1}") from exc
        if not (0.0 <= temp <= 2.0):
            raise ABValidationError(f"Temperature must be between 0.0 and 2.0 (variant #{idx + 1})")
        if "lora_adapter" in item:
            adapter = _normalize_lora_adapter(item.get("lora_adapter"))
        else:
            adapter = src_adapter
        label = str(item.get("label") or _ARM_LABELS[idx]).strip()[:16] or _ARM_LABELS[idx]
        use_existing = bool(item.get("use_existing", False))
        out.append(
            {
                "label": label,
                "effort": eff,
                "temperature": round(temp, 4),
                "lora_adapter": adapter,
                "use_existing": use_existing,
                "orig_idx": idx,
            }
        )
    return out


def _estimate_prefix_tokens(db: StudioDB, chat_id: str, up_to_seq_excl: Optional[int]) -> int:
    conn = db._get_conn()
    if up_to_seq_excl is not None:
        rows = conn.execute(
            "SELECT content, reasoning_content FROM messages WHERE chat_id = ? AND seq < ?",
            (str(chat_id), int(up_to_seq_excl)),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT content, reasoning_content FROM messages WHERE chat_id = ?",
            (str(chat_id),),
        ).fetchall()
    total_chars = sum(len(str(r["content"] or "")) + len(str(r["reasoning_content"] or "")) for r in rows)
    return max(0, total_chars // 4)


def create_and_start_ab_run(
    db: StudioDB,
    start_turn_fn: Callable[..., Tuple[Any, int, Optional[Dict[str, Any]]]],
    source_chat_id: str,
    *,
    variants: Any,
    message_id: Optional[str] = None,
    prompt: Optional[str] = None,
    include_existing: bool = False,
    run_async: bool = True,
) -> Dict[str, Any]:
    """Create forked A/B arm chats and run them sequentially sharing exact prefix cache."""
    src_chat = db.get_chat(str(source_chat_id), include_messages=True)
    if src_chat is None:
        raise ABNotFoundError(f"Chat not found: {source_chat_id}")

    norm_variants = _normalize_variants(variants, src_chat)
    src_msgs: List[Dict[str, Any]] = list(src_chat.get("messages") or [])
    src_adapter = src_chat.get("lora_adapter")

    target_user_msg: Optional[Dict[str, Any]] = None
    existing_asst_msg: Optional[Dict[str, Any]] = None
    prompt_text = str(prompt or "").strip()
    frozen_memory_tail = ""
    fork_anchor_msg_id: Optional[str] = None
    fork_include_anchor: Optional[bool] = None
    est_prefix_toks = 0

    if message_id:
        for i, m in enumerate(src_msgs):
            if str(m["id"]) == str(message_id):
                if str(m["role"]) != "user":
                    raise ABValidationError("A/B message_id must reference a user message")
                target_user_msg = m
                if i + 1 < len(src_msgs) and str(src_msgs[i + 1]["role"]) == "assistant":
                    existing_asst_msg = src_msgs[i + 1]
                break
        if target_user_msg is None:
            raise ABNotFoundError(f"User message not found: {message_id}")
        prompt_text = str(target_user_msg.get("content") or "")
        frozen_memory_tail = str(target_user_msg.get("memory_tail") or "")
        fork_anchor_msg_id = str(target_user_msg["id"])
        fork_include_anchor = False
        est_prefix_toks = _estimate_prefix_tokens(db, source_chat_id, int(target_user_msg["seq"]))
    elif prompt_text:
        if src_msgs:
            fork_anchor_msg_id = str(src_msgs[-1]["id"])
            fork_include_anchor = True
            est_prefix_toks = _estimate_prefix_tokens(db, source_chat_id, None)
        frozen_memory_tail = ""
    else:
        # Fallback: last user message in chat.
        for i in range(len(src_msgs) - 1, -1, -1):
            if str(src_msgs[i]["role"]) == "user":
                target_user_msg = src_msgs[i]
                if i + 1 < len(src_msgs) and str(src_msgs[i + 1]["role"]) == "assistant":
                    existing_asst_msg = src_msgs[i + 1]
                break
        if target_user_msg is None:
            raise ABValidationError("No prompt or user message provided for A/B run")
        prompt_text = str(target_user_msg.get("content") or "")
        frozen_memory_tail = str(target_user_msg.get("memory_tail") or "")
        fork_anchor_msg_id = str(target_user_msg["id"])
        fork_include_anchor = False
        est_prefix_toks = _estimate_prefix_tokens(db, source_chat_id, int(target_user_msg["seq"]))

    if not prompt_text:
        raise ABValidationError("Prompt text cannot be empty")

    # Determine if arm 0 can reuse the existing assistant answer with zero GPU cost.
    if include_existing and existing_asst_msg is not None and not any(v["use_existing"] for v in norm_variants):
        norm_variants[0]["use_existing"] = True

    run_id = uuid.uuid4().hex
    now = time.time()
    created_arm_chat_ids: List[str] = []
    arm_specs: List[Dict[str, Any]] = []

    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute(
            """
            INSERT INTO ab_runs (
                id, source_chat_id, source_message_id, prompt_text,
                frozen_memory_tail, state, winner_arm_id, error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'preparing', NULL, '', ?, ?)
            """,
            (
                run_id,
                str(source_chat_id),
                str(target_user_msg["id"]) if target_user_msg else None,
                prompt_text,
                frozen_memory_tail,
                now,
                now,
            ),
        )

    try:
        src_title = str(src_chat.get("title") or "Chat").strip() or "Chat"
        for v in norm_variants:
            arm_id = uuid.uuid4().hex
            is_existing = bool(v["use_existing"] and existing_asst_msg is not None)
            same_adapter = (v["lora_adapter"] == src_adapter)
            if is_existing:
                cache_hint = "existing"
            elif same_adapter:
                cache_hint = "warm"
            else:
                cache_hint = f"COLD ~{est_prefix_toks} tok" if est_prefix_toks > 0 else "cold"

            arm_title = f"{src_title[:160]} [A/B {v['label']}]"
            if is_existing and existing_asst_msg is not None:
                br = db.branch_chat(
                    str(source_chat_id),
                    str(existing_asst_msg["id"]),
                    title=arm_title,
                    lora_adapter=v["lora_adapter"],
                    ab_run_id=run_id,
                    include_target_message=True,
                )
                arm_chat_id = str(br["chat"]["id"])
                created_arm_chat_ids.append(arm_chat_id)
                conn = db._get_conn()
                copied_asst = conn.execute(
                    "SELECT * FROM messages WHERE chat_id = ? AND role = 'assistant' ORDER BY seq DESC LIMIT 1",
                    (arm_chat_id,),
                ).fetchone()
                copied_aid = str(copied_asst["id"]) if copied_asst else None
                metrics_ex = {}
                if copied_asst is not None:
                    metrics_ex = {
                        "think_tokens": int(copied_asst["think_tokens"] or 0),
                        "answer_tokens": int(copied_asst["answer_tokens"] or 0),
                        "think_ms": float(copied_asst["think_ms"] or 0.0),
                        "tool_ms": float(copied_asst["tool_ms"] or 0.0),
                        "total_ms": float(copied_asst["total_ms"] or 0.0),
                        "decode_tps": float(copied_asst["decode_tps"] or 0.0),
                        "prompt_tokens": int(copied_asst["prompt_tokens"] or 0),
                        "cached_tokens": int(copied_asst["cached_tokens"] or 0),
                        "prefix_hit_pct": _compute_prefix_hit_pct(
                            int(copied_asst["prompt_tokens"] or 0),
                            int(copied_asst["cached_tokens"] or 0),
                        ),
                    }
                with db.write_operation_lock():
                    conn.execute(
                        """
                        INSERT INTO ab_arms (
                            id, run_id, label, chat_id, job_id, effort, temperature,
                            lora_adapter, is_existing_answer, state, error,
                            assistant_message_id, metrics_json, cache_hint, created_at, finished_at
                        ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, 1, 'done', '', ?, ?, ?, ?, ?)
                        """,
                        (
                            arm_id,
                            run_id,
                            v["label"],
                            arm_chat_id,
                            v["effort"],
                            v["temperature"],
                            v["lora_adapter"],
                            copied_aid,
                            json.dumps(metrics_ex),
                            cache_hint,
                            now,
                            now,
                        ),
                    )
                arm_specs.append({"arm_id": arm_id, "is_existing": True, "adapter": v["lora_adapter"]})
                continue

            if fork_anchor_msg_id is not None:
                br = db.branch_chat(
                    str(source_chat_id),
                    fork_anchor_msg_id,
                    title=arm_title,
                    lora_adapter=v["lora_adapter"],
                    ab_run_id=run_id,
                    include_target_message=fork_include_anchor,
                )
                arm_chat_id = str(br["chat"]["id"])
            else:
                new_ch = db.create_chat(
                    title=arm_title,
                    system_prompt=str(src_chat.get("system_prompt") or ""),
                    header_effort=str(src_chat.get("header_effort") or "high"),
                    current_effort=v["effort"],
                    temperature=v["temperature"],
                    max_runtime_s=float(src_chat.get("max_runtime_s") or 0.0),
                    project_id=src_chat.get("project_id"),
                    web_mode=str(src_chat.get("web_mode") or "off"),
                    lora_adapter=v["lora_adapter"],
                )
                arm_chat_id = str(new_ch["id"])
                db.update_chat(arm_chat_id, ab_run_id=run_id)
                conn_p = db._get_conn()
                with db.write_operation_lock():
                    conn_p.execute(
                        "UPDATE chats SET parent_chat_id = ? WHERE id = ?",
                        (str(source_chat_id), arm_chat_id),
                    )

            created_arm_chat_ids.append(arm_chat_id)
            job_id = uuid.uuid4().hex
            with db.write_operation_lock():
                conn = db._get_conn()
                conn.execute(
                    """
                    INSERT INTO ab_arms (
                        id, run_id, label, chat_id, job_id, effort, temperature,
                        lora_adapter, is_existing_answer, state, error,
                        assistant_message_id, metrics_json, cache_hint, created_at, finished_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'queued', '', NULL, '{}', ?, ?, NULL)
                    """,
                    (
                        arm_id,
                        run_id,
                        v["label"],
                        arm_chat_id,
                        job_id,
                        v["effort"],
                        v["temperature"],
                        v["lora_adapter"],
                        cache_hint,
                        now,
                    ),
                )
            arm_specs.append(
                {
                    "arm_id": arm_id,
                    "chat_id": arm_chat_id,
                    "job_id": job_id,
                    "label": v["label"],
                    "effort": v["effort"],
                    "temperature": v["temperature"],
                    "lora_adapter": v["lora_adapter"],
                    "is_existing": False,
                    "same_adapter": same_adapter,
                    "orig_idx": v["orig_idx"],
                }
            )
    except Exception:
        # Roll back all forked chats & mark run deleted cleanly.
        for bad_cid in created_arm_chat_ids:
            try:
                db.delete_chat(bad_cid)
            except Exception:
                pass
        with db.write_operation_lock():
            db._get_conn().execute("DELETE FROM ab_runs WHERE id = ?", (run_id,))
        raise

    # Execution order: arms matching source chat's adapter FIRST, then grouped by adapter!
    runnable = [a for a in arm_specs if not a["is_existing"]]
    runnable.sort(key=lambda a: (0 if a["same_adapter"] else 1, str(a["lora_adapter"] or ""), a["orig_idx"]))

    cancel_ev = threading.Event()
    with _ACTIVE_CANCELS_LOCK:
        _ACTIVE_RUN_CANCELS[run_id] = cancel_ev

    with db.write_operation_lock():
        db._get_conn().execute(
            "UPDATE ab_runs SET state = ?, updated_at = ? WHERE id = ?",
            ("running" if runnable else "ready", time.time(), run_id),
        )

    def _run_sequence() -> None:
        any_failed = False
        try:
            for spec_item in runnable:
                if cancel_ev.is_set():
                    with db.write_operation_lock():
                        db._get_conn().execute(
                            "UPDATE ab_arms SET state = 'cancelled', finished_at = ? WHERE id = ? AND state IN ('queued', 'running')",
                            (time.time(), spec_item["arm_id"]),
                        )
                    continue

                with db.write_operation_lock():
                    db._get_conn().execute(
                        "UPDATE ab_arms SET state = 'running' WHERE id = ?",
                        (spec_item["arm_id"],),
                    )
                with _ACTIVE_CANCELS_LOCK:
                    _ACTIVE_RUN_TURNS[run_id] = spec_item["chat_id"]

                done_ev = threading.Event()
                finish_info: Dict[str, Any] = {}

                def _on_fin(info: Dict[str, Any]) -> None:
                    finish_info.update(info or {})
                    done_ev.set()

                turn_spec: Dict[str, Any] = {
                    "content": prompt_text,
                    "effort": spec_item["effort"],
                    "temperature": spec_item["temperature"],
                    "max_runtime_s": float(src_chat.get("max_runtime_s") or 0.0),
                    "web_mode": str(src_chat.get("web_mode") or "off"),
                    "frozen_memory_tail": frozen_memory_tail,
                    "suppress_auto_memory": True,
                    "priority": "background",
                }
                turn_obj, code, err_payload = start_turn_fn(
                    spec_item["chat_id"],
                    turn_spec,
                    source="ab_arm",
                    job_id=None,
                    on_finished=_on_fin,
                )
                if turn_obj is None:
                    err_txt = str((err_payload or {}).get("error") or f"HTTP {code}")
                    any_failed = True
                    with db.write_operation_lock():
                        db._get_conn().execute(
                            "UPDATE ab_arms SET state = 'failed', error = ?, finished_at = ? WHERE id = ?",
                            (err_txt[:500], time.time(), spec_item["arm_id"]),
                        )
                    continue

                # Wait sequentially until this arm finishes.
                while not done_ev.wait(timeout=0.1):
                    if cancel_ev.is_set() and hasattr(turn_obj, "cancel_event"):
                        turn_obj.cancel_event.set()
                        break
                done_ev.wait(timeout=5.0)

                asst_mid = str(finish_info.get("message_id") or finish_info.get("assistant_message_id") or "") or None
                was_cancelled = bool(finish_info.get("cancelled")) or cancel_ev.is_set()
                status = str(finish_info.get("status") or ("cancelled" if was_cancelled else "completed"))
                err_s = str(finish_info.get("error") or "")
                arm_state = (
                    "cancelled"
                    if was_cancelled
                    else ("failed" if status == "error" and not asst_mid else "done")
                )
                if arm_state == "failed":
                    any_failed = True

                # Fallback lookup of assistant message if callback omitted id.
                if not asst_mid:
                    row_a = db._get_conn().execute(
                        "SELECT id FROM messages WHERE chat_id = ? AND role = 'assistant' ORDER BY seq DESC LIMIT 1",
                        (spec_item["chat_id"],),
                    ).fetchone()
                    if row_a is not None:
                        asst_mid = str(row_a["id"])

                with db.write_operation_lock():
                    db._get_conn().execute(
                        "UPDATE ab_arms SET state = ?, error = ?, assistant_message_id = ?, finished_at = ? WHERE id = ?",
                        (arm_state, err_s[:500], asst_mid, time.time(), spec_item["arm_id"]),
                    )

            final_state = "cancelled" if cancel_ev.is_set() else ("ready" if not any_failed else "ready")
            with db.write_operation_lock():
                db._get_conn().execute(
                    "UPDATE ab_runs SET state = ?, updated_at = ? WHERE id = ?",
                    (final_state, time.time(), run_id),
                )
        except Exception as exc:
            with db.write_operation_lock():
                db._get_conn().execute(
                    "UPDATE ab_runs SET state = 'failed', error = ?, updated_at = ? WHERE id = ?",
                    (str(exc)[:500], time.time(), run_id),
                )
        finally:
            with _ACTIVE_CANCELS_LOCK:
                _ACTIVE_RUN_CANCELS.pop(run_id, None)
                _ACTIVE_RUN_TURNS.pop(run_id, None)

    if runnable:
        if run_async:
            threading.Thread(
                target=_run_sequence,
                name=f"megaslot-ab-{run_id[:8]}",
                daemon=True,
            ).start()
        else:
            _run_sequence()
    else:
        with _ACTIVE_CANCELS_LOCK:
            _ACTIVE_RUN_CANCELS.pop(run_id, None)

    return get_ab_run(db, run_id)


def cancel_ab_run(
    db: StudioDB,
    run_id: str,
    *,
    cancel_turn_fn: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Cancel an active A/B run and any currently running arm turn."""
    run = get_ab_run(db, run_id)
    if run["state"] in ("decided", "cancelled"):
        return run
    with _ACTIVE_CANCELS_LOCK:
        ev = _ACTIVE_RUN_CANCELS.get(str(run_id))
        active_chat_id = _ACTIVE_RUN_TURNS.get(str(run_id))
    if ev is not None:
        ev.set()
    if active_chat_id and cancel_turn_fn is not None:
        try:
            cancel_turn_fn(active_chat_id)
        except Exception:
            pass
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute(
            "UPDATE ab_arms SET state = 'cancelled', finished_at = ? WHERE run_id = ? AND state IN ('queued', 'running')",
            (now, str(run_id)),
        )
        conn.execute(
            "UPDATE ab_runs SET state = 'cancelled', updated_at = ? WHERE id = ?",
            (now, str(run_id)),
        )
    return get_ab_run(db, run_id)


def select_ab_winner(db: StudioDB, run_id: str, arm_id: str) -> Dict[str, Any]:
    """Promote the chosen winning arm to a normal chat; archive all losing arms (never delete)."""
    now = time.time()
    with db.write_operation_lock():
        conn = db._get_conn()
        run_row = conn.execute("SELECT * FROM ab_runs WHERE id = ?", (str(run_id),)).fetchone()
        if run_row is None:
            raise ABNotFoundError(f"A/B run not found: {run_id}")
        arms = conn.execute("SELECT * FROM ab_arms WHERE run_id = ?", (str(run_id),)).fetchall()
        winner = next((a for a in arms if str(a["id"]) == str(arm_id)), None)
        if winner is None:
            raise ABNotFoundError(f"A/B arm not found: {arm_id}")
        if not winner["chat_id"]:
            raise ABConflictError("Winner arm has no chat to adopt")

        conn.execute("BEGIN IMMEDIATE")
        try:
            for a in arms:
                cid = a["chat_id"]
                if not cid:
                    continue
                if str(a["id"]) == str(arm_id):
                    conn.execute(
                        "UPDATE chats SET ab_run_id = NULL, archived = 0, updated_at = ? WHERE id = ?",
                        (now, str(cid)),
                    )
                else:
                    conn.execute(
                        "UPDATE chats SET ab_run_id = NULL, archived = 1, updated_at = ? WHERE id = ?",
                        (now, str(cid)),
                    )
            conn.execute(
                "UPDATE ab_runs SET state = 'decided', winner_arm_id = ?, updated_at = ? WHERE id = ?",
                (str(arm_id), now, str(run_id)),
            )
            conn.execute("COMMIT")
        except Exception:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except Exception:
                pass
            raise

    out = get_ab_run(db, run_id)
    out["winner_chat_id"] = str(winner["chat_id"])
    return out
