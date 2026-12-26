"""Read-only in-memory SQLite Table Query Engine for CSV/TSV/XLSX attachments (Block B).

Pure Python 3 standard library (`sqlite3`, `csv`, `xml.etree.ElementTree`, `zipfile`).
Defense-in-depth security:
  - Authorizer allows STRICTLY `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION`
    (blocks PRAGMA, ATTACH, DETACH, INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, etc.)
    plus a minimal allowlist of safe scalar/aggregate functions (denies randomblob,
    zeroblob, printf, load_extension, hex, json_*, and every other unbounded/dangerous
    function by default).
  - `Connection.setlimit` resource caps (length / SQL length / expression depth /
    column count / VDBE ops / LIKE pattern / variable number, ...).
  - Progress handler enforces a hard wall-clock query timeout; CSV/XLSX hydration
    shares a cumulative deadline plus row/cell/byte budgets (before and during load).
  - Output strictly capped at 200 rows and 4,000 characters; every returned
    `content` is always valid JSON (never sliced mid-character), with per-cell and
    metadata UTF-8 byte caps enforced before serialization.
  - Mandatory `taint >= TAINT_ATTACHMENT` (3) propagation so table data can never
    auto-promote into active project memories.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from studio.attachments import _safe_xml_fromstring, _safe_zip_read_entries
from studio.memory_bank import TAINT_ATTACHMENT, clamp_taint

TABULAR_EXTS = frozenset({".csv", ".tsv", ".xlsx"})
MAX_TABLE_ROWS_LOADED = 100_000
MAX_TABLE_COLS = 128
MAX_QUERY_RESULT_ROWS = 200
MAX_QUERY_RESULT_CHARS = 4_000
QUERY_TIMEOUT_SEC = 2.0

# Cumulative hydration budgets (shared across ALL attachments of a chat).
MAX_TOTAL_ROWS_LOADED = 100_000
MAX_TOTAL_CELLS_LOADED = 2_000_000
MAX_TOTAL_CELL_CHARS = 16_000_000
MAX_CELL_CHARS = 8_192
MAX_ATTACHMENT_BLOB_BYTES = 24 * 1024 * 1024
MAX_TOTAL_BLOB_BYTES = 64 * 1024 * 1024
HYDRATION_TIMEOUT_SEC = 8.0
MAX_FETCH_CHARS = 4_000_000

# Output byte caps enforced BEFORE serialization (UTF-8 bytes, never mid-codepoint).
MAX_OUTPUT_CELL_BYTES = 2_000
MAX_OUTPUT_META_BYTES = 400
MAX_OUTPUT_COLNAME_BYTES = 300
MAX_META_COLS = 32
MAX_META_SAMPLE_COLS = 12
MAX_META_CELL_BYTES = 160

# SQLite setlimit resource caps (defense in depth under the authorizer).
SQLITE_LENGTH_LIMIT = 8 * 1024 * 1024
SQLITE_SQL_LENGTH_LIMIT = 50_000
SQLITE_COLUMN_LIMIT = 512
SQLITE_EXPR_DEPTH_LIMIT = 100
SQLITE_COMPOUND_SELECT_LIMIT = 64
SQLITE_FUNCTION_ARG_LIMIT = 64
SQLITE_VARIABLE_NUMBER_LIMIT = 256  # must stay >= MAX_TABLE_COLS (hydration INSERTs)
SQLITE_LIKE_PATTERN_LIMIT = 1_000
SQLITE_VDBE_OP_LIMIT = 10_000_000

TABLE_QUERY_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "table_query",
        "description": (
            "Query attached CSV, TSV, or XLSX spreadsheet files using read-only SQLite SQL "
            "(exact sums, counts, averages, filtering, joins, group-bys, window functions). "
            "Call with action='schema' first to inspect table names, column names, types, and sample rows, "
            "or with action='query' and a SQL SELECT statement."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["schema", "query"],
                    "description": "'schema' to list tables/columns/sample rows, or 'query' to execute a read-only SELECT.",
                    "default": "query",
                },
                "sql": {
                    "type": "string",
                    "description": "Read-only SQLite SELECT (or WITH ... SELECT) statement when action='query'.",
                },
                "max_rows": {
                    "type": "integer",
                    "description": "Maximum rows to return (1-200, default 50).",
                    "default": 50,
                },
            },
            "required": ["action"],
        },
    },
}

CANONICAL_TABLE_TOOLS: List[Dict[str, Any]] = [TABLE_QUERY_SCHEMA]
TABLE_TOOL_NAMES = frozenset({"table_query"})

_IDENT_BAD_RE = re.compile(r"[^A-Za-z0-9_]+")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_GERMAN_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})*,\d+$|^[+-]?\d+,\d+$")
_COL_LETTERS_RE = re.compile(r"^([A-Za-z]+)")


def is_tabular_filename(filename: str) -> bool:
    return Path(str(filename or "")).suffix.lower() in TABULAR_EXTS


def _safe_sql_ident(raw: str, fallback: str) -> str:
    s = _IDENT_BAD_RE.sub("_", str(raw or "").strip()).strip("_").lower()
    if not s or s[0].isdigit():
        s = f"{fallback}_{s}" if s else fallback
    return s[:48]


def _dedup_column_names(raw_headers: Sequence[str], num_cols: int) -> List[str]:
    used: Set[str] = set()
    out: List[str] = []
    for i in range(num_cols):
        raw = str(raw_headers[i]) if i < len(raw_headers) else ""
        base = _safe_sql_ident(raw, f"col_{i + 1}")
        cand = base
        suffix = 2
        while cand in used:
            cand = f"{base[:44]}_{suffix}"
            suffix += 1
        used.add(cand)
        out.append(cand)
    return out


def _coerce_cell(raw: Any) -> Any:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if len(s) > MAX_CELL_CHARS:
        # Huge cell: cap immediately, skip numeric coercion entirely.
        return s[:MAX_CELL_CHARS]
    if len(s) > 256:
        # No in-range number is this long; keep as (bounded) text, skip regex cost.
        return s
    # Preserve leading-zero codes (e.g. postal codes '01067', IDs '0042') as TEXT!
    if len(s) >= 2 and s[0] == "0" and s[1].isdigit():
        return s
    if _INT_RE.match(s):
        try:
            v = int(s)
            if -(2**62) <= v <= (2**62):
                return v
        except ValueError:
            pass
    if _FLOAT_RE.match(s):
        try:
            v = float(s)
            if math.isfinite(v):
                return v
        except ValueError:
            pass
    if _GERMAN_NUM_RE.match(s):
        try:
            v = float(s.replace(".", "").replace(",", "."))
            if math.isfinite(v):
                return v
        except ValueError:
            pass
    return s


def _infer_col_types(rows: Sequence[Sequence[Any]], num_cols: int) -> List[str]:
    types: List[str] = []
    sample = rows[:500]
    for ci in range(num_cols):
        saw_int = False
        saw_real = False
        saw_text = False
        for row in sample:
            val = row[ci] if ci < len(row) else None
            if val is None:
                continue
            if isinstance(val, int) and not isinstance(val, bool):
                saw_int = True
            elif isinstance(val, float):
                saw_real = True
            else:
                saw_text = True
                break
        if saw_text:
            types.append("TEXT")
        elif saw_real:
            types.append("REAL")
        elif saw_int:
            types.append("INTEGER")
        else:
            types.append("TEXT")
    return types


class _LoadBudget:
    """Cumulative row/cell/char/deadline budget shared across all hydrated attachments."""

    __slots__ = ("deadline", "rows", "cells", "chars", "exhausted")

    def __init__(self, deadline: float) -> None:
        self.deadline = float(deadline)
        self.rows = 0
        self.cells = 0
        self.chars = 0
        self.exhausted = False

    def time_exceeded(self) -> bool:
        if time.monotonic() > self.deadline:
            self.exhausted = True
        return self.exhausted

    def allow_row(self, n_cells: int, n_chars: int) -> bool:
        """Account one parsed row; return False once any cumulative budget is exhausted."""
        if self.exhausted:
            return False
        self.rows += 1
        self.cells += max(0, int(n_cells))
        self.chars += max(0, int(n_chars))
        if (
            self.rows > MAX_TOTAL_ROWS_LOADED
            or self.cells > MAX_TOTAL_CELLS_LOADED
            or self.chars > MAX_TOTAL_CELL_CHARS
            or time.monotonic() > self.deadline
        ):
            self.exhausted = True
            return False
        return True


def _parse_csv_tables(
    filename: str,
    blob: bytes,
    budget: Optional[_LoadBudget] = None,
) -> List[Tuple[str, List[str], List[List[Any]]]]:
    try:
        text = blob.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = blob.decode("latin-1", errors="replace")
    ext = Path(filename).suffix.lower()
    if ext == ".tsv":
        delim = "\t"
    else:
        sample = text[:8192]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delim = dialect.delimiter
        except csv.Error:
            delim = ";" if sample.count(";") > sample.count(",") else ","

    reader = csv.reader(io.StringIO(text), delimiter=delim)
    raw_rows: List[List[str]] = []
    for row in reader:
        if not any(cell.strip() for cell in row):
            continue
        if budget is not None and not budget.allow_row(len(row), sum(len(c) for c in row)):
            break
        raw_rows.append(row[:MAX_TABLE_COLS])
        if len(raw_rows) >= MAX_TABLE_ROWS_LOADED + 1:
            break
    if not raw_rows:
        return []
    header = raw_rows[0]
    body = raw_rows[1:]
    num_cols = max([len(header)] + [len(r) for r in body[:200]])
    num_cols = max(1, min(MAX_TABLE_COLS, num_cols))
    cols = _dedup_column_names(header, num_cols)
    typed_rows: List[List[Any]] = []
    for r in body:
        padded = list(r[:num_cols]) + [""] * max(0, num_cols - len(r))
        typed_rows.append([_coerce_cell(c) for c in padded])
    stem = _safe_sql_ident(Path(filename).stem, "sheet")
    return [(stem, cols, typed_rows)]


def _col_ref_to_idx(ref: str) -> int:
    m = _COL_LETTERS_RE.match(ref or "")
    if not m:
        return -1
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _parse_xlsx_tables(
    filename: str,
    blob: bytes,
    budget: Optional[_LoadBudget] = None,
) -> List[Tuple[str, List[str], List[List[Any]]]]:
    entries = _safe_zip_read_entries(
        blob,
        lambda n: (
            n == "xl/sharedStrings.xml"
            or n == "xl/workbook.xml"
            or (n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        ),
    )
    shared_strings: List[str] = []
    if "xl/sharedStrings.xml" in entries:
        ss_root = _safe_xml_fromstring(entries["xl/sharedStrings.xml"])
        for si in ss_root.iter():
            if si.tag.endswith("}si") or si.tag == "si":
                parts = [t.text for t in si.iter() if (t.tag.endswith("}t") or t.tag == "t") and t.text]
                shared_strings.append("".join(parts))

    sheet_titles: List[str] = []
    if "xl/workbook.xml" in entries:
        try:
            wb_root = _safe_xml_fromstring(entries["xl/workbook.xml"])
            for sh in wb_root.iter():
                if sh.tag.endswith("}sheet") or sh.tag == "sheet":
                    nm = sh.attrib.get("name") or ""
                    if nm:
                        sheet_titles.append(nm)
        except ValueError:
            pass

    sheet_names = sorted(
        k for k in entries if k.startswith("xl/worksheets/sheet") and k.endswith(".xml")
    )
    stem = _safe_sql_ident(Path(filename).stem, "xlsx")
    tables: List[Tuple[str, List[str], List[List[Any]]]] = []

    for s_idx, sname in enumerate(sheet_names):
        if budget is not None and budget.exhausted:
            break
        root = _safe_xml_fromstring(entries[sname])
        raw_rows: List[List[str]] = []
        for row_el in root.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            row_map: Dict[int, str] = {}
            next_col = 0
            for cell in row_el:
                if not (cell.tag.endswith("}c") or cell.tag == "c"):
                    continue
                c_idx = _col_ref_to_idx(cell.attrib.get("r", ""))
                if c_idx < 0:
                    c_idx = next_col
                next_col = c_idx + 1
                if c_idx >= MAX_TABLE_COLS:
                    continue
                c_type = cell.attrib.get("t", "")
                val = ""
                if c_type == "s":
                    for ch in cell:
                        if (ch.tag.endswith("}v") or ch.tag == "v") and ch.text and ch.text.isdigit():
                            idx_ss = int(ch.text)
                            if 0 <= idx_ss < len(shared_strings):
                                val = shared_strings[idx_ss]
                elif c_type == "inlineStr":
                    val = "".join(t.text for t in cell.iter() if (t.tag.endswith("}t") or t.tag == "t") and t.text)
                else:
                    for ch in cell:
                        if (ch.tag.endswith("}v") or ch.tag == "v") and ch.text:
                            val = ch.text
                if val.strip():
                    row_map[c_idx] = val.strip()
            if row_map:
                width = min(MAX_TABLE_COLS, max(row_map.keys()) + 1)
                row_vals = [row_map.get(i, "") for i in range(width)]
                if budget is not None and not budget.allow_row(width, sum(len(v) for v in row_vals)):
                    break
                raw_rows.append(row_vals)
            if len(raw_rows) >= MAX_TABLE_ROWS_LOADED + 1:
                break

        if not raw_rows:
            continue
        header = raw_rows[0]
        body = raw_rows[1:]
        num_cols = max([len(header)] + [len(r) for r in body[:200]])
        num_cols = max(1, min(MAX_TABLE_COLS, num_cols))
        cols = _dedup_column_names(header, num_cols)
        typed_rows: List[List[Any]] = []
        for r in body:
            padded = list(r[:num_cols]) + [""] * max(0, num_cols - len(r))
            typed_rows.append([_coerce_cell(c) for c in padded])
        sh_lbl = sheet_titles[s_idx] if s_idx < len(sheet_titles) else f"s{s_idx + 1}"
        tname = stem if len(sheet_names) == 1 else _safe_sql_ident(f"{stem}_{sh_lbl}", f"{stem}_s{s_idx + 1}")
        tables.append((tname, cols, typed_rows))
    return tables


# Minimal allowlist of safe, bounded scalar/aggregate/window functions for read-only
# SELECT queries. EVERYTHING else is denied by default — including randomblob, zeroblob,
# printf/format, hex, quote, random, char, load_extension, sqlite_*, fts3_tokenizer,
# readfile/writefile, json_* and connection-state functions (changes/last_insert_rowid).
_ALLOWED_QUERY_FUNCTIONS: frozenset = frozenset(
    {
        # Aggregates (SUM / COUNT / GROUP BY behavior)
        "sum", "count", "avg", "total", "min", "max", "group_concat",
        # Window functions
        "row_number", "rank", "dense_rank", "percent_rank", "cume_dist", "ntile",
        "lag", "lead", "first_value", "last_value", "nth_value",
        # Null handling / inspection
        "coalesce", "ifnull", "nullif", "typeof", "length", "iif",
        # Text scalars (output bounded by input size)
        "lower", "upper", "substr", "substring", "trim", "ltrim", "rtrim",
        "replace", "instr", "concat", "concat_ws", "like", "glob",
        # Numeric scalars (bounded)
        "abs", "round", "ceil", "ceiling", "floor", "sign", "mod",
        "sqrt", "pow", "power", "exp", "ln", "log", "log10", "log2",
        # Date/time scalars (bounded)
        "date", "time", "datetime", "julianday", "unixepoch", "strftime", "timediff",
    }
)


def _make_read_only_authorizer() -> Callable[..., int]:
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed.add(sqlite3.SQLITE_RECURSIVE)

    def _auth(action_code: int, arg1: Any, arg2: Any, db_name: Any, trigger_name: Any) -> int:
        if action_code not in allowed:
            return sqlite3.SQLITE_DENY
        if action_code == sqlite3.SQLITE_FUNCTION:
            fn = str(arg2 or "").strip().lower()
            if fn not in _ALLOWED_QUERY_FUNCTIONS:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return _auth


def _apply_sqlite_limits(conn: sqlite3.Connection) -> None:
    """Apply defense-in-depth SQLite resource limits (best-effort per category)."""
    if not hasattr(conn, "setlimit"):
        return
    limits = (
        ("SQLITE_LIMIT_LENGTH", SQLITE_LENGTH_LIMIT),
        ("SQLITE_LIMIT_SQL_LENGTH", SQLITE_SQL_LENGTH_LIMIT),
        ("SQLITE_LIMIT_COLUMN", SQLITE_COLUMN_LIMIT),
        ("SQLITE_LIMIT_EXPR_DEPTH", SQLITE_EXPR_DEPTH_LIMIT),
        ("SQLITE_LIMIT_LENGTH", 1 * 1024 * 1024),
        ("SQLITE_LIMIT_COMPOUND_SELECT", SQLITE_COMPOUND_SELECT_LIMIT),
        ("SQLITE_LIMIT_FUNCTION_ARG", SQLITE_FUNCTION_ARG_LIMIT),
        ("SQLITE_LIMIT_VARIABLE_NUMBER", SQLITE_VARIABLE_NUMBER_LIMIT),
        ("SQLITE_LIMIT_LIKE_PATTERN_LENGTH", SQLITE_LIKE_PATTERN_LIMIT),
        ("SQLITE_LIMIT_VDBE_OP", SQLITE_VDBE_OP_LIMIT),
        ("SQLITE_LIMIT_ATTACHED", 0),
        ("SQLITE_LIMIT_WORKER_THREADS", 0),
    )
    for name, value in limits:
        cat = getattr(sqlite3, name, None)
        if cat is None:
            continue
        try:
            conn.setlimit(cat, int(value))
        except Exception:
            pass


def _load_chat_tables_into_sqlite(
    db: Any,
    chat_id: str,
    deadline: Optional[float] = None,
) -> Tuple[sqlite3.Connection, List[Dict[str, Any]], int, str]:
    """Hydrate all CSV/TSV/XLSX attachments for `chat_id` into a fresh `:memory:` SQLite DB.

    Runs under a cumulative deadline plus row/cell/char/byte budgets (checked before
    each attachment and during parsing). Blob byte budgets are enforced twice: a
    preflight on declared `size_bytes` metadata BEFORE `get_attachment` (so oversized
    blobs are never allocated) and post-read actual-length checks as defense in depth.
    Returns `(conn, meta_tables, taint, load_note)`; `load_note` is non-empty when the
    budget forced a partial/skipped load.
    """
    att_rows = db.list_tabular_attachments_for_chat(chat_id)
    conn = sqlite3.connect(":memory:", timeout=2.0)
    _apply_sqlite_limits(conn)
    used_tnames: Set[str] = set()
    meta_tables: List[Dict[str, Any]] = []
    max_taint = TAINT_ATTACHMENT
    budget = _LoadBudget(deadline if deadline is not None else (time.monotonic() + HYDRATION_TIMEOUT_SEC))
    total_blob_bytes = 0  # actual bytes read (post-read accounting)
    declared_total_bytes = 0  # declared size_bytes of attachments accepted for reading
    load_note = ""

    for att in att_rows:
        if budget.time_exceeded():
            load_note = "Load budget (rows/cells/time) exhausted; remaining attachments not loaded."
            break
        fname = str(att.get("filename") or "")
        ext = Path(fname).suffix.lower()
        if ext not in TABULAR_EXTS:
            continue
        # Preflight BEFORE any blob allocation: use declared metadata size when present.
        declared_raw = att.get("size_bytes")
        try:
            declared_bytes = int(declared_raw) if declared_raw is not None else -1
        except (TypeError, ValueError):
            declared_bytes = -1
        if declared_bytes > MAX_ATTACHMENT_BLOB_BYTES:
            load_note = f"Skipped oversized attachment {fname!r} (declared size exceeds per-file byte budget)."
            continue
        if declared_bytes >= 0 and declared_total_bytes + declared_bytes > MAX_TOTAL_BLOB_BYTES:
            load_note = "Cumulative attachment byte budget exhausted (declared sizes); remaining attachments not loaded."
            break
        hyd = db.get_attachment(str(att["id"]), include_blob=True)
        if not hyd or not hyd.get("blob"):
            continue
        blob = bytes(hyd["blob"])
        # Defense in depth: actual length checks (metadata may be missing or incorrect).
        if len(blob) > MAX_ATTACHMENT_BLOB_BYTES:
            load_note = f"Skipped oversized attachment {fname!r} (per-file byte budget)."
            continue
        if total_blob_bytes + len(blob) > MAX_TOTAL_BLOB_BYTES:
            load_note = "Cumulative attachment byte budget exhausted; remaining attachments not loaded."
            break
        total_blob_bytes += len(blob)
        if declared_bytes >= 0:
            declared_total_bytes += declared_bytes
        try:
            parsed = (
                _parse_xlsx_tables(fname, blob, budget=budget)
                if ext == ".xlsx"
                else _parse_csv_tables(fname, blob, budget=budget)
            )
        except Exception:
            continue
        for raw_tname, cols, rows in parsed:
            tname = raw_tname
            suffix = 2
            while tname in used_tnames:
                tname = f"{raw_tname[:44]}_{suffix}"
                suffix += 1
            col_types = _infer_col_types(rows, len(cols))
            col_defs = ", ".join(f'"{c}" {tp}' for c, tp in zip(cols, col_types))
            created_ok = False
            try:
                conn.execute(f'CREATE TABLE "{tname}" ({col_defs})')
                created_ok = True
                if rows:
                    placeholders = ", ".join("?" for _ in cols)
                    conn.executemany(f'INSERT INTO "{tname}" VALUES ({placeholders})', rows)
            except Exception as tbl_exc:
                # Only DROP if our own CREATE succeeded (never clobber an already-loaded table!).
                if created_ok:
                    try:
                        conn.execute(f'DROP TABLE IF EXISTS "{tname}"')
                    except Exception:
                        pass
                if not load_note:
                    load_note = f"Skipped table {tname!r} from {fname!r}: {tbl_exc}"
                continue
            used_tnames.add(tname)
            sample_rows = [
                {cols[i]: r[i] for i in range(len(cols))}
                for r in rows[:3]
            ]
            meta_tables.append(
                {
                    "table": tname,
                    "source_file": fname,
                    "row_count": len(rows),
                    "columns": [{"name": c, "type": tp} for c, tp in zip(cols, col_types)],
                    "sample_rows": sample_rows,
                }
            )
    conn.commit()
    return conn, meta_tables, clamp_taint(max_taint), load_note


def _truncate_utf8(s: str, max_bytes: int) -> str:
    """Truncate to at most `max_bytes` UTF-8 bytes without splitting a code point."""
    raw = s.encode("utf-8", "replace")
    if len(raw) <= max_bytes:
        return s
    return raw[:max_bytes].decode("utf-8", "ignore")


def _sanitize_value(v: Any, max_bytes: int) -> Any:
    """Make a SQLite result value JSON-safe and byte-bounded (valid JSON guaranteed)."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return _truncate_utf8(str(v), max_bytes)


def _sanitize_table_meta(t: Dict[str, Any], *, include_samples: bool) -> Dict[str, Any]:
    """Byte-cap schema metadata (names, source file, columns, sample cells) pre-serialization."""
    cols = t.get("columns") or []
    cols_out = [
        {
            "name": _truncate_utf8(str(c.get("name") or ""), MAX_OUTPUT_COLNAME_BYTES),
            "type": _truncate_utf8(str(c.get("type") or ""), 32),
        }
        for c in cols[:MAX_META_COLS]
        if isinstance(c, dict)
    ]
    out: Dict[str, Any] = {
        "table": _truncate_utf8(str(t.get("table") or ""), MAX_OUTPUT_META_BYTES),
        "source_file": _truncate_utf8(str(t.get("source_file") or ""), MAX_OUTPUT_META_BYTES),
        "row_count": int(t.get("row_count") or 0),
        "columns": cols_out,
    }
    if len(cols) > MAX_META_COLS:
        out["columns_truncated"] = True
    if include_samples:
        samples: List[Dict[str, Any]] = []
        for r in (t.get("sample_rows") or [])[:3]:
            if not isinstance(r, dict):
                continue
            row_out: Dict[str, Any] = {}
            for i, (k, v) in enumerate(r.items()):
                if i >= MAX_META_SAMPLE_COLS:
                    break
                row_out[_truncate_utf8(str(k), MAX_OUTPUT_COLNAME_BYTES)] = _sanitize_value(v, MAX_META_CELL_BYTES)
            samples.append(row_out)
        out["sample_rows"] = samples
    return out


def _schema_content_text(tables_meta: List[Dict[str, Any]], load_note: str = "") -> str:
    """Serialize schema metadata to VALID JSON within the char cap, shrinking structurally.

    Never slices a serialized string mid-character: candidates are rebuilt as objects
    and re-serialized until they fit.
    """
    cap = MAX_QUERY_RESULT_CHARS

    def _wrap(tables: List[Dict[str, Any]], truncated: bool, indent: Optional[int]) -> str:
        obj: Dict[str, Any] = {"tables": tables}
        if truncated:
            obj["truncated"] = True
        if load_note:
            obj["load_note"] = _truncate_utf8(load_note, MAX_OUTPUT_META_BYTES)
        return json.dumps(obj, ensure_ascii=False, indent=indent)

    # Level 0: full sanitized metadata with sample rows (pretty-printed, as before).
    tables = [_sanitize_table_meta(t, include_samples=True) for t in tables_meta]
    text = _wrap(tables, False, 2)
    if len(text) <= cap:
        return text
    # Level 1: drop sample rows.
    tables = [_sanitize_table_meta(t, include_samples=False) for t in tables_meta]
    text = _wrap(tables, True, None)
    # Level 2: drop tables from the end until the payload fits.
    while len(text) > cap and tables:
        tables.pop()
        text = _wrap(tables, True, None)
    if len(text) > cap:
        # Final guarantee: minimal, always-valid payload.
        text = json.dumps({"tables": [], "truncated": True}, ensure_ascii=False)
    return text


def _query_content_text(
    col_names: List[str],
    rows: List[List[Any]],
    truncated: bool,
    load_note: str = "",
) -> Tuple[str, int]:
    """Serialize query rows to VALID JSON within the char cap; returns (text, row_count).

    Shrinks structurally (drop rows, then columns) — never slices serialized JSON.
    """
    cap = MAX_QUERY_RESULT_CHARS
    cols = [_truncate_utf8(str(c), MAX_OUTPUT_COLNAME_BYTES) for c in col_names]

    def _build(rs: List[List[Any]], trunc: bool, use_cols: List[str]) -> str:
        obj: Dict[str, Any] = {
            "columns": use_cols,
            "row_count": len(rs),
            "truncated": trunc,
            "rows": rs,
        }
        if load_note:
            obj["load_note"] = _truncate_utf8(load_note, MAX_OUTPUT_META_BYTES)
        return json.dumps(obj, ensure_ascii=False)

    text = _build(rows, truncated, cols)
    if len(text) <= cap:
        return text, len(rows)
    # Drop rows from the end until the payload fits.
    kept = list(rows)
    while kept and len(text) > cap:
        kept.pop()
        text = _build(kept, True, cols)
    if len(text) <= cap:
        return text, len(kept)
    # Even the header is too large: halve the column list until it fits.
    n_cols = len(cols)
    while n_cols > 0 and len(text) > cap:
        n_cols //= 2
        text = _build([], True, cols[:n_cols])
    if len(text) > cap:
        text = json.dumps({"columns": [], "row_count": 0, "truncated": True, "rows": []}, ensure_ascii=False)
    return text, 0


def execute_table_query(
    db: Any,
    arguments: Dict[str, Any],
    *,
    chat_id: str,
    timeout_s: float = QUERY_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """Execute read-only SQLite schema inspection or SELECT over attached CSV/TSV/XLSX files."""
    action = str(arguments.get("action") or "query").strip().lower()
    if action not in ("schema", "query"):
        action = "query"
    sql = str(arguments.get("sql") or "").strip()
    if action == "query" and not sql:
        action = "schema"

    max_rows_raw = arguments.get("max_rows", 50)
    try:
        max_rows = max(1, min(MAX_QUERY_RESULT_ROWS, int(max_rows_raw if max_rows_raw is not None else 50)))
    except (TypeError, ValueError):
        max_rows = 50

    conn: Optional[sqlite3.Connection] = None
    call_start = time.monotonic()
    try:
        query_budget_s = max(0.1, float(timeout_s))
        # Cumulative ceiling for the WHOLE call: hydration (<= HYDRATION_TIMEOUT_SEC) + query.
        call_deadline = call_start + HYDRATION_TIMEOUT_SEC + query_budget_s
        conn, tables_meta, taint, load_note = _load_chat_tables_into_sqlite(
            db,
            chat_id,
            deadline=min(call_deadline, call_start + HYDRATION_TIMEOUT_SEC),
        )
        if not tables_meta:
            msg = load_note or "No CSV, TSV, or XLSX files attached to this chat."
            return {
                "ok": False,
                "provider": "local_table",
                "provider_label": "Table SQL",
                "tool": "table_query",
                "error": msg,
                "content": json.dumps({"error": msg}),
                "urls": [],
                "taint": TAINT_ATTACHMENT,
            }

        if action == "schema":
            text = _schema_content_text(tables_meta, load_note)
            return {
                "ok": True,
                "provider": "local_table",
                "provider_label": "Table SQL",
                "tool": "table_query",
                "content": text,
                "count": len(tables_meta),
                "urls": [],
                "taint": taint,
            }

        # Strict read-only enforcement: single SELECT / WITH statement + SQLite authorizer + progress timeout!
        cleaned_sql = sql.rstrip().rstrip(";").strip()
        if ";" in cleaned_sql:
            # Allow semicolons only inside quoted string literals; reject naive multi-statements cleanly.
            stripped_lits = re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", "", cleaned_sql)
            if ";" in stripped_lits:
                raise ValueError("Only a single read-only SELECT statement is allowed.")

        conn.set_authorizer(_make_read_only_authorizer())
        rem_query_s = max(0.05, min(query_budget_s, call_deadline - time.monotonic()))
        query_deadline = time.monotonic() + rem_query_s

        def _progress_cb() -> int:
            return 1 if time.monotonic() > query_deadline else 0

        conn.set_progress_handler(_progress_cb, 10_000)
        # Hard C-level interrupt timer so single-opcode builtins like instr() on large strings
        # cannot outlive the 2.0s query timeout (Opus P2).
        interrupt_timer = threading.Timer(rem_query_s, conn.interrupt)
        interrupt_timer.daemon = True
        interrupt_timer.start()
        try:
            cur = conn.execute(cleaned_sql)
            col_names = [d[0] for d in (cur.description or [])]
            # Fetch row-by-row under a cumulative char budget — never materialize unbounded rows.
            fetched: List[List[Any]] = []
            fetch_chars = 0
            hit_fetch_budget = False
            while len(fetched) < max_rows + 1:
                row = cur.fetchone()
                if row is None:
                    break
                fetched.append(list(row))
                fetch_chars += sum(len(v) if isinstance(v, (str, bytes)) else 0 for v in row)
                if fetch_chars > MAX_FETCH_CHARS:
                    hit_fetch_budget = True
                    break
        finally:
            interrupt_timer.cancel()
        truncated_rows = hit_fetch_budget or len(fetched) > max_rows
        rows_out = fetched[:max_rows]
        # Enforce per-cell byte caps BEFORE serialization (valid JSON guaranteed).
        rows_sanitized = [
            [_sanitize_value(v, MAX_OUTPUT_CELL_BYTES) for v in r] for r in rows_out
        ]
        text, row_count = _query_content_text(col_names, rows_sanitized, truncated_rows, load_note)

        return {
            "ok": True,
            "provider": "local_table",
            "provider_label": "Table SQL",
            "tool": "table_query",
            "content": text,
            "count": row_count,
            "urls": [],
            "taint": taint,
        }
    except sqlite3.OperationalError as exc:
        msg = "Query timed out (2.0s limit exceeded)" if "interrupted" in str(exc).lower() else str(exc)
        return {
            "ok": False,
            "provider": "local_table",
            "provider_label": "Table SQL",
            "tool": "table_query",
            "error": msg,
            "content": json.dumps({"error": msg}),
            "urls": [],
            "taint": TAINT_ATTACHMENT,
        }
    except Exception as exc:
        return {
            "ok": False,
            "provider": "local_table",
            "provider_label": "Table SQL",
            "tool": "table_query",
            "error": str(exc),
            "content": json.dumps({"error": str(exc)}),
            "urls": [],
            "taint": TAINT_ATTACHMENT,
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
