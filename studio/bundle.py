"""Full DB Snapshot Backup/Restore (4A) & Portable Chat/Project Bundles (4B).

Zero external dependencies — Python 3 stdlib only.

Security guarantees:
- Strict ZIP validation: rejects zip-slip (`..`, absolute/drive paths, backslashes),
  symlinks, duplicate entry names, excessive entry count, excessive uncompressed size,
  and zip-bomb compression ratios. Never calls `extractall()`.
- Online SQLite Backup API (`conn.backup(...)`) + `PRAGMA integrity_check` +
  required-table check + unexpected-trigger check before atomic DB swap.
- Pre-restore safety `.bak` copy with automatic rollback if swap/open fails.
- Portable `.zip` bundles (`megaslot-bundle-v1`) carry SHA-256 checksums per entry
  and HMAC-SHA256 signatures tied to a local installation key (never exported!).
- Foreign / unsigned bundles and legacy `megaslot-studio-chat-v1` JSON imports are
  treated as untrusted: taint >= 3, epochs discarded, memories imported as `proposed`,
  web/compute tool flags forced off, mounted folders and approved URLs always cleared.
- API keys / secrets are never included in backups or bundles.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .db import StudioDB
from .memory_bank import clamp_taint

BACKUP_FORMAT = "megaslot-backup-v1"
BUNDLE_FORMAT = "megaslot-bundle-v1"
LEGACY_CHAT_FORMAT = "megaslot-studio-chat-v1"

MAX_ZIP_ENTRIES = 4096
MAX_ENTRY_BYTES = 256 * 1024 * 1024       # 256 MiB per entry
MAX_TOTAL_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024  # 1 GiB total
MAX_COMPRESSION_RATIO = 100.0
MAX_JSON_IMPORT_BYTES = 16 * 1024 * 1024  # 16 MiB JSON cap
DEFAULT_KEEP_BACKUPS = 7

REQUIRED_DB_TABLES = frozenset(
    {"projects", "chats", "messages", "message_versions", "attachments", "memories"}
)
ALLOWED_DB_TRIGGERS = frozenset({"corpus_chunks_ad", "messages_ad", "memories_ad"})
STUDIO_SETTINGS_ALLOWLIST = frozenset(
    {
        "context_prefs",
        "system_prompt_global",
        "job_queue",
        "ui_prefs",
        "archive_profile",
        "default_web_mode",
    }
)
_SECRET_KEY_SUBSTRINGS = ("api_key", "apikey", "token", "secret", "password", "credential", "bearer", "authorization")
_SAFE_BACKUP_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.(zip|db)$")
_SAFE_ARC_NAME_RE = re.compile(r"^archives/(chats|drafts)/[A-Za-z0-9_-]+\.msarc$")
_SAFE_BUNDLE_ENTRY_RE = re.compile(r"^(manifest\.json|data/[A-Za-z0-9_.-]+\.(json|jsonl)|blobs/[0-9a-f]{64})$")


class BundleError(Exception):
    """Base error for backup/restore/bundle operations."""


class BundleNotFoundError(BundleError):
    """Raised when a backup/chat/project does not exist (HTTP 404)."""


class BundleValidationError(BundleError):
    """Raised on corrupt or invalid backup/bundle input (HTTP 400)."""


class BundleSecurityError(BundleError):
    """Raised on zip-slip, zip-bomb, bad trigger, or checksum mismatch (HTTP 400)."""


class BundleConflictError(BundleError):
    """Raised when active turn/compaction blocks restore or backup (HTTP 409)."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_secret_setting_key(key: str) -> bool:
    low = str(key or "").strip().lower()
    return any(tok in low for tok in _SECRET_KEY_SUBSTRINGS)


def _backups_dir(db: StudioDB) -> Path:
    d = Path(db.archive_store.archive_dir) / "backups"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_or_create_install_key(db: StudioDB) -> bytes:
    """Return local 32-byte HMAC key (stored beside archives, NEVER exported in bundles)."""
    key_path = Path(db.archive_store.archive_dir) / ".install_key"
    try:
        if key_path.is_file():
            raw = key_path.read_text(encoding="utf-8").strip()
            if len(raw) >= 32:
                return bytes.fromhex(raw)
    except Exception:
        pass
    key_bytes = secrets.token_bytes(32)
    try:
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.write_text(key_bytes.hex(), encoding="utf-8")
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass
    except Exception:
        pass
    return key_bytes


def _sign_manifest(db: StudioDB, manifest_without_sig: Dict[str, Any]) -> str:
    key = _get_or_create_install_key(db)
    canonical = json.dumps(manifest_without_sig, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hmac.new(key, canonical, hashlib.sha256).hexdigest()


def _verify_manifest_signature(db: StudioDB, manifest: Dict[str, Any]) -> bool:
    sig = str(manifest.get("hmac_sha256") or "").strip()
    if not sig:
        return False
    body = {k: v for k, v in manifest.items() if k != "hmac_sha256"}
    expected = _sign_manifest(db, body)
    return hmac.compare_digest(sig, expected)


def _validate_zip_member_name(name: str) -> str:
    if not name or "\x00" in name:
        raise BundleSecurityError("ZIP entry contains empty or NUL name")
    if "\\" in name:
        raise BundleSecurityError(f"ZIP entry uses backslash path: {name!r}")
    if name.startswith("/") or name.startswith("~"):
        raise BundleSecurityError(f"ZIP entry uses absolute path: {name!r}")
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        raise BundleSecurityError(f"ZIP entry uses drive letter path: {name!r}")
    parts = name.split("/")
    for p in parts:
        if p in ("", ".", ".."):
            raise BundleSecurityError(f"ZIP entry contains unsafe path segment: {name!r}")
    return name


def _safe_zip_infos(
    zf: zipfile.ZipFile,
    *,
    allowed_name_fn: Callable[[str], bool],
    max_entries: int = MAX_ZIP_ENTRIES,
    max_entry_bytes: int = MAX_ENTRY_BYTES,
    max_total_bytes: int = MAX_TOTAL_UNCOMPRESSED_BYTES,
    max_ratio: float = MAX_COMPRESSION_RATIO,
) -> List[zipfile.ZipInfo]:
    infos = zf.infolist()
    if len(infos) > max_entries:
        raise BundleSecurityError(f"ZIP exceeds max entry count ({max_entries})")
    seen: Set[str] = set()
    total_uncomp = 0
    valid: List[zipfile.ZipInfo] = []
    for info in infos:
        name = _validate_zip_member_name(info.filename)
        if name in seen:
            raise BundleSecurityError(f"ZIP contains duplicate entry: {name!r}")
        seen.add(name)
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise BundleSecurityError(f"ZIP contains forbidden symlink: {name!r}")
        if info.is_dir():
            raise BundleSecurityError(f"ZIP contains unexpected directory entry: {name!r}")
        if not allowed_name_fn(name):
            raise BundleSecurityError(f"ZIP contains disallowed entry name: {name!r}")
        fsize = int(info.file_size or 0)
        csize = int(info.compress_size or 0)
        if fsize < 0 or fsize > max_entry_bytes:
            raise BundleSecurityError(f"ZIP entry exceeds max size: {name!r}")
        total_uncomp += fsize
        if total_uncomp > max_total_bytes:
            raise BundleSecurityError("ZIP exceeds max total uncompressed size")
        if fsize > 65536 and csize > 0 and (float(fsize) / float(csize)) > max_ratio:
            raise BundleSecurityError(f"ZIP entry compression ratio exceeds limit (zip-bomb guard): {name!r}")
        valid.append(info)
    return valid


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int = MAX_ENTRY_BYTES) -> bytes:
    buf = io.BytesIO()
    total = 0
    with zf.open(info, "r") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise BundleSecurityError(f"ZIP entry exceeded byte cap during decompression: {info.filename!r}")
            buf.write(chunk)
    return buf.getvalue()


def _validate_sqlite_file(db_path: Path) -> Dict[str, Any]:
    """Validate SQLite integrity, required tables, and reject unknown triggers."""
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        integ = conn.execute("PRAGMA integrity_check;").fetchall()
        msgs = [str(r[0]) for r in integ]
        if msgs != ["ok"]:
            raise BundleSecurityError(f"SQLite integrity_check failed: {'; '.join(msgs[:5])}")

        tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        missing = sorted(REQUIRED_DB_TABLES - tables)
        if missing:
            raise BundleValidationError(f"SQLite DB missing required tables: {', '.join(missing)}")

        triggers = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
        }
        unknown_triggers = sorted(triggers - ALLOWED_DB_TRIGGERS)
        if unknown_triggers:
            raise BundleSecurityError(f"SQLite DB contains unexpected trigger(s): {', '.join(unknown_triggers)}")

        counts: Dict[str, int] = {}
        for tbl in sorted(REQUIRED_DB_TABLES):
            counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return {"integrity": "ok", "counts": counts}
    finally:
        conn.close()


def _safe_filename_slug(text: str, fallback: str, ext: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (text or "").strip()).strip("-._")
    if not slug:
        slug = fallback
    return f"{slug[:60]}.{ext}"


def _jsonl_bytes(rows: Sequence[Dict[str, Any]]) -> bytes:
    if not rows:
        return b""
    lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _parse_jsonl(raw: bytes) -> List[Dict[str, Any]]:
    if not raw:
        return []
    out: List[Dict[str, Any]] = []
    for line in raw.decode("utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise BundleValidationError("JSONL entry must be an object")
        out.append(obj)
    return out


def _strip_setting_secrets(db: StudioDB, conn: sqlite3.Connection) -> None:
    """Remove non-allowlisted or secret-looking keys from a backup snapshot DB."""
    try:
        rows = conn.execute("SELECT key FROM studio_settings").fetchall()
        for r in rows:
            k = str(r[0])
            if _is_secret_setting_key(k) or k not in STUDIO_SETTINGS_ALLOWLIST:
                conn.execute("DELETE FROM studio_settings WHERE key = ?", (k,))
    except sqlite3.OperationalError:
        pass


# ---------------------------------------------------------------------------
# 4A: Full DB Snapshot Backup & Safe Atomic Restore
# ---------------------------------------------------------------------------


def create_full_backup(
    db: StudioDB,
    *,
    has_active_turn_fn: Optional[Callable[[], bool]] = None,
    is_compacting_fn: Optional[Callable[[], bool]] = None,
    keep_count: int = DEFAULT_KEEP_BACKUPS,
) -> Dict[str, Any]:
    """Create a verified full `.zip` snapshot using SQLite's online backup API."""
    if has_active_turn_fn and has_active_turn_fn():
        raise BundleConflictError("Cannot create backup while a turn is active")
    if is_compacting_fn and is_compacting_fn():
        raise BundleConflictError("Cannot create backup while compaction is running")

    bdir = _backups_dir(db)
    ts_label = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    short_id = uuid.uuid4().hex[:6]
    final_name = f"megaslot_backup_{ts_label}_{short_id}.zip"
    final_path = bdir / final_name
    tmp_zip_path = bdir / f".{final_name}.tmp"

    with tempfile.TemporaryDirectory(prefix="msbak_") as tmpd:
        snap_db_path = Path(tmpd) / "studio.db"
        with db.write_operation_lock():
            src_conn = db._get_conn()
            dst_conn = sqlite3.connect(str(snap_db_path))
            try:
                src_conn.backup(dst_conn)
                _strip_setting_secrets(db, dst_conn)
                dst_conn.commit()
            finally:
                dst_conn.close()

            # Snapshot archive files while holding write_operation_lock so offsets match DB.
            arc_base = Path(db.archive_store.archive_dir)
            arc_files: List[Tuple[str, Path]] = []
            for sub in ("chats", "drafts"):
                sub_dir = arc_base / sub
                if sub_dir.is_dir():
                    for f in sorted(sub_dir.glob("*.msarc")):
                        if f.is_file():
                            entry_name = f"archives/{sub}/{f.name}"
                            if _SAFE_ARC_NAME_RE.match(entry_name):
                                copied = Path(tmpd) / f"{sub}_{f.name}"
                                shutil.copy2(f, copied)
                                arc_files.append((entry_name, copied))

        validation = _validate_sqlite_file(snap_db_path)
        files_manifest: Dict[str, Dict[str, Any]] = {}

        with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            db_bytes = snap_db_path.read_bytes()
            files_manifest["studio.db"] = {"size": len(db_bytes), "sha256": _sha256_bytes(db_bytes)}
            zf.writestr("studio.db", db_bytes)
            for entry_name, fpath in arc_files:
                raw = fpath.read_bytes()
                files_manifest[entry_name] = {"size": len(raw), "sha256": _sha256_bytes(raw)}
                zf.writestr(entry_name, raw)
            manifest = {
                "format": BACKUP_FORMAT,
                "version": 1,
                "created_at": time.time(),
                "db_bytes": len(db_bytes),
                "counts": validation["counts"],
                "files": files_manifest,
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))

        # fsync & re-verify written ZIP before atomic rename.
        with tmp_zip_path.open("rb+") as fh:
            fh.flush()
            os.fsync(fh.fileno())

        with zipfile.ZipFile(tmp_zip_path, "r") as zf:
            infos = _safe_zip_infos(
                zf,
                allowed_name_fn=lambda n: n in ("manifest.json", "studio.db") or bool(_SAFE_ARC_NAME_RE.match(n)),
            )
            info_map = {i.filename: i for i in infos}
            if "manifest.json" not in info_map or "studio.db" not in info_map:
                raise BundleValidationError("Written backup missing manifest.json or studio.db")
            read_db = _read_zip_member_bounded(zf, info_map["studio.db"])
            if _sha256_bytes(read_db) != files_manifest["studio.db"]["sha256"]:
                raise BundleSecurityError("Written backup studio.db SHA-256 verification failed")

        os.replace(tmp_zip_path, final_path)

    # Rotate only our own backup archives after new backup is verified.
    keep_n = max(1, min(100, int(keep_count)))
    existing = sorted(bdir.glob("megaslot_backup_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old_p in existing[keep_n:]:
        try:
            old_p.unlink()
        except OSError:
            pass

    size_bytes = final_path.stat().st_size
    zip_sha = _sha256_file(final_path)
    return {
        "name": final_name,
        "filename": final_name,
        "size_bytes": size_bytes,
        "sha256": zip_sha,
        "created_at": manifest["created_at"],
        "integrity": "ok",
        "counts": validation["counts"],
        "archive_file_count": len(arc_files),
    }


def list_backups(db: StudioDB) -> List[Dict[str, Any]]:
    bdir = _backups_dir(db)
    out: List[Dict[str, Any]] = []
    files = sorted(
        [p for p in bdir.iterdir() if p.is_file() and _SAFE_BACKUP_NAME_RE.match(p.name)],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in files:
        st = p.stat()
        entry: Dict[str, Any] = {
            "name": p.name,
            "filename": p.name,
            "size_bytes": st.st_size,
            "created_at": st.st_mtime,
            "counts": {},
            "format": BACKUP_FORMAT if p.suffix == ".zip" else "sqlite",
        }
        if p.suffix == ".zip":
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    if "manifest.json" in zf.namelist():
                        m = json.loads(zf.read("manifest.json").decode("utf-8"))
                        if isinstance(m, dict):
                            entry["created_at"] = float(m.get("created_at") or st.st_mtime)
                            entry["counts"] = m.get("counts") or {}
                            entry["format"] = str(m.get("format") or BACKUP_FORMAT)
            except Exception:
                entry["corrupt"] = True
        out.append(entry)
    return out


def resolve_backup_path(db: StudioDB, name: str) -> Path:
    clean = str(name or "").strip()
    if not _SAFE_BACKUP_NAME_RE.match(clean):
        raise BundleSecurityError(f"Invalid backup filename: {name!r}")
    bdir = _backups_dir(db).resolve()
    target = (bdir / clean).resolve()
    if target.parent != bdir or not target.is_file():
        raise BundleNotFoundError(f"Backup not found: {clean}")
    return target


def restore_full_backup(
    db: StudioDB,
    *,
    backup_name: Optional[str] = None,
    raw_bytes: Optional[bytes] = None,
    has_active_turn_fn: Optional[Callable[[], bool]] = None,
    is_compacting_fn: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Validate and atomically restore a `.zip` backup or raw `.db` snapshot with `.bak` rollback."""
    if has_active_turn_fn and has_active_turn_fn():
        raise BundleConflictError("Cannot restore backup while a turn is active")
    if is_compacting_fn and is_compacting_fn():
        raise BundleConflictError("Cannot restore backup while compaction is running")

    if backup_name:
        src_bytes = resolve_backup_path(db, backup_name).read_bytes()
    elif raw_bytes:
        src_bytes = raw_bytes
    else:
        raise BundleValidationError("Provide backup name or backup file bytes")

    if len(src_bytes) < 16:
        raise BundleValidationError("Backup file is empty or too small")

    with tempfile.TemporaryDirectory(prefix="msrestore_") as tmpd:
        cand_db = Path(tmpd) / "studio.db"
        restored_archives: List[Tuple[str, Path]] = []

        if src_bytes[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
            try:
                zf_ctx = zipfile.ZipFile(io.BytesIO(src_bytes), "r")
            except zipfile.BadZipFile as exc:
                raise BundleValidationError("Invalid ZIP backup archive") from exc
            with zf_ctx as zf:
                infos = _safe_zip_infos(
                    zf,
                    allowed_name_fn=lambda n: n in ("manifest.json", "studio.db") or bool(_SAFE_ARC_NAME_RE.match(n)),
                )
                info_map = {i.filename: i for i in infos}
                if "studio.db" not in info_map:
                    raise BundleValidationError("Backup ZIP missing studio.db")
                manifest_files: Dict[str, Dict[str, Any]] = {}
                if "manifest.json" in info_map:
                    m_raw = _read_zip_member_bounded(zf, info_map["manifest.json"], max_bytes=4 * 1024 * 1024)
                    try:
                        m_obj = json.loads(m_raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise BundleValidationError("Invalid manifest.json in backup") from exc
                    if isinstance(m_obj, dict) and isinstance(m_obj.get("files"), dict):
                        manifest_files = m_obj["files"]

                db_data = _read_zip_member_bounded(zf, info_map["studio.db"])
                exp_db = manifest_files.get("studio.db")
                if exp_db and _sha256_bytes(db_data) != str(exp_db.get("sha256") or ""):
                    raise BundleSecurityError("Backup studio.db SHA-256 checksum mismatch")
                cand_db.write_bytes(db_data)

                for name, info in info_map.items():
                    if _SAFE_ARC_NAME_RE.match(name):
                        arc_bytes = _read_zip_member_bounded(zf, info)
                        exp_arc = manifest_files.get(name)
                        if exp_arc and _sha256_bytes(arc_bytes) != str(exp_arc.get("sha256") or ""):
                            raise BundleSecurityError(f"Backup archive checksum mismatch: {name}")
                        local_out = Path(tmpd) / name.replace("/", "_")
                        local_out.write_bytes(arc_bytes)
                        restored_archives.append((name, local_out))
        elif src_bytes[:16] == b"SQLite format 3\x00":
            cand_db.write_bytes(src_bytes)
        else:
            raise BundleValidationError("Unsupported backup format (expected .zip or SQLite .db)")

        # Validate SQLite integrity, required tables, and trigger allowlist BEFORE touching live DB.
        validation = _validate_sqlite_file(cand_db)

        ts_bak = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        bak_path = db.db_path.parent / f"{db.db_path.name}.pre_restore_{ts_bak}.bak"
        with db.write_operation_lock():
            # Create pre-restore safety .bak copy via online backup API.
            src_live = db._get_conn()
            bak_conn = sqlite3.connect(str(bak_path))
            try:
                src_live.backup(bak_conn)
                bak_conn.commit()
            finally:
                bak_conn.close()

            # Close all live connections before swapping DB file.
            db.reset_connections_after_restore()
            try:
                for suffix in ("-wal", "-shm"):
                    side = Path(str(db.db_path) + suffix)
                    if side.exists():
                        try:
                            side.unlink()
                        except OSError:
                            pass
                tmp_swap = db.db_path.parent / f".{db.db_path.name}.restore_tmp"
                shutil.copy2(cand_db, tmp_swap)
                os.replace(tmp_swap, db.db_path)

                arc_base = Path(db.archive_store.archive_dir)
                for entry_name, local_src in restored_archives:
                    dest = (arc_base / entry_name.removeprefix("archives/")).resolve()
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_src, dest)
                db.archive_store.clear_cache()

                # Ensure schema migrations match current version.
                db._init_schema()
            except Exception:
                # Automatic rollback to safety .bak!
                db.reset_connections_after_restore()
                if bak_path.is_file():
                    for suffix in ("-wal", "-shm"):
                        side = Path(str(db.db_path) + suffix)
                        if side.exists():
                            try:
                                side.unlink()
                            except OSError:
                                pass
                    shutil.copy2(bak_path, db.db_path)
                    try:
                        db._init_schema()
                    except Exception:
                        pass
                raise

    return {
        "ok": True,
        "integrity": validation["integrity"],
        "counts": validation["counts"],
        "safety_backup": bak_path.name,
        "restored_archive_files": len(restored_archives),
    }


# ---------------------------------------------------------------------------
# 4B: Portable Chat/Project Bundle Export & Import (.zip / legacy .json)
# ---------------------------------------------------------------------------


def _collect_chats_bundle_data(
    db: StudioDB,
    chat_ids: Sequence[str],
    *,
    project_row: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, bytes], Dict[str, bytes], Dict[str, int]]:
    conn = db._get_conn()
    cids = [str(c) for c in chat_ids]
    ph = ",".join("?" for _ in cids) if cids else "''"

    chats_out: List[Dict[str, Any]] = []
    messages_out: List[Dict[str, Any]] = []
    versions_out: List[Dict[str, Any]] = []
    attachments_out: List[Dict[str, Any]] = []
    chunks_out: List[Dict[str, Any]] = []
    epochs_out: List[Dict[str, Any]] = []
    epoch_ops_out: List[Dict[str, Any]] = []
    artifacts_out: List[Dict[str, Any]] = []
    artifact_vers_out: List[Dict[str, Any]] = []
    images_out: List[Dict[str, Any]] = []
    blobs: Dict[str, bytes] = {}

    if cids:
        chat_rows = conn.execute(f"SELECT * FROM chats WHERE id IN ({ph}) ORDER BY created_at ASC", cids).fetchall()
        for cr in chat_rows:
            d = dict(cr)
            # Never export host mounts or approved fetch URLs!
            d["mounted_folders_json"] = "[]"
            d["approved_fetch_urls_json"] = "[]"
            chats_out.append(d)

        for cid in cids:
            m_rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq ASC, created_at ASC", (cid,)
            ).fetchall()
            m_dicts = [dict(r) for r in m_rows]
            db._hydrate_message_dicts(cid, m_dicts, parse_tools=False)
            for md in m_dicts:
                md["is_archived"] = 0
                md["archive_offset"] = 0
                md["archive_length"] = 0
                md["archive_item_idx"] = 0
                messages_out.append(md)

            v_rows = conn.execute(
                "SELECT * FROM message_versions WHERE chat_id = ? ORDER BY user_message_id ASC, version_num ASC",
                (cid,),
            ).fetchall()
            versions_out.extend(dict(r) for r in v_rows)

            att_rows = conn.execute(
                "SELECT * FROM attachments WHERE chat_id = ? ORDER BY sort_order ASC, created_at ASC",
                (cid,),
            ).fetchall()
            for ar in att_rows:
                aid = str(ar["id"])
                full_att = db.get_attachment(aid, include_blob=True)
                ad = dict(ar)
                raw_blob = full_att.get("blob") if full_att else ad.get("blob")
                if isinstance(raw_blob, memoryview):
                    raw_blob = raw_blob.tobytes()
                if isinstance(raw_blob, (bytes, bytearray)) and len(raw_blob) > 0:
                    bbytes = bytes(raw_blob)
                    bsha = _sha256_bytes(bbytes)
                    blobs[f"blobs/{bsha}"] = bbytes
                    ad["blob_bundle_sha"] = bsha
                    ad["sha256"] = str(ad.get("sha256") or bsha)
                ad["blob"] = None
                ad["blob_archive_offset"] = 0
                ad["blob_archive_length"] = 0
                ad["inline_archive_offset"] = 0
                ad["inline_archive_length"] = 0
                attachments_out.append(ad)

            cc_rows = conn.execute(
                "SELECT * FROM corpus_chunks WHERE chat_id = ? ORDER BY attachment_id ASC, chunk_idx ASC",
                (cid,),
            ).fetchall()
            if cc_rows:
                cc_hyd = db._hydrate_corpus_chunks([dict(r) for r in cc_rows])
                for cd in cc_hyd:
                    cd["archive_offset"] = 0
                    cd["archive_length"] = 0
                    cd["archive_item_idx"] = 0
                    chunks_out.append(cd)

            ep_rows = conn.execute(
                "SELECT * FROM epochs WHERE chat_id = ? ORDER BY cut_seq ASC, created_at ASC", (cid,)
            ).fetchall()
            for ep in ep_rows:
                epochs_out.append(dict(ep))
                op_rows = conn.execute(
                    "SELECT * FROM epoch_ops WHERE epoch_id = ? ORDER BY ord ASC", (ep["id"],)
                ).fetchall()
                epoch_ops_out.extend(dict(r) for r in op_rows)

            art_rows = conn.execute(
                "SELECT * FROM artifacts WHERE chat_id = ? ORDER BY created_at ASC", (cid,)
            ).fetchall()
            for art in art_rows:
                artifacts_out.append(dict(art))
                av_rows = conn.execute(
                    "SELECT * FROM artifact_versions WHERE artifact_id = ? ORDER BY version_num ASC",
                    (art["id"],),
                ).fetchall()
                artifact_vers_out.extend(dict(r) for r in av_rows)

            im_rows = conn.execute(
                "SELECT * FROM chat_images WHERE chat_id = ? ORDER BY img_num ASC", (cid,)
            ).fetchall()
            images_out.extend(dict(r) for r in im_rows)

    memories_out: List[Dict[str, Any]] = []
    if project_row is not None:
        mem_rows = conn.execute(
            "SELECT * FROM memories WHERE project_id = ? ORDER BY created_at ASC",
            (str(project_row["id"]),),
        ).fetchall()
        memories_out.extend(dict(r) for r in mem_rows)
    elif cids:
        mem_rows = conn.execute(
            f"SELECT * FROM memories WHERE source_chat_id IN ({ph}) ORDER BY created_at ASC",
            cids,
        ).fetchall()
        memories_out.extend(dict(r) for r in mem_rows)

    data_files: Dict[str, bytes] = {
        "data/chats.jsonl": _jsonl_bytes(chats_out),
        "data/messages.jsonl": _jsonl_bytes(messages_out),
        "data/message_versions.jsonl": _jsonl_bytes(versions_out),
        "data/attachments.jsonl": _jsonl_bytes(attachments_out),
        "data/corpus_chunks.jsonl": _jsonl_bytes(chunks_out),
        "data/epochs.jsonl": _jsonl_bytes(epochs_out),
        "data/epoch_ops.jsonl": _jsonl_bytes(epoch_ops_out),
        "data/memories.jsonl": _jsonl_bytes(memories_out),
        "data/artifacts.jsonl": _jsonl_bytes(artifacts_out),
        "data/artifact_versions.jsonl": _jsonl_bytes(artifact_vers_out),
        "data/chat_images.jsonl": _jsonl_bytes(images_out),
    }
    if project_row is not None:
        data_files["data/project.json"] = json.dumps(project_row, ensure_ascii=False, indent=2).encode("utf-8")

    counts = {
        "projects": 1 if project_row is not None else 0,
        "chats": len(chats_out),
        "messages": len(messages_out),
        "message_versions": len(versions_out),
        "attachments": len(attachments_out),
        "corpus_chunks": len(chunks_out),
        "epochs": len(epochs_out),
        "memories": len(memories_out),
        "artifacts": len(artifacts_out),
        "artifact_versions": len(artifact_vers_out),
        "blobs": len(blobs),
    }
    return data_files, blobs, counts


def _build_signed_bundle_zip(
    db: StudioDB,
    *,
    kind: str,
    data_files: Dict[str, bytes],
    blobs: Dict[str, bytes],
    counts: Dict[str, int],
) -> bytes:
    files_manifest: Dict[str, Dict[str, Any]] = {}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, raw in sorted(data_files.items()):
            files_manifest[name] = {"size": len(raw), "sha256": _sha256_bytes(raw)}
            zf.writestr(name, raw)
        for name, raw in sorted(blobs.items()):
            files_manifest[name] = {"size": len(raw), "sha256": _sha256_bytes(raw)}
            zf.writestr(name, raw)
        manifest: Dict[str, Any] = {
            "format": BUNDLE_FORMAT,
            "version": 1,
            "kind": kind,
            "created_at": time.time(),
            "counts": counts,
            "files": files_manifest,
        }
        manifest["hmac_sha256"] = _sign_manifest(db, manifest)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
    return buf.getvalue()


def export_chat_bundle(db: StudioDB, chat_id: str) -> Tuple[str, str, bytes]:
    chat = db.get_chat(str(chat_id), include_messages=False)
    if chat is None:
        raise BundleNotFoundError(f"Chat not found: {chat_id}")
    data_files, blobs, counts = _collect_chats_bundle_data(db, [str(chat_id)], project_row=None)
    zip_bytes = _build_signed_bundle_zip(db, kind="chat", data_files=data_files, blobs=blobs, counts=counts)
    fname = _safe_filename_slug(str(chat.get("title") or ""), f"chat-{str(chat_id)[:8]}", "zip")
    return ("application/zip", fname, zip_bytes)


def export_project_bundle(db: StudioDB, project_id: str) -> Tuple[str, str, bytes]:
    proj = db.get_project(str(project_id))
    if proj is None:
        raise BundleNotFoundError(f"Project not found: {project_id}")
    conn = db._get_conn()
    c_rows = conn.execute(
        "SELECT id FROM chats WHERE project_id = ? ORDER BY created_at ASC", (str(project_id),)
    ).fetchall()
    cids = [str(r["id"]) for r in c_rows]
    data_files, blobs, counts = _collect_chats_bundle_data(db, cids, project_row=proj)
    zip_bytes = _build_signed_bundle_zip(db, kind="project", data_files=data_files, blobs=blobs, counts=counts)
    fname = _safe_filename_slug(str(proj.get("name") or ""), f"project-{str(project_id)[:8]}", "zip")
    return ("application/zip", fname, zip_bytes)


def _import_legacy_chat_json(
    db: StudioDB,
    obj: Dict[str, Any],
    *,
    confirm_system_prompt: bool,
) -> Dict[str, Any]:
    chat_src = obj.get("chat")
    msgs_src = obj.get("messages")
    if not isinstance(chat_src, dict) or not isinstance(msgs_src, list):
        raise BundleValidationError("Legacy chat JSON missing chat/messages")
    batch_id = uuid.uuid4().hex
    new_chat_id = uuid.uuid4().hex
    now = time.time()
    warnings: List[str] = ["Legacy JSON import treated as untrusted (taint >= 3, web/compute disabled)."]
    sys_prompt = str(chat_src.get("system_prompt") or "") if confirm_system_prompt else ""
    if chat_src.get("system_prompt") and confirm_system_prompt:
        warnings.append("Imported system prompt from untrusted JSON.")

    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO import_batches (id, kind, state, manifest_sha, trusted, counts_json, created_at, committed_at)
                VALUES (?, 'legacy_chat_json', 'committing', '', 0, '{}', ?, NULL)
                """,
                (batch_id, now),
            )
            conn.execute(
                """
                INSERT INTO chats (
                    id, title, title_source, created_at, updated_at,
                    header_effort, current_effort, temperature, max_runtime_s,
                    web_mode, web_tools_ever_enabled, corpus_tools_ever_enabled,
                    table_tools_ever_enabled, compute_tools_ever_enabled,
                    prompt_version, mounted_folders_json, approved_fetch_urls_json,
                    system_prompt, pinned, archived, project_id, parent_chat_id,
                    branch_from_msg_id, history_rev, context_header, active_epoch_id,
                    compaction_enabled, lora_adapter, import_batch_id
                ) VALUES (?, ?, 'user', ?, ?, ?, ?, ?, ?, 'off', 0, 0, 0, 0, ?, '[]', '[]', ?, 0, 0, NULL, NULL, NULL, 0, ?, NULL, ?, ?, ?)
                """,
                (
                    new_chat_id,
                    str(chat_src.get("title") or "Imported Chat")[:200],
                    now,
                    now,
                    str(chat_src.get("header_effort") or "high"),
                    str(chat_src.get("current_effort") or "high"),
                    float(chat_src.get("temperature") if chat_src.get("temperature") is not None else 0.6),
                    float(chat_src.get("max_runtime_s") or 0.0),
                    max(1, int(chat_src.get("prompt_version") or 1)),
                    sys_prompt,
                    str(chat_src.get("context_header") or ""),
                    1 if chat_src.get("compaction_enabled", 1) else 0,
                    chat_src.get("lora_adapter"),
                    batch_id,
                ),
            )
            old_cid = str(chat_src.get("id") or "")
            if old_cid:
                conn.execute(
                    "INSERT OR REPLACE INTO import_id_map (batch_id, kind, old_id, new_id) VALUES (?, 'chat', ?, ?)",
                    (batch_id, old_cid, new_chat_id),
                )

            msg_id_map: Dict[str, str] = {}
            for seq_i, m in enumerate(msgs_src, start=1):
                if not isinstance(m, dict):
                    continue
                old_mid = str(m.get("id") or "")
                new_mid = uuid.uuid4().hex
                if old_mid:
                    msg_id_map[old_mid] = new_mid
                    conn.execute(
                        "INSERT OR REPLACE INTO import_id_map (batch_id, kind, old_id, new_id) VALUES (?, 'message', ?, ?)",
                        (batch_id, old_mid, new_mid),
                    )
                new_parent = msg_id_map.get(str(m.get("parent_id") or "")) if m.get("parent_id") else None
                eff_taint = max(3, clamp_taint(m.get("taint", 0)))
                eff_ctx_taint = max(eff_taint, clamp_taint(m.get("ctx_taint", 0)))
                ct = str(m.get("content") or "")
                rc = str(m.get("reasoning_content") or "")
                conn.execute(
                    """
                    INSERT INTO messages (
                        id, chat_id, parent_id, origin_message_id, seq, role, content,
                        reasoning_content, tool_calls_json, effort_used, think_tokens,
                        answer_tokens, think_ms, tool_ms, total_ms, decode_tps,
                        prompt_tokens, cached_tokens, memory_tail, taint, ctx_taint,
                        blob_sha, persist_status, persist_open_items,
                        temperature, lora_adapter, turn_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_mid,
                        new_chat_id,
                        new_parent,
                        new_mid,
                        seq_i,
                        str(m.get("role") or "user"),
                        ct,
                        rc,
                        str(m.get("tool_calls_json") or ""),
                        str(m.get("effort_used") or ""),
                        int(m.get("think_tokens") or 0),
                        int(m.get("answer_tokens") or 0),
                        float(m.get("think_ms") or 0.0),
                        float(m.get("tool_ms") or 0.0),
                        float(m.get("total_ms") or 0.0),
                        float(m.get("decode_tps") or 0.0),
                        int(m.get("prompt_tokens") or 0),
                        int(m.get("cached_tokens") or 0),
                        str(m.get("memory_tail") or ""),
                        eff_taint,
                        eff_ctx_taint,
                        str(m.get("persist_status") or ""),
                        json.dumps(m.get("persist_open_items")) if isinstance(m.get("persist_open_items"), list) else str(m.get("persist_open_items") or ""),
                        m.get("temperature"),
                        m.get("lora_adapter"),
                        str(m.get("turn_status") or ""),
                        float(m.get("created_at") or now),
                    ),
                )
                db._index_message(conn, new_mid, new_chat_id, ct, rc)

            counts = {"chats": 1, "messages": len(msgs_src)}
            conn.execute(
                "UPDATE import_batches SET state = 'committed', counts_json = ?, committed_at = ? WHERE id = ?",
                (json.dumps(counts), time.time(), batch_id),
            )
            conn.execute("COMMIT")
            db._bump_fts_version()
        except Exception:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except Exception:
                pass
            raise

    return {
        "batch_id": batch_id,
        "kind": "chat",
        "trusted": False,
        "imported_chat_ids": [new_chat_id],
        "imported_project_id": None,
        "counts": counts,
        "warnings": warnings,
    }


def import_bundle(
    db: StudioDB,
    raw_bytes: bytes,
    *,
    filename: str = "",
    confirm_system_prompt: bool = True,
) -> Dict[str, Any]:
    """Import a `megaslot-bundle-v1` ZIP or legacy `megaslot-studio-chat-v1` JSON with fresh UUIDs."""
    if not raw_bytes:
        raise BundleValidationError("Import payload is empty")

    # 1. Legacy JSON path
    if raw_bytes[:4] not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        if len(raw_bytes) > MAX_JSON_IMPORT_BYTES:
            raise BundleSecurityError("JSON import exceeds 16 MiB cap")
        try:
            obj = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleValidationError("Import file is neither a valid ZIP bundle nor JSON") from exc
        if not isinstance(obj, dict) or obj.get("format") != LEGACY_CHAT_FORMAT:
            raise BundleValidationError("Unsupported JSON import format")
        return _import_legacy_chat_json(db, obj, confirm_system_prompt=confirm_system_prompt)

    # 2. Portable ZIP bundle path (`megaslot-bundle-v1`)
    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise BundleValidationError("Invalid ZIP bundle") from exc

    with zf_ctx as zf:
        infos = _safe_zip_infos(zf, allowed_name_fn=lambda n: bool(_SAFE_BUNDLE_ENTRY_RE.match(n)))
        info_map = {i.filename: i for i in infos}
        if "manifest.json" not in info_map:
            raise BundleValidationError("Bundle ZIP missing manifest.json")
        m_raw = _read_zip_member_bounded(zf, info_map["manifest.json"], max_bytes=4 * 1024 * 1024)
        try:
            manifest = json.loads(m_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleValidationError("Invalid manifest.json in bundle") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
            raise BundleValidationError(f"Unsupported bundle format: {manifest.get('format') if isinstance(manifest, dict) else '?'}")

        manifest_sha = _sha256_bytes(m_raw)
        trusted = _verify_manifest_signature(db, manifest)
        files_meta = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}

        def _read_verified(entry_name: str) -> bytes:
            if entry_name not in info_map:
                return b""
            data = _read_zip_member_bounded(zf, info_map[entry_name])
            meta = files_meta.get(entry_name)
            if isinstance(meta, dict) and meta.get("sha256"):
                if _sha256_bytes(data) != str(meta["sha256"]):
                    raise BundleSecurityError(f"SHA-256 checksum mismatch for {entry_name}")
            return data

        # Verify all files listed in manifest exist and match checksums.
        for fname in files_meta:
            if fname not in info_map:
                raise BundleValidationError(f"Bundle missing file listed in manifest: {fname}")

        project_src: Optional[Dict[str, Any]] = None
        if "data/project.json" in info_map:
            project_src = json.loads(_read_verified("data/project.json").decode("utf-8"))
        chats_src = _parse_jsonl(_read_verified("data/chats.jsonl"))
        msgs_src = _parse_jsonl(_read_verified("data/messages.jsonl"))
        vers_src = _parse_jsonl(_read_verified("data/message_versions.jsonl"))
        atts_src = _parse_jsonl(_read_verified("data/attachments.jsonl"))
        chunks_src = _parse_jsonl(_read_verified("data/corpus_chunks.jsonl"))
        epochs_src = _parse_jsonl(_read_verified("data/epochs.jsonl"))
        epoch_ops_src = _parse_jsonl(_read_verified("data/epoch_ops.jsonl"))
        mems_src = _parse_jsonl(_read_verified("data/memories.jsonl"))
        arts_src = _parse_jsonl(_read_verified("data/artifacts.jsonl"))
        art_vers_src = _parse_jsonl(_read_verified("data/artifact_versions.jsonl"))
        imgs_src = _parse_jsonl(_read_verified("data/chat_images.jsonl"))

        blobs_data: Dict[str, bytes] = {}
        for name in info_map:
            if name.startswith("blobs/"):
                blobs_data[name] = _read_verified(name)

    batch_id = uuid.uuid4().hex
    now = time.time()
    warnings: List[str] = []
    if not trusted:
        warnings.append("Foreign/unsigned bundle: taint >= 3, epochs discarded, memories set to proposed, web/compute disabled.")

    proj_id_map: Dict[str, str] = {}
    chat_id_map: Dict[str, str] = {}
    msg_id_map: Dict[str, str] = {}
    att_id_map: Dict[str, str] = {}
    epoch_id_map: Dict[str, str] = {}
    art_id_map: Dict[str, str] = {}
    imported_project_id: Optional[str] = None
    imported_chat_ids: List[str] = []

    with db.write_operation_lock():
        conn = db._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO import_batches (id, kind, state, manifest_sha, trusted, counts_json, created_at, committed_at)
                VALUES (?, ?, 'committing', ?, ?, '{}', ?, NULL)
                """,
                (batch_id, str(manifest.get("kind") or "chat"), manifest_sha, 1 if trusted else 0, now),
            )

            def _map_id(kind: str, old_id: str, mapping: Dict[str, str]) -> str:
                if old_id in mapping:
                    return mapping[old_id]
                new_id = uuid.uuid4().hex
                mapping[old_id] = new_id
                if old_id:
                    conn.execute(
                        "INSERT OR REPLACE INTO import_id_map (batch_id, kind, old_id, new_id) VALUES (?, ?, ?, ?)",
                        (batch_id, kind, old_id, new_id),
                    )
                return new_id

            if project_src is not None:
                old_pid = str(project_src.get("id") or "")
                new_pid = _map_id("project", old_pid, proj_id_map)
                imported_project_id = new_pid
                conn.execute(
                    """
                    INSERT INTO projects (id, name, description, pinned_summary, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_pid,
                        str(project_src.get("name") or "Imported Project")[:120],
                        str(project_src.get("description") or "")[:500],
                        str(project_src.get("pinned_summary") or "")[:2000],
                        float(project_src.get("created_at") or now),
                        now,
                    ),
                )

            # Chats (pre-allocate IDs so parent_chat_id remapping works regardless of order).
            for c in chats_src:
                _map_id("chat", str(c.get("id") or uuid.uuid4().hex), chat_id_map)
            for c in chats_src:
                old_cid = str(c.get("id") or "")
                new_cid = chat_id_map[old_cid]
                imported_chat_ids.append(new_cid)
                old_parent_c = str(c.get("parent_chat_id") or "")
                new_parent_c = chat_id_map.get(old_parent_c) if old_parent_c else None
                sys_prompt = str(c.get("system_prompt") or "") if (trusted or confirm_system_prompt) else ""
                if not trusted and c.get("system_prompt") and confirm_system_prompt:
                    warnings.append("Imported system prompt from untrusted bundle.")
                conn.execute(
                    """
                    INSERT INTO chats (
                        id, title, title_source, created_at, updated_at,
                        header_effort, current_effort, temperature, max_runtime_s,
                        web_mode, web_tools_ever_enabled, corpus_tools_ever_enabled,
                        table_tools_ever_enabled, compute_tools_ever_enabled,
                        prompt_version, mounted_folders_json, approved_fetch_urls_json,
                        system_prompt, pinned, archived, project_id, parent_chat_id,
                        branch_from_msg_id, history_rev, context_header, active_epoch_id,
                        compaction_enabled, lora_adapter, artifacts_scanned_seq, import_batch_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', '[]', ?, ?, ?, ?, ?, NULL, 0, ?, NULL, ?, ?, ?, ?)
                    """,
                    (
                        new_cid,
                        str(c.get("title") or "Imported Chat")[:200],
                        str(c.get("title_source") or "user"),
                        float(c.get("created_at") or now),
                        now,
                        str(c.get("header_effort") or "high"),
                        str(c.get("current_effort") or "high"),
                        float(c.get("temperature") if c.get("temperature") is not None else 0.6),
                        float(c.get("max_runtime_s") or 0.0),
                        str(c.get("web_mode") or "off") if trusted else "off",
                        int(c.get("web_tools_ever_enabled") or 0) if trusted else 0,
                        int(c.get("corpus_tools_ever_enabled") or 0) if trusted else 0,
                        int(c.get("table_tools_ever_enabled") or 0) if trusted else 0,
                        int(c.get("compute_tools_ever_enabled") or 0) if trusted else 0,
                        max(1, int(c.get("prompt_version") or 1)),
                        sys_prompt,
                        int(c.get("pinned") or 0),
                        int(c.get("archived") or 0),
                        imported_project_id,
                        new_parent_c,
                        str(c.get("context_header") or ""),
                        int(c.get("compaction_enabled") if c.get("compaction_enabled") is not None else 1),
                        c.get("lora_adapter"),
                        int(c.get("artifacts_scanned_seq") or 0),
                        batch_id,
                    ),
                )

            # Messages (never rewrite message content text!).
            for m in msgs_src:
                _map_id("message", str(m.get("id") or uuid.uuid4().hex), msg_id_map)
            for m in msgs_src:
                old_cid = str(m.get("chat_id") or "")
                new_cid = chat_id_map.get(old_cid)
                if not new_cid:
                    continue
                old_mid = str(m.get("id") or "")
                new_mid = msg_id_map[old_mid]
                new_parent_m = msg_id_map.get(str(m.get("parent_id") or "")) if m.get("parent_id") else None
                raw_t = clamp_taint(m.get("taint", 0))
                eff_t = raw_t if trusted else max(3, raw_t)
                eff_ctx_t = max(eff_t, clamp_taint(m.get("ctx_taint", 0)))
                ct = str(m.get("content") or "")
                rc = str(m.get("reasoning_content") or "")
                conn.execute(
                    """
                    INSERT INTO messages (
                        id, chat_id, parent_id, origin_message_id, seq, role, content,
                        reasoning_content, tool_calls_json, effort_used, think_tokens,
                        answer_tokens, think_ms, tool_ms, total_ms, decode_tps,
                        prompt_tokens, cached_tokens, memory_tail, taint, ctx_taint,
                        blob_sha, persist_status, persist_open_items,
                        temperature, lora_adapter, turn_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_mid,
                        new_cid,
                        new_parent_m,
                        new_mid,
                        int(m.get("seq") or 1),
                        str(m.get("role") or "user"),
                        ct,
                        rc,
                        str(m.get("tool_calls_json") or ""),
                        str(m.get("effort_used") or ""),
                        int(m.get("think_tokens") or 0),
                        int(m.get("answer_tokens") or 0),
                        float(m.get("think_ms") or 0.0),
                        float(m.get("tool_ms") or 0.0),
                        float(m.get("total_ms") or 0.0),
                        float(m.get("decode_tps") or 0.0),
                        int(m.get("prompt_tokens") or 0),
                        int(m.get("cached_tokens") or 0),
                        str(m.get("memory_tail") or ""),
                        eff_t,
                        eff_ctx_t,
                        str(m.get("blob_sha") or ""),
                        str(m.get("persist_status") or ""),
                        str(m.get("persist_open_items") or ""),
                        m.get("temperature"),
                        m.get("lora_adapter"),
                        str(m.get("turn_status") or ""),
                        float(m.get("created_at") or now),
                    ),
                )
                db._index_message(conn, new_mid, new_cid, ct, rc)

            # Message versions
            for vr in vers_src:
                new_cid = chat_id_map.get(str(vr.get("chat_id") or ""))
                new_uid = msg_id_map.get(str(vr.get("user_message_id") or ""))
                if not new_cid or not new_uid:
                    continue
                u_t = clamp_taint(vr.get("user_taint", 0))
                a_t = clamp_taint(vr.get("assistant_taint", 0))
                conn.execute(
                    """
                    INSERT INTO message_versions (
                        id, chat_id, user_message_id, version_num,
                        user_content, user_effort, user_memory_tail, user_taint, user_ctx_taint,
                        assistant_content, assistant_reasoning, assistant_tool_calls_json, assistant_effort,
                        think_tokens, answer_tokens, think_ms, tool_ms, total_ms, decode_tps,
                        prompt_tokens, cached_tokens, assistant_taint, assistant_ctx_taint,
                        assistant_temperature, assistant_lora_adapter, assistant_turn_status,
                        is_active, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        new_cid,
                        new_uid,
                        int(vr.get("version_num") or 1),
                        str(vr.get("user_content") or ""),
                        str(vr.get("user_effort") or ""),
                        str(vr.get("user_memory_tail") or ""),
                        u_t if trusted else max(3, u_t),
                        max(u_t if trusted else max(3, u_t), clamp_taint(vr.get("user_ctx_taint", 0))),
                        str(vr.get("assistant_content") or ""),
                        str(vr.get("assistant_reasoning") or ""),
                        str(vr.get("assistant_tool_calls_json") or ""),
                        str(vr.get("assistant_effort") or ""),
                        int(vr.get("think_tokens") or 0),
                        int(vr.get("answer_tokens") or 0),
                        float(vr.get("think_ms") or 0.0),
                        float(vr.get("tool_ms") or 0.0),
                        float(vr.get("total_ms") or 0.0),
                        float(vr.get("decode_tps") or 0.0),
                        int(vr.get("prompt_tokens") or 0),
                        int(vr.get("cached_tokens") or 0),
                        a_t if trusted else max(3, a_t),
                        max(a_t if trusted else max(3, a_t), clamp_taint(vr.get("assistant_ctx_taint", 0))),
                        vr.get("assistant_temperature"),
                        vr.get("assistant_lora_adapter"),
                        str(vr.get("assistant_turn_status") or ""),
                        int(vr.get("is_active") or 0),
                        float(vr.get("created_at") or now),
                    ),
                )

            # Attachments + blobs (stored into chat `.msarc` archive & max blob_taint updated)
            for ar in atts_src:
                old_aid = str(ar.get("id") or uuid.uuid4().hex)
                new_aid = _map_id("attachment", old_aid, att_id_map)
                new_cid = chat_id_map.get(str(ar.get("chat_id") or ""))
                new_mid = msg_id_map.get(str(ar.get("message_id") or "")) if ar.get("message_id") else None
                bsha = str(ar.get("blob_bundle_sha") or ar.get("sha256") or "")
                raw_blob = blobs_data.get(f"blobs/{bsha}") if bsha else None
                b_off = b_len = b_comp = 0
                b_codec = ""
                if raw_blob and new_cid:
                    finfo = db.archive_store.append_frame(
                        "chat",
                        new_cid,
                        raw_blob,
                        item_type="blob",
                        filename=str(ar.get("filename") or ""),
                        mime_type=str(ar.get("mime_type") or ""),
                    )
                    b_off = int(finfo["offset"])
                    b_len = int(finfo["length"])
                    b_comp = int(finfo["compressed_bytes"])
                    b_codec = str(finfo["codec_name"])
                    imp_taint = 3 if not trusted else 2
                    existing_bt = conn.execute("SELECT taint FROM blob_taint WHERE sha256 = ?", (bsha,)).fetchone()
                    new_bt = max(imp_taint, int(existing_bt["taint"]) if existing_bt else 0)
                    conn.execute(
                        "INSERT INTO blob_taint (sha256, taint, first_seen_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(sha256) DO UPDATE SET taint = MAX(taint, excluded.taint)",
                        (bsha, new_bt, now),
                    )
                conn.execute(
                    """
                    INSERT INTO attachments (
                        id, chat_id, message_id, sort_order, filename, mime_type,
                        kind, size_bytes, sha256, extracted_text, corpus_doc_id,
                        full_chars, chunk_count, block_32k_count, render_mode, inline_text,
                        blob_archive_offset, blob_archive_length, blob_compressed_bytes, blob_archive_codec,
                        inline_archive_offset, inline_archive_length, preload_full, blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, NULL, ?)
                    """,
                    (
                        new_aid,
                        new_cid,
                        new_mid,
                        int(ar.get("sort_order") or 0),
                        str(ar.get("filename") or "file"),
                        str(ar.get("mime_type") or "application/octet-stream"),
                        str(ar.get("kind") or "document"),
                        int(ar.get("size_bytes") or (len(raw_blob) if raw_blob else 0)),
                        str(ar.get("sha256") or bsha),
                        str(ar.get("extracted_text") or ""),
                        str(ar.get("corpus_doc_id") or new_aid),
                        int(ar.get("full_chars") or 0),
                        int(ar.get("chunk_count") or 0),
                        int(ar.get("block_32k_count") or 0),
                        str(ar.get("render_mode") or ""),
                        str(ar.get("inline_text") or ""),
                        b_off,
                        b_len,
                        b_comp,
                        b_codec,
                        int(ar.get("preload_full") or 0),
                        float(ar.get("created_at") or now),
                    ),
                )

            # Corpus chunks
            for ch in chunks_src:
                new_aid = att_id_map.get(str(ch.get("attachment_id") or ""))
                new_cid = chat_id_map.get(str(ch.get("chat_id") or ""))
                if not new_aid:
                    continue
                ct_txt = str(ch.get("text") or "")
                ch_t = clamp_taint(ch.get("taint", 3))
                if not trusted:
                    ch_t = max(3, ch_t)
                cur_ch = conn.execute(
                    """
                    INSERT INTO corpus_chunks (
                        attachment_id, corpus_doc_id, chat_id, project_id, filename,
                        chunk_idx, block_8k_idx, block_32k_idx, char_start, char_end,
                        byte_offset, byte_length, est_tokens, sha256, taint, text,
                        archive_offset, archive_length, archive_item_idx, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?)
                    """,
                    (
                        new_aid,
                        str(ch.get("corpus_doc_id") or new_aid),
                        new_cid,
                        imported_project_id,
                        str(ch.get("filename") or ""),
                        int(ch.get("chunk_idx") or 0),
                        int(ch.get("block_8k_idx") or 0),
                        int(ch.get("block_32k_idx") or 0),
                        int(ch.get("char_start") or 0),
                        int(ch.get("char_end") or 0),
                        int(ch.get("byte_offset") or 0),
                        int(ch.get("byte_length") or 0),
                        int(ch.get("est_tokens") or 0),
                        str(ch.get("sha256") or ""),
                        ch_t,
                        ct_txt,
                        float(ch.get("created_at") or now),
                    ),
                )
                conn.execute(
                    "INSERT INTO corpus_chunks_fts(rowid, filename, text) VALUES (?, ?, ?)",
                    (int(cur_ch.lastrowid or 0), str(ch.get("filename") or ""), ct_txt),
                )

            # Epochs: ONLY imported when bundle signature is trusted!
            imported_epochs_n = 0
            if trusted:
                for ep in epochs_src:
                    _map_id("epoch", str(ep.get("id") or uuid.uuid4().hex), epoch_id_map)
                for ep in epochs_src:
                    new_cid = chat_id_map.get(str(ep.get("chat_id") or ""))
                    if not new_cid:
                        continue
                    new_eid = epoch_id_map[str(ep.get("id") or "")]
                    new_parent_e = epoch_id_map.get(str(ep.get("parent_id") or "")) if ep.get("parent_id") else None
                    new_cut_mid = msg_id_map.get(str(ep.get("cut_message_id") or ""), "")
                    conn.execute(
                        """
                        INSERT INTO epochs (
                            id, chat_id, parent_id, cut_seq, cut_message_id, status,
                            header_effort, prefix_sha, rendered_prefix, items_json,
                            overflow_count, ctx_taint, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_eid,
                            new_cid,
                            new_parent_e,
                            int(ep.get("cut_seq") or 0),
                            new_cut_mid,
                            str(ep.get("status") or "ready"),
                            str(ep.get("header_effort") or "high"),
                            str(ep.get("prefix_sha") or ""),
                            str(ep.get("rendered_prefix") or ""),
                            str(ep.get("items_json") or "[]"),
                            int(ep.get("overflow_count") or 0),
                            clamp_taint(ep.get("ctx_taint", 0)),
                            float(ep.get("created_at") or now),
                        ),
                    )
                    imported_epochs_n += 1
                    if str(ep.get("status")) == "active":
                        conn.execute("UPDATE chats SET active_epoch_id = ? WHERE id = ?", (new_eid, new_cid))
                for op in epoch_ops_src:
                    new_eid = epoch_id_map.get(str(op.get("epoch_id") or ""))
                    if not new_eid:
                        continue
                    conn.execute(
                        """
                        INSERT INTO epoch_ops (epoch_id, ord, op, item_id, kind, text, src_seq, quote, taint)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_eid,
                            int(op.get("ord") or 0),
                            str(op.get("op") or ""),
                            str(op.get("item_id") or ""),
                            str(op.get("kind") or ""),
                            str(op.get("text") or ""),
                            int(op.get("src_seq") or 0),
                            str(op.get("quote") or ""),
                            clamp_taint(op.get("taint", 0)),
                        ),
                    )
            elif epochs_src:
                warnings.append(f"Discarded {len(epochs_src)} compaction epoch(s) from untrusted bundle.")

            # Memories: trusted keeps status/taint; untrusted forces status='proposed' and taint >= 3!
            imported_mems_n = 0
            for mem in mems_src:
                new_mem_id = uuid.uuid4().hex
                old_src_c = str(mem.get("source_chat_id") or "")
                old_src_m = str(mem.get("source_message_id") or "")
                new_src_c = chat_id_map.get(old_src_c) if old_src_c else None
                new_src_m = msg_id_map.get(old_src_m) if old_src_m else None
                mem_t = clamp_taint(mem.get("taint", 0))
                if not trusted:
                    mem_t = max(3, mem_t)
                    mem_status = "proposed"
                else:
                    mem_status = str(mem.get("status") or "proposed")
                conn.execute(
                    """
                    INSERT INTO memories (
                        id, project_id, bank, entity_key, title, content,
                        source_url, source_domain, source_chat_id, source_message_id,
                        origin, tier, status, badge, instruct, probation, pinned,
                        ttl_days, expires_at, simhash, corroborating_domains_json,
                        conflicts_with_id, reason, taint, evidence_quote,
                        valid_from, valid_to, import_batch_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_mem_id,
                        imported_project_id,
                        str(mem.get("bank") or "project_l3"),
                        str(mem.get("entity_key") or ""),
                        str(mem.get("title") or ""),
                        str(mem.get("content") or ""),
                        str(mem.get("source_url") or ""),
                        str(mem.get("source_domain") or ""),
                        new_src_c,
                        new_src_m,
                        str(mem.get("origin") or "user_explicit"),
                        str(mem.get("tier") or "C"),
                        mem_status,
                        str(mem.get("badge") or ""),
                        str(mem.get("instruct") or "false"),
                        int(mem.get("probation") or 0),
                        int(mem.get("pinned") or 0),
                        mem.get("ttl_days"),
                        mem.get("expires_at"),
                        str(mem.get("simhash") or ""),
                        str(mem.get("corroborating_domains_json") or "[]"),
                        str(mem.get("reason") or ""),
                        mem_t,
                        str(mem.get("evidence_quote") or ""),
                        mem.get("valid_from"),
                        mem.get("valid_to"),
                        batch_id,
                        float(mem.get("created_at") or now),
                        now,
                    ),
                )
                imported_mems_n += 1

            # Artifacts & artifact_versions
            for art in arts_src:
                new_cid = chat_id_map.get(str(art.get("chat_id") or ""))
                if not new_cid:
                    continue
                new_aid_art = _map_id("artifact", str(art.get("id") or uuid.uuid4().hex), art_id_map)
                conn.execute(
                    """
                    INSERT INTO artifacts (
                        id, chat_id, title, filename, kind, lang, head_version, pinned, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_aid_art,
                        new_cid,
                        str(art.get("title") or ""),
                        str(art.get("filename") or ""),
                        str(art.get("kind") or "code"),
                        str(art.get("lang") or ""),
                        int(art.get("head_version") or 0),
                        int(art.get("pinned") or 0),
                        float(art.get("created_at") or now),
                        float(art.get("updated_at") or now),
                    ),
                )
            imported_av_n = 0
            for av in art_vers_src:
                new_aid_art = art_id_map.get(str(av.get("artifact_id") or ""))
                if not new_aid_art:
                    continue
                new_mid = msg_id_map.get(str(av.get("message_id") or "")) if av.get("message_id") else None
                new_att_id = att_id_map.get(str(av.get("attachment_id") or "")) if av.get("attachment_id") else None
                av_t = clamp_taint(av.get("taint", 0))
                conn.execute(
                    """
                    INSERT INTO artifact_versions (
                        id, artifact_id, version_num, source_kind, message_id,
                        turn_version_num, fence_idx, attachment_id, content_text,
                        sha256, size_bytes, taint, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        new_aid_art,
                        int(av.get("version_num") or 1),
                        str(av.get("source_kind") or "fence"),
                        new_mid,
                        int(av.get("turn_version_num") or 0),
                        int(av.get("fence_idx") if av.get("fence_idx") is not None else -1),
                        new_att_id,
                        str(av.get("content_text") or ""),
                        str(av.get("sha256") or ""),
                        int(av.get("size_bytes") or 0),
                        av_t if trusted else max(3, av_t),
                        float(av.get("created_at") or now),
                    ),
                )
                imported_av_n += 1

            # Chat images metadata
            for im in imgs_src:
                new_cid = chat_id_map.get(str(im.get("chat_id") or ""))
                if not new_cid:
                    continue
                new_mid = msg_id_map.get(str(im.get("message_id") or ""), "")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO chat_images (
                        chat_id, img_num, message_id, url, url_sha256, title, source_url, domain, kind, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_cid,
                        int(im.get("img_num") or 1),
                        new_mid,
                        str(im.get("url") or ""),
                        str(im.get("url_sha256") or ""),
                        str(im.get("title") or ""),
                        str(im.get("source_url") or ""),
                        str(im.get("domain") or ""),
                        str(im.get("kind") or "search_thumbnail"),
                        float(im.get("created_at") or now),
                    ),
                )

            counts = {
                "projects": 1 if imported_project_id else 0,
                "chats": len(imported_chat_ids),
                "messages": len(msgs_src),
                "message_versions": len(vers_src),
                "attachments": len(atts_src),
                "corpus_chunks": len(chunks_src),
                "epochs": imported_epochs_n,
                "memories": imported_mems_n,
                "artifacts": len(art_id_map),
                "artifact_versions": imported_av_n,
                "blobs": len(blobs_data),
            }
            conn.execute(
                "UPDATE import_batches SET state = 'committed', counts_json = ?, committed_at = ? WHERE id = ?",
                (json.dumps(counts), time.time(), batch_id),
            )
            conn.execute("COMMIT")
            db._bump_fts_version()
        except Exception:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except Exception:
                pass
            raise

    return {
        "batch_id": batch_id,
        "kind": str(manifest.get("kind") or "chat"),
        "trusted": trusted,
        "imported_chat_ids": imported_chat_ids,
        "imported_project_id": imported_project_id,
        "counts": counts,
        "warnings": warnings,
    }
