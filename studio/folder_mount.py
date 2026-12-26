"""Read-only local folder mounting into MegaSlot Studio's Block-7B Corpus (Block B).

Zero new tool schemas: mounted folders reuse existing `doc_search` and `doc_read_range`
1-to-1! Only user-picked read-only directories are mounted via `/folder <path>`, with
strict safety exclusions (OS roots, credential directories, secret files) and fast
pre-turn incremental `(mtime_ns, size_bytes)` re-indexing.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from studio.attachments import ALLOWED_EXTS, IMAGE_EXTS, process_attachment

_FOLDER_LOCKS_GUARD = threading.Lock()
_FOLDER_OP_LOCKS: Dict[Tuple[int, str], threading.RLock] = {}


def _folder_op_lock(db: Any, chat_id: str) -> threading.RLock:
    """Per-(db, chat_id) reentrant lock serializing mount/sync/unmount without stalling other chats' DB writes."""
    key = (id(db), str(chat_id or ""))
    with _FOLDER_LOCKS_GUARD:
        lk = _FOLDER_OP_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _FOLDER_OP_LOCKS[key] = lk
        return lk

MAX_FOLDER_FILES = 500
MAX_FOLDER_FILE_BYTES = 20 * 1024 * 1024
MAX_MOUNTED_FOLDERS_PER_CHAT = 8

FOLDER_INDEXABLE_EXTS = ALLOWED_EXTS - IMAGE_EXTS

SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        "target",
        "dist",
        "build",
        ".next",
        ".nuxt",
        ".cache",
        ".idea",
        ".vscode",
        ".ssh",
        ".gnupg",
        ".aws",
        ".azure",
        ".kube",
        "$recycle.bin",
        "system volume information",
    }
)

_SECRET_FILENAME_RE = re.compile(
    r"^(?:\.env(?:\..+)?|mcp_config\.json|id_(?:rsa|ed25519|dsa|ecdsa).*|"
    r"\.?credentials(?:\.[a-z0-9]+)?|secrets?(?:\.[a-z0-9]+)?|"
    r"auth\.json|tokens?\.json|access[_-]?keys?(?:\.[a-z0-9]+)?|"
    r"service[_-]?account(?:[._-].*)?\.json|"
    r"\.npmrc|\.pypirc|\.netrc|\.git-credentials|"
    r".*\.pem|.*\.key|.*\.pfx|.*\.p12|.*\.kdbx)$",
    re.I,
)


def _is_forbidden_root(resolved: Path) -> Optional[str]:
    """Reject OS roots, bare drive roots, home/parents, AppData (except %TEMP%), and credential dirs."""
    norm = str(resolved).rstrip("\\/")
    # Reject bare drive root like C: or /
    if len(resolved.parts) <= 1:
        return "Refusing to mount bare drive/filesystem root; choose a specific project or notes folder."
    low = norm.lower().replace("/", "\\")
    blocked_prefixes = (
        "c:\\windows",
        "c:\\program files",
        "c:\\program files (x86)",
        "c:\\programdata",
        "c:\\system volume information",
    )
    for pref in blocked_prefixes:
        if low == pref or low.startswith(pref + "\\"):
            return f"Refusing to mount system directory: {resolved}"

    home = Path.home().resolve()
    # Reject home itself AND any ancestor of home (e.g. C:\Users)!
    try:
        home.relative_to(resolved)
        return f"Refusing to mount user home or parent directory: {resolved}"
    except ValueError:
        pass

    # Allow mounting dedicated folders inside system temp (used by tests & scratch workflows),
    # while blocking AppData / AppData\Roaming / AppData\Local (browser/app credential stores!).
    temp_root = Path(tempfile.gettempdir()).resolve()
    in_temp_subdir = False
    try:
        rel_tmp = resolved.relative_to(temp_root)
        in_temp_subdir = len(rel_tmp.parts) >= 1
    except ValueError:
        in_temp_subdir = False

    if not in_temp_subdir:
        appdata_dir = (home / "AppData").resolve()
        try:
            resolved.relative_to(appdata_dir)
            return f"Refusing to mount sensitive AppData directory: {resolved}"
        except ValueError:
            pass

    for sensitive in (
        ".ssh",
        ".gnupg",
        ".aws",
        ".azure",
        ".kube",
        ".megaslot",
        ".claude",
        ".gemini",
        ".codex",
        ".cursor",
        ".config",
        ".docker",
        ".npm",
    ):
        s_dir = (home / sensitive).resolve()
        try:
            resolved.relative_to(s_dir)
            return f"Refusing to mount sensitive configuration/credential directory: {resolved}"
        except ValueError:
            pass
    return None


def validate_folder_path(raw_path: str) -> Path:
    s = str(raw_path or "").strip().strip('"').strip("'")
    if not s:
        raise ValueError("Folder path cannot be empty.")
    p = Path(s).expanduser().resolve()
    if not p.exists():
        raise ValueError(f"Folder does not exist: {p}")
    if not p.is_dir():
        raise ValueError(f"Path is not a directory: {p}")
    err = _is_forbidden_root(p)
    if err:
        raise ValueError(err)
    return p


def make_folder_doc_id(chat_id: str, rel_key: str) -> str:
    h = hashlib.sha256(f"{chat_id}\x00{rel_key.lower()}".encode("utf-8")).hexdigest()[:20]
    return f"fld_{h}"


def _is_within_root(resolved_root: Path, candidate: Path) -> bool:
    """True when `candidate` lies inside `resolved_root` (platform case rules apply)."""
    try:
        candidate.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def _revalidate_mounted_root(root: Path) -> Optional[Path]:
    """Re-resolve and validate a mounted root at sync time; fail closed (None) on anomaly.

    The stored mount path was already resolved at mount time, so re-resolution must
    be stable. A root swapped for a symlink/junction (or deleted and recreated
    elsewhere) resolves to a different path and is rejected, so sync never walks
    or reads bytes outside the originally mounted root.
    """
    try:
        if root.is_symlink():
            return None
        resolved = root.resolve()
    except OSError:
        return None
    try:
        if not resolved.is_dir():
            return None
    except OSError:
        return None
    if os.path.normcase(str(resolved)) != os.path.normcase(str(root)):
        return None
    if _is_forbidden_root(resolved) is not None:
        return None
    return resolved


def _read_mounted_file_bytes(
    resolved_root: Path, fp: Path
) -> Optional[Tuple[bytes, int, int]]:
    """Fail-closed read of one mounted file; returns `(data, mtime_ns, size)` or None.

    - Resolved-path containment in `resolved_root` is checked immediately before
      opening and again after reading.
    - The file is opened with O_NOFOLLOW where the platform provides it; where it
      does not (e.g. Windows), the opened handle must prove identity with a
      no-follow lstat of the same directory entry (st_ino/st_dev), which fails
      closed on symlink swaps instead of falling back to an unsafe read.
    - fstat on the opened handle must show a regular file within size bounds.
    - Reading is bounded (at most size+1 bytes, hard-capped at
      MAX_FOLDER_FILE_BYTES+1) instead of unbounded read_bytes().
    - Post-read fstat/lstat/containment must be unchanged, so a file swapped or
      grown during the read is rejected rather than indexed.
    """
    try:
        if fp.is_symlink():
            return None
        if not _is_within_root(resolved_root, fp.resolve()):
            return None
    except OSError:
        return None

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if nofollow:
        flags |= nofollow
    try:
        fd = os.open(str(fp), flags)
    except OSError:
        return None
    try:
        try:
            st = os.fstat(fd)
        except OSError:
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size <= 0 or st.st_size > MAX_FOLDER_FILE_BYTES:
            return None
        # Handle/dir-entry identity: the opened handle must be the directory entry
        # itself, not a followed symlink target.
        try:
            st_entry = os.stat(str(fp), follow_symlinks=False)
        except OSError:
            return None
        if not stat.S_ISREG(st_entry.st_mode):
            return None
        if (st_entry.st_ino, st_entry.st_dev) != (st.st_ino, st.st_dev):
            return None

        cap = min(int(st.st_size), MAX_FOLDER_FILE_BYTES) + 1
        parts: List[bytes] = []
        total = 0
        while total < cap:
            try:
                buf = os.read(fd, min(65536, cap - total))
            except OSError:
                return None
            if not buf:
                break
            parts.append(buf)
            total += len(buf)
        if total != int(st.st_size) or total > MAX_FOLDER_FILE_BYTES:
            return None
        data = b"".join(parts)

        # Post-read validation: handle stable, directory entry unchanged and still
        # a contained regular file (rejects swap/grow during the read).
        try:
            st2 = os.fstat(fd)
            if (st2.st_ino, st2.st_dev) != (st.st_ino, st.st_dev):
                return None
            if int(st2.st_size) != int(st.st_size) or int(st2.st_mtime_ns) != int(st.st_mtime_ns):
                return None
            st_entry2 = os.stat(str(fp), follow_symlinks=False)
            if not stat.S_ISREG(st_entry2.st_mode):
                return None
            if (st_entry2.st_ino, st_entry2.st_dev) != (st.st_ino, st.st_dev):
                return None
            if fp.is_symlink() or not _is_within_root(resolved_root, fp.resolve()):
                return None
        except OSError:
            return None
        return data, int(st.st_mtime_ns), int(st.st_size)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _scan_folder_files(root: Path) -> List[Tuple[Path, str, int, int]]:
    """Return sorted list of `(abs_path, rel_posix, mtime_ns, size_bytes)` under `root`."""
    found: List[Tuple[Path, str, int, int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune skipped, hidden dot-directories, and symlink dirs in-place (P1-10).
        kept_dirs: List[str] = []
        for dn in sorted(dirnames):
            if dn.startswith(".") or dn.lower() in SKIP_DIR_NAMES:
                continue
            dp = Path(dirpath) / dn
            if dp.is_symlink():
                continue
            kept_dirs.append(dn)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if _SECRET_FILENAME_RE.match(fn):
                continue
            ext = Path(fn).suffix.lower()
            if ext not in FOLDER_INDEXABLE_EXTS:
                continue
            fp = Path(dirpath) / fn
            try:
                # lstat (no-follow): symlinks and other non-regular entries are
                # rejected atomically at scan time.
                st = fp.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if st.st_size <= 0 or st.st_size > MAX_FOLDER_FILE_BYTES:
                continue
            try:
                rel = fp.relative_to(root).as_posix()
            except ValueError:
                continue
            found.append((fp, rel, int(st.st_mtime_ns), int(st.st_size)))
            if len(found) >= MAX_FOLDER_FILES:
                return found
    return found


def mount_folder_for_chat(db: Any, chat_id: str, raw_path: str) -> Dict[str, Any]:
    """Mount a read-only local directory into `chat_id`'s corpus and index its files.

    Serialized per-chat via `_folder_op_lock(db, chat_id)` so concurrent unmount/sync
    cannot interleave, while slow disk scanning/extraction runs outside `db.write_operation_lock()`.
    """
    with _folder_op_lock(db, chat_id):
        root = validate_folder_path(raw_path)
        root_str = str(root)
        with db.write_operation_lock():
            existing = db.get_chat_mounted_folders(chat_id)
            already = any(str(f.get("path") or "").lower() == root_str.lower() for f in existing)
            if not already and len(existing) >= MAX_MOUNTED_FOLDERS_PER_CHAT:
                raise ValueError(f"Maximum {MAX_MOUNTED_FOLDERS_PER_CHAT} mounted folders per chat reached.")
            if not already:
                existing.append({"path": root_str, "mounted_at": time.time(), "files": {}})
                db.set_chat_mounted_folders(chat_id, existing)
        stats = sync_mounted_folders(db, chat_id, target_root=root_str)
        with db.write_operation_lock():
            db.update_chat(chat_id, corpus_tools_ever_enabled=1)
        return stats


def unmount_folder_for_chat(db: Any, chat_id: str, raw_path: str) -> Dict[str, Any]:
    """Unmount a local directory from `chat_id` and remove all its indexed corpus chunks (P1-9).

    Serialized per-chat via `_folder_op_lock` + `db.write_operation_lock()` so no in-flight
    sync can resurrect deleted mounts, and sweeps any orphaned `fld_`-prefixed docs belonging
    to the unmounted root.
    """
    with _folder_op_lock(db, chat_id), db.write_operation_lock():
        norm_target = str(Path(str(raw_path or "").strip().strip('"').strip("'")).expanduser().resolve()).lower()
        existing = db.get_chat_mounted_folders(chat_id)
        kept: List[Dict[str, Any]] = []
        removed_doc_ids: Set[str] = set()
        removed_roots: List[str] = []
        removed_any = False
        for entry in existing:
            p_str = str(entry.get("path") or "")
            if p_str.lower() == norm_target or p_str.lower() == str(raw_path or "").strip().lower():
                removed_any = True
                removed_roots.append(p_str)
                fmap = entry.get("files") if isinstance(entry.get("files"), dict) else {}
                for meta in fmap.values():
                    if isinstance(meta, dict) and meta.get("doc_id"):
                        removed_doc_ids.add(str(meta["doc_id"]))
            else:
                kept.append(entry)

        # P1-9: Also sweep any orphaned `fld_` corpus docs for this chat matching the unmounted root!
        if removed_roots:
            kept_doc_ids: Set[str] = set()
            for ke in kept:
                kf = ke.get("files") if isinstance(ke.get("files"), dict) else {}
                for meta in kf.values():
                    if isinstance(meta, dict) and meta.get("doc_id"):
                        kept_doc_ids.add(str(meta["doc_id"]))
            for doc in db.list_corpus_docs(chat_id=chat_id, project_id=None):
                did = str(doc.get("corpus_doc_id") or "")
                fname = str(doc.get("filename") or "")
                if not did.startswith("fld_") or did in kept_doc_ids:
                    continue
                for r_str in removed_roots:
                    r_prefix = f"{Path(r_str).name}/"
                    if fname.startswith(r_prefix):
                        rel_part = fname[len(r_prefix) :]
                        if make_folder_doc_id(chat_id, f"{r_str}\x00{rel_part}") == did:
                            removed_doc_ids.add(did)
                            break

        if removed_doc_ids:
            db.delete_corpus_docs(chat_id, sorted(removed_doc_ids))
        db.set_chat_mounted_folders(chat_id, kept)
        return {
            "removed": removed_any,
            "removed_files": len(removed_doc_ids),
            "mounted_folders": [
                {"path": e.get("path"), "file_count": len(e.get("files") or {})} for e in kept
            ],
        }


def sync_mounted_folders(
    db: Any,
    chat_id: str,
    *,
    target_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Incrementally re-index added/modified files (and prune deleted/empty files) for mounted folders.

    Serialized per-chat via `_folder_op_lock` (preventing sync/unmount resurrection races),
    while slow filesystem scans and document extraction execute OUTSIDE `db.write_operation_lock()`
    so other chats' SQLite writes are never blocked (P1-11).
    """
    with _folder_op_lock(db, chat_id):
        # Phase 1: fast snapshot under DB lock.
        with db.write_operation_lock():
            folders = db.get_chat_mounted_folders(chat_id)
            if not folders:
                return {"folders": 0, "indexed": 0, "updated": 0, "removed": 0, "total_files": 0, "total_chunks": 0}
            chat_row = db.get_chat(chat_id, include_messages=False)
            project_id = chat_row.get("project_id") if chat_row else None
            existing_doc_ids: Set[str] = {
                str(d.get("corpus_doc_id") or "")
                for d in db.list_corpus_docs(chat_id=chat_id, project_id=None)
            }
            existing_doc_ids.discard("")

        # Phase 2: disk scan & text extraction OUTSIDE the global DB write lock (P1-11)!
        # Stage tuples of `(entry_idx, rel, doc_id, display_name, full_text, mtime_ns, size_b, is_edit)`.
        staged_upserts: List[Tuple[int, str, str, str, str, int, int, bool]] = []
        staged_deletes: List[str] = []
        staged_new_files: Dict[int, Dict[str, Dict[str, Any]]] = {}
        entry_dirty: Dict[int, bool] = {}

        for idx_e, entry in enumerate(folders):
            p_str = str(entry.get("path") or "")
            if target_root is not None and p_str.lower() != target_root.lower():
                continue
            root = Path(p_str)
            resolved_root = _revalidate_mounted_root(root)
            if resolved_root is None:
                continue
            old_files: Dict[str, Dict[str, Any]] = (
                dict(entry.get("files")) if isinstance(entry.get("files"), dict) else {}
            )
            scanned = _scan_folder_files(resolved_root)
            live_rels: Set[str] = set()
            new_files: Dict[str, Dict[str, Any]] = {}
            dirty_e = False

            for fp, rel, mtime_ns, size_b in scanned:
                live_rels.add(rel)
                prev = old_files.get(rel)
                prev_doc_id = str(prev.get("doc_id") or "") if isinstance(prev, dict) else ""
                if (
                    isinstance(prev, dict)
                    and int(prev.get("mtime_ns") or 0) == mtime_ns
                    and int(prev.get("size") or 0) == size_b
                    and prev_doc_id
                    and prev_doc_id in existing_doc_ids
                ):
                    new_files[rel] = prev
                    continue

                try:
                    safe = _read_mounted_file_bytes(resolved_root, fp)
                    if safe is None:
                        # P1-9: Transient lock / read failure -> preserve existing metadata so unmount cleans it!
                        if isinstance(prev, dict) and prev_doc_id and prev_doc_id in existing_doc_ids:
                            new_files[rel] = prev
                        continue
                    raw_bytes, actual_mtime_ns, actual_size = safe
                    proc = process_attachment(fp.name, raw_bytes)
                    full_text = str(proc.get("full_text") or proc.get("extracted_text") or "")
                except Exception:
                    if isinstance(prev, dict) and prev_doc_id and prev_doc_id in existing_doc_ids:
                        new_files[rel] = prev
                    continue

                if not full_text.strip():
                    # P1-9: File became empty/whitespace-only -> delete any stale corpus chunks immediately!
                    if prev_doc_id and prev_doc_id in existing_doc_ids:
                        staged_deletes.append(prev_doc_id)
                        dirty_e = True
                    continue

                display_name = f"{root.name}/{rel}"
                doc_id = make_folder_doc_id(chat_id, f"{p_str}\x00{rel}")
                is_edit = bool(isinstance(prev, dict) and prev_doc_id and prev_doc_id in existing_doc_ids)
                staged_upserts.append((idx_e, rel, doc_id, display_name, full_text, actual_mtime_ns, actual_size, is_edit))
                dirty_e = True

            # Prune deleted/unmatched files from corpus_chunks!
            for rel_old, meta in old_files.items():
                if rel_old not in live_rels and isinstance(meta, dict) and meta.get("doc_id"):
                    staged_deletes.append(str(meta["doc_id"]))
                    dirty_e = True

            staged_new_files[idx_e] = new_files
            entry_dirty[idx_e] = dirty_e

        # Phase 3: fast atomic DB upserts/deletes/metadata commit under DB write lock.
        indexed_new = 0
        updated = 0
        removed = 0
        total_files = 0
        total_chunks = 0
        any_dirty = False

        with db.write_operation_lock():
            for idx_e, rel, doc_id, display_name, full_text, actual_mtime_ns, actual_size, is_edit in staged_upserts:
                c_cnt = db.upsert_folder_corpus_doc(
                    chat_id=chat_id,
                    project_id=project_id,
                    doc_id=doc_id,
                    filename=display_name,
                    full_text=full_text,
                )
                staged_new_files[idx_e][rel] = {
                    "doc_id": doc_id,
                    "mtime_ns": actual_mtime_ns,
                    "size": actual_size,
                    "chunks": c_cnt,
                }
                if is_edit:
                    updated += 1
                else:
                    indexed_new += 1

            if staged_deletes:
                unique_dels = sorted(set(staged_deletes))
                db.delete_corpus_docs(chat_id, unique_dels)
                removed += len(unique_dels)

            for idx_e, entry in enumerate(folders):
                if idx_e in staged_new_files:
                    entry["files"] = staged_new_files[idx_e]
                    entry["synced_at"] = time.time()
                    if entry_dirty.get(idx_e):
                        any_dirty = True
                fmap_cur = entry.get("files") if isinstance(entry.get("files"), dict) else {}
                total_files += len(fmap_cur)
                total_chunks += sum(
                    int((m or {}).get("chunks") or 0) for m in fmap_cur.values() if isinstance(m, dict)
                )

            if any_dirty:
                db.set_chat_mounted_folders(chat_id, folders)

        return {
            "folders": len(folders),
            "indexed": indexed_new,
            "updated": updated,
            "removed": removed,
            "total_files": total_files,
            "total_chunks": total_chunks,
            "mounted_folders": [
                {
                    "path": str(e.get("path") or ""),
                    "name": Path(str(e.get("path") or "")).name,
                    "file_count": len(e.get("files") or {}) if isinstance(e.get("files"), dict) else 0,
                }
                for e in folders
            ],
        }


def build_mounted_folders_summary(folders: List[Dict[str, Any]]) -> str:
    """Compact summary injected into prompt when read-only folders are mounted."""
    if not folders:
        return ""
    lines = ["<mounted_folders read_only=\"true\">"]
    for entry in folders:
        p = str(entry.get("path") or "")
        fmap = entry.get("files") if isinstance(entry.get("files"), dict) else {}
        names = sorted(fmap.keys())[:25]
        more = max(0, len(fmap) - len(names))
        lines.append(f"Folder: {Path(p).name} ({len(fmap)} files indexed — query via doc_search / doc_read_range)")
        if names:
            sample = ", ".join(f"{Path(p).name}/{n}" for n in names)
            if more:
                sample += f", ... (+{more} more)"
            lines.append(f"  Files: {sample}")
    lines.append("</mounted_folders>")
    return "\n".join(lines)
