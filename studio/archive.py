"""Per-Chat Ultra-Compressed Seekable Archive Container (`MSARC1`) & Storage Path Manager.

Pure Python 3 stdlib — zero external dependencies, 100% Windows-native.

Design goals:
  1. ONE self-contained seekable archive file per chat (`<archive_dir>/chats/<chat_id>.msarc`)
     holding ALL heavy payloads for that chat:
       - `KIND_ATTACHMENT_BLOB` (raw uploaded files up to 100 MiB, deduplicated by SHA-256)
       - `KIND_ATTACHMENT_INLINE` (frozen >32K inline prompt text)
       - `KIND_CORPUS_BLOCK` (solid blocks of up to 16 lossless corpus chunks ~96 KiB raw)
       - `KIND_MESSAGE_PAGE` (solid blocks of 20 archived turns: content + reasoning + tools + memory_tail)
  2. Maximum practical compression via LZMA2 (`preset=9 | PRESET_EXTREME` default, dynamic
     dictionary capped to payload size so small frames use minimal RAM while large documents /
     repetitive JSON & think traces compress 5x-30x), with smart `CODEC_STORE` bypass for
     already-compressed binary images (PNG/JPEG/WEBP/GIF) or incompressible frames.
  3. On-the-fly random-access decompression via exact `(offset, frame_len)` seek + CRC32
     integrity verification + bounded in-memory LRU cache (<= 8 MiB) so scrolling up or
     running `chat_recall` / `doc_search` / `doc_read_range` hydrates ONLY the needed frame
     in ~1-3 ms without ever loading the full chat archive into RAM.
  4. Configurable storage paths persisted atomically in `~/.megaslot/storage_config.json`
     (archive directory, DB path, compression profile, hot tail size) with live archive
     migration (`migrate_archive_dir`) and raw-frame copy (zero re-compression) for Draft->Chat
     promotion, Fork (`branch_chat`), and archive compaction.
"""

from __future__ import annotations

import json
import lzma
import os
import shutil
import struct
import tempfile
import threading
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

FILE_MAGIC = b"MSARC1\x00\x01"
FRAME_MAGIC = b"FRAM"
# Header layout: magic(4s) kind(B) codec(B) flags(H) raw_len(I) comp_len(I) crc32(I) key_len(H) reserved(I)
FRAME_HDR_STRUCT = struct.Struct("<4sBBHIIIHI")
FRAME_HDR_SIZE = FRAME_HDR_STRUCT.size  # 26 bytes

KIND_ATTACHMENT_BLOB = 1
KIND_ATTACHMENT_INLINE = 2
KIND_CORPUS_BLOCK = 3
KIND_MESSAGE_PAGE = 4

CODEC_STORE = 0
CODEC_ZLIB = 1
CODEC_LZMA2 = 2

CODEC_NAMES: Dict[int, str] = {
    CODEC_STORE: "store",
    CODEC_ZLIB: "zlib",
    CODEC_LZMA2: "lzma2",
}

VALID_COMPRESSION_PROFILES = ("extreme", "balanced", "fast")
DEFAULT_COMPRESSION_PROFILE = "extreme"
DEFAULT_HOT_TAIL_MESSAGES = 20
MESSAGE_ARCHIVE_PAGE_SIZE = 20
CORPUS_SOLID_BLOCK_CHUNKS = 16

DEFAULT_STORAGE_CONFIG_PATH = Path.home() / ".megaslot" / "storage_config.json"
DEFAULT_DB_PATH = Path.home() / ".megaslot" / "studio.db"
DEFAULT_ARCHIVE_DIR = Path.home() / ".megaslot" / "archives"

# Already-compressed media extensions/MIMEs where LZMA2 rarely helps and wastes CPU.
_INCOMPRESSIBLE_MIMES = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif", "video/mp4", "audio/mpeg"}
)
_INCOMPRESSIBLE_EXTS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".webm", ".mp3", ".zip", ".gz", ".xz", ".7z", ".zst"}
)


def _storage_config_path(override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env_p = os.environ.get("MEGASLOT_STORAGE_CONFIG", "").strip()
    if env_p:
        return Path(env_p).expanduser().resolve()
    return DEFAULT_STORAGE_CONFIG_PATH.expanduser().resolve()


def load_storage_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load persisted storage paths & archive preferences (safe fallback to defaults)."""
    cfg_file = _storage_config_path(config_path)
    defaults: Dict[str, Any] = {
        "db_path": str(DEFAULT_DB_PATH.expanduser().resolve()),
        "archive_dir": str(DEFAULT_ARCHIVE_DIR.expanduser().resolve()),
        "compression_profile": DEFAULT_COMPRESSION_PROFILE,
        "hot_tail_messages": DEFAULT_HOT_TAIL_MESSAGES,
    }
    if not cfg_file.is_file():
        return defaults
    try:
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return defaults
    except Exception:
        return defaults

    out = dict(defaults)
    if isinstance(raw.get("db_path"), str) and raw["db_path"].strip():
        out["db_path"] = str(Path(raw["db_path"].strip()).expanduser().resolve())
    if isinstance(raw.get("archive_dir"), str) and raw["archive_dir"].strip():
        out["archive_dir"] = str(Path(raw["archive_dir"].strip()).expanduser().resolve())
    prof = str(raw.get("compression_profile") or DEFAULT_COMPRESSION_PROFILE).strip().lower()
    if prof in VALID_COMPRESSION_PROFILES:
        out["compression_profile"] = prof
    try:
        ht = int(raw.get("hot_tail_messages", DEFAULT_HOT_TAIL_MESSAGES))
        out["hot_tail_messages"] = max(4, min(200, ht))
    except (TypeError, ValueError):
        pass
    return out


def save_storage_config(data: Dict[str, Any], config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Atomically write storage configuration JSON to disk."""
    cfg_file = _storage_config_path(config_path)
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    current = load_storage_config(cfg_file)
    merged = dict(current)
    if "db_path" in data and str(data["db_path"]).strip():
        merged["db_path"] = str(Path(str(data["db_path"]).strip()).expanduser().resolve())
    if "archive_dir" in data and str(data["archive_dir"]).strip():
        merged["archive_dir"] = str(Path(str(data["archive_dir"]).strip()).expanduser().resolve())
    if "compression_profile" in data:
        prof = str(data["compression_profile"] or "").strip().lower()
        if prof not in VALID_COMPRESSION_PROFILES:
            raise ValueError(f"Invalid compression_profile: {prof!r}")
        merged["compression_profile"] = prof
    if "hot_tail_messages" in data:
        try:
            ht = int(data["hot_tail_messages"])
        except (TypeError, ValueError) as exc:
            raise ValueError("hot_tail_messages must be an integer") from exc
        merged["hot_tail_messages"] = max(4, min(200, ht))

    fd, tmp_name = tempfile.mkstemp(prefix=".storage_cfg_", suffix=".tmp", dir=str(cfg_file.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, cfg_file)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return merged


def validate_writable_directory(path_str: str) -> Path:
    """Ensure target directory exists and is writable; raises ValueError if invalid."""
    raw = str(path_str or "").strip()
    if not raw:
        raise ValueError("Directory path cannot be empty")
    target = Path(raw).expanduser().resolve()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"Cannot create directory '{target}': {exc}") from exc
    if not target.is_dir():
        raise ValueError(f"Path is not a directory: '{target}'")
    probe = target / f".megaslot_write_probe_{os.getpid()}_{threading.get_ident()}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise ValueError(f"Directory is not writable '{target}': {exc}") from exc
    return target


def _looks_incompressible(filename: str = "", mime_type: str = "") -> bool:
    if (mime_type or "").strip().lower() in _INCOMPRESSIBLE_MIMES:
        return True
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _INCOMPRESSIBLE_EXTS:
            return True
    return False


def compress_payload(
    raw: bytes,
    *,
    profile: str = DEFAULT_COMPRESSION_PROFILE,
    filename: str = "",
    mime_type: str = "",
) -> Tuple[int, bytes]:
    """Compress payload according to profile; falls back to CODEC_STORE if incompressible."""
    n = len(raw)
    if n < 64 or _looks_incompressible(filename, mime_type):
        return CODEC_STORE, raw

    prof = (profile or DEFAULT_COMPRESSION_PROFILE).strip().lower()
    if prof == "fast":
        comp = zlib.compress(raw, level=6)
        codec = CODEC_ZLIB
    else:
        # Dynamic LZMA2 dictionary size: bounded to payload size (64 KiB .. 32 MiB) so
        # small frames use minimal RAM while large documents/solid pages achieve max ratio!
        if prof == "balanced":
            preset = 6
            dict_cap = 8 * 1024 * 1024
        else:
            # "extreme": preset 9 | PRESET_EXTREME (capped to 32 MiB dict for fast Windows decode)
            preset = 9 | lzma.PRESET_EXTREME
            dict_cap = 32 * 1024 * 1024
        dict_size = max(65536, min(dict_cap, n))
        filters = [{"id": lzma.FILTER_LZMA2, "preset": preset, "dict_size": dict_size}]
        comp = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=filters)
        codec = CODEC_LZMA2

    if len(comp) + 8 >= n:
        return CODEC_STORE, raw
    return codec, comp


def decompress_payload(codec: int, comp: bytes, expected_crc32: Optional[int] = None) -> bytes:
    """Decompress a frame payload and verify CRC32 integrity."""
    if codec == CODEC_STORE:
        raw = comp
    elif codec == CODEC_ZLIB:
        raw = zlib.decompress(comp)
    elif codec == CODEC_LZMA2:
        raw = lzma.decompress(
            comp,
            format=lzma.FORMAT_RAW,
            filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 32 * 1024 * 1024}],
        )
    else:
        raise ValueError(f"Unsupported archive codec id: {codec}")
    if expected_crc32 is not None:
        actual = zlib.crc32(raw) & 0xFFFFFFFF
        if actual != (expected_crc32 & 0xFFFFFFFF):
            raise ValueError(
                f"Archive CRC32 mismatch (expected {expected_crc32:#010x}, got {actual:#010x})"
            )
    return raw


def _safe_scope_id(raw: str) -> str:
    clean = "".join(c for c in str(raw or "") if c.isalnum() or c in ("-", "_"))
    if not clean:
        raise ValueError(f"Invalid archive scope id: {raw!r}")
    return clean[:96]


class ChatArchiveStore:
    """Thread-safe manager for per-chat `.msarc` seekable archives and draft staging files."""

    def __init__(
        self,
        archive_dir: str | os.PathLike[str],
        *,
        compression_profile: str = DEFAULT_COMPRESSION_PROFILE,
        max_cache_bytes: int = 8 * 1024 * 1024,
        max_cache_entries: int = 24,
    ) -> None:
        self._dir_lock = threading.RLock()
        self._file_locks_guard = threading.Lock()
        self._file_locks: Dict[str, threading.RLock] = {}
        self._cache_lock = threading.Lock()
        self._lru: "OrderedDict[Tuple[str, int, int], bytes]" = OrderedDict()
        self._cache_bytes = 0
        self._max_cache_bytes = max(512 * 1024, int(max_cache_bytes))
        self._max_cache_entries = max(4, int(max_cache_entries))

        self.compression_profile = (
            compression_profile if compression_profile in VALID_COMPRESSION_PROFILES else DEFAULT_COMPRESSION_PROFILE
        )
        self._archive_dir = Path(archive_dir).expanduser().resolve()
        self._ensure_subdirs(self._archive_dir)

    @staticmethod
    def _ensure_subdirs(base: Path) -> None:
        (base / "chats").mkdir(parents=True, exist_ok=True)
        (base / "drafts").mkdir(parents=True, exist_ok=True)

    @property
    def archive_dir(self) -> Path:
        with self._dir_lock:
            return self._archive_dir

    def set_compression_profile(self, profile: str) -> str:
        prof = str(profile or "").strip().lower()
        if prof not in VALID_COMPRESSION_PROFILES:
            raise ValueError(f"Invalid compression_profile: {profile!r}")
        self.compression_profile = prof
        return prof

    def _lock_for(self, key: str) -> threading.RLock:
        with self._file_locks_guard:
            lk = self._file_locks.get(key)
            if lk is None:
                lk = threading.RLock()
                self._file_locks[key] = lk
            return lk

    def chat_archive_path(self, chat_id: str) -> Path:
        with self._dir_lock:
            return self._archive_dir / "chats" / f"{_safe_scope_id(chat_id)}.msarc"

    def draft_archive_path(self, att_id: str) -> Path:
        with self._dir_lock:
            return self._archive_dir / "drafts" / f"{_safe_scope_id(att_id)}.msarc"

    def _resolve_scope_path(self, scope: str, scope_id: str) -> Path:
        if scope == "draft":
            return self.draft_archive_path(scope_id)
        return self.chat_archive_path(scope_id)

    def clear_cache(self, scope_key_prefix: Optional[str] = None) -> None:
        with self._cache_lock:
            if scope_key_prefix is None:
                self._lru.clear()
                self._cache_bytes = 0
                return
            dead = [k for k in self._lru.keys() if k[0] == scope_key_prefix]
            for k in dead:
                val = self._lru.pop(k, b"")
                self._cache_bytes = max(0, self._cache_bytes - len(val))

    def _cache_get(self, cache_key: Tuple[str, int, int]) -> Optional[bytes]:
        with self._cache_lock:
            val = self._lru.get(cache_key)
            if val is not None:
                self._lru.move_to_end(cache_key)
            return val

    def _cache_put(self, cache_key: Tuple[str, int, int], raw: bytes) -> None:
        if len(raw) > self._max_cache_bytes // 2:
            return
        with self._cache_lock:
            old = self._lru.pop(cache_key, None)
            if old is not None:
                self._cache_bytes = max(0, self._cache_bytes - len(old))
            self._lru[cache_key] = raw
            self._cache_bytes += len(raw)
            while (
                len(self._lru) > self._max_cache_entries
                or self._cache_bytes > self._max_cache_bytes
            ) and self._lru:
                _, evicted = self._lru.popitem(last=False)
                self._cache_bytes = max(0, self._cache_bytes - len(evicted))

    def append_frame(
        self,
        scope: str,
        scope_id: str,
        kind: int,
        raw_bytes: bytes,
        *,
        key: str = "",
        filename: str = "",
        mime_type: str = "",
    ) -> Dict[str, Any]:
        """Compress and append one frame into a chat or draft `.msarc` container."""
        self._raise_if_recovery_backup(scope, scope_id)
        codec, comp = compress_payload(
            raw_bytes,
            profile=self.compression_profile,
            filename=filename,
            mime_type=mime_type,
        )
        crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
        key_bytes = (key or "").encode("utf-8")[:512]
        hdr = FRAME_HDR_STRUCT.pack(
            FRAME_MAGIC,
            int(kind) & 0xFF,
            int(codec) & 0xFF,
            0,
            len(raw_bytes),
            len(comp),
            crc,
            len(key_bytes),
            0,
        )
        frame_blob = hdr + key_bytes + comp

        with self._dir_lock:
            path = self._resolve_scope_path(scope, scope_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            lk = self._lock_for(f"{scope}:{scope_id}")
            with lk:
                if not path.exists() or path.stat().st_size == 0:
                    with open(path, "wb") as fh:
                        fh.write(FILE_MAGIC)
                        offset = fh.tell()
                        fh.write(frame_blob)
                        fh.flush()
                        os.fsync(fh.fileno())
                else:
                    with open(path, "r+b") as fh:
                        fh.seek(0, os.SEEK_END)
                        offset = fh.tell()
                        fh.write(frame_blob)
                        fh.flush()
                        os.fsync(fh.fileno())

        total_len = len(frame_blob)
        cache_key = (f"{scope}:{scope_id}", offset, total_len)
        self._cache_put(cache_key, raw_bytes)
        return {
            "offset": offset,
            "length": total_len,
            "raw_bytes": len(raw_bytes),
            "compressed_bytes": len(comp),
            "codec": CODEC_NAMES.get(codec, "store"),
            "crc32": crc,
        }

    def _raise_if_recovery_backup(self, scope: str, scope_id: str) -> None:
        """Fail closed on chat recovery artifacts before cache or frame access."""
        if scope != "chat":
            return
        backup_path = self.chat_archive_backup_path(scope_id)
        if backup_path.exists():
            raise RuntimeError(
                f"Archive recovery required for chat {scope_id}: recovery backup exists at {backup_path}; "
                "manual recovery is required before archive frame reads"
            )

    def read_frame_bytes(
        self,
        scope: str,
        scope_id: str,
        offset: int,
        length: int,
    ) -> bytes:
        """Seek directly to `(offset, length)` and decompress+CRC-verify one frame on the fly."""
        self._raise_if_recovery_backup(scope, scope_id)
        cache_key = (f"{scope}:{scope_id}", int(offset), int(length))
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        with self._dir_lock:
            path = self._resolve_scope_path(scope, scope_id)
            if not path.is_file():
                raise FileNotFoundError(f"Archive file missing: {path}")
            lk = self._lock_for(f"{scope}:{scope_id}")
            with lk:
                with open(path, "rb") as fh:
                    fh.seek(int(offset))
                    frame_blob = fh.read(int(length))

        if len(frame_blob) < FRAME_HDR_SIZE:
            raise ValueError(f"Truncated archive frame at offset {offset} in {path}")
        magic, _kind, codec, _flags, raw_len, comp_len, crc, key_len, _res = FRAME_HDR_STRUCT.unpack(
            frame_blob[:FRAME_HDR_SIZE]
        )
        if magic != FRAME_MAGIC:
            raise ValueError(f"Corrupt archive frame magic at offset {offset} in {path}")
        payload_start = FRAME_HDR_SIZE + key_len
        payload_end = payload_start + comp_len
        if payload_end > len(frame_blob):
            raise ValueError(f"Truncated archive frame payload at offset {offset} in {path}")
        raw = decompress_payload(codec, frame_blob[payload_start:payload_end], expected_crc32=crc)
        if len(raw) != raw_len:
            raise ValueError(f"Archive frame size mismatch (expected {raw_len}, got {len(raw)})")
        self._cache_put(cache_key, raw)
        return raw

    def read_json_frame(self, scope: str, scope_id: str, offset: int, length: int) -> Any:
        raw = self.read_frame_bytes(scope, scope_id, offset, length)
        return json.loads(raw.decode("utf-8"))

    def copy_raw_frame(
        self,
        src_scope: str,
        src_id: str,
        src_offset: int,
        src_length: int,
        dst_scope: str,
        dst_id: str,
    ) -> Tuple[int, int]:
        """Copy an already-compressed frame byte-for-byte into another archive (zero re-compression!)."""
        self._raise_if_recovery_backup(src_scope, src_id)
        self._raise_if_recovery_backup(dst_scope, dst_id)
        with self._dir_lock:
            src_path = self._resolve_scope_path(src_scope, src_id)
            if not src_path.is_file():
                raise FileNotFoundError(f"Source archive missing: {src_path}")
            lk_src = self._lock_for(f"{src_scope}:{src_id}")
            with lk_src:
                with open(src_path, "rb") as fh:
                    fh.seek(int(src_offset))
                    frame_blob = fh.read(int(src_length))
            if len(frame_blob) != int(src_length) or frame_blob[:4] != FRAME_MAGIC:
                raise ValueError(f"Invalid source archive frame at {src_offset} in {src_path}")

            dst_path = self._resolve_scope_path(dst_scope, dst_id)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            lk_dst = self._lock_for(f"{dst_scope}:{dst_id}")
            with lk_dst:
                if not dst_path.exists() or dst_path.stat().st_size == 0:
                    with open(dst_path, "wb") as fh:
                        fh.write(FILE_MAGIC)
                        new_offset = fh.tell()
                        fh.write(frame_blob)
                        fh.flush()
                        os.fsync(fh.fileno())
                else:
                    with open(dst_path, "r+b") as fh:
                        fh.seek(0, os.SEEK_END)
                        new_offset = fh.tell()
                        fh.write(frame_blob)
                        fh.flush()
                        os.fsync(fh.fileno())
        return new_offset, len(frame_blob)

    def chat_archive_backup_path(self, chat_id: str) -> Path:
        return Path(str(self.chat_archive_path(chat_id)) + ".bak")

    def backup_chat_archive(self, chat_id: str) -> bool:
        """Atomically preserve the current chat archive bytes before a rewrite.

        Returns False when no archive exists. An existing backup is never overwritten:
        after a hard crash it must be resolved before another compaction can start.
        """
        with self._dir_lock:
            path = self.chat_archive_path(chat_id)
            backup_path = self.chat_archive_backup_path(chat_id)
            tmp_path = Path(str(backup_path) + ".tmp")
            lk = self._lock_for(f"chat:{chat_id}")
            with lk:
                self.clear_cache(f"chat:{chat_id}")
                if backup_path.exists():
                    raise RuntimeError(f"Archive recovery backup already exists; resolve it before compaction: {backup_path}")
                if not path.is_file():
                    try:
                        tmp_path.unlink()
                    except FileNotFoundError:
                        pass
                    return False
                try:
                    with open(path, "rb") as src, open(tmp_path, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                        dst.flush()
                        os.fsync(dst.fileno())
                    os.replace(tmp_path, backup_path)
                except Exception:
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                    raise
                return True

    def restore_chat_archive(self, chat_id: str) -> bool:
        """Atomically restore a backup after a failed DB remap; returns False if none exists."""
        with self._dir_lock:
            path = self.chat_archive_path(chat_id)
            backup_path = self.chat_archive_backup_path(chat_id)
            lk = self._lock_for(f"chat:{chat_id}")
            with lk:
                self.clear_cache(f"chat:{chat_id}")
                if not backup_path.is_file():
                    return False
                os.replace(backup_path, path)
                self.clear_cache(f"chat:{chat_id}")
                return True

    def discard_chat_archive_backup(self, chat_id: str) -> bool:
        """Discard a backup after the corresponding DB remap committed successfully."""
        with self._dir_lock:
            backup_path = self.chat_archive_backup_path(chat_id)
            lk = self._lock_for(f"chat:{chat_id}")
            with lk:
                try:
                    backup_path.unlink()
                    return True
                except FileNotFoundError:
                    return False

    def rewrite_chat_archive(
        self,
        chat_id: str,
        live_spans: Sequence[Tuple[int, int]],
    ) -> Dict[Tuple[int, int], Tuple[int, int]]:
        """Compact a chat `.msarc` file by keeping ONLY referenced `(offset, length)` frames.

        Returns mapping `{(old_offset, old_length): (new_offset, new_length)}`.
        If `live_spans` is empty, removes the archive file cleanly.
        """
        unique_spans = list(dict.fromkeys((int(o), int(l)) for o, l in live_spans if int(l) > 0))
        mapping: Dict[Tuple[int, int], Tuple[int, int]] = {}
        with self._dir_lock:
            path = self.chat_archive_path(chat_id)
            lk = self._lock_for(f"chat:{chat_id}")
            with lk:
                self.clear_cache(f"chat:{chat_id}")
                if not unique_spans:
                    if path.exists():
                        try:
                            path.unlink()
                        except OSError:
                            pass
                    return mapping
                if not path.is_file():
                    return mapping
                tmp_path = path.with_suffix(".msarc.tmp")
                try:
                    with open(path, "rb") as src, open(tmp_path, "wb") as dst:
                        dst.write(FILE_MAGIC)
                        for old_off, old_len in unique_spans:
                            src.seek(old_off)
                            blob = src.read(old_len)
                            if len(blob) != old_len or blob[:4] != FRAME_MAGIC:
                                raise ValueError(f"Corrupt frame during archive compact at {old_off}")
                            new_off = dst.tell()
                            dst.write(blob)
                            mapping[(old_off, old_len)] = (new_off, old_len)
                        dst.flush()
                        os.fsync(dst.fileno())
                    os.replace(tmp_path, path)
                except Exception:
                    try:
                        if tmp_path.exists():
                            tmp_path.unlink()
                    except OSError:
                        pass
                    raise
        return mapping

    def delete_chat_archive(self, chat_id: str) -> bool:
        with self._dir_lock:
            path = self.chat_archive_path(chat_id)
            backup_path = self.chat_archive_backup_path(chat_id)
            lk = self._lock_for(f"chat:{chat_id}")
            with lk:
                self.clear_cache(f"chat:{chat_id}")
                removed = False
                for candidate in (path, backup_path, Path(str(backup_path) + ".tmp")):
                    if candidate.exists():
                        try:
                            candidate.unlink()
                            removed = True
                        except OSError:
                            return False
                return removed

    def delete_draft_archive(self, att_id: str) -> bool:
        with self._dir_lock:
            path = self.draft_archive_path(att_id)
            lk = self._lock_for(f"draft:{att_id}")
            with lk:
                self.clear_cache(f"draft:{att_id}")
                if path.exists():
                    try:
                        path.unlink()
                        return True
                    except OSError:
                        return False
        return False

    def inspect_archive(self, path: Path) -> Dict[str, Any]:
        """Inspect a single `.msarc` file header/frames for stats & integrity."""
        if not path.is_file():
            return {
                "exists": False,
                "path": str(path),
                "file_bytes": 0,
                "raw_bytes": 0,
                "compressed_bytes": 0,
                "frame_count": 0,
                "ratio": 1.0,
                "saved_pct": 0.0,
            }
        file_bytes = path.stat().st_size
        raw_total = 0
        comp_total = 0
        frames = 0
        with open(path, "rb") as fh:
            magic = fh.read(len(FILE_MAGIC))
            if magic != FILE_MAGIC:
                return {
                    "exists": True,
                    "path": str(path),
                    "file_bytes": file_bytes,
                    "raw_bytes": 0,
                    "compressed_bytes": file_bytes,
                    "frame_count": 0,
                    "ratio": 1.0,
                    "saved_pct": 0.0,
                    "corrupt": True,
                }
            while True:
                hdr_bytes = fh.read(FRAME_HDR_SIZE)
                if len(hdr_bytes) < FRAME_HDR_SIZE:
                    break
                f_magic, _kind, _codec, _flags, raw_len, comp_len, _crc, key_len, _res = FRAME_HDR_STRUCT.unpack(
                    hdr_bytes
                )
                if f_magic != FRAME_MAGIC:
                    break
                fh.seek(key_len + comp_len, os.SEEK_CUR)
                raw_total += raw_len
                comp_total += comp_len
                frames += 1
        ratio = round(raw_total / max(1, file_bytes), 2) if raw_total > 0 else 1.0
        saved_pct = round(max(0.0, (1.0 - (file_bytes / max(1, raw_total))) * 100.0), 1) if raw_total > 0 else 0.0
        return {
            "exists": True,
            "path": str(path),
            "file_bytes": file_bytes,
            "raw_bytes": raw_total,
            "compressed_bytes": comp_total,
            "frame_count": frames,
            "ratio": ratio,
            "saved_pct": saved_pct,
        }

    def get_chat_archive_stats(self, chat_id: str) -> Dict[str, Any]:
        with self._dir_lock:
            p = self.chat_archive_path(chat_id)
            lk = self._lock_for(f"chat:{chat_id}")
            with lk:
                return self.inspect_archive(p)

    def get_total_stats(self) -> Dict[str, Any]:
        with self._dir_lock:
            base = self._archive_dir
            chats_dir = base / "chats"
            drafts_dir = base / "drafts"
            chat_files = sorted(chats_dir.glob("*.msarc")) if chats_dir.is_dir() else []
            draft_files = sorted(drafts_dir.glob("*.msarc")) if drafts_dir.is_dir() else []
            total_file_bytes = 0
            total_raw_bytes = 0
            total_frames = 0
            for p in chat_files:
                info = self.inspect_archive(p)
                total_file_bytes += int(info["file_bytes"])
                total_raw_bytes += int(info["raw_bytes"])
                total_frames += int(info["frame_count"])
            draft_bytes = sum(p.stat().st_size for p in draft_files if p.is_file())
            ratio = round(total_raw_bytes / max(1, total_file_bytes), 2) if total_raw_bytes > 0 else 1.0
            saved_pct = (
                round(max(0.0, (1.0 - (total_file_bytes / max(1, total_raw_bytes))) * 100.0), 1)
                if total_raw_bytes > 0
                else 0.0
            )
            return {
                "archive_dir": str(base),
                "chat_archive_count": len(chat_files),
                "draft_archive_count": len(draft_files),
                "archive_file_bytes": total_file_bytes,
                "archive_raw_bytes": total_raw_bytes,
                "draft_bytes": draft_bytes,
                "frame_count": total_frames,
                "compression_ratio": ratio,
                "saved_pct": saved_pct,
                "compression_profile": self.compression_profile,
            }

    def migrate_archive_dir(self, new_dir: str | os.PathLike[str], *, move_files: bool = True) -> Dict[str, Any]:
        """Safely switch live `archive_dir`, optionally moving & verifying all existing `.msarc` files."""
        target = validate_writable_directory(str(new_dir))
        with self._dir_lock:
            old_dir = self._archive_dir
            recovery_files = sorted((old_dir / "chats").glob("*.msarc.bak")) + sorted(
                (old_dir / "chats").glob("*.msarc.bak.tmp")
            )
            if recovery_files:
                raise RuntimeError(f"Resolve archive recovery backups before migration: {recovery_files[0]}")
            if target == old_dir:
                return {"moved_files": 0, "moved_bytes": 0, "old_dir": str(old_dir), "new_dir": str(target)}
            self._ensure_subdirs(target)
            moved_files = 0
            moved_bytes = 0
            copied_pairs: List[Tuple[Path, Path]] = []
            if move_files:
                for sub in ("chats", "drafts"):
                    src_sub = old_dir / sub
                    dst_sub = target / sub
                    if not src_sub.is_dir():
                        continue
                    for src_file in sorted(src_sub.glob("*.msarc")):
                        dst_file = dst_sub / src_file.name
                        tmp_dst = dst_file.with_suffix(".msarc.migtmp")
                        shutil.copy2(src_file, tmp_dst)
                        if tmp_dst.stat().st_size != src_file.stat().st_size:
                            tmp_dst.unlink(missing_ok=True)
                            raise IOError(f"Size verification failed migrating {src_file.name}")
                        os.replace(tmp_dst, dst_file)
                        moved_files += 1
                        moved_bytes += dst_file.stat().st_size
                        copied_pairs.append((src_file, dst_file))

            # Flip active directory atomically after all copies verified.
            self.clear_cache()
            self._archive_dir = target

            # Remove old source files only AFTER the swap succeeded.
            for src_file, _dst in copied_pairs:
                try:
                    src_file.unlink()
                except OSError:
                    pass
        return {
            "moved_files": moved_files,
            "moved_bytes": moved_bytes,
            "old_dir": str(old_dir),
            "new_dir": str(target),
        }
