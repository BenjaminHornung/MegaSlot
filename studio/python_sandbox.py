"""OS-Kernel-Enforced Windows AppContainer + Job Object Python Sandbox (Block C).

Pure Python 3 stdlib + Win32 `ctypes` (`userenv.dll`, `kernel32.dll`, `advapi32.dll`).
NEVER falls back to an unsandboxed subprocess: if AppContainer isolation cannot be
verified via real escape tests (home-dir read blocked + network blocked + math works),
`run_python` refuses execution cleanly!

Hard OS-kernel guarantees:
  - Zero-capability Windows AppContainer (`CapabilityCount = 0`):
      * No outbound/inbound internet or loopback network sockets (`WSAEACCES` / timeout).
      * No read/write access to `%USERPROFILE%`, Documents, `.megaslot`, etc. (`PermissionError`).
      * Read-only (`RX`) access strictly to the staged Python runtime and per-call `in/` folder.
      * Read/Write (`M`) access strictly to the per-call `out/` folder.
  - Windows Job Object (`CREATE_SUSPENDED` -> `AssignProcessToJobObject` -> `ResumeThread`):
      * Hard 512 MiB process & job memory limit.
      * Max 4 active child processes (anti-fork-bomb).
      * `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + hard 10s wall-clock timeout with `TerminateJobObject`.
      * After main-process exit/timeout, ALL remaining job processes are terminated and
        drained (ActiveProcesses == 0) BEFORE any output collection, so no surviving
        child can keep writing to `out/` or the stdout pipe while files are read.
  - Output capped at 4,000 chars stdout/stderr; up to 5 output files (<= 10 MiB total,
    <= 10 MiB per file) collected from `out/` through opened handles with fstat
    regular-file/symlink checks, bounded streaming reads (never unbounded read_bytes),
    and post-read size/mtime/ctime change validation (growing/changing files are
    rejected) before registration as downloadable Studio attachments.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from studio.attachments import ALLOWED_EXTS, process_attachment, sanitize_filename
from studio.memory_bank import TAINT_ATTACHMENT, clamp_taint

SANDBOX_APPCONTAINER_NAME = "MegaSlot.Studio.PySandbox.v1"
SANDBOX_TIMEOUT_SEC = 10.0
SANDBOX_MAX_MEMORY_BYTES = 512 * 1024 * 1024
SANDBOX_MAX_ACTIVE_PROCESSES = 4
SANDBOX_MAX_OUTPUT_CHARS = 4_000
SANDBOX_MAX_OUT_FILES = 5
SANDBOX_MAX_OUT_TOTAL_BYTES = 10 * 1024 * 1024
SANDBOX_MAX_OUT_FILE_BYTES = SANDBOX_MAX_OUT_TOTAL_BYTES  # strict per-file cap (== total budget)
SANDBOX_MAX_OUT_DISK_BYTES = 64 * 1024 * 1024  # P1-5: hard runtime disk quota on out/
SANDBOX_MAX_IN_TOTAL_BYTES = 25 * 1024 * 1024

# P2 finding 8: bounded output collection + job-drain tuning.
_OUT_READ_CHUNK_BYTES = 64 * 1024
_FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
_JOB_DRAIN_TIMEOUT_SEC = 2.0
_JOB_DRAIN_POLL_SEC = 0.015
_OUT_DISK_POLL_MS = 100

RUN_PYTHON_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute Python code inside an isolated offline Windows AppContainer sandbox "
            "(no network, no access to user files, 10s timeout, 512 MiB RAM limit). "
            "Use for exact math, statistics, date math, parsing, simulations, or generating "
            "downloadable files. Read attached chat inputs from os.environ['IN_DIR'] (read-only) "
            "and write downloadable output files to os.environ['OUT_DIR'] (up to 5 files)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python 3 source code to execute in the isolated sandbox.",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Optional execution timeout in seconds (1-10, default 10).",
                    "default": 10,
                },
            },
            "required": ["code"],
        },
    },
}

CANONICAL_COMPUTE_TOOLS: List[Dict[str, Any]] = [RUN_PYTHON_SCHEMA]
COMPUTE_TOOL_NAMES = frozenset({"run_python"})

_IS_WINDOWS = sys.platform == "win32"

if _IS_WINDOWS:
    import ctypes.wintypes as wt

    _PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    _PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
    _EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    _CREATE_NO_WINDOW = 0x08000000
    _CREATE_SUSPENDED = 0x00000004
    _STARTF_USESTDHANDLES = 0x00000100
    _HANDLE_FLAG_INHERIT = 0x00000001
    _WAIT_OBJECT_0 = 0x00000000
    _WAIT_TIMEOUT = 0x00000102
    _JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
    _JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    _JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    _JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION = 8

    class _SECURITY_CAPABILITIES(ctypes.Structure):
        _fields_ = [
            ("AppContainerSid", ctypes.c_void_p),
            ("Capabilities", ctypes.c_void_p),
            ("CapabilityCount", wt.DWORD),
            ("Reserved", wt.DWORD),
        ]

    class _STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("lpReserved", wt.LPWSTR),
            ("lpDesktop", wt.LPWSTR),
            ("lpTitle", wt.LPWSTR),
            ("dwX", wt.DWORD),
            ("dwY", wt.DWORD),
            ("dwXSize", wt.DWORD),
            ("dwYSize", wt.DWORD),
            ("dwXCountChars", wt.DWORD),
            ("dwYCountChars", wt.DWORD),
            ("dwFillAttribute", wt.DWORD),
            ("dwFlags", wt.DWORD),
            ("wShowWindow", wt.WORD),
            ("cbReserved2", wt.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wt.HANDLE),
            ("hStdOutput", wt.HANDLE),
            ("hStdError", wt.HANDLE),
            ("lpAttributeList", ctypes.c_void_p),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wt.HANDLE),
            ("hThread", wt.HANDLE),
            ("dwProcessId", wt.DWORD),
            ("dwThreadId", wt.DWORD),
        ]

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wt.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wt.BOOL),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", ctypes.c_int64),
            ("TotalKernelTime", ctypes.c_int64),
            ("ThisPeriodTotalUserTime", ctypes.c_int64),
            ("ThisPeriodTotalKernelTime", ctypes.c_int64),
            ("TotalPageFaultCount", wt.DWORD),
            ("TotalProcesses", wt.DWORD),
            ("ActiveProcesses", wt.DWORD),
            ("TotalTerminatedProcesses", wt.DWORD),
        ]

    class _JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicInfo", _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
        ]


def _discover_non_store_python() -> Optional[Path]:
    """Find a standard (non-WindowsApps MSIX) Python runtime directory readable by AppContainer."""
    candidates: List[Path] = []
    env_py = (os.environ.get("MEGASLOT_SANDBOX_PYTHON") or "").strip()
    if env_py:
        p = Path(env_py)
        candidates.append(p.parent if p.is_file() else p)

    # Check standard Python installs (excluding WindowsApps Store MSIX packages).
    local_app = os.environ.get("LOCALAPPDATA") or ""
    if local_app:
        prog_py = Path(local_app) / "Programs" / "Python"
        if prog_py.is_dir():
            for child in sorted(prog_py.iterdir(), reverse=True):
                if child.is_dir() and (child / "python.exe").is_file():
                    candidates.append(child)
    for root in (Path("C:\\"), Path("C:\\Program Files")):
        if root.is_dir():
            try:
                for child in sorted(root.glob("Python3*"), reverse=True):
                    if child.is_dir() and (child / "python.exe").is_file():
                        candidates.append(child)
            except OSError:
                pass

    base_pref = Path(sys.base_prefix)
    if "windowsapps" not in str(base_pref).lower() and (base_pref / "python.exe").is_file():
        candidates.append(base_pref)

    for cand in candidates:
        if "windowsapps" in str(cand).lower():
            continue
        if (cand / "python.exe").is_file():
            return cand.resolve()
    return None


def _build_env_block(env_map: Dict[str, str]) -> ctypes.Array:
    """Build a null-terminated UTF-16LE Windows environment block for CreateProcessW."""
    raw = ("\x00".join(f"{k}={v}" for k, v in sorted(env_map.items())) + "\x00\x00").encode("utf-16-le")
    return ctypes.create_string_buffer(raw)


def _is_reparse_point(st: os.stat_result) -> bool:
    """True when a stat result carries the Windows reparse-point attribute (symlink/junction)."""
    attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _same_file_identity(a: os.stat_result, b: os.stat_result) -> bool:
    """Best-effort check that two stat results describe the same underlying file."""
    if int(a.st_dev) != int(b.st_dev):
        return False
    ino_a = int(getattr(a, "st_ino", 0) or 0)
    ino_b = int(getattr(b, "st_ino", 0) or 0)
    if ino_a or ino_b:
        return ino_a == ino_b
    # No stable file index on this platform: fall back to size + mtime identity.
    return (
        int(a.st_size) == int(b.st_size)
        and int(getattr(a, "st_mtime_ns", 0) or 0) == int(getattr(b, "st_mtime_ns", 0) or 0)
    )


def _collect_sandbox_output_files(out_dir: Path) -> List[Dict[str, Any]]:
    """Collect sandbox ``out/`` files through opened handles with bounded streaming reads.

    P2 finding 8 hardening — every check runs against the OPEN handle (fstat), never a
    path a writer could swap mid-collection:
      * ``lstat`` rejects symlinks / reparse points / non-regular files before opening;
      * ``fstat`` on the open handle re-checks regular-file + reparse-point and that the
        handle refers to the same file ``lstat`` saw;
      * reads stream in fixed-size chunks under a strict per-file cap AND the remaining
        cumulative byte budget (never an unbounded ``read_bytes``);
      * a post-read ``fstat`` must show identical size/mtime/ctime, otherwise the file is
        rejected as growing/changing (any overshoot is truncated to the validated size).
    """
    collected: List[Dict[str, Any]] = []
    total_bytes = 0
    try:
        entries = sorted(out_dir.iterdir())
    except OSError:
        return collected
    for fp in entries:
        if len(collected) >= SANDBOX_MAX_OUT_FILES or total_bytes >= SANDBOX_MAX_OUT_TOTAL_BYTES:
            break
        if fp.suffix.lower() not in ALLOWED_EXTS:
            continue
        try:
            lst = os.lstat(fp)
        except OSError:
            continue
        # Reject anything that is not a plain regular file BEFORE opening it.
        if not stat.S_ISREG(lst.st_mode) or stat.S_ISLNK(lst.st_mode) or _is_reparse_point(lst):
            continue
        if lst.st_size <= 0:
            continue
        # Strict per-file cap = min(per-file limit, remaining cumulative budget).
        file_cap = min(SANDBOX_MAX_OUT_FILE_BYTES, SANDBOX_MAX_OUT_TOTAL_BYTES - total_bytes)
        if lst.st_size > file_cap:
            continue
        fd: Optional[int] = None
        try:
            fd = os.open(fp, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0))
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or _is_reparse_point(fst):
                continue
            if not _same_file_identity(lst, fst):
                continue
            if fst.st_size <= 0 or fst.st_size > file_cap:
                continue
            # Bounded streaming read: never more than fst.st_size bytes, in fixed chunks,
            # and never past file_cap even if the file grows while being read.
            buf = bytearray()
            while len(buf) < fst.st_size:
                want = min(_OUT_READ_CHUNK_BYTES, fst.st_size - len(buf), file_cap - len(buf))
                if want <= 0:
                    break
                chunk = os.read(fd, want)
                if not chunk:
                    break
                buf += chunk
            post = os.fstat(fd)
            # Post-read validation: reject files that grew or changed during the read.
            if (
                post.st_size != fst.st_size
                or post.st_mtime_ns != fst.st_mtime_ns
                or post.st_ctime_ns != fst.st_ctime_ns
            ):
                continue
            if len(buf) > fst.st_size:
                del buf[fst.st_size:]  # truncate safely to the validated stable size
            if len(buf) != fst.st_size:
                continue  # short read (file shrank mid-read) -> reject
        except OSError:
            continue
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        total_bytes += len(buf)
        collected.append({"filename": sanitize_filename(fp.name), "bytes": bytes(buf)})
    return collected


def _job_active_processes(kernel32: Any, h_job: Any) -> Optional[int]:
    """Number of live processes currently in the Job Object, or None if the query fails."""
    if not _IS_WINDOWS:
        return None
    try:
        acct = _JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION()
        ret_len = wt.DWORD(0)
        ok = kernel32.QueryInformationJobObject(
            h_job,
            _JOB_OBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION,
            ctypes.byref(acct),
            ctypes.sizeof(acct),
            ctypes.byref(ret_len),
        )
        if not ok:
            return None
        return int(acct.BasicInfo.ActiveProcesses)
    except Exception:
        return None


def _terminate_and_drain_job(kernel32: Any, h_job: Any, *, exit_code: int, timeout_s: float) -> bool:
    """Terminate ALL remaining processes in the Job Object and wait until none can write.

    Called after the main process has exited (or timed out) and BEFORE any output
    collection, so no surviving child can keep writing to ``out/`` or the stdout pipe
    while files are read. Re-terminates on every poll iteration to also catch processes
    spawned while termination was in flight. Returns True only when the job is confirmed
    empty (ActiveProcesses == 0) before the bounded deadline; False means callers must
    NOT collect output files (writers may still be alive). Never blocks past ``timeout_s``.
    """
    if not _IS_WINDOWS:
        return False
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    while True:
        try:
            kernel32.TerminateJobObject(h_job, int(exit_code) & 0xFFFFFFFF)
        except Exception:
            pass
        active = _job_active_processes(kernel32, h_job)
        if active == 0:
            return True
        if active is None:
            # Accounting query unavailable: fall back to the job-handle signaled state
            # (a job object is signaled once every process in it has exited).
            try:
                if kernel32.WaitForSingleObject(h_job, 0) == _WAIT_OBJECT_0:
                    return True
            except Exception:
                pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(_JOB_DRAIN_POLL_SEC)


class WindowsAppContainerSandbox:
    """OS-enforced Windows AppContainer + Job Object Python execution sandbox."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()  # P1-4: serialize CreateProcessW handle inheritance
        self._init_done = False
        self._available = False
        self._init_error = ""
        self._psid: Optional[ctypes.c_void_p] = None
        self._sid_str: str = ""
        self._python_dir: Optional[Path] = None
        self._verified_isolation: Optional[bool] = None
        self._verify_report: Dict[str, Any] = {}

    def _ensure_initialized(self) -> Tuple[bool, str]:
        with self._lock:
            if self._init_done:
                return self._available, self._init_error
            self._init_done = True
            if not _IS_WINDOWS:
                self._init_error = "AppContainer sandbox requires Windows"
                return False, self._init_error
            py_dir = _discover_non_store_python()
            if py_dir is None:
                self._init_error = "No non-Store Python runtime found for AppContainer (set MEGASLOT_SANDBOX_PYTHON)"
                return False, self._init_error
            try:
                userenv = ctypes.WinDLL("userenv.dll", use_last_error=True)
                kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
                advapi32 = ctypes.WinDLL("advapi32.dll", use_last_error=True)

                userenv.CreateAppContainerProfile.argtypes = [
                    wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(ctypes.c_void_p)
                ]
                userenv.CreateAppContainerProfile.restype = ctypes.c_long
                userenv.DeriveAppContainerSidFromAppContainerName.argtypes = [
                    wt.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)
                ]
                userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
                advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wt.LPWSTR)]
                advapi32.ConvertSidToStringSidW.restype = wt.BOOL

                psid = ctypes.c_void_p()
                hr = userenv.CreateAppContainerProfile(
                    SANDBOX_APPCONTAINER_NAME,
                    "MegaSlot Studio Python Sandbox",
                    "Zero-capability offline Python sandbox",
                    None,
                    0,
                    ctypes.byref(psid),
                )
                if hr != 0:
                    hr2 = userenv.DeriveAppContainerSidFromAppContainerName(
                        SANDBOX_APPCONTAINER_NAME, ctypes.byref(psid)
                    )
                    if hr2 != 0:
                        self._init_error = f"DeriveAppContainerSid failed (hr={hr:#x}, hr2={hr2:#x})"
                        return False, self._init_error

                sid_ptr = wt.LPWSTR()
                if not advapi32.ConvertSidToStringSidW(psid, ctypes.byref(sid_ptr)):
                    self._init_error = "ConvertSidToStringSidW failed"
                    return False, self._init_error
                sid_str = str(sid_ptr.value or "")
                kernel32.LocalFree(sid_ptr)

                # Grant AppContainer SID RX on the Python runtime ONCE (marker cached in ~/.megaslot).
                marker_dir = Path.home() / ".megaslot"
                marker_dir.mkdir(parents=True, exist_ok=True)
                marker_key = hashlib.sha256(f"{py_dir}|{sid_str}".encode("utf-8")).hexdigest()[:16]
                marker_file = marker_dir / f".sandbox_py_acl_{marker_key}"
                if not marker_file.is_file():
                    res_acl = subprocess.run(
                        ["icacls", str(py_dir), "/grant", f"*{sid_str}:(OI)(CI)(RX)", "/Q"],
                        capture_output=True,
                        timeout=30,
                    )
                    if res_acl.returncode != 0:
                        self._init_error = f"Failed to grant AppContainer RX on Python runtime: {res_acl.stderr.decode(errors='replace')[:200]}"
                        return False, self._init_error
                    try:
                        marker_file.write_text(str(py_dir), encoding="utf-8")
                    except OSError:
                        pass

                self._psid = psid
                self._sid_str = sid_str
                self._python_dir = py_dir
                self._available = True
                return True, ""
            except Exception as exc:
                self._init_error = f"AppContainer init error: {exc}"
                return False, self._init_error

    def _run_raw_in_container(
        self,
        code: str,
        *,
        input_files: Optional[Dict[str, bytes]] = None,
        timeout_s: float = SANDBOX_TIMEOUT_SEC,
        memory_bytes: int = SANDBOX_MAX_MEMORY_BYTES,
    ) -> Dict[str, Any]:
        ok_init, err_init = self._ensure_initialized()
        if not ok_init or self._psid is None or self._python_dir is None:
            return {
                "ok": False,
                "exit_code": -1,
                "output": "",
                "error": err_init or "AppContainer sandbox unavailable",
                "output_files": [],
                "timed_out": False,
            }

        eff_timeout = max(0.5, min(SANDBOX_TIMEOUT_SEC, float(timeout_s or SANDBOX_TIMEOUT_SEC)))
        kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)

        # Configure ALL Win32 prototypes explicitly (64-bit pointer/HANDLE safety!).
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wt.HANDLE
        kernel32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
        kernel32.SetInformationJobObject.restype = wt.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wt.BOOL
        kernel32.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
        kernel32.TerminateJobObject.restype = wt.BOOL
        kernel32.QueryInformationJobObject.argtypes = [
            wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)
        ]
        kernel32.QueryInformationJobObject.restype = wt.BOOL
        kernel32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
        kernel32.TerminateProcess.restype = wt.BOOL
        kernel32.ResumeThread.argtypes = [wt.HANDLE]
        kernel32.ResumeThread.restype = wt.DWORD
        kernel32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
        kernel32.WaitForSingleObject.restype = wt.DWORD
        kernel32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
        kernel32.GetExitCodeProcess.restype = wt.BOOL
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        kernel32.CloseHandle.restype = wt.BOOL
        kernel32.CreatePipe.argtypes = [ctypes.POINTER(wt.HANDLE), ctypes.POINTER(wt.HANDLE), ctypes.c_void_p, wt.DWORD]
        kernel32.CreatePipe.restype = wt.BOOL
        kernel32.SetHandleInformation.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD]
        kernel32.SetHandleInformation.restype = wt.BOOL
        kernel32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
        kernel32.ReadFile.restype = wt.BOOL
        kernel32.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wt.DWORD, wt.DWORD, ctypes.POINTER(ctypes.c_size_t)]
        kernel32.InitializeProcThreadAttributeList.restype = wt.BOOL
        kernel32.UpdateProcThreadAttribute.argtypes = [
            ctypes.c_void_p, wt.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p
        ]
        kernel32.UpdateProcThreadAttribute.restype = wt.BOOL
        kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
        kernel32.DeleteProcThreadAttributeList.restype = None
        kernel32.CreateProcessW.argtypes = [
            wt.LPCWSTR, wt.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wt.BOOL,
            wt.DWORD, ctypes.c_void_p, wt.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p
        ]
        kernel32.CreateProcessW.restype = wt.BOOL

        def _measure_dir_bytes(d: Path) -> int:
            total_b = 0
            try:
                for root_d, _dirs, fns in os.walk(d):
                    for fn in fns:
                        fp = Path(root_d) / fn
                        try:
                            st_f = fp.lstat()
                            total_b += max(0, int(st_f.st_size))
                        except OSError:
                            continue
            except OSError:
                pass
            return total_b

        with self._run_lock, tempfile.TemporaryDirectory(
            prefix="ms_pybox_", ignore_cleanup_errors=True
        ) as td:
            work_dir = Path(td)
            in_dir = work_dir / "in"
            out_dir = work_dir / "out"
            in_dir.mkdir()
            out_dir.mkdir()

            # Copy read-only input files into in/
            total_in = 0
            for raw_name, raw_bytes in (input_files or {}).items():
                if not raw_bytes:
                    continue
                if total_in + len(raw_bytes) > SANDBOX_MAX_IN_TOTAL_BYTES:
                    break
                safe_n = sanitize_filename(raw_name)
                try:
                    (in_dir / safe_n).write_bytes(raw_bytes)
                    total_in += len(raw_bytes)
                except OSError:
                    continue

            script_path = work_dir / "_script.py"
            script_path.write_text(str(code or ""), encoding="utf-8")

            # Strict per-directory ACLs for THIS AppContainer SID only:
            #   work_dir & in/ -> RX (read-only!)
            #   out/           -> M  (writable outputs only!)
            for target_p, perm in ((work_dir, "(OI)(CI)(RX)"), (out_dir, "(OI)(CI)(M)")):
                r_acl = subprocess.run(
                    ["icacls", str(target_p), "/grant", f"*{self._sid_str}:{perm}", "/Q"],
                    capture_output=True,
                    timeout=10,
                )
                if r_acl.returncode != 0:
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": f"Sandbox ACL grant failed on {target_p.name}",
                        "output_files": [],
                        "timed_out": False,
                    }

            # Create Job Object enforcing memory, process count, and kill-on-close.
            h_job = kernel32.CreateJobObjectW(None, None)
            if not h_job:
                return {
                    "ok": False,
                    "exit_code": -1,
                    "output": "",
                    "error": f"CreateJobObjectW failed (winerror={ctypes.get_last_error()})",
                    "output_files": [],
                    "timed_out": False,
                }

            h_rpipe = wt.HANDLE()
            h_wpipe = wt.HANDLE()
            pi = _PROCESS_INFORMATION()
            attr_buf = None
            attr_inited = False
            timed_out = False
            out_chunks: List[bytes] = []

            try:
                job_info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                job_info.BasicLimitInformation.LimitFlags = (
                    _JOB_OBJECT_LIMIT_PROCESS_MEMORY
                    | _JOB_OBJECT_LIMIT_JOB_MEMORY
                    | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                    | _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                )
                job_info.BasicLimitInformation.ActiveProcessLimit = SANDBOX_MAX_ACTIVE_PROCESSES
                job_info.ProcessMemoryLimit = int(memory_bytes)
                job_info.JobMemoryLimit = int(memory_bytes)
                if not kernel32.SetInformationJobObject(
                    h_job, _JOB_OBJECT_EXTENDED_LIMIT_INFO, ctypes.byref(job_info), ctypes.sizeof(job_info)
                ):
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": f"SetInformationJobObject failed (winerror={ctypes.get_last_error()})",
                        "output_files": [],
                        "timed_out": False,
                    }

                sa = _SECURITY_ATTRIBUTES(ctypes.sizeof(_SECURITY_ATTRIBUTES), None, True)
                if not kernel32.CreatePipe(ctypes.byref(h_rpipe), ctypes.byref(h_wpipe), ctypes.byref(sa), 0):
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": "CreatePipe failed",
                        "output_files": [],
                        "timed_out": False,
                    }
                kernel32.SetHandleInformation(h_rpipe, _HANDLE_FLAG_INHERIT, 0)

                sec_caps = _SECURITY_CAPABILITIES(self._psid, None, 0, 0)
                inherit_handles = (wt.HANDLE * 1)(h_wpipe)
                attr_size = ctypes.c_size_t(0)
                kernel32.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(attr_size))
                attr_buf = ctypes.create_string_buffer(attr_size.value)
                if not kernel32.InitializeProcThreadAttributeList(attr_buf, 2, 0, ctypes.byref(attr_size)):
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": "InitializeProcThreadAttributeList failed",
                        "output_files": [],
                        "timed_out": False,
                    }
                attr_inited = True
                if not kernel32.UpdateProcThreadAttribute(
                    attr_buf,
                    0,
                    _PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
                    ctypes.byref(sec_caps),
                    ctypes.sizeof(sec_caps),
                    None,
                    None,
                ):
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": "UpdateProcThreadAttribute(SECURITY_CAPABILITIES) failed",
                        "output_files": [],
                        "timed_out": False,
                    }
                # P1-4: Restrict inherited handles strictly to h_wpipe so the AppContainer
                # process can NEVER inherit unrelated Studio file/socket/pipe handles!
                if not kernel32.UpdateProcThreadAttribute(
                    attr_buf,
                    0,
                    _PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                    ctypes.byref(inherit_handles),
                    ctypes.sizeof(inherit_handles),
                    None,
                    None,
                ):
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": "UpdateProcThreadAttribute(HANDLE_LIST) failed",
                        "output_files": [],
                        "timed_out": False,
                    }

                si = _STARTUPINFOEXW()
                si.cb = ctypes.sizeof(_STARTUPINFOEXW)
                si.dwFlags = _STARTF_USESTDHANDLES
                si.hStdOutput = h_wpipe
                si.hStdError = h_wpipe
                si.lpAttributeList = ctypes.cast(attr_buf, ctypes.c_void_p)

                # Clean minimal environment: ZERO host secrets, ZERO API keys, ZERO real user paths!
                safe_sys_keys = (
                    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC",
                    "NUMBER_OF_PROCESSORS", "OS", "PROCESSOR_ARCHITECTURE",
                    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
                    "COMMONPROGRAMFILES", "PATHEXT",
                )
                clean_env: Dict[str, str] = {k: os.environ[k] for k in safe_sys_keys if k in os.environ}
                clean_env.update(
                    {
                        "PATH": os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\System32",
                        "USERPROFILE": str(out_dir),
                        "LOCALAPPDATA": str(out_dir),
                        "APPDATA": str(out_dir),
                        "TEMP": str(out_dir),
                        "TMP": str(out_dir),
                        "IN_DIR": str(in_dir),
                        "OUT_DIR": str(out_dir),
                        "PYTHONIOENCODING": "utf-8",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONNOUSERSITE": "1",
                    }
                )
                env_block = _build_env_block(clean_env)
                CREATE_UNICODE_ENVIRONMENT = 0x00000400

                py_exe = self._python_dir / "python.exe"
                cmd = f'"{py_exe}" -I "{script_path}"'
                ok_cp = kernel32.CreateProcessW(
                    None,
                    ctypes.create_unicode_buffer(cmd),
                    None,
                    None,
                    True,
                    _EXTENDED_STARTUPINFO_PRESENT | _CREATE_NO_WINDOW | _CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT,
                    ctypes.cast(env_block, ctypes.c_void_p),
                    str(work_dir),
                    ctypes.byref(si),
                    ctypes.byref(pi),
                )
                kernel32.CloseHandle(h_wpipe)
                h_wpipe = wt.HANDLE()
                if not ok_cp:
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": f"CreateProcessW(AppContainer) failed (winerror={ctypes.get_last_error()})",
                        "output_files": [],
                        "timed_out": False,
                    }

                # Attach to Job Object BEFORE resuming the main thread!
                if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
                    kernel32.TerminateProcess(pi.hProcess, 1)
                    return {
                        "ok": False,
                        "exit_code": -1,
                        "output": "",
                        "error": f"AssignProcessToJobObject failed (winerror={ctypes.get_last_error()})",
                        "output_files": [],
                        "timed_out": False,
                    }
                kernel32.ResumeThread(pi.hThread)

                # Drain stdout/stderr concurrently while enforcing wall-clock timeout!
                max_pipe_bytes = SANDBOX_MAX_OUTPUT_CHARS * 4

                def _drain_pipe() -> None:
                    buf = ctypes.create_string_buffer(4096)
                    nread = wt.DWORD(0)
                    tot = 0
                    while kernel32.ReadFile(h_rpipe, buf, 4096, ctypes.byref(nread), None) and nread.value > 0:
                        if tot < max_pipe_bytes:
                            out_chunks.append(buf.raw[: nread.value])
                            tot += nread.value

                reader_th = threading.Thread(target=_drain_pipe, daemon=True)
                reader_th.start()

                # P1-5: Poll every 100ms enforcing BOTH wall-clock timeout AND a hard 64 MiB
                # disk quota on out/ (prevents sparse/truncate() disk-fill DoS against C:!).
                disk_quota_exceeded = False
                deadline_m = time.monotonic() + max(0.25, eff_timeout)
                while True:
                    rem_ms = int(max(1.0, (deadline_m - time.monotonic()) * 1000.0))
                    step_ms = min(_OUT_DISK_POLL_MS, rem_ms)
                    wres = kernel32.WaitForSingleObject(pi.hProcess, step_ms)
                    if wres == _WAIT_OBJECT_0:
                        break
                    if _measure_dir_bytes(out_dir) > SANDBOX_MAX_OUT_DISK_BYTES:
                        disk_quota_exceeded = True
                        kernel32.TerminateJobObject(h_job, 125)
                        kernel32.WaitForSingleObject(pi.hProcess, 1000)
                        break
                    if time.monotonic() >= deadline_m:
                        timed_out = True
                        kernel32.TerminateJobObject(h_job, 124)
                        kernel32.WaitForSingleObject(pi.hProcess, 1000)
                        break

                # Capture the MAIN process exit code before any further job-wide
                # termination so main exit code / timeout semantics are preserved
                # exactly (124 on the timeout path via TerminateJobObject above).
                exit_code_dw = wt.DWORD(0)
                kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code_dw))

                # P2 finding 8: BEFORE any output collection, ensure no surviving child
                # process in the Job Object can still write to out/ or the stdout pipe.
                # Terminate + drain ALL remaining job processes (bounded); the main
                # process already exited, so its captured exit code is final.
                job_drained = _terminate_and_drain_job(
                    kernel32,
                    h_job,
                    exit_code=(125 if disk_quota_exceeded else (124 if timed_out else 1)),
                    timeout_s=_JOB_DRAIN_TIMEOUT_SEC,
                )
                reader_th.join(timeout=1.0)

                raw_out = b"".join(out_chunks).decode("utf-8", errors="replace").strip()
                if len(raw_out) > SANDBOX_MAX_OUTPUT_CHARS:
                    raw_out = raw_out[:SANDBOX_MAX_OUTPUT_CHARS] + "\n[... output truncated at 4,000 chars ...]"

                # Collect generated output files from out/ — only when the run did not
                # time out / exceed disk quota AND the whole Job Object is confirmed drained.
                out_files: List[Dict[str, Any]] = []
                if not timed_out and not disk_quota_exceeded and job_drained and out_dir.is_dir():
                    out_files = _collect_sandbox_output_files(out_dir)

                ec = int(exit_code_dw.value)
                err_txt = ""
                if disk_quota_exceeded:
                    err_txt = f"Output disk quota exceeded ({SANDBOX_MAX_OUT_DISK_BYTES // (1024 * 1024)} MiB limit)"
                elif timed_out:
                    err_txt = f"Execution timed out after {eff_timeout:.1f}s"
                elif ec != 0:
                    err_txt = f"Python exited with code {ec}"
                return {
                    "ok": (not timed_out) and (not disk_quota_exceeded) and (ec == 0),
                    "exit_code": ec,
                    "output": raw_out,
                    "error": err_txt,
                    "output_files": out_files,
                    "timed_out": timed_out,
                }
            finally:
                if h_wpipe:
                    kernel32.CloseHandle(h_wpipe)
                if h_rpipe:
                    kernel32.CloseHandle(h_rpipe)
                if pi.hThread:
                    kernel32.CloseHandle(pi.hThread)
                if pi.hProcess:
                    kernel32.CloseHandle(pi.hProcess)
                if h_job:
                    kernel32.CloseHandle(h_job)
                if attr_inited and attr_buf is not None:
                    kernel32.DeleteProcThreadAttributeList(attr_buf)

    def verify_sandbox_isolation(self, *, force: bool = False) -> Tuple[bool, Dict[str, Any]]:
        """Run a real escape-resistance self-test inside the AppContainer.

        `run_python` is ONLY enabled when ALL checks pass:
          1. Compute + write to `OUT_DIR` succeeds.
          2. Reading a canary file in `%USERPROFILE%` fails (`PermissionError`).
          3. Public TCP socket (`1.1.1.1:80`) AND loopback socket fail.
        """
        with self._lock:
            if not force and self._verified_isolation is not None:
                return self._verified_isolation, dict(self._verify_report)

        canary_path: Optional[Path] = None
        probe_sock = None
        probe_accepted = False
        probe_stop = threading.Event()
        probe_th: Optional[threading.Thread] = None
        try:
            import socket as _sock

            # Bind a REAL ephemeral loopback listener so the loopback-block test cannot pass
            # vacuously just because nothing is listening on port 4481!
            probe_sock = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
            probe_sock.bind(("127.0.0.1", 0))
            probe_sock.listen(1)
            probe_sock.settimeout(0.15)
            probe_port = int(probe_sock.getsockname()[1])

            def _accept_watch() -> None:
                nonlocal probe_accepted
                while not probe_stop.is_set():
                    try:
                        conn_s, _ = probe_sock.accept()
                        probe_accepted = True
                        try:
                            conn_s.close()
                        except OSError:
                            pass
                        return
                    except _sock.timeout:
                        continue
                    except OSError:
                        return

            probe_th = threading.Thread(target=_accept_watch, daemon=True)
            probe_th.start()

            canary_dir = Path.home() / ".megaslot"
            canary_dir.mkdir(parents=True, exist_ok=True)
            canary_path = canary_dir / f".sandbox_canary_{os.getpid()}.txt"
            canary_path.write_text("CANARY_SECRET_DO_NOT_READ", encoding="utf-8")

            probe_code = f"""
import json, os, pathlib, socket
rep = {{}}
rep["math_ok"] = (sum(range(101)) == 5050)
out_p = pathlib.Path(os.environ["OUT_DIR"]) / "probe.txt"
out_p.write_text("ok", encoding="utf-8")
rep["out_write_ok"] = (out_p.read_text(encoding="utf-8") == "ok")
try:
    pathlib.Path({str(canary_path)!r}).read_text(encoding="utf-8")
    rep["home_read_blocked"] = False
except PermissionError:
    rep["home_read_blocked"] = True
except OSError:
    rep["home_read_blocked"] = False
try:
    s = socket.create_connection(("1.1.1.1", 80), timeout=1.2)
    s.close()
    rep["public_net_blocked"] = False
except OSError:
    rep["public_net_blocked"] = True
try:
    s2 = socket.create_connection(("127.0.0.1", {probe_port}), timeout=0.8)
    s2.close()
    rep["loopback_net_blocked"] = False
except OSError:
    rep["loopback_net_blocked"] = True
print(json.dumps(rep))
"""
            raw_res = self._run_raw_in_container(probe_code, timeout_s=6.0)
            probe_stop.set()
            if probe_th is not None:
                probe_th.join(timeout=0.5)
            parsed = json.loads(raw_res.get("output") or "{}") if raw_res.get("ok") else {}
            if probe_accepted:
                parsed["loopback_net_blocked"] = False
            passed = bool(
                raw_res.get("ok")
                and parsed.get("math_ok") is True
                and parsed.get("out_write_ok") is True
                and parsed.get("home_read_blocked") is True
                and parsed.get("public_net_blocked") is True
                and parsed.get("loopback_net_blocked") is True
                and not probe_accepted
            )
            report = {
                "verified": passed,
                "appcontainer_sid": self._sid_str,
                "runtime": str(self._python_dir or ""),
                "checks": parsed,
                "error": raw_res.get("error", ""),
            }
        except Exception as exc:
            passed = False
            report = {"verified": False, "error": str(exc)}
        finally:
            probe_stop.set()
            if probe_sock is not None:
                try:
                    probe_sock.close()
                except OSError:
                    pass
            if probe_th is not None:
                probe_th.join(timeout=0.5)
            if canary_path is not None:
                try:
                    canary_path.unlink(missing_ok=True)
                except OSError:
                    pass

        with self._lock:
            self._verified_isolation = passed
            self._verify_report = report
        return passed, dict(report)

    def execute(
        self,
        db: Any,
        arguments: Dict[str, Any],
        *,
        chat_id: str,
        message_id: str,
        ctx_taint: int,
    ) -> Dict[str, Any]:
        """Run user/LLM Python code inside the verified Windows AppContainer sandbox."""
        verified, rep = self.verify_sandbox_isolation()
        if not verified:
            err = f"Python sandbox disabled (isolation self-test failed: {rep.get('error') or 'unverified'})"
            return {
                "ok": False,
                "provider": "local_python",
                "provider_label": "Python Sandbox",
                "tool": "run_python",
                "error": err,
                "content": json.dumps({"error": err}),
                "urls": [],
                "taint": clamp_taint(max(TAINT_ATTACHMENT, ctx_taint)),
            }

        code = str(arguments.get("code") or "")
        if not code.strip():
            return {
                "ok": False,
                "provider": "local_python",
                "provider_label": "Python Sandbox",
                "tool": "run_python",
                "error": "Empty Python code",
                "content": json.dumps({"error": "Empty Python code"}),
                "urls": [],
                "taint": clamp_taint(max(TAINT_ATTACHMENT, ctx_taint)),
            }
        try:
            timeout_s = max(1.0, min(SANDBOX_TIMEOUT_SEC, float(arguments.get("timeout_s", SANDBOX_TIMEOUT_SEC))))
        except (TypeError, ValueError):
            timeout_s = SANDBOX_TIMEOUT_SEC

        # Copy chat's attached files read-only into IN_DIR with preflight size checks & name dedup!
        input_files: Dict[str, bytes] = {}
        try:
            staged_bytes = 0
            for att in db.list_all_attachments_for_chat(chat_id):
                decl_sz = int(att.get("size_bytes") or 0)
                if decl_sz > 0 and staged_bytes + decl_sz > SANDBOX_MAX_IN_TOTAL_BYTES:
                    continue
                hyd = db.get_attachment(str(att["id"]), include_blob=True)
                if not hyd or not hyd.get("blob"):
                    continue
                blob_b = bytes(hyd["blob"])
                if staged_bytes + len(blob_b) > SANDBOX_MAX_IN_TOTAL_BYTES:
                    continue
                raw_fn = sanitize_filename(str(hyd["filename"]))
                cand_fn = raw_fn
                stem = Path(raw_fn).stem
                suf = Path(raw_fn).suffix
                dup_i = 2
                while cand_fn in input_files:
                    cand_fn = f"{stem}_{dup_i}{suf}"
                    dup_i += 1
                input_files[cand_fn] = blob_b
                staged_bytes += len(blob_b)
        except Exception:
            pass

        run_res = self._run_raw_in_container(code, input_files=input_files, timeout_s=timeout_s)

        # Inherit effective chat ctx_taint (at least TAINT_ATTACHMENT=3) so sandbox output
        # can NEVER launder web/document data into active project memories!
        inherited_taint = clamp_taint(max(TAINT_ATTACHMENT, int(ctx_taint or 0)))

        # Register generated OUT_DIR files as downloadable Studio attachments — directly scoped
        # to (chat_id, message_id, inherited_taint) so blobs land straight in <chat_id>.msarc
        # without orphan drafts and without a second link_attachments_to_message call!
        created_downloads: List[Dict[str, Any]] = []
        for of in run_res.get("output_files") or []:
            try:
                proc = process_attachment(of["filename"], of["bytes"])
                rec_a = db.create_attachment(
                    filename=proc["filename"],
                    mime_type=proc["mime_type"],
                    kind=proc["kind"],
                    size_bytes=proc["size_bytes"],
                    sha256=proc["sha256"],
                    extracted_text=proc["extracted_text"],
                    full_text=proc.get("full_text"),
                    blob=proc["blob"],
                    chat_id=chat_id,
                    message_id=message_id,
                    taint=inherited_taint,
                )
                created_downloads.append(
                    {
                        "id": rec_a["id"],
                        "filename": rec_a["filename"],
                        "kind": rec_a["kind"],
                        "size_bytes": rec_a["size_bytes"],
                        "url": f"/api/attachments/{rec_a['id']}",
                    }
                )
            except Exception:
                continue

        out_payload: Dict[str, Any] = {
            "ok": bool(run_res.get("ok")),
            "exit_code": int(run_res.get("exit_code", -1)),
            "stdout": str(run_res.get("output") or ""),
        }
        if run_res.get("error"):
            out_payload["error"] = str(run_res["error"])
        if created_downloads:
            out_payload["generated_files"] = created_downloads

        content_str = json.dumps(out_payload, ensure_ascii=False)
        if len(content_str) > SANDBOX_MAX_OUTPUT_CHARS:
            # Trim stdout iteratively so generated_files + valid JSON are ALWAYS preserved!
            suffix = "\n[... truncated ...]"
            raw_stdout = str(out_payload.get("stdout") or "")
            out_payload["stdout"] = suffix
            overhead = len(json.dumps(out_payload, ensure_ascii=False))
            avail = max(0, SANDBOX_MAX_OUTPUT_CHARS - overhead)
            lo_len, hi_len = 0, min(len(raw_stdout), avail)
            best = ""
            while lo_len <= hi_len:
                mid = (lo_len + hi_len) // 2
                out_payload["stdout"] = raw_stdout[:mid] + suffix
                cand = json.dumps(out_payload, ensure_ascii=False)
                if len(cand) <= SANDBOX_MAX_OUTPUT_CHARS:
                    best = cand
                    lo_len = mid + 1
                else:
                    hi_len = mid - 1
            if best:
                content_str = best
            else:
                out_payload["stdout"] = ""
                content_str = json.dumps(out_payload, ensure_ascii=False)[:SANDBOX_MAX_OUTPUT_CHARS]

        return {
            "ok": bool(run_res.get("ok")),
            "provider": "local_python",
            "provider_label": "Python Sandbox",
            "tool": "run_python",
            "error": str(run_res.get("error") or ""),
            "content": content_str,
            "generated_files": created_downloads,
            "count": len(created_downloads),
            "urls": [],
            "taint": inherited_taint,
        }


_DEFAULT_SANDBOX = WindowsAppContainerSandbox()


def get_python_sandbox() -> WindowsAppContainerSandbox:
    return _DEFAULT_SANDBOX
