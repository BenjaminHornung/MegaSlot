#!/usr/bin/env python3
"""Zero-dependency Windows AMD ADL2 GPU silicon telemetry bridge for WSL2 MegaSlot.

Reads live hardware sensors via atiadlxx.dll (ADL2_New_QueryPMLogData_Get) without
touching ROCm/HIP compute queues (0% GPU load) and writes an atomic JSON snapshot
every interval (default 1.0 s) to \\wsl.localhost\\Ubuntu\\tmp\\megaslot_gpu_telemetry.json.

Verified RX 7900 XTX ADL2 PMLog sensor IDs:
  1  = SCLK (MHz)
  2  = MCLK (MHz)
  8  = Edge temp (C)
  9  = Hotspot temp (C)
  14 = Fan RPM
  15 = Fan %
  19 = Core Util %
  20 = Mem Util %
  27 = VRAM temp (C)
  73 = Board Power (W)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ADL_MAX_PATH = 256
ADL_PMLOG_MAX_SENSORS = 256

# Sensor IDs verified on AMD Radeon RX 7900 XTX (RDNA3 / ADL2)
SENSOR_SCLK_MHZ = 1
SENSOR_MCLK_MHZ = 2
SENSOR_TEMP_EDGE_C = 8
SENSOR_TEMP_HOTSPOT_C = 9
SENSOR_FAN_RPM = 14
SENSOR_FAN_PCT = 15
SENSOR_CORE_UTIL_PCT = 19
SENSOR_MEM_UTIL_PCT = 20
SENSOR_TEMP_VRAM_C = 27
SENSOR_BOARD_POWER_W = 73

DEFAULT_OUT = r"\\wsl.localhost\Ubuntu\tmp\megaslot_gpu_telemetry.json"


class AdapterInfo(ctypes.Structure):
    _fields_ = [
        ("iSize", ctypes.c_int),
        ("iAdapterIndex", ctypes.c_int),
        ("strUDID", ctypes.c_char * ADL_MAX_PATH),
        ("iBusNumber", ctypes.c_int),
        ("iDeviceNumber", ctypes.c_int),
        ("iFunctionNumber", ctypes.c_int),
        ("iVendorID", ctypes.c_int),
        ("strAdapterName", ctypes.c_char * ADL_MAX_PATH),
        ("strDisplayName", ctypes.c_char * ADL_MAX_PATH),
        ("iPresent", ctypes.c_int),
        ("iExist", ctypes.c_int),
        ("strDriverPath", ctypes.c_char * ADL_MAX_PATH),
        ("strDriverPathExt", ctypes.c_char * ADL_MAX_PATH),
        ("strPNPString", ctypes.c_char * ADL_MAX_PATH),
        ("iOSDisplayIndex", ctypes.c_int),
    ]


class ADLSingleSensorData(ctypes.Structure):
    _fields_ = [
        ("supported", ctypes.c_int),
        ("value", ctypes.c_int),
    ]


class ADLPMLogDataOutput(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_int),
        ("sensors", ADLSingleSensorData * ADL_PMLOG_MAX_SENSORS),
    ]


MALLOC_CB = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)

# Keep references alive so ctypes allocator buffers aren't GC'd during ADL calls.
_ALLOC_KEEPALIVE: dict[int, ctypes.Array[ctypes.c_char]] = {}


def _adl_malloc(size: int) -> int:
    if size <= 0:
        return 0
    buf = ctypes.create_string_buffer(size)
    addr = ctypes.addressof(buf)
    _ALLOC_KEEPALIVE[addr] = buf
    return addr


def _load_adl() -> Any:
    candidates = [
        "atiadlxx.dll",
        "atiadlxy.dll",
        os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "atiadlxx.dll"),
    ]
    last_err: Exception | None = None
    for name in candidates:
        try:
            return ctypes.WinDLL(name)
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"Could not load AMD ADL library (atiadlxx.dll): {last_err}")


def _extract_snapshot(adapter_name: str, adapter_idx: int, pmlog: ADLPMLogDataOutput) -> dict[str, Any]:
    def sval(sid: int) -> int:
        s = pmlog.sensors[sid]
        return int(s.value) if s.supported else 0

    def ssup(sid: int) -> bool:
        return bool(pmlog.sensors[sid].supported)

    return {
        "ts_ms": int(round(time.time() * 1000.0)),
        "source": "adl_bridge",
        "adapter_index": adapter_idx,
        "gpu_name": adapter_name,
        "gpu_util_pct": float(sval(SENSOR_CORE_UTIL_PCT)),
        "mem_util_pct": float(sval(SENSOR_MEM_UTIL_PCT)),
        "sclk_mhz": sval(SENSOR_SCLK_MHZ),
        "mclk_mhz": sval(SENSOR_MCLK_MHZ),
        "power_w": float(sval(SENSOR_BOARD_POWER_W)),
        "temp_edge_c": float(sval(SENSOR_TEMP_EDGE_C)),
        "temp_hotspot_c": float(sval(SENSOR_TEMP_HOTSPOT_C)),
        "temp_vram_c": float(sval(SENSOR_TEMP_VRAM_C)),
        "fan_rpm": sval(SENSOR_FAN_RPM),
        "fan_pct": float(sval(SENSOR_FAN_PCT)),
        "sensors_supported": {
            "sclk": ssup(SENSOR_SCLK_MHZ),
            "mclk": ssup(SENSOR_MCLK_MHZ),
            "edge": ssup(SENSOR_TEMP_EDGE_C),
            "hotspot": ssup(SENSOR_TEMP_HOTSPOT_C),
            "vram": ssup(SENSOR_TEMP_VRAM_C),
            "fan_rpm": ssup(SENSOR_FAN_RPM),
            "fan_pct": ssup(SENSOR_FAN_PCT),
            "core_util": ssup(SENSOR_CORE_UTIL_PCT),
            "mem_util": ssup(SENSOR_MEM_UTIL_PCT),
            "board_power": ssup(SENSOR_BOARD_POWER_W),
        },
    }


def _atomic_write_json(out_path: str, payload: dict[str, Any]) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".megaslot_gpu_", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        last_err: OSError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_name, str(p))
                return
            except (PermissionError, OSError) as exc:
                last_err = exc
                if attempt < 4:
                    time.sleep(0.015)
        if last_err is not None:
            raise last_err
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _close_adl_session(
    adl: Any,
    ctx: ctypes.c_void_p,
    pm_dev: ctypes.c_uint,
    pm_dev_created: bool,
    has_pmlog_dev: bool,
) -> None:
    if pm_dev_created and has_pmlog_dev and ctx.value:
        try:
            adl.ADL2_Device_PMLog_Device_Destroy(ctx, pm_dev)
        except Exception:
            pass
    if ctx.value:
        try:
            adl.ADL2_Main_Control_Destroy(ctx)
        except Exception:
            pass
    _ALLOC_KEEPALIVE.clear()


def _open_adl_session(
    adl: Any,
    malloc_cb: MALLOC_CB,
    has_pmlog_dev: bool,
    preferred_adapter_index: int,
) -> tuple[ctypes.c_void_p, ctypes.c_uint, bool, int, str, ADLPMLogDataOutput]:
    ctx = ctypes.c_void_p()
    rc = adl.ADL2_Main_Control_Create(malloc_cb, 1, ctypes.byref(ctx))
    if rc != 0 or not ctx.value:
        raise RuntimeError(f"ADL2_Main_Control_Create failed with rc={rc}")

    pm_dev = ctypes.c_uint(0)
    pm_dev_created = False
    try:
        n_adapters = ctypes.c_int(0)
        rc = adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(n_adapters))
        if rc != 0 or n_adapters.value <= 0:
            raise RuntimeError(f"ADL2_Adapter_NumberOfAdapters_Get failed (rc={rc}, n={n_adapters.value})")

        infos = (AdapterInfo * n_adapters.value)()
        rc = adl.ADL2_Adapter_AdapterInfo_Get(ctx, infos, ctypes.sizeof(infos))
        if rc != 0:
            raise RuntimeError(f"ADL2_Adapter_AdapterInfo_Get failed with rc={rc}")

        # Deduplicate by (bus, device, function) and pick discrete Radeon with Overdrive/PMLog sensors.
        seen_bdf: set[tuple[int, int, int]] = set()
        candidates: list[tuple[int, int, str, ADLPMLogDataOutput]] = []
        for i in range(n_adapters.value):
            inf = infos[i]
            if inf.iVendorID != 0x1002 and inf.iVendorID != 1002:
                continue
            bdf = (int(inf.iBusNumber), int(inf.iDeviceNumber), int(inf.iFunctionNumber))
            if preferred_adapter_index >= 0:
                if inf.iAdapterIndex != preferred_adapter_index:
                    continue
            else:
                if bdf in seen_bdf:
                    continue
                seen_bdf.add(bdf)

            name = inf.strAdapterName.decode("utf-8", errors="replace").strip()
            sup_od = ctypes.c_int(0)
            ena_od = ctypes.c_int(0)
            ver_od = ctypes.c_int(0)
            adl.ADL2_Overdrive_Caps(ctx, inf.iAdapterIndex, ctypes.byref(sup_od), ctypes.byref(ena_od), ctypes.byref(ver_od))

            tmp_dev = ctypes.c_uint(0)
            tmp_created = False
            if has_pmlog_dev and sup_od.value:
                tmp_created = adl.ADL2_Device_PMLog_Device_Create(ctx, inf.iAdapterIndex, ctypes.byref(tmp_dev)) == 0

            pmlog = ADLPMLogDataOutput()
            pmlog.size = ctypes.sizeof(ADLPMLogDataOutput)
            prc = adl.ADL2_New_QueryPMLogData_Get(ctx, inf.iAdapterIndex, ctypes.byref(pmlog))
            if tmp_created:
                adl.ADL2_Device_PMLog_Device_Destroy(ctx, tmp_dev)
            if prc != 0:
                continue

            has_power = bool(pmlog.sensors[SENSOR_BOARD_POWER_W].supported)
            has_hotspot = bool(pmlog.sensors[SENSOR_TEMP_HOTSPOT_C].supported)
            has_vram = bool(pmlog.sensors[SENSOR_TEMP_VRAM_C].supported)
            n_sup = sum(1 for sid in range(ADL_PMLOG_MAX_SENSORS) if pmlog.sensors[sid].supported)
            is_dgpu_name = "rx " in name.lower() or "xtx" in name.lower() or "pro w" in name.lower()
            score = (
                (20 if is_dgpu_name else 0)
                + (8 if has_power else 0)
                + (4 if has_hotspot else 0)
                + (4 if has_vram else 0)
                + (2 if sup_od.value else 0)
                + min(n_sup, 10)
            )
            candidates.append((score, int(inf.iAdapterIndex), name, pmlog))

        if not candidates:
            raise RuntimeError("No AMD Radeon adapter supporting ADL2 PMLog was found.")

        candidates.sort(key=lambda t: (-t[0], t[1]))
        _, chosen_idx, chosen_name, first_pmlog = candidates[0]

        if has_pmlog_dev:
            pm_dev_created = adl.ADL2_Device_PMLog_Device_Create(ctx, chosen_idx, ctypes.byref(pm_dev)) == 0
            # Re-query once after creating the persistent PMLog device handle on the chosen adapter.
            fresh = ADLPMLogDataOutput()
            fresh.size = ctypes.sizeof(ADLPMLogDataOutput)
            if adl.ADL2_New_QueryPMLogData_Get(ctx, chosen_idx, ctypes.byref(fresh)) == 0:
                if any(fresh.sensors[sid].supported for sid in (SENSOR_SCLK_MHZ, SENSOR_TEMP_EDGE_C, SENSOR_BOARD_POWER_W)):
                    first_pmlog = fresh

        return ctx, pm_dev, pm_dev_created, chosen_idx, chosen_name, first_pmlog
    except Exception:
        _close_adl_session(adl, ctx, pm_dev, pm_dev_created, has_pmlog_dev)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Windows AMD ADL2 GPU silicon telemetry bridge for MegaSlot")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Destination JSON path (default: %(default)s)")
    ap.add_argument("--interval", type=float, default=1.0, help="Polling interval seconds (default: 1.0)")
    ap.add_argument("--adapter-index", type=int, default=-1, help="Explicit ADL adapter index (-1 = auto discrete Radeon)")
    ap.add_argument("--once", action="store_true", help="Sample once, print JSON, write --out if reachable, and exit")
    args = ap.parse_args()

    if os.name != "nt":
        print("Error: win_gpu_telemetry_bridge.py must be run on Windows (requires atiadlxx.dll).", file=sys.stderr)
        return 2

    adl = _load_adl()
    malloc_cb = MALLOC_CB(_adl_malloc)

    adl.ADL2_Main_Control_Create.argtypes = [MALLOC_CB, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    adl.ADL2_Main_Control_Create.restype = ctypes.c_int
    adl.ADL2_Main_Control_Destroy.argtypes = [ctypes.c_void_p]
    adl.ADL2_Main_Control_Destroy.restype = ctypes.c_int
    adl.ADL2_Adapter_NumberOfAdapters_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    adl.ADL2_Adapter_NumberOfAdapters_Get.restype = ctypes.c_int
    adl.ADL2_Adapter_AdapterInfo_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(AdapterInfo), ctypes.c_int]
    adl.ADL2_Adapter_AdapterInfo_Get.restype = ctypes.c_int
    adl.ADL2_New_QueryPMLogData_Get.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ADLPMLogDataOutput)]
    adl.ADL2_New_QueryPMLogData_Get.restype = ctypes.c_int
    adl.ADL2_Overdrive_Caps.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    adl.ADL2_Overdrive_Caps.restype = ctypes.c_int
    has_pmlog_dev = hasattr(adl, "ADL2_Device_PMLog_Device_Create") and hasattr(adl, "ADL2_Device_PMLog_Device_Destroy")
    if has_pmlog_dev:
        adl.ADL2_Device_PMLog_Device_Create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        adl.ADL2_Device_PMLog_Device_Create.restype = ctypes.c_int
        adl.ADL2_Device_PMLog_Device_Destroy.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        adl.ADL2_Device_PMLog_Device_Destroy.restype = ctypes.c_int

    ctx = ctypes.c_void_p()
    pm_dev = ctypes.c_uint(0)
    pm_dev_created = False
    try:
        ctx, pm_dev, pm_dev_created, chosen_idx, chosen_name, first_pmlog = _open_adl_session(
            adl, malloc_cb, has_pmlog_dev, args.adapter_index
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        interval = max(0.25, float(args.interval))
        if args.once:
            snap = _extract_snapshot(chosen_name, chosen_idx, first_pmlog)
            if args.out:
                try:
                    _atomic_write_json(args.out, snap)
                except OSError as exc:
                    print(f"Warning: could not write {args.out}: {exc}", file=sys.stderr)
            print(json.dumps(snap, indent=2))
            return 0

        print(f"[win_gpu_telemetry_bridge] Streaming '{chosen_name}' (adapter={chosen_idx}) -> {args.out} ({interval:.2f}s)", flush=True)
        consecutive_failures = 0
        while True:
            try:
                if not ctx.value:
                    ctx, pm_dev, pm_dev_created, chosen_idx, chosen_name, _ = _open_adl_session(
                        adl, malloc_cb, has_pmlog_dev, args.adapter_index
                    )
                    consecutive_failures = 0
                    print(
                        f"[win_gpu_telemetry_bridge] ADL2 context recreated on '{chosen_name}' (adapter={chosen_idx})",
                        file=sys.stderr,
                        flush=True,
                    )

                pmlog = ADLPMLogDataOutput()
                pmlog.size = ctypes.sizeof(ADLPMLogDataOutput)
                q_rc = adl.ADL2_New_QueryPMLogData_Get(ctx, chosen_idx, ctypes.byref(pmlog))
                if q_rc == 0:
                    consecutive_failures = 0
                    snap = _extract_snapshot(chosen_name, chosen_idx, pmlog)
                    if args.out:
                        try:
                            _atomic_write_json(args.out, snap)
                        except OSError as exc:
                            print(f"[win_gpu_telemetry_bridge] Write error ({args.out}): {exc}", file=sys.stderr, flush=True)
                else:
                    consecutive_failures += 1
                    print(
                        f"[win_gpu_telemetry_bridge] PMLog query failed (rc={q_rc}, streak={consecutive_failures}/3)",
                        file=sys.stderr,
                        flush=True,
                    )
                    if consecutive_failures >= 3:
                        print("[win_gpu_telemetry_bridge] Recreating ADL2 context...", file=sys.stderr, flush=True)
                        _close_adl_session(adl, ctx, pm_dev, pm_dev_created, has_pmlog_dev)
                        ctx = ctypes.c_void_p()
                        pm_dev = ctypes.c_uint(0)
                        pm_dev_created = False
                        consecutive_failures = 0
            except Exception as exc:
                consecutive_failures += 1
                print(
                    f"[win_gpu_telemetry_bridge] Poll error (streak={consecutive_failures}/3): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if consecutive_failures >= 3:
                    print("[win_gpu_telemetry_bridge] Recreating ADL2 context after errors...", file=sys.stderr, flush=True)
                    _close_adl_session(adl, ctx, pm_dev, pm_dev_created, has_pmlog_dev)
                    ctx = ctypes.c_void_p()
                    pm_dev = ctypes.c_uint(0)
                    pm_dev_created = False
                    consecutive_failures = 0
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
    finally:
        _close_adl_session(adl, ctx, pm_dev, pm_dev_created, has_pmlog_dev)


if __name__ == "__main__":
    sys.exit(main())
