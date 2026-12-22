# Troubleshooting: ROCm / HIP, WSL2 & 24 GB VRAM

Practical fixes for every real-world issue encountered while building and running MegaSlot on AMD ROCm (`gfx1100` RX 7900 XTX), WSL2, and 24 GB GPUs.

---

## 1. `no ROCm-capable device is detected` on WSL2

**Symptom:** Launching with `HIP_VISIBLE_DEVICES=1` prints:
```text
[FATAL] CUDA error at ... (cudaSetDevice(opt.device_id)): no ROCm-capable device is detected
```

**Cause:** On native Linux with an AMD iGPU + discrete RX 7900 XTX, the discrete card is often ordinal `1` (`HIP_VISIBLE_DEVICES=1`). Under **Windows WSL2 (`/dev/dxg`)**, only the discrete GPU is exposed as **ordinal `0`**!

**Fix:** On WSL2, unset `HIP_VISIBLE_DEVICES` and pass `--device 0`:
```bash
unset HIP_VISIBLE_DEVICES
./megaslot-serve --model ./Swift-NemoChonk-95B-v5-EXL3 --device 0 --vram-arena-mib 23300 ...
```

---

## 2. ROCm 10.3 vs. ROCm 7.2 Shared Library Path

If `megaslot-serve` was built against `/opt/rocm-10.3` (or `/opt/rocm-7.2.0`), ensure `LD_LIBRARY_PATH` matches the toolchain used at link time:
```bash
export PATH="/opt/rocm-10.3/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm-10.3/lib:/opt/rocm-10.3/lib64:${LD_LIBRARY_PATH:-}"
```

Verify which `libamdhip64.so` your binary expects with `ldd ./build-hip/megaslot-serve | grep hip`.

---

## 3. WSL2 `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` During Long Prefills (Fixed in `63bbb84`)

Earlier ROCm 10.3 + WSL2 `/dev/dxg` builds could hit an asynchronous AQL queue-ordering fault (`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`) when running back-to-back dense DSA prefills with `KV_HOST=0` at `65536` context (especially with `--decensor`).

**Status:** Permanently fixed in commit `63bbb84` via targeted prefill-only WSL2 DXG queue flushes (`launch_dsa_prefill_flush`, verified `40/40` live PASS across `fp8` and `k4v2` with `--decensor`, zero `HIP_LAUNCH_BLOCKING` needed, and `7/7` PASS up to `252K` tokens). Make sure your checkout is at `63bbb84` or newer!

---

## 4. Running Out of VRAM or Triggering Expert Offload on 24 GB

**Symptom:** Startup log shows `VRAM < 100.0%` or `moe_ram > 0 MiB` when serving `Swift-NemoChonk-95B-v5-EXL3`.

**Checklist:**
1. Make sure **no other GPU server or desktop VRAM consumer** is occupying >1 GB of VRAM (`rocm-smi` / Task Manager). Never run two `megaslot-serve` instances concurrently on one 24 GB card.
2. Use `--vram-arena-mib 23300` with `--kv-cache k4v2` and `--max-context 262144` (which enables Phase-4A host-mapped KV `-540 MiB` + WHT-128 INT4 indexer `-135 MiB`).
3. If your desktop compositor uses extra VRAM on Windows/WSL2, try `--vram-arena-mib 22900` — if experts still spill slightly, close hardware-accelerated browser tabs or reduce `--max-context` to `131072`.
4. Confirm in startup logs:
   ```text
   [NemoChonkMoE] Ready (EXL3-v5 mixed-BPW avg=2.13 bpw, 100% VRAM resident): total=19.81 GiB | VRAM=19.81 GiB (12752/12752 experts, 100.0%)
   ```

---

## 5. Long `[THINK]` Traces on `Swift-v5` `reasoning_effort="low"`

`Swift-NemoChonk-95B-v5-EXL3` was trained with `OpenR1-Math` / `OpenCodeReasoning` chains under `low`, so unconstrained `low` prompts can think for `1,000–5,000+` tokens on hard coding/UI prompts (see [Benchmarks](Benchmarks-RX-7900-XTX.md)).

**Instant runtime mitigation (0 retraining):**
- For fast UI / interactive chat / strict latency SLAs, pass `--think-budget 768` (or per-request `"thinking_budget": 768`), or `"reasoning_effort": "none"` for direct no-think responses.
- For hard coding & math verification, use `"reasoning_effort": "high"` (achieved **`12/12 = 100%`** on the 32K Math+Coding matrix in `Ø 13.6 s/task`!).
- Native length-bucketed effort calibration (`0t → none`, `1..550t → low`, `551..1800t → high`, `>1800t → max`) is scheduled for `Core v6`.
