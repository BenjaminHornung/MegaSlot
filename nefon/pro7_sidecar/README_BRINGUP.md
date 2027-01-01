# `megaslot-pro7-sidecar` — Day-1 Bring-Up Guide (`Radeon Pro VII`, `gfx906`, `16 GiB HBM2`)

Standalone pure-HIP `gfx906` DSA-KV remote-attention sidecar (**ZERO `rocBLAS` / `hipBLAS` / `hipBLASLt`**, **ZERO edits to `megaslot-serve` `gfx1100`**).

## 1. Pop!_OS `26.04 LTS` Kernel Parameters (`kernelstub`, NOT `/etc/default/grub`!)

This host boots via `systemd-boot` / `kernelstub` (no `/etc/kernel/cmdline`). After physically installing the Pro VII over OCuLink (`PCIe 4.0 x4`):

```bash
# Add required AMDGPU / TTM params (decimal pages: 6291456 = 24 GiB, 8388608 = 32 GiB)
sudo kernelstub -a "amdgpu.vm_fragment_size=9"
sudo kernelstub -a "ttm.pages_limit=6291456"   # or 8388608 on 61 GiB DDR5 host
sudo reboot

# Verify LIVE /proc/cmdline (never trust bootloader config alone on Pop!_OS)
cat /proc/cmdline | tr ' ' '\n' | grep -E "vm_fragment_size|ttm\.pages_limit|pcie_aspm|iommu"
```

Keep `pcie_aspm=off` and `iommu=pt`. Never set `amdgpu.ras_enable=0` (HBM2 ECC must report `sramecc+`).

## 2. Verify PCIe Links, iGPU Isolation, and `sramecc+`

```bash
for d in /sys/bus/pci/devices/0000:*; do
  if [ "$(cat "$d/vendor" 2>/dev/null)" = "0x1002" ] && [ "$(cat "$d/class" 2>/dev/null)" = "0x030000" ]; then
    echo "$d dev=$(cat "$d/device") width=$(cat "$d/current_link_width") speed=$(cat "$d/current_link_speed")"
  fi
done
# Expect: XTX 0x744c width=16 speed=16.0 GT/s | Pro VII 0x66af width=4 speed=16.0 GT/s
# Disable 7950X3D iGPU 0x164e (gfx1036) in BIOS, or mask via ROCR_VISIBLE_DEVICES.

env -u HSA_OVERRIDE_GFX_VERSION HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 \
  rocminfo | grep -E "Agent |Name:|Uuid:|ISA" | head -n 45
# Confirm Pro VII reports: gfx906:sramecc+:xnack-
```

## 3. Standalone Offline Build & Verification (`0%` GPU)

```bash
ROCM=/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.4
cmake -S nefon/pro7_sidecar -B build-pro7 \
  -DCMAKE_PREFIX_PATH="$ROCM" \
  -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" \
  -DCMAKE_HIP_ARCHITECTURES=gfx906
cmake --build build-pro7 -j

# Verify ZERO rocblas/hipblas/hipblaslt dependencies:
ldd build-pro7/megaslot-pro7-sidecar | grep -iE "rocblas|hipblas" || echo "CLEAN"

# Passive preflight check (0% GPU):
./build-pro7/megaslot-pro7-sidecar --preflight-only
```

## 4. Day-1 `S1–S6` RTT Microbench & `Shortcut-EP2` Gate

Always pass GPU UUIDs (`GPU-xxxxxxxx`) in `ROCR_VISIBLE_DEVICES` (indices can swap across OCuLink boots):

```bash
env -u HSA_OVERRIDE_GFX_VERSION \
  ROCR_VISIBLE_DEVICES="<PRO7_GPU_UUID>" \
  HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 \
  ./build-pro7/megaslot-pro7-sidecar --shm-name /dev/shm/megaslot_pro7.shm --rtt-bench
```

Optional Path B test (only if `mlock` succeeds): add `--zero-copy-shm`.

**Decision Gate (`M=4`, `Shortcut-EP2`):**
- `RTT_crit = 116.6 µs` (`750 GB/s`, `T_sync=8 µs`) · `131.6 µs` (`750 GB/s`, `T_sync=0 µs`) · `142.8 µs` (`550 GB/s`, `T_sync=8 µs`)
- `S6_p95 <= 60 µs` → **MONSTER GO** Hybrid `k_pro=96` (`4.72M DSA-KV`)
- `60 < S6_p95 <= 116.6 µs` → **CONDITIONAL GO** (verify real concurrent XTX MoE gather `T_sync <= 8 µs`)
- `S6_p95 > 116.6 µs` → **HARD KILL `Shortcut-EP2`**, dedicate 100% HBM2 to `6.20M DSA-KV`

## 5. Launch Sidecar + `megaslot-serve`

```bash
# Terminal 1 — Pro VII sidecar (gfx906 only)
env -u HSA_OVERRIDE_GFX_VERSION \
  ROCR_VISIBLE_DEVICES="<PRO7_GPU_UUID>" \
  HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 \
  ./build-pro7/megaslot-pro7-sidecar --shm-name /dev/shm/megaslot_pro7.shm --k-pro 0

# Terminal 2 — RX 7900 XTX megaslot-serve (gfx1100 only)
env -u HSA_OVERRIDE_GFX_VERSION \
  ROCR_VISIBLE_DEVICES="<XTX_GPU_UUID>" \
  HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 \
  NEFON_PRO7_DUAL_GPU=1 NEFON_PRO7_SHM_PATH=/dev/shm/megaslot_pro7.shm \
  ./megaslot-serve ...
```

## 6. Arena Capacity Note (`15,872 MiB` Static Arena)

- Analytic linear formula (`room / 2,569.04 B/tok`, `512 MiB` WS + `175,426,765 B` `HybTree`):
  - `k_pro = 0`: `6,201,032.52` tokens (`round = 6,201,033`, `floor = 6,201,032`)
  - `k_pro = 96` (`3.535 GiB = 3,795,677,348 B`): `4,723,563.37` tokens (`6,201,033` / `4,723,563` in W93-R3 blueprint)
- Exact fail-closed `256 B`-aligned physical sub-arena layout (`Pro7Hbm2ArenaLayout::build_max_fit`):
  - `k_pro = 0`: `6,201,031` tokens (`1,280 B` slack inside `16,642,998,272 B`)
  - `k_pro = 96`: `4,723,562` tokens (`512 B` slack inside `16,642,998,272 B`)

### Optional 5L Repo-KV slab (`--repo-slab-tokens N`, default `0` = off)

`N` tokens x 5 layers (qo `3..7`) x `312 B` (K4V2 + INT4 index) move from the session pool to a dedicated slab:

| `N` | slab | session tokens | 4-slot stride |
|---|---|---|---|
| `0` | `0 B` | `6,201,031` | `1,550,208` |
| `500000` | `780,000,000 B` | `5,897,415` | `1,474,304` |
| `1000000` | `1,560,000,000 B` | `5,593,800` | `1,398,400` |

The sidecar then sets `kPro7CapRepoSlab5L`; clients must test it before sending the Op 17 control / Op 18 scan
sub-modes described in `pro7_ipc_protocol.hpp`. `N` may not exceed the remaining session tokens.

## 7. Open Day-1 Silicon Checks

1. Measure real `S1–S6` RTT (`p50/p95/p99/p99.9`) with live XTX MoE traffic across AM5 chipset x4 + `iommu=pt`.
2. Run `10^6`-iter payload CRC torture from `WG 0, lane 0` to verify `hipHostMallocCoherent` store visibility (fallback to `glc slc` store or system-scope `atomicExch` if any stale byte appears).
3. Verify `hipDeviceAttributeWallClockRate` matches real Vega20 `s_memrealtime()` tick rate (`~100 MHz`).
4. Verify real `Box64` cold-block skip rate (`>= 80%`) and `Q8`/`Q12` top-2048 recall on Core v7.5-S long-context KV.
