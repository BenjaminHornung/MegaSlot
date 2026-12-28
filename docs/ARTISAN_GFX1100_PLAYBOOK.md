# ARTISAN `gfx1100` Kernel Playbook (RX 7900 XTX / RDNA3)

> Hardware-verified engineering playbook for coding agents authoring, auditing, and optimizing HIP/ROCm kernels on `feat/nemochonk-engine` (inspired by `ARTISAN`, `arXiv:2612.36066`). Every limit and trap below is anchored to real ROCm 10.3 (`AMD clang 24`) ELF measurements and live RX 7900 XTX commits.

---

## 1. `gfx1100` Hardware Envelope (Verified Facts)

| Property | RX 7900 XTX (`gfx1100`, Navi 31 XTX) | Kernel Design Implication |
| :--- | :--- | :--- |
| **Compute Topology** | **48 WGPs = 96 CUs** (dual-CU WGP mode, `.workgroup_processor_mode: 1`) | Target grid sizes in multiples of 48 / 96 / 192 CTAs to avoid tail-wave underutilization. |
| **Execution Units** | **4 SIMD32s / WGP** (2 / CU; 192 SIMD32s chip-wide), **Wave32** native | Always design for `wavefront_size = 32`; 16-lane half-warp butterflies are single-cycle. |
| **VGPR File** | **1,536 VGPRs / SIMD32** (`768 KiB / WGP`), **24-VGPR** allocation granule, max **256** arch VGPRs/wave | Hard occupancy cliffs at `96, 120, 144, 168, 192, 216, 240` VGPRs (see table below). |
| **SGPR File** | 106 architectural SGPRs/wave (dedicated per wave slot on RDNA3) | SGPR count does **not** gate wave occupancy on `gfx1100`, but SGPR spills still burn scratch bandwidth. |
| **Wave / CTA Limits** | Max **16 waves / SIMD32** (`64` waves/WGP), max **32 WGs / WGP**, max **1,024 threads / CTA** (`32` waves) | A 512t CTA (`16` waves) uses `4` waves/SIMD; 2 CTAs/WGP needs `8` waves/SIMD (`<= 192` VGPR). |
| **LDS (Shared Mem)** | **64 KiB / CU = 128 KiB / WGP**; max **65,536 B (64 KiB) per CTA**; 512 B granule | Two 64 KiB CTAs still co-reside on one 128 KiB WGP (`2 CTAs/WGP`), but `> 65,536 B/CTA` fails launch. |
| **MALL (L3 Cache)** | **96 MiB** Infinity Cache | Pin hot decode weights/activations `< 96 MiB`; bypass MALL (`slc+dlc` / `_nt`) for cold streams. |
| **VRAM Bandwidth** | **24 GiB GDDR6**, 384-bit bus, **960 GB/s** peak | Decode is bandwidth-bound; prefill MoE/dense GEMMs are compute+LDS-bound above `M >= 64`. |
| **WMMA Math Rate** | **122.8 TFLOPS FP16** (`16x16x16`) **== 122.8 TOPS IU8** (`16x16x16`); **245.6 TOPS INT4** (`16x16x16`) | **IU8 does NOT double WMMA math rate vs FP16** — only INT4 doubles math rate! IU8 still wins via 2x smaller `A`/`B` LDS & memory traffic and cheaper dequant. |

### `gfx1100` Wave32 Occupancy Lookup (WGP Mode, 4 SIMD32s / WGP)

| VGPRs / Wave (raw) | Alloc Granule (`24`-step) | Max Waves / SIMD32 | Max Waves / WGP | `256t` CTA (`8w`) | `512t` CTA (`16w`) | `1024t` CTA (`32w`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1..96` | `24..96` | **16** | 64 | 8 CTAs/WGP | 4 CTAs/WGP | 2 CTAs/WGP |
| `97..120` | `120` | **12** | 48 | 6 CTAs/WGP | 3 CTAs/WGP | 1 CTA/WGP |
| `121..144` | `144` | **10** | 40 | 5 CTAs/WGP | **2 CTAs/WGP** | 1 CTA/WGP |
| `145..168` | `168` | **9** | 36 | 4 CTAs/WGP | **2 CTAs/WGP** | 1 CTA/WGP |
| `169..192` | `192` | **8** | 32 | 4 CTAs/WGP | **2 CTAs/WGP** | **1 CTA/WGP (full WGP)** |
| `193..216` | `216` | **7** | 28 | 3 CTAs/WGP | **1 CTA/WGP (CLIFF!)** | invalid (`>192`) |
| `217..256` | `240..256` | **6** | 24 | 3 CTAs/WGP | **1 CTA/WGP (CLIFF!)** | invalid (`>192`) |

> **LDS CTA/WGP Formula:** `cta_lds = floor(131072 / ceil_512(group_segment_fixed_size))` (capped at `32` WGs/WGP; `group_segment_fixed_size + dynamic_lds <= 65536` mandatory). Effective occupancy is `min(32, cta_vgpr, cta_lds)`.

---

## 2. Proven Wins & Hard Traps (Measured in `feat/nemochonk-engine`)

### Trap 1 — VGPR Occupancy Cliffs & HIP `__launch_bounds__` Semantics
- **Commits:** `02745a2` (Wave-54), `d60d22c` (Wave-53), `3521848` (Wave-55).
- **The Trap:** On a 512-thread (`16`-wave) CTA, **2 CTAs/WGP requires `<= 192 VGPR`**. Crossing `192 -> 255 VGPR` halves occupancy from `2 -> 1 CTA/WGP` (`32 -> 16` waves/WGP), causing a measured **`+0.65 s` prefill regression** on `exl3_moe_w2_iu8_bm256_k15_kernel` with `PER_KB=true`.
- **HIP `__launch_bounds__` Gotcha:** On ROCm/HIP, the second argument of `__launch_bounds__(max_threads, min_waves_per_eu)` is **minimum waves per SIMD32**, *not* CUDA's minimum blocks per SM! Writing `__launch_bounds__(512, 2)` only asks for 2 waves/SIMD and constrains nothing; forcing `8` under high live-range pressure forces LLVM to **spill** (`41` VGPR spills on `PER_KB=false`), which is slower than `239 VGPR / 0 spills`.
- **Proven Fix (`02745a2`, Wave-54 L4):** Reshape `PER_KB=true` W2 (`gemm_trellis_prefill.cu:7344`) to a **1024-thread (`32`-wave) CTA** (`16 warp_m x 2 warp_n`, `STRIPS=1`). Halving per-wave accumulators (`32 INT + 32 FP` instead of `64`) keeps VGPRs `<= 192` with **`0` spills** and fills the entire WGP (`32` waves = `8` waves/SIMD) at `1 CTA/WGP`.

### Trap 2 — Selective IU8 WMMA Bank-Coloring on `AMD clang 24`
- **Commits:** `d60d22c` (Wave-53), `02745a2` (Wave-54A), `3521848` (Wave-55).
- **The Trap:** `nefon/CMakeLists.txt:214` sets `NEFON_DISABLE_WMMA_BANK_COLOR=1` by default because inline-asm register pinning (`asm("v[...]")`) on FP16 and GDP-WY WMMA kernels blocks LLVM's machine scheduler from interleaving `ds_load_b128` / unpack ALU with `v_wmma` (measured **`-24.8%` prefill drop**, `4,321.5 -> 3,250.1 tok/s`, plus spills). **However**, disabling bank-coloring on the **44 hot IU8 trunk kernels** caused `AMD clang 24` to inflate them from **`129–134 VGPR` (2 CTAs/WGP) -> `202 VGPR` (1 CTA/WGP)**!
- **Proven Fix (`02745a2`, `gemm_trellis_prefill.cu:5863-5880`):** Split the macro guard:
  - `NEFON_DISABLE_WMMA_BANK_COLOR=1` (default ON in CMake) unpins **FP16 & GDP-WY** WMMA kernels.
  - **`NEFON_DISABLE_IU8_WMMA_BANK_COLOR`** (default UNSET) guards `exl3_wmma_iu8_db_bank_free` (`C/D` in `v[0:63]`, `A` in `v[66:81]`, `B` in `v[83:98]`), keeping all 44 IU8 trunk kernels pinned at **`129–134 VGPR`, `2 CTAs/WGP`, `0` spills**.

### Trap 3 — LDS Budget & `N-Block-Outer` Ceiling (`64 KiB` / CTA)
- **Commits:** `ebd8244` (Sprint-2A Part 1), `b39ba5f` (Sprint-2A Part 3), `5e4efb7` (Sprint-2B), `d60d22c` (Wave-53).
- **Proven Static-LDS Envelopes (always lock with `static_assert`):**
  - `Exl3MoeDbSmem<64>` = `24,576 B` -> **5 CTAs/WGP** (`nemochonk_moe_pool.cu:6448`)
  - `Exl3MoeDbSmem<128>` = `32,768 B` -> **4 CTAs/WGP** (`nemochonk_moe_pool.cu:6449`)
  - `Exl3MoeDbSmem<256>` = `49,152 B` -> **2 CTAs/WGP** (`nemochonk_moe_pool.cu:6450`)
  - `opus_k2_v2_inline_mq32_q12_kernel` = **`64,008 B`** -> **2 CTAs/WGP** (`nemochonk_opus_k2_int4_scan.cu:6134`)
  - `Exl3MrWhtIu8Bm256Epi2Smem` = **`65,536 B`** -> **2 CTAs/WGP** (`gemm_trellis_prefill.cu:7316`)
- **The Trap:** Never add dynamic `extern __shared__` on top of near-64 KiB static LDS without checking `.group_segment_fixed_size` in ELF metadata first. Crossing `65,536 B` total per CTA fails kernel launch; crossing `43,690 B` drops `3 -> 2` CTAs/WGP; crossing `32,768 B` drops `4 -> 3` CTAs/WGP.

### Trap 4 — Wave32 Half-Warp Butterfly (`{1, 2, 4, 8}`)
- **Commits:** `5e4efb7`, `02745a2`, `3521848`.
- **The Win:** In Wave32, `__shfl_xor_sync(0xFFFFFFFFu, val, off)` over `off ∈ {1, 2, 4, 8}` stays strictly inside each **16-lane half-warp** (`lanes 0..15` and `lanes 16..31`) using fast single-cycle `ds_swizzle` / DPP with **zero LDS and zero `__syncthreads()`**.
- **Applied Pattern (`gemm_trellis_prefill.cu:6896-6915`):** Fused W1 `I8_OUT` epilogue maps `lanes 0..15` to cols `bn+0..63` and `lanes 16..31` to cols `bn+64..127` (4 elements/lane), computing per-64-column `WHT-128`, `absmax`, INT8 quant, and `row_sum` reduction purely in registers.

### Trap 5 — `96 MiB` MALL Residency & Non-Temporal Bypass
- **Commits:** `84bf44a` (Wave-51), `d60d22c` (Wave-53), `3521848` (Wave-55).
- **The Budget:** Hot decode structures (`MTP-4b + DH16-4b = 50.49 MiB`, router weights, RMSNorms, active KV/state slices) fit comfortably inside the **96 MiB MALL** with ~45 MiB headroom. In prefill, keep tiled `a1_rot` groups within MALL (`<= 32 MiB` pinned micro-group cap or `<= 77 MiB` balanced cap) and align producer/consumer M-tile order to avoid L2/MALL cache-order inversions (worth up to `~2.0 GiB` of wasted MALL refill per 1K tokens; `nemochonk_engine.cu:18786`).
- **The Trap:** Streaming cold multi-hundred-MiB weights or write-once cold outputs through default cacheable loads/stores evicts hot decode/activation structures from MALL.
- **Proven Fix:** Use `slc+dlc` nontemporal weight loads (`MEGASLOT_HIP_NONTEMPORAL_W=1`, `+4.2%` `M=1` speedup; `fused_dlc_gemv_lora_w32` eliminates `96.38 MiB/wave` MALL thrashing) and `_nt` streaming stores on cold outputs.

### Trap 6 — WSL2 `/dev/dxg` vs Native Linux `/dev/kfd`
- **Commits:** `d60d22c` (Wave-52/53), `3521848` (Wave-55 L8b).
- **Single Runtime Probe:** Always use `hf::platform::is_wsl2()` / `hf::platform::is_native_linux()` (`nefon/include/nefon_platform.hpp`). It is **fail-closed**: unreadable `/proc/version` or `/dev/dxg` without `/dev/kfd` stays on the conservative WSL2 path.
- **WSL2 Hard Limits & Workarounds:**
  1. **6 GiB pinned host RAM ceiling:** Host-offload slabs and bounce buffers must cap pinned allocations on WSL2 `/dev/dxg`.
  2. **Recycled AQL queue sync guard (`nemochonk_kernels.cu:18322`):** `maybe_sync_dsa_idx_amd()` synchronizes streams for `M >= 9` on WSL2 before sparse DSA-indexer scoring to avoid `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (`0` cost on native Linux `/dev/kfd`, `M=1` decode, and `M<=8` verify).
  3. **`O_DIRECT` / NVMe double-buffering:** Hard-gated via `hf::platform::resolve_native_linux_feature()` — never active on WSL2 unless an explicit `*_FORCE_WSL` escape hatch is set.
  4. **WDDM launch overhead:** WSL2 WDDM submission latency punishes ungraphed tiny kernels. HIP Graphs (`seg8m` graphs + Wave-55 L8b Step 2–4 HIP graphs) eliminate **`~479` kernel launches/step**.

### Trap 7 — Mandatory Zero-Spill Gate & Pre-Commit Verification
- **Commits:** `ebd8244` (`0/1673` spills), `b39ba5f` (`0/1983` spills), `e81ffc4` (`31/31` kernels `0` spills), `3521848` (2-CTA `0`-spill W1 Direct-IU8).
- **Mandatory 4-Step Workflow before committing any `.cu`/`.cuh` change:**
  ```bash
  # 1. Compile the modified TU offline with exact flags from CMakeFiles/nefon_core.dir/flags.make
  # 2. Run the automated ELF/spill census gate (0% GPU):
  scripts/artisan_gfx1100_census.sh --fail-on-spill <new.cu.o>

  # 3. For 2-CTA 512t kernels, also enforce the VGPR cliff & compare against baseline:
  scripts/artisan_gfx1100_census.sh --fail-on-spill --max-vgpr 192 \
      --filter "exl3_moe_w1_iu8" --compare <base.cu.o> <new.cu.o>

  # 4. Hygiene & EOL preservation:
  git diff --check
  ```
- **Pass Criteria:** `0` VGPR spills, `0` SGPR spills, `priv_B == 0` on all new/modified kernels, target `CTA/WGP` preserved, no unintended LDS jump, and existing file EOL preserved (pure LF for scripts/docs; match existing TU EOL).

---

## 3. OpenStriker-Style Fail-Closed Mutation & Negative-Gate Protocol

Treat every passing test, parity check, and A/B benchmark as **unproven** until a negative check proves the gate actually trips on failure:

1. **Fail-Closed Dispatch & Feature Gates:**
   - New fast-path kernels ship opt-in (`default=0`) or behind `resolve_native_linux_feature()` until offline census + GPU parity + live A/B pass.
   - Unknown runtime, unknown arch, invalid shape, or missing capability must **fail closed** to the verified reference path — never silently enter an unverified fast path.
2. **Negative-Gate (Mutation) Verification:**
   - Whenever adding a new parity test, `static_assert`, or census check, deliberately inject a 1-line fault (e.g., perturb one output element by `1e-3`, bump a tile offset by `1`, pad LDS past `65,536 B`, or lower `--max-vgpr` below actual) and confirm the gate exits **non-zero** with a clear diagnostic, then revert the fault. A check that has never caught a real mutation is not a gate.
3. **No Silent Fallback in A/B Runs:**
   - Every kernel family / runtime branch must emit an explicit startup or dispatch-counter trace (e.g., `hf::platform::log_platform_banner_once()`, `seg8m_launches_`, per-path counters). An A/B speedup or parity result is invalid unless telemetry proves the candidate kernel actually executed (`dispatches > 0`).
4. **Dual-Tolerance & Edge-Shape Matrix:**
   - Integer/pack/WHT/index paths require **bit-exact (`0` ULP / `0` mismatch)** parity.
   - FP16/FP32 GEMM & attention paths enforce both `max_abs` and `rel_l2` thresholds across boundary shapes: `M=1`, non-tile-aligned tail `M` (e.g., `M=17, 65, 257`), `B >= 2`, empty/all-masked sparse sets, and causal boundaries.

---

### Trap 8 — `MachineSink` VGPR Explosion, `vgpr % 4` Bank Collision, `BK=16` Swizzle & `BT=16` GDP-WY (Package #12 + Deep Research)
- **`MachineSink` pass (`+44..+56 VGPR` cliff):** On LLVM 23/24, when a conditional block (e.g., prefetch) follows a fold/accumulator block inside a loop, `MachineSink` sinks folds across the branch, keeping all 8 integer partial sums live simultaneously (`158 -> 210 VGPR`, `2 -> 1 CTA/WGP`). Fix: `asm volatile("" : "+v"(acc))` after each fold, or `-mllvm -disable-machine-sink` for that TU (works with device LTO).
- **Alternating Fold (`12582912.0f = 1.5 * 2^23` trick for `PER_KB=1`):** Seeding `i32` WMMA accumulators at `bits(±12582912.0f)` avoids `v_cvt_f32_i32` whenever `|sum| < 2^22` (`64 * 127 * 255 = 2,072,640 < 4,194,304`), cutting `PER_KB=1` W2 from `198 -> 160 VGPR` (`2 WGs/WGP`, `16 KiB` LDS, `+4.1%` loop clocks).
- **`VGPR <= 120` occupancy jump (+20% waves):** `121..144` VGPR rounds to `144` (`10` waves/SIMD); staying `<= 120` jumps to **`12` waves/SIMD** (`<= 96` -> `16`).
- **WMMA `vgpr % 4` bank collision (`ROCm/hrx-system#3582` / `llvm#204254`):** Colliding `{A,B,C,C+1}` on the same `vgpr % 4` bank slows `f16`/`iu8`/`iu4` WMMA from `32 -> 34` cycles (`-6%`). Interleave `>= 2` independent `16x16` accumulators per wave.
- **32-Bank XOR Swizzle (`BK=16` is a no-op!):** On `gfx1100`, 16 FP16 elements fill 1 swizzle unit (`blocks = 1`), so XOR swizzle only removes bank conflicts at `BK >= 32` (32/64).
- **`GDP-H3` (`n_h = 3`) Block-WY:** MUST use **`BT = 16`** (`L = 48`, `23-27 KiB` LDS; `BT = 32` exceeds `64 KiB` at `72 KiB`), diagonal `16x16` in FP32 registers + off-diagonal via **`v_wmma_f32_16x16x16_f16`** (~8x lower error than BF16 on L2-normalized keys).
- **Hard Bans:** NEVER link `ROCm/aiter` on RDNA (silent garbage `relerr 1.4` + CVE-2026-49121). NEVER fork multi-stream `ev_fork`/`ev_join` (`NEFON_MOE_SHEXP_PARALLEL_DAG=1`) inside a `hipStreamBeginCapture` graph on WSL2 `/dev/dxg` (always guard with `!w51_stream_is_capturing(stream_)`).

---

## 4. Future Target: Radeon Pro VII (`gfx906` / Vega20) Sidecar Notes

| Property | Radeon Pro VII (`gfx906`, Vega20) | Portability / Role Guidance |
| :--- | :--- | :--- |
| **Compute & Wavefront** | **60 CUs** (3,840 SPs), **Wave64** native, 64 KiB LDS/CU, 102 SGPRs, VGPR granule 4 | **NOT Wave32!** Gate `ballot_w32` / 16-lane Wave32 shuffles behind `#if defined(__gfx1100__)`. No WMMA/VOPD/`v_permlane16`/DPP8; FP32 atomicAdd becomes CAS loop. |
| **Matrix / Dot Units** | **NO WMMA, NO MFMA** (pre-CDNA Vega20) | Use packed FP16 (`v_pk_fma_f16`, ~26.2 TFLOPS), `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`, ~52.4 TOPS, offset-nibble signed keys), `v_dot8_i32_i4`, + 1:2 FP64 (~6.5 TFLOPS). |
| **Memory & Dual-GPU Ubuntu Stack** | **16 GiB HBM2** (~1 TB/s, no MALL, `VMM: no`) | Single-process `gfx1100 + gfx906` via `ROCm/TheRock 7.12-10.x + rocBLAS PR #4781` (`-DAMDGPU_TARGETS="gfx1100;gfx906"`, `ROCBLAS_USE_HIPBLASLT=0`, `HIP_FORCE_DEV_KERNARG=1`, `amdgpu.noretry=0`, `-mllvm -amdgpu-sched-strategy=max-ilp`, NEVER `HSA_OVERRIDE_GFX_VERSION`). **Day-1 BIOS/HW checks:** disable `7950X3D` iGPU (`gfx1036`, avoids `>2` agent SIGSEGV `ROCm#2936`), keep HBM2 ECC ON (`sramecc+`), avoid X670E chipset Gen1 x4 drop (prefer CPU PCIe slot, BIOS >= AGESA `1.1.7.0`), `150-180 W` PPT cap, poll coherent host memory (`HostShmAllreduce` `5.0-5.4 us`) instead of stale L2 over PCIe. Primary role: **continuous MTP / draft-head trainer** + sidecar encoder (`0` coupling to XTX decode). |

---

## 5. Wave-58/59/60 Verified Silicon — Live `[M]` Wins & Traps

### Zero-Spill Census (`900+` compiled kernels, `scripts/artisan_gfx1100_census.sh --fail-on-spill`)
- **`0` VGPR / `0` SGPR spills across all `900+` kernels** after the Wave-58/59/60 landings (`0` errors / `0` warnings with the exact `nefon_core` `flags.make` flags + `-Werror`).
- **Reference footprints to preserve** (census deltas vs `HEAD` baseline before touching these TUs):
  - `NEFON_V4_READONLY_GHOST` m=2 ghost pass, `M=1..8`: **`110 VGPR`**, `0` spills, whole-pass graphs intact.
  - **V4 Adapter Fusion** (`nemochonk_v4_nested_adapter.cuh`, `NEFON_V4_ADAPTER_FUSE=1`): fused snapshot+K1 Stage 1 **`92 VGPR` / `36,908 B` LDS**, K1 Stage 2 + `wr_read` **`72 VGPR` / `140 B` LDS / `8 CTA/WGP`**, K2 Stage 2 + `wr_dual_read` **`110 VGPR` / `37,092 B` LDS**. The fusion is **compile-time** (`kFusedRead`/`kFusedDual` template flags): the legacy specializations keep the pre-fusion footprint (`68/75/92/80 VGPR`) because runtime flags cost the legacy path `+22/+23 VGPR`.
  - `v4_step200_halt_gate`: **`17 VGPR`**.
  - `AUTO_INT8` 32-token tiled prefill (`NEFON_LORA_AUTO_INT8=1`, Slot 0/1 outside the arena): **`31 / 10 VGPR`**.

### Live `[M]` V4 Decode Scoreboard (Core v7++, RX 7900 XTX, ROCm 10.3, WSL2)
- **Graph-node diet:** `1,305 -> 1,113` nodes per whole-pass graph (`-192`), driven by the adapter launch fusion (`48 -> 24` launches per 8-pair step) and Step 2-4 HIP graphs.
- **Whole-pass graph replay:** `23.67 -> 18.79 ms/call`.
- **`V4 + Slot 1 AUTO_INT8 + W49A 131K`:** `18.83 ms/call` = **`+0.04 ms`** LoRA overhead over the bare V4 path, **`112.97 tok/s`** decode, **`1,986 tok/s`** prefill.

### Trap 9 — `dwm.exe` WDDM VRAM Eviction (`4.88 GiB`) on Windows/WSL2
- **The Trap:** Under WDDM overcommit `hipMemGetInfo` **lies**: it reports the arena as free while `dwm.exe` (Desktop Window Manager) holds **`4.88 GiB`** of the adapter's VRAM as shared/evictable residency. The first eviction of a hot weight page mid-step costs tens of ms and silently invalidates every `[M]` A/B number taken after it.
- **Detection (Wave-60A telemetry):** At boot the engine runs a **2 ms, `32 MiB` `vram_tail_gbps` residency probe** (read bandwidth of the arena tail). **Warn below `250 GB/s`** — a tail that slow means the pages are not resident and WDDM is paging. Watch `nefon_vram_tail_gbps` and the sticky `nefon_wddm_eviction_detected` in `/metrics` (also in `/api/live-session`) and treat an eviction flag as "benchmark run void".
- **Rule:** Size the arena from the WDDM-aware free number (not `hipMemGetInfo`), leave headroom for `dwm.exe`, and re-probe after any window drag/resize storm on the Windows host before trusting a timing.

### Trap 10 — `pack_and_upload_fixed_slot{_i8}`: Sync Before the Local Buffer Dies
- **The Trap:** `pack_and_upload_fixed_slot` / `pack_and_upload_fixed_slot_i8` (`nemochonk_engine.cu`, runtime-LoRA slot loader) pack the weights into the lambda-local `h_pack` (`std::vector<uint16_t>`) and the desc table, then upload them with `cudaMemcpyAsync` on `stream_`. Returning before the DMA completes frees the vectors -> **heap-use-after-free during DMA** (silent corruption on device, or a device memory fault much later).
- **Rule (`HF_CUDA_CHECK(cudaStreamSynchronize(stream_))` right after the two `cudaMemcpyAsync` calls):** sync before the local host vectors go out of scope, or move the staging into a member that outlives the stream. Keep the sync on the loader path only — never on the decode stream.

### Trap 11 — Multi-IU8 Scratch Cap: `48 -> 64 MiB` (`moe_trellis_verify.cu:4107`)
- **The Trap:** The fused multi-output prequant-INT8 prefill path (`launch_exl3_prefill_multi_4out_prequant_i8`, W37-3) writes `x_q` / `s_x` / `row_sum` for up to four outputs into the scratch suffix and is gated by `i8_total_pre <= 64 MiB` (`moe_trellis_verify.cu:4107`, raised from `48 MiB` so 2x4096-row superblocks with several IU8 outputs still take it). Size the cap from the wrong number and the path either silently falls back to the FP16 `x_rot` HBM round-trip (slower, no error) or collides with the next consumer of the suffix.
- **Rule:** Budget **`64 MiB`** of the suffix whenever more than one IU8 output is live (`48 MiB` otherwise), keep the FP16 fallback guarded and the per-output `all_i8_b <= 48 MiB` constraint valid even when `all_x_bytes > 48 MiB`, and keep `set_exl3_linear_scratch_limit` / the W49A `stage_kv_prefix` floor consistent with it.

### Trap 12 — W49A Hot-VRAM KV Is Pinned Host RAM: Prefill MQA Must Never Read It Over PCIe
- **The Trap (Wave-59 root cause):** The W49A tier keeps the DSA **KV** in `cudaHostAllocMapped` memory (only the indexer K is in the arena). `stage_kv_prefix` (`nemochonk_engine.cu`) copied only the `past` prefix and only for the first micro-batch of a block, so the remaining micro-batches ran the FAST_K4/I8QK MQA kernel with the **host** pointer: `2,048 rows x 2,048 keys x 256 B = 1.07 GB` per call over PCIe = **`~135 ms/call`**, `7.59 s` per `13.5K`-token prefill at `7.9 GB/s`, while `kv_stage=` showed `2.6 ms`.
- **Rule:** Every host-KV prefill MQA call must read a VRAM copy (full-prefix stage for every micro-batch, ~`3.4 MB` H2D, or keep `kv_prefetch_ptr_` alive for the whole block). Check the `[prefill-prof] dsa breakdown` `mqa=` bucket against `kv_stage=`: a ratio above ~`10x` means PCIe, not compute.
