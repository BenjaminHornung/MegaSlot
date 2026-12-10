# Research: MiniMax MFlashKV (SSD KV Cache) & Adaptation Analysis for Nefon (`nefon-serve`)

- **Branch (local-only):** `exp/ssd-kv-mflashkv` (branched from `origin/main` / `v0.2.0` @ `ee07cc3`)
- **Primary sources inspected directly:**
  - Repo: `https://github.com/MiniMax-AI/MFlashKV` (MIT license, cloned & audited: `README.md`, `DESIGN.md`, `API_IOLINK.md`, `target/README.md`, `src/cuda/local.cuh`, `src/cuda/local_host.cc`, `src/cuda/batch_kernels.cu`, `target/mflashkv_target.c`)
  - Paper: `docs/MFlashKV-MiniMax.pdf` (*"MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving"*, MiniMax / PKU / UCAS, Dec 2026)
  - Companion papers: MiniMax Sparse Attention 2 (`arXiv:2612.07395`), MiniMax-M4 (`arXiv:2612.11484`)
  - Blog: `https://www.minimax.io/blog/mflashkv-open` (2026-12-07)
  - Nefon codebase audited: `nefon/include/hyperfold_config.hpp`, `nefon/include/kernel_contract.cuh`, `nefon/include/prefix_ring_cache.cuh`, `nefon/csrc/runtime/prefix_ring_cache.cu`, `nefon/csrc/attention/tier2_cold_kv.cu`, `nefon/csrc/attention/qsa_paged_int8.cu`

---

## 1. Executive Summary: What MiniMax Actually Built in MFlashKV

**MFlashKV** is **not** just a generic SSD KV-offloading library — it is a **4-part full-stack model + cache + kernel + NVMe transport co-design** built for MiniMax-M4 (3T-class sparse-attention MoE, 68 layers, 66 offloaded):

1. **Model-side 2-Layer Lookahead Indexer (No Corrective Reads):**
   - Layer $\ell$'s sparse indexer is trained (continued training with `stop_gradient` + KL distillation from main attention) to take the **pre-MoE residual state of layer $\ell - 2$** ($x_{\ell-2}^{\text{pre}}$).
   - Because attention consumes those exact Top-$k$ block IDs directly (single-stage, no second indexer pass like Janus), **zero corrective reads** ever land on the critical path.
   - This opens a deterministic **1.5-layer overlap window**:
     $$A_\ell = T_{\ell-2}^{\text{MoE}} + T_{\ell-1}^{\text{layer}}$$
     where index selection + cache planning hide behind $T_{\ell-2}^{\text{MoE}}$ (MoE all-to-all) and SSD reads hide behind $T_{\ell-1}^{\text{layer}}$.

2. **Learned 4x Softmax Pool + FP4 Index Keys (14.2x Smaller HBM Index):**
   - Naive 4x AvgPool collapses needle retrieval (`RULER-32K MK: 81.8% -> 28.2%`).
   - MiniMax trains a per-layer learnable probe $\hat{q}_\ell \in \mathbb{R}^{128}$ to compute softmax-weighted pooling over every 4 consecutive index keys, quantized to **FP4** (`72 B / 4 tokens = 18 B/token/layer`, `288 B` per 16-token block vs `4,096 B` FP16).
   - The **entire compressed index stays resident in GPU HBM**, so block selection never waits on SSD I/O.

3. **Page-Aligned 4 KiB Shared-KV Block + Global Exact-LRU HBM Cache + Prefill Warm-Up:**
   - Main branch uses shared-KV MQA (`256 dims`: 64 RoPE + 192 rotation-free reused as V) in **FP8**, so **16 tokens = `16 × 256 B = 4,096 B` (exact 1 NVMe 4 KiB page)**. One missing block = one 4 KiB SSD read (zero sub-page read amplification).
   - A **single global exact-LRU HBM pool per GPU** shared across all requests and all offloaded layers lifts worst-layer hit rates (`85.2% -> 89.3%`, mean `93.8%`), cutting busiest-layer SSD reads by 30% vs isolated partitions.
   - **Prefill Tail Warm-Up:** Before decode step 1, prefill sends the union of Top-$k$ blocks selected by the last $\min(L_{\text{ext}}, 512)$ prompt tokens to the decode HBM cache, jumping step-1 hit rate from `0% -> 84%` (`90%` by step 2) and cutting decode SSD traffic by 25%.

4. **GPU-Driven, CPU-Bypass NVMe I/O Engine (`submit_batches` / `finish_batches`, CUDA-Graph Safe):**
   - Custom Linux kernel module `mflashkv_target.ko` takes **exclusive control of raw offline NVMe SSDs** (unbinds native `nvme` driver), creates per-GPU NVMe SQ/CQ pairs and 4 KiB staging slots (in pinned DRAM or GPU HBM DMA-BUF), and exposes SQ, CQ, staging, and 4-byte SQ/CQ doorbells to GPU warps (locally via PCIe BAR `cudaHostRegisterIoMemory` or remotely over one-sided RoCEv2 GPUDirect RDMA / Ascend UDMA).
   - **Split async execution (no resident spinning poller!):**
     - `submit_batches`: 1 warp per link writes 64-byte NVMe SQEs and rings the MMIO doorbell (`st.global.mmio.relaxed.sys.u32`), then exits immediately (`~16 µs`).
     - Model runs layer $\ell-1$ while SSD services reads autonomously (`~32–137 µs`).
     - `finish_batches`: 16 warps take CQ snapshot (`ld.acquire.sys.global.u64`), scatter 4 KiB staging slots into reserved HBM slots, and ring CQ-head doorbell.
   - Reads counts & request descriptors from **device memory**, so it replays inside **CUDA Graphs** with zero host sync or graph breaks.

**Published headline results (MiniMax-M4, 16-rank DP-EP decode, 32 NVMe SSDs):**
- At 768 sessions (fits HBM): **99.3%** of All-HBM throughput (`38.5K` vs `38.8K tok/s`), `14.2 ms` median TPOT, only `1.7%` read stall.
- At 1,152–1,920 sessions (beyond HBM & 1.4 TB/node DRAM): scales to **53.8K tok/s** (`0.2%` read stall), **1.5–1.8x** throughput of Janus at half the TPOT, and **+25.3%** peak throughput over DRAM-backed HiSparse.

---

## 2. Hard Compatibility Audit: Can We Drop MFlashKV Straight Into Nefon on SV41?

Direct audit of MiniMax's source code against SV41 (`4x RTX 3090 sm_86`, `247 GiB RAM`, `1x ADATA LEGEND 900 PRO 954 GiB Gen4 x4 NVMe` mounted as `/`, Linux kernel `7.0.0`):

| Requirement in `MiniMax-AI/MFlashKV` | Verified Code Evidence | Status on SV41 + Nefon (`Qwen4-35B-A3B`) |
|---|---|---|
| **GPU Architecture: Hopper SM90+** | `src/cuda/local_host.cc:132`: `if (gpu.major < 9) return -ENOTSUP;`<br>`src/cuda/local.cuh:94`: uses Hopper TMA `cp.async.bulk.shared::cluster.global...` | **BLOCKER (portable):** RTX 3090 is Ampere `sm_86`. Doorbell PTX (`st.global.mmio.relaxed.sys.u32`, `ld.acquire.sys.global.u64`) works on `sm_86`, so replacing TMA with `cp.async` / `uint4` warp copies is ~50 LOC, *if* raw NVMe is available. |
| **Dedicated Offline Raw NVMe + `mflashkv_target.ko`** | `target/README.md`: must unbind native `nvme` driver (unmount filesystems); `mflashkv_target.c` whitelists vendor IDs `0x1e3b`, `0x144d`, `0x19e5`. | **HARD BLOCKER on current SV41:** Only NVMe (`nvme0n1`, ADATA `1cc1:64ba`) is the OS root disk (`/`). Cannot unbind without adding a 2nd dedicated NVMe SSD and patching the vendor whitelist. |
| **Trained 2-Layer Lookahead Model** | `MFlashKV-MiniMax.pdf` Table 4: training-free 2-layer lookahead drops `RULER-32K MK` `81.8% -> 70.2%` (`-11.6%`); recovery required continued training with KL distillation. | **MODEL GAP:** `Qwen4-35B-A3B` is a frozen pre-trained checkpoint whose QSA indexer expects layer $\ell$'s own input. |
| **4 KiB Page-Aligned Block KV** | MiniMax-M4: 16 tok × 256 B FP8 shared KV = `4,096 B` exact. | **NEAR-EXACT MATCH in Qwen4!** In Nefon's `QsaPagedKvCache`, 1 QSA indexer block = **4 tokens**, 2 KV heads, `head_dim=256`, INT8: `K_int8 (2,048 B) + V_int8 (2,048 B) = 4,096 B` exact! (Scales add `256 B`, which can stay tiny in VRAM/DRAM or be packed alongside!) |

---

## 3. Why Nefon (`Qwen4-35B-A3B`) Has Unique Architectural Advantages Over MiniMax-M4

Comparing `nefon/include/hyperfold_config.hpp` and `kernel_contract.cuh` against MiniMax-M4 reveals **three huge structural advantages** for Nefon:

1. **Only 10 QSA layers (every 4th layer: `3, 7, 11, ..., 39`), NOT 66 of 68!**
   - The other 30 layers are **GatedDeltaNet (GDN)** linear recurrence with a **fixed 120 MiB state** regardless of context length.
   - Between two consecutive QSA layers ($\ell-4 \to \ell$), there are **3 full GDN + MoE layers** (~1.2–2.0 ms at batch=1, even longer at batch > 1) — a much wider I/O overlap window than MiniMax-M4's 1.5 layers!
   - Total KV + indexer footprint across ALL 10 QSA layers is only **11.25 KiB/token** (`10,240 B` INT8 KV + `640 B` scales + `640 B` FP16 indexer).

2. **Tiny Indexer Footprint & Trainable Size:**
   - Nefon's QSA indexer already compresses **4 tokens → 1 block** (`IDX_DIM = 128`, FP16 = `640 B/token` across all 10 layers).
   - At 500K tokens, the entire 10-layer FP16 `idx_pool` is only **305 MiB** (and quantized to INT8/FP8 would be **152 MiB**!).
   - All 10 QSA `index_qk_proj` weight matrices combined are only `10 × 2048 × 640` = **13.1M parameters** — small enough to distill a **lookahead QSA indexer adapter** on SV41's 4x RTX 3090s (frozen backbone, KL loss against exact QSA attention, just like Nefon's existing PHOTON/DFly2 adapters!).

3. **Already-Aligned 2,048-Token `PrefixRingCache` Chunks:**
   - Each `PrefixRingCache` KV chunk (`2,048 tokens × 10 layers`) is **23,592,960 bytes = 22.50 MiB = exactly `5,760 × 4 KiB` pages**!
   - It is keyed by a pure C++20 **BLAKE3-128 rolling prefix hash** (`Hash128`), completely decoupled from GPU memory layout.
   - A 100K-token conversation is ~50 chunks + 1 recurrent imprint (`61.56 MiB`) ≈ **1.18 GiB total**.

---

## 4. Two Distinct SSD KV Architectures for Nefon (Phased Roadmap)

Because SV41 already has **454K-token VRAM KV capacity** on 1x RTX 3090, **171 GiB free Host DRAM** (`Tier2ColdKvPool` already supports mapped 2MB HugePages for 1M–2M+ tokens), and a single OS **PCIe Gen4 x4 NVMe (`ADATA LEGEND 900 PRO`, ~6–7 GB/s seq, 454 GiB free)**, the right engineering strategy splits cleanly into **two phases**:

### Phase 1 (High Immediate ROI, Zero Risk, Works on Existing Filesystem): **Tier-3 Persistent NVMe Prefix Store (`SsdPrefixStore`) Behind `PrefixRingCache`**

**Problem solved right now:**
- Today, `--prefix-ring-gib 16` holds only **~13 sessions of 100K tokens** in RAM, and **every cached prefix is lost when `nefon-serve` restarts**.
- For Hermes Agent workloads (multiple concurrent repos/projects, long paused sessions, server restarts), evicting a 100K session forces a `7.96s` (PHOTON) or `31.2s` (Exact) cold prefill.

**Design (adapted from MFlashKV's prefill/session lifecycle + Nefon's `PrefixRingCache`):**
- Keep **Tier-1 (VRAM `ckpt_last_`)** and **Tier-2 (Host HugePage `PrefixRingCache`)** untouched for sub-400 ms hot/warm turns.
- Add **Tier-3 (`--prefix-ssd-dir <path>` + `--prefix-ssd-gib <N>`)**: a pre-allocated, 4 KiB-aligned ring/slab file on NVMe accessed via **`O_DIRECT` + Linux `io_uring` (or async `pread`/`pwrite` thread pool with pinned HugePage staging buffers)** — zero kernel module, zero root disk unbind, works on any ext4/xfs NVMe!
- **Write-behind (off critical path):** Whenever `PrefixRingCache::capture_boundary()` or `capture_kv_only_boundary()` writes a 22.5 MiB KV chunk (or 61.56 MiB recurrent imprint + `LeafInfo` PHOTON tiles) into RAM, an async background writer flushes it to SSD with `O_DIRECT` (`pwrite` 22.5 MiB sequential = `~4 ms`, completely invisible to decode!).
- **Persistent index:** Compact append-only manifest / SQLite-free binary index mapping `Hash128 -> {ssd_offset, parent_hash, prefix_len, comp_start, comp_end, tiles[], ple_last_ids[], crc32c}` so cache **survives restarts**.
- **Double-buffered pipelined SSD -> HugePage -> GPU restore:**
  - On RAM `PrefixRingCache` miss, check SSD index for longest `Hash128` prefix chain.
  - Stream 22.5 MiB chunks from NVMe (`O_DIRECT` sequential / multi-block async reads at ~5–6 GB/s) into 2 alternating pinned HugePage staging slots -> overlap H2D PCIe DMA + `prefix_unpack_kv_chunk_kernel` directly into GPU VRAM!
  - **Expected 100K-token restore latency (1.18 GiB):**
    - `1.18 GiB / 5.5 GB/s ≈ 215 ms` (SSD read overlapped with GPU unpack) + `~350 ms` PHOTON tail probe = **~0.55–0.60 s total** (vs `7.96 s` PHOTON cold prefill = **~13x faster**, or vs `31.2 s` Exact cold prefill = **~50x faster**!).
  - **Capacity:** 100 GiB on `nvme0n1` stores **~85 full 100K-token sessions** (~8.9M deduplicated tokens) across restarts at `$0` extra hardware cost.

### Phase 2 (Research Track — MFlashKV-Style Decode-Time Sparse KV Offloading to SSD): **VRAM Global Exact-LRU + SSD Backing for 1M–10M+ Context or High-Concurrency Multi-Session Serving**

**When Phase 2 matters:**
- When serving **many concurrent long sessions** whose combined KV exceeds both VRAM (24 GB) and available DRAM (e.g., 32–64 GB workstation or 4-GPU multi-tenant serving), OR single-session context > 2M–10M tokens.

**Key architectural ingredients borrowed directly from MFlashKV and adapted to Nefon:**
1. **Keep `idx_pool` + `k_scale/v_scale` resident in VRAM:**
   - Per 4-token block across 1 layer: `K_int8 + V_int8 = 4,096 B` (exact 1 NVMe 4 KiB page!).
   - Scales (`256 B/block`) + `idx_pool` (`256 B/block`) = only `512 B/block` (`1.25 KiB/token` across all 10 layers -> only `1.25 GiB` for **1M tokens**!).
   - Result: **1 missing QSA block = 1 exact 4 KiB NVMe page read**, matching MFlashKV's zero-read-amplification property without retraining the main KV heads!
2. **Global Exact-LRU VRAM Block Pool + Prefill Tail Warm-Up (MiniMax Section 6):**
   - Replace static VRAM-vs-Tier2 token cutoff (`tok < kv.max_tokens`) with a **global exact-LRU pool** shared across all 10 QSA layers (and all requests), seeded by the union of Top-512 blocks selected by the last 64–512 prefill tokens.
   - Expected hit rate: **90–95%** steady-state → only **~25–50 missing 4 KiB blocks per QSA layer** per decode step.
3. **Lookahead Window & Transport Path:**
   - **Step 2a (No retraining, software `io_uring`):** Test **prev-step + 1-to-2-layer lookahead** (with `io_uring` `IORING_SETUP_SQPOLL` + `IORING_REGISTER_BUFFERS` `O_DIRECT` into pinned DRAM mapped to GPU) overlapping the **3 GDN+MoE layers** (~1.5 ms) between QSA layers.
     - Note: 40 random 4 KiB reads batched at QD=64 on Gen4 NVMe take `~100–200 µs`, which fits inside 3 GDN+MoE layers — *provided* miss rate stays <10% and corrective reads are rare!
   - **Step 2b (True MFlashKV Co-Design — Distilled 13M-param Lookahead Indexer):**
     - Train a tiny **13.1M-param lookahead `index_qk_proj` adapter** (10 layers, frozen Qwen4 backbone, KL distillation against exact QSA attention, taking layer $\ell-2$ or $\ell-3$ pre-MoE residual — exploiting Qwen4's 3-GDN gap!).
     - Eliminates corrective reads completely while preserving full long-context recall.
   - **Step 2c (Dedicated 2nd NVMe + SM86 Port of MFlashKV `local.cuh`):**
     - Only if a dedicated offline NVMe SSD is added to SV41: port `src/cuda/local.cuh` from SM90 TMA to SM86 `cp.async`/`uint4` (~50 LOC) and patch `mflashkv_target.c` vendor whitelist for true GPU-driven zero-CPU NVMe inside CUDA Graphs.

---

## 5. Measured Baseline on SV41 (`nvme0n1`: ADATA LEGEND 900 PRO, PCIe Gen4 x4, ext4/LVM, `O_DIRECT`)

Direct measurement on a 270 MiB scratch file (`12 × 22.5 MiB` exact `PrefixRingCache::KV_CHUNK_BYTES`):

| Workload (`O_DIRECT`, no page cache) | Measured SV41 Result | Implication for `nefon-serve` |
|---|---|---|
| Seq Write (`22.5 MiB` chunks + `fdatasync`) | **5.70 GB/s** (`4.1 ms / chunk`) | Async write-behind of 2,048-token prefix chunks is virtually free. |
| Seq Read 1-thread (`22.5 MiB` chunks) | **7.14 GB/s** (`3.3 ms / chunk`) | **100K-token session (1.18 GiB) loads from SSD in ~170 ms!** (vs `7.96 s` PHOTON / `31.2 s` Exact cold prefill -> **~45x–180x** faster than cold!). **400K tokens (~4.6 GiB) in ~650 ms!** |
| Seq Read 4-thread (`22.5 MiB` chunks) | **6.46 GB/s** (`3.6 ms / chunk`) | Single-thread sequential `O_DIRECT` already saturates Gen4 x4 (`7.14 GB/s`) — super clean double-buffered pipeline! |
| Random 4 KiB `O_DIRECT` (QD=1) | **p50 = 46.9 µs**, p95 = 72.0 µs, p99 = 75.1 µs | Comparable to MiniMax Table 1 local NVMe (`32.3 µs` enterprise SSD). |
| Random 64 × 4 KiB `O_DIRECT` (8T spawn) | **p50 = 902 µs** (`14.1 µs/page`; persistent `io_uring` QD=64 will be ~200–350 µs) | Fits comfortably inside Qwen4's 3-GDN+MoE gap (~1.5 ms) for Phase 2 sparse decode offloading. |

## 6. Recommended Next Steps on Local Branch `exp/ssd-kv-mflashkv`

1. **Prototype Phase 1 (`SsdPrefixStore` Tier-3 behind `PrefixRingCache`):**
   - Pure C++20 + POSIX `O_DIRECT` single-thread double-buffered I/O (`7.14 GB/s` verified on SV41, zero external deps, zero kernel module, survives server restarts).
   - Add unit tests in `ctest` + live GPU E2E restore benchmark (100K–400K cold-after-restart vs PHOTON/Exact).
2. **Evaluate Phase 2 feasibility on real Qwen4 decode traces:**
   - Instrument `qsa_paged_int8.cu` to measure Top-512 block overlap across consecutive decode steps and across layers (`l-1`, `l-2`, `l-3`) on 100K+ prompts to quantify working-set size, global exact-LRU hit rate, and whether a tiny 13.1M-param distilled lookahead QSA indexer is worth building.

---

## 7. Revised 3-Tier Architecture for Nefon (`VRAM Global LRU` <-> `Unified DRAM` <-> `Compressed SSD Archive`)

Adapting MFlashKV's core ideas to **Qwen4-35B-A3B on a workstation with abundant Host DRAM (247 GiB on SV41) + NVMe SSD** gives **better latency than raw SSD offloading, zero model retraining, zero kernel modules, and massive multi-session capacity**:

### Tier 1 — GPU VRAM (Hot Working Set + Full Index + Pinned Sink/Local)
- **Full `idx_pool` always resident in VRAM** (`640 B/tok` across all 10 QSA layers -> only **62.5 MiB** at 100K tokens, **610 MiB** at 1M tokens). Top-512 block scoring NEVER touches PCIe.
- **Pinned Sink + Local Tail blocks** (e.g. first 512 + last 2,048 tokens) stay pinned in VRAM.
- **Global Exact-LRU VRAM Block Cache** (MFlashKV Section 6.1, unit = 1 QSA 4-token block = `4,352 B` = K_int8 + V_int8 + scales):
  - Shared across all 10 QSA layers (eliminates per-layer miss valleys).
  - Seeded on prefill completion by **Prefill Tail Warm-Up** (union of Top-512 blocks from the last `min(L_ext, 512)` prompt tokens -> step-1 hit rate jumps from `0% -> ~84–90%`).
  - On a decode miss (~25–50 blocks/layer = `108–216 KiB`), GPU warp-coalesced zero-copy gather pulls directly from Tier-2 Pinned DRAM into the reserved VRAM LRU slot inside the **same CUDA Graph** (`~12–20 µs/layer × 10 QSA layers ≈ 0.15–0.20 ms/step`, ~2–3% of a 6.5 ms decode step, **0% recall loss, zero model retraining**!).

### Tier 2 — Host DRAM (Pinned 2MB HugePages — Dual Role)
1. **Active Session Cold KV Backing (MFlashKV's SSD tier replaced by DRAM):**
   - Stores 100% of full-history INT8 KV + scales (`10.625 KiB/tok` -> **1M tokens = 10.1 GiB DRAM**, **4M tokens = 40.5 GiB DRAM**).
   - Serves VRAM LRU misses over PCIe Gen4 x16 (`~22–26 GB/s`, `~2–5 µs` latency) — **4x faster bandwidth and 15x lower latency than single-drive NVMe**.
2. **Warm Multi-Session Pool (replaces/extends `PrefixRingCache`):**
   - Holds multiple paused/recent conversations directly in DRAM slabs (e.g., 64 GiB DRAM holds **~54 full 100K-token sessions**).
   - **Instant session switching (~10–25 ms!):** Because full historical KV stays in Tier-2 DRAM and only the working set lives in VRAM, switching back to a paused 100K-token conversation only needs to load **~200 MiB into VRAM** (`60 MiB` GDN state + `62.5 MiB` `idx_pool` + `~80 MiB` warm-up blocks = **`~9 ms` over PCIe Gen4** instead of `1.18 GiB`!).

### Tier 3 — NVMe SSD (Compressed Cold Conversation Archive)
- When a conversation ages out of Tier-2 DRAM (LRU eviction or idle timeout / graceful shutdown), background CPU threads **compress** its 2,048-token chunks + GDN state and flush them asynchronously (`O_DIRECT`, `5.70 GB/s` raw) to a BLAKE3-128 content-addressed NVMe archive.
- **Compression note (to benchmark on real Qwen4 KV tensors):**
  - Quantized INT8 KV has high entropy (~1.05x–1.25x with lossless LZ4/Zstd), whereas FP32 GDN state + FP16 scales/indexer compress ~1.3x–1.8x with byte-shuffle + Zstd/LZ4.
  - Optional cold-archive **INT4 bit-packing** for archived K/V guarantees a deterministic **2.0x** SSD footprint reduction at >20 GB/s CPU SIMD speed (zero external libs), worth ablating against lossless compression on recall tests.
- Resuming an archived 100K-token conversation from SSD loads into Tier-2 DRAM in **`~170–300 ms`** (`7.14 GB/s` measured raw NVMe read), then activates in VRAM in **`~10 ms`** — **~20x–100x faster** than cold prefill and fully persistent across server restarts!

### Build Order (Incremental, Testable Milestones on `exp/ssd-kv-mflashkv`)
1. **Milestone A — Measure Real Qwen4 Working Set & Compressibility (1 quick probe):**
   - Log Top-512 block reuse / working-set size across decode steps on 100K+ prompts AND measure real Zstd/LZ4/INT4 compression ratios on live Qwen4 KV + GDN tensors.
2. **Milestone B — Tier-1 VRAM Global Exact-LRU Cache + Tier-2 Pinned DRAM Backing:**
   - Keep `idx_pool` 100% in VRAM; add GPU Exact-LRU block cache + Prefill Tail Warm-Up + zero-copy PCIe miss fill inside CUDA Graphs; support fast multi-session switching (~10–20 ms) + `--session-resume` compatibility with Tier-2!
3. **Milestone C — Tier-3 Compressed NVMe Cold Archive:**
   - Async LRU spill from Tier-2 DRAM -> compressed BLAKE3-128 NVMe slab (`O_DIRECT`), persistent across restarts, with unit tests (`ctest`) + live 100K–500K multi-session benchmark.
