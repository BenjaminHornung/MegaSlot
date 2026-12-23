# 256K Long Context & Persistent NVMe Prefix-State Cache

MegaSlot runs **full `262,144`-token (256K) context on a single 24 GB GPU** alongside 100% VRAM-resident 95B MoE experts — with **100.0% needle recall verified up to `252,310` tokens** (`30/30` across `32K–128K` + `7/7` across `200K–252K`, including 2-hop and version-conflict tests).

---

## 1. Phase-4A Automatic 256K Memory Optimization

When `--max-context` exceeds 64K (e.g. `--max-context 262144`), MegaSlot automatically engages **Phase-4A**:

| Component | Mechanism | VRAM Saved | Quality & Speed Impact |
|---|---|---:|---|
| **Zero-Copy Host-Mapped DSA KV** (`--dsa-kv-host`) | Stores `kvarn-k4v2` KV tiles for the 8 NoPE-DSA layers in pinned, GPU-mapped host RAM | **`-540.0 MiB`** | `0%` recall loss (`37/37` needles); keeps all `12,752` experts in VRAM |
| **WHT-128 INT4 DSA Indexer** (`MEGASLOT_NEMOCHONK_IDX_INT4=1`) | Compresses DSA indexer keys (`72 B/row`) with WHT-128 rotation + INT4 scoring | **`-135.0 MiB`** | **`1.84×` faster 64K prefill** (`1,631 → 3,005 tok/s`) with `10/10` parity vs. FP8 |
| **`kvarn-k4v2` KV Cache** (`--kv-cache k4v2`) | Hadamard-rotated 4-bit Keys + 2-bit Values (`128`-token tiles) | **`~4×` smaller** vs. FP16 | `0%` quality loss on `64K–252K` needles and coding matrix |

> **System RAM requirement:** Because Phase-4A maps the 256K KV pool and 147K BF16 embeddings (`864 MiB`) in pinned host RAM, **`>= 32 GB` system RAM** is recommended for `256K` sessions (`>= 64 GB` with large `--prefix-ring-gib`).

---

## 2. Measured `200K–252K` Needle Verification (`1× RX 7900 XTX 24 GB`)

All 7 tests ran cold (`cached_tokens = 0`) on `Swift-NemoChonk-95B-v5-EXL3` (`--vram-arena-mib 23300 --kv-cache k4v2 --max-context 262144`):

| Test Case | `prompt_tokens` | Prefill (`tok/s`) | Decode (`tok/s`) | Wall (`s`) | Result |
|---|---:|---:|---:|---:|---|
| `200K_single_15pct` | `200,194` | `2,723.7` | `208.8` | `73.57` | **PASS** |
| `200K_single_85pct` | `200,195` | `2,696.6` | `136.8` | `74.57` | **PASS** |
| `252K_single_10pct` | `252,270` | `2,566.2` | `165.0` | `98.41` | **PASS** |
| `252K_single_50pct` | `252,270` | `2,565.6` | `144.8` | `98.43` | **PASS** |
| `252K_single_90pct` | `252,270` | `2,541.1` | `199.8` | `99.37` | **PASS** |
| `252K_version_conflict` *(v2.4 supersedes v1.2)* | `252,310` | `2,544.0` | `131.2` | `100.84` | **PASS** |
| `252K_two_hop` *(cross-document lookup)* | `252,291` | `2,560.9` | `177.0` | `98.61` | **PASS** |

---

## 3. Multi-Turn Prefix Caching & Phase-3B Persistent NVMe Spillover

Re-prefilling a 100K–256K repository context on every session restart wastes tens of seconds. MegaSlot provides a 3-tier prefix cache:
- **L1 (VRAM live context):** zero-copy in-place prefix reuse (`0 ms` when the prompt extends the active turn).
- **L2 (`PrefixRingCache`, host RAM):** stores compact `kvarn-k4v2` KV chunks + `STATETIER` INT8 GDP-H3 recurrent state checkpoints every 256 tokens (`--prefix-ring-gib 24` default; pass `--no-prefix-ring` on tight-RAM hosts).
- **L3 (`--prefix-spill-dir <dir> --prefix-spill-gib 64`, Persistent NVMe):** asynchronously spills evicted KV chunks and recurrent states to NVMe and reloads them automatically after a server restart (`FORMAT_VER=2`).

### Cryptographic Safety Guarantees (Phase-3B Hardening)
- **Full Model + Shard + Settings Fingerprint (`nemochonk_prefix_fp_v2`):** Binds checkpoint shard headers & sampled weight slices, KV mode, `STATETIER` precision, `IDX_INT4`, GDP decay shift, tokenizer, decensor map/strengths, and active LoRA adapter identity into every NVMe spill header.
- **Zero stale cross-model loads:** Upgrading from `Swift-v5` to `Swift-v6` or toggling `--decensor` automatically invalidates mismatched spill files without ever corrupting KV/recurrent states.
- **Corruption & concurrency guards:** Session v4 header+payload 4-lane 64-bit checksums + `fsync` + RAII cleanup on every KV/state file, non-blocking exclusive `.lock` file acquisition (`flock` / `LockFileEx`), and rollback-safe rolling prefix-hash rewind across 256-token boundaries.

---

## 4. Sprint B Prefill, Checkpoint Ladder, Parking & Whole-Session SSD Cache (`fffc1c0`)

Sprint B cuts cold prefill latency, eliminates write-through spill overhead, makes mid-edit recovery `4.14×` faster, and isolates concurrent agents cleanly with **`0 B` extra VRAM**:

### 7 Prefill & Spill Patches (Patches `0001–0007`)
1. **WSL2 single-drain DSA prefill sync** (`0001`): Drains once per DSA layer and micro-batch instead of per scorer chunk (`40/40` aperture stress PASS across `KV_HOST × Decensor`, `0` faults).
2. **Candidate-list BF16/FP32 top-k tie resolution** (`0002`): Fixes negative-cutoff BF16 `0xFFFF` ties with mixed-sign GPU parity (`340/340`).
3. **64-row `2×32`-tile DSA scoring** (`0003`): Replaces VGPR-spilling `MAX_MT=4` kernel with two `32`-row tiles (`MEGASLOT_DSA_IDX_MT4=0`).
4. **DSA histogram A/B switch** (`0004`): `MEGASLOT_DSA_IDX_SPLIT_HIST=0` (default) beats `=1` on RX 7900 XTX at both 64K (`-68.0 ms`) and 252K (`-1,543.6 ms` / `-1.73%`).
5. **Fused decay+beta prefill projection** (`0005`): Reduces GDP-H3 prefill launch overhead.
6. **Burst `syncfs()` write-through & 8-thread parallel cold restore** (`0006`): Drops 64K cold write-through penalty from **`+1,725 ms` → `≈ 0 ms`** (`19.62 s` spill ON) and 64K cold-restart restore from **`838.0 ms` → `589.4 ms` (`-29.7%`)**.
7. **FP32 chunkwise WY parity fix** (`0007`): Fixes parity test coverage for opt-in `MEGASLOT_GDP_WY_PREFILL=1`.

> **Combined RX 7900 XTX Prefill Gains:** **64K Cold** `21.16 s` (`3,028 t/s`) → **`19.72 s` (`3,241 t/s`, `-6.8%`, DSA `-32.9%`)** · **252K Cold** `95.31 s` (`2,623 t/s`) → **`89.06 s` (`2,798 t/s`, `-6.5%`, DSA `-17.2%`)**. *(Sprint A also eliminated discarded Super-Batch KV-prefetch work for `-1.81 s` at 252K.)*

### 8K Prefill Checkpoint Ladder & Rolling Decode Policy (`Design B`)
- Tags checkpoints as `CkptKind {Prompt, Ladder, Decode}` with an **8K prefill checkpoint ladder**, root-last reverse timestamping, corrupt-block fallback, deferred `shared_ptr` write-through queue (`MEGASLOT_PREFIX_DISK_QUEUE_MIB=256`), and pinned DSA indexer gather/scatter.
- **Mid-edit recovery (`@50K / 64K`):** `19.37 s` → **`4.67 s` (`-75.9%`, `4.14×` faster, `49,152/63,810 = 77.0%` cached)**.
- **Zero mid-decode `.st` flushes:** A single rolling `Decode` checkpoint is flushed once at turn end (`0` mid-decode state stalls).

### Whole-Session SSD Cache Limit (`Design D`, `<dir>/sessions/*.sess`)
- Atomic `<dir>/sessions/<leaf>.sess` manifests with reference counts keep whole sessions coherent and restart-safe.
- `O(N log N)` oldest-first whole-session trim with `10%` headroom and an active-burst `protect_epoch_` guard halves **40,000 entries in `276 ms`** (`583 ms` incl. directory scan) vs. **`36,000 ms` (`>100×` faster)**.
- Supports unified sibling-dir LRU, dry-run preview (`GET /api/config/spill-preview?limit_gib=N`), live adjustment (`POST /api/config`), and persistence via `settings.json`.

### Multi-Agent Isolation: `ResidentMap + 4× ParkedSession` & `EffortLog`
- **`ResidentMap` (`16 KiB`) + `4× ParkedSession` (pinned DDR5 pool, `0 B` VRAM):** Saves exact FP32 recurrent state + tail rows on guest switches (disable only via `MEGASLOT_DISABLE_SESSION_PARKING=1`):
  - **64K `A → 1.3K Guest → A`:** `289.5 ms` → **`85.6 ms` (`-70.4%`, `3.38×` faster, bit-exact greedy parity)**
  - **120K `A → 1.3K Guest → A`:** `511.0 ms` → **`79.6 ms` (`-84.4%`, `6.42×` faster, O(1)!, bit-exact greedy parity)**
- **Claude Code `/v1/messages` Stability:** Strips volatile `x-anthropic-billing-header` lines cleanly, defaults `preserve_thinking=true` (opt-out with `false`), and uses a **3 GiB default state ring** (`>= 32 GiB` host RAM) + `--prefix-spill-gib` (e.g. `25 GiB`). Measured across 4 turns: **`98.96%–99.01%` cache hit rate** (`161–167 ms` TTFT vs. `6,099 ms` = **`37×` faster**).
- **`EffortLog` (`MEGASLOT_EFFORT_SWITCH_MODE`):** Supports `exact` (**default**, verified `4/4` PASS), `append` (**opt-in**, `2/4` PASS due to `none→high` thinking bias — keep opt-in pending `Core v6` re-test), and `cap` via the `X-MegaSlot-Effort` header.
- **Guest Preemption (`MEGASLOT_GUEST_PREEMPT=0` — mid-decode path disabled):** The earlier experimental mid-decode lock-bypass preemption path was removed in Sprint C audit fixes after failing parity (`0/7` main exact + `3/3` `300`-tok guest divergence under `T1`) and exposing concurrent-GPU hazards. `X-MegaSlot-Priority: high` / `X-Nefon-Priority: high` now safely jump ahead of queued Normal/Low requests via `TurnGate::Priority::High` with zero concurrent GPU access.
- **Preemptible `/api/warm`:** Wired through **`EffortLog`**, **`SessionParking`**, and **`PriorityTurnGate`** preemption — yields in **`40.5 ms`** (`HTTP 409`) when a real request arrives (down from `~20,000 ms`, **`494×` faster**).

---

## 5. Pillar #2: `.mslot` Hashed GPU-Arena Fast Console Boot & Big↔Big Session Switching

### A. `.mslot` Fast Boot (`--mslot-cache`, `nefon/include/mslot_arena_cache.hpp`)

Saves the fully initialized GPU arena once (`NMGSLOT1` v1 header, `256 B`, `16 MiB` chunked BLAKE3-256 Merkle leaves, double-buffered pinned host DMA staging) so subsequent launches skip Safetensors parsing and repacking:

| Boot Path (RX 7900 XTX, `gfx1100`) | Boot Wall Time | Speedup vs. Cold | Details |
| :--- | :---: | :---: | :--- |
| **Cold Safetensors Load** | **`44.13 s`** | `1.00×` | First-time load (writes `.mslot` cache when `--mslot-cache` is set) |
| **Warm `.mslot` (`verify=0`)** | **`5.29–6.84 s`** | **`6.46×–8.35×`** | `2.22–3.41 s` GPU restore @ `6.9–10.7 GB/s`, **`4/4` bit-exact SHA-256 parity** |
| **Warm `.mslot` + `PrefixRing 8G / Spill 16G`** | **`6.21 s`** | **`7.10×`** | Full daily-driver console configuration |

- Pass `MEGASLOT_MSLOT_VERIFY=1` for full payload BLAKE3-256 verification on load (`verify=0` performs fast header/metadata/bounds validation).
- **Honest Limitation:** `.mslot` fast boot is currently bypassed cleanly back to Safetensors whenever `--lora-slot0`, `--lora-slot1`, or `--lora-runtime` is active.

### B. Live Big↔Big Interactive Session Switching (`1× RX 7900 XTX`)

| Switch Scenario | Turn TTFT | Cache Hit | Speedup vs. Cold | Needle Recall |
| :--- | :---: | :---: | :---: | :---: |
| **`35K ↔ 35K`** | **`98.9–256.3 ms`** | **`99.9%`** | **`42×–108×` faster** | **`6/6` PASS** |
| **`71K ↔ 71K`** | **`101.3–411.7 ms`** | **`100.0%`** | **`54×–222×` faster** | **`6/6` PASS** |

In **[MegaSlot Studio (`:4482`)](MegaSlot-Studio-Chat.md)**, the same checkpoint layer delivers **`96.7%–99.6%`** cache hits across the 7-turn effort sequence (`HIGH → MAX → PERSIST → NONE → MAX → LOW → HIGH`, exact `0` think tokens on `NONE`) and **`99.0%`** cache hit on Turn 1 of a newly branched chat (`[BRANCH]`).

---

## 6. Path Beyond 256K: `4M` Native & `10M–100M` Zero-Stall Hybrid Blueprint

### A. Live Silicon Verified Foundations `[M]` (1× RX 7900 XTX, WSL2 ROCm 10.3)
- **Block 0 (`scripts/longctx_probes/probe_wsl2_pinned.cpp`):** Proved `hipHostMallocMapped` zero-copy pinned DDR5 up to **`9.50 GiB` monolithic** and **`9.844 GiB` slabbed** with full GPU kernel XOR round-trip (**`ZERO_COPY_4M_OK`**, debunking the alleged `~6.5 GiB` WSL2 cap). Unblocks slabbed zero-copy Host-KV up to `4M` in Block 6.
- **Block 2 (`nemochonk_stream_index.hpp`, `NEFON_DSA_STREAM_INDEX=1`):** Fixed **`8 MiB`** BF16 (`<= 16 MiB` FP32) score buffer for **any** `max_seq_len >= 1` (`M_Q=64`, `B_K=65,536`, decode partition-merge Top-K `P <= 64`). Permanently eliminates the **`>599K` FP32 decode overflow** in both `=1` and legacy `=0` modes. Paired with the persist-loop fix and **`-7.5f` INT4 DC-bias fix**; passed **`17/17`** GPU parity (`852.4 µs/iter` decode stress) and **`381/381`** full GPU regression — live on `:4481`.
- **Block 3A (`nemochonk_exact_union.hpp`, `NEFON_DSA_EXACT_UNION_VERIFY=1`):** Live `[M]`! Bit-exact indirect remap over deduplicated DSA Top-K (`M ∈ [2..11]`, `K ∈ [1..4096]`, `0.00 MiB` extra VRAM). Verified on `18.6K` NIAH (`106.1 tok/s`, `22.12 ms/real-step`, Prefill `2,607 tok/s`, Needle PASS).

### B. Wave-3A `LongCtx4MController` `[C]` (`687dc10`) & Remaining CPU-Verified Modules
- **`LongCtx4MController` (`W3A-3`, `nemochonk_longctx_4m_controller.hpp`, `[C]` — `217/217` CPU+ASan PASS, awaiting Opus + GPU gate):** Unified `256K → 1M → 4M` native & `Delta-Seam/.mcard` orchestration controller spanning Blocks 2–7A with `size_t`-safe byte planning against `24,516.8 MiB` VRAM & `47 GiB` WSL2 DDR5 and Defect-D6 disjoint `.mcard` `K_card` heap (`tag=1` vs `K_live` `tag=0`). All 9 opt-in flags (`NEFON_MTP_TRUNK_SEEDED_UNION`, `NEFON_DSA_WBALSA`, `NEFON_DSA_HOMOTHETIC_K`, `NEFON_DSA_LAYER_ALLOC_K`, `NEFON_DSA_RELAY`, `NEFON_DSA_RQBALSA_4M`, `NEFON_HOT_SLOTS_INDIRECT`, `NEFON_DELTA_SEAM_INJECT`, `NEFON_MCARD_ISOLATED_HEAP`) default to **`0`** (`is_legacy_256k_noop() == true`).
- **Block 4A (`nemochonk_wbalsa.hpp`, `[CPU-verified / Pending GPU Gate]`):** SymPy-proven certified upper-bound pruning core covering `W-BALSA-38`, `RQ-BALSA-28`, `Page-BALSA`, and `GVR` (`+10.09 dB` prefix SQNR via subspace `R-WHT-64⊕64`, `0` FN / `0` violations across `100K` pairs & `65K`-key sweeps).
- **P2-C (`nemochonk_session_scheduler.hpp`, `105/105 ASan+UBSan PASS`):** `HybridCowPrefixTree` (`256`/`512`-tok refcounted CoW KV/index pages decoupled from fixed `30.19 MiB` GDP-H3 checkpoints), `4–8` DDR5 hot-slots (`ROCm/hip#3887` indirect pointer table), `TOOL_WAIT_HOT` (`0 B` primary eviction), and `512`-tok chunk-preemptible `/api/warm`.

### C. Locked Roadmap Blueprint
- **`4M` Native (`Block 4B–6`):** GPU kernels for `W-BALSA-38` / `RQ-BALSA-28` + `Page-BALSA` + `GVR` over slabbed zero-copy `hipHostMallocMapped` Host-KV.
- **`10M–100M` Zero-Stall Hybrid (`Block 7A/7B`):** Windows-native `corpus.db` + `chunks.szst` + 2-Step PPR + isolated `K_card=256..512` `.mcard` / `Delta-Seam` injection — strictly **zero unload of the active `4M` chat** and **zero CPU-LLM contention** (gated on the **40-layer `Delta-Seam` KL divergence gate**). See `scripts/longctx_probes/README.md` for offline probe commands and Go/No-Go gates.
