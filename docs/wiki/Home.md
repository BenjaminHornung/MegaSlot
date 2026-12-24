<p align="center">
  <img src="../assets/megaslot_banner.svg" alt="MegaSlot — Single-Box 24 GB Hybrid-MoE AI Console Engine" width="100%">
</p>

# MegaSlot Wiki

Welcome to the **MegaSlot** documentation — the single-box, zero-Python C++20/CUDA/ROCm inference engine built to run **95B–176B hybrid MoE models at full speed on a single 24 GB GPU**, paired with the embedded **Retro SNES Studio Console Web UI (`v4.1`)**, the optional **MegaSlot Studio Chat Cockpit (`:4482`)**, `.mslot` hashed fast boot (**`6.46×–8.35×`** faster), and the 1-click **`start_megaslot.ps1`** daily launcher.

> **New here?** Start with **[Quickstart: NemoChonk-95B (24 GB / 256K)](Quickstart-NemoChonk-95B.md)** to download [`hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw`](https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw) and launch `megaslot-serve` at **200–499 tok/s**, explore the **[Retro Console Web UI (v4.1)](Retro-Console-Web-UI.md)** and **[MegaSlot Studio Chat (`:4482`)](MegaSlot-Studio-Chat.md)**, or jump into **[Build Your Own Cartridges](Build-Your-Own-Cartridges.md)** to create your own `0 MiB` MemCards and LoRA adapters.

---

## The 4-Layer Single-Box AI Console Model

MegaSlot organizes local frontier inference into four cleanly separated, zero-forgetting layers:

| Layer | Role | Storage / VRAM | Status in MegaSlot |
| :--- | :--- | :--- | :--- |
| **1. `Core`** | Frozen, high-fidelity compressed base model (`Core v6`, `Swift-NemoChonk-95B-v5-EXL3`, `Qwen4-35B-A3B`, `Qwen3.8-176B`, `Inkling-2-Mini`) + native **Half-Bit EXL3 (`1.5 / 2.5 / 3.5 bpw`)** + **`.mslot`** hashed GPU-arena fast boot (`5.29–6.84 s` warm, `4/4` SHA-256 parity) | `100%` VRAM-resident on 1× 24 GB GPU (`19.52 GiB` experts on `Core v6`; `~22.1 GiB` for 95B EXL3-v5) | **Production** |
| **2. `TurboChip`** | **100% lossless** speculative acceleration: bundled `FastMTP-v6-256 v3` / `FastMTP-v5-208` + `EVICT v3` cost planner + 2-tier `.clm` suffix memory + async workspace hunk ingest + persistent NVMe prefix-state cache (8K ladder + `ResidentMap` parking + Big↔Big switching `98.9–411.7 ms`). Opt-in **`TurboChip v3`** fused MTP kernels shipped (`=0` default after live A/B) | `100%` VRAM (`FastMTP`) + DDR5/NVMe (`.clm` & prefix cache) | **Production** (`325.6–443.9 tok/s` on `Core v6` Base `[M]`) |
| **3. `MemCard`** | Pure DDR5/NVMe version-tagged knowledge & documentation banks (`dev_docs`, `ui_tokens`, `wiki_core_50k`) + **MegaSlot Studio** `L3` Project & `L4b` Web Memories (4-tier trust matrix, 5-level taint, Stage M3 APEC compaction) | **`0 MiB` VRAM**, SSD/DDR5/SQLite WAL+FTS5 | **Active** (`8M–10M` Workstation-Safe / `100M` Hybrid Roadmap) |
| **4. `Cartridge`** | Additive **3-Slot Runtime-LoRA Stacking + 2× `OP-Diag` (`0.00 MiB` extra VRAM)**: **`--lora-slot0`** (`opsdc_bf16`, `110.76 MiB`, live `GET/POST /api/slot0`), **`--lora-slot1`** (`Phase B1 Super-Living-Core EMA`, `55.38 MiB` + 2-scale `OP-Diag`), and **`--lora-runtime`** (`c1_software` `110.75 MiB` Hot-Pool + 4-scale `OP-Diag` + **`c2a_ui_text`** `55.38 MiB` Host-Cold instant hot-swap) | `24,204.5 / 24,516.8 MiB` GDDR6 (`312.3 MiB` free incl. `480 MiB` `262K K4V2` in VRAM, `0` base experts evicted) | **Live `[M]` (`9b5a770`)** (`Wave-4A` + `--no-dsa-kv-host`) |

---

## Current Status Snapshot (`Core v6`, Commit `9b5a770`, RX 7900 XTX, WSL2 ROCm 10.3)

- **Live Silicon Verified `[M]` — Commit `9b5a770` (`Wave 4A` + `--no-dsa-kv-host` + `W4-PERSIST-2` + `Phase C-2a` + `Block 1D` + `2× OP-Diag` on `:4481`):**
  - **Gate, Residency & CLM:** **`54/54` CPU CTests PASS** + **`920/920` 2-Pass RX 7900 XTX GPU Parity Gate PASS** (`460×2`, `0` failures). `10,112 / 10,112` experts (`100%` VRAM, `0.0 GiB` DMA) + **`262K K4V2` 100% in VRAM** (`--no-dsa-kv-host`, `--vram-arena-mib 23800`, **`24,204.5 / 24,516.8 MiB`, `312.3 MiB` free**), **`CLM` Tier-1 `682,121` entries**.
  - **Opus Hebel B (`--no-dsa-kv-host`) + Block-1D LIVE:** Short DE `17.18` → **`16.41 ms/step`**, Short Math `17.40` → **`16.59 ms/step` (`190.3 tok/s`)**, Short Code `18.10` → **`16.69 ms/step`**, **`17.6K` NIAH Decode `22.82` → `19.29 ms/step` (`−3.53 ms/step` / `−15.5%`!), Prefill `3,069 tok/s`, Needle `QUARTZ-FALCON-74918` / `73.5 °C` PASS**.
  - **`W4-PERSIST-2` & `Phase C-2a` LIVE:** Tool-aware persistent verification (`kDefaultMaxToolNudges=3`) verified live with tools attached (`187.3 tok/s`, `spec_avg=2.49`, `verifier_fired=True`, `0` XML leak). Both `c1_software` (hotpool, active) and `c2a_ui_text` (host-cold, live hot-swap `0.14–0.23 s`) registered.
  - **`Page-BALSA-64` Stage-2 Silicon Probe `[M]` (`=0` opt-in):** `12/12` captured HIP-graph E2E parity PASS + real `76,186`-token mixed Code+Docs+DE run (`OBSIDIAN-COMPASS-88341` PASS, `tau_active=M/M`, `ovf=0`), showing **`100%` sequential page survival (`1191/1191`)** on heterogeneous real text → pivoting `8M` native indexing to **`QKLT` (`K2V2` + `9–16 B` VRAM token-sketch)**.
  - **Wave-4B Standalone Foundations `[C]` (`54/54` CPU+ASan PASS):** `W14-1` Fast-Apply (`43 ns/step`, `TVD=4.34e-17`), `W4-B1` `Stein-MC-DSA` + `YaRN-lnN` + `Selective β-CDER`, `W4-B2` `8M–10M` Lazy `256K`-chunk `2 MiB`-THP DDR5 pool + `C=4` staging ring + `HotKvLruTracker` (`94.5–97.6%` PCIe elimination), `W4-B3` `Ghost Looper` Hybrid Gate + `n+1` Frontier Verifier (`TVD=1.68e-16`).
  - **Hardware Probes `[M]`:** `probe_wsl2_pinned` → **`ZERO_COPY_4M_OK | 9.500 GiB mono / 9.844 GiB slab`**. Ryzen 9 7950X3D DDR5 BW = **`63.58 GB/s`**; `1.5 GiB` unpinned `2 MiB`-THP + `256 B`-pad / `B>=8` gather = **`30.3–31.8 GB/s`** (`U=5500`, `C=4 = 0.523 ms`) & **`40.4–49.4 GB/s`** (`U=2048`, `C=4 = 0.184 ms`). See **[ROADMAP.md](../../ROADMAP.md)** and **[RX 7900 XTX Benchmarks](Benchmarks-RX-7900-XTX.md)**.

---

## Overnight Engine Sync — Wave-4C/4D + Persist/Audit Fixes (`04b5ff2..46e906b`, CPU-verified `[C]` — Opus gate CLEAR, opt-in toggles off)

Pushed overnight to `fork/feat/nemochonk-engine` (0 % GPU, isolated swarm build): `04b5ff2` → `1484f3a` (Wave-4C) → `1551b52` (W4-B3 v2 / Opus Packet #8) → `a0e9547` + `c6093e7` (persistent-chat fixes) → `7b16e47` (Wave-4D) → `364b941` (Audit #1) → `ce21ae2` (Audit1b) → `3b62808` (Audit #2) → `a0afddb` (docs) → `46e906b` (Audit2b, final).

- **Wave-4C `[C]`:** native `1M/8M` addressing safety (`nemochonk_1m_safety.hpp`, 140 64-bit `size_t` promotions, `NEFON_NEMOCHONK_IDX_HOST` auto policy VRAM `≤1M` / pinned-host `>1M`, `NEFON_ALLOW_EXTRAP_CTX`), opt-in `NEFON_DSA_PER_HEAD_ALPHA` (`0`-ULP no-op when unset; regime bit in graph keys), opt-in `CoreV6AuditDumper` `CV6DUMP1` + `scripts/eval_core_v6_dump.py` 6-gate evaluator, prefix capture guard (chain-position cap, pinned-foreign effective cap, whole-chain root restamp), `nemochonk_tombstone_journal.hpp`, `NEFON_HTTP_MAX_PAYLOAD_MIB 64..512`.
- **W4-B3 v2 + persist fixes `[C]`:** `VilleEValueGate` session-level-only (decode-time streaming E-value killed), `RunningProductClamp` `M_cur <= 1.25` over blocks `{17,22,27,32}`, Fixed-Share(`1/T`); budget-notice → no-tool cue + separate `persistent_budget_notice` field, cue-echo hard-stop (48-char window), content anti-loop (raw token IDs — digit-varying periodic content not cut; Unicode letter lexical counting kept; union `≥990‰` + lexical `≥300‰` sustained 32 checks, 8 KiB tail, tool-call latch), early goal-met `[VERIFIED]/[GOAL_MET]` rule, request-entry deadline `req_start_tp`.
- **Wave-4D `[C]`:** `nemochonk_qklt_kv.hpp` (exact **`204.335 B/tok/layer` → `12.771 GiB` @ `8M×8`**; header-only, not yet wired), K3 GDP-fold HIP port (**`145 VGPR, 0/0 spills, 0 LDS, 0 v_dual`**, opt-in `NEFON_GDP_VGPR_FOLD=0`), `megaslot-clm-pack` NFPCK v2 (hardened; server reader open), `NEFON_FAST_APPLY_DRAFT=0`, `nemochonk_tombstone_http.hpp` (routes not yet wired).
- **Audit2b `[C]` (`46e906b`, final):** loop-guard digit normalisation reverted (raw token IDs; digit-varying periodic content not cut); state-ring restamp split (KV whole-chain root-newest, state checkpoints new-blocks ascending); tombstone journal/bridge geometric reserve (32k edits ~103 ms), `request_id` fingerprint → `409` + 128-B cap, idempotency cap handling; QKLT overflow counter N/A in auto mode; parity tolerance norm `||a-b||/||b|| < 1e-5` AND max-abs ≤ `1e-5` (B1–B4 bit-exact unchanged).
- **Status `[C]` (`46e906b` final):** CPU-safe ctest **61/62 PASS** (sole fail `no_fork_or_shell` pre-existing, `main_serve.cpp:93`). Final CPU counts: `test_sprint_c_ux_and_config` **544/0** · `test_longctx_1m_cpu` **539/0** · `test_tombstone_journal_cpu` **54,546/0** · `test_tombstone_http_cpu` **5,724/0** · `test_qklt_kv_cpu` **89,972/0** · `test_nemochonk_cpu` **291/0** · `test_ghost_looper_gate_cpu` **347,987/0** · `test_gdp_vgpr_fold_cpu` **51/0** · CLM pack self-test OK + py **16/16**. Opus 5.6 High final: Window #1 + Window #2 (A1–A5) all **APPROVE**; Audit1b loop-guard blocker reverted + parity tolerance fixed in `46e906b` → **GPU gate CLEAR** with `NEFON_GDP_VGPR_FOLD`, `NEFON_FAST_APPLY_DRAFT`, `NEFON_TOMBSTONE_JOURNAL` off — no further audit round needed. **GPU tests compiled only, NOT RUN** (morning execution checklist: [Benchmarks §6](Benchmarks-RX-7900-XTX.md)).
- **HF companions (CPU-verified, launchers NOT executed):** `slot1_b2_living_core_verified/` (Phase B2 Living-Core, Slot 1, r=64 α=32, 255 steps, heldout_loss `0.491648`/ppl `1.635`, port `4483`) + `slot2_c3_terminal_code_specialist/` (Phase C-3 Terminal & Coding, Slot 2, r=64 α=24, 316 steps, avg_loss `0.5947`, curated Kimi-K3 2,628 + Qwen4-Max 22, unmerged, port `4484`). C-4 Science not trained (no clean verified source).

Full log: [`docs/engine_overnight_log_2026_12_23.md`](../engine_overnight_log_2026_12_23.md) · Engine detail: [Architecture §5D](Architecture.md) · Tests & GPU-GO checklist: [Benchmarks §6](Benchmarks-RX-7900-XTX.md)

---

## Current Status Snapshot — Wave-5 (`d531123`, 2026-12-24) `[M]` on `:4481` (RX 7900 XTX `gfx1100`, ROCm 10.3)

- **GPU Parity Gate:** **`944/944` PASS** (`460/460` VEC4=1 RELU2=1 QKV2=1 + `460/460` VEC4=0 RELU2=0 + `24/24` `K3` `NEFON_GDP_VGPR_FOLD=1` bit-exact `0/0` B1–B4, C1–C3 vs H3 `rel_l2 <= 2.16e-7`) · **CPU CTests:** **`61/61` (100%) PASS** (`test_nemochonk_cpu` `396/396`, `test_sprint_c_ux_and_config` `544/544`).
- **Native `1M` (`max_ctx=1,048,576`) LIVE:** `10,112/10,112` experts (`100.0%` trunk `9,856/9,856` + `100.0%` `FastMTP v7b` `256/256`) in VRAM, `kv_host=ON` (`WHT K4V2` pinned host RAM), `idx_int4=ON` (`648 MiB` VRAM), **`24,158.7 / 24,516.8 MiB`** (`358.1 MiB` free at boot, `277.7 MiB` free at `131,351` tokens), `Slot 0` + `Slot 1 B1` + `Slot 2` (`c1_software`, `c3_terminal_code_specialist`, `c2a_ui_text`) + `OP-Diag` + `Decensor`.
- **Native `1M` `131,351`-Tok Mixed Code+Docs+DE NIAH:** **`100%` exact PASS** (`VERIDIAN-COMPASS-91427` / `84.2 °C`), **`1,683.2 tok/s`** prefill (eager w/ audit dump), **`76.75 tok/s`** eager decode (`spec_avg=2.78`). Graphed live smoke: `EN_MATH` `145.1 tok/s`, `DE_PERSIST_V3` `110.4 tok/s`.
- **Independent Live Suite (`d531123`, `Modell` team):** NVMe-KB Tool-Agent **`17/24` (`70.8%`)**, `58` tool calls / `0` errors · Best-of-8 Stop-on-First-Pass **`84.1%` wall-time saved** (`6.29×` faster, `7` streams cleanly cancelled) · `0/2` loops even at `low_top_p=0.5`.
- **`W5-LoopFix` (`638e2d3`) + Opus P1/P2 (`d531123`):** `tool_choice="none"` keeps `[AVAILABLE_TOOLS]` in prompt prefix (`95.88%` OpenAI `full_hit`, `4,069 ms → 221.8 ms`, `0` tool calls, `0` leaks, `[ARGS]` post-think stop, `-1e30f` hard-ban after penalties on GPU+CPU); `ToolCallFloodGuard` (`3`/`16`/`1` non-parallel + malformed-JSON resync + incomplete-tail drop across stream/non-stream/Anthropic); universal `NEFON_CONTENT_LOOP_GUARD=1` (window `2048`, period `<=512`, Heading-Ordinal `#### 14..133`, Opus P1 disjoint-output prompt-echo guard, CLM skip strictly on loop/flood).
- **`W5-PersistV3` (`d531123`):** `NEFON_PERSIST_V3=0` default, `NEFON_PERSIST_EXIT_LAMBDA=0.0` shadow-only, `persistent_tool_nudges=0`, `PersistV3ThinkExitTracker`, all `10` `timings` fields live, `4` pre-allocated checkpoint slots (`SessionParkingPolicy::kMaxParkedSlots=4`).
- **Real `679 MB` Core-v6 `CV6DUMP1` 6-Gate Silicon Findings:** Gate 1: L5/L6/L7 `0-Plateau` (`79.7%`/`41.4%`/`69.1%`); Gate 2: `WHT K4V2` (`KL 0.0115–0.0259`) beats `QKLT-K32` (`0.0812–0.4425`) `8/8` (`NO_GO_KEEP_K4V2`); Gate 3: `R-QKLT` `14B ×16` `93.4–99.6%` mean recall (`Worst-Q 27.8–149.3×`); Gate 4: `39/128` sharp heads calibrated (`α_h ∈ [1.000, 2.001]`); Gate 6: `231,280` real MoE windows confirm `90.7–96.7%` cold `m_e<=3` at `M=4..8` (`U(4)=28.19, U(7)=41.83, U(8)=45.83`).
- **Empirical Spike Kill Additions (`2026-12-24`):** Narmer Tier-1 Well-Merging (`KILL 8/8` on real Core-v6 `CV6DUMP1`: `16–33×` worse KL at 4×, needle absorbed in 7/8 layers); Periscope `arXiv:2610.04047` (`KILL`: `13.4 min` @ `1M` vs ~`10 min` native, `1.5–2.9 h` @ `8M`).

---

## Current Status Snapshot — Wave-6 / Wave-7 (`d2a2da4`, 2026-12-24) `[M]` & `[C]` on `:4481` (RX 7900 XTX `gfx1100`, ROCm 10.3)

- **Gates `[M]`:** **`479/479` RX 7900 XTX GPU parity PASS** (incl. `W6-1` dynamic pos top-K & `W7-1` `EDEN-unbiased` bit-exact pack + `<1e-4` attention parity across `M=1/4/16`, dense/sparse/Split-KV) + **`76/76` (`100%`) CPU CTests PASS**.
- **Live `NEFON_KV_EDEN_UNBIASED=1` (`W7-1`) Real-Silicon A/B (`41,689`-tok Mixed NIAH `COBALT-ANCHOR-73915 / 67.8 C`) `[M]`:** **`0.0 MiB`** extra VRAM (`24,158.8 / 24,516.8 MiB`, `358.0 MiB` free), **`100%`** exact NIAH recall, `41.7K` Decode **`134.5 → 164.5 tok/s` (`+22.3%` faster)**, Short Math **`150.2 → 300.0 tok/s`**, and real `679 MB` `Core v6` `CV6DUMP1` 8-layer audit: **`KL -34.0%` (`0.0238 → 0.0157`)**, **`Out-L2 -32.0%` (`0.1718 → 0.1169`)**.
- **Live Loop & Parser Fixes (`W5B` + `W5C` + `W5D`) `[M]`:** `Base native low` (`50` DE+EN tasks, independent `Modell` suite): **`54% → 74.0%` (`+20 pp`)**, **`coding_patch 100% (10/10)`**, **`1.75×`** faster than `high`; `Base native high`: **`54% → 66.0%` (`+12 pp`)**. Universal `[THINK]` Loop Shield: short exact `<60` tok (`48` tok trigger), digit-cycles `"818181..."` (`30–54` tok), medium `P<=128` (`4×`), sliding `16`-gram `>=5×` (paraphrased loops), multi-slot inline ordinals (`107 Element 107...`), and `[TOOL_CALLS]` implicit `[/THINK]` transition across stream/non-stream/FloodGuard.
- **Live Ops & CLM Tier-2 (`W6-2`, `W7-5`, `W7-6`, `W7-2`) `[M]`:** `--clm-cold-path workspaces_dev_ai_cai_cold.clm` LIVE (`tier2 = 4,741,854` NFPCK-v2 records from `32,675` clean files in `E:\DEV`+`E:\AI`+`C:\AI`, `0` secrets, `--verify 39,548 OK, 0 FAILED`); native `INT8` LoRA loader (`nemochonk_lora_int8_v1`, `int8_per_rank` & `sensitivity_sliced_int8`); `ThinkBrake` live in `timings`; upstream ops endpoints (`/v1/tokenize`, `/api/queue`, `/api/logs`).
- **Core-v7 & `8M` Verified Building Blocks (`[C]` in `d2a2da4`):**
  - `W7-7` ROCm 10.3 `gfx1100` `K1s_int8` (`sudot4` `40` VGPR, `wmma_iu8` `62` VGPR) + 1-Dispatch `6/5/4 lm_head` (`32` VGPR), all `0/0` spills, `16` waves/SIMD, `DLC=1` MALL bypass (**`-214 MiB` VRAM unlock**).
  - `W7-8` `SpecFork-GDP` (`0 MiB` extra VRAM, `1.42M` ASan assertions, `+12.15%` hard-fork gain, `TVD=0.0027`).
  - `W7-9` Unified `1M→8M` Runtime Pipeline (`547.19 MiB <= 600 MiB` VRAM, `12.25 GiB` DDR5, `73.2%` PCIe dedup, `93.4%` Hot-KV hit rate).
  - `W7-10` `Superblock-4096` MoE sorter (`70.45% → 93.57%` WMMA in `0.249 ms`) + `DIG-MTP -72 MiB` + `WorkstationPreflightDoctor`.

---

## Current Status Snapshot — Wave-7E / 7F / 7G (`daa3574..a2cffbf`, 2026-12-24) `[C]` & `[M]`

Verified, committed & pushed across **`daa3574` (Wave-7E)** and **`a2cffbf` (Wave-7F+7G)** (`0 %` GPU test gate; GPU parity binaries compiled offline, pending live GPU run):

- **CPU Test Gate `[C]`:** **`79 / 79` CPU CTests PASS (`100 %`, `17.73 s`, `0 %` GPU)** + `megaslot-serve` & `test_v7_rdna3_gpu_parity` (`191K`, `4` kernels) clean offline compile.
- **Core-v7 `-286 MiB` VRAM Unlock Complete (Offline / Real-Weight Audited `[C]`/`[M]`):**
  - `W7-11` `NEFON_MTP_DIG_WINDOW=2048` `[C]`: **`-71.86 MiB`** VRAM at Native `1M` (`idx_int4` `648.00 → 576.14 MiB`, `795/795` CPU checks).
  - `W7-16`+`W7-17` `NEFON_LORA_INT8_DEVICE` `[C]`: Zero-expand `Int8Payload` + `RuntimeLoRAManager` `K1s_int8` device staging (**`-165.9 MiB`** VRAM vs BF16 3-slot `r=192`).
  - `W7-18` Tiered `6/5/4` `lm_head` `[C]`/`[M]`: Real Core-v6 `output.trellis` (`324.00 MiB`, `mul1=0x83dcd12d`) audited on CPU → **`-53.44 MiB`** net VRAM, `511,006/511,006` ASan checks, `0`-bit error vs kernel, `mul1` tail-biting ring `28.32 / 24.26 / 19.42 dB`.
- **Paket #7 (External Gemini, `Packet7Proofs.lean` `0 sorry`, `verify_packet7_math.py` `100 % PASS`) Landed in Wave-7G (`a2cffbf`) `[C]`:**
  - `W7-21` **`NEFON_MTP_ADAPTIVE_K=0`**: Unbiased dual-EMA geometric MLE `K*(α)` (`γ=0.7325`) wired into `run_generation` — analytical `[E]` `+35.97 %` DE (`α=0.468 → K*=1`) & `+14.41 %` Code (`α=0.655 → K*=3`), `100 %` lossless.
  - `W7-22`: `SplitOrvqCertPruner` upgraded to **`B*=4 {3,9,28,88}`** (`κ: 17.52 → 3.24`, `5.41×`) + Feasible-16-Pattern (`10,000/10,000 <= naive`, `0` FN) + `CausalContentBucketScreener` (`M_c=sqrt(L)`, `0` future leakage, `0` FN, `9.1× @ 1M`, `22.4× @ 4M`).
  - `W7-23`: **`fused_dlc_gemv_lora_w32`** ported to `nemochonk_v7_rdna3_kernels.cu` — real ROCm `gfx1100` ISA: **`VGPR=17, SGPR=26, 0/0 spills, 0 B LDS, 0 VOPD, 2× global_load_b128 ... slc dlc`** (`-96.38 MiB/wave` MALL thrashing eliminated).
  - **Explicit Paket #7 Kills:** unconditional `SpecFork (1+(3,3))` (beaten by adaptive chains under real `U(M)`), `had_k=16` on heavy tails (`+5.2..6.7 %` MSE → keep `H_in=128` on `w2`), naive spherical `E_8-3.5b` on sharp heads (`2.02×` MSE vs `K4-LM`).
- **Ops & Tooling (`daa3574` / `a2cffbf`):** `W7-14` `--preflight-doctor` (live WSL2 JSON verified `[M]`), `W7-15` `NEFON_INFGRAM_DRAFTER=0` + `POST /api/infgram/ingest` `[C]`, `W7-20` `Superblock-4096` (`91.27 %` Core v6 / `87.32 %` Core v7 `E=512`, `-58.35 %` padded FLOPs) `[C]`, `W7-19` `B=4/8` (`PriorityTurnGate` single-stream) & `effort=max<high` (`0` engine bug) audit findings `[C]`.

---

## Documentation Index

### Getting Started
- **[Quickstart: NemoChonk-95B (24 GB / 256K)](Quickstart-NemoChonk-95B.md)** — Build, download, serve `Swift-NemoChonk-95B-v5-EXL3` (100% VRAM) or official `MXFP4` Base, OpenAI & Anthropic / Claude Code setup.
- **[Retro Console Web UI (SNES Studio v4.1)](Retro-Console-Web-UI.md)** — Hardware deck with 5 navigation entries (incl. `STUDIO CHAT` `:4482` live link), `slot0` bar, stepped pixel micro-animations (`prefers-reduced-motion`), `1440p AUTO` scaling, `GPU SILICON LIVE` telemetry + Windows/WSL2 bridge, `PREFIX_BUST` X-Ray, `[✂ ABORT]`/`[⚡ FORCE </THINK>]`, `/api/ui-snapshot` + 4-viewer `10 Hz` SSE (`cached_stats()` zero-blocking), live `POST /api/config`, Daily Savings Ledger, and `/v1/living-core/*`.
- **[MegaSlot Studio Chat (`studio/`, `:4482`)](MegaSlot-Studio-Chat.md)** — Optional 100%-offline local pixel chat cockpit (toggleable via `-NoStudio` / `--no-mcp` / `--no-compaction`): SQLite WAL/FTS5, vendored rich-text + ` ```chart ` SVG, zero-cache-break effort (`96.7%–99.6%` hit, `0` think on `NONE`), armed `[REWIND]` & `[BRANCH]` (`99.0%` hit), 4-tier trust matrix + 5-level taint, DuckDuckGo/TinyFish MCP + SSRF proxy, and Stage M3 APEC compaction (`97.50%` T4 gate).
- **[Build Your Own Cartridges (Generic Cookbook)](Build-Your-Own-Cartridges.md)** — Build your own `0 MiB` MemCards, `Slot 1` Living Core `Δ_t` adapters (via `living_core_triage.py`), and `Slot 2` Domain Cartridges from your own docs, own agent sessions, or public MIT/Apache-2.0 datasets.
- **[CLI & Environment Flags Reference](CLI-and-Environment-Flags.md)** — Complete `megaslot-serve` flags (incl. `--mslot-cache`, `--lora-slot0`, `--lora-slot1`, `--opdiag-slot0/1/2`, `--no-web-ui`, `--studio-url`), HTTP endpoints (incl. `GET/POST /api/slot0`, `/api/stats.opdiag`, `/api/deltaseam/inject|status`, `/api/mcard/attach|detach`), `start_megaslot.ps1` / `megaslot_clm_sync.py`, and `MEGASLOT_*` / `NEFON_*` environment variables (incl. Blocks 1–7A, P2-A/B/C, Wave-3A/3B).
- **[Troubleshooting (ROCm, HIP, WSL2 & 24 GB VRAM)](Troubleshooting-ROCm-WSL2.md)** — Solving common ROCm/WSL2, device-index, host-RAM, and 256K arena issues.

### Deep Dives
- **[Architecture Overview](Architecture.md)** — Static GPU Arena, `.mslot` arena fast-boot, EXL3-v5 multi-BPW + **Half-Bit EXL3 (`1.5/2.5/3.5 bpw`)**, 3-Slot Runtime-LoRA stacking (`128 MiB` hot-pool), `992..995` + Token-34 masks, `cached_stats()`, Per-Layer Dead-Neuron Narrowing, Lingotrim `147K`, `GDP-H3` + `NoPE-DSA`, Double-Buffered `SafetensorsLoader`, and `LiveSessionMonitor`/`LivingCoreApi`.
- **[TurboChip Speculative Decoding & `.clm` Memory](TurboChip-Speculative-Decoding.md)** — Cold vs. Warm TurboChip, `FastMTP-v5-208`, `EVICT` adaptive planner, opt-in **`TurboChip v3`** fused kernels + `[mtp-prof]`, workspace `.clm` hunk ingest (`427.6 t/s`), live `POST /api/config` tier switching, and `--lora-pinned`.
- **[256K Long Context & Persistent NVMe Prefix Cache](Long-Context-256K-and-Prefix-Cache.md)** — Phase-4A host-mapped KV, WHT-128 INT4 indexer, **`.mslot` fast boot (`6.46×–8.35×`)**, **Big↔Big session switching (`35K↔35K` `42×–108×`, `71K↔71K` `54×–222×`)**, Sprint B 7 prefill/spill patches, 8K checkpoint ladder (`4.14×` mid-edit recovery), whole-session SSD limit, `ResidentMap + 4× ParkedSession`, and `/api/warm` `EffortLog` + `PriorityTurnGate`.

### Verification & Performance
- **[RX 7900 XTX & Single-GPU Benchmarks](Benchmarks-RX-7900-XTX.md)** — Complete Pillars #1–#4, Sprint A/B/C, `.mslot` boot, Big↔Big switching, `TurboChip v3` A/B, Studio zero-cache-break effort/branch/T4 gates, full **6-suite Test Matrix (`0` failures)**, paired Base `MXFP4` vs. `Swift-v5-EXL3` matrices, Needle gates (`37/37`), Tool-Calling (`60/60`), and Post-`Core v6` roadmap.
