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
| **3. `MemCard`** | Pure DDR5/NVMe version-tagged knowledge & documentation banks (`dev_docs`, `ui_tokens`, `wiki_core_50k`) + **MegaSlot Studio** `L3` Project & `L4b` Web Memories (4-tier trust matrix, 5-level taint, Stage M3 APEC compaction) | **`0 MiB` VRAM**, SSD/DDR5/SQLite WAL+FTS5 | **Active** (`10M–100M` Hybrid Roadmap) |
| **4. `Cartridge`** | Additive **3-Slot Runtime-LoRA Stacking**: **`--lora-slot0`** (`110.76 MiB`, live `GET/POST /api/slot0`), **`--lora-slot1`** (`Phase B1`, `r=32`, `55.38 MiB` EMA BF16, SSL-orthogonal), and **`--lora-runtime` / `--lora-pinned`** (`code_debug` `27.69 MiB` in `128 MiB` VRAM hot-pool, `0 µs` swap) | `23.70 / 24.52 GiB` total VRAM w/ 3 active slots (`0` base experts evicted) | **Live `[M]`** (P2-B fused; Block-1C & `OP-Diag` `[C]` in review) |

---

## Current Status Snapshot (`Core v6`, RX 7900 XTX, WSL2 ROCm 10.3)

- **Live Silicon Verified `[M]` (`Core v6` + `FastMTP-v6-256 v3` + Wave 2 + `Phase B1 Slot 1`):**
  - **Base (`Slot 0 a0=0.0`, `evict=OFF`, `10,112 / 10,112` experts `100%` VRAM in `19.52 GiB`, `0` misses / `0.0 GiB` DMA):** Code **`325.6 tok/s`** (`avg_acc=3.52`), DE **`199.8 tok/s`** (`10.86 ms/step`), Math **`443.9 tok/s`** (`avg_acc=5.25` warm CLM).
  - **Co-active 3-Slot LoRA (`P2-B` fused + `EVICT v3=ON` + `Block 3A Exact Union Verify=ON`, `23.70 / 24.52 GiB` VRAM, `100.0%` residency):** `18.6K` NIAH (`in=18,639`): **`106.1 tok/s`** (`22.12 ms/real-step`, `spec_avg=1.47`, Prefill `2,607 tok/s`, Needle PASS; `Slot 0` alone `20.01 ms/real-step` vs pre-Wave-2 `22.9–25.7 ms/step`). Short (`temp=0.0`, `effort=low`, `Slot 0 + Slot 1`): Math **`149.6 tok/s`** (`19.64 ms/real-step`), Code **`126.3 tok/s`** (`18.43 ms/real-step`), DE **`91.0 tok/s`** (`15.44 ms/real-step`); `Slot 0` alone Code `14.95 ms/real-step` vs pre-Wave-2 `18.36 ms/step`.
  - **Runtime & Blocks 0–2:** `/api/warm` (`P1-1`) **`0.08 s`**; Persistent mode (`seq=8` + `seq=27` fixes): **`0` leak**; Block 0 `9.50 GiB` monolithic / `9.844 GiB` slabbed zero-copy DDR5 (`ZERO_COPY_4M_OK`); Blocks 1–2 `17/17` StreamIndex (`8 MiB` fixed, `852.4 µs/iter`), `57/57` LoRA, **`381/381`** full GPU regression PASS.
- **Wave-3A `[C]` (Commit `687dc10`, `46/46` CPU suites PASS — awaiting Opus + GPU gate, NOT live yet):**
  - **Block-1C (`NEFON_LORA_QKV_2STAGE=1`):** 2-stage horizontal `{wq,wk,wv}` + vertical 3-slot LoRA (`192` CTAs Stage 1, `72–128` CTAs Stage 2 @ `BT=64`, `16 waves/SIMD`, `0` spills, `912 → 144` launches/step); replaces `NEFON_LORA_SINGLE_PASS=0` opt-in after silicon A/B (`33.06 ms/step`).
  - **`OP-Diag` EXL3 Scale-Shadow (`--opdiag-slot0/1/2`):** 2-scale (`Phase B1`, `56` tensors) and 4-scale (`Phase C-1`, `112` tensors) `exl3_gains_delta.safetensors` with immutable Host-RAM base shadow (`28.88 MiB` Host RAM, `0.00 MiB` VRAM, `0.00 ms/step`, `0` ULP swap-drift, `/api/stats.opdiag`).
  - **`LongCtx4MController` (`W3A-3`):** Unified `256K → 1M → 4M` native & `Delta-Seam/.mcard` orchestration controller (opt-in flags default `0`, `217/217` CPU+ASan PASS).
  - **`PERSIST` Tool-Round & Raw Tool-XML Guard (`W3A-5`):** `kDefaultMaxToolNudges=0` on active tool rounds + `tool_xml_in_think` immediate disarm.
- **Locked Roadmap:** **`4M` Native** (`Block 4B–6`) + **`10M–100M` Zero-Stall Hybrid** (`Block 7A/7B`: Windows-native `corpus.db` + `chunks.szst` + 2-Step PPR + isolated `.mcard` / `Delta-Seam` injection). See **[ROADMAP.md](../../ROADMAP.md)** and **[RX 7900 XTX Benchmarks](Benchmarks-RX-7900-XTX.md)**.

---

## Documentation Index

### Getting Started
- **[Quickstart: NemoChonk-95B (24 GB / 256K)](Quickstart-NemoChonk-95B.md)** — Build, download, serve `Swift-NemoChonk-95B-v5-EXL3` (100% VRAM) or official `MXFP4` Base, OpenAI & Anthropic / Claude Code setup.
- **[Retro Console Web UI (SNES Studio v4.1)](Retro-Console-Web-UI.md)** — Hardware deck with 5 navigation entries (incl. `STUDIO CHAT` `:4482` live link), `slot0` bar, stepped pixel micro-animations (`prefers-reduced-motion`), `1440p AUTO` scaling, `GPU SILICON LIVE` telemetry + Windows/WSL2 bridge, `PREFIX_BUST` X-Ray, `[✂ ABORT]`/`[⚡ FORCE </THINK>]`, `/api/ui-snapshot` + 4-viewer `10 Hz` SSE (`cached_stats()` zero-blocking), live `POST /api/config`, Daily Savings Ledger, and `/v1/living-core/*`.
- **[MegaSlot Studio Chat (`studio/`, `:4482`)](MegaSlot-Studio-Chat.md)** — Optional 100%-offline local pixel chat cockpit (toggleable via `-NoStudio` / `--no-mcp` / `--no-compaction`): SQLite WAL/FTS5, vendored rich-text + ` ```chart ` SVG, zero-cache-break effort (`96.7%–99.6%` hit, `0` think on `NONE`), armed `[REWIND]` & `[BRANCH]` (`99.0%` hit), 4-tier trust matrix + 5-level taint, DuckDuckGo/TinyFish MCP + SSRF proxy, and Stage M3 APEC compaction (`97.50%` T4 gate).
- **[Build Your Own Cartridges (Generic Cookbook)](Build-Your-Own-Cartridges.md)** — Build your own `0 MiB` MemCards, `Slot 1` Living Core `Δ_t` adapters (via `living_core_triage.py`), and `Slot 2` Domain Cartridges from your own docs, own agent sessions, or public MIT/Apache-2.0 datasets.
- **[CLI & Environment Flags Reference](CLI-and-Environment-Flags.md)** — Complete `megaslot-serve` flags (incl. `--mslot-cache`, `--lora-slot0`, `--lora-slot1`, `--opdiag-slot0/1/2` `[C]`, `--no-web-ui`, `--studio-url`), HTTP endpoints (incl. `GET/POST /api/slot0`, `/api/stats.opdiag` `[C]`), `start_megaslot.ps1` / `megaslot_clm_sync.py`, and `MEGASLOT_*` / `NEFON_*` environment variables (incl. Blocks 1–7A, P2-A/B/C, Wave-3A).
- **[Troubleshooting (ROCm, HIP, WSL2 & 24 GB VRAM)](Troubleshooting-ROCm-WSL2.md)** — Solving common ROCm/WSL2, device-index, host-RAM, and 256K arena issues.

### Deep Dives
- **[Architecture Overview](Architecture.md)** — Static GPU Arena, `.mslot` arena fast-boot, EXL3-v5 multi-BPW + **Half-Bit EXL3 (`1.5/2.5/3.5 bpw`)**, 3-Slot Runtime-LoRA stacking (`128 MiB` hot-pool), `992..995` + Token-34 masks, `cached_stats()`, Per-Layer Dead-Neuron Narrowing, Lingotrim `147K`, `GDP-H3` + `NoPE-DSA`, Double-Buffered `SafetensorsLoader`, and `LiveSessionMonitor`/`LivingCoreApi`.
- **[TurboChip Speculative Decoding & `.clm` Memory](TurboChip-Speculative-Decoding.md)** — Cold vs. Warm TurboChip, `FastMTP-v5-208`, `EVICT` adaptive planner, opt-in **`TurboChip v3`** fused kernels + `[mtp-prof]`, workspace `.clm` hunk ingest (`427.6 t/s`), live `POST /api/config` tier switching, and `--lora-pinned`.
- **[256K Long Context & Persistent NVMe Prefix Cache](Long-Context-256K-and-Prefix-Cache.md)** — Phase-4A host-mapped KV, WHT-128 INT4 indexer, **`.mslot` fast boot (`6.46×–8.35×`)**, **Big↔Big session switching (`35K↔35K` `42×–108×`, `71K↔71K` `54×–222×`)**, Sprint B 7 prefill/spill patches, 8K checkpoint ladder (`4.14×` mid-edit recovery), whole-session SSD limit, `ResidentMap + 4× ParkedSession`, and `/api/warm` `EffortLog` + `PriorityTurnGate`.

### Verification & Performance
- **[RX 7900 XTX & Single-GPU Benchmarks](Benchmarks-RX-7900-XTX.md)** — Complete Pillars #1–#4, Sprint A/B/C, `.mslot` boot, Big↔Big switching, `TurboChip v3` A/B, Studio zero-cache-break effort/branch/T4 gates, full **6-suite Test Matrix (`0` failures)**, paired Base `MXFP4` vs. `Swift-v5-EXL3` matrices, Needle gates (`37/37`), Tool-Calling (`60/60`), and Post-`Core v6` roadmap.
