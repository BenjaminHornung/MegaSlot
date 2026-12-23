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
| **4. `Cartridge`** | Additive **3-Slot Runtime-LoRA Stacking + 2× `OP-Diag` (`0.00 MiB` extra VRAM)**: **`--lora-slot0`** (`opsdc_bf16`, `110.76 MiB`, live `GET/POST /api/slot0`), **`--lora-slot1`** (`Phase B1 Super-Living-Core EMA`, `55.38 MiB` + 2-scale `OP-Diag`), and **`--lora-runtime` / `--lora-pinned`** (`Phase C-1 Software Full`, `110.75 MiB` Hot-Pool, `0 µs` swap, `32/32 = 100%` Held-Out + 4-scale `OP-Diag` `112/112` tensors) | `23,704.5 / 24,516.8 MiB` GDDR6 (`812.3 MiB` free, `0` base experts evicted) | **Live `[M]` (`8b8ab59`)** (Block-1D `VEC4` + fused `ClampedReLU2`) |

---

## Current Status Snapshot (`Core v6`, Commit `8b8ab59`, RX 7900 XTX, WSL2 ROCm 10.3)

- **Live Silicon Verified `[M]` — Commit `8b8ab59` (`Wave 3B` / `Block 1D` + `Phase B1` + `Phase C-1 Software Full` + `2× OP-Diag` + `Block-7A` HTTP on `:4481`):**
  - **Gate, Residency & CLM:** **`50/50` CPU CTests PASS** + **`436/436` 2-Pass RX 7900 XTX GPU Parity Gate PASS** (both `=1` & `=0`). `10,112 / 10,112` experts (`100%` VRAM, `0.0 GiB` DMA), **`23,704.5 / 24,516.8 MiB` GDDR6** (`812.3 MiB` free), **`CLM` Tier-1 `683,174` entries** (`scope_id=0`, balanced across `E:\DEV`, `E:\AI`, `C:\AI` + live chat).
  - **Block-1D LoRA Speed LIVE:** `NEFON_LORA_VEC4=1`, `NEFON_LORA_FUSED_CLAMPED_RELU2=1` — 24 `gfx1100` Wave32 kernels (`0/0` spills, `16 waves/SIMD`), **`−32` kernels & `−32` FP32 RMWs/step**.
  - **All 3 LoRA Slots + 2× `OP-Diag` LIVE (`0.00 MiB` extra VRAM):** `Slot 0` (`opsdc_bf16`, `110.76 MiB`), `Slot 1` (`Phase B1 EMA`, `55.38 MiB` + 2-scale `OP-Diag`), `Slot 2` (`Phase C-1 Software Full`, `110.75 MiB` Hot-Pool, `0 µs` swap, `32/32 = 100%` Held-Out + 4-scale `OP-Diag` `112/112` tensors `suh1/svh1/suh2/svh2`).
  - **Live Throughput (all 3 slots + 2× `OP-Diag` active, `temp=0.0`):** Step latency `19.1–20.6` → **`17.18–18.10 ms/step`** (`−2.0 to −3.4 ms/step`; cold A/B `15.78–17.52 ms/step`) · Short Code `161.5` → **`187.0 tok/s`** (`+15.8%`, `18.10 ms/step`, `spec_avg=2.24`) · Short Math `172.7` → **`182.0 tok/s`** (`+5.4%`, `17.40 ms/step`, `spec_avg=2.10`) · Short DE **`17.18 ms/step`** (`110.8–166.1 tok/s` cold, up to **`372.3 tok/s`** warm CLM) · Persist (`23 * 21`) **`159.8 tok/s`** (exact `483`, `0` leak) · `16.6K` NIAH Prefill **`3,054.8 tok/s` (`+15.8%`)**, Decode `22.82 ms/step`, Needle `ZX-4918-DELTA` / `73.5 °C` PASS. *(Prior `d350d34` Studio DE Turns `111.6–131.7 tok/s` @ `99.2%` prefix hit; unloaded Base ref `[M]`: Code `325.6`, DE `199.8`, Math `443.9 tok/s` warm CLM.)*
  - **Block-7A HTTP Live + GPU-Verified Opt-In (`=0` default, `436/436` 2-pass PASS):** 4 live Block-7A HTTP endpoints (`/api/deltaseam/inject|status`, `/api/mcard/attach|detach`), plus opt-in `Page-BALSA-64` (`130.00 MiB @ 4M`, **`93.75%` pruned**, `0-FN`), `Block-WY GDP-H3` (`−150.9 MiB @ K=6` / `−271.7 MiB @ K=10`), and `Selective Slow-Head CDER` (+ `L6510` fix). `NEFON_MOE_SHEXP_PARALLEL_DAG=0` stays off pending a ROCm 7.2 scratch fix.
  - **Hardware Probes `[M]`:** `probe_wsl2_pinned` → **`ZERO_COPY_4M_OK | monolithic 9.500 GiB | slabbed 9.844 GiB`** (`8.50 GiB` 4M `K4V2` + `864 MiB` `tok_embeddings` PASS). Ryzen 9 7950X3D DDR5 BW = **`63.58 GB/s`** (16T phys), `4,608 B` page-gather `44.3–50.1 GB/s`, `H_idx=4, M=1 @ 4M` AVX-512 VNNI = **`0.521–1.846 ms` cold (`0.269–1.244 ms` warm)** @ `S=0.5–2%` (`M=7` verify → **PCIe 4.0 GPU `5–16×` faster**).
- **Workstation-Safe `8M–10M` Target & Wave-4 Consensus Plan:** Target updated to **`8M` lossless `K4V2`** (`22.8 GiB` max DDR5, `+24.2 GiB` OS/Chrome/IDE headroom, `72.3 MiB` Design-A 3-Tier Louver VRAM) / **`10M` `K3V2+HH-V4`** (`~21.1 GiB` max DDR5) with **Lazy `256K`-Chunk DDR5 Allocation** (`~0 GiB` DDR5 on short chats `≤256K`). 4-model consensus Wave-4 plan: `Direct-Epilogue W1 + Dual-Epilogue A2`, `K4V2` VRAM Hot-Tier / `Wave-Union DSA`, `WMMA-16` Dense Tile + `Zipf-Grouped MoE`, `Lazy Deferred LDS Left-Fold M<=32`, `W14-1 Fast-Apply + Unified k*`, and `Louver-GESR` + `0B Global / 4B Codebook Stein-MC-DSA` + `YaRN-lnN` + `Selective β-CDER`. See **[ROADMAP.md](../../ROADMAP.md)** and **[RX 7900 XTX Benchmarks](Benchmarks-RX-7900-XTX.md)**.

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
