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

- **Live Silicon Verified `[M]` — Commit `d350d34` (`Wave 3A` + `Phase B1` + `OP-Diag` Slot 1 on `:4481`):**
  - **Gate & Residency:** **`407/407` GPU Gate PASS** (`NEFON_LORA_QKV_2STAGE=1` & `=0`). `10,112 / 10,112` experts (`100%` VRAM), `Slot 0` (`110.76 MiB`) + `Slot 1 Phase B1 EMA` (`55.38 MiB`) + `OP-Diag Slot 1` (`56` tensors, `0.00 MiB` extra VRAM) + `FastMTP-v6-256 v3` + `Decensor v6` = **`23.74 / 24.52 GiB` VRAM** (`~779 MiB` free).
  - **Live Throughput (`Slot 0 + Slot 1 + OP-Diag`, `temp=0.0`):** Short EN Persist **`253.5 tok/s`** (`spec_avg=4.19`) · Short EN Math **`172.7 tok/s`** (`+15.4%`, `2.50`) · Short Code **`161.5 tok/s`** (`+27.9%`, `2.08`) · Short DE **`122.5 tok/s`** (`+34.6%`, `1.18`) · Studio DE Turns **`111.6–131.7 tok/s`** (`99.2%` prefix hit on Rewind/Fork) · `18.6K` NIAH **`128.4 tok/s`** (`+21.0%`, `2,638 tok/s` prefill, Needle PASS). `W3A-5` (`kDefaultMaxToolNudges=0`, raw XML disarm) + `W3A-6` (`ThinkLoopDetector` user-prompt quote exclusion) verified live in Studio `PERSIST` runs. *(Unloaded Base ref `[M]`: Code `325.6`, DE `199.8`, Math `443.9 tok/s` warm CLM.)*
  - **Hardware Probes `[M]`:** `probe_wsl2_pinned` → **`ZERO_COPY_4M_OK | monolithic 9.500 GiB | slabbed 9.844 GiB`** (`8.50 GiB` 4M `K4V2` + `864 MiB` `tok_embeddings` PASS). Ryzen 9 7950X3D DDR5 BW = **`63.58 GB/s`** (16T phys), `4,608 B` page-gather `44.3–50.1 GB/s`, `H_idx=4, M=1 @ 4M` AVX-512 VNNI = **`0.521–1.846 ms` cold (`0.269–1.244 ms` warm)** @ `S=0.5–2%` (`M=7` verify → **PCIe 4.0 GPU `5–16×` faster**).
- **Staged Companion `[C]` (`0%` GPU, pure-CPU verified):** **`Phase C-1 Software Full`** (`32/32 = 100%` Held-Out on Blackwell) — `Slot 2` BF16 OPLoRA+SSL (`110.78 MiB`, `r=64, a=24`, `slot2_c1_software`) + **4-Scale `OP-Diag`** (`180.65 MiB`, `112/112` tensors, `has_4_scales=1`, `outer_limit=0.2`) at `companion/slot2_c1_software/` (`0` load errors).
- **Wave-3B / Block-1D / Block-7A `[C]` (`c873e97`, `c70aea2`, `50/50` CPU CTests PASS, `0/0` Spills — awaiting adversarial audit + User-GO GPU gate):**
  - **Block-1D LoRA Speed:** `NEFON_LORA_VEC4=1`, `NEFON_LORA_FUSED_CLAMPED_RELU2=1` (24 `gfx1100` specs `16 waves/SIMD`, `-32` kernels & `-32` RMWs/step) + opt-in **`NEFON_MOE_SHEXP_PARALLEL_DAG=0`** (`Shared-Expert || MoE Routed`).
  - **`Page-BALSA-64` (`NEFON_DSA_PAGE_BALSA64=0`):** `130.00 MiB @ 4M` (`32.50 MiB @ 1M`), signed-`w_h` ReLU `0-FN` certificate (`0/100K` FN vs `51%` naive unsigned), `Dual-Page-BALSA`, Cross-Layer Warm-Start, `1M → 4M` native unlock (`16/10/16 waves/SIMD`).
  - **`Block-WY GDP-H3` 2-Slot Shadow (`NEFON_GDP_WY_SHADOW=0`):** `−150.94 MiB @ K=6` (`−123.78 MiB` net) / `−271.69 MiB @ K=10` (`−228.93 MiB` net — pays 100% for `Page-BALSA-64` `4M` + unlocks `FastMTP v7` `K=10`); `WY-FP64` `4.43×/16.31×` more accurate than `SeqFP32`.
  - **Selective Slow-Head `CDER` (`NEFON_GDP_CDER_MODE=0`) + `nemochonk_engine.cu:6510` `M<=8` fix** + **Block 7A** `Delta-Seam` & isolated `.mcard` HTTP service (4 routes + `/api/stats.deltaseam`, `Defect-D6`).
- **Next High-ROI (Wave 13/14):** Wave-14 GO #1 **File-Buffer Speculative Edits / Fast-Apply** (`500–1,300 tok/s` lossless `[E]`), GO #2 **`XGrammar-2` / `DOMINO` FSM Jumps** (`+10–60%` `[E]`), plus Wave-13 follow-ups (`R-WHT-32`, Truncated-Gaussian `MC-DSA`, `CCVS`, `CA-K4V2`, `FastMTP v7`, `OpticPak`, `5.74 KiB` Wide-Residual Steering). See **[ROADMAP.md](../../ROADMAP.md)** and **[RX 7900 XTX Benchmarks](Benchmarks-RX-7900-XTX.md)**.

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
