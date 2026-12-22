<p align="center">
  <img src="../assets/megaslot_banner.svg" alt="MegaSlot — Single-Box 24 GB Hybrid-MoE AI Console Engine" width="100%">
</p>

# MegaSlot Wiki

Welcome to the **MegaSlot** documentation — the single-box, zero-Python C++20/CUDA/ROCm inference engine built to run **95B–176B hybrid MoE models at full speed on a single 24 GB GPU**, complete with an embedded **4-Tab Retro SNES Studio Console Web UI (`v4.1`)**.

> **New here?** Start with **[Quickstart: NemoChonk-95B (24 GB / 256K)](Quickstart-NemoChonk-95B.md)** to download [`hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw`](https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw) and launch `megaslot-serve` at **200–499 tok/s**, explore the **[Retro Console Web UI (v4.1)](Retro-Console-Web-UI.md)**, or jump into **[Build Your Own Cartridges](Build-Your-Own-Cartridges.md)** to create your own `0 MiB` MemCards and LoRA adapters.

---

## The 4-Layer Single-Box AI Console Model

MegaSlot organizes local frontier inference into four cleanly separated, zero-forgetting layers:

| Layer | Role | Storage / VRAM | Status in MegaSlot |
| :--- | :--- | :--- | :--- |
| **1. `Core`** | Frozen, high-fidelity compressed base model (`Swift-NemoChonk-95B-v5-EXL3`, `Qwen4-35B-A3B`, `Qwen3.8-176B`, `Inkling-2-Mini`) + native **Half-Bit EXL3 (`1.5 / 2.5 / 3.5 bpw`)** | `100%` VRAM-resident on 1× 24 GB GPU (`~22.1 GiB` for 95B EXL3-v5) | **Production** |
| **2. `TurboChip`** | **100% lossless** speculative acceleration: bundled `FastMTP-v5-208` + `EVICT` cost planner + 2-tier `.clm` suffix memory + async workspace hunk ingest + persistent NVMe prefix-state cache (8K ladder + `ResidentMap` parking) | `465 MiB` VRAM (`FastMTP`) + DDR5/NVMe (`.clm` & prefix cache) | **Production** (`142 → 200–499 tok/s`) |
| **3. `MemCard`** | Pure DDR5/NVMe version-tagged knowledge & documentation banks (`dev_docs`, `ui_tokens`, `wiki_core_50k`) — instant updates, zero catastrophic forgetting | **`0 MiB` VRAM**, SSD/DDR5 | **Active (`mid_turn_append`)** |
| **4. `Cartridge`** | Strict **2-Slot** modular skills: **Slot 1** (`Δ_t` Pure Thinking, always-on, trained fresh from `Core_0`) + **Slot 2** (On-Demand Software/Agentic, Pure UI, Pure 3D via `--lora-runtime` & `--lora-pinned`) | `~15–35 MiB` BF16 runtime LoRA (`0` base experts evicted) | **Runtime LoRA Live / `LoopCart` Roadmap** |

---

## Documentation Index

### Getting Started
- **[Quickstart: NemoChonk-95B (24 GB / 256K)](Quickstart-NemoChonk-95B.md)** — Build, download, serve `Swift-NemoChonk-95B-v5-EXL3` (100% VRAM) or official `MXFP4` Base, OpenAI & Anthropic / Claude Code setup.
- **[Retro Console Web UI (SNES Studio v4.1)](Retro-Console-Web-UI.md)** — Illustrated tour of all 4 tabs, `1440p AUTO` scaling, `GPU SILICON LIVE` telemetry + Windows/WSL2 bridge, `PREFIX_BUST` X-Ray, `[✂ ABORT]`/`[⚡ FORCE </THINK>]`, `/api/ui-snapshot` + 4-viewer `10 Hz` SSE, live `POST /api/config`, Daily Savings Ledger, and `/v1/living-core/*`.
- **[Build Your Own Cartridges (Generic Cookbook)](Build-Your-Own-Cartridges.md)** — Build your own `0 MiB` MemCards, `Slot 1` Living Core `Δ_t` adapters (via `living_core_triage.py`), and `Slot 2` Domain Cartridges from your own docs, own agent sessions, or public MIT/Apache-2.0 datasets.
- **[CLI & Environment Flags Reference](CLI-and-Environment-Flags.md)** — Complete `megaslot-serve` flags, HTTP endpoints, and `MEGASLOT_*` / `NEFON_*` environment variables (`251` registered).
- **[Troubleshooting (ROCm, HIP, WSL2 & 24 GB VRAM)](Troubleshooting-ROCm-WSL2.md)** — Solving common ROCm/WSL2, device-index, host-RAM, and 256K arena issues.

### Deep Dives
- **[Architecture Overview](Architecture.md)** — Static GPU Arena, EXL3-v5 multi-BPW + **Half-Bit EXL3 (`1.5/2.5/3.5 bpw`)**, Per-Layer Dead-Neuron Narrowing, Lingotrim `147K`, `GDP-H3` + `NoPE-DSA`, Double-Buffered `SafetensorsLoader`, and `LiveSessionMonitor`/`LivingCoreApi`.
- **[TurboChip Speculative Decoding & `.clm` Memory](TurboChip-Speculative-Decoding.md)** — Cold vs. Warm TurboChip, `FastMTP-v5-208`, `EVICT` adaptive planner, workspace `.clm` hunk ingest (`427.6 t/s`), live `POST /api/config` tier switching, and `--lora-pinned`.
- **[256K Long Context & Persistent NVMe Prefix Cache](Long-Context-256K-and-Prefix-Cache.md)** — Phase-4A host-mapped KV, WHT-128 INT4 indexer, Sprint B 7 prefill/spill patches, 8K checkpoint ladder (`4.14×` mid-edit recovery), whole-session SSD limit (`>100×` faster trim), `ResidentMap + 4× ParkedSession` (`6.42×` faster 120K return), and `EffortLog`.

### Verification & Performance
- **[RX 7900 XTX & Single-GPU Benchmarks](Benchmarks-RX-7900-XTX.md)** — Complete Sprint A/B/C before-vs-after RX 7900 XTX silicon tables, paired Base `MXFP4` vs. `Swift-v5-EXL3` matrices, Needle gates (`37/37`), Tool-Calling (`60/60`), Termination, and Post-`Core v6` roadmap.
