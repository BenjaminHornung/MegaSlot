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
