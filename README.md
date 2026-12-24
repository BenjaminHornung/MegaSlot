<p align="center">
  <img src="docs/assets/megaslot_banner.svg" alt="MegaSlot — Single-Box 24 GB Hybrid-MoE AI Console Engine" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B20-ROCm%20HIP%20%7C%20CUDA-2E5EAA?style=flat-square" alt="C++20 ROCm HIP and CUDA">
  <img src="https://img.shields.io/badge/95B%20MoE-100%25%20in%2024%20GB%20VRAM-2D8A4E?style=flat-square" alt="95B MoE in 24 GB VRAM">
  <img src="https://img.shields.io/badge/Decode-200--499%20tok%2Fs-E5A91F?style=flat-square" alt="200 to 499 tokens per second">
  <img src="https://img.shields.io/badge/EXL3-1.5%20%7C%202.5%20%7C%203.5%20bpw-D9383A?style=flat-square" alt="EXL3 Half-Bit 1.5 2.5 3.5 bpw">
  <img src="https://img.shields.io/badge/Context-256K%20Verified-3B4D6B?style=flat-square" alt="256K Verified Context">
  <img src="https://img.shields.io/badge/Web%20UI-SNES%20Studio%20v4.1-6B4FA0?style=flat-square" alt="SNES Studio Console Web UI v4.1">
  <a href="https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw"><img src="https://img.shields.io/badge/HuggingFace-Swift--v5%20Weights-FF9D00?style=flat-square" alt="HuggingFace Swift-v5 Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-555555?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <b>Single-Box 24 GB Hybrid-MoE AI Console Engine (<code>megaslot-serve</code>)</b><br>
  Standalone C++20 for AMD ROCm/HIP and NVIDIA CUDA — serving <b>35B to 176B</b> hybrid MoE models on a single 24 GB GPU with <b>zero Python at runtime</b>.
</p>

<p align="center">
  <a href="docs/wiki/Home.md"><b>Wiki Home</b></a> ·
  <a href="docs/wiki/Retro-Console-Web-UI.md"><b>Retro Web UI v4.1</b></a> ·
  <a href="docs/wiki/MegaSlot-Studio-Chat.md"><b>Studio Chat (:4482)</b></a> ·
  <a href="docs/wiki/Quickstart-NemoChonk-95B.md"><b>Quickstart (95B / 256K)</b></a> ·
  <a href="docs/wiki/Build-Your-Own-Cartridges.md"><b>Build Your Own Cartridges</b></a> ·
  <a href="https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw"><b>HF Weights (22.98 GiB)</b></a> ·
  <a href="docs/wiki/TurboChip-Speculative-Decoding.md"><b>TurboChip &amp; .clm</b></a> ·
  <a href="docs/wiki/Benchmarks-RX-7900-XTX.md"><b>RX 7900 XTX Benchmarks</b></a> ·
  <a href="docs/wiki/CLI-and-Environment-Flags.md"><b>CLI &amp; Env Flags</b></a>
</p>

> *Maintained by [@BenjaminHornung](https://github.com/BenjaminHornung) — built on and extending [catonooka/nefon](https://github.com/catonooka/nefon), preserving full backward compatibility via the `nefon-serve` binary alias and transparent `MEGASLOT_*` → `NEFON_*` environment fallback.*

---

## Retro SNES Studio Console Web UI (`v4.1`)

`megaslot-serve` embeds a **zero-dependency, single-binary Retro SNES Studio Console (`v4.1`)** directly at `http://127.0.0.1:4481/` (zero CDN, zero external JS/CSS, zero GPU overhead; disable with `--no-web-ui` for headless API serving). Now with **5 navigation entries** (adding the live-probed **`STUDIO CHAT`** link to optional **[MegaSlot Studio `:4482`](docs/wiki/MegaSlot-Studio-Chat.md)**), **`1440p AUTO` proportional scaling** (`135% @ 2560×1440`), **stepped pixel micro-animations across all 5 views** (`prefers-reduced-motion`), **live `Slot 0` bar (`GET/POST /api/slot0`)**, **live prefill `tok/s · % · ETA`**, prominent **`GPU SILICON LIVE` sensor telemetry** (Linux AMD `sysfs`, NVIDIA `NVML`, Windows/WSL2 AMD `ADL2` bridge via [`scripts/win_gpu_telemetry_bridge.py`](scripts/win_gpu_telemetry_bridge.py)), **3-line live-tail CRT blocks + `AUTO-SCROLL`**, **`PREFIX_BUST` X-Ray**, **`[✂ ABORT]` (`73.5 ms`) & `[⚡ FORCE </THINK>]` (`41.3–43.6 ms`)**, unified **`/api/ui-snapshot` + 4-viewer `10 Hz` SSE** backed by **`NemoChonkMoePool::cached_stats()`** (eliminating blocking GPU→host `cudaMemcpy`; `+0.42%` @ `T1`, `-0.18%` noise floor @ `T2 Warm`, `0` HIP capture errors), live **`POST /api/config` + SSD Cache Limit dry-run preview**, **Daily Savings Ledger**, and **anti-smuggling security hardening**.

<p align="center">
  <a href="docs/wiki/Retro-Console-Web-UI.md">
    <img src="docs/assets/ui_console_v4.png" alt="MegaSlot SNES Studio Console v4 — Tab 1 Console Desk" width="100%">
  </a>
  <br>
  <sub><b>Tab 1 — CONSOLE (`/`):</b> Super Famicom hardware deck with tactile <code>PWR ON</code> &amp; live <code>DECENSOR</code> DIP-switch (<code>POST /api/decensor</code>, <code>0</code> Core weight edits, <code>0</code> Cartridge slots used), strict 2-Slot auto-routed Cartridge bays (<code>Slot 1: Δ_t Pure Thinking</code> + <code>Slot 2: On-Demand Domain</code>), <code>0 MiB</code> MemCard rack, <code>.clm</code> Turbo Lager, live telemetry bridge, and dark CRT <code>LIVE MONITOR (pi)</code> / <code>CHAT</code> screen.</sub>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/assets/ui_second_monitor_v4.png"><img src="docs/assets/ui_second_monitor_v4.png" alt="Tab 2 — 2nd Monitor Pi Cockpit" width="100%"></a><br>
      <b>Tab 2 — <code>2ND MONITOR</code> (<code>?mode=monitor2</code>)</b><br>
      <sub>Dedicated side-screen observability cockpit: ultra-compact hardware strip frees ~70% viewport for live <code>pi</code> / Claude Code stream, 32-bar decode sparkline, prefix cache hits, auto-router trace, and 4 drift circuit breakers (<code>PREFIX_BUST</code>, <code>CTX_ROT</code>, <code>MTP_COLLAPSE</code>, <code>LOOP_WARN</code>).</sub>
    </td>
    <td width="50%" valign="top">
      <a href="docs/assets/ui_living_core_local_v4.png"><img src="docs/assets/ui_living_core_local_v4.png" alt="Tab 3 — Living Core Standalone Local RX 7900 XTX" width="100%"></a><br>
      <b>Tab 3 — <code>LIVING CORE</code> (100% Local · <code>0 €</code> · Zero Cloud)</b><br>
      <sub>Full local sovereignty on 1× RX 7900 XTX (zero cloud lock-in): 5 <code>LIVE-PARALLEL</code> jobs (<code>0 MiB</code> conflict) + 3 <code>EXKLUSIV-GPU</code> auto-pause local training presets, <code>Canary-64 + Git-Diff BPB</code> gate, rollback, and atomic <code>pending_action.json</code> queue (zero <code>fork</code>/<code>system</code>).</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/assets/ui_living_core_remote_v4.png"><img src="docs/assets/ui_living_core_remote_v4.png" alt="Tab 3 — Living Core Optional Remote GPU (G4 / SSH)" width="100%"></a><br>
      <b>Tab 3 — <code>LIVING CORE</code> (Optional Remote <code>G4</code> / <code>SSH</code>)</b><br>
      <sub>Optional remote accelerator mode (Colab G4 96 GB or any SSH Linux GPU): live CU/cost budget telemetry, hard-cap guards, dual Loss/KL sparkline, 20m checkpoint sync LED, one-click <code>STOP REMOTE NOW</code>, and <code>Core v6/v7</code> Forge presets.</sub>
    </td>
    <td width="50%" valign="top">
      <a href="docs/assets/ui_settings_v4.png"><img src="docs/assets/ui_settings_v4.png" alt="Tab 4 — Settings and API Client Snippets" width="100%"></a><br>
      <b>Tab 4 — <code>SETTINGS</code> &amp; Copy-Paste Client Snippets</b><br>
      <sub>Live server readouts (<code>/health</code>, <code>/api/stats</code>, <code>/v1/clm/stats</code>, <code>/v1/living-core/status</code>), sampling &amp; think-budget presets, <code>MEGASLOT_API_KEY</code> bearer auth + CORS, and 1-click config snippets for <code>pi</code>, <code>~/.claude/settings.json</code>, and <code>curl</code>.</sub>
    </td>
  </tr>
</table>

> **Try it in 1 second:** Append `/?demo=1` for sample hardware telemetry, `/?mode=monitor2` to bookmark the 2nd-screen cockpit, or see the full **[Retro Console Web UI Guide](docs/wiki/Retro-Console-Web-UI.md)** for `/api/live-session`, privacy toggle `MEGASLOT_UI_LIVE_MONITOR=0`, and the `/v1/living-core/*` JSON contract.

---

## The 4-Layer Single-Box AI Console Architecture

MegaSlot splits local frontier inference into four cleanly isolated hardware-inspired layers designed for **zero catastrophic forgetting** and **100% VRAM residency on a single 24 GB GPU**:

| Slot / Layer | What It Is | Footprint | Status |
| :--- | :--- | :--- | :--- |
| **1. `Core`** *(Frozen Base)* | Immutable high-fidelity compressed base model (`Swift-NemoChonk-95B-v5-EXL3`, `Qwen4-35B-A3B`, `Qwen3.8-176B`, `Inkling-2-Mini`) — native **Half-Bit EXL3 (`1.5 / 2.5 / 3.5 bpw`, `mul1`)** + **`.mslot`** hashed GPU-arena fast boot (`5.29–6.84 s` warm, `4/4` SHA-256 parity) | **`19.81 GiB`** experts + **`2.05 GiB`** backbone = **`100%` VRAM** on 1× 24 GB GPU | **Production** |
| **2. `TurboChip`** *(Lossless Speed)* | **100% lossless** speculative acceleration: bundled `FastMTP-v5-208` + `EVICT` online cost planner + 2-tier `.clm` suffix memory + persistent NVMe prefix cache (`--prefix-spill-dir`) + Big↔Big switching (`98.9–411.7 ms`). Opt-in `TurboChip v3` fused MTP kernels shipped (`=0` default after A/B) | `465 MiB` VRAM (`FastMTP`) + DDR5/NVMe | **Production** (`143 → 200–408 tok/s`) |
| **3. `MemCard`** *(Zero-VRAM Knowledge)* | Pure DDR5/NVMe version-tagged knowledge banks (`dev_docs`, `ui_tokens`, `wiki_core_50k`) + optional **MegaSlot Studio** `L3`/`L4b` memories (4-tier trust matrix, 5-level taint, Stage M3 zero-loss APEC compaction) | **`0 MiB` VRAM** | **Active** |
| **4. `Cartridge`** *(3-Slot Additive LoRA)* | **Slot 0 (`--lora-slot0`, live `GET/POST /api/slot0`)** reversible `OPSDC` thinking efficiency · **Slot 1 (`--lora-slot1`)** always-on `Δ_t` Pure Thinking · **Slot 2 (`--lora-runtime` / `--lora-pinned`)** `128 MiB` VRAM hot-pool (`0 µs` swap) | **`128 MiB`** hot-pool (`0` base experts evicted) | **Live** (`LoopCart` Roadmap) |

---

## Headline Numbers (Single 24 GB GPU)

| Capability | Measured Result | Hardware / Model Path |
| :--- | :--- | :--- |
| **95B MoE 100% in 24 GB VRAM (`Swift-v5-EXL3`)** | **`200.0 tok/s`** cold (`T1`) · **`394.4–499 tok/s`** warm (`.clm`) · **`427.6 tok/s`** workspace `.clm` ingest (`1.80×` vs cold, `3.02×` vs `T0`) | 1× RX 7900 XTX (`12,752/12,752` experts in VRAM, `0 MiB` offload) |
| **`.mslot` Fast Console Boot (Pillar #2)** | Cold Safetensors **`44.13 s`** → Warm `.mslot` (`verify=0`) **`5.29–6.84 s`** (**`6.46×–8.35×`**, `2.22–3.41 s` GPU restore @ `6.9–10.7 GB/s`, **`4/4` bit-exact SHA-256**); w/ `+PrefixRing 8G / Spill 16G` **`6.21 s` (`7.10×`)** | Bypassed when `--lora-slot0`/`--lora-slot1`/`--lora-runtime` is active |
| **Big↔Big Interactive Session Switching** | **`35K↔35K`:** **`98.9–256.3 ms`** (`99.9%` hit, **`42×–108×`**, `6/6` needles) · **`71K↔71K`:** **`101.3–411.7 ms`** (`100.0%` hit, **`54×–222×`**, `6/6` needles) | 1× RX 7900 XTX (`0 B` extra VRAM) |
| **`TurboChip v3` A/B (Pillar #1, Honest Default)** | `4` fused MTP kernels + `MEGASLOT_MTP_PROFILE=1` shipped; legacy **`200.94 / 208.56 wtd tok/s`** beat opt-in `v3` (`194.32 / 202.25`) | `NEFON_TURBOCHIP_V3=0`, `NEFON_NEMOCHONK_SPEC_ALWAYS_D0=0` |
| **MegaSlot Studio (`:4482`) Live Gates (`Core v6`)** | 7-turn effort **`96.7%–99.6%`** hit (**exact `0` think tok on `NONE`**) · **`[BRANCH]` Turn 1:** **`99.0%`** hit · **Stage M3 120-Query T4 Gate:** **`97.50%` (`117/120`)** / `100.0%` Mono / `95.0%` DE↔EN (`57/60`) | Pure stdlib + SQLite WAL/FTS5 (`0 MiB` VRAM, offline CSP) |
| **Full Verification Matrix (`0` Failures)** | **`34/34`** C++ CPU CTests · **`365/365`** GPU Parity · **`28/28`** Studio + Playwright · **`15/15`** Stage M3 · **`7/7`** PowerShell Tooling · **`8/8`** Live RX 7900 XTX + Playwright E2E | `gfx1100` (ROCm 10.3) + CPU CI |
| **Sprint B Cold Prefill & NVMe Spill (`fffc1c0`, 7 patches)** | **64K:** `21.16 s` → **`19.72 s` (`3,241 t/s`, `-6.8%`, DSA `-32.9%`)** · **252K:** `95.31 s` → **`89.06 s` (`2,798 t/s`, `-6.5%`, DSA `-17.2%`)** · Write-through `+1,725 ms` → **`≈ 0 ms`** · 8T restore `838 → 589 ms` (`-29.7%`) | 1× RX 7900 XTX (`340/340` GPU parity, `40/40` WSL2 stress) |
| **8K Checkpoint Ladder & `ResidentMap + 4× ParkedSession`** | Mid-edit `@50K/64K`: `19.37 s` → **`4.67 s` (`4.14×` faster)** · Guest return 64K: `289.5 →` **`85.6 ms` (`3.38×`)** · 120K: `511.0 →` **`79.6 ms` (`6.42×`, O(1)!)** · SSD 40K trim: `36 s →` **`276 ms` (`>100×`)** | Bit-exact greedy parity (`0 B` extra VRAM, `<dir>/sessions/*.sess`) |
| **Claude Code `/v1/messages` & Live Control (Sprints A & C)** | **`98.96–99.01%`** multi-turn cache hit (`161–167 ms` vs `6,099 ms` = **`37×`**) · Prefill cancel **`54.5–71.7 ms`** · Preemptible `/api/warm` **`40.5 ms`** (`494×`) · `10 Hz` SSE **`+0.42%` / `-0.18%`** (`0` capture errors) | `x-anthropic-billing-header` stripped · `smuggled_hits=0` |
| **Paired Uncapped 32K Reasoning Matrix vs. Base `MXFP4`** | **`high`: `12/12` (`100%`, `6/6` coding) in `163.0 s` vs `985.0 s` (`6.04×` faster!)** · **`max`: `11/12` in `604.5 s` vs `2,244.8 s` (`3.71×` faster, −27.3 min)** | Same 1× RX 7900 XTX (`Swift-v5` vs. official `59 GiB` MXFP4 Base, `T=0.0`) |
| **Wall-Clock Speedup on `Test-C` (`cached=0`)** | **`12.0×` faster** cold (`10.97 s` vs `131.60 s`) · **`16.2×` faster** warm (`8.12 s`) | 1× RX 7900 XTX + 64 GB DDR5 |
| **Native Half-Bit EXL3 (`1.5 / 2.5 / 3.5 bpw`)** | **`63/63` RX 7900 XTX silicon bit-parity PASS** (`0` tile mismatches, `cos >= 0.9999999` uniform `2.5` & mixed `2.5/3.0` + narrowed MoE) | `test_exl3_half_bit_parity` (`gfx1100`, ROCm 10.3) |
| **Upstream `v0.5.1` Runtime & RDNA3 Sync** | **`-4.2%` to `-6.0%`** faster double-buffered boot · **`+1.43%`** faster `T2-Cold` (`K_BITS=4` WMMA 4× unroll + `SiLU*up` fusion) · `MEGASLOT_API_KEY` + CORS | Zero regressions (`340/340` ×2 GPU parity, `56/56` NT parity) |
| **95B Verified 256K Long Context** | **`30/30` (`32K–128K`) + `7/7` (`200K–252K`) = `100.0%` Needle Recall** (`2,541–3,005 tok/s` prefill) | Phase-4A host-mapped `kvarn-k4v2` KV + WHT-128 INT4 indexer |
| **95B Tool-Calling & Termination Gates** | **`60/60` (`100%`)** Tool/Abstention · **`96.7%`** clean `<eos>` (`T=1.0`, `122`-prompt gate) | `Swift-NemoChonk-95B-v5-EXL3` (`megaslot-serve`) |
| **Qwen4-35B Long-Context & Batch Decode** | **`19,845 tok/s`** PHOTON (`142.6K`, 6/6 Needle) · **`6,895.5 tok/s`** lossless (`255K`) · **`291.1`** (CUDA) / **`265.8`** (HIP) / **`555.2 tok/s`** (`B=8`) | RX 7900 XTX (HIP) · RTX 3090 Ti (CUDA) |
| **176B MoE on One 24 GB GPU** | **`10,300 tok/s`** prefill (`245K`) · **`75–123 tok/s`** decode | `qwen4exp` GGUF 3-tier VRAM/RAM/NVMe offload |
| **Drop-In Agent APIs & Live Observability** | OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` + `/api/live-session` + `/v1/living-core/*` + Prometheus `/metrics` + SNES Web UI v4 | Drop-in for `pi`, Claude Code, Hermes, Cursor, Cline |

### `Core v6` Live Silicon Snapshot — Wave-4A (`9b5a770`) & `8M–10M` Roadmap (1× RX 7900 XTX, WSL2 ROCm 10.3)

- **Live Silicon Verified `[M]` — Commit `9b5a770` (`Wave 4A` + `--no-dsa-kv-host` + `W4-PERSIST-2` + `Phase C-2a` + `Block 1D` + `2× OP-Diag` on `:4481`):** **`54/54` CPU CTests PASS** + **`920/920` 2-Pass RX 7900 XTX GPU Parity Gate PASS** (`460×2`, `0` failures). `10,112 / 10,112` experts (`100%` VRAM, `0.0 GiB` DMA) **plus full `262K` `K4V2` cache 100% in VRAM** (`--no-dsa-kv-host`, `--vram-arena-mib 23800`, **`24,204.5 / 24,516.8 MiB` GDDR6, `312.3 MiB` free**), **`CLM` Tier-1 `682,121` entries**:
  - **Opus Hebel B (`--no-dsa-kv-host`) + Block 1D LIVE:** Eliminates PCIe `/dev/dxg` KV scatter up to `262K` on top of Block-1D `VEC4` + fused `LoRA-Stage2+ClampedReLU2` (`24` `gfx1100` Wave32 kernels, `0/0` spills): Short DE `17.18` → **`16.41 ms/step`**, Short Math `17.40` → **`16.59 ms/step` (`190.3 tok/s`)**, Short Code `18.10` → **`16.69 ms/step`**, and **`17.6K` NIAH Decode `22.82` → `19.29 ms/step` (`−3.53 ms/step` / `−15.5%`!), Prefill `3,069 tok/s`, Needle `QUARTZ-FALCON-74918` / `73.5 °C` PASS**.
  - **All 3 LoRA Slots + 2× Slot-2 Cartridges + 2× `OP-Diag` LIVE (`0.00 MiB` extra VRAM):** `Slot 0` (`opsdc_bf16`, `110.76 MiB`), `Slot 1` (`Phase B1 Super-Living-Core EMA`, `55.38 MiB` + 2-scale `OP-Diag`), `Slot 2` **`c1_software`** (`110.75 MiB` Hot-Pool, active default, `32/32 = 100%` Held-Out + 4-scale `OP-Diag` `112/112` tensors) + **`c2a_ui_text`** (`Phase C-2a` GUI-Agent, `55.38 MiB` Host-Cold, live hot-swap verified in `0.14–0.23 s`).
  - **`W4-PERSIST-2` LIVE:** Tool-aware persistent verification (`kDefaultMaxToolNudges=3`, clamped `[0, 8]`, HTTP `400` on invalid types) verified live with attached tool schema (`187.3 tok/s`, `spec_avg=2.49`, `verifier_fired=True`, `0` XML leak).
  - **Opt-In `Page-BALSA-64` Stage-2 Silicon Probe `[M]` (`=0` default):** `12/12` captured HIP-graph E2E GPU parity cases PASS (`FP8` + `INT4`, `0-FN=0`, `0/0` spills) + real **`76,186`-token** mixed Code+Docs+DE run (`OBSIDIAN-COMPASS-88341` PASS, `tau_active=M/M`, `ovf=0`), proving empirically that sequential 64-token pages have `100%` survival (`1191/1191`) on heterogeneous real text — pivoting `8M` native indexing to **`QKLT` (`K2V2` + `9–16 B` VRAM token-sketch)**.
  - **Wave-4B Standalone Foundations `[C]` (`54/54` CPU+ASan PASS):** `W14-1` Fast-Apply (`43 ns/step`, `TVD=4.34e-17`), `W4-B1` `Stein-MC-DSA` + `YaRN-lnN` + `Selective β-CDER`, `W4-B2` `8M–10M` Lazy `256K`-chunk `2 MiB`-THP DDR5 pool + `C=4` staging ring + `HotKvLruTracker` (`94.5–97.6%` PCIe elimination), `W4-B3` `Ghost Looper` Hybrid Gate + `n+1` Frontier Verifier (`TVD=1.68e-16`).
  - **Hardware Probes `[M]`:** `probe_wsl2_pinned` → **`ZERO_COPY_4M_OK | monolithic 9.500 GiB | slabbed 9.844 GiB`**. Real Ryzen 9 7950X3D DDR5 BW = **`63.58 GB/s`**; `1.5 GiB` unpinned `2 MiB`-THP + `256 B`-pad / `B>=8` gather = **`30.3–31.8 GB/s`** (`U=5500`, `C=4 = 0.523 ms`) and **`40.4–49.4 GB/s`** (`U=2048`, `C=4 = 0.184 ms`).
- **Workstation-Safe `8M–10M` Target:** **`8M` `QKLT` / `K4V2`** (`14.2–22.8 GiB` max DDR5, `+24–33 GiB` OS/Chrome/IDE headroom) with **Lazy `256K`-Chunk DDR5 Allocation** (`~0 GiB` DDR5 on short chats `≤256K`).

### `Core v6` Overnight Engine Sync — Wave-4C/4D + Persist/Audit Fixes (`04b5ff2..46e906b`, CPU-verified `[C]` — Opus gate CLEAR, opt-in toggles off)

Overnight engine lane pushed to `fork/feat/nemochonk-engine` (0 % GPU, isolated swarm build): `04b5ff2` → **`1484f3a`** (Wave-4C) → **`1551b52`** (W4-B3 v2, Opus Packet #8) → **`a0e9547`** + **`c6093e7`** (persistent-chat fixes) → **`7b16e47`** (Wave-4D) → **`364b941`** (Audit #1) → **`ce21ae2`** (Audit1b) → **`3b62808`** (Audit #2) → **`a0afddb`** (docs) → **`46e906b`** (Audit2b, final). Full detail: [`docs/engine_overnight_log_2026_12_23.md`](docs/engine_overnight_log_2026_12_23.md) · [Architecture §5D](docs/wiki/Architecture.md) · [Benchmarks §6 + morning GPU-GO checklist](docs/wiki/Benchmarks-RX-7900-XTX.md).

- **Wave-4C `[C]` — native `1M/8M` addressing safety:** `nemochonk_1m_safety.hpp` + 140 64-bit `size_t` kernel promotions, `NEFON_ALLOW_EXTRAP_CTX`, `NEFON_NEMOCHONK_IDX_HOST` auto policy (VRAM `≤1M`, pinned host `>1M`; WSL2 `9.5 GiB` budget warn), opt-in `NEFON_DSA_PER_HEAD_ALPHA` (`0`-ULP no-op when unset/`1.0`; regime bit in graph keys), opt-in `CoreV6AuditDumper` (`CV6DUMP1`, `NEFON_COREV6_AUDIT_DUMP`; graphs disabled while dumping, LayerNorm before dump) + `scripts/eval_core_v6_dump.py` 6-gate evaluator, prefix capture guard (batched `≤128`, chain-position cap, pinned-foreign effective cap, whole-chain root restamp), `nemochonk_tombstone_journal.hpp` (`1 MiB` bitmap + `1.06 MiB` reverse-attention index @8M), `NEFON_HTTP_MAX_PAYLOAD_MIB` `64..512`, `.mslot` `dsa_idx_host` fingerprint.
- **W4-B3 v2 + persistent-chat fixes `[C]`:** `VilleEValueGate` session-level-only (decode-time streaming E-value on self-generated tokens killed), `RunningProductClamp` `M_cur <= 1.25` over looped blocks `{17,22,27,32}` (non-hard `±3 %`), Fixed-Share(`1/T`) mixture; P1 budget-notice/`tool_choice=none` → no-tool cue + separate `persistent_budget_notice` JSON field, P2 cue-echo hard-stop (`cue_echo`, 48-char window), P3 content anti-loop (raw token IDs for repeat detection — digit-varying periodic content such as counters/logs/SQL/figures/JSON records is NOT cut; Unicode letter lexical counting kept; union coverage `≥990‰` + lexical `≥300‰` sustained 32 checks, 8 KiB cue/notice tail, tool-call latch; `NEFON_PERSISTENT_CONTENT_ANTI_LOOP`), early goal-met `[VERIFIED]/[GOAL_MET]` end-token/own-line rule, request-entry deadline `req_start_tp`.
- **Wave-4D `[C]`:** `nemochonk_qklt_kv.hpp` (QKLT-K32 + WHT-V2 + 512 B/256K-chunk V-mean + outlier store + R-QKLT sketch + fail-closed Cauchy-Schwarz bound; exact **`204.335 B/tok/layer` → `12.771 GiB` @ `8M×8`**; header-only, not yet wired into engine), `nemochonk_gdp_vgpr_fold` K3 0-LDS HIP port (shipped object **`145 VGPR, 0/0 spills, 0 LDS, 0 v_dual`**; opt-in `NEFON_GDP_VGPR_FOLD=0`, init-once), `megaslot-clm-pack` NFPCK v2 lossless Tier-2 packer (hardened; server-side pack reader still open), `NEFON_FAST_APPLY_DRAFT=0` opt-in, `nemochonk_tombstone_http.hpp` bridge (opt-in `NEFON_TOMBSTONE_JOURNAL=0`; routes not yet wired).
- **Audit2b `[C]` (`46e906b`, final):** loop-guard digit normalisation reverted — raw token IDs for repeat detection (digit-varying periodic content: counters/logs/SQL/figures/JSON records NOT cut; missed counter loops acceptable; Unicode letter lexical counting kept); state-ring restamp split (KV whole-chain root-newest; state checkpoints new-blocks ascending so deepest survives); tombstone journal/bridge geometric reserve (32k edits ~103 ms); `request_id` fingerprint → `409` conflict, 128-byte `request_id` cap, idempotency cap handling; QKLT overflow counter N/A in auto mode; GDP-fold parity tolerance now norm `||a-b||/||b|| < 1e-5` AND max-abs ≤ `1e-5` (B1–B4 bit-exact unchanged).
- **Status `[C]` (`46e906b` final):** CPU-safe ctest **61/62 PASS** — sole fail `no_fork_or_shell` pre-existing (`nefon/csrc/server/main_serve.cpp:93 fork()`, not from this wave). Final CPU counts: `test_sprint_c_ux_and_config` **544/0** · `test_longctx_1m_cpu` **539/0** · `test_tombstone_journal_cpu` **54,546/0** · `test_tombstone_http_cpu` **5,724/0** · `test_qklt_kv_cpu` **89,972/0** · `test_nemochonk_cpu` **291/0** · `test_ghost_looper_gate_cpu` **347,987/0** · `test_gdp_vgpr_fold_cpu` **51/0** · `megaslot-clm-pack --self-test` OK · `test_megaslot_clm_pack.py` **16/16**. Opus 5.6 High final: Window #1 Wave-4B + W4-B3 v2 **APPROVE**, Wave-4C + persist **APPROVE** after `364b941` (P2 follow-ups closed in `ce21ae2`); Window #2 A1 QKLT-KV / A2 GDP-fold / A3 CLM packer / A4 fast-apply / A5 tombstone bridge all **APPROVE**; Audit1b loop-guard blocker reverted + parity tolerance fixed in `46e906b` → **GPU gate CLEAR** with `NEFON_GDP_VGPR_FOLD`, `NEFON_FAST_APPLY_DRAFT`, `NEFON_TOMBSTONE_JOURNAL` off — no further audit round needed. **GPU tests (incl. new `gdp_vgpr_fold_parity`) compiled only, NOT RUN.** HF companions CPU-verified, launchers prepared but NOT executed: `slot1_b2_living_core_verified/` (B2 Living-Core, Slot 1, heldout_loss `0.491648`/ppl `1.635`, port `4483`) + `slot2_c3_terminal_code_specialist/` (C-3 Terminal & Coding, Slot 2, avg_loss `0.5947`, curated Kimi-K3/Qwen4-Max teachers, unmerged, port `4484`); C-4 Science not trained.

### `Core v6` Live Silicon Snapshot — Wave-5 (`d531123`, 2026-12-24) `[M]` on `:4481`

- **GPU Parity Gate:** **`944/944` PASS** (`460/460` VEC4=1 RELU2=1 QKV2=1 + `460/460` VEC4=0 RELU2=0 + `24/24` `K3` `NEFON_GDP_VGPR_FOLD=1` bit-exact `0/0` B1–B4, C1–C3 vs H3 `rel_l2 <= 2.16e-7`) · **CPU CTests:** **`61/61` (100%) PASS** (`test_nemochonk_cpu` `396/396`, `test_sprint_c_ux_and_config` `544/544`).
- **Native `1M` (`max_ctx=1,048,576`) LIVE:** `10,112/10,112` experts (`100.0%` trunk `9,856/9,856` + `100.0%` `FastMTP v7b` `256/256`) in VRAM, `kv_host=ON` (`WHT K4V2` pinned host RAM), `idx_int4=ON` (`648 MiB` VRAM), **`24,158.7 / 24,516.8 MiB`** (`358.1 MiB` free at boot, `277.7 MiB` free at `131,351` tokens), `Slot 0` + `Slot 1 B1` + `Slot 2` (`c1_software`, `c3_terminal_code_specialist`, `c2a_ui_text`) + `OP-Diag` + `Decensor`.
- **Native `1M` `131,351`-Tok Mixed Code+Docs+DE NIAH:** **`100%` exact PASS** (`VERIDIAN-COMPASS-91427` / `84.2 °C`), **`1,683.2 tok/s`** prefill (eager w/ audit dump), **`76.75 tok/s`** eager decode (`spec_avg=2.78`). Graphed live smoke on `:4481`: `EN_MATH` `145.1 tok/s`, `DE_PERSIST_V3` `110.4 tok/s`.
- **Independent Live Suite (`d531123`, `Modell` team):** NVMe-KB Tool-Agent **`17/24` (`70.8%`)**, `58` tool calls / `0` errors · Best-of-8 Stop-on-First-Pass **`84.1%` wall-time saved** (`6.29×` faster, `7` streams cleanly cancelled) · `0/2` loops even at `low_top_p=0.5`.
- **`W5-LoopFix` (`638e2d3`) + Opus P1/P2 (`d531123`):** `tool_choice="none"` keeps `[AVAILABLE_TOOLS]` in prompt prefix (`95.88%` OpenAI `full_hit`, `4,069 ms → 221.8 ms`, `0` tool calls, `0` leaks, `[ARGS]` post-think stop, `-1e30f` hard-ban after penalties on GPU+CPU); `ToolCallFloodGuard` (`3`/`16`/`1` non-parallel + malformed-JSON resync + incomplete-tail drop across stream/non-stream/Anthropic); universal `NEFON_CONTENT_LOOP_GUARD=1` (window `2048`, period `<=512`, Heading-Ordinal `#### 14..133`, Opus P1 disjoint-output prompt-echo guard, CLM skip strictly on loop/flood).
- **`W5-PersistV3` (`d531123`):** `NEFON_PERSIST_V3=0` default, `NEFON_PERSIST_EXIT_LAMBDA=0.0` shadow-only, `persistent_tool_nudges=0`, `PersistV3ThinkExitTracker`, all `10` `timings` fields live, `4` pre-allocated checkpoint slots (`SessionParkingPolicy::kMaxParkedSlots=4`).
- **Real `679 MB` Core-v6 `CV6DUMP1` 6-Gate Silicon Findings:** Gate 1: L5/L6/L7 `0-Plateau` (`79.7%`/`41.4%`/`69.1%`); Gate 2: `WHT K4V2` (`KL 0.0115–0.0259`) beats `QKLT-K32` (`0.0812–0.4425`) `8/8` (`NO_GO_KEEP_K4V2`); Gate 3: `R-QKLT` `14B ×16` `93.4–99.6%` mean recall (`Worst-Q 27.8–149.3×`); Gate 4: `39/128` sharp heads calibrated (`α_h ∈ [1.000, 2.001]`); Gate 6: `231,280` real MoE windows confirm `90.7–96.7%` cold `m_e<=3` at `M=4..8` (`U(4)=28.19, U(7)=41.83, U(8)=45.83`).
- **Empirical Spike Kill Additions (`2026-12-24`):** Narmer Tier-1 Well-Merging (`KILL 8/8` on real Core-v6 `CV6DUMP1`: `16–33×` worse KL at 4×, needle absorbed in 7/8 layers); Periscope `arXiv:2610.04047` (`KILL`: `13.4 min` @ `1M` vs ~`10 min` native, `1.5–2.9 h` @ `8M`).

### `Core v6` Live Silicon Snapshot — Wave-6 / Wave-7 (`d2a2da4`, 2026-12-24) `[M]` & `[C]` on `:4481`

- **Gates (`d2a2da4`, RX 7900 XTX `gfx1100`, ROCm 10.3) `[M]`:** **`479/479` RX 7900 XTX GPU parity PASS** (incl. `W6-1` dynamic pos top-K & `W7-1` `EDEN-unbiased` bit-exact pack + `<1e-4` attention parity across `M=1/4/16`, dense/sparse/Split-KV) + **`76/76` (`100%`) CPU CTests PASS**.
- **Live `NEFON_KV_EDEN_UNBIASED=1` (`W7-1`) Real-Silicon A/B (`41,689`-tok Mixed NIAH `COBALT-ANCHOR-73915 / 67.8 C`) `[M]`:** **`0.0 MiB`** extra VRAM (`24,158.8 / 24,516.8 MiB`, `358.0 MiB` free), **`100%`** exact NIAH recall, `41.7K` Decode **`134.5 → 164.5 tok/s` (`+22.3%` faster)**, Short Math **`150.2 → 300.0 tok/s`**, and real `679 MB` `Core v6` `CV6DUMP1` 8-layer audit: **`KL -34.0%` (`0.0238 → 0.0157`)**, **`Out-L2 -32.0%` (`0.1718 → 0.1169`)**.
- **Live Loop & Parser Fixes (`W5B` + `W5C` + `W5D`) `[M]`:** `Base native low` (`50` DE+EN tasks, independent `Modell` suite): **`54% → 74.0%` (`+20 pp`)**, **`coding_patch 100% (10/10)`**, **`1.75×`** faster than `high`; `Base native high`: **`54% → 66.0%` (`+12 pp`)**. Universal `[THINK]` Loop Shield: short exact `<60` tok (`48` tok trigger), digit-cycles `"818181..."` (`30–54` tok), medium `P<=128` (`4×`), sliding `16`-gram `>=5×` (paraphrased loops), multi-slot inline ordinals (`107 Element 107...`), and `[TOOL_CALLS]` implicit `[/THINK]` transition across stream/non-stream/FloodGuard.
- **Live Ops & CLM Tier-2 (`W6-2`, `W7-5`, `W7-6`, `W7-2`) `[M]`:** `--clm-cold-path workspaces_dev_ai_cai_cold.clm` LIVE (`tier2 = 4,741,854` NFPCK-v2 records from `32,675` clean files in `E:\DEV`+`E:\AI`+`C:\AI`, `0` secrets, `--verify 39,548 OK, 0 FAILED`); native `INT8` LoRA loader (`nemochonk_lora_int8_v1`, `int8_per_rank` & `sensitivity_sliced_int8`); `ThinkBrake` live in `timings`; upstream ops endpoints (`/v1/tokenize`, `/api/queue`, `/api/logs`).
- **Core-v7 & `8M` Verified Building Blocks (`[C]` in `d2a2da4`):**
  - `W7-7` ROCm 10.3 `gfx1100` `K1s_int8` (`sudot4` `40` VGPR, `wmma_iu8` `62` VGPR) + 1-Dispatch `6/5/4 lm_head` (`32` VGPR), all `0/0` spills, `16` waves/SIMD, `DLC=1` MALL bypass (**`-214 MiB` VRAM unlock**).
  - `W7-8` `SpecFork-GDP` (`0 MiB` extra VRAM, `1.42M` ASan assertions, `+12.15%` hard-fork gain, `TVD=0.0027`).
  - `W7-9` Unified `1M→8M` Runtime Pipeline (`547.19 MiB <= 600 MiB` VRAM, `12.25 GiB` DDR5, `73.2%` PCIe dedup, `93.4%` Hot-KV hit rate).
  - `W7-10` `Superblock-4096` MoE sorter (`70.45% → 93.57%` WMMA in `0.249 ms`) + `DIG-MTP -72 MiB` + `WorkstationPreflightDoctor`.

### `Core v6` / `Core v7` Engine Snapshot — Wave-7E / 7F / 7G (`daa3574..a2cffbf`, 2026-12-24) `[C]` & `[M]`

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

## Supported Model Families (Single Binary)

`megaslot-serve` auto-detects the model family directly from the checkpoint directory:

| Model Family | Format | Key Features | Weights on Hugging Face |
| :--- | :---: | :--- | :--- |
| **NemoChonk-Nano-95B-A7B** *(flagship 24 GB Core)* | **EXL3-v5 `2.13 bpw`** (`22.98 GiB`), **Half-Bit EXL3 `1.5/2.5/3.5 bpw`**, or native `MXFP4` (`58.98 GiB`) | 32× GDP-H3 + 8× NoPE-DSA, Per-Layer Narrowing (`-396 MiB`), Lingotrim `147K`, `FastMTP-v5-208`, `EVICT` planner, `.clm` suffix memory, **256K** Phase-4A KV + NVMe prefix cache, opt-in `--decensor`, phase-gated `--lora-runtime` | [**Swift-NemoChonk-95B-v5-EXL3-2.1bpw**](https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw) *(100% 24 GB VRAM)* · [Official Base MXFP4](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| **Qwen4-35B-A3B** | EXL3 `4.0 bpw` (`~30 GB`) | Hybrid GDN + QSA + 256-expert MoE + PLE, PHOTON-DSA v2, KVarN KV (`k4v2`/`k4v4`), DFly2 / DFlash-2 / Native MTP, PEFT LoRA, Vision/Video, `--max-batch 1..8` | [Base EXL3 4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw) · [Swift-Heretic EXL3 4.08bpw](https://huggingface.co/hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw) · [PHOTON + DFly2 Adapters](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4bpw-HyperFold) |
| **Qwen3.8-Flash-Next 176B** | GGUF (`IQ3_XXS`–`Q8_0`) | 19 native GGML quant kernels, 3-tier VRAM/RAM/NVMe MoE offload (`--moe-ram-gib`), KVarN KV, PHOTON, Vision `--mmproj`, hybrid GGUF drafters (`--draft-model`), batching | Any standard Qwen3.8-Flash-Next 176B GGUF + `mmproj` |
| **Inkling-2-Mini** | EXL3 `4.0 bpw` / GGUF | 48-pass Looped MoE, Quest / KVarN KV, PHOTON `C=4`, D-Spark / DFlash-2 tree verify, continuous batching | [Inkling-2-Mini EXL3 4.0bpw](https://huggingface.co/catonooka/Inkling-2-Mini-Unbound-EXL3-4.0bpw-h8-Fuego-Logits) |

---

## 60-Second Quick Start (`Swift-NemoChonk-95B-v5` on 1× 24 GB GPU)

### 1. Build `megaslot-serve`

Requires CMake `>= 3.24`, C++20 (`g++`/`clang++`), `libpcre2-dev`, `pkg-config`, and AMD ROCm/HIP or NVIDIA CUDA `>= 12.4`.

```bash
git clone https://github.com/BenjaminHornung/MegaSlot.git
cd MegaSlot/nefon

# AMD ROCm / HIP (gfx1100 = RX 7900 XTX, gfx1150 = Radeon 890M APU, gfx1200 = RDNA4)
cmake -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DMEGASLOT_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip -j$(nproc)

# NVIDIA CUDA (sm_86 = RTX 3090/3090 Ti, sm_89 = RTX 4090, sm_120 = RTX 5090)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j$(nproc)
```

This produces `./megaslot-serve` (plus a backward-compatible `./nefon-serve` alias).

### 2. Download Weights (`22.98 GiB`, 100% VRAM-Resident)

```bash
hf download hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw \
  --local-dir ./models/Swift-NemoChonk-95B-v5-EXL3
```

### 3. Boot the Console (256K Context + `TurboChip v2` + SNES Web UI v4)

```bash
./build-hip/megaslot-serve \
  --model ./models/Swift-NemoChonk-95B-v5-EXL3 \
  --vram-arena-mib 23300 \
  --kv-cache k4v2 \
  --max-context 262144 \
  --mtp --draft-k 3 --verify-k-max 6 \
  --clm-path ./cache/swift_v5.clm \
  --prefix-spill-dir ./cache/prefix_nvme \
  --living-core-dir ./data/living_core \
  --host 127.0.0.1 --port 4481
```

- **Console Desk (Tab 1):** `http://127.0.0.1:4481/`
- **2nd-Monitor `pi` Cockpit (Tab 2):** `http://127.0.0.1:4481/?mode=monitor2`
- **Living Core & Training (Tab 3):** `http://127.0.0.1:4481/?tab=living` *(add `--living-core-readonly` to lock out writes)*
- **Interactive Demo Preview:** `http://127.0.0.1:4481/?demo=1`
- **Bearer Auth (optional):** `MEGASLOT_API_KEY="your-secret"` protects `/v1/*` and `/api/*` while keeping `/health` open.

Connect **Claude Code** directly via the native Anthropic Messages API (zero proxy):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:4481",
    "ANTHROPIC_AUTH_TOKEN": "local-megaslot",
    "ANTHROPIC_MODEL": "Swift-NemoChonk-95B-v5-EXL3"
  }
}
```

### 4. 1-Click Daily Launcher & Optional MegaSlot Studio (`:4482`)

On Windows + WSL2, launch the full stack in one command (PowerShell 5.1 & 7+; auto-detects `Core-v6` & `Swift-v5` and starts `win_gpu_telemetry_bridge.py` + `megaslot-serve` + `studio/megaslot_studio.py`):

```powershell
.\scripts\start_megaslot.ps1 -Studio
# Optional toggles: -NoStudio  -NoGpuBridge  -NoMslotCache  -WatchRepo <dir>  -Monitor2  -DryRun
```

- **Feed live git diffs or watched files to `.clm`:** `python scripts/megaslot_clm_sync.py --git-diff` (or `--watch`).
- **[MegaSlot Studio (`studio/`, `:4482`)](docs/wiki/MegaSlot-Studio-Chat.md):** Optional, 100%-offline local pixel chat cockpit (`0 MiB` VRAM, pure Python 3 stdlib + SQLite WAL/FTS5, vendored `markdown-it@14.1.0` / `DOMPurify@3.2.6` / `KaTeX@0.16.22` / `highlight.js@11.11.1` / `mermaid@11.4.1` strict + pure-SVG Pixel CRT ` ```chart `). Includes separate `[THINK]` tail, collapsible `[WEB LIVE]` tool groups, attachments + lightbox, zero-cache-break effort (`NONE ↔ LOW ↔ HIGH ↔ MAX ↔ PERSIST`), 2-click armed `[REWIND]` & byte-exact `[BRANCH]`, 4-tier trust matrix + 5-level `blob_taint` anti-laundering + secret redaction, DuckDuckGo / allowlisted TinyFish MCP + SSRF image proxy, and Stage M3 async APEC compaction (`chat_recall`, `memory_recall`). Disable components anytime with `-NoStudio`, `--no-mcp`, or `--no-compaction`.

> Want to run **Qwen4-35B-A3B** with PHOTON-DSA v2 + DFly2 instead? See [nefon/README.md](nefon/README.md) for the complete Qwen4 Quickstart, Prefill Profiles (Levels 1–4), and multi-turn reuse guide.

---

## MegaSlot Wiki & Documentation Map

Full technical guides live in [`docs/wiki/`](docs/wiki/Home.md) (and mirror cleanly into the GitHub Wiki tab via [`scripts/sync_github_wiki.sh`](scripts/sync_github_wiki.sh)):

- **[Wiki Home](docs/wiki/Home.md)** — 4-layer console model & full guide index
- **[Retro Console Web UI (SNES Studio v4.1)](docs/wiki/Retro-Console-Web-UI.md)** — 5-entry rail (incl. live `STUDIO CHAT` link), `slot0` bar, stepped pixel micro-animations (`prefers-reduced-motion`), `1440p AUTO` scaling, `GPU SILICON LIVE` + Windows/WSL2 bridge, `PREFIX_BUST` X-Ray, `[✂ ABORT]`/`[⚡ FORCE </THINK>]`, `/api/ui-snapshot` + 4-viewer `10 Hz` SSE (`cached_stats()`), live `POST /api/config`, Daily Savings Ledger & `/v1/living-core/*`
- **[MegaSlot Studio Chat (`studio/`, `:4482`)](docs/wiki/MegaSlot-Studio-Chat.md)** — Optional 100%-offline local pixel chat cockpit: SQLite WAL/FTS5, vendored rich-text + ` ```chart `, zero-cache-break effort (`96.7%–99.6%` hit, `0` think on `NONE`), armed `[REWIND]` & `[BRANCH]` (`99.0%` hit), 4-tier trust + 5-level taint, DuckDuckGo/TinyFish MCP + SSRF proxy, and Stage M3 APEC compaction (`97.50%` T4 gate)
- **[Build Your Own Cartridges (Community Cookbook)](docs/wiki/Build-Your-Own-Cartridges.md)** — 100% generic guide to build `0 MiB` MemCards, `Slot 1` Living Core `Δ_t` adapters (via `living_core_triage.py`), and `Slot 2` Domain Cartridges from your own docs, agent sessions, or public MIT/Apache-2.0 datasets
- **[Architecture](docs/wiki/Architecture.md)** — Static GPU Arena, `.mslot` fast boot, EXL3-v5 mixed-BPW + **Half-Bit EXL3 (`1.5/2.5/3.5 bpw`)**, 3-Slot Runtime-LoRA (`128 MiB` hot-pool), `992..995` & Token-34 masks, `cached_stats()`, Per-Layer Narrowing, Lingotrim `147K`, `GDP-H3` + `NoPE-DSA`, Double-Buffered `SafetensorsLoader`
- **[Quickstart: NemoChonk-95B (24 GB / 256K)](docs/wiki/Quickstart-NemoChonk-95B.md)** — Build, download, launch, reasoning efforts (`none`/`low`/`high`/`max`/`persistent`)
- **[TurboChip Speculative Decoding & `.clm` Memory](docs/wiki/TurboChip-Speculative-Decoding.md)** — Cold vs. Warm TurboChip, `FastMTP-v5-208`, `EVICT` planner, opt-in `TurboChip v3` + `[mtp-prof]`, workspace `.clm` hunk ingest (`427.6 t/s`), live `POST /api/config` tier switching, `--lora-pinned`
- **[256K Long Context & Persistent NVMe Prefix Cache](docs/wiki/Long-Context-256K-and-Prefix-Cache.md)** — Phase-4A host-mapped KV, WHT-128 INT4 indexer, **`.mslot` fast boot (`6.46×–8.35×`)**, **Big↔Big switching (`35K↔35K` / `71K↔71K`)**, Sprint B 7 patches, 8K checkpoint ladder, whole-session SSD limit, `ResidentMap + 4× ParkedSession` & `/api/warm` `EffortLog` + `PriorityTurnGate`
- **[RX 7900 XTX & Single-GPU Benchmarks](docs/wiki/Benchmarks-RX-7900-XTX.md)** — Complete Pillars #1–#4, Sprint A/B/C tables, 6-suite Test Matrix (`0` failures), paired Base `MXFP4` vs. `Swift-v5-EXL3`, Needle gates (`37/37`), Tool-Calling (`60/60`), & Post-`Core v6` roadmap
- **[CLI & Environment Flags Reference](docs/wiki/CLI-and-Environment-Flags.md)** — Complete `megaslot-serve` flags (incl. `--mslot-cache`, `--lora-slot0/1`, `--no-web-ui`, `--studio-url`), HTTP endpoints (`GET/POST /api/slot0`), scripts & `MEGASLOT_*` / `NEFON_*` environment registry (`267` registered)
- **[Troubleshooting (ROCm, HIP, WSL2 & 24 GB VRAM)](docs/wiki/Troubleshooting-ROCm-WSL2.md)** — Device ordinals, ROCm 10.3/7.2 libs, VRAM tuning, and `Swift-v5` think budgets

> **Honest Opt-In Defaults & Limitations:** `NEFON_TURBOCHIP_V3=0` & `NEFON_NEMOCHONK_SPEC_ALWAYS_D0=0` (legacy scheduling won live RX 7900 XTX A/B: `200.94 / 208.56` vs. `194.32 / 202.25 wtd tok/s`), `NEFON_LORA_SINGLE_PASS=0` (superseded by live Block-1C `NEFON_LORA_QKV_2STAGE=1` + Block-1D `NEFON_LORA_VEC4=1` / `NEFON_LORA_FUSED_CLAMPED_RELU2=1`), `NEFON_MTP_TRUNK_SEEDED_UNION=0` (opt-in), `.mslot` fast boot is bypassed while `--lora-slot0`/`--lora-slot1`/`--lora-runtime` is active, `MEGASLOT_EFFORT_SWITCH_MODE=exact` (legacy default; Studio `Core v6` verifies `cap`+Token-34 on `NONE` + `append` on `LOW..PERSIST` at `96.7%–99.6%` hit), `MEGASLOT_GUEST_PREEMPT=0` (mid-decode bypass disabled), and `MEGASLOT_DSA_IDX_SPLIT_HIST=0` (faster on RX 7900 XTX). `Page-BALSA-64`, `Block-WY GDP-H3`, and `Selective Slow-Head CDER` passed the `436/436` 2-pass GPU gate and stay opt-in (`=0` default); `NEFON_MOE_SHEXP_PARALLEL_DAG=0` stays off pending a ROCm 7.2 scratch fix. Explicit kills never re-introduced: naive `MC-DSA` Jensen, uniform `CDER`, fixed `ENT-MATCH γ=2.30`, axis-aligned ellipsoid nesting, VOPD on ROCm 7.2 `gfx11`, cooperative `grid.sync()`, tiny diffusion sidecars, naive Ball-CCVS, Partial-Row-Fallback against full `lm_head`, Mid-Pass-Pruning, Multi-Tokenization Canonical FSM Jumps, and Backward Sherman-Morrison Rollback. Overnight Wave-4C/4D additions — opt-in defaults: `NEFON_DSA_PER_HEAD_ALPHA` (unset = `0`-ULP no-op), `NEFON_COREV6_AUDIT_DUMP` (graphs disabled while dumping), `NEFON_GDP_VGPR_FOLD=0`, `NEFON_FAST_APPLY_DRAFT=0`, `NEFON_TOMBSTONE_JOURNAL=0` (routes unwired), `NEFON_PERSISTENT_CONTENT_ANTI_LOOP` (default on in persist); new explicit kills: decode-time streaming E-value on self-generated tokens, QKLT for V, static Bayes mixture, logit-norm check in hybrid gate, Route-Aware Leaf Pruning, Two-Pass-Fovea, Subspace-Projection Erasure, Infinity Cache on cyclic weights (`0 %`), hot-tier-residency Door-2 deferral, bulk-SFT on weak teachers (curated strong-teacher Qwen4-Max/Kimi-K3 only on gaps), MTP v6 never overwritten. Wave-7E/7F/7G additions (`daa3574..a2cffbf`) — opt-in defaults: `NEFON_MTP_ADAPTIVE_K=0`, `NEFON_INFGRAM_DRAFTER=0`, `NEFON_MTP_DIG_WINDOW`, `NEFON_LORA_INT8_DEVICE`; explicit Paket #7 kills: unconditional `SpecFork (1+(3,3))` (beaten by adaptive chains under real `U(M)`), `had_k=16` on heavy tails (`+5.2..6.7 %` MSE → keep `H_in=128` on `w2`), naive spherical `E_8-3.5b` on sharp heads (`2.02×` MSE vs `K4-LM`).

---

## Best Recorded Speeds by GPU

### NemoChonk-Nano-95B-A7B (`megaslot-serve`, 1× 24 GB GPU)

| GPU | Model & Config | Cold Prefill | Cold Decode (`M=1` / `FastMTP`) | Warm Decode (`.clm`, `cached=0`) | Long-Context & Reasoning Gates |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AMD RX 7900 XTX** (24 GB, `gfx1100`, ROCm 10.3) | **`Swift-v5-EXL3`** (`2.13 bpw`, `100%` VRAM, `k4v2`, `256K`) | **3,005 tok/s** (64K) · **2,560 tok/s** (252K) | **143.2 tok/s** (`M=1`) · **200.3 tok/s** (`T1`) · **203.3 tok/s** (`T2-Cold`) | **296.8 mean / 407.5 peak tok/s** (`77.3%` acc) | **37/37** Needle (`32K–252K`) · **12/12** `high` (`6.04×` vs Base) |
| **AMD RX 7900 XTX** (24 GB + 64 GB DDR5) | Official Base `MXFP4` (`58.98 GiB`, `37%` VRAM + `--moe-ram-gib 48`) | — | **21.8 tok/s** (`Test-C`) · **27.8–38.0 tok/s** (`low`/`high`/`max`) | — | Reference (`6.04×` slower `high`, `12×–16.2×` slower `Test-C`) |

### Qwen4-35B-A3B EXL3 4.0bpw (`megaslot-serve`)

| GPU | Backend | Config / Power Limit | Best Cold Prefill (PHOTON) | Best Lossless Prefill | Best Decode (Code / Tree Spec) | Best Decode (Prose / General / Batch) | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`, 96 CUs) | ROCm / HIP | PHOTON + KVarN K4V4/K4V2 + DFlash-2 / MTP `k=3` | **19,845 tok/s** (142.6K, 6/6 Needle) | **6,895.5 tok/s** (255K, K4V2, 36.4s) | **265.8 tok/s** (MTP `k=3`, incl. rank-32 LoRA) / **220.0 tok/s** (DFlash-2 tree) | **135.8 tok/s** M=1 / **555.2 tok/s** B=8 GPU (**403.9** SSE) / **146.6 tok/s** 4×35K agents | [PR #15](https://github.com/catonooka/nefon/pull/15), [#18](https://github.com/catonooka/nefon/pull/18)–[#21](https://github.com/catonooka/nefon/pull/21) |
| **NVIDIA RTX 3090 Ti** (24 GB, `sm_86`) | CUDA | 350 W, PHOTON-DSA + DFly2 | **14,419 tok/s** (174K) | **~5,500–5,800 tok/s** (52K–137K) | **291.1 tok/s** (252–291) | **191.5 tok/s** (174–191) | [Report](reports/rtx3090ti-tr-pro-5975wx/README.md) ([PR #13](https://github.com/catonooka/nefon/pull/13)) |
| **NVIDIA RTX 3090** (24 GB, `sm_86`) | CUDA | PHOTON-DSA + DFly2 | **11,750 tok/s** (205K) | **3,540 tok/s** (57.6K) | **256.3 tok/s** (mean 190.8) | **145.7 tok/s** (137K agent) | [PR #8](https://github.com/catonooka/nefon/pull/8), [PR #6](https://github.com/catonooka/nefon/pull/6), [PR #1](https://github.com/catonooka/nefon/pull/1) |
| **AMD Radeon 890M** (Ryzen AI 9 HX 370, `gfx1150`, UMA) | ROCm / HIP | PHOTON-DSA-Fast + DFlash-2 + KVarN K4V4 | **1,553.6 tok/s** (up to 46.2K, 1M KV cap) | **486.3 tok/s** (4K) | **23.8 tok/s** (DFlash-2 greedy) | **30.1 tok/s** (DFlash-2 thinking; 19.7–23.3 long ctx) | [PR #9](https://github.com/catonooka/nefon/pull/9), [#10](https://github.com/catonooka/nefon/pull/10), [#12](https://github.com/catonooka/nefon/pull/12), [#15](https://github.com/catonooka/nefon/pull/15) |

### Qwen3.8-Flash-Next 176B GGUF (`qwen4exp`) & Inkling-2-Mini

| Model / GPU | Config | Best Cold Prefill (PHOTON) | Best Lossless Prefill | Best Decode | Source |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Qwen3.8-176B** — RX 7900 XTX (`24 GB + 62 GiB RAM`) | `IQ3_XXS` (75.8 GB), K4V4/K4V2 + PHOTON | **10,300 tok/s** (245K, 6/6 Needle) | **1,891 tok/s** (8K) | **75 tok/s** M=1 · **123 tok/s** spec · **76.3 tok/s** B=4 | [PR #16](https://github.com/catonooka/nefon/pull/16) |
| **Inkling-2-Mini** — RX 7900 XTX (`24 GB`) | EXL3 4.0bpw + Quest / K4V4 + D-Spark tree | **12,390 tok/s** (158K) | **4,027 tok/s** (158K Quest) | **191.5 tok/s** tree · **374.2 tok/s** B=8 GPU | [PR #15](https://github.com/catonooka/nefon/pull/15) |

---

## Repository Map

> Coding agents: read [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) before modifying kernels or opening PRs.

```text
nefon/                       Active C++20/CUDA/HIP engine (builds `megaslot-serve` + `nefon-serve` alias)
  CMakeLists.txt             Build config (CUDA default, -DMEGASLOT_USE_HIP=ON for AMD ROCm)
  README.md                  Engine CLI reference, prefill profiles (Levels 1-4), API examples & metrics
  include/
    web_ui.hpp               Embedded 5-entry SNES Studio Console v4.1 HTML/CSS/JS (zero external assets)
    mslot_arena_cache.hpp      .mslot hashed GPU-arena fast-boot cache (NMGSLOT1, BLAKE3-256 Merkle)
    live_session_monitor.hpp Bounded thread-safe live `pi`/Claude Code observer + 4 drift circuit breakers
    living_core_api.hpp      Living Core status aggregator + atomic pending_action.json command queue
    exl3_format.hpp          Shared EXL3 integer + half-bit (1.5/2.5/3.5 bpw) tile geometry helpers
    gpu_telemetry.hpp        Cross-platform GPU silicon sensors (Linux sysfs, NVML, Windows/WSL2 ADL2 bridge)
    serve_cli.hpp            Unified CLI parser & settings_registry.hpp (MEGASLOT_*/NEFON_* flags)
    nemochonk_stream_index.hpp  Block-2 fixed 8 MiB StreamIndex & >599K safe decode sizing
    nemochonk_exact_union.hpp   Block-3 Exact Union Verify (M<=11) & MTP trunk-seeded union core
    nemochonk_wbalsa.hpp     Block-4A W-BALSA-38 / RQ-BALSA-28 / Page-BALSA / GVR math core
    nemochonk_opdiag_shadow.hpp P2-A OP-Diag EXL3 FP32-base-shadow hot-swap engine
    nemochonk_session_scheduler.hpp P2-C HotSlotPool, ToolWaitArbitrator & HybridCowPrefixTree
    hip_compat/              RDNA3/4 HIP compatibility layer & kernels
  csrc/
    nemochonk/               Native NemoChonk-95B engine (GDP-H3, NoPE-DSA, EXL3-v5 + half-bit, FastMTP, EVICT, .clm, decensor)
    runtime/                 HyperFoldEngine, StaticGpuArena, Double-Buffered SafetensorsLoader, PrefixRing, NVMe disk spill
    attention/               QSA sparse attention + LoRA, GatedDeltaNet, PLE Engram, Tier-2 KV
    exl3_sm86/               EXL3 trellis prefill GEMM (incl. 1.5/2.5/3.5 bpw), MoE verify, WMMA 4x unroll, WHT-128
    photon/                  Post-L2 PHOTON chunker and adapter loader
    spec_decode/             Sampler, Native MTP drafter, DFly2 graph runner
    inkling2/                Native Inkling-2-Mini 48-pass Looped MoE engine + D-Spark/DFlash-2
    qwen4exp/                Native Qwen3.8-Flash-Next 176B GGUF engine + 3-tier MoE offload
    multimodal/              Vision tower & video ingestion
    tokenizer/               Tekken v15 & Qwen4 tiktoken/PCRE2 tokenizers & chat/tool encoders
    server/                  OpenAI + Anthropic HTTP/SSE server, auth/CORS, /api/live-session, /v1/living-core/*
  tests/                     CTest suites (CPU + GPU parity, test_exl3_half_bit_parity, test_megaslot_ui_api, EVICT, .clm, spill, NT)
studio/                      Optional MegaSlot Studio (:4482) — pure stdlib + SQLite WAL/FTS5 + offline vendored UI
docs/
  assets/                    Retro SNES SVG banner & authentic 1440x900 shipping Web UI screenshots
  wiki/                      Full MegaSlot Wiki (incl. MegaSlot-Studio-Chat, Build-Your-Own-Cartridges, Web UI v4.1, Benchmarks)
scripts/
  start_megaslot.ps1         1-click Windows/WSL2 launcher (PowerShell 5.1 & 7+, auto-detects Core-v6 / Swift-v5)
  megaslot_clm_sync.py       Git-diff / live-watch workspace hunk sync into POST /v1/clm/ingest_workspace
  win_gpu_telemetry_bridge.py Zero-dependency Windows AMD ADL2 PMLog telemetry bridge for WSL2
  sync_github_wiki.sh        One-command mirror from docs/wiki/ into GitHub Wiki (with automatic asset URL rewrite)
ROADMAP.md                   Tracked architecture & experiment roadmap
CONTRIBUTING.md              PR rules & mandatory quality gates
AGENTS.md                    Quick-reference invariants & commands for AI coding agents
reports/                     Community single-GPU hardware benchmark reports
```

Run the weight-free test suite after any build:

```bash
ctest --test-dir nefon/build-hip --output-on-failure -LE model
```

---

## Contributors & Upstream Lineage

MegaSlot builds directly on **[catonooka/nefon](https://github.com/catonooka/nefon)** and preserves full credit to every upstream author and contributor:

| Contributor | GitHub | Key Contributions |
| :--- | :--- | :--- |
| **Benjamin Hornung** | [@BenjaminHornung](https://github.com/BenjaminHornung) | **MegaSlot** single-box architecture, **SNES Studio Console Web UI v4** (`LiveSessionMonitor`, `LivingCoreApi`, 4 drift circuit breakers), **Native Half-Bit EXL3 (`1.5/2.5/3.5 bpw`)**, & **NemoChonk-Nano-95B-A7B** native engine (EXL3-v5 mixed-BPW + Per-Layer Dead-Neuron Narrowing + Lingotrim `147K`, `Swift-NemoChonk-95B-v5-EXL3`, `FastMTP-v5-208`, `TurboChip v2` `EVICT` cost planner & `.clm` suffix sidecar, Phase-4A `256K` host-mapped KV + WHT-128 INT4 indexer, Phase-3B fingerprinted NVMe prefix cache, RDNA3 `slc+dlc` nontemporal weight loads, opt-in `--decensor`, WSL2 DXG dense-DSA flush fix); plus upstream Qwen4 HIP RDNA3/4 WMMA/QSA/GDN/MTP fusions, PEFT QSA & Shared-Expert LoRA, `STATETIER` INT8 imprints, `NanoSpec` MTP, `Swift-Heretic EXL3 4.08bpw`, and upstream PRs [#17–#77](https://github.com/catonooka/nefon/pulls?q=author%3ABenjaminHornung) |
| **Cato Nooka** | [@catonooka](https://github.com/catonooka) | Original `nefon` creator & maintainer; native CUDA EXL3 engine, Qwen4-35B-A3B & Qwen3.8-27B EXL3 4.0bpw quantizations, PHOTON v3 & DFly2 adapters, PHOTON-DSA v2, Hermes tool-calling parity |
| **Alexander Bokovoy** | [@abbra](https://github.com/abbra) | AMD ROCm/HIP backend (`gfx1100`/`gfx1150`), native DFlash-2 & D-Spark tree drafters, Inkling-2-Mini engine, Qwen3.8-Flash-Next 176B GGUF engine (`qwen4exp`, 19 GGML quant kernels, 3-tier offload, Vision `mmproj`), KVarN KV (`k4v2`/`k4v4`), continuous batching (`--max-batch 1..8`), embedded Web UI & `/metrics` |
| **Yuriy Filatov** | [@yf](https://github.com/yf) | PHOTON PrefixRing caching, multimodal vision/video pipeline, L2/L3 NVMe prefix disk spill, 3-tier KV cache (`--min-vram`), PHOTON-LSA episodic memory bank & `/v1/memory/*`, CUDA `M > 8` rollback & graph OOM guards |
| **elderorb** | [@ElderOrb](https://github.com/ElderOrb) | Windows AMD ROCm/HIP backend port (`win_compat.hpp`, verified on Radeon 8060S `gfx1151`) |
| **Tai** | [@taiveo3au-netizen](https://github.com/taiveo3au-netizen) | 1× RTX 3090 Ti / Threadripper PRO 5975WX community hardware report |

## Credits & License

- **[turboderp / exllamav3](https://github.com/turboderp/exllamav3)** — EXL3 `mul1` trellis quantization format (integer & half-bit `1.5/2.5/3.5 bpw`) and WHT-128 Hadamard specifications.
- **Mistral AI** — `NemoChonk-Nano-95B-A7B-Preview` hybrid GDP-H3 + NoPE-DSA + Latent-MoE architecture and Tekken v15 tokenizer.
- **Qwen Team (Alibaba Cloud)** — Qwen4-35B-A3B, Qwen3.8-Flash-Next 176B, and Qwen3.8-27B architectures.
- **Fujitsu / PHOTON**, **Tencent DSpine / AngelSlim**, **z-lab DFlash**, **Flash Linear Attention**, **Leviathan et al.**, **Xiao et al.**, **Fu et al.**, and vendored MIT libraries (`cpp-httplib`, `nlohmann/json`, `BLAKE3`, `PCRE2`).

**License:** MIT — see [LICENSE](LICENSE). No model weights or adapter binaries are included in this repository.
