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

`megaslot-serve` embeds a **zero-dependency, single-binary Retro SNES Studio Console (`v4.1`)** directly at `http://127.0.0.1:4481/` (zero CDN, zero external JS/CSS, zero GPU overhead). Now with **`1440p AUTO` proportional scaling** (`135% @ 2560×1440`), **live prefill `tok/s · % · ETA`**, prominent **`GPU SILICON LIVE` sensor telemetry** (Linux AMD `sysfs`, NVIDIA `NVML`, Windows/WSL2 AMD `ADL2` bridge via [`scripts/win_gpu_telemetry_bridge.py`](scripts/win_gpu_telemetry_bridge.py)), **3-line live-tail CRT blocks + `AUTO-SCROLL`**, **`PREFIX_BUST` X-Ray**, **`[✂ ABORT]` (`73.5 ms`) & `[⚡ FORCE </THINK>]` (`41.3–43.6 ms`)**, unified **`/api/ui-snapshot` + 4-viewer `10 Hz` SSE** (`+0.42%` @ `T1`, `-0.18%` noise floor @ `T2 Warm`, `0` HIP capture errors), live **`POST /api/config` + SSD Cache Limit dry-run preview**, **Daily Savings Ledger**, and **anti-smuggling security hardening**.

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
| **1. `Core`** *(Frozen Base)* | Immutable high-fidelity compressed base model (`Swift-NemoChonk-95B-v5-EXL3`, `Qwen4-35B-A3B`, `Qwen3.8-176B`, `Inkling-2-Mini`) — now with native **Half-Bit EXL3 (`1.5 / 2.5 / 3.5 bpw`, `mul1`)** ready for `Core v6` | **`19.81 GiB`** experts + **`2.05 GiB`** backbone = **`100%` VRAM** on 1× 24 GB GPU | **Production** |
| **2. `TurboChip`** *(Lossless Speed)* | **100% lossless** speculative acceleration: bundled `FastMTP-v5-208` + `EVICT` online cost planner + 2-tier `.clm` suffix memory + persistent NVMe prefix cache (`--prefix-spill-dir`) | `465 MiB` VRAM (`FastMTP`) + DDR5/NVMe | **Production** (`143 → 200–408 tok/s`) |
| **3. `MemCard`** *(Zero-VRAM Knowledge)* | Pure DDR5/NVMe version-tagged knowledge & documentation banks (`dev_docs`, `ui_tokens`, `wiki_core_50k`) — instant updates, `0` weight drift | **`0 MiB` VRAM** | **Active (`mid_turn_append`)** |
| **4. `Cartridge`** *(Strict 2-Slot Skills)* | **Slot 1 (Always-On):** `Δ_t` Pure Thinking (`Core_t = Core_0 + Δ_t`, trained fresh from `Core_0`) · **Slot 2 (On-Demand Auto-Routed):** Software/Agentic, Pure UI, Pure 3D (`--lora-runtime`) | **`~15–35 MiB`** BF16 runtime LoRA (`0` base experts evicted) | **Runtime LoRA Live / `LoopCart` Roadmap** |

---

## Headline Numbers (Single 24 GB GPU)

| Capability | Measured Result | Hardware / Model Path |
| :--- | :--- | :--- |
| **95B MoE 100% in 24 GB VRAM (`Swift-v5-EXL3`)** | **`200.0 tok/s`** cold (`T1`) · **`394.4–499 tok/s`** warm (`.clm`) · **`427.6 tok/s`** workspace `.clm` ingest (`1.80×` vs cold, `3.02×` vs `T0`) | 1× RX 7900 XTX (`12,752/12,752` experts in VRAM, `0 MiB` offload) |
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

> Want to run **Qwen4-35B-A3B** with PHOTON-DSA v2 + DFly2 instead? See [nefon/README.md](nefon/README.md) for the complete Qwen4 Quickstart, Prefill Profiles (Levels 1–4), and multi-turn reuse guide.

---

## MegaSlot Wiki & Documentation Map

Full technical guides live in [`docs/wiki/`](docs/wiki/Home.md) (and mirror cleanly into the GitHub Wiki tab via [`scripts/sync_github_wiki.sh`](scripts/sync_github_wiki.sh)):

- **[Wiki Home](docs/wiki/Home.md)** — 4-layer console model & full guide index
- **[Retro Console Web UI (SNES Studio v4.1)](docs/wiki/Retro-Console-Web-UI.md)** — All 4 tabs, `1440p AUTO` scaling, `GPU SILICON LIVE` + Windows/WSL2 bridge, `PREFIX_BUST` X-Ray, `[✂ ABORT]`/`[⚡ FORCE </THINK>]`, `/api/ui-snapshot` + 4-viewer `10 Hz` SSE, live `POST /api/config`, Daily Savings Ledger & `/v1/living-core/*`
- **[Build Your Own Cartridges (Community Cookbook)](docs/wiki/Build-Your-Own-Cartridges.md)** — 100% generic guide to build `0 MiB` MemCards, `Slot 1` Living Core `Δ_t` adapters (via `living_core_triage.py`), and `Slot 2` Domain Cartridges from your own docs, agent sessions, or public MIT/Apache-2.0 datasets
- **[Architecture](docs/wiki/Architecture.md)** — Static GPU Arena, EXL3-v5 mixed-BPW + **Half-Bit EXL3 (`1.5/2.5/3.5 bpw`)**, Per-Layer Narrowing, Lingotrim `147K`, `GDP-H3` + `NoPE-DSA`, Double-Buffered `SafetensorsLoader`
- **[Quickstart: NemoChonk-95B (24 GB / 256K)](docs/wiki/Quickstart-NemoChonk-95B.md)** — Build, download, launch, reasoning efforts (`none`/`low`/`high`/`max`/`persistent`)
- **[TurboChip Speculative Decoding & `.clm` Memory](docs/wiki/TurboChip-Speculative-Decoding.md)** — Cold vs. Warm TurboChip, `FastMTP-v5-208`, `EVICT` planner, workspace `.clm` hunk ingest (`427.6 t/s`), live `POST /api/config` tier switching, `--lora-pinned`
- **[256K Long Context & Persistent NVMe Prefix Cache](docs/wiki/Long-Context-256K-and-Prefix-Cache.md)** — Phase-4A host-mapped KV, WHT-128 INT4 indexer, Sprint B 7 patches, 8K checkpoint ladder, whole-session SSD limit, `ResidentMap + 4× ParkedSession` & `EffortLog`
- **[RX 7900 XTX & Single-GPU Benchmarks](docs/wiki/Benchmarks-RX-7900-XTX.md)** — Complete Sprint A/B/C before-vs-after silicon tables, paired Base `MXFP4` vs. `Swift-v5-EXL3` numbers (`low`/`high`/`max`), Needle gates (`37/37`), Tool-Calling (`60/60`), Termination & Post-`Core v6` roadmap
- **[CLI & Environment Flags Reference](docs/wiki/CLI-and-Environment-Flags.md)** — Complete `megaslot-serve` flags, HTTP endpoints & `MEGASLOT_*` / `NEFON_*` environment registry (`251` registered)
- **[Troubleshooting (ROCm, HIP, WSL2 & 24 GB VRAM)](docs/wiki/Troubleshooting-ROCm-WSL2.md)** — Device ordinals, ROCm 10.3/7.2 libs, VRAM tuning, and `Swift-v5` think budgets

> **Honest Opt-In Defaults & Post-`Core v6` Roadmap:** `MEGASLOT_EFFORT_SWITCH_MODE=exact` (`append` opt-in), `MEGASLOT_GUEST_PREEMPT=0` (experimental opt-in — parity blocked on `>=1,120`-tok baseline non-determinism & `T1` `300`-tok guest divergence), and `MEGASLOT_DSA_IDX_SPLIT_HIST=0` (faster on RX 7900 XTX). Upcoming `Core v6` work focuses on length-bucketed Stage-1 effort tagging, Half-Bit EXL3 checkpoints, `LoopCart` Power Cartridges (`MAX_ACTIVE_LOOPERS=1`), long-prompt determinism, and standalone ROCm `RPATH` polish.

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
    web_ui.hpp               Embedded 4-Tab SNES Studio Console v4 HTML/CSS/JS (zero external assets)
    live_session_monitor.hpp Bounded thread-safe live `pi`/Claude Code observer + 4 drift circuit breakers
    living_core_api.hpp      Living Core status aggregator + atomic pending_action.json command queue
    exl3_format.hpp          Shared EXL3 integer + half-bit (1.5/2.5/3.5 bpw) tile geometry helpers
    gpu_telemetry.hpp        Cross-platform GPU silicon sensors (Linux sysfs, NVML, Windows/WSL2 ADL2 bridge)
    serve_cli.hpp            Unified CLI parser & settings_registry.hpp (251 MEGASLOT_*/NEFON_* flags)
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
docs/
  assets/                    Retro SNES SVG banner & authentic 1440x900 shipping Web UI screenshots
  wiki/                      Full MegaSlot Wiki (incl. Build-Your-Own-Cartridges, Retro Web UI v4.1, Benchmarks, 256K, CLI)
scripts/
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
