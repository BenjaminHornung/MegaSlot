# MegaSlot Engine (`megaslot-serve`, formerly Nefon)

Standalone C++20 inference server for **NemoChonk-Nano-95B-A7B (`EXL3-v5` / Half-Bit `1.5/2.5/3.5 bpw` / `MXFP4`)**, **Qwen4-35B-A3B (`EXL3 4.0bpw`)**, **Qwen3.8-Flash-Next 176B (`GGUF`)**, and **Inkling-2-Mini** on a single 24 GB+ AMD (ROCm/HIP) or NVIDIA (CUDA) GPU. Zero Python at runtime.

Exposes **OpenAI-compatible** (`/v1/chat/completions`), native **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`), live session & telemetry observability (`/api/ui-snapshot`, `/api/live-session/stream`, `/api/ledger` — backed by `NemoChonkMoePool::cached_stats()` to avoid blocking GPU→host `cudaMemcpy`), live runtime config (`/api/config`), live Slot-0 adapter scaling (`/api/slot0`), workspace `.clm` ingest (`/v1/clm/ingest_workspace`), Living Core APIs (`/v1/living-core/*`), and the embedded **Retro SNES Studio Console Web UI (`v4.1`)** directly from a single binary (or `--no-web-ui` headless alongside the optional **[MegaSlot Studio Chat (`:4482`)](../docs/wiki/MegaSlot-Studio-Chat.md)**). See the full **[MegaSlot Wiki](../docs/wiki/Home.md)**, **[Retro Console Web UI Guide](../docs/wiki/Retro-Console-Web-UI.md)**, **[Build Your Own Cartridges](../docs/wiki/Build-Your-Own-Cartridges.md)**, and **[RX 7900 XTX Benchmarks](../docs/wiki/Benchmarks-RX-7900-XTX.md)** (`.mslot` warm boot **`5.29–6.84 s`**, **`6.46×–8.35×`**; Big↔Big `35K↔35K` **`98.9–256.3 ms`**, `71K↔71K` **`101.3–411.7 ms`**; Sprint A/B/C: `64K` `19.72 s`, `252K` `89.06 s`, `4.14×` mid-edit recovery, `6.42×` 120K guest return, `427.6 t/s` workspace `.clm` ingest).

Runtime environment switches accept `MEGASLOT_*` as the primary spelling and keep a transparent `NEFON_*` fallback for existing scripts and notebooks (`MEGASLOT_*` wins when both are set). Optional Bearer authentication (`MEGASLOT_API_KEY` / `NEFON_API_KEY`) and CORS are supported natively.

## Where to Get the Models

1. **NemoChonk-Nano-95B-A7B (`Swift-v5-EXL3`, `22.98 GiB`, 100% 24 GB VRAM-resident, 256K Context)** *(Flagship)*:
   - Hugging Face: [**hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw**](https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw) — EXL3-v5 mixed-BPW (`2.13 bpw`) + Per-Layer Dead-Neuron Narrowing (`-396 MiB`) + Lingotrim `147K` + bundled `FastMTP-v5-208` (`66.3%` cold accept) + opt-in `nemochonk_decensor_map.safetensors`. Runs **100% in VRAM (`12,752/12,752` experts)** on 1× 24 GB RX 7900 XTX (`200.3 tok/s` cold / `296.8–407.5 tok/s` warm, `37/37` needles up to `252K`, `60/60` tools, `12/12` `high` math+coding).
   ```bash
   hf download hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw \
     --local-dir ./models/Swift-NemoChonk-95B-v5-EXL3
   ```
   *(Official `58.98 GiB` `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 is also supported natively via `--moe-ram-gib 48`.)*

2. **Qwen4-35B-A3B Base Model Weights (~30 GB)** — EXL3 4.0bpw (`mul1` codebook):
   - Hugging Face: [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw)
   - **Swift Community Drop-In Alternative (`4.08 bpw`, `all_4_6`)**: [hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw](https://huggingface.co/hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw) — EXL3 quantization of [Swift-Qwen4-35B-A3B-Uncensored-Heretic](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic) (4-bit experts, 6-bit trunk/shared/`lm_head`, 4-bit MTP, BF16 vision, bundled PLE n-gram table). Produces concise thinking traces (`-32%` to `-41%` thinking chars, `-19%` to `-31%` output tokens, `1.48x–1.76x` faster end-to-end wall-clock on RX 7900 XTX with `--mtp --draft-k 3` while keeping 100% accuracy on coding/reasoning/284K 3-needle recall).
   ```bash
   hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw \
     --local-dir ./models/qwen4-35b-a3b-exl3
   # Or drop-in Swift-Heretic alternative:
   hf download hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw \
     --local-dir ./models/swift-qwen4-heretic-exl3
   ```

3. **Optional Qwen4 Sidecar Adapters (~230 MiB total)** — Pre-distilled for Qwen4-35B-A3B:
   - Hugging Face: [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold)
     - `photon_qwen4_adapter_v3.hfp` (`112.46 MiB`) — **PHOTON v3 (`HFP5`)**: 8× prefill compression (`8.7K–14K tok/s` on 1× RTX 3090)
     - `dfly2_qwen4_130m.hfd` (`116.14 MiB`) — **DFly2**: zero-KV-overhead speculative decoding draft head
   ```bash
   hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
     --local-dir ./models/megaslot-adapters
   ```
   Both adapters are **optional** and can be enabled independently (`--photon`, `--dfly2`).

## Requirements

- Linux x86_64 with NVIDIA GPU (`>= 24 GiB` VRAM, e.g. RTX 3090 `sm_86`, RTX 4090 `sm_89`, RTX 5090 `sm_120`), or an AMD GPU with ROCm (HIP build below)
- CUDA Toolkit (`>= 12.4`, tested with CUDA 13.4); for AMD: ROCm with `hipcc`, `hipblas` (`-DMEGASLOT_USE_HIP=ON`)
- CMake `>= 3.24` and a C++20 compiler (`g++` or `clang++`)
- `libpcre2-dev` and `pkg-config` (`sudo apt install libpcre2-dev pkg-config`)
- Host RAM: `>= 32 GiB` minimum (`>= 64 GiB` recommended if enabling `--tier2-kv` and prefix ring cache; optional 2 MB Linux HugePages improve host-to-GPU DMA throughput)

## Build

```bash
cd MegaSlot   # or your existing checkout directory (e.g. `cd nefon`)

# RTX 3090 (sm_86 — default)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j$(nproc)

# RTX 5090 (sm_120)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc)
```

This produces `./build/megaslot-serve` (plus a backward-compatible `./build/nefon-serve` copy). Run `./build/megaslot-serve --version` to confirm the build.

### AMD (HIP)

```bash
# RX 7900 XTX (gfx1100), Radeon 890M APU (gfx1150), or RDNA4 (gfx1200)
cmake -B build-hip -DCMAKE_BUILD_TYPE=Release -DMEGASLOT_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip -j$(nproc)
```

The HIP backend brings its own kernels for the codebook, GEMM, attention and recurrence paths
(`include/hip_compat/`, `MEGASLOT_USE_HIP`; `NEFON_USE_HIP` remains a deprecated alias); the CUDA sources are unchanged by it. On a laptop APU
with shared memory, `--vram-arena-mib 20480` leaves room for the system.

### Tests

```bash
ctest --test-dir build                      # unit tests, no model needed
cmake -B build -DMEGASLOT_TEST_MODEL_DIR=/path/to/model   # also registers the model-backed test (NEFON_TEST_MODEL_DIR alias still works)
python3 tests/test_photon_prefix_e2e.py --url http://127.0.0.1:8902   # against a running server
```

## Quick Start

### NemoChonk-95B on 1× 24 GB GPU (`256K` Context + `TurboChip v2` + NVMe Prefix Cache)

```bash
./build-hip/megaslot-serve \
  --model ./models/Swift-NemoChonk-95B-v5-EXL3 \
  --vram-arena-mib 23300 \
  --kv-cache k4v2 \
  --max-context 262144 \
  --mtp --draft-k 3 --verify-k-max 6 \
  --clm-path ./cache/swift_v5.clm \
  --prefix-spill-dir ./cache/prefix_nvme \
  --host 127.0.0.1 \
  --port 4481
```
*(See [Quickstart: NemoChonk-95B](../docs/wiki/Quickstart-NemoChonk-95B.md) for optional `--decensor`, reasoning efforts `none`/`low`/`high`/`max`/`persistent`, and WSL2/ROCm notes.)*

### Qwen4-35B basic launch (single RTX 3090, 24 GB, no adapters)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/megaslot-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --host 0.0.0.0 \
  --port 8902
```

### Full serving launch (with PHOTON v3 + DFly2 adapters and Tier-2 host KV)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/megaslot-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --dfly2 ./models/megaslot-adapters/dfly2_qwen4_130m.hfd \
  --photon ./models/megaslot-adapters/photon_qwen4_adapter_v3.hfp \
  --tier2-kv \
  --host 0.0.0.0 \
  --port 8902
```

### 32 GB GPU (e.g. RTX 5090)

Pass `--vram-arena-mib 30720` to allocate the larger static VRAM arena (use `--no-prefix-ring` on hosts with tighter RAM):

```bash
CUDA_VISIBLE_DEVICES=0 ./build/megaslot-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --vram-arena-mib 30720 \
  --no-prefix-ring \
  --host 0.0.0.0 \
  --port 8902
```

## CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model`, `-m <dir>` | *(required)* | Path to the EXL3 model directory (`safetensors`, `tiktoken.model`, `tokenizer_config.json`) |
| `--host <addr>` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN access) |
| `--port <port>` | `8902` | HTTP listen port |
| `--model-id <name>` | `qwen4-35b-a3b-heretic-exl3-4bpw` | Model ID reported by `/v1/models` |
| `--device <id>` | `0` | CUDA device ordinal (within `CUDA_VISIBLE_DEVICES`) |
| `--vram-arena-mib <MiB>` | `24256` | Static GPU memory arena size (`24256` for 24 GB, `30720` for 32 GB; `20480` still gives ~200k tokens of KV and frees ~3.8 GiB on shared-memory laptops) |
| `--dfly2 <path.hfd>` | *(off)* | Optional speculative drafter checkpoint (`.hfd`) |
| `--dflash2 <dir>` | *(off)* | Optional DFlash-2 / D-Spark tree speculative drafter directory |
| `--draft-k <1..5>` | `5` | Max speculative draft length when `--dfly2` / `--mtp` is enabled (`3` recommended for NemoChonk-95B) |
| `--verify-k-max <1..6>` | *(auto)* | Max total speculative tokens verified per step (`6` = `M=7` verify graph for suffix/`.clm` bursts) |
| `--clm-path <file.clm>` | *(off)* | Persistent read/write `.clm` suffix table (`NFCLM01` format, auto-enables `--clm-spec`) |
| `--clm-cold-path <file.clm>` | *(off)* | Optional read-only L0 `.clm` cold starter table |
| `--clm-spec` / `--no-clm-spec` | *(auto)* | Explicitly enable or disable `.clm` speculative proposals |
| `--decensor <path.safetensors>` | *(off)* | Opt-in conditional runtime steering map for NemoChonk (`--decensor-strength`, `--decensor-think-strength`, `--decensor-answer-strength`) |
| `--dsa-kv-host` / `--no-dsa-kv-host` | *(auto)* | Force-enable/disable Phase-4A zero-copy host-mapped DSA KV (auto-on for `> 64K` context) |
| `--mslot-cache <path\|dir>` | *(off)* | `.mslot` hashed GPU-arena fast-boot cache (`MEGASLOT_MSLOT_CACHE`; `44.13 s` → `5.29–6.84 s`, `4/4` SHA-256 parity; bypassed while `--lora-slot0`/`--lora-slot1`/`--lora-runtime` is active) |
| `--lora-slot0 <dir[:scale]>` | *(off)* | Always-on reversible Slot 0 (`OPSDC`) runtime LoRA (`alpha_0 ∈ [0.0, 1.15]`, live `GET/POST /api/slot0`) |
| `--lora-slot1 <dir[:scale]>` | *(off)* | Always-on locked Slot 1 (`Δ_t` Living Core) runtime LoRA |
| `--opdiag-slot0/1/2 <path[:scale]>` | *(off)* | `[C]` `687dc10` — Optional `OP-Diag` EXL3 scale-shadow deltas (`56`/`112` tensors, `28.88 MiB` Host RAM, `0.00 MiB` VRAM, `0.00 ms/step`; `NEFON_OPDIAG_SLOT0/1/2`) |
| `--lora-runtime <spec>` | *(off)* | NemoChonk Slot 2 phase-gated runtime LoRA registry (`name=dir[:scale][:phase=all\|think\|answer],...`, `128 MiB` VRAM hot-pool, `0 µs` swap) |
| `--lora-pinned <name>` | *(off)* | Server-level pinned Slot 2 runtime LoRA inherited by untagged requests (`MEGASLOT_LORA_PINNED`) |
| `--no-web-ui` | *(off)* | Headless mode: disable `/` and `/ui` HTML routes (`404` JSON) while keeping API routes active (`MEGASLOT_NO_WEB_UI=1`) |
| `--studio-url <url>` | `http://127.0.0.1:4482` | Base URL of optional `studio/megaslot_studio.py` for the Web UI `STUDIO CHAT` link (`MEGASLOT_STUDIO_URL`) |
| `--gpu-telemetry-file <path>` | *(auto)* | Explicit Windows/WSL2 AMD ADL2 bridge JSON file (`../scripts/win_gpu_telemetry_bridge.py`; `MEGASLOT_GPU_TELEMETRY_FILE`) |
| `--living-core-dir <dir>` | `data/living_core` | Directory for Living Core status JSONs (`training_live_status.json`, `staging_status.json`, `canary_report.json`) and atomic `pending_action.json` queue (`MEGASLOT_LIVING_CORE_DIR`) |
| `--living-core-readonly` | *(off)* | Lock out all `POST /v1/living-core/*` action endpoints with HTTP `403` (`MEGASLOT_LIVING_CORE_READONLY=1`) |
| `--no-ngram-draft` | *(enabled)* | Disable n-gram speculative lookahead drafting |
| `--lora <dir>` | *(off)* | Optional Hugging Face PEFT QSA LoRA / rsLoRA adapter directory (`F32`/`F16`/`BF16`, rank `1..128`) |
| `--lora-scale <float>` | `1.0` | Scaling multiplier for `--lora` (range `[0.0, 8.0]`) |
| `--kv-cache <mode>` | `int8` | QSA KV cache format: `int8`, `kvarn-k4v2` (4-bit K / 2-bit V), or `kvarn-k4v4` (4-bit K / 4-bit V) |
| `--max-batch <1..8>` | `1` | Enable continuous batching with up to `8` concurrent decode slots |
| `--moe-ram-gib <GiB>` | *(auto)* | Host RAM budget for 3-tier VRAM/RAM/NVMe MoE expert offload (`qwen4exp` 176B GGUF) |
| `--draft-model <path.gguf>` | *(off)* | Optional GGUF speculative draft model for `qwen4exp` |
| `--mmproj <path.gguf>` | *(off)* | Optional Vision multimodal projector GGUF (`qwen4exp`) |
| `--web-tools` / `--web-search` | *(off)* | Enable built-in Web UI fetch/search tools (`--no-web-tools` / `--no-web-search` to disable) |
| `--photon <path.hfp>` | *(off)* | Optional long-context prefill adapter (`.hfp`) |
| `--photon-threshold <tok>` | `8192` | Minimum prompt length before PHOTON compression activates |
| `--photon-front-exact <tok>` | `512` | Tokens at the start of a PHOTON prompt kept exact. Raise it (`2048`..`10240`) when cold turns must read a large `<tools>` block exactly; it costs cold prefill time on every new prompt. From `2048` on, conversations that share a front restore it |
| `--photon-lazy-bursts <N>` | *(auto)* | Decode-time LazyPHOTON refinement burst cap (`0` disables decode bursts when using PHOTON-DSA) |
| `--photon-lazy-tiles <N>` | *(auto)* | Tiles refreshed per decode-time LazyPHOTON burst |
| `--photon-mode-b` | *(off)* | Enable compressed KV compaction mode when `--photon` is loaded |
| `--prefill-profile <name>` | `default` | High-level prefill/PHOTON preset: `default`, `lossless`, `photon-dsa`, or `photon-dsa-fast` (see **Prefill Profiles** below) |
| `--prefill-chunk <64..4096>` | `1024` | Prefill chunk size (`2048` under `lossless` / `photon-dsa*`; sets `HF_PREFILL_CHUNK`) |
| `--exl3-cublas <0..3>` | `0` | EXL3 prefill GEMM acceleration mode (`3` under `lossless` / `photon-dsa*`; sets `HF_EXL3_CUBLAS`) |
| `--moe-fused-gather` / `--no-moe-fused-gather` | *(profile)* | Enable/disable fused MoE gather kernel (`HF_MOE_FUSED_GATHER`) |
| `--moe-tile-m <16\|32\|64>` | `16` | MoE prefill M-tile size (`32` under `lossless` / `photon-dsa*`; sets `HF_MOE_TILE_M`) |
| `--photon-dsa` / `--no-photon-dsa` | *(profile)* | Explicitly enable or disable **PHOTON-DSA v2** (`HF_PHOTON_DSA`), overriding the active profile |
| `--photon-dsa-min-tail <tok>` | `12288` | Contiguous exact tail length for GDN recurrent washout when PHOTON-DSA is enabled |
| `--photon-dsa-budget <tiles>` | `108` | Cold-prefill structural segment exact-tile budget (`48` tokens/tile) |
| `--photon-dsa-turn-budget <tiles>` | `108` | Warm multi-turn incremental exact-tile budget |
| `--photon-dsa-max-coh <N>` | `3` | Max coherent exact segments before warm-turn early skip |
| `--photon-comp-bias <float>` | `2.25` *(DSA)* / `0.0` | QSA attention-logit trust margin subtracted from compressed non-exact KV blocks (`HF_PHOTON_COMP_BIAS`) |
| `--photon-v4-mask` / `--no-photon-v4-mask` | *(off)* | Experimental hard-masking of compressed blocks (not recommended; degrades global context vs soft `--photon-comp-bias`) |
| `--photon-dsa-debug` | *(off)* | Log PHOTON-DSA segment selection and turn-resume diagnostics to stderr |
| `--mtp` | *(off)* | Enable built-in checkpoint MTP layer for speculative decoding |
| `--tier2-kv` | *(off)* | Enable 20 GiB host-DRAM overflow KV cache beyond VRAM capacity |
| `--no-prefix-ring` | *(enabled)* | Disable the host-DRAM prefix cache ring |
| `--prefix-ring-gib <GiB>` | `24` | Size of the prefix cache ring. PHOTON prefills write their 2,048-token boundaries into it; a later turn restores them instead of re-prefilling. Each 16 GiB holds about 485 boundaries and 88 recurrent states |
| `--prefix-kv-pct <50..92>` | `67` | Percentage of `PrefixRing` bytes dedicated to KV chunks (`85` gives ~618 KV chunks / 1.26M tok + 39 state slots per 16 GiB) |
| `--prefix-spill-dir <dir>` | *(off)* | Optional L3 NVMe spillover directory for evicted protected KV chunks, recurrent states, and per-prefix GDN checkpoints (persists across graceful restarts; mutually exclusive with `--prefix-ring-file`) |
| `--prefix-spill-gib <GiB>` | `64` | L3 NVMe spillover disk budget in GiB when `--prefix-spill-dir` is set |
| `--prefix-ring-file <path>` | *(off)* | Optional sparse SSD-backed `mmap` file for `PrefixRing` (`0 GiB` locked RAM; mutually exclusive with `--prefix-spill-dir`) |
| `--mmap-ngram` | *(off)* | Read-only `mmap` of the 128 EXL3-4bpw PLE n-gram shards directly from SSD (~9.84 GiB host RAM saved, >2× faster startup) |
| `--session-resume` | *(off)* | In-place session resume and guest requests (see below; off by default) |
| `--version` | | Print the version and exit |
| `--vram-kv-cap <tok>` | `0` (auto) | Optional override for the VRAM KV token cap |
| `--max-context <tok>` | `0` (auto) | Optional override for reported/enforced max context length |
| `--default-max-tokens <tok>` | `4096` | Default `max_tokens` when omitted by the client |
| `--think-budget <tok>` | `-1` (off) | Cap on `<think>` tokens per request. Once spent, thinking is closed so the rest of `max_tokens` goes to the answer / tool call. `0` = half of the request's `max_tokens`, negative = off. Off by default: forcing `</think>` changes what the model writes |

A request can also ask for a thinking budget with `thinking_budget` (OpenAI route) or `thinking.budget_tokens` (Anthropic route, also read on the OpenAI route). It can only tighten the server's `--think-budget`; when that is off, the request's budget applies on its own. At least 256 tokens of `max_tokens` always stay for the answer.

`--think-budget-from-effort` (off by default) makes a request that sends no explicit budget get one from its `reasoning_effort`, as a share of its `max_tokens`: `minimal` 1/8, `low` 1/4, `medium` 1/2, `high` 3/4. `xhigh`, `max`, `off` and missing efforts set no budget. The usual rules still apply: it can only tighten `--think-budget`, and 256 tokens stay for the answer.

`GET /metrics` serves Prometheus text: request, token, prefill/decode time, speculative-step and cache-hit counters, `nefon_finish_total{reason=...}` (so a `length` stop is visible), `nefon_think_budget_forced_total`, and live gauges. Rates come from the change between two scrapes.

## Prefill Profiles (Levels 1–4) & Usage Guide

`megaslot-serve` (or the legacy `nefon-serve` alias) exposes 4 ready-to-use levels via `--prefill-profile` (ordered from highest fidelity to highest cold prefill speed). Any individual flag (such as `--photon-dsa-min-tail`, `--photon-comp-bias`, `--no-photon-dsa`) can be appended to override the profile preset.

> **24 GB GPU note (RTX 3090):** Profiles enabling `--exl3-cublas 3` + `--prefill-chunk 2048` (`lossless`, `photon-dsa`, `photon-dsa-fast`) require slightly more cuBLAS workspace outside the static arena. Pass `--vram-arena-mib 23200` on 24 GB cards (leaving ~400K Mode-A KV tokens with clean headroom).

### Level Comparison (Measured on RTX 3090, Qwen4-35B-A3B EXL3 4bpw, Exact = 100%)

| Level | Profile | `--photon` | 18-Task RealMark Overlap (vs Exact) | `id_ok` | Cold Prefill (57.6K) | 16.4K Tool-Call Schema (`KL`) | 18K Dense Code Audit (`KL`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Level 1 — Exact Lossless** | `--prefill-profile lossless` | Off | `60.42%` (**`100.0%`**) | `12/18` | `16.27 s` (`1.00×`) | Reference (`4/4`, Exact) | Reference (`4/4`, Exact) |
| **Level 2 — PHOTON-DSA v2 Balanced** *(Recommended)* | `--prefill-profile photon-dsa` | On | **`59.71%`** (**`98.8%`**) | **`15/18`** | **`8.29 s`** (**`1.96×`**) | **PASS** (`KL 0.62`, HIT/HIT) | **`4/4`** (`KL 0.011`) |
| **Level 3 — PHOTON-DSA v2 Fast** | `--prefill-profile photon-dsa-fast` | On | `55.24%` (`91.4%`) | **`16/18`** | **`8.10 s`** (**`2.01×`**) | High (compact budget `72`) | High (`max_coh=2`, `bias=2.0`) |
| **Level 4 — PHOTON v3 Legacy** | `--prefill-profile default` | On | `40.28%` (`66.7%`) | `14/18` | **`5.25 s`** (**`3.10×`**) | **FAIL** (`KL 1.67`, MISS/MISS) | `3/4` (`KL 0.175`) |

### Which Level to Choose by Workload

- **Level 1 (`lossless`, no `--photon`) — Maximum Exactness:**
  - Best for strict code audits, legal/financial verbatim extraction, golden regression evaluation, or workloads that rarely exceed ~32K tokens.
  ```bash
  CUDA_VISIBLE_DEVICES=0 ./build/megaslot-serve \
    --model ./models/qwen4-35b-a3b-exl3 \
    --vram-arena-mib 23200 \
    --prefill-profile lossless \
    --session-resume --prefix-ring-gib 16 \
    --dfly2 ./models/megaslot-adapters/dfly2_qwen4_130m.hfd --draft-k 5 \
    --host 0.0.0.0 --port 8080
  ```
- **Level 2 (`photon-dsa`, with `--photon`) — Recommended Default for Coding & Tool-Use Agents:**
  - Best for Hermes Agent, Claude Code, multi-turn tool calling, repository editing, and long sessions (`32K–400K` tokens). Recovers `98.8%` of Exact fidelity, passes 100% of tool-call schema & 134K agent E2E gates, cuts dense/tool KL by `2.7×–16.3×` vs PHOTON v3, and keeps cold prefill nearly `2×` faster than Exact.
  ```bash
  CUDA_VISIBLE_DEVICES=0 ./build/megaslot-serve \
    --model ./models/qwen4-35b-a3b-exl3 \
    --vram-arena-mib 23200 \
    --photon ./models/megaslot-adapters/photon_qwen4_adapter_v3.hfp \
    --photon-threshold 16384 --photon-front-exact 8192 --photon-lazy-bursts 0 \
    --prefill-profile photon-dsa \
    --session-resume --prefix-ring-gib 16 \
    --dfly2 ./models/megaslot-adapters/dfly2_qwen4_130m.hfd --draft-k 5 \
    --default-max-tokens 8192 --think-budget 1024 \
    --host 0.0.0.0 --port 8080
  ```
- **Level 3 (`photon-dsa-fast`, with `--photon`) — High-Throughput Multi-Turn Chat & Agents:**
  - Best when warm-turn latency and total session prefill time (`20.8 s` vs `22.6 s` on 18-turn traces) matter more than the last ~4% of verbatim token overlap. Uses `budget=72`, `turn_budget=72`, `max_coh=2`, `comp_bias=2.0`.
- **Level 4 (`default`, with `--photon`) — Maximum Cold Speed for Skimming / Summarization:**
  - Best for ultra-long document ingestion (`64K–400K` tokens), quick summarization, or simple passkey lookup where strict tool-call argument fidelity or dense verbatim copying is not required.

### Custom Overrides & `/health` Verification

Override any knob on top of a preset without rebuilding:
- **Stricter than Level 2 (near-Exact on dense contexts):** `--prefill-profile photon-dsa --photon-dsa-min-tail 16384 --photon-dsa-budget 128 --photon-dsa-max-coh 4`
- **Lighter than Level 3 (faster 16K–32K prefill while keeping trust margin):** `--prefill-profile photon-dsa-fast --photon-dsa-min-tail 8192 --photon-dsa-budget 48 --photon-comp-bias 2.25`
- **Fast cuBLAS3 + chunk 2048 with legacy PHOTON v3 (DSA off):** `--photon <hfp> --prefill-profile photon-dsa --no-photon-dsa`

Confirm active settings at runtime via `GET /health`: it reports `photon_dsa_enabled`, `prefill_chunk`, `exl3_cublas_mode`, `photon_comp_bias`, and includes `"photon_dsa_v2"` in `features` when PHOTON-DSA v2 is active.

## What runs where

| Machine | Build | Model that fits | Best Recorded Speeds |
| :--- | :--- | :--- | :--- |
| AMD 24 GB (RX 7900 XTX, `gfx1100`, 96 CUs) | HIP | Qwen4-35B-A3B, Inkling-2-Mini EXL3, or Qwen3.8-Flash-Next 176B GGUF (`qwen4exp`) + PHOTON + KVarN + DFlash-2/MTP/D-Spark + `--lora` + `--max-batch 1..8` | Qwen4: **19,845 tok/s** PHOTON (142K), **6,895.5 tok/s** lossless (255K), **265.8 tok/s** MTP/LoRA decode, **555 tok/s** B=8 GPU; 176B GGUF: **10,300 tok/s** PHOTON, **75–123 tok/s** decode; Inkling-2: **12,390 tok/s** PHOTON, **191.5 tok/s** tree decode |
| NVIDIA 24 GB (RTX 3090 Ti, `sm_86`, 350 W) | CUDA | Qwen4-35B-A3B EXL3 4.0bpw + PHOTON-DSA + DFly2, ~400K tokens of KV | prefill up to **14,419 tok/s** (174K PHOTON-DSA), decode **252–291 tok/s** code / **174–191 tok/s** prose ([report](../reports/rtx3090ti-tr-pro-5975wx/README.md)) |
| NVIDIA 24 GB (RTX 3090, `sm_86`) | CUDA | Qwen4-35B-A3B EXL3 4.0bpw + PHOTON + DFly2, ~455K tokens of KV | prefill up to **11,750 tok/s** (205K PHOTON-DSA), decode up to **256.3 tok/s** (mean 190.8 tok/s with DFly2) |
| NVIDIA 32 GB (RTX 5090, `sm_120`) | CUDA, `--vram-arena-mib 30720` | same, larger KV | community report welcome |
| AMD APU, shared memory (Radeon 890M `gfx1150`, UMA) | HIP, `--vram-arena-mib 20480` | Qwen4-35B-A3B or Inkling-2-Mini (up to 1M QSA tokens with KVarN K4V4) | Qwen4: up to **1,553.6 tok/s** prefill, **30.1 tok/s** decode (DFlash-2); Inkling-2: up to **1,254.8 tok/s** prefill, **31.48 tok/s** short / **20.8–22.9 tok/s** flat up to 50K |

See the root [README.md](../README.md#best-recorded-speeds-by-gpu) for the full GPU leaderboard and [Contributors](../README.md#contributors) table.

The model side is one checkpoint (EXL3 4.0bpw, ~30 GB of weights and n-gram tables) plus two optional adapters; the machine side only decides the backend, how much KV fits and how fast it runs.

## Multi-turn reuse

A follow-up turn does not re-prefill what the server already holds. Two mechanisms are on by default, a third is opt-in:

- **Pinned system/tools prefix.** The leading `<|im_start|>system` blocks (reasoning effort, tool schemas, system prompt) are always prefilled at exact 1x and checkpointed (~62 MiB of host RAM), so PHOTON never compresses a tool schema.
- **In-place session resume** (`--session-resume`, off by default). The QSA KV cache is append-only, so rolling back to a checkpoint is `kv_.seq_len = P` plus its recurrent state, and a turn that extends a previous prompt prefills only the new suffix. With it on, this covers prompts prefilled exactly (under the PHOTON threshold) and the pinned prefix; the end of a PHOTON-compressed prompt is not a resume point. It is off by default because the 134K-token agent test's last turn kept failing with it on (the model called a tool and named 0 of 3 passkeys, 3 / 3 with it off), and the cause is not pinned down yet.
- **Prefix ring.** A PHOTON prompt's last ring boundary is restored from host memory, the spans the cold prefill made exact are rebuilt, and the last 256 tokens are measured against the compressed range so the tiles the new question looks for are made exact before the answer starts: 134K-token agent prompt 9.7 s cold, 2.5 s on the next turn; 33K-token needle test 24/24 recalled cold and 24/24 after a restore.

With session resume on, a small unrelated request (title generation, prediction; different system prompt, under 8k tokens) runs as a guest while a session is live: the KV it could overwrite (<= ~90 MiB) is set aside and put back. A client that disconnects stops its prefill or generation; nothing is generated for a dead connection. None of this applies with `--photon-mode-b`; session resume and guest requests stay off with `--tier2-kv` even with `--session-resume` (untested there).

## API Endpoints

- `GET /` — Embedded **4-Tab Retro SNES Studio Console Web UI (`v4.1`)**:
  - `/?mode=monitor2` — Dedicated 2nd-screen `pi` / Claude Code observability cockpit (`1440p AUTO`, `GPU SILICON LIVE`, 3-line live-tail CRT + `AUTO-SCROLL`)
  - `/?tab=living` — Standalone Local (`RX 7900 XTX`, `0 €`) + optional Remote GPU (`G4` / `SSH`) Living Core workbench
  - `/?tab=settings` — Live `POST /api/config`, SSD Cache Limit dry-run preview, one-way `LOCK RO`, & copy-paste `pi` / Claude Code / `curl` config snippets
  - `/?demo=1` — Sample telemetry preview mode
- `GET /health` — Server status, cached VRAM arena usage (no live `cudaMemGetInfo()` during capture), active adapters, and context capacity
- `GET /api/stats` — Live JSON telemetry (prefix ring hits/restores, tail snapshots, speculative stats, LoRA status; `[C]` `687dc10` adds `opdiag`)
- `GET /api/ui-snapshot?since_seq=&since_trace=` — Unified incremental UI snapshot incl. `gpu_telemetry` (`-62.5%` to `-69.8%` smaller deltas)
- `GET /api/live-session` — Bounded, thread-safe passive external-client observer (`pi`, Claude Code, Cursor, API) + 4 drift circuit breakers + `PREFIX_BUST` X-Ray (`MEGASLOT_UI_LIVE_MONITOR=0` strips text)
- `GET /api/live-session/stream` — `10 Hz` coalesced SSE snapshot stream incl. `gpu_telemetry` (max **4** viewers; `5th → 503`; `+0.42%` @ `T1` / `-0.18%` @ `T2 Warm`; `0` HIP capture errors)
- `POST /api/active/abort`, `POST /api/active/close-think` — Live CRT intervention (`{ "turn_seq": N }`, `73.5 ms` abort / `41.3–43.6 ms` force `</THINK>`, stale turn `409`)
- `GET /api/ledger` — Daily Savings Ledger per client (`pi`, `claude-code`, lowercased `X-MegaSlot-Client`)
- `GET` / `POST /api/config` & `GET /api/config/spill-preview?limit_gib=1..16384` — Live runtime tuning (`turbo`, `evict`, `clm_spec`, `think_budget`, `default_effort`, `effort_switch_mode`, `spill_limit_gib`, `pinned_lora`, one-way `living_core_readonly`) + dry-run trim preview
- `POST /api/warm` — Preemptible cache warm-up wired through `EffortLog`, `SessionParking`, and `PriorityTurnGate` (`40.5 ms` yield with HTTP `409` on incoming request)
- `GET` / `POST /api/slot0` — Read or live-toggle always-on reversible `--lora-slot0` (`OPSDC`) scale (`alpha_0 ∈ [0.0, 1.15]`, zero restart, `409` if busy)
- `GET` / `POST /api/decensor` — Read or live-toggle runtime `--decensor` steering (`409` if busy) with zero restart, zero HIP/CUDA graph re-capture, and automatic BLAKE3 prefix-cache isolation
- `GET /v1/clm/stats` & `POST /v1/clm/ingest_workspace` — Active `.clm` stats + async `2,048`-tok workspace hunk ingest (`427.6 t/s` verified, raw + JSON-escaped, `replace=true`)
- `GET /v1/living-core/status` & `POST /v1/living-core/{harvest,train-start,remote-stop,prepare-bundle,rollback}` — Strictly validated atomic `pending_action.json` command queue (zero `fork()`/`system()`; disabled with HTTP `403` under `--living-core-readonly` or `LOCK RO`)
- `GET /metrics` — Prometheus text metrics
- `GET /v1/models` — Available model metadata
- `POST /v1/chat/completions` — OpenAI Chat Completions API (streaming SSE and non-streaming, `reasoning_effort` / `enable_thinking`, function `tools`)
- `POST /v1/messages` — Native Anthropic Messages API (streaming SSE `thinking` / `text` / `tool_use` blocks and non-streaming JSON)
- `POST /v1/messages/count_tokens` — Exact token counter for Anthropic Messages requests

> **Core-v6 Live `[M]` & Wave-3A `[C]`:** On RX 7900 XTX (`Core v6` + `FastMTP-v6-256 v3`, `10,112/10,112` experts in `19.52 GiB` VRAM), live Base (`a0=0.0`, `evict=OFF`) reaches **`325.6 tok/s`** Code / **`199.8 tok/s`** DE / **`443.9 tok/s`** Math; co-active **3-slot LoRA (`P2-B` + `EVICT v3` + `Block 3A`, `23.70/24.52 GiB`)** runs `18.6K` NIAH at **`106.1 tok/s`** (`Needle PASS`) and short Math/Code/DE at **`149.6` / `126.3` / `91.0 tok/s`**. Commit **`687dc10` (`46/46` CPU suites PASS, `[C]` awaiting Opus + GPU gate)** adds Block-1C `NEFON_LORA_QKV_2STAGE=1` (`912 → 144` launches/step), `OP-Diag` `--opdiag-slot0/1/2`, `LongCtx4MController` (`W3A-3`, opt-in flags `=0`), and `PERSIST` `kDefaultMaxToolNudges=0` + `tool_xml_in_think` disarm. See [Benchmarks](../docs/wiki/Benchmarks-RX-7900-XTX.md) and [CLI Flags](../docs/wiki/CLI-and-Environment-Flags.md).
>
> **Core-v6 sampler masks & opt-in `TurboChip v3`:** `megaslot-serve` applies a Core-v6 reserved token `-inf` mask on IDs `992..995` and a hard `[THINK]` (**Token ID `34`**) `-inf` mask when `reasoning_effort=="none"` (exact `0` think tokens). `NEFON_TURBOCHIP_V3=0` and `NEFON_NEMOCHONK_SPEC_ALWAYS_D0=0` stay opt-in (RX 7900 XTX A/B: legacy `200.94 / 208.56` vs. `v3` `194.32 / 202.25 wtd tok/s`); pass `MEGASLOT_MTP_PROFILE=1` for `[mtp-prof]` logs. Daily Windows/WSL2 launch: [`../scripts/start_megaslot.ps1`](../scripts/start_megaslot.ps1) (starts telemetry bridge + `megaslot-serve` + optional `studio/megaslot_studio.py`) and [`../scripts/megaslot_clm_sync.py`](../scripts/megaslot_clm_sync.py).

### OpenAI example

```bash
curl -s http://127.0.0.1:8902/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-heretic-exl3-4bpw",
    "messages": [{"role": "user", "content": "Hello!"}],
    "reasoning_effort": "low",
    "max_tokens": 256
  }'
```

### Anthropic Messages / Claude Code example

```bash
curl -s http://127.0.0.1:8902/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-heretic-exl3-4bpw",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

To point Claude Code directly at `megaslot-serve` (or `nefon-serve`) without a proxy, add to `~/.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8902",
    "ANTHROPIC_AUTH_TOKEN": "local-megaslot",
    "ANTHROPIC_MODEL": "qwen4-35b-a3b-heretic-exl3-4bpw"
  }
}
```

## Credits & Acknowledgments

This engine builds on and references the work of the following projects, papers, and authors:

- **[turboderp / ExLlamaV3](https://github.com/turboderp/exllamav3)** — EXL3 trellis quantization format (`mul1` codebook, WHT-128 Hadamard transforms, `suh`/`svh`), Qwen4 PLE EXL3-4bpw n-gram codec specification, and reference parity kernels.
- **Qwen Team (Alibaba Cloud)** — Qwen4-35B-A3B hybrid architecture (GatedDeltaNet, QSA block-sparse attention, GatedResidual hyper-connections, PLE n-gram embeddings, chat template and tokenizer format).
- **Fujitsu / PHOTON Authors** (Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai) — *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, which inspired the hierarchical long-context prefill adapter path.
- **Tencent Hunyuan AI Infra ([AngelSlim](https://github.com/Tencent/AngelSlim) / AngelSpec) & [z-lab](https://github.com/z-lab/dflash) (DFlash / DFlash2)** — Speculative draft architecture lineage and distillation methodology behind the `.hfd` drafter path.
- **Flash Linear Attention ([fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention))** — Chunk-parallel WY representation and GatedDeltaNet recurrence formulation.
- **Foundational Inference Papers**:
  - Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) — exact lossless rejection and residual sampling.
  - Xiao et al., *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)* ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453)) — front attention-sink anchoring.
  - Fu et al., *LazyLLM: Dynamic Token Pruning for Efficient Long Context LLM Inference* ([arXiv:2407.14057](https://arxiv.org/abs/2407.14057)) — on-demand decode-time KV refinement.
  - Dao et al., *FlashDecoding* — split-KV parallel attention reduction.
- **Third-Party Libraries & Standards**:
  - [cpp-httplib](https://github.com/yhirose/cpp-httplib) v0.18.3 by Yuji Hirose (MIT License, vendored in `third_party/httplib.h`)
  - [nlohmann/json](https://github.com/nlohmann/json) v3.11.3 by Niels Lohmann (MIT License, vendored in `third_party/json.hpp`)
  - [BLAKE3](https://github.com/BLAKE3-team/BLAKE3) specification (prefix cache hashing)
  - [PCRE2](https://github.com/PCRE2Project/pcre2) (`libpcre2-8`, linked dynamically for UTF-8 pre-tokenization)
- **Model Weights** — Abliterated EXL3 4.0bpw target build published at [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw).

## License

MIT — see root [LICENSE](../LICENSE). Vendored headers in `third_party/` retain their original MIT licenses. No model weights or adapter binaries are included in this repository.
