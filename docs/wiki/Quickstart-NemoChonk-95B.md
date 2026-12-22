# Quickstart: NemoChonk-95B on a Single 24 GB GPU (256K Context)

Run a **95B hybrid MoE model (`~7B` active)** at **200+ tok/s cold** (`297–408 tok/s` warm) with **256K context** and **zero expert RAM offloading** on a single 24 GB GPU.

---

## 1. Prerequisites

- **GPU:** Single 24 GB+ GPU:
  - **AMD ROCm/HIP:** RX 7900 XTX (`gfx1100`), RDNA4 (`gfx1200`), or 24 GB+ APU (`gfx1150`) — tested with ROCm 10.3 & ROCm 7.2
  - **NVIDIA CUDA:** RTX 3090 / 3090 Ti (`sm_86`), RTX 4090 (`sm_89`), RTX 5090 (`sm_120`) — CUDA `>= 12.4`
- **Host RAM:** `>= 32 GB` recommended for `256K` context (`>= 64 GB` if running the `59 GiB` official MXFP4 Base with `--moe-ram-gib 48` or large `--prefix-ring-gib`).
- **Build tools:** CMake `>= 3.24`, C++20 (`g++`/`clang++`), `libpcre2-dev`, `pkg-config`.

```bash
sudo apt-get update && sudo apt-get install -y cmake ninja-build pkg-config libpcre2-dev
```

---

## 2. Clone & Build `megaslot-serve`

```bash
git clone https://github.com/BenjaminHornung/MegaSlot.git
cd MegaSlot/nefon
```

### AMD ROCm / HIP (RX 7900 XTX `gfx1100`)
```bash
cmake -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMEGASLOT_USE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip -j$(nproc)
```

### NVIDIA CUDA (e.g. RTX 3090 `86`, RTX 4090 `89`, RTX 5090 `120`)
```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j$(nproc)
```

Both builds emit `./megaslot-serve` (plus a backward-compatible `./nefon-serve` copy). Verify with:

```bash
./build-hip/megaslot-serve --version
ctest --test-dir build-hip --output-on-failure -LE model
```

---

## 3. Download `Swift-NemoChonk-95B-v5-EXL3` (`22.98 GiB`, Public)

```bash
hf download hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw \
  --local-dir ./models/Swift-NemoChonk-95B-v5-EXL3
```

*(Alternative: MegaSlot also loads the official `58.98 GiB` `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 checkpoint directly using `--moe-ram-gib 48`, running `37%` experts in VRAM + `63%` in DDR5 at `~22–38 tok/s`.)*

---

## 4. Launch `megaslot-serve`

### Recommended Daily Driver (24 GB GPU, 256K Context + `TurboChip v2` + Persistent NVMe Prefix Cache)

```bash
./build-hip/megaslot-serve \
  --model ./models/Swift-NemoChonk-95B-v5-EXL3 \
  --device 0 \
  --vram-arena-mib 23300 \
  --kv-cache k4v2 \
  --max-context 262144 \
  --mtp --draft-k 3 --verify-k-max 6 \
  --clm-path ./cache/swift_v5.clm \
  --prefix-spill-dir ./cache/prefix_nvme \
  --prefix-spill-gib 32 \
  --host 127.0.0.1 \
  --port 4481
```

> **Notes:**
> - **Opt-in runtime steering:** append `--decensor ./models/Swift-NemoChonk-95B-v5-EXL3/nemochonk_decensor_map.safetensors` if desired.
> - **Dual-GPU Linux hosts (iGPU + dGPU):** prefix with `HIP_VISIBLE_DEVICES=1` (on WSL2 where only the discrete GPU is exposed, leave `HIP_VISIBLE_DEVICES` unset and pass `--device 0`).
> - **Startup sanity check:** look for `VRAM=19.81 GiB (12752/12752 experts, 100.0%)` and `Phase-4A long-context VRAM opt (max_seq=262144): kv_host=ON, idx_int4=ON` in the boot log.

---

## 5. Calling the API & Reasoning Efforts

NemoChonk-95B natively supports Mistral-5 v15 reasoning efforts (`reasoning_effort`):

| `reasoning_effort` | Aliases Accepted | Behavior | Recommended Use |
|---|---|---|---|
| `"none"` | `"off"` (or `enable_thinking: false`) | Direct answer, skips `[THINK]` | Simple lookups, instant formatting |
| `"low"` | `"minimal"` | Concise step-by-step thinking | Everyday chat, quick code edits *(optionally pair with `--think-budget 768` on `v5` for tight UI/chat latency)* |
| `"high"` | `"medium"` | Deep structured verification | Multi-file coding, complex math & debugging |
| `"max"` | `"xhigh"` | Maximum unconstrained reasoning depth | Hard algorithmic / competition problems |
| `"persistent"` | `"infinity"`, `"unlimited"` | Autonomous continuous verify-before-commit mode | Ultra-hard edge-case synthesis |

### OpenAI Chat Completions Example
```bash
curl -s http://127.0.0.1:4481/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Swift-NemoChonk-95B-v5-EXL3",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++20."}],
    "reasoning_effort": "high",
    "temperature": 0.0,
    "max_tokens": 4096
  }'
```

### Claude Code / Anthropic Messages Drop-In (`~/.claude/settings.json`)
```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:4481",
    "ANTHROPIC_AUTH_TOKEN": "local-megaslot",
    "ANTHROPIC_MODEL": "Swift-NemoChonk-95B-v5-EXL3"
  }
}
```
