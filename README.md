# MegaSlot

**Single-Box 24 GB Hybrid-MoE AI Console Engine (`megaslot-serve`) — standalone C++20 for AMD ROCm/HIP and NVIDIA CUDA, serving 35B to 176B hybrid MoE models on a single 24 GB GPU with zero Python at runtime.**

> **[Documentation & Wiki](docs/wiki/Home.md)** · **[Quickstart: NemoChonk-95B (256K / 24 GB)](docs/wiki/Quickstart-NemoChonk-95B.md)** · **[Swift-NemoChonk-95B-v5 EXL3 Weights (HF)](https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw)** · **[TurboChip & `.clm`](docs/wiki/TurboChip-Speculative-Decoding.md)** · **[RX 7900 XTX Benchmarks](docs/wiki/Benchmarks-RX-7900-XTX.md)** · **[Engine CLI Reference](docs/wiki/CLI-and-Environment-Flags.md)**

*Maintained by [@BenjaminHornung](https://github.com/BenjaminHornung) — built on and extending [catonooka/nefon](https://github.com/catonooka/nefon) (keeping full backward compatibility via the `nefon-serve` binary alias and transparent `MEGASLOT_*` → `NEFON_*` environment fallback).*

---

## The 4-Layer Single-Box AI Console Architecture

MegaSlot splits local frontier inference into four clean layers designed for **zero catastrophic forgetting** and **100% VRAM residency on a single 24 GB GPU**:

| Layer | What It Is | Footprint | Status |
|---|---|---|---|
| **1. `Core`** | Frozen, high-fidelity compressed base model (`Swift-NemoChonk-95B-v5-EXL3`, `Qwen4-35B-A3B`, `Qwen3.8-176B`, `Inkling-2-Mini`) | **`19.81 GiB`** experts + **`2.05 GiB`** backbone = **`100%` VRAM-resident** on 1× 24 GB GPU | **Production** |
| **2. `TurboChip`** | **100% lossless** speculative acceleration: bundled `FastMTP-v5-208` + `EVICT` online cost planner + 2-tier `.clm` suffix memory + persistent NVMe prefix cache | `465 MiB` VRAM (`FastMTP`) + DDR5/NVMe | **Production** (`143 → 200–408 tok/s`) |
| **3. `MemCard`** | Pure DDR5/NVMe version-tagged knowledge & documentation cards (instant updates, `0` weight drift) | `0 MiB` VRAM | **Companion / Active** |
| **4. `Cartridge`** | Modular, orthogonal plug-in skill weights (phase-gated runtime LoRA today; `SAGE-OLSC` / `LoopCart` `.nsp3` bay on roadmap) | `<= 640 MiB` segregated VRAM bay | **Runtime LoRA Live / `.nsp3` Roadmap** |

---

## Headline Numbers (Single 24 GB GPU)

| Capability | Measured Result | Hardware / Model Path |
| :--- | :--- | :--- |
| **95B MoE 100% in 24 GB VRAM (`Swift-v5-EXL3`)** | **`200.3 tok/s`** cold (`FastMTP-v5`) · **`296.8` mean / `407.5` peak `tok/s`** warm (`.clm`) | 1× RX 7900 XTX (`12,752/12,752` experts in VRAM, `0 MiB` offload) |
| **Wall-Clock Speedup vs. Official 95B `MXFP4` Base** | **`12.0×` faster** cold (`10.97 s` vs `131.60 s`) · **`16.2×` faster** warm (`8.12 s`) | Same 1× RX 7900 XTX + 64 GB DDR5 (`Test-C`, `cached=0`) |
| **95B Verified 256K Long Context** | **`30/30` (`32K–128K`) + `7/7` (`200K–252K`) = `100.0%` Needle Recall** (`2,541–3,005 tok/s` prefill) | Phase-4A host-mapped `kvarn-k4v2` KV + WHT-128 INT4 indexer |
| **95B Tool-Calling & Reasoning Gates** | **`60/60` (`100%`)** Tool/Abstention · **`12/12` (`100%`)** Math+Coding (`high`, `Ø 13.6 s`) · **`96.7%`** clean `<eos>` | `Swift-NemoChonk-95B-v5-EXL3` (`megaslot-serve`) |
| **Qwen4-35B Long-Context Prefill (PHOTON)** | **`19,845 tok/s`** (`142.6K`, 6/6 Needle) · **`6,895.5 tok/s`** lossless (`255K`, 100% Needle) | RX 7900 XTX (HIP) · RTX 3090 Ti (CUDA: `14,419 tok/s`) |
| **Qwen4-35B Speculative & Batch Decode** | **`291.1 tok/s`** (CUDA DFly2) · **`265.8 tok/s`** (HIP MTP+LoRA) · **`555.2 tok/s`** (`--max-batch 8`) | RTX 3090 Ti · RX 7900 XTX |
| **176B MoE on One 24 GB GPU** | **`10,300 tok/s`** prefill (`245K`) · **`75–123 tok/s`** decode | `qwen4exp` GGUF 3-tier VRAM/RAM/NVMe offload |
| **Agent & Tool-Calling APIs** | Native OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` + Prometheus `/metrics` + Web UI | Drop-in for Claude Code, Hermes, Cursor, Cline |

---

## Supported Model Families (Single Binary)

`megaslot-serve` auto-detects the model family directly from the checkpoint directory:

| Model Family | Format | Key Features | Weights on Hugging Face |
| :--- | :---: | :--- | :--- |
| **NemoChonk-Nano-95B-A7B** *(flagship 24 GB Core)* | **EXL3-v5 `2.13 bpw`** (`22.98 GiB`) or native `MXFP4` (`58.98 GiB`) | 32× GDP-H3 + 8× NoPE-DSA, Per-Layer Narrowing (`-396 MiB`), Lingotrim `147K`, `FastMTP-v5-208`, `EVICT` planner, `.clm` suffix memory, **256K** Phase-4A KV + NVMe prefix cache, opt-in `--decensor`, phase-gated `--lora-runtime` | [**Swift-NemoChonk-95B-v5-EXL3-2.1bpw**](https://huggingface.co/hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw) *(100% 24 GB VRAM)* · [Official Base MXFP4](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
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

This builds `./megaslot-serve` (plus a backward-compatible `./nefon-serve` alias).

### 2. Download Weights (`22.98 GiB`, 100% VRAM-Resident)

```bash
hf download hdbenni/Swift-NemoChonk-95B-v5-EXL3-2.1bpw \
  --local-dir ./models/Swift-NemoChonk-95B-v5-EXL3
```

### 3. Serve 95B at 256K Context + `TurboChip v2`

```bash
./build-hip/megaslot-serve \
  --model ./models/Swift-NemoChonk-95B-v5-EXL3 \
  --vram-arena-mib 23300 \
  --kv-cache k4v2 \
  --max-context 262144 \
  --mtp --draft-k 3 --verify-k-max 6 \
  --clm-path ./cache/swift_v5.clm \
  --prefix-spill-dir ./cache/prefix_nvme \
  --host 127.0.0.1 --port 4481
```

Open `http://127.0.0.1:4481/` for the built-in **Web UI**, or connect **Claude Code** directly via the native Anthropic API (zero proxy):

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

Full technical guides live in [`docs/wiki/`](docs/wiki/Home.md) (and can be synced directly to the GitHub Wiki tab via [`scripts/sync_github_wiki.sh`](scripts/sync_github_wiki.sh)):

- **[Wiki Home](docs/wiki/Home.md)** — 4-layer console model & full guide index
- **[Architecture](docs/wiki/Architecture.md)** — Static GPU Arena, EXL3-v5 mixed-BPW + Per-Layer Narrowing + Lingotrim `147K`, `GDP-H3` + `NoPE-DSA`
- **[Quickstart: NemoChonk-95B (24 GB / 256K)](docs/wiki/Quickstart-NemoChonk-95B.md)** — Build, download, launch, reasoning efforts (`none`/`low`/`high`/`max`/`persistent`)
- **[TurboChip Speculative Decoding & `.clm` Memory](docs/wiki/TurboChip-Speculative-Decoding.md)** — Cold vs. Warm TurboChip, `FastMTP-v5-208`, `EVICT` planner, cross-session `.clm` persistence
- **[256K Long Context & Persistent NVMe Prefix Cache](docs/wiki/Long-Context-256K-and-Prefix-Cache.md)** — Phase-4A host-mapped KV, WHT-128 INT4 indexer, BLAKE3-fingerprinted NVMe spillover
- **[RX 7900 XTX & Single-GPU Benchmarks](docs/wiki/Benchmarks-RX-7900-XTX.md)** — Complete paired Base `MXFP4` vs. `Swift-v5-EXL3` numbers, Needle gates, Tool-Calling & Termination
- **[CLI & Environment Flags Reference](docs/wiki/CLI-and-Environment-Flags.md)** — Complete `megaslot-serve` flags & `MEGASLOT_*` / `NEFON_*` environment registry
- **[Troubleshooting (ROCm, HIP, WSL2 & 24 GB VRAM)](docs/wiki/Troubleshooting-ROCm-WSL2.md)** — Device ordinals, ROCm 10.3/7.2 libs, VRAM tuning, and `Swift-v5` think budgets

---

## Best Recorded Speeds by GPU

### NemoChonk-Nano-95B-A7B (`megaslot-serve`, 1× 24 GB GPU)

| GPU | Model & Config | Cold Prefill | Cold Decode (`M=1` / `FastMTP`) | Warm Decode (`.clm`, `cached=0`) | Long-Context Gate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AMD RX 7900 XTX** (24 GB, `gfx1100`, ROCm 10.3) | **`Swift-v5-EXL3`** (`2.13 bpw`, `100%` VRAM, `k4v2`, `256K`) | **3,005 tok/s** (64K) · **2,560 tok/s** (252K) | **143.2 tok/s** (`M=1`) · **200.3 tok/s** (`FastMTP-v5`) | **296.8 mean / 407.5 peak tok/s** (`77.3%` acc) | **30/30** (`32K–128K`) + **7/7** (`200K–252K`) = **100%** |
| **AMD RX 7900 XTX** (24 GB + 64 GB DDR5) | Official Base `MXFP4` (`58.98 GiB`, `37%` VRAM + `--moe-ram-gib 48`) | — | **21.8 tok/s** (`Test-C`) · **37.6 tok/s** (`low` matrix) | — | Baseline reference (`12×–16.2×` slower wall-clock) |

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
  include/                   Headers, CLI parser (serve_cli.hpp), settings_registry.hpp, KVarN, hip_compat/
  csrc/
    nemochonk/               Native NemoChonk-95B engine (GDP-H3, NoPE-DSA, EXL3-v5 narrowing, FastMTP, EVICT, .clm, decensor)
    runtime/                 HyperFoldEngine, StaticGpuArena, ModelWeights, PrefixRingCache, Phase-3B NVMe disk spill
    attention/               QSA sparse attention + LoRA, GatedDeltaNet, PLE Engram, Tier-2 KV
    exl3_sm86/               EXL3 trellis prefill GEMM, MoE verify, fused HC RMSNorm + WHT-128
    photon/                  Post-L2 PHOTON chunker and adapter loader
    spec_decode/             Sampler, Native MTP drafter, DFly2 graph runner
    inkling2/                Native Inkling-2-Mini 48-pass Looped MoE engine + D-Spark/DFlash-2
    qwen4exp/                Native Qwen3.8-Flash-Next 176B GGUF engine + 3-tier MoE offload
    multimodal/              Vision tower & video ingestion
    tokenizer/               Tekken v15 & Qwen4 tiktoken/PCRE2 tokenizers & chat/tool encoders
    server/                  OpenAI + Anthropic HTTP/SSE server & embedded Web UI
  tests/                     CTest suites (CPU + GPU parity, EVICT planner, .clm, prefix spill, NT parity)
docs/wiki/                   Full MegaSlot Wiki & Architecture/Quickstart/Benchmark documentation
scripts/sync_github_wiki.sh  One-command mirror from docs/wiki/ into GitHub Wiki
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
| **Benjamin Hornung** | [@BenjaminHornung](https://github.com/BenjaminHornung) | **MegaSlot** single-box architecture & **NemoChonk-Nano-95B-A7B** native engine (EXL3-v5 mixed-BPW + Per-Layer Dead-Neuron Narrowing + Lingotrim `147K`, `Swift-NemoChonk-95B-v5-EXL3`, `FastMTP-v5-208`, `TurboChip v2` `EVICT` cost planner & `.clm` suffix sidecar, Phase-4A `256K` host-mapped KV + WHT-128 INT4 indexer, Phase-3B fingerprinted NVMe prefix cache, RDNA3 `slc+dlc` nontemporal weight loads, opt-in `--decensor`, WSL2 DXG dense-DSA flush fix); plus upstream Qwen4 HIP RDNA3/4 WMMA/QSA/GDN/MTP fusions, PEFT QSA & Shared-Expert LoRA, `STATETIER` INT8 imprints, `NanoSpec` MTP, `Swift-Heretic EXL3 4.08bpw` ([PR #17–#61](https://github.com/catonooka/nefon/pulls?q=author%3ABenjaminHornung)) |
| **Cato Nooka** | [@catonooka](https://github.com/catonooka) | Original `nefon` creator & maintainer; native CUDA EXL3 engine, Qwen4-35B-A3B & Qwen3.8-27B EXL3 4.0bpw quantizations, PHOTON v3 & DFly2 adapters, PHOTON-DSA v2, Hermes tool-calling parity |
| **Alexander Bokovoy** | [@abbra](https://github.com/abbra) | AMD ROCm/HIP backend (`gfx1100`/`gfx1150`), native DFlash-2 & D-Spark tree drafters, Inkling-2-Mini engine, Qwen3.8-Flash-Next 176B GGUF engine (`qwen4exp`, 19 GGML quant kernels, 3-tier offload, Vision `mmproj`), KVarN KV (`k4v2`/`k4v4`), continuous batching (`--max-batch 1..8`), embedded Web UI & `/metrics` |
| **Yuriy Filatov** | [@yf](https://github.com/yf) | PHOTON PrefixRing caching, multimodal vision/video pipeline, L2/L3 NVMe prefix disk spill, 3-tier KV cache (`--min-vram`), PHOTON-LSA episodic memory bank & `/v1/memory/*`, CUDA `M > 8` rollback & graph OOM guards |
| **elderorb** | [@ElderOrb](https://github.com/ElderOrb) | Windows AMD ROCm/HIP backend port (`win_compat.hpp`, verified on Radeon 8060S `gfx1151`) |
| **Tai** | [@taiveo3au-netizen](https://github.com/taiveo3au-netizen) | 1× RTX 3090 Ti / Threadripper PRO 5975WX community hardware report |

## Credits & License

- **[turboderp / exllamav3](https://github.com/turboderp/exllamav3)** — EXL3 `mul1` trellis quantization format and WHT-128 Hadamard specifications.
- **Mistral AI** — `NemoChonk-Nano-95B-A7B-Preview` hybrid GDP-H3 + NoPE-DSA + Latent-MoE architecture and Tekken v15 tokenizer.
- **Qwen Team (Alibaba Cloud)** — Qwen4-35B-A3B, Qwen3.8-Flash-Next 176B, and Qwen3.8-27B architectures.
- **Fujitsu / PHOTON**, **Tencent DSpine / AngelSlim**, **z-lab DFlash**, **Flash Linear Attention**, **Leviathan et al.**, **Xiao et al.**, **Fu et al.**, and vendored MIT libraries (`cpp-httplib`, `nlohmann/json`, `BLAKE3`, `PCRE2`).

**License:** MIT — see [LICENSE](LICENSE). No model weights or adapter binaries are included in this repository.
