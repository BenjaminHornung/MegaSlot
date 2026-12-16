# AGENTS.md — Coding Agent Guide for Nefon

Read this file together with [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`ROADMAP.md`](ROADMAP.md) before editing code or opening a PR.

## Active Codebase vs Legacy Track
- **Active engine:** `nefon/` (standalone C++20 / CUDA & ROCm/HIP server `nefon-serve`, zero Python at runtime).
  - `nefon/csrc/runtime/`: `engine.cu`, `model_weights.cu`, `prefix_ring_cache.cu`, `prefix_disk_spill.cpp`, `host_hugepage_dma.cu`, `arena_allocator.cu`, `qwen4_dflash2.cu`
  - `nefon/csrc/attention/`: `qsa_paged_int8.cu` (QSA sparse attention + PEFT LoRA), `gated_deltanet_verify.cu`, `ple_engram.cu`, `tier2_cold_kv.cu`
  - `nefon/csrc/exl3_sm86/`: `gemm_trellis_prefill.cu`, `moe_trellis_verify.cu`, `fused_hc_rmsnorm_wht128.cu`
  - `nefon/csrc/spec_decode/`: `sampler_248k.cu`, `mtp_drafter.cu`, `dfly2_graph_runner.cu`
  - `nefon/csrc/inkling2/`: Inkling-2-Mini 48-pass Looped MoE engine
  - `nefon/csrc/qwen4exp/`: Qwen3.8-Flash-Next 176B GGUF engine (19 GGML quants, 3-tier MoE offload)
  - `nefon/csrc/server/`: `http_server.cpp`, `main_serve.cpp` (OpenAI + Anthropic Messages + Web UI + `/metrics`)
  - `nefon/include/`: headers, `serve_cli.hpp`, `kernel_contract.cuh`, `kvarn_kv.cuh`, `hip_compat/`
  - `nefon/tests/`: CTest CPU + GPU parity suites (run without model weights)
- **Legacy track (do not mix with `nefon/` PRs):** `engine/`, `serve/`, `benches/` are the historical Python `Qwen3.8-27B DSpine` campaign (`docs/LEGACY_DSPINE.md`).

## Build & Test Commands
```bash
# NVIDIA CUDA (default sm_86; adjust for sm_89 / sm_120)
cmake -S nefon -B nefon/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build nefon/build -j$(nproc)
ctest --test-dir nefon/build --output-on-failure -LE model

# AMD ROCm / HIP (gfx1100 = RX 7900 XTX, gfx1150 = Radeon 890M, gfx1200 = RDNA4)
cmake -S nefon -B nefon/build-hip -DCMAKE_BUILD_TYPE=Release -DNEFON_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build nefon/build-hip -j$(nproc)
ctest --test-dir nefon/build-hip --output-on-failure -LE model
```

## Non-Negotiable Engineering Invariants
1. **Cross-backend safety (CUDA + HIP):** Guard HIP-only intrinsics/WMMA paths with `#if defined(__HIP_PLATFORM_AMD__)` (and `NEFON_HIP_HAS_WMMA` / `NEFON_HIP_WMMA_GFX11` / `NEFON_HIP_WMMA_GFX12`). Every new HIP optimization must provide a clean CUDA fallback or runtime `NEFON_*` `=0` toggle.
2. **Never launch raw `__global__` kernels across translation units:** Nefon builds CUDA without `-rdc=true`. Expose host launcher functions (e.g., `launch_*` with optional test mode flags) in `kernel_contract.cuh` instead of forward-declaring `__global__` kernels inside `tests/*.cu`.
3. **Zero runtime `cudaMalloc` after `arena_.freeze()`:** All GPU buffers must come from `StaticGpuArena` or pre-sized scratch/staging buffers; keep decode/verify paths compatible with CUDA/HIP Graph capture.
4. **No `fork()`, `popen()`, or `system()` in server code:** Enforced by `tests/test_no_fork_or_shell.py` (`fork()` causes `ENOMEM` after hugepage `cudaHostRegister`).
5. **Multi-GPU thread safety:** Any HTTP worker thread invoking GPU/engine methods must ensure `cudaSetDevice(cfg_.device_id)` is set.
6. **Keep PRs focused and leave root `README.md` branding intact:** One cohesive feature or fix per PR; do not bundle paper PDFs, archives, or large raw trace JSONs into `main`.

## Mandatory Verification Before Opening a PR (`CONTRIBUTING.md`)
For any PR touching architecture, GPU kernels, KV/prefix cache, PHOTON, speculative decoding, batching, LoRA, or engine state, include:
1. **CTest suite output** (including new unit/GPU parity tests for every new kernel/path).
2. **KL Divergence check** (`mean_KL`, `max_KL`, top-1 agreement vs baseline / `=0` toggle).
3. **Verbatim Copy-Context check** (cold and warm-switched multi-span recall).
4. **Live Multi-Turn Tool-Call check** (`/v1/chat/completions` or `/v1/messages`, valid JSON arguments, follow-up turn).
