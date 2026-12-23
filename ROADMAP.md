# Nefon Inference Engine — Architecture Upgrades & Experiments Roadmap

Tracked engineering tasks and R&D experiments mapped against the **`v0.4.13`** codebase.
Want to pick up an item? Comment on its GitHub Issue to claim it and review [`CONTRIBUTING.md`](CONTRIBUTING.md) for our cross-backend (CUDA + ROCm/HIP) and quality-gate requirements (CTest parity, KL Divergence, Verbatim Copy-Context, and Live Tool-Call checks).

## Summary Index

| Issue | Priority | Baseline Status (`v0.4.13`) | Area / Labels | Title |
| :--- | :---: | :---: | :--- | :--- |
| [#24](https://github.com/catonooka/nefon/issues/24) | **P0** | PARTIAL in `v0.4.13` | `enhancement`, `photon`, `accuracy` | feat(photon): Implement Exact-Tail and Entropy-Gated PHOTON compression (dynamic 1:1 / 4:1 / 8:1 ratios) |
| [#25](https://github.com/catonooka/nefon/issues/25) | **P1** | TODO in `v0.4.13` | `enhancement`, `photon`, `tooling` | feat(photon): Add on-device CLI self-calibration tool for checkpoint-specific `.hfp` adapters |
| [#26](https://github.com/catonooka/nefon/issues/26) | **P0** | PARTIAL in `v0.4.13` | `enhancement`, `kernels`, `quantization` | feat(exl3): Support EXL3 `mul1` half-bit and per-module mixed-bitrate checkpoints |
| [#27](https://github.com/catonooka/nefon/issues/27) | **P0** | 90% DONE in `v0.4.13` | `performance`, `rocm`, `kernels` | perf(hip): Complete RDNA3/4 `sudot4` INT8 intrinsics, `gfx1200` RDNA4 verification, and `kvarn_kv` ROCm parity |
| [#28](https://github.com/catonooka/nefon/issues/28) | **P1** | PARTIAL in `v0.4.13` | `performance`, `kernels` | perf(kernels): Fuse 4-stream HyperConnections (gated residual) with block-scaled FP8 residual storage |
| [#29](https://github.com/catonooka/nefon/issues/29) | **P0** | 85% DONE in `v0.4.13` | `performance`, `cuda`, `rocm` | perf(runtime): Extend 40-layer CUDA/HIP Graph capture to `--mtp` draft loops, bucketed verify widths, and TPOT jitter metrics |
| [#30](https://github.com/catonooka/nefon/issues/30) | **P0** | PARTIAL in `v0.4.13` | `performance`, `memory` | perf(memory): Implement Layer-0 lookahead async `io_uring` NVMe prefetch for 20.5B/51B Engram (PLE) tables |
| [#31](https://github.com/catonooka/nefon/issues/31) | **P1** | PARTIAL / IN REVIEW in `v0.4.13` | `enhancement`, `memory`, `long-context` | feat(kv-cache): Decouple QSA Compressed Index Keys (L1 VRAM) from unselected Main KV (L2 Host RAM) for 512K–1M context |
| [#32](https://github.com/catonooka/nefon/issues/32) | **P2** | TODO in `v0.4.13` | `experiment`, `memory`, `prefix-cache` | feat(kv-cache): Experiment with Attention-Matching KV compaction for L2/L3 prefix spills |
| [#33](https://github.com/catonooka/nefon/issues/33) | **P1** | 75% DONE in `v0.4.13` | `enhancement`, `speculative-decoding` | feat(spec): Standalone EXL3 MTP quantizer/exporter, PrefixRing MTP catch-up, and drafter benchmark matrix |
| [#34](https://github.com/catonooka/nefon/issues/34) | **P1** | PARTIAL in `v0.4.13` | `experiment`, `speculative-decoding`, `performance` | perf(spec): Add recursive self-distillation drafter sweeps and expert-coalesced tree verification |
| [#35](https://github.com/catonooka/nefon/issues/35) | **P2** | PARTIAL in `v0.4.13` | `enhancement`, `serving`, `performance` | feat(serving): Add Copy-on-Write GDN state and refcounted paged QSA KV to continuous micro-batching (`B=2..8`) |
| [#36](https://github.com/catonooka/nefon/issues/36) | **P1** | TODO in `v0.4.13` | `enhancement`, `tool-calling`, `serving` | feat(serving): Integrate zero-overhead CPU-async FSM constrained decoding for JSON Schema and tool calls |
| [#37](https://github.com/catonooka/nefon/issues/37) | **P2** | PARTIAL in `v0.4.13` | `enhancement`, `offload`, `compatibility` | feat(offload): Support cold-expert CPU offloading for 16 GB GPUs and `config.json`-driven EXL3 model loading |
| [#38](https://github.com/catonooka/nefon/issues/38) | **P1** | PARTIAL in `v0.4.13` | `benchmark`, `ci`, `documentation` | bench(quality): Publish unified automated quality and latency matrix (`KLD, Perplexity, RULER, LongCodeBench`) |

## 1. PHOTON Prefill & Long-Context Fidelity

- [ ] **[#24](https://github.com/catonooka/nefon/issues/24) — [P0] feat(photon): Implement Exact-Tail and Entropy-Gated PHOTON compression (dynamic 1:1 / 4:1 / 8:1 ratios)** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P0`, `enhancement`, `photon`, `accuracy`
  - **Target:** Retain **>= 98%** variable-name and line-number accuracy vs. uncompressed lossless baseline on **LongCodeBench 128K** while sustaining **> 5,500 tok/s** cold prefill on a single 24 GB GPU.
- [ ] **[#25](https://github.com/catonooka/nefon/issues/25) — [P1] feat(photon): Add on-device CLI self-calibration tool for checkpoint-specific `.hfp` adapters** *(TODO in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `photon`, `tooling`
  - **Target:** Complete calibration in **< 10 minutes** on a single **24 GB GPU** (CUDA or ROCm) without BF16 base weights, eliminating distribution drift on community fine-tunes and quants (e.g., `MACaQ-R-EXL3`, `Heretic`, `Mia-AiLab`).

## 2. EXL3 Kernels, ROCm/HIP & Graph Execution

- [ ] **[#26](https://github.com/catonooka/nefon/issues/26) — [P0] feat(exl3): Support EXL3 `mul1` half-bit and per-module mixed-bitrate checkpoints** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P0`, `enhancement`, `kernels`, `quantization`
  - **Target:** Load community `mul1` mixed-bit quants (such as `5.12 bpw` mixed builds and `3.5 bpw`-expert builds) natively with lower KLD than MCG at equal VRAM footprint and **+10–15%** single-stream decode throughput when routed experts use lower bpw.
- [ ] **[#27](https://github.com/catonooka/nefon/issues/27) — [P0] perf(hip): Complete RDNA3/4 `sudot4` INT8 intrinsics, `gfx1200` RDNA4 verification, and `kvarn_kv` ROCm parity** *(90% DONE in `v0.4.13`)*
  - **Labels:** `P0`, `performance`, `rocm`, `kernels`
  - **Target:** Clean multi-arch HIP build across `gfx1100;gfx1150;gfx1200`, `0 B` register spill, `test_kvarn_kv` + all GPU parity tests green on ROCm without exclusions, and 100% live tool-calling + UTF-8 regression pass.
- [ ] **[#28](https://github.com/catonooka/nefon/issues/28) — [P1] perf(kernels): Fuse 4-stream HyperConnections (gated residual) with block-scaled FP8 residual storage** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P1`, `performance`, `kernels`
  - **Target:** Achieve **+8–12%** `batch=1` decode throughput improvement from reduced global-memory activation traffic while keeping **`mean_KL < 0.001`** against the FP32-stream baseline.
- [ ] **[#29](https://github.com/catonooka/nefon/issues/29) — [P0] perf(runtime): Extend 40-layer CUDA/HIP Graph capture to `--mtp` draft loops, bucketed verify widths, and TPOT jitter metrics** *(85% DONE in `v0.4.13`)*
  - **Labels:** `P0`, `performance`, `cuda`, `rocm`
  - **Target:** Eliminate remaining eager CPU launch gaps during `--mtp` and adaptive speculative decoding, demonstrably tightening `p99 - p50` token-to-token latency jitter and improving peak `batch=1` decode `tok/s`.

## 3. Hybrid Memory Tiering (GDN + QSA + Engram/PLE)

- [ ] **[#30](https://github.com/catonooka/nefon/issues/30) — [P0] perf(memory): Implement Layer-0 lookahead async `io_uring` NVMe prefetch for 20.5B/51B Engram (PLE) tables** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P0`, `performance`, `memory`
  - **Target:** Reduce Layer-2 PLE lookup stall to **~0 ms** (`< 0.15 ms` synchronization wait) even when running `--mmap-ngram` directly from cold NVMe storage.
- [ ] **[#31](https://github.com/catonooka/nefon/issues/31) — [P1] feat(kv-cache): Decouple QSA Compressed Index Keys (L1 VRAM) from unselected Main KV (L2 Host RAM) for 512K–1M context** *(PARTIAL / IN REVIEW in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `memory`, `long-context`
  - **Target:** Enable lossless **512K–1M** context execution on a single **24 GB GPU** (without lossy Mode B compaction) with **< 20%** decode throughput drop and 100% needle recall.
- [ ] **[#32](https://github.com/catonooka/nefon/issues/32) — [P2] feat(kv-cache): Experiment with Attention-Matching KV compaction for L2/L3 prefix spills** *(TODO in `v0.4.13`)*
  - **Labels:** `P2`, `experiment`, `memory`, `prefix-cache`
  - **Target:** Cut L2 RAM and L3 NVMe prefix spill footprint by **4–8x** while preserving RULER multi-needle retrieval scores within **< 1%** of uncompacted KVarN spills.

## 4. Speculative Decoding, Native MTP & Drafter Calibration

- [ ] **[#33](https://github.com/catonooka/nefon/issues/33) — [P1] feat(spec): Standalone EXL3 MTP quantizer/exporter, PrefixRing MTP catch-up, and drafter benchmark matrix** *(75% DONE in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `speculative-decoding`
  - **Target:** Load standalone `~430 MB` EXL3 MTP sidecars cleanly on any checkpoint and publish measured wall-clock `tok/s` + acceptance-rate gains across codegen and `<think>` workloads on CUDA & HIP.
- [ ] **[#34](https://github.com/catonooka/nefon/issues/34) — [P1] perf(spec): Add recursive self-distillation drafter sweeps and expert-coalesced tree verification** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P1`, `experiment`, `speculative-decoding`, `performance`
  - **Target:** Increase mean draft acceptance rate by **+10–15%** on quantized EXL3 checkpoints without increasing unique routed-expert weight reads per verification step, translating directly into net wall-clock `tok/s` gains.

## 5. Multi-Agent Serving, Partial Offload & Reproducible Benchmarks

- [ ] **[#35](https://github.com/catonooka/nefon/issues/35) — [P2] feat(serving): Add Copy-on-Write GDN state and refcounted paged QSA KV to continuous micro-batching (`B=2..8`)** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P2`, `enhancement`, `serving`, `performance`
  - **Target:** Achieve **>= 2.5x** aggregate decode throughput across **4 concurrent shared-prefix agent streams** compared to sequential `batch=1` execution while avoiding duplicate prefix VRAM allocation.
- [ ] **[#36](https://github.com/catonooka/nefon/issues/36) — [P1] feat(serving): Integrate zero-overhead CPU-async FSM constrained decoding for JSON Schema and tool calls** *(TODO in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `tool-calling`, `serving`
  - **Target:** Guarantee **100% strict JSON Schema conformance** on complex tool calls and structured outputs (`temperature=0.0` and `0.7`) with **0 ms** measurable decode latency overhead (`< 0.05 ms` delta).
- [ ] **[#37](https://github.com/catonooka/nefon/issues/37) — [P2] feat(offload): Support cold-expert CPU offloading for 16 GB GPUs and `config.json`-driven EXL3 model loading** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P2`, `enhancement`, `offload`, `compatibility`
  - **Target:** Run `Qwen4-35B-A3B` EXL3 4bpw smoothly within a **16 GB VRAM** budget (e.g., RTX 4060 Ti 16 GB / RTX 4080 / RX 7800 XT) and dynamically load compatible `config.json` variants without recompilation.
- [ ] **[#38](https://github.com/catonooka/nefon/issues/38) — [P1] bench(quality): Publish unified automated quality and latency matrix (`KLD, Perplexity, RULER, LongCodeBench`)** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P1`, `benchmark`, `ci`, `documentation`
  - **Target:** Any contributor or CI GPU runner can execute **one command** to verify `CONTRIBUTING.md` PR quality gates and generate a reproducible release benchmark table covering KLD, PPL, RULER up to 256K+, and LongCodeBench.

## 6. MegaSlot `Core v6` Live Status & `4M → 100M` Locked Blueprint

### Live Silicon Verified `[M]` (1× RX 7900 XTX, 24 GB VRAM, WSL2 ROCm 10.3)

- [x] **`Core v6` + `FastMTP-v6-256 v3` 100% VRAM residency:** `10,112 / 10,112` experts (`9,856` trunk + `256` MTP) in `19.52 GiB` (`23.70 / 24.52 GiB` total VRAM w/ Slot 0 `110.8 MiB` + Slot 2 `27.7 MiB` + Decensor + `8 MiB` StreamIndex). With `evict=OFF` (`temp=0.0`, `effort=low`): Code **`325.6`** / **`202.9 tok/s`** (Base / Slot 0), German **`199.8`** / **`122.5 tok/s`**, Math **`443.9`** / **`169.3 tok/s`** (warm CLM).
- [x] **Block 0 (`probe_wsl2_pinned`):** `hipHostMallocMapped` zero-copy pinned DDR5 verified up to **`9.50 GiB` monolithic** and **`9.844 GiB` slabbed** with full GPU kernel XOR round-trip (`ZERO_COPY_4M_OK`, debunking the alleged `6.5 GiB` WSL2 cap).
- [x] **Block 1 (`NEFON_LORA_COALESCED_MTILED=1`) + Block 2 (`NEFON_DSA_STREAM_INDEX=1`) + Persist-Loop Fix + `-7.5f` INT4 DC-bias fix:** `17/17` StreamIndex GPU parity (`852.4 µs/iter` decode stress), `57/57` LoRA (`=1` and `=0`), **`381/381`** full GPU regression PASS, live on `:4481` (`8 MiB` fixed score buffer, `>599K` overflow permanently eliminated).

### Wave-2 `[CPU-verified / Pending GPU Gate]` (Pending Adversarial Review & Silicon Gate)

- [ ] **Block 3 (`Exact Union Verify M≤11`):** `NEFON_DSA_EXACT_UNION_VERIFY=1` (`0.00 MiB` extra VRAM) + opt-in `NEFON_MTP_TRUNK_SEEDED_UNION=0` (`+0.173 MiB`). Bit-exact indirect remap preserving `k=2048` softmax parity; `5–40 VGPRs / 0 spills / 16 waves/SIMD` compile-checked on `gfx1100`.
- [ ] **Block 4A (`W-BALSA-38` + `RQ-BALSA-28` + `Page-BALSA` + `GVR`):** SymPy-proven certified upper-bound pruning (`0` false negatives / `0` violations across `100K` pairs & `65K`-key sweeps, `+10.09 dB` prefix SQNR via subspace `R-WHT-64⊕64`).
- [ ] **P2-A (`OP-Diag` EXL3 Scale-Shadow):** `NEFON_OPDIAG_SHADOW=0` opt-in (`~28.875 MiB` host binary16 base shadow embedded into FP32, `0` extra VRAM, `0` ULP drift across `10,000` random multi-slot swaps, `0.099 ms` sparse swap, `0.00 ms/step` decode overhead).
- [ ] **P2-B (`Fused Vertical 3-Slot Runtime LoRA`):** `NEFON_LORA_FUSED_MULTISLOT=1`. Collapses Slot 0+1+2 from `912 → 304` graph nodes (`45/28 VGPRs`, `0` spills, `16 waves/SIMD` compile-checked on `gfx1100`), directly targeting the measured `~5.8 ms/step` Slot-0 launch-latency bottleneck.
- [ ] **P2-C (`Session-Slots Stufe 1` + Post-Think Latch Fix):** `NEFON_TOOLWAIT_PREEMPT=1`, `NEFON_TOOLWAIT_TTL_MS=30000`, `NEFON_WARM_CHUNK_PREEMPT=1`. `4–8` DDR5 hot-slots (`30.19 MiB` GDP-H3 state, `ROCm/hip#3887` indirect pointer table), `TOOL_WAIT_HOT` (`0 B` primary eviction), `512`-tok chunk-preemptible warm, `HybridCowPrefixTree` (`105/105 ASan+UBSan PASS`), and one-way `observe_think_phase(false)` persistent-verifier latch fix.
- [ ] **EVICT `FastMTP-v6-256 v3` Prior Calibration (`evict_planner.hpp`):** Replaces legacy `k_cap=3` prior starvation with calibrated `Mtp` priors (`0.74..0.28`) for next build.

### Upcoming Blueprint (Locked)

- [ ] **Horizontal Shared-`x` LoRA Fusion:** Further cut active Slot 0/1/2 launch overhead on `gfx1100` (complementing P2-B vertical fusion and `OP-Diag`).
- [ ] **`4M` Native (`Block 4B–6`):** GPU kernels for `W-BALSA-38` / `RQ-BALSA-28` + `Page-BALSA` + `GVR` threshold seeding over slabbed zero-copy `hipHostMallocMapped` Host-KV (unblocked by Block 0 `ZERO_COPY_4M_OK`).
- [ ] **`10M–100M` Zero-Stall Hybrid (`Block 7A/7B`):** Windows-native `corpus.db` + `chunks.szst` + 2-Step PPR + isolated `K_card=256..512` `.mcard` / `Delta-Seam` injection — strictly zero unload of active 4M chat, zero CPU-LLM contention, gated on the **40-layer `Delta-Seam` KL divergence gate**.
