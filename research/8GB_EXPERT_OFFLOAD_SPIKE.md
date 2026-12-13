# Spike: Qwen4-35B-A3B EXL3-4bpw in 8 GB VRAM (RTX 3070 simulation) — experts in DRAM, ngram on SSD

- **Date:** 2026-12-13, SV41 GPU 2 (RTX 3090 24 GB, PCIe Gen4 x16 — same PCIe as a 3070; only the VRAM budget is capped)
- **Branch:** `exp/ssd-kv-mflashkv` (on top of main v0.4.0), binary `build/exp-8g/nefon-serve`
- **Question (Given/When/Then):** Given a 3070-class 8 GiB VRAM budget, when the routed experts of the
  MoE layers live in host DRAM and the PLE ngram table on SSD, then the model still answers correctly
  and we know the real prefill/decode cost of streaming experts over PCIe.

## Verdict: PARTIAL — correct and usable, but decode is PCIe-bound (4.3-4.6x slower than all-VRAM)

### What was built (opt-in, default behaviour unchanged)

`--experts-on-host <N>`: the routed experts (256 x 1.5 MiB trellis + scales) of the **last N of the 40 layers**
are loaded into ONE pinned host-DRAM block per layer instead of the GPU arena (`MoEWeights::host_experts`,
layout identical to the VRAM arrays). A shared `ExpertStager` (387.75 MiB VRAM table indexed by the
**original expert id**) streams, right after each layer's router picks its experts, only those experts
DRAM -> VRAM (`cudaMemcpyAsync`, 3 x 512 KiB trellis per expert + one 3.75 MiB copy of all scale rows);
the MoE kernels keep their `base + eid * stride` addressing, nothing else changes.

Hooks: `launch_moe_decode_verify` (M=1 single-stream path and the M=2..8 verify path, after the top-k ids
exist) and `launch_moe_prefill` (both the PHOTON coarse path and the normal grouped path, after the
expert histogram). The host read-back of the ids is data-dependent, so static CUDA graphs (M=1 and
speculative verify) are switched off in this mode. `--mmap-ngram` (upstream PR #9) keeps the 9.8 GiB
ngram table on SSD (page cache) instead of locked RAM.

Budget math (MiB): non-expert weights 2,125 + DFly2 116 + PHOTON 112 + state 125 + scratch 480 + staging 388
= **3,346 fixed**; each resident expert layer costs 387.75; Tier-2 hot tier (512K tok, INT8 idx, CLOCK-1 12,288
blks/layer) 760. Context overhead outside the arena ~335 MiB (CUDA context, cuBLAS).

### Measured (GPU 2, Qwen4-35B-A3B EXL3-4bpw + DFly2 + PHOTON, temp 0, needles at ~60% depth)

| config | arena / nvidia-smi | VRAM KV + DRAM KV | context | decode | prefill | recall |
|---|---|---|---|---|---|---|
| all-VRAM baseline (same binary lineage) | 23,515 / 23.9 GiB | 455K tok VRAM | 455K | 150.6 tok/s @2.9K, 120 @68K | 68,316 tok in 5.8 s (11.8K tok/s) | OK |
| A: `--vram-arena-mib 7680 --experts-on-host 30 --mmap-ngram` | 7,680 / **8,003** | 37,632 tok VRAM | 37.6K | 33.8 tok/s @2.9K, 26.9-28.4 @17K | 2,886 tok in 1.89 s (1.5K tok/s); 17,131 tok in 5.27 s (3.25K tok/s) | OK (17K) |
| B: `--vram-arena-mib 7500 --experts-on-host 32 --tier2-kv --tier2-max-tokens 512000 --vram-kv-cap 4096 --t2-idx-int8 --t2-cache-blks 12288 --mmap-ngram` | 7,500 / **7,835-7,845** | 26,624 tok VRAM + 512,256 tok DRAM (5.5 GiB HugePages) | **516,352** | 32.5 tok/s @2.9K, 27.9 @68K, 27.0 ring-hit, 24.9 @75K | 68,316 tok in 10.5 s (6.5K tok/s); 75,131 tok in 11.3 s (6.6K tok/s); ring hit: 67,584 tok restored (2 VRAM + 31 Tier-2 chunks) in 176 ms + 744 new tok in 4.0 s | OK (68K, 75K, follow-up) |

Host DRAM for the experts: 11.36 GiB (A, 30 layers) / 12.12 GiB (B, 32 layers) pinned; session B streamed
542.9 GiB over 10,294 stage calls with 0 errors.

### Correctness evidence

- `NEFON_EXPERT_SELFCHECK_LAYER=39`: all 256 experts of a host layer staged DRAM -> VRAM are **byte-identical**
  to the VRAM-resident copy for all 9 arrays (3 x 128 MiB trellis + 6 scale arrays).
- Needle recall 100% at 2.6K, 17K, 68K and 75K tokens (code `ZEBRA-7429-QX` / `MANGO-3183-VT` returned verbatim).
- Greedy output vs the all-VRAM build (drafting off): 40-110 identical leading tokens per prompt, then
  divergence at near-ties (eager single-stream MoE kernels here vs graph / dual-stream kernels in the
  baseline = FP reduction-order noise); continuations stay semantically identical.

### Why decode is ~30 tok/s (roofline)

Per decoded token the 30-32 streamed layers need 8 experts x 1.5 MiB + 3.75 MiB scales = 15.75 MiB each
= ~500 MiB over PCIe (~20 GB/s effective) = 25 ms, plus one host sync + ~25 copy launches per layer
(~0.1 ms) and the non-expert compute of 40 layers (~5 ms): ~30 ms/token. The DFly2 controller ends up in
M=1 mode (speculative verify would stage up to 64 experts per layer and lose). Prefill amortizes the
staging over a 1024-token chunk (~250 experts = 384 MiB per layer, ~20 ms) and PHOTON compresses the middle
8x, hence only 1.8x slower than all-VRAM at 68K.

### Not emulated / caveats

- A real RTX 3070 has 448 GB/s memory bandwidth (half of the 3090): the resident part of the model
  (attention, shared experts, lm_head) runs ~2x slower there; PCIe Gen4 x16 is the same. Decode would
  land in the mid-20s tok/s.
- `--vram-kv-cap 4096` leaves the 296 MiB VRAM KV pool allocated (26.6K tokens are usable before Tier-2
  kicks in); `--min-vram` auto-sizing assumes all experts in VRAM and is not combined with this mode.

### Recommendation for the real build

1. **Per-layer hot-expert residency** instead of whole layers: the same 3.1-3.9 GiB buys ~2,000-2,500 expert
   slots spread over all 40 layers (top-K by routing frequency); streamed bytes drop with the hot-expert
   coverage. Needs an `expert -> slot` remap (resident slots 0..R-1, staged slots R..) in the 6 kernel
   sites that do `base + eid * stride`.
2. Copy only the needed experts' scale rows (saves up to 3.75 MiB per layer-call = ~25% of the streamed bytes).
3. Keep the shared-expert GEMM on `stream_aux` during staging (overlap ~0.1 ms per layer).
4. Combine with Tier-2 DRAM KV (config B) for long context; the expert streaming cost is independent of context length.
