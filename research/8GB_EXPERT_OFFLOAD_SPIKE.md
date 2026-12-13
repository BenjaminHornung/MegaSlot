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

---

## Stage B: hot-expert residency (`--experts-hot-per-layer R`) — decode-focused, 2026-12-13

### Design (no kernel changes)

All 40 layers keep their 256 experts pinned in DRAM (`--experts-on-host 40`, 15.15 GiB). Each host layer also
owns a small per-layer VRAM table `[R hot rows | 8 staging rows]` with the same 9-array layout (R=50 ->
87.85 MiB per layer, 3.43 GiB for 40 layers). The M=1 decode hook reads the 8 routed ids on the host,
remaps them to table rows (hot -> its row, misses -> the next staging row, copied on demand: 3 x 512 KiB
trellis + 6 scale rows per miss) and uploads the slot ids; every downstream kernel still does
`base + id * stride` on that single table. Prefill and the M>=2 verify keep the shared full table
(stream everything, ~20 ms per layer per chunk for prefill - amortised).

Hot set = top-R experts per layer by decode routing frequency, dumped at shutdown
(`NEFON_EXPERT_HOT_DUMP=<file>`, format `L <layer> <total> c0 .. c255`) after a calibration run and
loaded at boot (`NEFON_EXPERT_HOT_FILE=<file>`). The MTP block never uses host residency.

### Routing skew (calibration: 10 prompts, 3,990 decode tokens, 31,920 expert draws per layer)

| top-K experts / layer | 8 | 16 | 32 | 50 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|---|
| coverage of token-expert draws (mean over 40 layers) | 15.6% | 26.0% | 42.2% | **56.0%** | 64.5% | 79.1% | 88.8% |
| per-layer min / max at K=50 | | | | 42.2% / 62.7% | | | |

Qwen's load-balanced router is only mildly skewed (layer 0: hottest expert 572 draws, median routed
expert 113), so residency buys bytes roughly linearly in R: at the 8 GiB budget (~3.5 GiB for tables)
R=50 removes 56% of the streamed expert bytes.

### Decode speed (pure M=1, drafting off, `--vram-arena-mib 7500`, 10 prompts x 400 tokens, temp 0)

| config | nvidia-smi | VRAM KV | misses / layer / token | decode (mean of 10) | vs all-VRAM |
|---|---|---|---|---|---|
| all-VRAM baseline (graph M=1 path) | 23.9 GiB | 455K tok | 0 | **168 tok/s** | 1.0x |
| 8 GB, all 40 layers streamed (R=0) | 7,8xx MiB | 349K tok | 8.0 | 23.5 tok/s (A 23.5 / B 23.5) | 0.14x |
| 8 GB, **R=50 hot** (seen set A / unseen set B) | **7,823 MiB** | 65K tok | 3.5 (hit rate 56.0%) | **49.9 tok/s** (A 49.6 / B 50.2; repeat 49.9) | **0.30x** |
| 8 GB, R=50 hot + DFly2 speculative | 7,8xx MiB | 65K tok | - | 33.7 tok/s (spec=64-110 steps/req, acc 0.48-0.94) | 0.20x |

Linear fit t = a + b * misses_per_layer: b = 5 ms per miss-per-layer-set (= 0.125 ms per miss per
layer, 1.5 MiB at ~12.5 GB/s effective incl. 9 copy launches), a = 2.5 ms -> the fixed per-layer
cost (host sync + kernel launches) is only ~6% of the token time; **decode is purely PCIe-byte-bound**.
Extrapolation: R=128 (88.8% coverage, 8.2 GiB of tables - does not fit) would give ~140 tok/s.

Speculative decoding hurts here: each verify step (M>=2) routes through the shared table and streams up
to 64 experts per layer (3.8 GiB per step); the adaptive controller still spends 25-35% of steps there.
The engine prints a warning at boot; run the 8 GB hot mode without `--dfly2` until the verify path is
hot-aware (would need S~24-32 staging rows per layer or a two-base kernel variant).

### Correctness

- `NEFON_EXPERT_SELFCHECK_LAYER=39` with a hot table: shared table 9/9 arrays IDENTICAL, hot table
  50 rows x 9 arrays 0 mismatches.
- Greedy text R=0 (everything through the shared table) vs R=50 (hot rows + remap): **10/10 prompts
  byte-identical** over the first 6000 chars of reasoning (same eager single-stream kernels).

### Bugs hit while building it (both fixed, worth remembering)

- `table_view()` stepped rows by the *whole-table* trellis size (128 MiB) instead of the per-row
  512 KiB -> scale pointers 96 GiB past the table; `cudaMemcpy` then SEGV'd inside libcuda with no
  CUDA error. Diagnosed by `cudaPointerGetAttributes` on each pointer (type 0 = unregistered) under gdb.
- `host_rows()` indexed experts by 128 MiB instead of 512 KiB -> expert 3 read past the pinned block
  (SEGV). Symptom: crash only when ALL layers were host (first host layer used to be layer 10 and the
  self-check only compared the staged bytes of experts it had copied successfully).

### Verdict Stage B: PARTIAL - hot residency doubles decode (23.5 -> 49.9 tok/s) for +3.4 GiB VRAM

Given an 8 GiB card, when 50 of 256 experts per layer are kept hot in VRAM and the rest stream from
DRAM, then decode doubles versus streaming everything, generalises to unseen domains (hit rate 56% on
both sets), is bit-exact, and is still 3.4x slower than all-VRAM because the router is balanced. The
next real lever is not more hot rows (R=128 does not fit) but fewer bytes per miss (prefetch the next
layer's misses during the current layer's compute is impossible for M=1 - the router depends on the
previous layer; a 2-token verify with hot-aware staging is the realistic path) or accepting ~50 tok/s.

## Stage C: does speculative decoding (MTP / DFly2) help in the 8 GB streaming mode? — measured 2026-12-13

No DFlash drafter exists in the engine; the available drafters are the checkpoint's own MTP head (`--mtp`)
and DFly2. To give them a fair chance the M>=2 verify path was made hot-aware (`ExpertStager::stage_decode_verify`:
remaps the top-k ids AND the router worklist `items[].expert_id` through a 256-entry LUT to the per-layer hot
table, copies the misses into the staging rows, falls back to the shared table when the batch has more
distinct misses than staging rows). Staging rows raised 8 -> 12 (`DECODE_STAGE_SLOTS`): fallback rate of
M=2 verify batches dropped from 22% to 1.7%.

| mode (10 prompts x 400 tok, temp 0, 7.5 GiB arena) | decode | draft acceptance | notes |
|---|---|---|---|
| all-VRAM pure M=1 | 168 tok/s | - | reference |
| all-VRAM + MTP `--draft-k 1` | 138-158 tok/s | **0.04-0.14** | the MTP head of this fine-tune is useless (same acc in VRAM) |
| all-VRAM + DFly2 `--draft-k 1` | 162-181 tok/s | 0.44-0.57 | break-even with pure M=1 |
| all-VRAM + DFly2 k=5 + ngram draft (earlier) | 150.6 @2.9K, 120 @68K | 0.60 | below pure M=1 |
| 8 GB R=44 pure M=1 | 47.1 tok/s | - | reference at this R |
| 8 GB R=44 + MTP k=1 (hot-aware verify, S=8) | 38.5 (-18%) | 0.06-0.24 | 39% fallbacks |
| 8 GB R=44 + DFly2 k=1 (hot-aware verify, S=8) | 42.0 (-11%) | 0.30-0.59 | 22% fallbacks |
| 8 GB R=42 + DFly2 k=1 (hot-aware verify, **S=12**) | 44.7 (~break-even vs ~46) | 0.38-0.62 | 1.7% fallbacks; 6.2 distinct misses / layer / verify step |

Why it cannot win here: verifying M drafted tokens needs ~8M expert draws, and for an MoE the weight bytes
scale with tokens, not steps - in streaming mode bytes = PCIe time. Measured overlap between the two
tokens of a verify batch is only ~20-25% (6.2 distinct misses vs 7.7 expected independent at 50% hit
rate), so a verify token costs ~0.8x an M=1 token (18 vs 21.7 ms); with acceptance ~0.5 the step yields
1.5 tokens and the drafter + fixed costs eat the rest. Even a perfect drafter caps at ~+10-15%.

Also noted: the adaptive spec controller decides on per-step latency, not tokens/s, so it under-uses verify
when a verify step is slower than an M=1 step even though its tokens are cheaper; and for this
Qwen4-35B-A3B checkpoint speculative decoding does not pay even in full VRAM (M=1 graph path 168 tok/s vs
150 with DFly2 k=5) - the 3B-active-param M=1 step is already too cheap for the verify weight traffic.

**Verdict Stage C: NO - neither MTP nor DFly2 speeds up the 8 GB mode (nor the all-VRAM mode for this
checkpoint).** Keep `--no-dfyl2`/no MTP in the small-VRAM mode; spend the VRAM on hot rows instead.
