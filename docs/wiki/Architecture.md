# MegaSlot Architecture

MegaSlot (`megaslot-serve`, maintaining a backward-compatible `nefon-serve` binary alias and transparent `MEGASLOT_*` → `NEFON_*` environment fallback) is a standalone **C++20 + CUDA / ROCm-HIP** inference server with **zero Python at runtime**.

One binary auto-detects and serves four hybrid MoE model families:
1. **NemoChonk-Nano-95B-A7B** (`EXL3-v5` mixed-BPW 24 GB VRAM-resident + native `MXFP4` 3-tier offload)
2. **Qwen4-35B-A3B** (`EXL3 4.0bpw` + PHOTON-DSA v2 + DFly2 / DFlash-2 / MTP + PEFT LoRA + `--max-batch 1..8`)
3. **Qwen3.8-Flash-Next 176B** (`GGUF` 3-tier VRAM/RAM/NVMe offload + Vision `--mmproj`)
4. **Inkling-2-Mini** (`EXL3 4.0bpw` / `GGUF` 48-pass Looped MoE + D-Spark / DFlash-2 tree verify)

---

## 1. Static GPU Arena & Whole-Step Graphs

At startup, MegaSlot allocates a single contiguous **Static GPU Arena** (`--vram-arena-mib`, e.g. `23300` on a 24 GB card) and freezes all scratch, KV, recurrent-state, and expert pools before capturing **CUDA / HIP Graphs** for:
- `M=1` single-token decode (all 40 blocks in one graph replay)
- `M=2..7` speculative verification graphs (`--verify-k-max 1..6`)
- `B=1..8` continuous-batching decode graphs (Qwen4 / Inkling)

Because zero dynamic `cudaMalloc` / `hipMalloc` calls happen after startup, decode latency has minimal jitter and never fragments VRAM during 256K sessions.

---

## 2. How a 95B MoE Fits 100% Inside 24 GB VRAM (`Swift-NemoChonk-95B-v5-EXL3`)

The official `NemoChonk-Nano-95B-A7B-Preview` checkpoint is `177.31 GiB` in BF16 and `58.98 GiB` in MXFP4 (forcing `63%` of experts into system RAM on a 24 GB GPU, limiting decode to `~22–38 tok/s`). MegaSlot's EXL3-v5 loader combines five lossless / near-lossless storage optimizations so **100.0% of all `12,752` trunk + MTP experts stay resident in VRAM**:

| Technique | Footprint Effect | Quality Impact |
|---|---|---|
| **Mixed-BPW EXL3-v5 (`mul1` trellis + WHT-128)** | `2.133 bpw` avg across routed experts; `4–5b` protected backbone (`329` linears) + `6b` `lm_head` | Code PPL `1.0047×` (`KL 0.0086`), Math PPL `1.0132×`, `100%` control-token Top-1 |
| **Layer-Adaptive Aligned-REAM-448** | Merges redundant experts (`512 → 416..480`/layer = `12,544` trunk experts) | Preserves full routing diversity |
| **Per-Layer Dead-Neuron Narrowing** | Narrows inactive SwiGLU/clampedReLU² channels in `6/28` early layers (`FF=4096 → 3328..3968`), saving **`396.0 MiB` VRAM** | Exact zero-activity pruning |
| **Lossless Lingotrim Vocabulary** | Remaps Tekken vocab `262,144 → 147,456` via exact bijection (`vocab_trim_map.json`): `-252.2 MiB` `lm_head` VRAM & `-672 MiB` embeddings | Lossless for DE/EN/Code/Math |
| **Zero-Copy Host-Mapped Embeddings** | Keeps `864 MiB` BF16 `tok_embeddings` in pinned host RAM (`0 MiB` VRAM, single row read/step) | Exact bit-for-bit |
| **`FastMTP-v5-208` Speculative Head** | `208` EXL3-2b experts (`465.1 MiB` VRAM) distilled directly against trunk logits | **`66.3%`** cold accept (`+39.8%` cold speedup) |

**Resulting VRAM Budget (`--vram-arena-mib 23300`):**
- Packed routed experts (`12,544` trunk + `208` MTP = `12,752`): **`19.81 GiB`** (`100.0%` VRAM, `0 MiB` RAM offload)
- Protected 4–6b trunk linears + `lm_head`: **`2.05 GiB`**
- Remaining arena (`~1.44 GiB`): GDP-H3 recurrent states, speculative ring slots (`M=7`), Phase-4A 256K scratch, and optional runtime LoRA / decensor map (`288 KiB`).

---

## 2.5 Native Half-Bit EXL3 (`1.5 / 2.5 / 3.5 bpw`, `mul1`) & `v0.5.1` Kernel Sync

MegaSlot natively supports **Half-Bit EXL3 (`K_BITS = 15 / 25 / 35` -> `1.5 / 2.5 / 3.5 bpw`, `mul1` codebook)** across both core EXL3 dense GEMMs and NemoChonk-95B MoE pools (`exl3_format.hpp`, `mcg_codebook.cuh`, `gemm_trellis_prefill.cu`, `moe_trellis_verify.cu`, `nemochonk_moe_pool.cu`):

| Format | Code (`K_BITS`) | Tile Geometry (`16×16`) | Verified Silicon Parity (`RX 7900 XTX`, `gfx1100`) |
| :--- | :---: | :---: | :--- |
| **`1.5 bpw`** | `15` | `24 uint16` (`48 B / tile`, `KA=1`, `3 bits/pair`) | Bit-exact tile (`0` mismatches), dense & MoE `cos >= 0.9999999` |
| **`2.5 bpw`** | `25` | `40 uint16` (`80 B / tile`, `KA=2`, `5 bits/pair`) | Bit-exact tile (`0` mismatches), uniform `2.5` & mixed `2.5/3.0` + narrowed MoE `cos >= 0.9999999` |
| **`3.5 bpw`** | `35` | `56 uint16` (`112 B / tile`, `KA=3`, `7 bits/pair`) | Bit-exact tile (`0` mismatches), dense & MoE `cos >= 0.9999999` |

- Verified by **`test_exl3_half_bit_parity`** (`63/63 PASS` on RX 7900 XTX, covering `M=1,4,7,32,64`, `NT=0/1`, uniform & mixed `2.5/3.0` + narrowed MoE, plus strict `.mcg` non-`mul1` rejection).
- Paired with upstream `v0.5.1` runtime improvements: `K_BITS=4` RDNA3 WMMA 4× unroll (`lgkmcnt(0)`), `SiLU*up` fusion, **Double-Buffered `SafetensorsLoader`** (`-4.2%` to `-6.0%` faster model boot), atomic `SignalWatcher` graceful 2s shutdown, and optional `MEGASLOT_API_KEY` Bearer auth + CORS.
- **`.mslot` Hashed GPU-Arena Fast Console Boot (`nefon/include/mslot_arena_cache.hpp`):** Persists the initialized VRAM arena (`NMGSLOT1` v1 header, `256 B`, chunked `16 MiB` BLAKE3-256 Merkle leaves, double-buffered pinned DMA staging `--mslot-cache` / `MEGASLOT_MSLOT_STAGING_MIB=256`). Cuts cold Safetensors boot from **`44.13 s`** → **`5.29–6.84 s`** (**`6.46×–8.35×`**, `2.22–3.41 s` GPU restore @ `6.9–10.7 GB/s`, **`4/4` bit-exact SHA-256 parity**; **`6.21 s` / `7.10×`** with `+PrefixRing 8G / Spill 16G`). Currently bypassed cleanly whenever `--lora-slot0`, `--lora-slot1`, or `--lora-runtime` is active.

---

## 3. NemoChonk-95B Hybrid Trunk (`32 × GDP-H3` + `8 × NoPE-DSA`)

NemoChonk-95B interleaves two sequence-mixing mechanisms across 40 blocks (`72` sublayers):
- **32 × `GDP-H3` (Gated Delta Product, rank-3 Householder):** `O(1)` recurrent state per layer (`24` heads × `128×64`, `conv_k=4`), requiring **`12.58 MiB`** total recurrent state across all 32 layers — constant memory regardless of whether context is 1K or 256K!
- **8 × `NoPE-DSA` (No-Positional-Embedding DeepSeek-Style Sparse Attention):** Uses a learned token-scoring indexer (`WHT-128 INT4` quantized in MegaSlot Phase-4A) to attend sparsely over the top-K relevant KV tokens up to `262,144` tokens, with `kvarn-k4v2` quantized KV tiles.

---

## 4. 3-Slot Runtime-LoRA Stacking, Sampler Masks, Steering & Embedded Console APIs

- **Additive 3-Slot Runtime-LoRA Stacking (`128 MiB` Hot-Pool, `0 µs` Swap):** Separates thinking efficiency, persistent workflow habits, and domain skills with zero base weight mutation:
  - **Slot 0 (`--lora-slot0 <dir[:scale]>`, live `GET/POST /api/slot0`):** Always-on reversible `OPSDC` thinking-efficiency adapter (`alpha_0 ∈ [0.0, 1.15]`, zero restart).
  - **Slot 1 (`--lora-slot1 <dir[:scale]>`):** Always-on locked `Δ_t` Pure Thinking / Living Core (`Core_t = Core_0 + Δ_t`, trained fresh from frozen `Core_0` + `40%` Anchor-Replay).
  - **Slot 2 (`--lora-runtime` / `--lora-pinned`, `128 MiB` VRAM Hot-Pool):** On-demand modular domain cartridges (Software/Agentic, Pure UI, Pure 3D) with selective `think`/`answer`/`all` phase gating and zero-copy pointer-swap (`0 µs` swap when resident in the `128 MiB` pool, clamped up to `1024 MiB`).
- **Hard Sampler Masks & Engine Polish:**
  - **Core-v6 Reserved Token Mask (`992..995`):** Masks reserved Core-v6 token IDs `992..995` to `-inf` inside both argmax and sampling paths.
  - **`effort=="none"` Hard Token-`34` `[THINK]` Mask:** Masks `[THINK]` (**Token ID `34`**) to `-inf` when `reasoning_effort="none"`, guaranteeing **exact `0` think tokens** (verified live on RX 7900 XTX).
  - **Turn-End Telemetry Cache (`NemoChonkMoePool::cached_stats()`):** Eliminates blocking GPU→host `cudaMemcpy` calls on `/api/ui-snapshot` and `10 Hz` SSE streams.
  - **`/api/warm` `EffortLog` Wiring & `PriorityTurnGate` Preemption:** Preemptible cache warm-up wired cleanly through `EffortLog` and `SessionParking`, yielding safely on incoming high-priority requests.
- **Conditional Runtime Decensoring (`--decensor`):** Loads a tiny `288 KiB` rank-2 directional steering map across `12/40` hotspot blocks (orthogonalized against prose PCs), with independent `--decensor-strength`, `--decensor-think-strength`, and `--decensor-answer-strength` controls. Zero cost when disabled.
- **Live Observability, Living Core & Optional Studio Companion (`:4482`):**
  - `GET /` serves the zero-dependency **SNES Studio Console Web UI (`v4.1`)** (5 nav entries incl. `STUDIO CHAT` link, `--no-web-ui` headless flag, `--studio-url <url>`, stepped pixel micro-animations honoring `prefers-reduced-motion`) — see [Retro Console Web UI](Retro-Console-Web-UI.md).
  - Optional Python companion **[MegaSlot Studio (`studio/`, `:4482`)](MegaSlot-Studio-Chat.md)** provides a 100%-offline Pixel Chat Cockpit, SQLite WAL/FTS5, Projects + `L3`/`L4b` memories, 4-tier trust + 5-level taint, MCP/Web Hub, and Stage M3 zero-loss APEC compaction (`0 MiB` VRAM, toggleable via `-NoStudio` / `--no-mcp` / `--no-compaction`).
  - `GET /api/live-session` streams passive `pi`/Claude Code/Cursor turns and 4 drift circuit breakers (`PREFIX_BUST`, `CTX_ROT`, `MTP_COLLAPSE`, `LOOP_WARN`) via lock-free hot-path batching (`MEGASLOT_UI_LIVE_MONITOR=0` strips text).
  - `GET /v1/living-core/status` & `POST /v1/living-core/*` aggregate external JSON telemetry and queue validated commands atomically to `pending_action.json` (zero `fork()`/`system()`, lockable via `--living-core-readonly`).
- **API Compatibility:** Native **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`) endpoints plus `/health`, `/api/stats`, `/api/slot0`, `/v1/clm/stats`, and `/metrics` (Prometheus).

---

## 5. `Core v6` Engine Components — Live Silicon `[M]` & Wave-2 `[CPU-verified / Pending GPU Gate]`

### A. Live Silicon Verified `[M]` (`Core v6` + `FastMTP-v6-256 v3`, RX 7900 XTX)
- **VRAM Residency (`23.70 / 24.52 GiB` total):** `10,112 / 10,112` routed experts (`9,856` trunk + `256` MTP) reside `100%` in VRAM in **`19.52 GiB`**, alongside Slot 0 (`110.8 MiB`), Slot 2 (`27.7 MiB`), Decensor (`288 KiB`), and the fixed **`8 MiB`** StreamIndex buffer.
- **Block 1 — Coalesced M-Tiled Transposed-B Runtime LoRA (`nemochonk_lora.hpp`, `NEFON_LORA_COALESCED_MTILED=1`):** Replaces legacy `[out_dim, rank]` B loads with transposed `[rank, out_dim]` coalesced tiles while hashing LoRA B in canonical `[out_dim, rank]` order so `=0`, `=1`, and older builds share identical prefix-cache fingerprints. Cached once per process via `lora_coalesced_mtiled_enabled()`.
  - **Honest Launch-Latency Bottleneck `[M]`:** Active Slot 0 (`152` targets × 2 stages = **`304` serialized HIP launches**) adds **`~5.8 ms/step`** on `gfx1100` due to wave-drain launch latency (`~18 µs/launch`, **not** HBM bandwidth). Addressed by **P2-B** vertical 3-slot fusion (`912→304` nodes), upcoming horizontal shared-`x` fusion, and **P2-A** `OP-Diag` (`0.00 ms/step`).
- **Block 2 — Key-Outer `StreamIndex` (`nemochonk_stream_index.hpp`, `NEFON_DSA_STREAM_INDEX=1`):** Tiles prefill scoring over `M_Q=64` queries × `B_K=65,536` keys (`8 MiB` BF16 / `<= 16 MiB` FP32 fixed score buffer for **any** `max_seq_len >= 1`, no 4M ceiling) and switches decode to partition-merge Top-K (`P <= 64`). Permanently eliminates the **`>599K` FP32 decode buffer overflow** in both `=1` and legacy `=0` modes. Paired with the persist-loop fix and **`-7.5f` INT4 DC-bias fix** (`(u - 7.5f) * sc`, mid-riser symmetric quantization).
- **Block 0 — Zero-Copy Pinned DDR5 (`probe_wsl2_pinned`):** Proven up to **`9.50 GiB` monolithic** and **`9.844 GiB` slabbed** via `hipHostMallocMapped` on WSL2 RX 7900 XTX (`ZERO_COPY_4M_OK`).

### B. Wave-2 `[CPU-verified / Pending GPU Gate]`
- **Block 3 — Exact Union Verify `M <= 11` (`nemochonk_exact_union.hpp`, `NEFON_DSA_EXACT_UNION_VERIFY=1`):** Deduplicates per-row DSA Top-K indices (`M ∈ [2..11]`, `K ∈ [1..4096]`, `N <= 45,056`) via Wave32-safe LSD 8-bit stable radix sort (`3` passes `<= 16,777,215` tokens; `4` passes up to `2^31 - 1`) and bit-exact indirect remap preserving `k=2048` softmax parity at **`0.00 MiB` extra VRAM** (reusing `d_scratch_bf16_`). Optional opt-in **`NEFON_MTP_TRUNK_SEEDED_UNION=0`** (`+0.173 MiB` VRAM, `kMtpSeedWindowTokens=256`, `kMtpSeedMaxCap=45,312`). Compile-checked on `gfx1100`: `5–40 VGPRs`, `0` spills, `16 waves/SIMD`.
- **Block 4A — Certified Pruning Core (`nemochonk_wbalsa.hpp`):** Header-only `W-BALSA-38` (`38 B/tok`), `RQ-BALSA-28` (`28 B/tok` w/ bit-15 free OOD Vault flag), `Page-BALSA` (`PageBalsa64` & `68 B` `PageBalsaBucket68`), and `GVR` threshold seeding. Enforces subspace **`R-WHT-64⊕64`** (and `R-WHT-32⊕64⊕32`), Tikhonov-floored biorthogonal basis (`1e-2`), dequantized-INT4 `FP8 E4M3FN ceil` / `FP16 ceil` norm certificates, and tight negative-head bounds (`w_h < 0`). SymPy-proven `0` FN / `0` violations across `100K` pairs & `65K`-key sweeps; **`+10.09 dB`** prefix SQNR.
- **P2-A — `OP-Diag` EXL3 Scale-Shadow (`nemochonk_opdiag_shadow.hpp`, `NEFON_OPDIAG_SHADOW=0` opt-in):** Keeps an immutable compact binary16 host snapshot (`~28.875 MiB` for `Core v6`'s `9,856` experts × 2 × `768`) of `w1.suh` / `w2.svh` Hadamard scales, embedding into FP32 during recomposition with soft cap `L_t=0.28f * tanh(delta / L_t)`, up to `kMaxOpDiagSlots=8`, `OPDG` v1 binary + SafeTensors loader, and optional protected top-8 singular-mode guard. **`0.0 MiB` extra VRAM**, `0` graph recaptures, **`0` ULP drift** across `10,000` random multi-slot swaps, `0.099 ms` sparse swap, **`0.00 ms/step` decode overhead**.
- **P2-B — Fused Vertical 3-Slot Runtime LoRA (`nemochonk_runtime_lora.cuh`, `NEFON_LORA_FUSED_MULTISLOT=1`):** `launch_nemochonk_runtime_lora_add_3slot` collapses Slot 0 (direct) + Slot 1 (direct) + Slot 2 (indirect 0-µs hot-pool pointer) into one Stage-1 + one Stage-2 kernel pair per target (**`912 → 304` graph nodes** across `152` targets, `1×` `x` load, `1×` `y` RMW, `0.0 MiB` extra model VRAM, honors `d_early_stop`). Compile-checked on `gfx1100`: `45/28 VGPRs`, `0` spills, `16 waves/SIMD`. Clean fallback to 3 sequential launches when `NEFON_LORA_FUSED_MULTISLOT=0` or `NEFON_LORA_COALESCED_MTILED=0`.
- **P2-C — Session-Slots Stufe 1 (`nemochonk_session_scheduler.hpp`):** Pure C++20 state machine (`105/105 ASan+UBSan PASS`) providing:
  1. `HotSlotPool` (`4–8` DDR5 hot-slots; default `8`, range `1..16`, `30.19 MiB` FP32 GDP-H3 state each: `24.00 MiB` SSM + `6.1875 MiB` conv) with indirect device-table IDs (**`ROCm/hip#3887`** — zero baked device pointers in graphs) and explicit `hipEvent` sync / `1.2 ms` fallback flag (**`Strata-rdna3#14`**).
  2. `ToolWaitArbitrator` (`NEFON_TOOLWAIT_PREEMPT=1`, `NEFON_TOOLWAIT_TTL_MS=30000` clamped `[1000..300000]`): `RUNNING → TOOL_WAIT_HOT` protects primary 4M KV + VRAM index (`0 B` eviction) while admitting non-evicting guests inside a `16–32 MiB` budget.
  3. `QuantumYieldController`: token-quantum time-slicing (default `64` tok, `0 = off`) with round-robin fairness.
  4. `WarmChunkPreemptGuard` (`NEFON_WARM_CHUNK_PREEMPT=1`): `512`-tok chunk-granular `/api/warm` cancel (`<= 511` tok waste, valid GDP-H3 state at commit boundary).
  5. `HybridCowPrefixTree`: content-addressed refcounted `256`/`512`-tok CoW KV/index pages decoupled from fixed `30.19 MiB` GDP-H3 checkpoints.
  - Paired with the **one-way post-think persistent-verifier latch fix** (`observe_think_phase(false)` in `nemochonk_http_server.hpp`), permanently disarming the verifier after `[/THINK]` so stray `[THINK]` tokens inside `delta.content` cannot inject verification cues.
