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

## 5. `Core v6` Engine Components — Live Silicon `[M]` (`8b8ab59`), Opt-In GPU-Verified & `8M–10M` Wave-4 Plan

### A. Live Silicon Verified `[M]` (`8b8ab59` — `Wave 3B` / `Block 1D` + `Phase B1` + `Phase C-1 Software Full` + `2× OP-Diag` + `Block-7A` HTTP on `:4481`)
- **Gate, Residency & CLM:** **`50/50` CPU CTests PASS** + **`436/436` 2-Pass RX 7900 XTX GPU Parity Gate PASS** (both `=1` & `=0`). **`23,704.5 / 24,516.8 MiB` GDDR6** (**`812.3 MiB` free**), `10,112 / 10,112` routed experts (`100%` VRAM, `0.0 GiB` DMA), `FastMTP-v6-256 v3`, `Decensor v6`, fixed `8 MiB` `StreamIndex` buffer, and **`CLM` Tier-1 `683,174` entries** (`scope_id=0`, balanced across `E:\DEV`, `E:\AI`, `C:\AI` + live chat).
- **Block 1 / P2-B / Block-1C / Block-1D LIVE (`NEFON_LORA_COALESCED_MTILED=1`, `NEFON_LORA_FUSED_MULTISLOT=1`, `NEFON_LORA_QKV_2STAGE=1`, `NEFON_LORA_VEC4=1`, `NEFON_LORA_FUSED_CLAMPED_RELU2=1`):** Transposed-B coalesced tiles, vertical 3-slot fusion (`912 → 304`), 2-stage horizontal `{wq,wk,wv}` + 3-slot LoRA (`912 → 144` launches/step; supersedes `NEFON_LORA_SINGLE_PASS=0`), plus **Block-1D `global_load_b128/b64` + `BT=32` (`out_dim<=1024`) + fused `LoRA-Stage2+ClampedReLU2`**: 24 `gfx1100` Wave32 kernels (`0/0` spills, `16 waves/SIMD`), **`−32` kernels & `−32` FP32 RMWs/step** (`19.1–20.6` → **`17.18–18.10 ms/step`**).
- **All 3 LoRA Slots + 2× `OP-Diag` EXL3 Scale-Shadow LIVE (`0.00 MiB` extra VRAM, `nemochonk_opdiag_shadow.hpp`):** `Slot 0` (`opsdc_bf16`, `110.76 MiB`), `Slot 1` (`Phase B1 Super-Living-Core EMA`, `55.38 MiB` + 2-scale `OP-Diag`), and `Slot 2` (`Phase C-1 Software Full`, `110.75 MiB` Hot-Pool, `0 µs` swap, **`32/32 = 100%` Held-Out** + 4-scale `OP-Diag` `112/112` tensors `suh1/svh1/suh2/svh2`). Immutable Host-RAM binary16 base shadow embedded to FP32 (`0` ULP swap-drift, per-slot `outer_limit` clamp, `/api/stats.opdiag`).
- **Block 2 + Block 3A + Block 7A HTTP LIVE:** Fixed `8 MiB` `StreamIndex` (`NEFON_DSA_STREAM_INDEX=1`), exact union verify (`NEFON_DSA_EXACT_UNION_VERIFY=1`, `M <= 11`, `0.00 MiB` extra VRAM), and **4 live Block-7A HTTP endpoints** (`/api/deltaseam/inject|status`, `/api/mcard/attach|detach` + `/api/stats.deltaseam`, `Defect-D6`: `m<=3`, `K_card<=768`, `eta in [0,2]`, 1:1 with `studio/corpus.py`).
- **`W3A-5` & `W3A-6` (`nemochonk_http_server.hpp`):** `kDefaultMaxToolNudges=0` on active tool rounds + `tool_xml_in_think` immediate disarm (`W3A-5`), and `ThinkLoopDetector` user-prompt quote exclusion (`W3A-6`) — verified live in Studio `PERSIST` runs.
- **Hardware Probes `[M]`:** `probe_wsl2_pinned` → **`ZERO_COPY_4M_OK | monolithic 9.500 GiB | slabbed 9.844 GiB`** (`8.50 GiB` 4M `K4V2` + `864 MiB` `tok_embeddings` PASS). Real Ryzen 9 7950X3D DDR5 BW = `63.58 GB/s` (16T phys), `4,608 B` page-gather `44.3–50.1 GB/s`, `H_idx=4, M=1 @ 4M` AVX-512 VNNI = **`0.521–1.846 ms` cold (`0.269–1.244 ms` warm)** @ `S=0.5–2%`, while `M=7` verify routes over **PCIe 4.0 GPU (`5–16×` faster than CPU)**.

### B. GPU-Verified Opt-In Subsystems (`436/436` 2-Pass Gate PASS, `=0` Default)
- **`Page-BALSA-64` (`NEFON_DSA_PAGE_BALSA64=0`):** **`130.00 MiB @ 4M`** (`32.50 MiB @ 1M`) across all 8 DSA layers, proven **signed-`w_h` ReLU `0-FN` certificate** (**`93.75%` pruned**, `0/100K` FN vs `51%` naive unsigned), `Dual-Page-BALSA`, Cross-Layer Warm-Start, `0/0` spills (`16/10/16 waves/SIMD`).
- **`Block-WY GDP-H3` 2-Slot Shadow (`NEFON_GDP_WY_SHADOW=0`):** **`−150.9 MiB @ K=6`** / **`−271.7 MiB @ K=10`** (`5` kernels `0/0` spills, `WY-FP64` `4.43×/16.31×` more accurate than `SeqFP32`).
- **Selective Slow-Head `CDER` (`NEFON_GDP_CDER_MODE=0`) + `nemochonk_engine.cu:6510` `M<=8` Bugfix:** Smooth `α_ref=0.99` slow-head scaling for `L > 262K` (`0` clamped heads, `1.0×` local SNR, `0` change `<= 262K`).
- **2-Stream Branch DAG (`NEFON_MOE_SHEXP_PARALLEL_DAG=0`):** `Shared-Expert || MoE Routed` (`d_shexp_routed_out_`) — kept off pending ROCm 7.2 `MEMORY_APERTURE_VIOLATION` scratch fix.
- **Other Opt-In Subsystems:** `LongCtx4MController` (`W3A-3`, 9 default-`0` flags), **Block 3B** (`NEFON_MTP_TRUNK_SEEDED_UNION=0`, `+0.173 MiB` VRAM), and **P2-C** (`nemochonk_session_scheduler.hpp`, `105/105 ASan+UBSan PASS`).

### C. Workstation-Safe `8M–10M` Target & Wave-4 4-Model Consensus Plan
- **Workstation-Safe Long-Context Target:** **`8M` lossless `K4V2`** (`22.8 GiB` max DDR5, `+24.2 GiB` OS/Chrome/IDE headroom, `72.3 MiB` Design-A 3-Tier Louver VRAM) / **`10M` `K3V2+HH-V4`** (`~21.1 GiB` max DDR5), backed by **Lazy `256K`-Chunk DDR5 Allocation** (`~0 GiB` DDR5 on short chats `≤256K`).
- **Wave-4 Architecture Direction (4-Model Consensus):** `Direct-Epilogue W1 + Dual-Epilogue A2`, `K4V2` VRAM Hot-Tier / `Wave-Union DSA`, `WMMA-16` Dense Tile + `Zipf-Grouped MoE`, `Lazy Deferred LDS Left-Fold M<=32`, `W14-1 Fast-Apply + Unified k*`, and `Louver-GESR` + `0B Global / 4B Codebook Stein-MC-DSA` + `YaRN-lnN` + `Selective β-CDER`.
