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

## 5. `Core v6` Engine Components — Live Silicon `[M]` (`9b5a770`), Wave-4B Foundations `[C]` & `8M–10M` `QKLT` Plan

### A. Live Silicon Verified `[M]` (`9b5a770` — `Wave 4A` + `--no-dsa-kv-host` + `W4-PERSIST-2` + `Phase C-2a` + `Block 1D` + `2× OP-Diag` on `:4481`)
- **Gate, Residency & CLM:** **`54/54` CPU CTests PASS** + **`920/920` 2-Pass RX 7900 XTX GPU Parity Gate PASS** (`460×2`, `0` failures). **`24,204.5 / 24,516.8 MiB` GDDR6** (**`312.3 MiB` free**), `10,112 / 10,112` routed experts (`100%` VRAM, `0.0 GiB` DMA) **plus `480 MiB` full `262K K4V2` cache 100% in VRAM** (`--no-dsa-kv-host`, `--vram-arena-mib 23800`), `FastMTP-v6-256 v3`, `Decensor v6`, fixed `8 MiB` `StreamIndex`, and **`CLM` Tier-1 `682,121` entries**.
- **Opus Hebel B (`--no-dsa-kv-host`) + Block 1D LIVE:** Removes PCIe `/dev/dxg` KV scatter up to `262K` on top of Block-1D `VEC4` + fused `LoRA-Stage2+ClampedReLU2` (`24` `gfx1100` Wave32 kernels, `0/0` spills): Short decode **`16.41–16.69 ms/step`** (Short Math **`190.3 tok/s`**), **`17.6K` NIAH Decode `22.82` → `19.29 ms/step` (`−15.5%`!), Prefill `3,069 tok/s`**.
- **All 3 LoRA Slots + 2× Slot-2 Cartridges + 2× `OP-Diag` LIVE (`0.00 MiB` extra VRAM):** `Slot 0` (`opsdc_bf16`, `110.76 MiB`), `Slot 1` (`Phase B1 Super-Living-Core EMA`, `55.38 MiB` + 2-scale `OP-Diag`), `Slot 2` **`c1_software`** (`110.75 MiB` Hot-Pool, active default, 4-scale `OP-Diag`) + **`c2a_ui_text`** (`Phase C-2a` GUI-Agent, `55.38 MiB` Host-Cold, live hot-swap `0.14–0.23 s`).
- **`W4-PERSIST-2` + `W3A-6` + Block-7A HTTP LIVE:** Tool-aware persistent verification (`kDefaultMaxToolNudges=3`, clamped `[0, 8]`, HTTP `400` on invalid types, preserving all tool-XML / `close-think` / post-think hard disarms — verified live with attached tool schema at `187.3 tok/s`, `0` XML leak), `ThinkLoopDetector` prompt-quote exclusion, and 4 live Block-7A HTTP endpoints (`/api/deltaseam/inject|status`, `/api/mcard/attach|detach`).

### B. GPU-Verified Opt-In Subsystems (`920/920` 2-Pass Gate PASS, `=0` Default) & Wave-4B Standalone Foundations `[C]`
- **`Page-BALSA-64` Stage-2 (`NEFON_DSA_PAGE_BALSA64=0`):** `12/12` captured HIP-graph E2E GPU parity cases PASS (`FP8` + `INT4`, `M ∈ {1,2,7}`, `0-FN=0`, `56 KiB` non-aliased `d_pb64_prev_topk_`, `0/0` spills). Real **`76,186`-token** mixed Code+Docs+DE probe (`OBSIDIAN-COMPASS-88341` PASS, `tau_active=M/M`, `ovf=0`) empirically measured **`100%` survival (`1191/1191` pages)** on heterogeneous real text — validating External Opus Paket 2 and pivoting `8M` indexing to **`QKLT`**.
- **`Block-WY GDP-H3` 2-Slot Shadow (`NEFON_GDP_WY_SHADOW=0`) & Selective Slow-Head `CDER` (`NEFON_GDP_CDER_MODE=0`):** `−150.9 MiB @ K=6` / `−271.7 MiB @ K=10`; smooth `α_ref=0.99` for `L > 262K` + `L6510` fix. (`NEFON_MOE_SHEXP_PARALLEL_DAG=0` stays off pending ROCm 7.2 scratch fix.)
- **Wave-4B Standalone Headers `[C]` (`9b5a770`, `54/54` CPU+ASan PASS, audited):**
  - `W14-1` (`nemochonk_fast_apply_drafter.hpp`): `43 ns/step` edit drafter, `0/4,000` Dinkelbach `k*`, `TVD=4.34e-17`.
  - `W4-B1` (`nemochonk_mc_dsa_stein.hpp`): `0 B` global / `4 B` 16-atom codebook `Stein-MC-DSA`, per-head `YaRN/SSMax ln(N)`, coupled `Selective β-CDER` (`240/240` ASan PASS).
  - `W4-B2` (`nemochonk_lazy_kv_ring.hpp`): Workstation-safe `8M–10M` Lazy `256K`-chunk `2 MiB`-THP unpinned DDR5 pool (`~0 GiB` on short chats `≤256K`), `C=4` staging ring, `HotKvLruTracker` (`94.5–97.6%` PCIe elimination, `24,703/24,703` ASan PASS).
  - `W4-B3` (`nemochonk_ghost_looper_gate.hpp`): `6-Weight Bayes Mixture <= ln(6)` regret, centered union Top-64 FD gate, `n+1` frontier verifier (`TVD=1.68e-16`), precision-aware controls (`117,257/117,257` ASan PASS).

### C. Workstation-Safe `8M–10M` Target (`QKLT` Pivot)
- Real `7950X3D` `1.5 GiB` unpinned DDR5 gather `[M]`: `2 MiB`-THP + `256 B`-pad / `B>=8` page clustering hits **`30.3–31.8 GB/s`** (`U=5500`, `C=4 = 0.523 ms`) and **`40.4–49.4 GB/s`** (`U=2048`, `C=4 = 0.184 ms`).
- Combining `W4-B2` Lazy `256K`-Chunk DDR5 Pool + **`QKLT` (`K2V2` `14.2 GiB @ 8M` + `9–16 B` VRAM token-sketch)** + `W4-B1` `Stein-MC-DSA` targets **`8M–10M` native** while keeping **`≥25–33 GiB` host RAM free** for Windows + Chrome + IDEs + Studio.

### D. Overnight Wave-4C/4D + Persistent-Chat Fixes + Opus Audits (`04b5ff2..46e906b`, CPU-verified `[C]` — Opus gate CLEAR, opt-in toggles off)

Pushed range on `fork/feat/nemochonk-engine` (0 % GPU, isolated swarm build): `04b5ff2` → `1484f3a` (Wave-4C) → `1551b52` (W4-B3 v2, Packet #8) → `a0e9547` → `c6093e7` (persist) → `7b16e47` (Wave-4D) → `364b941` (Audit #1) → `ce21ae2` (Audit1b) → `3b62808` (Audit #2) → `a0afddb` (docs) → `46e906b` (Audit2b, final). Full log: [`docs/engine_overnight_log_2026_12_23.md`](../engine_overnight_log_2026_12_23.md).

- **Wave-4C — native `1M/8M` addressing safety `[C]` (`1484f3a`):** `nemochonk_1m_safety.hpp` + 140 64-bit `size_t` kernel promotions (`nemochonk_kernels.cu/.cuh`); `NEFON_ALLOW_EXTRAP_CTX`; `NEFON_NEMOCHONK_IDX_HOST` auto policy (VRAM `≤1M`, pinned host `>1M`, WSL2 `9.5 GiB` budget warn); `NEFON_DSA_PER_HEAD_ALPHA` opt-in (`0`-ULP no-op when empty/`1.0`; alpha regime bit `1<<21` in all 3 graph keys); `CoreV6AuditDumper` `CV6DUMP1` (opt-in `NEFON_COREV6_AUDIT_DUMP`, graphs forced off while enabled, LayerNorm before dump, keys/queries/MoE-topk hooks) + `scripts/eval_core_v6_dump.py` 6-gate evaluator; prefix capture guard (batched `≤128`, chain-position cap, pinned-foreign effective cap, whole-chain root restamp); `nemochonk_tombstone_journal.hpp` (`TombstoneBitmap` `1 MiB` @8M, `FileSpanIndex`, `AppendOnlyHunkJournal`, 0-Change Certificate, `DsaReverseAttentionIndex` `1.06 MiB` @8M); `NEFON_HTTP_MAX_PAYLOAD_MIB` `64..512`; `.mslot` `dsa_idx_host` fingerprint byte. Tests `[C]`: `test_longctx_1m_cpu` 539 · `test_corev6_audit_dump_cpu` 48 · `test_tombstone_journal_cpu` 54,546.
- **W4-B3 v2 (Opus Packet #8) `[C]` (`1551b52`):** `VilleEValueGate` **session-level-only** (external observations = user text + tool outputs; decode-time streaming E-value on self-generated tokens killed, `E[log(p_g/p_0)] = -KL <= 0`; self-generated/unknown source = strict no-op + rejected counter); `RunningProductClamp` `M_cur <= 1.25` over looped hard blocks `{17,22,27,32}` (equal-share, float-safe `nextafter` bound; non-hard blocks symmetric `±3 %`); Fixed-Share(`1/T`) mixture replaces static Bayes; `SpecGateRollbackBuffer<32>` requires explicit `VilleObservationSource`. Tests `[C]`: `test_ghost_looper_gate_cpu` 347,987 · `test_lazy_kv_ring_cpu` 24,788 · `test_mc_dsa_stein_cpu` 276.
- **Persistent-chat fixes `[C]` (`a0e9547`, `c6093e7`, hardened in `364b941`/`ce21ae2`/`3b62808`/`46e906b`):** P1 budget-notice/`tool_choice=none` → no-tool cue + separate `persistent_budget_notice` JSON field (stop-reason string untouched); P2 cue-echo hard-stop (`cue_echo`, 48-char `think_tail` window, checked unconditionally before goal-met); P3 content anti-loop `PersistentContentLoopGuard` (union 24-gram coverage `≥990‰` **and** lexical `≥300‰` sustained 32 checks (~2048 tokens), 8 KiB cue/notice tail, tool-call latch, raw token IDs for repeat detection (digit-varying periodic content — counters/logs/SQL/figures/JSON records — NOT cut; missed counter loops acceptable) + UTF-8 Unicode letter lexical counting (Cyrillic/CJK/Hangul/kana/Latin-1); `NEFON_PERSISTENT_CONTENT_ANTI_LOOP` default on in persist); early goal-met `[VERIFIED]/[GOAL_MET]` honored at first think-close (must END as token/own line, negation guard stops at sentence boundaries); request-entry deadline `req_start_tp` (clock includes prefill/queue).
- **Wave-4D `[C]` (`7b16e47` + Audit2 `3b62808`):**
  - `nemochonk_qklt_kv.hpp` (header-only, **not yet wired into engine**): Hybrid QKLT-K32 (32 B K) + WHT-V2 (96 B V, never QKLT-V) + 512 B/256K-chunk FP16 V-mean (`V_c = V − mu`; attention-output error `0.0521 → 0.0271` on common-mode V) + unweighted residual outlier store (2 % cap, 4-bit overflow) + rank-invariant R-QKLT L1 sketch (`{14,6,6}`, `≤600 MiB` @8M) + Cauchy-Schwarz certified bound (fail-closed `+inf`, FP32 rounding term). Exact budget **`204.335 B/tok/layer`** (nominal 138 payload / 202 incl. 64 B L2) → **exact `12.771 GiB` @ `8M×8`** (projected `12.772`; nominal `12.625`). Test: `test_qklt_kv_cpu` 89,972 (overflow counter reported N/A in auto mode; fail-closed cert still `0.99997`).
  - `nemochonk_gdp_vgpr_fold.cuh/.cu`: K3 0-LDS GDP-Left-Fold HIP port; shipped object **`145 VGPR, 0/0 spills, 0 LDS, 0 v_dual`** via CMake per-source `-mllvm -amdgpu-enable-vopd=0 -ffp-contract=off`; bit-exact CPU `0/8,515,584` over `a=0..32` (`test_gdp_vgpr_fold_cpu` 51); GPU parity `test_gdp_vgpr_fold_parity.cu` compiled only, never run; opt-in `NEFON_GDP_VGPR_FOLD=0` default off, init-once toggle, never flip mid-session (state layout differs).
  - `nefon/tools/megaslot_clm_pack.cpp`: `megaslot-clm-pack` Tier-2 offline packer, NFPCK v2 container (52-B stride inert CLM records, `model_hash64=0` adopt, flags bit0 pack / bit1 `--clm-cold`), lossless, `>64 MiB` Tier-1 bypass, verify/extract/dry-run/self-test, hardening (path traversal/OOB/header parse/collision fixes); `test_megaslot_clm_pack.py` 16/16 + `--self-test` OK; **server-side pack reader still open** (pack payload inert as CLM records; re-pack note: NFPCK v2, sidecar flags not checked for hand-crafted packs).
  - `nemochonk_fast_apply_optin.hpp`: W14-1 `NEFON_FAST_APPLY_DRAFT=0` opt-in (zero-heap/no-op when off; lazy drafter when on); `test_fast_apply_optin_cpu` 59.
  - `nemochonk_tombstone_http.hpp`: opt-in HTTP/state bridge (`GET /api/tombstone/status`, `POST /api/tombstone/apply`, `NEFON_TOMBSTONE_JOURNAL=0` default, zero overhead when off, shared `2^20` token limit, atomic `append_tokens`, `request_id` idempotency, snapshot op-log with fsync/ENOENT handling); header-only, **routes NOT yet wired into server**; `test_tombstone_http_cpu` 5,724.
- **Audit2b `[C]` (`46e906b`, final):** loop-guard digit normalisation reverted — raw token IDs (`push(tok)`; `normalized_ring_token` removed; digit-varying periodic content not cut, missed counter loops acceptable; Unicode letters / 8 KiB tail / tool-call latch kept); state-ring restamp split (KV whole-chain root-newest; state checkpoints new-blocks ascending so deepest survives — pre-fix a 512 MiB state ring resumed 1M at 312K); tombstone journal geometric reserve (32k edits `102.6 ms` vs `4,699 ms` quadratic) + HTTP geometric pre-reserve, `request_id` fingerprint → `409 idempotency_conflict`, 128-byte `request_id` cap, idempotency cap handling, Windows fsync handling; QKLT overflow counter reported N/A in auto mode; GDP-fold parity test dual criteria norm `||a-b||/||b|| < 1e-5` AND max-abs ≤ `1e-5` (B1–B4 bit-exact unchanged). Final CPU counts `[C]`: `test_sprint_c_ux_and_config` 544/0 · `test_longctx_1m_cpu` 539/0 · `test_tombstone_journal_cpu` 54,546/0 · `test_tombstone_http_cpu` 5,724/0 · `test_qklt_kv_cpu` 89,972/0 · `test_nemochonk_cpu` 291/0 · `test_ghost_looper_gate_cpu` 347,987/0 · `test_gdp_vgpr_fold_cpu` 51/0 · `megaslot-clm-pack --self-test` OK · `test_megaslot_clm_pack.py` 16/16; CPU-safe ctest **61/62** (sole fail pre-existing `no_fork_or_shell`). GPU tests (incl. `gdp_vgpr_fold_parity`) compiled only, NOT RUN.
- **Opus 5.6 High audits (final):** Window #1 (23:05) rejected Wave-4C + Persist → fixes `364b941` → re-audit **APPROVE** (Wave-4B + W4-B3 v2 APPROVE; P2 follow-ups closed in `ce21ae2`); Window #2 (04:05) on Wave-4D + Audit1b: A1 QKLT-KV, A2 GDP-fold (toggle off), A3 CLM packer, A4 fast-apply opt-in, A5 tombstone bridge (unwired; fix P2s before wiring) all **APPROVE** after `3b62808` (NFPCK v2; bridge caps/idempotency/fsync); re-audit of `3b62808` found the Audit1b loop-guard digit-normalisation regression (gate-blocker) + parity tolerance — both fixed in `46e906b` → per Opus re-audit **GPU gate CLEAR** with `NEFON_GDP_VGPR_FOLD`, `NEFON_FAST_APPLY_DRAFT`, `NEFON_TOMBSTONE_JOURNAL` off; **no further audit round needed** for those two fixes. Keep A2 toggle off until B1–B4 pass on GPU + an engine caller exists; keep A5 unwired until wired + reviewed; A3 re-pack note stands (NFPCK v2; sidecar flags not checked for hand-crafted packs).
- **Kill-list additions (never re-introduce):** decode-time streaming E-value on self-generated tokens (session-level only) · QKLT for V · static Bayes mixture · logit-norm check in hybrid gate · Route-Aware Leaf Pruning (lossless tree residual recompute after every rejected sibling) · Two-Pass-Fovea (→ pre-encoder 2×2 PDF page pruning in 28 px merge units + gap token) · Subspace-Projection Erasure (→ 0.5 ms snapshot restore + affine monoid merge) · Infinity Cache on cyclic weights (`0 %`) · Door-2 deferral based on hot-tier residency (router weight only) · bulk-SFT on weak teachers (ReasonXL/AgentTrove/Nemotron-Science/NeMo-Terminal killed; curated strong-teacher Qwen4-Max/Kimi-K3 only on gaps) · MTP v6 never overwritten.
