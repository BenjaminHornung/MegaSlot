# CLI & Environment Flags Reference

`megaslot-serve` (and backward-compatible `nefon-serve`) uses a unified CLI across all four model families (`NemoChonk-95B`, `Qwen4-35B`, `Qwen3.8-176B`, `Inkling-2-Mini`).

Environment variables accept **`MEGASLOT_*`** as the primary prefix and transparently fall back to **`NEFON_*`** (`MEGASLOT_*` always wins when both are set).

---

## 1. Core Server & Memory Flags

| Flag | Default | Description |
|---|---|---|
| `--model`, `-m <dir>` | *(required)* | Model directory (auto-detects NemoChonk EXL3/MXFP4, Qwen4 EXL3, Qwen3.8 176B GGUF, or Inkling-2) |
| `--host <addr>` | `127.0.0.1` | HTTP bind address (`0.0.0.0` for LAN) |
| `--port <port>` | `8902` | HTTP listen port |
| `--model-id <name>` | *(from dir)* | Model ID reported by `/v1/models` and `/health` |
| `--device <id>` | `0` | GPU ordinal inside visible CUDA/HIP devices |
| `--vram-arena-mib <MiB>` | `24256` | Static GPU arena size (`23300` recommended for NemoChonk-95B on 24 GB; `30720` on 32 GB) |
| `--kv-cache <mode>` | `int8` | KV format: `int8`, `kvarn-k4v2` / `k4v2` (recommended for 256K), or `kvarn-k4v4` / `k4v4` |
| `--max-context <tok>` | `0` (auto) | Max context length (`262144` enables Phase-4A host-mapped DSA KV + WHT-128 INT4 indexer) |
| `--mslot-cache <path\|dir>` | *(off)* | `.mslot` hashed GPU-arena fast-boot cache file or directory (`MEGASLOT_MSLOT_CACHE`; auto-resolves `<dir>/megaslot_<fp16hex>.mslot`, bypassed when `--lora-slot0`/`--lora-slot1`/`--lora-runtime` is active) |
| `--no-web-ui` | *(off)* | Headless mode: return `404` JSON on `/` and `/ui` while keeping all API routes active (`MEGASLOT_NO_WEB_UI=1`) |
| `--studio-url <url>` | `http://127.0.0.1:4482` | Base URL of optional **[MegaSlot Studio](MegaSlot-Studio-Chat.md)** for the Web UI `STUDIO CHAT` link & health probe (`MEGASLOT_STUDIO_URL`) |
| `--dsa-kv-host` / `--no-dsa-kv-host` | *(auto)* | Force-enable or disable Phase-4A host-mapped DSA KV |
| `--moe-ram-gib <GiB>` | *(auto)* | Host RAM budget for 3-tier VRAM/RAM/NVMe MoE offload (e.g. `48` for official `59 GiB` MXFP4 NemoChonk Base or 176B GGUF) |
| `--default-max-tokens <tok>` | `4096` | Default `max_tokens` when omitted by client |

---

## 2. Speculative Decoding (`TurboChip`) & `.clm` Sidecar Flags

| Flag | Default | Description |
|---|---|---|
| `--mtp` | *(off)* | Enable bundled MTP speculative head (`FastMTP-v5-208` on `Swift-v5`, native MTP on Qwen4) |
| `--draft-k <1..5>` | `5` | Max neural MTP draft tokens per round (`3` recommended for NemoChonk-95B) |
| `--verify-k-max <1..6>` | *(auto)* | Max total speculative tokens verified per step (`6` = `M=7` verify graph for suffix/`.clm` bursts) |
| `--no-ngram-draft` | *(enabled)* | Disable in-session n-gram/suffix drafting (useful for pure `FastMTP` A/B benchmarks) |
| `--clm-path <file.clm>` | *(off)* | Read/write persistent L1 `.clm` suffix table (`NFCLM01` format, auto-enables `--clm-spec`) |
| `--clm-cold-path <file.clm>` | *(off)* | Optional read-only L0 cold `.clm` starter table |
| `--clm-spec` / `--no-clm-spec` | *(auto)* | Explicitly enable/disable `.clm` speculative proposals |
| `--dfly2 <path.hfd>` / `--dflash2 <dir>` | *(off)* | Qwen4 / Inkling-2 external drafter checkpoints |

---

## 3. Prefix Cache, Thinking Budgets & Runtime Adapters

| Flag | Default | Description |
|---|---|---|
| `--prefix-ring-gib <GiB>` | `24` | Host-RAM prefix cache ring size (`--no-prefix-ring` to disable) |
| `--prefix-spill-dir <dir>` | *(off)* | Persistent L3 NVMe prefix spillover directory (mutually exclusive with `--prefix-ring-file`) |
| `--prefix-spill-gib <GiB>` | `64` | Disk budget for `--prefix-spill-dir` |
| `--think-budget <tok>` | `-1` (off) | Hard cap on `[THINK]` / `<think>` tokens before smoothly closing into the answer (`256` tokens always reserved for answer) |
| `--think-budget-from-effort` | *(off)* | Derives a think cap from `reasoning_effort` (`minimal` 1/8, `low` 1/4, `medium` 1/2, `high` 3/4 of `max_tokens`) |
| `--decensor <map.safetensors>` | *(off)* | Opt-in conditional runtime steering map (`nemochonk_decensor_map.safetensors`, `288 KiB` VRAM) |
| `--decensor-strength <0..10>` | `1.0` | Global steering scale (override per phase with `--decensor-think-strength` / `--decensor-answer-strength`) |
| `--lora <dir>` / `--lora-scale <f>` | *(off)* | PEFT LoRA adapter (Qwen4 QSA/Shared-Expert) |
| `--lora-slot0 <dir[:scale]>` | *(off)* | Always-on reversible Slot 0 (`OPSDC`) runtime LoRA (`alpha_0 ∈ [0.0, 1.15]`, live-toggleable via `GET/POST /api/slot0`) |
| `--lora-slot1 <dir[:scale]>` | *(off)* | Always-on locked Slot 1 (`Δ_t` Living Core) runtime LoRA |
| `--opdiag-slot0 <path[:scale]>` | *(off)* | Optional `OP-Diag` EXL3 scale-shadow delta safetensors for Slot 0 (`28.88 MiB` Host RAM base shadow, `0.00 MiB` VRAM; `NEFON_OPDIAG_SLOT0`) |
| `--opdiag-slot1 <path[:scale]>` | *(off)* | **`[M]` Live** on `d350d34` — `OP-Diag` EXL3 scale-shadow delta safetensors for Slot 1 (`Phase B1`, `56` tensors, `0.00 MiB` extra VRAM; `NEFON_OPDIAG_SLOT1`) |
| `--opdiag-slot2 <path[:scale]>` | *(off)* | `[C]` Staged (`Phase C-1` 4-scale, `112` tensors, `180.65 MiB`, `outer_limit=0.2`; `NEFON_OPDIAG_SLOT2`) |
| `--lora-runtime <name=dir[:scale]>` | *(off)* | NemoChonk Slot 2 phase-gated runtime LoRA registry (`[:phase=all\|think\|answer]`, `128 MiB` VRAM hot-pool, `0 µs` swap, repeatable) |
| `--lora-pinned <name>` | *(off)* | Server-level pinned Slot 2 runtime LoRA inherited by untagged requests (`MEGASLOT_LORA_PINNED`) |
| `--living-core-dir <dir>` | `data/living_core` | Directory for Living Core status JSONs and atomic `pending_action.json` command queue |
| `--living-core-readonly` | *(off)* | Reject all `POST /v1/living-core/*` actions with HTTP `403` |
| `--gpu-telemetry-file <path>` | *(auto)* | Explicit Windows/WSL2 ADL2 bridge JSON file path (`MEGASLOT_GPU_TELEMETRY_FILE`) |
| `--prefill-profile <name>` | `default` | Qwen4 PHOTON preset: `default`, `lossless`, `photon-dsa`, `photon-dsa-fast` |
| `--max-batch <1..8>` | `1` | Continuous batching slots (Qwen4 / Inkling-2) |

---

## 4. Key Runtime Environment Variables (`MEGASLOT_*` / `NEFON_*`)

Run `./megaslot-serve --dump-settings` to inspect the full JSON registry in `nefon/include/settings_registry.hpp` (incl. all `Core v6`, Wave-2, and Wave-3A flags in Section 4b). All flags honor `MEGASLOT_*` with transparent fallback to `NEFON_*`.

| Variable (`MEGASLOT_*` or `NEFON_*`) | Default | Purpose |
|---|---|---|
| `MEGASLOT_HIP_NONTEMPORAL_W` | `1` | RDNA3 `gfx1100` `slc+dlc` MALL-bypass nontemporal weight loads (`+4.2%` `M=1` speedup, `9/9` silicon-proven wins) |
| `MEGASLOT_HIP_NONTEMPORAL_MAX_M` | `7` | Max verify `M` using nontemporal weight loads |
| `MEGASLOT_NEMOCHONK_INGRAPH_MTP_KV` | `1` | Keeps MTP KV update inside the HIP/CUDA verify graph (`+15%` MTP throughput) |
| `MEGASLOT_NEMOCHONK_MTP_CHAIN_K` | `1` | FastMTP chain step depth inside speculative verify |
| `MEGASLOT_NEMOCHONK_IDX_INT4` | *(auto)* | WHT-128 INT4 DSA indexer quantization (`1` = `1.84×` faster 64K prefill, `-135 MiB` VRAM) |
| `MEGASLOT_NEMOCHONK_KV_HOST` | *(auto)* | Zero-copy pinned host-mapped DSA KV (`1` auto-enabled for `> 64K` context) |
| `MEGASLOT_NEMOCHONK_EVICT_PLANNER` | `1` | Enable online `EVICT` cost-based speculative draft planner (supports `k=0` fallback on prose) |
| `MEGASLOT_DSA_IDX_SYNC_EACH_CHUNK` | `0` | WSL2/DXG: `0` drains once per layer+micro-batch (fast, `40/40` stress PASS); `1` restores legacy per-chunk drain |
| `MEGASLOT_DSA_IDX_MT4` | `0` | `0` uses two `32`-row WMMA tiles (default, avoids VGPR spill); `1` uses legacy `MAX_MT=4` kernel |
| `MEGASLOT_DSA_IDX_SPLIT_HIST` | `0` | Separate LDS top-k histogram pass A/B switch. **Default `0` is faster on RX 7900 XTX** (`-68 ms` @ 64K, `-1,544 ms` @ 252K) |
| `MEGASLOT_GDP_WY_PREFILL` | `0` | Opt-in pure-FP32 chunkwise WY (`BT=16`) GDP-H3 prefill kernel (parity fixed in Sprint B) |
| `MEGASLOT_PREFIX_DISK_QUEUE_MIB` | `256` | Byte cap (MiB) for deferred background `PrefixDiskSpill` write-through queue (`0` = minimal 6-entry) |
| `MEGASLOT_EFFORT_SWITCH_MODE` | `exact` | Mid-chat effort switching (`X-MegaSlot-Effort`): **`exact` (default, `4/4` PASS)**, `append` (**opt-in**, `2/4` PASS on `none→high`), or `cap` |
| `MEGASLOT_DISABLE_SESSION_PARKING` | `0` | `0` enables `ResidentMap + 4× ParkedSession` guest isolation (`3.38×–6.42×` faster return); `1` falls back to cold prefix ring |
| `MEGASLOT_GUEST_PREEMPT` | `0` | **Disabled pending redesign.** Mid-decode lock-bypass preemption was removed in Sprint C audit fixes after failing bit-exact parity (`3/3` `T1` guest divergence); setting `=1` logs a notice and uses safe `TurnGate::Priority::High` queuing |
| `MEGASLOT_LORA_SLOT0` / `MEGASLOT_LORA_SLOT1` | *(off)* | Env equivalents of `--lora-slot0` / `--lora-slot1` |
| `MEGASLOT_LORA_PINNED` | *(off)* | Env equivalent of `--lora-pinned` |
| `MEGASLOT_MSLOT_CACHE` | *(off)* | Env equivalent of `--mslot-cache` (file or dir; bypassed when Slot 0/1/2 runtime LoRAs are active) |
| `MEGASLOT_MSLOT_VERIFY` | `0` | `0` = fast header/metadata/bounds validation (`5.29–6.84 s` warm boot); `1` = full BLAKE3-256 payload verify |
| `MEGASLOT_MSLOT_STAGING_MIB` | `256` | Double-buffered pinned host DMA staging budget for `.mslot` (`[32, 768]` MiB) |
| `MEGASLOT_TURBOCHIP_V3` | `0` | **Opt-in** single-graph multi-step predicated MTP draft (`4` fused kernels). Default `0` because live RX 7900 XTX A/B favored legacy scheduling (`200.94 / 208.56` vs. `194.32 / 202.25 wtd tok/s`) |
| `MEGASLOT_TURBOCHIP_V3_BELLMAN` | `0` | Enable closed-form Bellman survival gates inside `TurboChip v3` (`_GATE_A=0.23`, `_GATE_B0=0.46`) |
| `MEGASLOT_NEMOCHONK_SPEC_ALWAYS_D0` | `0` | **Opt-in** never abort MTP draft step `d=0` when `prob < spec_min` (default `0` = legacy) |
| `MEGASLOT_MTP_PROFILE` | `0` | `1` logs per-turn `[mtp-prof]` `draft / shortlist / verify / kv` timing breakdown to `stderr` |
| `MEGASLOT_NO_WEB_UI` | `0` | Env equivalent of `--no-web-ui` (headless mode, `/` & `/ui` → `404` JSON) |
| `MEGASLOT_STUDIO_URL` | `http://127.0.0.1:4482` | Env equivalent of `--studio-url` |
| `MEGASLOT_GPU_TELEMETRY_FILE` | *(auto)* | Env equivalent of `--gpu-telemetry-file` (auto-probes `<living-core-dir>/gpu_telemetry.json` and `/tmp/megaslot_gpu_telemetry.json`) |
| `MEGASLOT_API_KEY` | *(off)* | Optional Bearer API key enforcing `Authorization: Bearer <key>` on `/v1/*` and `/api/*` (`/health`, `/`, and `/ui` stay public) |
| `MEGASLOT_ALLOWED_HOSTS` | *(loopback + bind host)* | Comma-separated extra hostnames accepted in HTTP `Host` header (DNS-rebinding guard). On `--host 0.0.0.0` / `::`, any IPv4 or bracketed IPv6 literal `Host` is accepted automatically; add custom LAN/proxy hostnames here |
| `MEGASLOT_ALLOWED_ORIGINS` | *(loopback + same-origin)* | Comma-separated extra exact browser `Origin` URLs echoed in `Access-Control-Allow-Origin` (same-origin requests matching a validated `Host` header are always allowed) |
| `MEGASLOT_ALLOW_ANY_ORIGIN` | `0` | Emergency rollback switch (`1` restores permissive `Access-Control-Allow-Origin: *` and disables Host/Origin checks) |
| `MEGASLOT_UI_LIVE_MONITOR` | `1` | Passive live session text capture for `/api/live-session` (`0` strips prompt/reasoning/content/tool-arg text while preserving numeric telemetry & circuit breakers) |
| `MEGASLOT_LIVING_CORE_DIR` | `data/living_core` | Env equivalent of `--living-core-dir` |
| `MEGASLOT_LIVING_CORE_READONLY` | `0` | Env equivalent of `--living-core-readonly` (`1` locks out `POST /v1/living-core/*` with HTTP `403`) |

### 4b. `Core v6` StreamIndex, Runtime LoRA, Exact Union, `OP-Diag`, `LongCtx4M` & Session-Slot Flags

All flags below are registered in `nefon/include/settings_registry.hpp` and read through `hf::env::get(...)`, so **`MEGASLOT_*`** takes precedence and transparently falls back to **`NEFON_*`**. Flags tagged **`[C]` (`c873e97` / `c70aea2`)** are compiled (`0/0` spills) and CPU-verified (`50/50` CTests PASS), awaiting adversarial audit + User-GO GPU gate before live deploy.

| Variable (`NEFON_*` / `MEGASLOT_*`) | Default | Status | Behavior (Verified Against `settings_registry.hpp` & Headers) |
| :--- | :---: | :---: | :--- |
| `NEFON_LORA_HOTPOOL_MIB` | `128` | **`[M]` Live** | VRAM hot-pool budget in MiB (`[0, 1024]`) for resident Slot 2 adapters enabling `0 µs` pointer swap |
| `NEFON_MASK_RESERVED_992_995` | `1` | **`[M]` Live** | Hard-mask Core v6 reserved Self-SoftCoT token IDs `992..995` to `-inf` in sampling/argmax when `V > 995` |
| `NEFON_LORA_COALESCED_MTILED` | `1` | **`[M]` Live** | Block 1: process-cached transposed-B `[rank, out_dim]` coalesced M-tiled Runtime LoRA kernels (`nemochonk_lora.hpp`). Prefix-cache hash uses canonical `[out_dim, rank]` order |
| `NEFON_LORA_FUSED_MULTISLOT` | `1` | **`[M]` Live** | P2-B: fused vertical 3-slot Runtime LoRA dispatch (`912 → 304` graph nodes across `152` targets). Falls back cleanly to 3 sequential launches when `=0` or `NEFON_LORA_COALESCED_MTILED=0` |
| `NEFON_LORA_SINGLE_PASS` | `0` | **`[M]` Opt-in** | Block-1B: opt-in single-launch fused A+B + horizontal QKV LoRA. Defaulted to `0` after RX 7900 XTX A/B showed 1–4 CTAs/target occupancy-limited at `33.06 ms/step` |
| `NEFON_LORA_QKV_2STAGE` | `1` | **`[M]` Live** (`d350d34`) | Block-1C: 2-stage horizontal `{wq,wk,wv}` + vertical 3-slot LoRA (`192` CTAs Stage 1, `72–128` CTAs Stage 2 @ `BT=64`, `16 waves/SIMD`, `0` spills, `912 → 144` launches/step; `407/407` GPU gate `=1` & `=0`) |
| `NEFON_LORA_VEC4` | `1` | `[C]` `c70aea2` | Block-1D: vectorized `global_load_b128/b64` + `BT=32` (`out_dim<=1024`) LoRA kernels (24 `gfx1100` specializations, `16 waves/SIMD`, `0/0` spills) |
| `NEFON_LORA_FUSED_CLAMPED_RELU2` | `1` | `[C]` `c70aea2` | Block-1D: fuses `LoRA-Stage2 + ClampedReLU2`, eliminating `32` kernels + `32` FP32 RMWs/step (`0/0` spills) |
| `NEFON_MOE_SHEXP_PARALLEL_DAG` | `0` | `[C]` `c70aea2` | Block-1D opt-in: 2-stream concurrent HIP-Graph Branch DAG (`Shared-Expert \|\| MoE Routed`, dedicated non-aliasing `d_shexp_routed_out_`) |
| `NEFON_DSA_STREAM_INDEX` | `1` | **`[M]` Live** | Block 2: fixed `8 MiB` BF16 (`<= 16 MiB` FP32) `StreamIndex` DSA scorer + permanent `>599K` FP32 decode overflow fix (`M_Q=64`, `B_K=65,536`, `P<=64`) |
| `NEFON_DSA_EXACT_UNION_VERIFY` | `1` | **`[M]` Live** | Block 3A: Exact Union Verify `M <= 11` with bit-exact `k=2048` indirect remap (`0.00 MiB` extra VRAM; live `18.6K` NIAH `128.4 tok/s`) |
| `NEFON_DSA_PAGE_BALSA64` | `0` | `[C]` `c70aea2` | `Page-BALSA-64`: `130.00 MiB @ 4M` (`32.50 MiB @ 1M`) across all 8 DSA layers, signed-`w_h` ReLU `0-FN` certificate, `Dual-Page-BALSA`, Cross-Layer Warm-Start (`0/0` spills, `16/10/16 waves/SIMD`) |
| `NEFON_GDP_WY_SHADOW` | `0` | `[C]` `c70aea2` | `Block-WY GDP-H3` 2-slot shadow: `−150.94 / −123.78 MiB @ K=6`, `−271.69 / −228.93 MiB @ K=10` (unlocks `Page-BALSA-64` `4M` + `FastMTP v7` `K=10`; `5` kernels `0/0` spills, `WY-FP64`) |
| `NEFON_GDP_CDER_MODE` | `0` | `[C]` `c70aea2` | Selective slow-head `CDER` (`0`/`1`): smooth `α_ref=0.99` scaling for `L > 262K` (`0` clamped heads, `1.0×` local SNR, `0` change `<= 262K`) |
| `NEFON_MTP_TRUNK_SEEDED_UNION` | `0` | `[C]` Opt-in | Block 3B: opt-in Trunk-Seeded MTP candidate union indexing (`kMtpSeedWindowTokens=256`, `kMtpSeedMaxCap=45,312`, `+0.173 MiB` VRAM) |
| `NEFON_DSA_WBALSA` | `0` | `[C]` Opt-in | Block 4A: opt-in `W-BALSA` certified upper-bound DSA pruning (`LongCtx4MController`) |
| `NEFON_DSA_HOMOTHETIC_K` | `0` | `[C]` Opt-in | Block 5A: opt-in homothetic context-scaled DSA top-k schedule (`LongCtx4MController`) |
| `NEFON_DSA_LAYER_ALLOC_K` | `0` | `[C]` Opt-in | Block 5A: opt-in per-layer DSA top-k budget allocation (`LongCtx4MController`) |
| `NEFON_DSA_RELAY` | `0` | `[C]` Opt-in | Block 5B: opt-in `RELAY` multi-hop evidence replay for DSA (`LongCtx4MController`) |
| `NEFON_DSA_RQBALSA_4M` | `0` | `[C]` Opt-in | Block 6A: opt-in `RQ-BALSA` 4M+ native DSA index profile (`LongCtx4MController`) |
| `NEFON_HOT_SLOTS_INDIRECT` | `0` | `[C]` Opt-in | Block 6A: opt-in 1-level indirect `DeviceHotSlotTable` across 8 hot slots (`LongCtx4MController`) |
| `NEFON_DELTA_SEAM_INJECT` | `0` | `[C]` `c70aea2` | Block 7A: opt-in `Delta-Seam` anchor injection (`Defect-D6`: `m<=3`, `K_card<=768`, `eta in [0,2]`, `/api/deltaseam/inject\|status`) |
| `NEFON_MCARD_ISOLATED_HEAP` | `0` | `[C]` `c70aea2` | Block 7A: opt-in `.mcard` disjoint `K_card` heap isolation (`/api/mcard/attach\|detach`, 1:1 with `studio/corpus.py`) |
| `NEFON_DELTA_SEAM_DIR` | `""` | `[C]` `c70aea2` | Block 7A: directory backing `Delta-Seam` & `.mcard` HTTP service |
| `NEFON_OPDIAG_SHADOW` | `0` | `[C]` Opt-in | P2-A: opt-in `28.875 MiB` immutable binary16 host base shadow for `0`-ULP-drift `OP-Diag` EXL3 scale hot-swap |
| `NEFON_OPDIAG_SLOT0` / `SLOT1` / `SLOT2` | `""` | **`[M]` Live** (Slot 1) | `OP-Diag` EXL3 delta safetensors `<path[:scale]>` (Slot 1 live on `d350d34` w/ `56` tensors; Slot 2 `Phase C-1` 4-scale `112` tensors staged `[C]`; exposed in `/api/stats.opdiag`) |
| `NEFON_TOOLWAIT_PREEMPT` | `1` | `[CPU-verified]` | P2-C: keep active 4M primary session hot in DDR5 during tool waits (`TOOL_WAIT_HOT`, `0 B` eviction, `16–32 MiB` guest budget) |
| `NEFON_TOOLWAIT_TTL_MS` | `30000` | `[CPU-verified]` | P2-C: TTL in ms for `TOOL_WAIT_HOT` before parking primary session (`[1000, 300000]`) |
| `NEFON_WARM_CHUNK_PREEMPT` | `1` | `[CPU-verified]` | P2-C: preempt `/api/warm` cleanly at `512`-token chunk boundaries without losing progress |
| `NEFON_PERSISTENT_MAX_NUDGES` | `6` | **`[M]` Live** (`d350d34`) | Max continuous persistent-reasoning verification nudges (`[0, 32]`). `W3A-5` (`kDefaultMaxToolNudges=0`, raw XML disarm) + `W3A-6` (user-prompt quote exclusion) verified live in Studio `PERSIST` runs |

*(Additional compile-time / pool defaults inside `nemochonk_session_scheduler.hpp`: `kDefaultHotSlots=8` [range `1..16`], `kDefaultGuestBudgetBytes=32 MiB` [`16–32 MiB`], `kDefaultQuantumTokens=64` [`0 = off`], `kDefaultCowPageTokens=256` [`256`/`512`], `kDefaultSyncFallbackUs=1200` [`Strata-rdna3#14`].)*

---

## 5. HTTP Endpoints & Client Headers Summary

| Route | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Embedded **4-Tab SNES Studio Console Web UI (`v4.1`)** (`/?mode=monitor2`, `/?tab=living`, `/?tab=settings`, `/?demo=1`) |
| `/health` | `GET` | Server readiness, cached VRAM arena & context metadata (always unauthenticated) |
| `/api/stats` | `GET` | Live JSON server telemetry (VRAM, prefix cache, speculative stats, runtime LoRAs, `gpu_telemetry`, `opdiag`; `[C]` `c70aea2` adds `deltaseam`) |
| `/api/deltaseam/inject`, `/api/deltaseam/status` | `POST` / `GET` | `[C]` `c70aea2` — Block 7A `Delta-Seam` anchor injection & status (`Defect-D6`: `m<=3`, `K_card<=768`, `eta in [0,2]`, 1:1 contract with `studio/corpus.py`) |
| `/api/mcard/attach`, `/api/mcard/detach` | `POST` | `[C]` `c70aea2` — Block 7A isolated `.mcard` `K_card` heap attach/detach |
| `/api/live-session` | `GET` | Bounded live external-client session stream (`pi`, Claude Code, Cursor) + 4 drift circuit breakers + `PREFIX_BUST` X-Ray |
| `/api/live-session/stream` | `GET` | `10 Hz` coalesced SSE snapshot stream (max **4** concurrent viewers; `5th → 503`; `0` HIP capture errors) |
| `/api/ui-snapshot` | `GET` | Unified incremental UI snapshot (`?since_seq=&since_trace=`, `-62.5%` to `-69.8%` smaller deltas) |
| `/api/active/abort`, `/api/active/close-think` | `POST` | Live CRT intervention (`{ "turn_seq": N }`, `73.5 ms` abort / `41.3–43.6 ms` force `</THINK>`, stale turn `409`) |
| `/api/ledger` | `GET` | Daily Savings Ledger per client (`pi`, `claude-code`, lowercased `X-MegaSlot-Client`) |
| `/api/config` | `GET` / `POST` | Read or live-update `turbo`, `evict`, `clm_spec`, `clm_autosave`, `think_budget`, `default_effort`, `effort_switch_mode`, `spill_limit_gib`, `pinned_lora`, and one-way `living_core_readonly` |
| `/api/config/spill-preview` | `GET` | Dry-run SSD whole-session trim preview (`?limit_gib=1..16384`) |
| `/api/slot0` | `GET` / `POST` | Read or live-toggle always-on reversible `--lora-slot0` (`OPSDC`) adapter scale (`alpha_0 ∈ [0.0, 1.15]`, zero restart) |
| `/api/decensor` | `GET` / `POST` | Read or live-toggle runtime `--decensor` steering (`409` when busy) with automatic prefix-cache isolation |
| `/api/warm` | `POST` | Preemptible cache warm-up wired through `EffortLog` & `SessionParking` (`PriorityTurnGate` preemption, yields in `40.5 ms` with HTTP `409`) |
| `/v1/clm/stats` | `GET` | Active `.clm` hot/cold file paths and hit statistics |
| `/v1/clm/ingest_workspace` | `POST` | Async workspace hunk ingest (`2,048`-tok slices, raw + JSON-escaped, `32,768`-tok cap, `replace=true` on `rev` change) |
| `/v1/living-core/status` | `GET` | Living Core JSON status aggregator + live engine snapshot |
| `/v1/living-core/{harvest,train-start,remote-stop,prepare-bundle,rollback}` | `POST` | Validated atomic `pending_action.json` action queue (disabled under `--living-core-readonly` / `LOCK RO`) |
| `/metrics` | `GET` | Prometheus text metrics |
| `/v1/models` | `GET` | OpenAI-compatible model listing |
| `/v1/chat/completions` | `POST` | OpenAI Chat Completions API (streaming SSE + non-streaming, `reasoning_effort`, `tools`) |
| `/v1/messages`, `/v1/messages/count_tokens` | `POST` | Native Anthropic Messages API (`preserve_thinking=true` default, billing-header stripping, `10 s` SSE keepalive) |

**Core-v6 Hard Sampler Masks:** Reserved token IDs **`992..995`** are masked to `-inf`, and `reasoning_effort=="none"` hard-masks **`[THINK]` (Token ID `34`)** to `-inf` (guaranteeing exact `0` think tokens).

**Useful Request Headers:** `X-MegaSlot-Client` (lowercased in `/api/ledger`), `X-MegaSlot-Workspace` (auto `.clm` scope), `X-MegaSlot-Effort` (response header from `EffortLog`), and `X-MegaSlot-Priority` / `X-Nefon-Priority` (or JSON body `"priority": "high"` to route safely via `TurnGate::Priority::High` queuing ahead of queued Normal/Low requests).

---

## 6. Daily Launcher & Companion Scripts (`scripts/`)

| Script | Key Flags / Toggles | Purpose |
| :--- | :--- | :--- |
| **`scripts/start_megaslot.ps1`** | `-Studio` / `-NoStudio`, `-NoGpuBridge`, `-NoMslotCache`, `-MslotCache <path>`, `-WatchRepo <dir>`, `-Monitor2`, `-NoBrowser`, `-DryRun`, `-Port`, `-StudioPort`, `-Model`, `-Binary`, `-ExtraArgs` | 1-click **PowerShell 5.1 & 7+** launcher: auto-detects `Core-v6` & `Swift-v5`, starts `win_gpu_telemetry_bridge.py` + `megaslot-serve` (`:4481`) + `studio/megaslot_studio.py` (`:4482`) |
| **`scripts/megaslot_clm_sync.py`** | `--git-diff` (`--staged` / `--working-tree` / `--range`), `--watch`, `--interval`, `--url`, `--workspace`, `--dry-run`, `--best-effort` | Feeds git diffs or live watched repo hunks into `POST /v1/clm/ingest_workspace` |
| **`scripts/win_gpu_telemetry_bridge.py`** | `--out`, `--interval`, `--adapter-index`, `--once` | Zero-dependency Windows AMD `ADL2` PMLog sensor bridge for WSL2 |

> See **[MegaSlot Studio Chat (`studio/`, `:4482`)](MegaSlot-Studio-Chat.md)** for Studio CLI flags (`--no-mcp`, `--no-compaction`, `--vision-passthrough`, `--no-gpu-bridge`, `--db-path`).
