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
| `--lora-runtime <name=dir[:scale]>` | *(off)* | NemoChonk phase-gated runtime LoRA registry (`[:phase=all\|think\|answer]`, repeatable) |
| `--lora-pinned <name>` | *(off)* | Server-level pinned runtime LoRA inherited by untagged requests (`MEGASLOT_LORA_PINNED`) |
| `--living-core-dir <dir>` | `data/living_core` | Directory for Living Core status JSONs and atomic `pending_action.json` command queue |
| `--living-core-readonly` | *(off)* | Reject all `POST /v1/living-core/*` actions with HTTP `403` |
| `--gpu-telemetry-file <path>` | *(auto)* | Explicit Windows/WSL2 ADL2 bridge JSON file path (`MEGASLOT_GPU_TELEMETRY_FILE`) |
| `--prefill-profile <name>` | `default` | Qwen4 PHOTON preset: `default`, `lossless`, `photon-dsa`, `photon-dsa-fast` |
| `--max-batch <1..8>` | `1` | Continuous batching slots (Qwen4 / Inkling-2) |

---

## 4. Key Runtime Environment Variables (`MEGASLOT_*` / `NEFON_*`)

Run `./megaslot-serve` to see active non-default flags printed cleanly at startup (`[settings] 251 MEGASLOT_*/NEFON_* flags registered`).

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
| `MEGASLOT_LORA_PINNED` | *(off)* | Env equivalent of `--lora-pinned` |
| `MEGASLOT_GPU_TELEMETRY_FILE` | *(auto)* | Env equivalent of `--gpu-telemetry-file` (auto-probes `<living-core-dir>/gpu_telemetry.json` and `/tmp/megaslot_gpu_telemetry.json`) |
| `MEGASLOT_API_KEY` | *(off)* | Optional Bearer API key enforcing `Authorization: Bearer <key>` on `/v1/*` and `/api/*` (`/health`, `/`, and `/ui` stay public) |
| `MEGASLOT_ALLOWED_HOSTS` | *(loopback + bind host)* | Comma-separated extra hostnames accepted in HTTP `Host` header (DNS-rebinding guard). On `--host 0.0.0.0` / `::`, any IPv4 or bracketed IPv6 literal `Host` is accepted automatically; add custom LAN/proxy hostnames here |
| `MEGASLOT_ALLOWED_ORIGINS` | *(loopback + same-origin)* | Comma-separated extra exact browser `Origin` URLs echoed in `Access-Control-Allow-Origin` (same-origin requests matching a validated `Host` header are always allowed) |
| `MEGASLOT_ALLOW_ANY_ORIGIN` | `0` | Emergency rollback switch (`1` restores permissive `Access-Control-Allow-Origin: *` and disables Host/Origin checks) |
| `MEGASLOT_UI_LIVE_MONITOR` | `1` | Passive live session text capture for `/api/live-session` (`0` strips prompt/reasoning/content/tool-arg text while preserving numeric telemetry & circuit breakers) |
| `MEGASLOT_LIVING_CORE_DIR` | `data/living_core` | Env equivalent of `--living-core-dir` |
| `MEGASLOT_LIVING_CORE_READONLY` | `0` | Env equivalent of `--living-core-readonly` (`1` locks out `POST /v1/living-core/*` with HTTP `403`) |

---

## 5. HTTP Endpoints & Client Headers Summary

| Route | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Embedded **4-Tab SNES Studio Console Web UI (`v4.1`)** (`/?mode=monitor2`, `/?tab=living`, `/?tab=settings`, `/?demo=1`) |
| `/health` | `GET` | Server readiness, cached VRAM arena & context metadata (always unauthenticated) |
| `/api/stats` | `GET` | Live JSON server telemetry (VRAM, prefix cache, speculative stats, runtime LoRAs, `gpu_telemetry`) |
| `/api/live-session` | `GET` | Bounded live external-client session stream (`pi`, Claude Code, Cursor) + 4 drift circuit breakers + `PREFIX_BUST` X-Ray |
| `/api/live-session/stream` | `GET` | `10 Hz` coalesced SSE snapshot stream (max **4** concurrent viewers; `5th → 503`; `0` HIP capture errors) |
| `/api/ui-snapshot` | `GET` | Unified incremental UI snapshot (`?since_seq=&since_trace=`, `-62.5%` to `-69.8%` smaller deltas) |
| `/api/active/abort`, `/api/active/close-think` | `POST` | Live CRT intervention (`{ "turn_seq": N }`, `73.5 ms` abort / `41.3–43.6 ms` force `</THINK>`, stale turn `409`) |
| `/api/ledger` | `GET` | Daily Savings Ledger per client (`pi`, `claude-code`, lowercased `X-MegaSlot-Client`) |
| `/api/config` | `GET` / `POST` | Read or live-update `turbo`, `evict`, `clm_spec`, `clm_autosave`, `think_budget`, `default_effort`, `effort_switch_mode`, `spill_limit_gib`, `pinned_lora`, and one-way `living_core_readonly` |
| `/api/config/spill-preview` | `GET` | Dry-run SSD whole-session trim preview (`?limit_gib=1..16384`) |
| `/api/decensor` | `GET` / `POST` | Read or live-toggle runtime `--decensor` steering (`409` when busy) with automatic prefix-cache isolation |
| `/api/warm` | `POST` | Preemptible cache warm-up (yields in `40.5 ms` with HTTP `409` when a real request arrives) |
| `/v1/clm/stats` | `GET` | Active `.clm` hot/cold file paths and hit statistics |
| `/v1/clm/ingest_workspace` | `POST` | Async workspace hunk ingest (`2,048`-tok slices, raw + JSON-escaped, `32,768`-tok cap, `replace=true` on `rev` change) |
| `/v1/living-core/status` | `GET` | Living Core JSON status aggregator + live engine snapshot |
| `/v1/living-core/{harvest,train-start,remote-stop,prepare-bundle,rollback}` | `POST` | Validated atomic `pending_action.json` action queue (disabled under `--living-core-readonly` / `LOCK RO`) |
| `/metrics` | `GET` | Prometheus text metrics |
| `/v1/models` | `GET` | OpenAI-compatible model listing |
| `/v1/chat/completions` | `POST` | OpenAI Chat Completions API (streaming SSE + non-streaming, `reasoning_effort`, `tools`) |
| `/v1/messages`, `/v1/messages/count_tokens` | `POST` | Native Anthropic Messages API (`preserve_thinking=true` default, billing-header stripping, `10 s` SSE keepalive) |

**Useful Request Headers:** `X-MegaSlot-Client` (lowercased in `/api/ledger`), `X-MegaSlot-Workspace` (auto `.clm` scope), `X-MegaSlot-Effort` (response header from `EffortLog`), and `X-MegaSlot-Priority` / `X-Nefon-Priority` (or JSON body `"priority": "high"` to route safely via `TurnGate::Priority::High` queuing ahead of queued Normal/Low requests).
