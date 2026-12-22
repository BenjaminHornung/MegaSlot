# Retro Console Web UI (`SNES Studio Console v4.1`)

`megaslot-serve` embeds a **zero-dependency, single-binary Retro SNES Studio Console (`v4.1`)** directly inside `nefon/include/web_ui.hpp` (`0` CDN requests, `0` external JS/CSS files, `0%` GPU overhead).

Launch `megaslot-serve` and open `http://127.0.0.1:4481/` in any browser.

> **LAN access (`--host 0.0.0.0`) & custom hostnames:** Requests addressed by IP literal (e.g. `http://192.168.1.42:4481/` or `http://[fe80::1]:4481/`) and matching same-origin browser calls work out of the box. For custom DNS/mDNS hostnames or cross-origin clients, set `MEGASLOT_ALLOWED_HOSTS` (e.g. `nas.local,megaslot.lan`) and/or `MEGASLOT_ALLOWED_ORIGINS` (e.g. `http://nas.local:4481`). Legacy `NEFON_ALLOWED_HOSTS` / `NEFON_ALLOWED_ORIGINS` fallbacks are supported. Pre-routing `403`/`401`/`OPTIONS`-with-body and early HTTP parse errors close the TCP socket immediately (`smuggled_hits=0`).

---

## What's New in `v4.1` (Sprints A–C)

- **Proportional `1440p AUTO` Scaling:** Scales cleanly across `1080p`, `1440p` (`135% @ 2560×1440`, `0` overflow), and `4K`, persisted in `localStorage`.
- **Live Prefill `tok/s · % · ETA`:** Atomic `cur_pos_` progress streaming verified across `46` monotonic samples on `252K` cold prefill (`2.5% → 98.7%`, ETA `78.2 → 1.2 s`), plus live mid-stream `spec_accept_pct <= 100%` and `queued` phase badges.
- **Prominent `GPU SILICON LIVE` Sensor Telemetry:** Native Linux AMD `sysfs`, NVIDIA `NVML`, and zero-dependency Windows/WSL2 AMD `ADL2` bridge ([`scripts/win_gpu_telemetry_bridge.py`](../../scripts/win_gpu_telemetry_bridge.py)) displaying utilization `%`, `SCLK`/`MCLK` MHz, board power `W`, `Edge / Hotspot / VRAM °C`, and `Fan RPM`.
- **3-Line Live-Tail CRT Blocks & `AUTO-SCROLL`:** Compact collapsible `[THINK]` blocks with summary-click auto-collapse, preserved multiline answer formatting, and sticky auto-scroll.
- **`PREFIX_BUST` X-Ray:** Pinpoints the exact token index (`first_diff`), `before`/`after` prompt snippets, and wasted prefill seconds (`lost_s`), latching across unrelated guest calls until the main session recovers.
- **Live CRT Intervention (`[✂ ABORT]` & `[⚡ FORCE </THINK>]`):** One-click atomic turn control (`41.3–43.6 ms` close-think, `73.5 ms` abort, HTTP `409` on stale `turn_seq`).
- **Unified `/api/ui-snapshot` & Capped 4-Viewer SSE (`/api/live-session/stream`):** `10 Hz` coalesced server-sent events with `?since_seq=` / `?since_trace=` deltas (**`-62.5%` / `-69.8%`** smaller payloads), `5th` viewer cleanly capped at HTTP `503`, **`+0.42%` @ `T1` / `-0.18%` (noise floor) @ `T2 Warm`** overhead, **`NemoChonkMoePool::cached_stats()`** turn-end cache (eliminating blocking GPU→host `cudaMemcpy`), and **`0` HIP capture errors** across `6/6` pre-inference live SSE captures.
- **5-Entry Navigation Rail + Optional `STUDIO CHAT` (`:4482`) & Headless Flag:** Adds a live-probed **`STUDIO CHAT`** link (`--studio-url`, default `http://127.0.0.1:4482`) pointing at **[MegaSlot Studio Chat](MegaSlot-Studio-Chat.md)** alongside `CONSOLE`, `2ND MONITOR`, `LIVING CORE`, and `SETTINGS`. Pass **`--no-web-ui`** (`MEGASLOT_NO_WEB_UI=1`) for headless API-only serving (`/` and `/ui` return `404` JSON).
- **Live `Slot 0` Bar (`GET/POST /api/slot0`) & Stepped Pixel Micro-Animations:** Tactile control for reversible `--lora-slot0` scaling (`alpha_0 ∈ [0.0, 1.15]`, zero restart) plus crisp stepped pixel micro-animations across all 5 views honoring `@media (prefers-reduced-motion: reduce)`.
- **Live `POST /api/config`, SSD Cache Limit UI & Dry-Run Preview:** Toggle `TurboChip` tiers (`T0/T1/T2`), `EVICT`, `clm_spec`, `think_budget`, `default_effort`, `effort_switch_mode`, `pinned_lora`, `SSD Cache Limit` (with dry-run preview), and one-way **`LOCK RO`** without restarting.
- **Daily Savings Ledger (`GET /api/ledger`):** Per-client (`pi`, `claude-code`, lowercased custom `X-MegaSlot-Client`) turn counts, prefix hit ratios, and cumulative seconds saved by prefix caching and speculative decoding.

---

## URL Modes & Bookmark Shortcuts

| URL | View Opened | Purpose |
| :--- | :--- | :--- |
| `http://127.0.0.1:4481/` | **Tab 1 — `CONSOLE`** | Default full SNES Studio Desk with shelves, slots, telemetry & live monitor |
| `http://127.0.0.1:4481/?mode=monitor2` | **Tab 2 — `2ND MONITOR`** | Dedicated side-screen `pi` / Claude Code observability cockpit (~70% stream viewport) |
| `http://127.0.0.1:4481/?tab=living` | **Tab 3 — `LIVING CORE & TRAINING`** | Dual-target local (`RX 7900 XTX`, `0 €`) + optional remote (`G4` / `SSH`) workbench |
| `http://127.0.0.1:4481/?tab=settings` | **Tab 4 — `SETTINGS`** | Live runtime readouts, live `POST /api/config` controls, SSD limit preview & client snippets |
| `http://127.0.0.1:4481/?demo=1` | **Demo Preview** *(combinable)* | Populates realistic sample telemetry (`?demo=1&tab=living&preview=local` or `preview=g4`) |

---

## Tab 1 — `CONSOLE` (SNES Studio Desk)

![MegaSlot Tab 1 — Console Desk](../assets/ui_console_v4.png)

- **Left Storage Racks (Zero Manual Load/Eject):** MegaSlot auto-routes **Slot 2** domain cartridges, `0 MiB` **MemCard** banks (`dev-docs`, `ui-tokens`, `wiki-50k`), and `.clm` **Turbo Lager** tables per request — shelves display real-time standby status and hit telemetry.
- **Top Hardware Deck:** Core Bay residency (`100% VRAM`), tactile **`PWR ON` / `RST`** controls plus a live **`DECENSOR` Hardware DIP-Switch** (`POST /api/decensor`, `240 KiB` runtime directional steering — zero Core weight edits, zero Cartridge slots consumed, honest read-only indicator when no `--decensor` map is loaded, `409` if busy), strict **2-Slot** active bays (`Slot 1: Δ_t Pure Thinking` always-on + `Slot 2: On-Demand Domain`), `0 MiB` MemCard bay, and `Turbo Bay` (`FastMTP-v5-208` + `EVICT` + `.clm` speedometer).
- **Live Telemetry Bridge + `GPU SILICON LIVE`:** Prefill `tok/s · % · ETA` & TTFT, live Thinking/Answer/Context counters, Decode & Speculative Accept %, VRAM / Prefix Ring status, **Daily Savings Ledger**, and real hardware sensors (`sysfs` / `NVML` / `adl_bridge`).
- **Dark CRT Monitor:** Defaults to **`LIVE MONITOR (pi)`** with **3-line live-tail CRT blocks**, **`AUTO-SCROLL`**, summary-click `[THINK]` auto-collapse, preserved multiline answers, **`[✂ ABORT]`**, **`[⚡ FORCE </THINK>]`**, and a 1-click toggle to **`CHAT`** (streams directly to `/v1/chat/completions` with `X-MegaSlot-Client: megaslot-chat`, `reasoning_effort`, `thinking_budget`, and `temperature`).

---

## Tab 2 — `2ND MONITOR` (`?mode=monitor2`)

![MegaSlot Tab 2 — 2nd Monitor Pi Cockpit](../assets/ui_second_monitor_v4.png)

Designed to stay permanently open on a secondary display while coding in `pi` or Claude Code:
- Compresses the SNES hardware deck into a slim horizontal header bar + left standby rail, freeing **~70% of the viewport** for the live CRT session stream.
- Right-hand live telemetry rail displays **`GPU SILICON`** sensors, a **32-bar decode sparkline**, peak `tok/s`, speculative `MTP` vs `.clm` accept breakdown, prefill/prefix cache hit ratio, stacked context bar (`Prefill` / `Thinking` / `Answer`), VRAM breakdown, and the timestamped **Live Auto-Router Trace**.

### 4 Real-Time Drift Circuit Breakers & `PREFIX_BUST` X-Ray

Both Tab 1 and Tab 2 surface four server-computed circuit breakers (`ok` / `warn` / `alert`) directly in the CRT toolbar:

| Circuit Breaker | What It Watches | Why It Matters |
| :--- | :--- | :--- |
| **`PREFIX_BUST`** | Linear follow-up prefix cache misses *(skips small guest requests; `warn` on drop, `alert` at `>32K` uncached or `>=10 s` lost)* | **X-Ray panel** shows exact `first_diff` token, `before`/`after` snippets, and `lost_s`; stays latched across guest calls until the main session recovers |
| **`CTX_ROT`** | Active context length scaled to `max_context` (`warn >= 70%`, `alert >= 88%` — e.g. `183.5K / 230.7K` at `256K`) | Signals when to flush to `MemCard V2` / compact before attention quality degrades |
| **`MTP_COLLAPSE`** | Rolling speculative acceptance rate (`spec_accept_pct`, clamped `<= 100%`) | Detects draft-head / adapter desync or low-acceptance prose regimes |
| **`LOOP_WARN`** | Repeated tool errors / repetitive `[THINK]` loops | Flags runaway agentic loops early so you can press **`[⚡ FORCE </THINK>]`** or **`[✂ ABORT]`** |

---

## Tab 3 — `LIVING CORE & TRAINING` (100% Standalone Local + Optional Remote GPU)

MegaSlot has **zero cloud vendor lock-in**. Every Living Core workflow can run **100% locally on your single RX 7900 XTX (`0 €`, zero cloud)** — or optionally burst to a remote **Colab G4 (96 GB)** or **SSH Linux GPU** when you want faster turnaround or full `Core v6/v7` Forge runs. *(See **[Build Your Own Cartridges](Build-Your-Own-Cartridges.md)** for the 100% generic developer cookbook.)*

### Standalone Local Mode (`RX 7900 XTX · 100% OFFLINE · 0 €`)

![MegaSlot Tab 3 — Living Core Standalone Local](../assets/ui_living_core_local_v4.png)

- **`LIVE-PARALLEL` (5 Jobs, `0 MiB` VRAM Conflict):** Passive Live-Capture (`0 W` extra GPU), Kurz-Harvest (`90m`, `GPU-IDLE-GUARD`), 3-Lane Triage (`A/B/C`), `MemCard V2` CPU Build, and `Canary-64 + 20s Git-Diff BPB`.
- **`EXKLUSIV-GPU` (`AUTO-PAUSE ENGINE`, `<= 22.5 GiB` VRAM, `0 €`):** Local `LoopCart Wake-Sleep`, local `Slot 1 Δ_t Pure Thinking` (`~2–4h`), and local `Slot 2 Adapter (SW/UI/3D)` (`~1.5–3h`) via `Frozen-EXL3 + Checkpoint-Tape`.

### Optional Remote GPU Mode (`Colab G4 96 GB` / `SSH Linux GPU`)

![MegaSlot Tab 3 — Living Core Optional Remote G4 or SSH](../assets/ui_living_core_remote_v4.png)

- Inline **`[G4 | SSH]`** provider switch, live CU balance / burn-rate or `€/h` readout, configurable **Hard-Cap**, **Auto-Stop**, **Canary-64 Auto-Import**, 20-minute checkpoint sync LED, one-click **`STOP REMOTE NOW`**, dual Loss + KL-Anchor sparkline, and **Core v6/v7 Forge** presets (`Stage 0 REAP/REAM`, `EXL3 Quant 2.5 bpw`, `OPD Ph.1`, `OPSDC Ph.2`).
- Strict **2-Slot Consolidation & Safety Panels:** Displays frozen `Core_0`, `Slot 1: Δ_t Pure Thinking` (always trained fresh from `Core_0` + `40%` Anchor-Replay — zero cumulative drift), `Slot 2` standby count, `Canary-64` per-domain LED matrix, `1.5 MiB` MTP Head-Heal status, 1-click atomic **`ROLLBACK Δ_{t-1}`**, and `MemCard V2` / Hybrid-SSM stats.

---

## Tab 4 — `SETTINGS`, Live Config & Client Snippets

![MegaSlot Tab 4 — Settings & API Snippets](../assets/ui_settings_v4.png)

- Displays live server readouts from `/api/ui-snapshot` (`/health`, `/api/stats`, `/v1/clm/stats`, `/v1/living-core/status`, `gpu_telemetry`).
- **Live Server Controls (`POST /api/config`):** Switch `TurboChip` (`T0`/`T1`/`T2`), `EVICT`, `clm_spec`, `clm_autosave`, `think_budget`, `default_effort`, `effort_switch_mode`, and `--lora-pinned` live.
- **SSD Cache Limit UI + Dry-Run Preview:** Enter a GiB limit (`[1, 16384]`) to preview sessions and bytes that would be deleted via `GET /api/config/spill-preview?limit_gib=N`, then apply atomically (`settings.json` persisted; `23.1 ms` measured).
- **One-Way `LOCK RO`:** Permanently flips Living Core mutation endpoints to Read-Only (`HTTP 403`) for the running session (attempting to unlock also returns `403`).
- Stores UI client defaults (`UI Scale 1080p / 1440p AUTO`, `reasoning_effort`, `--think-budget`, deterministic `T=0.0` vs bilingual `T=1.0`, optional `MEGASLOT_API_KEY` Bearer token) in `localStorage`.
- Generates live, origin-aware copy-paste config snippets for **`pi`**, **`~/.claude/settings.json` (Claude Code)**, and **`curl`**.

---

## Live GPU Silicon Telemetry (`gpu_telemetry.hpp` + Windows/WSL2 Bridge)

MegaSlot auto-detects live hardware sensors in priority order with **0% GPU compute load** ([`nefon/include/gpu_telemetry.hpp`](../../nefon/include/gpu_telemetry.hpp)):
1. Explicit bridge JSON file (`--gpu-telemetry-file <path>` / `MEGASLOT_GPU_TELEMETRY_FILE`)
2. **Native Linux AMD ROCm `sysfs`** (`/sys/class/drm/card*/device/` + `hwmon/`)
3. **Native Linux / WSL2 NVIDIA CUDA `NVML`** (optional `dlopen("libnvidia-ml.so.1")`)
4. Auto-probed bridge files (`<living-core-dir>/gpu_telemetry.json`, `/tmp/megaslot_gpu_telemetry.json`)

For **AMD GPUs under WSL2** (where Linux `sysfs` is absent), run the zero-dependency Windows ADL2 bridge on the Windows host alongside `megaslot-serve`:

```powershell
# On Windows host (reads atiadlxx.dll ADL2 PMLog — 0% GPU compute overhead)
python scripts/win_gpu_telemetry_bridge.py --interval 1.0
# Default output: \\wsl.localhost\Ubuntu\tmp\megaslot_gpu_telemetry.json
# Flags: --out <path>, --interval <sec>=1.0, --adapter-index <idx> (-1 = auto discrete Radeon), --once
```

Verified on **RX 7900 XTX (`10/10` ADL2 sensors live)**: `SCLK MHz`, `MCLK MHz`, `Core Util %`, `Mem Util %`, `Board Power W`, `Edge °C`, `Hotspot °C`, `VRAM °C`, `Fan RPM`, and `Fan %` (up to `100%`, `2,560–3,001 MHz`, `376 W`, `sample_age_ms = 576–740 ms`).

---

## Backend Observability, Control & Living Core HTTP Contract

### 1. Live Session Monitor, Unified Snapshot & Capped SSE

Implemented in [`nefon/include/live_session_monitor.hpp`](../../nefon/include/live_session_monitor.hpp):
- **`GET /api/live-session`** — Bounded ring buffer (`kMaxTurns = 16`, `kMaxTrace = 48`, UTF-8-safe `16 KiB` cap per text field).
- **`GET /api/slot0` / `POST /api/slot0`** — Read or live-toggle the always-on reversible `--lora-slot0` (`OPSDC`) adapter scale (`alpha_0 ∈ [0.0, 1.15]`, zero restart, `409` if engine busy).
- **`GET /api/ui-snapshot?since_seq=<n>&since_trace=<n>`** — Single unified JSON payload (`health`, `stats`, `live_session` delta, `clm_stats`, `decensor`, `config`, `ledger`, `gpu_telemetry`, `living_core_summary`, `active_turn_seq`). Reads `NemoChonkMoePool::cached_stats()` to avoid blocking GPU→host `cudaMemcpy`. Delta replies cut payload size **`-62.5%` to `-69.8%`** (`12,041 B` vs. `39,850 B`).
- **`GET /api/live-session/stream`** — `10 Hz` coalesced SSE (`event: snapshot`), capped at **4 concurrent viewers** (`5th → HTTP 503`), periodic `2 s` keepalive. Reads cached VRAM bookkeeping (zero live `cudaMemGetInfo()` calls) so `hipStreamBeginCapture()` stays error-free (`6/6` captures, `0` errors) and overhead stays **`+0.42%` @ `T1` / `-0.18%` @ `T2 Warm`**.
- **Privacy Toggle:** Set `MEGASLOT_UI_LIVE_MONITOR=0` (or `NEFON_UI_LIVE_MONITOR=0`) to strip all prompt, `[THINK]`, content, and tool-argument text while retaining numeric telemetry and circuit breakers.

### 2. Live CRT Intervention & Daily Savings Ledger

- **`POST /api/active/abort`** — `{ "turn_seq": <uint64> }` — atomically aborts the active turn (`73.5 ms` measured, emits `[Stopped from MegaSlot console]`). Returns **`409`** if `turn_seq` already finished.
- **`POST /api/active/close-think`** — `{ "turn_seq": <uint64> }` — atomically closes `[THINK]` (`41.3–43.6 ms` measured) and lets the model answer immediately. Returns **`409`** on stale `turn_seq`.
- **`GET /api/ledger`** — Daily Savings Ledger broken down by client (normalized lowercase, e.g. `pi`, `claude-code`, `bench-sprintc`), including turn counts, cached/prompt tokens, `s_prefix`, and `s_spec`.

### 3. Live Runtime Config & Spill Preview

- **`GET /api/config`** — Current validated `RuntimeConfig` snapshot.
- **`GET /api/config/spill-preview?limit_gib=<1..16384>`** — Dry-run whole-session trim preview (`used_bytes`, `session_count`, `oldest_unix`, `would_delete_sessions`, `would_free_bytes`). Returns `400` if `limit_gib` is missing or outside `[1, 16384]`.
- **`POST /api/config`** — Validates & applies live changes to `turbo` (`0|1|2`), `evict`, `clm_spec`, `clm_autosave`, `think_budget`, `default_effort`, `effort_switch_mode`, `spill_limit_gib` (persisted to `settings.json`), `pinned_lora` (`409` if engine busy), and one-way `living_core_readonly: true`.

### 4. Safe Living Core API (`/v1/living-core/*`)

Implemented in [`nefon/include/living_core_api.hpp`](../../nefon/include/living_core_api.hpp):
- **Zero `fork()`, `system()`, or `popen()` inside `megaslot-serve`:** All mutating UI buttons strictly validate their JSON payload and atomically write (`tmp` + `rename`) a structured command record into `<living-core-dir>/pending_action.json` for external worker scripts to pick up safely.
- **Directory & Lockout Controls:** Configured via `--living-core-dir <dir>` (default `data/living_core`, env `MEGASLOT_LIVING_CORE_DIR`) and `--living-core-readonly` (env `MEGASLOT_LIVING_CORE_READONLY=1`, or one-way `LOCK RO` button; returns HTTP `403` on all `POST` actions). Rejects any `..` path traversal or unsafe identifier characters.

| Endpoint | Method | Purpose / Validated Schema |
| :--- | :---: | :--- |
| `/v1/living-core/status` | `GET` | Aggregates `training_live_status.json`, `staging_status.json`, `canary_report.json`, `cycle_history.json`, `../memcards/memcard_status.json`, `pending_action.json` (gracefully `null` when absent) + live engine snapshot |
| `/v1/living-core/harvest` | `POST` | `{ "action": "start\|pause\|stop", "max_minutes": 1..240, "only_when_idle": true }` |
| `/v1/living-core/train-start` | `POST` | `{ "backend": "local_rx7900xtx\|colab_g4\|ssh_remote", "job_type": "<safe_id>", "max_cu_cap": 0..1000, "auto_stop_on_finish": true, "auto_import_canary": true }` |
| `/v1/living-core/remote-stop` | `POST` | `{ "provider": "colab_g4\|ssh_remote" }` |
| `/v1/living-core/prepare-bundle` | `POST` | `{ "target": "local\|remote" }` |
| `/v1/living-core/rollback` | `POST` | `{ "slot": 1\|2, "target_version": "<safe_id>" }` |

### 5. Live Runtime Decensor Switch (`GET` / `POST /api/decensor`)

When `megaslot-serve` is started with `--decensor <map.safetensors>` (even with `--decensor-strength 0` to boot cleanly in `OFF` standby), the tiny `~240–288 KiB` steering vectors stay resident on GPU and can be flipped live from the **Tab 1 Core Bay DIP-Switch** or the **Tab 4 `Think`/`Ans` sliders** with **zero restart** and **zero HIP/CUDA graph re-capture**:

- **`GET /api/decensor`** (and `"decensor"` in `GET /api/stats`): returns `{ loaded, enabled, map_name, hotspots, rank, vram_kib, strength_scale, think_strength, answer_strength, threshold_scale }`.
- **`POST /api/decensor`**: accepts `{ "enabled": true|false, "think_strength": 0..10, "answer_strength": 0..10, "strength_scale": 0..10 }`, updates the graph-safe device scalar `d_mode_strength_`, returns **`409`** if the engine is currently mid-turn (`TurnGate::acquire_for()`), and isolates prefix cache keys via a dynamic BLAKE3 hash so clean Base and steered KV/state blocks never cross-contaminate.
