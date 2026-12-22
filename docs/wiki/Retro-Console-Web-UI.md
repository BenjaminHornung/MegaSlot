# Retro Console Web UI (`SNES Studio Console v4`)

`megaslot-serve` embeds a **zero-dependency, single-binary Retro SNES Studio Console** directly inside `nefon/include/web_ui.hpp` (`0` CDN requests, `0` external JS/CSS files, `0%` GPU overhead).

Launch `megaslot-serve` and open `http://127.0.0.1:4481/` in any browser.

> **LAN access (`--host 0.0.0.0`) & custom hostnames:** Requests addressed by IP literal (e.g. `http://192.168.1.42:4481/` or `http://[fe80::1]:4481/`) and matching same-origin browser calls work out of the box. For custom DNS/mDNS hostnames or cross-origin clients, set `MEGASLOT_ALLOWED_HOSTS` (e.g. `nas.local,megaslot.lan`) and/or `MEGASLOT_ALLOWED_ORIGINS` (e.g. `http://nas.local:4481`). Legacy `NEFON_ALLOWED_HOSTS` / `NEFON_ALLOWED_ORIGINS` fallbacks are supported.

---

## URL Modes & Bookmark Shortcuts

| URL | View Opened | Purpose |
| :--- | :--- | :--- |
| `http://127.0.0.1:4481/` | **Tab 1 — `CONSOLE`** | Default full SNES Studio Desk with shelves, slots, telemetry & live monitor |
| `http://127.0.0.1:4481/?mode=monitor2` | **Tab 2 — `2ND MONITOR`** | Dedicated side-screen `pi` / Claude Code observability cockpit (~70% stream viewport) |
| `http://127.0.0.1:4481/?tab=living` | **Tab 3 — `LIVING CORE & TRAINING`** | Dual-target local (`RX 7900 XTX`, `0 €`) + optional remote (`G4` / `SSH`) workbench |
| `http://127.0.0.1:4481/?tab=settings` | **Tab 4 — `SETTINGS`** | Live runtime readouts, sampling/think-budget presets & client config snippets |
| `http://127.0.0.1:4481/?demo=1` | **Demo Preview** *(combinable)* | Populates realistic sample telemetry (`?demo=1&tab=living&preview=local` or `preview=g4`) |

---

## Tab 1 — `CONSOLE` (SNES Studio Desk)

![MegaSlot Tab 1 — Console Desk](../assets/ui_console_v4.png)

- **Left Storage Racks (Zero Manual Load/Eject):** MegaSlot auto-routes **Slot 2** domain cartridges, `0 MiB` **MemCard** banks (`dev-docs`, `ui-tokens`, `wiki-50k`), and `.clm` **Turbo Lager** tables per request — shelves display real-time standby status and hit telemetry.
- **Top Hardware Deck:** Core Bay residency (`100% VRAM`), tactile **`PWR ON` / `RST`** controls plus a live **`DECENSOR` Hardware DIP-Switch** (`POST /api/decensor`, `240 KiB` runtime directional steering — zero Core weight edits, zero Cartridge slots consumed, bit-exact clean Base when `OFF`), strict **2-Slot** active bays (`Slot 1: Δ_t Pure Thinking` always-on + `Slot 2: On-Demand Domain`), `0 MiB` MemCard bay, and `Turbo Bay` (`FastMTP-v5-208` + `EVICT` + `.clm` speedometer).
- **Live Telemetry Bridge:** Prefill rate & TTFT, live Thinking/Answer/Context token counters, live Decode & Speculative Accept %, and VRAM / Prefix Ring status.
- **Dark CRT Monitor:** Defaults to **`LIVE MONITOR (pi)`** (passive observer — no chat input box required when coding from `pi`, Claude Code, or Cursor) with a 1-click toggle to **`CHAT`** (streams directly to `/v1/chat/completions` with `X-MegaSlot-Client: megaslot-chat`, `reasoning_effort`, `thinking_budget`, and `temperature`).

---

## Tab 2 — `2ND MONITOR` (`?mode=monitor2`)

![MegaSlot Tab 2 — 2nd Monitor Pi Cockpit](../assets/ui_second_monitor_v4.png)

Designed to stay permanently open on a secondary display while coding in `pi` or Claude Code:
- Compresses the SNES hardware deck into a slim horizontal header bar + left standby rail, freeing **~70% of the viewport** for the live CRT session stream.
- Right-hand live telemetry rail displays a **32-bar decode sparkline**, peak `tok/s`, speculative `MTP` vs `.clm` accept breakdown, prefill/prefix cache hit ratio, stacked context bar (`Prefill` / `Thinking` / `Answer`), VRAM breakdown, and the timestamped **Live Auto-Router Trace**.

### 4 Real-Time Drift Circuit Breakers (`/api/live-session`)

Both Tab 1 and Tab 2 surface four server-computed circuit breakers (`ok` / `warn` / `alert`) directly in the CRT toolbar:

| Circuit Breaker | What It Watches | Why It Matters |
| :--- | :--- | :--- |
| **`PREFIX_BUST`** | Linear follow-up prefix cache hit ratio (`cache_hit < 0.95`) | Catches accidental prompt mutations before a full multi-second re-prefill burns time |
| **`CTX_ROT`** | Active context length & compaction pressure | Signals when to flush to `MemCard V2` / compact before attention quality degrades |
| **`MTP_COLLAPSE`** | Rolling speculative acceptance rate (`spec_accept_pct`) | Detects draft-head / adapter desync or low-acceptance prose regimes |
| **`LOOP_WARN`** | Repeated tool errors / repetitive `[THINK]` loops | Flags runaway agentic loops early so you can steer or abort |

---

## Tab 3 — `LIVING CORE & TRAINING` (100% Standalone Local + Optional Remote GPU)

MegaSlot has **zero cloud vendor lock-in**. Every Living Core workflow can run **100% locally on your single RX 7900 XTX (`0 €`, zero cloud)** — or optionally burst to a remote **Colab G4 (96 GB)** or **SSH Linux GPU** when you want faster turnaround or full `Core v6/v7` Forge runs.

### Standalone Local Mode (`RX 7900 XTX · 100% OFFLINE · 0 €`)

![MegaSlot Tab 3 — Living Core Standalone Local](../assets/ui_living_core_local_v4.png)

- **`LIVE-PARALLEL` (5 Jobs, `0 MiB` VRAM Conflict):** Passive Live-Capture (`0 W` extra GPU), Kurz-Harvest (`90m`, `GPU-IDLE-GUARD`), 3-Lane Triage (`A/B/C`), `MemCard V2` CPU Build, and `Canary-64 + 20s Git-Diff BPB`.
- **`EXKLUSIV-GPU` (`AUTO-PAUSE ENGINE`, `<= 22.5 GiB` VRAM, `0 €`):** Local `LoopCart Wake-Sleep`, local `Slot 1 Δ_t Pure Thinking` (`~2–4h`), and local `Slot 2 Adapter (SW/UI/3D)` (`~1.5–3h`) via `Frozen-EXL3 + Checkpoint-Tape`.

### Optional Remote GPU Mode (`Colab G4 96 GB` / `SSH Linux GPU`)

![MegaSlot Tab 3 — Living Core Optional Remote G4 or SSH](../assets/ui_living_core_remote_v4.png)

- Inline **`[G4 | SSH]`** provider switch, live CU balance / burn-rate or `€/h` readout, configurable **Hard-Cap**, **Auto-Stop**, **Canary-64 Auto-Import**, 20-minute checkpoint sync LED, one-click **`STOP REMOTE NOW`**, dual Loss + KL-Anchor sparkline, and **Core v6/v7 Forge** presets (`Stage 0 REAP/REAM`, `EXL3 Quant 2.5 bpw`, `OPD Ph.1`, `OPSDC Ph.2`).
- Strict **2-Slot Consolidation & Safety Panels:** Displays frozen `Core_0`, `Slot 1: Δ_t Pure Thinking` (always trained fresh from `Core_0` + `40%` Anchor-Replay — zero cumulative drift), `Slot 2` standby count, `Canary-64` per-domain LED matrix, `1.5 MiB` MTP Head-Heal status, 1-click atomic **`ROLLBACK Δ_{t-1}`**, and `MemCard V2` / Hybrid-SSM stats.

---

## Tab 4 — `SETTINGS` & Client Config Snippets

![MegaSlot Tab 4 — Settings & API Snippets](../assets/ui_settings_v4.png)

- Displays live server readouts from `/health`, `/api/stats`, `/v1/clm/stats`, and `/v1/living-core/status` (backend, VRAM arena, `max_context`, `verify_k_max`, active `.clm` hot/cold paths, `--living-core-dir` R/W or Read-Only mode, uptime).
- Stores UI client defaults (`reasoning_effort`, `--think-budget`, deterministic `T=0.0` vs bilingual `T=1.0`, optional `MEGASLOT_API_KEY` Bearer token) locally in `localStorage`.
- Generates live, origin-aware copy-paste config snippets for **`pi`**, **`~/.claude/settings.json` (Claude Code)**, and **`curl`**.

---

## Backend Observability & Living Core HTTP Contract

### 1. Passive Live Session Monitor (`GET /api/live-session`)

Implemented in [`nefon/include/live_session_monitor.hpp`](../../nefon/include/live_session_monitor.hpp):
- Bounded ring buffer (`kMaxTurns = 16`, `kMaxTrace = 48`, UTF-8-safe `16 KiB` cap per text field) — zero pinned SSE sockets; polled non-blockingly by the UI (`400 ms` while busy, `1,200 ms` while idle).
- Hot-path token streaming uses a lock-free per-request `StreamBatch` flushing every `8` tokens or `150 ms` so decode throughput is unaffected.
- Auto-detects external clients (`pi`, `claude-code`, `cursor`, `megaslot-chat`, `anthropic-api`, `openai-api`) via `X-MegaSlot-Client` / `User-Agent` / endpoint.
- **Privacy Toggle:** Set `MEGASLOT_UI_LIVE_MONITOR=0` (or `NEFON_UI_LIVE_MONITOR=0`) to strip all prompt, `[THINK]`, content, and tool-argument text from `/api/live-session` while retaining all numeric telemetry and circuit breakers.

### 2. Safe Living Core API (`/v1/living-core/*`)

Implemented in [`nefon/include/living_core_api.hpp`](../../nefon/include/living_core_api.hpp):
- **Zero `fork()`, `system()`, or `popen()` inside `megaslot-serve`:** All mutating UI buttons strictly validate their JSON payload and atomically write (`tmp` + `rename`) a structured command record into `<living-core-dir>/pending_action.json` for external worker scripts to pick up safely.
- **Directory & Lockout Controls:** Configured via `--living-core-dir <dir>` (default `data/living_core`, env `MEGASLOT_LIVING_CORE_DIR`) and `--living-core-readonly` (env `MEGASLOT_LIVING_CORE_READONLY=1`, returns HTTP `403` on all `POST` actions). Rejects any `..` path traversal or unsafe identifier characters.

| Endpoint | Method | Purpose / Validated Schema |
| :--- | :---: | :--- |
| `/v1/living-core/status` | `GET` | Aggregates `training_live_status.json`, `staging_status.json`, `canary_report.json`, `cycle_history.json`, `../memcards/memcard_status.json`, `pending_action.json` (gracefully `null` when absent) + live engine snapshot |
| `/v1/living-core/harvest` | `POST` | `{ "action": "start\|pause\|stop", "max_minutes": 1..240, "only_when_idle": true }` |
| `/v1/living-core/train-start` | `POST` | `{ "backend": "local_rx7900xtx\|colab_g4\|ssh_remote", "job_type": "<safe_id>", "max_cu_cap": 0..1000, "auto_stop_on_finish": true, "auto_import_canary": true }` |
| `/v1/living-core/remote-stop` | `POST` | `{ "provider": "colab_g4\|ssh_remote" }` |
| `/v1/living-core/prepare-bundle` | `POST` | `{ "target": "local\|remote" }` |
| `/v1/living-core/rollback` | `POST` | `{ "slot": 1\|2, "target_version": "<safe_id>" }` |

### 3. Live Runtime Decensor Switch (`GET` / `POST /api/decensor`)

When `megaslot-serve` is started with `--decensor <map.safetensors>` (even with `--decensor-strength 0` to boot cleanly in `OFF` standby), the tiny `~240–288 KiB` steering vectors stay resident on GPU and can be flipped live from the **Tab 1 Core Bay DIP-Switch** or the **Tab 4 `Think`/`Ans` sliders** with **zero restart** and **zero HIP/CUDA graph re-capture**:

- **`GET /api/decensor`** (and `"decensor"` in `GET /api/stats`): returns `{ loaded, enabled, map_name, hotspots, rank, vram_kib, strength_scale, think_strength, answer_strength, threshold_scale }`.
- **`POST /api/decensor`**: accepts `{ "enabled": true|false, "think_strength": 0..10, "answer_strength": 0..10, "strength_scale": 0..10 }`, updates the graph-safe device scalar `d_mode_strength_`, and isolates prefix cache keys via a dynamic BLAKE3 hash so clean Base and steered KV/state blocks never cross-contaminate.
