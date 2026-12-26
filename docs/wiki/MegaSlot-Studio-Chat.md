# MegaSlot Studio Chat (`studio/`, `:4482`)

**MegaSlot Studio** is an optional, 100%-local **Pixel Chat Cockpit** (`http://127.0.0.1:4482/`) that sits cleanly alongside `megaslot-serve` (`:4481`) with **zero GPU/VRAM overhead** and **zero runtime dependencies outside Python 3 stdlib**.

Start it automatically via [`scripts/start_megaslot.ps1`](../../scripts/start_megaslot.ps1) or standalone via `python -m studio.megaslot_studio` — and disable it cleanly anytime with `-NoStudio`, `--no-mcp`, or `--no-compaction`.

---

## 1. Architecture & 100%-Offline Rich-Text Stack

- **Pure Python 3 Stdlib Backend:** [`studio/megaslot_studio.py`](../../studio/megaslot_studio.py) serves the UI and JSON/SSE API with **SQLite WAL + FTS5** persistence (`studio/db.py`), zero `node_modules`, and zero background cloud calls.
- **Strict Offline CSP (`0` External Requests):** Enforces `default-src 'self'` (allowing only the configured `megaslot-serve` origin when needed) so rendered Markdown, LaTeX, diagrams, and tool output never phone home.
- **Vendored Rich-Text Rendering (`studio/static/vendor/`):**
  - **`markdown-it@14.1.0`** (MIT) — Markdown parsing
  - **`DOMPurify@3.2.6`** (MPL-2.0 OR Apache-2.0) — HTML sanitization (`FORBID_TAGS: ['script', 'foreignObject', 'iframe', 'object', 'embed']`)
  - **`KaTeX@0.16.22`** (MIT) — offline LaTeX math + bundled `woff2` fonts
  - **`highlight.js@11.11.1`** (BSD-3-Clause) — syntax highlighting (incl. `powershell`, `dockerfile`, `cmake`)
  - **`mermaid@11.4.1`** (MIT) — offline diagrams configured with `securityLevel: 'strict'`, `htmlLabels: false`, `flowchart: { htmlLabels: false }`, and zero `<foreignObject>`
  - **Pure-SVG Pixel CRT ` ```chart ` Renderer** — zero-dependency bar/line chart cards with `[CHART | JSON]` view toggle and CRT palette (`#39d353`, `#58a6ff`, `#f2c14e`, `#ff6b6b`)

---

## 2. Chat Cockpit UX

- **Separate `[THINK]` Row:** Dedicated live thinking trace with a 3-line (`66px`) live tail that auto-collapses into a summary chip once `[THINK]` closes.
- **Collapsible Tool Groups:** Live `[WEB LIVE]` tool calls display a max-3-line tail and automatically collapse into a compact summary chip after completion. Groups containing actionable records (pending `[ALLOW FETCH]` approvals or generated-file downloads) stay expanded so those controls never disappear mid-turn.
- **Search Photos Strip:** Web-search turns render a toggleable photo strip (`Search Photos` ON/OFF) **strictly from server-registered search thumbnails** — never attacker-controlled page images. It renders only after streaming finishes (**0 px layout shift**), expands per message, and probes `/api/img/...?cache_only=1` first so no remote image is fetched without consent (`404 not_cached` is by design).
- **Attachments & Lightbox:** Drag-and-drop, `[+]` picker, or `Ctrl+V` paste for documents and images with inline preview lightbox (optional `--vision-passthrough` forwards OpenAI `image_url` payloads to vision-capable engines).
- **1-Click Copy Controls:** Instant `[COPY]` and `[COPY MD]` actions on messages and code cards.
- **Split Right Rail:** Top **`1/4` Live Telemetry HUD** (pure-CPU polling of `megaslot-serve` `/api/live-session`, zero GPU load) + bottom **`3/4` Living Memory Bank** (`L3` project memories & `L4b` web memories).
- **Headless Engine Pairing:** `megaslot-serve` exposes `--studio-url <url>` (default `http://127.0.0.1:4482`) to show the live `STUDIO CHAT` link in the Console tab rail, or `--no-web-ui` when using Studio as the sole frontend.

---

## 3. Zero-Cache-Break Effort Switching (`NONE ↔ LOW ↔ HIGH ↔ MAX ↔ PERSIST`)

MegaSlot Studio keeps KV/prefix caches hot across mid-conversation reasoning-effort changes:

- **`NONE`:** Uses `cap` mode paired with the engine's hard `[THINK]` (**Token ID `34`**) `-inf` sampler mask so the model emits **exact `0` thinking tokens** without rewriting earlier turns.
- **`LOW` / `HIGH` / `MAX` / `PERSIST`:** Uses `append` mode (with `PERSIST` sending `max` + `persistent: true` + `max_tokens: 32768` + `MAX RUN` up to `24h`).
- **RX 7900 XTX Live Verification (`Core v6`):** **`96.7%–99.6%`** prefix cache hit rate across the full 7-turn sequence **`HIGH → MAX → PERSIST → NONE → MAX → LOW → HIGH`**, with **exact `0` think tokens on `NONE`**.

---

## 4. Message `[REWIND]` & Chat `[BRANCH]`

- **2-Click Armed `[REWIND]`:** First click arms a confirmation displaying **`REWIND N MSGS + M MEMORIES?`**; confirming restores the rewound composer draft **and** its attachments, rolls back turn-created memories safely while protecting memories shared across branches via `origin_message_id`, and restores previously superseded entries.
- **1-Click Byte-Exact `[BRANCH]`:** Forks a conversation at any message while keeping the prefix byte-identical so it shares engine prefix checkpoints automatically.
  - **RX 7900 XTX Live Verification (`Core v6`):** **`99.0%` prefix cache hit** on Turn 1 of a newly branched chat.
- **`[EDIT]` Last-User Edit & A/B Answer Versions:** Editing a user message re-runs the turn while preserving the prefix cache; every attempt is stored in `message_versions` (effort, decode tps, timings, think/answer tokens) and can be switched **A/B** per message with the active version persisted (`/api/chats/<id>/messages/<msg>/edit`, `/versions`, `/versions/select`), including rollback and branch integration.

---

## 5. Projects, Living Memories (`L3` / `L4b`), 4-Tier Trust Matrix & 5-Level Taint

Implemented in [`studio/memory_bank.py`](../../studio/memory_bank.py) and [`studio/db.py`](../../studio/db.py):

- **Project-Scoped Memories:** Conversations organize under **Projects**, pairing **Living Project Memories (`L3`, default `600`-tok budget)** with **Web Memories (`L4b`, default `450`-tok budget)** via BM25 + German/Unicode folding and 64-bit simhash deduplication (`0 MiB` VRAM).
- **Hardened 4-Tier Trust Matrix (checked on final post-redirect HTTPS URL):**
  - **Tier A (`90d` TTL):** Allowlisted official docs (`rocm.docs.amd.com`, `learn.microsoft.com`, `angular.dev`, `docs.devexpress.com`, `www.postgresql.org`, `developer.mozilla.org`, `datatracker.ietf.org`, `modelcontextprotocol.io`, `docs.python.org`, `docs.github.com` — with blocked path prefixes such as `/answers/` and `/message-id/`).
  - **Tier B (`30d` TTL):** Corroborated technical hosts (`github.com`, `stackoverflow.com`, `arxiv.org`, `cppreference.com`) requiring **`>= 2` distinct root domains** with non-duplicate text (`simhash` distance `>= 8`).
  - **Tier C:** Uncorroborated or manual candidate memories (lower trust, never silently promoted).
  - **Tier D (Hard Block):** Rejects secrets (API keys, Bearer tokens, PEM blocks, URL credentials), high-entropy tokens in key contexts (`Shannon entropy >= 4.5`), prompt-injection payloads, and volatile/empty text.
- **5-Level Anti-Laundering Information-Flow Taint Ladder:**
  - `0 = TAINT_USER_TYPED` · `1 = TAINT_LOCAL_TOOL` · `2 = TAINT_ASSISTANT` · `3 = TAINT_ATTACHMENT` · `4 = TAINT_WEB`.
  - Taint **never drops** across compaction or re-read. Persistent `blob_taint` tracks content provenance to block taint laundering, `memory_audit` records lifecycle transitions, and automatic `redact_secrets()` scrubs sensitive strings **before** FTS5 indexing, memory storage, or recall excerpts.

---

## 6. Generic Web-Search & MCP Hub + Cache-Safe Date/Location

Implemented in [`studio/mcp_hub.py`](../../studio/mcp_hub.py) (disable completely with `--no-mcp`):

- **Fixed Canonical Tool Schemas (`web_search`, `web_fetch`):** Switch providers without breaking cached tool definitions.
- **Built-in DuckDuckGo Provider (`ddg`):** HTML/Lite search + SSRF-safe fetch requiring **zero API key**.
- **Allowlisted TinyFish MCP Provider (`tinyfish`):** Pinned to `https://agent.tinyfish.ai/mcp` (Streamable HTTP) with a strict allowlist of **only `search` and `fetch_content`** — all paid/arbitrary tools are hard-blocked.
- **DNS-Pinned SSRF Safe Image Proxy (`/api/image-proxy`, `[LOAD]`):** Validates initial URL and every redirect, blocks private/loopback/link-local/CGNAT/multicast IPv4 & IPv6 addresses, blocks tracking pixels, and strips `Cookie`/`Referer` headers.
- **Cache-Safe Frozen `DATE & LOCATION`:** Captures timezone/region offline and freezes `DATE & LOCATION` per chat (**`0%` prefix cache break** across days), while attaching live `fetched_at` timestamps to fresh tool results.
- **`web_fetch` `offset` / `find` / PDF:** Long fetched documents stay cached server-side and can be paged with `offset` and searched in-document with `find` (including PDF text extraction) instead of re-fetching.
- **Provenance Gate & `[ALLOW FETCH]`:** Unknown/external URLs are **not** fetched silently — the turn pauses with `url_requires_user_approval` and an `[ALLOW FETCH]` button; approvals are validated server-side (http/https only), persisted per chat (`approved_fetch_urls_json`, `/api/chats/<id>/approve-url`) and enforced again at dispatch. Web content carries `TAINT_WEB`, which never drops across compaction/re-read. TinyFish learnable URLs come **only from structured result metadata** — URLs embedded in page text or snippets never enter the allow-set (non-JSON search responses yield `urls: []`).

---

## 7. Stage M3 Zero-Loss Context Compaction & Cross-Chat Recall

Implemented in [`studio/compaction.py`](../../studio/compaction.py) and [`studio/recall.py`](../../studio/recall.py) (disable with `--no-compaction`):

- **6-Step Async Background APEC Compaction:**
  - Keeps the `messages` table **lossless and append-only** (never modifies or deletes raw turns).
  - Never summarizes a summary: inspects only newly frozen raw spans `(prev_cut_seq..cut_seq]` plus structured active state items (`goal`, `constraint`, `decision`, `fact`, `artifact`, `open_task`).
  - Runs the compaction prompt with **`reasoning_effort: "none"` + `cap`** (`max_tokens: 2048`) to keep foreground prefix caches untouched.
  - Pure-CPU **APEC op verifier (`< 2.5 ms`)** checks `ADD`/`SUPERSEDE`/`DROP` schema, verbatim quote matches, literal grounding (numbers/paths/SHAs/identifiers), and `constraint` `DROP` guards, plus strict 5-level taint inheritance.
  - Swaps atomically via **CAS + automatic Rebase** if new turns arrived during background compaction.
- **Cross-Chat & Bi-Temporal Recall Tools:**
  - **`chat_recall`:** Searches lossless raw turns and sibling chats strictly scoped to the active `project_id`.
  - **`memory_recall`:** Supports bi-temporal **`as_of`** point-in-time queries against active and superseded memories.
- **Pluggable `Seeder` Architecture (Pure Stdlib Phase 1):** Ships with `Bm25fFoldingSeeder` (Unicode/German folding + camelCase/snake_case splitting), `ExactSymbolSeeder` (file paths, symbols, CLI flags), and `Fts5Seeder` (SQLite FTS5) behind a clean `Seeder` interface.
- **Frozen 120-Query T4 Retrieval Gate (Verified):**
  - **Overall:** **`97.50%` (`117/120`)**
  - **Monolingual:** **`100.0%` (`60/60`)**
  - **Cross-lingual DE↔EN:** **`95.0%` (`57/60`)**

---

## 8. Document Corpus, Table & Python Tool Packs (`/folder`, `/docs`, `/tools`)

Implemented in [`studio/folder_mount.py`](../../studio/folder_mount.py), [`studio/table_engine.py`](../../studio/table_engine.py), [`studio/python_sandbox.py`](../../studio/python_sandbox.py) and [`studio/megaslot_studio.py`](../../studio/megaslot_studio.py) — all pure CPU, **0 % GPU**, no new LLM schema:

- **Tool Packs & `/tools`:** Per-chat packs `web`, `recall`, `docs`, `table`, `compute` with `GET/POST /api/chats/<id>/tools` (`mode: "now"` latches directly, `"fork"` enables on a branched chat). `/tools status` shows active packs, prompt version, sandbox state and estimated re-prefill tokens.
- **`/folder <path>|list|clear` (aliases `mount`, `dir`, `ordner`):** Mounts a read-only local folder into `doc_search`. Secret files (`.env`, keys, `id_rsa`, …) and images are filtered, sync is incremental (edit/add/delete detection), unmount removes all chunks, and forked chats re-index under their own `fld_…` doc IDs on first sync. Root/file swaps are rejected fail-closed via handle-based reads with containment + identity re-validation.
- **`/docs` Corpus Inspector (aliases `corpus`, `index`):** Opens a read-only modal listing everything indexed in the **current chat only** — per document: chunks, 32K blocks, size, estimated tokens, source (`folder` vs `attachment`) — plus mounted-folder chips and totals. Backed by `GET /api/chats/<id>/corpus`; never mutates state.
- **`table_query` (SQL over attachments):** Attaching a CSV/XLSX auto-latches the `table` pack; queries run read-only against an in-memory SQLite hydration with a function **allowlist**, hard `setlimit` resource caps, declared + actual blob budgets (24 MiB/file, 64 MiB cumulative) and always-valid JSON output (≤ 4000 chars, non-finite floats → `null`).
- **`run_python` (Windows AppContainer Sandbox):** Code executes only inside a verified AppContainer + Job Object (`compute` pack enable is refused with HTTP 400 while unverified). Surviving child processes are drained/terminated before output collection; generated files are collected through bounded, symlink/reparse-safe handle reads (count/byte caps, mid-read growth rejected) and rendered as download chips (`/api/attachments/<id>`).
- **Archive & Corpus Integrity:** Message/attachment/corpus payloads live in `.msarc` frames; compaction remaps references under a shared reentrant write lock with byte-exact backup/restore, fresh-reference hydration and fail-closed `.bak` recovery guards (pending recovery blocks reads, appends and copies rather than serving stale bytes). Folder anchors (`fld_…`, `message_id NULL`) can never be linked as message attachments (HTTP 409), and project changes migrate `chats` + `corpus_chunks` atomically.

---

## 9. Launch, CLI Flags & Key Endpoints

```powershell
# Recommended 1-click launcher (PowerShell 5.1 & 7+): starts GPU bridge + megaslot-serve + Studio (:4482)
.\scripts\start_megaslot.ps1 -Studio
# Disable Studio, GPU bridge, or .mslot cache individually:
.\scripts\start_megaslot.ps1 -NoStudio -NoGpuBridge -NoMslotCache
```

```bash
# Standalone Studio companion (against an already running megaslot-serve)
python -m studio.megaslot_studio \
  --host 127.0.0.1 \
  --port 4482 \
  --engine-url http://127.0.0.1:4481
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` / `--port` | `127.0.0.1` / `4482` | Bind address and port (`MEGASLOT_STUDIO_PORT`) |
| `--engine-url` | `http://127.0.0.1:4481` | Target `megaslot-serve` base URL (`MEGASLOT_ENGINE_URL`) |
| `--db-path` | *(default local SQLite)* | SQLite WAL/FTS5 database path (`MEGASLOT_STUDIO_DB`) |
| `--api-key` | *(from env)* | Optional server-side Bearer key (`MEGASLOT_API_KEY` / `NEFON_API_KEY`) |
| `--gpu-telemetry-file` | `%TEMP%\megaslot_gpu_telemetry.json` | Windows AMD ADL2 telemetry JSON path |
| `--no-gpu-bridge` | *(off)* | Do not auto-spawn `scripts/win_gpu_telemetry_bridge.py` on Windows |
| `--vision-passthrough` | *(off)* | Send OpenAI `image_url` arrays for attached images |
| `--no-mcp` | *(off)* | Disable Stage M4 Web-Search & MCP Hub completely (no outbound calls) |
| `--no-compaction` | *(off)* | Disable Stage M3 zero-loss context compaction and recall tools |

**Core HTTP Routes:** `/api/projects`, `/api/chats` (incl. rewind/branch/abort/compact), `/api/chats/<id>/{messages, folders, tools, corpus, approve-url, export}`, `/api/memories` & `/api/memories/from-tool`, `/api/attachments`, `/api/config`, `/api/engine/{status,live,abort,close-think}`, `/api/mcp/{status,config}`, `/api/img/...` and `/api/image-proxy`.

---

## 10. Verified Test Matrix (`0` Failures)

| Suite | Result | Scope |
| :--- | :---: | :--- |
| C++ CPU CTests | **`34/34` PASS** | Core engine, `.mslot`, `TurboChip v3` CPU, Pillar #3 & M1, hardening & UX |
| RX 7900 XTX GPU Parity | **`365/365` PASS** | Full NemoChonk & kernel silicon parity on `gfx1100` |
| Studio + Playwright | **`28/28` PASS** | End-to-end UI, offline CSP, Markdown/KaTeX/Mermaid/chart, rewind/branch, memories |
| Studio `unittest` discovery (`test_megaslot_*.py`) | **`115/115` PASS** | Full Studio suite incl. P1/P2 security regressions (anchor linking, project migration, provenance gate, table limits, archive fail-closed recovery, folder races, real AppContainer child-writer) and `/docs` corpus inspector |
| Stage M3 Compaction & Taint | **`15/15` PASS** | APEC verifier, CAS+Rebase, taint anti-laundering, recall & redaction |
| PowerShell Tooling | **`7/7` PASS** | `scripts/start_megaslot.ps1` & `scripts/megaslot_clm_sync.py` |
| Live RX 7900 XTX (`Core v6`) + Playwright E2E | **`8/8` PASS** | Real-silicon effort switching (`96.7%–99.6%`, `0` think on `NONE`), branch (`99.0%` hit), live tools & HUD |
