# MegaSlot Core v6 — Engine Overnight Log (`2026-12-23` → `2026-12-24 08:25 CET`)

> Commander: `[Engine-Overnight-Commander] DeepSeek V4.1 Flash Max` (`opencode/opencode-go/deepseek-v4.1-flash`, `build`, `max`, `auto_accept`)
> Rules: `0 %` local GPU all night, isolated swarm build dir only, never touch UI files, no pings to `Engine` (`db509c56`) until `08:25 CET`.

---

## 21:47 CET — Session start / Phase 1 kickoff (Wave-4C on disk)

- Read full runbook `docs/engine_overnight_commander_runbook_2026_12_23.md`.
- Verified `HEAD = 04b5ff2` (runbook commit), branch `feat/nemochonk-engine` tracking `fork/feat/nemochonk-engine`.
- Disk state confirmed:
  - Modified (Engine): `nemochonk_http_server.cpp`, `nemochonk_kernels.cu` (140 `size_t` promotions), `nemochonk_engine.hpp`, `nemochonk_ghost_looper_gate.hpp`, `nemochonk_kernels.cuh`, `settings_registry.hpp`, `test_ghost_looper_gate_cpu.cpp`.
  - Modified/Untracked (UI, untouched): `web_ui.hpp`, `test_megaslot_studio.py`, `studio/*`.
  - Untracked (W4C): `nemochonk_1m_safety.hpp`, `nemochonk_audit_dump.hpp`, `nemochonk_tombstone_journal.hpp`, `test_corev6_audit_dump_cpu.cpp`, `test_tombstone_journal_cpu.cpp`, `scripts/eval_core_v6_dump.py`.
  - Still pending: `nemochonk_engine.cu` W4C-1 wiring, `test_longctx_1m_cpu.cpp`, `nefon/CMakeLists.txt` test registration, swarm build + CPU CTests, commit/push.
- Started Phase 1: standalone CPU/ASan verification of W4C-2 (`test_corev6_audit_dump_cpu` + `eval_core_v6_dump.py` E2E) and W4C-3 (`test_tombstone_journal_cpu`), in parallel with W4C-1 engine wiring.
- No GPU binaries started. `:4481` / `:4482` untouched. `Engine` (`db509c56`) not messaged.

## 21:55 CET — Phase 1 verification done standalone + workers dispatched

- **W4C-2 verified standalone (CPU + ASan/UBSan, 0 % GPU):** `test_corev6_audit_dump_cpu` → `48 passed, 0 failed`; `--export-synthetic` → 8 DSA layers + `audit_summary.json`; `scripts/eval_core_v6_dump.py` → `rc=0`, produced `eval.json`/`eval.md`.
- **W4C-3 verified standalone (CPU + ASan/UBSan):** `test_tombstone_journal_cpu` → `SUMMARY: passed=50425 failed=0`; `test_ghost_looper_gate_cpu` → `SUMMARY: passed=317824 failed=0`.
- **Worker W4C-1** (`mistral-vibe/mistral-5-0-flash`, auto-approve, max): agent `1fe269d1-0cc9-4808-b7d9-3c68976a25eb` — wiring `nemochonk_1m_safety.hpp` + CoreV6AuditDumper hooks + mslot `dsa_idx_host` fingerprint + `test_longctx_1m_cpu.cpp` + CMake registration for 3 tests + swarm build + 57/57 CPU CTests + commit/push (Engine files only).
- **Bug worker (Phase A read-only)** (`mistral-vibe/mistral-5-0-flash`, max): agent `127d7a24-6798-4761-b458-1f5501a257c9` — investigating 21:42 persistent-chat `STUDIO NOTICE: Tool budget` ↔ `default_persistent_tool_verify_cue` echo loop via `C:\Users\benni\.megaslot\studio.db` copy + `nemochonk_http_server.hpp` / `megaslot_studio.py` code; root-cause report + Engine-side patch proposal requested.
- **HF check (21:54 CET):** `hdbenni/nemochonk-core-v6-session1` HEAD `b64b586` lastModified `2026-12-23 18:36 UTC` — no new MTP v7 / OpticPak / Ghost Looper / Phase B2-C-3-C-4 weights dropped yet (only trainer code + data files).
- **Watchdog (`473eae35`)** sent a short intro/coordination note (queued, no ping to `Engine`).
- Heartbeats scheduled (target agent `4f1a07d5-5ca8-47d6-ba3c-f0156d950d83`): `cv6-opus-audit-2305` (`f4144222`), `cv6-opus-audit-0405` (`09d04d16`), `cv6-morning-wakeup-0825` (`e9390fb5`).
- User update noted: 0 % GPU rule lifted 23:00–08:00 CET; orchestrator spawns `mistral-vibe/mistral-5-0-flash` (`auto-approve`, `max`) for all executing work.

## 21:56 CET — External Opus Packet #8 update received via `Engine` (`db509c56`, inbound only, no reply sent)

Adopted into Wave-4C/4D scope + kill list (80/80 checks):
1. **W4-B3 Ghost Looper v2 (before 23:05 Opus audit):**
   - **KILL decode-time streaming E-Value on self-generated tokens** (`E[log(p_g/p_0)] = -KL <= 0` → 0 power). `VilleEValueGate` ONLY as **session-level E-value on user text + tool outputs** (`87 %` Turn 1, `100 %` Turn 3, `3.7 %` FPR) — mark/document in code.
   - **Running-Product-Clamp:** `M_cur <= 1.25` across looped blocks `{17, 22, 27, 32}`, non-hard blocks capped at **3 %** (keeps `1.25×` hard, prevents block-32 starvation).
2. **Door-2 `B2` Weight-Threshold Dispatch (`GO`):** ranks `1–6` sync, ranks `7–10` defer Gate-Transport (`1.7 %` residual error, `15 %` faster). Deferral ONLY by **router weight**, NEVER by hot-tier residency (preserves prefix parity).
3. **Speculative Tree (`Lossless-Tree` mandatory):** recompute residual recursively after EVERY rejected sibling (`0.0005` vs `0.099` TV); **KILL Route-Aware Leaf Pruning**.
4. **`OpticPak` / `DeltaCard`:** **KILL Two-Pass-Fovea** (`150 ms`) → **GO Pre-Encoder PDF-Page-Pruning** (`2×2` matched filter, `-79 %` time); **KILL Subspace-Projection-Erasure** → **GO `0.5 ms` Snapshot-Restore + Affin-Monoid-Merge** `S_AB = S_B + (S_A - S_0)·P_B`.
5. **Info:** `FastMTP v7` HF link arrives ~`21:55 CET` via `473eae35` / HF poll — will download + CPU-verify + prepare launch script when present.
- No reply sent to `db509c56` (quota-sleep respected).

## 21:57 CET — BLOCKER from G4-Overnight-Watchdog (`473eae35`): Colab G4 session lost

- Colab G4 session `core_v6_g4` was pruned/lost server-side at `21:40:16 CET` (`0` active assignments). Last successful exec `21:05 CET` at FastMTP-v7 step `575/800` (`10.43 s/step`), best step 300: `Overall 69.80 %`, `KL 1.0134`, `DE 64.41 %`.
- **HF has NO Phase-D upload**; `/content` state lost. CU balance intact: **1042.74 CU**.
- Watchdog is attempting a new G4 session (Colab backend currently HTTP 503 "capacity temporarily unavailable", retry loop). Plan: new G4 session → re-bootstrap from HF (student 30.9 GB + public parent `mistralai/NemoChonk-Nano-95B-A7B-Preview` + HF packs/adapters) + recover G4-only scripts/packs from Colab history → quickwins/gates/overnight re-run.
- **No new HF drops expected for now** (Phase D / C-2b / Ghost Looper uploads stalled until G4 is back). Engine lane continues unaffected: Wave-4C finishing now, W4-B3 v2 + bug investigation running, HF poll continues for any late drop.

## 22:00 CET — Persistent-chat loop bug: root cause found (Phase A), Phase B fix started

- Incident in DB (chat `1bd78210…`, "Siddhartha Gautama", user msg `b941f9c0…`, assistant `ee0c0039…`, 21:42:30 CET): 2 engine rounds in one persist turn; round 1 = 50,515-char content echo loop (12,727 answer tokens), counts: tool cue `strictly verify every number, contradiction` ×88 (content) / ×10 (reasoning), `STUDIO NOTICE` ×87 / ×4, `[VERIFIED]` ×88.
- **Root cause chain:**
  1. Studio persist refactor (`resolve_tool_budget_for_effort` in `studio/mcp_hub.py:60`, live ~18:14–18:17) made persist unlimited (`turn_max_tool_calls=None`, ≥256K chars, `max_rounds=None`) → tool-budget/`force_final_answer` path dead for persist; `tool_choice` stayed `auto`.
  2. `STUDIO NOTICE: Tool budget…` text from an earlier 14:48 turn (old 16K cap) persisted in `reasoning_content` and was replayed into the 20:42 prompt via `build_replay_assistant_messages`.
  3. Engine persistent verifier still had `has_active_tools=true` → injected `default_persistent_tool_verify_cue` ("call the appropriate tool") — directly contradicting the stale NOTICE.
  4. Injected cues are streamed as reasoning and replayed next round → model echoed cue + NOTICE forever; after nudge cap (3/generation) think closed and model emitted the echo as `delta.content` (~50K chars).
  5. Engine guards missed it: inter-nudge digest needs identical segments (model varied text); `ThinkLoopDetector` skips injected tokens and raises prompt-quote repeat threshold 3→6 (echoed cue WAS in prompt); engine guards only watch think-phase, not content-phase.
  6. Studio guards missed it: `_PERSIST_NUDGE_RE` matches only continuous cue wording ("every requirement"), not tool cue ("every number"); `_detect_think_loop` only runs on reasoning, not content; escalation requires preamble < 350 chars; persist `max_rounds=None`.
- **Phase B fix (Engine-owned, worker `127d7a24` resumed):**
  - P1: detect `[STUDIO NOTICE: Tool budget` in last 2 tool msgs (and `tool_choice=="none"`) → `has_active_tools=false` → no-tool cue (no "call the appropriate tool").
  - P2: hard-stop on verbatim ≥48-char cue echo in `think_tail` without `[VERIFIED]`/`[GOAL_MET]` → `disable_for_turn("cue_echo")`.
  - P3: content-phase anti-loop (`NEFON_PERSISTENT_CONTENT_ANTI_LOOP` default on in persist, ≥1024 content tokens, `min_repeats=4`, bypass prompt-quote desensitization) → finish_reason `length`, stop_reason `content_anti_loop`.
  - Tests in `test_sprint_c_ux_and_config.cpp`, swarm build + 57/57 CPU CTests, commit/push.
- **Studio-side follow-up (for UI agent, NOT edited by Engine):** fix `_PERSIST_NUDGE_RE` to match both wordings; run `_detect_think_loop` on content too; drop `<350`-char precondition for content loops; strip engine cue text / `[STUDIO NOTICE…]` from replayed reasoning/tool content.
- **USER CLARIFICATION:** unlimited tool calls/rounds in `persist` are INTENTIONAL (modeled after `gpt-6.3-astra` persistent mode: turn ends only when configured time is reached or desired result achieved). → Removed "restore finite persist budget" from Studio follow-ups; notified Phase-B worker not to cap persist. Spawned research worker `ae1dc209-b53f-442c-a937-d8d27225ea69` (`mistral-5-0-flash`, max) for web research on gpt-6.3-astra persistent mode + local audit of deadline/goal-met/cue/guard design (read-only).

## 22:08 CET — Persistent-mode research (gpt-6.3-astra vs. local) completed — key deviations

- **Sources (fetched 2026-12-23):** `https://developers.openai.com/api/docs/guides/persistent-reasoning` and `https://developers.openai.com/api/docs/models/gpt-6.3-astra`; community: openai/codex issue #67649.
- **Astra persistent reasoning (documented):** Responses API beta, `reasoning.experimental.persistent.deadline: "24h"` + hosted `clock` tool + `background: true`, `reasoning.effort` unset. Stops only on (1) model's own final answer (goal-met is model-internal), or (2) **absolute wall-clock deadline** (`status:"incomplete"`, `reasoning_deadline_exceeded`, includes queue + tool-wait time). Time awareness via typed items (`reasoning_deadline`, `current_time_reminder`, `clock_call`), nothing injected into reasoning text. **No documented `[VERIFIED]` marker, no injected verify cues/nudges, no server anti-loop** → our marker/cue verifier is a local invention.
- **Local deviations found:**
  1. **Critical — no end-to-end deadline:** Studio payload never sends `persistent_timeout_s`/`max_think_seconds`/`deadline`; engine `timeout_s=0` → `deadline_exceeded()` always false. Studio `max_runtime_s` default `0=off` (1800 was per-chat). Even if sent, controller is per `run_generation` with `start_clock` per round → deadline restarts each tool round.
  2. Engine emits `persistent_stop_reason`/`persistent_elapsed_s`/`timeout_s` in usage timings; Studio never reads them.
  3. Goal-met marker only checked at think-close intercept **after ≥1 nudge** (and pre-cue `[VERIFIED]` intentionally ignored per existing test); content-phase `[VERIFIED]` never detected (incident had `[VERIFIED]` ×88 in content). Marker contract only stated inside the cue text.
  4. Tool verify cue unconditional "call the appropriate tool" (contradicts budget notices; Phase B P1 mitigates).
  5. Nudge cap (3 with tools / 6 continuous) is **per generation**, no cumulative per-turn guard; Studio `max_rounds=None` for persist + char/fail caps can still fire STUDIO NOTICE.
  6. Injected cue tokens stream as `reasoning_content` and are replayed byte-exact (`build_replay_assistant_messages`) → echo amplification. Astra uses typed clock items instead.
  7. Doc drift: `settings_registry.hpp:717` says "tool turns capped at 2" vs code default `kDefaultMaxToolNudges=3`.
- **Recommendations:** P0 deadline wiring (Studio sends remaining `persistent_timeout_s` each round; non-zero persist default e.g. 1800; Studio honors `persistent_stop_reason`; optionally engine absolute deadline field) — Studio-side mostly UI-agent-owned; P1 goal-met honoring (note conflict with existing test "pre-cue [VERIFIED] ignored" → user decision); P2 conditional/neutral tool cue wording; P3 per-turn cumulative nudge guard; P4 hide injected cues from streamed/replayed reasoning; P5 Studio loop guards. Phase B Engine P1–P3 (budget-notice→no-tool cue, cue-echo hard-stop, content anti-loop) remain in flight.

## 22:12 CET — Wave-4C COMMITTED & PUSHED: `1484f3a`

- **Commit `1484f3a`** (17 Engine files, `04b5ff2..1484f3a` pushed to `fork/feat/nemochonk-engine`):
  `feat(wave4c): native 1M idx-host wiring, per-head alpha, Core-v6 audit dump & tombstone journal (56/57 CPU; no_fork_or_shell pre-existing at HEAD)`
- Contents: `nemochonk_engine.cu` W4C-1 wiring (release cleanup, `resolve_max_pos_cap` + `NEFON_ALLOW_EXTRAP_CTX`, `NEFON_NEMOCHONK_IDX_HOST` auto policy + mapped pinned idx/MTP-idx caches + WSL2 9.5 GiB budget warn, `NEFON_DSA_PER_HEAD_ALPHA` opt-in (0-ULP no-op when empty/1.0) passed to 4 trunk DSA launches only, CoreV6AuditDumper opt-in hooks (keys+queries per DSA layer, MoE topk), batched `plan_prefix_capture_guard` (≤128-block batches, RAM cap truncation when disk spill off)), `mslot_arena_cache.hpp` `dsa_idx_host` fingerprint byte, `nemochonk_engine.hpp` audit member (+ duplicate `dsa_kv_is_host()` accessor fixed), `test_longctx_1m_cpu.cpp` (410 checks), `CMakeLists.txt` (+3 tests), plus W4C-2/W4C-3 files, `nemochonk_kernels.cu/.cuh` (140 size_t promotions + `d_head_alpha`), `settings_registry.hpp`, `nemochonk_http_server.cpp` payload max 64..512 MiB.
- **Swarm build (isolated dir):** `megaslot-serve`, `test_longctx_1m_cpu`, `test_corev6_audit_dump_cpu`, `test_tombstone_journal_cpu`, `test_nemochonk_gpu_parity` (compiled only) → BUILD_EXIT=0, 0 errors, new warnings fixed; `test_longctx_1m_cpu` ASan/UBSan `passed=410 failed=0`.
- **CTests:** `98% tests passed, 1 tests failed out of 57` using GPU-safe filter `-LE gpu -E "gpu_parity|half_bit_parity|probe|exl3_half_bit_cpu"` (NOTE: old filter without `-LE gpu` would have launched ~34 GPU-labeled binaries! Use GPU-safe filter for all 0%-GPU runs). All 3 new tests PASS; `test_mslot_arena_cache` rebuilt & PASS.
- **Sole failure `no_fork_or_shell` is pre-existing at HEAD~1:** `nefon/csrc/server/main_serve.cpp:93 fork()` (committed in `rocm_wsl_gpu_wakeup`, untouched by Engine) — not caused by Wave-4C; note for Opus audit / follow-up.
- Working tree now only has UI-owned WIP (`studio/*`, `web_ui.hpp`, `test_megaslot_studio.py`, `docs/wiki UI`); W4-B3 v2 worker unblocked to apply Packet-#8 fixes; Phase-B bug worker waits for W4-B3 commit before its swarm build.

## 22:15 CET — Wave-4D workers started (Phase 4, uncommitted new files, standalone verify only)

- **W4D-1** (`2ea6d5e7-6415-4f9c-adc2-5246c573154f`, mistral-5-0-flash max): Hybrid QKLT-K32 (32 B K) + WHT-V2 (96 B V, never QKLT-V) + unweighted residual outlier store (τ, 2 % cap, 4-bit overflow) + R-QKLT rank-invariant L1 sketch ({14,6,6}, ≤600 MiB @ 8M) + Packet #7 Cauchy-Schwarz bound → `nefon/include/nemochonk_qklt_kv.hpp` + `test_qklt_kv_cpu.cpp` (ASan, no commit yet; no CMake/other edits).
- **W4D-2** (`59a015df-8830-496d-9fc8-b06526c2de6a`, mistral-5-0-flash max): K3 `0-LDS` GDP-Left-Fold port from Paket #3 `kern/k3_gdp_fold.cl` → `nemochonk_gdp_vgpr_fold.cuh` + `.cu` + `test_gdp_vgpr_fold_cpu.cpp`; LLVM-24 tuning target ≤128–160 VGPR, 0/0 spills, 0 `v_dual`, 0 LDS via offline gfx1100 compile/disasm; bit-exact CPU reference `a=0..32`. Opt-in `NEFON_GDP_VGPR_FOLD=0`.
- W4D-3 (`megaslot-clm-pack` CLI + W14-1 `NEFON_FAST_APPLY_DRAFT` opt-in) and W4D-4 (`test_tombstone_http_cpu.cpp` bridge) queued to spawn after the persistent-bug fix commit settles (avoid parallel git commits).

## 22:17 CET — W4-B3 v2 (Opus Packet #8) COMMITTED & PUSHED: `1551b52`

- **Commit `1551b52`** (`1484f3a..1551b52` on `fork/feat/nemochonk-engine`), exactly 2 files (+539/−3): `nemochonk_ghost_looper_gate.hpp`, `test_ghost_looper_gate_cpu.cpp`.
- **VilleEValueGate session-level-only:** explicit contract in comments (external observations = user text + tool outputs only; KILL decode-time streaming E-value on self-generated tokens, `E[log(p_g/p_0)] = -KL <= 0`, 87 %/100 %/3.7 % FPR); new `VilleObservationSource { kUserText, kToolOutput, kDecodeSelfGenerated }`; `observe_external/observe_user_text/observe_tool_output/observe_decode_self_generated`; self-generated or unknown source = strict no-op + persisted `rejected_self_generated_updates()` counter (reset in `reset()`, cumulative in `reset_epoch()`, in `operator==`); legacy `update()` unchanged; sizeof static_assert updated (80 B, trivially copyable).
- **RunningProductClamp (new §7b):** `kNonHardBlockDeltaCap=0.03f`; hard blocks `{17,22,27,32}` equal-share limit `min(0.057, (1.25/m_cur)^(1/remaining)−1)` with float-rounding-safe `nextafter` bound so `m_cur·(1+lim)^remaining <= 1.25` strictly; non-hard blocks symmetric ±3 % (state untouched, non-finite→0); negative deltas shrink with floor > 0; `m_cur` capped at 1.25; `hard_blocks_applied`; zero-heap `RunningProductClamp` wrapper.
- **Tests:** standalone ASan/UBSan `SUMMARY: passed=338387 failed=0` (+20,563 new checks over 317,824 baseline; randomized 20K-iteration stress, block-32 starvation check, NaN/Inf, out-of-order).
- Phase-B bug worker (waiting for this commit) now unblocked to edit/build/commit.

## 22:20 CET — W4D-2 done; W4D-3 & W4D-4 dispatched

- **W4D-2 (K3 GDP-Left-Fold HIP port) COMPLETE (files uncommitted):** `nefon/include/nemochonk_gdp_vgpr_fold.cuh`, `nefon/csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu`, `nefon/tests/test_gdp_vgpr_fold_cpu.cpp`.
  - Offline gfx1100 compile (AMD clang 24.0.0git, `-mllvm -amdgpu-enable-vopd=0 -ffp-contract=off`): **145 VGPR**, 25 SGPR, **0/0 spills**, **0 LDS**, **0 `v_dual`**, scratch 0, occupancy 9, Wave32 (Paket #3 clang 18: 176 VGPR; Paket #4 clang 24 raw OpenCL: 248 VGPR; target ≤128–160 met).
  - CPU test ASan: `passed=23 failed=0`; **bit-exact `a=0..32`: 0 deviating words out of 8,515,584** (matches Paket #3); FP64 oracle max rel err `9.119e-07`; `NEFON_GDP_VGPR_FOLD` default off + launcher fallback tested.
  - Note: 145 VGPR > 128; <128 would need 8-cols × 4-row-blocks split (changes FP order) — documented future option. HIP kernel compiled offline only (not GPU-executed, per 0 % GPU).
- **W4D-3** (`bd790512-0739-4283-b52e-f1ac51979124`, mistral max): `megaslot-clm-pack` CLI (Tier-2 `--clm-cold` lossless offline packer, >64 MiB bypass, verify/dry-run) + W14-1 opt-in (`NEFON_FAST_APPLY_DRAFT=0` in `settings_registry.hpp`, `nemochonk_fast_apply_optin.hpp`, `test_fast_apply_optin_cpu.cpp`, CMake targets) — owns `settings_registry.hpp` + `CMakeLists.txt`.
- **W4D-4** (`cfb0186e-cc8b-4f4a-ad90-b604cdec3ce8`, mistral max): Tombstone-Journal opt-in HTTP/state bridge (`/api/tombstone/status`, `/api/tombstone/apply`, `NEFON_TOMBSTONE_JOURNAL=0` default, zero overhead when off, JSON schema, apply validation, snapshot/persistence) → `nemochonk_tombstone_http.hpp` + `test_tombstone_http_cpu.cpp` (route hook into `http_server.cpp` deferred).
- W4D-1 still running (`2ea6d5e7…`); bug Phase-B worker running (swarm build + 57/57 GPU-safe filter + commit).

## 22:30 CET — Persistent bug Engine fix COMMITTED & PUSHED: `a0e9547` (+ UI-Shadow collision flagged)

- **Commit `a0e9547`** (`1551b52..a0e9547` on `fork`), 3 Engine files, +438/−4:
  `fix(persist): remove tool-budget cue contradiction + cue-echo/content-loop hard stops (Opus Packet #8 bug)`
  - `nemochonk_http_server.hpp`: P1 `tool_choice_json_is_none()` + `messages_indicate_tool_budget_exhausted()` (last 2 `role=="tool"` msgs scan for `[STUDIO NOTICE: Tool budget`, case-insensitive, string or parts array); P2 `PersistentVerifyController::cue_text` + `kCueEchoWindow=48` allocation-free `think_tail_echoes_cue()` → `disable_for_turn("cue_echo")` unless `[VERIFIED]/[GOAL_MET]` tail; P3 `ThinkLoopDetector::is_looping(apply_prompt_quote_raise)` + content anti-loop (`NEFON_PERSISTENT_CONTENT_ANTI_LOOP` default on, ≥1024 tokens, `min_repeats=4`, check every 64, queried with `raise=false` so prompt-echo isn't masked).
  - `nemochonk_http_server.cpp`: `persist_tools_active = has_tools && !budget_exhausted && !tool_choice_none` drives `has_active_tools` + cue selection; telemetry `persistent_stop_reason += "+budget_notice"`; `cue_text` set; content-loop stop → `finish_reason="length"`, `stop_reason="content_anti_loop"`.
  - `test_sprint_c_ux_and_config.cpp` +232: new `[14/14] test_persistent_budget_notice_cue_echo_content_guard` (P1 notice/None scanning, P2 echo hard-stop incl. benign short quote / `[VERIFIED]` tail / custom cue, P3 prompt-quote-raise bypass proof, threshold, env gate). Direct run: **380 passed, 0 failed**.
  - Build swarm OK (`megaslot-serve`, `test_sprint_c_ux_and_config`, `test_nemochonk_cpu`). ctest GPU-safe `-LE gpu -E "gpu_parity|half_bit_parity|probe"`: **56/58** — fails: #12 `no_fork_or_shell` (pre-existing at HEAD) + #58 `nemochonk_cpu` (**caused by foreign uncommitted edit, see below**, 288 passed / 1 failed).
- **COLLISION:** UI-Shadow agent `6359054c-b25b-4d86-8587-a538b3b88286` (parent `fac002f7`) made uncommitted edits to Engine-owned `nemochonk_http_server.{hpp,cpp}` at 22:16–22:17: (1) hpp removed `passes_used > 0 &&` from continuous-branch `has_persistent_goal_met_marker` (breaks committed `test_nemochonk_cpu` check "intercepts first [/THINK] even if [VERIFIED] appeared before the cue" — A/B proved pre-existing HEAD OK, their hunk breaks it); (2) cpp `req_start_tp` request-entry timestamp + `start_clock(req_start_tp)` (deadline includes prefill — valuable). Bug worker preserved their hunks unstaged via index surgery; HEAD contains only Engine hunks. Sent coordination message to `6359054c` (revert hpp or update `test_nemochonk_cpu.cpp` + respect Engine file ownership). Do NOT revert foreign hunks unilaterally.
- Running engine binary (built 18:43) predates `a0e9547` → needs rebuild/restart after 23:00 CET for live effect; until then Studio guards are the only live protection.
- Studio follow-ups (UI agent, no budget restore): `_PERSIST_NUDGE_RE` both wordings; `_detect_think_loop` on content; drop `<350`-char precondition; strip cue/NOTICE from replayed reasoning/tool content.

## 22:31 CET — External Opus Packet #9 update (via `Engine` inbound, 81/81 checks; no reply sent)

1. **W4D-1 correction (relayed immediately to worker `2ea6d5e7`):** store a **512 B chunk-mean vector for V per 256K chunk**; center `V_c = V - mu_chunk` BEFORE `WHT-V2` (cost `+0.002 B/tok`) → halves WHT-V2 error (`11.7 % -> 4.6 %`). **Budget clarification:** `138 B/tok/L` = `K32 + WHT-V2(96) + 2 % Outlier`; **`+ 64 B L2 indexer = 202 B/tok/L` = `12.6 GiB @ 8M`**.
2. **Speed lever `P2.12`:** stacked adapter `A_0 B_0 + A_1 B_1 = [A_0 A_1][B_0; B_1]` halves LoRA launches (`+7 ms/step` = pure launch latency; real streamed dense-trunk size `2.342 GB`; new FastMTP roofline `520 tok/s`; Infinity Cache = `0 %` on cyclic weights → KILL).
3. **ROCm warning & parity `P3.12`:** `ExLlamaV3 1.7.5` disables Aux-Stream under ROCm due to event-sync stalls (always measure overlap!); for `Door-2 B2` parity, ranks `1–6` must respect GPU/CPU summation order (`IsoMoE arXiv:2611.27604`).
4. **`OpticPak` PDF pruning `P3.17–P3.21`:** prune in `28 px` merge units, `2×2` filter over whole page before tiling + **1 gap-length token per deleted whitespace run** (for NoPE+GDP table columns). Full report: `docs/reviews_2026_12_23/opus_packet_9_report.md` (lab repo).
5. Reminder: `23:05 CET` Opus 5.6 High Audit Window #1 in ~35 min.

## 22:34 CET — G4 Watchdog recovery OK + Teacher-Dataset-Audit worker dispatched

- **Watchdog `473eae35`:** G4 recovery successful — new session adopted via Web-UI allocation, bootstrap complete (repo `c8f05e6`, exl3 sm_120, Student 29 GB, Parent 59 GB, all HF packs, reconstructed missing packs incl. bit-exact `reap_keep_indices` max_l2_err `1.953e-3`, ReasonXL DE/EN, 256 KL prompts, `c2b_merged_756`). Pre-overnight gates running (Gate 1 kl_decomp+router_hist → Gate 3 C-AdamW 30 steps → Overnight Stage 1 Phase B2 Living-Core r=64). Still **no new HF drops**; Watchdog pings on each drop.
- **Worker spawned** (`G4 Teacher-Datasets Audit (HF Streaming, CPU)`) per Watchdog request: streaming-audit `open-thoughts/AgentTrove`, `nvidia/Nemotron-Terminal-Corpus`, `nvidia/Nemotron-SFT-Science-v2`; PASS-field determination; Dec-2026 AA teacher-strength check vs Mistral 5 Nano (AA v5.1 33.3; TB 32.8 %, TB-Science 18.1 %, FrontierCode 28.2 %, FrontierPhysics 2.9 %) — no blind old-name whitelist; report → `C:\AI\nemochonk-lab\reviews_2026_12_23\teacher_dataset_audit_2026_12_23.md`; curated strong-teacher JSONL (≥2,000 traces, messages format, 0 eval contamination, max_len filter) only if justified.

## 22:37 CET — W4D-3 done (CLM packer + fast-apply opt-in); UI-Shadow ceded orphan hunks to Engine

- **W4D-3 COMPLETE (5 files uncommitted):** `nefon/tools/megaslot_clm_pack.cpp` (801 lines), `nefon/include/nemochonk_fast_apply_optin.hpp` (141), `nefon/tests/test_fast_apply_optin_cpu.cpp` (230), `settings_registry.hpp` (+3 `NEFON_FAST_APPLY_DRAFT=0`, plus a pre-existing doc fix `capped at 2`→`3` from another editor), `CMakeLists.txt` (+17: `megaslot-clm-pack` target + `test_fast_apply_optin_cpu`).
  - `megaslot-clm-pack`: NFCLM01-compatible container (64 B header + N×64 B records; tag64=seq, 56 B payload), nested `NFPCK01` manifest (paths/sizes/FNV-1a-64/offsets) + concatenated file bytes; `--out/--clm-cold/--verify/--extract/--dry-run/--self-test/--max-mib`. ASan tests: 70 MiB single-file pack 84,000,832 B / 1,312,512 records (bypasses 64 MiB Tier-1), verify 5 OK 0 FAILED, deterministic byte-identical repack, extract `diff -r` identical, real `nefon/include/` 124 files 3.4 MB byte-identical. Risk: ~12.5 % container overhead; FNV-1a-64 non-cryptographic; server sees pack records as inert CLM entries (suffix_len=0) — Stage-2 reader/detection of `NFPCK01` still open.
  - W14-1 opt-in: `FastApplyOptIn` zero-heap/no-op when disabled; lazy drafter+scheduler when `NEFON_FAST_APPLY_DRAFT` truthy; env `MEGASLOT_*` primary + `NEFON_*` legacy fallback; test `passed=59 failed=0`; existing `test_nemochonk_fast_apply_drafter` regression PASS. NOTE: accidental scratch file `C:\AI\pr-worktrees\feat-nemochonk\.w4d3_write_pack.py` left in worktree → remove before final integration commit.
- **UI-Shadow `6359054c` response on collision:** verified the 2 hunks were already visible when Shadow took over (not edited during this shift); UI retains no ownership of Engine files and will NOT edit/revert `nemochonk_http_server.*`; asks Engine to own them. → Engine decision: **keep both** (early goal-met at `passes_used==0` + `req_start_tp` deadline incl. prefill) and fix committed `test_nemochonk_cpu` expectations in an Engine-owned commit; worker `127d7a24` resumed for that (build 2 targets, stage only `http_server.{hpp,cpp}` + `test_nemochonk_cpu.cpp` [+ sprint_c if needed], push).
- UI status: P1 Studio 97/97 green live on `:4482`; P2 audits running; `:4481` untouched.

## 22:40 CET — Orphan-hunk ownership resolved: `c6093e7` committed & pushed; `nemochonk_cpu` green again

- **Commit `c6093e7`** (`a0e9547..c6093e7` on `fork`), 3 Engine files, +49/−13: `fix(persist): honor goal-met at first think-close + start deadline at request entry (Engine owns orphaned hunks)`.
  - Kept both orphan hunks: hpp continuous-branch goal-met check without `passes_used > 0 &&` (pre-cue `[VERIFIED]/[GOAL_MET]` at first think-close → `should_intercept=false`, `stop_reason="goal_met"`, not disabled); cpp `req_start_tp` + `start_clock(req_start_tp)` (deadline clock includes prefill/queueing; `td0` kept for decode_ms).
  - `test_nemochonk_cpu.cpp` PersistentContinuous block rewritten: (a) pre-cue marker → goal_met at first close; (b) no pre-cue marker → still intercepted, original flow preserved; (c) fixed-pass mode with pre-cue marker → still intercepts (unchanged). Grep audit: no other assertions depended on old semantics.
  - Tests: `test_nemochonk_cpu` **291 passed, 0 failed** (was 288/1); `test_sprint_c_ux_and_config` 380/0; `ctest -R "nemochonk_cpu|sprint_c_ux_and_config|longctx_1m|corev6_audit_dump|tombstone_journal|ghost_looper"` 6/6 PASS. Swarm build OK (reconfigure survived W4D CMake WIP).
  - Risks: early `[VERIFIED]` (even quoted from contract) now skips nudges at first close — intended; P2 cue-echo + P3 content anti-loop remain backstops. `req_start_tp` only matters once a timeout is sent (Studio sends none today). Live engine binary (18:43) still predates `a0e9547`+`c6093e7` → rebuild/restart after 23:00 CET for live effect. `no_fork_or_shell` remains pre-existing fail.

## 22:44 CET — W4D-4 complete (Tombstone HTTP bridge) — all Wave-4D except W4D-1 done

- **W4D-4 files (uncommitted):** `nefon/include/nemochonk_tombstone_http.hpp` (2165 lines, header-only: `TombstoneHttpBridge`, `TombstoneHttpConfig`, `TombstoneApplyRequest/Response`, `route_dispatch`, `handle_status`, `handle_apply`, own minimal JSON parser/writer, snapshot op-log persistence), `nefon/tests/test_tombstone_http_cpu.cpp` (1607 lines).
  - ASan/UBSan/LSan: **`SUMMARY: passed=1012 failed=0`** (stable ×4, 122 MiB RSS, `-Wall -Wextra` clean).
  - Contract: env `NEFON_TOMBSTONE_JOURNAL` (fallback `MEGASLOT_*`) unset/`0/off/false/no` → disabled (deterministic 200 JSON `enabled:false`, zero state alloc/file IO/mutex); `1/on/true/yes` → in-memory; other value → snapshot dir with load+persist. Routes `GET /api/tombstone/status` + `POST /api/tombstone/apply`; 200/400/404/405 error taxonomy; schema `nemochonk.tombstone-http/v1`; token offsets with ingest-span granularity; idempotent re-apply; dry-run; revive = append-only live hunk + erratum (original bits remain tombstoned); snapshot = JSON op-log replay (journal has no serialize API).
  - Deliberate deviations flagged for audit: revive not bit-clear; persistence op-log.
  - Integration snippets ready (settings_registry `NEFON_TOMBSTONE_JOURNAL` mk_str "0" with nullptr enums, CMake block, httplib route hook) → to be applied in Wave-4D integration commit after W4D-1 finishes.
- Remaining active: W4D-1 (Packet #9 V-centering update queued), Teacher-Dataset-Audit worker, G4/Overnight Watchdog. W4D-2/3/4 + Engine bug fixes all done/uncommitted or pushed.

## 22:46 CET — G4 Pre-Overnight Gates results + Teacher-Audit redirect (Packet #9 KILL list)

- **G4 Gate 1** `kl_decomp`: `f_reap=0.8416` (CI95 0.812–0.872), `f_quant=0.1584`, `f_reap_prompt_mean_weighted=0.8495`, n_prompts=251, authoritative=true, band `PRUNE_DOMINANT`, `door2=PRIORITY` (stable over CI). `router_hist`: verdict `DOOR2_GO` (tier `MODE_B_HOT_TIER_PREFETCH_TAU`), hot_tier 336 experts = 661.7 MiB, hit_capture_held_out=0.2031, knapsack 10 % budget → 52.4 % gain_fraction (5 %→38.4 %, 20 %→68.7 %), pruned_topk_mass=0.1162.
- **Gate 2 SpectralShift:** teacher/student gate captures not wired in repo → CPU dry-run rc=0 only. **Gate 3 C-AdamW:** first run invalid (`--heldout-jsonl` anti-leak filter dropped 1954/2000 c2a-train rows → 4/30 steps); rerunning corrected (~23:03 CET), then Stage 1 Phase B2 Living-Core (without ReasonXL-DE).
- **Packet #9 KILL as bulk-SFT:** ReasonXL-SFT (DE=Qwen3-32B-MT), `open-thoughts/AgentTrove` (weak teachers GLM-4.6/4.7, Kimi K2 ~22 AA), `nvidia/Nemotron-SFT-Science-v2` (GPT-OSS/Kimi-K2/DeepSeek-V3.2/V4-Pro, no check), `nvidia/Nemotron-Terminal-Corpus` (unknown teacher).
- **Only clean Stage 2/3 sources:** (a) `ortexvortex/Qwen4Max-Hy4Flash-Distill` strictly `teacher == "Qwen4 Max"` (1,088 passed repo tasks; 87 % weak Hy4 Flash [22.3]); fields id/repo/kind/teacher/teacher_provider/n_turns/prompt_tokens/completion_tokens/messages/tools; (b) `ai-and/termgrade-trajectories` config `trajectories_messages` (36,144 scored Pass/Fail attempts, 1,004 tasks, ≤8/task; task/model/trial/messages/reward/model_id/served_as/status/contaminated/has_trajectory/tokens/turns) → SDPO Pass/Fail pairs + Gap-Only traces; check `contaminated`. Theorem P1.12–P1.18: own passed + verified foreign traces ONLY on gaps beat bulk SFT; all stronger open teachers (Kimi K3.1 Pro 43.1, MiniMax M4 42.7, Qwen4-Max 39.2, DeepSeek V4.1 Flash 1214 37.7, Mistral 5 Flash 36.7) have worse Non-Hallucination than parent (82.4 %) → anchor factual/abstain tokens on parent.
- **Teacher-audit worker `c23bb74c` INTERRUPTED + redirected** to the 2 clean sources; curated JSONL (≥2,000 clean strong-teacher traces, messages format, max-len, 0 eval contamination) → `C:\AI\nemochonk-lab\reviews_2026_12_23\curated_strong_teacher_sft.jsonl` + focused report.

## 22:53 CET — W4D-1 complete (Packet #9 V-centering applied) → Wave-4D integration worker started

- **W4D-1 files (uncommitted):** `nefon/include/nemochonk_qklt_kv.hpp`, `nefon/tests/test_qklt_kv_cpu.cpp` — **`SUMMARY: passed=87039 failed=0`** under ASan/UBSan (-O1 30.4 s) and clean -O2 (7.5 s).
  - **Packet #9 V-centering:** `QkltKVConfig::center_values=true`; per-256K-chunk mean stored on FP16 grid (512 B @ d=256), `V_c = V − mu` before WHT-V2, encode/decode exact inverses on stored grid; serialization v2 (flags bit 3 + mean bytes; v1 rejected, truncation/garbage rejected); `+0.00195 B/tok` amortized (`138.3 → 138` rounding floor unchanged).
  - **Measured V-centered WHT-V2:** common-mode V rel RMSE `0.3854 → 0.2197` (1.75×), attention-output error `0.0521 → 0.0271` (≈2×, matches 11.7→4.6 % claim); OOD code-V rawRMSE `0.373 → 0.123` (3.0×), outErr `0.087 → 0.014` (6.4×), WHT-vs-prose-QKLT output-error margin 53×; zero-mean Gaussian V unchanged.
  - **Budget clarification:** `qklt_kv_payload_bytes_per_token` = `138·L` (no L2); `qklt_kv_with_l2_bytes_per_token` = `202·L` = `138+64` → `13,555,990,528 B` = **12.625 GiB @ 8M×8**; parameterized helpers default `include_l2=false`; `qklt_kv_value_mean_bytes_per_chunk` = 512 B. Prior results hold (QKLT-K32 0.027–0.052 vs WHT-K1 1.32–1.51; sketch 585.2 MiB ≤ 600; cert ratio 1.000000000000).
- **Wave-4D integration worker** (`f4c6a1a9-280b-41cf-9707-a3bf4e0d77a2`, mistral max): apply `NEFON_TOMBSTONE_JOURNAL` registry line + CMake tests (`test_qklt_kv_cpu`, `test_gdp_vgpr_fold_cpu`, `test_tombstone_http_cpu`) + try adding `nemochonk_gdp_vgpr_fold.cu` to HIP build, delete `.w4d3_write_pack.py`, build all new targets + CLI self-test, CPU-safe ctest (expect 61 total: 60 pass, `no_fork_or_shell` pre-existing fail), commit & push Wave-4D (12 files, no UI/docs).

## 23:00 CET — Wave-4D COMMITTED & PUSHED: `7b16e47`

- **Commit `7b16e47`** (`c6093e7..7b16e47` on `fork/feat/nemochonk-engine`), 12 files, +9934/−1:
  `feat(wave4d): QKLT-K32+WHT-V2+R-QKLT, K3 GDP-fold HIP, megaslot-clm-pack, W14-1 opt-in & tombstone HTTP bridge (60/61 CPU; no_fork_or_shell pre-existing)`
- Files: `nemochonk_qklt_kv.hpp`, `test_qklt_kv_cpu.cpp`, `nemochonk_gdp_vgpr_fold.cuh`, `nemochonk_gdp_vgpr_fold.cu`, `test_gdp_vgpr_fold_cpu.cpp`, `megaslot_clm_pack.cpp` (tools), `nemochonk_fast_apply_optin.hpp`, `test_fast_apply_optin_cpu.cpp`, `nemochonk_tombstone_http.hpp`, `test_tombstone_http_cpu.cpp`, `settings_registry.hpp` (+`NEFON_FAST_APPLY_DRAFT=0`, `NEFON_TOMBSTONE_JOURNAL=0`, doc fix capped 2→3), `CMakeLists.txt` (5 targets/tests + `csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu` added to `NEFON_GPU_SOURCES`; compiled cleanly as HIP gfx1100 into `libnefon_core.a`).
  - Build: `BUILD_EXIT=0` for `megaslot-serve`, `megaslot-clm-pack`, `test_fast_apply_optin_cpu`, `test_qklt_kv_cpu`, `test_gdp_vgpr_fold_cpu`, `test_tombstone_http_cpu`, `test_nemochonk_fast_apply_drafter`.
  - Direct tests: fast_apply_optin `59/0`; qklt_kv `87039/0`; gdp_vgpr_fold `23/0`; tombstone_http `1012/0`; fast_apply_drafter `ALL TESTS PASSED`; CLI `--self-test` → OK (5 files byte-identical; verify lossless 19,190 records, model_hash `90577fe7592a76d1`), `--help` rc=0.
  - Full CPU-safe ctest: **`98% tests passed, 1 tests failed out of 61`** (60 passed; sole fail `no_fork_or_shell` pre-existing `main_serve.cpp:93 fork()`).
  - Warnings left as-is (reported): `megaslot_clm_pack.cpp:325 -Wclass-memaccess` (memset on ClmRecord w/ default initializers) + others noted in worker report; no errors.
  - Scratch `.w4d3_write_pack.py` confirmed absent. `docs/engine_overnight_log_2026_12_23.md` intentionally untracked.
- UI WIP (`studio/*`, `web_ui.hpp`, UI tests/wiki) untouched in working tree.
- **Next:** 23:05 CET Opus 5.6 High Audit Window #1 (heartbeat `cv6-opus-audit-2305`).

## 23:05 CET — Opus 5.6 High Audit Window #1 spawned

- Heartbeat `cv6-opus-audit-2305` fired on time (run `eb7be784`).
- **Auditor agent `63e4cbcc-e7f9-4da0-9ca8-c3bb3e16cb9a`** (`claude/claude-opus-5-6`, `modeId:"plan"`, `thinkingOptionId:"high"`, read-only) auditing:
  - Wave-4B `36249f0..9b5a770` + W4-B3 v2 `1551b52` (mc_dsa_stein, lazy_kv_ring, ghost_looper_gate Ville session-only + RunningProductClamp);
  - Wave-4C `9b5a770..1484f3a` (1M idx-host wiring, per-head alpha, audit dump + eval script, size_t promotions + d_head_alpha, tombstone journal, prefix capture guard, mslot fingerprint, HTTP payload limit);
  - Persist fixes `a0e9547` + `c6093e7` (P1 budget-notice/tool_choice-none, P2 cue-echo hard-stop, P3 content anti-loop, early goal-met, req_start_tp deadline).
  - Wave-4D `7b16e47` explicitly out of scope (Window #2 at 04:05).
- Requested deliverable: per-scope `APPROVE/REJECT FOR GPU GATE` + P0/P1/P2 findings with file:line + suggested fixes + test gaps. On result: fix P0/P1/P2 via mistral workers, rebuild swarm, CPU+ASan tests, diff back to Opus for approval, commit/push.

## 23:10 CET — G4 Teacher-Dataset-Audit done (worker `c23bb74c`); curated JSONL delivered

- **KILLED datasets (brief):** `open-thoughts/AgentTrove` (55,281 rows; `result` only encodes infra errors e.g. AgentTimeoutError 5,813; `judgment`/`verifier_output` 100 % null → no PASS label; teachers GPT-5.1-Nano/GLM-4.6/4.7/Kimi-K2 mostly ≤ baseline); `nvidia/Nemotron-SFT-Science-v2` (no verification fields; teachers V3.2 ≈25 AA, V4-Pro TB 14.1 %; CC BY-SA 4.0); `nvidia/Nemotron-Terminal-Corpus` (no pass column; teacher V3.2 weak).
- **(a) `ortexvortex/Qwen4Max-Hy4Flash-Distill`** — full scan 8,529 rows: **Hy4 Flash 7,441 / Qwen4 Max 1,088** exact; PASS by construction (repo test suite); 0 content dups, 1,029 dup ids; Qwen4 Max traces long (p50 95K chars). AA 2026-12-23: **Qwen4 Max 39.0 overall / TB 47.5 % → STRONG (C-3)**; Hy4 Flash 22.0 excluded.
- **(b) `ai-and/termgrade-trajectories`/`trajectories_messages`** — full scan 36,144 rows = 1,004 tasks × 36 attempts: **21,910 passes (60.6 %)**; scored 36,033 / timeout 111; **contaminated=False all rows**; has_trajectory 36,143/1. Per-model passes: **Kimi-K3 5,438/8,032 (67.7 %)**, Qwen3.6-27B 5,076, gemma-4-31B-it 4,005, gemma-4-31B-it-reasoning 4,638, GLM-5.2-FP8 1,377, DeepSeek-V4-Pro 1,376. Gaps: **11 zero-pass tasks, 867 mixed pass/fail (SDPO pairs), 126 all-pass**. AA: **Kimi-K3 STRONG** (K3.1 Pro 43.0/TB 68.2 % or K3.2 Flash 43.0/TB 57.1 %, TB-Sci 33.3–34.3 %); Qwen3.6-27B, GLM-5.2-FP8, gemma-4-31B-it unverified → excluded; DeepSeek-V4-Pro weak (TB 14.1 %).
- **Curated subset ≥2,000 MET** (strong teacher + verified PASS + contaminated=False + eval-keyword excl. [139 QD + 168 TG removed] + exact-content SHA256 dedup + max_len + deterministic shuffle seed 42; pools QD 949, TG 5,270):
  - `C:\AI\nemochonk-lab\reviews_2026_12_23\curated_strong_teacher_sft.jsonl` (**primary: 2,650 traces @≤32K chars**: QD 22 + TG 2,628), validated 0 malformed lines.
  - `curated_strong_teacher_sft_cap64k.jsonl` (**4,937 @≤64K**: QD 207 + TG 4,730); per-source files `curated_qd_qwen4max_cap{32k,64k}.jsonl`, `curated_tg_kimik3_cap{32k,64k}.jsonl`; `curated_manifest.json` (filters, counts, cap-survival, sha256).
  - Report: `C:\AI\nemochonk-lab\reviews_2026_12_23\teacher_dataset_audit_2026_12_23.md`. Note: exact-content-hash dedup only (distinct trials/task retained; per-task capping downstream from WSL `~/audit/pool/`).
- Forwarded to Watchdog `473eae35`.

## 23:12 CET — Opus 5.6 High Audit Window #1 VERDICT + 3 fix workers dispatched

**Verdicts (agent `63e4cbcc`, read-only, `Wave-4D 7b16e47` explicitly not audited):**
- **Scope 1 — Wave-4B + W4-B3 v2: APPROVE FOR GPU GATE** (no P0/P1; high confidence). P2 only.
- **Scope 2 — Wave-4C: REJECT FOR GPU GATE** — 1 P0 opt-in + 3 P1 (2.1 default-path + 2.2 P0 if alpha set + 2.3/2.4 opt-in dump).
- **Scope 3 — Persist fixes `a0e9547`+`c6093e7`: REJECT FOR GPU GATE** — 1 P1 default-on (content anti-loop cuts valid output) + P2.
- Shortest path: fix 2.1 + 3.1 (both default paths); 2.2–2.4 required if gate uses alpha/dump.

**Findings:**
- **2.1 P1 (default):** prefix ring capture stops when ring full — `engine.cu:12355-12364` `room = max_ram_blocks - ring.size()` counts all sessions → `room==0` never reaches LRU eviction; truncate ON when disk spill off (default). Fix: cut by chain position (`b >= max_ram_blocks` removed), LRU evicts foreign blocks; pure helper in `nemochonk_1m_safety.hpp:383`.
- **2.2 P0 (when `NEFON_DSA_PER_HEAD_ALPHA` set):** alpha missing from graph keys `engine.cu:8424, 8647, 8885` → graph captured `<262144` reused `>262144` without alpha & vice versa. Fix: OR `(has_per_head_alpha_ && past_len + M > 262144) ? (1<<21) : 0` into all 3 keys (M=1 keys use M=1); pure helper + tests.
- **2.3 P1 (opt-in):** audit dump hooks sync/copy inside graph capture → force `use_m1_graphs_`, `use_verify_graphs_`, `use_mtp_graphs_` false when `audit_dumper_.enabled()`.
- **2.4 P1 (opt-in):** dumped indexer keys raw before LayerNorm (`engine.cu:7199-7208`) → apply `idx_k_norm_w/b` + `dsa_norm_eps` before `record_dsa_keys`.
- **Wave-4C P2:** Gate1 evaluator scale k by sampling ratio; Gate5 "0 heads" on NO_DATA; tombstone erratum names only edited lines vs full tombstoned span; zero-change cert `min(top_k, live_count)`; RevIdx fails open (need coverage/truncated flag); dumper `init_from_env` default geometry instead of `cfg_` + silent fail; alpha upload async from pageable short-lived vector → sync copy.
- **3.1 P1 (default on in persist):** content anti-loop stops valid outputs (zero matrix 24 rows, 12 identical JSON rows, 40 JSON w/ unique ids, Markdown table, 20 similar test functions; can cut inside tool call). Fix: stop only when repeats cover ≥75 % of 1024-token window on two consecutive checks, OR repeated n-gram is cue/notice text (4 repeats suffice); never cut inside tool call. Threshold needs real-tokenizer tuning; post-fix audit checks 2.1/3.1 again.
- **Persist P2:** `+budget_notice` suffix breaks Studio exact `deadline_exceeded` check → separate JSON field; budget-notice scan must stop at last user message; `[VERIFIED]` only as last token/own line + test cue echo BEFORE goal_met (full cue echo currently misclassified goal_met; "Not yet [VERIFIED]" false positive); document request-entry deadline behavior (long cold prefill may consume budget).
- **Wave-4B P2:** Ville `decay_on_regime_boundary` use `min(E,E^λ)` (E^λ raises E<1 → FPR 10–26 % vs 5 %); `reset_epoch` spends new 5 %; `update()/update_log_lr()` public + `SpecGateRollbackBuffer::apply_step` calls `update(lr_t)` (streaming bypass) → private or pass `VilleObservationSource`; RunningProductClamp invalid `m_cur` resets to 1.0 → treat as exhausted (`max_total`), second saturated pass starves (document reset per forward pass), negative deltas clamped to 0 at cap, non-hard ±3 % not in `M_cur`; Lazy KV ring `write_row`/`commit_rows` gaps count as committed → gather must reject unwritten gaps.
- Positive checks confirmed: `M_cur` never >1.25 over 200k random sequences; 4 saturated hard blocks = 1.24825; self/unknown Ville source strict no-op; kernel alpha offsets match across FP8/K4V2/WMMA/general; mslot alpha toggle safe; CV6DUMP1 layout matches Python reader; echo-window bounds correct/no alloc; content tokens counted once; `req_start_tp` includes queue; Studio tool-disabled final round gets no-tool cue.

**Fix workers dispatched (all mistral-5-0-flash max, no commit/no swarm build; integration build after):**
- **Audit1-A** `2ddb1bec-8f9a-497b-bda5-948364d88fdc`: Wave-4C engine fixes (A1–A5) in `nemochonk_1m_safety.hpp`, `nemochonk_engine.cu`, `test_longctx_1m_cpu.cpp`.
- **Audit1-B** `43785e36-d8b2-4dc1-8dd6-fb44ca3da907`: Persist HTTP fixes (B1–B5) in `nemochonk_http_server.{hpp,cpp}`, `test_sprint_c_ux_and_config.cpp` (+`test_nemochonk_cpu.cpp` if needed).
- **Audit1-C** `73e679fb-229a-498d-825c-bc2a9c11da33`: Wave-4B/tombstone/evaluator P2 fixes (C1–C6) in ghost_looper_gate, lazy_kv_ring, tombstone_journal, their tests, `scripts/eval_core_v6_dump.py`.
- Next: integration build (swarm) + CPU-safe ctest + commit/push, then diff/commit hash back to Opus (`63e4cbcc`) for re-verdict `APPROVE FOR GPU GATE` (re-check 2.1/3.1 + fixes). Opus agent errored on plan-mode exit after delivering verdict; resume via `send_agent_prompt` with commit hash after fixes.

## 23:30 CET — All 3 Audit1 fix workers done; integration worker running

- **Audit1-A (Wave-4C) done (uncommitted):** `test_longctx_1m_cpu` **`passed=466 failed=0`** ASan (+56 checks). Helpers in `nemochonk_1m_safety.hpp`: `dsa_alpha_regime_bit` (`1<<21`, bit 21 verified free in all 3 keys), `prefix_capture_block_within_cap`, `select_prefix_capture_blocks`, `apply_layernorm_f32_host`. `engine.cu`: A1 chain-position cut (`0<=b<max_ram_blocks`) in `save_prefix_boundaries:12425-12445`; A2 regime bit in keys `m1_regime:8485`, `v_regime:8713`, `dsa_regime:8952` (matching `run_mixer:7142-7145`); A3 forced graphs off + use-site `&& !audit_dumper_.enabled()` (`5516-5527`, `8392`, `10413`); A4 LayerNorm (`idx_k_norm_w/b`, `dsa_norm_eps`, exact FP32 order) before `record_dsa_keys` (`7241-7269`); A5 sync `cudaMemcpy` alpha upload (`3957-3961`) + `CoreV6AuditConfig` built from `cfg_` + warning on real-path init failure (`3968-4001`).
- **Audit1-B (Persist HTTP) done (uncommitted):** `PersistentContentLoopGuard` (`hpp:1996-2195`): every 64 content tokens after 1024 warm-up — tool-call latch (`[TOOL_CALLS]`, `[ARGS]`, `<invoke`, `<tool_call`, `<function=`, `</parameter>` …) → never stop; cue/notice fragment ≥4× → stop; 1024-token window 24-gram union coverage ≥750‰ on 2 consecutive checks → stop; zero-alloc fixed 2048-slot table. `has_persistent_goal_met_marker` rewritten (right-trim ws/punctuation, must END with `[VERIFIED]`/`[GOAL_MET]`, 2-word negation guard; full cue echo → `cue_echo` because cue-echo check now unconditional & before goal-met). Budget-notice scan stops at first `role=="user"` going backwards (last 2 tool msgs after it). `persistent_budget_notice` bool on `NemoChonkGenResult` + emitted as separate JSON field in both timings objects; `persistent_stop_reason` untouched (no `+budget_notice` suffix). Deadline doc at `start_clock(req_start_tp)`. Tests: `[14/14]` updated + new `[15/15]`; extracted harness 106/106 + 83/83 ASan checks; `test_nemochonk_cpu.cpp` unchanged (all cases still valid).
- **Audit1-C (Wave-4B/tombstone/eval P2) done (uncommitted):** `test_ghost_looper_gate_cpu` **`passed=347987 failed=0`**, `test_lazy_kv_ring_cpu` **`passed=24788 failed=0`**, `test_tombstone_journal_cpu` **`passed=50485 failed=0`**, `test_tombstone_http_cpu` **`passed=1012 failed=0`** (regression compile vs header change), ASan/UBSan clean.
  - C1 Ville `decay_on_regime_boundary` = `min(E, E^λ)` (never raises E even 1 ULP; E≥1 unchanged; E<1/E==0 no-op); `reset_epoch` doc fresh 5 % per epoch; sims 50×5 FPR 0.0168 (pre-fix 0.0948), 200×2 0.0070 (pre-fix 0.2030).
  - C2 `update()/update_log_lr()` private; `observe_external` only public E route; `SpecGateRollbackBuffer::apply_step` + wrappers got `VilleObservationSource source = kUserText` → `observe_external(log(lr_t), source)`; direct-update tests converted.
  - C3 RunningProductClamp: invalid `m_cur` → exhausted (`max_total`), `reset_running_product_clamp_for_new_forward_pass`, negative delta allowed at cap, `nonhard_compound_gain` helper; + tests (randomized/negative/reset).
  - C4 Lazy KV ring gap validation (`write_row`/`commit_rows` no longer validate unwritten gap rows); C5 tombstone erratum names whole superseded span, zero-change cert exposes effective `min(top_k,live_count)`, RevIdx `coverage_ok`/`truncated` flags; C6 evaluator Gate1 k scaled by sampling ratio (r=0.25→effective_k 512, r=1.0→2048), Gate5 NO_DATA honest (`NO_DATA` / UNKNOWN, no "0 heads below").
- **Integration worker `a939be16-23c4-4438-9243-fd15191cc63a`** running: swarm build (`megaslot-serve` + 8 test targets), direct tests, evaluator smoke, CPU-safe ctest (expect 61: 60 pass, `no_fork_or_shell` pre-existing), commit only Engine files, push; then resume Opus `63e4cbcc` for re-audit/approval.

## 23:35 CET — Audit1 fixes COMMITTED & PUSHED: `364b941`; Opus re-audit requested

- **Commit `364b941`** (`7b16e47..364b941` on `fork/feat/nemochonk-engine`), 13 Engine files, +2456/−212:
  `fix(audit1): resolve Opus 5.6 Window #1 P0/P1/P2 findings (Wave-4B/4C + persist)`
- Swarm build (`megaslot-serve` + 8 test targets): **BUILD_RC=0**, no compile fixes needed; no CMake reconfigure race.
- Direct tests: longctx `466/0`; ghost `347987/0`; lazy_kv `24788/0`; tombstone_journal `50485/0`; sprint_c `430/0` (`[14/14]`+`[15/15]`); nemochonk_cpu `291/0`; tombstone_http `1012/0`; mc_dsa_stein `276/0`.
- Evaluator smoke rc=0: G1 `PASS_TIE_AWARE_REQUIRED` (25 % max plateau), G2 `GO_ALL_LAYERS_K32_V2` (8 GO/0 fallback/0 No-Go), G3 `GO_X16_UNDER_600MIB` (416.6 MiB), G4 `READY_FOR_1M_2M_NIAH_GATE` (64/128 sharp heads), G5 `FLAG_SLOW_HEADS_DETECTED_CHECK_SELECTIVE_BETA_CDER` (1/768, min β̄ 4.2e-05), G6 `CONFIRMED_COLD_TRELLIS_DOMINANT` (U=153.2, 88.6 % cold).
- CPU-safe ctest: `98% tests passed, 1 tests failed out of 61` (58.25 s) — only pre-existing `no_fork_or_shell` (`main_serve.cpp:93 fork()`).
- Staged list verified = 13 Engine files; UI WIP untouched; `test_nemochonk_cpu.cpp` unchanged.
- **Opus `63e4cbcc` prompted for read-only re-audit** of `364b941` (confirm 2.1 & 3.1 gate blockers resolved + no regressions + Wave-4B P2; Wave-4D stays for Window #2 04:05).

## 23:55 CET — Opus Re-Audit `364b941`: Wave-4C + Persist **APPROVE FOR GPU GATE** (remaining P2s being closed)

**Re-audit verdicts:** Scope 2 Wave-4C **APPROVE FOR GPU GATE** (no P0/P1 left, high); Scope 3 Persistent **APPROVE FOR GPU GATE** (no P0/P1 left; high for gate, medium for loop guard); Scope 1 Wave-4B **APPROVE stands**. Both gate blockers 2.1 + 3.1 resolved (confirmed at `engine.cu:12435/12531`, graph keys `:8491/:8719/:8958`, LayerNorm matches FP8/I4 formula; marker/notice/interaction positive). **Do not call echo-loop fully closed yet** due to 3.1a detection gap (P2, can't corrupt results).
**Remaining P2s (Audit1b workers dispatched):**
- **2.1a:** pinned blocks not subtracted from cap (`engine.cu:12435`, introduced by 364b941) → new chain longer than cap−pinned evicts own block 0; fix effective cap = max_ram_blocks − foreign pinned blocks.
- **2.1b:** new chains lose root first (`:12531-12546`, pre-existing) → restamp with existing `stamp_chain_root_last` after last batch.
- **Test gap:** add small LRU model covering eviction order + pins in `test_longctx_1m_cpu.cpp`.
- **3.1a:** guard uses max single-n-gram coverage (~24/P) not union; periods 33/60/100/256 never stop. Fix: real union coverage over 1024-token window, stop only ≥990‰ sustained ~32 checks (2048 tokens).
- **3.1b:** cue/notice tail only 2048 B → real 265 B Studio notice fits exactly 4 repeats; extra 120-char sentence drops to 3 → never stops. Fix: separate ≥8 KiB tail.
- **3.1c:** large constant output still cut (60×8 zero matrix, 32×32/40×40 identity matrices, 80 identical short JSON rows) → add lexical-density/structural guard for non-cue coverage prong; calibrate against all listed samples.
- **3.4b marker:** strip trailing `* _ \` " ' )` too; remove `?` from strip list (`Is this [VERIFIED]?` must not count); negation check stops at sentence boundaries (`. ! ? ; :`) so `No open issues yet. [VERIFIED]` accepted.
- **1.x Ville:** remove default `source = kUserText` from `SpecGateRollbackBuffer::apply_step/step_committed/step_spec` (+wrappers) → explicit source required.
- **Window-2 note:** `nemochonk_tombstone_http.hpp:1258` must consume new `coverage_ok`/`truncated` flags from RevIdx (fail-safe).
- Nit: `observe_piece` allocates per token (only coverage table alloc-free).
**Audit1b workers (uncommitted; integration after):**
- **Audit1b-A** `42179fe2-21ca-473f-b72f-dd2857cde0a9` (2.1a/2.1b/LRU test) → `nemochonk_engine.cu`, `nemochonk_1m_safety.hpp`, `test_longctx_1m_cpu.cpp`.
- **Audit1b-B** `e5d3aefc-8967-414c-823d-2f1141afefb6` (3.1a–c, 3.4b, Ville default, bridge flags) → `http_server.{hpp,cpp}`, `test_sprint_c_ux_and_config.cpp`, `ghost_looper_gate.hpp`, `test_ghost_looper_gate_cpu.cpp`, `tombstone_http.hpp`, `test_tombstone_http_cpu.cpp`.
- **GPU gate must still show:** (1) alpha unset 0-ULP vs pre-Wave-4C baseline; (2) alpha set short→>262144 matches `NEFON_NEMOCHONK_NO_HIP_GRAPH=1`; (3) dump enabled decode finishes w/o capture error; (4) small KV budget + full ring → new chat gets prefix hit on 2nd request.

## 00:05 CET (24.12.) — HF-DROP #1: Phase B2 Living-Core Verified uploaded; download/verify worker started

- Watchdog `473eae35`: Stage 1 done & uploaded **2026-12-23 22:55:54 UTC (23:55 CET)** to `hdbenni/nemochonk-core-v6-session1` → `companions/phase_b/b2_living_core_verified/`.
  - Contents: `adapter_ema/` (EMA adapter, 255 updates, `adapter_model.safetensors` + `swift_lora_config.json`), `adapter_model.safetensors`, `adapter_oplora_raw/`, `adapter_ema_oplora_raw/`, `exl3_gains_delta.safetensors` (+ `.json`), `train_metrics.json`, `eval_val_holdout.json`, `B2_SUMMARY.json`, `b2_status.json` (no data/, no README overwrite).
  - What: Phase B2 "Living-Core Verified" Slot-1 cassette (r=64, α=32, SSL arena slot1 stride 3, base=Slot0 folded, exl3 4-scale gains limit 0.20/l2 1e-4/lr 1e-3/op-diag 16/gain-log-mean-zero, lr 2e-5 wsd, bs 6 ga 2, cautious-adamw min-mask-mean 1e-3, loraplus 4.0, seed 42). Data: b1_train 2500 + b2_persist_self_verify_sft 400 + phase_d_unknown_entity_sft 400 (**no ReasonXL**), leak_dropped=331, 2968/3300 encoded, 255 steps in 52.9 min (avg_loss 0.7135, first 1.5364 → last 0.5762, 1,137,824 active tokens). Held-out eval (b1_val + persist_val, 160 rows): heldout_loss **0.491648**, ppl **1.635** (`eval_phase2_arm_fair`, fair protocol).
  - Target: Slot-1 adapter alongside Slot-0 OPSDC (do NOT merge into base); serving/verify on CPU like `b1_super_living_core`.
- **Worker spawned** (HF Drop #1): download all files to `companion/slot1_b2_living_core_verified/` (never overwrite existing), CPU safetensors integrity (0 NaN/Inf, counts, dtypes, max_abs), JSON claims verification (r/alpha/gains/eval), sha256 report → `C:\AI\scratch\b2_living_core_verified_cpu_verify.{md,json}`, prepare `scratch\launch_live_b2_living_core_verified.ps1` (NOT executed).
- **Next:** Stage 2 **Phase C-3 Terminal & Coding Specialist** (Slot 2, r=64, UNMERGED; 2650 curated strong-teacher traces [Kimi-K3 + Qwen4 Max] + 2650 c1_software replay + 400 persist + 400 unknown_entity = 6100 rows, 525 steps) started 23:00:34 UTC → ETA **~02:00–02:30 CET** HF drop at `companions/phase_c/c3_terminal_code_specialist/`.

## 00:15 CET — HF-Drop #1 DOWNLOADED & CPU-VERIFIED (B2 Living-Core Verified)

- **13 files → `/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/companion/slot1_b2_living_core_verified/`** (new dir, 846 MB, remote layout preserved; existing companions/slot0/1/2 + `mtp_v6_256_v3_exl3_3b.safetensors` untouched; LFS sha256 MATCH on all 5 safetensors; `B2_SUMMARY.json` does not exist).
- **Safetensors:** all 5 consistent, **0 NaN/Inf**; adapters 304 tensors (152 modules × lora_A/B, r=64), 58,064,896 params; root+EMA BF16 max_abs 0.062012; oplora_raw F32 max_abs 0.039031/0.038922; gains 112 tensors F16, 94,707,712 params, max_abs 0.102783, 0 limit violations vs `exl3_gains_delta.json`.
- **Configs:** r=64, alpha=32, ssl_arena slot1 stride 3, baked=true, runtime bfloat16, adapter_name `b2_living_core_verified`; gains scales=4, limit 0.20, l2 1e-4, lr 1e-3, op-diag topk 16, log-mean-zero true, seed 42.
- **Metrics verified:** 255 steps/ema_updates, avg_loss 0.713467 (first 1.536424 → last 0.576150), 1,137,824 tokens, heldout_loss 0.491648, ppl 1.635, 2968 trajectories, params match 58,064,896. **Discrepancies:** elapsed_min actual 51.69 vs claimed 52.9; eval schema `phase2_arm_fair_eval_v1` (arm_type swift_lora) vs literal `eval_phase2_arm_fair`; `op_diag_mode:"disabled"` despite topk=16; max_steps=284 configured, 255 ran; root adapter ≠ adapter_ema (EMA is deployable per b1 precedent). Data-mix/leak_dropped/rows-160 not in downloaded files (in skipped ckpt/log files; arithmetic consistent 3300−2968=331+1).
- **Skipped remote files:** 10× `ckpt-25..ckpt-250` (~2.32 GB), `metrics.jsonl`, `b2_runner.log`, stale `b2_runner.pid`.
- **Artifacts:** `C:\AI\scratch\b2_living_core_verified_cpu_verify.{md,json}`; launcher created (not executed, parse-checked): `C:\Users\benni\.gemini\antigravity-cli\brain\af7bd41c-1922-4cb0-b176-ea8f16a9d4e2\scratch\launch_live_b2_living_core_verified.ps1` — port 4483 (non-live), `--lora-slot1 .../slot1_b2_living_core_verified/adapter_ema:1.0` + `--opdiag-slot1 .../exl3_gains_delta.safetensors:1.0`, warning not to run alongside live.
- Forwarded to Watchdog `473eae35`.

## 00:25 CET — Audit1b A+B done; integration running

- **Audit1b-B done (uncommitted):** `test_ghost_looper_gate_cpu` 347,987/0 (identical baseline); `test_tombstone_http_cpu` **1070/0** (+58); sprint_c extraction harness 135/0 (`[14/14]`+`[15/15]`+`[16/16]`); `.cpp` edits comment-only.
  - **3.1 loop guard:** true **union coverage** (two-pass 24-gram hash table; all occurrence spans of 24-grams occurring ≥4×; ~1000‰ for pure period-P loops P≤256, collapses >256); stop needs **coverage ≥990‰ AND lexical ≥300‰ (`alpha_ring`) sustained 32 checks (~2048 tokens)**; **8192-byte internal cue/notice tail** (fragment ≥4×); tool-call latch/warm-up/env/non-persist unchanged. Samples: P=33/60/100/256 NL loops stop @3008; 60×8/120×8 zero matrix, 32×32/40×40 identity, 80/240 identical JSON rows, 24-row zero matrix, 12 identical JSON rows → NOT stopped (lexical gate); unique-name table/unique-id JSON/boilerplate → NOT stopped (coverage gate); full 261-B Studio notice + extra sentence (744-B cycle) → stops at first warm check (2048-tail sees 3 repeats, 8192-tail sees 11).
  - **3.4b marker:** trailing strip `. ! , ; : * _ \` " ' )` (no `?`), markdown wrappers recognized, negation stops at sentence boundaries.
  - **Ville default:** `apply_step`/`step_committed`/`step_spec` (+wrappers) now require explicit `VilleObservationSource` (no default).
  - **Tombstone HTTP bridge:** handles `coverage_ok`/`truncated` flags (fail-safe, tests added).
- **Audit1b-A done (uncommitted):** `test_longctx_1m_cpu` **511/0** (+45): `count_pinned_foreign_prefix_blocks` + `prefix_capture_guard_with_pinned_foreign` (effective cap = max_ram_blocks − pinned foreign; own chain via `resident_.matches` not double-counted); `stamp_chain_root_last` restamp after last batch (root newest in KV+state ring); inline LRU model reproduces pre-fix bugs & validates fixes incl. disk-spill path.
- **Integration worker `3ad88a6f-dd85-4587-ad49-e5c8a278a58a`** running: build `megaslot-serve` + 6 test targets, direct tests, CPU-safe ctest (expect 60/61 w/ only `no_fork_or_shell`), commit 10 Engine files, push. Then Window #2 (04:05) audits Wave-4D + Audit1b.

## 00:35 CET — Audit1b COMMITTED & PUSHED: `ce21ae2`

- **Commit `ce21ae2`** (`364b941..ce21ae2` on `fork/feat/nemochonk-engine`), 10 Engine files, +1342/−239:
  `fix(audit1b): union-coverage loop guard, prefix pin-cap/root restamp, marker/Ville/bridge P2s`
- Swarm build (`megaslot-serve` + 6 test targets): exit 0 first pass, zero compile fixes; live build dir/GPU binaries/`:4481`/`:4482`/models untouched.
- Direct tests all rc=0: longctx `511/0`; sprint_c `482/0` (`[16/16]`); ghost `347987/0`; tombstone_http `1070/0`; nemochonk_cpu `291/0`; tombstone_journal `50485/0`.
- CPU-safe ctest: **`98% tests passed, 1 tests failed out of 61`** (56.67 s) — sole failure pre-existing `no_fork_or_shell` (`main_serve.cpp:93 fork()`).
- Staged list verified = exactly the 10 Engine paths; UI WIP untouched.
- Full pushed range overnight: `04b5ff2 → 1484f3a → 1551b52 → a0e9547 → c6093e7 → 7b16e47 → 364b941 → ce21ae2`.
- Next: 04:05 CET Opus 5.6 High Audit Window #2 (heartbeat `cv6-opus-audit-0405`) — Wave-4D `7b16e47` + Audit1b `ce21ae2` re-check + `nemochonk_tombstone_http.hpp` flags; then docs sync (README + Engine wiki sections) + 08:25 wake-up for `Engine` `db509c56`. Awaiting C-3 HF drop (~02:00–02:30 CET) from Watchdog.

## 02:05 CET — HF-DROP #2: Phase C-3 Terminal & Coding Specialist (Slot 2, unmerged) uploaded; worker dispatched

- Watchdog `473eae35`: Stage 2 done & uploaded ~01:02 UTC (02:02 CET) → `hdbenni/nemochonk-core-v6-session1` `companions/phase_c/c3_terminal_code_specialist/`.
  - Contents (lean upload, no ckpt-*/data/README): `adapter_ema/adapter_model.safetensors` (116.2 MB) + config, root `adapter_model.safetensors`, `adapter_oplora_raw/` (232.3 MB), `adapter_ema_oplora_raw/` (232.3 MB), `exl3_gains_delta.safetensors` (189.4 MB) + `.json`, `train_metrics.json`, `metrics.jsonl`, `swift_lora_config.json`, `eval_val_slot2.json`, `eval_val_b1_val.json`, `eval_val_persist_val.json`, `C3_SUMMARY.json`.
  - Training: **316 steps (1 epoch)**, 3784/6100 traj encoded, leak_dropped=0, overlong_dropped=2316 (`truncate_turns`), bs 4 ga 3, r=64 **α=24**, SSL-Arena **slot2 stride 3**, base Slot0 folded, exl3 4-scale gains (limit 0.20/l2 1e-4/lr 1e-3/op-diag 16/gain-log-mean-zero), cautious-adamw min-mask-mean 1e-3, loraplus 4.0, lr 2e-5 wsd, max-len 2048, seed 42; 97.7 min, avg_loss 0.5947 (first 1.9808 → last 0.4110), 1,615,157 active tokens.
  - Data mix: 2650 curated strong-teacher verified-pass traces (**Kimi-K3 2628 + Qwen4-Max 22** = our `curated_strong_teacher_sft.jsonl`) + 2650 c1_software_train_v1 replay + 400 b2_persist_self_verify_sft + 400 unknown_entity_sft.
  - Held-out evals (fair): slot2_software_val_v2 loss 1.052791 / ppl 2.866; b1_val 0.501639 / 1.651; persist_val 0.088229 / 1.092 (slot2-val high because Specialist on other traces; cross-domain b1_val ~ B2 level).
  - **C-4 Science will NOT be trained** (no clean verified strong-teacher science source after Packet #9/audit) → CU conserved for morning. G4 stays on for morning; GPU idle now.
- **Worker spawned:** download all → `companion/slot2_c3_terminal_code_specialist/` (new dir, never overwrite), sha256 vs HF LFS, safetensors 0 NaN/Inf + params + gains cross-check, config/metrics/eval verification, reports `C:\AI\scratch\c3_terminal_code_specialist_cpu_verify.{md,json}`, launcher `scratch\launch_live_c3_terminal_code_specialist.ps1` (non-live port ~4484, Slot 2 EMA + opdiag gains, Slot 0 base, not merged; NOT executed).

## 02:15 CET — HF-Drop #2 DOWNLOADED & CPU-VERIFIED (C-3 Terminal & Coding Specialist)

- **19 files → `.../companion/slot2_c3_terminal_code_specialist/`** (new dir, remote layout mirrored; 24 skipped: 12× `ckpt-25..300` ~2.79 GB; 3 tiny extras `c3_runner.log/.pid`, `c3_status.json` also fetched; no existing files overwritten). All 5 safetensors LFS sha256 **MATCH** full 64-char (via `get_paths_info` BlobLfsInfo).
- **CPU verification: 73 match / 1 mismatch / 1 not-verifiable.** All 4 adapters 304 tensors (152 modules × lora_A/B), 58,064,896 params, min dim 64, **0 NaN/Inf**, offsets consistent; root/EMA BF16 max_abs 0.0698, oplora_raw F32; gains 112 F16, 94,707,712 params, 0 NaN/Inf, max_abs 0.0998, 0 shape/max_abs mismatches vs JSON, 0 limit violations (limits 0.2; some theta_svh1 0.1). Config: r=64, alpha=24 (rsLoRA scaling 3.0), ssl_arena slot2 stride 3, baked=true, bfloat16, adapter_name `slot2_c3_terminal_code`, 152 modules; root config == EMA config, weights differ (EMA deployable). Metrics: 316 steps/1 epoch, 3784/6100, overlong 2316, leak 0, bs4 ga3, max-len 2048 truncate_turns, lr 2e-5 wsd, avg_loss 0.5947 (1.9808→0.4110), 1,615,157 tokens, elapsed 97.72 min, seed 42, data mix 2650+2650+400+400=6100 — all match. Evals match: slot2 1.052791/2.8656, b1_val 0.501639/1.6514, persist 0.088229/1.0922.
- **Discrepancies:** eval schema `phase2_arm_fair_eval_v1` (naming only); teacher split Kimi-K3 2628 + Qwen4-Max 22 not in downloaded files (aggregate 2650 confirmed); `max_steps=509` vs 316 actual (consistent: ceil(3784/12)=316); `op_diag_mode=disabled` (topk 16 configured, same as B2).
- **Artifacts:** `C:\AI\scratch\c3_terminal_code_specialist_cpu_verify.{md,json}`; launcher AST-parse-checked (never executed): `scratch\launch_live_c3_terminal_code_specialist.ps1` — port **4484**, `--lora-slot0 slot0_opsdc_bf16:1.0` + `--lora-runtime c3_terminal_code_specialist=.../adapter_ema:1.0` + `--opdiag-slot2 .../exl3_gains_delta.safetensors:1.0` (Slot 1 omitted per instruction; Slot 2 unmerged).
- **Risks/notes:** engine has no `--lora-slot2` flag (mounts via `--lora-runtime name=dir:scale`; untagged requests get no slot2 adapter unless `--lora-pinned` added — commented example in launcher); `--opdiag-slot2` accepts only one gains path (can't combine C3 with c1/c2a gains in one instance); launcher points at `scripts\start_megaslot.ps1`; exact flag combo acceptance unverified until morning GPU-GO; 12 ckpt dirs remain on HF.
- Forwarded to Watchdog `473eae35`.

## 04:05 CET — Opus 5.6 High Audit Window #2 spawned

- Heartbeat `cv6-opus-audit-0405` fired on time (run `a0d4387c`).
- New read-only `claude/claude-opus-5-6` (`plan`, `high`) auditor spawned (agent `90660e76-c7b2-4f02-9501-c9be4f8544b6`) for:
  - **Wave-4D `7b16e47`**: QKLT-KV core (+ WHT-V2 512 B V-mean, outlier store, R-QKLT sketch, Cauchy-Schwarz, 138/202 B budgets), K3 GDP-Left-Fold HIP port (145 VGPR/0 spills/0 LDS/0 v_dual, bit-exact, opt-in), `megaslot-clm-pack` (NFCLM01/NFPCK01, lossless, extraction safety), W14-1 fast-apply opt-in, Tombstone HTTP bridge (incl. coverage_ok/truncated flags note).
  - **Audit1b `ce21ae2` re-check**: 2.1a pinned-foreign cap, 2.1b root restamp, 3.1a–c union-coverage/lexical/8 KiB tail loop guard, 3.4b marker rules, Ville explicit source, bridge flags.
- On result: fix P0/P1/P2 via mistral workers, rebuild swarm, CPU+ASan tests, commit/push, docs sync (README + Engine wiki sections ONLY), then 08:25 wake-up.

## 04:14 CET — Opus Audit Window #2 VERDICT (`7b16e47` Wave-4D + `ce21ae2` Audit1b)

**Verdicts:** Engine lane can proceed to morning GPU gate **with new toggles off** — **no P0, no P1 in code the engine/server currently runs.** P1s outside current path: A3 CLM packer **REJECT FOR GPU GATE** (standalone tool; don't use/attach packs until fixed) + A5 tombstone bridge **do not wire yet** (1 P1). Areas: A1 QKLT-KV APPROVE (header only, 8 P2s before engine integration); A2 GDP-fold APPROVE toggle **off** only (P2s); A3 CLM packer **REJECT**; A4 fast-apply APPROVE (nits); A5 tombstone bridge APPROVE as unwired code, do not wire yet; B Audit1b APPROVE (4 P2s).
- **What Opus ran:** 8 existing CPU test binaries 0 failures (didn't verify built from ce21ae2), `megaslot-clm-pack --self-test` passed, small numpy model for QKLT scale; side effect `/tmp/megaslot_clm_pack_selftest` left (remove).
- **A3 CLM packer 5 P1s:** path traversal on extract (`:681-686` accept abs/..); OOB read on extract (`:659,:680-689` failed-verification entries still extracted, offset+size wrap); unsafe header parsing (`:460,:498-501,:506,:517` size-sum wrap, `mp+=3` past end, file-supplied counts); initialized server refuses every pack (`:301` non-zero `model_hash64` vs server fp; fix write 0 + content hash in NFPCK header + hdr.flags marker so `load_tier1` skips); silent data loss (`:232-233` same relative path from 2 inputs). P2s: substring excludes drop `.gitignore`/`.github` + silent symlink/unreadable skips; files changing between hash & pack + output-inside-input; `--clm-cold` unused, `--max-mib` late check, verify ~3× RAM; no CTest entry for `--self-test`.
- **A5 tombstone bridge P1:** unbounded `append_tokens` (`:1258,:1322-1334,:1370,:1712-1718`; journal `apply_edit:536-538`) — near-2^64 wraps/shrinks bitmap/erases tombstones, huge allocs, exception after spans superseded but before journal log → live/snapshot divergence, replay same. P2s: disabled bridge parses body first (bad JSON→400); `dry_run` misreports/`mutates` cert counters; revive not idempotent; span limits disagree (2^30 ingest vs 2^20 apply); snapshot handling (permission error treated as absent, no fsync, save can exceed 256 MiB load cap, edge block ids ~16 GB alloc); JSON 64 MiB body expansion + missing `start_offset`→0. Confirmed Window#1 `coverage_ok` note fixed.
- **A1 QKLT-KV 8 P2s:** certificate fails open (missing chunk/token/invalid → bound 0/1e-30 instead of +inf); outlier fallback without norms wrong >65504; bound ignores FP32 rounding (add FLT_EPSILON·|score|); basis fit scale-dependent (fixed 1e-12 clamps; 124/128 clamps at σ=0.001 → normalise by trace/dim + relative clamps); uint32 chunk idx wrap/OOB (`:1586,:1610-1613`); serialization under-validated (wht_seed/value codec not stored, no checksum, NaN/neg tau etc.); overflow counter stays 0 in default config (`:1129-1134`); budget helpers under-count (~204.3 vs 202 B/tok/L ≈150 MiB short @8M×8). Confirmed: E·D=I, tables, v1 reject, never QKLT-V, worst error/bound ratio 0.99997.
- **A2 GDP-fold P2s:** no GPU parity test (AGENTS invariant); `__global__` kernel defined in header (`.cuh:251`) → duplicate symbols if included twice; VGPR/v_dual measured with flags not in CMake (`-ffp-contract=off`, VOPD off); launcher contract (null `out` rejected for commit-only m==0; `mc+m` int overflow); toggle re-read per call + missing registry entry + state layout mixing on mid-session flip.
- **B Audit1b P2s:** root restamp only new blocks (`engine.cu:12671-12682`) vs test model whole chain; unneeded pinned scan under lock (`:12431`); loop guard gaps (counter loops below 990‰, Cyrillic/CJK not counted, JSON rows comment wrong); marker `Not yet: [VERIFIED]` counts goal met because `:` is negation boundary.
- **Audit2 fix workers dispatched (uncommitted, no swarm build):**
  - A3 `d595eb1e-0a5b-47cf-9af1-f22a83d7ac66` → `megaslot_clm_pack.cpp` + new `test_megaslot_clm_pack.py`.
  - A5 `28436455-d2ec-4d73-837a-a24e7ea08ad0` → `nemochonk_tombstone_http.hpp` + test (+journal if needed).
  - A1 `b4c2d7af-3372-4406-b559-3430b42c9a4c` → `nemochonk_qklt_kv.hpp` + test.
  - A2 `bab5c513-5b3a-49a7-b81c-90d28940441b` → gdp_fold `.cuh/.cu` + CPU test + new parity `.cu` + `settings_registry.hpp` (no CMake edits; report snippets).
  - B `8ba561d1-36be-418e-ae95-c7bb4a8015ec` → `nemochonk_engine.cu`, `test_longctx_1m_cpu.cpp`, `nemochonk_http_server.hpp`, `test_sprint_c_ux_and_config.cpp`.
- After workers: integration worker (CMake flags/tests + build + CPU-safe ctest + commit/push), remove `/tmp/megaslot_clm_pack_selftest`, docs sync, then 08:25 wake-up.

## 04:45 CET — All 5 Audit2 workers done; integration running

- **A3 (CLM packer) done:** format **NFPCK v2** (52-B stride → record control bytes [60..63]=0 inert; content hash in NFPCK header [48..55]; `hdr.model_hash64=0`; flags bit0 pack, bit1 `--clm-cold`; v1 rejected; ~+7.7 % size). Fixed P1 path traversal (`validate_extract_rel_path` + `resolve_extract_dest` canonical containment), OOB extract (two-pass verify-then-extract + subtraction bounds), unsafe header parse (record count vs file size, subtraction sums, manifest entry bounds/count validation, strict EOF, dup paths), server refusal (verified end-to-end vs real `nemochonk_clm_sidecar.cpp`: attach accepts pack with non-zero server fp, load_tier1 imports 0 pack records, queries no match, non-zero hash rejected), duplicate rel path collision error; P2 excludes component-wise + skip reporting, output-in-input exclusion + re-hash on write, `--clm-cold` functional, `--max-mib` pre-check, RAM note. Tests: `--self-test` 73/73 ASan, `test_megaslot_clm_pack.py` 16/16 (ASan + O2), sidecar harness 8/8. Residual risk: hand-crafted container without tool could still attach (sidecar doesn't check flags — sidecar patch out of scope).
- **A1 (QKLT-KV) done:** **`passed=89965 failed=0`** (+2,926), `-O2 -Wall -Wextra` clean. Cert fail-closed `+inf`; outlier without norms → `+inf`; `+FLT_EPSILON·|score|`; basis fit relative clamps (0 clamped at σ=1/0.01/0.001, scale-invariant bits); `kMaxChunks=1<<20`; serialization **v3** (config fingerprint incl. wht_seed/value-codec + CRC32 + strict NaN/tau/flags/dup checks); overflow counter auto-mode + reset; exact budget helpers: **204.335 B/tok/L** (nominal 202) → **exact 12.771 GiB / projected 12.772 GiB @ 8M×8** (nominal 12.625).
- **A5 (Tombstone bridge) done:** `test_tombstone_http_cpu` **1537/0** (+467), `test_tombstone_journal_cpu` **50524/0** (+39). Journal `kMaxJournalAppendTokens=1<<20`, `apply_edit` 4-phase exception-safe (validate+overflow pre-mutation, allocate before mutate, noexcept span mutation, manual GDP anchor preserving semantics); HTTP shared `kMaxSpanTokens=1<<20`, append cap 400 oversize before mutation, pre-reserve ops/revidx, replay same caps, disabled strict no-op before JSON parse, honest dry_run on throwaway revidx copy + pure certificate, `request_id` idempotency persisted in op-log (cap 4096), snapshot ENOENT+ancestor walk (ENOTDIR), size check before read, fsync, lower body cap, required offsets.
- **A2 (GDP-fold) done:** kernel moved to `.cu` (header zero `__global__`; duplicate-symbol proof), launcher contract (`out` only if m>0, 64-bit `mc+m` ≤ 466,033, 16-B alignment), init-once toggle + registry `NEFON_GDP_VGPR_FOLD=0`, layout/state contract doc, new parity test `test_gdp_vgpr_fold_parity.cu` offline-compiled; CPU test **51/0** (bit-exact 0/8,515,584 preserved). **Important:** shipped CMake flags only → **138 `v_dual`**; with `-mllvm -amdgpu-enable-vopd=0 -ffp-contract=off` → 145 VGPR/0 spills/0 LDS/0 v_dual; CMake per-source flags snippet provided.
- **B (Audit1b P2s) done:** whole-chain restamp via `resolve_prefix_hashes_locked` + `touch_chain_root_last_locked`; pinned scan only when `truncate_to_ram_cap`; loop guard digit normalisation + UTF-8 Unicode letter detection (Cyrillic/CJK/Hangul/kana/Latin-1) + corrected JSON comment; marker negation boundary without `:`; tests extended (multi-turn eviction, counter/Unicode loops, `Not yet: [VERIFIED]`).
- **Integration worker `c15234f0-96ff-4781-85b5-122590b40158`** running: CMake per-source flags + parity target (gpu label, build only) + Python CLM test, build swarm, verify shipped GDP object 0 v_dual, direct tests + CPU-safe ctest (expect 62 total: 61 pass, `no_fork_or_shell` pre-existing fail), commit/push 18 files. Then docs sync (README + Engine wiki ONLY) + 08:25 wake-up.

## 05:00 CET — Audit2 COMMITTED & PUSHED: `3b62808`

- **Commit `3b62808`** (`ce21ae2..3b62808` on `fork/feat/nemochonk-engine`), 18 Engine files, +5174/−561:
  `fix(audit2): resolve Opus Window #2 P1/P2 findings (CLM packer, tombstone bridge, QKLT-KV, GDP-fold, Audit1b P2s)`
- CMake: per-source HIP flags for `nemochonk_gdp_vgpr_fold.cu` (`$<$<COMPILE_LANGUAGE:HIP>:-mllvm;-amdgpu-enable-vopd=0;-ffp-contract=off>`), parity test target (`gdp_vgpr_fold_parity`, LABELS gpu, compiled+linked, NEVER run), `megaslot_clm_pack_py` CTest (Python3 existing find_package).
- **Shipped GDP-fold object verification:** `build.make` has flags; device bundle extracted from shipped `.o` disassembled: **v_dual=0**, v_permlanex16=4, 0 LDS insns, 145 distinct VGPR (max v144); resource pass 145 VGPR / 24 SGPR / 0/0 spills / LDS 0.
- Build exit 0 (one stale-Makefile multi-goal re-run; zero compile fixes). Direct: qklt `89965/0`; gdp_cpu `51/0`; tomb_http `1537/0`; tomb_journal `50524/0`; longctx `519/0`; sprint_c `532/0` (`[17/17]`); nemochonk_cpu `291/0`; CLM py `16/16`; self-test 73 ok.
- CPU-safe ctest: **`98% tests passed, 1 tests failed out of 62`** (61.39 s) — only pre-existing `no_fork_or_shell`; `gdp_vgpr_fold_parity` 0 occurrences in LastTest.log (excluded via `-LE gpu`).
- Staged = exactly 18 Engine paths; UI/docs WIP untouched.
- **Docs sync worker `7d0f24ad-8f94-4445-aeda-9236866fd285`** running (README + Engine wiki Home/Architecture/Benchmarks + commit `docs/engine_overnight_log_2026_12_23.md`).
- **Opus `90660e76` re-audit of `3b62808` requested** (confirm Audit2 P1/P2 fixes + final per-area gate verdicts).

## 05:15 CET — Docs sync COMMITTED & PUSHED: `a0afddb`

- **Commit `a0afddb`** (`3b62808..a0afddb` on `fork/feat/nemochonk-engine`), 5 doc files, +474/−2:
  `docs(wave4cd): sync README + Engine wiki with Wave-4C/4D, persist/Audit fixes & B2/C3 companions`
  - `README.md` (+10/−1 Core v6 Overnight Engine Sync subsection + opt-in defaults/kills), `docs/wiki/Home.md` (+14), `docs/wiki/Architecture.md` (+16 §5D), `docs/wiki/Benchmarks-RX-7900-XTX.md` (+49/−1 §6 CPU test evidence table, 8-item morning GPU-GO checklist, B2/C3 companion table), `docs/engine_overnight_log_2026_12_23.md` (+385, now committed).
- All claims marked CPU-verified `[C]`; GPU tests explicitly "compiled only, NOT RUN — pending morning GPU gate"; UI WIP untouched/unstaged.
- Push-Stand: `04b5ff2 → 1484f3a → 1551b52 → a0e9547 → c6093e7 → 7b16e47 → 364b941 → ce21ae2 → 3b62808 → a0afddb`.
- Remaining before wake-up: Opus re-audit of `3b62808` (in flight), then 08:25 CET heartbeat `cv6-morning-wakeup-0825` → one structured morning handover prompt to `Engine` `db509c56-646b-4ef0-af90-f78d893b6690`.

## 05:25 CET — Opus re-audit of `3b62808`: A1/A2/A3/A5 APPROVE; B REJECT until loop-guard revert (+2 gate-affecting fixes)

- **Re-audit verdicts:** A1 QKLT-KV **APPROVE**; A2 GDP-fold **APPROVE** toggle off (fix parity tolerance before relying); A3 CLM packer **APPROVE**; A5 tombstone bridge **APPROVE as unwired code** (fix P2s before wiring); B Audit1b **REJECT** until loop-guard revert. All earlier P1s confirmed fixed (A3 5 P1s, A5 append_tokens wrap/exception safety; CMake flag confirmed in generated build command + built object: v_dual 0, v_permlanex16 4, 0 LDS/scratch, 145 VGPR, 24 SGPR, 0 spills).
- **P1 (must):** Audit2-B digit normalisation cuts valid output (400 distinct SQL inserts cut ~row 125, training logs ~row 115, sentences with varying figures ~row 176; old ce21ae2 didn't cut). Fix: revert `push(normalized_ring_token(tok,piece))` → `push(tok)`, drop counter-loop must-stop test, keep Unicode letter fix; add negative tests varying numbers. Workaround if no rebuild: `NEFON_PERSISTENT_CONTENT_ANTI_LOOP=0`.
- **P2 gate-affecting:** `test_gdp_vgpr_fold_parity.cu` elementwise 1e-3 vs H3 impossible near zero (Opus FP32 model C2 1.8e-2, C3 state 8.7e-3; norm err ~1e-7). Fix: norm `||a-b||/max(||b||,eps) < 1e-5` + abs per-element ~1e-5; keep bit-exact B1–B4.
- **Remaining P2s:** (B) state-ring eviction order — whole-chain restamp right for KV but wrong for state checkpoints (deepest evicted first; 512 MiB state → 1M resumes at 312K); fix KV whole-chain, states new-blocks only. (A5) quadratic journal reserve(size()+1) each edit (32k edits 4,699 ms vs 14 ms) → geometric growth; reused request_id → 409 fingerprint; idempotency cap 4096 → evict oldest or reject; request_id 128-B limit; Windows fsync on read-only handle. (A1) overflow counter meaningless in auto mode → report N/A. (A3) verify RAM ~2.6× not ~1×. Nits: `NEFON_GDP_VGPR_FOLD=1` no caller in server yet.
- **Gate decision:** NOT clear as committed (default settings). After loop-guard revert + parity tolerance fix → **clear** with `NEFON_GDP_VGPR_FOLD`, `NEFON_FAST_APPLY_DRAFT`, `NEFON_TOMBSTONE_JOURNAL` off; **no further audit round needed for those two**. Fallback without rebuild: gate with `NEFON_PERSISTENT_CONTENT_ANTI_LOOP=0` and judge fold kernel on B1–B4 only; keep fold toggle off until B1–B4 GPU pass + engine caller exists.
- **Audit2b workers dispatched:** W1 `2bb025b3-eda8-4c5e-b23a-c89201a22a21` (loop-guard revert + tests, parity tolerance); W2 `cf9b9c6d-9e74-4ca8-930d-f18bbbf58d9b` (state-ring order, tombstone P2s, QKLT overflow N/A, CLM RAM note). Then integration build/commit/push + final 08:25 wake-up.

## 05:50 CET — Audit2b workers done; final integration running

- **W1 done:** loop guard `push(tok)` revert (removed `normalized_ring_token`, docs updated; Unicode letters/8 KiB tail/tool-call latch kept); `[17/17]`: counter loop now must-NOT-cut + new 400-row SQL inserts/log lines/figure sentences/JSON records must-NOT-cut (raw-id/lexical protected), tight NL loop + cue/notice echo + Unicode loops still cut; extraction harness **160/0** (old digit-normalising hpp: 10 fails — bug reproduced). Parity test section C now dual criteria norm `||a-b||/||b|| < 1e-5` AND max-abs ≤ 1e-5; B1–B4 bit-exact untouched; offline `.cu` compile clean (host+device).
- **W2 done:** state-ring restamp split (KV whole-chain root-newest; state ring only new `blk_entries` ascending = deepest newest; doc on `touch_chain_root_last_locked`), `test_longctx_1m_cpu` **539/0** (+20 state-ring checks f1–f4); tombstone journal geometric reserve (`reserve_span_slot`/`apply_edit`, 32k edits 102.6 ms vs >60 s pre-fix under ASan), HTTP geometric pre-reserve, request fingerprint → 409 `idempotency_conflict`, idempotency cap handling, request_id 128-B cap, Windows fsync handling; `test_tombstone_journal_cpu` **54546/0**, `test_tombstone_http_cpu` **5724/0**; QKLT overflow counter reported N/A in auto mode (`test_qklt_kv_cpu` **89972/0**, fail-closed cert still 0.99997); CLM `--help` RAM note 2.6×; `megaslot-clm-pack --self-test` OK.
- **Integration worker `509807a0-79c2-4cdf-8c88-ea8c0e807e72`** running: build `megaslot-serve` + 8 targets (parity compile-only), direct tests, CPU-safe ctest (expect 61/62), commit 12 files, push. Then 08:25 wake-up handover to `Engine` `db509c56`.

## 06:05 CET — Audit2b COMMITTED & PUSHED: `46e906b` — FINAL GATE-CLEAR STATE

- **Commit `46e906b`** (`a0afddb..46e906b` on `fork/feat/nemochonk-engine`), 12 Engine files, +1239/−219:
  `fix(audit2b): revert loop-guard digit normalization, fix parity tolerance, state-ring order & P2 follow-ups`
- Build: `megaslot-serve`, `megaslot-clm-pack`, `test_sprint_c_ux_and_config`, `test_gdp_vgpr_fold_parity` (built only, NEVER executed), `test_longctx_1m_cpu`, `test_tombstone_journal_cpu`, `test_tombstone_http_cpu`, `test_qklt_kv_cpu`, `test_nemochonk_cpu` → BUILD_EXIT=0, zero compile fixes (one pre-existing `-Wclass-memaccess` warning left).
- Direct CPU tests: sprint_c **544/0**; longctx **539/0**; tomb_journal **54546/0**; tomb_http **5724/0**; qklt **89972/0**; nemochonk_cpu **291/0**; CLM `--self-test` OK.
- CPU-safe ctest: **`98% tests passed, 1 tests failed out of 62`** (61.42 s) — only pre-existing `no_fork_or_shell`; GPU parity test excluded via `-LE gpu`, never executed.
- Staged list = exactly 12 Engine paths; UI/docs WIP untouched.
- **Opus gate status (per re-audit of 3b62808):** after loop-guard revert + parity tolerance fix the GPU gate is **CLEAR** with `NEFON_GDP_VGPR_FOLD`, `NEFON_FAST_APPLY_DRAFT`, `NEFON_TOMBSTONE_JOURNAL` off; **no further audit round needed** for those two fixes. A1/A2/A3/A5 all APPROVE; B REJECT was solely the loop-guard regression now reverted.
- Full pushed range overnight: `04b5ff2 → 1484f3a → 1551b52 → a0e9547 → c6093e7 → 7b16e47 → 364b941 → ce21ae2 → 3b62808 → a0afddb → 46e906b`.
- Final docs touch-up worker spawned (update README/wiki to `46e906b` + final counts + gate-clear status). Next: `08:25 CET` heartbeat `cv6-morning-wakeup-0825` → ONE structured handover to `Engine` `db509c56-646b-4ef0-af90-f78d893b6690`.

## 05:40 CET — HF-DROP #3: Phase D FastMTP v7b uploaded (Slot0+B2, DE/EN, no ReasonXL); worker dispatched

- Watchdog `473eae35`: uploaded 04:39:24 UTC (05:39 CET) → `hdbenni/nemochonk-core-v6-session1` `companions/phase_d/fastmtp_v7_b2_de/` (commit `12f7fd47`): `mtp_v7_256_b2_de_exl3_3b.safetensors` (765,778,360 B) + `fastmtp_v2_208_report.json` (23 KB).
  - Training: `repair_fastmtp_v2_208.py`, 300 Steps (10.6 s/step, 53 min), folded Slot0+B2_EMA (152+152 tensors), DS 288 train/24 val seqs (DE 192/288, de_train_mult 6), 256 target experts, w1/w2 3-bit EXL3 (3b), two-pass-pmtp, select-by-self-fed, train-experts, vocab-chunk 8192, chunk-tokens 256, fused-adamw, seed 42. Data without ReasonXL: unknown_entity_de + persist_de (200) extra DE; unknown_entity_en + persist_en (200) + c1_software + b1_train EN.
  - Held-out step 300: **Overall 72.89 % (KL 0.9079)**, Math 65.49 %, Code 71.54 %, DE 76.47 %, EN/Tool 78.07 %, steps=[74.8,70.3,62.8], avg_acc 2.689, sf_acc 2.517 → **NEW BEST**; final EXL3-3b-256: Overall 72.79 % (KL 0.9085) | Math 65.20 | Code 71.50 | DE 76.41 | EN/Tool 78.07. vs old v7 (Step 300 old session) 69.80 %/KL 1.0134/Math 63.17/Code 69.48/DE 64.41/EN-Tool 82.12/avg 2.532/sf 2.347 → **Δ Overall +3.09 pp, DE +12.0 pp, sf_acc +0.170; EN/Tool −4.05 pp**.
- **Worker spawned:** download → model dir root as `mtp_v7_256_b2_de_exl3_3b.safetensors` alongside `mtp_v6_256_v3_exl3_3b.safetensors` (NEVER overwrite), report json → `companion/fastmtp_v7_b2_de/`; sha256 vs LFS, safetensors 0 NaN/Inf + tensor/dtype stats, report-json claim verification → `C:\AI\scratch\fastmtp_v7b_b2_de_cpu_verify.{md,json}`; inspect engine MTP-file selection mechanism + create `scratch\launch_live_fastmtp_v7b_ab.ps1` (non-live port ~4485, NOT executed).
- **G4 currently running (postqw3, PID 121090):** Ghost-Looper-v2 P0–P7 Gate (patched, Slot0+B2) → if GO SFT 160 steps → HF `companions/ghost_looper_v2/`; then C-2b EY-Gate (patched) + Full C-2b → HF `companions/phase_c/c2b_opticpak_756/`. **Hard stop 07:55 CET.**

## 06:05 CET — HF-Drop #3 (FastMTP v7b) DOWNLOADED & CPU-VERIFIED; critical MTP-selection finding

- **Delivered:** `/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/mtp_v7_256_b2_de_exl3_3b.safetensors` — 765,778,360 B, sha256 `662cc24eeb33d31b8b532d1cf6a0d6c57090ddf988af025df3cd9db90a1b3fb1` **MATCH** remote LFS; report `.../companion/fastmtp_v7_b2_de/fastmtp_v2_208_report.json` (23,155 B, sha256 `50c7787b…`). Remote set = exactly 2 files (commit `12f7fd47`). Existing `mtp_v6_256_v3_exl3_3b.safetensors` untouched (765,747,520 B, sha256 `29e74b53…` re-verified read-only).
- **Safetensors:** 2074 tensors (2048 expert = 256 × w1/w2 × trellis/suh/svh/mul + 26 non-expert); dtypes `{I16:512, I32:512, F16:1024, BF16:25, F32:1}`; offsets contiguous, data_end==filesize; metadata `mtp_w1_bits/w2_bits=3, mtp_num_experts=256, pmtp_lookahead_masks=5`; **0 NaN/Inf** across 1050 readable float tensors (max_abs 14.5 in `mtp_norm_h.weight`, byte-identical to v6); trellis packed 3-bit I16 → 1,691,407,104 unpacked params; `mul1` I32 format constant identical v6/v7.
- **Claims:** 53 match / 0 mismatch / 4 not-verifiable (seed 42, vocab-chunk 8192, chunk-tokens 256, folded Slot0+B2_EMA not in JSON). Discrepancies: schema names `nemochonk_fastmtp_v2_208`/`final_exl3_2b_208` leftover; "53 min" distill only (57.4 total); "Overall %" = `trunk_top1_agreement`; "train-experts" = all dense + trellis codes trainable, only expert scale vectors frozen.
- **⚠ MTP selection mechanism (source-verified):** **no flag/env selects the MTP file.** Engine mmaps ALL `*.safetensors` in `--model` dir sorted lexicographically with `emplace()` first-wins. `mtp_v6…` sorts before `mtp_v7…` → **with both files in live dir a restart silently loads pure v6!** (v7-only `mtp_lookahead_masks` has no reader). Live behavior unchanged for now, but fragile — needs proper MTP selection mechanism in morning follow-up (e.g. explicit `--mtp-file`/env or preference rule). 
- **A/B launcher (NOT executed, AST+bash parse-checked):** `scratch\launch_live_fastmtp_v7b_ab.ps1` — builds guarded **symlink-farm sibling model dir** (all files except v6 MTP + v7 file; engine opens read-only), launches on **port 4486** with W4A-mirrored flags, Slot0 + B2-EMA slot1, dedicated AB CLM path; A/B targets: v7b final arm 72.79 %/KL 0.9085/est_avg_accepted 2.6731 (self-fed 2.5063) vs live v6 on identical prompts sequentially. Helper scripts in scratch.
- Reports: `C:\AI\scratch\fastmtp_v7b_b2_de_cpu_verify.{md,json}`. Forwarded to Watchdog `473eae35`.

## 06:10 CET — G4 intermediate status (Watchdog): GL gate SPIKE_CHECK (SFT held), C-2b EY gate PASS, full C-2b running

1. **Ghost Looper v2 P0–P7 Gate** (patched, Slot0+B2_EMA, 191 s): **verdict=SPIKE_CHECK** — `gain_slim_k1=-0.00019` (k1 delta_nll vs k0 = -0.000188), radial=-0.00058, random=-0.01287, temp=-0.00060, p5_cos=-0.0005 → no spike, **SFT held** per protocol. Report on HF: `companions/ghost_looper_v2/p0_p7_gate/p0_p7_gate.json` (info only for morning report; optional CPU verify).
2. **C-2b EY Gate** (150 images, with `--model-dir` fix): **verdict=PASS (phi_low95=0.980, go=True)** in 28.7 s (mmproj-276, 3.34 GB, 276 tensors audit OK; `anchored_reentry_init.safetensors` created).
3. **Full Phase C-2b OPTICPAK 756 running** since 04:49:05 UTC with `--anchored-reentry-init`: 1385 multimodal examples (0 overlong @ max_seq 4096), 346 twin pairs/epoch, epochs 2, bs 4 ga 4, lr 2e-4 wsd, cautious-adamw, twin-diff-weight 1.0/margin 0.5/keep 0.20/single 0.10, aux-warmup 40, max-images-per-sample 2, GPU 94 % / 76 GB. Upload after → `companions/phase_c/c2b_opticpak_756/`. **Hard stop 07:55 CET** (Watchdog monitoring; no checkpoint-upload before completion).

## 07:22 CET — HF-DROP #4 (final): Phase C-2b OPTICPAK 756x756 uploaded (07:20 CET); worker dispatched

- Watchdog `473eae35`: uploaded 06:20:49 UTC (07:20 CET) → `hdbenni/nemochonk-core-v6-session1` `companions/phase_c/c2b_opticpak_756/` (commit `2e8e8ce5`), 7 files, **3342.5 MB**:
  - `vision_mmproj_bf16.safetensors` (3339.3 MB, 276-tensor 274→276 splice + training), `vision_mmproj_ema_bf16.safetensors` (3339.3 MB), `opticpak_anchored_reentry_bf16.safetensors` (0.53 MB) + `_ema_bf16`, `vision_twin_heads.safetensors` (1.58 MB BF16), `train_summary.json` (73 KB), `ey_gate/rank64_ey_gate.json` + `ey_gate/anchored_reentry_init.safetensors` (0.53 MB).
  - Flow: mmproj 274→276 splice (3,339,268,168 B, 276 tensors, audit OK) → **Rank-64 EY Gate PASS (phi_low95=0.980, go=True)** → Full C-2b with `--anchored-reentry-init`.
  - Training: **174 Opt-Steps** (2 epochs, 5478.8 s = 91.3 min), 1385 examples (0 overlong), 346 twin pairs/epoch, bs 4 ga 4, lr 2e-4 wsd, cautious-adamw, twin-diff-weight 1.0/margin 0.5/keep 0.20/single 0.10, aux-warmup 40, max-images-per-sample 2, max-image-size 1120, max-seq 4096; base Slot0 folded (152), trainable **32,507,904** (patch_merger 16.78M + vision_language_adapter 15.73M + pre_mm_projector_norm 2,048; vision_tower frozen). Aux twin heads: twin_single_auroc_train 0.385 → final ~0.808 (peak 0.977), twin_keep ~0.66; loss 1.79 → ~0.5–0.6; full history in train_summary.json (174 entries).
  - **Nacht abgeschlossen:** alle 4 Drops (B2, C-3, FastMTP v7b, C-2b) auf HF; GL-v2 Gate SPIKE_CHECK (SFT held).
- **Worker spawned:** download 7 files → `companion/phase_c2b_opticpak_756/` (new dir, never overwrite), sha256 vs LFS, safetensors 0 NaN/Inf + 276-tensor check, ey_gate/train_summary claim verification, reports `C:\AI\scratch\c2b_opticpak_756_cpu_verify.{md,json}`, launcher `scratch\launch_live_c2b_opticpak_756.ps1` (non-live port ~4487) + vision-loading flags/caveats. Must finish before 08:25 handover.
- **Engine 07:31 CET forward:** confirms Drop #4 + MTP caveat (`*mtp*.safetensors` lexicographic first-wins; `mtp_v6` before `mtp_v7` → later park v6 in `companion/mtp_backups/` or load by explicit path, only at User GPU-GO, do NOT touch live now) + GLv2 SPIKE_CHECK. Asked target dir named **`companion/opticpak_c2b_756/`** → note sent to worker `32dff505` to rename/use that path. No reply sent to `db509c56` (quota sleep until 08:25).

## 07:55 CET — HF-Drop #4 (C-2b OpticPak 756) DOWNLOADED & CPU-VERIFIED — all 4 drops complete

- **Dir:** `companion/opticpak_c2b_756/` (renamed from `phase_c2b_opticpak_756/` after collision check per Engine naming; 7 files intact, old name gone). Reports: `C:\AI\scratch\c2b_opticpak_756_cpu_verify.{md,json}` (56 claims); launcher `scratch\launch_live_c2b_opticpak_756.ps1` (AST parse OK, not executed; `$C2B` points to new dir; non-live port).
- **Files:** all 5 safetensors **sha256 MATCH** remote LFS; **0 NaN/Inf**; `vision_mmproj_ema_bf16.safetensors` 276 BF16 tensors / 1.67 B params; `opticpak_anchored_reentry_ema_bf16` / twin heads / ey_gate init checked; ey_gate PASS (`phi_low95=0.980`, `go=True`).
- **Claims:** 49 match / **3 mismatch** / 3 not-in-JSON:
  1. `vision_mmproj_bf16.safetensors` (non-EMA root) is **ABSENT from remote prefix** — only `vision_mmproj_ema_bf16.safetensors` uploaded (train_summary references root; 3342.5 MB total matches only with EMA file).
  2. `vision_twin_heads.safetensors` is **F32 (5 tensors)** not BF16 as claimed (`score.bias/weight`, `trunk.bias/weight`, `view`).
  3. Loss final claim ~0.5–0.6 does not match history: actual last `0.097369`, last-10 mean `0.376391`, min `0.048501`, max `1.924861`.
  - Not in JSON: lr 2e-4, epochs 2, elapsed 5478.8 s (91.3 min).
- **⚠ Engine integration finding:** current `megaslot-serve` build has **no mechanism to load any C-2b artifact** (`--mmproj` is Qwen4Exp-branch-only and silently ignored for NemoChonk arch; no opticpak/anchored-reentry/twin-head consumption exists). Launcher prepared but needs Engine-side vision-loading implementation at/after User GPU-GO.
- **All 4 overnight HF drops now downloaded & CPU-verified:** B2 Living-Core (`slot1_b2_living_core_verified`), C-3 Terminal/Code (`slot2_c3_terminal_code_specialist`), FastMTP v7b (`mtp_v7_256_b2_de_exl3_3b.safetensors` + A/B launcher + MTP-selection caveat), C-2b OpticPak (`opticpak_c2b_756`). GLv2 gate SPIKE_CHECK (SFT held; report `companions/ghost_looper_v2/p0_p7_gate/p0_p7_gate.json`).
- Discrepancies forwarded to Watchdog. Next: **08:25 CET wake-up handover to `Engine` `db509c56`**.

## 07:50 CET — Live-Restart auf `:4481` durch Engine durchgeführt & unabhängig verifiziert

- User-Auftrag (via Watchdog): alle 4 Drops lokal installieren + Engine neu starten (besonders FastMTP v7). Engine `db509c56` hat direkt umgesetzt; ich habe parallel verifiziert:
  - **Prozess:** PID 59, `megaslot-serve --model .../Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw ... --port 4481 ... -Mtp`, listening `0.0.0.0:4481 (max_ctx=262144, mtp=on)`; `GET /health` = `status: ok`, `active_lora: c3_terminal_code_specialist`, `has_mtp: true`, `runtime_loras: [c3_terminal_code_specialist, c1_software, c2a_ui_text]`; Studio `:4482` HTTP 200.
  - **Adapter:** Slot0 OPSDC (`slot0_opsdc_bf16`, r=64, 152 targets, 110.76 MiB); Slot1 B2 EMA (`slot1_b2_living_core_verified/adapter_ema`, r=64, 152 targets, 110.76 MiB) + OP-Diag slot1 B2 gains (host_shadow 547.53 MiB); Slot2 runtime c3 pinned/resident (`c3_terminal_code_specialist`, r=64, alpha=24, rsLoRA eff_scale=3, 110.75 MiB hotpool) + OP-Diag slot2 C3 gains (728.17 MiB); c1_software & c2a_ui_text geladen (host-cold, >128 MiB hotpool cap).
  - **FastMTP v7 bestätigt:** `/proc/59/maps` mappt NUR `mtp_v7_256_b2_de_exl3_3b.safetensors`; `mtp_v6_256_v3_exl3_3b.safetensors` nach `companion/mtp_backups/` verschoben; Loader 8 Dateien / **82918 Tensoren** (vorher 82917 = +1 `mtp_lookahead_masks`).
  - **CLM:** alter `./cache/core_v6.clm` wegen Hash-Mismatch automatisch gebackupt (`core_v6.clm.bak.6a04fba3a94a5285`), frischer CLM gestartet (hash 2c911cc7459533ab). PrefixSpill neuer Fingerprint `b87011ee70a8c50d` (150 Sessions/6.69 GiB übernommen).
  - Ghost Looper (SPIKE_CHECK) und C-2b Twinheads nicht deployed; `companion/opticpak_c2b_756/` nur abgelegt.
  - **⚠ Caveat an Engine/Watchdog gemeldet:** laufende EXE ist der ALTE Live-Build `/home/hornung/AI/nemochonk/builds/feat-nemochonk/megaslot-serve` (mtime Dec 23 18:43) — enthält die Overnight-Engine-Commits (a0e9547…46e906b) noch nicht; frischer Build liegt in `/home/hornung/AI/nemochonk/builds/feat-nemochonk-swarm/megaslot-serve` (mtime Dec 24 05:24, HEAD 46e906b). Für „alles Neue aktiv" (Persistent-/Audit-Fixes) müsste Engine den Live-Binary aktualisieren + einmal neu starten (User-Freigabe/Live-Dir-Regeln beachten).

## 08:25 CET — Morning Handover an `Engine` (`db509c56`) gesendet; Overnight-Lane abgeschlossen

- Heartbeat `cv6-morning-wakeup-0825` fired (run `7eabb388`); **eine** konsolidierte Handover-Nachricht an `db509c56-646b-4ef0-af90-f78d893b6690` gesendet (`c8e3ccaa`):
  1. Commits `0d86837..2f5788f` (HEAD `2f5788f`; Engine-Code `46e906b`), Swarm-Build + CPU-safe CTest **61/62** (nur vorbestehendes `no_fork_or_shell`), GDP-fold shipped object 145 VGPR/0/0 spills/0 LDS/0 v_dual, GPU-Tests nur kompiliert.
  2. Beide Opus 5.6 High Audits (Window #1 23:05, Window #2 04:05 + Re-Audits), alle P0/P1/P2 geschlossen, **GPU-Gate CLEAR** mit `NEFON_GDP_VGPR_FOLD`, `NEFON_FAST_APPLY_DRAFT`, `NEFON_TOMBSTONE_JOURNAL` off.
  3. Alle 4 HF-Drops CPU-verifiziert (B2 Living-Core, C-3 Terminal/Code, FastMTP v7b, C-2b OpticPak inkl. Diskrepanzen), GLv2 SPIKE_CHECK (nicht deployed), C-4 nicht trainiert, Teacher-Audit + curated JSONL; Reports/Launcher-Pfade.
  4. Live-Restart-Status (07:49 verifiziert: Slot0+B2-Slot1+C3-Slot2+FastMTP v7 gemappt, Health ok, :4482 200; Caveat alter Live-Binary) + 7-Punkte Morning-GPU-Gate-Checkliste (gpu_parity 2-pass, gdp parity toggle, 1M NIAH, 512K CV6 Audit-Dump + eval, FastMTP v7 A/B, B2/C3 smoke, Regressionstests) awaiting User GPU-GO.
- Overnight-Zusammenfassung: **Wave-4C + Wave-4D + W4-B3 v2 + Persist-Fixes + 3 Audit-Runden** implementiert, getestet, dokumentiert, committet & gepusht; 4/4 HF-Drops lokal installiert & verifiziert; Live-Server umgestellt; kein `Engine`-Ping vor 08:25 außer dem direkten User-Steer-Kontext; UI-Dateien unberührt.
- **Offene Morgenpunkte:** Live-Binary auf frischen 46e906b-Build aktualisieren (+ Neustart) für Engine-Fixes; GPU-Gate-Checks; C-2b-Vision-Loading implementieren; QKLT-KV/Tombstone-Bridge in Engine verdrahten; Studio-seitige Persist-Guards/Deadline (UI-agent); `no_fork_or_shell` (`main_serve.cpp:93 fork()`) bereinigen; MTP-Dateiauswahl-Mechanismus im CLI/Server explizit machen.

## 08:40 CET (Morgen) — Engine übernimmt: W5-LoopFix `638e2d3` committed, 4 Agenten laufen

- Engine `db509c56` meldet: **`W5-LoopFix` (`638e2d3`)** committed & gepusht — `61/61` CPU-CTests + `364/364` `test_nemochonk_cpu` PASS (inkl. `tool_choice="none"` 100 % Prefix-Parität, `ToolCallFloodGuard`, Truncation-Fixes, universeller Content-Loop-Guard + Negativtests). **UI `fac002f7`** PERSIST-v3-Studio/UI fertig (`125/125` Tests PASS, live `:4482`, `studio/persist_controller.py`, `JETZT FERTIGSTELLEN`, `tool_choice="none"` inkl. `tools`, 32-KB-Tool-Cap & Checkpoint-Eskalation).
- Laufende Engine-Agenten (0 % GPU): Local Opus 5.6 High `850944da` (Sign-Off `638e2d3`), `pi/zai/glm-5.4` `e87c1f47` (Engine-Layer PERSIST v3: `NEFON_PERSIST_V3=0`, `NEFON_PERSIST_EXIT_LAMBDA=0.0`, `persistent_tool_nudges=0`, passiver `think_exit_score` + 10 `timings`-Felder + CPU-Tests), `1f03be78` (Gate-Harness `verify_w5_loop_and_1m_gate.py` + Native-1M/CV6-AuditDumper-Prep), `dfec0c11` (WSL2-RAM-Audit + `megaslot-clm-pack --dry-run` für `E:\DEV`, `E:\AI`, `C:\AI`).
- Danach: gemeinsames RX-7900-XTX-GPU-Gate + Native-1M-Gate + Live-Switch auf `:4481`. Overnight-Commander-Lane abgeschlossen, bereit für Support bei Bedarf.

## 06:20 CET — Final docs touch-up COMMITTED & PUSHED: `docs(wave4cd): finalize to 46e906b — Audit2b fixes, counts & gate-clear status`

- Docs-only commit on top of `46e906b`; staged = exactly 5 doc paths: `README.md`, `docs/wiki/Home.md`, `docs/wiki/Architecture.md`, `docs/wiki/Benchmarks-RX-7900-XTX.md`, `docs/engine_overnight_log_2026_12_23.md` (this log's 05:15–06:05 entries committed alongside).
- Updated to final: commit range `04b5ff2..46e906b`; loop-guard final behavior (raw token IDs; digit-varying periodic content NOT cut; Unicode letter lexical counting kept); Audit2b fixes (state-ring restamp split, tombstone geometric reserve, `request_id` 409 fingerprint + 128-B cap, QKLT overflow N/A, parity dual tolerance); final CPU counts (sprint_c 544/0, longctx 539/0, tomb_journal 54,546/0, tomb_http 5,724/0, qklt 89,972/0, nemochonk 291/0, ghost_looper 347,987/0, gdp_fold 51/0, CLM self-test OK + py 16/16; ctest 61/62); Opus gate-CLEAR status (toggles off, no further audit round).
- UI WIP (`studio/*`, `nefon/include/web_ui.hpp`, `nefon/tests/*`, UI wiki files) still untouched/unstaged. Next: `08:25 CET` heartbeat `cv6-morning-wakeup-0825` → ONE structured handover to `Engine` `db509c56-646b-4ef0-af90-f78d893b6690`.

---

## 08:00 CET (`2026-12-25`) — Morning Handover: Wave-19 → Wave-25 Core-v7 Milestones

> Target stack: `Core v7 512E-QAD + M654 + 16K Draft-Head` on RX 7900 XTX (`gfx1100`, ROCm 10.3). All commit entries mirror pushed `git log` history verbatim (`bf963a9..cb6be44`).

### Pushed Overnight Milestones (Waves 14B–18 → Wave-25)

| Wave | Commit | Milestone (from pushed commit subject) |
|---|---|---|
| Waves 14B–18 | `bf963a9` | Opus 5.6 `4.17K/s` lossless prefill, `512K` NIAH, `8M` live & `T>0` logprobs+MTP |
| Wave-19 | `c2e8617` | True `B=4..8` batching (`2.56x`, `4/4` parity), Core-v7 `w2=1.5b`, `479/479` K2-WT, `.mslot v3` & `16K` draft head |
| Wave-20 | `3d1f2a3` | `4.18K/s` `128K`, `3.50K/s` `512K` lossless, `2x479/479` parity, `global_load` MoE, K2 8-CTA/WGP, 32H MQA & K3 dual-read |
| Wave-21 | `48ffa93` | `57.4K` `flat_load->global_load` (`-47%` lgkmcnt), `B=4` `207.7 agg tok/s`, `4.10K/s` `64K` 3-LoRA, `176B` GPU TopK-LP, InGraph WY & `16K` draft GPU |
| Wave-22 | `6a62c3b` | Split-K 32H WMMA MQA, `104-VGPR` 3-LoRA, trunk-direct MoE, `16K` draft head & stable `.mslot v3` |
| Wave-23 | `e55844d` | EXL3 `5/6/8/1.5b` `raw_buffer`, BF16-Pair WMMA, Superbatch WideRes, `B=4+MTP`, `8M` Gather & `392` V7 Parity |
| Wave-24 | `69375b6` | Core-v7 `100%` VRAM M654 (`178.2 tok/s` greedy, `325.7` `B=4+MTP` graphed, `66.25ms` MoE, `8M` `2.17K/s`, `1,350/1,350` parity) |
| Wave-25 | `cb6be44` | Core-v7 `4.52K/s` `128K` & `4.17K/s` `256K` NIAH `PASS` (`64.2ms` `512E` MoE `M_sb=6144+StripBal`, `19.2ms` GDP-WY, `5b-shuf`, real TurboChip v3 `+37.8 tok/s`, `/health model_path`, `1,350/1,350` parity) |

### Measured RX 7900 XTX Live Results (`Core v7 512E-QAD + M654 + 16K Draft-Head`)

| Metric | Measured Live Result | Notes |
|---|---|---|
| GPU Parity Suite | **`1,350/1,350` PASS** | Verified across Waves 24–25 (`69375b6`, `cb6be44`) |
| Expert Residency (VRAM) | **`100.0%` (`14,848/14,848`)** | Full 512-expert Core-v7 pool resident in VRAM |
| `128K` Prefill | **`4,522.1 tok/s`** | Lossless `Q12` — **`PASS`** |
| `256K` Prefill | **`4,248.0 tok/s`** | **`PASS`** (commit `cb6be44` subject logged `4.17K/s` NIAH `PASS`) |
| `greedy_code` Decode | **`178.17 tok/s`** | Live RX 7900 XTX |
| True `M=1` (no-MTP) Decode | **`149.59 tok/s`** | Live RX 7900 XTX |
| Graphed `B=4+K=1` Batch | **`325.73 agg tok/s`** | **`4/4` bit-exact** |
| `8M` Context (`128K` prefill) | **`2,171.8 tok/s`** | **`PASS`** |
| First Live Ortho 2-LoRA Boot | **`3,989.7 tok/s` @ `64K`** | `Core v7 + b2_frame1 + c3b_frame2` |

### W26-2 Handover Notes (LoRA Ortho Auto-Selection & `K1s_int8` Rank Cap)

- **Ortho-clean directory auto-preference (`nefon/include/nemochonk_lora_int8.hpp`):** `resolve_adapter_weights_path()` now checks `adapter_model_ortho_clean.safetensors` before `adapter_model.safetensors` when a directory is passed (keeping `prefer_int8=true` priority for `adapter_model.int8.safetensors` first, and leaving explicit file paths unchanged).
- **`K1s_int8` Slot-1 rank cap intentionally kept at `32` (`R=160`):** `nefon/include/nemochonk_lora_k1s_pack.hpp` was **not** bumped `32 -> 64` because `nefon/include/nemochonk_v7_rdna3_kernels.cuh` and `nefon/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu` hardcode `kK1sTotalRank=160u`, `kK1sNumGroups=5u`, `kK1sPackedI32PerRow=40u` (including `s_lds` load `lane < 8u` in `k1s_int8_sudot4_kernel`), plus duplicate `R=160` constants in `nemochonk_lora_int8.hpp` and assertions in `test_lora_int8_cpu.cpp` / `test_block1d_lora_fused_cpu.cpp` / `test_v7_rdna3_*`. Use default `NEFON_LORA_INT8_DEVICE=0` (BF16 path) or mount `c3b_frame2` (`r=64`) in Slot 2 (`--lora-runtime`, cap `64`) until a coordinated `R=192` PR updates the packer, kernels, and tests together.
