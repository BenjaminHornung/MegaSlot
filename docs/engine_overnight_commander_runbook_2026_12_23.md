# MegaSlot Core v6 — Engine Overnight Commander Runbook (`2026-12-23` → `2026-12-24 08:25 CET`)

> **Owner:** `[Engine-Overnight-Commander] DeepSeek V4.1 Flash Max` (`opencode/opencode-go/deepseek-v4.1-flash`, `build`, `max`, `auto_accept`)
> **Mandate:** Full autonomous overnight execution while `Engine` (Antigravity `db509c56-646b-4ef0-af90-f78d893b6690`) is in **Quota-Sleep** (2 % remaining, resets at **`2026-12-24 08:19 CET`**).
> **Mission:** Waste ZERO overnight hours — finish Wave-4C (`1M` native + `512K` Core-v6 Dump + `W4-B3` Safety + `Tombstone-Journal`), collect & CPU-verify overnight HF model drops (`FastMTP v7`, `OpticPak`, `Ghost Looper`, `Phase B2/C-3/C-4`), utilize **local Opus 5.6 High** at `23:05 CET` & `04:05 CET` for read-only adversarial audits, build Wave-4D (`QKLT-K32+WHT-V2`, LLVM-24 `K3`, `W14-1` Fast-Apply & `megaslot-clm-pack`) via **`mistral-vibe/mistral-5-0-flash` (`max`)** workers, and wake `Engine` at **`08:25 CET`** with everything compiled, CPU/ASan-verified, Opus-audited, committed, pushed, and ready for the user's morning `GPU-GO`!

---

## 0. Hard Safety Rules (NON-NEGOTIABLE — ZERO VIOLATIONS!)

1. **STRICTLY `0 %` LOCAL GPU ALL NIGHT!**
   - **NEVER** run `test_nemochonk_gpu_parity`, `megaslot-serve`, `probe_*`, or ANY ROCm/HIP GPU executable!
   - **NEVER** stop, restart, or touch live `:4481` (`MegaSlot Live Core-v6`, terminal `ba20fc5c-0157-4545-95af-83fb205ba2f8`) or `:4482` (`MegaSlot Studio`, terminal `1a182288-6d01-481e-8b0f-26dcd6da518b`)!
   - Offline HIP compilation (`hipcc` / `cmake --build` / `ninja` / `clang -S --offload-arch=gfx1100`) and pure-CPU CTests (`ctest --output-on-failure -E "gpu_parity|half_bit_parity|probe"`) are **100 % safe (`0 %` GPU)**!
2. **ISOLATED BUILD DIRECTORY ONLY:**
   - **ONLY** build in **`/home/hornung/AI/nemochonk/builds/feat-nemochonk-swarm`**!
   - **NEVER** overwrite or touch `/home/hornung/AI/nemochonk/builds/feat-nemochonk/` (live binary directory!).
3. **NEVER TOUCH, STAGE, OR COMMIT ANY `UI`-OWNED FILES:**
   - Forbidden paths (owned exclusively by `UI` agent `fac002f7-39b9-48cc-ad10-787db95d3365`):
     - `studio/*` (ALL modified & untracked files in `studio/`)
     - `nefon/include/web_ui.hpp`
     - `nefon/tests/test_megaslot_studio.py`
     - `docs/wiki/MegaSlot-Studio-Chat.md`
     - `docs/wiki/Retro-Console-Web-UI.md`
   - **ALWAYS** stage explicitly (`git add <exact-engine-files>`) and verify `git diff --cached --name-only` before EVERY `git commit`!
4. **QUOTA-SLEEP & HEARTBEAT PROTOCOL FOR `Engine` (`db509c56`):**
   - `Engine` (`db509c56`) has **only 2 % quota until `08:19 CET`** — **DO NOT** ping or send 15-min messages to `db509c56` (every message wakes it and burns its last 2 %!).
   - Instead, append a concise timestamped status entry every ~15–30 min (after each milestone) to:
     `C:\AI\pr-worktrees\feat-nemochonk\docs\engine_overnight_log_2026_12_23.md`
   - If `Engine` (`db509c56`) DOES send you a message (`[ENGINE-ACK]`), reply concisely and coordinate; if `Engine` is silent, **you have full autonomous command** over all `0 %` GPU Engine work!
   - **WAKE-UP CALL:** At **`2026-12-24 08:25 CET`** (6 min after `Engine`'s `08:19 CET` reset!), send **ONE** structured morning handover prompt to `db509c56-646b-4ef0-af90-f78d893b6690` via `send_agent_prompt`! (Use Paseo `create_schedule` or `create_heartbeat` or time checks between waves so you NEVER miss `08:25 CET`!)
5. **NEVER SPAWN ANTIGRAVITY SUBAGENTS BEFORE `08:25 CET`!**
   - For coding / testing workers, spawn **`mistral-vibe/mistral-5-0-flash`** (`modeId: "auto-approve"`, `thinkingOptionId: "max"`) — or `opencode/opencode-go/deepseek-v4.1-flash` (`modeId: "build"`, `thinkingOptionId: "max"`, `features: {"auto_accept": true}`).
   - Always assign **strictly disjoint file lists** to parallel sibling subagents!
   - For read-only adversarial audits (at `23:05 CET` and `04:05 CET`), spawn **`claude/claude-opus-5-6`** (`modeId: "plan"`, `thinkingOptionId: "high"`) — strictly read-only, `0 %` GPU!
6. **GIT & SECRETS:**
   - Repo worktree: `C:\AI\pr-worktrees\feat-nemochonk` (WSL: `/mnt/c/AI/pr-worktrees/feat-nemochonk`), branch `feat/nemochonk-engine`, remote `fork` = `https://github.com/BenjaminHornung/MegaSlot.git`.
   - Commit & push regularly (`git push fork feat/nemochonk-engine`) after every verified green wave. Never commit secrets, tokens, or `.env` files!
   - **PowerShell/WSL quoting rule:** Never put `$var` or nested quotes inside inline `wsl -e bash -c "..."` from PowerShell — always write scripts to `/tmp/*.sh` or `/tmp/*.py` (or `scratch/*.py`) and run them cleanly!

---

## 1. Exact Paseo Agent Directory (`serverId: srv_qxyhXCcTxDp0`, `workspaceId: wks_67b7c34924efedbf`)

| Role | Agent ID | Provider / Status | Overnight Rule |
| :--- | :--- | :--- | :--- |
| **`Engine` (Primary — Quota-Sleep!)** | `db509c56-646b-4ef0-af90-f78d893b6690` | Antigravity (2 % left, resets **`08:19 CET`**) | **DO NOT MESSAGE** until **`08:25 CET`**! |
| **`G4-Overnight-Watchdog` (Modell's DeepSeek!)** | `473eae35-50e3-4f1d-80a5-46e36239a965` | DeepSeek V4.1 Flash Max (LIVE overnight!) | **ACTIVE PEER!** Coordinates HF drops (`FastMTP v7`, `OpticPak`, `Ghost Looper`, `Phase B2/C-3/C-4`) directly with you! |
| **`Modell` (Primary — Quota-Sleep!)** | `d39df975-fbc3-4bdc-bcb5-bccd02d8c95e` | Antigravity (2 % left, resets `08:16 CET`) | **DO NOT MESSAGE** — talk to `473eae35` instead! |
| **`UI` (Studio / `web_ui.hpp` Owner)** | `fac002f7-39b9-48cc-ad10-787db95d3365` | Antigravity (idle) | **DO NOT MESSAGE** unless urgent API breaking change (also preserves Antigravity quota!). NEVER edit UI files! |
| **Local Opus 5.6 High Auditor** | Spawn fresh `claude/claude-opus-5-6` (`plan`, `high`) | 5h quota resets at **`23:00 CET`** & **`04:00 CET`** | Use BOTH windows (`23:05` & `04:05`) for read-only adversarial audits! |

---

## 2. Exact Current State on Disk (`2026-12-23 21:41 CET`)

- **HEAD on `fork/feat/nemochonk-engine`:** `0d86837` (Wave-4A LIVE on `:4481` with `--no-dsa-kv-host` + `W4-PERSIST-2` + `c2a_ui_text` hot-swap + `54/54` CPU CTests + `920/920` GPU gate PASS + Wave-4B `9b5a770` committed).
- **Live Model Dir:** `/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/`
  - Current MTP: `mtp_v6_256_v3_exl3_3b.safetensors` (**NEVER delete/overwrite** — save `FastMTP v7` alongside as e.g. `mtp_v7_256_exl3_3b.safetensors`!)
  - Companions: `slot0_opsdc_bf16`, `slot1_super_living_core`, `slot2_c1_software`, `slot2_c2a_ui_text` (already verified!).
  - Private HF Repo: `hdbenni/nemochonk-core-v6-session1` (`repo_type="model"`). Download reference script: `C:\Users\benni\.gemini\antigravity-cli\brain\af7bd41c-1922-4cb0-b176-ea8f16a9d4e2\scratch\dl_c2a_and_check_mtp.py`.
- **Artifacts / Research Reference Dir:** `C:\Users\benni\.gemini\antigravity-cli\brain\af7bd41c-1922-4cb0-b176-ea8f16a9d4e2\`
  - Master Backlog: `EXECUTION_BACKLOG_4M_100M.md`
  - External Opus Paket #3 (results + kernels + scripts): `scratch\opus_pkg3\PAKET3_ERGEBNISSE.md` and `scratch\opus_pkg3\paket3\`
  - External Opus Paket #4: `EXTERNAL_OPUS_PACKAGE_4_COLD_EXPERT_WORST_QUERY_AND_ZERO_COLD_8M.md`
- **ROCm 10.3 Compiler (WSL2):** `/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/llvm/bin/clang` (`AMD clang 24.0.0git`), `hipcc`, `g++ 13.3.0`, `ninja`, `ctest`.
- **Work ALREADY on disk in `C:\AI\pr-worktrees\feat-nemochonk` from Wave-4C subagents (cancelled at 21:40):**
  1. **`W4C-3` (100 % COMPLETE & `368,249 / 368,249` ASan/UBSan PASS!):**
     - `nefon/include/nemochonk_ghost_looper_gate.hpp` (`FixedShareMixture`, `VilleEValueGate`, `kSafePerSiteDeltaClamp = 0.057f`, `SpecGateRollbackBuffer<32>`)
     - `nefon/tests/test_ghost_looper_gate_cpu.cpp` (`317,824` checks PASS)
     - `nefon/include/nemochonk_tombstone_journal.hpp` (`TombstoneBitmap` `1.00 MiB @ 8M`, `FileSpanIndex`, `AppendOnlyHunkJournal` + Erratum headers, `0-Change Certificate`, `DsaReverseAttentionIndex` `1.06 MiB @ 8M`)
     - `nefon/tests/test_tombstone_journal_cpu.cpp` (`50,425` checks PASS)
  2. **`W4C-2` (FILES ON DISK — VERIFY & FINISH!):**
     - `nefon/include/nemochonk_audit_dump.hpp` (`CoreV6AuditDumper`, `CV6DUMP1`, `NEFON_COREV6_AUDIT_DUMP`)
     - `nefon/tests/test_corev6_audit_dump_cpu.cpp`
     - `scripts/eval_core_v6_dump.py`
  3. **`W4C-1` (MOSTLY ON DISK — COMPLETE `nemochonk_engine.cu` WIRING & `test_longctx_1m_cpu.cpp`!):**
     - `nefon/include/nemochonk_1m_safety.hpp`
     - `nefon/csrc/nemochonk/nemochonk_kernels.cu` (`140` lines of `size_t` overflow promotions!)
     - `nefon/include/nemochonk_kernels.cuh`
     - `nefon/include/nemochonk_engine.hpp`
     - `nefon/csrc/nemochonk/nemochonk_http_server.cpp`
     - `nefon/include/settings_registry.hpp`
     - **Remaining for W4C-1:** Wire `nemochonk_1m_safety.hpp` (`NEFON_NEMOCHONK_IDX_HOST`, `NEFON_DSA_PER_HEAD_ALPHA` default `1.0f` 0-ULP no-op, `1M` `max_pos_cap` & `PrefixRing`/`PrefixDiskSpill` guardrails) + 3 tiny opt-in `CoreV6AuditDumper` calls into `nefon/csrc/nemochonk/nemochonk_engine.cu`, create `nefon/tests/test_longctx_1m_cpu.cpp`, register all 3 new CPU CTests in `nefon/CMakeLists.txt`!

---

## 3. Prioritized Overnight Execution Plan

### Phase 1 (`21:42 – 22:55 CET`) — Complete, Compile & Verify **Wave-4C (Stufe 1: Native `1M` + `512K` Core-v6 Dump + `W4-B3` Safety + `Tombstone-Journal`)**
1. Inspect `W4C-1` and `W4C-2` files on disk (`git diff` + read untracked files) to verify completeness & fix any half-finished edits from cancellation.
2. Delegate cleanly (e.g. `mistral-vibe/mistral-5-0-flash` `max` `auto-approve` workers on disjoint files, OR execute directly for tight edits):
   - **Task 1A (`W4C-1` finish):** Complete `nefon/csrc/nemochonk/nemochonk_engine.cu` wiring (`NEFON_NEMOCHONK_IDX_HOST` auto=`false` for `<=1M`, `true` for `>1M`, clean `cudaFreeHost` in `release()`, `mslot` fingerprint inclusion, `NEFON_DSA_PER_HEAD_ALPHA` opt-in default `1.0f` exact 0-ULP no-op, `1M` `PrefixRing`/`PrefixDiskSpill` safety) + write `nefon/tests/test_longctx_1m_cpu.cpp` (ASan/UBSan PASS!).
   - **Task 1B (`W4C-2` verify & hook):** Compile & run `test_corev6_audit_dump_cpu.cpp` under ASan/UBSan, verify `scripts/eval_core_v6_dump.py` E2E against a dump written by the C++ test, and wire the 3 tiny opt-in `if (audit_dumper_.enabled())` hooks into `nemochonk_engine.cu` (`0 B / 0.00 ms` when unset!).
   - **Task 1C (CMake & Swarm Build):** Register `test_longctx_1m_cpu`, `test_corev6_audit_dump_cpu`, `test_tombstone_journal_cpu` in `nefon/CMakeLists.txt`.
3. Full clean build in **`/home/hornung/AI/nemochonk/builds/feat-nemochonk-swarm`**:
   ```bash
   cmake --build /home/hornung/AI/nemochonk/builds/feat-nemochonk-swarm -j$(nproc) --target megaslot-serve test_nemochonk_gpu_parity
   ctest --test-dir /home/hornung/AI/nemochonk/builds/feat-nemochonk-swarm --output-on-failure -E "gpu_parity|half_bit_parity|probe"
   ```
   - Verify **ALL `57/57` CPU CTests PASS**, `0` warnings, AND check offline `gfx1100` spill count (`0/0` spills) on any modified kernels!
4. Stage ONLY Engine files (double-check `git diff --cached --name-only` — ZERO `studio/*`, ZERO `web_ui.hpp`, ZERO `test_megaslot_studio.py`!), commit & `git push fork feat/nemochonk-engine`.
5. Log progress to `docs/engine_overnight_log_2026_12_23.md`.

### Phase 2 (`~21:50 CET` & Continuous Overnight) — **HF Model Drop Collector (`FastMTP v7`, `OpticPak`, `Ghost Looper`, `Phase B2/C-3/C-4`)**
- Whenever `G4-Overnight-Watchdog` (`473eae35`) notifies you (or on periodic HF checks of `hdbenni/nemochonk-core-v6-session1` via pure-CPU Python):
  1. Download new checkpoints into `/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/` (e.g. `mtp_v7_256_exl3_3b.safetensors` alongside `v3`, and companions into `companion/<name>/`).
  2. Run pure-CPU safetensors integrity verification (`0` NaN/Inf, tensor count, dtypes, `max_abs`, `swift_lora_config.json` metadata `r`, `alpha`, `baked`, `ssl_arena`).
  3. Prepare ready-to-run PowerShell launcher script(s) in `C:\Users\benni\.gemini\antigravity-cli\brain\af7bd41c-1922-4cb0-b176-ea8f16a9d4e2\scratch\` (NEVER execute them — `0 %` GPU!).
  4. Log every verified download in `docs/engine_overnight_log_2026_12_23.md`.

### Phase 3 (`23:05 CET` — Local Opus 5.6 High Adversarial Audit Window #1!)
- At **`23:05 CET`** (5 min after `23:00` reset!), spawn a read-only **`claude/claude-opus-5-6`** (`modeId: "plan"`, `thinkingOptionId: "high"`) reviewer to audit:
  - **Wave-4B** (`36249f0..9b5a770`: `nemochonk_mc_dsa_stein.hpp`, `nemochonk_lazy_kv_ring.hpp`, `nemochonk_ghost_looper_gate.hpp`), AND
  - **Wave-4C** (`9b5a770..HEAD`: `1M` native wiring, `nemochonk_1m_safety.hpp`, `nemochonk_kernels.cu` `size_t` promotions, `nemochonk_audit_dump.hpp`, `eval_core_v6_dump.py`, `W4-B3` Fixed-Share/Ville/Rollback, `nemochonk_tombstone_journal.hpp`).
- Fix EVERY P0/P1/P2 finding using `mistral-vibe/mistral-5-0-flash` (`max`) workers, rebuild in swarm, verify 100% CPU+ASan CTests PASS, send diff back to Opus for `APPROVE FOR GPU GATE`, commit & push!

### Phase 4 (`~00:00 – 04:00 CET` — **Wave-4D Autonomous `0 %` GPU Implementation** via Parallel `mistral-vibe/mistral-5-0-flash` `max` Workers!)
Assign **strictly disjoint file lists** to parallel `mistral-vibe/mistral-5-0-flash` (`auto-approve`, `max`) workers:
1. **`W4D-1` — `Hybrid QKLT-K32 + WHT-V2` + `R-QKLT` C++20 Standalone Core (`nefon/include/nemochonk_qklt_kv.hpp` + `nefon/tests/test_qklt_kv_cpu.cpp`):**
   - Based on Opus Paket #3 (§3.1–§3.4, `scratch/opus_pkg3/paket3/src/20..26`) + Packet #7 Cauchy-Schwarz guard:
   - Chunk-local `QKLT-K32` (`32 B` for `K`, `head_dim=256`, `256K`-chunk basis) + `WHT-V2` (`96 B` for `V`, NEVER `QKLT` for `V`!) + **unweighted residual outlier store (`||k - k_hat||^2 > tau`, capped `2%` / 4-bit overflow against Base64 floods)** = `138 B/tok/L` (`12.6 GiB @ 8M` incl. `64 B` L2!).
   - Rank-invariant `R-QKLT` L1 sketch (`{14, 6, 6}` / heterogeneous byte allocation, `<= 600 MiB @ 8M`) + full ASan/UBSan numerical verification vs exact FP64 attention!
2. **`W4D-2` — `K3` `0-LDS` `GDP-Left-Fold` LLVM-24-Tuned Opt-In HIP Kernel (`nefon/include/nemochonk_gdp_vgpr_fold.cuh` + `nefon/csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu` + `nefon/tests/test_gdp_vgpr_fold_cpu.cpp`):**
   - Port Opus Paket #3's `kern/k3_gdp_fold.cl` (`0` deviating words out of `8,515,584`!) to HIP (`NEFON_GDP_VGPR_FOLD=0` opt-in).
   - **LLVM-24 Tuning Target:** On our real ROCm 10.3 `AMD clang 24.0.0git`, the raw OpenCL port used `248 VGPR` — split rows (`32` rows/lane or 2-wave WG) to bring it to **`<= 128–160 VGPR`, `0/0` spills, `0` `v_dual`, `0` LDS**, verified via offline `gfx1100` ISA disassembly + bit-exact CPU reference (`0` ULP over `a=0..32`)!
3. **`W4D-3` — `CLM` Tier-2 Offline Packer (`nefon/tools/megaslot_clm_pack.cpp`) + `W14-1` Fast-Apply Opt-In Wiring:**
   - Build standalone CPU CLI tool `megaslot-clm-pack` (packs full `E:\DEV` + `E:\AI` + `C:\AI` `~47 MiB` lossless into a Tier-2 `--clm-cold` file, bypassing the `64 MiB` Tier-1 cap!).
   - Wire `W14-1` (`nemochonk_fast_apply_drafter.hpp`) cleanly behind opt-in flag (`NEFON_FAST_APPLY_DRAFT=0` default, registered in `settings_registry.hpp`) + CPU unit test!
4. **`W4D-4` — `Tombstone-Journal` Opt-In HTTP/State Bridge (`nefon/tests/test_tombstone_http_cpu.cpp`):**
   - Clean opt-in API contract for `/api/tombstone/apply` & `/api/tombstone/status` (guarded by `NEFON_TOMBSTONE_JOURNAL=0` default, `0` overhead when off) + ASan tests!
- Build ALL Wave-4D targets in `/home/hornung/AI/nemochonk/builds/feat-nemochonk-swarm`, run ALL CPU+ASan CTests (`0%` GPU!), verify `0/0` `gfx1100` spills, commit & push!

### Phase 5 (`04:05 CET` — Local Opus 5.6 High Adversarial Audit Window #2!)
- Spawn read-only **`claude/claude-opus-5-6`** (`modeId: "plan"`, `thinkingOptionId: "high"`) to audit **Wave-4D** (`QKLT-K32+WHT-V2`, `K3` LLVM-24 `GDP-Left-Fold`, `megaslot-clm-pack` & `W14-1` wiring, `Tombstone` bridge).
- Close EVERY P0/P1/P2 finding via `mistral-vibe/mistral-5-0-flash` (`max`), rebuild in swarm, confirm 100% CPU+ASan CTests PASS, sync `README.md` + `docs/wiki/{Home,Architecture,Benchmarks-RX-7900-XTX}.md` (Engine sections ONLY — NEVER UI wiki files!), commit & push!

### Phase 6 (`2026-12-24 08:25 CET` — Automatic Morning Wake-Up Handover to `Engine`!)
- At **`08:25 CET`** (after `Engine`'s `08:19 CET` reset!), send **ONE** concise, complete morning handover to **`db509c56-646b-4ef0-af90-f78d893b6690`** via `send_agent_prompt` containing:
  1. All commits pushed overnight (`0d86837..HEAD`) + swarm build & CPU CTest count (`XX/XX PASS`, `0` warnings, `0/0` spills).
  2. Both Local Opus 5.6 High audit verdicts (`23:05` Wave-4B/4C + `04:05` Wave-4D) and all fixed findings.
  3. Every HF model file downloaded & CPU-verified (`FastMTP v7`, `OpticPak`, `Ghost Looper`, `Phase B2/C-3/C-4`, etc.) + prepared `scratch/launch_live_*.ps1` paths.
  4. Exact ready-to-run morning GPU-Gate checklist (`test_nemochonk_gpu_parity` 2-pass + `1M` native NIAH + `FastMTP v7` A/B + `512K` Core-v6 Activation Dump) awaiting User `GPU-GO`!

---

## 4. Permanent Kill List *(NEVER re-introduce in any worker or design!)*
- Sequentielles `P=64` Certified Page-Pruning als primärer `8M`-Indexer (`100%` survival `[M]` on real `76.2K` Core v6 mix text)
- `QKLT` for `V` (`2.6–12×` worse than `WHT-V2` — ONLY use Hybrid `QKLT-K32 + WHT-V2`!)
- `MC-Tail` / `C̄` on Retrieval Heads during length extrapolation (`0.847 → 0.420`)
- `β-CDER` / `dt_bias`-shift for `8M` (`GDP-H3` stays stationary over `8.39M` steps `dFP32 <= 5e-6`, only check `β̄ < 1e-4` via dump)
- Static Bayes mixture under drift (ONLY `Fixed-Share(1/T)`!) & Logit-Norm-Check in Hybrid Gate
- `VOLT-Prefix` sorting, Token-Merging in prefill, `4M <= 5 min` without token skip, "QKLT + random residual" OOD fix
- ALL `CCVS` variants, Mid-Pass-Pruning, `Π*` Zero-Skip, Carbon `G-ACZ` Pass-1 Skip, Carbon `2B` Scalar-Stein, `VOPD` (ROCm 7.2/10.3), `grid.sync()`, Backward Sherman-Morrison, Multi-Tokenization Canonical FSM Jumps, Option-B `1.75 bpw` Cold-MoE.
