# RX 7900 XTX & Single-GPU Benchmarks

All NemoChonk-95B measurements below ran sequentially and uncontended on a **single desktop PC**:
- **GPU:** 1× AMD Radeon RX 7900 XTX 24 GB GDDR6 (`gfx1100`, ROCm 10.3, `--vram-arena-mib 23300`)
- **Host RAM:** 64 GB DDR5 *(47–64 GiB addressable under WSL2)*
- **Model:** `Swift-NemoChonk-95B-v5-EXL3` (`12,752/12,752` experts `100.0%` VRAM-resident, `19.81 GiB`, `kvarn-k4v2`, `max_ctx=262144`, `mtp_draft_k=3`, `verify_k_max=6`)

---

## 1. Sprint A / B / C Before-vs-After Silicon Progression (`1× RX 7900 XTX`)

Every number below was measured live on physical **RX 7900 XTX (`gfx1100`)** hardware across **Baseline (`b680a50`)**, **Sprint A (`5856ca7`)**, **Sprint B (`fffc1c0`)**, and **Sprint C** *(incl. P0 SSE-capture fix, `10 Hz` coalescing, and Gate 7 re-test)*:

### A. Prefill, Spill, Restore, Parking & Checkpoint Ladder

| Metric / Workload | Baseline (`b680a50`) | Sprint A (`5856ca7`) | Sprint B (`fffc1c0`) | Best Δ vs. Baseline |
|---|---:|---:|---:|---:|
| **64K Cold Prefill** (`[prefill-prof]`, DSA phase) | `21.16 s` (`3,028 t/s`, DSA `4.71 s`) | `20.99 s` (`3,053 t/s`, Gate-2 `20.50 s`) | **`19.72 s` (`3,241 t/s`, DSA `3.16 s`)** | **`-6.8%` total · `-32.9%` DSA** |
| **252K Cold Prefill** (`[prefill-prof]`, DSA phase) | `95.31 s` (`2,623 t/s`, DSA `32.63 s`) | `93.49 s` (`2,674 t/s`, `-1.81 s`) | **`89.06 s` (`2,798 t/s`, DSA `27.02 s`)** | **`-6.5%` total · `-17.2%` DSA** |
| **64K Cold Write-Through Spill Penalty** | `+1,725.0 ms` (`+8.12%`) | — | **`≈ 0 ms`** (`19.62 s` spill ON, `-142 ms` vs Arm A; **`0` mid-decode `.st` flushes**) | **`-100%` penalty** |
| **64K Cold-Restart 8-Thread NVMe Restore** | `838.0 ms` (`810.3 ms` server) | — | **`589.4 ms`** (`615.7 ms` wall TTFT, `.sess` loaded) | **`-29.7%`** |
| **Whole-Session SSD Cache Trim** *(40,000 entries, CPU)* | `36,000 ms` | — | **`276 ms`** (`583 ms` incl. dir scan, `<dir>/sessions/*.sess`) | **`>100×` faster** |
| **64K Guest Return TTFT** (`A → 1.3K Guest → A`) | `289.5 ms` (`269.6 ms` server) | — | **`85.6 ms`** (`111.7 ms` wall, bit-exact greedy parity) | **`-70.4%` (`3.38×` faster)** |
| **120K Guest Return TTFT** (`A → 1.3K Guest → A`) | `511.0 ms` (`477.4 ms` server) | — | **`79.6 ms`** (`116.4 ms` wall, **O(1)**, bit-exact parity) | **`-84.4%` (`6.42×` faster)** |
| **32K `A ↔ 32K B` Switch** *(8K shared system)* | — | — | `A: 112.7 ms` / `B: 114.0 ms` (`31,744` cached) | `~113 ms` switch |
| **8K Prefill Ladder Mid-Edit Recovery** (`@50K / 64K`) | `19.37 s` *(full re-prefill)* | — | **`4.67 s`** (`49,152/63,810 = 77.0%` cached, needles PASS) | **`-75.9%` (`4.14×` faster)** |
| **Preemptible `/api/warm` Yield** | `~20,000 ms` *(blocking)* | — | **`40.5 ms`** (`HTTP 409`, real request TTFT `88.6 ms`) | **`494×` faster** |

> **A/B Note — `MEGASLOT_DSA_IDX_SPLIT_HIST`:** Tested head-to-head in Sprint B (`340/340` GPU parity in both arms). Default **`SPLIT_HIST=0`** is faster on RX 7900 XTX at both **64K** (`19,765 ms` vs `19,833 ms`, `-68.0 ms`) and **252K** (`89,256 ms` vs `90,795 ms`, **`-1,543.6 ms` / `-1.73%`**).

> **Parity & Aperture Note:** Sprint B `test_nemochonk_gpu_parity` passed **`340/340`** (`0` failures) in both `SPLIT_HIST=0` and `=1`, and Patch-0001 WSL2 aperture stress passed **`40/40`** (`0` faults across `KV_HOST={0,1} × Decensor={off,on}`). Daily decode with `PrefixRing` + spill ON measured `177.35 tok/s` mean at baseline (`185.47` / `169.24`) vs. `164.3 tok/s` on Sprint B's two prompts (`avg_acc=0.625/0.717`, `0` mid-decode `.st` flushes).

### B. Security, Multi-Turn Agents, Live UI v4.1, Speculative Scaling & Telemetry (Sprints A & C)

| Capability / Gate | Before / Unoptimized | After / Verified on Silicon | Sprint / Verdict |
|---|---|---|---|
| **Claude Code `/v1/messages` Multi-Turn Cache** *(rotating `x-anthropic-billing-header`)* | T1 cold: `6,098.9 ms` (`0.0%` hit) | T2–T4: **`98.96% / 98.25% / 99.01%`** hit rate (`161.3–167.1 ms` TTFT) | **Sprint A · `37×` faster** |
| **Live 64K Prefill Cancellation** *(25 / 50 / 75%)* | Non-cancellable / blocking | **`71.7 / 70.5 / 54.5 ms`** abort, `health=200`, `100%` bit-exact greedy parity | **Sprint A · PASS** |
| **Anti-Smuggling & DNS-Rebinding Guards** | Permissive `*` CORS / open sockets | **`6/6` HTTP checks PASS** (`403` bad Host/Origin), `8`-case split-TCP `smuggled_hits=0` | **Sprint A · PASS** |
| **Live Prefill Telemetry & `spec_accept_pct`** | Static / post-turn only | **`46` monotonic samples** (`2.5% → 98.7%`, ETA `78.2 → 1.2 s`), `12` mid-stream `spec_accept` (`<=100%`) | **Sprint A · PASS** |
| **`/v1/messages` Tool Calling & `preserve_thinking`** | Unverified billing header | **`6/6` tool/abstention PASS**; `preserve_thinking=true` default (`false` strips `20–36` tok) | **Sprint A · PASS** |
| **`GPU SILICON LIVE` Telemetry (`adl_bridge`)** | Idle: `0%`, `0 MHz`, `4–7 W`, `0 RPM` | Peak active: **`100%`**, **`2,560–3,001 MHz` SCLK**, `2,487 MHz` MCLK, **`374–376 W`**, `46–58 / 58–76 / 68–79 °C` (`Edge/Hotspot/VRAM`), `751–763 RPM`, age `576–740 ms` | **Sprint C · PASS (10/10)** |
| **`PREFIX_BUST` X-Ray & Latched Breakers** | Opaque cache miss | Exact `first_diff=4,294`, `before`/`after` snippets, `lost_s=5.68 s`, breaker `warn` *(alerts `>32K` or `>=10 s`)*, latched across guest, cleared on hit | **Sprint C · PASS** |
| **Live CRT Intervention (`turn_seq` CAS)** | Wait for full generation | **`FORCE </THINK>`: `41.3–43.6 ms`** · **`ABORT`: `73.5 ms`** · stale turn **`409`** | **Sprint C · PASS** |
| **`/api/ui-snapshot` Delta & 4-Viewer SSE Cap** | `32,132 B` (`/api/live-session`) · `39,850 B` (full snapshot) | `?since_seq=` delta: **`12,041 B`** (**`-62.5%` / `-69.8%`**); **`4× 200`**, `5th → 503` | **Sprint C · PASS** |
| **SSE `10 Hz` Coalesced Overhead** *(2 open UI tabs, ID-matched)* | Pre-fix: `+0.57%` (`T1`) / `+2.01%` (`T2 Warm`) | **`+0.42%` @ `T1` (`215.88 → 214.97 t/s`)** · **`-0.18%` noise floor @ `T2 Warm` (`498.48 → 499.38 t/s`)** | **Sprint C Re-Test · PASS** |
| **P0 Fix: SSE + `hipStreamBeginCapture()`** | Pre-fix: `6/6` capture failures | **`6/6` fresh pre-inference live SSE captures (`0` HIP errors)**, `0` unknown flag warnings (`251` registered) | **Sprint C Re-Test · PASS** |
| **Live `POST /api/config` Speed Scaling** *(bit-exact `T0==T1==T2`)* | `T0 (M=1)`: `141.9 t/s` (`0%` spec) | `T1 (FastMTP)`: **`200.0 t/s` (`1.41×`)** → `T2 Cold`: `206.0 t/s` → **`T2 Warm (.clm)`: `394.4 t/s` (`2.78×`, `clm 92.7%`)** | **Sprint C · PASS** |
| **SSD Cache Limit UI + One-Way `LOCK RO` + Ledger** | Boot-only config | Preview `limit=0 → 400`, `limit=1 → 200` (`331.5 MB`, `5` sessions), apply **`23.1 ms`**, `settings.json` saved; `LOCK RO` → `403` on harvest & unlock; Ledger tracks `4` clients (`20` turns, `10.73 s` prefix + `21.68 s` spec saved) | **Sprint C · PASS** |
| **Workspace `.clm` Hunk Ingest** *(1,536 tok, `rev1`/`rev2`)* | `T2-Cold`: `237.8 t/s` (`66.3%` spec, `clm_acc=7`) | **`T2-Ingest`: `427.6 t/s`** (**`1.80×`** vs cold, **`3.02×`** vs `T0 141.5 t/s`, `90.6%` spec, `clm_acc=50`); `rev2` `replaced_delta=1,936`, `residual_delta=0` | **Sprint C · PASS** |
| **Clean `SIGTERM` Shutdown w/ Active SSE** | — | **`1,636.2 ms`** exit `0` (`11,943` CLM entries saved; prior run `1,115 ms` / `23,012` entries), no `SIGKILL` | **Sprint C Re-Test · PASS** |
| **`EffortLog` (`append` vs `exact`)** | — | `exact` **`4/4` PASS** vs `append` `2/4` (`none→high` regression) | **Keep `exact` default** |
| **`MEGASLOT_GUEST_PREEMPT=1`** *(removed / disabled)* | Non-preemptive guest queue | Earlier prototype achieved `67–185 ms` guest TTFT, **parity FAIL** (`0/7` main exact + `3/3` `300`-tok guest diverged under `T1`) and audit found concurrent-GPU hazards; unsafe mid-decode bypass removed, `X-MegaSlot-Priority: high` now routes safely via `TurnGate::Priority::High` | **Disabled pending redesign** |

---

## 1b. Pillars #1–#4 & MegaSlot Studio Live RX 7900 XTX Verification

Measured directly on **1× AMD Radeon RX 7900 XTX 24 GB (`gfx1100`, ROCm 10.3)**:

| Pillar / Gate | Metric / Scenario | Verified Result | Notes / Defaults |
| :--- | :--- | :--- | :--- |
| **Pillar #1: `TurboChip v3` A/B** | Legacy `MTP_CHAIN_K` vs. predicated `v3` (`4` fused kernels + `[mtp-prof]`) | Legacy **`200.94 / 208.56 wtd tok/s`** vs. `v3` `194.32 / 202.25 wtd tok/s` | `NEFON_TURBOCHIP_V3=0` & `NEFON_NEMOCHONK_SPEC_ALWAYS_D0=0` kept opt-in |
| **Pillar #2: `.mslot` Fast Boot** | Cold Safetensors → Warm `.mslot` (`verify=0`) | **`44.13 s` → `5.29–6.84 s`** (**`6.46×–8.35×`**) | `2.22–3.41 s` GPU restore @ `6.9–10.7 GB/s`, **`4/4` bit-exact SHA-256 parity** |
| **Pillar #2: `.mslot` + PrefixRing** | `+PrefixRing 8G / Spill 16G` warm console boot | **`6.21 s`** (**`7.10×`** vs. `44.13 s`) | Currently bypassed when `--lora-slot0`, `--lora-slot1`, or `--lora-runtime` is active |
| **Pillar #2: Big↔Big Switching** | `35K↔35K` interactive switch | **`98.9–256.3 ms`** (**`42×–108×`** faster) | **`99.9%`** cache hit, **`6/6`** needles PASS |
| **Pillar #2: Big↔Big Switching** | `71K↔71K` interactive switch | **`101.3–411.7 ms`** (**`54×–222×`** faster) | **`100.0%`** cache hit, **`6/6`** needles PASS |
| **Studio: Zero-Cache-Break Effort** | 7-turn `HIGH → MAX → PERSIST → NONE → MAX → LOW → HIGH` (`Core v6`) | **`96.7%–99.6%`** prefix cache hit | `cap` + Token-`34` `-inf` mask: **exact `0` think tokens on `NONE`** |
| **Studio: Byte-Exact `[BRANCH]`** | Turn 1 of newly branched chat (`Core v6`) | **`99.0%`** prefix cache hit | Shares prefix checkpoints automatically; `[REWIND]` protects shared memories via `origin_message_id` |
| **Studio: Stage M3 T4 Retrieval Gate** | Frozen 120-query suite (pure stdlib Phase 1 `Seeder`s) | **`97.50%`** Overall (`117/120`) | **`100.0%`** Mono · **`95.0%`** DE↔EN (`57/60`) · `< 2.5 ms` CPU verifier |

### Full Verification Test Matrix (`0` Failures)

| Test Suite | Result | Scope |
| :--- | :---: | :--- |
| C++ CPU CTests | **`34/34` PASS** | `.mslot`, `TurboChip v3` CPU, Pillar #3 & M1, hardening & UX |
| RX 7900 XTX GPU Parity | **`365/365` PASS** | Full NemoChonk & kernel silicon parity (`gfx1100`) |
| MegaSlot Studio + Playwright | **`28/28` PASS** | Offline CSP, rich-text + ` ```chart `, rewind/branch, memories, HUD |
| Stage M3 Compaction & Taint | **`15/15` PASS** | 6-step APEC verifier, CAS+Rebase, 5-level taint anti-laundering, redaction |
| PowerShell Tooling | **`7/7` PASS** | `scripts/start_megaslot.ps1` & `scripts/megaslot_clm_sync.py` |
| Live RX 7900 XTX (`Core v6`) + Playwright E2E | **`8/8` PASS** | End-to-end effort, branch, tools, telemetry & console checks |

---

## 1c. `Core v6` + `FastMTP-v6-256 v3`, Wave 2 & `Phase B1 Slot 1` Live Silicon Verification `[M]`

Measured live on **1× AMD Radeon RX 7900 XTX 24 GB (`gfx1100`, WSL2 ROCm 10.3)**, deployed on `:4481`:
- **VRAM Residency (`23.70 / 24.52 GiB` total):** `10,112 / 10,112` routed experts (`9,856` trunk + `256` MTP) `100.0%` VRAM-resident in **`19.52 GiB`** (`0` RAM/NVMe misses, `0.0 GiB` DMA), plus `Slot 0` (`110.76 MiB`), `Slot 1` (`Phase B1 Super-Living-Core`, `r=32`, `55.38 MiB` EMA BF16, SSL-orthogonal), `Slot 2` (`code_debug`, `27.69 MiB`), Decensor (`288 KiB`), and fixed **`8 MiB`** `StreamIndex` score buffer.

### A. `Core v6` Base Decode Throughput (`Slot 0 a0=0.0`, `evict=OFF`, `temp=0.0`, `effort=low`)

| Workload | Base (`a0=0.0`) | Pre-Wave-2 `Slot 0` (`a0=1.0`) | Notes |
| :--- | :---: | :---: | :--- |
| **Code** | **`325.6 tok/s`** (`74.4%` acc, `avg_acc=3.52`) | `202.9 tok/s` (`18.36 ms/step`, `72.0%` acc, `avg_acc=2.84`) | `temp=0.0`, `effort=low` |
| **German** | **`199.8 tok/s`** (`10.86 ms/step`, `52.3%` acc, `avg_acc=1.38`) | `122.5 tok/s` (`44.2%` acc, `avg_acc=1.09`) | `temp=0.0`, `effort=low` |
| **Math** | **`443.9 tok/s`** (`avg_acc=5.25` warm CLM) | `169.3 tok/s` (`avg_acc=2.39`) | Warm `.clm` |

### B. Live Wave 2 + `Phase B1 Slot 1` Co-Active 3-Slot LoRA (`[M]`)

Configuration: **P2-B Fused 3-Slot LoRA=ON** + **`EVICT v3=ON`** + **`Block 3A Exact Union Verify=ON`** (`23.70 / 24.52 GiB` total VRAM, `100.0%` expert residency, `Slot 0` `110.76 MiB` + `Slot 1` `55.38 MiB` + `Slot 2` `27.69 MiB`):

| Workload | Measured Live `[M]` (`Slot 0 + Slot 1` / 3-Slot) | `Slot 0` Alone vs. Pre-Wave-2 | Notes |
| :--- | :---: | :---: | :--- |
| **`18.6K` NIAH (`in=18,639`)** | **`106.1 tok/s`** (`22.12 ms/real-step`, `spec_avg=1.47`) | **`20.01 ms/real-step`** vs. `22.9–25.7 ms/step` | Prefill **`2,607 tok/s`**, **Needle PASS** |
| **Short Math (`temp=0.0`, `effort=low`)** | **`149.6 tok/s`** (`19.64 ms/real-step`) | — | `Slot 0 + Slot 1` co-active |
| **Short Code (`temp=0.0`, `effort=low`)** | **`126.3 tok/s`** (`18.43 ms/real-step`) | **`14.95 ms/real-step`** vs. `18.36 ms/step` | `Slot 0 + Slot 1` co-active |
| **Short DE (`temp=0.0`, `effort=low`)** | **`91.0 tok/s`** (`15.44 ms/real-step`) | — | `Slot 0 + Slot 1` co-active |
| **`/api/warm` (`P1-1`)** | **`0.08 s`** | — | Warm cache path |
| **Persistent Mode (`seq=8` + `seq=27` fixes)** | **`0` leak** | — | Post-think latch verified live |

> **Honest Launch-Latency Bottleneck & Block-1B A/B `[M]`:** Pre-Wave-2 active Slot 0 (`152` targets × 2 stages = **`304` serialized HIP launches**) cost **`~5.8 ms/step`** on `gfx1100` due to wave-drain launch latency (`~18 µs/launch`, **not** HBM bandwidth). **P2-B** vertical 3-slot fusion (`912 → 304` nodes) cut `Slot 0` step time immediately (`18.36 → 14.95 ms/real-step` short Code; `22.9–25.7 → 20.01 ms/real-step` `18.6K` NIAH). Testing single-pass **Block-1B (`NEFON_LORA_SINGLE_PASS=1`)** on real RX 7900 XTX silicon **regressed to `33.06 ms/step`** because 1–4 CTAs/target under-occupied `gfx1100`'s 96 CUs — so `NEFON_LORA_SINGLE_PASS` is defaulted to **`0` (opt-in)** and superseded by 2-stage **Block-1C (`NEFON_LORA_QKV_2STAGE=1`, now live `[M]` on `d350d34`, `407/407` GPU gate PASS)**.

### C. Blocks 0–2 Silicon Gates (`[M]`)

| Block / Fix | Result | Key Measurement |
| :--- | :---: | :--- |
| **Block 0 (`probe_wsl2_pinned`)** | **`ZERO_COPY_4M_OK`** | `hipHostMallocMapped` zero-copy pinned DDR5 proven up to **`9.50 GiB` monolithic** & **`9.844 GiB` slabbed** w/ full GPU kernel XOR round-trip (debunking the alleged `6.5 GiB` WSL2 cap) |
| **Block 1 (`NEFON_LORA_COALESCED_MTILED=1`)** | **`57/57` PASS** | Both `=1` and `=0` verified; canonical `[out_dim, rank]` prefix-cache hashing |
| **Block 2 (`NEFON_DSA_STREAM_INDEX=1`) + Persist-Loop + `-7.5f` DC-Bias** | **`17/17` PASS** | Fixed `8 MiB` score buffer (`>599K` FP32 decode overflow eliminated); **`852.4 µs/iter`** decode stress |
| **Full GPU Regression Suite** | **`381/381` PASS** | Deployed live on `:4481` (`gfx1100`, WSL2 ROCm 10.3) |

---

## 1d. Remaining Wave-2 Items `[CPU-verified / Pending GPU Gate]`

`P2-B` (`NEFON_LORA_FUSED_MULTISLOT=1`), `Block 3A` (`NEFON_DSA_EXACT_UNION_VERIFY=1`), `EVICT v3`, and `seq=8`/`seq=27` persistent fixes are now **live `[M]`** (Section 1c above). Remaining standalone / opt-in Wave-2 items pending GPU gate:

| Work Item | Flag / Header | Verification Evidence (`[CPU-verified / Pending GPU Gate]`) |
| :--- | :--- | :--- |
| **Block 3B (`MTP Trunk-Seeded Union`)** | `NEFON_MTP_TRUNK_SEEDED_UNION=0` (opt-in) | `+0.173 MiB` VRAM (`kMtpSeedWindowTokens=256`, `kMtpSeedMaxCap=45,312`); off by default |
| **Block 4A (`W-BALSA-38` / `RQ-BALSA-28` / `Page-BALSA` / `GVR`)** | `nemochonk_wbalsa.hpp` | SymPy-proven certified upper-bound pruning; **`0` FN / `0` violations** across `100K` pairs & `65K`-key sweeps; **`+10.09 dB`** prefix SQNR via subspace `R-WHT-64⊕64` |
| **P2-C (`Session-Slots Stufe 1`)** | `NEFON_TOOLWAIT_PREEMPT=1`, `NEFON_TOOLWAIT_TTL_MS=30000`, `NEFON_WARM_CHUNK_PREEMPT=1` | `4–8` DDR5 hot-slots (`30.19 MiB` GDP-H3 state), `TOOL_WAIT_HOT` (`0 B` eviction), `512`-tok chunk-preemptible warm, `HybridCowPrefixTree` (**`105/105 ASan+UBSan PASS`**) |

---

## 1e. Live `Wave 4A` (`9b5a770`, `[M]`) & `Wave 3B` / `3A` Progression

### A. Live on `:4481` — Commit `9b5a770` (`Wave 4A` + `--no-dsa-kv-host` + `W4-PERSIST-2` + `Phase C-2a` + `Block 1D` + `2× OP-Diag`) `[M]`

**Gate:** **`54/54` CPU CTests PASS** + **`920/920` 2-Pass RX 7900 XTX GPU Parity Gate PASS** (`460×2`, `0` failures) · **VRAM:** **`24,204.5 / 24,516.8 MiB` GDDR6** (**`312.3 MiB` free**; `10,112/10,112` experts `100%` VRAM + **`480 MiB` `262K K4V2` 100% in VRAM**, `0.0 GiB` DMA) · **CLM Tier-1 Live:** **`682,121` entries** · **Studio `:4482`:** `HTTP 200`.

| Workload (`Core v6`, `Slot 0 + Slot 1 + Slot 2 + 2× OP-Diag`, `temp=0.0`) | Prior `8b8ab59` (`Wave 3B`, `kv_host=ON`) | **Live `[M]` (`9b5a770`, `kv_host=OFF`, `arena=23800`)** | Δ / Notes |
| :--- | :---: | :---: | :--- |
| **Short Code** | `18.10 ms/step` (`187.0 tok/s`) | **`16.69 ms/step`** (`154.3 tok/s`, `spec_avg=1.53`) | **`−1.41 ms/step` (`−7.8%`)** |
| **Short Math** | `17.40 ms/step` (`182.0 tok/s`) | **`16.59 ms/step`** (**`190.3 tok/s`**, `spec_avg=2.14`) | **`−0.81 ms/step` · `+8.3 tok/s`** |
| **Short DE** | `17.18 ms/step` | **`16.41 ms/step`** (`119.3 tok/s`) | **`−0.77 ms/step`** |
| **`17.6K` NIAH** (`in=17,585`) | `22.82 ms/step` (`@16.6K`), Prefill `3,054.8 t/s` | **`19.29 ms/step`** (**`136.4 tok/s`**), Prefill **`3,069 t/s`** | **`−3.53 ms/step` (`−15.5%`!)**, Needle `QUARTZ-FALCON-74918` / `73.5 °C` PASS |
| **`W4-PERSIST-2` + Tools** (`chat_recall`, `persistent: true`) | `0` nudges (disabled) | **`187.3 tok/s`** (`20.62 ms/step`, `spec_avg=2.49`) | **`verifier_fired=True`**, `$0.05` exact, **`0` XML leak** |
| **`Phase C-2a` (`c2a_ui_text`) Slot-2 Hot-Swap** | — | **`0.14–0.23 s`** Host-Cold swap | Exact `{"action":"click","target":[480,198]}` |
| **`76.2K` Real Mix-Text `Page-BALSA-64` Stage-2 Probe** *(opt-in)* | — | **`in=76,186`**, Needle `OBSIDIAN-COMPASS-88341` PASS | `tau_active=M/M`, `ovf=0`, **`100%` sequential page survival (`1191/1191`)** → confirms Opus P2 **`QKLT` pivot for `8M`** |

### B. Prior `Wave 3B` (`8b8ab59`) / `Wave 3A` (`d350d34`) & Hardware Probes `[M]`

- **Prior `8b8ab59` (`kv_host=ON`, `23,704.5 / 24,516.8 MiB`, `812.3 MiB` free):** Block-1D `VEC4` + fused `ClampedReLU2` (`436/436` 2-pass PASS) cut step latency `19.1–20.6` → `17.18–18.10 ms/step`, Short Code `187.0 tok/s`, Short Math `182.0 tok/s`, Short DE up to `372.3 tok/s` warm CLM, `16.6K` NIAH `22.82 ms/step`.
- **Prior `d350d34` (`Slot 0 + Slot 1 + 1× OP-Diag`):** Short EN Persist `253.5 tok/s` (`spec_avg=4.19`), Studio DE Turns `111.6–131.7 tok/s` (`99.2%` prefix hit on Rewind / Fork).
- **`probe_wsl2_pinned`:** **`ZERO_COPY_4M_OK | monolithic 9.500 GiB | slabbed 9.844 GiB`**.
- **Ryzen 9 7950X3D DDR5 / `1.5 GiB` Unpinned Gather & AVX-512 VNNI:** Real DDR5 BW = **`63.58 GB/s`** (16T phys); `2 MiB`-THP + `256 B`-pad / `B>=8` gather = **`30.3–31.8 GB/s`** (`U=5500`, `C=4 = 0.523 ms`) and **`40.4–49.4 GB/s`** (`U=2048`, `C=4 = 0.184 ms`); `H_idx=4, M=1 @ 4M` AVX-512 VNNI = **`0.521–1.846 ms` cold**, whereas `M=7` verify routes over **PCIe 4.0 GPU (`5–16×` faster than CPU)**.

---

## 2. Official Base `MXFP4` (`59 GiB`) vs. `Swift-NemoChonk-95B-v5-EXL3` (`23 GiB`)

*(Measured at `feat/nemochonk-engine @ 63bbb84`, `--kv-cache k4v2 --max-context 262144 --no-prefix-ring --mtp --draft-k 3 --verify-k-max 6`, `cached_tokens = 0`.)*

### A. 4-Prompt Coding / Math / Refactor / German Suite (`Test-C`, ~`2,070` output tokens, `cached_tokens = 0`)

| Model & Mode (1× 24 GB RX 7900 XTX) | VRAM Experts | Decode `tok/s` (Mean / Wtd) | `p1` Math | `p2` Codegen | `p3` Refactor | `p4` DE Tech | **Total Wall (4 Tasks)** | **Speedup vs. Base** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Base `NemoChonk-95B` (`MXFP4`, `--moe-ram-gib 48`)** | `37.0%` (`5,497/14,848`) | `21.84 / 21.73` | `17.24 s` | `48.96 s` | `38.63 s` | `26.77 s` | **`131.60 s`** *(Ø `32.90 s`)* | `1.00×` |
| **`Swift-v4-EXL3` (`T2-Cold`)** | `100.0%` (`12,752/12,752`) | `170.91 / 174.78` | `1.21 s` | `3.60 s` | `4.00 s` | `3.57 s` | `12.39 s` *(Ø `3.10 s`)* | `10.62×` |
| **`Swift-v5-EXL3` (`T2-Cold`, `FastMTP-v5` + Suffix)** | **`100.0%`** (`12,752/12,752`) | **`198.72 / 197.97`** | **`0.97 s`** | **`2.83 s`** | **`3.50 s`** | **`3.66 s`** | **`10.97 s`** *(Ø `2.74 s`)* | **`12.00× faster`** |
| **`Swift-v5-EXL3` (`T2-Warm` + `.clm`, `cached=0`)** | **`100.0%`** (`12,752/12,752`) | **`296.81 / 269.96`** | **`0.72 s`** | **`1.53 s`** | **`2.77 s`** | **`3.09 s`** | **`8.12 s`** *(Ø `2.03 s`)* | **`16.21× faster`** *(`p2`: `32.0×`!)* |

### B. 12-Task Uncapped 32K Math & Coding Effort Matrix (`T=0.0`, `max_tokens=32768`)

| Model & Effort (1× 24 GB RX 7900 XTX) | Pass@1 (Coding) | Ø Think Tokens | Med Think | Ø Answer | E2E `tok/s` | **Ø Wall / Task** | **Total Wall (12 Tasks)** | **Speedup vs. Base** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Base `MXFP4` (`low`)** | `12/12` (`6/6`) | `569.7t` | `377.0t` | `213.2t` | `37.6 t/s` | `20.83 s` | `249.9 s` | `1.00×` |
| **`Swift-v5-EXL3` (`low`)** | `11/12` (`6/6`) | `1,374.8t` | `898.5t` | `192.0t` | `188.5 t/s` | **`8.31 s`** | **`99.8 s`** | **`2.51× faster`** |
| **`Swift-v5-EXL3` (`low`, `T=1.0, min_p=0.005`)** | `10/12` (`6/6`) | *(sampled)* | — | — | — | **`4.93 s`** | **`59.2 s`** | **`4.23× faster`** |
| **Official Base `MXFP4` (`high`)** | `12/12` (`6/6`) | `2,041.8t` | `1,127.0t` | `235.9t` | `27.8 t/s` | `82.08 s` | `985.0 s` *(16.4 min)* | `1.00×` |
| **`Swift-v5-EXL3` (`high`)** *(Sweet Spot!)* | **`12/12` (`6/6`)** | `2,362.2t` | `1,801.5t` | `197.3t` | **`188.4 t/s`** | **`13.59 s`** | **`163.0 s`** *(2.7 min)* | **`6.04× faster!`** |
| **Official Base `MXFP4` (`max` / `xhigh`)** | `12/12` (`6/6`) | `6,891.3t` | `2,408.5t` | `224.6t` | `38.0 t/s` | `187.06 s` | `2,244.8 s` *(37.4 min)* | `1.00×` |
| **`Swift-v5-EXL3` (`max` / `xhigh`)** | `11/12` (`6/6`) | `10,532.5t` | `5,488.0t` | `188.6t` | **`212.8 t/s`** | **`50.38 s`** | **`604.5 s`** *(10.1 min)* | **`3.71× faster!`** |
| **`Swift-v5-EXL3` (`persistent`, uncapped)** | `11/12` (`6/6`, `0` runaways) | `5,721.5t` (`-22.6%` vs v4) | `6,049.5t` | `212.3t` | `191.0 t/s` | `31.07 s` | `372.8 s` | `-19.5%` wall vs v4 |

> *Honest `low`-effort tradeoff note:* `Swift-v5` thinks longer than Official Base on `low` (`1,374.8t` vs. `569.7t`) because Stage 1 tagged all `122` reasoning traces under `reasoning_effort="low"`. Even so, `Swift-v5` finishes `2.51×–4.23×` faster on `low`, matches Base's exact **`12/12 (100%)`** on **`high`** **`6.04×` faster** (`2.7 min` vs. `16.4 min`!), and saves **`27.3 min`** on **`max`/`xhigh`** (`3.71×` faster). Length-bucketed Stage-1 effort tagging (`0t→none`, `1..550t→low`, `551..1800t→high`, `>1800t→max`) is scheduled for `Core v6`.

---

## 3. `TurboChip` Speculative Ladder (`Swift-v5-EXL3`, `cached_tokens = 0`)

| Mode | Mean `tok/s` | Weighted `tok/s` | `p1_math` | `p2_codegen` | `p3_refactor` | `p4_de_tech` | Accept `%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`T0` Pure `M=1` Core** (no MTP, no suffix) | `143.22` | `143.97` | `141.2` | `144.4` | `144.1` | `143.1` | `0.0%` |
| **`T1` Pure `FastMTP-v5-208`** (`--mtp --no-ngram-draft`) | **`200.28`** (`+39.8%`) | **`199.53`** | `198.9` | **`221.4`** | **`221.1`** | `159.7` | **`66.3%`** |
| **`T2-Cold`** (`FastMTP-v5` + Suffix, empty `.clm`) | **`198.72`** | **`197.97`** | `194.8` | `211.2` | `241.0` | `147.9` | **`61.3%`** |
| **`T2-Warm`** (`FastMTP-v5` + Suffix + Warm `.clm`) | **`296.81`** | **`269.96`** | `309.9` | **`407.5`** | `309.7` | `160.2` | **`77.3%`** |

*(On Sprint C's live `POST /api/config` scaling check with 384-tok bit-exact parity `T0 == T1 == T2`, `T0` ran `141.9 t/s` → `T1` `200.0 t/s` → `T2 Cold` `206.0 t/s` → `T2 Warm` **`394.4 t/s` (`2.78×`)**; workspace `.clm` hunk ingest reached **`427.6 t/s` (`3.02×` vs `T0`)**; Gate 4b warm `.clm` steady-state averaged **`498.5–499.4 t/s`**.)*

---

## 4. Quality, Tool-Calling & Long-Context Gates (`Swift-v5-EXL3`)

| Gate | Measured Result | Notes |
|---|---|---|
| **Tool-Call + "Don't Call" Precision (60 prompts, DE+EN)** | **`60/60 (100.0%)`** | `30/30` valid JSON + exact function/keys; `30/30` clean abstention |
| **Termination & Repetition Loops (60 prompts)** | **`57/60 (95.0%)`** greedy / **`58/60 (96.7%)`** `T=1.0, min_p=0.005` | `-87.5%` fewer loops vs `v4`, `10/10` strict JSON |
| **32K / 64K / 128K Needle Gate (30 tests)** | **`30/30 (100.0%)`** | `18` Single + `6` 2-Hop + `6` Version-Conflict (`~2,840 tok/s` prefill) |
| **200K–252K Needle Gate (`256K` ceiling, 7 tests)** | **`7/7 (100.0%)`** | Up to `252,310` tokens (`2,541–2,798 t/s` prefill post-Sprint B, `131–209 t/s` decode, `0` OOMs) |
| **Qwen4-35B-A3B EXL3 4.0bpw (same binary)** | **19,845 tok/s** PHOTON (142.6K) · **6,895.5 tok/s** lossless (255K) · **265.8 tok/s** MTP+LoRA · **555.2 tok/s** B=8 | Full Qwen4 / 176B / Inkling-2 leaderboard in root `README.md` |

---

## 5. Post-`Core v6` Engineering Roadmap (Locked Blueprint & Tracked Items)

- **Workstation-Safe `8M–10M` Long-Context Target:** Updated from `4M/16M` to **`8M` lossless `K4V2`** (`22.8 GiB` max DDR5, `+24.2 GiB` OS/Chrome/IDE headroom, `72.3 MiB` Design-A 3-Tier Louver VRAM) / **`10M` `K3V2+HH-V4`** (`~21.1 GiB` max DDR5) with **Lazy `256K`-Chunk DDR5 Allocation** (`~0 GiB` DDR5 on short chats `≤256K`).
- **Wave-4 4-Model Consensus Plan:** `Direct-Epilogue W1 + Dual-Epilogue A2`, `K4V2` VRAM Hot-Tier / `Wave-Union DSA`, `WMMA-16` Dense Tile + `Zipf-Grouped MoE`, `Lazy Deferred LDS Left-Fold M<=32`, `W14-1 Fast-Apply + Unified k*`, and `Louver-GESR` + `0B Global / 4B Codebook Stein-MC-DSA` + `YaRN-lnN` + `Selective β-CDER`.
- **Wave-14 Immediate Speed Candidates:** **GO #1** File-Buffer Speculative Edits / Fast-Apply (`k=16..32` draft tokens verified in normal target pass → `500–1,300 tok/s` lossless on code edits `[E]`); **GO #2** `XGrammar-2` / `DOMINO` FSM-Forced-Token-Jumps (`+10–60%` on JSON/tool-calls `[E]`).
- **Wave-13 `PROVEN` Follow-Ups *(gated on `EXTERNAL_CARBON_REVIEW_WAVE13_4M_AND_SPEED.md`)*:** `R-WHT-32` on `K4V2-V` (`+2.9..+3.9 dB` free on outliers), Truncated-Gaussian `MC-DSA` (`0 B` VRAM / `128 MiB` INT8 DDR5, `8.6–229×` lower error at `L > 262K`), `CCVS` (`54 MiB` VRAM certified greedy `lm_head` shortlist), `CA-K4V2` multi-slot/fork dedup (`29.7–70.3%` savings), `FastMTP v7` (`Phase D`, unlocked by `Block-WY K=10`), `OpticPak` Vision & `5.74 KiB` Wide-Residual Steering (`Gate 0A` PASS).
- **Explicit Kills (Never Re-Introduce):** Naive `MC-DSA` Jensen, uniform `CDER`, fixed `ENT-MATCH γ=2.30`, axis-aligned ellipsoid nesting, VOPD on ROCm 7.2 `gfx11`, cooperative `grid.sync()`, tiny diffusion sidecars, **Naive Ball-CCVS**, **Partial-Row-Fallback against full `lm_head`**, **Mid-Pass-Pruning**, **Multi-Tokenization Canonical FSM Jumps**, and **Backward Sherman-Morrison Rollback**. Overnight Wave-4C/4D additions (full list + context in [Architecture §5D](Architecture.md)): decode-time streaming E-value on self-generated tokens (session-level only), QKLT for V, static Bayes mixture, logit-norm check in hybrid gate, Route-Aware Leaf Pruning, Two-Pass-Fovea, Subspace-Projection Erasure, Infinity Cache on cyclic weights (`0 %`), Door-2 deferral by hot-tier residency (router weight only), bulk-SFT on weak teachers (curated strong-teacher Qwen4-Max/Kimi-K3 only on gaps), MTP v6 never overwritten. **Paket #7 (`a2cffbf`) additions:** unconditional `SpecFork (1+(3,3))` (beaten by adaptive chains under real `U(M)`), `had_k=16` on heavy tails (`+5.2..6.7 %` MSE → keep `H_in=128` on `w2`), and naive spherical `E_8-3.5b` on sharp heads (`2.02×` MSE vs `K4-LM`).
- **Wave-3B / Block-7A Gate Status (`8b8ab59`):** `50/50` CPU CTests + **`436/436` 2-Pass RX 7900 XTX GPU Parity Gate PASS**; Block 1D, `Phase C-1 Software Full`, 4-scale `OP-Diag`, and 4 Block-7A HTTP routes are **live `[M]`**. `Page-BALSA-64` (`130.00 MiB @ 4M`), `Block-WY GDP-H3` (`−150.9 / −271.7 MiB`), and `Selective Slow-Head CDER` remain opt-in (`=0` default); `NEFON_MOE_SHEXP_PARALLEL_DAG=0` awaits a ROCm 7.2 scratch fix.
- **Long-prompt greedy determinism & safe guest preemption:** Resolve `>= 1,120`-token uninterrupted baseline non-determinism (observed even on `T0 M=1`) and design a serialized, lock-safe token-boundary preemption path before re-introducing `MEGASLOT_GUEST_PREEMPT=1` (the unsafe lock-bypass path was removed; `TurnGate::Priority::High` queuing remains active).
- **`EffortLog` `append` mode:** Legacy default remains `MEGASLOT_EFFORT_SWITCH_MODE=exact` (`4/4` PASS on `Swift-v5` vs. `2/4` on `none→high`). In **MegaSlot Studio** on **`Core v6`**, `cap` + Token-`34` mask on `NONE` paired with `append` on `LOW/HIGH/MAX/PERSIST` passed the full 7-turn effort gate at **`96.7%–99.6%`** hit with **exact `0` think tokens on `NONE`**.
- **`.mslot` with active runtime LoRAs:** Extend `.mslot` warm boot to cover active `--lora-slot0`, `--lora-slot1`, and `--lora-runtime` combinations (currently cleanly bypassed to Safetensors load).
- **`TurboChip v3` re-evaluation:** Kept opt-in (`NEFON_TURBOCHIP_V3=0`, `NEFON_NEMOCHONK_SPEC_ALWAYS_D0=0`) after live RX 7900 XTX A/B favored legacy scheduling (`200.94 / 208.56` vs. `194.32 / 202.25 wtd tok/s`); re-test on RDNA4 / Blackwell and future `Core` releases.
- **Stage-1 length-bucketed effort tagging & `LoopCart`:** Ship bucketed effort labels (`0t→none`, `1..550t→low`, `551..1800t→high`, `>1800t→max`), Half-Bit EXL3 `Core v6` checkpoints, and `Slot 2` Power LoopCarts (`MAX_ACTIVE_LOOPERS=1`). See **[Build Your Own Cartridges](Build-Your-Own-Cartridges.md)** to train custom adapters today.
- **Standalone ROCm `RPATH` polish:** Align `megaslot-serve`'s embedded ROCm `RPATH` with `test_nemochonk_gpu_parity` on dual-ROCm hosts so `LD_LIBRARY_PATH` overrides aren't needed.

---

## 6. Overnight Wave-4C/4D CPU Verification (`04b5ff2..46e906b`) & Morning GPU-GO Checklist

All results below are **CPU-only `[C]`** from the isolated swarm build (`/home/hornung/AI/nemochonk/builds/feat-nemochonk-swarm`), 0 % GPU overnight. **No GPU test was executed** — GPU binaries (incl. new `gdp_vgpr_fold_parity`) are **compiled only, NOT RUN**. Opus audit gate **CLEAR** at `46e906b` with `NEFON_GDP_VGPR_FOLD` / `NEFON_FAST_APPLY_DRAFT` / `NEFON_TOMBSTONE_JOURNAL` off (no further audit round needed); GPU execution itself still pending — morning checklist below. Full log: [`docs/engine_overnight_log_2026_12_23.md`](../engine_overnight_log_2026_12_23.md).

### A. CPU-Safe CTest Status (GPU-safe filter)

`ctest -LE gpu -E "gpu_parity|half_bit_parity|probe|exl3_half_bit_cpu"` → **61/62 PASS**. Sole failure: **`no_fork_or_shell` — pre-existing** (`nefon/csrc/server/main_serve.cpp:93 fork()` in `rocm_wsl_gpu_wakeup`, committed before this wave; not caused by Engine Wave-4C/4D) — re-confirmed final at `46e906b` (61.42 s).

### B. New/Updated CPU Test Evidence `[C]`

| Test | Checks | Notes |
| :--- | :---: | :--- |
| `test_longctx_1m_cpu` | 539 | 1M/8M safety, prefix capture guard (chain-position cap, pinned-foreign effective cap, whole-chain root restamp), alpha regime bit, LRU model; Audit2b state-ring restamp split (KV whole-chain root-newest; state checkpoints new-blocks ascending) |
| `test_corev6_audit_dump_cpu` | 48 | `CV6DUMP1` dump + `scripts/eval_core_v6_dump.py` 6-gate evaluator E2E |
| `test_tombstone_journal_cpu` | 54,546 | bitmap / journal / 0-change certificate / reverse index; Audit2b geometric reserve (32k edits ~103 ms) |
| `test_ghost_looper_gate_cpu` | 347,987 | Ville session-only + `RunningProductClamp` `M_cur <= 1.25` |
| `test_lazy_kv_ring_cpu` | 24,788 | unwritten-gap validation |
| `test_mc_dsa_stein_cpu` | 276 | Stein-MC-DSA |
| `test_qklt_kv_cpu` | 89,972 | QKLT-K32 / WHT-V2 / V-mean / outlier store / R-QKLT sketch / fail-closed cert bound; exact `204.335 B/tok/layer` → `12.771 GiB` @ `8M×8`; overflow counter N/A in auto mode |
| `test_gdp_vgpr_fold_cpu` | 51 | bit-exact `0/8,515,584` over `a=0..32`; parity test (compiled only) dual tolerance norm `||a-b||/||b|| < 1e-5` AND max-abs ≤ `1e-5`, B1–B4 bit-exact |
| `test_tombstone_http_cpu` | 5,724 | bridge caps, snapshot fsync/ENOENT; Audit2b geometric pre-reserve, `request_id` fingerprint → `409` + 128-B cap, idempotency cap handling |
| `test_fast_apply_optin_cpu` | 59 | W14-1 `NEFON_FAST_APPLY_DRAFT` opt-in |
| `test_sprint_c_ux_and_config` | 544 | persist P1/P2/P3 guards (`[17/17]`); Audit2b loop-guard raw-token-ID revert (digit-varying content must-NOT-cut) |
| `test_nemochonk_cpu` | 291 | early goal-met + `req_start_tp` deadline |
| `megaslot-clm-pack` | py 16/16 + self-test OK | NFPCK v2 lossless, extraction/hardening fixes |

**Audit2b `46e906b` (final):** loop-guard digit normalisation reverted — raw token IDs for repeat detection; digit-varying periodic content (counters/logs/SQL/figures/JSON records) NOT cut (missed counter loops acceptable); Unicode letter lexical counting (Cyrillic/CJK/Hangul/kana/Latin-1) kept; union `≥990‰` + lexical `≥300‰` sustained 32 checks, 8 KiB cue/notice tail, tool-call latch, `NEFON_PERSISTENT_CONTENT_ANTI_LOOP` toggle. State-ring restamp split, tombstone geometric reserve, `request_id` fingerprint → `409` + 128-B cap, QKLT overflow N/A, parity dual tolerance — per-row notes above.

### C. Morning GPU-GO Checklist (pending — do not claim verified before these run)

1. `test_nemochonk_gpu_parity` 2-pass gate.
2. 1M native NIAH.
3. `FastMTP v7` A/B (expected drop pending from G4).
4. 512K Core-v6 Activation Dump (`NEFON_COREV6_AUDIT_DUMP=dir` + `scripts/eval_core_v6_dump.py`).
5. `gdp_vgpr_fold_parity` with `NEFON_GDP_VGPR_FOLD=1` (toggle on; init-once, never flip mid-session).
6. Alpha checks: unset = `0`-ULP vs pre-Wave-4C baseline; set short→`>262144` matches `NEFON_NEMOCHONK_NO_HIP_GRAPH=1` (graph-regime bit).
7. Prefix-ring gate: small KV budget + full ring → new chat gets prefix hit on 2nd request; dump-enabled decode finishes without capture error.
8. B2/C3 companion launches on non-live ports `4483`/`4484` (launchers prepared, never executed; Slot 2 unmerged via `--lora-runtime` + `--opdiag-slot2`).

### D. HF Companion Drops (CPU-verified `[C]`, launchers NOT executed)

| Companion | Slot | Config | Training | Held-Out Eval | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `slot1_b2_living_core_verified/` | 1 (`--lora-slot1`, EMA `adapter_ema/`) | r=64 α=32, SSL arena slot1 stride 3 | 255 steps, avg_loss `0.7135` | heldout_loss **`0.491648`**, ppl **`1.635`** | 0 NaN/Inf, LFS sha256 match; `B2_SUMMARY.json` absent; elapsed `51.69` vs claimed `52.9` min; launcher port `4483` |
| `slot2_c3_terminal_code_specialist/` | 2 (`--lora-runtime`, unmerged, EMA `adapter_ema/`) | r=64 α=24, slot2 stride 3 | 316 steps, 3,784/6,100 traces, avg_loss **`0.5947`** | slot2 `1.052791`/`2.866` · b1_val `0.501639`/`1.651` · persist_val `0.088229`/`1.092` | 0 NaN/Inf, 19 files; teachers Kimi-K3 2,628 + Qwen4-Max 22 (curated strong-teacher only); launcher port `4484` |

C-4 Science **not trained** (no clean verified strong-teacher science source). Companion dirs under `/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/companion/`.

---

## 7. Wave-5 Live Silicon Verification (`d531123`, 2026-12-24) `[M]` on `:4481`

All results below measured live on **1× AMD Radeon RX 7900 XTX 24 GB (`gfx1100`, ROCm 10.3)** at HEAD **`d531123`**. The Section 6C morning GPU-GO checklist items (GPU parity 2-pass, 1M native NIAH, `CV6DUMP1` 6-gate eval, `gdp_vgpr_fold_parity`) are now **executed and PASS**.

### A. Gates & Residency

| Gate | Result | Detail |
| :--- | :--- | :--- |
| **GPU Parity Gate** | **`944/944` PASS** | `460/460` VEC4=1 RELU2=1 QKV2=1 + `460/460` VEC4=0 RELU2=0 + `24/24` `K3` `NEFON_GDP_VGPR_FOLD=1` bit-exact `0/0` B1–B4, C1–C3 vs H3 (`rel_l2 <= 2.16e-7`) |
| **CPU CTests** | **`61/61` (100%) PASS** | `test_nemochonk_cpu` `396/396` · `test_sprint_c_ux_and_config` `544/544` |
| **Native `1M` VRAM** (`max_ctx=1,048,576`) | **`24,158.7 / 24,516.8 MiB`** | `358.1 MiB` free at boot · `277.7 MiB` free at `131,351` tokens · `10,112/10,112` experts (`100.0%` trunk `9,856/9,856` + `100.0%` `FastMTP v7b` `256/256`) · `kv_host=ON` (`WHT K4V2` pinned host RAM) · `idx_int4=ON` (`648 MiB` VRAM) · `Slot 0` + `Slot 1 B1` + `Slot 2` (`c1_software`, `c3_terminal_code_specialist`, `c2a_ui_text`) + `OP-Diag` + `Decensor` |

### B. Native `1M` `131,351`-Token Mixed Code+Docs+DE NIAH `[M]`

| Metric | Result |
| :--- | :--- |
| **Needle Recall** | **`100%` exact PASS** (`VERIDIAN-COMPASS-91427` / `84.2 °C`) |
| **Prefill** | **`1,683.2 tok/s`** (eager w/ audit dump) |
| **Eager Decode** | **`76.75 tok/s`** (`spec_avg=2.78`) |
| **Graphed Live Smoke (`:4481`)** | `EN_MATH` **`145.1 tok/s`** · `DE_PERSIST_V3` **`110.4 tok/s`** |

### C. Independent Live Suite (`d531123`, `Modell` team) `[M]`

| Test | Result |
| :--- | :--- |
| **NVMe-KB Tool-Agent** | **`17/24` (`70.8%`)**, `58` tool calls / `0` errors |
| **Best-of-8 Stop-on-First-Pass** | **`84.1%` wall-time saved** (`6.29×` faster, `7` streams cleanly cancelled) |
| **Loop Resistance** | **`0/2` loops** even at `low_top_p=0.5` |

### D. `W5-LoopFix` (`638e2d3`) + Opus P1/P2 (`d531123`) `[M]`

- **`tool_choice="none"`:** keeps `[AVAILABLE_TOOLS]` in prompt prefix — **`95.88%`** OpenAI `full_hit`, **`4,069 ms → 221.8 ms`**, `0` tool calls, `0` leaks, `[ARGS]` post-think stop, `-1e30f` hard-ban after penalties (GPU+CPU).
- **`ToolCallFloodGuard`:** `3`/`16`/`1` non-parallel + malformed-JSON resync + incomplete-tail drop across stream/non-stream/Anthropic.
- **Universal `NEFON_CONTENT_LOOP_GUARD=1`:** window `2048`, period `<=512`, Heading-Ordinal `#### 14..133`, Opus P1 disjoint-output prompt-echo guard, CLM skip strictly on loop/flood.

### E. `W5-PersistV3` (`d531123`) `[M]`

`NEFON_PERSIST_V3=0` default · `NEFON_PERSIST_EXIT_LAMBDA=0.0` shadow-only · `persistent_tool_nudges=0` · `PersistV3ThinkExitTracker` · all `10` `timings` fields live · `4` pre-allocated checkpoint slots (`SessionParkingPolicy::kMaxParkedSlots=4`).

### F. Real `679 MB` Core-v6 `CV6DUMP1` 6-Gate Silicon Findings `[M]`

| Gate | Finding |
| :--- | :--- |
| **Gate 1** | L5/L6/L7 `0-Plateau` (`79.7%`/`41.4%`/`69.1%`) |
| **Gate 2** | `WHT K4V2` (`KL 0.0115–0.0259`) beats `QKLT-K32` (`0.0812–0.4425`) **`8/8`** → **`NO_GO_KEEP_K4V2`** |
| **Gate 3** | `R-QKLT` `14B ×16` **`93.4–99.6%`** mean recall (`Worst-Q 27.8–149.3×`) |
| **Gate 4** | **`39/128`** sharp heads calibrated (`α_h ∈ [1.000, 2.001]`) |
| **Gate 6** | **`231,280`** real MoE windows confirm **`90.7–96.7%`** cold `m_e<=3` at `M=4..8` (`U(4)=28.19, U(7)=41.83, U(8)=45.83`) |

### G. Empirical Spike Kill Additions (`2026-12-24`)

- **Narmer Tier-1 Well-Merging:** **`KILL 8/8`** on real Core-v6 `CV6DUMP1` — `16–33×` worse KL at 4×, needle absorbed in `7/8` layers.
- **Periscope (`arXiv:2610.04047`):** **`KILL`** — `13.4 min` @ `1M` vs ~`10 min` native, `1.5–2.9 h` @ `8M`.

---

## 8. Wave-6 / Wave-7 Live Silicon Verification (`d2a2da4`, 2026-12-24) `[M]` & `[C]` on `:4481`

All live silicon (`[M]`) results below were measured on **1× AMD Radeon RX 7900 XTX 24 GB (`gfx1100`, ROCm 10.3)** at HEAD **`d2a2da4`**; Core-v7 & `8M` building blocks verified at CPU/compiler level are explicitly tagged `[C]`.

### A. Live `:4481` Verification Gates `[M]`

| Gate | Result | Detail |
| :--- | :--- | :--- |
| **RX 7900 XTX GPU Parity** | **`479/479` PASS** | Incl. `W6-1` dynamic pos top-K & `W7-1` `EDEN-unbiased` bit-exact pack + `<1e-4` attention parity across `M=1/4/16`, dense/sparse/Split-KV |
| **CPU CTests** | **`76/76` (`100%`) PASS** | Full CPU verification suite |
| **VRAM Residency (`NEFON_KV_EDEN_UNBIASED=1`)** | **`24,158.8 / 24,516.8 MiB`** | `358.0 MiB` free · **`0.0 MiB`** extra VRAM |

### B. Live `NEFON_KV_EDEN_UNBIASED=1` (`W7-1`) Real-Silicon A/B `[M]`

Workload: **`41,689`-token Mixed NIAH** (`COBALT-ANCHOR-73915 / 67.8 C`) + real **`679 MB` `Core v6` `CV6DUMP1`** 8-layer audit:

| Metric | Result | Δ / Notes |
| :--- | :--- | :--- |
| **Extra VRAM** | **`0.0 MiB`** | `24,158.8 / 24,516.8 MiB`, `358.0 MiB` free |
| **NIAH Recall (`41,689` tok)** | **`100%` exact PASS** | `COBALT-ANCHOR-73915 / 67.8 C` |
| **`41.7K` Decode** | **`134.5 → 164.5 tok/s`** | **`+22.3%` faster** |
| **Short Math** | **`150.2 → 300.0 tok/s`** | Live silicon A/B |
| **8-Layer Audit `KL`** (`679 MB` `CV6DUMP1`) | **`0.0238 → 0.0157`** | **`-34.0%`** |
| **8-Layer Audit `Out-L2`** (`679 MB` `CV6DUMP1`) | **`0.1718 → 0.1169`** | **`-32.0%`** |

### C. Live Loop & Parser Fixes (`W5B` + `W5C` + `W5D`) `[M]`

| Suite / Guard | Verified Result | Detail |
| :--- | :--- | :--- |
| **`Base native low`** (`50` DE+EN tasks, independent `Modell` suite) | **`54% → 74.0%` (`+20 pp`)** | **`coding_patch 100% (10/10)`**, **`1.75×`** faster than `high` |
| **`Base native high`** (`50` DE+EN tasks, independent `Modell` suite) | **`54% → 66.0%` (`+12 pp`)** | Independent `Modell` suite |
| **Universal `[THINK]` Loop Shield** | **LIVE** | Short exact `<60` tok (`48` tok trigger), digit-cycles `"818181..."` (`30–54` tok), medium `P<=128` (`4×`), sliding `16`-gram `>=5×` (paraphrased loops), multi-slot inline ordinals (`107 Element 107...`), and `[TOOL_CALLS]` implicit `[/THINK]` transition across stream/non-stream/FloodGuard |

### D. Live Ops & CLM Tier-2 (`W6-2`, `W7-5`, `W7-6`, `W7-2`) `[M]`

- **CLM Tier-2 Cold Pack (`--clm-cold-path workspaces_dev_ai_cai_cold.clm`) LIVE:** `tier2 = 4,741,854` NFPCK-v2 records from `32,675` clean files in `E:\DEV`+`E:\AI`+`C:\AI`, `0` secrets, `--verify 39,548 OK, 0 FAILED`.
- **Native `INT8` LoRA Loader:** `nemochonk_lora_int8_v1` (`int8_per_rank` & `sensitivity_sliced_int8`).
- **Observability & Ops:** `ThinkBrake` live in `timings`; upstream ops endpoints (`/v1/tokenize`, `/api/queue`, `/api/logs`).

### E. Core-v7 & `8M` Verified Building Blocks (`[C]` in `d2a2da4`)

| Block | Component | Verified `[C]` Evidence |
| :--- | :--- | :--- |
| **`W7-7`** | ROCm 10.3 `gfx1100` `K1s_int8` + 1-Dispatch `6/5/4 lm_head` | `sudot4` `40` VGPR, `wmma_iu8` `62` VGPR, 1-Dispatch `6/5/4 lm_head` `32` VGPR — all `0/0` spills, `16` waves/SIMD, `DLC=1` MALL bypass (**`-214 MiB` VRAM unlock**) |
| **`W7-8`** | `SpecFork-GDP` | `0 MiB` extra VRAM, `1.42M` ASan assertions, **`+12.15%`** hard-fork gain, `TVD=0.0027` |
| **`W7-9`** | Unified `1M→8M` Runtime Pipeline | `547.19 MiB <= 600 MiB` VRAM, `12.25 GiB` DDR5, `73.2%` PCIe dedup, `93.4%` Hot-KV hit rate |
| **`W7-10`** | `Superblock-4096` MoE Sorter + `DIG-MTP` + Preflight | `70.45% → 93.57%` WMMA in `0.249 ms` · `DIG-MTP -72 MiB` · `WorkstationPreflightDoctor` |

---

## 9. Wave-7E / 7F / 7G Verification & Paket #7 Lean-4 Proofs (`daa3574..a2cffbf`, 2026-12-24) `[C]` & `[M]`

Verified, committed & pushed across **`daa3574` (Wave-7E)** and **`a2cffbf` (Wave-7F+7G)** (`0 %` GPU test gate; GPU parity binaries compiled offline, pending live GPU execution).

### A. Offline CPU Test Gate & Build `[C]`

| Gate | Result | Detail |
| :--- | :--- | :--- |
| **CPU CTests** | **`79 / 79` PASS (`100 %`)** | `17.73 s`, `0 %` GPU |
| **Offline GPU Targets** | **Clean compile** | `megaslot-serve` + `test_v7_rdna3_gpu_parity` (`191K`, `4` kernels) |

### B. Core-v7 `-286 MiB` VRAM Unlock Complete (Offline / Real-Weight Audited `[C]`/`[M]`)

| Item | Component / Flag | Tag | Verified Evidence |
| :--- | :--- | :---: | :--- |
| **`W7-11`** | `NEFON_MTP_DIG_WINDOW=2048` | `[C]` | **`-71.86 MiB`** VRAM at Native `1M` (`idx_int4` `648.00 → 576.14 MiB`, `795/795` CPU checks) |
| **`W7-16`+`W7-17`** | `NEFON_LORA_INT8_DEVICE` | `[C]` | Zero-expand `Int8Payload` + `RuntimeLoRAManager` `K1s_int8` device staging (**`-165.9 MiB`** VRAM vs BF16 3-slot `r=192`) |
| **`W7-18`** | Tiered `6/5/4` `lm_head` | `[C]`/`[M]` | Real Core-v6 `output.trellis` (`324.00 MiB`, `mul1=0x83dcd12d`) audited on CPU → **`-53.44 MiB`** net VRAM, `511,006/511,006` ASan checks, `0`-bit error vs kernel, `mul1` tail-biting ring `28.32 / 24.26 / 19.42 dB` |

### C. Paket #7 Lean-4 Verification & Wave-7G Landing (`a2cffbf`)

Formal verification (External Gemini): **`Packet7Proofs.lean` `0 sorry`** + **`verify_packet7_math.py` `100 % PASS`** — landed immediately in **`a2cffbf`**:

| Item | Component / Flag | Tag | Verified Evidence |
| :--- | :--- | :---: | :--- |
| **`W7-21`** | **`NEFON_MTP_ADAPTIVE_K=0`** | `[C]` / `[E]` | Unbiased dual-EMA geometric MLE `K*(α)` (`γ=0.7325`) wired into `run_generation` — analytical `[E]` **`+35.97 %`** DE (`α=0.468 → K*=1`) & **`+14.41 %`** Code (`α=0.655 → K*=3`), `100 %` lossless |
| **`W7-22`** | `SplitOrvqCertPruner` + `CausalContentBucketScreener` | `[C]` | Upgraded to **`B*=4 {3,9,28,88}`** (`κ: 17.52 → 3.24`, `5.41×`) + Feasible-16-Pattern (`10,000/10,000 <= naive`, `0` FN) + `CausalContentBucketScreener` (`M_c=sqrt(L)`, `0` future leakage, `0` FN, `9.1× @ 1M`, `22.4× @ 4M`) |
| **`W7-23`** | **`fused_dlc_gemv_lora_w32`** (`nemochonk_v7_rdna3_kernels.cu`) | `[C]` | Real ROCm `gfx1100` ISA: **`VGPR=17, SGPR=26, 0/0 spills, 0 B LDS, 0 VOPD, 2× global_load_b128 ... slc dlc`** (`-96.38 MiB/wave` MALL thrashing eliminated) |

**Explicit Paket #7 Kills:**
- **Unconditional `SpecFork (1+(3,3))`:** beaten by adaptive chains under real `U(M)`.
- **`had_k=16` on heavy tails:** `+5.2..6.7 %` MSE → keep `H_in=128` on `w2`.
- **Naive spherical `E_8-3.5b` on sharp heads:** `2.02×` MSE vs `K4-LM`.

### D. Ops, Tooling & Audit Findings (`daa3574` / `a2cffbf`)

| Item | Component | Tag | Verified Evidence |
| :--- | :--- | :---: | :--- |
| **`W7-14`** | `--preflight-doctor` | `[M]` | Live WSL2 JSON verified |
| **`W7-15`** | `NEFON_INFGRAM_DRAFTER=0` + `POST /api/infgram/ingest` | `[C]` | Wired & CPU-tested (opt-in default `=0`) |
| **`W7-20`** | `Superblock-4096` | `[C]` | **`91.27 %`** Core v6 / **`87.32 %`** Core v7 (`E=512`), **`-58.35 %`** padded FLOPs |
| **`W7-19`** | `B=4/8` & `effort=max<high` Audit | `[C]` | `PriorityTurnGate` single-stream serialization confirmed; `effort=max<high` confirmed **`0` engine bug** |
