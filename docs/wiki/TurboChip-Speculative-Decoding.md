# TurboChip: Lossless Speculative Decoding & `.clm` Suffix Memory

**TurboChip** is MegaSlot's **100% mathematically lossless** speed layer. Every drafted token is verified in parallel against the exact target model (`M=2..7` fused verify graph), so greedy output (`temperature=0.0`) is **bit-identical** to pure `M=1` decoding while running **`1.4×` to `2.8×` faster**.

---

## 1. The Three Layers of TurboChip

1. **`FastMTP-v5-208` (Neural Draft Head — Cold Speedup):**
   - Bundled directly inside `Swift-NemoChonk-95B-v5-EXL3` (`model-00007-of-00007.safetensors`, `465.1 MiB`, `208` EXL3-2b experts).
   - Distilled against `Swift-v5` trunk logits with an adaptive `16,384`-row EXL3-6b WHT-128 draft shortlist (`0 MiB` extra VRAM).
   - Works **immediately on completely unseen prompts** (cold): boosts `M=1` `143.2 tok/s` → **`200.3 tok/s` (`+39.8%`, `66.3%` accept rate)**.
2. **In-Session Prompt Suffix Index (Instant Within-Turn Copy Boost):**
   - Indexes the active prompt, code context, tool outputs, and current generation on CPU with microsecond lookup.
   - Whenever the model quotes identifiers, refactors existing code, or repeats schemas, MegaSlot drafts up to `verify_k_max=6` tokens (`M=7` verify) in a single step — pushing refactoring & codegen above **`240–407 tok/s`**.
3. **Persistent `.clm` Sidecar (`--clm-path`, Cross-Session Warm Boost):**
   - A 64-byte cache-line-aligned suffix table (`NFCLM01` binary format, FNV-1a checksummed, model-weight + tokenizer fingerprinted) that learns exact recurring `n ∈ {3, 4, 8}` token continuations from verified generations and persists them to NVMe on disk.
   - **Cold vs. Warm in Practice:**
     - **TurboChip Cold** (first time seeing a repo/domain, empty `.clm`): relies on `FastMTP-v5` + in-session prompt suffix → **`~199–200 tok/s`**.
     - **TurboChip Warm** (returning to a repo/codebase tomorrow with `--clm-path ./my_repo.clm`): loads the saved `.clm` from NVMe into RAM at startup (`< 100 ms`), immediately predicting project symbols, imports, boilerplate, and idioms from token 1 → **`297 tok/s` mean (`407.5 tok/s` codegen peak, `77.3%` accept rate)** even with `cached_tokens = 0`!

---

## 2. `EVICT` Cost-Based Speculative Planner (`TurboChip v2`)

Speculative decoding on MoE models has a unique cost curve: verifying `M=7` tokens activates more unique experts than `M=1` (`C(7) ≈ 1.94×` on top-10 MoE). Blindly drafting `K=6` on low-predictability prose actually *slows down* generation.

MegaSlot's **EVICT Cost Planner** solves this automatically online:
- Tracks real measured per-source acceptance (`MTP`, `Session Suffix`, `.clm`, `Hybrid`) and real verify wall-time `T_v(k)` per draft length `k ∈ {0..6}`.
- Computes the exact expected `tokens / millisecond` for each candidate `k` (including **`k=0` pure `M=1` fallback** when drafting wouldn't beat `M=1`!).
- Keeps a tiny `1%` probe budget so if the prompt transitions from free-form prose back into structured code or JSON, drafting re-engages immediately.
- Enforces strict **phase-barrier alignment** around `[/THINK]` so a speculative burst never leaks across the thinking/answer boundary.

---

## 3. Recommended Flags & `.clm` Safety

```bash
./megaslot-serve \
  --model ./models/Swift-NemoChonk-95B-v5-EXL3 \
  --mtp --draft-k 3 --verify-k-max 6 \
  --clm-path ./cache/project_x.clm \
  --clm-cold-path ./cache/global_starter.clm   # optional read-only L0 cold tier
```

- **Per-project `.clm` files:** Point `--clm-path` at a project-specific file (e.g. `./cache/backend_repo.clm`) for maximum hit rate without cross-project noise.
- **Automatic model-change safety:** Every `.clm` file embeds a fingerprint of the loaded model weights and tokenizer. If you upgrade from `v5` to `v6`, MegaSlot detects the mismatch cleanly, backs up the old `.clm`, and never feeds stale token IDs.
- **Pure `FastMTP` A/B testing:** Pass `--no-ngram-draft` to benchmark `FastMTP` without suffix/CLM drafting.
- **Pinned multi-agent LoRA (`--lora-pinned`):** Untagged requests automatically inherit a server-level runtime LoRA (`MEGASLOT_LORA_PINNED`) while tagged callers switch cleanly per request.

---

## 4. Async Workspace `.clm` Hunk Ingest (`POST /v1/clm/ingest_workspace`)

Feed active editor diffs or workspace files directly into the `.clm` sidecar **before** the model writes a line of code — boosting first-attempt coding decode speed from **`237.8 t/s` → `427.6 t/s` (`1.80×` vs. cold, `3.02×` vs. `T0`)**:

- **Zero-blocking async slices:** Processes `2,048`-token chunks in the background (safe request cap: `32,768` tokens) and indexes **both raw and JSON-escaped** forms (`tool_use` arguments match seamlessly!).
- **Automatic scope & revision invalidation:** Derives a per-workspace `scope_id` from `workspace` (or `X-MegaSlot-Workspace`) and atomically replaces prior entries when a file's `rev` changes (`replace=true`, draft-only — never corrupts model weights).
- **Verified RX 7900 XTX Gate 6 (`1,536`-tok C++ header):**
  - `T2-Cold`: `237.8 t/s` (`spec 66.3%`, `clm_hits=10`, `clm_acc=7`)
  - **`T2-Ingest` (`rev1`):** **`427.6 t/s`** (**`1.80×` vs. cold, `3.02×` vs. `T0 141.5 t/s`**, `spec 90.6%`, `clm_hits=60`, **`clm_acc=50`**)
  - **`rev2` invalidation (`1,542` tok):** `replaced_delta=1,936`, `queue=0`, `residual_delta=0`

```bash
curl -s http://127.0.0.1:4481/v1/clm/ingest_workspace \
  -H 'Content-Type: application/json' \
  -d '{
    "workspace": "/path/to/my-repo",
    "files": [{"path": "src/cache.hpp", "rev": "abc123", "hunks": ["...code..."]}]
  }'
```

---

## 5. Live Runtime Speed Tier Switching (`POST /api/config`)

Switch `TurboChip` tiers live without restarting `megaslot-serve` (`turbo: 0 | 1 | 2`, `evict`, `clm_spec`, `clm_autosave`). Verified **bit-exact parity (`T0 == T1 == T2`, 384 tok)** on RX 7900 XTX:

| Tier | Config | Decode `tok/s` | Speedup vs. `T0` | Notes |
|---|---|---:|---:|---|
| **`T0`** | `M=1` pure core (`turbo: 0`) | `141.9 t/s` | `1.00×` | `0%` spec (baseline verification) |
| **`T1`** | `FastMTP` (`turbo: 1`) | **`200.0 t/s`** | **`1.41×`** | `58.9%` spec acceptance |
| **`T2 Cold`** | `FastMTP` + suffix (`turbo: 2`, empty `.clm`) | `206.0 t/s` | `1.45×` | Instant in-session copy boost |
| **`T2 Warm`** | `FastMTP` + suffix + warm `.clm` | **`394.4 t/s`** | **`2.78×`** | `86.2%` spec, `92.7%` `.clm` accept *(up to `499 t/s` in steady-state Gate 4b)* |

---

## 6. Pillar #1: `TurboChip v3` Fused MTP Kernels & `[mtp-prof]` (Opt-In)

Four fused MTP kernels (single-graph multi-step predicated draft with Scalar-L0 early-exit and optional closed-form Bellman cumulative survival gates) plus per-turn `[mtp-prof]` timing instrumentation (`MEGASLOT_MTP_PROFILE=1` / `NEFON_MTP_PROFILE=1`) are shipped in the engine.

**Honest Default Decision (`=0` opt-in):** Live RX 7900 XTX (`gfx1100`) A/B testing proved the legacy `MTP_CHAIN_K` scheduling faster than predicated v3 on current silicon:

| Path | Env Toggle | RX 7900 XTX Result (Weighted `tok/s`) | Default |
| :--- | :--- | :---: | :---: |
| **Legacy `MTP_CHAIN_K` scheduling** | `NEFON_TURBOCHIP_V3=0`, `NEFON_NEMOCHONK_SPEC_ALWAYS_D0=0` | **`200.94 / 208.56 wtd tok/s`** | **Default ON** |
| **Opt-in `TurboChip v3` predicated draft** | `NEFON_TURBOCHIP_V3=1` (+ optional `_BELLMAN`, `_GATE_A=0.23`, `_GATE_B0=0.46`) | `194.32 / 202.25 wtd tok/s` | Opt-in (`0`) |

Both `NEFON_TURBOCHIP_V3=0` and `NEFON_NEMOCHONK_SPEC_ALWAYS_D0=0` remain opt-in defaults for reproducible re-testing on future architectures (e.g. RDNA4 / Blackwell) and `Core v6` checkpoints. Enable `MEGASLOT_MTP_PROFILE=1` (alias `NEFON_MTP_PROFILE=1`) to log per-turn `draft / shortlist / verify / kv` timings to `stderr`.

---

## 7. `Core v6` + `FastMTP-v6-256 v3` Live Silicon Results & Wave-13/14 Speculative Backlog

### A. Live Silicon Verified `[M]` — Commit `d350d34` (`Wave 3A` + `Phase B1` + `OP-Diag` Slot 1 on `:4481`)

**`407/407` GPU Gate PASS** (`NEFON_LORA_QKV_2STAGE=1` & `=0`). `10,112 / 10,112` experts (`100%` VRAM), `Slot 0` (`110.76 MiB`) + `Slot 1 Phase B1 EMA` (`55.38 MiB`) + `OP-Diag Slot 1` (`56` tensors, `0.00 MiB` extra VRAM) + `FastMTP-v6-256 v3` + `Decensor v6` = **`23.74 / 24.52 GiB` VRAM** (`~779 MiB` free):

| Workload (`temp=0.0`) | Live `Slot 0 + Slot 1 + OP-Diag` `[M]` | Unloaded Base (`a0=0.0`, `evict=OFF`) `[M]` |
| :--- | :---: | :---: |
| **Short EN Persist** | **`253.5 tok/s`** (`spec_avg=4.19`) | — |
| **Short EN Math** | **`172.7 tok/s`** (`+15.4%`, `spec_avg=2.50`) | `443.9 tok/s` *(warm CLM)* |
| **Short Code** | **`161.5 tok/s`** (`+27.9%`, `spec_avg=2.08`) | `325.6 tok/s` (`avg_acc=3.52`) |
| **Short DE** | **`122.5 tok/s`** (`+34.6%`, `spec_avg=1.18`) | `199.8 tok/s` (`avg_acc=1.38`) |
| **Studio DE Turns** | **`111.6–131.7 tok/s`** (`99.2%` prefix hit on Rewind/Fork) | — |
| **`18.6K` NIAH** | **`128.4 tok/s`** (`+21.0%`, `2,638 tok/s` prefill, Needle PASS) | — |

### B. `FastMTP v7` (`K=10`) & Wave-13/14 Speculative Speed Roadmap
- **`Block-WY GDP-H3` 2-Slot Shadow (`NEFON_GDP_WY_SHADOW=0`, `[C]` `c70aea2`):** Saves **`−271.69 MiB` (`−228.93 MiB` net) @ `K=10`** (and `−150.94 / −123.78 MiB @ K=6`), paying 100% for `Page-BALSA-64` `4M` and unlocking **`FastMTP v7` (`Phase D`)** drop-in (`K=10`) once training completes its full 1,000-step DE+Slot0+1 run.
- **Wave-14 GO #1 — File-Buffer Speculative Edits / Fast-Apply `[E]`:** Draft `k=16..32` tokens straight from the open file buffer, verified in a normal target pass → **`500–1,300 tok/s` lossless** on code edits.
- **Wave-14 GO #2 — `XGrammar-2` / `DOMINO` FSM-Forced-Token-Jumps `[E]`:** **`+10–60%`** on JSON / tool-calls.
- **Wave-13 `CCVS` `[C]`:** `54 MiB` VRAM certified greedy `lm_head` shortlist (`0` false accepts, gated on Carbon review).
- **Explicit Kills:** Never re-introduce tiny diffusion sidecars, `VOPD` on ROCm 7.2 `gfx11`, or cooperative `grid.sync()`.
- **Previously Verified Supporting Updates:** EVICT `FastMTP-v6-256 v3` priors (`{0.74f, 0.62f, 0.52f, 0.44f, 0.36f, 0.28f}`), opt-in Trunk-Seeded MTP Candidate Union (`NEFON_MTP_TRUNK_SEEDED_UNION=0`, `+0.173 MiB` VRAM), and `W3A-5`/`W3A-6` (`kDefaultMaxToolNudges=0`, raw XML disarm, user-prompt quote exclusion — live `[M]`).
