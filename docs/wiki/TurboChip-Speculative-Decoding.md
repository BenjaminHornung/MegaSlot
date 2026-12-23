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

## 7. `Core v6` + `FastMTP-v6-256 v3` Live Silicon Results & EVICT Prior Calibration

### A. Live Silicon Verified `[M]` (`evict=OFF`, `temp=0.0`, `effort=low`, 1× RX 7900 XTX)

`Core v6` keeps **`10,112 / 10,112` experts** (`9,856` trunk + `256` MTP) `100%` VRAM-resident in **`19.52 GiB`** (`23.70 / 24.52 GiB` total VRAM incl. Slot 0 `110.8 MiB`, Slot 2 `27.7 MiB`, Decensor, and `8 MiB` `StreamIndex`). With `evict=OFF` (unthrottling the legacy `k_cap=3` prior):

| Workload | Base (`a0=0.0`) | Active Slot 0 (`a0=1.0`) |
| :--- | :---: | :---: |
| **Code** | **`325.6 tok/s`** (`74.4%` accept, `avg_acc=3.52`) | **`202.9 tok/s`** (`72.0%` accept, `avg_acc=2.84`) |
| **German** | **`199.8 tok/s`** (`52.3%` accept, `avg_acc=1.38`) | **`122.5 tok/s`** (`44.2%` accept, `avg_acc=1.09`) |
| **Math** | **`443.9 tok/s`** (`avg_acc=5.25` warm CLM) | **`169.3 tok/s`** (`avg_acc=2.39`) |

> **Honest Slot-0 Bottleneck Note `[M]`:** Active Slot 0 (`152` targets × 2 stages = `304` serialized HIP launches) costs **`~5.8 ms/step`** on `gfx1100` due to wave-drain launch latency (`~18 µs/launch`, not HBM bandwidth). Targeted by **P2-B** vertical 3-slot fusion (`NEFON_LORA_FUSED_MULTISLOT=1`, `912 → 304` nodes), upcoming horizontal shared-`x` fusion, and **P2-A** `OP-Diag` (`0.00 ms/step`).

### B. Wave-2 Speculative & Verifier Updates `[CPU-verified / Pending GPU Gate]`
- **EVICT `FastMTP-v6-256 v3` Prior Calibration (`nefon/include/evict_planner.hpp`):** Updates `CostBasedDraftPlanner::init_source_priors(DraftSource::Mtp)` to `{0.74f, 0.62f, 0.52f, 0.44f, 0.36f, 0.28f}` (`MAX_K=6`, `t_m1_ms=7.03f`), fixing legacy `k_cap=3` turn-start starvation while continuing to adapt downward online via EMA.
- **Trunk-Seeded MTP Candidate Union (`NEFON_MTP_TRUNK_SEEDED_UNION=0`, opt-in):** Reuses the deduplicated Block-3 trunk union (`U ∪ [eff_past+M-256, eff_past+M)`, `kMtpSeedMaxCap=45,312`, `+0.173 MiB` VRAM) to narrow MTP draft scoring at long context.
- **Post-Think Persistent-Verifier Latch Fix (`nefon/include/nemochonk_http_server.hpp`):** `observe_think_phase(false)` permanently disarms the persistent verifier once the initial thinking phase exits, preventing stray `[THINK]` tokens inside `delta.content` from injecting verification cues into the answer/tool-call stream.
