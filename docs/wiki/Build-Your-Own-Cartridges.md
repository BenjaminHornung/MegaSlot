# Build Your Own Cartridges & MemCards

Build your own **MegaSlot** cartridges and **`0 MiB` MemCard V2.5** memory packs from **your own** Markdown docs, **your own** coding-agent sessions, or **permissive public datasets (MIT / Apache-2.0)** — zero private or author-specific datasets required.

> **Design rule:** Keep fast-changing facts in **MemCard** (CPU RAM, **`0 MiB` VRAM**), workflow/style in **Standard Cartridges** (`15–22 MiB` LoRA), and multi-step reasoning/code/CAD loops in **Power LoopCarts** (`10–27 MiB`, `MAX_ACTIVE_LOOPERS=1`). Train every cartridge fresh from your frozen `Core_0` checkpoint so you can swap, version, or roll back in one click.

> **Runtime vs. training tooling:** `megaslot-serve` itself is pure C++20/CUDA/ROCm with **zero Python at runtime**. Note: the offline Python training/dataset builder scripts referenced below (`build_memcards_core.py`, `living_core_triage.py`, `train_*.py`, `prepare_realworld_nemochonk.py`, `eval_core_v6_600_gate.py`) live in the companion training lab repository (not bundled in `MegaSlot/scripts/`); any developer can also emit the exact JSONL schemas below from custom scripts.

---

## 1. The 3-Slot + `0 MiB` MemCard Mental Model

```mermaid
flowchart LR
    Core["Core_0 (~22 GiB VRAM, frozen)"]
    S0["Slot 0: Thinking Efficiency (~12.4 MiB, reversible alpha_0)"]
    S1["Slot 1: Living Core (~15-22 MiB, your workflow)"]
    S2["Slot 2: Domain Cartridge (Standard 15-22 MiB OR LoopCart 10-27 MiB)"]
    MC["MemCard V2.5 (0 MiB VRAM, CPU RAM / KV-injected)"]

    Core --> S0
    Core --> S1
    Core --> S2
    MC -.->|"facts, versions, ADRs"| Core
```

| Layer | Footprint | Where It Lives | Best For | Update Cadence |
|---|---:|---|---|---|
| **`Core_0`** | ~22 GiB | GPU VRAM (frozen) | Base language, reasoning, multilingual & code fluency | Rarely (major releases) |
| **`Slot 0` — Thinking Efficiency** | ~12.4 MiB | GPU VRAM (reversible `α₀`) | Shorter, sharper `[THINK]` traces without hurting accuracy (e.g. `OPSDC`) | Per `Core` release |
| **`Slot 1` — Living Core (`Δ_t`)** | ~15–55 MiB *(live `Phase B1` `r=32`: `55.38 MiB` EMA BF16)* | GPU VRAM (`OPLoRA` / `Swift-LoRA`, SSL-orthogonal) | Your coding habits, debugging style, and recurring preferences | Weekly / bi-weekly |
| **`Slot 2` — Domain (`Standard S`)** | ~15–22 MiB | GPU VRAM (`--lora-runtime`) | UI/design tone, technical writing, narrow API/domain style | Per domain |
| **`Slot 2` — Domain (`Power LoopCart`)** | ~10–27 MiB *(opt. Expert-Pack ~150 MiB)* | GPU VRAM (`MAX_ACTIVE_LOOPERS=1`) | Multi-step planning, tricky code edits, spatial/CAD reasoning | Per domain (Post-`Core v6` roadmap) |
| **`MemCard V2.5`** | **`0 MiB` VRAM** | CPU RAM + on-demand KV injection | Fast-changing library versions, team ADRs, internal APIs, docs | Anytime (minutes, 0 GPU) |

---

## 2. Track 1 — 5-Minute Quickstart: `0 MiB` MemCard V2.5 (0 GPU, 0 VRAM)

Start here. Most "knowledge gaps" (new framework APIs, deprecated flags, internal naming conventions, ADRs) belong in **MemCard**, never in LoRA weights.

### Step 1: Collect your Markdown docs
Place plain `.md` files (release notes, migration guides, ADRs, API docs) in a local directory such as `./docs/my-stack`.

### Step 2: Compile a CPU-indexed MemCard pack
```bash
# Index a folder of Markdown docs / ADRs into a MemCard pack
python -B scripts/build_memcards_core.py dev-docs \
  --ingest-docs-dir ./docs/my-stack \
  --ingest-pkg my-stack \
  --ingest-version 2.0 \
  --out-dir ./data/memcards/dev-docs \
  --allow-no-benchmark

# Optional: extract leak-guarded MemCards directly from your own local repository
python -B scripts/build_memcards_core.py personal-repos \
  --repo-path ~/my-project \
  --pkg my-project \
  --version 1.0 \
  --out-dir ./data/memcards/personal \
  --allow-no-benchmark

# Optional: build a permissive UI tokens pack offline
python -B scripts/build_memcards_core.py ui-tokens \
  --out-dir ./data/memcards/ui-tokens \
  --offline
```

> **Tip:** If you keep a private holdout evaluation set (`tasks.jsonl`), pass `--benchmark-dir ./my-bench` instead of `--allow-no-benchmark` so any card overlapping your evaluation prompts is filtered out automatically.

### Step 3: Verify recall & latency on CPU
```bash
python -B scripts/build_memcards_core.py verify \
  --ui-dir ./data/memcards/ui-tokens \
  --dev-dir ./data/memcards/dev-docs \
  --personal-dir ./data/memcards/personal
```

Confirm zero errors, healthy card counts, and low query latency. Zero VRAM is consumed.

---

## 3. Track 2 — Build a `Slot 1` Living Core (`Δ_t`) from Your Own Agent Sessions

Turn real problem-solving sessions into a clean, leak-free **SFT + Human-Steered DPO** training set without polluting the base model with stale habits or secrets.

### Supported session log formats (`--source KIND:PATH`)
- **`megaslot`** — Passive daytime capture (`0 W` overhead)
- **`codex_sqlite` / `codex_jsonl`** — Codex SQLite / JSONL session logs
- **`opencode_sqlite`** — OpenCode `opencode.db`
- **`claude_code`** — Claude Code JSONL transcripts
- **`generic_jsonl`** *(or custom JSONL export)* — Any agent formatted as standard `role`/`content` JSONL messages

### How 2-Stage Triage works

```mermaid
flowchart TD
    Cap["Daytime Agent Sessions (0 W passive capture)"]
    S1["Stage 1: CPU Deterministic Pre-Filter (0 GPU)"]
    LA["Lane A: Verified / Recovery SFT (tests passed, bug fixed)"]
    LB["Lane B: Human-Steered DPO (style / direction correction)"]
    LC["Lane C: Drop (dead ends, unverified guesses, duplicates)"]
    S2["Stage 2: Optional Judge + Fail-Closed Secret Scan + 13-Gram Decontamination"]
    Out["Clean Training Pack (SFT + DPO + 40% anchor replay)"]

    Cap --> S1
    S1 --> LA
    S1 --> LB
    S1 --> LC
    LA --> S2
    LB --> S2
    S2 --> Out
```

- **Lane A (Verified / Recovery SFT):** Concrete sessions where a build, linter, or unit test failed and the agent recovered to a verified passing state.
- **Lane B (Non-Empirical Human-Steered DPO):** Places where *you* corrected direction, clarity, brevity, or architecture (`chosen` = steered outcome, `rejected` = earlier draft).
- **Lane C (Drop):** Noisy retries, abandoned branches, boilerplate dumps, or unverified claims.
- **Fail-closed safety:** Secret scanning (API keys, tokens, private URLs) and 13-gram `--bench-tasks` decontamination run *before* writing any artifact.

### Running `living_core_triage.py`
`scripts/living_core_triage.py` reads every source strictly read-only (`?mode=ro` for SQLite stores), redacts secrets *before* hashing/classification, runs 13-gram holdout decontamination, and emits `agentic_sft.jsonl`, `human_steered_dpo.jsonl`, `memcard_candidates.jsonl`, and `staging_status.json`:

```bash
python -B scripts/living_core_triage.py \
  --source megaslot:./data/living_core/capture \
  --source claude_code:~/.claude/projects \
  --source codex_sqlite:~/.codex/thread_history_1.sqlite \
  --source opencode_sqlite:~/.local/share/opencode/opencode.db \
  --out-dir ./data/living_core/staging \
  --bench-tasks ./my-bench/tasks.jsonl \
  --judge cpu_heuristic \
  --anchor-ratio 0.40
```

- `--judge`: `cpu_heuristic` (0 GPU deterministic triage), `local_megaslot` (batches shortlisted Lane-B pairs against local `Core` while honoring `GPU-IDLE-GUARD`), `export_import` (`--export-judge-batch` / `--import-judge-results` for external/manual review), or `none`.
- `--bench-tasks`: point to **your own** holdout `tasks.jsonl` so zero 13-gram overlaps ever enter training.
- `--exclude-path-patterns`: skip sensitive workspace substrings before extraction.
- `--dry-run`: validate source discovery, lane counts, and fail-closed secret scanning without writing final artifacts.

### Preparing public MIT / Apache-2.0 datasets
When building a general-purpose or domain cartridge without personal logs, source permissive **MIT** or **Apache-2.0** datasets (e.g., open coding, tool-use, math, or technical documentation corpora) and run anti-leak holdout splits via `scripts/prepare_realworld_nemochonk.py`:

```bash
python -B scripts/prepare_realworld_nemochonk.py \
  --sft-dir ./data/my_public_sft_corpus \
  --bench-dir ./my-bench \
  --heldout-jsonl ./my-bench/extra_holdout.jsonl \
  --think-anchor-jsonl ./data/think_anchors.jsonl \
  --think-anchor-ratio 0.08 \
  --out-dir ./data/prepared_sft \
  --seed 2026
```

*(Pass optional multilingual balancing flags such as `--min-de-fraction` / `--de-upsample` only if you want to enforce a specific non-English language ratio in your corpus.)*

---

## 4. Track 3 — Build a Custom Domain Cartridge (`Slot 2` & `Slot 0`)

### Decision guide: Which artifact should you build?

| You Want To Teach... | Choose | Why |
|---|---|---|
| Exact API versions, flags, changelogs, team ADRs, private docs | **`MemCard V2.5`** | Editable in seconds, zero forgetting, **`0 MiB` VRAM** |
| Tone, UI/design craft, concise reporting, domain phrasing | **`Slot 2 Standard S`** *(`Swift-LoRA` / `OPLoRA`)* | `15–22 MiB`, fast to train, stackable with `Slot 0` & `Slot 1` |
| Deep multi-step coding, hard debugging, spatial/CAD planning | **`Slot 2 Power LoopCart`** *(optional Expert-Pack ~150 MiB)* | Iterative latent refinement (`MAX_ACTIVE_LOOPERS=1`, Post-`Core v6` roadmap) |
| Shorter, crisper `[THINK]` chains globally | **`Slot 0` (`OPSDC`)** | Reversible `α₀`, `~12.4 MiB`, applies cleanly across tasks |

### Minimal JSONL schemas (copy-paste templates)

#### A. SFT / Verified Trajectory (`train_sft.jsonl`)
```json
{"id": "sft_001", "messages": [{"role": "user", "content": "Fix the off-by-one error in paginate()."}, {"role": "assistant", "reasoning_content": "Check slice end index: page is 1-based, so start=(page-1)*size.", "content": "Changed start = page * size to start = (page - 1) * size and added boundary tests."}]}
{"id": "sft_002", "messages": [{"role": "user", "content": "Run tests and summarize the failure."}, {"role": "assistant", "reasoning_content": "Inspect the failing assertion before suggesting a patch.", "content": "1 failed in test_auth.py: expired tokens returned 200 instead of 401."}]}
```

#### B. Human-Steered DPO / Clarity-CPO (`train_dpo.jsonl`)
Set `"human_gold": true` only for genuine human-steered preference pairs.

```json
{"id": "dpo_001", "human_gold": true, "prompt": [{"role": "user", "content": "Explain why the cache missed."}], "chosen": [{"role": "assistant", "reasoning_content": "Compare normalized keys.", "content": "The key differed by trailing slash normalization (`/api/v1` vs `/api/v1/`). Normalize keys before hashing."}], "rejected": [{"role": "assistant", "reasoning_content": "Maybe the cache is full or cold or TTL expired.", "content": "Caches can miss for many reasons including eviction, expiration, or hashing bugs."}]}
```

*(Keep `"chosen"` grounded and concise. In `train_clarity_cpo_nemochonk.py`, `--reject-chosen-slop`, `--min-claim-support`, and `--human-gold-min-claim-support` filter generic filler automatically.)*

### Hardware targets

| Target | Typical Hardware | Cost | Recommended Setup |
|---|---|---|---|
| **Standalone Local 24 GB GPU** | 1× 24 GiB consumer GPU + system RAM offload | **Zero cloud cost** | `--dtype bfloat16 --batch-size 1 --grad-accum 16 --grad-ckpt --pin-cpu-experts`, rank `16` or `32`, keep `Core_0` frozen |
| **Optional Remote 96 GB GPU** | 1× 96 GiB workstation/cloud GPU | Burst / pay-as-you-go | Larger `--batch-size`, `--max-len 4096`, full `--use-oplora` sweep & `OPSDC` distillation |

### Training commands

#### Option 1: `Slot 1` / `Slot 2` Preference Cartridge (`train_clarity_cpo_nemochonk.py`)
```bash
# Always dry-run on CPU first to validate flags and environment
CUDA_VISIBLE_DEVICES="" python -B scripts/train_clarity_cpo_nemochonk.py --dry-run

# Real training run (fresh from frozen Core_0 with OPLoRA protection)
python -B scripts/train_clarity_cpo_nemochonk.py \
  --model-dir /path/to/Core_0 \
  --data-path ./data/living_core/train_dpo.jsonl \
  --heldout-jsonl ./my-bench/tasks.jsonl \
  --out-dir ./outputs/slot1_living_core \
  --adapter-name living_core \
  --rank 32 --alpha 16.0 \
  --use-oplora --oplora-topk 16 --oplora-double-sided \
  --reasoning-effort low \
  --require-think-close --reject-chosen-slop \
  --batch-size 1 --grad-accum 16 --max-len 4096 \
  --lr 2e-5 --epochs 1 --grad-ckpt --seed 2026
```

#### Option 2: `Slot 0` Thinking-Efficiency Cartridge (`train_opsdc_nemochonk.py`)
```bash
CUDA_VISIBLE_DEVICES="" python -B scripts/train_opsdc_nemochonk.py --dry-run

python -B scripts/train_opsdc_nemochonk.py \
  --model-dir /path/to/Core_0 \
  --data-path ./data/opsdc_prompts.jsonl \
  --heldout-jsonl ./my-bench/tasks.jsonl \
  --out-dir ./outputs/slot0_opsdc \
  --teacher-mode base --teacher-context hint --teacher-style clarity \
  --divergence reverse_kl \
  --student-reasoning-effort low \
  --think-close-kl-weight 4.0 --dual-window-kl \
  --batch-size 1 --grad-accum 16 --max-len 4096 \
  --lr 3e-5 --max-steps 320 --seed 2026
```

#### Option 3: `Slot 2` SFT / Coding-Agent LoRA (`train_pi_lora_nemochonk.py`)
> **Critical anti-inflation guard:** Always pass `--bucket-effort-by-think-tokens` when mixing short and long reasoning traces so long `[THINK]` traces are bucketed into `high`/`max` (`0t→none`, `1..550t→low`, `551..1800t→high`, `>1800t→max`) instead of inflating `low` effort.

```bash
python -B scripts/train_pi_lora_nemochonk.py \
  --model-dir /path/to/Core_0 \
  --data-path ./data/living_core/train_sft.jsonl \
  --heldout-jsonl ./my-bench/tasks.jsonl \
  --out-dir ./outputs/slot2_coding \
  --rank 32 --alpha 16.0 \
  --use-oplora --oplora-topk 16 \
  --bucket-effort-by-think-tokens \
  --effort-low-max-tokens 550 --effort-high-max-tokens 1800 \
  --overlong-policy truncate_turns \
  --tool-token-weight 2.0 --think-close-weight 2.0 \
  --batch-size 1 --grad-accum 16 --max-len 4096 \
  --lr 2e-5 --epochs 1 --grad-ckpt --seed 2026
```

---

## 5. Serving Your Cartridges in `megaslot-serve`

Mount one or more runtime LoRA adapters without evicting a single base MoE expert, and optionally pin a default for untagged requests:

```bash
./build-hip/megaslot-serve \
  --model /path/to/Core_0 \
  --lora-runtime living=./outputs/slot1_v1:1.0:phase=all \
  --lora-runtime ui=./outputs/slot2_ui_v1:1.0:phase=answer \
  --lora-pinned living \
  --living-core-dir ./data/living_core \
  --host 127.0.0.1 --port 4481
```

- Switch `--lora-pinned` live at runtime via **`POST /api/config`** (`{ "pinned_lora": "ui" }`, returns `409` if mid-turn) or from **Tab 4 (`SETTINGS`)** in Web UI `v4.1`.
- Lock out all Living Core mutation routes (`POST /v1/living-core/*` → HTTP `403`) via `--living-core-readonly` or the one-way **`LOCK RO`** button.

### Optional `OP-Diag` EXL3 Scale-Shadow (`[C]` `687dc10` — Awaiting Opus + GPU Gate)
For EXL3 Hadamard-scale deltas (`exl3_gains_delta.safetensors`), Wave-3A adds zero-VRAM-overhead scale-shadow slots (not live until Opus + GPU gate passes):
- `--opdiag-slot0 <path[:scale]>` / `NEFON_OPDIAG_SLOT0`
- `--opdiag-slot1 <path[:scale]>` / `NEFON_OPDIAG_SLOT1`
- `--opdiag-slot2 <path[:scale]>` / `NEFON_OPDIAG_SLOT2`
- Supports both 2-scale (**`Phase B1`**, `56` tensors) and 4-scale (**`Phase C-1`**, `112` tensors) checkpoints against an immutable Host-RAM binary16 base shadow embedded losslessly into FP32 (`28.88 MiB` Host RAM for 2-scale `Core v6`, `0.00 MiB` VRAM, `0.00 ms/step`, `0` ULP swap-drift). Active slot metadata is exposed in `/api/stats.opdiag` (and `/api/ui-snapshot.opdiag`).

---

## 6. Safety & Promotion Gates (Never Ship a Regression!)

1. **Train fresh from frozen `Core_0`** — never chain-stack unverified adapters. Mix **`40%` anchor replay** (`--anchor-ratio 0.40`) of general reasoning, code, and language traces to prevent catastrophic forgetting.
2. **Enable `OPLoRA` + strict holdout decontamination** — pass `--use-oplora --oplora-topk 16` and `--heldout-jsonl ./my-bench/tasks.jsonl` on every run.
3. **Run `Canary-64` & paired 600-item gates** — verify closure (`[THINK]`/`[/THINK]`), valid tool-call JSON, language ID, and zero repetition loops, then evaluate against `Core_0`:
   ```bash
   # Synthetic CPU self-test
   CUDA_VISIBLE_DEVICES="" python -B scripts/eval_core_v6_600_gate.py --dry-run-cpu

   # Real paired evaluation (candidate vs Core_0 baseline)
   python -B scripts/eval_core_v6_600_gate.py \
     --input-json ./evals/paired_results.json \
     --output-json ./evals/gate_verdict.json \
     --output-md ./evals/GATE_VERDICT.md
   ```
   *(Add `--allow-small-n-dry-run` only for smoke tests under 600 items.)*
4. **Domain verifier check & `LoopCart` cap** — verify zero silent regressions on builds, tests, or tool schemas; enforce **`MAX_ACTIVE_LOOPERS=1`** for `Power LoopCart` adapters.
5. **1-Click Rollback** — store every promoted adapter in a versioned directory (`./outputs/slot1_v1/`, `./outputs/slot1_v2/`) with its training config and `GATE_VERDICT.md`; roll back by flipping the active symlink or calling `POST /v1/living-core/rollback` (or setting `Slot 0` `α₀ = 0`).

---

## 7. One-Afternoon Starter Checklist

```text
[ ] 1. Docs -> MemCard V2.5 (5 min, 0 GPU, 0 MiB VRAM)
       python -B scripts/build_memcards_core.py dev-docs --ingest-docs-dir ./docs/my-stack --ingest-pkg my-stack --ingest-version 1.0 --out-dir ./data/memcards/dev-docs --allow-no-benchmark
       python -B scripts/build_memcards_core.py verify --dev-dir ./data/memcards/dev-docs

[ ] 2. Holdout Benchmark Created (strictly never trained on!)
       ./my-bench/tasks.jsonl

[ ] 3. Sessions Triaged or Public MIT/Apache-2.0 JSONL Prepared
       - Secret scan clean & 13-gram decontaminated against ./my-bench/tasks.jsonl
       - 40% anchor replay included

[ ] 4. Fresh Cartridge Trained from Frozen Core_0
       - OPLoRA enabled (--use-oplora --oplora-topk 16)
       - --bucket-effort-by-think-tokens enabled when mixing short + long [THINK]
       - CPU --dry-run passed first

[ ] 5. Paired Promotion Gate Passed, Mounted & Versioned
       - Canary-64 green & eval_core_v6_600_gate.py verdict == GO
       - Mounted via --lora-runtime / --lora-pinned (previous version kept for rollback)
```

### Quick Starter Config (`cartridge.env` template)
```bash
export CORE_0_DIR="/path/to/Core_0"
export SESSIONS_DIR="$HOME/my-sessions"
export BENCH_JSONL="./my-bench/tasks.jsonl"
export DATA_DIR="./data/living_core"
export OUT_DIR="./outputs/slot1_v1"
export SEED=2026
export ANCHOR_RATIO=0.40
export MAX_ACTIVE_LOOPERS=1
```

---

## Related Documentation

- **[Retro Console Web UI (`v4.1`)](Retro-Console-Web-UI.md)** — Tab 3 (`LIVING CORE & TRAINING`) and `/v1/living-core/*` API contract
- **[CLI & Environment Flags](CLI-and-Environment-Flags.md)** — `--lora-runtime`, `--lora-pinned`, `--living-core-dir`, `--living-core-readonly`, and `POST /api/config`
- **[RX 7900 XTX Benchmarks](Benchmarks-RX-7900-XTX.md)** — Effort matrices, Post-`Core v6` roadmap, and verified silicon gates
