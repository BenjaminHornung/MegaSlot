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
