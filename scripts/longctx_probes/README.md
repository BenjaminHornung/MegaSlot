# Block-0 Long-Context Probes & Offline 8-Layer Verification Suite

Zero-risk measurement harness for `Core v6` (`1M → 4M+` native & `10M–100M` hybrid) per `MASTER_COUNCIL_BLUEPRINT_4M_AND_100M.md`.

> **Safety Rule:** Compiling and `--self-test` / `--dry-run` modes use **0% GPU**. Do **NOT** execute `probe_wsl2_pinned` or run live HTTP evaluations against `:4481` / `:4482` until Block-0 GPU execution is explicitly approved.

## Tools

| File | Purpose | Dependencies |
|---|---|---|
| `probe_wsl2_pinned.cpp` | Resolves `rocm-systems#15959` vs `~6.5 GiB` WSL2 `/dev/dxg` pinned-RAM cap in ~10 s (`mono` `1.0..9.5 GiB` + `864 MiB` `tok_embeddings` + `512/256 MiB` slabs to `9.5 GiB`). | WSL `hipcc` (ROCm 7.2+) |
| `eval_corev6_longctx.py` | Deterministic OpenAI-compatible `/v1/chat/completions` eval across `64K..4M`: 10-depth NIAH, 4-needle, 2/3-hop bridge chains, 3-revision temporal override; exact one-sided 95% Clopper-Pearson LCB + TTFT / prefill / decode tok/s. | Pure Python stdlib |
| `analyze_8layer_keys.py` | Offline 8-layer real-key analyzer: exact `BALSA` (`T_k = S^{-1/2} U^T L_q^T`), raw `BALSA` vs `Subspace-WHT` (signed & pure `H_64`) INT4 SQNR & Top-2048 recall, `W-BALSA` (Tikhonov `1e-2` floor, dequantized-INT4 `FP8 E4M3FN ceil` tail norm, tight negative-head penalty bound), `RQ-BALSA` (`28 B/tok` + `2%` OOD Vault + `512 KiB` bitset + `64 B` Host tails, plus `18 B/tok` fallback), `Page-BALSA` (`10-bit` `64K` intra-chunk buckets, `68 B/bucket` = `34.0 MiB @ 4M × 8L`), `Split-BALSA` vs `BALSA+MORV` (5% RaBitQ Vault), `4-block` cross-layer overlap, needle-rank slope, and `k = 2048→4096→8192` dilution. | Python + NumPy |

## Exact Commands

### 0. CPU-Only Self-Tests (0% GPU — Safe Anytime)
```bash
# Compile-only (WSL, do NOT run binary without sign-off!)
hipcc -x hip -O2 -Wall -Wextra -std=c++17 --offload-arch=gfx1100 \
  scripts/longctx_probes/probe_wsl2_pinned.cpp \
  -o /tmp/megaslot_b0_test/probe_wsl2_pinned

# Python harness self-tests (in-process mock server + synthetic 8-layer keys)
python3 scripts/longctx_probes/eval_corev6_longctx.py --self-test
python3 scripts/longctx_probes/analyze_8layer_keys.py --self-test \
  --json-out /tmp/megaslot_b0_test/analyze_selftest.json \
  --md-out /tmp/megaslot_b0_test/analyze_selftest.md
```

### 1. Run After Opus Sign-Off (GPU / Live Endpoint)
```bash
# (A) WSL2 pinned-memory probe (~10 s, prints JSON verdict on stdout)
/tmp/megaslot_b0_test/probe_wsl2_pinned --json-out /tmp/megaslot_b0_test/wsl2_pinned.json

# (B) Core v6 baseline eval on live server (N >= 100 trials/task for >=95% CP gate!)
python3 scripts/longctx_probes/eval_corev6_longctx.py \
  --url http://127.0.0.1:4481 --model core-v6 \
  --lengths 64K,128K,252K --trials 100 \
  --out-dir /tmp/megaslot_b0_test/eval_baseline

# (C) Offline 8-layer real-key dump analysis (0% GPU once dumped)
python3 scripts/longctx_probes/analyze_8layer_keys.py \
  --input /path/to/corev6_8layer_dump.npz \
  --json-out /tmp/megaslot_b0_test/real_8layer.json \
  --md-out /tmp/megaslot_b0_test/real_8layer.md
```

### 2. Dump Format for `analyze_8layer_keys.py`
- **Single `.npz`:** `k_0..k_7` `(N, D)` and `q_0..q_7` `(M, H, D)` (`f32`, `f16`, or `uint16` BF16); optional `w_0..w_7` `(H,)` signed ReLU weights, `needle_idx` `(M, R)`, `needle_q_mask` `(M,)`, `attn_mass_0..attn_mass_7` `(M, N)`.
- **Directory mode:** `meta.json` (`n_layers, d_head, n_heads, seq_len, n_queries, dtype`) + `layer_{l}_keys.bin`, `layer_{l}_queries.bin`, optional `layer_{l}_weights.bin`, `layer_{l}_attn.bin`, `needle_idx.json`.

## Block-0 Go / No-Go Gates

| Probe | Gate / Verdict | Downstream Action |
|---|---|---|
| `probe_wsl2_pinned` | `ZERO_COPY_4M_OK` (`864 MiB` + `8.5 GiB` K4V2 succeeds via mono or `512/256 MiB` slabs) | Enable slabbed zero-copy Host-KV up to `4M` in Block 6 |
| `probe_wsl2_pinned` | `NEED_PAGEABLE_BOUNCE_RING` (caps below `9.34 GiB`, e.g. `~6.5 GiB`) | Activate Pageable-DDR5 + `64 MiB` pinned bounce ring in Block 6 |
| `eval_corev6_longctx.py` | One-sided 95% Clopper-Pearson LCB `>= 95%` (`59/59` min, `99/100` @ `N=100`) | Locks `Core v6` baseline across `64K/128K/252K` (`512K/1M/4M` in later blocks) |
| `analyze_8layer_keys.py` (`BALSA`) | `0` false negatives + `<= 15%` survivors (`0.20%` / `1M` equiv.) in `>= 6/8` layers | Greenlights Block 4 (`BALSA` kernel); check `Subspace-WHT` SQNR gain for INT4 |
| `analyze_8layer_keys.py` (`W-BALSA`) | `Tikhonov 1e-2` (`S_reg = max(S, 1e-2·S[0])`), `int4_fp8_ceil` (`0` viol / `0` FN vs dequant INT4), tight neg-head bound (`w_h·ReLU(pre_h - e_h)` upper / `w_h·ReLU(pre_h + e_h)` lower for `w_h < 0`) | Compares `raw S^{-1/2}` vs `Tikhonov 1e-2`, checks FP32-norm / FP8-RN FN traps, logs neg-head pruning savings (`pp`) |
| `analyze_8layer_keys.py` (`RQ-BALSA`) | `RQ-BALSA-28` (`896 MiB` base + `34.6 MiB` 2% Vault + `0.5 MiB` bitset) & `RQ-BALSA-18` fallback (`576 MiB` base), `0` viol / `0` FN | Reports 2-stage & VRAM-only Bulk/OOD recall, `7-row` union survivor/host-fetch %, and `4M` PCIe (`MiB/step` & `ms/step` @ `64 B` tails) |
| `analyze_8layer_keys.py` (`Page-BALSA`) | `10-bit` ordered `BALSA` prefix sign buckets (`1,024`/chunk, `68 B/bucket` = `34.0 MiB @ 4M × 8L`), `0` viol / `0` FN | Measures exact lossless bucket/key skip % across `cert_lower`, `branch_and_bound` (0-oracle heap), and `oracle_tau` vs `W-BALSA` sign control |
| `analyze_8layer_keys.py` (`MORV` vs `Split-BALSA`) | Compare `4M` VRAM (`~458–682 MiB` vs `1,152 MiB`) + PCIe/step + OOD needle recall | Picks `Split-BALSA` vs `RQ-BALSA` vs `BALSA+MORV` for Block 6 (`4M` native) |
| `analyze_8layer_keys.py` (Overlap) | Adjacent `4-block` Top-K overlap `< 50%` → `NO_INDEXCACHE` | Confirms dropping `IndexCache` (full per-layer `BALSA` indexing) |
| **Block-0 40-Layer `Delta-Seam` KL Gate** | Reminder: before locking hybrid `10M–100M` `Delta-Seam`, run the **40-layer `Delta-Seam` KL divergence gate** on real `Core v6` checkpoints (not covered by 8-layer DSA key dumps!) | Blocks `Delta-Seam` promotion until all 40 layers pass KL gate alongside Block-0 DSA probes |

### Report Sections / Columns (`analyze_8layer_keys.py`)
- **Sec. 5 — `W-BALSA` Soundness:** `Floored Modes`, `cond(S_reg)`, `||T_k||_2`, `Pref/Tail SQNR (dB)`, `Bulk Rec`, `OOD Rec`, `OOD ||k_tail||`, `Surv @0.2%/0.05%`, `Cert Viol/FN`, plus 4-way tail-norm ablation (`fp32_exact`, `fp32_fp8_ceil`, `int4_fp8_rn`, `int4_fp8_ceil`) tracking exact Cauchy-Schwarz norm failures (`norm < ||k_hat_tail||_2`), worst deficit %, empirical query viol/FN, and tight vs loose negative-head bound savings.
- **Sec. 6 — `RQ-BALSA` (`28 B` & `18 B` fallback):** `2-Stage Bulk/OOD Rec` (matches full INT4), `VRAM-Only Bulk/OOD Rec`, `2% Vault OOD Cap`, `1-Row Surv @0.05%`, `7-Row Union Surv / Host-Fetch @0.05%`, `4M VRAM Base (+Vault+Bitset)`, `4M PCIe (64B tails)`, `Viol / FN`.
- **Sec. 7 — `Page-BALSA` (`10-bit` `64K` Buckets):** `cert_lower` Bkt/Key Skip, `branch_and_bound` Bkt/Key Skip (best-first descending `U_P`, exact Top-K heap), `oracle_tau` Bkt/Key Skip, `W-BALSA` sign-code control Bkt Skip, `FN`.
