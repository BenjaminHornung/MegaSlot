#!/usr/bin/env python3
"""Offline 8-layer DSA key & query analyzer for Core v6 (Block 0).

Ingests dumped real Core v6 keys & queries across ALL 8 DSA layers and evaluates:
  1. Exact BALSA balanced basis (T_k = S^{-1/2} U^T L_q^T, T_q = T_k^{-T}) per layer
     with certified lossless signed-ReLU Cauchy-Schwarz upper/lower bounds.
  2. Raw BALSA vs BALSA + Subspace-WHT (pure H_64) vs BALSA + Signed Subspace-WHT
     vs WHT-128 baseline:
       (a) Survivor fraction at k/N = 1.6%, 0.4%, 0.2%, 0.05% (64K..4M equiv.),
           plus 1-byte ceiling-quantized tail norm verification (0 false negatives).
       (b) Symmetric per-row INT4 quantization SQNR (dB), prefix crest factor, and
           Top-2048 recall (explicitly diagnosing whether BALSA creates INT4 outliers
           that Subspace-WHT eliminates!).
  3. Split-BALSA vs BALSA + MORV (5% Outlier-RaBitQ Vault) quality + VRAM/Host-RAM/PCIe
     budgets at 4M and 8M tokens (bulk recall AND OOD rare-needle recall!).
  4. Pairwise 4-block-strided DSA cross-layer Top-K overlap (8x8 matrix).
  5. Needle-rank growth vs N (linear fit + R^2) and attention dilution at k = 2048 -> 4096 -> 8192.

Supported Input Formats
-----------------------
Option A — Single `.npz` file (`--input dump.npz`):
  Required keys (for l in 0..n_layers-1, default n_layers=8):
    k_{l}          : float32/float16/uint16(bf16) array of shape (N, D), D=128
    q_{l}          : float32/float16/uint16(bf16) array of shape (M, H, D)
  Optional keys:
    w_{l}          : float32 array of shape (H,) signed ReLU head weights (default: +1)
    needle_idx     : int array of shape (M,) or (M, R) listing needle token indices per query
    needle_q_mask  : bool array of shape (M,) marking queries that target an OOD needle
    attn_mass_{l}  : float32 array of shape (M, N) true attention weights (if dumped)

Option B — Raw binary dump directory (`--input dump_dir/`):
  meta.json:
    {
      "n_layers": 8, "d_head": 128, "n_heads": 32, "seq_len": 131072,
      "n_queries": 32, "dtype": "bf16" | "f16" | "f32"
    }
  Per layer l in 0..n_layers-1:
    layer_{l}_keys.bin     : raw row-major (N, D)
    layer_{l}_queries.bin  : raw row-major (M, H, D)
    layer_{l}_weights.bin  : optional raw float32 (H,)
    layer_{l}_attn.bin     : optional raw float32 (M, N)
  Optional:
    needle_idx.json        : nested list [[idx, ...], ...] of length M
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Constants (Core v6 DSA topology & byte-accounting)
# ---------------------------------------------------------------------------

N_DSA_LAYERS_DEFAULT = 8
RANK_PREFIX_DEFAULT = 64
SURVIVOR_RATIOS: tuple[float, ...] = (0.016, 0.004, 0.002, 0.0005)  # ~64K/128K, 512K, 1M, 4M at k=2048
DILUTION_KS: tuple[int, ...] = (2048, 4096, 8192)
PCIE_GB_S_EFF = 24.0  # Realistic PCIe 4.0 x16 effective host->GPU BW on RX 7900 XTX

# External Gemini Carbon W-BALSA / RQ-BALSA / Page-BALSA constants (MASTER_COUNCIL_BLUEPRINT §6)
TIKHONOV_FLOOR_REL = 1e-2
RQ_BALSA_VAULT_FRAC = 0.02
RQ_BALSA_HOST_TAIL_BYTES = 64.0      # 48B INT4 (dims 32..127) + 4B scales + 12B meta/pad
RQ_BALSA_VAULT_BYTES_PER_TOK = 54.0  # 48B INT4 (dims 32..127) + 4B (2xFP16) scales + 2B uint16 chunk-local id
RQ_BALSA_BITSET_MIB = 0.5            # 512 KiB = 4M / 8 bits (7-row union bitset, reused across layers)
RQ_BALSA_DECODE_ROWS = 7             # M=7 decode/MTP union window
PAGE_BALSA_N_BITS = 10               # 1,024 angular buckets per 64K chunk
PAGE_BALSA_CHUNK_SIZE = 65536        # 64K tokens per chunk
PAGE_BALSA_BYTES_PER_BUCKET = 68.0   # 64B FP8 centroid + 2B FP16 ceil rho_P + 2B FP16 ceil R_P (= 34.0 MiB @ 4M x 8L)


# ---------------------------------------------------------------------------
# Helpers: dtype decoding, WHT, exact signed-ReLU scoring, INT4, RaBitQ
# ---------------------------------------------------------------------------

def decode_bf16_or_float(arr: np.ndarray, dtype_tag: str | None = None) -> np.ndarray:
    """Convert f32/f16 or bf16-stored-as-uint16 arrays into float32."""
    if dtype_tag == "bf16" or (arr.dtype == np.uint16):
        u32 = arr.astype(np.uint32) << 16
        return u32.view(np.float32)
    return arr.astype(np.float32, copy=False)


def sylvester_hadamard(n: int) -> np.ndarray:
    """Return orthonormal n x n Walsh-Hadamard matrix (n must be power of 2)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def make_subspace_wht(d: int, r: int, signed: bool, seed: int) -> np.ndarray:
    """Block-diagonal orthogonal transform applying WHT separately on [0:r] and [r:d]."""
    h_p = sylvester_hadamard(r)
    h_r = sylvester_hadamard(d - r)
    if signed:
        rng = np.random.default_rng(seed)
        s_p = rng.choice([-1.0, 1.0], size=r)
        s_r = rng.choice([-1.0, 1.0], size=d - r)
        h_p = h_p * s_p[None, :]
        h_r = h_r * s_r[None, :]
    out = np.zeros((d, d), dtype=np.float64)
    out[:r, :r] = h_p
    out[r:, r:] = h_r
    return out


def safe_cholesky_spd(mat: np.ndarray) -> np.ndarray:
    """Cholesky factor L (mat = L L^T) with escalating diagonal jitter if needed."""
    sym = 0.5 * (mat + mat.T)
    diag_mean = float(np.mean(np.diag(sym)))
    jitter = max(1e-12, diag_mean * 1e-8)
    eye = np.eye(sym.shape[0], dtype=np.float64)
    for _ in range(12):
        try:
            return np.linalg.cholesky(sym + jitter * eye)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, max(1e-10, diag_mean * 1e-6))
    return eigvecs * np.sqrt(eigvals)[None, :]


def compute_balsa_basis(
    k: np.ndarray,
    q: np.ndarray,
    reg_rel: float = 1e-6,
    tikhonov_floor: float = 0.0,
) -> dict[str, Any]:
    """Compute exact BALSA balanced basis per layer in FP64.

    With C_k = L_k L_k^T and C_q = L_q L_q^T:
      SVD(L_k^T L_q) = V S U^T
      T_k = S_reg^{-1/2} U^T L_q^T
      T_q = S_reg^{+1/2} U^T L_q^{-1} = T_k^{-T}
    where S_reg = max(S, tikhonov_floor * S[0]) when tikhonov_floor > 0.
    Check (exact biorthogonality holds for ANY positive S_reg!):
      T_q T_k^T = I
      T_k C_k T_k^T = diag(S^2 / S_reg)   (= S when tikhonov_floor == 0)
      T_q C_q T_q^T = S_reg               (= S when tikhonov_floor == 0)
    """
    k64 = k.astype(np.float64)
    q64 = q.reshape(-1, q.shape[-1]).astype(np.float64)
    d = k64.shape[1]

    ck = (k64.T @ k64) / float(k64.shape[0])
    cq = (q64.T @ q64) / float(q64.shape[0])
    eye = np.eye(d, dtype=np.float64)
    ck = ck + (reg_rel * max(float(np.trace(ck)) / d, 1e-12)) * eye
    cq = cq + (reg_rel * max(float(np.trace(cq)) / d, 1e-12)) * eye

    lk = safe_cholesky_spd(ck)
    lq = safe_cholesky_spd(cq)

    # SVD of L_k^T L_q avoids squaring the condition number.
    _, s, ut = np.linalg.svd(lk.T @ lq, full_matrices=True)
    s_floor = np.maximum(s, s[0] * 1e-10)
    if tikhonov_floor > 0.0:
        sigma_reg = np.maximum(s_floor, tikhonov_floor * s_floor[0])
        n_floored = int(np.sum(s_floor < tikhonov_floor * s_floor[0]))
    else:
        sigma_reg = s_floor
        n_floored = 0

    inv_sqrt_s = 1.0 / np.sqrt(sigma_reg)
    sqrt_s = np.sqrt(sigma_reg)

    tk = (inv_sqrt_s[:, None] * ut) @ lq.T
    lq_inv = np.linalg.solve(lq, eye)
    tq = (sqrt_s[:, None] * ut) @ lq_inv

    # Verify exact biorthogonality and theoretical covariance balance.
    biorth_err = float(np.max(np.abs(tq @ tk.T - eye)))
    cov_k_bal = tk @ ck @ tk.T
    cov_q_bal = tq @ cq @ tq.T
    exp_cov_k = np.diag((s_floor ** 2) / sigma_reg)
    exp_cov_q = np.diag(sigma_reg)
    cov_err_k = float(np.linalg.norm(cov_k_bal - exp_cov_k) / max(np.linalg.norm(exp_cov_k), 1e-12))
    cov_err_q = float(np.linalg.norm(cov_q_bal - exp_cov_q) / max(np.linalg.norm(exp_cov_q), 1e-12))

    # Tail energy share after r=64.
    r = min(RANK_PREFIX_DEFAULT, d // 2)
    tail_energy_frac = float(np.sum(s_floor[r:]) / np.sum(s_floor))
    cond_s = float(s_floor[0] / s_floor[-1])
    cond_sigma_reg = float(sigma_reg[0] / sigma_reg[-1])
    tk_op_norm = float(np.linalg.norm(tk, 2))
    tq_op_norm = float(np.linalg.norm(tq, 2))

    return {
        "tk": tk,
        "tq": tq,
        "s": s_floor,
        "sigma_reg": sigma_reg,
        "tikhonov_floor": tikhonov_floor,
        "n_floored_modes": n_floored,
        "biorth_err": biorth_err,
        "cov_err_k": cov_err_k,
        "cov_err_q": cov_err_q,
        "tail_energy_frac": tail_energy_frac,
        "cond_s": cond_s,
        "cond_sigma_reg": cond_sigma_reg,
        "tk_op_norm": tk_op_norm,
        "tq_op_norm": tq_op_norm,
    }


def score_signed_relu(q: np.ndarray, k: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact DSA signed-ReLU score s(m, n) = sum_h w_h * ReLU(q_{m,h} . k_n).

    Args:
      q: (M, H, D) float32
      k: (N, D) float32
      w: (H,) float32 (may contain both positive and negative weights!)
    Returns:
      scores: (M, N) float32
    """
    m, h, d = q.shape
    n = k.shape[0]
    out = np.empty((m, n), dtype=np.float32)
    k_t = k.T  # (D, N)
    w_row = w.astype(np.float32, copy=False)
    for mi in range(m):
        dots = q[mi] @ k_t  # (H, N)
        np.maximum(dots, 0.0, out=dots)
        out[mi] = w_row @ dots
    return out


def _eval_signed_relu_bounds(
    qp: np.ndarray,
    kp: np.ndarray,
    qn_tail: np.ndarray,
    kn_tail: np.ndarray,
    w: np.ndarray,
    target_scores: np.ndarray,
    ratios: tuple[float, ...],
    loose_neg_upper: bool = False,
) -> dict[str, Any]:
    """Evaluate signed-ReLU Cauchy-Schwarz bounds against target_scores.

    For w_h >= 0:
      lower_h = w_h * ReLU(pre_h - e_h)
      upper_h = w_h * ReLU(pre_h + e_h)
    For w_h < 0 (exact tighter penalty lower bound |w_h| * ReLU(pre_h - e_h)):
      lower_h = w_h * ReLU(pre_h + e_h)   (exact upper bound on penalty -> score lower bound)
      upper_h = w_h * ReLU(pre_h - e_h)   (exact lower bound on penalty -> score upper bound;
                                           0.0 when loose_neg_upper=True)
    where e_h = ||q_h_tail||_2 * kn_tail.
    """
    m, h, _ = qp.shape
    n = kp.shape[0]
    w32 = w.astype(np.float32, copy=False)
    pos_mask = w32 >= 0.0
    kp_t = kp.T

    upper = np.empty((m, n), dtype=np.float32)
    lower = np.empty((m, n), dtype=np.float32)
    for mi in range(m):
        zp = qp[mi] @ kp_t
        eh = qn_tail[mi][:, None] * kn_tail[None, :]
        hi_arg = np.where(pos_mask[:, None], zp + eh, zp - eh)
        lo_arg = np.where(pos_mask[:, None], zp - eh, zp + eh)
        np.maximum(hi_arg, 0.0, out=hi_arg)
        np.maximum(lo_arg, 0.0, out=lo_arg)
        if loose_neg_upper:
            hi_contrib = np.where(pos_mask[:, None], hi_arg, 0.0)
            upper[mi] = w32 @ hi_contrib
        else:
            upper[mi] = w32 @ hi_arg
        lower[mi] = w32 @ lo_arg

    tol = 1e-4 * (np.abs(target_scores) + 1.0)
    bound_violations = int(np.sum((target_scores > upper + tol) | (target_scores < lower - tol)))

    by_ratio: dict[str, dict[str, Any]] = {}
    for ratio in ratios:
        k_top = max(1, min(n - 1, int(round(ratio * n))))
        surv_cert = []
        fn_count = 0
        for mi in range(m):
            ex_row = target_scores[mi]
            up_row = upper[mi]
            lo_row = lower[mi]
            tau_cert = float(np.partition(lo_row, n - k_top)[n - k_top])
            tol_tau = 1e-4 * (abs(tau_cert) + 1.0)
            keep = up_row >= (tau_cert - tol_tau)
            surv_cert.append(float(np.mean(keep)))
            top_idx = np.argpartition(ex_row, n - k_top)[n - k_top :]
            fn_count += int(np.sum(~keep[top_idx]))
        by_ratio[f"{ratio*100:.2f}%"] = {
            "ratio": ratio,
            "k_top": k_top,
            "survivor_mean": float(np.mean(surv_cert)),
            "survivor_p95": float(np.percentile(surv_cert, 95)),
            "false_negatives": fn_count,
        }

    return {
        "bound_violations": bound_violations,
        "by_ratio": by_ratio,
        "upper": upper,
        "lower": lower,
    }


def eval_wbalsa_soundness(
    label: str,
    balsa_info: dict[str, Any],
    q_rot: np.ndarray,
    k_rot: np.ndarray,
    w: np.ndarray,
    exact_fp32_scores: np.ndarray,
    r: int,
    k_eval: int,
    needle_idx: np.ndarray | None,
    needle_q_mask: np.ndarray | None,
) -> dict[str, Any]:
    """Evaluate W-BALSA (R-WHT-64 + R-WHT-64) soundness upgrades against dequantized INT4 scores.

    Tests:
      1. Raw S^{-1/2} vs Tikhonov-floored S_reg^{-1/2} (bulk/OOD recall, norm amplification, survivors).
      2. Tail-norm source/rounding ablation vs full dequantized INT4 score s_hat:
           - fp32_exact:    ||k_tail||_2 (FP32, no INT4, no ceil)
           - fp32_fp8_ceil: fp8_e4m3fn_ceil(||k_tail||_2) (FP32-derived, ceil)
           - int4_fp8_rn:   fp8_e4m3fn_rn(||k_hat_tail||_2) (dequant INT4, round-to-nearest)
           - int4_fp8_ceil: fp8_e4m3fn_ceil(||k_hat_tail||_2) (certified W-BALSA -> 0 FN!)
      3. Tight exact negative-head upper bound w_h * ReLU(pre_h - e_h) (lower bound on penalty
         |w_h| * ReLU(z) for w_h < 0) vs loose upper bound 0.0 (dropping negative heads).
    """
    kp = k_rot[:, :r].astype(np.float32, copy=False)
    kr = k_rot[:, r:].astype(np.float32, copy=False)
    qp = q_rot[:, :, :r].astype(np.float32, copy=False)
    qr = q_rot[:, :, r:].astype(np.float32, copy=False)

    k_hat_p = quantize_int4_sym_rows(kp)
    k_hat_r = quantize_int4_sym_rows(kr)
    k_hat = np.concatenate([k_hat_p, k_hat_r], axis=1)
    s_hat = score_signed_relu(q_rot, k_hat, w)

    qn_tail = np.linalg.norm(qr, axis=2).astype(np.float32)
    kn_fp32 = np.linalg.norm(kr, axis=1).astype(np.float32)
    kn_int4 = np.linalg.norm(k_hat_r, axis=1).astype(np.float32)

    kn_fp32_fp8_ceil, scale_fp32 = quantize_fp8_e4m3fn(kn_fp32, mode="ceil")
    kn_int4_fp8_rn, _ = quantize_fp8_e4m3fn(kn_int4, mode="rn")
    kn_int4_fp8_ceil, scale_int4 = quantize_fp8_e4m3fn(kn_int4, mode="ceil")

    norm_modes = {
        "fp32_exact": kn_fp32,
        "fp32_fp8_ceil": kn_fp32_fp8_ceil,
        "int4_fp8_rn": kn_int4_fp8_rn,
        "int4_fp8_ceil": kn_int4_fp8_ceil,
    }
    norm_results: dict[str, Any] = {}
    cert_res = None
    for nm, kn_vec in norm_modes.items():
        br = _eval_signed_relu_bounds(qp, k_hat_p, qn_tail, kn_vec, w, s_hat, SURVIVOR_RATIOS, loose_neg_upper=False)
        if nm == "int4_fp8_ceil":
            cert_res = br
        norm_results[nm] = {
            "bound_violations": br["bound_violations"],
            "total_false_negatives": sum(v["false_negatives"] for v in br["by_ratio"].values()),
            "fn_by_ratio": {rk: v["false_negatives"] for rk, v in br["by_ratio"].items()},
            "survivors_by_ratio": {rk: round(v["survivor_mean"], 4) for rk, v in br["by_ratio"].items()},
            "cs_norm_failures": int(np.sum(kn_vec < kn_int4 * (1.0 - 1e-6))),
            "n_tokens": int(kn_int4.shape[0]),
            "worst_norm_deficit_pct": round(
                float(np.max((kn_int4 - kn_vec) / np.maximum(kn_int4, 1e-12)) * 100.0), 3
            ),
        }

    # Tight vs loose negative-head bound comparison using certified int4_fp8_ceil tail norm.
    loose_res = _eval_signed_relu_bounds(
        qp, k_hat_p, qn_tail, kn_int4_fp8_ceil, w, s_hat, SURVIVOR_RATIOS, loose_neg_upper=True
    )
    assert cert_res is not None
    tight_surv = {rk: round(v["survivor_mean"], 4) for rk, v in cert_res["by_ratio"].items()}
    loose_surv = {rk: round(v["survivor_mean"], 4) for rk, v in loose_res["by_ratio"].items()}
    neg_head_savings_pp = {
        rk: round((loose_res["by_ratio"][rk]["survivor_mean"] - cert_res["by_ratio"][rk]["survivor_mean"]) * 100.0, 2)
        for rk in cert_res["by_ratio"]
    }

    # Recall of full dequantized INT4 score against exact FP32 score.
    bulk_rec = topk_recall(exact_fp32_scores, s_hat, k_eval)
    ood_rec = (
        needle_recall_at_k(s_hat, needle_idx, needle_q_mask, k_eval)
        if (needle_idx is not None and needle_q_mask is not None)
        else None
    )

    # OOD tail norm diagnostics (catches blow-up when raw S^{-1/2} amplifies near-null modes).
    ood_tail_norm_mean = None
    if needle_idx is not None and needle_q_mask is not None:
        q_inds = np.nonzero(needle_q_mask)[0]
        n = k_rot.shape[0]
        uniq_n = sorted({int(x) for mi in q_inds for x in np.atleast_1d(needle_idx[mi]) if 0 <= int(x) < n})
        if uniq_n:
            ood_tail_norm_mean = float(np.mean(kn_int4[uniq_n]))

    diff_norm = kn_int4 - kn_fp32
    return {
        "label": label,
        "tikhonov_floor": balsa_info["tikhonov_floor"],
        "n_floored_modes": balsa_info["n_floored_modes"],
        "cond_s_raw": round(balsa_info["cond_s"], 2),
        "cond_sigma_reg": round(balsa_info["cond_sigma_reg"], 2),
        "tk_op_norm": round(balsa_info["tk_op_norm"], 3),
        "tq_op_norm": round(balsa_info["tq_op_norm"], 3),
        "biorth_err": balsa_info["biorth_err"],
        "cov_err_k": balsa_info["cov_err_k"],
        "cov_err_q": balsa_info["cov_err_q"],
        "sqnr_db_prefix": round(sqnr_db(kp, k_hat_p), 2),
        "sqnr_db_tail": round(sqnr_db(kr, k_hat_r), 2),
        "bulk_recall": round(bulk_rec, 5),
        "ood_needle_recall": round(ood_rec, 5) if ood_rec is not None else None,
        "ood_tail_norm_mean": round(ood_tail_norm_mean, 3) if ood_tail_norm_mean is not None else None,
        "tail_norm_fp8_scale_int4": scale_int4,
        "tail_norm_fp8_scale_fp32": scale_fp32,
        "tail_norm_int4_gt_fp32_frac": round(float(np.mean(diff_norm > 0.0)), 4),
        "tail_norm_int4_minus_fp32_max": round(float(np.max(diff_norm)), 5),
        "tail_norm_fp8_ceil_inflation_mean_pct": round(
            float(np.mean((kn_int4_fp8_ceil - kn_int4) / np.maximum(kn_int4, 1e-12)) * 100.0), 2
        ),
        "tail_norm_ablation": norm_results,
        "neg_head_tight_survivors": tight_surv,
        "neg_head_loose_survivors": loose_surv,
        "neg_head_savings_pp": neg_head_savings_pp,
        "loose_neg_bound_violations": loose_res["bound_violations"],
        "cert_bound_violations": cert_res["bound_violations"],
        "cert_false_negatives": norm_results["int4_fp8_ceil"]["total_false_negatives"],
    }


def _eval_7row_union_stats(
    keep_mat: np.ndarray,
    vault_mask: np.ndarray,
    n_tokens_4m: int,
    n_layers: int,
    host_tail_bytes: float,
    window: int = RQ_BALSA_DECODE_ROWS,
) -> dict[str, Any]:
    """Compute M=7 decode/MTP union survivor %, host-fetch %, and 4M PCIe (MiB/step & ms/step)."""
    m = keep_mat.shape[0]
    if m <= window:
        unions = [np.logical_or.reduce(keep_mat, axis=0)]
    else:
        unions = [np.logical_or.reduce(keep_mat[i : i + window], axis=0) for i in range(m - window + 1)]
    union_total = [float(np.mean(u)) for u in unions]
    union_host = [float(np.mean(u & (~vault_mask))) for u in unions]
    host_frac = float(np.mean(union_host))
    bytes_per_step = float(n_tokens_4m) * float(n_layers) * host_frac * host_tail_bytes
    mib_per_step = bytes_per_step / float(1024 * 1024)
    ms_per_step = (bytes_per_step / (PCIE_GB_S_EFF * 1e9)) * 1000.0
    return {
        "n_windows": len(unions),
        "union_survivor_mean": float(np.mean(union_total)),
        "union_host_fetch_mean": host_frac,
        "pcie_4m_mib_per_step": round(mib_per_step, 2),
        "pcie_4m_ms_per_step": round(ms_per_step, 3),
    }


def _run_rq_balsa_tier(
    name: str,
    bytes_per_tok: int,
    q_rot: np.ndarray,
    k_hat_p: np.ndarray,
    k_hat_m: np.ndarray,
    k_hat_t: np.ndarray,
    k_vram_m: np.ndarray,
    r_k_exact: np.ndarray,
    w: np.ndarray,
    exact_fp32_scores: np.ndarray,
    s_hat_full: np.ndarray,
    k_eval: int,
    vault_frac: float,
    needle_idx: np.ndarray | None,
    needle_q_mask: np.ndarray | None,
    n_layers: int,
) -> dict[str, Any]:
    """Evaluate one RQ-BALSA tier (28 B/tok primary or 18 B/tok fallback) with 2% highest-r_k Vault."""
    m, h, _ = q_rot.shape
    n = k_hat_p.shape[0]
    qp = q_rot[:, :, :32]
    qm = q_rot[:, :, 32:96]
    qt = q_rot[:, :, 96:128]
    q_tail_norm = np.linalg.norm(q_rot[:, :, 32:128], axis=2).astype(np.float32)

    r_k_fp8_ceil, fp8_scale = quantize_fp8_e4m3fn(r_k_exact, mode="ceil")

    # Select 2% OOD Vault strictly by highest r_k_fp8_ceil (tie-break by r_k_exact).
    n_vault = max(1, int(round(vault_frac * n)))
    order_key = r_k_fp8_ceil.astype(np.float64) * 1e6 + r_k_exact.astype(np.float64)
    vault_idx = np.argpartition(order_key, n - n_vault)[n - n_vault :]
    vault_mask = np.zeros(n, dtype=bool)
    vault_mask[vault_idx] = True

    vault_ood_capture = None
    if needle_idx is not None and needle_q_mask is not None:
        q_inds = np.nonzero(needle_q_mask)[0]
        uniq_n = sorted({int(x) for mi in q_inds for x in np.atleast_1d(needle_idx[mi]) if 0 <= int(x) < n})
        if uniq_n:
            vault_ood_capture = float(np.mean(vault_mask[uniq_n]))

    # Effective VRAM representation: exact [k_hat_m, k_hat_t] on 2% Vault, tier approx on 98%.
    k_eff_m = k_vram_m.copy()
    k_eff_t = np.zeros_like(k_hat_t)
    k_eff_m[vault_mask] = k_hat_m[vault_mask]
    k_eff_t[vault_mask] = k_hat_t[vault_mask]
    r_k_eff = r_k_fp8_ceil.copy()
    r_k_eff[vault_mask] = 0.0

    # VRAM-only score (0 PCIe control).
    k_vram_full = np.concatenate([k_hat_p, k_eff_m, k_eff_t], axis=1)
    s_vram_only = score_signed_relu(q_rot, k_vram_full, w)
    vram_only_bulk = topk_recall(exact_fp32_scores, s_vram_only, k_eval)
    vram_only_ood = (
        needle_recall_at_k(s_vram_only, needle_idx, needle_q_mask, k_eval)
        if (needle_idx is not None and needle_q_mask is not None)
        else None
    )

    # Certified 2-stage score bounds (VRAM prefilter -> fetch 64 B Host tails for non-vault survivors).
    w32 = w.astype(np.float32, copy=False)
    pos_mask = w32 >= 0.0
    kp_t = k_hat_p.T
    km_t = k_eff_m.T
    kt_t = k_eff_t.T

    upper = np.empty((m, n), dtype=np.float32)
    lower = np.empty((m, n), dtype=np.float32)
    for mi in range(m):
        pre = (qp[mi] @ kp_t) + (qm[mi] @ km_t) + (qt[mi] @ kt_t)
        eh = q_tail_norm[mi][:, None] * r_k_eff[None, :]
        hi_arg = np.where(pos_mask[:, None], pre + eh, pre - eh)
        lo_arg = np.where(pos_mask[:, None], pre - eh, pre + eh)
        np.maximum(hi_arg, 0.0, out=hi_arg)
        np.maximum(lo_arg, 0.0, out=lo_arg)
        upper[mi] = w32 @ hi_arg
        lower[mi] = w32 @ lo_arg

    tol = 1e-4 * (np.abs(s_hat_full) + 1.0)
    bound_violations = int(np.sum((s_hat_full > upper + tol) | (s_hat_full < lower - tol)))

    n_4m = 4 * 1024 * 1024
    by_ratio: dict[str, Any] = {}
    total_fn = 0
    for ratio in (0.002, 0.0005):
        rk = f"{ratio*100:.2f}%"
        k_top = max(1, min(n - 1, int(round(ratio * n))))
        keep_mat = np.zeros((m, n), dtype=bool)
        fn_count = 0
        for mi in range(m):
            tau_cert = float(np.partition(lower[mi], n - k_top)[n - k_top])
            tol_tau = 1e-4 * (abs(tau_cert) + 1.0)
            keep = upper[mi] >= (tau_cert - tol_tau)
            keep_mat[mi] = keep
            top_idx = np.argpartition(s_hat_full[mi], n - k_top)[n - k_top :]
            fn_count += int(np.sum(~keep[top_idx]))
        total_fn += fn_count
        single_surv = float(np.mean(keep_mat))
        single_host = float(np.mean(keep_mat & (~vault_mask[None, :])))
        u7 = _eval_7row_union_stats(keep_mat, vault_mask, n_4m, n_layers, RQ_BALSA_HOST_TAIL_BYTES)
        by_ratio[rk] = {
            "k_top": k_top,
            "single_survivor_mean": round(single_surv, 4),
            "single_host_fetch_mean": round(single_host, 4),
            "union7_survivor_mean": round(u7["union_survivor_mean"], 4),
            "union7_host_fetch_mean": round(u7["union_host_fetch_mean"], 4),
            "pcie_4m_mib_per_step": u7["pcie_4m_mib_per_step"],
            "pcie_4m_ms_per_step": u7["pcie_4m_ms_per_step"],
            "false_negatives": fn_count,
        }

    # Exact 2-stage certified recall == full dequantized INT4 recall (0 FN verified above).
    bulk_rec_2stage = topk_recall(exact_fp32_scores, s_hat_full, k_eval)
    ood_rec_2stage = (
        needle_recall_at_k(s_hat_full, needle_idx, needle_q_mask, k_eval)
        if (needle_idx is not None and needle_q_mask is not None)
        else None
    )

    mib = float(1024 * 1024)
    base_vram_4m_mib = (n_4m * n_layers * float(bytes_per_tok)) / mib
    vault_vram_4m_mib = (n_4m * n_layers * vault_frac * RQ_BALSA_VAULT_BYTES_PER_TOK) / mib
    total_vram_4m_mib = base_vram_4m_mib + vault_vram_4m_mib + RQ_BALSA_BITSET_MIB

    return {
        "name": name,
        "bytes_per_tok": bytes_per_tok,
        "vault_frac": vault_frac,
        "vault_ood_capture": round(vault_ood_capture, 4) if vault_ood_capture is not None else None,
        "rk_fp8_scale": fp8_scale,
        "rk_mean": round(float(np.mean(r_k_exact)), 3),
        "rk_p95": round(float(np.percentile(r_k_exact, 95)), 3),
        "rk_non_vault_max": round(float(np.max(r_k_fp8_ceil[~vault_mask])), 3) if np.any(~vault_mask) else 0.0,
        "bulk_recall_2stage": round(bulk_rec_2stage, 5),
        "ood_recall_2stage": round(ood_rec_2stage, 5) if ood_rec_2stage is not None else None,
        "bulk_recall_vram_only": round(vram_only_bulk, 5),
        "ood_recall_vram_only": round(vram_only_ood, 5) if vram_only_ood is not None else None,
        "vram_4m_base_mib": round(base_vram_4m_mib, 2),
        "vram_4m_vault_mib": round(vault_vram_4m_mib, 2),
        "vram_4m_bitset_mib": RQ_BALSA_BITSET_MIB,
        "vram_4m_total_mib": round(total_vram_4m_mib, 2),
        "bound_violations": bound_violations,
        "total_false_negatives": total_fn,
        "by_ratio": by_ratio,
    }


def eval_rq_balsa(
    q_balsa_reg: np.ndarray,
    k_balsa_reg: np.ndarray,
    w: np.ndarray,
    exact_fp32_scores: np.ndarray,
    k_eval: int,
    vault_frac: float,
    needle_idx: np.ndarray | None,
    needle_q_mask: np.ndarray | None,
    n_layers: int,
    seed: int,
) -> dict[str, Any]:
    """Simulate RQ-BALSA-28 (28 B/tok) and RQ-BALSA-18 (18 B/tok fallback) on Tikhonov W-BALSA basis.

    Block-diagonal orthogonal transform: diag(R-WHT-32, R-WHT-64, R-WHT-32).
      - Dims  0..31: R-WHT-32 INT4 (16B + 2B FP16 scale = 18B in RQ-28; 16B + 1B FP8 scale in RQ-18)
      - Dims 32..95: R-WHT-64 1-bit RaBitQ-Sign (8B + 1B FP8 scale = 9B in RQ-28; dropped in RQ-18)
      - Residual norm r_k: 1B FP8 E4M3FN ceil norm of (k_hat_tail - k_vram_tail)
      - 2% highest-r_k OOD Vault: 54B/vault_tok (34.56 MiB @ 4M x 8L) holding exact INT4 dims 32..127
      - 64B-aligned Host tails: 48B INT4 (dims 32..127) + 4B scales + 12B meta/pad
    """
    d = k_balsa_reg.shape[1]
    if d != 128:
        raise ValueError(f"RQ-BALSA simulator expects d_head=128 (32+64+32 split), got {d}")

    rng = np.random.default_rng(seed)
    blocks = []
    for sz in (32, 64, 32):
        h_blk = sylvester_hadamard(sz)
        sgn = rng.choice([-1.0, 1.0], size=sz)
        blocks.append(h_blk * sgn[None, :])
    rot = np.zeros((128, 128), dtype=np.float64)
    rot[0:32, 0:32] = blocks[0]
    rot[32:96, 32:96] = blocks[1]
    rot[96:128, 96:128] = blocks[2]

    k_rot = (k_balsa_reg.astype(np.float64) @ rot.T).astype(np.float32)
    q_rot = (q_balsa_reg.astype(np.float64) @ rot.T).astype(np.float32)

    # Full dequantized INT4 targets (shared Host 64 B tail holds [k_hat_m, k_hat_t]).
    k_hat_p_fp16 = quantize_int4_sym_rows(k_rot[:, 0:32])
    k_hat_p_fp8 = quantize_int4_sym_rows_fp8_scale(k_rot[:, 0:32])
    k_hat_m = quantize_int4_sym_rows(k_rot[:, 32:96])
    k_hat_t = quantize_int4_sym_rows(k_rot[:, 96:128])

    s_hat_28 = score_signed_relu(q_rot, np.concatenate([k_hat_p_fp16, k_hat_m, k_hat_t], axis=1), w)
    s_hat_18 = score_signed_relu(q_rot, np.concatenate([k_hat_p_fp8, k_hat_m, k_hat_t], axis=1), w)

    # RQ-BALSA-28 middle tier: 1-bit RaBitQ-Sign on dequantized INT4 k_hat_m (8 B signs + 1 B FP8 scale).
    b_m = np.where(k_hat_m >= 0.0, 1.0, -1.0).astype(np.float32)
    norm_sq_m = np.sum(k_hat_m.astype(np.float64) ** 2, axis=1)
    l1_m = np.sum(np.abs(k_hat_m.astype(np.float64)), axis=1)
    alpha_raw = np.where(l1_m > 1e-12, norm_sq_m / np.maximum(l1_m, 1e-12), 0.0).astype(np.float32)
    alpha_fp8, _ = quantize_fp8_e4m3fn(alpha_raw, mode="rn")
    k_rq_m = b_m * alpha_fp8[:, None]

    res_m_28 = k_hat_m - k_rq_m
    r_k_28 = np.sqrt(
        np.sum(res_m_28.astype(np.float64) ** 2, axis=1) + np.sum(k_hat_t.astype(np.float64) ** 2, axis=1)
    ).astype(np.float32)

    # RQ-BALSA-18 fallback: drops 9 B middle tier (residual is full INT4 dims 32..127).
    k_zero_m = np.zeros_like(k_hat_m)
    r_k_18 = np.sqrt(
        np.sum(k_hat_m.astype(np.float64) ** 2, axis=1) + np.sum(k_hat_t.astype(np.float64) ** 2, axis=1)
    ).astype(np.float32)

    tier_28 = _run_rq_balsa_tier(
        "RQ-BALSA-28", 28, q_rot, k_hat_p_fp16, k_hat_m, k_hat_t, k_rq_m, r_k_28,
        w, exact_fp32_scores, s_hat_28, k_eval, vault_frac, needle_idx, needle_q_mask, n_layers,
    )
    tier_18 = _run_rq_balsa_tier(
        "RQ-BALSA-18 (fallback)", 18, q_rot, k_hat_p_fp8, k_hat_m, k_hat_t, k_zero_m, r_k_18,
        w, exact_fp32_scores, s_hat_18, k_eval, vault_frac, needle_idx, needle_q_mask, n_layers,
    )
    return {
        "rq28": tier_28,
        "rq18": tier_18,
    }


def _eval_page_balsa_single_code(
    q_rot: np.ndarray,
    k_hat_p: np.ndarray,
    k_hat_t: np.ndarray,
    k_code_src: np.ndarray,
    w: np.ndarray,
    s_hat: np.ndarray,
    n_bits: int,
    ratios: tuple[float, ...],
    chunk_size: int = PAGE_BALSA_CHUNK_SIZE,
) -> dict[str, Any]:
    """Simulate intra-chunk 10-bit angular bucketing (68 B/bucket = 34.0 MiB @ 4M x 8L)."""
    import heapq

    n, r = k_hat_p.shape
    m = q_rot.shape[0]
    bits = min(n_bits, r)
    bit_weights = (1 << np.arange(bits, dtype=np.int32))
    qp = q_rot[:, :, :r].astype(np.float32, copy=False)
    qr = q_rot[:, :, r:].astype(np.float32, copy=False)
    qn_p = np.linalg.norm(qp, axis=2).astype(np.float32)  # (M, H)
    qn_t = np.linalg.norm(qr, axis=2).astype(np.float32)  # (M, H)
    kn_t = np.linalg.norm(k_hat_t, axis=1).astype(np.float32)
    w32 = w.astype(np.float32, copy=False)
    pos_mask = w32 >= 0.0

    chunk_starts = list(range(0, n, chunk_size))
    rho_all: list[float] = []
    rp_all: list[float] = []
    mu_norm_all: list[float] = []
    rms_all: list[float] = []
    cnt_min_all: list[int] = []
    cnt_max_all: list[int] = []
    non_empty_counts: list[int] = []
    keys_per_bucket_all: list[float] = []
    bucket_bound_violations = 0

    mode_stats: dict[str, dict[str, dict[str, list[float] | int]]] = {
        f"{ratio*100:.2f}%": {
            mn: {"bucket_pruned": [], "key_pruned": [], "fn": 0}
            for mn in ("cert_lower", "branch_and_bound", "oracle_tau")
        }
        for ratio in ratios
    }

    for cs in chunk_starts:
        ce = min(n, cs + chunk_size)
        nc = ce - cs
        kp_c = k_hat_p[cs:ce]
        kt_norm_c = kn_t[cs:ce]
        src_c = k_code_src[cs:ce, :bits]
        # Chunk-center signs only for bucket ID assignment (keeps inner products exact!).
        centered = src_c - np.mean(src_c, axis=0, keepdims=True)
        codes = (centered >= 0.0).astype(np.int32) @ bit_weights

        order = np.argsort(codes, kind="mergesort")
        codes_sorted = codes[order]
        split_pts = np.flatnonzero(np.diff(codes_sorted)) + 1
        groups = np.split(order, split_pts) if nc > 0 else []

        b_ne = len(groups)
        non_empty_counts.append(b_ne)
        keys_per_bucket_all.append(float(nc) / float(max(b_ne, 1)))

        mu_f32 = np.empty((b_ne, r), dtype=np.float32)
        b_sizes = np.empty(b_ne, dtype=np.int64)
        for bi, idx_arr in enumerate(groups):
            b_sizes[bi] = idx_arr.shape[0]
            mu_f32[bi] = np.mean(kp_c[idx_arr], axis=0)

        # Exact 68 B/bucket layout: 64 B FP8 centroid + 2 B FP16 ceil rho_P + 2 B FP16 ceil R_P.
        mu_hat, _ = quantize_fp8_e4m3fn(mu_f32, mode="rn")
        rho_raw = np.empty(b_ne, dtype=np.float32)
        rp_raw = np.empty(b_ne, dtype=np.float32)
        for bi, idx_arr in enumerate(groups):
            diffs = kp_c[idx_arr] - mu_hat[bi][None, :]
            dists = np.linalg.norm(diffs, axis=1)
            rho_raw[bi] = float(np.max(dists))
            rms_all.append(float(np.sqrt(np.mean(dists ** 2))))
            mu_norm_all.append(float(np.linalg.norm(mu_hat[bi])))
            rp_raw[bi] = float(np.max(kt_norm_c[idx_arr]))
        cnt_min_all.append(int(np.min(b_sizes)))
        cnt_max_all.append(int(np.max(b_sizes)))

        rho_q = quantize_fp16_ceil(rho_raw)
        rp_q = quantize_fp16_ceil(rp_raw)
        rho_all.extend(rho_q.tolist())
        rp_all.extend(rp_q.tolist())

        mu_t = mu_hat.T  # (r, b_ne)
        s_hat_c = s_hat[:, cs:ce]

        for mi in range(m):
            zc = qp[mi] @ mu_t  # (H, b_ne)
            eh = qn_p[mi][:, None] * rho_q[None, :] + qn_t[mi][:, None] * rp_q[None, :]
            hi_arg = np.where(pos_mask[:, None], zc + eh, zc - eh)
            lo_arg = np.where(pos_mask[:, None], zc - eh, zc + eh)
            np.maximum(hi_arg, 0.0, out=hi_arg)
            np.maximum(lo_arg, 0.0, out=lo_arg)
            u_b = w32 @ hi_arg  # (b_ne,)
            l_b = w32 @ lo_arg  # (b_ne,)

            row_scores = s_hat_c[mi]
            # Verify bucket bound contains EVERY key in EVERY bucket.
            for bi, idx_arr in enumerate(groups):
                b_sc = row_scores[idx_arr]
                bmax = float(np.max(b_sc))
                bmin = float(np.min(b_sc))
                tol_hi = 1e-4 * (abs(bmax) + 1.0)
                tol_lo = 1e-4 * (abs(bmin) + 1.0)
                if bmax > float(u_b[bi]) + tol_hi or bmin < float(l_b[bi]) - tol_lo:
                    bucket_bound_violations += 1

            b_order_u = np.argsort(-u_b, kind="mergesort")
            b_order_l = np.argsort(-l_b, kind="mergesort")
            cum_sizes_l = np.cumsum(b_sizes[b_order_l])

            for ratio in ratios:
                rk = f"{ratio*100:.2f}%"
                k_top = max(1, min(nc - 1, int(round(ratio * nc))))
                top_idx = np.argpartition(row_scores, nc - k_top)[nc - k_top :]
                top_set = set(top_idx.tolist())
                tau_exact = float(np.min(row_scores[top_idx]))

                # 1. Pure bucket lower-bound threshold (zero extra state).
                pos_cov = int(np.searchsorted(cum_sizes_l, k_top, side="left"))
                tau_cert = float(l_b[b_order_l[min(pos_cov, b_ne - 1)]])
                tol_c = 1e-4 * (abs(tau_cert) + 1.0)
                keep_cert = u_b >= (tau_cert - tol_c)
                skipped_c = int(np.sum(~keep_cert))
                skipped_keys_c = int(np.sum(b_sizes[~keep_cert]))
                kept_keys_c: set[int] = set()
                for bi in np.flatnonzero(keep_cert):
                    kept_keys_c.update(groups[int(bi)].tolist())
                fn_c = sum(1 for x in top_set if x not in kept_keys_c)
                mode_stats[rk]["cert_lower"]["bucket_pruned"].append(skipped_c / float(b_ne))
                mode_stats[rk]["cert_lower"]["key_pruned"].append(skipped_keys_c / float(nc))
                mode_stats[rk]["cert_lower"]["fn"] += fn_c

                # 2. Best-first branch-and-bound (descending U_P, exact Top-K heap, 0 oracle!).
                heap: list[float] = []
                visited_b = 0
                visited_keys = 0
                kept_keys_bb: set[int] = set()
                for bi_np in b_order_u:
                    bi = int(bi_np)
                    if len(heap) == k_top:
                        tol_h = 1e-4 * (abs(heap[0]) + 1.0)
                        if float(u_b[bi]) < heap[0] - tol_h:
                            break
                    visited_b += 1
                    idx_arr = groups[bi]
                    visited_keys += int(idx_arr.shape[0])
                    kept_keys_bb.update(idx_arr.tolist())
                    for sc_val in row_scores[idx_arr].tolist():
                        if len(heap) < k_top:
                            heapq.heappush(heap, sc_val)
                        elif sc_val > heap[0]:
                            heapq.heapreplace(heap, sc_val)
                fn_bb = sum(1 for x in top_set if x not in kept_keys_bb)
                mode_stats[rk]["branch_and_bound"]["bucket_pruned"].append((b_ne - visited_b) / float(b_ne))
                mode_stats[rk]["branch_and_bound"]["key_pruned"].append((nc - visited_keys) / float(nc))
                mode_stats[rk]["branch_and_bound"]["fn"] += fn_bb

                # 3. Oracle exact tau_K upper bound on bucket-skip.
                tol_o = 1e-4 * (abs(tau_exact) + 1.0)
                keep_o = u_b >= (tau_exact - tol_o)
                skipped_o = int(np.sum(~keep_o))
                skipped_keys_o = int(np.sum(b_sizes[~keep_o]))
                kept_keys_o: set[int] = set()
                for bi in np.flatnonzero(keep_o):
                    kept_keys_o.update(groups[int(bi)].tolist())
                fn_o = sum(1 for x in top_set if x not in kept_keys_o)
                mode_stats[rk]["oracle_tau"]["bucket_pruned"].append(skipped_o / float(b_ne))
                mode_stats[rk]["oracle_tau"]["key_pruned"].append(skipped_keys_o / float(nc))
                mode_stats[rk]["oracle_tau"]["fn"] += fn_o

    summary_by_ratio: dict[str, Any] = {}
    total_fn = 0
    for rk, mdict in mode_stats.items():
        summary_by_ratio[rk] = {}
        for mn, st in mdict.items():
            total_fn += int(st["fn"])
            summary_by_ratio[rk][mn] = {
                "bucket_pruned_mean": round(float(np.mean(st["bucket_pruned"])), 4),
                "key_pruned_mean": round(float(np.mean(st["key_pruned"])), 4),
                "false_negatives": int(st["fn"]),
            }

    return {
        "n_chunks": len(chunk_starts),
        "non_empty_buckets_mean": round(float(np.mean(non_empty_counts)), 1),
        "mean_keys_per_bucket": round(float(np.mean(keys_per_bucket_all)), 2),
        "cnt_min": int(min(cnt_min_all)) if cnt_min_all else 0,
        "cnt_max": int(max(cnt_max_all)) if cnt_max_all else 0,
        "mean_mu_norm": round(float(np.mean(mu_norm_all)), 3),
        "mean_rms_dist": round(float(np.mean(rms_all)), 3),
        "mean_rho_p": round(float(np.mean(rho_all)), 3),
        "mean_R_p": round(float(np.mean(rp_all)), 3),
        "bucket_bound_violations": bucket_bound_violations,
        "total_false_negatives": total_fn,
        "by_ratio": summary_by_ratio,
    }


def eval_page_balsa(
    q_wbalsa: np.ndarray,
    k_wbalsa: np.ndarray,
    k_balsa_ordered: np.ndarray,
    w: np.ndarray,
    r: int,
    n_layers: int,
) -> dict[str, Any]:
    """Evaluate Page-BALSA (10-bit angular 64K buckets) lossless bucket-skip simulator."""
    k_hat_p = quantize_int4_sym_rows(k_wbalsa[:, :r])
    k_hat_t = quantize_int4_sym_rows(k_wbalsa[:, r:])
    s_hat = score_signed_relu(q_wbalsa, np.concatenate([k_hat_p, k_hat_t], axis=1), w)
    ratios = (0.016, 0.002, 0.0005)

    ordered_res = _eval_page_balsa_single_code(q_wbalsa, k_hat_p, k_hat_t, k_balsa_ordered, w, s_hat, PAGE_BALSA_N_BITS, ratios)
    wht_res = _eval_page_balsa_single_code(q_wbalsa, k_hat_p, k_hat_t, k_wbalsa, w, s_hat, PAGE_BALSA_N_BITS, ratios)

    chunks_4m = (4 * 1024 * 1024) // PAGE_BALSA_CHUNK_SIZE  # 64 chunks
    n_buckets = 1 << PAGE_BALSA_N_BITS  # 1,024
    vram_4m_mib = (chunks_4m * n_layers * n_buckets * PAGE_BALSA_BYTES_PER_BUCKET) / float(1024 * 1024)

    return {
        "n_buckets_per_chunk": n_buckets,
        "bytes_per_bucket": PAGE_BALSA_BYTES_PER_BUCKET,
        "vram_4m_mib": round(vram_4m_mib, 2),
        "balsa_sign_code": ordered_res,
        "wbalsa_sign_code_control": wht_res,
    }


def balsa_bounds_and_survivors(
    q_bal: np.ndarray,
    k_bal: np.ndarray,
    w: np.ndarray,
    exact_scores: np.ndarray,
    r: int,
    ratios: tuple[float, ...],
    quantize_tail_norm_1b: bool = True,
) -> dict[str, Any]:
    """Compute exact certified BALSA upper/lower bounds and lossless survivor fractions.

    For positive head w_h >= 0:
      w_h ReLU(z_P - e_h) <= w_h ReLU(z) <= w_h ReLU(z_P + e_h)
    For negative head w_h < 0:
      w_h ReLU(z_P + e_h) <= w_h ReLU(z) <= w_h ReLU(z_P - e_h)
    where e_h = ||q_R||_2 * ceil_1B(||k_R||_2).
    """
    m, h, _ = q_bal.shape
    n = k_bal.shape[0]

    kp = k_bal[:, :r].astype(np.float32, copy=False)
    kr = k_bal[:, r:].astype(np.float32, copy=False)
    qp = q_bal[:, :, :r].astype(np.float32, copy=False)
    qr = q_bal[:, :, r:].astype(np.float32, copy=False)

    kn_exact = np.linalg.norm(kr, axis=1).astype(np.float32)  # (N,)
    qn = np.linalg.norm(qr, axis=2).astype(np.float32)        # (M, H)

    # 1-byte ceiling-quantized tail norm (guarantees kn_1b >= kn_exact -> 0 false negatives!).
    kmax = float(np.max(kn_exact))
    if quantize_tail_norm_1b and kmax > 0.0:
        step = kmax / 255.0
        q_code = np.ceil(kn_exact / step).clip(0.0, 255.0)
        kn_use = (q_code * step).astype(np.float32)
        # Account for tiny FP32 rounding headroom.
        kn_use = np.maximum(kn_use, kn_exact * (1.0 + 1e-6))
    else:
        kn_use = kn_exact * (1.0 + 1e-6)

    w32 = w.astype(np.float32, copy=False)
    pos_mask = w32 >= 0.0
    neg_mask = ~pos_mask

    kp_t = kp.T  # (r, N)
    upper = np.empty((m, n), dtype=np.float32)
    lower = np.empty((m, n), dtype=np.float32)
    for mi in range(m):
        zp = qp[mi] @ kp_t  # (H, N)
        eh = qn[mi][:, None] * kn_use[None, :]  # (H, N)
        hi_arg = np.where(pos_mask[:, None], zp + eh, zp - eh)
        lo_arg = np.where(pos_mask[:, None], zp - eh, zp + eh)
        np.maximum(hi_arg, 0.0, out=hi_arg)
        np.maximum(lo_arg, 0.0, out=lo_arg)
        upper[mi] = w32 @ hi_arg
        lower[mi] = w32 @ lo_arg

    # Sanity check: certified interval contains exact score (allow tiny FP32 matmul tol).
    tol = 1e-3 * (np.abs(exact_scores) + 1.0)
    bound_violations = int(np.sum((exact_scores > upper + tol) | (exact_scores < lower - tol)))

    by_ratio: dict[str, dict[str, Any]] = {}
    for ratio in ratios:
        k_top = max(1, min(n - 1, int(round(ratio * n))))
        surv_cert = []
        surv_oracle = []
        fn_count = 0
        for mi in range(m):
            ex_row = exact_scores[mi]
            up_row = upper[mi]
            lo_row = lower[mi]
            tau_cert = float(np.partition(lo_row, n - k_top)[n - k_top])
            tau_orac = float(np.partition(ex_row, n - k_top)[n - k_top])
            keep = up_row >= (tau_cert - 1e-4)
            surv_cert.append(float(np.mean(keep)))
            surv_oracle.append(float(np.mean(up_row >= (tau_orac - 1e-4))))

            # Verify zero false negatives vs exact Top-k_top.
            top_idx = np.argpartition(ex_row, n - k_top)[n - k_top :]
            fn_count += int(np.sum(~keep[top_idx]))

        by_ratio[f"{ratio*100:.2f}%"] = {
            "ratio": ratio,
            "k_top": k_top,
            "survivor_mean": float(np.mean(surv_cert)),
            "survivor_p95": float(np.percentile(surv_cert, 95)),
            "oracle_survivor_mean": float(np.mean(surv_oracle)),
            "false_negatives": fn_count,
        }

    # Verify exactness of negative-head handling count.
    return {
        "n_pos_heads": int(np.sum(pos_mask)),
        "n_neg_heads": int(np.sum(neg_mask)),
        "bound_violations": bound_violations,
        "by_ratio": by_ratio,
        "upper": upper,
        "lower": lower,
    }


def _build_fp8_e4m3fn_pos_table() -> np.ndarray:
    """Exact sorted finite non-negative OCP FP8 E4M3FN values (codes 0x00..0x7E, max 448.0)."""
    vals: list[float] = []
    # Subnormals: exp=0, mant=0..7 -> mant * 2^-9
    for m in range(8):
        vals.append(m * (2.0 ** -9))
    # Normals: exp=1..14, mant=0..7 -> (1 + mant/8) * 2^(exp-7)
    for e in range(1, 15):
        for m in range(8):
            vals.append((1.0 + m / 8.0) * (2.0 ** (e - 7)))
    # exp=15, mant=0..6 (mant=7 is NaN)
    for m in range(7):
        vals.append((1.0 + m / 8.0) * (2.0 ** 8))
    return np.asarray(vals, dtype=np.float32)


_FP8_E4M3FN_POS = _build_fp8_e4m3fn_pos_table()
_FP8_E4M3FN_MAX = float(_FP8_E4M3FN_POS[-1])  # 448.0


def quantize_fp8_e4m3fn(x: np.ndarray, mode: str = "ceil") -> tuple[np.ndarray, float]:
    """Fake-quantize float array into OCP FP8 E4M3FN (exact 1 B codes, optional power-of-2 scale).

    Args:
      x: input array (any shape).
      mode: "ceil" (roundTowardPositive, guaranteed out >= x) or "rn" (round-to-nearest).
    Returns:
      (dequant_f32, pow2_scale). Normal-range tensors (max <= 448, >= 0.0625 or 0) use scale=1.0.
    """
    x32 = np.asarray(x, dtype=np.float32)
    if x32.size == 0:
        return x32.copy(), 1.0
    max_abs = float(np.max(np.abs(x32)))
    if max_abs == 0.0 or (0.0625 <= max_abs <= _FP8_E4M3FN_MAX):
        scale = 1.0
    else:
        exp = math.ceil(math.log2(max_abs / _FP8_E4M3FN_MAX))
        scale = float(2.0 ** exp)

    xs = x32 / scale
    tbl = _FP8_E4M3FN_POS
    n_tbl = tbl.shape[0]
    abs_xs = np.abs(xs)

    if mode == "ceil":
        out_pos = np.empty_like(xs)
        pos_mask = xs >= 0.0
        if np.any(pos_mask):
            idx_p = np.clip(np.searchsorted(tbl, xs[pos_mask], side="left"), 0, n_tbl - 1)
            out_pos[pos_mask] = tbl[idx_p]
        if np.any(~pos_mask):
            # Toward +inf for negative numbers means smallest magnitude <= |xs|.
            idx_n = np.clip(np.searchsorted(tbl, abs_xs[~pos_mask], side="right") - 1, 0, n_tbl - 1)
            out_pos[~pos_mask] = -tbl[idx_n]
        out = out_pos
    elif mode == "rn":
        hi = np.clip(np.searchsorted(tbl, abs_xs, side="left"), 0, n_tbl - 1)
        lo = np.clip(hi - 1, 0, n_tbl - 1)
        d_lo = abs_xs - tbl[lo]
        d_hi = tbl[hi] - abs_xs
        choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
        mag = np.where(choose_hi, tbl[hi], tbl[lo])
        out = np.where(xs >= 0.0, mag, -mag)
    else:
        raise ValueError(f"Unsupported FP8 rounding mode: {mode}")

    return (out * scale).astype(np.float32), scale


def quantize_fp16_ceil(x: np.ndarray) -> np.ndarray:
    """Round array toward +infinity into FP16 (guaranteed out >= x for finite values)."""
    x32 = np.asarray(x, dtype=np.float32)
    y16 = x32.astype(np.float16)
    y32 = y16.astype(np.float32)
    needs_up = (y32 < x32) & np.isfinite(y32) & np.isfinite(x32)
    if np.any(needs_up):
        y16 = np.where(needs_up, np.nextafter(y16, np.float16(np.inf)), y16)
    return y16.astype(np.float32)


def quantize_int4_sym_rows(x: np.ndarray) -> np.ndarray:
    """Symmetric per-row INT4 fake quantization (levels in [-7, 7])."""
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(amax > 1e-12, amax / 7.0, 1.0)
    q = np.clip(np.rint(x / scale), -7.0, 7.0)
    return (q * scale).astype(np.float32)


def quantize_int4_sym_rows_fp8_scale(x: np.ndarray) -> np.ndarray:
    """Symmetric per-row INT4 fake quantization with 1 B FP8 E4M3FN row scale (for 18 B layout)."""
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    scale_raw = np.where(amax > 1e-12, amax / 7.0, 1.0)
    scale_q, _ = quantize_fp8_e4m3fn(scale_raw, mode="ceil")
    scale_q = np.where(scale_q > 1e-12, scale_q, 1.0)
    q = np.clip(np.rint(x / scale_q), -7.0, 7.0)
    return (q * scale_q).astype(np.float32)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    if err <= 1e-24:
        return 99.9
    return 10.0 * math.log10(max(sig, 1e-24) / err)


def crest_factor_stats(x: np.ndarray) -> tuple[float, float]:
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1) + 1e-24)
    mx = np.max(np.abs(x.astype(np.float64)), axis=-1)
    cf = mx / rms
    return float(np.mean(cf)), float(np.percentile(cf, 99))


def topk_recall(ref_scores: np.ndarray, approx_scores: np.ndarray, k_eval: int) -> float:
    m, n = ref_scores.shape
    kk = max(1, min(k_eval, n))
    hits = 0.0
    for mi in range(m):
        ref_top = set(np.argpartition(ref_scores[mi], n - kk)[n - kk :].tolist())
        ap_top = np.argpartition(approx_scores[mi], n - kk)[n - kk :].tolist()
        hits += len(ref_top.intersection(ap_top)) / float(kk)
    return hits / float(m)


def needle_recall_at_k(
    scores: np.ndarray,
    needle_idx: np.ndarray,
    needle_q_mask: np.ndarray,
    k_eval: int,
) -> float | None:
    q_indices = np.nonzero(needle_q_mask)[0]
    if len(q_indices) == 0:
        return None
    n = scores.shape[1]
    kk = max(1, min(k_eval, n))
    total = 0
    hits = 0
    for mi in q_indices:
        top_set = set(np.argpartition(scores[mi], n - kk)[n - kk :].tolist())
        row_needles = needle_idx[mi]
        valid = [int(x) for x in np.atleast_1d(row_needles) if 0 <= int(x) < n]
        total += len(valid)
        hits += sum(1 for x in valid if x in top_set)
    return (hits / float(total)) if total > 0 else None


def rabitq_1bit_fake_quant(x: np.ndarray) -> np.ndarray:
    """Unbiased RaBitQ 1-bit sign estimator in a rotated basis.

    x_est = (||x||^2 / sum(|x|)) * sign(x)
    Wait: for vectors with 0 entries, map 0 -> +1.
    """
    b = np.where(x >= 0.0, 1.0, -1.0).astype(np.float32)
    norm_sq = np.sum(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    l1 = np.sum(np.abs(x.astype(np.float64)), axis=-1, keepdims=True)
    scale = np.where(l1 > 1e-12, norm_sq / np.maximum(l1, 1e-12), 0.0).astype(np.float32)
    return b * scale


def eval_basis_variant(
    name: str,
    q_t: np.ndarray,
    k_t: np.ndarray,
    w: np.ndarray,
    exact_scores: np.ndarray,
    r: int,
    split_int4: bool,
    k_eval: int,
    needle_idx: np.ndarray | None,
    needle_q_mask: np.ndarray | None,
    run_balsa_bounds: bool,
) -> dict[str, Any]:
    """Evaluate one rotated basis: BALSA survivor % + INT4 SQNR + Top-K recall."""
    kp = k_t[:, :r]
    kr = k_t[:, r:]
    if split_int4:
        k_q_p = quantize_int4_sym_rows(kp)
        k_q_r = quantize_int4_sym_rows(kr)
        k_q = np.concatenate([k_q_p, k_q_r], axis=1)
    else:
        k_q = quantize_int4_sym_rows(k_t)
        k_q_p = k_q[:, :r]
        k_q_r = k_q[:, r:]

    cf_mean, cf_p99 = crest_factor_stats(kp)
    cf_tot_mean, cf_tot_p99 = crest_factor_stats(k_t)
    s_pref = sqnr_db(kp, k_q_p)
    s_tail = sqnr_db(kr, k_q_r)
    s_tot = sqnr_db(k_t, k_q)

    approx_scores = score_signed_relu(q_t, k_q, w)
    recall_2048 = topk_recall(exact_scores, approx_scores, k_eval)
    n_rec = None
    if needle_idx is not None and needle_q_mask is not None:
        n_rec = needle_recall_at_k(approx_scores, needle_idx, needle_q_mask, k_eval)

    # Also evaluate Split-BALSA prefix-INT4 recall (exact INT4 prefix bounds -> fetch INT4 tail).
    bounds_info = None
    if run_balsa_bounds:
        bi = balsa_bounds_and_survivors(q_t, k_t, w, exact_scores, r, SURVIVOR_RATIOS, quantize_tail_norm_1b=True)
        bounds_info = {
            "bound_violations": bi["bound_violations"],
            "by_ratio": bi["by_ratio"],
        }

    return {
        "name": name,
        "crest_prefix_mean": round(cf_mean, 3),
        "crest_prefix_p99": round(cf_p99, 3),
        "crest_total_mean": round(cf_tot_mean, 3),
        "crest_total_p99": round(cf_tot_p99, 3),
        "sqnr_db_prefix": round(s_pref, 2),
        "sqnr_db_tail": round(s_tail, 2),
        "sqnr_db_total": round(s_tot, 2),
        "top_k_eval": k_eval,
        "top_k_recall": round(recall_2048, 5),
        "needle_recall": round(n_rec, 5) if n_rec is not None else None,
        "balsa_bounds": bounds_info,
    }


def eval_morv_vs_split_balsa(
    q_swht: np.ndarray,
    k_swht: np.ndarray,
    w: np.ndarray,
    exact_scores: np.ndarray,
    r: int,
    k_eval: int,
    vault_frac: float,
    needle_idx: np.ndarray | None,
    needle_q_mask: np.ndarray | None,
    split_survivor_4m: float,
    n_layers: int,
) -> dict[str, Any]:
    """Compare Split-BALSA vs BALSA+MORV (5% Outlier-RaBitQ Vault) quality & 4M/8M budgets."""
    n = k_swht.shape[0]
    n_vault = max(1, int(round(vault_frac * n)))

    # Select vault keys by tail-residual norm ||k~_R||_2 (catches OOD rare needles!).
    tail_norms = np.linalg.norm(k_swht[:, r:], axis=1)
    vault_idx = np.argpartition(tail_norms, n - n_vault)[n - n_vault :]
    vault_mask = np.zeros(n, dtype=bool)
    vault_mask[vault_idx] = True

    vault_ood_capture = None
    if needle_idx is not None and needle_q_mask is not None:
        q_inds = np.nonzero(needle_q_mask)[0]
        all_needles = []
        for mi in q_inds:
            for x in np.atleast_1d(needle_idx[mi]):
                if 0 <= int(x) < n:
                    all_needles.append(int(x))
        if all_needles:
            uniq_needles = sorted(set(all_needles))
            vault_ood_capture = float(np.mean(vault_mask[uniq_needles]))

    # Full INT4 key (used by Split-BALSA after fetching tail, and by MORV vault entries).
    k_int4_split = np.concatenate(
        [quantize_int4_sym_rows(k_swht[:, :r]), quantize_int4_sym_rows(k_swht[:, r:])],
        axis=1,
    )
    sc_split = score_signed_relu(q_swht, k_int4_split, w)
    split_bulk_rec = topk_recall(exact_scores, sc_split, k_eval)
    split_ood_rec = (
        needle_recall_at_k(sc_split, needle_idx, needle_q_mask, k_eval)
        if (needle_idx is not None and needle_q_mask is not None)
        else None
    )

    # MORV-128: 100% 1-bit RaBitQ over 128 dims + 5% full-INT4 Vault.
    k_rq128 = rabitq_1bit_fake_quant(k_swht)
    k_morv128 = k_rq128.copy()
    k_morv128[vault_mask] = k_int4_split[vault_mask]
    sc_morv128 = score_signed_relu(q_swht, k_morv128, w)
    morv128_bulk_rec = topk_recall(exact_scores, sc_morv128, k_eval)
    morv128_ood_rec = (
        needle_recall_at_k(sc_morv128, needle_idx, needle_q_mask, k_eval)
        if (needle_idx is not None and needle_q_mask is not None)
        else None
    )

    # Pure 1-bit RaBitQ-128 (without 5% vault) to isolate the Vault's gain!
    sc_rq128_novault = score_signed_relu(q_swht, k_rq128, w)
    rq128_novault_bulk = topk_recall(exact_scores, sc_rq128_novault, k_eval)
    rq128_novault_ood = (
        needle_recall_at_k(sc_rq128_novault, needle_idx, needle_q_mask, k_eval)
        if (needle_idx is not None and needle_q_mask is not None)
        else None
    )

    # MORV-64: 100% 1-bit RaBitQ on r=64 prefix + 5% full-128 INT4 Vault.
    k_rq64 = np.zeros_like(k_swht)
    k_rq64[:, :r] = rabitq_1bit_fake_quant(k_swht[:, :r])
    k_morv64 = k_rq64.copy()
    k_morv64[vault_mask] = k_int4_split[vault_mask]
    sc_morv64 = score_signed_relu(q_swht, k_morv64, w)
    morv64_bulk_rec = topk_recall(exact_scores, sc_morv64, k_eval)
    morv64_ood_rec = (
        needle_recall_at_k(sc_morv64, needle_idx, needle_q_mask, k_eval)
        if (needle_idx is not None and needle_q_mask is not None)
        else None
    )

    def budgets(n_tokens: int) -> dict[str, Any]:
        # Per token per layer byte accounting (8 DSA layers):
        #   Split-BALSA: 32B INT4 prefix + 2B FP16 scale + 1B tail norm = 35B (36B aligned) VRAM; 34B tail Host RAM
        #   MORV-128:    16B 1-bit + 2B FP16 scale + vault_frac * 66B full INT4 = 21.3B @ 5%
        #   MORV-64:      8B 1-bit + 2B FP16 scale + 1B tail norm + vault_frac * 66B = 14.3B @ 5%
        mib = float(1024 * 1024)
        gib = float(1024 * 1024 * 1024)
        split_vram_mib = (n_tokens * n_layers * 36.0) / mib
        split_host_gib = (n_tokens * n_layers * 34.0) / gib
        split_pcie_mb_step = (n_tokens * n_layers * split_survivor_4m * 34.0) / 1e6
        split_pcie_ms_step = split_pcie_mb_step / PCIE_GB_S_EFF

        morv128_b = 18.0 + vault_frac * 66.0
        morv64_b = 11.0 + vault_frac * 66.0
        return {
            "split_balsa": {
                "vram_mib": round(split_vram_mib, 1),
                "host_tail_gib": round(split_host_gib, 3),
                "pcie_mb_per_step": round(split_pcie_mb_step, 2),
                "pcie_ms_per_step_est": round(split_pcie_ms_step, 2),
            },
            "morv_128": {
                "vram_mib": round((n_tokens * n_layers * morv128_b) / mib, 1),
                "host_tail_gib": 0.0,
                "pcie_mb_per_step": 0.0,
            },
            "morv_64": {
                "vram_mib": round((n_tokens * n_layers * morv64_b) / mib, 1),
                "host_tail_gib": 0.0,
                "pcie_mb_per_step": 0.0,
            },
        }

    return {
        "vault_frac": vault_frac,
        "vault_ood_capture": round(vault_ood_capture, 4) if vault_ood_capture is not None else None,
        "split_balsa_bulk_recall": round(split_bulk_rec, 5),
        "split_balsa_ood_recall": round(split_ood_rec, 5) if split_ood_rec is not None else None,
        "rabitq128_novault_bulk_recall": round(rq128_novault_bulk, 5),
        "rabitq128_novault_ood_recall": round(rq128_novault_ood, 5) if rq128_novault_ood is not None else None,
        "morv128_bulk_recall": round(morv128_bulk_rec, 5),
        "morv128_ood_recall": round(morv128_ood_rec, 5) if morv128_ood_rec is not None else None,
        "morv64_bulk_recall": round(morv64_bulk_rec, 5),
        "morv64_ood_recall": round(morv64_ood_rec, 5) if morv64_ood_rec is not None else None,
        "budget_4m": budgets(4 * 1024 * 1024),
        "budget_8m": budgets(8 * 1024 * 1024),
    }


def analyze_needle_rank_and_dilution(
    scores: np.ndarray,
    attn_mass: np.ndarray | None,
    needle_idx: np.ndarray | None,
    needle_q_mask: np.ndarray | None,
    d_head: int,
) -> dict[str, Any]:
    """Measure needle-rank growth vs N (linear fit) and attention dilution k=2048->4096->8192."""
    m, n = scores.shape
    source = "true_attn_mass" if attn_mass is not None else "indexer_score_proxy_softmax"

    if attn_mass is not None:
        probs = attn_mass.astype(np.float64)
    else:
        # Scale logits cleanly by empirical per-query std (fallback sqrt(D)) to avoid float collapse.
        sc64 = scores.astype(np.float64)
        std = np.std(sc64, axis=1, keepdims=True)
        temp = np.where(std > 1e-6, std, math.sqrt(float(d_head)))
        z = sc64 / temp
        z = z - np.max(z, axis=1, keepdims=True)
        ez = np.exp(z)
        probs = ez / np.sum(ez, axis=1, keepdims=True)

    # Identify needle target indices (or proxy top-2 spike tokens if none supplied).
    q_inds = np.nonzero(needle_q_mask)[0] if needle_q_mask is not None else np.arange(m)
    has_true_needles = needle_idx is not None and len(q_inds) > 0

    rank_curve: list[dict[str, Any]] = []
    if has_true_needles and needle_idx is not None:
        prefix_sizes = sorted({max(256, n // 8), max(512, n // 4), max(1024, n // 2), n})
        prefix_sizes = [p for p in prefix_sizes if p <= n]
        for n_sub in prefix_sizes:
            ranks: list[int] = []
            for mi in q_inds:
                row_n = [int(x) for x in np.atleast_1d(needle_idx[mi]) if 0 <= int(x) < n_sub]
                if not row_n:
                    continue
                sub = scores[mi, :n_sub]
                for ni in row_n:
                    # 1-indexed rank (number of strictly higher scores + 1).
                    rk = int(np.sum(sub > sub[ni])) + 1
                    ranks.append(rk)
            if ranks:
                rank_curve.append({
                    "N": n_sub,
                    "n_samples": len(ranks),
                    "rank_mean": round(float(np.mean(ranks)), 2),
                    "rank_median": round(float(np.median(ranks)), 2),
                    "rank_p90": round(float(np.percentile(ranks, 90)), 2),
                })

    slope, intercept, r2 = None, None, None
    if len(rank_curve) >= 2:
        xs = np.array([pt["N"] for pt in rank_curve], dtype=np.float64)
        ys = np.array([pt["rank_mean"] for pt in rank_curve], dtype=np.float64)
        if float(np.var(xs)) > 0:
            slope, intercept = np.polyfit(xs, ys, 1)
            yhat = slope * xs + intercept
            ss_res = float(np.sum((ys - yhat) ** 2))
            ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    dilution: list[dict[str, Any]] = []
    for k_val in DILUTION_KS:
        if k_val >= n:
            continue
        mass_captured = []
        needle_rec = []
        needle_share_in_topk = []
        for mi in range(m):
            top_idx = np.argpartition(scores[mi], n - k_val)[n - k_val :]
            topk_mass = float(np.sum(probs[mi, top_idx]))
            mass_captured.append(topk_mass)
            if has_true_needles and needle_idx is not None and mi in q_inds:
                row_n = [int(x) for x in np.atleast_1d(needle_idx[mi]) if 0 <= int(x) < n]
                if row_n:
                    top_set = set(top_idx.tolist())
                    hit_n = [ni for ni in row_n if ni in top_set]
                    needle_rec.append(len(hit_n) / float(len(row_n)))
                    n_mass = float(np.sum(probs[mi, hit_n])) if hit_n else 0.0
                    needle_share_in_topk.append(n_mass / max(topk_mass, 1e-12))

        dilution.append({
            "k": k_val,
            "topk_mass_mean": round(float(np.mean(mass_captured)), 5),
            "needle_recall": round(float(np.mean(needle_rec)), 4) if needle_rec else None,
            "needle_share_in_topk": round(float(np.mean(needle_share_in_topk)), 5) if needle_share_in_topk else None,
        })

    return {
        "mass_source": source,
        "rank_vs_n": rank_curve,
        "rank_linear_slope": round(float(slope), 6) if slope is not None else None,
        "rank_linear_intercept": round(float(intercept), 2) if intercept is not None else None,
        "rank_linear_r2": round(float(r2), 4) if r2 is not None else None,
        "attention_dilution": dilution,
    }


def compute_cross_layer_overlap(topk_sets_per_layer: list[list[set[int]]], k_eval: int) -> dict[str, Any]:
    """Pairwise 8x8 Top-K overlap matrix (recall fraction |A∩B|/K and Jaccard)."""
    n_layers = len(topk_sets_per_layer)
    overlap_mat = np.zeros((n_layers, n_layers), dtype=np.float64)
    jaccard_mat = np.zeros((n_layers, n_layers), dtype=np.float64)
    for i in range(n_layers):
        for j in range(n_layers):
            m = len(topk_sets_per_layer[i])
            ov = 0.0
            jc = 0.0
            for mi in range(m):
                a = topk_sets_per_layer[i][mi]
                b = topk_sets_per_layer[j][mi]
                inter = len(a.intersection(b))
                union = len(a) + len(b) - inter
                ov += inter / float(k_eval)
                jc += inter / float(max(union, 1))
            overlap_mat[i, j] = ov / float(m)
            jaccard_mat[i, j] = jc / float(m)

    adj_pairs = [float(overlap_mat[i, i + 1]) for i in range(n_layers - 1)]
    return {
        "k_eval": k_eval,
        "overlap_matrix": [[round(float(x), 4) for x in row] for row in overlap_mat],
        "jaccard_matrix": [[round(float(x), 4) for x in row] for row in jaccard_mat],
        "adjacent_4block_overlaps": [round(x, 4) for x in adj_pairs],
        "adjacent_mean": round(float(np.mean(adj_pairs)), 4) if adj_pairs else 0.0,
        "adjacent_min": round(float(np.min(adj_pairs)), 4) if adj_pairs else 0.0,
        "adjacent_max": round(float(np.max(adj_pairs)), 4) if adj_pairs else 0.0,
        "index_cache_verdict": "NO_INDEXCACHE" if (adj_pairs and float(np.mean(adj_pairs)) < 0.50) else "CANDIDATE_CHECK",
    }


# ---------------------------------------------------------------------------
# Data loading (.npz or raw binary dir) & realistic synthetic generator
# ---------------------------------------------------------------------------

def load_dump(path: pathlib.Path, n_layers_override: int | None = None) -> dict[str, Any]:
    if path.is_file() and path.suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        n_layers = n_layers_override
        if n_layers is None:
            idx = 0
            while f"k_{idx}" in data:
                idx += 1
            n_layers = idx
        layers = []
        for l in range(n_layers):
            k = decode_bf16_or_float(data[f"k_{l}"])
            q = decode_bf16_or_float(data[f"q_{l}"])
            w = data[f"w_{l}"].astype(np.float32) if f"w_{l}" in data else np.ones(q.shape[1], dtype=np.float32)
            attn = decode_bf16_or_float(data[f"attn_mass_{l}"]) if f"attn_mass_{l}" in data else None
            layers.append({"k": k, "q": q, "w": w, "attn_mass": attn})
        needle_idx = data["needle_idx"].astype(np.int64) if "needle_idx" in data else None
        needle_q_mask = data["needle_q_mask"].astype(bool) if "needle_q_mask" in data else None
        return {"layers": layers, "needle_idx": needle_idx, "needle_q_mask": needle_q_mask, "source": str(path)}

    if path.is_dir():
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        n_layers = int(n_layers_override or meta["n_layers"])
        d = int(meta["d_head"])
        h = int(meta["n_heads"])
        n = int(meta["seq_len"])
        m = int(meta["n_queries"])
        dtype_tag = str(meta.get("dtype", "f32")).lower()
        np_dt = np.float32 if dtype_tag == "f32" else (np.float16 if dtype_tag == "f16" else np.uint16)

        layers = []
        for l in range(n_layers):
            k_raw = np.fromfile(path / f"layer_{l}_keys.bin", dtype=np_dt).reshape(n, d)
            q_raw = np.fromfile(path / f"layer_{l}_queries.bin", dtype=np_dt).reshape(m, h, d)
            k = decode_bf16_or_float(k_raw, dtype_tag)
            q = decode_bf16_or_float(q_raw, dtype_tag)
            wp = path / f"layer_{l}_weights.bin"
            w = np.fromfile(wp, dtype=np.float32).reshape(h) if wp.exists() else np.ones(h, dtype=np.float32)
            ap = path / f"layer_{l}_attn.bin"
            attn = np.fromfile(ap, dtype=np.float32).reshape(m, n) if ap.exists() else None
            layers.append({"k": k, "q": q, "w": w, "attn_mass": attn})

        needle_idx = None
        needle_q_mask = None
        np_json = path / "needle_idx.json"
        if np_json.exists():
            raw_ni = json.loads(np_json.read_text(encoding="utf-8"))
            max_r = max((len(x) for x in raw_ni), default=1)
            arr = np.full((len(raw_ni), max_r), -1, dtype=np.int64)
            mask = np.zeros(len(raw_ni), dtype=bool)
            for i, row in enumerate(raw_ni):
                for j, val in enumerate(row):
                    arr[i, j] = int(val)
                if row:
                    mask[i] = True
            needle_idx = arr
            needle_q_mask = mask
        return {"layers": layers, "needle_idx": needle_idx, "needle_q_mask": needle_q_mask, "source": str(path)}

    raise FileNotFoundError(f"Unsupported input path (expected .npz or dir with meta.json): {path}")


def generate_synthetic_8layer_dump(
    n_tokens: int = 16384,
    n_queries: int = 16,
    n_heads: int = 32,
    d_head: int = 128,
    n_layers: int = 8,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Generate realistic 8-layer anisotropic + OOD-needle DSA keys & queries.

    Mirrors key empirical properties from Core v6 CPU probe:
      - Strong power-law spectral anisotropy (dominant shared subspace -> BALSA excels!)
      - Mixed positive & negative signed-ReLU head weights
      - Distinct per-layer random orthogonal bases with partial overlap (4-block stride drift)
      - Planted OOD rare needles living in low-variance / orthogonal tail directions
        (testing both Subspace-WHT INT4 outlier resilience AND MORV 5% Vault recall!)
    """
    rng = np.random.default_rng(seed)

    # Half of the queries target planted OOD needles; half are bulk queries.
    n_needle_q = n_queries // 2
    needle_q_mask = np.zeros(n_queries, dtype=bool)
    needle_q_mask[:n_needle_q] = True
    needle_idx = np.full((n_queries, 2), -1, dtype=np.int64)

    # Plant needles at fixed positions spread across the early/mid sequence (outside last 10%).
    for mi in range(n_needle_q):
        p1 = int(rng.integers(n_tokens // 16, int(n_tokens * 0.85)))
        p2 = (p1 + n_tokens // 5) % int(n_tokens * 0.90)
        needle_idx[mi, 0] = p1
        needle_idx[mi, 1] = p2

    # Shared latent bulk codes so layers have modest (~15-35%) cross-layer correlation.
    shared_rot, _ = np.linalg.qr(rng.standard_normal((d_head, d_head)))
    shared_k_lat = rng.standard_normal((n_tokens, d_head))
    shared_q_lat = rng.standard_normal((n_queries, n_heads, d_head))

    # Pre-sample OOD needle unit directions orthogonal to dominant bulk axes.
    ood_dirs = rng.standard_normal((n_needle_q, 2, d_head))
    ood_dirs /= np.linalg.norm(ood_dirs, axis=-1, keepdims=True) + 1e-12

    layers = []
    for l in range(n_layers):
        # Per-layer random orthogonal basis, rotated progressively away from shared basis.
        rot_l, _ = np.linalg.qr(rng.standard_normal((d_head, d_head)))
        # Realistic moderate power-law anisotropy + isotropic residual floor
        # (yields ~3-12% BALSA survivors at 1M equiv. rather than trivial 0.2%!).
        decay_exp = 0.58 + 0.06 * l
        spec_k = np.power(np.arange(1, d_head + 1, dtype=np.float64), -decay_exp) + 0.045
        spec_k /= np.sqrt(np.mean(spec_k ** 2))
        spec_q = np.power(np.arange(1, d_head + 1, dtype=np.float64), -(decay_exp * 0.90)) + 0.045
        spec_q /= np.sqrt(np.mean(spec_q ** 2))

        # Combine shared bulk latent with layer-specific innovation (simulating 4-block stride drift!).
        alpha_shared = 0.55 if l == 0 else 0.42
        k_lat = alpha_shared * shared_k_lat + math.sqrt(1.0 - alpha_shared ** 2) * rng.standard_normal((n_tokens, d_head))
        q_lat = alpha_shared * shared_q_lat + math.sqrt(1.0 - alpha_shared ** 2) * rng.standard_normal((n_queries, n_heads, d_head))

        # Project anisotropic spectrum into rotated coordinates.
        k_raw = (k_lat * spec_k[None, :]) @ rot_l.T
        q_raw = (q_lat * spec_q[None, None, :]) @ rot_l.T

        # Inject moderate shared dominant modes (causes raw BALSA INT4 crest spikes on dim 0..3!).
        for mode_i, amp in ((0, 1.55), (1, 0.95)):
            k_raw += (amp * rng.standard_normal((n_tokens, 1))) * rot_l[:, mode_i][None, :]
            q_raw += (amp * rng.standard_normal((n_queries, n_heads, 1))) * rot_l[:, mode_i][None, None, :]

        # Signed ReLU head weights: ~75% positive, ~25% negative (tests exact negative-head BALSA bound!).
        w = np.abs(rng.standard_normal(n_heads)) + 0.25
        neg_idx = rng.choice(n_heads, size=max(1, n_heads // 4), replace=False)
        w[neg_idx] *= -0.55
        pos_heads = np.nonzero(w > 0)[0]

        # Plant OOD rare needles into low-variance tail subspace orthogonal to dominant bulk axes!
        # High tail residual norm models real rare UUID/code needles in NoPE-DSA:
        # needle competes right near the Top-2048..4096 boundary so dilution & MORV vault shine!
        tail_basis = rot_l[:, 64:]  # (D, 64)
        for mi in range(n_needle_q):
            for j in range(2):
                pos = int(needle_idx[mi, j])
                dir_tail = ood_dirs[mi, j, 64:]
                dir_tail /= np.linalg.norm(dir_tail) + 1e-12
                needle_vec = tail_basis @ dir_tail
                # Retain moderate bulk component + strong OOD tail signature (captured by 5% vault!).
                k_raw[pos] = 0.85 * k_raw[pos] + (6.8 + 0.4 * j) * needle_vec
                aligned_heads = pos_heads[: max(6, len(pos_heads) // 2)]
                q_raw[mi, aligned_heads] += 2.2 * needle_vec[None, :]

        # Slight common-mode drift from shared_rot so adjacent layers are NOT identical.
        k_final = (0.9 * k_raw + 0.1 * (k_lat @ shared_rot.T)).astype(np.float32)
        q_final = q_raw.astype(np.float32)
        layers.append({"k": k_final, "q": q_final, "w": w.astype(np.float32), "attn_mass": None})

    return {
        "layers": layers,
        "needle_idx": needle_idx,
        "needle_q_mask": needle_q_mask,
        "source": f"synthetic_8layer(N={n_tokens},M={n_queries},H={n_heads},D={d_head},seed={seed})",
    }


# ---------------------------------------------------------------------------
# Full 8-layer analysis pipeline
# ---------------------------------------------------------------------------

def run_analysis(dump: dict[str, Any], r_prefix: int = RANK_PREFIX_DEFAULT, vault_frac: float = 0.05) -> dict[str, Any]:
    t_start = time.perf_counter()
    layers = dump["layers"]
    n_layers = len(layers)
    needle_idx = dump["needle_idx"]
    needle_q_mask = dump["needle_q_mask"]

    per_layer: list[dict[str, Any]] = []
    topk_sets_all: list[list[set[int]]] = []
    k_eval_global = 2048

    for l, ld in enumerate(layers):
        k = ld["k"]
        q = ld["q"]
        w = ld["w"]
        attn_mass = ld["attn_mass"]
        n, d = k.shape
        m = q.shape[0]
        r = min(r_prefix, d // 2)
        k_eval = min(2048, max(1, n // 4))
        k_eval_global = k_eval

        # 1. Exact baseline scores.
        exact_scores = score_signed_relu(q, k, w)

        # Save exact Top-K sets for pairwise 4-block overlap matrix.
        layer_sets: list[set[int]] = []
        for mi in range(m):
            layer_sets.append(set(np.argpartition(exact_scores[mi], n - k_eval)[n - k_eval :].tolist()))
        topk_sets_all.append(layer_sets)

        # 2. Exact BALSA balanced basis (raw S^{-1/2} and Tikhonov-floored S_reg^{-1/2}).
        balsa = compute_balsa_basis(k, q, tikhonov_floor=0.0)
        tk = balsa["tk"]
        tq = balsa["tq"]

        k_balsa = (k.astype(np.float64) @ tk.T).astype(np.float32)
        q_balsa = (q.astype(np.float64) @ tq.T).astype(np.float32)

        balsa_reg = compute_balsa_basis(k, q, tikhonov_floor=TIKHONOV_FLOOR_REL)
        k_balsa_reg = (k.astype(np.float64) @ balsa_reg["tk"].T).astype(np.float32)
        q_balsa_reg = (q.astype(np.float64) @ balsa_reg["tq"].T).astype(np.float32)

        # Transform 1: Global WHT-128 baseline (no BALSA).
        h128 = sylvester_hadamard(d)
        k_wht128 = (k.astype(np.float64) @ h128.T).astype(np.float32)
        q_wht128 = (q.astype(np.float64) @ h128.T).astype(np.float32)

        # Transform 2: BALSA + Subspace-WHT (pure H_64 inside prefix and tail separately).
        swht_pure = make_subspace_wht(d, r, signed=False, seed=100 + l)
        k_bswht = (k_balsa.astype(np.float64) @ swht_pure.T).astype(np.float32)
        q_bswht = (q_balsa.astype(np.float64) @ swht_pure.T).astype(np.float32)

        # Transform 3: BALSA + Signed Subspace-WHT (H_64 @ diag(±1) inside prefix and tail).
        swht_signed = make_subspace_wht(d, r, signed=True, seed=5000 + l)
        k_bsswht = (k_balsa.astype(np.float64) @ swht_signed.T).astype(np.float32)
        q_bsswht = (q_balsa.astype(np.float64) @ swht_signed.T).astype(np.float32)

        # Transform 4: W-BALSA (Tikhonov-floored S_reg^{-1/2} + Signed R-WHT-64 ⊕ R-WHT-64).
        k_wbalsa_reg = (k_balsa_reg.astype(np.float64) @ swht_signed.T).astype(np.float32)
        q_wbalsa_reg = (q_balsa_reg.astype(np.float64) @ swht_signed.T).astype(np.float32)

        variants = [
            eval_basis_variant("WHT-128", q_wht128, k_wht128, w, exact_scores, r, False, k_eval, needle_idx, needle_q_mask, False),
            eval_basis_variant("BALSA (raw)", q_balsa, k_balsa, w, exact_scores, r, True, k_eval, needle_idx, needle_q_mask, True),
            eval_basis_variant("BALSA+SubWHT", q_bswht, k_bswht, w, exact_scores, r, True, k_eval, needle_idx, needle_q_mask, True),
            eval_basis_variant("BALSA+SignedSubWHT", q_bsswht, k_bsswht, w, exact_scores, r, True, k_eval, needle_idx, needle_q_mask, True),
        ]

        # 2b. W-BALSA soundness comparison (raw S^{-1/2} vs Tikhonov 1e-2, FP8 ceil tail norm, tight neg-head).
        wbalsa_raw = eval_wbalsa_soundness(
            "W-BALSA (raw S^-1/2)", balsa, q_bsswht, k_bsswht, w, exact_scores, r, k_eval, needle_idx, needle_q_mask,
        )
        wbalsa_tikh = eval_wbalsa_soundness(
            "W-BALSA (Tikhonov 1e-2)", balsa_reg, q_wbalsa_reg, k_wbalsa_reg, w, exact_scores, r, k_eval, needle_idx, needle_q_mask,
        )

        # 2c. RQ-BALSA (28 B/tok + 2% OOD Vault + 64 B Host tails) & 18 B/tok fallback simulator.
        rq_balsa = eval_rq_balsa(
            q_balsa_reg, k_balsa_reg, w, exact_scores, k_eval, RQ_BALSA_VAULT_FRAC,
            needle_idx, needle_q_mask, n_layers, seed=7000 + l,
        )

        # 2d. Page-BALSA (10-bit angular 64K buckets, 68 B/bucket = 34.0 MiB @ 4M x 8L).
        page_balsa = eval_page_balsa(q_wbalsa_reg, k_wbalsa_reg, k_balsa_reg, w, r, n_layers)

        # 3. Split-BALSA vs BALSA+MORV (5% Outlier-RaBitQ Vault) using Signed-Subspace-WHT.
        # Use measured 0.05% (4M equiv) survivor fraction from BALSA+SignedSubWHT!
        surv_4m = variants[3]["balsa_bounds"]["by_ratio"]["0.05%"]["survivor_mean"]
        morv = eval_morv_vs_split_balsa(
            q_bsswht, k_bsswht, w, exact_scores, r, k_eval, vault_frac,
            needle_idx, needle_q_mask, surv_4m, n_layers,
        )

        # 4. Needle-rank growth vs N & attention dilution k=2048->4096->8192.
        needle_stats = analyze_needle_rank_and_dilution(exact_scores, attn_mass, needle_idx, needle_q_mask, d)

        # Gate check (Block 0): BALSA survivor % <= 15% at 0.20% (1M equiv).
        surv_1m = variants[1]["balsa_bounds"]["by_ratio"]["0.20%"]["survivor_mean"]
        per_layer.append({
            "layer": l,
            "seq_len": n,
            "n_queries": m,
            "n_heads": int(q.shape[1]),
            "d_head": d,
            "balsa_biorth_err": balsa["biorth_err"],
            "balsa_cov_err_k": balsa["cov_err_k"],
            "balsa_cov_err_q": balsa["cov_err_q"],
            "balsa_tail_energy_frac": round(balsa["tail_energy_frac"], 4),
            "balsa_cond_s": round(balsa["cond_s"], 2),
            "balsa_1m_gate_pass": surv_1m <= 0.15,
            "variants": variants,
            "wbalsa_raw": wbalsa_raw,
            "wbalsa_tikhonov": wbalsa_tikh,
            "rq_balsa": rq_balsa,
            "page_balsa": page_balsa,
            "morv_vs_split": morv,
            "needle_and_dilution": needle_stats,
        })

    # 5. Cross-layer 4-block Top-K overlap.
    overlap = compute_cross_layer_overlap(topk_sets_all, k_eval_global)

    # Aggregate variant summary across all 8 layers.
    agg_variants: list[dict[str, Any]] = []
    for vi in range(4):
        vname = per_layer[0]["variants"][vi]["name"]
        cf_p = [pl["variants"][vi]["crest_prefix_p99"] for pl in per_layer]
        sq_p = [pl["variants"][vi]["sqnr_db_prefix"] for pl in per_layer]
        sq_t = [pl["variants"][vi]["sqnr_db_total"] for pl in per_layer]
        rc = [pl["variants"][vi]["top_k_recall"] for pl in per_layer]
        nrc = [pl["variants"][vi]["needle_recall"] for pl in per_layer if pl["variants"][vi]["needle_recall"] is not None]
        row: dict[str, Any] = {
            "name": vname,
            "crest_prefix_p99_mean": round(float(np.mean(cf_p)), 3),
            "sqnr_db_prefix_mean": round(float(np.mean(sq_p)), 2),
            "sqnr_db_total_mean": round(float(np.mean(sq_t)), 2),
            "top_k_recall_mean": round(float(np.mean(rc)), 5),
            "needle_recall_mean": round(float(np.mean(nrc)), 5) if nrc else None,
        }
        if per_layer[0]["variants"][vi]["balsa_bounds"] is not None:
            row["survivors_by_ratio"] = {}
            row["total_false_negatives"] = 0
            row["total_bound_violations"] = sum(pl["variants"][vi]["balsa_bounds"]["bound_violations"] for pl in per_layer)
            for rk in ("1.60%", "0.40%", "0.20%", "0.05%"):
                sv = [pl["variants"][vi]["balsa_bounds"]["by_ratio"][rk]["survivor_mean"] for pl in per_layer]
                fn = sum(pl["variants"][vi]["balsa_bounds"]["by_ratio"][rk]["false_negatives"] for pl in per_layer)
                row["survivors_by_ratio"][rk] = round(float(np.mean(sv)), 4)
                row["total_false_negatives"] += fn
        agg_variants.append(row)

    n_balsa_pass = sum(1 for pl in per_layer if pl["balsa_1m_gate_pass"])
    raw_b = agg_variants[1]
    swht_b = agg_variants[2]
    sswht_b = agg_variants[3]

    # Explicit insight string comparing raw BALSA vs Subspace-WHT INT4.
    sqnr_gain_pure = swht_b["sqnr_db_prefix_mean"] - raw_b["sqnr_db_prefix_mean"]
    sqnr_gain_signed = sswht_b["sqnr_db_prefix_mean"] - raw_b["sqnr_db_prefix_mean"]
    rec_gain_pure = swht_b["top_k_recall_mean"] - raw_b["top_k_recall_mean"]
    rec_gain_signed = sswht_b["top_k_recall_mean"] - raw_b["top_k_recall_mean"]

    morv_summary = {
        "vault_frac": vault_frac,
        "vault_ood_capture_mean": round(float(np.mean([pl["morv_vs_split"]["vault_ood_capture"] for pl in per_layer if pl["morv_vs_split"]["vault_ood_capture"] is not None])), 4)
        if any(pl["morv_vs_split"]["vault_ood_capture"] is not None for pl in per_layer) else None,
        "split_balsa_bulk_recall": round(float(np.mean([pl["morv_vs_split"]["split_balsa_bulk_recall"] for pl in per_layer])), 5),
        "split_balsa_ood_recall": round(float(np.mean([pl["morv_vs_split"]["split_balsa_ood_recall"] for pl in per_layer if pl["morv_vs_split"]["split_balsa_ood_recall"] is not None])), 5)
        if any(pl["morv_vs_split"]["split_balsa_ood_recall"] is not None for pl in per_layer) else None,
        "rabitq128_novault_bulk_recall": round(float(np.mean([pl["morv_vs_split"]["rabitq128_novault_bulk_recall"] for pl in per_layer])), 5),
        "rabitq128_novault_ood_recall": round(float(np.mean([pl["morv_vs_split"]["rabitq128_novault_ood_recall"] for pl in per_layer if pl["morv_vs_split"]["rabitq128_novault_ood_recall"] is not None])), 5)
        if any(pl["morv_vs_split"]["rabitq128_novault_ood_recall"] is not None for pl in per_layer) else None,
        "morv128_bulk_recall": round(float(np.mean([pl["morv_vs_split"]["morv128_bulk_recall"] for pl in per_layer])), 5),
        "morv128_ood_recall": round(float(np.mean([pl["morv_vs_split"]["morv128_ood_recall"] for pl in per_layer if pl["morv_vs_split"]["morv128_ood_recall"] is not None])), 5)
        if any(pl["morv_vs_split"]["morv128_ood_recall"] is not None for pl in per_layer) else None,
        "morv64_bulk_recall": round(float(np.mean([pl["morv_vs_split"]["morv64_bulk_recall"] for pl in per_layer])), 5),
        "morv64_ood_recall": round(float(np.mean([pl["morv_vs_split"]["morv64_ood_recall"] for pl in per_layer if pl["morv_vs_split"]["morv64_ood_recall"] is not None])), 5)
        if any(pl["morv_vs_split"]["morv64_ood_recall"] is not None for pl in per_layer) else None,
        "budget_4m": {
            "split_balsa": {
                "vram_mib": per_layer[0]["morv_vs_split"]["budget_4m"]["split_balsa"]["vram_mib"],
                "host_tail_gib": per_layer[0]["morv_vs_split"]["budget_4m"]["split_balsa"]["host_tail_gib"],
                "pcie_mb_per_step": round(float(np.mean([pl["morv_vs_split"]["budget_4m"]["split_balsa"]["pcie_mb_per_step"] for pl in per_layer])), 2),
                "pcie_ms_per_step_est": round(float(np.mean([pl["morv_vs_split"]["budget_4m"]["split_balsa"]["pcie_ms_per_step_est"] for pl in per_layer])), 2),
            },
            "morv_128": per_layer[0]["morv_vs_split"]["budget_4m"]["morv_128"],
            "morv_64": per_layer[0]["morv_vs_split"]["budget_4m"]["morv_64"],
        },
        "budget_8m": {
            "split_balsa": {
                "vram_mib": per_layer[0]["morv_vs_split"]["budget_8m"]["split_balsa"]["vram_mib"],
                "host_tail_gib": per_layer[0]["morv_vs_split"]["budget_8m"]["split_balsa"]["host_tail_gib"],
                "pcie_mb_per_step": round(float(np.mean([pl["morv_vs_split"]["budget_8m"]["split_balsa"]["pcie_mb_per_step"] for pl in per_layer])), 2),
                "pcie_ms_per_step_est": round(float(np.mean([pl["morv_vs_split"]["budget_8m"]["split_balsa"]["pcie_ms_per_step_est"] for pl in per_layer])), 2),
            },
            "morv_128": per_layer[0]["morv_vs_split"]["budget_8m"]["morv_128"],
            "morv_64": per_layer[0]["morv_vs_split"]["budget_8m"]["morv_64"],
        },
    }

    def _agg_wbalsa(key: str) -> dict[str, Any]:
        rows = [pl[key] for pl in per_layer]
        ood_recs = [x["ood_needle_recall"] for x in rows if x["ood_needle_recall"] is not None]
        ood_norms = [x["ood_tail_norm_mean"] for x in rows if x["ood_tail_norm_mean"] is not None]
        ablation: dict[str, Any] = {}
        for nm in ("fp32_exact", "fp32_fp8_ceil", "int4_fp8_rn", "int4_fp8_ceil"):
            ablation[nm] = {
                "bound_violations": sum(x["tail_norm_ablation"][nm]["bound_violations"] for x in rows),
                "total_false_negatives": sum(x["tail_norm_ablation"][nm]["total_false_negatives"] for x in rows),
                "cs_norm_failures": sum(x["tail_norm_ablation"][nm]["cs_norm_failures"] for x in rows),
                "n_tokens_total": sum(x["tail_norm_ablation"][nm]["n_tokens"] for x in rows),
                "worst_norm_deficit_pct": round(
                    float(max(x["tail_norm_ablation"][nm]["worst_norm_deficit_pct"] for x in rows)), 3
                ),
                "surv_020_mean": round(float(np.mean([x["tail_norm_ablation"][nm]["survivors_by_ratio"]["0.20%"] for x in rows])), 4),
                "surv_005_mean": round(float(np.mean([x["tail_norm_ablation"][nm]["survivors_by_ratio"]["0.05%"] for x in rows])), 4),
            }
        return {
            "label": rows[0]["label"],
            "tikhonov_floor": rows[0]["tikhonov_floor"],
            "floored_modes_mean": round(float(np.mean([x["n_floored_modes"] for x in rows])), 1),
            "cond_s_raw_mean": round(float(np.mean([x["cond_s_raw"] for x in rows])), 1),
            "cond_sigma_reg_mean": round(float(np.mean([x["cond_sigma_reg"] for x in rows])), 1),
            "tk_op_norm_mean": round(float(np.mean([x["tk_op_norm"] for x in rows])), 3),
            "sqnr_db_prefix_mean": round(float(np.mean([x["sqnr_db_prefix"] for x in rows])), 2),
            "sqnr_db_tail_mean": round(float(np.mean([x["sqnr_db_tail"] for x in rows])), 2),
            "bulk_recall_mean": round(float(np.mean([x["bulk_recall"] for x in rows])), 5),
            "ood_needle_recall_mean": round(float(np.mean(ood_recs)), 5) if ood_recs else None,
            "ood_tail_norm_mean": round(float(np.mean(ood_norms)), 3) if ood_norms else None,
            "tail_norm_int4_gt_fp32_frac_mean": round(float(np.mean([x["tail_norm_int4_gt_fp32_frac"] for x in rows])), 4),
            "tail_norm_int4_minus_fp32_max": round(float(max(x["tail_norm_int4_minus_fp32_max"] for x in rows)), 5),
            "tail_norm_fp8_ceil_inflation_pct_mean": round(float(np.mean([x["tail_norm_fp8_ceil_inflation_mean_pct"] for x in rows])), 2),
            "survivors_by_ratio": {
                rk: round(float(np.mean([x["neg_head_tight_survivors"][rk] for x in rows])), 4)
                for rk in ("1.60%", "0.40%", "0.20%", "0.05%")
            },
            "neg_head_loose_survivors": {
                rk: round(float(np.mean([x["neg_head_loose_survivors"][rk] for x in rows])), 4)
                for rk in ("1.60%", "0.40%", "0.20%", "0.05%")
            },
            "neg_head_savings_pp": {
                rk: round(float(np.mean([x["neg_head_savings_pp"][rk] for x in rows])), 2)
                for rk in ("1.60%", "0.40%", "0.20%", "0.05%")
            },
            "tail_norm_ablation": ablation,
            "cert_bound_violations": sum(x["cert_bound_violations"] for x in rows),
            "cert_false_negatives": sum(x["cert_false_negatives"] for x in rows),
        }

    wbalsa_summary = {
        "raw": _agg_wbalsa("wbalsa_raw"),
        "tikhonov": _agg_wbalsa("wbalsa_tikhonov"),
    }

    def _agg_rq(tier_key: str) -> dict[str, Any]:
        rows = [pl["rq_balsa"][tier_key] for pl in per_layer]
        caps = [x["vault_ood_capture"] for x in rows if x["vault_ood_capture"] is not None]
        ood2 = [x["ood_recall_2stage"] for x in rows if x["ood_recall_2stage"] is not None]
        oodv = [x["ood_recall_vram_only"] for x in rows if x["ood_recall_vram_only"] is not None]
        by_r: dict[str, Any] = {}
        for rk in ("0.20%", "0.05%"):
            by_r[rk] = {
                "single_survivor_mean": round(float(np.mean([x["by_ratio"][rk]["single_survivor_mean"] for x in rows])), 4),
                "single_host_fetch_mean": round(float(np.mean([x["by_ratio"][rk]["single_host_fetch_mean"] for x in rows])), 4),
                "union7_survivor_mean": round(float(np.mean([x["by_ratio"][rk]["union7_survivor_mean"] for x in rows])), 4),
                "union7_host_fetch_mean": round(float(np.mean([x["by_ratio"][rk]["union7_host_fetch_mean"] for x in rows])), 4),
                "pcie_4m_mib_per_step": round(float(np.mean([x["by_ratio"][rk]["pcie_4m_mib_per_step"] for x in rows])), 2),
                "pcie_4m_ms_per_step": round(float(np.mean([x["by_ratio"][rk]["pcie_4m_ms_per_step"] for x in rows])), 2),
                "false_negatives": sum(x["by_ratio"][rk]["false_negatives"] for x in rows),
            }
        return {
            "name": rows[0]["name"],
            "bytes_per_tok": rows[0]["bytes_per_tok"],
            "vault_frac": rows[0]["vault_frac"],
            "vault_ood_capture_mean": round(float(np.mean(caps)), 4) if caps else None,
            "rk_mean": round(float(np.mean([x["rk_mean"] for x in rows])), 3),
            "rk_non_vault_max_mean": round(float(np.mean([x["rk_non_vault_max"] for x in rows])), 3),
            "bulk_recall_2stage": round(float(np.mean([x["bulk_recall_2stage"] for x in rows])), 5),
            "ood_recall_2stage": round(float(np.mean(ood2)), 5) if ood2 else None,
            "bulk_recall_vram_only": round(float(np.mean([x["bulk_recall_vram_only"] for x in rows])), 5),
            "ood_recall_vram_only": round(float(np.mean(oodv)), 5) if oodv else None,
            "vram_4m_base_mib": rows[0]["vram_4m_base_mib"],
            "vram_4m_vault_mib": rows[0]["vram_4m_vault_mib"],
            "vram_4m_bitset_mib": rows[0]["vram_4m_bitset_mib"],
            "vram_4m_total_mib": rows[0]["vram_4m_total_mib"],
            "bound_violations": sum(x["bound_violations"] for x in rows),
            "total_false_negatives": sum(x["total_false_negatives"] for x in rows),
            "by_ratio": by_r,
        }

    rq_balsa_summary = {
        "rq28": _agg_rq("rq28"),
        "rq18": _agg_rq("rq18"),
    }

    def _agg_page(code_key: str) -> dict[str, Any]:
        rows = [pl["page_balsa"][code_key] for pl in per_layer]
        by_r: dict[str, Any] = {}
        for rk in ("1.60%", "0.20%", "0.05%"):
            by_r[rk] = {}
            for mn in ("cert_lower", "branch_and_bound", "oracle_tau"):
                by_r[rk][mn] = {
                    "bucket_pruned_mean": round(float(np.mean([x["by_ratio"][rk][mn]["bucket_pruned_mean"] for x in rows])), 4),
                    "key_pruned_mean": round(float(np.mean([x["by_ratio"][rk][mn]["key_pruned_mean"] for x in rows])), 4),
                    "false_negatives": sum(x["by_ratio"][rk][mn]["false_negatives"] for x in rows),
                }
        return {
            "non_empty_buckets_mean": round(float(np.mean([x["non_empty_buckets_mean"] for x in rows])), 1),
            "mean_keys_per_bucket": round(float(np.mean([x["mean_keys_per_bucket"] for x in rows])), 2),
            "cnt_min": min(x["cnt_min"] for x in rows),
            "cnt_max": max(x["cnt_max"] for x in rows),
            "mean_mu_norm": round(float(np.mean([x["mean_mu_norm"] for x in rows])), 3),
            "mean_rms_dist": round(float(np.mean([x["mean_rms_dist"] for x in rows])), 3),
            "mean_rho_p": round(float(np.mean([x["mean_rho_p"] for x in rows])), 3),
            "mean_R_p": round(float(np.mean([x["mean_R_p"] for x in rows])), 3),
            "bucket_bound_violations": sum(x["bucket_bound_violations"] for x in rows),
            "total_false_negatives": sum(x["total_false_negatives"] for x in rows),
            "by_ratio": by_r,
        }

    page_balsa_summary = {
        "n_buckets_per_chunk": per_layer[0]["page_balsa"]["n_buckets_per_chunk"],
        "bytes_per_bucket": per_layer[0]["page_balsa"]["bytes_per_bucket"],
        "vram_4m_mib": per_layer[0]["page_balsa"]["vram_4m_mib"],
        "balsa_sign_code": _agg_page("balsa_sign_code"),
        "wbalsa_sign_code_control": _agg_page("wbalsa_sign_code_control"),
    }

    elapsed_s = time.perf_counter() - t_start
    return {
        "source": dump["source"],
        "n_layers": n_layers,
        "k_eval": k_eval_global,
        "r_prefix": r_prefix,
        "elapsed_s": round(elapsed_s, 3),
        "balsa_1m_gate": {
            "layers_passed": n_balsa_pass,
            "layers_total": n_layers,
            "target": "<=15% survivors @ 0.20% (1M equiv) in >=6/8 layers",
            "status": "PASS" if n_balsa_pass >= min(6, n_layers) else "FAIL",
        },
        "int4_insight": {
            "raw_balsa_crest_p99": raw_b["crest_prefix_p99_mean"],
            "subwht_crest_p99": swht_b["crest_prefix_p99_mean"],
            "signed_subwht_crest_p99": sswht_b["crest_prefix_p99_mean"],
            "raw_balsa_prefix_sqnr_db": raw_b["sqnr_db_prefix_mean"],
            "subwht_prefix_sqnr_db": swht_b["sqnr_db_prefix_mean"],
            "signed_subwht_prefix_sqnr_db": sswht_b["sqnr_db_prefix_mean"],
            "sqnr_gain_subwht_db": round(sqnr_gain_pure, 2),
            "sqnr_gain_signed_subwht_db": round(sqnr_gain_signed, 2),
            "recall_gain_subwht": round(rec_gain_pure, 5),
            "recall_gain_signed_subwht": round(rec_gain_signed, 5),
        },
        "aggregate_variants": agg_variants,
        "wbalsa_summary": wbalsa_summary,
        "rq_balsa_summary": rq_balsa_summary,
        "page_balsa_summary": page_balsa_summary,
        "morv_vs_split_summary": morv_summary,
        "cross_layer_overlap": overlap,
        "per_layer": per_layer,
    }


def format_markdown_report(res: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Core v6 8-Layer DSA Key Analysis Report",
        "",
        f"- **Source:** `{res['source']}`",
        f"- **Layers:** `{res['n_layers']}` | **Prefix `r`:** `{res['r_prefix']}` | **Eval `k`:** `{res['k_eval']}` | **Elapsed:** `{res['elapsed_s']:.2f} s`",
        f"- **Block-0 `BALSA` Gate (`<=15%` @ 1M equiv in `>=6/8` layers):** **`{res['balsa_1m_gate']['status']}`** (`{res['balsa_1m_gate']['layers_passed']}/{res['balsa_1m_gate']['layers_total']}`)",
        "",
        "## 1. Basis Comparison: `WHT-128` vs Raw `BALSA` vs `BALSA + Subspace-WHT` (8-Layer Mean)",
        "",
        "| Basis | Prefix Crest p99 | Prefix SQNR (dB) | Total SQNR (dB) | Top-K Recall | OOD Needle Rec | Surv @1.6% | Surv @0.4% | Surv @0.2% | Surv @0.05% | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in res["aggregate_variants"]:
        nr = f"{v['needle_recall_mean']*100:.1f}%" if v["needle_recall_mean"] is not None else "n/a"
        if "survivors_by_ratio" in v:
            sr = v["survivors_by_ratio"]
            s_cols = f"{sr['1.60%']*100:.1f}% | {sr['0.40%']*100:.1f}% | {sr['0.20%']*100:.1f}% | {sr['0.05%']*100:.1f}% | {v['total_false_negatives']}"
        else:
            s_cols = "n/a | n/a | n/a | n/a | n/a"
        lines.append(
            f"| `{v['name']}` | {v['crest_prefix_p99_mean']:.2f} | {v['sqnr_db_prefix_mean']:.2f} | "
            f"{v['sqnr_db_total_mean']:.2f} | {v['top_k_recall_mean']*100:.2f}% | {nr} | {s_cols} |"
        )

    ins = res["int4_insight"]
    lines.extend([
        "",
        f"> **INT4 Outlier Insight:** Raw `BALSA` concentrates anisotropic variance into leading coordinates "
        f"(prefix crest p99 `{ins['raw_balsa_crest_p99']:.2f}`, prefix SQNR `{ins['raw_balsa_prefix_sqnr_db']:.2f} dB`). "
        f"Applying `Subspace-WHT` flattens crest p99 to `{ins['subwht_crest_p99']:.2f}` / `{ins['signed_subwht_crest_p99']:.2f}`, "
        f"lifting prefix SQNR by `+{ins['sqnr_gain_subwht_db']:.2f} dB` (pure `H_64`) / "
        f"`+{ins['sqnr_gain_signed_subwht_db']:.2f} dB` (signed `H_64`) and changing Top-{res['k_eval']} recall by "
        f"`{ins['recall_gain_subwht']*100:+.2f} pp` / `{ins['recall_gain_signed_subwht']*100:+.2f} pp`.",
        "",
        "## 2. `Split-BALSA` vs `BALSA + MORV` (5% Outlier-RaBitQ Vault) @ `4M` & `8M`",
        "",
        "| Scheme | Bulk Recall | OOD Needle Rec | 4M VRAM (MiB) | 4M Host Tail (GiB) | 4M PCIe/step (MB) | 8M VRAM (MiB) | 8M PCIe/step (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    ms = res["morv_vs_split_summary"]
    b4, b8 = ms["budget_4m"], ms["budget_8m"]
    def fmt_opt(x: float | None) -> str:
        return f"{x*100:.1f}%" if x is not None else "n/a"
    lines.extend([
        f"| `Split-BALSA` (r=64 INT4 + 1B norm) | {ms['split_balsa_bulk_recall']*100:.2f}% | {fmt_opt(ms['split_balsa_ood_recall'])} | "
        f"{b4['split_balsa']['vram_mib']:.1f} | {b4['split_balsa']['host_tail_gib']:.3f} | {b4['split_balsa']['pcie_mb_per_step']:.1f} (~{b4['split_balsa']['pcie_ms_per_step_est']:.2f} ms) | "
        f"{b8['split_balsa']['vram_mib']:.1f} | {b8['split_balsa']['pcie_mb_per_step']:.1f} |",
        f"| `RaBitQ-128` (no vault, control) | {ms['rabitq128_novault_bulk_recall']*100:.2f}% | {fmt_opt(ms['rabitq128_novault_ood_recall'])} | 576.0 | 0.000 | 0.0 | 1152.0 | 0.0 |",
        f"| `BALSA+MORV-128` (5% INT4 vault) | {ms['morv128_bulk_recall']*100:.2f}% | {fmt_opt(ms['morv128_ood_recall'])} | "
        f"{b4['morv_128']['vram_mib']:.1f} | 0.000 | 0.0 | {b8['morv_128']['vram_mib']:.1f} | 0.0 |",
        f"| `BALSA+MORV-64` (5% INT4 vault) | {ms['morv64_bulk_recall']*100:.2f}% | {fmt_opt(ms['morv64_ood_recall'])} | "
        f"{b4['morv_64']['vram_mib']:.1f} | 0.000 | 0.0 | {b8['morv_64']['vram_mib']:.1f} | 0.0 |",
    ])
    if ms["vault_ood_capture_mean"] is not None:
        lines.append(f"\n- Tail-norm 5% Vault OOD needle capture rate (8-layer mean): **`{ms['vault_ood_capture_mean']*100:.1f}%`**")

    ov = res["cross_layer_overlap"]
    lines.extend([
        "",
        "## 3. Cross-Layer `4-Block` DSA Top-K Overlap (8x8)",
        "",
        f"- **Adjacent 4-block pairs:** `{ov['adjacent_4block_overlaps']}`",
        f"- **Mean / Min / Max:** `{ov['adjacent_mean']*100:.1f}%` / `{ov['adjacent_min']*100:.1f}%` / `{ov['adjacent_max']*100:.1f}%` -> **`{ov['index_cache_verdict']}`**",
        "",
        "| L | " + " | ".join(f"L{j}" for j in range(res["n_layers"])) + " |",
        "|---|" + "|".join("---:" for _ in range(res["n_layers"])) + "|",
    ])
    for i, row in enumerate(ov["overlap_matrix"]):
        lines.append(f"| L{i} | " + " | ".join(f"{x*100:.0f}%" for x in row) + " |")

    lines.extend([
        "",
        "## 4. Needle-Rank Growth vs `N` & Attention Dilution (`k = 2048 -> 4096 -> 8192`)",
        "",
        "| Layer | `rank(N)` Slope | `R^2` | Mass @2048 | Mass @4096 | Mass @8192 | Needle Rec 2K->4K->8K |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for pl in res["per_layer"]:
        nd = pl["needle_and_dilution"]
        dmap = {x["k"]: x for x in nd["attention_dilution"]}
        def fm(kv: int) -> str:
            return f"{dmap[kv]['topk_mass_mean']*100:.1f}%" if kv in dmap else "n/a"
        def fr(kv: int) -> str:
            v = dmap.get(kv, {}).get("needle_recall")
            return f"{v*100:.0f}%" if v is not None else "n/a"
        sl = f"{nd['rank_linear_slope']:.5f}" if nd["rank_linear_slope"] is not None else "n/a"
        r2 = f"{nd['rank_linear_r2']:.3f}" if nd["rank_linear_r2"] is not None else "n/a"
        lines.append(
            f"| L{pl['layer']} | {sl} | {r2} | {fm(2048)} | {fm(4096)} | {fm(8192)} | {fr(2048)} -> {fr(4096)} -> {fr(8192)} |"
        )

    # Section 5: W-BALSA soundness upgrades.
    wb = res["wbalsa_summary"]
    lines.extend([
        "",
        "## 5. `W-BALSA` Soundness: Tikhonov Floor (`1e-2`), `FP8` `ceil` Tail Norm & Tight Negative-Head Bound",
        "",
        "| Variant | Floored Modes | `cond(S_reg)` | `||T_k||_2` | Pref/Tail SQNR (dB) | Bulk Rec | OOD Rec | OOD `||k_tail||` | Surv @0.2% | Surv @0.05% | Cert Viol | Cert FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key in ("raw", "tikhonov"):
        wr = wb[key]
        lines.append(
            f"| `{wr['label']}` | {wr['floored_modes_mean']:.1f} | {wr['cond_sigma_reg_mean']:.1f} | "
            f"{wr['tk_op_norm_mean']:.2f} | {wr['sqnr_db_prefix_mean']:.2f} / {wr['sqnr_db_tail_mean']:.2f} | "
            f"{wr['bulk_recall_mean']*100:.2f}% | {fmt_opt(wr['ood_needle_recall_mean'])} | "
            f"{wr['ood_tail_norm_mean'] if wr['ood_tail_norm_mean'] is not None else 'n/a'} | "
            f"{wr['survivors_by_ratio']['0.20%']*100:.1f}% | {wr['survivors_by_ratio']['0.05%']*100:.1f}% | "
            f"{wr['cert_bound_violations']} | {wr['cert_false_negatives']} |"
        )

    wt = wb["tikhonov"]
    lines.extend([
        "",
        f"### Tail-Norm Ablation vs Full Dequantized INT4 Score (`{wt['label']}`, 8-Layer Total)",
        "",
        f"- Dequantized INT4 tail norm exceeds FP32 tail norm on **`{wt['tail_norm_int4_gt_fp32_frac_mean']*100:.1f}%`** of tokens "
        f"(max delta `+{wt['tail_norm_int4_minus_fp32_max']:.4f}`); `FP8 E4M3FN ceil` adds mean `+{wt['tail_norm_fp8_ceil_inflation_pct_mean']:.2f}%` headroom.",
        "",
        "| Tail-Norm Mode | CS Norm Fail (`norm < ||k_hat_tail||`) | Worst Deficit | Query Viol / FN (8L) | Surv @0.2% | Surv @0.05% |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for nm, label_nm in (
        ("fp32_exact", "FP32 `||k_tail||_2` (exact, no INT4)"),
        ("fp32_fp8_ceil", "FP32 `fp8_ceil(||k_tail||_2)` (no INT4)"),
        ("int4_fp8_rn", "Dequant INT4 `fp8_rn(||k_hat_tail||_2)` (RN)"),
        ("int4_fp8_ceil", "Dequant INT4 `fp8_ceil(||k_hat_tail||_2)` (**W-BALSA cert**)"),
    ):
        ab = wt["tail_norm_ablation"][nm]
        cs_pct = (ab["cs_norm_failures"] / float(max(ab["n_tokens_total"], 1))) * 100.0
        lines.append(
            f"| {label_nm} | {ab['cs_norm_failures']} / {ab['n_tokens_total']} ({cs_pct:.1f}%) | "
            f"{ab['worst_norm_deficit_pct']:+.2f}% | {ab['bound_violations']} / {ab['total_false_negatives']} | "
            f"{ab['surv_020_mean']*100:.1f}% | {ab['surv_005_mean']*100:.1f}% |"
        )
    lines.append(
        f"\n- **Tight negative-head bound** (`w_h * ReLU(pre_h - e_h)` upper / `w_h * ReLU(pre_h + e_h)` lower for `w_h < 0`, "
        f"i.e. exact penalty lower bound `|w_h| * ReLU(pre_h - e_h)`) vs dropping negative-head upper to `0.0`: "
        f"saves **`{wt['neg_head_savings_pp']['0.20%']:+.2f} pp`** @ `0.20%` and **`{wt['neg_head_savings_pp']['0.05%']:+.2f} pp`** @ `0.05%` "
        f"(`{wt['survivors_by_ratio']['0.05%']*100:.1f}%` vs `{wt['neg_head_loose_survivors']['0.05%']*100:.1f}%`)."
    )

    # Section 6: RQ-BALSA simulator.
    rq = res["rq_balsa_summary"]
    lines.extend([
        "",
        "## 6. `RQ-BALSA` (`28 B/tok` VRAM + `2%` OOD Vault + `64 B` Host Tails) & `18 B/tok` Fallback (`4M x 8L`)",
        "",
        "| Scheme | 2-Stage Bulk/OOD Rec | VRAM-Only Bulk/OOD Rec | 2% Vault OOD Cap | 1-Row Surv @0.05% | 7-Row Union Surv / Host-Fetch @0.05% | 4M VRAM Base (+Vault+Bitset) | 4M PCIe (64B tails) | Viol / FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tk_rq in ("rq28", "rq18"):
        rr = rq[tk_rq]
        r05 = rr["by_ratio"]["0.05%"]
        lines.append(
            f"| `{rr['name']}` ({rr['bytes_per_tok']} B) | "
            f"{rr['bulk_recall_2stage']*100:.2f}% / {fmt_opt(rr['ood_recall_2stage'])} | "
            f"{rr['bulk_recall_vram_only']*100:.2f}% / {fmt_opt(rr['ood_recall_vram_only'])} | "
            f"{fmt_opt(rr['vault_ood_capture_mean'])} | "
            f"{r05['single_survivor_mean']*100:.1f}% | "
            f"{r05['union7_survivor_mean']*100:.1f}% / {r05['union7_host_fetch_mean']*100:.1f}% | "
            f"{rr['vram_4m_base_mib']:.1f} ({rr['vram_4m_total_mib']:.1f} tot) MiB | "
            f"{r05['pcie_4m_mib_per_step']:.1f} MiB (~{r05['pcie_4m_ms_per_step']:.2f} ms) | "
            f"{rr['bound_violations']} / {rr['total_false_negatives']} |"
        )
    lines.append(
        "\n- Note: `2-Stage` recalls match full dequantized INT4 (`0` FN vs `64 B`-aligned Host tails); "
        "`VRAM-Only` reports un-fetched `28 B`/`18 B` + `2%` Vault (`54 B/tok = 34.56 MiB`) + `512 KiB` union bitset (`0.5 MiB`)."
    )

    # Section 7: Page-BALSA lossless bucket-skip simulator.
    pb = res["page_balsa_summary"]
    pbo = pb["balsa_sign_code"]
    pbw = pb["wbalsa_sign_code_control"]
    lines.extend([
        "",
        f"## 7. `Page-BALSA` Intra-Chunk `10-Bit` Angular `64K` Buckets (`{pb['n_buckets_per_chunk']}` buckets, `{pb['bytes_per_bucket']:.0f} B/bucket` = `{pb['vram_4m_mib']:.1f} MiB @ 4M x 8L`)",
        "",
        f"- **Ordered `BALSA` 10-bit sign code:** mean `{pbo['non_empty_buckets_mean']:.1f}` non-empty buckets (`{pbo['mean_keys_per_bucket']:.1f}` keys/bucket, range `{pbo['cnt_min']}..{pbo['cnt_max']}`), "
        f"`||mu_P||` `{pbo['mean_mu_norm']:.2f}`, RMS `{pbo['mean_rms_dist']:.2f}`, `rho_P` max-mean `{pbo['mean_rho_p']:.2f}`, `R_P` `{pbo['mean_R_p']:.2f}`, viol `{pbo['bucket_bound_violations']}`, FN `{pbo['total_false_negatives']}`",
        f"- **Control (`W-BALSA` 10-bit sign code):** mean `{pbw['non_empty_buckets_mean']:.1f}` buckets (range `{pbw['cnt_min']}..{pbw['cnt_max']}`), "
        f"`||mu_P||` `{pbw['mean_mu_norm']:.2f}`, RMS `{pbw['mean_rms_dist']:.2f}`, `rho_P` max-mean `{pbw['mean_rho_p']:.2f}`, `R_P` `{pbw['mean_R_p']:.2f}`",
        "",
        "| `k/N` Ratio | `cert_lower` Bkt/Key Skip | `branch_and_bound` Bkt/Key Skip | `oracle_tau` Bkt/Key Skip | Control (`W-BALSA` B&B) Bkt/Key Skip | FN |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for rk in ("1.60%", "0.20%", "0.05%"):
        dc = pbo["by_ratio"][rk]["cert_lower"]
        db = pbo["by_ratio"][rk]["branch_and_bound"]
        do = pbo["by_ratio"][rk]["oracle_tau"]
        dw = pbw["by_ratio"][rk]["branch_and_bound"]
        fn_sum = dc["false_negatives"] + db["false_negatives"] + do["false_negatives"]
        lines.append(
            f"| `{rk}` | {dc['bucket_pruned_mean']*100:.1f}% / {dc['key_pruned_mean']*100:.1f}% | "
            f"**{db['bucket_pruned_mean']*100:.1f}%** / {db['key_pruned_mean']*100:.1f}% | "
            f"{do['bucket_pruned_mean']*100:.1f}% / {do['key_pruned_mean']*100:.1f}% | "
            f"{dw['bucket_pruned_mean']*100:.1f}% / {dw['key_pruned_mean']*100:.1f}% | {fn_sum} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_self_test(json_out: pathlib.Path | None, md_out: pathlib.Path | None) -> int:
    # Generate synthetic 8-layer anisotropic + OOD-needle dump (N=16384 so k=2048,4096,8192 all fit!).
    dump = generate_synthetic_8layer_dump(n_tokens=16384, n_queries=16, n_heads=32, d_head=128, n_layers=8, seed=20261223)
    res = run_analysis(dump, r_prefix=64, vault_frac=0.05)

    # Rigorous mathematical invariants asserted on ALL 8 layers:
    for pl in res["per_layer"]:
        assert pl["balsa_biorth_err"] < 1e-8, f"L{pl['layer']} biorth err={pl['balsa_biorth_err']}"
        assert pl["balsa_cov_err_k"] < 1e-6, f"L{pl['layer']} cov_err_k={pl['balsa_cov_err_k']}"
        assert pl["balsa_cov_err_q"] < 1e-6, f"L{pl['layer']} cov_err_q={pl['balsa_cov_err_q']}"
        for v in pl["variants"]:
            if v["balsa_bounds"] is not None:
                assert v["balsa_bounds"]["bound_violations"] == 0, (
                    f"L{pl['layer']} {v['name']} bound_violations={v['balsa_bounds']['bound_violations']}"
                )
                for rk, info in v["balsa_bounds"]["by_ratio"].items():
                    assert info["false_negatives"] == 0, (
                        f"L{pl['layer']} {v['name']} {rk} FN={info['false_negatives']}"
                    )

    # Confirm Subspace-WHT strictly improves prefix SQNR over raw BALSA on anisotropic keys!
    ins = res["int4_insight"]
    assert ins["sqnr_gain_signed_subwht_db"] > 0.5, f"Expected Signed Subspace-WHT SQNR gain, got {ins}"

    # Verify W-BALSA (Tikhonov 1e-2 + dequantized INT4 FP8 ceil + exact neg-head bound) invariants.
    for pl in res["per_layer"]:
        for key in ("wbalsa_raw", "wbalsa_tikhonov"):
            wb_l = pl[key]
            assert wb_l["biorth_err"] < 1e-8, f"L{pl['layer']} {key} biorth_err={wb_l['biorth_err']}"
            assert wb_l["cov_err_k"] < 1e-6, f"L{pl['layer']} {key} cov_err_k={wb_l['cov_err_k']}"
            assert wb_l["cov_err_q"] < 1e-6, f"L{pl['layer']} {key} cov_err_q={wb_l['cov_err_q']}"
            assert wb_l["cert_bound_violations"] == 0, f"L{pl['layer']} {key} cert_viol={wb_l['cert_bound_violations']}"
            assert wb_l["cert_false_negatives"] == 0, f"L{pl['layer']} {key} cert_fn={wb_l['cert_false_negatives']}"
            assert wb_l["tail_norm_ablation"]["int4_fp8_ceil"]["cs_norm_failures"] == 0, (
                f"L{pl['layer']} {key} cs_norm_failures!=0"
            )
            for rk, sav in wb_l["neg_head_savings_pp"].items():
                assert sav >= -1e-6, f"L{pl['layer']} {key} {rk} tight neg-head worse than loose: {sav}"

        # Verify RQ-BALSA-28 and RQ-BALSA-18 fallback exactness & byte accounting.
        for tk_rq, exp_b, exp_mib in (("rq28", 28, 896.0), ("rq18", 18, 576.0)):
            rr = pl["rq_balsa"][tk_rq]
            assert rr["bytes_per_tok"] == exp_b and abs(rr["vram_4m_base_mib"] - exp_mib) < 1e-6
            assert rr["bound_violations"] == 0, f"L{pl['layer']} {tk_rq} viol={rr['bound_violations']}"
            assert rr["total_false_negatives"] == 0, f"L{pl['layer']} {tk_rq} fn={rr['total_false_negatives']}"

        # Verify Page-BALSA exact bucket bounds & 0 false negatives on ALL pruning modes.
        pb_l = pl["page_balsa"]
        assert abs(pb_l["vram_4m_mib"] - 34.0) < 1e-6, f"Page-BALSA VRAM={pb_l['vram_4m_mib']}"
        for ck in ("balsa_sign_code", "wbalsa_sign_code_control"):
            pc = pb_l[ck]
            assert pc["bucket_bound_violations"] == 0, f"L{pl['layer']} Page-BALSA {ck} viol={pc['bucket_bound_violations']}"
            assert pc["total_false_negatives"] == 0, f"L{pl['layer']} Page-BALSA {ck} fn={pc['total_false_negatives']}"

    # Verify .npz and raw BF16 directory loaders round-trip cleanly.
    import tempfile
    tiny = generate_synthetic_8layer_dump(n_tokens=256, n_queries=4, n_heads=8, d_head=128, n_layers=2, seed=9)
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        npz_p = td_path / "dump.npz"
        save_dict: dict[str, Any] = {"needle_idx": tiny["needle_idx"], "needle_q_mask": tiny["needle_q_mask"]}
        for l_idx, ld in enumerate(tiny["layers"]):
            save_dict[f"k_{l_idx}"] = ld["k"].astype(np.float16)
            save_dict[f"q_{l_idx}"] = ld["q"].astype(np.float16)
            save_dict[f"w_{l_idx}"] = ld["w"].astype(np.float32)
        np.savez(npz_p, **save_dict)
        loaded_npz = load_dump(npz_p)
        assert len(loaded_npz["layers"]) == 2 and loaded_npz["layers"][0]["k"].shape == (256, 128)

        raw_dir = td_path / "raw_bf16"
        raw_dir.mkdir()
        (raw_dir / "meta.json").write_text(
            json.dumps({"n_layers": 2, "d_head": 128, "n_heads": 8, "seq_len": 256, "n_queries": 4, "dtype": "bf16"}),
            encoding="utf-8",
        )
        for l_idx, ld in enumerate(tiny["layers"]):
            (ld["k"].astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tofile(raw_dir / f"layer_{l_idx}_keys.bin")
            (ld["q"].astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tofile(raw_dir / f"layer_{l_idx}_queries.bin")
            ld["w"].astype(np.float32).tofile(raw_dir / f"layer_{l_idx}_weights.bin")
        (raw_dir / "needle_idx.json").write_text(json.dumps(tiny["needle_idx"].tolist()), encoding="utf-8")
        loaded_raw = load_dump(raw_dir)
        assert len(loaded_raw["layers"]) == 2 and loaded_raw["layers"][0]["k"].dtype == np.float32
        assert np.allclose(loaded_raw["layers"][0]["k"], tiny["layers"][0]["k"], atol=0.1)

    md = format_markdown_report(res)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if md_out:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(md, encoding="utf-8")

    print(md)
    print(f"SELF-TEST PASS: analyze_8layer_keys.py (0 bound violations, 0 false negatives across 8 layers, "
          f"biorth<1e-8, elapsed={res['elapsed_s']:.2f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Core v6 offline 8-layer DSA key/query analyzer")
    ap.add_argument("--input", default=None, help="Path to .npz file or raw binary dump dir with meta.json")
    ap.add_argument("--n-layers", type=int, default=None, help="Override layer count (default: auto/8)")
    ap.add_argument("--r-prefix", type=int, default=RANK_PREFIX_DEFAULT, help="BALSA prefix rank (default: 64)")
    ap.add_argument("--vault-frac", type=float, default=0.05, help="MORV outlier vault fraction (default: 0.05)")
    ap.add_argument("--json-out", default=None, help="Optional output JSON report path")
    ap.add_argument("--md-out", default=None, help="Optional output Markdown report path")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic 8-layer CPU self-test and print report")
    args = ap.parse_args()

    jp = pathlib.Path(args.json_out) if args.json_out else None
    mp = pathlib.Path(args.md_out) if args.md_out else None

    if args.self_test:
        return run_self_test(jp, mp)

    if not args.input:
        ap.error("--input is required unless --self-test is specified")

    dump = load_dump(pathlib.Path(args.input), n_layers_override=args.n_layers)
    res = run_analysis(dump, r_prefix=args.r_prefix, vault_frac=args.vault_frac)
    md = format_markdown_report(res)
    if jp:
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if mp:
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
