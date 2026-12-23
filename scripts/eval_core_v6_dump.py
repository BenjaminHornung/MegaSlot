#!/usr/bin/env python3
"""
Core v6 512K Activation Dump — 6-Gate Go/No-Go Evaluation Suite (CV6DUMP1)

Standalone Python 3 script (NumPy only; zero PyTorch, zero Qwen hardcoding).
Reads <dump_dir>/audit_summary.json + <dump_dir>/dsa_layer_<L>.cv6 written by
nefon/include/nemochonk_audit_dump.hpp and produces a complete 6-Gate Go/No-Go
Report in both JSON and Markdown:

  Gate 1: DSA 0-Plateau (exact t_2048 <= 0 fraction & quantiles per DSA layer)
  Gate 2: Hybrid QKLT-K32 (+2% outlier) + WHT-V2 vs WHT K4V2 (head_dim=256)
  Gate 3: R-QKLT L1 Sketch Recall at 8M-ratio ({6,8,12,14} B/tok x {x16,x32})
          + worst-query residual-norm & certified error-bound diagnostic
  Gate 4: Per-Head alpha_h(8M) = 1 + ln(8)/(s*_h - sbar_h) for all 128 DSA heads
          + ready-to-paste NEFON_DSA_PER_HEAD_ALPHA string
  Gate 5: GDP-H3 768-Head beta_bar < 1e-4 check (Opus Paket #3 §5.3)
  Gate 6: MoE U(M) (M in {1,2,4,7,8,16,32,64}) & m_e occupancy histogram
          (cold trellis decode share m_e <= 3)
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# -----------------------------------------------------------------------------
# CV6DUMP1 Binary Constants (must match nefon/include/nemochonk_audit_dump.hpp)
# -----------------------------------------------------------------------------
CV6_MAGIC = b"CV6DUMP1"
CV6_VERSION = 1
CV6_HEADER_SIZE = 128
CV6_REC_HEADER_SIZE = 16

CV6_DTYPE_FP16 = 1
CV6_DTYPE_BF16 = 2

CV6_TAG_DSA_KEYS = 0x00010001
CV6_TAG_DSA_QUERIES = 0x00010002
CV6_TAG_DSA_KTH_SCORES = 0x00010003

# Exact Lloyd-Max Gaussian scalar quantizer tables from Opus Paket #3 (20_qklt_sketch.py)
QKLT_STEP: Dict[int, float] = {
    1: 1.596,
    2: 0.9957,
    3: 0.586,
    4: 0.3352,
    5: 0.1881,
    6: 0.1041,
    7: 0.0568,
    8: 0.0308,
    9: 0.0166,
    10: 0.0089,
    11: 0.0047,
    12: 0.0025,
}
QKLT_DIST: List[float] = [
    1.0,
    0.3634,
    0.1188,
    0.03744,
    0.01154,
    0.00349,
    0.00104,
    0.00031,
    0.00009,
    2.3e-5,
    6.6e-6,
    1.8e-6,
    5e-7,
    1.4e-7,
]

OPUS_ZIPF_U_REF = {1: 10.0, 8: 53.0, 16: 84.0, 32: 130.0, 64: 184.0}
TARGET_CTX_8M = 8 * 1024 * 1024  # 8,388,608


# -----------------------------------------------------------------------------
# CV6DUMP1 Binary Reader
# -----------------------------------------------------------------------------
def _decode_q16(raw: bytes, dtype: int) -> np.ndarray:
    if dtype == CV6_DTYPE_FP16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if dtype == CV6_DTYPE_BF16:
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32)
    raise ValueError(f"Unsupported CV6DUMP1 dtype code: {dtype}")


def load_cv6_layer(path: Path) -> Dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < CV6_HEADER_SIZE:
        raise ValueError(f"{path}: truncated file ({len(raw)} B < {CV6_HEADER_SIZE} B)")

    hdr_bytes = raw[:CV6_HEADER_SIZE]
    fields = struct.unpack("<8s18I4Q4I", hdr_bytes)
    magic = fields[0]
    if magic != CV6_MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r} (expected {CV6_MAGIC!r})")

    crc_calc = zlib.crc32(hdr_bytes[:124]) & 0xFFFFFFFF
    crc_file = fields[26]
    if crc_calc != crc_file:
        raise ValueError(
            f"{path}: header CRC-32 mismatch (calc=0x{crc_calc:08x}, file=0x{crc_file:08x})"
        )

    header = {
        "version": fields[1],
        "header_size": fields[2],
        "layer_ord": fields[3],
        "block_idx": fields[4],
        "dtype": fields[5],
        "flags": fields[6],
        "num_dsa_layers": fields[7],
        "n_heads": fields[8],
        "n_kv_heads": fields[9],
        "head_dim": fields[10],
        "idx_heads": fields[11],
        "idx_dim": fields[12],
        "topk": fields[13],
        "num_gdp_layers": fields[14],
        "gdp_heads": fields[15],
        "num_moe_layers": fields[16],
        "num_experts": fields[17],
        "moe_topk": fields[18],
        "total_ctx_tokens_seen": fields[19],
        "stored_kv_tokens": fields[20],
        "total_queries_seen": fields[21],
        "stored_queries": fields[22],
        "max_ctx_tokens": fields[23],
        "kv_stride": fields[24],
        "record_count": fields[25],
        "header_crc32": crc_file,
    }
    if header["version"] != CV6_VERSION or header["header_size"] != CV6_HEADER_SIZE:
        raise ValueError(
            f"{path}: unsupported version/header_size ({header['version']}/{header['header_size']})"
        )

    kv_dim = header["n_kv_heads"] * header["head_dim"]
    idx_dim = header["idx_dim"]
    idx_heads = header["idx_heads"]
    n_heads = header["n_heads"]
    head_dim = header["head_dim"]
    dtype = header["dtype"]

    out: Dict[str, Any] = {
        "header": header,
        "positions": np.empty((0,), dtype=np.int32),
        "idx_k": np.empty((0, idx_dim), dtype=np.float32),
        "k": np.empty((0, kv_dim), dtype=np.float32),
        "v": np.empty((0, kv_dim), dtype=np.float32),
        "query_ordinals": np.empty((0,), dtype=np.int32),
        "idx_q": np.empty((0, idx_heads, idx_dim), dtype=np.float32),
        "idx_w": np.empty((0, idx_heads), dtype=np.float32),
        "attn_q": np.empty((0, n_heads, head_dim), dtype=np.float32),
        "kth_scores": np.empty((0,), dtype=np.float32),
    }

    off = CV6_HEADER_SIZE
    for rec_i in range(header["record_count"]):
        if off + CV6_REC_HEADER_SIZE > len(raw):
            raise ValueError(f"{path}: truncated record header #{rec_i}")
        tag, count, plen = struct.unpack("<IIQ", raw[off : off + CV6_REC_HEADER_SIZE])
        off += CV6_REC_HEADER_SIZE
        if off + plen > len(raw):
            raise ValueError(f"{path}: truncated record #{rec_i} payload (need {plen} B)")
        pay = memoryview(raw)[off : off + plen]
        off += plen

        if tag == CV6_TAG_DSA_KEYS:
            p_off = 0
            pos_bytes = count * 4
            out["positions"] = np.frombuffer(pay[p_off : p_off + pos_bytes], dtype="<i4").copy()
            p_off += pos_bytes

            ik_bytes = count * idx_dim * 2
            out["idx_k"] = _decode_q16(pay[p_off : p_off + ik_bytes], dtype).reshape(count, idx_dim)
            p_off += ik_bytes

            k_bytes = count * kv_dim * 2
            out["k"] = _decode_q16(pay[p_off : p_off + k_bytes], dtype).reshape(count, kv_dim)
            p_off += k_bytes

            v_bytes = count * kv_dim * 2
            out["v"] = _decode_q16(pay[p_off : p_off + v_bytes], dtype).reshape(count, kv_dim)
            p_off += v_bytes
            if p_off != plen:
                raise ValueError(f"{path}: DSA keys payload size mismatch ({p_off} vs {plen})")

        elif tag == CV6_TAG_DSA_QUERIES:
            p_off = 0
            ord_bytes = count * 4
            out["query_ordinals"] = np.frombuffer(pay[p_off : p_off + ord_bytes], dtype="<i4").copy()
            p_off += ord_bytes

            iq_bytes = count * idx_heads * idx_dim * 2
            out["idx_q"] = _decode_q16(pay[p_off : p_off + iq_bytes], dtype).reshape(
                count, idx_heads, idx_dim
            )
            p_off += iq_bytes

            iw_bytes = count * idx_heads * 4
            out["idx_w"] = np.frombuffer(pay[p_off : p_off + iw_bytes], dtype="<f4").reshape(
                count, idx_heads
            ).copy()
            p_off += iw_bytes

            aq_bytes = count * n_heads * head_dim * 2
            out["attn_q"] = _decode_q16(pay[p_off : p_off + aq_bytes], dtype).reshape(
                count, n_heads, head_dim
            )
            p_off += aq_bytes
            if p_off != plen:
                raise ValueError(f"{path}: DSA queries payload size mismatch ({p_off} vs {plen})")

        elif tag == CV6_TAG_DSA_KTH_SCORES:
            expected = count * 4
            if expected != plen:
                raise ValueError(f"{path}: kth_scores payload mismatch ({expected} vs {plen})")
            out["kth_scores"] = np.frombuffer(pay, dtype="<f4").copy()

    return out


# -----------------------------------------------------------------------------
# Pure-NumPy Mathematical Kernels (Exact Opus Paket #3 Definitions)
# -----------------------------------------------------------------------------
def wht_matrix(d: int, seed: int = 5) -> np.ndarray:
    """Randomized orthogonal Walsh-Hadamard matrix of size d x d (d power of 2)."""
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(d,)).astype(np.float32) * 2.0 - 1.0
    return (h / math.sqrt(d)) * signs[None, :]


def wht_group_quant(x: np.ndarray, bits: int, zp: bool, h_mat: np.ndarray) -> np.ndarray:
    """K4V2-style R-WHT128 block transform + 32-element group quantization."""
    n, d = x.shape
    blk = h_mat.shape[0]
    if d % blk != 0:
        raise ValueError(f"head_dim={d} not divisible by WHT block size {blk}")
    n_blk = d // blk
    x_blk = x.reshape(n, n_blk, blk)
    y = np.einsum("nbd,ed->nbe", x_blk, h_mat).reshape(n, d // 32, 32)
    lo = y.min(axis=-1, keepdims=True)
    hi = y.max(axis=-1, keepdims=True)
    if zp:
        qmax = float((1 << bits) - 1)
        scale = np.maximum((hi - lo) / qmax, 1e-9)
        z = np.clip(np.round((y - lo) / scale), 0.0, qmax) * scale + lo
    else:
        qhalf = float((1 << (bits - 1)) - 0.5)
        scale = np.maximum(np.maximum(-lo, hi) / qhalf, 1e-9)
        z = (np.clip(np.round(y / scale - 0.5) + 0.5, -qhalf, qhalf)) * scale
    z_blk = z.reshape(n, n_blk, blk)
    out = np.einsum("nbe,ed->nbd", z_blk, h_mat).reshape(n, d)
    return out.astype(np.float32)


def generalized_klt(k_mat: np.ndarray, metric_g: np.ndarray, rho: float = 0.02) -> Dict[str, np.ndarray]:
    """Generalized KLT in metric G: z = (k - mu) E, k_hat = mu + z D, with A = G_reg^(1/2)."""
    d = metric_g.shape[0]
    g64 = 0.5 * (metric_g.astype(np.float64) + metric_g.astype(np.float64).T)
    tr = float(np.trace(g64))
    if not math.isfinite(tr) or tr <= 1e-12:
        g64 = np.eye(d, dtype=np.float64)
    else:
        g64 = g64 + rho * (tr / d) * np.eye(d, dtype=np.float64)

    e, v = np.linalg.eigh(g64)
    e = np.maximum(e, 1e-12)
    sqrt_e = np.sqrt(e)
    inv_sqrt_e = 1.0 / sqrt_e
    a_mat = (v * sqrt_e[None, :]) @ v.T
    ai_mat = (v * inv_sqrt_e[None, :]) @ v.T

    k64 = k_mat.astype(np.float64)
    mu = k64.mean(axis=0)
    x = k64 - mu
    sk = (x.T @ x) / max(1, len(x))
    m_mat = a_mat @ sk @ a_mat
    m_mat = 0.5 * (m_mat + m_mat.T)
    eigvals, u_mat = np.linalg.eigh(m_mat)
    order = np.argsort(eigvals)[::-1]
    u_mat = u_mat[:, order]
    lam = np.maximum(eigvals[order], 1e-12)

    return {
        "mu": mu.astype(np.float32),
        "E": (a_mat @ u_mat).astype(np.float32),
        "D": (u_mat.T @ ai_mat).astype(np.float32),
        "Ai": ai_mat.astype(np.float32),
        "l": lam.astype(np.float32),
    }


def alloc_bits(lam: np.ndarray, total_bits: int, max_bits: int = 8) -> np.ndarray:
    """Greedy marginal distortion bit allocation (matches 20_qklt_sketch.py)."""
    d = len(lam)
    bits = [0] * d
    lam_list = [float(v) for v in lam]
    heap: List[Tuple[float, int]] = [
        (-(lam_list[i] * (QKLT_DIST[0] - QKLT_DIST[1])), i) for i in range(d)
    ]
    heapq.heapify(heap)
    for _ in range(total_bits):
        if not heap:
            break
        _, i = heapq.heappop(heap)
        bits[i] += 1
        if bits[i] < max_bits:
            gain = lam_list[i] * (QKLT_DIST[bits[i]] - QKLT_DIST[bits[i] + 1])
            heapq.heappush(heap, (-gain, i))
    return np.array(bits, dtype=np.int32)


def scalar_quant(z: np.ndarray, lam: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Lloyd-Max Gaussian scalar quantizer per transformed coordinate."""
    out = np.zeros_like(z, dtype=np.float32)
    for bb in np.unique(bits):
        b_int = int(bb)
        if b_int <= 0:
            continue
        idx = np.where(bits == b_int)[0]
        step = np.sqrt(lam[idx]) * QKLT_STEP[b_int]
        step = np.maximum(step, 1e-12)
        n_lvl = 1 << b_int
        q = np.clip(np.floor(z[:, idx] / step[None, :]), -(n_lvl // 2), (n_lvl // 2) - 1)
        out[:, idx] = (q + 0.5) * step[None, :]
    return out


def qklt_encode(
    basis: Dict[str, np.ndarray],
    x: np.ndarray,
    byte_budget: int,
    max_bits: int = 8,
    outlier_frac: float = 0.0,
) -> Tuple[np.ndarray, float, float]:
    """Encodes X in basis with exact byte budget + top-outlier exact side table."""
    z = (x - basis["mu"][None, :]) @ basis["E"]
    bits = alloc_bits(basis["l"], int(8 * byte_budget), max_bits=max_bits)
    zh = scalar_quant(z, basis["l"], bits)
    x_hat = basis["mu"][None, :] + zh @ basis["D"]
    err2 = np.sum((z - zh) ** 2, axis=1)
    rms_err = float(np.sqrt(np.mean(err2))) if len(err2) > 0 else 0.0

    if outlier_frac > 0.0 and len(x) > 1:
        n_out = max(1, min(len(x) - 1, int(outlier_frac * len(x))))
        # Partition to find top n_out highest-error tokens
        part = np.argpartition(err2, -n_out)
        top_idx = part[-n_out:]
        x_hat[top_idx] = x[top_idx]
        rest_idx = part[:-n_out]
        tau = float(np.sqrt(np.max(err2[rest_idx]))) if len(rest_idx) > 0 else 0.0
    else:
        tau = float(np.sqrt(np.max(err2))) if len(err2) > 0 else 0.0

    return x_hat.astype(np.float32), tau, rms_err


def chunk_local_qklt_encode(
    k_mat: np.ndarray,
    metric_g: np.ndarray,
    byte_budget: int,
    n_chunks: int,
    rho: float = 0.02,
    max_bits: int = 8,
    outlier_frac: float = 0.02,
) -> Tuple[np.ndarray, float, float, List[Dict[str, np.ndarray]]]:
    """Fits chunk-local generalized KLT along positional chunks with outlier side-table."""
    n = len(k_mat)
    eff_chunks = max(1, min(n_chunks, n // max(64, k_mat.shape[1])))
    bounds = np.linspace(0, n, eff_chunks + 1, dtype=np.int64)
    k_hat = np.empty_like(k_mat, dtype=np.float32)
    max_tau = 0.0
    rms_sq_sum = 0.0
    bases: List[Dict[str, np.ndarray]] = []
    for c in range(eff_chunks):
        s, e = int(bounds[c]), int(bounds[c + 1])
        chunk = k_mat[s:e]
        basis = generalized_klt(chunk, metric_g, rho=rho)
        kh, tau, rms = qklt_encode(
            basis, chunk, byte_budget=byte_budget, max_bits=max_bits, outlier_frac=outlier_frac
        )
        k_hat[s:e] = kh
        max_tau = max(max_tau, tau)
        rms_sq_sum += (rms * rms) * len(chunk)
        bases.append(basis)
    overall_rms = math.sqrt(rms_sq_sum / max(1, n))
    return k_hat, max_tau, overall_rms, bases


def dsa_index_score(q: np.ndarray, w: np.ndarray, k_mat: np.ndarray, q_batch: int = 32) -> np.ndarray:
    """Exact DSA Indexer score: I(q, k) = sum_j w_j * ReLU(q_j . k) -> [Q, N]."""
    num_q, h_idx, _ = q.shape
    num_k = k_mat.shape[0]
    out = np.empty((num_q, num_k), dtype=np.float32)
    kt = k_mat.T
    for s in range(0, num_q, q_batch):
        e = min(num_q, s + q_batch)
        acc = np.zeros((e - s, num_k), dtype=np.float32)
        for j in range(h_idx):
            dots = q[s:e, j] @ kt
            np.maximum(dots, 0.0, out=dots)
            acc += dots * w[s:e, j : j + 1]
        out[s:e] = acc
    return out


def r_qklt_query_metric(
    q: np.ndarray,
    w: np.ndarray,
    k_mat: np.ndarray,
    frac: float = 0.002,
    max_keys: int = 32768,
) -> np.ndarray:
    """Rank-invariant active-head query metric (21_qklt_rank.py: qnorm)."""
    num_q, h_idx, d = q.shape
    rng = np.random.default_rng(1)
    if len(k_mat) > max_keys:
        kk = k_mat[rng.choice(len(k_mat), size=max_keys, replace=False)]
    else:
        kk = k_mat
    n_kk = len(kk)
    tail_k = max(8, min(n_kk, int(frac * n_kk)))
    sd_k = max(8, min(n_kk, int(0.02 * n_kk)))
    stride = 4 if tail_k >= 16 else 1

    g_cov = np.zeros((d, d), dtype=np.float64)
    g_count = 0
    for s in range(0, num_q, 32):
        e = min(num_q, s + 32)
        qb = q[s:e]
        wb = w[s:e]
        sc = dsa_index_score(qb, wb, kk, q_batch=32)  # [B, n_kk]
        # Top tail_k indices per query
        if tail_k < n_kk:
            top_idx = np.argpartition(-sc, tail_k - 1, axis=1)[:, :tail_k]
        else:
            top_idx = np.broadcast_to(np.arange(n_kk)[None, :], (e - s, n_kk))
        sub_idx = top_idx[:, ::stride]  # [B, T]
        # Top 2% tail std for scale-invariant normalization
        if sd_k < n_kk:
            sd_vals = np.partition(sc, n_kk - sd_k, axis=1)[:, -sd_k:]
        else:
            sd_vals = sc
        sd = np.std(sd_vals, axis=1) + 1e-6  # [B]

        # Active head indicator: (q_j . kk[sub_idx]) > 0
        # kk_sub: [B, T, d]
        kk_sub = kk[sub_idx]  # [B, T, d]
        # dots: [B, H, T]
        dots = np.einsum("bhd,btd->bht", qb, kk_sub)
        act = (dots > 0.0).astype(np.float32)
        # Effective active direction g = sum_h act[b,h,t] * w[b,h] * q[b,h,d]
        g_eff = np.einsum("bht,bh,bhd->btd", act, wb, qb)
        g_norm = (g_eff / sd[:, None, None]).reshape(-1, d).astype(np.float64)
        g_cov += g_norm.T @ g_norm
        g_count += len(g_norm)

    if g_count > 0 and float(np.trace(g_cov)) > 1e-12:
        return g_cov / float(g_count)

    # Fallback when all scores sit on 0-plateau: standard weighted query covariance
    q64 = q.astype(np.float64)
    w2 = (w.astype(np.float64)) ** 2
    return np.einsum("qhd,qh,qhe->de", q64, w2, q64) / max(1, num_q)


def softmax_and_log_softmax(x: np.ndarray, axis: int = -1) -> Tuple[np.ndarray, np.ndarray]:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    exp_s = np.exp(shifted)
    lse = np.log(np.sum(exp_s, axis=axis, keepdims=True))
    log_p = shifted - lse
    p = np.exp(log_p)
    return p, log_p


# -----------------------------------------------------------------------------
# Gate 1: DSA 0-Plateau
# -----------------------------------------------------------------------------
def eval_gate1_zero_plateau(
    summary: Dict[str, Any], layers_bin: Dict[int, Dict[str, Any]]
) -> Dict[str, Any]:
    per_layer = []
    max_frac = 0.0
    any_data = False
    dsa_layers = summary.get("dsa", {}).get("layers", [])

    for entry in dsa_layers:
        l_ord = int(entry["layer_ord"])
        zp = entry.get("zero_plateau", {})
        total_q = int(zp.get("total_queries", 0))
        source = "summary_stream"

        if total_q > 0:
            any_data = True
            zp_cnt = int(zp["zero_plateau_count"])
            zp_frac = float(zp["zero_plateau_fraction"])
            rec = {
                "layer_ord": l_ord,
                "block_idx": int(entry.get("block_idx", l_ord)),
                "source": source,
                "total_queries": total_q,
                "zero_plateau_count": zp_cnt,
                "zero_plateau_fraction": zp_frac,
                "min": zp.get("min"),
                "p5": zp.get("p5"),
                "median": zp.get("median"),
                "p95": zp.get("p95"),
                "max": zp.get("max"),
            }
        elif l_ord in layers_bin and len(layers_bin[l_ord]["idx_q"]) > 0 and len(layers_bin[l_ord]["idx_k"]) > 0:
            # Fallback: compute directly from dumped idx_q, idx_w, idx_k.
            #
            # Opus Window #1 P2 (C6): the dump stores only a SUBSAMPLE of the
            # context KV tokens (stored_kv_tokens of total_ctx_tokens_seen).
            # The gate metric is t_topk = the topk-th largest index score over
            # the FULL context; inside an r-rate uniform subsample the matching
            # order statistic is the round(topk * r)-th largest (the top-k of
            # the full set contributes ~k*r members to the subsample). Ranking
            # plain k=topk inside the subsample would estimate the (topk/r)-th
            # full-context score instead — the wrong order statistic whenever
            # r < 1 (e.g. r = 2048/512K = 1/256 would rank k=2048 of 2048
            # stored rows, i.e. the per-query MINIMUM score).
            any_data = True
            lb = layers_bin[l_ord]
            hdr = lb["header"]
            topk = int(hdr.get("topk", 0))
            total_ctx = int(hdr.get("total_ctx_tokens_seen", 0))
            stored_kv = int(hdr.get("stored_kv_tokens", 0))
            if total_ctx > 0 and stored_kv > 0:
                kv_ratio = min(max(stored_kv / total_ctx, 0.0), 1.0)
            else:
                kv_ratio = 1.0  # no subsampling metadata -> assume full store
            n_stored = len(lb["idx_k"])
            k_eff = int(round(topk * kv_ratio)) if topk > 0 else n_stored
            k_eff = max(1, min(k_eff, n_stored))
            sc = dsa_index_score(lb["idx_q"], lb["idx_w"], lb["idx_k"])
            kth = np.partition(sc, sc.shape[1] - k_eff, axis=1)[:, -k_eff]
            zp_cnt = int(np.sum(kth <= 0.0))
            zp_frac = float(zp_cnt / max(1, len(kth)))
            rec = {
                "layer_ord": l_ord,
                "block_idx": int(entry.get("block_idx", l_ord)),
                "source": "recomputed_from_binary",
                "kv_sampling_ratio": kv_ratio,
                "requested_topk": topk,
                "effective_k": k_eff,
                "total_queries": int(len(kth)),
                "zero_plateau_count": zp_cnt,
                "zero_plateau_fraction": zp_frac,
                "min": float(np.min(kth)),
                "p5": float(np.quantile(kth, 0.05)),
                "median": float(np.quantile(kth, 0.50)),
                "p95": float(np.quantile(kth, 0.95)),
                "max": float(np.max(kth)),
            }
        else:
            rec = {
                "layer_ord": l_ord,
                "block_idx": int(entry.get("block_idx", l_ord)),
                "source": "empty",
                "total_queries": 0,
                "zero_plateau_count": 0,
                "zero_plateau_fraction": 0.0,
                "min": None,
                "p5": None,
                "median": None,
                "p95": None,
                "max": None,
            }

        max_frac = max(max_frac, float(rec["zero_plateau_fraction"]))
        per_layer.append(rec)

    if not any_data:
        verdict = "NO_DATA"
    elif max_frac > 0.25:
        verdict = "WARN_HEAVY_ZERO_PLATEAU"
    elif max_frac > 0.01:
        verdict = "PASS_TIE_AWARE_REQUIRED"
    else:
        verdict = "PASS_CLEAN"

    return {
        "gate": "Gate 1: DSA 0-Plateau (t_2048 <= 0)",
        "verdict": verdict,
        "max_zero_plateau_fraction": max_frac,
        "layers_with_plateau_gt_5pct": [
            r["layer_ord"] for r in per_layer if r["zero_plateau_fraction"] > 0.05
        ],
        "layers": per_layer,
    }


# -----------------------------------------------------------------------------
# Gate 2: Hybrid QKLT-K32 + WHT-V2 vs WHT K4V2 (head_dim=256)
# -----------------------------------------------------------------------------
def eval_gate2_kv_hybrid(
    layers_bin: Dict[int, Dict[str, Any]], n_chunks: int = 6, rho: float = 0.02
) -> Dict[str, Any]:
    h128 = wht_matrix(128, seed=5)
    per_layer = []
    go_k32_count = 0
    fallback_k64_count = 0
    nogo_count = 0

    for l_ord in sorted(layers_bin.keys()):
        lb = layers_bin[l_ord]
        hdr = lb["header"]
        k_all = lb["k"]
        v_all = lb["v"]
        pos = lb["positions"]
        q_all = lb["attn_q"]  # [Q, n_heads, head_dim]
        head_dim = int(hdr["head_dim"])
        topk = int(hdr["topk"])

        if len(k_all) < 32 or len(q_all) < 2:
            per_layer.append({"layer_ord": l_ord, "status": "NO_DATA"})
            continue

        # Remove sink token (pos == 0) fairly for BOTH methods (matches 25_kv_k2v2.py)
        keep_mask = pos != 0
        if int(np.sum(keep_mask)) >= 32:
            k_mat = k_all[keep_mask]
            v_mat = v_all[keep_mask]
        else:
            k_mat = k_all
            v_mat = v_all

        n_tok = len(k_mat)
        k_eval = min(topk, n_tok)
        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))

        # Cal/eval split on queries
        num_q = len(q_all)
        if num_q >= 4:
            q_cal = q_all[0::2].reshape(-1, head_dim)
            q_eval = q_all[1::2].reshape(-1, head_dim)
        else:
            q_cal = q_all.reshape(-1, head_dim)
            q_eval = q_all.reshape(-1, head_dim)

        # Cap evaluation query-head vectors to keep runtime snappy while still broad
        max_qh = 512
        if len(q_eval) > max_qh:
            stride = max(1, len(q_eval) // max_qh)
            q_eval = q_eval[::stride][:max_qh]

        sq_metric = (q_cal.astype(np.float64).T @ q_cal.astype(np.float64)) / max(1, len(q_cal))

        # Reconstruct codecs
        v_wht2 = wht_group_quant(v_mat, bits=2, zp=True, h_mat=h128)
        k_wht4 = wht_group_quant(k_mat, bits=4, zp=False, h_mat=h128)
        k_qklt32, tau32, rms32, _ = chunk_local_qklt_encode(
            k_mat, sq_metric, byte_budget=32, n_chunks=n_chunks, rho=rho, max_bits=8, outlier_frac=0.02
        )
        k_qklt64, tau64, rms64, _ = chunk_local_qklt_encode(
            k_mat, sq_metric, byte_budget=64, n_chunks=n_chunks, rho=rho, max_bits=8, outlier_frac=0.02
        )

        # Precompute exact top-k indices & exact outputs directly in head_dim=256
        def score_codec(k_hat: np.ndarray, v_hat: np.ndarray) -> Dict[str, float]:
            kls: List[float] = []
            rel_errs: List[float] = []
            rmses: List[float] = []
            # Batch over q_eval
            batch = 32
            kt = k_mat.T
            for s in range(0, len(q_eval), batch):
                qb = q_eval[s : s + batch]  # [B, d]
                logits_exact = (qb @ kt) * inv_sqrt_d  # [B, N]
                if k_eval < n_tok:
                    top_idx = np.argpartition(-logits_exact, k_eval - 1, axis=1)[:, :k_eval]
                else:
                    top_idx = np.broadcast_to(np.arange(n_tok)[None, :], (len(qb), n_tok))
                for bi in range(len(qb)):
                    ti = top_idx[bi]
                    a = logits_exact[bi, ti].astype(np.float64)
                    b = ((k_hat[ti] @ qb[bi]) * inv_sqrt_d).astype(np.float64)
                    p, log_p = softmax_and_log_softmax(a, axis=0)
                    r, log_r = softmax_and_log_softmax(b, axis=0)
                    kl = float(np.sum(p * (log_p - log_r)))
                    diff = a - b
                    logit_rmse = float(np.std(diff - np.mean(diff)))

                    o_exact = p.astype(np.float32) @ v_mat[ti]
                    o_hat = r.astype(np.float32) @ v_hat[ti]
                    denom = float(np.linalg.norm(o_exact)) + 1e-12
                    rel_l2 = float(np.linalg.norm(o_exact - o_hat) / denom)
                    kls.append(max(0.0, kl))
                    rel_errs.append(rel_l2)
                    rmses.append(logit_rmse)

            return {
                "kl_mean": float(np.mean(kls)),
                "kl_p95": float(np.quantile(kls, 0.95)),
                "out_rel_l2_mean": float(np.mean(rel_errs)),
                "out_rel_l2_p95": float(np.quantile(rel_errs, 0.95)),
                "logit_rmse_mean": float(np.mean(rmses)),
            }

        m_wht = score_codec(k_wht4, v_wht2)
        m_k32 = score_codec(k_qklt32, v_wht2)
        m_k64 = score_codec(k_qklt64, v_wht2)

        if m_k32["out_rel_l2_mean"] <= m_wht["out_rel_l2_mean"] * 1.005:
            status = "GO_K32_V2"
            go_k32_count += 1
        elif m_k64["out_rel_l2_mean"] <= m_wht["out_rel_l2_mean"] * 1.005:
            status = "FALLBACK_K64_V2"
            fallback_k64_count += 1
        else:
            status = "NO_GO_KEEP_K4V2"
            nogo_count += 1

        per_layer.append(
            {
                "layer_ord": l_ord,
                "block_idx": int(hdr["block_idx"]),
                "n_kv_evaluated": n_tok,
                "n_eval_qh": len(q_eval),
                "status": status,
                "wht_k4v2_240B": m_wht,
                "hybrid_qklt_k32_wht_v2_138B": {**m_k32, "tau": tau32, "rms_err": rms32},
                "hybrid_qklt_k64_wht_v2_170B": {**m_k64, "tau": tau64, "rms_err": rms64},
            }
        )

    evaluated = go_k32_count + fallback_k64_count + nogo_count
    if evaluated == 0:
        verdict = "NO_DATA"
    elif nogo_count == 0 and fallback_k64_count == 0:
        verdict = "GO_ALL_LAYERS_K32_V2"
    elif nogo_count == 0:
        verdict = "GO_MIXED_K32_K64_V2"
    else:
        verdict = "NO_GO_SOME_LAYERS_WORSE_THAN_K4V2"

    return {
        "gate": "Gate 2: Hybrid QKLT-K32 (+2% Outlier) + WHT-V2 vs WHT K4V2 (d=256)",
        "verdict": verdict,
        "layers_go_k32": go_k32_count,
        "layers_fallback_k64": fallback_k64_count,
        "layers_nogo": nogo_count,
        "layers": per_layer,
    }


# -----------------------------------------------------------------------------
# Gate 3: R-QKLT L1 Sketch Recall at 8M-Ratio + Worst-Query Residual Diagnostic
# -----------------------------------------------------------------------------
def eval_gate3_rqklt_sketch(
    layers_bin: Dict[int, Dict[str, Any]],
    n_chunks: int = 6,
    rho: float = 0.02,
    byte_budgets: Tuple[int, ...] = (6, 8, 12, 14),
    overfetches: Tuple[int, ...] = (16, 32),
) -> Dict[str, Any]:
    per_layer = []
    alloc_x16: Dict[int, int] = {}
    alloc_x32: Dict[int, int] = {}

    for l_ord in sorted(layers_bin.keys()):
        lb = layers_bin[l_ord]
        hdr = lb["header"]
        idx_k = lb["idx_k"]
        idx_q = lb["idx_q"]
        idx_w = lb["idx_w"]
        topk = int(hdr["topk"])
        n_tok = len(idx_k)
        num_q = len(idx_q)

        if n_tok < 64 or num_q < 2:
            per_layer.append({"layer_ord": l_ord, "status": "NO_DATA"})
            continue

        # 8M-ratio effective K: same selection ratio topk / 8M (128 at 512K, 16 at 64K)
        # Safely bounded so 32 * k_8m <= n_tok even on small synthetic dumps.
        raw_k8m = int(round(n_tok * (float(topk) / float(TARGET_CTX_8M))))
        max_k_for_x32 = max(1, n_tok // max(overfetches))
        k_8m = max(1, min(max_k_for_x32, max(raw_k8m, 4 if n_tok >= 256 else 1)))
        eff_ratio = float(k_8m) / float(n_tok)

        if num_q >= 4:
            q_cal, w_cal = idx_q[0::2], idx_w[0::2]
            q_eval, w_eval = idx_q[1::2], idx_w[1::2]
        else:
            q_cal, w_cal = idx_q, idx_w
            q_eval, w_eval = idx_q, idx_w

        # Rank-invariant active-head query metric (Opus Paket #3 21_qklt_rank.py)
        g_rqklt = r_qklt_query_metric(q_cal, w_cal, idx_k)

        # Exact reference scores & k_8m threshold per eval query
        s_exact = dsa_index_score(q_eval, w_eval, idx_k)  # [Q_eval, N]
        t_k = np.partition(s_exact, n_tok - k_8m, axis=1)[:, -k_8m]  # [Q_eval]

        grid: Dict[str, Any] = {}
        worst_diag: Optional[Dict[str, Any]] = None

        for b_tok in byte_budgets:
            kh, max_tau, mean_rms, bases = chunk_local_qklt_encode(
                idx_k,
                g_rqklt,
                byte_budget=b_tok,
                n_chunks=n_chunks,
                rho=rho,
                max_bits=8,
                outlier_frac=0.001,
            )
            s_approx = dsa_index_score(q_eval, w_eval, kh)  # [Q_eval, N]

            b_res: Dict[str, Any] = {
                "tau": max_tau,
                "rms_err": mean_rms,
                "tau_over_rms": float(max_tau / max(mean_rms, 1e-12)),
            }

            for ov in overfetches:
                cand_k = min(n_tok, ov * k_8m)
                if cand_k < n_tok:
                    cand_idx = np.argpartition(-s_approx, cand_k - 1, axis=1)[:, :cand_k]
                else:
                    cand_idx = np.broadcast_to(np.arange(n_tok)[None, :], (len(q_eval), n_tok))
                gathered = np.take_along_axis(s_exact, cand_idx, axis=1)
                hits = np.sum(gathered >= t_k[:, None], axis=1)
                rec = np.minimum(hits.astype(np.float64) / float(k_8m), 1.0)
                b_res[f"x{ov}"] = {
                    "mean": float(np.mean(rec)),
                    "p5": float(np.quantile(rec, 0.05)),
                    "p1": float(np.quantile(rec, 0.01)),
                    "worst": float(np.min(rec)),
                }

                # Worst-query residual-norm & certified error-bound diagnostic at B=8, x16
                if b_tok == 8 and ov == 16:
                    w_qi = int(np.argmin(rec))
                    # Certified bound: |s - s_hat| <= (sum_j |w_j| ||A^-1 q_j||_2) * tau
                    # Use first chunk's A^-1 (all chunks share the same G_rqklt => identical A^-1!)
                    ai_mat = bases[0]["Ai"]  # [d, d]
                    # Compute metric-inverse weighted norm for all eval queries
                    q_ai = np.einsum("qhd,de->qhe", q_eval, ai_mat)
                    q_ai_norms = np.linalg.norm(q_ai, axis=-1)  # [Q_eval, H_idx]
                    q_bound_coeff = np.sum(np.abs(w_eval) * q_ai_norms, axis=-1)  # [Q_eval]

                    # Tail score std of worst query (top 2% keys)
                    sd_k = max(8, min(n_tok, int(0.02 * n_tok)))
                    tail_vals = np.partition(s_exact[w_qi], n_tok - sd_k)[-sd_k:]
                    tail_std = float(np.std(tail_vals))
                    med_coeff = float(np.median(q_bound_coeff))
                    w_coeff = float(q_bound_coeff[w_qi])
                    cert_err = w_coeff * max_tau

                    worst_diag = {
                        "evaluated_at": "8B_x16",
                        "worst_query_eval_idx": w_qi,
                        "worst_recall": float(rec[w_qi]),
                        "on_zero_plateau": bool(t_k[w_qi] <= 0.0),
                        "kth_score_t_k": float(t_k[w_qi]),
                        "tau": max_tau,
                        "rms_err": mean_rms,
                        "tau_over_rms": float(max_tau / max(mean_rms, 1e-12)),
                        "worst_q_metric_inv_norm": w_coeff,
                        "median_q_metric_inv_norm": med_coeff,
                        "metric_inv_norm_ratio_vs_median": float(w_coeff / max(med_coeff, 1e-12)),
                        "certified_max_score_err": cert_err,
                        "worst_q_tail_std": tail_std,
                        "certified_err_over_tail_std": float(cert_err / max(tail_std, 1e-12)),
                    }

            grid[f"{b_tok}B"] = b_res

        # Pick smallest B meeting Go criteria (mean >= 0.99 and P5 >= 0.95)
        pick16 = next(
            (b for b in byte_budgets if grid[f"{b}B"]["x16"]["mean"] >= 0.99 and grid[f"{b}B"]["x16"]["p5"] >= 0.95),
            16,
        )
        pick32 = next(
            (b for b in byte_budgets if grid[f"{b}B"]["x32"]["mean"] >= 0.99 and grid[f"{b}B"]["x32"]["p5"] >= 0.95),
            16,
        )
        alloc_x16[l_ord] = pick16
        alloc_x32[l_ord] = pick32

        per_layer.append(
            {
                "layer_ord": l_ord,
                "block_idx": int(hdr["block_idx"]),
                "n_keys": n_tok,
                "n_eval_queries": len(q_eval),
                "k_8m": k_8m,
                "selection_ratio": eff_ratio,
                "min_bytes_x16_go": pick16,
                "min_bytes_x32_go": pick32,
                "recall_grid": grid,
                "worst_query_diagnostic": worst_diag,
            }
        )

    # Project 8M VRAM footprint (codes + 0.1% outlier table + 32 chunk bases)
    def vram_8m_mib(alloc_map: Dict[int, int]) -> float:
        if not alloc_map:
            return 0.0
        n_layers = len(alloc_map)
        avg_b = float(np.mean(list(alloc_map.values())))
        codes_mib = TARGET_CTX_8M * n_layers * avg_b / (1024.0 * 1024.0)
        outlier_mib = TARGET_CTX_8M * 0.001 * 260.0 * n_layers / (1024.0 * 1024.0)
        bases_mib = 32.0 * n_layers * 128.0 * 128.0 * 2.0 * 2.0 / (1024.0 * 1024.0)
        return codes_mib + outlier_mib + bases_mib

    vram_x16 = vram_8m_mib(alloc_x16)
    vram_x32 = vram_8m_mib(alloc_x32)
    if not alloc_x16:
        verdict = "NO_DATA"
    elif all(b <= 14 for b in alloc_x16.values()) and vram_x16 <= 600.0:
        verdict = "GO_X16_UNDER_600MIB"
    elif all(b <= 14 for b in alloc_x32.values()) and vram_x32 <= 600.0:
        verdict = "GO_X32_UNDER_600MIB"
    else:
        verdict = "WARN_NEEDS_HIGHER_BUDGET_OR_4M_TARGET"

    return {
        "gate": "Gate 3: R-QKLT L1 Sketch Recall (8M-Ratio)",
        "verdict": verdict,
        "recommended_bytes_per_layer_x16": {str(k): v for k, v in alloc_x16.items()},
        "recommended_bytes_per_layer_x32": {str(k): v for k, v in alloc_x32.items()},
        "mean_bytes_x16": float(np.mean(list(alloc_x16.values()))) if alloc_x16 else None,
        "mean_bytes_x32": float(np.mean(list(alloc_x32.values()))) if alloc_x32 else None,
        "projected_vram_8m_mib_x16": vram_x16,
        "projected_vram_8m_mib_x32": vram_x32,
        "layers": per_layer,
    }


# -----------------------------------------------------------------------------
# Gate 4: Per-Head alpha_h(8M) Calibration (8 x 16 = 128 DSA Heads)
# -----------------------------------------------------------------------------
def eval_gate4_per_head_alpha(
    layers_bin: Dict[int, Dict[str, Any]],
    num_dsa_layers: int,
    n_heads: int,
    extrap_ratio: float = 8.0,
    sharp_p_thresh: float = 0.20,
    sharp_frac_thresh: float = 0.05,
    alpha_clamp_max: float = 2.50,
) -> Dict[str, Any]:
    ln_r = math.log(extrap_ratio)
    flat_alphas: List[float] = []
    per_layer = []
    total_sharp_heads = 0

    for l_ord in range(num_dsa_layers):
        lb = layers_bin.get(l_ord)
        if lb is None or len(lb["k"]) < 4 or len(lb["attn_q"]) == 0:
            layer_alphas = [1.0] * n_heads
            flat_alphas.extend(layer_alphas)
            per_layer.append(
                {
                    "layer_ord": l_ord,
                    "status": "NO_DATA",
                    "alphas_8m": layer_alphas,
                    "heads": [],
                }
            )
            continue

        k_mat = lb["k"]  # [N, head_dim]
        attn_q = lb["attn_q"]  # [Q, n_heads, head_dim]
        head_dim = int(lb["header"]["head_dim"])
        topk = int(lb["header"]["topk"])
        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
        num_q = attn_q.shape[0]
        num_k = k_mat.shape[0]
        kt = k_mat.T

        head_records = []
        layer_alphas = []
        for h in range(n_heads):
            # Logits S: [Q, N]
            s_mat = (attn_q[:, h, :] @ kt).astype(np.float64) * inv_sqrt_d
            p_mat, _ = softmax_and_log_softmax(s_mat, axis=-1)
            p_max = np.max(p_mat, axis=-1)  # [Q]
            i_star = np.argmax(s_mat, axis=-1)  # [Q]
            s_star = s_mat[np.arange(num_q), i_star]  # [Q]

            # Background scores excluding i_star (exact match to 41_length_extrap.py)
            bg = s_mat.copy()
            bg[np.arange(num_q), i_star] = -1e9
            p_bg, _ = softmax_and_log_softmax(bg, axis=-1)
            # Zero out masked column explicitly so 0 * (-1e9) never introduces NaN/bias
            p_bg[np.arange(num_q), i_star] = 0.0
            s_bar = np.sum(p_bg * np.where(np.isfinite(s_mat), s_mat, 0.0), axis=-1)

            gaps = s_star - s_bar
            sharp_mask = p_max > sharp_p_thresh
            sharp_frac = float(np.mean(sharp_mask))

            # Tail scale beta_h (exponential tail fit on background top-K/2, 41_length_extrap.py)
            k_tail = max(4, min(num_k - 1, topk // 2))
            tv = np.sort(np.partition(bg, num_k - k_tail, axis=1)[:, -k_tail:], axis=1)[:, ::-1]
            j_idx = np.arange(k_tail, dtype=np.float64) + 0.5
            c0 = float(np.mean(np.log(float(k_tail) / j_idx)))
            beta_q = np.mean(tv - tv[:, -1:], axis=1) / max(c0, 1e-6)
            beta_h = float(np.median(beta_q))

            if sharp_frac > sharp_frac_thresh:
                med_gap = float(np.median(gaps[sharp_mask]))
                raw_alpha = 1.0 + ln_r / max(med_gap, 1e-6)
                clamped_alpha = float(min(max(raw_alpha, 1.0), alpha_clamp_max))
                alpha_dsa = float(min(max(1.0 + beta_h * (raw_alpha - 1.0), 1.0), alpha_clamp_max))
                total_sharp_heads += 1
            else:
                med_gap = float(np.median(gaps))
                raw_alpha = 1.0
                clamped_alpha = 1.0
                alpha_dsa = 1.0

            layer_alphas.append(clamped_alpha)
            flat_alphas.append(clamped_alpha)
            head_records.append(
                {
                    "head": h,
                    "sharp_fraction": sharp_frac,
                    "median_gap_s_star_minus_s_bar": med_gap,
                    "tail_beta_h": beta_h,
                    "alpha_8m_raw": raw_alpha,
                    "alpha_8m": clamped_alpha,
                    "alpha_8m_dsa_beta": alpha_dsa,
                }
            )

        per_layer.append(
            {
                "layer_ord": l_ord,
                "block_idx": int(lb["header"]["block_idx"]),
                "status": "OK",
                "sharp_heads_count": sum(1 for r in head_records if r["alpha_8m"] > 1.0),
                "alphas_8m": layer_alphas,
                "heads": head_records,
            }
        )

    env_csv = ",".join(f"{a:.4f}" for a in flat_alphas)
    env_string = f"NEFON_DSA_PER_HEAD_ALPHA={env_csv}"
    verdict = "READY_FOR_1M_2M_NIAH_GATE" if total_sharp_heads > 0 else "ALL_DIFFUSE_ALPHA_1"

    return {
        "gate": "Gate 4: Per-Head alpha_h(8M) Calibration (128 DSA Heads)",
        "verdict": verdict,
        "extrapolation_ratio": extrap_ratio,
        "ln_ratio": ln_r,
        "total_heads": len(flat_alphas),
        "sharp_heads_calibrated": total_sharp_heads,
        "alpha_min": float(min(flat_alphas)) if flat_alphas else 1.0,
        "alpha_median": float(np.median(flat_alphas)) if flat_alphas else 1.0,
        "alpha_max": float(max(flat_alphas)) if flat_alphas else 1.0,
        "env_var_value": env_csv,
        "env_var_assignment": env_string,
        "layers": per_layer,
    }


# -----------------------------------------------------------------------------
# Gate 5: GDP-H3 768-Head beta_bar Check (Opus Paket #3 §5.3)
# -----------------------------------------------------------------------------
def eval_gate5_gdp_beta(summary: Dict[str, Any], beta_threshold: float = 1e-4) -> Dict[str, Any]:
    gdp = summary.get("gdp_h3", {})
    heads = gdp.get("heads", [])
    observed_means: List[float] = []
    flagged = []

    for h in heads:
        cnt = int(h.get("count", 0))
        mean = h.get("mean")
        if cnt <= 0 or mean is None:
            continue
        m_val = float(mean)
        observed_means.append(m_val)
        if m_val < beta_threshold:
            hl = 29.57 / max(m_val, 1e-12)
            flagged.append(
                {
                    "gdp_ord": int(h["gdp_ord"]),
                    "head": int(h["head"]),
                    "count": cnt,
                    "beta_mean": m_val,
                    "beta_min": h.get("min"),
                    "beta_max": h.get("max"),
                    "estimated_halflife_tokens": hl,
                }
            )

    total_heads = int(gdp.get("total_heads", len(heads)))
    observed = len(observed_means)
    if observed == 0:
        verdict = "NO_DATA"
    elif len(flagged) == 0:
        verdict = "PASS_BETA_CDER_STAYS_KILLED_AT_8M"
    else:
        verdict = "FLAG_SLOW_HEADS_DETECTED_CHECK_SELECTIVE_BETA_CDER"

    return {
        "gate": "Gate 5: GDP-H3 768-Head beta_bar Check (< 1e-4)",
        "verdict": verdict,
        # Opus Window #1 P2 (C6): explicit machine-readable data status so
        # consumers can never mistake "0 heads below 1e-4" for a PASS when no
        # GDP beta data was recorded at all.
        "data_status": "NO_DATA" if observed == 0 else "OK",
        "total_heads": total_heads,
        "observed_heads": observed,
        "threshold": beta_threshold,
        "flagged_count": len(flagged),
        "beta_mean_min": float(np.min(observed_means)) if observed else None,
        "beta_mean_p5": float(np.quantile(observed_means, 0.05)) if observed else None,
        "beta_mean_median": float(np.median(observed_means)) if observed else None,
        "beta_mean_max": float(np.max(observed_means)) if observed else None,
        "max_estimated_halflife_tokens": (
            29.57 / max(float(np.min(observed_means)), 1e-12) if observed else None
        ),
        "flagged_heads": flagged,
    }


# -----------------------------------------------------------------------------
# Gate 6: MoE U(M) & m_e Occupancy Histogram (28 layers x 352 experts, K_e=10)
# -----------------------------------------------------------------------------
def eval_gate6_moe_routing(summary: Dict[str, Any]) -> Dict[str, Any]:
    moe = summary.get("moe", {})
    agg = moe.get("aggregate", {})
    windows = agg.get("windows", {})
    window_sizes = moe.get("window_sizes", [1, 2, 4, 7, 8, 16, 32, 64])
    bucket_labels = moe.get("occupancy_bucket_labels", ["1", "2", "3", "4..7", "8..15", "16+"])

    curve = []
    headline_m = None
    for m_val in window_sizes:
        w = windows.get(str(m_val), {})
        w_cnt = int(w.get("window_count", 0))
        hist = [int(x) for x in w.get("me_histogram", [0] * 6)]
        tot = sum(hist)
        pcts = [float(x / tot) if tot > 0 else 0.0 for x in hist]
        le3 = float(sum(hist[:3]) / tot) if tot > 0 else 0.0
        ge8 = float(sum(hist[4:]) / tot) if tot > 0 else 0.0
        row = {
            "M": int(m_val),
            "window_count": w_cnt,
            "u_mean": w.get("u_mean"),
            "u_min": w.get("u_min"),
            "u_max": w.get("u_max"),
            "u_std": w.get("u_std"),
            "opus_zipf_ref_u": OPUS_ZIPF_U_REF.get(int(m_val)),
            "me_histogram_counts": hist,
            "me_histogram_fractions": dict(zip(bucket_labels, pcts)),
            "cold_me_le3_fraction": le3,
            "hot_me_ge8_fraction": ge8,
        }
        curve.append(row)
        if w_cnt > 0:
            headline_m = int(m_val)

    # Prefer M=32 as headline verify batch size when populated, else largest available M
    m32_row = next((r for r in curve if r["M"] == 32 and r["window_count"] > 0), None)
    headline_row = m32_row or next((r for r in reversed(curve) if r["window_count"] > 0), None)

    layers = moe.get("layers", [])
    dead_counts = [int(l.get("dead_experts", 0)) for l in layers if int(l.get("tokens_seen", 0)) > 0]

    if headline_row is None:
        verdict = "NO_DATA"
    elif headline_row["cold_me_le3_fraction"] >= 0.50:
        verdict = "CONFIRMED_COLD_TRELLIS_DOMINANT"
    else:
        verdict = "HOT_BATCHING_FAVORABLE"

    return {
        "gate": "Gate 6: MoE U(M) & m_e Occupancy Histogram (28x352, K_e=10)",
        "verdict": verdict,
        "num_layers": int(moe.get("num_layers", 28)),
        "num_experts": int(moe.get("num_experts", 352)),
        "moe_topk": int(moe.get("moe_topk", 10)),
        "observed_layers": len(dead_counts),
        "dead_experts_mean_per_layer": float(np.mean(dead_counts)) if dead_counts else None,
        "headline_M": headline_row["M"] if headline_row else None,
        "headline_u_mean": headline_row["u_mean"] if headline_row else None,
        "headline_cold_me_le3_fraction": (
            headline_row["cold_me_le3_fraction"] if headline_row else None
        ),
        "headline_hot_me_ge8_fraction": (
            headline_row["hot_me_ge8_fraction"] if headline_row else None
        ),
        "curve": curve,
    }


# -----------------------------------------------------------------------------
# Markdown Report Formatter
# -----------------------------------------------------------------------------
def _fmt(val: Optional[float], spec: str = ".4f") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return format(val, spec)


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    geom = report["geometry"]
    lines.append("# Core v6 512K Activation Dump — 6-Gate Go/No-Go Report")
    lines.append("")
    lines.append(
        f"**Dump:** `{report['dump_dir']}` · **Format:** `{report['format']}` (`{report['dtype']}`) · "
        f"**Geometry:** `{geom['num_dsa_layers']}×DSA(H={geom['n_heads']}, KV={geom['n_kv_heads']}, "
        f"D={geom['head_dim']}, idx={geom['idx_heads']}×{geom['idx_dim']}, topK={geom['topk']})`, "
        f"`{geom['num_gdp_layers']}×GDP-H{geom.get('gdp_householder', 3)}(H={geom['gdp_heads']})`, "
        f"`{geom['num_moe_layers']}×MoE(E={geom['num_experts']}, K_e={geom['moe_topk']})`"
    )
    lines.append("")
    lines.append("## Executive Verdict Summary")
    lines.append("")
    lines.append("| Gate | Verdict | Key Metric |")
    lines.append("|---|---|---|")
    g1, g2, g3, g4, g5, g6 = (
        report["gate1_zero_plateau"],
        report["gate2_kv_hybrid"],
        report["gate3_rqklt_sketch"],
        report["gate4_per_head_alpha"],
        report["gate5_gdp_beta"],
        report["gate6_moe_routing"],
    )
    lines.append(
        f"| **Gate 1** (`0-Plateau`) | `{g1['verdict']}` | max `t_2048<=0` = {_fmt(g1['max_zero_plateau_fraction'], '.2%')} |"
    )
    lines.append(
        f"| **Gate 2** (`K32+V2 vs K4V2`) | `{g2['verdict']}` | GO K32: `{g2['layers_go_k32']}`, K64 fallback: `{g2['layers_fallback_k64']}`, No-Go: `{g2['layers_nogo']}` |"
    )
    lines.append(
        f"| **Gate 3** (`R-QKLT L1 Sketch`) | `{g3['verdict']}` | 8M VRAM: {_fmt(g3['projected_vram_8m_mib_x16'], '.1f')} MiB (x16) / {_fmt(g3['projected_vram_8m_mib_x32'], '.1f')} MiB (x32) |"
    )
    lines.append(
        f"| **Gate 4** (`Per-Head α_h`) | `{g4['verdict']}` | sharp heads: `{g4['sharp_heads_calibrated']}/{g4['total_heads']}`, α ∈ [{_fmt(g4['alpha_min'], '.3f')}, {_fmt(g4['alpha_max'], '.3f')}] |"
    )
    g5_metric = (
        f"NO_DATA (`0/{g5['total_heads']}` heads observed)"
        if g5["observed_heads"] == 0
        else f"flagged `<1e-4`: `{g5['flagged_count']}/{g5['observed_heads']}`, min β̄ = {_fmt(g5['beta_mean_min'], '.3e')}"
    )
    lines.append(
        f"| **Gate 5** (`GDP-H3 β̄`) | `{g5['verdict']}` | {g5_metric} |"
    )
    lines.append(
        f"| **Gate 6** (`MoE U(M) & m_e`) | `{g6['verdict']}` | M={g6['headline_M']}: U={_fmt(g6['headline_u_mean'], '.1f')}, cold `m_e<=3` = {_fmt(g6['headline_cold_me_le3_fraction'], '.1%')} |"
    )
    lines.append("")

    # Gate 1
    lines.append("## Gate 1 — DSA `0-Plateau` (`t_2048 <= 0`)")
    lines.append("")
    lines.append("| DSA Layer | Block | Queries | `t_2048 <= 0` | Min | P5 | Median | P95 | Max |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in g1["layers"]:
        lines.append(
            f"| L{r['layer_ord']} | B{r['block_idx']} | {r['total_queries']} | "
            f"{_fmt(r['zero_plateau_fraction'], '.2%')} ({r['zero_plateau_count']}) | "
            f"{_fmt(r['min'], '.3f')} | {_fmt(r['p5'], '.3f')} | {_fmt(r['median'], '.3f')} | "
            f"{_fmt(r['p95'], '.3f')} | {_fmt(r['max'], '.3f')} |"
        )
    lines.append("")

    # Gate 2
    lines.append("## Gate 2 — Hybrid `QKLT-K32 (+2% Outlier) + WHT-V2` vs `WHT K4V2` (`head_dim=256`)")
    lines.append("")
    lines.append(
        "| Layer | Status | WHT K4V2 KL (P95) | K32+V2 KL (P95) | WHT K4V2 Out L2 (P95) | K32+V2 Out L2 (P95) | K64+V2 Out L2 (P95) |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for r in g2["layers"]:
        if r.get("status") == "NO_DATA":
            lines.append(f"| L{r['layer_ord']} | `NO_DATA` | - | - | - | - | - |")
            continue
        w = r["wht_k4v2_240B"]
        k32 = r["hybrid_qklt_k32_wht_v2_138B"]
        k64 = r["hybrid_qklt_k64_wht_v2_170B"]
        lines.append(
            f"| L{r['layer_ord']} (B{r['block_idx']}) | `{r['status']}` | "
            f"{_fmt(w['kl_mean'])} ({_fmt(w['kl_p95'], '.3f')}) | "
            f"{_fmt(k32['kl_mean'])} ({_fmt(k32['kl_p95'], '.3f')}) | "
            f"{_fmt(w['out_rel_l2_mean'])} ({_fmt(w['out_rel_l2_p95'], '.3f')}) | "
            f"{_fmt(k32['out_rel_l2_mean'])} ({_fmt(k32['out_rel_l2_p95'], '.3f')}) | "
            f"{_fmt(k64['out_rel_l2_mean'])} ({_fmt(k64['out_rel_l2_p95'], '.3f')}) |"
        )
    lines.append("")

    # Gate 3
    lines.append("## Gate 3 — `R-QKLT` L1 Sketch Recall (`8M`-Ratio)")
    lines.append("")
    lines.append(
        "| Layer | `K_8m` | 6B x16 (P5/P1/W) | 8B x16 (P5/P1/W) | 12B x16 (P5/P1/W) | 14B x16 (P5/P1/W) | 8B x32 Mean | Worst-Q `‖A⁻¹q‖·τ / σ_tail` |"
    )
    lines.append("|---:|---:|---|---|---|---|---:|---:|")
    for r in g3["layers"]:
        if r.get("status") == "NO_DATA":
            lines.append(f"| L{r['layer_ord']} | - | - | - | - | - | - | - |")
            continue
        gr = r["recall_grid"]
        def _cell(b_key: str) -> str:
            x = gr[b_key]["x16"]
            return f"{x['mean']:.3f} ({x['p5']:.2f}/{x['p1']:.2f}/{x['worst']:.2f})"
        wd = r.get("worst_query_diagnostic") or {}
        diag_str = (
            f"{_fmt(wd.get('certified_err_over_tail_std'), '.2f')} "
            f"(q_norm×{_fmt(wd.get('metric_inv_norm_ratio_vs_median'), '.2f')})"
        )
        lines.append(
            f"| L{r['layer_ord']} | {r['k_8m']} | {_cell('6B')} | {_cell('8B')} | "
            f"{_cell('12B')} | {_cell('14B')} | {_fmt(gr['8B']['x32']['mean'], '.4f')} | {diag_str} |"
        )
    lines.append("")

    # Gate 4
    lines.append("## Gate 4 — Per-Head `α_h(8M)` Calibration (`8 × 16 = 128` DSA Heads)")
    lines.append("")
    lines.append("| Layer | Sharp Heads | `α_h(8M)` (H0..H15) |")
    lines.append("|---:|---:|---|")
    for r in g4["layers"]:
        vals = ", ".join(f"{a:.3f}" for a in r["alphas_8m"])
        lines.append(f"| L{r['layer_ord']} | {r.get('sharp_heads_count', 0)}/16 | `{vals}` |")
    lines.append("")
    lines.append("Ready-to-paste environment variable:")
    lines.append("```bash")
    lines.append(g4["env_var_assignment"])
    lines.append("```")
    lines.append("")

    # Gate 5
    lines.append("## Gate 5 — `GDP-H3` `768`-Head `β̄` Check (`< 1e-4`)")
    lines.append("")
    if g5["observed_heads"] == 0:
        # Opus Window #1 P2 (C6): NEVER claim "0 heads below 1e-4" when no
        # GDP beta data was recorded — emit an explicit NO_DATA status.
        lines.append(
            f"- **NO_DATA**: no GDP-H3 beta heads observed in this dump "
            f"(`0/{g5['total_heads']}`). The `β̄ < 1e-4` check was **not "
            f"evaluated** — `β-CDER` status is **UNKNOWN** (not confirmed "
            f"KILLED). Re-export the dump with GDP beta recording enabled."
        )
    else:
        lines.append(
            f"- Observed heads: `{g5['observed_heads']}/{g5['total_heads']}` · "
            f"`β̄` min / P5 / median / max: `{_fmt(g5['beta_mean_min'], '.3e')}` / "
            f"`{_fmt(g5['beta_mean_p5'], '.3e')}` / `{_fmt(g5['beta_mean_median'], '.3e')}` / "
            f"`{_fmt(g5['beta_mean_max'], '.3e')}` · "
            f"max estimated overwrite half-life (`29.57/β̄`): `{_fmt(g5['max_estimated_halflife_tokens'], '.1f')}` tokens"
        )
        if g5["flagged_heads"]:
            lines.append("")
            lines.append("| GDP Layer | Head | Samples | `β̄` | Est. Half-Life (tok) |")
            lines.append("|---:|---:|---:|---:|---:|")
            for f in g5["flagged_heads"]:
                lines.append(
                    f"| G{f['gdp_ord']} | H{f['head']} | {f['count']} | "
                    f"{f['beta_mean']:.3e} | {f['estimated_halflife_tokens']:.0f} |"
                )
        else:
            lines.append("- **0 heads** below `1e-4` — `β-CDER` stays **KILLED** at 8M.")
    lines.append("")

    # Gate 6
    lines.append("## Gate 6 — `MoE` `U(M)` & `m_e` Occupancy Histogram (`28 × 352`, `K_e=10`)")
    lines.append("")
    lines.append(
        "| M | Windows | `U(M)` Mean (Min–Max) | Opus Zipf Ref | `m_e=1` | `m_e=2` | `m_e=3` | `4..7` | `8..15` | `16+` | Cold `m_e<=3` | Hot `m_e>=8` |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in g6["curve"]:
        fr = r["me_histogram_fractions"]
        mm = (
            f"{_fmt(r['u_mean'], '.2f')} ({_fmt(r['u_min'], '.0f')}–{_fmt(r['u_max'], '.0f')})"
            if r["window_count"] > 0
            else "n/a"
        )
        ref = _fmt(r["opus_zipf_ref_u"], ".0f") if r["opus_zipf_ref_u"] is not None else "-"
        lines.append(
            f"| {r['M']} | {r['window_count']} | {mm} | {ref} | "
            f"{fr['1']:.1%} | {fr['2']:.1%} | {fr['3']:.1%} | {fr['4..7']:.1%} | "
            f"{fr['8..15']:.1%} | {fr['16+']:.1%} | **{r['cold_me_le3_fraction']:.1%}** | "
            f"{r['hot_me_ge8_fraction']:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Main Entrypoint
# -----------------------------------------------------------------------------
def evaluate_dump(
    dump_dir: Path,
    n_chunks: int = 6,
    rho: float = 0.02,
    beta_thresh: float = 1e-4,
) -> Dict[str, Any]:
    summary_path = dump_dir / "audit_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}")

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    if summary.get("format") != "CV6DUMP1":
        raise ValueError(f"Unexpected summary format: {summary.get('format')!r}")

    geom = summary["geometry"]
    num_dsa = int(geom["num_dsa_layers"])
    n_heads = int(geom["n_heads"])

    layers_bin: Dict[int, Dict[str, Any]] = {}
    for l_ord in range(num_dsa):
        p = dump_dir / f"dsa_layer_{l_ord}.cv6"
        if p.is_file():
            layers_bin[l_ord] = load_cv6_layer(p)

    report: Dict[str, Any] = {
        "dump_dir": str(dump_dir),
        "format": summary["format"],
        "version": summary["version"],
        "dtype": summary["dtype"],
        "geometry": geom,
        "diagnostics": summary.get("diagnostics", {}),
        "gate1_zero_plateau": eval_gate1_zero_plateau(summary, layers_bin),
        "gate2_kv_hybrid": eval_gate2_kv_hybrid(layers_bin, n_chunks=n_chunks, rho=rho),
        "gate3_rqklt_sketch": eval_gate3_rqklt_sketch(layers_bin, n_chunks=n_chunks, rho=rho),
        "gate4_per_head_alpha": eval_gate4_per_head_alpha(
            layers_bin, num_dsa_layers=num_dsa, n_heads=n_heads
        ),
        "gate5_gdp_beta": eval_gate5_gdp_beta(summary, beta_threshold=beta_thresh),
        "gate6_moe_routing": eval_gate6_moe_routing(summary),
    }
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a Core v6 CV6DUMP1 activation dump across all 6 Go/No-Go gates."
    )
    parser.add_argument("dump_dir", type=Path, help="Directory containing audit_summary.json and dsa_layer_<L>.cv6")
    parser.add_argument("--json-out", type=Path, default=None, help="Output JSON report path")
    parser.add_argument("--md-out", type=Path, default=None, help="Output Markdown report path")
    parser.add_argument("--chunks", type=int, default=6, help="Number of contiguous chunks for chunk-local QKLT")
    parser.add_argument("--rho", type=float, default=0.02, help="Ridge regularization rho for generalized KLT")
    parser.add_argument("--beta-thresh", type=float, default=1e-4, help="GDP-H3 beta_bar alert threshold")
    parser.add_argument("--quiet", action="store_true", help="Suppress printing Markdown report to stdout")
    args = parser.parse_args(argv)

    report = evaluate_dump(
        args.dump_dir, n_chunks=args.chunks, rho=args.rho, beta_thresh=args.beta_thresh
    )
    md = render_markdown_report(report)

    json_path = args.json_out or (args.dump_dir / "core_v6_gonogo_report.json")
    md_path = args.md_out or (args.dump_dir / "core_v6_gonogo_report.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(md + "\n", encoding="utf-8")

    if not args.quiet:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
