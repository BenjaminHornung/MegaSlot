#!/usr/bin/env python3
"""
W7-18: Tiered 6/5/4 bpw lm_head Quantizer, Bit-Exact Ring Packer & Core-v6 Auditor.

Strictly 0% GPU (CPU-only numpy + safetensors/stdlib). Matches bit-for-bit:
  - nefon/include/nemochonk_lm_head_654.hpp
  - nefon/include/nemochonk_v7_rdna3_kernels.cuh
  - nefon/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu
    (launch_lm_head_tiered_654_1dispatch, including Tier-6 fixed `m36 = hi >> 4u`)

Usage:
  # Read-only audit on real Core-v6 lm_head weights (0% GPU):
  python3 scripts/quantize_lm_head_tiered_654.py --dry-run-audit \
    --input /home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw

  # Export packed tiered 6/5/4 slabs + row_sc + inv_perm + manifest JSON:
  python3 scripts/quantize_lm_head_tiered_654.py \
    --input <model_dir> --output <out_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Enforce 0% GPU visibility before importing numerical libraries.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np

# ----------------------------------------------------------------------------
# Constants Matching nemochonk_lm_head_654.hpp & nemochonk_v7_rdna3_kernels.cuh
# ----------------------------------------------------------------------------
FORMAT_MAGIC = 0x3435364D  # "M654" LE
FORMAT_VERSION = 1

WEIGHTS_PER_RING = 256
ROWS_PER_WG = 128
WORDS_PER_RING = {6: 48, 5: 40, 4: 32}

DEFAULT_G6_END_WG = 230
DEFAULT_G5_END_WG = 922
DEFAULT_PIN_SPECIAL = 1000

EXL3_MUL1_CONST = np.uint32(0x83DCD12D)
EXL3_MUL1_ACC = np.uint32(0x6400)
EXL3_MUL1_KINV_F16 = np.uint16(0x1EEE)
EXL3_MUL1_KBIAS_F16 = np.uint16(0xC931)


def build_mul1_table() -> np.ndarray:
    """Bit-exact 65,536-entry EXL3 mul1 codebook (matches decode_mul1_f32)."""
    s = np.arange(65536, dtype=np.uint32)
    x = (s * EXL3_MUL1_CONST).astype(np.uint32)
    bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
    h16 = (EXL3_MUL1_ACC + bsum).astype(np.uint16).view(np.float16)
    ki = float(EXL3_MUL1_KINV_F16.view(np.float16))
    kb = float(EXL3_MUL1_KBIAS_F16.view(np.float16))
    out = np.fma(h16.astype(np.float64), ki, kb) if hasattr(np, "fma") else (
        h16.astype(np.float64) * ki + kb
    )
    return out.astype(np.float16).astype(np.float32)


def _alignbit(hi: np.ndarray, lo: np.ndarray, amt: int) -> np.ndarray:
    s = amt & 31
    if s == 0:
        return lo
    return ((lo >> np.uint32(s)) | (hi << np.uint32(32 - s))).astype(np.uint32)


def _ubfe(val: np.ndarray, off: int, width: int) -> np.ndarray:
    mask = np.uint32(0xFFFFFFFF if width >= 32 else ((1 << width) - 1))
    return ((val >> np.uint32(off & 31)) & mask).astype(np.uint32)


def pack_ring_words(codes_256: np.ndarray, bpw: int) -> np.ndarray:
    """Bit-exact tail-biting ring packer matching launch_lm_head_tiered_654_1dispatch."""
    assert codes_256.shape == (WEIGHTS_PER_RING,)
    wpr = WORDS_PER_RING[bpw]
    ring_bits = WEIGHTS_PER_RING * bpw
    mask = (1 << bpw) - 1
    vals = codes_256.astype(np.uint32) & np.uint32(mask)
    bits = np.zeros(ring_bits, dtype=np.uint32)
    idx = np.arange(WEIGHTS_PER_RING, dtype=np.uint32) * np.uint32(bpw)
    for b in range(bpw):
        bits[(idx + np.uint32(b)) % np.uint32(ring_bits)] = (vals >> np.uint32(b)) & np.uint32(1)
    bits_32 = bits.reshape(wpr, 32)
    shifts = (np.uint32(1) << np.arange(32, dtype=np.uint32))
    return np.sum(bits_32 * shifts, axis=1, dtype=np.uint32)


def unpack_ring_words_kernel(ring: np.ndarray, bpw: int) -> np.ndarray:
    """Exact mirror of lm_head_tiered_654_1dispatch_kernel's lane 0..31 extraction."""
    wpr = WORDS_PER_RING[bpw]
    assert ring.shape == (wpr,)
    my_ring = np.empty(wpr + 1, dtype=np.uint32)
    my_ring[:wpr] = ring
    my_ring[wpr] = ring[0]

    lanes = np.arange(32, dtype=np.uint32)
    out = np.empty((32, 8), dtype=np.uint16)
    if bpw == 6:
        bit0 = lanes * np.uint32(48)
        idx0 = bit0 >> np.uint32(5)
        sh = bit0 & np.uint32(31)
        u0, u1, u2 = my_ring[idx0], my_ring[idx0 + 1], my_ring[idx0 + 2]
        # Vectorized variable shift alignbit
        lo = np.where(sh == 0, u0, (u0 >> sh) | (u1 << (np.uint32(32) - sh))).astype(np.uint32)
        hi = np.where(sh == 0, u1, (u1 >> sh) | (u2 << (np.uint32(32) - sh))).astype(np.uint32)
        m18 = _alignbit(hi, lo, 18)
        m36 = (hi >> np.uint32(4)).astype(np.uint32)  # fixed Tier-6 extraction!
        out[:, 0] = (lo & np.uint32(0xFFFF)).astype(np.uint16)
        out[:, 1] = (_ubfe(lo, 6, 16)).astype(np.uint16)
        out[:, 2] = (_ubfe(lo, 12, 16)).astype(np.uint16)
        out[:, 3] = (m18 & np.uint32(0xFFFF)).astype(np.uint16)
        out[:, 4] = (_ubfe(m18, 6, 16)).astype(np.uint16)
        out[:, 5] = (_ubfe(m18, 12, 16)).astype(np.uint16)
        out[:, 6] = (m36 & np.uint32(0xFFFF)).astype(np.uint16)
        out[:, 7] = (_ubfe(hi, 10, 16)).astype(np.uint16)
    elif bpw == 5:
        bit0 = lanes * np.uint32(40)
        idx0 = bit0 >> np.uint32(5)
        sh = bit0 & np.uint32(31)
        u0, u1, u2 = my_ring[idx0], my_ring[idx0 + 1], my_ring[idx0 + 2]
        lo = np.where(sh == 0, u0, (u0 >> sh) | (u1 << (np.uint32(32) - sh))).astype(np.uint32)
        hi = np.where(sh == 0, u1, (u1 >> sh) | (u2 << (np.uint32(32) - sh))).astype(np.uint32)
        m20 = _alignbit(hi, lo, 20)
        out[:, 0] = (lo & np.uint32(0xFFFF)).astype(np.uint16)
        out[:, 1] = (_ubfe(lo, 5, 16)).astype(np.uint16)
        out[:, 2] = (_ubfe(lo, 10, 16)).astype(np.uint16)
        out[:, 3] = (_ubfe(lo, 15, 16)).astype(np.uint16)
        out[:, 4] = (m20 & np.uint32(0xFFFF)).astype(np.uint16)
        out[:, 5] = (_ubfe(m20, 5, 16)).astype(np.uint16)
        out[:, 6] = (_ubfe(m20, 10, 16)).astype(np.uint16)
        out[:, 7] = (_ubfe(m20, 15, 16)).astype(np.uint16)
    else:
        u0, u1 = my_ring[lanes], my_ring[lanes + 1]
        m16 = _alignbit(u1, u0, 16)
        out[:, 0] = (u0 & np.uint32(0xFFFF)).astype(np.uint16)
        out[:, 1] = (_ubfe(u0, 4, 16)).astype(np.uint16)
        out[:, 2] = (_ubfe(u0, 8, 16)).astype(np.uint16)
        out[:, 3] = (_ubfe(u0, 12, 16)).astype(np.uint16)
        out[:, 4] = (m16 & np.uint32(0xFFFF)).astype(np.uint16)
        out[:, 5] = (_ubfe(m16, 4, 16)).astype(np.uint16)
        out[:, 6] = (_ubfe(m16, 8, 16)).astype(np.uint16)
        out[:, 7] = (_ubfe(m16, 12, 16)).astype(np.uint16)
    return out.reshape(WEIGHTS_PER_RING)


def verify_packer_parity(rng: np.random.Generator) -> Dict[str, object]:
    """Verify bit-exact pack->unpack parity across 6/5/4 bpw + Tier-6 m36 fix."""
    bug_caught = 0
    for bpw in (6, 5, 4):
        mask = (1 << bpw) - 1
        ring_bits = WEIGHTS_PER_RING * bpw
        for _ in range(8):
            codes = rng.integers(0, mask + 1, size=WEIGHTS_PER_RING, dtype=np.uint16)
            words = pack_ring_words(codes, bpw)
            states = unpack_ring_words_kernel(words, bpw)
            # Verify against naive bit-by-bit wrap-around reader
            for i in range(WEIGHTS_PER_RING):
                expected = 0
                bit0 = i * bpw
                for b in range(16):
                    pos = (bit0 + b) % ring_bits
                    expected |= ((int(words[pos >> 5]) >> (pos & 31)) & 1) << b
                if int(states[i]) != expected:
                    raise AssertionError(f"bpw={bpw} idx={i}: got {states[i]} != {expected}")
                if (int(states[i]) & mask) != int(codes[i]):
                    raise AssertionError(f"bpw={bpw} idx={i}: low bits mismatch")
            if bpw == 6:
                my_ring = np.append(words, words[0])
                for lane in range(32):
                    bit0 = lane * 48
                    idx0, sh = bit0 >> 5, bit0 & 31
                    u0, u1, u2 = int(my_ring[idx0]), int(my_ring[idx0 + 1]), int(my_ring[idx0 + 2])
                    lo = u0 if sh == 0 else (((u0 >> sh) | (u1 << (32 - sh))) & 0xFFFFFFFF)
                    hi = u1 if sh == 0 else (((u1 >> sh) | (u2 << (32 - sh))) & 0xFFFFFFFF)
                    buggy = ((lo >> 4) | (hi << 28)) & 0xFFFF
                    if buggy != int(states[lane * 8 + 6]):
                        bug_caught += 1
    assert bug_caught > 100
    return {"pack_unpack_0bit_err": True, "tier6_m36_bug_caught": bug_caught}


# ----------------------------------------------------------------------------
# Fast Safetensors Reader (Zero-Copy Header Parsing, Read-Only)
# ----------------------------------------------------------------------------
def read_safetensors_header(path: Path) -> Tuple[dict, int]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def read_safetensors_tensor_slice(
    path: Path, hdr: dict, data_start: int, key: str
) -> Tuple[np.ndarray, str, List[int]]:
    info = hdr[key]
    o0, o1 = info["data_offsets"]
    dt_map = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I16": np.int16, "I32": np.int32}
    np_dt = dt_map[info["dtype"]]
    with open(path, "rb") as f:
        f.seek(data_start + o0)
        raw = f.read(o1 - o0)
    arr = np.frombuffer(raw, dtype=np_dt).reshape(info["shape"]).copy()
    return arr, info["dtype"], info["shape"]


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def wht128_rows(x: np.ndarray) -> np.ndarray:
    """Exact orthonormal WHT-128 along the last dimension (shape [..., K*128])."""
    orig_shape = x.shape
    y = x.astype(np.float32, copy=True).reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h <<= 1
    y = y.reshape(orig_shape) * np.float32(1.0 / np.sqrt(128.0))
    return y


def decode_exl3_6bit_row_tiles(
    trellis_path: Path,
    data_start: int,
    trellis_info: dict,
    nt_indices: np.ndarray,
    mul1_tbl: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
) -> np.ndarray:
    """
    Decode selected 16-row n-tiles of EXL3 6-bpw output.trellis [k_tiles, n_tiles, 96]
    matching nefon/csrc/exl3_sm86/mcg_codebook.cuh::Dq6LaneMeta + dq8_mul1_6bit_from_regs.
    Returns dense float32 rows of shape [len(nt_indices) * 16, k_tiles * 16].
    """
    k_tiles, n_tiles, tile_u16 = trellis_info["shape"]
    assert tile_u16 == 96, f"Expected 6-bpw tile_u16=96, got {tile_u16}"
    o0, _ = trellis_info["data_offsets"]
    base_off = data_start + o0
    n_sel = len(nt_indices)
    tile_bytes = tile_u16 * 2

    # Precompute Dq6LaneMeta for lanes 0..31
    lanes = np.arange(32, dtype=np.int32)
    idx2 = (((48 * lanes + 1583) >> 5) - 48).astype(np.int32)
    idx1 = idx2 - 1
    idx0 = np.where(idx1 != 0, idx1 - 1, 47).astype(np.int32)
    sh = np.where((lanes & 1) != 0, 0, 16).astype(np.uint32)

    # Coordinate mapping for m16n8k16 Operand-A registers
    n_lo = (lanes >> 2).astype(np.int32)
    n_hi = n_lo + 8
    k_lo = ((lanes & 3) * 2).astype(np.int32)
    k_hi = k_lo + 8

    # Gather selected [n_sel, k_tiles, 48] uint32 tiles
    tiles_u32 = np.empty((n_sel, k_tiles, 48), dtype=np.uint32)
    with open(trellis_path, "rb") as f:
        for kt in range(k_tiles):
            kt_base = base_off + kt * n_tiles * tile_bytes
            for si, nt in enumerate(nt_indices):
                f.seek(kt_base + int(nt) * tile_bytes)
                raw = f.read(tile_bytes)
                tiles_u32[si, kt] = np.frombuffer(raw, dtype=np.uint32)

    # Vectorized unpack all [n_sel, k_tiles, 32] lanes
    u0 = tiles_u32[:, :, idx0]
    u1 = tiles_u32[:, :, idx1]
    u2 = tiles_u32[:, :, idx2]
    sh_b = sh[None, None, :]
    lo = np.where(sh_b == 0, u1, (u1 >> sh_b) | (u2 << (np.uint32(32) - sh_b))).astype(np.uint32)
    mid = np.where(sh_b == 0, u0, (u0 >> sh_b) | (u1 << (np.uint32(32) - sh_b))).astype(np.uint32)
    m0 = _alignbit(mid, lo, 18)

    w7 = mul1_tbl[lo & np.uint32(0xFFFF)]
    w6 = mul1_tbl[_ubfe(lo, 6, 16)]
    w5 = mul1_tbl[_ubfe(lo, 12, 16)]
    w4 = mul1_tbl[m0 & np.uint32(0xFFFF)]
    w3 = mul1_tbl[_ubfe(m0, 6, 16)]
    w2 = mul1_tbl[_ubfe(m0, 12, 16)]
    w1 = mul1_tbl[_ubfe(mid, 4, 16)]
    w0 = mul1_tbl[_ubfe(mid, 10, 16)]

    # Assemble [n_sel, 16, k_tiles, 16] -> [n_sel * 16, k_tiles * 16]
    w_rot = np.empty((n_sel, k_tiles, 16, 16), dtype=np.float32)
    w_rot[:, :, n_lo, k_lo] = w0
    w_rot[:, :, n_lo, k_lo + 1] = w1
    w_rot[:, :, n_lo, k_hi] = w2
    w_rot[:, :, n_lo, k_hi + 1] = w3
    w_rot[:, :, n_hi, k_lo] = w4
    w_rot[:, :, n_hi, k_lo + 1] = w5
    w_rot[:, :, n_hi, k_hi] = w6
    w_rot[:, :, n_hi, k_hi + 1] = w7

    # Reshape to [n_sel * 16, k_tiles * 16]
    w_rot = w_rot.transpose(0, 2, 1, 3).reshape(n_sel * 16, k_tiles * 16)

    # Apply EXL3 Hadamard-128 de-rotation on K (suh) and N (svh).
    # Note: 8 contiguous n-tiles = 128 rows for exact N-axis WHT-128; if arbitrary
    # n-tiles are sampled, apply K-axis WHT-128 * suh and scale by svh directly.
    w_k = wht128_rows(w_rot) * suh[None, :].astype(np.float32)
    svh_sel = np.concatenate([svh[int(nt) * 16 : int(nt) * 16 + 16] for nt in nt_indices])
    # Exact N-axis WHT-128 when nt_indices are aligned 8-tile (128-row) blocks
    if n_sel % 8 == 0 and np.all(
        nt_indices.reshape(-1, 8) == (nt_indices.reshape(-1, 8)[:, :1] + np.arange(8)[None, :])
    ) and np.all((nt_indices[::8] % 8) == 0):
        w_t = w_k.reshape(n_sel // 8, 128, -1).transpose(0, 2, 1)
        w_t = wht128_rows(w_t).transpose(0, 2, 1).reshape(n_sel * 16, -1)
        return w_t * svh_sel[:, None].astype(np.float32)
    return w_k * svh_sel[:, None].astype(np.float32)


def quantize_sym_rowwise(w: np.ndarray, bpw: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-row uniform quantizer (fast analytical evaluation)."""
    qmax = (1 << (bpw - 1)) - 1
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / float(qmax), 0.0).astype(np.float32)
    inv_scale = np.where(scale > 0, 1.0 / scale, 0.0)
    q = np.clip(np.rint(w * inv_scale), -qmax, qmax).astype(np.int32)
    dq = (q.astype(np.float32) * scale).astype(np.float32)
    mask = np.uint16((1 << bpw) - 1)
    codes = (q.astype(np.uint16) & mask)
    return dq, scale.squeeze(1), codes


def quantize_row_mul1_beam_fast(
    w_row: np.ndarray, bpw: int, mul1_tbl: np.ndarray, beam_width: int = 16
) -> Tuple[np.ndarray, float]:
    """
    Beam-search EXL3 mul1 tail-biting ring encoder matching nemochonk_lm_head_654.hpp.
    Returns (packed_u32[rings * words_per_ring], row_scale).
    """
    wpr = WORDS_PER_RING[bpw]
    dim = w_row.shape[0]
    rings = dim // WEIGHTS_PER_RING
    rms = float(np.sqrt(np.mean(w_row.astype(np.float64) ** 2)))
    if rms == 0.0:
        return np.zeros(rings * wpr, dtype=np.uint32), 0.0
    n_branch = 1 << bpw
    shift_keep = 16 - bpw
    all_syms = np.arange(n_branch, dtype=np.uint32)
    ring_bits = WEIGHTS_PER_RING * bpw

    packed_all = np.empty(rings * wpr, dtype=np.uint32)
    for r in range(rings):
        target = (w_row[r * WEIGHTS_PER_RING : (r + 1) * WEIGHTS_PER_RING] / rms).astype(np.float32)
        seed = int(np.argmin((mul1_tbl - target[0]) ** 2))
        cur_states = np.array([seed], dtype=np.uint32)
        cur_costs = np.array([float((mul1_tbl[seed] - target[0]) ** 2)], dtype=np.float32)
        back_parent: List[np.ndarray] = []
        back_sym: List[np.ndarray] = []
        for i in range(1, WEIGHTS_PER_RING):
            start = (i - 1) * bpw + 16
            fix_mask = 0
            fix_val = 0
            for b in range(bpw):
                pos = start + b
                if pos >= ring_bits:
                    fix_mask |= 1 << b
                    if (seed >> (pos - ring_bits)) & 1:
                        fix_val |= 1 << b
            valid_syms = all_syms if fix_mask == 0 else all_syms[(all_syms & np.uint32(fix_mask)) == np.uint32(fix_val)]
            br_v = valid_syms << np.uint32(shift_keep)
            nv = len(valid_syms)
            base = cur_states >> np.uint32(bpw)
            cand_states = (base[:, None] | br_v[None, :]).reshape(-1)
            errs = (mul1_tbl[cand_states] - target[i]) ** 2
            cand_costs = (cur_costs[:, None] + errs.reshape(len(cur_states), nv)).reshape(-1)
            if len(cand_costs) > beam_width:
                keep = np.argpartition(cand_costs, beam_width)[:beam_width]
            else:
                keep = np.arange(len(cand_costs))
            cur_states = cand_states[keep]
            cur_costs = cand_costs[keep]
            back_parent.append((keep // nv).astype(np.int32))
            back_sym.append(valid_syms[keep % nv].astype(np.uint8))

        idx = int(np.argmin(cur_costs))
        syms = np.empty(WEIGHTS_PER_RING, dtype=np.uint8)
        for i in range(WEIGHTS_PER_RING - 1, 0, -1):
            syms[i] = back_sym[i - 1][idx]
            idx = int(back_parent[i - 1][idx])

        bits = np.zeros(ring_bits, dtype=np.uint32)
        for b in range(16):
            bits[b] = (seed >> b) & 1
        for i in range(1, WEIGHTS_PER_RING):
            start = (i - 1) * bpw + 16
            sv = int(syms[i])
            for b in range(bpw):
                pos = start + b
                if pos < ring_bits:
                    bits[pos] = (sv >> b) & 1
        words = np.sum(
            bits.reshape(wpr, 32) * (np.uint32(1) << np.arange(32, dtype=np.uint32)),
            axis=1,
            dtype=np.uint32,
        )
        packed_all[r * wpr : (r + 1) * wpr] = words

    # Analytical least-squares row_scale refinement against exact unpacked mul1 values
    states = np.concatenate(
        [unpack_ring_words_kernel(packed_all[r * wpr : (r + 1) * wpr], bpw) for r in range(rings)]
    )
    d = mul1_tbl[states].astype(np.float64)
    w64 = w_row.astype(np.float64)
    denom = float(np.dot(d, d))
    row_sc = float(np.dot(w64, d) / denom) if denom > 1e-18 else rms
    return packed_all, row_sc


def compute_footprint_summary(
    vocab_size: int, hidden_dim: int, g6_end_wg: int, g5_end_wg: int
) -> Dict[str, object]:
    total_wgs = vocab_size // ROWS_PER_WG
    rings = hidden_dim // WEIGHTS_PER_RING
    r6 = g6_end_wg * ROWS_PER_WG
    r5 = (g5_end_wg - g6_end_wg) * ROWS_PER_WG
    r4 = (total_wgs - g5_end_wg) * ROWS_PER_WG
    w6_b = r6 * rings * WORDS_PER_RING[6] * 4
    w5_b = r5 * rings * WORDS_PER_RING[5] * 4
    w4_b = r4 * rings * WORDS_PER_RING[4] * 4
    weights_b = w6_b + w5_b + w4_b
    inv_perm_b = vocab_size * 4
    row_sc_b = vocab_size * 4
    u6_b = (vocab_size * hidden_dim * 6) // 8
    bf16_b = vocab_size * hidden_dim * 2
    q8_b = vocab_size * hidden_dim
    svh_f16_b = vocab_size * 2
    mib = float(1024 * 1024)
    return {
        "vocab_size": vocab_size,
        "hidden_dim": hidden_dim,
        "g6_end_wg": g6_end_wg,
        "g5_end_wg": g5_end_wg,
        "tier_rows": {"6b": r6, "5b": r5, "4b": r4},
        "avg_bpw": (g6_end_wg * 6 + (g5_end_wg - g6_end_wg) * 5 + (total_wgs - g5_end_wg) * 4) / total_wgs,
        "w6_mib": w6_b / mib,
        "w5_mib": w5_b / mib,
        "w4_mib": w4_b / mib,
        "weights_mib": weights_b / mib,
        "inv_perm_kib": inv_perm_b / 1024.0,
        "row_sc_kib": row_sc_b / 1024.0,
        "uniform_6bpw_mib": u6_b / mib,
        "bf16_mib": bf16_b / mib,
        "q8_mib": q8_b / mib,
        "net_savings_vs_6bpw_mib": (u6_b - (weights_b + inv_perm_b)) / mib,
        "net_savings_vs_6bpw_incl_sc_mib": (u6_b - (weights_b + inv_perm_b + row_sc_b)) / mib,
        "net_savings_vs_6bpw_svh_mib": ((u6_b + svh_f16_b) - (weights_b + inv_perm_b + row_sc_b)) / mib,
        "savings_vs_bf16_mib": (bf16_b - (weights_b + inv_perm_b + row_sc_b)) / mib,
        "savings_vs_q8_mib": (q8_b - (weights_b + inv_perm_b + row_sc_b)) / mib,
    }


def build_vocab_permutation(
    importance: np.ndarray, g6_end_wg: int, g5_end_wg: int, pin_special: int
) -> Tuple[np.ndarray, np.ndarray]:
    v = importance.shape[0]
    assert v % ROWS_PER_WG == 0
    assert pin_special <= g6_end_wg * ROWS_PER_WG
    perm = np.empty(v, dtype=np.uint32)
    inv_perm = np.empty(v, dtype=np.uint32)
    perm[:pin_special] = np.arange(pin_special, dtype=np.uint32)
    inv_perm[:pin_special] = np.arange(pin_special, dtype=np.uint32)
    rem_scores = np.nan_to_num(importance[pin_special:], nan=-np.inf)
    order = np.argsort(-rem_scores, kind="stable").astype(np.uint32) + np.uint32(pin_special)
    inv_perm[pin_special:] = order
    perm[order] = np.arange(pin_special, v, dtype=np.uint32)
    # Bijection verification
    assert np.all(inv_perm[perm] == np.arange(v, dtype=np.uint32))
    assert np.all(perm[inv_perm] == np.arange(v, dtype=np.uint32))
    assert np.all(perm[:pin_special] < np.uint32(g6_end_wg * ROWS_PER_WG))
    return perm, inv_perm


def run_dry_run_audit(args: argparse.Namespace) -> dict:
    t0 = time.time()
    model_dir = Path(args.input)
    rng = np.random.default_rng(args.seed)

    print("=== W7-18 Real Core-v6 lm_head Tiered 6/5/4 Audit (0% GPU) ===")
    print(f"Model dir: {model_dir}")

    # 1. Verify bit-exact ring packer parity (including Tier-6 m36 = hi >> 4u)
    parity = verify_packer_parity(rng)
    print(f"[PARITY] pack->unpack 0-bit error across 6/5/4 bpw, tier6_m36_bug_caught={parity['tier6_m36_bug_caught']}")

    # 2. Load checkpoint metadata
    params = json.loads((model_dir / "params.json").read_text())
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    vocab_size = int(params["vocab_size"])
    hidden_dim = int(params["dim"])
    wm = index["weight_map"]

    print(f"[MODEL] vocab_size={vocab_size}, dim={hidden_dim}, tied_embeddings={params.get('tied_embeddings')}")
    out_keys = sorted(k for k in wm if k.startswith("output.") or k in ("norm.weight", "tok_embeddings.weight"))
    for k in out_keys:
        print(f"  {k} -> {wm[k]}")

    # 3. Inspect output shard headers
    out_shard = model_dir / wm["output.trellis"]
    emb_shard = model_dir / wm["tok_embeddings.weight"]
    out_hdr, out_data_start = read_safetensors_header(out_shard)
    emb_hdr, emb_data_start = read_safetensors_header(emb_shard)

    mul1_arr, mul1_dt, _ = read_safetensors_tensor_slice(out_shard, out_hdr, out_data_start, "output.mul1")
    suh, _, _ = read_safetensors_tensor_slice(out_shard, out_hdr, out_data_start, "output.suh")
    svh, _, _ = read_safetensors_tensor_slice(out_shard, out_hdr, out_data_start, "output.svh")
    norm_u16, _, _ = read_safetensors_tensor_slice(out_shard, out_hdr, out_data_start, "norm.weight")
    norm_w = bf16_to_f32(norm_u16)
    mul1_hex = hex(int(mul1_arr.reshape(-1)[0]) & 0xFFFFFFFF)
    t_info = out_hdr["output.trellis"]
    t_bytes = t_info["data_offsets"][1] - t_info["data_offsets"][0]
    print(f"[OUTPUT] output.trellis: {t_info['dtype']} {t_info['shape']} ({t_bytes / (1024**2):.2f} MiB, 6.00 bpw EXL3)")
    print(f"[OUTPUT] output.mul1: {mul1_dt} {mul1_hex} (matches kernel 0x83dcd12d: {mul1_hex == '0x83dcd12d'})")

    # 4. Exact VRAM footprint
    fp = compute_footprint_summary(vocab_size, hidden_dim, args.g6_end_wg, args.g5_end_wg)
    print(
        f"[VRAM] Tiered 6/5/4 ({args.g6_end_wg}/{args.g5_end_wg - args.g6_end_wg}/{vocab_size // ROWS_PER_WG - args.g5_end_wg} WGs, "
        f"avg {fp['avg_bpw']:.3f} bpw): weights={fp['weights_mib']:.2f} MiB "
        f"(6b={fp['w6_mib']:.2f}, 5b={fp['w5_mib']:.2f}, 4b={fp['w4_mib']:.2f}), "
        f"inv_perm={fp['inv_perm_kib']:.1f} KiB, row_sc={fp['row_sc_kib']:.1f} KiB"
    )
    print(
        f"[VRAM] Net vs 6-bpw uniform: -{fp['net_savings_vs_6bpw_mib']:.4f} MiB "
        f"(incl row_sc: -{fp['net_savings_vs_6bpw_incl_sc_mib']:.4f} MiB; "
        f"replacing svh_f16: -{fp['net_savings_vs_6bpw_svh_mib']:.4f} MiB) | "
        f"vs BF16: -{fp['savings_vs_bf16_mib']:.2f} MiB | vs Q8: -{fp['savings_vs_q8_mib']:.2f} MiB"
    )

    # 5. Real row-scale distribution across ALL 147,456 rows of output.svh + BF16 tok_embeddings norms
    abs_svh = np.abs(svh.astype(np.float32))
    pcts = [0, 1, 10, 25, 50, 75, 90, 99, 100]
    svh_p = {str(p): float(np.percentile(abs_svh, p)) for p in pcts}
    print(f"[SVH] |output.svh| percentiles (all {vocab_size} rows): " +
          ", ".join(f"p{p}={svh_p[str(p)]:.4f}" for p in (0, 10, 50, 90, 99, 100)))

    # Read BF16 tok_embeddings in chunks to compute real row norms (CPU-only, low RAM)
    emb_info = emb_hdr["tok_embeddings.weight"]
    emb_o0, _ = emb_info["data_offsets"]
    emb_norms = np.empty(vocab_size, dtype=np.float32)
    chunk = 8192
    emb_sample_rows = []
    with open(emb_shard, "rb") as f:
        for r0 in range(0, vocab_size, chunk):
            cnt = min(chunk, vocab_size - r0)
            f.seek(emb_data_start + emb_o0 + r0 * hidden_dim * 2)
            blk = bf16_to_f32(np.frombuffer(f.read(cnt * hidden_dim * 2), dtype=np.uint16).reshape(cnt, hidden_dim))
            emb_norms[r0 : r0 + cnt] = np.linalg.norm(blk, axis=1)
            if r0 in (0, 32768, 65536, 98304):
                emb_sample_rows.append(blk[:8].copy())
    emb_p = {str(p): float(np.percentile(emb_norms, p)) for p in pcts}
    print(f"[EMB] ||tok_embeddings||_2 percentiles (BF16, all {vocab_size} rows): " +
          ", ".join(f"p{p}={emb_p[str(p)]:.4f}" for p in (0, 10, 50, 90, 99, 100)))

    # 6. Build bijective tier permutation ranked by real |output.svh| proxy (pinning 0..999)
    perm, inv_perm = build_vocab_permutation(abs_svh, args.g6_end_wg, args.g5_end_wg, args.pin_special)
    t6_end = args.g6_end_wg * ROWS_PER_WG
    t5_end = args.g5_end_wg * ROWS_PER_WG
    tier_of_orig = np.full(vocab_size, 4, dtype=np.uint8)
    tier_of_orig[inv_perm[:t6_end]] = 6
    tier_of_orig[inv_perm[t6_end:t5_end]] = 5
    print(
        f"[PERM] Bijection OK | 0..{args.pin_special-1} pinned in Tier-6 | "
        f"mean |svh| by tier: 6b={abs_svh[tier_of_orig==6].mean():.4f}, "
        f"5b={abs_svh[tier_of_orig==5].mean():.4f}, 4b={abs_svh[tier_of_orig==4].mean():.4f}"
    )

    # 7. Dequantize REAL Core-v6 output.trellis rows (128-row exact WHT-128 blocks!)
    mul1_tbl = build_mul1_table()
    n_blocks = max(1, args.sample_rows // ROWS_PER_WG)
    # Sample evenly across WGs including WG 0 (special tokens) and tail WGs
    wg_ids = np.unique(np.linspace(0, vocab_size // ROWS_PER_WG - 1, num=n_blocks, dtype=np.int32))
    nt_list = np.concatenate([np.arange(wg * 8, wg * 8 + 8, dtype=np.int32) for wg in wg_ids])
    orig_rows = np.concatenate([np.arange(wg * ROWS_PER_WG, (wg + 1) * ROWS_PER_WG, dtype=np.int32) for wg in wg_ids])
    w_real = decode_exl3_6bit_row_tiles(out_shard, out_data_start, t_info, nt_list, mul1_tbl, suh, svh)
    real_row_norms = np.linalg.norm(w_real, axis=1)
    print(
        f"[DEQUANT] Decoded {w_real.shape[0]} REAL output.trellis rows ({len(wg_ids)} WGs x 128): "
        f"std={w_real.std():.6f}, row_norm mean={real_row_norms.mean():.5f} "
        f"[min={real_row_norms.min():.5f}, max={real_row_norms.max():.5f}]"
    )

    # 8. Measure symmetric INT6/5/4 vs Tiered 6/5/4 quantization MSE, cosine & top-1 preservation
    dq_sym = {}
    metrics_sym = {}
    w_norm_sq = np.sum(w_real.astype(np.float64) ** 2, axis=1)
    for bpw in (6, 5, 4):
        dq, _, _ = quantize_sym_rowwise(w_real, bpw)
        dq_sym[bpw] = dq
        err_sq = np.sum((w_real - dq).astype(np.float64) ** 2, axis=1)
        dot = np.sum(w_real.astype(np.float64) * dq.astype(np.float64), axis=1)
        dq_norm_sq = np.sum(dq.astype(np.float64) ** 2, axis=1)
        cos = dot / np.maximum(np.sqrt(w_norm_sq * dq_norm_sq), 1e-30)
        rel_mse = float(err_sq.sum() / np.maximum(w_norm_sq.sum(), 1e-30))
        metrics_sym[f"uniform_{bpw}b"] = {
            "rel_mse": rel_mse,
            "snr_db": float(-10.0 * np.log10(max(rel_mse, 1e-30))),
            "mean_cos": float(cos.mean()),
            "min_cos": float(cos.min()),
        }

    # Tiered 6/5/4 assignment on sampled rows
    samp_tiers = tier_of_orig[orig_rows]
    dq_tiered = np.empty_like(w_real)
    for bpw in (6, 5, 4):
        m = samp_tiers == bpw
        if np.any(m):
            dq_tiered[m] = dq_sym[bpw][m]
    err_sq_t = np.sum((w_real - dq_tiered).astype(np.float64) ** 2, axis=1)
    dot_t = np.sum(w_real.astype(np.float64) * dq_tiered.astype(np.float64), axis=1)
    t_norm_sq = np.sum(dq_tiered.astype(np.float64) ** 2, axis=1)
    cos_t = dot_t / np.maximum(np.sqrt(w_norm_sq * t_norm_sq), 1e-30)
    rel_mse_t = float(err_sq_t.sum() / np.maximum(w_norm_sq.sum(), 1e-30))
    metrics_sym["tiered_654"] = {
        "rel_mse": rel_mse_t,
        "snr_db": float(-10.0 * np.log10(max(rel_mse_t, 1e-30))),
        "mean_cos": float(cos_t.mean()),
        "min_cos": float(cos_t.min()),
        "tier_counts": {str(b): int(np.sum(samp_tiers == b)) for b in (6, 5, 4)},
    }

    # Build synthetic + real-RMSNorm hidden states for top-1 & logit-cos evaluation
    h_syn = rng.standard_normal((128, hidden_dim)).astype(np.float32) * norm_w[None, :]
    h_real_raw = np.concatenate(emb_sample_rows, axis=0)
    h_rms = np.sqrt(np.mean(h_real_raw ** 2, axis=1, keepdims=True) + 1e-5)
    h_real = (h_real_raw / h_rms) * norm_w[None, :]

    def eval_logits(dq_mat: np.ndarray, h_mat: np.ndarray) -> Dict[str, float]:
        ref_l = h_mat @ w_real.T
        q_l = h_mat @ dq_mat.T
        top1_eq = float(np.mean(np.argmax(ref_l, axis=1) == np.argmax(q_l, axis=1)))
        l_err = float(np.sqrt(np.sum((ref_l - q_l) ** 2) / max(float(np.sum(ref_l ** 2)), 1e-30)))
        return {"top1_match": top1_eq, "logit_rel_l2": l_err}

    top1_report = {}
    for label, mat in (
        ("uniform_6b", dq_sym[6]),
        ("uniform_5b", dq_sym[5]),
        ("uniform_4b", dq_sym[4]),
        ("tiered_654", dq_tiered),
    ):
        top1_report[label] = {
            "synthetic_h": eval_logits(mat, h_syn),
            "real_rmsnorm_h": eval_logits(mat, h_real),
        }

    print("[QUALITY — Symmetric INT on REAL decoded output.trellis rows]")
    for k in ("uniform_6b", "uniform_5b", "tiered_654", "uniform_4b"):
        m = metrics_sym[k]
        t_s = top1_report[k]["synthetic_h"]
        t_r = top1_report[k]["real_rmsnorm_h"]
        print(
            f"  {k:10s}: rel_mse={m['rel_mse']:.4e} ({m['snr_db']:.2f} dB) "
            f"cos={m['mean_cos']:.6f} | syn top1={t_s['top1_match']*100:.1f}% (relL2={t_s['logit_rel_l2']:.4f}) "
            f"| real top1={t_r['top1_match']*100:.1f}% (relL2={t_r['logit_rel_l2']:.4f})"
        )

    # 9. Spot-check real EXL3 mul1 tail-biting ring beam quantizer (exact kernel format!)
    mul1_spot = {}
    spot_idx = [0, len(w_real) // 2, len(w_real) - 1]
    for bpw in (6, 5, 4):
        errs, refs, coss = [], [], []
        for si in spot_idx:
            row = w_real[si]
            words, rsc = quantize_row_mul1_beam_fast(row, bpw, mul1_tbl, beam_width=args.beam_width)
            wpr = WORDS_PER_RING[bpw]
            rings = hidden_dim // WEIGHTS_PER_RING
            states = np.concatenate(
                [unpack_ring_words_kernel(words[r * wpr : (r + 1) * wpr], bpw) for r in range(rings)]
            )
            dq = mul1_tbl[states].astype(np.float64) * rsc
            r64 = row.astype(np.float64)
            errs.append(float(np.sum((r64 - dq) ** 2)))
            refs.append(float(np.sum(r64 ** 2)))
            coss.append(float(np.dot(r64, dq) / (np.linalg.norm(r64) * np.linalg.norm(dq))))
        rm = sum(errs) / max(sum(refs), 1e-30)
        mul1_spot[f"{bpw}b"] = {
            "rel_mse": rm,
            "snr_db": float(-10.0 * np.log10(max(rm, 1e-30))),
            "mean_cos": float(np.mean(coss)),
        }
    print(f"[QUALITY — Exact Kernel EXL3 mul1 Tail-Biting Ring (beam={args.beam_width}, 3 real rows)]")
    for k in ("6b", "5b", "4b"):
        m = mul1_spot[k]
        print(f"  mul1_{k}: rel_mse={m['rel_mse']:.4e} ({m['snr_db']:.2f} dB) cos={m['mean_cos']:.5f}")

    elapsed = time.time() - t0
    print(f"[DONE] Audit finished in {elapsed:.2f}s (0% GPU).")

    report = {
        "model_dir": str(model_dir),
        "elapsed_s": elapsed,
        "parity": parity,
        "output_mul1": mul1_hex,
        "output_trellis_shape": t_info["shape"],
        "output_trellis_dtype": t_info["dtype"],
        "footprint": fp,
        "svh_abs_percentiles": svh_p,
        "tok_embeddings_norm_percentiles": emb_p,
        "sampled_rows": int(w_real.shape[0]),
        "symmetric_metrics": metrics_sym,
        "top1_preservation": top1_report,
        "mul1_ring_spotcheck": mul1_spot,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"[JSON] Wrote audit report to {args.json_out}")
    return report


def run_export(args: argparse.Namespace) -> None:
    if not args.output:
        raise SystemExit("ERROR: --output is required unless --dry-run-audit is set.")
    model_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((model_dir / "params.json").read_text())
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    vocab_size = int(params["vocab_size"])
    hidden_dim = int(params["dim"])
    wm = index["weight_map"]

    out_shard = model_dir / wm["output.trellis"]
    out_hdr, out_data_start = read_safetensors_header(out_shard)
    suh, _, _ = read_safetensors_tensor_slice(out_shard, out_hdr, out_data_start, "output.suh")
    svh, _, _ = read_safetensors_tensor_slice(out_shard, out_hdr, out_data_start, "output.svh")
    t_info = out_hdr["output.trellis"]

    abs_svh = np.abs(svh.astype(np.float32))
    perm, inv_perm = build_vocab_permutation(abs_svh, args.g6_end_wg, args.g5_end_wg, args.pin_special)
    mul1_tbl = build_mul1_table()

    rings = hidden_dim // WEIGHTS_PER_RING
    t6_rows = args.g6_end_wg * ROWS_PER_WG
    t5_rows = (args.g5_end_wg - args.g6_end_wg) * ROWS_PER_WG
    t4_rows = vocab_size - args.g5_end_wg * ROWS_PER_WG

    w6 = np.empty((t6_rows, rings * WORDS_PER_RING[6]), dtype=np.uint32)
    w5 = np.empty((t5_rows, rings * WORDS_PER_RING[5]), dtype=np.uint32)
    w4 = np.empty((t4_rows, rings * WORDS_PER_RING[4]), dtype=np.uint32)
    row_sc = np.empty(vocab_size, dtype=np.float32)

    # Decode in 128-row WG chunks for bounded CPU RAM
    total_wgs = vocab_size // ROWS_PER_WG
    print(f"[EXPORT] Quantizing {vocab_size} rows ({total_wgs} WGs) to {out_dir} (CPU-only)...")
    for wg in range(total_wgs):
        nt_idx = np.arange(wg * 8, wg * 8 + 8, dtype=np.int32)
        w_blk = decode_exl3_6bit_row_tiles(out_shard, out_data_start, t_info, nt_idx, mul1_tbl, suh, svh)
        for j in range(ROWS_PER_WG):
            orig = wg * ROWS_PER_WG + j
            srow = int(perm[orig])
            if srow < t6_rows:
                buf, sc = quantize_row_mul1_beam_fast(w_blk[j], 6, mul1_tbl, beam_width=args.beam_width)
                w6[srow] = buf
            elif srow < t6_rows + t5_rows:
                buf, sc = quantize_row_mul1_beam_fast(w_blk[j], 5, mul1_tbl, beam_width=args.beam_width)
                w5[srow - t6_rows] = buf
            else:
                buf, sc = quantize_row_mul1_beam_fast(w_blk[j], 4, mul1_tbl, beam_width=args.beam_width)
                w4[srow - t6_rows - t5_rows] = buf
            row_sc[srow] = sc
        if (wg + 1) % 64 == 0 or wg + 1 == total_wgs:
            print(f"  WG {wg + 1}/{total_wgs}")

    from safetensors.numpy import save_file

    save_file(
        {"w6_buf": w6, "w5_buf": w5, "w4_buf": w4, "row_sc": row_sc, "inv_perm": inv_perm, "perm": perm},
        str(out_dir / "lm_head_tiered_654.safetensors"),
    )
    fp = compute_footprint_summary(vocab_size, hidden_dim, args.g6_end_wg, args.g5_end_wg)
    manifest = {
        "magic": FORMAT_MAGIC,
        "version": FORMAT_VERSION,
        "flags": 3,
        "mul1_const": int(EXL3_MUL1_CONST),
        "pin_special_count": args.pin_special,
        "footprint": fp,
    }
    (out_dir / "lm_head_tiered_654_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[EXPORT] Wrote {out_dir / 'lm_head_tiered_654.safetensors'} and manifest JSON.")


def main() -> int:
    ap = argparse.ArgumentParser(description="W7-18 Tiered 6/5/4 lm_head Quantizer & Auditor (0% GPU)")
    ap.add_argument(
        "--input",
        default="/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw",
        help="Input model directory containing output.trellis / model.safetensors.index.json",
    )
    ap.add_argument("--output", default="", help="Output directory for packed tiered slabs")
    ap.add_argument("--dry-run-audit", action="store_true", help="Read-only audit on real weights")
    ap.add_argument("--json-out", default="", help="Optional JSON report path for --dry-run-audit")
    ap.add_argument("--g6-end-wg", type=int, default=DEFAULT_G6_END_WG)
    ap.add_argument("--g5-end-wg", type=int, default=DEFAULT_G5_END_WG)
    ap.add_argument("--pin-special", type=int, default=DEFAULT_PIN_SPECIAL)
    ap.add_argument("--sample-rows", type=int, default=1536, help="Number of real rows for dry-run audit")
    ap.add_argument("--beam-width", type=int, default=64, help="Beam width for mul1 ring encoder")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    if args.dry_run_audit:
        run_dry_run_audit(args)
    else:
        run_export(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
