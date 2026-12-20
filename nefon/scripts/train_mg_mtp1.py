#!/usr/bin/env python3
"""Distill and export a lightweight MTP-1 head for Muse-Glimmer-1.5-30B.

Produces a standalone GGUF v3 file (arch = "muse-glimmer-mtp1") loadable by:
    nefon-serve --model ... --mtp1-model mtp1-Muse-Glimmer-1.5-30B-F16.gguf

Usage:
    # Self-test GGUF v3 exporter (requires only numpy):
    python3 nefon/scripts/train_mg_mtp1.py --verify-export /tmp/test_mtp1.gguf

    # Distill from a HuggingFace checkpoint + calibration JSONL (requires torch, transformers):
    python3 nefon/scripts/train_mg_mtp1.py \
        --model /path/to/Muse-Glimmer-1.5-30B \
        --corpus /path/to/calib.jsonl \
        --out mtp1-Muse-Glimmer-1.5-30B-F16.gguf
"""

import argparse
import json
import os
import struct
import sys
import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_mtp1_gguf(out_path: str, tensors: dict[str, np.ndarray], hidden_size: int, ff_dim: int) -> None:
    """Write an MTP-1 checkpoint in GGUF v3 format (32-byte aligned)."""
    kv_entries = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("muse-glimmer-mtp1")),
        ("mtp1.hidden_size", GGUF_TYPE_UINT32, struct.pack("<I", hidden_size)),
        ("mtp1.intermediate_size", GGUF_TYPE_UINT32, struct.pack("<I", ff_dim)),
    ]

    tensor_order = [
        ("mtp.enorm.weight", GGML_TYPE_F32),
        ("mtp.hnorm.weight", GGML_TYPE_F32),
        ("mtp.fc.weight", GGML_TYPE_F16),
        ("mtp.ffn_norm.weight", GGML_TYPE_F32),
        ("mtp.ffn_gate.weight", GGML_TYPE_F16),
        ("mtp.ffn_up.weight", GGML_TYPE_F16),
        ("mtp.ffn_down.weight", GGML_TYPE_F16),
        ("mtp.out_norm.weight", GGML_TYPE_F32),
    ]

    header = bytearray()
    header += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensor_order), len(kv_entries))
    for k, vtype, vbytes in kv_entries:
        header += _pack_gguf_str(k)
        header += struct.pack("<I", vtype)
        header += vbytes

    data_chunks = []
    cur_offset = 0
    for name, gtype in tensor_order:
        arr = np.ascontiguousarray(
            tensors[name].astype(np.float32 if gtype == GGML_TYPE_F32 else np.float16)
        )
        # GGUF dims are innermost-first: [cols, rows] for 2D, [cols] for 1D
        dims = list(reversed(arr.shape))
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", gtype, cur_offset)
        raw = arr.tobytes()
        pad = (32 - (len(raw) % 32)) % 32
        data_chunks.append(raw + (b"\x00" * pad))
        cur_offset += len(raw) + pad

    align_pad = (32 - (len(header) % 32)) % 32
    header += b"\x00" * align_pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for c in data_chunks:
            f.write(c)


def verify_export(out_path: str) -> None:
    H, FF = 128, 256
    rng = np.random.default_rng(42)
    tensors = {
        "mtp.enorm.weight": np.ones((H,), dtype=np.float32),
        "mtp.hnorm.weight": np.ones((H,), dtype=np.float32),
        "mtp.fc.weight": rng.normal(0, 0.02, (H, 2 * H)).astype(np.float16),
        "mtp.ffn_norm.weight": np.ones((H,), dtype=np.float32),
        "mtp.ffn_gate.weight": rng.normal(0, 0.02, (FF, H)).astype(np.float16),
        "mtp.ffn_up.weight": rng.normal(0, 0.02, (FF, H)).astype(np.float16),
        "mtp.ffn_down.weight": rng.normal(0, 0.02, (H, FF)).astype(np.float16),
        "mtp.out_norm.weight": np.ones((H,), dtype=np.float32),
    }
    write_mtp1_gguf(out_path, tensors, H, FF)
    sz = os.path.getsize(out_path)
    print(f"[verify-export] wrote {out_path} ({sz} bytes, H={H}, FF={FF})")


def train_calib(args) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RmsNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = x.float()
            inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (v * inv).to(x.dtype) * self.weight

    class Mtp1Head(nn.Module):
        def __init__(self, hidden_size: int, ff_dim: int, eps: float):
            super().__init__()
            self.enorm = RmsNorm(hidden_size, eps)
            self.hnorm = RmsNorm(hidden_size, eps)
            self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            self.ffn_norm = RmsNorm(hidden_size, eps)
            self.ffn_gate = nn.Linear(hidden_size, ff_dim, bias=False)
            self.ffn_up = nn.Linear(hidden_size, ff_dim, bias=False)
            self.ffn_down = nn.Linear(ff_dim, hidden_size, bias=False)
            self.out_norm = RmsNorm(hidden_size, eps)

        def forward_hidden(self, emb: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
            cat = torch.cat([self.enorm(emb), self.hnorm(hidden)], dim=-1)
            x = hidden + self.fc(cat)
            h = self.ffn_norm(x)
            return x + self.ffn_down(F.silu(self.ffn_gate(h)) * self.ffn_up(h))

    seq_index = []
    with open(args.calib, "rb") as f:
        magic, H = struct.unpack("<II", f.read(8))
        if magic not in (0x3150544D, 0x3250544D):
            raise ValueError(f"Bad calib magic: {hex(magic)}")
        has_ids = (magic == 0x3250544D)
        out_norm_w = np.frombuffer(f.read(H * 4), dtype=np.float32).copy()
        while True:
            hdr = f.read(4)
            if not hdr:
                break
            (L,) = struct.unpack("<I", hdr)
            off = f.tell()
            rec_bytes = (L * 4 if has_ids else 0) + L * H * 4
            f.seek(rec_bytes, os.SEEK_CUR)
            seq_index.append((L, off))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(seq_index))
    n_val = max(1, int(len(seq_index) * args.val_frac)) if len(seq_index) >= 10 else 0
    val_idx = [seq_index[i] for i in perm[:n_val]]
    train_idx = [seq_index[i] for i in perm[n_val:]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm_head_w = None
    if args.lm_head:
        with open(args.lm_head, "rb") as lf:
            V, lH = struct.unpack("<II", lf.read(8))
            assert lH == H, f"lm_head H mismatch: {lH} != {H}"
            lm_np = np.frombuffer(lf.read(V * H * 2), dtype=np.float16).reshape(V, H)
            lm_head_w = torch.from_numpy(lm_np.copy()).to(device=device, dtype=torch.bfloat16)
        print(f"[train_mg_mtp1] loaded lm_head ({V} x {H}) onto {device}")

    FF = int(args.ff_dim or H)
    mtp = Mtp1Head(H, FF, 1e-6).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        mtp.out_norm.weight.copy_(torch.from_numpy(out_norm_w).to(device=device, dtype=torch.bfloat16))
    mtp.out_norm.weight.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in mtp.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(train_idx)))

    def read_seq(fh, L: int, off: int):
        fh.seek(off)
        ids = np.frombuffer(fh.read(L * 4), dtype=np.int32).copy() if has_ids else None
        emb = np.frombuffer(fh.read(L * H * 2), dtype=np.float16).reshape(L, H).copy()
        hid = np.frombuffer(fh.read(L * H * 2), dtype=np.float16).reshape(L, H).copy()
        return ids, emb, hid

    def step_seq(ids_np, emb_np, hid_np, train: bool):
        emb_t1 = torch.from_numpy(emb_np[1:-1]).to(device=device, dtype=torch.bfloat16)
        h_t = torch.from_numpy(hid_np[:-2]).to(device=device, dtype=torch.bfloat16)
        h_target = torch.from_numpy(hid_np[1:-1]).to(device=device, dtype=torch.bfloat16)
        pred = mtp.forward_hidden(emb_t1, h_t)
        l1 = F.smooth_l1_loss(pred.float(), h_target.float(), beta=0.5)
        cos = F.cosine_similarity(pred.float(), h_target.float(), dim=-1).mean()
        loss = l1 + (1.0 - cos)
        acc = 0.0
        if lm_head_w is not None and ids_np is not None:
            tgt_ids = torch.from_numpy(ids_np[2:]).to(device=device, dtype=torch.long)
            normed = mtp.out_norm(pred)
            ce_sum = 0.0
            correct = 0
            n_tok = int(tgt_ids.shape[0])
            for s0 in range(0, n_tok, 128):
                s1 = min(n_tok, s0 + 128)
                logits = F.linear(normed[s0:s1], lm_head_w).float()
                ce_sum = ce_sum + F.cross_entropy(logits, tgt_ids[s0:s1], reduction="sum")
                correct += int((logits.argmax(dim=-1) == tgt_ids[s0:s1]).sum().item())
            ce = ce_sum / max(1, n_tok)
            loss = 0.5 * loss + 0.5 * ce
            acc = correct / max(1, n_tok)
        if train:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
            opt.step()
            sched.step()
        return float(loss.item()), float(cos.item()), acc

    best_val = float("inf")
    best_state = None
    with open(args.calib, "rb") as fh:
        for epoch in range(args.epochs):
            mtp.train()
            tr_l = tr_c = tr_a = 0.0
            order = rng.permutation(len(train_idx))
            for idx_i in order:
                L, off = train_idx[int(idx_i)]
                ids_np, emb_np, hid_np = read_seq(fh, L, off)
                l, c, a = step_seq(ids_np, emb_np, hid_np, train=True)
                tr_l += l; tr_c += c; tr_a += a
            nt = max(1, len(train_idx))

            val_str = ""
            val_metric = tr_l / nt
            if val_idx:
                mtp.eval()
                va_l = va_c = va_a = 0.0
                with torch.no_grad():
                    for L, off in val_idx:
                        ids_np, emb_np, hid_np = read_seq(fh, L, off)
                        l, c, a = step_seq(ids_np, emb_np, hid_np, train=False)
                        va_l += l; va_c += c; va_a += a
                nv = len(val_idx)
                val_metric = va_l / nv
                va_acc_str = f" val_top1={100.0 * va_a / nv:.1f}%" if lm_head_w is not None else ""
                val_str = f" | val_loss={val_metric:.4f} val_cos={va_c / nv:.4f}{va_acc_str}"

            if val_metric < best_val:
                best_val = val_metric
                best_state = {
                    "mtp.enorm.weight": mtp.enorm.weight.detach().float().cpu().numpy().copy(),
                    "mtp.hnorm.weight": mtp.hnorm.weight.detach().float().cpu().numpy().copy(),
                    "mtp.fc.weight": mtp.fc.weight.detach().half().cpu().numpy().copy(),
                    "mtp.ffn_norm.weight": mtp.ffn_norm.weight.detach().float().cpu().numpy().copy(),
                    "mtp.ffn_gate.weight": mtp.ffn_gate.weight.detach().half().cpu().numpy().copy(),
                    "mtp.ffn_up.weight": mtp.ffn_up.weight.detach().half().cpu().numpy().copy(),
                    "mtp.ffn_down.weight": mtp.ffn_down.weight.detach().half().cpu().numpy().copy(),
                    "mtp.out_norm.weight": mtp.out_norm.weight.detach().float().cpu().numpy().copy(),
                }
            acc_str = f" top1={100.0 * tr_a / nt:.1f}%" if lm_head_w is not None else ""
            print(f"[epoch {epoch + 1}/{args.epochs}] tr_seqs={len(train_idx)} loss={tr_l / nt:.4f} cos={tr_c / nt:.4f}{acc_str}{val_str}")

    state = best_state if best_state is not None else {
        "mtp.enorm.weight": mtp.enorm.weight.detach().float().cpu().numpy(),
        "mtp.hnorm.weight": mtp.hnorm.weight.detach().float().cpu().numpy(),
        "mtp.fc.weight": mtp.fc.weight.detach().half().cpu().numpy(),
        "mtp.ffn_norm.weight": mtp.ffn_norm.weight.detach().float().cpu().numpy(),
        "mtp.ffn_gate.weight": mtp.ffn_gate.weight.detach().half().cpu().numpy(),
        "mtp.ffn_up.weight": mtp.ffn_up.weight.detach().half().cpu().numpy(),
        "mtp.ffn_down.weight": mtp.ffn_down.weight.detach().half().cpu().numpy(),
        "mtp.out_norm.weight": mtp.out_norm.weight.detach().float().cpu().numpy(),
    }
    write_mtp1_gguf(args.out, state, H, FF)
    print(f"[train_mg_mtp1] exported {args.out}")


def train_distill(args) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class RmsNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = x.float()
            inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (v * inv).to(x.dtype) * self.weight

    class Mtp1Head(nn.Module):
        def __init__(self, hidden_size: int, ff_dim: int, eps: float):
            super().__init__()
            self.enorm = RmsNorm(hidden_size, eps)
            self.hnorm = RmsNorm(hidden_size, eps)
            self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            self.ffn_norm = RmsNorm(hidden_size, eps)
            self.ffn_gate = nn.Linear(hidden_size, ff_dim, bias=False)
            self.ffn_up = nn.Linear(hidden_size, ff_dim, bias=False)
            self.ffn_down = nn.Linear(ff_dim, hidden_size, bias=False)
            self.out_norm = RmsNorm(hidden_size, eps)

        def forward(self, emb: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
            cat = torch.cat([self.enorm(emb), self.hnorm(hidden)], dim=-1)
            x = hidden + self.fc(cat)
            h = self.ffn_norm(x)
            x = x + self.ffn_down(F.silu(self.ffn_gate(h)) * self.ffn_up(h))
            return self.out_norm(x)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    H = int(model.config.hidden_size)
    FF = int(args.ff_dim or H)
    eps = float(getattr(model.config, "rms_norm_eps", 1e-6))
    mtp = Mtp1Head(H, FF, eps).to(device=device, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(mtp.parameters(), lr=args.lr, weight_decay=0.01)

    with open(args.corpus, "r", encoding="utf-8") as f:
        lines = [json.loads(line)["text"] for line in f if line.strip()]

    embed_w = model.get_input_embeddings()
    lm_head = model.get_output_embeddings()

    for epoch in range(args.epochs):
        total_loss = 0.0
        steps = 0
        for text in lines:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=args.seq_len).input_ids.to(device)
            if ids.shape[1] < 4:
                continue
            with torch.no_grad():
                out = model(ids, output_hidden_states=True)
                # Predict token t+2 from (embed(t+1), hidden(t))
                h_t = out.hidden_states[-1][:, :-2, :]
                emb_t1 = embed_w(ids[:, 1:-1])
                teacher_logits = out.logits[:, 1:-1, :].float()
                targets = ids[:, 2:]

            mtp_h = mtp(emb_t1, h_t)
            student_logits = lm_head(mtp_h).float()
            kl = F.kl_div(
                F.log_softmax(student_logits, dim=-1),
                F.softmax(teacher_logits, dim=-1),
                reduction="batchmean",
            )
            ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]), targets.reshape(-1))
            loss = 0.8 * kl + 0.2 * ce

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        print(f"[epoch {epoch + 1}/{args.epochs}] steps={steps} avg_loss={total_loss / max(1, steps):.4f}")

    state = {
        "mtp.enorm.weight": mtp.enorm.weight.detach().float().cpu().numpy(),
        "mtp.hnorm.weight": mtp.hnorm.weight.detach().float().cpu().numpy(),
        "mtp.fc.weight": mtp.fc.weight.detach().half().cpu().numpy(),
        "mtp.ffn_norm.weight": mtp.ffn_norm.weight.detach().float().cpu().numpy(),
        "mtp.ffn_gate.weight": mtp.ffn_gate.weight.detach().half().cpu().numpy(),
        "mtp.ffn_up.weight": mtp.ffn_up.weight.detach().half().cpu().numpy(),
        "mtp.ffn_down.weight": mtp.ffn_down.weight.detach().half().cpu().numpy(),
        "mtp.out_norm.weight": mtp.out_norm.weight.detach().float().cpu().numpy(),
    }
    write_mtp1_gguf(args.out, state, H, FF)
    print(f"[train_mg_mtp1] exported {args.out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Distill and export Muse-Glimmer MTP-1 GGUF head")
    ap.add_argument("--verify-export", default="", help="Write a synthetic MTP-1 GGUF and exit")
    ap.add_argument("--calib", default="", help="Binary hidden-state dump from nefon-mtp1-calib")
    ap.add_argument("--lm-head", default="", help="Optional F16 lm_head dump from nefon-mtp1-calib for CE loss")
    ap.add_argument("--model", default="", help="Path to HF Muse-Glimmer checkpoint")
    ap.add_argument("--corpus", default="", help="JSONL file with {\"text\": ...} calibration samples")
    ap.add_argument("--out", default="mtp1-Muse-Glimmer-1.5-30B-F16.gguf", help="Output GGUF path")
    ap.add_argument("--ff-dim", type=int, default=0, help="MTP-1 FFN intermediate size (default: hidden_size)")
    ap.add_argument("--seq-len", type=int, default=1024, help="Max sequence length per sample")
    ap.add_argument("--epochs", type=int, default=2, help="Distillation epochs")
    ap.add_argument("--val-frac", type=float, default=0.05, help="Validation fraction for --calib")
    ap.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate")
    args = ap.parse_args()

    if args.verify_export:
        verify_export(args.verify_export)
        return 0
    if args.calib:
        train_calib(args)
        return 0
    if not args.model or not args.corpus:
        ap.error("--calib or (--model and --corpus) are required unless --verify-export is set")
    train_distill(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
