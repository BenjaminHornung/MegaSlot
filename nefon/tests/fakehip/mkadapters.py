#!/usr/bin/env python3
"""Test adapters for the synthetic checkpoint: one V4 nested adapter and LoRA slots with the targets of Core v7++.
usage: mkadapters.py <out dir>      writes v4.safetensors, slot0/ (r=64), slot1/ (r=40 and 8), slot2/ (r=16)"""
import json, os, struct, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
H = 3072; L = 768; SH = 4096; F = 3 * H; C = 16
PAT = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

def write(path, tensors, meta):
    hdr = {"__metadata__": meta}; off = 0
    for name, dt, shape in tensors:
        n = {"F32": 4, "BF16": 2}[dt]
        for s in shape: n *= s
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}; off += n
    j = json.dumps(hdr, separators=(",", ":")).encode(); j += b" " * (-len(j) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(j))); f.write(j); f.truncate(8 + len(j) + off)
    # small non-zero values, so that nothing is skipped as an empty adapter
    with open(path, "r+b") as f:
        for name, dt, shape in tensors:
            f.seek(8 + len(j) + hdr[name]["data_offsets"][0]); f.write(struct.pack("<f", 0.01) if dt == "F32" else struct.pack("<H", 0x3C24))

# V4: the 23 tensors of adapter.bank_micro
p = "adapter.bank_micro."
v4 = [("loop_gate", [1]), ("cross_stream_matrix", [3, 3]), ("c_mlp.0.weight", [32, 5]), ("c_mlp.0.bias", [32]), ("c_mlp.2.weight", [16, 32]),
      ("c_mlp.2.bias", [16]), ("pair_emb.weight", [8, 16]), ("film_proj.weight", [2 * H, 16]), ("film_proj.bias", [2 * H]), ("eta_head.weight", [1, 16]),
      ("eta_head.bias", [1]), ("erase_net.0.weight", [16, F + C]), ("erase_net.0.bias", [16]), ("erase_net.2.weight", [F, 16]), ("erase_net.2.bias", [F]),
      ("reentry_down.weight", [8, F + C]), ("reentry_up.weight", [F, 8]), ("delta_cond_down.weight", [8, F]), ("delta_cond_up.weight", [F, 8]),
      ("tok_gate_net.0.weight", [16, 2 * F + C]), ("tok_gate_net.0.bias", [16]), ("tok_gate_net.2.weight", [F, 16]), ("tok_gate_net.2.bias", [F])]
write(os.path.join(out, "v4.safetensors"), [(p + n, "F32", s) for n, s in v4],
      {"schema_version": "trueloop_v4_nested_v1", "dtype": "float32", "dim": str(H), "param_count": "1156619",
       "config_json": json.dumps({"max_k_micro": 3, "max_k_macro": 1, "span": "full36", "kv_policy": "per_loop", "mode": "nested"})})

def slot(name, r_ffn, r_dsa):
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True); t = []; meta = {}
    i = s = 0
    def add(mod, a, b, r):
        t.append((mod + ".lora_A.weight", "BF16", [r, a])); t.append((mod + ".lora_B.weight", "BF16", [b, r])); meta[mod] = {"r": r, "alpha": r}
    while i < len(PAT):
        if PAT[i] == "*":
            for m, o in (("wq", 16 * 256), ("wk", 256), ("wv", 256)): add(f"layers.{s}.attention.{m}", H, o, r_dsa)
            add(f"layers.{s}.attention.wo", 16 * 256, H, r_ffn)
        i += 1; s += 1
        if i < len(PAT) and PAT[i] in "-E":
            if PAT[i] == "E":
                add(f"layers.{s - 1}.shared_experts.w1", H, SH, r_ffn); add(f"layers.{s - 1}.shared_experts.w2", SH, H, r_ffn)
                add(f"layers.{s - 1}.routed_expert_down_proj", H, L, r_ffn); add(f"layers.{s - 1}.routed_expert_up_proj", L, H, r_ffn)
            else: add(f"layers.{s}.ffn.ffn.w1", H, 12288, r_ffn); add(f"layers.{s}.ffn.ffn.w2", 12288, H, r_ffn)
            i += 1; s += 1
    write(os.path.join(d, "adapter_model.safetensors"), t, {"format": "pt"})
    cfg = {"peft_type": "LORA", "r": r_ffn, "lora_alpha": r_ffn, "use_rslora": False}
    if r_dsa != r_ffn: cfg["adapter_meta"] = {k: v for k, v in meta.items() if v["r"] != r_ffn}
    json.dump(cfg, open(os.path.join(d, "adapter_config.json"), "w"))
    print(name, len(t) // 2, "targets")
slot("slot0", 64, 64); slot("slot1", 40, 8); slot("slot2", 16, 16)
