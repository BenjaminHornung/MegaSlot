#!/usr/bin/env python3
"""Sparse checkpoint with the real Core-v7 geometry (all values zero except norms), for the fake HIP runtime."""
import json, os, struct, sys
out = sys.argv[1]; E = int(sys.argv[2]) if len(sys.argv) > 2 else 512
K = 8; H = 3072; V = 147456; NRES = 3; HID = 12288; NH = 16; HD = 256; L = 768; FF = 4096; SH = 4096
QKH, VH, DK, DV, CK, R = 24, 24, 128, 64, 4, 3
IH, ID, TOPK = 4, 128, 2048
PAT = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
os.makedirs(out, exist_ok=True)
params = {"dim": H, "n_layers": len(PAT), "hybrid_layer_pattern": PAT, "head_dim": HD, "hidden_dim": HID, "n_heads": NH, "n_kv_heads": 1,
  "vocab_size": V, "max_position_embeddings": 1048576, "norm_eps": 1e-5, "squared_relu_tanh_clamp_scale": 16.0, "tie_embeddings": False,
  "gdp": {"n_qk_heads": QKH, "n_v_heads": VH, "qk_head_dim": DK, "v_head_dim": DV, "conv_kernel_size": CK, "num_householder": R, "output_gate": "mamba2",
          "decay": {"activation": "softplus", "lower_bound": None}},
  "dsa": {"topk": TOPK, "n_heads": IH, "head_dim": ID, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True},
  "moe": {"num_experts": E, "top_k": K, "routed_scale": 3.16, "expert_hidden_dim": FF, "num_shared_experts": 1, "expert_latent_dim": L,
          "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
  "residual": {"wide_residual": {"num_residuals": NRES, "wide_embedding": False, "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}},
  "mtp": {"depth": 3, "is_moe": True, "shortcut_moe": True, "dsa": {"topk": TOPK, "n_heads": IH, "head_dim": ID, "norm_eps": 1e-6}},
  "exl3_quant": {"format": "nemochonk_exl3_v5", "recipe": "synthetic", "key_format": "nefon"}}
json.dump(params, open(os.path.join(out, "params.json"), "w"))
hdr = {}; off = 0; nz = []
DT = {"BF16": 2, "F16": 2, "F32": 4, "U16": 2, "I16": 2}
def add(name, dt, shape, one=False):
    global off
    n = 1
    for s in shape: n *= s
    b = n * DT[dt]
    hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + b]}
    if one: nz.append((off, dt, n))
    off += b
def exl3(p, i, o, tile):   # tile = u16 per 16x16 block (16*bits)
    add(p + ".trellis", "U16", [i // 16, o // 16, tile]); add(p + ".suh", "F16", [i], True); add(p + ".svh", "F16", [o], True)
add("tok_embeddings.weight", "BF16", [V, H]); add("wide_residual_readout.read_logit", "F32", [NRES]); add("norm.weight", "F32", [H], True)
exl3("output", H, V, 16 * 5)
def attn_conn(mp):
    add(mp + "attention_connection.reader.read_logit", "F32", [NRES]); add(mp + "attention_connection.writer.write_logit", "F32", [NRES])
    add(mp + "attention_connection.writer.discount.retention_logit", "F32", [NRES]); add(mp + "attention_norm.weight", "F32", [H], True)
def ffn_conn(fp):
    add(fp + "ffn_connection.reader.read_logit", "F32", [NRES]); add(fp + "ffn_connection.writer.write_logit", "F32", [NRES])
    add(fp + "ffn_connection.writer.discount.retention_logit", "F32", [NRES])
def moe(mp, trunk=True):
    add(mp + "ffn_norm.weight", "F32", [H], True)
    if trunk: add(mp + "shortcut_moe_reader.read_logit", "F32", [NRES])
    add(mp + "shortcut_moe_pre_norm.weight", "F32", [H], True); add(mp + "gate.weight", "BF16", [E, H]); add(mp + "router_biases", "F32", [E])
    exl3(mp + "routed_expert_down_proj", H, L, 96); add(mp + "routed_expert_norm.weight", "F32", [L], True); exl3(mp + "routed_expert_up_proj", L, H, 96)
    exl3(mp + "shared_experts.w1", H, SH, 64); exl3(mp + "shared_experts.w2", SH, H, 64)
    for e in range(E):
        exl3(f"{mp}experts.{e}.w1", L, FF, 32); exl3(f"{mp}experts.{e}.w2", FF, L, 24)
def dsa(mp, bf_idx=False):
    exl3(mp + "attention.wq", H, NH * HD, 80); exl3(mp + "attention.wk", H, HD, 80); exl3(mp + "attention.wv", H, HD, 80); exl3(mp + "attention.wo", NH * HD, H, 80)
    p = mp + "attention.indexer."
    add(p + "q_input_norm.weight", "F32", [H], True); add(p + "q_input_norm.bias", "F32", [H])
    exl3(p + "wq_b", H, IH * ID, 80); exl3(p + "wk", H, ID, 80); add(p + "weights_proj.weight", "BF16", [IH, H])
    add(p + "k_norm.weight", "F32", [ID], True); add(p + "k_norm.bias", "F32", [ID])
i = 0; s = 0
while i < len(PAT):
    mp = f"layers.{s}."; attn_conn(mp)
    if PAT[i] == "M":
        exl3(mp + "attention.wq", H, QKH * DK, 64); exl3(mp + "attention.wk", H, QKH * R * DK, 64); exl3(mp + "attention.wv", H, VH * R * DV, 64)
        exl3(mp + "attention.wo_gate", H, VH * DV, 64); add(mp + "attention.w_decay.weight", "BF16", [VH, H]); add(mp + "attention.w_beta.weight", "BF16", [VH * R, H])
        exl3(mp + "attention.wo", VH * DV, H, 64)
        for c, d in (("q", QKH * DK), ("k", QKH * R * DK), ("v", VH * R * DV)): add(mp + f"attention.{c}_conv1d.weight", "F32", [d, CK])
        add(mp + "attention.decay.A_log", "F32", [VH]); add(mp + "attention.decay.dt_bias", "F32", [VH]); add(mp + "attention.o_norm.weight", "F32", [VH * DV], True)
    else: dsa(mp)
    i += 1; s += 1
    if i < len(PAT) and PAT[i] in "-E":
        fp = f"layers.{s}."; ffn_conn(fp)
        if PAT[i] == "E": moe(mp)
        else:
            add(fp + "ffn_norm.weight", "F32", [H], True); exl3(fp + "ffn.ffn.w1", H, HID, 64); exl3(fp + "ffn.ffn.w2", HID, H, 64)
        i += 1; s += 1
for n in ("mtp_norm_e", "mtp_norm_h", "mtp_norm"): add(n + ".weight", "F32", [H], True)
exl3("mtp_linear", 2 * H, H, 64); add("mtp_layers.0.attention_norm.weight", "F32", [H], True); dsa("mtp_layers.0."); moe("mtp_layers.0.", False)
hdr["__metadata__"] = {"format": "pt"}
j = json.dumps(hdr, separators=(",", ":")).encode(); j += b" " * ((-len(j)) % 4096 - 8 if (-len(j)) % 4096 >= 8 else (-len(j)) % 4096 + 4088)
f = open(os.path.join(out, "model.safetensors"), "wb"); f.write(struct.pack("<Q", len(j))); f.write(j); base = 8 + len(j); f.truncate(base + off)
big = [x for x in nz if x[2] >= 1]
if E <= 64 or "--ones" in sys.argv:
    for o, dt, n in big:
        f.seek(base + o); f.write((struct.pack("<e", 1.0) if dt == "F16" else struct.pack("<f", 1.0)) * n)
f.close(); print("tensors", len(hdr) - 1, "GiB", round(off / 2**30, 3), "header MiB", round(len(j) / 2**20, 2))
