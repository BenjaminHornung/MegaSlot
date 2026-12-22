# 256K Long Context & Persistent NVMe Prefix-State Cache

MegaSlot runs **full `262,144`-token (256K) context on a single 24 GB GPU** alongside 100% VRAM-resident 95B MoE experts — with **100.0% needle recall verified up to `252,310` tokens** (`30/30` across `32K–128K` + `7/7` across `200K–252K`, including 2-hop and version-conflict tests).

---

## 1. Phase-4A Automatic 256K Memory Optimization

When `--max-context` exceeds 64K (e.g. `--max-context 262144`), MegaSlot automatically engages **Phase-4A**:

| Component | Mechanism | VRAM Saved | Quality & Speed Impact |
|---|---|---:|---|
| **Zero-Copy Host-Mapped DSA KV** (`--dsa-kv-host`) | Stores `kvarn-k4v2` KV tiles for the 8 NoPE-DSA layers in pinned, GPU-mapped host RAM | **`-540.0 MiB`** | `0%` recall loss (`37/37` needles); keeps all `12,752` experts in VRAM |
| **WHT-128 INT4 DSA Indexer** (`MEGASLOT_NEMOCHONK_IDX_INT4=1`) | Compresses DSA indexer keys (`72 B/row`) with WHT-128 rotation + INT4 scoring | **`-135.0 MiB`** | **`1.84×` faster 64K prefill** (`1,631 → 3,005 tok/s`) with `10/10` parity vs. FP8 |
| **`kvarn-k4v2` KV Cache** (`--kv-cache k4v2`) | Hadamard-rotated 4-bit Keys + 2-bit Values (`128`-token tiles) | **`~4×` smaller** vs. FP16 | `0%` quality loss on `64K–252K` needles and coding matrix |

> **System RAM requirement:** Because Phase-4A maps the 256K KV pool and 147K BF16 embeddings (`864 MiB`) in pinned host RAM, **`>= 32 GB` system RAM** is recommended for `256K` sessions (`>= 64 GB` with large `--prefix-ring-gib`).

---

## 2. Measured `200K–252K` Needle Verification (`1× RX 7900 XTX 24 GB`)

All 7 tests ran cold (`cached_tokens = 0`) on `Swift-NemoChonk-95B-v5-EXL3` (`--vram-arena-mib 23300 --kv-cache k4v2 --max-context 262144`):

| Test Case | `prompt_tokens` | Prefill (`tok/s`) | Decode (`tok/s`) | Wall (`s`) | Result |
|---|---:|---:|---:|---:|---|
| `200K_single_15pct` | `200,194` | `2,723.7` | `208.8` | `73.57` | **PASS** |
| `200K_single_85pct` | `200,195` | `2,696.6` | `136.8` | `74.57` | **PASS** |
| `252K_single_10pct` | `252,270` | `2,566.2` | `165.0` | `98.41` | **PASS** |
| `252K_single_50pct` | `252,270` | `2,565.6` | `144.8` | `98.43` | **PASS** |
| `252K_single_90pct` | `252,270` | `2,541.1` | `199.8` | `99.37` | **PASS** |
| `252K_version_conflict` *(v2.4 supersedes v1.2)* | `252,310` | `2,544.0` | `131.2` | `100.84` | **PASS** |
| `252K_two_hop` *(cross-document lookup)* | `252,291` | `2,560.9` | `177.0` | `98.61` | **PASS** |

---

## 3. Multi-Turn Prefix Caching & Phase-3B Persistent NVMe Spillover

Re-prefilling a 100K–256K repository context on every session restart wastes tens of seconds. MegaSlot provides a 3-tier prefix cache:
- **L1 (VRAM live context):** zero-copy in-place prefix reuse (`0 ms` when the prompt extends the active turn).
- **L2 (`PrefixRingCache`, host RAM):** stores compact `kvarn-k4v2` KV chunks + `STATETIER` INT8 GDP-H3 recurrent state checkpoints every 256 tokens (`--prefix-ring-gib 24` default; pass `--no-prefix-ring` on tight-RAM hosts).
- **L3 (`--prefix-spill-dir <dir> --prefix-spill-gib 64`, Persistent NVMe):** asynchronously spills evicted KV chunks and recurrent states to NVMe and reloads them automatically after a server restart (`FORMAT_VER=2`).

### Cryptographic Safety Guarantees (Phase-3B Hardening)
- **Full Model + Shard + Settings Fingerprint (`nemochonk_prefix_fp_v2`):** Binds checkpoint shard headers & sampled weight slices, KV mode, `STATETIER` precision, `IDX_INT4`, GDP decay shift, tokenizer, decensor map/strengths, and active LoRA adapter identity into every NVMe spill header.
- **Zero stale cross-model loads:** Upgrading from `Swift-v5` to `Swift-v6` or toggling `--decensor` automatically invalidates mismatched spill files without ever corrupting KV/recurrent states.
- **Corruption & concurrency guards:** 4-lane 64-bit payload checksums on every KV/state file, non-blocking exclusive `.lock` file acquisition (`flock` / `LockFileEx`), and rollback-safe rolling prefix-hash rewind across 256-token boundaries.
