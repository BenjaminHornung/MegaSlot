# CLI & Environment Flags Reference

`megaslot-serve` (and backward-compatible `nefon-serve`) uses a unified CLI across all four model families (`NemoChonk-95B`, `Qwen4-35B`, `Qwen3.8-176B`, `Inkling-2-Mini`).

Environment variables accept **`MEGASLOT_*`** as the primary prefix and transparently fall back to **`NEFON_*`** (`MEGASLOT_*` always wins when both are set).

---

## 1. Core Server & Memory Flags

| Flag | Default | Description |
|---|---|---|
| `--model`, `-m <dir>` | *(required)* | Model directory (auto-detects NemoChonk EXL3/MXFP4, Qwen4 EXL3, Qwen3.8 176B GGUF, or Inkling-2) |
| `--host <addr>` | `127.0.0.1` | HTTP bind address (`0.0.0.0` for LAN) |
| `--port <port>` | `8902` | HTTP listen port |
| `--model-id <name>` | *(from dir)* | Model ID reported by `/v1/models` and `/health` |
| `--device <id>` | `0` | GPU ordinal inside visible CUDA/HIP devices |
| `--vram-arena-mib <MiB>` | `24256` | Static GPU arena size (`23300` recommended for NemoChonk-95B on 24 GB; `30720` on 32 GB) |
| `--kv-cache <mode>` | `int8` | KV format: `int8`, `kvarn-k4v2` / `k4v2` (recommended for 256K), or `kvarn-k4v4` / `k4v4` |
| `--max-context <tok>` | `0` (auto) | Max context length (`262144` enables Phase-4A host-mapped DSA KV + WHT-128 INT4 indexer) |
| `--dsa-kv-host` / `--no-dsa-kv-host` | *(auto)* | Force-enable or disable Phase-4A host-mapped DSA KV |
| `--moe-ram-gib <GiB>` | *(auto)* | Host RAM budget for 3-tier VRAM/RAM/NVMe MoE offload (e.g. `48` for official `59 GiB` MXFP4 NemoChonk Base or 176B GGUF) |
| `--default-max-tokens <tok>` | `4096` | Default `max_tokens` when omitted by client |

---

## 2. Speculative Decoding (`TurboChip`) & `.clm` Sidecar Flags

| Flag | Default | Description |
|---|---|---|
| `--mtp` | *(off)* | Enable bundled MTP speculative head (`FastMTP-v5-208` on `Swift-v5`, native MTP on Qwen4) |
| `--draft-k <1..5>` | `5` | Max neural MTP draft tokens per round (`3` recommended for NemoChonk-95B) |
| `--verify-k-max <1..6>` | *(auto)* | Max total speculative tokens verified per step (`6` = `M=7` verify graph for suffix/`.clm` bursts) |
| `--no-ngram-draft` | *(enabled)* | Disable in-session n-gram/suffix drafting (useful for pure `FastMTP` A/B benchmarks) |
| `--clm-path <file.clm>` | *(off)* | Read/write persistent L1 `.clm` suffix table (`NFCLM01` format, auto-enables `--clm-spec`) |
| `--clm-cold-path <file.clm>` | *(off)* | Optional read-only L0 cold `.clm` starter table |
| `--clm-spec` / `--no-clm-spec` | *(auto)* | Explicitly enable/disable `.clm` speculative proposals |
| `--dfly2 <path.hfd>` / `--dflash2 <dir>` | *(off)* | Qwen4 / Inkling-2 external drafter checkpoints |

---

## 3. Prefix Cache, Thinking Budgets & Runtime Adapters

| Flag | Default | Description |
|---|---|---|
| `--prefix-ring-gib <GiB>` | `24` | Host-RAM prefix cache ring size (`--no-prefix-ring` to disable) |
| `--prefix-spill-dir <dir>` | *(off)* | Persistent L3 NVMe prefix spillover directory (mutually exclusive with `--prefix-ring-file`) |
| `--prefix-spill-gib <GiB>` | `64` | Disk budget for `--prefix-spill-dir` |
| `--think-budget <tok>` | `-1` (off) | Hard cap on `[THINK]` / `<think>` tokens before smoothly closing into the answer (`256` tokens always reserved for answer) |
| `--think-budget-from-effort` | *(off)* | Derives a think cap from `reasoning_effort` (`minimal` 1/8, `low` 1/4, `medium` 1/2, `high` 3/4 of `max_tokens`) |
| `--decensor <map.safetensors>` | *(off)* | Opt-in conditional runtime steering map (`nemochonk_decensor_map.safetensors`, `288 KiB` VRAM) |
| `--decensor-strength <0..10>` | `1.0` | Global steering scale (override per phase with `--decensor-think-strength` / `--decensor-answer-strength`) |
| `--lora <dir>` / `--lora-scale <f>` | *(off)* | PEFT LoRA adapter (Qwen4 QSA/Shared-Expert) |
| `--lora-runtime <name=dir[:scale]>` | *(off)* | NemoChonk phase-gated runtime LoRA registry |
| `--prefill-profile <name>` | `default` | Qwen4 PHOTON preset: `default`, `lossless`, `photon-dsa`, `photon-dsa-fast` |
| `--max-batch <1..8>` | `1` | Continuous batching slots (Qwen4 / Inkling-2) |

---

## 4. Key Runtime Environment Variables (`MEGASLOT_*` / `NEFON_*`)

Run `./megaslot-serve` to see active non-default flags printed cleanly at startup (`[settings] 239 MEGASLOT_*/NEFON_* flags registered`).

| Variable (`MEGASLOT_*` or `NEFON_*`) | Default | Purpose |
|---|---|---|
| `MEGASLOT_HIP_NONTEMPORAL_W` | `1` | RDNA3 `gfx1100` `slc+dlc` MALL-bypass nontemporal weight loads (`+4.2%` `M=1` speedup, `9/9` silicon-proven wins) |
| `MEGASLOT_HIP_NONTEMPORAL_MAX_M` | `7` | Max verify `M` using nontemporal weight loads |
| `MEGASLOT_NEMOCHONK_INGRAPH_MTP_KV` | `1` | Keeps MTP KV update inside the HIP/CUDA verify graph (`+15%` MTP throughput) |
| `MEGASLOT_NEMOCHONK_MTP_CHAIN_K` | `1` | FastMTP chain step depth inside speculative verify |
| `MEGASLOT_NEMOCHONK_IDX_INT4` | *(auto)* | WHT-128 INT4 DSA indexer quantization (`1` = `1.84×` faster 64K prefill, `-135 MiB` VRAM) |
| `MEGASLOT_NEMOCHONK_KV_HOST` | *(auto)* | Zero-copy pinned host-mapped DSA KV (`1` auto-enabled for `> 64K` context) |
| `MEGASLOT_NEMOCHONK_EVICT_PLANNER` | `1` | Enable online `EVICT` cost-based speculative draft planner (supports `k=0` fallback on prose) |
