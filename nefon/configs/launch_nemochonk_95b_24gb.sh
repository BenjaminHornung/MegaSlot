#!/usr/bin/env bash
# Production launcher for NemoChonk-Nano-95B-A7B on AMD RX 7900 XTX (24 GB, gfx1100)
# Profile: warm_k4v2_pure_lru (mirrors configs/nemochonk_95b_24gb.yaml)
#
# Usage:
#   ./launch_nemochonk_95b_24gb.sh /path/to/NemoChonk-Nano-95B-A7B-Preview
#   MODEL_DIR=/path/to/model ./launch_nemochonk_95b_24gb.sh --moe-tail-skip 0.15
#
# Max-speed mode:
#   Pass `--moe-tail-skip 0.15` (or set `MOE_TAIL_SKIP=0.15`) to skip low-weight
#   cold VRAM misses (weight < 0.15) when >= 4 experts hit in Tier-0 VRAM.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEGASLOT_ROOT="${MEGASLOT_ROOT:-${NEFON_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}}"
NEFON_ROOT="${MEGASLOT_ROOT}"

MODEL_DIR="${MODEL_DIR:-}"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  MODEL_DIR="$1"
  shift
fi

if [[ -z "${MODEL_DIR}" ]]; then
  echo "Usage: $0 <model-dir> [extra megaslot-serve / nefon-serve flags...]" >&2
  echo "   or: MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview $0 [extra flags...]" >&2
  exit 1
fi

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "Error: model directory does not exist: ${MODEL_DIR}" >&2
  exit 1
fi

MEGASLOT_SERVE_BIN="${MEGASLOT_SERVE_BIN:-${NEFON_SERVE_BIN:-}}"
if [[ -z "${MEGASLOT_SERVE_BIN}" ]]; then
  if [[ -x "${MEGASLOT_ROOT}/build/megaslot-serve" ]]; then
    MEGASLOT_SERVE_BIN="${MEGASLOT_ROOT}/build/megaslot-serve"
  else
    MEGASLOT_SERVE_BIN="${MEGASLOT_ROOT}/build/nefon-serve"
  fi
fi
if [[ ! -x "${MEGASLOT_SERVE_BIN}" ]]; then
  echo "Error: megaslot-serve/nefon-serve binary not found or not executable: ${MEGASLOT_SERVE_BIN}" >&2
  echo "Set MEGASLOT_SERVE_BIN=/path/to/megaslot-serve (or legacy NEFON_SERVE_BIN) or build into ${MEGASLOT_ROOT}/build." >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-4470}"
DEVICE_ID="${DEVICE_ID:-0}"
MAX_CONTEXT="${MAX_CONTEXT:-32768}"
MOE_TAIL_SKIP="${MOE_TAIL_SKIP:-}"

# Verified Weg-1 Champion RX 7900 XTX 24 GB environment (77.8 mean / 78.6 warm / 82.2 max tok/s, +0.0 pp vs MXFP8 exact on 60-item gate, 3K/6K needles PASS)
# Override any variable in the caller env (e.g. NEFON_NEMOCHONK_Q4_TRUNK=0 NEFON_NEMOCHONK_PSR_CAP=0 for 100% MXFP8 exact;
# MEGASLOT_NEMOCHONK_* takes precedence over the legacy NEFON_* spelling).
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-1}"
# Only export ENABLE_MTP if explicitly set by the caller so CLI --mtp is not silently overridden.
if [[ -n "${MEGASLOT_NEMOCHONK_ENABLE_MTP+x}" ]]; then
  export MEGASLOT_NEMOCHONK_ENABLE_MTP
elif [[ -n "${NEFON_NEMOCHONK_ENABLE_MTP+x}" ]]; then
  export NEFON_NEMOCHONK_ENABLE_MTP
fi
export NEFON_NEMOCHONK_Q4_TRUNK="${NEFON_NEMOCHONK_Q4_TRUNK:-1}"
export NEFON_NEMOCHONK_PSR_PROTECT="${NEFON_NEMOCHONK_PSR_PROTECT:-1}"
export NEFON_NEMOCHONK_PSR_CAP="${NEFON_NEMOCHONK_PSR_CAP:-strict0}"
export NEFON_NEMOCHONK_BELADY_EVICT="${NEFON_NEMOCHONK_BELADY_EVICT:-1}"
export NEFON_NEMOCHONK_CPU_MISS_CAP="${NEFON_NEMOCHONK_CPU_MISS_CAP:-0}"
export NEFON_NEMOCHONK_ASYNC_CPU_DISPATCH="${NEFON_NEMOCHONK_ASYNC_CPU_DISPATCH:-0}"
export NEFON_NEMOCHONK_PIN_MMAP="${NEFON_NEMOCHONK_PIN_MMAP:-sync}"
export NEFON_NEMOCHONK_KV_MODE="${NEFON_NEMOCHONK_KV_MODE:-k4v2}"

CMD=(
  "${MEGASLOT_SERVE_BIN}"
  --model "${MODEL_DIR}"
  --host "${HOST}"
  --port "${PORT}"
  --device "${DEVICE_ID}"
  --max-context "${MAX_CONTEXT}"
  --kv-cache kvarn-k4v2
  --no-ngram-draft
)

if [[ -n "${MOE_TAIL_SKIP}" ]]; then
  CMD+=(--moe-tail-skip "${MOE_TAIL_SKIP}")
fi

exec "${CMD[@]}" "$@"
