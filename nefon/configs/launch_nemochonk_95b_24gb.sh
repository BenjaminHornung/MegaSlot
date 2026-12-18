#!/usr/bin/env bash
# Production launcher for NemoChonk-Nano-95B-A7B on AMD RX 7900 XTX (24 GB, gfx1100)
# Profile: warm_k4v2_pure_lru (mirrors nefon/configs/nemochonk_95b_24gb.yaml)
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
NEFON_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_DIR="${MODEL_DIR:-}"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  MODEL_DIR="$1"
  shift
fi

if [[ -z "${MODEL_DIR}" ]]; then
  echo "Usage: $0 <model-dir> [extra nefon-serve flags...]" >&2
  echo "   or: MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview $0 [extra flags...]" >&2
  exit 1
fi

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "Error: model directory does not exist: ${MODEL_DIR}" >&2
  exit 1
fi

NEFON_SERVE_BIN="${NEFON_SERVE_BIN:-${NEFON_ROOT}/build/nefon-serve}"
if [[ ! -x "${NEFON_SERVE_BIN}" ]]; then
  echo "Error: nefon-serve binary not found or not executable: ${NEFON_SERVE_BIN}" >&2
  echo "Set NEFON_SERVE_BIN=/path/to/nefon-serve or build into ${NEFON_ROOT}/build." >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-4470}"
DEVICE_ID="${DEVICE_ID:-0}"
MAX_CONTEXT="${MAX_CONTEXT:-32768}"
MOE_TAIL_SKIP="${MOE_TAIL_SKIP:-}"

# Verified winning warm_k4v2_pure_lru RX 7900 XTX environment
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-1}"
export NEFON_NEMOCHONK_EVICT="${NEFON_NEMOCHONK_EVICT:-pure_lru}"
export NEFON_NEMOCHONK_KV_MODE="${NEFON_NEMOCHONK_KV_MODE:-k4v2}"

CMD=(
  "${NEFON_SERVE_BIN}"
  --model "${MODEL_DIR}"
  --host "${HOST}"
  --port "${PORT}"
  --device "${DEVICE_ID}"
  --max-context "${MAX_CONTEXT}"
  --kv-cache kvarn-k4v2
)

if [[ -n "${MOE_TAIL_SKIP}" ]]; then
  CMD+=(--moe-tail-skip "${MOE_TAIL_SKIP}")
fi

exec "${CMD[@]}" "$@"
