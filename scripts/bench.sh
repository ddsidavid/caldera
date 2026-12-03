#!/usr/bin/env bash
# Reproducible A/B/C public benchmark on a single Blackwell GPU using basalt-bench.
# Compares Stock Baseline (flags OFF) vs Caldera Lossless vs Caldera Fast on the EXACT same .basalt file.
#
# Usage:
#   ./scripts/bench.sh models/Inkling-2-Mini-NVFP4-MX8.basalt [--gpu 0] [--full-vocab]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:-}"
shift || true

GPU="0"
DISABLE_VOCAB_MAP="0"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --full-vocab) DISABLE_VOCAB_MAP="1"; shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
  echo "Usage: ./scripts/bench.sh /path/to/Inkling-2-Mini.basalt [--gpu 0] [--full-vocab]" >&2
  exit 1
fi

BENCH_BIN="$ROOT/bin/basalt-bench"
ENGINE_BIN="$ROOT/bin/basalt"
[[ ! -x "$BENCH_BIN" && -x "$ROOT/build/basalt-bench" ]] && BENCH_BIN="$ROOT/build/basalt-bench"
[[ ! -x "$ENGINE_BIN" && -x "$ROOT/build/basalt" ]] && ENGINE_BIN="$ROOT/build/basalt"

if [[ ! -x "$BENCH_BIN" || ! -x "$ENGINE_BIN" ]]; then
  echo "Error: Build Caldera first with ./scripts/build.sh" >&2
  exit 1
fi

AWQ_FILE="$ROOT/calibration/awq_scales_v4.bin"
[[ ! -f "$AWQ_FILE" ]] && AWQ_FILE="$ROOT/calibration/awq_scales_v3.bin"
VOCAB_MAP="$ROOT/vocab_maps/dflash_latin.bin"
SUFFIX_DICT="${SUFFIX_DICT:-}"

echo "================================================================"
echo " [1/3] STOCK BASELINE (all Caldera optimizations OFF)"
echo "================================================================"
"$BENCH_BIN" --model "$MODEL" --engine "$ENGINE_BIN" --gpu "$GPU" --spec 16 -- --suffix-draft 8

echo ""
echo "================================================================"
echo " [2/3] CALDERA v19 LOSSLESS (strictly bit-faithful kernels)"
echo "================================================================"
env \
  BASALT_PATHB_L2_PIN=1 \
  BASALT_PATHB_DRAFT_SLOPE=0.02 \
  BASALT_PATHB_DFLASH_KV_FP8=1 \
  BASALT_PATHB_HOT_EMBED=1 \
  BASALT_PATHB_SWA_KH32=1 \
  BASALT_PATHB_DYN_SPLIT_KV=1 \
  BASALT_PATHB_FAST_WIDE_COUPLE=1 \
  "$BENCH_BIN" --model "$MODEL" --engine "$ENGINE_BIN" --gpu "$GPU" --spec 16 -- --suffix-draft 8

echo ""
echo "================================================================"
echo " [3/3] CALDERA v19 FAST (locked SM120 TC + wide-grid + precision ladder)"
echo "================================================================"
VOCAB_ENV=()
if [[ "$DISABLE_VOCAB_MAP" == "0" && -f "$VOCAB_MAP" ]]; then
  VOCAB_ENV=(
    "BASALT_PATHB_HEAD_VOCAB_MAP=$VOCAB_MAP"
    "BASALT_PATHB_DFLASH_VOCAB_MAP=$VOCAB_MAP"
  )
else
  VOCAB_ENV=("BASALT_PATHB_FULL_VOCAB=1")
fi
SFX_ENV=()
if [[ -f "$SUFFIX_DICT" ]]; then
  SFX_ENV=("BASALT_PATHB_SUFFIX_DICT=$SUFFIX_DICT")
fi

env \
  BASALT_PATHB_L2_PIN=1 \
  BASALT_PATHB_DRAFT_SLOPE=0.02 \
  BASALT_PATHB_DFLASH_KV_FP8=1 \
  BASALT_PATHB_HOT_EMBED=1 \
  BASALT_PATHB_SWA_KH32=1 \
  BASALT_PATHB_DYN_SPLIT_KV=1 \
  BASALT_PATHB_FAST_WIDE_COUPLE=1 \
  BASALT_PATHB_FUSED_CTRL=2 \
  BASALT_PATHB_CTRL_FP8=1 \
  BASALT_PATHB_AWQ_FILE="$AWQ_FILE" \
  BASALT_PATHB_ATTN_FP8=full \
  BASALT_PATHB_ATTN_FP4=nonfull \
  BASALT_PATHB_ATTN_TC=1 \
  BASALT_PATHB_TC_MIN_ROWS=1 \
  BASALT_PATHB_CODA_FP4=off \
  BASALT_PATHB_HEAD_FP4=1 \
  BASALT_PATHB_HEAD_TC=1 \
  BASALT_PATHB_HEAD_TC_MIN_ROWS=1 \
  BASALT_PATHB_FAST_ARGMAX=1 \
  BASALT_PATHB_WIDE_SOLO=1 \
  BASALT_PATHB_ROUTER="stage65556:dk4:r0.06:kmin2" \
  BASALT_PATHB_CASCADE_FP8_TC=1 \
  BASALT_PATHB_PREFILL_FP8_TC=1 \
  BASALT_PATHB_DENSE_TC_P2=0 \
  BASALT_PATHB_ROUTER_TC=0 \
  BASALT_PATHB_CTRL_TC=0 \
  BASALT_PATHB_PREFILL_FAST=1 \
  "${VOCAB_ENV[@]}" \
  "${SFX_ENV[@]}" \
  "$BENCH_BIN" --model "$MODEL" --engine "$ENGINE_BIN" --gpu "$GPU" --spec 16 -- --suffix-draft 8
