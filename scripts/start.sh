#!/usr/bin/env bash
# Turnkey OpenAI + Anthropic-compatible server launcher for Caldera on NVIDIA Blackwell (sm_120).
#
# Usage:
#   ./scripts/start.sh --model models/Inkling-2-Mini-NVFP4-MX8.basalt [options]
#
# Modes (--mode):
#   solo-fast             (default) Single-user max speed + quality (144/164 HE+, 164/164 det, RTX 5090 / PRO 6000)
#   solo-lossless                   Single-user strictly lossless kernels (RTX 5090 32GB or PRO 6000 96GB)
#   stock                           Upstream baseline (all Caldera optimizations OFF, 164/164 bitwise == Basalt 0.6.0)
#   pro6000-multi8                  8 concurrent 262K slots on 1x RTX PRO 6000 96GB (FP8 KV)
#   pro6000-multi16                 16 concurrent 262K slots on 1x RTX PRO 6000 96GB (FP8 KV)
#   pro6000-multi25                 25 concurrent 131K slots on 1x RTX PRO 6000 96GB (FP8 KV)
#   pro6000-multi32-256k            32 concurrent 100% unique 256K slots on 1x RTX PRO 6000 96GB (NVFP4 KV + SWA NVFP4)
#   pro6000-multi32-fp8             32 concurrent 262K slots, FP8 KV + shared-prefix cascade + v19 SM120 TC + MCP guard
#   pro6000-multi64-nvfp4           64 concurrent 262K slots, NVFP4 KV + SWA NVFP4 + zero-copy prefix + v19 TC + MCP guard
#   pro6000-multi64-nvfp4-cpp       64 concurrent 262K slots via native C++20 --http-cpp server + Waves 1-4 + MCP guard
#   pro6000-multi32-fp8-tier2       Alias for pro6000-multi32-fp8 (v19 SM120 TC enabled by default)
#   pro6000-multi64-nvfp4-tier2     Alias for pro6000-multi64-nvfp4 (v19 SM120 TC enabled by default)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL=""
MODE="solo-fast"
HOST="127.0.0.1"
PORT="8080"
CONTEXT=""
KV=""
SPEC="16"
SUFFIX_DRAFT="8"
GPU="0"
DISABLE_VOCAB_MAP="0"
DISABLE_SUFFIX_DICT="0"
DISABLE_MCP_GUARD="0"
ENABLE_CANONICAL_TOOLS="0"
ENABLE_TIER2_ATTN="0"
USE_HTTP_CPP="0"
QOS_MODE=""
ALIAS="inkling-2-mini"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --alias) ALIAS="$2"; shift 2 ;;
    --max-context) CONTEXT="$2"; shift 2 ;;
    --kv) KV="$2"; shift 2 ;;
    --spec) SPEC="$2"; shift 2 ;;
    --suffix-draft) SUFFIX_DRAFT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --full-vocab) DISABLE_VOCAB_MAP="1"; shift 1 ;;
    --no-suffix-dict) DISABLE_SUFFIX_DICT="1"; shift 1 ;;
    --no-mcp-guard) DISABLE_MCP_GUARD="1"; shift 1 ;;
    --canonical-tools) ENABLE_CANONICAL_TOOLS="1"; shift 1 ;;
    --tier2-attn) ENABLE_TIER2_ATTN="1"; shift 1 ;;
    --http-cpp) USE_HTTP_CPP="1"; shift 1 ;;
    --qos-mode) QOS_MODE="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,21p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (run with --help)" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "Error: --model PATH.basalt is required." >&2
  echo "Example: ./scripts/start.sh --model models/Inkling-2-Mini-NVFP4-MX8.basalt --mode solo-fast" >&2
  exit 1
fi

BASALT_BIN="$ROOT/bin/basalt"
if [[ ! -x "$BASALT_BIN" && -x "$ROOT/build/basalt" ]]; then
  BASALT_BIN="$ROOT/build/basalt"
fi
if [[ ! -x "$BASALT_BIN" ]]; then
  echo "Error: Caldera binary not found. Run ./scripts/build.sh first." >&2
  exit 1
fi

AWQ_FILE="$ROOT/calibration/awq_scales_v4.bin"
if [[ ! -f "$AWQ_FILE" ]]; then
  AWQ_FILE="$ROOT/calibration/awq_scales_v3.bin"
fi
VOCAB_MAP="$ROOT/vocab_maps/dflash_latin.bin"
SUFFIX_DICT="${SUFFIX_DICT:-}"

enable_lossless_flags() {
  export BASALT_PATHB_L2_PIN=1
  export BASALT_PATHB_DRAFT_SLOPE=0.02
  export BASALT_PATHB_DFLASH_KV_FP8=1
  export BASALT_PATHB_HOT_EMBED=1
  export BASALT_PATHB_SWA_KH32=1
  export BASALT_PATHB_DYN_SPLIT_KV=1
  export BASALT_PATHB_FAST_WIDE_COUPLE=1
}

enable_fast_flags() {
  enable_lossless_flags
  export BASALT_PATHB_FUSED_CTRL=2
  export BASALT_PATHB_CTRL_FP8=1
  export BASALT_PATHB_AWQ_FILE="$AWQ_FILE"
  export BASALT_PATHB_ATTN_FP8=full
  export BASALT_PATHB_ATTN_FP4=nonfull
  export BASALT_PATHB_ATTN_TC=1
  export BASALT_PATHB_TC_MIN_ROWS=1
  export BASALT_PATHB_CODA_FP4=off
  export BASALT_PATHB_HEAD_FP4=1
  export BASALT_PATHB_HEAD_TC=1
  export BASALT_PATHB_HEAD_TC_MIN_ROWS=1
  export BASALT_PATHB_FAST_ARGMAX=1
  export BASALT_PATHB_WIDE_SOLO=1
  export BASALT_PATHB_ROUTER="stage65556:dk4:r0.06:kmin2"
  export BASALT_PATHB_CASCADE_FP8_TC=1
  export BASALT_PATHB_PREFILL_FP8_TC=1
  export BASALT_PATHB_DENSE_TC_P2=0
  export BASALT_PATHB_ROUTER_TC=0
  export BASALT_PATHB_CTRL_TC=0
  export BASALT_PATHB_MOE_FP4_TC_V2=0
  export BASALT_PATHB_MOE_TMA_EVICT=0
  export BASALT_PATHB_SWA_V_WHT=0
  export BASALT_PATHB_BATCH_ROWS_512=0
  export BASALT_PATHB_PREFILL_FAST=1
  # Verified v20 Blackwell Engine winners (Waves 1-3):
  export BASALT_PATHB_VMM_STEAL=1
  export BASALT_PATHB_ASYNC_CKPT_RING=1
  export BASALT_PATHB_PREFILL_GRAPH_BUCKET=1
  export BASALT_PATHB_BACK2BACK_PREFILL=1
  export BASALT_PATHB_ZERO_SPILL_PLAN=1
  export BASALT_PATHB_PREFILL_FUSE=1
  export BASALT_PATHB_PREFILL_DENSE_TC=1
  export BASALT_PATHB_PREFILL_MOE_V2=1
  export BASALT_PATHB_PREFILL_ATTN_SWA_FP8=1
  export BASALT_PATHB_PREFILL_ATTN_BN64=1
  export BASALT_PATHB_DFLASH_GRAMMAR=1
  export BASALT_PATHB_GRAMMAR_FORCED_SPAN=1
  export BASALT_PATHB_DFLASH_BATCH_TOP16=1
  export BASALT_PATHB_DFLASH_TAIL_LSE=1
  if [[ "$DISABLE_VOCAB_MAP" == "0" && -f "$VOCAB_MAP" ]]; then
    export BASALT_PATHB_HEAD_VOCAB_MAP="$VOCAB_MAP"
    export BASALT_PATHB_DFLASH_VOCAB_MAP="$VOCAB_MAP"
  else
    export BASALT_PATHB_FULL_VOCAB=1
  fi
  if [[ "$DISABLE_SUFFIX_DICT" == "0" && -f "$SUFFIX_DICT" ]]; then
    export BASALT_PATHB_SUFFIX_DICT="$SUFFIX_DICT"
  fi
}

enable_multi_v19_flags() {
  enable_fast_flags
  export BASALT_PATHB_ROUTER_TC=2
  export BASALT_PATHB_ATTN_PGRID_WS=1
  export BASALT_PATHB_CASCADE_ATTN=1
  export BASALT_PATHB_SKIP_PARK_SHARED=1
  export BASALT_PATHB_ZEROCOPY_KV=1
  export BASALT_PATHB_BATCH_PREFILL=1
  export BASALT_PATHB_BATCH_PREFILL_GRAPH=1
  export BASALT_PATHB_BATCH_BUCKETS=1
  export BASALT_PATHB_LAZY_TURN_CKPT=1
  export BASALT_PATHB_LAZY_CKPT_GAP=2048
  export BASALT_PATHB_PREFILL_CHUNK=4096
}

enable_tier2_attn_flags() {
  export BASALT_PATHB_CASCADE_FP8_TC=1
  export BASALT_PATHB_PREFILL_FP8_TC=1
  export BASALT_PATHB_DENSE_TC_P2=0
  export BASALT_PATHB_ROUTER_TC=0
  export BASALT_PATHB_CTRL_TC=0
  export BASALT_PATHB_MOE_FP4_TC=0
}

EXTRA_ARGS=()
case "$MODE" in
  stock)
    KV="${KV:-fp16}"
    CONTEXT="${CONTEXT:-32768}"
    EXTRA_ARGS=(--max-context "$CONTEXT")
    ;;
  solo-lossless)
    enable_lossless_flags
    KV="${KV:-fp16}"
    CONTEXT="${CONTEXT:-32768}"
    EXTRA_ARGS=(--max-context "$CONTEXT" --prompt-cache 16 --prompt-cache-root 2048)
    ;;
  solo-fast)
    enable_fast_flags
    export BASALT_PATHB_TREE_SPEC=1
    KV="${KV:-fp16}"
    CONTEXT="${CONTEXT:-32768}"
    EXTRA_ARGS=(--max-context "$CONTEXT" --prompt-cache 16 --prompt-cache-root 2048)
    ;;
  pro6000-multi8)
    enable_multi_v19_flags
    export BASALT_PATHB_SWA_KV_NVFP4=0
    KV="${KV:-fp8}"
    CONTEXT="${CONTEXT:-262144}"
    EXTRA_ARGS=(--parallel 8 --no-kv-pool --max-context "$CONTEXT" --prompt-cache 16 --prompt-cache-root 2048 --conversation-cache-mib 0)
    ;;
  pro6000-multi16)
    enable_multi_v19_flags
    export BASALT_PATHB_SWA_KV_NVFP4=0
    KV="${KV:-fp8}"
    CONTEXT="${CONTEXT:-262144}"
    EXTRA_ARGS=(--parallel 16 --no-kv-pool --max-context "$CONTEXT" --prompt-cache 16 --prompt-cache-root 2048 --conversation-cache-mib 0)
    ;;
  pro6000-multi25)
    enable_multi_v19_flags
    export BASALT_PATHB_SWA_KV_NVFP4=0
    KV="${KV:-fp8}"
    CONTEXT="${CONTEXT:-131072}"
    EXTRA_ARGS=(--parallel 25 --no-kv-pool --max-context "$CONTEXT" --prompt-cache 16 --prompt-cache-root 2048 --conversation-cache-mib 0)
    ;;
  pro6000-multi32-256k)
    enable_multi_v19_flags
    export BASALT_PATHB_CODA_FP4=all
    export BASALT_PATHB_SWA_KV_NVFP4=1
    KV="${KV:-nvfp4}"
    CONTEXT="${CONTEXT:-262144}"
    EXTRA_ARGS=(--parallel 32 --no-kv-pool --max-context "$CONTEXT" --prompt-cache 16 --prompt-cache-root 2048 --conversation-cache-mib 0 --mcp-guard)
    ;;
  pro6000-multi32-fp8|pro6000-multi32-fp8-tier2)
    enable_multi_v19_flags
    export BASALT_PATHB_SWA_KV_NVFP4=0
    KV="${KV:-fp8}"
    CONTEXT="${CONTEXT:-262144}"
    EXTRA_ARGS=(--parallel 32 --max-context "$CONTEXT" --mcp-guard)
    ;;
  pro6000-multi64-nvfp4|pro6000-multi64-nvfp4-tier2)
    enable_multi_v19_flags
    export BASALT_PATHB_SWA_KV_NVFP4=1
    KV="${KV:-nvfp4}"
    CONTEXT="${CONTEXT:-262144}"
    EXTRA_ARGS=(--parallel 64 --max-context "$CONTEXT" --mcp-guard)
    ;;
  pro6000-multi64-nvfp4-cpp)
    enable_multi_v19_flags
    export BASALT_PATHB_SWA_KV_NVFP4=1
    USE_HTTP_CPP="1"
    KV="${KV:-nvfp4}"
    CONTEXT="${CONTEXT:-262144}"
    EXTRA_ARGS=(--batch 64 --max-context "$CONTEXT" --mcp-guard)
    ;;
  *)
    echo "Unknown mode: $MODE (use: stock | solo-lossless | solo-fast | pro6000-multi8 | pro6000-multi16 | pro6000-multi25 | pro6000-multi32-256k | pro6000-multi32-fp8 | pro6000-multi64-nvfp4 | pro6000-multi64-nvfp4-cpp)" >&2
    exit 1
    ;;
esac

if [[ "$ENABLE_TIER2_ATTN" == "1" ]]; then
  enable_tier2_attn_flags
fi

if [[ "$QOS_MODE" == "interactive-slo" ]]; then
  export BASALT_PATHB_SPLITFUSE=1
fi

if [[ "$ENABLE_CANONICAL_TOOLS" == "1" ]]; then
  EXTRA_ARGS+=(--canonical-tools)
fi

if [[ "$DISABLE_MCP_GUARD" == "1" ]]; then
  FILTERED_ARGS=()
  for a in "${EXTRA_ARGS[@]}"; do
    [[ "$a" == "--mcp-guard" ]] && continue
    FILTERED_ARGS+=("$a")
  done
  EXTRA_ARGS=("${FILTERED_ARGS[@]}")
fi

echo "==> Starting Caldera (mode=${MODE}, http_cpp=${USE_HTTP_CPP}, gpu=${GPU}, kv=${KV}, ctx=${CONTEXT}) on http://${HOST}:${PORT}"
cd "$ROOT"
if [[ "$USE_HTTP_CPP" == "1" ]]; then
  CPP_ARGS=()
  for a in "${EXTRA_ARGS[@]}"; do
    if [[ "$a" == "--parallel" ]]; then CPP_ARGS+=(--batch)
    elif [[ "$a" == "--no-kv-pool" ]]; then CPP_ARGS+=(--kv-pool off)
    else CPP_ARGS+=("$a")
    fi
  done
  if [[ -n "$QOS_MODE" ]]; then
    CPP_ARGS+=(--qos-mode "$QOS_MODE")
  fi
  exec "$BASALT_BIN" \
    --model "$MODEL" \
    --http-cpp --http-host "$HOST" --http-port "$PORT" \
    --alias "$ALIAS" \
    --gpu "$GPU" \
    --kv "$KV" \
    --spec "$SPEC" \
    --suffix-draft "$SUFFIX_DRAFT" \
    "${CPP_ARGS[@]}"
fi
exec python3 -m serve.server \
  --engine-bin "$BASALT_BIN" \
  --model "$MODEL" \
  --alias "$ALIAS" \
  --gpu "$GPU" \
  --host "$HOST" \
  --port "$PORT" \
  --kv "$KV" \
  --spec "$SPEC" \
  --suffix-draft "$SUFFIX_DRAFT" \
  "${EXTRA_ARGS[@]}"
