#!/usr/bin/env bash
# Caldera Neutral Head-to-Head Showdown Orchestration Harness (Linux Blackwell sm_120)
#
# Drives Caldera (Default-OFF stock + Optimized), vLLM, SGLang, and llama.cpp sequentially
# on the exact same physical GPU with locked/logged clocks, separate warmup phases,
# cryptographic cold-cache nonces, and the identical compiled C++20 `caldera_arena_driver`.
#
# Usage:
#   ./run_showdown.sh --card pro6000 --engines caldera-stock,caldera-fast,vllm,sglang,llamacpp [options]
#
# Key options:
#   --card pro6000|5090          Target GPU profile (default: pro6000)
#   --engines CSV                Comma-separated engines (default: caldera-stock,caldera-fast,vllm,sglang,llamacpp)
#   --tracks CSV                 Comma-separated tracks or 'all' (default: all)
#                                Tracks: cold_57k,warm_57k_n64,solo_decode,mixed_qos
#   --abba                       Run counterbalanced ABBA engine sequence to eliminate thermal drift
#   --lock-clocks MHZ            Lock GPU SM clock via `nvidia-smi -lgc` (optional, requires root/CAP_SYS_ADMIN)
#   --port PORT                  Loopback server port (default: 8099)
#   --gpu IDX                    CUDA_VISIBLE_DEVICES index (default: 0)
#   --out-dir DIR                Output directory for raw JSON receipts + scoreboard
#   --gpu-hourly-usd RATE        Hourly GPU cost for $/1M-token scoreboard column (default: 1.63)
#   --dry-run                    Print planned commands without launching servers or GPUs
#
# Engine configuration environment variables (override paths/models/flags as needed):
#   CALDERA_ROOT                 Path to Caldera repo (default: ../..)
#   CALDERA_MODEL                Path to Inkling-2-Mini .basalt pack
#   CALDERA_FAST_MODE            start.sh --mode for caldera-fast (default: pro6000-multi64-nvfp4 or solo-fast)
#   VLLM_CMD                     Override full launch command for vLLM server (uses $PORT)
#   VLLM_MODEL                   HF model path for vLLM (default: thinkingmachines/Inkling-2-Mini)
#   SGLANG_CMD                   Override full launch command for SGLang server (uses $PORT)
#   SGLANG_MODEL                 HF model path for SGLang (default: thinkingmachines/Inkling-2-Mini)
#   LLAMACPP_BIN                 Path to llama-server binary (default: llama-server)
#   LLAMACPP_MODEL               Path to GGUF model for llama-server
#   ARENA_DRIVER                 Path to compiled caldera_arena_driver binary

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CALDERA_ROOT="${CALDERA_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ARENA_DRIVER="${ARENA_DRIVER:-$SCRIPT_DIR/build/caldera_arena_driver}"
COMPARE_SCRIPT="$SCRIPT_DIR/compare_showdown.py"

CARD="pro6000"
ENGINES_CSV="caldera-stock,caldera-fast,vllm,sglang,llamacpp"
TRACKS_CSV="all"
ABBA="0"
LOCK_CLOCKS=""
PORT="8099"
GPU_IDX="0"
OUT_DIR=""
GPU_HOURLY_USD="1.63"
DRY_RUN="0"
WARMUP_REQS="3"
HEALTH_TIMEOUT_S="240"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --card) CARD="$2"; shift 2 ;;
    --engines) ENGINES_CSV="$2"; shift 2 ;;
    --tracks) TRACKS_CSV="$2"; shift 2 ;;
    --abba) ABBA="1"; shift 1 ;;
    --lock-clocks) LOCK_CLOCKS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --gpu) GPU_IDX="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --gpu-hourly-usd) GPU_HOURLY_USD="$2"; shift 2 ;;
    --warmup) WARMUP_REQS="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift 1 ;;
    -h|--help)
      sed -n '2,36p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (use --help)" >&2
      exit 2
      ;;
  esac
done

TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/results/showdown_${CARD}_${TIMESTAMP}}"
mkdir -p "$OUT_DIR"

if [[ "$CARD" == "5090" ]]; then
  CALDERA_FAST_MODE="${CALDERA_FAST_MODE:-solo-fast}"
  DEFAULT_CONC="16"
  DEFAULT_QOS_FG="8"
  TARGET_MAX_CTX="${TARGET_MAX_CTX:-65536}"
  LLAMACPP_NP="${LLAMACPP_NP:-2}"
  LLAMACPP_SLOT_CTX="${LLAMACPP_SLOT_CTX:-65536}"
else
  CALDERA_FAST_MODE="${CALDERA_FAST_MODE:-pro6000-multi64-nvfp4}"
  DEFAULT_CONC="64"
  DEFAULT_QOS_FG="16"
  TARGET_MAX_CTX="${TARGET_MAX_CTX:-131072}"
  LLAMACPP_NP="${LLAMACPP_NP:-8}"
  LLAMACPP_SLOT_CTX="${LLAMACPP_SLOT_CTX:-65536}"
fi
LLAMACPP_TOTAL_CTX="${LLAMACPP_TOTAL_CTX:-$((LLAMACPP_SLOT_CTX * LLAMACPP_NP))}"

if [[ "$TRACKS_CSV" == "all" ]]; then
  TRACKS_CSV="cold_57k,warm_57k_n64,solo_decode,mixed_qos"
fi

IFS=',' read -r -a ENGINES <<< "$ENGINES_CSV"
IFS=',' read -r -a TRACKS <<< "$TRACKS_CSV"

if [[ "$ABBA" == "1" && "${#ENGINES[@]}" -gt 1 ]]; then
  # Counterbalanced ABBA order: forward pass then reverse pass
  REV_ENGINES=()
  for (( idx=${#ENGINES[@]}-1; idx>=0; idx-- )); do
    REV_ENGINES+=("${ENGINES[$idx]}")
  done
  ENGINES=("${ENGINES[@]}" "${REV_ENGINES[@]}")
fi

# Build caldera_arena_driver automatically if missing or wrong host arch (e.g. synced macOS build/)
ensure_driver() {
  if [[ -x "$ARENA_DRIVER" ]] && "$ARENA_DRIVER" --help >/dev/null 2>&1; then
    return 0
  fi
  echo "[arena] Building caldera_arena_driver (Release)..."
  rm -rf "$SCRIPT_DIR/build"
  cmake -S "$SCRIPT_DIR" -B "$SCRIPT_DIR/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$SCRIPT_DIR/build" -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
}

# Capture static silicon & host topology telemetry (Anti-Gaming Rule #8)
capture_hardware_telemetry() {
  local hw_file="$OUT_DIR/hardware_telemetry.txt"
  {
    echo "timestamp_utc=$TIMESTAMP"
    echo "card_profile=$CARD"
    echo "gpu_index=$GPU_IDX"
    echo "uname=$(uname -a)"
    if command -v lscpu >/dev/null 2>&1; then
      lscpu | grep -E 'Model name|Socket|NUMA|CPU\(s\):' || true
    elif command -v sysctl >/dev/null 2>&1; then
      sysctl -n machdep.cpu.brand_string 2>/dev/null || true
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo "--- nvidia-smi ---"
      nvidia-smi -i "$GPU_IDX" --query-gpu=name,uuid,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pstate --format=csv
    else
      echo "nvidia-smi: unavailable (non-GPU host)"
    fi
  } > "$hw_file"
  echo "[arena] Hardware telemetry saved -> $hw_file"
}

CLOCKS_LOCKED="0"
lock_gpu_clocks() {
  if [[ -z "$LOCK_CLOCKS" || "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[arena] Locking GPU $GPU_IDX SM clocks to ${LOCK_CLOCKS} MHz..."
    nvidia-smi -i "$GPU_IDX" -pm 1 || true
    if nvidia-smi -i "$GPU_IDX" -lgc "${LOCK_CLOCKS},${LOCK_CLOCKS}"; then
      CLOCKS_LOCKED="1"
    else
      echo "[arena] WARNING: failed to lock SM clocks (continuing with logged clocks)" >&2
    fi
  fi
}

unlock_gpu_clocks() {
  if [[ "$CLOCKS_LOCKED" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -i "$GPU_IDX" -rgc || true
  fi
}

ACTIVE_SERVER_PID=""
ACTIVE_TELEM_PID=""

port_is_listening() {
  if curl -fsS --max-time 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || \
     curl -fsS --max-time 1 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc==0 else 1)" "$PORT" 2>/dev/null
    return $?
  fi
  return 1
}

assert_port_free() {
  if port_is_listening; then
    echo "[arena] ERROR: 127.0.0.1:${PORT} is ALREADY listening before server launch (orphan process?)" >&2
    return 1
  fi
  return 0
}

stop_active_processes() {
  if [[ -n "$ACTIVE_TELEM_PID" ]]; then
    kill "$ACTIVE_TELEM_PID" 2>/dev/null || true
    wait "$ACTIVE_TELEM_PID" 2>/dev/null || true
    ACTIVE_TELEM_PID=""
  fi
  if [[ -n "$ACTIVE_SERVER_PID" ]]; then
    # Kill the entire process group (negative PGID from setsid) so child GPU workers never orphan!
    kill -TERM -- "-$ACTIVE_SERVER_PID" 2>/dev/null || kill -TERM "$ACTIVE_SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 -- "-$ACTIVE_SERVER_PID" 2>/dev/null && ! kill -0 "$ACTIVE_SERVER_PID" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 -- "-$ACTIVE_SERVER_PID" 2>/dev/null || kill -0 "$ACTIVE_SERVER_PID" 2>/dev/null; then
      kill -KILL -- "-$ACTIVE_SERVER_PID" 2>/dev/null || kill -KILL "$ACTIVE_SERVER_PID" 2>/dev/null || true
    fi
    wait "$ACTIVE_SERVER_PID" 2>/dev/null || true
    ACTIVE_SERVER_PID=""
    for _ in $(seq 1 30); do
      if ! port_is_listening; then
        break
      fi
      sleep 0.5
    done
  fi
}

cleanup() {
  stop_active_processes
  unlock_gpu_clocks
}
trap cleanup EXIT

start_gpu_logger() {
  local log_csv="$1"
  if [[ "$DRY_RUN" == "1" ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  nvidia-smi -i "$GPU_IDX" \
    --query-gpu=timestamp,clocks.current.sm,clocks.current.mem,power.draw,temperature.gpu,memory.used,utilization.gpu \
    --format=csv -l 1 > "$log_csv" 2>/dev/null &
  ACTIVE_TELEM_PID="$!"
}

wait_for_server_health() {
  local base_url="http://127.0.0.1:${PORT}"
  local t0
  t0="$(date +%s)"
  while true; do
    if [[ -n "$ACTIVE_SERVER_PID" ]] && ! kill -0 "$ACTIVE_SERVER_PID" 2>/dev/null; then
      echo "[arena] ERROR: server process exited prematurely!" >&2
      return 1
    fi
    if curl -fsS --max-time 2 "${base_url}/health" >/dev/null 2>&1 || \
       curl -fsS --max-time 2 "${base_url}/v1/models" >/dev/null 2>&1; then
      local dt=$(( $(date +%s) - t0 ))
      echo "[arena] Server ready at ${base_url} in ${dt}s"
      return 0
    fi
    if (( $(date +%s) - t0 >= HEALTH_TIMEOUT_S )); then
      echo "[arena] ERROR: server health timeout after ${HEALTH_TIMEOUT_S}s" >&2
      return 1
    fi
    sleep 1
  done
}

# Build launch command for each engine
build_engine_cmd() {
  local engine="$1"
  case "$engine" in
    caldera-stock)
      local model="${CALDERA_MODEL:-$CALDERA_ROOT/models/Inkling-2-Mini-NVFP4-MX8.basalt}"
      echo "CUDA_VISIBLE_DEVICES=$GPU_IDX \"$CALDERA_ROOT/scripts/start.sh\" --model \"$model\" --mode stock --max-context $TARGET_MAX_CTX --host 127.0.0.1 --port $PORT --gpu 0"
      ;;
    caldera-fast)
      local model="${CALDERA_MODEL:-$CALDERA_ROOT/models/Inkling-2-Mini-NVFP4-MX8.basalt}"
      echo "CUDA_VISIBLE_DEVICES=$GPU_IDX \"$CALDERA_ROOT/scripts/start.sh\" --model \"$model\" --mode \"$CALDERA_FAST_MODE\" --max-context $TARGET_MAX_CTX --canonical-tools --host 127.0.0.1 --port $PORT --gpu 0"
      ;;
    vllm)
      if [[ -n "${VLLM_CMD:-}" ]]; then
        echo "CUDA_VISIBLE_DEVICES=$GPU_IDX PORT=$PORT $VLLM_CMD"
      else
        local model="${VLLM_MODEL:-thinkingmachines/Inkling-2-Mini}"
        echo "CUDA_VISIBLE_DEVICES=$GPU_IDX vllm serve \"$model\" --host 127.0.0.1 --port $PORT --enable-prefix-caching --gpu-memory-utilization 0.92"
      fi
      ;;
    sglang)
      if [[ -n "${SGLANG_CMD:-}" ]]; then
        echo "CUDA_VISIBLE_DEVICES=$GPU_IDX PORT=$PORT $SGLANG_CMD"
      else
        local model="${SGLANG_MODEL:-thinkingmachines/Inkling-2-Mini}"
        echo "CUDA_VISIBLE_DEVICES=$GPU_IDX python3 -m sglang.launch_server --model-path \"$model\" --host 127.0.0.1 --port $PORT --mem-fraction-static 0.90"
      fi
      ;;
    llamacpp)
      local bin="${LLAMACPP_BIN:-llama-server}"
      local model="${LLAMACPP_MODEL:-$CALDERA_ROOT/models/Inkling-2-Mini.gguf}"
      echo "CUDA_VISIBLE_DEVICES=$GPU_IDX \"$bin\" -m \"$model\" --host 127.0.0.1 --port $PORT -ngl 999 -fa on -kvu -np $LLAMACPP_NP -c $LLAMACPP_TOTAL_CTX"
      ;;
    *)
      echo "Unsupported engine: $engine" >&2
      return 1
      ;;
  esac
}

model_name_for_engine() {
  local engine="$1"
  case "$engine" in
    caldera-*) echo "${CALDERA_MODEL_NAME:-inkling-2-mini}" ;;
    vllm)      echo "${VLLM_MODEL:-thinkingmachines/Inkling-2-Mini}" ;;
    sglang)    echo "${SGLANG_MODEL:-thinkingmachines/Inkling-2-Mini}" ;;
    llamacpp)  echo "${LLAMACPP_MODEL_NAME:-inkling-2-mini}" ;;
    *)         echo "inkling-2-mini" ;;
  esac
}

run_track() {
  local engine_tag="$1"
  local model_name="$2"
  local track="$3"
  local out_json="$OUT_DIR/${engine_tag}/${track}.json"
  local base_url="http://127.0.0.1:${PORT}"

  local args=(
    "$ARENA_DRIVER"
    --url "$base_url"
    --endpoint "/v1/chat/completions"
    --model "$model_name"
    --label "${engine_tag}/${track}"
    --output "$out_json"
  )

  case "$track" in
    cold_57k)
      args+=(--mode cold --concurrency 1 --requests 5 --prompt-tokens 57484 --num-tools 138 --max-tokens 16 --temperature 0.0)
      ;;
    warm_57k_n64)
      args+=(--mode warm --concurrency "$DEFAULT_CONC" --requests "$DEFAULT_CONC" --shared-prefix-tokens 57484 --prompt-tokens 57500 --num-tools 138 --max-tokens 128 --temperature 0.6)
      ;;
    solo_decode)
      args+=(--mode warm --concurrency 1 --requests 8 --prompt-tokens 256 --shared-prefix-tokens 128 --max-tokens 256 --temperature 0.0)
      ;;
    mixed_qos)
      args+=(--mode mixed-qos --fg-concurrency "$DEFAULT_QOS_FG" --shared-prefix-tokens 40000 --prompt-tokens 40064 --max-tokens 256 --temperature 0.6 --bg-cold-prompt synthetic --bg-cold-tokens 48635 --bg-max-tokens 16 --bg-delay-ms 1000)
      ;;
    *)
      echo "[arena] ERROR: unknown track '$track'" >&2
      return 1
      ;;
  esac

  echo "[arena] Running track: ${engine_tag} :: ${track}"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  DRY-RUN: ${args[*]}"
    return 0
  fi
  "${args[@]}"
}

echo "================================================================"
echo " Caldera Neutral Head-to-Head Showdown Harness"
echo " Card: $CARD  Engines: ${ENGINES[*]}  Tracks: ${TRACKS[*]}"
echo " Output: $OUT_DIR"
echo "================================================================"

if [[ "$DRY_RUN" == "0" ]]; then
  ensure_driver
fi
capture_hardware_telemetry
lock_gpu_clocks

PASS_IDX=0
for engine in "${ENGINES[@]}"; do
  PASS_IDX=$((PASS_IDX + 1))
  engine_tag="$engine"
  if [[ "$ABBA" == "1" ]]; then
    engine_tag="${engine}_pass${PASS_IDX}"
  fi
  mkdir -p "$OUT_DIR/$engine_tag"
  launch_cmd="$(build_engine_cmd "$engine")"
  model_name="$(model_name_for_engine "$engine")"

  echo ""
  echo ">>> Engine [$PASS_IDX/${#ENGINES[@]}]: $engine_tag"
  echo "    Launch: $launch_cmd"

  if [[ "$DRY_RUN" == "1" ]]; then
    for track in "${TRACKS[@]}"; do
      run_track "$engine_tag" "$model_name" "$track"
    done
    continue
  fi

  if ! assert_port_free; then
    echo "[arena] Aborting $engine_tag: port $PORT is already occupied!" >&2
    exit 1
  fi

  start_gpu_logger "$OUT_DIR/$engine_tag/gpu_telemetry.csv"
  if command -v setsid >/dev/null 2>&1; then
    setsid bash -c "$launch_cmd" > "$OUT_DIR/$engine_tag/server.log" 2>&1 &
  else
    python3 -c 'import os, sys; os.setsid(); os.execvp("bash", ["bash", "-c", sys.argv[1]])' "$launch_cmd" > "$OUT_DIR/$engine_tag/server.log" 2>&1 &
  fi
  ACTIVE_SERVER_PID="$!"

  if ! wait_for_server_health; then
    echo "[arena] Skipping tracks for $engine_tag due to server startup failure (see $OUT_DIR/$engine_tag/server.log)" >&2
    stop_active_processes
    continue
  fi

  # Explicit separated warmup phase (Anti-Gaming Rule #9)
  if (( WARMUP_REQS > 0 )); then
    echo "[arena] Running ${WARMUP_REQS}-request isolated warmup for ${engine_tag}..."
    "$ARENA_DRIVER" \
      --url "http://127.0.0.1:${PORT}" \
      --model "$model_name" \
      --label "${engine_tag}/warmup" \
      --mode warm --concurrency 1 --requests 1 --warmup "$WARMUP_REQS" \
      --prompt-tokens 64 --max-tokens 16 \
      --output "$OUT_DIR/$engine_tag/_warmup.json" >/dev/null || true
  fi

  for track in "${TRACKS[@]}"; do
    run_track "$engine_tag" "$model_name" "$track" || echo "[arena] WARNING: track $track failed for $engine_tag" >&2
  done

  stop_active_processes
  sleep 2
done

if [[ "$DRY_RUN" == "0" && -f "$COMPARE_SCRIPT" ]]; then
  echo ""
  echo "[arena] Compiling Markdown & JSON scoreboard..."
  python3 "$COMPARE_SCRIPT" \
    --results-dir "$OUT_DIR" \
    --gpu-hourly-usd "$GPU_HOURLY_USD" \
    --out-md "$OUT_DIR/scoreboard.md" \
    --out-json "$OUT_DIR/scoreboard.json"
  echo "[arena] Scoreboard written to:"
  echo "  - $OUT_DIR/scoreboard.md"
  echo "  - $OUT_DIR/scoreboard.json"
fi
