#!/usr/bin/env bash
# Build Caldera (Inkling 2 Mini Blackwell SM120 engine) from source.
# Requirements: Linux x86-64, NVIDIA Blackwell GPU (RTX 5090 / RTX PRO 6000, sm_120),
# CUDA 13+, CMake 3.24+, GCC 13+, Python 3.10+.
#
# Usage:
#   ./scripts/build.sh              # Fast ~60s build (Inkling 2 Mini only)
#   ./scripts/build.sh --all-models # Build all upstream Basalt model adapters
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="inkling2"
if [[ "${1:-}" == "--all-models" ]]; then
  MODELS="all"
fi

echo "==> Configuring Caldera (BASALT_MODELS=${MODELS}, Release, SM120)..."
cmake -S "$ROOT" -B "$ROOT/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS="$MODELS"

echo "==> Compiling bin/basalt and bin/basalt-bench..."
cmake --build "$ROOT/build" -j --target basalt basalt-bench basalt-probe

if command -v python3 >/dev/null 2>&1; then
  echo "==> Done! Binaries ready:"
  ls -lh "$ROOT/bin/basalt" "$ROOT/bin/basalt-bench" 2>/dev/null || ls -lh "$ROOT/build/basalt" "$ROOT/build/basalt-bench"
  echo ""
  echo "Next steps:"
  echo "  1. Install Python API server deps:  pip install -r requirements.txt"
  echo "  2. Download Inkling 2 Mini pack:    hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-MX8.basalt --local-dir models"
  echo "  3. Benchmark Stock vs Caldera:      ./scripts/bench.sh models/Inkling-2-Mini-NVFP4-MX8.basalt"
  echo "  4. Start OpenAI/Anthropic server:   ./scripts/start.sh --model models/Inkling-2-Mini-NVFP4-MX8.basalt --mode solo-fast"
fi
