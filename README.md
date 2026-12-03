# Caldera — Blackwell (`sm_120`) Serving Engine for Inkling-2-Mini

**Caldera** is an open-source NVIDIA Blackwell (`sm_120`: RTX 5090 & RTX PRO 6000) fork of [Basalt](https://github.com/jesdga95/basalt) built to push [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B looped MoE, 48 visits per forward pass) as close to the GDDR7 hardware roofline as possible—for both solo coding agents and 64-user long-context serving.

Every optimization is opt-in behind runtime flags. With all flags **OFF** (`--mode stock`), Caldera reproduces upstream Stock Basalt `0.6.0` **164 / 164 bitwise identically** on HumanEval+.

![Caldera 5-Way Same-GPU Showdown](docs/caldera_v20_showdown_card.png)

---

## 9-Minute Hand-Sketched Whiteboard Film: How We Built Caldera

Walk through how LLM inference works on Blackwell silicon, every wall we hit on the way to 1,001 tok/s solo and 64-user 57.5K serving, and the real negative results we threw away:

[![Watch the 9-Minute Caldera Whiteboard Film](docs/caldera_whiteboard_video_thumb.png)](https://github.com/ddsidavid/caldera/releases/download/v20.0/project-caldera-whiteboard-2026-12-02.mp4)

> **[Watch / Download Full 1080p Whiteboard Film (9 min, MP4 — hosted on Releases)](https://github.com/ddsidavid/caldera/releases/download/v20.0/project-caldera-whiteboard-2026-12-02.mp4)**

---

## Reproduce in 5 Minutes (RTX 5090 / RTX PRO 6000 Blackwell)

**Requirements:** Linux x86-64, NVIDIA Blackwell GPU (`sm_120`: RTX 5090 or RTX PRO 6000), CUDA 13.0+, CMake 3.24+, GCC 13+, Python 3.10+.

```bash
# 1. Clone Caldera
git clone https://github.com/ddsidavid/caldera.git
cd caldera

# 2. Build the Blackwell engine (~60s, Inkling-2-Mini target)
./scripts/build.sh

# 3. Install Python API server dependencies (or use the native C++20 HTTP server below)
pip install -r requirements.txt

# 4. Download the quantized Inkling-2-Mini Basalt pack
hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-MX8.basalt --local-dir models

# 5. Run the apples-to-apples Stock vs. Caldera benchmark on your own GPU
./scripts/bench.sh models/Inkling-2-Mini-NVFP4-MX8.basalt
```

### Launch an OpenAI & Anthropic-Compatible Server

```bash
# Upstream Stock Basalt 0.6.0 baseline (all Caldera optimizations OFF — 164/164 bit-exact)
./scripts/start.sh --model models/Inkling-2-Mini-NVFP4-MX8.basalt --mode stock

# Single-user max speed + quality (1,001 tok/s @ 144/164 HumanEval+ on PRO 6000 / RTX 5090)
./scripts/start.sh --model models/Inkling-2-Mini-NVFP4-MX8.basalt --mode solo-fast

# 64 simultaneous users @ 57.5K–162K context via the native C++20 epoll HTTP/SSE server
./scripts/start.sh --model models/Inkling-2-Mini-NVFP4-MX8.basalt --mode pro6000-multi64-nvfp4-cpp

# 32 dedicated 100%-unique 256K contexts on ONE 96 GB GPU (0% expert RAM spill)
./scripts/start.sh --model models/Inkling-2-Mini-NVFP4-MX8.basalt --mode pro6000-multi32-256k
```

### Optional: Build the Standalone C++ Multi-GPU Router & Neutral Arena Benchmark Client

```bash
# Prefix-sticky multi-GPU router (linear 2x-8x PCIe scaling across Blackwell GPUs)
cmake -S tools/router -B tools/router/build -DCMAKE_BUILD_TYPE=Release && cmake --build tools/router/build -j

# Neutral compiled C++ SSE showdown client (used for the 5-way comparison below)
cmake -S tools/arena -B tools/arena/build -DCMAKE_BUILD_TYPE=Release && cmake --build tools/arena/build -j
```

---

## Neutral 5-Way Showdown on One RTX PRO 6000 Blackwell (96 GB)

All engines ran sequentially on the exact same 96 GB RTX PRO 6000 GPU (clean memory reset between runs) using identical Inkling-2-Mini weights and the same neutral compiled C++ streaming client (`tools/arena/`) measuring real client-side wall clock:

### 1. 64 Simultaneous Users @ 57.5K Context with 138 Tools
| Engine | Completed | Total Wall Time | Startup Delay (TTFT p50) | Per-User Speed (p50) | Median Token Gap | End-to-End Throughput | Delivered Text |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Caldera (Native C++ Server)** | **64 / 64** | **6.30 s** | **3.17 s** | **43.6 tok/s** | **47.4 ms** | **1,292.3 tok/s** | **4.5 KB/s** |
| **vLLM Nightly + DSpark** | 64 / 64 | 9.33 s | 5.57 s | 39.9 tok/s | 71.8 ms | 878.5 tok/s | 3.5 KB/s |
| **Stock Basalt 0.6.0** | 64 / 64 | 20.28 s | 4.64 s | 8.9 tok/s | 1.3 ms *(12.4 s max stall)* | 403.0 tok/s | 1.4 KB/s |
| **llama.cpp (Blackwell CUDA)** | 0 / 64 | Timed out (180 s) | — | — | — | — | — |

*Caldera finishes all 64 users **48% faster than vLLM + DSpark** (1.75× faster TTFT, 1.51× smoother token pacing) and **3.22× faster than Stock Basalt** (4.90× faster per user, 19.3× lower max stall). On longer steady-state 64-user 57.5K generation with 4-bit KV, Caldera sustains up to **78.7 tok/s/user** (**5,037 tok/s** steady aggregate in 27.3 GB VRAM) and **490.8 ms** warm burst TTFT.*

### 2. Cold 57.5K-Token Tool Prompt (0% Cache)
| Engine | Completed | Cold Startup (TTFT p50) | Decode Speed (p50) | Total Wall Time (3 runs) |
|---|---:|---:|---:|---:|
| **Caldera (Native C++ Server)** | **3 / 3** | **2.75 s** | **517.5 tok/s** | **8.31 s** |
| **Stock Basalt 0.6.0** | 3 / 3 | 2.70 s | 420.9 tok/s | 8.21 s |
| **vLLM Nightly + DSpark** | 3 / 3 | 4.45 s | 344.7 tok/s | 13.47 s |
| **llama.cpp (Blackwell CUDA)** | 3 / 3 | 20.94 s | 113.4 tok/s | 63.12 s |

*1.62× faster cold prefill & 1.50× faster decode than vLLM + DSpark; 7.61× faster cold prefill & 4.56× faster decode than llama.cpp.*

### 3. Single-User Coding, Long-Context Capacity & Mixed-Load Resilience
- **Solo Coding (Docker-Graded HumanEval+ 164, PRO 6000):** **1,001.0 tok/s @ 144 / 164 (87.8%)** — **+26.3% faster** and **+3 more passing tasks** than Stock Basalt (`792.8 tok/s @ 141 / 164`). On short 256-token chat: **461.0 tok/s** (**1.54× faster** than vLLM + DSpark, **3.91× faster** than llama.cpp).
- **Warm 64-User Burst TTFT (57.5K, NVFP4 KV):** **490.8 ms median** (`64/64` OK, `1,805.7 tok/s` aggregate).
- **32 × 256K Unique Contexts on ONE 96 GB GPU:** Fits all **32 dedicated 256K slots** (8.39M live unique KV tokens) in **95.5 / 97.9 GB** with **100% of experts resident in VRAM (0% RAM spill)**.
- **64 × 162K Multi-Turn Users on ONE 96 GB GPU:** Fits cleanly in **66.2 GB VRAM** at **64.1 tok/s/user** with **1.45 s** warm burst TTFT (`0` errors, `0` OOM).
- **Mixed-Load Stress (8 active streaming users hit by a sudden 48.6K cold prompt):** Caldera kept interactive TTFT at **374.5 ms** with **21 events/s minimum** during the burst (never stalling to zero), whereas vLLM + DSpark spiked to **3,071 ms TTFT** and dropped to **0 events/s** during the burst (llama.cpp spiked to **13,373 ms** and **0 events/s**).
- **Multi-GPU Scaling:** Standalone zero-dependency C++ prefix-aware router (`tools/router/`) verified live at 100% cache affinity and 0.133 ms health probes for linear 2×–8× scaling on PCIe Blackwell rigs.

![Caldera TTFT & GDDR7 Memory Bandwidth Scaling](docs/caldera_v20_bandwidth_card.png)

> **Honest Scope & Notes:**
> - **SGLang 1.0:** Tested on the exact same GPU; SGLang 1.0 currently supports Inkling 1 but failed to load the Inkling-2 Loop model config.
> - **Specialization:** Caldera is purpose-built for Inkling-2-Mini on Blackwell (`sm_120`: RTX 5090 / RTX PRO 6000). For multi-model fleets or H100/B200 clusters, vLLM and SGLang remain the right general tools.
> - **Mixed-load tail note:** SplitFuse interactive mode keeps 95% of tokens during a 48.6K cold attack at **23.6 ms median / 63.6 ms p95**, though thinking-budget splitting on short 256-token replies still introduces a visible phase-2 pause under burst load.

---

## What Worked vs. What We Turned Off (Real Silicon Ablations)

Every optimization was isolated individually on real Blackwell silicon; anything that regressed speed or quality stayed **OFF**:
- **Kept ON:** Zero-copy shared-prefix memory stealing, async checkpoint ring, bucketed prefill CUDA graphs, zero-spill memory planner, fused Blackwell prefill kernels (`>21K tok/s`), multi-user Tensor Core routing + warp-specialized paged attention (`+10.5%` @ 64 users), grammar-aware & tree-branch speculative drafting, native C++20 `epoll`/SSE2 HTTP server (`src/program/http_cpp/`), and the C++ prefix-sticky multi-GPU router (`tools/router/`).
- **Kept OFF (negative results):** 1D TMA expert eviction hint (`-51%` slower solo on PRO 6000), alternative 4-bit decode TC paths (`14–23%` slower at 64 users), 512-row batch bucket expansion (`+496 MB` VRAM, net slower than 320-row buckets), row-local router kernel (`+0.91 ms/window` solo), and online Hadamard rotation on sliding-window V cache (dropped strict tool-calling accuracy from `14/14` to `13/14`).

## License & Upstream Attribution

Caldera is forked from [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo under the [MIT License](LICENSE). All upstream copyrights and license terms are preserved.
