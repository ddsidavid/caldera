# Caldera — Blackwell (`sm_120`) Serving Engine for Inkling-2-Mini

Caldera is an open-source Blackwell (`sm_120`: RTX 5090 & RTX PRO 6000) fork of [Basalt](https://github.com/jesdga95/basalt) built to push [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B looped MoE, 48 visits per forward pass) as close to the GDDR7 hardware roofline as possible—for both solo coding agents and 64-user long-context serving.

Every optimization is opt-in behind runtime flags. With all flags **OFF**, Caldera reproduces upstream Stock Basalt `0.6.0` **164 / 164 bitwise identically** on HumanEval+.

![Caldera v20 9-Metric Engine Battle Map](docs/caldera_v20_showdown_card.png)

---

## 9-Minute Hand-Sketched Whiteboard Film: How We Built Caldera

Walk through how LLM inference works on Blackwell silicon, every wall we hit on the way to 1,001 tok/s solo and 64-user 57.5K serving, and the real negative results we threw away:

[![Watch the 9-Minute Project Caldera Whiteboard Film](docs/caldera_whiteboard_video_thumb.png)](https://github.com/ddsidavid/caldera/releases/download/v20.0/project-caldera-whiteboard-2026-12-02.mp4)

> **[Download / Watch Full 1080p Whiteboard Film (9 min, MP4 — hosted on the `v20.0` Release)](https://github.com/ddsidavid/caldera/releases/download/v20.0/project-caldera-whiteboard-2026-12-02.mp4)**


---

## Neutral 5-Way Showdown on One RTX PRO 6000 Blackwell (96 GB)

All engines ran sequentially on the exact same 96 GB RTX PRO 6000 GPU (clean memory reset between runs) using the same Inkling-2-Mini weights and the same neutral compiled C++ streaming client (`tools/arena/`) measuring real client-side wall clock:

### 1. 64 Simultaneous Users @ 57.5K Context with 138 Tools
| Engine | Completed | Total Wall Time | Startup Delay (TTFT p50) | Per-User Speed (p50) | Median Token Gap | End-to-End Throughput | Delivered Text |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Caldera v20 (Native C++ Server)** | **64 / 64** | **6.30 s** | **3.17 s** | **43.6 tok/s** | **47.4 ms** | **1,292.3 tok/s** | **4.5 KB/s** |
| **vLLM Nightly + DSpark** | 64 / 64 | 9.33 s | 5.57 s | 39.9 tok/s | 71.8 ms | 878.5 tok/s | 3.5 KB/s |
| **Stock Basalt 0.6.0** | 64 / 64 | 20.28 s | 4.64 s | 8.9 tok/s | 1.3 ms *(12.4 s max stall)* | 403.0 tok/s | 1.4 KB/s |
| **llama.cpp (Blackwell CUDA)** | 0 / 64 | Timed out (180 s) | — | — | — | — | — |

*Caldera v20 finishes all 64 users **48% faster than vLLM + DSpark** (1.75× faster TTFT, 1.51× smoother token pacing) and **3.22× faster than Stock Basalt** (4.90× faster per user, 19.3× lower max stall).*

### 2. Cold 57.5K-Token Tool Prompt (0% Cache)
| Engine | Completed | Cold Startup (TTFT p50) | Decode Speed (p50) | Total Wall Time (3 runs) |
|---|---:|---:|---:|---:|
| **Caldera v20 (Native C++ Server)** | **3 / 3** | **2.75 s** | **517.5 tok/s** | **8.31 s** |
| **Stock Basalt 0.6.0** | 3 / 3 | 2.70 s | 420.9 tok/s | 8.21 s |
| **vLLM Nightly + DSpark** | 3 / 3 | 4.45 s | 344.7 tok/s | 13.47 s |
| **llama.cpp (Blackwell CUDA)** | 3 / 3 | 20.94 s | 113.4 tok/s | 63.12 s |

*1.62× faster cold prefill & 1.50× faster decode than vLLM + DSpark; 7.61× faster cold prefill & 4.56× faster decode than llama.cpp.*

### 3. Single-User Coding, Long-Context Capacity & Mixed-Load Resilience
- **Solo Coding (Docker-Graded HumanEval+ 164, PRO 6000):** **1,001.0 tok/s @ 144 / 164 (87.8%)** — **+26.3% faster** and **+3 more passing tasks** than Stock Basalt (`792.8 tok/s @ 141 / 164`). On short 256-token chat: **461.0 tok/s** (**1.54× faster** than vLLM + DSpark, **3.91× faster** than llama.cpp).
- **Warm 64-User Burst TTFT (57.5K, NVFP4 KV):** **490.8 ms median** (`64/64` OK, `1,805.7 tok/s` aggregate).
- **32 × 256K Unique Contexts on ONE 96 GB GPU:** Fits all **32 dedicated 256K slots** (8.39M live unique KV tokens) in **95.5 / 97.9 GB** with **100% of experts resident in VRAM (0% RAM spill)**.
- **64 × 162K Multi-Turn Users on ONE 96 GB GPU:** Fits cleanly in **66.2 GB VRAM** with **1.45 s** warm burst TTFT (`0` errors, `0` OOM).
- **Mixed-Load Stress (8 active streaming users hit by a sudden 48.6K cold prompt):** Caldera v20 kept interactive TTFT at **374.5 ms** with **21 events/s minimum** during the burst (never stalling to zero), whereas vLLM + DSpark spiked to **3,071 ms TTFT** and dropped to **0 events/s** during the burst (llama.cpp spiked to **13,373 ms** and **0 events/s**).
- **Multi-GPU Scaling:** Includes a zero-dependency C++ prefix-aware router (`tools/router/`) verified live at 100% cache affinity and 0.133 ms health probes for linear 2×–8× scaling on PCIe Blackwell rigs.

![Caldera v20 TTFT & GDDR7 Memory Bandwidth Scaling](docs/caldera_v20_bandwidth_card.png)

> **Honest Scope & Notes:**
> - **SGLang 1.0:** Tested on the exact same GPU; SGLang 1.0 currently supports Inkling 1 but failed to load the Inkling-2 Loop model config.
> - **Specialization:** Caldera is purpose-built for Inkling-2-Mini on Blackwell (`sm_120`: RTX 5090 / RTX PRO 6000). For multi-model fleets or H100/B200 clusters, vLLM and SGLang remain the right general tools.
> - **Mixed-load tail note:** SplitFuse interactive mode keeps 95% of tokens during a 48.6K cold attack at **23.6 ms median / 63.6 ms p95**, though thinking-budget splitting on short 256-token replies still introduces a visible phase-2 pause under burst load.

---

## What Worked vs. What We Turned Off (Real Silicon Ablations)

Every optimization was isolated individually on real Blackwell silicon; anything that regressed speed or quality stayed **OFF**:
- **Kept ON:** Zero-copy shared-prefix memory stealing, async checkpoint ring, bucketed prefill CUDA graphs, zero-spill memory planner, fused Blackwell prefill kernels (`>21K tok/s`), multi-user Tensor Core routing + warp-specialized paged attention (`+10.5%` @ 64 users), grammar-aware & tree-branch speculative drafting, native C++20 `epoll`/SSE2 HTTP server (`src/program/http_cpp/`), and the C++ prefix-sticky multi-GPU router (`tools/router/`).
- **Kept OFF (negative results):** 1D TMA expert eviction hint (`-51%` slower solo on PRO 6000), alternative 4-bit decode TC paths (`14–23%` slower at 64 users), 512-row batch bucket expansion (`+496 MB` VRAM, net slower than 320-row buckets), row-local router kernel (`+0.91 ms/window` solo), and online Hadamard rotation on sliding-window V cache (dropped strict tool-calling accuracy from `14/14` to `13/14`).

---

## Quick Start (RTX 5090 / RTX PRO 6000 Blackwell, CUDA 13.0+)

```bash
# Build native Blackwell engine + C++ HTTP server + multi-GPU router + neutral arena client
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Launch with verified presets (default-off stock baseline vs. Caldera v20 presets)
./scripts/start.sh --preset stock     --model /path/to/inkling-2-mini.basalt
./scripts/start.sh --preset fast      --model /path/to/inkling-2-mini.basalt
./scripts/start.sh --preset dense64   --model /path/to/inkling-2-mini.basalt
```

## License & Upstream Attribution

Caldera is forked from [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo under the [MIT License](LICENSE). All upstream copyrights and license terms are preserved.
