# `caldera-http-cpp` — Caldera Stage B Native C++20 HTTP/SSE Host Server

Zero-dependency C++20 HTTP/1.1 + SSE serving frontend for Caldera / Basalt Inkling-2, designed to eliminate Python's GIL, `_prep_lock`, Jinja2 template thrash, single-thread BPE serialization, and stdin/stdout pipe overhead on the hot `/v1/chat/completions` and `/v1/completions` serving paths.

## Architecture Highlights

- **Multi-Reactor `kqueue`/`epoll` HTTP/1.1 + SSE Server** ([http_server.cpp](src/http_server.cpp)): Non-blocking I/O reactors (`kqueue` on macOS, `epoll` on Linux), chunked & `Content-Length` transfer decoding, `Expect: 100-continue`, keep-alive, CORS, bearer/x-api-key auth, immediate EOF → `BSTOP` cancellation, and transparent HTTP/SSE reverse-proxy fallback ([python_fallback.cpp](src/python_fallback.cpp)) for exotic routes (`/v1/responses`, `/v1/messages`, `/api-monitor`, vision/video/documents, `logprobs`, `logit_bias`).
- **SIMD-Accelerated Arena JSON + `RawToolsCache`** ([json.cpp](src/json.cpp)): Zero-copy NEON/SSE2 RFC 8259 parser with bracket-skip fast path for cached MCP `tools` arrays (`138` tools skipped in microseconds without building DOM nodes).
- **Native C++ Inkling-2 Template Renderer & Output Parser** ([inkling2_template.cpp](src/inkling2_template.cpp), [inkling2_parser.cpp](src/inkling2_parser.cpp)): Byte-for-byte parity with `inkling2_chat_template.jinja` and `serve/models/inkling2.py` (including reasoning effort, `<|content_thinking|>`, canonical MCP tool ordering, literal special-token `PlainSpan` protection, native & XML `<invoke>` tool-call parsing, `CodeTracker`, and valid-JSON closure on truncated calls).
- **Parallel C++ BPE Pool + 16-Shard Single-Flight Prefix-Block Cache** ([bpe_tokenizer.cpp](src/bpe_tokenizer.cpp)): Exact Basalt BPE + Unicode 16.0 Inkling-2 pre-tokenizer (`pretok_inkling2_fast` LUT fast path), mathematically-exact Rule A/B 16 KiB deterministic block slicing, single-flight coalescing (`64× -> 1×` on shared prefixes), zero-lock `thread_local` 16K-slot L1 piece memo, and persistent deadlock-free work-stealing `ThreadPool`.
- **Dual Runtime Bridges** ([runtime_bridge.cpp](src/runtime_bridge.cpp), [uds_proxy.cpp](src/uds_proxy.cpp)):
  1. `InProcessRingBridge` (`libcaldera_http_cpp.a`): Zero-copy `shared_ptr<const HeldPrompt>`, O(L/64) hashed `PMATCH`, batched `BGEN_MULTI`, and lock-free `SpscRing<TokenChunk, 512>` streaming directly from `Runtime::batch_round`.
  2. `UdsBinaryBridge` / `UdsBinaryServer`: Optional binary-framed Unix domain socket transport (16-byte LE headers + raw `int32_t[]` token IDs).

## Build, Test & Benchmark (Local CPU)

```bash
# 1. Configure & compile (Release -O3, zero external deps)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j10

# 2. Run C++ unit tests (JSON, detokenizer, pretok exactness, real 200K BPE parallel cache, UDS, HTTP)
./build/caldera_unit_tests ./testdata/inkling2_tokenizer

# 3. Run byte-exact wire parity suite against caldera-v19 Python serve/ (22 test suites)
python3 tests/test_parity.py

# 4. Run 64-way concurrent loopback HTTP/SSE stress benchmarks (real 200K BPE + 0 ms GPU mock engine)
./build/caldera_bench_stress
```

## Measured Local Verification Results (Apple Silicon, 14 threads, Real 200,058-Vocab Inkling-2 BPE)

| Gate / Suite | Workload | Target | Measured Result | Status |
|---|---|---|---|---|
| **C++ Unit Tests** | JSON, UTF-8/Stop, `pretok` exactness, 16-thread 200K BPE (`0` mismatches), UDS, HTTP | 100% pass | **All passed** | **PASS** |
| **Wire Parity Suite** | `inkling2_golden.json` (all cases byte-exact), `test_inkling2_dialect.py`, `test_inkling2_calls.py`, `test_raw_api.py`, SSE disconnect cleanup, Python fallback proxy | 100% pass | **22/22 passed** | **PASS** |
| **Gate 1a: Cold 65.6K Single** | 138 MCP tools + prose/code (`65,609` tok, `257.1 KB`, 0% all caches) | `< 150–250 ms` | **`2.54 ms` p50** | **PASS** |
| **Gate 1b: Cold 109.5K Real Repo** | 138 MCP tools + real C++/Python repo source (`109,491` tok, `270.7 KB`, 0% all caches) | `< 150–250 ms` | **`2.55 ms`** | **PASS** |
| **Gate 2: Warm 65.6K N=64 Burst** | 64 concurrent HTTP requests sharing `65.6K` prefix (`16.07 MB` body) | `p50 < 40 ms`, `p95 < 80 ms` | **`p50 = 22.84 ms`**, **`p95 = 23.92 ms`** (`64/64 ok`) | **PASS** |
| **Gate 3: Warm 132.2K N=64 Burst** | `49.5K` shared + `82.7K` unique/user (`37.01 MB` body, `5.3M` fresh tokens) | `p50 < 250 ms`, `p95 < 450 ms` | **`p50 = 91.93 ms`**, **`p95 = 93.76 ms`** (`64/64 ok`) | **PASS** |
| **Gate 4a: SSE Ceiling (`win=1`)** | `N=64 × 1,024 tok` (`65,536` individual SSE JSON events over TCP) | `> 25K tok/s`, `< 5%` core | **`2,409,379 tok/s`**, **`0.44%`** per-reactor-core @ 15K tok/s | **PASS** |
| **Gate 4b: SSE Ceiling (`win=8`)** | `N=64 × 1,024 tok` (`8,320` batched SSE JSON events over TCP) | `> 25K tok/s`, `< 5%` core | **`6,156,482 tok/s`**, **`0.14%`** per-reactor-core @ 15K tok/s | **PASS** |

See [INTEGRATION_PLAN.md](INTEGRATION_PLAN.md) for the exact ~85 LOC drop-in `git diff` blueprint for `caldera-v19`.
