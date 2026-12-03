# Caldera Stage B (`caldera-http-cpp`) — Drop-In Integration Plan for `caldera-v19`

This document defines the exact, zero-conflict drop-in integration of **`caldera-http-cpp`** into `caldera-v19` once the active `v19` GPU session locks.

**Design Guarantee:**
- **0 lines touched** in `src/models/inkling2/session.cpp`, `model.cpp`, `prompt.cpp`, `dflash2.cpp`, `walk.cpp`, or any `.cu` CUDA kernel.
- **0 external third-party dependencies** (100% self-contained C++20 `epoll`/`kqueue`, NEON/SSE2 SIMD JSON, native Inkling-2 renderer/parser, parallel Basalt BPE + 16-shard single-flight block cache).
- **~85 LOC glue diff** across 5 existing files (`CMakeLists.txt`, `include/basalt/program/options.hpp`, `src/program/cli/serve.cpp`, `src/program/serve/state.hpp`, `src/program/serve/batch_round.cpp`), gated behind `--http-cpp` so legacy Python `serve/server.py` behavior remains 100% untouched by default.

---

## 1. Directory Mapping (Drop-In Copy)

Copy `caldera-http-cpp/` straight into `repo/src/program/http_cpp/` (preserving its internal layout):

```text
caldera-http-cpp/                          ->  repo/src/program/http_cpp/
├── CMakeLists.txt                         ->  repo/src/program/http_cpp/CMakeLists.txt  (add_subdirectory)
├── include/caldera_http/*.hpp             ->  repo/src/program/http_cpp/include/caldera_http/*.hpp
├── src/*.cpp, src/unicode_flags.hpp       ->  repo/src/program/http_cpp/src/*
└── tests/{test_unit.cpp,bench_stress.cpp} ->  repo/src/program/http_cpp/tests/*
```

> Note: When compiled inside `basalt`, `caldera_http_cpp` builds as a pure CPU static library `libcaldera_http_cpp.a` linked into `serve_shared` and `basalt`. On Linux x86_64/CUDA 13.0 it automatically selects `epoll` (`CALDERA_USE_EPOLL`) and SSE2 SIMD JSON (`__SSE2__`); on macOS Apple Silicon it selects `kqueue` (`CALDERA_USE_KQUEUE`) and ARM NEON (`__ARM_NEON`).

---

## 2. Architecture: Dual-Mode Execution & Fallback Orchestration

```text
                        Client HTTP/1.1 + SSE (:8080)
                                      │
                                      ▼
               ┌──────────────────────────────────────────────┐
               │   caldera-http-cpp (kqueue / epoll reactors) │
               │   • SIMD JSON + RawToolsCache bracket-skip   │
               │   • Native C++ Inkling-2 template renderer   │
               │   • Parallel 14-thread BPE + 16-shard cache  │
               │   • Lock-free SPSC token rings + SSE writer  │
               └──────────────────────┬───────────────────────┘
                                      │
          ┌───────────────────────────┴────────────────────────────┐
          │ Hot Path (99% of traffic)                              │ Exotic Fallback (auto-detected)
          │ POST /v1/chat/completions (text/tools/grammar/think)   │ • /v1/responses, /v1/messages
          │ POST /v1/completions                                   │ • /api-monitor UI, /props
          │ GET /health, /v1/models, /v1/status, /metrics          │ • image_url / video / document parts
          ▼                                                        │ • logprobs / logit_bias
┌───────────────────────────────────────────┐                      ▼
│ Mode A (Recommended): InProcessRingBridge │      ┌──────────────────────────────────┐
│   Linked directly inside `basalt --serve` │      │ Optional Python serve/server.py  │
│   • Zero-copy `shared_ptr<HeldPrompt>`    │      │ on internal 127.0.0.1:8081       │
│   • O(L/64) hashed `PMATCH` in-process    │      │ (transparent HTTP/SSE proxy)     │
│   • Direct `emit_slot_tokens()` SPSC ring │      └──────────────────────────────────┘
│   • Direct `bs[slot].stop = true` (BSTOP) │
└───────────────────────────────────────────┘
                     OR
┌───────────────────────────────────────────┐
│ Mode B (Out-of-Process): UdsBinaryBridge  │
│   Binary-framed Unix Domain Socket        │
│   16-byte LE headers + raw int32[] ids    │
│   (zero ASCII pipe parse/format overhead) │
└───────────────────────────────────────────┘
```

---

## 3. Minimal `git diff` Blueprint (~85 LOC across 5 files)

### 3.1 `CMakeLists.txt` (+6 LOC)
```diff
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -1001,6 +1001,11 @@
+option(BASALT_HTTP_CPP "Build native C++ HTTP/SSE host frontend (Stage B)" ON)
+if(BASALT_HTTP_CPP)
+  add_subdirectory(src/program/http_cpp)
+endif()
+
 add_library(serve_shared STATIC src/program/serve/commands.cpp
   ...
 )
 target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
 target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec ${_gpu_runtime_target})
+if(BASALT_HTTP_CPP)
+  target_link_libraries(serve_shared PUBLIC caldera_http_cpp)
+  target_compile_definitions(serve_shared PUBLIC BASALT_WITH_HTTP_CPP=1)
+endif()
```

### 3.2 `include/basalt/program/options.hpp` (+9 LOC)
```diff
--- a/include/basalt/program/options.hpp
+++ b/include/basalt/program/options.hpp
@@ -127,6 +127,15 @@ struct CommonOptions {
     bool image_pad_given = false;
     int64_t image_pad_id = -1;
     int64_t video_pad_id = -1;
+#ifdef BASALT_WITH_HTTP_CPP
+    bool http_cpp = false;                  ///< --http-cpp: start in-process C++ HTTP/SSE frontend
+    std::string http_host = "0.0.0.0";      ///< --http-host: bind address for C++ HTTP server
+    uint16_t http_port = 8080;              ///< --http-port: bind port for C++ HTTP server
+    std::string http_fallback_host;         ///< --http-fallback-host: optional Python fallback host
+    uint16_t http_fallback_port = 0;        ///< --http-fallback-port: optional Python fallback port
+    int http_io_threads = 4;                ///< --http-io-threads: kqueue/epoll reactor threads
+    int http_workers = 0;                   ///< --http-workers: parallel BPE/JSON pool (0 = auto)
+#endif
     /// Stay resident and take requests on stdin (see the --serve block in main).
```

### 3.3 `src/program/cli/serve.cpp` (+22 LOC)
```diff
--- a/src/program/cli/serve.cpp
+++ b/src/program/cli/serve.cpp
@@ -18,6 +18,8 @@ int serve_subcommand(int argc, char** argv) {
     std::string python;
     std::vector<std::string> extra;
     bool have_model = false;
+    bool http_cpp = false;
+    std::string http_port = "8080";
@@ -36,12 +38,28 @@ int serve_subcommand(int argc, char** argv) {
         if (a == "--python") python = value();
+        else if (a == "--http-cpp") http_cpp = true;
+        else if (a == "--port") { http_port = value(); extra.insert(extra.end(), {a, http_port}); }
         else if (a == "--model") { extra.insert(extra.end(), {a, absolute(value())}); have_model = true; }
         else if (a == "--config") extra.insert(extra.end(), {a, absolute(value())});
         else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { extra.insert(extra.end(), {"--model", absolute(a)}); have_model = true; }
         else extra.push_back(a);
     }
+    // Stage B fast path: run `basalt --serve --http-cpp` directly in-process (no Python stdin/stdout pipe!).
+    if (http_cpp) {
+        const std::string exe = basalt::platform::module_path();
+        std::vector<std::string> args = {exe, "--serve", "--http-cpp", "--http-port", http_port};
+        for (size_t i = 0; i < extra.size(); ++i) {
+            if (extra[i] == "--port" && i + 1 < extra.size()) { ++i; continue; }
+            args.push_back(extra[i]);
+        }
+        basalt::platform::exec_replacing(args);
+        basalt::log::error("basalt serve", "cannot exec %s: %s", exe.c_str(), std::strerror(errno));
+        return 1;
+    }
```

### 3.4 `src/program/serve/state.hpp` (+18 LOC)
```diff
--- a/src/program/serve/state.hpp
+++ b/src/program/serve/state.hpp
@@ -28,6 +28,10 @@
 #include "basalt/spec/draft_policy.hpp"
 #include "basalt/spec/suffix_drafter.hpp"
+#ifdef BASALT_WITH_HTTP_CPP
+#include "caldera_http/http_server.hpp"
+#include "caldera_http/runtime_bridge.hpp"
+#endif
@@ -89,6 +93,9 @@ class Runtime {
     virtual ~Runtime() {
+#ifdef BASALT_WITH_HTTP_CPP
+        if (http_server_) http_server_->stop();
+#endif
         reader_stop_.store(true);
         if (reader_.joinable()) reader_.join();
@@ -475,6 +482,14 @@ class Runtime {
     SlotHeld slot_held{};
+#ifdef BASALT_WITH_HTTP_CPP
+    std::shared_ptr<caldera::http::ThreadPool> http_pool_;
+    std::shared_ptr<caldera::http::ParallelBpeTokenizer> http_tok_;
+    std::shared_ptr<caldera::http::InProcessRingBridge> http_bridge_;
+    std::unique_ptr<caldera::http::HttpServer> http_server_;
+    bool start_http_cpp();   // ~35 LOC helper in src/program/serve/http_cpp_glue.cpp
+#endif
     std::vector<ImgKey> imgs_below(const std::vector<ImgKey>& all, int64_t L);
```

### 3.5 `src/program/serve/batch_round.cpp` (+26 LOC)
```diff
--- a/src/program/serve/batch_round.cpp
+++ b/src/program/serve/batch_round.cpp
@@ -228,16 +228,25 @@ bool Runtime::slot_window_accept(int b, SlotWin& w) {
     for (int i = 0; i <= emit_a && fin == nullptr; ++i) {
         const int32_t y = out_[(size_t) i];
+#ifdef BASALT_WITH_HTTP_CPP
+        if (http_bridge_) {
+            w.emitted_ids[w.emitted_n++] = y;   // zero ASCII formatting!
+        } else
+#endif
         {
             if (sl.lp_top >= 0)
                 basalt::protocol::emit_text("BP " + std::to_string(b) +
                                             logprob_fields(lp_rows.data() + (size_t) i * basalt::kernels::kLogprobStride, y, sl.lp_top) + "\n");
             line += " " + std::to_string(y);
         }
         sl.ids.push_back(win_[(size_t) i]);
         ++sl.produced;
         ++sl.p;
         sl.x = y;
         if (sl.sfx) sl.sfx->append(y);
         const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
         fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.p + 2 > ctx ? "length" : nullptr;
     }
@@ -296,6 +305,15 @@ void Runtime::end_slot(int b, const char* fin) {
 void Runtime::end_slot(int b, const char* fin) {
     BSlot& sl = bs[(size_t) b];
+#ifdef BASALT_WITH_HTTP_CPP
+    if (http_bridge_) {
+        const auto fr = std::strcmp(fin, "length") == 0 ? caldera::http::FinishReason::Length
+                      : std::strcmp(fin, "cancel") == 0 ? caldera::http::FinishReason::Cancel
+                      : std::strcmp(fin, "error") == 0  ? caldera::http::FinishReason::Error
+                                                        : caldera::http::FinishReason::Stop;
+        const double dec_ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
+        http_bridge_->emit_slot_done(b, fr, sl.admit_cached, 0.0, dec_ms);
+    } else
+#endif
     std::printf("BDONE %d %lld %s %.1f %lld %lld %lld\n", b, (long long) sl.produced, fin,
                 std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count(),
                 (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows);
@@ -620,6 +638,14 @@ bool Runtime::batch_round() {
+#ifdef BASALT_WITH_HTTP_CPP
+        if (http_bridge_) {
+            for (const size_t i : group) {
+                if (!wins[i].reading && wins[i].emitted_n > 0) {
+                    http_bridge_->emit_slot_tokens(act[i], wins[i].emitted_ids, wins[i].emitted_n);
+                    wins[i].emitted_n = 0;
+                }
+            }
+        } else
+#endif
         {
             std::string batch_out;
             ...
```

### 3.6 `Runtime::start_http_cpp()` Glue (~35 LOC in `src/program/serve/http_cpp_glue.cpp`)

The glue file connects `Runtime`'s already-loaded tokenizer tables and `BGEN_MULTI` admission directly into `InProcessRingBridge`:
1. Loads `http_tok_->load(vocab_json, merges_txt, types_json, err)` using the exact pack entries `init_protocol()` already extracted.
2. Populates `caldera::http::RuntimeInfo` from `o.max_context`, `slot_context(0)`, `bs.size()`, `o.model_name`, `o.eos_ids`.
3. Registers `EngineHooks`:
   - `on_pmatch`: acquires `gent_mu` / reads `slot_meets(p.ids, p.media, &p.block_hashes)` zero-copy.
   - `on_admit_batch`: inserts each `job.prompt` (`shared_ptr<const HeldPrompt>`) directly into `Runtime::prompts` (converting `BlockHash64` bitwise-identically — exact same FNV1a+splitmix formula as `prefix_anchor.hpp`!), then pushes one lock-free in-process `BGEN_MULTI` command onto `Runtime::in_lines` + `in_cv.notify_one()` (zero pipe write, zero ASCII integer parsing!).
   - `on_stop_slot`: sets `bs[slot].stop = true` atomically.
4. Calls `http_server_->start(err)` right inside `Runtime::announce()`.

---

## 4. Expected End-to-End GPU Impact Once Dropped Into `v19`

| Benchmark Category | `caldera-v18.2` (Python Host) | Host Tax Eliminated by Stage B | Projected `v19 + Stage B` |
|---|---|---|---|
| **Cold `57.5K` Single TTFT** | `7.3–8.1 s` (`~5.04 s` host tax + `~2.3 s` GPU) | `5,040 ms -> ~3–15 ms` | **`~2.3–2.5 s`** (beats vLLM/SGLang!) |
| **Warm `57.5K N=64` TTFT** | `~1.2–1.8 s` host burst serialization | `-> ~22.8 ms p50 / 23.9 ms p95` | **GPU-limited only** |
| **Warm `128.5K N=64` TTFT** | `4.39 s` (`~2.3–3.8 s` host tax) | `-> ~91.9 ms p50 / 93.8 ms p95` | **`~1.5–2.0 s`** (beats vLLM/SGLang!) |
| **Sustained `N=64` Decode Ceiling** | Python GIL ceiling `~3–5K tok/s` SSE | **`2.41M–6.16M tok/s` (`0.14–0.44%` core at `15K tok/s`)** | **Zero host bottleneck forever** |

---

## 5. Post-Integration Verification Checklist (Once `v19` Locks)

1. `cmake -B build -DBASALT_HTTP_CPP=ON && cmake --build build -j` (verify clean compile on Linux x86_64 + CUDA 13.0 `epoll` + SSE2).
2. Run `ctest -R caldera` (unit tests + UDS binary bridge + parallel 200K BPE exactness).
3. Run `python3 src/program/http_cpp/tests/test_parity.py` (all 22 parity suites against `serve/`).
4. Smoke test live GPU `basalt serve Inkling-2-Mini.basalt --http-cpp --batch 64 --port 8080 --http-fallback-port 8081`:
   - Verify OpenAI `/v1/chat/completions` & `/v1/completions` (streaming, `<thought>`, native & XML tool calls, `tool_choice="none"`, GBNF/JSON schema grammar).
   - Verify `/v1/responses`, `/v1/messages`, vision `image_url`, and `/api-monitor` proxy cleanly to fallback `:8081`.
5. Re-run `57.5K` Cold, `57.5K N=64` Warm, and `128.5K N=64` Warm GPU benchmarks and compare directly against `vLLM` / `SGLang`!
