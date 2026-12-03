#include "caldera_http/bpe_tokenizer.hpp"
#include "caldera_http/http_server.hpp"
#include "caldera_http/inkling2_template.hpp"
#include "caldera_http/json.hpp"
#include "caldera_http/runtime_bridge.hpp"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace caldera::http;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double cpu_time_ms() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double u = ru.ru_utime.tv_sec * 1000.0 + ru.ru_utime.tv_usec / 1000.0;
    double s = ru.ru_stime.tv_sec * 1000.0 + ru.ru_stime.tv_usec / 1000.0;
    return u + s;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(v.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

/// Build a realistic MCP tools JSON array + user prompt hitting exact target token count.
std::string build_tools_json(int num_tools, int seed = 0) {
    std::string out = "[";
    for (int i = 0; i < num_tools; ++i) {
        if (i > 0) out.push_back(',');
        out += "{\"type\":\"function\",\"function\":{\"name\":\"caldera_mcp_tool_" + std::to_string(i) +
               "\",\"description\":\"[v" + std::to_string(seed) + "] Execute structured repository inspection, deployment orchestration, and diagnostics for subsystem #" +
               std::to_string(i) + ". Returns canonical JSON status with pagination cursor, latency metrics, and schema version.\"," +
               "\"parameters\":{\"type\":\"object\",\"properties\":{" +
               "\"workspace_id\":{\"type\":\"string\",\"description\":\"Target workspace identifier (UUID or slug)\"}," +
               "\"path\":{\"type\":\"string\",\"description\":\"Relative POSIX file or directory path within the repository\"}," +
               "\"filter\":{\"type\":\"string\",\"description\":\"Optional regex or glob filter expression\"}," +
               "\"include_metadata\":{\"type\":\"boolean\",\"description\":\"Include timestamps, SHA-256 digests, and owner annotations\"}," +
               "\"max_results\":{\"type\":\"integer\",\"description\":\"Upper bound on returned records per page (1..1000)\"}" +
               "},\"required\":[\"workspace_id\",\"path\"]}}}";
    }
    out.push_back(']');
    return out;
}

/// Read real source files (read-only) to build a zero-synthetic-repetition natural code/prose corpus.
std::string load_real_repo_corpus(size_t target_bytes) {
    namespace fs = std::filesystem;
    std::string out;
    out.reserve(target_bytes + 4096);
    const std::string src_root =
#ifdef CALDERA_HTTP_SOURCE_DIR
        CALDERA_HTTP_SOURCE_DIR;
#else
        ".";
#endif
    const std::vector<std::string> roots = {
        src_root + "/src",
        src_root + "/include",
        src_root + "/../repo/serve",
    };
    for (const auto& r : roots) {
        std::error_code ec;
        if (!fs::exists(r, ec)) continue;
        for (const auto& entry : fs::recursive_directory_iterator(r, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const auto ext = entry.path().extension().string();
            if (ext != ".cpp" && ext != ".hpp" && ext != ".py" && ext != ".md") continue;
            std::ifstream f(entry.path(), std::ios::binary);
            if (!f) continue;
            std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            out += "\n// === FILE: " + entry.path().filename().string() + " ===\n";
            out += content;
            if (out.size() >= target_bytes) {
                out.resize(target_bytes);
                return out;
            }
        }
    }
    return out;
}

/// Generate realistic high-entropy English technical prose (~4.6 bytes/token, matching real ~38 MB for 128.5K N=64)
/// mixed with realistic identifiers, numbers, and code snippets.
std::string build_prose_code_block(int seed, size_t target_bytes) {
    static constexpr const char* kWords[] = {
        "architecture", "scheduler", "throughput", "latency", "quantization", "prefill", "attention", "dispatch",
        "concurrency", "pipeline", "tokenizer", "prefix", "cache", "shard", "reactor", "socket", "buffer",
        "protocol", "streaming", "checkpoint", "tensor", "matrix", "vector", "kernel", "memory", "bandwidth",
        "coalesce", "eviction", "snapshot", "session", "endpoint", "payload", "schema", "validation", "parser",
        "compiler", "optimizer", "allocator", "alignment", "histogram", "percentile", "telemetry", "diagnostic",
        "distributed", "deterministic", "asynchronous", "lockfree", "zero-copy", "incremental", "canonical",
        "structured", "reasoning", "workspace", "repository", "deployment", "orchestration", "verification",
        "benchmark", "saturation", "bottleneck", "overhead", "serialization", "deserialization", "multiplexing",
        "backpressure", "cancellation", "resilience", "fallback", "proxy", "gateway", "headers", "chunked",
        "keepalive", "handshake", "framing", "checksum", "digest", "hash", "bucket", "index", "cursor", "offset",
        "segment", "boundary", "unicode", "encoding", "decoding", "surrogate", "escape", "delimiter", "grammar",
        "constraint", "sampler", "temperature", "repetition", "penalty", "nucleus", "entropy", "perplexity",
        "context", "window", "sequence", "position", "embedding", "projection", "residual", "normalization",
        "activation", "routing", "expert", "capacity", "balance", "migration", "telemetry", "observer", "metric",
        "counter", "gauge", "summary", "trace", "span", "annotation", "attribute", "metadata", "manifest",
        "artifact", "bundle", "module", "library", "interface", "adapter", "bridge", "channel", "queue", "ring",
        "worker", "thread", "executor", "runtime", "engine", "backend", "frontend", "client", "server", "broker",
        "cluster", "replica", "partition", "quorum", "consensus", "journal", "ledger", "record", "transaction",
        "isolation", "durability", "atomicity", "consistency", "recovery", "failover", "heartbeat", "watchdog",
        "timeout", "deadline", "backoff", "jitter", "circuit", "limiter", "quota", "budget", "priority", "weight",
        "policy", "filter", "matcher", "predicate", "selector", "router", "handler", "middleware", "plugin",
        "extension", "hook", "callback", "listener", "emitter", "subscriber", "publisher", "stream", "batch",
        "microbatch", "coalescing", "prefetch", "pipelining", "vectorized", "parallel", "concurrent", "scalable"
    };
    constexpr size_t kNumWords = sizeof(kWords) / sizeof(kWords[0]);
    uint64_t s = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    std::string out;
    out.reserve(target_bytes + 512);
    int sec = 0;
    while (out.size() < target_bytes) {
        const uint64_t mode = next_u64() % 5;
        if (mode <= 2) {
            // Natural English technical prose paragraph (~5.2 bytes/token)
            out += "Paragraph " + std::to_string(seed) + "." + std::to_string(sec++) + ": The distributed ";
            for (int w = 0; w < 30; ++w) {
                if (w > 0) out.push_back(' ');
                out += kWords[next_u64() % kNumWords];
                if (w == 9 || w == 19) out.push_back(',');
            }
            out += " across cluster node " + std::to_string(next_u64() % 9999) + " completes within " +
                   std::to_string(10 + (next_u64() % 490)) + " milliseconds.\n";
        } else if (mode == 3) {
            // Markdown documentation bullet
            out += "- `" + std::string(kWords[next_u64() % kNumWords]) + "_" +
                   std::string(kWords[next_u64() % kNumWords]) + "`: configures the " +
                   std::string(kWords[next_u64() % kNumWords]) + " subsystem for " +
                   std::string(kWords[next_u64() % kNumWords]) + " workloads with deterministic " +
                   std::string(kWords[next_u64() % kNumWords]) + " guarantees (limit=" +
                   std::to_string(64 + (next_u64() % 4096)) + ").\n";
        } else {
            // Realistic C++ function snippet
            const char* fn = kWords[next_u64() % kNumWords];
            const char* arg1 = kWords[next_u64() % kNumWords];
            const char* arg2 = kWords[next_u64() % kNumWords];
            out += "static inline int64_t eval_" + std::string(fn) + "_" + std::to_string(next_u64() % 997) +
                   "(uint64_t " + arg1 + ", size_t " + arg2 + ") { return " + arg2 + " ? static_cast<int64_t>(" +
                   arg1 + " % " + arg2 + ") : -1; }\n";
        }
    }
    return out;
}

std::string build_chat_http_request(const std::string& tools_json, const std::string& system_text,
                                    const std::string& user_text, int max_tokens, bool stream) {
    std::string body;
    body.reserve(tools_json.size() + system_text.size() + user_text.size() + 512);
    body += "{\"model\":\"Inkling-2-Mini\",\"stream\":";
    body += stream ? "true" : "false";
    body += ",\"max_tokens\":";
    append_json_int(body, max_tokens);
    body += ",\"temperature\":0.0";
    if (!tools_json.empty()) {
        body += ",\"tools\":";
        body += tools_json;
    }
    body += ",\"messages\":[";
    if (!system_text.empty()) {
        body += "{\"role\":\"system\",\"content\":";
        append_json_string(body, system_text, false);
        body += "},";
    }
    body += "{\"role\":\"user\",\"content\":";
    append_json_string(body, user_text, false);
    body += "}]}";

    std::string req;
    req.reserve(body.size() + 256);
    req += "POST /v1/chat/completions HTTP/1.1\r\n";
    req += "Host: 127.0.0.1\r\n";
    req += "Content-Type: application/json\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    req += "Connection: close\r\n\r\n";
    req += body;
    return req;
}

struct ClientResult {
    bool ok = false;
    double ttft_ms = 0.0;        // Time from send start to first SSE data chunk
    double first_tok_ms = 0.0;   // Time from send start to first content/reasoning SSE chunk
    double total_ms = 0.0;       // Total end-to-end completion time
    double thread_cpu_ms = 0.0;  // CPU time spent inside client thread itself
    int sse_data_chunks = 0;
    size_t bytes_recv = 0;
    std::string err_note;
};

double thread_cpu_ms_now() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

ClientResult run_sse_client(uint16_t port, const std::string& raw_req) {
    ClientResult res;
    const double tcpu0 = thread_cpu_ms_now();
    const auto t0 = Clock::now();
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { res.err_note = "socket() failed"; return res; }
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        res.err_note = std::string("connect() failed: ") + std::strerror(errno);
        ::close(fd);
        return res;
    }

    size_t off = 0;
    while (off < raw_req.size()) {
        ssize_t w = ::send(fd, raw_req.data() + off, raw_req.size() - off, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            res.err_note = std::string("send() failed: ") + std::strerror(errno);
            ::close(fd);
            return res;
        }
        off += static_cast<size_t>(w);
    }

    std::string acc;
    acc.reserve(65536);
    char buf[32768];
    bool got_first_sse = false;
    bool got_first_tok = false;
    bool got_done = false;
    size_t scan_pos = 0;

    for (;;) {
        ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            if (r < 0) res.err_note = std::string("recv() err: ") + std::strerror(errno);
            break;
        }
        res.bytes_recv += static_cast<size_t>(r);
        acc.append(buf, static_cast<size_t>(r));
        if (!got_first_sse && acc.find("data: ") != std::string::npos) {
            res.ttft_ms = ms_since(t0);
            got_first_sse = true;
        }
        for (;;) {
            const size_t nl = acc.find('\n', scan_pos);
            if (nl == std::string::npos) break;
            std::string_view line(acc.data() + scan_pos, nl - scan_pos);
            scan_pos = nl + 1;
            if (line.starts_with("data: [DONE]")) {
                got_done = true;
            } else if (line.starts_with("data: {")) {
                ++res.sse_data_chunks;
                if (!got_first_tok && line.find("\"role\":\"assistant\"") == std::string_view::npos) {
                    res.first_tok_ms = ms_since(t0);
                    got_first_tok = true;
                }
            }
        }
    }
    ::close(fd);
    res.total_ms = ms_since(t0);
    res.thread_cpu_ms = thread_cpu_ms_now() - tcpu0;
    res.ok = got_first_sse && got_done;
    if (!res.ok && res.err_note.empty()) {
        res.err_note = "incomplete response (hdr=" + acc.substr(0, std::min<size_t>(80, acc.size())) + ")";
    }
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    std::string tok_dir =
#ifdef CALDERA_HTTP_SOURCE_DIR
        std::string(CALDERA_HTTP_SOURCE_DIR) + "/testdata/inkling2_tokenizer";
#else
        "./testdata/inkling2_tokenizer";
#endif
    size_t io_threads = 4;
    size_t worker_threads = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokenizer-dir" && i + 1 < argc) tok_dir = argv[++i];
        else if (a == "--io-threads" && i + 1 < argc) io_threads = static_cast<size_t>(std::atoi(argv[++i]));
        else if (a == "--workers" && i + 1 < argc) worker_threads = static_cast<size_t>(std::atoi(argv[++i]));
        else if (a[0] != '-') tok_dir = a;
    }

    auto pool = std::make_shared<ThreadPool>(worker_threads);
    auto tok = std::make_shared<ParallelBpeTokenizer>(pool.get(), size_t(512) << 20);
    std::string err;
    const auto t_load = Clock::now();
    if (!tok->load_dir(tok_dir, err)) {
        std::fprintf(stderr, "Failed to load real Inkling-2 tokenizer from %s: %s\n", tok_dir.c_str(), err.c_str());
        return 1;
    }
    std::printf("Loaded REAL Inkling-2 BPE tokenizer (%zu vocab) in %.1f ms (pool=%zu threads, io=%zu reactors)\n\n",
                tok->vocab_size(), ms_since(t_load), pool->size(), io_threads);

    // Prepare realistic token IDs for MockRuntimeBridge output stream
    std::vector<int32_t> reply_script;
    const int32_t eos_id = tok->find_special_id("<|content_model_end_sampling|>");
    {
        std::string reply = "<|message_model|><|content_thinking|>Analyzing the request architecture and invariants.<|end_message|>"
                            "<|message_model|><|content_text|>";
        for (int i = 0; i < 60; ++i) {
            reply += "The native C++ HTTP/SSE pipeline streams tokens lock-free at full wire speed without GIL contention. ";
        }
        reply += "<|end_message|>";
        tok->encode(reply, true, {}, reply_script, err);
        if (eos_id >= 0) reply_script.push_back(eos_id);
    }

    MockRuntimeBridge::Options mopts;
    mopts.info.max_context = 262144;
    mopts.info.slot_context = 262144;
    mopts.info.batch_slots = 64;
    mopts.info.model_name = "Inkling-2-Mini";
    if (eos_id >= 0) {
        mopts.info.eos_ids = {eos_id};
        mopts.eos_token_id = eos_id;
    }
    mopts.scripts = {reply_script};
    mopts.window_tokens = 8;
    mopts.window_delay_us = 0;  // 0 ms GPU delay!
    auto bridge = std::make_shared<MockRuntimeBridge>(mopts);

    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_name = "Inkling-2-Mini";
    cfg.io_threads = io_threads;
    cfg.worker_threads = pool->size();
    cfg.batch_slots = 64;

    HttpServer server(cfg, tok, bridge, pool);
    if (!server.start(err)) {
        std::fprintf(stderr, "Server start failed: %s\n", err.c_str());
        return 1;
    }
    const uint16_t port = server.bound_port();
    std::printf("Started caldera-http-cpp on 127.0.0.1:%u (0 ms GPU delay mock engine)\n", port);
    std::printf("================================================================================\n");

    bool all_pass = true;

    // Pre-build 57.5K payload: 138 MCP tools (~26.5K tokens) + shared system/context (~31K tokens) = ~57.5K tokens!
    const std::string tools_138 = build_tools_json(138);
    const std::string sys_57k = build_prose_code_block(1000, 145000);
    const std::string req_57k_cold = build_chat_http_request(tools_138, sys_57k, "Summarize the subsystem architecture.", 16, true);

    auto count_req_tokens = [&](const std::string& r) -> size_t {
        JsonDoc d;
        std::string pe;
        const size_t bpos = r.find("\r\n\r\n") + 4;
        d.parse(std::string_view(r).substr(bpos), pe);
        RenderedPrompt rp;
        SamplingOptions sp;
        bool fb = false;
        Inkling2TemplateConfig tc;
        prepare_openai_chat_request(d, tc, nullptr, nullptr, rp, sp, fb, pe, false);
        std::vector<int32_t> ids;
        tok->encode(rp.text, true, rp.plain_spans, ids, pe);
        return ids.size();
    };

    // Measure exact token count of the 57.5K payload separately first (then clear caches so Gate 1 is 100% COLD!).
    const size_t tok_57k = count_req_tokens(req_57k_cold);

    // ---- GATE 1: Cold 57.5K Single Request (100% cold block cache + cold tools cache) ----
    std::vector<double> cold_ttfts, cold_first_toks;
    for (int run = 0; run < 3; ++run) {
        tok->clear_caches();
        std::string cold_tools = build_tools_json(138, 100 + run);
        std::string cold_sys = build_prose_code_block(2000 + run * 100, 145000);
        std::string cold_req = build_chat_http_request(cold_tools, cold_sys, "Cold 57.5K test run " + std::to_string(run), 16, true);
        auto r = run_sse_client(port, cold_req);
        if (!r.ok) { std::fprintf(stderr, "GATE 1 FAILED on run %d: %s\n", run, r.err_note.c_str()); return 1; }
        cold_ttfts.push_back(r.ttft_ms);
        cold_first_toks.push_back(r.first_tok_ms);
    }
    const double cold_p50 = percentile(cold_ttfts, 50.0);
    const double cold_ft_p50 = percentile(cold_first_toks, 50.0);
    const bool gate1_pass = cold_ft_p50 < 250.0;
    all_pass &= gate1_pass;
    std::printf("[GATE 1a] Cold %zu-tok single request (0%% cache, 138 MCP tools + prose/code, body=%.1f KB):\n"
                "          SSE-header TTFT p50 = %.2f ms | First-token TTFT p50 = %.2f ms (runs: %.1f, %.1f, %.1f ms)\n"
                "          Target: < 150-250 ms (vs 5,040 ms Python) -> %s\n",
                tok_57k, req_57k_cold.size() / 1024.0, cold_p50, cold_ft_p50,
                cold_first_toks[0], cold_first_toks[1], cold_first_toks[2],
                gate1_pass ? "PASS" : "FAIL");

    // Gate 1b: Real repository C++/Python source files (zero synthetic repetition!)
    const std::string real_corpus = load_real_repo_corpus(155000);
    if (real_corpus.size() >= 100000) {
        const std::string real_req = build_chat_http_request(build_tools_json(138, 999), real_corpus, "Audit this repository.", 16, true);
        const size_t real_toks = count_req_tokens(real_req);
        tok->clear_caches();
        auto r_real = run_sse_client(port, real_req);
        const bool gate1b_pass = r_real.ok && r_real.first_tok_ms < 250.0;
        all_pass &= gate1b_pass;
        std::printf("[GATE 1b] Cold %zu-tok REAL repo C++/Python source files (0%% cache, body=%.1f KB):\n"
                    "          First-token TTFT = %.2f ms -> %s\n\n",
                    real_toks, real_req.size() / 1024.0, r_real.first_tok_ms, gate1b_pass ? "PASS" : "FAIL");
    }

    // ---- GATE 2: Warm 57.5K N=64 Burst (64 concurrent HTTP requests sharing 57.5K prefix) ----
    // Prime once so tools + Block-0 prefix are warm
    {
        auto prime = run_sse_client(port, req_57k_cold);
        if (!prime.ok) { std::fprintf(stderr, "GATE 2 prime failed: %s\n", prime.err_note.c_str()); return 1; }
    }
    std::vector<std::string> warm57_reqs(64);
    for (int i = 0; i < 64; ++i) {
        warm57_reqs[i] = build_chat_http_request(
            tools_138, sys_57k, "User #" + std::to_string(i) + ": summarize module " + std::to_string(i) + " in one paragraph.", 16, true);
    }
    {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<ClientResult> results(64);
        std::vector<std::thread> clients;
        clients.reserve(64);
        const auto t_wall0 = Clock::now();
        for (int i = 0; i < 64; ++i) {
            clients.emplace_back([&, i] {
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                results[i] = run_sse_client(port, warm57_reqs[i]);
            });
        }
        while (ready.load() < 64) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& th : clients) th.join();
        const double wall_ms = ms_since(t_wall0);

        std::vector<double> ttfts;
        int ok_cnt = 0;
        for (int i = 0; i < 64; ++i) {
            if (results[i].ok) { ++ok_cnt; ttfts.push_back(results[i].first_tok_ms); }
            else std::fprintf(stderr, "  [GATE 2 client %d failed: %s]\n", i, results[i].err_note.c_str());
        }
        const double p50 = percentile(ttfts, 50.0);
        const double p95 = percentile(ttfts, 95.0);
        const double p99 = percentile(ttfts, 99.0);
        const bool pass = (ok_cnt == 64 && p50 < 40.0 && p95 < 80.0);
        all_pass &= pass;
        std::printf("[GATE 2] Warm %zu-tok N=64 burst (64 concurrent HTTP, total body=%.2f MB):\n"
                    "         ok=%d/64 | First-token TTFT p50 = %.2f ms | p95 = %.2f ms | p99 = %.2f ms | wall = %.1f ms\n"
                    "         Target: p50 < 40 ms, p95 < 80 ms -> %s\n\n",
                    tok_57k, (warm57_reqs[0].size() * 64.0) / (1024.0 * 1024.0), ok_cnt, p50, p95, p99, wall_ms,
                    pass ? "PASS" : "FAIL");
    }

    // ---- GATE 3: Warm 128.5K N=64 Burst (40K shared + 88.5K unique per user, ~38 MB total HTTP body) ----
    const std::string sys_40k = build_prose_code_block(3000, 62000);   // + 138 tools (~26.5K) -> ~40K shared prefix!
    std::vector<std::string> warm128_reqs(64);
    size_t total_128_bytes = 0;
    for (int i = 0; i < 64; ++i) {
        std::string uniq_88k = build_prose_code_block(5000 + i * 7, 425000);  // ~88.5K unique high-entropy tokens per user!
        warm128_reqs[i] = build_chat_http_request(tools_138, sys_40k, uniq_88k, 16, true);
        total_128_bytes += warm128_reqs[i].size();
    }
    const size_t tok_128k = count_req_tokens(warm128_reqs[0]);
    const size_t tok_40k = count_req_tokens(build_chat_http_request(tools_138, sys_40k, "", 8, true));
    tok->clear_caches();
    // Prime shared 40K prefix once using a separate priming request (so all 64 users' 88.5K tails are 100% UNIQUE & COLD!)
    {
        std::string prime128 = build_chat_http_request(tools_138, sys_40k, "Prime 40K shared prefix only.", 8, true);
        auto prime = run_sse_client(port, prime128);
        if (!prime.ok) { std::fprintf(stderr, "GATE 3 prime failed: %s\n", prime.err_note.c_str()); return 1; }
    }
    {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<ClientResult> results(64);
        std::vector<std::thread> clients;
        clients.reserve(64);
        const auto t_wall0 = Clock::now();
        for (int i = 0; i < 64; ++i) {
            clients.emplace_back([&, i] {
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                results[i] = run_sse_client(port, warm128_reqs[i]);
            });
        }
        while (ready.load() < 64) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& th : clients) th.join();
        const double wall_ms = ms_since(t_wall0);

        std::vector<double> ttfts;
        int ok_cnt = 0;
        for (int i = 0; i < 64; ++i) {
            if (results[i].ok) { ++ok_cnt; ttfts.push_back(results[i].first_tok_ms); }
            else std::fprintf(stderr, "  [GATE 3 client %d failed: %s]\n", i, results[i].err_note.c_str());
        }
        const double p50 = percentile(ttfts, 50.0);
        const double p95 = percentile(ttfts, 95.0);
        const double p99 = percentile(ttfts, 99.0);
        const bool pass = (ok_cnt == 64 && p50 < 250.0 && p95 < 450.0);
        all_pass &= pass;
        std::printf("[GATE 3] Warm %zu-tok N=64 burst (%zu shared + %zu unique/user, total body=%.2f MB):\n"
                    "         ok=%d/64 | First-token TTFT p50 = %.2f ms | p95 = %.2f ms | p99 = %.2f ms | wall = %.1f ms\n"
                    "         Target: p50 < 250 ms, p95 < 450 ms (vs 2,300-3,800 ms Python) -> %s\n\n",
                    tok_128k, tok_40k, tok_128k > tok_40k ? tok_128k - tok_40k : 0,
                    total_128_bytes / (1024.0 * 1024.0), ok_cnt, p50, p95, p99, wall_ms,
                    pass ? "PASS" : "FAIL");
    }

    // ---- GATE 4: Sustained SSE Streaming Ceiling (N=64, 1024 tokens/user = 65,536 SSE tokens!) ----
    // Test BOTH worst-case 1-token-per-SSE-event (window=1) AND typical batched window=8!
    auto run_gate4 = [&](const char* label, size_t win_tokens) -> bool {
        MockRuntimeBridge::Options g4opts = mopts;
        g4opts.window_tokens = win_tokens;
        std::vector<int32_t> long_reply;
        std::string txt = "<|message_model|><|content_text|>";
        while (txt.size() < 4800) {
            txt += "Streaming high-throughput SSE token chunks cleanly across 64 concurrent TCP connections. ";
        }
        txt += "<|end_message|>";
        tok->encode(txt, true, {}, long_reply, err);
        if (long_reply.size() > 1024) long_reply.resize(1024);
        if (eos_id >= 0) long_reply.push_back(eos_id);
        g4opts.scripts = {long_reply};

        auto g4bridge = std::make_shared<MockRuntimeBridge>(g4opts);
        HttpServer g4srv(cfg, tok, g4bridge, pool);
        if (!g4srv.start(err)) { std::fprintf(stderr, "Gate 4 server start failed: %s\n", err.c_str()); return false; }
        const uint16_t g4port = g4srv.bound_port();

        const int tokens_per_user = static_cast<int>(long_reply.size() - (eos_id >= 0 ? 1 : 0));
        const std::string short_req = build_chat_http_request("", "Be concise.", "Stream 1024 tokens now.", 2048, true);

        const double cpu0 = cpu_time_ms();
        const auto t0 = Clock::now();
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<ClientResult> results(64);
        std::vector<std::thread> clients;
        clients.reserve(64);
        for (int i = 0; i < 64; ++i) {
            clients.emplace_back([&, i] {
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                results[i] = run_sse_client(g4port, short_req);
            });
        }
        while (ready.load() < 64) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& th : clients) th.join();
        const double wall_ms = ms_since(t0);
        const double proc_cpu_ms = cpu_time_ms() - cpu0;
        double client_cpu_ms = 0.0;
        int ok_cnt = 0;
        long long total_sse_events = 0;
        for (int i = 0; i < 64; ++i) {
            client_cpu_ms += results[i].thread_cpu_ms;
            total_sse_events += results[i].sse_data_chunks;
            if (results[i].ok) ++ok_cnt;
            else std::fprintf(stderr, "  [%s client %d failed: %s]\n", label, i, results[i].err_note.c_str());
        }
        const double host_cpu_ms = std::max(0.0, proc_cpu_ms - client_cpu_ms);
        const uint64_t comp_emitted = g4srv.metrics().completion_tokens_total;
        g4srv.stop();

        const double agg_tok_s = (static_cast<double>(comp_emitted) / wall_ms) * 1000.0;
        const double host_ms_per_15k_tok = (host_cpu_ms / std::max<double>(1.0, static_cast<double>(comp_emitted))) * 15000.0;
        const double single_core_pct_at_15k = (host_ms_per_15k_tok / 1000.0) * 100.0 / static_cast<double>(io_threads);
        const bool pass = (ok_cnt == 64 && agg_tok_s > 25000.0 && single_core_pct_at_15k < 5.0);
        std::printf("[%s] Sustained SSE Ceiling (N=64 x %d tok = %llu toks, %lld SSE JSON events, win=%zu):\n"
                    "          ok=%d/64 | wall = %.1f ms | agg SSE throughput = %.0f tok/s (%.1f K tok/s)\n"
                    "          CPU: total=%.1f ms (clients=%.1f ms, server+mock=%.1f ms) -> %.2f%% per-reactor-core at 15,000 tok/s\n"
                    "          Target: > 25,000 agg SSE tok/s & < 5%% single-core saturation -> %s\n",
                    label, tokens_per_user, (unsigned long long)comp_emitted, total_sse_events, win_tokens,
                    ok_cnt, wall_ms, agg_tok_s, agg_tok_s / 1000.0,
                    proc_cpu_ms, client_cpu_ms, host_cpu_ms, single_core_pct_at_15k, pass ? "PASS" : "FAIL");
        return pass;
    };

    all_pass &= run_gate4("GATE 4a", 1);  // Worst-case 1 token per SSE JSON chunk (65,536 separate SSE events!)
    all_pass &= run_gate4("GATE 4b", 8);  // Typical Basalt 8-token batched decode window

    const auto st = tok->stats();
    std::printf("================================================================================\n");
    std::printf("BPE Cache Stats: calls=%llu block_hits=%llu coalesced=%llu misses=%llu cached_toks=%llu fresh_toks=%llu\n",
                (unsigned long long)st.encode_calls, (unsigned long long)st.block_hits,
                (unsigned long long)st.block_coalesced, (unsigned long long)st.block_misses,
                (unsigned long long)st.cached_tokens_reused, (unsigned long long)st.freshly_merged_tokens);

    server.stop();
    return all_pass ? 0 : 1;
}
