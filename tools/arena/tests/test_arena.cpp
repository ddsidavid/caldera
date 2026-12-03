#include "caldera_arena/metrics.hpp"
#include "caldera_arena/runner.hpp"
#include "caldera_arena/sse_client.hpp"
#include "caldera_arena/workload.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace caldera::arena;
using Clock = std::chrono::steady_clock;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
            ++g_failures;                                                                         \
            return;                                                                               \
        }                                                                                         \
    } while (0)

std::string lower_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? (c - 'A' + 'a') : c));
    }
    return out;
}

/// Local mock OpenAI SSE server capable of:
///   - /v1/chat/completions AND /v1/completions streaming SSE (chunked transfer encoding)
///   - Configurable initial TTFT delay and per-token ITL cadence
///   - Simulated global decode stutter (e.g., 150ms un-SplitFused cold prefill pause!) when a cold
///     request carrying "[COLD-NONCE:" arrives during active foreground decoding!
///   - Optional fake cached_tokens > 0 reporting to test anti-gaming cold-cache violation detection
class MockSseServer {
public:
    MockSseServer() = default;
    ~MockSseServer() { stop(); }

    bool start() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0; // Ephemeral
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

        if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(listen_fd_, 128) != 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        struct sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        ::getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&bound), &blen);
        port_ = ntohs(bound.sin_port);

        running_.store(true);
        accept_thread_ = std::thread([this] { accept_loop(); });
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) return;
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (accept_thread_.joinable()) accept_thread_.join();
        std::lock_guard<std::mutex> lk(workers_mu_);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    uint16_t port() const { return port_; }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

    std::atomic<int> ttft_ms{25};
    std::atomic<int> token_itl_ms{12};
    std::atomic<int> tokens_per_req{10};
    std::atomic<int> cold_stutter_ms{0}; // When > 0, incoming [COLD-NONCE: pauses ALL foreground streams for this many ms!
    std::atomic<size_t> report_cached_tokens{0};
    std::atomic<size_t> requests_served{0};
    // Special QC test modes:
    //   0 = normal streaming
    //   1 = crash after 1 token (no finish_reason, no [DONE])
    //   2 = emit 0 tokens + [DONE]
    //   3 = coalesce all tokens + usage + [DONE] into a single TCP send()
    std::atomic<int> fault_mode{0};
    std::mutex body_mu_;
    std::vector<std::string> captured_bodies_;

    std::vector<std::string> take_captured_bodies() {
        std::lock_guard<std::mutex> lk(body_mu_);
        auto copy = captured_bodies_;
        captured_bodies_.clear();
        return copy;
    }

private:
    void accept_loop() {
        while (running_.load()) {
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) <= 0) continue;
            int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) continue;
            std::lock_guard<std::mutex> lk(workers_mu_);
            workers_.emplace_back([this, cfd] { handle_conn(cfd); });
        }
    }

    static bool send_all(int fd, std::string_view data) {
        size_t off = 0;
        while (off < data.size()) {
            int flags = 0;
#ifdef MSG_NOSIGNAL
            flags |= MSG_NOSIGNAL;
#endif
            ssize_t n = ::send(fd, data.data() + off, data.size() - off, flags);
            if (n > 0) off += static_cast<size_t>(n);
            else if (errno == EINTR) continue;
            else return false;
        }
        return true;
    }

    static std::string make_chunk(std::string_view payload) {
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%zx\r\n", payload.size());
        std::string out(hex);
        out.append(payload);
        out += "\r\n";
        return out;
    }

    void wait_if_stalled() {
        while (true) {
            const int64_t until_ns = stall_until_ns_.load(std::memory_order_acquire);
            if (until_ns == 0) return;
            const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now().time_since_epoch()).count();
            if (now_ns >= until_ns) return;
            const int64_t rem_us = (until_ns - now_ns) / 1000;
            std::this_thread::sleep_for(std::chrono::microseconds(std::min<int64_t>(rem_us, 5000)));
        }
    }

    void handle_conn(int fd) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        std::string req;
        char buf[8192];
        size_t content_len = 0;
        size_t hend = std::string::npos;

        while (true) {
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 5000) <= 0) break;
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (hend == std::string::npos) {
                hend = req.find("\r\n\r\n");
                if (hend != std::string::npos) {
                    const std::string hdrs = lower_str(req.substr(0, hend));
                    const auto cl = hdrs.find("content-length:");
                    if (cl != std::string::npos) {
                        content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
                    }
                }
            }
            if (hend != std::string::npos && req.size() >= hend + 4 + content_len) {
                break;
            }
        }

        if (hend == std::string::npos) {
            ::close(fd);
            return;
        }

        ++requests_served;
        const auto sp1 = req.find(' ');
        const auto sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
        const std::string path = (sp1 != std::string::npos && sp2 != std::string::npos)
            ? req.substr(sp1 + 1, sp2 - sp1 - 1)
            : "/v1/chat/completions";
        const std::string body = req.substr(hend + 4);
        {
            std::lock_guard<std::mutex> lk(body_mu_);
            if (captured_bodies_.size() < 32) captured_bodies_.push_back(body);
        }
        const bool is_completions = (path.find("/chat/") == std::string::npos && path.find("/completions") != std::string::npos);
        const bool is_cold_burst = (body.find("[COLD-NONCE:") != std::string::npos);

        const std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(fd, hdr)) {
            ::close(fd);
            return;
        }

        const int fmode = fault_mode.load();
        if (fmode == 1) {
            // Crash mid-stream after 1 token (no finish_reason, no [DONE])
            const std::string f = "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n";
            send_all(fd, make_chunk(f));
            ::close(fd);
            return;
        }
        if (fmode == 2) {
            // 0 tokens + [DONE]
            send_all(fd, make_chunk("data: [DONE]\n\n"));
            send_all(fd, "0\r\n\r\n");
            ::close(fd);
            return;
        }
        if (fmode == 3) {
            // Coalesce all tokens + usage + [DONE] into a single TCP send() after TTFT delay
            const int init_delay = ttft_ms.load();
            if (init_delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(init_delay));
            const int ntoks = tokens_per_req.load();
            std::string all;
            for (int i = 0; i < ntoks; ++i) {
                const std::string fin = (i + 1 == ntoks) ? "\"stop\"" : "null";
                all += make_chunk("data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"w" +
                                  std::to_string(i) + " \"},\"finish_reason\":" + fin + "}]}\n\n");
            }
            all += make_chunk("data: {\"id\":\"u1\",\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":" +
                              std::to_string(ntoks) + "}}\n\n");
            all += make_chunk("data: [DONE]\n\n");
            all += "0\r\n\r\n";
            send_all(fd, all);
            ::close(fd);
            return;
        }

        const int stutter = cold_stutter_ms.load();
        if (is_cold_burst && stutter > 0) {
            // Simulate a 150ms un-SplitFused prefill pause across ALL active foreground streams!
            const int64_t end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                (Clock::now() + std::chrono::milliseconds(stutter)).time_since_epoch()).count();
            stall_until_ns_.store(end_ns, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(stutter));
        } else {
            const int init_delay = ttft_ms.load();
            if (init_delay > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(init_delay));
            }
        }

        const int ntoks = is_cold_burst && stutter > 0 ? 4 : tokens_per_req.load();
        const int itl = token_itl_ms.load();

        for (int i = 0; i < ntoks; ++i) {
            if (i > 0 && itl > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(itl));
            }
            if (!is_cold_burst && stutter > 0) {
                wait_if_stalled();
            }
            const std::string fin = (i + 1 == ntoks) ? "\"stop\"" : "null";
            std::string frame;
            if (is_completions) {
                frame = "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"word" +
                        std::to_string(i) + " \",\"finish_reason\":" + fin + "}]}\n\n";
            } else {
                // Mix reasoning_content on token 0 and content on remaining tokens to exercise both parsers
                const std::string field = (i == 0) ? "reasoning_content" : "content";
                frame = "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"" + field +
                        "\":\"tok" + std::to_string(i) + " \"},\"finish_reason\":" + fin + "}]}\n\n";
            }
            if (!send_all(fd, make_chunk(frame))) {
                ::close(fd);
                return;
            }
        }

        // Emit final usage chunk (OpenAI stream_options.include_usage=true)
        const size_t cached = report_cached_tokens.load();
        const std::string usage_frame =
            "data: {\"id\":\"usage-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":256,\"completion_tokens\":" +
            std::to_string(ntoks) + ",\"prompt_tokens_details\":{\"cached_tokens\":" +
            std::to_string(cached) + "}}}\n\n";
        send_all(fd, make_chunk(usage_frame));
        send_all(fd, make_chunk("data: [DONE]\n\n"));
        send_all(fd, "0\r\n\r\n");
        ::close(fd);
    }

    int listen_fd_ = -1;
    uint16_t port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<int64_t> stall_until_ns_{0};
    std::thread accept_thread_;
    std::mutex workers_mu_;
    std::vector<std::thread> workers_;
};

// Simple JSON structural validator (balanced braces/brackets/strings)
bool is_plausible_valid_json(const std::string& s) {
    if (s.empty()) return false;
    int brace = 0;
    int bracket = 0;
    bool in_str = false;
    bool esc = false;
    for (char c : s) {
        if (in_str) {
            if (esc) { esc = false; }
            else if (c == '\\') { esc = true; }
            else if (c == '"') { in_str = false; }
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++brace;
            else if (c == '}') { if (--brace < 0) return false; }
            else if (c == '[') ++bracket;
            else if (c == ']') { if (--bracket < 0) return false; }
        }
    }
    return !in_str && brace == 0 && bracket == 0;
}

// -----------------------------------------------------------------------------
// Test 1: Metrics Percentiles, Cold Nonce Uniqueness, Incremental Chunk & SSE Parsers
// -----------------------------------------------------------------------------
void test_unit_metrics_nonces_and_parsers() {
    std::printf("[TEST 1] Unit tests: percentiles, cryptographic nonces, chunked & SSE parsers...\n");

    // Percentiles
    std::vector<double> vals = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0};
    const auto st = compute_latency_stats(vals);
    CHECK(st.count == 10, "count must be 10");
    CHECK(std::fabs(st.min_ms - 10.0) < 1e-6, "min must be 10");
    CHECK(std::fabs(st.p50_ms - 55.0) < 1e-6, "p50 must be 55");
    CHECK(std::fabs(st.max_ms - 100.0) < 1e-6, "max must be 100");
    CHECK(st.p99_ms >= 99.0 && st.p99_ms <= 100.0, "p99 must be in [99, 100]");

    // Cryptographic cold nonces: 100 calls -> 100 distinct 32-char lowercase hex strings
    std::set<std::string> nonces;
    for (int i = 0; i < 100; ++i) {
        const std::string n = generate_cold_nonce();
        CHECK(n.size() == 32, "cold nonce must be 32 hex chars");
        for (char c : n) {
            CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'), "nonce must be lowercase hex");
        }
        nonces.insert(n);
    }
    CHECK(nonces.size() == 100, "100 generated cold nonces must be 100% unique");

    // IncrementalChunkDecoder fed 1 byte at a time!
    const std::string chunked_stream = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    IncrementalChunkDecoder dec;
    std::string decoded;
    IncrementalChunkDecoder::Result last_res = IncrementalChunkDecoder::Result::Ok;
    for (size_t i = 0; i < chunked_stream.size(); ++i) {
        last_res = dec.feed(std::string_view(chunked_stream.data() + i, 1), decoded);
        CHECK(last_res != IncrementalChunkDecoder::Result::Error, "1-byte chunk decode must not fail");
    }
    CHECK(last_res == IncrementalChunkDecoder::Result::Done && dec.is_done(), "chunk decoder must finish cleanly");
    CHECK(decoded == "hello world", "decoded chunked payload must match verbatim");

    // SSE frame parsing: content, reasoning_content, tool_calls, completions text, usage, [DONE]
    const auto f1 = parse_sse_data_frame(R"({"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]})");
    CHECK(f1.has_delta_content && f1.delta_text == "Hi" && !f1.is_done, "chat content delta parse");

    const auto f2 = parse_sse_data_frame(R"({"choices":[{"delta":{"reasoning_content":"Think"},"finish_reason":null}]})");
    CHECK(f2.has_delta_content && f2.delta_text == "Think", "reasoning_content delta parse");

    const auto f3 = parse_sse_data_frame(R"({"choices":[{"delta":{"tool_calls":[{"function":{"name":"read","arguments":"{\"a\":1}"}}]},"finish_reason":"tool_calls"}]})");
    CHECK(f3.has_delta_content && f3.finish_reason == "tool_calls", "tool_calls delta & finish_reason parse");

    const auto f4 = parse_sse_data_frame(R"({"choices":[{"text":"legacy","finish_reason":"length"}]})");
    CHECK(f4.has_delta_content && f4.delta_text == "legacy" && f4.finish_reason == "length", "completions text parse");

    const auto f5 = parse_sse_data_frame(R"({"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":42,"prompt_tokens_details":{"cached_tokens":64}}})");
    CHECK(f5.has_usage && f5.prompt_tokens == 100 && f5.completion_tokens == 42 && f5.cached_tokens == 64, "usage parse");

    const auto f6 = parse_sse_data_frame("[DONE]");
    CHECK(f6.is_done, "[DONE] marker parse");

    std::printf("  [PASS] Unit tests verified.\n");
}

// -----------------------------------------------------------------------------
// Test 2: Live Loopback Concurrent Burst (N=8) + Valid JSON Report Output
// -----------------------------------------------------------------------------
void test_live_concurrent_burst() {
    std::printf("[TEST 2] Live loopback concurrent SSE burst (N=8)...\n");

    MockSseServer server;
    CHECK(server.start(), "mock SSE server failed to start");
    server.ttft_ms.store(25);
    server.token_itl_ms.store(12);
    server.tokens_per_req.store(10);

    const std::string out_json = "/tmp/caldera_test_arena_burst.json";
    std::filesystem::remove(out_json);

    ArenaConfig cfg{};
    cfg.label = "burst_n8_test";
    cfg.url = server.url();
    cfg.endpoint = "/v1/chat/completions";
    cfg.model = "inkling-2-mini";
    cfg.mode = RunMode::Warm;
    cfg.concurrency = 8;
    cfg.total_requests = 8;
    cfg.warmup_requests = 1;
    cfg.prompt_tokens = 128;
    cfg.shared_prefix_tokens = 96;
    cfg.max_tokens = 10;
    cfg.output_json_path = out_json;

    const auto res = run_arena_benchmark(cfg);
    const auto& r = res.report;
    std::printf("%s", report_summary_text(r).c_str());

    CHECK(r.total_requests == 8, "total_requests must be 8");
    CHECK(r.ok_requests == 8 && r.error_requests == 0, "all 8 requests must succeed with 0 errors");
    CHECK(r.total_completion_tokens == 80, "8 reqs x 10 tokens must equal 80 completion tokens");
    CHECK(r.total_utf8_bytes > 0 && r.utf8_kb_s > 0.0, "UTF-8 byte & KB/s metrics must be > 0");
    CHECK(r.ttft.count == 8 && r.ttft.p50_ms >= 18.0 && r.ttft.p99_ms < 250.0,
          "TTFT p50/p99 must reflect ~25ms mock server delay");
    CHECK(r.itl.count == 72 && r.itl.p50_ms >= 8.0 && r.itl.p99_ms < 100.0,
          "unbuffered ITL must have 8x9=72 samples around ~12ms");
    CHECK(r.finish_reasons.count("stop") == 1 && r.finish_reasons.at("stop") == 8,
          "finish_reason breakdown must report 8 'stop'");
    CHECK(r.steady_agg_tok_s > 100.0 && r.e2e_agg_tok_s > 50.0,
          "aggregate decode tok/s must reflect 8 concurrent streams");

    // Verify written JSON file exists and is structurally valid JSON
    std::ifstream jf(out_json);
    CHECK(jf.good(), "JSON output file must be created");
    std::ostringstream ss;
    ss << jf.rdbuf();
    const std::string json_text = ss.str();
    CHECK(is_plausible_valid_json(json_text), "output JSON must be syntactically balanced");
    CHECK(json_text.find("\"burst_n8_test\"") != std::string::npos &&
          json_text.find("\"steady_agg_tok_s\"") != std::string::npos &&
          json_text.find("\"finish_reasons\"") != std::string::npos,
          "output JSON must contain all core report keys");
    std::filesystem::remove(out_json);

    server.stop();
    std::printf("  [PASS] Live concurrent burst verified.\n");
}

// -----------------------------------------------------------------------------
// Test 3: Live Mixed-Load QoS Mode (Detects 150ms Cold-Burst Stutter!)
// -----------------------------------------------------------------------------
void test_live_mixed_qos_stutter() {
    std::printf("[TEST 3] Live Mixed-Load QoS mode (150ms cold-burst stutter detection)...\n");

    MockSseServer server;
    CHECK(server.start(), "mock SSE server failed to start");
    server.ttft_ms.store(15);
    server.token_itl_ms.store(15);
    server.tokens_per_req.store(28);    // ~420ms total foreground decode span
    server.cold_stutter_ms.store(150);  // Injects a 150ms global stall mid-stream!

    const std::string out_json = "/tmp/caldera_test_arena_mixed.json";
    std::filesystem::remove(out_json);

    ArenaConfig cfg{};
    cfg.label = "mixed_qos_150ms_stutter";
    cfg.url = server.url();
    cfg.endpoint = "/v1/chat/completions";
    cfg.model = "inkling-2-mini";
    cfg.mode = RunMode::MixedQoS;
    cfg.concurrency = 4;               // 4 steady foreground users
    cfg.prompt_tokens = 128;
    cfg.shared_prefix_tokens = 96;
    cfg.max_tokens = 28;
    cfg.bg_cold_prompt_spec = "synthetic";
    cfg.bg_cold_tokens = 2048;
    cfg.bg_max_tokens = 4;
    cfg.bg_count = 1;
    cfg.bg_delay_ms = 140;             // Inject cold burst ~140ms into steady foreground decoding
    cfg.output_json_path = out_json;

    const auto res = run_arena_benchmark(cfg);
    const auto& r = res.report;
    std::printf("%s", report_summary_text(r).c_str());

    CHECK(r.error_requests == 0, "mixed-qos run must have 0 errors");
    CHECK(r.mixed_qos.enabled, "mixed_qos report section must be enabled");
    CHECK(r.mixed_qos.bg_requests == 1 && r.mixed_qos.bg_ok == 1, "background cold burst must succeed");
    CHECK(r.mixed_qos.bg_ttft_ms >= 120.0, "background cold TTFT must capture the 150ms prefill");
    CHECK(r.mixed_qos.fg_itl_before.count > 0, "must collect foreground ITL samples BEFORE burst");
    CHECK(r.mixed_qos.fg_itl_during.count > 0, "must collect foreground ITL samples DURING burst");
    CHECK(r.mixed_qos.fg_itl_after.count > 0, "must collect foreground ITL samples AFTER burst");

    // Verify exact stutter isolation: smooth BEFORE, >= 120ms spike DURING, smooth AFTER!
    CHECK(r.mixed_qos.fg_itl_before.p99_ms < 80.0, "foreground ITL BEFORE burst must be smooth (<80ms)");
    CHECK(r.mixed_qos.fg_itl_during.max_ms >= 120.0, "foreground ITL DURING burst must capture 150ms stutter");
    CHECK(r.mixed_qos.fg_itl_during.p99_ms >= 120.0, "foreground ITL p99 DURING burst must capture 150ms stutter");
    CHECK(r.mixed_qos.fg_itl_after.p99_ms < 80.0, "foreground ITL AFTER burst must recover (<80ms)");

    // Also verify overall unbuffered ITL p99 reflects the stutter
    CHECK(r.itl.max_ms >= 120.0, "overall max ITL must capture the 150ms stutter");

    std::ifstream jf(out_json);
    std::ostringstream ss;
    ss << jf.rdbuf();
    CHECK(is_plausible_valid_json(ss.str()), "mixed-qos JSON output must be valid");
    std::filesystem::remove(out_json);

    server.stop();
    std::printf("  [PASS] Mixed-Load QoS 150ms stutter accurately captured (BEFORE p99=%.1fms -> DURING p99=%.1fms -> AFTER p99=%.1fms).\n",
                r.mixed_qos.fg_itl_before.p99_ms,
                r.mixed_qos.fg_itl_during.p99_ms,
                r.mixed_qos.fg_itl_after.p99_ms);
}

// -----------------------------------------------------------------------------
// Test 4: Legacy /v1/completions Endpoint + Anti-Gaming Cold Cache Violation Check
// -----------------------------------------------------------------------------
void test_completions_and_cold_cache_guard() {
    std::printf("[TEST 4] /v1/completions streaming + cold-cache anti-gaming violation guard...\n");

    MockSseServer server;
    CHECK(server.start(), "mock SSE server failed to start");
    server.ttft_ms.store(10);
    server.token_itl_ms.store(5);
    server.tokens_per_req.store(6);
    server.report_cached_tokens.store(0);

    ArenaConfig cfg{};
    cfg.label = "completions_cold";
    cfg.url = server.url();
    cfg.endpoint = "/v1/completions";
    cfg.model = "inkling-2-mini";
    cfg.mode = RunMode::Cold;
    cfg.concurrency = 2;
    cfg.total_requests = 4;
    cfg.prompt_tokens = 64;
    cfg.max_tokens = 6;

    const auto clean_run = run_arena_benchmark(cfg);
    CHECK(clean_run.report.ok_requests == 4 && clean_run.report.error_requests == 0,
          "/v1/completions cold run must succeed 4/4");
    CHECK(clean_run.report.cold_cache_violations == 0,
          "0 cached tokens must yield 0 cold_cache_violations");
    CHECK(clean_run.report.total_completion_tokens == 24, "4x6 = 24 completion tokens");

    // Now simulate a misconfigured/cheating server returning cached_tokens = 128 on a cold test!
    server.report_cached_tokens.store(128);
    const auto dirty_run = run_arena_benchmark(cfg);
    CHECK(dirty_run.report.cold_cache_violations == 4,
          "server reporting cached_tokens > 0 during cold run must trigger cold_cache_violations == 4");

    server.stop();
    std::printf("  [PASS] /v1/completions & cold-cache anti-gaming guard verified.\n");
}

// -----------------------------------------------------------------------------
// Test 5: QC Hardening Regressions (P0-4 Cold Tools/Budget, P1-4 Chunk Overflow,
//         Clean Completion, Coalesced Recv Anti-Gaming, Multi-Turn Union Agg)
// -----------------------------------------------------------------------------
void test_qc_hardening_regressions() {
    std::printf("[TEST 5] QC regressions (P0-4 cold tools & budget, P1-4 timing/stream/multi-turn)...\n");

    // P1-4a: Chunk hex shift overflow guard in IncrementalChunkDecoder
    {
        IncrementalChunkDecoder dec;
        std::string out;
        const auto r = dec.feed("ffffffffffffffff\r\nX\r\n", out);
        CHECK(r == IncrementalChunkDecoder::Result::Error, "P1-4 chunk hex overflow must return Error");
    }

    MockSseServer server;
    CHECK(server.start(), "mock server start");

    // P0-4: Cold requests with num_tools=138 must embed unique [COLD-NONCE:...] in tool #0
    // AND subtract tool tokens from filler so --prompt-tokens 57484 doesn't inflate to ~75.5K!
    {
        server.ttft_ms.store(5);
        server.token_itl_ms.store(2);
        server.tokens_per_req.store(4);
        server.fault_mode.store(0);

        ArenaConfig cfg{};
        cfg.label = "p0_4_cold_tools";
        cfg.url = server.url();
        cfg.endpoint = "/v1/chat/completions";
        cfg.mode = RunMode::Cold;
        cfg.concurrency = 1;
        cfg.total_requests = 2;
        cfg.prompt_tokens = 57484;
        cfg.num_tools = 138;
        cfg.max_tokens = 16;

        const auto run = run_arena_benchmark(cfg);
        CHECK(run.report.ok_requests == 2 && run.report.error_requests == 0, "P0-4 cold tools run must succeed");
        const auto bodies = server.take_captured_bodies();
        CHECK(bodies.size() == 2, "must capture 2 cold request bodies");
        const auto tpos0 = bodies[0].find("caldera_mcp_tool_0");
        const auto tpos1 = bodies[1].find("caldera_mcp_tool_0");
        CHECK(tpos0 != std::string::npos && tpos1 != std::string::npos, "tool 0 must exist in both requests");
        const std::string slice0 = bodies[0].substr(tpos0, 120);
        const std::string slice1 = bodies[1].substr(tpos1, 120);
        CHECK(slice0.find("[COLD-NONCE:") != std::string::npos && slice1.find("[COLD-NONCE:") != std::string::npos,
              "P0-4 tool #0 description must include [COLD-NONCE:...]");
        CHECK(slice0 != slice1, "P0-4 consecutive cold requests must have distinct tool #0 prefixes");
        // 57484 tokens ~= 240KB..270KB total JSON (before fix it was >315KB / ~75.5K tokens!)
        CHECK(bodies[0].size() < 285000, "P0-4 tool tokens must be subtracted from synthetic filler budget");
    }

    // P1-4b: Mid-stream crash (1 token, no finish_reason, no [DONE]) and 0-token [DONE] must FAIL (ok=false)!
    {
        server.fault_mode.store(1);
        ArenaConfig cfg{};
        cfg.url = server.url();
        cfg.mode = RunMode::Warm;
        cfg.concurrency = 1;
        cfg.total_requests = 1;
        cfg.prompt_tokens = 32;
        cfg.max_tokens = 8;
        const auto crash_run = run_arena_benchmark(cfg);
        CHECK(crash_run.report.ok_requests == 0 && crash_run.report.error_requests == 1,
              "P1-4 mid-stream crash without finish_reason/[DONE] must fail");

        server.fault_mode.store(2);
        const auto empty_run = run_arena_benchmark(cfg);
        CHECK(empty_run.report.ok_requests == 0 && empty_run.report.error_requests == 1,
              "P1-4 0-token [DONE] must fail");
    }

    // P1-4c: Coalesced single-recv burst must emit 0 fake 0.00ms ITLs and no 100k+ tok/s blowup!
    {
        server.fault_mode.store(3);
        server.ttft_ms.store(30);
        server.tokens_per_req.store(16);
        ArenaConfig cfg{};
        cfg.url = server.url();
        cfg.mode = RunMode::Warm;
        cfg.concurrency = 1;
        cfg.total_requests = 2;
        cfg.prompt_tokens = 32;
        cfg.max_tokens = 16;
        const auto coal_run = run_arena_benchmark(cfg);
        CHECK(coal_run.report.ok_requests == 2, "coalesced burst must succeed");
        CHECK(coal_run.report.itl.count == 0, "P1-4 single-recv coalesced tokens must emit 0 fake 0.00ms ITLs");
        CHECK(coal_run.report.per_user_tok_s.p50_val > 0.0 && coal_run.report.per_user_tok_s.p50_val < 2000.0,
              "P1-4 single-flush decode must fall back to honest E2E tok/s (never 100k+ blowup)");
    }

    // P1-4d: MultiTurn N=4 x 3 turns steady_agg_tok_s must reflect 4-way concurrency (NOT 1x!)
    {
        server.fault_mode.store(0);
        server.ttft_ms.store(10);
        server.token_itl_ms.store(10);
        server.tokens_per_req.store(8);
        ArenaConfig cfg{};
        cfg.url = server.url();
        cfg.mode = RunMode::MultiTurn;
        cfg.concurrency = 4;
        cfg.turns = 3;
        cfg.prompt_tokens = 64;
        cfg.shared_prefix_tokens = 32;
        cfg.max_tokens = 8;
        const auto mt_run = run_arena_benchmark(cfg);
        CHECK(mt_run.report.ok_requests == 12 && mt_run.report.error_requests == 0, "MultiTurn 4x3 must succeed 12/12");
        // Each user is ~100 tok/s (10ms ITL), so 4 concurrent users must report >200 tok/s aggregate!
        CHECK(mt_run.report.steady_agg_tok_s > 200.0,
              "P1-4 MultiTurn steady_agg_tok_s must divide by union decode span, not N*wall_time");
    }

    server.stop();
    std::printf("  [PASS] All QC arena hardening regressions verified.\n");
}

} // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    test_unit_metrics_nonces_and_parsers();
    test_live_concurrent_burst();
    test_live_mixed_qos_stutter();
    test_completions_and_cold_cache_guard();
    test_qc_hardening_regressions();

    if (g_failures == 0) {
        std::printf("\nALL ARENA TESTS PASSED (5/5 suites, 0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\nARENA TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
