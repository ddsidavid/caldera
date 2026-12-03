#include "caldera_router/consistent_hash.hpp"
#include "caldera_router/health_probe.hpp"
#include "caldera_router/json_extract.hpp"
#include "caldera_router/proxy_server.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace caldera::router;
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

struct HttpResponse {
    int status_code = 0;
    std::string raw_headers;
    std::string body;
    std::vector<double> chunk_arrival_ms; // relative to request send time
    std::map<std::string, std::string> headers_lower;

    std::string header(const std::string& lower_key) const {
        auto it = headers_lower.find(lower_key);
        return (it != headers_lower.end()) ? it->second : std::string{};
    }
};

std::string lower_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? (c - 'A' + 'a') : c));
    }
    return out;
}

std::string trim_str(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

HttpResponse http_request(
    uint16_t port,
    const std::string& method,
    const std::string& path,
    const std::string& body = "",
    const std::vector<std::pair<std::string, std::string>>& extra_headers = {},
    int timeout_ms = 5000) {
    HttpResponse resp{};
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return resp;

    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return resp;
    }

    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n";
    for (const auto& kv : extra_headers) {
        req += kv.first + ": " + kv.second + "\r\n";
    }
    if (!body.empty() || method == "POST") {
        req += "Content-Type: application/json\r\n";
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "Connection: close\r\n\r\n";
    req += body;

    const auto t0 = Clock::now();
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        if (n > 0) sent += static_cast<size_t>(n);
        else if (errno == EINTR) continue;
        else { ::close(fd); return resp; }
    }

    std::string raw;
    bool got_headers = false;
    size_t body_start = 0;
    size_t seen_data_markers = 0;
    char buf[4096];

    while (true) {
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int prc = ::poll(&pfd, 1, timeout_ms);
        if (prc <= 0) break;
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            const double now_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            raw.append(buf, static_cast<size_t>(n));
            if (!got_headers) {
                const auto hend = raw.find("\r\n\r\n");
                if (hend != std::string::npos) {
                    got_headers = true;
                    body_start = hend + 4;
                    resp.raw_headers = raw.substr(0, hend);
                }
            }
            if (got_headers) {
                // Record arrival timestamps of SSE "data:" events as they stream in real time
                size_t search_pos = body_start;
                size_t found_count = 0;
                while ((search_pos = raw.find("data: ", search_pos)) != std::string::npos) {
                    ++found_count;
                    search_pos += 6;
                }
                while (seen_data_markers < found_count) {
                    resp.chunk_arrival_ms.push_back(now_ms);
                    ++seen_data_markers;
                }
            }
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            break;
        }
    }

    ::close(fd);
    if (!got_headers) return resp;

    // Parse status code & headers
    const auto first_crlf = resp.raw_headers.find("\r\n");
    std::string status_line = (first_crlf == std::string::npos)
        ? resp.raw_headers
        : resp.raw_headers.substr(0, first_crlf);
    const auto sp1 = status_line.find(' ');
    if (sp1 != std::string::npos && sp1 + 4 <= status_line.size()) {
        resp.status_code = std::atoi(status_line.substr(sp1 + 1, 3).c_str());
    }

    size_t pos = (first_crlf == std::string::npos) ? resp.raw_headers.size() : (first_crlf + 2);
    while (pos < resp.raw_headers.size()) {
        const auto next = resp.raw_headers.find("\r\n", pos);
        std::string line = (next == std::string::npos)
            ? resp.raw_headers.substr(pos)
            : resp.raw_headers.substr(pos, next - pos);
        pos = (next == std::string::npos) ? resp.raw_headers.size() : (next + 2);
        const auto colon = line.find(':');
        if (colon != std::string::npos) {
            resp.headers_lower[lower_str(trim_str(line.substr(0, colon)))] = trim_str(line.substr(colon + 1));
        }
    }

    resp.body = raw.substr(body_start);
    return resp;
}

/// Local mock OpenAI HTTP/SSE server for loopback integration testing.
class MockBackendServer {
public:
    explicit MockBackendServer(std::string tag) : tag_(std::move(tag)) {}
    ~MockBackendServer() { stop(); }

    bool start(uint16_t port = 0) {
        if (running_.load()) return true;
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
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
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        std::lock_guard<std::mutex> lk(workers_mu_);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    uint16_t port() const { return port_; }
    std::string endpoint_id() const { return "127.0.0.1:" + std::to_string(port_); }

    std::atomic<bool> healthy{true};
    std::atomic<int> sse_chunks{4};
    std::atomic<int> sse_chunk_delay_ms{0};
    std::atomic<uint64_t> chat_requests{0};
    std::atomic<uint64_t> health_requests{0};

private:
    void accept_loop() {
        while (running_.load()) {
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            int prc = ::poll(&pfd, 1, 50);
            if (prc <= 0) continue;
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

    void handle_conn(int fd) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        std::string req;
        char buf[4096];
        size_t content_len = 0;
        size_t hend = std::string::npos;

        while (true) {
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 2000) <= 0) break;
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

        const auto sp1 = req.find(' ');
        const auto sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
        const std::string path = (sp1 != std::string::npos && sp2 != std::string::npos)
            ? req.substr(sp1 + 1, sp2 - sp1 - 1)
            : "/";

        if (path == "/early400") {
            const std::string body = "{\"error\":\"bad request from backend\"}\n";
            const std::string resp =
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            send_all(fd, resp);
            ::close(fd);
            return;
        }

        if (path == "/health") {
            ++health_requests;
            if (healthy.load()) {
                const std::string body = "{\"status\":\"ok\",\"backend\":\"" + tag_ + "\"}\n";
                const std::string resp =
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                send_all(fd, resp);
            } else {
                const std::string body = "{\"status\":\"unhealthy\"}\n";
                const std::string resp =
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                send_all(fd, resp);
            }
            ::close(fd);
            return;
        }

        ++chat_requests;
        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(fd, sse_hdr)) {
            ::close(fd);
            return;
        }

        const int nchunks = sse_chunks.load();
        const int delay = sse_chunk_delay_ms.load();
        for (int i = 0; i < nchunks; ++i) {
            if (i > 0 && delay > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay));
            }
            const std::string finish = (i + 1 == nchunks) ? "\"stop\"" : "null";
            const std::string sse =
                "data: {\"id\":\"cmpl-" + tag_ + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok" +
                std::to_string(i) + "_" + tag_ + " \"},\"finish_reason\":" + finish + "}]}\n\n";
            if (!send_all(fd, make_chunk(sse))) {
                ::close(fd);
                return;
            }
        }
        send_all(fd, make_chunk("data: [DONE]\n\n"));
        send_all(fd, "0\r\n\r\n");
        ::close(fd);
    }

    std::string tag_;
    int listen_fd_ = -1;
    uint16_t port_ = 0;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
    std::mutex workers_mu_;
    std::vector<std::thread> workers_;
};

// -----------------------------------------------------------------------------
// Test 1: JSON Key Extraction & Canonical Tools Normalization
// -----------------------------------------------------------------------------
void test_json_extraction_and_canonical_tools() {
    std::printf("[TEST 1] JSON routing key extraction & --canonical-tools...\n");

    const std::string req_tools_order_a = R"({
        "model": "inkling-2-mini",
        "tools": [
            {"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}},
            {"type":"function","function":{"name":"edit_file","description":"Edit a file","parameters":{"type":"object","properties":{"patch":{"type":"string"},"path":{"type":"string"}},"required":["path","patch"]}}}
        ],
        "messages": [
            {"role":"system","content":"Workspace Alpha MCP Agent Rules"},
            {"role":"user","content":"Fix the unit test failure in parser.cpp"}
        ]
    })";

    // Identical tools in reversed order + shuffled JSON schema keys + different short user prompt (sibling agent!)
    const std::string req_tools_order_b = R"({
        "model": "inkling-2-mini",
        "tools": [
            {"function":{"parameters":{"required":["path","patch"],"properties":{"path":{"type":"string"},"patch":{"type":"string"}},"type":"object"},"description":"Edit a file","name":"edit_file"},"type":"function"},
            {"function":{"description":"Read a file","name":"read_file","parameters":{"properties":{"limit":{"type":"integer"},"path":{"type":"string"}},"type":"object","required":["path"]}},"type":"function"}
        ],
        "messages": [
            {"role":"system","content":"Workspace Alpha MCP Agent Rules"},
            {"role":"user","content":"Refactor the consistent hash ring"}
        ]
    })";

    // Different workspace system prompt
    const std::string req_workspace_beta = R"({
        "model": "inkling-2-mini",
        "tools": [
            {"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}}
        ],
        "messages": [
            {"role":"system","content":"Workspace Beta MCP Agent Rules"},
            {"role":"user","content":"Fix the unit test failure in parser.cpp"}
        ]
    })";

    KeyExtractOptions canon_opts{};
    canon_opts.canonical_tools = true;
    canon_opts.prefix_window_bytes = 1024;

    const auto ka = extract_routing_key(req_tools_order_a, "", canon_opts);
    const auto kb = extract_routing_key(req_tools_order_b, "", canon_opts);
    const auto kbeta = extract_routing_key(req_workspace_beta, "", canon_opts);

    CHECK(ka.source == KeySource::PrefixBlock0, "req A should use PrefixBlock0");
    CHECK(kb.source == KeySource::PrefixBlock0, "req B should use PrefixBlock0");
    CHECK(ka.tools_count == 2 && kb.tools_count == 2, "both should detect 2 tools");
    CHECK(ka.canonicalized_tools && kb.canonicalized_tools, "canonicalized flag must be true");
    CHECK(ka.key == kb.key, "shuffled tools + shuffled schema keys + sibling user prompt must produce identical key under --canonical-tools");
    CHECK(ka.key != kbeta.key, "different workspace must produce different routing key");

    // Without canonicalization, reversed tool ordering produces a distinct key
    KeyExtractOptions raw_opts{};
    raw_opts.canonical_tools = false;
    const auto ka_raw = extract_routing_key(req_tools_order_a, "", raw_opts);
    const auto kb_raw = extract_routing_key(req_tools_order_b, "", raw_opts);
    CHECK(ka_raw.key != kb_raw.key, "without --canonical-tools, shuffled tools should hash differently");

    // Explicit X-Caldera-Session-Id header & JSON session_id overrides must agree and override prefix
    const auto k_hdr = extract_routing_key(req_workspace_beta, "sess-42-sticky", canon_opts);
    const std::string req_with_sid = R"({"session_id":"sess-42-sticky","messages":[{"role":"user","content":"completely different"}]})";
    const auto k_fld = extract_routing_key(req_with_sid, "", canon_opts);
    CHECK(k_hdr.source == KeySource::SessionHeader, "header override must use SessionHeader");
    CHECK(k_fld.source == KeySource::SessionField, "JSON field override must use SessionField");
    CHECK(k_hdr.key == k_fld.key, "X-Caldera-Session-Id header and JSON session_id must hash identically");

    // Completions prompt prefix window (shared 1500B Block-0 prefix + different tails)
    std::string shared_doc(1400, 'X');
    const std::string cmpl_1 = "{\"prompt\":\"" + shared_doc + "QUESTION_1\"}";
    const std::string cmpl_2 = "{\"prompt\":\"" + shared_doc + "QUESTION_2\"}";
    const auto kc1 = extract_routing_key(cmpl_1, "", canon_opts);
    const auto kc2 = extract_routing_key(cmpl_2, "", canon_opts);
    CHECK(kc1.source == KeySource::PrefixBlock0 && kc1.used_user_prefix, "completions must use Block-0 prefix window");
    CHECK(kc1.key == kc2.key, "completions sharing first 1024B prefix must hash identically");

    std::printf("  [PASS] JSON extraction & canonical tools verified.\n");
}

// -----------------------------------------------------------------------------
// Test 2: Consistent Hashing Stickiness (>98% hit rate) & Ring Stability
// -----------------------------------------------------------------------------
void test_consistent_hashing_stickiness_and_stability() {
    std::printf("[TEST 2] Consistent hashing stickiness (>98%%) & graceful topology changes...\n");

    ConsistentHashRouter router(1.25, 128);
    for (int i = 0; i < 4; ++i) {
        BackendEndpoint ep{"gpu-" + std::to_string(i), "127.0.0.1", static_cast<uint16_t>(8081 + i)};
        CHECK(router.add_backend(ep), "add_backend must succeed");
    }

    // 20 workspaces x 50 multi-turn/sibling requests = 1,000 requests
    std::map<int, std::string> workspace_primary;
    size_t sticky_matches = 0;
    constexpr int kWorkspaces = 20;
    constexpr int kTurnsPerWorkspace = 50;

    for (int turn = 0; turn < kTurnsPerWorkspace; ++turn) {
        for (int ws = 0; ws < kWorkspaces; ++ws) {
            const uint64_t key = hash64("workspace-block0-" + std::to_string(ws));
            auto choice = router.acquire(key);
            CHECK(choice.has_value(), "acquire must return healthy backend");
            if (turn == 0) {
                workspace_primary[ws] = choice->endpoint.id;
                ++sticky_matches;
            } else if (workspace_primary[ws] == choice->endpoint.id) {
                ++sticky_matches;
            }
            router.release(choice->backend_token, 512, false);
        }
    }

    const double stickiness = static_cast<double>(sticky_matches) / static_cast<double>(kWorkspaces * kTurnsPerWorkspace);
    const auto snap = router.snapshot();
    std::printf("  Stickiness = %.2f%%, router hit_rate = %.2f%%, total_routed = %llu\n",
                stickiness * 100.0, snap.hit_rate * 100.0, static_cast<unsigned long long>(snap.total_routed));
    CHECK(stickiness >= 0.98, "shared-prefix stickiness must be >= 98%");
    CHECK(snap.hit_rate >= 0.98, "router primary hit_rate must be >= 98%");

    // Verify all 4 GPUs got utilized across 200 distinct workspaces (ring balance)
    std::map<std::string, int> dist;
    std::vector<std::string> mapping_before(200);
    for (int i = 0; i < 200; ++i) {
        auto choice = router.acquire(hash64("distinct-ws-" + std::to_string(i)));
        CHECK(choice.has_value(), "acquire must succeed");
        dist[choice->endpoint.id]++;
        mapping_before[static_cast<size_t>(i)] = choice->endpoint.id;
        router.release(choice->backend_token);
    }
    CHECK(dist.size() == 4, "all 4 backends must receive traffic");
    for (const auto& kv : dist) {
        CHECK(kv.second >= 25 && kv.second <= 80, "128-vnode ring distribution should be balanced");
    }

    // Graceful removal of gpu-3: keys on gpu-0..2 must stay pinned to their exact backend!
    CHECK(router.remove_backend("gpu-3"), "remove_backend must succeed");
    size_t unchanged_non_removed = 0;
    size_t total_non_removed = 0;
    for (int i = 0; i < 200; ++i) {
        auto choice = router.acquire(hash64("distinct-ws-" + std::to_string(i)));
        CHECK(choice.has_value(), "acquire after removal must succeed");
        CHECK(choice->endpoint.id != "gpu-3", "removed backend must not be selected");
        if (mapping_before[static_cast<size_t>(i)] != "gpu-3") {
            ++total_non_removed;
            if (choice->endpoint.id == mapping_before[static_cast<size_t>(i)]) {
                ++unchanged_non_removed;
            }
        }
        router.release(choice->backend_token);
    }
    CHECK(unchanged_non_removed == total_non_removed, "consistent hashing must preserve 100% of unaffected keys on removal");

    // Graceful re-addition of gpu-3 restores original mapping
    CHECK(router.add_backend(BackendEndpoint{"gpu-3", "127.0.0.1", 8084}), "re-add must succeed");
    size_t restored = 0;
    for (int i = 0; i < 200; ++i) {
        auto choice = router.acquire(hash64("distinct-ws-" + std::to_string(i)));
        CHECK(choice.has_value(), "acquire after re-add must succeed");
        if (choice->endpoint.id == mapping_before[static_cast<size_t>(i)]) ++restored;
        router.release(choice->backend_token);
    }
    CHECK(restored == 200, "re-adding backend must restore 100% of consistent ring mappings");

    std::printf("  [PASS] Stickiness (100%%) & consistent ring stability verified.\n");
}

// -----------------------------------------------------------------------------
// Test 3: Bounded-Load Spillover (CH-BL cap = 1.25x)
// -----------------------------------------------------------------------------
void test_bounded_load_spillover() {
    std::printf("[TEST 3] CH-BL bounded-load spillover (cap = 1.25x)...\n");

    ConsistentHashRouter router(1.25, 128);
    for (int i = 0; i < 4; ++i) {
        router.add_backend(BackendEndpoint{"gpu-" + std::to_string(i), "127.0.0.1", static_cast<uint16_t>(9001 + i)});
    }

    const uint64_t hot_key = hash64("mega-tenant-shared-block0");
    std::vector<RouteChoice> active;
    std::map<std::string, int> per_gpu_inflight;
    constexpr int kBurst = 16;

    // Acquire 16 simultaneous in-flight leases on the EXACT SAME hot key!
    for (int i = 0; i < kBurst; ++i) {
        auto choice = router.acquire(hot_key);
        CHECK(choice.has_value(), "acquire during burst must succeed");
        per_gpu_inflight[choice->endpoint.id]++;
        active.push_back(*choice);
    }

    const auto snap_peak = router.snapshot();
    const int64_t expected_final_cap = static_cast<int64_t>(std::ceil(1.25 * static_cast<double>(kBurst) / 4.0)); // ceil(5.0) = 5
    int max_per_gpu = 0;
    for (const auto& kv : per_gpu_inflight) {
        if (kv.second > max_per_gpu) max_per_gpu = kv.second;
    }

    std::printf("  Peak 16-way hot-key distribution: GPUs used=%zu, max_on_one_gpu=%d (cap=%lld), spillovers=%llu\n",
                per_gpu_inflight.size(), max_per_gpu, static_cast<long long>(expected_final_cap),
                static_cast<unsigned long long>(snap_peak.spillover_total));

    CHECK(snap_peak.total_in_flight == kBurst, "total_in_flight must equal 16");
    CHECK(snap_peak.spillover_total > 0, "hot-key burst must trigger CH-BL spillover");
    CHECK(per_gpu_inflight.size() == 4, "16 concurrent requests across 4 GPUs with cap=1.25x must spread across all 4 GPUs");
    CHECK(max_per_gpu <= expected_final_cap, "no backend may exceed CH-BL cap = ceil(1.25 * 16 / 4) = 5");

    // Release all leases and verify counters return to 0 and primary affinity resumes
    for (const auto& rc : active) {
        router.release(rc.backend_token, 1024, false);
    }
    const auto snap_idle = router.snapshot();
    CHECK(snap_idle.total_in_flight == 0, "all in-flight counts must return to 0 after release");

    auto after = router.acquire(hot_key);
    CHECK(after.has_value() && after->is_primary_hit && !after->is_spillover,
          "after burst drains, hot key must hit its primary backend again");
    router.release(after->backend_token);

    std::printf("  [PASS] Bounded-load spillover verified.\n");
}

// -----------------------------------------------------------------------------
// Test 4: Live Loopback Integration Tests (2 Mock SSE Servers)
// -----------------------------------------------------------------------------
void test_live_loopback_proxy_and_failover() {
    std::printf("[TEST 4] Live loopback SSE proxy, stickiness, spillover, failover & recovery...\n");

    MockBackendServer mock_a("A");
    MockBackendServer mock_b("B");
    CHECK(mock_a.start(0), "mock backend A failed to start");
    CHECK(mock_b.start(0), "mock backend B failed to start");

    ConsistentHashRouter router(1.25, 128);
    router.add_backend(BackendEndpoint{mock_a.endpoint_id(), "127.0.0.1", mock_a.port()}, true);
    router.add_backend(BackendEndpoint{mock_b.endpoint_id(), "127.0.0.1", mock_b.port()}, true);

    HealthProbeConfig hcfg{};
    hcfg.path = "/health";
    hcfg.interval_ms = 100;
    hcfg.timeout_ms = 300;
    hcfg.unhealthy_threshold = 2;
    hcfg.healthy_threshold = 1;
    HealthProber prober(router, hcfg);

    ProxyServerConfig pcfg{};
    pcfg.bind_host = "127.0.0.1";
    pcfg.bind_port = 0; // Ephemeral port
    pcfg.key_opts.canonical_tools = true;
    pcfg.key_opts.prefix_window_bytes = 1024;
    pcfg.connect_timeout_ms = 1000;
    ProxyServer proxy(router, pcfg);

    CHECK(proxy.start(), "proxy failed to start");
    prober.start();
    const uint16_t router_port = proxy.bound_port();
    std::printf("  Router listening on 127.0.0.1:%u -> backends A(:%u), B(:%u)\n",
                static_cast<unsigned>(router_port),
                static_cast<unsigned>(mock_a.port()),
                static_cast<unsigned>(mock_b.port()));

    // --- 4a: Live shared-prefix stickiness (including shuffled tools with --canonical-tools) ---
    const std::string body_ws1_a = R"({
        "model":"inkling-2-mini","stream":true,
        "tools":[
            {"type":"function","function":{"name":"alpha","parameters":{"type":"object","properties":{"x":{"type":"string"},"y":{"type":"integer"}}}}},
            {"type":"function","function":{"name":"beta","parameters":{"type":"object","properties":{"z":{"type":"boolean"}}}}}
        ],
        "messages":[{"role":"system","content":"Shared Caldera Workspace #1"},{"role":"user","content":"Turn 1"}]
    })";
    const std::string body_ws1_b = R"({
        "model":"inkling-2-mini","stream":true,
        "tools":[
            {"function":{"parameters":{"properties":{"z":{"type":"boolean"}},"type":"object"},"name":"beta"},"type":"function"},
            {"function":{"name":"alpha","parameters":{"properties":{"y":{"type":"integer"},"x":{"type":"string"}},"type":"object"}},"type":"function"}
        ],
        "messages":[{"role":"system","content":"Shared Caldera Workspace #1"},{"role":"user","content":"Turn 2 sibling"}]
    })";

    std::string sticky_backend;
    int sticky_ok = 0;
    for (int i = 0; i < 20; ++i) {
        const auto& payload = (i % 2 == 0) ? body_ws1_a : body_ws1_b;
        const auto r = http_request(router_port, "POST", "/v1/chat/completions", payload);
        CHECK(r.status_code == 200, "live chat completions must return 200");
        CHECK(r.body.find("data: [DONE]") != std::string::npos, "SSE response must include [DONE]");
        auto it = r.headers_lower.find("x-caldera-backend");
        CHECK(it != r.headers_lower.end() && !it->second.empty(), "response must contain X-Caldera-Backend header");
        if (i == 0) sticky_backend = it->second;
        if (it->second == sticky_backend) ++sticky_ok;
    }
    std::printf("  [4a] Live shared-prefix stickiness: %d/20 pinned to %s\n", sticky_ok, sticky_backend.c_str());
    CHECK(sticky_ok == 20, "all 20 shared-prefix requests (even with shuffled tools) must stick to same backend");

    // --- 4b: Live zero-buffering SSE pass-through timing verification ---
    mock_a.sse_chunks.store(5);
    mock_b.sse_chunks.store(5);
    mock_a.sse_chunk_delay_ms.store(35);
    mock_b.sse_chunk_delay_ms.store(35);

    const auto sse_r = http_request(router_port, "POST", "/v1/chat/completions", body_ws1_a);
    CHECK(sse_r.status_code == 200, "streaming SSE request must return 200");
    CHECK(sse_r.chunk_arrival_ms.size() >= 5, "must receive all SSE chunks + [DONE]");
    const double first_ms = sse_r.chunk_arrival_ms.front();
    const double last_ms = sse_r.chunk_arrival_ms.back();
    const double span_ms = last_ms - first_ms;
    std::printf("  [4b] Zero-buffering SSE: %zu events, first=%.1f ms, last=%.1f ms, stream_span=%.1f ms\n",
                sse_r.chunk_arrival_ms.size(), first_ms, last_ms, span_ms);
    CHECK(span_ms >= 90.0, "SSE events must stream incrementally across ~140ms rather than buffering until EOF");
    CHECK(first_ms < 80.0, "first SSE chunk must be forwarded immediately with zero buffering");

    // --- 4c: Live bounded-load spillover across 2 backends over TCP ---
    mock_a.sse_chunks.store(4);
    mock_b.sse_chunks.store(4);
    mock_a.sse_chunk_delay_ms.store(60);
    mock_b.sse_chunk_delay_ms.store(60);

    std::vector<std::future<HttpResponse>> futs;
    for (int i = 0; i < 4; ++i) {
        futs.push_back(std::async(std::launch::async, [&, i] {
            // Slight stagger guarantees all 4 overlap in flight while sequential acquisitions trigger CH-BL cap
            std::this_thread::sleep_for(std::chrono::milliseconds(i * 10));
            return http_request(router_port, "POST", "/v1/chat/completions", body_ws1_a);
        }));
    }
    std::map<std::string, int> burst_backends;
    int spillover_headers = 0;
    for (auto& f : futs) {
        const auto r = f.get();
        CHECK(r.status_code == 200, "concurrent burst request must return 200");
        CHECK(r.body.find("data: [DONE]") != std::string::npos, "concurrent SSE must finish cleanly");
        burst_backends[r.header("x-caldera-backend")]++;
        if (r.header("x-caldera-route-spillover") == "1") ++spillover_headers;
    }
    std::printf("  [4c] Live CH-BL burst across 2 backends: distinct_backends=%zu, spillover_headers=%d\n",
                burst_backends.size(), spillover_headers);
    CHECK(burst_backends.size() == 2 && spillover_headers >= 1,
          "4 concurrent hot-key SSE streams across 2 backends must trigger CH-BL spillover");

    // Check /metrics JSON endpoint
    const auto met = http_request(router_port, "GET", "/metrics");
    CHECK(met.status_code == 200, "GET /metrics must return 200");
    CHECK(met.body.find("\"spillover_total\"") != std::string::npos &&
          met.body.find("\"hit_rate\"") != std::string::npos &&
          met.body.find("\"backends\"") != std::string::npos,
          "/metrics must contain expected JSON telemetry fields");

    // --- 4d: Live backend failure + seamless failover + active health probe recovery ---
    mock_a.sse_chunk_delay_ms.store(0);
    mock_b.sse_chunk_delay_ms.store(0);

    // Kill whichever backend currently owns the sticky key!
    MockBackendServer& victim = (sticky_backend == mock_a.endpoint_id()) ? mock_a : mock_b;
    MockBackendServer& survivor = (sticky_backend == mock_a.endpoint_id()) ? mock_b : mock_a;
    const uint16_t victim_port = victim.port();

    std::printf("  [4d] Stopping primary backend %s to test live failover...\n", victim.endpoint_id().c_str());
    victim.stop();

    // Immediately fire request on the SAME sticky key (before health probe even completes -> instant connect failover!)
    const auto fail_r = http_request(router_port, "POST", "/v1/chat/completions", body_ws1_a);
    CHECK(fail_r.status_code == 200, "request must seamlessly fail over to surviving backend with 200 OK");
    CHECK(fail_r.body.find("data: [DONE]") != std::string::npos, "failover SSE stream must complete cleanly");
    CHECK(fail_r.header("x-caldera-backend") == survivor.endpoint_id(),
          "failover request must be served by surviving backend");

    // Wait briefly for active health prober to observe failure
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    const auto health_degraded = http_request(router_port, "GET", "/health");
    CHECK(health_degraded.status_code == 200, "/health must still be 200 with 1 healthy backend");
    CHECK(health_degraded.body.find("\"healthy_backends\":1") != std::string::npos,
          "/health must report healthy_backends:1 while victim is down");

    // Restart victim on same port and verify active health prober automatically restores it!
    CHECK(victim.start(victim_port), "victim backend must restart cleanly on same port");
    bool recovered = false;
    for (int attempt = 0; attempt < 25; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        const auto h = http_request(router_port, "GET", "/health");
        if (h.body.find("\"healthy_backends\":2") != std::string::npos) {
            recovered = true;
            break;
        }
    }
    CHECK(recovered, "active health prober must recover restarted backend back to healthy_backends:2");

    // Subsequent request on sticky key returns to the recovered primary!
    const auto back_r = http_request(router_port, "POST", "/v1/chat/completions", body_ws1_a);
    CHECK(back_r.status_code == 200 && back_r.header("x-caldera-backend") == victim.endpoint_id(),
          "recovered primary backend must reclaim its sticky prefix traffic");

    prober.stop();
    proxy.stop();
    mock_a.stop();
    mock_b.stop();
    std::printf("  [PASS] Live loopback SSE proxy, stickiness, spillover, failover & recovery verified.\n");
}

// -----------------------------------------------------------------------------
// Test 5: QC Hardening Regressions (P0-1 Chunked Overflow, P0-2 No False Blackout,
//         P1-1 Half-Close & Trailing Bytes, P2-2 Admin Normalize & Early 413/400)
// -----------------------------------------------------------------------------
std::string raw_tcp_exchange(uint16_t port, const std::string& raw_req, bool half_close_write = false) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return {};
    }
    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
        if (n > 0) sent += static_cast<size_t>(n);
        else if (errno == EINTR) continue;
        else { ::close(fd); return {}; }
    }
    if (half_close_write) {
        ::shutdown(fd, SHUT_WR);
    }
    std::string out;
    char buf[4096];
    while (true) {
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        if (::poll(&pfd, 1, 3000) <= 0) break;
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) out.append(buf, static_cast<size_t>(n));
        else if (n == 0) break;
        else if (errno == EINTR) continue;
        else break;
    }
    ::close(fd);
    return out;
}

void test_qc_hardening_regressions() {
    std::printf("[TEST 5] QC regressions (P0-1 chunk overflow, P0-2 4xx health, P1-1 SHUT_WR/trailing, P2-2 admin/CL)...\n");

    MockBackendServer mock_a("A");
    MockBackendServer mock_b("B");
    CHECK(mock_a.start(0), "mock A start");
    CHECK(mock_b.start(0), "mock B start");

    ConsistentHashRouter router(1.25, 128);
    router.add_backend(BackendEndpoint{mock_a.endpoint_id(), "127.0.0.1", mock_a.port()}, true);
    router.add_backend(BackendEndpoint{mock_b.endpoint_id(), "127.0.0.1", mock_b.port()}, true);

    ProxyServerConfig pcfg{};
    pcfg.bind_host = "127.0.0.1";
    pcfg.bind_port = 0;
    pcfg.max_request_body_bytes = 1024 * 1024;
    ProxyServer proxy(router, pcfg);
    CHECK(proxy.start(), "proxy start");
    const uint16_t port = proxy.bound_port();

    // P0-1: Malformed chunked hex overflow payload ("1\r\nA\r\nffffffffffffffff\r\nZ") -> clean HTTP 400, zero crash!
    {
        const std::string evil =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n"
            "1\r\nA\r\nffffffffffffffff\r\nZ";
        const std::string resp = raw_tcp_exchange(port, evil);
        CHECK(resp.find("HTTP/1.1 400") != std::string::npos, "P0-1 chunked hex overflow must return HTTP 400");
        const auto alive = http_request(port, "GET", "/health");
        CHECK(alive.status_code == 200, "router must remain alive and healthy after P0-1 payload");
    }

    // P0-2: Backend early 400 rejection must forward 400 cleanly and NOT mark any backend unhealthy!
    {
        for (int i = 0; i < 4; ++i) {
            const auto r = http_request(port, "POST", "/early400", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
            CHECK(r.status_code == 400, "P0-2 backend 400 must be forwarded as 400");
            CHECK(r.body.find("bad request from backend") != std::string::npos, "P0-2 400 body must be preserved");
        }
        const auto h = http_request(port, "GET", "/health");
        CHECK(h.status_code == 200 && h.body.find("\"healthy_backends\":2") != std::string::npos,
              "P0-2 backend 400 responses must keep all 2 backends healthy");
    }

    // P1-1a: Client half-close (`shutdown(SHUT_WR)`) immediately after sending complete request must succeed!
    {
        const std::string body = R"({"messages":[{"role":"user","content":"half-close test"}]})";
        const std::string raw =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        const std::string resp = raw_tcp_exchange(port, raw, /*half_close_write=*/true);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos && resp.find("data: [DONE]") != std::string::npos,
              "P1-1 SHUT_WR half-closed client request must return full 200 OK SSE response");
    }

    // P1-1b: Request with trailing bytes past Content-Length must succeed cleanly (no MSG_PEEK spin!).
    {
        mock_a.sse_chunks.store(3);
        mock_b.sse_chunks.store(3);
        mock_a.sse_chunk_delay_ms.store(15);
        mock_b.sse_chunk_delay_ms.store(15);
        const std::string body = R"({"messages":[{"role":"user","content":"trailing bytes"}]})";
        const std::string raw =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body + "\r\nEXTRA";
        const std::string resp = raw_tcp_exchange(port, raw);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos && resp.find("data: [DONE]") != std::string::npos,
              "P1-1 request with trailing bytes must complete cleanly");
        mock_a.sse_chunk_delay_ms.store(0);
        mock_b.sse_chunk_delay_ms.store(0);
    }

    // P2-2: Negative Content-Length -> 400; oversized Content-Length -> early 413; normalized admin add/remove!
    {
        const std::string neg_cl =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -1\r\nConnection: close\r\n\r\n";
        CHECK(raw_tcp_exchange(port, neg_cl).find("HTTP/1.1 400") != std::string::npos,
              "P2-2 negative Content-Length must return 400");

        const std::string huge_cl =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999\r\nConnection: close\r\n\r\n";
        CHECK(raw_tcp_exchange(port, huge_cl).find("HTTP/1.1 413") != std::string::npos,
              "P2-2 oversized Content-Length must return early 413");

        const auto add_r = http_request(port, "POST", "/admin/backends/add", R"({"backend":"http://127.0.0.1:19999"})");
        CHECK(add_r.status_code == 200 && add_r.body.find("\"added\":true") != std::string::npos,
              "P2-2 admin add http://127.0.0.1:19999 must succeed");
        const auto rem_r = http_request(port, "POST", "/admin/backends/remove", R"({"backend":"127.0.0.1:19999"})");
        CHECK(rem_r.status_code == 200 && rem_r.body.find("\"removed\":true") != std::string::npos,
              "P2-2 admin remove must normalize spec matching add");
    }

    proxy.stop();
    mock_a.stop();
    mock_b.stop();
    std::printf("  [PASS] All QC router hardening regressions verified.\n");
}

} // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    test_json_extraction_and_canonical_tools();
    test_consistent_hashing_stickiness_and_stability();
    test_bounded_load_spillover();
    test_live_loopback_proxy_and_failover();
    test_qc_hardening_regressions();

    if (g_failures == 0) {
        std::printf("\nALL ROUTER TESTS PASSED (5/5 suites, 0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\nROUTER TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
