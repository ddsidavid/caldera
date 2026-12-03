#pragma once

#include "caldera_http/bpe_tokenizer.hpp"
#include "caldera_http/config.hpp"
#include "caldera_http/inkling2_template.hpp"
#include "caldera_http/runtime_bridge.hpp"
#include "caldera_http/thread_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace caldera::http {

struct HttpRequestRaw {
    std::string method;
    std::string target;              // path + optional ?query
    std::string path;                // normalized path without query or trailing slash
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;

    std::string_view header(std::string_view lower_name) const noexcept;
};

/// Transparent HTTP/1.1 + SSE reverse proxy to Python `serve/server.py` for non-fast-path routes
/// (`/v1/responses`, `/v1/messages`, vision/video/documents, `/api-monitor`, `/props`, `/slots`, etc.).
bool proxy_to_python_fallback(int client_fd,
                              const HttpRequestRaw& req,
                              const std::string& fallback_host,
                              uint16_t fallback_port,
                              std::string& err);

/// Multi-reactor `kqueue` (macOS) / `epoll` (Linux) native C++20 HTTP/1.1 + SSE server.
/// Hot path (`/v1/chat/completions`, `/v1/completions`) executes 100% in C++ with zero Python/GIL:
///   I/O Reactors (kqueue/epoll) -> Compute ThreadPool (SIMD JSON + Native Inkling-2 Template + Parallel BPE)
///   -> Zero-Copy IRuntimeBridge (SPSC Token Rings) -> Direct SSE write() on Reactors.
class HttpServer {
public:
    struct Metrics {
        uint64_t requests_total = 0;
        uint64_t requests_chat = 0;
        uint64_t requests_completions = 0;
        uint64_t requests_fallback = 0;
        uint64_t requests_errors = 0;
        uint64_t prompt_tokens_total = 0;
        uint64_t completion_tokens_total = 0;
        uint64_t sse_chunks_written = 0;
    };

    HttpServer(ServerConfig cfg,
               std::shared_ptr<ParallelBpeTokenizer> tokenizer,
               std::shared_ptr<IRuntimeBridge> bridge,
               std::shared_ptr<ThreadPool> pool = nullptr);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    /// Bind TCP socket (port 0 picks ephemeral port) and start acceptor + I/O reactors.
    bool start(std::string& err);
    void stop();

    uint16_t bound_port() const noexcept { return bound_port_; }
    bool running() const noexcept { return running_.load(std::memory_order_acquire); }
    Metrics metrics() const noexcept;

private:
    struct Reactor;

    void accept_loop();
    void reactor_loop(Reactor& r);

    ServerConfig cfg_;
    std::shared_ptr<ThreadPool> pool_;
    std::shared_ptr<ParallelBpeTokenizer> tokenizer_;
    std::shared_ptr<IRuntimeBridge> bridge_;
    RawToolsCache tools_cache_;
    StableToolOrder tool_order_;
    McpGuardRuntime mcp_guard_;
    Inkling2TemplateConfig tpl_cfg_;

    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<bool> stopping_{false};
    std::thread accept_thread_;
    std::vector<std::unique_ptr<Reactor>> reactors_;
    std::atomic<size_t> rr_cursor_{0};

    // In-flight compute worker tracking (prevents use-after-free on stop() while pool tasks run)
    std::atomic<size_t> inflight_tasks_{0};
    std::mutex inflight_mu_;
    std::condition_variable inflight_cv_;

    // Burst coalescing: requests currently preparing between IO dispatch and bridge_->submit() return
    std::atomic<int> in_flight_preparing_{0};

    // Tracked Python fallback proxy threads & sockets (no detached threads or leaked sockets on stop())
    struct FallbackWorker {
        int client_fd = -1;
        std::shared_ptr<std::atomic<bool>> done;
        std::thread th;
    };
    std::mutex fallback_mu_;
    std::vector<FallbackWorker> fallback_workers_;

    // Atomic server counters
    std::atomic<uint64_t> m_req_total_{0};
    std::atomic<uint64_t> m_req_chat_{0};
    std::atomic<uint64_t> m_req_comp_{0};
    std::atomic<uint64_t> m_req_fallback_{0};
    std::atomic<uint64_t> m_req_err_{0};
    std::atomic<uint64_t> m_prompt_toks_{0};
    std::atomic<uint64_t> m_comp_toks_{0};
    std::atomic<uint64_t> m_sse_chunks_{0};
};

}  // namespace caldera::http
