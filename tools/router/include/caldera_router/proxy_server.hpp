#pragma once

#include "caldera_router/consistent_hash.hpp"
#include "caldera_router/health_probe.hpp"
#include "caldera_router/json_extract.hpp"
#include "caldera_router/poller.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace caldera::router {

struct ProxyServerConfig {
    std::string bind_host = "127.0.0.1";
    uint16_t bind_port = 8080; // 0 = ephemeral OS-assigned port
    KeyExtractOptions key_opts{};
    int connect_timeout_ms = 3000;
    int io_idle_timeout_ms = 300000; // 5 minutes for long SSE generations
    size_t max_request_body_bytes = 64ULL * 1024ULL * 1024ULL;
    size_t max_header_bytes = 64ULL * 1024ULL;
    bool mark_unhealthy_on_connect_refused = true;
};

/// Non-blocking single-reactor POSIX HTTP/1.1 + zero-buffering SSE reverse proxy.
class ProxyServer {
public:
    ProxyServer(ConsistentHashRouter& router, ProxyServerConfig cfg);
    ~ProxyServer();

    ProxyServer(const ProxyServer&) = delete;
    ProxyServer& operator=(const ProxyServer&) = delete;

    /// Bind socket and start background reactor thread. Returns false on bind/listen failure.
    bool start();

    /// Wake reactor and cleanly shut down all sockets and background thread.
    void stop();

    bool is_running() const noexcept { return running_.load(); }
    uint16_t bound_port() const noexcept { return bound_port_; }

private:
    enum class FdKind : uintptr_t {
        Listener = 0,
        Wakeup = 1,
        Client = 2,
        Backend = 3,
    };

    static void* encode_udata(uint64_t conn_id, FdKind kind) noexcept {
        return reinterpret_cast<void*>((conn_id << 2) | static_cast<uintptr_t>(kind));
    }

    static FdKind decode_kind(void* p) noexcept {
        return static_cast<FdKind>(reinterpret_cast<uintptr_t>(p) & 3ULL);
    }

    static uint64_t decode_conn_id(void* p) noexcept {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p) >> 2);
    }

    struct ProxyConn;

    void reactor_loop();
    void wake_reactor();
    void accept_pending();

    void handle_client_event(ProxyConn& c, const PollEvent& ev);
    void handle_backend_event(ProxyConn& c, const PollEvent& ev);

    void process_client_request(ProxyConn& c);
    bool handle_local_endpoint(ProxyConn& c);
    void start_local_response(ProxyConn& c, int status, const char* reason,
                              const std::string& content_type, const std::string& body);

    bool try_connect_backend(ProxyConn& c);
    void handle_backend_failure(ProxyConn& c, bool mark_unhealthy);
    bool drain_backend_readable(ProxyConn& c);
    void flush_to_client(ProxyConn& c);
    void flush_to_backend(ProxyConn& c);
    void close_backend_only(ProxyConn& c, bool had_error);
    void close_conn(ProxyConn& c, bool had_error);
    void update_poll_interests(ProxyConn& c);
    void sweep_timeouts();

    ConsistentHashRouter& router_;
    ProxyServerConfig cfg_;

    int listen_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};
    uint16_t bound_port_ = 0;

    Poller poller_;
    std::atomic<bool> running_{false};
    std::thread reactor_thread_;
    std::chrono::steady_clock::time_point start_time_{};

    uint64_t next_conn_id_ = 1;
    std::unordered_map<uint64_t, std::unique_ptr<ProxyConn>> conns_;
};

} // namespace caldera::router
