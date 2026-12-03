#include "caldera_router/proxy_server.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace caldera::router {

namespace {

using Clock = std::chrono::steady_clock;

bool set_nonblocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void tune_tcp_socket(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

ssize_t send_nosig(int fd, const void* buf, size_t len) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    return ::send(fd, buf, len, flags);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string_view trim_sv(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

/// Incremental HTTP/1.1 chunked transfer decoder for incoming request bodies.
enum class ChunkDecodeStatus { NeedMore, Complete, Error };

ChunkDecodeStatus try_decode_chunked(std::string_view raw, std::string& decoded, size_t max_body_bytes) {
    decoded.clear();
    size_t pos = 0;
    while (true) {
        const auto crlf = raw.find("\r\n", pos);
        if (crlf == std::string_view::npos) return ChunkDecodeStatus::NeedMore;
        std::string_view size_line = raw.substr(pos, crlf - pos);
        if (const auto semi = size_line.find(';'); semi != std::string_view::npos) {
            size_line = size_line.substr(0, semi);
        }
        size_line = trim_sv(size_line);
        if (size_line.empty()) return ChunkDecodeStatus::Error;
        size_t chunk_len = 0;
        for (char c : size_line) {
            if (chunk_len > (max_body_bytes >> 4)) return ChunkDecodeStatus::Error;
            chunk_len <<= 4;
            if (c >= '0' && c <= '9') chunk_len |= static_cast<size_t>(c - '0');
            else if (c >= 'a' && c <= 'f') chunk_len |= static_cast<size_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') chunk_len |= static_cast<size_t>(10 + (c - 'A'));
            else return ChunkDecodeStatus::Error;
        }
        pos = crlf + 2;
        if (chunk_len == 0) {
            // Expect terminating CRLF (or trailers followed by CRLFCRLF)
            if (raw.size() - pos >= 2 && raw.substr(pos, 2) == "\r\n") {
                return ChunkDecodeStatus::Complete;
            }
            const auto end_trailers = raw.find("\r\n\r\n", pos);
            if (end_trailers != std::string_view::npos) {
                return ChunkDecodeStatus::Complete;
            }
            return ChunkDecodeStatus::NeedMore;
        }
        if (chunk_len > max_body_bytes || decoded.size() > max_body_bytes - chunk_len) {
            return ChunkDecodeStatus::Error;
        }
        if (raw.size() - pos < 2 || raw.size() - pos - 2 < chunk_len) return ChunkDecodeStatus::NeedMore;
        decoded.append(raw.data() + pos, chunk_len);
        pos += chunk_len;
        if (raw[pos] != '\r' || raw[pos + 1] != '\n') return ChunkDecodeStatus::Error;
        pos += 2;
    }
}

/// Start a non-blocking TCP connect to host:port. Returns socket fd (>=0) and sets `connected_now`.
int begin_nonblocking_connect(const std::string& host, uint16_t port, bool& connected_now) {
    connected_now = false;

    // Fast path for numeric IPv4 (zero getaddrinfo overhead on loopback / direct IP backends)
    struct sockaddr_in sin{};
    sin.sin_family = AF_INET;
    sin.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &sin.sin_addr) == 1) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        set_nonblocking(fd);
        tune_tcp_socket(fd);
        int rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&sin), sizeof(sin));
        if (rc == 0) {
            connected_now = true;
            return fd;
        }
        if (errno == EINPROGRESS) {
            return fd;
        }
        ::close(fd);
        return -1;
    }

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return -1;
    }

    int sock = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        int fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        set_nonblocking(fd);
        tune_tcp_socket(fd);
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        if (rc == 0) {
            connected_now = true;
            sock = fd;
            break;
        }
        if (errno == EINPROGRESS) {
            sock = fd;
            break;
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);
    return sock;
}

/// Extract simple backend string from JSON `{"backend":"host:port"}` or raw `host:port`.
std::string extract_admin_backend_spec(std::string_view body) {
    body = trim_sv(body);
    if (body.empty()) return {};
    if (body.front() != '{') {
        return std::string(body);
    }
    const auto key_pos = body.find("\"backend\"");
    if (key_pos == std::string_view::npos) return {};
    const auto colon = body.find(':', key_pos + 9);
    if (colon == std::string_view::npos) return {};
    const auto q1 = body.find('"', colon + 1);
    if (q1 == std::string_view::npos) return {};
    const auto q2 = body.find('"', q1 + 1);
    if (q2 == std::string_view::npos) return {};
    return std::string(body.substr(q1 + 1, q2 - q1 - 1));
}

} // namespace

struct ProxyServer::ProxyConn {
    enum class State {
        ReadingReqHeaders,
        ReadingReqBody,
        ConnectingBackend,
        SendingReqToBackend,
        StreamingResponse,
        SendingLocalResponse,
        Closed,
    };

    uint64_t id = 0;
    int client_fd = -1;
    int backend_fd = -1;
    State state = State::ReadingReqHeaders;
    Clock::time_point last_activity = Clock::now();
    Clock::time_point connect_started{};

    // Client request parsing
    std::string req_raw;
    size_t req_header_end = 0;
    std::string method;
    std::string target;
    std::string http_version;
    std::vector<std::pair<std::string, std::string>> req_headers;
    std::string session_header;
    bool req_is_chunked = false;
    size_t req_content_length = 0;
    bool client_eof = false;
    std::string req_body;

    // Routing state
    RoutingKeyResult route_key{};
    bool has_lease = false;
    RouteChoice lease{};
    std::unordered_set<std::string> tried_backends;

    // Upstream write buffer
    std::string to_backend;
    size_t to_backend_off = 0;

    // Downstream write buffer (zero-buffering: flushed immediately on every recv)
    bool resp_headers_forwarded = false;
    std::string resp_header_buf;
    std::string to_client;
    size_t to_client_off = 0;
    bool backend_eof = false;
    uint64_t bytes_proxied = 0;
};

ProxyServer::ProxyServer(ConsistentHashRouter& router, ProxyServerConfig cfg)
    : router_(router), cfg_(std::move(cfg)) {}

ProxyServer::~ProxyServer() {
    stop();
}

bool ProxyServer::start() {
    if (running_.load()) return true;

    std::signal(SIGPIPE, SIG_IGN);

    if (!poller_.init()) return false;

    if (::pipe(wake_pipe_) != 0) {
        poller_.close_poller();
        return false;
    }
    set_nonblocking(wake_pipe_[0]);
    set_nonblocking(wake_pipe_[1]);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        ::close(wake_pipe_[0]);
        ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        poller_.close_poller();
        return false;
    }

    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    set_nonblocking(listen_fd_);

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.bind_port);
    if (cfg_.bind_host.empty() || cfg_.bind_host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, cfg_.bind_host.c_str(), &addr.sin_addr) != 1) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        ::close(wake_pipe_[0]);
        ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        poller_.close_poller();
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listen_fd_, 1024) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        ::close(wake_pipe_[0]);
        ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        poller_.close_poller();
        return false;
    }

    struct sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = cfg_.bind_port;
    }

    poller_.update(listen_fd_, true, false, encode_udata(0, FdKind::Listener));
    poller_.update(wake_pipe_[0], true, false, encode_udata(0, FdKind::Wakeup));

    start_time_ = Clock::now();
    running_.store(true);
    reactor_thread_ = std::thread([this] { reactor_loop(); });
    return true;
}

void ProxyServer::wake_reactor() {
    if (wake_pipe_[1] >= 0) {
        const char b = 1;
        const ssize_t ignored = ::write(wake_pipe_[1], &b, 1);
        (void)ignored;
    }
}

void ProxyServer::stop() {
    if (!running_.exchange(false)) return;
    wake_reactor();
    if (reactor_thread_.joinable()) {
        reactor_thread_.join();
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (wake_pipe_[0] >= 0) {
        ::close(wake_pipe_[0]);
        wake_pipe_[0] = -1;
    }
    if (wake_pipe_[1] >= 0) {
        ::close(wake_pipe_[1]);
        wake_pipe_[1] = -1;
    }
    poller_.close_poller();
}

void ProxyServer::reactor_loop() {
    std::vector<PollEvent> events;
    std::vector<uint64_t> closed_ids;

    while (running_.load()) {
        const int n = poller_.wait(events, 50);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        closed_ids.clear();

        for (const auto& ev : events) {
            const FdKind kind = decode_kind(ev.udata);
            if (kind == FdKind::Listener) {
                accept_pending();
                continue;
            }
            if (kind == FdKind::Wakeup) {
                char drain[64];
                while (::read(wake_pipe_[0], drain, sizeof(drain)) > 0) {}
                continue;
            }
            const uint64_t cid = decode_conn_id(ev.udata);
            auto it = conns_.find(cid);
            if (it == conns_.end() || it->second->state == ProxyConn::State::Closed) {
                continue;
            }
            ProxyConn& c = *it->second;
            if (kind == FdKind::Client) {
                handle_client_event(c, ev);
            } else if (kind == FdKind::Backend) {
                handle_backend_event(c, ev);
            }
            if (c.state == ProxyConn::State::Closed) {
                closed_ids.push_back(cid);
            }
        }

        for (uint64_t cid : closed_ids) {
            conns_.erase(cid);
        }

        sweep_timeouts();
    }

    // Drain and release all active connections cleanly on shutdown
    for (auto& kv : conns_) {
        if (kv.second && kv.second->state != ProxyConn::State::Closed) {
            close_conn(*kv.second, false);
        }
    }
    conns_.clear();
}

void ProxyServer::accept_pending() {
    while (true) {
        struct sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        int cfd = ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&ss), &slen);
        if (cfd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            if (errno == EINTR) continue;
            break;
        }
        set_nonblocking(cfd);
        tune_tcp_socket(cfd);

        auto c = std::make_unique<ProxyConn>();
        c->id = next_conn_id_++;
        c->client_fd = cfd;
        c->state = ProxyConn::State::ReadingReqHeaders;
        c->last_activity = Clock::now();
        ProxyConn* ptr = c.get();
        conns_.emplace(c->id, std::move(c));
        update_poll_interests(*ptr);
    }
}

void ProxyServer::update_poll_interests(ProxyConn& c) {
    if (c.state == ProxyConn::State::Closed) return;

    if (c.client_fd >= 0) {
        bool want_read = false;
        bool want_write = false;
        switch (c.state) {
            case ProxyConn::State::ReadingReqHeaders:
            case ProxyConn::State::ReadingReqBody:
                want_read = true;
                break;
            case ProxyConn::State::ConnectingBackend:
            case ProxyConn::State::SendingReqToBackend:
                // Never arm EPOLLIN/EVFILT_READ after request body completes (avoids MSG_PEEK spin on
                // trailing/pipelined bytes and SHUT_WR half-close false aborts). EPOLLERR|EPOLLHUP
                // and send() EPIPE/ECONNRESET detect true client disconnects cleanly.
                break;
            case ProxyConn::State::StreamingResponse:
                want_write = (c.to_client_off < c.to_client.size());
                break;
            case ProxyConn::State::SendingLocalResponse:
                want_write = (c.to_client_off < c.to_client.size());
                break;
            case ProxyConn::State::Closed:
                break;
        }
        poller_.update(c.client_fd, want_read, want_write, encode_udata(c.id, FdKind::Client));
    }

    if (c.backend_fd >= 0) {
        bool want_read = false;
        bool want_write = false;
        switch (c.state) {
            case ProxyConn::State::ConnectingBackend:
                want_write = true;
                break;
            case ProxyConn::State::SendingReqToBackend:
                want_read = true;
                want_write = (c.to_backend_off < c.to_backend.size());
                break;
            case ProxyConn::State::StreamingResponse: {
                // Backpressure guard: pause reading from backend if downstream queue >= 64 KiB
                const size_t queued = c.to_client.size() - c.to_client_off;
                want_read = (queued < 65536);
                break;
            }
            default:
                break;
        }
        poller_.update(c.backend_fd, want_read, want_write, encode_udata(c.id, FdKind::Backend));
    }
}

void ProxyServer::close_backend_only(ProxyConn& c, bool had_error) {
    if (c.backend_fd >= 0) {
        poller_.remove(c.backend_fd);
        ::close(c.backend_fd);
        c.backend_fd = -1;
    }
    if (c.has_lease) {
        router_.release(c.lease.backend_token, c.bytes_proxied, had_error);
        c.has_lease = false;
        c.bytes_proxied = 0;
    }
}

void ProxyServer::close_conn(ProxyConn& c, bool had_error) {
    if (c.state == ProxyConn::State::Closed) return;
    close_backend_only(c, had_error);
    if (c.client_fd >= 0) {
        poller_.remove(c.client_fd);
        ::close(c.client_fd);
        c.client_fd = -1;
    }
    c.state = ProxyConn::State::Closed;
}

void ProxyServer::start_local_response(
    ProxyConn& c, int status, const char* reason,
    const std::string& content_type, const std::string& body) {
    close_backend_only(c, false);
    c.to_client.clear();
    c.to_client_off = 0;
    c.to_client.reserve(body.size() + 256);
    c.to_client += "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    c.to_client += "Content-Type: " + content_type + "\r\n";
    c.to_client += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    c.to_client += "Connection: close\r\n\r\n";
    c.to_client += body;
    c.state = ProxyConn::State::SendingLocalResponse;
    flush_to_client(c);
}

bool ProxyServer::handle_local_endpoint(ProxyConn& c) {
    // Strip query string when matching path
    std::string_view path = c.target;
    if (const auto q = path.find('?'); q != std::string_view::npos) {
        path = path.substr(0, q);
    }

    if (c.method == "GET" && path == "/health") {
        const auto s = router_.snapshot();
        const bool ok = s.healthy_backends > 0;
        std::string body = std::string("{\"status\":\"") + (ok ? "ok" : "degraded") +
                           "\",\"healthy_backends\":" + std::to_string(s.healthy_backends) +
                           ",\"total_backends\":" + std::to_string(s.total_backends) + "}\n";
        start_local_response(c, ok ? 200 : 503, ok ? "OK" : "Service Unavailable", "application/json", body);
        return true;
    }

    if (c.method == "GET" && path == "/metrics") {
        const double up = std::chrono::duration<double>(Clock::now() - start_time_).count();
        start_local_response(c, 200, "OK", "application/json", router_.metrics_json(up));
        return true;
    }

    if (c.method == "POST" && path == "/admin/backends/add") {
        const std::string spec = extract_admin_backend_spec(c.req_body);
        const auto ep = parse_backend_spec(spec);
        if (!ep) {
            start_local_response(c, 400, "Bad Request", "application/json",
                                 "{\"error\":\"invalid backend spec; expected host:port\"}\n");
            return true;
        }
        const bool added = router_.add_backend(*ep, true);
        start_local_response(c, added ? 200 : 409, added ? "OK" : "Conflict", "application/json",
                             std::string("{\"added\":") + (added ? "true" : "false") +
                             ",\"backend\":" + json_escape(ep->id) + "}\n");
        return true;
    }

    if (c.method == "POST" && path == "/admin/backends/remove") {
        const std::string spec = extract_admin_backend_spec(c.req_body);
        std::string target_id = spec;
        if (const auto ep = parse_backend_spec(spec)) {
            target_id = ep->id;
        }
        bool removed = router_.remove_backend(target_id);
        if (!removed && target_id != spec) {
            removed = router_.remove_backend(spec);
        }
        start_local_response(c, removed ? 200 : 404, removed ? "OK" : "Not Found", "application/json",
                             std::string("{\"removed\":") + (removed ? "true" : "false") +
                             ",\"backend\":" + json_escape(target_id) + "}\n");
        return true;
    }

    return false;
}

void ProxyServer::handle_client_event(ProxyConn& c, const PollEvent& ev) {
    c.last_activity = Clock::now();

    if (ev.error) {
        close_conn(c, false);
        return;
    }

    if (c.state == ProxyConn::State::ReadingReqHeaders || c.state == ProxyConn::State::ReadingReqBody) {
        if (ev.readable) {
            char buf[16384];
            while (true) {
                const ssize_t n = ::recv(c.client_fd, buf, sizeof(buf), 0);
                if (n > 0) {
                    c.req_raw.append(buf, static_cast<size_t>(n));
                    if (c.state == ProxyConn::State::ReadingReqHeaders &&
                        c.req_raw.size() > cfg_.max_header_bytes &&
                        c.req_raw.find("\r\n\r\n") == std::string::npos) {
                        start_local_response(c, 431, "Request Header Fields Too Large", "application/json",
                                             "{\"error\":\"request headers too large\"}\n");
                        return;
                    }
                    if (c.req_raw.size() > cfg_.max_header_bytes + cfg_.max_request_body_bytes) {
                        start_local_response(c, 413, "Payload Too Large", "application/json",
                                             "{\"error\":\"request body exceeds limit\"}\n");
                        return;
                    }
                } else if (n == 0) {
                    c.client_eof = true;
                    break;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                } else if (errno == EINTR) {
                    continue;
                } else {
                    close_conn(c, false);
                    return;
                }
            }
        }
        if (ev.eof) {
            c.client_eof = true;
        }

        if (c.state == ProxyConn::State::ReadingReqHeaders) {
            const auto hend = c.req_raw.find("\r\n\r\n");
            if (hend == std::string::npos) {
                if (c.client_eof) close_conn(c, false);
                return;
            }
            c.req_header_end = hend + 4;
            std::string_view hdr_block(c.req_raw.data(), hend);

            // Parse request line: METHOD TARGET HTTP/1.x
            const auto line_end = hdr_block.find("\r\n");
            std::string_view req_line = (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);
            const auto sp1 = req_line.find(' ');
            const auto sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
            if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
                start_local_response(c, 400, "Bad Request", "application/json", "{\"error\":\"malformed request line\"}\n");
                return;
            }
            c.method.assign(req_line.substr(0, sp1));
            c.target.assign(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
            c.http_version.assign(req_line.substr(sp2 + 1));

            // Parse headers
            size_t pos = (line_end == std::string_view::npos) ? hdr_block.size() : (line_end + 2);
            while (pos < hdr_block.size()) {
                const auto next = hdr_block.find("\r\n", pos);
                std::string_view line = (next == std::string_view::npos)
                    ? hdr_block.substr(pos)
                    : hdr_block.substr(pos, next - pos);
                pos = (next == std::string_view::npos) ? hdr_block.size() : (next + 2);
                const auto colon = line.find(':');
                if (colon == std::string_view::npos) continue;
                std::string name(trim_sv(line.substr(0, colon)));
                std::string val(trim_sv(line.substr(colon + 1)));
                const std::string lower = to_lower_ascii(name);
                if (lower == "content-length") {
                    if (val.empty() || val[0] < '0' || val[0] > '9') {
                        start_local_response(c, 400, "Bad Request", "application/json",
                                             "{\"error\":\"invalid content-length\"}\n");
                        return;
                    }
                    char* endp = nullptr;
                    errno = 0;
                    const unsigned long long parsed = std::strtoull(val.c_str(), &endp, 10);
                    if (errno == ERANGE || endp == val.c_str() || *endp != '\0') {
                        start_local_response(c, 400, "Bad Request", "application/json",
                                             "{\"error\":\"invalid content-length\"}\n");
                        return;
                    }
                    if (parsed > cfg_.max_request_body_bytes) {
                        start_local_response(c, 413, "Payload Too Large", "application/json",
                                             "{\"error\":\"request body exceeds limit\"}\n");
                        return;
                    }
                    c.req_content_length = static_cast<size_t>(parsed);
                } else if (lower == "transfer-encoding") {
                    if (to_lower_ascii(val).find("chunked") != std::string::npos) {
                        c.req_is_chunked = true;
                    }
                } else if (lower == "x-caldera-session-id") {
                    c.session_header = val;
                }
                c.req_headers.emplace_back(std::move(name), std::move(val));
            }
            c.state = ProxyConn::State::ReadingReqBody;
        }

        if (c.state == ProxyConn::State::ReadingReqBody) {
            std::string_view raw_body(c.req_raw.data() + c.req_header_end, c.req_raw.size() - c.req_header_end);
            if (c.req_is_chunked) {
                const auto status = try_decode_chunked(raw_body, c.req_body, cfg_.max_request_body_bytes);
                if (status == ChunkDecodeStatus::Error) {
                    start_local_response(c, 400, "Bad Request", "application/json",
                                         "{\"error\":\"invalid chunked body\"}\n");
                    return;
                }
                if (status == ChunkDecodeStatus::NeedMore) {
                    if (c.client_eof) close_conn(c, false);
                    return;
                }
                process_client_request(c);
                return;
            }
            if (raw_body.size() < c.req_content_length) {
                if (c.client_eof) close_conn(c, false);
                return;
            }
            c.req_body.assign(raw_body.data(), c.req_content_length);
            process_client_request(c);
            return;
        }
        return;
    }

    if (c.state == ProxyConn::State::SendingLocalResponse) {
        if (ev.writable) {
            flush_to_client(c);
        }
        return;
    }

    if (c.state == ProxyConn::State::StreamingResponse) {
        if (ev.writable) {
            flush_to_client(c);
        }
        if (c.state != ProxyConn::State::Closed && ev.eof) {
            close_conn(c, false);
        }
        return;
    }

    if (c.state == ProxyConn::State::ConnectingBackend || c.state == ProxyConn::State::SendingReqToBackend) {
        if (ev.eof) {
            close_conn(c, false);
        }
    }
}

void ProxyServer::process_client_request(ProxyConn& c) {
    if (handle_local_endpoint(c)) {
        return;
    }

    c.route_key = extract_routing_key(c.req_body, c.session_header, cfg_.key_opts);
    if (!try_connect_backend(c)) {
        start_local_response(c, 503, "Service Unavailable", "application/json",
                             "{\"error\":\"no healthy backend available\"}\n");
    }
}

bool ProxyServer::try_connect_backend(ProxyConn& c) {
    while (true) {
        const auto choice = router_.acquire(c.route_key.key, &c.tried_backends);
        if (!choice) {
            return false;
        }
        c.lease = *choice;
        c.has_lease = true;
        c.tried_backends.insert(choice->endpoint.id);

        bool connected_now = false;
        int bfd = begin_nonblocking_connect(choice->endpoint.host, choice->endpoint.port, connected_now);
        if (bfd < 0) {
            const bool refused = (errno == ECONNREFUSED || errno == EHOSTUNREACH || errno == ENETUNREACH);
            if (refused && cfg_.mark_unhealthy_on_connect_refused) {
                router_.set_backend_health(choice->endpoint.id, false);
            }
            close_backend_only(c, true);
            continue;
        }

        c.backend_fd = bfd;
        c.connect_started = Clock::now();

        // Serialize upstream HTTP/1.1 request (with normalized Host, Content-Length, Connection: close)
        c.to_backend.clear();
        c.to_backend_off = 0;
        c.to_backend.reserve(c.req_body.size() + 512);
        c.to_backend += c.method + " " + c.target + " HTTP/1.1\r\n";
        c.to_backend += "Host: " + choice->endpoint.host + ":" + std::to_string(choice->endpoint.port) + "\r\n";
        for (const auto& kv : c.req_headers) {
            const std::string lower = to_lower_ascii(kv.first);
            if (lower == "host" || lower == "connection" || lower == "transfer-encoding" || lower == "content-length") {
                continue;
            }
            c.to_backend += kv.first + ": " + kv.second + "\r\n";
        }
        if (!c.req_body.empty() || c.method == "POST" || c.method == "PUT" || c.method == "PATCH") {
            c.to_backend += "Content-Length: " + std::to_string(c.req_body.size()) + "\r\n";
        }
        c.to_backend += "Connection: close\r\n\r\n";
        c.to_backend += c.req_body;

        if (connected_now) {
            c.state = ProxyConn::State::SendingReqToBackend;
            flush_to_backend(c);
        } else {
            c.state = ProxyConn::State::ConnectingBackend;
            update_poll_interests(c);
        }
        return true;
    }
}

void ProxyServer::handle_backend_failure(ProxyConn& c, bool mark_unhealthy) {
    const std::string failed_id = c.lease.endpoint.id;
    close_backend_only(c, true);
    if (mark_unhealthy && !failed_id.empty()) {
        router_.set_backend_health(failed_id, false);
    }
    if (!c.resp_headers_forwarded) {
        c.resp_header_buf.clear();
        if (try_connect_backend(c)) {
            return;
        }
        start_local_response(c, 502, "Bad Gateway", "application/json",
                             "{\"error\":\"all backends failed\"}\n");
    } else {
        close_conn(c, true);
    }
}

void ProxyServer::flush_to_backend(ProxyConn& c) {
    while (c.to_backend_off < c.to_backend.size()) {
        const ssize_t n = send_nosig(c.backend_fd,
                                     c.to_backend.data() + c.to_backend_off,
                                     c.to_backend.size() - c.to_backend_off);
        if (n > 0) {
            c.to_backend_off += static_cast<size_t>(n);
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            update_poll_interests(c);
            return;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            // Before treating an established-socket send failure (EPIPE/ECONNRESET) as a retryable
            // failure, drain any early HTTP 4xx/5xx error response already queued by the backend!
            if (!drain_backend_readable(c)) return;
            if (c.resp_headers_forwarded) {
                c.state = ProxyConn::State::StreamingResponse;
                c.backend_eof = true;
                close_backend_only(c, false);
                flush_to_client(c);
                return;
            }
            handle_backend_failure(c, false);
            return;
        }
    }
    c.to_backend.clear();
    c.to_backend.shrink_to_fit();
    c.to_backend_off = 0;
    c.state = ProxyConn::State::StreamingResponse;
    update_poll_interests(c);
}

void ProxyServer::flush_to_client(ProxyConn& c) {
    while (c.to_client_off < c.to_client.size()) {
        const ssize_t n = send_nosig(c.client_fd,
                                     c.to_client.data() + c.to_client_off,
                                     c.to_client.size() - c.to_client_off);
        if (n > 0) {
            c.to_client_off += static_cast<size_t>(n);
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (c.to_client_off >= 65536 && c.to_client_off >= c.to_client.size() / 2) {
                c.to_client.erase(0, c.to_client_off);
                c.to_client_off = 0;
            }
            update_poll_interests(c);
            return;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            close_conn(c, false);
            return;
        }
    }
    c.to_client.clear();
    c.to_client_off = 0;

    if (c.state == ProxyConn::State::SendingLocalResponse || c.backend_eof) {
        close_conn(c, false);
        return;
    }
    update_poll_interests(c);
}

bool ProxyServer::drain_backend_readable(ProxyConn& c) {
    if (c.backend_fd < 0) return false;
    char buf[16384];
    while (true) {
        const ssize_t n = ::recv(c.backend_fd, buf, sizeof(buf), 0);
        if (n > 0) {
            c.bytes_proxied += static_cast<uint64_t>(n);
            if (!c.resp_headers_forwarded) {
                c.resp_header_buf.append(buf, static_cast<size_t>(n));
                const auto hend = c.resp_header_buf.find("\r\n\r\n");
                if (hend != std::string::npos) {
                    // Inject routing observability headers and enforce Connection: close
                    std::string_view raw_hdr(c.resp_header_buf.data(), hend);
                    std::string rebuilt;
                    rebuilt.reserve(raw_hdr.size() + 160);
                    const auto first_crlf = raw_hdr.find("\r\n");
                    if (first_crlf == std::string_view::npos) {
                        rebuilt.append(raw_hdr);
                        rebuilt += "\r\n";
                    } else {
                        rebuilt.append(raw_hdr.substr(0, first_crlf + 2));
                        size_t pos = first_crlf + 2;
                        while (pos < raw_hdr.size()) {
                            const auto next = raw_hdr.find("\r\n", pos);
                            std::string_view line = (next == std::string_view::npos)
                                ? raw_hdr.substr(pos)
                                : raw_hdr.substr(pos, next - pos);
                            pos = (next == std::string_view::npos) ? raw_hdr.size() : (next + 2);
                            const auto colon = line.find(':');
                            if (colon != std::string_view::npos) {
                                const std::string lname = to_lower_ascii(trim_sv(line.substr(0, colon)));
                                if (lname == "connection") continue;
                            }
                            rebuilt.append(line);
                            rebuilt += "\r\n";
                        }
                    }
                    rebuilt += "Connection: close\r\n";
                    rebuilt += "X-Caldera-Backend: " + c.lease.endpoint.id + "\r\n";
                    rebuilt += std::string("X-Caldera-Route-Spillover: ") + (c.lease.is_spillover ? "1" : "0") + "\r\n";
                    rebuilt += "\r\n";

                    const size_t body_off = hend + 4;
                    c.to_client.append(rebuilt);
                    if (body_off < c.resp_header_buf.size()) {
                        c.to_client.append(c.resp_header_buf.data() + body_off,
                                           c.resp_header_buf.size() - body_off);
                    }
                    c.resp_header_buf.clear();
                    c.resp_header_buf.shrink_to_fit();
                    c.resp_headers_forwarded = true;
                    if (c.state == ProxyConn::State::SendingReqToBackend) {
                        c.to_backend.clear();
                        c.to_backend.shrink_to_fit();
                        c.to_backend_off = 0;
                        c.state = ProxyConn::State::StreamingResponse;
                    }
                    flush_to_client(c);
                    if (c.state == ProxyConn::State::Closed) return false;
                } else if (c.resp_header_buf.size() > cfg_.max_header_bytes) {
                    handle_backend_failure(c, false);
                    return false;
                }
            } else {
                // Zero-buffering pass-through: immediately forward every SSE/body chunk!
                c.to_client.append(buf, static_cast<size_t>(n));
                flush_to_client(c);
                if (c.state == ProxyConn::State::Closed) return false;
                if (c.to_client.size() - c.to_client_off >= 65536) {
                    break; // Backpressure: pause reading until client drains
                }
            }
        } else if (n == 0) {
            if (!c.resp_headers_forwarded) {
                // Backend closed before sending HTTP response headers: retry without blacking out backend!
                handle_backend_failure(c, false);
                return false;
            }
            c.backend_eof = true;
            close_backend_only(c, false);
            flush_to_client(c);
            return false;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            if (c.resp_headers_forwarded) {
                // Backend sent headers (e.g. 400/413) then RST; finish flushing response to client!
                c.backend_eof = true;
                close_backend_only(c, false);
                flush_to_client(c);
                return false;
            }
            handle_backend_failure(c, false);
            return false;
        }
    }
    return c.state != ProxyConn::State::Closed;
}

void ProxyServer::handle_backend_event(ProxyConn& c, const PollEvent& ev) {
    c.last_activity = Clock::now();

    if (c.state == ProxyConn::State::ConnectingBackend) {
        int err = 0;
        socklen_t elen = sizeof(err);
        const bool gs_ok = (::getsockopt(c.backend_fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0);
        if (ev.error || !gs_ok || err != 0) {
            const bool hard_down = gs_ok && (err == ECONNREFUSED || err == EHOSTUNREACH || err == ENETUNREACH);
            handle_backend_failure(c, cfg_.mark_unhealthy_on_connect_refused && hard_down);
            return;
        }
        c.state = ProxyConn::State::SendingReqToBackend;
        flush_to_backend(c);
        return;
    }

    if (c.state == ProxyConn::State::SendingReqToBackend) {
        // Drain ev.readable FIRST so early backend 4xx/5xx error responses flush cleanly even on RST!
        if (ev.readable || ev.eof) {
            if (!drain_backend_readable(c)) return;
        }
        if (c.state == ProxyConn::State::SendingReqToBackend && ev.error) {
            handle_backend_failure(c, false);
            return;
        }
        if (c.state == ProxyConn::State::SendingReqToBackend && ev.writable) {
            flush_to_backend(c);
            if (c.state != ProxyConn::State::StreamingResponse) return;
        }
    }

    if (c.state == ProxyConn::State::StreamingResponse) {
        if (ev.readable || ev.eof) {
            if (!drain_backend_readable(c)) return;
        }
        if (ev.error) {
            if (c.resp_headers_forwarded) {
                c.backend_eof = true;
                close_backend_only(c, false);
                flush_to_client(c);
                return;
            }
            handle_backend_failure(c, false);
            return;
        }
        if (c.state != ProxyConn::State::Closed) {
            update_poll_interests(c);
        }
    }
}

void ProxyServer::sweep_timeouts() {
    const auto now = Clock::now();
    std::vector<uint64_t> timed_out_close;
    std::vector<uint64_t> timed_out_connect;

    for (const auto& kv : conns_) {
        const ProxyConn& c = *kv.second;
        if (c.state == ProxyConn::State::Closed) continue;
        if (c.state == ProxyConn::State::ConnectingBackend) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - c.connect_started).count();
            if (ms >= cfg_.connect_timeout_ms) {
                timed_out_connect.push_back(kv.first);
                continue;
            }
        }
        const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - c.last_activity).count();
        if (idle_ms >= cfg_.io_idle_timeout_ms) {
            timed_out_close.push_back(kv.first);
        }
    }

    for (uint64_t cid : timed_out_connect) {
        auto it = conns_.find(cid);
        if (it == conns_.end()) continue;
        handle_backend_failure(*it->second, cfg_.mark_unhealthy_on_connect_refused);
        if (it->second->state == ProxyConn::State::Closed) {
            conns_.erase(it);
        }
    }

    for (uint64_t cid : timed_out_close) {
        auto it = conns_.find(cid);
        if (it == conns_.end()) continue;
        close_conn(*it->second, true);
        conns_.erase(it);
    }
}

} // namespace caldera::router
