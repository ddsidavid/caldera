#include "caldera_router/health_probe.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace caldera::router {

namespace {

using Clock = std::chrono::steady_clock;

int connect_nonblocking_with_timeout(const std::string& host, uint16_t port, int timeout_ms) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    const std::string port_str = std::to_string(port);
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
        return -1;
    }

    int sock = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        int fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;

        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) {
            ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        if (rc == 0) {
            sock = fd;
            break;
        }
        if (errno == EINPROGRESS) {
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int prc = ::poll(&pfd, 1, timeout_ms);
            if (prc > 0 && (pfd.revents & POLLOUT) != 0) {
                int err = 0;
                socklen_t elen = sizeof(err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0) {
                    sock = fd;
                    break;
                }
            }
        }
        ::close(fd);
    }

    ::freeaddrinfo(res);
    return sock;
}

int parse_http_status(std::string_view resp) {
    const auto sp1 = resp.find(' ');
    if (sp1 == std::string_view::npos) return 0;
    size_t i = sp1 + 1;
    while (i < resp.size() && resp[i] == ' ') ++i;
    int code = 0;
    int digits = 0;
    while (i < resp.size() && resp[i] >= '0' && resp[i] <= '9' && digits < 3) {
        code = code * 10 + (resp[i] - '0');
        ++i;
        ++digits;
    }
    return digits == 3 ? code : 0;
}

} // namespace

ProbeResult probe_backend_once(const BackendEndpoint& ep, const std::string& path, int timeout_ms) {
    ProbeResult result{};
    const auto t0 = Clock::now();
    const auto deadline = t0 + std::chrono::milliseconds(timeout_ms);

    int fd = connect_nonblocking_with_timeout(ep.host, ep.port, timeout_ms);
    if (fd < 0) {
        result.rtt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return result;
    }

    std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + ep.host + ":" + std::to_string(ep.port) +
                      "\r\nUser-Agent: caldera-router-health/1.0\r\nConnection: close\r\n\r\n";

    size_t sent = 0;
    while (sent < req.size()) {
        auto rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count());
        if (rem_ms <= 0) {
            ::close(fd);
            result.rtt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return result;
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        if (::poll(&pfd, 1, rem_ms) <= 0) {
            ::close(fd);
            result.rtt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return result;
        }
        int send_flags = 0;
#ifdef MSG_NOSIGNAL
        send_flags |= MSG_NOSIGNAL;
#endif
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, send_flags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            continue;
        } else {
            ::close(fd);
            result.rtt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return result;
        }
    }

    std::string resp;
    resp.reserve(512);
    char buf[512];
    while (resp.find("\r\n") == std::string::npos && resp.size() < 4096) {
        auto rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count());
        if (rem_ms <= 0) break;
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        if (::poll(&pfd, 1, rem_ms) <= 0) break;
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            resp.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            continue;
        } else {
            break;
        }
    }

    ::close(fd);
    result.rtt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    result.status_code = parse_http_status(resp);
    result.ok = (result.status_code >= 200 && result.status_code < 300);
    return result;
}

HealthProber::HealthProber(ConsistentHashRouter& router, HealthProbeConfig cfg)
    : router_(router), cfg_(std::move(cfg)) {
    if (cfg_.interval_ms < 50) cfg_.interval_ms = 50;
    if (cfg_.timeout_ms < 50) cfg_.timeout_ms = 50;
    if (cfg_.unhealthy_threshold < 1) cfg_.unhealthy_threshold = 1;
    if (cfg_.healthy_threshold < 1) cfg_.healthy_threshold = 1;
}

HealthProber::~HealthProber() {
    stop();
}

void HealthProber::start() {
    if (running_.exchange(true)) return;
    thread_ = std::thread([this] { run_loop(); });
}

void HealthProber::stop() {
    if (!running_.exchange(false)) return;
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void HealthProber::probe_all_now() {
    const auto backends = router_.list_backends();
    for (const auto& ep : backends) {
        const ProbeResult pr = probe_backend_once(ep, cfg_.path, cfg_.timeout_ms);
        std::lock_guard<std::mutex> lk(streak_mu_);
        auto& st = streaks_[ep.id];
        if (pr.ok) {
            st.consecutive_fail = 0;
            ++st.consecutive_ok;
            if (st.consecutive_ok >= cfg_.healthy_threshold) {
                router_.set_backend_health(ep.id, true, pr.rtt_ms);
            }
        } else {
            st.consecutive_ok = 0;
            ++st.consecutive_fail;
            if (st.consecutive_fail >= cfg_.unhealthy_threshold) {
                router_.set_backend_health(ep.id, false, pr.rtt_ms);
            }
        }
    }
}

void HealthProber::run_loop() {
    while (running_.load()) {
        probe_all_now();
        std::unique_lock<std::mutex> lk(cv_mu_);
        cv_.wait_for(lk, std::chrono::milliseconds(cfg_.interval_ms), [this] { return !running_.load(); });
    }
}

} // namespace caldera::router
