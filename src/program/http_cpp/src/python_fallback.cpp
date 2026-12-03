#include "caldera_http/http_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

namespace caldera::http {

namespace {

void configure_proxy_fd(int fd) {
#if defined(SO_NOSIGPIPE)
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    timeval tv{};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool send_all_blocking(int fd, const char* data, size_t len) {
    int flags = 0;
#if defined(MSG_NOSIGNAL)
    flags |= MSG_NOSIGNAL;
#endif
    while (len > 0) {
        ssize_t w = ::send(fd, data, len, flags);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        data += w;
        len -= static_cast<size_t>(w);
    }
    return true;
}

bool connect_with_timeout(int fd, const sockaddr* addr, socklen_t addrlen, int timeout_ms) {
    int orig_flags = ::fcntl(fd, F_GETFL, 0);
    if (orig_flags >= 0) ::fcntl(fd, F_SETFL, orig_flags | O_NONBLOCK);
    int rc = ::connect(fd, addr, addrlen);
    if (rc < 0) {
        if (errno != EINPROGRESS) return false;
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        int pr = 0;
        do {
            pr = ::poll(&pfd, 1, timeout_ms);
        } while (pr < 0 && errno == EINTR);
        if (pr <= 0) return false;
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 || so_err != 0) {
            return false;
        }
    }
    if (orig_flags >= 0) ::fcntl(fd, F_SETFL, orig_flags & ~O_NONBLOCK);
    return true;
}

}  // namespace

bool proxy_to_python_fallback(int client_fd,
                              const HttpRequestRaw& req,
                              const std::string& fallback_host,
                              uint16_t fallback_port,
                              std::string& err) {
    if (fallback_host.empty() || fallback_port == 0) {
        err = "no Python fallback configured";
        return false;
    }

    // Resolve upstream Python server (e.g. 127.0.0.1:8081)
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string port_str = std::to_string(fallback_port);
    if (::getaddrinfo(fallback_host.c_str(), port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
        err = "failed to resolve fallback host " + fallback_host;
        return false;
    }

    int up_fd = -1;
    for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        up_fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (up_fd < 0) continue;
        int one = 1;
        ::setsockopt(up_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        configure_proxy_fd(up_fd);
        if (connect_with_timeout(up_fd, ai->ai_addr, ai->ai_addrlen, 10000)) break;
        ::close(up_fd);
        up_fd = -1;
    }
    ::freeaddrinfo(res);
    if (up_fd < 0) {
        err = "cannot connect to Python fallback " + fallback_host + ":" + port_str;
        return false;
    }

    // Switch client_fd to blocking with send timeout & SIGPIPE disabled (caller closes client_fd after).
    int flags = ::fcntl(client_fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(client_fd, F_SETFL, flags & ~O_NONBLOCK);
    configure_proxy_fd(client_fd);

    // Build HTTP/1.0 upstream request (clean EOF framing for both normal responses & SSE!)
    std::string wire;
    wire.reserve(512 + req.body.size());
    wire.append(req.method);
    wire.push_back(' ');
    wire.append(req.target.empty() ? "/" : req.target);
    wire.append(" HTTP/1.0\r\n");
    bool has_cl = false;
    for (const auto& [k, v] : req.headers) {
        if (k == "connection" || k == "transfer-encoding" || k == "expect") continue;
        if (k == "content-length") has_cl = true;
        wire.append(k);
        wire.append(": ");
        wire.append(v);
        wire.append("\r\n");
    }
    if (!has_cl && !req.body.empty()) {
        wire.append("content-length: ");
        wire.append(std::to_string(req.body.size()));
        wire.append("\r\n");
    }
    wire.append("connection: close\r\n\r\n");
    wire.append(req.body);

    if (!send_all_blocking(up_fd, wire.data(), wire.size())) {
        ::close(up_fd);
        err = "failed to write request to Python fallback";
        return false;
    }

    // Stream response verbatim back to client while watching BOTH upstream and client for disconnect/timeout!
    char buf[16384];
    short cli_events = POLLIN | POLLHUP | POLLERR;
    for (;;) {
        pollfd pfds[2];
        pfds[0].fd = up_fd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = client_fd;
        pfds[1].events = cli_events;
        pfds[1].revents = 0;

        int pr = ::poll(pfds, 2, 300000);  // 300 s idle ceiling prevents hung upstream fd leaks
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            // Upstream idle timeout
            break;
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            ssize_t n = ::recv(up_fd, buf, sizeof(buf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            if (!send_all_blocking(client_fd, buf, static_cast<size_t>(n))) break;
        }
        if (pfds[1].revents & (POLLERR | POLLHUP)) {
            // Client closed connection: abort upstream immediately so no socket/worker leaks!
            break;
        }
        if (pfds[1].revents & POLLIN) {
            char peek = 0;
            ssize_t pn = ::recv(client_fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
            if (pn == 0 || (pn < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                break;  // Client sent EOF / reset
            }
            // Extra pipelined bytes on a Connection: close fallback socket — stop polling POLLIN to avoid spin.
            cli_events = POLLHUP | POLLERR;
        }
    }
    ::close(up_fd);
    return true;
}

}  // namespace caldera::http
