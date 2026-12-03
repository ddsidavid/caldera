#include "caldera_http/http_server.hpp"

#include "caldera_http/json.hpp"
#include "caldera_http/sse_formatter.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(CALDERA_MOCK_EPOLL)
#define CALDERA_USE_EPOLL 1
#elif defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/event.h>
#define CALDERA_USE_KQUEUE 1
#elif defined(__linux__)
#include <sys/epoll.h>
#define CALDERA_USE_EPOLL 1
#else
#error "Unsupported platform: requires kqueue (macOS/BSD) or epoll (Linux)"
#endif

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <unordered_map>
#include <unordered_set>

#if defined(CALDERA_MOCK_EPOLL)
// Portable poll()-backed Linux <sys/epoll.h> shim so macOS CI/local builds compile and
// adversarially test 100% of the CALDERA_USE_EPOLL reactor state machine with -Wall -Wextra -Werror!
namespace {
constexpr uint32_t EPOLLIN = 0x001u;
constexpr uint32_t EPOLLOUT = 0x004u;
constexpr uint32_t EPOLLERR = 0x008u;
constexpr uint32_t EPOLLHUP = 0x010u;
constexpr uint32_t EPOLLRDHUP = 0x2000u;
constexpr int EPOLL_CLOEXEC = 1;
constexpr int EPOLL_CTL_ADD = 1;
constexpr int EPOLL_CTL_DEL = 2;
constexpr int EPOLL_CTL_MOD = 3;

union epoll_data_t {
    void* ptr;
    int fd;
    uint32_t u32;
    uint64_t u64;
};

struct epoll_event {
    uint32_t events;
    epoll_data_t data;
};

struct MockEpollInstance {
    int dummy_r = -1;
    int dummy_w = -1;
    std::unordered_map<int, epoll_event> watched;
};

std::mutex& mock_epoll_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<int, MockEpollInstance>& mock_epoll_table() {
    static std::unordered_map<int, MockEpollInstance> tbl;
    return tbl;
}

int epoll_create1(int flags) {
    (void)flags;
    int pfd[2] = {-1, -1};
    if (::pipe(pfd) != 0) return -1;
    std::lock_guard<std::mutex> lk(mock_epoll_mu());
    MockEpollInstance inst;
    inst.dummy_r = pfd[0];
    inst.dummy_w = pfd[1];
    mock_epoll_table()[pfd[0]] = std::move(inst);
    return pfd[0];
}

void mock_epoll_close(int epfd) {
    int wfd = -1;
    {
        std::lock_guard<std::mutex> lk(mock_epoll_mu());
        auto it = mock_epoll_table().find(epfd);
        if (it != mock_epoll_table().end()) {
            wfd = it->second.dummy_w;
            mock_epoll_table().erase(it);
        }
    }
    if (wfd >= 0) ::close(wfd);
    if (epfd >= 0) ::close(epfd);
}

int epoll_ctl(int epfd, int op, int fd, epoll_event* ev) {
    std::lock_guard<std::mutex> lk(mock_epoll_mu());
    auto it = mock_epoll_table().find(epfd);
    if (it == mock_epoll_table().end()) { errno = EBADF; return -1; }
    auto& w = it->second.watched;
    if (op == EPOLL_CTL_ADD) {
        if (!ev) { errno = EINVAL; return -1; }
        if (w.count(fd)) { errno = EEXIST; return -1; }
        w[fd] = *ev;
        return 0;
    }
    if (op == EPOLL_CTL_MOD) {
        if (!ev) { errno = EINVAL; return -1; }
        auto fit = w.find(fd);
        if (fit == w.end()) { errno = ENOENT; return -1; }
        fit->second = *ev;
        return 0;
    }
    if (op == EPOLL_CTL_DEL) {
        if (!w.erase(fd)) { errno = ENOENT; return -1; }
        return 0;
    }
    errno = EINVAL;
    return -1;
}

int epoll_wait(int epfd, epoll_event* events, int maxevents, int timeout) {
    if (maxevents <= 0) { errno = EINVAL; return -1; }
    std::vector<std::pair<int, epoll_event>> snap;
    {
        std::lock_guard<std::mutex> lk(mock_epoll_mu());
        auto it = mock_epoll_table().find(epfd);
        if (it == mock_epoll_table().end()) { errno = EBADF; return -1; }
        snap.reserve(it->second.watched.size());
        for (const auto& kv : it->second.watched) snap.push_back(kv);
    }
    std::vector<pollfd> pfds(snap.size());
    for (size_t i = 0; i < snap.size(); ++i) {
        pfds[i].fd = snap[i].first;
        short pev = 0;
        if (snap[i].second.events & (EPOLLIN | EPOLLRDHUP)) pev |= POLLIN;
        if (snap[i].second.events & EPOLLOUT) pev |= POLLOUT;
        pfds[i].events = pev;
        pfds[i].revents = 0;
    }
    int rc = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), timeout);
    if (rc <= 0) return rc;
    int out_n = 0;
    for (size_t i = 0; i < pfds.size() && out_n < maxevents; ++i) {
        const short rev = pfds[i].revents;
        if (rev == 0) continue;
        uint32_t e = 0;
        if (rev & POLLIN) {
            e |= (snap[i].second.events & EPOLLIN);
            if (snap[i].second.events & EPOLLRDHUP) {
                char ch = 0;
                ssize_t pr = ::recv(pfds[i].fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
                if (pr == 0) e |= EPOLLRDHUP;
            }
        }
        if (rev & POLLOUT) e |= (snap[i].second.events & EPOLLOUT);
        if (rev & POLLERR) e |= EPOLLERR;
        if (rev & POLLHUP) {
            e |= EPOLLHUP;
            if (snap[i].second.events & EPOLLRDHUP) e |= EPOLLRDHUP;
        }
        if (e != 0) {
            events[out_n].events = e;
            events[out_n].data = snap[i].second.data;
            ++out_n;
        }
    }
    return out_n;
}
}  // namespace
#endif

namespace caldera::http {

namespace {

inline void set_nonblocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

inline void configure_client_socket(int fd) {
    set_nonblocking(fd);
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int buf_sz = 262144;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
}

inline ssize_t sock_send(int fd, const char* data, size_t len) {
#if defined(MSG_NOSIGNAL)
    return ::send(fd, data, len, MSG_NOSIGNAL);
#else
    return ::send(fd, data, len, 0);
#endif
}

inline std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline std::string_view trim_sv(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string normalize_path(std::string_view target) {
    const size_t q = target.find('?');
    std::string_view p = (q == std::string_view::npos) ? target : target.substr(0, q);
    while (!p.empty() && p.back() == '/') p.remove_suffix(1);
    return std::string(p);
}

const char* http_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 417: return "Expectation Failed";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
        default: return "OK";
    }
}

bool is_valid_cors_req_headers(std::string_view s) noexcept {
    if (s.empty() || s.size() > 1024) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == ',' || c == ' ';
        if (!ok) return false;
    }
    return true;
}

void append_cors_headers(std::string& hdr, const ServerConfig& cfg, const HttpRequestRaw& req) {
    if (cfg.cors_origins.empty() || !req.path.starts_with("/v1/")) return;
    std::string_view origin = req.header("origin");
    while (!origin.empty() && origin.back() == '/') origin.remove_suffix(1);
    std::string allow;
    bool vary = false;
    for (const auto& o : cfg.cors_origins) {
        if (o == "*") { allow = "*"; break; }
        if (!origin.empty() && o == origin) { allow = std::string(origin); vary = true; break; }
    }
    if (allow.empty()) return;
    if (vary) hdr.append("Vary: Origin\r\n");
    hdr.append("Access-Control-Allow-Origin: ");
    hdr.append(allow);
    hdr.append("\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
    std::string_view req_hdrs = trim_sv(req.header("access-control-request-headers"));
    hdr.append("Access-Control-Allow-Headers: ");
    if (is_valid_cors_req_headers(req_hdrs)) {
        hdr.append(req_hdrs);
    } else {
        hdr.append("Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta");
    }
    hdr.append("\r\nAccess-Control-Max-Age: 600\r\n");
    hdr.append("Access-Control-Expose-Headers: X-Request-Id\r\n");
}

std::string build_json_response(int status, std::string_view json_body, bool keep_alive,
                                const ServerConfig& cfg, const HttpRequestRaw* req = nullptr,
                                std::string_view request_id = {}) {
    std::string out;
    out.reserve(256 + json_body.size());
    out.append("HTTP/1.1 ");
    append_json_int(out, status);
    out.push_back(' ');
    out.append(http_status_text(status));
    out.append("\r\nContent-Type: application/json\r\nContent-Length: ");
    append_json_int(out, static_cast<int64_t>(json_body.size()));
    out.append("\r\n");
    if (!request_id.empty()) {
        out.append("X-Request-Id: ");
        out.append(request_id);
        out.append("\r\n");
    }
    if (req) append_cors_headers(out, cfg, *req);
    out.append(keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n");
    out.append(json_body);
    return out;
}

std::string build_error_json(std::string_view type, std::string_view message) {
    std::string b = "{\"error\":{\"type\":";
    append_json_string(b, type, false);
    b.append(",\"message\":");
    append_json_string(b, message, false);
    b.append("}}");
    return b;
}

std::string build_sse_headers(const ServerConfig& cfg, const HttpRequestRaw& req, std::string_view request_id) {
    std::string out;
    out.reserve(256);
    out.append("HTTP/1.1 200 OK\r\n");
    out.append("Content-Type: text/event-stream\r\n");
    out.append("Cache-Control: no-cache\r\n");
    out.append("X-Accel-Buffering: no\r\n");
    if (!request_id.empty()) {
        out.append("X-Request-Id: ");
        out.append(request_id);
        out.append("\r\n");
    }
    append_cors_headers(out, cfg, req);
    out.append("Connection: close\r\n\r\n");
    return out;
}

std::string extract_session_id(const HttpRequestRaw& req, const JsonDoc& doc) {
    static constexpr std::string_view kHdrs[] = {
        "x-llm-flow-id", "x-claude-code-session-id", "x-session-id",
        "x-session-affinity", "x-grok-conv-id", "x-grok-session-id",
    };
    for (std::string_view h : kHdrs) {
        std::string_view v = trim_sv(req.header(h));
        if (!v.empty()) return std::string(v);
    }
    if (doc.ok() && doc.root().is_object()) {
        JsonView sid = doc.root().get("session_id");
        if (sid.is_string() && !sid.as_string().empty()) return std::string(sid.as_string());
    }
    return {};
}

bool check_auth(const ServerConfig& cfg, const HttpRequestRaw& req) {
    if (cfg.api_key.empty()) return true;
    std::string_view auth = trim_sv(req.header("authorization"));
    std::string_view given;
    if (auth.size() >= 7 && to_lower(auth.substr(0, 6)) == "bearer" && (auth[6] == ' ' || auth[6] == '\t')) {
        given = trim_sv(auth.substr(7));
    }
    if (given.empty()) given = trim_sv(req.header("x-api-key"));
    const size_t n = cfg.api_key.size();
    unsigned char diff = (given.size() == n) ? 0u : 1u;
    const size_t lim = std::min(given.size(), n);
    for (size_t i = 0; i < lim; ++i) {
        diff |= static_cast<unsigned char>(given[i]) ^ static_cast<unsigned char>(cfg.api_key[i]);
    }
    return diff == 0;
}

/// Decode Transfer-Encoding: chunked payload incrementally.
/// Returns: 1 = complete (decoded placed in `out_body`, `consumed` set), 0 = need more bytes, -1 = malformed, -2 = too large.
int decode_chunked_body(std::string_view buf, size_t max_bytes, std::string& out_body, size_t& consumed) {
    out_body.clear();
    size_t pos = 0;
    const size_t n = buf.size();
    for (;;) {
        const size_t crlf = buf.find("\r\n", pos);
        if (crlf == std::string_view::npos) {
            if (n - pos > 1024) return -1;
            return 0;
        }
        std::string_view line = buf.substr(pos, crlf - pos);
        const size_t semi = line.find(';');
        if (semi != std::string_view::npos) line = line.substr(0, semi);
        line = trim_sv(line);
        if (line.empty()) return -1;
        for (char hc : line) {
            const bool hex = (hc >= '0' && hc <= '9') || (hc >= 'a' && hc <= 'f') || (hc >= 'A' && hc <= 'F');
            if (!hex) return -1;
        }
        size_t chunk_sz = 0;
        auto r = std::from_chars(line.data(), line.data() + line.size(), chunk_sz, 16);
        if (r.ec != std::errc{} || r.ptr != line.data() + line.size()) return -1;
        pos = crlf + 2;
        if (chunk_sz == 0) {
            // Skip optional trailers up to empty line (bounded to 64 trailer lines / 8 KiB)
            const size_t trailer_start = pos;
            size_t trailer_lines = 0;
            for (;;) {
                if (n - trailer_start > 8192 && buf.find("\r\n", pos) == std::string_view::npos) return -1;
                const size_t tr = buf.find("\r\n", pos);
                if (tr == std::string_view::npos) return 0;
                const bool empty = (tr == pos);
                pos = tr + 2;
                if (pos - trailer_start > 8192) return -1;
                if (empty) {
                    consumed = pos;
                    return 1;
                }
                if (++trailer_lines > 64) return -1;
            }
        }
        if (chunk_sz > max_bytes || out_body.size() > max_bytes - chunk_sz) return -2;
        if (chunk_sz > n - pos || (n - pos) - chunk_sz < 2) return 0;
        out_body.append(buf.data() + pos, chunk_sz);
        if (buf[pos + chunk_sz] != '\r' || buf[pos + chunk_sz + 1] != '\n') return -1;
        pos += chunk_sz + 2;
    }
}

}  // namespace

std::string_view HttpRequestRaw::header(std::string_view lower_name) const noexcept {
    for (const auto& [k, v] : headers) {
        if (k == lower_name) return v;
    }
    return {};
}

// ---- Reactor internals ----

struct HttpServer::Reactor {
    struct Action {
        enum Kind : uint8_t {
            SendResponse,
            AttachChatStream,
            ResumeChatStream,
            AttachCompStream,
            DetachForFallback,
        };
        Kind kind = SendResponse;
        int fd = -1;
        uint64_t conn_gen = 0;
        std::string raw_response;
        bool close_after = false;

        // Stream attach fields
        uint64_t req_id = 0;
        uint64_t prompt_handle = 0;
        bool stream = true;
        std::shared_ptr<StreamSink> sink;
        std::unique_ptr<OpenAIChatStreamSession> chat_session;
        std::unique_ptr<OpenAICompletionStreamSession> comp_session;

        // Optional Pass-2 reasoning-budget wrap context
        std::shared_ptr<const HeldPrompt> wrap_prompt;
        SamplingOptions wrap_sampling;
        std::string wrap_session_id;
        int64_t wrap_orig_max_new = 0;
        int wrap_slot = -1;

        // Fallback detach fields
        std::shared_ptr<HttpRequestRaw> fallback_req;
    };

    struct Conn {
        int fd = -1;
        uint64_t gen = 0;
        enum State : uint8_t {
            ReadHeaders,
            ReadBody,
            InFlightCompute,
            Streaming,
            WriteAndClose,
            WriteAndKeepAlive,
        };
        State state = ReadHeaders;
        bool keep_alive = false;
        bool chunked = false;
        bool peer_eof = false;
        bool sent_100 = false;
        size_t header_end = 0;
        size_t content_length = 0;
        bool read_armed = true;
        bool write_armed = false;

        std::string in_buf;
        HttpRequestRaw req;
        std::string out_buf;
        size_t out_off = 0;

        // Active generation state
        uint64_t active_req_id = 0;
        uint64_t active_prompt_handle = 0;
        bool is_stream = false;
        bool stop_sent = false;
        std::shared_ptr<StreamSink> sink;
        std::unique_ptr<OpenAIChatStreamSession> chat_session;
        std::unique_ptr<OpenAICompletionStreamSession> comp_session;

        // Pass-2 reasoning-budget auto-close state
        std::shared_ptr<const HeldPrompt> wrap_prompt;
        SamplingOptions wrap_sampling;
        std::string wrap_session_id;
        int64_t wrap_orig_max_new = 0;
        int wrap_slot = -1;
        int64_t wrap_reused0 = -1;
        double wrap_prompt_ms0 = 0.0;
    };

    int poller_fd = -1;
    int wake_r = -1;
    int wake_w = -1;
    std::atomic<bool> wake_pending{false};
    std::mutex inbox_mu;
    std::vector<int> new_fds;
    std::vector<Action> actions;
    std::unordered_map<int, std::unique_ptr<Conn>> conns;
    std::unordered_set<int> streaming_fds;
    uint64_t next_gen = 1;
    std::thread thread;

    bool init(std::string& err) {
        int pfd[2] = {-1, -1};
        if (::pipe(pfd) != 0) {
            err = "pipe() failed";
            return false;
        }
        wake_r = pfd[0];
        wake_w = pfd[1];
        set_nonblocking(wake_r);
        set_nonblocking(wake_w);
#if defined(CALDERA_USE_KQUEUE)
        poller_fd = ::kqueue();
        if (poller_fd < 0) { err = "kqueue() failed"; return false; }
        struct kevent ev{};
        EV_SET(&ev, wake_r, EVFILT_READ, EV_ADD, 0, 0, nullptr);
        ::kevent(poller_fd, &ev, 1, nullptr, 0, nullptr);
#elif defined(CALDERA_USE_EPOLL)
        poller_fd = ::epoll_create1(EPOLL_CLOEXEC);
        if (poller_fd < 0) { err = "epoll_create1() failed"; return false; }
        epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.fd = wake_r;
        ::epoll_ctl(poller_fd, EPOLL_CTL_ADD, wake_r, &ev);
#endif
        return true;
    }

    ~Reactor() {
        for (auto& [fd, c] : conns) {
            if (fd >= 0) ::close(fd);
        }
        conns.clear();
        if (poller_fd >= 0) {
#if defined(CALDERA_MOCK_EPOLL)
            mock_epoll_close(poller_fd);
#else
            ::close(poller_fd);
#endif
        }
        if (wake_r >= 0) ::close(wake_r);
        if (wake_w >= 0) ::close(wake_w);
    }

    void wake() {
        if (!wake_pending.exchange(true, std::memory_order_seq_cst)) {
            uint8_t b = 1;
            ssize_t r = ::write(wake_w, &b, 1);
            (void)r;
        }
    }

    void drain_wake() {
        // Drain pipe FIRST, then clear wake_pending with seq_cst BEFORE reading inbox/streams.
        // Any producer pushing after our inbox read is guaranteed to see wake_pending==false and write a byte!
        char buf[128];
        while (::read(wake_r, buf, sizeof(buf)) > 0) {}
        wake_pending.store(false, std::memory_order_seq_cst);
    }

    void add_fd(int fd) {
#if defined(CALDERA_USE_KQUEUE)
        struct kevent ev{};
        EV_SET(&ev, fd, EVFILT_READ, EV_ADD, 0, 0, nullptr);
        ::kevent(poller_fd, &ev, 1, nullptr, 0, nullptr);
#elif defined(CALDERA_USE_EPOLL)
        epoll_event ev{};
        ev.events = EPOLLIN | EPOLLRDHUP;
        ev.data.fd = fd;
        ::epoll_ctl(poller_fd, EPOLL_CTL_ADD, fd, &ev);
#endif
    }

    void update_events(Conn& c, bool want_read, bool want_write) {
        if (c.read_armed == want_read && c.write_armed == want_write) return;
#if defined(CALDERA_USE_KQUEUE)
        struct kevent ev[2];
        int n = 0;
        if (c.read_armed != want_read) {
            EV_SET(&ev[n++], c.fd, EVFILT_READ, want_read ? (EV_ADD | EV_ENABLE) : EV_DELETE, 0, 0, nullptr);
        }
        if (c.write_armed != want_write) {
            EV_SET(&ev[n++], c.fd, EVFILT_WRITE, want_write ? (EV_ADD | EV_ENABLE) : EV_DELETE, 0, 0, nullptr);
        }
        if (n > 0) ::kevent(poller_fd, ev, n, nullptr, 0, nullptr);
#elif defined(CALDERA_USE_EPOLL)
        epoll_event ev{};
        ev.events = (want_read ? (EPOLLIN | EPOLLRDHUP) : 0u) | (want_write ? EPOLLOUT : 0u);
        ev.data.fd = c.fd;
        ::epoll_ctl(poller_fd, EPOLL_CTL_MOD, c.fd, &ev);
#endif
        c.read_armed = want_read;
        c.write_armed = want_write;
    }

    void set_write_interest(Conn& c, bool enable) {
        update_events(c, c.read_armed, enable);
    }

    void set_read_interest(Conn& c, bool enable) {
        update_events(c, enable, c.write_armed);
    }

    void remove_fd(int fd) {
#if defined(CALDERA_USE_KQUEUE)
        struct kevent ev[2];
        EV_SET(&ev[0], fd, EVFILT_READ, EV_DELETE, 0, 0, nullptr);
        EV_SET(&ev[1], fd, EVFILT_WRITE, EV_DELETE, 0, 0, nullptr);
        ::kevent(poller_fd, ev, 2, nullptr, 0, nullptr);
#elif defined(CALDERA_USE_EPOLL)
        ::epoll_ctl(poller_fd, EPOLL_CTL_DEL, fd, nullptr);
#endif
    }

    void post_action(Action&& act) {
        {
            std::lock_guard<std::mutex> lk(inbox_mu);
            actions.push_back(std::move(act));
        }
        wake();
    }
};

// ---- HttpServer ----

HttpServer::HttpServer(ServerConfig cfg,
                       std::shared_ptr<ParallelBpeTokenizer> tokenizer,
                       std::shared_ptr<IRuntimeBridge> bridge,
                       std::shared_ptr<ThreadPool> pool)
    : cfg_(std::move(cfg)),
      pool_(pool ? std::move(pool) : std::make_shared<ThreadPool>(cfg_.worker_threads)),
      tokenizer_(std::move(tokenizer)),
      bridge_(std::move(bridge)),
      tools_cache_(32),
      tool_order_(64) {
    tpl_cfg_.canonical_tools = cfg_.canonical_tools;
    tpl_cfg_.mcp_guard = cfg_.mcp_guard;
    tpl_cfg_.grammar_enabled = cfg_.grammar_enabled;
    tpl_cfg_.grammar_engine = cfg_.grammar_engine;
    tpl_cfg_.gbnf_grammar = cfg_.gbnf_grammar;
    tpl_cfg_.more_samplers = cfg_.more_samplers;
    tpl_cfg_.default_reasoning_effort = cfg_.default_reasoning_effort;
    if (tokenizer_) {
        tpl_cfg_.extra_control_tokens = tokenizer_->control_tokens();
        tokenizer_->set_pool(pool_.get());
    }
}

HttpServer::~HttpServer() { stop(); }

bool HttpServer::start(std::string& err) {
    if (running_.load()) return true;
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        err = std::string("socket() failed: ") + std::strerror(errno);
        return false;
    }
    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#if defined(SO_REUSEPORT)
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        err = "invalid bind host: " + cfg_.host;
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        err = std::string("bind() failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 512) < 0) {
        err = std::string("listen() failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    set_nonblocking(listen_fd_);

    sockaddr_in actual{};
    socklen_t alen = sizeof(actual);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&actual), &alen) == 0) {
        bound_port_ = ntohs(actual.sin_port);
    } else {
        bound_port_ = cfg_.port;
    }

    stopping_.store(false);
    const size_t n_io = std::max<size_t>(1, std::min<size_t>(8, cfg_.io_threads));
    reactors_.clear();
    reactors_.reserve(n_io);
    for (size_t i = 0; i < n_io; ++i) {
        auto r = std::make_unique<Reactor>();
        if (!r->init(err)) {
            stop();
            return false;
        }
        reactors_.push_back(std::move(r));
    }
    running_.store(true, std::memory_order_release);
    for (auto& r : reactors_) {
        Reactor* rp = r.get();
        rp->thread = std::thread([this, rp] { reactor_loop(*rp); });
    }
    accept_thread_ = std::thread([this] { accept_loop(); });
    return true;
}

void HttpServer::stop() {
    if (stopping_.exchange(true)) return;
    running_.store(false, std::memory_order_release);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (bridge_) bridge_->shutdown();

    // Wait for all in-flight ThreadPool compute tasks to finish BEFORE tearing down reactors!
    {
        std::unique_lock<std::mutex> lk(inflight_mu_);
        inflight_cv_.wait(lk, [&] { return inflight_tasks_.load(std::memory_order_acquire) == 0; });
    }

    for (auto& r : reactors_) {
        r->wake();
    }
    for (auto& r : reactors_) {
        if (r->thread.joinable()) r->thread.join();
    }
    reactors_.clear();

    // Shutdown and join any active Python fallback proxy workers so zero detached threads/fds outlive HttpServer.
    std::vector<FallbackWorker> fb_to_join;
    {
        std::lock_guard<std::mutex> lk(fallback_mu_);
        for (auto& fw : fallback_workers_) {
            if (!fw.done->load(std::memory_order_acquire) && fw.client_fd >= 0) {
                ::shutdown(fw.client_fd, SHUT_RDWR);
            }
        }
        fb_to_join.swap(fallback_workers_);
    }
    for (auto& fw : fb_to_join) {
        if (fw.th.joinable()) fw.th.join();
    }
}

HttpServer::Metrics HttpServer::metrics() const noexcept {
    return {
        m_req_total_.load(std::memory_order_relaxed),
        m_req_chat_.load(std::memory_order_relaxed),
        m_req_comp_.load(std::memory_order_relaxed),
        m_req_fallback_.load(std::memory_order_relaxed),
        m_req_err_.load(std::memory_order_relaxed),
        m_prompt_toks_.load(std::memory_order_relaxed),
        m_comp_toks_.load(std::memory_order_relaxed),
        m_sse_chunks_.load(std::memory_order_relaxed),
    };
}

void HttpServer::accept_loop() {
    while (!stopping_.load(std::memory_order_acquire)) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 25);
        if (pr <= 0) continue;
        for (;;) {
            if (stopping_.load(std::memory_order_acquire)) break;
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                break;
            }
            configure_client_socket(cfd);
            Reactor& r = *reactors_[rr_cursor_.fetch_add(1, std::memory_order_relaxed) % reactors_.size()];
            {
                std::lock_guard<std::mutex> lk(r.inbox_mu);
                r.new_fds.push_back(cfd);
            }
            r.wake();
        }
    }
}

void HttpServer::reactor_loop(Reactor& r) {
    struct SharedTaskGuard {
        HttpServer* srv;
        explicit SharedTaskGuard(HttpServer* s) : srv(s) {
            srv->inflight_tasks_.fetch_add(1, std::memory_order_acq_rel);
        }
        ~SharedTaskGuard() {
            if (srv->inflight_tasks_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(srv->inflight_mu_);
                srv->inflight_cv_.notify_all();
            }
        }
    };
    struct SharedPrepareGuard {
        HttpServer* srv;
        std::atomic<bool> active{true};
        explicit SharedPrepareGuard(HttpServer* s) : srv(s) {
            srv->in_flight_preparing_.fetch_add(1, std::memory_order_acq_rel);
        }
        void release() {
            if (!active.exchange(false, std::memory_order_acq_rel)) return;
            if (srv->in_flight_preparing_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                if (srv->bridge_) srv->bridge_->flush_hold();
            }
        }
        ~SharedPrepareGuard() { release(); }
    };

    std::vector<std::function<void()>> pending_pool_tasks;
    auto flush_pending_tasks = [&]() {
        if (!pending_pool_tasks.empty()) {
            pool_->enqueue_batch(pending_pool_tasks);
        }
    };

    auto close_conn = [&](int fd) {
        auto it = r.conns.find(fd);
        if (it == r.conns.end()) return;
        auto& c = *it->second;
        if (c.sink) c.sink->set_cancelled();
        if (c.active_req_id != 0) bridge_->cancel(c.active_req_id);
        if (c.active_prompt_handle != 0) bridge_->release_prompt(c.active_prompt_handle);
        r.streaming_fds.erase(fd);
        r.remove_fd(fd);
        ::close(fd);
        r.conns.erase(it);
    };

    auto flush_out = [&](Reactor::Conn& c) -> bool {
        while (c.out_off < c.out_buf.size()) {
            const ssize_t w = sock_send(c.fd, c.out_buf.data() + c.out_off, c.out_buf.size() - c.out_off);
            if (w > 0) {
                c.out_off += static_cast<size_t>(w);
            } else if (w < 0 && errno == EINTR) {
                continue;
            } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (c.out_off >= 65536 && c.out_off * 2 >= c.out_buf.size()) {
                    c.out_buf.erase(0, c.out_off);
                    c.out_off = 0;
                }
                r.set_write_interest(c, true);
                return true;
            } else {
                return false;  // peer closed / error
            }
        }
        c.out_buf.clear();
        c.out_off = 0;
        r.set_write_interest(c, false);
        return true;
    };

    auto reset_conn_for_keep_alive = [](Reactor::Conn& c) {
        c.req = {};
        c.state = Reactor::Conn::ReadHeaders;
        c.chunked = false;
        c.sent_100 = false;
        c.header_end = 0;
        c.content_length = 0;
        c.wrap_prompt.reset();
        c.wrap_session_id.clear();
        c.wrap_orig_max_new = 0;
        c.wrap_slot = -1;
        c.wrap_reused0 = -1;
        c.wrap_prompt_ms0 = 0.0;
    };

    auto queue_response = [&](Reactor::Conn& c, std::string&& resp, bool close_after) {
        if (c.peer_eof) close_after = true;
        c.out_buf.append(resp);
        c.state = close_after ? Reactor::Conn::WriteAndClose : Reactor::Conn::WriteAndKeepAlive;
        if (!flush_out(c)) {
            close_conn(c.fd);
            return;
        }
        if (c.out_buf.empty()) {
            if (c.state == Reactor::Conn::WriteAndClose) {
                close_conn(c.fd);
            } else {
                reset_conn_for_keep_alive(c);
            }
        }
    };

    auto detach_to_fallback = [&](int fd, std::shared_ptr<HttpRequestRaw> req_ptr) {
        auto it = r.conns.find(fd);
        if (it == r.conns.end()) return;
        r.streaming_fds.erase(fd);
        r.remove_fd(fd);
        r.conns.erase(it);
        m_req_fallback_.fetch_add(1, std::memory_order_relaxed);
        if (stopping_.load(std::memory_order_acquire)) {
            ::close(fd);
            return;
        }
        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        std::lock_guard<std::mutex> lk(fallback_mu_);
        // Reap finished fallback threads lazily so vector stays O(concurrent_fallbacks).
        for (size_t i = 0; i < fallback_workers_.size();) {
            if (fallback_workers_[i].done->load(std::memory_order_acquire)) {
                if (fallback_workers_[i].th.joinable()) fallback_workers_[i].th.join();
                fallback_workers_[i] = std::move(fallback_workers_.back());
                fallback_workers_.pop_back();
            } else {
                ++i;
            }
        }
        if (stopping_.load(std::memory_order_acquire)) {
            ::close(fd);
            return;
        }
        std::thread fb_th([this, fd, req_ptr = std::move(req_ptr), done_flag]() {
            std::string perr;
            if (!proxy_to_python_fallback(fd, *req_ptr, cfg_.fallback_host, cfg_.fallback_port, perr)) {
                const std::string body = build_error_json("server_error", perr);
                const std::string resp = build_json_response(502, body, false, cfg_, req_ptr.get());
                sock_send(fd, resp.data(), resp.size());
            }
            ::close(fd);
            done_flag->store(true, std::memory_order_release);
        });
        fallback_workers_.push_back({fd, std::move(done_flag), std::move(fb_th)});
    };

    auto dispatch_request = [&](Reactor::Conn& c) {
        m_req_total_.fetch_add(1, std::memory_order_relaxed);
        const std::string& path = c.req.path;
        const std::string& method = c.req.method;

        // 1. CORS preflight (no auth required)
        if (method == "OPTIONS") {
            std::string hdr = "HTTP/1.1 204 No Content\r\n";
            append_cors_headers(hdr, cfg_, c.req);
            hdr.append("Content-Length: 0\r\n");
            hdr.append(c.keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n");
            queue_response(c, std::move(hdr), !c.keep_alive);
            return;
        }

        // 2. Fast-path GET endpoints
        if (method == "GET") {
            if (path == "/health" || path == "/api/health") {
                const auto inf = bridge_->info();
                std::string b = "{\"status\":\"ok\",\"max_context\":";
                append_json_int(b, inf.max_context);
                b.append(",\"model\":");
                append_json_string(b, cfg_.model_name, false);
                b.append(",\"images\":false,\"api_key\":");
                b.append(cfg_.api_key.empty() ? "false" : "true");
                b.append(",\"loaded\":");
                b.append(inf.loaded ? "true" : "false");
                b.append(",\"loading\":false,\"service\":\"basalt\",\"http_cpp\":true}");
                queue_response(c, build_json_response(200, b, c.keep_alive, cfg_, &c.req), !c.keep_alive);
                return;
            }
            if (path == "/v1/models" || path == "/models") {
                if (!check_auth(cfg_, c.req)) {
                    queue_response(c, build_json_response(401, build_error_json("authentication_error", "missing or wrong API key"),
                                                          false, cfg_, &c.req), true);
                    return;
                }
                const auto inf = bridge_->info();
                std::string entry = "{\"id\":";
                append_json_string(entry, cfg_.model_name, false);
                entry.append(",\"object\":\"model\",\"created\":0,\"owned_by\":\"basalt\",\"status\":{\"value\":\"loaded\"},\"meta\":{\"n_ctx\":");
                append_json_int(entry, inf.max_context);
                entry.append("}}");
                std::string b = "{\"object\":\"list\",\"data\":[" + entry + "],\"models\":[" + entry + "]}";
                queue_response(c, build_json_response(200, b, c.keep_alive, cfg_, &c.req), !c.keep_alive);
                return;
            }
            if (path == "/v1/status") {
                if (!check_auth(cfg_, c.req)) {
                    queue_response(c, build_json_response(401, build_error_json("authentication_error", "missing or wrong API key"),
                                                          false, cfg_, &c.req), true);
                    return;
                }
                const auto inf = bridge_->info();
                std::string b = "{\"service\":\"basalt\",\"http_cpp\":true,\"model\":";
                append_json_string(b, cfg_.model_name, false);
                b.append(",\"loaded\":true,\"cache_max_tokens\":");
                append_json_int(b, inf.max_context);
                b.append(",\"concurrency\":{\"serving\":");
                append_json_int(b, inf.batch_slots);
                b.append("}");
                if (cfg_.canonical_tools || cfg_.mcp_guard || mcp_guard_.touched()) {
                    const auto gs = mcp_guard_.stats();
                    b.append(",\"mcp_guard\":{\"canonical_tools\":");
                    b.append(cfg_.canonical_tools ? "true" : "false");
                    b.append(",\"enabled\":");
                    b.append(cfg_.mcp_guard ? "true" : "false");
                    b.append(",\"requests_processed\":");
                    append_json_int(b, static_cast<int64_t>(gs.requests_processed));
                    b.append(",\"canonical_tools_applied\":");
                    append_json_int(b, static_cast<int64_t>(gs.canonical_tools_applied));
                    b.append(",\"last_tools_fingerprint\":");
                    if (gs.has_last_tools_fingerprint) append_json_string(b, gs.last_tools_fingerprint, false);
                    else b.append("null");
                    b.append(",\"last_tools_count\":");
                    append_json_int(b, static_cast<int64_t>(gs.last_tools_count));
                    b.append(",\"results_normalized\":");
                    append_json_int(b, static_cast<int64_t>(gs.results_normalized));
                    b.append(",\"duplicates_intercepted\":");
                    append_json_int(b, static_cast<int64_t>(gs.duplicates_intercepted));
                    b.append(",\"schema_validations\":");
                    append_json_int(b, static_cast<int64_t>(gs.schema_validations));
                    b.append(",\"schema_failures\":");
                    append_json_int(b, static_cast<int64_t>(gs.schema_failures));
                    b.append(",\"tracker\":{\"max_repeats\":");
                    append_json_int(b, gs.max_repeats);
                    b.append(",\"active_sessions\":");
                    append_json_int(b, static_cast<int64_t>(gs.active_sessions));
                    b.append(",\"calls_recorded\":");
                    append_json_int(b, static_cast<int64_t>(gs.tracker_calls_recorded));
                    b.append(",\"duplicates_intercepted\":");
                    append_json_int(b, static_cast<int64_t>(gs.tracker_duplicates_intercepted));
                    b.append("}}");
                }
                b.append("}");
                queue_response(c, build_json_response(200, b, c.keep_alive, cfg_, &c.req), !c.keep_alive);
                return;
            }
            if (path == "/metrics") {
                const auto m = metrics();
                const auto ts = tokenizer_->stats();
                std::string b = "{\"http_cpp\":true,\"requests_total\":";
                append_json_int(b, static_cast<int64_t>(m.requests_total));
                b.append(",\"requests_chat\":");
                append_json_int(b, static_cast<int64_t>(m.requests_chat));
                b.append(",\"requests_completions\":");
                append_json_int(b, static_cast<int64_t>(m.requests_completions));
                b.append(",\"requests_fallback\":");
                append_json_int(b, static_cast<int64_t>(m.requests_fallback));
                b.append(",\"prompt_tokens_total\":");
                append_json_int(b, static_cast<int64_t>(m.prompt_tokens_total));
                b.append(",\"completion_tokens_total\":");
                append_json_int(b, static_cast<int64_t>(m.completion_tokens_total));
                b.append(",\"bpe_block_hits\":");
                append_json_int(b, static_cast<int64_t>(ts.block_hits));
                b.append(",\"bpe_block_misses\":");
                append_json_int(b, static_cast<int64_t>(ts.block_misses));
                b.append(",\"bpe_block_coalesced\":");
                append_json_int(b, static_cast<int64_t>(ts.block_coalesced));
                b.append(",\"bpe_cached_tokens_reused\":");
                append_json_int(b, static_cast<int64_t>(ts.cached_tokens_reused));
                b.append("}");
                queue_response(c, build_json_response(200, b, c.keep_alive, cfg_, &c.req), !c.keep_alive);
                return;
            }
        }

        // 3. Hot-path POST generation endpoints
        const bool is_chat = (method == "POST" && path == "/v1/chat/completions");
        const bool is_comp = (method == "POST" && path == "/v1/completions");

        if (!is_chat && !is_comp) {
            if (!cfg_.fallback_host.empty() && cfg_.fallback_port > 0) {
                auto req_ptr = std::make_shared<HttpRequestRaw>(std::move(c.req));
                detach_to_fallback(c.fd, std::move(req_ptr));
                return;
            }
            queue_response(c, build_json_response(404, build_error_json("not_found", "not found"),
                                                  c.keep_alive, cfg_, &c.req), !c.keep_alive);
            return;
        }

        if (!check_auth(cfg_, c.req)) {
            queue_response(c, build_json_response(401, build_error_json("authentication_error", "missing or wrong API key"),
                                                  false, cfg_, &c.req), true);
            return;
        }

        if (stopping_.load(std::memory_order_acquire)) {
            close_conn(c.fd);
            return;
        }

        // Offload JSON parse + native Inkling-2 template + Parallel BPE + Runtime submission to Compute ThreadPool!
        c.state = Reactor::Conn::InFlightCompute;
        const int fd = c.fd;
        const uint64_t gen = c.gen;
        const bool keep_alive = c.keep_alive;
        auto req_ptr = std::make_shared<HttpRequestRaw>(std::move(c.req));

        auto task_guard = std::make_shared<SharedTaskGuard>(this);
        auto prep_guard = std::make_shared<SharedPrepareGuard>(this);
        pending_pool_tasks.emplace_back([this, &r, fd, gen, keep_alive, is_chat, req_ptr = std::move(req_ptr),
                                         task_guard = std::move(task_guard),
                                         prep_guard = std::move(prep_guard)]() mutable {
            (void)task_guard;
            if (stopping_.load(std::memory_order_acquire)) return;

            auto post_reactor_action = [&](Reactor::Action&& act) {
                if (stopping_.load(std::memory_order_acquire)) {
                    if (act.sink) act.sink->set_cancelled();
                    if (act.req_id != 0) bridge_->cancel(act.req_id);
                    if (act.prompt_handle != 0) bridge_->release_prompt(act.prompt_handle);
                    return;
                }
                r.post_action(std::move(act));
            };

            auto send_err = [&](int code, std::string_view type, std::string_view msg) {
                m_req_err_.fetch_add(1, std::memory_order_relaxed);
                Reactor::Action act;
                act.kind = Reactor::Action::SendResponse;
                act.fd = fd;
                act.conn_gen = gen;
                act.raw_response = build_json_response(code, build_error_json(type, msg), false, cfg_, req_ptr.get());
                act.close_after = true;
                post_reactor_action(std::move(act));
            };

            // 1. Parse JSON (with RawToolsCache SIMD bracket-skip probe!)
            JsonDoc doc;
            std::string err;
            JsonDoc::RawToolsProbe probe;
            if (is_chat) {
                probe = [this](std::string_view raw_tools) -> bool {
                    return tools_cache_.find(raw_tools, tpl_cfg_.canonical_tools) != nullptr;
                };
            }
            if (!doc.parse(req_ptr->body, err, probe)) {
                send_err(400, "invalid_request_error", "malformed JSON: " + err);
                return;
            }
            if (!doc.root().is_object()) {
                send_err(400, "invalid_request_error", "send a JSON object");
                return;
            }

            const RuntimeInfo inf = bridge_->info();
            const std::string session_id = extract_session_id(*req_ptr, doc);
            const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));

            if (is_chat) {
                m_req_chat_.fetch_add(1, std::memory_order_relaxed);
                Inkling2TemplateConfig req_tpl_cfg = tpl_cfg_;
                req_tpl_cfg.session_id = session_id;
                req_tpl_cfg.guard_runtime = &mcp_guard_;
                RenderedPrompt prompt;
                SamplingOptions sampling;
                bool needs_fallback = false;
                if (!prepare_openai_chat_request(doc, req_tpl_cfg, &tools_cache_, &tool_order_,
                                                 prompt, sampling, needs_fallback, err, true)) {
                    if (needs_fallback) {
                        if (!cfg_.fallback_host.empty() && cfg_.fallback_port > 0) {
                            Reactor::Action act;
                            act.kind = Reactor::Action::DetachForFallback;
                            act.fd = fd;
                            act.conn_gen = gen;
                            act.fallback_req = std::move(req_ptr);
                            post_reactor_action(std::move(act));
                            return;
                        }
                        send_err(400, "invalid_request_error",
                                 "request requires Python fallback (media/logprobs/logit_bias) and no --fallback-url is configured");
                        return;
                    }
                    send_err(400, "invalid_request_error", err);
                    return;
                }

                // Forced tool opening after thinking forwards to Python fallback when available.
                // Reasoning budget / answer_room auto-close runs natively in C++ via Pass-2 wrap!
                if (!cfg_.fallback_host.empty() && cfg_.fallback_port > 0 &&
                    prompt.thinking && !prompt.forced_opening.empty()) {
                    Reactor::Action act;
                    act.kind = Reactor::Action::DetachForFallback;
                    act.fd = fd;
                    act.conn_gen = gen;
                    act.fallback_req = std::move(req_ptr);
                    post_reactor_action(std::move(act));
                    return;
                }

                // 2. Parallel BPE tokenize (with pre-tokenized RawToolsCache + 16-shard Single-Flight Block Cache!)
                auto held = std::make_shared<HeldPrompt>();
                int64_t gprompt_toks = -1;
                if (!tokenizer_->encode_rendered(prompt, held->ids, err, &gprompt_toks)) {
                    send_err(500, "server_error", "tokenizer error: " + err);
                    return;
                }
                if (gprompt_toks > 0 && !sampling.grammar_json.empty()) {
                    sampling.gprompt = gprompt_toks;
                }
                if (held->ids.empty()) {
                    send_err(400, "invalid_request_error", "empty prompt");
                    return;
                }

                const int64_t n_prompt = static_cast<int64_t>(held->ids.size());
                constexpr int64_t kCtxSlack = 8;
                const int64_t room = inf.max_context - kCtxSlack - n_prompt;
                int64_t max_new = sampling.max_new;
                if (max_new <= 0 || (cfg_.fit_max_tokens && room < 1)) {
                    if (room < 1) {
                        send_err(400, "invalid_request_error", "prompt exceeds model context");
                        return;
                    }
                    max_new = room;
                } else if (max_new > room) {
                    if (!cfg_.fit_max_tokens) {
                        send_err(400, "invalid_request_error", "prompt + max_tokens exceeds model context");
                        return;
                    }
                    max_new = std::max<int64_t>(1, room);
                }

                if (held->ids.size() >= 128) {
                    build_block_hashes_64(held->ids.data(), held->ids.size(), held->block_hashes);
                }
                m_prompt_toks_.fetch_add(static_cast<uint64_t>(n_prompt), std::memory_order_relaxed);

                // 3. Submit zero-copy HeldPrompt to IRuntimeBridge!
                const uint64_t handle = bridge_->hold_prompt(held);
                auto sink = std::make_shared<StreamSink>([&r] { r.wake(); });
                GenRequest greq;
                greq.prompt_handle = handle;
                greq.prompt = held;
                greq.max_new = max_new;
                greq.sampling = sampling;
                greq.session_id = session_id;
                greq.more_coming = (cfg_.batch_slots > 1 && inf.batch_slots > 1) &&
                                   (in_flight_preparing_.load(std::memory_order_acquire) > 1);

                SubmitResult sr = bridge_->submit(greq, sink);
                prep_guard->release();
                if (!sr.ok) {
                    bridge_->release_prompt(handle);
                    send_err(503, "server_error", sr.error.empty() ? "engine busy" : sr.error);
                    return;
                }

                // Compute effective reasoning budget (exact match to serve/service.py:answer_budget).
                int64_t eff_budget = 0;
                if (prompt.thinking) {
                    if (sampling.reasoning_budget > 0) {
                        eff_budget = sampling.reasoning_budget;
                    } else if (!sampling.reasoning_budget_explicit && cfg_.reasoning_budget_tokens > 0) {
                        eff_budget = cfg_.reasoning_budget_tokens;
                    }
                    constexpr int64_t kAnswerRoomMinCap = 32;
                    constexpr int64_t kAnswerReserveMin = 512;
                    const bool explicit_opt_out = sampling.reasoning_budget_explicit && sampling.reasoning_budget <= 0;
                    if (cfg_.answer_room_auto && !explicit_opt_out && max_new >= kAnswerRoomMinCap) {
                        const int64_t reserve = std::min<int64_t>(std::max<int64_t>(kAnswerReserveMin, max_new / 4), max_new / 2);
                        const int64_t answer_room_budget = max_new - reserve;
                        if (answer_room_budget >= 1 && (eff_budget <= 0 || eff_budget > answer_room_budget)) {
                            eff_budget = answer_room_budget;
                        }
                    }
                }
                const int eff_loop_toks = prompt.thinking ? cfg_.thinking_loop_tokens : 0;

                const std::string cid = generate_completion_id("chatcmpl-");
                auto sess = std::make_unique<OpenAIChatStreamSession>(
                    cid, cfg_.model_name, now_ts, n_prompt, sampling.stream,
                    prompt.thinking, prompt.offered_tools, sampling.stop_sequences,
                    inf.eos_ids, prompt.forced_opening, eff_budget, eff_loop_toks);

                Reactor::Action act;
                act.kind = Reactor::Action::AttachChatStream;
                act.fd = fd;
                act.conn_gen = gen;
                act.req_id = sr.req_id;
                act.prompt_handle = handle;
                act.stream = sampling.stream;
                act.close_after = sampling.stream || !keep_alive;
                act.sink = std::move(sink);
                if (eff_budget > 0 || eff_loop_toks > 0) {
                    act.wrap_prompt = held;
                    act.wrap_sampling = sampling;
                    act.wrap_session_id = session_id;
                    act.wrap_orig_max_new = max_new;
                    act.wrap_slot = sr.slot;
                }
                if (sampling.stream) {
                    act.raw_response = build_sse_headers(cfg_, *req_ptr, cid);
                    sess->start_sse(act.raw_response);
                }
                act.chat_session = std::move(sess);
                post_reactor_action(std::move(act));
                return;
            }

            // POST /v1/completions
            m_req_comp_.fetch_add(1, std::memory_order_relaxed);
            RawCompletionRequest creq;
            bool needs_fallback = false;
            if (!prepare_openai_completion_request(doc, tpl_cfg_, creq, needs_fallback, err)) {
                if (needs_fallback) {
                    if (!cfg_.fallback_host.empty() && cfg_.fallback_port > 0) {
                        Reactor::Action act;
                        act.kind = Reactor::Action::DetachForFallback;
                        act.fd = fd;
                        act.conn_gen = gen;
                        act.fallback_req = std::move(req_ptr);
                        post_reactor_action(std::move(act));
                        return;
                    }
                    send_err(400, "invalid_request_error",
                             "request requires Python fallback (logprobs/logit_bias) and no --fallback-url is configured");
                    return;
                }
                send_err(400, "invalid_request_error", err);
                return;
            }

            const std::string full_prompt = creq.suffix.empty() ? creq.prompt : (creq.prompt + creq.suffix);
            auto held = std::make_shared<HeldPrompt>();
            // Raw completions encode plain text with parse_special=false (matching PromptText sp=0)
            if (!tokenizer_->encode(full_prompt, false, {}, held->ids, err)) {
                send_err(500, "server_error", "tokenizer error: " + err);
                return;
            }
            if (held->ids.empty()) {
                send_err(400, "invalid_request_error", "empty prompt");
                return;
            }
            const int64_t n_prompt = static_cast<int64_t>(held->ids.size());
            constexpr int64_t kCtxSlack = 8;
            const int64_t room = inf.max_context - kCtxSlack - n_prompt;
            int64_t max_new = creq.sampling.max_new;
            if (max_new <= 0 || (cfg_.fit_max_tokens && room < 1)) {
                if (room < 1) {
                    send_err(400, "invalid_request_error", "prompt exceeds model context");
                    return;
                }
                max_new = room;
            } else if (max_new > room) {
                if (!cfg_.fit_max_tokens) {
                    send_err(400, "invalid_request_error", "prompt + max_tokens exceeds model context");
                    return;
                }
                max_new = std::max<int64_t>(1, room);
            }
            if (held->ids.size() >= 128) {
                build_block_hashes_64(held->ids.data(), held->ids.size(), held->block_hashes);
            }
            m_prompt_toks_.fetch_add(static_cast<uint64_t>(n_prompt), std::memory_order_relaxed);

            const uint64_t handle = bridge_->hold_prompt(held);
            auto sink = std::make_shared<StreamSink>([&r] { r.wake(); });
            GenRequest greq;
            greq.prompt_handle = handle;
            greq.prompt = held;
            greq.max_new = max_new;
            greq.sampling = creq.sampling;
            greq.session_id = session_id;
            greq.more_coming = (cfg_.batch_slots > 1 && inf.batch_slots > 1) &&
                               (in_flight_preparing_.load(std::memory_order_acquire) > 1);

            SubmitResult sr = bridge_->submit(greq, sink);
            prep_guard->release();
            if (!sr.ok) {
                bridge_->release_prompt(handle);
                send_err(503, "server_error", sr.error.empty() ? "engine busy" : sr.error);
                return;
            }

            const std::string cid = generate_completion_id("cmpl-");
            auto sess = std::make_unique<OpenAICompletionStreamSession>(
                cid, cfg_.model_name, now_ts, n_prompt, creq.sampling.stream, creq.echo,
                creq.prompt, creq.suffix, creq.sampling.stop_sequences, inf.eos_ids);

            Reactor::Action act;
            act.kind = Reactor::Action::AttachCompStream;
            act.fd = fd;
            act.conn_gen = gen;
            act.req_id = sr.req_id;
            act.prompt_handle = handle;
            act.stream = creq.sampling.stream;
            act.close_after = creq.sampling.stream || !keep_alive;
            act.sink = std::move(sink);
            if (creq.sampling.stream) {
                act.raw_response = build_sse_headers(cfg_, *req_ptr, cid);
            }
            act.comp_session = std::move(sess);
            post_reactor_action(std::move(act));
        });
    };

    // Iterative HTTP/1.1 parser & pipelined keep-alive dispatcher:
    // Re-looks up `r.conns.find(fd)` on every iteration so `close_conn` / `detach_to_fallback`
    // can NEVER leave a dangling `Conn&`, and pipelined requests never cause stack recursion!
    auto process_conn_input = [&](int fd) {
        for (;;) {
            auto it = r.conns.find(fd);
            if (it == r.conns.end()) return;
            auto& c = *it->second;
            if (c.in_buf.empty()) return;

            if (c.state == Reactor::Conn::ReadHeaders) {
                const size_t sep = c.in_buf.find("\r\n\r\n");
                if (sep == std::string::npos) {
                    if (c.in_buf.size() > 65536) {
                        queue_response(c, build_json_response(400, build_error_json("invalid_request_error", "headers too large"),
                                                              false, cfg_), true);
                    }
                    return;
                }
                const std::string_view hdr_block(c.in_buf.data(), sep);
                const size_t line0_end = hdr_block.find("\r\n");
                const std::string_view req_line = (line0_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line0_end);
                const size_t sp1 = req_line.find(' ');
                const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
                if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 ||
                    req_line.find(' ', sp2 + 1) != std::string_view::npos) {
                    queue_response(c, build_json_response(400, build_error_json("invalid_request_error", "malformed HTTP request line"),
                                                          false, cfg_), true);
                    return;
                }
                c.req = {};
                c.req.method.assign(req_line.substr(0, sp1));
                c.req.target.assign(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
                if (c.req.target.empty() || (c.req.target[0] != '/' && !(c.req.method == "OPTIONS" && c.req.target == "*"))) {
                    queue_response(c, build_json_response(400, build_error_json("invalid_request_error", "invalid request target"),
                                                          false, cfg_), true);
                    return;
                }
                c.req.path = normalize_path(c.req.target);
                const std::string_view proto = req_line.substr(sp2 + 1);
                if (proto != "HTTP/1.1" && proto != "HTTP/1.0") {
                    queue_response(c, build_json_response(400, build_error_json("invalid_request_error", "unsupported HTTP version"),
                                                          false, cfg_), true);
                    return;
                }
                c.keep_alive = (proto == "HTTP/1.1") && !c.peer_eof;

                bool expect_100 = false;
                bool bad_expect = false;
                bool has_te = false;
                bool has_cl = false;
                size_t first_cl_val = 0;
                bool bad_header = false;
                std::string bad_hdr_msg;

                if (line0_end != std::string_view::npos) {
                    size_t pos = line0_end + 2;
                    while (pos < hdr_block.size()) {
                        size_t nl = hdr_block.find("\r\n", pos);
                        if (nl == std::string_view::npos) nl = hdr_block.size();
                        std::string_view line = hdr_block.substr(pos, nl - pos);
                        pos = nl + 2;
                        if (line.empty()) continue;
                        const size_t col = line.find(':');
                        if (col == std::string_view::npos || col == 0) {
                            bad_header = true;
                            bad_hdr_msg = "malformed HTTP header";
                            break;
                        }
                        std::string_view raw_k = line.substr(0, col);
                        for (char kc : raw_k) {
                            if (static_cast<uint8_t>(kc) <= 0x20 || static_cast<uint8_t>(kc) >= 0x7F) {
                                bad_header = true;
                                bad_hdr_msg = "invalid HTTP header name";
                                break;
                            }
                        }
                        if (bad_header) break;
                        std::string k = to_lower(raw_k);
                        std::string v(trim_sv(line.substr(col + 1)));
                        if (k == "connection") {
                            const std::string lv = to_lower(v);
                            if (lv.find("close") != std::string::npos) c.keep_alive = false;
                            else if (!c.peer_eof && lv.find("keep-alive") != std::string::npos) c.keep_alive = true;
                        } else if (k == "expect") {
                            if (to_lower(v) == "100-continue") expect_100 = true;
                            else bad_expect = true;
                        } else if (k == "transfer-encoding") {
                            has_te = true;
                            // Only pure `chunked` Transfer-Encoding is supported (prevent TE smuggling).
                            if (to_lower(v) != "chunked") {
                                bad_header = true;
                                bad_hdr_msg = "unsupported Transfer-Encoding";
                                break;
                            }
                        } else if (k == "content-length") {
                            if (v.empty()) {
                                bad_header = true;
                                bad_hdr_msg = "invalid Content-Length";
                                break;
                            }
                            for (char dc : v) {
                                if (dc < '0' || dc > '9') {
                                    bad_header = true;
                                    bad_hdr_msg = "invalid Content-Length";
                                    break;
                                }
                            }
                            if (bad_header) break;
                            size_t parsed_cl = 0;
                            auto res = std::from_chars(v.data(), v.data() + v.size(), parsed_cl);
                            if (res.ec != std::errc{} || res.ptr != v.data() + v.size()) {
                                bad_header = true;
                                bad_hdr_msg = "invalid Content-Length";
                                break;
                            }
                            if (has_cl && parsed_cl != first_cl_val) {
                                bad_header = true;
                                bad_hdr_msg = "conflicting Content-Length headers";
                                break;
                            }
                            has_cl = true;
                            first_cl_val = parsed_cl;
                        }
                        c.req.headers.emplace_back(std::move(k), std::move(v));
                    }
                }

                if (bad_header) {
                    queue_response(c, build_json_response(400, build_error_json("invalid_request_error", bad_hdr_msg),
                                                          false, cfg_), true);
                    return;
                }
                if (has_te && has_cl) {
                    // RFC 9112 §6.3.3: reject messages with both Transfer-Encoding and Content-Length.
                    queue_response(c, build_json_response(400, build_error_json("invalid_request_error",
                                                          "both Transfer-Encoding and Content-Length are not allowed"),
                                                          false, cfg_), true);
                    return;
                }
                if (bad_expect) {
                    queue_response(c, build_json_response(417, build_error_json("invalid_request_error",
                                                          "unsupported Expect header"),
                                                          false, cfg_), true);
                    return;
                }

                c.header_end = sep + 4;
                c.chunked = has_te;
                c.content_length = 0;
                if (!c.chunked && has_cl) {
                    if (first_cl_val > cfg_.max_payload_bytes) {
                        queue_response(c, build_json_response(413, build_error_json("invalid_request_error", "request body too large"),
                                                              false, cfg_), true);
                        return;
                    }
                    c.content_length = first_cl_val;
                    // Pre-reserve once to eliminate reallocs on 600 KB payloads!
                    if (c.in_buf.capacity() < c.header_end + c.content_length) {
                        c.in_buf.reserve(c.header_end + c.content_length);
                    }
                }
                if (expect_100 && !c.sent_100) {
                    const bool body_incomplete = c.chunked || (c.in_buf.size() < c.header_end + c.content_length);
                    if (body_incomplete) {
                        c.sent_100 = true;
                        c.out_buf.append("HTTP/1.1 100 Continue\r\n\r\n");
                        if (!flush_out(c)) {
                            close_conn(fd);
                            return;
                        }
                    }
                }
                c.state = Reactor::Conn::ReadBody;
            }

            if (c.state == Reactor::Conn::ReadBody) {
                if (c.chunked) {
                    std::string decoded;
                    size_t consumed = 0;
                    const int st = decode_chunked_body(std::string_view(c.in_buf).substr(c.header_end),
                                                       cfg_.max_payload_bytes, decoded, consumed);
                    if (st == 0) return;
                    if (st == -2) {
                        queue_response(c, build_json_response(413, build_error_json("invalid_request_error", "request body too large"),
                                                              false, cfg_), true);
                        return;
                    }
                    if (st < 0) {
                        queue_response(c, build_json_response(400, build_error_json("invalid_request_error", "malformed chunked request body"),
                                                              false, cfg_), true);
                        return;
                    }
                    c.req.body = std::move(decoded);
                    c.in_buf.erase(0, c.header_end + consumed);
                } else {
                    const size_t total_need = c.header_end + c.content_length;
                    if (c.in_buf.size() < total_need) return;
                    if (c.content_length > 0) {
                        c.req.body.assign(c.in_buf.data() + c.header_end, c.content_length);
                    }
                    c.in_buf.erase(0, total_need);
                }
                dispatch_request(c);
                // Re-lookup `fd`: if synchronous GET/OPTIONS flushed and reset `state == ReadHeaders`
                // while pipelined bytes remain in `c.in_buf`, loop to dispatch the next pipelined request!
                auto it2 = r.conns.find(fd);
                if (it2 != r.conns.end() && it2->second->state == Reactor::Conn::ReadHeaders &&
                    !it2->second->in_buf.empty()) {
                    continue;
                }
                return;
            }
            return;
        }
    };

    auto pump_stream_conn = [&](int fd) {
        auto it = r.conns.find(fd);
        if (it == r.conns.end()) {
            r.streaming_fds.erase(fd);
            return;
        }
        auto& c = *it->second;
        if (!c.sink) {
            r.streaming_fds.erase(fd);
            return;
        }
        TokenChunk ch;
        bool finished = false;
        // Race-free lock-free drain: pop all chunks -> reset_wake_armed(seq_cst) -> re-check empty().
        for (;;) {
            while (c.sink && c.sink->try_pop(ch)) {
                if (ch.count > 0) {
                    bool stop_early = false;
                    if (c.chat_session) {
                        stop_early = c.chat_session->on_tokens(ch.ids, ch.count, *tokenizer_, c.out_buf);
                    } else if (c.comp_session) {
                        stop_early = c.comp_session->on_tokens(ch.ids, ch.count, *tokenizer_, c.out_buf);
                    }
                    m_sse_chunks_.fetch_add(1, std::memory_order_relaxed);
                    if (stop_early && c.active_req_id != 0 && !c.stop_sent) {
                        c.stop_sent = true;
                        bridge_->stop_generation(c.active_req_id);
                    }
                }
                if (ch.is_done) {
                    // Two-pass reasoning-budget / thinking-loop auto-close: append `<|end_message|>` and continue
                    // generation on the same slot (100% KV prefix hit) so long thinking traces leave answer room!
                    if (c.chat_session && c.chat_session->needs_reasoning_wrap() && c.wrap_prompt &&
                        ch.finish != FinishReason::Error && ch.finish != FinishReason::Room) {
                        std::vector<int32_t> close_ids;
                        std::string enc_err;
                        const bool enc_ok = tokenizer_->encode("<|end_message|>", true, {}, close_ids, enc_err) &&
                                            !close_ids.empty();
                        const int64_t rem_max = c.wrap_orig_max_new - c.chat_session->completion_tokens() -
                                                static_cast<int64_t>(close_ids.size());
                        if (enc_ok && rem_max >= 1) {
                            c.wrap_reused0 = ch.reused_tokens;
                            c.wrap_prompt_ms0 = ch.prompt_ms;
                            std::vector<int32_t> gen_ids = c.chat_session->take_pass1_generated_ids();
                            c.chat_session->begin_pass2(close_ids, *tokenizer_, c.out_buf);
                            if (c.active_prompt_handle != 0) {
                                bridge_->release_prompt(c.active_prompt_handle);
                                c.active_prompt_handle = 0;
                            }
                            c.active_req_id = 0;
                            c.sink.reset();
                            c.stop_sent = false;
                            r.streaming_fds.erase(fd);

                            auto base_prompt = std::move(c.wrap_prompt);
                            auto samp2 = std::move(c.wrap_sampling);
                            std::string sess_id2 = std::move(c.wrap_session_id);
                            const int pref_slot = c.wrap_slot;
                            const uint64_t cgen = c.gen;

                            auto task_guard = std::make_shared<SharedTaskGuard>(this);
                            auto prep_guard = std::make_shared<SharedPrepareGuard>(this);
                            pending_pool_tasks.emplace_back([this, &r, fd, cgen, base_prompt = std::move(base_prompt),
                                           gen_ids = std::move(gen_ids), close_ids = std::move(close_ids),
                                           samp2 = std::move(samp2), sess_id2 = std::move(sess_id2),
                                           rem_max, pref_slot, task_guard = std::move(task_guard),
                                           prep_guard = std::move(prep_guard)]() mutable {
                                (void)task_guard;
                                Reactor::Action act;
                                act.kind = Reactor::Action::ResumeChatStream;
                                act.fd = fd;
                                act.conn_gen = cgen;

                                if (!stopping_.load(std::memory_order_acquire)) {
                                    const RuntimeInfo inf2 = bridge_->info();
                                    auto held2 = std::make_shared<HeldPrompt>();
                                    held2->ids.reserve(base_prompt->ids.size() + gen_ids.size() + close_ids.size());
                                    held2->ids.insert(held2->ids.end(), base_prompt->ids.begin(), base_prompt->ids.end());
                                    held2->ids.insert(held2->ids.end(), gen_ids.begin(), gen_ids.end());
                                    held2->ids.insert(held2->ids.end(), close_ids.begin(), close_ids.end());
                                    if (held2->ids.size() >= 128) {
                                        build_block_hashes_64(held2->ids.data(), held2->ids.size(), held2->block_hashes);
                                    }
                                    const uint64_t h2 = bridge_->hold_prompt(held2);
                                    auto sink2 = std::make_shared<StreamSink>([&r] { r.wake(); });
                                    GenRequest greq2;
                                    greq2.prompt_handle = h2;
                                    greq2.prompt = held2;
                                    greq2.max_new = rem_max;
                                    greq2.sampling = samp2;
                                    greq2.session_id = sess_id2;
                                    greq2.preferred_slot = pref_slot;
                                    greq2.more_coming = (cfg_.batch_slots > 1 && inf2.batch_slots > 1) &&
                                                        (in_flight_preparing_.load(std::memory_order_acquire) > 1);

                                    SubmitResult sr2 = bridge_->submit(greq2, sink2);
                                    prep_guard->release();
                                    if (sr2.ok) {
                                        act.req_id = sr2.req_id;
                                        act.prompt_handle = h2;
                                        act.sink = std::move(sink2);
                                    } else {
                                        bridge_->release_prompt(h2);
                                    }
                                }
                                {
                                    std::lock_guard<std::mutex> lk(r.inbox_mu);
                                    r.actions.push_back(std::move(act));
                                }
                                r.wake();
                            });
                            break;
                        }
                    }

                    finished = true;
                    int64_t comp_toks = 0;
                    const bool allow_ka = c.keep_alive && !c.peer_eof;
                    if (c.chat_session) {
                        const int64_t rep_reused = (c.wrap_reused0 >= 0) ? c.wrap_reused0 : ch.reused_tokens;
                        const double rep_pms = (c.wrap_reused0 >= 0) ? c.wrap_prompt_ms0 : ch.prompt_ms;
                        c.chat_session->on_finish(ch.finish, rep_reused, rep_pms, ch.decode_ms, c.out_buf);
                        comp_toks = c.chat_session->completion_tokens();
                        if (!c.is_stream) {
                            std::string body;
                            c.chat_session->build_non_streaming_json(body);
                            c.out_buf = build_json_response(200, body, allow_ka, cfg_, nullptr, c.chat_session->id());
                            c.out_off = 0;
                        }
                    } else if (c.comp_session) {
                        c.comp_session->on_finish(ch.finish, ch.reused_tokens, c.out_buf);
                        comp_toks = c.comp_session->completion_tokens();
                        if (!c.is_stream) {
                            std::string body;
                            c.comp_session->build_non_streaming_json(body);
                            c.out_buf = build_json_response(200, body, allow_ka, cfg_, nullptr, c.comp_session->id());
                            c.out_off = 0;
                        }
                    }
                    m_comp_toks_.fetch_add(static_cast<uint64_t>(comp_toks), std::memory_order_relaxed);
                    if (c.active_prompt_handle != 0) {
                        bridge_->release_prompt(c.active_prompt_handle);
                        c.active_prompt_handle = 0;
                    }
                    c.active_req_id = 0;
                    c.sink.reset();
                    c.chat_session.reset();
                    c.comp_session.reset();
                    c.wrap_prompt.reset();
                    c.wrap_reused0 = -1;
                    r.streaming_fds.erase(fd);
                    c.state = (c.is_stream || !allow_ka) ? Reactor::Conn::WriteAndClose : Reactor::Conn::WriteAndKeepAlive;
                    break;
                }
            }
            if (finished || !c.sink) break;
            c.sink->reset_wake_armed();
            if (c.sink->empty()) break;
        }
        if (!c.out_buf.empty()) {
            if (!flush_out(c)) {
                close_conn(fd);
                return;
            }
        }
        if (finished && c.out_buf.empty()) {
            if (c.state == Reactor::Conn::WriteAndClose) {
                close_conn(fd);
            } else {
                reset_conn_for_keep_alive(c);
                if (!c.in_buf.empty()) process_conn_input(fd);
            }
        }
    };

    std::vector<int> incoming_fds;
    std::vector<Reactor::Action> incoming_actions;
    std::vector<int> active_copy;
    std::vector<char> read_scratch(262144);  // 256 KiB read buffer per reactor (zero heap churn!)

    auto handle_read_and_eof = [&](int fd, bool ev_eof, bool ev_reset) {
        auto it = r.conns.find(fd);
        if (it == r.conns.end()) return;
        auto& c = *it->second;

        if (c.state == Reactor::Conn::ReadHeaders || c.state == Reactor::Conn::ReadBody) {
            bool closed = ev_eof || ev_reset;
            for (;;) {
                const ssize_t n = ::recv(fd, read_scratch.data(), read_scratch.size(), 0);
                if (n > 0) {
                    c.in_buf.append(read_scratch.data(), static_cast<size_t>(n));
                    if (c.in_buf.size() > cfg_.max_payload_bytes + 65536) {
                        queue_response(c, build_json_response(413, build_error_json("invalid_request_error", "request body too large"),
                                                              false, cfg_), true);
                        return;
                    }
                } else if (n == 0) {
                    closed = true;
                    break;
                } else if (errno == EINTR) {
                    continue;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                } else {
                    closed = true;
                    ev_reset = true;
                    break;
                }
            }
            if (ev_reset) {
                close_conn(fd);
                return;
            }
            if (closed) {
                c.peer_eof = true;
                c.keep_alive = false;
            }
            if (!c.in_buf.empty()) {
                process_conn_input(fd);
            }
            auto it2 = r.conns.find(fd);
            if (closed && it2 != r.conns.end()) {
                auto& c2 = *it2->second;
                if (c2.state == Reactor::Conn::ReadHeaders || c2.state == Reactor::Conn::ReadBody) {
                    // Peer closed at idle or with an incomplete HTTP request -> close immediately (never spin on EOF!).
                    close_conn(fd);
                } else {
                    // Valid HTTP request was just dispatched on a half-closed socket (`shutdown(SHUT_WR)`):
                    // disarm read events so the reactor does not spin on EOF while computing/writing the response!
                    c2.peer_eof = true;
                    c2.keep_alive = false;
                    if (c2.state == Reactor::Conn::WriteAndKeepAlive) {
                        c2.state = Reactor::Conn::WriteAndClose;
                    }
                    r.set_read_interest(c2, false);
                }
            }
        } else {
            // Connection was ALREADY in InFlightCompute, Streaming, or Writing when peer closed/aborted!
            char peek_ch = 0;
            ssize_t pr = ::recv(fd, &peek_ch, 1, MSG_PEEK);
            if (pr == 0 || ev_eof || ev_reset ||
                (pr < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                close_conn(fd);
            }
        }
    };

    while (!stopping_.load(std::memory_order_acquire)) {
        // 1. Drain wake pipe + clear wake_pending BEFORE draining inbox & streaming sinks (zero lost wakeups!)
        r.drain_wake();
        {
            std::lock_guard<std::mutex> lk(r.inbox_mu);
            incoming_fds.swap(r.new_fds);
            incoming_actions.swap(r.actions);
        }
        for (int fd : incoming_fds) {
            auto c = std::make_unique<Reactor::Conn>();
            c->fd = fd;
            c->gen = r.next_gen++;
            r.add_fd(fd);
            r.conns[fd] = std::move(c);
        }
        incoming_fds.clear();

        for (auto& act : incoming_actions) {
            auto it = r.conns.find(act.fd);
            if (it == r.conns.end() || it->second->gen != act.conn_gen) {
                // Connection already closed while compute was running: clean up engine resources!
                if (act.sink) act.sink->set_cancelled();
                if (act.req_id != 0) bridge_->cancel(act.req_id);
                if (act.prompt_handle != 0) bridge_->release_prompt(act.prompt_handle);
                continue;
            }
            auto& c = *it->second;
            if (act.kind == Reactor::Action::SendResponse) {
                queue_response(c, std::move(act.raw_response), act.close_after || c.peer_eof);
                auto it2 = r.conns.find(act.fd);
                if (it2 != r.conns.end() && it2->second->state == Reactor::Conn::ReadHeaders &&
                    !it2->second->in_buf.empty()) {
                    process_conn_input(act.fd);
                }
            } else if (act.kind == Reactor::Action::DetachForFallback) {
                detach_to_fallback(act.fd, std::move(act.fallback_req));
            } else if (act.kind == Reactor::Action::ResumeChatStream) {
                if (act.sink && c.chat_session) {
                    c.active_req_id = act.req_id;
                    c.active_prompt_handle = act.prompt_handle;
                    c.stop_sent = false;
                    c.sink = std::move(act.sink);
                    r.streaming_fds.insert(c.fd);
                    pump_stream_conn(c.fd);
                } else if (c.chat_session) {
                    // Pass-2 submission failed (e.g. server stopping): finish cleanly with Length.
                    const bool allow_ka = c.keep_alive && !c.peer_eof;
                    const int64_t rep_reused = (c.wrap_reused0 >= 0) ? c.wrap_reused0 : 0;
                    c.chat_session->on_finish(FinishReason::Length, rep_reused, c.wrap_prompt_ms0, 0.0, c.out_buf);
                    if (!c.is_stream) {
                        std::string body;
                        c.chat_session->build_non_streaming_json(body);
                        c.out_buf = build_json_response(200, body, allow_ka, cfg_, nullptr, c.chat_session->id());
                        c.out_off = 0;
                    }
                    m_comp_toks_.fetch_add(static_cast<uint64_t>(c.chat_session->completion_tokens()), std::memory_order_relaxed);
                    c.chat_session.reset();
                    c.wrap_prompt.reset();
                    c.wrap_reused0 = -1;
                    c.state = (c.is_stream || !allow_ka) ? Reactor::Conn::WriteAndClose : Reactor::Conn::WriteAndKeepAlive;
                    if (!flush_out(c)) {
                        close_conn(c.fd);
                    } else if (c.out_buf.empty()) {
                        if (c.state == Reactor::Conn::WriteAndClose) close_conn(c.fd);
                        else {
                            reset_conn_for_keep_alive(c);
                            if (!c.in_buf.empty()) process_conn_input(c.fd);
                        }
                    }
                }
            } else {
                c.state = Reactor::Conn::Streaming;
                c.active_req_id = act.req_id;
                c.active_prompt_handle = act.prompt_handle;
                c.is_stream = act.stream;
                c.stop_sent = false;
                c.sink = std::move(act.sink);
                c.chat_session = std::move(act.chat_session);
                c.comp_session = std::move(act.comp_session);
                c.wrap_prompt = std::move(act.wrap_prompt);
                c.wrap_sampling = std::move(act.wrap_sampling);
                c.wrap_session_id = std::move(act.wrap_session_id);
                c.wrap_orig_max_new = act.wrap_orig_max_new;
                c.wrap_slot = act.wrap_slot;
                c.wrap_reused0 = -1;
                c.wrap_prompt_ms0 = 0.0;
                if (!act.raw_response.empty()) c.out_buf.append(act.raw_response);
                r.streaming_fds.insert(c.fd);
                pump_stream_conn(c.fd);
            }
        }
        incoming_actions.clear();
        flush_pending_tasks();

        // 2. Drain all active streams that received token chunks since last wake
        if (!r.streaming_fds.empty()) {
            active_copy.assign(r.streaming_fds.begin(), r.streaming_fds.end());
            for (int sfd : active_copy) {
                pump_stream_conn(sfd);
            }
            flush_pending_tasks();
        }

        // 3. Wait for OS I/O or wakeup event
#if defined(CALDERA_USE_KQUEUE)
        struct kevent events[128];
        struct timespec ts{0, 50000000};  // 50 ms safety poll
        int nev = ::kevent(r.poller_fd, nullptr, 0, events, 128, &ts);
        for (int i = 0; i < nev; ++i) {
            const int fd = static_cast<int>(events[i].ident);
            if (fd == r.wake_r) {
                continue;  // Drained at top of loop before inbox check
            }
            auto it = r.conns.find(fd);
            if (it == r.conns.end()) continue;
            auto& c = *it->second;

            if (events[i].filter == EVFILT_WRITE) {
                if (!flush_out(c)) {
                    close_conn(fd);
                    continue;
                }
                if (c.out_buf.empty()) {
                    if (c.state == Reactor::Conn::WriteAndClose) {
                        close_conn(fd);
                        continue;
                    }
                    if (c.state == Reactor::Conn::WriteAndKeepAlive) {
                        reset_conn_for_keep_alive(c);
                        if (!c.in_buf.empty()) process_conn_input(fd);
                    }
                }
                continue;
            }

            if (events[i].filter == EVFILT_READ) {
                const bool ev_eof = (events[i].flags & EV_EOF) != 0;
                const bool ev_err = (events[i].flags & EV_ERROR) != 0 || (ev_eof && events[i].fflags != 0);
                handle_read_and_eof(fd, ev_eof, ev_err);
            }
        }
#elif defined(CALDERA_USE_EPOLL)
        epoll_event events[128];
        int nev = ::epoll_wait(r.poller_fd, events, 128, 50);
        for (int i = 0; i < nev; ++i) {
            const int fd = events[i].data.fd;
            const uint32_t ev = events[i].events;
            if (fd == r.wake_r) {
                continue;  // Drained at top of loop before inbox check
            }
            auto it = r.conns.find(fd);
            if (it == r.conns.end()) continue;

            if (ev & EPOLLERR) {
                close_conn(fd);
                continue;
            }
            if (ev & EPOLLOUT) {
                auto& c = *it->second;
                if (!flush_out(c)) {
                    close_conn(fd);
                    continue;
                }
                if (c.out_buf.empty()) {
                    if (c.state == Reactor::Conn::WriteAndClose) {
                        close_conn(fd);
                        continue;
                    }
                    if (c.state == Reactor::Conn::WriteAndKeepAlive) {
                        reset_conn_for_keep_alive(c);
                        if (!c.in_buf.empty()) process_conn_input(fd);
                    }
                }
            }
            // Note: drain EPOLLIN BEFORE acting on EPOLLHUP / EPOLLRDHUP so half-closed / quick-close
            // requests with unread bytes in the kernel recv buffer are served instead of dropped!
            if ((ev & (EPOLLIN | EPOLLRDHUP | EPOLLHUP)) && r.conns.count(fd)) {
                const bool ev_eof = (ev & (EPOLLRDHUP | EPOLLHUP)) != 0;
                handle_read_and_eof(fd, ev_eof, false);
            }
        }
#endif
        flush_pending_tasks();
    }
    flush_pending_tasks();
}

}  // namespace caldera::http
