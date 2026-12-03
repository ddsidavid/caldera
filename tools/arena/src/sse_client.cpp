#include "caldera_arena/sse_client.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace caldera::arena {

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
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

// Lightweight zero-dep JSON parser for OpenAI SSE frames
struct MiniJson {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    std::string str;
    double num = 0.0;
    std::vector<MiniJson> arr;
    std::vector<std::pair<std::string, MiniJson>> obj;

    const MiniJson* find(std::string_view key) const noexcept {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view s) : s_(s) {}

    bool parse(MiniJson& out) {
        skip_ws();
        return parse_val(out, 0);
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    static bool is_hex(char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static uint32_t hex_v(char c) noexcept {
        if (c >= '0' && c <= '9') return static_cast<uint32_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint32_t>(10 + (c - 'a'));
        return static_cast<uint32_t>(10 + (c - 'A'));
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            if (!is_hex(s_[pos_])) return false;
            v = (v << 4) | hex_v(s_[pos_++]);
        }
        out = v;
        return true;
    }

    bool parse_str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(MiniJson& out, int depth) {
        if (depth > 32) return false;
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '"') {
            out.type = MiniJson::Type::String;
            return parse_str(out.str);
        }
        if (c == '{') {
            out.type = MiniJson::Type::Object;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                MiniJson v;
                if (!parse_val(v, depth + 1)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == '}') { ++pos_; return true; }
                if (s_[pos_] != ',') return false;
                ++pos_;
            }
            return false;
        }
        if (c == '[') {
            out.type = MiniJson::Type::Array;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                MiniJson v;
                if (!parse_val(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ']') { ++pos_; return true; }
                if (s_[pos_] != ',') return false;
                ++pos_;
            }
            return false;
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            out.type = MiniJson::Type::Bool;
            pos_ += 4;
            return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            out.type = MiniJson::Type::Bool;
            pos_ += 5;
            return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            out.type = MiniJson::Type::Null;
            pos_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = pos_;
            if (s_[pos_] == '-') ++pos_;
            while (pos_ < s_.size() && ((s_[pos_] >= '0' && s_[pos_] <= '9') ||
                   s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                   s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            out.type = MiniJson::Type::Number;
            std::string tmp(s_.substr(start, pos_ - start));
            out.num = std::strtod(tmp.c_str(), nullptr);
            return true;
        }
        return false;
    }
};

int connect_tcp(const std::string& host, uint16_t port, int timeout_ms, std::string& err_out) {
    // Fast path for IPv4 numeric literal
    struct sockaddr_in sin{};
    sin.sin_family = AF_INET;
    sin.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &sin.sin_addr) == 1) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { err_out = "socket() failed"; return -1; }
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&sin), sizeof(sin));
        if (rc == 0) return fd;
        if (errno == EINPROGRESS) {
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int prc = ::poll(&pfd, 1, timeout_ms);
            if (prc > 0) {
                int serr = 0;
                socklen_t slen = sizeof(serr);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &serr, &slen) == 0 && serr == 0) {
                    return fd;
                }
                err_out = std::string("connect failed: ") + std::strerror(serr);
            } else {
                err_out = "connect timed out";
            }
        } else {
            err_out = std::string("connect error: ") + std::strerror(errno);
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
        err_out = "DNS resolution failed for " + host;
        return -1;
    }
    int sock = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        int fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        if (rc == 0) { sock = fd; break; }
        if (errno == EINPROGRESS) {
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            if (::poll(&pfd, 1, timeout_ms) > 0) {
                int serr = 0;
                socklen_t slen = sizeof(serr);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &serr, &slen) == 0 && serr == 0) {
                    sock = fd;
                    break;
                }
            }
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);
    if (sock < 0) err_out = "failed to connect to " + host + ":" + port_str;
    return sock;
}

} // namespace

std::optional<ParsedUrl> parse_http_url(std::string_view url) {
    if (url.rfind("http://", 0) == 0) {
        url.remove_prefix(7);
    } else if (url.rfind("https://", 0) == 0) {
        return std::nullopt; // Plain HTTP/1.1 TCP driver (use local proxy/tunnel for TLS)
    }
    ParsedUrl out{};
    const auto slash = url.find('/');
    std::string_view hostport = (slash == std::string_view::npos) ? url : url.substr(0, slash);
    if (slash != std::string_view::npos) {
        out.base_path.assign(url.substr(slash));
        while (!out.base_path.empty() && out.base_path.back() == '/') {
            out.base_path.pop_back();
        }
    }
    if (hostport.empty()) return std::nullopt;
    const auto colon = hostport.rfind(':');
    if (colon == std::string_view::npos) {
        out.host.assign(hostport);
        out.port = 80;
        return out;
    }
    out.host.assign(hostport.substr(0, colon));
    std::string_view port_sv = hostport.substr(colon + 1);
    if (out.host.empty() || port_sv.empty()) return std::nullopt;
    unsigned long p = 0;
    for (char c : port_sv) {
        if (c < '0' || c > '9') return std::nullopt;
        p = p * 10 + static_cast<unsigned long>(c - '0');
        if (p > 65535) return std::nullopt;
    }
    if (p == 0) return std::nullopt;
    out.port = static_cast<uint16_t>(p);
    return out;
}

SseFrameInfo parse_sse_data_frame(std::string_view payload) {
    SseFrameInfo info{};
    payload = trim_sv(payload);
    if (payload == "[DONE]") {
        info.is_done = true;
        return info;
    }
    if (payload.empty() || payload.front() != '{') {
        return info;
    }

    MiniJson root;
    MiniJsonParser parser(payload);
    if (!parser.parse(root) || root.type != MiniJson::Type::Object) {
        return info;
    }

    if (const auto* err_obj = root.find("error"); err_obj != nullptr && err_obj->type != MiniJson::Type::Null) {
        info.has_error = true;
    }

    if (const auto* choices = root.find("choices");
        choices != nullptr && choices->type == MiniJson::Type::Array && !choices->arr.empty()) {
        const auto& c0 = choices->arr[0];
        if (const auto* fr = c0.find("finish_reason"); fr != nullptr && fr->type == MiniJson::Type::String) {
            info.finish_reason = fr->str;
        }
        // /v1/chat/completions delta
        if (const auto* delta = c0.find("delta"); delta != nullptr && delta->type == MiniJson::Type::Object) {
            if (const auto* content = delta->find("content");
                content != nullptr && content->type == MiniJson::Type::String && !content->str.empty()) {
                info.delta_text += content->str;
                info.has_delta_content = true;
            }
            if (const auto* rc = delta->find("reasoning_content");
                rc != nullptr && rc->type == MiniJson::Type::String && !rc->str.empty()) {
                info.delta_text += rc->str;
                info.has_delta_content = true;
            } else if (const auto* r2 = delta->find("reasoning");
                       r2 != nullptr && r2->type == MiniJson::Type::String && !r2->str.empty()) {
                info.delta_text += r2->str;
                info.has_delta_content = true;
            }
            if (const auto* tc = delta->find("tool_calls");
                tc != nullptr && tc->type == MiniJson::Type::Array && !tc->arr.empty()) {
                for (const auto& call : tc->arr) {
                    if (const auto* fn = call.find("function"); fn != nullptr && fn->type == MiniJson::Type::Object) {
                        if (const auto* nm = fn->find("name"); nm != nullptr && nm->type == MiniJson::Type::String && !nm->str.empty()) {
                            info.delta_text += nm->str;
                            info.has_delta_content = true;
                        }
                        if (const auto* args = fn->find("arguments"); args != nullptr && args->type == MiniJson::Type::String && !args->str.empty()) {
                            info.delta_text += args->str;
                            info.has_delta_content = true;
                        }
                    }
                }
            }
        }
        // /v1/completions text
        if (const auto* txt = c0.find("text");
            txt != nullptr && txt->type == MiniJson::Type::String && !txt->str.empty()) {
            info.delta_text += txt->str;
            info.has_delta_content = true;
        }
    }

    if (const auto* usage = root.find("usage"); usage != nullptr && usage->type == MiniJson::Type::Object) {
        info.has_usage = true;
        if (const auto* pt = usage->find("prompt_tokens"); pt != nullptr && pt->type == MiniJson::Type::Number && pt->num >= 0) {
            info.prompt_tokens = static_cast<size_t>(pt->num);
        }
        if (const auto* ct = usage->find("completion_tokens"); ct != nullptr && ct->type == MiniJson::Type::Number && ct->num >= 0) {
            info.completion_tokens = static_cast<size_t>(ct->num);
        }
        if (const auto* ptd = usage->find("prompt_tokens_details"); ptd != nullptr && ptd->type == MiniJson::Type::Object) {
            if (const auto* cached = ptd->find("cached_tokens"); cached != nullptr && cached->type == MiniJson::Type::Number && cached->num >= 0) {
                info.cached_tokens = static_cast<size_t>(cached->num);
            }
        }
        if (const auto* cached_top = usage->find("cached_tokens"); cached_top != nullptr && cached_top->type == MiniJson::Type::Number && cached_top->num >= 0) {
            info.cached_tokens = std::max(info.cached_tokens, static_cast<size_t>(cached_top->num));
        }
    }

    return info;
}

IncrementalChunkDecoder::Result IncrementalChunkDecoder::feed(std::string_view input, std::string& decoded_out) {
    size_t i = 0;
    while (i < input.size()) {
        switch (state_) {
            case State::Done:
                return Result::Done;
            case State::Error:
                return Result::Error;
            case State::SizeLine: {
                const char c = input[i++];
                line_buf_.push_back(c);
                if (line_buf_.size() > 1024) {
                    state_ = State::Error;
                    return Result::Error;
                }
                if (line_buf_.size() >= 2 && line_buf_[line_buf_.size() - 2] == '\r' && line_buf_.back() == '\n') {
                    std::string_view sv(line_buf_.data(), line_buf_.size() - 2);
                    if (const auto semi = sv.find(';'); semi != std::string_view::npos) {
                        sv = sv.substr(0, semi);
                    }
                    sv = trim_sv(sv);
                    if (sv.empty()) {
                        state_ = State::Error;
                        return Result::Error;
                    }
                    constexpr size_t kMaxChunkBytes = 256ULL * 1024ULL * 1024ULL;
                    size_t sz = 0;
                    for (char hc : sv) {
                        if (sz > (kMaxChunkBytes >> 4)) {
                            state_ = State::Error;
                            return Result::Error;
                        }
                        sz <<= 4;
                        if (hc >= '0' && hc <= '9') sz |= static_cast<size_t>(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') sz |= static_cast<size_t>(10 + (hc - 'a'));
                        else if (hc >= 'A' && hc <= 'F') sz |= static_cast<size_t>(10 + (hc - 'A'));
                        else {
                            state_ = State::Error;
                            return Result::Error;
                        }
                    }
                    if (sz > kMaxChunkBytes) {
                        state_ = State::Error;
                        return Result::Error;
                    }
                    line_buf_.clear();
                    remaining_chunk_bytes_ = sz;
                    state_ = (sz == 0) ? State::Trailers : State::Data;
                }
                break;
            }
            case State::Data: {
                const size_t avail = input.size() - i;
                const size_t take = std::min(avail, remaining_chunk_bytes_);
                decoded_out.append(input.data() + i, take);
                i += take;
                remaining_chunk_bytes_ -= take;
                if (remaining_chunk_bytes_ == 0) {
                    state_ = State::DataCr;
                }
                break;
            }
            case State::DataCr: {
                if (input[i++] != '\r') { state_ = State::Error; return Result::Error; }
                state_ = State::DataLf;
                break;
            }
            case State::DataLf: {
                if (input[i++] != '\n') { state_ = State::Error; return Result::Error; }
                state_ = State::SizeLine;
                break;
            }
            case State::Trailers: {
                const char c = input[i++];
                line_buf_.push_back(c);
                if (line_buf_ == "\r\n") {
                    line_buf_.clear();
                    state_ = State::Done;
                    return Result::Done;
                }
                if (line_buf_.size() >= 4 &&
                    line_buf_.compare(line_buf_.size() - 4, 4, "\r\n\r\n") == 0) {
                    line_buf_.clear();
                    state_ = State::Done;
                    return Result::Done;
                }
                break;
            }
        }
    }
    return state_ == State::Done ? Result::Done : Result::Ok;
}

RequestResult execute_sse_request(
    const SseRequestOptions& opts,
    const std::string& json_body,
    Clock::time_point bench_t0,
    size_t req_id,
    RequestRole role,
    size_t turn_idx) {
    RequestResult res{};
    res.req_id = req_id;
    res.role = role;
    res.turn_idx = turn_idx;

    int fd = connect_tcp(opts.host, opts.port, opts.connect_timeout_ms, res.error_msg);
    if (fd < 0) {
        res.finish_reason = "connect_error";
        return res;
    }

    std::string http_req;
    http_req.reserve(json_body.size() + 384);
    http_req += "POST " + opts.path + " HTTP/1.1\r\n";
    http_req += "Host: " + opts.host + ":" + std::to_string(opts.port) + "\r\n";
    http_req += "Content-Type: application/json\r\n";
    http_req += "Accept: text/event-stream\r\n";
    if (!opts.api_key.empty()) {
        http_req += "Authorization: Bearer " + opts.api_key + "\r\n";
    }
    for (const auto& kv : opts.extra_headers) {
        http_req += kv.first + ": " + kv.second + "\r\n";
    }
    http_req += "Content-Length: " + std::to_string(json_body.size()) + "\r\n";
    http_req += "Connection: close\r\n\r\n";
    http_req += json_body;

    // Strict client-clock TTFT starts immediately BEFORE byte-0 leaves userspace!
    const auto t_submit = Clock::now();
    res.t_submit_ms = ms_between(bench_t0, t_submit);
    const auto deadline = t_submit + std::chrono::milliseconds(opts.read_timeout_ms);

    size_t sent = 0;
    while (sent < http_req.size()) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (rem <= 0) {
            ::close(fd);
            res.error_msg = "write timeout";
            res.finish_reason = "timeout";
            return res;
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        if (::poll(&pfd, 1, static_cast<int>(rem)) <= 0) {
            ::close(fd);
            res.error_msg = "write poll timeout";
            res.finish_reason = "timeout";
            return res;
        }
        int sflags = 0;
#ifdef MSG_NOSIGNAL
        sflags |= MSG_NOSIGNAL;
#endif
        ssize_t n = ::send(fd, http_req.data() + sent, http_req.size() - sent, sflags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            continue;
        } else {
            ::close(fd);
            res.error_msg = std::string("send failed: ") + std::strerror(errno);
            res.finish_reason = "write_error";
            return res;
        }
    }

    bool headers_done = false;
    bool is_chunked = false;
    std::string header_buf;
    std::string sse_line_buf;
    IncrementalChunkDecoder chunk_dec;
    bool saw_first_token = false;
    bool saw_done = false;
    bool saw_error_json = false;
    uint64_t recv_seq = 0;
    uint64_t first_token_recv_seq = 0;
    uint64_t prev_token_recv_seq = 0;
    size_t first_recv_chunks = 0;
    Clock::time_point t_first_token{};
    Clock::time_point t_prev_token{};

    auto process_sse_bytes = [&](std::string_view bytes, Clock::time_point arrival_tp, uint64_t cur_recv_seq) {
        sse_line_buf.append(bytes.data(), bytes.size());
        size_t pos = 0;
        while (true) {
            const auto nl = sse_line_buf.find('\n', pos);
            if (nl == std::string::npos) break;
            std::string_view line(sse_line_buf.data() + pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            pos = nl + 1;

            if (line.rfind("data:", 0) == 0) {
                std::string_view data = line.substr(5);
                if (!data.empty() && data.front() == ' ') data.remove_prefix(1);
                const SseFrameInfo frame = parse_sse_data_frame(data);
                if (frame.is_done) {
                    saw_done = true;
                    continue;
                }
                if (frame.has_error) {
                    saw_error_json = true;
                    res.error_msg = "SSE error frame received";
                    continue;
                }
                if (!frame.finish_reason.empty()) {
                    res.finish_reason = frame.finish_reason;
                }
                if (frame.has_usage) {
                    if (frame.prompt_tokens > 0) res.reported_prompt_tokens = frame.prompt_tokens;
                    if (frame.completion_tokens > 0) res.reported_completion_tokens = frame.completion_tokens;
                    if (frame.cached_tokens > 0) res.reported_cached_tokens = frame.cached_tokens;
                }
                if (frame.has_delta_content) {
                    ++res.sse_delta_chunks;
                    res.utf8_bytes += frame.delta_text.size();
                    if (opts.capture_text) {
                        res.response_text += frame.delta_text;
                    }
                    if (!saw_first_token) {
                        saw_first_token = true;
                        t_first_token = arrival_tp;
                        t_prev_token = arrival_tp;
                        first_token_recv_seq = cur_recv_seq;
                        prev_token_recv_seq = cur_recv_seq;
                        first_recv_chunks = 1;
                        res.t_first_token_ms = ms_between(bench_t0, arrival_tp);
                        res.ttft_ms = ms_between(t_submit, arrival_tp);
                    } else if (cur_recv_seq > prev_token_recv_seq) {
                        // Only emit an ITL sample across distinct network recv() flushes so
                        // coalesced/buffered writes never fabricate 0.00ms ITLs.
                        DeltaSample ds{};
                        ds.t_prev_ms = ms_between(bench_t0, t_prev_token);
                        ds.t_curr_ms = ms_between(bench_t0, arrival_tp);
                        ds.itl_ms = ms_between(t_prev_token, arrival_tp);
                        ds.utf8_bytes = frame.delta_text.size();
                        ds.delta_chunks = 1;
                        res.deltas.push_back(ds);
                        t_prev_token = arrival_tp;
                        prev_token_recv_seq = cur_recv_seq;
                    } else if (cur_recv_seq == first_token_recv_seq && res.deltas.empty()) {
                        ++first_recv_chunks;
                    } else if (!res.deltas.empty()) {
                        res.deltas.back().utf8_bytes += frame.delta_text.size();
                        res.deltas.back().delta_chunks += 1;
                    }
                }
            }
        }
        if (pos > 0) {
            sse_line_buf.erase(0, pos);
        }
    };

    char buf[8192];
    std::string decoded_tmp;
    decoded_tmp.reserve(8192);
    bool stream_error = false;

    while (!saw_done) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (rem <= 0) {
            res.error_msg = "read timeout";
            res.finish_reason = "timeout";
            stream_error = true;
            break;
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int prc = ::poll(&pfd, 1, static_cast<int>(rem));
        if (prc <= 0) {
            res.error_msg = "read poll timeout";
            res.finish_reason = "timeout";
            stream_error = true;
            break;
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        const auto recv_tp = Clock::now();
        if (n > 0) {
            ++recv_seq;
            std::string_view incoming(buf, static_cast<size_t>(n));
            if (!headers_done) {
                header_buf.append(incoming.data(), incoming.size());
                const auto hend = header_buf.find("\r\n\r\n");
                if (hend == std::string::npos) {
                    if (header_buf.size() > 65536) {
                        res.error_msg = "HTTP response headers too large";
                        stream_error = true;
                        break;
                    }
                    continue;
                }
                headers_done = true;
                std::string_view hdr_sv(header_buf.data(), hend);
                const auto first_eol = hdr_sv.find("\r\n");
                std::string_view status_line = (first_eol == std::string_view::npos) ? hdr_sv : hdr_sv.substr(0, first_eol);
                const auto sp1 = status_line.find(' ');
                if (sp1 != std::string_view::npos && sp1 + 4 <= status_line.size()) {
                    res.http_status = std::atoi(std::string(status_line.substr(sp1 + 1, 3)).c_str());
                }
                const std::string hdr_lower = to_lower_ascii(hdr_sv);
                if (hdr_lower.find("transfer-encoding:") != std::string::npos &&
                    hdr_lower.find("chunked") != std::string::npos) {
                    is_chunked = true;
                }
                if (res.http_status < 200 || res.http_status >= 300) {
                    res.error_msg = "HTTP status " + std::to_string(res.http_status);
                    res.finish_reason = "http_" + std::to_string(res.http_status);
                    stream_error = true;
                    break;
                }
                incoming = std::string_view(header_buf.data() + hend + 4, header_buf.size() - (hend + 4));
            }
            if (!incoming.empty()) {
                if (is_chunked) {
                    decoded_tmp.clear();
                    const auto dec_res = chunk_dec.feed(incoming, decoded_tmp);
                    if (!decoded_tmp.empty()) {
                        process_sse_bytes(decoded_tmp, recv_tp, recv_seq);
                    }
                    if (dec_res == IncrementalChunkDecoder::Result::Error) {
                        res.error_msg = "malformed chunked response";
                        stream_error = true;
                        break;
                    }
                    if (dec_res == IncrementalChunkDecoder::Result::Done) {
                        break;
                    }
                } else {
                    process_sse_bytes(incoming, recv_tp, recv_seq);
                }
            }
        } else if (n == 0) {
            break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            continue;
        } else {
            res.error_msg = std::string("recv error: ") + std::strerror(errno);
            stream_error = true;
            break;
        }
    }

    const auto t_end = Clock::now();
    ::close(fd);

    res.t_end_ms = ms_between(bench_t0, t_end);
    res.total_latency_ms = ms_between(t_submit, t_end);
    res.first_recv_chunks = first_recv_chunks;
    if (saw_first_token) {
        // Keep exact t_first_token -> t_last_token span (0.0 on single-flush streams so metrics.cpp
        // reports honest E2E tok/s instead of dividing by a 0.02ms [DONE] trailer gap!).
        res.decode_duration_ms = ms_between(t_first_token, t_prev_token);
    }
    res.effective_completion_tokens = (res.reported_completion_tokens > 0)
        ? res.reported_completion_tokens
        : res.sse_delta_chunks;

    bool usage_violation = false;
    if (res.reported_completion_tokens > 0) {
        if (opts.expected_max_tokens > 0 && res.reported_completion_tokens > opts.expected_max_tokens + 16) {
            usage_violation = true;
            res.error_msg = "reported completion_tokens exceeds max_tokens bound";
            res.finish_reason = "usage_violation";
        } else if (res.sse_delta_chunks > 0 &&
                   res.reported_completion_tokens > 32 * res.sse_delta_chunks &&
                   res.utf8_bytes < res.reported_completion_tokens) {
            usage_violation = true;
            res.error_msg = "reported completion_tokens inconsistent with streamed output";
            res.finish_reason = "usage_violation";
        }
    }

    const bool clean_finish = saw_first_token &&
        (saw_done || (!res.finish_reason.empty() && (!is_chunked || chunk_dec.is_done())));
    if (!stream_error && !saw_error_json && !usage_violation &&
        res.http_status >= 200 && res.http_status < 300 && clean_finish) {
        res.ok = true;
    } else if (res.error_msg.empty()) {
        res.error_msg = "empty or incomplete SSE stream";
    }
    return res;
}

} // namespace caldera::arena
