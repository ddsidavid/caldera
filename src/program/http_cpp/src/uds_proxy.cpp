#include "caldera_http/runtime_bridge.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

namespace caldera::http {

namespace {

// Binary-framed UDS wire protocol (little-endian):
//   [uint8_t type][uint8_t flags][uint16_t reserved][uint32_t payload_len][uint64_t corr_id][payload...]
// Zero ASCII token parsing, zero text pipe framing overhead!
constexpr size_t kFrameHeaderBytes = 16;
constexpr uint32_t kMaxFrameBytes = 256u << 20;  // 256 MiB frame sanity ceiling

void disable_sigpipe_fd(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)fd;
#endif
}

enum MsgType : uint8_t {
    kMsgInfoReq = 1,
    kMsgInfoRep = 2,
    kMsgPromptHoldReq = 3,    // [uint8 media][int32 ids...]
    kMsgPromptHoldRep = 4,    // [uint64 handle]
    kMsgPromptFree = 5,       // [uint64 handle]
    kMsgPMatchReq = 6,        // [uint64 handle]
    kMsgPMatchRep = 7,        // [uint32 count][{int64 match, int64 held}...]
    kMsgBgenMultiReq = 8,     // [uint32 count][{uint64 prompt_handle, int64 max_new, int32 pref_slot, str sess, SamplingOptions}...]
    kMsgBgenMultiRep = 9,     // [uint32 count][{uint8 ok, int32 slot, uint64 req_id, int64 reused}...]
    kMsgBStop = 10,           // [uint64 req_id]
    kMsgBt = 11,              // [uint64 req_id][uint32 count][int32 ids...]
    kMsgBDone = 12,           // [uint64 req_id][uint8 finish][int64 reused][double prompt_ms][double decode_ms]
};

bool write_all_fd(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    while (len > 0) {
        ssize_t w = ::send(fd, p, len, flags);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        p += w;
        len -= static_cast<size_t>(w);
    }
    return true;
}

bool read_all_fd(int fd, void* data, size_t len) {
    auto* p = static_cast<uint8_t*>(data);
    while (len > 0) {
        ssize_t r = ::recv(fd, p, len, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        len -= static_cast<size_t>(r);
    }
    return true;
}

void pack_hdr(uint8_t hdr[kFrameHeaderBytes], uint8_t type, uint32_t len, uint64_t corr) {
    hdr[0] = type;
    hdr[1] = 0;
    hdr[2] = 0;
    hdr[3] = 0;
    std::memcpy(hdr + 4, &len, 4);
    std::memcpy(hdr + 8, &corr, 8);
}

void unpack_hdr(const uint8_t hdr[kFrameHeaderBytes], uint8_t& type, uint32_t& len, uint64_t& corr) {
    type = hdr[0];
    std::memcpy(&len, hdr + 4, 4);
    std::memcpy(&corr, hdr + 8, 8);
}

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

template <typename T>
bool read_pod(const std::vector<uint8_t>& buf, size_t& off, T& v) {
    if (off + sizeof(T) > buf.size()) return false;
    std::memcpy(&v, buf.data() + off, sizeof(T));
    off += sizeof(T);
    return true;
}

void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    uint32_t slen = static_cast<uint32_t>(s.size());
    append_pod(buf, slen);
    buf.insert(buf.end(), s.begin(), s.end());
}

bool read_str(const std::vector<uint8_t>& buf, size_t& off, std::string& out) {
    uint32_t slen = 0;
    if (!read_pod(buf, off, slen) || slen > buf.size() - off) return false;
    out.assign(reinterpret_cast<const char*>(buf.data() + off), slen);
    off += slen;
    return true;
}

void append_sampling(std::vector<uint8_t>& buf, const SamplingOptions& s) {
    append_pod(buf, s.max_new);
    append_pod(buf, s.temperature);
    append_pod(buf, s.temperature_set);
    append_pod(buf, s.top_p);
    append_pod(buf, s.top_p_set);
    append_pod(buf, s.top_k);
    append_pod(buf, s.top_k_set);
    append_pod(buf, s.min_p);
    append_pod(buf, s.min_p_set);
    append_pod(buf, s.presence_penalty);
    append_pod(buf, s.presence_penalty_set);
    append_pod(buf, s.frequency_penalty);
    append_pod(buf, s.frequency_penalty_set);
    append_pod(buf, s.repetition_penalty);
    append_pod(buf, s.repetition_penalty_set);
    append_pod(buf, s.penalty_last_n);
    append_pod(buf, s.penalty_last_n_set);
    append_pod(buf, s.seed);
    append_pod(buf, s.seed_set);
    append_pod(buf, s.tfs);
    append_pod(buf, s.typical);
    append_pod(buf, s.top_a);
    append_pod(buf, s.xtc_threshold);
    append_pod(buf, s.xtc_probability);
    append_pod(buf, s.dynatemp_min);
    append_pod(buf, s.dynatemp_max);
    append_pod(buf, s.dynatemp_exponent);
    append_pod(buf, s.smoothing_factor);
    append_pod(buf, s.smoothing_curve);
    append_pod(buf, s.has_more_samplers);
    append_pod(buf, s.stream);
    append_pod(buf, s.return_progress);
    append_pod(buf, s.gprompt);
    append_pod(buf, s.reasoning_budget);
    append_pod(buf, s.relaxed_drafting);
    append_pod(buf, s.relaxed_drafting_set);
    append_pod(buf, s.cvec);
    append_pod(buf, s.cvec_set);
    append_str(buf, s.grammar_json);
    uint32_t n_stops = static_cast<uint32_t>(s.stop_sequences.size());
    append_pod(buf, n_stops);
    for (const auto& st : s.stop_sequences) append_str(buf, st);
}

bool read_sampling(const std::vector<uint8_t>& buf, size_t& off, SamplingOptions& s) {
    if (!read_pod(buf, off, s.max_new) ||
        !read_pod(buf, off, s.temperature) ||
        !read_pod(buf, off, s.temperature_set) ||
        !read_pod(buf, off, s.top_p) ||
        !read_pod(buf, off, s.top_p_set) ||
        !read_pod(buf, off, s.top_k) ||
        !read_pod(buf, off, s.top_k_set) ||
        !read_pod(buf, off, s.min_p) ||
        !read_pod(buf, off, s.min_p_set) ||
        !read_pod(buf, off, s.presence_penalty) ||
        !read_pod(buf, off, s.presence_penalty_set) ||
        !read_pod(buf, off, s.frequency_penalty) ||
        !read_pod(buf, off, s.frequency_penalty_set) ||
        !read_pod(buf, off, s.repetition_penalty) ||
        !read_pod(buf, off, s.repetition_penalty_set) ||
        !read_pod(buf, off, s.penalty_last_n) ||
        !read_pod(buf, off, s.penalty_last_n_set) ||
        !read_pod(buf, off, s.seed) ||
        !read_pod(buf, off, s.seed_set) ||
        !read_pod(buf, off, s.tfs) ||
        !read_pod(buf, off, s.typical) ||
        !read_pod(buf, off, s.top_a) ||
        !read_pod(buf, off, s.xtc_threshold) ||
        !read_pod(buf, off, s.xtc_probability) ||
        !read_pod(buf, off, s.dynatemp_min) ||
        !read_pod(buf, off, s.dynatemp_max) ||
        !read_pod(buf, off, s.dynatemp_exponent) ||
        !read_pod(buf, off, s.smoothing_factor) ||
        !read_pod(buf, off, s.smoothing_curve) ||
        !read_pod(buf, off, s.has_more_samplers) ||
        !read_pod(buf, off, s.stream) ||
        !read_pod(buf, off, s.return_progress) ||
        !read_pod(buf, off, s.gprompt) ||
        !read_pod(buf, off, s.reasoning_budget) ||
        !read_pod(buf, off, s.relaxed_drafting) ||
        !read_pod(buf, off, s.relaxed_drafting_set) ||
        !read_pod(buf, off, s.cvec) ||
        !read_pod(buf, off, s.cvec_set) ||
        !read_str(buf, off, s.grammar_json)) {
        return false;
    }
    uint32_t n_stops = 0;
    if (!read_pod(buf, off, n_stops) || n_stops > 256) return false;
    s.stop_sequences.resize(n_stops);
    for (uint32_t i = 0; i < n_stops; ++i) {
        if (!read_str(buf, off, s.stop_sequences[i])) return false;
    }
    return true;
}

}  // namespace

// ---- UdsBinaryServer ----

UdsBinaryServer::UdsBinaryServer(std::string socket_path, std::shared_ptr<IRuntimeBridge> backend)
    : socket_path_(std::move(socket_path)), backend_(std::move(backend)) {}

UdsBinaryServer::~UdsBinaryServer() { stop(); }

bool UdsBinaryServer::start(std::string& err) {
    ::unlink(socket_path_.c_str());
    listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        err = "socket(AF_UNIX) failed";
        return false;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path_.size() >= sizeof(addr.sun_path)) {
        err = "UDS path too long";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        err = std::string("bind(") + socket_path_ + ") failed: " + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 16) < 0) {
        err = "listen(AF_UNIX) failed";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    int fl = ::fcntl(listen_fd_, F_GETFL, 0);
    if (fl >= 0) ::fcntl(listen_fd_, F_SETFL, fl | O_NONBLOCK);
    stopping_.store(false);
    accept_thread_ = std::thread([this] { accept_loop(); });
    return true;
}

void UdsBinaryServer::stop() {
    if (stopping_.exchange(true)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (int cfd : client_fds_) {
            ::shutdown(cfd, SHUT_RDWR);
        }
        to_join.swap(client_threads_);
    }
    for (auto& th : to_join) {
        if (th.joinable()) th.join();
    }
    ::unlink(socket_path_.c_str());
}

void UdsBinaryServer::accept_loop() {
    while (!stopping_.load()) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 25);
        if (pr <= 0) continue;
        for (;;) {
            if (stopping_.load()) break;
            int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                return;
            }
            // macOS/BSD inherits O_NONBLOCK from listen_fd_; UDS client handlers use blocking read/write loops.
            int cfl = ::fcntl(cfd, F_GETFL, 0);
            if (cfl >= 0) ::fcntl(cfd, F_SETFL, cfl & ~O_NONBLOCK);
            disable_sigpipe_fd(cfd);
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (stopping_.load()) {
                ::close(cfd);
                return;
            }
            client_fds_.insert(cfd);
            client_threads_.emplace_back([this, cfd] { handle_client(cfd); });
        }
    }
}

void UdsBinaryServer::handle_client(int fd) {
    auto write_mu = std::make_shared<std::mutex>();
    auto client_closed = std::make_shared<std::atomic<bool>>(false);
    auto send_msg = [fd, write_mu, client_closed](uint8_t type, uint64_t corr, const void* data, uint32_t len) -> bool {
        if (client_closed->load(std::memory_order_acquire)) return false;
        uint8_t hdr[kFrameHeaderBytes];
        pack_hdr(hdr, type, len, corr);
        std::lock_guard<std::mutex> lk(*write_mu);
        if (client_closed->load(std::memory_order_acquire)) return false;
        if (!write_all_fd(fd, hdr, kFrameHeaderBytes)) return false;
        if (len > 0 && !write_all_fd(fd, data, len)) return false;
        return true;
    };

    struct PumpEntry {
        std::shared_ptr<StreamSink> sink;
        std::shared_ptr<std::atomic<bool>> finished;
        std::thread th;
    };
    std::vector<PumpEntry> pumps;

    uint8_t hdr[kFrameHeaderBytes];
    while (!stopping_.load() && read_all_fd(fd, hdr, kFrameHeaderBytes)) {
        // Reap finished stream pumps so vector stays bounded over long-lived connections.
        for (size_t p = 0; p < pumps.size();) {
            if (pumps[p].finished->load(std::memory_order_acquire)) {
                if (pumps[p].th.joinable()) pumps[p].th.join();
                pumps[p] = std::move(pumps.back());
                pumps.pop_back();
            } else {
                ++p;
            }
        }

        uint8_t type = 0;
        uint32_t len = 0;
        uint64_t corr = 0;
        unpack_hdr(hdr, type, len, corr);
        if (len > kMaxFrameBytes) break;
        std::vector<uint8_t> body(len);
        if (len > 0 && !read_all_fd(fd, body.data(), len)) break;

        if (type == kMsgInfoReq) {
            const auto inf = backend_->info();
            std::vector<uint8_t> rep;
            append_pod(rep, inf.max_context);
            append_pod(rep, inf.slot_context);
            append_pod(rep, inf.batch_slots);
            uint32_t nlen = static_cast<uint32_t>(inf.model_name.size());
            append_pod(rep, nlen);
            rep.insert(rep.end(), inf.model_name.begin(), inf.model_name.end());
            uint32_t n_eos = static_cast<uint32_t>(inf.eos_ids.size());
            append_pod(rep, n_eos);
            for (int32_t e : inf.eos_ids) append_pod(rep, e);
            send_msg(kMsgInfoRep, corr, rep.data(), static_cast<uint32_t>(rep.size()));
        } else if (type == kMsgPromptHoldReq && len >= 1) {
            auto hp = std::make_shared<HeldPrompt>();
            hp->media = body[0] != 0;
            const size_t n_ids = (len - 1) / sizeof(int32_t);
            hp->ids.resize(n_ids);
            if (n_ids > 0) std::memcpy(hp->ids.data(), body.data() + 1, n_ids * sizeof(int32_t));
            const uint64_t handle = backend_->hold_prompt(std::move(hp));
            std::vector<uint8_t> rep;
            append_pod(rep, handle);
            send_msg(kMsgPromptHoldRep, corr, rep.data(), static_cast<uint32_t>(rep.size()));
        } else if (type == kMsgPromptFree && len >= 8) {
            uint64_t handle = 0;
            std::memcpy(&handle, body.data(), 8);
            backend_->release_prompt(handle);
        } else if (type == kMsgPMatchReq && len >= 8) {
            uint64_t handle = 0;
            std::memcpy(&handle, body.data(), 8);
            auto meets = backend_->pmatch(handle);
            std::vector<uint8_t> rep;
            uint32_t cnt = static_cast<uint32_t>(meets.size());
            append_pod(rep, cnt);
            for (const auto& m : meets) {
                append_pod(rep, m.match);
                append_pod(rep, m.held);
            }
            send_msg(kMsgPMatchRep, corr, rep.data(), static_cast<uint32_t>(rep.size()));
        } else if (type == kMsgBgenMultiReq) {
            size_t off = 0;
            uint32_t cnt = 0;
            if (!read_pod(body, off, cnt) || cnt > 4096) continue;
            std::vector<BatchSubmitItem> batch;
            batch.reserve(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                GenRequest req;
                if (!read_pod(body, off, req.prompt_handle) || !read_pod(body, off, req.max_new) ||
                    !read_pod(body, off, req.preferred_slot) || !read_str(body, off, req.session_id) ||
                    !read_sampling(body, off, req.sampling)) {
                    break;
                }
                auto sink = std::make_shared<StreamSink>();
                batch.push_back({std::move(req), std::move(sink)});
            }
            auto results = backend_->submit_batch(batch);
            std::vector<uint8_t> rep;
            uint32_t rcnt = static_cast<uint32_t>(results.size());
            append_pod(rep, rcnt);
            for (const auto& r : results) {
                uint8_t ok = r.ok ? 1 : 0;
                append_pod(rep, ok);
                append_pod(rep, r.slot);
                append_pod(rep, r.req_id);
                append_pod(rep, r.reused_tokens);
            }
            send_msg(kMsgBgenMultiRep, corr, rep.data(), static_cast<uint32_t>(rep.size()));

            // Spawn tracked pump per accepted stream to forward BT / BDONE binary frames back to client.
            for (size_t i = 0; i < results.size(); ++i) {
                if (!results[i].ok) continue;
                uint64_t rid = results[i].req_id;
                auto sink = batch[i].sink;
                auto finished = std::make_shared<std::atomic<bool>>(false);
                std::thread pth([this, send_msg, rid, sink, finished, client_closed] {
                    TokenChunk ch;
                    while (!stopping_.load(std::memory_order_acquire) &&
                           !client_closed->load(std::memory_order_acquire)) {
                        if (!sink->wait_pop(ch, 50)) {
                            if (sink->is_cancelled()) break;
                            continue;
                        }
                        if (ch.count > 0) {
                            std::vector<uint8_t> f;
                            f.reserve(12 + ch.count * 4);
                            append_pod(f, rid);
                            uint32_t c = ch.count;
                            append_pod(f, c);
                            for (uint8_t k = 0; k < ch.count; ++k) append_pod(f, ch.ids[k]);
                            if (!send_msg(kMsgBt, 0, f.data(), static_cast<uint32_t>(f.size()))) {
                                sink->set_cancelled();
                                backend_->cancel(rid);
                                break;
                            }
                        }
                        if (ch.is_done) {
                            std::vector<uint8_t> f;
                            append_pod(f, rid);
                            uint8_t fr = static_cast<uint8_t>(ch.finish);
                            append_pod(f, fr);
                            append_pod(f, ch.reused_tokens);
                            append_pod(f, ch.prompt_ms);
                            append_pod(f, ch.decode_ms);
                            send_msg(kMsgBDone, 0, f.data(), static_cast<uint32_t>(f.size()));
                            break;
                        }
                    }
                    finished->store(true, std::memory_order_release);
                });
                pumps.push_back({std::move(sink), std::move(finished), std::move(pth)});
            }
        } else if (type == kMsgBStop && len >= 8) {
            uint64_t rid = 0;
            std::memcpy(&rid, body.data(), 8);
            backend_->cancel(rid);
        }
    }

    // Client disconnected or server stopping: cancel all active pumps and join before closing fd!
    {
        std::lock_guard<std::mutex> lk(*write_mu);
        client_closed->store(true, std::memory_order_release);
    }
    for (auto& pe : pumps) {
        if (pe.sink) pe.sink->set_cancelled();
    }
    for (auto& pe : pumps) {
        if (pe.th.joinable()) pe.th.join();
    }
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        client_fds_.erase(fd);
    }
    ::close(fd);
}

// ---- UdsBinaryBridge ----

UdsBinaryBridge::UdsBinaryBridge(std::string socket_path) : socket_path_(std::move(socket_path)) {}

UdsBinaryBridge::~UdsBinaryBridge() { close(); }

bool UdsBinaryBridge::connect(std::string& err) {
    fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd_ < 0) {
        err = "socket(AF_UNIX) failed";
        return false;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path_.size() >= sizeof(addr.sun_path)) {
        err = "UDS path too long";
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);
    if (::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        err = std::string("connect(") + socket_path_ + ") failed: " + std::strerror(errno);
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    disable_sigpipe_fd(fd_);
    stopping_.store(false);
    reader_thread_ = std::thread([this] { reader_loop(); });

    // Fetch RuntimeInfo
    auto rpc = std::make_shared<PendingRpc>();
    const uint64_t corr = next_corr_.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_rpcs_[corr] = rpc;
    }
    if (!send_frame(kMsgInfoReq, corr, nullptr, 0)) {
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            pending_rpcs_.erase(corr);
        }
        err = "failed to send INFO over UDS";
        close();
        return false;
    }
    std::unique_lock<std::mutex> rlk(rpc->mu);
    rpc->cv.wait(rlk, [&] { return rpc->done; });
    size_t off = 0;
    uint32_t nlen = 0, n_eos = 0;
    if (!read_pod(rpc->payload, off, info_.max_context) ||
        !read_pod(rpc->payload, off, info_.slot_context) ||
        !read_pod(rpc->payload, off, info_.batch_slots) ||
        !read_pod(rpc->payload, off, nlen) || off + nlen > rpc->payload.size()) {
        err = "malformed INFO reply from UDS";
        return false;
    }
    info_.model_name.assign(reinterpret_cast<const char*>(rpc->payload.data() + off), nlen);
    off += nlen;
    if (read_pod(rpc->payload, off, n_eos)) {
        info_.eos_ids.resize(n_eos);
        for (uint32_t i = 0; i < n_eos; ++i) read_pod(rpc->payload, off, info_.eos_ids[i]);
    }
    return true;
}

void UdsBinaryBridge::close() {
    if (stopping_.exchange(true)) return;
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_RDWR);
    }
    if (reader_thread_.joinable()) reader_thread_.join();
    if (fd_ >= 0) {
        std::lock_guard<std::mutex> lk(write_mu_);
        ::close(fd_);
        fd_ = -1;
    }
}

bool UdsBinaryBridge::send_frame(uint8_t msg_type, uint64_t corr_id, const void* payload, uint32_t len) {
    uint8_t hdr[kFrameHeaderBytes];
    pack_hdr(hdr, msg_type, len, corr_id);
    std::lock_guard<std::mutex> lk(write_mu_);
    if (fd_ < 0) return false;
    if (!write_all_fd(fd_, hdr, kFrameHeaderBytes)) return false;
    if (len > 0 && !write_all_fd(fd_, payload, len)) return false;
    return true;
}

void UdsBinaryBridge::reader_loop() {
    uint8_t hdr[kFrameHeaderBytes];
    while (!stopping_.load() && read_all_fd(fd_, hdr, kFrameHeaderBytes)) {
        uint8_t type = 0;
        uint32_t len = 0;
        uint64_t corr = 0;
        unpack_hdr(hdr, type, len, corr);
        if (len > kMaxFrameBytes) break;
        std::vector<uint8_t> body(len);
        if (len > 0 && !read_all_fd(fd_, body.data(), len)) break;

        if (type == kMsgBt) {
            size_t off = 0;
            uint64_t rid = 0;
            uint32_t cnt = 0;
            if (read_pod(body, off, rid) && read_pod(body, off, cnt) && off + cnt * 4 <= body.size()) {
                std::shared_ptr<StreamSink> sink;
                {
                    std::lock_guard<std::mutex> lk(pending_mu_);
                    auto it = active_sinks_.find(rid);
                    if (it != active_sinks_.end()) sink = it->second;
                }
                if (sink && cnt > 0) {
                    std::vector<int32_t> ids(cnt);
                    std::memcpy(ids.data(), body.data() + off, cnt * sizeof(int32_t));
                    sink->push_tokens(ids.data(), cnt);
                }
            }
        } else if (type == kMsgBDone) {
            size_t off = 0;
            uint64_t rid = 0;
            uint8_t fr = 0;
            int64_t reused = 0;
            double pms = 0, dms = 0;
            if (read_pod(body, off, rid) && read_pod(body, off, fr) && read_pod(body, off, reused) &&
                read_pod(body, off, pms) && read_pod(body, off, dms)) {
                std::shared_ptr<StreamSink> sink;
                {
                    std::lock_guard<std::mutex> lk(pending_mu_);
                    auto it = active_sinks_.find(rid);
                    if (it != active_sinks_.end()) {
                        sink = std::move(it->second);
                        active_sinks_.erase(it);
                    }
                }
                if (sink) sink->push_done(static_cast<FinishReason>(fr), reused, pms, dms);
            }
        } else if (corr != 0) {
            std::shared_ptr<PendingRpc> rpc;
            {
                std::lock_guard<std::mutex> lk(pending_mu_);
                auto it = pending_rpcs_.find(corr);
                if (it != pending_rpcs_.end()) {
                    rpc = std::move(it->second);
                    pending_rpcs_.erase(it);
                }
                // Register stream sinks synchronously BEFORE reading the next UDS frame
                // so fast kMsgBt/kMsgBDone frames arriving right behind kMsgBgenMultiRep are never lost.
                if (rpc && type == kMsgBgenMultiRep && !rpc->sinks.empty()) {
                    size_t off = 0;
                    uint32_t rcnt = 0;
                    if (read_pod(body, off, rcnt)) {
                        for (uint32_t i = 0; i < rcnt; ++i) {
                            uint8_t ok = 0;
                            int32_t slot = -1;
                            uint64_t rid = 0;
                            int64_t reused = 0;
                            if (!read_pod(body, off, ok) || !read_pod(body, off, slot) ||
                                !read_pod(body, off, rid) || !read_pod(body, off, reused)) {
                                break;
                            }
                            if (ok != 0 && i < rpc->sinks.size() && rpc->sinks[i]) {
                                active_sinks_[rid] = rpc->sinks[i];
                            }
                        }
                    }
                }
            }
            if (rpc) {
                {
                    std::lock_guard<std::mutex> rlk(rpc->mu);
                    rpc->reply_type = type;
                    rpc->payload = std::move(body);
                    rpc->done = true;
                }
                rpc->cv.notify_one();
            }
        }
    }
    // Wake any remaining waiters on disconnect
    std::lock_guard<std::mutex> lk(pending_mu_);
    for (auto& [c, rpc] : pending_rpcs_) {
        std::lock_guard<std::mutex> rlk(rpc->mu);
        rpc->done = true;
        rpc->cv.notify_all();
    }
    pending_rpcs_.clear();
    for (auto& [rid, sink] : active_sinks_) {
        sink->push_done(FinishReason::Error, 0, 0, 0, "UDS connection lost");
    }
    active_sinks_.clear();
}

uint64_t UdsBinaryBridge::hold_prompt(std::shared_ptr<const HeldPrompt> prompt) {
    if (!prompt) return 0;
    std::vector<uint8_t> body;
    body.resize(1 + prompt->ids.size() * sizeof(int32_t));
    body[0] = prompt->media ? 1 : 0;
    if (!prompt->ids.empty()) {
        std::memcpy(body.data() + 1, prompt->ids.data(), prompt->ids.size() * sizeof(int32_t));
    }
    auto rpc = std::make_shared<PendingRpc>();
    const uint64_t corr = next_corr_.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_rpcs_[corr] = rpc;
    }
    if (!send_frame(kMsgPromptHoldReq, corr, body.data(), static_cast<uint32_t>(body.size()))) {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_rpcs_.erase(corr);
        return 0;
    }
    std::unique_lock<std::mutex> rlk(rpc->mu);
    rpc->cv.wait(rlk, [&] { return rpc->done; });
    uint64_t handle = 0;
    if (rpc->payload.size() >= 8) std::memcpy(&handle, rpc->payload.data(), 8);
    return handle;
}

void UdsBinaryBridge::release_prompt(uint64_t handle) {
    send_frame(kMsgPromptFree, 0, &handle, sizeof(handle));
}

std::vector<SlotMeet> UdsBinaryBridge::pmatch(uint64_t handle) {
    auto rpc = std::make_shared<PendingRpc>();
    const uint64_t corr = next_corr_.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_rpcs_[corr] = rpc;
    }
    if (!send_frame(kMsgPMatchReq, corr, &handle, sizeof(handle))) {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_rpcs_.erase(corr);
        return {};
    }
    std::unique_lock<std::mutex> rlk(rpc->mu);
    rpc->cv.wait(rlk, [&] { return rpc->done; });
    size_t off = 0;
    uint32_t cnt = 0;
    if (!read_pod(rpc->payload, off, cnt) || cnt > 4096) return {};
    std::vector<SlotMeet> out(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        read_pod(rpc->payload, off, out[i].match);
        read_pod(rpc->payload, off, out[i].held);
    }
    return out;
}

SubmitResult UdsBinaryBridge::submit(const GenRequest& req, std::shared_ptr<StreamSink> sink) {
    std::vector<BatchSubmitItem> one;
    one.push_back({req, std::move(sink)});
    auto res = submit_batch(one);
    return res.empty() ? SubmitResult{false, 0, -1, 0, "UDS submit failed"} : res[0];
}

std::vector<SubmitResult> UdsBinaryBridge::submit_batch(const std::vector<BatchSubmitItem>& items) {
    std::vector<uint8_t> body;
    uint32_t cnt = static_cast<uint32_t>(items.size());
    append_pod(body, cnt);
    std::vector<uint64_t> auto_handles;
    for (const auto& it : items) {
        uint64_t h = it.req.prompt_handle;
        if (h == 0 && it.req.prompt) {
            h = hold_prompt(it.req.prompt);
            if (h != 0) auto_handles.push_back(h);
        }
        append_pod(body, h);
        append_pod(body, it.req.max_new);
        append_pod(body, it.req.preferred_slot);
        append_str(body, it.req.session_id);
        append_sampling(body, it.req.sampling);
    }
    auto release_auto = [&]() {
        for (uint64_t h : auto_handles) release_prompt(h);
    };
    auto rpc = std::make_shared<PendingRpc>();
    rpc->sinks.reserve(items.size());
    for (const auto& it : items) rpc->sinks.push_back(it.sink);
    const uint64_t corr = next_corr_.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_rpcs_[corr] = rpc;
    }
    if (!send_frame(kMsgBgenMultiReq, corr, body.data(), static_cast<uint32_t>(body.size()))) {
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            pending_rpcs_.erase(corr);
        }
        release_auto();
        return std::vector<SubmitResult>(items.size(), {false, 0, -1, 0, "UDS send failed"});
    }
    std::unique_lock<std::mutex> rlk(rpc->mu);
    rpc->cv.wait(rlk, [&] { return rpc->done; });
    release_auto();
    size_t off = 0;
    uint32_t rcnt = 0;
    if (!read_pod(rpc->payload, off, rcnt) || rcnt > 4096) {
        return std::vector<SubmitResult>(items.size(), {false, 0, -1, 0, "UDS malformed reply"});
    }
    std::vector<SubmitResult> out(rcnt);
    for (uint32_t i = 0; i < rcnt; ++i) {
        uint8_t ok = 0;
        read_pod(rpc->payload, off, ok);
        read_pod(rpc->payload, off, out[i].slot);
        read_pod(rpc->payload, off, out[i].req_id);
        read_pod(rpc->payload, off, out[i].reused_tokens);
        out[i].ok = (ok != 0);
    }
    return out;
}

void UdsBinaryBridge::cancel(uint64_t req_id) {
    send_frame(kMsgBStop, 0, &req_id, sizeof(req_id));
}

}  // namespace caldera::http
