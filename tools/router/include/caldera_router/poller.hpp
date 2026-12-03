#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/epoll.h>
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__)
#include <sys/event.h>
#include <sys/time.h>
#else
#include <poll.h>
#endif

#include <unistd.h>

namespace caldera::router {

struct PollEvent {
    int fd = -1;
    void* udata = nullptr;
    bool readable = false;
    bool writable = false;
    bool error = false;
    bool eof = false;
};

/// Zero-dependency portable event poller (epoll on Linux, kqueue on macOS/BSD).
class Poller {
public:
    Poller() = default;
    ~Poller() { close_poller(); }

    Poller(const Poller&) = delete;
    Poller& operator=(const Poller&) = delete;

    bool init() {
        close_poller();
#if defined(__linux__)
        fd_ = ::epoll_create1(EPOLL_CLOEXEC);
        return fd_ >= 0;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__)
        fd_ = ::kqueue();
        return fd_ >= 0;
#else
        return true;
#endif
    }

    void close_poller() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        tracked_.clear();
    }

    bool update(int fd, bool want_read, bool want_write, void* udata) {
        if (fd < 0) return false;
        const uint8_t mask = static_cast<uint8_t>((want_read ? 1 : 0) | (want_write ? 2 : 0));
        auto it = tracked_.find(fd);
        const bool exists = (it != tracked_.end());
        const uint8_t prev_mask = exists ? it->second.mask : 0;

        if (exists && prev_mask == mask && it->second.udata == udata) {
            return true;
        }

#if defined(__linux__)
        epoll_event ev{};
        ev.data.ptr = udata;
        ev.events = 0;
        if (want_read) ev.events |= (EPOLLIN | EPOLLRDHUP);
        if (want_write) ev.events |= EPOLLOUT;
        const int op = exists ? EPOLL_CTL_MOD : EPOLL_CTL_ADD;
        if (::epoll_ctl(fd_, op, fd, &ev) < 0) {
            return false;
        }
        tracked_[fd] = Tracked{mask, udata};
        return true;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__)
        struct kevent changes[2];
        int nchanges = 0;

        const bool had_read = (prev_mask & 1) != 0;
        const bool had_write = (prev_mask & 2) != 0;

        if (want_read && (!had_read || (exists && it->second.udata != udata))) {
            EV_SET(&changes[nchanges++], static_cast<uintptr_t>(fd), EVFILT_READ,
                   EV_ADD | EV_ENABLE, 0, 0, udata);
        } else if (!want_read && had_read) {
            EV_SET(&changes[nchanges++], static_cast<uintptr_t>(fd), EVFILT_READ,
                   EV_DELETE, 0, 0, nullptr);
        }

        if (want_write && (!had_write || (exists && it->second.udata != udata))) {
            EV_SET(&changes[nchanges++], static_cast<uintptr_t>(fd), EVFILT_WRITE,
                   EV_ADD | EV_ENABLE, 0, 0, udata);
        } else if (!want_write && had_write) {
            EV_SET(&changes[nchanges++], static_cast<uintptr_t>(fd), EVFILT_WRITE,
                   EV_DELETE, 0, 0, nullptr);
        }

        if (nchanges > 0) {
            if (::kevent(fd_, changes, nchanges, nullptr, 0, nullptr) < 0) {
                return false;
            }
        }
        tracked_[fd] = Tracked{mask, udata};
        return true;
#else
        tracked_[fd] = Tracked{mask, udata};
        return true;
#endif
    }

    void remove(int fd) {
        if (fd < 0) return;
        auto it = tracked_.find(fd);
        if (it == tracked_.end()) return;
        const uint8_t prev_mask = it->second.mask;
        tracked_.erase(it);

#if defined(__linux__)
        (void)prev_mask;
        if (fd_ >= 0) {
            ::epoll_ctl(fd_, EPOLL_CTL_DEL, fd, nullptr);
        }
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__)
        if (fd_ >= 0) {
            struct kevent changes[2];
            int nchanges = 0;
            if (prev_mask & 1) {
                EV_SET(&changes[nchanges++], static_cast<uintptr_t>(fd), EVFILT_READ, EV_DELETE, 0, 0, nullptr);
            }
            if (prev_mask & 2) {
                EV_SET(&changes[nchanges++], static_cast<uintptr_t>(fd), EVFILT_WRITE, EV_DELETE, 0, 0, nullptr);
            }
            if (nchanges > 0) {
                ::kevent(fd_, changes, nchanges, nullptr, 0, nullptr);
            }
        }
#else
        (void)prev_mask;
#endif
    }

    int wait(std::vector<PollEvent>& out, int timeout_ms) {
        out.clear();
#if defined(__linux__)
        constexpr int kMaxEvents = 256;
        epoll_event raw[kMaxEvents];
        const int n = ::epoll_wait(fd_, raw, kMaxEvents, timeout_ms);
        if (n <= 0) return n;
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            PollEvent pe{};
            pe.udata = raw[i].data.ptr;
            // Resolve fd via udata-backed mapping or store in caller (caller uses udata)
            pe.readable = (raw[i].events & EPOLLIN) != 0;
            pe.writable = (raw[i].events & EPOLLOUT) != 0;
            pe.error = (raw[i].events & EPOLLERR) != 0;
            pe.eof = (raw[i].events & (EPOLLHUP | EPOLLRDHUP)) != 0;
            out.push_back(pe);
        }
        return n;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__)
        constexpr int kMaxEvents = 256;
        struct kevent raw[kMaxEvents];
        struct timespec ts{};
        ts.tv_sec = timeout_ms / 1000;
        ts.tv_nsec = (timeout_ms % 1000) * 1000000L;
        const int n = ::kevent(fd_, nullptr, 0, raw, kMaxEvents, timeout_ms >= 0 ? &ts : nullptr);
        if (n <= 0) return n;

        // Coalesce EVFILT_READ and EVFILT_WRITE for the same fd into one PollEvent
        std::unordered_map<int, size_t> fd_to_idx;
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const int ev_fd = static_cast<int>(raw[i].ident);
            auto it = fd_to_idx.find(ev_fd);
            size_t idx = 0;
            if (it == fd_to_idx.end()) {
                idx = out.size();
                fd_to_idx[ev_fd] = idx;
                PollEvent pe{};
                pe.fd = ev_fd;
                pe.udata = raw[i].udata;
                out.push_back(pe);
            } else {
                idx = it->second;
            }
            PollEvent& pe = out[idx];
            if (raw[i].filter == EVFILT_READ) {
                pe.readable = true;
            } else if (raw[i].filter == EVFILT_WRITE) {
                pe.writable = true;
            }
            if ((raw[i].flags & EV_ERROR) != 0) {
                pe.error = true;
            }
            if ((raw[i].flags & EV_EOF) != 0) {
                pe.eof = true;
            }
        }
        return static_cast<int>(out.size());
#else
        std::vector<pollfd> pfds;
        pfds.reserve(tracked_.size());
        for (const auto& kv : tracked_) {
            pollfd p{};
            p.fd = kv.first;
            if (kv.second.mask & 1) p.events |= POLLIN;
            if (kv.second.mask & 2) p.events |= POLLOUT;
            pfds.push_back(p);
        }
        const int n = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), timeout_ms);
        if (n <= 0) return n;
        for (const auto& p : pfds) {
            if (p.revents == 0) continue;
            auto it = tracked_.find(p.fd);
            if (it == tracked_.end()) continue;
            PollEvent pe{};
            pe.fd = p.fd;
            pe.udata = it->second.udata;
            pe.readable = (p.revents & POLLIN) != 0;
            pe.writable = (p.revents & POLLOUT) != 0;
            pe.error = (p.revents & (POLLERR | POLLNVAL)) != 0;
            pe.eof = (p.revents & POLLHUP) != 0;
            out.push_back(pe);
        }
        return static_cast<int>(out.size());
#endif
    }

private:
    struct Tracked {
        uint8_t mask = 0;
        void* udata = nullptr;
    };

    int fd_ = -1;
    std::unordered_map<int, Tracked> tracked_;
};

} // namespace caldera::router
