#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace caldera::http {

/// Persistent low-overhead thread pool for parallel HTTP compute, JSON parsing,
/// template rendering, and sharded BPE tokenization.
/// Deadlock-free under nested `parallel_for`: waiting callers actively help drain the queue.
class ThreadPool {
public:
    explicit ThreadPool(size_t num_threads = 0) {
        if (num_threads == 0) {
            unsigned hw = std::thread::hardware_concurrency();
            num_threads = hw > 0 ? std::min<size_t>(16, std::max<size_t>(2, hw)) : 4;
        }
        workers_.reserve(num_threads);
        for (size_t i = 0; i < num_threads; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ~ThreadPool() { shutdown(); }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const noexcept { return workers_.size(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return;
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    template <class Fn>
    void enqueue(Fn&& fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return;
            queue_.emplace_back(std::forward<Fn>(fn));
        }
        cv_.notify_one();
    }

    void enqueue_batch(std::vector<std::function<void()>>& tasks) {
        if (tasks.empty()) return;
        const size_t n = tasks.size();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) {
                tasks.clear();
                return;
            }
            for (auto& fn : tasks) {
                queue_.emplace_back(std::move(fn));
            }
        }
        tasks.clear();
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }

    /// Execute `fn(i)` for i in [0, count), fanning out up to `max_tasks` tasks onto the pool.
    /// Caller participates in executing slices AND helps drain queued tasks while waiting,
    /// so nested calls from inside pool threads can never deadlock.
    template <class Fn>
    void parallel_for(size_t count, Fn&& fn, size_t max_tasks = 0) {
        if (count == 0) return;
        if (count == 1 || workers_.empty()) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        const size_t limit = max_tasks > 0 ? std::min(max_tasks, workers_.size()) : workers_.size();
        const size_t n_tasks = std::min(count, limit);
        if (n_tasks <= 1) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }

        struct State {
            std::atomic<size_t> next{1};
            std::atomic<size_t> remaining;
            std::mutex done_mu;
            std::condition_variable done_cv;
        };
        State st;
        st.remaining.store(n_tasks - 1, std::memory_order_relaxed);

        auto run_work = [&]() {
            for (;;) {
                size_t idx = st.next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                fn(idx);
            }
        };

        bool ran_inline = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) {
                ran_inline = true;
            } else {
                for (size_t t = 1; t < n_tasks; ++t) {
                    sub_queue_.emplace_back([&]() {
                        run_work();
                        if (st.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> dlk(st.done_mu);
                            st.done_cv.notify_one();
                        }
                    });
                }
            }
        }
        if (ran_inline) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        cv_.notify_all();

        // Caller immediately runs slice 0 + any unclaimed slices.
        fn(0);
        run_work();

        // Help drain non-blocking parallel_for slice queue while helpers finish so nested pool calls
        // never starve/deadlock AND never steal top-level blocking HTTP tasks from `queue_`.
        while (st.remaining.load(std::memory_order_acquire) > 0) {
            if (!try_run_one()) {
                std::unique_lock<std::mutex> dlk(st.done_mu);
                st.done_cv.wait_for(dlk, std::chrono::microseconds(200),
                                    [&] { return st.remaining.load(std::memory_order_acquire) == 0; });
            }
        }
    }

private:
    bool try_run_one() {
        std::function<void()> task;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (sub_queue_.empty()) return false;
            task = std::move(sub_queue_.front());
            sub_queue_.pop_front();
        }
        task();
        return true;
    }

    void worker_loop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stopping_ || !sub_queue_.empty() || !queue_.empty(); });
                if (stopping_ && sub_queue_.empty() && queue_.empty()) return;
                if (!sub_queue_.empty()) {
                    task = std::move(sub_queue_.front());
                    sub_queue_.pop_front();
                } else {
                    task = std::move(queue_.front());
                    queue_.pop_front();
                }
            }
            task();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> sub_queue_;
    std::deque<std::function<void()>> queue_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

}  // namespace caldera::http
