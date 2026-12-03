#pragma once

#include "caldera_http/inkling2_template.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace caldera::http {

/// 128-bit per-64-token block hash (bit-exact match to `src/program/serve/prefix_anchor.hpp`).
struct BlockHash64 {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    bool operator==(const BlockHash64&) const = default;
};

void build_block_hashes_64(const int32_t* ids, size_t n, std::vector<BlockHash64>& out);
int64_t shared_start_hashed(const int32_t* a, int64_t an, const std::vector<BlockHash64>& ha,
                            const int32_t* b, int64_t bn, const std::vector<BlockHash64>& hb);

/// Zero-copy held prompt (matches `Runtime::HeldPrompt` in `src/program/serve/state.hpp`).
struct HeldPrompt {
    std::vector<int32_t> ids;
    bool media = false;
    std::vector<BlockHash64> block_hashes;
};

struct SlotMeet {
    int64_t match = 0;
    int64_t held = 0;
};

enum class FinishReason : uint8_t {
    None = 0,
    Stop,
    Length,
    Cancel,
    Room,
    Error,
};

const char* finish_reason_str(FinishReason r) noexcept;

/// Cache-line-aligned token chunk carried in lock-free SPSC rings (fits a full 16-token verify window!).
struct TokenChunk {
    static constexpr size_t kMaxTokens = 16;
    int32_t ids[kMaxTokens] = {};
    uint8_t count = 0;
    bool is_done = false;
    FinishReason finish = FinishReason::None;
    int64_t reused_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    int32_t error_code = 0;
};

/// Single-producer single-consumer lock-free ring buffer (power-of-two capacity).
template <typename T, size_t Capacity>
class SpscRing {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of two");

public:
    bool try_push(const T& item) noexcept {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        const size_t next = (tail + 1) & (Capacity - 1);
        if (next == head_.load(std::memory_order_acquire)) return false;
        buf_[tail] = item;
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const size_t head = head_.load(std::memory_order_relaxed);
        if (head == tail_.load(std::memory_order_acquire)) return false;
        out = buf_[head];
        head_.store((head + 1) & (Capacity - 1), std::memory_order_release);
        return true;
    }

    bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }

private:
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
    T buf_[Capacity];
};

/// Per-request streaming sink bridging Runtime -> HTTP reactor with zero pipe copies.
/// Uses a lock-free 1024-slot SPSC fast-path ring backed by a FIFO overflow deque so the
/// GPU `batch_round` thread NEVER blocks on a slow TCP client and NEVER drops tokens.
class StreamSink {
public:
    using WakeCallback = std::function<void()>;

    explicit StreamSink(WakeCallback on_wake = nullptr) : on_wake_(std::move(on_wake)) {}

    /// Producer side (called by Runtime batch round thread). Never blocks on slow TCP readers.
    bool push_tokens(const int32_t* ids, size_t n);
    void push_done(FinishReason reason, int64_t reused_tokens, double prompt_ms, double decode_ms,
                   const std::string& error_msg = {});

    /// Consumer side (called by HTTP reactor thread or non-stream waiter).
    bool try_pop(TokenChunk& out) noexcept;
    bool wait_pop(TokenChunk& out, int timeout_ms = 100);
    bool empty() const noexcept {
        return ring_.empty() && overflow_count_.load(std::memory_order_acquire) == 0;
    }

    void set_cancelled() noexcept;
    bool is_cancelled() const noexcept { return cancelled_.load(std::memory_order_acquire); }

    std::string error_message() const {
        std::lock_guard<std::mutex> lk(err_mu_);
        return error_msg_;
    }

    void reset_wake_armed() noexcept { wake_armed_.store(false, std::memory_order_seq_cst); }

private:
    bool push_chunk(const TokenChunk& chunk);
    void notify();

    SpscRing<TokenChunk, 1024> ring_;
    mutable std::mutex overflow_mu_;
    std::deque<TokenChunk> overflow_;
    std::atomic<size_t> overflow_count_{0};
    WakeCallback on_wake_;
    std::atomic<bool> wake_armed_{false};
    std::atomic<bool> cancelled_{false};
    std::atomic<uint32_t> cv_waiters_{0};
    std::mutex wait_mu_;
    std::condition_variable wait_cv_;
    mutable std::mutex err_mu_;
    std::string error_msg_;
};

struct RuntimeInfo {
    int64_t max_context = 262144;
    int64_t slot_context = 262144;
    int batch_slots = 64;
    std::string model_name = "Inkling-2-Mini";
    std::vector<int32_t> eos_ids;
    bool loaded = true;
};

struct GenRequest {
    uint64_t prompt_handle = 0;              // Held prompt handle (zero-copy!)
    std::shared_ptr<const HeldPrompt> prompt;  // Direct pointer for in-process zero-copy
    int64_t max_new = 256;
    SamplingOptions sampling;
    std::string session_id;
    int preferred_slot = -1;                 // -1 = bridge picks best slot via PMATCH
    bool more_coming = false;                // Burst coalescing hint: sibling requests are preparing right now
};

struct SubmitResult {
    bool ok = false;
    uint64_t req_id = 0;
    int slot = -1;
    int64_t reused_tokens = 0;
    std::string error;
};

struct BatchSubmitItem {
    GenRequest req;
    std::shared_ptr<StreamSink> sink;
};

/// Abstract Runtime bridge matching `src/program/serve/runtime.cpp` + `protocol.cpp`.
/// Implemented by:
///   (a) InProcessRingBridge (direct zero-copy link into `basalt::program::serve::Runtime`)
///   (b) MockRuntimeBridge (0 ms GPU delay / scripted tokens for local CPU tests & 64-way stress benchmarks)
///   (c) UdsBinaryBridge (binary-framed Unix Domain Socket transport for out-of-process engine mode)
class IRuntimeBridge {
public:
    virtual ~IRuntimeBridge() = default;

    virtual RuntimeInfo info() const = 0;

    /// Hold tokenized prompt zero-copy and compute 64-token block hashes once.
    virtual uint64_t hold_prompt(std::shared_ptr<const HeldPrompt> prompt) = 0;
    virtual void release_prompt(uint64_t handle) = 0;

    /// Zero-copy PMATCH across all idle batch slots using O(L/64) BlockHash64 matching.
    virtual std::vector<SlotMeet> pmatch(uint64_t handle) = 0;

    /// Enqueue one request (or an atomic BGEN_MULTI batch).
    virtual SubmitResult submit(const GenRequest& req, std::shared_ptr<StreamSink> sink) = 0;
    virtual std::vector<SubmitResult> submit_batch(const std::vector<BatchSubmitItem>& items) {
        std::vector<SubmitResult> out;
        out.reserve(items.size());
        for (const auto& it : items) out.push_back(submit(it.req, it.sink));
        return out;
    }

    /// Cancel an active request (client disconnected: suppresses further sink delivery + sends BSTOP).
    virtual void cancel(uint64_t req_id) = 0;

    /// Gracefully stop engine generation (e.g. stop-sequence / EOS hit) while keeping StreamSink open
    /// so the final FinishReason::Stop + usage + `[DONE]` chunk is delivered cleanly to the client.
    virtual void stop_generation(uint64_t req_id) { cancel(req_id); }

    /// Release any pending engine admission hold (`more=1`) when no more burst siblings are preparing.
    virtual void flush_hold() {}

    /// Signal shutdown so any threads waiting for free slots wake immediately.
    virtual void shutdown() {}
};

/// Production In-Process Ring Bridge ready to link directly into `basalt::program::serve::Runtime`.
/// Eliminates stdin/stdout pipes, ASCII token parsing, and HeldPrompt copy-by-value.
class InProcessRingBridge : public IRuntimeBridge {
public:
    struct AdmittedJob {
        uint64_t req_id = 0;
        int slot = -1;
        std::shared_ptr<const HeldPrompt> prompt;
        int64_t max_new = 0;
        SamplingOptions sampling;
        int64_t reused_tokens = 0;
        bool more_coming = false;
    };

    struct EngineHooks {
        /// Called by the engine's dispatch loop or bridge worker when a BGEN_MULTI batch is admitted.
        std::function<void(const std::vector<AdmittedJob>&)> on_admit_batch;
        /// Called when a client disconnects mid-stream (sets BSlot::stop = true).
        std::function<void(int slot)> on_stop_slot;
        /// Called when a burst ends/errors while an admission hold (`more=1`) is armed (pushes `BNOP`).
        std::function<void()> on_flush_hold;
        /// Optional override to query real idle slot token sequences from Runtime::bs.
        std::function<std::vector<SlotMeet>(const HeldPrompt&)> on_pmatch;
    };

    explicit InProcessRingBridge(RuntimeInfo info, EngineHooks hooks = {});
    ~InProcessRingBridge() override = default;

    RuntimeInfo info() const override { return info_; }
    uint64_t hold_prompt(std::shared_ptr<const HeldPrompt> prompt) override;
    void release_prompt(uint64_t handle) override;
    std::vector<SlotMeet> pmatch(uint64_t handle) override;
    SubmitResult submit(const GenRequest& req, std::shared_ptr<StreamSink> sink) override;
    std::vector<SubmitResult> submit_batch(const std::vector<BatchSubmitItem>& items) override;
    void cancel(uint64_t req_id) override;
    void stop_generation(uint64_t req_id) override;
    void flush_hold() override;
    void shutdown() override;

    // ---- Direct in-process callbacks invoked by `Runtime::batch_round` ----
    /// Emit a window of kept token IDs directly into slot `slot`'s lock-free SPSC ring (zero pipe/stdio!).
    void emit_slot_tokens(int slot, const int32_t* ids, size_t n);
    /// Complete active slot `slot` and record its held conversation tokens (and optional Mamba/GDN
    /// recurrent checkpoint positions) for future race-free PMATCH calls.
    void emit_slot_done(int slot, FinishReason reason, int64_t reused, double prompt_ms, double decode_ms,
                        std::shared_ptr<const HeldPrompt> new_held = nullptr,
                        const std::string& error_msg = {},
                        std::vector<int64_t> check_positions = {});

    /// Pick best idle slot given PMATCH results (exact match to ProcessEngine::pick_slot).
    int pick_best_slot_locked(const std::vector<SlotMeet>& meets, int64_t prompt_len,
                              const std::string& session_id);

    size_t active_slots_count() const;
    bool is_hold_armed() const noexcept { return hold_armed_.load(std::memory_order_acquire); }

protected:
    struct SlotState {
        bool busy = false;
        uint64_t active_req_id = 0;
        std::shared_ptr<StreamSink> active_sink;
        std::string owner_session;
        uint64_t last_used_seq = 0;
        std::shared_ptr<const HeldPrompt> held;
        std::vector<int64_t> check_positions;
    };

    int64_t match_slot_locked(const SlotState& sl, const HeldPrompt& p) const;

    RuntimeInfo info_;
    EngineHooks hooks_;
    std::atomic<bool> stopping_{false};

    mutable std::mutex prompts_mu_;
    uint64_t next_handle_ = 1;
    std::unordered_map<uint64_t, std::shared_ptr<const HeldPrompt>> prompts_;

    mutable std::mutex slots_mu_;
    std::condition_variable slots_cv_;
    std::vector<SlotState> slots_;
    std::unordered_map<uint64_t, int> req_to_slot_;
    uint64_t next_req_id_ = 1;
    uint64_t use_clock_ = 1;
    std::atomic<int> busy_slots_{0};

    // Serializes engine admission callbacks (`on_admit_batch`) with `on_flush_hold` (`BNOP`)
    // so `hold_armed_` strictly tracks the last admitted command pushed to the engine queue.
    mutable std::mutex admit_mu_;
    std::atomic<bool> hold_armed_{false};
};

/// Local CPU Mock Runtime Bridge (0 ms GPU delay or scripted replies) built on top of `InProcessRingBridge`.
/// Runs a genuine batched decode worker thread over all active slots (verifying `BGEN_MULTI` admission,
/// O(L/64) hashed `PMATCH`, lock-free SPSC token streaming, and `BSTOP` cancellation locally on Mac CPU).
class MockRuntimeBridge : public InProcessRingBridge {
public:
    struct Options {
        RuntimeInfo info;
        std::vector<std::vector<int32_t>> scripts;  // Optional scripted token replies (round-robin, last repeats)
        int32_t default_token_id = 42;              // Used when scripts is empty
        int32_t eos_token_id = -1;                  // Appended when script finishes (or max_new stops it)
        size_t window_tokens = 8;                   // Simulated tokens emitted per batch window
        int default_gen_tokens = 32;                // Default generation length when scripts empty & max_new huge
        int window_delay_us = 0;                    // 0 = pure host ceiling (0 ms GPU delay)
    };

    explicit MockRuntimeBridge(Options opts);
    ~MockRuntimeBridge() override;

    void set_scripts(std::vector<std::vector<int32_t>> scripts);
    void prewarm_slots(const std::vector<int32_t>& shared_prefix_ids);

    /// Inspection for tests (records last submitted prompts & sampling options).
    struct RecordedRequest {
        std::vector<int32_t> prompt_ids;
        int64_t max_new = 0;
        SamplingOptions sampling;
        int64_t reused_tokens = 0;
        bool more_coming = false;
    };
    std::vector<RecordedRequest> recorded_requests() const;
    void clear_recorded();
    uint64_t flush_hold_count() const noexcept { return flush_hold_count_.load(std::memory_order_acquire); }
    void reset_flush_hold_count() noexcept { flush_hold_count_.store(0, std::memory_order_release); }

private:
    struct ActiveSimSlot {
        bool active = false;
        bool stop = false;
        uint64_t req_id = 0;
        std::shared_ptr<const HeldPrompt> prompt;
        std::vector<int32_t> script;
        bool has_script = false;
        int64_t max_new = 0;
        int64_t produced = 0;
        int64_t reused = 0;
        std::chrono::steady_clock::time_point t0;
    };

    void sim_loop();

    Options opts_;
    std::mutex sim_mu_;
    std::condition_variable sim_cv_;
    std::vector<ActiveSimSlot> sim_slots_;
    size_t script_cursor_ = 0;
    bool stopping_ = false;
    std::thread sim_thread_;

    mutable std::mutex rec_mu_;
    std::vector<RecordedRequest> recorded_;
    std::atomic<uint64_t> flush_hold_count_{0};
};

// ---- Binary-Framed Unix Domain Socket Transport (Optional Out-of-Process Mode) ----

/// Binary-framed UDS server wrapping any `IRuntimeBridge` (lets `basalt --serve --uds /tmp/caldera.sock`
/// expose zero-ASCII binary frames to an out-of-process `caldera-http-cpp` frontend).
class UdsBinaryServer {
public:
    UdsBinaryServer(std::string socket_path, std::shared_ptr<IRuntimeBridge> backend);
    ~UdsBinaryServer();

    bool start(std::string& err);
    void stop();

private:
    void accept_loop();
    void handle_client(int fd);

    std::string socket_path_;
    std::shared_ptr<IRuntimeBridge> backend_;
    int listen_fd_ = -1;
    std::atomic<bool> stopping_{false};
    std::thread accept_thread_;
    std::mutex clients_mu_;
    std::unordered_set<int> client_fds_;
    std::vector<std::thread> client_threads_;
};

/// Binary-framed UDS client implementing `IRuntimeBridge` over a Unix Domain Socket.
class UdsBinaryBridge : public IRuntimeBridge {
public:
    explicit UdsBinaryBridge(std::string socket_path);
    ~UdsBinaryBridge() override;

    bool connect(std::string& err);
    void close();

    RuntimeInfo info() const override { return info_; }
    uint64_t hold_prompt(std::shared_ptr<const HeldPrompt> prompt) override;
    void release_prompt(uint64_t handle) override;
    std::vector<SlotMeet> pmatch(uint64_t handle) override;
    SubmitResult submit(const GenRequest& req, std::shared_ptr<StreamSink> sink) override;
    std::vector<SubmitResult> submit_batch(const std::vector<BatchSubmitItem>& items) override;
    void cancel(uint64_t req_id) override;
    void shutdown() override { close(); }

private:
    void reader_loop();
    bool send_frame(uint8_t msg_type, uint64_t corr_id, const void* payload, uint32_t len);

    struct PendingRpc {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        uint8_t reply_type = 0;
        std::vector<uint8_t> payload;
        std::vector<std::shared_ptr<StreamSink>> sinks;  // Pre-registered for kMsgBgenMultiRep
    };

    std::string socket_path_;
    int fd_ = -1;
    RuntimeInfo info_;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> next_corr_{1};
    std::mutex write_mu_;
    std::mutex pending_mu_;
    std::unordered_map<uint64_t, std::shared_ptr<PendingRpc>> pending_rpcs_;
    std::unordered_map<uint64_t, std::shared_ptr<StreamSink>> active_sinks_;
    std::thread reader_thread_;
};

}  // namespace caldera::http
