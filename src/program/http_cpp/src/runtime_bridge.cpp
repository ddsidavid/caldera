#include "caldera_http/runtime_bridge.hpp"

#include <algorithm>
#include <cstring>

namespace caldera::http {

// Exact 128-bit per-64-token block hash matching `src/program/serve/prefix_anchor.hpp`
void build_block_hashes_64(const int32_t* ids, size_t n, std::vector<BlockHash64>& out) {
    const size_t nb = n >> 6;
    out.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
        const int32_t* p = ids + (b << 6);
        uint64_t h0 = 14695981039346656037ull;
        uint64_t h1 = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 64; ++i) {
            const uint64_t v = static_cast<uint32_t>(p[i]);
            h0 = (h0 ^ v) * 1099511628211ull;
            h1 = (h1 ^ (v + 0x517CC1B727220A95ull)) * 0xFF51AFD7ED558CCDull;
            h1 ^= h1 >> 31;
        }
        out[b] = {h0, h1};
    }
}

int64_t shared_start_hashed(const int32_t* a, int64_t an, const std::vector<BlockHash64>& ha,
                            const int32_t* b, int64_t bn, const std::vector<BlockHash64>& hb) {
    const int64_t lim = std::min(an, bn);
    if (lim <= 0) return 0;
    const size_t max_blk = std::min({static_cast<size_t>(lim >> 6), ha.size(), hb.size()});
    size_t blk = 0;
    while (blk < max_blk && ha[blk] == hb[blk]) ++blk;
    const int64_t off = static_cast<int64_t>(blk << 6);
    return off + (std::mismatch(a + off, a + lim, b + off).first - (a + off));
}

const char* finish_reason_str(FinishReason r) noexcept {
    switch (r) {
        case FinishReason::Stop: return "stop";
        case FinishReason::Length: return "length";
        case FinishReason::Cancel: return "stop";
        case FinishReason::Room: return "length";
        case FinishReason::Error: return "error";
        default: return "stop";
    }
}

// ---- StreamSink ----

bool StreamSink::push_chunk(const TokenChunk& chunk) {
    if (cancelled_.load(std::memory_order_acquire)) return false;
    if (overflow_count_.load(std::memory_order_acquire) == 0 && ring_.try_push(chunk)) {
        return true;
    }
    std::lock_guard<std::mutex> lk(overflow_mu_);
    if (cancelled_.load(std::memory_order_acquire)) return false;
    if (overflow_.empty() && ring_.try_push(chunk)) {
        return true;
    }
    // Safety ceiling (~4.1M tokens) against an infinitely wedged consumer that never cancels.
    if (overflow_.size() >= 262144) {
        cancelled_.store(true, std::memory_order_release);
        overflow_.clear();
        overflow_count_.store(0, std::memory_order_release);
        return false;
    }
    overflow_.push_back(chunk);
    overflow_count_.store(overflow_.size(), std::memory_order_release);
    return true;
}

void StreamSink::notify() {
    if (cv_waiters_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(wait_mu_);
        wait_cv_.notify_all();
    } else {
        wait_cv_.notify_one();
    }
    if (on_wake_ && !wake_armed_.exchange(true, std::memory_order_acq_rel)) {
        on_wake_();
    }
}

void StreamSink::set_cancelled() noexcept {
    cancelled_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(overflow_mu_);
        overflow_.clear();
        overflow_count_.store(0, std::memory_order_release);
    }
    if (cv_waiters_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(wait_mu_);
        wait_cv_.notify_all();
    } else {
        wait_cv_.notify_all();
    }
}

bool StreamSink::push_tokens(const int32_t* ids, size_t n) {
    if (cancelled_.load(std::memory_order_acquire)) return false;
    size_t off = 0;
    while (off < n) {
        TokenChunk chunk{};
        const size_t take = std::min<size_t>(TokenChunk::kMaxTokens, n - off);
        std::memcpy(chunk.ids, ids + off, take * sizeof(int32_t));
        chunk.count = static_cast<uint8_t>(take);
        chunk.is_done = false;
        if (!push_chunk(chunk)) return false;
        off += take;
    }
    notify();
    return true;
}

void StreamSink::push_done(FinishReason reason, int64_t reused_tokens, double prompt_ms, double decode_ms,
                           const std::string& error_msg) {
    if (cancelled_.load(std::memory_order_acquire)) return;
    if (!error_msg.empty()) {
        std::lock_guard<std::mutex> lk(err_mu_);
        error_msg_ = error_msg;
    }
    TokenChunk chunk{};
    chunk.is_done = true;
    chunk.finish = reason;
    chunk.reused_tokens = reused_tokens;
    chunk.prompt_ms = prompt_ms;
    chunk.decode_ms = decode_ms;
    if (push_chunk(chunk)) {
        notify();
    }
}

bool StreamSink::try_pop(TokenChunk& out) noexcept {
    if (ring_.try_pop(out)) return true;
    if (overflow_count_.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> lk(overflow_mu_);
    if (ring_.try_pop(out)) return true;
    if (overflow_.empty()) {
        overflow_count_.store(0, std::memory_order_release);
        return false;
    }
    out = overflow_.front();
    overflow_.pop_front();
    overflow_count_.store(overflow_.size(), std::memory_order_release);
    return true;
}

bool StreamSink::wait_pop(TokenChunk& out, int timeout_ms) {
    if (try_pop(out)) return true;
    cv_waiters_.fetch_add(1, std::memory_order_acq_rel);
    struct WaiterGuard {
        std::atomic<uint32_t>& w;
        ~WaiterGuard() { w.fetch_sub(1, std::memory_order_acq_rel); }
    } guard{cv_waiters_};
    std::unique_lock<std::mutex> lk(wait_mu_);
    if (try_pop(out)) return true;
    wait_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
        return !empty() || cancelled_.load(std::memory_order_acquire);
    });
    return try_pop(out);
}

// ---- InProcessRingBridge ----

InProcessRingBridge::InProcessRingBridge(RuntimeInfo info, EngineHooks hooks)
    : info_(std::move(info)), hooks_(std::move(hooks)),
      slots_(static_cast<size_t>(std::max(1, info_.batch_slots))) {}

uint64_t InProcessRingBridge::hold_prompt(std::shared_ptr<const HeldPrompt> prompt) {
    if (!prompt) return 0;
    // Ensure 64-token block hashes are computed once (zero copy if caller pre-built them).
    if (prompt->block_hashes.empty() && prompt->ids.size() >= 128) {
        auto mutable_p = std::make_shared<HeldPrompt>(*prompt);
        build_block_hashes_64(mutable_p->ids.data(), mutable_p->ids.size(), mutable_p->block_hashes);
        prompt = std::move(mutable_p);
    }
    std::lock_guard<std::mutex> lk(prompts_mu_);
    const uint64_t h = next_handle_++;
    const size_t cap = 64 + 4 * slots_.size();
    while (prompts_.size() >= cap) {
        // Evict oldest handle
        auto oldest = prompts_.begin();
        for (auto it = prompts_.begin(); it != prompts_.end(); ++it) {
            if (it->first < oldest->first) oldest = it;
        }
        prompts_.erase(oldest);
    }
    prompts_[h] = std::move(prompt);
    return h;
}

void InProcessRingBridge::release_prompt(uint64_t handle) {
    std::lock_guard<std::mutex> lk(prompts_mu_);
    prompts_.erase(handle);
}

std::vector<SlotMeet> InProcessRingBridge::pmatch(uint64_t handle) {
    std::shared_ptr<const HeldPrompt> p;
    {
        std::lock_guard<std::mutex> lk(prompts_mu_);
        auto it = prompts_.find(handle);
        if (it == prompts_.end()) return {};
        p = it->second;  // Zero-copy shared_ptr refcount bump!
    }
    if (hooks_.on_pmatch) {
        return hooks_.on_pmatch(*p);
    }
    std::vector<SlotMeet> out(slots_.size());
    std::lock_guard<std::mutex> slk(slots_mu_);
    for (size_t b = 0; b < slots_.size(); ++b) {
        if (slots_[b].busy || !slots_[b].held || slots_[b].held->ids.empty()) continue;
        out[b].held = static_cast<int64_t>(slots_[b].held->ids.size());
        out[b].match = match_slot_locked(slots_[b], *p);
    }
    return out;
}

int64_t InProcessRingBridge::match_slot_locked(const SlotState& sl, const HeldPrompt& p) const {
    if (sl.busy || !sl.held || sl.held->ids.empty() || p.ids.empty()) return 0;
    const auto& h = *sl.held;
    const int64_t n = static_cast<int64_t>(p.ids.size());
    const int64_t hn = static_cast<int64_t>(h.ids.size());
    int64_t shared = 0;
    if (!p.block_hashes.empty() && !h.block_hashes.empty()) {
        shared = shared_start_hashed(p.ids.data(), n, p.block_hashes, h.ids.data(), hn, h.block_hashes);
    } else {
        const int64_t lim = std::min(n, hn);
        shared = lim > 0 ? (std::mismatch(p.ids.data(), p.ids.data() + lim, h.ids.data()).first - p.ids.data()) : 0;
    }
    int64_t cap = (shared > 0) ? std::min(shared, std::max<int64_t>(0, n - 1)) : 0;
    if (cap > 0 && !sl.check_positions.empty()) {
        // Hybrid recurrent Mamba/GDN models can only resume from full-prefix hn (if hn <= cap)
        // or from a saved recurrent state checkpoint <= cap (matches `slot_meets` in prompt_handles.cpp).
        if (hn <= cap) return hn;
        int64_t best_cp = 0;
        for (int64_t cp : sl.check_positions) {
            if (cp <= cap && cp > best_cp) best_cp = cp;
        }
        return best_cp;
    }
    return cap;
}

int InProcessRingBridge::pick_best_slot_locked(const std::vector<SlotMeet>& meets, int64_t prompt_len,
                                               const std::string& session_id) {
    auto held_prefix = [&](size_t b) -> int64_t {
        if (b >= meets.size()) return 0;
        return (meets[b].match > 0 && meets[b].match < prompt_len) ? meets[b].match : 0;
    };
    auto held_len = [&](size_t b) -> int64_t {
        return slots_[b].held ? static_cast<int64_t>(slots_[b].held->ids.size()) : 0;
    };

    auto pick_from = [&](const std::vector<int>& pool) -> int {
        if (pool.empty()) return -1;
        int best = pool[0];
        auto better = [&](int cand, int cur) {
            const int64_t cm = held_prefix(static_cast<size_t>(cand));
            const int64_t bm = held_prefix(static_cast<size_t>(cur));
            if (cm != bm) return cm > bm;
            if (cm > 0) {
                const int64_t c_disc = held_len(static_cast<size_t>(cand)) - cm;
                const int64_t b_disc = held_len(static_cast<size_t>(cur)) - bm;
                if (c_disc != b_disc) return c_disc < b_disc;
                return slots_[static_cast<size_t>(cand)].last_used_seq < slots_[static_cast<size_t>(cur)].last_used_seq;
            }
            const bool c_nonempty = held_len(static_cast<size_t>(cand)) > 0;
            const bool b_nonempty = held_len(static_cast<size_t>(cur)) > 0;
            if (c_nonempty != b_nonempty) return !c_nonempty;
            return slots_[static_cast<size_t>(cand)].last_used_seq < slots_[static_cast<size_t>(cur)].last_used_seq;
        };
        for (size_t i = 1; i < pool.size(); ++i) {
            if (better(pool[i], best)) best = pool[i];
        }
        const int64_t top_m = held_prefix(static_cast<size_t>(best));
        if (top_m > 0 && (held_len(static_cast<size_t>(best)) - top_m) >= 2048) {
            // Prefer an empty slot if available rather than evicting another conversation's deep unique suffix.
            int empty_best = -1;
            for (int b : pool) {
                if (held_len(static_cast<size_t>(b)) == 0) {
                    if (empty_best < 0 || slots_[static_cast<size_t>(b)].last_used_seq <
                                              slots_[static_cast<size_t>(empty_best)].last_used_seq) {
                        empty_best = b;
                    }
                }
            }
            if (empty_best >= 0) return empty_best;
        }
        return best;
    };

    std::vector<int> free_slots, mine, unowned;
    free_slots.reserve(slots_.size());
    for (size_t b = 0; b < slots_.size(); ++b) {
        if (!slots_[b].busy) {
            free_slots.push_back(static_cast<int>(b));
            if (!session_id.empty() && slots_[b].owner_session == session_id) mine.push_back(static_cast<int>(b));
            if (slots_[b].owner_session.empty()) unowned.push_back(static_cast<int>(b));
        }
    }
    if (free_slots.empty()) return -1;
    if (!mine.empty()) {
        int b = pick_from(mine);
        if (held_prefix(static_cast<size_t>(b)) > 0) return b;
    }
    if (!unowned.empty()) return pick_from(unowned);
    return pick_from(!mine.empty() ? mine : free_slots);
}

SubmitResult InProcessRingBridge::submit(const GenRequest& req, std::shared_ptr<StreamSink> sink) {
    std::vector<BatchSubmitItem> one;
    one.push_back({req, std::move(sink)});
    auto res = submit_batch(one);
    return res.empty() ? SubmitResult{false, 0, -1, 0, "empty batch"} : res[0];
}

std::vector<SubmitResult> InProcessRingBridge::submit_batch(const std::vector<BatchSubmitItem>& items) {
    std::vector<SubmitResult> results(items.size());
    std::vector<AdmittedJob> admitted;
    admitted.reserve(items.size());

    // Resolve all HeldPrompt shared_ptrs once (zero-copy!).
    std::vector<std::shared_ptr<const HeldPrompt>> prompts(items.size());
    {
        std::lock_guard<std::mutex> plk(prompts_mu_);
        for (size_t i = 0; i < items.size(); ++i) {
            if (items[i].req.prompt) {
                prompts[i] = items[i].req.prompt;
            } else if (items[i].req.prompt_handle != 0) {
                auto it = prompts_.find(items[i].req.prompt_handle);
                if (it != prompts_.end()) prompts[i] = it->second;
            }
        }
    }

    // Reserve slots atomically under slots_mu_ (wait if all slots are temporarily busy).
    for (size_t i = 0; i < items.size(); ++i) {
        if (!prompts[i] || prompts[i]->ids.empty()) {
            results[i] = {false, 0, -1, 0, "empty or missing held prompt"};
            continue;
        }
        const auto& p = *prompts[i];
        const int64_t n = static_cast<int64_t>(p.ids.size());

        std::unique_lock<std::mutex> lk(slots_mu_);
        if (!stopping_.load(std::memory_order_acquire) &&
            !(items[i].sink && items[i].sink->is_cancelled()) &&
            busy_slots_.load(std::memory_order_acquire) >= static_cast<int>(slots_.size())) {
            lk.unlock();
            flush_hold();
            lk.lock();
        }
        slots_cv_.wait(lk, [&] {
            if (stopping_.load(std::memory_order_acquire)) return true;
            if (items[i].sink && items[i].sink->is_cancelled()) return true;
            for (const auto& s : slots_) if (!s.busy) return true;
            return false;
        });
        if (stopping_.load(std::memory_order_acquire)) {
            results[i] = {false, 0, -1, 0, "server stopping"};
            continue;
        }
        if (items[i].sink && items[i].sink->is_cancelled()) {
            results[i] = {false, 0, -1, 0, "client cancelled"};
            continue;
        }

        // Compute fast O(L/64) hashed PMATCH over idle slots while holding slots_mu_.
        std::vector<SlotMeet> meets(slots_.size());
        for (size_t b = 0; b < slots_.size(); ++b) {
            if (slots_[b].busy || !slots_[b].held || slots_[b].held->ids.empty()) continue;
            meets[b].held = static_cast<int64_t>(slots_[b].held->ids.size());
            meets[b].match = match_slot_locked(slots_[b], p);
        }

        int slot = items[i].req.preferred_slot;
        if (slot < 0 || static_cast<size_t>(slot) >= slots_.size() || slots_[static_cast<size_t>(slot)].busy) {
            slot = pick_best_slot_locked(meets, n, items[i].req.session_id);
        }
        if (slot < 0) {
            results[i] = {false, 0, -1, 0, "no free batch slot"};
            continue;
        }

        const uint64_t rid = next_req_id_++;
        const int64_t reused = meets[static_cast<size_t>(slot)].match;
        auto& sl = slots_[static_cast<size_t>(slot)];
        sl.busy = true;
        const int now_busy = busy_slots_.fetch_add(1, std::memory_order_acq_rel) + 1;
        sl.active_req_id = rid;
        sl.active_sink = items[i].sink;
        if (!items[i].req.session_id.empty()) sl.owner_session = items[i].req.session_id;
        sl.last_used_seq = use_clock_++;
        req_to_slot_[rid] = slot;

        // Only forward more_coming=true when at least 1 other idle slot is available right now
        // so we never hold the engine waiting for a slot when all batch slots are already occupied.
        const bool has_other_idle = now_busy < static_cast<int>(slots_.size());
        const bool job_more = items[i].req.more_coming && has_other_idle;

        results[i] = {true, rid, slot, reused, ""};
        admitted.push_back({rid, slot, prompts[i], items[i].req.max_new, items[i].req.sampling, reused, job_more});
    }

    // Atomic BGEN_MULTI enqueue to engine outside slots_mu_, serialized under admit_mu_ with flush_hold().
    if (!admitted.empty()) {
        std::lock_guard<std::mutex> alk(admit_mu_);
        // Re-verify an idle slot is still free so out-of-order threads never leave hold armed when full.
        if (busy_slots_.load(std::memory_order_acquire) >= static_cast<int>(slots_.size())) {
            admitted.back().more_coming = false;
        }
        const bool last_more = admitted.back().more_coming;
        if (hooks_.on_admit_batch) {
            hooks_.on_admit_batch(admitted);
        }
        hold_armed_.store(last_more, std::memory_order_release);
    }
    return results;
}

void InProcessRingBridge::flush_hold() {
    if (!hold_armed_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> alk(admit_mu_);
    if (!hold_armed_.load(std::memory_order_relaxed)) return;
    hold_armed_.store(false, std::memory_order_release);
    if (hooks_.on_flush_hold) {
        hooks_.on_flush_hold();
    }
}

void InProcessRingBridge::cancel(uint64_t req_id) {
    int slot = -1;
    std::shared_ptr<StreamSink> sink;
    {
        std::lock_guard<std::mutex> lk(slots_mu_);
        auto it = req_to_slot_.find(req_id);
        if (it == req_to_slot_.end()) return;
        slot = it->second;
        sink = slots_[static_cast<size_t>(slot)].active_sink;
    }
    if (sink) sink->set_cancelled();
    if (slot >= 0 && hooks_.on_stop_slot) {
        hooks_.on_stop_slot(slot);
    }
}

void InProcessRingBridge::stop_generation(uint64_t req_id) {
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(slots_mu_);
        auto it = req_to_slot_.find(req_id);
        if (it == req_to_slot_.end()) return;
        slot = it->second;
    }
    // Keep active_sink open (do NOT set_cancelled) so emit_slot_done delivers FinishReason::Stop + [DONE]!
    if (slot >= 0 && hooks_.on_stop_slot) {
        hooks_.on_stop_slot(slot);
    }
}

void InProcessRingBridge::shutdown() {
    stopping_.store(true, std::memory_order_release);
    std::vector<std::shared_ptr<StreamSink>> sinks;
    {
        std::lock_guard<std::mutex> lk(slots_mu_);
        for (auto& sl : slots_) {
            if (sl.active_sink) sinks.push_back(sl.active_sink);
        }
    }
    for (auto& s : sinks) s->set_cancelled();
    slots_cv_.notify_all();
}

void InProcessRingBridge::emit_slot_tokens(int slot, const int32_t* ids, size_t n) {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size() || n == 0) return;
    std::shared_ptr<StreamSink> sink;
    {
        std::lock_guard<std::mutex> lk(slots_mu_);
        sink = slots_[static_cast<size_t>(slot)].active_sink;
    }
    if (sink) sink->push_tokens(ids, n);
}

void InProcessRingBridge::emit_slot_done(int slot, FinishReason reason, int64_t reused, double prompt_ms,
                                         double decode_ms, std::shared_ptr<const HeldPrompt> new_held,
                                         const std::string& error_msg,
                                         std::vector<int64_t> check_positions) {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return;
    if (new_held && new_held->block_hashes.empty() && new_held->ids.size() >= 128) {
        auto mutable_p = std::make_shared<HeldPrompt>(*new_held);
        build_block_hashes_64(mutable_p->ids.data(), mutable_p->ids.size(), mutable_p->block_hashes);
        new_held = std::move(mutable_p);
    }
    std::shared_ptr<StreamSink> sink;
    {
        std::lock_guard<std::mutex> lk(slots_mu_);
        auto& sl = slots_[static_cast<size_t>(slot)];
        sink = std::move(sl.active_sink);
        req_to_slot_.erase(sl.active_req_id);
        sl.active_req_id = 0;
        if (sl.busy) {
            sl.busy = false;
            busy_slots_.fetch_sub(1, std::memory_order_acq_rel);
        }
        sl.last_used_seq = use_clock_++;
        sl.held = std::move(new_held);
        sl.check_positions = std::move(check_positions);
    }
    slots_cv_.notify_all();
    if (sink) sink->push_done(reason, reused, prompt_ms, decode_ms, error_msg);
}

size_t InProcessRingBridge::active_slots_count() const {
    std::lock_guard<std::mutex> lk(slots_mu_);
    size_t n = 0;
    for (const auto& s : slots_) if (s.busy) ++n;
    return n;
}

// ---- MockRuntimeBridge ----

MockRuntimeBridge::MockRuntimeBridge(Options opts)
    : InProcessRingBridge(opts.info),
      opts_(std::move(opts)),
      sim_slots_(static_cast<size_t>(std::max(1, info_.batch_slots))) {
    hooks_.on_admit_batch = [this](const std::vector<AdmittedJob>& batch) {
        {
            std::lock_guard<std::mutex> lk(sim_mu_);
            for (const auto& job : batch) {
                auto& ss = sim_slots_[static_cast<size_t>(job.slot)];
                ss.active = true;
                ss.stop = false;
                ss.req_id = job.req_id;
                ss.prompt = job.prompt;
                ss.reused = job.reused_tokens;
                ss.produced = 0;
                ss.t0 = std::chrono::steady_clock::now();
                if (!opts_.scripts.empty()) {
                    const size_t idx = std::min(script_cursor_, opts_.scripts.size() - 1);
                    if (script_cursor_ + 1 < opts_.scripts.size()) ++script_cursor_;
                    ss.script = opts_.scripts[idx];
                    ss.has_script = true;
                    ss.max_new = (job.max_new > 0) ? job.max_new : static_cast<int64_t>(ss.script.size() + 1);
                } else {
                    ss.has_script = false;
                    ss.script.clear();
                    ss.max_new = (job.max_new > 0)
                                     ? std::min<int64_t>(job.max_new, info_.max_context)
                                     : static_cast<int64_t>(opts_.default_gen_tokens);
                }
                {
                    std::lock_guard<std::mutex> rlk(rec_mu_);
                    if (recorded_.size() < 256) {
                        recorded_.push_back({job.prompt->ids, job.max_new, job.sampling, job.reused_tokens, job.more_coming});
                    }
                }
            }
        }
        sim_cv_.notify_one();
    };

    hooks_.on_stop_slot = [this](int slot) {
        if (slot < 0 || static_cast<size_t>(slot) >= sim_slots_.size()) return;
        std::lock_guard<std::mutex> lk(sim_mu_);
        sim_slots_[static_cast<size_t>(slot)].stop = true;
        sim_cv_.notify_one();
    };

    hooks_.on_flush_hold = [this]() {
        flush_hold_count_.fetch_add(1, std::memory_order_acq_rel);
    };

    sim_thread_ = std::thread([this] { sim_loop(); });
}

MockRuntimeBridge::~MockRuntimeBridge() {
    {
        std::lock_guard<std::mutex> lk(sim_mu_);
        stopping_ = true;
    }
    sim_cv_.notify_all();
    if (sim_thread_.joinable()) sim_thread_.join();
}

void MockRuntimeBridge::set_scripts(std::vector<std::vector<int32_t>> scripts) {
    std::lock_guard<std::mutex> lk(sim_mu_);
    opts_.scripts = std::move(scripts);
    script_cursor_ = 0;
}

void MockRuntimeBridge::prewarm_slots(const std::vector<int32_t>& shared_prefix_ids) {
    auto hp = std::make_shared<HeldPrompt>();
    hp->ids = shared_prefix_ids;
    if (hp->ids.size() >= 128) {
        build_block_hashes_64(hp->ids.data(), hp->ids.size(), hp->block_hashes);
    }
    std::lock_guard<std::mutex> lk(slots_mu_);
    for (auto& sl : slots_) {
        sl.held = hp;
    }
}

std::vector<MockRuntimeBridge::RecordedRequest> MockRuntimeBridge::recorded_requests() const {
    std::lock_guard<std::mutex> lk(rec_mu_);
    return recorded_;
}

void MockRuntimeBridge::clear_recorded() {
    std::lock_guard<std::mutex> lk(rec_mu_);
    recorded_.clear();
}

void MockRuntimeBridge::sim_loop() {
    std::vector<int32_t> win_buf;
    win_buf.reserve(TokenChunk::kMaxTokens);
    for (;;) {
        bool any_active = false;
        {
            std::unique_lock<std::mutex> lk(sim_mu_);
            sim_cv_.wait(lk, [&] {
                if (stopping_) return true;
                for (const auto& s : sim_slots_) if (s.active) return true;
                return false;
            });
            if (stopping_) return;
        }

        if (opts_.window_delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(opts_.window_delay_us));
        }

        // Execute one lock-free batch window across all active slots.
        for (size_t b = 0; b < sim_slots_.size(); ++b) {
            win_buf.clear();
            bool done = false;
            FinishReason fin = FinishReason::Stop;
            int64_t reused = 0;
            double dec_ms = 0.0;
            std::shared_ptr<const HeldPrompt> kept_prompt;

            {
                std::lock_guard<std::mutex> lk(sim_mu_);
                auto& ss = sim_slots_[b];
                if (!ss.active) continue;
                any_active = true;
                if (ss.stop) {
                    done = true;
                    fin = FinishReason::Cancel;
                } else {
                    const size_t w = std::max<size_t>(1, std::min<size_t>(TokenChunk::kMaxTokens, opts_.window_tokens));
                    for (size_t k = 0; k < w && ss.produced < ss.max_new; ++k) {
                        int32_t tok = opts_.default_token_id;
                        bool hit_eos = false;
                        if (ss.has_script) {
                            if (static_cast<size_t>(ss.produced) < ss.script.size()) {
                                tok = ss.script[static_cast<size_t>(ss.produced)];
                                if (opts_.eos_token_id >= 0 && tok == opts_.eos_token_id) {
                                    hit_eos = true;
                                }
                            } else {
                                if (opts_.eos_token_id >= 0) {
                                    tok = opts_.eos_token_id;
                                    hit_eos = true;
                                } else {
                                    done = true;
                                    fin = FinishReason::Stop;
                                    break;
                                }
                            }
                        }
                        win_buf.push_back(tok);
                        ++ss.produced;
                        if (hit_eos) {
                            done = true;
                            fin = FinishReason::Stop;
                            break;
                        }
                    }
                    if (!done && ss.produced >= ss.max_new) {
                        done = true;
                        fin = (ss.has_script && static_cast<size_t>(ss.produced) >= ss.script.size())
                                  ? FinishReason::Stop
                                  : FinishReason::Length;
                    }
                }
                if (done) {
                    reused = ss.reused;
                    dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ss.t0).count();
                    kept_prompt = ss.prompt;
                    ss.active = false;
                }
            }

            if (!win_buf.empty()) {
                emit_slot_tokens(static_cast<int>(b), win_buf.data(), win_buf.size());
            }
            if (done) {
                emit_slot_done(static_cast<int>(b), fin, reused, 0.0, dec_ms, kept_prompt);
            }
        }
        (void)any_active;
    }
}

}  // namespace caldera::http
