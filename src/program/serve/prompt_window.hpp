// src/program/serve/prompt_window.hpp - scheduling batch windows between synchronized prompt chunks,
// Wave 4A interactive-slo adaptive prefill quantum, and SplitFuse piggyback chunk budgeting.
#pragma once

#include "basalt/program/options.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

namespace basalt::program::serve {

constexpr int kInteractiveSloMinQuantum = 256;
constexpr int kInteractiveSloMaxQuantum = 512;
constexpr int kSplitFuseMaxChunk = 128;
constexpr int kSplitFuseHeavyDecMaxChunk = 64;

/// Wave 4A: Opt-in gate enabling piggybacked SplitFuse prefill chunks inside active decode batches (default OFF).
inline bool splitfuse_enabled() {
    const char* s = std::getenv("BASALT_PATHB_SPLITFUSE");
    return s && std::strcmp(s, "1") == 0;
}

/// Wave 4A: Adaptive prefill chunk quantum Q(L, N_dec) in [256, 512] under `--qos-mode interactive-slo`
/// (protects foreground unbuffered ITL p99 <= 35 ms under hostile 128K cold bursts).
/// Under `--qos-mode throughput` (default), returns `default_quantum` unchanged.
inline int adaptive_prefill_quantum(int64_t ctx_len, int active_dec_slots, bool interactive_slo,
                                    int default_quantum = 4096) {
    if (!interactive_slo) return default_quantum;
    int q = kInteractiveSloMaxQuantum;
    if (ctx_len >= 65536 || active_dec_slots >= 16) {
        q = 256;
    } else if (ctx_len >= 32768 || active_dec_slots >= 8) {
        q = 320;
    } else if (ctx_len >= 16384 || active_dec_slots >= 4) {
        q = 384;
    } else if (ctx_len >= 8192 || active_dec_slots >= 2) {
        q = 448;
    }
    return std::clamp(q, kInteractiveSloMinQuantum, kInteractiveSloMaxQuantum);
}

/// Wave 4A: Compute piggybacked SplitFuse prefill chunk size (0 when ineligible).
/// Clamps to <= 128 tokens (or <= 64 when n_dec >= 32) and guarantees dec_rows + piggy <= cap.
inline int splitfuse_piggy_chunk(int pending_tokens, int dec_rows, int n_dec, int cap) {
    if (pending_tokens <= 0 || n_dec <= 0 || cap <= 0) return 0;
    const int headroom = cap - dec_rows;
    if (headroom <= 0) return 0;
    const int max_piggy = (n_dec >= 32) ? kSplitFuseHeavyDecMaxChunk : kSplitFuseMaxChunk;
    return std::min({pending_tokens, max_piggy, headroom});
}

/// Apply leading stops for active slots. Any other command keeps its place before the next window.
template <class Slot>
bool prompt_window_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    while (!lines.empty()) {
        const std::string& cmd = lines.front();
        if (cmd.rfind("BSTOP ", 0) != 0) return false;
        const int b = std::atoi(cmd.c_str() + 6);
        if (b < 0 || b >= (int) slots.size() || !slots[(size_t) b].active) return false;
        slots[(size_t) b].stop = true;
        lines.pop_front();
    }
    return true;
}

/// Between two prompt chunks, run at least one ready window. Under throughput mode, start another while less than half
/// the chunk time has elapsed; under interactive-slo mode, grant foreground decode up to the full chunk time budget.
template <class Clock, class Ready, class Next>
bool prompt_decode_windows(std::chrono::time_point<Clock> chunk_start, Ready ready, Next next) {
    const auto start = Clock::now();
    const auto elapsed = start - chunk_start;
    const auto budget = basalt::program::interactive_slo_enabled() ? elapsed : (elapsed / 2);
    do {
        if (!ready()) break;
        if (!next()) return false;
    } while (Clock::now() - start < budget);
    return true;
}

}  // namespace basalt::program::serve
