#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace caldera::arena {

struct LatencyStats {
    size_t count = 0;
    double min_ms = 0.0;
    double p50_ms = 0.0;
    double p90_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    double mean_ms = 0.0;
};

struct ThroughputStats {
    size_t count = 0;
    double min_val = 0.0;
    double p10_val = 0.0;
    double p50_val = 0.0;
    double p95_val = 0.0;
    double max_val = 0.0;
    double mean_val = 0.0;
};

struct DeltaSample {
    double t_prev_ms = 0.0; // Relative to benchmark start
    double t_curr_ms = 0.0; // Relative to benchmark start
    double itl_ms = 0.0;    // t_curr_ms - t_prev_ms
    size_t utf8_bytes = 0;
    size_t delta_chunks = 1; // Number of SSE delta frames coalesced in this recv() flush
};

enum class RequestRole {
    Foreground,
    BackgroundCold,
    Warmup,
};

struct RequestResult {
    size_t req_id = 0;
    size_t turn_idx = 0;
    RequestRole role = RequestRole::Foreground;
    int http_status = 0;
    bool ok = false;
    std::string error_msg;

    // Monotonic client-clock timings (relative to benchmark start, ms)
    double t_submit_ms = 0.0;
    double t_first_token_ms = 0.0;
    double t_end_ms = 0.0;

    // Strict client-clock TTFT (ms from socket write() byte-0 to first non-empty SSE delta)
    double ttft_ms = 0.0;
    double decode_duration_ms = 0.0;
    double total_latency_ms = 0.0;

    // Unbuffered per-token / per-delta inter-token latencies
    std::vector<DeltaSample> deltas;

    // Token / byte counts
    size_t sse_delta_chunks = 0;
    size_t first_recv_chunks = 0; // Number of SSE delta frames delivered in the first recv() flush
    size_t reported_prompt_tokens = 0;
    size_t reported_completion_tokens = 0;
    size_t reported_cached_tokens = 0;
    size_t effective_completion_tokens = 0; // reported_completion_tokens > 0 ? reported : sse_delta_chunks
    size_t utf8_bytes = 0;

    std::string finish_reason;
    std::string response_text; // Populated when capture_responses or multi-turn is active
};

struct MixedQoSReport {
    bool enabled = false;
    size_t bg_requests = 0;
    size_t bg_ok = 0;
    double bg_burst_start_ms = 0.0;
    double bg_first_token_ms = 0.0;
    double bg_burst_end_ms = 0.0;
    double bg_ttft_ms = 0.0;
    double bg_total_ms = 0.0;

    LatencyStats fg_itl_before{};
    LatencyStats fg_itl_during{};
    LatencyStats fg_itl_after{};

    std::vector<size_t> fg_events_per_sec_buckets;
    size_t min_events_per_sec_during_bg = 0;
};

struct ArenaReport {
    std::string label;
    std::string url;
    std::string endpoint;
    std::string model;
    std::string mode;
    size_t concurrency = 1;
    size_t warmup_requests = 0;
    double warmup_duration_s = 0.0;
    double temperature = 0.0;
    double top_p = 0.95;
    size_t max_tokens = 128;

    double wall_time_s = 0.0;
    size_t total_requests = 0;
    size_t ok_requests = 0;
    size_t error_requests = 0;
    size_t cold_cache_violations = 0;

    size_t total_prompt_tokens = 0;
    size_t total_completion_tokens = 0;
    size_t total_sse_delta_chunks = 0;
    size_t total_utf8_bytes = 0;

    LatencyStats ttft{};
    LatencyStats itl{};
    LatencyStats request_latency{};
    ThroughputStats per_user_tok_s{};

    double e2e_agg_tok_s = 0.0;
    double steady_agg_tok_s = 0.0;
    double utf8_kb_s = 0.0;

    std::map<std::string, size_t> finish_reasons;
    MixedQoSReport mixed_qos{};
};

LatencyStats compute_latency_stats(std::vector<double> samples);
ThroughputStats compute_throughput_stats(std::vector<double> samples);

/// Compute full aggregate ArenaReport from collected RequestResults.
ArenaReport aggregate_report(
    const ArenaReport& meta,
    const std::vector<RequestResult>& results,
    double wall_time_s,
    bool is_cold_mode);

/// Render ArenaReport as clean, valid pretty-printed JSON.
std::string report_to_json(const ArenaReport& r);

/// Render concise human-readable summary table to string.
std::string report_summary_text(const ArenaReport& r);

/// Escape string for JSON output (including quotes).
std::string json_quote(std::string_view s);

} // namespace caldera::arena
