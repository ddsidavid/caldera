#include "caldera_arena/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace caldera::arena {

namespace {

double linear_percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    const double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

std::string fmt_f(double v, int prec = 3) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return std::string(buf);
}

void append_latency_json(std::string& out, const LatencyStats& s, const std::string& indent) {
    out += "{\n";
    out += indent + "  \"count\": " + std::to_string(s.count) + ",\n";
    out += indent + "  \"min_ms\": " + fmt_f(s.min_ms) + ",\n";
    out += indent + "  \"p50_ms\": " + fmt_f(s.p50_ms) + ",\n";
    out += indent + "  \"p90_ms\": " + fmt_f(s.p90_ms) + ",\n";
    out += indent + "  \"p95_ms\": " + fmt_f(s.p95_ms) + ",\n";
    out += indent + "  \"p99_ms\": " + fmt_f(s.p99_ms) + ",\n";
    out += indent + "  \"max_ms\": " + fmt_f(s.max_ms) + ",\n";
    out += indent + "  \"mean_ms\": " + fmt_f(s.mean_ms) + "\n";
    out += indent + "}";
}

} // namespace

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

LatencyStats compute_latency_stats(std::vector<double> samples) {
    LatencyStats s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    s.count = samples.size();
    s.min_ms = samples.front();
    s.max_ms = samples.back();
    s.p50_ms = linear_percentile(samples, 50.0);
    s.p90_ms = linear_percentile(samples, 90.0);
    s.p95_ms = linear_percentile(samples, 95.0);
    s.p99_ms = linear_percentile(samples, 99.0);
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean_ms = sum / static_cast<double>(samples.size());
    return s;
}

ThroughputStats compute_throughput_stats(std::vector<double> samples) {
    ThroughputStats s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    s.count = samples.size();
    s.min_val = samples.front();
    s.max_val = samples.back();
    s.p10_val = linear_percentile(samples, 10.0);
    s.p50_val = linear_percentile(samples, 50.0);
    s.p95_val = linear_percentile(samples, 95.0);
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean_val = sum / static_cast<double>(samples.size());
    return s;
}

ArenaReport aggregate_report(
    const ArenaReport& meta,
    const std::vector<RequestResult>& results,
    double wall_time_s,
    bool is_cold_mode) {
    ArenaReport r = meta;
    r.wall_time_s = wall_time_s > 0.0 ? wall_time_s : 0.0;

    std::vector<double> ttft_samples;
    std::vector<double> itl_samples;
    std::vector<double> req_lat_samples;
    std::vector<double> per_user_tps_samples;

    // Track foreground vs background requests
    std::vector<const RequestResult*> fg_ok;
    std::vector<const RequestResult*> bg_all;

    for (const auto& rr : results) {
        if (rr.role == RequestRole::Warmup) continue;
        ++r.total_requests;
        if (rr.role == RequestRole::BackgroundCold) {
            bg_all.push_back(&rr);
        }
        if (!rr.ok) {
            ++r.error_requests;
            const std::string fr = rr.finish_reason.empty() ? "error" : rr.finish_reason;
            r.finish_reasons[fr]++;
            continue;
        }
        ++r.ok_requests;
        const std::string fr = rr.finish_reason.empty() ? "unknown" : rr.finish_reason;
        r.finish_reasons[fr]++;

        r.total_prompt_tokens += rr.reported_prompt_tokens;
        r.total_completion_tokens += rr.effective_completion_tokens;
        r.total_sse_delta_chunks += rr.sse_delta_chunks;
        r.total_utf8_bytes += rr.utf8_bytes;

        if ((is_cold_mode || rr.role == RequestRole::BackgroundCold) && rr.reported_cached_tokens > 0) {
            ++r.cold_cache_violations;
        }

        if (rr.role == RequestRole::Foreground) {
            fg_ok.push_back(&rr);
            if (rr.sse_delta_chunks > 0) {
                ttft_samples.push_back(rr.ttft_ms);
            }
            req_lat_samples.push_back(rr.total_latency_ms);
            for (const auto& d : rr.deltas) {
                itl_samples.push_back(d.itl_ms);
            }
            if (rr.decode_duration_ms >= 1.0 && rr.effective_completion_tokens >= 2) {
                const size_t first_toks = (rr.sse_delta_chunks > 0 && rr.first_recv_chunks > 0)
                    ? std::max<size_t>(1, std::min<size_t>(
                        rr.effective_completion_tokens - 1,
                        (rr.effective_completion_tokens * rr.first_recv_chunks + rr.sse_delta_chunks / 2) / rr.sse_delta_chunks))
                    : 1;
                const size_t decode_toks = rr.effective_completion_tokens - first_toks;
                if (decode_toks >= 1) {
                    const double tps = static_cast<double>(decode_toks) /
                                       (rr.decode_duration_ms / 1000.0);
                    per_user_tps_samples.push_back(tps);
                }
            } else if (rr.effective_completion_tokens >= 1 && rr.total_latency_ms > 0.0) {
                // Single-flush / sub-1ms decode fallback: report honest E2E tok/s
                const double tps = static_cast<double>(rr.effective_completion_tokens) /
                                   (rr.total_latency_ms / 1000.0);
                per_user_tps_samples.push_back(tps);
            }
        }
    }

    r.ttft = compute_latency_stats(std::move(ttft_samples));
    r.itl = compute_latency_stats(std::move(itl_samples));
    r.request_latency = compute_latency_stats(std::move(req_lat_samples));
    r.per_user_tok_s = compute_throughput_stats(std::move(per_user_tps_samples));

    if (r.wall_time_s > 0.0) {
        r.e2e_agg_tok_s = static_cast<double>(r.total_completion_tokens) / r.wall_time_s;
        r.utf8_kb_s = (static_cast<double>(r.total_utf8_bytes) / 1024.0) / r.wall_time_s;
    }

    // Compute steady-state aggregate decode tok/s across the active overlap window (Rule #9)
    if (!fg_ok.empty()) {
        double max_first = 0.0;
        double min_end = std::numeric_limits<double>::max();
        size_t overlap_candidates = 0;
        for (const auto* rr : fg_ok) {
            if (rr->sse_delta_chunks >= 2 && rr->t_end_ms > rr->t_first_token_ms) {
                max_first = std::max(max_first, rr->t_first_token_ms);
                min_end = std::min(min_end, rr->t_end_ms);
                ++overlap_candidates;
            }
        }
        if (overlap_candidates >= 1 && min_end > max_first + 20.0) {
            const double span = min_end - max_first;
            // Use middle 50% of simultaneous decode overlap window when span >= 100ms, else full overlap
            const double win_lo = (span >= 100.0) ? (max_first + 0.25 * span) : max_first;
            const double win_hi = (span >= 100.0) ? (max_first + 0.75 * span) : min_end;
            double weighted_tokens = 0.0;
            for (const auto* rr : fg_ok) {
                const double scale = (rr->sse_delta_chunks > 0)
                    ? (static_cast<double>(rr->effective_completion_tokens) / static_cast<double>(rr->sse_delta_chunks))
                    : 1.0;
                for (const auto& d : rr->deltas) {
                    if (d.t_curr_ms >= win_lo && d.t_curr_ms <= win_hi) {
                        weighted_tokens += scale * static_cast<double>(std::max<size_t>(1, d.delta_chunks));
                    }
                }
            }
            if (weighted_tokens > 0.0 && win_hi > win_lo) {
                r.steady_agg_tok_s = weighted_tokens / ((win_hi - win_lo) / 1000.0);
            }
        }
        if (r.steady_agg_tok_s <= 0.0) {
            // Multi-wave / multi-turn / sequential fallback: compute the union of active decode
            // intervals [t_first_token_ms, t_end_ms] so concurrent waves divide by wall-clock active
            // decode time instead of summing per-user durations (which under-reports by N x).
            std::vector<std::pair<double, double>> intervals;
            intervals.reserve(fg_ok.size());
            double sum_dec_toks = 0.0;
            double sum_all_toks = 0.0;
            double min_start = std::numeric_limits<double>::max();
            double max_end = 0.0;
            for (const auto* rr : fg_ok) {
                sum_all_toks += static_cast<double>(rr->effective_completion_tokens);
                min_start = std::min(min_start, rr->t_submit_ms);
                max_end = std::max(max_end, rr->t_end_ms);
                if (rr->decode_duration_ms >= 1.0 && rr->t_end_ms > rr->t_first_token_ms) {
                    const double t1 = rr->t_first_token_ms + rr->decode_duration_ms;
                    intervals.emplace_back(rr->t_first_token_ms, std::max(t1, rr->t_end_ms));
                    const size_t first_toks = (rr->sse_delta_chunks > 0 && rr->first_recv_chunks > 0)
                        ? std::max<size_t>(1, std::min<size_t>(
                            rr->effective_completion_tokens,
                            (rr->effective_completion_tokens * rr->first_recv_chunks + rr->sse_delta_chunks / 2) / rr->sse_delta_chunks))
                        : 1;
                    if (rr->effective_completion_tokens > first_toks) {
                        sum_dec_toks += static_cast<double>(rr->effective_completion_tokens - first_toks);
                    }
                }
            }
            double union_ms = 0.0;
            if (!intervals.empty()) {
                std::sort(intervals.begin(), intervals.end());
                double cur_lo = intervals[0].first;
                double cur_hi = intervals[0].second;
                for (size_t i = 1; i < intervals.size(); ++i) {
                    if (intervals[i].first <= cur_hi) {
                        cur_hi = std::max(cur_hi, intervals[i].second);
                    } else {
                        union_ms += (cur_hi - cur_lo);
                        cur_lo = intervals[i].first;
                        cur_hi = intervals[i].second;
                    }
                }
                union_ms += (cur_hi - cur_lo);
            }
            if (union_ms >= 1.0 && sum_dec_toks > 0.0) {
                r.steady_agg_tok_s = sum_dec_toks / (union_ms / 1000.0);
            } else if (max_end > min_start + 1.0 && sum_all_toks > 0.0) {
                r.steady_agg_tok_s = sum_all_toks / ((max_end - min_start) / 1000.0);
            } else {
                r.steady_agg_tok_s = r.e2e_agg_tok_s;
            }
        }
    }

    // Mixed-Load QoS breakdown (BEFORE / DURING / AFTER background cold burst)
    if (!bg_all.empty()) {
        r.mixed_qos.enabled = true;
        r.mixed_qos.bg_requests = bg_all.size();
        double bg_start = std::numeric_limits<double>::max();
        double bg_first = 0.0;
        double bg_end = 0.0;
        double sum_bg_ttft = 0.0;
        double sum_bg_total = 0.0;
        for (const auto* b : bg_all) {
            bg_start = std::min(bg_start, b->t_submit_ms);
            bg_end = std::max(bg_end, b->t_end_ms);
            if (b->ok) {
                ++r.mixed_qos.bg_ok;
                bg_first = std::max(bg_first, b->t_first_token_ms);
                sum_bg_ttft += b->ttft_ms;
                sum_bg_total += b->total_latency_ms;
            }
        }
        r.mixed_qos.bg_burst_start_ms = (bg_start < std::numeric_limits<double>::max()) ? bg_start : 0.0;
        r.mixed_qos.bg_first_token_ms = bg_first;
        r.mixed_qos.bg_burst_end_ms = bg_end;
        if (r.mixed_qos.bg_ok > 0) {
            r.mixed_qos.bg_ttft_ms = sum_bg_ttft / static_cast<double>(r.mixed_qos.bg_ok);
            r.mixed_qos.bg_total_ms = sum_bg_total / static_cast<double>(r.mixed_qos.bg_ok);
        }

        // Partition foreground ITL intervals strictly around [bg_burst_start_ms, bg_burst_end_ms]
        std::vector<double> before_itl;
        std::vector<double> during_itl;
        std::vector<double> after_itl;

        const size_t num_buckets = std::max<size_t>(1, static_cast<size_t>(std::ceil(r.wall_time_s)));
        r.mixed_qos.fg_events_per_sec_buckets.assign(num_buckets, 0);

        for (const auto* rr : fg_ok) {
            if (rr->sse_delta_chunks > 0) {
                const size_t b0 = static_cast<size_t>(std::max(0.0, std::floor(rr->t_first_token_ms / 1000.0)));
                if (b0 < r.mixed_qos.fg_events_per_sec_buckets.size()) {
                    r.mixed_qos.fg_events_per_sec_buckets[b0]++;
                }
            }
            for (const auto& d : rr->deltas) {
                const size_t b = static_cast<size_t>(std::max(0.0, std::floor(d.t_curr_ms / 1000.0)));
                if (b < r.mixed_qos.fg_events_per_sec_buckets.size()) {
                    r.mixed_qos.fg_events_per_sec_buckets[b]++;
                }
                if (d.t_curr_ms < r.mixed_qos.bg_burst_start_ms) {
                    before_itl.push_back(d.itl_ms);
                } else if (d.t_prev_ms > r.mixed_qos.bg_burst_end_ms) {
                    after_itl.push_back(d.itl_ms);
                } else {
                    during_itl.push_back(d.itl_ms);
                }
            }
        }

        r.mixed_qos.fg_itl_before = compute_latency_stats(std::move(before_itl));
        r.mixed_qos.fg_itl_during = compute_latency_stats(std::move(during_itl));
        r.mixed_qos.fg_itl_after = compute_latency_stats(std::move(after_itl));

        const size_t b_lo = static_cast<size_t>(std::max(0.0, std::floor(r.mixed_qos.bg_burst_start_ms / 1000.0)));
        const size_t b_hi = std::min(r.mixed_qos.fg_events_per_sec_buckets.size() - 1,
                                     static_cast<size_t>(std::max(0.0, std::floor(r.mixed_qos.bg_burst_end_ms / 1000.0))));
        size_t min_ev = std::numeric_limits<size_t>::max();
        for (size_t i = b_lo; i <= b_hi; ++i) {
            min_ev = std::min(min_ev, r.mixed_qos.fg_events_per_sec_buckets[i]);
        }
        r.mixed_qos.min_events_per_sec_during_bg = (min_ev == std::numeric_limits<size_t>::max()) ? 0 : min_ev;
    }

    return r;
}

std::string report_to_json(const ArenaReport& r) {
    std::string out;
    out.reserve(2048);
    out += "{\n";
    out += "  \"label\": " + json_quote(r.label) + ",\n";
    out += "  \"url\": " + json_quote(r.url) + ",\n";
    out += "  \"endpoint\": " + json_quote(r.endpoint) + ",\n";
    out += "  \"model\": " + json_quote(r.model) + ",\n";
    out += "  \"mode\": " + json_quote(r.mode) + ",\n";
    out += "  \"concurrency\": " + std::to_string(r.concurrency) + ",\n";
    out += "  \"warmup_requests\": " + std::to_string(r.warmup_requests) + ",\n";
    out += "  \"warmup_duration_s\": " + fmt_f(r.warmup_duration_s, 4) + ",\n";
    out += "  \"temperature\": " + fmt_f(r.temperature, 3) + ",\n";
    out += "  \"top_p\": " + fmt_f(r.top_p, 3) + ",\n";
    out += "  \"max_tokens\": " + std::to_string(r.max_tokens) + ",\n";
    out += "  \"wall_time_s\": " + fmt_f(r.wall_time_s, 4) + ",\n";
    out += "  \"total_requests\": " + std::to_string(r.total_requests) + ",\n";
    out += "  \"ok_requests\": " + std::to_string(r.ok_requests) + ",\n";
    out += "  \"error_requests\": " + std::to_string(r.error_requests) + ",\n";
    out += "  \"cold_cache_violations\": " + std::to_string(r.cold_cache_violations) + ",\n";
    out += "  \"total_prompt_tokens\": " + std::to_string(r.total_prompt_tokens) + ",\n";
    out += "  \"total_completion_tokens\": " + std::to_string(r.total_completion_tokens) + ",\n";
    out += "  \"total_sse_delta_chunks\": " + std::to_string(r.total_sse_delta_chunks) + ",\n";
    out += "  \"total_utf8_bytes\": " + std::to_string(r.total_utf8_bytes) + ",\n";
    out += "  \"e2e_agg_tok_s\": " + fmt_f(r.e2e_agg_tok_s, 2) + ",\n";
    out += "  \"steady_agg_tok_s\": " + fmt_f(r.steady_agg_tok_s, 2) + ",\n";
    out += "  \"utf8_kb_s\": " + fmt_f(r.utf8_kb_s, 2) + ",\n";

    out += "  \"ttft\": ";
    append_latency_json(out, r.ttft, "  ");
    out += ",\n";

    out += "  \"itl\": ";
    append_latency_json(out, r.itl, "  ");
    out += ",\n";

    out += "  \"request_latency\": ";
    append_latency_json(out, r.request_latency, "  ");
    out += ",\n";

    out += "  \"per_user_tok_s\": {\n";
    out += "    \"count\": " + std::to_string(r.per_user_tok_s.count) + ",\n";
    out += "    \"min\": " + fmt_f(r.per_user_tok_s.min_val, 2) + ",\n";
    out += "    \"p10\": " + fmt_f(r.per_user_tok_s.p10_val, 2) + ",\n";
    out += "    \"p50\": " + fmt_f(r.per_user_tok_s.p50_val, 2) + ",\n";
    out += "    \"p95\": " + fmt_f(r.per_user_tok_s.p95_val, 2) + ",\n";
    out += "    \"max\": " + fmt_f(r.per_user_tok_s.max_val, 2) + ",\n";
    out += "    \"mean\": " + fmt_f(r.per_user_tok_s.mean_val, 2) + "\n";
    out += "  },\n";

    out += "  \"finish_reasons\": {";
    size_t idx = 0;
    for (const auto& kv : r.finish_reasons) {
        if (idx++ > 0) out += ", ";
        out += json_quote(kv.first) + ": " + std::to_string(kv.second);
    }
    out += "},\n";

    out += "  \"mixed_qos\": {\n";
    out += "    \"enabled\": "; out += (r.mixed_qos.enabled ? "true" : "false"); out += ",\n";
    out += "    \"bg_requests\": " + std::to_string(r.mixed_qos.bg_requests) + ",\n";
    out += "    \"bg_ok\": " + std::to_string(r.mixed_qos.bg_ok) + ",\n";
    out += "    \"bg_burst_start_ms\": " + fmt_f(r.mixed_qos.bg_burst_start_ms, 2) + ",\n";
    out += "    \"bg_first_token_ms\": " + fmt_f(r.mixed_qos.bg_first_token_ms, 2) + ",\n";
    out += "    \"bg_burst_end_ms\": " + fmt_f(r.mixed_qos.bg_burst_end_ms, 2) + ",\n";
    out += "    \"bg_ttft_ms\": " + fmt_f(r.mixed_qos.bg_ttft_ms, 2) + ",\n";
    out += "    \"bg_total_ms\": " + fmt_f(r.mixed_qos.bg_total_ms, 2) + ",\n";
    out += "    \"fg_itl_before\": "; append_latency_json(out, r.mixed_qos.fg_itl_before, "    "); out += ",\n";
    out += "    \"fg_itl_during\": "; append_latency_json(out, r.mixed_qos.fg_itl_during, "    "); out += ",\n";
    out += "    \"fg_itl_after\": "; append_latency_json(out, r.mixed_qos.fg_itl_after, "    "); out += ",\n";
    out += "    \"min_events_per_sec_during_bg\": " + std::to_string(r.mixed_qos.min_events_per_sec_during_bg) + ",\n";
    out += "    \"fg_events_per_sec_buckets\": [";
    for (size_t i = 0; i < r.mixed_qos.fg_events_per_sec_buckets.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(r.mixed_qos.fg_events_per_sec_buckets[i]);
    }
    out += "]\n";
    out += "  }\n";
    out += "}\n";
    return out;
}

std::string report_summary_text(const ArenaReport& r) {
    char buf[1024];
    std::string out;
    std::snprintf(buf, sizeof(buf),
        "=== Caldera Arena Summary [%s] ===\n"
        "Target: %s%s  Model: %s  Mode: %s  N=%zu  T=%.2f\n"
        "Requests: %zu/%zu OK (%zu errors, %zu cold-cache violations)  Wall: %.3fs\n"
        "TTFT (ms):   p50=%.2f  p95=%.2f  p99=%.2f  min=%.2f  max=%.2f  (n=%zu)\n"
        "ITL  (ms):   p50=%.2f  p95=%.2f  p99=%.2f  max=%.2f  mean=%.2f  (n=%zu)\n"
        "Throughput:  steady_agg=%.1f tok/s  e2e_agg=%.1f tok/s  per_user_p50=%.1f tok/s  utf8=%.1f KB/s\n",
        r.label.empty() ? "run" : r.label.c_str(),
        r.url.c_str(), r.endpoint.c_str(), r.model.c_str(), r.mode.c_str(),
        r.concurrency, r.temperature,
        r.ok_requests, r.total_requests, r.error_requests, r.cold_cache_violations, r.wall_time_s,
        r.ttft.p50_ms, r.ttft.p95_ms, r.ttft.p99_ms, r.ttft.min_ms, r.ttft.max_ms, r.ttft.count,
        r.itl.p50_ms, r.itl.p95_ms, r.itl.p99_ms, r.itl.max_ms, r.itl.mean_ms, r.itl.count,
        r.steady_agg_tok_s, r.e2e_agg_tok_s, r.per_user_tok_s.p50_val, r.utf8_kb_s);
    out += buf;

    if (r.mixed_qos.enabled) {
        std::snprintf(buf, sizeof(buf),
            "Mixed-QoS:   bg_ok=%zu/%zu  bg_ttft=%.1fms  bg_window=[%.0f..%.0f]ms  min_fg_ev/s=%zu\n"
            "  FG ITL BEFORE (ms): p50=%.2f  p95=%.2f  p99=%.2f  max=%.2f  (n=%zu)\n"
            "  FG ITL DURING (ms): p50=%.2f  p95=%.2f  p99=%.2f  max=%.2f  (n=%zu)\n"
            "  FG ITL AFTER  (ms): p50=%.2f  p95=%.2f  p99=%.2f  max=%.2f  (n=%zu)\n",
            r.mixed_qos.bg_ok, r.mixed_qos.bg_requests, r.mixed_qos.bg_ttft_ms,
            r.mixed_qos.bg_burst_start_ms, r.mixed_qos.bg_burst_end_ms,
            r.mixed_qos.min_events_per_sec_during_bg,
            r.mixed_qos.fg_itl_before.p50_ms, r.mixed_qos.fg_itl_before.p95_ms,
            r.mixed_qos.fg_itl_before.p99_ms, r.mixed_qos.fg_itl_before.max_ms, r.mixed_qos.fg_itl_before.count,
            r.mixed_qos.fg_itl_during.p50_ms, r.mixed_qos.fg_itl_during.p95_ms,
            r.mixed_qos.fg_itl_during.p99_ms, r.mixed_qos.fg_itl_during.max_ms, r.mixed_qos.fg_itl_during.count,
            r.mixed_qos.fg_itl_after.p50_ms, r.mixed_qos.fg_itl_after.p95_ms,
            r.mixed_qos.fg_itl_after.p99_ms, r.mixed_qos.fg_itl_after.max_ms, r.mixed_qos.fg_itl_after.count);
        out += buf;
    }
    return out;
}

} // namespace caldera::arena
