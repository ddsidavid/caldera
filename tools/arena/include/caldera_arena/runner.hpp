#pragma once

#include "caldera_arena/metrics.hpp"
#include "caldera_arena/sse_client.hpp"
#include "caldera_arena/workload.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace caldera::arena {

enum class RunMode {
    Cold,
    Warm,
    MultiTurn,
    MixedQoS,
};

std::string run_mode_name(RunMode m);

struct ArenaConfig {
    std::string label = "arena";
    std::string url = "http://127.0.0.1:8080";
    std::string endpoint = "/v1/chat/completions";
    std::string model = "inkling-2-mini";
    std::string api_key;
    std::vector<std::pair<std::string, std::string>> extra_headers;

    RunMode mode = RunMode::Warm;
    size_t concurrency = 1;       // 1..128 concurrent workers
    size_t total_requests = 0;    // 0 = default to concurrency (or concurrency * turns)
    size_t warmup_requests = 0;   // Separate warmup requests excluded from measured metrics
    size_t turns = 1;             // For MultiTurn mode

    // Prompt source: JSONL file OR synthetic generator
    std::string prompts_jsonl_path;
    size_t prompt_tokens = 256;
    size_t shared_prefix_tokens = 0;
    size_t num_tools = 0;
    size_t max_tokens = 128;
    double temperature = 0.0;
    double top_p = 0.95;
    bool include_stream_usage = true;

    // Mixed-Load QoS mode (--bg-cold-prompt + --fg-concurrency)
    std::string bg_cold_prompt_spec; // Path to file, or "synthetic"
    size_t bg_cold_tokens = 48635;
    size_t bg_max_tokens = 16;
    size_t bg_count = 1;
    int bg_delay_ms = 500;           // Delay after foreground starts before injecting cold burst

    int connect_timeout_ms = 10000;
    int read_timeout_ms = 300000;

    std::string output_json_path;
    std::string save_responses_jsonl_path;
};

struct ArenaRunOutput {
    ArenaReport report;
    std::vector<RequestResult> results;
};

/// Execute the full arena benchmark (optional warmup + synchronized concurrent measurement / Mixed-Load QoS).
ArenaRunOutput run_arena_benchmark(const ArenaConfig& cfg);

} // namespace caldera::arena
