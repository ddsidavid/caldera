#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace caldera::http {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string model_name = "Inkling-2-Mini";
    std::string tokenizer_dir;

    // Threading & sizing
    size_t io_threads = 4;             // kqueue/epoll reactor threads
    size_t worker_threads = 0;         // 0 = auto (min(16, hw_concurrency))
    size_t block_cache_mib = 256;      // Sharded prefix-block BPE cache
    size_t max_payload_bytes = size_t(256) << 20;  // 256 MiB max HTTP body
    size_t batch_slots = 64;

    // Optional Python fallback proxy (e.g. "127.0.0.1:8081")
    std::string fallback_host;
    uint16_t fallback_port = 0;

    // Optional UDS binary-framed engine transport
    std::string uds_path;

    // Auth / CORS / feature flags matching Basalt serve/config.py
    std::string api_key;
    std::vector<std::string> cors_origins;
    bool canonical_tools = false;
    bool mcp_guard = false;
    bool grammar_enabled = true;
    bool grammar_engine = true;
    bool gbnf_grammar = false;
    bool more_samplers = false;
    bool fit_max_tokens = false;
    bool answer_room_auto = true;       // Reserve answer space when thinking (`serve/service.py:answer_room="auto"`)
    int64_t reasoning_budget_tokens = 0;  // Default thinking token cap (0 = none unless answer_room_auto applies)
    int thinking_loop_tokens = 256;     // Consecutive repeated token count inside reasoning before auto-closing (0 = off)
    std::string default_reasoning_effort;
};

}  // namespace caldera::http
