#include "caldera_arena/workload.hpp"
#include "caldera_arena/metrics.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>

namespace caldera::arena {

namespace {

std::atomic<uint64_t> g_nonce_counter{1};

std::string fmt_num(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", v);
    // Strip trailing zeros for clean JSON numbers
    std::string s(buf);
    while (s.size() > 1 && s.back() == '0' && s[s.size() - 2] != '.') {
        s.pop_back();
    }
    return s;
}

bool is_completions_endpoint(const std::string& ep) {
    return ep.find("/chat/") == std::string::npos && ep.find("/completions") != std::string::npos;
}

// Find a top-level JSON field key like `"messages"` or `"prompt"` inside a JSON object string.
bool json_obj_has_key(std::string_view obj, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = 0;
    while ((pos = obj.find(needle, pos)) != std::string_view::npos) {
        size_t after = pos + needle.size();
        while (after < obj.size() && (obj[after] == ' ' || obj[after] == '\t' || obj[after] == '\r' || obj[after] == '\n')) {
            ++after;
        }
        if (after < obj.size() && obj[after] == ':') return true;
        pos = after;
    }
    return false;
}

// Extract a simple JSON string value for a given key (best-effort for JSONL convenience records).
bool extract_simple_json_string(std::string_view obj, std::string_view key, std::string& out) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const auto pos = obj.find(needle);
    if (pos == std::string_view::npos) return false;
    size_t i = pos + needle.size();
    while (i < obj.size() && (obj[i] == ' ' || obj[i] == '\t' || obj[i] == '\r' || obj[i] == '\n')) ++i;
    if (i >= obj.size() || obj[i] != ':') return false;
    ++i;
    while (i < obj.size() && (obj[i] == ' ' || obj[i] == '\t' || obj[i] == '\r' || obj[i] == '\n')) ++i;
    if (i >= obj.size() || obj[i] != '"') return false;
    ++i;
    out.clear();
    while (i < obj.size()) {
        const char c = obj[i++];
        if (c == '"') return true;
        if (c == '\\' && i < obj.size()) {
            const char e = obj[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

} // namespace

std::string generate_cold_nonce() {
    uint8_t bytes[16] = {};
    bool got_urandom = false;
    {
        std::ifstream ur("/dev/urandom", std::ios::binary);
        if (ur.good()) {
            ur.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
            got_urandom = (ur.gcount() == static_cast<std::streamsize>(sizeof(bytes)));
        }
    }
    if (!got_urandom) {
        std::random_device rd;
        uint64_t a = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        uint64_t b = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        b ^= g_nonce_counter.fetch_add(1, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < 8; ++i) {
            bytes[i] = static_cast<uint8_t>((a >> (i * 8)) & 0xFF);
            bytes[8 + i] = static_cast<uint8_t>((b >> (i * 8)) & 0xFF);
        }
    } else {
        // Mix monotonic counter into last 2 bytes to guarantee zero collision even under forked PRNG states
        const uint64_t ctr = g_nonce_counter.fetch_add(1, std::memory_order_relaxed);
        bytes[14] ^= static_cast<uint8_t>(ctr & 0xFF);
        bytes[15] ^= static_cast<uint8_t>((ctr >> 8) & 0xFF);
    }

    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.resize(32);
    for (size_t i = 0; i < 16; ++i) {
        hex[2 * i] = kHex[(bytes[i] >> 4) & 0x0F];
        hex[2 * i + 1] = kHex[bytes[i] & 0x0F];
    }
    return hex;
}

std::string generate_synthetic_text(size_t approx_tokens, uint64_t seed) {
    static constexpr const char* kVocab[] = {
        "architecture", "scheduler", "throughput", "latency", "quantization", "prefill", "attention", "dispatch",
        "concurrency", "pipeline", "tokenizer", "prefix", "cache", "shard", "reactor", "socket", "buffer",
        "protocol", "streaming", "checkpoint", "tensor", "matrix", "vector", "kernel", "memory", "bandwidth",
        "coalesce", "eviction", "snapshot", "session", "endpoint", "payload", "schema", "validation", "parser",
        "compiler", "optimizer", "allocator", "alignment", "histogram", "percentile", "telemetry", "diagnostic",
        "distributed", "deterministic", "asynchronous", "lockfree", "zero-copy", "incremental", "canonical",
        "structured", "reasoning", "workspace", "repository", "deployment", "orchestration", "verification",
        "benchmark", "saturation", "bottleneck", "overhead", "serialization", "multiplexing", "backpressure",
        "cancellation", "resilience", "fallback", "proxy", "gateway", "headers", "chunked", "keepalive",
        "handshake", "framing", "checksum", "digest", "bucket", "index", "cursor", "offset", "segment",
        "boundary", "unicode", "encoding", "decoding", "delimiter", "grammar", "constraint", "sampler",
        "temperature", "nucleus", "entropy", "context", "window", "sequence", "position", "embedding",
        "projection", "residual", "normalization", "activation", "routing", "expert", "capacity", "balance",
        "migration", "observer", "metric", "counter", "gauge", "summary", "trace", "span", "manifest",
        "artifact", "bundle", "module", "library", "interface", "adapter", "bridge", "channel", "queue",
        "worker", "thread", "executor", "runtime", "engine", "backend", "frontend", "client", "server",
        "cluster", "replica", "partition", "quorum", "consensus", "journal", "ledger", "transaction",
        "isolation", "durability", "atomicity", "consistency", "recovery", "failover", "heartbeat",
        "timeout", "deadline", "backoff", "jitter", "circuit", "limiter", "quota", "budget", "priority",
        "policy", "filter", "matcher", "predicate", "selector", "router", "handler", "middleware"
    };
    constexpr size_t kVocabSize = sizeof(kVocab) / sizeof(kVocab[0]);

    // Target ~4.2 bytes per token (realistic technical English + code)
    const size_t target_bytes = std::max<size_t>(16, static_cast<size_t>(static_cast<double>(approx_tokens) * 4.2));
    std::string out;
    out.reserve(target_bytes + 256);

    uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    size_t sec = 0;
    while (out.size() < target_bytes) {
        const uint64_t mode = next_u64() % 4;
        if (mode < 3) {
            out += "Section " + std::to_string(seed) + "." + std::to_string(sec++) + ": ";
            for (int w = 0; w < 24 && out.size() < target_bytes; ++w) {
                if (w > 0) out.push_back(' ');
                out += kVocab[next_u64() % kVocabSize];
            }
            out += ".\n";
        } else {
            out += "fn eval_block_" + std::to_string(sec++) + "(uint64_t x) { return (x ^ " +
                   std::to_string(next_u64() & 0xFFFFU) + "u) + " + std::to_string(next_u64() & 0xFFFU) + "u; }\n";
        }
    }
    if (out.size() > target_bytes) {
        out.resize(target_bytes);
    }
    return out;
}

std::string build_mcp_tools_json(size_t num_tools, uint64_t seed, std::string_view cold_nonce) {
    if (num_tools == 0) return {};
    std::string out;
    out.reserve(num_tools * 640 + cold_nonce.size() + 32);
    out.push_back('[');
    for (size_t i = 0; i < num_tools; ++i) {
        if (i > 0) out.push_back(',');
        std::string nonce_tag;
        if (i == 0 && !cold_nonce.empty()) {
            nonce_tag = "[COLD-NONCE:";
            nonce_tag.append(cold_nonce);
            nonce_tag += "] ";
        }
        out += "{\"type\":\"function\",\"function\":{\"name\":\"caldera_mcp_tool_" + std::to_string(i) +
               "\",\"description\":\"" + nonce_tag + "[v" + std::to_string(seed) + "] Execute structured repository diagnostics, "
               "deployment checks, and telemetry aggregation for subsystem #" + std::to_string(i) +
               ".\",\"parameters\":{\"type\":\"object\",\"properties\":{"
               "\"workspace_id\":{\"type\":\"string\",\"description\":\"Workspace UUID or slug\"},"
               "\"path\":{\"type\":\"string\",\"description\":\"Relative POSIX file path\"},"
               "\"limit\":{\"type\":\"integer\",\"description\":\"Max records returned (1..500)\"}"
               "},\"required\":[\"workspace_id\",\"path\"]}}}";
    }
    out.push_back(']');
    return out;
}

std::string build_chat_request_json(
    const PromptPayloadOptions& opts,
    const std::vector<ChatMessage>& messages,
    const std::string& tools_json) {
    std::string out;
    out.reserve(512 + tools_json.size());
    out += "{\"model\":" + json_quote(opts.model);
    out += ",\"stream\":true";
    if (opts.include_stream_usage) {
        out += ",\"stream_options\":{\"include_usage\":true}";
    }
    out += ",\"max_tokens\":" + std::to_string(opts.max_tokens);
    out += ",\"temperature\":" + fmt_num(opts.temperature);
    out += ",\"top_p\":" + fmt_num(opts.top_p);
    if (!tools_json.empty()) {
        out += ",\"tools\":" + tools_json;
    }
    out += ",\"messages\":[";
    for (size_t i = 0; i < messages.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += "{\"role\":" + json_quote(messages[i].role) + ",\"content\":" + json_quote(messages[i].content) + "}";
    }
    out += "]}";
    return out;
}

std::string build_completion_request_json(
    const PromptPayloadOptions& opts,
    const std::string& prompt_text) {
    std::string out;
    out.reserve(prompt_text.size() + 256);
    out += "{\"model\":" + json_quote(opts.model);
    out += ",\"stream\":true";
    if (opts.include_stream_usage) {
        out += ",\"stream_options\":{\"include_usage\":true}";
    }
    out += ",\"max_tokens\":" + std::to_string(opts.max_tokens);
    out += ",\"temperature\":" + fmt_num(opts.temperature);
    out += ",\"top_p\":" + fmt_num(opts.top_p);
    out += ",\"prompt\":" + json_quote(prompt_text);
    out += "}";
    return out;
}

std::vector<LoadedPromptItem> load_prompts_jsonl(const std::string& path) {
    std::vector<LoadedPromptItem> items;
    std::ifstream f(path);
    if (!f) return items;
    std::string line;
    while (std::getline(f, line)) {
        // Trim whitespace
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        if (start >= line.size()) continue;
        std::string trimmed = line.substr(start);

        LoadedPromptItem item{};
        item.raw_line = std::move(trimmed);
        item.is_json_object = (item.raw_line.front() == '{' && item.raw_line.back() == '}');
        if (item.is_json_object) {
            item.has_messages = json_obj_has_key(item.raw_line, "messages");
            item.has_prompt = json_obj_has_key(item.raw_line, "prompt");
        }
        items.push_back(std::move(item));
    }
    return items;
}

std::string materialize_jsonl_request(
    const LoadedPromptItem& item,
    const PromptPayloadOptions& opts,
    bool inject_cold_nonce) {
    const std::string nonce_prefix = inject_cold_nonce
        ? ("[COLD-NONCE:" + generate_cold_nonce() + "]\n")
        : std::string{};

    const bool use_completions = is_completions_endpoint(opts.endpoint);

    if (item.is_json_object && item.has_messages && !use_completions) {
        // Splice overrides into the user's JSON object while preserving tools/messages verbatim;
        // if cold nonce requested, prepend a fresh system message inside `"messages":[`.
        std::string body = item.raw_line;
        if (inject_cold_nonce) {
            const auto mpos = body.find("\"messages\"");
            const auto brk = (mpos != std::string::npos) ? body.find('[', mpos) : std::string::npos;
            if (brk != std::string::npos) {
                const std::string sys_msg = "{\"role\":\"system\",\"content\":" + json_quote(nonce_prefix) + "},";
                body.insert(brk + 1, sys_msg);
            }
        }
        // Append standard fields before closing '}' if not already set (or override via trailing keys?
        // In JSON, avoid duplicate keys by checking existence).
        std::string suffix;
        if (!json_obj_has_key(body, "model")) {
            suffix += ",\"model\":" + json_quote(opts.model);
        }
        if (!json_obj_has_key(body, "stream")) {
            suffix += ",\"stream\":true";
        }
        if (opts.include_stream_usage && !json_obj_has_key(body, "stream_options")) {
            suffix += ",\"stream_options\":{\"include_usage\":true}";
        }
        if (!json_obj_has_key(body, "max_tokens")) {
            suffix += ",\"max_tokens\":" + std::to_string(opts.max_tokens);
        }
        if (!json_obj_has_key(body, "temperature")) {
            suffix += ",\"temperature\":" + fmt_num(opts.temperature);
        }
        if (!json_obj_has_key(body, "top_p")) {
            suffix += ",\"top_p\":" + fmt_num(opts.top_p);
        }
        if (!suffix.empty() && !body.empty() && body.back() == '}') {
            body.insert(body.size() - 1, suffix);
        }
        return body;
    }

    std::string prompt_text;
    if (item.is_json_object && item.has_prompt) {
        if (!extract_simple_json_string(item.raw_line, "prompt", prompt_text)) {
            prompt_text = item.raw_line;
        }
    } else {
        prompt_text = item.raw_line;
    }

    if (use_completions) {
        return build_completion_request_json(opts, nonce_prefix + prompt_text);
    }
    std::vector<ChatMessage> msgs;
    if (inject_cold_nonce) {
        msgs.push_back(ChatMessage{"system", nonce_prefix});
    }
    msgs.push_back(ChatMessage{"user", prompt_text});
    return build_chat_request_json(opts, msgs);
}

} // namespace caldera::arena
