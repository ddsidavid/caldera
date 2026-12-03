#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace caldera::router {

/// Fast 64-bit FNV-1a + SplitMix64 finalizer (matches Caldera BlockHash64 avalanche properties).
uint64_t fnv1a_update(uint64_t h, std::string_view data) noexcept;
uint64_t splitmix64(uint64_t x) noexcept;
uint64_t hash64(std::string_view data) noexcept;

enum class KeySource {
    SessionHeader,
    SessionField,
    PrefixBlock0,
    FallbackBody,
};

const char* key_source_name(KeySource s) noexcept;

struct KeyExtractOptions {
    /// Sort tools by name and recursively canonicalize JSON Schema keys (Caldera --canonical-tools).
    bool canonical_tools = false;
    /// Byte window for first user message / completions prompt prefix when establishing Block-0 key.
    size_t prefix_window_bytes = 1024;
};

struct RoutingKeyResult {
    uint64_t key = 0;
    KeySource source = KeySource::FallbackBody;
    std::string session_id;
    size_t tools_count = 0;
    bool has_system = false;
    bool used_user_prefix = false;
    bool canonicalized_tools = false;
};

/// Canonicalize a JSON tools array string using Caldera's exact schema key priority ordering.
/// Returns empty string on parse failure.
std::string canonicalize_tools_json(std::string_view tools_json);

/// Extract deterministic 64-bit routing key directly from HTTP request headers + OpenAI JSON body.
/// Priority:
///   1. Explicit `X-Caldera-Session-Id` header
///   2. Explicit JSON `session_id` (or `metadata.session_id`)
///   3. Block-0 prefix hash: canonicalized/raw `tools` + `system`/`developer` messages +
///      first prefix window of user message (or `/v1/completions` `prompt`)
///   4. Fallback hash of raw request body
RoutingKeyResult extract_routing_key(
    std::string_view request_body,
    std::string_view session_header,
    const KeyExtractOptions& opts = {});

/// Escape a string for safe JSON output.
std::string json_escape(std::string_view s);

} // namespace caldera::router
