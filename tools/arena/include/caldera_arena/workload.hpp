#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace caldera::arena {

/// Generate a cryptographically unique 32-char lowercase hex nonce (128 bits from /dev/urandom
/// with std::random_device + monotonic fallback) so cold prefill tests NEVER silently hit prefix cache.
std::string generate_cold_nonce();

/// Generate high-entropy synthetic technical prose/code payload of roughly `approx_tokens` tokens
/// (~4.2 bytes/token) keyed by `seed`.
std::string generate_synthetic_text(size_t approx_tokens, uint64_t seed);

/// Generate a realistic MCP/OpenAI JSON tools array (`num_tools` tool definitions).
/// If `cold_nonce` is non-empty, embeds `[COLD-NONCE:<nonce>]` into tool #0's description so
/// templates that render `tools` at token 0 BEFORE `messages` never hit prefix cache on cold runs.
std::string build_mcp_tools_json(size_t num_tools, uint64_t seed = 1, std::string_view cold_nonce = "");

struct PromptPayloadOptions {
    std::string model = "inkling-2-mini";
    std::string endpoint = "/v1/chat/completions";
    size_t max_tokens = 128;
    double temperature = 0.0;
    double top_p = 0.95;
    bool include_stream_usage = true;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

/// Build an OpenAI JSON request body for either `/v1/chat/completions` or `/v1/completions`.
std::string build_chat_request_json(
    const PromptPayloadOptions& opts,
    const std::vector<ChatMessage>& messages,
    const std::string& tools_json = "");

std::string build_completion_request_json(
    const PromptPayloadOptions& opts,
    const std::string& prompt_text);

/// Load JSONL prompts file. Each non-empty line may be:
///   - A JSON object with `"prompt": "..."` (for completions or wrapped as user message for chat)
///   - A JSON object with `"messages": [...]` (optionally with `"tools": [...]`)
///   - A plain text line (wrapped as a user prompt)
/// If `inject_cold_nonce` is true, prepends a unique cryptographic nonce to the prompt/first message.
struct LoadedPromptItem {
    std::string raw_line;
    bool is_json_object = false;
    bool has_messages = false;
    bool has_prompt = false;
};

std::vector<LoadedPromptItem> load_prompts_jsonl(const std::string& path);

/// Materialize a LoadedPromptItem into a complete streaming OpenAI JSON request body,
/// injecting model, stream=true, max_tokens, temperature, top_p, and optional cryptographic cold nonce.
std::string materialize_jsonl_request(
    const LoadedPromptItem& item,
    const PromptPayloadOptions& opts,
    bool inject_cold_nonce);

} // namespace caldera::arena
