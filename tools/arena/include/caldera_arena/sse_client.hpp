#pragma once

#include "caldera_arena/metrics.hpp"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace caldera::arena {

struct ParsedUrl {
    std::string host;
    uint16_t port = 80;
    std::string base_path;
};

std::optional<ParsedUrl> parse_http_url(std::string_view url);

struct SseRequestOptions {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string path = "/v1/chat/completions";
    std::string api_key;
    std::vector<std::pair<std::string, std::string>> extra_headers;
    int connect_timeout_ms = 10000;
    int read_timeout_ms = 300000;
    bool capture_text = false;
    size_t expected_max_tokens = 0; // Anti-gaming upper bound check on reported completion_tokens
};

/// Parsed content extracted from a single OpenAI SSE JSON `data:` payload.
struct SseFrameInfo {
    bool is_done = false;
    bool has_error = false;
    bool has_delta_content = false;
    std::string delta_text;
    std::string finish_reason;
    bool has_usage = false;
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    size_t cached_tokens = 0;
};

/// Parse one SSE JSON data payload (chat completions delta OR legacy completions text + usage + finish_reason).
SseFrameInfo parse_sse_data_frame(std::string_view payload);

/// Incremental HTTP/1.1 chunked transfer-encoding decoder (zero-buffering, handles arbitrary TCP splits).
class IncrementalChunkDecoder {
public:
    enum class Result { Ok, Done, Error };

    Result feed(std::string_view input, std::string& decoded_out);
    bool is_done() const noexcept { return state_ == State::Done; }

private:
    enum class State { SizeLine, Data, DataCr, DataLf, Trailers, Done, Error };
    State state_ = State::SizeLine;
    std::string line_buf_;
    size_t remaining_chunk_bytes_ = 0;
};

/// Execute one streaming OpenAI HTTP/1.1 SSE request over raw POSIX TCP (`TCP_NODELAY=1`).
/// Measures strict external client-clock TTFT and every unbuffered per-token ITL sample relative to `bench_t0`.
RequestResult execute_sse_request(
    const SseRequestOptions& opts,
    const std::string& json_body,
    std::chrono::steady_clock::time_point bench_t0,
    size_t req_id,
    RequestRole role = RequestRole::Foreground,
    size_t turn_idx = 0);

} // namespace caldera::arena
