#pragma once

#include "caldera_http/bpe_tokenizer.hpp"
#include "caldera_http/detokenizer.hpp"
#include "caldera_http/inkling2_parser.hpp"
#include "caldera_http/runtime_bridge.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace caldera::http {

/// Generate OpenAI-style completion ID (`chatcmpl-<24 hex>` or `cmpl-<24 hex>`).
std::string generate_completion_id(std::string_view prefix);

/// Formats `/v1/chat/completions` streaming SSE frames AND non-streaming JSON responses
/// with 100% parity to `serve/api/openai.py`.
class OpenAIChatStreamSession {
public:
    OpenAIChatStreamSession(std::string id,
                            std::string model,
                            int64_t created,
                            int64_t prompt_tokens,
                            bool stream,
                            bool thinking,
                            const std::vector<ToolMeta>& offered_tools,
                            const std::vector<std::string>& stop_sequences,
                            const std::vector<int32_t>& eos_ids,
                            std::string forced_opening = {},
                            int64_t reasoning_budget = 0,
                            int thinking_loop_tokens = 256);

    /// Emit the initial SSE assistant role chunk (`{"role":"assistant","content":""}`).
    void start_sse(std::string& out_sse);

    /// Process a batch of generated token IDs. Returns true if generation should stop early (EOS, stop string, or thinking wrap).
    bool on_tokens(const int32_t* ids, size_t n, const ParallelBpeTokenizer& tok, std::string& out_sse);

    /// True if Pass 1 hit the reasoning budget or thinking-loop guard and should auto-close `<|end_message|>` for Pass 2.
    bool needs_reasoning_wrap() const noexcept { return wrap_requested_ && !eos_hit_ && !stops_.hit(); }

    /// Extract tokens generated during Pass 1 (for building the Pass 2 continuation prompt) and transition into Pass 2.
    std::vector<int32_t> take_pass1_generated_ids() { return std::move(pass1_gen_ids_); }
    void begin_pass2(const std::vector<int32_t>& close_ids, const ParallelBpeTokenizer& tok, std::string& out_sse);

    /// Finalize stream (flushes UTF-8 decoder, Inkling2Parser, StopMatcher, writes final chunk + usage + `[DONE]`).
    void on_finish(FinishReason engine_finish, int64_t reused_tokens, double prompt_ms, double decode_ms,
                   std::string& out_sse);

    /// Build complete non-streaming `chat.completion` JSON body (when `stream == false`).
    void build_non_streaming_json(std::string& out_json) const;

    int64_t completion_tokens() const noexcept { return completion_tokens_; }
    bool stopped_early() const noexcept { return stopped_early_; }
    const std::string& id() const noexcept { return id_; }

private:
    void handle_events(const std::vector<ParserEvent>& events, std::string& out_sse);
    void emit_event(const ParserEvent& ev, std::string& out_sse);
    void append_sse_chunk(std::string& out_sse, std::string_view delta_json, const char* finish_reason,
                          const std::string* usage_json = nullptr) const;
    bool is_eos(int32_t id) const noexcept;

    std::string id_;
    std::string model_;
    int64_t created_ = 0;
    int64_t prompt_tokens_ = 0;
    int64_t completion_tokens_ = 0;
    int64_t reused_tokens_ = 0;
    bool stream_ = true;
    bool stopped_early_ = false;
    bool eos_hit_ = false;
    bool wrap_requested_ = false;
    int64_t reasoning_budget_ = 0;
    int64_t reasoning_tokens_ = 0;
    int thinking_loop_tokens_ = 256;
    int32_t run_id_ = -1;
    int run_n_ = 0;
    std::vector<int32_t> pass1_gen_ids_;

    std::vector<int32_t> eos_ids_;
    IncrementalUtf8Decoder utf8_;
    Inkling2Parser parser_;
    StopMatcher stops_;

    // Tool call tracking across streaming deltas
    int calls_count_ = 0;
    std::unordered_map<std::string, int> streamed_index_;
    std::unordered_set<std::string> finished_ids_;

    // Non-streaming accumulation
    std::string acc_content_;
    std::string acc_reasoning_;
    struct AccCall {
        std::string id;
        std::string name;
        std::string arguments;
    };
    std::vector<AccCall> acc_calls_;
    std::string final_finish_reason_ = "stop";
};

/// Formats `/v1/completions` streaming SSE frames AND non-streaming JSON responses
/// with 100% parity to `serve/handler.py:_completions` and `test_raw_api.py`.
class OpenAICompletionStreamSession {
public:
    OpenAICompletionStreamSession(std::string id,
                                  std::string model,
                                  int64_t created,
                                  int64_t prompt_tokens,
                                  bool stream,
                                  bool echo,
                                  std::string prompt_text,
                                  std::string suffix_text,
                                  const std::vector<std::string>& stop_sequences,
                                  const std::vector<int32_t>& eos_ids);

    bool on_tokens(const int32_t* ids, size_t n, const ParallelBpeTokenizer& tok, std::string& out_sse);
    void on_finish(FinishReason engine_finish, int64_t reused_tokens, std::string& out_sse);
    void build_non_streaming_json(std::string& out_json) const;

    int64_t completion_tokens() const noexcept { return completion_tokens_; }
    bool stopped_early() const noexcept { return stopped_early_; }
    const std::string& id() const noexcept { return id_; }

private:
    void append_sse_chunk(std::string& out_sse, std::string_view text, const char* finish_reason) const;
    bool is_eos(int32_t id) const noexcept;

    std::string id_;
    std::string model_;
    int64_t created_ = 0;
    int64_t prompt_tokens_ = 0;
    int64_t completion_tokens_ = 0;
    int64_t reused_tokens_ = 0;
    bool stream_ = true;
    bool echo_ = false;
    bool stopped_early_ = false;
    bool eos_hit_ = false;

    std::string prompt_text_;
    std::string suffix_text_;
    std::vector<int32_t> eos_ids_;
    IncrementalUtf8Decoder utf8_;
    StopMatcher stops_;

    std::string acc_text_;
    std::string final_finish_reason_ = "stop";
};

}  // namespace caldera::http
