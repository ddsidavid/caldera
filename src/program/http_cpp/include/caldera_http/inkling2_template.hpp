#pragma once

#include "caldera_http/hash.hpp"
#include "caldera_http/json.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace caldera::http {

/// Byte range [begin, end) in rendered UTF-8 prompt that must be encoded as plain text
/// (not matched as special tokens by the BPE tokenizer).
struct PlainSpan {
    size_t begin = 0;
    size_t end = 0;
    bool operator==(const PlainSpan&) const = default;
};

/// Parameter decoding metadata extracted from a tool's JSON Schema (for _XmlCalls).
struct ParamSchemaInfo {
    bool is_string = false;
    bool allows_null = false;
};

/// Lightweight tool metadata retained for parser & forced_call validation.
struct ToolMeta {
    std::string name;
    std::unordered_map<std::string, ParamSchemaInfo> param_schemas;
};

/// Cached pre-rendered & optionally pre-tokenized `"tools":[...]` block.
struct CachedToolsEntry {
    Hash128 hash{};
    std::string raw_json;                           // exact raw bytes of JSON `"tools":[...]`
    std::string rendered_prefix;                    // `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`
    std::vector<PlainSpan> plain_spans;             // literal-tag spans inside rendered_prefix
    std::vector<ToolMeta> tool_metas;               // parsed tool names + param schemas
    std::string grammar_tools_json;                 // canonical OpenAI tool array JSON for grammar spec
    std::string canonical_fingerprint;              // SHA-256 hex of canonicalized tool array (when canonical_tools=true)
    bool has_strict = false;                        // any tool has strict: true
    // Lazily populated tokenized IDs of rendered_prefix (shared zero-copy across concurrent bursts!)
    mutable std::mutex tok_mu;
    mutable uint64_t cached_tok_gen = 0;
    mutable std::shared_ptr<const std::vector<int32_t>> cached_ids;
};

/// Thread-safe LRU cache keyed by exact raw bytes of `"tools":[...]` (and canonical flag).
/// Eliminates JSON DOM parsing, Jinja rendering, literal scanning, AND BPE tokenization of
/// repeated 57K-token MCP tool catalogs across 64 concurrent users.
class RawToolsCache {
public:
    explicit RawToolsCache(size_t max_entries = 32) : max_entries_(max_entries) {}

    std::shared_ptr<const CachedToolsEntry> find(std::string_view raw_tools, bool canonical) const;
    void put(bool canonical, std::shared_ptr<const CachedToolsEntry> entry);
    void clear();

private:
    struct Key {
        Hash128 hash;
        size_t len = 0;
        bool canonical = false;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            return Hash128Hasher{}(k.hash) ^ (k.len * 0x9E3779B97F4A7C15ull) ^ (k.canonical ? 1u : 0u);
        }
    };
    size_t max_entries_;
    mutable std::shared_mutex mu_;
    std::list<std::pair<Key, std::shared_ptr<const CachedToolsEntry>>> lru_;
    std::unordered_map<Key, decltype(lru_)::iterator, KeyHash> map_;
};

/// Maintains stable tool ordering across requests (exact match to `serve/frontend.py:stable_tool_order`).
class StableToolOrder {
public:
    explicit StableToolOrder(size_t max_orders = 64) : max_orders_(max_orders) {}
    std::vector<size_t> order_indices(const std::vector<std::string>& names);
    void clear();

private:
    size_t max_orders_;
    std::mutex mu_;
    std::list<std::vector<std::string>> orders_;
};

/// Result of Inkling-2 template rendering.
struct RenderedPrompt {
    std::string text;                        // Full rendered UTF-8 prompt (or tail after cached tools prefix)
    std::vector<PlainSpan> plain_spans;      // Byte spans where special tokens stay plain text
    // Optimization: if tools came from RawToolsCache and we split out the prefix cleanly,
    // `tools_cache_hit` carries the exact prefix + optional pre-tokenized IDs!
    // `text` STILL contains the full prompt if `split_tools_prefix == false`, or ONLY the suffix after tools if true.
    std::shared_ptr<const CachedToolsEntry> tools_cache_hit;
    bool split_tools_prefix = false;
    bool thinking = true;
    std::string forced_opening;              // Non-empty when tool_choice is required / named
    size_t forced_tail_bytes = 0;            // Non-zero when forced_opening was appended to `text` (thinking == false)
    std::vector<ToolMeta> offered_tools;     // Tools offered to the parser (empty when tool_choice == "none")
};

/// Validated sampling + generation options extracted from an OpenAI request.
struct SamplingOptions {
    int64_t max_new = 0;                     // 0 / -1 => rest of context
    double temperature = 0.0;
    bool temperature_set = false;
    double top_p = 1.0;
    bool top_p_set = false;
    int top_k = 0;
    bool top_k_set = false;
    double min_p = 0.0;
    bool min_p_set = false;
    double presence_penalty = 0.0;
    bool presence_penalty_set = false;
    double frequency_penalty = 0.0;
    bool frequency_penalty_set = false;
    double repetition_penalty = 1.0;
    bool repetition_penalty_set = false;
    int penalty_last_n = 0;
    bool penalty_last_n_set = false;
    uint64_t seed = 0;
    bool seed_set = false;
    // Extended ("more") samplers
    double tfs = 0.0;
    double typical = 0.0;
    double top_a = 0.0;
    double xtc_threshold = 0.0;
    double xtc_probability = 0.0;
    double dynatemp_min = 0.0;
    double dynatemp_max = 0.0;
    double dynatemp_exponent = 1.0;
    double smoothing_factor = 0.0;
    double smoothing_curve = 1.0;
    bool has_more_samplers = false;

    std::vector<std::string> stop_sequences;
    bool stream = false;
    bool return_progress = false;
    std::string grammar_json;                // Compact JSON spec if grammar applies
    int64_t gprompt = -1;                    // Prompt token count before forced_opening tail (when grammar applies)
    int64_t reasoning_budget = 0;            // 0 = none
    bool reasoning_budget_explicit = false;  // true if request explicitly specified a reasoning budget field
    double relaxed_drafting = 0.0;
    bool relaxed_drafting_set = false;
    int cvec = 1;
    bool cvec_set = false;
};

struct McpCallState {
    std::string last_result_digest;
    int repeat_count = 0;
    int total_calls = 0;
    std::string last_triple_hash;
};

/// Thread-safe runtime state & stats for `--mcp-guard` and `--canonical-tools` (parity with `serve.mcp_guard.MCPGuard`).
class McpGuardRuntime {
public:
    struct Stats {
        uint64_t requests_processed = 0;
        uint64_t canonical_tools_applied = 0;
        std::string last_tools_fingerprint;
        bool has_last_tools_fingerprint = false;
        size_t last_tools_count = 0;
        uint64_t results_normalized = 0;
        uint64_t duplicates_intercepted = 0;
        uint64_t schema_validations = 0;
        uint64_t schema_failures = 0;
        int max_repeats = 2;
        size_t active_sessions = 0;
        uint64_t tracker_calls_recorded = 0;
        uint64_t tracker_duplicates_intercepted = 0;
    };

    explicit McpGuardRuntime(int max_repeats = 2, size_t max_sessions = 256)
        : max_repeats_(max_repeats < 2 ? 2 : max_repeats),
          max_sessions_(max_sessions < 1 ? 1 : max_sessions) {}

    int max_repeats() const noexcept { return max_repeats_; }
    bool touched() const noexcept { return touched_; }

    void record_canonical_tools(std::string_view fingerprint, size_t tool_count);
    void record_scan(uint64_t normalized_count, uint64_t triggered_count,
                     std::string_view session_id,
                     const std::vector<std::pair<std::string, McpCallState>>& session_states,
                     size_t spans_count);
    Stats stats() const;

private:
    int max_repeats_ = 2;
    size_t max_sessions_ = 256;
    mutable std::mutex mu_;
    bool touched_ = false;
    uint64_t requests_processed_ = 0;
    uint64_t canonical_tools_applied_ = 0;
    std::string last_tools_fingerprint_;
    bool has_last_tools_fingerprint_ = false;
    size_t last_tools_count_ = 0;
    uint64_t results_normalized_ = 0;
    uint64_t duplicates_intercepted_ = 0;
    uint64_t tracker_calls_recorded_ = 0;
    uint64_t tracker_duplicates_intercepted_ = 0;
    std::list<std::pair<std::string, std::vector<std::pair<std::string, McpCallState>>>> sessions_lru_;
    std::unordered_map<std::string, decltype(sessions_lru_)::iterator> sessions_map_;
};

/// Options controlling Inkling-2 rendering & validation.
struct Inkling2TemplateConfig {
    bool canonical_tools = false;
    bool mcp_guard = false;
    bool grammar_enabled = true;
    bool grammar_engine = true;
    bool gbnf_grammar = false;
    bool more_samplers = false;
    std::string default_reasoning_effort;    // Optional server default effort
    std::string session_id;                  // Optional request session_id (for MCPGuard tracker)
    McpGuardRuntime* guard_runtime = nullptr;
    std::vector<std::string> extra_control_tokens;  // Additional control literals from tokenizer
};

/// Exact list of Inkling-2 special tokens (matches `serve/models/inkling2.py:OWN_TOKENS`).
const std::vector<std::string_view>& inkling2_own_tokens();

/// Exact list of global literal tags (`serve/frontend.py:LITERAL_TAGS` + `OWN_TOKENS`).
std::vector<std::string> inkling2_literal_tags(const std::vector<std::string>& extra_controls = {});

/// Compute `forced_opening(name)` matching `Inkling2.forced_opening`.
std::string inkling2_forced_opening(const std::optional<std::string>& name);

/// Extract `ParamSchemaInfo` map from a tool's `parameters` JSON object (matches `serve/frontend.py:_tool_properties`).
std::unordered_map<std::string, ParamSchemaInfo> extract_tool_param_schemas(JsonView tool_obj);

/// Direct Jinja-equivalent render: matches `Inkling2().template(OFFICIAL).render(messages, tools=tools, **kwargs)`
/// byte-for-byte (including every case in `inkling2_golden.json`).
bool render_inkling2_direct(JsonView messages, JsonView tools, JsonView kwargs,
                            std::string& out_text, std::vector<PlainSpan>* out_spans,
                            std::string& err,
                            const std::vector<std::string>& extra_controls = {});

/// Full OpenAI `/v1/chat/completions` fast-path request normalizer + validator + Inkling-2 renderer.
/// Sets `needs_python_fallback = true` (and returns false with empty `err`) if the request uses
/// media (images/video/documents), `logprobs`, or `logit_bias` that should be proxied to Python.
bool prepare_openai_chat_request(const JsonDoc& doc,
                                 const Inkling2TemplateConfig& cfg,
                                 RawToolsCache* tools_cache,
                                 StableToolOrder* tool_order,
                                 RenderedPrompt& out_prompt,
                                 SamplingOptions& out_sampling,
                                 bool& needs_python_fallback,
                                 std::string& err,
                                 bool split_cached_tools = false);

/// Validate OpenAI `/v1/completions` request fields (exact parity with `handler.py:_completions`).
struct RawCompletionRequest {
    std::string prompt;
    std::string suffix;
    bool echo = false;
    SamplingOptions sampling;
};

bool prepare_openai_completion_request(const JsonDoc& doc,
                                       const Inkling2TemplateConfig& cfg,
                                       RawCompletionRequest& out_req,
                                       bool& needs_python_fallback,
                                       std::string& err);

/// Canonicalize a tool schema value and dump compact JSON (matches `serve/context_blocks.py:canonicalize_schema`).
void dump_canonical_schema(JsonView v, std::string& out, bool in_properties = false);

}  // namespace caldera::http
