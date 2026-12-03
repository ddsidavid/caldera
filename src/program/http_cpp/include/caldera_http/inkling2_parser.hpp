#pragma once

#include "caldera_http/inkling2_template.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace caldera::http {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // Valid compact JSON object string, e.g. `{"city":"Paris"}`
};

enum class ParserEventKind : uint8_t {
    Reasoning,
    Content,
    ToolStart,
    ToolArgs,
    ToolCall,
};

struct ParserEvent {
    ParserEventKind kind = ParserEventKind::Content;
    std::string text;
    std::optional<ParsedToolCall> call;
};

/// Generate a unique OpenAI-compatible tool call ID (`call_<24 hex>`).
std::string generate_call_id();

/// Length of the longest suffix of `text` that is a proper non-empty prefix of any tag in `tags`.
size_t hold_back_tags(std::string_view text, const std::vector<std::string_view>& tags) noexcept;

/// Streaming JSON prefix validator (exact port of `serve/frontend.py:JsonPrefix`).
class JsonPrefix {
public:
    void reset();
    void feed(std::string_view text);

    size_t safe() const noexcept { return safe_; }
    const std::string& closer() const noexcept { return closer_; }

private:
    enum class State : uint8_t {
        Value, FirstKey, FirstValue, Key, Colon, After, String, Escape, Unicode, Word, End, Bad
    };

    void mark(size_t at, bool open_string = false);
    void after_value(size_t at);

    std::vector<char> stack_;
    State state_ = State::Value;
    bool key_ = false;
    std::string word_;
    int hex_ = 0;
    size_t pos_ = 0;
    size_t safe_ = 0;
    std::string closer_;
};

/// Markdown code-block/fence/backtick tracker (exact port of `serve/frontend.py:CodeTracker`).
class CodeTracker {
public:
    struct Snapshot {
        std::string fence;
        std::string line;
        int par_runs = 0;
        bool par_open = false;
        bool prev_blank = false;
        bool indented = false;
    };

    void reset();
    Snapshot snap() const;
    void restore(const Snapshot& s);
    void track(std::string_view text);
    bool in_code() const;

private:
    static int backtick_runs(std::string_view line) noexcept;
    bool in_indented_block() const noexcept;

    std::string fence_;
    std::string line_;
    int par_runs_ = 0;
    bool par_open_ = false;
    bool prev_blank_ = false;
    bool indented_ = false;
};

/// Exact C++ port of `serve/models/inkling2.py:Inkling2Parser` (`_Blocks` + `_XmlCalls`).
class Inkling2Parser {
public:
    Inkling2Parser(bool thinking = true,
                   const std::vector<ToolMeta>& tools = {},
                   bool stream_tools = true);

    std::vector<ParserEvent> feed(std::string_view delta);
    std::vector<ParserEvent> finish();

    bool in_reasoning() const noexcept { return state_ == BlockState::Reasoning; }
    bool in_between() const noexcept { return state_ == BlockState::Between; }
    bool has_pending_buffer() const noexcept { return !buf_.empty(); }

private:
    enum class BlockState : uint8_t {
        Between, Reasoning, Content, Name, Call, LiteralCall
    };

    // _Blocks methods
    bool step_text(std::vector<ParserEvent>& out, ParserEventKind kind);
    bool step_between(std::vector<ParserEvent>& out);
    bool step_name(std::vector<ParserEvent>& out);
    void open_call(std::vector<ParserEvent>& out, std::string_view name);
    void maybe_start_call(std::vector<ParserEvent>& out);
    std::optional<std::string_view> args_text();
    void stream_args(std::vector<ParserEvent>& out);
    bool step_call(std::vector<ParserEvent>& out);
    void end_call(std::vector<ParserEvent>& out);
    bool call_json_is_whole() const;
    std::vector<ParserEvent> feed_blocks(std::string_view delta);
    std::vector<ParserEvent> finish_blocks();

    // _XmlCalls pass-through
    std::vector<ParserEvent> through_xml(std::vector<ParserEvent>&& events, bool final_flush);
    std::vector<ParserEvent> xml_push(std::string_view text, bool final_flush);

    struct XmlParam {
        std::string key;
        std::string value;
        std::string string_flag;  // "", "true", or "false"
    };
    struct XmlCallItem {
        std::string name;
        std::vector<XmlParam> params;
    };
    enum class XmlParseStatus : uint8_t { No, More, MoreWaitGt, Call };
    XmlParseStatus parse_xml(std::string_view s, bool final_flush,
                             std::vector<XmlCallItem>& calls_out, size_t& consumed_out) const;
    std::vector<ParserEvent> emit_xml_call(const XmlCallItem& item) const;

    // _Blocks state
    BlockState state_ = BlockState::Between;
    std::string buf_;
    bool stream_tools_ = true;
    bool calls_enabled_ = false;
    std::optional<ParsedToolCall> cur_call_;
    size_t head_len_ = 0;
    std::string raw_;
    size_t streamed_ = 0;
    JsonPrefix json_prefix_;
    size_t fed_ = 0;
    bool started_ = false;

    // _XmlCalls state
    std::unordered_map<std::string, ToolMeta> tools_by_name_;
    bool xml_enabled_ = false;
    std::string xml_buf_;
    bool xml_pend_ = false;
    bool xml_wait_gt_ = false;
    bool xml_lead_ = false;
    CodeTracker code_tracker_;
};

}  // namespace caldera::http
