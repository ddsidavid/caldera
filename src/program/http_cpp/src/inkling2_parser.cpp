#include "caldera_http/inkling2_parser.hpp"

#include "caldera_http/json.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <random>

namespace caldera::http {

namespace {

constexpr std::string_view kHeader = "<|message_model|>";
constexpr std::string_view kThink = "<|content_thinking|>";
constexpr std::string_view kText = "<|content_text|>";
constexpr std::string_view kToolError = "<|content_tool_error|>";
constexpr std::string_view kToolText = "<|content_invoke_tool_text|>";
constexpr std::string_view kToolJson = "<|content_invoke_tool_json|>";
constexpr std::string_view kEnd = "<|end_message|>";

inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

inline size_t skip_ws(std::string_view s, size_t pos) noexcept {
    while (pos < s.size() && is_ws(s[pos])) ++pos;
    return pos;
}

inline std::string_view lstrip_sv(std::string_view s) noexcept {
    size_t i = 0;
    while (i < s.size() && is_ws(s[i])) ++i;
    return s.substr(i);
}

inline std::string_view rstrip_sv(std::string_view s) noexcept {
    size_t n = s.size();
    while (n > 0 && is_ws(s[n - 1])) --n;
    return s.substr(0, n);
}

inline std::string_view strip_sv(std::string_view s) noexcept {
    return rstrip_sv(lstrip_sv(s));
}

inline bool is_hex_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool is_word_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           c == '.' || c == '+' || c == '-';
}

/// Match regex `\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")` at start of `s`, returning the quoted JSON string slice.
bool match_json_call_name(std::string_view s, std::string& decoded_name) {
    size_t i = skip_ws(s, 0);
    if (i >= s.size() || s[i] != '{') return false;
    i = skip_ws(s, i + 1);
    if (s.substr(i).size() < 6 || s.substr(i, 6) != "\"name\"") return false;
    i = skip_ws(s, i + 6);
    if (i >= s.size() || s[i] != ':') return false;
    i = skip_ws(s, i + 1);
    if (i >= s.size() || s[i] != '"') return false;
    const size_t qstart = i;
    ++i;
    while (i < s.size()) {
        if (s[i] == '\\') {
            i += 2;
            continue;
        }
        if (s[i] == '"') {
            const std::string_view quoted = s.substr(qstart, i - qstart + 1);
            JsonDoc doc;
            std::string err;
            if (!doc.parse(quoted, err) || !doc.root().is_string()) return false;
            decoded_name.assign(doc.root().as_string());
            return true;
        }
        ++i;
    }
    return false;
}

/// Match regex `"args"\s*:` anywhere inside `s`, returning end offset past `:` or npos.
size_t find_json_args_colon(std::string_view s) noexcept {
    size_t pos = 0;
    while (pos < s.size()) {
        size_t at = s.find("\"args\"", pos);
        if (at == std::string_view::npos) return std::string_view::npos;
        size_t j = skip_ws(s, at + 6);
        if (j < s.size() && s[j] == ':') return j + 1;
        pos = at + 1;
    }
    return std::string_view::npos;
}

/// Parse `<invoke\s+name=(["'])([^"'<>]*)\1\s*>` at start of `rest`.
/// Returns 1 (matched, sets name_out & end_out), 0 (more), -1 (no).
int match_invoke_open(std::string_view rest, std::string& name_out, size_t& end_out) {
    constexpr std::string_view kHead = "<invoke name=";
    if (rest.starts_with("<invoke")) {
        size_t i = 7;
        if (i < rest.size() && is_ws(rest[i])) {
            while (i < rest.size() && is_ws(rest[i])) ++i;
            if (rest.substr(i).starts_with("name=")) {
                i += 5;
                if (i < rest.size() && (rest[i] == '"' || rest[i] == '\'')) {
                    const char q = rest[i++];
                    const size_t ns = i;
                    while (i < rest.size() && rest[i] != q && rest[i] != '<' && rest[i] != '>') ++i;
                    if (i < rest.size() && rest[i] == q) {
                        const size_t ne = i++;
                        while (i < rest.size() && is_ws(rest[i])) ++i;
                        if (i < rest.size() && rest[i] == '>') {
                            name_out.assign(rest.data() + ns, ne - ns);
                            end_out = i + 1;
                            return 1;
                        }
                    }
                }
            }
        }
    }
    if (kHead.starts_with(rest) ||
        (rest.starts_with(kHead) && rest.find('>') == std::string_view::npos && rest.size() < 400)) {
        return 0;
    }
    return -1;
}

/// Parse `<parameter\s+name=(["'])([^"'<>]*)\1(?:\s+string=(["'])(true|false)\3)?\s*>` at start of `rest`.
/// Returns 1 (matched), 0 (more), -1 (no).
int match_param_open(std::string_view rest, std::string& key_out, std::string& flag_out, size_t& end_out) {
    constexpr std::string_view kHead = "<parameter name=";
    flag_out.clear();
    if (rest.starts_with("<parameter")) {
        size_t i = 10;
        if (i < rest.size() && is_ws(rest[i])) {
            while (i < rest.size() && is_ws(rest[i])) ++i;
            if (rest.substr(i).starts_with("name=")) {
                i += 5;
                if (i < rest.size() && (rest[i] == '"' || rest[i] == '\'')) {
                    const char q = rest[i++];
                    const size_t ks = i;
                    while (i < rest.size() && rest[i] != q && rest[i] != '<' && rest[i] != '>') ++i;
                    if (i < rest.size() && rest[i] == q) {
                        const size_t ke = i++;
                        const size_t after_name = i;
                        bool ok_attr = true;
                        if (i < rest.size() && is_ws(rest[i])) {
                            size_t ws_end = skip_ws(rest, i);
                            if (rest.substr(ws_end).starts_with("string=")) {
                                size_t j = ws_end + 7;
                                if (j < rest.size() && (rest[j] == '"' || rest[j] == '\'')) {
                                    const char q2 = rest[j++];
                                    if (rest.substr(j).starts_with("true") && j + 4 < rest.size() && rest[j + 4] == q2) {
                                        flag_out = "true";
                                        i = j + 5;
                                    } else if (rest.substr(j).starts_with("false") && j + 5 < rest.size() && rest[j + 5] == q2) {
                                        flag_out = "false";
                                        i = j + 6;
                                    } else {
                                        ok_attr = false;
                                    }
                                } else {
                                    ok_attr = false;
                                }
                            } else {
                                i = after_name;
                            }
                        }
                        if (ok_attr) {
                            i = skip_ws(rest, i);
                            if (i < rest.size() && rest[i] == '>') {
                                key_out.assign(rest.data() + ks, ke - ks);
                                end_out = i + 1;
                                return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    if (kHead.starts_with(rest) ||
        (rest.starts_with(kHead) && rest.find('>') == std::string_view::npos && rest.size() < 400)) {
        return 0;
    }
    return -1;
}

const std::vector<std::string_view>& xml_openers() {
    static const std::vector<std::string_view> kOpeners = {"<tool_call>", "<function_calls>", "<invoke name="};
    return kOpeners;
}

}  // namespace

std::string generate_call_id() {
    static constexpr char kHex[] = "0123456789abcdef";
    static std::atomic<uint64_t> counter{1};
    thread_local std::mt19937_64 rng([] {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^
               (counter.fetch_add(1, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
    }());
    uint64_t a = rng();
    uint64_t b = rng();
    std::string id = "call_";
    id.resize(5 + 24);
    for (int i = 0; i < 16; ++i) {
        id[5 + i] = kHex[(a >> (60 - 4 * i)) & 0xF];
    }
    for (int i = 0; i < 8; ++i) {
        id[21 + i] = kHex[(b >> (60 - 4 * i)) & 0xF];
    }
    return id;
}

size_t hold_back_tags(std::string_view text, const std::vector<std::string_view>& tags) noexcept {
    if (text.empty() || tags.empty()) return 0;
    size_t best = 0;
    for (std::string_view tag : tags) {
        if (tag.size() <= 1) continue;
        const size_t max_k = std::min(tag.size() - 1, text.size());
        for (size_t k = max_k; k > best; --k) {
            if (text.compare(text.size() - k, k, tag.data(), k) == 0) {
                best = k;
                break;
            }
        }
    }
    return best;
}

// ---- JsonPrefix ----

void JsonPrefix::reset() {
    stack_.clear();
    state_ = State::Value;
    key_ = false;
    word_.clear();
    hex_ = 0;
    pos_ = 0;
    safe_ = 0;
    closer_.clear();
}

void JsonPrefix::mark(size_t at, bool open_string) {
    safe_ = at;
    closer_.clear();
    if (open_string) closer_.push_back('"');
    for (size_t k = stack_.size(); k-- > 0;) {
        closer_.push_back(stack_[k] == '{' ? '}' : ']');
    }
}

void JsonPrefix::after_value(size_t at) {
    state_ = stack_.empty() ? State::End : State::After;
    mark(at, false);
}

void JsonPrefix::feed(std::string_view text) {
    const size_t base = pos_;
    const size_t n = text.size();
    pos_ += n;
    size_t i = 0;
    while (i < n && state_ != State::End && state_ != State::Bad) {
        const char c = text[i];
        switch (state_) {
            case State::String: {
                size_t j = i;
                while (j < n && text[j] != '"' && text[j] != '\\') ++j;
                if (j > i) {
                    i = j;
                    if (!key_) mark(base + i, true);
                } else if (c == '"') {
                    ++i;
                    if (key_) state_ = State::Colon;
                    else after_value(base + i);
                } else {
                    state_ = State::Escape;
                    ++i;
                }
                break;
            }
            case State::Escape: {
                ++i;
                if (c == 'u') {
                    state_ = State::Unicode;
                    hex_ = 0;
                } else if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                    state_ = State::String;
                    if (!key_) mark(base + i, true);
                } else {
                    state_ = State::Bad;
                }
                break;
            }
            case State::Unicode: {
                if (!is_hex_char(c)) {
                    state_ = State::Bad;
                } else {
                    ++i;
                    ++hex_;
                    if (hex_ == 4) {
                        state_ = State::String;
                        if (!key_) mark(base + i, true);
                    }
                }
                break;
            }
            case State::Word: {
                size_t j = i;
                while (j < n && is_word_char(text[j])) ++j;
                word_.append(text.data() + i, j - i);
                i = j;
                if (i < n) {
                    JsonDoc check;
                    std::string err;
                    if (check.parse(word_, err)) {
                        after_value(base + i);
                    } else {
                        state_ = State::Bad;
                    }
                }
                break;
            }
            default: {
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    ++i;
                    break;
                }
                if (state_ == State::Value || state_ == State::FirstValue) {
                    if (state_ == State::FirstValue && c == ']') {
                        stack_.pop_back();
                        after_value(base + i + 1);
                        ++i;
                    } else if (c == '{' || c == '[') {
                        stack_.push_back(c);
                        state_ = (c == '{') ? State::FirstKey : State::FirstValue;
                        mark(base + i + 1, false);
                        ++i;
                    } else if (c == '"') {
                        state_ = State::String;
                        key_ = false;
                        mark(base + i + 1, true);
                        ++i;
                    } else if (c == '-' || (c >= '0' && c <= '9') || c == 't' || c == 'f' || c == 'n') {
                        state_ = State::Word;
                        word_.clear();
                    } else {
                        state_ = State::Bad;
                        ++i;
                    }
                } else if (state_ == State::FirstKey || state_ == State::Key) {
                    if (state_ == State::FirstKey && c == '}') {
                        stack_.pop_back();
                        after_value(base + i + 1);
                    } else if (c == '"') {
                        state_ = State::String;
                        key_ = true;
                    } else {
                        state_ = State::Bad;
                    }
                    ++i;
                } else if (state_ == State::Colon) {
                    state_ = (c == ':') ? State::Value : State::Bad;
                    ++i;
                } else {  // State::After
                    const char top = stack_.back();
                    if (c == ',') {
                        state_ = (top == '{') ? State::Key : State::Value;
                    } else if (c == (top == '{' ? '}' : ']')) {
                        stack_.pop_back();
                        after_value(base + i + 1);
                    } else {
                        state_ = State::Bad;
                    }
                    ++i;
                }
                break;
            }
        }
    }
}

// ---- CodeTracker ----

void CodeTracker::reset() {
    fence_.clear();
    line_.clear();
    par_runs_ = 0;
    par_open_ = false;
    prev_blank_ = false;
    indented_ = false;
}

CodeTracker::Snapshot CodeTracker::snap() const {
    return {fence_, line_, par_runs_, par_open_, prev_blank_, indented_};
}

void CodeTracker::restore(const Snapshot& s) {
    fence_ = s.fence;
    line_ = s.line;
    par_runs_ = s.par_runs;
    par_open_ = s.par_open;
    prev_blank_ = s.prev_blank;
    indented_ = s.indented;
}

int CodeTracker::backtick_runs(std::string_view line) noexcept {
    int runs = 0;
    bool in_run = false;
    for (char ch : line) {
        if (ch == '`') {
            if (!in_run) {
                ++runs;
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }
    return runs;
}

bool CodeTracker::in_indented_block() const noexcept {
    return (prev_blank_ || indented_) &&
           (line_.starts_with("    ") || (!line_.empty() && line_[0] == '\t'));
}

bool CodeTracker::in_code() const {
    if (!fence_.empty() || in_indented_block()) return true;
    const int lr = backtick_runs(line_);
    if ((par_runs_ % 2) == 1 && par_open_) return (lr % 2) == 0;
    return (lr % 2) == 1;
}

void CodeTracker::track(std::string_view text) {
    size_t pos = 0;
    for (;;) {
        const size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) {
            line_.append(text.data() + pos, text.size() - pos);
            return;
        }
        line_.append(text.data() + pos, nl - pos);
        std::string cur_line = std::move(line_);
        line_.clear();
        pos = nl + 1;

        const std::string_view s = lstrip_sv(cur_line);
        const bool was_fenced = !fence_.empty();
        if (!fence_.empty()) {
            size_t run = 0;
            while (run < s.size() && s[run] == fence_[0]) ++run;
            if (run >= fence_.size() && strip_sv(s.substr(run)).empty()) {
                fence_.clear();
            }
        } else if (s.size() >= 3 && (s.starts_with("```") || s.starts_with("~~~"))) {
            const char ch = s[0];
            size_t run = 0;
            while (run < s.size() && s[run] == ch) ++run;
            std::string triple(3, ch);
            if (s.substr(run).find(triple) == std::string_view::npos) {
                fence_.assign(run, ch);
            }
        } else if (s.empty()) {
            par_runs_ = 0;
            par_open_ = false;
        } else {
            const int runs = backtick_runs(cur_line);
            par_runs_ += runs;
            if (runs > 0) par_open_ = (!cur_line.empty() && cur_line.back() == '`');
        }

        if (was_fenced || !fence_.empty()) {
            prev_blank_ = false;
            indented_ = false;
        } else if (s.empty()) {
            prev_blank_ = true;
        } else if (cur_line.starts_with("    ") || (!cur_line.empty() && cur_line[0] == '\t')) {
            indented_ = prev_blank_ || indented_;
            prev_blank_ = false;
        } else {
            prev_blank_ = false;
            indented_ = false;
        }
    }
}

// ---- Inkling2Parser ----

Inkling2Parser::Inkling2Parser(bool /*thinking*/, const std::vector<ToolMeta>& tools, bool stream_tools)
    : stream_tools_(stream_tools), calls_enabled_(!tools.empty()) {
    for (const auto& t : tools) {
        if (!t.name.empty()) tools_by_name_[t.name] = t;
    }
    xml_enabled_ = !tools_by_name_.empty();
    code_tracker_.reset();
}

bool Inkling2Parser::step_text(std::vector<ParserEvent>& out, ParserEventKind kind) {
    const size_t end = buf_.find(kEnd);
    const size_t hdr = buf_.find(kHeader);
    const size_t tj = buf_.find(kToolJson);
    size_t cut = std::string::npos;
    if (hdr != std::string::npos) cut = hdr;
    if (tj != std::string::npos && (cut == std::string::npos || tj < cut)) cut = tj;

    if (cut != std::string::npos && (end == std::string::npos || cut < end)) {
        if (cut > 0) out.push_back({kind, buf_.substr(0, cut), std::nullopt});
        buf_.erase(0, cut);
        state_ = BlockState::Between;
        return true;
    }
    if (end != std::string::npos) {
        if (end > 0) out.push_back({kind, buf_.substr(0, end), std::nullopt});
        buf_.erase(0, end + kEnd.size());
        state_ = BlockState::Between;
        return true;
    }
    static const std::vector<std::string_view> kTextTags = {kEnd, kHeader, kToolJson};
    const size_t keep = hold_back_tags(buf_, kTextTags);
    if (buf_.size() > keep) {
        out.push_back({kind, buf_.substr(0, buf_.size() - keep), std::nullopt});
        buf_.erase(0, buf_.size() - keep);
    }
    return false;
}

bool Inkling2Parser::step_between(std::vector<ParserEvent>& out) {
    if (buf_.empty()) return false;
    if (buf_.starts_with(kEnd)) {
        buf_.erase(0, kEnd.size());
        return true;
    }
    if (buf_.starts_with(kToolJson)) {
        open_call(out, "");
        buf_.erase(0, kToolJson.size());
        return true;
    }
    if (!buf_.starts_with(kHeader)) {
        if (kHeader.starts_with(buf_) || kToolJson.starts_with(buf_) || kEnd.starts_with(buf_)) {
            return false;
        }
        size_t stray = std::string::npos;
        for (std::string_view m : {kHeader, kToolJson, kEnd}) {
            const size_t i = buf_.find(m);
            if (i != std::string::npos && (stray == std::string::npos || i < stray)) stray = i;
        }
        const std::string_view text = (stray == std::string::npos) ? std::string_view(buf_) : std::string_view(buf_).substr(0, stray);
        static const std::vector<std::string_view> kBetTags = {kHeader, kToolJson, kEnd};
        const size_t keep = (stray != std::string::npos) ? 0 : hold_back_tags(text, kBetTags);
        if (text.size() > keep) {
            out.push_back({ParserEventKind::Content, std::string(text.substr(0, text.size() - keep)), std::nullopt});
        }
        buf_.erase(0, text.size() - keep);
        return stray != std::string::npos;
    }

    const std::string_view rest(buf_.data() + kHeader.size(), buf_.size() - kHeader.size());
    if (rest.starts_with(kToolJson)) {
        open_call(out, "");
        buf_.erase(0, kHeader.size() + kToolJson.size());
        return true;
    }
    struct TagTarget { std::string_view tag; BlockState st; };
    static constexpr TagTarget kTargets[] = {
        {kThink, BlockState::Reasoning},
        {kText, BlockState::Content},
        {kToolError, BlockState::Content},
        {kToolText, BlockState::Content},
    };
    for (const auto& t : kTargets) {
        if (rest.starts_with(t.tag)) {
            buf_.erase(0, kHeader.size() + t.tag.size());
            state_ = t.st;
            return true;
        }
        if (t.tag.starts_with(rest)) return false;
    }
    if (rest.starts_with("<|")) {
        if (kToolJson.starts_with(rest) || kEnd.starts_with(rest)) return false;
        buf_.erase(0, kHeader.size());
        state_ = BlockState::Content;
        return true;
    }
    buf_.erase(0, kHeader.size());
    state_ = calls_enabled_ ? BlockState::Name : BlockState::Content;
    return true;
}

bool Inkling2Parser::step_name(std::vector<ParserEvent>& out) {
    const size_t at = buf_.find(kToolJson);
    const size_t end = buf_.find(kEnd);
    const size_t hdr = buf_.find(kHeader);
    size_t cut = std::string::npos;
    if (end != std::string::npos) cut = end;
    if (hdr != std::string::npos && (cut == std::string::npos || hdr < cut)) cut = hdr;

    if (cut != std::string::npos && (at == std::string::npos || cut < at)) {
        if (cut > 0) out.push_back({ParserEventKind::Content, buf_.substr(0, cut), std::nullopt});
        buf_.erase(0, cut + (cut == end ? kEnd.size() : 0));
        state_ = BlockState::Between;
        return true;
    }
    if (at == std::string::npos) return false;
    open_call(out, strip_sv(std::string_view(buf_).substr(0, at)));
    buf_.erase(0, at + kToolJson.size());
    return true;
}

void Inkling2Parser::open_call(std::vector<ParserEvent>& out, std::string_view name) {
    if (!calls_enabled_) {
        out.push_back({ParserEventKind::Content, std::string(kToolJson), std::nullopt});
        state_ = BlockState::LiteralCall;
        return;
    }
    cur_call_ = ParsedToolCall{generate_call_id(), std::string(name), "{}"};
    state_ = BlockState::Call;
    head_len_ = 0;
    raw_.clear();
    streamed_ = 0;
    started_ = false;
    json_prefix_.reset();
    fed_ = 0;
    maybe_start_call(out);
}

void Inkling2Parser::maybe_start_call(std::vector<ParserEvent>& out) {
    if (started_ || !cur_call_.has_value()) return;
    if (cur_call_->name.empty()) {
        std::string extracted;
        if (!match_json_call_name(raw_, extracted)) return;
        cur_call_->name = std::move(extracted);
    }
    if (!stream_tools_) return;
    started_ = true;
    out.push_back({ParserEventKind::ToolStart, "", *cur_call_});
}

std::optional<std::string_view> Inkling2Parser::args_text() {
    if (head_len_ == 0) {
        const size_t pos = find_json_args_colon(raw_);
        if (pos == std::string_view::npos) return std::nullopt;
        head_len_ = pos;
    }
    return std::string_view(raw_).substr(head_len_);
}

void Inkling2Parser::stream_args(std::vector<ParserEvent>& out) {
    auto args = args_text();
    if (!args.has_value()) return;
    if (args->size() > fed_) {
        json_prefix_.feed(args->substr(fed_));
        fed_ = args->size();
    }
    if (started_ && json_prefix_.safe() > streamed_) {
        out.push_back({ParserEventKind::ToolArgs,
                       std::string(args->substr(streamed_, json_prefix_.safe() - streamed_)),
                       *cur_call_});
        streamed_ = json_prefix_.safe();
    }
}

bool Inkling2Parser::step_call(std::vector<ParserEvent>& out) {
    const size_t end = buf_.find(kEnd);
    static const std::vector<std::string_view> kEndTag = {kEnd};
    const size_t keep = (end != std::string::npos) ? 0 : hold_back_tags(buf_, kEndTag);
    const size_t take_len = (end != std::string::npos) ? end : (buf_.size() - keep);
    const std::string take = buf_.substr(0, take_len);
    if (end != std::string::npos) buf_.erase(0, end + kEnd.size());
    else buf_.erase(0, take_len);

    if (state_ == BlockState::LiteralCall) {
        if (!take.empty()) out.push_back({ParserEventKind::Content, take, std::nullopt});
        if (end != std::string::npos) state_ = BlockState::Between;
        return end != std::string::npos;
    }
    raw_.append(take);
    maybe_start_call(out);
    stream_args(out);
    if (end == std::string::npos) return false;
    end_call(out);
    state_ = BlockState::Between;
    return true;
}

void Inkling2Parser::end_call(std::vector<ParserEvent>& out) {
    JsonDoc doc;
    std::string perr;
    const bool ok = doc.parse(raw_, perr) && doc.root().is_object();
    std::string name;
    if (ok && doc.root().get("name").is_string()) {
        name.assign(doc.root().get("name").as_string());
    }
    if (name.empty() && cur_call_.has_value()) name = cur_call_->name;

    std::string args_json = "{}";
    if (ok && doc.root().get("args").is_object()) {
        args_json.clear();
        doc.root().get("args").dump(args_json, false, false);
    }

    if (name.empty() || ((cur_call_.has_value() && cur_call_->name.empty()) && !ok)) {
        out.push_back({ParserEventKind::Content, std::string(kToolJson) + raw_, std::nullopt});
        cur_call_.reset();
        return;
    }
    cur_call_->name = name;
    cur_call_->arguments_json = args_json;
    if (stream_tools_) {
        if (!started_) {
            started_ = true;
            out.push_back({ParserEventKind::ToolStart, "", *cur_call_});
        }
        if (streamed_ == 0) {
            out.push_back({ParserEventKind::ToolArgs, args_json, *cur_call_});
        }
    }
    out.push_back({ParserEventKind::ToolCall, "", *cur_call_});
    cur_call_.reset();
}

bool Inkling2Parser::call_json_is_whole() const {
    JsonDoc doc;
    std::string perr;
    if (!doc.parse(raw_, perr) || !doc.root().is_object()) return false;
    if (!doc.root().get("args").is_object()) return false;
    JsonView nv = doc.root().get("name");
    if (nv.is_string() && !nv.as_string().empty()) return true;
    return cur_call_.has_value() && !cur_call_->name.empty();
}

std::vector<ParserEvent> Inkling2Parser::feed_blocks(std::string_view delta) {
    buf_.append(delta);
    std::vector<ParserEvent> out;
    for (;;) {
        bool more = false;
        switch (state_) {
            case BlockState::Between: more = step_between(out); break;
            case BlockState::Reasoning: more = step_text(out, ParserEventKind::Reasoning); break;
            case BlockState::Content: more = step_text(out, ParserEventKind::Content); break;
            case BlockState::Name: more = step_name(out); break;
            case BlockState::Call:
            case BlockState::LiteralCall: more = step_call(out); break;
        }
        if (!more) return out;
    }
}

std::vector<ParserEvent> Inkling2Parser::finish_blocks() {
    std::vector<ParserEvent> out;
    if (state_ == BlockState::Call) {
        std::string pending = std::move(buf_);
        buf_.clear();
        if (call_json_is_whole()) {
            maybe_start_call(out);
            stream_args(out);
            end_call(out);
        } else if (stream_tools_ && cur_call_.has_value() && started_) {
            stream_args(out);
            const std::string close = (streamed_ > 0) ? json_prefix_.closer() : std::string("{}");
            if (!close.empty()) {
                out.push_back({ParserEventKind::ToolArgs, close, *cur_call_});
            }
        } else if (cur_call_.has_value() && cur_call_->name.empty() && !started_) {
            out.push_back({ParserEventKind::Content, std::string(kToolJson) + raw_ + pending, std::nullopt});
        }
        cur_call_.reset();
    } else if (state_ == BlockState::Name) {
        if (!strip_sv(buf_).empty()) {
            out.push_back({ParserEventKind::Content, buf_, std::nullopt});
        }
    } else if (!buf_.empty() && buf_ != kHeader) {
        const ParserEventKind kind = (state_ == BlockState::Reasoning) ? ParserEventKind::Reasoning : ParserEventKind::Content;
        if (buf_.starts_with(kHeader)) {
            out.push_back({kind, buf_.substr(kHeader.size()), std::nullopt});
        } else {
            out.push_back({kind, buf_, std::nullopt});
        }
    }
    buf_.clear();
    return out;
}

// ---- XML fallback call parser (_XmlCalls) ----

Inkling2Parser::XmlParseStatus Inkling2Parser::parse_xml(std::string_view s, bool final_flush,
                                                         std::vector<XmlCallItem>& calls_out,
                                                         size_t& consumed_out) const {
    calls_out.clear();
    consumed_out = 0;
    size_t pos = 0;
    std::vector<std::string_view> wrap;
    for (std::string_view tag : {std::string_view("<tool_call>"), std::string_view("<function_calls>")}) {
        if (s.substr(pos).starts_with(tag)) {
            wrap.push_back(tag);
            pos = skip_ws(s, pos + tag.size());
        } else if (tag.starts_with(s.substr(pos))) {
            return final_flush ? XmlParseStatus::No : XmlParseStatus::More;
        }
    }
    for (;;) {
        std::string name;
        size_t mend = 0;
        const int r = match_invoke_open(s.substr(pos), name, mend);
        if (r != 1) {
            if (!calls_out.empty()) {
                if (r == 0 && !final_flush) return XmlParseStatus::More;
                break;
            }
            if (final_flush) return XmlParseStatus::No;
            return (r == 0) ? XmlParseStatus::More : XmlParseStatus::No;
        }
        if (!tools_by_name_.count(name)) return XmlParseStatus::No;
        pos += mend;
        XmlCallItem item;
        item.name = std::move(name);
        for (;;) {
            pos = skip_ws(s, pos);
            constexpr std::string_view kCloseInv = "</invoke>";
            if (s.substr(pos).starts_with(kCloseInv)) {
                pos += kCloseInv.size();
                break;
            }
            if (kCloseInv.starts_with(s.substr(pos))) {
                return final_flush ? XmlParseStatus::No : XmlParseStatus::More;
            }
            std::string pkey, pflag;
            size_t pmend = 0;
            const int pr = match_param_open(s.substr(pos), pkey, pflag, pmend);
            if (pr != 1) {
                return (final_flush || pr < 0) ? XmlParseStatus::No : XmlParseStatus::More;
            }
            const size_t start = pos + pmend;
            size_t at = start;
            constexpr std::string_view kCloseParam = "</parameter>";
            size_t close_i = std::string_view::npos;
            for (;;) {
                const size_t i = s.find(kCloseParam, at);
                if (i == std::string_view::npos) {
                    return final_flush ? XmlParseStatus::No : XmlParseStatus::MoreWaitGt;
                }
                const std::string_view tail = s.substr(skip_ws(s, i + kCloseParam.size()));
                if (tail.starts_with("<parameter ") || tail.starts_with(kCloseInv)) {
                    close_i = i;
                    break;
                }
                if (tail.empty()) {
                    return final_flush ? XmlParseStatus::No : XmlParseStatus::More;
                }
                if (std::string_view("<parameter ").starts_with(tail) || kCloseInv.starts_with(tail)) {
                    return final_flush ? XmlParseStatus::No : XmlParseStatus::More;
                }
                at = i + 1;
            }
            item.params.push_back({std::move(pkey), std::string(s.substr(start, close_i - start)), std::move(pflag)});
            pos = close_i + kCloseParam.size();
        }
        calls_out.push_back(std::move(item));
        pos = skip_ws(s, pos);
        if (pos >= s.size()) {
            if (!final_flush) return XmlParseStatus::More;
            break;
        }
    }
    for (size_t k = wrap.size(); k-- > 0;) {
        std::string close = "</" + std::string(wrap[k].substr(1));
        const std::string_view rest = s.substr(pos);
        if (rest.starts_with(close)) {
            pos = skip_ws(s, pos + close.size());
        } else if (std::string_view(close).starts_with(rest) && !final_flush) {
            return XmlParseStatus::More;
        }
    }
    consumed_out = pos;
    return XmlParseStatus::Call;
}

std::vector<ParserEvent> Inkling2Parser::emit_xml_call(const XmlCallItem& item) const {
    const auto tit = tools_by_name_.find(item.name);
    const std::unordered_map<std::string, ParamSchemaInfo>* props =
        (tit != tools_by_name_.end()) ? &tit->second.param_schemas : nullptr;

    // Build ordered unique key -> encoded JSON value (matching Python dict overwrite order).
    std::vector<std::pair<std::string, std::string>> entries;
    std::unordered_map<std::string, size_t> key_pos;
    for (const auto& p : item.params) {
        std::string val_json;
        if (p.string_flag == "true") {
            append_json_string(val_json, p.value, false);
        } else if (p.string_flag == "false") {
            JsonDoc jd;
            std::string pe;
            if (jd.parse(p.value, pe)) jd.root().dump(val_json, false, false);
            else append_json_string(val_json, p.value, false);
        } else {
            ParamSchemaInfo psi{};
            if (props != nullptr) {
                if (auto pit = props->find(p.key); pit != props->end()) psi = pit->second;
            }
            if (psi.is_string) {
                if (psi.allows_null && strip_sv(p.value) == "null") val_json = "null";
                else append_json_string(val_json, p.value, false);
            } else {
                JsonDoc jd;
                std::string pe;
                if (jd.parse(p.value, pe)) jd.root().dump(val_json, false, false);
                else append_json_string(val_json, p.value, false);
            }
        }
        auto it = key_pos.find(p.key);
        if (it == key_pos.end()) {
            key_pos[p.key] = entries.size();
            entries.emplace_back(p.key, std::move(val_json));
        } else {
            entries[it->second].second = std::move(val_json);
        }
    }

    std::string args_json = "{";
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) args_json.push_back(',');
        append_json_string(args_json, entries[i].first, false);
        args_json.push_back(':');
        args_json.append(entries[i].second);
    }
    args_json.push_back('}');

    ParsedToolCall call{generate_call_id(), item.name, args_json};
    std::vector<ParserEvent> out;
    if (stream_tools_) {
        out.push_back({ParserEventKind::ToolStart, "", call});
        out.push_back({ParserEventKind::ToolArgs, args_json, call});
    }
    out.push_back({ParserEventKind::ToolCall, "", std::move(call)});
    return out;
}

std::vector<ParserEvent> Inkling2Parser::xml_push(std::string_view text, bool final_flush) {
    if (xml_pend_ && xml_wait_gt_ && !final_flush && text.find('>') == std::string_view::npos) {
        xml_buf_.append(text);
        return {};
    }
    xml_buf_.append(text);
    std::vector<ParserEvent> out;

    auto emit_content = [&](std::string_view t) {
        if (!t.empty()) {
            code_tracker_.track(t);
            out.push_back({ParserEventKind::Content, std::string(t), std::nullopt});
        }
    };

    const auto& openers = xml_openers();
    while (!xml_buf_.empty()) {
        if (xml_lead_ && !xml_pend_) {
            const std::string_view ls = lstrip_sv(xml_buf_);
            xml_buf_.erase(0, xml_buf_.size() - ls.size());
            xml_lead_ = xml_buf_.empty();
            if (xml_buf_.empty()) break;
        }
        if (!xml_pend_) {
            size_t best_i = std::string::npos;
            std::string_view best_op;
            for (std::string_view op : openers) {
                const size_t i = xml_buf_.find(op);
                if (i != std::string::npos && (best_i == std::string::npos || i < best_i)) {
                    best_i = i;
                    best_op = op;
                }
            }
            if (best_i == std::string::npos) {
                const size_t hb = hold_back_tags(xml_buf_, openers);
                const std::string_view prefix = std::string_view(xml_buf_).substr(0, xml_buf_.size() - hb);
                const size_t keep = rstrip_sv(prefix).size();
                emit_content(std::string_view(xml_buf_).substr(0, keep));
                xml_buf_.erase(0, keep);
                break;
            }
            auto snap = code_tracker_.snap();
            code_tracker_.track(std::string_view(xml_buf_).substr(0, best_i));
            const bool quoted = code_tracker_.in_code();
            code_tracker_.restore(snap);
            if (quoted) {
                emit_content(std::string_view(xml_buf_).substr(0, best_i + best_op.size()));
                xml_buf_.erase(0, best_i + best_op.size());
                continue;
            }
            const size_t cut = rstrip_sv(std::string_view(xml_buf_).substr(0, best_i)).size();
            emit_content(std::string_view(xml_buf_).substr(0, cut));
            xml_buf_.erase(0, cut);
            xml_pend_ = true;
            xml_wait_gt_ = false;
        }
        const std::string_view body = lstrip_sv(xml_buf_);
        const size_t ws = xml_buf_.size() - body.size();
        std::vector<XmlCallItem> calls;
        size_t consumed = 0;
        const auto st = parse_xml(body, final_flush, calls, consumed);
        if (st == XmlParseStatus::More || st == XmlParseStatus::MoreWaitGt) {
            xml_wait_gt_ = (st == XmlParseStatus::MoreWaitGt);
            break;
        }
        xml_pend_ = false;
        xml_wait_gt_ = false;
        if (st == XmlParseStatus::No) {
            std::string_view matched_op;
            for (std::string_view op : openers) {
                if (body.starts_with(op)) { matched_op = op; break; }
            }
            emit_content(std::string_view(xml_buf_).substr(0, ws + matched_op.size()));
            xml_buf_.erase(0, ws + matched_op.size());
            continue;
        }
        for (const auto& c : calls) {
            auto cevs = emit_xml_call(c);
            for (auto& e : cevs) out.push_back(std::move(e));
        }
        xml_buf_.erase(0, ws + consumed);
        xml_lead_ = true;
        code_tracker_.reset();
    }
    if (final_flush && !xml_buf_.empty()) {
        emit_content(xml_buf_);
        xml_buf_.clear();
        xml_pend_ = false;
        xml_wait_gt_ = false;
    }
    return out;
}

std::vector<ParserEvent> Inkling2Parser::through_xml(std::vector<ParserEvent>&& events, bool final_flush) {
    if (!xml_enabled_) return std::move(events);
    std::vector<ParserEvent> out;
    out.reserve(events.size());
    for (auto& e : events) {
        if (e.kind == ParserEventKind::Content) {
            auto sub = xml_push(e.text, false);
            for (auto& s : sub) out.push_back(std::move(s));
        } else {
            auto flushed = xml_push("", true);
            for (auto& s : flushed) out.push_back(std::move(s));
            out.push_back(std::move(e));
        }
    }
    if (final_flush) {
        auto flushed = xml_push("", true);
        for (auto& s : flushed) out.push_back(std::move(s));
    }
    return out;
}

std::vector<ParserEvent> Inkling2Parser::feed(std::string_view delta) {
    return through_xml(feed_blocks(delta), false);
}

std::vector<ParserEvent> Inkling2Parser::finish() {
    return through_xml(finish_blocks(), true);
}

}  // namespace caldera::http
