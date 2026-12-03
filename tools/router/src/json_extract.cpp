#include "caldera_router/json_extract.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

namespace caldera::router {

namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr int kMaxJsonDepth = 96;

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    std::string str_val; // Also holds raw number literal for Number
    std::vector<JsonValue> arr_val;
    std::vector<std::pair<std::string, JsonValue>> obj_val;

    const JsonValue* find(std::string_view key) const noexcept {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : src_(src) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == src_.size();
    }

private:
    std::string_view src_;
    size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool is_hex(char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static uint32_t hex_val(char c) noexcept {
        if (c >= '0' && c <= '9') return static_cast<uint32_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint32_t>(10 + (c - 'a'));
        return static_cast<uint32_t>(10 + (c - 'A'));
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4 > src_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            if (!is_hex(c)) return false;
            v = (v << 4) | hex_val(c);
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                const char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                }
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(std::string& out) {
        const size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return false;
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        out.assign(src_.substr(start, pos_ - start));
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxJsonDepth) return false;
        skip_ws();
        if (pos_ >= src_.size()) return false;
        const char c = src_[pos_];
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val);
        }
        if (c == '{') {
            out.type = JsonValue::Type::Object;
            ++pos_;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (pos_ < src_.size()) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') return false;
                ++pos_;
                JsonValue val;
                if (!parse_value(val, depth + 1)) return false;
                out.obj_val.emplace_back(std::move(key), std::move(val));
                skip_ws();
                if (pos_ >= src_.size()) return false;
                if (src_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                if (src_[pos_] != ',') return false;
                ++pos_;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonValue::Type::Array;
            ++pos_;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (pos_ < src_.size()) {
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.arr_val.push_back(std::move(elem));
                skip_ws();
                if (pos_ >= src_.size()) return false;
                if (src_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                if (src_[pos_] != ',') return false;
                ++pos_;
            }
            return false;
        }
        if (c == 't' && src_.substr(pos_, 4) == "true") {
            out.type = JsonValue::Type::Bool;
            out.bool_val = true;
            pos_ += 4;
            return true;
        }
        if (c == 'f' && src_.substr(pos_, 5) == "false") {
            out.type = JsonValue::Type::Bool;
            out.bool_val = false;
            pos_ += 5;
            return true;
        }
        if (c == 'n' && src_.substr(pos_, 4) == "null") {
            out.type = JsonValue::Type::Null;
            pos_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.type = JsonValue::Type::Number;
            return parse_number(out.str_val);
        }
        return false;
    }
};

// Matches serve/context_blocks.py _CANONICAL_KEY_PRIORITY and caldera-http-cpp/src/inkling2_template.cpp
int canonical_key_priority(std::string_view k) noexcept {
    if (k == "type") return 0;
    if (k == "name") return 1;
    if (k == "description") return 2;
    if (k == "parameters" || k == "input_schema" || k == "inputSchema") return 3;
    if (k == "function") return 4;
    if (k == "properties") return 5;
    if (k == "items") return 6;
    if (k == "enum") return 7;
    if (k == "required") return 8;
    if (k == "additionalProperties") return 9;
    return 100;
}

void append_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void dump_compact(const JsonValue& v, std::string& out, bool canonical, bool in_properties) {
    switch (v.type) {
        case JsonValue::Type::Null:
            out += "null";
            break;
        case JsonValue::Type::Bool:
            out += (v.bool_val ? "true" : "false");
            break;
        case JsonValue::Type::Number:
            out += v.str_val;
            break;
        case JsonValue::Type::String:
            append_json_string(out, v.str_val);
            break;
        case JsonValue::Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                dump_compact(v.arr_val[i], out, canonical, false);
            }
            out.push_back(']');
            break;
        case JsonValue::Type::Object: {
            out.push_back('{');
            const size_t n = v.obj_val.size();
            if (n > 0) {
                std::vector<size_t> order(n);
                for (size_t i = 0; i < n; ++i) order[i] = i;
                if (canonical) {
                    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        const auto& ka = v.obj_val[a].first;
                        const auto& kb = v.obj_val[b].first;
                        if (in_properties) return ka < kb;
                        const int pa = canonical_key_priority(ka);
                        const int pb = canonical_key_priority(kb);
                        return pa != pb ? (pa < pb) : (ka < kb);
                    });
                }
                bool first = true;
                for (size_t i = 0; i < n; ++i) {
                    // Last-write-wins deduplication when canonicalizing duplicate keys
                    if (canonical && i + 1 < n && v.obj_val[order[i]].first == v.obj_val[order[i + 1]].first) {
                        continue;
                    }
                    if (!first) out.push_back(',');
                    first = false;
                    const auto& kv = v.obj_val[order[i]];
                    append_json_string(out, kv.first);
                    out.push_back(':');
                    const bool child_props = canonical && (!in_properties && kv.first == "properties");
                    dump_compact(kv.second, out, canonical, child_props);
                }
            }
            out.push_back('}');
            break;
        }
    }
}

std::string tool_name_of(const JsonValue& tool) {
    if (tool.type != JsonValue::Type::Object) return {};
    if (const auto* fn = tool.find("function"); fn != nullptr && fn->type == JsonValue::Type::Object) {
        if (const auto* nm = fn->find("name"); nm != nullptr && nm->type == JsonValue::Type::String) {
            return nm->str_val;
        }
    }
    if (const auto* nm = tool.find("name"); nm != nullptr && nm->type == JsonValue::Type::String) {
        return nm->str_val;
    }
    return {};
}

std::string serialize_tools(const JsonValue& tools_arr, bool canonical) {
    if (tools_arr.type != JsonValue::Type::Array) return {};
    if (!canonical) {
        std::string out;
        dump_compact(tools_arr, out, false, false);
        return out;
    }
    struct Entry {
        std::string name;
        std::string canon_json;
    };
    std::vector<Entry> entries;
    entries.reserve(tools_arr.arr_val.size());
    for (const auto& t : tools_arr.arr_val) {
        Entry e;
        e.name = tool_name_of(t);
        dump_compact(t, e.canon_json, true, false);
        entries.push_back(std::move(e));
    }
    std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.name != b.name) return a.name < b.name;
        return a.canon_json < b.canon_json;
    });
    std::string out;
    out.push_back('[');
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += entries[i].canon_json;
    }
    out.push_back(']');
    return out;
}

void append_message_content(const JsonValue& content, std::string& out) {
    if (content.type == JsonValue::Type::String) {
        out += content.str_val;
    } else if (content.type == JsonValue::Type::Array) {
        for (const auto& part : content.arr_val) {
            if (part.type == JsonValue::Type::String) {
                out += part.str_val;
            } else if (part.type == JsonValue::Type::Object) {
                if (const auto* txt = part.find("text"); txt != nullptr && txt->type == JsonValue::Type::String) {
                    out += txt->str_val;
                }
            }
        }
    }
}

std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

} // namespace

uint64_t fnv1a_update(uint64_t h, std::string_view data) noexcept {
    for (unsigned char c : data) {
        h ^= static_cast<uint64_t>(c);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t hash64(std::string_view data) noexcept {
    return splitmix64(fnv1a_update(kFnvOffsetBasis, data));
}

const char* key_source_name(KeySource s) noexcept {
    switch (s) {
        case KeySource::SessionHeader: return "session_header";
        case KeySource::SessionField: return "session_field";
        case KeySource::PrefixBlock0: return "prefix_block0";
        case KeySource::FallbackBody: return "fallback_body";
    }
    return "unknown";
}

std::string canonicalize_tools_json(std::string_view tools_json) {
    JsonParser parser(tools_json);
    JsonValue root;
    if (!parser.parse(root) || root.type != JsonValue::Type::Array) {
        return {};
    }
    return serialize_tools(root, true);
}

RoutingKeyResult extract_routing_key(
    std::string_view request_body,
    std::string_view session_header,
    const KeyExtractOptions& opts) {
    RoutingKeyResult res{};

    // Priority 1: Explicit X-Caldera-Session-Id header
    const std::string_view hdr = trim_sv(session_header);
    if (!hdr.empty()) {
        res.source = KeySource::SessionHeader;
        res.session_id.assign(hdr);
        uint64_t h = kFnvOffsetBasis;
        h = fnv1a_update(h, "session:");
        h = fnv1a_update(h, hdr);
        res.key = splitmix64(h);
        return res;
    }

    JsonParser parser(request_body);
    JsonValue root;
    if (!parser.parse(root) || root.type != JsonValue::Type::Object) {
        res.source = KeySource::FallbackBody;
        const size_t n = std::min(request_body.size(), std::max<size_t>(opts.prefix_window_bytes, 256));
        res.key = hash64(request_body.substr(0, n));
        return res;
    }

    // Priority 2: Explicit JSON session_id (top-level or metadata.session_id)
    if (const auto* sid = root.find("session_id"); sid != nullptr && sid->type == JsonValue::Type::String) {
        const std::string_view sv = trim_sv(sid->str_val);
        if (!sv.empty()) {
            res.source = KeySource::SessionField;
            res.session_id.assign(sv);
            uint64_t h = kFnvOffsetBasis;
            h = fnv1a_update(h, "session:");
            h = fnv1a_update(h, sv);
            res.key = splitmix64(h);
            return res;
        }
    }
    if (const auto* meta = root.find("metadata"); meta != nullptr && meta->type == JsonValue::Type::Object) {
        if (const auto* sid = meta->find("session_id"); sid != nullptr && sid->type == JsonValue::Type::String) {
            const std::string_view sv = trim_sv(sid->str_val);
            if (!sv.empty()) {
                res.source = KeySource::SessionField;
                res.session_id.assign(sv);
                uint64_t h = kFnvOffsetBasis;
                h = fnv1a_update(h, "session:");
                h = fnv1a_update(h, sv);
                res.key = splitmix64(h);
                return res;
            }
        }
    }

    // Priority 3: Block-0 prefix hash (tools + system/developer + first prefix window)
    std::string tools_serialized;
    if (const auto* tools = root.find("tools"); tools != nullptr && tools->type == JsonValue::Type::Array && !tools->arr_val.empty()) {
        res.tools_count = tools->arr_val.size();
        res.canonicalized_tools = opts.canonical_tools;
        tools_serialized = serialize_tools(*tools, opts.canonical_tools);
    }

    std::string system_text;
    if (const auto* sys_top = root.find("system"); sys_top != nullptr) {
        append_message_content(*sys_top, system_text);
    }

    std::string first_user_text;
    if (const auto* msgs = root.find("messages"); msgs != nullptr && msgs->type == JsonValue::Type::Array) {
        for (const auto& m : msgs->arr_val) {
            if (m.type != JsonValue::Type::Object) continue;
            const auto* role = m.find("role");
            const auto* content = m.find("content");
            if (!role || role->type != JsonValue::Type::String || !content) continue;
            if (role->str_val == "system" || role->str_val == "developer") {
                if (!system_text.empty()) system_text.push_back('\n');
                append_message_content(*content, system_text);
            } else if (role->str_val == "user" && first_user_text.empty()) {
                append_message_content(*content, first_user_text);
            }
        }
    }

    // Support /v1/completions `prompt` field
    if (first_user_text.empty()) {
        if (const auto* prompt = root.find("prompt"); prompt != nullptr) {
            if (prompt->type == JsonValue::Type::String) {
                first_user_text = prompt->str_val;
            } else if (prompt->type == JsonValue::Type::Array && !prompt->arr_val.empty() &&
                       prompt->arr_val[0].type == JsonValue::Type::String) {
                first_user_text = prompt->arr_val[0].str_val;
            }
        }
    }

    res.has_system = !system_text.empty();

    const bool has_b0_header = !tools_serialized.empty() || !system_text.empty();
    // Include first prefix window of user/prompt when:
    //   (a) neither tools nor system is present (prompt/user0 IS the prefix), OR
    //   (b) user0 is at least prefix_window_bytes long (indicates a large shared Block-1 document/repo prefix
    //       rather than a short per-agent query appended after shared tools+system).
    std::string_view user_prefix;
    if (opts.prefix_window_bytes > 0 && !first_user_text.empty()) {
        if (!has_b0_header || first_user_text.size() >= opts.prefix_window_bytes) {
            user_prefix = std::string_view(first_user_text).substr(0, std::min(first_user_text.size(), opts.prefix_window_bytes));
            res.used_user_prefix = true;
        }
    }

    if (has_b0_header || !user_prefix.empty()) {
        res.source = KeySource::PrefixBlock0;
        uint64_t h = kFnvOffsetBasis;
        h = fnv1a_update(h, "b0:");
        if (!tools_serialized.empty()) {
            h = fnv1a_update(h, "T:");
            h = fnv1a_update(h, tools_serialized);
        }
        if (!system_text.empty()) {
            h = fnv1a_update(h, "\x1fS:");
            h = fnv1a_update(h, system_text);
        }
        if (!user_prefix.empty()) {
            h = fnv1a_update(h, "\x1fU:");
            h = fnv1a_update(h, user_prefix);
        }
        res.key = splitmix64(h);
        return res;
    }

    res.source = KeySource::FallbackBody;
    res.key = hash64(request_body);
    return res;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    append_json_string(out, s);
    return out;
}

} // namespace caldera::router
