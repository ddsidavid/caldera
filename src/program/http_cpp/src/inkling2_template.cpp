#include "caldera_http/inkling2_template.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace caldera::http {

namespace {

constexpr std::string_view kRoleUser = "<|message_user|>";
constexpr std::string_view kRoleModel = "<|message_model|>";
constexpr std::string_view kRoleSystem = "<|message_system|>";
constexpr std::string_view kRoleTool = "<|message_tool|>";
constexpr std::string_view kContentText = "<|content_text|>";
constexpr std::string_view kContentThinking = "<|content_thinking|>";
constexpr std::string_view kContentImage = "<|content_image|>";
constexpr std::string_view kImagePad = "<|unused_200054|>";
constexpr std::string_view kContentXml = "<|content_xml|>";
constexpr std::string_view kToolJson = "<|content_invoke_tool_json|>";
constexpr std::string_view kEndMessage = "<|end_message|>";
constexpr std::string_view kEndSampling = "<|content_model_end_sampling|>";

constexpr int kPenaltyWindowMax = 4096;
constexpr int kOpenAIMaxStop = 4;

inline std::string trim_ascii(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r' || s[a] == '\v' || s[a] == '\f')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\v' || s[b - 1] == '\f')) --b;
    return std::string(s.data() + a, b - a);
}

inline std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline bool is_media_part_type(std::string_view t) {
    return t == "image_url" || t == "input_image" || t == "image" ||
           t == "video_url" || t == "input_video" || t == "video" ||
           t == "document" || t == "file" || t == "input_file";
}

inline bool is_audio_part_type(std::string_view t) {
    return t == "audio" || t == "input_audio" || t == "audio_url";
}

/// Fast literal-tag scanner using `memchr` on first byte (all standard Inkling/HTML tags start with `<`).
struct LiteralTagScanner {
    std::vector<std::string> tags;           // sorted longest first
    std::vector<uint32_t> by_first[256];
    bool has_first[256] = {};
    int single_first = -1;

    void init(const std::vector<std::string>& raw_tags) {
        tags = raw_tags;
        std::stable_sort(tags.begin(), tags.end(), [](const std::string& a, const std::string& b) {
            return a.size() > b.size();
        });
        tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
        int distinct = 0;
        for (uint32_t i = 0; i < tags.size(); ++i) {
            if (tags[i].empty()) continue;
            uint8_t f = static_cast<uint8_t>(tags[i][0]);
            if (!has_first[f]) {
                has_first[f] = true;
                ++distinct;
                single_first = f;
            }
            by_first[f].push_back(i);
        }
        if (distinct != 1) single_first = -1;
    }

    void scan(std::string_view text, size_t base_offset, std::vector<PlainSpan>& out) const {
        if (text.empty() || tags.empty()) return;
        const size_t n = text.size();
        size_t pos = 0;
        while (pos < n) {
            if (single_first >= 0) {
                const void* found = std::memchr(text.data() + pos, single_first, n - pos);
                if (!found) return;
                pos = static_cast<size_t>(static_cast<const char*>(found) - text.data());
            } else {
                while (pos < n && !has_first[static_cast<uint8_t>(text[pos])]) ++pos;
                if (pos >= n) return;
            }
            bool matched = false;
            const auto& bucket = by_first[static_cast<uint8_t>(text[pos])];
            for (uint32_t idx : bucket) {
                const std::string& tag = tags[idx];
                if (tag.size() <= n - pos && std::memcmp(text.data() + pos, tag.data(), tag.size()) == 0) {
                    const size_t sb = base_offset + pos;
                    const size_t se = sb + tag.size();
                    if (!out.empty() && out.back().end == sb) {
                        out.back().end = se;
                    } else {
                        out.push_back({sb, se});
                    }
                    pos += tag.size();
                    matched = true;
                    break;
                }
            }
            if (!matched) ++pos;
        }
    }
};

const LiteralTagScanner& default_all_scanner() {
    static const LiteralTagScanner sc = [] {
        LiteralTagScanner s;
        s.init(inkling2_literal_tags());
        return s;
    }();
    return sc;
}

const LiteralTagScanner& default_assistant_scanner() {
    static const LiteralTagScanner sc = [] {
        auto all = inkling2_literal_tags();
        std::vector<std::string> filtered;
        for (const auto& t : all) {
            if (t == "<tool_call>" || t == "</tool_call>" || t == "<tool_response>" || t == "</tool_response>") {
                continue;
            }
            filtered.push_back(t);
        }
        LiteralTagScanner s;
        s.init(filtered);
        return s;
    }();
    return sc;
}

void scan_text_with_role_rules(std::string_view text, size_t base_offset, std::string_view role,
                               const LiteralTagScanner& all_sc, const LiteralTagScanner& asst_sc,
                               std::vector<PlainSpan>& out) {
    if (text.empty()) return;
    if (role == "assistant") {
        // An assistant message opening with a whole <think>...</think> block keeps those outer tags unmarked.
        size_t ls = 0;
        while (ls < text.size() && (text[ls] == ' ' || text[ls] == '\t' || text[ls] == '\n' || text[ls] == '\r')) ++ls;
        constexpr std::string_view kOpen = "<think>";
        constexpr std::string_view kClose = "</think>";
        if (text.substr(ls).starts_with(kOpen)) {
            const size_t open_end = ls + kOpen.size();
            const size_t close_pos = text.find(kClose);
            if (close_pos != std::string_view::npos && close_pos >= open_end) {
                asst_sc.scan(text.substr(open_end, close_pos - open_end), base_offset + open_end, out);
                const size_t after = close_pos + kClose.size();
                asst_sc.scan(text.substr(after), base_offset + after, out);
                return;
            }
        }
        asst_sc.scan(text, base_offset, out);
        return;
    }
    if (role == "user") {
        // User message whose whole stripped text is <tool_response>...</tool_response> keeps outer pair unmarked.
        constexpr std::string_view kOpen = "<tool_response>";
        constexpr std::string_view kClose = "</tool_response>";
        size_t a = 0, b = text.size();
        while (a < b && (text[a] == ' ' || text[a] == '\t' || text[a] == '\n' || text[a] == '\r')) ++a;
        while (b > a && (text[b - 1] == ' ' || text[b - 1] == '\t' || text[b - 1] == '\n' || text[b - 1] == '\r')) --b;
        const std::string_view body = text.substr(a, b - a);
        if (body.size() >= kOpen.size() + kClose.size() && body.starts_with(kOpen) && body.ends_with(kClose)) {
            const size_t open_pos = a;
            const size_t open_end = open_pos + kOpen.size();
            const size_t close_pos = b - kClose.size();
            const size_t close_end = b;
            all_sc.scan(text.substr(0, open_pos), base_offset, out);
            all_sc.scan(text.substr(open_end, close_pos - open_end), base_offset + open_end, out);
            all_sc.scan(text.substr(close_end), base_offset + close_end, out);
            return;
        }
    }
    all_sc.scan(text, base_offset, out);
}

// Effort level mapping matching inkling2_chat_template.jinja + serve/frontend.py + serve/models/inkling2.py
bool lookup_template_effort(std::string_view key, double& out) {
    if (key == "none") { out = 0.0; return true; }
    if (key == "minimal") { out = 0.1; return true; }
    if (key == "low") { out = 0.2; return true; }
    if (key == "medium") { out = 0.7; return true; }
    if (key == "high") { out = 0.9; return true; }
    if (key == "xhigh" || key == "max") { out = 0.99; return true; }
    return false;
}

void format_effort_num(double num, std::string& out) {
    if (num == 0.0) {
        out.push_back('0');
        return;
    }
    append_json_double(out, num);
}

void emit_thinking_effort_block(double num, std::string& out) {
    out.append(kRoleSystem);
    out.append(kContentText);
    out.append("Thinking effort level: ");
    format_effort_num(num, out);
    out.append(kEndMessage);
}

int canonical_key_priority(std::string_view k) {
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

bool is_whole_number(JsonView v, int64_t& out) {
    if (v.is_int()) { out = v.as_int(); return true; }
    if (v.is_double()) {
        double d = v.as_double();
        if (std::isfinite(d) && std::floor(d) == d &&
            d >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
            d <= static_cast<double>(std::numeric_limits<int64_t>::max())) {
            out = static_cast<int64_t>(d);
            return true;
        }
    }
    return false;
}

bool is_finite_number(JsonView v, double& out) {
    if (v.is_int()) { out = static_cast<double>(v.as_int()); return true; }
    if (v.is_double()) {
        double d = v.as_double();
        if (std::isfinite(d)) { out = d; return true; }
    }
    return false;
}

bool has_strict_flag(JsonView v) {
    if (v.is_object()) {
        JsonView st = v.get("strict");
        if (st.is_bool() && st.as_bool()) return true;
        if (has_strict_flag(v.get("function"))) return true;
        if (has_strict_flag(v.get("tools"))) return true;
    } else if (v.is_array()) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (has_strict_flag(v.at(i))) return true;
        }
    }
    return false;
}

// Local JSON schema $ref deref for _tool_properties
JsonView deref_schema(JsonView root, JsonView schema) {
    for (int step = 0; step < 32; ++step) {
        if (!schema.is_object()) return schema;
        JsonView ref = schema.get("$ref");
        if (!ref.is_string()) return schema;
        std::string_view rs = ref.as_string();
        if (!rs.starts_with("#/")) return {};
        rs.remove_prefix(2);
        JsonView cur = root;
        while (!rs.empty()) {
            size_t slash = rs.find('/');
            std::string_view part = (slash == std::string_view::npos) ? rs : rs.substr(0, slash);
            if (cur.is_object()) {
                cur = cur.get(part);
            } else if (cur.is_array()) {
                size_t idx = 0;
                auto r = std::from_chars(part.data(), part.data() + part.size(), idx);
                if (r.ec != std::errc{} || r.ptr != part.data() + part.size() || idx >= cur.size()) return {};
                cur = cur.at(idx);
            } else {
                return {};
            }
            if (slash == std::string_view::npos) break;
            rs.remove_prefix(slash + 1);
        }
        schema = cur;
    }
    return schema;
}

ParamSchemaInfo text_kinds_of(JsonView schema) {
    if (!schema.is_object()) return {false, false};
    JsonView en = schema.get("enum");
    if (en.is_array() && en.size() > 0) {
        bool all_str = true;
        for (size_t i = 0; i < en.size(); ++i) {
            if (!en.at(i).is_string()) { all_str = false; break; }
        }
        return {all_str, false};
    }
    JsonView t = schema.get("type");
    if (t.is_string()) {
        std::string_view ts = t.as_string();
        return {ts == "string", ts == "null"};
    }
    if (t.is_array()) {
        bool str = false, nul = false;
        for (size_t i = 0; i < t.size(); ++i) {
            if (t.at(i).is_string()) {
                if (t.at(i).as_string() == "string") str = true;
                if (t.at(i).as_string() == "null") nul = true;
            }
        }
        return {str, nul};
    }
    if (t.valid() || schema.has("enum") || schema.has("const") || schema.has("properties") || schema.has("items")) {
        return {false, false};
    }
    // Check single anyOf/oneOf/allOf union of string & null
    JsonView u;
    int u_count = 0;
    bool is_allof = false;
    for (std::string_view k : {"anyOf", "oneOf", "allOf"}) {
        JsonView v = schema.get(k);
        if (v.is_array()) {
            u = v;
            ++u_count;
            if (k == "allOf") is_allof = true;
        }
    }
    if (u_count != 1 || u.size() == 0 || (is_allof && u.size() != 1)) return {false, false};
    bool str = false, nul = false;
    for (size_t i = 0; i < u.size(); ++i) {
        JsonView b = u.at(i);
        if (!b.is_object()) return {false, false};
        for (std::string_view fk : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"}) {
            if (b.has(fk)) return {false, false};
        }
        JsonView bt = b.get("type");
        if (bt.is_string()) {
            std::string_view ts = bt.as_string();
            if (ts != "string" && ts != "null") return {false, false};
            if (ts == "string") str = true;
            if (ts == "null") nul = true;
        } else if (bt.is_array() && bt.size() > 0) {
            for (size_t j = 0; j < bt.size(); ++j) {
                if (!bt.at(j).is_string()) return {false, false};
                std::string_view ts = bt.at(j).as_string();
                if (ts != "string" && ts != "null") return {false, false};
                if (ts == "string") str = true;
                if (ts == "null") nul = true;
            }
        } else {
            return {false, false};
        }
    }
    return {str, nul};
}

void collect_union_variants(JsonView root, JsonView schema, std::vector<JsonView>& out, int depth) {
    schema = deref_schema(root, schema);
    if (!schema.is_object() || depth > 8) return;
    bool has_union = false;
    for (std::string_view k : {"oneOf", "anyOf"}) {
        JsonView u = schema.get(k);
        if (u.is_array()) {
            has_union = true;
            for (size_t i = 0; i < u.size(); ++i) {
                collect_union_variants(root, u.at(i), out, depth + 1);
            }
        }
    }
    if (!has_union && schema.get("properties").is_object()) {
        out.push_back(schema);
    }
}

/// Emit one tool spec object into `out` in Inkling-2's `sort_keys=true` compact format:
/// `{"description":...,"name":...,"parameters":...,"type":...}`
void emit_tool_spec_json(JsonView tool, std::string& out, bool canonical_keys) {
    JsonView fn = tool.get("function");
    if (!fn.is_object()) fn = tool;
    JsonView desc = fn.get("description");
    JsonView name = fn.get("name");
    JsonView params = fn.get("parameters");
    JsonView type = tool.get("type");

    out.append("{\"description\":");
    if (desc.valid() && !(desc.is_null() || (desc.is_string() && desc.as_string().empty()) || (desc.is_bool() && !desc.as_bool()))) {
        desc.dump(out, true, false);
    } else {
        out.append("\"\"");
    }
    out.append(",\"name\":");
    name.dump(out, true, false);
    out.append(",\"parameters\":");
    if (params.is_object() && params.members_size() > 0) {
        // Note: inkling2_chat_template.jinja calls `tojson(sort_keys=true, separators=(",", ":"))` on the whole specs list!
        // Even if canonical_tools sorted keys in Python dicts, Jinja's `tojson(sort_keys=true)` ALWAYS sorts all keys alphabetically!
        (void)canonical_keys;
        params.dump(out, true, false);
    } else {
        out.append("{}");
    }
    out.append(",\"type\":");
    if (type.is_string() && !type.as_string().empty()) {
        append_json_string(out, type.as_string(), false);
    } else {
        out.append("\"function\"");
    }
    out.push_back('}');
}

/// Render an assistant tool call's arguments object with top-level keys sorted case-sensitively
/// (`args | dictsort(case_sensitive=true)`) and nested values preserving insertion order (`tojson(separators=(",", ":"))`).
void emit_tool_call_args_json(JsonView args, std::string& out) {
    out.push_back('{');
    if (args.is_object() && args.members_size() > 0) {
        const auto* m = args.members_data();
        const size_t cnt = args.members_size();
        std::vector<size_t> order(cnt);
        for (size_t i = 0; i < cnt; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return m[a].key < m[b].key;
        });
        bool first = true;
        for (size_t i = 0; i < cnt; ++i) {
            if (i + 1 < cnt && m[order[i]].key == m[order[i + 1]].key) continue;
            if (!first) out.push_back(',');
            first = false;
            append_json_string(out, m[order[i]].key, false);
            out.push_back(':');
            JsonView(args.doc(), m[order[i]].value_idx).dump(out, false, false);
        }
    }
    out.push_back('}');
}

bool check_response_format(JsonView rf, bool& is_json_fmt, std::string& err) {
    is_json_fmt = false;
    if (!rf.valid() || rf.is_null()) return true;
    if (!rf.is_object()) {
        err = "response_format must be an object";
        return false;
    }
    JsonView kind = rf.get("type");
    if (!kind.is_string()) {
        err = "response_format.type must be text, json_object or json_schema";
        return false;
    }
    std::string_view ks = kind.as_string();
    if (ks == "text") return true;
    if (ks == "json_object") {
        is_json_fmt = true;
        return true;
    }
    if (ks != "json_schema") {
        err = "response_format.type must be text, json_object or json_schema";
        return false;
    }
    JsonView spec = rf.get("json_schema");
    if (!spec.is_object() || !spec.get("schema").is_object()) {
        err = "response_format.json_schema needs a schema object";
        return false;
    }
    JsonView name = spec.get("name");
    if (!name.is_string() || name.as_string().empty()) {
        err = "response_format.json_schema needs a name";
        return false;
    }
    if (spec.has("strict") && !spec.get("strict").is_bool()) {
        err = "response_format.json_schema.strict must be boolean";
        return false;
    }
    JsonView schema = spec.get("schema");
    if (!schema.get("type").is_string() || schema.get("type").as_string() != "object") {
        err = "response_format schema must have type object at its root";
        return false;
    }
    // Verify only local # refs
    std::function<bool(JsonView)> check_refs = [&](JsonView node) -> bool {
        if (node.is_object()) {
            const auto* m = node.members_data();
            for (size_t i = 0; i < node.members_size(); ++i) {
                JsonView val(node.doc(), m[i].value_idx);
                if ((m[i].key == "$ref" || m[i].key == "$dynamicRef") && val.is_string() &&
                    !val.as_string().starts_with("#")) {
                    err = "response_format supports only local schema references (#...)";
                    return false;
                }
                if (!check_refs(val)) return false;
            }
        } else if (node.is_array()) {
            for (size_t i = 0; i < node.size(); ++i) {
                if (!check_refs(node.at(i))) return false;
            }
        }
        return true;
    };
    if (!check_refs(schema)) return false;
    is_json_fmt = true;
    return true;
}

bool parse_and_validate_sampling(JsonView root, const Inkling2TemplateConfig& cfg, SamplingOptions& out, std::string& err) {
    auto num_check = [&](std::string_view key, auto pred, std::string_view expect, double& dst, bool* set_flag = nullptr) -> bool {
        JsonView v = root.get(key);
        if (!v.valid() || v.is_null()) return true;
        double d = 0.0;
        if (!is_finite_number(v, d) || !pred(d)) {
            err = std::string(key) + ": expected " + std::string(expect);
            return false;
        }
        dst = d;
        if (set_flag) *set_flag = true;
        return true;
    };

    if (!num_check("temperature", [](double d) { return d >= 0.0; }, "a number >= 0 (0 = greedy)", out.temperature, &out.temperature_set)) return false;
    if (!num_check("top_p", [](double d) { return d > 0.0 && d <= 1.0; }, "0 < top_p <= 1", out.top_p, &out.top_p_set)) return false;
    if (!num_check("min_p", [](double d) { return d >= 0.0 && d <= 1.0; }, "0 <= min_p <= 1", out.min_p, &out.min_p_set)) return false;

    if (JsonView v = root.get("top_k"); v.valid() && !v.is_null()) {
        int64_t iv = 0;
        if (!is_whole_number(v, iv) || iv < -1) {
            err = "top_k: expected an integer >= 0 (0 or -1 = off: every token)";
            return false;
        }
        out.top_k = static_cast<int>(iv);
        out.top_k_set = true;
    }
    if (!num_check("presence_penalty", [](double) { return true; }, "a number", out.presence_penalty, &out.presence_penalty_set)) return false;
    if (!num_check("frequency_penalty", [](double) { return true; }, "a number", out.frequency_penalty, &out.frequency_penalty_set)) return false;
    if (!num_check("repetition_penalty", [](double d) { return d > 0.0; }, "a number > 0 (1 = off)", out.repetition_penalty, &out.repetition_penalty_set)) return false;

    if (JsonView v = root.get("penalty_last_n"); v.valid() && !v.is_null()) {
        int64_t iv = 0;
        if (!is_whole_number(v, iv) || iv < 0 || iv > kPenaltyWindowMax) {
            err = "penalty_last_n: expected an integer 0..4096 (the engine's penalty window)";
            return false;
        }
        out.penalty_last_n = static_cast<int>(iv);
        out.penalty_last_n_set = true;
    }
    if (JsonView v = root.get("seed"); v.valid() && !v.is_null()) {
        int64_t iv = 0;
        if (!is_whole_number(v, iv)) {
            err = "seed: expected an integer";
            return false;
        }
        out.seed = static_cast<uint64_t>(iv);
        out.seed_set = true;
    }
    if (!num_check("tfs", [](double d) { return d >= 0.0 && d <= 1.0; }, "a number 0..1 (0 or 1 = off)", out.tfs)) return false;
    if (!num_check("typical", [](double d) { return d >= 0.0 && d <= 1.0; }, "a number 0..1 (0 or 1 = off)", out.typical)) return false;
    if (!num_check("top_a", [](double d) { return d >= 0.0 && d <= 1.0; }, "a number 0..1 (0 = off)", out.top_a)) return false;
    if (!num_check("xtc_threshold", [](double d) { return d >= 0.0 && d <= 0.5; }, "a number 0..0.5", out.xtc_threshold)) return false;
    if (!num_check("xtc_probability", [](double d) { return d >= 0.0 && d <= 1.0; }, "a number 0..1 (0 = off)", out.xtc_probability)) return false;
    if (!num_check("dynatemp_min", [](double d) { return d >= 0.0; }, "a number >= 0", out.dynatemp_min)) return false;
    if (!num_check("dynatemp_max", [](double d) { return d >= 0.0; }, "a number >= 0", out.dynatemp_max)) return false;
    if (root.get("dynatemp_min").is_number() && root.get("dynatemp_max").is_number() && out.dynatemp_min > out.dynatemp_max) {
        err = "dynatemp_min must not exceed dynatemp_max";
        return false;
    }
    if (!num_check("dynatemp_exponent", [](double d) { return d >= 0.0; }, "a number >= 0", out.dynatemp_exponent)) return false;
    if (!num_check("smoothing_factor", [](double d) { return d >= 0.0; }, "a number >= 0 (0 = off)", out.smoothing_factor)) return false;
    if (!num_check("smoothing_curve", [](double) { return true; }, "a number", out.smoothing_curve)) return false;

    if (JsonView rd = root.get("relaxed_drafting"); rd.valid() && !rd.is_null()) {
        if (rd.is_bool() && !rd.as_bool()) {
            out.relaxed_drafting = 0.0;
            out.relaxed_drafting_set = true;
        } else {
            double d = 0.0;
            if (!is_finite_number(rd, d) || d < 0.0 || d > 1.0) {
                err = "relaxed_drafting: expected false or a number 0..1";
                return false;
            }
            out.relaxed_drafting = d;
            out.relaxed_drafting_set = true;
        }
    }
    if (JsonView esp = root.get("experimental_speed_projection"); esp.is_bool()) {
        out.cvec = esp.as_bool() ? 1 : 0;
        out.cvec_set = true;
    }
    if (JsonView m = root.get("mirostat"); m.valid() && !m.is_null()) {
        double d = 0.0;
        if (is_finite_number(m, d) && d > 0.0) {
            err = "mirostat: not supported";
            return false;
        }
    }
    // Check samplers_order / sampler_order
    JsonView order = root.get("samplers_order");
    if (!order.valid() || order.is_null()) order = root.get("sampler_order");
    if (order.valid() && !order.is_null()) {
        static constexpr const char* kKcpp[7] = {"top_k", "top_a", "top_p", "tfs", "typical", "temp", "rep_pen"};
        static constexpr const char* kDef[7] = {"rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"};
        bool ok = false;
        if (order.is_array() && order.size() == 7) {
            bool all_int = true, all_str = true;
            for (size_t i = 0; i < 7; ++i) {
                if (!order.at(i).is_int()) all_int = false;
                if (!order.at(i).is_string()) all_str = false;
            }
            if (all_int) {
                ok = true;
                for (size_t i = 0; i < 7; ++i) {
                    int64_t idx = order.at(i).as_int();
                    if (idx < 0 || idx > 6 || std::string_view(kKcpp[idx]) != kDef[i]) { ok = false; break; }
                }
            } else if (all_str) {
                ok = true;
                for (size_t i = 0; i < 7; ++i) {
                    if (order.at(i).as_string() != kDef[i]) { ok = false; break; }
                }
            }
        }
        if (!ok) {
            err = "samplers_order: only the default order (koboldcpp's [6,0,1,3,4,2,5] = rep_pen,top_k,top_a,tfs,typical,top_p,temp) is supported";
            return false;
        }
    }

    // Check --more-samplers requirement
    std::vector<std::string_view> more_on;
    if (out.tfs > 0.0 && out.tfs < 1.0) more_on.push_back("tfs");
    if (out.typical > 0.0 && out.typical < 1.0) more_on.push_back("typical");
    if (out.top_a > 0.0) more_on.push_back("top_a");
    if (out.xtc_probability > 0.0) more_on.push_back("xtc_probability");
    if (root.get("dynatemp_min").is_number() && root.get("dynatemp_max").is_number() && out.dynatemp_min != out.dynatemp_max) {
        more_on.push_back("dynatemp_min");
    }
    if (out.smoothing_factor > 0.0) more_on.push_back("smoothing_factor");
    out.has_more_samplers = !more_on.empty();
    if (out.has_more_samplers && !cfg.more_samplers) {
        std::string names;
        for (size_t i = 0; i < more_on.size(); ++i) {
            if (i) names += ", ";
            names += more_on[i];
        }
        err = names + ": start the server with --more-samplers on";
        return false;
    }

    // Stop strings
    if (JsonView st = root.get("stop"); st.valid() && !st.is_null()) {
        if (st.is_string()) {
            if (!st.as_string().empty()) out.stop_sequences.emplace_back(st.as_string());
        } else if (st.is_array()) {
            if (st.size() > static_cast<size_t>(kOpenAIMaxStop)) {
                err = "stop takes at most 4 strings";
                return false;
            }
            for (size_t i = 0; i < st.size(); ++i) {
                if (!st.at(i).is_string()) {
                    err = "stop must be a string or a list of strings";
                    return false;
                }
                if (!st.at(i).as_string().empty()) out.stop_sequences.emplace_back(st.at(i).as_string());
            }
        } else {
            err = "stop must be a string or a list of strings";
            return false;
        }
    }

    // Stream & return_progress
    if (JsonView sv = root.get("stream"); sv.valid() && !sv.is_null()) {
        out.stream = sv.is_bool() ? sv.as_bool() : (sv.is_int() ? sv.as_int() != 0 : true);
    }
    if (JsonView rp = root.get("return_progress"); rp.valid() && !rp.is_null()) {
        if (!rp.is_bool()) {
            err = "return_progress: expected a boolean";
            return false;
        }
        out.return_progress = rp.as_bool() && out.stream;
    }

    return true;
}

bool parse_request_grammar(JsonView root, const Inkling2TemplateConfig& cfg, bool has_tools,
                           std::optional<std::string>& out_grammar, std::string& err) {
    JsonView g = root.get("grammar");
    JsonView gs = root.get("grammar_schema");
    const bool has_g = g.valid() && !g.is_null();
    const bool has_gs = gs.valid() && !gs.is_null();
    if (!has_g && !has_gs) return true;
    if (!cfg.gbnf_grammar || !cfg.grammar_engine) {
        err = "grammar, grammar_schema: start the server with --gbnf-grammar on";
        return false;
    }
    if (has_tools) {
        err = "grammar, grammar_schema: a request cannot hold both tools and a grammar";
        return false;
    }
    if (has_g) {
        if (!g.is_string() || trim_ascii(g.as_string()).empty()) {
            err = "grammar: a GBNF string";
            return false;
        }
        std::string j = "{\"kind\":\"gbnf\",\"bnf\":";
        append_json_string(j, g.as_string(), false);
        j.push_back('}');
        out_grammar = std::move(j);
        return true;
    }
    // grammar_schema: object or JSON string holding object
    JsonDoc parsed_schema;
    JsonView schema_view = gs;
    if (gs.is_string()) {
        std::string pe;
        if (!parsed_schema.parse(gs.as_string(), pe) || !parsed_schema.root().is_object()) {
            err = "grammar_schema: a JSON object, or a string holding one";
            return false;
        }
        schema_view = parsed_schema.root();
    } else if (!gs.is_object()) {
        err = "grammar_schema: a JSON object, or a string holding one";
        return false;
    }
    std::string j = "{\"kind\":\"json_schema\",\"schema\":";
    schema_view.dump(j, false, false);
    j.push_back('}');
    out_grammar = std::move(j);
    return true;
}

}  // namespace

// ---- Public helpers ----

const std::vector<std::string_view>& inkling2_own_tokens() {
    static const std::vector<std::string_view> kOwn = {
        "<|endoftext|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_image|>",
        "<|content_model_end_sampling|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "<|content_tool_error|>",
        "<|content_xml|>",
        "<|begin_of_text|>",
        "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>",
        "<|unused_200054|>",
    };
    return kOwn;
}

std::vector<std::string> inkling2_literal_tags(const std::vector<std::string>& extra_controls) {
    std::vector<std::string> tags = {
        "<think>", "</think>",
        "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>",
        "</tool_call>", "<tool_call>", "<tool_response>", "</tool_response>",
    };
    for (auto sv : inkling2_own_tokens()) tags.emplace_back(sv);
    for (const auto& c : extra_controls) {
        if (!c.empty()) tags.push_back(c);
    }
    std::stable_sort(tags.begin(), tags.end(), [](const std::string& a, const std::string& b) {
        return a.size() > b.size();
    });
    tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
    return tags;
}

std::string inkling2_forced_opening(const std::optional<std::string>& name) {
    if (!name.has_value()) return std::string(kRoleModel);
    std::string out;
    out.reserve(kRoleModel.size() + name->size() * 2 + kToolJson.size() + 24);
    out.append(kRoleModel);
    out.append(*name);
    out.append(kToolJson);
    out.append("{\"name\":");
    append_json_string(out, *name, false);
    out.append(",\"args\":");
    return out;
}

std::unordered_map<std::string, ParamSchemaInfo> extract_tool_param_schemas(JsonView tool_obj) {
    std::unordered_map<std::string, ParamSchemaInfo> out;
    if (!tool_obj.is_object()) return out;
    JsonView fn = tool_obj.get("function");
    if (!fn.is_object()) fn = tool_obj;
    JsonView params = fn.get("parameters");
    if (!params.is_object()) return out;
    JsonView props = params.get("properties");
    if (props.is_object() && props.members_size() > 0) {
        const auto* m = props.members_data();
        for (size_t i = 0; i < props.members_size(); ++i) {
            JsonView pv = deref_schema(params, JsonView(props.doc(), m[i].value_idx));
            out[std::string(m[i].key)] = text_kinds_of(pv);
        }
        return out;
    }
    std::vector<JsonView> variants;
    collect_union_variants(params, params, variants, 0);
    for (JsonView v : variants) {
        JsonView vp = v.get("properties");
        if (!vp.is_object()) continue;
        const auto* m = vp.members_data();
        for (size_t i = 0; i < vp.members_size(); ++i) {
            JsonView pv = deref_schema(params, JsonView(vp.doc(), m[i].value_idx));
            auto info = text_kinds_of(pv);
            auto it = out.find(std::string(m[i].key));
            if (it == out.end()) {
                out.emplace(std::string(m[i].key), info);
            } else {
                // Conservative merge across union variants
                it->second.is_string = it->second.is_string || info.is_string;
                it->second.allows_null = it->second.allows_null || info.allows_null;
            }
        }
    }
    return out;
}

void dump_canonical_schema(JsonView v, std::string& out, bool in_properties) {
    if (v.is_object()) {
        out.push_back('{');
        const auto* m = v.members_data();
        const size_t cnt = v.members_size();
        if (cnt > 0) {
            std::vector<size_t> order(cnt);
            for (size_t i = 0; i < cnt; ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (in_properties) return m[a].key < m[b].key;
                const int pa = canonical_key_priority(m[a].key);
                const int pb = canonical_key_priority(m[b].key);
                return pa != pb ? (pa < pb) : (m[a].key < m[b].key);
            });
            bool first = true;
            for (size_t i = 0; i < cnt; ++i) {
                if (i + 1 < cnt && m[order[i]].key == m[order[i + 1]].key) continue;
                if (!first) out.push_back(',');
                first = false;
                append_json_string(out, m[order[i]].key, false);
                out.push_back(':');
                const bool child_props = (!in_properties && m[order[i]].key == "properties");
                dump_canonical_schema(JsonView(v.doc(), m[order[i]].value_idx), out, child_props);
            }
        }
        out.push_back('}');
    } else if (v.is_array()) {
        out.push_back('[');
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out.push_back(',');
            dump_canonical_schema(v.at(i), out, false);
        }
        out.push_back(']');
    } else {
        v.dump(out, false, false);
    }
}

// ---- RawToolsCache ----

std::shared_ptr<const CachedToolsEntry> RawToolsCache::find(std::string_view raw_tools, bool canonical) const {
    if (raw_tools.size() < 256) return nullptr;
    Key k{fast_hash128(raw_tools), raw_tools.size(), canonical};
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = map_.find(k);
    if (it != map_.end() && it->second->second->raw_json == raw_tools) {
        return it->second->second;
    }
    return nullptr;
}

void RawToolsCache::put(bool canonical, std::shared_ptr<const CachedToolsEntry> entry) {
    if (!entry || entry->raw_json.size() < 256) return;
    Key k{entry->hash, entry->raw_json.size(), canonical};
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (auto it = map_.find(k); it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        it->second->second = std::move(entry);
        return;
    }
    while (lru_.size() >= max_entries_) {
        map_.erase(lru_.back().first);
        lru_.pop_back();
    }
    lru_.emplace_front(k, std::move(entry));
    map_[k] = lru_.begin();
}

void RawToolsCache::clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    lru_.clear();
    map_.clear();
}

// ---- McpGuardRuntime & MCP Guard Helpers (parity with serve/mcp_guard.py) ----

namespace {

constexpr std::string_view kInterventionOpen = "[MCP GUARD: DUPLICATE CALL INTERVENTION]";
constexpr std::string_view kInterventionClose = "[/MCP GUARD]";

bool is_slice_param_key(std::string_view key) noexcept {
    std::string low;
    low.reserve(key.size());
    for (char c : key) {
        low.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    static constexpr std::string_view kKeys[] = {
        "offset", "limit", "start", "end", "start_line", "end_line", "line_start", "line_end",
        "max_chars", "max_length", "length", "chars", "bytes", "cursor", "page", "chunk", "top"
    };
    for (auto k : kKeys) {
        if (low == k) return true;
    }
    return false;
}

std::pair<std::string, bool> normalize_tool_result_text_ex(std::string_view value, int max_unwraps = 3) {
    std::string cur(value);
    bool changed = false;
    for (int iter = 0; iter < max_unwraps; ++iter) {
        std::string_view sv = cur;
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' || sv.front() == '\r')) {
            sv.remove_prefix(1);
        }
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' || sv.back() == '\r')) {
            sv.remove_suffix(1);
        }
        if (sv.size() < 2 || sv.front() != '"' || sv.back() != '"') break;
        JsonDoc d;
        std::string pe;
        if (!d.parse(sv, pe) || !d.root().is_string()) break;
        cur.assign(d.root().as_string());
        changed = true;
    }
    return {std::move(cur), changed};
}

std::string strip_guard_intervention(std::string_view text) {
    if (text.find(kInterventionOpen) == std::string_view::npos) {
        return std::string(text);
    }
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t open_at = text.find(kInterventionOpen, pos);
        if (open_at == std::string_view::npos) {
            out.append(text.substr(pos));
            break;
        }
        // Also strip preceding '\n'* matching `r"\n*" + re.escape(INTERVENTION_OPEN) + r".*?" + re.escape(INTERVENTION_CLOSE)`
        size_t close_at = text.find(kInterventionClose, open_at + kInterventionOpen.size());
        if (close_at == std::string_view::npos) {
            out.append(text.substr(pos));
            break;
        }
        size_t nl_start = open_at;
        while (nl_start > pos && text[nl_start - 1] == '\n') --nl_start;
        out.append(text.substr(pos, nl_start - pos));
        pos = close_at + kInterventionClose.size();
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t' || out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    return out;
}

std::string build_mcp_intervention_text(std::string_view tool_name,
                                        const std::vector<std::string>& slice_keys,
                                        int repeat_count,
                                        std::string_view triple_hash) {
    std::string diagnosis = "Tool '" + std::string(tool_name) + "' was called " +
                            std::to_string(repeat_count) +
                            " times with identical arguments and returned an unchanged result.";
    std::string action0;
    if (!slice_keys.empty()) {
        std::string keys_str;
        for (size_t i = 0; i < slice_keys.size(); ++i) {
            if (i > 0) keys_str += ", ";
            keys_str += slice_keys[i];
        }
        action0 = "Adjust pagination/slice parameters (" + keys_str +
                  ") \xe2\x80\x94 e.g., advance offset or increase limit \xe2\x80\x94 instead of re-reading the exact same slice.";
    } else {
        action0 = "Change the tool parameters (target, query, offset, or filter) if you need different data; "
                  "do not repeat the identical call.";
    }
    std::string out;
    out.reserve(512);
    out.append(kInterventionOpen);
    out.append("\ntool=");
    out.append(tool_name);
    out.append(" repeat_count=");
    out.append(std::to_string(repeat_count));
    out.append(" call_hash=");
    out.append(triple_hash.substr(0, std::min<size_t>(12, triple_hash.size())));
    out.append("\ndiagnosis: ");
    out.append(diagnosis);
    out.append("\nnext_actions:\n- ");
    out.append(action0);
    out.append("\n- Consult your Block-2 working-state tool ledger and prior tool output already in context.");
    out.append("\n- Advance to the next build/implementation step (define schema/views/roles, edit code, or verify).\n");
    out.append(kInterventionClose);
    return out;
}

}  // namespace

void McpGuardRuntime::record_canonical_tools(std::string_view fingerprint, size_t tool_count) {
    std::lock_guard<std::mutex> lk(mu_);
    touched_ = true;
    ++canonical_tools_applied_;
    last_tools_fingerprint_.assign(fingerprint);
    has_last_tools_fingerprint_ = true;
    last_tools_count_ = tool_count;
}

void McpGuardRuntime::record_scan(uint64_t normalized_count, uint64_t triggered_count,
                                  std::string_view session_id,
                                  const std::vector<std::pair<std::string, McpCallState>>& session_states,
                                  size_t spans_count) {
    std::lock_guard<std::mutex> lk(mu_);
    touched_ = true;
    ++requests_processed_;
    results_normalized_ += normalized_count;
    duplicates_intercepted_ += triggered_count;
    if (!session_id.empty() && spans_count > 0) {
        std::string sid(session_id);
        if (auto it = sessions_map_.find(sid); it != sessions_map_.end()) {
            sessions_lru_.splice(sessions_lru_.begin(), sessions_lru_, it->second);
            it->second->second = session_states;
        } else {
            while (sessions_lru_.size() >= max_sessions_) {
                sessions_map_.erase(sessions_lru_.back().first);
                sessions_lru_.pop_back();
            }
            sessions_lru_.emplace_front(sid, session_states);
            sessions_map_[std::move(sid)] = sessions_lru_.begin();
        }
        tracker_calls_recorded_ += spans_count;
        tracker_duplicates_intercepted_ += triggered_count;
    }
}

McpGuardRuntime::Stats McpGuardRuntime::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s;
    s.requests_processed = requests_processed_;
    s.canonical_tools_applied = canonical_tools_applied_;
    s.last_tools_fingerprint = last_tools_fingerprint_;
    s.has_last_tools_fingerprint = has_last_tools_fingerprint_;
    s.last_tools_count = last_tools_count_;
    s.results_normalized = results_normalized_;
    s.duplicates_intercepted = duplicates_intercepted_;
    s.max_repeats = max_repeats_;
    s.active_sessions = sessions_lru_.size();
    s.tracker_calls_recorded = tracker_calls_recorded_;
    s.tracker_duplicates_intercepted = tracker_duplicates_intercepted_;
    return s;
}

// ---- StableToolOrder ----

std::vector<size_t> StableToolOrder::order_indices(const std::vector<std::string>& names) {
    std::vector<size_t> identity(names.size());
    for (size_t i = 0; i < names.size(); ++i) identity[i] = i;
    if (names.size() < 2) return identity;
    std::unordered_set<std::string> have(names.begin(), names.end());
    if (have.size() != names.size()) return identity;

    std::vector<std::string> result;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const std::vector<std::string>* best = nullptr;
        size_t best_shared = 0;
        for (const auto& ord : orders_) {  // front = most recent
            size_t shared = 0;
            for (const auto& s : ord) {
                if (have.count(s)) ++shared;
            }
            if (shared > best_shared) {
                best_shared = shared;
                best = &ord;
            }
        }
        if (best == nullptr || best_shared * 2 < names.size()) {
            result = names;
        } else {
            std::unordered_set<std::string> known(best->begin(), best->end());
            result.reserve(names.size());
            for (const auto& s : *best) {
                if (have.count(s)) result.push_back(s);
            }
            for (const auto& s : names) {
                if (!known.count(s)) result.push_back(s);
            }
        }
        for (auto it = orders_.begin(); it != orders_.end(); ++it) {
            if (*it == result) {
                orders_.erase(it);
                break;
            }
        }
        orders_.push_front(result);
        while (orders_.size() > max_orders_) orders_.pop_back();
    }
    if (result == names) return identity;
    std::unordered_map<std::string, size_t> pos;
    pos.reserve(result.size() * 2);
    for (size_t i = 0; i < result.size(); ++i) pos[result[i]] = i;
    std::sort(identity.begin(), identity.end(), [&](size_t a, size_t b) {
        return pos[names[a]] < pos[names[b]];
    });
    return identity;
}

void StableToolOrder::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    orders_.clear();
}

// ---- Direct Jinja-equivalent Inkling-2 renderer ----

bool render_inkling2_direct(JsonView messages, JsonView tools, JsonView kwargs,
                            std::string& out_text, std::vector<PlainSpan>* out_spans,
                            std::string& err,
                            const std::vector<std::string>& extra_controls) {
    out_text.clear();
    if (out_spans) out_spans->clear();

    // Resolve reasoning effort (template_kwargs + effort_level semantics)
    double effort_num = 0.9;
    if (kwargs.is_object()) {
        JsonView et = kwargs.get("enable_thinking");
        if (et.is_bool() && !et.as_bool()) {
            effort_num = 0.0;
        } else {
            JsonView re = kwargs.get("reasoning_effort");
            if (re.valid() && !re.is_null()) {
                if (re.is_string()) {
                    std::string key = trim_ascii(re.as_string());
                    if (!lookup_template_effort(key, effort_num)) {
                        err = "Unknown reasoning_effort: " + std::string(re.as_string());
                        return false;
                    }
                } else if (re.is_number()) {
                    effort_num = re.as_double();
                } else {
                    err = "Unknown reasoning_effort";
                    return false;
                }
                if (effort_num < 0.0 || effort_num > 0.99) {
                    err = "reasoning_effort must be in [0.0, 0.99]";
                    return false;
                }
            }
        }
    }

    LiteralTagScanner custom_all, custom_asst;
    const LiteralTagScanner* all_sc = &default_all_scanner();
    const LiteralTagScanner* asst_sc = &default_assistant_scanner();
    if (!extra_controls.empty()) {
        auto all = inkling2_literal_tags(extra_controls);
        custom_all.init(all);
        std::vector<std::string> filtered;
        for (const auto& t : all) {
            if (t != "<tool_call>" && t != "</tool_call>" && t != "<tool_response>" && t != "</tool_response>") {
                filtered.push_back(t);
            }
        }
        custom_asst.init(filtered);
        all_sc = &custom_all;
        asst_sc = &custom_asst;
    }

    // 1. Tool declarations block
    if (tools.is_array() && tools.size() > 0) {
        out_text.append(kRoleSystem);
        out_text.append("tool_declare");
        out_text.append(kContentXml);
        const size_t body_start = out_text.size();
        out_text.push_back('[');
        for (size_t i = 0; i < tools.size(); ++i) {
            if (i > 0) out_text.push_back(',');
            emit_tool_spec_json(tools.at(i), out_text, false);
        }
        out_text.push_back(']');
        if (out_spans) {
            all_sc->scan(std::string_view(out_text).substr(body_start), body_start, *out_spans);
        }
        out_text.append(kEndMessage);
    }

    // 2. Messages loop (matches inkling2_chat_template.jinja + Inkling2._Renderer)
    if (!messages.is_array()) {
        err = "messages must be a list";
        return false;
    }

    bool effort_emitted = false;
    std::vector<JsonView> prev_asst_calls;
    size_t tool_result_idx = 0;

    for (size_t i = 0; i < messages.size(); ++i) {
        JsonView m = messages.at(i);
        if (!m.is_object()) { err = "each message must be an object"; return false; }
        JsonView rv = m.get("role");
        if (!rv.is_string()) { err = "message missing role"; return false; }
        std::string_view role = rv.as_string();
        std::string_view rtok_base;
        if (role == "user") rtok_base = kRoleUser;
        else if (role == "assistant") rtok_base = kRoleModel;
        else if (role == "system") rtok_base = kRoleSystem;
        else if (role == "tool") rtok_base = kRoleTool;
        else {
            err = "Unknown message role: " + std::string(role);
            return false;
        }

        if (!effort_emitted && role != "system") {
            emit_thinking_effort_block(effort_num, out_text);
            effort_emitted = true;
        }

        // Compute message header (role token + optional tool/assistant name)
        std::string rtok(rtok_base);
        std::string_view header_name;
        if (role == "tool") {
            JsonView mn = m.get("name");
            JsonView tcid = m.get("tool_call_id");
            if (mn.is_string() && !mn.as_string().empty()) {
                header_name = mn.as_string();
            } else if (tcid.is_string() && !tcid.as_string().empty()) {
                std::string_view want_id = tcid.as_string();
                bool matched_id = false;
                for (size_t p = 0; p < messages.size() && !matched_id; ++p) {
                    JsonView pm = messages.at(p);
                    if (pm.get("role").as_string() == "assistant" && pm.get("tool_calls").is_array()) {
                        JsonView ptcs = pm.get("tool_calls");
                        for (size_t k = 0; k < ptcs.size(); ++k) {
                            JsonView tc = ptcs.at(k);
                            if (tc.get("id").is_string() && tc.get("id").as_string() == want_id) {
                                JsonView fn = tc.get("function");
                                if (fn.is_object() && fn.get("name").is_string()) {
                                    header_name = fn.get("name").as_string();
                                    matched_id = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if (tool_result_idx < prev_asst_calls.size()) {
                JsonView fn = prev_asst_calls[tool_result_idx].get("function");
                if (fn.is_object() && fn.get("name").is_string()) {
                    header_name = fn.get("name").as_string();
                }
            }
            if (!header_name.empty()) {
                const size_t ns = rtok.size();
                rtok.append(header_name);
                (void)ns;
            }
            ++tool_result_idx;
        } else {
            prev_asst_calls.clear();
            tool_result_idx = 0;
            if (role == "assistant") {
                JsonView tcs = m.get("tool_calls");
                if (tcs.is_array()) {
                    for (size_t k = 0; k < tcs.size(); ++k) prev_asst_calls.push_back(tcs.at(k));
                }
                JsonView mn = m.get("name");
                if (mn.is_string() && !mn.as_string().empty()) {
                    header_name = mn.as_string();
                    rtok.append(header_name);
                }
            }
        }

        auto emit_header = [&]() {
            out_text.append(rtok_base);
            if (rtok.size() > rtok_base.size()) {
                const size_t name_off = out_text.size();
                std::string_view suffix(rtok.data() + rtok_base.size(), rtok.size() - rtok_base.size());
                out_text.append(suffix);
                if (out_spans) {
                    (role == "assistant" ? asst_sc : all_sc)->scan(suffix, name_off, *out_spans);
                }
            }
        };

        // reasoning_content
        JsonView rc = m.get("reasoning_content");
        const bool has_rc = (role == "assistant" && rc.is_string() && !rc.as_string().empty());
        if (has_rc) {
            emit_header();
            out_text.append(kContentThinking);
            const size_t off = out_text.size();
            out_text.append(rc.as_string());
            if (out_spans) asst_sc->scan(rc.as_string(), off, *out_spans);
            out_text.append(kEndMessage);
        }

        // content
        JsonView tcs = m.get("tool_calls");
        const bool has_tcs = (role == "assistant" && tcs.is_array() && tcs.size() > 0);
        JsonView content = m.get("content");
        if (content.is_string()) {
            std::string_view cs = content.as_string();
            if (!cs.empty() || !(role == "assistant" && (has_tcs || has_rc))) {
                emit_header();
                out_text.append(kContentText);
                const size_t off = out_text.size();
                out_text.append(cs);
                if (out_spans) scan_text_with_role_rules(cs, off, role, *all_sc, *asst_sc, *out_spans);
                out_text.append(kEndMessage);
            }
        } else if (content.is_array() && content.size() > 0) {
            for (size_t p = 0; p < content.size(); ++p) {
                JsonView part = content.at(p);
                if (part.is_string()) {
                    emit_header();
                    out_text.append(kContentText);
                    const size_t off = out_text.size();
                    out_text.append(part.as_string());
                    if (out_spans) scan_text_with_role_rules(part.as_string(), off, role, *all_sc, *asst_sc, *out_spans);
                    out_text.append(kEndMessage);
                } else if (part.is_object()) {
                    JsonView pt = part.get("type");
                    std::string_view pts = pt.is_string() ? pt.as_string() : std::string_view();
                    if (!pt.valid() || pt.is_null() || pts == "text" || pts == "input_text") {
                        JsonView txt = part.get("text");
                        std::string_view ts = txt.is_string() ? txt.as_string() : std::string_view();
                        emit_header();
                        out_text.append(kContentText);
                        const size_t off = out_text.size();
                        out_text.append(ts);
                        if (out_spans) scan_text_with_role_rules(ts, off, role, *all_sc, *asst_sc, *out_spans);
                        out_text.append(kEndMessage);
                    } else if (pts == "image" || pts == "input_image" || pts == "image_url") {
                        if (role != "user" && role != "tool") {
                            err = "Image content is only supported for user and tool messages";
                            return false;
                        }
                        emit_header();
                        out_text.append(kContentImage);
                        out_text.append(kImagePad);
                        out_text.append(kEndMessage);
                    } else if (is_audio_part_type(pts)) {
                        err = "Inkling 2 does not accept audio input";
                        return false;
                    } else {
                        err = "Unsupported content part type: " + std::string(pts);
                        return false;
                    }
                }
            }
        }

        // tool_calls
        if (has_tcs) {
            for (size_t k = 0; k < tcs.size(); ++k) {
                JsonView tc = tcs.at(k);
                JsonView fn = tc.get("function");
                if (!fn.is_object() || !fn.get("name").is_string()) {
                    err = "tool call function name must be a string";
                    return false;
                }
                std::string_view fn_name = fn.get("name").as_string();
                if (!header_name.empty() && header_name != fn_name) {
                    err = "assistant name " + std::string(header_name) + " does not match its tool call " + std::string(fn_name);
                    return false;
                }
                JsonView args = fn.get("arguments");
                if (args.is_string()) {
                    err = "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream";
                    return false;
                }
                if (args.valid() && !args.is_null() && !args.is_object()) {
                    err = "tool call arguments must be an object";
                    return false;
                }
                out_text.append(kRoleModel);
                const size_t name_off = out_text.size();
                out_text.append(fn_name);
                if (out_spans) asst_sc->scan(fn_name, name_off, *out_spans);
                out_text.append(kToolJson);
                const size_t payload_off = out_text.size();
                out_text.append("{\"name\":");
                append_json_string(out_text, fn_name, false);
                out_text.append(",\"args\":");
                if (args.is_object()) emit_tool_call_args_json(args, out_text);
                else out_text.append("{}");
                out_text.push_back('}');
                if (out_spans) {
                    asst_sc->scan(std::string_view(out_text).substr(payload_off), payload_off, *out_spans);
                }
                out_text.append(kEndMessage);
            }
        }

        if (role == "assistant") {
            out_text.append(kEndSampling);
        }
    }

    if (!effort_emitted) {
        emit_thinking_effort_block(effort_num, out_text);
    }
    return true;
}

// ---- Full OpenAI /v1/chat/completions Fast Path ----

namespace {

struct NormToolCall {
    std::string name;
    std::string call_id;
    std::string args_json;  // Already rendered with top-level sorted keys, nested insertion order!
};

struct NormMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string call_id;    // For role=="tool" during reordering
    std::string tool_name;  // Resolved from matching assistant call
    std::vector<NormToolCall> tool_calls;
};

bool normalize_tool_choice(JsonView tc, std::string& kind, std::optional<std::string>& name, std::string& err) {
    if (!tc.valid() || tc.is_null()) {
        kind = "auto";
        return true;
    }
    if (tc.is_string()) {
        std::string_view s = tc.as_string();
        if (s == "auto" || s == "none" || s == "required") {
            kind = std::string(s);
            return true;
        }
    } else if (tc.is_object()) {
        JsonView tv = tc.get("type");
        if (tv.is_string()) {
            std::string_view ts = tv.as_string();
            if (ts == "auto" || ts == "none") {
                kind = std::string(ts);
                return true;
            }
            if (ts == "any" || ts == "required") {
                kind = "required";
                return true;
            }
            if (ts == "function" || ts == "tool" || ts == "custom") {
                JsonView fn = tc.get("function");
                JsonView nv = fn.is_object() ? fn.get("name") : JsonView{};
                if (!nv.is_string() || nv.as_string().empty()) nv = tc.get("name");
                if (nv.is_string() && !nv.as_string().empty()) {
                    JsonView ns = tc.get("namespace");
                    if (ns.is_string() && !ns.as_string().empty()) {
                        name = std::string(ns.as_string()) + "." + std::string(nv.as_string());
                    } else {
                        name = std::string(nv.as_string());
                    }
                    kind = "named";
                    return true;
                }
                err = "tool_choice: a named choice needs the tool's name";
                return false;
            }
        }
    }
    err = "tool_choice: unsupported value; use auto, none, required (Anthropic: any) or a named tool";
    return false;
}

bool resolve_effort_value(JsonView val, bool& enable_thinking, std::optional<double>& effort_num, std::string& err) {
    if (!val.valid() || val.is_null()) return true;
    if (val.is_string() && val.as_string().empty()) return true;
    if (val.is_bool()) {
        if (!val.as_bool()) {
            enable_thinking = false;
            effort_num = 0.0;
            return true;
        }
        err = "unknown reasoning effort";
        return false;
    }
    std::string raw;
    if (val.is_string()) {
        raw = lower_ascii(trim_ascii(val.as_string()));
    } else if (val.is_int()) {
        raw = std::to_string(val.as_int());
    } else {
        err = "unknown reasoning effort: use none, low, medium, high or max";
        return false;
    }
    // Check integer 1..100
    bool all_digits = !raw.empty() && std::all_of(raw.begin(), raw.end(), [](char c) { return c >= '0' && c <= '9'; });
    if (all_digits) {
        int n = 0;
        auto r = std::from_chars(raw.data(), raw.data() + raw.size(), n);
        if (r.ec == std::errc{} && n >= 1 && n <= 100) {
            effort_num = std::min(static_cast<double>(n) / 100.0, 0.99);
            return true;
        }
    }
    if (raw == "none" || raw == "off" || raw == "disabled" || raw == "false" || raw == "no_think") {
        enable_thinking = false;
        effort_num = 0.0;
        return true;
    }
    if (raw == "minimal") { effort_num = 0.1; return true; }
    if (raw == "low") { effort_num = 0.2; return true; }
    if (raw == "medium") { effort_num = 0.7; return true; }
    if (raw == "high") { effort_num = 0.9; return true; }
    if (raw == "xhigh" || raw == "max" || raw == "maximum") { effort_num = 0.99; return true; }
    err = "unknown reasoning effort '" + raw + "': use none, low, medium, high or max";
    return false;
}

}  // namespace

bool prepare_openai_chat_request(const JsonDoc& doc,
                                 const Inkling2TemplateConfig& cfg,
                                 RawToolsCache* tools_cache,
                                 StableToolOrder* tool_order,
                                 RenderedPrompt& out_prompt,
                                 SamplingOptions& out_sampling,
                                 bool& needs_python_fallback,
                                 std::string& err,
                                 bool split_cached_tools) {
    needs_python_fallback = false;
    out_prompt = {};
    out_sampling = {};

    JsonView root = doc.root();
    if (!root.is_object()) {
        err = "send a JSON object";
        return false;
    }

    // Check features delegated to Python fallback
    if ((root.has("logprobs") && !root.get("logprobs").is_null() && !(root.get("logprobs").is_bool() && !root.get("logprobs").as_bool())) ||
        (root.has("top_logprobs") && !root.get("top_logprobs").is_null()) ||
        (root.has("logit_bias") && !root.get("logit_bias").is_null())) {
        needs_python_fallback = true;
        return false;
    }

    // 1. Validate & normalize messages
    JsonView raw_msgs = root.get("messages");
    JsonDoc parsed_msgs_doc;
    if (raw_msgs.is_string()) {
        std::string pe;
        if (!parsed_msgs_doc.parse(raw_msgs.as_string(), pe)) {
            err = "messages must be a list of objects (a string was sent that is not JSON)";
            return false;
        }
        raw_msgs = parsed_msgs_doc.root();
    }
    if (!raw_msgs.valid() || raw_msgs.is_null()) {
        // Empty messages list allowed by openai_to_messages
    } else if (!raw_msgs.is_array()) {
        err = "messages must be a list of objects";
        return false;
    }

    std::vector<NormMessage> msgs;
    const size_t n_msgs = raw_msgs.is_array() ? raw_msgs.size() : 0;
    msgs.reserve(n_msgs);
    size_t est_text_bytes = 256;

    for (size_t i = 0; i < n_msgs; ++i) {
        JsonView m = raw_msgs.at(i);
        if (!m.is_object()) {
            err = "messages must be a list of objects";
            return false;
        }
        JsonView rv = m.get("role");
        if (!rv.is_string() || rv.as_string().empty()) {
            err = "each message must have a string role";
            return false;
        }
        NormMessage nm;
        nm.role = std::string(rv.as_string());
        if (nm.role == "developer") nm.role = "system";
        if (nm.role == "system" && i > 0) nm.role = "user";  // _late_system_to_user

        JsonView content = m.get("content");
        if (content.is_string()) {
            nm.content.assign(content.as_string());
            est_text_bytes += nm.content.size() + 64;
        } else if (content.is_null() || !content.valid()) {
            // empty string
        } else if (content.is_array() || content.is_object()) {
            const size_t np = content.is_array() ? content.size() : 1;
            for (size_t p = 0; p < np; ++p) {
                JsonView part = content.is_array() ? content.at(p) : content;
                if (!part.is_object()) continue;
                JsonView pt = part.get("type");
                std::string_view pts = pt.is_string() ? pt.as_string() : std::string_view();
                if (is_media_part_type(pts)) {
                    needs_python_fallback = true;
                    return false;
                }
                if (is_audio_part_type(pts)) {
                    err = "Inkling 2 does not accept audio input";
                    return false;
                }
                if (!pt.valid() || pt.is_null() || pts == "text" || pts == "input_text") {
                    JsonView tx = part.get("text");
                    if (tx.valid() && !tx.is_null()) {
                        if (!tx.is_string()) {
                            err = "content text must be a string";
                            return false;
                        }
                        nm.content.append(tx.as_string());
                    }
                }
            }
            est_text_bytes += nm.content.size() + 64;
        } else {
            err = "content must be a string, list, or object";
            return false;
        }

        if (nm.role == "tool") {
            JsonView tcid = m.get("tool_call_id");
            if (tcid.is_string()) nm.call_id.assign(tcid.as_string());
        }
        JsonView rc = m.get("reasoning_content");
        if (rc.valid() && !rc.is_null()) {
            if (!rc.is_string()) {
                err = "reasoning_content must be a string";
                return false;
            }
            if (!rc.as_string().empty()) {
                nm.reasoning_content.assign(rc.as_string());
                est_text_bytes += nm.reasoning_content.size() + 64;
            }
        }
        JsonView tcs = m.get("tool_calls");
        if (tcs.valid() && !tcs.is_null()) {
            JsonDoc parsed_tcs;
            if (tcs.is_string()) {
                std::string pe;
                if (!parsed_tcs.parse(tcs.as_string(), pe) || !parsed_tcs.root().is_array()) {
                    err = "tool_calls must be a list of objects";
                    return false;
                }
                tcs = parsed_tcs.root();
            }
            if (!tcs.is_array()) {
                err = "tool_calls must be a list of objects";
                return false;
            }
            for (size_t k = 0; k < tcs.size(); ++k) {
                JsonView c = tcs.at(k);
                if (!c.is_object()) { err = "tool_calls must be a list of objects"; return false; }
                JsonView fn = c.get("function");
                if (!fn.valid()) fn = c;
                if (!fn.is_object()) {
                    err = "tool_calls must be a list of objects (each with a \"function\" object)";
                    return false;
                }
                JsonView fn_name = fn.get("name");
                if (!fn_name.is_string() || fn_name.as_string().empty()) {
                    err = "each tool call must have a string name";
                    return false;
                }
                NormToolCall ntc;
                ntc.name.assign(fn_name.as_string());
                if (c.get("id").is_string()) ntc.call_id.assign(c.get("id").as_string());

                JsonView args = fn.get("arguments");
                JsonDoc parsed_args;
                if (args.is_string()) {
                    std::string trimmed = trim_ascii(args.as_string());
                    if (trimmed.empty()) {
                        ntc.args_json = "{}";
                    } else {
                        std::string pe;
                        if (!parsed_args.parse(args.as_string(), pe)) {
                            err = "tool call arguments is not valid JSON: " + pe;
                            return false;
                        }
                        JsonView av = parsed_args.root();
                        if (av.is_object()) {
                            emit_tool_call_args_json(av, ntc.args_json);
                        } else {
                            ntc.args_json = "{\"arguments\":";
                            av.dump(ntc.args_json, false, false);
                            ntc.args_json.push_back('}');
                        }
                    }
                } else if (!args.valid() || args.is_null()) {
                    ntc.args_json = "{}";
                } else if (args.is_object()) {
                    emit_tool_call_args_json(args, ntc.args_json);
                } else {
                    ntc.args_json = "{\"arguments\":";
                    args.dump(ntc.args_json, false, false);
                    ntc.args_json.push_back('}');
                }
                est_text_bytes += ntc.name.size() * 2 + ntc.args_json.size() + 64;
                nm.tool_calls.push_back(std::move(ntc));
            }
        }
        msgs.push_back(std::move(nm));
    }

    // _order_chat_tool_results: reorder complete unambiguous runs of role=="tool" to match assistant call order
    for (size_t i = 0; i < msgs.size();) {
        if (msgs[i].role != "tool") { ++i; continue; }
        size_t j = i + 1;
        while (j < msgs.size() && msgs[j].role == "tool") ++j;
        if (i > 0 && msgs[i - 1].role == "assistant" && msgs[i - 1].tool_calls.size() == (j - i)) {
            const auto& calls = msgs[i - 1].tool_calls;
            std::unordered_map<std::string, size_t> rank;
            bool ok = true;
            for (size_t k = 0; k < calls.size(); ++k) {
                if (calls[k].call_id.empty() || !rank.emplace(calls[k].call_id, k).second) { ok = false; break; }
            }
            if (ok) {
                std::unordered_set<std::string> seen_res;
                for (size_t k = i; k < j; ++k) {
                    if (msgs[k].call_id.empty() || !rank.count(msgs[k].call_id) || !seen_res.insert(msgs[k].call_id).second) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                std::sort(msgs.begin() + static_cast<std::ptrdiff_t>(i),
                          msgs.begin() + static_cast<std::ptrdiff_t>(j),
                          [&](const NormMessage& a, const NormMessage& b) {
                              return rank[a.call_id] < rank[b.call_id];
                          });
            }
        }
        i = j;
    }

    // Opt-in MCP Guard (`--mcp-guard` / `CALDERA_MCP_GUARD`): literal tool-result unwrapping + duplicate-call breaker
    if (cfg.mcp_guard) {
        uint64_t normalized_count = 0;
        for (auto& m : msgs) {
            if (m.role == "tool") {
                auto [norm_txt, changed] = normalize_tool_result_text_ex(m.content, 3);
                if (changed) {
                    m.content = std::move(norm_txt);
                    ++normalized_count;
                }
            }
        }
        const int max_repeats = cfg.guard_runtime ? cfg.guard_runtime->max_repeats() : 2;
        std::unordered_map<std::string, size_t> state_idx;
        std::vector<std::pair<std::string, McpCallState>> state_list;
        uint64_t triggered_count = 0;
        size_t spans_count = 0;

        for (size_t i = 0; i < msgs.size();) {
            if (msgs[i].role != "assistant" || msgs[i].tool_calls.empty()) {
                ++i;
                continue;
            }
            const auto& calls = msgs[i].tool_calls;
            size_t j = i + 1;
            while (j < msgs.size() && msgs[j].role == "tool") ++j;
            for (size_t pos = 0; pos < (j - (i + 1)) && pos < calls.size(); ++pos) {
                ++spans_count;
                const auto& call = calls[pos];
                auto& tmsg = msgs[i + 1 + pos];

                JsonDoc adoc;
                std::string ape;
                std::string canon_args;
                std::vector<std::string> slice_keys;
                if (adoc.parse(call.args_json, ape) && adoc.root().is_object()) {
                    dump_canonical_schema(adoc.root(), canon_args);
                    const auto* m = adoc.root().members_data();
                    for (size_t mk = 0; mk < adoc.root().members_size(); ++mk) {
                        if (is_slice_param_key(m[mk].key)) {
                            slice_keys.emplace_back(m[mk].key);
                        }
                    }
                    std::sort(slice_keys.begin(), slice_keys.end());
                } else {
                    canon_args = "{}";
                }

                std::string call_key_in;
                call_key_in.reserve(call.name.size() + 1 + canon_args.size());
                call_key_in.append(call.name);
                call_key_in.push_back('\0');
                call_key_in.append(canon_args);
                const std::string call_key = sha256_hex(call_key_in);

                const auto [unwrapped_res, _unused_ch] = normalize_tool_result_text_ex(tmsg.content, 3);
                (void)_unused_ch;
                const std::string clean_res = strip_guard_intervention(unwrapped_res);
                const std::string result_digest = sha256_hex(clean_res);

                std::string triple_in;
                triple_in.reserve(call_key_in.size() + 1 + result_digest.size());
                triple_in.append(call_key_in);
                triple_in.push_back('\0');
                triple_in.append(result_digest);
                const std::string triple_hash = sha256_hex(triple_in);

                McpCallState* st = nullptr;
                if (auto it = state_idx.find(call_key); it != state_idx.end()) {
                    st = &state_list[it->second].second;
                    st->total_calls += 1;
                    if (st->last_result_digest == result_digest) {
                        st->repeat_count += 1;
                    } else {
                        st->last_result_digest = result_digest;
                        st->repeat_count = 1;
                    }
                    st->last_triple_hash = triple_hash;
                } else {
                    state_idx[call_key] = state_list.size();
                    state_list.push_back({call_key, McpCallState{result_digest, 1, 1, triple_hash}});
                    st = &state_list.back().second;
                }

                if (st->repeat_count >= max_repeats) {
                    ++triggered_count;
                    if (tmsg.content.find(kInterventionOpen) == std::string::npos) {
                        const std::string note = build_mcp_intervention_text(
                            call.name, slice_keys, st->repeat_count, triple_hash);
                        if (tmsg.content.empty()) {
                            tmsg.content = note;
                        } else {
                            tmsg.content.append("\n\n");
                            tmsg.content.append(note);
                        }
                        est_text_bytes += note.size() + 4;
                    }
                }
            }
            i = j;
        }

        if (cfg.guard_runtime != nullptr) {
            cfg.guard_runtime->record_scan(normalized_count, triggered_count, cfg.session_id, state_list, spans_count);
        }
    }

    // Resolve tool result names from preceding assistant calls (Inkling2._Renderer)
    {
        const std::vector<NormToolCall>* last_calls = nullptr;
        size_t tool_idx = 0;
        for (auto& m : msgs) {
            if (m.role == "tool") {
                if (last_calls && tool_idx < last_calls->size()) {
                    m.tool_name = (*last_calls)[tool_idx].name;
                }
                ++tool_idx;
            } else {
                last_calls = (m.role == "assistant") ? &m.tool_calls : nullptr;
                tool_idx = 0;
            }
        }
    }

    // 2. Tools + RawToolsCache fast path
    std::string tc_kind;
    std::optional<std::string> tc_name;
    if (!normalize_tool_choice(root.get("tool_choice"), tc_kind, tc_name, err)) return false;

    std::shared_ptr<const CachedToolsEntry> cached_tools;
    std::string local_tools_rendered;
    std::vector<PlainSpan> local_tools_spans;
    std::vector<ToolMeta> all_tool_metas;
    std::string grammar_tools_json;
    bool tools_has_strict = false;

    LiteralTagScanner custom_all, custom_asst;
    const LiteralTagScanner* all_sc = &default_all_scanner();
    const LiteralTagScanner* asst_sc = &default_assistant_scanner();
    if (!cfg.extra_control_tokens.empty()) {
        auto all = inkling2_literal_tags(cfg.extra_control_tokens);
        custom_all.init(all);
        std::vector<std::string> filtered;
        for (const auto& t : all) {
            if (t != "<tool_call>" && t != "</tool_call>" && t != "<tool_response>" && t != "</tool_response>") {
                filtered.push_back(t);
            }
        }
        custom_asst.init(filtered);
        all_sc = &custom_all;
        asst_sc = &custom_asst;
    }

    if (doc.tools_skipped() && tools_cache != nullptr) {
        cached_tools = tools_cache->find(doc.tools_raw_slice(), cfg.canonical_tools);
    } else if (tools_cache != nullptr && !doc.tools_raw_slice().empty()) {
        cached_tools = tools_cache->find(doc.tools_raw_slice(), cfg.canonical_tools);
    }

    if (cached_tools != nullptr) {
        all_tool_metas = cached_tools->tool_metas;
        tools_has_strict = cached_tools->has_strict;
        grammar_tools_json = cached_tools->grammar_tools_json;
        if (cfg.canonical_tools && cfg.guard_runtime != nullptr && !all_tool_metas.empty() &&
            !cached_tools->canonical_fingerprint.empty()) {
            cfg.guard_runtime->record_canonical_tools(cached_tools->canonical_fingerprint, all_tool_metas.size());
        }
    } else if (root.has("tools") && !root.get("tools").is_null()) {
        JsonView raw_tools = root.get("tools");
        JsonDoc parsed_tools_doc;
        if (raw_tools.is_string()) {
            std::string pe;
            if (!parsed_tools_doc.parse(raw_tools.as_string(), pe)) {
                err = "tools must be a list of tool objects";
                return false;
            }
            raw_tools = parsed_tools_doc.root();
        }
        if (!raw_tools.is_array()) {
            err = "tools must be a list of tool objects";
            return false;
        }
        const size_t nt = raw_tools.size();
        if (nt > 0) {
            tools_has_strict = has_strict_flag(raw_tools);
            std::vector<std::string> names;
            std::vector<JsonView> unwrapped_fns;
            names.reserve(nt);
            unwrapped_fns.reserve(nt);
            for (size_t i = 0; i < nt; ++i) {
                JsonView t = raw_tools.at(i);
                if (!t.is_object()) { err = "tools must be a list of tool objects"; return false; }
                JsonView fn = (t.get("type").is_string() && t.get("type").as_string() == "function" && t.get("function").is_object())
                                  ? t.get("function")
                                  : t;
                JsonView nv = fn.get("name");
                if (!nv.is_string() || nv.as_string().empty()) {
                    err = "tools[" + std::to_string(i) + "] has no name";
                    return false;
                }
                JsonView params = fn.get("parameters");
                if (params.valid() && !params.is_null() && !params.is_object()) {
                    err = "tools[" + std::to_string(i) + "] (" + std::string(nv.as_string()) + "): \"parameters\" must be an object";
                    return false;
                }
                names.emplace_back(nv.as_string());
                unwrapped_fns.push_back(fn);
            }

            std::vector<size_t> order(nt);
            std::vector<std::pair<std::string, std::string>> canon_keys;
            std::string canonical_fp;
            if (cfg.canonical_tools) {
                canon_keys.resize(nt);
                for (size_t i = 0; i < nt; ++i) {
                    order[i] = i;
                    canon_keys[i].first = names[i];
                    dump_canonical_schema(unwrapped_fns[i], canon_keys[i].second);
                }
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return canon_keys[a] < canon_keys[b];
                });
                std::string full_canon_json;
                full_canon_json.push_back('[');
                for (size_t k = 0; k < nt; ++k) {
                    if (k > 0) full_canon_json.push_back(',');
                    full_canon_json.append(canon_keys[order[k]].second);
                }
                full_canon_json.push_back(']');
                canonical_fp = sha256_hex(full_canon_json);
                if (cfg.guard_runtime != nullptr) {
                    cfg.guard_runtime->record_canonical_tools(canonical_fp, nt);
                }
            } else if (tool_order != nullptr) {
                order = tool_order->order_indices(names);
            } else {
                for (size_t i = 0; i < nt; ++i) order[i] = i;
            }

            all_tool_metas.reserve(nt);
            local_tools_rendered.reserve(nt * 256 + 128);
            local_tools_rendered.append(kRoleSystem);
            local_tools_rendered.append("tool_declare");
            local_tools_rendered.append(kContentXml);
            const size_t body_off = local_tools_rendered.size();
            local_tools_rendered.push_back('[');
            grammar_tools_json.push_back('[');

            for (size_t k = 0; k < nt; ++k) {
                const size_t orig_idx = order[k];
                JsonView t = raw_tools.at(orig_idx);
                if (k > 0) {
                    local_tools_rendered.push_back(',');
                    grammar_tools_json.push_back(',');
                }
                emit_tool_spec_json(t, local_tools_rendered, cfg.canonical_tools);
                if (cfg.canonical_tools) {
                    JsonView ufn = unwrapped_fns[orig_idx];
                    if (ufn.get("type").is_string() && ufn.get("type").as_string() == "function" && ufn.get("function").is_object()) {
                        grammar_tools_json.append(canon_keys[orig_idx].second);
                    } else {
                        grammar_tools_json.append("{\"type\":\"function\",\"function\":");
                        grammar_tools_json.append(canon_keys[orig_idx].second);
                        grammar_tools_json.push_back('}');
                    }
                } else if (t.get("type").is_string() && t.get("type").as_string() == "function" && t.get("function").is_object()) {
                    t.dump(grammar_tools_json, false, false);
                } else {
                    grammar_tools_json.append("{\"type\":\"function\",\"function\":");
                    t.dump(grammar_tools_json, false, false);
                    grammar_tools_json.push_back('}');
                }
                ToolMeta meta;
                meta.name = names[orig_idx];
                meta.param_schemas = extract_tool_param_schemas(t);
                all_tool_metas.push_back(std::move(meta));
            }
            local_tools_rendered.push_back(']');
            grammar_tools_json.push_back(']');
            all_sc->scan(std::string_view(local_tools_rendered).substr(body_off), body_off, local_tools_spans);
            local_tools_rendered.append(kEndMessage);

            // Populate RawToolsCache if raw slice is substantial (>= 256 bytes)
            if (tools_cache != nullptr && doc.tools_raw_slice().size() >= 256) {
                auto entry = std::make_shared<CachedToolsEntry>();
                entry->hash = fast_hash128(doc.tools_raw_slice());
                entry->raw_json.assign(doc.tools_raw_slice());
                entry->rendered_prefix = local_tools_rendered;
                entry->plain_spans = local_tools_spans;
                entry->tool_metas = all_tool_metas;
                entry->grammar_tools_json = grammar_tools_json;
                entry->canonical_fingerprint = std::move(canonical_fp);
                entry->has_strict = tools_has_strict;
                tools_cache->put(cfg.canonical_tools, entry);
                cached_tools = std::move(entry);
            }
        }
    }

    // Apply forced_call logic (tool_choice == "none" hides all tools!)
    bool offer_tools = !all_tool_metas.empty() && (tc_kind != "none");
    std::string forced;
    if (tc_kind == "required") {
        if (all_tool_metas.empty()) {
            err = "tool_choice: required needs at least one tool in the request";
            return false;
        }
        if (all_tool_metas.size() == 1) {
            forced = inkling2_forced_opening(all_tool_metas[0].name);
        } else {
            forced = inkling2_forced_opening(std::nullopt);
        }
    } else if (tc_kind == "named") {
        bool found = false;
        for (const auto& tm : all_tool_metas) {
            if (tm.name == *tc_name) { found = true; break; }
        }
        if (!found) {
            err = "tool_choice: the request has no tool named '" + *tc_name + "'";
            return false;
        }
        forced = inkling2_forced_opening(tc_name);
    }

    // 3. Validate response_format, sampling, max_tokens, reasoning_budget, grammar
    bool has_json_format = false;
    if (!check_response_format(root.get("response_format"), has_json_format, err)) return false;
    if (has_json_format) {
        JsonView rf = root.get("response_format");
        bool strict = (rf.get("type").as_string() == "json_schema" &&
                       rf.get("json_schema").get("strict").is_bool() &&
                       rf.get("json_schema").get("strict").as_bool());
        if (!cfg.grammar_enabled && !strict) {
            err = "response_format json_schema and json_object (structured output) need grammar enabled on this server";
            return false;
        }
    }

    if (!parse_and_validate_sampling(root, cfg, out_sampling, err)) return false;

    // Validate max_completion_tokens / max_tokens
    int64_t picked_max = 0;
    for (std::string_view k : {"max_completion_tokens", "max_tokens"}) {
        JsonView v = root.get(k);
        if (!v.valid() || v.is_null()) continue;
        if (!v.is_int()) {
            err = std::string(k) + ": expected an integer";
            return false;
        }
        int64_t iv = v.as_int();
        if (iv < -1) {
            err = std::string(k) + ": expected an integer >= -1";
            return false;
        }
        if (picked_max == 0 && iv != 0) picked_max = iv;
    }
    out_sampling.max_new = picked_max;

    // Reasoning effort + thinking switch precedence (exact match to openai_to_messages)
    bool enable_thinking = true;
    std::optional<double> effort_num;

    // 3a. reasoning_budget
    if (JsonView rb = root.get("reasoning_budget"); rb.valid() && !rb.is_null()) {
        int64_t iv = 0;
        if (!is_whole_number(rb, iv)) {
            err = "reasoning_budget: expected a whole number (0 = off, -1 = unbounded)";
            return false;
        }
        out_sampling.reasoning_budget_explicit = true;
        if (iv == 0) {
            enable_thinking = false;
            effort_num = 0.0;
        } else if (iv < 0) {
            effort_num = 0.99;
        } else {
            effort_num = (iv <= 2048) ? 0.2 : (iv <= 8192) ? 0.7 : 0.9;
            out_sampling.reasoning_budget = iv;
        }
    }
    for (std::string_view bk : {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
        if (JsonView v = root.get(bk); v.valid() && !v.is_null()) {
            int64_t iv = 0;
            if (!is_whole_number(v, iv)) {
                err = std::string(bk) + ": expected a whole number (0 = none)";
                return false;
            }
            out_sampling.reasoning_budget_explicit = true;
            if (iv > 0 && out_sampling.reasoning_budget == 0) out_sampling.reasoning_budget = iv;
        }
    }

    // 3b. reasoning_effort / reasoning.effort
    JsonView reasoning = root.get("reasoning");
    JsonView re_val = root.get("reasoning_effort");
    if ((!re_val.valid() || re_val.is_null() || (re_val.is_string() && re_val.as_string().empty())) && reasoning.is_object()) {
        re_val = reasoning.get("effort");
    }
    if (!resolve_effort_value(re_val, enable_thinking, effort_num, err)) return false;

    if (reasoning.is_object() && reasoning.get("enabled").is_bool() && !reasoning.get("enabled").as_bool()) {
        enable_thinking = false;
    }
    if (root.get("enable_thinking").is_bool() && !root.get("enable_thinking").as_bool()) {
        enable_thinking = false;
    }

    // 3c. chat_template_kwargs
    JsonView ctk = root.get("chat_template_kwargs");
    if (ctk.valid() && !ctk.is_null()) {
        if (!ctk.is_object()) {
            err = "chat_template_kwargs must be an object";
            return false;
        }
        if (ctk.has("reasoning_effort")) {
            if (!resolve_effort_value(ctk.get("reasoning_effort"), enable_thinking, effort_num, err)) return false;
        }
        if (ctk.has("enable_thinking")) {
            JsonView et = ctk.get("enable_thinking");
            bool truthy = !(et.is_null() || (et.is_bool() && !et.as_bool()) || (et.is_int() && et.as_int() == 0) ||
                            (et.is_string() && et.as_string().empty()));
            if (!truthy) enable_thinking = false;
        }
        if (ctk.has("preserve_reasoning") && !ctk.get("preserve_reasoning").is_null() && !ctk.get("preserve_reasoning").is_bool()) {
            err = "preserve_reasoning: expected true or false";
            return false;
        }
    }
    if (!enable_thinking) {
        effort_num = 0.0;
    } else if (!effort_num.has_value() && !cfg.default_reasoning_effort.empty()) {
        double def_num = 0.9;
        if (lookup_template_effort(cfg.default_reasoning_effort, def_num)) {
            effort_num = def_num;
            if (def_num == 0.0) enable_thinking = false;
        }
    }
    const double final_effort = effort_num.value_or(0.9);

    // 3d. Grammar resolution
    std::optional<std::string> explicit_grammar;
    if (!parse_request_grammar(root, cfg, offer_tools, explicit_grammar, err)) return false;
    if (explicit_grammar.has_value()) {
        out_sampling.grammar_json = *explicit_grammar;
    } else if (cfg.grammar_engine) {
        if (has_json_format && offer_tools && tc_kind == "auto") {
            JsonView rf = root.get("response_format");
            std::string g = "{\"kind\":";
            if (rf.get("type").as_string() == "json_schema") {
                g += "\"json_schema\",\"schema\":";
                rf.get("json_schema").get("schema").dump(g, false, false);
            } else {
                g += "\"json_object\"";
            }
            g += ",\"tools\":" + grammar_tools_json;
            if (!enable_thinking) g += ",\"think\":false";
            g.push_back('}');
            out_sampling.grammar_json = std::move(g);
        } else if (offer_tools && (cfg.grammar_enabled || tools_has_strict)) {
            std::string g = "{\"kind\":\"tools\",\"tools\":" + grammar_tools_json + ",\"tool_choice\":";
            JsonView tc = root.get("tool_choice");
            if (!tc.valid() || tc.is_null()) {
                g += "\"auto\"";
            } else if (tc_kind == "named") {
                g += "{\"type\":\"function\",\"function\":{\"name\":";
                append_json_string(g, *tc_name, false);
                g += "}}";
            } else {
                tc.dump(g, false, false);
            }
            if (!enable_thinking) g += ",\"think\":false";
            g.push_back('}');
            out_sampling.grammar_json = std::move(g);
        } else if (has_json_format) {
            JsonView rf = root.get("response_format");
            std::string g = "{\"kind\":";
            if (rf.get("type").as_string() == "json_schema") {
                g += "\"json_schema\",\"schema\":";
                rf.get("json_schema").get("schema").dump(g, false, false);
            } else {
                g += "\"json_object\"";
            }
            if (!enable_thinking) g += ",\"think\":false";
            g.push_back('}');
            out_sampling.grammar_json = std::move(g);
        } else if (!enable_thinking) {
            out_sampling.grammar_json = std::string("{\"kind\":\"text\",\"calls\":") +
                                        (offer_tools ? "true" : "false") + ",\"think\":false}";
        }
    }

    // 4. Render Inkling-2 prompt text directly!
    out_prompt.thinking = enable_thinking;
    out_prompt.forced_opening = forced;
    if (offer_tools) out_prompt.offered_tools = std::move(all_tool_metas);

    if (offer_tools) {
        if (cached_tools != nullptr && split_cached_tools) {
            out_prompt.tools_cache_hit = cached_tools;
            out_prompt.split_tools_prefix = true;
            out_prompt.text.reserve(est_text_bytes);
        } else {
            const std::string& tpref = cached_tools ? cached_tools->rendered_prefix : local_tools_rendered;
            const auto& tspans = cached_tools ? cached_tools->plain_spans : local_tools_spans;
            out_prompt.text.reserve(tpref.size() + est_text_bytes);
            out_prompt.text.append(tpref);
            out_prompt.plain_spans.insert(out_prompt.plain_spans.end(), tspans.begin(), tspans.end());
            if (cached_tools) out_prompt.tools_cache_hit = cached_tools;
        }
    } else {
        out_prompt.text.reserve(est_text_bytes);
    }

    bool effort_emitted = false;
    for (const auto& m : msgs) {
        std::string_view rtok_base;
        if (m.role == "user") rtok_base = kRoleUser;
        else if (m.role == "assistant") rtok_base = kRoleModel;
        else if (m.role == "system") rtok_base = kRoleSystem;
        else if (m.role == "tool") rtok_base = kRoleTool;
        else {
            err = "Unknown message role: " + m.role;
            return false;
        }

        if (!effort_emitted && m.role != "system") {
            emit_thinking_effort_block(final_effort, out_prompt.text);
            effort_emitted = true;
        }

        auto emit_header = [&]() {
            out_prompt.text.append(rtok_base);
            if (m.role == "tool" && !m.tool_name.empty()) {
                const size_t off = out_prompt.text.size();
                out_prompt.text.append(m.tool_name);
                all_sc->scan(m.tool_name, off, out_prompt.plain_spans);
            }
        };

        const bool has_rc = (m.role == "assistant" && !m.reasoning_content.empty());
        if (has_rc) {
            emit_header();
            out_prompt.text.append(kContentThinking);
            const size_t off = out_prompt.text.size();
            out_prompt.text.append(m.reasoning_content);
            asst_sc->scan(m.reasoning_content, off, out_prompt.plain_spans);
            out_prompt.text.append(kEndMessage);
        }

        const bool has_tcs = (m.role == "assistant" && !m.tool_calls.empty());
        if (!m.content.empty() || !(m.role == "assistant" && (has_tcs || has_rc))) {
            emit_header();
            out_prompt.text.append(kContentText);
            const size_t off = out_prompt.text.size();
            out_prompt.text.append(m.content);
            scan_text_with_role_rules(m.content, off, m.role, *all_sc, *asst_sc, out_prompt.plain_spans);
            out_prompt.text.append(kEndMessage);
        }

        if (has_tcs) {
            for (const auto& tc : m.tool_calls) {
                out_prompt.text.append(kRoleModel);
                const size_t name_off = out_prompt.text.size();
                out_prompt.text.append(tc.name);
                asst_sc->scan(tc.name, name_off, out_prompt.plain_spans);
                out_prompt.text.append(kToolJson);
                const size_t pay_off = out_prompt.text.size();
                out_prompt.text.append("{\"name\":");
                append_json_string(out_prompt.text, tc.name, false);
                out_prompt.text.append(",\"args\":");
                out_prompt.text.append(tc.args_json);
                out_prompt.text.push_back('}');
                asst_sc->scan(std::string_view(out_prompt.text).substr(pay_off), pay_off, out_prompt.plain_spans);
                out_prompt.text.append(kEndMessage);
            }
        }

        if (m.role == "assistant") {
            out_prompt.text.append(kEndSampling);
        }
    }

    if (!effort_emitted) {
        emit_thinking_effort_block(final_effort, out_prompt.text);
    }

    // When thinking is off and a forced opening is present, append forced opening directly to prompt tail.
    if (!forced.empty() && !enable_thinking) {
        out_prompt.text.append(forced);
        out_prompt.forced_tail_bytes = forced.size();
    }

    return true;
}

bool prepare_openai_completion_request(const JsonDoc& doc,
                                       const Inkling2TemplateConfig& cfg,
                                       RawCompletionRequest& out_req,
                                       bool& needs_python_fallback,
                                       std::string& err) {
    needs_python_fallback = false;
    out_req = {};
    JsonView root = doc.root();
    if (!root.is_object()) {
        err = "send a JSON object";
        return false;
    }
    if (root.has("logit_bias") && !root.get("logit_bias").is_null()) {
        needs_python_fallback = true;
        return false;
    }
    if (root.has("logprobs") && !root.get("logprobs").is_null()) {
        // Check logprobs > 0 or bool true -> fallback to Python logprobs handler
        JsonView lp = root.get("logprobs");
        if (!(lp.is_bool() && !lp.as_bool())) {
            needs_python_fallback = true;
            return false;
        }
    }

    JsonView pv = root.get("prompt");
    if (pv.is_array()) {
        for (size_t i = 0; i < pv.size(); ++i) {
            if (!pv.at(i).is_string()) {
                err = "prompt: a string or a list of strings (one completion; a list of one is taken)";
                return false;
            }
        }
        if (pv.size() != 1) {
            err = "prompt: a list names exactly one prompt (n is not supported)";
            return false;
        }
        pv = pv.at(0);
    }
    if (!pv.is_string()) {
        err = "prompt: a string or a list of strings";
        return false;
    }
    out_req.prompt.assign(pv.as_string());

    if (JsonView nv = root.get("n"); nv.valid() && !nv.is_null()) {
        if (!nv.is_int() || nv.as_int() != 1) {
            err = "n: only 1 completion per request";
            return false;
        }
    }
    if (JsonView sv = root.get("suffix"); sv.valid() && !sv.is_null()) {
        if (!sv.is_string()) {
            err = "suffix: a string";
            return false;
        }
        out_req.suffix.assign(sv.as_string());
    }
    if (JsonView ev = root.get("echo"); ev.valid() && !ev.is_null()) {
        out_req.echo = ev.is_bool() ? ev.as_bool() : (ev.is_int() && ev.as_int() != 0);
    }

    // max_tokens / max_completion_tokens
    JsonView mt = root.get("max_tokens");
    if (!mt.valid() || mt.is_null()) mt = root.get("max_completion_tokens");
    if (mt.valid() && !mt.is_null()) {
        if (!mt.is_int()) {
            err = "max_tokens: expected an integer";
            return false;
        }
        int64_t iv = mt.as_int();
        if (iv < -1) {
            err = "max_tokens: expected an integer >= -1";
            return false;
        }
        out_req.sampling.max_new = iv;
    }

    if (!parse_and_validate_sampling(root, cfg, out_req.sampling, err)) return false;

    std::optional<std::string> gram;
    if (!parse_request_grammar(root, cfg, false, gram, err)) return false;
    if (gram.has_value()) {
        // Raw completions hold grammar from the first generated token (think=false)
        std::string g = *gram;
        if (!g.empty() && g.back() == '}') {
            g.pop_back();
            g.append(",\"think\":false}");
        }
        out_req.sampling.grammar_json = std::move(g);
    }

    return true;
}

}  // namespace caldera::http
