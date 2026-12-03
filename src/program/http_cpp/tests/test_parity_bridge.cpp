#include "caldera_http/bpe_tokenizer.hpp"
#include "caldera_http/http_server.hpp"
#include "caldera_http/inkling2_parser.hpp"
#include "caldera_http/inkling2_template.hpp"
#include "caldera_http/json.hpp"
#include "caldera_http/runtime_bridge.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using namespace caldera::http;

namespace {

std::string read_all_stdin() {
    return std::string(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
}

int cmd_render_direct() {
    std::string input = read_all_stdin();
    JsonDoc doc;
    std::string err;
    if (!doc.parse(input, err)) {
        std::fprintf(stderr, "bad JSON: %s\n", err.c_str());
        return 2;
    }
    JsonView r = doc.root();
    std::string out_text;
    std::vector<PlainSpan> spans;
    if (!render_inkling2_direct(r.get("messages"), r.get("tools"), r.get("kwargs"), out_text, &spans, err)) {
        std::string resp = "{\"ok\":false,\"error\":";
        append_json_string(resp, err, false);
        resp.push_back('}');
        std::fwrite(resp.data(), 1, resp.size(), stdout);
        return 0;
    }
    std::string resp = "{\"ok\":true,\"text\":";
    append_json_string(resp, out_text, false);
    resp.append(",\"spans\":[");
    for (size_t i = 0; i < spans.size(); ++i) {
        if (i) resp.push_back(',');
        resp.push_back('[');
        append_json_int(resp, static_cast<int64_t>(spans[i].begin));
        resp.push_back(',');
        append_json_int(resp, static_cast<int64_t>(spans[i].end));
        resp.push_back(']');
    }
    resp.append("]}");
    std::fwrite(resp.data(), 1, resp.size(), stdout);
    return 0;
}

int cmd_prepare_openai() {
    std::string input = read_all_stdin();
    JsonDoc doc;
    std::string err;
    if (!doc.parse(input, err)) {
        std::fprintf(stderr, "bad JSON: %s\n", err.c_str());
        return 2;
    }
    Inkling2TemplateConfig cfg;
    JsonView r = doc.root();
    JsonView req_v = r.has("request") ? r.get("request") : r;
    // Re-serialize request if wrapped in {"request":..., "config":...}
    JsonDoc inner;
    const JsonDoc* target_doc = &doc;
    if (r.has("request")) {
        std::string rs = req_v.dump_str(false, false);
        inner.parse(rs, err);
        target_doc = &inner;
        JsonView cv = r.get("config");
        if (cv.is_object()) {
            if (cv.get("canonical_tools").is_bool()) cfg.canonical_tools = cv.get("canonical_tools").as_bool();
            if (cv.get("mcp_guard").is_bool()) cfg.mcp_guard = cv.get("mcp_guard").as_bool();
            if (cv.get("grammar_enabled").is_bool()) cfg.grammar_enabled = cv.get("grammar_enabled").as_bool();
            if (cv.get("grammar_engine").is_bool()) cfg.grammar_engine = cv.get("grammar_engine").as_bool();
            if (cv.get("gbnf_grammar").is_bool()) cfg.gbnf_grammar = cv.get("gbnf_grammar").as_bool();
            if (cv.get("more_samplers").is_bool()) cfg.more_samplers = cv.get("more_samplers").as_bool();
            if (cv.get("session_id").is_string()) cfg.session_id.assign(cv.get("session_id").as_string());
        }
    }
    RenderedPrompt prompt;
    SamplingOptions sampling;
    bool needs_fb = false;
    bool ok = prepare_openai_chat_request(*target_doc, cfg, nullptr, nullptr, prompt, sampling, needs_fb, err, false);

    std::string resp = "{\"ok\":";
    resp.append(ok ? "true" : "false");
    resp.append(",\"fallback\":");
    resp.append(needs_fb ? "true" : "false");
    resp.append(",\"error\":");
    append_json_string(resp, err, false);
    resp.append(",\"text\":");
    append_json_string(resp, prompt.text, false);
    resp.append(",\"thinking\":");
    resp.append(prompt.thinking ? "true" : "false");
    resp.append(",\"forced_opening\":");
    append_json_string(resp, prompt.forced_opening, false);
    resp.append(",\"grammar\":");
    if (sampling.grammar_json.empty()) resp.append("null");
    else resp.append(sampling.grammar_json);
    resp.append(",\"spans\":[");
    for (size_t i = 0; i < prompt.plain_spans.size(); ++i) {
        if (i) resp.push_back(',');
        resp.push_back('[');
        append_json_int(resp, static_cast<int64_t>(prompt.plain_spans[i].begin));
        resp.push_back(',');
        append_json_int(resp, static_cast<int64_t>(prompt.plain_spans[i].end));
        resp.push_back(']');
    }
    resp.append("]}");
    std::fwrite(resp.data(), 1, resp.size(), stdout);
    return 0;
}

int cmd_parse() {
    std::string input = read_all_stdin();
    JsonDoc doc;
    std::string err;
    if (!doc.parse(input, err)) {
        std::fprintf(stderr, "bad JSON: %s\n", err.c_str());
        return 2;
    }
    JsonView r = doc.root();
    std::string_view text = r.get("text").as_string();
    int chunk = r.get("chunk").is_int() ? static_cast<int>(r.get("chunk").as_int()) : 0;
    bool stream_tools = r.get("stream_tools").is_bool() ? r.get("stream_tools").as_bool() : true;
    bool thinking = r.get("thinking").is_bool() ? r.get("thinking").as_bool() : true;

    std::vector<ToolMeta> tools;
    JsonView tv = r.get("tools");
    if (tv.is_array()) {
        for (size_t i = 0; i < tv.size(); ++i) {
            JsonView t = tv.at(i);
            JsonView fn = (t.get("type").as_string() == "function" && t.get("function").is_object()) ? t.get("function") : t;
            if (fn.is_object() && fn.get("name").is_string()) {
                ToolMeta tm;
                tm.name.assign(fn.get("name").as_string());
                tm.param_schemas = extract_tool_param_schemas(t);
                tools.push_back(std::move(tm));
            }
        }
    }

    Inkling2Parser parser(thinking, tools, stream_tools);
    std::vector<ParserEvent> events;
    if (chunk <= 0) {
        auto evs = parser.feed(text);
        events.insert(events.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
    } else {
        // Chunk by UTF-8 characters (matching Python str slicing text[i:i+chunk])
        std::vector<size_t> char_offs;
        for (size_t i = 0; i < text.size();) {
            char_offs.push_back(i);
            uint8_t b = static_cast<uint8_t>(text[i]);
            size_t len = (b < 0x80) ? 1 : ((b & 0xE0) == 0xC0) ? 2 : ((b & 0xF0) == 0xE0) ? 3 : 4;
            i = std::min(text.size(), i + len);
        }
        char_offs.push_back(text.size());
        const size_t nchars = char_offs.size() - 1;
        for (size_t i = 0; i < nchars; i += static_cast<size_t>(chunk)) {
            const size_t j = std::min(nchars, i + static_cast<size_t>(chunk));
            auto evs = parser.feed(text.substr(char_offs[i], char_offs[j] - char_offs[i]));
            events.insert(events.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
        }
    }
    auto fin = parser.finish();
    events.insert(events.end(), std::make_move_iterator(fin.begin()), std::make_move_iterator(fin.end()));

    std::string out = "[";
    for (size_t i = 0; i < events.size(); ++i) {
        if (i) out.push_back(',');
        const auto& e = events[i];
        out.append("{\"kind\":");
        switch (e.kind) {
            case ParserEventKind::Reasoning: out.append("\"reasoning\""); break;
            case ParserEventKind::Content: out.append("\"content\""); break;
            case ParserEventKind::ToolStart: out.append("\"tool_start\""); break;
            case ParserEventKind::ToolArgs: out.append("\"tool_args\""); break;
            case ParserEventKind::ToolCall: out.append("\"tool_call\""); break;
        }
        out.append(",\"text\":");
        append_json_string(out, e.text, false);
        if (e.call.has_value()) {
            out.append(",\"name\":");
            append_json_string(out, e.call->name, false);
            out.append(",\"id\":");
            append_json_string(out, e.call->id, false);
            out.append(",\"arguments\":");
            out.append(e.call->arguments_json.empty() ? "{}" : e.call->arguments_json);
        }
        out.push_back('}');
    }
    out.push_back(']');
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}

int cmd_serve_script(int argc, char** argv) {
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.io_threads = 2;
    cfg.worker_threads = 4;
    cfg.batch_slots = 64;
    cfg.model_name = "ink";

    std::string script;
    bool append_eos = true;
    int window_tokens = 8;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--script") script = next();
        else if (a == "--no-eos") append_eos = false;
        else if (a == "--tokenizer-dir") cfg.tokenizer_dir = next();
        else if (a == "--more-samplers") cfg.more_samplers = (next() == "on");
        else if (a == "--gbnf-grammar") cfg.gbnf_grammar = (next() == "on");
        else if (a == "--grammar-engine") cfg.grammar_engine = (next() == "on");
        else if (a == "--canonical-tools") cfg.canonical_tools = true;
        else if (a == "--mcp-guard") cfg.mcp_guard = true;
        else if (a == "--fit-max-tokens") cfg.fit_max_tokens = true;
        else if (a == "--api-key") cfg.api_key = next();
        else if (a == "--window-tokens") window_tokens = std::atoi(next().c_str());
        else if (a == "--fallback-port") {
            cfg.fallback_host = "127.0.0.1";
            cfg.fallback_port = static_cast<uint16_t>(std::atoi(next().c_str()));
        }
    }

    auto pool = std::make_shared<ThreadPool>(cfg.worker_threads);
    auto tok = std::make_shared<ParallelBpeTokenizer>(pool.get());
    std::string err;
    if (!cfg.tokenizer_dir.empty()) {
        if (!tok->load_dir(cfg.tokenizer_dir, err)) {
            std::fprintf(stderr, "tok load err: %s\n", err.c_str());
            return 1;
        }
    } else {
        std::vector<std::string> specials;
        for (auto sv : inkling2_own_tokens()) specials.emplace_back(sv);
        tok->load_byte_tokenizer(specials);
    }

    MockRuntimeBridge::Options mopts;
    mopts.info.max_context = 4096;
    mopts.info.slot_context = 4096;
    mopts.info.batch_slots = static_cast<int>(cfg.batch_slots);
    mopts.info.model_name = cfg.model_name;
    mopts.window_tokens = static_cast<size_t>(std::max(1, window_tokens));
    const int32_t eos_id = tok->find_special_id("<|content_model_end_sampling|>");
    if (eos_id >= 0) {
        mopts.info.eos_ids = {eos_id};
        mopts.eos_token_id = eos_id;
    }
    std::vector<int32_t> sids;
    tok->encode(script, true, {}, sids, err);
    if (append_eos && eos_id >= 0) sids.push_back(eos_id);
    mopts.scripts = {sids};

    auto bridge = std::make_shared<MockRuntimeBridge>(std::move(mopts));
    HttpServer server(cfg, tok, bridge, pool);
    if (!server.start(err)) {
        std::fprintf(stderr, "start err: %s\n", err.c_str());
        return 1;
    }

    std::printf("PORT=%u\n", server.bound_port());
    std::fflush(stdout);

    // Wait until stdin receives EOF or "DUMP\n"
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "DUMP") {
            auto recs = bridge->recorded_requests();
            std::string out = "[";
            for (size_t i = 0; i < recs.size(); ++i) {
                if (i) out.push_back(',');
                out.append("{\"prompt\":");
                append_json_string(out, tok->decode(recs[i].prompt_ids), false);
                out.append(",\"grammar\":");
                if (recs[i].sampling.grammar_json.empty()) out.append("null");
                else out.append(recs[i].sampling.grammar_json);
                out.append(",\"max_new\":");
                append_json_int(out, recs[i].max_new);
                out.append(",\"gprompt\":");
                append_json_int(out, recs[i].sampling.gprompt);
                out.append(",\"active_slots\":");
                append_json_int(out, static_cast<int64_t>(bridge->active_slots_count()));
                out.push_back('}');
            }
            out.push_back(']');
            std::printf("RECS=%s\n", out.c_str());
            std::fflush(stdout);
        } else if (line == "ACTIVE") {
            std::printf("ACTIVE=%zu\n", bridge->active_slots_count());
            std::fflush(stdout);
        } else if (line == "QUIT") {
            break;
        }
    }
    server.stop();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: caldera_parity_bridge <render-direct|prepare-openai|parse|serve-script>\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "render-direct") return cmd_render_direct();
    if (mode == "prepare-openai") return cmd_prepare_openai();
    if (mode == "parse") return cmd_parse();
    if (mode == "serve-script") return cmd_serve_script(argc, argv);
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
}
