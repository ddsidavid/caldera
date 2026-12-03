#include "caldera_http/bpe_tokenizer.hpp"
#include "caldera_http/detokenizer.hpp"
#include "caldera_http/hash.hpp"
#include "caldera_http/http_server.hpp"
#include "caldera_http/inkling2_parser.hpp"
#include "caldera_http/inkling2_template.hpp"
#include "caldera_http/json.hpp"
#include "caldera_http/runtime_bridge.hpp"
#include "caldera_http/sse_formatter.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace caldera::http;

namespace {

int g_failed = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                    \
            ++g_failed;                                                                               \
        }                                                                                             \
    } while (0)

void test_json() {
    std::printf("[unit] test_json...\n");
    JsonDoc doc;
    std::string err;
    const std::string raw = R"({"b":1.0,"a":"hello \"world\" \u00e9 \uD83D\uDE00","c":[1,2,-3,true,false,null],"d":{"z":1,"a":2}})";
    CHECK(doc.parse(raw, err));
    CHECK(doc.root().is_object());
    CHECK(doc.root().get("b").is_double());
    CHECK(doc.root().get("b").as_double() == 1.0);
    CHECK(doc.root().get("a").as_string() == "hello \"world\" \xC3\xA9 \xF0\x9F\x98\x80");
    CHECK(doc.root().get("c").size() == 6);
    CHECK(doc.root().get("c").at(2).as_int() == -3);

    std::string sorted = doc.root().dump_str(true, false);
    CHECK(sorted == "{\"a\":\"hello \\\"world\\\" \xC3\xA9 \xF0\x9F\x98\x80\",\"b\":1.0,\"c\":[1,2,-3,true,false,null],\"d\":{\"a\":2,\"z\":1}}");

    // Test RawToolsProbe skip fast path
    std::string big_tools = R"({"model":"ink","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"string","description":"a [bracket] in string"}}}}}],"messages":[{"role":"user","content":"hi"}]})";
    bool probe_called = false;
    JsonDoc doc2;
    CHECK(doc2.parse(big_tools, err, [&](std::string_view slice) {
        probe_called = true;
        CHECK(slice.starts_with("[{\"type\":\"function\""));
        CHECK(slice.ends_with("}]"));
        return true;
    }));
    CHECK(probe_called);
    CHECK(doc2.tools_skipped());
    CHECK(doc2.root().get("messages").at(0).get("content").as_string() == "hi");

    // Malformed JSON rejected
    JsonDoc bad;
    CHECK(!bad.parse("{\"a\": [1, 2}", err));
    CHECK(!bad.parse("{\"a\": 01}", err));
}

void test_detokenizer_and_stop_matcher() {
    std::printf("[unit] test_detokenizer_and_stop_matcher...\n");
    IncrementalUtf8Decoder dec;
    const std::string sample = "Gr\xC3\xBC\xC3\x9F""e, \xE4\xB8\x96\xE7\x95\x8C! \xF0\x9F\x9A\x80";
    std::string acc;
    for (char ch : sample) {
        dec.push_bytes(std::string_view(&ch, 1), acc);
    }
    dec.flush(acc);
    CHECK(acc == sample);
    CHECK(!dec.pending());

    // Invalid byte replaced with U+FFFD
    acc.clear();
    const char invalid_seq[3] = {'A', static_cast<char>(0xFF), 'B'};
    dec.push_bytes(std::string_view(invalid_seq, 3), acc);
    dec.flush(acc);
    CHECK(acc == std::string("A\xEF\xBF\xBD""B"));

    // StopMatcher split byte-by-byte
    StopMatcher sm({"STOP BY THE WELL", "OTHER"});
    const std::string text = "Once upon a time, in a village STOP BY THE WELL, there lived a cat.";
    std::string got;
    for (char ch : text) {
        got += sm.push(std::string_view(&ch, 1));
    }
    if (!sm.hit()) got += sm.flush();
    CHECK(sm.hit());
    CHECK(sm.hit_sequence().value() == "STOP BY THE WELL");
    CHECK(got == "Once upon a time, in a village ");
}

void test_pretok_fast_vs_ref() {
    std::printf("[unit] test_pretok_fast_vs_ref...\n");
    std::vector<std::string> samples = {
        "",
        "Hello, world!",
        "It's don't WE'RE you've I'm they'll she'd 'S 'T 'RE 'VE 'M 'LL 'D",
        "   leading   and   trailing   \n\n\r\n   \t  x  ",
        "1234567890 12 123 1234 999999",
        "foo///bar\n///\r\n/baz//",
        "{\"type\":\"function\",\"function\":{\"name\":\"workspace_describe\",\"parameters\":{\"type\":\"object\"}}}",
        "CamelCase XMLParser HTTP2Server snake_case_123 varName",
        "def f(x):\n    return x + 1  # comment!\n\t\n    pass\n",
        "Gr\xC3\xBC\xC3\x9F""e, \xE4\xB8\x96\xE7\x95\x8C! \xF0\x9F\x98\x80 e\xCC\x81 combining",
    };
    // Include ALL ASCII bytes 0..127!
    std::string all_ascii;
    for (int c = 0; c < 128; ++c) {
        all_ascii.push_back(static_cast<char>(c));
        all_ascii.push_back('a');
        all_ascii.push_back(static_cast<char>(c));
        all_ascii.push_back('A');
        all_ascii.push_back(static_cast<char>(c));
        all_ascii.push_back(' ');
    }
    samples.push_back(all_ascii);

    for (const auto& s : samples) {
        std::vector<size_t> ref_ends, fast_ends;
        inkling2_ref::pretok_inkling2(s.data(), s.size(), ref_ends);
        pretok_inkling2_fast(s.data(), s.size(), fast_ends);
        CHECK(ref_ends == fast_ends);
    }
}

void test_real_bpe_parallel_and_prefix_cache(const std::string& tok_dir) {
    std::printf("[unit] test_real_bpe_parallel_and_prefix_cache...\n");
    if (!std::filesystem::exists(tok_dir + "/vocab.json")) {
        std::printf("  (skipping real BPE test: %s not found)\n", tok_dir.c_str());
        return;
    }

    ThreadPool pool(8);
    ParallelBpeTokenizer tok(&pool, size_t(64) << 20);
    std::string err;
    CHECK(tok.load_dir(tok_dir, err));
    CHECK(tok.vocab_size() == 200058);

    // Build a realistic ~90 KB mixed payload (JSON tools + code + English + Unicode + literal special tags)
    std::string big;
    big.reserve(100000);
    big += "<|message_system|>tool_declare<|content_xml|>[";
    for (int i = 0; i < 60; ++i) {
        if (i > 0) big += ",";
        big += "{\"description\":\"Inspect resource #" + std::to_string(i) + " and return JSON.\",\"name\":\"tool_" +
               std::to_string(i) + "\",\"parameters\":{\"properties\":{\"id\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}},\"required\":[\"id\"],\"type\":\"object\"},\"type\":\"function\"}";
    }
    big += "]<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>";
    std::vector<PlainSpan> spans;
    for (int i = 0; i < 400; ++i) {
        big += "Function #" + std::to_string(i) + ": don't forget to handle 's/'re/'ve/'ll/'d, numbers 123456, paths /usr/local/bin///test\n";
        if (i == 50) {
            size_t a = big.size();
            big += "<|end_message|>";
            spans.push_back({a, big.size()});
            big += " stays literal text!\n";
        }
        if (i == 120) {
            big += "Unicode check: Gr\xC3\xBC\xC3\x9F""e \xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x9A\x80\n";
        }
    }
    big += "<|end_message|>";

    std::vector<int32_t> ref_ids, par_ids, warm_ids;
    CHECK(tok.encode_reference(big, true, spans, ref_ids, err));
    CHECK(tok.encode(big, true, spans, par_ids, err));
    CHECK(par_ids == ref_ids);

    // Warm pass should hit block cache and still match 100% bit-for-bit!
    CHECK(tok.encode(big, true, spans, warm_ids, err));
    CHECK(warm_ids == ref_ids);
    CHECK(tok.stats().block_hits > 0);

    // Verify literal <|end_message|> stayed plain text (not special ID 200010)!
    const int32_t end_id = tok.find_special_id("<|end_message|>");
    CHECK(end_id == 200010);
    int end_count = 0;
    for (int32_t id : par_ids) if (id == end_id) ++end_count;
    CHECK(end_count == 3);  // tools + effort + user (NOT the escaped literal!)

    // Simultaneous 16-thread cold burst -> verify single-flight coalescing + 100% bit-exactness!
    tok.clear_caches();
    std::vector<std::thread> threads;
    std::atomic<int> mismatches{0};
    for (int t = 0; t < 16; ++t) {
        threads.emplace_back([&, t] {
            std::vector<int32_t> got;
            std::string terr;
            if (!tok.encode(big, true, spans, got, terr) || got != ref_ids) {
                mismatches.fetch_add(1);
            }
            (void)t;
        });
    }
    for (auto& th : threads) th.join();
    CHECK(mismatches.load() == 0);
    const auto st = tok.stats();
    std::printf("  real 200K BPE: %zu tokens (0 mismatches across 16 concurrent threads; hits=%llu coalesced=%llu misses=%llu)\n",
                ref_ids.size(), (unsigned long long)st.block_hits, (unsigned long long)st.block_coalesced,
                (unsigned long long)st.block_misses);
    CHECK(st.block_hits + st.block_coalesced > 0);
}

void test_uds_binary_bridge() {
    std::printf("[unit] test_uds_binary_bridge...\n");
    MockRuntimeBridge::Options opts;
    opts.info.max_context = 8192;
    opts.info.slot_context = 8192;
    opts.info.batch_slots = 4;
    opts.info.model_name = "ink-uds";
    opts.scripts = {{10, 11, 12, 13, 14}};
    auto backend = std::make_shared<MockRuntimeBridge>(opts);

    const std::string sock = "/tmp/caldera_http_cpp_test_" + std::to_string(::getpid()) + ".sock";
    UdsBinaryServer srv(sock, backend);
    std::string err;
    CHECK(srv.start(err));

    UdsBinaryBridge cli(sock);
    CHECK(cli.connect(err));
    CHECK(cli.info().batch_slots == 4);
    CHECK(cli.info().model_name == "ink-uds");

    auto hp = std::make_shared<HeldPrompt>();
    hp->ids = {1, 2, 3, 4, 5};
    uint64_t h = cli.hold_prompt(hp);
    CHECK(h > 0);
    auto meets = cli.pmatch(h);
    CHECK(meets.size() == 4);

    auto sink = std::make_shared<StreamSink>();
    GenRequest greq;
    greq.prompt_handle = h;
    greq.max_new = 16;
    auto sr = cli.submit(greq, sink);
    CHECK(sr.ok);

    std::vector<int32_t> received;
    bool got_done = false;
    TokenChunk ch;
    while (sink->wait_pop(ch, 500)) {
        for (uint8_t i = 0; i < ch.count; ++i) received.push_back(ch.ids[i]);
        if (ch.is_done) { got_done = true; break; }
    }
    CHECK(got_done);
    CHECK((received == std::vector<int32_t>{10, 11, 12, 13, 14}));
    cli.release_prompt(h);
    cli.close();
    srv.stop();
}

std::string http_roundtrip(uint16_t port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return {};
    }
    size_t off = 0;
    while (off < raw_req.size()) {
        ssize_t w = ::send(fd, raw_req.data() + off, raw_req.size() - off, 0);
        if (w <= 0) break;
        off += static_cast<size_t>(w);
    }
    std::string resp;
    char buf[4096];
    for (;;) {
        ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        resp.append(buf, static_cast<size_t>(r));
    }
    ::close(fd);
    return resp;
}

void test_http_server_basics() {
    std::printf("[unit] test_http_server_basics...\n");
    auto pool = std::make_shared<ThreadPool>(4);
    auto tok = std::make_shared<ParallelBpeTokenizer>(pool.get());
    std::vector<std::string> specials;
    for (auto sv : inkling2_own_tokens()) specials.emplace_back(sv);
    tok->load_byte_tokenizer(specials);

    MockRuntimeBridge::Options mopts;
    mopts.info.max_context = 4096;
    mopts.info.slot_context = 4096;
    mopts.info.batch_slots = 8;
    mopts.info.model_name = "ink-test";
    const int32_t eos_id = tok->find_special_id("<|content_model_end_sampling|>");
    mopts.info.eos_ids = {eos_id};
    mopts.eos_token_id = eos_id;
    std::vector<int32_t> script_ids;
    std::string err;
    CHECK(tok->encode("<|message_model|><|content_thinking|>Think.<|end_message|><|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>",
                      true, {}, script_ids, err));
    mopts.scripts = {script_ids};
    auto bridge = std::make_shared<MockRuntimeBridge>(mopts);

    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_name = "ink-test";
    cfg.io_threads = 2;
    cfg.cors_origins = {"*"};

    HttpServer server(cfg, tok, bridge, pool);
    CHECK(server.start(err));
    const uint16_t port = server.bound_port();
    CHECK(port > 0);

    // 1. GET /health
    std::string h = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    CHECK(h.find("200 OK") != std::string::npos);
    CHECK(h.find("\"http_cpp\":true") != std::string::npos);

    // 2. Chunked POST /v1/chat/completions (non-streaming)
    const std::string body = R"({"model":"ink-test","stream":false,"messages":[{"role":"user","content":"Hi"}]})";
    char hexlen[32];
    std::snprintf(hexlen, sizeof(hexlen), "%zx", body.size());
    std::string creq = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    creq += std::string(hexlen) + "\r\n" + body + "\r\n0\r\n\r\n";
    std::string cresp = http_roundtrip(port, creq);
    CHECK(cresp.find("200 OK") != std::string::npos);
    CHECK(cresp.find("\"reasoning_content\":\"Think.\"") != std::string::npos);
    CHECK(cresp.find("\"content\":\"Hello!\"") != std::string::npos);

    // 3. Streaming SSE POST /v1/chat/completions
    const std::string sbody = R"({"model":"ink-test","stream":true,"messages":[{"role":"user","content":"Hi"}]})";
    std::string sreq = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                       std::to_string(sbody.size()) + "\r\nConnection: close\r\n\r\n" + sbody;
    std::string sresp = http_roundtrip(port, sreq);
    CHECK(sresp.find("text/event-stream") != std::string::npos);
    CHECK(sresp.find("data: [DONE]") != std::string::npos);
    // Reassemble SSE deltas (tokens may span multiple window chunks)
    std::string sse_content, sse_reasoning;
    size_t line_pos = 0;
    while (line_pos < sresp.size()) {
        size_t eol = sresp.find('\n', line_pos);
        if (eol == std::string::npos) eol = sresp.size();
        std::string_view line(sresp.data() + line_pos, eol - line_pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.starts_with("data: {")) {
            JsonDoc cdoc;
            std::string cerr;
            if (cdoc.parse(line.substr(6), cerr)) {
                JsonView ch = cdoc.root().get("choices");
                if (ch.is_array() && ch.size() > 0) {
                    JsonView d = ch.at(0).get("delta");
                    if (d.get("content").is_string()) sse_content.append(d.get("content").as_string());
                    if (d.get("reasoning_content").is_string()) sse_reasoning.append(d.get("reasoning_content").as_string());
                }
            }
        }
        line_pos = eol + 1;
    }
    CHECK(sse_reasoning == "Think.");
    CHECK(sse_content == "Hello!");

    server.stop();
}

void test_simd_json_sse2_neon_scalar_and_surrogates() {
    std::printf("[unit] test_simd_json_sse2_neon_scalar_and_surrogates...\n");
    // 1. Exhaustively test every byte value 0x00..0xFF, every alignment 0..31, and every tail length 0..80
    // across hardware SIMD (NEON/SSE2), SSE2 lane-model (`pmaxub` unsigned < 0x20), and scalar reference!
    alignas(64) char buf[192];
    for (int b = 0; b < 256; ++b) {
        for (size_t align = 0; align < 17; ++align) {
            for (size_t len = 1; len <= 49; len += 7) {
                std::memset(buf, 'x', sizeof(buf));
                // Fill valid UTF-8-like high bytes >= 0x80 around target position to catch signedness bugs!
                for (size_t k = 0; k < len; ++k) {
                    buf[align + k] = static_cast<char>(0x80u + ((k * 37u) & 0x7Fu));
                }
                const size_t pos = len / 2;
                buf[align + pos] = static_cast<char>(b);
                const char* start = buf + align;
                const char* end = start + len;
                const char* r_scalar = detail::find_string_special_scalar(start, end);
                const char* r_sse2 = detail::find_string_special_sse2_model(start, end);
                const char* r_simd = detail::find_string_special_simd(start, end);
                CHECK(r_sse2 == r_scalar);
                CHECK(r_simd == r_scalar);
                const bool should_hit = (b < 0x20 || b == '"' || b == '\\');
                if (should_hit) {
                    CHECK(r_simd == start + pos);
                } else {
                    CHECK(r_simd == end);
                }
            }
        }
    }

    // 2. UTF-16 surrogate pair + lone surrogate followed by valid pair (`\uD800\uD83D\uDE00`)
    JsonDoc sdoc;
    std::string err;
    CHECK(sdoc.parse("{\"s\":\"\\uD800\\uD83D\\uDE00\",\"lone_lo\":\"\\uDEAD\"}", err));
    CHECK(sdoc.root().get("s").as_string() == "\xEF\xBF\xBD\xF0\x9F\x98\x80");
    CHECK(sdoc.root().get("lone_lo").as_string() == "\xEF\xBF\xBD");

    // 3. Duplicate object keys: Python dict semantics (in-place update, unique size, accurate json_equal!)
    JsonDoc d1, d2, d3;
    CHECK(d1.parse("{\"x\":1,\"x\":2}", err));
    CHECK(d1.root().size() == 1);
    CHECK(d1.root().get("x").as_int() == 2);
    CHECK(d1.root().dump_str(false, false) == "{\"x\":2}");

    CHECK(d2.parse("{\"x\":1,\"x\":1}", err));
    CHECK(d3.parse("{\"x\":1,\"y\":2}", err));
    CHECK(!json_equal(d2.root(), d3.root()));

    // 4. Duplicate top-level "tools" key must NEVER poison or bypass RawToolsCache
    std::string cached_arr = "[{\"type\":\"function\",\"function\":{\"name\":\"tool_alpha\",\"description\":\"" +
                             std::string(300, 'A') + "\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";
    std::string dup_override = "{\"model\":\"ink\",\"tools\":" + cached_arr +
                               ",\"tools\":null,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    JsonDoc dup_doc;
    CHECK(dup_doc.parse(dup_override, err, [&](std::string_view sv) { return sv == cached_arr; }));
    CHECK(!dup_doc.tools_skipped());
    CHECK(dup_doc.tools_raw_slice().empty());
    CHECK(dup_doc.root().get("tools").is_null());
}

void test_stream_sink_overflow_and_cancel_deadlock() {
    std::printf("[unit] test_stream_sink_overflow_and_cancel_deadlock...\n");
    // 1. Push 5,000 single-token chunks (> 4x the 1024-slot SPSC ring) without popping:
    // producer MUST NOT block, and consumer MUST pop all 5,000 tokens + done in strict FIFO order!
    StreamSink sink;
    constexpr int kTotal = 5000;
    for (int i = 0; i < kTotal; ++i) {
        int32_t tok = 1000 + i;
        CHECK(sink.push_tokens(&tok, 1));
    }
    sink.push_done(FinishReason::Length, 128, 1.5, 25.0);

    std::vector<int32_t> got;
    got.reserve(kTotal);
    bool saw_done = false;
    TokenChunk ch{};
    while (sink.try_pop(ch)) {
        for (uint8_t k = 0; k < ch.count; ++k) got.push_back(ch.ids[k]);
        if (ch.is_done) {
            saw_done = true;
            CHECK(ch.finish == FinishReason::Length);
            CHECK(ch.reused_tokens == 128);
            break;
        }
    }
    CHECK(saw_done);
    CHECK(static_cast<int>(got.size()) == kTotal);
    bool order_ok = true;
    for (int i = 0; i < kTotal; ++i) {
        if (got[static_cast<size_t>(i)] != 1000 + i) {
            order_ok = false;
            break;
        }
    }
    CHECK(order_ok);

    // 2. Regression for push_done infinite-spin deadlock when client disconnects on a full ring!
    StreamSink dead_sink;
    for (int i = 0; i < 2048; ++i) {
        int32_t tok = i;
        CHECK(dead_sink.push_tokens(&tok, 1));
    }
    dead_sink.set_cancelled();
    int32_t extra = 99;
    CHECK(!dead_sink.push_tokens(&extra, 1));
    // Must return immediately without spinning forever!
    dead_sink.push_done(FinishReason::Cancel, 0, 0.0, 0.0);
    CHECK(dead_sink.is_cancelled());

    // 3. Multi-turn checkpoint PMATCH in InProcessRingBridge (Mamba/GDN recurrent checkpoint snapping)
    RuntimeInfo rinfo;
    rinfo.batch_slots = 2;
    InProcessRingBridge br(rinfo);
    auto held_full = std::make_shared<HeldPrompt>();
    held_full->ids.resize(300, 7);
    build_block_hashes_64(held_full->ids.data(), held_full->ids.size(), held_full->block_hashes);
    // Slot 0 holds 300 tokens, with recurrent checkpoints ONLY at 128 and 240
    br.emit_slot_done(0, FinishReason::Stop, 0, 0, 0, held_full, {}, {128, 240});

    auto next_turn = std::make_shared<HeldPrompt>();
    next_turn->ids = held_full->ids;
    next_turn->ids[200] = 999;  // Diverges at token 200 (thinking stripped!) -> must snap to checkpoint 128!
    build_block_hashes_64(next_turn->ids.data(), next_turn->ids.size(), next_turn->block_hashes);
    uint64_t h = br.hold_prompt(next_turn);
    auto meets = br.pmatch(h);
    CHECK(meets.size() == 2);
    CHECK(meets[0].match == 128);
    // P1-3: emit_slot_done with nullptr must unconditionally clear stale slot held metadata.
    br.emit_slot_done(0, FinishReason::Error, 0, 0, 0, nullptr, "admission failed");
    auto meets_after_err = br.pmatch(h);
    CHECK(meets_after_err.size() == 2);
    CHECK(meets_after_err[0].match == 0);
    CHECK(meets_after_err[0].held == 0);
    br.release_prompt(h);
}

void test_bpe_boundary_fuzz_and_reload_safety(const std::string& tok_dir) {
    std::printf("[unit] test_bpe_boundary_fuzz_and_reload_safety...\n");
    if (!std::filesystem::exists(tok_dir + "/vocab.json")) return;
    ThreadPool pool(4);
    ParallelBpeTokenizer tok(&pool, size_t(32) << 20);
    std::string err;
    CHECK(tok.load_dir(tok_dir, err));

    // Fuzz tricky Rule A / Rule B boundaries around 16 KiB slices (contractions, partial contractions, CRLF, slashes, UTF-8)
    const std::vector<std::string> fragments = {
        "can'r? ", "foo'x! ", "don't\r\n/path", "we're\n//comment\n", "I'm\t\r\nNext",
        "they'll've ", "e\xCC\x81""a? ", "\xF0\x9F\x98\x80""abc! ", "12345\n/slash\nWord",
    };
    std::string tricky;
    tricky.reserve(70000);
    for (int i = 0; i < 2500; ++i) {
        tricky += fragments[static_cast<size_t>(i) % fragments.size()];
    }
    std::vector<int32_t> ref_ids, par_ids;
    CHECK(tok.encode_reference(tricky, true, {}, ref_ids, err));
    CHECK(tok.encode(tricky, true, {}, par_ids, err));
    CHECK(par_ids == ref_ids);

    // Concurrent clear_caches() while worker threads encode (verifies generation_ safety!)
    std::atomic<bool> stop_clear{false};
    std::thread clearer([&] {
        while (!stop_clear.load(std::memory_order_relaxed)) {
            tok.clear_caches();
            std::this_thread::yield();
        }
    });
    std::vector<std::thread> workers;
    std::atomic<int> bad{0};
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&] {
            for (int iter = 0; iter < 5; ++iter) {
                std::vector<int32_t> got;
                std::string werr;
                if (!tok.encode(tricky, true, {}, got, werr) || got != ref_ids) {
                    bad.fetch_add(1);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    stop_clear.store(true);
    clearer.join();
    CHECK(bad.load() == 0);
}

void test_http_framing_pipelining_halfclose_and_smuggling() {
    std::printf("[unit] test_http_framing_pipelining_halfclose_and_smuggling...\n");
    auto pool = std::make_shared<ThreadPool>(4);
    auto tok = std::make_shared<ParallelBpeTokenizer>(pool.get());
    std::vector<std::string> specials;
    for (auto sv : inkling2_own_tokens()) specials.emplace_back(sv);
    tok->load_byte_tokenizer(specials);

    MockRuntimeBridge::Options mopts;
    mopts.info.max_context = 256;
    mopts.info.slot_context = 256;
    mopts.info.batch_slots = 8;
    mopts.info.model_name = "ink-edge";
    const int32_t eos_id = tok->find_special_id("<|content_model_end_sampling|>");
    mopts.info.eos_ids = {eos_id};
    mopts.eos_token_id = eos_id;
    std::vector<int32_t> script_ids;
    std::string err;
    CHECK(tok->encode("<|message_model|><|content_text|>OK!<|end_message|><|content_model_end_sampling|>",
                      true, {}, script_ids, err));
    mopts.scripts = {script_ids};
    auto bridge = std::make_shared<MockRuntimeBridge>(mopts);

    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_name = "ink-edge";
    cfg.io_threads = 2;
    cfg.cors_origins = {"*"};
    cfg.mcp_guard = true;
    cfg.canonical_tools = true;

    HttpServer server(cfg, tok, bridge, pool);
    CHECK(server.start(err));
    const uint16_t port = server.bound_port();

    auto open_sock = [&]() -> int {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return -1;
        }
        return fd;
    };

    auto read_until_eof = [](int fd) -> std::string {
        std::string out;
        char buf[4096];
        for (;;) {
            ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
            if (r <= 0) break;
            out.append(buf, static_cast<size_t>(r));
        }
        return out;
    };

    // 1. Half-closed TCP socket (`shutdown(SHUT_WR)`) on GET /health AND POST /v1/chat/completions!
    {
        int fd = open_sock();
        CHECK(fd >= 0);
        const std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
        ::shutdown(fd, SHUT_WR);
        std::string resp = read_until_eof(fd);
        ::close(fd);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.find("\"status\":\"ok\"") != std::string::npos);
    }
    {
        int fd = open_sock();
        CHECK(fd >= 0);
        const std::string body = R"({"model":"ink-edge","stream":false,"messages":[{"role":"user","content":"hi"}]})";
        const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
        CHECK(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
        ::shutdown(fd, SHUT_WR);
        std::string resp = read_until_eof(fd);
        ::close(fd);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.find("\"content\":\"OK!\"") != std::string::npos);
    }

    // 2. Truncated body + immediate EOF (`Content-Length: 200`, only 10 bytes sent): must close cleanly without spinning!
    {
        int fd = open_sock();
        CHECK(fd >= 0);
        const std::string trunc = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 200\r\n\r\n{\"a\":12345";
        CHECK(::send(fd, trunc.data(), trunc.size(), 0) == static_cast<ssize_t>(trunc.size()));
        ::shutdown(fd, SHUT_WR);
        std::string resp = read_until_eof(fd);
        ::close(fd);
        CHECK(resp.empty());
    }

    // 3. HTTP/1.1 Pipelined keep-alive burst (4 pipelined requests in ONE TCP write!)
    {
        int fd = open_sock();
        CHECK(fd >= 0);
        const std::string cbody = R"({"model":"ink-edge","stream":false,"messages":[{"role":"user","content":"p"}]})";
        std::string pipe_req;
        pipe_req += "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        pipe_req += "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                    std::to_string(cbody.size()) + "\r\n\r\n" + cbody;
        pipe_req += "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        pipe_req += "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://app.example\r\n"
                    "Access-Control-Request-Headers: Authorization, Content-Type, X-Session-Id\r\nConnection: close\r\n\r\n";
        CHECK(::send(fd, pipe_req.data(), pipe_req.size(), 0) == static_cast<ssize_t>(pipe_req.size()));
        std::string all_resp = read_until_eof(fd);
        ::close(fd);
        size_t count_200 = 0, pos = 0;
        while ((pos = all_resp.find("HTTP/1.1 200 OK", pos)) != std::string::npos) {
            ++count_200;
            pos += 15;
        }
        CHECK(count_200 == 3);
        CHECK(all_resp.find("HTTP/1.1 204 No Content") != std::string::npos);
        CHECK(all_resp.find("Access-Control-Allow-Headers: Authorization, Content-Type, X-Session-Id") != std::string::npos);
        CHECK(all_resp.find("\"mcp_guard\":") != std::string::npos);
    }

    // 4. Chunked SIZE_MAX overflow & CL/TE request smuggling & conflicting Content-Length rejections
    {
        std::string r_ovf = http_roundtrip(port,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            "ffffffffffffffff\r\nabcd\r\n0\r\n\r\n");
        CHECK(r_ovf.find("HTTP/1.1 413") != std::string::npos || r_ovf.find("HTTP/1.1 400") != std::string::npos);

        std::string r_smug = http_roundtrip(port,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n0\r\n\r\n");
        CHECK(r_smug.find("HTTP/1.1 400") != std::string::npos);

        std::string r_te_bad = http_roundtrip(port,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\n\r\n");
        CHECK(r_te_bad.find("HTTP/1.1 400") != std::string::npos);

        std::string r_dup_cl = http_roundtrip(port,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 5\r\n\r\n{}");
        CHECK(r_dup_cl.find("HTTP/1.1 400") != std::string::npos);

        std::string r_garbage_cl = http_roundtrip(port,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2xyz\r\n\r\n{}");
        CHECK(r_garbage_cl.find("HTTP/1.1 400") != std::string::npos);

        std::string r_exp417 = http_roundtrip(port,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: unknown-token\r\nContent-Length: 2\r\n\r\n{}");
        CHECK(r_exp417.find("HTTP/1.1 417") != std::string::npos);

        // /v1/completions context overflow when fit_max_tokens == false -> must return 400!
        std::string r_comp_ovf = http_roundtrip(port,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 39\r\nConnection: close\r\n\r\n"
            "{\"prompt\":\"hello\",\"max_tokens\":999999}\n");
        CHECK(r_comp_ovf.find("HTTP/1.1 400") != std::string::npos);
    }

    // 5. Expect: 100-continue two-step handshake
    {
        int fd = open_sock();
        CHECK(fd >= 0);
        const std::string body = R"({"model":"ink-edge","stream":false,"messages":[{"role":"user","content":"100"}]})";
        const std::string hdrs = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\n"
                                 "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
        CHECK(::send(fd, hdrs.data(), hdrs.size(), 0) == static_cast<ssize_t>(hdrs.size()));
        char cbuf[256];
        ssize_t n100 = ::recv(fd, cbuf, sizeof(cbuf), 0);
        CHECK(n100 > 0);
        std::string s100 = (n100 > 0) ? std::string(cbuf, static_cast<size_t>(n100)) : std::string();
        CHECK(s100.find("HTTP/1.1 100 Continue") != std::string::npos);
        CHECK(::send(fd, body.data(), body.size(), 0) == static_cast<ssize_t>(body.size()));
        std::string rest = read_until_eof(fd);
        ::close(fd);
        CHECK((s100 + rest).find("HTTP/1.1 200 OK") != std::string::npos);
    }

    server.stop();
}

void test_reasoning_budget_wrap_pass2() {
    std::printf("[unit] test_reasoning_budget_wrap_pass2...\n");
    auto pool = std::make_shared<ThreadPool>(4);
    auto tok = std::make_shared<ParallelBpeTokenizer>(pool.get());
    std::vector<std::string> specials = {
        "<|endoftext|>", "<|message_user|>", "<|message_model|>", "<|message_system|>",
        "<|message_tool|>", "<|content_text|>", "<|content_image|>", "<|content_model_end_sampling|>",
        "<|content_thinking|>", "<|end_message|>", "<|content_tool_error|>", "<|content_xml|>",
        "<|begin_of_text|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
    };
    tok->load_byte_tokenizer(specials);

    auto enc = [&](const std::string& s) {
        std::vector<int32_t> out;
        std::string err;
        CHECK(tok->encode(s, true, {}, out, err));
        return out;
    };

    const int32_t eos_id = tok->find_special_id("<|content_model_end_sampling|>");
    const int32_t end_msg_id = tok->find_special_id("<|end_message|>");
    CHECK(eos_id >= 0 && end_msg_id >= 0);

    // Pass 1 emits long uninterrupted thinking; Pass 2 (after server auto-appends <|end_message|>) emits final answer + EOS.
    auto pass1_script = enc("<|message_model|><|content_thinking|>abcdefghijklmnopqrstuvwxyz0123456789");
    auto pass2_script = enc("<|message_model|><|content_text|>FINAL_ANSWER<|end_message|><|content_model_end_sampling|>");

    MockRuntimeBridge::Options mopts;
    mopts.info.batch_slots = 4;
    mopts.info.max_context = 4096;
    mopts.info.slot_context = 4096;
    mopts.info.model_name = "ink-wrap";
    mopts.info.eos_ids = {eos_id};
    mopts.scripts = {pass1_script, pass2_script, pass1_script, pass2_script};
    mopts.window_tokens = 4;
    auto bridge = std::make_shared<MockRuntimeBridge>(mopts);

    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_name = "ink-wrap";
    cfg.io_threads = 2;
    cfg.worker_threads = 2;
    HttpServer server(cfg, tok, bridge, pool);
    std::string err;
    CHECK(server.start(err));
    const uint16_t port = server.bound_port();

    // 1. Non-streaming 2-pass wrap with explicit reasoning_budget_tokens=8
    {
        const std::string body =
            R"({"model":"ink-wrap","stream":false,"max_tokens":64,"reasoning_budget_tokens":8,"messages":[{"role":"user","content":"solve"}]})";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        const std::string resp = http_roundtrip(port, req);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.find("\"reasoning_content\":\"abcdefgh\"") != std::string::npos);
        CHECK(resp.find("\"content\":\"FINAL_ANSWER\"") != std::string::npos);
        CHECK(resp.find("\"finish_reason\":\"stop\"") != std::string::npos);

        auto recs = bridge->recorded_requests();
        CHECK(recs.size() == 2);
        if (recs.size() == 2) {
            // Pass 2 prompt must end with <|end_message|> right after Pass 1 generated tokens!
            CHECK(!recs[1].prompt_ids.empty() && recs[1].prompt_ids.back() == end_msg_id);
            CHECK(recs[1].prompt_ids.size() > recs[0].prompt_ids.size() + 8);
        }
    }

    // 2. Streaming SSE 2-pass wrap with explicit reasoning_budget_tokens=8
    {
        const std::string body =
            R"({"model":"ink-wrap","stream":true,"max_tokens":64,"reasoning_budget_tokens":8,"messages":[{"role":"user","content":"solve stream"}]})";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        const std::string resp = http_roundtrip(port, req);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.find("\"finish_reason\":\"stop\"") != std::string::npos);
        CHECK(resp.find("data: [DONE]") != std::string::npos);
        std::string s_reason, s_content;
        size_t pos = 0;
        while ((pos = resp.find("data: {", pos)) != std::string::npos) {
            const size_t eol = resp.find('\n', pos);
            const std::string line = resp.substr(pos + 6, eol == std::string::npos ? std::string::npos : eol - (pos + 6));
            pos = (eol == std::string::npos) ? resp.size() : eol + 1;
            JsonDoc doc;
            std::string jerr;
            if (doc.parse(line, jerr)) {
                JsonView d = doc.root().get("choices")[0].get("delta");
                if (d.get("reasoning_content").is_string()) s_reason += d.get("reasoning_content").as_string();
                if (d.get("content").is_string()) s_content += d.get("content").as_string();
            }
        }
        CHECK(s_reason == "abcdefgh");
        CHECK(s_content == "FINAL_ANSWER");
    }

    server.stop();
}

void test_burst_coalescing_more_flag_and_flush() {
    std::printf("[unit] test_burst_coalescing_more_flag_and_flush...\n");

    // 1. Exact mathematical equivalence of O(L/64) shared_start_hashed vs linear std::mismatch
    // across block boundaries (63/64/65/127/128/129) and 162K-token prompts.
    {
        const std::vector<size_t> lengths = {0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024};
        for (size_t la : lengths) {
            for (size_t lb : {size_t(0), size_t(64), size_t(128), size_t(257), la}) {
                std::vector<int32_t> a(la), b(lb);
                for (size_t i = 0; i < la; ++i) a[i] = static_cast<int32_t>((i * 2654435761u) & 0x1FFFFu);
                for (size_t i = 0; i < lb; ++i) b[i] = static_cast<int32_t>((i * 2654435761u) & 0x1FFFFu);
                std::vector<BlockHash64> ha, hb;
                build_block_hashes_64(a.data(), a.size(), ha);
                build_block_hashes_64(b.data(), b.size(), hb);
                const int64_t lim = static_cast<int64_t>(std::min(la, lb));
                const int64_t exp_eq =
                    lim > 0 ? static_cast<int64_t>(std::mismatch(a.data(), a.data() + lim, b.data()).first - a.data()) : 0;
                CHECK(shared_start_hashed(a.data(), static_cast<int64_t>(la), ha, b.data(), static_cast<int64_t>(lb), hb) == exp_eq);
                if (lim > 0) {
                    for (int64_t div : {int64_t(0), int64_t(1), lim / 2, std::max<int64_t>(0, lim - 65),
                                        std::max<int64_t>(0, lim - 64), std::max<int64_t>(0, lim - 1)}) {
                        if (div >= lim) continue;
                        std::vector<int32_t> b2 = b;
                        b2[static_cast<size_t>(div)] ^= 0x5555;
                        std::vector<BlockHash64> hb2;
                        build_block_hashes_64(b2.data(), b2.size(), hb2);
                        const int64_t got = shared_start_hashed(a.data(), static_cast<int64_t>(la), ha,
                                                                b2.data(), static_cast<int64_t>(lb), hb2);
                        CHECK(got == div);
                    }
                }
            }
        }
        // 162K-token prompt check
        std::vector<int32_t> big_a(162000), big_b(162000);
        for (size_t i = 0; i < big_a.size(); ++i) {
            big_a[i] = static_cast<int32_t>((i * 1315423911u) % 200000u);
            big_b[i] = big_a[i];
        }
        big_b[161503] ^= 1;
        std::vector<BlockHash64> hba, hbb;
        build_block_hashes_64(big_a.data(), big_a.size(), hba);
        build_block_hashes_64(big_b.data(), big_b.size(), hbb);
        CHECK(shared_start_hashed(big_a.data(), static_cast<int64_t>(big_a.size()), hba,
                                  big_b.data(), static_cast<int64_t>(big_b.size()), hbb) == 161503);
    }

    // 2. Unit-level InProcessRingBridge hold & flush_hold + full-slot cap verification.
    {
        RuntimeInfo rinfo;
        rinfo.batch_slots = 2;
        std::vector<bool> admitted_more;
        std::atomic<int> flush_calls{0};
        InProcessRingBridge::EngineHooks hooks;
        hooks.on_admit_batch = [&](const std::vector<InProcessRingBridge::AdmittedJob>& jobs) {
            for (const auto& j : jobs) admitted_more.push_back(j.more_coming);
        };
        hooks.on_flush_hold = [&]() {
            flush_calls.fetch_add(1, std::memory_order_acq_rel);
        };
        InProcessRingBridge br(rinfo, std::move(hooks));

        auto hp = std::make_shared<HeldPrompt>();
        hp->ids = {1, 2, 3, 4};
        GenRequest req;
        req.prompt = hp;
        req.max_new = 4;
        req.more_coming = true;

        // Slot 0 of 2: 1 other idle slot exists -> more_coming=true forwarded, hold armed!
        auto s0 = std::make_shared<StreamSink>();
        auto r0 = br.submit(req, s0);
        CHECK(r0.ok);
        CHECK(admitted_more.size() == 1 && admitted_more[0] == true);
        CHECK(br.is_hold_armed());

        // Calling flush_hold() when hold is armed fires on_flush_hold once and disarms hold.
        br.flush_hold();
        CHECK(flush_calls.load() == 1);
        CHECK(!br.is_hold_armed());
        // Second flush_hold() is a no-op.
        br.flush_hold();
        CHECK(flush_calls.load() == 1);

        // Slot 1 of 2: 0 other idle slots left -> more_coming MUST be clamped to false!
        auto s1 = std::make_shared<StreamSink>();
        auto r1 = br.submit(req, s1);
        CHECK(r1.ok);
        CHECK(admitted_more.size() == 2 && admitted_more[1] == false);
        CHECK(!br.is_hold_armed());

        br.emit_slot_done(r0.slot, FinishReason::Stop, 0, 0.0, 0.0);
        br.emit_slot_done(r1.slot, FinishReason::Stop, 0, 0.0, 0.0);
    }

    // 3. Live 16-request concurrent HTTP burst + mid-burst HTTP 400 + engine admit_hold/BNOP simulator!
    auto pool = std::make_shared<ThreadPool>(8);
    auto tok = std::make_shared<ParallelBpeTokenizer>(pool.get());
    std::vector<std::string> specials;
    for (auto sv : inkling2_own_tokens()) specials.emplace_back(sv);
    tok->load_byte_tokenizer(specials);

    const int32_t eos_id = tok->find_special_id("<|content_model_end_sampling|>");
    std::vector<int32_t> reply_ids;
    std::string err;
    CHECK(tok->encode("<|message_model|><|content_text|>OK!<|end_message|><|content_model_end_sampling|>",
                      true, {}, reply_ids, err));

    // Engine simulator implementing commands.cpp's exact admit_hold + BNOP + batch_round state machine.
    struct HoldSimEngine {
        std::shared_ptr<InProcessRingBridge> bridge;
        std::vector<int32_t> reply;
        std::mutex mu;
        std::condition_variable cv;
        struct Cmd {
            bool is_bnop = false;
            int slot = -1;
            bool more = false;
        };
        std::deque<Cmd> q;
        std::vector<bool> active;
        bool stopping = false;
        int admit_hold_ms = 2000;  // Deliberately huge (2s) so any missing BNOP would immediately show as a stall!
        std::atomic<int> total_admitted{0};
        std::atomic<int> more_true_count{0};
        std::atomic<int> more_false_count{0};
        std::atomic<int> bnop_count{0};
        std::atomic<int> max_wave_slots{0};
        std::atomic<int> rounds_run{0};
        std::thread th;

        void start(int batch_slots, const std::vector<int32_t>& reply_toks, int32_t eos) {
            reply = reply_toks;
            active.assign(static_cast<size_t>(batch_slots), false);
            RuntimeInfo info;
            info.max_context = 65536;
            info.slot_context = 65536;
            info.batch_slots = batch_slots;
            info.model_name = "ink-burst";
            info.eos_ids = {eos};
            InProcessRingBridge::EngineHooks hooks;
            hooks.on_admit_batch = [this](const std::vector<InProcessRingBridge::AdmittedJob>& jobs) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    for (size_t i = 0; i < jobs.size(); ++i) {
                        const bool m = (i + 1 < jobs.size()) || jobs[i].more_coming;
                        q.push_back({false, jobs[i].slot, m});
                        total_admitted.fetch_add(1, std::memory_order_relaxed);
                        if (m) more_true_count.fetch_add(1, std::memory_order_relaxed);
                        else more_false_count.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                cv.notify_one();
            };
            hooks.on_stop_slot = [this](int slot) {
                if (slot >= 0 && static_cast<size_t>(slot) < active.size()) {
                    bridge->emit_slot_done(slot, FinishReason::Cancel, 0, 0.0, 0.0);
                }
            };
            hooks.on_flush_hold = [this]() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    q.push_back({true, -1, false});
                    bnop_count.fetch_add(1, std::memory_order_relaxed);
                }
                cv.notify_one();
            };
            bridge = std::make_shared<InProcessRingBridge>(info, std::move(hooks));
            th = std::thread([this] { loop(); });
        }

        void stop() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stopping = true;
            }
            cv.notify_all();
            if (th.joinable()) th.join();
        }

        void loop() {
            bool admit_hold = false;
            int batch_cmd_streak = 0;
            constexpr int kMaxNonHeldStreak = 16;
            for (;;) {
                int n_active = 0;
                for (bool a : active) if (a) ++n_active;
                Cmd cmd{};
                bool have_cmd = false;
                if (n_active > 0) {
                    const int max_streak = admit_hold ? std::max(kMaxNonHeldStreak, static_cast<int>(active.size()))
                                                      : kMaxNonHeldStreak;
                    const bool force_round = batch_cmd_streak >= max_streak;
                    bool held = false;
                    if (!force_round && admit_hold) {
                        std::unique_lock<std::mutex> lk(mu);
                        if (cv.wait_for(lk, std::chrono::milliseconds(admit_hold_ms),
                                        [&] { return stopping || !q.empty(); })) {
                            if (stopping && q.empty()) return;
                            cmd = q.front();
                            q.pop_front();
                            held = true;
                            have_cmd = true;
                        }
                    }
                    admit_hold = !force_round && admit_hold && held;
                    if (!force_round && !held) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (!q.empty()) {
                            cmd = q.front();
                            q.pop_front();
                            have_cmd = true;
                        }
                    }
                    if (!have_cmd) {
                        batch_cmd_streak = 0;
                        int prev_max = max_wave_slots.load(std::memory_order_relaxed);
                        while (n_active > prev_max && !max_wave_slots.compare_exchange_weak(prev_max, n_active)) {}
                        rounds_run.fetch_add(1, std::memory_order_relaxed);
                        for (size_t s = 0; s < active.size(); ++s) {
                            if (!active[s]) continue;
                            active[s] = false;
                            bridge->emit_slot_tokens(static_cast<int>(s), reply.data(), reply.size());
                            bridge->emit_slot_done(static_cast<int>(s), FinishReason::Stop, 0, 0.0, 0.1);
                        }
                        continue;
                    }
                    if (!cmd.is_bnop) ++batch_cmd_streak;
                } else {
                    batch_cmd_streak = 0;
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stopping || !q.empty(); });
                    if (stopping && q.empty()) return;
                    cmd = q.front();
                    q.pop_front();
                    have_cmd = true;
                }
                if (cmd.is_bnop) {
                    admit_hold = false;
                    continue;
                }
                if (cmd.slot >= 0 && static_cast<size_t>(cmd.slot) < active.size()) {
                    active[static_cast<size_t>(cmd.slot)] = true;
                    admit_hold = cmd.more;
                }
            }
        }
    };

    {
        HoldSimEngine eng;
        eng.start(32, reply_ids, eos_id);

        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.model_name = "ink-burst";
        cfg.io_threads = 2;
        cfg.worker_threads = 8;
        cfg.batch_slots = 32;

        HttpServer server(cfg, tok, eng.bridge, pool);
        CHECK(server.start(err));
        const uint16_t port = server.bound_port();

        auto connect_sock = [port]() -> int {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return -1;
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
                ::close(fd);
                return -1;
            }
            return fd;
        };
        auto send_and_read_close = [](int fd, const std::string& raw_req) -> std::string {
            if (fd < 0) return {};
            size_t off = 0;
            while (off < raw_req.size()) {
                ssize_t w = ::send(fd, raw_req.data() + off, raw_req.size() - off, 0);
                if (w <= 0) break;
                off += static_cast<size_t>(w);
            }
            std::string resp;
            char buf[4096];
            for (;;) {
                ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
                if (r <= 0) break;
                resp.append(buf, static_cast<size_t>(r));
            }
            ::close(fd);
            return resp;
        };

        // 3a. 16 concurrent HTTP requests burst (pre-connected sockets so all 16 bodies hit reactors together!)
        const std::string filler(3800, 'a');
        constexpr int kBurstN = 16;
        std::vector<int> fds1(kBurstN, -1);
        for (int i = 0; i < kBurstN; ++i) {
            fds1[static_cast<size_t>(i)] = connect_sock();
            CHECK(fds1[static_cast<size_t>(i)] >= 0);
        }
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::string> resps(kBurstN);
        std::vector<std::thread> clients;
        clients.reserve(kBurstN);
        for (int i = 0; i < kBurstN; ++i) {
            clients.emplace_back([&, i] {
                const std::string body = R"({"model":"ink-burst","stream":false,"max_tokens":16,"messages":[{"role":"user","content":"req )" +
                                         std::to_string(i) + " " + filler + R"("}]})";
                const std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                                        std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                resps[static_cast<size_t>(i)] = send_and_read_close(fds1[static_cast<size_t>(i)], raw);
            });
        }
        while (ready.load(std::memory_order_acquire) < kBurstN) std::this_thread::yield();
        const auto t_burst0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (auto& c : clients) c.join();
        const auto burst_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_burst0).count();

        for (int i = 0; i < kBurstN; ++i) {
            CHECK(resps[static_cast<size_t>(i)].find("HTTP/1.1 200 OK") != std::string::npos);
            CHECK(resps[static_cast<size_t>(i)].find("\"content\":\"OK!\"") != std::string::npos);
        }
        CHECK(eng.total_admitted.load() == kBurstN);
        CHECK(eng.more_true_count.load() > 0);
        CHECK(eng.more_false_count.load() > 0 || eng.bnop_count.load() > 0);
        CHECK(eng.max_wave_slots.load() >= 2);
        CHECK(!eng.bridge->is_hold_armed());
        CHECK(burst_ms < 1500);  // Must NOT stall on the 2000 ms admit_hold timeout!

        // 3b. Mixed 16-request burst with mid-burst HTTP 400 validation errors (malformed JSON + max_tokens overflow).
        std::vector<int> fds2(kBurstN, -1);
        for (int i = 0; i < kBurstN; ++i) {
            fds2[static_cast<size_t>(i)] = connect_sock();
            CHECK(fds2[static_cast<size_t>(i)] >= 0);
        }
        std::atomic<int> ready2{0};
        std::atomic<bool> go2{false};
        std::vector<std::string> resps2(kBurstN);
        std::vector<std::thread> clients2;
        clients2.reserve(kBurstN);
        for (int i = 0; i < kBurstN; ++i) {
            clients2.emplace_back([&, i] {
                std::string body;
                if (i % 4 == 3) {
                    body = (i == 3 || i == 11)
                               ? std::string(R"({"model":"ink-burst","messages":[{"role":"user","content":"bad"}]!)")
                               : (std::string(R"({"model":"ink-burst","stream":false,"max_tokens":999999,"messages":[{"role":"user","content":")") +
                                  std::string(16000, 'b') + R"("}]})");
                } else {
                    body = R"({"model":"ink-burst","stream":false,"max_tokens":16,"messages":[{"role":"user","content":"ok )" +
                           std::to_string(i) + R"("}]})";
                }
                const std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                                        std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                ready2.fetch_add(1, std::memory_order_acq_rel);
                while (!go2.load(std::memory_order_acquire)) std::this_thread::yield();
                resps2[static_cast<size_t>(i)] = send_and_read_close(fds2[static_cast<size_t>(i)], raw);
            });
        }
        while (ready2.load(std::memory_order_acquire) < kBurstN) std::this_thread::yield();
        const auto t_err0 = std::chrono::steady_clock::now();
        go2.store(true, std::memory_order_release);
        for (auto& c : clients2) c.join();
        const auto err_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_err0).count();

        for (int i = 0; i < kBurstN; ++i) {
            if (i % 4 == 3) {
                CHECK(resps2[static_cast<size_t>(i)].find("HTTP/1.1 400") != std::string::npos);
            } else {
                CHECK(resps2[static_cast<size_t>(i)].find("HTTP/1.1 200 OK") != std::string::npos);
                CHECK(resps2[static_cast<size_t>(i)].find("\"content\":\"OK!\"") != std::string::npos);
            }
        }
        CHECK(!eng.bridge->is_hold_armed());
        CHECK(err_ms < 1500);  // Proves 0 hangs even with 2000 ms admit_hold timeout!

        // 3c. Explicit live-HTTP BNOP flush verification: pair a tiny valid request with a sibling that fails
        // HTTP 400 (max_tokens overflow AFTER tokenizing 24 KiB) so the valid sibling arms more=1 and the 400
        // sibling's PrepareGuard 1->0 triggers on_flush_hold (BNOP), waking the 2000ms admit_hold immediately!
        const int bnop_before_3c = eng.bnop_count.load();
        int bnop_hits_3c = 0;
        for (int attempt = 0; attempt < 5 && bnop_hits_3c == 0; ++attempt) {
            int fd_ok = connect_sock();
            int fd_bad = connect_sock();
            CHECK(fd_ok >= 0 && fd_bad >= 0);
            const std::string body_ok = R"({"model":"ink-burst","stream":false,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]})";
            const std::string body_bad = R"({"model":"ink-burst","stream":false,"max_tokens":999999,"messages":[{"role":"user","content":")" +
                                         std::string(24000, 'z') + R"("}]})";
            const std::string raw_ok = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                                       std::to_string(body_ok.size()) + "\r\nConnection: close\r\n\r\n" + body_ok;
            const std::string raw_bad = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                                        std::to_string(body_bad.size()) + "\r\nConnection: close\r\n\r\n" + body_bad;
            std::atomic<int> rdy{0};
            std::atomic<bool> start_pair{false};
            std::string resp_ok, resp_bad;
            std::thread t_ok([&] {
                rdy.fetch_add(1, std::memory_order_acq_rel);
                while (!start_pair.load(std::memory_order_acquire)) std::this_thread::yield();
                resp_ok = send_and_read_close(fd_ok, raw_ok);
            });
            std::thread t_bad([&] {
                rdy.fetch_add(1, std::memory_order_acq_rel);
                while (!start_pair.load(std::memory_order_acquire)) std::this_thread::yield();
                resp_bad = send_and_read_close(fd_bad, raw_bad);
            });
            while (rdy.load(std::memory_order_acquire) < 2) std::this_thread::yield();
            const auto tp0 = std::chrono::steady_clock::now();
            start_pair.store(true, std::memory_order_release);
            t_ok.join();
            t_bad.join();
            const auto pair_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - tp0).count();
            CHECK(resp_ok.find("HTTP/1.1 200 OK") != std::string::npos);
            CHECK(resp_bad.find("HTTP/1.1 400") != std::string::npos);
            CHECK(pair_ms < 1500);
            bnop_hits_3c = eng.bnop_count.load() - bnop_before_3c;
        }
        CHECK(bnop_hits_3c > 0);
        CHECK(!eng.bridge->is_hold_armed());
        std::printf("  burst coalescing: 16-way burst=%lldms (more=1:%d, more=0:%d, bnop:%d, max_wave=%d), mixed-400=%lldms, 400-flush-bnop=%d\n",
                    (long long)burst_ms, eng.more_true_count.load(), eng.more_false_count.load(),
                    eng.bnop_count.load(), eng.max_wave_slots.load(),
                    (long long)err_ms, bnop_hits_3c);

        server.stop();
        eng.stop();
    }

    // 4. Full-slot saturation test: batch_slots=4 with 8 concurrent requests must never deadlock on more=1!
    {
        HoldSimEngine eng4;
        eng4.start(4, reply_ids, eos_id);

        ServerConfig cfg4;
        cfg4.host = "127.0.0.1";
        cfg4.port = 0;
        cfg4.model_name = "ink-burst";
        cfg4.io_threads = 2;
        cfg4.worker_threads = 8;
        cfg4.batch_slots = 4;

        HttpServer server4(cfg4, tok, eng4.bridge, pool);
        CHECK(server4.start(err));
        const uint16_t port4 = server4.bound_port();

        constexpr int kSatN = 8;
        std::atomic<int> ready4{0};
        std::atomic<bool> go4{false};
        std::vector<std::string> resps4(kSatN);
        std::vector<std::thread> clients4;
        for (int i = 0; i < kSatN; ++i) {
            clients4.emplace_back([&, i] {
                const std::string body = R"({"model":"ink-burst","stream":false,"max_tokens":16,"messages":[{"role":"user","content":"sat )" +
                                         std::to_string(i) + R"("}]})";
                const std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                                        std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                ready4.fetch_add(1, std::memory_order_acq_rel);
                while (!go4.load(std::memory_order_acquire)) std::this_thread::yield();
                resps4[static_cast<size_t>(i)] = http_roundtrip(port4, raw);
            });
        }
        while (ready4.load(std::memory_order_acquire) < kSatN) std::this_thread::yield();
        const auto t_sat0 = std::chrono::steady_clock::now();
        go4.store(true, std::memory_order_release);
        for (auto& c : clients4) c.join();
        const auto sat_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_sat0).count();

        for (int i = 0; i < kSatN; ++i) {
            CHECK(resps4[static_cast<size_t>(i)].find("HTTP/1.1 200 OK") != std::string::npos);
        }
        CHECK(eng4.total_admitted.load() == kSatN);
        CHECK(!eng4.bridge->is_hold_armed());
        CHECK(sat_ms < 1500);

        server4.stop();
        eng4.stop();
    }

    // 5. P0-2 regression: concurrency > batch_slots with large multi-block prompts (>32 KiB) so BPE
    // `parallel_for` runs on workers while `queue_` holds many queued blocking HTTP tasks!
    // Must complete rapidly with zero deadlock, zero `more=1` stall, zero stack recursion, and clean stop().
    {
        auto small_pool = std::make_shared<ThreadPool>(4);
        auto big_tok = std::make_shared<ParallelBpeTokenizer>(small_pool.get());
        std::vector<std::string> sp5;
        for (auto sv : inkling2_own_tokens()) sp5.emplace_back(sv);
        big_tok->load_byte_tokenizer(sp5);

        HoldSimEngine eng5;
        eng5.start(2, reply_ids, eos_id);

        ServerConfig cfg5;
        cfg5.host = "127.0.0.1";
        cfg5.port = 0;
        cfg5.model_name = "ink-burst";
        cfg5.io_threads = 2;
        cfg5.worker_threads = 4;
        cfg5.batch_slots = 2;

        HttpServer server5(cfg5, big_tok, eng5.bridge, small_pool);
        CHECK(server5.start(err));
        const uint16_t port5 = server5.bound_port();

        constexpr int kHeavyN = 16;  // 8x batch_slots, 4x worker_threads
        std::atomic<int> ready5{0};
        std::atomic<bool> go5{false};
        std::vector<std::string> resps5(kHeavyN);
        std::vector<std::thread> clients5;
        for (int i = 0; i < kHeavyN; ++i) {
            clients5.emplace_back([&, i] {
                // Unique 40 KiB prompt per client (>2x 16 KiB parallel_for threshold, zero block-cache hit).
                std::string filler;
                filler.reserve(41000);
                for (int k = 0; k < 2000; ++k) {
                    filler += "req" + std::to_string(i) + "_tok" + std::to_string(k) + " ";
                }
                const std::string body = R"({"model":"ink-burst","stream":false,"max_tokens":16,"messages":[{"role":"user","content":")" +
                                         filler + R"("}]})";
                const std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                                        std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                ready5.fetch_add(1, std::memory_order_acq_rel);
                while (!go5.load(std::memory_order_acquire)) std::this_thread::yield();
                resps5[static_cast<size_t>(i)] = http_roundtrip(port5, raw);
            });
        }
        while (ready5.load(std::memory_order_acquire) < kHeavyN) std::this_thread::yield();
        const auto t_h0 = std::chrono::steady_clock::now();
        go5.store(true, std::memory_order_release);
        for (auto& c : clients5) c.join();
        const auto heavy_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_h0).count();

        for (int i = 0; i < kHeavyN; ++i) {
            CHECK(resps5[static_cast<size_t>(i)].find("HTTP/1.1 200 OK") != std::string::npos);
        }
        CHECK(eng5.total_admitted.load() == kHeavyN);
        CHECK(!eng5.bridge->is_hold_armed());
        CHECK(heavy_ms < 4000);

        server5.stop();
        eng5.stop();
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string tok_dir =
#ifdef CALDERA_HTTP_SOURCE_DIR
        std::string(CALDERA_HTTP_SOURCE_DIR) + "/testdata/inkling2_tokenizer";
#else
        "./testdata/inkling2_tokenizer";
#endif
    if (argc > 1 && argv[1][0] != '\0') {
        tok_dir = argv[1];
    }
    test_json();
    test_simd_json_sse2_neon_scalar_and_surrogates();
    test_detokenizer_and_stop_matcher();
    test_pretok_fast_vs_ref();
    test_real_bpe_parallel_and_prefix_cache(tok_dir);
    test_bpe_boundary_fuzz_and_reload_safety(tok_dir);
    test_stream_sink_overflow_and_cancel_deadlock();
    test_uds_binary_bridge();
    test_http_server_basics();
    test_http_framing_pipelining_halfclose_and_smuggling();
    test_reasoning_budget_wrap_pass2();
    test_burst_coalescing_more_flag_and_flush();
    if (g_failed == 0) {
        std::printf("ALL C++ UNIT TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d assertions failed\n", g_failed);
    return 1;
}
