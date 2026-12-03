#include "caldera_http/bpe_tokenizer.hpp"
#include "caldera_http/config.hpp"
#include "caldera_http/http_server.hpp"
#include "caldera_http/inkling2_template.hpp"
#include "caldera_http/runtime_bridge.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0;
}
}  // namespace

int main(int argc, char** argv) {
    caldera::http::ServerConfig cfg;
    cfg.canonical_tools = env_flag_on("CALDERA_CANONICAL_TOOLS");
    cfg.mcp_guard = env_flag_on("CALDERA_MCP_GUARD");
    bool mock_mode = true;
    int mock_gen_tokens = 32;
    std::string mock_script;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--host") cfg.host = next();
        else if (a == "--port") cfg.port = static_cast<uint16_t>(std::atoi(next().c_str()));
        else if (a == "--model") cfg.model_name = next();
        else if (a == "--tokenizer-dir") cfg.tokenizer_dir = next();
        else if (a == "--io-threads") cfg.io_threads = static_cast<size_t>(std::atoi(next().c_str()));
        else if (a == "--workers") cfg.worker_threads = static_cast<size_t>(std::atoi(next().c_str()));
        else if (a == "--batch") cfg.batch_slots = static_cast<size_t>(std::atoi(next().c_str()));
        else if (a == "--fallback-url") {
            std::string u = next();
            if (u.starts_with("http://")) u = u.substr(7);
            const size_t col = u.rfind(':');
            if (col != std::string::npos) {
                cfg.fallback_host = u.substr(0, col);
                cfg.fallback_port = static_cast<uint16_t>(std::atoi(u.substr(col + 1).c_str()));
            }
        } else if (a == "--uds") {
            cfg.uds_path = next();
            mock_mode = false;
        } else if (a == "--api-key") cfg.api_key = next();
        else if (a == "--canonical-tools") cfg.canonical_tools = true;
        else if (a == "--mcp-guard") cfg.mcp_guard = true;
        else if (a == "--fit-max-tokens") cfg.fit_max_tokens = true;
        else if (a == "--no-grammar") cfg.grammar_enabled = false;
        else if (a == "--more-samplers") cfg.more_samplers = (next() == "on");
        else if (a == "--gbnf-grammar") cfg.gbnf_grammar = (next() == "on");
        else if (a == "--mock-tokens") mock_gen_tokens = std::atoi(next().c_str());
        else if (a == "--mock-script") mock_script = next();
        else if (a == "--help" || a == "-h") {
            std::printf("usage: caldera-http-cpp [--host 127.0.0.1] [--port 8080] [--tokenizer-dir DIR]\n"
                        "                        [--uds PATH] [--fallback-url http://127.0.0.1:8081]\n"
                        "                        [--io-threads 4] [--workers N] [--batch 64]\n"
                        "                        [--mock-script TEXT] [--mock-tokens 32]\n");
            return 0;
        }
    }

    auto pool = std::make_shared<caldera::http::ThreadPool>(cfg.worker_threads);
    auto tok = std::make_shared<caldera::http::ParallelBpeTokenizer>(pool.get(), cfg.block_cache_mib << 20);
    std::string err;
    if (!cfg.tokenizer_dir.empty()) {
        if (!tok->load_dir(cfg.tokenizer_dir, err)) {
            std::fprintf(stderr, "[caldera-http-cpp] tokenizer load failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[caldera-http-cpp] loaded Inkling-2 BPE tokenizer (%zu vocab)\n", tok->vocab_size());
    } else {
        std::vector<std::string> specials;
        for (auto sv : caldera::http::inkling2_own_tokens()) specials.emplace_back(sv);
        tok->load_byte_tokenizer(specials);
        std::printf("[caldera-http-cpp] using built-in Inkling-2 byte tokenizer (%zu vocab)\n", tok->vocab_size());
    }

    std::shared_ptr<caldera::http::IRuntimeBridge> bridge;
    if (!mock_mode && !cfg.uds_path.empty()) {
        auto uds = std::make_shared<caldera::http::UdsBinaryBridge>(cfg.uds_path);
        if (!uds->connect(err)) {
            std::fprintf(stderr, "[caldera-http-cpp] UDS connect failed: %s\n", err.c_str());
            return 1;
        }
        bridge = std::move(uds);
    } else {
        caldera::http::MockRuntimeBridge::Options mopts;
        mopts.info.max_context = 262144;
        mopts.info.slot_context = 262144;
        mopts.info.batch_slots = static_cast<int>(cfg.batch_slots);
        mopts.info.model_name = cfg.model_name;
        const int32_t eos_id = tok->find_special_id("<|content_model_end_sampling|>");
        if (eos_id >= 0) {
            mopts.info.eos_ids.push_back(eos_id);
            mopts.eos_token_id = eos_id;
        }
        mopts.default_gen_tokens = mock_gen_tokens;
        if (!mock_script.empty()) {
            std::vector<int32_t> ids;
            if (tok->encode(mock_script, true, {}, ids, err)) {
                if (eos_id >= 0) ids.push_back(eos_id);
                mopts.scripts.push_back(std::move(ids));
            }
        }
        bridge = std::make_shared<caldera::http::MockRuntimeBridge>(std::move(mopts));
    }

    caldera::http::HttpServer server(cfg, tok, bridge, pool);
    if (!server.start(err)) {
        std::fprintf(stderr, "[caldera-http-cpp] server start failed: %s\n", err.c_str());
        return 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::printf("[caldera-http-cpp] listening on http://%s:%u (io=%zu workers=%zu batch=%zu)\n",
                cfg.host.c_str(), server.bound_port(), cfg.io_threads, pool->size(), cfg.batch_slots);
    std::fflush(stdout);

    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    server.stop();
    return 0;
}
