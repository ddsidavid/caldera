#include "caldera_arena/runner.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "caldera_arena_driver — Neutral Compiled C++20 OpenAI HTTP/1.1 + SSE Benchmark Client\n\n"
        "Usage:\n"
        "  %s --url http://127.0.0.1:8080 [options]\n\n"
        "Options:\n"
        "  --url URL                    Server base URL (default: http://127.0.0.1:8080)\n"
        "  --endpoint PATH              /v1/chat/completions or /v1/completions (default: /v1/chat/completions)\n"
        "  --model NAME                 Model name in request JSON (default: inkling-2-mini)\n"
        "  --api-key KEY                Optional Bearer API key\n"
        "  -H \"Name: Value\"             Extra HTTP request header (repeatable)\n"
        "  --label NAME                 Run label embedded in JSON report (default: arena)\n"
        "  --mode MODE                  cold | warm | multi-turn | mixed-qos (default: warm)\n"
        "  --concurrency N              Concurrent streaming clients 1..128 (default: 1)\n"
        "  --fg-concurrency N           Foreground concurrency alias for mixed-qos mode\n"
        "  --requests N                 Total foreground requests (default: concurrency)\n"
        "  --turns N                    Sequential turns per worker in multi-turn mode (default: 3)\n"
        "  --warmup N                   Separate warmup requests before timed run (default: 0)\n"
        "  --prompts FILE.jsonl         JSONL prompt dataset (else synthetic generator)\n"
        "  --prompt-tokens N            Target synthetic prompt tokens (default: 256)\n"
        "  --shared-prefix-tokens N     Shared Block-0 prefix tokens in warm/multi-turn/mixed-qos\n"
        "  --num-tools N                Number of synthetic MCP tool schemas to attach (default: 0)\n"
        "  --max-tokens N               max_tokens per request (default: 128)\n"
        "  --temperature F              Sampling temperature (default: 0.0)\n"
        "  --top-p F                    Nucleus top_p (default: 0.95)\n"
        "  --bg-cold-prompt SPEC        Enable Mixed-Load QoS mode: path to prompt file or 'synthetic'\n"
        "  --bg-cold-tokens N           Synthetic background cold prompt tokens (default: 48635)\n"
        "  --bg-max-tokens N            max_tokens for background cold prompt (default: 16)\n"
        "  --bg-count N                 Number of background cold bursts to inject (default: 1)\n"
        "  --bg-delay-ms MS             Delay before launching background cold burst (default: 500)\n"
        "  --timeout-s SEC              Per-request read timeout in seconds (default: 300)\n"
        "  --no-stream-usage            Omit stream_options.include_usage from requests\n"
        "  --output FILE.json           Write full machine-readable JSON metrics report\n"
        "  --save-responses FILE.jsonl  Save verbatim streamed outputs for executable grading\n"
        "  -h, --help                   Show this help message\n",
        argv0);
}

} // namespace

int main(int argc, char** argv) {
    using namespace caldera::arena;

    std::signal(SIGPIPE, SIG_IGN);

    ArenaConfig cfg{};
    bool explicit_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: %s requires a value\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--url") {
            cfg.url = need("--url");
        } else if (arg == "--endpoint") {
            cfg.endpoint = need("--endpoint");
        } else if (arg == "--model") {
            cfg.model = need("--model");
        } else if (arg == "--api-key") {
            cfg.api_key = need("--api-key");
        } else if (arg == "-H" || arg == "--header") {
            const std::string h = need("-H");
            const auto colon = h.find(':');
            if (colon != std::string::npos) {
                std::string k = h.substr(0, colon);
                std::string v = h.substr(colon + 1);
                while (!v.empty() && v.front() == ' ') v.erase(v.begin());
                cfg.extra_headers.emplace_back(std::move(k), std::move(v));
            }
        } else if (arg == "--label") {
            cfg.label = need("--label");
        } else if (arg == "--mode") {
            const std::string m = need("--mode");
            explicit_mode = true;
            if (m == "cold") cfg.mode = RunMode::Cold;
            else if (m == "warm") cfg.mode = RunMode::Warm;
            else if (m == "multi-turn") cfg.mode = RunMode::MultiTurn;
            else if (m == "mixed-qos") cfg.mode = RunMode::MixedQoS;
            else {
                std::fprintf(stderr, "Error: unknown --mode '%s'\n", m.c_str());
                return 2;
            }
        } else if (arg == "--concurrency" || arg == "--fg-concurrency") {
            cfg.concurrency = static_cast<size_t>(std::strtoull(need(arg.c_str()), nullptr, 10));
        } else if (arg == "--requests") {
            cfg.total_requests = static_cast<size_t>(std::strtoull(need("--requests"), nullptr, 10));
        } else if (arg == "--turns") {
            cfg.turns = static_cast<size_t>(std::strtoull(need("--turns"), nullptr, 10));
        } else if (arg == "--warmup") {
            cfg.warmup_requests = static_cast<size_t>(std::strtoull(need("--warmup"), nullptr, 10));
        } else if (arg == "--prompts") {
            cfg.prompts_jsonl_path = need("--prompts");
        } else if (arg == "--prompt-tokens") {
            cfg.prompt_tokens = static_cast<size_t>(std::strtoull(need("--prompt-tokens"), nullptr, 10));
        } else if (arg == "--shared-prefix-tokens") {
            cfg.shared_prefix_tokens = static_cast<size_t>(std::strtoull(need("--shared-prefix-tokens"), nullptr, 10));
        } else if (arg == "--num-tools") {
            cfg.num_tools = static_cast<size_t>(std::strtoull(need("--num-tools"), nullptr, 10));
        } else if (arg == "--max-tokens") {
            cfg.max_tokens = static_cast<size_t>(std::strtoull(need("--max-tokens"), nullptr, 10));
        } else if (arg == "--temperature") {
            cfg.temperature = std::atof(need("--temperature"));
        } else if (arg == "--top-p") {
            cfg.top_p = std::atof(need("--top-p"));
        } else if (arg == "--bg-cold-prompt") {
            cfg.bg_cold_prompt_spec = need("--bg-cold-prompt");
            if (!explicit_mode) cfg.mode = RunMode::MixedQoS;
        } else if (arg == "--bg-cold-tokens") {
            cfg.bg_cold_tokens = static_cast<size_t>(std::strtoull(need("--bg-cold-tokens"), nullptr, 10));
        } else if (arg == "--bg-max-tokens") {
            cfg.bg_max_tokens = static_cast<size_t>(std::strtoull(need("--bg-max-tokens"), nullptr, 10));
        } else if (arg == "--bg-count") {
            cfg.bg_count = static_cast<size_t>(std::strtoull(need("--bg-count"), nullptr, 10));
        } else if (arg == "--bg-delay-ms") {
            cfg.bg_delay_ms = std::atoi(need("--bg-delay-ms"));
        } else if (arg == "--timeout-s") {
            cfg.read_timeout_ms = std::atoi(need("--timeout-s")) * 1000;
        } else if (arg == "--no-stream-usage") {
            cfg.include_stream_usage = false;
        } else if (arg == "--output") {
            cfg.output_json_path = need("--output");
        } else if (arg == "--save-responses") {
            cfg.save_responses_jsonl_path = need("--save-responses");
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!parse_http_url(cfg.url)) {
        std::fprintf(stderr, "Error: invalid --url '%s' (expected http://host:port)\n", cfg.url.c_str());
        return 2;
    }

    const ArenaRunOutput out = run_arena_benchmark(cfg);
    std::fprintf(stdout, "%s", report_summary_text(out.report).c_str());
    if (!cfg.output_json_path.empty()) {
        std::fprintf(stdout, "Wrote JSON report: %s\n", cfg.output_json_path.c_str());
    }

    return (out.report.error_requests == 0 && out.report.cold_cache_violations == 0) ? 0 : 1;
}
