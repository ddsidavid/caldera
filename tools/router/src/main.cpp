#include "caldera_router/consistent_hash.hpp"
#include "caldera_router/health_probe.hpp"
#include "caldera_router/proxy_server.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop_requested{false};

void signal_handler(int) {
    g_stop_requested.store(true);
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "caldera-router — Multi-GPU Prefix-Aware Consistent Bounded-Load HTTP/SSE Reverse Proxy\n\n"
        "Usage:\n"
        "  %s --backend HOST:PORT [--backend HOST:PORT ...] [options]\n\n"
        "Options:\n"
        "  --host HOST                  Bind address (default: 127.0.0.1)\n"
        "  --port PORT                  Listen port (default: 8080)\n"
        "  --backend HOST:PORT          Add a GPU backend (repeatable)\n"
        "  --backends H1:P1,H2:P2,...   Comma-separated list of GPU backends\n"
        "  --canonical-tools            Canonicalize MCP/OpenAI tools order & JSON schema keys before hashing\n"
        "  --prefix-window-bytes N      Prefix window size in bytes for Block-0 hashing (default: 1024)\n"
        "  --load-factor F              CH-BL bounded load cap multiplier >= 1.0 (default: 1.25)\n"
        "  --vnodes N                   Virtual nodes per backend on consistent ring (default: 128)\n"
        "  --health-path PATH           Active health probe HTTP path (default: /health)\n"
        "  --health-interval-ms MS      Health probe interval in ms (default: 2000)\n"
        "  --health-timeout-ms MS       Health probe timeout in ms (default: 1000)\n"
        "  --unhealthy-threshold N      Consecutive probe failures to mark unhealthy (default: 2)\n"
        "  --healthy-threshold N        Consecutive probe successes to restore healthy (default: 1)\n"
        "  --connect-timeout-ms MS      Backend TCP connect timeout in ms (default: 3000)\n"
        "  -h, --help                   Show this help message\n",
        argv0);
}

void split_and_push_backends(const std::string& csv, std::vector<std::string>& out) {
    size_t start = 0;
    while (start <= csv.size()) {
        const auto comma = csv.find(',', start);
        const std::string item = (comma == std::string::npos)
            ? csv.substr(start)
            : csv.substr(start, comma - start);
        if (!item.empty()) out.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    using namespace caldera::router;

    ProxyServerConfig proxy_cfg{};
    HealthProbeConfig health_cfg{};
    double load_factor = 1.25;
    size_t vnodes = 128;
    std::vector<std::string> backend_specs;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: %s requires a value\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--host") {
            proxy_cfg.bind_host = need_val("--host");
        } else if (arg == "--port") {
            proxy_cfg.bind_port = static_cast<uint16_t>(std::atoi(need_val("--port")));
        } else if (arg == "--backend") {
            backend_specs.push_back(need_val("--backend"));
        } else if (arg == "--backends") {
            split_and_push_backends(need_val("--backends"), backend_specs);
        } else if (arg == "--canonical-tools") {
            proxy_cfg.key_opts.canonical_tools = true;
        } else if (arg == "--prefix-window-bytes") {
            proxy_cfg.key_opts.prefix_window_bytes = static_cast<size_t>(std::strtoull(need_val("--prefix-window-bytes"), nullptr, 10));
        } else if (arg == "--load-factor") {
            load_factor = std::atof(need_val("--load-factor"));
        } else if (arg == "--vnodes") {
            vnodes = static_cast<size_t>(std::strtoull(need_val("--vnodes"), nullptr, 10));
        } else if (arg == "--health-path") {
            health_cfg.path = need_val("--health-path");
        } else if (arg == "--health-interval-ms") {
            health_cfg.interval_ms = std::atoi(need_val("--health-interval-ms"));
        } else if (arg == "--health-timeout-ms") {
            health_cfg.timeout_ms = std::atoi(need_val("--health-timeout-ms"));
        } else if (arg == "--unhealthy-threshold") {
            health_cfg.unhealthy_threshold = std::atoi(need_val("--unhealthy-threshold"));
        } else if (arg == "--healthy-threshold") {
            health_cfg.healthy_threshold = std::atoi(need_val("--healthy-threshold"));
        } else if (arg == "--connect-timeout-ms") {
            proxy_cfg.connect_timeout_ms = std::atoi(need_val("--connect-timeout-ms"));
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (backend_specs.empty()) {
        std::fprintf(stderr, "Error: at least one --backend HOST:PORT is required.\n");
        print_usage(argv[0]);
        return 2;
    }

    ConsistentHashRouter router(load_factor, vnodes);
    for (const auto& spec : backend_specs) {
        const auto ep = parse_backend_spec(spec);
        if (!ep) {
            std::fprintf(stderr, "Error: invalid backend '%s' (expected host:port)\n", spec.c_str());
            return 2;
        }
        router.add_backend(*ep, true);
    }

    HealthProber prober(router, health_cfg);
    ProxyServer server(router, proxy_cfg);

    if (!server.start()) {
        std::fprintf(stderr, "Error: failed to bind %s:%u\n",
                     proxy_cfg.bind_host.c_str(), static_cast<unsigned>(proxy_cfg.bind_port));
        return 1;
    }

    prober.start();

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    std::fprintf(stdout,
        "[caldera-router] listening on http://%s:%u (%zu backends, CH-BL cap=%.2fx, vnodes=%zu, canonical_tools=%s)\n",
        proxy_cfg.bind_host.c_str(),
        static_cast<unsigned>(server.bound_port()),
        backend_specs.size(),
        load_factor,
        vnodes,
        proxy_cfg.key_opts.canonical_tools ? "on" : "off");
    std::fflush(stdout);

    while (!g_stop_requested.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::fprintf(stdout, "[caldera-router] shutting down...\n");
    std::fflush(stdout);
    prober.stop();
    server.stop();
    return 0;
}
