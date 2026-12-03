#include "caldera_arena/runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

namespace caldera::arena {

namespace {

using Clock = std::chrono::steady_clock;

class StartBarrier {
public:
    explicit StartBarrier(size_t count) : remaining_(count) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mu_);
        if (--remaining_ == 0) {
            cv_.notify_all();
        } else {
            cv_.wait(lk, [this] { return remaining_ == 0; });
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    size_t remaining_ = 0;
};

bool is_completions_ep(const std::string& ep) {
    return ep.find("/chat/") == std::string::npos && ep.find("/completions") != std::string::npos;
}

std::string load_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

std::string run_mode_name(RunMode m) {
    switch (m) {
        case RunMode::Cold: return "cold";
        case RunMode::Warm: return "warm";
        case RunMode::MultiTurn: return "multi-turn";
        case RunMode::MixedQoS: return "mixed-qos";
    }
    return "warm";
}

ArenaRunOutput run_arena_benchmark(const ArenaConfig& cfg) {
    ArenaRunOutput out{};

    const auto parsed_url = parse_http_url(cfg.url);
    SseRequestOptions sse_opts{};
    if (parsed_url) {
        sse_opts.host = parsed_url->host;
        sse_opts.port = parsed_url->port;
        sse_opts.path = parsed_url->base_path + cfg.endpoint;
    } else {
        sse_opts.path = cfg.endpoint;
    }
    sse_opts.api_key = cfg.api_key;
    sse_opts.extra_headers = cfg.extra_headers;
    sse_opts.connect_timeout_ms = cfg.connect_timeout_ms;
    sse_opts.read_timeout_ms = cfg.read_timeout_ms;
    sse_opts.capture_text = (!cfg.save_responses_jsonl_path.empty() || cfg.mode == RunMode::MultiTurn);
    sse_opts.expected_max_tokens = cfg.max_tokens;

    PromptPayloadOptions payload_opts{};
    payload_opts.model = cfg.model;
    payload_opts.endpoint = cfg.endpoint;
    payload_opts.max_tokens = cfg.max_tokens;
    payload_opts.temperature = cfg.temperature;
    payload_opts.top_p = cfg.top_p;
    payload_opts.include_stream_usage = cfg.include_stream_usage;

    const size_t conc = std::clamp<size_t>(cfg.concurrency, 1, 128);
    const bool use_completions = is_completions_ep(cfg.endpoint);

    std::vector<LoadedPromptItem> jsonl_items;
    if (!cfg.prompts_jsonl_path.empty()) {
        jsonl_items = load_prompts_jsonl(cfg.prompts_jsonl_path);
    }

    // Shared Block-0 prefix (for warm / multi-turn / mixed-qos foreground traffic)
    // Subtract estimated tool schema tokens (~tools_json.size()/4) from synthetic filler so
    // `--prompt-tokens 57484 --num-tools 138` totals ~57,484 tokens (not ~75.5K!).
    const std::string shared_tools = use_completions ? std::string{} : build_mcp_tools_json(cfg.num_tools, 42);
    const size_t shared_tools_tok = shared_tools.size() / 4;
    const size_t target_shared_tok = (cfg.shared_prefix_tokens > 0)
        ? cfg.shared_prefix_tokens
        : (cfg.mode == RunMode::Warm || cfg.mode == RunMode::MultiTurn || cfg.mode == RunMode::MixedQoS
               ? std::min<size_t>(cfg.prompt_tokens, std::max<size_t>(cfg.prompt_tokens * 3 / 4, 32))
               : 0);
    const size_t shared_sys_tok = (target_shared_tok > shared_tools_tok)
        ? (target_shared_tok - shared_tools_tok)
        : 0;
    const size_t shared_tok = std::max(target_shared_tok, shared_tools_tok);
    const std::string shared_system = (shared_sys_tok > 0)
        ? ("You are a deterministic systems engineering assistant.\n" + generate_synthetic_text(shared_sys_tok, 777))
        : std::string{};

    auto build_fg_body = [&](size_t req_idx, size_t worker_idx) -> std::string {
        if (!jsonl_items.empty()) {
            const auto& item = jsonl_items[req_idx % jsonl_items.size()];
            return materialize_jsonl_request(item, payload_opts, cfg.mode == RunMode::Cold);
        }
        if (cfg.mode == RunMode::Cold) {
            const std::string raw_nonce = generate_cold_nonce();
            const std::string nonce = "[COLD-NONCE:" + raw_nonce + "]\n";
            if (use_completions) {
                const std::string body_txt = nonce + generate_synthetic_text(cfg.prompt_tokens, 10000 + req_idx);
                return build_completion_request_json(payload_opts, body_txt);
            }
            // P0-4: Generate per-request unique cold tool descriptions with cryptographic nonce in
            // tool #0 so chat templates that render `tools` BEFORE `system` never hit prefix cache!
            const std::string cold_tools = build_mcp_tools_json(cfg.num_tools, 10000 + req_idx, raw_nonce);
            const size_t cold_tools_tok = cold_tools.size() / 4;
            const size_t filler_tok = (cfg.prompt_tokens > cold_tools_tok + 32)
                ? (cfg.prompt_tokens - cold_tools_tok)
                : 32;
            const std::string body_txt = nonce + generate_synthetic_text(filler_tok, 10000 + req_idx);
            std::vector<ChatMessage> msgs;
            msgs.push_back(ChatMessage{"system", body_txt});
            msgs.push_back(ChatMessage{"user", "Summarize the key invariants in this specification concisely."});
            return build_chat_request_json(payload_opts, msgs, cold_tools);
        }
        // Warm mode: shared Block-0 system + tools, unique per-user suffix
        const size_t uniq_tok = (cfg.prompt_tokens > shared_tok) ? (cfg.prompt_tokens - shared_tok) : 24;
        const std::string user_txt = "Request #" + std::to_string(req_idx) + " (worker " +
                                     std::to_string(worker_idx) + "): " +
                                     generate_synthetic_text(uniq_tok, 50000 + req_idx);
        if (use_completions) {
            return build_completion_request_json(payload_opts, shared_system + "\n" + user_txt);
        }
        std::vector<ChatMessage> msgs;
        if (!shared_system.empty()) {
            msgs.push_back(ChatMessage{"system", shared_system});
        }
        msgs.push_back(ChatMessage{"user", user_txt});
        return build_chat_request_json(payload_opts, msgs, shared_tools);
    };

    // --- Separate Warmup Phase (Anti-Gaming Rule #9) ---
    double warmup_duration_s = 0.0;
    if (cfg.warmup_requests > 0) {
        const auto w_t0 = Clock::now();
        for (size_t w = 0; w < cfg.warmup_requests; ++w) {
            PromptPayloadOptions wopts = payload_opts;
            wopts.max_tokens = std::min<size_t>(cfg.max_tokens, 16);
            std::string wbody;
            if (use_completions) {
                wbody = build_completion_request_json(wopts, "Warmup request " + std::to_string(w));
            } else {
                wbody = build_chat_request_json(wopts, {ChatMessage{"user", "Warmup ping " + std::to_string(w)}});
            }
            (void)execute_sse_request(sse_opts, wbody, w_t0, w, RequestRole::Warmup, 0);
        }
        warmup_duration_s = std::chrono::duration<double>(Clock::now() - w_t0).count();
    }

    // --- Measured Phase ---
    std::mutex results_mu;
    std::vector<RequestResult> results;

    const auto bench_t0 = Clock::now();

    if (cfg.mode == RunMode::MixedQoS) {
        // Mixed-Load QoS: launch `conc` steady foreground decoders + inject background giant cold prompt(s)
        StartBarrier barrier(conc);
        std::vector<std::thread> fg_threads;
        fg_threads.reserve(conc);

        const size_t fg_iters_per_worker = (cfg.total_requests > conc) ? ((cfg.total_requests + conc - 1) / conc) : 1;

        for (size_t w = 0; w < conc; ++w) {
            fg_threads.emplace_back([&, w] {
                barrier.arrive_and_wait();
                for (size_t it = 0; it < fg_iters_per_worker; ++it) {
                    const size_t req_id = w * fg_iters_per_worker + it;
                    const std::string body = build_fg_body(req_id, w);
                    RequestResult rr = execute_sse_request(sse_opts, body, bench_t0, req_id, RequestRole::Foreground, it);
                    std::lock_guard<std::mutex> lk(results_mu);
                    results.push_back(std::move(rr));
                }
            });
        }

        // Background giant cold prompt burst injector
        std::thread bg_thread([&] {
            if (cfg.bg_delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(cfg.bg_delay_ms));
            }
            PromptPayloadOptions bg_opts = payload_opts;
            bg_opts.max_tokens = cfg.bg_max_tokens;
            const std::string loaded_bg_text = (!cfg.bg_cold_prompt_spec.empty() && cfg.bg_cold_prompt_spec != "synthetic")
                ? load_text_file(cfg.bg_cold_prompt_spec)
                : std::string{};

            const size_t n_bg = std::max<size_t>(1, cfg.bg_count);
            SseRequestOptions bg_sse_opts = sse_opts;
            bg_sse_opts.expected_max_tokens = cfg.bg_max_tokens;
            for (size_t b = 0; b < n_bg; ++b) {
                const std::string raw_nonce = generate_cold_nonce();
                const std::string nonce = "[COLD-NONCE:" + raw_nonce + "]\n";
                std::string bg_body;
                if (use_completions) {
                    const std::string bg_text = !loaded_bg_text.empty()
                        ? (nonce + loaded_bg_text)
                        : (nonce + generate_synthetic_text(cfg.bg_cold_tokens, 99000 + b));
                    bg_body = build_completion_request_json(bg_opts, bg_text);
                } else {
                    const std::string bg_tools = build_mcp_tools_json(cfg.num_tools, 99000 + b, raw_nonce);
                    const size_t bg_tools_tok = bg_tools.size() / 4;
                    const size_t bg_filler_tok = (cfg.bg_cold_tokens > bg_tools_tok + 32)
                        ? (cfg.bg_cold_tokens - bg_tools_tok)
                        : 32;
                    const std::string bg_text = !loaded_bg_text.empty()
                        ? (nonce + loaded_bg_text)
                        : (nonce + generate_synthetic_text(bg_filler_tok, 99000 + b));
                    std::vector<ChatMessage> msgs;
                    msgs.push_back(ChatMessage{"system", bg_text});
                    msgs.push_back(ChatMessage{"user", "Perform a cold full-context audit and return a one-line status."});
                    bg_body = build_chat_request_json(bg_opts, msgs, bg_tools);
                }
                RequestResult rr = execute_sse_request(
                    bg_sse_opts, bg_body, bench_t0, 1000000 + b, RequestRole::BackgroundCold, b);
                std::lock_guard<std::mutex> lk(results_mu);
                results.push_back(std::move(rr));
            }
        });

        for (auto& t : fg_threads) t.join();
        bg_thread.join();
    } else if (cfg.mode == RunMode::MultiTurn) {
        const size_t n_turns = std::max<size_t>(1, cfg.turns);
        StartBarrier barrier(conc);
        std::vector<std::thread> threads;
        threads.reserve(conc);

        for (size_t w = 0; w < conc; ++w) {
            threads.emplace_back([&, w] {
                barrier.arrive_and_wait();
                std::vector<ChatMessage> history;
                if (!shared_system.empty()) {
                    history.push_back(ChatMessage{"system", shared_system});
                }
                for (size_t turn = 0; turn < n_turns; ++turn) {
                    const size_t req_id = w * n_turns + turn;
                    const size_t turn_tok = (turn == 0 && cfg.prompt_tokens > shared_tok)
                        ? (cfg.prompt_tokens - shared_tok)
                        : 32;
                    const std::string umsg = "Worker " + std::to_string(w) + " turn " + std::to_string(turn + 1) +
                                             ": " + generate_synthetic_text(turn_tok, 30000 + req_id);
                    history.push_back(ChatMessage{"user", umsg});

                    std::string body;
                    if (use_completions) {
                        std::string flat;
                        for (const auto& m : history) flat += m.role + ": " + m.content + "\n";
                        body = build_completion_request_json(payload_opts, flat);
                    } else {
                        body = build_chat_request_json(payload_opts, history, shared_tools);
                    }

                    RequestResult rr = execute_sse_request(sse_opts, body, bench_t0, req_id, RequestRole::Foreground, turn);
                    if (rr.ok && !rr.response_text.empty()) {
                        history.push_back(ChatMessage{"assistant", rr.response_text});
                    } else {
                        history.push_back(ChatMessage{"assistant", "Acknowledged."});
                    }
                    std::lock_guard<std::mutex> lk(results_mu);
                    results.push_back(std::move(rr));
                }
            });
        }
        for (auto& t : threads) t.join();
    } else {
        // Cold or Warm concurrent streaming burst
        const size_t total_reqs = (cfg.total_requests > 0) ? cfg.total_requests : conc;
        const size_t active_workers = std::min(conc, total_reqs);
        std::atomic<size_t> next_req{0};
        StartBarrier barrier(active_workers);
        std::vector<std::thread> threads;
        threads.reserve(active_workers);

        for (size_t w = 0; w < active_workers; ++w) {
            threads.emplace_back([&, w] {
                barrier.arrive_and_wait();
                while (true) {
                    const size_t req_id = next_req.fetch_add(1, std::memory_order_relaxed);
                    if (req_id >= total_reqs) break;
                    const std::string body = build_fg_body(req_id, w);
                    RequestResult rr = execute_sse_request(sse_opts, body, bench_t0, req_id, RequestRole::Foreground, 0);
                    std::lock_guard<std::mutex> lk(results_mu);
                    results.push_back(std::move(rr));
                }
            });
        }
        for (auto& t : threads) t.join();
    }

    const double wall_time_s = std::chrono::duration<double>(Clock::now() - bench_t0).count();

    std::sort(results.begin(), results.end(), [](const RequestResult& a, const RequestResult& b) {
        return a.req_id < b.req_id;
    });

    ArenaReport meta{};
    meta.label = cfg.label;
    meta.url = cfg.url;
    meta.endpoint = cfg.endpoint;
    meta.model = cfg.model;
    meta.mode = run_mode_name(cfg.mode);
    meta.concurrency = conc;
    meta.warmup_requests = cfg.warmup_requests;
    meta.warmup_duration_s = warmup_duration_s;
    meta.temperature = cfg.temperature;
    meta.top_p = cfg.top_p;
    meta.max_tokens = cfg.max_tokens;

    out.report = aggregate_report(meta, results, wall_time_s, cfg.mode == RunMode::Cold);
    out.results = std::move(results);

    if (!cfg.output_json_path.empty()) {
        std::ofstream jf(cfg.output_json_path);
        if (jf) {
            jf << report_to_json(out.report);
        }
    }

    if (!cfg.save_responses_jsonl_path.empty()) {
        std::ofstream rf(cfg.save_responses_jsonl_path);
        if (rf) {
            for (const auto& rr : out.results) {
                rf << "{\"req_id\":" << rr.req_id
                   << ",\"ok\":" << (rr.ok ? "true" : "false")
                   << ",\"ttft_ms\":" << rr.ttft_ms
                   << ",\"tokens\":" << rr.effective_completion_tokens
                   << ",\"finish_reason\":" << json_quote(rr.finish_reason)
                   << ",\"response\":" << json_quote(rr.response_text) << "}\n";
            }
        }
    }

    return out;
}

} // namespace caldera::arena
