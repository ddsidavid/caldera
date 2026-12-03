// src/program/serve/http_cpp_glue.cpp - Stage B in-process C++20 HTTP/SSE frontend bridge.
#ifdef BASALT_WITH_HTTP_CPP

#include "state.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace basalt::program::serve {

namespace {

caldera::http::FinishReason map_finish_reason(const char* fin) noexcept {
    if (fin == nullptr) return caldera::http::FinishReason::Stop;
    if (std::strcmp(fin, "length") == 0) return caldera::http::FinishReason::Length;
    if (std::strcmp(fin, "cancel") == 0) return caldera::http::FinishReason::Cancel;
    if (std::strcmp(fin, "room") == 0) return caldera::http::FinishReason::Room;
    if (std::strcmp(fin, "error") == 0) return caldera::http::FinishReason::Error;
    return caldera::http::FinishReason::Stop;
}

std::string format_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

}  // namespace

bool Runtime::start_http_cpp() {
    if (!o.http_cpp) return true;
    if (bs.empty()) {
        basalt::log::error("basalt http-cpp", "--http-cpp requires --batch N (N >= 2)");
        return false;
    }

    // 1. Load ParallelBpeTokenizer directly from the already-opened ModelFile pack.
    std::vector<uint8_t> vj, mj, tj;
    std::string terr;
    if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) ||
        !basalt::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) ||
        !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr)) {
        basalt::log::error("basalt http-cpp", "failed reading tokenizer tables from pack: %s", terr.c_str());
        return false;
    }

    const size_t n_workers = o.http_workers > 0
        ? (size_t) o.http_workers
        : std::max<size_t>(2, std::min<size_t>(16, std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 8));
    http_pool_ = std::make_shared<caldera::http::ThreadPool>(n_workers);
    http_tok_ = std::make_shared<caldera::http::ParallelBpeTokenizer>(http_pool_.get(), size_t(256) << 20);
    http_tok_->set_ignore_merges(pre_.ignore_merges);
    http_tok_->set_sentencepiece(pre_.sentencepiece);
    if (!http_tok_->load(std::string_view((const char*) vj.data(), vj.size()),
                         std::string_view((const char*) mj.data(), mj.size()),
                         std::string_view((const char*) tj.data(), tj.size()), terr)) {
        basalt::log::error("basalt http-cpp", "failed loading ParallelBpeTokenizer: %s", terr.c_str());
        return false;
    }

    // 2. Populate RuntimeInfo & InProcessRingBridge hooks (zero stdin/stdout pipe, zero ASCII token parsing).
    caldera::http::RuntimeInfo info;
    info.max_context = o.max_context;
    info.slot_context = slot_context(0);
    info.batch_slots = (int) bs.size();
    std::string default_model_name = "default";
    if (const basalt::core::Json* nm = model_file.meta().get("name");
        nm != nullptr && nm->is_string() && !nm->s.empty()) {
        default_model_name = nm->s;
    }
    info.model_name = o.http_model_name.empty() ? default_model_name : o.http_model_name;
    info.eos_ids.reserve(o.eos_ids.size());
    for (const int64_t id : o.eos_ids) info.eos_ids.push_back((int32_t) id);
    info.loaded = true;

    caldera::http::InProcessRingBridge::EngineHooks hooks;
    hooks.on_admit_batch = [this](const std::vector<caldera::http::InProcessRingBridge::AdmittedJob>& jobs) {
        std::vector<std::string> cmds;
        cmds.reserve(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            if (!j.prompt || j.prompt->ids.empty()) continue;

            // Transfer HeldPrompt + precomputed 128-bit BlockHash64 directly under gent_mu (zero ASCII parse!).
            Runtime::HeldPrompt hp;
            hp.ids = j.prompt->ids;
            hp.media = j.prompt->media;
            hp.block_hashes.reserve(j.prompt->block_hashes.size());
            for (const auto& bh : j.prompt->block_hashes) {
                hp.block_hashes.push_back({bh.h0, bh.h1});
            }
            const uint64_t handle = hold_prompt(std::move(hp));

            uint64_t gid = 0;
            if (!j.sampling.grammar_json.empty()) {
                std::lock_guard<std::mutex> lk(gent_mu);
                gid = ++gent_seq;
                while (grammars.size() >= 128) grammars.erase(grammars.begin());
                grammars[gid] = j.sampling.grammar_json;
            }

            std::string cmd = "BGEN " + std::to_string(j.slot) + " " + std::to_string((long long) std::max<int64_t>(1, j.max_new));
            const auto& sp = j.sampling;
            if (sp.temperature_set || sp.temperature > 0.0) cmd += " temperature=" + format_double(sp.temperature);
            if (sp.top_p_set) cmd += " top_p=" + format_double(sp.top_p);
            if (sp.top_k_set) cmd += " top_k=" + std::to_string(sp.top_k);
            if (sp.min_p_set) cmd += " min_p=" + format_double(sp.min_p);
            if (sp.penalty_last_n_set) cmd += " penalty_last_n=" + std::to_string(sp.penalty_last_n);
            if (sp.repetition_penalty_set) cmd += " penalty_repeat=" + format_double(sp.repetition_penalty);
            if (sp.frequency_penalty_set) cmd += " penalty_freq=" + format_double(sp.frequency_penalty);
            if (sp.presence_penalty_set) cmd += " penalty_present=" + format_double(sp.presence_penalty);
            if (sp.seed_set) cmd += " seed=" + std::to_string((unsigned long long) sp.seed);
            if (sp.relaxed_drafting_set) cmd += " relax=" + format_double(sp.relaxed_drafting);
            if (sp.cvec_set) cmd += " cvec=" + std::to_string(sp.cvec);
            if (sp.has_more_samplers && o.more_samplers) {
                if (sp.tfs > 0.0) cmd += " tfs=" + format_double(sp.tfs);
                if (sp.typical > 0.0) cmd += " typ=" + format_double(sp.typical);
                if (sp.top_a > 0.0) cmd += " top_a=" + format_double(sp.top_a);
                if (sp.xtc_probability > 0.0) {
                    cmd += " xtc_p=" + format_double(sp.xtc_probability);
                    cmd += " xtc_t=" + format_double(sp.xtc_threshold);
                }
                if (sp.dynatemp_min != sp.dynatemp_max) {
                    cmd += " dyna_lo=" + format_double(sp.dynatemp_min);
                    cmd += " dyna_hi=" + format_double(sp.dynatemp_max);
                    cmd += " dyna_exp=" + format_double(sp.dynatemp_exponent);
                }
                if (sp.smoothing_factor > 0.0) {
                    cmd += " sm_f=" + format_double(sp.smoothing_factor);
                    cmd += " sm_c=" + format_double(sp.smoothing_curve);
                }
            }
            if (gid != 0) cmd += " grammar=@" + std::to_string((unsigned long long) gid);
            if (sp.gprompt > 0) cmd += " gprompt=" + std::to_string((long long) sp.gprompt);
            if (i + 1 < jobs.size() || j.more_coming) cmd += " more=1";
            cmd += " #" + std::to_string((unsigned long long) handle);
            cmds.push_back(std::move(cmd));
        }
        if (!cmds.empty()) {
            std::lock_guard<std::mutex> lk(in_mu);
            for (auto& c : cmds) in_lines.push_back(std::move(c));
            in_cv.notify_one();
        }
    };
    hooks.on_stop_slot = [this](int slot) {
        if ((slot == 0 && solo_busy) || (!batch_on() && admit_slot == slot)) {
            stop_req.store(true);
        }
        std::lock_guard<std::mutex> lk(in_mu);
        in_lines.push_back("BSTOP " + std::to_string(slot));
        in_cv.notify_one();
    };
    hooks.on_flush_hold = [this]() {
        std::lock_guard<std::mutex> lk(in_mu);
        in_lines.push_back("BNOP");
        in_cv.notify_one();
    };

    http_bridge_ = std::make_shared<caldera::http::InProcessRingBridge>(info, std::move(hooks));

    // 3. Configure and start native C++20 multi-reactor epoll/kqueue HTTP/SSE server.
    caldera::http::ServerConfig cfg;
    cfg.host = o.http_host;
    cfg.port = o.http_port;
    cfg.model_name = info.model_name;
    cfg.io_threads = (size_t) std::max(1, o.http_io_threads);
    cfg.worker_threads = n_workers;
    cfg.batch_slots = bs.size();
    cfg.fallback_host = o.http_fallback_host;
    cfg.fallback_port = o.http_fallback_port;
    cfg.canonical_tools = o.http_canonical_tools;
    cfg.mcp_guard = o.http_mcp_guard;
    cfg.grammar_enabled = o.grammar;
    cfg.grammar_engine = o.grammar;
    cfg.more_samplers = o.more_samplers;

    http_server_ = std::make_unique<caldera::http::HttpServer>(cfg, http_tok_, http_bridge_, http_pool_);
    std::string serr;
    if (!http_server_->start(serr)) {
        basalt::log::error("basalt http-cpp", "failed starting HTTP server on %s:%u: %s",
                           cfg.host.c_str(), (unsigned) cfg.port, serr.c_str());
        http_server_.reset();
        http_bridge_.reset();
        return false;
    }

    basalt::log::info("basalt http-cpp", "Stage B C++20 HTTP/SSE server listening on http://%s:%u (slots=%zu, io=%zu, workers=%zu, vocab=%zu, mcp_guard=%d)",
                      cfg.host.c_str(), (unsigned) http_server_->bound_port(),
                      bs.size(), cfg.io_threads, n_workers, http_tok_->vocab_size(), (int) cfg.mcp_guard);
    return true;
}

void Runtime::stop_http_cpp() {
    if (http_server_) {
        http_server_->stop();
        http_server_.reset();
    }
    if (http_bridge_) {
        http_bridge_->shutdown();
        http_bridge_.reset();
    }
    http_tok_.reset();
    http_pool_.reset();
}

void Runtime::http_emit_slot_done_from_bslot(int b, const char* fin, const std::string& err_msg) {
    if (!http_bridge_ || b < 0 || (size_t) b >= bs.size()) return;
    const BSlot& sl = bs[(size_t) b];
    const double dec_ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();

    // SB-1 fix: Always publish the slot's post-reply held token sequence AND Mamba/GDN recurrent checkpoint
    // positions to InProcessRingBridge so multi-turn prefix affinity works accurately across Turns 2..12!
    std::shared_ptr<caldera::http::HeldPrompt> new_held;
    std::vector<int64_t> check_pos;
    if (o.prompt_cache > 0 && !sl.ids.empty()) {
        new_held = std::make_shared<caldera::http::HeldPrompt>();
        new_held->ids = sl.ids;
        new_held->media = !sl.imgs.empty();
        if (sl.ids.size() >= 128) {
            const auto& bh = ensure_slot_bh(sl);
            new_held->block_hashes.reserve(bh.size());
            for (const auto& h : bh) new_held->block_hashes.push_back({h.h0, h.h1});
        }
        check_pos.reserve(sl.checks.size());
        for (const auto& ck : sl.checks) check_pos.push_back((int64_t) ck.ids.size());
    }
    http_bridge_->emit_slot_done(b, map_finish_reason(fin), sl.reused_tokens, 0.0, dec_ms,
                                 std::move(new_held), err_msg, std::move(check_pos));
}

void Runtime::http_emit_slot_done_from_live(int b, const char* fin, int64_t reused, double prompt_ms,
                                            double decode_ms, const std::string& err_msg) {
    if (!http_bridge_ || b < 0 || (size_t) b >= bs.size()) return;
    std::shared_ptr<caldera::http::HeldPrompt> new_held;
    std::vector<int64_t> check_pos;
    if (o.prompt_cache > 0 && live_ok && !live.empty() &&
        (!batch_on() || (b == 0 && slot0_solo() && !bs[0].active))) {
        new_held = std::make_shared<caldera::http::HeldPrompt>();
        new_held->ids = live;
        new_held->media = !live_imgs.empty();
        if (live.size() >= 128) {
            const auto& bh = ensure_live_bh();
            new_held->block_hashes.reserve(bh.size());
            for (const auto& h : bh) new_held->block_hashes.push_back({h.h0, h.h1});
        }
        check_pos.reserve(checks.size());
        for (const auto& ck : checks) check_pos.push_back((int64_t) ck.ids.size());
    }
    http_bridge_->emit_slot_done(b, map_finish_reason(fin), reused, prompt_ms, decode_ms,
                                 std::move(new_held), err_msg, std::move(check_pos));
}

void Runtime::http_emit_slot_error(int b, const std::string& err_msg) {
    if (!http_bridge_ || b < 0 || (size_t) b >= bs.size()) return;
    http_bridge_->emit_slot_done(b, caldera::http::FinishReason::Error, 0, 0.0, 0.0, nullptr, err_msg);
}

}  // namespace basalt::program::serve

#endif  // BASALT_WITH_HTTP_CPP
