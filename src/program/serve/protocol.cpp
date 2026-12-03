// src/program/serve/protocol.cpp - protocol operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/protocol.hpp"
#include "state.hpp"
#include "basalt_git.h"
#include "basalt/platform/cpu.hpp"

namespace basalt::program::serve {

// ---- what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard
};
MemSample mem_sample() {
    const basalt::platform::ProcessMemory p = basalt::platform::process_memory();
    MemSample m;
    m.faults = p.faults;
    m.rss_mib = p.rss_mib;
    m.avail_mib = p.avail_mib;
    m.commit_mib = p.commit_mib;
    return m;
}

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in
std::string stage_text() {
    const basalt::core::Progress& p = basalt::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

// the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): many threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    const basalt::platform::ThreadWaits w = basalt::platform::threads_in_disk_wait();
    if (w.threads == 0) return;
    std::string list;
    for (const auto& [name, n] : w.where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", w.waiting, w.threads, list.c_str(),
                 w.waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (--ple-io ram), or a drive too slow for the reads asked of it" : "");
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    basalt::core::Progress& p = basalt::core::progress();
    std::fprintf(f, "basalt serve: error: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", BASALT_VERSION, stage_text().c_str(),
                 (long long) ((basalt::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = basalt::core::diag_pool_fn().load()) fn(f);
        if (auto fn = basalt::core::diag_verify_fn().load()) fn(f);
        disk_wait_threads(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        std::fflush(f);
    }
}

void Runtime::report_conversations(long long restored, double restored_ms) {
    if (!conversations) return;
    basalt::protocol::emit_text(basalt::protocol::conversation_line(conversations->size(), conversations->bytes(),
                                                                    conversations->evictions(), parking_refusals.total(),
                                                                    restored, restored_ms));
}

bool Runtime::capture_admit(uint64_t need, uint64_t floor, basalt::core::Admission* verdict) {
    uint64_t guard_floor = 0;
    const bool guard_ok = basalt::platform::ram_guard_level(nullptr, &guard_floor) == basalt::platform::RamLevel::Ok;
    const basalt::core::Admission a = basalt::core::conversation_admission(
        guard_ok, guard_floor, basalt::core::conversation_available_memory(), need, floor);
    if (verdict) *verdict = a;
    return (bool) a;
}

void Runtime::refuse_parking(const basalt::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes) {
    if (parking_refusals.refused()) {
        const bool ram = conversations && conversations->enabled();
        basalt::log::warn("basalt serve", "conversation cache: %s refused for %zu tokens (snapshot %llu MiB): %s; %s closed "
                          "until free RAM recovers", what, tokens,
                          (unsigned long long) (snapshot_bytes >> 20), basalt::core::conversation_refusal(why).c_str(),
                          ram && disk.enabled() ? "both tiers (RAM and disk)" : disk.enabled() ? "the disk tier" : "the RAM tier");
    }
    report_conversations();
}

void Runtime::parking_admitted() {
    if (const uint64_t n = parking_refusals.admitted())
        basalt::log::info("basalt serve", "conversation cache: RAM admission open again: %llu refusal%s while it was closed, "
                          "%llu since startup", (unsigned long long) n, n == 1 ? "" : "s",
                          (unsigned long long) parking_refusals.total());
}

bool Runtime::admit_parking(uint64_t need, uint64_t floor, const char* what, size_t tokens, uint64_t snapshot_bytes) {
    basalt::core::Admission a;
    if (capture_admit(need, floor, &a)) {
        parking_admitted();
        return true;
    }
    refuse_parking(a, what, tokens, snapshot_bytes);
    return false;
}

bool Runtime::next_line(std::string& out) {
    std::unique_lock<std::mutex> lk(in_mu);
    in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
    if (in_lines.empty()) return false;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

// the same, waiting at most `ms`: 1 a line, 0 none came, -1 the input ended
int Runtime::next_line_within(std::string& out, int ms) {
    std::unique_lock<std::mutex> lk(in_mu);
    if (!in_cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !in_lines.empty() || in_eof; }))
        return 0;
    if (in_lines.empty()) return -1;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return 1;
}

bool Runtime::halted() {
    if (stop_req.load() || stdin_lost.load()) return true;
    if (basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Critical) return false;
    ram_stop.store(true);
    return true;
}

bool Runtime::try_next_line(std::string& out) {
    std::lock_guard<std::mutex> lk(in_mu);
    if (in_lines.empty()) return false;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

int Runtime::init_protocol() {

    text_tokenizer_note = "this pack has no tokenizer tables this engine can read";
    {
        std::vector<uint8_t> vj, mj, tj, cj;
        std::string terr;
        if (basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) &&
            basalt::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) &&
            basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr) &&
            basalt::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, terr) &&
            std::string_view((const char*) cj.data(), cj.size()).find("\"pre\": \"" + std::string(pre_.name) + "\"") != std::string_view::npos) {
            text_tokenizer.set_pretokenize(pre_.split);
            text_tokenizer.set_ignore_merges(pre_.ignore_merges);
            text_tokenizer.set_sentencepiece(pre_.sentencepiece);
            if (text_tokenizer.load(std::string_view((const char*) vj.data(), vj.size()),
                                    std::string_view((const char*) mj.data(), mj.size()),
                                    std::string_view((const char*) tj.data(), tj.size()), terr))
                text_tokenizer_note.clear();
            else
                text_tokenizer_note = terr;
        }
    }

    gent_seq = 0;
    stop_req.store(false);
    stdin_lost.store(false);   // set once at EOF: the peer is gone, so no request keeps running

    in_eof = false;
    // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
    reader_stop_.store(false);
#ifdef BASALT_WITH_HTTP_CPP
    if (!o.http_cpp)
#endif
    reader_ = std::thread([&] {
        // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
        // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
        // std::exit) would hang in exit(), and the server would wait for it forever
        std::string l, buf;
        char chunk[65536];
        // the next bytes of stdin, waited for in slices so that the runtime's end stops this thread before its state
        // goes; -2 when it has
        auto read_some = [&]() -> std::ptrdiff_t {
            while (!basalt::platform::pipe_wait_readable(0, 100))
                if (reader_stop_.load()) return -2;
            return (std::ptrdiff_t) basalt::platform::pipe_read(0, chunk, sizeof chunk);
        };
        auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const size_t nlpos = buf.find('\n');
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    return true;
                }
                const std::ptrdiff_t n = read_some();
                if (n == -2) return false;
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    return true;
                }
                buf.append(chunk, (size_t) n);
            }
        };
        // exactly n raw bytes: what the line reader already holds, then the pipe
        auto read_exact = [&](size_t n, std::string& out) -> bool {
            while (buf.size() < n) {
                const std::ptrdiff_t got = read_some();
                if (got == -2) return false;
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) return false;
                buf.append(chunk, (size_t) got);
            }
            out.assign(buf, 0, n);
            buf.erase(0, n);
            return true;
        };
        // v19 W1: 8-thread C++ BPE worker pool for concurrent PROMPT tokenization with strict FIFO stdout ordering.
        struct PromptJob {
            uint64_t ticket = 0;
            std::string payload;
            bool sp = true;
            std::vector<basalt::program::Tokenizer::Span> spans;
            std::string immediate_reply;   // non-empty for pre-parsed PROMPTI / PROMPTB / errors
        };
        struct PromptBpePool {
            Runtime& rt;
            std::mutex q_mu, emit_mu;
            std::condition_variable q_cv;
            std::deque<PromptJob> q;
            std::map<uint64_t, std::string> ready;
            uint64_t next_ticket = 0;
            uint64_t next_emit = 0;
            bool stopping = false;
            std::vector<std::thread> workers;

            explicit PromptBpePool(Runtime& r) : rt(r) {
                const unsigned hw = std::thread::hardware_concurrency();
                const size_t n_w = std::max<size_t>(2, std::min<size_t>(8, hw >= 4 ? hw / 2 : 2));
                workers.reserve(n_w);
                for (size_t i = 0; i < n_w; ++i) {
                    workers.emplace_back([this] { run(); });
                }
            }
            ~PromptBpePool() { shutdown(); }
            void shutdown() {
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    if (stopping) return;
                    stopping = true;
                }
                q_cv.notify_all();
                for (auto& w : workers)
                    if (w.joinable()) w.join();
                workers.clear();
            }
            void finish_ticket(uint64_t ticket, std::string reply) {
                std::lock_guard<std::mutex> lk(emit_mu);
                ready[ticket] = std::move(reply);
                std::string flush_buf;
                while (true) {
                    auto it = ready.find(next_emit);
                    if (it == ready.end()) break;
                    flush_buf += it->second;
                    ready.erase(it);
                    ++next_emit;
                }
                if (!flush_buf.empty()) {
                    basalt::protocol::emit_text(flush_buf);
                    std::fflush(stdout);
                }
            }
            void submit_immediate(std::string reply) {
                const uint64_t t = next_ticket++;
                finish_ticket(t, std::move(reply));
            }
            void submit_bpe(std::string&& payload, bool sp, std::vector<basalt::program::Tokenizer::Span>&& spans) {
                PromptJob j;
                j.ticket = next_ticket++;
                j.payload = std::move(payload);
                j.sp = sp;
                j.spans = std::move(spans);
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    q.push_back(std::move(j));
                }
                q_cv.notify_one();
            }
            void run() {
                for (;;) {
                    PromptJob j;
                    {
                        std::unique_lock<std::mutex> lk(q_mu);
                        q_cv.wait(lk, [&] { return stopping || !q.empty(); });
                        if (q.empty()) return;
                        j = std::move(q.front());
                        q.pop_front();
                    }
                    std::string reply;
                    if (!rt.text_tokenizer_note.empty()) {
                        reply = "PROMPT ERR " + rt.text_tokenizer_note + "\n";
                    } else {
                        std::vector<int32_t> tids;
                        std::string terr;
                        if (!rt.text_tokenizer.encode(j.payload, j.sp, j.spans, tids, terr)) {
                            reply = "PROMPT ERR tokenizer: " + terr + "\n";
                        } else if (tids.empty()) {
                            reply = "PROMPT ERR empty prompt\n";
                        } else {
                            const size_t n = tids.size();
                            const uint64_t handle = rt.hold_prompt({std::move(tids), false});
                            reply = "PROMPT " + std::to_string((unsigned long long) handle) + " " + std::to_string(n) + "\n";
                        }
                    }
                    finish_ticket(j.ticket, std::move(reply));
                }
            }
        } bpe_pool(*this);

        // PROMPT <nbytes> [plain=a:b,...] + nbytes of text: dispatched to the 8-thread BPE pool and answered in FIFO order.
        // PROMPTI [img] <ids> and PROMPTB <n> [img] share the exact same FIFO reply sequence.
        // GENT/SGENT/BGENT <...> <max_new> [k=v ...] <nbytes> [plain=a:b,...] + nbytes of UTF-8: tokenize here and hand
        // the main loop the matching GEN/SGEN/BGEN line, with "@<seq>" where the ids would be.  False: the input ends
        // inside the payload.
        auto take_text = [&](const std::string& head_line, std::string& line_out) -> bool {
            std::vector<std::string> tk;
            {
                std::istringstream is(head_line);
                for (std::string w; is >> w;) tk.push_back(w);
            }
            const size_t lead = tk[0] == "PROMPT" ? 1 : tk[0] == "GENT" ? 2 : 3;   // the command, [the slot,] max_new
            std::string head = tk[0] == "PROMPT" ? tk[0] : tk[0].substr(0, tk[0].size() - 1);
            long long nbytes = -1;
            std::string plain_text;
            bool sp = true;   // sp=0: tokenize the payload as plain text (no special tokens; the raw-completion API)
            for (size_t i = 1; i < tk.size(); ++i) {
                if (i < lead) head += " " + tk[i];
                else if (tk[i].rfind("plain=", 0) == 0) plain_text = tk[i].substr(6);
                else if (tk[i] == "sp=0") sp = false;
                else if (tk[i].find('=') != std::string::npos) head += " " + tk[i];
                else if (nbytes < 0) {
                    char* nb_end = nullptr;
                    errno = 0;
                    const long long parsed = std::strtoll(tk[i].c_str(), &nb_end, 10);
                    if (nb_end != tk[i].c_str() && *nb_end == '\0' && errno == 0) nbytes = parsed;
                }
            }
            if (tk.size() < lead || nbytes < 0 || nbytes > (1LL << 31)) {
                line_out = "ERR_GENT bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]";
                return true;
            }
            std::string payload;
            if (!read_exact((size_t) nbytes, payload)) { line_out = "ERR_GENT the prompt text was cut short"; return false; }
            if (!text_tokenizer_note.empty()) { line_out = "ERR_GENT " + text_tokenizer_note; return true; }
            std::vector<basalt::program::Tokenizer::Span> spans;
            for (size_t p = 0; p < plain_text.size();) {
                char* e1 = nullptr;
                const unsigned long long a = std::strtoull(plain_text.c_str() + p, &e1, 10);
                if (*e1 != ':') break;
                char* e2 = nullptr;
                const unsigned long long b = std::strtoull(e1 + 1, &e2, 10);
                spans.push_back({(size_t) a, (size_t) b});
                p = (size_t) (e2 - plain_text.c_str());
                if (p < plain_text.size() && plain_text[p] == ',') ++p;
            }
            if (tk[0] == "PROMPT") {
                bpe_pool.submit_bpe(std::move(payload), sp, std::move(spans));
                line_out.clear();
                return true;
            }
            std::vector<int32_t> tids;
            std::string terr;
            if (!text_tokenizer.encode(payload, sp, spans, tids, terr)) { line_out = "ERR_GENT tokenizer: " + terr; return true; }
            if (tids.empty()) { line_out = "ERR_GENT empty prompt"; return true; }
            std::lock_guard<std::mutex> lk(gent_mu);
            const uint64_t seq = ++gent_seq;
            gent_ids[seq] = std::move(tids);
            constexpr size_t kGentIdsMax = 256;
            while (gent_ids.size() > kGentIdsMax) gent_ids.erase(gent_ids.begin());   // cap unclaimed requests
            line_out = head + " @" + std::to_string(seq);
            return true;
        };
        while (getline_fd(l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") { stop_req.store(true); continue; }
            if (l.rfind("PROMPTI", 0) == 0) {
                HeldPrompt p;
                const char* at = l.c_str() + 7;
                while (*at == ' ') ++at;
                if (std::strncmp(at, "img", 3) == 0) { p.media = true; at += 3; }
                std::vector<int64_t> v;
                std::string pe;
                if (!cli::parse_i64_list(at, v, pe)) {
                    bpe_pool.submit_immediate("PROMPT ERR bad request: " + pe + "\n");
                } else {
                    p.ids.assign(v.begin(), v.end());
                    const size_t n = p.ids.size();
                    const uint64_t handle = hold_prompt(std::move(p));
                    bpe_pool.submit_immediate("PROMPT " + std::to_string((unsigned long long) handle) + " " + std::to_string(n) + "\n");
                }
                continue;
            }
            // C-27: Binary PROMPTB <n> [img]\n + 4*n raw LE int32 token IDs (zero ASCII parsing overhead).
            if (l.rfind("PROMPTB ", 0) == 0) {
                std::istringstream is(l);
                std::string cmd_tok, w;
                is >> cmd_tok;
                long long n_ids = -1;
                bool media = false;
                while (is >> w) {
                    if (w == "img") media = true;
                    else if (n_ids < 0) {
                        char* e = nullptr;
                        errno = 0;
                        const long long v = std::strtoll(w.c_str(), &e, 10);
                        if (e != w.c_str() && *e == '\0' && errno == 0) n_ids = v;
                    }
                }
                if (n_ids <= 0 || n_ids > (1LL << 26)) {
                    bpe_pool.submit_immediate("PROMPT ERR bad request: PROMPTB <n> [img]\n");
                    continue;
                }
                std::string raw;
                if (!read_exact((size_t) n_ids * sizeof(int32_t), raw)) break;
                HeldPrompt hp;
                hp.media = media;
                hp.ids.resize((size_t) n_ids);
                std::memcpy(hp.ids.data(), raw.data(), (size_t) n_ids * sizeof(int32_t));
                const uint64_t handle = hold_prompt(std::move(hp));
                bpe_pool.submit_immediate("PROMPT " + std::to_string((unsigned long long) handle) + " " + std::to_string(n_ids) + "\n");
                continue;
            }
            // C-28: Interned grammar payload `GRAMMAR <id> <nbytes>\n<nbytes>` referenced as `grammar=@<id>` on BGEN/GEN.
            if (l.rfind("GRAMMAR ", 0) == 0) {
                std::istringstream is(l);
                std::string cmd_tok;
                unsigned long long gid = 0;
                long long nbytes = -1;
                is >> cmd_tok >> gid >> nbytes;
                if (gid == 0 || nbytes < 0 || nbytes > (1LL << 26)) continue;
                std::string raw;
                if (!read_exact((size_t) nbytes, raw)) break;
                std::lock_guard<std::mutex> lk(gent_mu);
                while (grammars.size() >= 64 && grammars.find((uint64_t) gid) == grammars.end())
                    grammars.erase(grammars.begin());
                grammars[(uint64_t) gid] = std::move(raw);
                continue;
            }
            if (l.rfind("GENT ", 0) == 0 || l.rfind("SGENT ", 0) == 0 || l.rfind("BGENT ", 0) == 0 ||
                l.rfind("PROMPT ", 0) == 0) {
                const bool prompt = l.rfind("PROMPT ", 0) == 0;
                std::string rewritten;
                const bool framed = take_text(l, rewritten);
                if (prompt && !rewritten.empty()) {   // refused: said at once in FIFO order
                    bpe_pool.submit_immediate("PROMPT ERR " + (rewritten.rfind("ERR_GENT ", 0) == 0 ? rewritten.substr(9) : rewritten) + "\n");
                    rewritten.clear();
                }
                if (prompt) {
                    if (!framed) break;
                    continue;
                }
                l = rewritten;
                if (!framed) {   // the input ended inside the payload: report it
                    std::lock_guard<std::mutex> lk(in_mu);
                    in_lines.push_back(l);
                    in_cv.notify_one();
                    break;
                }
            }
            std::lock_guard<std::mutex> lk(in_mu);
            in_lines.push_back(l);
            in_cv.notify_one();
        }
        stdin_lost.store(true);
        stop_req.store(true);
        std::lock_guard<std::mutex> lk(in_mu);
        in_eof = true;
        in_cv.notify_one();
    });

    // a request also stops when the RAM guard judges the RAM critical; `ram_stop` keeps that it did, so the request
    // ends on an error instead of a cancel
    ram_stop.store(false);

    after_input_start();
    {
        // what is left once everything is allocated: a GPU filled to the brim may not fail but page, and a page-in
        // while the verify graph spins on a host flag stalls the request for good
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        const int64_t free_mib = (int64_t) (free_b >> 20);
        if (free_mib >= vram_floor_mib()) {
            basalt::log::info("basalt serve", "%lld MiB of VRAM free with everything loaded", (long long) free_mib);
        } else {
            basalt::log::warn("basalt", "only %lld MiB of VRAM free, requests may stall; close other "
                                 "programs that use the GPU", (long long) free_mib);
        }
    }
    return 0;
}

int Runtime::announce() {
    print_info();
    {
        std::string ends;
        for (const int64_t id : o.eos_ids) ends += (ends.empty() ? "" : ",") + std::to_string((long long) id);
        std::printf("INFO eos_ids=%s\n", ends.c_str());
    }
    if (text_tokenizer_note.empty()) std::printf("INFO text_prompt=1\n");
    std::printf("INFO promptb=1\n");
    std::printf("INFO grammar_ref=1\n");
    {   // the build's commit, and the processors that share each L3 cache (the console's load per CCD)
        std::string l3;
        for (const std::vector<int>& g : basalt::platform::cpu_l3_groups()) {
            std::string part;
            for (size_t i = 0; i < g.size(); ++i) {
                size_t j = i;
                while (j + 1 < g.size() && g[j + 1] == g[j] + 1) ++j;
                part += (part.empty() ? "" : ",") + std::to_string(g[i]) + (j > i ? "-" + std::to_string(g[j]) : "");
                i = j;
            }
            l3 += (l3.empty() ? "" : ";") + part;
        }
        std::printf("INFO commit=%s%s%s%s\n", BASALT_BENCH_GIT, BASALT_BENCH_DIRTY ? "-dirty" : "",
                    l3.empty() ? "" : " cpu_l3=", l3.c_str());
    }
    if (!o.lossy.empty()) {   // the flags that change the output, for a client that labels what it measures
        std::string flags;
        for (const auto& f : o.lossy) flags += (flags.empty() ? "" : ",") + f.flag;
        std::printf("INFO lossy=%s\n", flags.c_str());
    }
    // a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on a flag nobody
    // will raise - end the engine with where it was, so the server starts it again instead of the GPU spinning
    // forever.  Before it does, it reports what every part was doing (stall_report), so one occurrence says where
    // the wait is.
    {
        const int limit = 60;   // one step (a prompt layer, a verify window) takes seconds
        if (limit > 0)
            std::thread([limit] {
                basalt::core::Progress& p = basalt::core::progress();
                uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = p.beats.load();
                    if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    basalt::log::error("basalt serve", "no progress for %d s during a request (%s) - stopping "
                                         "the engine so the server starts it again",
                                 limit, stage_text().c_str());
                    stall_report(basalt::log::stream(), p.ticks.load() - ticks_at);
                    basalt::core::release_gpu_waits(basalt::log::stream());   // no spin kernel outlives the process
                    std::abort();
                }
            }).detach();
    }
#ifdef BASALT_WITH_HTTP_CPP
    if (o.http_cpp && !start_http_cpp()) return 1;
#endif
    return 0;
}

}  // namespace basalt::program::serve
