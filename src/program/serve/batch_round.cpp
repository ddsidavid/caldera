// src/program/serve/batch_round.cpp - the batch slots' rounds, for every model (docs/architecture/batching.md): each active slot's
// window, the rows the windows share, the groups that run as one batch through the model's sessions, then each slot's
// accepted drafts, grammar, logprobs, tokens out and next drafts.
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "prompt_window.hpp"
#include "state.hpp"

#include "basalt/protocol.hpp"

#include <cstdlib>
#include <cstring>
#include <iterator>

namespace basalt::program::serve {

namespace {
bool batch_sfx_opt_enabled() {
    static const bool on = [] {
        if (const char* o = std::getenv("BASALT_PATHB_SFX_OVERRIDE"); o && *o)
            return std::strcmp(o, "0") != 0 && std::strcmp(o, "off") != 0;
        if (const char* b = std::getenv("BASALT_PATHB_BATCH_BUCKETS"); b && std::strcmp(b, "1") == 0)
            return true;
        if (const char* d = std::getenv("BASALT_PATHB_DRAFT_SLOPE"); d && *d)
            return true;
        return false;
    }();
    return on;
}

bool dflash_grammar_enabled() {
    const char* s = std::getenv("BASALT_PATHB_DFLASH_GRAMMAR");
    return s && std::strcmp(s, "1") == 0;
}
}  // namespace

// A slot's window of one round: what it feeds, what it drew, and the penalty history rows of its draws.
struct SlotWin {
    int T = 1;
    bool from_sfx = false;     // the drafts are a lookup proposal behind a match of `match` tokens
    bool from_forced = false;  // Wave 3B: deterministic grammar forced-literal span (BASALT_PATHB_GRAMMAR_FORCED_SPAN=1)
    int match = 0;
    bool cached_sfx = false;
    int cached_sfx_k = 0;
    int cached_sfx_m = 0;
    std::vector<int32_t> win, out, history;
    float chance[basalt::spec::DraftPolicy::kMaxT] = {};
    Clock::time_point round0;
    basalt::model::DecodeRequest d;
    // set by slot_window_accept: the accepted drafts, the rows the slot keeps, the tokens' line, the finish reason, the
    // drafts to start next
    int a = 0;
    int kept = 0;
    std::string line;
    const char* fin = nullptr;
    int want = 0;
    bool drafting = false;
    bool solo = true;
    bool reading = false;    // the rows are prompt tokens the slot reads (BSlot::pend)
    bool confident = false;   // a batch round's window of stated-chance drafts: the rows batch_confident_shares gave it
    // C-28: Pre-scanned batched grammar miss resolution state (populated across group before slot_window_accept).
    bool grammar_scanned = false;
    bool grammar_resolved = false;
    bool grammar_dead = false;
    int grammar_miss = -1;
#ifdef BASALT_WITH_HTTP_CPP
    int32_t emitted_ids[basalt::spec::DraftPolicy::kMaxT + 1] = {};
    int emitted_n = 0;
#endif
};

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes, as its drafter's
// own length rule keeps, or in a confident window as many as the limit).
void Runtime::slot_window_begin(int b, SlotWin& w, int limit) {
    w.grammar_scanned = false;
    w.grammar_resolved = false;
    w.grammar_dead = false;
    w.grammar_miss = -1;
#ifdef BASALT_WITH_HTTP_CPP
    w.emitted_n = 0;
#endif
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    w.reading = !sl.pend.empty();
    if (w.reading) {   // forced rows as the solo request reads them (SessionRequest::read_windows): the anchor and the next ones
        w.T = (int) std::min<int64_t>((int64_t) s.max_window(), (int64_t) sl.pend.size());
        w.from_sfx = false;
        w.match = 0;
        w.win.assign((size_t) w.T, 0);
        w.out.assign((size_t) w.T, -1);
        w.win[0] = sl.x;
        std::copy(sl.pend.begin(), sl.pend.begin() + (w.T - 1), w.win.begin() + 1);
        w.history.clear();
        w.d = {};
        w.d.tokens = w.win.data();
        w.d.n_tokens = w.T;
        w.d.pos = sl.p;
        w.d.next_token = &w.out[(size_t) w.T - 1];
        return;
    }
    const int own_limit = s.window_limit(sl.p);
    const int most = (int) std::min<int64_t>({(int64_t) s.max_window(), slot_context(b) - sl.p, (int64_t) std::size(sl.dr) + 1, (int64_t) limit,
                                              own_limit > 0 ? (int64_t) own_limit : INT64_MAX});
    const int own = s.own_window(sl.dprob, sl.n_dr);
    w.T = std::max(1, std::min(own > 0 ? own : w.confident ? sl.n_dr + 1 : bpolicy->window(sl.dprob, sl.n_dr), most));
    w.from_sfx = false;
    w.from_forced = false;
    w.match = 0;
    int32_t forced_ids[basalt::spec::DraftPolicy::kMaxT] = {};
    if (basalt::program::grammar::Guard::forced_span_enabled() && sl.guard != nullptr && sl.guard->on() && most >= 2) {
        const int fcap = std::min<int>(most - 1, (int) std::size(forced_ids));
        const int fk = fcap > 0 ? sl.guard->propose_forced_span(fcap, forced_ids) : 0;
        if (fk > 0) {
            w.T = 1 + fk;
            w.from_forced = true;
            w.cached_sfx = false;
        }
    }
    if (!w.from_forced && sl.sfx && most >= 2) {   // a lookup proposal, as in the solo loop
        const int k = w.cached_sfx ? std::min(w.cached_sfx_k, most - 1) : sl.sfx->propose(most - 1, sl.sbuf);
        w.match = w.cached_sfx ? w.cached_sfx_m : sl.sfx->last_match();
        w.cached_sfx = false;
        const bool allow_override = batch_sfx_opt_enabled() &&
                                    w.match >= basalt::spec::SuffixDrafter::LONG_ORDER &&
                                    (sl.n_dr == 0 || sl.dprob[0] < 0.85f);
        if (k > 0 && (sl.n_dr == 0 || sl.sbuf[0] == sl.dr[0] || allow_override)) {
            const basalt::spec::DraftPolicy::Pick pk = own > 0 ? bpolicy->choose(w.T, k, w.match)
                                                           : bpolicy->choose_window(sl.dprob, std::min(sl.n_dr, most - 1), k, w.match);
            if (pk.lookup) {
                w.T = std::min(pk.t, most);
                w.from_sfx = true;
            }
        }
    }
    const int T = w.T;
    if (w.from_forced) {
        for (int j = 0; j < T - 1; ++j) w.chance[j] = 1.0f;
    } else {
        std::copy(sl.dprob, sl.dprob + (T - 1), w.chance);
    }
    w.win.assign((size_t) T, 0);
    w.out.assign((size_t) T, -1);
    w.win[0] = sl.x;
    const int32_t* draft_src = w.from_forced ? forced_ids : (w.from_sfx ? sl.sbuf : sl.dr);
    std::copy(draft_src, draft_src + (T - 1), w.win.begin() + 1);
    basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.d.sampling = &sp;
    w.d.drawn_drafts = !w.from_sfx && !w.from_forced && T > 1;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        basalt::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) sl.produced;
}

// The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the rows it keeps, the
// slot's next drafts (made while the tokens go out), and its end.
bool Runtime::slot_window_finish(int b, SlotWin& w) {
    if (!slot_window_accept(b, w)) return false;
    basalt::model::ModelSession* s = &slot_session(b);
    if (const basalt::model::Result r = s->decode_kept(&s, &w.kept, 1); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    if (w.want > 0) {
        BSlot& sl = bs[(size_t) b];
        if (basalt::program::grammar::Guard::forced_span_enabled() && sl.guard != nullptr && sl.guard->on()) {
            int32_t probe = 0;
            if (sl.guard->propose_forced_span(1, &probe) > 0) w.want = 0;
        }
    }
    if (w.want > 0) {
        BSlot& sl = bs[(size_t) b];
        basalt::model::Result r;
        if (dflash_grammar_enabled() && sl.guard != nullptr && sl.guard->on()) {
            const size_t words = sl.guard->allow_bits_words();
            thread_local std::vector<uint32_t> solo_allow;
            if (words > 0) {
                if (solo_allow.size() < words) solo_allow.resize(words);
                if (sl.guard->pack_allow_bits_into(solo_allow.data(), words)) {
                    const uint32_t* ptr = solo_allow.data();
                    basalt::program::ScopedDraftAllowBits scoped(&ptr, (int) words, 1);
                    r = s->draft_begin(sl.x, sl.p, w.want);
                } else {
                    r = s->draft_begin(sl.x, sl.p, w.want);
                }
            } else {
                r = s->draft_begin(sl.x, sl.p, w.want);
            }
        } else {
            r = s->draft_begin(sl.x, sl.p, w.want);
        }
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        w.drafting = r.ok();
    }
    return slot_window_end(b, w);
}

// The window's accepted drafts, grammar, logprobs and tokens; the rows it keeps (w.kept); whether drafts follow (w.want).
bool Runtime::slot_window_accept(int b, SlotWin& w) {
    if (w.reading) {   // every row stays; the slot's next token is the prompt's next one
        BSlot& sl = bs[(size_t) b];
        const int T = w.T;
        sl.ids.insert(sl.ids.end(), w.win.begin(), w.win.end());
        if (sl.sfx)
            for (int i = 0; i < T; ++i) sl.sfx->append(sl.pend[(size_t) i]);
        sl.p += T;
        sl.x = sl.pend[(size_t) T - 1];
        sl.pend.erase(sl.pend.begin(), sl.pend.begin() + T);
        w.kept = T;
        w.a = 0;
        w.line.clear();
        w.fin = nullptr;
        w.want = 0;
        w.drafting = false;
        return true;
    }
    std::vector<float> lp_rows;   // a logprobs slot's kept rows (row_logprobs)
    bool grammar_dead = false;    // the grammar allowed no token: the slot ends as an error after this window
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T;
    std::vector<int32_t>& win_ = w.win;
    std::vector<int32_t>& out_ = w.out;
    if (w.from_forced) {
        for (int r = 0; r < T - 1; ++r) out_[(size_t) r] = win_[(size_t) r + 1];
    }
    int a = 0;
    while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
    const int64_t ctx = slot_context(b);
    int emit_a = a;   // last row whose pick is emitted (-1 if grammar hits a dead end on row 0)
    if (sl.guard != nullptr && sl.guard->on()) {
        int miss = -1;
        if (w.grammar_scanned) {
            miss = w.grammar_miss;
            if (w.grammar_dead) {
                grammar_dead = true;
                emit_a = miss - 1;
                a = std::max(0, miss - 1);
                miss = -1;
            } else if (w.grammar_resolved) {
                emit_a = a = miss;
                miss = -1;
            }
        } else {
            // Only scan picks this window would actually emit (stop at EOS, cancel, max_new, or context limit).
            int scan_rows = 0;
            for (int i = 0; i <= a; ++i) {
                ++scan_rows;
                const int32_t y = out_[(size_t) i];
                const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                if (eos || sl.stop || sl.produced + scan_rows >= sl.max_new || sl.p + scan_rows + 2 > ctx) break;
            }
            // the first pick the grammar refuses is drawn again under its mask, and the window ends there; with no token
            // allowed at all the slot ends after the valid picks before it, as an error
            miss = sl.guard->scan(out_.data(), scan_rows, 0);
        }
        if (miss >= 0) {
            int32_t y = -1;
            std::string why;
            const basalt::program::grammar::Redraw verdict = sl.guard->redraw_bits(
                {},
                [&](const std::vector<uint32_t>& bits, int32_t& t) {
                    const basalt::model::Result r = s.resample_row_bits(miss, bits.data(), (int) bits.size(), nullptr, t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                [&](std::vector<float>& lg) {
                    lg.resize((size_t) n_vocab);
                    const basalt::model::Result r = s.copy_logits(miss, lg.data());
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                y);
            if (verdict == basalt::program::grammar::Redraw::failed) return failed(why.empty() ? "the masked draw failed" : why);
            if (verdict == basalt::program::grammar::Redraw::dead) {
                grammar_dead = true;
                emit_a = miss - 1;
                a = std::max(0, miss - 1);
            } else {
                out_[(size_t) miss] = y;
                emit_a = a = miss;
            }
        }
    }
    sl.drafts_offered += T - 1;
    sl.drafts_accepted += std::max(0, emit_a);
    ++sl.windows;
    std::string line = emit_a >= 0 ? ("BT " + std::to_string(b)) : std::string();
    const char* fin = nullptr;
    const int64_t sent0 = sl.produced;
    if (sl.lp_top >= 0 && emit_a >= 0) {   // the kept rows' logprobs, read before the drafts touch the head
        lp_rows.resize((size_t) (emit_a + 1) * basalt::kernels::kLogprobStride);
        if (const basalt::model::Result r = s.row_logprobs(0, emit_a + 1, out_.data(), sl.lp_top, lp_rows.data()); !r.ok())
            return failed(r.message);
    }
    for (int i = 0; i <= emit_a && fin == nullptr; ++i) {
        const int32_t y = out_[(size_t) i];
#ifdef BASALT_WITH_HTTP_CPP
        if (http_bridge_) {
            if (w.emitted_n < (int) std::size(w.emitted_ids)) w.emitted_ids[w.emitted_n++] = y;
        } else
#endif
        {
            if (sl.lp_top >= 0)   // ahead of the BT line
                basalt::protocol::emit_text("BP " + std::to_string(b) +
                                            logprob_fields(lp_rows.data() + (size_t) i * basalt::kernels::kLogprobStride, y, sl.lp_top) + "\n");
            line += " " + std::to_string(y);
        }
        sl.ids.push_back(win_[(size_t) i]);
        ++sl.produced;
        ++sl.p;
        sl.x = y;
        if (sl.sfx) sl.sfx->append(y);
        const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
        fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.p + 2 > ctx ? "length" : nullptr;
    }
    if (grammar_dead && fin == nullptr) fin = "error";
    const int emitted = (int) (sl.produced - sent0);
    w.kept = emitted;
    if (w.kept == 0) {
        // Grammar dead-ended on row 0: commit row 0 (the previously emitted token) without emitting the forbidden pick.
        sl.ids.push_back(win_[0]);
        ++sl.p;
        w.kept = 1;
    }
    stats_window(b, T - 1, std::max(0, emit_a), emitted);
    sl.n_dr = 0;
    w.a = a;
    w.line = line;
    w.fin = fin;
    w.want = fin == nullptr && s.max_window() > 1 ? drafts_ahead(T, s.max_window()) : 0;
    w.drafting = false;
    return true;
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool Runtime::slot_window_end(int b, SlotWin& w) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    if (w.reading) {   // the prompt read: its turn checkpoint, as the solo request takes it
        if (sl.pend.empty() && sl.pend_check && !skip_lazy_turn_ckpt(b, sl.p) && !slot_turn_checkpoint(b)) {
            std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
            return false;
        }
        return true;
    }
#ifdef BASALT_WITH_HTTP_CPP
    if (http_bridge_) {
        if (w.emitted_n > 0) {
            http_bridge_->emit_slot_tokens(b, w.emitted_ids, (size_t) w.emitted_n);
            w.emitted_n = 0;
        }
    } else
#endif
    if (!w.line.empty()) basalt::protocol::emit_text(w.line + "\n");
    basalt::core::progress_beat();
    const bool sfx_opt = batch_sfx_opt_enabled();
    if (w.drafting) {
        const int max_n = std::min(s.max_window() - 1, (int) std::size(sl.dr));
        const auto need = [&](const float* c, int j, int m) { return (j == 0 && sl.sfx) || w.confident || bpolicy->may_verify(c, j, m); };
        if (const basalt::model::Result r = s.draft_end(sl.dr, sl.dprob, max_n, sl.n_dr, need); !r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        // C-26(2): Batch hybrid drafter -> suffix continuation (matches solo SessionRequest::draft_next).
        if (sfx_opt && sl.sfx && sl.n_dr >= 2 && max_n > 2) {
            const int lim_k = std::min(sl.n_dr, 12);
            double joint = 1.0;
            int best_k = 0;
            for (int i = 0; i < lim_k; ++i) {
                joint *= (double) sl.dprob[i];
                if (joint >= 0.50) best_k = i + 1;
                else break;
            }
            if (best_k >= 2 && best_k < max_n) {
                int32_t ext_buf[basalt::spec::DraftPolicy::kMaxT];
                int tail_match = 0;
                const int ext = sl.sfx->propose_after(sl.dr, (size_t) best_k, max_n - best_k, ext_buf, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) bpolicy->lookup_rate(tail_match);
                    if (best_k + ext > sl.n_dr || (best_k < sl.n_dr && q > sl.dprob[best_k])) {
                        for (int j = 0; j < ext; ++j) {
                            sl.dr[best_k + j] = ext_buf[j];
                            sl.dprob[best_k + j] = q;
                        }
                        sl.n_dr = best_k + ext;
                    }
                }
            }
        }
        if (!sfx_opt && !w.from_forced) {
            if (w.solo) {
                const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count();
                if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms);
                else bpolicy->observe_window(w.chance, T, a, ms);
            } else if (!w.from_sfx) {
                bpolicy->observe_chances(w.chance, T, a);
            }
        }
    }
    if (sfx_opt && !w.from_forced && (w.drafting || fin == nullptr)) {
        if (w.solo) {
            const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count();
            if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms);
            else bpolicy->observe_window(w.chance, T, a, ms);
        } else if (!w.from_sfx) {
            bpolicy->observe_chances(w.chance, T, a);
        }
    }
    if (fin != nullptr) end_slot(b, fin);
    if (!w.line.empty() || fin != nullptr) std::fflush(stdout);
    return true;
}

void Runtime::end_slot(int b, const char* fin) {
    BSlot& sl = bs[(size_t) b];
#ifdef BASALT_WITH_HTTP_CPP
    if (http_bridge_) {
        http_emit_slot_done_from_bslot(b, fin);
    } else
#endif
    std::printf("BDONE %d %lld %s %.1f %lld %lld %lld\n", b, (long long) sl.produced, fin,
                std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count(),
                (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows);
    sl.active = false;
    sl.cached = o.prompt_cache > 0;
    sl.idle_busy = busy_now();
    sl.guard.reset();
}

// One window of every ready active slot.  A model that does not batch decodes them one session at a time: the slot's drafts
// as a solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does
// packs the windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the
// weights, a lone window as a solo one; each group's sessions learn the rows they keep, then draft as one pass, and every
// slot then finishes as above.
bool Runtime::batch_round() {
    std::vector<int> act;
    for (int b = 0; b < (int) bs.size(); ++b) {
        // a stopped request ends before another window feeds a token: the solo loop ends at the window boundary the same
        // way, so what the slot keeps is the tokens its client saw (the client continues the conversation from there)
        if (bs[(size_t) b].active && bs[(size_t) b].stop) {
            end_slot(b, "cancel");
            std::fflush(stdout);
            continue;
        }
        if (bs[(size_t) b].active && slot_ready(b)) act.push_back(b);
    }
    if (act.empty()) return true;
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        return false;
    };
    // Wave 4A: Classify reading vs decoding slots, publish live telemetry for adaptive interactive-slo chunks,
    // and evaluate Dual QoS (`--qos-mode`) + Piggybacked SplitFuse (`BASALT_PATHB_SPLITFUSE=1`).
    std::vector<int> read_slots, dec_slots;
    read_slots.reserve(act.size());
    dec_slots.reserve(act.size());
    int64_t max_ctx_act = 0;
    for (const int b : act) {
        const BSlot& sl = bs[(size_t) b];
        max_ctx_act = std::max<int64_t>(max_ctx_act, sl.p + (int64_t) sl.pend.size());
        if (!sl.pend.empty()) read_slots.push_back(b);
        else dec_slots.push_back(b);
    }
    basalt::program::active_decode_slots_atomic().store((int) dec_slots.size(), std::memory_order_relaxed);
    basalt::program::active_max_ctx_atomic().store(max_ctx_act, std::memory_order_relaxed);
    const bool interactive_slo = (o.qos_mode == "interactive-slo") || basalt::program::interactive_slo_enabled();
    const bool sf_on = splitfuse_enabled();
    const int cap = effective_batch_rows_cap(slot_session(act[0]).batch_rows());
    const bool do_splitfuse = sf_on && !dec_slots.empty() && !read_slots.empty() &&
                              (int) dec_slots.size() < basalt::kernels::kWindowSegsMax && cap > 0;
    // C-08: Packed multi-slot batched suffix prefill for deferred BSlot::pend readers (runs up to 4096 suffix rows
    // across all reading slots in 1-2 prefill_batch passes with Block-0 Cascade Prefill, while still running a decode
    // round for any actively decoding slots in the same batch_round). Under BASALT_PATHB_SPLITFUSE=1 with active
    // decode slots, skip blocking prefill_batch and piggyback prefill chunks directly into the decode batch below.
    static const bool batch_prefill_on = [] {
        const char* s = std::getenv("BASALT_PATHB_BATCH_PREFILL");
        return s && std::strcmp(s, "1") == 0;
    }();
    static const bool back2back_prefill_on = [] {
        const char* s = std::getenv("BASALT_PATHB_BACK2BACK_PREFILL");
        return s && std::strcmp(s, "1") == 0;
    }();
    if (batch_prefill_on && !do_splitfuse) {
        if (read_slots.size() >= 2) {
            const int default_q = (dec_slots.empty() || read_slots.size() >= 2) ? 4096 : 2048;
            const int kBatchPrefillQuantum =
                adaptive_prefill_quantum(max_ctx_act, (int) dec_slots.size(), interactive_slo, default_q);
            int total_pend = 0;
            for (const int b : read_slots) total_pend += (int) bs[(size_t) b].pend.size();
            // Wave 1B (BASALT_PATHB_BACK2BACK_PREFILL=1): When no slots are decoding and a burst exceeds 4096 rows
            // up to 8192 rows, run two back-to-back 4096-row prefill waves without inserting a premature partial
            // decode round between Wave 1 and Wave 2 (disabled under interactive-slo to keep chunk latency bounded).
            const int max_waves = (!interactive_slo && back2back_prefill_on && dec_slots.empty() &&
                                   total_pend > kBatchPrefillQuantum && total_pend <= 2 * kBatchPrefillQuantum)
                                      ? 2
                                      : 1;
            bool ran_any_wave = false;
            for (int wave = 0; wave < max_waves; ++wave) {
                int budget = kBatchPrefillQuantum;
                int total_toks = 0;
                const auto tp0 = Clock::now();
                std::vector<int> wave_slots;
                std::vector<basalt::model::ModelSession*> peers;
                std::vector<std::vector<int32_t>> toks;
                std::vector<basalt::model::PrefillRequest> reqs;
                wave_slots.reserve(read_slots.size());
                peers.reserve(read_slots.size());
                toks.reserve(read_slots.size());
                reqs.reserve(read_slots.size());
                for (const int b : read_slots) {
                    if (budget <= 0) break;
                    BSlot& sl = bs[(size_t) b];
                    if (sl.pend.empty()) continue;
                    const int k = (int) std::min<size_t>(sl.pend.size(), (size_t) budget);
                    if (k <= 0) continue;
                    std::vector<int32_t> t((size_t) k);
                    t[0] = sl.x;
                    for (int j = 1; j < k; ++j) t[(size_t) j] = sl.pend[(size_t) (j - 1)];
                    wave_slots.push_back(b);
                    peers.push_back(&slot_session(b));
                    toks.push_back(std::move(t));
                    budget -= k;
                    total_toks += k;
                }
                if (wave_slots.empty()) break;
                for (size_t i = 0; i < wave_slots.size(); ++i) {
                    const BSlot& sl = bs[(size_t) wave_slots[i]];
                    basalt::model::PrefillRequest pr;
                    pr.tokens = toks[i].data();
                    pr.n_tokens = (int) toks[i].size();
                    pr.pos = sl.p;
                    pr.total_tokens = (int) sl.pend.size();
                    pr.more = true;
                    reqs.push_back(pr);
                }
                const basalt::model::Result res = peers[0]->prefill_batch(peers.data(), reqs.data(), (int) peers.size());
                if (res.ok()) {
                    ran_any_wave = true;
                    basalt::log::info("basalt batch", "prefill_batch%s: %zu slots, %d tokens in %.1f ms",
                                      max_waves > 1 ? (wave == 0 ? " [w1/2]" : " [w2/2]") : "",
                                      wave_slots.size(), total_toks,
                                      std::chrono::duration<double, std::milli>(Clock::now() - tp0).count());
                    for (size_t i = 0; i < wave_slots.size(); ++i) {
                        const int b = wave_slots[i];
                        BSlot& sl = bs[(size_t) b];
                        const int k = (int) toks[i].size();
                        sl.ids.insert(sl.ids.end(), toks[i].begin(), toks[i].end());
                        if (sl.sfx)
                            for (int j = 0; j < k; ++j) sl.sfx->append(sl.pend[(size_t) j]);
                        sl.p += k;
                        sl.x = sl.pend[(size_t) (k - 1)];
                        sl.pend.erase(sl.pend.begin(), sl.pend.begin() + k);
                        if (sl.pend.empty() && sl.pend_check && !skip_lazy_turn_ckpt(b, sl.p) && !slot_turn_checkpoint(b)) {
                            std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
                            return false;
                        }
                    }
                    basalt::core::progress_beat();
                } else if (res.status != basalt::model::Status::NotImplemented) {
                    return failed(res.message);
                } else {
                    break;
                }
            }
            if (ran_any_wave) {
                if (dec_slots.empty()) return true;
                act = std::move(dec_slots);
            }
        }
    }
    if (cap <= 0) {
        SlotWin w;
        for (const int b : act) {
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            stats_lookups_begin();
            if (!w.reading) {
                basalt::program::ScopedTreeVerifyBridge tree_bridge;
                if (const basalt::model::Result r = slot_session(b).decode_window(w.d); !r.ok()) return failed(r.message);
                if (tree_bridge.state.used && tree_bridge.state.path_len > 0) {
                    const int plen = std::min(tree_bridge.state.path_len, w.T);
                    for (int j = 0; j < plen; ++j) w.win[(size_t) j] = tree_bridge.state.win_tokens[j];
                    if (plen < w.T) w.win[(size_t) plen] = (w.out[(size_t) plen - 1] == 0) ? 1 : 0;
                }
            } else {
                if (const basalt::model::Result r = slot_session(b).decode_window(w.d); !r.ok()) return failed(r.message);
            }
            if (!slot_window_finish(b, w)) return false;
            stats_lookups_end();
        }
        return true;
    }
    // Wave 4A SplitFuse: Schedule active decode slots first within dec_cap (reserving piggyback room when feasible),
    // then append piggybacked prefill chunks (<=128 tokens, or <=64 when N_dec >= 32) directly into the decode batch.
    int dec_cap = cap;
    if (do_splitfuse) {
        act = dec_slots;
        const int max_piggy = ((int) dec_slots.size() >= 32) ? kSplitFuseHeavyDecMaxChunk : kSplitFuseMaxChunk;
        int64_t total_pend_r = 0;
        for (const int rb : read_slots) total_pend_r += (int64_t) bs[(size_t) rb].pend.size();
        const int want_reserve = (int) std::min<int64_t>(total_pend_r, (int64_t) max_piggy);
        if (cap - want_reserve >= (int) dec_slots.size()) dec_cap = cap - want_reserve;
    }
    // the windows of a round share the batch's rows.  Drafts with stated chances: each slot its leading drafts by
    // batch_confident_shares (one slot: the policy's window).  Drafters that set their own length: each window as it would run alone, shared max-min fairly when
    // they do not fit (a window held to fewer takes its drafts again within its share)
    constexpr int kShortSpecCap = 16;
    constexpr int kLongSpecCap = 96;
    const int n_act = (int) act.size();
    const int slot_cap_by_n = n_act >= 24 ? 2 : n_act >= 6 ? 3 : n_act >= 2 ? 5 : dec_cap;
    int spec_cap = dec_cap, per_slot_cap = std::min(dec_cap, slot_cap_by_n);
    std::vector<SlotWin> wins;
    wins.reserve(act.size() + (do_splitfuse ? read_slots.size() : 0u));
    wins.resize(act.size());
    bool confident = false;
    std::vector<int> rows;
    rows.reserve(act.size() + (do_splitfuse ? read_slots.size() : 0u));
    rows.resize(act.size());
    const BSlot& s0 = bs[(size_t) act[0]];
    if (slot_session(act[0]).own_window(s0.dprob, s0.n_dr) > 0) {
        int64_t max_pos = 0;
        for (int i = 0; i < n_act; ++i) max_pos = std::max(max_pos, bs[(size_t) act[(size_t) i]].p);
        spec_cap = max_pos >= 4096 ? std::min(dec_cap, kLongSpecCap) : std::min(dec_cap, kShortSpecCap);
        const int row_cap = std::min(dec_cap, std::max(n_act, spec_cap));
        per_slot_cap = std::min(row_cap, slot_cap_by_n);
        for (int i = 0; i < n_act; ++i) {
            slot_window_begin(act[(size_t) i], wins[(size_t) i], per_slot_cap);
            rows[(size_t) i] = wins[(size_t) i].T;
        }
        const std::vector<int> share = batch_fair_shares(rows, row_cap);
        for (int i = 0; i < n_act; ++i)
            if (share[(size_t) i] < rows[(size_t) i]) {
                slot_window_begin(act[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
    } else {
        confident = n_act > 1;
        if (confident) per_slot_cap = batch_per_slot_cap(dec_cap, n_act);
        std::vector<std::vector<double>> joint(act.size());
        int64_t max_pos = 0;
        for (int i = 0; i < n_act; ++i) {
            BSlot& sl = bs[(size_t) act[(size_t) i]];
            max_pos = std::max(max_pos, sl.p);
            double all = 1.0;
            const int max_k = std::min(sl.n_dr, std::max(0, per_slot_cap - 1));
            for (int k = 0; k < max_k; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
            // Wave 3B: Include deterministic forced-literal spans (p=1.0) so bucketed/confident allocators grant 1+fk rows.
            if (basalt::program::grammar::Guard::forced_span_enabled() && sl.pend.empty() &&
                sl.guard != nullptr && sl.guard->on() && per_slot_cap >= 2) {
                int32_t fbuf[basalt::spec::DraftPolicy::kMaxT] = {};
                const int fcap = std::min<int>(per_slot_cap - 1, (int) std::size(fbuf));
                const int fk = fcap > 0 ? sl.guard->propose_forced_span(fcap, fbuf) : 0;
                for (int k = 0; k < fk; ++k) {
                    if ((size_t) k >= joint[(size_t) i].size()) joint[(size_t) i].push_back(1.0);
                    else joint[(size_t) i][(size_t) k] = 1.0;
                }
            }
            // v19 W1: Fix C-26(2) x C-07 permanent T=1 deadlock — when sfx_bypass skipped DFlash2 (sl.n_dr == 0)
            // or when suffix lookup offers a deeper/higher-EV continuation, include lookup joint probabilities so
            // batch_shares_bucketed allocates share[i] >= 2 and slot_window_begin can propose sl.sfx!
            if (sl.pend.empty() && sl.sfx && per_slot_cap >= 2) {
                const int sfx_cap = std::min<int>(per_slot_cap - 1, (int) std::size(sl.sbuf));
                const int sfx_k = sfx_cap > 0 ? sl.sfx->propose(sfx_cap, sl.sbuf) : 0;
                const int sfx_m = sl.sfx->last_match();
                if (batch_sfx_opt_enabled()) {
                    wins[(size_t) i].cached_sfx = true;
                    wins[(size_t) i].cached_sfx_k = sfx_k;
                    wins[(size_t) i].cached_sfx_m = sfx_m;
                }
                const bool allow_override = batch_sfx_opt_enabled() &&
                                            sfx_m >= basalt::spec::SuffixDrafter::LONG_ORDER &&
                                            (sl.n_dr == 0 || sl.dprob[0] < 0.85f);
                if (sfx_k > 0 && (sl.n_dr == 0 || sl.sbuf[0] == sl.dr[0] || allow_override)) {
                    const double rate = bpolicy->lookup_rate(sfx_m);
                    double s_all = 1.0;
                    for (int k = 0; k < sfx_k; ++k) {
                        s_all *= rate;
                        if ((size_t) k >= joint[(size_t) i].size()) joint[(size_t) i].push_back(s_all);
                        else if (s_all > joint[(size_t) i][(size_t) k]) joint[(size_t) i][(size_t) k] = s_all;
                    }
                }
            }
        }
        static const bool use_buckets = [] {
            const char* s = std::getenv("BASALT_PATHB_BATCH_BUCKETS");
            return s && std::strcmp(s, "1") == 0;
        }();
        static const double pmin_override = [] {
            const char* s = std::getenv("BASALT_PATHB_BATCH_PMIN");
            return (s && *s) ? std::strtod(s, nullptr) : -1.0;
        }();
        std::vector<int> share;
        if (confident && use_buckets) {
            // C-07: Compute-bound Cascade (57.5K, N>=16) uses stricter p_min=0.28; BW-bound long KV uses p_min=0.12.
            const double p_min = pmin_override >= 0.0 ? pmin_override : ((n_act >= 16 && max_pos < 90000) ? 0.28 : 0.12);
            share = batch_shares_bucketed(joint, dec_cap, per_slot_cap, p_min);
        } else {
            share = confident ? batch_confident_shares(joint, (int) bs.size(), dec_cap) : batch_shares(joint, dec_cap);
        }
        for (int i = 0; i < n_act; ++i) {
            wins[(size_t) i].confident = confident;
            slot_window_begin(act[(size_t) i], wins[(size_t) i], std::min(share[(size_t) i], per_slot_cap));
            rows[(size_t) i] = wins[(size_t) i].T;
        }
    }
    if (do_splitfuse) {
        int cur_rows = 0;
        for (const int r : rows) cur_rows += r;
        int piggy_budget = (n_act >= 32) ? kSplitFuseHeavyDecMaxChunk : kSplitFuseMaxChunk;
        for (const int rb : read_slots) {
            if (piggy_budget <= 0 || cur_rows >= cap || (int) act.size() >= basalt::kernels::kWindowSegsMax) break;
            BSlot& rsl = bs[(size_t) rb];
            if (rsl.pend.empty()) continue;
            const int own_lim = slot_session(rb).window_limit(rsl.p);
            const int64_t avail64 = std::min<int64_t>({(int64_t) rsl.pend.size(), slot_context(rb) - rsl.p,
                                                       own_lim > 0 ? (int64_t) own_lim : INT64_MAX});
            const int want_p = (int) std::min<int64_t>(avail64, (int64_t) piggy_budget);
            const int chunk = splitfuse_piggy_chunk(want_p, cur_rows, n_act, cap);
            if (chunk <= 0) break;
            act.push_back(rb);
            wins.emplace_back();
            SlotWin& rw = wins.back();
            rw.reading = true;
            rw.T = chunk;
            rw.from_sfx = false;
            rw.from_forced = false;
            rw.match = 0;
            rw.win.assign((size_t) chunk, 0);
            rw.out.assign((size_t) chunk, -1);
            rw.win[0] = rsl.x;
            if (chunk > 1) std::copy(rsl.pend.begin(), rsl.pend.begin() + (chunk - 1), rw.win.begin() + 1);
            rw.history.clear();
            rw.d = {};
            rw.d.tokens = rw.win.data();
            rw.d.n_tokens = chunk;
            rw.d.pos = rsl.p;
            rw.d.next_token = nullptr;  // head[i] == 0: skip LM head & sampler for piggybacked prefill rows
            rows.push_back(chunk);
            cur_rows += chunk;
            piggy_budget -= chunk;
        }
    }
    const std::vector<std::vector<size_t>> groups = batch_groups(rows, cap);
    for (const std::vector<size_t>& group : groups) {
        const Clock::time_point t0 = Clock::now();
        stats_lookups_begin();
        std::vector<basalt::model::ModelSession*> ss;
        for (const size_t i : group) ss.push_back(&slot_session(act[i]));
        if (group.size() == 1) {
            SlotWin& w = wins[group[0]];
            if (!w.reading) {
                basalt::program::ScopedTreeVerifyBridge tree_bridge;
                if (const basalt::model::Result r = ss[0]->decode_window(w.d); !r.ok()) return failed(r.message);
                if (tree_bridge.state.used && tree_bridge.state.path_len > 0) {
                    const int plen = std::min(tree_bridge.state.path_len, w.T);
                    for (int j = 0; j < plen; ++j) w.win[(size_t) j] = tree_bridge.state.win_tokens[j];
                    if (plen < w.T) w.win[(size_t) plen] = (w.out[(size_t) plen - 1] == 0) ? 1 : 0;
                }
            } else {
                if (const basalt::model::Result r = ss[0]->decode_window(w.d); !r.ok()) return failed(r.message);
            }
        } else {
            std::vector<basalt::model::DecodeRequest> rq;
            for (const size_t i : group) rq.push_back(wins[i].d);
            if (const basalt::model::Result r = ss[0]->decode_batch(ss.data(), rq.data(), (int) group.size()); !r.ok()) return failed(r.message);
            // C-28(2): Pre-scan grammar guards across the batch group and resolve >=2 misses in ONE batched
            // 25 KB/slot bitmask H2D + 1 sample_tokens_batch kernel + 1 sync instead of K serial redraws!
            std::vector<size_t> miss_gi;
            std::vector<basalt::model::ModelSession*> miss_ss;
            std::vector<int> miss_rows;
            std::vector<std::vector<uint32_t>> miss_bits;
            for (const size_t i : group) {
                SlotWin& w = wins[i];
                if (w.reading) continue;
                const int b = act[i];
                BSlot& sl = bs[(size_t) b];
                if (sl.guard == nullptr || !sl.guard->on()) continue;
                const int T = w.T;
                if (w.from_forced) {
                    for (int r = 0; r < T - 1; ++r) w.out[(size_t) r] = w.win[(size_t) r + 1];
                }
                int a = 0;
                while (a < T - 1 && w.win[(size_t) a + 1] == w.out[(size_t) a]) ++a;
                const int64_t ctx = slot_context(b);
                int scan_rows = 0;
                for (int r = 0; r <= a; ++r) {
                    ++scan_rows;
                    const int32_t y = w.out[(size_t) r];
                    const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                    if (eos || sl.stop || sl.produced + scan_rows >= sl.max_new || sl.p + scan_rows + 2 > ctx) break;
                }
                const int miss = sl.guard->scan(w.out.data(), scan_rows, 0);
                w.grammar_scanned = true;
                w.grammar_miss = miss;
                if (miss >= 0) {
                    std::vector<uint32_t> bits;
                    sl.guard->pack_allow_bits({}, true, bits);
                    if (!basalt::program::grammar::Guard::any_allowed(bits)) {
                        sl.guard->mark_dead();
                        w.grammar_dead = true;
                    } else {
                        miss_gi.push_back(i);
                        miss_ss.push_back(&slot_session(b));
                        miss_rows.push_back(miss);
                        miss_bits.push_back(std::move(bits));
                    }
                }
            }
            if (miss_gi.size() >= 2) {
                std::vector<const uint32_t*> bit_ptrs(miss_gi.size());
                for (size_t m = 0; m < miss_gi.size(); ++m) bit_ptrs[m] = miss_bits[m].data();
                std::vector<int32_t> redrawn(miss_gi.size(), 0);
                const int n_words = (int) miss_bits[0].size();
                const basalt::model::Result mr = miss_ss[0]->resample_batch_bits(
                    miss_ss.data(), miss_rows.data(), bit_ptrs.data(), n_words, nullptr, redrawn.data(), (int) miss_gi.size());
                if (!mr.ok()) return failed(mr.message);
                for (size_t m = 0; m < miss_gi.size(); ++m) {
                    SlotWin& w = wins[miss_gi[m]];
                    BSlot& sl = bs[(size_t) act[miss_gi[m]]];
                    if (sl.guard->accept_redrawn(redrawn[m])) {
                        w.out[(size_t) w.grammar_miss] = redrawn[m];
                        w.grammar_resolved = true;
                    }
                }
            }
        }
        // every slot's tokens and the rows each keeps, then the group's drafts as one pass, then each slot's tokens out
        // and drafts read
        std::vector<int> kept;
        std::vector<basalt::model::ModelSession*> ds;
        std::vector<int> ds_slots;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            wins[i].round0 = t0;
            wins[i].solo = group.size() == 1;
            if (!slot_window_accept(act[i], wins[i])) return false;
            kept.push_back(wins[i].kept);
            // bound drafted tokens to what a slot's share of the batch window can verify next round; a confident round's
            // slots draft the most the rule may take (unlocks up to per_slot_cap-1 = 7 under 512-row batching!)
            if (confident && wins[i].want > 0) {
                wins[i].want = std::max(kSpecMax, std::min(per_slot_cap - 1, slot_session(act[i]).max_window() - 1));
            } else {
                wins[i].want = std::min(wins[i].want, std::min(per_slot_cap - 1, std::max(0, (spec_cap + n_act - 1) / n_act - 1)));
            }
            if (wins[i].want > 0) {
                BSlot& sl = bs[(size_t) act[i]];
                // Wave 3B: Pre-draft grammar forced-span bypass — skip launching GPU DFlash2 when next window has a
                // deterministic forced literal span (zero entropy, 100% exact under target verify).
                bool forced_bypass = false;
                if (basalt::program::grammar::Guard::forced_span_enabled() && sl.guard != nullptr && sl.guard->on()) {
                    int32_t probe = 0;
                    if (sl.guard->propose_forced_span(1, &probe) > 0) {
                        forced_bypass = true;
                        wins[i].want = 0;
                    }
                }
                // C-26(2): Pre-draft batch SFXD bypass — skip launching GPU DFlash2 when suffix lookup already has
                // a long high-confidence verbatim match at the updated tail.
                bool sfx_bypass = false;
                if (!forced_bypass && sl.sfx) {
                    const int sfx_want = std::min<int>(wins[i].want, (int) std::size(sl.sbuf));
                    const int sk = sfx_want > 0 ? sl.sfx->propose(sfx_want, sl.sbuf) : 0;
                    const int sm = sl.sfx->last_match();
                    if (sm >= 2 * basalt::spec::SuffixDrafter::LONG_ORDER &&
                        sk >= std::min(sfx_want, basalt::spec::SuffixDrafter::LONG_ORDER) &&
                        bpolicy->lookup_rate(sm) >= 0.90) {
                        sfx_bypass = true;
                        wins[i].want = 0;
                    }
                }
                if (!forced_bypass && !sfx_bypass) {
                    ds.push_back(&slot_session(act[i]));
                    ds_slots.push_back(act[i]);
                    anchors.push_back(sl.x);
                    dpos.push_back(sl.p);
                    dn.push_back(wins[i].want);
                }
            }
        }
        if (const basalt::model::Result r = ss[0]->decode_kept(ss.data(), kept.data(), (int) ss.size()); !r.ok()) return failed(r.message);
        if (!ds.empty()) {
            basalt::model::Result r;
            if (dflash_grammar_enabled()) {
                size_t words = 0;
                for (const int sb : ds_slots) {
                    const BSlot& sl = bs[(size_t) sb];
                    if (sl.guard != nullptr && sl.guard->on()) {
                        words = sl.guard->allow_bits_words();
                        if (words > 0) break;
                    }
                }
                if (words > 0) {
                    thread_local std::vector<uint32_t> batch_allow_slab;
                    const size_t need = ds_slots.size() * words;
                    if (batch_allow_slab.size() < need) batch_allow_slab.resize(need);
                    std::vector<const uint32_t*> allow_ptrs(ds_slots.size(), nullptr);
                    bool any_bits = false;
                    for (size_t j = 0; j < ds_slots.size(); ++j) {
                        const BSlot& sl = bs[(size_t) ds_slots[j]];
                        if (sl.guard != nullptr && sl.guard->on()) {
                            uint32_t* dst = batch_allow_slab.data() + j * words;
                            if (sl.guard->pack_allow_bits_into(dst, words)) {
                                allow_ptrs[j] = dst;
                                any_bits = true;
                            }
                        }
                    }
                    if (any_bits) {
                        basalt::program::ScopedDraftAllowBits scoped(allow_ptrs.data(), (int) words, (int) ds.size());
                        r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
                    } else {
                        r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
                    }
                } else {
                    r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
                }
            } else {
                r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
            }
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        stats_lookups_end();
        // C-06: Pass 1 — emit ALL BT token lines for the group in one buffered fwrite + single fflush BEFORE Pass 2
        // waits on draft_end(), overlapping host/Python token delivery with GPU DFlash2Batch drafting!
#ifdef BASALT_WITH_HTTP_CPP
        if (http_bridge_) {
            for (const size_t i : group) {
                if (!wins[i].reading && wins[i].emitted_n > 0) {
                    http_bridge_->emit_slot_tokens(act[i], wins[i].emitted_ids, (size_t) wins[i].emitted_n);
                    wins[i].emitted_n = 0;
                }
            }
        } else
#endif
        {
            std::string batch_out;
            for (const size_t i : group) {
                if (!wins[i].reading && !wins[i].line.empty()) {
                    batch_out += wins[i].line;
                    batch_out.push_back('\n');
                    wins[i].line.clear();
                }
            }
            if (!batch_out.empty()) {
                basalt::protocol::emit_text(batch_out);
                std::fflush(stdout);
            }
        }
        bool any_done = false;
        for (const size_t i : group) {
            if (wins[i].fin != nullptr) any_done = true;
            if (!slot_window_end(act[i], wins[i])) return false;
        }
        if (any_done) std::fflush(stdout);
    }
    return true;
}

}  // namespace basalt::program::serve
