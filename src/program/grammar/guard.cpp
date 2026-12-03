// src/program/grammar/guard.cpp - the pack's vocabulary and the per-request window check.
#include "basalt/program/grammar/guard.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/json_scan.hpp"
#include "basalt/log.hpp"

namespace basalt::program::grammar {

namespace {

using json::next_cp;
using json::put_utf8;
using json::Scan;

// the byte-level BPE spelling: a printable byte stands for itself, the others for U+0100 upward in byte order
const std::unordered_map<uint32_t, uint8_t>& char_to_byte() {
    static const std::unordered_map<uint32_t, uint8_t> table = [] {
        std::unordered_map<uint32_t, uint8_t> t;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            t[plain ? (uint32_t) b : next++] = (uint8_t) b;
        }
        return t;
    }();
    return table;
}

ReplyForm g_reply_form;

// True when a control token's literal text appears in the active tool-call form (so the grammar trie and lazy trigger
// can match it by bytes). Single-character tokens are excluded so punctuation cannot collide.
bool in_tool_form(const ToolForm& tf, const std::string& key) {
    if (key.size() < 2) return false;
    for (const std::string* s : {&tf.call_open, &tf.call_close, &tf.fn_open, &tf.fn_mid, &tf.fn_close,
                                 &tf.param_open, &tf.param_mid_text, &tf.param_mid_value, &tf.param_close,
                                 &tf.text_end, &tf.trigger}) {
        if (!s->empty() && s->find(key) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

void set_reply_form(const ReplyForm& form) { g_reply_form = form; }
const ReplyForm& reply_form() { return g_reply_form; }

bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err) {
    std::vector<int8_t> types(n_vocab, -1);
    {
        Scan sc{types_json};
        if (!sc.eat('[')) { err = "token_type.json: not an array"; return false; }
        size_t id = 0;
        if (!sc.eat(']')) {
            do {
                int64_t t = 0;
                if (!sc.integer(t)) { err = "token_type.json: bad entry"; return false; }
                if (id < n_vocab) types[id] = (int8_t) t;
                ++id;
            } while (sc.eat(','));
        }
    }
    std::vector<uint8_t> is_end_id(n_vocab, 0);
    for (int32_t e : end_ids) {
        if (e >= 0 && (size_t) e < n_vocab) is_end_id[(size_t) e] = 1;
    }
    std::vector<std::string> bytes(n_vocab);
    out.think_open = out.think_close = out.block_header = out.answer_open = -1;
    const ReplyForm& form = reply_form();
    const ToolForm& tform = tool_form();
    const bool blocks = !form.header.empty();
    const auto& to_byte = char_to_byte();
    Scan sc{vocab_json};
    if (!sc.eat('{')) { err = "vocab.json: not an object"; return false; }
    std::string key;
    if (!sc.eat('}')) {
        do {
            int64_t id = 0;
            if (!sc.str(key) || !sc.eat(':') || !sc.integer(id)) { err = "vocab.json: bad entry"; return false; }
            if (id < 0 || (size_t) id >= n_vocab) continue;
            const int ty = types[(size_t) id];
            std::string& b = bytes[(size_t) id];
            if (ty == 3 || ty == 4) {   // thinking and block markers may be control or user-defined added tokens
                if (blocks && key == form.header) out.block_header = (int32_t) id;
                else if (key == form.think_open) out.think_open = (int32_t) id;
                else if (key == form.think_close) out.think_close = (int32_t) id;
                else if (blocks && key == form.answer_open) out.answer_open = (int32_t) id;
            }
            if (ty == 5 || ty == 6) continue;   // unused and byte entries never appear as text
            if (ty == 3) {
                // Control tokens referenced by the active tool form keep their literal text so tool grammars and
                // triggers can match them; turn-ending control tokens stay non-text.
                if (!is_end_id[(size_t) id] && in_tool_form(tform, key)) b = key;
                continue;
            }
            if (ty == 4) {
                b = key;   // an added token keeps its literal text
                continue;
            }
            for (size_t i = 0; i < key.size();) {
                const uint32_t cp = next_cp(key, i);
                const auto it = to_byte.find(cp);
                if (it != to_byte.end()) b += (char) it->second;
                else put_utf8(b, cp);
            }
        } while (sc.eat(','));
    }
    if (!sc.eat('}')) { err = "vocab.json: unterminated"; return false; }
    std::vector<int32_t> ends = end_ids;
    if (blocks && (out.block_header < 0 || out.think_close < 0))   // not this vocabulary's form: no thinking known
        out.think_open = out.think_close = out.block_header = out.answer_open = -1;
    // When the block end is also a literal tool-form delimiter, keep it out of Vocab::end_ids so tool grammars can
    // match it in the trie; Guard gates it directly during block-answer phases.
    if (out.block_header >= 0 && bytes[(size_t) out.think_close].empty() &&
        std::find(ends.begin(), ends.end(), out.think_close) == ends.end())
        ends.push_back(out.think_close);   // the answer block's end: allowed where the grammar can end
    out.vocab = std::make_shared<const Vocab>(std::move(bytes), std::move(ends));
    return true;
}

bool Guard::begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err) {
    err.clear();
    on_ = false;
    windows_ = misses_ = fallbacks_ = ns_ = 0;
    header_starts_call_ = false;
    RequestGrammar rg = grammar_from_request(grammar_json, err);
    if (!err.empty()) return false;
    // A reply of blocks that may not think, outside a grammar that holds the block structure: the guard only keeps the
    // thinking block from opening.
    ban_think_ = pv_.block_header >= 0 && !rg.think;
    call_names_ = rg.call_names;
    must_call_ = rg.must_call;
    first_mask_.clear();
    after_header_ = n_prompt > 0 && prompt[n_prompt - 1] == pv_.block_header;
    has_grammar_ = (bool) rg.grammar;
    if (!rg.grammar) {
        if (!ban_think_) return true;
        blocks_ = thinking_ = false;
        text_only_ = !rg.calls && pv_.answer_open >= 0;
        phase_ = Phase::answer;
        on_ = true;
        return true;
    }
    st_ = GrammarState(rg.grammar, rg.triggers);
    // A reply of blocks under a grammar from the first answer token: thinking blocks, then the answer block. A lazy
    // grammar (tool calls) finds its own start.
    blocks_ = pv_.block_header >= 0 && !rg.triggers.lazy();
    const bool has_header_text = pv_.block_header >= 0 && (size_t) pv_.block_header < pv_.vocab->size() &&
                                 !pv_.vocab->bytes(pv_.block_header).empty();
    if (blocks_ && has_header_text && st_.allows(pv_.vocab->bytes(pv_.block_header), pv_.block_header)) {
        header_starts_call_ = true;
    } else if (!blocks_ && after_header_ && has_header_text) {
        st_.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header);
    }
    allow_think_ = rg.think;
    ban_think_ = ban_think_ && !blocks_;   // a grammar of blocks bans thinking through its phases
    phase_ = blocks_ ? Phase::between : Phase::answer;
    // generation starts inside a thinking block when the prompt's last think tag opens one (a reply of blocks: after
    // the prompt's last block marker)
    thinking_ = false;
    for (size_t i = n_prompt; i-- > 0;) {
        const int64_t t = prompt[i];
        if (t == pv_.think_close) break;
        if (t == pv_.think_open) { thinking_ = true; break; }
        if (blocks_ && t == pv_.block_header) { phase_ = Phase::opened; break; }
        if (blocks_ && t == pv_.answer_open) { phase_ = Phase::answer; break; }
    }
    on_ = true;
    return true;
}

bool Guard::is_end(int32_t token) const {
    const auto& ends = pv_.vocab->end_ids();
    return token != pv_.think_close && std::find(ends.begin(), ends.end(), token) != ends.end();
}

void Guard::build_first_mask() const {
    if (!first_mask_.empty()) return;
    const size_t n = pv_.vocab->size();
    first_mask_.assign(n, (uint8_t) 0);
    for (size_t i = 0; i < n; ++i) {
        const std::string& b = pv_.vocab->bytes((int32_t) i);
        if (b.empty()) continue;
        for (const std::string& name : call_names_)
            if (name.compare(0, b.size(), b) == 0) { first_mask_[i] = 1; break; }
    }
}

// the first token of a block that is not a text block: the start of a tool call's name
bool Guard::opens_block(int32_t token) const {
    if (text_only_ || call_names_.empty()) return !text_only_;
    build_first_mask();
    return token >= 0 && (size_t) token < first_mask_.size() && first_mask_[(size_t) token];
}

bool Guard::feed_state(GrammarState& st, bool& thinking, bool& blocks, bool& after_header, bool& header_starts_call,
                       Phase& phase, int32_t token) const {
    const bool next_after = token == pv_.block_header;
    if (ban_think_) {
        if (token == pv_.think_open) return false;
        if (after_header && !(token == pv_.answer_open && !must_call_) && !opens_block(token)) return false;
        if (!has_grammar_) {
            after_header = next_after;
            return true;
        }
    }
    auto accept_ok = [&]() {
        if (ban_think_) after_header = next_after;
        return true;
    };
    if (thinking) {
        if (token == pv_.think_close) {
            thinking = false;
            if (blocks) phase = Phase::between;
            return accept_ok();
        }
        if (!blocks) return accept_ok();
        if (token == pv_.block_header) {   // the next block opened without closing this one
            thinking = false;
            phase = Phase::opened;
            return accept_ok();
        }
        return !is_end(token) ? accept_ok() : false;   // the reply does not end before its answer
    }
    if (blocks) {
        if (phase == Phase::between) {
            if (token != pv_.block_header) return false;
            phase = Phase::opened;
            return accept_ok();
        }
        if (phase == Phase::done) return is_end(token) ? accept_ok() : false;
        if (phase == Phase::opened) {
            if (token == pv_.think_open && allow_think_) { thinking = true; return accept_ok(); }
            if (token == pv_.answer_open) { phase = Phase::answer; return accept_ok(); }
            // else the answer's first text, or a tool call starting right after the header
        }
        if (token == pv_.block_header) return false;
        if (token == pv_.think_close) {
            if (st.active() && !st.allows_end()) return false;
            phase = Phase::done;   // the answer block ended
            return accept_ok();
        }
    }
    const auto& ends = pv_.vocab->end_ids();
    if (std::find(ends.begin(), ends.end(), token) != ends.end()) {
        if (st.active() && !st.allows_end()) return false;
        if (blocks && token == pv_.think_close) phase = Phase::done;   // the answer block ended
        return accept_ok();
    }
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return !st.active() ? accept_ok() : false;
    const std::string& b = pv_.vocab->bytes(token);
    if (b.empty()) {
        if (st.active()) return false;   // a control token is not text
        // A non-text control token (such as a block content tag) breaks any partial trigger prefix in tail_.
        st.reset();
        return accept_ok();
    }
    if (st.accept(b, token)) {
        if (blocks) phase = Phase::answer;
        return accept_ok();
    }
    if (blocks && phase == Phase::opened && header_starts_call) {
        GrammarState cs = st.clone();
        if (cs.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header) && cs.accept(b, token)) {
            st = std::move(cs);
            blocks = false;
            header_starts_call = false;
            phase = Phase::answer;
            return accept_ok();
        }
    }
    return false;
}

bool Guard::feed(int32_t token) {
    return feed_state(st_, thinking_, blocks_, after_header_, header_starts_call_, phase_, token);
}

int Guard::scan(const int32_t* out, int rows, int first) {
    const auto t0 = std::chrono::steady_clock::now();
    int miss = -1;
    for (int t = first; t < rows; ++t)
        if (!feed(out[t])) { miss = t; break; }
    ++windows_;
    if (miss >= 0) ++misses_;
    ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return miss;
}

void Guard::mask_bias(const std::vector<float>& user_bias, bool use_cache, std::vector<float>& bias) {
    const size_t n = pv_.vocab->size();
    const auto allow = [&](int32_t t) { if (t >= 0 && (size_t) t < n) mask_[(size_t) t] = 1; };
    if (ban_think_) {
        if (has_grammar_) st_.fill_mask(*pv_.vocab, mask_, use_cache);
        else mask_.assign(n, (uint8_t) 1);
        if (after_header_ && (text_only_ || !call_names_.empty()) && !(has_grammar_ && st_.active())) {
            mask_.assign(n, (uint8_t) 0);
            if (!must_call_) allow(pv_.answer_open);
            if (!text_only_) {
                build_first_mask();
                for (size_t i = 0; i < n; ++i) if (first_mask_[i]) mask_[i] = 1;
            }
        }
        if (pv_.think_open >= 0 && (size_t) pv_.think_open < n) mask_[(size_t) pv_.think_open] = 0;
    } else if (blocks_ && thinking_) {
        mask_.assign(n, (uint8_t) 1);
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e) && e >= 0 && (size_t) e < n) mask_[(size_t) e] = 0;
    } else if (blocks_ && phase_ == Phase::between) {
        mask_.assign(n, (uint8_t) 0);
        allow(pv_.block_header);
    } else if (blocks_ && phase_ == Phase::done) {
        mask_.assign(n, (uint8_t) 0);
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e)) allow(e);
    } else {
        st_.fill_mask(*pv_.vocab, mask_, use_cache);
        if (blocks_ && phase_ == Phase::opened && header_starts_call_) {
            GrammarState cs = st_.clone();
            if (cs.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header)) {
                std::vector<uint8_t> call_mask;
                cs.fill_mask(*pv_.vocab, call_mask, use_cache);
                for (size_t i = 0; i < n; ++i) mask_[i] |= call_mask[i];
            }
        }
        if (blocks_) {
            const auto forbid = [&](int32_t t) { if (t >= 0 && (size_t) t < n) mask_[(size_t) t] = 0; };
            forbid(pv_.block_header);
            if (st_.allows_end()) allow(pv_.think_close);
            else forbid(pv_.think_close);
            if (phase_ == Phase::opened) {   // the grammar's first text, or a block's tag
                allow(pv_.answer_open);
                if (allow_think_) allow(pv_.think_open);
            }
        }
    }
    bias.resize(n);
    const bool u = user_bias.size() == n;
    for (size_t i = 0; i < n; ++i) bias[i] = mask_[i] ? (u ? user_bias[i] : 0.0f) : -INFINITY;
}

std::string Guard::describe() const {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%zu live stacks, %s, %s", st_.stack_elements().size(),
                  st_.accepting() ? "complete" : "incomplete", st_.dead() ? "dead end" : "open");
    return buf;
}

Redraw Guard::redraw(const std::vector<float>& user_bias, const DrawFn& draw, const LogitsFn& logits, int32_t& token) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](Redraw r) {
        ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        return r;
    };
    const auto allowed = [](const std::vector<float>& b) {
        return std::any_of(b.begin(), b.end(), [](float v) { return v > -INFINITY; });
    };
    const auto dead = [&] {
        basalt::log::error("basalt grammar", "no token is allowed here (%s); the reply ends", describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    };
    std::vector<float> bias;
    mask_bias(user_bias, true, bias);
    if (!allowed(bias)) return dead();
    int32_t t = 0;
    if (!draw(bias, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    basalt::log::warn("basalt grammar", "a masked draw was refused by the grammar (token %d, %s); drawing again", (int) t,
                      describe().c_str());
    mask_bias(user_bias, false, bias);
    if (!allowed(bias)) return dead();
    if (!draw(bias, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    // still refused: the likeliest token the grammar accepts, tried best first (a few, in case the mask and accept differ)
    std::vector<float> lg;
    if (!logits(lg) || lg.size() != bias.size()) return done(Redraw::failed);
    std::vector<uint32_t> cand;
    for (size_t i = 0; i < bias.size(); ++i) {
        if (!(bias[i] > -INFINITY)) continue;
        lg[i] += bias[i];
        if (lg[i] > -INFINITY) cand.push_back((uint32_t) i);   // finite or +inf (not -inf, not nan)
    }
    if (cand.empty()) {
        basalt::log::error("basalt grammar", "every allowed token has a non-finite logit (%s); the reply ends",
                           describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    }
    const size_t k = std::min<size_t>(cand.size(), 8);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t) k, cand.end(),
                      [&](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (size_t i = 0; i < k; ++i) {
        if (!feed((int32_t) cand[i])) continue;
        token = (int32_t) cand[i];
        ++fallbacks_;
        basalt::log::warn("basalt grammar", "the draw was refused again; token %d is the likeliest the grammar accepts", (int) token);
        return done(Redraw::fallback);
    }
    return dead();
}

void Guard::pack_bits_state(const GrammarState& st, bool thinking, bool blocks, bool after_header,
                            bool header_starts_call, Phase phase, const std::vector<float>& user_bias,
                            bool use_cache, std::vector<uint32_t>& bits) const {
    const size_t n = pv_.vocab->size();
    const size_t words = (n + 31u) >> 5;
    const auto set_all = [&]() {
        bits.assign(words, 0xFFFFFFFFu);
        if ((n & 31u) != 0 && words > 0) bits[words - 1] = (1u << (n & 31u)) - 1u;
    };
    const auto allow = [&](int32_t t) {
        if (t >= 0 && (size_t) t < n) bits[(size_t) t >> 5] |= (1u << ((uint32_t) t & 31u));
    };
    const auto forbid = [&](int32_t t) {
        if (t >= 0 && (size_t) t < n) bits[(size_t) t >> 5] &= ~(1u << ((uint32_t) t & 31u));
    };
    if (ban_think_) {
        if (has_grammar_) st.fill_mask_bits(*pv_.vocab, bits, use_cache);
        else set_all();
        if (after_header && (text_only_ || !call_names_.empty()) && !(has_grammar_ && st.active())) {
            bits.assign(words, 0u);
            if (!must_call_) allow(pv_.answer_open);
            if (!text_only_) {
                build_first_mask();
                for (size_t i = 0; i < n; ++i)
                    if (first_mask_[i]) bits[i >> 5] |= (1u << (i & 31u));
            }
        }
        forbid(pv_.think_open);
    } else if (blocks && thinking) {
        set_all();
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e)) forbid(e);
    } else if (blocks && phase == Phase::between) {
        bits.assign(words, 0u);
        allow(pv_.block_header);
    } else if (blocks && phase == Phase::done) {
        bits.assign(words, 0u);
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e)) allow(e);
    } else {
        st.fill_mask_bits(*pv_.vocab, bits, use_cache);
        if (blocks && phase == Phase::opened && header_starts_call) {
            GrammarState cs = st.clone();
            if (cs.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header)) {
                cs.fill_mask_bits(*pv_.vocab, call_bits_scratch_, use_cache);
                for (size_t w = 0; w < words && w < call_bits_scratch_.size(); ++w) bits[w] |= call_bits_scratch_[w];
            }
        }
        if (blocks) {
            forbid(pv_.block_header);
            if (st.allows_end()) allow(pv_.think_close);
            else forbid(pv_.think_close);
            if (phase == Phase::opened) {
                allow(pv_.answer_open);
                if (allow_think_) allow(pv_.think_open);
            }
        }
    }
    if (user_bias.size() == n) {
        for (size_t i = 0; i < n; ++i) {
            if (!(user_bias[i] > -INFINITY)) bits[i >> 5] &= ~(1u << (i & 31u));
        }
    }
}

void Guard::pack_allow_bits(const std::vector<float>& user_bias, bool use_cache, std::vector<uint32_t>& bits) {
    pack_bits_state(st_, thinking_, blocks_, after_header_, header_starts_call_, phase_, user_bias, use_cache, bits);
}

bool Guard::pack_allow_bits_into(uint32_t* dst, size_t n_words, const std::vector<float>& user_bias,
                                 bool use_cache) const {
    if (!on_ || !pv_.vocab || !dst) return false;
    const size_t words = allow_bits_words();
    if (n_words < words) return false;
    pack_bits_state(st_, thinking_, blocks_, after_header_, header_starts_call_, phase_, user_bias, use_cache,
                    bits_scratch_);
    if (words > 0) std::memcpy(dst, bits_scratch_.data(), words * sizeof(uint32_t));
    if (n_words > words) std::memset(dst + words, 0, (n_words - words) * sizeof(uint32_t));
    return true;
}

bool Guard::forced_span_enabled() {
    const char* s = std::getenv("BASALT_PATHB_GRAMMAR_FORCED_SPAN");
    return s && std::strcmp(s, "1") == 0;
}

int Guard::propose_forced_span(int max_k, int32_t* out_ids, const std::vector<float>& user_bias) const {
    if (!on_ || !pv_.vocab || max_k <= 0 || !out_ids) return 0;
    const size_t n = pv_.vocab->size();
    if (n == 0) return 0;
    const auto& ends = pv_.vocab->end_ids();
    const bool large_vocab = n > ends.size() + 3u;
    const bool has_user_bias = user_bias.size() == n;
    const auto clearly_unconstrained = [&](const GrammarState& st, bool thinking, bool blocks, bool after_header) {
        if (!large_vocab || has_user_bias) return false;
        if (thinking) return true;
        if (ban_think_ && !has_grammar_ && !after_header) return true;
        if (has_grammar_ && !st.active() && !blocks && !(ban_think_ && after_header)) return true;
        return false;
    };
    if (clearly_unconstrained(st_, thinking_, blocks_, after_header_)) return 0;

    GrammarState sim_st = st_.clone();
    bool sim_thinking = thinking_;
    bool sim_blocks = blocks_;
    bool sim_after_header = after_header_;
    bool sim_header_starts_call = header_starts_call_;
    Phase sim_phase = phase_;

    int emitted = 0;
    while (emitted < max_k) {
        if (clearly_unconstrained(sim_st, sim_thinking, sim_blocks, sim_after_header)) break;
        pack_bits_state(sim_st, sim_thinking, sim_blocks, sim_after_header, sim_header_starts_call, sim_phase,
                        user_bias, true, bits_scratch_);
        const size_t words = bits_scratch_.size();
        int32_t only_tok = -1;
        bool multiple = false;
        for (size_t w = 0; w < words; ++w) {
            const uint32_t word = bits_scratch_[w];
            if (word == 0u) continue;
            if (only_tok >= 0 || (word & (word - 1u)) != 0u) {
                multiple = true;
                break;
            }
            const unsigned bit = (unsigned) std::countr_zero(word);
            only_tok = static_cast<int32_t>((w << 5) + (size_t) bit);
        }
        if (multiple || only_tok < 0 || (size_t) only_tok >= n) break;
        const bool is_turn_eos = sim_blocks ? is_end(only_tok)
                                            : (std::find(ends.begin(), ends.end(), only_tok) != ends.end());
        if (is_turn_eos) break;
        if (!feed_state(sim_st, sim_thinking, sim_blocks, sim_after_header, sim_header_starts_call, sim_phase,
                        only_tok))
            break;
        out_ids[emitted++] = only_tok;
    }
    return emitted;
}

bool Guard::any_allowed(const std::vector<uint32_t>& bits) {
    for (uint32_t w : bits)
        if (w != 0u) return true;
    return false;
}

void Guard::mark_dead() {
    basalt::log::error("basalt grammar", "no token is allowed here (%s); the reply ends", describe().c_str());
    on_ = false;
}

Redraw Guard::redraw_bits(const std::vector<float>& user_bias, const DrawBitsFn& draw_bits, const LogitsFn& logits,
                          int32_t& token) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](Redraw r) {
        ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        return r;
    };
    const auto dead = [&] {
        mark_dead();
        return done(Redraw::dead);
    };
    pack_allow_bits(user_bias, true, bits_scratch_);
    if (!any_allowed(bits_scratch_)) return dead();
    int32_t t = 0;
    if (!draw_bits(bits_scratch_, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    basalt::log::warn("basalt grammar", "a masked draw was refused by the grammar (token %d, %s); drawing again", (int) t,
                      describe().c_str());
    pack_allow_bits(user_bias, false, bits_scratch_);
    if (!any_allowed(bits_scratch_)) return dead();
    if (!draw_bits(bits_scratch_, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    const size_t n = pv_.vocab->size();
    std::vector<float> lg;
    if (!logits(lg) || lg.size() != n) return done(Redraw::failed);
    const bool u = user_bias.size() == n;
    std::vector<uint32_t> cand;
    for (size_t i = 0; i < n; ++i) {
        if (!((bits_scratch_[i >> 5] >> (i & 31u)) & 1u)) continue;
        if (u) lg[i] += user_bias[i];
        if (lg[i] > -INFINITY) cand.push_back((uint32_t) i);
    }
    if (cand.empty()) {
        basalt::log::error("basalt grammar", "every allowed token has a non-finite logit (%s); the reply ends",
                           describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    }
    const size_t k = std::min<size_t>(cand.size(), 8);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t) k, cand.end(),
                      [&](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (size_t i = 0; i < k; ++i) {
        if (!feed((int32_t) cand[i])) continue;
        token = (int32_t) cand[i];
        ++fallbacks_;
        basalt::log::warn("basalt grammar", "the draw was refused again; token %d is the likeliest the grammar accepts", (int) token);
        return done(Redraw::fallback);
    }
    return dead();
}

}  // namespace basalt::program::grammar
