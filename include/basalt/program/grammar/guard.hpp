// include/basalt/program/grammar/guard.hpp - one request's grammar, checked against the tokens a verify window produced.
//
// vocab_from_pack builds token id -> bytes from the pack's tokenizer files. A Guard holds the request's GrammarState and,
// after each window, scans the sampled tokens in order: the first one the grammar does not allow is reported, and the
// caller hands redraw() two callbacks to draw that row again under the grammar's mask and to read its logits. The guard
// never switches itself off over a refused draw: it redraws under a fresh mask, then picks the likeliest token the
// grammar accepts, and only a state with no allowed token at all ends the request. Nothing here knows a GPU or an OS.
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/reply_form.hpp"

namespace basalt::program::grammar {

struct PackVocab {
    std::shared_ptr<const Vocab> vocab;
    int32_t think_open = -1;    ///< the token that opens a thinking block, or -1
    int32_t think_close = -1;   ///< the token that closes it (a reply of blocks: that ends any block), or -1
    int32_t block_header = -1;  ///< a reply of blocks: the token that opens a block, else -1
    int32_t answer_open = -1;   ///< a reply of blocks: the tag of the answer block, or -1
};

/// `vocab_json` is tokenizer/vocab.json ({"token text": id}, byte-level BPE spelling), `types_json` is
/// tokenizer/token_type.json (one type per id: 3 control, 4 user-defined added token, 5 unused, 6 byte). Ids from
/// 0 to n_vocab - 1; an id without an entry has no text. `end_ids` are the tokens that finish generation. The thinking
/// tokens are reply_form()'s: the default form's are added tokens, a reply of blocks' may be control tokens, and its
/// block end joins the end tokens (the answer block ends only where the grammar can).
bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err);

/// Draws the refused row again with `bias` (n_vocab floats, added to the logits) and returns the token; false on a failure.
using DrawFn = std::function<bool(const std::vector<float>& bias, int32_t& token)>;
/// C-28: Draws the refused row again with a packed `allow_bits` bitmask ((n_vocab+31)/32 words; bit 0 bans token); false on a failure.
using DrawBitsFn = std::function<bool(const std::vector<uint32_t>& allow_bits, int32_t& token)>;
/// Reads the refused row's logits (n_vocab floats); false on a failure.
using LogitsFn = std::function<bool(std::vector<float>& logits)>;

/// What redraw() settled on.
enum class Redraw {
    drawn,      ///< the draw under the mask was allowed
    fallback,   ///< it was refused twice: the token is the likeliest one the grammar accepts
    dead,       ///< no token is allowed (a grammar dead end, or the request's bias rules every allowed one out): end the request
    failed,     ///< a callback failed
};

class Guard {
public:
    Guard(PackVocab vocab) : pv_(std::move(vocab)) {}

    /// Starts a request. `grammar_json` is the request's "grammar" object. `prompt` ends where generation starts: an
    /// open thinking block there defers the grammar until the block is closed. False with `err` on an unusable grammar.
    /// A request whose grammar is null (tool_choice "none") leaves the guard off. With a reply of blocks and a grammar
    /// from the first answer token, the reply's thinking blocks pass (unless the request says "think": false) and the
    /// grammar holds the answer block.
    bool begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err);
    bool on() const { return on_; }

    /// Feeds out[first..rows) in order and returns the first row the grammar does not allow, or -1. The state has then
    /// advanced over every row from `first` before it. Rows before `first` are not generated (a window's prompt
    /// tokens) and are skipped.
    int scan(const int32_t* out, int rows, int first);
    /// After a miss from scan(): draws the row again under the grammar's mask (bias[id] = user_bias[id] where the
    /// grammar allows id, else -inf; `user_bias` may be empty). A draw that is still refused is drawn once more under a
    /// mask built without the cache, then the token is the highest logit (plus user_bias) the grammar accepts. On
    /// drawn and fallback `token` is fed to the grammar; on dead the guard turns itself off and `token` is untouched.
    Redraw redraw(const std::vector<float>& user_bias, const DrawFn& draw, const LogitsFn& logits, int32_t& token);
    /// C-28: Packed 25 KB bitmask redraw — 100% bit-exact to redraw() with 32x smaller H2D transfer.
    Redraw redraw_bits(const std::vector<float>& user_bias, const DrawBitsFn& draw_bits, const LogitsFn& logits, int32_t& token);
    /// C-28: Build the packed allow bitmask for the current state (used by batched miss resolution).
    void pack_allow_bits(const std::vector<float>& user_bias, bool use_cache, std::vector<uint32_t>& bits);
    static bool any_allowed(const std::vector<uint32_t>& bits);
    /// C-28: Attempt to accept a token produced by a batched packed-bitmask resample.
    bool accept_redrawn(int32_t token) { return feed(token); }
    /// C-28: Mark a guard dead when pack_allow_bits returned an empty mask.
    void mark_dead();

    /// Wave 3A: Env-flag gate for deterministic forced-literal span injection (BASALT_PATHB_GRAMMAR_FORCED_SPAN=1, default OFF).
    static bool forced_span_enabled();
    /// Wave 3A: Non-mutating forced-literal span proposal on a lightweight copy of the grammar state.
    /// Emits up to `max_k` consecutive tokens where each step has strictly 1 legal next token (stopping before EOS or
    /// any branching / dead state). Leaves this Guard 100% unmutated.
    int propose_forced_span(int max_k, int32_t* out_ids, const std::vector<float>& user_bias = {}) const;
    /// Wave 3A: Number of uint32_t words needed to hold this vocabulary's packed allow_bits bitset.
    size_t allow_bits_words() const { return pv_.vocab ? ((pv_.vocab->size() + 31u) >> 5) : 0u; }
    /// Wave 3A: Zero-heap-alloc pack of current allow_bits directly into caller buffer `dst[0..n_words)`.
    bool pack_allow_bits_into(uint32_t* dst, size_t n_words, const std::vector<float>& user_bias = {},
                              bool use_cache = true) const;

    int64_t windows() const { return windows_; }
    int64_t fallbacks() const { return fallbacks_; }
    int64_t misses() const { return misses_; }
    double ms() const { return (double) ns_ / 1e6; }

private:
    // a reply of blocks, outside a thinking block: where it is before (and after) the answer
    enum class Phase { answer, between, opened, done };   // in the answer; a block may open; after a header; answered

    // 1: fed, 0: not allowed
    bool feed(int32_t token);
    bool feed_state(GrammarState& st, bool& thinking, bool& blocks, bool& after_header, bool& header_starts_call,
                    Phase& phase, int32_t token) const;
    void pack_bits_state(const GrammarState& st, bool thinking, bool blocks, bool after_header, bool header_starts_call,
                         Phase phase, const std::vector<float>& user_bias, bool use_cache,
                         std::vector<uint32_t>& bits) const;
    void build_first_mask() const;
    bool opens_block(int32_t token) const;
    void mask_bias(const std::vector<float>& user_bias, bool use_cache, std::vector<float>& bias);
    std::string describe() const;
    bool is_end(int32_t token) const;   // a token that ends the reply (not the block end)

    PackVocab pv_;
    GrammarState st_;
    std::vector<uint8_t> mask_;
    bool on_ = false;
    bool thinking_ = false;
    bool blocks_ = false;        // this request's reply is read as blocks
    bool ban_think_ = false;     // a reply of blocks that may not think, outside a grammar of blocks: no thinking block opens
    bool after_header_ = false;  // the last token opened a block
    bool has_grammar_ = false;
    std::vector<std::string> call_names_;   // the tools a reply may call, when known
    mutable std::vector<uint8_t> first_mask_;       // the tokens that start one of their names
    mutable std::vector<uint32_t> bits_scratch_;    // reusable packed allow_bits buffer (avoids per-call heap alloc)
    mutable std::vector<uint32_t> call_bits_scratch_;
    bool must_call_ = false;                // every block that opens is a call
    bool text_only_ = false;     // no grammar and no calls: every block of a reply of blocks is a text block
    bool allow_think_ = true;    // a reply of blocks may think
    bool header_starts_call_ = false;  // a grammar of blocks also allows tool calls opening with block_header
    Phase phase_ = Phase::answer;
    int64_t windows_ = 0, misses_ = 0, fallbacks_ = 0, ns_ = 0;
};

}  // namespace basalt::program::grammar
