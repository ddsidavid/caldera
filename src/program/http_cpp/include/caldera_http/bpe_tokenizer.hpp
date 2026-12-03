#pragma once

#include "caldera_http/hash.hpp"
#include "caldera_http/inkling2_template.hpp"
#include "caldera_http/thread_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace caldera::http {

namespace inkling2_ref {
/// Exact unmodified upstream Inkling-2 pre-tokenizer (oracle for parity tests).
void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends);
}  // namespace inkling2_ref

/// Zero-allocation ASCII-accelerated, 100% bit-exact Inkling-2 pre-tokenizer.
void pretok_inkling2_fast(const char* text, size_t size, std::vector<size_t>& ends);

/// High-throughput, thread-safe BPE tokenizer built on Basalt's exact BPE semantics,
/// enhanced with:
///   1. Zero-alloc ASCII fast pre-tokenizer (`pretok_inkling2_fast`)
///   2. Deterministic 16 KiB exact-boundary prefix-block slicing
///   3. 16-shard Single-Flight Prefix-Block Cache (deduplicates concurrent bursts 64x -> 1x)
///   4. Persistent ThreadPool parallel pretok + merge across all uncached blocks
///   5. Zero-lock thread-local L1 piece memo (linear scaling across 10-64 CPU cores)
class ParallelBpeTokenizer {
public:
    struct Stats {
        uint64_t encode_calls = 0;
        uint64_t block_hits = 0;
        uint64_t block_misses = 0;
        uint64_t block_coalesced = 0;   // Saved by single-flight deduplication during concurrent burst
        uint64_t cached_tokens_reused = 0;
        uint64_t freshly_merged_tokens = 0;
    };

    explicit ParallelBpeTokenizer(ThreadPool* pool = nullptr, size_t block_cache_max_bytes = size_t(256) << 20);
    ~ParallelBpeTokenizer() = default;

    ParallelBpeTokenizer(const ParallelBpeTokenizer&) = delete;
    ParallelBpeTokenizer& operator=(const ParallelBpeTokenizer&) = delete;

    void set_ignore_merges(bool on) { ignore_merges_ = on; }
    void set_sentencepiece(bool on) { spm_ = on; }
    void set_use_fast_pretok(bool on) { use_fast_pretok_ = on; }
    void set_pool(ThreadPool* pool) { pool_ = pool; }

    /// Load Basalt tokenizer tables (`vocab.json`, `merges.txt`, `token_type.json`).
    bool load(std::string_view vocab_json, std::string_view merges_txt, std::string_view types_json, std::string& err);

    /// Convenience: load `vocab.json`, `merges.txt`, `token_type.json` from a directory.
    bool load_dir(const std::string& dir_path, std::string& err);

    /// Lightweight byte tokenizer (0..255 = raw UTF-8 bytes, 256+ = specials) for parity tests without a pack.
    void load_byte_tokenizer(const std::vector<std::string>& specials);

    bool loaded() const noexcept { return !raw_.empty(); }
    size_t vocab_size() const noexcept { return raw_.size(); }
    uint64_t generation() const noexcept { return generation_; }

    /// Tokenize UTF-8 `text` into `out` (100% bit-exact with `basalt::program::Tokenizer::encode`).
    /// Safe to call concurrently from 64+ threads!
    bool encode(std::string_view text, bool parse_special, const std::vector<PlainSpan>& plain,
                std::vector<int32_t>& out, std::string& err) const;

    /// Reference single-threaded encode bypassing block cache & parallel chunking (for bit-exactness verification).
    bool encode_reference(std::string_view text, bool parse_special, const std::vector<PlainSpan>& plain,
                          std::vector<int32_t>& out, std::string& err) const;

    /// Tokenize a RenderedPrompt, taking advantage of pre-tokenized `tools_cache_hit` when available!
    /// If `out_gprompt` is non-null and `prompt.forced_tail_bytes > 0`, sets `*out_gprompt` to the
    /// token count before the appended `forced_opening` tail (matching `PromptText` / `gprompt=`).
    bool encode_rendered(const RenderedPrompt& prompt, std::vector<int32_t>& out, std::string& err,
                         int64_t* out_gprompt = nullptr) const;

    /// Token ID -> raw UTF-8 bytes (or special literal text).
    const std::string& token_bytes(int32_t id) const { return raw_[static_cast<size_t>(id)]; }
    std::string_view token_bytes_safe(int32_t id) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= raw_.size()) return {};
        return raw_[static_cast<size_t>(id)];
    }
    bool is_special(int32_t id) const noexcept {
        return id >= 0 && static_cast<size_t>(id) < special_.size() && special_[static_cast<size_t>(id)] != 0;
    }

    /// Look up token ID of an exact special literal (or -1 if absent).
    int32_t find_special_id(std::string_view literal) const noexcept;

    /// All control tokens (type 3), for literal-tag escaping.
    const std::vector<std::string>& control_tokens() const noexcept { return control_tokens_; }

    /// Decode a full token ID list to UTF-8 string (replacing invalid UTF-8 with U+FFFD).
    std::string decode(const std::vector<int32_t>& ids) const;

    void clear_caches() const;
    Stats stats() const noexcept;

private:
    struct Merge {
        uint64_t key = ~0ull;
        uint32_t rank = 0;
        int32_t result = -1;
    };
    struct Literal {
        std::string text;
        int32_t id = -1;
        bool control = false;
    };
    struct LiteralSet {
        std::vector<Literal> lits;
        std::vector<uint32_t> by_first[256];
        bool first[256] = {};
        int distinct_first = 0;
        int single_first = -1;
    };
    struct HeapItem {
        uint32_t rank;
        uint32_t pos;
        int32_t left;
        int32_t right;
        int32_t result;
    };
    struct MergeScratch {
        std::vector<int32_t> sym;
        std::vector<int32_t> next;
        std::vector<int32_t> prev;
        std::vector<uint8_t> dead;
        std::vector<HeapItem> heap;
    };

    // Single-flight 16-shard prefix-block LRU cache
    struct BlockKey {
        Hash128 hash;
        size_t len = 0;
        bool operator==(const BlockKey&) const = default;
    };
    struct BlockKeyHash {
        size_t operator()(const BlockKey& k) const noexcept {
            return Hash128Hasher{}(k.hash) ^ (k.len * 0x9E3779B97F4A7C15ull);
        }
    };
    struct CachedBlock {
        BlockKey key;
        std::string text;
        std::shared_ptr<const std::vector<int32_t>> ids;
    };
    struct InFlight {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool ok = false;
        std::string err;
        std::string text;
        std::shared_ptr<const std::vector<int32_t>> ids;
    };
    struct CacheShard {
        mutable std::mutex mu;
        std::list<CachedBlock> lru;
        std::unordered_map<BlockKey, decltype(lru)::iterator, BlockKeyHash> map;
        std::unordered_map<BlockKey, std::shared_ptr<InFlight>, BlockKeyHash> inflight;
        size_t bytes = 0;
    };

    static constexpr size_t kNumShards = 16;

    static void build_literals(LiteralSet& set, const std::vector<Literal>& all);
    int32_t find_merge(int32_t left, int32_t right, uint32_t& rank) const noexcept;
    bool merge_piece_with(const uint8_t* p, size_t n, MergeScratch& sc, std::vector<int32_t>& out, std::string& err) const;
    bool encode_block_uncached(std::string_view text, std::vector<int32_t>& out, std::string& err) const;
    bool encode_block_cached(std::string_view text, std::shared_ptr<const std::vector<int32_t>>& out_ids, std::string& err) const;
    bool encode_plain_segment(std::string_view text, std::vector<int32_t>& out, std::string& err) const;
    bool encode_plain_reference(std::string_view text, std::vector<int32_t>& out, std::string& err) const;

    ThreadPool* pool_ = nullptr;
    size_t max_bytes_per_shard_ = (size_t(256) << 20) / kNumShards;
    mutable std::atomic<uint64_t> generation_{0};

    bool ignore_merges_ = true;
    bool spm_ = false;
    bool byte_mode_ = false;
    bool use_fast_pretok_ = true;

    std::vector<std::string> raw_;
    std::vector<uint8_t> special_;
    std::vector<std::string> control_tokens_;
    int32_t byte_id_[256] = {};
    std::vector<Merge> merges_;
    uint64_t merge_mask_ = 0;
    LiteralSet always_, all_;
    std::unordered_map<std::string_view, int32_t> chars_;
    std::unordered_map<std::string_view, int32_t> whole_;

    mutable CacheShard shards_[kNumShards];
    mutable std::atomic<uint64_t> stat_encode_calls_{0};
    mutable std::atomic<uint64_t> stat_block_hits_{0};
    mutable std::atomic<uint64_t> stat_block_misses_{0};
    mutable std::atomic<uint64_t> stat_block_coalesced_{0};
    mutable std::atomic<uint64_t> stat_cached_tokens_{0};
    mutable std::atomic<uint64_t> stat_fresh_tokens_{0};
};

}  // namespace caldera::http
