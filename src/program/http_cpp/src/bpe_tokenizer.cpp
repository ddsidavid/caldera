#include "caldera_http/bpe_tokenizer.hpp"

#include "caldera_http/detokenizer.hpp"
#include "caldera_http/json_scan.hpp"
#include "unicode_flags.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define CALDERA_BPE_NEON 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define CALDERA_BPE_SSE2 1
#endif

namespace caldera::http {

namespace {

constexpr size_t kScanMaxSymbols = 48;
constexpr size_t kMemoMaxPiece = 64;
constexpr size_t kBlockTargetBytes = 16384;     // 16 KiB deterministic prefix-cache blocks (~4K tokens)
constexpr size_t kBlockSnapSearch = 4096;       // Max search window for a mathematically-exact split boundary
constexpr size_t kMinCacheableBytes = 128;      // Cache whole segments >= 128 B
constexpr size_t kMaxSingleBlockBytes = 4 << 20;

std::atomic<uint64_t> g_tokenizer_gen{1};

// GPT-2 byte alphabet inverse (identical to basalt/src/program/tokenizer/bpe.cpp)
struct ByteAlphabet {
    int16_t from_cp[324];
    ByteAlphabet() {
        for (auto& v : from_cp) v = -1;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            from_cp[plain ? static_cast<uint32_t>(b) : next++] = static_cast<int16_t>(b);
        }
    }
};

bool unspell(std::string_view key, std::string& out) {
    static const ByteAlphabet alpha;
    out.clear();
    bool pure = true;
    for (size_t i = 0; i < key.size();) {
        const uint32_t cp = basalt::program::json::next_cp(key, i);
        if (cp < 324 && alpha.from_cp[cp] >= 0) {
            out += static_cast<char>(alpha.from_cp[cp]);
        } else {
            pure = false;
            basalt::program::json::put_utf8(out, cp);
        }
    }
    return pure;
}

inline uint64_t pair_key(int32_t left, int32_t right) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) | static_cast<uint32_t>(right);
}

inline size_t pair_slot(uint64_t key, uint64_t mask) noexcept {
    return static_cast<size_t>(((key * 0x9E3779B97F4A7C15ull) >> 24) & mask);
}

// Fast SIMD check whether all bytes are < 0x80 (pure ASCII)
inline bool is_all_ascii(const char* data, size_t size) noexcept {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    size_t i = 0;
#if defined(CALDERA_BPE_NEON)
    uint8x16_t acc = vdupq_n_u8(0);
    for (; i + 16 <= size; i += 16) {
        acc = vorrq_u8(acc, vld1q_u8(p + i));
    }
    uint8x16_t hi = vandq_u8(acc, vdupq_n_u8(0x80));
    if (vmaxvq_u8(hi) != 0) return false;
#elif defined(CALDERA_BPE_SSE2)
    __m128i acc = _mm_setzero_si128();
    for (; i + 16 <= size; i += 16) {
        acc = _mm_or_si128(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i)));
    }
    if (_mm_movemask_epi8(acc) != 0) return false;
#else
    uint64_t acc = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        acc |= w;
    }
    if (acc & 0x8080808080808080ull) return false;
#endif
    for (; i < size; ++i) {
        if (p[i] >= 0x80u) return false;
    }
    return true;
}

// Precomputed 128-entry ASCII lookup table initialized directly from Basalt's cpt_flag_table()
// so pretok_inkling2_fast matches pretok_inkling2_ref 100.000% on every ASCII byte 0..127!
struct AsciiPreTokLut {
    enum Flag : uint8_t {
        kUpper = 1 << 0,
        kLower = 1 << 1,
        kLetter = 1 << 2,
        kNumber = 1 << 3,
        kSpace = 1 << 4,
        kNewline = 1 << 5,
        kLead = 1 << 6,   // !newline && !letter && !number
        kOther = 1 << 7,  // !space && !letter && !number
    };
    uint8_t fl[128] = {};
    AsciiPreTokLut() {
        const uint16_t* tbl = basalt::program::tokenizer::cpt_flag_table();
        for (int c = 0; c < 128; ++c) {
            const uint16_t f = tbl[c];
            const bool letter = (f & basalt::program::tokenizer::kLetter) != 0;
            const bool number = (f & basalt::program::tokenizer::kNumber) != 0;
            const bool space = (f & basalt::program::tokenizer::kWhitespace) != 0;
            const bool nl = (c == '\r' || c == '\n');
            uint8_t v = 0;
            if (letter) {
                v |= kLetter;
                if (c >= 'A' && c <= 'Z') v |= kUpper;
                else if (c >= 'a' && c <= 'z') v |= kLower;
                else v |= (kUpper | kLower);
            }
            if (number) v |= kNumber;
            if (space) v |= kSpace;
            if (nl) v |= kNewline;
            if (!nl && !letter && !number) v |= kLead;
            if (!space && !letter && !number) v |= kOther;
            fl[c] = v;
        }
    }
};

inline const AsciiPreTokLut& ascii_lut() noexcept {
    static const AsciiPreTokLut lut;
    return lut;
}

inline size_t ascii_contraction(const uint8_t* s, size_t n, size_t i) noexcept {
    if (i + 1 >= n || s[i] != '\'') return 0;
    const uint8_t a = s[i + 1] | 0x20u;
    const uint8_t b = (i + 2 < n) ? (s[i + 2] | 0x20u) : 0u;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' || a == 'v') && b == 'e') return 3;
    if (a == 'l' && b == 'l') return 3;
    return 0;
}

inline size_t ascii_match(const uint8_t* s, size_t n, size_t i, const uint8_t* fl) noexcept {
    // Alt 1: [lead]?[upper]*[lower]+[contraction]?
    // Alt 2: [lead]?[upper]+[lower]*[contraction]?
    // Check lead=1 then lead=0 for Alt 1, then lead=1 then lead=0 for Alt 2.
    const bool can_lead = ((fl[s[i]] & AsciiPreTokLut::kLead) != 0) && (i + 1 < n);

    // Alt 1 (in ASCII, upper and lower are disjoint! So [upper]*[lower]+ is strictly upper run then >=1 lower!)
    if (can_lead) {
        size_t j = i + 1;
        while (j < n && (fl[s[j]] & AsciiPreTokLut::kUpper)) ++j;
        if (j < n && (fl[s[j]] & AsciiPreTokLut::kLower)) {
            while (j < n && (fl[s[j]] & AsciiPreTokLut::kLower)) ++j;
            return (j - i) + ascii_contraction(s, n, j);
        }
    }
    {
        size_t j = i;
        while (j < n && (fl[s[j]] & AsciiPreTokLut::kUpper)) ++j;
        if (j < n && (fl[s[j]] & AsciiPreTokLut::kLower)) {
            while (j < n && (fl[s[j]] & AsciiPreTokLut::kLower)) ++j;
            return (j - i) + ascii_contraction(s, n, j);
        }
    }
    // Alt 2: [lead]?[upper]+[lower]*
    if (can_lead) {
        size_t j = i + 1;
        if (fl[s[j]] & AsciiPreTokLut::kUpper) {
            while (j < n && (fl[s[j]] & AsciiPreTokLut::kUpper)) ++j;
            while (j < n && (fl[s[j]] & AsciiPreTokLut::kLower)) ++j;
            return (j - i) + ascii_contraction(s, n, j);
        }
    }
    if (fl[s[i]] & AsciiPreTokLut::kUpper) {
        size_t j = i + 1;
        while (j < n && (fl[s[j]] & AsciiPreTokLut::kUpper)) ++j;
        while (j < n && (fl[s[j]] & AsciiPreTokLut::kLower)) ++j;
        return (j - i) + ascii_contraction(s, n, j);
    }
    // Alt 3: \p{N}{1,3}
    if (fl[s[i]] & AsciiPreTokLut::kNumber) {
        size_t m = 1;
        while (m < 3 && i + m < n && (fl[s[i + m]] & AsciiPreTokLut::kNumber)) ++m;
        return m;
    }
    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        const size_t lead_sp = (s[i] == ' ' && i + 1 < n && (fl[s[i + 1]] & AsciiPreTokLut::kOther)) ? 1 : 0;
        if (fl[s[i + lead_sp]] & AsciiPreTokLut::kOther) {
            size_t m = lead_sp + 1;
            while (i + m < n && (fl[s[i + m]] & AsciiPreTokLut::kOther)) ++m;
            while (i + m < n && ((fl[s[i + m]] & AsciiPreTokLut::kNewline) || s[i + m] == '/')) ++m;
            return m;
        }
    }
    // Alt 5/6/7: whitespace
    if (fl[s[i]] & AsciiPreTokLut::kSpace) {
        size_t run = 0, last_nl = 0;
        while (i + run < n && (fl[s[i + run]] & AsciiPreTokLut::kSpace)) {
            ++run;
            if (fl[s[i + run - 1]] & AsciiPreTokLut::kNewline) last_nl = run;
        }
        if (last_nl) return last_nl;
        if (i + run == n) return run;
        if (run > 1) return run - 1;
        return 1;
    }
    return 1;
}

/// Mathematically-proven exact `pretok_inkling2` piece boundary check at byte offset `p` (0 < p < n).
///   Rule A: text[p-1] == '\n' and 0x21 <= text[p] <= 0x7E and text[p] != '/'
///   Rule B: 'a' <= text[p-1] <= 'z' and text[p] < 0x80 and not ASCII alpha and text[p] != '\''
inline bool is_exact_pretok_boundary(const char* text, size_t n, size_t p) noexcept {
    if (p == 0 || p >= n) return false;
    const uint8_t prev = static_cast<uint8_t>(text[p - 1]);
    const uint8_t cur = static_cast<uint8_t>(text[p]);
    if (prev == '\n' && cur >= 0x21u && cur <= 0x7Eu && cur != '/') {
        return true;
    }
    if (prev >= 'a' && prev <= 'z' && cur < 0x80u) {
        const bool cur_alpha = (cur >= 'a' && cur <= 'z') || (cur >= 'A' && cur <= 'Z');
        if (!cur_alpha && cur != '\'') return true;
    }
    return false;
}

/// Find a mathematically-exact split boundary starting at `target` (scanning forward up to `max_scan` bytes).
/// Returns 0 if no guaranteed boundary is found in range.
size_t find_safe_split(std::string_view text, size_t target, size_t max_scan) noexcept {
    const size_t n = text.size();
    const size_t lim = std::min(n - 1, target + max_scan);
    // Prefer Rule A (newline boundary) first for ultra-clean line alignment across shared prefixes.
    const size_t nl_lim = std::min(lim, target + 1024);
    for (size_t p = target; p <= nl_lim; ++p) {
        const uint8_t prev = static_cast<uint8_t>(text[p - 1]);
        const uint8_t cur = static_cast<uint8_t>(text[p]);
        if (prev == '\n' && cur >= 0x21u && cur <= 0x7Eu && cur != '/') return p;
    }
    for (size_t p = target; p <= lim; ++p) {
        if (is_exact_pretok_boundary(text.data(), n, p)) return p;
    }
    return 0;
}

// Zero-lock thread-local L1 direct-mapped BPE piece memo (16,384 slots per worker thread!).
// Zero mutexes, zero atomics on hit -> linear scaling across all CPU cores!
struct LocalPieceCache {
    static constexpr size_t kSlots = 16384;
    struct Slot {
        uint64_t hash = 0;
        uint8_t key_len = 0;
        uint8_t ids_len = 0;
        char key[kMemoMaxPiece];
        int32_t ids[16];  // pieces <= 64 bytes almost always merge to <= 16 tokens
    };
    uint64_t gen = 0;
    std::vector<Slot> slots;

    void ensure(uint64_t g) {
        if (gen != g || slots.empty()) {
            gen = g;
            slots.assign(kSlots, Slot{});
        }
    }

    bool lookup(uint64_t h, const char* p, size_t n, std::vector<int32_t>& out) const noexcept {
        if (n == 0 || n > kMemoMaxPiece) return false;
        const Slot& s = slots[h & (kSlots - 1)];
        if (s.key_len == n && s.hash == h && std::memcmp(s.key, p, n) == 0) {
            out.insert(out.end(), s.ids, s.ids + s.ids_len);
            return true;
        }
        return false;
    }

    void insert(uint64_t h, const char* p, size_t n, const int32_t* ids, size_t n_ids) noexcept {
        if (n == 0 || n > kMemoMaxPiece || n_ids == 0 || n_ids > 16) return;
        Slot& s = slots[h & (kSlots - 1)];
        s.hash = h;
        s.key_len = static_cast<uint8_t>(n);
        s.ids_len = static_cast<uint8_t>(n_ids);
        std::memcpy(s.key, p, n);
        std::memcpy(s.ids, ids, n_ids * sizeof(int32_t));
    }
};

LocalPieceCache& tls_piece_cache(uint64_t gen) {
    thread_local LocalPieceCache cache;
    cache.ensure(gen);
    return cache;
}

bool read_file_str(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const auto sz = f.tellg();
    if (sz < 0) { err = "cannot stat " + path; return false; }
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0) f.read(out.data(), sz);
    return true;
}

}  // namespace

void pretok_inkling2_fast(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size == 0) return;
    if (!is_all_ascii(text, size)) {
        inkling2_ref::pretok_inkling2(text, size, ends);
        return;
    }
    ends.reserve(size / 3 + 16);
    const auto* s = reinterpret_cast<const uint8_t*>(text);
    const uint8_t* fl = ascii_lut().fl;
    size_t i = 0;
    while (i < size) {
        const size_t m = ascii_match(s, size, i, fl);
        i += m;
        ends.push_back(i);
    }
}

// ---- ParallelBpeTokenizer ----

ParallelBpeTokenizer::ParallelBpeTokenizer(ThreadPool* pool, size_t block_cache_max_bytes)
    : pool_(pool), max_bytes_per_shard_(std::max<size_t>(1 << 20, block_cache_max_bytes / kNumShards)) {
    std::fill(byte_id_, byte_id_ + 256, -1);
}

void ParallelBpeTokenizer::build_literals(LiteralSet& set, const std::vector<Literal>& all) {
    set = LiteralSet();
    set.lits = all;
    std::stable_sort(set.lits.begin(), set.lits.end(),
                     [](const Literal& a, const Literal& b) { return a.text.size() > b.text.size(); });
    for (uint32_t i = 0; i < set.lits.size(); ++i) {
        if (set.lits[i].text.empty()) continue;
        const uint8_t f = static_cast<uint8_t>(set.lits[i].text[0]);
        if (!set.first[f]) {
            set.first[f] = true;
            ++set.distinct_first;
            set.single_first = f;
        }
        set.by_first[f].push_back(i);
    }
    if (set.distinct_first != 1) set.single_first = -1;
}

bool ParallelBpeTokenizer::load(std::string_view vocab_json, std::string_view merges_txt,
                                std::string_view types_json, std::string& err) {
    raw_.clear();
    special_.clear();
    control_tokens_.clear();
    whole_.clear();
    chars_.clear();
    merges_.clear();
    byte_mode_ = false;
    clear_caches();
    generation_.store(g_tokenizer_gen.fetch_add(1, std::memory_order_relaxed), std::memory_order_release);
    std::fill(byte_id_, byte_id_ + 256, -1);
    (void)basalt::program::tokenizer::cpt_flag_table();
    (void)ascii_lut();

    std::vector<int8_t> types;
    {
        basalt::program::json::Scan sc{types_json};
        if (!sc.eat('[')) { err = "token_type.json: not an array"; return false; }
        if (!sc.eat(']')) {
            do {
                int64_t t = 0;
                if (!sc.integer(t)) { err = "token_type.json: bad entry"; return false; }
                types.push_back(static_cast<int8_t>(t));
            } while (sc.eat(','));
        }
    }

    std::vector<std::pair<std::string, int64_t>> entries;
    int64_t max_id = -1;
    {
        basalt::program::json::Scan sc{vocab_json};
        if (!sc.eat('{')) { err = "vocab.json: not an object"; return false; }
        std::string key;
        if (!sc.eat('}')) {
            do {
                int64_t id = 0;
                if (!sc.str(key) || !sc.eat(':') || !sc.integer(id)) { err = "vocab.json: bad entry"; return false; }
                entries.emplace_back(key, id);
                max_id = std::max(max_id, id);
            } while (sc.eat(','));
            if (!sc.eat('}')) { err = "vocab.json: unterminated"; return false; }
        }
    }
    if (max_id < 0) { err = "vocab.json: empty"; return false; }

    raw_.assign(static_cast<size_t>(max_id) + 1, std::string());
    special_.assign(static_cast<size_t>(max_id) + 1, 0);
    std::vector<uint8_t> have(static_cast<size_t>(max_id) + 1, 0);
    std::unordered_map<std::string_view, int32_t> by_bytes;
    by_bytes.reserve(entries.size() * 2);
    std::vector<Literal> literals_all;
    std::string bytes;

    for (auto& [key, id] : entries) {
        const bool pure = unspell(key, bytes);
        const int ty = static_cast<size_t>(id) < types.size() ? types[static_cast<size_t>(id)] : -1;
        if (ty == 3 || ty == 4) {
            bytes = key;
            literals_all.push_back({key, static_cast<int32_t>(id), ty == 3});
            special_[static_cast<size_t>(id)] = 1;
            if (ty == 3) control_tokens_.push_back(key);
        }
        raw_[static_cast<size_t>(id)] = bytes;
        have[static_cast<size_t>(id)] = pure ? 2 : 1;
    }

    auto type_of = [&](size_t id) { return id < types.size() ? static_cast<int>(types[id]) : -1; };
    for (size_t id = 0; id < raw_.size(); ++id) {
        if (!have[id]) continue;
        if (spm_ && type_of(id) == 6) {
            const std::string& t = raw_[id];
            auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
            if (t.size() != 6 || t.compare(0, 3, "<0x") != 0 || t[5] != '>' || hex(t[3]) < 0 || hex(t[4]) < 0) {
                err = "token_type.json: a byte-fallback token that is not <0xNN>";
                return false;
            }
            raw_[id] = std::string(1, static_cast<char>(hex(t[3]) * 16 + hex(t[4])));
            byte_id_[static_cast<uint8_t>(raw_[id][0])] = static_cast<int32_t>(id);
            continue;
        }
        auto [it, fresh] = by_bytes.try_emplace(std::string_view(raw_[id]), static_cast<int32_t>(id));
        if (!fresh && have[id] == 2 && have[static_cast<size_t>(it->second)] != 2) {
            it->second = static_cast<int32_t>(id);
        }
    }

    if (spm_) {
        for (int b = 0; b < 256; ++b) {
            if (byte_id_[b] < 0) { err = "sentencepiece vocabulary missing byte fallback"; return false; }
        }
        for (const auto& [bytes_of, id] : by_bytes) {
            const int ty = type_of(static_cast<size_t>(id));
            size_t i = 0;
            if (ty == 3 || ty == 4 || bytes_of.empty()) continue;
            (void)basalt::program::json::next_cp(bytes_of, i);
            if (i == bytes_of.size()) chars_.emplace(bytes_of, id);
        }
    } else {
        for (int b = 0; b < 256; ++b) {
            const char c = static_cast<char>(b);
            auto it = by_bytes.find(std::string_view(&c, 1));
            if (it != by_bytes.end()) byte_id_[b] = it->second;
        }
    }

    if (ignore_merges_) {
        whole_.reserve(by_bytes.size() * 2);
        for (const auto& [bytes_of, id] : by_bytes) {
            const int ty = static_cast<size_t>(id) < types.size() ? types[static_cast<size_t>(id)] : -1;
            if (have[static_cast<size_t>(id)] == 2 && ty != 3 && ty != 4) {
                whole_.emplace(bytes_of, id);
            }
        }
    }

    size_t n_merges = 0;
    for (char c : merges_txt) n_merges += (c == '\n');
    n_merges += merges_txt.empty() ? 0 : 1;
    size_t cap = 1024;
    while (cap < n_merges * 2) cap <<= 1;
    merges_.assign(cap, Merge());
    merge_mask_ = cap - 1;

    std::string l, r;
    uint32_t rank = 0;
    for (size_t pos = 0; pos < merges_txt.size(); ++rank) {
        size_t nl = merges_txt.find('\n', pos);
        if (nl == std::string_view::npos) nl = merges_txt.size();
        std::string_view line = merges_txt.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string_view::npos || line.find(' ', sp + 1) != std::string_view::npos) {
            err = "merges.txt: line " + std::to_string(rank) + " is not a pair";
            return false;
        }
        unspell(line.substr(0, sp), l);
        unspell(line.substr(sp + 1), r);
        auto li = by_bytes.find(l), ri = by_bytes.find(r);
        if (li == by_bytes.end() || ri == by_bytes.end()) {
            err = "merges.txt: merge " + std::to_string(rank) + " names a token outside vocabulary";
            return false;
        }
        l += r;
        auto mi = by_bytes.find(l);
        if (mi == by_bytes.end()) {
            err = "merges.txt: merge " + std::to_string(rank) + " makes a token outside vocabulary";
            return false;
        }
        const uint64_t key = pair_key(li->second, ri->second);
        size_t s = pair_slot(key, merge_mask_);
        while (merges_[s].key != ~0ull && merges_[s].key != key) s = (s + 1) & merge_mask_;
        merges_[s] = {key, rank, mi->second};
    }

    std::vector<Literal> four, three_four;
    for (auto& lit : literals_all) {
        three_four.push_back(lit);
        if (!lit.control) four.push_back(lit);
    }
    build_literals(always_, four);
    build_literals(all_, three_four);
    return true;
}

bool ParallelBpeTokenizer::load_dir(const std::string& dir_path, std::string& err) {
    std::string vj, mj, tj;
    if (!read_file_str(dir_path + "/vocab.json", vj, err)) return false;
    if (!read_file_str(dir_path + "/merges.txt", mj, err)) return false;
    if (!read_file_str(dir_path + "/token_type.json", tj, err)) return false;
    return load(vj, mj, tj, err);
}

void ParallelBpeTokenizer::load_byte_tokenizer(const std::vector<std::string>& specials) {
    raw_.clear();
    special_.clear();
    control_tokens_.clear();
    whole_.clear();
    chars_.clear();
    merges_.clear();
    clear_caches();
    generation_.store(g_tokenizer_gen.fetch_add(1, std::memory_order_relaxed), std::memory_order_release);
    byte_mode_ = true;

    raw_.resize(256 + specials.size());
    special_.assign(256 + specials.size(), 0);
    for (int b = 0; b < 256; ++b) {
        raw_[static_cast<size_t>(b)] = std::string(1, static_cast<char>(b));
        byte_id_[b] = b;
    }
    std::vector<Literal> lits;
    for (size_t i = 0; i < specials.size(); ++i) {
        const int32_t id = static_cast<int32_t>(256 + i);
        raw_[static_cast<size_t>(id)] = specials[i];
        special_[static_cast<size_t>(id)] = 1;
        control_tokens_.push_back(specials[i]);
        lits.push_back({specials[i], id, true});
    }
    build_literals(always_, {});
    build_literals(all_, lits);
}

int32_t ParallelBpeTokenizer::find_special_id(std::string_view literal) const noexcept {
    for (const auto& lit : all_.lits) {
        if (lit.text == literal) return lit.id;
    }
    return -1;
}

int32_t ParallelBpeTokenizer::find_merge(int32_t left, int32_t right, uint32_t& rank) const noexcept {
    const uint64_t key = pair_key(left, right);
    size_t s = pair_slot(key, merge_mask_);
    for (;;) {
        const Merge& m = merges_[s];
        if (m.key == key) {
            rank = m.rank;
            return m.result;
        }
        if (m.key == ~0ull) return -1;
        s = (s + 1) & merge_mask_;
    }
}

bool ParallelBpeTokenizer::merge_piece_with(const uint8_t* p, size_t n, MergeScratch& sc,
                                            std::vector<int32_t>& out, std::string& err) const {
    if (!whole_.empty()) {
        const auto it = whole_.find(std::string_view(reinterpret_cast<const char*>(p), n));
        if (it != whole_.end()) {
            out.push_back(it->second);
            return true;
        }
    }
    if (spm_) {
        sc.sym.clear();
        for (size_t i = 0; i < n;) {
            const uint8_t b = p[i];
            size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
            if (i + len > n) len = 1;
            std::string_view ch(reinterpret_cast<const char*>(p + i), len);
            if (ch == "\xE2\x96\x81") ch = " ";
            const auto it = chars_.find(ch);
            if (it != chars_.end()) sc.sym.push_back(it->second);
            else {
                for (size_t j = 0; j < len; ++j) sc.sym.push_back(byte_id_[p[i + j]]);
            }
            i += len;
        }
        n = sc.sym.size();
    } else {
        if (n == 1) {
            const int32_t id = byte_id_[p[0]];
            if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
            out.push_back(id);
            return true;
        }
        if (n <= kScanMaxSymbols) {
            int32_t sym[kScanMaxSymbols];
            uint32_t rank[kScanMaxSymbols];
            int32_t merged[kScanMaxSymbols];
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = byte_id_[p[i]];
                if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
                sym[i] = id;
            }
            size_t count = n;
            constexpr uint32_t kNone = 0xFFFFFFFFu;
            for (size_t i = 0; i + 1 < count; ++i) {
                uint32_t r = 0;
                merged[i] = find_merge(sym[i], sym[i + 1], r);
                rank[i] = merged[i] >= 0 ? r : kNone;
            }
            for (;;) {
                size_t best = 0;
                uint32_t best_rank = kNone;
                for (size_t i = 0; i + 1 < count; ++i) {
                    if (rank[i] < best_rank) { best_rank = rank[i]; best = i; }
                }
                if (best_rank == kNone) break;
                sym[best] = merged[best];
                if (best + 2 < count) std::memmove(sym + best + 1, sym + best + 2, (count - best - 2) * sizeof(int32_t));
                std::memmove(rank + best, rank + best + 1, (count - best - 1) * sizeof(uint32_t));
                std::memmove(merged + best, merged + best + 1, (count - best - 1) * sizeof(int32_t));
                --count;
                uint32_t r = 0;
                if (best + 1 < count) {
                    merged[best] = find_merge(sym[best], sym[best + 1], r);
                    rank[best] = merged[best] >= 0 ? r : kNone;
                } else {
                    rank[best] = kNone;
                }
                if (best > 0) {
                    merged[best - 1] = find_merge(sym[best - 1], sym[best], r);
                    rank[best - 1] = merged[best - 1] >= 0 ? r : kNone;
                }
            }
            out.insert(out.end(), sym, sym + count);
            return true;
        }
        sc.sym.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = byte_id_[p[i]];
            if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
            sc.sym[i] = id;
        }
    }

    auto greater = [](const HeapItem& a, const HeapItem& b) {
        return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos;
    };
    sc.next.resize(n);
    sc.prev.resize(n);
    sc.dead.assign(n, 0);
    sc.heap.clear();
    if (sc.heap.capacity() < n * 2) sc.heap.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        sc.next[i] = (static_cast<int32_t>(i) + 1 < static_cast<int32_t>(n)) ? static_cast<int32_t>(i) + 1 : -1;
        sc.prev[i] = static_cast<int32_t>(i) - 1;
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        uint32_t r = 0;
        const int32_t res = find_merge(sc.sym[i], sc.sym[i + 1], r);
        if (res >= 0) sc.heap.push_back({r, static_cast<uint32_t>(i), sc.sym[i], sc.sym[i + 1], res});
    }
    std::make_heap(sc.heap.begin(), sc.heap.end(), greater);
    while (!sc.heap.empty()) {
        std::pop_heap(sc.heap.begin(), sc.heap.end(), greater);
        const HeapItem it = sc.heap.back();
        sc.heap.pop_back();
        const int32_t i = static_cast<int32_t>(it.pos);
        const int32_t j = sc.next[static_cast<size_t>(i)];
        if (sc.dead[static_cast<size_t>(i)] || sc.sym[static_cast<size_t>(i)] != it.left ||
            j < 0 || sc.sym[static_cast<size_t>(j)] != it.right) {
            continue;
        }
        sc.sym[static_cast<size_t>(i)] = it.result;
        sc.dead[static_cast<size_t>(j)] = 1;
        const int32_t k = sc.next[static_cast<size_t>(j)];
        sc.next[static_cast<size_t>(i)] = k;
        uint32_t r = 0;
        if (k >= 0) {
            sc.prev[static_cast<size_t>(k)] = i;
            const int32_t res = find_merge(sc.sym[static_cast<size_t>(i)], sc.sym[static_cast<size_t>(k)], r);
            if (res >= 0) {
                sc.heap.push_back({r, static_cast<uint32_t>(i), sc.sym[static_cast<size_t>(i)], sc.sym[static_cast<size_t>(k)], res});
                std::push_heap(sc.heap.begin(), sc.heap.end(), greater);
            }
        }
        const int32_t pv = sc.prev[static_cast<size_t>(i)];
        if (pv >= 0) {
            const int32_t res = find_merge(sc.sym[static_cast<size_t>(pv)], sc.sym[static_cast<size_t>(i)], r);
            if (res >= 0) {
                sc.heap.push_back({r, static_cast<uint32_t>(pv), sc.sym[static_cast<size_t>(pv)], sc.sym[static_cast<size_t>(i)], res});
                std::push_heap(sc.heap.begin(), sc.heap.end(), greater);
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!sc.dead[i]) out.push_back(sc.sym[i]);
    }
    return true;
}

bool ParallelBpeTokenizer::encode_block_uncached(std::string_view text, std::vector<int32_t>& out, std::string& err) const {
    if (byte_mode_) {
        out.reserve(out.size() + text.size());
        for (char c : text) out.push_back(static_cast<int32_t>(static_cast<uint8_t>(c)));
        return true;
    }
    std::vector<size_t> ends;
    if (use_fast_pretok_) pretok_inkling2_fast(text.data(), text.size(), ends);
    else inkling2_ref::pretok_inkling2(text.data(), text.size(), ends);

    out.reserve(out.size() + ends.size() + 16);
    auto& l1 = tls_piece_cache(generation_.load(std::memory_order_acquire));
    MergeScratch sc;
    size_t begin = 0;
    for (const size_t end : ends) {
        const char* p = text.data() + begin;
        const size_t n = end - begin;
        begin = end;
        if (n <= kMemoMaxPiece) {
            const uint64_t h = fast_hash64(p, n);
            if (l1.lookup(h, p, n, out)) continue;
            const size_t before = out.size();
            if (!merge_piece_with(reinterpret_cast<const uint8_t*>(p), n, sc, out, err)) return false;
            l1.insert(h, p, n, out.data() + before, out.size() - before);
        } else {
            if (!merge_piece_with(reinterpret_cast<const uint8_t*>(p), n, sc, out, err)) return false;
        }
    }
    return true;
}

bool ParallelBpeTokenizer::encode_block_cached(std::string_view text,
                                               std::shared_ptr<const std::vector<int32_t>>& out_ids,
                                               std::string& err) const {
    const BlockKey key{fast_hash128(text), text.size()};
    CacheShard& shard = shards_[key.hash.lo & (kNumShards - 1)];

    std::shared_ptr<InFlight> flight;
    bool leader = false;

    {
        std::lock_guard<std::mutex> lk(shard.mu);
        if (auto it = shard.map.find(key); it != shard.map.end() && it->second->text == text) {
            shard.lru.splice(shard.lru.begin(), shard.lru, it->second);
            out_ids = it->second->ids;
            stat_block_hits_.fetch_add(1, std::memory_order_relaxed);
            stat_cached_tokens_.fetch_add(out_ids->size(), std::memory_order_relaxed);
            return true;
        }
        // Single-flight deduplication: if another thread is tokenizing this EXACT block right now, wait for it!
        if (auto fit = shard.inflight.find(key); fit != shard.inflight.end() && fit->second->text == text) {
            flight = fit->second;
            leader = false;
        } else {
            flight = std::make_shared<InFlight>();
            flight->text.assign(text);
            shard.inflight[key] = flight;
            leader = true;
        }
    }

    if (!leader) {
        std::unique_lock<std::mutex> flk(flight->mu);
        flight->cv.wait(flk, [&] { return flight->done; });
        if (!flight->ok) {
            err = flight->err;
            return false;
        }
        out_ids = flight->ids;
        stat_block_coalesced_.fetch_add(1, std::memory_order_relaxed);
        stat_cached_tokens_.fetch_add(out_ids->size(), std::memory_order_relaxed);
        return true;
    }

    // Leader: compute BPE outside shard lock!
    // RAII guard ensures followers NEVER deadlock even if an allocation or internal call throws.
    const uint64_t gen0 = generation_.load(std::memory_order_acquire);
    bool leader_finished = false;
    struct LeaderAbortGuard {
        CacheShard& shard;
        BlockKey key;
        std::shared_ptr<InFlight>& flight;
        bool& finished;
        ~LeaderAbortGuard() {
            if (finished) return;
            {
                std::lock_guard<std::mutex> lk(shard.mu);
                shard.inflight.erase(key);
            }
            {
                std::lock_guard<std::mutex> flk(flight->mu);
                flight->ok = false;
                flight->err = "BPE leader aborted";
                flight->done = true;
            }
            flight->cv.notify_all();
        }
    } abort_guard{shard, key, flight, leader_finished};

    auto vec = std::make_shared<std::vector<int32_t>>();
    std::string local_err;
    const bool ok = encode_block_uncached(text, *vec, local_err);
    stat_block_misses_.fetch_add(1, std::memory_order_relaxed);
    if (ok) stat_fresh_tokens_.fetch_add(vec->size(), std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(shard.mu);
        shard.inflight.erase(key);
        // Only insert into LRU if tokenizer vocabulary/cache generation has not changed mid-flight.
        if (ok && generation_.load(std::memory_order_acquire) == gen0) {
            const size_t entry_bytes = text.size() + vec->size() * sizeof(int32_t);
            while (!shard.lru.empty() && shard.bytes + entry_bytes > max_bytes_per_shard_) {
                const auto& back = shard.lru.back();
                shard.bytes -= back.text.size() + back.ids->size() * sizeof(int32_t);
                shard.map.erase(back.key);
                shard.lru.pop_back();
            }
            if (shard.bytes + entry_bytes <= max_bytes_per_shard_) {
                if (auto old = shard.map.find(key); old != shard.map.end()) {
                    shard.bytes -= old->second->text.size() + old->second->ids->size() * sizeof(int32_t);
                    shard.lru.erase(old->second);
                    shard.map.erase(old);
                }
                shard.lru.push_front({key, std::string(text), vec});
                shard.map[key] = shard.lru.begin();
                shard.bytes += entry_bytes;
            }
        }
    }

    {
        std::lock_guard<std::mutex> flk(flight->mu);
        flight->ok = ok;
        flight->err = local_err;
        flight->ids = vec;
        flight->done = true;
    }
    leader_finished = true;
    flight->cv.notify_all();

    if (!ok) {
        err = std::move(local_err);
        return false;
    }
    out_ids = std::move(vec);
    return true;
}

bool ParallelBpeTokenizer::encode_plain_segment(std::string_view text, std::vector<int32_t>& out, std::string& err) const {
    if (text.empty()) return true;
    if (byte_mode_) {
        out.reserve(out.size() + text.size());
        for (char c : text) out.push_back(static_cast<int32_t>(static_cast<uint8_t>(c)));
        return true;
    }
    if (text.size() < kMinCacheableBytes) {
        return encode_block_uncached(text, out, err);
    }

    // Deterministically slice large segments (> kBlockTargetBytes) into ~16 KiB exact-boundary blocks.
    // Shared prefixes of any length align on the EXACT SAME boundaries and hit the sharded Block Cache!
    std::vector<std::string_view> blocks;
    if (text.size() > kBlockTargetBytes + 2048) {
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t rem = text.size() - pos;
            if (rem <= kBlockTargetBytes + 2048) {
                blocks.push_back(text.substr(pos));
                break;
            }
            const size_t cut = find_safe_split(text, pos + kBlockTargetBytes, kBlockSnapSearch);
            if (cut == 0 || cut <= pos || cut >= text.size()) {
                // Rare: huge run with no safe ASCII boundary (e.g., pure digits/CJK) -> keep whole tail.
                blocks.push_back(text.substr(pos));
                break;
            }
            blocks.push_back(text.substr(pos, cut - pos));
            pos = cut;
        }
    } else {
        blocks.push_back(text);
    }

    if (blocks.size() == 1) {
        if (blocks[0].size() <= kMaxSingleBlockBytes) {
            std::shared_ptr<const std::vector<int32_t>> ids;
            if (!encode_block_cached(blocks[0], ids, err)) return false;
            out.insert(out.end(), ids->begin(), ids->end());
            return true;
        }
        return encode_block_uncached(blocks[0], out, err);
    }

    // Multiple blocks: fan out across the persistent ThreadPool!
    // Cached prefix blocks return in nanoseconds; uncached tail blocks tokenize concurrently across all cores!
    const size_t nb = blocks.size();
    std::vector<std::shared_ptr<const std::vector<int32_t>>> results(nb);
    std::vector<std::string> errs(nb);
    std::vector<uint8_t> oks(nb, 1);

    auto run_block = [&](size_t idx) {
        if (blocks[idx].size() <= kMaxSingleBlockBytes) {
            if (!encode_block_cached(blocks[idx], results[idx], errs[idx])) {
                oks[idx] = 0;
            }
        } else {
            auto v = std::make_shared<std::vector<int32_t>>();
            if (!encode_block_uncached(blocks[idx], *v, errs[idx])) {
                oks[idx] = 0;
            } else {
                results[idx] = std::move(v);
            }
        }
    };

    if (pool_ != nullptr) {
        pool_->parallel_for(nb, run_block);
    } else {
        for (size_t i = 0; i < nb; ++i) run_block(i);
    }

    size_t total_add = 0;
    for (size_t i = 0; i < nb; ++i) {
        if (!oks[i]) {
            err = errs[i];
            return false;
        }
        total_add += results[i]->size();
    }
    out.reserve(out.size() + total_add);
    for (size_t i = 0; i < nb; ++i) {
        out.insert(out.end(), results[i]->begin(), results[i]->end());
    }
    return true;
}

bool ParallelBpeTokenizer::encode_plain_reference(std::string_view text, std::vector<int32_t>& out, std::string& err) const {
    if (text.empty()) return true;
    if (byte_mode_) {
        for (char c : text) out.push_back(static_cast<int32_t>(static_cast<uint8_t>(c)));
        return true;
    }
    std::vector<size_t> ends;
    inkling2_ref::pretok_inkling2(text.data(), text.size(), ends);
    MergeScratch sc;
    size_t begin = 0;
    for (const size_t end : ends) {
        const char* p = text.data() + begin;
        const size_t n = end - begin;
        begin = end;
        if (!merge_piece_with(reinterpret_cast<const uint8_t*>(p), n, sc, out, err)) return false;
    }
    return true;
}

bool ParallelBpeTokenizer::encode(std::string_view text, bool parse_special, const std::vector<PlainSpan>& plain,
                                  std::vector<int32_t>& out, std::string& err) const {
    out.clear();
    err.clear();
    if (!loaded()) { err = "the tokenizer is not loaded"; return false; }
    stat_encode_calls_.fetch_add(1, std::memory_order_relaxed);
    out.reserve(text.size() / 3 + 16);

    const LiteralSet& set = parse_special ? all_ : always_;
    size_t pos = 0, scan = 0;
    const size_t n = text.size();

    // Collect (plain_segment, optional trailing special token ID) list first!
    // This allows us to fan out multiple plain segments in parallel if a prompt has many messages!
    struct SegPart {
        std::string_view plain_sv;
        int32_t special_after = -1;
    };
    std::vector<SegPart> parts;

    while (scan < n && !set.lits.empty()) {
        size_t at = scan;
        const Literal* hit = nullptr;
        while (at < n) {
            if (set.single_first >= 0) {
                const void* f = std::memchr(text.data() + at, set.single_first, n - at);
                if (f == nullptr) { at = n; break; }
                at = static_cast<size_t>(static_cast<const char*>(f) - text.data());
            } else {
                while (at < n && !set.first[static_cast<uint8_t>(text[at])]) ++at;
                if (at >= n) break;
            }
            for (uint32_t idx : set.by_first[static_cast<uint8_t>(text[at])]) {
                const Literal& lit = set.lits[idx];
                if (lit.text.size() <= n - at && std::memcmp(text.data() + at, lit.text.data(), lit.text.size()) == 0) {
                    hit = &lit;
                    break;
                }
            }
            if (hit != nullptr) break;
            ++at;
        }
        if (hit == nullptr) break;
        const size_t end = at + hit->text.size();
        bool inside = false;
        for (const PlainSpan& s : plain) {
            if (s.begin <= at && at < s.end) { inside = true; break; }
        }
        scan = end;
        if (inside) continue;
        parts.push_back({at > pos ? text.substr(pos, at - pos) : std::string_view{}, hit->id});
        pos = end;
    }
    if (pos < n) {
        parts.push_back({text.substr(pos), -1});
    }

    // If multiple large plain segments exist (e.g., multi-turn conversation), tokenize them in parallel!
    size_t non_empty_segs = 0;
    size_t total_plain_bytes = 0;
    for (const auto& sp : parts) {
        if (!sp.plain_sv.empty()) {
            ++non_empty_segs;
            total_plain_bytes += sp.plain_sv.size();
        }
    }

    if (pool_ != nullptr && non_empty_segs >= 2 && total_plain_bytes >= 32768) {
        const size_t np = parts.size();
        std::vector<std::vector<int32_t>> seg_ids(np);
        std::vector<std::string> seg_errs(np);
        std::vector<uint8_t> seg_oks(np, 1);
        pool_->parallel_for(np, [&](size_t i) {
            if (!parts[i].plain_sv.empty()) {
                if (!encode_plain_segment(parts[i].plain_sv, seg_ids[i], seg_errs[i])) {
                    seg_oks[i] = 0;
                }
            }
        });
        for (size_t i = 0; i < np; ++i) {
            if (!seg_oks[i]) { err = seg_errs[i]; return false; }
            out.insert(out.end(), seg_ids[i].begin(), seg_ids[i].end());
            if (parts[i].special_after >= 0) out.push_back(parts[i].special_after);
        }
        return true;
    }

    for (const auto& sp : parts) {
        if (!sp.plain_sv.empty()) {
            if (!encode_plain_segment(sp.plain_sv, out, err)) return false;
        }
        if (sp.special_after >= 0) out.push_back(sp.special_after);
    }
    return true;
}

bool ParallelBpeTokenizer::encode_reference(std::string_view text, bool parse_special, const std::vector<PlainSpan>& plain,
                                            std::vector<int32_t>& out, std::string& err) const {
    out.clear();
    err.clear();
    if (!loaded()) { err = "the tokenizer is not loaded"; return false; }
    out.reserve(text.size() / 3 + 16);
    const LiteralSet& set = parse_special ? all_ : always_;
    size_t pos = 0, scan = 0;
    const size_t n = text.size();
    while (scan < n && !set.lits.empty()) {
        size_t at = scan;
        const Literal* hit = nullptr;
        while (at < n) {
            if (set.single_first >= 0) {
                const void* f = std::memchr(text.data() + at, set.single_first, n - at);
                if (f == nullptr) { at = n; break; }
                at = static_cast<size_t>(static_cast<const char*>(f) - text.data());
            } else {
                while (at < n && !set.first[static_cast<uint8_t>(text[at])]) ++at;
                if (at >= n) break;
            }
            for (uint32_t idx : set.by_first[static_cast<uint8_t>(text[at])]) {
                const Literal& lit = set.lits[idx];
                if (lit.text.size() <= n - at && std::memcmp(text.data() + at, lit.text.data(), lit.text.size()) == 0) {
                    hit = &lit;
                    break;
                }
            }
            if (hit != nullptr) break;
            ++at;
        }
        if (hit == nullptr) break;
        const size_t end = at + hit->text.size();
        bool inside = false;
        for (const PlainSpan& s : plain) {
            if (s.begin <= at && at < s.end) { inside = true; break; }
        }
        scan = end;
        if (inside) continue;
        if (at > pos && !encode_plain_reference(text.substr(pos, at - pos), out, err)) return false;
        out.push_back(hit->id);
        pos = end;
    }
    if (pos < n && !encode_plain_reference(text.substr(pos), out, err)) return false;
    return true;
}

bool ParallelBpeTokenizer::encode_rendered(const RenderedPrompt& prompt, std::vector<int32_t>& out, std::string& err,
                                           int64_t* out_gprompt) const {
    out.clear();
    if (out_gprompt) *out_gprompt = -1;

    const size_t tail_bytes = (prompt.forced_tail_bytes > 0 && prompt.forced_tail_bytes <= prompt.text.size())
                                  ? prompt.forced_tail_bytes
                                  : 0;
    const std::string_view body_sv(prompt.text.data(), prompt.text.size() - tail_bytes);
    const std::string_view tail_sv(prompt.text.data() + body_sv.size(), tail_bytes);

    auto encode_body_and_tail = [&](std::vector<int32_t>& dst, size_t prefix_tok_count) -> bool {
        std::vector<int32_t> body_ids;
        if (!encode(body_sv, true, prompt.plain_spans, body_ids, err)) return false;
        dst.insert(dst.end(), body_ids.begin(), body_ids.end());
        if (tail_bytes > 0) {
            const int64_t gp = static_cast<int64_t>(prefix_tok_count + body_ids.size());
            std::vector<int32_t> tail_ids;
            if (!encode(tail_sv, true, {}, tail_ids, err)) return false;
            if (!tail_ids.empty() && gp > 0 && out_gprompt != nullptr) {
                *out_gprompt = gp;
            }
            dst.insert(dst.end(), tail_ids.begin(), tail_ids.end());
        }
        return true;
    };

    if (prompt.split_tools_prefix && prompt.tools_cache_hit != nullptr) {
        const auto& te = *prompt.tools_cache_hit;
        const uint64_t cur_gen = generation_.load(std::memory_order_acquire);
        std::shared_ptr<const std::vector<int32_t>> prefix_ids;
        {
            std::lock_guard<std::mutex> lk(te.tok_mu);
            if (te.cached_ids && te.cached_tok_gen == cur_gen) {
                prefix_ids = te.cached_ids;
            }
        }
        if (!prefix_ids) {
            auto computed = std::make_shared<std::vector<int32_t>>();
            if (!encode(te.rendered_prefix, true, te.plain_spans, *computed, err)) return false;
            std::lock_guard<std::mutex> lk(te.tok_mu);
            if (!te.cached_ids || te.cached_tok_gen != cur_gen) {
                te.cached_ids = computed;
                te.cached_tok_gen = cur_gen;
            }
            prefix_ids = te.cached_ids;
        } else {
            stat_block_hits_.fetch_add(1, std::memory_order_relaxed);
            stat_cached_tokens_.fetch_add(prefix_ids->size(), std::memory_order_relaxed);
        }
        out.reserve(prefix_ids->size() + body_sv.size() / 3 + 32);
        out.insert(out.end(), prefix_ids->begin(), prefix_ids->end());
        return encode_body_and_tail(out, prefix_ids->size());
    }
    return encode_body_and_tail(out, 0);
}

std::string ParallelBpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    IncrementalUtf8Decoder dec;
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        dec.push_bytes(token_bytes_safe(id), out);
    }
    dec.flush(out);
    return out;
}

void ParallelBpeTokenizer::clear_caches() const {
    generation_.store(g_tokenizer_gen.fetch_add(1, std::memory_order_relaxed), std::memory_order_release);
    for (size_t i = 0; i < kNumShards; ++i) {
        std::lock_guard<std::mutex> lk(shards_[i].mu);
        shards_[i].lru.clear();
        shards_[i].map.clear();
        shards_[i].bytes = 0;
    }
}

ParallelBpeTokenizer::Stats ParallelBpeTokenizer::stats() const noexcept {
    return {
        stat_encode_calls_.load(std::memory_order_relaxed),
        stat_block_hits_.load(std::memory_order_relaxed),
        stat_block_misses_.load(std::memory_order_relaxed),
        stat_block_coalesced_.load(std::memory_order_relaxed),
        stat_cached_tokens_.load(std::memory_order_relaxed),
        stat_fresh_tokens_.load(std::memory_order_relaxed),
    };
}

}  // namespace caldera::http
