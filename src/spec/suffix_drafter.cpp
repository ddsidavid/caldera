// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>

namespace basalt::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

uint64_t hash_tri(int32_t a, int32_t b, int32_t c) {
    return mix((uint64_t) (uint32_t) a * 0x9E3779B97F4A7C15ull ^ mix((uint64_t) (uint32_t) b + 0x632BE59BD9B4E019ull) ^
               ((uint64_t) (uint32_t) c << 1)) | 1ull;
}

uint64_t hash_long_rev(const int32_t* end_ptr) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < SuffixDrafter::LONG_ORDER; ++i)
        h = mix(h ^ (uint64_t) (uint32_t) end_ptr[-i]) + (uint64_t) i;
    return h | 1ull;
}
}  // namespace

StaticSuffixDict::Slot* StaticSuffixDict::find_slot(std::vector<Slot>& table, uint64_t key) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            s.key = key;
            return &s;
        }
    }
    return nullptr;
}

const StaticSuffixDict::Slot* StaticSuffixDict::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    if (table.empty()) return nullptr;
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

bool StaticSuffixDict::load_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[4] = {};
    uint32_t version = 0, n_tokens = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&n_tokens), 4);
    if (!in || std::memcmp(magic, "SFXD", 4) != 0 || version != 1 || n_tokens < 4 || n_tokens > (1u << 24))
        return false;
    tokens_.resize(n_tokens);
    in.read(reinterpret_cast<char*>(tokens_.data()), (std::streamsize) ((size_t) n_tokens * sizeof(int32_t)));
    if (!in) {
        tokens_.clear();
        return false;
    }
    return build_from_tokens(tokens_.data(), tokens_.size());
}

bool StaticSuffixDict::build_from_tokens(const int32_t* tokens, size_t n_tokens) {
    if (!tokens || n_tokens < 4 || n_tokens > (1u << 24)) return false;
    if (tokens != tokens_.data()) tokens_.assign(tokens, tokens + n_tokens);
    size_t cap = 1;
    while (cap < n_tokens * 2) cap <<= 1;
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;

    const auto push_pos = [](Slot* s, uint32_t end) {
        if (!s) return;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = end;
        if (s->n < WAYS) ++s->n;
    };

    size_t run = 0;
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (tokens_[i] < 0) {
            run = 0;
            continue;
        }
        ++run;
        if (run >= 3) push_pos(find_slot(table_, hash_tri(tokens_[i - 2], tokens_[i - 1], tokens_[i])), (uint32_t) i);
        if (run >= (size_t) LONG_ORDER) push_pos(find_slot(long_, hash_long_rev(&tokens_[i])), (uint32_t) i);
    }
    return true;
}

int StaticSuffixDict::propose_tail(const int32_t* tail, size_t tail_len, int min_match, int max_match, int max_k,
                                   int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    if (tokens_.empty() || tail_len < 3 || max_k <= 0) return 0;
    const size_t cur = tail_len - 1;
    const uint64_t tri = hash_tri(tail[cur - 2], tail[cur - 1], tail[cur]);
    const uint64_t lkey = tail_len >= (size_t) LONG_ORDER ? hash_long_rev(&tail[cur]) : 0ull;
    const Slot* slots[2] = {lkey ? find_slot_ro(long_, lkey) : nullptr, find_slot_ro(table_, tri)};
    size_t best_end = 0;
    int best_len = 0;
    const int lim = std::min<int>(max_match, (int) tail_len);
    for (const Slot* s : slots) {
        if (!s) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p + 1 >= tokens_.size() || tokens_[p + 1] < 0) continue;
            int len = 0;
            while (len < lim && len <= (int) p && tokens_[p - (size_t) len] >= 0 &&
                   tokens_[p - (size_t) len] == tail[cur - (size_t) len]) {
                ++len;
            }
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    if (best_len < min_match) return 0;
    int k = 0;
    for (size_t q = best_end + 1; q < tokens_.size() && k < max_k && tokens_[q] >= 0; ++q)
        out[k++] = tokens_[q];
    if (k == 0) return 0;
    if (match_out) *match_out = best_len;
    return k;
}

const StaticSuffixDict* SuffixDrafter::shared_static_dict() {
    static const std::unique_ptr<StaticSuffixDict> inst = [] {
        std::unique_ptr<StaticSuffixDict> d;
        const char* p = std::getenv("BASALT_PATHB_SUFFIX_DICT");
        if (p && *p) {
            auto cand = std::make_unique<StaticSuffixDict>();
            if (cand->load_file(p)) {
                basalt::log::info("basalt spec", "loaded static suffix dict %s (%zu tokens)", p, cand->size());
                d = std::move(cand);
            } else {
                basalt::log::warn("basalt spec", "failed to load BASALT_PATHB_SUFFIX_DICT=%s", p);
            }
        }
        return d;
    }();
    return inst.get();
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)),
      static_dict_(shared_static_dict()) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    const size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    hist_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {   // in the order they were filled, so each key probes as it did
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
    }
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    last_match_ = 0;
    // C-26(2): When a shared read-only Block-0 prefix index is mounted and covers tokens[0..shared_prefix_len_),
    // index only the private tail [shared_prefix_len_ .. n) in this slot's table (keeping per-slot RAM < 1 MiB!).
    const size_t skip = (shared_prefix_ && shared_prefix_len_ >= 16 && n >= shared_prefix_len_) ? shared_prefix_len_ : 0;
    const int32_t* src = tokens + skip;
    const size_t m = n - skip;
    const size_t h = hist_.size();
    if (h <= m && (h == 0 || std::memcmp(hist_.data(), src, h * sizeof(int32_t)) == 0)) {
        if (m > h) append(src + h, m - h);
        return;
    }
    reset();
    if (m > 0) append(src, m);
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();   // up to max_cap_, the load factor stays <= 0.5
        push(find_slot(table_, key_at(end), true), end);
        if (end >= (size_t) LONG_ORDER - 1) push(find_slot(long_, long_key_at(end), true), end);
    }
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t) end;
    if (s->n < WAYS) ++s->n;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    const size_t eff_n = n + (shared_prefix_ ? shared_prefix_len_ : 0);
    if (eff_n < 4 || max_k <= 0) return 0;
    const size_t cur = n > 0 ? n - 1 : 0;
    // The trigram slot holds only the newest repeats of a common trigram; the long slot keeps the repeats of the last
    // LONG_ORDER tokens, so an older source of a quoted stretch survives there. Longest match wins, the long slot's first.
    size_t best_end = 0;
    int best_len = 0;
    if (n >= 4) {
        const Slot* slots[2] = {n >= (size_t) LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
                                find_slot(table_, key_at(cur), false)};
        for (const Slot* s : slots) {
            if (s == nullptr) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= cur) continue;                         // the current suffix itself
                int len = 0;
                while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
                if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
            }
        }
    }
    int k = 0;
    if (best_len >= min_match_) {
        last_match_ = best_len;
        // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    }
    // C-26(2): Check mounted shared Block-0 prefix index seamlessly across the [shared_prefix | hist_] boundary.
    if (shared_prefix_ && !shared_prefix_->empty()) {
        const size_t tlen = std::min<size_t>(eff_n, (size_t) std::min(max_match_, 64));
        int32_t tail_buf[64];
        const size_t from_hist = std::min(n, tlen);
        const size_t from_pre = tlen - from_hist;
        if (from_pre > 0 && shared_prefix_len_ >= from_pre && shared_prefix_len_ <= shared_prefix_->size()) {
            std::memcpy(tail_buf, shared_prefix_->data() + (shared_prefix_len_ - from_pre), from_pre * sizeof(int32_t));
        }
        if (from_hist > 0) {
            std::memcpy(tail_buf + from_pre, hist_.data() + (n - from_hist), from_hist * sizeof(int32_t));
        }
        int32_t p_out[64];
        const int cap_k = std::min(max_k, 64);
        int p_match = 0;
        const int pk = shared_prefix_->propose_tail(tail_buf, tlen, min_match_, max_match_, cap_k, p_out, &p_match);
        if (pk > 0 && p_match > best_len) {
            std::memcpy(out, p_out, (size_t) pk * sizeof(int32_t));
            best_len = p_match;
            last_match_ = p_match;
            k = pk;
        }
    }
    if (static_dict_ && (best_len < std::max(min_match_, 6) || k < 4) && n >= 3) {
        const size_t tlen = std::min<size_t>(n, (size_t) max_match_);
        int32_t s_out[64];
        const int cap_k = std::min(max_k, 64);
        int s_match = 0;
        const int sk = static_dict_->propose_tail(hist_.data() + (n - tlen), tlen,
                                                  std::max(min_match_, 5), max_match_, cap_k, s_out, &s_match);
        if (sk > 0 && (k == 0 || s_match > best_len)) {
            std::memcpy(out, s_out, (size_t) sk * sizeof(int32_t));
            last_match_ = s_match;
            return sk;
        }
    }
    return k;
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    const uint64_t tri_key = [&] {
        const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }();
    uint64_t lkey = 0;
    if (tot >= (size_t) LONG_ORDER) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
        lkey = h | 1ull;
    }
    const Slot* slots[2] = {tot >= (size_t) LONG_ORDER ? find_slot_ro(long_, lkey) : nullptr,
                            find_slot_ro(table_, tri_key)};
    size_t best_end = 0;
    int best_len = 0;
    for (size_t p = cur > 0 ? cur - 1 : 0; p >= base_n && p < cur; --p) {
        int len = 0;
        while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
        if (p == 0) break;
    }
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    int k = 0;
    if (best_len >= min_match_) {
        if (match_out) *match_out = best_len;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    }
    if (shared_prefix_ && !shared_prefix_->empty()) {
        const size_t tlen = std::min<size_t>(tot, (size_t) std::min(max_match_, 64));
        int32_t tail_buf[64];
        for (size_t i = 0; i < tlen; ++i) tail_buf[i] = at(tot - tlen + i);
        int32_t p_out[64];
        const int cap_k = std::min(max_k, 64);
        int p_match = 0;
        const int pk = shared_prefix_->propose_tail(tail_buf, tlen, min_match_, max_match_, cap_k, p_out, &p_match);
        if (pk > 0 && p_match > best_len) {
            std::memcpy(out, p_out, (size_t) pk * sizeof(int32_t));
            best_len = p_match;
            if (match_out) *match_out = p_match;
            k = pk;
        }
    }
    if (static_dict_ && (best_len < std::max(min_match_, 6) || k < 4)) {
        const size_t tlen = std::min<size_t>(tot, (size_t) std::min(max_match_, 64));
        int32_t tail_buf[64];
        for (size_t i = 0; i < tlen; ++i) tail_buf[i] = at(tot - tlen + i);
        int32_t s_out[64];
        const int cap_k = std::min(max_k, 64);
        int s_match = 0;
        const int sk = static_dict_->propose_tail(tail_buf, tlen, std::max(min_match_, 5),
                                                  max_match_, cap_k, s_out, &s_match);
        if (sk > 0 && (k == 0 || s_match > best_len)) {
            std::memcpy(out, s_out, (size_t) sk * sizeof(int32_t));
            if (match_out) *match_out = s_match;
            return sk;
        }
    }
    return k;
}

}  // namespace basalt::spec
