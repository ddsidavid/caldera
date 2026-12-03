#include "caldera_http/json.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define CALDERA_HAS_NEON 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define CALDERA_HAS_SSE2 1
#endif

namespace caldera::http {

namespace {

constexpr int kMaxDepth = 256;

inline void put_utf8(std::string& s, uint32_t c) {
    if ((c >= 0xD800 && c <= 0xDFFF) || c > 0x10FFFF) {
        c = 0xFFFDu;
    }
    if (c < 0x80) {
        s.push_back(static_cast<char>(c));
    } else if (c < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (c >> 6)));
        s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (c >> 12)));
        s.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (c >> 18)));
        s.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
}

inline const char* find_string_special_scalar_impl(const char* p, const char* end) noexcept {
    while (p < end) {
        const uint8_t c = static_cast<uint8_t>(*p);
        if (c == '"' || c == '\\' || c < 0x20) return p;
        ++p;
    }
    return end;
}

/// Exact lane-for-lane portable model of the 16-byte SSE2 `pmaxub` + `pcmpeqb` + `pmovmskb` + `ctz` algorithm.
inline const char* find_string_special_sse2_model_impl(const char* p, const char* end) noexcept {
    while (p + 16 <= end) {
        unsigned mask = 0;
        for (int k = 0; k < 16; ++k) {
            const uint8_t v = static_cast<uint8_t>(p[k]);
            const bool m_q = (v == static_cast<uint8_t>('"'));
            const bool m_s = (v == static_cast<uint8_t>('\\'));
            const uint8_t vmax = (v > 0x1Fu) ? v : 0x1Fu;  // _mm_max_epu8(v, 0x1F)
            const bool m_c = (vmax == 0x1Fu);              // _mm_cmpeq_epi8(..., 0x1F) -> unsigned < 0x20
            if (m_q || m_s || m_c) {
                mask |= (1u << k);
            }
        }
        if (mask != 0) {
            return p + std::countr_zero(mask);
        }
        p += 16;
    }
    return find_string_special_scalar_impl(p, end);
}

/// SIMD-accelerated scan for next character that is `"`, `\`, or `< 0x20`.
inline const char* find_string_special(const char* p, const char* end) noexcept {
#if defined(CALDERA_HAS_NEON)
    const uint8x16_t v_quote = vdupq_n_u8('"');
    const uint8x16_t v_slash = vdupq_n_u8('\\');
    const uint8x16_t v_ctrl = vdupq_n_u8(0x20);
    while (p + 16 <= end) {
        uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p));
        uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_slash)), vcltq_u8(v, v_ctrl));
        if (vmaxvq_u8(m) != 0) {
            for (int k = 0; k < 16; ++k) {
                const uint8_t c = static_cast<uint8_t>(p[k]);
                if (c == '"' || c == '\\' || c < 0x20) return p + k;
            }
        }
        p += 16;
    }
#elif defined(CALDERA_HAS_SSE2)
    const __m128i v_quote = _mm_set1_epi8('"');
    const __m128i v_slash = _mm_set1_epi8('\\');
    const __m128i v_ctrl_max = _mm_set1_epi8(0x1F);
    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        __m128i m_q = _mm_cmpeq_epi8(v, v_quote);
        __m128i m_s = _mm_cmpeq_epi8(v, v_slash);
        // Unsigned < 0x20 via SSE2 pmaxub: max_u8(v, 0x1F) == 0x1F (safe for UTF-8 bytes >= 0x80)
        __m128i m_c = _mm_cmpeq_epi8(_mm_max_epu8(v, v_ctrl_max), v_ctrl_max);
        int mask = _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(m_q, m_s), m_c));
        if (mask != 0) {
            return p + std::countr_zero(static_cast<unsigned>(mask));
        }
        p += 16;
    }
#endif
    return find_string_special_scalar_impl(p, end);
}

/// Fast SIMD-assisted scan for matching `]` starting at `[` (string- and escape-aware).
const char* find_matching_bracket(const char* p, const char* end) noexcept {
    if (p >= end || *p != '[') return nullptr;
    int depth = 0;
    while (p < end) {
        const char c = *p;
        if (c == '"') {
            ++p;
            while (p < end) {
                p = find_string_special(p, end);
                if (p >= end) return nullptr;
                if (*p == '"') {
                    ++p;
                    break;
                }
                if (*p == '\\') {
                    p += 2;
                    if (p > end) return nullptr;
                } else {
                    // Unescaped control char in JSON string -> invalid
                    return nullptr;
                }
            }
            continue;
        }
        if (c == '[') {
            ++depth;
        } else if (c == ']') {
            --depth;
            if (depth == 0) return p + 1;
        }
        ++p;
    }
    return nullptr;
}

inline int hex_digit(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

class Parser {
public:
    Parser(JsonDoc& doc, std::string_view input, std::string& err, const JsonDoc::RawToolsProbe& probe)
        : doc_(doc), p_(input.data()), end_(input.data() + input.size()), err_(err), probe_(probe) {}

    bool run(uint32_t& root_out, std::string_view& tools_raw, bool& tools_skipped) {
        skip_ws();
        if (p_ >= end_) {
            err_ = "empty JSON input";
            return false;
        }
        if (!parse_value(0, root_out)) return false;
        skip_ws();
        if (p_ != end_) {
            err_ = "trailing characters after JSON value";
            return false;
        }
        tools_raw = tools_raw_;
        tools_skipped = tools_skipped_;
        return true;
    }

private:
    inline void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (p_ + 4 > end_) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hex_digit(p_[i]);
            if (d < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        p_ += 4;
        out = v;
        return true;
    }

    bool parse_string_view(std::string_view& out) {
        if (p_ >= end_ || *p_ != '"') {
            err_ = "expected '\"'";
            return false;
        }
        ++p_;
        const char* start = p_;
        const char* sp = find_string_special(p_, end_);
        if (sp >= end_) {
            err_ = "unterminated string";
            return false;
        }
        if (*sp == '"') {
            // Zero-copy fast path!
            out = std::string_view(start, static_cast<size_t>(sp - start));
            p_ = sp + 1;
            return true;
        }
        if (static_cast<uint8_t>(*sp) < 0x20) {
            err_ = "unescaped control character in string";
            return false;
        }
        // Slow path: string contains escape sequences -> decode into scratch and copy to arena.
        scratch_.clear();
        p_ = start;
        while (p_ < end_) {
            const char* next = find_string_special(p_, end_);
            if (next > p_) scratch_.append(p_, static_cast<size_t>(next - p_));
            p_ = next;
            if (p_ >= end_) {
                err_ = "unterminated string";
                return false;
            }
            const char c = *p_++;
            if (c == '"') {
                out = doc_.arena_copy(scratch_);
                return true;
            }
            if (c != '\\') {
                err_ = "unescaped control character in string";
                return false;
            }
            if (p_ >= end_) {
                err_ = "truncated escape sequence";
                return false;
            }
            const char e = *p_++;
            switch (e) {
                case '"': scratch_.push_back('"'); break;
                case '\\': scratch_.push_back('\\'); break;
                case '/': scratch_.push_back('/'); break;
                case 'b': scratch_.push_back('\b'); break;
                case 'f': scratch_.push_back('\f'); break;
                case 'n': scratch_.push_back('\n'); break;
                case 'r': scratch_.push_back('\r'); break;
                case 't': scratch_.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) {
                        err_ = "invalid \\uXXXX escape";
                        return false;
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p_ + 2 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                            const char* saved_p = p_;
                            p_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) {
                                err_ = "invalid low surrogate escape";
                                return false;
                            }
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                // Do not consume non-low-surrogate \uXXXX (it may itself be a new high surrogate).
                                p_ = saved_p;
                            }
                        }
                    }
                    put_utf8(scratch_, cp);
                    break;
                }
                default:
                    err_ = "invalid JSON escape character";
                    return false;
            }
        }
        err_ = "unterminated string";
        return false;
    }

    bool parse_number(uint32_t& out_idx) {
        const char* start = p_;
        if (*p_ == '-') ++p_;
        if (p_ >= end_) {
            err_ = "invalid number";
            return false;
        }
        if (*p_ == '0') {
            ++p_;
            if (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                err_ = "leading zero in number";
                return false;
            }
        } else if (*p_ >= '1' && *p_ <= '9') {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        } else {
            err_ = "invalid number";
            return false;
        }
        bool is_float = false;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                err_ = "invalid decimal number";
                return false;
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                err_ = "invalid exponent in number";
                return false;
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (!is_float) {
            int64_t iv = 0;
            auto res = std::from_chars(start, p_, iv);
            if (res.ec == std::errc{} && res.ptr == p_) {
                out_idx = doc_.make_int(iv);
                return true;
            }
        }
        // Parse as double (handles floats and >int64 integers gracefully).
        char tmp[128];
        const size_t n = static_cast<size_t>(p_ - start);
        double dv = 0.0;
        if (n < sizeof(tmp)) {
            std::memcpy(tmp, start, n);
            tmp[n] = '\0';
            char* ep = nullptr;
            dv = std::strtod(tmp, &ep);
            if (ep != tmp + n || !std::isfinite(dv)) {
                err_ = "number out of range";
                return false;
            }
        } else {
            std::string s(start, n);
            char* ep = nullptr;
            dv = std::strtod(s.c_str(), &ep);
            if (ep != s.c_str() + n || !std::isfinite(dv)) {
                err_ = "number out of range";
                return false;
            }
        }
        out_idx = doc_.make_double(dv);
        return true;
    }

    bool parse_array(int depth, uint32_t& out_idx) {
        if (depth >= kMaxDepth) {
            err_ = "JSON nesting depth exceeded";
            return false;
        }
        ++p_;  // '['
        skip_ws();
        std::vector<uint32_t> elems;
        if (p_ < end_ && *p_ == ']') {
            ++p_;
            out_idx = doc_.make_array(elems);
            return true;
        }
        for (;;) {
            skip_ws();
            uint32_t elem_idx = 0;
            if (!parse_value(depth + 1, elem_idx)) return false;
            elems.push_back(elem_idx);
            skip_ws();
            if (p_ >= end_) {
                err_ = "unterminated array";
                return false;
            }
            if (*p_ == ',') {
                ++p_;
                continue;
            }
            if (*p_ == ']') {
                ++p_;
                out_idx = doc_.make_array(elems);
                return true;
            }
            err_ = "expected ',' or ']' in array";
            return false;
        }
    }

    bool parse_object(int depth, uint32_t& out_idx) {
        if (depth >= kMaxDepth) {
            err_ = "JSON nesting depth exceeded";
            return false;
        }
        ++p_;  // '{'
        skip_ws();
        std::vector<JsonMember> kvs;
        std::unordered_map<std::string_view, size_t> key_index;
        auto upsert_kv = [&](std::string_view k, uint32_t v_idx) {
            // Exact Python dict semantics: duplicate key updates value in-place (preserving insertion order).
            if (kvs.size() <= 32 && key_index.empty()) {
                for (auto& m : kvs) {
                    if (m.key == k) {
                        m.value_idx = v_idx;
                        return;
                    }
                }
                kvs.push_back({k, v_idx});
                if (kvs.size() > 32) {
                    key_index.reserve(64);
                    for (size_t idx = 0; idx < kvs.size(); ++idx) key_index[kvs[idx].key] = idx;
                }
            } else {
                auto [it, inserted] = key_index.emplace(k, kvs.size());
                if (inserted) {
                    kvs.push_back({k, v_idx});
                } else {
                    kvs[it->second].value_idx = v_idx;
                }
            }
        };
        if (p_ < end_ && *p_ == '}') {
            ++p_;
            out_idx = doc_.make_object(kvs);
            return true;
        }
        for (;;) {
            skip_ws();
            std::string_view key;
            if (!parse_string_view(key)) return false;
            skip_ws();
            if (p_ >= end_ || *p_ != ':') {
                err_ = "expected ':' after object key";
                return false;
            }
            ++p_;
            skip_ws();
            uint32_t val_idx = 0;
            // Fast-path raw "tools":[...] slice detection at top level (depth == 0)!
            if (depth == 0 && key == "tools") {
                // Always clear any prior duplicate "tools" slice so last-key-wins can never poison RawToolsCache.
                tools_raw_ = {};
                tools_skipped_ = false;
                if (p_ < end_ && *p_ == '[') {
                    const char* arr_start = p_;
                    const char* arr_end = find_matching_bracket(arr_start, end_);
                    if (arr_end != nullptr) {
                        const std::string_view slice(arr_start, static_cast<size_t>(arr_end - arr_start));
                        tools_raw_ = slice;
                        if (probe_ && probe_(slice)) {
                            // Cache hit! Skip parsing the entire 150 KB+ tools DOM tree!
                            p_ = arr_end;
                            tools_skipped_ = true;
                            val_idx = doc_.make_null();
                            upsert_kv(key, val_idx);
                            skip_ws();
                            if (p_ >= end_) { err_ = "unterminated object"; return false; }
                            if (*p_ == ',') { ++p_; continue; }
                            if (*p_ == '}') { ++p_; out_idx = doc_.make_object(kvs); return true; }
                            err_ = "expected ',' or '}' in object";
                            return false;
                        }
                    }
                }
            }
            if (!parse_value(depth + 1, val_idx)) return false;
            upsert_kv(key, val_idx);
            skip_ws();
            if (p_ >= end_) {
                err_ = "unterminated object";
                return false;
            }
            if (*p_ == ',') {
                ++p_;
                continue;
            }
            if (*p_ == '}') {
                ++p_;
                out_idx = doc_.make_object(kvs);
                return true;
            }
            err_ = "expected ',' or '}' in object";
            return false;
        }
    }

    bool parse_value(int depth, uint32_t& out_idx) {
        if (p_ >= end_) {
            err_ = "unexpected end of JSON";
            return false;
        }
        switch (*p_) {
            case '{': return parse_object(depth, out_idx);
            case '[': return parse_array(depth, out_idx);
            case '"': {
                std::string_view sv;
                if (!parse_string_view(sv)) return false;
                out_idx = doc_.make_string(sv);  // already zero-copy or in arena
                return true;
            }
            case 't':
                if (p_ + 4 <= end_ && std::memcmp(p_, "true", 4) == 0) {
                    p_ += 4;
                    out_idx = doc_.make_bool(true);
                    return true;
                }
                err_ = "invalid literal";
                return false;
            case 'f':
                if (p_ + 5 <= end_ && std::memcmp(p_, "false", 5) == 0) {
                    p_ += 5;
                    out_idx = doc_.make_bool(false);
                    return true;
                }
                err_ = "invalid literal";
                return false;
            case 'n':
                if (p_ + 4 <= end_ && std::memcmp(p_, "null", 4) == 0) {
                    p_ += 4;
                    out_idx = doc_.make_null();
                    return true;
                }
                err_ = "invalid literal";
                return false;
            case '-':
            case '0': case '1': case '2': case '3': case '4':
            case '5': case '6': case '7': case '8': case '9':
                return parse_number(out_idx);
            default:
                err_ = "unexpected character in JSON";
                return false;
        }
    }

    JsonDoc& doc_;
    const char* p_;
    const char* end_;
    std::string& err_;
    const JsonDoc::RawToolsProbe& probe_;
    std::string scratch_;
    std::string_view tools_raw_;
    bool tools_skipped_ = false;
};

}  // namespace

namespace detail {
const char* find_string_special_simd(const char* p, const char* end) noexcept {
    return find_string_special(p, end);
}
const char* find_string_special_scalar(const char* p, const char* end) noexcept {
    return find_string_special_scalar_impl(p, end);
}
const char* find_string_special_sse2_model(const char* p, const char* end) noexcept {
    return find_string_special_sse2_model_impl(p, end);
}
}  // namespace detail

// ---- JsonDoc ----

void JsonDoc::clear() {
    nodes_.clear();
    members_.clear();
    array_elems_.clear();
    slabs_.clear();
    root_idx_ = 0;
    valid_ = false;
    tools_raw_slice_ = {};
    tools_skipped_ = false;
}

char* JsonDoc::arena_alloc(size_t n) {
    if (n == 0) return nullptr;
    constexpr size_t kMinSlab = 65536;
    if (slabs_.empty() || slabs_.back().cap - slabs_.back().used < n) {
        size_t cap = std::max(kMinSlab, n);
        Slab s;
        s.data = std::make_unique<char[]>(cap);
        s.cap = cap;
        s.used = 0;
        slabs_.push_back(std::move(s));
    }
    Slab& cur = slabs_.back();
    char* ptr = cur.data.get() + cur.used;
    cur.used += n;
    return ptr;
}

std::string_view JsonDoc::arena_copy(std::string_view s) {
    if (s.empty()) return {};
    char* dst = arena_alloc(s.size());
    std::memcpy(dst, s.data(), s.size());
    return std::string_view(dst, s.size());
}

uint32_t JsonDoc::make_null() {
    JsonNode n;
    n.type = JsonType::Null;
    nodes_.push_back(n);
    return static_cast<uint32_t>(nodes_.size() - 1);
}

uint32_t JsonDoc::make_bool(bool b) {
    JsonNode n;
    n.type = JsonType::Bool;
    n.bool_val = b;
    nodes_.push_back(n);
    return static_cast<uint32_t>(nodes_.size() - 1);
}

uint32_t JsonDoc::make_int(int64_t v) {
    JsonNode n;
    n.type = JsonType::Int;
    n.int_val = v;
    nodes_.push_back(n);
    return static_cast<uint32_t>(nodes_.size() - 1);
}

uint32_t JsonDoc::make_double(double v) {
    JsonNode n;
    n.type = JsonType::Double;
    n.double_val = v;
    nodes_.push_back(n);
    return static_cast<uint32_t>(nodes_.size() - 1);
}

uint32_t JsonDoc::make_string(std::string_view s) {
    JsonNode n;
    n.type = JsonType::String;
    n.str_val = s;
    nodes_.push_back(n);
    return static_cast<uint32_t>(nodes_.size() - 1);
}

uint32_t JsonDoc::make_array(const std::vector<uint32_t>& elems) {
    JsonNode n;
    n.type = JsonType::Array;
    n.seq.offset = static_cast<uint32_t>(array_elems_.size());
    n.seq.count = static_cast<uint32_t>(elems.size());
    array_elems_.insert(array_elems_.end(), elems.begin(), elems.end());
    nodes_.push_back(n);
    return static_cast<uint32_t>(nodes_.size() - 1);
}

uint32_t JsonDoc::make_object(const std::vector<JsonMember>& kvs) {
    JsonNode n;
    n.type = JsonType::Object;
    n.seq.offset = static_cast<uint32_t>(members_.size());
    n.seq.count = static_cast<uint32_t>(kvs.size());
    members_.insert(members_.end(), kvs.begin(), kvs.end());
    nodes_.push_back(n);
    return static_cast<uint32_t>(nodes_.size() - 1);
}

bool JsonDoc::parse(std::string_view input, std::string& err, const RawToolsProbe& tools_probe) {
    clear();
    // Pre-reserve roughly proportional to input size to minimize vector growth.
    if (input.size() >= 1024) {
        nodes_.reserve(std::min<size_t>(input.size() / 16, 1u << 20));
        members_.reserve(std::min<size_t>(input.size() / 32, 1u << 19));
    }
    Parser parser(*this, input, err, tools_probe);
    uint32_t root_i = 0;
    if (!parser.run(root_i, tools_raw_slice_, tools_skipped_)) {
        valid_ = false;
        return false;
    }
    root_idx_ = root_i;
    valid_ = true;
    return true;
}

// ---- JsonView ----

bool JsonView::valid() const noexcept {
    return doc_ != nullptr && idx_ < doc_->nodes_.size() && doc_->nodes_[idx_].type != JsonType::Invalid;
}

JsonType JsonView::type() const noexcept {
    if (!doc_ || idx_ >= doc_->nodes_.size()) return JsonType::Invalid;
    return doc_->nodes_[idx_].type;
}

bool JsonView::as_bool(bool def) const noexcept {
    return is_bool() ? doc_->nodes_[idx_].bool_val : def;
}

int64_t JsonView::as_int(int64_t def) const noexcept {
    if (!valid()) return def;
    const auto& n = doc_->nodes_[idx_];
    if (n.type == JsonType::Int) return n.int_val;
    if (n.type == JsonType::Double) return static_cast<int64_t>(n.double_val);
    return def;
}

double JsonView::as_double(double def) const noexcept {
    if (!valid()) return def;
    const auto& n = doc_->nodes_[idx_];
    if (n.type == JsonType::Double) return n.double_val;
    if (n.type == JsonType::Int) return static_cast<double>(n.int_val);
    return def;
}

std::string_view JsonView::as_string(std::string_view def) const noexcept {
    return is_string() ? doc_->nodes_[idx_].str_val : def;
}

size_t JsonView::size() const noexcept {
    if (!valid()) return 0;
    const auto& n = doc_->nodes_[idx_];
    if (n.type == JsonType::Array || n.type == JsonType::Object) return n.seq.count;
    return 0;
}

JsonView JsonView::at(size_t i) const noexcept {
    if (!is_array()) return {};
    const auto& n = doc_->nodes_[idx_];
    if (i >= n.seq.count) return {};
    return JsonView(doc_, doc_->array_elems_[n.seq.offset + i]);
}

JsonView JsonView::get(std::string_view key) const noexcept {
    if (!is_object()) return {};
    const auto& n = doc_->nodes_[idx_];
    // Scan backwards so duplicate keys follow Python dict semantics (last wins).
    for (size_t k = n.seq.count; k-- > 0;) {
        const auto& m = doc_->members_[n.seq.offset + k];
        if (m.key == key) return JsonView(doc_, m.value_idx);
    }
    return {};
}

const JsonMember* JsonView::members_data() const noexcept {
    if (!is_object()) return nullptr;
    const auto& n = doc_->nodes_[idx_];
    return n.seq.count > 0 ? (doc_->members_.data() + n.seq.offset) : nullptr;
}

size_t JsonView::members_size() const noexcept {
    if (!is_object()) return 0;
    return doc_->nodes_[idx_].seq.count;
}

// ---- Serialization ----

void append_json_string(std::string& out, std::string_view s, bool ensure_ascii) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    const char* p = s.data();
    const char* end = p + s.size();
    while (p < end) {
        const char* start = p;
        if (!ensure_ascii) {
            p = find_string_special(p, end);
            if (p > start) out.append(start, static_cast<size_t>(p - start));
            if (p >= end) break;
        } else {
            while (p < end) {
                const uint8_t c = static_cast<uint8_t>(*p);
                if (c == '"' || c == '\\' || c < 0x20 || c >= 0x80) break;
                ++p;
            }
            if (p > start) out.append(start, static_cast<size_t>(p - start));
            if (p >= end) break;
        }
        const uint8_t c = static_cast<uint8_t>(*p++);
        switch (c) {
            case '"': out.append("\\\"", 2); break;
            case '\\': out.append("\\\\", 2); break;
            case '\b': out.append("\\b", 2); break;
            case '\f': out.append("\\f", 2); break;
            case '\n': out.append("\\n", 2); break;
            case '\r': out.append("\\r", 2); break;
            case '\t': out.append("\\t", 2); break;
            default:
                if (c < 0x20) {
                    char buf[6] = {'\\', 'u', '0', '0', kHex[c >> 4], kHex[c & 0xF]};
                    out.append(buf, 6);
                } else {
                    // ensure_ascii == true and c >= 0x80: decode UTF-8 codepoint -> \uXXXX (or surrogate pair).
                    uint32_t cp = c;
                    if ((c & 0xE0) == 0xC0 && p < end) {
                        cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(*p++) & 0x3Fu);
                    } else if ((c & 0xF0) == 0xE0 && p + 1 < end) {
                        cp = ((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(p[0]) & 0x3Fu) << 6) |
                             (static_cast<uint8_t>(p[1]) & 0x3Fu);
                        p += 2;
                    } else if ((c & 0xF8) == 0xF0 && p + 2 < end) {
                        cp = ((c & 0x07u) << 18) | ((static_cast<uint8_t>(p[0]) & 0x3Fu) << 12) |
                             ((static_cast<uint8_t>(p[1]) & 0x3Fu) << 6) | (static_cast<uint8_t>(p[2]) & 0x3Fu);
                        p += 3;
                    }
                    auto emit_u4 = [&](uint32_t u) {
                        char buf[6] = {'\\', 'u', kHex[(u >> 12) & 0xF], kHex[(u >> 8) & 0xF],
                                       kHex[(u >> 4) & 0xF], kHex[u & 0xF]};
                        out.append(buf, 6);
                    };
                    if (cp <= 0xFFFF) {
                        emit_u4(cp);
                    } else {
                        cp -= 0x10000u;
                        emit_u4(0xD800u + (cp >> 10));
                        emit_u4(0xDC00u + (cp & 0x3FFu));
                    }
                }
                break;
        }
    }
    out.push_back('"');
}

void append_json_int(std::string& out, int64_t v) {
    char buf[32];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, static_cast<size_t>(res.ptr - buf));
}

void append_json_double(std::string& out, double d) {
    if (!std::isfinite(d)) {
        out.append("null", 4);
        return;
    }
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::general);
    size_t n = static_cast<size_t>(res.ptr - buf);
    bool has_dot_or_exp = false;
    for (size_t i = 0; i < n; ++i) {
        if (buf[i] == '.' || buf[i] == 'e' || buf[i] == 'E') {
            has_dot_or_exp = true;
            break;
        }
    }
    out.append(buf, n);
    if (!has_dot_or_exp) out.append(".0", 2);
}

void JsonView::dump(std::string& out, bool sort_keys, bool ensure_ascii) const {
    if (!valid()) {
        out.append("null", 4);
        return;
    }
    const auto& n = doc_->nodes_[idx_];
    switch (n.type) {
        case JsonType::Null:
            out.append("null", 4);
            break;
        case JsonType::Bool:
            out.append(n.bool_val ? "true" : "false");
            break;
        case JsonType::Int:
            append_json_int(out, n.int_val);
            break;
        case JsonType::Double:
            append_json_double(out, n.double_val);
            break;
        case JsonType::String:
            append_json_string(out, n.str_val, ensure_ascii);
            break;
        case JsonType::Array: {
            out.push_back('[');
            for (uint32_t i = 0; i < n.seq.count; ++i) {
                if (i > 0) out.push_back(',');
                JsonView(doc_, doc_->array_elems_[n.seq.offset + i]).dump(out, sort_keys, ensure_ascii);
            }
            out.push_back(']');
            break;
        }
        case JsonType::Object: {
            out.push_back('{');
            const JsonMember* m = doc_->members_.data() + n.seq.offset;
            const uint32_t cnt = n.seq.count;
            if (!sort_keys) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    if (i > 0) out.push_back(',');
                    append_json_string(out, m[i].key, ensure_ascii);
                    out.push_back(':');
                    JsonView(doc_, m[i].value_idx).dump(out, false, ensure_ascii);
                }
            } else if (cnt > 0) {
                std::vector<uint32_t> order(cnt);
                for (uint32_t i = 0; i < cnt; ++i) order[i] = i;
                std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                    return m[a].key < m[b].key;
                });
                // Deduplicate identical keys (last wins, matching Python dict)
                bool first = true;
                for (uint32_t i = 0; i < cnt; ++i) {
                    if (i + 1 < cnt && m[order[i]].key == m[order[i + 1]].key) continue;
                    if (!first) out.push_back(',');
                    first = false;
                    append_json_string(out, m[order[i]].key, ensure_ascii);
                    out.push_back(':');
                    JsonView(doc_, m[order[i]].value_idx).dump(out, true, ensure_ascii);
                }
            }
            out.push_back('}');
            break;
        }
        default:
            out.append("null", 4);
            break;
    }
}

bool json_equal(JsonView a, JsonView b) noexcept {
    if (a.type() != b.type()) {
        if (a.is_number() && b.is_number()) return a.as_double() == b.as_double();
        return false;
    }
    switch (a.type()) {
        case JsonType::Invalid:
        case JsonType::Null:
            return true;
        case JsonType::Bool:
            return a.as_bool() == b.as_bool();
        case JsonType::Int:
            return a.as_int() == b.as_int();
        case JsonType::Double:
            return a.as_double() == b.as_double();
        case JsonType::String:
            return a.as_string() == b.as_string();
        case JsonType::Array: {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!json_equal(a.at(i), b.at(i))) return false;
            }
            return true;
        }
        case JsonType::Object: {
            if (a.members_size() != b.members_size()) return false;
            const auto* am = a.members_data();
            for (size_t i = 0; i < a.members_size(); ++i) {
                JsonView bv = b.get(am[i].key);
                if (!bv.valid() || !json_equal(JsonView(a.doc(), am[i].value_idx), bv)) return false;
            }
            return true;
        }
    }
    return false;
}

}  // namespace caldera::http
