#include "caldera_http/detokenizer.hpp"

#include <algorithm>
#include <cstring>

namespace caldera::http {

namespace {

constexpr std::string_view kReplacement = "\xEF\xBF\xBD";  // U+FFFD

inline bool is_cont(uint8_t b) noexcept { return (b & 0xC0u) == 0x80u; }

/// Validate expected length and second-byte constraints of UTF-8 lead byte (RFC 3629).
/// Returns 0 if invalid lead byte, else 1..4.
inline int utf8_lead_len(uint8_t b) noexcept {
    if (b < 0x80u) return 1;
    if (b >= 0xC2u && b <= 0xDFu) return 2;
    if (b >= 0xE0u && b <= 0xEFu) return 3;
    if (b >= 0xF0u && b <= 0xF4u) return 4;
    return 0;
}

/// Check if byte `b2` is a valid second byte for lead byte `b1` (prevents overlongs & UTF-16 surrogates).
inline bool utf8_valid_second(uint8_t b1, uint8_t b2) noexcept {
    if (!is_cont(b2)) return false;
    if (b1 == 0xE0u && b2 < 0xA0u) return false;
    if (b1 == 0xEDu && b2 > 0x9Fu) return false;
    if (b1 == 0xF0u && b2 < 0x90u) return false;
    if (b1 == 0xF4u && b2 > 0x8Fu) return false;
    return true;
}

}  // namespace

void IncrementalUtf8Decoder::push_bytes(std::string_view bytes, std::string& out) {
    if (bytes.empty()) return;

    // Fast path: no pending bytes and pure ASCII input.
    if (pending_len_ == 0) {
        size_t i = 0;
        const size_t n = bytes.size();
        const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
        while (i < n && p[i] < 0x80u) ++i;
        if (i == n) {
            out.append(bytes);
            return;
        }
        if (i > 0) {
            out.append(bytes.data(), i);
            bytes.remove_prefix(i);
        }
    }

    // Build contiguous view if we had pending bytes.
    std::string combined;
    const uint8_t* p = nullptr;
    size_t n = 0;
    if (pending_len_ > 0) {
        combined.reserve(pending_len_ + bytes.size());
        combined.append(reinterpret_cast<const char*>(pending_), pending_len_);
        combined.append(bytes.data(), bytes.size());
        pending_len_ = 0;
        p = reinterpret_cast<const uint8_t*>(combined.data());
        n = combined.size();
    } else {
        p = reinterpret_cast<const uint8_t*>(bytes.data());
        n = bytes.size();
    }

    size_t i = 0;
    while (i < n) {
        const uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            size_t run = i + 1;
            while (run < n && p[run] < 0x80u) ++run;
            out.append(reinterpret_cast<const char*>(p + i), run - i);
            i = run;
            continue;
        }
        const int need = utf8_lead_len(b0);
        if (need == 0) {
            out.append(kReplacement);
            ++i;
            continue;
        }
        // Check available bytes and prefix validity (maximal subpart of ill-formed subsequence).
        const size_t avail = n - i;
        if (avail >= 2) {
            if (!utf8_valid_second(b0, p[i + 1])) {
                out.append(kReplacement);
                ++i;
                continue;
            }
        }
        if (need >= 3 && avail >= 3) {
            if (!is_cont(p[i + 2])) {
                out.append(kReplacement);
                i += 2;
                continue;
            }
        }
        if (need == 4 && avail >= 4) {
            if (!is_cont(p[i + 3])) {
                out.append(kReplacement);
                i += 3;
                continue;
            }
        }
        if (avail < static_cast<size_t>(need)) {
            // Valid incomplete prefix: hold back for the next token!
            std::memcpy(pending_, p + i, avail);
            pending_len_ = static_cast<uint8_t>(avail);
            return;
        }
        out.append(reinterpret_cast<const char*>(p + i), static_cast<size_t>(need));
        i += static_cast<size_t>(need);
    }
}

void IncrementalUtf8Decoder::flush(std::string& out) {
    if (pending_len_ > 0) {
        out.append(kReplacement);
        pending_len_ = 0;
    }
}

// ---- StopMatcher ----

StopMatcher::StopMatcher(std::vector<std::string> stops) {
    for (auto& s : stops) {
        if (!s.empty()) stops_.push_back(std::move(s));
    }
}

std::string StopMatcher::push(std::string_view text) {
    if (hit_.has_value()) return {};
    if (stops_.empty()) return std::string(text);

    std::string buf;
    buf.reserve(held_.size() + text.size());
    buf.append(held_);
    buf.append(text);

    size_t best_pos = std::string::npos;
    size_t best_idx = 0;
    for (size_t idx = 0; idx < stops_.size(); ++idx) {
        const size_t pos = buf.find(stops_[idx]);
        if (pos != std::string::npos && (best_pos == std::string::npos || pos < best_pos)) {
            best_pos = pos;
            best_idx = idx;
        }
    }
    if (best_pos != std::string::npos) {
        held_.clear();
        hit_ = stops_[best_idx];
        return buf.substr(0, best_pos);
    }
    size_t keep = 0;
    for (const auto& s : stops_) {
        const size_t max_k = std::min(s.size() - 1, buf.size());
        for (size_t k = max_k; k > keep; --k) {
            if (buf.compare(buf.size() - k, k, s, 0, k) == 0) {
                keep = k;
                break;
            }
        }
    }
    if (keep > 0) {
        held_.assign(buf.data() + buf.size() - keep, keep);
        buf.resize(buf.size() - keep);
    } else {
        held_.clear();
    }
    return buf;
}

std::string StopMatcher::flush() {
    std::string out = std::move(held_);
    held_.clear();
    return out;
}

}  // namespace caldera::http
