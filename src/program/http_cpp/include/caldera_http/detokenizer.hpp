#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caldera::http {

/// Constant-time incremental UTF-8 decoder matching Python's
/// `codecs.getincrementaldecoder("utf-8")(errors="replace")`.
/// Holds back incomplete trailing multi-byte sequences across token boundaries
/// and emits U+FFFD (\xEF\xBF\xBD) for genuinely invalid byte sequences.
class IncrementalUtf8Decoder {
public:
    void push_bytes(std::string_view bytes, std::string& out);
    void flush(std::string& out);
    bool pending() const noexcept { return pending_len_ > 0; }
    void reset() noexcept { pending_len_ = 0; }

private:
    uint8_t pending_[4] = {};
    uint8_t pending_len_ = 0;
};

/// Exact C++ port of `serve/util/text.py:StopMatcher`.
/// Cuts streamed text at the earliest matching stop string, holding back only
/// the longest suffix that could be a proper prefix of any stop string.
class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops = {});

    bool active() const noexcept { return !stops_.empty(); }
    bool hit() const noexcept { return hit_.has_value(); }
    const std::optional<std::string>& hit_sequence() const noexcept { return hit_; }

    std::string push(std::string_view text);
    std::string flush();

private:
    std::vector<std::string> stops_;
    std::string held_;
    std::optional<std::string> hit_;
};

}  // namespace caldera::http
