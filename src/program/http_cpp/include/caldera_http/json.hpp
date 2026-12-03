#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace caldera::http {

enum class JsonType : uint8_t {
    Invalid = 0,
    Null,
    Bool,
    Int,
    Double,
    String,
    Array,
    Object,
};

struct JsonMember {
    std::string_view key;
    uint32_t value_idx = 0;
};

struct JsonNode {
    JsonType type = JsonType::Invalid;
    bool bool_val = false;
    union {
        int64_t int_val;
        double double_val;
        struct {
            uint32_t offset;
            uint32_t count;
        } seq;
    };
    std::string_view str_val;

    JsonNode() noexcept : int_val(0) {}
};

class JsonDoc;

/// Non-owning read-only handle into a JsonDoc arena.
class JsonView {
public:
    JsonView() noexcept = default;
    JsonView(const JsonDoc* doc, uint32_t idx) noexcept : doc_(doc), idx_(idx) {}

    bool valid() const noexcept;
    JsonType type() const noexcept;

    bool is_null() const noexcept { return type() == JsonType::Null; }
    bool is_bool() const noexcept { return type() == JsonType::Bool; }
    bool is_int() const noexcept { return type() == JsonType::Int; }
    bool is_double() const noexcept { return type() == JsonType::Double; }
    bool is_number() const noexcept { return type() == JsonType::Int || type() == JsonType::Double; }
    bool is_string() const noexcept { return type() == JsonType::String; }
    bool is_array() const noexcept { return type() == JsonType::Array; }
    bool is_object() const noexcept { return type() == JsonType::Object; }

    bool as_bool(bool def = false) const noexcept;
    int64_t as_int(int64_t def = 0) const noexcept;
    double as_double(double def = 0.0) const noexcept;
    std::string_view as_string(std::string_view def = {}) const noexcept;

    /// Number of elements (array) or members (object).
    size_t size() const noexcept;

    /// Array element access.
    JsonView at(size_t i) const noexcept;
    JsonView operator[](size_t i) const noexcept { return at(i); }

    /// Object member lookup (last key wins on duplicate keys, matching Python json.loads).
    JsonView get(std::string_view key) const noexcept;
    bool has(std::string_view key) const noexcept { return get(key).valid(); }

    /// Direct access to object members slice (pointer + count).
    const JsonMember* members_data() const noexcept;
    size_t members_size() const noexcept;

    const JsonDoc* doc() const noexcept { return doc_; }
    uint32_t index() const noexcept { return idx_; }

    /// Exact Python-compatible JSON serialization (`separators=(",", ":")`).
    /// `sort_keys`: recursively sort object keys in UTF-8/codepoint order.
    /// `ensure_ascii`: escape non-ASCII code points as \uXXXX.
    void dump(std::string& out, bool sort_keys = false, bool ensure_ascii = false) const;
    std::string dump_str(bool sort_keys = false, bool ensure_ascii = false) const {
        std::string out;
        dump(out, sort_keys, ensure_ascii);
        return out;
    }

private:
    const JsonDoc* doc_ = nullptr;
    uint32_t idx_ = 0;
};

/// Arena-backed, zero-copy SIMD-accelerated JSON parser (RFC 8259).
/// Unescaped strings point directly into the input buffer (caller keeps input alive while using JsonDoc).
/// Escaped strings are allocated in stable 64 KiB arena slabs (zero pointer invalidation).
class JsonDoc {
public:
    using RawToolsProbe = std::function<bool(std::string_view raw_tools_array)>;

    JsonDoc() = default;
    JsonDoc(JsonDoc&&) noexcept = default;
    JsonDoc& operator=(JsonDoc&&) noexcept = default;
    JsonDoc(const JsonDoc&) = delete;
    JsonDoc& operator=(const JsonDoc&) = delete;

    /// Parse JSON text. Optionally accepts `tools_probe`: if top-level `"tools"` is an array and
    /// `tools_probe(raw_slice)` returns true, DOM parsing of `"tools"` is skipped completely in O(bytes) SIMD scan!
    bool parse(std::string_view input, std::string& err, const RawToolsProbe& tools_probe = {});

    JsonView root() const noexcept { return valid_ ? JsonView(this, root_idx_) : JsonView(); }
    bool ok() const noexcept { return valid_; }

    /// Raw byte slice of top-level `"tools"` value (`[...]`) when present as an array.
    std::string_view tools_raw_slice() const noexcept { return tools_raw_slice_; }
    /// True if `tools_probe` matched and DOM construction of `"tools"` was skipped.
    bool tools_skipped() const noexcept { return tools_skipped_; }

    const std::vector<JsonNode>& nodes() const noexcept { return nodes_; }
    const std::vector<JsonMember>& members() const noexcept { return members_; }
    const std::vector<uint32_t>& array_elems() const noexcept { return array_elems_; }

    /// Programmatic builder helpers (for tests / small DOM construction).
    void clear();
    uint32_t make_null();
    uint32_t make_bool(bool b);
    uint32_t make_int(int64_t v);
    uint32_t make_double(double v);
    uint32_t make_string(std::string_view s);
    uint32_t make_array(const std::vector<uint32_t>& elems);
    uint32_t make_object(const std::vector<JsonMember>& kvs);
    void set_root(uint32_t idx) { root_idx_ = idx; valid_ = true; }

    char* arena_alloc(size_t n);
    std::string_view arena_copy(std::string_view s);

private:
    friend class JsonView;
    struct Slab {
        std::unique_ptr<char[]> data;
        size_t cap = 0;
        size_t used = 0;
    };

    std::vector<JsonNode> nodes_;
    std::vector<JsonMember> members_;
    std::vector<uint32_t> array_elems_;
    std::vector<Slab> slabs_;
    uint32_t root_idx_ = 0;
    bool valid_ = false;
    std::string_view tools_raw_slice_;
    bool tools_skipped_ = false;
};

/// Fast SIMD/SWAR-accelerated JSON string quoting (writes opening and closing quotes).
void append_json_string(std::string& out, std::string_view s, bool ensure_ascii = false);

/// Python-exact JSON float serialization (always includes `.0` for integer-valued floats like `1.0`).
void append_json_double(std::string& out, double d);

/// Fast integer append via std::to_chars.
void append_json_int(std::string& out, int64_t v);

/// Fast JSON equality check (semantic equality like Python `==`).
bool json_equal(JsonView a, JsonView b) noexcept;

namespace detail {
/// Exposed for adversarial SIMD parity unit testing across NEON, SSE2 lane logic, and scalar fallback.
const char* find_string_special_simd(const char* p, const char* end) noexcept;
const char* find_string_special_scalar(const char* p, const char* end) noexcept;
const char* find_string_special_sse2_model(const char* p, const char* end) noexcept;
}  // namespace detail

}  // namespace caldera::http
