#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace caldera::http {

struct Hash128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    bool operator==(const Hash128&) const = default;
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.lo ^ (h.hi * 0x9E3779B97F4A7C15ull));
    }
};

/// Fast 128-bit non-cryptographic hash (wyhash-inspired dual-lane mix, ~15+ GB/s).
/// Always paired with exact length + memcmp verification on cache hits.
Hash128 fast_hash128(const void* data, size_t len, uint64_t seed = 0x243F6A8885A308D3ull) noexcept;

inline Hash128 fast_hash128(std::string_view sv, uint64_t seed = 0x243F6A8885A308D3ull) noexcept {
    return fast_hash128(sv.data(), sv.size(), seed);
}

/// Fast 64-bit hash for small pieces / piece memo.
uint64_t fast_hash64(const void* data, size_t len) noexcept;

inline uint64_t fast_hash64(std::string_view sv) noexcept {
    return fast_hash64(sv.data(), sv.size());
}

/// Standard FIPS 180-4 SHA-256 (for canonical tool fingerprints & prefix cache keys).
std::array<uint8_t, 32> sha256(const void* data, size_t len) noexcept;
std::string sha256_hex(std::string_view sv);

}  // namespace caldera::http
