#include "caldera_http/hash.hpp"

#include <cstring>

namespace caldera::http {

namespace {

inline uint64_t read64(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline uint32_t read32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t wymix(uint64_t a, uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#else
    uint64_t x = a ^ (b + 0x9E3779B97F4A7C15ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
#endif
}

constexpr uint64_t kS0 = 0xA0761D6478BD642Full;
constexpr uint64_t kS1 = 0xE7037ED1A0B428DBull;
constexpr uint64_t kS2 = 0x8EBC6AF09C88C6E3ull;
constexpr uint64_t kS3 = 0x589965CC75374CC3ull;

}  // namespace

uint64_t fast_hash64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t seed = kS0 ^ wymix(len, kS1);
    uint64_t a = 0, b = 0;
    if (len <= 16) {
        if (len >= 4) {
            a = (static_cast<uint64_t>(read32(p)) << 32) | read32(p + ((len >> 3) << 2));
            b = (static_cast<uint64_t>(read32(p + len - 4)) << 32) | read32(p + len - 4 - ((len >> 3) << 2));
        } else if (len > 0) {
            a = (static_cast<uint64_t>(p[0]) << 16) | (static_cast<uint64_t>(p[len >> 1]) << 8) | p[len - 1];
            b = 0;
        }
    } else {
        size_t i = len;
        if (i > 48) {
            uint64_t see1 = seed, see2 = seed;
            do {
                seed = wymix(read64(p) ^ kS1, read64(p + 8) ^ seed);
                see1 = wymix(read64(p + 16) ^ kS2, read64(p + 24) ^ see1);
                see2 = wymix(read64(p + 32) ^ kS3, read64(p + 40) ^ see2);
                p += 48;
                i -= 48;
            } while (i > 48);
            seed ^= see1 ^ see2;
        }
        while (i > 16) {
            seed = wymix(read64(p) ^ kS1, read64(p + 8) ^ seed);
            i -= 16;
            p += 16;
        }
        a = read64(p + i - 16);
        b = read64(p + i - 8);
    }
    return wymix(kS1 ^ len, wymix(a ^ kS1, b ^ seed));
}

Hash128 fast_hash128(const void* data, size_t len, uint64_t seed) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t s0 = seed ^ wymix(len, kS0);
    uint64_t s1 = (seed ^ 0x517CC1B727220A95ull) ^ wymix(len, kS2);
    size_t i = len;
    if (i >= 64) {
        uint64_t s2 = s0 ^ kS1;
        uint64_t s3 = s1 ^ kS3;
        do {
            s0 = wymix(read64(p + 0) ^ kS0, read64(p + 8) ^ s0);
            s1 = wymix(read64(p + 16) ^ kS1, read64(p + 24) ^ s1);
            s2 = wymix(read64(p + 32) ^ kS2, read64(p + 40) ^ s2);
            s3 = wymix(read64(p + 48) ^ kS3, read64(p + 56) ^ s3);
            p += 64;
            i -= 64;
        } while (i >= 64);
        s0 = wymix(s0, s2 ^ kS1);
        s1 = wymix(s1, s3 ^ kS3);
    }
    while (i >= 16) {
        s0 = wymix(read64(p) ^ kS1, s0);
        s1 = wymix(read64(p + 8) ^ kS2, s1);
        p += 16;
        i -= 16;
    }
    uint64_t tail0 = 0, tail1 = 0;
    if (i > 0) {
        if (i >= 8) {
            tail0 = read64(p);
            std::memcpy(&tail1, p + 8, i - 8);
        } else {
            std::memcpy(&tail0, p, i);
        }
    }
    uint64_t lo = wymix(s0 ^ tail0 ^ kS0, s1 ^ len ^ kS1);
    uint64_t hi = wymix(s1 ^ tail1 ^ kS2, lo ^ kS3);
    return {lo, hi};
}

// ---- Standard SHA-256 ----
namespace {
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32 - n)); }

void sha256_block(uint32_t h[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        hh = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
}  // namespace

std::array<uint8_t, 32> sha256(const void* data, size_t len) noexcept {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const auto* p = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem >= 64) {
        sha256_block(h, p);
        p += 64;
        rem -= 64;
    }
    uint8_t tail[128] = {};
    if (rem > 0) std::memcpy(tail, p, rem);
    tail[rem] = 0x80;
    const size_t pad_len = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 8 + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFF);
    }
    sha256_block(h, tail);
    if (pad_len == 128) sha256_block(h, tail + 64);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = static_cast<uint8_t>((h[i] >> 24) & 0xFF);
        out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFF);
        out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFF);
        out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xFF);
    }
    return out;
}

std::string sha256_hex(std::string_view sv) {
    static constexpr char kHex[] = "0123456789abcdef";
    const auto d = sha256(sv.data(), sv.size());
    std::string out(64, '\0');
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i] = kHex[d[i] >> 4];
        out[2 * i + 1] = kHex[d[i] & 0xF];
    }
    return out;
}

}  // namespace caldera::http
