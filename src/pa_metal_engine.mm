#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static const char* kDefaultBlock1HeaderHex =
    "01000000"
    "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000"
    "982051fd1e4ba744bbbe680e1fee14677ba1a3c3540bf7b1cdb606e857233e0e"
    "61bc6649"
    "ffff001d"
    "01e36299";

static const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static const uint32_t kSha256IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t Sigma0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t Sigma1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t sigma0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t sigma1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (~x & z); }
static inline uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }

static void sha256_compress_host(uint32_t state[8], const uint32_t block_be[16]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = block_be[i];
    for (int i = 16; i < 64; ++i) {
        w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kSha256K[i] + w[i];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_single_host(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t state[8];
    memcpy(state, kSha256IV, sizeof(state));
    size_t offset = 0;
    while (offset + 64 <= len) {
        uint32_t blk[16];
        for (int i = 0; i < 16; ++i) {
            blk[i] = (uint32_t(data[offset + 4 * i]) << 24) |
                     (uint32_t(data[offset + 4 * i + 1]) << 16) |
                     (uint32_t(data[offset + 4 * i + 2]) << 8) |
                     uint32_t(data[offset + 4 * i + 3]);
        }
        sha256_compress_host(state, blk);
        offset += 64;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - offset;
    if (rem > 0) memcpy(tail, data + offset, rem);
    tail[rem] = 0x80u;
    size_t total_blocks = (rem + 9 <= 64) ? 1 : 2;
    uint64_t bit_len = uint64_t(len) * 8ull;
    size_t len_pos = total_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[len_pos + i] = uint8_t((bit_len >> (56 - 8 * i)) & 0xffu);
    }
    for (size_t b = 0; b < total_blocks; ++b) {
        uint32_t blk[16];
        for (int i = 0; i < 16; ++i) {
            blk[i] = (uint32_t(tail[b * 64 + 4 * i]) << 24) |
                     (uint32_t(tail[b * 64 + 4 * i + 1]) << 16) |
                     (uint32_t(tail[b * 64 + 4 * i + 2]) << 8) |
                     uint32_t(tail[b * 64 + 4 * i + 3]);
        }
        sha256_compress_host(state, blk);
    }
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = uint8_t((state[i] >> 24) & 0xffu);
        out[4 * i + 1] = uint8_t((state[i] >> 16) & 0xffu);
        out[4 * i + 2] = uint8_t((state[i] >> 8) & 0xffu);
        out[4 * i + 3] = uint8_t(state[i] & 0xffu);
    }
}

struct PreRolledHeader {
    uint32_t h0[8];
    uint32_t a3, b3, c3, d3, e3, f3, g3;
    uint32_t t1_base3;
    uint32_t t2_3;
    uint32_t version_idx;
    uint32_t version_u32;
    uint32_t pad0;
};

struct HitRecord {
    uint32_t version_idx;
    uint32_t nonce;
    uint32_t h2[8];
};

static constexpr uint32_t kMaxHitsGlobal = 4096;
static constexpr uint32_t kMaxHitsPerEngine = 256;

struct NaiveJobParams {
    uint8_t header_bytes[80];
    uint32_t base_nonce;
    uint32_t count;
    uint32_t version_idx;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
};

struct Retained1HParams {
    PreRolledHeader hdr;
    uint32_t w0, w1, w2;
    uint32_t base_nonce;
    uint32_t count;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
};

struct RetainedNHParams {
    PreRolledHeader hdrs[8];
    uint32_t w0, w1, w2;
    uint32_t w16, w17, c18, c19;
    uint32_t num_versions;
    uint32_t base_nonce;
    uint32_t count;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
};

struct SharedEpochTable {
    PreRolledHeader hdrs[8];
    uint32_t w0, w1, w2;
    uint32_t w16, w17, c18, c19;
    uint32_t num_versions;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
    uint32_t num_engines;
};

struct ParticleEngineState {
    uint32_t engine_id;
    uint32_t vessel_idx;
    uint32_t lease_start;
    uint32_t lease_len;
    uint32_t phase_stripes_lo[16];
    uint32_t phase_stripes_hi[16];
    uint32_t hit_count;
    uint32_t pad0;
    HitRecord hits[kMaxHitsPerEngine];
};

static const char* kMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

constant uint IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

inline uint rotr(uint x, uint n) {
    return rotate(x, 32u - n);
}

inline uint bswap32(uint x) {
    return ((x & 0x000000ffu) << 24) |
           ((x & 0x0000ff00u) << 8)  |
           ((x & 0x00ff0000u) >> 8)  |
           ((x & 0xff000000u) >> 24);
}

inline uint Sigma0(uint x) { return rotr(x, 2u) ^ rotr(x, 13u) ^ rotr(x, 22u); }
inline uint Sigma1(uint x) { return rotr(x, 6u) ^ rotr(x, 11u) ^ rotr(x, 25u); }
inline uint sigma0(uint x) { return rotr(x, 7u) ^ rotr(x, 18u) ^ (x >> 3u); }
inline uint sigma1(uint x) { return rotr(x, 17u) ^ rotr(x, 19u) ^ (x >> 10u); }
inline uint Ch(uint x, uint y, uint z) { return z ^ (x & (y ^ z)); }
inline uint Maj(uint x, uint y, uint z) { return (x & y) | (z & (x | y)); }

#define SHA256_ROUND(a, b, c, d, e, f, g, h, wk) do { \
    uint _t1 = (h) + Sigma1(e) + Ch((e), (f), (g)) + (wk); \
    uint _t2 = Sigma0(a) + Maj((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

#define SHA256_ROUND8(a, b, c, d, e, f, g, h, wk0, wk1, wk2, wk3, wk4, wk5, wk6, wk7) do { \
    SHA256_ROUND(a, b, c, d, e, f, g, h, wk0); \
    SHA256_ROUND(h, a, b, c, d, e, f, g, wk1); \
    SHA256_ROUND(g, h, a, b, c, d, e, f, wk2); \
    SHA256_ROUND(f, g, h, a, b, c, d, e, wk3); \
    SHA256_ROUND(e, f, g, h, a, b, c, d, wk4); \
    SHA256_ROUND(d, e, f, g, h, a, b, c, wk5); \
    SHA256_ROUND(c, d, e, f, g, h, a, b, wk6); \
    SHA256_ROUND(b, c, d, e, f, g, h, a, wk7); \
} while (0)

struct PreRolledHeader {
    uint h0[8];
    uint a3, b3, c3, d3, e3, f3, g3;
    uint t1_base3;
    uint t2_3;
    uint version_idx;
    uint version_u32;
    uint pad0;
};

struct HitRecord {
    uint version_idx;
    uint nonce;
    uint h2[8];
};

struct NaiveJobParams {
    uchar header_bytes[80];
    uint base_nonce;
    uint count;
    uint version_idx;
    uint max_word0_be;
    uint full_zero_words;
    uint rem_word_max;
};

struct Retained1HParams {
    PreRolledHeader hdr;
    uint w0, w1, w2;
    uint base_nonce;
    uint count;
    uint max_word0_be;
    uint full_zero_words;
    uint rem_word_max;
};

struct RetainedNHParams {
    PreRolledHeader hdrs[8];
    uint w0, w1, w2;
    uint w16, w17, c18, c19;
    uint num_versions;
    uint base_nonce;
    uint count;
    uint max_word0_be;
    uint full_zero_words;
    uint rem_word_max;
};

struct SharedEpochTable {
    PreRolledHeader hdrs[8];
    uint w0, w1, w2;
    uint w16, w17, c18, c19;
    uint num_versions;
    uint max_word0_be;
    uint full_zero_words;
    uint rem_word_max;
    uint num_engines;
};

struct ParticleEngineState {
    uint engine_id;
    uint vessel_idx;
    uint lease_start;
    uint lease_len;
    atomic_uint phase_stripes_lo[16];
    atomic_uint phase_stripes_hi[16];
    atomic_uint hit_count;
    uint pad0;
    HitRecord hits[256];
};

inline bool check_full_target(thread const uint h2[8], uint full_zero_words, uint rem_word_max) {
    for (uint i = 0; i < full_zero_words; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (full_zero_words < 8u) {
        if (bswap32(h2[7u - full_zero_words]) > rem_word_max) return false;
    }
    return true;
}

// 1. Baseline Naive SHA256d Kernel (full Block 1 + full Block 2 + full Second SHA-256)
kernel void kernel_naive_sha256d(
    constant NaiveJobParams& p [[buffer(0)]],
    device atomic_uint* hit_count [[buffer(1)]],
    device HitRecord* hits [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    uint nonce = p.base_nonce + gid;

    uchar raw[80];
    for (uint i = 0; i < 76; ++i) raw[i] = p.header_bytes[i];
    raw[76] = uchar(nonce & 0xffu);
    raw[77] = uchar((nonce >> 8u) & 0xffu);
    raw[78] = uchar((nonce >> 16u) & 0xffu);
    raw[79] = uchar((nonce >> 24u) & 0xffu);

    // Block 1 (bytes 0..63)
    uint w[64];
    for (uint i = 0; i < 16; ++i) {
        w[i] = (uint(raw[4u * i]) << 24u) |
               (uint(raw[4u * i + 1u]) << 16u) |
               (uint(raw[4u * i + 2u]) << 8u) |
               uint(raw[4u * i + 3u]);
    }
    for (uint i = 16; i < 64; ++i) {
        w[i] = sigma1(w[i - 2u]) + w[i - 7u] + sigma0(w[i - 15u]) + w[i - 16u];
    }
    uint a = IV[0], b = IV[1], c = IV[2], d = IV[3];
    uint e = IV[4], f = IV[5], g = IV[6], h = IV[7];
    for (uint i = 0; i < 64; ++i) {
        uint t1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + w[i];
        uint t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    uint h1[8];
    h1[0] = IV[0] + a; h1[1] = IV[1] + b; h1[2] = IV[2] + c; h1[3] = IV[3] + d;
    h1[4] = IV[4] + e; h1[5] = IV[5] + f; h1[6] = IV[6] + g; h1[7] = IV[7] + h;

    // Block 2 (bytes 64..79 + padding)
    for (uint i = 0; i < 4; ++i) {
        w[i] = (uint(raw[64u + 4u * i]) << 24u) |
               (uint(raw[64u + 4u * i + 1u]) << 16u) |
               (uint(raw[64u + 4u * i + 2u]) << 8u) |
               uint(raw[64u + 4u * i + 3u]);
    }
    w[4] = 0x80000000u;
    for (uint i = 5; i < 15; ++i) w[i] = 0u;
    w[15] = 640u;
    for (uint i = 16; i < 64; ++i) {
        w[i] = sigma1(w[i - 2u]) + w[i - 7u] + sigma0(w[i - 15u]) + w[i - 16u];
    }
    a = h1[0]; b = h1[1]; c = h1[2]; d = h1[3];
    e = h1[4]; f = h1[5]; g = h1[6]; h = h1[7];
    for (uint i = 0; i < 64; ++i) {
        uint t1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + w[i];
        uint t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h1[0] += a; h1[1] += b; h1[2] += c; h1[3] += d;
    h1[4] += e; h1[5] += f; h1[6] += g; h1[7] += h;

    // Second SHA-256 over 32-byte digest
    for (uint i = 0; i < 8; ++i) w[i] = h1[i];
    w[8] = 0x80000000u;
    for (uint i = 9; i < 15; ++i) w[i] = 0u;
    w[15] = 256u;
    for (uint i = 16; i < 64; ++i) {
        w[i] = sigma1(w[i - 2u]) + w[i - 7u] + sigma0(w[i - 15u]) + w[i - 16u];
    }
    a = IV[0]; b = IV[1]; c = IV[2]; d = IV[3];
    e = IV[4]; f = IV[5]; g = IV[6]; h = IV[7];
    for (uint i = 0; i < 64; ++i) {
        uint t1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + w[i];
        uint t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    uint h2[8];
    h2[0] = IV[0] + a; h2[1] = IV[1] + b; h2[2] = IV[2] + c; h2[3] = IV[3] + d;
    h2[4] = IV[4] + e; h2[5] = IV[5] + f; h2[6] = IV[6] + g; h2[7] = IV[7] + h;

    if (bswap32(h2[7]) <= p.max_word0_be && check_full_target(h2, p.full_zero_words, p.rem_word_max)) {
        uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
        if (slot < 4096u) {
            hits[slot].version_idx = p.version_idx;
            hits[slot].nonce = nonce;
            for (uint i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
        }
    }
}

// Helper: pruned second SHA-256 starting from mid1[0..7], exiting at round 60 on word 7 check
inline bool second_sha256_pruned(
    thread const uint mid1[8],
    uint max_word0_be,
    uint full_zero_words,
    uint rem_word_max,
    thread uint out_h2[8])
{
    uint s0 = mid1[0], s1 = mid1[1], s2 = mid1[2], s3 = mid1[3];
    uint s4 = mid1[4], s5 = mid1[5], s6 = mid1[6], s7 = mid1[7];
    uint s8 = 0x80000000u, s9 = 0u, s10 = 0u, s11 = 0u;
    uint s12 = 0u, s13 = 0u, s14 = 0u, s15 = 256u;

    uint a = IV[0], b = IV[1], c = IV[2], d = IV[3];
    uint e = IV[4], f = IV[5], g = IV[6], h = IV[7];

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        s0 + K[0], s1 + K[1], s2 + K[2], s3 + K[3],
        s4 + K[4], s5 + K[5], s6 + K[6], s7 + K[7]);
    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        0x5807aa98u, K[9], K[10], K[11],
        K[12], K[13], K[14], 0xc19bf274u);

    #define NEXT_S(w_im16, w_im15, w_im7, w_im2) \
        ((w_im16) = sigma1(w_im2) + (w_im7) + sigma0(w_im15) + (w_im16))

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + K[16],
        NEXT_S(s1, s2, s10, s15) + K[17],
        NEXT_S(s2, s3, s11, s0) + K[18],
        NEXT_S(s3, s4, s12, s1) + K[19],
        NEXT_S(s4, s5, s13, s2) + K[20],
        NEXT_S(s5, s6, s14, s3) + K[21],
        NEXT_S(s6, s7, s15, s4) + K[22],
        NEXT_S(s7, s8, s0, s5) + K[23]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s8, s9, s1, s6) + K[24],
        NEXT_S(s9, s10, s2, s7) + K[25],
        NEXT_S(s10, s11, s3, s8) + K[26],
        NEXT_S(s11, s12, s4, s9) + K[27],
        NEXT_S(s12, s13, s5, s10) + K[28],
        NEXT_S(s13, s14, s6, s11) + K[29],
        NEXT_S(s14, s15, s7, s12) + K[30],
        NEXT_S(s15, s0, s8, s13) + K[31]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + K[32],
        NEXT_S(s1, s2, s10, s15) + K[33],
        NEXT_S(s2, s3, s11, s0) + K[34],
        NEXT_S(s3, s4, s12, s1) + K[35],
        NEXT_S(s4, s5, s13, s2) + K[36],
        NEXT_S(s5, s6, s14, s3) + K[37],
        NEXT_S(s6, s7, s15, s4) + K[38],
        NEXT_S(s7, s8, s0, s5) + K[39]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s8, s9, s1, s6) + K[40],
        NEXT_S(s9, s10, s2, s7) + K[41],
        NEXT_S(s10, s11, s3, s8) + K[42],
        NEXT_S(s11, s12, s4, s9) + K[43],
        NEXT_S(s12, s13, s5, s10) + K[44],
        NEXT_S(s13, s14, s6, s11) + K[45],
        NEXT_S(s14, s15, s7, s12) + K[46],
        NEXT_S(s15, s0, s8, s13) + K[47]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + K[48],
        NEXT_S(s1, s2, s10, s15) + K[49],
        NEXT_S(s2, s3, s11, s0) + K[50],
        NEXT_S(s3, s4, s12, s1) + K[51],
        NEXT_S(s4, s5, s13, s2) + K[52],
        NEXT_S(s5, s6, s14, s3) + K[53],
        NEXT_S(s6, s7, s15, s4) + K[54],
        NEXT_S(s7, s8, s0, s5) + K[55]);

    // Rounds 56..60 (5 rounds -> new e after round 60 is final h after round 63!)
    SHA256_ROUND(a, b, c, d, e, f, g, h, NEXT_S(s8, s9, s1, s6) + K[56]);
    SHA256_ROUND(h, a, b, c, d, e, f, g, NEXT_S(s9, s10, s2, s7) + K[57]);
    SHA256_ROUND(g, h, a, b, c, d, e, f, NEXT_S(s10, s11, s3, s8) + K[58]);
    SHA256_ROUND(f, g, h, a, b, c, d, e, NEXT_S(s11, s12, s4, s9) + K[59]);
    SHA256_ROUND(e, f, g, h, a, b, c, d, NEXT_S(s12, s13, s5, s10) + K[60]);
    // Current register mapping after 5 rotated rounds:
    // (a_cur, b_cur, c_cur, d_cur, e_cur, f_cur, g_cur, h_cur) = (d, e, f, g, h, a, b, c)
    // Wait: let's verify!
    // Start of r56: (a,b,c,d,e,f,g,h)
    // After r56:    (h,a,b,c,d,e,f,g) -> e_57 is in `d`
    // After r57:    (g,h,a,b,c,d,e,f) -> e_58 is in `c`
    // After r58:    (f,g,h,a,b,c,d,e) -> e_59 is in `b`
    // After r59:    (e,f,g,h,a,b,c,d) -> e_60 is in `a`
    // After r60:    (d,e,f,g,h,a,b,c) -> e_61 is in `h`!
    uint final_h2_7 = IV[7] + h;
    if (bswap32(final_h2_7) > max_word0_be) {
        return false;
    }

    // Rare hit path: complete rounds 61..63 to recover full 256-bit H2[0..7]
    SHA256_ROUND(d, e, f, g, h, a, b, c, NEXT_S(s13, s14, s6, s11) + K[61]);
    SHA256_ROUND(c, d, e, f, g, h, a, b, NEXT_S(s14, s15, s7, s12) + K[62]);
    SHA256_ROUND(b, c, d, e, f, g, h, a, NEXT_S(s15, s0, s8, s13) + K[63]);

    #undef NEXT_S

    out_h2[0] = IV[0] + a;
    out_h2[1] = IV[1] + b;
    out_h2[2] = IV[2] + c;
    out_h2[3] = IV[3] + d;
    out_h2[4] = IV[4] + e;
    out_h2[5] = IV[5] + f;
    out_h2[6] = IV[6] + g;
    out_h2[7] = IV[7] + h;
    return check_full_target(out_h2, full_zero_words, rem_word_max);
}

// 2. Retained Midstate 1-Header Kernel (pre-rolled rounds 0..2, 1 header per kernel)
kernel void kernel_retained_1h(
    constant Retained1HParams& p [[buffer(0)]],
    device atomic_uint* hit_count [[buffer(1)]],
    device HitRecord* hits [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    uint nonce = p.base_nonce + gid;
    uint w3 = bswap32(nonce);

    uint w[64];
    w[0] = p.w0; w[1] = p.w1; w[2] = p.w2; w[3] = w3;
    w[4] = 0x80000000u;
    for (uint i = 5; i < 15; ++i) w[i] = 0u;
    w[15] = 640u;
    for (uint i = 16; i < 64; ++i) {
        w[i] = sigma1(w[i - 2u]) + w[i - 7u] + sigma0(w[i - 15u]) + w[i - 16u];
    }

    uint t1_3 = p.hdr.t1_base3 + w3;
    uint a = t1_3 + p.hdr.t2_3;
    uint b = p.hdr.a3;
    uint c = p.hdr.b3;
    uint d = p.hdr.c3;
    uint e = p.hdr.d3 + t1_3;
    uint f = p.hdr.e3;
    uint g = p.hdr.f3;
    uint h = p.hdr.g3;

    for (uint i = 4; i < 64; ++i) {
        uint t1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + w[i];
        uint t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    uint mid1[8];
    mid1[0] = p.hdr.h0[0] + a; mid1[1] = p.hdr.h0[1] + b;
    mid1[2] = p.hdr.h0[2] + c; mid1[3] = p.hdr.h0[3] + d;
    mid1[4] = p.hdr.h0[4] + e; mid1[5] = p.hdr.h0[5] + f;
    mid1[6] = p.hdr.h0[6] + g; mid1[7] = p.hdr.h0[7] + h;

    uint h2[8];
    if (second_sha256_pruned(mid1, p.max_word0_be, p.full_zero_words, p.rem_word_max, h2)) {
        uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
        if (slot < 4096u) {
            hits[slot].version_idx = p.hdr.version_idx;
            hits[slot].nonce = nonce;
            for (uint i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
        }
    }
}

// Helper macro to build the 46 nonce-dependent Block-2 WK words once in scalar registers
#define EXPAND_SHARED_BLOCK2_WK(w3, w16_c, w17_c, c18_c, c19_c) \
    uint w16 = (w16_c); \
    uint w17 = (w17_c); \
    uint w18 = (c18_c) + sigma0(w3); \
    uint w19 = (c19_c) + (w3); \
    uint w20 = 0x80000000u + sigma1(w18); \
    uint w21 = sigma1(w19); \
    uint w22 = sigma1(w20) + w15_640; \
    uint w23 = sigma1(w21) + w16; \
    uint w24 = sigma1(w22) + w17; \
    uint w25 = sigma1(w23) + w18; \
    uint w26 = sigma1(w24) + w19; \
    uint w27 = sigma1(w25) + w20; \
    uint w28 = sigma1(w26) + w21; \
    uint w29 = sigma1(w27) + w22; \
    uint w30 = sigma1(w28) + w23 + sigma0(w15_640); \
    uint w31 = sigma1(w29) + w24 + sigma0(w16) + w15_640; \
    uint w32 = sigma1(w30) + w25 + sigma0(w17) + w16; \
    uint w33 = sigma1(w31) + w26 + sigma0(w18) + w17; \
    uint w34 = sigma1(w32) + w27 + sigma0(w19) + w18; \
    uint w35 = sigma1(w33) + w28 + sigma0(w20) + w19; \
    uint w36 = sigma1(w34) + w29 + sigma0(w21) + w20; \
    uint w37 = sigma1(w35) + w30 + sigma0(w22) + w21; \
    uint w38 = sigma1(w36) + w31 + sigma0(w23) + w22; \
    uint w39 = sigma1(w37) + w32 + sigma0(w24) + w23; \
    uint w40 = sigma1(w38) + w33 + sigma0(w25) + w24; \
    uint w41 = sigma1(w39) + w34 + sigma0(w26) + w25; \
    uint w42 = sigma1(w40) + w35 + sigma0(w27) + w26; \
    uint w43 = sigma1(w41) + w36 + sigma0(w28) + w27; \
    uint w44 = sigma1(w42) + w37 + sigma0(w29) + w28; \
    uint w45 = sigma1(w43) + w38 + sigma0(w30) + w29; \
    uint w46 = sigma1(w44) + w39 + sigma0(w31) + w30; \
    uint w47 = sigma1(w45) + w40 + sigma0(w32) + w31; \
    uint w48 = sigma1(w46) + w41 + sigma0(w33) + w32; \
    uint w49 = sigma1(w47) + w42 + sigma0(w34) + w33; \
    uint w50 = sigma1(w48) + w43 + sigma0(w35) + w34; \
    uint w51 = sigma1(w49) + w44 + sigma0(w36) + w35; \
    uint w52 = sigma1(w50) + w45 + sigma0(w37) + w36; \
    uint w53 = sigma1(w51) + w46 + sigma0(w38) + w37; \
    uint w54 = sigma1(w52) + w47 + sigma0(w39) + w38; \
    uint w55 = sigma1(w53) + w48 + sigma0(w40) + w39; \
    uint w56 = sigma1(w54) + w49 + sigma0(w41) + w40; \
    uint w57 = sigma1(w55) + w50 + sigma0(w42) + w41; \
    uint w58 = sigma1(w56) + w51 + sigma0(w43) + w42; \
    uint w59 = sigma1(w57) + w52 + sigma0(w44) + w43; \
    uint w60 = sigma1(w58) + w53 + sigma0(w45) + w44; \
    uint w61 = sigma1(w59) + w54 + sigma0(w46) + w45; \
    uint w62 = sigma1(w60) + w55 + sigma0(w47) + w46; \
    uint w63 = sigma1(w61) + w56 + sigma0(w48) + w47

#define RUN_BLOCK2_ROUNDS_4_TO_63(a, b, c, d, e, f, g, h, wk16_add) do { \
    SHA256_ROUND(a, b, c, d, e, f, g, h, 0xb956c25bu); \
    SHA256_ROUND(h, a, b, c, d, e, f, g, K[5]); \
    SHA256_ROUND(g, h, a, b, c, d, e, f, K[6]); \
    SHA256_ROUND(f, g, h, a, b, c, d, e, K[7]); \
    SHA256_ROUND(e, f, g, h, a, b, c, d, K[8]); \
    SHA256_ROUND(d, e, f, g, h, a, b, c, K[9]); \
    SHA256_ROUND(c, d, e, f, g, h, a, b, K[10]); \
    SHA256_ROUND(b, c, d, e, f, g, h, a, K[11]); \
    SHA256_ROUND(a, b, c, d, e, f, g, h, K[12]); \
    SHA256_ROUND(h, a, b, c, d, e, f, g, K[13]); \
    SHA256_ROUND(g, h, a, b, c, d, e, f, K[14]); \
    SHA256_ROUND(f, g, h, a, b, c, d, e, 0xc19bf3f4u); \
    SHA256_ROUND(e, f, g, h, a, b, c, d, wk16_add(16)); \
    SHA256_ROUND(d, e, f, g, h, a, b, c, wk16_add(17)); \
    SHA256_ROUND(c, d, e, f, g, h, a, b, wk16_add(18)); \
    SHA256_ROUND(b, c, d, e, f, g, h, a, wk16_add(19)); \
    SHA256_ROUND8(a, b, c, d, e, f, g, h, \
        wk16_add(20), wk16_add(21), wk16_add(22), wk16_add(23), \
        wk16_add(24), wk16_add(25), wk16_add(26), wk16_add(27)); \
    SHA256_ROUND8(a, b, c, d, e, f, g, h, \
        wk16_add(28), wk16_add(29), wk16_add(30), wk16_add(31), \
        wk16_add(32), wk16_add(33), wk16_add(34), wk16_add(35)); \
    SHA256_ROUND8(a, b, c, d, e, f, g, h, \
        wk16_add(36), wk16_add(37), wk16_add(38), wk16_add(39), \
        wk16_add(40), wk16_add(41), wk16_add(42), wk16_add(43)); \
    SHA256_ROUND8(a, b, c, d, e, f, g, h, \
        wk16_add(44), wk16_add(45), wk16_add(46), wk16_add(47), \
        wk16_add(48), wk16_add(49), wk16_add(50), wk16_add(51)); \
    SHA256_ROUND8(a, b, c, d, e, f, g, h, \
        wk16_add(52), wk16_add(53), wk16_add(54), wk16_add(55), \
        wk16_add(56), wk16_add(57), wk16_add(58), wk16_add(59)); \
    SHA256_ROUND(a, b, c, d, e, f, g, h, wk16_add(60)); \
    SHA256_ROUND(h, a, b, c, d, e, f, g, wk16_add(61)); \
    SHA256_ROUND(g, h, a, b, c, d, e, f, wk16_add(62)); \
    SHA256_ROUND(f, g, h, a, b, c, d, e, wk16_add(63)); \
} while (0)

// 3. Retained Multi-Header Shared State + Lane Grouping (4 nonces/thread, threadsPerThreadgroup=256)
kernel void kernel_retained_nh(
    constant RetainedNHParams& p [[buffer(0)]],
    device atomic_uint* hit_count [[buffer(1)]],
    device HitRecord* hits [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint start_idx = gid * 4u;
    if (start_idx >= p.count) return;

    #pragma clang loop unroll(disable)
    for (uint lane = 0; lane < 4u; ++lane) {
        uint idx = start_idx + lane;
        if (idx >= p.count) break;
        uint nonce = p.base_nonce + idx;
        uint w3 = bswap32(nonce);

        uint w[64];
        w[0] = p.w0; w[1] = p.w1; w[2] = p.w2; w[3] = w3;
        w[4] = 0x80000000u;
        for (uint i = 5; i < 15; ++i) w[i] = 0u;
        w[15] = 640u;
        w[16] = p.w16; w[17] = p.w17;
        for (uint i = 18; i < 64; ++i) {
            w[i] = sigma1(w[i - 2u]) + w[i - 7u] + sigma0(w[i - 15u]) + w[i - 16u];
        }

        for (uint v = 0; v < p.num_versions; ++v) {
            constant PreRolledHeader& hdr = p.hdrs[v];
            uint t1_3 = hdr.t1_base3 + w3;
            uint a = t1_3 + hdr.t2_3;
            uint b = hdr.a3;
            uint c = hdr.b3;
            uint d = hdr.c3;
            uint e = hdr.d3 + t1_3;
            uint f = hdr.e3;
            uint g = hdr.f3;
            uint h = hdr.g3;

            for (uint i = 4; i < 64; ++i) {
                uint t1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + w[i];
                uint t2 = Sigma0(a) + Maj(a, b, c);
                h = g; g = f; f = e; e = d + t1;
                d = c; c = b; b = a; a = t1 + t2;
            }

            uint mid1[8];
            mid1[0] = hdr.h0[0] + a; mid1[1] = hdr.h0[1] + b;
            mid1[2] = hdr.h0[2] + c; mid1[3] = hdr.h0[3] + d;
            mid1[4] = hdr.h0[4] + e; mid1[5] = hdr.h0[5] + f;
            mid1[6] = hdr.h0[6] + g; mid1[7] = hdr.h0[7] + h;

            uint h2[8];
            if (second_sha256_pruned(mid1, p.max_word0_be, p.full_zero_words, p.rem_word_max, h2)) {
                uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
                if (slot < 4096u) {
                    hits[slot].version_idx = hdr.version_idx;
                    hits[slot].nonce = nonce;
                    for (uint i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
                }
            }
        }
    }
}

// Algebraic round-57..63 upper-half-pruned second SHA-256 for Virtual Particle Engine
inline bool second_sha256_particle_fast(
    thread const uint mid1[8],
    uint max_word0_be,
    uint full_zero_words,
    uint rem_word_max,
    thread uint out_h2[8])
{
    uint s0 = mid1[0], s1 = mid1[1], s2 = mid1[2], s3 = mid1[3];
    uint s4 = mid1[4], s5 = mid1[5], s6 = mid1[6], s7 = mid1[7];
    uint s8 = 0x80000000u, s9 = 0u, s10 = 0u, s11 = 0u;
    uint s12 = 0u, s13 = 0u, s14 = 0u, s15 = 256u;

    uint a = IV[0], b = IV[1], c = IV[2], d = IV[3];
    uint e = IV[4], f = IV[5], g = IV[6], h = IV[7];

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        s0 + K[0], s1 + K[1], s2 + K[2], s3 + K[3],
        s4 + K[4], s5 + K[5], s6 + K[6], s7 + K[7]);
    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        0x5807aa98u, K[9], K[10], K[11],
        K[12], K[13], K[14], 0xc19bf274u);

    #define NEXT_S(w_im16, w_im15, w_im7, w_im2) \
        ((w_im16) = sigma1(w_im2) + (w_im7) + sigma0(w_im15) + (w_im16))

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + K[16],
        NEXT_S(s1, s2, s10, s15) + K[17],
        NEXT_S(s2, s3, s11, s0) + K[18],
        NEXT_S(s3, s4, s12, s1) + K[19],
        NEXT_S(s4, s5, s13, s2) + K[20],
        NEXT_S(s5, s6, s14, s3) + K[21],
        NEXT_S(s6, s7, s15, s4) + K[22],
        NEXT_S(s7, s8, s0, s5) + K[23]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s8, s9, s1, s6) + K[24],
        NEXT_S(s9, s10, s2, s7) + K[25],
        NEXT_S(s10, s11, s3, s8) + K[26],
        NEXT_S(s11, s12, s4, s9) + K[27],
        NEXT_S(s12, s13, s5, s10) + K[28],
        NEXT_S(s13, s14, s6, s11) + K[29],
        NEXT_S(s14, s15, s7, s12) + K[30],
        NEXT_S(s15, s0, s8, s13) + K[31]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + K[32],
        NEXT_S(s1, s2, s10, s15) + K[33],
        NEXT_S(s2, s3, s11, s0) + K[34],
        NEXT_S(s3, s4, s12, s1) + K[35],
        NEXT_S(s4, s5, s13, s2) + K[36],
        NEXT_S(s5, s6, s14, s3) + K[37],
        NEXT_S(s6, s7, s15, s4) + K[38],
        NEXT_S(s7, s8, s0, s5) + K[39]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s8, s9, s1, s6) + K[40],
        NEXT_S(s9, s10, s2, s7) + K[41],
        NEXT_S(s10, s11, s3, s8) + K[42],
        NEXT_S(s11, s12, s4, s9) + K[43],
        NEXT_S(s12, s13, s5, s10) + K[44],
        NEXT_S(s13, s14, s6, s11) + K[45],
        NEXT_S(s14, s15, s7, s12) + K[46],
        NEXT_S(s15, s0, s8, s13) + K[47]);

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + K[48],
        NEXT_S(s1, s2, s10, s15) + K[49],
        NEXT_S(s2, s3, s11, s0) + K[50],
        NEXT_S(s3, s4, s12, s1) + K[51],
        NEXT_S(s4, s5, s13, s2) + K[52],
        NEXT_S(s5, s6, s14, s3) + K[53],
        NEXT_S(s6, s7, s15, s4) + K[54],
        NEXT_S(s7, s8, s0, s5) + K[55]);

    // Round 56 (full round; produces a_57 which becomes d_60)
    SHA256_ROUND(a, b, c, d, e, f, g, h, NEXT_S(s8, s9, s1, s6) + K[56]);
    // Current state at start of round 57 is (h, a, b, c, d, e, f, g)
    // Rounds 57..60 need ONLY t1 updates on the e-chain (Sigma0 + Maj skipped entirely!)
    uint wk57 = NEXT_S(s9, s10, s2, s7) + K[57];
    uint wk58 = NEXT_S(s10, s11, s3, s8) + K[58];
    uint wk59 = NEXT_S(s11, s12, s4, s9) + K[59];
    uint wk60 = NEXT_S(s12, s13, s5, s10) + K[60];

    uint e58 = c + (g + Sigma1(d) + Ch(d, e, f) + wk57);
    uint e59 = b + (f + Sigma1(e58) + Ch(e58, d, e) + wk58);
    uint e60 = a + (e + Sigma1(e59) + Ch(e59, e58, d) + wk59);
    uint e61 = h + (d + Sigma1(e60) + Ch(e60, e59, e58) + wk60);

    if (bswap32(IV[7] + e61) > max_word0_be) {
        return false;
    }

    // Rare qualifying candidate: complete full rounds 57..63 cleanly
    SHA256_ROUND(h, a, b, c, d, e, f, g, wk57);
    SHA256_ROUND(g, h, a, b, c, d, e, f, wk58);
    SHA256_ROUND(f, g, h, a, b, c, d, e, wk59);
    SHA256_ROUND(e, f, g, h, a, b, c, d, wk60);
    SHA256_ROUND(d, e, f, g, h, a, b, c, NEXT_S(s13, s14, s6, s11) + K[61]);
    SHA256_ROUND(c, d, e, f, g, h, a, b, NEXT_S(s14, s15, s7, s12) + K[62]);
    SHA256_ROUND(b, c, d, e, f, g, h, a, NEXT_S(s15, s0, s8, s13) + K[63]);
    #undef NEXT_S

    out_h2[0] = IV[0] + a; out_h2[1] = IV[1] + b;
    out_h2[2] = IV[2] + c; out_h2[3] = IV[3] + d;
    out_h2[4] = IV[4] + e; out_h2[5] = IV[5] + f;
    out_h2[6] = IV[6] + g; out_h2[7] = IV[7] + h;
    return check_full_target(out_h2, full_zero_words, rem_word_max);
}

// 4. Dedicated Softspace Particle Engine (Virtual Particle ASIC, 8 nonces/thread x N shared headers)
kernel void kernel_particle_engine_fused(
    device ParticleEngineState* engines [[buffer(0)]],
    constant SharedEpochTable& epoch [[buffer(1)]],
    uint2 gid2 [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    uint engine_id = gid2.y;
    if (engine_id >= epoch.num_engines) return;
    device ParticleEngineState& eng = engines[engine_id];

    uint start_idx = gid2.x * 8u;
    if (start_idx >= eng.lease_len) return;

    uint num_v = epoch.num_versions;
    uint base_nonce = eng.lease_start;
    uint max_w0 = epoch.max_word0_be;
    uint fz = epoch.full_zero_words;
    uint rw_max = epoch.rem_word_max;
    uint w16_c = epoch.w16, w17_c = epoch.w17, c18_c = epoch.c18, c19_c = epoch.c19;
    uint w15_640 = 640u;

    uint phase_lo = 0x9e3779b9u ^ (eng.vessel_idx * 0x85ebca6bu);
    uint phase_hi = 0xc2b2ae35u ^ (eng.engine_id * 0x27d4eb2fu);

    uint lane_limit = min(8u, eng.lease_len - start_idx);
    #pragma clang loop unroll(disable)
    for (uint lane = 0; lane < lane_limit; ++lane) {
        uint nonce = base_nonce + start_idx + lane;
        uint w3 = bswap32(nonce);

        EXPAND_SHARED_BLOCK2_WK(w3, w16_c, w17_c, c18_c, c19_c);

        #define WK_FOLDED(r) (w##r + K[r])
        #pragma clang loop unroll(disable)
        for (uint v = 0; v < num_v; ++v) {
            constant PreRolledHeader& hdr = epoch.hdrs[v];
            uint t1_3 = hdr.t1_base3 + w3;
            uint a = t1_3 + hdr.t2_3;
            uint b = hdr.a3;
            uint c = hdr.b3;
            uint d = hdr.c3;
            uint e = hdr.d3 + t1_3;
            uint f = hdr.e3;
            uint g = hdr.f3;
            uint h = hdr.g3;

            RUN_BLOCK2_ROUNDS_4_TO_63(a, b, c, d, e, f, g, h, WK_FOLDED);

            uint mid1[8];
            mid1[0] = hdr.h0[0] + e; mid1[1] = hdr.h0[1] + f;
            mid1[2] = hdr.h0[2] + g; mid1[3] = hdr.h0[3] + h;
            mid1[4] = hdr.h0[4] + a; mid1[5] = hdr.h0[5] + b;
            mid1[6] = hdr.h0[6] + c; mid1[7] = hdr.h0[7] + d;

            phase_lo ^= mid1[0];
            phase_hi ^= mid1[7];

            uint h2[8];
            if (second_sha256_particle_fast(mid1, max_w0, fz, rw_max, h2)) {
                uint slot = atomic_fetch_add_explicit(&eng.hit_count, 1u, memory_order_relaxed);
                if (slot < 256u) {
                    eng.hits[slot].version_idx = hdr.version_idx;
                    eng.hits[slot].nonce = nonce;
                    for (uint i = 0; i < 8; ++i) eng.hits[slot].h2[i] = h2[i];
                }
            }
        }
        #undef WK_FOLDED
    }

    uint red_lo = simd_xor(phase_lo);
    uint red_hi = simd_xor(phase_hi);
    if (simd_lane == 0u) {
        uint stripe = (simd_id ^ gid2.x) & 15u;
        atomic_fetch_xor_explicit(&eng.phase_stripes_lo[stripe], red_lo, memory_order_relaxed);
        atomic_fetch_xor_explicit(&eng.phase_stripes_hi[stripe], red_hi, memory_order_relaxed);
    }
}
)MSL";

static bool parse_hex_bytes(const std::string& hex, uint8_t* out, size_t expected_bytes) {
    if (hex.size() != expected_bytes * 2) return false;
    for (size_t i = 0; i < expected_bytes; ++i) {
        char c1 = hex[2 * i];
        char c2 = hex[2 * i + 1];
        auto hex_val = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int v1 = hex_val(c1), v2 = hex_val(c2);
        if (v1 < 0 || v2 < 0) return false;
        out[i] = uint8_t((v1 << 4) | v2);
    }
    return true;
}

static std::string bytes_to_hex(const uint8_t* data, size_t len) {
    static const char* lut = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out.push_back(lut[(data[i] >> 4) & 0xf]);
        out.push_back(lut[data[i] & 0xf]);
    }
    return out;
}

static PreRolledHeader build_prerolled_header(
    const uint8_t base_header[80],
    uint32_t version_idx,
    uint32_t version_u32,
    uint32_t& out_w0,
    uint32_t& out_w1,
    uint32_t& out_w2)
{
    uint8_t hdr[80];
    memcpy(hdr, base_header, 80);
    hdr[0] = uint8_t(version_u32 & 0xffu);
    hdr[1] = uint8_t((version_u32 >> 8) & 0xffu);
    hdr[2] = uint8_t((version_u32 >> 16) & 0xffu);
    hdr[3] = uint8_t((version_u32 >> 24) & 0xffu);

    uint32_t blk1[16];
    for (int i = 0; i < 16; ++i) {
        blk1[i] = (uint32_t(hdr[4 * i]) << 24) |
                  (uint32_t(hdr[4 * i + 1]) << 16) |
                  (uint32_t(hdr[4 * i + 2]) << 8) |
                  uint32_t(hdr[4 * i + 3]);
    }
    uint32_t h0[8];
    memcpy(h0, kSha256IV, sizeof(h0));
    sha256_compress_host(h0, blk1);

    out_w0 = (uint32_t(hdr[64]) << 24) | (uint32_t(hdr[65]) << 16) | (uint32_t(hdr[66]) << 8) | uint32_t(hdr[67]);
    out_w1 = (uint32_t(hdr[68]) << 24) | (uint32_t(hdr[69]) << 16) | (uint32_t(hdr[70]) << 8) | uint32_t(hdr[71]);
    out_w2 = (uint32_t(hdr[72]) << 24) | (uint32_t(hdr[73]) << 16) | (uint32_t(hdr[74]) << 8) | uint32_t(hdr[75]);

    uint32_t a = h0[0], b = h0[1], c = h0[2], d = h0[3];
    uint32_t e = h0[4], f = h0[5], g = h0[6], h = h0[7];
    uint32_t w_init[3] = {out_w0, out_w1, out_w2};
    for (int r = 0; r < 3; ++r) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kSha256K[r] + w_init[r];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    PreRolledHeader pr{};
    memcpy(pr.h0, h0, sizeof(h0));
    pr.a3 = a; pr.b3 = b; pr.c3 = c; pr.d3 = d;
    pr.e3 = e; pr.f3 = f; pr.g3 = g;
    pr.t1_base3 = h + Sigma1(e) + Ch(e, f, g) + kSha256K[3];
    pr.t2_3 = Sigma0(a) + Maj(a, b, c);
    pr.version_idx = version_idx;
    pr.version_u32 = version_u32;
    pr.pad0 = 0;
    return pr;
}

static double query_process_resident_mib() {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return double(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
}

static void compute_target_thresholds(
    uint32_t target_zeros,
    uint32_t& max_word0_be,
    uint32_t& full_zero_words,
    uint32_t& rem_word_max)
{
    if (target_zeros >= 256u) {
        max_word0_be = 0u;
        full_zero_words = 8u;
        rem_word_max = 0u;
        return;
    }
    if (target_zeros >= 32u) {
        max_word0_be = 0u;
    } else if (target_zeros == 0u) {
        max_word0_be = 0xffffffffu;
    } else {
        max_word0_be = uint32_t(0xffffffffull >> target_zeros);
    }
    full_zero_words = target_zeros / 32u;
    uint32_t rem_bits = target_zeros % 32u;
    rem_word_max = (rem_bits == 0u) ? 0xffffffffu : uint32_t(0xffffffffull >> rem_bits);
}

struct OutputHit {
    uint32_t version_idx;
    uint32_t version_u32;
    uint32_t nonce;
    std::string hash_be_hex;
    std::string header_hex;
};

static OutputHit format_hit(const uint8_t base_header[80], uint32_t v0, const HitRecord& rec) {
    uint32_t v_u32 = v0 + (rec.version_idx << 13);
    uint8_t hdr[80];
    memcpy(hdr, base_header, 80);
    hdr[0] = uint8_t(v_u32 & 0xffu);
    hdr[1] = uint8_t((v_u32 >> 8) & 0xffu);
    hdr[2] = uint8_t((v_u32 >> 16) & 0xffu);
    hdr[3] = uint8_t((v_u32 >> 24) & 0xffu);
    hdr[76] = uint8_t(rec.nonce & 0xffu);
    hdr[77] = uint8_t((rec.nonce >> 8) & 0xffu);
    hdr[78] = uint8_t((rec.nonce >> 16) & 0xffu);
    hdr[79] = uint8_t((rec.nonce >> 24) & 0xffu);

    uint8_t digest2[32];
    for (int i = 0; i < 8; ++i) {
        digest2[4 * i] = uint8_t((rec.h2[i] >> 24) & 0xffu);
        digest2[4 * i + 1] = uint8_t((rec.h2[i] >> 16) & 0xffu);
        digest2[4 * i + 2] = uint8_t((rec.h2[i] >> 8) & 0xffu);
        digest2[4 * i + 3] = uint8_t(rec.h2[i] & 0xffu);
    }
    uint8_t digest_be[32];
    for (int i = 0; i < 32; ++i) digest_be[i] = digest2[31 - i];

    OutputHit out;
    out.version_idx = rec.version_idx;
    out.version_u32 = v_u32;
    out.nonce = rec.nonce;
    out.hash_be_hex = bytes_to_hex(digest_be, 32);
    out.header_hex = bytes_to_hex(hdr, 80);
    return out;
}

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--mode naive|retained1h|retainednh|particle]"
              << " [--header-hex <160-hex>]"
              << " [--versions <1..8>]"
              << " [--base-nonce <uint32>]"
              << " [--count <uint32>]"
              << " [--engines <1..64>]"
              << " [--target-zeros <bits>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string mode = "particle";
        std::string header_hex = kDefaultBlock1HeaderHex;
        uint32_t versions = 5;
        uint32_t base_nonce = 2573300000u;
        uint32_t count = 4194304u;
        uint32_t engines = 1u;
        uint32_t target_zeros = 32u;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--mode" && i + 1 < argc) {
                mode = argv[++i];
            } else if (arg == "--header-hex" && i + 1 < argc) {
                header_hex = argv[++i];
            } else if (arg == "--versions" && i + 1 < argc) {
                versions = uint32_t(std::stoul(argv[++i]));
            } else if (arg == "--base-nonce" && i + 1 < argc) {
                base_nonce = uint32_t(std::stoul(argv[++i]));
            } else if (arg == "--count" && i + 1 < argc) {
                count = uint32_t(std::stoul(argv[++i]));
            } else if (arg == "--engines" && i + 1 < argc) {
                engines = uint32_t(std::stoul(argv[++i]));
            } else if (arg == "--target-zeros" && i + 1 < argc) {
                target_zeros = uint32_t(std::stoul(argv[++i]));
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_usage(argv[0]);
                return 2;
            }
        }

        if (mode != "naive" && mode != "retained1h" && mode != "retainednh" && mode != "particle") {
            std::cerr << "Invalid --mode: " << mode << "\n";
            return 2;
        }
        if (versions < 1u || versions > 8u) {
            std::cerr << "--versions must be in 1..8\n";
            return 2;
        }
        if (engines < 1u || engines > 64u) {
            std::cerr << "--engines must be in 1..64\n";
            return 2;
        }
        uint8_t base_header[80];
        if (!parse_hex_bytes(header_hex, base_header, 80)) {
            std::cerr << "--header-hex must be exactly 160 hex chars (80 bytes)\n";
            return 2;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "No Metal GPU device available\n";
            return 1;
        }

        NSError* error = nil;
        MTLCompileOptions* compileOpts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kMetalShaderSource]
                                                      options:compileOpts
                                                        error:&error];
        if (!library) {
            std::cerr << "Metal shader compile error: "
                      << (error ? [[error localizedDescription] UTF8String] : "unknown") << "\n";
            return 1;
        }

        NSString* fnName = nil;
        if (mode == "naive") fnName = @"kernel_naive_sha256d";
        else if (mode == "retained1h") fnName = @"kernel_retained_1h";
        else if (mode == "retainednh") fnName = @"kernel_retained_nh";
        else fnName = @"kernel_particle_engine_fused";

        id<MTLFunction> fn = [library newFunctionWithName:fnName];
        if (!fn) {
            std::cerr << "Metal kernel function not found\n";
            return 1;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pso) {
            std::cerr << "Failed to create Metal pipeline state: "
                      << (error ? [[error localizedDescription] UTF8String] : "unknown") << "\n";
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        uint32_t v0 = uint32_t(base_header[0]) |
                      (uint32_t(base_header[1]) << 8) |
                      (uint32_t(base_header[2]) << 16) |
                      (uint32_t(base_header[3]) << 24);

        uint32_t w0 = 0, w1 = 0, w2 = 0;
        PreRolledHeader hdrs[8];
        for (uint32_t v = 0; v < versions; ++v) {
            uint32_t vk = v0 + (v << 13);
            hdrs[v] = build_prerolled_header(base_header, v, vk, w0, w1, w2);
        }

        uint32_t w16 = sigma1(0u) + 0u + sigma0(w1) + w0;
        uint32_t w17 = sigma1(640u) + 0u + sigma0(w2) + w1;
        uint32_t c18 = sigma1(w16) + w2;
        uint32_t c19 = sigma1(w17) + sigma0(0x80000000u);

        uint32_t max_word0_be = 0, full_zero_words = 0, rem_word_max = 0;
        compute_target_thresholds(target_zeros, max_word0_be, full_zero_words, rem_word_max);

        auto wall_t0 = std::chrono::steady_clock::now();

        std::vector<HitRecord> raw_hits;
        std::string phase_digest_hex(64, '0');
        double kernel_ms = 0.0;

        if (mode == "particle") {
            SharedEpochTable epochTbl{};
            for (uint32_t v = 0; v < versions; ++v) epochTbl.hdrs[v] = hdrs[v];
            epochTbl.w0 = w0; epochTbl.w1 = w1; epochTbl.w2 = w2;
            epochTbl.w16 = w16; epochTbl.w17 = w17;
            epochTbl.c18 = c18; epochTbl.c19 = c19;
            epochTbl.num_versions = versions;
            epochTbl.max_word0_be = max_word0_be;
            epochTbl.full_zero_words = full_zero_words;
            epochTbl.rem_word_max = rem_word_max;
            epochTbl.num_engines = engines;

            size_t state_bytes = size_t(engines) * sizeof(ParticleEngineState);
            id<MTLBuffer> engBuf = [device newBufferWithLength:state_bytes options:MTLResourceStorageModeShared];
            auto* engPtr = static_cast<ParticleEngineState*>([engBuf contents]);
            memset(engPtr, 0, state_bytes);

            uint32_t max_lease_len = 0;
            for (uint32_t e = 0; e < engines; ++e) {
                uint64_t s_off = (uint64_t(count) * e) / engines;
                uint64_t e_off = (uint64_t(count) * (e + 1)) / engines;
                uint32_t l_len = uint32_t(e_off - s_off);
                if (l_len > max_lease_len) max_lease_len = l_len;

                engPtr[e].engine_id = e;
                engPtr[e].vessel_idx = e % 12u;
                engPtr[e].lease_start = base_nonce + uint32_t(s_off);
                engPtr[e].lease_len = l_len;
                engPtr[e].phase_stripes_lo[0] = 0x6a09e667u ^ e;
                engPtr[e].phase_stripes_hi[0] = 0xbb67ae85u ^ (e * 1315423911u);
                engPtr[e].hit_count = 0u;
            }

            id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:engBuf offset:0 atIndex:0];
            [enc setBytes:&epochTbl length:sizeof(epochTbl) atIndex:1];

            uint32_t threads_x = (max_lease_len + 7u) / 8u;
            if (threads_x == 0u) threads_x = 1u;
            uint32_t tg_x = 256u;
            uint32_t grid_x = ((threads_x + tg_x - 1u) / tg_x) * tg_x;
            [enc dispatchThreads:MTLSizeMake(grid_x, engines, 1)
           threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
            [enc endEncoding];

            auto gpu_host_t0 = std::chrono::steady_clock::now();
            [cmdBuf commit];
            [cmdBuf waitUntilCompleted];
            auto gpu_host_t1 = std::chrono::steady_clock::now();

            double gpu_start = cmdBuf.GPUStartTime;
            double gpu_end = cmdBuf.GPUEndTime;
            if (gpu_end > gpu_start && gpu_start > 0.0) {
                kernel_ms = (gpu_end - gpu_start) * 1000.0;
            } else {
                kernel_ms = std::chrono::duration<double, std::milli>(gpu_host_t1 - gpu_host_t0).count();
            }

            std::vector<uint8_t> phase_transcript;
            phase_transcript.reserve(engines * 24);
            auto push_u32_be = [&](uint32_t x) {
                phase_transcript.push_back(uint8_t((x >> 24) & 0xffu));
                phase_transcript.push_back(uint8_t((x >> 16) & 0xffu));
                phase_transcript.push_back(uint8_t((x >> 8) & 0xffu));
                phase_transcript.push_back(uint8_t(x & 0xffu));
            };
            for (uint32_t e = 0; e < engines; ++e) {
                uint32_t p_lo = 0u, p_hi = 0u;
                for (int s = 0; s < 16; ++s) {
                    p_lo ^= engPtr[e].phase_stripes_lo[s];
                    p_hi ^= engPtr[e].phase_stripes_hi[s];
                }
                push_u32_be(engPtr[e].engine_id);
                push_u32_be(engPtr[e].vessel_idx);
                push_u32_be(engPtr[e].lease_start);
                push_u32_be(engPtr[e].lease_len);
                push_u32_be(p_lo);
                push_u32_be(p_hi);
                uint32_t hc = std::min<uint32_t>(engPtr[e].hit_count, kMaxHitsPerEngine);
                for (uint32_t k = 0; k < hc; ++k) {
                    raw_hits.push_back(engPtr[e].hits[k]);
                }
            }
            uint8_t phase_digest[32];
            sha256_single_host(phase_transcript.data(), phase_transcript.size(), phase_digest);
            phase_digest_hex = bytes_to_hex(phase_digest, 32);
        } else {
            id<MTLBuffer> hitCountBuf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> hitsBuf = [device newBufferWithLength:sizeof(HitRecord) * kMaxHitsGlobal options:MTLResourceStorageModeShared];
            *static_cast<uint32_t*>([hitCountBuf contents]) = 0u;

            id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
            [enc setComputePipelineState:pso];

            if (mode == "naive") {
                for (uint32_t v = 0; v < versions; ++v) {
                    NaiveJobParams jp{};
                    memcpy(jp.header_bytes, base_header, 80);
                    uint32_t vk = v0 + (v << 13);
                    jp.header_bytes[0] = uint8_t(vk & 0xffu);
                    jp.header_bytes[1] = uint8_t((vk >> 8) & 0xffu);
                    jp.header_bytes[2] = uint8_t((vk >> 16) & 0xffu);
                    jp.header_bytes[3] = uint8_t((vk >> 24) & 0xffu);
                    jp.base_nonce = base_nonce;
                    jp.count = count;
                    jp.version_idx = v;
                    jp.max_word0_be = max_word0_be;
                    jp.full_zero_words = full_zero_words;
                    jp.rem_word_max = rem_word_max;

                    [enc setBytes:&jp length:sizeof(jp) atIndex:0];
                    [enc setBuffer:hitCountBuf offset:0 atIndex:1];
                    [enc setBuffer:hitsBuf offset:0 atIndex:2];
                    uint32_t tg = 256u;
                    uint32_t grid = ((count + tg - 1u) / tg) * tg;
                    if (grid == 0u) grid = tg;
                    [enc dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
            } else if (mode == "retained1h") {
                for (uint32_t v = 0; v < versions; ++v) {
                    Retained1HParams rp{};
                    rp.hdr = hdrs[v];
                    rp.w0 = w0; rp.w1 = w1; rp.w2 = w2;
                    rp.base_nonce = base_nonce;
                    rp.count = count;
                    rp.max_word0_be = max_word0_be;
                    rp.full_zero_words = full_zero_words;
                    rp.rem_word_max = rem_word_max;

                    [enc setBytes:&rp length:sizeof(rp) atIndex:0];
                    [enc setBuffer:hitCountBuf offset:0 atIndex:1];
                    [enc setBuffer:hitsBuf offset:0 atIndex:2];
                    uint32_t tg = 256u;
                    uint32_t grid = ((count + tg - 1u) / tg) * tg;
                    if (grid == 0u) grid = tg;
                    [enc dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
            } else if (mode == "retainednh") {
                RetainedNHParams mp{};
                for (uint32_t v = 0; v < versions; ++v) mp.hdrs[v] = hdrs[v];
                mp.w0 = w0; mp.w1 = w1; mp.w2 = w2;
                mp.w16 = w16; mp.w17 = w17; mp.c18 = c18; mp.c19 = c19;
                mp.num_versions = versions;
                mp.base_nonce = base_nonce;
                mp.count = count;
                mp.max_word0_be = max_word0_be;
                mp.full_zero_words = full_zero_words;
                mp.rem_word_max = rem_word_max;

                [enc setBytes:&mp length:sizeof(mp) atIndex:0];
                [enc setBuffer:hitCountBuf offset:0 atIndex:1];
                [enc setBuffer:hitsBuf offset:0 atIndex:2];
                uint32_t threads_x = (count + 3u) / 4u;
                uint32_t tg = 256u;
                uint32_t grid = ((threads_x + tg - 1u) / tg) * tg;
                if (grid == 0u) grid = tg;
                [enc dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }

            [enc endEncoding];
            auto gpu_host_t0 = std::chrono::steady_clock::now();
            [cmdBuf commit];
            [cmdBuf waitUntilCompleted];
            auto gpu_host_t1 = std::chrono::steady_clock::now();

            double gpu_start = cmdBuf.GPUStartTime;
            double gpu_end = cmdBuf.GPUEndTime;
            if (gpu_end > gpu_start && gpu_start > 0.0) {
                kernel_ms = (gpu_end - gpu_start) * 1000.0;
            } else {
                kernel_ms = std::chrono::duration<double, std::milli>(gpu_host_t1 - gpu_host_t0).count();
            }

            uint32_t hc = std::min<uint32_t>(*static_cast<uint32_t*>([hitCountBuf contents]), kMaxHitsGlobal);
            auto* hPtr = static_cast<HitRecord*>([hitsBuf contents]);
            for (uint32_t k = 0; k < hc; ++k) raw_hits.push_back(hPtr[k]);

            uint8_t digest[32];
            sha256_single_host(base_header, 80, digest);
            phase_digest_hex = bytes_to_hex(digest, 32);
        }

        auto wall_t1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

        std::vector<OutputHit> hits;
        hits.reserve(raw_hits.size());
        for (const auto& rh : raw_hits) {
            hits.push_back(format_hit(base_header, v0, rh));
        }
        std::sort(hits.begin(), hits.end(), [](const OutputHit& a, const OutputHit& b) {
            if (a.version_idx != b.version_idx) return a.version_idx < b.version_idx;
            return a.nonce < b.nonce;
        });

        uint64_t total_candidates = uint64_t(versions) * uint64_t(count);
        double mh_per_s = (kernel_ms > 0.0) ? (double(total_candidates) / 1e6) / (kernel_ms / 1000.0) : 0.0;
        double resident_mib = query_process_resident_mib();
        std::string device_name = [[device name] UTF8String];

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "{\n";
        std::cout << "  \"device\": \"" << device_name << "\",\n";
        std::cout << "  \"mode\": \"" << mode << "\",\n";
        std::cout << "  \"versions\": " << versions << ",\n";
        std::cout << "  \"engines\": " << engines << ",\n";
        std::cout << "  \"base_nonce\": " << base_nonce << ",\n";
        std::cout << "  \"count\": " << count << ",\n";
        std::cout << "  \"target_zeros\": " << target_zeros << ",\n";
        std::cout << "  \"total_candidates\": " << total_candidates << ",\n";
        std::cout << "  \"kernel_ms\": " << kernel_ms << ",\n";
        std::cout << "  \"wall_ms\": " << wall_ms << ",\n";
        std::cout << "  \"mh_per_s\": " << mh_per_s << ",\n";
        std::cout << "  \"resident_mib\": " << resident_mib << ",\n";
        std::cout << "  \"particle_phase_digest\": \"" << phase_digest_hex << "\",\n";
        std::cout << "  \"hits\": [";
        for (size_t i = 0; i < hits.size(); ++i) {
            char vhex[16];
            snprintf(vhex, sizeof(vhex), "%08x", hits[i].version_u32);
            std::cout << (i == 0 ? "\n" : ",\n");
            std::cout << "    {\"version_idx\": " << hits[i].version_idx
                      << ", \"version_hex\": \"" << vhex << "\""
                      << ", \"nonce\": " << hits[i].nonce
                      << ", \"hash_be_hex\": \"" << hits[i].hash_be_hex << "\""
                      << ", \"header_hex\": \"" << hits[i].header_hex << "\"}";
        }
        if (!hits.empty()) std::cout << "\n  ";
        std::cout << "]\n}\n";
        return 0;
    }
}
