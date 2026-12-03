// pa_cuda_engine.cu
// Matching 4-kernel NVIDIA CUDA SHA256d engine for particleaccelerator.
// Build: nvcc -std=c++17 -O3 src/pa_cuda_engine.cu -o bin/pa_cuda_engine

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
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

static const uint32_t kHostK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static const uint32_t kHostIV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

__constant__ uint32_t c_K[64];
__constant__ uint32_t c_IV[8];

__host__ __device__ inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

__host__ __device__ inline uint32_t bswap32(uint32_t x) {
    return ((x & 0x000000ffu) << 24) |
           ((x & 0x0000ff00u) << 8)  |
           ((x & 0x00ff0000u) >> 8)  |
           ((x & 0xff000000u) >> 24);
}

__host__ __device__ inline uint32_t Sigma0(uint32_t x) { return rotr32(x, 2u) ^ rotr32(x, 13u) ^ rotr32(x, 22u); }
__host__ __device__ inline uint32_t Sigma1(uint32_t x) { return rotr32(x, 6u) ^ rotr32(x, 11u) ^ rotr32(x, 25u); }
__host__ __device__ inline uint32_t sigma0(uint32_t x) { return rotr32(x, 7u) ^ rotr32(x, 18u) ^ (x >> 3u); }
__host__ __device__ inline uint32_t sigma1(uint32_t x) { return rotr32(x, 17u) ^ rotr32(x, 19u) ^ (x >> 10u); }
__host__ __device__ inline uint32_t Ch(uint32_t x, uint32_t y, uint32_t z) { return z ^ (x & (y ^ z)); }
__host__ __device__ inline uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (z & (x | y)); }

#define SHA256_ROUND(a, b, c, d, e, f, g, h, wk) do { \
    uint32_t _t1 = (h) + Sigma1(e) + Ch((e), (f), (g)) + (wk); \
    uint32_t _t2 = Sigma0(a) + Maj((a), (b), (c)); \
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
    uint32_t phase_acc_lo;
    uint32_t phase_acc_hi;
    uint32_t hit_count;
    uint32_t pad0;
    HitRecord hits[kMaxHitsPerEngine];
};

__constant__ SharedEpochTable c_epoch;

__device__ inline bool check_full_target(const uint32_t h2[8], uint32_t full_zero_words, uint32_t rem_word_max) {
    for (uint32_t i = 0; i < full_zero_words; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (full_zero_words < 8u) {
        if (bswap32(h2[7u - full_zero_words]) > rem_word_max) return false;
    }
    return true;
}

__device__ inline bool second_sha256_pruned_cuda(
    const uint32_t mid1[8],
    uint32_t max_word0_be,
    uint32_t full_zero_words,
    uint32_t rem_word_max,
    uint32_t out_h2[8])
{
    uint32_t s0 = mid1[0], s1 = mid1[1], s2 = mid1[2], s3 = mid1[3];
    uint32_t s4 = mid1[4], s5 = mid1[5], s6 = mid1[6], s7 = mid1[7];
    uint32_t s8 = 0x80000000u, s9 = 0u, s10 = 0u, s11 = 0u;
    uint32_t s12 = 0u, s13 = 0u, s14 = 0u, s15 = 256u;

    uint32_t a = c_IV[0], b = c_IV[1], c = c_IV[2], d = c_IV[3];
    uint32_t e = c_IV[4], f = c_IV[5], g = c_IV[6], h = c_IV[7];

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        s0 + c_K[0], s1 + c_K[1], s2 + c_K[2], s3 + c_K[3],
        s4 + c_K[4], s5 + c_K[5], s6 + c_K[6], s7 + c_K[7]);
    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        0x5807aa98u, c_K[9], c_K[10], c_K[11],
        c_K[12], c_K[13], c_K[14], 0xc19bf274u);

    #define NEXT_S(w_im16, w_im15, w_im7, w_im2) \
        ((w_im16) = sigma1(w_im2) + (w_im7) + sigma0(w_im15) + (w_im16))

    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + c_K[16], NEXT_S(s1, s2, s10, s15) + c_K[17],
        NEXT_S(s2, s3, s11, s0) + c_K[18], NEXT_S(s3, s4, s12, s1) + c_K[19],
        NEXT_S(s4, s5, s13, s2) + c_K[20], NEXT_S(s5, s6, s14, s3) + c_K[21],
        NEXT_S(s6, s7, s15, s4) + c_K[22], NEXT_S(s7, s8, s0, s5) + c_K[23]);
    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s8, s9, s1, s6) + c_K[24], NEXT_S(s9, s10, s2, s7) + c_K[25],
        NEXT_S(s10, s11, s3, s8) + c_K[26], NEXT_S(s11, s12, s4, s9) + c_K[27],
        NEXT_S(s12, s13, s5, s10) + c_K[28], NEXT_S(s13, s14, s6, s11) + c_K[29],
        NEXT_S(s14, s15, s7, s12) + c_K[30], NEXT_S(s15, s0, s8, s13) + c_K[31]);
    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + c_K[32], NEXT_S(s1, s2, s10, s15) + c_K[33],
        NEXT_S(s2, s3, s11, s0) + c_K[34], NEXT_S(s3, s4, s12, s1) + c_K[35],
        NEXT_S(s4, s5, s13, s2) + c_K[36], NEXT_S(s5, s6, s14, s3) + c_K[37],
        NEXT_S(s6, s7, s15, s4) + c_K[38], NEXT_S(s7, s8, s0, s5) + c_K[39]);
    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s8, s9, s1, s6) + c_K[40], NEXT_S(s9, s10, s2, s7) + c_K[41],
        NEXT_S(s10, s11, s3, s8) + c_K[42], NEXT_S(s11, s12, s4, s9) + c_K[43],
        NEXT_S(s12, s13, s5, s10) + c_K[44], NEXT_S(s13, s14, s6, s11) + c_K[45],
        NEXT_S(s14, s15, s7, s12) + c_K[46], NEXT_S(s15, s0, s8, s13) + c_K[47]);
    SHA256_ROUND8(a, b, c, d, e, f, g, h,
        NEXT_S(s0, s1, s9, s14) + c_K[48], NEXT_S(s1, s2, s10, s15) + c_K[49],
        NEXT_S(s2, s3, s11, s0) + c_K[50], NEXT_S(s3, s4, s12, s1) + c_K[51],
        NEXT_S(s4, s5, s13, s2) + c_K[52], NEXT_S(s5, s6, s14, s3) + c_K[53],
        NEXT_S(s6, s7, s15, s4) + c_K[54], NEXT_S(s7, s8, s0, s5) + c_K[55]);

    SHA256_ROUND(a, b, c, d, e, f, g, h, NEXT_S(s8, s9, s1, s6) + c_K[56]);
    SHA256_ROUND(h, a, b, c, d, e, f, g, NEXT_S(s9, s10, s2, s7) + c_K[57]);
    SHA256_ROUND(g, h, a, b, c, d, e, f, NEXT_S(s10, s11, s3, s8) + c_K[58]);
    SHA256_ROUND(f, g, h, a, b, c, d, e, NEXT_S(s11, s12, s4, s9) + c_K[59]);
    SHA256_ROUND(e, f, g, h, a, b, c, d, NEXT_S(s12, s13, s5, s10) + c_K[60]);

    uint32_t final_h2_7 = c_IV[7] + h;
    if (bswap32(final_h2_7) > max_word0_be) return false;

    SHA256_ROUND(d, e, f, g, h, a, b, c, NEXT_S(s13, s14, s6, s11) + c_K[61]);
    SHA256_ROUND(c, d, e, f, g, h, a, b, NEXT_S(s14, s15, s7, s12) + c_K[62]);
    SHA256_ROUND(b, c, d, e, f, g, h, a, NEXT_S(s15, s0, s8, s13) + c_K[63]);
    #undef NEXT_S

    out_h2[0] = c_IV[0] + a; out_h2[1] = c_IV[1] + b;
    out_h2[2] = c_IV[2] + c; out_h2[3] = c_IV[3] + d;
    out_h2[4] = c_IV[4] + e; out_h2[5] = c_IV[5] + f;
    out_h2[6] = c_IV[6] + g; out_h2[7] = c_IV[7] + h;
    return check_full_target(out_h2, full_zero_words, rem_word_max);
}

__global__ void kernel_naive_sha256d(NaiveJobParams p, uint32_t* hit_count, HitRecord* hits) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) return;
    uint32_t nonce = p.base_nonce + gid;

    uint8_t raw[80];
    for (int i = 0; i < 76; ++i) raw[i] = p.header_bytes[i];
    raw[76] = uint8_t(nonce & 0xffu);
    raw[77] = uint8_t((nonce >> 8u) & 0xffu);
    raw[78] = uint8_t((nonce >> 16u) & 0xffu);
    raw[79] = uint8_t((nonce >> 24u) & 0xffu);

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(raw[4 * i]) << 24u) | (uint32_t(raw[4 * i + 1]) << 16u) |
               (uint32_t(raw[4 * i + 2]) << 8u) | uint32_t(raw[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];

    uint32_t a = c_IV[0], b = c_IV[1], c = c_IV[2], d = c_IV[3];
    uint32_t e = c_IV[4], f = c_IV[5], g = c_IV[6], h = c_IV[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + c_K[i] + w[i];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    uint32_t h1[8] = {c_IV[0] + a, c_IV[1] + b, c_IV[2] + c, c_IV[3] + d,
                      c_IV[4] + e, c_IV[5] + f, c_IV[6] + g, c_IV[7] + h};

    for (int i = 0; i < 4; ++i) {
        w[i] = (uint32_t(raw[64 + 4 * i]) << 24u) | (uint32_t(raw[64 + 4 * i + 1]) << 16u) |
               (uint32_t(raw[64 + 4 * i + 2]) << 8u) | uint32_t(raw[64 + 4 * i + 3]);
    }
    w[4] = 0x80000000u;
    for (int i = 5; i < 15; ++i) w[i] = 0u;
    w[15] = 640u;
    for (int i = 16; i < 64; ++i) w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];

    a = h1[0]; b = h1[1]; c = h1[2]; d = h1[3];
    e = h1[4]; f = h1[5]; g = h1[6]; h = h1[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + c_K[i] + w[i];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    for (int i = 0; i < 8; ++i) w[i] = h1[i];
    w[0] += a; w[1] += b; w[2] += c; w[3] += d;
    w[4] += e; w[5] += f; w[6] += g; w[7] += h;
    w[8] = 0x80000000u;
    for (int i = 9; i < 15; ++i) w[i] = 0u;
    w[15] = 256u;
    for (int i = 16; i < 64; ++i) w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];

    a = c_IV[0]; b = c_IV[1]; c = c_IV[2]; d = c_IV[3];
    e = c_IV[4]; f = c_IV[5]; g = c_IV[6]; h = c_IV[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + c_K[i] + w[i];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    uint32_t h2[8] = {c_IV[0] + a, c_IV[1] + b, c_IV[2] + c, c_IV[3] + d,
                      c_IV[4] + e, c_IV[5] + f, c_IV[6] + g, c_IV[7] + h};

    if (bswap32(h2[7]) <= p.max_word0_be && check_full_target(h2, p.full_zero_words, p.rem_word_max)) {
        uint32_t slot = atomicAdd(hit_count, 1u);
        if (slot < kMaxHitsGlobal) {
            hits[slot].version_idx = p.version_idx;
            hits[slot].nonce = nonce;
            for (int i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
        }
    }
}

__global__ void kernel_retained_1h(Retained1HParams p, uint32_t* hit_count, HitRecord* hits) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) return;
    uint32_t nonce = p.base_nonce + gid;
    uint32_t w3 = bswap32(nonce);

    uint32_t w[64];
    w[0] = p.w0; w[1] = p.w1; w[2] = p.w2; w[3] = w3;
    w[4] = 0x80000000u;
    for (int i = 5; i < 15; ++i) w[i] = 0u;
    w[15] = 640u;
    for (int i = 16; i < 64; ++i) w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];

    uint32_t t1_3 = p.hdr.t1_base3 + w3;
    uint32_t a = t1_3 + p.hdr.t2_3, b = p.hdr.a3, c = p.hdr.b3, d = p.hdr.c3;
    uint32_t e = p.hdr.d3 + t1_3, f = p.hdr.e3, g = p.hdr.f3, h = p.hdr.g3;
    for (int i = 4; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + c_K[i] + w[i];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    uint32_t mid1[8] = {p.hdr.h0[0] + a, p.hdr.h0[1] + b, p.hdr.h0[2] + c, p.hdr.h0[3] + d,
                        p.hdr.h0[4] + e, p.hdr.h0[5] + f, p.hdr.h0[6] + g, p.hdr.h0[7] + h};
    uint32_t h2[8];
    if (second_sha256_pruned_cuda(mid1, p.max_word0_be, p.full_zero_words, p.rem_word_max, h2)) {
        uint32_t slot = atomicAdd(hit_count, 1u);
        if (slot < kMaxHitsGlobal) {
            hits[slot].version_idx = p.hdr.version_idx;
            hits[slot].nonce = nonce;
            for (int i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
        }
    }
}

__global__ void kernel_retained_nh(RetainedNHParams p, uint32_t* hit_count, HitRecord* hits) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t start_idx = gid * 4u;
    if (start_idx >= p.count) return;

    for (uint32_t lane = 0; lane < 4u; ++lane) {
        uint32_t idx = start_idx + lane;
        if (idx >= p.count) break;
        uint32_t nonce = p.base_nonce + idx;
        uint32_t w3 = bswap32(nonce);

        uint32_t w[64];
        w[0] = p.w0; w[1] = p.w1; w[2] = p.w2; w[3] = w3;
        w[4] = 0x80000000u;
        for (int i = 5; i < 15; ++i) w[i] = 0u;
        w[15] = 640u;
        w[16] = p.w16; w[17] = p.w17;
        for (int i = 18; i < 64; ++i) w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];

        for (uint32_t v = 0; v < p.num_versions; ++v) {
            PreRolledHeader hdr = p.hdrs[v];
            uint32_t t1_3 = hdr.t1_base3 + w3;
            uint32_t a = t1_3 + hdr.t2_3, b = hdr.a3, c = hdr.b3, d = hdr.c3;
            uint32_t e = hdr.d3 + t1_3, f = hdr.e3, g = hdr.f3, h = hdr.g3;
            for (int i = 4; i < 64; ++i) {
                uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + c_K[i] + w[i];
                uint32_t t2 = Sigma0(a) + Maj(a, b, c);
                h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
            }
            uint32_t mid1[8] = {hdr.h0[0] + a, hdr.h0[1] + b, hdr.h0[2] + c, hdr.h0[3] + d,
                                hdr.h0[4] + e, hdr.h0[5] + f, hdr.h0[6] + g, hdr.h0[7] + h};
            uint32_t h2[8];
            if (second_sha256_pruned_cuda(mid1, p.max_word0_be, p.full_zero_words, p.rem_word_max, h2)) {
                uint32_t slot = atomicAdd(hit_count, 1u);
                if (slot < kMaxHitsGlobal) {
                    hits[slot].version_idx = hdr.version_idx;
                    hits[slot].nonce = nonce;
                    for (int i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
                }
            }
        }
    }
}

__global__ void kernel_particle_engine_fused(ParticleEngineState* engines) {
    uint32_t engine_id = blockIdx.y;
    if (engine_id >= c_epoch.num_engines) return;
    ParticleEngineState& eng = engines[engine_id];

    uint32_t gid_x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t start_idx = gid_x * 8u;
    if (start_idx >= eng.lease_len) return;

    uint32_t phase_lo = 0x9e3779b9u ^ (eng.vessel_idx * 0x85ebca6bu);
    uint32_t phase_hi = 0xc2b2ae35u ^ (eng.engine_id * 0x27d4eb2fu);

    uint32_t rem_len = eng.lease_len - start_idx;
    uint32_t limit = (rem_len < 8u) ? rem_len : 8u;
    for (uint32_t lane = 0; lane < limit; ++lane) {
        uint32_t nonce = eng.lease_start + start_idx + lane;
        uint32_t w3 = bswap32(nonce);

        uint32_t w[64];
        w[0] = c_epoch.w0; w[1] = c_epoch.w1; w[2] = c_epoch.w2; w[3] = w3;
        w[4] = 0x80000000u;
        for (int i = 5; i < 15; ++i) w[i] = 0u;
        w[15] = 640u;
        w[16] = c_epoch.w16; w[17] = c_epoch.w17;
        for (int i = 18; i < 64; ++i) w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];
        for (int i = 4; i < 64; ++i) w[i] += c_K[i];

        for (uint32_t v = 0; v < c_epoch.num_versions; ++v) {
            const PreRolledHeader& hdr = c_epoch.hdrs[v];
            uint32_t t1_3 = hdr.t1_base3 + w3;
            uint32_t a = t1_3 + hdr.t2_3, b = hdr.a3, c = hdr.b3, d = hdr.c3;
            uint32_t e = hdr.d3 + t1_3, f = hdr.e3, g = hdr.f3, h = hdr.g3;
            #pragma unroll
            for (int i = 4; i < 64; ++i) {
                uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + w[i];
                uint32_t t2 = Sigma0(a) + Maj(a, b, c);
                h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
            }
            uint32_t mid1[8] = {hdr.h0[0] + a, hdr.h0[1] + b, hdr.h0[2] + c, hdr.h0[3] + d,
                                hdr.h0[4] + e, hdr.h0[5] + f, hdr.h0[6] + g, hdr.h0[7] + h};
            phase_lo ^= mid1[0];
            phase_hi ^= mid1[7];
            uint32_t h2[8];
            if (second_sha256_pruned_cuda(mid1, c_epoch.max_word0_be, c_epoch.full_zero_words, c_epoch.rem_word_max, h2)) {
                uint32_t slot = atomicAdd(&eng.hit_count, 1u);
                if (slot < kMaxHitsPerEngine) {
                    eng.hits[slot].version_idx = hdr.version_idx;
                    eng.hits[slot].nonce = nonce;
                    for (int i = 0; i < 8; ++i) eng.hits[slot].h2[i] = h2[i];
                }
            }
        }
    }

    if ((threadIdx.x & 31u) == 0u) {
        atomicXor(&eng.phase_acc_lo, phase_lo);
        atomicXor(&eng.phase_acc_hi, phase_hi);
    }
}

static void sha256_compress_host(uint32_t state[8], const uint32_t block_be[16]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = block_be[i];
    for (int i = 16; i < 64; ++i) w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kHostK[i] + w[i];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_single_host(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t state[8];
    memcpy(state, kHostIV, sizeof(state));
    size_t offset = 0;
    while (offset + 64 <= len) {
        uint32_t blk[16];
        for (int i = 0; i < 16; ++i) {
            blk[i] = (uint32_t(data[offset + 4 * i]) << 24) | (uint32_t(data[offset + 4 * i + 1]) << 16) |
                     (uint32_t(data[offset + 4 * i + 2]) << 8) | uint32_t(data[offset + 4 * i + 3]);
        }
        sha256_compress_host(state, blk);
        offset += 64;
    }
    uint8_t tail[128] = {0};
    size_t rem = len - offset;
    if (rem > 0) memcpy(tail, data + offset, rem);
    tail[rem] = 0x80u;
    size_t total_blocks = (rem + 9 <= 64) ? 1 : 2;
    uint64_t bit_len = uint64_t(len) * 8ull;
    size_t len_pos = total_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) tail[len_pos + i] = uint8_t((bit_len >> (56 - 8 * i)) & 0xffu);
    for (size_t b = 0; b < total_blocks; ++b) {
        uint32_t blk[16];
        for (int i = 0; i < 16; ++i) {
            blk[i] = (uint32_t(tail[b * 64 + 4 * i]) << 24) | (uint32_t(tail[b * 64 + 4 * i + 1]) << 16) |
                     (uint32_t(tail[b * 64 + 4 * i + 2]) << 8) | uint32_t(tail[b * 64 + 4 * i + 3]);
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

static bool parse_hex_bytes(const std::string& hex, uint8_t* out, size_t expected_bytes) {
    if (hex.size() != expected_bytes * 2) return false;
    for (size_t i = 0; i < expected_bytes; ++i) {
        auto hv = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int v1 = hv(hex[2 * i]), v2 = hv(hex[2 * i + 1]);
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
        blk1[i] = (uint32_t(hdr[4 * i]) << 24) | (uint32_t(hdr[4 * i + 1]) << 16) |
                  (uint32_t(hdr[4 * i + 2]) << 8) | uint32_t(hdr[4 * i + 3]);
    }
    uint32_t h0[8];
    memcpy(h0, kHostIV, sizeof(h0));
    sha256_compress_host(h0, blk1);

    out_w0 = (uint32_t(hdr[64]) << 24) | (uint32_t(hdr[65]) << 16) | (uint32_t(hdr[66]) << 8) | uint32_t(hdr[67]);
    out_w1 = (uint32_t(hdr[68]) << 24) | (uint32_t(hdr[69]) << 16) | (uint32_t(hdr[70]) << 8) | uint32_t(hdr[71]);
    out_w2 = (uint32_t(hdr[72]) << 24) | (uint32_t(hdr[73]) << 16) | (uint32_t(hdr[74]) << 8) | uint32_t(hdr[75]);

    uint32_t a = h0[0], b = h0[1], c = h0[2], d = h0[3];
    uint32_t e = h0[4], f = h0[5], g = h0[6], h = h0[7];
    uint32_t w_init[3] = {out_w0, out_w1, out_w2};
    for (int r = 0; r < 3; ++r) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kHostK[r] + w_init[r];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }

    PreRolledHeader pr{};
    memcpy(pr.h0, h0, sizeof(h0));
    pr.a3 = a; pr.b3 = b; pr.c3 = c; pr.d3 = d;
    pr.e3 = e; pr.f3 = f; pr.g3 = g;
    pr.t1_base3 = h + Sigma1(e) + Ch(e, f, g) + kHostK[3];
    pr.t2_3 = Sigma0(a) + Maj(a, b, c);
    pr.version_idx = version_idx;
    pr.version_u32 = version_u32;
    pr.pad0 = 0;
    return pr;
}

static void compute_target_thresholds(
    uint32_t target_zeros,
    uint32_t& max_word0_be,
    uint32_t& full_zero_words,
    uint32_t& rem_word_max)
{
    max_word0_be = (target_zeros >= 32u) ? 0u : ((target_zeros == 0u) ? 0xffffffffu : uint32_t(0xffffffffull >> target_zeros));
    full_zero_words = std::min<uint32_t>(8u, target_zeros / 32u);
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

    uint8_t digest2[32], digest_be[32];
    for (int i = 0; i < 8; ++i) {
        digest2[4 * i] = uint8_t((rec.h2[i] >> 24) & 0xffu);
        digest2[4 * i + 1] = uint8_t((rec.h2[i] >> 16) & 0xffu);
        digest2[4 * i + 2] = uint8_t((rec.h2[i] >> 8) & 0xffu);
        digest2[4 * i + 3] = uint8_t(rec.h2[i] & 0xffu);
    }
    for (int i = 0; i < 32; ++i) digest_be[i] = digest2[31 - i];

    return {rec.version_idx, v_u32, rec.nonce, bytes_to_hex(digest_be, 32), bytes_to_hex(hdr, 80)};
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "particle";
    std::string header_hex = kDefaultBlock1HeaderHex;
    uint32_t versions = 5;
    uint32_t base_nonce = 2573300000u;
    uint32_t count = 4194304u;
    uint32_t engines = 1u;
    uint32_t target_zeros = 32u;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--header-hex" && i + 1 < argc) header_hex = argv[++i];
        else if (arg == "--versions" && i + 1 < argc) versions = uint32_t(std::stoul(argv[++i]));
        else if (arg == "--base-nonce" && i + 1 < argc) base_nonce = uint32_t(std::stoul(argv[++i]));
        else if (arg == "--count" && i + 1 < argc) count = uint32_t(std::stoul(argv[++i]));
        else if (arg == "--engines" && i + 1 < argc) engines = uint32_t(std::stoul(argv[++i]));
        else if (arg == "--target-zeros" && i + 1 < argc) target_zeros = uint32_t(std::stoul(argv[++i]));
        else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: pa_cuda_engine [--mode naive|retained1h|retainednh|particle] ...\n";
            return 0;
        }
    }

    uint8_t base_header[80];
    if (!parse_hex_bytes(header_hex, base_header, 80)) return 2;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::cerr << "No CUDA GPU available\n";
        return 1;
    }
    cudaMemcpyToSymbol(c_K, kHostK, sizeof(kHostK));
    cudaMemcpyToSymbol(c_IV, kHostIV, sizeof(kHostIV));

    uint32_t v0 = uint32_t(base_header[0]) | (uint32_t(base_header[1]) << 8) |
                  (uint32_t(base_header[2]) << 16) | (uint32_t(base_header[3]) << 24);
    uint32_t w0 = 0, w1 = 0, w2 = 0;
    PreRolledHeader hdrs[8];
    for (uint32_t v = 0; v < versions; ++v) {
        hdrs[v] = build_prerolled_header(base_header, v, v0 + (v << 13), w0, w1, w2);
    }
    uint32_t w16 = sigma1(0u) + sigma0(w1) + w0;
    uint32_t w17 = sigma1(640u) + sigma0(w2) + w1;
    uint32_t c18 = sigma1(w16) + w2;
    uint32_t c19 = sigma1(w17) + sigma0(0x80000000u);

    uint32_t max_word0_be = 0, full_zero_words = 0, rem_word_max = 0;
    compute_target_thresholds(target_zeros, max_word0_be, full_zero_words, rem_word_max);

    auto wall_t0 = std::chrono::steady_clock::now();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    std::vector<HitRecord> raw_hits;
    std::string phase_digest_hex(64, '0');
    float kernel_ms_f = 0.0f;
    double resident_mib = 0.0;

    if (mode == "particle") {
        SharedEpochTable epochTbl{};
        for (uint32_t v = 0; v < versions; ++v) epochTbl.hdrs[v] = hdrs[v];
        epochTbl.w0 = w0; epochTbl.w1 = w1; epochTbl.w2 = w2;
        epochTbl.w16 = w16; epochTbl.w17 = w17; epochTbl.c18 = c18; epochTbl.c19 = c19;
        epochTbl.num_versions = versions;
        epochTbl.max_word0_be = max_word0_be;
        epochTbl.full_zero_words = full_zero_words;
        epochTbl.rem_word_max = rem_word_max;
        epochTbl.num_engines = engines;
        cudaMemcpyToSymbol(c_epoch, &epochTbl, sizeof(epochTbl));

        std::vector<ParticleEngineState> host_eng(engines);
        uint32_t max_lease_len = 0;
        for (uint32_t e = 0; e < engines; ++e) {
            uint64_t s_off = (uint64_t(count) * e) / engines;
            uint64_t e_off = (uint64_t(count) * (e + 1)) / engines;
            uint32_t l_len = uint32_t(e_off - s_off);
            max_lease_len = std::max(max_lease_len, l_len);
            memset(&host_eng[e], 0, sizeof(ParticleEngineState));
            host_eng[e].engine_id = e;
            host_eng[e].vessel_idx = e % 12u;
            host_eng[e].lease_start = base_nonce + uint32_t(s_off);
            host_eng[e].lease_len = l_len;
            host_eng[e].phase_acc_lo = 0x6a09e667u ^ e;
            host_eng[e].phase_acc_hi = 0xbb67ae85u ^ (e * 1315423911u);
        }

        ParticleEngineState* d_eng = nullptr;
        size_t bytes = engines * sizeof(ParticleEngineState);
        resident_mib = double(bytes) / (1024.0 * 1024.0);
        cudaMalloc(&d_eng, bytes);
        cudaMemcpy(d_eng, host_eng.data(), bytes, cudaMemcpyHostToDevice);

        uint32_t threads_x = std::max<uint32_t>(1u, (max_lease_len + 7u) / 8u);
        dim3 block(256, 1, 1);
        dim3 grid((threads_x + 255u) / 256u, engines, 1);
        cudaEventRecord(ev0);
        kernel_particle_engine_fused<<<grid, block>>>(d_eng);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&kernel_ms_f, ev0, ev1);

        cudaMemcpy(host_eng.data(), d_eng, bytes, cudaMemcpyDeviceToHost);
        cudaFree(d_eng);

        for (uint32_t e = 0; e < engines; ++e) {
            uint32_t hc = std::min<uint32_t>(host_eng[e].hit_count, kMaxHitsPerEngine);
            for (uint32_t k = 0; k < hc; ++k) raw_hits.push_back(host_eng[e].hits[k]);
        }
        uint8_t pd[32];
        sha256_single_host(reinterpret_cast<const uint8_t*>(host_eng.data()), bytes, pd);
        phase_digest_hex = bytes_to_hex(pd, 32);
    } else {
        uint32_t* d_hc = nullptr;
        HitRecord* d_hits = nullptr;
        cudaMalloc(&d_hc, sizeof(uint32_t));
        cudaMalloc(&d_hits, sizeof(HitRecord) * kMaxHitsGlobal);
        cudaMemset(d_hc, 0, sizeof(uint32_t));
        resident_mib = double(sizeof(HitRecord) * kMaxHitsGlobal) / (1024.0 * 1024.0);

        cudaEventRecord(ev0);
        if (mode == "naive") {
            for (uint32_t v = 0; v < versions; ++v) {
                NaiveJobParams jp{};
                memcpy(jp.header_bytes, base_header, 80);
                uint32_t vk = v0 + (v << 13);
                jp.header_bytes[0] = uint8_t(vk & 0xffu);
                jp.header_bytes[1] = uint8_t((vk >> 8) & 0xffu);
                jp.header_bytes[2] = uint8_t((vk >> 16) & 0xffu);
                jp.header_bytes[3] = uint8_t((vk >> 24) & 0xffu);
                jp.base_nonce = base_nonce; jp.count = count; jp.version_idx = v;
                jp.max_word0_be = max_word0_be; jp.full_zero_words = full_zero_words; jp.rem_word_max = rem_word_max;
                kernel_naive_sha256d<<<(count + 255u) / 256u, 256>>>(jp, d_hc, d_hits);
            }
        } else if (mode == "retained1h") {
            for (uint32_t v = 0; v < versions; ++v) {
                Retained1HParams rp{hdrs[v], w0, w1, w2, base_nonce, count, max_word0_be, full_zero_words, rem_word_max};
                kernel_retained_1h<<<(count + 255u) / 256u, 256>>>(rp, d_hc, d_hits);
            }
        } else {
            RetainedNHParams mp{};
            for (uint32_t v = 0; v < versions; ++v) mp.hdrs[v] = hdrs[v];
            mp.w0 = w0; mp.w1 = w1; mp.w2 = w2; mp.w16 = w16; mp.w17 = w17; mp.c18 = c18; mp.c19 = c19;
            mp.num_versions = versions; mp.base_nonce = base_nonce; mp.count = count;
            mp.max_word0_be = max_word0_be; mp.full_zero_words = full_zero_words; mp.rem_word_max = rem_word_max;
            uint32_t tx = std::max<uint32_t>(1u, (count + 3u) / 4u);
            kernel_retained_nh<<<(tx + 255u) / 256u, 256>>>(mp, d_hc, d_hits);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&kernel_ms_f, ev0, ev1);

        uint32_t hc = 0;
        cudaMemcpy(&hc, d_hc, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        hc = std::min<uint32_t>(hc, kMaxHitsGlobal);
        raw_hits.resize(hc);
        if (hc > 0) cudaMemcpy(raw_hits.data(), d_hits, sizeof(HitRecord) * hc, cudaMemcpyDeviceToHost);
        cudaFree(d_hc);
        cudaFree(d_hits);

        uint8_t pd[32];
        sha256_single_host(base_header, 80, pd);
        phase_digest_hex = bytes_to_hex(pd, 32);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    auto wall_t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    double kernel_ms = double(kernel_ms_f);

    std::vector<OutputHit> hits;
    for (const auto& rh : raw_hits) hits.push_back(format_hit(base_header, v0, rh));
    std::sort(hits.begin(), hits.end(), [](const OutputHit& a, const OutputHit& b) {
        return (a.version_idx != b.version_idx) ? (a.version_idx < b.version_idx) : (a.nonce < b.nonce);
    });

    uint64_t total_candidates = uint64_t(versions) * uint64_t(count);
    double mh_per_s = (kernel_ms > 0.0) ? (double(total_candidates) / 1e6) / (kernel_ms / 1000.0) : 0.0;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\n"
              << "  \"device\": \"" << prop.name << "\",\n"
              << "  \"mode\": \"" << mode << "\",\n"
              << "  \"versions\": " << versions << ",\n"
              << "  \"engines\": " << engines << ",\n"
              << "  \"base_nonce\": " << base_nonce << ",\n"
              << "  \"count\": " << count << ",\n"
              << "  \"target_zeros\": " << target_zeros << ",\n"
              << "  \"total_candidates\": " << total_candidates << ",\n"
              << "  \"kernel_ms\": " << kernel_ms << ",\n"
              << "  \"wall_ms\": " << wall_ms << ",\n"
              << "  \"mh_per_s\": " << mh_per_s << ",\n"
              << "  \"resident_mib\": " << resident_mib << ",\n"
              << "  \"particle_phase_digest\": \"" << phase_digest_hex << "\",\n"
              << "  \"hits\": [";
    for (size_t i = 0; i < hits.size(); ++i) {
        char vhex[16];
        snprintf(vhex, sizeof(vhex), "%08x", hits[i].version_u32);
        std::cout << (i == 0 ? "\n" : ",\n")
                  << "    {\"version_idx\": " << hits[i].version_idx
                  << ", \"version_hex\": \"" << vhex << "\""
                  << ", \"nonce\": " << hits[i].nonce
                  << ", \"hash_be_hex\": \"" << hits[i].hash_be_hex << "\""
                  << ", \"header_hex\": \"" << hits[i].header_hex << "\"}";
    }
    if (!hits.empty()) std::cout << "\n  ";
    std::cout << "]\n}\n";
    return 0;
}
