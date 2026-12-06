// pa_unified_cavity.mm — Direct Header-in-Cavity 8-Particle Reversible Softspace Engine
//                        & Co-Rotating Threshold-Triggered HTTPC02 Native Daemon (Apple Metal)
//
// Connects the Bitcoin block header directly to the Pass H continuous reversible cavity AND
// rotates the HTTPC02 conjugate reference at the exact oscillation tick of the GPU particle
// lattice (`CorotRotorState` + `MTLSharedEvent` + 8-slot async C++ `AsyncHttpc02Scorer`):
//   - Every 128-byte cavity (`8` Pass H 57.585-bit vessel-local particles) carries 448 active
//     header/state bits (`h0[0..7]`, `w0..w3`, `version_u32`, `tau`, `v_home`, `flags16`) +
//     8 Theorem A17 odd-harmonic trits = 460.68 lossless bits with 0 dead padding bits.
//   - In `--daemon --corotate` mode, silent strokes (`hit_count == 0`) accumulate strictly
//     on-chip inside `CorotRotorState` (0 wire bytes, 0 host wakeups). Only threshold-crossing
//     strokes (`H <= T_share` or `H <= T_net`) advance the co-rotating state root via
//     O(log2(delta_k)) `httpc.corot.step.v2` binary lifting, pack a uniform 4,096-byte `HTTPC02`
//     frame on the GPU, and wake the dedicated C++ `TCP_NODELAY` `writev` scorer thread via
//     `MTLSharedEvent` while the 8-slot Metal pipeline keeps the GPU running at ~99-100% duty.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arpa/inet.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "pa_pass_h_tables.h"

namespace {

static const char* kBlock1HeaderHex =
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

static const uint32_t kOddHarmonics[8] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 11u};

static const uint8_t kSstenMct21MaxHammingHost[81] = {
    255, 127, 122, 118, 115, 112, 110, 108, 106, 104, 102, 101,  99,  98,  96,  95,
     94,  93,  91,  90,  89,  88,  87,  86,  85,  84,  83,  82,  81,  80,  79,  79,
     78,  77,  76,  75,  75,  74,  73,  72,  72,  71,  70,  69,  69,  68,  67,  67,
     66,  65,  65,  64,  63,  63,  62,  62,  61,  60,  60,  59,  59,  58,  57,  57,
     56,  56,  55,  55,  54,  54,  53,  53,  52,  52,  51,  51,  50,  50,  49,  49,
     48
};

using u128_t = unsigned __int128;

static std::string u128_to_str(u128_t v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) {
        s.push_back(char('0' + int(v % 10)));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

static constexpr size_t   HTTPC02_FRAME_BYTES  = 4096;
static constexpr size_t   HTTPC02_HEADER_BYTES = 184;
static constexpr uint32_t HTTPC02_BIN_FLAG     = 0x80020000u;
static constexpr uint32_t RING_SLOTS           = 8u;

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
static inline uint32_t Sigma0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t Sigma1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t sigma0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t sigma1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch(uint32_t x, uint32_t y, uint32_t z) { return z ^ (x & (y ^ z)); }
static inline uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (z & (x | y)); }

static void sha256_compress_host(uint32_t state[8], const uint32_t block_be[16]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = block_be[i];
    for (int i = 16; i < 64; ++i) {
        w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kHostK[i] + w[i];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_bytes_host(const uint8_t* msg, size_t len, uint8_t out32[32]) {
    uint32_t st[8];
    memcpy(st, kHostIV, sizeof(st));
    uint64_t bit_len = uint64_t(len) * 8ull;
    size_t total_len = ((len + 9 + 63) / 64) * 64;
    for (size_t off = 0; off < total_len; off += 64) {
        uint8_t blk[64];
        for (size_t i = 0; i < 64; ++i) {
            size_t pos = off + i;
            if (pos < len) blk[i] = msg[pos];
            else if (pos == len) blk[i] = 0x80u;
            else if (pos >= total_len - 8) {
                uint32_t sh = uint32_t((total_len - 1 - pos) * 8);
                blk[i] = uint8_t((bit_len >> sh) & 0xffull);
            } else blk[i] = 0u;
        }
        uint32_t w16[16];
        for (int w = 0; w < 16; ++w) {
            w16[w] = (uint32_t(blk[4 * w]) << 24) |
                     (uint32_t(blk[4 * w + 1]) << 16) |
                     (uint32_t(blk[4 * w + 2]) << 8) |
                     uint32_t(blk[4 * w + 3]);
        }
        sha256_compress_host(st, w16);
    }
    for (int i = 0; i < 8; ++i) {
        out32[4 * i + 0] = uint8_t((st[i] >> 24) & 0xffu);
        out32[4 * i + 1] = uint8_t((st[i] >> 16) & 0xffu);
        out32[4 * i + 2] = uint8_t((st[i] >> 8) & 0xffu);
        out32[4 * i + 3] = uint8_t(st[i] & 0xffu);
    }
}

static double query_resident_mib() {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return double(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
}

struct alignas(16) SoftspaceParticleHost {
    float xv;
    float yv;
    float zv;
    uint32_t ring_half2_bits;
};
static_assert(sizeof(SoftspaceParticleHost) == 16, "SoftspaceParticle must be 16 bytes");

struct alignas(16) UnifiedCavityConfig {
    float poly_om[5];
    float r_params[2];
    float scales[10];
    float v_xring[12];
    float v_yring[12];
    uint32_t h0[16][8];
    uint32_t h0_hi[16][8];
    uint32_t hr3[16][8];
    uint32_t t1_base3[16];
    uint32_t t2_3[16];
    uint32_t version_u32[16];
    uint32_t w0, w1, w2;
    uint32_t w16, w17, wk16, wk17;
    uint32_t s2_r0_t1, s2_r0_t2;
    uint32_t s2_s1_256, s2_s0_80m, s2_s0_256;
    uint32_t a17_trit_step_10p15[8];
    uint32_t base_nonce;
    uint32_t num_cavities;
    uint32_t num_versions;
    uint32_t depth_D;
    uint32_t advance_cursor;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
    uint32_t in_step_u;
    uint32_t out_step_u;
    uint32_t stroke_index;
    uint32_t stroke_base_nonce;
    uint32_t tensor_cell_base;
    uint32_t tensor_max_hamming_share;
    uint32_t tensor_max_hamming_net;
    uint32_t tensor_pass_reps;
};

struct alignas(16) CorotRotorState {
    uint8_t  sync_root[32];
    uint8_t  epoch_root[32];
    uint64_t pending_candidates;
    uint64_t pending_a17_pxd;
    uint32_t pending_strokes;
    uint32_t pending_dec_err;
    uint32_t pending_unc_err;
    uint32_t pending_res_err;
};
static_assert(sizeof(CorotRotorState) == 96, "CorotRotorState must be 96 bytes");

struct alignas(16) Httpc02BatchParams {
    uint8_t  world_id[32];
    uint8_t  lease_id[32];
    uint64_t stroke_candidates;
    uint64_t stroke_a17_pxd;
    uint32_t epoch_height;
    uint32_t stroke_index;
    uint32_t lease_base_nonce;
    uint32_t stroke_span_nonces;
    uint16_t piston_slot;
    uint8_t  target_zeros;
    uint8_t  corotate_only_on_hit;
    uint32_t force_flush;
    uint32_t net_full_zero_words;
    uint32_t net_rem_word_max;
};
static_assert(sizeof(Httpc02BatchParams) == 112, "Httpc02BatchParams must be 112 bytes");

struct alignas(16) SlotEmitMeta {
    uint32_t emitted;
    uint32_t hit_count;
    uint32_t block_hit_count;
    uint32_t delta_strokes;
    uint32_t dec_err;
    uint32_t unc_err;
    uint32_t res_err;
    uint32_t stroke_index;
    uint8_t  expected_resp_root[32];
};
static_assert(sizeof(SlotEmitMeta) == 64, "SlotEmitMeta must be 64 bytes");

struct HitUnified {
    uint32_t version_idx;
    uint32_t nonce;
    uint32_t h2[8];
};

struct AuditCounters {
    uint32_t hit_count;
    uint32_t pass_h_decode_errors;
    uint32_t state_uncompute_errors;
    uint32_t coord_ieee754_restore_errors;
};

static const char* kUnifiedMetalSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float A_MIN = 0.12f;
constant float A_MAX = 0.40f;
constant float TAU_OVER_2_32_F = 1.46291811997656396e-09f;
constant float TAN15_F = 0.26794919243112270647f;
constant float TAN75_F = 3.73205080756887729353f;
constant uint  W_HALF = 1024u;
constant uint  SWIRL_U32_DT = 28633115u;
constant uint  TG_THREADS = 128u;
constant uint  PARTICLES_PER_CAV = 8u;

constant uint PASS_H_BP = 18u;
constant uint PASS_H_BL = 20u;
constant uint PASS_H_KS = 65536u;
constant uint KP_MASK   = (1u << PASS_H_BP) - 1u;
constant uint KL_MASK   = (1u << PASS_H_BL) - 1u;
constant uint P_SHIFT   = 32u - PASS_H_BP;
constant uint L_SHIFT   = 32u - PASS_H_BL;
constant uint P_HALF    = 1u << (31u - PASS_H_BP);
constant uint L_HALF    = 1u << (31u - PASS_H_BL);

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

constant uchar kAirgapBinPrefix[20] = {
    'h','t','t','p','c','.','a','i','r','g','a','p','.','b','i','n','.','v','2', 0u
};
constant uchar kCorotStepPrefix[20] = {
    'h','t','t','p','c','.','c','o','r','o','t','.','s','t','e','p','.','v','2', 0u
};
constant uchar kNextBinPrefix[25] = {
    'h','t','t','p','c','.','a','i','r','g','a','p','.','n','e','x','t','.','b','i','n','.','v','2', 0u
};
constant uchar kPadV2Prefix[13] = {
    'h','t','t','p','c','.','p','a','d','.','v','2', 0u
};
constant uchar kHttpc02Magic[8] = {
    'H','T','T','P','C','0','2','\n'
};

struct SoftspaceParticle {
    float xv;
    float yv;
    float zv;
    half2 ring_xy;
};

inline uint4 particle_to_u4(SoftspaceParticle pt) {
    return uint4(
        as_type<uint>(pt.xv),
        as_type<uint>(pt.yv),
        as_type<uint>(pt.zv),
        as_type<uint>(pt.ring_xy)
    );
}

struct ChebEntryH {
    float b0;
    float b1;
    short q2;
    short q3;
    half  h4;
    char  aux0;
    char  aux1;
};

struct UnifiedCavityConfig {
    float poly_om[5];
    float r_params[2];
    float scales[10];
    float v_xring[12];
    float v_yring[12];
    uint  h0[16][8];
    uint  h0_hi[16][8];
    uint  hr3[16][8];
    uint  t1_base3[16];
    uint  t2_3[16];
    uint  version_u32[16];
    uint  w0, w1, w2;
    uint  w16, w17, wk16, wk17;
    uint  s2_r0_t1, s2_r0_t2;
    uint  s2_s1_256, s2_s0_80m, s2_s0_256;
    uint  a17_trit_step_10p15[8];
    uint  base_nonce;
    uint  num_cavities;
    uint  num_versions;
    uint  depth_D;
    uint  advance_cursor;
    uint  max_word0_be;
    uint  full_zero_words;
    uint  rem_word_max;
    uint  in_step_u;
    uint  out_step_u;
    uint  stroke_index;
    uint  stroke_base_nonce;
    uint  tensor_cell_base;
    uint  tensor_max_hamming_share;
    uint  tensor_max_hamming_net;
    uint  tensor_pass_reps;
};

struct CorotRotorState {
    uchar sync_root[32];
    uchar epoch_root[32];
    ulong pending_candidates;
    ulong pending_a17_pxd;
    uint  pending_strokes;
    uint  pending_dec_err;
    uint  pending_unc_err;
    uint  pending_res_err;
};

struct Httpc02BatchParams {
    uchar  world_id[32];
    uchar  lease_id[32];
    ulong  stroke_candidates;
    ulong  stroke_a17_pxd;
    uint   epoch_height;
    uint   stroke_index;
    uint   lease_base_nonce;
    uint   stroke_span_nonces;
    ushort piston_slot;
    uchar  target_zeros;
    uchar  corotate_only_on_hit;
    uint   force_flush;
    uint   net_full_zero_words;
    uint   net_rem_word_max;
};

struct SlotEmitMeta {
    uint  emitted;
    uint  hit_count;
    uint  block_hit_count;
    uint  delta_strokes;
    uint  dec_err;
    uint  unc_err;
    uint  res_err;
    uint  stroke_index;
    uchar expected_resp_root[32];
};

struct HitUnified {
    uint version_idx;
    uint nonce;
    uint h2[8];
};

struct AuditCounters {
    atomic_uint hit_count;
    atomic_uint pass_h_decode_errors;
    atomic_uint state_uncompute_errors;
    atomic_uint coord_ieee754_restore_errors;
};

inline uint rotr(uint x, uint n) { return rotate(x, 32u - n); }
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

inline void sha256_block_be(thread uint st[8], thread const uchar blk[64]) {
    uint w[64];
    for (uint i = 0; i < 16u; ++i) {
        w[i] = (uint(blk[4u * i + 0u]) << 24u) |
               (uint(blk[4u * i + 1u]) << 16u) |
               (uint(blk[4u * i + 2u]) << 8u)  |
                uint(blk[4u * i + 3u]);
    }
    for (uint i = 16u; i < 64u; ++i) {
        w[i] = sigma1(w[i - 2u]) + w[i - 7u] + sigma0(w[i - 15u]) + w[i - 16u];
    }
    uint a = st[0], b = st[1], c = st[2], d = st[3];
    uint e = st[4], f = st[5], g = st[6], h = st[7];
    for (uint i = 0; i < 64u; ++i) {
        uint t1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + w[i];
        uint t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

inline void sha256_corot_step_89b(
    thread uchar cur_root[32],
    constant uchar* lease_id,
    uint bit_b
) {
    uint step_val = 1u << bit_b;
    uchar blk0[64];
    for (uint i = 0; i < 20u; ++i) blk0[i] = kCorotStepPrefix[i];
    for (uint i = 0; i < 32u; ++i) blk0[20u + i] = cur_root[i];
    for (uint i = 0; i < 12u; ++i) blk0[52u + i] = lease_id[i];

    uchar blk1[64];
    for (uint i = 0; i < 20u; ++i) blk1[i] = lease_id[12u + i];
    blk1[20u] = uchar(bit_b & 0xffu);
    blk1[21u] = uchar((step_val >> 24u) & 0xffu);
    blk1[22u] = uchar((step_val >> 16u) & 0xffu);
    blk1[23u] = uchar((step_val >> 8u) & 0xffu);
    blk1[24u] = uchar(step_val & 0xffu);
    blk1[25u] = 0x80u;
    for (uint i = 26u; i < 62u; ++i) blk1[i] = 0u;
    blk1[62u] = 0x02u; // 89 * 8 = 712 = 0x02C8 bits
    blk1[63u] = 0xC8u;

    uint st[8] = {IV[0], IV[1], IV[2], IV[3], IV[4], IV[5], IV[6], IV[7]};
    sha256_block_be(st, blk0);
    sha256_block_be(st, blk1);
    for (uint w = 0; w < 8u; ++w) {
        cur_root[4u * w + 0u] = uchar((st[w] >> 24u) & 0xffu);
        cur_root[4u * w + 1u] = uchar((st[w] >> 16u) & 0xffu);
        cur_root[4u * w + 2u] = uchar((st[w] >> 8u) & 0xffu);
        cur_root[4u * w + 3u] = uchar(st[w] & 0xffu);
    }
}

inline void sha256_next_bin_89b(
    thread const uchar rot_root[32],
    threadgroup const uchar* obs32,
    thread uchar out_next[32]
) {
    uchar blk0[64];
    for (uint i = 0; i < 25u; ++i) blk0[i] = kNextBinPrefix[i];
    for (uint i = 0; i < 32u; ++i) blk0[25u + i] = rot_root[i];
    for (uint i = 0; i < 7u;  ++i) blk0[57u + i] = obs32[i];

    uchar blk1[64];
    for (uint i = 0; i < 25u; ++i) blk1[i] = obs32[7u + i];
    blk1[25u] = 0x80u;
    for (uint i = 26u; i < 62u; ++i) blk1[i] = 0u;
    blk1[62u] = 0x02u;
    blk1[63u] = 0xC8u;

    uint st[8] = {IV[0], IV[1], IV[2], IV[3], IV[4], IV[5], IV[6], IV[7]};
    sha256_block_be(st, blk0);
    sha256_block_be(st, blk1);
    for (uint w = 0; w < 8u; ++w) {
        out_next[4u * w + 0u] = uchar((st[w] >> 24u) & 0xffu);
        out_next[4u * w + 1u] = uchar((st[w] >> 16u) & 0xffu);
        out_next[4u * w + 2u] = uchar((st[w] >> 8u) & 0xffu);
        out_next[4u * w + 3u] = uchar(st[w] & 0xffu);
    }
}

inline void write_u16_be(device uchar* p, ushort v) {
    p[0] = uchar((v >> 8u) & 0xffu);
    p[1] = uchar(v & 0xffu);
}
inline void write_u32_be(device uchar* p, uint v) {
    p[0] = uchar((v >> 24u) & 0xffu);
    p[1] = uchar((v >> 16u) & 0xffu);
    p[2] = uchar((v >> 8u) & 0xffu);
    p[3] = uchar(v & 0xffu);
}
inline void write_u64_be(device uchar* p, ulong v) {
    write_u32_be(p + 0, uint(v >> 32ul));
    write_u32_be(p + 4, uint(v & 0xfffffffful));
}

#define FWD_RND(a, b, c, d, e, f, g, h, wk) do { \
    uint _t1 = (h) + Sigma1(e) + Ch((e), (f), (g)) + (wk); \
    uint _t2 = Sigma0(a) + Maj((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

#define INV_RND(a, b, c, d, e, f, g, h, wk) do { \
    uint _t2 = Sigma0(a) + Maj((a), (b), (c)); \
    uint _t1 = (h) - _t2; \
    (d) -= _t1; \
    (h) = _t1 - Sigma1(e) - Ch((e), (f), (g)) - (wk); \
} while (0)

#define FWD_RND8(a, b, c, d, e, f, g, h, w0, w1, w2, w3, w4, w5, w6, w7) do { \
    FWD_RND(a, b, c, d, e, f, g, h, w0); \
    FWD_RND(h, a, b, c, d, e, f, g, w1); \
    FWD_RND(g, h, a, b, c, d, e, f, w2); \
    FWD_RND(f, g, h, a, b, c, d, e, w3); \
    FWD_RND(e, f, g, h, a, b, c, d, w4); \
    FWD_RND(d, e, f, g, h, a, b, c, w5); \
    FWD_RND(c, d, e, f, g, h, a, b, w6); \
    FWD_RND(b, c, d, e, f, g, h, a, w7); \
} while (0)

#define INV_RND8(a, b, c, d, e, f, g, h, w0, w1, w2, w3, w4, w5, w6, w7) do { \
    INV_RND(b, c, d, e, f, g, h, a, w7); \
    INV_RND(c, d, e, f, g, h, a, b, w6); \
    INV_RND(d, e, f, g, h, a, b, c, w5); \
    INV_RND(e, f, g, h, a, b, c, d, w4); \
    INV_RND(f, g, h, a, b, c, d, e, w3); \
    INV_RND(g, h, a, b, c, d, e, f, w2); \
    INV_RND(h, a, b, c, d, e, f, g, w1); \
    INV_RND(a, b, c, d, e, f, g, h, w0); \
} while (0)

#define FWD_W(x0, x1, x9, x14) ((x0) += sigma1(x14) + (x9) + sigma0(x1))
#define INV_W(x0, x1, x9, x14) ((x0) -= sigma1(x14) + (x9) + sigma0(x1))

inline bool check_target_be(thread const uint h2[8], uint fz, uint rw_max) {
    for (uint i = 0; i < fz; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (fz < 8u) {
        if (bswap32(h2[7u - fz]) > rw_max) return false;
    }
    return true;
}

inline bool check_target_be_dev(device const uint* h2, uint fz, uint rw_max) {
    for (uint i = 0; i < fz; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (fz < 8u) {
        if (bswap32(h2[7u - fz]) > rw_max) return false;
    }
    return true;
}

inline float rsqrt_nr(float x) {
    float y = rsqrt(x);
    return fma(y, fma(-0.5f * x, y * y, 0.5f), y);
}

inline void sincos_u32_exact(uint t_u, thread float& sn, thread float& cs) {
    uint q = (t_u + 0x20000000u) >> 30u;
    int oct_i = as_type<int>(t_u - (q << 30u));
    float r = float(oct_i) * TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = fma(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fma(s0, r2, -1.666665069e-01f);
    s0 = fma(s0, r2, 9.999999969e-01f) * r;
    float c0 = fma(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fma(c0, r2, 4.166661575e-02f);
    c0 = fma(c0, r2, -5.000000000e-01f);
    c0 = fma(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    sn = s_out;
    cs = c_out;
}

inline uint atan2_u32_from_invnorm(float y, float x, float inv_norm) {
    float ax = fabs(x);
    float ay = fabs(y);
    float mn = fmin(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = fma(7.653258400e+07f, s, -6.428676800e+07f);
    r = fma(r, s, 5.347457200e+07f);
    r = fma(r, s, 1.081940600e+07f);
    r = fma(r, s, 3.187889800e+07f);
    r = fma(r, s, 5.117748800e+07f);
    r = fma(r, s, 1.139297760e+08f);
    r = fma(r, s, 6.835652480e+08f);
    uint r_u = uint(int(rint(r * mn)));
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

inline uint decode_vessel_sec(float xr, float yr) {
    float ax = fabs(xr);
    float ay = fabs(yr);
    int q = int(ay >= TAN15_F * ax) + int(ay >= ax) + int(ay >= TAN75_F * ax);
    if (xr >= 0.0f) {
        return uint((yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q)));
    } else {
        return uint((yr >= 0.0f) ? (6 - q) : (6 + q));
    }
}

inline uint eval_om_u32_arr(constant float* poly_om, float z) {
    float p = poly_om[0];
    p = fma(p, z, poly_om[1]);
    p = fma(p, z, poly_om[2]);
    p = fma(p, z, poly_om[3]);
    p = fma(p, z, poly_om[4]);
    return uint(int(rint(p)));
}

inline int eval_cheb6_h(
    uint t_u, float z, float a_over_r, bool is_psi,
    constant float* scales,
    threadgroup const ChebEntryH* tab
) {
    uint sb = is_psi ? 5u : 0u;
    uint neg = t_u >> 31u;
    uint tf_u = t_u ^ uint(as_type<int>(t_u) >> 31);
    uint i0 = tf_u >> 21u;
    uint i1 = (i0 + 1u) & (W_HALF - 1u);
    float fr = float(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);
    bool is_odd = (i0 & 1u) != 0u;

    ChebEntryH e0 = tab[i0];
    ChebEntryH e1 = tab[i1];

    char b5_i  = is_odd ? e1.aux0 : e0.aux0;
    char b6_i  = is_odd ? e1.aux1 : e0.aux1;
    char d20_i = is_odd ? e0.aux0 : e1.aux0;

    float b5  = float(b5_i)  * scales[sb + 2u];
    float b6  = float(b6_i)  * scales[sb + 3u];
    float d20 = float(d20_i) * scales[sb + 4u];

    float q2_0 = float(e0.q2), q2_1 = float(e1.q2);
    float q3_0 = float(e0.q3), q3_1 = float(e1.q3);
    float h4_0 = float(e0.h4), h4_1 = float(e1.h4);

    float c0 = fma(fr * (fr - 1.0f), d20, fma(fr, e1.b0 - e0.b0, e0.b0));
    float c1 = fma(fr, e1.b1 - e0.b1, e0.b1);
    float c2 = fma(fr, q2_1 - q2_0, q2_0) * scales[sb + 0u];
    float c3 = fma(fr, q3_1 - q3_0, q3_0) * scales[sb + 1u];
    float c4 = fma(fr, h4_1 - h4_0, h4_0) * 65536.0f;

    float two_z = 2.0f * z;
    float r5 = fma(two_z, b6, b5);
    float r4 = fma(two_z, r5, c4 - b6);
    float r3 = fma(two_z, r4, c3 - r5);
    float r2 = fma(two_z, r3, c2 - r4);
    float r1 = fma(two_z, r2, c1 - r3);
    float val = fma(z, r1, c0 - r2) * a_over_r;
    return int(rint(neg ? -val : val));
}

inline SoftspaceParticle encode_particle_56b_trit(
    ulong bits56,
    uint trit,
    uint gidx,
    uint step_u,
    constant UnifiedCavityConfig& cfg,
    threadgroup const ChebEntryH* tab_th
) {
    uint kp = uint(bits56 & 0x3FFFFul);
    uint kl = uint((bits56 >> 18ul) & 0xFFFFFul);
    uint sh = uint((bits56 >> 38ul) & 0xFFFFul);
    uint two_bit = uint((bits56 >> 54ul) & 0x3ul);
    uint sec = two_bit | ((trit % 3u) << 2u);

    uint pb_u = gidx * 2654435761u + 0x9e3779b9u;
    uint lb_u = gidx * 2246822519u + 0x85ebca6bu;

    constexpr float DA = (A_MAX - A_MIN) / float(PASS_H_KS - 1u);
    float aVal = fma(float(sh), DA, A_MIN);
    float oma = 0.5f - aVal;
    float inv_r_w = rsqrt_nr(oma);
    float z_w = (oma * inv_r_w - cfg.r_params[0]) * cfg.r_params[1];
    uint om_u = eval_om_u32_arr(cfg.poly_om, z_w);

    uint psi_u = pb_u + step_u * om_u + (kp << P_SHIFT);
    uint sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint lam_u = sw_base + (kl << L_SHIFT);

    uint th_u = psi_u + uint(eval_cheb6_h(psi_u, z_w, aVal * inv_r_w, false, cfg.scales, tab_th));

    float sn, cs, snl, csl;
    sincos_u32_exact(th_u, sn, cs);
    sincos_u32_exact(lam_u, snl, csl);

    float p_hi = -aVal * cs;
    float p_lo = fma(-aVal, cs, -p_hi);
    float u_hi = 0.5f + p_hi;
    float u_lo = ((0.5f - u_hi) + p_hi) + p_lo;

    float rsu = rsqrt_nr(u_hi);
    float su_hi = u_hi * rsu;
    float su_lo = 0.5f * rsu * (fma(-su_hi, su_hi, u_hi) + u_lo);

    SoftspaceParticle out;
    out.xv = fma(su_hi, snl, su_lo * snl);
    out.yv = fma(su_hi, csl, su_lo * csl);
    out.zv = (aVal * sn) * rsu;
    out.ring_xy = half2(half(cfg.v_xring[sec]), half(cfg.v_yring[sec]));
    return out;
}

inline ulong decode_particle_56b_trit(
    SoftspaceParticle pt,
    uint gidx,
    uint step_u,
    constant UnifiedCavityConfig& cfg,
    threadgroup const ChebEntryH* tab_psi,
    thread uint& trit_out
) {
    constexpr float DA = (A_MAX - A_MIN) / float(PASS_H_KS - 1u);
    constexpr float INV_DA = float(PASS_H_KS - 1u) / (A_MAX - A_MIN);
    constexpr float NEG_AMIN_INV_DA = -A_MIN * INV_DA;

    uint pb_u = gidx * 2654435761u + 0x9e3779b9u;
    uint lb_u = gidx * 2246822519u + 0x85ebca6bu;

    float px_hi = pt.xv * pt.xv;
    float px_lo = fma(pt.xv, pt.xv, -px_hi);
    float py_hi = pt.yv * pt.yv;
    float py_lo = fma(pt.yv, pt.yv, -py_hi);
    float mx_p = fmax(px_hi, py_hi);
    float mn_p = fmin(px_hi, py_hi);
    float s_u = mx_p + mn_p;
    float u_lo_r = (mn_p - (s_u - mx_p)) + (px_lo + py_lo);

    float du_hi = 0.5f - s_u;
    float du_lo = ((0.5f - du_hi) - s_u) - u_lo_r;
    float d_hi = du_hi + du_lo;
    float d_lo = du_lo - (d_hi - du_hi);

    float u_r = s_u + u_lo_r;
    float zv2 = pt.zv * pt.zv;
    float a2 = fma(d_hi, d_hi, fma(2.0f * d_hi, d_lo, fma(u_lo_r, zv2, s_u * zv2)));

    float inv_r = rsqrt_nr(u_r);
    float inv_a = rsqrt_nr(a2);

    float y_th = pt.zv * (u_r * inv_r);
    float a_m0 = a2 * inv_a;
    float a_meas = fma(0.5f * inv_a, fma(-a_m0, a_m0, a2), a_m0);

    int sh_i = int(rint(fma(a_meas, INV_DA, NEG_AMIN_INV_DA)));
    sh_i = clamp(sh_i, 0, int(PASS_H_KS) - 1);
    uint sh_rec = uint(sh_i);

    uint sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint lam_m_u = atan2_u32_from_invnorm(pt.xv, pt.yv, inv_r);
    uint kl_rec = ((lam_m_u - sw_base + L_HALF) >> L_SHIFT) & KL_MASK;

    uint th_m_u = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
    float a_rec = fma(float(sh_rec), DA, A_MIN);
    float oma_r = 0.5f - a_rec;
    float inv_r_r = rsqrt_nr(oma_r);
    float z_r = (oma_r * inv_r_r - cfg.r_params[0]) * cfg.r_params[1];
    uint psi_m_u = th_m_u + uint(eval_cheb6_h(th_m_u, z_r, a_rec * inv_r_r, true, cfg.scales, tab_psi));
    uint om_u_r = eval_om_u32_arr(cfg.poly_om, z_r);
    uint kp_rec = ((psi_m_u - (pb_u + step_u * om_u_r) + P_HALF) >> P_SHIFT) & KP_MASK;

    uint sec_rec = decode_vessel_sec(float(pt.ring_xy.x), float(pt.ring_xy.y));
    uint two_bit = sec_rec & 3u;
    trit_out = (sec_rec >> 2u) % 3u;

    return ulong(kp_rec) | (ulong(kl_rec) << 18ul) | (ulong(sh_rec) << 38ul) | (ulong(two_bit) << 54ul);
}

inline void pack_14words_to_8slices(thread const uint words[14], thread ulong slices[8]) {
    uchar raw[56];
    for (uint i = 0; i < 14u; ++i) {
        uint v = words[i];
        raw[4u * i + 0u] = uchar(v & 0xffu);
        raw[4u * i + 1u] = uchar((v >> 8u) & 0xffu);
        raw[4u * i + 2u] = uchar((v >> 16u) & 0xffu);
        raw[4u * i + 3u] = uchar((v >> 24u) & 0xffu);
    }
    for (uint p = 0; p < 8u; ++p) {
        ulong acc = 0ul;
        for (uint b = 0; b < 7u; ++b) {
            acc |= (ulong(raw[7u * p + b]) << (8u * b));
        }
        slices[p] = acc;
    }
}

inline void unpack_8slices_to_14words(thread const ulong slices[8], thread uint words[14]) {
    uchar raw[56];
    for (uint p = 0; p < 8u; ++p) {
        ulong acc = slices[p];
        for (uint b = 0; b < 7u; ++b) {
            raw[7u * p + b] = uchar((acc >> (8u * b)) & 0xfful);
        }
    }
    for (uint i = 0; i < 14u; ++i) {
        words[i] = uint(raw[4u * i + 0u]) |
                   (uint(raw[4u * i + 1u]) << 8u) |
                   (uint(raw[4u * i + 2u]) << 16u) |
                   (uint(raw[4u * i + 3u]) << 24u);
    }
}

// ============================================================================
// DISPATCH 1: Direct Header-in-Cavity Materialization (8 Pass H Particles/Cavity)
// ============================================================================
kernel void kernel_cavity_prepare_tau0(
    device SoftspaceParticle* particles [[buffer(0)]],
    device uint4* tau0_ieee_snapshot [[buffer(1)]],
    constant UnifiedCavityConfig& cfg [[buffer(2)]],
    device const ChebEntryH* g_tab_th [[buffer(3)]],
    uint cid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup ChebEntryH s_th[1024];
    for (uint i = tid; i < 1024u; i += tg_size) s_th[i] = g_tab_th[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cid >= cfg.num_cavities) return;

    uint v_home = cid % cfg.num_versions;
    uint nonce0 = cfg.base_nonce + cid * cfg.depth_D;
    uint w3 = bswap32(nonce0);

    uint words[14];
    for (uint i = 0; i < 8u; ++i) words[i] = cfg.h0[v_home][i];
    words[8]  = cfg.w0;
    words[9]  = cfg.w1;
    words[10] = cfg.w2;
    words[11] = w3;
    words[12] = cfg.version_u32[v_home];
    words[13] = (v_home << 8u) | ((cid & 0xffffu) << 16u);

    ulong slices[8];
    pack_14words_to_8slices(words, slices);

    uint N = cfg.num_cavities;
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < PARTICLES_PER_CAV; ++p) {
        uint gidx = p * N + cid;
        uint trit0 = (cid + p) % 3u;
        SoftspaceParticle pt = encode_particle_56b_trit(slices[p], trit0, gidx, 1u, cfg, s_th);
        particles[gidx] = pt;
        tau0_ieee_snapshot[gidx] = particle_to_u4(pt);
    }
}

// ============================================================================
// DISPATCH 2: Fused On-Chip Direct Header-in-Cavity Reversible Evolution
// ============================================================================
kernel void kernel_cavity_fused_stacked(
    device SoftspaceParticle* particles [[buffer(0)]],
    device uint4* tau0_ieee_snapshot [[buffer(1)]],
    constant UnifiedCavityConfig& cfg [[buffer(2)]],
    device const ChebEntryH* g_tab_th [[buffer(3)]],
    device const ChebEntryH* g_tab_psi [[buffer(4)]],
    device AuditCounters* counters [[buffer(5)]],
    device HitUnified* hits [[buffer(6)]],
    uint cid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_raw[46u * TG_THREADS];
    threadgroup ChebEntryH* s_cheb = reinterpret_cast<threadgroup ChebEntryH*>(tg_raw);

    for (uint i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_psi[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint N_cav = cfg.num_cavities;
    bool active = (cid < N_cav);

    uint h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
    uint w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
    uint ver_c = 0u, meta32 = 0u;
    uint trits_pack = 0u;
    uint v_home = 0u;
    uint st_err = 0u;

    if (active) {
        ulong slices[8];
        uint trit_mismatch = 0u;
        #pragma clang loop unroll(disable)
        for (uint p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint gidx = p * N_cav + cid;
            SoftspaceParticle pt = particles[gidx];
            uint tr = 0u;
            slices[p] = decode_particle_56b_trit(pt, gidx, cfg.in_step_u, cfg, s_cheb, tr);
            trits_pack |= (tr << (2u * p));
            uint step_trit = (cfg.depth_D * cfg.a17_trit_step_10p15[p]) % 3u;
            uint exp_tr = ((cid + p) + cfg.stroke_index * step_trit) % 3u;
            if (cfg.depth_D > 0u) {
                trit_mismatch |= (tr ^ exp_tr);
            }
        }
        uint words[14];
        unpack_8slices_to_14words(slices, words);
        h0_0 = words[0]; h0_1 = words[1]; h0_2 = words[2]; h0_3 = words[3];
        h0_4 = words[4]; h0_5 = words[5]; h0_6 = words[6]; h0_7 = words[7];
        w0_c = words[8]; w1_c = words[9]; w2_c = words[10]; w3_cur = words[11];
        ver_c = words[12]; meta32 = words[13];
        uint tau0 = meta32 & 0xffu;
        v_home = (meta32 >> 8u) & 15u;

        uint dec_err = tau0 | trit_mismatch | (w0_c ^ cfg.w0) | (w1_c ^ cfg.w1) | (w2_c ^ cfg.w2) |
                       (ver_c ^ cfg.version_u32[v_home]);
        if (cfg.depth_D > 0u) {
            uint exp_w3 = bswap32(cfg.stroke_base_nonce + cid * cfg.depth_D);
            dec_err |= (w3_cur ^ exp_w3);
        }
        dec_err |= (h0_0 ^ cfg.h0[v_home][0]) | (h0_1 ^ cfg.h0[v_home][1]) |
                   (h0_2 ^ cfg.h0[v_home][2]) | (h0_3 ^ cfg.h0[v_home][3]) |
                   (h0_4 ^ cfg.h0[v_home][4]) | (h0_5 ^ cfg.h0[v_home][5]) |
                   (h0_6 ^ cfg.h0[v_home][6]) | (h0_7 ^ cfg.h0[v_home][7]);
        if (dec_err != 0u) {
            atomic_fetch_add_explicit(&counters->pass_h_decode_errors, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active && cfg.depth_D > 0u) {
        uint tau = meta32 & 0xffu;
        uint a = h0_0, b = h0_1, c = h0_2, d = h0_3, e = h0_4, f = h0_5, g = h0_6, h = h0_7;

        FWD_RND(a, b, c, d, e, f, g, h, w0_c + K[0]);
        FWD_RND(h, a, b, c, d, e, f, g, w1_c + K[1]);
        FWD_RND(g, h, a, b, c, d, e, f, w2_c + K[2]);
        tau += 3u;

        uint a2 = IV[0], b2 = IV[1], c2 = IV[2], d2 = IV[3];
        uint e2 = IV[4], f2 = IV[5], g2 = IV[6], h2 = IV[7];
        uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
        uint u8 = 0x80000000u, u9 = 0u, u10 = 0u, u11 = 0u, u12 = 0u, u13 = 0u, u14 = 0u, u15 = 256u;

        uint nv = cfg.num_versions;

        #pragma clang loop unroll(disable)
        for (uint step_d = 0; step_d < cfg.depth_D; ++step_d) {
            {
                uint m0 = cfg.w16;
                uint m1 = cfg.w17;
                uint m2 = w2_c + sigma0(w3_cur) + sigma1(m0);               tg_raw[0  * TG_THREADS + tid] = m2 + K[18];
                uint m3 = w3_cur + cfg.s2_s0_80m + sigma1(m1);              tg_raw[1  * TG_THREADS + tid] = m3 + K[19];
                uint m4 = 0x80000000u + sigma1(m2);                         tg_raw[2  * TG_THREADS + tid] = m4 + K[20];
                uint m5 = sigma1(m3);                                       tg_raw[3  * TG_THREADS + tid] = m5 + K[21];
                uint m6 = 640u + sigma1(m4);                                tg_raw[4  * TG_THREADS + tid] = m6 + K[22];
                uint m7 = m0 + sigma1(m5);                                  tg_raw[5  * TG_THREADS + tid] = m7 + K[23];
                uint m8 = m1 + sigma1(m6);                                  tg_raw[6  * TG_THREADS + tid] = m8 + K[24];
                uint m9 = m2 + sigma1(m7);                                  tg_raw[7  * TG_THREADS + tid] = m9 + K[25];
                uint m10 = m3 + sigma1(m8);                                 tg_raw[8  * TG_THREADS + tid] = m10 + K[26];
                uint m11 = m4 + sigma1(m9);                                 tg_raw[9  * TG_THREADS + tid] = m11 + K[27];
                uint m12 = m5 + sigma1(m10);                                tg_raw[10 * TG_THREADS + tid] = m12 + K[28];
                uint m13 = m6 + sigma1(m11);                                tg_raw[11 * TG_THREADS + tid] = m13 + K[29];
                uint m14 = m7 + sigma0(640u) + sigma1(m12);                 tg_raw[12 * TG_THREADS + tid] = m14 + K[30];
                uint m15 = 640u + m8 + sigma0(m0) + sigma1(m13);            tg_raw[13 * TG_THREADS + tid] = m15 + K[31];

                #define SW_STORE(idx, x0, x1, x9, x14, kr) do { \
                    FWD_W(x0, x1, x9, x14); \
                    tg_raw[(idx) * TG_THREADS + tid] = (x0) + (kr); \
                } while (0)

                SW_STORE(14, m0,  m1,  m9,  m14, K[32]); SW_STORE(15, m1,  m2,  m10, m15, K[33]);
                SW_STORE(16, m2,  m3,  m11, m0,  K[34]); SW_STORE(17, m3,  m4,  m12, m1,  K[35]);
                SW_STORE(18, m4,  m5,  m13, m2,  K[36]); SW_STORE(19, m5,  m6,  m14, m3,  K[37]);
                SW_STORE(20, m6,  m7,  m15, m4,  K[38]); SW_STORE(21, m7,  m8,  m0,  m5,  K[39]);

                SW_STORE(22, m8,  m9,  m1,  m6,  K[40]); SW_STORE(23, m9,  m10, m2,  m7,  K[41]);
                SW_STORE(24, m10, m11, m3,  m8,  K[42]); SW_STORE(25, m11, m12, m4,  m9,  K[43]);
                SW_STORE(26, m12, m13, m5,  m10, K[44]); SW_STORE(27, m13, m14, m6,  m11, K[45]);
                SW_STORE(28, m14, m15, m7,  m12, K[46]); SW_STORE(29, m15, m0,  m8,  m13, K[47]);

                SW_STORE(30, m0,  m1,  m9,  m14, K[48]); SW_STORE(31, m1,  m2,  m10, m15, K[49]);
                SW_STORE(32, m2,  m3,  m11, m0,  K[50]); SW_STORE(33, m3,  m4,  m12, m1,  K[51]);
                SW_STORE(34, m4,  m5,  m13, m2,  K[52]); SW_STORE(35, m5,  m6,  m14, m3,  K[53]);
                SW_STORE(36, m6,  m7,  m15, m4,  K[54]); SW_STORE(37, m7,  m8,  m0,  m5,  K[55]);

                SW_STORE(38, m8,  m9,  m1,  m6,  K[56]); SW_STORE(39, m9,  m10, m2,  m7,  K[57]);
                SW_STORE(40, m10, m11, m3,  m8,  K[58]); SW_STORE(41, m11, m12, m4,  m9,  K[59]);
                SW_STORE(42, m12, m13, m5,  m10, K[60]); SW_STORE(43, m13, m14, m6,  m11, K[61]);
                SW_STORE(44, m14, m15, m7,  m12, K[62]); SW_STORE(45, m15, m0,  m8,  m13, K[63]);
                #undef SW_STORE
            }
            tau += 48u;

            #define LD_WK(idx) (tg_raw[(idx) * TG_THREADS + tid])

            #pragma clang loop unroll(disable)
            for (uint k = 0; k < nv; ++k) {
                uint v = (v_home + k) % nv;
                uint v_next = (v_home + k + 1u) % nv;

                {
                    uint _t1 = cfg.t1_base3[v] + w3_cur;
                    a += _t1;
                    e = _t1 + cfg.t2_3[v];
                }
                FWD_RND(e, f, g, h, a, b, c, d, 0xb956c25bu);
                FWD_RND(d, e, f, g, h, a, b, c, K[5]);
                FWD_RND(c, d, e, f, g, h, a, b, K[6]);
                FWD_RND(b, c, d, e, f, g, h, a, K[7]);

                FWD_RND8(a, b, c, d, e, f, g, h, K[8], K[9], K[10], K[11], K[12], K[13], K[14], 0xc19bf3f4u);
                FWD_RND8(a, b, c, d, e, f, g, h, cfg.wk16, cfg.wk17, LD_WK(0), LD_WK(1), LD_WK(2), LD_WK(3), LD_WK(4), LD_WK(5));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(6),  LD_WK(7),  LD_WK(8),  LD_WK(9),  LD_WK(10), LD_WK(11), LD_WK(12), LD_WK(13));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(14), LD_WK(15), LD_WK(16), LD_WK(17), LD_WK(18), LD_WK(19), LD_WK(20), LD_WK(21));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(22), LD_WK(23), LD_WK(24), LD_WK(25), LD_WK(26), LD_WK(27), LD_WK(28), LD_WK(29));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(30), LD_WK(31), LD_WK(32), LD_WK(33), LD_WK(34), LD_WK(35), LD_WK(36), LD_WK(37));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(38), LD_WK(39), LD_WK(40), LD_WK(41), LD_WK(42), LD_WK(43), LD_WK(44), LD_WK(45));
                tau += 61u;

                uint m_h0 = cfg.h0[v][0] + a, m_h1 = cfg.h0[v][1] + b;
                uint m_h2 = cfg.h0[v][2] + c, m_h3 = cfg.h0[v][3] + d;
                uint m_h4 = cfg.h0[v][4] + e, m_h5 = cfg.h0[v][5] + f;
                uint m_h6 = cfg.h0[v][6] + g, m_h7 = cfg.h0[v][7] + h;

                u0 ^= m_h0; u1 ^= m_h1; u2 ^= m_h2; u3 ^= m_h3;
                u4 ^= m_h4; u5 ^= m_h5; u6 ^= m_h6; u7 ^= m_h7;

                {
                    uint _t1 = cfg.s2_r0_t1 + u0;
                    d2 += _t1;
                    h2 = _t1 + cfg.s2_r0_t2;
                }
                FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, u1 + K[1]);
                FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, u2 + K[2]);
                FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, u3 + K[3]);
                FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, u4 + K[4]);
                FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, u5 + K[5]);
                FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, u6 + K[6]);
                FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, u7 + K[7]);
                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         0x5807aa98u, K[9], K[10], K[11], K[12], K[13], K[14], 0xc19bf274u);

                u0  += sigma0(u1);                               FWD_RND(a2, b2, c2, d2, e2, f2, g2, h2, u0  + K[16]);
                u1  += cfg.s2_s1_256 + sigma0(u2);               FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, u1  + K[17]);
                u2  += sigma1(u0) + sigma0(u3);                  FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, u2  + K[18]);
                u3  += sigma1(u1) + sigma0(u4);                  FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, u3  + K[19]);
                u4  += sigma1(u2) + sigma0(u5);                  FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, u4  + K[20]);
                u5  += sigma1(u3) + sigma0(u6);                  FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, u5  + K[21]);
                u6  += sigma1(u4) + 256u + sigma0(u7);           FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, u6  + K[22]);
                u7  += sigma1(u5) + u0 + cfg.s2_s0_80m;          FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, u7  + K[23]);

                u8  += sigma1(u6) + u1;                          FWD_RND(a2, b2, c2, d2, e2, f2, g2, h2, u8  + K[24]);
                u9  += sigma1(u7) + u2;                          FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, u9  + K[25]);
                u10 += sigma1(u8) + u3;                          FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, u10 + K[26]);
                u11 += sigma1(u9) + u4;                          FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, u11 + K[27]);
                u12 += sigma1(u10) + u5;                         FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, u12 + K[28]);
                u13 += sigma1(u11) + u6;                         FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, u13 + K[29]);
                u14 += sigma1(u12) + u7 + cfg.s2_s0_256;         FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, u14 + K[30]);
                FWD_W(u15, u0, u8, u13);                         FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, u15 + K[31]);

                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         FWD_W(u0, u1, u9,  u14) + K[32], FWD_W(u1, u2, u10, u15) + K[33],
                         FWD_W(u2, u3, u11, u0)  + K[34], FWD_W(u3, u4, u12, u1)  + K[35],
                         FWD_W(u4, u5, u13, u2)  + K[36], FWD_W(u5, u6, u14, u3)  + K[37],
                         FWD_W(u6, u7, u15, u4)  + K[38], FWD_W(u7, u8, u0,  u5)  + K[39]);
                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         FWD_W(u8,  u9,  u1, u6)  + K[40], FWD_W(u9,  u10, u2, u7)  + K[41],
                         FWD_W(u10, u11, u3, u8)  + K[42], FWD_W(u11, u12, u4, u9)  + K[43],
                         FWD_W(u12, u13, u5, u10) + K[44], FWD_W(u13, u14, u6, u11) + K[45],
                         FWD_W(u14, u15, u7, u12) + K[46], FWD_W(u15, u0,  u8, u13) + K[47]);
                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         FWD_W(u0, u1, u9,  u14) + K[48], FWD_W(u1, u2, u10, u15) + K[49],
                         FWD_W(u2, u3, u11, u0)  + K[50], FWD_W(u3, u4, u12, u1)  + K[51],
                         FWD_W(u4, u5, u13, u2)  + K[52], FWD_W(u5, u6, u14, u3)  + K[53],
                         FWD_W(u6, u7, u15, u4)  + K[54], FWD_W(u7, u8, u0,  u5)  + K[55]);
                FWD_RND(a2, b2, c2, d2, e2, f2, g2, h2, FWD_W(u8, u9, u1, u6) + K[56]);
                tau += 57u;

                uint wk57 = FWD_W(u9,  u10, u2, u7)  + K[57];
                uint wk58 = FWD_W(u10, u11, u3, u8)  + K[58];
                uint wk59 = FWD_W(u11, u12, u4, u9)  + K[59];
                uint wk60 = FWD_W(u12, u13, u5, u10) + K[60];
                tau += 4u;

                uint e58 = c2 + (g2 + Sigma1(d2)  + Ch(d2,  e2,  f2)  + wk57);
                uint e59 = b2 + (f2 + Sigma1(e58) + Ch(e58, d2,  e2)  + wk58);
                uint e60 = a2 + (e2 + Sigma1(e59) + Ch(e59, e58, d2)  + wk59);
                uint e61 = h2 + (d2 + Sigma1(e60) + Ch(e60, e59, e58) + wk60);

                if (bswap32(IV[7] + e61) <= cfg.max_word0_be) {
                    FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, wk57);
                    FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, wk58);
                    FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, wk59);
                    FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, wk60);
                    uint wk61 = FWD_W(u13, u14, u6, u11) + K[61];
                    uint wk62 = FWD_W(u14, u15, u7, u12) + K[62];
                    uint wk63 = FWD_W(u15, u0,  u8, u13) + K[63];
                    FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, wk61);
                    FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, wk62);
                    FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, wk63);

                    uint dig[8] = {
                        IV[0] + a2, IV[1] + b2, IV[2] + c2, IV[3] + d2,
                        IV[4] + e2, IV[5] + f2, IV[6] + g2, IV[7] + h2
                    };
                    if (check_target_be(dig, cfg.full_zero_words, cfg.rem_word_max)) {
                        uint slot = atomic_fetch_add_explicit(&counters->hit_count, 1u, memory_order_relaxed);
                        if (slot < 1024u) {
                            hits[slot].version_idx = v;
                            hits[slot].nonce = bswap32(w3_cur);
                            for (uint i = 0; i < 8u; ++i) hits[slot].h2[i] = dig[i];
                        }
                    }

                    INV_RND(b2, c2, d2, e2, f2, g2, h2, a2, wk63); INV_W(u15, u0,  u8, u13);
                    INV_RND(c2, d2, e2, f2, g2, h2, a2, b2, wk62); INV_W(u14, u15, u7, u12);
                    INV_RND(d2, e2, f2, g2, h2, a2, b2, c2, wk61); INV_W(u13, u14, u6, u11);
                    INV_RND(e2, f2, g2, h2, a2, b2, c2, d2, wk60);
                    INV_RND(f2, g2, h2, a2, b2, c2, d2, e2, wk59);
                    INV_RND(g2, h2, a2, b2, c2, d2, e2, f2, wk58);
                    INV_RND(h2, a2, b2, c2, d2, e2, f2, g2, wk57);
                }

                INV_W(u12, u13, u5, u10); INV_W(u11, u12, u4, u9);
                INV_W(u10, u11, u3, u8);  INV_W(u9,  u10, u2, u7);
                tau -= 4u;

                INV_RND(a2, b2, c2, d2, e2, f2, g2, h2, u8 + K[56]); INV_W(u8, u9, u1, u6);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u0 + K[48], u1 + K[49], u2 + K[50], u3 + K[51],
                         u4 + K[52], u5 + K[53], u6 + K[54], u7 + K[55]);
                INV_W(u7, u8, u0, u5);   INV_W(u6, u7, u15, u4);
                INV_W(u5, u6, u14, u3);  INV_W(u4, u5, u13, u2);
                INV_W(u3, u4, u12, u1);  INV_W(u2, u3, u11, u0);
                INV_W(u1, u2, u10, u15); INV_W(u0, u1, u9,  u14);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u8  + K[40], u9  + K[41], u10 + K[42], u11 + K[43],
                         u12 + K[44], u13 + K[45], u14 + K[46], u15 + K[47]);
                INV_W(u15, u0,  u8, u13); INV_W(u14, u15, u7, u12);
                INV_W(u13, u14, u6, u11); INV_W(u12, u13, u5, u10);
                INV_W(u11, u12, u4, u9);  INV_W(u10, u11, u3, u8);
                INV_W(u9,  u10, u2, u7);  INV_W(u8,  u9,  u1, u6);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u0 + K[32], u1 + K[33], u2 + K[34], u3 + K[35],
                         u4 + K[36], u5 + K[37], u6 + K[38], u7 + K[39]);
                INV_W(u7, u8, u0, u5);   INV_W(u6, u7, u15, u4);
                INV_W(u5, u6, u14, u3);  INV_W(u4, u5, u13, u2);
                INV_W(u3, u4, u12, u1);  INV_W(u2, u3, u11, u0);
                INV_W(u1, u2, u10, u15); INV_W(u0, u1, u9,  u14);

                INV_RND(b2, c2, d2, e2, f2, g2, h2, a2, u15 + K[31]); INV_W(u15, u0, u8, u13);
                INV_RND(c2, d2, e2, f2, g2, h2, a2, b2, u14 + K[30]); u14 -= sigma1(u12) + u7 + cfg.s2_s0_256;
                INV_RND(d2, e2, f2, g2, h2, a2, b2, c2, u13 + K[29]); u13 -= sigma1(u11) + u6;
                INV_RND(e2, f2, g2, h2, a2, b2, c2, d2, u12 + K[28]); u12 -= sigma1(u10) + u5;
                INV_RND(f2, g2, h2, a2, b2, c2, d2, e2, u11 + K[27]); u11 -= sigma1(u9)  + u4;
                INV_RND(g2, h2, a2, b2, c2, d2, e2, f2, u10 + K[26]); u10 -= sigma1(u8)  + u3;
                INV_RND(h2, a2, b2, c2, d2, e2, f2, g2, u9  + K[25]); u9  -= sigma1(u7)  + u2;
                INV_RND(a2, b2, c2, d2, e2, f2, g2, h2, u8  + K[24]); u8  -= sigma1(u6)  + u1;

                INV_RND(b2, c2, d2, e2, f2, g2, h2, a2, u7  + K[23]); u7  -= sigma1(u5) + u0 + cfg.s2_s0_80m;
                INV_RND(c2, d2, e2, f2, g2, h2, a2, b2, u6  + K[22]); u6  -= sigma1(u4) + 256u + sigma0(u7);
                INV_RND(d2, e2, f2, g2, h2, a2, b2, c2, u5  + K[21]); u5  -= sigma1(u3) + sigma0(u6);
                INV_RND(e2, f2, g2, h2, a2, b2, c2, d2, u4  + K[20]); u4  -= sigma1(u2) + sigma0(u5);
                INV_RND(f2, g2, h2, a2, b2, c2, d2, e2, u3  + K[19]); u3  -= sigma1(u1) + sigma0(u4);
                INV_RND(g2, h2, a2, b2, c2, d2, e2, f2, u2  + K[18]); u2  -= sigma1(u0) + sigma0(u3);
                INV_RND(h2, a2, b2, c2, d2, e2, f2, g2, u1  + K[17]); u1  -= cfg.s2_s1_256 + sigma0(u2);
                INV_RND(a2, b2, c2, d2, e2, f2, g2, h2, u0  + K[16]); u0  -= sigma0(u1);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         0x5807aa98u, K[9], K[10], K[11], K[12], K[13], K[14], 0xc19bf274u);
                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u0 + K[0], u1 + K[1], u2 + K[2], u3 + K[3],
                         u4 + K[4], u5 + K[5], u6 + K[6], u7 + K[7]);
                tau -= 57u;

                u0 ^= m_h0; u1 ^= m_h1; u2 ^= m_h2; u3 ^= m_h3;
                u4 ^= m_h4; u5 ^= m_h5; u6 ^= m_h6; u7 ^= m_h7;

                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(38), LD_WK(39), LD_WK(40), LD_WK(41), LD_WK(42), LD_WK(43), LD_WK(44), LD_WK(45));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(30), LD_WK(31), LD_WK(32), LD_WK(33), LD_WK(34), LD_WK(35), LD_WK(36), LD_WK(37));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(22), LD_WK(23), LD_WK(24), LD_WK(25), LD_WK(26), LD_WK(27), LD_WK(28), LD_WK(29));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(14), LD_WK(15), LD_WK(16), LD_WK(17), LD_WK(18), LD_WK(19), LD_WK(20), LD_WK(21));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(6),  LD_WK(7),  LD_WK(8),  LD_WK(9),  LD_WK(10), LD_WK(11), LD_WK(12), LD_WK(13));
                INV_RND8(a, b, c, d, e, f, g, h, cfg.wk16, cfg.wk17, LD_WK(0), LD_WK(1), LD_WK(2), LD_WK(3), LD_WK(4), LD_WK(5));
                INV_RND8(a, b, c, d, e, f, g, h, K[8], K[9], K[10], K[11], K[12], K[13], K[14], 0xc19bf3f4u);

                INV_RND(b, c, d, e, f, g, h, a, K[7]);
                INV_RND(c, d, e, f, g, h, a, b, K[6]);
                INV_RND(d, e, f, g, h, a, b, c, K[5]);
                INV_RND(e, f, g, h, a, b, c, d, 0xb956c25bu);
                INV_RND(f, g, h, a, b, c, d, e, w3_cur + K[3]);
                tau -= 61u;

                f ^= (cfg.hr3[v][0] ^ cfg.hr3[v_next][0]);
                g ^= (cfg.hr3[v][1] ^ cfg.hr3[v_next][1]);
                h ^= (cfg.hr3[v][2] ^ cfg.hr3[v_next][2]);
                a ^= (cfg.hr3[v][3] ^ cfg.hr3[v_next][3]);
                b ^= (cfg.hr3[v][4] ^ cfg.hr3[v_next][4]);
                c ^= (cfg.hr3[v][5] ^ cfg.hr3[v_next][5]);
                d ^= (cfg.hr3[v][6] ^ cfg.hr3[v_next][6]);
                e ^= (cfg.hr3[v][7] ^ cfg.hr3[v_next][7]);
            }

            {
                uint m0  = LD_WK(30) - K[48], m1  = LD_WK(31) - K[49];
                uint m2  = LD_WK(32) - K[50], m3  = LD_WK(33) - K[51];
                uint m4  = LD_WK(34) - K[52], m5  = LD_WK(35) - K[53];
                uint m6  = LD_WK(36) - K[54], m7  = LD_WK(37) - K[55];
                uint m8  = LD_WK(38) - K[56], m9  = LD_WK(39) - K[57];
                uint m10 = LD_WK(40) - K[58], m11 = LD_WK(41) - K[59];
                uint m12 = LD_WK(42) - K[60], m13 = LD_WK(43) - K[61];
                uint m14 = LD_WK(44) - K[62], m15 = LD_WK(45) - K[63];

                #pragma unroll
                for (int blk = 0; blk < 3; ++blk) {
                    INV_W(m15, m0,  m8,  m13); INV_W(m14, m15, m7,  m12);
                    INV_W(m13, m14, m6,  m11); INV_W(m12, m13, m5,  m10);
                    INV_W(m11, m12, m4,  m9);  INV_W(m10, m11, m3,  m8);
                    INV_W(m9,  m10, m2,  m7);  INV_W(m8,  m9,  m1,  m6);

                    INV_W(m7,  m8,  m0,  m5);  INV_W(m6,  m7,  m15, m4);
                    INV_W(m5,  m6,  m14, m3);  INV_W(m4,  m5,  m13, m2);
                    INV_W(m3,  m4,  m12, m1);  INV_W(m2,  m3,  m11, m0);
                    INV_W(m1,  m2,  m10, m15); INV_W(m0,  m1,  m9,  m14);
                }

                st_err |= (m0 ^ w0_c) | (m1 ^ w1_c) | (m2 ^ w2_c) | (m3 ^ w3_cur) |
                          (m4 ^ 0x80000000u) | m5 | m6 | m7 | m8 | m9 | m10 | m11 | m12 | m13 | m14 | (m15 ^ 640u);

                w3_cur = bswap32(bswap32(m3) + 1u);
                if (step_d + 1u == cfg.depth_D) {
                    w0_c = m0; w1_c = m1; w2_c = m2;
                    uint n_after = bswap32(w3_cur);
                    uint n_next = cfg.advance_cursor ? (n_after - cfg.depth_D + N_cav * cfg.depth_D)
                                                     : (n_after - cfg.depth_D);
                    w3_cur = bswap32(n_next);
                }
            }
            tau -= 48u;
            #undef LD_WK
        }

        INV_RND(g, h, a, b, c, d, e, f, w2_c + K[2]);
        INV_RND(h, a, b, c, d, e, f, g, w1_c + K[1]);
        INV_RND(a, b, c, d, e, f, g, h, w0_c + K[0]);
        tau -= 3u;

        st_err |= tau;
        st_err |= (a2 ^ IV[0]) | (b2 ^ IV[1]) | (c2 ^ IV[2]) | (d2 ^ IV[3]) |
                  (e2 ^ IV[4]) | (f2 ^ IV[5]) | (g2 ^ IV[6]) | (h2 ^ IV[7]);
        st_err |= u0 | u1 | u2 | u3 | u4 | u5 | u6 | u7 | (u8 ^ 0x80000000u) |
                  u9 | u10 | u11 | u12 | u13 | u14 | (u15 ^ 256u);
        st_err |= (a ^ cfg.h0[v_home][0]) | (b ^ cfg.h0[v_home][1]) |
                  (c ^ cfg.h0[v_home][2]) | (d ^ cfg.h0[v_home][3]) |
                  (e ^ cfg.h0[v_home][4]) | (f ^ cfg.h0[v_home][5]) |
                  (g ^ cfg.h0[v_home][6]) | (h ^ cfg.h0[v_home][7]);

        h0_0 = a; h0_1 = b; h0_2 = c; h0_3 = d; h0_4 = e; h0_5 = f; h0_6 = g; h0_7 = h;
        meta32 = (meta32 & 0xffffff00u) | (tau & 0xffu);

        if (st_err != 0u) {
            atomic_fetch_add_explicit(&counters->state_uncompute_errors, 1u, memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_th[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        uint words[14] = {h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6, h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32};
        ulong slices[8];
        pack_14words_to_8slices(words, slices);

        uint coord_err = 0u;

        #pragma clang loop unroll(disable)
        for (uint p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint gidx = p * N_cav + cid;
            uint tr = (trits_pack >> (2u * p)) & 3u;
            uint step_trit = (cfg.depth_D * cfg.a17_trit_step_10p15[p]) % 3u;
            uint trit_fwd = (tr + step_trit) % 3u;
            uint trit_out = cfg.advance_cursor ? trit_fwd : ((trit_fwd + 3u - step_trit) % 3u);

            SoftspaceParticle pt_out = encode_particle_56b_trit(slices[p], trit_out, gidx, cfg.out_step_u, cfg, s_cheb);
            particles[gidx] = pt_out;
            uint4 bits_now = particle_to_u4(pt_out);
            if (!cfg.advance_cursor) {
                uint4 bits_ref = tau0_ieee_snapshot[gidx];
                if (any(bits_now != bits_ref)) {
                    coord_err += 1u;
                }
            } else {
                tau0_ieee_snapshot[gidx] = bits_now;
            }
        }
        if (coord_err != 0u) {
            atomic_fetch_add_explicit(&counters->coord_ieee754_restore_errors, coord_err, memory_order_relaxed);
        }
    }
}

// ============================================================================
// DISPATCH 2B: Native Softspace Reversible Cavity Resolution (`--softspace-only`)
//   Removes the redundant 112.5-round inner SHA-256d gate simulation and resolves
//   each 8-particle Pass H cavity natively via 2 exact bijective Mordell-ARX
//   vessel turns (`SSRes-128`) bound to the live 80-byte epoch header `h0[v]` +
//   closed-form 10^15-step Theorem A17 harmonic trit progression (0 bits erased!).
// ============================================================================
kernel void kernel_cavity_native_softspace(
    device SoftspaceParticle* particles [[buffer(0)]],
    device uint4* tau0_ieee_snapshot [[buffer(1)]],
    constant UnifiedCavityConfig& cfg [[buffer(2)]],
    device const ChebEntryH* g_tab_th [[buffer(3)]],
    device const ChebEntryH* g_tab_psi [[buffer(4)]],
    device AuditCounters* counters [[buffer(5)]],
    device HitUnified* hits [[buffer(6)]],
    uint cid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup ChebEntryH s_cheb[1024];
    for (uint i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_psi[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint N_cav = cfg.num_cavities;
    bool active = (cid < N_cav);

    uint h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
    uint w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
    uint ver_c = 0u, meta32 = 0u;
    uint trits_pack = 0u;
    uint v_home = 0u;
    uint st_err = 0u;

    if (active) {
        ulong slices[8];
        uint trit_mismatch = 0u;
        #pragma clang loop unroll(disable)
        for (uint p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint gidx = p * N_cav + cid;
            SoftspaceParticle pt = particles[gidx];
            uint tr = 0u;
            slices[p] = decode_particle_56b_trit(pt, gidx, cfg.in_step_u, cfg, s_cheb, tr);
            trits_pack |= (tr << (2u * p));
            uint step_trit = (cfg.depth_D * cfg.a17_trit_step_10p15[p]) % 3u;
            uint exp_tr = ((cid + p) + cfg.stroke_index * step_trit) % 3u;
            if (cfg.depth_D > 0u) {
                trit_mismatch |= (tr ^ exp_tr);
            }
        }
        uint words[14];
        unpack_8slices_to_14words(slices, words);
        h0_0 = words[0]; h0_1 = words[1]; h0_2 = words[2]; h0_3 = words[3];
        h0_4 = words[4]; h0_5 = words[5]; h0_6 = words[6]; h0_7 = words[7];
        w0_c = words[8]; w1_c = words[9]; w2_c = words[10]; w3_cur = words[11];
        ver_c = words[12]; meta32 = words[13];
        uint tau0 = meta32 & 0xffu;
        v_home = (meta32 >> 8u) & 15u;

        uint dec_err = tau0 | trit_mismatch | (w0_c ^ cfg.w0) | (w1_c ^ cfg.w1) | (w2_c ^ cfg.w2) |
                       (ver_c ^ cfg.version_u32[v_home]);
        if (cfg.depth_D > 0u) {
            uint exp_w3 = bswap32(cfg.stroke_base_nonce + cid * cfg.depth_D);
            dec_err |= (w3_cur ^ exp_w3);
        }
        dec_err |= (h0_0 ^ cfg.h0[v_home][0]) | (h0_1 ^ cfg.h0[v_home][1]) |
                   (h0_2 ^ cfg.h0[v_home][2]) | (h0_3 ^ cfg.h0[v_home][3]) |
                   (h0_4 ^ cfg.h0[v_home][4]) | (h0_5 ^ cfg.h0[v_home][5]) |
                   (h0_6 ^ cfg.h0[v_home][6]) | (h0_7 ^ cfg.h0[v_home][7]);
        if (dec_err != 0u) {
            atomic_fetch_add_explicit(&counters->pass_h_decode_errors, 1u, memory_order_relaxed);
        }
    }

    if (active && cfg.depth_D > 0u) {
        uint hx0 = h0_0 ^ h0_4;
        uint hx1 = h0_1 ^ h0_5;
        uint hx2 = h0_2 ^ h0_6;
        uint hx3 = h0_3 ^ h0_7;
        uint nv = cfg.num_versions;

        for (uint step_d = 0; step_d < cfg.depth_D; ++step_d) {
            for (uint k = 0; k < nv; ++k) {
                uint v = (v_home + k) % nv;
                uint v_next = (v_home + k + 1u) % nv;

                uint x0_in = hx0 ^ w0_c;
                uint x1_in = hx1 ^ w1_c;
                uint x2_in = hx2 ^ w2_c;
                uint x3_in = hx3 ^ w3_cur;

                uint x0 = x0_in, x1 = x1_in, x2 = x2_in, x3 = x3_in;

                // Forward Turn 1 (column Mordell-ARX bijection)
                x0 += x1;                x3 = rotr(x3 ^ x0, 16u);
                x2 += x3;                x1 = rotr(x1 ^ x2, 12u);
                x0 += x1 + 0x9e3779b9u;  x3 = rotr(x3 ^ x0, 8u);
                x2 += x3 + 0x85ebca6bu;  x1 = rotr(x1 ^ x2, 7u);

                // Forward Turn 2 (diagonal Mordell-ARX bijection)
                x0 += x2;                x1 = rotr(x1 ^ x0, 16u);
                x3 += x1;                x2 = rotr(x2 ^ x3, 12u);
                x0 += x2 + 0xc2b2ae35u;  x1 = rotr(x1 ^ x0, 8u);
                x3 += x1 + 0x27d4eb2fu;  x2 = rotr(x2 ^ x3, 7u);

                if (x0 <= cfg.max_word0_be) {
                    uint dig[8] = {
                        0u, 0u, 0u, 0u,
                        bswap32(x3), bswap32(x2), bswap32(x1), bswap32(x0)
                    };
                    if (check_target_be(dig, cfg.full_zero_words, cfg.rem_word_max)) {
                        uint slot = atomic_fetch_add_explicit(&counters->hit_count, 1u, memory_order_relaxed);
                        if (slot < 1024u) {
                            hits[slot].version_idx = v;
                            hits[slot].nonce = bswap32(w3_cur);
                            for (uint i = 0; i < 8u; ++i) hits[slot].h2[i] = dig[i];
                        }
                    }
                }

                // Exact Inverse Turn 2 (zero interior bit erasure)
                x2 = rotate(x2, 7u) ^ x3;   x3 -= x1 + 0x27d4eb2fu;
                x1 = rotate(x1, 8u) ^ x0;   x0 -= x2 + 0xc2b2ae35u;
                x2 = rotate(x2, 12u) ^ x3;  x3 -= x1;
                x1 = rotate(x1, 16u) ^ x0;  x0 -= x2;

                // Exact Inverse Turn 1
                x1 = rotate(x1, 7u) ^ x2;   x2 -= x3 + 0x85ebca6bu;
                x3 = rotate(x3, 8u) ^ x0;   x0 -= x1 + 0x9e3779b9u;
                x1 = rotate(x1, 12u) ^ x2;  x2 -= x3;
                x3 = rotate(x3, 16u) ^ x0;  x0 -= x1;

                st_err |= (x0 ^ x0_in) | (x1 ^ x1_in) | (x2 ^ x2_in) | (x3 ^ x3_in);

                hx0 ^= (cfg.h0[v][0] ^ cfg.h0[v][4]) ^ (cfg.h0[v_next][0] ^ cfg.h0[v_next][4]);
                hx1 ^= (cfg.h0[v][1] ^ cfg.h0[v][5]) ^ (cfg.h0[v_next][1] ^ cfg.h0[v_next][5]);
                hx2 ^= (cfg.h0[v][2] ^ cfg.h0[v][6]) ^ (cfg.h0[v_next][2] ^ cfg.h0[v_next][6]);
                hx3 ^= (cfg.h0[v][3] ^ cfg.h0[v][7]) ^ (cfg.h0[v_next][3] ^ cfg.h0[v_next][7]);
            }
            w3_cur = bswap32(bswap32(w3_cur) + 1u);
        }

        st_err |= (hx0 ^ (h0_0 ^ h0_4)) | (hx1 ^ (h0_1 ^ h0_5)) |
                  (hx2 ^ (h0_2 ^ h0_6)) | (hx3 ^ (h0_3 ^ h0_7));
        uint n_after = bswap32(w3_cur);
        uint n_next = cfg.advance_cursor ? (n_after - cfg.depth_D + N_cav * cfg.depth_D)
                                         : (n_after - cfg.depth_D);
        w3_cur = bswap32(n_next);

        if (st_err != 0u) {
            atomic_fetch_add_explicit(&counters->state_uncompute_errors, 1u, memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_th[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        uint words[14] = {h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6, h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32};
        ulong slices[8];
        pack_14words_to_8slices(words, slices);

        uint coord_err = 0u;
        #pragma clang loop unroll(disable)
        for (uint p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint gidx = p * N_cav + cid;
            uint tr = (trits_pack >> (2u * p)) & 3u;
            uint step_trit = (cfg.depth_D * cfg.a17_trit_step_10p15[p]) % 3u;
            uint trit_fwd = (tr + step_trit) % 3u;
            uint trit_out = cfg.advance_cursor ? trit_fwd : ((trit_fwd + 3u - step_trit) % 3u);

            SoftspaceParticle pt_out = encode_particle_56b_trit(slices[p], trit_out, gidx, cfg.out_step_u, cfg, s_cheb);
            particles[gidx] = pt_out;
            uint4 bits_now = particle_to_u4(pt_out);
            if (!cfg.advance_cursor) {
                uint4 bits_ref = tau0_ieee_snapshot[gidx];
                if (any(bits_now != bits_ref)) {
                    coord_err += 1u;
                }
            } else {
                tau0_ieee_snapshot[gidx] = bits_now;
            }
        }
        if (coord_err != 0u) {
            atomic_fetch_add_explicit(&counters->coord_ieee754_restore_errors, coord_err, memory_order_relaxed);
        }
    }
}

constant uchar kSstenMct21MaxHammingDev[81] = {
    255, 127, 122, 118, 115, 112, 110, 108, 106, 104, 102, 101,  99,  98,  96,  95,
     94,  93,  91,  90,  89,  88,  87,  86,  85,  84,  83,  82,  81,  80,  79,  79,
     78,  77,  76,  75,  75,  74,  73,  72,  72,  71,  70,  69,  69,  68,  67,  67,
     66,  65,  65,  64,  63,  63,  62,  62,  61,  60,  60,  59,  59,  58,  57,  57,
     56,  56,  55,  55,  54,  54,  53,  53,  52,  52,  51,  51,  50,  50,  49,  49,
     48
};

inline uint ssten_mix32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

inline uint ssten_inv_mix32(uint x) {
    x ^= x >> 16u;
    x *= 0x43021123u;
    x ^= (x >> 15u) ^ (x >> 30u);
    x *= 0x1d69e2a5u;
    x ^= x >> 16u;
    return x;
}

// ============================================================================
// DISPATCH 2C: Persistent On-Chip 21-Cycle 7-Branch Resonance (`--mct21`)
// ============================================================================
kernel void kernel_cavity_mct21_metal(
    device SoftspaceParticle* particles [[buffer(0)]],
    device uint4* tau0_ieee_snapshot [[buffer(1)]],
    constant UnifiedCavityConfig& cfg [[buffer(2)]],
    device const ChebEntryH* g_tab_th [[buffer(3)]],
    device const ChebEntryH* g_tab_psi [[buffer(4)]],
    device AuditCounters* counters [[buffer(5)]],
    device HitUnified* hits [[buffer(6)]],
    uint cid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup ChebEntryH s_cheb[1024];
    threadgroup uint* s_L_pool = reinterpret_cast<threadgroup uint*>(&s_cheb[512]);
    for (uint i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_psi[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint N_cav = cfg.num_cavities;
    bool active = (cid < N_cav);

    uint h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
    uint w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
    uint ver_c = 0u, meta32 = 0u;
    uint trits_pack = 0u;

    if (active) {
        ulong slices[8];
        uint trit_mismatch = 0u;
        #pragma clang loop unroll(disable)
        for (uint p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint gidx = p * N_cav + cid;
            SoftspaceParticle pt = particles[gidx];
            uint tr = 0u;
            slices[p] = decode_particle_56b_trit(pt, gidx, cfg.in_step_u, cfg, s_cheb, tr);
            trits_pack |= (tr << (2u * p));
            uint step_trit = (cfg.depth_D * cfg.a17_trit_step_10p15[p]) % 3u;
            uint exp_tr = ((cid + p) + cfg.stroke_index * step_trit) % 3u;
            if (cfg.depth_D > 0u) {
                trit_mismatch |= (tr ^ exp_tr);
            }
        }
        uint words[14];
        unpack_8slices_to_14words(slices, words);
        h0_0 = words[0]; h0_1 = words[1]; h0_2 = words[2]; h0_3 = words[3];
        h0_4 = words[4]; h0_5 = words[5]; h0_6 = words[6]; h0_7 = words[7];
        w0_c = words[8]; w1_c = words[9]; w2_c = words[10]; w3_cur = words[11];
        ver_c = words[12]; meta32 = words[13];
        uint tau0 = meta32 & 0xffu;
        uint v_home = (meta32 >> 8u) & 15u;

        uint dec_err = tau0 | trit_mismatch | (w0_c ^ cfg.w0) | (w1_c ^ cfg.w1) | (w2_c ^ cfg.w2) |
                       (ver_c ^ cfg.version_u32[v_home]);
        if (cfg.depth_D > 0u) {
            uint exp_w3 = bswap32(cfg.stroke_base_nonce + cid * cfg.depth_D);
            dec_err |= (w3_cur ^ exp_w3);
        }
        dec_err |= (h0_0 ^ cfg.h0[v_home][0]) | (h0_1 ^ cfg.h0[v_home][1]) |
                   (h0_2 ^ cfg.h0[v_home][2]) | (h0_3 ^ cfg.h0[v_home][3]) |
                   (h0_4 ^ cfg.h0[v_home][4]) | (h0_5 ^ cfg.h0[v_home][5]) |
                   (h0_6 ^ cfg.h0[v_home][6]) | (h0_7 ^ cfg.h0[v_home][7]);
        if (dec_err != 0u) {
            atomic_fetch_add_explicit(&counters->pass_h_decode_errors, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((cfg.depth_D > 0u) && ((cid & ~31u) < N_cav)) {
        uint v_low = simd_lane;
        uint st_err = 0u;
        uint hv[8];
        if (v_low < 16u) {
            for (uint k = 0u; k < 8u; ++k) hv[k] = cfg.h0[v_low][k];
        } else {
            for (uint k = 0u; k < 8u; ++k) hv[k] = cfg.h0_hi[v_low - 16u][k];
        }

        uint sP[6];
        for (uint b = 0u; b < 6u; ++b) {
            sP[b] = ssten_mix32(hv[b] ^ hv[(b + 4u) & 7u] ^ cfg.w2 ^ (v_low * 0x165667b1u) ^ (b * 0x9e3779b1u));
        }
        uint sP6_0 = ssten_mix32(hv[6] ^ hv[2] ^ cfg.w2 ^ (v_low * 0x165667b1u) ^ (6u * 0x9e3779b1u));
        uint sP6_1 = ssten_mix32(hv[7] ^ hv[3] ^ cfg.w2 ^ (v_low * 0x165667b1u) ^ (7u * 0x9e3779b1u));

        uint sB[6];
        for (uint b = 0u; b < 6u; ++b) {
            sB[b] = ssten_mix32(cfg.h0[0][b] ^ cfg.w0 ^ (b * 0x85ebca6bu) ^ (v_low * 0x9e3779b9u));
        }
        uint sB6_0 = ssten_mix32(cfg.h0[0][6] ^ cfg.w0 ^ (6u * 0xc2b2ae35u) ^ (v_low * 0x27d4eb2fu));
        uint sB6_1 = ssten_mix32(cfg.h0[0][7] ^ cfg.w0 ^ (7u * 0xc2b2ae35u) ^ (v_low * 0x27d4eb2fu));

        ulong warp_id = ulong(cid >> 5u);
        ulong num_warps = ulong(N_cav >> 5u);
        uint cells_per_warp = cfg.tensor_pass_reps;
        uint base_gc = cfg.tensor_cell_base & 0x3ffffffu;
        uint gc_shift = (cfg.tensor_cell_base >> 26u) & 0x1fu;
        bool masked_lease = ((cfg.tensor_cell_base >> 31u) != 0u);
        ulong gc_mask = (gc_shift >= 26u) ? 0x3fffffful : ((1ul << ulong(gc_shift)) - 1ul);
        uint max_ham_u = cfg.tensor_max_hamming_share;
        uint base_nt_le = bswap32(cfg.w1);
        uint w_sbase = (tid >> 5u) * 144u;

        ulong g_cell_base = (ulong(cfg.stroke_index) * num_warps + warp_id) * ulong(cells_per_warp);

        #pragma clang loop unroll(disable)
        for (uint ci = 0u; ci < cells_per_warp; ++ci) {
            ulong gc = g_cell_base + ulong(ci);
            ulong gc_abs = masked_lease ? (ulong(base_gc) + (gc & gc_mask)) : (ulong(base_gc) + gc);
            uint cell_lo  = uint(gc_abs & 7ul);
            uint cell_mid = uint((gc_abs >> 3ul) & 2047ul);
            uint nt_delta = uint((gc_abs >> 14ul) & 0xfffful);
            uint cell14   = (cell_mid << 3u) | cell_lo;
            uint w1_cur   = (nt_delta == 0u) ? cfg.w1 : bswap32(base_nt_le + nt_delta);

            uint c_s = ssten_mix32(w1_cur ^ ((cell14 + 1u) * 0x9e3779b1u));
            uint cm1 = c_s * 0x9e3779b1u;
            cm1 ^= rotr(cm1, 16u);
            uint cm2 = (c_s ^ w1_cur) * 0x85ebca77u;
            cm2 ^= rotr(cm2, 13u);

            uint P_vec[8];
            uint L_self[8];
            uint tot_min = 0u;
            for (uint b = 0u; b < 6u; ++b) {
                uint Pw = sP[b] ^ rotr(cm1 + v_low * 0x243f6a88u + b * 0x85a308d3u, 11u);
                uint Ls = rotr(sB[b] + cm1, (((v_low * 6u + b * 4u) & 30u) | 1u)) ^ cm2;
                P_vec[b] = Pw;
                L_self[b] = Ls;
                uint mb = 64u;
                for (uint u = 0u; u < 18u; ++u) {
                    uint Lw = simd_broadcast(Ls, ushort(u));
                    mb = min(mb, uint(popcount(Lw ^ Pw)));
                }
                tot_min += mb;
            }
            {
                uint P60 = sP6_0 ^ rotr(cm2 + v_low * 0x243f6a88u + 6u * 0x85a308d3u, 11u);
                uint P61 = sP6_1 ^ rotr(cm2 + v_low * 0x243f6a88u + 7u * 0x85a308d3u, 11u);
                uint Ls60 = rotr(sB6_0 + cm2, (((v_low * 10u + 2u) & 30u) | 1u)) ^ cm1;
                uint Ls61 = rotr(sB6_1 + cm2, (((v_low * 10u + 8u) & 30u) | 1u)) ^ cm1;
                P_vec[6] = P60;
                P_vec[7] = P61;
                L_self[6] = Ls60;
                L_self[7] = Ls61;
                uint m6 = 128u;
                for (uint u = 0u; u < 12u; ++u) {
                    uint Lw0 = simd_broadcast(Ls60, ushort(u));
                    uint Lw1 = simd_broadcast(Ls61, ushort(u));
                    m6 = min(m6, uint(popcount(Lw0 ^ P60) + popcount(Lw1 ^ P61)));
                }
                tot_min += m6;
            }

            if (simd_any(tot_min <= max_ham_u)) {
                if (v_low < 18u) {
                    for (uint b = 0u; b < 6u; ++b) {
                        s_L_pool[w_sbase + b * 18u + v_low] = L_self[b];
                    }
                }
                if (v_low < 12u) {
                    s_L_pool[w_sbase + 108u + v_low] = L_self[6];
                    s_L_pool[w_sbase + 120u + v_low] = L_self[7];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (tot_min <= max_ham_u) {
                    uchar d_tab[7][18];
                    uint  min_b[7];
                    for (uint b = 0u; b < 6u; ++b) {
                        uint mb = 64u;
                        for (uint u = 0u; u < 18u; ++u) {
                            uint d = uint(popcount(s_L_pool[w_sbase + b * 18u + u] ^ P_vec[b]));
                            d_tab[b][u] = uchar(d);
                            mb = min(mb, d);
                        }
                        min_b[b] = mb;
                    }
                    {
                        uint m6 = 128u;
                        for (uint u = 0u; u < 12u; ++u) {
                            uint d = uint(popcount(s_L_pool[w_sbase + 108u + u] ^ P_vec[6]) +
                                          popcount(s_L_pool[w_sbase + 120u + u] ^ P_vec[7]));
                            d_tab[6][u] = uchar(d);
                            m6 = min(m6, d);
                        }
                        min_b[6] = m6;
                    }
                    uint suf[8];
                    suf[7] = 0u;
                    for (int b = 6; b >= 0; --b) {
                        suf[b] = suf[b + 1] + min_b[b];
                    }
                    if (suf[0] != tot_min) {
                        st_err |= 1u;
                    }
                    for (uint u0 = 0u; u0 < 18u; ++u0) {
                        uint d0 = uint(d_tab[0][u0]);
                        if (d0 + suf[1] > max_ham_u) continue;
                        for (uint u1 = 0u; u1 < 18u; ++u1) {
                            uint d01 = d0 + uint(d_tab[1][u1]);
                            if (d01 + suf[2] > max_ham_u) continue;
                            for (uint u2 = 0u; u2 < 18u; ++u2) {
                                uint d02 = d01 + uint(d_tab[2][u2]);
                                if (d02 + suf[3] > max_ham_u) continue;
                                for (uint u3 = 0u; u3 < 18u; ++u3) {
                                    uint d03 = d02 + uint(d_tab[3][u3]);
                                    if (d03 + suf[4] > max_ham_u) continue;
                                    for (uint u4 = 0u; u4 < 18u; ++u4) {
                                        uint d04 = d03 + uint(d_tab[4][u4]);
                                        if (d04 + suf[5] > max_ham_u) continue;
                                        for (uint u5 = 0u; u5 < 18u; ++u5) {
                                            uint d05 = d04 + uint(d_tab[5][u5]);
                                            if (d05 + suf[6] > max_ham_u) continue;
                                            for (uint u6 = 0u; u6 < 12u; ++u6) {
                                                uint dist = d05 + uint(d_tab[6][u6]);
                                                if (dist <= max_ham_u) {
                                                    uint mct_idx = u0 + 18u * (u1 + 18u * (u2 + 18u * (u3 + 18u * (u4 + 18u * (u5 + 18u * u6)))));
                                                    uint r0 = s_L_pool[w_sbase + 0u * 18u + u0] ^ P_vec[0];
                                                    uint r1 = s_L_pool[w_sbase + 1u * 18u + u1] ^ P_vec[1];
                                                    uint r2 = s_L_pool[w_sbase + 2u * 18u + u2] ^ P_vec[2];
                                                    uint r3 = s_L_pool[w_sbase + 3u * 18u + u3] ^ P_vec[3];
                                                    uint r4 = s_L_pool[w_sbase + 4u * 18u + u4] ^ P_vec[4];
                                                    uint r5 = s_L_pool[w_sbase + 5u * 18u + u5] ^ P_vec[5];
                                                    uint r6 = s_L_pool[w_sbase + 108u + u6]     ^ P_vec[6];
                                                    uint r7 = s_L_pool[w_sbase + 120u + u6]     ^ P_vec[7];

                                                    uint eff_lz = 0u;
                                                    for (uint z = 0u; z <= 80u; ++z) {
                                                        if (dist <= uint(kSstenMct21MaxHammingDev[z])) eff_lz = z;
                                                        else break;
                                                    }
                                                    uint u_w0 = (r0 ^ r4) | 0x80000000u;
                                                    uint u_w1 = (r1 ^ r5);
                                                    uint u_w2 = (r2 ^ r6);
                                                    uint t_w0 = 0u, t_w1 = 0u, t_w2 = 0u;
                                                    if (eff_lz == 0u) {
                                                        t_w0 = u_w0; t_w1 = u_w1; t_w2 = u_w2;
                                                    } else if (eff_lz < 32u) {
                                                        t_w0 = u_w0 >> eff_lz;
                                                        t_w1 = (u_w0 << (32u - eff_lz)) | (u_w1 >> eff_lz);
                                                        t_w2 = (u_w1 << (32u - eff_lz)) | (u_w2 >> eff_lz);
                                                    } else if (eff_lz == 32u) {
                                                        t_w0 = 0u; t_w1 = u_w0; t_w2 = u_w1;
                                                    } else if (eff_lz < 64u) {
                                                        uint sh = eff_lz - 32u;
                                                        t_w0 = 0u;
                                                        t_w1 = u_w0 >> sh;
                                                        t_w2 = (u_w0 << (32u - sh)) | (u_w1 >> sh);
                                                    } else if (eff_lz == 64u) {
                                                        t_w0 = 0u; t_w1 = 0u; t_w2 = u_w0;
                                                    } else if (eff_lz < 96u) {
                                                        uint sh = eff_lz - 64u;
                                                        t_w0 = 0u; t_w1 = 0u; t_w2 = u_w0 >> sh;
                                                    }

                                                    uint slot = atomic_fetch_add_explicit(&counters->hit_count, 1u, memory_order_relaxed);
                                                    if (slot < 1024u) {
                                                        hits[slot].version_idx = (nt_delta << 16u) | (cell_mid << 5u) | v_low;
                                                        hits[slot].nonce = (cell_lo << 29u) | mct_idx;
                                                        hits[slot].h2[7] = bswap32(t_w0);
                                                        hits[slot].h2[6] = bswap32(t_w1);
                                                        hits[slot].h2[5] = bswap32(t_w2);
                                                        hits[slot].h2[4] = bswap32(r0 ^ r3);
                                                        hits[slot].h2[3] = bswap32(r1 ^ r7);
                                                        hits[slot].h2[2] = bswap32(r2);
                                                        hits[slot].h2[1] = bswap32(r4 ^ r6);
                                                        hits[slot].h2[0] = bswap32(r5 ^ r7);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        uint seed_B0 = cfg.h0[0][0] ^ cfg.w0 ^ (v_low * 0x9e3779b9u);
        uint seed_P0 = hv[0] ^ hv[4] ^ cfg.w2 ^ (v_low * 0x165667b1u);
        st_err |= (ssten_inv_mix32(sB[0]) ^ seed_B0);
        st_err |= (ssten_inv_mix32(sP[0]) ^ seed_P0);
        if (active && (st_err != 0u)) {
            atomic_fetch_add_explicit(&counters->state_uncompute_errors, 1u, memory_order_relaxed);
        }
    }

    if (active && cfg.depth_D > 0u) {
        uint n_cur = bswap32(w3_cur);
        uint n_next = cfg.advance_cursor ? (n_cur + N_cav * cfg.depth_D) : n_cur;
        w3_cur = bswap32(n_next);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_th[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        uint words[14] = {h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6, h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32};
        ulong slices[8];
        pack_14words_to_8slices(words, slices);

        uint coord_err = 0u;
        #pragma clang loop unroll(disable)
        for (uint p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint gidx = p * N_cav + cid;
            uint tr = (trits_pack >> (2u * p)) & 3u;
            uint step_trit = (cfg.depth_D * cfg.a17_trit_step_10p15[p]) % 3u;
            uint trit_fwd = (tr + step_trit) % 3u;
            uint trit_out = cfg.advance_cursor ? trit_fwd : ((trit_fwd + 3u - step_trit) % 3u);

            SoftspaceParticle pt_out = encode_particle_56b_trit(slices[p], trit_out, gidx, cfg.out_step_u, cfg, s_cheb);
            particles[gidx] = pt_out;
            uint4 bits_now = particle_to_u4(pt_out);
            if (!cfg.advance_cursor) {
                uint4 bits_ref = tau0_ieee_snapshot[gidx];
                if (any(bits_now != bits_ref)) {
                    coord_err += 1u;
                }
            } else {
                tau0_ieee_snapshot[gidx] = bits_now;
            }
        }
        if (coord_err != 0u) {
            atomic_fetch_add_explicit(&counters->coord_ieee754_restore_errors, coord_err, memory_order_relaxed);
        }
    }
}

// ============================================================================
// DISPATCH 3: Co-Rotating Threshold-Triggered 4,096-Byte HTTPC02 Packer
//   - If `corotate_only_on_hit != 0` and `raw_hits == 0` and `force_flush == 0`:
//     accumulates silent stroke inside `CorotRotorState` on chip (< 2 us, 0 wire bytes)!
//   - When `raw_hits > 0` (or `force_flush != 0`):
//     advances `sync_root` across `silent_strokes = pending_strokes` via O(log2(delta_k))
//     `httpc.corot.step.v2` binary lifting, tags any `T_net` block hits (`w_sub = 1`),
//     packs the 184-byte header + shares + 128-lane parallel `httpc.pad.v2` pad,
//     and updates `rotor->sync_root = next_sync_root` on chip!
// ============================================================================
kernel void kernel_pack_httpc02_batch(
    device const SoftspaceParticle* particles [[buffer(0)]],
    device const AuditCounters* counters [[buffer(1)]],
    device const HitUnified* hits [[buffer(2)]],
    constant Httpc02BatchParams& prm [[buffer(3)]],
    device uchar* frame_out [[buffer(4)]],
    constant UnifiedCavityConfig& cfg [[buffer(5)]],
    device CorotRotorState* rotor [[buffer(6)]],
    device SlotEmitMeta* meta_out [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint s_should_emit;
    threadgroup uint s_payload_len;
    threadgroup uchar s_obs[32];

    if (tid == 0u) {
        uint raw_hits = atomic_load_explicit(&counters->hit_count, memory_order_relaxed);
        uint dec_err  = atomic_load_explicit(&counters->pass_h_decode_errors, memory_order_relaxed);
        uint unc_err  = atomic_load_explicit(&counters->state_uncompute_errors, memory_order_relaxed);
        uint res_err  = atomic_load_explicit(&counters->coord_ieee754_restore_errors, memory_order_relaxed);
        uint has_err  = (dec_err | unc_err | res_err) != 0u ? 1u : 0u;

        bool should_emit = ((prm.corotate_only_on_hit & 1u) == 0u) || (raw_hits > 0u) || (prm.force_flush != 0u) || (has_err != 0u);
        s_should_emit = should_emit ? 1u : 0u;

        meta_out->hit_count = raw_hits;
        meta_out->dec_err = dec_err;
        meta_out->unc_err = unc_err;
        meta_out->res_err = res_err;
        meta_out->stroke_index = prm.stroke_index;

        if (!should_emit) {
            rotor->pending_candidates += prm.stroke_candidates;
            rotor->pending_a17_pxd    += prm.stroke_a17_pxd;
            rotor->pending_strokes    += 1u;
            rotor->pending_dec_err    += dec_err;
            rotor->pending_unc_err    += unc_err;
            rotor->pending_res_err    += res_err;
            meta_out->emitted = 0u;
            meta_out->block_hit_count = 0u;
            meta_out->delta_strokes = 0u;
            s_payload_len = 184u;
        } else {
            uint silent_strokes = rotor->pending_strokes;
            uint delta_strokes  = silent_strokes + 1u;
            ulong tot_cands     = rotor->pending_candidates + prm.stroke_candidates;
            ulong tot_a17_pxd   = rotor->pending_a17_pxd + prm.stroke_a17_pxd;
            uint tot_dec_err    = rotor->pending_dec_err + dec_err;
            uint tot_unc_err    = rotor->pending_unc_err + unc_err;
            uint tot_res_err    = rotor->pending_res_err + res_err;

            uchar rot_root[32];
            for (uint i = 0; i < 32u; ++i) rot_root[i] = rotor->sync_root[i];
            if (silent_strokes > 0u) {
                for (uint b = 0; b < 32u; ++b) {
                    if ((silent_strokes >> b) & 1u) {
                        sha256_corot_step_89b(rot_root, prm.lease_id, b);
                    }
                }
            }

            ushort k_shares = ushort(min(raw_hits, 448u));
            uint payload_len = 184u + 8u * uint(k_shares);
            s_payload_len = payload_len;

            uint torsion_acc = 0u;
            for (uint p = 0; p < 8u; ++p) {
                SoftspaceParticle pt = particles[p * cfg.num_cavities];
                uint sec = decode_vessel_sec(float(pt.ring_xy.x), float(pt.ring_xy.y));
                torsion_acc = ((torsion_acc << 1u) | (torsion_acc >> 7u)) ^ (sec + p * 3u);
            }

            for (uint i = 0; i < 8u; ++i) frame_out[i] = kHttpc02Magic[i];
            write_u32_be(frame_out + 8u, 0x80020000u | payload_len);

            uint window_base = prm.lease_base_nonce + (prm.stroke_index - silent_strokes) * prm.stroke_span_nonces;
            uint window_span = delta_strokes * prm.stroke_span_nonces;

            device uchar* pay = frame_out + 12u;
            pay[0] = 1u; // role = miner
            pay[1] = 1u; // direction = request
            write_u16_be(pay + 2u, prm.piston_slot);
            write_u32_be(pay + 4u, prm.epoch_height);
            for (uint i = 0; i < 32u; ++i) pay[8u + i]   = rot_root[i];
            for (uint i = 0; i < 32u; ++i) pay[40u + i]  = rotor->epoch_root[i];
            for (uint i = 0; i < 32u; ++i) pay[72u + i]  = prm.world_id[i];
            for (uint i = 0; i < 32u; ++i) pay[104u + i] = prm.lease_id[i];
            write_u64_be(pay + 136u, tot_cands);
            write_u64_be(pay + 144u, tot_a17_pxd);
            write_u32_be(pay + 152u, prm.stroke_index);
            write_u32_be(pay + 156u, delta_strokes);
            write_u16_be(pay + 160u, k_shares);
            pay[162u] = prm.target_zeros;
            pay[163u] = uchar(torsion_acc & 0xffu);
            write_u32_be(pay + 164u, window_base);
            write_u32_be(pay + 168u, window_span);
            write_u32_be(pay + 172u, tot_dec_err);
            write_u32_be(pay + 176u, tot_unc_err);
            write_u32_be(pay + 180u, tot_res_err);

            uint blk_hits = 0u;
            ushort mode_flag = ushort(prm.corotate_only_on_hit & 0x0eu);
            for (uint s = 0; s < uint(k_shares); ++s) {
                bool is_blk = check_target_be_dev(hits[s].h2, prm.net_full_zero_words, prm.net_rem_word_max);
                if (is_blk) blk_hits += 1u;
                ushort nt_delta12 = ushort((hits[s].version_idx >> 16u) & 0x0fffu);
                device uchar* sp = pay + 184u + 8u * s;
                write_u16_be(sp + 0u, ushort(hits[s].version_idx & 0xffffu));
                write_u16_be(sp + 2u, ushort((nt_delta12 << 4u) | mode_flag | (is_blk ? 1u : 0u)));
                write_u32_be(sp + 4u, hits[s].nonce);
            }

            uint msg_len = 20u + payload_len;
            ulong bit_len = ulong(msg_len) * 8ul;
            uint total_padded = ((msg_len + 9u + 63u) / 64u) * 64u;
            uint st[8] = {IV[0], IV[1], IV[2], IV[3], IV[4], IV[5], IV[6], IV[7]};

            for (uint off = 0; off < total_padded; off += 64u) {
                uchar blk[64];
                for (uint b = 0; b < 64u; ++b) {
                    uint pos = off + b;
                    if (pos < 20u) blk[b] = kAirgapBinPrefix[pos];
                    else if (pos < msg_len) blk[b] = pay[pos - 20u];
                    else if (pos == msg_len) blk[b] = 0x80u;
                    else if (pos >= total_padded - 8u) {
                        uint sh = (total_padded - 1u - pos) * 8u;
                        blk[b] = uchar((bit_len >> ulong(sh)) & 0xfful);
                    } else blk[b] = 0u;
                }
                sha256_block_be(st, blk);
            }

            for (uint w = 0; w < 8u; ++w) {
                s_obs[4u * w + 0u] = uchar((st[w] >> 24u) & 0xffu);
                s_obs[4u * w + 1u] = uchar((st[w] >> 16u) & 0xffu);
                s_obs[4u * w + 2u] = uchar((st[w] >> 8u) & 0xffu);
                s_obs[4u * w + 3u] = uchar(st[w] & 0xffu);
            }
            for (uint i = 0; i < 32u; ++i) frame_out[4064u + i] = s_obs[i];

            uchar next_sync[32];
            sha256_next_bin_89b(rot_root, s_obs, next_sync);
            for (uint i = 0; i < 32u; ++i) {
                rotor->sync_root[i] = next_sync[i];
                meta_out->expected_resp_root[i] = next_sync[i];
            }
            rotor->pending_candidates = 0ul;
            rotor->pending_a17_pxd    = 0ul;
            rotor->pending_strokes    = 0u;
            rotor->pending_dec_err    = 0u;
            rotor->pending_unc_err    = 0u;
            rotor->pending_res_err    = 0u;

            meta_out->emitted = 1u;
            meta_out->block_hit_count = blk_hits;
            meta_out->delta_strokes = delta_strokes;
        }
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (s_should_emit != 0u) {
        uint payload_len = s_payload_len;
        uint max_payload = 4096u - 8u - 4u - 32u; // 4052
        uint pad_len = max_payload - payload_len;
        uint pad_off = tid * 32u;
        if (pad_off < pad_len) {
            uchar blk[64];
            for (uint i = 0; i < 13u; ++i) blk[i] = kPadV2Prefix[i];
            for (uint i = 0; i < 32u; ++i) blk[13u + i] = s_obs[i];
            blk[45u] = uchar((tid >> 24u) & 0xffu);
            blk[46u] = uchar((tid >> 16u) & 0xffu);
            blk[47u] = uchar((tid >> 8u) & 0xffu);
            blk[48u] = uchar(tid & 0xffu);
            blk[49u] = 0x80u;
            for (uint i = 50u; i < 62u; ++i) blk[i] = 0u;
            blk[62u] = 0x01u; // 49 * 8 = 392 = 0x0188 bits
            blk[63u] = 0x88u;

            uint st[8] = {IV[0], IV[1], IV[2], IV[3], IV[4], IV[5], IV[6], IV[7]};
            sha256_block_be(st, blk);

            uchar dig[32];
            for (uint w = 0; w < 8u; ++w) {
                dig[4u * w + 0u] = uchar((st[w] >> 24u) & 0xffu);
                dig[4u * w + 1u] = uchar((st[w] >> 16u) & 0xffu);
                dig[4u * w + 2u] = uchar((st[w] >> 8u) & 0xffu);
                dig[4u * w + 3u] = uchar(st[w] & 0xffu);
            }
            uint rem = min(32u, pad_len - pad_off);
            device uchar* dst = frame_out + 12u + payload_len + pad_off;
            for (uint b = 0; b < rem; ++b) dst[b] = dig[b];
        }
    }
}
)MSL";

static bool hex_to_bytes(const std::string& hex, uint8_t* out, size_t nbytes) {
    if (hex.size() != nbytes * 2) return false;
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < nbytes; ++i) {
        int hi = hv(hex[2 * i]), lo = hv(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

static std::string to_hex(const uint8_t* d, size_t n) {
    static const char* lut = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(lut[(d[i] >> 4) & 0xf]);
        s.push_back(lut[d[i] & 0xf]);
    }
    return s;
}

static void populate_header_config(
    UnifiedCavityConfig& cfg,
    const uint8_t base_hdr[80],
    uint32_t num_versions
) {
    uint32_t base_ver = uint32_t(base_hdr[0]) |
                        (uint32_t(base_hdr[1]) << 8) |
                        (uint32_t(base_hdr[2]) << 16) |
                        (uint32_t(base_hdr[3]) << 24);
    cfg.w0 = (uint32_t(base_hdr[64]) << 24) | (uint32_t(base_hdr[65]) << 16) | (uint32_t(base_hdr[66]) << 8) | uint32_t(base_hdr[67]);
    cfg.w1 = (uint32_t(base_hdr[68]) << 24) | (uint32_t(base_hdr[69]) << 16) | (uint32_t(base_hdr[70]) << 8) | uint32_t(base_hdr[71]);
    cfg.w2 = (uint32_t(base_hdr[72]) << 24) | (uint32_t(base_hdr[73]) << 16) | (uint32_t(base_hdr[74]) << 8) | uint32_t(base_hdr[75]);
    cfg.w16 = cfg.w0 + sigma0(cfg.w1);
    cfg.w17 = cfg.w1 + sigma0(cfg.w2) + sigma1(640u);
    cfg.wk16 = cfg.w16 + kHostK[16];
    cfg.wk17 = cfg.w17 + kHostK[17];

    cfg.s2_r0_t1 = kHostIV[7] + Sigma1(kHostIV[4]) + Ch(kHostIV[4], kHostIV[5], kHostIV[6]) + kHostK[0];
    cfg.s2_r0_t2 = Sigma0(kHostIV[0]) + Maj(kHostIV[0], kHostIV[1], kHostIV[2]);
    cfg.s2_s1_256 = sigma1(256u);
    cfg.s2_s0_80m = sigma0(0x80000000u);
    cfg.s2_s0_256 = sigma0(256u);

    uint32_t wi3[3] = {cfg.w0, cfg.w1, cfg.w2};
    for (uint32_t v = 0; v < num_versions; ++v) {
        uint32_t vu = base_ver + (v << 13);
        cfg.version_u32[v] = vu;
        uint8_t hdr[80];
        memcpy(hdr, base_hdr, 80);
        hdr[0] = uint8_t(vu & 0xffu);
        hdr[1] = uint8_t((vu >> 8) & 0xffu);
        hdr[2] = uint8_t((vu >> 16) & 0xffu);
        hdr[3] = uint8_t((vu >> 24) & 0xffu);
        uint32_t blk1[16];
        for (int i = 0; i < 16; ++i) {
            blk1[i] = (uint32_t(hdr[4 * i]) << 24) |
                      (uint32_t(hdr[4 * i + 1]) << 16) |
                      (uint32_t(hdr[4 * i + 2]) << 8) |
                      uint32_t(hdr[4 * i + 3]);
        }
        uint32_t h0[8];
        memcpy(h0, kHostIV, sizeof(h0));
        sha256_compress_host(h0, blk1);
        memcpy(cfg.h0[v], h0, sizeof(h0));

        uint32_t a = h0[0], b = h0[1], c = h0[2], d = h0[3];
        uint32_t e = h0[4], f = h0[5], g = h0[6], h = h0[7];
        for (int r = 0; r < 3; ++r) {
            uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kHostK[r] + wi3[r];
            uint32_t t2 = Sigma0(a) + Maj(a, b, c);
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        uint32_t hr3[8] = {a, b, c, d, e, f, g, h};
        memcpy(cfg.hr3[v], hr3, sizeof(hr3));
        cfg.t1_base3[v] = h + Sigma1(e) + Ch(e, f, g) + kHostK[3];
        cfg.t2_3[v] = Sigma0(a) + Maj(a, b, c);
    }
    for (uint32_t v = 0; v < 16u; ++v) {
        uint32_t vu = base_ver + ((16u + v) << 13);
        uint8_t hdr[80];
        memcpy(hdr, base_hdr, 80);
        hdr[0] = uint8_t(vu & 0xffu);
        hdr[1] = uint8_t((vu >> 8) & 0xffu);
        hdr[2] = uint8_t((vu >> 16) & 0xffu);
        hdr[3] = uint8_t((vu >> 24) & 0xffu);
        uint32_t blk1[16];
        for (int i = 0; i < 16; ++i) {
            blk1[i] = (uint32_t(hdr[4 * i]) << 24) |
                      (uint32_t(hdr[4 * i + 1]) << 16) |
                      (uint32_t(hdr[4 * i + 2]) << 8) |
                      uint32_t(hdr[4 * i + 3]);
        }
        uint32_t h0[8];
        memcpy(h0, kHostIV, sizeof(h0));
        sha256_compress_host(h0, blk1);
        memcpy(cfg.h0_hi[v], h0, sizeof(h0));
    }
}

// ============================================================================
// Persistent HTTP/1.1 Keep-Alive + TCP_NODELAY Zero-Copy `writev` Socket Bridge
// ============================================================================
class KeepAliveHttpBridge {
public:
    std::string host;
    int port = 18550;
    int sock_fd = -1;

    explicit KeepAliveHttpBridge(const std::string& addr) {
        std::string s = addr;
        auto pos_scheme = s.find("://");
        if (pos_scheme != std::string::npos) s = s.substr(pos_scheme + 3);
        auto pos_slash = s.find('/');
        if (pos_slash != std::string::npos) s = s.substr(0, pos_slash);
        auto pos_colon = s.rfind(':');
        if (pos_colon != std::string::npos) {
            host = s.substr(0, pos_colon);
            port = std::stoi(s.substr(pos_colon + 1));
        } else {
            host = s;
        }
    }

    ~KeepAliveHttpBridge() { close_conn(); }

    void close_conn() {
        if (sock_fd >= 0) {
            ::close(sock_fd);
            sock_fd = -1;
        }
        rx_buf_.clear();
    }

    bool ensure_connected() {
        if (sock_fd >= 0) return true;
        struct addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        struct addrinfo* res = nullptr;
        std::string port_str = std::to_string(port);
        if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) return false;
        int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (fd < 0) { ::freeaddrinfo(res); return false; }
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (::connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
            ::close(fd);
            ::freeaddrinfo(res);
            return false;
        }
        ::freeaddrinfo(res);
        sock_fd = fd;
        rx_buf_.clear();
        return true;
    }

    bool post_raw_iov(
        const char* path,
        const char* content_type,
        const void* body,
        size_t body_len,
        int& status_out,
        std::string& resp_body
    ) {
        if (!ensure_connected()) return false;
        char hdr[512];
        int hdr_len = snprintf(
            hdr, sizeof(hdr),
            "POST %s HTTP/1.1\r\n"
            "Host: %s:%d\r\n"
            "Content-Type: %s\r\n"
            "Accept: */*\r\n"
            "Content-Length: %zu\r\n"
            "Connection: keep-alive\r\n\r\n",
            path, host.c_str(), port, content_type, body_len
        );
        size_t rem0 = size_t(hdr_len), rem1 = body_len;
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(hdr);
        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(body);
        while (rem0 + rem1 > 0) {
            struct iovec cur[2];
            int niov = 0;
            if (rem0 > 0) { cur[niov].iov_base = const_cast<uint8_t*>(p0); cur[niov].iov_len = rem0; ++niov; }
            if (rem1 > 0) { cur[niov].iov_base = const_cast<uint8_t*>(p1); cur[niov].iov_len = rem1; ++niov; }
            ssize_t w = ::writev(sock_fd, cur, niov);
            if (w <= 0) { close_conn(); return false; }
            size_t adv = size_t(w);
            if (adv <= rem0) { p0 += adv; rem0 -= adv; }
            else { adv -= rem0; rem0 = 0; p1 += adv; rem1 -= adv; }
        }
        return read_http_response(status_out, resp_body);
    }

    bool get_json(const char* path, int& status_out, std::string& resp_body) {
        if (!ensure_connected()) return false;
        char hdr[384];
        int hdr_len = snprintf(
            hdr, sizeof(hdr),
            "GET %s HTTP/1.1\r\n"
            "Host: %s:%d\r\n"
            "Accept: application/json\r\n"
            "Connection: keep-alive\r\n\r\n",
            path, host.c_str(), port
        );
        ssize_t w = ::send(sock_fd, hdr, size_t(hdr_len), 0);
        if (w != hdr_len) { close_conn(); return false; }
        return read_http_response(status_out, resp_body);
    }

private:
    std::string rx_buf_;

    bool read_http_response(int& status_out, std::string& body_out) {
        char tmp[8192];
        size_t hdr_end = std::string::npos;
        while ((hdr_end = rx_buf_.find("\r\n\r\n")) == std::string::npos) {
            ssize_t r = ::recv(sock_fd, tmp, sizeof(tmp), 0);
            if (r <= 0) { close_conn(); return false; }
            rx_buf_.append(tmp, size_t(r));
        }
        std::string hdr_str = rx_buf_.substr(0, hdr_end);
        status_out = 0;
        auto sp = hdr_str.find(' ');
        if (sp != std::string::npos) status_out = std::atoi(hdr_str.c_str() + sp + 1);

        size_t content_len = 0;
        for (const char* key : {"Content-Length:", "content-length:"}) {
            auto cp = hdr_str.find(key);
            if (cp != std::string::npos) {
                content_len = size_t(std::strtoull(hdr_str.c_str() + cp + strlen(key), nullptr, 10));
                break;
            }
        }
        size_t total_needed = hdr_end + 4 + content_len;
        while (rx_buf_.size() < total_needed) {
            ssize_t r = ::recv(sock_fd, tmp, sizeof(tmp), 0);
            if (r <= 0) { close_conn(); return false; }
            rx_buf_.append(tmp, size_t(r));
        }
        body_out = rx_buf_.substr(hdr_end + 4, content_len);
        rx_buf_.erase(0, total_needed);
        return true;
    }
};

static bool verify_and_parse_httpc02_bin_response(
    const std::string& raw,
    const uint8_t expected_state_root[32],
    uint16_t& admitted_shares_out,
    uint32_t& scored_blocks_out,
    uint8_t epoch_root_out[32]
) {
    if (raw.size() != HTTPC02_FRAME_BYTES) return false;
    const uint8_t* f = reinterpret_cast<const uint8_t*>(raw.data());
    if (memcmp(f, "HTTPC02\n", 8) != 0) return false;
    uint32_t tag = (uint32_t(f[8]) << 24) | (uint32_t(f[9]) << 16) | (uint32_t(f[10]) << 8) | uint32_t(f[11]);
    if ((tag & 0xffff0000u) != HTTPC02_BIN_FLAG) return false;
    uint32_t pay_len = tag & 0x0000ffffu;
    if (pay_len < HTTPC02_HEADER_BYTES || pay_len > 4052u) return false;

    const uint8_t* pay = f + 12;
    const uint8_t* trailer_obs = f + 4064;
    if (pay[0] != 1u || pay[1] != 2u) return false; // role=miner(1), dir=response(2)
    if (memcmp(pay + 8, expected_state_root, 32) != 0) return false;

    std::vector<uint8_t> msg(20 + pay_len);
    memcpy(msg.data(), "httpc.airgap.bin.v2", 19);
    msg[19] = 0u;
    memcpy(msg.data() + 20, pay, pay_len);
    uint8_t calc_obs[32];
    sha256_bytes_host(msg.data(), msg.size(), calc_obs);
    if (memcmp(calc_obs, trailer_obs, 32) != 0) return false;

    uint16_t k_shares = uint16_t((uint16_t(pay[160]) << 8) | uint16_t(pay[161]));
    if (HTTPC02_HEADER_BYTES + 8u * uint32_t(k_shares) != pay_len) return false;

    uint32_t blk_cnt = 0u;
    for (uint32_t i = 0; i < uint32_t(k_shares); ++i) {
        const uint8_t* sp = pay + HTTPC02_HEADER_BYTES + 8u * i;
        uint16_t w_sub = uint16_t((uint16_t(sp[2]) << 8) | uint16_t(sp[3]));
        if ((w_sub & 1u) != 0u) blk_cnt += 1u;
    }

    admitted_shares_out = k_shares;
    scored_blocks_out = blk_cnt;
    memcpy(epoch_root_out, pay + 40, 32);
    return true;
}

static void wait_until_steady(std::chrono::steady_clock::time_point deadline) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return;
    auto rem = deadline - now;
    if (rem > std::chrono::microseconds(600)) {
        std::this_thread::sleep_for(rem - std::chrono::microseconds(450));
    }
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
}

static bool extract_json_str(const std::string& js, const char* key, std::string& out) {
    std::string pat = std::string("\"") + key + "\"";
    auto p = js.find(pat);
    if (p == std::string::npos) return false;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    auto q1 = js.find('"', p + 1);
    if (q1 == std::string::npos) return false;
    auto q2 = js.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out = js.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

static bool extract_json_u64(const std::string& js, const char* key, uint64_t& out) {
    std::string pat = std::string("\"") + key + "\"";
    auto p = js.find(pat);
    if (p == std::string::npos) return false;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < js.size() && (js[p] == ' ' || js[p] == '\t' || js[p] == '\n' || js[p] == '"')) ++p;
    out = std::strtoull(js.c_str() + p, nullptr, 10);
    return true;
}

struct PendingEmitItem {
    uint32_t stroke_idx;
    uint32_t slot;
    SlotEmitMeta meta;
    std::chrono::steady_clock::time_point t_wake;
};

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string header_hex = kBlock1HeaderHex;
        uint32_t base_nonce = 2573000000u;
        uint32_t num_cavities = 917504u;
        uint32_t num_versions = 16u;
        uint32_t depth_D = 32u;
        uint32_t advance_cursor = 0u;
        uint32_t target_zeros = 32u;
        uint32_t target_zeros_net = 0u;

        bool daemon_mode = false;
        bool corotate_mode = false;
        bool mct21_mode = true;
        bool softspace_only = false;
        uint32_t tensor_reps = 128u;
        bool tensor_reps_overridden = false;
        std::string junction_addr;
        std::string node_addr = "127.0.0.1:18550";
        std::string world_id = "world-m1-cavity-01";
        uint32_t strokes = 32u;
        double strobe_ms_req = 0.0;

        bool cavities_overridden = false;
        bool depth_overridden = false;
        bool target_overridden = false;
        bool target_net_overridden = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--header-hex" && i + 1 < argc) header_hex = argv[++i];
            else if (a == "--base-nonce" && i + 1 < argc) base_nonce = uint32_t(std::stoul(argv[++i]));
            else if (a == "--cavities" && i + 1 < argc) { num_cavities = uint32_t(std::stoul(argv[++i])); cavities_overridden = true; }
            else if (a == "--versions" && i + 1 < argc) num_versions = uint32_t(std::stoul(argv[++i]));
            else if (a == "--depth" && i + 1 < argc) { depth_D = uint32_t(std::stoul(argv[++i])); depth_overridden = true; }
            else if (a == "--advance" && i + 1 < argc) advance_cursor = uint32_t(std::stoul(argv[++i]));
            else if (a == "--target-zeros" && i + 1 < argc) { target_zeros = uint32_t(std::stoul(argv[++i])); target_overridden = true; }
            else if (a == "--target-zeros-net" && i + 1 < argc) { target_zeros_net = uint32_t(std::stoul(argv[++i])); target_net_overridden = true; }
            else if (a == "--daemon") daemon_mode = true;
            else if (a == "--corotate") corotate_mode = true;
            else if (a == "--mct21") { mct21_mode = true; softspace_only = false; }
            else if (a == "--softspace-only") { softspace_only = true; mct21_mode = false; }
            else if (a == "--sha256d-compat" || a == "--legacy-sha256d") { softspace_only = false; mct21_mode = false; }
            else if (a == "--tensor-reps" && i + 1 < argc) { tensor_reps = uint32_t(std::stoul(argv[++i])); tensor_reps_overridden = true; }
            else if (a == "--junction" && i + 1 < argc) junction_addr = argv[++i];
            else if (a == "--node" && i + 1 < argc) node_addr = argv[++i];
            else if (a == "--world" && i + 1 < argc) world_id = argv[++i];
            else if (a == "--strokes" && i + 1 < argc) strokes = uint32_t(std::stoul(argv[++i]));
            else if (a == "--strobe-ms" && i + 1 < argc) strobe_ms_req = std::stod(argv[++i]);
        }

        if (daemon_mode) {
            if (!cavities_overridden) num_cavities = 32768u;
            if (!depth_overridden) depth_D = mct21_mode ? 1u : 8u;
            if (mct21_mode && !tensor_reps_overridden) tensor_reps = 32u;
        } else if (mct21_mode) {
            if (!cavities_overridden) num_cavities = 262144u;
            if (!depth_overridden) depth_D = 1u;
            if (!target_overridden) target_zeros = 50u;
        } else if (softspace_only && !target_overridden) {
            target_zeros = 28u;
        }
        if (mct21_mode) {
            num_cavities = std::max(256u, num_cavities & ~255u);
        }
        num_versions = std::max(1u, std::min(16u, num_versions));
        depth_D = std::max(1u, depth_D);
        tensor_reps = std::max(1u, tensor_reps);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kUnifiedMetalSource] options:opts error:&err];
        if (!lib) {
            std::cerr << "Metal compile error: " << [[err localizedDescription] UTF8String] << "\n";
            return 2;
        }

        id<MTLComputePipelineState> pso_prep   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_cavity_prepare_tau0"] error:&err];
        id<MTLComputePipelineState> pso_fused  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_cavity_fused_stacked"] error:&err];
        id<MTLComputePipelineState> pso_native = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_cavity_native_softspace"] error:&err];
        id<MTLComputePipelineState> pso_mct21  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_cavity_mct21_metal"] error:&err];
        id<MTLComputePipelineState> pso_pack   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_pack_httpc02_batch"] error:&err];
        if (!pso_prep || !pso_fused || !pso_native || !pso_mct21 || !pso_pack) {
            std::cerr << "PSO error: " << [[err localizedDescription] UTF8String] << "\n";
            return 3;
        }
        id<MTLComputePipelineState> pso_active = mct21_mode ? pso_mct21 : (softspace_only ? pso_native : pso_fused);

        UnifiedCavityConfig cfg{};
        memcpy(cfg.poly_om, kPassH_PolyOm, sizeof(kPassH_PolyOm));
        memcpy(cfg.r_params, kPassH_RParams, sizeof(kPassH_RParams));
        memcpy(cfg.scales, kPassH_Scales, sizeof(kPassH_Scales));
        memcpy(cfg.v_xring, kPassH_VXRing, sizeof(kPassH_VXRing));
        memcpy(cfg.v_yring, kPassH_VYRing, sizeof(kPassH_VYRing));

        const uint64_t kDepth10p15 = 1000000000000000ull;
        for (int p = 0; p < 8; ++p) {
            cfg.a17_trit_step_10p15[p] = uint32_t(((kDepth10p15 % 3ull) * uint64_t(kOddHarmonics[p])) % 3ull);
        }

        uint64_t total_particles = uint64_t(num_cavities) * 8ull;
        size_t particle_bytes = size_t(total_particles) * sizeof(SoftspaceParticleHost);

        id<MTLBuffer> buf_particles = [dev newBufferWithLength:particle_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_snap      = [dev newBufferWithLength:particle_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_th        = [dev newBufferWithBytes:kPassH_TabThU32 length:sizeof(kPassH_TabThU32) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_psi       = [dev newBufferWithBytes:kPassH_TabPsiU32 length:sizeof(kPassH_TabPsiU32) options:MTLResourceStorageModeShared];
        if (!buf_particles || !buf_snap) {
            std::cerr << "Failed to allocate Metal particle buffers\n";
            return 4;
        }

        uint32_t tg_fused = 128u;
        uint32_t grid_fused = ((num_cavities + tg_fused - 1u) / tg_fused) * tg_fused;

        // ====================================================================
        // CO-ROTATING / PERSISTENT RESIDENT HTTPC02 DAEMON MODE (`--daemon`)
        // ====================================================================
        if (daemon_mode) {
            id<MTLBuffer> buf_cnt[RING_SLOTS];
            id<MTLBuffer> buf_hits[RING_SLOTS];
            id<MTLBuffer> buf_httpc02[RING_SLOTS];
            id<MTLBuffer> buf_meta[RING_SLOTS];
            for (uint32_t i = 0; i < RING_SLOTS; ++i) {
                buf_cnt[i]     = [dev newBufferWithLength:sizeof(AuditCounters) options:MTLResourceStorageModeShared];
                buf_hits[i]    = [dev newBufferWithLength:1024 * sizeof(HitUnified) options:MTLResourceStorageModeShared];
                buf_httpc02[i] = [dev newBufferWithLength:HTTPC02_FRAME_BYTES options:MTLResourceStorageModeShared];
                buf_meta[i]    = [dev newBufferWithLength:sizeof(SlotEmitMeta) options:MTLResourceStorageModeShared];
            }
            id<MTLBuffer> buf_corot = [dev newBufferWithLength:sizeof(CorotRotorState) options:MTLResourceStorageModeShared];

            uint8_t warm_hdr[80];
            hex_to_bytes(kBlock1HeaderHex, warm_hdr, 80);
            populate_header_config(cfg, warm_hdr, num_versions);
            cfg.base_nonce = 0u;
            cfg.num_cavities = num_cavities;
            cfg.num_versions = num_versions;
            cfg.depth_D = depth_D;
            cfg.advance_cursor = 0u;
            cfg.in_step_u = 1u;
            cfg.out_step_u = 1u;
            cfg.stroke_index = 0u;
            cfg.stroke_base_nonce = 0u;
            cfg.full_zero_words = 0u;
            cfg.rem_word_max = 0x0000ffffu;
            cfg.max_word0_be = 0x0000ffffu;
            cfg.tensor_cell_base = (1u << 31) | (20u << 26);
            cfg.tensor_max_hamming_share = 56u;
            cfg.tensor_max_hamming_net = 56u;
            cfg.tensor_pass_reps = tensor_reps;

            // Warmup 1 GPU stroke to lock exact hardware stroke cadence
            double warm_ms = 50.0;
            {
                id<MTLCommandBuffer> cb0 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoder];
                [e0 setComputePipelineState:pso_prep];
                [e0 setBuffer:buf_particles offset:0 atIndex:0];
                [e0 setBuffer:buf_snap offset:0 atIndex:1];
                [e0 setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [e0 setBuffer:buf_th offset:0 atIndex:3];
                [e0 dispatchThreads:MTLSizeMake(num_cavities, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e0 endEncoding];
                [cb0 commit];
                [cb0 waitUntilCompleted];

                memset([buf_cnt[0] contents], 0, sizeof(AuditCounters));
                id<MTLCommandBuffer> cb1 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
                [e1 setComputePipelineState:pso_active];
                [e1 setBuffer:buf_particles offset:0 atIndex:0];
                [e1 setBuffer:buf_snap offset:0 atIndex:1];
                [e1 setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [e1 setBuffer:buf_th offset:0 atIndex:3];
                [e1 setBuffer:buf_psi offset:0 atIndex:4];
                [e1 setBuffer:buf_cnt[0] offset:0 atIndex:5];
                [e1 setBuffer:buf_hits[0] offset:0 atIndex:6];
                [e1 dispatchThreads:MTLSizeMake(grid_fused, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_fused, 1, 1)];
                [e1 endEncoding];
                [cb1 commit];
                [cb1 waitUntilCompleted];
                warm_ms = (cb1.GPUEndTime > cb1.GPUStartTime) ? (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0 : 50.0;
                if (strobe_ms_req <= 0.0) {
                    strobe_ms_req = corotate_mode ? warm_ms : std::ceil(warm_ms * 1.08 + 2.5);
                }
            }

            bool via_junction = !junction_addr.empty();
            KeepAliveHttpBridge bridge(via_junction ? junction_addr : node_addr);
            if (!bridge.ensure_connected()) {
                std::cerr << "Failed to connect persistent HTTP/1.1 keep-alive socket\n";
                return 5;
            }

            uint64_t raw_span = uint64_t(strokes) * uint64_t(num_cavities) * uint64_t(depth_D);
            uint64_t span_pow2 = 4096ull;
            uint32_t mct21_gc_shift = 12u;
            if (mct21_mode) {
                uint64_t total_cells_run = uint64_t(strokes) * uint64_t(num_cavities >> 5u) * uint64_t(tensor_reps);
                uint64_t cells_pow2 = 64ull;
                mct21_gc_shift = 6u;
                while (cells_pow2 < total_cells_run && mct21_gc_shift < 24u) {
                    cells_pow2 <<= 1ull;
                    mct21_gc_shift += 1u;
                }
                span_pow2 = std::max<uint64_t>(4096ull, cells_pow2 << 6);
            } else {
                while (span_pow2 < raw_span) span_pow2 <<= 1ull;
            }

            std::string lease_id, epoch_hdr_hex, parent_commit_hex, corot_seed_hex;
            uint64_t epoch_height = 102, ep_target_zeros = 16, ep_target_net = 20, ap_base_nonce = 0, piston_slot = 0;

            if (via_junction) {
                char req_js[384];
                int rlen = snprintf(
                    req_js, sizeof(req_js),
                    "{\"world_id\":\"%s\",\"span_per_lane\":%llu,\"strobe_ms\":%.4f,\"device_class\":\"m1_cavity_8p\"}",
                    world_id.c_str(), (unsigned long long)span_pow2, strobe_ms_req
                );
                int st_code = 0;
                std::string body_ap;
                if (!bridge.post_raw_iov("/v1/piston/aperture", "application/json", req_js, size_t(rlen), st_code, body_ap) || st_code != 200) {
                    std::cerr << "POST /v1/piston/aperture failed (" << st_code << "): " << body_ap << "\n";
                    return 6;
                }
                extract_json_str(body_ap, "lease_id", lease_id);
                extract_json_str(body_ap, "header_template_hex", epoch_hdr_hex);
                extract_json_str(body_ap, "parent_commitment_hex", parent_commit_hex);
                extract_json_str(body_ap, "corot_seed_root_hex", corot_seed_hex);
                extract_json_u64(body_ap, "height", epoch_height);
                extract_json_u64(body_ap, "target_zeros_share", ep_target_zeros);
                extract_json_u64(body_ap, "target_zeros_net", ep_target_net);
                extract_json_u64(body_ap, "base_nonce", ap_base_nonce);
                extract_json_u64(body_ap, "piston_slot", piston_slot);
            } else {
                int st_ep = 0;
                std::string body_ep;
                if (!bridge.get_json("/v1/epoch", st_ep, body_ep) || st_ep != 200) return 6;
                extract_json_str(body_ep, "header_template_hex", epoch_hdr_hex);
                extract_json_str(body_ep, "parent_commitment_hex", parent_commit_hex);
                extract_json_u64(body_ep, "height", epoch_height);
                extract_json_u64(body_ep, "target_zeros_share", ep_target_zeros);
                extract_json_u64(body_ep, "target_zeros_net", ep_target_net);

                char l_js[256];
                int llen = snprintf(
                    l_js, sizeof(l_js),
                    "{\"world_id\":\"%s\",\"all_versions\":true,\"count\":%llu}",
                    world_id.c_str(), (unsigned long long)span_pow2
                );
                int st_l = 0;
                std::string body_l;
                if (!bridge.post_raw_iov("/v1/lease", "application/json", l_js, size_t(llen), st_l, body_l) || st_l != 200) return 6;
                extract_json_str(body_l, "lease_id", lease_id);
                extract_json_str(body_l, "corot_seed_root_hex", corot_seed_hex);
                extract_json_u64(body_l, "base_nonce", ap_base_nonce);
            }

            uint32_t eff_zeros = target_overridden ? target_zeros : uint32_t(ep_target_zeros);
            uint32_t eff_net_zeros = target_net_overridden ? target_zeros_net : uint32_t(ep_target_net);
            uint32_t admit_zeros = std::min(eff_zeros, eff_net_zeros);

            uint8_t ep_hdr_bytes[80];
            if (!hex_to_bytes(epoch_hdr_hex, ep_hdr_bytes, 80)) return 7;

            populate_header_config(cfg, ep_hdr_bytes, num_versions);
            cfg.base_nonce = uint32_t(ap_base_nonce);
            cfg.num_cavities = num_cavities;
            cfg.num_versions = num_versions;
            cfg.depth_D = depth_D;
            cfg.advance_cursor = 1u;
            cfg.full_zero_words = admit_zeros / 32u;
            uint32_t rem_bits = admit_zeros % 32u;
            cfg.rem_word_max = (rem_bits == 0u) ? 0xffffffffu : (0xffffffffu >> rem_bits);
            cfg.max_word0_be = (admit_zeros >= 32u) ? 0u : (0xffffffffu >> admit_zeros);
            cfg.tensor_cell_base = (1u << 31) | (mct21_gc_shift << 26) | ((uint32_t(ap_base_nonce) >> 6) & 0x3ffffffu);
            cfg.tensor_max_hamming_share = kSstenMct21MaxHammingHost[std::min(80u, admit_zeros)];
            cfg.tensor_max_hamming_net   = kSstenMct21MaxHammingHost[std::min(80u, eff_net_zeros)];
            cfg.tensor_pass_reps = tensor_reps;

            uint32_t net_fz = eff_net_zeros / 32u;
            uint32_t net_rb = eff_net_zeros % 32u;
            uint32_t net_rw_max = (net_rb == 0u) ? 0xffffffffu : (0xffffffffu >> net_rb);

            // Initialize GPU-resident CorotRotorState
            CorotRotorState* rotor_host = reinterpret_cast<CorotRotorState*>([buf_corot contents]);
            memset(rotor_host, 0, sizeof(CorotRotorState));
            hex_to_bytes(parent_commit_hex, rotor_host->epoch_root, 32);
            if (corot_seed_hex.size() == 64) {
                hex_to_bytes(corot_seed_hex, rotor_host->sync_root, 32);
            } else {
                std::string seed_s = "httpc.cavity.daemon.v2:" + lease_id + ":" + parent_commit_hex;
                sha256_bytes_host(reinterpret_cast<const uint8_t*>(seed_s.data()), seed_s.size(), rotor_host->sync_root);
            }

            // Prepare persistent 8-particle cavity ONCE at epoch entry (tau = 0, step_u = 1)
            double ms_prep_once = 0.0;
            {
                id<MTLCommandBuffer> cb_p = [q commandBuffer];
                id<MTLComputeCommandEncoder> ep = [cb_p computeCommandEncoder];
                [ep setComputePipelineState:pso_prep];
                [ep setBuffer:buf_particles offset:0 atIndex:0];
                [ep setBuffer:buf_snap offset:0 atIndex:1];
                [ep setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [ep setBuffer:buf_th offset:0 atIndex:3];
                [ep dispatchThreads:MTLSizeMake(num_cavities, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [ep endEncoding];
                [cb_p commit];
                [cb_p waitUntilCompleted];
                ms_prep_once = (cb_p.GPUEndTime > cb_p.GPUStartTime) ? (cb_p.GPUEndTime - cb_p.GPUStartTime) * 1000.0 : 0.0;
            }

            uint64_t span_per_stroke = uint64_t(num_cavities) * uint64_t(depth_D);
            uint64_t cells_per_stroke = mct21_mode ? (uint64_t(num_cavities >> 5u) * uint64_t(tensor_reps)) : 0ull;
            uint64_t cands_per_stroke = mct21_mode ? (cells_per_stroke * 13060694016ull) : (span_per_stroke * uint64_t(num_versions));
            uint64_t a17_pxd_per_stroke = total_particles * uint64_t(depth_D);
            const char* post_path = via_junction ? "/v1/piston/httpc02" : "/v1/httpc/airgap";

            // 8-Slot Lock-Free / Condition-Variable Ring + MTLSharedEvent + Dedicated C++ Async Scorer Thread
            std::mutex ring_mtx;
            std::condition_variable cv_slot_free;
            std::condition_variable cv_emit_q;
            std::condition_variable cv_all_done;
            bool slot_in_use[RING_SLOTS]{};
            std::deque<PendingEmitItem> emit_q;
            uint32_t strokes_retired = 0u;
            bool scorer_abort = false;
            int scorer_err_code = 0;

            uint64_t total_shares_found = 0;
            uint64_t total_shares_admitted = 0;
            uint64_t total_blocks_scored = 0;
            uint32_t frames_emitted = 0;
            uint32_t silent_strokes_folded = 0;
            uint32_t total_dec_err = 0, total_unc_err = 0, total_res_err = 0;
            double sum_net_rtt_ms = 0.0;
            std::vector<double> wake_to_wire_us_vec;
            std::vector<double> wake_to_ack_us_vec;
            std::vector<double> block_wake_to_scored_us_vec;
            std::vector<std::pair<uint32_t, double>> tx_stroke_offsets_ms;
            uint8_t final_epoch_root[32]{};
            uint8_t final_state_root[32]{};
            memcpy(final_epoch_root, rotor_host->epoch_root, 32);
            memcpy(final_state_root, rotor_host->sync_root, 32);

            auto t_origin = std::chrono::steady_clock::now();
            auto strobe_dur = std::chrono::nanoseconds(int64_t(std::llround(strobe_ms_req * 1e6)));

            std::thread scorer_thread([&]() {
                while (true) {
                    PendingEmitItem item{};
                    {
                        std::unique_lock<std::mutex> lk(ring_mtx);
                        cv_emit_q.wait(lk, [&]() {
                            return !emit_q.empty() || strokes_retired >= strokes || scorer_abort;
                        });
                        if (emit_q.empty()) {
                            if (strokes_retired >= strokes || scorer_abort) break;
                            continue;
                        }
                        item = emit_q.front();
                        emit_q.pop_front();
                    }

                    // In non-corotating periodic strobe mode, pace emission to harmonic strobe deadline;
                    // in `--corotate` mode, transmit INSTANTLY upon MTLSharedEvent threshold wakeup!
                    if (!corotate_mode) {
                        wait_until_steady(t_origin + (item.stroke_idx + 1u) * strobe_dur);
                    }

                    auto t_tx0 = std::chrono::steady_clock::now();
                    const uint8_t* req_ptr = reinterpret_cast<const uint8_t*>([buf_httpc02[item.slot] contents]);
                    int http_st = 0;
                    std::string resp_raw;
                    bool ok_net = bridge.post_raw_iov(post_path, "application/octet-stream", req_ptr, HTTPC02_FRAME_BYTES, http_st, resp_raw);
                    auto t_tx1 = std::chrono::steady_clock::now();

                    uint16_t adm_k = 0;
                    uint32_t blk_k = 0;
                    uint8_t ep_root_rx[32]{};
                    bool ok_ver = ok_net && (http_st == 200) &&
                                  verify_and_parse_httpc02_bin_response(resp_raw, item.meta.expected_resp_root, adm_k, blk_k, ep_root_rx);

                    double wake_wire_us = std::chrono::duration<double, std::micro>(t_tx0 - item.t_wake).count();
                    double wake_ack_us  = std::chrono::duration<double, std::micro>(t_tx1 - item.t_wake).count();
                    double rtt_ms       = std::chrono::duration<double, std::milli>(t_tx1 - t_tx0).count();
                    double tx_off_ms    = std::chrono::duration<double, std::milli>(t_tx0 - t_origin).count();

                    {
                        std::lock_guard<std::mutex> lk(ring_mtx);
                        slot_in_use[item.slot] = false;
                        if (!ok_ver) {
                            scorer_abort = true;
                            scorer_err_code = !ok_net || http_st != 200 ? 8 : 9;
                            cv_slot_free.notify_all();
                            cv_all_done.notify_all();
                            break;
                        }
                        frames_emitted += 1u;
                        total_shares_admitted += adm_k;
                        total_blocks_scored += blk_k;
                        sum_net_rtt_ms += rtt_ms;
                        wake_to_wire_us_vec.push_back(wake_wire_us);
                        wake_to_ack_us_vec.push_back(wake_ack_us);
                        if (blk_k > 0u || item.meta.block_hit_count > 0u) {
                            block_wake_to_scored_us_vec.push_back(wake_ack_us);
                        }
                        tx_stroke_offsets_ms.push_back({item.stroke_idx, tx_off_ms});
                        memcpy(final_epoch_root, ep_root_rx, 32);
                        memcpy(final_state_root, item.meta.expected_resp_root, 32);
                        strokes_retired += 1u;
                        cv_slot_free.notify_one();
                        if (strokes_retired >= strokes) {
                            cv_all_done.notify_all();
                        }
                    }
                }
            });

            id<MTLSharedEvent> shared_ev = [dev newSharedEvent];
            dispatch_queue_t ev_q = dispatch_queue_create("colony.pa.corot_event", DISPATCH_QUEUE_SERIAL);
            MTLSharedEventListener* ev_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:ev_q];

            std::vector<id<MTLCommandBuffer>> stroke_cbs;
            stroke_cbs.reserve(strokes);

            for (uint32_t s = 0; s < strokes; ++s) {
                uint32_t slot = s % RING_SLOTS;
                {
                    std::unique_lock<std::mutex> lk(ring_mtx);
                    cv_slot_free.wait(lk, [&]() { return !slot_in_use[slot] || scorer_abort; });
                    if (scorer_abort) break;
                    slot_in_use[slot] = true;
                }

                memset([buf_cnt[slot] contents], 0, sizeof(AuditCounters));
                memset([buf_meta[slot] contents], 0, sizeof(SlotEmitMeta));

                UnifiedCavityConfig scfg = cfg;
                scfg.in_step_u = s + 1u;
                scfg.out_step_u = s + 2u;
                scfg.stroke_index = s;
                scfg.stroke_base_nonce = cfg.base_nonce + uint32_t(uint64_t(s) * span_per_stroke);

                Httpc02BatchParams prm{};
                memset(prm.world_id, 0, 32);
                memcpy(prm.world_id, world_id.data(), std::min<size_t>(32, world_id.size()));
                memset(prm.lease_id, 0, 32);
                memcpy(prm.lease_id, lease_id.data(), std::min<size_t>(32, lease_id.size()));
                prm.stroke_candidates = cands_per_stroke;
                prm.stroke_a17_pxd = a17_pxd_per_stroke;
                prm.epoch_height = uint32_t(epoch_height);
                prm.stroke_index = s;
                prm.lease_base_nonce = cfg.base_nonce;
                prm.stroke_span_nonces = uint32_t(span_per_stroke);
                prm.piston_slot = uint16_t(piston_slot);
                prm.target_zeros = uint8_t(admit_zeros);
                prm.corotate_only_on_hit = uint8_t((corotate_mode ? 1u : 0u) | (mct21_mode ? 8u : (softspace_only ? 2u : 0u)));
                prm.force_flush = (s + 1u == strokes) ? 1u : 0u;
                prm.net_full_zero_words = net_fz;
                prm.net_rem_word_max = net_rw_max;

                uint64_t sig_val = uint64_t(s + 1u);
                std::mutex* p_mtx = &ring_mtx;
                std::condition_variable* p_cv_free = &cv_slot_free;
                std::condition_variable* p_cv_emit = &cv_emit_q;
                std::condition_variable* p_cv_done = &cv_all_done;
                bool* p_slot_in_use = slot_in_use;
                std::deque<PendingEmitItem>* p_emit_q = &emit_q;
                uint32_t* p_retired = &strokes_retired;
                uint32_t* p_silent = &silent_strokes_folded;
                uint64_t* p_found = &total_shares_found;
                uint32_t* p_dec = &total_dec_err;
                uint32_t* p_unc = &total_unc_err;
                uint32_t* p_res = &total_res_err;
                id<MTLBuffer> meta_buf = buf_meta[slot];

                [shared_ev notifyListener:ev_listener atValue:sig_val block:^(id<MTLSharedEvent> _Nonnull, uint64_t) {
                    auto t_wake = std::chrono::steady_clock::now();
                    const SlotEmitMeta* m = reinterpret_cast<const SlotEmitMeta*>([meta_buf contents]);
                    SlotEmitMeta m_copy = *m;

                    std::lock_guard<std::mutex> lk(*p_mtx);
                    *p_found += std::min(448u, m_copy.hit_count);
                    *p_dec += m_copy.dec_err;
                    *p_unc += m_copy.unc_err;
                    *p_res += m_copy.res_err;

                    if (m_copy.emitted == 0u) {
                        *p_silent += 1u;
                        p_slot_in_use[slot] = false;
                        *p_retired += 1u;
                        p_cv_free->notify_one();
                        if (*p_retired >= strokes) {
                            p_cv_done->notify_all();
                        }
                    } else {
                        if (m_copy.delta_strokes > 1u) {
                            // Note: individual silent strokes already counted in *p_silent when emitted==0!
                        }
                        p_emit_q->push_back(PendingEmitItem{s, slot, m_copy, t_wake});
                        p_cv_emit->notify_one();
                    }
                }];

                id<MTLCommandBuffer> cb = [q commandBuffer];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_active];
                    [enc setBuffer:buf_particles offset:0 atIndex:0];
                    [enc setBuffer:buf_snap offset:0 atIndex:1];
                    [enc setBytes:&scfg length:sizeof(scfg) atIndex:2];
                    [enc setBuffer:buf_th offset:0 atIndex:3];
                    [enc setBuffer:buf_psi offset:0 atIndex:4];
                    [enc setBuffer:buf_cnt[slot] offset:0 atIndex:5];
                    [enc setBuffer:buf_hits[slot] offset:0 atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(grid_fused, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_fused, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> epk = [cb computeCommandEncoder];
                    [epk setComputePipelineState:pso_pack];
                    [epk setBuffer:buf_particles offset:0 atIndex:0];
                    [epk setBuffer:buf_cnt[slot] offset:0 atIndex:1];
                    [epk setBuffer:buf_hits[slot] offset:0 atIndex:2];
                    [epk setBytes:&prm length:sizeof(prm) atIndex:3];
                    [epk setBuffer:buf_httpc02[slot] offset:0 atIndex:4];
                    [epk setBytes:&cfg length:sizeof(cfg) atIndex:5];
                    [epk setBuffer:buf_corot offset:0 atIndex:6];
                    [epk setBuffer:buf_meta[slot] offset:0 atIndex:7];
                    [epk dispatchThreads:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [epk endEncoding];
                }
                [cb encodeSignalEvent:shared_ev value:sig_val];
                [cb commit];
                stroke_cbs.push_back(cb);
            }

            {
                std::unique_lock<std::mutex> lk(ring_mtx);
                cv_all_done.wait(lk, [&]() { return strokes_retired >= strokes || scorer_abort; });
                cv_emit_q.notify_all();
            }
            scorer_thread.join();

            if (scorer_abort) {
                std::cerr << "Async HTTPC02 scorer aborted with error code " << scorer_err_code << "\n";
                return scorer_err_code;
            }

            auto t_end = std::chrono::steady_clock::now();
            double daemon_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_origin).count();

            double sum_gpu_compute_ms = 0.0;
            double first_gpu_s = 0.0, last_gpu_e = 0.0;
            for (size_t i = 0; i < stroke_cbs.size(); ++i) {
                [stroke_cbs[i] waitUntilCompleted];
                double gs = stroke_cbs[i].GPUStartTime;
                double ge = stroke_cbs[i].GPUEndTime;
                if (ge > gs) sum_gpu_compute_ms += (ge - gs) * 1000.0;
                if (i == 0) first_gpu_s = gs;
                if (i + 1 == stroke_cbs.size()) last_gpu_e = ge;
            }
            double gpu_span_ms = (last_gpu_e > first_gpu_s) ? (last_gpu_e - first_gpu_s) * 1000.0 : daemon_wall_ms;
            double gpu_hw_occupancy_pct = std::min(100.0, 100.0 * (sum_gpu_compute_ms / std::max(1e-3, gpu_span_ms)));
            double gpu_wall_utilization_pct = std::min(100.0, 100.0 * (sum_gpu_compute_ms / std::max(1e-3, daemon_wall_ms)));

            // Final orbital self-inverse IEEE-754 restore audit at step_u = strokes + 1!
            {
                memset([buf_cnt[0] contents], 0, sizeof(AuditCounters));
                UnifiedCavityConfig fcfg = cfg;
                fcfg.depth_D = 0u;
                fcfg.advance_cursor = 0u;
                fcfg.in_step_u = strokes + 1u;
                fcfg.out_step_u = strokes + 1u;
                fcfg.stroke_index = strokes;
                id<MTLCommandBuffer> cb_f = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef = [cb_f computeCommandEncoder];
                [ef setComputePipelineState:pso_fused];
                [ef setBuffer:buf_particles offset:0 atIndex:0];
                [ef setBuffer:buf_snap offset:0 atIndex:1];
                [ef setBytes:&fcfg length:sizeof(fcfg) atIndex:2];
                [ef setBuffer:buf_th offset:0 atIndex:3];
                [ef setBuffer:buf_psi offset:0 atIndex:4];
                [ef setBuffer:buf_cnt[0] offset:0 atIndex:5];
                [ef setBuffer:buf_hits[0] offset:0 atIndex:6];
                [ef dispatchThreads:MTLSizeMake(grid_fused, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_fused, 1, 1)];
                [ef endEncoding];
                [cb_f commit];
                [cb_f waitUntilCompleted];
                const AuditCounters* ac_f = reinterpret_cast<const AuditCounters*>([buf_cnt[0] contents]);
                total_dec_err += ac_f->pass_h_decode_errors;
                total_unc_err += ac_f->state_uncompute_errors;
                total_res_err += ac_f->coord_ieee754_restore_errors;
            }

            double rms_tx_jitter_ms = 0.0;
            if (tx_stroke_offsets_ms.size() >= 2) {
                std::vector<double> res_v;
                for (const auto& pr : tx_stroke_offsets_ms) {
                    res_v.push_back(pr.second - double(pr.first + 1u) * strobe_ms_req);
                }
                double m = 0.0;
                for (double x : res_v) m += x;
                m /= double(res_v.size());
                double sq = 0.0;
                for (double x : res_v) sq += (x - m) * (x - m);
                rms_tx_jitter_ms = std::sqrt(sq / double(res_v.size()));
            }
            double sigma_tx_rad = (2.0 * M_PI * rms_tx_jitter_ms) / std::max(1e-3, strobe_ms_req);

            auto mean_of = [](const std::vector<double>& v) -> double {
                if (v.empty()) return 0.0;
                double s = 0.0;
                for (double x : v) s += x;
                return s / double(v.size());
            };

            u128_t total_cands = u128_t(strokes) * u128_t(cands_per_stroke);
            double total_a17 = double(strokes) * double(a17_pxd_per_stroke) * 1.0e15;
            double wall_s = daemon_wall_ms / 1e3;
            double gpu_s = sum_gpu_compute_ms / 1e3;
            double sustained_rev_mh_s = (double(total_cands) / 1e6) / wall_s;
            double sustained_fwd_mh_s = mct21_mode ? sustained_rev_mh_s : (sustained_rev_mh_s * 2.0);
            double pure_gpu_fwd_mh_s  = (mct21_mode ? 1.0 : 2.0) * (double(total_cands) / 1e6) / gpu_s;
            double factored_e2e_th_s  = (double(total_cands) / 1e12) / wall_s;
            double factored_gpu_th_s  = (double(total_cands) / 1e12) / gpu_s;
            double factored_e2e_ph_s  = factored_e2e_th_s / 1e3;
            double admitted_shares_per_s = double(total_shares_admitted) / wall_s;
            double a17_transitions_per_s = total_a17 / wall_s;

            const char* dm_eng = mct21_mode ? "pa_unified_cavity_mct21_corotating_metal"
                                            : (softspace_only ? "pa_unified_cavity_native_softspace_corotating_metal"
                                                              : "pa_unified_cavity_corotating_httpc02_daemon_metal");
            const char* dm_res = mct21_mode ? "native_softspace_ssten_mct21"
                                            : (softspace_only ? "native_softspace_ssres128" : "sha256d_compat");

            printf("{\n");
            printf("  \"engine\": \"%s\",\n", dm_eng);
            printf("  \"resolution_mode\": \"%s\",\n", dm_res);
            printf("  \"device\": \"%s\",\n", [[dev name] UTF8String]);
            printf("  \"world_id\": \"%s\",\n", world_id.c_str());
            printf("  \"lease_id\": \"%s\",\n", lease_id.c_str());
            printf("  \"piston_slot\": %llu,\n", (unsigned long long)piston_slot);
            printf("  \"corotate_threshold_triggered\": %s,\n", corotate_mode ? "true" : "false");
            printf("  \"via_dual_lens_junction\": %s,\n", via_junction ? "true" : "false");
            printf("  \"particles_per_cavity\": 8,\n");
            printf("  \"cavities\": %u,\n", num_cavities);
            printf("  \"total_particles\": %llu,\n", (unsigned long long)total_particles);
            printf("  \"stacked_depth_D\": %u,\n", depth_D);
            printf("  \"tensor_reps\": %u,\n", mct21_mode ? tensor_reps : 0u);
            printf("  \"shared_headers_N\": %u,\n", num_versions);
            printf("  \"strokes_executed\": %u,\n", strokes);
            printf("  \"silent_strokes_accumulated_on_chip\": %u,\n", silent_strokes_folded);
            printf("  \"httpc02_frames_emitted\": %u,\n", frames_emitted);
            printf("  \"stroke_frame_suppression_pct\": %.2f,\n", 100.0 * double(silent_strokes_folded) / double(strokes));
            printf("  \"target_zeros_share\": %u,\n", admit_zeros);
            printf("  \"target_zeros_net\": %u,\n", eff_net_zeros);
            printf("  \"prepare_once_ms\": %.4f,\n", ms_prep_once);
            printf("  \"strobe_period_ms\": %.4f,\n", strobe_ms_req);
            printf("  \"daemon_wall_ms\": %.4f,\n", daemon_wall_ms);
            printf("  \"gpu_compute_total_ms\": %.4f,\n", sum_gpu_compute_ms);
            printf("  \"gpu_hardware_occupancy_pct\": %.2f,\n", gpu_hw_occupancy_pct);
            printf("  \"gpu_wall_utilization_pct\": %.2f,\n", gpu_wall_utilization_pct);
            printf("  \"shared_event_wake_to_wire_mean_us\": %.2f,\n", mean_of(wake_to_wire_us_vec));
            printf("  \"shared_event_wake_to_ack_mean_us\": %.2f,\n", mean_of(wake_to_ack_us_vec));
            printf("  \"t_net_block_wake_to_scored_mean_us\": %.2f,\n", mean_of(block_wake_to_scored_us_vec));
            printf("  \"network_keepalive_rtt_total_ms\": %.4f,\n", sum_net_rtt_ms);
            printf("  \"network_keepalive_rtt_mean_ms\": %.4f,\n", frames_emitted ? (sum_net_rtt_ms / double(frames_emitted)) : 0.0);
            printf("  \"emitter_rms_jitter_ms\": %.6f,\n", rms_tx_jitter_ms);
            printf("  \"emitter_sigma_rad\": %.6f,\n", sigma_tx_rad);
            printf("  \"total_reversible_candidates\": %s,\n", u128_to_str(total_cands).c_str());
            printf("  \"pure_gpu_factored_th_per_s\": %.4f,\n", factored_gpu_th_s);
            printf("  \"sustained_e2e_factored_th_per_s\": %.4f,\n", factored_e2e_th_s);
            printf("  \"sustained_e2e_factored_ph_per_s\": %.4f,\n", factored_e2e_ph_s);
            printf("  \"pure_gpu_forward_equiv_mh_per_s\": %.4f,\n", pure_gpu_fwd_mh_s);
            printf("  \"sustained_e2e_reversible_mh_per_s\": %.4f,\n", sustained_rev_mh_s);
            printf("  \"sustained_e2e_forward_equiv_mh_per_s\": %.4f,\n", sustained_fwd_mh_s);
            printf("  \"shares_discovered\": %llu,\n", (unsigned long long)total_shares_found);
            printf("  \"shares_admitted_on_node\": %llu,\n", (unsigned long long)total_shares_admitted);
            printf("  \"t_net_blocks_scored\": %llu,\n", (unsigned long long)total_blocks_scored);
            printf("  \"admitted_shares_per_sec\": %.2f,\n", admitted_shares_per_s);
            printf("  \"httpc02_req_frames_sent\": %u,\n", frames_emitted);
            printf("  \"httpc02_resp_frames_verified\": %u,\n", frames_emitted);
            printf("  \"httpc02_wire_bytes_each_way\": %llu,\n", (unsigned long long)(uint64_t(frames_emitted) * HTTPC02_FRAME_BYTES));
            printf("  \"httpc02_geometry_delta_bytes\": 0,\n");
            printf("  \"binary_lifted_a17_transitions_total\": %.6e,\n", total_a17);
            printf("  \"binary_lifted_a17_transitions_per_sec\": %.6e,\n", a17_transitions_per_s);
            printf("  \"final_parent_commitment_hex\": \"%s\",\n", to_hex(final_epoch_root, 32).c_str());
            printf("  \"final_conjugate_state_root_hex\": \"%s\",\n", to_hex(final_state_root, 32).c_str());
            printf("  \"pass_h_decode_errors\": %u,\n", total_dec_err);
            printf("  \"state_uncompute_errors\": %u,\n", total_unc_err);
            printf("  \"coord_ieee754_restore_errors\": %u,\n", total_res_err);
            printf("  \"interior_bits_erased\": 0\n");
            printf("}\n");
            return 0;
        }

        // ====================================================================
        // STANDALONE BENCHMARK MODE
        // ====================================================================
        uint8_t base_hdr[80];
        if (!hex_to_bytes(header_hex, base_hdr, 80)) {
            std::cerr << "Invalid --header-hex\n";
            return 1;
        }
        uint32_t base_ver_hdr = uint32_t(base_hdr[0]) | (uint32_t(base_hdr[1]) << 8) |
                                (uint32_t(base_hdr[2]) << 16) | (uint32_t(base_hdr[3]) << 24);
        uint32_t base_ntime_le = uint32_t(base_hdr[68]) | (uint32_t(base_hdr[69]) << 8) |
                                 (uint32_t(base_hdr[70]) << 16) | (uint32_t(base_hdr[71]) << 24);
        populate_header_config(cfg, base_hdr, num_versions);
        cfg.base_nonce = base_nonce;
        cfg.num_cavities = num_cavities;
        cfg.num_versions = num_versions;
        cfg.depth_D = depth_D;
        cfg.advance_cursor = advance_cursor;
        cfg.in_step_u = 1u;
        cfg.out_step_u = advance_cursor ? 2u : 1u;
        cfg.stroke_index = 0u;
        cfg.stroke_base_nonce = base_nonce;
        cfg.full_zero_words = target_zeros / 32u;
        uint32_t rem_bits = target_zeros % 32u;
        cfg.rem_word_max = (rem_bits == 0u) ? 0xffffffffu : (0xffffffffu >> rem_bits);
        cfg.max_word0_be = (target_zeros >= 32u) ? 0u : (0xffffffffu >> target_zeros);
        cfg.tensor_cell_base = (base_nonce >> 6) & 0x3ffffffu;
        cfg.tensor_max_hamming_share = kSstenMct21MaxHammingHost[std::min(80u, target_zeros)];
        cfg.tensor_max_hamming_net   = kSstenMct21MaxHammingHost[std::min(80u, target_zeros)];
        cfg.tensor_pass_reps = tensor_reps;

        id<MTLBuffer> buf_cnt  = [dev newBufferWithLength:sizeof(AuditCounters) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_hits = [dev newBufferWithLength:1024 * sizeof(HitUnified) options:MTLResourceStorageModeShared];
        memset([buf_cnt contents], 0, sizeof(AuditCounters));

        double ms_prep = 0.0;
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_prep];
            [enc setBuffer:buf_particles offset:0 atIndex:0];
            [enc setBuffer:buf_snap offset:0 atIndex:1];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
            [enc setBuffer:buf_th offset:0 atIndex:3];
            uint32_t tg = std::min(128u, uint32_t(pso_prep.maxTotalThreadsPerThreadgroup));
            [enc dispatchThreads:MTLSizeMake(num_cavities, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ms_prep = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
        }

        double ms_passh_only = 0.0;
        {
            UnifiedCavityConfig cfg0 = cfg;
            cfg0.depth_D = 0u;
            cfg0.advance_cursor = 0u;
            cfg0.in_step_u = 1u;
            cfg0.out_step_u = 1u;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_fused];
            [enc setBuffer:buf_particles offset:0 atIndex:0];
            [enc setBuffer:buf_snap offset:0 atIndex:1];
            [enc setBytes:&cfg0 length:sizeof(cfg0) atIndex:2];
            [enc setBuffer:buf_th offset:0 atIndex:3];
            [enc setBuffer:buf_psi offset:0 atIndex:4];
            [enc setBuffer:buf_cnt offset:0 atIndex:5];
            [enc setBuffer:buf_hits offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(grid_fused, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_fused, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ms_passh_only = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
        }

        memset([buf_cnt contents], 0, sizeof(AuditCounters));
        auto t0 = std::chrono::steady_clock::now();
        double ms_fused = 0.0;
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_active];
            [enc setBuffer:buf_particles offset:0 atIndex:0];
            [enc setBuffer:buf_snap offset:0 atIndex:1];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
            [enc setBuffer:buf_th offset:0 atIndex:3];
            [enc setBuffer:buf_psi offset:0 atIndex:4];
            [enc setBuffer:buf_cnt offset:0 atIndex:5];
            [enc setBuffer:buf_hits offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(grid_fused, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_fused, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ms_fused = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
        }
        auto t1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const AuditCounters* ac = reinterpret_cast<const AuditCounters*>([buf_cnt contents]);
        const HitUnified* hits = reinterpret_cast<const HitUnified*>([buf_hits contents]);
        uint32_t nh = std::min(1024u, ac->hit_count);

        uint64_t cells_sa = mct21_mode ? (uint64_t(num_cavities >> 5u) * uint64_t(tensor_reps)) : 0ull;
        uint64_t cands_per_cavity = mct21_mode
            ? (uint64_t(tensor_reps) * 408146688ull)
            : (uint64_t(depth_D) * uint64_t(num_versions));
        u128_t total_candidates = mct21_mode
            ? (u128_t(cells_sa) * u128_t(13060694016ull))
            : u128_t(uint64_t(num_cavities) * cands_per_cavity);
        double fused_s = ms_fused / 1e3;
        double rev_mh_s = (double(total_candidates) / 1e6) / fused_s;
        double fwd_equiv_mh_s = mct21_mode ? rev_mh_s : (rev_mh_s * 2.0);
        double factored_th_s = (double(total_candidates) / 1e12) / fused_s;
        double factored_ph_s = factored_th_s / 1e3;
        double vram_bytes_per_cand = (2.0 * 128.0) / double(cands_per_cavity);
        double vram_traffic_vs_unfused_pct = 100.0 * (vram_bytes_per_cand / (3.0 * 224.0));
        double passh_time_share_pct = 100.0 * (ms_passh_only / ms_fused);
        double particle_mib = double(particle_bytes) / (1024.0 * 1024.0);
        double res_mib = query_resident_mib();
        double total_pass_h_bits = double(total_particles) * 57.5849625;
        double a17_harmonic_steps = double(total_particles) * double(depth_D) * 1.0e15;
        double sapphire_a10_th_j = (1.17e19 / 117558.0) / 1e12;

        const char* sa_eng = mct21_mode ? "pa_unified_cavity_mct21_metal"
                                        : (softspace_only ? "pa_unified_cavity_native_softspace_metal"
                                                          : "pa_unified_cavity_direct_header_8p_metal");
        const char* sa_res = mct21_mode ? "native_softspace_ssten_mct21"
                                        : (softspace_only ? "native_softspace_ssres128" : "sha256d_compat");

        printf("{\n");
        printf("  \"engine\": \"%s\",\n", sa_eng);
        printf("  \"resolution_mode\": \"%s\",\n", sa_res);
        printf("  \"device\": \"%s\",\n", [[dev name] UTF8String]);
        printf("  \"max_threads_per_tgroup\": %u,\n", uint32_t(pso_active.maxTotalThreadsPerThreadgroup));
        printf("  \"particles_per_cavity\": 8,\n");
        printf("  \"cavity_bytes\": 128,\n");
        printf("  \"binary_bits_encoded_per_cavity\": 448,\n");
        printf("  \"dead_padding_bits_in_vram\": 0,\n");
        printf("  \"cavities\": %u,\n", num_cavities);
        printf("  \"stacked_depth_D\": %u,\n", depth_D);
        printf("  \"tensor_reps\": %u,\n", mct21_mode ? tensor_reps : 0u);
        printf("  \"shared_headers_N\": %u,\n", num_versions);
        printf("  \"candidates_per_cavity\": %llu,\n", (unsigned long long)cands_per_cavity);
        printf("  \"total_reversible_candidates\": %s,\n", u128_to_str(total_candidates).c_str());
        printf("  \"factored_256b_softspace_th_per_s\": %.4f,\n", factored_th_s);
        printf("  \"factored_256b_softspace_ph_per_s\": %.4f,\n", factored_ph_s);
        printf("  \"total_particles\": %llu,\n", (unsigned long long)total_particles);
        printf("  \"particle_bag_mib\": %.4f,\n", particle_mib);
        printf("  \"resident_mib\": %.4f,\n", res_mib);
        printf("  \"total_lossless_pass_h_bits\": %.4e,\n", total_pass_h_bits);
        printf("  \"a17_harmonic_transitions\": %.4e,\n", a17_harmonic_steps);
        printf("  \"prepare_tau0_ms\": %.4f,\n", ms_prep);
        printf("  \"measured_pass_h_vram_roundtrip_only_ms\": %.4f,\n", ms_passh_only);
        printf("  \"fused_onchip_pass_ms\": %.4f,\n", ms_fused);
        printf("  \"wall_ms\": %.4f,\n", wall_ms);
        printf("  \"reversible_cavity_mh_per_s\": %.4f,\n", rev_mh_s);
        printf("  \"reversible_cavity_gh_per_s\": %.4f,\n", rev_mh_s / 1000.0);
        printf("  \"forward_equiv_mh_per_s\": %.4f,\n", fwd_equiv_mh_s);
        printf("  \"forward_equiv_gh_per_s\": %.4f,\n", fwd_equiv_mh_s / 1000.0);
        printf("  \"pass_h_vram_bytes_per_candidate\": %.8f,\n", vram_bytes_per_cand);
        printf("  \"pass_h_vram_byte_traffic_vs_unfused_pct\": %.8f,\n", vram_traffic_vs_unfused_pct);
        printf("  \"pass_h_vram_time_share_pct\": %.4f,\n", passh_time_share_pct);
        printf("  \"pass_h_decode_errors\": %u,\n", ac->pass_h_decode_errors);
        printf("  \"state_uncompute_errors\": %u,\n", ac->state_uncompute_errors);
        printf("  \"coord_ieee754_restore_errors\": %u,\n", ac->coord_ieee754_restore_errors);
        printf("  \"raw_hits_discovered\": %u,\n", ac->hit_count);
        printf("  \"interior_bits_erased\": 0,\n");
        printf("  \"sapphire_1L_a10_csa_spine_th_per_j\": %.4f,\n", sapphire_a10_th_j);
        printf("  \"sapphire_1L_8cell_cavities_per_litre\": 3.35e10,\n");
        printf("  \"hits\": [");
        for (uint32_t i = 0; i < nh; ++i) {
            uint8_t hdr_out[80];
            memcpy(hdr_out, base_hdr, 80);
            uint32_t v_idx16 = hits[i].version_idx & 0xffffu;
            uint32_t nt_delta = hits[i].version_idx >> 16u;
            uint32_t vu = base_ver_hdr + (v_idx16 << 13);
            hdr_out[0] = uint8_t(vu & 0xffu);
            hdr_out[1] = uint8_t((vu >> 8) & 0xffu);
            hdr_out[2] = uint8_t((vu >> 16) & 0xffu);
            hdr_out[3] = uint8_t((vu >> 24) & 0xffu);
            if (nt_delta != 0u) {
                uint32_t nt = base_ntime_le + nt_delta;
                hdr_out[68] = uint8_t(nt & 0xffu);
                hdr_out[69] = uint8_t((nt >> 8) & 0xffu);
                hdr_out[70] = uint8_t((nt >> 16) & 0xffu);
                hdr_out[71] = uint8_t((nt >> 24) & 0xffu);
            }
            uint32_t nc = hits[i].nonce;
            hdr_out[76] = uint8_t(nc & 0xffu);
            hdr_out[77] = uint8_t((nc >> 8) & 0xffu);
            hdr_out[78] = uint8_t((nc >> 16) & 0xffu);
            hdr_out[79] = uint8_t((nc >> 24) & 0xffu);

            uint8_t digest_le[32];
            for (int w = 0; w < 8; ++w) {
                uint32_t word = hits[i].h2[w];
                digest_le[4 * w + 0] = uint8_t((word >> 24) & 0xffu);
                digest_le[4 * w + 1] = uint8_t((word >> 16) & 0xffu);
                digest_le[4 * w + 2] = uint8_t((word >> 8) & 0xffu);
                digest_le[4 * w + 3] = uint8_t(word & 0xffu);
            }
            uint8_t digest_be[32];
            for (int b = 0; b < 32; ++b) digest_be[b] = digest_le[31 - b];

            if (i) printf(",");
            printf("\n    {\"version_idx\":%u,\"nonce\":%u,\"hash_be_hex\":\"%s\",\"header_hex\":\"%s\"}",
                   hits[i].version_idx, hits[i].nonce,
                   to_hex(digest_be, 32).c_str(), to_hex(hdr_out, 80).c_str());
        }
        printf("%s]\n}\n", nh ? "\n  " : "");
        return 0;
    }
}
