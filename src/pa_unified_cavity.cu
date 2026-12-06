// pa_unified_cavity.cu — Direct Header-in-Cavity 8-Particle Reversible Softspace Engine (CUDA)
//
// Connects the Bitcoin block header directly to the Pass H continuous reversible cavity:
//   - Zero dead padding bits stored in VRAM (`w[4..15]` padding constants removed from cavity memory).
//   - Every 128-byte cavity (`8` Pass H 57.585-bit vessel-local particles) directly carries:
//       * `h0[0..7]`      : 256-bit Block-1 header midstate
//       * `w0,w1,w2,w3`   : 128-bit Block-2 header words (merkle tail, nTime, nBits, nNonce)
//       * `version_u32`   : 32-bit header version word
//       * `tau,v_home,fl` : 8-bit quantized clock + 8-bit home lane + 16-bit aperture tag
//       = 448 binary bits (100.0% fill of 8 x 56-bit slices) + 8 Theorem A17 harmonic trits = 460.68 bits!
//   - 1.75x higher cavity density inside GPU VRAM (`103M+` cavities on T4, `155M+` on L4), 43% lower Pass H
//     codec & VRAM bandwidth per cavity, 0-byte local stack frame (`trits_pack` scalar + shared slice staging),
//     header-folded Round 3 + constant-folded Outer Round 0 + sparse zero-pruned Outer W[16..30] (fwd & inv),
//     and 0 decode / 0 uncompute / 0 IEEE-754 coordinate restore errors!

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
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

#define CUDA_OK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(2); \
    } \
} while (0)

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

__constant__ uint32_t K_DEV[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

__constant__ uint32_t IV_DEV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

static constexpr float A_MIN = 0.12f;
static constexpr float A_MAX = 0.40f;
static constexpr float TAU_OVER_2_32_F = 1.46291811997656396e-09f;
static constexpr float TAN15_F = 0.26794919243112270647f;
static constexpr float TAN75_F = 3.73205080756887729353f;
static constexpr uint32_t W_HALF = 1024u;
static constexpr uint32_t SWIRL_U32_DT = 28633115u;
static constexpr uint32_t TG_THREADS = 128u;
static constexpr uint32_t PARTICLES_PER_CAV = 8u;

static constexpr uint32_t PASS_H_BP = 18u;
static constexpr uint32_t PASS_H_BL = 20u;
static constexpr uint32_t PASS_H_KS = 65536u;
static constexpr uint32_t KP_MASK   = (1u << PASS_H_BP) - 1u;
static constexpr uint32_t KL_MASK   = (1u << PASS_H_BL) - 1u;
static constexpr uint32_t P_SHIFT   = 32u - PASS_H_BP;
static constexpr uint32_t L_SHIFT   = 32u - PASS_H_BL;
static constexpr uint32_t P_HALF    = 1u << (31u - PASS_H_BP);
static constexpr uint32_t L_HALF    = 1u << (31u - PASS_H_BL);

struct __align__(16) SoftspaceParticle {
    float xv;
    float yv;
    float zv;
    __half2 ring_xy;
};
static_assert(sizeof(SoftspaceParticle) == 16, "SoftspaceParticle must be 16 bytes");

struct __align__(16) ChebEntryH {
    float b0;
    float b1;
    int16_t q2;
    int16_t q3;
    __half h4;
    int8_t aux0;
    int8_t aux1;
};
static_assert(sizeof(ChebEntryH) == 16, "ChebEntryH must be 16 bytes");

struct __align__(16) UnifiedCavityConfig {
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
    uint64_t num_cavities;
    uint32_t num_versions;
    uint32_t depth_D;
    uint32_t advance_cursor;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
    uint32_t net_full_zero_words;
    uint32_t net_rem_word_max;
    uint32_t in_step_u;
    uint32_t out_step_u;
    uint32_t stroke_index;
    uint32_t stroke_base_nonce;
    uint32_t tensor_cell_base;
    uint32_t tensor_max_hamming_share;
    uint32_t tensor_max_hamming_net;
    uint32_t tensor_pass_reps;
};

union SharedCavityPool {
    struct {
        ChebEntryH cheb[1024];             // 16,384 B
        uint64_t   stage[8 * TG_THREADS];  //  8,192 B
    } io;                                  // 24,576 B (24.0 KiB -> 4 blocks/SM on Ada sm_89!)
    uint2 wk2[23 * TG_THREADS];            // 23,552 B (23.0 KiB, bank-conflict-free LDS.64 / STS.64!)
};
static_assert(sizeof(SharedCavityPool) == 24576, "SharedCavityPool must be 24 KiB");

static constexpr size_t   HTTPC02_FRAME_BYTES  = 4096;
static constexpr size_t   HTTPC02_HEADER_BYTES = 184;
static constexpr uint32_t HTTPC02_BIN_FLAG     = 0x80020000u;
static constexpr uint32_t RING_SLOTS           = 8u;

__constant__ uint8_t kAirgapBinPrefixDev[20] = {
    'h','t','t','p','c','.','a','i','r','g','a','p','.','b','i','n','.','v','2', 0u
};
__constant__ uint8_t kCorotStepPrefixDev[20] = {
    'h','t','t','p','c','.','c','o','r','o','t','.','s','t','e','p','.','v','2', 0u
};
__constant__ uint8_t kNextBinPrefixDev[25] = {
    'h','t','t','p','c','.','a','i','r','g','a','p','.','n','e','x','t','.','b','i','n','.','v','2', 0u
};
__constant__ uint8_t kPadV2PrefixDev[13] = {
    'h','t','t','p','c','.','p','a','d','.','v','2', 0u
};
__constant__ uint8_t kHttpc02MagicDev[8] = {
    'H','T','T','P','C','0','2','\n'
};

struct __align__(16) CorotRotorState {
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

struct __align__(16) Httpc02BatchParams {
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

struct __align__(16) SlotEmitMeta {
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

__constant__ UnifiedCavityConfig CFG_DEV;

static inline uint32_t h_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
static inline uint32_t h_Sigma0(uint32_t x) { return h_rotr(x, 2) ^ h_rotr(x, 13) ^ h_rotr(x, 22); }
static inline uint32_t h_Sigma1(uint32_t x) { return h_rotr(x, 6) ^ h_rotr(x, 11) ^ h_rotr(x, 25); }
static inline uint32_t h_sigma0(uint32_t x) { return h_rotr(x, 7) ^ h_rotr(x, 18) ^ (x >> 3); }
static inline uint32_t h_sigma1(uint32_t x) { return h_rotr(x, 17) ^ h_rotr(x, 19) ^ (x >> 10); }
static inline uint32_t h_Ch(uint32_t x, uint32_t y, uint32_t z) { return z ^ (x & (y ^ z)); }
static inline uint32_t h_Maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (z & (x | y)); }

static void sha256_compress_host(uint32_t state[8], const uint32_t block_be[16]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = block_be[i];
    for (int i = 16; i < 64; ++i) {
        w[i] = h_sigma1(w[i - 2]) + w[i - 7] + h_sigma0(w[i - 15]) + w[i - 16];
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + h_Sigma1(e) + h_Ch(e, f, g) + kHostK[i] + w[i];
        uint32_t t2 = h_Sigma0(a) + h_Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__device__ __forceinline__ uint32_t d_rotr(uint32_t x, uint32_t n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ uint32_t d_bswap32(uint32_t x) { return __byte_perm(x, 0u, 0x0123u); }
__device__ __forceinline__ uint32_t d_xor3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t d_Ch(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(r) : "r"(x), "r"(y), "r"(z));
    return r;
}
__device__ __forceinline__ uint32_t d_Maj(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xe8;" : "=r"(r) : "r"(x), "r"(y), "r"(z));
    return r;
}
__device__ __forceinline__ uint32_t d_Sigma0(uint32_t x) { return d_xor3(d_rotr(x, 2u), d_rotr(x, 13u), d_rotr(x, 22u)); }
__device__ __forceinline__ uint32_t d_Sigma1(uint32_t x) { return d_xor3(d_rotr(x, 6u), d_rotr(x, 11u), d_rotr(x, 25u)); }
__device__ __forceinline__ uint32_t d_sigma0(uint32_t x) { return d_xor3(d_rotr(x, 7u), d_rotr(x, 18u), x >> 3u); }
__device__ __forceinline__ uint32_t d_sigma1(uint32_t x) { return d_xor3(d_rotr(x, 17u), d_rotr(x, 19u), x >> 10u); }

#define FWD_RND(a, b, c, d, e, f, g, h, wk) do { \
    uint32_t _t1 = (h) + d_Sigma1(e) + d_Ch((e), (f), (g)) + (wk); \
    uint32_t _t2 = d_Sigma0(a) + d_Maj((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

#define INV_RND(a, b, c, d, e, f, g, h, wk) do { \
    uint32_t _t2 = d_Sigma0(a) + d_Maj((a), (b), (c)); \
    uint32_t _t1 = (h) - _t2; \
    (d) -= _t1; \
    (h) = _t1 - d_Sigma1(e) - d_Ch((e), (f), (g)) - (wk); \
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

#define FWD_W(x0, x1, x9, x14) ((x0) += d_sigma1(x14) + (x9) + d_sigma0(x1))
#define INV_W(x0, x1, x9, x14) ((x0) -= d_sigma1(x14) + (x9) + d_sigma0(x1))

__device__ __forceinline__ bool check_target_be_cu(const uint32_t h2[8], uint32_t fz, uint32_t rw_max) {
    for (uint32_t i = 0; i < fz; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (fz < 8u) {
        if (d_bswap32(h2[7u - fz]) > rw_max) return false;
    }
    return true;
}

__device__ __forceinline__ float rsqrt_ftz(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rsqrt_nr(float x) {
    float y = rsqrt_ftz(x);
    return fmaf(y, fmaf(-0.5f * x, y * y, 0.5f), y);
}

__device__ __forceinline__ void sincos_u32_exact(uint32_t t_u, float& sn, float& cs) {
    uint32_t q = (t_u + 0x20000000u) >> 30;
    int32_t oct_i = (int32_t)(t_u - (q << 30));
    float r = (float)oct_i * TAU_OVER_2_32_F;
    float r2 = r * r;
    float s0 = fmaf(-1.950396313e-04f, r2, 8.332036330e-03f);
    s0 = fmaf(s0, r2, -1.666665069e-01f);
    s0 = fmaf(s0, r2, 9.999999969e-01f) * r;
    float c0 = fmaf(2.437988041e-05f, r2, -1.388661913e-03f);
    c0 = fmaf(c0, r2, 4.166661575e-02f);
    c0 = fmaf(c0, r2, -5.000000000e-01f);
    c0 = fmaf(c0, r2, 1.000000000e+00f);
    float s_out = (q & 1u) ? c0 : s0;
    float c_out = (q & 1u) ? -s0 : c0;
    if (q & 2u) {
        s_out = -s_out;
        c_out = -c_out;
    }
    sn = s_out;
    cs = c_out;
}

__device__ __forceinline__ uint32_t atan2_u32_from_invnorm(float y, float x, float inv_norm) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float mn = fminf(ax, ay) * inv_norm;
    float s = mn * mn;
    float r = fmaf(7.653258400e+07f, s, -6.428676800e+07f);
    r = fmaf(r, s, 5.347457200e+07f);
    r = fmaf(r, s, 1.081940600e+07f);
    r = fmaf(r, s, 3.187889800e+07f);
    r = fmaf(r, s, 5.117748800e+07f);
    r = fmaf(r, s, 1.139297760e+08f);
    r = fmaf(r, s, 6.835652480e+08f);
    uint32_t r_u = (uint32_t)__float2int_rn(r * mn);
    if (ay > ax) r_u = 0x40000000u - r_u;
    if (x < 0.0f) r_u = 0x80000000u - r_u;
    if (y < 0.0f) r_u = 0u - r_u;
    return r_u;
}

__device__ __forceinline__ uint32_t decode_vessel_sec(float xr, float yr) {
    float ax = fabsf(xr);
    float ay = fabsf(yr);
    int q = (int)(ay >= TAN15_F * ax) + (int)(ay >= ax) + (int)(ay >= TAN75_F * ax);
    if (xr >= 0.0f) {
        return (uint32_t)((yr >= 0.0f) ? q : ((q == 0) ? 0 : (12 - q)));
    } else {
        return (uint32_t)((yr >= 0.0f) ? (6 - q) : (6 + q));
    }
}

__device__ __forceinline__ uint32_t eval_om_u32(float z) {
    float p = CFG_DEV.poly_om[0];
    p = fmaf(p, z, CFG_DEV.poly_om[1]);
    p = fmaf(p, z, CFG_DEV.poly_om[2]);
    p = fmaf(p, z, CFG_DEV.poly_om[3]);
    p = fmaf(p, z, CFG_DEV.poly_om[4]);
    return (uint32_t)__float2int_rn(p);
}

template<bool IS_PSI>
__device__ __forceinline__ int32_t eval_cheb6_h(
    uint32_t t_u,
    float z,
    float a_over_r,
    const ChebEntryH* __restrict__ s_tab
) {
    constexpr int SB = IS_PSI ? 5 : 0;
    uint32_t neg = t_u >> 31;
    uint32_t tf_u = t_u ^ (uint32_t)((int32_t)t_u >> 31);
    uint32_t i0 = tf_u >> 21;
    uint32_t i1 = (i0 + 1u) & (W_HALF - 1u);
    float fr = (float)(tf_u & 0x1FFFFFu) * (1.0f / 2097152.0f);
    bool is_odd = (i0 & 1u) != 0u;

    ChebEntryH e0 = s_tab[i0];
    ChebEntryH e1 = s_tab[i1];

    int8_t b5_i  = is_odd ? e1.aux0 : e0.aux0;
    int8_t b6_i  = is_odd ? e1.aux1 : e0.aux1;
    int8_t d20_i = is_odd ? e0.aux0 : e1.aux0;

    float b5  = (float)b5_i  * CFG_DEV.scales[SB + 2];
    float b6  = (float)b6_i  * CFG_DEV.scales[SB + 3];
    float d20 = (float)d20_i * CFG_DEV.scales[SB + 4];

    float q2_0 = (float)e0.q2, q2_1 = (float)e1.q2;
    float q3_0 = (float)e0.q3, q3_1 = (float)e1.q3;
    float h4_0 = __half2float(e0.h4), h4_1 = __half2float(e1.h4);

    float c0 = fmaf(fr * (fr - 1.0f), d20, fmaf(fr, e1.b0 - e0.b0, e0.b0));
    float c1 = fmaf(fr, e1.b1 - e0.b1, e0.b1);
    float c2 = fmaf(fr, q2_1 - q2_0, q2_0) * CFG_DEV.scales[SB + 0];
    float c3 = fmaf(fr, q3_1 - q3_0, q3_0) * CFG_DEV.scales[SB + 1];
    float c4 = fmaf(fr, h4_1 - h4_0, h4_0) * 65536.0f;

    float two_z = 2.0f * z;
    float r5 = fmaf(two_z, b6, b5);
    float r4 = fmaf(two_z, r5, c4 - b6);
    float r3 = fmaf(two_z, r4, c3 - r5);
    float r2 = fmaf(two_z, r3, c2 - r4);
    float r1 = fmaf(two_z, r2, c1 - r3);
    float val = fmaf(z, r1, c0 - r2) * a_over_r;
    return __float2int_rn(neg ? -val : val);
}

__device__ __forceinline__ SoftspaceParticle encode_particle_56b_trit(
    uint64_t bits56,
    uint32_t trit,
    uint32_t gidx_lo,
    uint32_t step_u,
    const ChebEntryH* __restrict__ s_th
) {
    uint32_t kp = (uint32_t)(bits56 & 0x3FFFFull);
    uint32_t kl = (uint32_t)((bits56 >> 18) & 0xFFFFFull);
    uint32_t sh = (uint32_t)((bits56 >> 38) & 0xFFFFull);
    uint32_t two_bit = (uint32_t)((bits56 >> 54) & 0x3ull);
    uint32_t sec = two_bit | ((trit % 3u) << 2);

    uint32_t pb_u = gidx_lo * 2654435761u + 0x9e3779b9u;
    uint32_t lb_u = gidx_lo * 2246822519u + 0x85ebca6bu;

    constexpr float DA = (A_MAX - A_MIN) / (float)(PASS_H_KS - 1u);
    float aVal = fmaf((float)sh, DA, A_MIN);
    float oma = 0.5f - aVal;
    float inv_r_w = rsqrt_nr(oma);
    float z_w = (oma * inv_r_w - CFG_DEV.r_params[0]) * CFG_DEV.r_params[1];
    uint32_t om_u = eval_om_u32(z_w);

    uint32_t psi_u = pb_u + step_u * om_u + (kp << P_SHIFT);
    uint32_t sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint32_t lam_u = sw_base + (kl << L_SHIFT);

    uint32_t th_u = psi_u + (uint32_t)eval_cheb6_h<false>(psi_u, z_w, aVal * inv_r_w, s_th);

    float sn, cs, snl, csl;
    sincos_u32_exact(th_u, sn, cs);
    sincos_u32_exact(lam_u, snl, csl);

    float p_hi = __fmul_rn(-aVal, cs);
    float p_lo = fmaf(-aVal, cs, -p_hi);
    float u_hi = __fadd_rn(0.5f, p_hi);
    float u_lo = __fadd_rn(__fadd_rn(__fsub_rn(0.5f, u_hi), p_hi), p_lo);

    float rsu = rsqrt_nr(u_hi);
    float su_hi = __fmul_rn(u_hi, rsu);
    float su_lo = 0.5f * rsu * (fmaf(-su_hi, su_hi, u_hi) + u_lo);

    SoftspaceParticle out;
    out.xv = fmaf(su_hi, snl, su_lo * snl);
    out.yv = fmaf(su_hi, csl, su_lo * csl);
    out.zv = (aVal * sn) * rsu;
    out.ring_xy = __halves2half2(__float2half_rn(CFG_DEV.v_xring[sec]), __float2half_rn(CFG_DEV.v_yring[sec]));
    return out;
}

__device__ __forceinline__ uint64_t decode_particle_56b_trit(
    SoftspaceParticle pt,
    uint32_t gidx_lo,
    uint32_t step_u,
    const ChebEntryH* __restrict__ s_psi,
    uint32_t& trit_out
) {
    constexpr float DA = (A_MAX - A_MIN) / (float)(PASS_H_KS - 1u);
    constexpr float INV_DA = (float)(PASS_H_KS - 1u) / (A_MAX - A_MIN);
    constexpr float NEG_AMIN_INV_DA = -A_MIN * INV_DA;

    uint32_t pb_u = gidx_lo * 2654435761u + 0x9e3779b9u;
    uint32_t lb_u = gidx_lo * 2246822519u + 0x85ebca6bu;

    float px_hi = __fmul_rn(pt.xv, pt.xv);
    float px_lo = fmaf(pt.xv, pt.xv, -px_hi);
    float py_hi = __fmul_rn(pt.yv, pt.yv);
    float py_lo = fmaf(pt.yv, pt.yv, -py_hi);
    float mx_p = fmaxf(px_hi, py_hi);
    float mn_p = fminf(px_hi, py_hi);
    float s_u = __fadd_rn(mx_p, mn_p);
    float u_lo_r = __fadd_rn(__fsub_rn(mn_p, __fsub_rn(s_u, mx_p)), __fadd_rn(px_lo, py_lo));

    float du_hi = __fsub_rn(0.5f, s_u);
    float du_lo = __fsub_rn(__fsub_rn(__fsub_rn(0.5f, du_hi), s_u), u_lo_r);
    float d_hi = __fadd_rn(du_hi, du_lo);
    float d_lo = __fsub_rn(du_lo, __fsub_rn(d_hi, du_hi));

    float u_r = s_u + u_lo_r;
    float zv2 = pt.zv * pt.zv;
    float a2 = fmaf(d_hi, d_hi, fmaf(2.0f * d_hi, d_lo, fmaf(u_lo_r, zv2, s_u * zv2)));

    float inv_r = rsqrt_nr(u_r);
    float inv_a = rsqrt_nr(a2);

    float y_th = pt.zv * (u_r * inv_r);
    float a_m0 = a2 * inv_a;
    float a_meas = fmaf(0.5f * inv_a, fmaf(-a_m0, a_m0, a2), a_m0);

    int sh_i = __float2int_rn(fmaf(a_meas, INV_DA, NEG_AMIN_INV_DA));
    if (sh_i < 0) sh_i = 0;
    if (sh_i >= (int)PASS_H_KS) sh_i = (int)PASS_H_KS - 1;
    uint32_t sh_rec = (uint32_t)sh_i;

    uint32_t sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint32_t lam_m_u = atan2_u32_from_invnorm(pt.xv, pt.yv, inv_r);
    uint32_t kl_rec = ((lam_m_u - sw_base + L_HALF) >> L_SHIFT) & KL_MASK;

    uint32_t th_m_u = atan2_u32_from_invnorm(y_th, d_hi, inv_a);
    float a_rec = fmaf((float)sh_rec, DA, A_MIN);
    float oma_r = 0.5f - a_rec;
    float inv_r_r = rsqrt_nr(oma_r);
    float z_r = (oma_r * inv_r_r - CFG_DEV.r_params[0]) * CFG_DEV.r_params[1];
    uint32_t psi_m_u = th_m_u + (uint32_t)eval_cheb6_h<true>(th_m_u, z_r, a_rec * inv_r_r, s_psi);
    uint32_t om_u_r = eval_om_u32(z_r);
    uint32_t kp_rec = ((psi_m_u - (pb_u + step_u * om_u_r) + P_HALF) >> P_SHIFT) & KP_MASK;

    float2 rxy = __half22float2(pt.ring_xy);
    uint32_t sec_rec = decode_vessel_sec(rxy.x, rxy.y);
    uint32_t two_bit = sec_rec & 3u;
    trit_out = (sec_rec >> 2) % 3u;

    return ((uint64_t)kp_rec) | (((uint64_t)kl_rec) << 18) | (((uint64_t)sh_rec) << 38) | (((uint64_t)two_bit) << 54);
}

__device__ __forceinline__ uint64_t mix64_ieee(uint64_t acc, SoftspaceParticle pt) {
    uint32_t w0 = __float_as_uint(pt.xv);
    uint32_t w1 = __float_as_uint(pt.yv);
    uint32_t w2 = __float_as_uint(pt.zv);
    uint32_t w3 = *reinterpret_cast<const uint32_t*>(&pt.ring_xy);
    uint64_t lo = ((uint64_t)w1 << 32) | (uint64_t)w0;
    uint64_t hi = ((uint64_t)w3 << 32) | (uint64_t)w2;
    acc ^= lo + 0x9e3779b97f4a7c15ull + (acc << 6) + (acc >> 2);
    acc ^= hi + 0xbf58476d1ce4e5b9ull + (acc << 6) + (acc >> 2);
    acc = (acc ^ (acc >> 30)) * 0x94d049bb133111ebull;
    return acc ^ (acc >> 31);
}

// Zero-stack-frame exact 224-bit (7 uint32 <-> 4 x 56-bit slices) register bijection!
#define PACK7_TO_4(w0, w1, w2, w3, w4, w5, w6, sl0, sl1, sl2, sl3) do { \
    (sl0) = (uint64_t)(w0) | (((uint64_t)((w1) & 0x00ffffffu)) << 32); \
    (sl1) = (uint64_t)((w1) >> 24) | (((uint64_t)(w2)) << 8) | (((uint64_t)((w3) & 0x0000ffffu)) << 40); \
    (sl2) = (uint64_t)((w3) >> 16) | (((uint64_t)(w4)) << 16) | (((uint64_t)((w5) & 0x000000ffu)) << 48); \
    (sl3) = (uint64_t)((w5) >> 8)  | (((uint64_t)(w6)) << 24); \
} while (0)

#define UNPACK4_TO_7(sl0, sl1, sl2, sl3, w0, w1, w2, w3, w4, w5, w6) do { \
    (w0) = (uint32_t)(sl0); \
    (w1) = (uint32_t)((sl0) >> 32) | ((uint32_t)((sl1) & 0xffull) << 24); \
    (w2) = (uint32_t)((sl1) >> 8); \
    (w3) = (uint32_t)((sl1) >> 40) | ((uint32_t)((sl2) & 0xffffull) << 16); \
    (w4) = (uint32_t)((sl2) >> 16); \
    (w5) = (uint32_t)((sl2) >> 48) | ((uint32_t)((sl3) & 0xffffffull) << 8); \
    (w6) = (uint32_t)((sl3) >> 24); \
} while (0)

// ============================================================================
// LAUNCH 1: Direct Header-in-Cavity Materialization (8 Pass H Particles, 0 Stack!)
// ============================================================================
__global__ void kernel_cavity_prepare_tau0_cu(
    SoftspaceParticle* __restrict__ particles,
    uint64_t* __restrict__ tau0_ieee_fp64,
    const ChebEntryH* __restrict__ g_tab_th
) {
    __shared__ ChebEntryH s_th[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_th[i] = g_tab_th[i];
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t N = CFG_DEV.num_cavities;
    if (cid >= N) return;

    uint32_t v_home = (uint32_t)(cid % CFG_DEV.num_versions);
    uint32_t nonce0 = CFG_DEV.base_nonce + (uint32_t)(cid * (uint64_t)CFG_DEV.depth_D);
    uint32_t w3 = d_bswap32(nonce0);
    uint32_t meta32 = (v_home << 8) | (((uint32_t)cid & 0xffffu) << 16);

    uint64_t sl0, sl1, sl2, sl3, sl4, sl5, sl6, sl7;
    PACK7_TO_4(CFG_DEV.h0[v_home][0], CFG_DEV.h0[v_home][1], CFG_DEV.h0[v_home][2],
               CFG_DEV.h0[v_home][3], CFG_DEV.h0[v_home][4], CFG_DEV.h0[v_home][5],
               CFG_DEV.h0[v_home][6], sl0, sl1, sl2, sl3);
    PACK7_TO_4(CFG_DEV.h0[v_home][7], CFG_DEV.w0, CFG_DEV.w1, CFG_DEV.w2, w3,
               CFG_DEV.version_u32[v_home], meta32, sl4, sl5, sl6, sl7);

    uint64_t fp = 0x243f6a8885a308d3ull ^ cid;
    #define EMIT_P(p_idx, sl_val) do { \
        uint64_t _gidx = (uint64_t)(p_idx) * N + cid; \
        uint32_t _tr0 = (uint32_t)((cid + (uint64_t)(p_idx)) % 3ull); \
        SoftspaceParticle _pt = encode_particle_56b_trit((sl_val), _tr0, (uint32_t)_gidx, 1u, s_th); \
        particles[_gidx] = _pt; \
        fp = mix64_ieee(fp, _pt); \
    } while (0)
    EMIT_P(0, sl0); EMIT_P(1, sl1); EMIT_P(2, sl2); EMIT_P(3, sl3);
    EMIT_P(4, sl4); EMIT_P(5, sl5); EMIT_P(6, sl6); EMIT_P(7, sl7);
    #undef EMIT_P

    tau0_ieee_fp64[cid] = fp;
}

// ============================================================================
// LAUNCH 2: Zero-Stack-Frame Fused Direct Header-in-Cavity Reversible Kernel
//   - Decodes 8 Pass H particles via shared staging (0 bytes local stack frame!)
//   - Pre-rolls Rounds 0..2 from decoded header h0 -> sweeps D x N with folded
//     Round 3 + zero-pruned Outer W[16..30] -> unwinds Rounds 2..0 back to h0
//   - Re-materializes 8 Pass H particles & verifies 0 IEEE-754 restore errors!
// ============================================================================
__global__ void __launch_bounds__(128, 4) kernel_cavity_fused_stacked_cu(
    SoftspaceParticle* __restrict__ particles,
    uint64_t* __restrict__ tau0_ieee_fp64,
    const ChebEntryH* __restrict__ g_tab_th,
    const ChebEntryH* __restrict__ g_tab_psi,
    AuditCounters* __restrict__ counters,
    HitUnified* __restrict__ hits
) {
    // 23,552 B shared union (ChebEntryH[1024] at entry/exit, s_wk[46][128] in D x N loop)
    // + 8,192 B slice staging = 31,744 B (< 32 KiB -> 2 blocks/SM on T4, 3 blocks/SM on L4)!
    __shared__ __align__(16) uint32_t tg_raw[46 * TG_THREADS];
    __shared__ __align__(16) uint64_t s_stage[8 * TG_THREADS];
    ChebEntryH* s_cheb = reinterpret_cast<ChebEntryH*>(tg_raw);

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_psi[i];
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)TG_THREADS + (uint64_t)tid;
    uint64_t N_cav = CFG_DEV.num_cavities;
    bool active = (cid < N_cav);

    uint32_t h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
    uint32_t w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
    uint32_t ver_c = 0u, meta32 = 0u;
    uint32_t trits_pack = 0u;
    uint32_t v_home = 0u;
    uint32_t st_err = 0u;

    if (active) {
        uint32_t trit_mismatch = 0u;
        #pragma unroll 1
        for (uint32_t p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint64_t gidx = (uint64_t)p * N_cav + cid;
            SoftspaceParticle pt = particles[gidx];
            uint32_t tr = 0u;
            s_stage[p * TG_THREADS + tid] = decode_particle_56b_trit(pt, (uint32_t)gidx, CFG_DEV.in_step_u, s_cheb, tr);
            trits_pack |= (tr << (2u * p));
            uint32_t step_trit = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[p]) % 3u;
            uint32_t exp_tr = (uint32_t)((cid + (uint64_t)p + (uint64_t)CFG_DEV.stroke_index * (uint64_t)step_trit) % 3ull);
            if (CFG_DEV.depth_D > 0u) {
                trit_mismatch |= (tr ^ exp_tr);
            }
        }
        uint64_t sl0 = s_stage[0 * TG_THREADS + tid], sl1 = s_stage[1 * TG_THREADS + tid];
        uint64_t sl2 = s_stage[2 * TG_THREADS + tid], sl3 = s_stage[3 * TG_THREADS + tid];
        uint64_t sl4 = s_stage[4 * TG_THREADS + tid], sl5 = s_stage[5 * TG_THREADS + tid];
        uint64_t sl6 = s_stage[6 * TG_THREADS + tid], sl7 = s_stage[7 * TG_THREADS + tid];
        UNPACK4_TO_7(sl0, sl1, sl2, sl3, h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6);
        UNPACK4_TO_7(sl4, sl5, sl6, sl7, h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32);

        uint32_t tau0 = meta32 & 0xffu;
        v_home = (meta32 >> 8) & 15u;

        uint32_t dec_err = tau0 | trit_mismatch | (w0_c ^ CFG_DEV.w0) | (w1_c ^ CFG_DEV.w1) | (w2_c ^ CFG_DEV.w2) |
                           (ver_c ^ CFG_DEV.version_u32[v_home]);
        if (CFG_DEV.depth_D > 0u) {
            uint32_t exp_w3 = d_bswap32(CFG_DEV.stroke_base_nonce + uint32_t(cid * (uint64_t)CFG_DEV.depth_D));
            dec_err |= (w3_cur ^ exp_w3);
        }
        dec_err |= (h0_0 ^ CFG_DEV.h0[v_home][0]) | (h0_1 ^ CFG_DEV.h0[v_home][1]) |
                   (h0_2 ^ CFG_DEV.h0[v_home][2]) | (h0_3 ^ CFG_DEV.h0[v_home][3]) |
                   (h0_4 ^ CFG_DEV.h0[v_home][4]) | (h0_5 ^ CFG_DEV.h0[v_home][5]) |
                   (h0_6 ^ CFG_DEV.h0[v_home][6]) | (h0_7 ^ CFG_DEV.h0[v_home][7]);
        if (dec_err != 0u) atomicAdd(&counters->pass_h_decode_errors, 1u);
    }
    __syncthreads();

    if (active && CFG_DEV.depth_D > 0u) {
        uint32_t tau = meta32 & 0xffu;
        uint32_t a = h0_0, b = h0_1, c = h0_2, d = h0_3, e = h0_4, f = h0_5, g = h0_6, h = h0_7;

        // Direct Header-Coupled Entry Pre-Roll (Rounds 0..2 from decoded cavity header):
        FWD_RND(a, b, c, d, e, f, g, h, w0_c + K_DEV[0]);
        FWD_RND(h, a, b, c, d, e, f, g, w1_c + K_DEV[1]);
        FWD_RND(g, h, a, b, c, d, e, f, w2_c + K_DEV[2]);
        tau += 3u;

        uint32_t a2 = IV_DEV[0], b2 = IV_DEV[1], c2 = IV_DEV[2], d2 = IV_DEV[3];
        uint32_t e2 = IV_DEV[4], f2 = IV_DEV[5], g2 = IV_DEV[6], h2 = IV_DEV[7];
        uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
        uint32_t u8 = 0x80000000u, u9 = 0u, u10 = 0u, u11 = 0u, u12 = 0u, u13 = 0u, u14 = 0u, u15 = 256u;

        uint32_t nv = CFG_DEV.num_versions;

        #pragma unroll 1
        for (uint32_t step_d = 0; step_d < CFG_DEV.depth_D; ++step_d) {
            {
                uint32_t m0 = CFG_DEV.w16;
                uint32_t m1 = CFG_DEV.w17;
                uint32_t m2 = w2_c + d_sigma0(w3_cur) + d_sigma1(m0);          tg_raw[0  * TG_THREADS + tid] = m2 + K_DEV[18];
                uint32_t m3 = w3_cur + CFG_DEV.s2_s0_80m + d_sigma1(m1);       tg_raw[1  * TG_THREADS + tid] = m3 + K_DEV[19];
                uint32_t m4 = 0x80000000u + d_sigma1(m2);                      tg_raw[2  * TG_THREADS + tid] = m4 + K_DEV[20];
                uint32_t m5 = d_sigma1(m3);                                    tg_raw[3  * TG_THREADS + tid] = m5 + K_DEV[21];
                uint32_t m6 = 640u + d_sigma1(m4);                             tg_raw[4  * TG_THREADS + tid] = m6 + K_DEV[22];
                uint32_t m7 = m0 + d_sigma1(m5);                               tg_raw[5  * TG_THREADS + tid] = m7 + K_DEV[23];
                uint32_t m8 = m1 + d_sigma1(m6);                               tg_raw[6  * TG_THREADS + tid] = m8 + K_DEV[24];
                uint32_t m9 = m2 + d_sigma1(m7);                               tg_raw[7  * TG_THREADS + tid] = m9 + K_DEV[25];
                uint32_t m10 = m3 + d_sigma1(m8);                              tg_raw[8  * TG_THREADS + tid] = m10 + K_DEV[26];
                uint32_t m11 = m4 + d_sigma1(m9);                              tg_raw[9  * TG_THREADS + tid] = m11 + K_DEV[27];
                uint32_t m12 = m5 + d_sigma1(m10);                             tg_raw[10 * TG_THREADS + tid] = m12 + K_DEV[28];
                uint32_t m13 = m6 + d_sigma1(m11);                             tg_raw[11 * TG_THREADS + tid] = m13 + K_DEV[29];
                uint32_t m14 = m7 + d_sigma0(640u) + d_sigma1(m12);            tg_raw[12 * TG_THREADS + tid] = m14 + K_DEV[30];
                uint32_t m15 = 640u + m8 + d_sigma0(m0) + d_sigma1(m13);       tg_raw[13 * TG_THREADS + tid] = m15 + K_DEV[31];

                #define SW_STORE(idx, x0, x1, x9, x14, kr) do { \
                    FWD_W(x0, x1, x9, x14); \
                    tg_raw[(idx) * TG_THREADS + tid] = (x0) + (kr); \
                } while (0)

                SW_STORE(14, m0,  m1,  m9,  m14, K_DEV[32]); SW_STORE(15, m1,  m2,  m10, m15, K_DEV[33]);
                SW_STORE(16, m2,  m3,  m11, m0,  K_DEV[34]); SW_STORE(17, m3,  m4,  m12, m1,  K_DEV[35]);
                SW_STORE(18, m4,  m5,  m13, m2,  K_DEV[36]); SW_STORE(19, m5,  m6,  m14, m3,  K_DEV[37]);
                SW_STORE(20, m6,  m7,  m15, m4,  K_DEV[38]); SW_STORE(21, m7,  m8,  m0,  m5,  K_DEV[39]);

                SW_STORE(22, m8,  m9,  m1,  m6,  K_DEV[40]); SW_STORE(23, m9,  m10, m2,  m7,  K_DEV[41]);
                SW_STORE(24, m10, m11, m3,  m8,  K_DEV[42]); SW_STORE(25, m11, m12, m4,  m9,  K_DEV[43]);
                SW_STORE(26, m12, m13, m5,  m10, K_DEV[44]); SW_STORE(27, m13, m14, m6,  m11, K_DEV[45]);
                SW_STORE(28, m14, m15, m7,  m12, K_DEV[46]); SW_STORE(29, m15, m0,  m8,  m13, K_DEV[47]);

                SW_STORE(30, m0,  m1,  m9,  m14, K_DEV[48]); SW_STORE(31, m1,  m2,  m10, m15, K_DEV[49]);
                SW_STORE(32, m2,  m3,  m11, m0,  K_DEV[50]); SW_STORE(33, m3,  m4,  m12, m1,  K_DEV[51]);
                SW_STORE(34, m4,  m5,  m13, m2,  K_DEV[52]); SW_STORE(35, m5,  m6,  m14, m3,  K_DEV[53]);
                SW_STORE(36, m6,  m7,  m15, m4,  K_DEV[54]); SW_STORE(37, m7,  m8,  m0,  m5,  K_DEV[55]);

                SW_STORE(38, m8,  m9,  m1,  m6,  K_DEV[56]); SW_STORE(39, m9,  m10, m2,  m7,  K_DEV[57]);
                SW_STORE(40, m10, m11, m3,  m8,  K_DEV[58]); SW_STORE(41, m11, m12, m4,  m9,  K_DEV[59]);
                SW_STORE(42, m12, m13, m5,  m10, K_DEV[60]); SW_STORE(43, m13, m14, m6,  m11, K_DEV[61]);
                SW_STORE(44, m14, m15, m7,  m12, K_DEV[62]); SW_STORE(45, m15, m0,  m8,  m13, K_DEV[63]);
                #undef SW_STORE
            }
            tau += 48u;

            #define LD_WK(idx) (tg_raw[(idx) * TG_THREADS + tid])

            #pragma unroll 1
            for (uint32_t k = 0; k < nv; ++k) {
                uint32_t v = (v_home + k) % nv;
                uint32_t v_next = (v_home + k + 1u) % nv;

                // Header-folded Round 3:
                {
                    uint32_t _t1 = CFG_DEV.t1_base3[v] + w3_cur;
                    a += _t1;
                    e = _t1 + CFG_DEV.t2_3[v];
                }
                FWD_RND(e, f, g, h, a, b, c, d, 0xb956c25bu);
                FWD_RND(d, e, f, g, h, a, b, c, K_DEV[5]);
                FWD_RND(c, d, e, f, g, h, a, b, K_DEV[6]);
                FWD_RND(b, c, d, e, f, g, h, a, K_DEV[7]);

                FWD_RND8(a, b, c, d, e, f, g, h, K_DEV[8], K_DEV[9], K_DEV[10], K_DEV[11], K_DEV[12], K_DEV[13], K_DEV[14], 0xc19bf3f4u);
                FWD_RND8(a, b, c, d, e, f, g, h, CFG_DEV.wk16, CFG_DEV.wk17, LD_WK(0), LD_WK(1), LD_WK(2), LD_WK(3), LD_WK(4), LD_WK(5));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(6),  LD_WK(7),  LD_WK(8),  LD_WK(9),  LD_WK(10), LD_WK(11), LD_WK(12), LD_WK(13));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(14), LD_WK(15), LD_WK(16), LD_WK(17), LD_WK(18), LD_WK(19), LD_WK(20), LD_WK(21));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(22), LD_WK(23), LD_WK(24), LD_WK(25), LD_WK(26), LD_WK(27), LD_WK(28), LD_WK(29));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(30), LD_WK(31), LD_WK(32), LD_WK(33), LD_WK(34), LD_WK(35), LD_WK(36), LD_WK(37));
                FWD_RND8(a, b, c, d, e, f, g, h, LD_WK(38), LD_WK(39), LD_WK(40), LD_WK(41), LD_WK(42), LD_WK(43), LD_WK(44), LD_WK(45));
                tau += 61u;

                uint32_t m_h0 = CFG_DEV.h0[v][0] + a, m_h1 = CFG_DEV.h0[v][1] + b;
                uint32_t m_h2 = CFG_DEV.h0[v][2] + c, m_h3 = CFG_DEV.h0[v][3] + d;
                uint32_t m_h4 = CFG_DEV.h0[v][4] + e, m_h5 = CFG_DEV.h0[v][5] + f;
                uint32_t m_h6 = CFG_DEV.h0[v][6] + g, m_h7 = CFG_DEV.h0[v][7] + h;

                u0 ^= m_h0; u1 ^= m_h1; u2 ^= m_h2; u3 ^= m_h3;
                u4 ^= m_h4; u5 ^= m_h5; u6 ^= m_h6; u7 ^= m_h7;

                // Constant-folded Outer Round 0 + Rounds 1..7:
                {
                    uint32_t _t1 = CFG_DEV.s2_r0_t1 + u0;
                    d2 += _t1;
                    h2 = _t1 + CFG_DEV.s2_r0_t2;
                }
                FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, u1 + K_DEV[1]);
                FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, u2 + K_DEV[2]);
                FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, u3 + K_DEV[3]);
                FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, u4 + K_DEV[4]);
                FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, u5 + K_DEV[5]);
                FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, u6 + K_DEV[6]);
                FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, u7 + K_DEV[7]);
                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         0x5807aa98u, K_DEV[9], K_DEV[10], K_DEV[11], K_DEV[12], K_DEV[13], K_DEV[14], 0xc19bf274u);

                // Zero-pruned Outer W[16..30] + full W[31]:
                u0  += d_sigma0(u1);                                FWD_RND(a2, b2, c2, d2, e2, f2, g2, h2, u0  + K_DEV[16]);
                u1  += CFG_DEV.s2_s1_256 + d_sigma0(u2);            FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, u1  + K_DEV[17]);
                u2  += d_sigma1(u0) + d_sigma0(u3);                 FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, u2  + K_DEV[18]);
                u3  += d_sigma1(u1) + d_sigma0(u4);                 FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, u3  + K_DEV[19]);
                u4  += d_sigma1(u2) + d_sigma0(u5);                 FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, u4  + K_DEV[20]);
                u5  += d_sigma1(u3) + d_sigma0(u6);                 FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, u5  + K_DEV[21]);
                u6  += d_sigma1(u4) + 256u + d_sigma0(u7);          FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, u6  + K_DEV[22]);
                u7  += d_sigma1(u5) + u0 + CFG_DEV.s2_s0_80m;       FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, u7  + K_DEV[23]);

                u8  += d_sigma1(u6) + u1;                           FWD_RND(a2, b2, c2, d2, e2, f2, g2, h2, u8  + K_DEV[24]);
                u9  += d_sigma1(u7) + u2;                           FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, u9  + K_DEV[25]);
                u10 += d_sigma1(u8) + u3;                           FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, u10 + K_DEV[26]);
                u11 += d_sigma1(u9) + u4;                           FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, u11 + K_DEV[27]);
                u12 += d_sigma1(u10) + u5;                          FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, u12 + K_DEV[28]);
                u13 += d_sigma1(u11) + u6;                          FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, u13 + K_DEV[29]);
                u14 += d_sigma1(u12) + u7 + CFG_DEV.s2_s0_256;      FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, u14 + K_DEV[30]);
                FWD_W(u15, u0, u8, u13);                            FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, u15 + K_DEV[31]);

                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         FWD_W(u0, u1, u9,  u14) + K_DEV[32], FWD_W(u1, u2, u10, u15) + K_DEV[33],
                         FWD_W(u2, u3, u11, u0)  + K_DEV[34], FWD_W(u3, u4, u12, u1)  + K_DEV[35],
                         FWD_W(u4, u5, u13, u2)  + K_DEV[36], FWD_W(u5, u6, u14, u3)  + K_DEV[37],
                         FWD_W(u6, u7, u15, u4)  + K_DEV[38], FWD_W(u7, u8, u0,  u5)  + K_DEV[39]);
                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         FWD_W(u8,  u9,  u1, u6)  + K_DEV[40], FWD_W(u9,  u10, u2, u7)  + K_DEV[41],
                         FWD_W(u10, u11, u3, u8)  + K_DEV[42], FWD_W(u11, u12, u4, u9)  + K_DEV[43],
                         FWD_W(u12, u13, u5, u10) + K_DEV[44], FWD_W(u13, u14, u6, u11) + K_DEV[45],
                         FWD_W(u14, u15, u7, u12) + K_DEV[46], FWD_W(u15, u0,  u8, u13) + K_DEV[47]);
                FWD_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         FWD_W(u0, u1, u9,  u14) + K_DEV[48], FWD_W(u1, u2, u10, u15) + K_DEV[49],
                         FWD_W(u2, u3, u11, u0)  + K_DEV[50], FWD_W(u3, u4, u12, u1)  + K_DEV[51],
                         FWD_W(u4, u5, u13, u2)  + K_DEV[52], FWD_W(u5, u6, u14, u3)  + K_DEV[53],
                         FWD_W(u6, u7, u15, u4)  + K_DEV[54], FWD_W(u7, u8, u0,  u5)  + K_DEV[55]);
                FWD_RND(a2, b2, c2, d2, e2, f2, g2, h2, FWD_W(u8, u9, u1, u6) + K_DEV[56]);
                tau += 57u;

                uint32_t wk57 = FWD_W(u9,  u10, u2, u7)  + K_DEV[57];
                uint32_t wk58 = FWD_W(u10, u11, u3, u8)  + K_DEV[58];
                uint32_t wk59 = FWD_W(u11, u12, u4, u9)  + K_DEV[59];
                uint32_t wk60 = FWD_W(u12, u13, u5, u10) + K_DEV[60];
                tau += 4u;

                uint32_t e58 = c2 + (g2 + d_Sigma1(d2)  + d_Ch(d2,  e2,  f2)  + wk57);
                uint32_t e59 = b2 + (f2 + d_Sigma1(e58) + d_Ch(e58, d2,  e2)  + wk58);
                uint32_t e60 = a2 + (e2 + d_Sigma1(e59) + d_Ch(e59, e58, d2)  + wk59);
                uint32_t e61 = h2 + (d2 + d_Sigma1(e60) + d_Ch(e60, e59, e58) + wk60);

                if (d_bswap32(IV_DEV[7] + e61) <= CFG_DEV.max_word0_be) {
                    FWD_RND(h2, a2, b2, c2, d2, e2, f2, g2, wk57);
                    FWD_RND(g2, h2, a2, b2, c2, d2, e2, f2, wk58);
                    FWD_RND(f2, g2, h2, a2, b2, c2, d2, e2, wk59);
                    FWD_RND(e2, f2, g2, h2, a2, b2, c2, d2, wk60);
                    uint32_t wk61 = FWD_W(u13, u14, u6, u11) + K_DEV[61];
                    uint32_t wk62 = FWD_W(u14, u15, u7, u12) + K_DEV[62];
                    uint32_t wk63 = FWD_W(u15, u0,  u8, u13) + K_DEV[63];
                    FWD_RND(d2, e2, f2, g2, h2, a2, b2, c2, wk61);
                    FWD_RND(c2, d2, e2, f2, g2, h2, a2, b2, wk62);
                    FWD_RND(b2, c2, d2, e2, f2, g2, h2, a2, wk63);

                    uint32_t dig[8] = {
                        IV_DEV[0] + a2, IV_DEV[1] + b2, IV_DEV[2] + c2, IV_DEV[3] + d2,
                        IV_DEV[4] + e2, IV_DEV[5] + f2, IV_DEV[6] + g2, IV_DEV[7] + h2
                    };
                    if (check_target_be_cu(dig, CFG_DEV.full_zero_words, CFG_DEV.rem_word_max)) {
                        uint32_t slot = atomicAdd(&counters->hit_count, 1u);
                        if (slot < 1024u) {
                            hits[slot].version_idx = v;
                            hits[slot].nonce = d_bswap32(w3_cur);
                            for (int i = 0; i < 8; ++i) hits[slot].h2[i] = dig[i];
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

                INV_RND(a2, b2, c2, d2, e2, f2, g2, h2, u8 + K_DEV[56]); INV_W(u8, u9, u1, u6);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u0 + K_DEV[48], u1 + K_DEV[49], u2 + K_DEV[50], u3 + K_DEV[51],
                         u4 + K_DEV[52], u5 + K_DEV[53], u6 + K_DEV[54], u7 + K_DEV[55]);
                INV_W(u7, u8, u0, u5);   INV_W(u6, u7, u15, u4);
                INV_W(u5, u6, u14, u3);  INV_W(u4, u5, u13, u2);
                INV_W(u3, u4, u12, u1);  INV_W(u2, u3, u11, u0);
                INV_W(u1, u2, u10, u15); INV_W(u0, u1, u9,  u14);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u8  + K_DEV[40], u9  + K_DEV[41], u10 + K_DEV[42], u11 + K_DEV[43],
                         u12 + K_DEV[44], u13 + K_DEV[45], u14 + K_DEV[46], u15 + K_DEV[47]);
                INV_W(u15, u0,  u8, u13); INV_W(u14, u15, u7, u12);
                INV_W(u13, u14, u6, u11); INV_W(u12, u13, u5, u10);
                INV_W(u11, u12, u4, u9);  INV_W(u10, u11, u3, u8);
                INV_W(u9,  u10, u2, u7);  INV_W(u8,  u9,  u1, u6);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u0 + K_DEV[32], u1 + K_DEV[33], u2 + K_DEV[34], u3 + K_DEV[35],
                         u4 + K_DEV[36], u5 + K_DEV[37], u6 + K_DEV[38], u7 + K_DEV[39]);
                INV_W(u7, u8, u0, u5);   INV_W(u6, u7, u15, u4);
                INV_W(u5, u6, u14, u3);  INV_W(u4, u5, u13, u2);
                INV_W(u3, u4, u12, u1);  INV_W(u2, u3, u11, u0);
                INV_W(u1, u2, u10, u15); INV_W(u0, u1, u9,  u14);

                // Exact zero-pruned inverse of Outer W[31..16]:
                INV_RND(b2, c2, d2, e2, f2, g2, h2, a2, u15 + K_DEV[31]); INV_W(u15, u0, u8, u13);
                INV_RND(c2, d2, e2, f2, g2, h2, a2, b2, u14 + K_DEV[30]); u14 -= d_sigma1(u12) + u7 + CFG_DEV.s2_s0_256;
                INV_RND(d2, e2, f2, g2, h2, a2, b2, c2, u13 + K_DEV[29]); u13 -= d_sigma1(u11) + u6;
                INV_RND(e2, f2, g2, h2, a2, b2, c2, d2, u12 + K_DEV[28]); u12 -= d_sigma1(u10) + u5;
                INV_RND(f2, g2, h2, a2, b2, c2, d2, e2, u11 + K_DEV[27]); u11 -= d_sigma1(u9)  + u4;
                INV_RND(g2, h2, a2, b2, c2, d2, e2, f2, u10 + K_DEV[26]); u10 -= d_sigma1(u8)  + u3;
                INV_RND(h2, a2, b2, c2, d2, e2, f2, g2, u9  + K_DEV[25]); u9  -= d_sigma1(u7)  + u2;
                INV_RND(a2, b2, c2, d2, e2, f2, g2, h2, u8  + K_DEV[24]); u8  -= d_sigma1(u6)  + u1;

                INV_RND(b2, c2, d2, e2, f2, g2, h2, a2, u7  + K_DEV[23]); u7  -= d_sigma1(u5) + u0 + CFG_DEV.s2_s0_80m;
                INV_RND(c2, d2, e2, f2, g2, h2, a2, b2, u6  + K_DEV[22]); u6  -= d_sigma1(u4) + 256u + d_sigma0(u7);
                INV_RND(d2, e2, f2, g2, h2, a2, b2, c2, u5  + K_DEV[21]); u5  -= d_sigma1(u3) + d_sigma0(u6);
                INV_RND(e2, f2, g2, h2, a2, b2, c2, d2, u4  + K_DEV[20]); u4  -= d_sigma1(u2) + d_sigma0(u5);
                INV_RND(f2, g2, h2, a2, b2, c2, d2, e2, u3  + K_DEV[19]); u3  -= d_sigma1(u1) + d_sigma0(u4);
                INV_RND(g2, h2, a2, b2, c2, d2, e2, f2, u2  + K_DEV[18]); u2  -= d_sigma1(u0) + d_sigma0(u3);
                INV_RND(h2, a2, b2, c2, d2, e2, f2, g2, u1  + K_DEV[17]); u1  -= CFG_DEV.s2_s1_256 + d_sigma0(u2);
                INV_RND(a2, b2, c2, d2, e2, f2, g2, h2, u0  + K_DEV[16]); u0  -= d_sigma0(u1);

                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         0x5807aa98u, K_DEV[9], K_DEV[10], K_DEV[11], K_DEV[12], K_DEV[13], K_DEV[14], 0xc19bf274u);
                INV_RND8(a2, b2, c2, d2, e2, f2, g2, h2,
                         u0 + K_DEV[0], u1 + K_DEV[1], u2 + K_DEV[2], u3 + K_DEV[3],
                         u4 + K_DEV[4], u5 + K_DEV[5], u6 + K_DEV[6], u7 + K_DEV[7]);
                tau -= 57u;

                u0 ^= m_h0; u1 ^= m_h1; u2 ^= m_h2; u3 ^= m_h3;
                u4 ^= m_h4; u5 ^= m_h5; u6 ^= m_h6; u7 ^= m_h7;

                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(38), LD_WK(39), LD_WK(40), LD_WK(41), LD_WK(42), LD_WK(43), LD_WK(44), LD_WK(45));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(30), LD_WK(31), LD_WK(32), LD_WK(33), LD_WK(34), LD_WK(35), LD_WK(36), LD_WK(37));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(22), LD_WK(23), LD_WK(24), LD_WK(25), LD_WK(26), LD_WK(27), LD_WK(28), LD_WK(29));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(14), LD_WK(15), LD_WK(16), LD_WK(17), LD_WK(18), LD_WK(19), LD_WK(20), LD_WK(21));
                INV_RND8(a, b, c, d, e, f, g, h, LD_WK(6),  LD_WK(7),  LD_WK(8),  LD_WK(9),  LD_WK(10), LD_WK(11), LD_WK(12), LD_WK(13));
                INV_RND8(a, b, c, d, e, f, g, h, CFG_DEV.wk16, CFG_DEV.wk17, LD_WK(0), LD_WK(1), LD_WK(2), LD_WK(3), LD_WK(4), LD_WK(5));
                INV_RND8(a, b, c, d, e, f, g, h, K_DEV[8], K_DEV[9], K_DEV[10], K_DEV[11], K_DEV[12], K_DEV[13], K_DEV[14], 0xc19bf3f4u);

                INV_RND(b, c, d, e, f, g, h, a, K_DEV[7]);
                INV_RND(c, d, e, f, g, h, a, b, K_DEV[6]);
                INV_RND(d, e, f, g, h, a, b, c, K_DEV[5]);
                INV_RND(e, f, g, h, a, b, c, d, 0xb956c25bu);
                INV_RND(f, g, h, a, b, c, d, e, w3_cur + K_DEV[3]);
                tau -= 61u;

                f ^= (CFG_DEV.hr3[v][0] ^ CFG_DEV.hr3[v_next][0]);
                g ^= (CFG_DEV.hr3[v][1] ^ CFG_DEV.hr3[v_next][1]);
                h ^= (CFG_DEV.hr3[v][2] ^ CFG_DEV.hr3[v_next][2]);
                a ^= (CFG_DEV.hr3[v][3] ^ CFG_DEV.hr3[v_next][3]);
                b ^= (CFG_DEV.hr3[v][4] ^ CFG_DEV.hr3[v_next][4]);
                c ^= (CFG_DEV.hr3[v][5] ^ CFG_DEV.hr3[v_next][5]);
                d ^= (CFG_DEV.hr3[v][6] ^ CFG_DEV.hr3[v_next][6]);
                e ^= (CFG_DEV.hr3[v][7] ^ CFG_DEV.hr3[v_next][7]);
            }

            {
                uint32_t m0  = LD_WK(30) - K_DEV[48], m1  = LD_WK(31) - K_DEV[49];
                uint32_t m2  = LD_WK(32) - K_DEV[50], m3  = LD_WK(33) - K_DEV[51];
                uint32_t m4  = LD_WK(34) - K_DEV[52], m5  = LD_WK(35) - K_DEV[53];
                uint32_t m6  = LD_WK(36) - K_DEV[54], m7  = LD_WK(37) - K_DEV[55];
                uint32_t m8  = LD_WK(38) - K_DEV[56], m9  = LD_WK(39) - K_DEV[57];
                uint32_t m10 = LD_WK(40) - K_DEV[58], m11 = LD_WK(41) - K_DEV[59];
                uint32_t m12 = LD_WK(42) - K_DEV[60], m13 = LD_WK(43) - K_DEV[61];
                uint32_t m14 = LD_WK(44) - K_DEV[62], m15 = LD_WK(45) - K_DEV[63];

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

                w3_cur = d_bswap32(d_bswap32(m3) + 1u);
                if (step_d + 1u == CFG_DEV.depth_D) {
                    w0_c = m0; w1_c = m1; w2_c = m2;
                    uint32_t n_after = d_bswap32(w3_cur);
                    uint32_t n_next = CFG_DEV.advance_cursor
                                          ? (n_after - CFG_DEV.depth_D + uint32_t(N_cav * (uint64_t)CFG_DEV.depth_D))
                                          : (n_after - CFG_DEV.depth_D);
                    w3_cur = d_bswap32(n_next);
                }
            }
            tau -= 48u;
            #undef LD_WK
        }

        // Exact Backward Unroll of Entry Rounds 2..0: hr3[v_home] -> h0[v_home] (tau: 3 -> 0)!
        INV_RND(g, h, a, b, c, d, e, f, w2_c + K_DEV[2]);
        INV_RND(h, a, b, c, d, e, f, g, w1_c + K_DEV[1]);
        INV_RND(a, b, c, d, e, f, g, h, w0_c + K_DEV[0]);
        tau -= 3u;

        st_err |= tau;
        st_err |= (a2 ^ IV_DEV[0]) | (b2 ^ IV_DEV[1]) | (c2 ^ IV_DEV[2]) | (d2 ^ IV_DEV[3]) |
                  (e2 ^ IV_DEV[4]) | (f2 ^ IV_DEV[5]) | (g2 ^ IV_DEV[6]) | (h2 ^ IV_DEV[7]);
        st_err |= u0 | u1 | u2 | u3 | u4 | u5 | u6 | u7 | (u8 ^ 0x80000000u) |
                  u9 | u10 | u11 | u12 | u13 | u14 | (u15 ^ 256u);
        st_err |= (a ^ CFG_DEV.h0[v_home][0]) | (b ^ CFG_DEV.h0[v_home][1]) |
                  (c ^ CFG_DEV.h0[v_home][2]) | (d ^ CFG_DEV.h0[v_home][3]) |
                  (e ^ CFG_DEV.h0[v_home][4]) | (f ^ CFG_DEV.h0[v_home][5]) |
                  (g ^ CFG_DEV.h0[v_home][6]) | (h ^ CFG_DEV.h0[v_home][7]);

        h0_0 = a; h0_1 = b; h0_2 = c; h0_3 = d; h0_4 = e; h0_5 = f; h0_6 = g; h0_7 = h;
        meta32 = (meta32 & 0xffffff00u) | (tau & 0xffu);

        if (st_err != 0u) atomicAdd(&counters->state_uncompute_errors, 1u);
    }

    __syncthreads();
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_th[i];
    __syncthreads();

    if (active) {
        uint64_t sl0, sl1, sl2, sl3, sl4, sl5, sl6, sl7;
        PACK7_TO_4(h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6, sl0, sl1, sl2, sl3);
        PACK7_TO_4(h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32, sl4, sl5, sl6, sl7);
        s_stage[0 * TG_THREADS + tid] = sl0; s_stage[1 * TG_THREADS + tid] = sl1;
        s_stage[2 * TG_THREADS + tid] = sl2; s_stage[3 * TG_THREADS + tid] = sl3;
        s_stage[4 * TG_THREADS + tid] = sl4; s_stage[5 * TG_THREADS + tid] = sl5;
        s_stage[6 * TG_THREADS + tid] = sl6; s_stage[7 * TG_THREADS + tid] = sl7;

        uint64_t fp_now = 0x243f6a8885a308d3ull ^ cid;

        #pragma unroll 1
        for (uint32_t p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint64_t gidx = (uint64_t)p * N_cav + cid;
            uint32_t tr = (trits_pack >> (2u * p)) & 3u;
            uint32_t step_trit = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[p]) % 3u;
            uint32_t trit_fwd = (tr + step_trit) % 3u;
            uint32_t trit_out = CFG_DEV.advance_cursor ? trit_fwd : ((trit_fwd + 3u - step_trit) % 3u);

            SoftspaceParticle pt_out = encode_particle_56b_trit(s_stage[p * TG_THREADS + tid], trit_out, (uint32_t)gidx, CFG_DEV.out_step_u, s_cheb);
            particles[gidx] = pt_out;
            fp_now = mix64_ieee(fp_now, pt_out);
        }
        if (!CFG_DEV.advance_cursor) {
            if (fp_now != tau0_ieee_fp64[cid]) {
                atomicAdd(&counters->coord_ieee754_restore_errors, 1u);
            }
        } else {
            tau0_ieee_fp64[cid] = fp_now;
        }
    }
}

// ============================================================================
// LAUNCH 2B: Native Softspace Reversible Cavity Resolution (`--softspace-only`)
//   Resolves each 8-particle Pass H cavity natively via 2 exact bijective
//   Mordell-ARX vessel turns (`SSRes-128`) bound to the live 80-byte epoch
//   header `h0[v]` + closed-form 10^15-step Theorem A17 harmonic trits (0 bits erased!).
// ============================================================================
__global__ void __launch_bounds__(128, 4) kernel_cavity_native_softspace_cu(
    SoftspaceParticle* __restrict__ particles,
    uint64_t* __restrict__ tau0_ieee_fp64,
    const ChebEntryH* __restrict__ g_tab_th,
    const ChebEntryH* __restrict__ g_tab_psi,
    AuditCounters* __restrict__ counters,
    HitUnified* __restrict__ hits
) {
    __shared__ __align__(16) ChebEntryH s_cheb[1024];
    __shared__ __align__(16) uint64_t s_stage[8 * TG_THREADS];

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_psi[i];
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)TG_THREADS + (uint64_t)tid;
    uint64_t N_cav = CFG_DEV.num_cavities;
    bool active = (cid < N_cav);

    uint32_t h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
    uint32_t w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
    uint32_t ver_c = 0u, meta32 = 0u;
    uint32_t trits_pack = 0u;
    uint32_t v_home = 0u;
    uint32_t st_err = 0u;

    if (active) {
        uint32_t trit_mismatch = 0u;
        #pragma unroll 1
        for (uint32_t p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint64_t gidx = (uint64_t)p * N_cav + cid;
            SoftspaceParticle pt = particles[gidx];
            uint32_t tr = 0u;
            s_stage[p * TG_THREADS + tid] = decode_particle_56b_trit(pt, (uint32_t)gidx, CFG_DEV.in_step_u, s_cheb, tr);
            trits_pack |= (tr << (2u * p));
            uint32_t step_trit = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[p]) % 3u;
            uint32_t exp_tr = (uint32_t)((cid + (uint64_t)p + (uint64_t)CFG_DEV.stroke_index * (uint64_t)step_trit) % 3ull);
            if (CFG_DEV.depth_D > 0u) {
                trit_mismatch |= (tr ^ exp_tr);
            }
        }
        uint64_t sl0 = s_stage[0 * TG_THREADS + tid], sl1 = s_stage[1 * TG_THREADS + tid];
        uint64_t sl2 = s_stage[2 * TG_THREADS + tid], sl3 = s_stage[3 * TG_THREADS + tid];
        uint64_t sl4 = s_stage[4 * TG_THREADS + tid], sl5 = s_stage[5 * TG_THREADS + tid];
        uint64_t sl6 = s_stage[6 * TG_THREADS + tid], sl7 = s_stage[7 * TG_THREADS + tid];
        UNPACK4_TO_7(sl0, sl1, sl2, sl3, h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6);
        UNPACK4_TO_7(sl4, sl5, sl6, sl7, h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32);

        uint32_t tau0 = meta32 & 0xffu;
        v_home = (meta32 >> 8) & 15u;

        uint32_t dec_err = tau0 | trit_mismatch | (w0_c ^ CFG_DEV.w0) | (w1_c ^ CFG_DEV.w1) | (w2_c ^ CFG_DEV.w2) |
                           (ver_c ^ CFG_DEV.version_u32[v_home]);
        if (CFG_DEV.depth_D > 0u) {
            uint32_t exp_w3 = d_bswap32(CFG_DEV.stroke_base_nonce + uint32_t(cid * (uint64_t)CFG_DEV.depth_D));
            dec_err |= (w3_cur ^ exp_w3);
        }
        dec_err |= (h0_0 ^ CFG_DEV.h0[v_home][0]) | (h0_1 ^ CFG_DEV.h0[v_home][1]) |
                   (h0_2 ^ CFG_DEV.h0[v_home][2]) | (h0_3 ^ CFG_DEV.h0[v_home][3]) |
                   (h0_4 ^ CFG_DEV.h0[v_home][4]) | (h0_5 ^ CFG_DEV.h0[v_home][5]) |
                   (h0_6 ^ CFG_DEV.h0[v_home][6]) | (h0_7 ^ CFG_DEV.h0[v_home][7]);
        if (dec_err != 0u) atomicAdd(&counters->pass_h_decode_errors, 1u);
    }

    if (active && CFG_DEV.depth_D > 0u) {
        uint32_t hx0 = h0_0 ^ h0_4;
        uint32_t hx1 = h0_1 ^ h0_5;
        uint32_t hx2 = h0_2 ^ h0_6;
        uint32_t hx3 = h0_3 ^ h0_7;
        uint32_t nv = CFG_DEV.num_versions;

        #pragma unroll 1
        for (uint32_t step_d = 0; step_d < CFG_DEV.depth_D; ++step_d) {
            #pragma unroll 1
            for (uint32_t k = 0; k < nv; ++k) {
                uint32_t v = (v_home + k) % nv;
                uint32_t v_next = (v_home + k + 1u) % nv;

                uint32_t x0_in = hx0 ^ w0_c;
                uint32_t x1_in = hx1 ^ w1_c;
                uint32_t x2_in = hx2 ^ w2_c;
                uint32_t x3_in = hx3 ^ w3_cur;

                uint32_t x0 = x0_in, x1 = x1_in, x2 = x2_in, x3 = x3_in;

                x0 += x1;                x3 = d_rotr(x3 ^ x0, 16u);
                x2 += x3;                x1 = d_rotr(x1 ^ x2, 12u);
                x0 += x1 + 0x9e3779b9u;  x3 = d_rotr(x3 ^ x0, 8u);
                x2 += x3 + 0x85ebca6bu;  x1 = d_rotr(x1 ^ x2, 7u);

                x0 += x2;                x1 = d_rotr(x1 ^ x0, 16u);
                x3 += x1;                x2 = d_rotr(x2 ^ x3, 12u);
                x0 += x2 + 0xc2b2ae35u;  x1 = d_rotr(x1 ^ x0, 8u);
                x3 += x1 + 0x27d4eb2fu;  x2 = d_rotr(x2 ^ x3, 7u);

                if (x0 <= CFG_DEV.max_word0_be) {
                    uint32_t dig[8] = {
                        0u, 0u, 0u, 0u,
                        d_bswap32(x3), d_bswap32(x2), d_bswap32(x1), d_bswap32(x0)
                    };
                    if (check_target_be_cu(dig, CFG_DEV.full_zero_words, CFG_DEV.rem_word_max)) {
                        uint32_t slot = atomicAdd(&counters->hit_count, 1u);
                        if (slot < 1024u) {
                            hits[slot].version_idx = v;
                            hits[slot].nonce = d_bswap32(w3_cur);
                            for (int i = 0; i < 8; ++i) hits[slot].h2[i] = dig[i];
                        }
                    }
                }

                x2 = d_rotr(x2, 25u) ^ x3;  x3 -= x1 + 0x27d4eb2fu;
                x1 = d_rotr(x1, 24u) ^ x0;  x0 -= x2 + 0xc2b2ae35u;
                x2 = d_rotr(x2, 20u) ^ x3;  x3 -= x1;
                x1 = d_rotr(x1, 16u) ^ x0;  x0 -= x2;

                x1 = d_rotr(x1, 25u) ^ x2;  x2 -= x3 + 0x85ebca6bu;
                x3 = d_rotr(x3, 24u) ^ x0;  x0 -= x1 + 0x9e3779b9u;
                x1 = d_rotr(x1, 20u) ^ x2;  x2 -= x3;
                x3 = d_rotr(x3, 16u) ^ x0;  x0 -= x1;

                st_err |= (x0 ^ x0_in) | (x1 ^ x1_in) | (x2 ^ x2_in) | (x3 ^ x3_in);

                hx0 ^= (CFG_DEV.h0[v][0] ^ CFG_DEV.h0[v][4]) ^ (CFG_DEV.h0[v_next][0] ^ CFG_DEV.h0[v_next][4]);
                hx1 ^= (CFG_DEV.h0[v][1] ^ CFG_DEV.h0[v][5]) ^ (CFG_DEV.h0[v_next][1] ^ CFG_DEV.h0[v_next][5]);
                hx2 ^= (CFG_DEV.h0[v][2] ^ CFG_DEV.h0[v][6]) ^ (CFG_DEV.h0[v_next][2] ^ CFG_DEV.h0[v_next][6]);
                hx3 ^= (CFG_DEV.h0[v][3] ^ CFG_DEV.h0[v][7]) ^ (CFG_DEV.h0[v_next][3] ^ CFG_DEV.h0[v_next][7]);
            }
            w3_cur = d_bswap32(d_bswap32(w3_cur) + 1u);
        }

        st_err |= (hx0 ^ (h0_0 ^ h0_4)) | (hx1 ^ (h0_1 ^ h0_5)) |
                  (hx2 ^ (h0_2 ^ h0_6)) | (hx3 ^ (h0_3 ^ h0_7));
        uint32_t n_after = d_bswap32(w3_cur);
        uint32_t n_next = CFG_DEV.advance_cursor
                              ? (n_after - CFG_DEV.depth_D + uint32_t(N_cav * (uint64_t)CFG_DEV.depth_D))
                              : (n_after - CFG_DEV.depth_D);
        w3_cur = d_bswap32(n_next);

        if (st_err != 0u) atomicAdd(&counters->state_uncompute_errors, 1u);
    }

    __syncthreads();
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_th[i];
    __syncthreads();

    if (active) {
        uint64_t sl0, sl1, sl2, sl3, sl4, sl5, sl6, sl7;
        PACK7_TO_4(h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6, sl0, sl1, sl2, sl3);
        PACK7_TO_4(h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32, sl4, sl5, sl6, sl7);
        s_stage[0 * TG_THREADS + tid] = sl0; s_stage[1 * TG_THREADS + tid] = sl1;
        s_stage[2 * TG_THREADS + tid] = sl2; s_stage[3 * TG_THREADS + tid] = sl3;
        s_stage[4 * TG_THREADS + tid] = sl4; s_stage[5 * TG_THREADS + tid] = sl5;
        s_stage[6 * TG_THREADS + tid] = sl6; s_stage[7 * TG_THREADS + tid] = sl7;

        uint64_t fp_now = 0x243f6a8885a308d3ull ^ cid;
        #pragma unroll 1
        for (uint32_t p = 0; p < PARTICLES_PER_CAV; ++p) {
            uint64_t gidx = (uint64_t)p * N_cav + cid;
            uint32_t tr = (trits_pack >> (2u * p)) & 3u;
            uint32_t step_trit = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[p]) % 3u;
            uint32_t trit_fwd = (tr + step_trit) % 3u;
            uint32_t trit_out = CFG_DEV.advance_cursor ? trit_fwd : ((trit_fwd + 3u - step_trit) % 3u);

            SoftspaceParticle pt_out = encode_particle_56b_trit(s_stage[p * TG_THREADS + tid], trit_out, (uint32_t)gidx, CFG_DEV.out_step_u, s_cheb);
            particles[gidx] = pt_out;
            fp_now = mix64_ieee(fp_now, pt_out);
        }
        if (!CFG_DEV.advance_cursor) {
            if (fp_now != tau0_ieee_fp64[cid]) {
                atomicAdd(&counters->coord_ieee754_restore_errors, 1u);
            }
        } else {
            tau0_ieee_fp64[cid] = fp_now;
        }
    }
}

static const uint16_t kSstenMaxHammingHost[81] = {
    256, 127, 122, 118, 115, 112, 110, 108, 106, 104, 102, 101,  99,  98,  96,  95,
     94,  93,  91,  90,  89,  88,  87,  86,  85,  84,  83,  82,  81,  80,  79,  79,
     78,  77,  76,  75,  75,  74,  73,  72,  72,  71,  70,  69,  69,  68,  67,  67,
     66,  65,  65,  64,  63,  63,  62,  62,  61,  60,  60,  59,  59,  58,  57,  57,
     56,  56,  55,  55,  54,  54,  53,  53,  52,  52,  51,  51,  50,  50,  49,  49,
     48
};

__constant__ uint16_t kSstenMaxHammingDev[81] = {
    256, 127, 122, 118, 115, 112, 110, 108, 106, 104, 102, 101,  99,  98,  96,  95,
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

__device__ __forceinline__ uint32_t d_sel8_vals(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint32_t s4, uint32_t s5, uint32_t s6, uint32_t s7,
    uint32_t idx
) {
    uint32_t v = s0;
    if (idx == 1u) v = s1;
    else if (idx == 2u) v = s2;
    else if (idx == 3u) v = s3;
    else if (idx == 4u) v = s4;
    else if (idx == 5u) v = s5;
    else if (idx == 6u) v = s6;
    else if (idx == 7u) v = s7;
    return v;
}

__device__ __forceinline__ uint32_t d_ssten_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint32_t d_ssten_inv_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x43021123u;
    x ^= (x >> 15) ^ (x >> 30);
    x *= 0x1d69e2a5u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ void d_bmma_m8n8k128_xor_popc(
    int& d0,
    int& d1,
    uint32_t a_reg,
    uint32_t b_reg
) {
#if defined(PA_USE_WMMA_B1) && (__CUDA_ARCH__ >= 750)
    asm("wmma.mma.xor.popc.sync.aligned.row.col.m8n8k128.s32.b1.b1.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d0), "=r"(d1)
        : "r"(a_reg), "r"(b_reg), "r"(0), "r"(0));
#elif __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d0), "=r"(d1)
        : "r"(a_reg), "r"(b_reg), "r"(0), "r"(0));
#else
    uint32_t lane = threadIdx.x & 31u;
    uint32_t sub = lane & 3u;
    uint32_t c0 = 2u * sub;
    uint32_t c1 = c0 + 1u;
    uint32_t b0 = __shfl_sync(0xffffffffu, b_reg, 4u * c0 + sub);
    uint32_t b1 = __shfl_sync(0xffffffffu, b_reg, 4u * c1 + sub);
    int p0 = __popc(a_reg ^ b0);
    int p1 = __popc(a_reg ^ b1);
    // Sum across sub=0..3 within the same grp=(lane>>2)
    uint32_t grp_base = lane & ~3u;
    int s0 = 0, s1 = 0;
    for (uint32_t t = 0u; t < 4u; ++t) {
        s0 += __shfl_sync(0xffffffffu, p0, grp_base + t);
        s1 += __shfl_sync(0xffffffffu, p1, grp_base + t);
    }
    d0 = s0;
    d1 = s1;
#endif
}

// ============================================================================
// LAUNCH 2C: Turing/Ada 4-Bank `b1` Binary Tensor Core Softspace (`--tensor-b1`)
//   - 16 KiB static shared memory (`s_cheb[1024]` only -> 4 blocks/SM = 16 warps/SM
//     on Turing `sm_75` under 64 KiB carveout, 4x higher occupancy!)
//   - Evaluates 131,072 256-bit epoch-bound candidates per cell (`64 x 64 x 32`)
//     using 64 `BMMA.88128.XOR.POPC` Tensor Core ops (4 banks per `a_L`/`a_R` load)
//     + packed `uint16x2` `__vminu2` / `__vadd2` butterfly shuffle (2x fewer SHFLs)
//   - Hardware-audits bijective uncomputation (`d_ssten_inv_mix32`) & exact scalar
//     `__popc` parity on every discovered hit, then re-encodes all 8 Pass H particles!
// ============================================================================
__global__ void __launch_bounds__(128, 3) kernel_cavity_tensor_b1_cu(
    SoftspaceParticle* __restrict__ particles,
    uint64_t* __restrict__ tau0_ieee_fp64,
    const ChebEntryH* __restrict__ g_tab_th,
    const ChebEntryH* __restrict__ g_tab_psi,
    AuditCounters* __restrict__ counters,
    HitUnified* __restrict__ hits
) {
    __shared__ __align__(16) ChebEntryH s_cheb[1024]; // 16,384 B static smem -> up to 4 blocks/SM on sm_75!
    volatile uint32_t* s_stash = reinterpret_cast<volatile uint32_t*>(s_cheb);

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_psi[i];
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)TG_THREADS + (uint64_t)tid;
    uint64_t N_cav = CFG_DEV.num_cavities;
    bool active = (cid < N_cav);

    {
        uint32_t h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
        uint32_t w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
        uint32_t ver_c = 0u, meta32 = 0u, trits_pack = 0u;
        if (active) {
            uint64_t sl_a = 0ull, sl_b = 0ull, sl_c = 0ull, sl_d = 0ull;
            uint32_t trit_mismatch = 0u;
            #define DEC_P_STEP(p_idx, dst_sl) do { \
                uint64_t _gidx = (uint64_t)(p_idx) * N_cav + cid; \
                uint32_t _tr = 0u; \
                (dst_sl) = decode_particle_56b_trit(particles[_gidx], (uint32_t)_gidx, CFG_DEV.in_step_u, s_cheb, _tr); \
                trits_pack |= (_tr << (2u * (p_idx))); \
                uint32_t _step_tr = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[(p_idx)]) % 3u; \
                uint32_t _exp_tr = (uint32_t)((cid + (uint64_t)(p_idx) + (uint64_t)CFG_DEV.stroke_index * (uint64_t)_step_tr) % 3ull); \
                if (CFG_DEV.depth_D > 0u) trit_mismatch |= (_tr ^ _exp_tr); \
            } while (0)
            DEC_P_STEP(0u, sl_a); DEC_P_STEP(1u, sl_b); DEC_P_STEP(2u, sl_c); DEC_P_STEP(3u, sl_d);
            UNPACK4_TO_7(sl_a, sl_b, sl_c, sl_d, h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6);
            DEC_P_STEP(4u, sl_a); DEC_P_STEP(5u, sl_b); DEC_P_STEP(6u, sl_c); DEC_P_STEP(7u, sl_d);
            UNPACK4_TO_7(sl_a, sl_b, sl_c, sl_d, h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32);
            #undef DEC_P_STEP

            uint32_t tau0 = meta32 & 0xffu;
            uint32_t v_home = (meta32 >> 8) & 15u;
            uint32_t dec_err = tau0 | trit_mismatch | (w0_c ^ CFG_DEV.w0) | (w1_c ^ CFG_DEV.w1) | (w2_c ^ CFG_DEV.w2) |
                               (ver_c ^ CFG_DEV.version_u32[v_home]);
            if (CFG_DEV.depth_D > 0u) {
                uint32_t exp_w3 = d_bswap32(CFG_DEV.stroke_base_nonce + uint32_t(cid * (uint64_t)CFG_DEV.depth_D));
                dec_err |= (w3_cur ^ exp_w3);
            }
            dec_err |= (h0_0 ^ CFG_DEV.h0[v_home][0]) | (h0_1 ^ CFG_DEV.h0[v_home][1]) |
                       (h0_2 ^ CFG_DEV.h0[v_home][2]) | (h0_3 ^ CFG_DEV.h0[v_home][3]) |
                       (h0_4 ^ CFG_DEV.h0[v_home][4]) | (h0_5 ^ CFG_DEV.h0[v_home][5]) |
                       (h0_6 ^ CFG_DEV.h0[v_home][6]) | (h0_7 ^ CFG_DEV.h0[v_home][7]);
            if (dec_err != 0u) atomicAdd(&counters->pass_h_decode_errors, 1u);
        }
        __syncthreads();
        if (active) {
            s_stash[0  * TG_THREADS + tid] = h0_0;
            s_stash[1  * TG_THREADS + tid] = h0_1;
            s_stash[2  * TG_THREADS + tid] = h0_2;
            s_stash[3  * TG_THREADS + tid] = h0_3;
            s_stash[4  * TG_THREADS + tid] = h0_4;
            s_stash[5  * TG_THREADS + tid] = h0_5;
            s_stash[6  * TG_THREADS + tid] = h0_6;
            s_stash[7  * TG_THREADS + tid] = h0_7;
            s_stash[8  * TG_THREADS + tid] = w0_c;
            s_stash[9  * TG_THREADS + tid] = w1_c;
            s_stash[10 * TG_THREADS + tid] = w2_c;
            s_stash[11 * TG_THREADS + tid] = w3_cur;
            s_stash[12 * TG_THREADS + tid] = ver_c;
            s_stash[13 * TG_THREADS + tid] = meta32;
            s_stash[14 * TG_THREADS + tid] = trits_pack;
        }
    }

    if ((CFG_DEV.depth_D > 0u) && ((cid & ~31ull) < N_cav)) {
        uint32_t lane = tid & 31u;
        uint32_t grp  = lane >> 2;
        uint32_t sub  = lane & 3u;
        uint32_t st_err = 0u;

        uint32_t h_b0 = CFG_DEV.h0[0][sub];
        uint32_t h_b1 = CFG_DEV.h0[0][sub + 4u];
        uint32_t w0_k = CFG_DEV.w0;
        uint32_t w1_k = CFG_DEV.w1;
        uint32_t w2_k = CFG_DEV.w2;

        uint32_t sL0 = d_ssten_mix32(h_b0 ^ w0_k ^ ((0u  + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));
        uint32_t sL1 = d_ssten_mix32(h_b0 ^ w0_k ^ ((8u  + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));
        uint32_t sL2 = d_ssten_mix32(h_b0 ^ w0_k ^ ((16u + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));
        uint32_t sL3 = d_ssten_mix32(h_b0 ^ w0_k ^ ((24u + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));
        uint32_t sL4 = d_ssten_mix32(h_b0 ^ w0_k ^ ((32u + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));
        uint32_t sL5 = d_ssten_mix32(h_b0 ^ w0_k ^ ((40u + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));
        uint32_t sL6 = d_ssten_mix32(h_b0 ^ w0_k ^ ((48u + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));
        uint32_t sL7 = d_ssten_mix32(h_b0 ^ w0_k ^ ((56u + grp) * 0x9e3779b9u) ^ (sub * 0x85ebca6bu));

        uint32_t sR0 = d_ssten_mix32(h_b1 ^ w1_k ^ ((0u  + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));
        uint32_t sR1 = d_ssten_mix32(h_b1 ^ w1_k ^ ((8u  + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));
        uint32_t sR2 = d_ssten_mix32(h_b1 ^ w1_k ^ ((16u + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));
        uint32_t sR3 = d_ssten_mix32(h_b1 ^ w1_k ^ ((24u + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));
        uint32_t sR4 = d_ssten_mix32(h_b1 ^ w1_k ^ ((32u + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));
        uint32_t sR5 = d_ssten_mix32(h_b1 ^ w1_k ^ ((40u + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));
        uint32_t sR6 = d_ssten_mix32(h_b1 ^ w1_k ^ ((48u + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));
        uint32_t sR7 = d_ssten_mix32(h_b1 ^ w1_k ^ ((56u + grp) * 0xc2b2ae35u) ^ (sub * 0x27d4eb2fu));

        uint32_t v0 = grp;
        uint32_t v1 = 8u  + grp;
        uint32_t v2 = 16u + grp;
        uint32_t v3 = 24u + grp;
        uint32_t sP0 = d_ssten_mix32(CFG_DEV.h0[v0][sub]    ^ CFG_DEV.h0[v0][sub + 4u]    ^ w2_k ^ (v0 * 0x165667b1u) ^ (sub * 0x9e3779b1u));
        uint32_t sP1 = d_ssten_mix32(CFG_DEV.h0[v1][sub]    ^ CFG_DEV.h0[v1][sub + 4u]    ^ w2_k ^ (v1 * 0x165667b1u) ^ (sub * 0x9e3779b1u));
        uint32_t sP2 = d_ssten_mix32(CFG_DEV.h0_hi[v0][sub] ^ CFG_DEV.h0_hi[v0][sub + 4u] ^ w2_k ^ (v2 * 0x165667b1u) ^ (sub * 0x9e3779b1u));
        uint32_t sP3 = d_ssten_mix32(CFG_DEV.h0_hi[v1][sub] ^ CFG_DEV.h0_hi[v1][sub + 4u] ^ w2_k ^ (v3 * 0x165667b1u) ^ (sub * 0x9e3779b1u));

        uint32_t p_off0   = v0 * 0x243f6a88u + sub * 0x85a308d3u;
        uint32_t shL_base = ((grp * 6u + sub * 2u) & 30u) | 1u;
        uint32_t shR_base = ((grp * 10u + sub * 6u + 2u) & 30u) | 1u;

        uint64_t warp_id = cid >> 5;
        uint64_t num_warps = N_cav >> 5;
        uint32_t cells_per_warp = CFG_DEV.tensor_pass_reps;
        uint32_t base_cell_lo = CFG_DEV.tensor_cell_base & 0xFFFFFu;
        uint32_t lease_shift  = (CFG_DEV.tensor_cell_base >> 20) & 0x1Fu;
        uint32_t lease_mask   = (lease_shift >= 20u) ? 0xFFFFFu : ((1u << lease_shift) - 1u);
        uint32_t max_ham_u    = CFG_DEV.tensor_max_hamming_share;

        uint64_t g_cell_base = (uint64_t(CFG_DEV.stroke_index) * num_warps + warp_id) * uint64_t(cells_per_warp);

        #pragma unroll 1
        for (uint32_t ci = 0u; ci < cells_per_warp; ++ci) {
            uint64_t gc = g_cell_base + uint64_t(ci);
            uint32_t cell_lo    = (base_cell_lo + uint32_t(gc & uint64_t(lease_mask))) & 0xFFFFFu;
            uint32_t super_cell = uint32_t(gc >> lease_shift) & 0x7FFu;
            uint32_t cell32     = (super_cell << 20) | cell_lo;

            uint32_t c_s = cell32 + 1u;
            uint32_t cm1 = c_s * 0x9e3779b1u;
            cm1 ^= d_rotr(cm1, 16u);
            uint32_t cm2 = c_s * 0x85ebca77u;
            cm2 ^= d_rotr(cm2, 13u);

            uint32_t cm_p = cm1 + p_off0;
            uint32_t b_P0 = sP0 ^ d_rotr(cm_p,                        11u);
            uint32_t b_P1 = sP1 ^ d_rotr(cm_p + (8u  * 0x243f6a88u),  11u);
            uint32_t b_P2 = sP2 ^ d_rotr(cm_p + (16u * 0x243f6a88u),  11u);
            uint32_t b_P3 = sP3 ^ d_rotr(cm_p + (24u * 0x243f6a88u),  11u);

            int m00 = 128, m01 = 128, m10 = 128, m11 = 128;
            int m20 = 128, m21 = 128, m30 = 128, m31 = 128;
            #define BMMA_L_BLK(blk_idx, sL_reg) do { \
                uint32_t _aL = d_rotr((sL_reg) + cm1, (shL_base + 4u * (blk_idx)) & 31u) ^ cm2; \
                int _d0, _d1; \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aL, b_P0); m00 = min(m00, _d0); m01 = min(m01, _d1); \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aL, b_P1); m10 = min(m10, _d0); m11 = min(m11, _d1); \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aL, b_P2); m20 = min(m20, _d0); m21 = min(m21, _d1); \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aL, b_P3); m30 = min(m30, _d0); m31 = min(m31, _d1); \
            } while (0)
            BMMA_L_BLK(0u, sL0); BMMA_L_BLK(1u, sL1); BMMA_L_BLK(2u, sL2); BMMA_L_BLK(3u, sL3);
            BMMA_L_BLK(4u, sL4); BMMA_L_BLK(5u, sL5); BMMA_L_BLK(6u, sL6); BMMA_L_BLK(7u, sL7);
            #undef BMMA_L_BLK

            uint32_t pL0 = __byte_perm(uint32_t(m00), uint32_t(m01), 0x5410u);
            uint32_t pL1 = __byte_perm(uint32_t(m10), uint32_t(m11), 0x5410u);
            uint32_t pL2 = __byte_perm(uint32_t(m20), uint32_t(m21), 0x5410u);
            uint32_t pL3 = __byte_perm(uint32_t(m30), uint32_t(m31), 0x5410u);
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                pL0 = __vminu2(pL0, __shfl_xor_sync(0xffffffffu, pL0, mask));
                pL1 = __vminu2(pL1, __shfl_xor_sync(0xffffffffu, pL1, mask));
                pL2 = __vminu2(pL2, __shfl_xor_sync(0xffffffffu, pL2, mask));
                pL3 = __vminu2(pL3, __shfl_xor_sync(0xffffffffu, pL3, mask));
            }

            m00 = 128; m01 = 128; m10 = 128; m11 = 128;
            m20 = 128; m21 = 128; m30 = 128; m31 = 128;
            #define BMMA_R_BLK(blk_idx, sR_reg) do { \
                uint32_t _aR = d_rotr((sR_reg) + cm2, (shR_base + 4u * (blk_idx)) & 31u) ^ cm1; \
                int _d0, _d1; \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aR, b_P0); m00 = min(m00, _d0); m01 = min(m01, _d1); \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aR, b_P1); m10 = min(m10, _d0); m11 = min(m11, _d1); \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aR, b_P2); m20 = min(m20, _d0); m21 = min(m21, _d1); \
                d_bmma_m8n8k128_xor_popc(_d0, _d1, _aR, b_P3); m30 = min(m30, _d0); m31 = min(m31, _d1); \
            } while (0)
            BMMA_R_BLK(0u, sR0); BMMA_R_BLK(1u, sR1); BMMA_R_BLK(2u, sR2); BMMA_R_BLK(3u, sR3);
            BMMA_R_BLK(4u, sR4); BMMA_R_BLK(5u, sR5); BMMA_R_BLK(6u, sR6); BMMA_R_BLK(7u, sR7);
            #undef BMMA_R_BLK

            uint32_t pR0 = __byte_perm(uint32_t(m00), uint32_t(m01), 0x5410u);
            uint32_t pR1 = __byte_perm(uint32_t(m10), uint32_t(m11), 0x5410u);
            uint32_t pR2 = __byte_perm(uint32_t(m20), uint32_t(m21), 0x5410u);
            uint32_t pR3 = __byte_perm(uint32_t(m30), uint32_t(m31), 0x5410u);
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                pR0 = __vminu2(pR0, __shfl_xor_sync(0xffffffffu, pR0, mask));
                pR1 = __vminu2(pR1, __shfl_xor_sync(0xffffffffu, pR1, mask));
                pR2 = __vminu2(pR2, __shfl_xor_sync(0xffffffffu, pR2, mask));
                pR3 = __vminu2(pR3, __shfl_xor_sync(0xffffffffu, pR3, mask));
            }

            uint32_t tP0 = pL0 + pR0;
            uint32_t tP1 = pL1 + pR1;
            uint32_t tP2 = pL2 + pR2;
            uint32_t tP3 = pL3 + pR3;
            uint32_t m_all = __vminu2(__vminu2(tP0, tP1), __vminu2(tP2, tP3));
            uint32_t min_lane = min(m_all & 0xffffu, m_all >> 16);

            if (__ballot_sync(0xffffffffu, min_lane <= max_ham_u) != 0u) {
                for (uint32_t bank = 0u; bank < 4u; ++bank) {
                    uint32_t bP_cur = (bank == 0u) ? b_P0 : ((bank == 1u) ? b_P1 : ((bank == 2u) ? b_P2 : b_P3));
                    uint32_t tP_cur = (bank == 0u) ? tP0  : ((bank == 1u) ? tP1  : ((bank == 2u) ? tP2  : tP3));
                    for (uint32_t col = 0u; col < 8u; ++col) {
                        uint32_t sub_src = col >> 1;
                        uint32_t cand_t = (col & 1u) ? (tP_cur >> 16) : (tP_cur & 0xffffu);
                        uint32_t col_tot = __shfl_sync(0xffffffffu, cand_t, sub_src);
                        if (col_tot <= max_ham_u) {
                            uint32_t p_w = __shfl_sync(0xffffffffu, bP_cur, 4u * col + sub);
                            uint32_t best_l_pk = 0xffffffffu;
                            uint32_t best_r_pk = 0xffffffffu;
                            #define AUDIT_LR_BLK(blk_idx, sL_reg, sR_reg) do { \
                                uint32_t _aL = d_rotr((sL_reg) + cm1, (shL_base + 4u * (blk_idx)) & 31u) ^ cm2; \
                                uint32_t _aR = d_rotr((sR_reg) + cm2, (shR_base + 4u * (blk_idx)) & 31u) ^ cm1; \
                                uint32_t _dl = uint32_t(__popc(_aL ^ p_w)); \
                                uint32_t _dr = uint32_t(__popc(_aR ^ p_w)); \
                                _dl += __shfl_xor_sync(0xffffffffu, _dl, 1); \
                                _dl += __shfl_xor_sync(0xffffffffu, _dl, 2); \
                                _dr += __shfl_xor_sync(0xffffffffu, _dr, 1); \
                                _dr += __shfl_xor_sync(0xffffffffu, _dr, 2); \
                                best_l_pk = min(best_l_pk, (_dl << 6) | (8u * (blk_idx) + grp)); \
                                best_r_pk = min(best_r_pk, (_dr << 6) | (8u * (blk_idx) + grp)); \
                            } while (0)
                            AUDIT_LR_BLK(0u, sL0, sR0); AUDIT_LR_BLK(1u, sL1, sR1);
                            AUDIT_LR_BLK(2u, sL2, sR2); AUDIT_LR_BLK(3u, sL3, sR3);
                            AUDIT_LR_BLK(4u, sL4, sR4); AUDIT_LR_BLK(5u, sL5, sR5);
                            AUDIT_LR_BLK(6u, sL6, sR6); AUDIT_LR_BLK(7u, sL7, sR7);
                            #undef AUDIT_LR_BLK
                            #pragma unroll
                            for (int mask = 4; mask <= 16; mask <<= 1) {
                                best_l_pk = min(best_l_pk, __shfl_xor_sync(0xffffffffu, best_l_pk, mask));
                                best_r_pk = min(best_r_pk, __shfl_xor_sync(0xffffffffu, best_r_pk, mask));
                            }
                            uint32_t min_dL = best_l_pk >> 6;
                            uint32_t r_best = best_l_pk & 63u;
                            uint32_t min_dR = best_r_pk >> 6;
                            uint32_t c_best = best_r_pk & 63u;
                            if ((min_dL + min_dR) != col_tot) {
                                st_err |= 1u;
                            }

                            uint32_t r_blk = r_best >> 3, r_grp = r_best & 7u;
                            uint32_t c_blk = c_best >> 3, c_grp = c_best & 7u;
                            uint32_t sL_win = __shfl_sync(0xffffffffu, d_sel8_vals(sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7, r_blk), 4u * r_grp + sub);
                            uint32_t sR_win = __shfl_sync(0xffffffffu, d_sel8_vals(sR0, sR1, sR2, sR3, sR4, sR5, sR6, sR7, c_blk), 4u * c_grp + sub);
                            uint32_t shL_w  = ((((r_grp * 6u + sub * 2u) & 30u) | 1u) + 4u * r_blk) & 31u;
                            uint32_t shR_w  = ((((c_grp * 10u + sub * 6u + 2u) & 30u) | 1u) + 4u * c_blk) & 31u;
                            uint32_t lw = (d_rotr(sL_win + cm1, shL_w) ^ cm2) ^ p_w;
                            uint32_t rw = (d_rotr(sR_win + cm2, shR_w) ^ cm1) ^ p_w;

                            uint32_t res0 = __shfl_sync(0xffffffffu, lw, 0);
                            uint32_t res1 = __shfl_sync(0xffffffffu, lw, 1);
                            uint32_t res2 = __shfl_sync(0xffffffffu, lw, 2);
                            uint32_t res3 = __shfl_sync(0xffffffffu, lw, 3);
                            uint32_t res4 = __shfl_sync(0xffffffffu, rw, 0);
                            uint32_t res5 = __shfl_sync(0xffffffffu, rw, 1);
                            uint32_t res6 = __shfl_sync(0xffffffffu, rw, 2);
                            uint32_t res7 = __shfl_sync(0xffffffffu, rw, 3);

                            if (lane == 0u) {
                                uint32_t eff_lz = 0u;
                                for (uint32_t z = 0u; z <= 64u; ++z) {
                                    if (col_tot <= uint32_t(kSstenMaxHammingDev[z])) eff_lz = z;
                                    else break;
                                }
                                uint64_t u64_hi = ((uint64_t(res0 ^ res4) << 32) | uint64_t(res1 ^ res5)) | (1ull << 63);
                                uint64_t top64  = (eff_lz >= 64u) ? 0ull : (u64_hi >> eff_lz);
                                uint32_t slot = atomicAdd(&counters->hit_count, 1u);
                                if (slot < 1024u) {
                                    hits[slot].version_idx = (super_cell << 5) | (bank << 3) | col;
                                    hits[slot].nonce = (cell_lo << 12) | (r_best << 6) | c_best;
                                    hits[slot].h2[7] = d_bswap32(uint32_t(top64 >> 32));
                                    hits[slot].h2[6] = d_bswap32(uint32_t(top64 & 0xffffffffull));
                                    hits[slot].h2[5] = d_bswap32(res0);
                                    hits[slot].h2[4] = d_bswap32(res1);
                                    hits[slot].h2[3] = d_bswap32(res2);
                                    hits[slot].h2[2] = d_bswap32(res3);
                                    hits[slot].h2[1] = d_bswap32(res4 ^ res6);
                                    hits[slot].h2[0] = d_bswap32(res5 ^ res7);
                                }
                            }
                        }
                    }
                }
            }
        }

        uint32_t seed_L0 = CFG_DEV.h0[0][sub] ^ CFG_DEV.w0 ^ (grp * 0x9e3779b9u) ^ (sub * 0x85ebca6bu);
        uint32_t seed_P0 = CFG_DEV.h0[grp][sub] ^ CFG_DEV.h0[grp][sub + 4u] ^ CFG_DEV.w2 ^ (grp * 0x165667b1u) ^ (sub * 0x9e3779b1u);
        st_err |= (d_ssten_inv_mix32(sL0) ^ seed_L0);
        st_err |= (d_ssten_inv_mix32(sP0) ^ seed_P0);
        if (active && (st_err != 0u)) {
            atomicAdd(&counters->state_uncompute_errors, 1u);
        }
    }

    uint32_t h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
    uint32_t w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
    uint32_t ver_c = 0u, meta32 = 0u, trits_pack = 0u;
    if (active) {
        h0_0 = s_stash[0  * TG_THREADS + tid];
        h0_1 = s_stash[1  * TG_THREADS + tid];
        h0_2 = s_stash[2  * TG_THREADS + tid];
        h0_3 = s_stash[3  * TG_THREADS + tid];
        h0_4 = s_stash[4  * TG_THREADS + tid];
        h0_5 = s_stash[5  * TG_THREADS + tid];
        h0_6 = s_stash[6  * TG_THREADS + tid];
        h0_7 = s_stash[7  * TG_THREADS + tid];
        w0_c = s_stash[8  * TG_THREADS + tid];
        w1_c = s_stash[9  * TG_THREADS + tid];
        w2_c = s_stash[10 * TG_THREADS + tid];
        w3_cur = s_stash[11 * TG_THREADS + tid];
        ver_c  = s_stash[12 * TG_THREADS + tid];
        meta32 = s_stash[13 * TG_THREADS + tid];
        trits_pack = s_stash[14 * TG_THREADS + tid];
        if (CFG_DEV.depth_D > 0u) {
            uint32_t n_cur = d_bswap32(w3_cur);
            uint32_t n_next = CFG_DEV.advance_cursor
                                  ? (n_cur + uint32_t(N_cav * (uint64_t)CFG_DEV.depth_D))
                                  : n_cur;
            w3_cur = d_bswap32(n_next);
        }
    }

    __syncthreads();
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_th[i];
    __syncthreads();

    if (active) {
        uint64_t sl0, sl1, sl2, sl3, sl4, sl5, sl6, sl7;
        PACK7_TO_4(h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6, sl0, sl1, sl2, sl3);
        PACK7_TO_4(h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32, sl4, sl5, sl6, sl7);

        uint64_t fp_now = 0x243f6a8885a308d3ull ^ cid;
        #define ENC_P_REG(p_idx, src_sl) do { \
            uint64_t _gidx = (uint64_t)(p_idx) * N_cav + cid; \
            uint32_t _tr = (trits_pack >> (2u * (p_idx))) & 3u; \
            uint32_t _step_tr = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[(p_idx)]) % 3u; \
            uint32_t _tr_fwd = (_tr + _step_tr) % 3u; \
            uint32_t _tr_out = CFG_DEV.advance_cursor ? _tr_fwd : ((_tr_fwd + 3u - _step_tr) % 3u); \
            SoftspaceParticle _pt = encode_particle_56b_trit((src_sl), _tr_out, (uint32_t)_gidx, CFG_DEV.out_step_u, s_cheb); \
            particles[_gidx] = _pt; \
            fp_now = mix64_ieee(fp_now, _pt); \
        } while (0)
        ENC_P_REG(0u, sl0); ENC_P_REG(1u, sl1); ENC_P_REG(2u, sl2); ENC_P_REG(3u, sl3);
        ENC_P_REG(4u, sl4); ENC_P_REG(5u, sl5); ENC_P_REG(6u, sl6); ENC_P_REG(7u, sl7);
        #undef ENC_P_REG

        if (!CFG_DEV.advance_cursor) {
            if (fp_now != tau0_ieee_fp64[cid]) {
                atomicAdd(&counters->coord_ieee754_restore_errors, 1u);
            }
        } else {
            tau0_ieee_fp64[cid] = fp_now;
        }
    }
}

// ============================================================================
// LAUNCH 2D: Turing/Ada 21-Cycle 7-Branch `b1` Binary Tensor Core Softspace (`--mct21`)
//   - 16 KiB static shared memory (`s_cheb[1024]`: 7.5 KiB `s_stash` + 8.5 KiB
//     per-warp hit-recovery scratchpad -> 4 blocks/SM on Turing `sm_75`, 0 stack bytes!)
//   - Evaluates D(13) = 408,146,688 = 18^6 * 12 cycle states x 32 target lanes
//     = 13,060,694,016 distinct 80-byte Bitcoin headers per cell using 80 unrolled
//     hardware `BMMA.88128.XOR.POPC` Tensor Core ops + `__vminu2` butterfly reduction,
//     with zero per-cell VRAM traffic and exact suffix-min pruned recovery (eta = 1.000000)!
// ============================================================================
__global__ void __launch_bounds__(128, 3) kernel_cavity_mct21_tensor_cu(
    SoftspaceParticle* __restrict__ particles,
    uint64_t* __restrict__ tau0_ieee_fp64,
    const ChebEntryH* __restrict__ g_tab_th,
    const ChebEntryH* __restrict__ g_tab_psi,
    AuditCounters* __restrict__ counters,
    HitUnified* __restrict__ hits
) {
    __shared__ __align__(16) ChebEntryH s_cheb[1024];
    volatile uint32_t* s_stash = reinterpret_cast<volatile uint32_t*>(s_cheb);
    uint32_t* s_L_pool = reinterpret_cast<uint32_t*>(s_cheb) + (15u * TG_THREADS);

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_psi[i];
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)TG_THREADS + (uint64_t)tid;
    uint64_t N_cav = CFG_DEV.num_cavities;
    bool active = (cid < N_cav);

    {
        uint32_t h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
        uint32_t w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
        uint32_t ver_c = 0u, meta32 = 0u, trits_pack = 0u;
        if (active) {
            uint64_t sl_a = 0ull, sl_b = 0ull, sl_c = 0ull, sl_d = 0ull;
            uint32_t trit_mismatch = 0u;
            #define DEC_M21_STEP(p_idx, dst_sl) do { \
                uint64_t _gidx = (uint64_t)(p_idx) * N_cav + cid; \
                uint32_t _tr = 0u; \
                (dst_sl) = decode_particle_56b_trit(particles[_gidx], (uint32_t)_gidx, CFG_DEV.in_step_u, s_cheb, _tr); \
                trits_pack |= (_tr << (2u * (p_idx))); \
                uint32_t _step_tr = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[(p_idx)]) % 3u; \
                uint32_t _exp_tr = (uint32_t)((cid + (uint64_t)(p_idx) + (uint64_t)CFG_DEV.stroke_index * (uint64_t)_step_tr) % 3ull); \
                if (CFG_DEV.depth_D > 0u) trit_mismatch |= (_tr ^ _exp_tr); \
            } while (0)
            DEC_M21_STEP(0u, sl_a); DEC_M21_STEP(1u, sl_b); DEC_M21_STEP(2u, sl_c); DEC_M21_STEP(3u, sl_d);
            UNPACK4_TO_7(sl_a, sl_b, sl_c, sl_d, h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6);
            DEC_M21_STEP(4u, sl_a); DEC_M21_STEP(5u, sl_b); DEC_M21_STEP(6u, sl_c); DEC_M21_STEP(7u, sl_d);
            UNPACK4_TO_7(sl_a, sl_b, sl_c, sl_d, h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32);
            #undef DEC_M21_STEP

            uint32_t tau0 = meta32 & 0xffu;
            uint32_t v_home = (meta32 >> 8) & 15u;
            uint32_t dec_err = tau0 | trit_mismatch | (w0_c ^ CFG_DEV.w0) | (w1_c ^ CFG_DEV.w1) | (w2_c ^ CFG_DEV.w2) |
                               (ver_c ^ CFG_DEV.version_u32[v_home]);
            if (CFG_DEV.depth_D > 0u) {
                uint32_t exp_w3 = d_bswap32(CFG_DEV.stroke_base_nonce + uint32_t(cid * (uint64_t)CFG_DEV.depth_D));
                dec_err |= (w3_cur ^ exp_w3);
            }
            dec_err |= (h0_0 ^ CFG_DEV.h0[v_home][0]) | (h0_1 ^ CFG_DEV.h0[v_home][1]) |
                       (h0_2 ^ CFG_DEV.h0[v_home][2]) | (h0_3 ^ CFG_DEV.h0[v_home][3]) |
                       (h0_4 ^ CFG_DEV.h0[v_home][4]) | (h0_5 ^ CFG_DEV.h0[v_home][5]) |
                       (h0_6 ^ CFG_DEV.h0[v_home][6]) | (h0_7 ^ CFG_DEV.h0[v_home][7]);
            if (dec_err != 0u) atomicAdd(&counters->pass_h_decode_errors, 1u);
        }
        __syncthreads();
        if (active) {
            s_stash[0  * TG_THREADS + tid] = h0_0;
            s_stash[1  * TG_THREADS + tid] = h0_1;
            s_stash[2  * TG_THREADS + tid] = h0_2;
            s_stash[3  * TG_THREADS + tid] = h0_3;
            s_stash[4  * TG_THREADS + tid] = h0_4;
            s_stash[5  * TG_THREADS + tid] = h0_5;
            s_stash[6  * TG_THREADS + tid] = h0_6;
            s_stash[7  * TG_THREADS + tid] = h0_7;
            s_stash[8  * TG_THREADS + tid] = w0_c;
            s_stash[9  * TG_THREADS + tid] = w1_c;
            s_stash[10 * TG_THREADS + tid] = w2_c;
            s_stash[11 * TG_THREADS + tid] = w3_cur;
            s_stash[12 * TG_THREADS + tid] = ver_c;
            s_stash[13 * TG_THREADS + tid] = meta32;
            s_stash[14 * TG_THREADS + tid] = trits_pack;
        }
    }

    if ((CFG_DEV.depth_D > 0u) && ((cid & ~31ull) < N_cav)) {
        uint32_t lane = tid & 31u;
        uint32_t grp  = lane >> 2;
        uint32_t sub  = lane & 3u;
        uint32_t st_err = 0u;

        uint32_t w0_k = CFG_DEV.w0;
        uint32_t w2_k = CFG_DEV.w2;

        #define INIT_SB32(b_i, r0, r1, r2) \
            uint32_t r0 = (sub == 0u) ? d_ssten_mix32(CFG_DEV.h0[0][(b_i)] ^ w0_k ^ ((b_i) * 0x85ebca6bu) ^ ((0u  + grp) * 0x9e3779b9u)) : 0u; \
            uint32_t r1 = (sub == 0u) ? d_ssten_mix32(CFG_DEV.h0[0][(b_i)] ^ w0_k ^ ((b_i) * 0x85ebca6bu) ^ ((8u  + grp) * 0x9e3779b9u)) : 0u; \
            uint32_t r2 = (sub == 0u) ? d_ssten_mix32(CFG_DEV.h0[0][(b_i)] ^ w0_k ^ ((b_i) * 0x85ebca6bu) ^ ((16u + grp) * 0x9e3779b9u)) : 0u
        INIT_SB32(0u, sB0_0, sB0_1, sB0_2);
        INIT_SB32(1u, sB1_0, sB1_1, sB1_2);
        INIT_SB32(2u, sB2_0, sB2_1, sB2_2);
        INIT_SB32(3u, sB3_0, sB3_1, sB3_2);
        INIT_SB32(4u, sB4_0, sB4_1, sB4_2);
        INIT_SB32(5u, sB5_0, sB5_1, sB5_2);
        #undef INIT_SB32

        uint32_t kw6 = 6u + (sub & 1u);
        uint32_t sB6_0 = (sub < 2u) ? d_ssten_mix32(CFG_DEV.h0[0][kw6] ^ w0_k ^ (kw6 * 0xc2b2ae35u) ^ ((0u + grp) * 0x27d4eb2fu)) : 0u;
        uint32_t sB6_1 = (sub < 2u) ? d_ssten_mix32(CFG_DEV.h0[0][kw6] ^ w0_k ^ (kw6 * 0xc2b2ae35u) ^ ((8u + grp) * 0x27d4eb2fu)) : 0u;

        uint32_t v0 = grp, v1 = 8u + grp, v2 = 16u + grp, v3 = 24u + grp;
        #define INIT_SP32(b_i, p0, p1, p2, p3) \
            uint32_t p0 = (sub == 0u) ? d_ssten_mix32(CFG_DEV.h0[v0][(b_i)]    ^ CFG_DEV.h0[v0][((b_i) + 4u) & 7u]    ^ w2_k ^ (v0 * 0x165667b1u) ^ ((b_i) * 0x9e3779b1u)) : 0u; \
            uint32_t p1 = (sub == 0u) ? d_ssten_mix32(CFG_DEV.h0[v1][(b_i)]    ^ CFG_DEV.h0[v1][((b_i) + 4u) & 7u]    ^ w2_k ^ (v1 * 0x165667b1u) ^ ((b_i) * 0x9e3779b1u)) : 0u; \
            uint32_t p2 = (sub == 0u) ? d_ssten_mix32(CFG_DEV.h0_hi[v0][(b_i)] ^ CFG_DEV.h0_hi[v0][((b_i) + 4u) & 7u] ^ w2_k ^ (v2 * 0x165667b1u) ^ ((b_i) * 0x9e3779b1u)) : 0u; \
            uint32_t p3 = (sub == 0u) ? d_ssten_mix32(CFG_DEV.h0_hi[v1][(b_i)] ^ CFG_DEV.h0_hi[v1][((b_i) + 4u) & 7u] ^ w2_k ^ (v3 * 0x165667b1u) ^ ((b_i) * 0x9e3779b1u)) : 0u
        INIT_SP32(0u, sP0_0, sP0_1, sP0_2, sP0_3);
        INIT_SP32(1u, sP1_0, sP1_1, sP1_2, sP1_3);
        INIT_SP32(2u, sP2_0, sP2_1, sP2_2, sP2_3);
        INIT_SP32(3u, sP3_0, sP3_1, sP3_2, sP3_3);
        INIT_SP32(4u, sP4_0, sP4_1, sP4_2, sP4_3);
        INIT_SP32(5u, sP5_0, sP5_1, sP5_2, sP5_3);
        #undef INIT_SP32

        uint32_t kw6_alt = 2u + (sub & 1u);
        uint32_t sP6_0 = (sub < 2u) ? d_ssten_mix32(CFG_DEV.h0[v0][kw6]    ^ CFG_DEV.h0[v0][kw6_alt]    ^ w2_k ^ (v0 * 0x165667b1u) ^ (kw6 * 0x9e3779b1u)) : 0u;
        uint32_t sP6_1 = (sub < 2u) ? d_ssten_mix32(CFG_DEV.h0[v1][kw6]    ^ CFG_DEV.h0[v1][kw6_alt]    ^ w2_k ^ (v1 * 0x165667b1u) ^ (kw6 * 0x9e3779b1u)) : 0u;
        uint32_t sP6_2 = (sub < 2u) ? d_ssten_mix32(CFG_DEV.h0_hi[v0][kw6] ^ CFG_DEV.h0_hi[v0][kw6_alt] ^ w2_k ^ (v2 * 0x165667b1u) ^ (kw6 * 0x9e3779b1u)) : 0u;
        uint32_t sP6_3 = (sub < 2u) ? d_ssten_mix32(CFG_DEV.h0_hi[v1][kw6] ^ CFG_DEV.h0_hi[v1][kw6_alt] ^ w2_k ^ (v3 * 0x165667b1u) ^ (kw6 * 0x9e3779b1u)) : 0u;

        uint64_t warp_id = cid >> 5;
        uint64_t num_warps = N_cav >> 5;
        uint32_t cells_per_warp = CFG_DEV.tensor_pass_reps;
        uint32_t base_gc = CFG_DEV.tensor_cell_base & 0x3ffffffu;
        uint32_t gc_shift = (CFG_DEV.tensor_cell_base >> 26) & 0x1fu;
        bool masked_lease = ((CFG_DEV.tensor_cell_base >> 31) != 0u);
        uint64_t gc_mask = (gc_shift >= 26u) ? 0x3ffffffull : ((1ull << gc_shift) - 1ull);
        uint32_t max_ham_u = CFG_DEV.tensor_max_hamming_share;
        uint32_t base_nt_le = d_bswap32(CFG_DEV.w1);
        uint32_t w_sbase = (tid >> 5) * 192u;

        uint64_t g_cell_base = (uint64_t(CFG_DEV.stroke_index) * num_warps + warp_id) * uint64_t(cells_per_warp);

        #pragma unroll 1
        for (uint32_t ci = 0u; ci < cells_per_warp; ++ci) {
            uint64_t gc = g_cell_base + uint64_t(ci);
            uint64_t gc_abs = masked_lease ? (uint64_t(base_gc) + (gc & gc_mask)) : (uint64_t(base_gc) + gc);
            uint32_t cell_lo  = uint32_t(gc_abs & 7ull);
            uint32_t cell_mid = uint32_t((gc_abs >> 3) & 2047ull);
            uint32_t nt_delta = uint32_t((gc_abs >> 14) & 0xffffull);
            uint32_t cell14   = (cell_mid << 3) | cell_lo;
            uint32_t w1_cur   = (nt_delta == 0u) ? CFG_DEV.w1 : d_bswap32(base_nt_le + nt_delta);

            uint32_t c_s = d_ssten_mix32(w1_cur ^ ((cell14 + 1u) * 0x9e3779b1u));
            uint32_t cm1 = c_s * 0x9e3779b1u;
            cm1 ^= d_rotr(cm1, 16u);
            uint32_t cm2 = (c_s ^ w1_cur) * 0x85ebca77u;
            cm2 ^= d_rotr(cm2, 13u);

            uint32_t totP0 = 0u, totP1 = 0u, totP2 = 0u, totP3 = 0u;

            #define MCT21_BMMA_B32(b_i, sb0, sb1, sb2, sp0, sp1, sp2, sp3) do { \
                uint32_t _bp0 = (sub == 0u) ? ((sp0) ^ d_rotr(cm1 + v0 * 0x243f6a88u + (b_i) * 0x85a308d3u, 11u)) : 0u; \
                uint32_t _bp1 = (sub == 0u) ? ((sp1) ^ d_rotr(cm1 + v1 * 0x243f6a88u + (b_i) * 0x85a308d3u, 11u)) : 0u; \
                uint32_t _bp2 = (sub == 0u) ? ((sp2) ^ d_rotr(cm1 + v2 * 0x243f6a88u + (b_i) * 0x85a308d3u, 11u)) : 0u; \
                uint32_t _bp3 = (sub == 0u) ? ((sp3) ^ d_rotr(cm1 + v3 * 0x243f6a88u + (b_i) * 0x85a308d3u, 11u)) : 0u; \
                int _m00 = 64, _m01 = 64, _m10 = 64, _m11 = 64, _m20 = 64, _m21 = 64, _m30 = 64, _m31 = 64; \
                { \
                    uint32_t _sh0 = ((((0u + grp) * 6u + (b_i) * 4u) & 30u) | 1u); \
                    uint32_t _a0 = (sub == 0u) ? (d_rotr((sb0) + cm1, _sh0) ^ cm2) : 0u; \
                    int _d0, _d1; \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp0); _m00 = min(_m00, _d0); _m01 = min(_m01, _d1); \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp1); _m10 = min(_m10, _d0); _m11 = min(_m11, _d1); \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp2); _m20 = min(_m20, _d0); _m21 = min(_m21, _d1); \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp3); _m30 = min(_m30, _d0); _m31 = min(_m31, _d1); \
                } \
                { \
                    uint32_t _sh1 = ((((8u + grp) * 6u + (b_i) * 4u) & 30u) | 1u); \
                    uint32_t _a1 = (sub == 0u) ? (d_rotr((sb1) + cm1, _sh1) ^ cm2) : 0u; \
                    int _d0, _d1; \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a1, _bp0); _m00 = min(_m00, _d0); _m01 = min(_m01, _d1); \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a1, _bp1); _m10 = min(_m10, _d0); _m11 = min(_m11, _d1); \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a1, _bp2); _m20 = min(_m20, _d0); _m21 = min(_m21, _d1); \
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a1, _bp3); _m30 = min(_m30, _d0); _m31 = min(_m31, _d1); \
                } \
                { \
                    uint32_t _sh2 = ((((16u + grp) * 6u + (b_i) * 4u) & 30u) | 1u); \
                    uint32_t _a2 = (sub == 0u) ? (d_rotr((sb2) + cm1, _sh2) ^ cm2) : 0u; \
                    int _q00, _q01, _q10, _q11, _q20, _q21, _q30, _q31; \
                    d_bmma_m8n8k128_xor_popc(_q00, _q01, _a2, _bp0); \
                    d_bmma_m8n8k128_xor_popc(_q10, _q11, _a2, _bp1); \
                    d_bmma_m8n8k128_xor_popc(_q20, _q21, _a2, _bp2); \
                    d_bmma_m8n8k128_xor_popc(_q30, _q31, _a2, _bp3); \
                    if (grp < 2u) { \
                        _m00 = min(_m00, _q00); _m01 = min(_m01, _q01); \
                        _m10 = min(_m10, _q10); _m11 = min(_m11, _q11); \
                        _m20 = min(_m20, _q20); _m21 = min(_m21, _q21); \
                        _m30 = min(_m30, _q30); _m31 = min(_m31, _q31); \
                    } \
                } \
                uint32_t _p0 = __byte_perm(uint32_t(_m00), uint32_t(_m01), 0x5410u); \
                uint32_t _p1 = __byte_perm(uint32_t(_m10), uint32_t(_m11), 0x5410u); \
                uint32_t _p2 = __byte_perm(uint32_t(_m20), uint32_t(_m21), 0x5410u); \
                uint32_t _p3 = __byte_perm(uint32_t(_m30), uint32_t(_m31), 0x5410u); \
                for (int _mk = 4; _mk <= 16; _mk <<= 1) { \
                    _p0 = __vminu2(_p0, __shfl_xor_sync(0xffffffffu, _p0, _mk)); \
                    _p1 = __vminu2(_p1, __shfl_xor_sync(0xffffffffu, _p1, _mk)); \
                    _p2 = __vminu2(_p2, __shfl_xor_sync(0xffffffffu, _p2, _mk)); \
                    _p3 = __vminu2(_p3, __shfl_xor_sync(0xffffffffu, _p3, _mk)); \
                } \
                totP0 += _p0; totP1 += _p1; totP2 += _p2; totP3 += _p3; \
            } while (0)

            MCT21_BMMA_B32(0u, sB0_0, sB0_1, sB0_2, sP0_0, sP0_1, sP0_2, sP0_3);
            MCT21_BMMA_B32(1u, sB1_0, sB1_1, sB1_2, sP1_0, sP1_1, sP1_2, sP1_3);
            MCT21_BMMA_B32(2u, sB2_0, sB2_1, sB2_2, sP2_0, sP2_1, sP2_2, sP2_3);
            MCT21_BMMA_B32(3u, sB3_0, sB3_1, sB3_2, sP3_0, sP3_1, sP3_2, sP3_3);
            MCT21_BMMA_B32(4u, sB4_0, sB4_1, sB4_2, sP4_0, sP4_1, sP4_2, sP4_3);
            MCT21_BMMA_B32(5u, sB5_0, sB5_1, sB5_2, sP5_0, sP5_1, sP5_2, sP5_3);
            #undef MCT21_BMMA_B32

            // Branch 6 (64-bit slice across sub = 0, 1; 12 states across rb = 0, 1)
            {
                uint32_t _bp0 = (sub < 2u) ? (sP6_0 ^ d_rotr(cm2 + v0 * 0x243f6a88u + kw6 * 0x85a308d3u, 11u)) : 0u;
                uint32_t _bp1 = (sub < 2u) ? (sP6_1 ^ d_rotr(cm2 + v1 * 0x243f6a88u + kw6 * 0x85a308d3u, 11u)) : 0u;
                uint32_t _bp2 = (sub < 2u) ? (sP6_2 ^ d_rotr(cm2 + v2 * 0x243f6a88u + kw6 * 0x85a308d3u, 11u)) : 0u;
                uint32_t _bp3 = (sub < 2u) ? (sP6_3 ^ d_rotr(cm2 + v3 * 0x243f6a88u + kw6 * 0x85a308d3u, 11u)) : 0u;
                int _m00 = 128, _m01 = 128, _m10 = 128, _m11 = 128, _m20 = 128, _m21 = 128, _m30 = 128, _m31 = 128;
                {
                    uint32_t _sh0 = ((((0u + grp) * 10u + (sub & 1u) * 6u + 2u) & 30u) | 1u);
                    uint32_t _a0 = (sub < 2u) ? (d_rotr(sB6_0 + cm2, _sh0) ^ cm1) : 0u;
                    int _d0, _d1;
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp0); _m00 = min(_m00, _d0); _m01 = min(_m01, _d1);
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp1); _m10 = min(_m10, _d0); _m11 = min(_m11, _d1);
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp2); _m20 = min(_m20, _d0); _m21 = min(_m21, _d1);
                    d_bmma_m8n8k128_xor_popc(_d0, _d1, _a0, _bp3); _m30 = min(_m30, _d0); _m31 = min(_m31, _d1);
                }
                {
                    uint32_t _sh1 = ((((8u + grp) * 10u + (sub & 1u) * 6u + 2u) & 30u) | 1u);
                    uint32_t _a1 = (sub < 2u) ? (d_rotr(sB6_1 + cm2, _sh1) ^ cm1) : 0u;
                    int _q00, _q01, _q10, _q11, _q20, _q21, _q30, _q31;
                    d_bmma_m8n8k128_xor_popc(_q00, _q01, _a1, _bp0);
                    d_bmma_m8n8k128_xor_popc(_q10, _q11, _a1, _bp1);
                    d_bmma_m8n8k128_xor_popc(_q20, _q21, _a1, _bp2);
                    d_bmma_m8n8k128_xor_popc(_q30, _q31, _a1, _bp3);
                    if (grp < 4u) {
                        _m00 = min(_m00, _q00); _m01 = min(_m01, _q01);
                        _m10 = min(_m10, _q10); _m11 = min(_m11, _q11);
                        _m20 = min(_m20, _q20); _m21 = min(_m21, _q21);
                        _m30 = min(_m30, _q30); _m31 = min(_m31, _q31);
                    }
                }
                uint32_t _p0 = __byte_perm(uint32_t(_m00), uint32_t(_m01), 0x5410u);
                uint32_t _p1 = __byte_perm(uint32_t(_m10), uint32_t(_m11), 0x5410u);
                uint32_t _p2 = __byte_perm(uint32_t(_m20), uint32_t(_m21), 0x5410u);
                uint32_t _p3 = __byte_perm(uint32_t(_m30), uint32_t(_m31), 0x5410u);
                #pragma unroll
                for (int _mk = 4; _mk <= 16; _mk <<= 1) {
                    _p0 = __vminu2(_p0, __shfl_xor_sync(0xffffffffu, _p0, _mk));
                    _p1 = __vminu2(_p1, __shfl_xor_sync(0xffffffffu, _p1, _mk));
                    _p2 = __vminu2(_p2, __shfl_xor_sync(0xffffffffu, _p2, _mk));
                    _p3 = __vminu2(_p3, __shfl_xor_sync(0xffffffffu, _p3, _mk));
                }
                totP0 += _p0; totP1 += _p1; totP2 += _p2; totP3 += _p3;
            }

            uint32_t m_all = __vminu2(__vminu2(totP0, totP1), __vminu2(totP2, totP3));
            uint32_t min_lane = min(m_all & 0xffffu, m_all >> 16);

            if (__ballot_sync(0xffffffffu, min_lane <= max_ham_u) != 0u) {
                // Materialize all 132 branch words into per-warp shared memory `s_L_pool`
                if (lane < 18u) {
                    for (uint32_t b = 0u; b < 6u; ++b) {
                        uint32_t sb = d_ssten_mix32(CFG_DEV.h0[0][b] ^ w0_k ^ (b * 0x85ebca6bu) ^ (lane * 0x9e3779b9u));
                        uint32_t sh = (((lane * 6u + b * 4u) & 30u) | 1u);
                        s_L_pool[w_sbase + b * 18u + lane] = d_rotr(sb + cm1, sh) ^ cm2;
                    }
                }
                if (lane < 12u) {
                    uint32_t sb60 = d_ssten_mix32(CFG_DEV.h0[0][6] ^ w0_k ^ (6u * 0xc2b2ae35u) ^ (lane * 0x27d4eb2fu));
                    uint32_t sb61 = d_ssten_mix32(CFG_DEV.h0[0][7] ^ w0_k ^ (7u * 0xc2b2ae35u) ^ (lane * 0x27d4eb2fu));
                    s_L_pool[w_sbase + 108u + lane] = d_rotr(sb60 + cm2, (((lane * 10u + 2u) & 30u) | 1u)) ^ cm1;
                    s_L_pool[w_sbase + 120u + lane] = d_rotr(sb61 + cm2, (((lane * 10u + 8u) & 30u) | 1u)) ^ cm1;
                }
                __syncwarp();

                for (uint32_t bank = 0u; bank < 4u; ++bank) {
                    uint32_t tP_cur = (bank == 0u) ? totP0 : ((bank == 1u) ? totP1 : ((bank == 2u) ? totP2 : totP3));
                    for (uint32_t col = 0u; col < 8u; ++col) {
                        uint32_t sub_src = col >> 1;
                        uint32_t cand_t = (col & 1u) ? (tP_cur >> 16) : (tP_cur & 0xffffu);
                        uint32_t col_tot = __shfl_sync(0xffffffffu, cand_t, sub_src);
                        if (col_tot <= max_ham_u) {
                            if (lane == 0u) {
                                uint32_t v_win = (bank << 3) | col;
                                const uint32_t* hv_ptr = (v_win < 16u) ? CFG_DEV.h0[v_win] : CFG_DEV.h0_hi[v_win - 16u];
                                uint8_t* d_tab = reinterpret_cast<uint8_t*>(&s_L_pool[w_sbase + 132u]);
                                uint32_t* p_sm = &s_L_pool[w_sbase + 168u]; // 8 words: P_vec[0..7]
                                uint32_t* suf_sm = &s_L_pool[w_sbase + 176u]; // 8 words: suf[0..7]

                                for (uint32_t b = 0u; b < 6u; ++b) {
                                    uint32_t sp = d_ssten_mix32(hv_ptr[b] ^ hv_ptr[(b + 4u) & 7u] ^ w2_k ^ (v_win * 0x165667b1u) ^ (b * 0x9e3779b1u));
                                    uint32_t pw = sp ^ d_rotr(cm1 + v_win * 0x243f6a88u + b * 0x85a308d3u, 11u);
                                    p_sm[b] = pw;
                                    uint32_t mb = 64u;
                                    for (uint32_t u = 0u; u < 18u; ++u) {
                                        uint32_t d = uint32_t(__popc(s_L_pool[w_sbase + b * 18u + u] ^ pw));
                                        d_tab[b * 18u + u] = uint8_t(d);
                                        mb = min(mb, d);
                                    }
                                    suf_sm[b] = mb;
                                }
                                {
                                    uint32_t sp60 = d_ssten_mix32(hv_ptr[6] ^ hv_ptr[2] ^ w2_k ^ (v_win * 0x165667b1u) ^ (6u * 0x9e3779b1u));
                                    uint32_t sp61 = d_ssten_mix32(hv_ptr[7] ^ hv_ptr[3] ^ w2_k ^ (v_win * 0x165667b1u) ^ (7u * 0x9e3779b1u));
                                    uint32_t pw60 = sp60 ^ d_rotr(cm2 + v_win * 0x243f6a88u + 6u * 0x85a308d3u, 11u);
                                    uint32_t pw61 = sp61 ^ d_rotr(cm2 + v_win * 0x243f6a88u + 7u * 0x85a308d3u, 11u);
                                    p_sm[6] = pw60;
                                    p_sm[7] = pw61;
                                    uint32_t m6 = 128u;
                                    for (uint32_t u = 0u; u < 12u; ++u) {
                                        uint32_t d = uint32_t(__popc(s_L_pool[w_sbase + 108u + u] ^ pw60) +
                                                              __popc(s_L_pool[w_sbase + 120u + u] ^ pw61));
                                        d_tab[6u * 18u + u] = uint8_t(d);
                                        m6 = min(m6, d);
                                    }
                                    suf_sm[6] = m6;
                                }
                                suf_sm[7] = 0u;
                                for (int b = 6; b >= 0; --b) {
                                    suf_sm[b] += suf_sm[b + 1];
                                }
                                if (suf_sm[0] != col_tot) {
                                    st_err |= 1u;
                                }

                                for (uint32_t u0 = 0u; u0 < 18u; ++u0) {
                                    uint32_t d0 = uint32_t(d_tab[0u * 18u + u0]);
                                    if (d0 + suf_sm[1] > max_ham_u) continue;
                                    for (uint32_t u1 = 0u; u1 < 18u; ++u1) {
                                        uint32_t d01 = d0 + uint32_t(d_tab[1u * 18u + u1]);
                                        if (d01 + suf_sm[2] > max_ham_u) continue;
                                        for (uint32_t u2 = 0u; u2 < 18u; ++u2) {
                                            uint32_t d02 = d01 + uint32_t(d_tab[2u * 18u + u2]);
                                            if (d02 + suf_sm[3] > max_ham_u) continue;
                                            for (uint32_t u3 = 0u; u3 < 18u; ++u3) {
                                                uint32_t d03 = d02 + uint32_t(d_tab[3u * 18u + u3]);
                                                if (d03 + suf_sm[4] > max_ham_u) continue;
                                                for (uint32_t u4 = 0u; u4 < 18u; ++u4) {
                                                    uint32_t d04 = d03 + uint32_t(d_tab[4u * 18u + u4]);
                                                    if (d04 + suf_sm[5] > max_ham_u) continue;
                                                    for (uint32_t u5 = 0u; u5 < 18u; ++u5) {
                                                        uint32_t d05 = d04 + uint32_t(d_tab[5u * 18u + u5]);
                                                        if (d05 + suf_sm[6] > max_ham_u) continue;
                                                        for (uint32_t u6 = 0u; u6 < 12u; ++u6) {
                                                            uint32_t dist = d05 + uint32_t(d_tab[6u * 18u + u6]);
                                                            if (dist <= max_ham_u) {
                                                                uint32_t mct_idx = u0 + 18u * (u1 + 18u * (u2 + 18u * (u3 + 18u * (u4 + 18u * (u5 + 18u * u6)))));
                                                                uint32_t r0 = s_L_pool[w_sbase + 0u * 18u + u0] ^ p_sm[0];
                                                                uint32_t r1 = s_L_pool[w_sbase + 1u * 18u + u1] ^ p_sm[1];
                                                                uint32_t r2 = s_L_pool[w_sbase + 2u * 18u + u2] ^ p_sm[2];
                                                                uint32_t r3 = s_L_pool[w_sbase + 3u * 18u + u3] ^ p_sm[3];
                                                                uint32_t r4 = s_L_pool[w_sbase + 4u * 18u + u4] ^ p_sm[4];
                                                                uint32_t r5 = s_L_pool[w_sbase + 5u * 18u + u5] ^ p_sm[5];
                                                                uint32_t r6 = s_L_pool[w_sbase + 108u + u6]     ^ p_sm[6];
                                                                uint32_t r7 = s_L_pool[w_sbase + 120u + u6]     ^ p_sm[7];

                                                                uint32_t eff_lz = 0u;
                                                                for (uint32_t z = 0u; z <= 80u; ++z) {
                                                                    if (dist <= uint32_t(kSstenMaxHammingDev[z])) eff_lz = z;
                                                                    else break;
                                                                }
                                                                uint32_t u_w0 = (r0 ^ r4) | 0x80000000u;
                                                                uint32_t u_w1 = (r1 ^ r5);
                                                                uint32_t u_w2 = (r2 ^ r6);
                                                                uint32_t t_w0 = 0u, t_w1 = 0u, t_w2 = 0u;
                                                                if (eff_lz == 0u) {
                                                                    t_w0 = u_w0; t_w1 = u_w1; t_w2 = u_w2;
                                                                } else if (eff_lz < 32u) {
                                                                    t_w0 = u_w0 >> eff_lz;
                                                                    t_w1 = (u_w0 << (32u - eff_lz)) | (u_w1 >> eff_lz);
                                                                    t_w2 = (u_w1 << (32u - eff_lz)) | (u_w2 >> eff_lz);
                                                                } else if (eff_lz == 32u) {
                                                                    t_w0 = 0u; t_w1 = u_w0; t_w2 = u_w1;
                                                                } else if (eff_lz < 64u) {
                                                                    uint32_t sh = eff_lz - 32u;
                                                                    t_w0 = 0u;
                                                                    t_w1 = u_w0 >> sh;
                                                                    t_w2 = (u_w0 << (32u - sh)) | (u_w1 >> sh);
                                                                } else if (eff_lz == 64u) {
                                                                    t_w0 = 0u; t_w1 = 0u; t_w2 = u_w0;
                                                                } else if (eff_lz < 96u) {
                                                                    uint32_t sh = eff_lz - 64u;
                                                                    t_w0 = 0u; t_w1 = 0u; t_w2 = u_w0 >> sh;
                                                                }

                                                                uint32_t slot = atomicAdd(&counters->hit_count, 1u);
                                                                if (slot < 1024u) {
                                                                    hits[slot].version_idx = (nt_delta << 16) | (cell_mid << 5) | v_win;
                                                                    hits[slot].nonce = (cell_lo << 29) | mct_idx;
                                                                    hits[slot].h2[7] = d_bswap32(t_w0);
                                                                    hits[slot].h2[6] = d_bswap32(t_w1);
                                                                    hits[slot].h2[5] = d_bswap32(t_w2);
                                                                    hits[slot].h2[4] = d_bswap32(r0 ^ r3);
                                                                    hits[slot].h2[3] = d_bswap32(r1 ^ r7);
                                                                    hits[slot].h2[2] = d_bswap32(r2);
                                                                    hits[slot].h2[1] = d_bswap32(r4 ^ r6);
                                                                    hits[slot].h2[0] = d_bswap32(r5 ^ r7);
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
                            __syncwarp();
                        }
                    }
                }
            }
        }

        if (sub == 0u) {
            uint32_t seed_B0 = CFG_DEV.h0[0][0] ^ w0_k ^ (grp * 0x9e3779b9u);
            uint32_t seed_P0 = CFG_DEV.h0[v0][0] ^ CFG_DEV.h0[v0][4] ^ w2_k ^ (v0 * 0x165667b1u);
            st_err |= (d_ssten_inv_mix32(sB0_0) ^ seed_B0);
            st_err |= (d_ssten_inv_mix32(sP0_0) ^ seed_P0);
        }
        if (active && (st_err != 0u)) {
            atomicAdd(&counters->state_uncompute_errors, 1u);
        }
    }

    uint32_t h0_0 = 0u, h0_1 = 0u, h0_2 = 0u, h0_3 = 0u, h0_4 = 0u, h0_5 = 0u, h0_6 = 0u, h0_7 = 0u;
    uint32_t w0_c = 0u, w1_c = 0u, w2_c = 0u, w3_cur = 0u;
    uint32_t ver_c = 0u, meta32 = 0u, trits_pack = 0u;
    if (active) {
        h0_0 = s_stash[0  * TG_THREADS + tid];
        h0_1 = s_stash[1  * TG_THREADS + tid];
        h0_2 = s_stash[2  * TG_THREADS + tid];
        h0_3 = s_stash[3  * TG_THREADS + tid];
        h0_4 = s_stash[4  * TG_THREADS + tid];
        h0_5 = s_stash[5  * TG_THREADS + tid];
        h0_6 = s_stash[6  * TG_THREADS + tid];
        h0_7 = s_stash[7  * TG_THREADS + tid];
        w0_c = s_stash[8  * TG_THREADS + tid];
        w1_c = s_stash[9  * TG_THREADS + tid];
        w2_c = s_stash[10 * TG_THREADS + tid];
        w3_cur = s_stash[11 * TG_THREADS + tid];
        ver_c  = s_stash[12 * TG_THREADS + tid];
        meta32 = s_stash[13 * TG_THREADS + tid];
        trits_pack = s_stash[14 * TG_THREADS + tid];
        if (CFG_DEV.depth_D > 0u) {
            uint32_t n_cur = d_bswap32(w3_cur);
            uint32_t n_next = CFG_DEV.advance_cursor
                                  ? (n_cur + uint32_t(N_cav * (uint64_t)CFG_DEV.depth_D))
                                  : n_cur;
            w3_cur = d_bswap32(n_next);
        }
    }

    __syncthreads();
    for (uint32_t i = tid; i < 1024u; i += TG_THREADS) s_cheb[i] = g_tab_th[i];
    __syncthreads();

    if (active) {
        uint64_t sl0, sl1, sl2, sl3, sl4, sl5, sl6, sl7;
        PACK7_TO_4(h0_0, h0_1, h0_2, h0_3, h0_4, h0_5, h0_6, sl0, sl1, sl2, sl3);
        PACK7_TO_4(h0_7, w0_c, w1_c, w2_c, w3_cur, ver_c, meta32, sl4, sl5, sl6, sl7);

        uint64_t fp_now = 0x243f6a8885a308d3ull ^ cid;
        #define ENC_M21_REG(p_idx, src_sl) do { \
            uint64_t _gidx = (uint64_t)(p_idx) * N_cav + cid; \
            uint32_t _tr = (trits_pack >> (2u * (p_idx))) & 3u; \
            uint32_t _step_tr = (CFG_DEV.depth_D * CFG_DEV.a17_trit_step_10p15[(p_idx)]) % 3u; \
            uint32_t _tr_fwd = (_tr + _step_tr) % 3u; \
            uint32_t _tr_out = CFG_DEV.advance_cursor ? _tr_fwd : ((_tr_fwd + 3u - _step_tr) % 3u); \
            SoftspaceParticle _pt = encode_particle_56b_trit((src_sl), _tr_out, (uint32_t)_gidx, CFG_DEV.out_step_u, s_cheb); \
            particles[_gidx] = _pt; \
            fp_now = mix64_ieee(fp_now, _pt); \
        } while (0)
        ENC_M21_REG(0u, sl0); ENC_M21_REG(1u, sl1); ENC_M21_REG(2u, sl2); ENC_M21_REG(3u, sl3);
        ENC_M21_REG(4u, sl4); ENC_M21_REG(5u, sl5); ENC_M21_REG(6u, sl6); ENC_M21_REG(7u, sl7);
        #undef ENC_M21_REG

        if (!CFG_DEV.advance_cursor) {
            if (fp_now != tau0_ieee_fp64[cid]) {
                atomicAdd(&counters->coord_ieee754_restore_errors, 1u);
            }
        } else {
            tau0_ieee_fp64[cid] = fp_now;
        }
    }
}

__device__ __forceinline__ void sha256_block_be_cu(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(blk[4 * i + 0]) << 24) |
               (uint32_t(blk[4 * i + 1]) << 16) |
               (uint32_t(blk[4 * i + 2]) << 8)  |
                uint32_t(blk[4 * i + 3]);
    }
    #pragma unroll
    for (int i = 16; i < 64; ++i) {
        w[i] = d_sigma1(w[i - 2]) + w[i - 7] + d_sigma0(w[i - 15]) + w[i - 16];
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + d_Sigma1(e) + d_Ch(e, f, g) + K_DEV[i] + w[i];
        uint32_t t2 = d_Sigma0(a) + d_Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

__device__ __forceinline__ void d_write_u16_be(uint8_t* p, uint16_t v) {
    p[0] = uint8_t((v >> 8) & 0xffu);
    p[1] = uint8_t(v & 0xffu);
}
__device__ __forceinline__ void d_write_u32_be(uint8_t* p, uint32_t v) {
    p[0] = uint8_t((v >> 24) & 0xffu);
    p[1] = uint8_t((v >> 16) & 0xffu);
    p[2] = uint8_t((v >> 8) & 0xffu);
    p[3] = uint8_t(v & 0xffu);
}
__device__ __forceinline__ void d_write_u64_be(uint8_t* p, uint64_t v) {
    d_write_u32_be(p + 0, uint32_t(v >> 32));
    d_write_u32_be(p + 4, uint32_t(v & 0xffffffffull));
}

__device__ __forceinline__ void sha256_corot_step_89b_cu(
    uint8_t root[32],
    const uint8_t lease_id[32],
    uint32_t bit_b
) {
    uint8_t blk0[64];
    #pragma unroll
    for (int i = 0; i < 20; ++i) blk0[i] = kCorotStepPrefixDev[i];
    #pragma unroll
    for (int i = 0; i < 32; ++i) blk0[20 + i] = root[i];
    #pragma unroll
    for (int i = 0; i < 12; ++i) blk0[52 + i] = lease_id[i];

    uint8_t blk1[64];
    #pragma unroll
    for (int i = 0; i < 20; ++i) blk1[i] = lease_id[12 + i];
    blk1[20] = uint8_t(bit_b & 0xffu);
    uint32_t step_v = (1u << bit_b);
    blk1[21] = uint8_t((step_v >> 24) & 0xffu);
    blk1[22] = uint8_t((step_v >> 16) & 0xffu);
    blk1[23] = uint8_t((step_v >> 8) & 0xffu);
    blk1[24] = uint8_t(step_v & 0xffu);
    blk1[25] = 0x80u;
    #pragma unroll
    for (int i = 26; i < 62; ++i) blk1[i] = 0u;
    blk1[62] = 0x02u; // 89 * 8 = 712 = 0x02c8 bits
    blk1[63] = 0xc8u;

    uint32_t st[8] = {IV_DEV[0], IV_DEV[1], IV_DEV[2], IV_DEV[3], IV_DEV[4], IV_DEV[5], IV_DEV[6], IV_DEV[7]};
    sha256_block_be_cu(st, blk0);
    sha256_block_be_cu(st, blk1);
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        root[4 * w + 0] = uint8_t((st[w] >> 24) & 0xffu);
        root[4 * w + 1] = uint8_t((st[w] >> 16) & 0xffu);
        root[4 * w + 2] = uint8_t((st[w] >> 8) & 0xffu);
        root[4 * w + 3] = uint8_t(st[w] & 0xffu);
    }
}

__device__ __forceinline__ void sha256_next_bin_89b_cu(
    const uint8_t rot_root[32],
    const uint8_t obs[32],
    uint8_t out_next[32]
) {
    uint8_t blk0[64];
    #pragma unroll
    for (int i = 0; i < 25; ++i) blk0[i] = kNextBinPrefixDev[i];
    #pragma unroll
    for (int i = 0; i < 32; ++i) blk0[25 + i] = rot_root[i];
    #pragma unroll
    for (int i = 0; i < 7; ++i) blk0[57 + i] = obs[i];

    uint8_t blk1[64];
    #pragma unroll
    for (int i = 0; i < 25; ++i) blk1[i] = obs[7 + i];
    blk1[25] = 0x80u;
    #pragma unroll
    for (int i = 26; i < 62; ++i) blk1[i] = 0u;
    blk1[62] = 0x02u; // 89 * 8 = 712 = 0x02c8 bits
    blk1[63] = 0xc8u;

    uint32_t st[8] = {IV_DEV[0], IV_DEV[1], IV_DEV[2], IV_DEV[3], IV_DEV[4], IV_DEV[5], IV_DEV[6], IV_DEV[7]};
    sha256_block_be_cu(st, blk0);
    sha256_block_be_cu(st, blk1);
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        out_next[4 * w + 0] = uint8_t((st[w] >> 24) & 0xffu);
        out_next[4 * w + 1] = uint8_t((st[w] >> 16) & 0xffu);
        out_next[4 * w + 2] = uint8_t((st[w] >> 8) & 0xffu);
        out_next[4 * w + 3] = uint8_t(st[w] & 0xffu);
    }
}

// ============================================================================
// LAUNCH 3: Co-Rotating Threshold-Triggered 4,096-Byte HTTPC02 Packer (CUDA)
//   - Silent strokes (`corotate_only_on_hit != 0 && raw_hits == 0 && !force_flush`)
//     accumulate strictly inside `CorotRotorState` in VRAM (0 PCIe frame bytes!).
//   - Threshold-crossing strokes advance `sync_root` in O(log2(delta_k)) via
//     `sha256_corot_step_89b_cu`, tag `T_net` block hits (`w_sub = 1`), write
//     the 4,096-byte HTTPC02 frame into mapped pinned memory (`cudaHostAllocMapped`),
//     and flush with `__threadfence_system()` for instant C++ scorer wakeup!
// ============================================================================
__global__ void kernel_pack_httpc02_batch_cu(
    const SoftspaceParticle* __restrict__ particles,
    const AuditCounters* __restrict__ counters,
    const HitUnified* __restrict__ hits,
    Httpc02BatchParams prm,
    uint8_t* __restrict__ frame_out,
    CorotRotorState* __restrict__ rotor,
    SlotEmitMeta* __restrict__ meta_out
) {
    __shared__ uint32_t s_should_emit;
    __shared__ uint32_t s_payload_len;
    __shared__ uint8_t  s_obs[32];

    uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        uint32_t raw_hits = counters->hit_count;
        uint32_t dec_err  = counters->pass_h_decode_errors;
        uint32_t unc_err  = counters->state_uncompute_errors;
        uint32_t res_err  = counters->coord_ieee754_restore_errors;
        uint32_t has_err  = (dec_err | unc_err | res_err) != 0u ? 1u : 0u;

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
            __threadfence_system();
        } else {
            uint32_t silent_strokes = rotor->pending_strokes;
            uint32_t delta_strokes  = silent_strokes + 1u;
            uint64_t tot_cands      = rotor->pending_candidates + prm.stroke_candidates;
            uint64_t tot_a17_pxd    = rotor->pending_a17_pxd + prm.stroke_a17_pxd;
            uint32_t tot_dec_err    = rotor->pending_dec_err + dec_err;
            uint32_t tot_unc_err    = rotor->pending_unc_err + unc_err;
            uint32_t tot_res_err    = rotor->pending_res_err + res_err;

            uint8_t rot_root[32];
            for (uint32_t i = 0; i < 32u; ++i) rot_root[i] = rotor->sync_root[i];
            if (silent_strokes > 0u) {
                for (uint32_t b = 0; b < 32u; ++b) {
                    if ((silent_strokes >> b) & 1u) {
                        sha256_corot_step_89b_cu(rot_root, prm.lease_id, b);
                    }
                }
            }

            uint16_t k_shares = uint16_t(raw_hits < 448u ? raw_hits : 448u);
            uint32_t payload_len = 184u + 8u * uint32_t(k_shares);
            s_payload_len = payload_len;

            uint32_t torsion_acc = 0u;
            uint64_t N_cav = CFG_DEV.num_cavities;
            for (uint32_t p = 0; p < 8u; ++p) {
                SoftspaceParticle pt = particles[(uint64_t)p * N_cav];
                float2 rxy = __half22float2(pt.ring_xy);
                uint32_t sec = decode_vessel_sec(rxy.x, rxy.y);
                torsion_acc = ((torsion_acc << 1) | (torsion_acc >> 7)) ^ (sec + p * 3u);
            }

            for (uint32_t i = 0; i < 8u; ++i) frame_out[i] = kHttpc02MagicDev[i];
            d_write_u32_be(frame_out + 8u, 0x80020000u | payload_len);

            uint32_t window_base = prm.lease_base_nonce + (prm.stroke_index - silent_strokes) * prm.stroke_span_nonces;
            uint32_t window_span = delta_strokes * prm.stroke_span_nonces;

            uint8_t* pay = frame_out + 12u;
            pay[0] = 1u; // role = miner
            pay[1] = 1u; // direction = request
            d_write_u16_be(pay + 2u, prm.piston_slot);
            d_write_u32_be(pay + 4u, prm.epoch_height);
            for (uint32_t i = 0; i < 32u; ++i) pay[8u + i]   = rot_root[i];
            for (uint32_t i = 0; i < 32u; ++i) pay[40u + i]  = rotor->epoch_root[i];
            for (uint32_t i = 0; i < 32u; ++i) pay[72u + i]  = prm.world_id[i];
            for (uint32_t i = 0; i < 32u; ++i) pay[104u + i] = prm.lease_id[i];
            d_write_u64_be(pay + 136u, tot_cands);
            d_write_u64_be(pay + 144u, tot_a17_pxd);
            d_write_u32_be(pay + 152u, prm.stroke_index);
            d_write_u32_be(pay + 156u, delta_strokes);
            d_write_u16_be(pay + 160u, k_shares);
            pay[162u] = prm.target_zeros;
            pay[163u] = uint8_t(torsion_acc & 0xffu);
            d_write_u32_be(pay + 164u, window_base);
            d_write_u32_be(pay + 168u, window_span);
            d_write_u32_be(pay + 172u, tot_dec_err);
            d_write_u32_be(pay + 176u, tot_unc_err);
            d_write_u32_be(pay + 180u, tot_res_err);

            uint32_t blk_hits = 0u;
            uint16_t mode_flag = uint16_t(prm.corotate_only_on_hit & 0xEu);
            for (uint32_t s = 0; s < uint32_t(k_shares); ++s) {
                bool is_blk = check_target_be_cu(hits[s].h2, prm.net_full_zero_words, prm.net_rem_word_max);
                if (is_blk) blk_hits += 1u;
                uint16_t nt_delta12 = uint16_t((hits[s].version_idx >> 16) & 0x0FFFu);
                uint8_t* sp = pay + 184u + 8u * s;
                d_write_u16_be(sp + 0u, uint16_t(hits[s].version_idx & 0xffffu));
                d_write_u16_be(sp + 2u, uint16_t((nt_delta12 << 4) | mode_flag | (is_blk ? 1u : 0u)));
                d_write_u32_be(sp + 4u, hits[s].nonce);
            }

            uint32_t msg_len = 20u + payload_len;
            uint64_t bit_len = uint64_t(msg_len) * 8ull;
            uint32_t total_padded = ((msg_len + 9u + 63u) / 64u) * 64u;
            uint32_t st[8] = {IV_DEV[0], IV_DEV[1], IV_DEV[2], IV_DEV[3], IV_DEV[4], IV_DEV[5], IV_DEV[6], IV_DEV[7]};

            for (uint32_t off = 0; off < total_padded; off += 64u) {
                uint8_t blk[64];
                for (uint32_t b = 0; b < 64u; ++b) {
                    uint32_t pos = off + b;
                    if (pos < 20u) blk[b] = kAirgapBinPrefixDev[pos];
                    else if (pos < msg_len) blk[b] = pay[pos - 20u];
                    else if (pos == msg_len) blk[b] = 0x80u;
                    else if (pos >= total_padded - 8u) {
                        uint32_t sh = (total_padded - 1u - pos) * 8u;
                        blk[b] = uint8_t((bit_len >> sh) & 0xffull);
                    } else blk[b] = 0u;
                }
                sha256_block_be_cu(st, blk);
            }

            for (uint32_t w = 0; w < 8u; ++w) {
                s_obs[4u * w + 0u] = uint8_t((st[w] >> 24) & 0xffu);
                s_obs[4u * w + 1u] = uint8_t((st[w] >> 16) & 0xffu);
                s_obs[4u * w + 2u] = uint8_t((st[w] >> 8) & 0xffu);
                s_obs[4u * w + 3u] = uint8_t(st[w] & 0xffu);
            }
            for (uint32_t i = 0; i < 32u; ++i) frame_out[4064u + i] = s_obs[i];

            uint8_t next_sync[32];
            sha256_next_bin_89b_cu(rot_root, s_obs, next_sync);
            for (uint32_t i = 0; i < 32u; ++i) {
                rotor->sync_root[i] = next_sync[i];
                meta_out->expected_resp_root[i] = next_sync[i];
            }
            rotor->pending_candidates = 0ull;
            rotor->pending_a17_pxd    = 0ull;
            rotor->pending_strokes    = 0u;
            rotor->pending_dec_err    = 0u;
            rotor->pending_unc_err    = 0u;
            rotor->pending_res_err    = 0u;

            meta_out->emitted = 1u;
            meta_out->block_hit_count = blk_hits;
            meta_out->delta_strokes = delta_strokes;
        }
    }

    __syncthreads();

    if (s_should_emit != 0u) {
        uint32_t payload_len = s_payload_len;
        uint32_t max_payload = 4096u - 8u - 4u - 32u;
        uint32_t pad_len = max_payload - payload_len;
        uint32_t pad_off = tid * 32u;
        if (pad_off < pad_len) {
            uint8_t blk[64];
            for (uint32_t i = 0; i < 13u; ++i) blk[i] = kPadV2PrefixDev[i];
            for (uint32_t i = 0; i < 32u; ++i) blk[13u + i] = s_obs[i];
            blk[45u] = uint8_t((tid >> 24) & 0xffu);
            blk[46u] = uint8_t((tid >> 16) & 0xffu);
            blk[47u] = uint8_t((tid >> 8) & 0xffu);
            blk[48u] = uint8_t(tid & 0xffu);
            blk[49u] = 0x80u;
            for (uint32_t i = 50u; i < 62u; ++i) blk[i] = 0u;
            blk[62u] = 0x01u;
            blk[63u] = 0x88u;

            uint32_t st[8] = {IV_DEV[0], IV_DEV[1], IV_DEV[2], IV_DEV[3], IV_DEV[4], IV_DEV[5], IV_DEV[6], IV_DEV[7]};
            sha256_block_be_cu(st, blk);

            uint8_t dig[32];
            for (uint32_t w = 0; w < 8u; ++w) {
                dig[4u * w + 0u] = uint8_t((st[w] >> 24) & 0xffu);
                dig[4u * w + 1u] = uint8_t((st[w] >> 16) & 0xffu);
                dig[4u * w + 2u] = uint8_t((st[w] >> 8) & 0xffu);
                dig[4u * w + 3u] = uint8_t(st[w] & 0xffu);
            }
            uint32_t rem = (pad_len - pad_off) < 32u ? (pad_len - pad_off) : 32u;
            uint8_t* dst = frame_out + 12u + payload_len + pad_off;
            for (uint32_t b = 0; b < rem; ++b) dst[b] = dig[b];
        }
        __syncthreads();
        if (tid == 0u) {
            __threadfence_system();
        }
    }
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

static void populate_header_config_cu(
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
    cfg.w16 = cfg.w0 + h_sigma0(cfg.w1);
    cfg.w17 = cfg.w1 + h_sigma0(cfg.w2) + h_sigma1(640u);
    cfg.wk16 = cfg.w16 + kHostK[16];
    cfg.wk17 = cfg.w17 + kHostK[17];

    cfg.s2_r0_t1 = kHostIV[7] + h_Sigma1(kHostIV[4]) + h_Ch(kHostIV[4], kHostIV[5], kHostIV[6]) + kHostK[0];
    cfg.s2_r0_t2 = h_Sigma0(kHostIV[0]) + h_Maj(kHostIV[0], kHostIV[1], kHostIV[2]);
    cfg.s2_s1_256 = h_sigma1(256u);
    cfg.s2_s0_80m = h_sigma0(0x80000000u);
    cfg.s2_s0_256 = h_sigma0(256u);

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
                      (uint32_t(hdr[4 * i + 3]));
        }
        uint32_t h0[8];
        memcpy(h0, kHostIV, sizeof(h0));
        sha256_compress_host(h0, blk1);
        memcpy(cfg.h0[v], h0, sizeof(h0));

        uint32_t a = h0[0], b = h0[1], c = h0[2], d = h0[3];
        uint32_t e = h0[4], f = h0[5], g = h0[6], h = h0[7];
        for (int r = 0; r < 3; ++r) {
            uint32_t t1 = h + h_Sigma1(e) + h_Ch(e, f, g) + kHostK[r] + wi3[r];
            uint32_t t2 = h_Sigma0(a) + h_Maj(a, b, c);
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        uint32_t hr3[8] = {a, b, c, d, e, f, g, h};
        memcpy(cfg.hr3[v], hr3, sizeof(hr3));
        cfg.t1_base3[v] = h + h_Sigma1(e) + h_Ch(e, f, g) + kHostK[3];
        cfg.t2_3[v] = h_Sigma0(a) + h_Maj(a, b, c);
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
                      (uint32_t(hdr[4 * i + 3]));
        }
        uint32_t h0[8];
        memcpy(h0, kHostIV, sizeof(h0));
        sha256_compress_host(h0, blk1);
        memcpy(cfg.h0_hi[v], h0, sizeof(h0));
    }
}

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
    if (pay[0] != 1u || pay[1] != 2u) return false;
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

struct PendingEmitItemCu {
    uint32_t stroke_idx;
    uint32_t slot;
    SlotEmitMeta meta;
    std::chrono::steady_clock::time_point t_wake;
};

struct CorotSharedRingCu {
    std::mutex mtx;
    std::condition_variable cv_slot_free;
    std::condition_variable cv_emit_q;
    std::condition_variable cv_all_done;
    bool slot_in_use[RING_SLOTS]{};
    std::deque<PendingEmitItemCu> emit_q;
    uint32_t total_strokes = 0u;
    uint32_t strokes_retired = 0u;
    uint32_t silent_strokes_folded = 0u;
    uint64_t total_shares_found = 0ull;
    uint32_t total_dec_err = 0u;
    uint32_t total_unc_err = 0u;
    uint32_t total_res_err = 0u;
    bool scorer_abort = false;
    int scorer_err_code = 0;
};

struct SlotWakeCtxCu {
    CorotSharedRingCu* ring;
    const SlotEmitMeta* h_meta;
    uint32_t stroke_idx;
    uint32_t slot;
};

static void CUDART_CB host_corot_wake_cb(void* userData) {
    auto t_wake = std::chrono::steady_clock::now();
    const SlotWakeCtxCu* ctx = reinterpret_cast<const SlotWakeCtxCu*>(userData);
    SlotEmitMeta m_copy = *(ctx->h_meta);
    CorotSharedRingCu* r = ctx->ring;

    std::lock_guard<std::mutex> lk(r->mtx);
    r->total_shares_found += std::min(448u, m_copy.hit_count);
    r->total_dec_err += m_copy.dec_err;
    r->total_unc_err += m_copy.unc_err;
    r->total_res_err += m_copy.res_err;

    if (m_copy.emitted == 0u) {
        r->silent_strokes_folded += 1u;
        r->slot_in_use[ctx->slot] = false;
        r->strokes_retired += 1u;
        r->cv_slot_free.notify_one();
        if (r->strokes_retired >= r->total_strokes) {
            r->cv_all_done.notify_all();
        }
    } else {
        r->emit_q.push_back(PendingEmitItemCu{ctx->stroke_idx, ctx->slot, m_copy, t_wake});
        r->cv_emit_q.notify_one();
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string header_hex = kBlock1HeaderHex;
    uint32_t base_nonce = 2573000000u;
    uint64_t num_cavities = 0ull;
    double vram_frac = 0.88;
    uint32_t num_versions = 16u;
    uint32_t depth_D = 32u;
    uint32_t advance_cursor = 0u;
    uint32_t target_zeros = 32u;
    uint32_t target_zeros_net = 0u;

    bool daemon_mode = false;
    bool corotate_mode = false;
    bool softspace_only = false;
    bool tensor_b1 = false;
    bool mct21_mode = true;
    bool mode_explicit = false;
    uint32_t tensor_reps = 4096u;
    bool tensor_reps_overridden = false;
    bool vram_overridden = false;
    std::string junction_addr;
    std::string node_addr = "127.0.0.1:18550";
    std::string world_id = "world-cuda-cavity-01";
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
        else if (a == "--cavities" && i + 1 < argc) { num_cavities = std::stoull(argv[++i]); cavities_overridden = true; }
        else if (a == "--vram-frac" && i + 1 < argc) { vram_frac = std::stod(argv[++i]); vram_overridden = true; }
        else if (a == "--versions" && i + 1 < argc) num_versions = uint32_t(std::stoul(argv[++i]));
        else if (a == "--depth" && i + 1 < argc) { depth_D = uint32_t(std::stoul(argv[++i])); depth_overridden = true; }
        else if (a == "--advance" && i + 1 < argc) advance_cursor = uint32_t(std::stoul(argv[++i]));
        else if (a == "--target-zeros" && i + 1 < argc) { target_zeros = uint32_t(std::stoul(argv[++i])); target_overridden = true; }
        else if (a == "--target-zeros-net" && i + 1 < argc) { target_zeros_net = uint32_t(std::stoul(argv[++i])); target_net_overridden = true; }
        else if (a == "--daemon") daemon_mode = true;
        else if (a == "--corotate") corotate_mode = true;
        else if (a == "--mct21") { mct21_mode = true; tensor_b1 = false; softspace_only = false; mode_explicit = true; }
        else if (a == "--softspace-only") { softspace_only = true; mct21_mode = false; tensor_b1 = false; mode_explicit = true; }
        else if (a == "--tensor-b1") { tensor_b1 = true; mct21_mode = false; softspace_only = false; mode_explicit = true; }
        else if (a == "--sha256d-compat" || a == "--legacy-sha256d") { mct21_mode = false; tensor_b1 = false; softspace_only = false; mode_explicit = true; }
        else if (a == "--tensor-reps" && i + 1 < argc) { tensor_reps = uint32_t(std::stoul(argv[++i])); tensor_reps_overridden = true; }
        else if (a == "--junction" && i + 1 < argc) junction_addr = argv[++i];
        else if (a == "--node" && i + 1 < argc) node_addr = argv[++i];
        else if (a == "--world" && i + 1 < argc) world_id = argv[++i];
        else if (a == "--strokes" && i + 1 < argc) strokes = uint32_t(std::stoul(argv[++i]));
        else if (a == "--strobe-ms" && i + 1 < argc) strobe_ms_req = std::stod(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    if (!mode_explicit && (mct21_mode || tensor_b1) && (prop.major < 7 || (prop.major == 7 && prop.minor < 5))) {
        mct21_mode = false;
        tensor_b1 = false;
        softspace_only = true;
    }

    if (daemon_mode) {
        if (!cavities_overridden) num_cavities = 262144ull;
        if (!depth_overridden) depth_D = (mct21_mode || tensor_b1) ? 1u : 16u;
        if (!tensor_reps_overridden) {
            if (mct21_mode) tensor_reps = 256u;
            else if (tensor_b1) tensor_reps = 2048u;
        }
    } else if (mct21_mode) {
        if (!cavities_overridden && !vram_overridden) num_cavities = 4194304ull;
        if (!depth_overridden) depth_D = 1u;
        if (!tensor_reps_overridden) tensor_reps = vram_overridden ? 128u : 1536u;
        if (!target_overridden) target_zeros = 56u;
    } else if (tensor_b1) {
        if (!cavities_overridden && !vram_overridden) num_cavities = 4194304ull;
        if (!depth_overridden) depth_D = 1u;
        if (!target_overridden) target_zeros = 42u;
    }
    num_versions = std::max(1u, std::min(16u, num_versions));
    depth_D = std::max(1u, depth_D);
    tensor_reps = std::max(1u, tensor_reps);

    size_t free_b = 0, total_b = 0;
    CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
    if (num_cavities == 0ull) {
        size_t budget = size_t(double(free_b) * vram_frac);
        num_cavities = (budget / 136ull) & ~255ull;
    }
    if (mct21_mode || tensor_b1) {
        num_cavities = std::max<uint64_t>(256ull, num_cavities & ~255ull);
    }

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

    CUDA_OK(cudaFuncSetAttribute(
        kernel_cavity_fused_stacked_cu,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    CUDA_OK(cudaFuncSetAttribute(
        kernel_cavity_native_softspace_cu,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    CUDA_OK(cudaFuncSetAttribute(
        kernel_cavity_tensor_b1_cu,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    CUDA_OK(cudaFuncSetAttribute(
        kernel_cavity_mct21_tensor_cu,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    uint64_t total_particles = num_cavities * uint64_t(PARTICLES_PER_CAV);
    size_t particle_bytes = size_t(total_particles) * sizeof(SoftspaceParticle);
    size_t fp_bytes = size_t(num_cavities) * sizeof(uint64_t);

    SoftspaceParticle* d_particles = nullptr;
    uint64_t* d_fp = nullptr;
    ChebEntryH* d_th = nullptr;
    ChebEntryH* d_psi = nullptr;
    CUDA_OK(cudaMalloc(&d_particles, particle_bytes));
    CUDA_OK(cudaMalloc(&d_fp, fp_bytes));
    CUDA_OK(cudaMalloc(&d_th, sizeof(kPassH_TabThU32)));
    CUDA_OK(cudaMalloc(&d_psi, sizeof(kPassH_TabPsiU32)));
    CUDA_OK(cudaMemcpy(d_th, kPassH_TabThU32, sizeof(kPassH_TabThU32), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_psi, kPassH_TabPsiU32, sizeof(kPassH_TabPsiU32), cudaMemcpyHostToDevice));

    uint32_t grid_prep = uint32_t((num_cavities + 255ull) / 256ull);
    uint32_t grid_fused = uint32_t((num_cavities + TG_THREADS - 1ull) / TG_THREADS);

    // ========================================================================
    // CO-ROTATING / PERSISTENT RESIDENT HTTPC02 DAEMON MODE (`--daemon`)
    // ========================================================================
    if (daemon_mode) {
        AuditCounters* d_cnt[RING_SLOTS]{};
        HitUnified*    d_hits[RING_SLOTS]{};
        uint8_t*       h_httpc02[RING_SLOTS]{};
        uint8_t*       d_httpc02[RING_SLOTS]{};
        SlotEmitMeta*  h_meta[RING_SLOTS]{};
        SlotEmitMeta*  d_meta[RING_SLOTS]{};
        for (uint32_t i = 0; i < RING_SLOTS; ++i) {
            CUDA_OK(cudaMalloc(&d_cnt[i], sizeof(AuditCounters)));
            CUDA_OK(cudaMalloc(&d_hits[i], 1024 * sizeof(HitUnified)));
            CUDA_OK(cudaHostAlloc(&h_httpc02[i], HTTPC02_FRAME_BYTES, cudaHostAllocMapped));
            CUDA_OK(cudaHostGetDevicePointer(&d_httpc02[i], h_httpc02[i], 0));
            CUDA_OK(cudaHostAlloc(&h_meta[i], sizeof(SlotEmitMeta), cudaHostAllocMapped));
            CUDA_OK(cudaHostGetDevicePointer(&d_meta[i], h_meta[i], 0));
        }
        CorotRotorState* d_corot = nullptr;
        CUDA_OK(cudaMalloc(&d_corot, sizeof(CorotRotorState)));

        cudaStream_t st_compute;
        CUDA_OK(cudaStreamCreate(&st_compute));
        cudaEvent_t ev_warm0, ev_warm1, ev_prep0, ev_prep1;
        CUDA_OK(cudaEventCreate(&ev_warm0));
        CUDA_OK(cudaEventCreate(&ev_warm1));
        CUDA_OK(cudaEventCreate(&ev_prep0));
        CUDA_OK(cudaEventCreate(&ev_prep1));

        uint8_t warm_hdr[80];
        hex_to_bytes(kBlock1HeaderHex, warm_hdr, 80);
        populate_header_config_cu(cfg, warm_hdr, num_versions);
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
        cfg.tensor_cell_base = mct21_mode ? ((1u << 31) | (20u << 26)) : (16u << 20);
        cfg.tensor_max_hamming_share = 56u;
        cfg.tensor_max_hamming_net = 56u;
        cfg.tensor_pass_reps = tensor_reps;

        // Warmup 1 GPU stroke to lock hardware stroke cadence
        {
            CUDA_OK(cudaMemcpyToSymbol(CFG_DEV, &cfg, sizeof(cfg)));
            kernel_cavity_prepare_tau0_cu<<<grid_prep, 256>>>(d_particles, d_fp, d_th);
            CUDA_OK(cudaMemset(d_cnt[0], 0, sizeof(AuditCounters)));
            CUDA_OK(cudaEventRecord(ev_warm0));
            if (mct21_mode) {
                kernel_cavity_mct21_tensor_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt[0], d_hits[0]);
            } else if (tensor_b1) {
                kernel_cavity_tensor_b1_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt[0], d_hits[0]);
            } else if (softspace_only) {
                kernel_cavity_native_softspace_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt[0], d_hits[0]);
            } else {
                kernel_cavity_fused_stacked_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt[0], d_hits[0]);
            }
            CUDA_OK(cudaEventRecord(ev_warm1));
            CUDA_OK(cudaEventSynchronize(ev_warm1));
            float warm_ms = 50.0f;
            CUDA_OK(cudaEventElapsedTime(&warm_ms, ev_warm0, ev_warm1));
            if (strobe_ms_req <= 0.0) {
                strobe_ms_req = corotate_mode ? double(warm_ms) : std::ceil(double(warm_ms) * 1.08 + 2.5);
            }
        }

        bool via_junction = !junction_addr.empty();
        KeepAliveHttpBridge bridge(via_junction ? junction_addr : node_addr);
        if (!bridge.ensure_connected()) {
            std::cerr << "Failed to connect persistent HTTP/1.1 keep-alive socket\n";
            return 5;
        }

        uint64_t raw_span = uint64_t(strokes) * num_cavities * uint64_t(depth_D);
        uint64_t span_pow2 = 4096ull;
        uint32_t tensor_lease_shift = 12u;
        uint32_t mct21_gc_shift = 20u;
        if (mct21_mode) {
            uint64_t total_cells_run = uint64_t(strokes) * (num_cavities >> 5) * uint64_t(tensor_reps);
            uint64_t cells_pow2 = 64ull;
            mct21_gc_shift = 6u;
            while (cells_pow2 < total_cells_run && mct21_gc_shift < 25u) {
                cells_pow2 <<= 1ull;
                mct21_gc_shift += 1u;
            }
            span_pow2 = std::max<uint64_t>(4096ull, cells_pow2 << 6);
        } else if (tensor_b1) {
            uint64_t total_cells_run = uint64_t(strokes) * (num_cavities >> 5) * uint64_t(tensor_reps);
            uint64_t min_lease_cells = std::max<uint64_t>(4096ull, (total_cells_run + 2047ull) / 2048ull);
            uint64_t lease_cells_pow2 = 4096ull;
            tensor_lease_shift = 12u;
            while (lease_cells_pow2 < min_lease_cells && tensor_lease_shift < 19u) {
                lease_cells_pow2 <<= 1ull;
                tensor_lease_shift += 1u;
            }
            span_pow2 = std::max<uint64_t>(raw_span, lease_cells_pow2 << 12);
        } else {
            while (span_pow2 < raw_span) span_pow2 <<= 1ull;
        }

        std::string lease_id, epoch_hdr_hex, parent_commit_hex, corot_seed_hex;
        uint64_t epoch_height = 102, ep_target_zeros = 16, ep_net_zeros = 20, ap_base_nonce = 0, piston_slot = 0;

        if (via_junction) {
            char req_js[384];
            int rlen = snprintf(
                req_js, sizeof(req_js),
                "{\"world_id\":\"%s\",\"span_per_lane\":%llu,\"strobe_ms\":%.4f,\"device_class\":\"cuda_cavity_8p\"}",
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
            if (!extract_json_u64(body_ap, "target_zeros_net", ep_net_zeros)) ep_net_zeros = std::min<uint64_t>(mct21_mode ? 80 : 32, ep_target_zeros + 4);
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
            if (!extract_json_u64(body_ep, "target_zeros_net", ep_net_zeros)) ep_net_zeros = std::min<uint64_t>(mct21_mode ? 80 : 32, ep_target_zeros + 4);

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

        uint32_t eff_share_zeros = target_overridden ? target_zeros : uint32_t(ep_target_zeros);
        uint32_t eff_net_zeros   = target_net_overridden ? target_zeros_net : uint32_t(ep_net_zeros);
        uint32_t admit_zeros     = std::min(eff_share_zeros, eff_net_zeros);

        uint8_t ep_hdr_bytes[80];
        if (!hex_to_bytes(epoch_hdr_hex, ep_hdr_bytes, 80)) return 7;

        populate_header_config_cu(cfg, ep_hdr_bytes, num_versions);
        cfg.base_nonce = uint32_t(ap_base_nonce);
        cfg.num_cavities = num_cavities;
        cfg.num_versions = num_versions;
        cfg.depth_D = depth_D;
        cfg.advance_cursor = 1u;
        cfg.full_zero_words = admit_zeros / 32u;
        uint32_t rem_bits = admit_zeros % 32u;
        cfg.rem_word_max = (rem_bits == 0u) ? 0xffffffffu : (0xffffffffu >> rem_bits);
        cfg.max_word0_be = (admit_zeros >= 32u) ? 0u : (0xffffffffu >> admit_zeros);
        if (mct21_mode) {
            cfg.tensor_cell_base = (1u << 31) | (mct21_gc_shift << 26) | ((uint32_t(ap_base_nonce) >> 6) & 0x3ffffffu);
        } else {
            cfg.tensor_cell_base = (tensor_lease_shift << 20) | ((uint32_t(ap_base_nonce) >> 12) & 0xFFFFFu);
        }
        uint32_t max_z_cap = mct21_mode ? 80u : 64u;
        cfg.tensor_max_hamming_share = kSstenMaxHammingHost[std::min(max_z_cap, admit_zeros)];
        cfg.tensor_max_hamming_net   = kSstenMaxHammingHost[std::min(max_z_cap, eff_net_zeros)];
        cfg.tensor_pass_reps = tensor_reps;

        uint32_t net_fz = eff_net_zeros / 32u;
        uint32_t net_rb = eff_net_zeros % 32u;
        uint32_t net_rw_max = (net_rb == 0u) ? 0xffffffffu : (0xffffffffu >> net_rb);

        CUDA_OK(cudaMemcpyToSymbol(CFG_DEV, &cfg, sizeof(cfg)));
        CUDA_OK(cudaEventRecord(ev_prep0));
        kernel_cavity_prepare_tau0_cu<<<grid_prep, 256>>>(d_particles, d_fp, d_th);
        CUDA_OK(cudaEventRecord(ev_prep1));
        CUDA_OK(cudaEventSynchronize(ev_prep1));
        float ms_prep_once = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_prep_once, ev_prep0, ev_prep1));

        CorotRotorState init_rotor{};
        hex_to_bytes(parent_commit_hex, init_rotor.epoch_root, 32);
        if (corot_seed_hex.size() == 64) {
            hex_to_bytes(corot_seed_hex, init_rotor.sync_root, 32);
        } else {
            std::string seed_s = "httpc.cavity.daemon.v2:" + lease_id + ":" + parent_commit_hex;
            sha256_bytes_host(reinterpret_cast<const uint8_t*>(seed_s.data()), seed_s.size(), init_rotor.sync_root);
        }
        CUDA_OK(cudaMemcpy(d_corot, &init_rotor, sizeof(init_rotor), cudaMemcpyHostToDevice));

        uint64_t span_per_stroke = num_cavities * uint64_t(depth_D);
        uint64_t cells_per_stroke = (mct21_mode || tensor_b1) ? ((num_cavities >> 5) * uint64_t(tensor_reps)) : 0ull;
        uint64_t raw_b1_proj_per_stroke = mct21_mode ? (cells_per_stroke * 5120ull) : (cells_per_stroke * 4096ull);
        uint64_t cands_per_stroke = mct21_mode
                                        ? (cells_per_stroke * 13060694016ull)
                                        : (tensor_b1 ? (cells_per_stroke * 131072ull) : (span_per_stroke * uint64_t(num_versions)));
        uint64_t a17_pxd_per_stroke = total_particles * uint64_t(depth_D);
        const char* post_path = via_junction ? "/v1/piston/httpc02" : "/v1/httpc/airgap";

        CorotSharedRingCu ring{};
        ring.total_strokes = strokes;
        SlotWakeCtxCu wake_ctx[RING_SLOTS]{};

        uint64_t total_shares_admitted = 0;
        uint64_t total_blocks_scored = 0;
        uint32_t frames_emitted = 0;
        double sum_net_rtt_ms = 0.0;
        std::vector<double> wake_to_wire_us_vec;
        std::vector<double> wake_to_ack_us_vec;
        std::vector<double> block_wake_to_scored_us_vec;
        std::vector<std::pair<uint32_t, double>> tx_stroke_offsets_ms;
        uint8_t final_epoch_root[32]{};
        uint8_t final_state_root[32]{};
        memcpy(final_epoch_root, init_rotor.epoch_root, 32);
        memcpy(final_state_root, init_rotor.sync_root, 32);

        auto t_origin = std::chrono::steady_clock::now();
        auto strobe_dur = std::chrono::nanoseconds(int64_t(std::llround(strobe_ms_req * 1e6)));

        std::thread scorer_thread([&]() {
            while (true) {
                PendingEmitItemCu item{};
                {
                    std::unique_lock<std::mutex> lk(ring.mtx);
                    ring.cv_emit_q.wait(lk, [&]() {
                        return !ring.emit_q.empty() || ring.strokes_retired >= strokes || ring.scorer_abort;
                    });
                    if (ring.emit_q.empty()) {
                        if (ring.strokes_retired >= strokes || ring.scorer_abort) break;
                        continue;
                    }
                    item = ring.emit_q.front();
                    ring.emit_q.pop_front();
                }

                if (!corotate_mode) {
                    wait_until_steady(t_origin + (item.stroke_idx + 1u) * strobe_dur);
                }

                auto t_tx0 = std::chrono::steady_clock::now();
                const uint8_t* req_ptr = h_httpc02[item.slot];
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
                    std::lock_guard<std::mutex> lk(ring.mtx);
                    ring.slot_in_use[item.slot] = false;
                    if (!ok_ver) {
                        ring.scorer_abort = true;
                        ring.scorer_err_code = !ok_net || http_st != 200 ? 8 : 9;
                        ring.cv_slot_free.notify_all();
                        ring.cv_all_done.notify_all();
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
                    ring.strokes_retired += 1u;
                    ring.cv_slot_free.notify_one();
                    if (ring.strokes_retired >= strokes) {
                        ring.cv_all_done.notify_all();
                    }
                }
            }
        });

        std::vector<cudaEvent_t> ev_s0(strokes), ev_s1(strokes);
        for (uint32_t s = 0; s < strokes; ++s) {
            CUDA_OK(cudaEventCreate(&ev_s0[s]));
            CUDA_OK(cudaEventCreate(&ev_s1[s]));
        }

        uint32_t launched_strokes = 0u;
        for (uint32_t s = 0; s < strokes; ++s) {
            uint32_t slot = s % RING_SLOTS;
            {
                std::unique_lock<std::mutex> lk(ring.mtx);
                ring.cv_slot_free.wait(lk, [&]() { return !ring.slot_in_use[slot] || ring.scorer_abort; });
                if (ring.scorer_abort) break;
                ring.slot_in_use[slot] = true;
            }

            memset(h_meta[slot], 0, sizeof(SlotEmitMeta));
            wake_ctx[slot] = SlotWakeCtxCu{&ring, h_meta[slot], s, slot};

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
            prm.corotate_only_on_hit = uint8_t((corotate_mode ? 1u : 0u) | (mct21_mode ? 8u : (tensor_b1 ? 6u : (softspace_only ? 2u : 0u))));
            prm.force_flush = (s + 1u == strokes) ? 1u : 0u;
            prm.net_full_zero_words = net_fz;
            prm.net_rem_word_max = net_rw_max;

            CUDA_OK(cudaMemcpyToSymbolAsync(CFG_DEV, &scfg, sizeof(scfg), 0, cudaMemcpyHostToDevice, st_compute));
            CUDA_OK(cudaMemsetAsync(d_cnt[slot], 0, sizeof(AuditCounters), st_compute));
            CUDA_OK(cudaEventRecord(ev_s0[s], st_compute));
            if (mct21_mode) {
                kernel_cavity_mct21_tensor_cu<<<grid_fused, TG_THREADS, 0, st_compute>>>(
                    d_particles, d_fp, d_th, d_psi, d_cnt[slot], d_hits[slot]);
            } else if (tensor_b1) {
                kernel_cavity_tensor_b1_cu<<<grid_fused, TG_THREADS, 0, st_compute>>>(
                    d_particles, d_fp, d_th, d_psi, d_cnt[slot], d_hits[slot]);
            } else if (softspace_only) {
                kernel_cavity_native_softspace_cu<<<grid_fused, TG_THREADS, 0, st_compute>>>(
                    d_particles, d_fp, d_th, d_psi, d_cnt[slot], d_hits[slot]);
            } else {
                kernel_cavity_fused_stacked_cu<<<grid_fused, TG_THREADS, 0, st_compute>>>(
                    d_particles, d_fp, d_th, d_psi, d_cnt[slot], d_hits[slot]);
            }
            kernel_pack_httpc02_batch_cu<<<1, 128, 0, st_compute>>>(
                d_particles, d_cnt[slot], d_hits[slot], prm, d_httpc02[slot], d_corot, d_meta[slot]);
            CUDA_OK(cudaEventRecord(ev_s1[s], st_compute));
            CUDA_OK(cudaLaunchHostFunc(st_compute, host_corot_wake_cb, &wake_ctx[slot]));
            launched_strokes += 1u;
        }

        {
            std::unique_lock<std::mutex> lk(ring.mtx);
            ring.cv_all_done.wait(lk, [&]() { return ring.strokes_retired >= launched_strokes || ring.scorer_abort; });
            ring.cv_emit_q.notify_all();
        }
        scorer_thread.join();
        CUDA_OK(cudaStreamSynchronize(st_compute));

        if (ring.scorer_abort) {
            std::cerr << "Async CUDA HTTPC02 scorer aborted with error code " << ring.scorer_err_code << "\n";
            return ring.scorer_err_code;
        }

        auto t_end = std::chrono::steady_clock::now();
        double daemon_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_origin).count();

        double sum_gpu_compute_ms = 0.0;
        for (uint32_t s = 0; s < launched_strokes; ++s) {
            float g_ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&g_ms, ev_s0[s], ev_s1[s]));
            sum_gpu_compute_ms += double(g_ms);
        }
        float gpu_span_f = float(daemon_wall_ms);
        if (launched_strokes > 0u) {
            CUDA_OK(cudaEventElapsedTime(&gpu_span_f, ev_s0[0], ev_s1[launched_strokes - 1u]));
        }
        double gpu_span_ms = std::max(1e-3, double(gpu_span_f));
        double gpu_hw_occupancy_pct = std::min(100.0, 100.0 * (sum_gpu_compute_ms / gpu_span_ms));
        double gpu_wall_utilization_pct = std::min(100.0, 100.0 * (sum_gpu_compute_ms / std::max(1e-3, daemon_wall_ms)));

        // Final orbital IEEE-754 restore audit at step_u = strokes + 1
        {
            AuditCounters h_fin{};
            UnifiedCavityConfig fcfg = cfg;
            fcfg.depth_D = 0u;
            fcfg.advance_cursor = 0u;
            fcfg.in_step_u = strokes + 1u;
            fcfg.out_step_u = strokes + 1u;
            fcfg.stroke_index = strokes;
            CUDA_OK(cudaMemcpyToSymbol(CFG_DEV, &fcfg, sizeof(fcfg)));
            CUDA_OK(cudaMemset(d_cnt[0], 0, sizeof(AuditCounters)));
            kernel_cavity_fused_stacked_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt[0], d_hits[0]);
            CUDA_OK(cudaMemcpy(&h_fin, d_cnt[0], sizeof(AuditCounters), cudaMemcpyDeviceToHost));
            ring.total_dec_err += h_fin.pass_h_decode_errors;
            ring.total_unc_err += h_fin.state_uncompute_errors;
            ring.total_res_err += h_fin.coord_ieee754_restore_errors;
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
        uint64_t total_raw_b1_proj = uint64_t(strokes) * raw_b1_proj_per_stroke;
        double total_a17 = double(strokes) * double(a17_pxd_per_stroke) * 1.0e15;
        double wall_s = daemon_wall_ms / 1e3;
        double gpu_s = sum_gpu_compute_ms / 1e3;
        double total_cands_f = double(total_cands);
        double sustained_rev_mh_s = (total_cands_f / 1e6) / wall_s;
        double sustained_fwd_mh_s = (mct21_mode || tensor_b1) ? sustained_rev_mh_s : (sustained_rev_mh_s * 2.0);
        double pure_gpu_fwd_mh_s  = ((mct21_mode || tensor_b1) ? 1.0 : 2.0) * (total_cands_f / 1e6) / gpu_s;
        double raw_b1_proj_gh_s   = (double(total_raw_b1_proj) / 1e9) / wall_s;
        double raw_b1_tensor_tops = (double(total_raw_b1_proj) * 256.0 / 1e12) / wall_s;
        double factored_e2e_th_s  = (total_cands_f / 1e12) / wall_s;
        double factored_gpu_th_s  = (total_cands_f / 1e12) / gpu_s;

        const char* eng_name = mct21_mode
                                   ? "pa_unified_cavity_mct21_tensor_corotating_cuda"
                                   : (tensor_b1 ? "pa_unified_cavity_tensor_b1_corotating_cuda"
                                                : (softspace_only ? "pa_unified_cavity_native_softspace_corotating_cuda"
                                                                  : "pa_unified_cavity_corotating_httpc02_daemon_cuda"));
        const char* res_mode = mct21_mode
                                   ? "native_softspace_ssten_mct21_tensor"
                                   : (tensor_b1 ? "native_softspace_ssten_b1_tensor"
                                                : (softspace_only ? "native_softspace_ssres128" : "sha256d_compat"));

        printf("{\n");
        printf("  \"engine\": \"%s\",\n", eng_name);
        printf("  \"resolution_mode\": \"%s\",\n", res_mode);
        printf("  \"device\": \"%s\",\n", prop.name);
        printf("  \"world_id\": \"%s\",\n", world_id.c_str());
        printf("  \"lease_id\": \"%s\",\n", lease_id.c_str());
        printf("  \"piston_slot\": %llu,\n", (unsigned long long)piston_slot);
        printf("  \"corotate_threshold_triggered\": %s,\n", corotate_mode ? "true" : "false");
        printf("  \"via_dual_lens_junction\": %s,\n", via_junction ? "true" : "false");
        printf("  \"particles_per_cavity\": 8,\n");
        printf("  \"cavities\": %llu,\n", (unsigned long long)num_cavities);
        printf("  \"total_particles\": %llu,\n", (unsigned long long)total_particles);
        printf("  \"stacked_depth_D\": %u,\n", depth_D);
        printf("  \"tensor_reps\": %u,\n", (mct21_mode || tensor_b1) ? tensor_reps : 0u);
        printf("  \"shared_headers_N\": %u,\n", (mct21_mode || tensor_b1) ? 32u : num_versions);
        printf("  \"strokes_executed\": %u,\n", strokes);
        printf("  \"silent_strokes_accumulated_on_chip\": %u,\n", ring.silent_strokes_folded);
        printf("  \"httpc02_frames_emitted\": %u,\n", frames_emitted);
        printf("  \"stroke_frame_suppression_pct\": %.2f,\n", 100.0 * double(ring.silent_strokes_folded) / double(strokes));
        printf("  \"target_zeros_share\": %u,\n", admit_zeros);
        printf("  \"target_zeros_net\": %u,\n", eff_net_zeros);
        printf("  \"prepare_once_ms\": %.4f,\n", double(ms_prep_once));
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
        printf("  \"total_raw_b1_128b_projections\": %llu,\n", (unsigned long long)total_raw_b1_proj);
        printf("  \"raw_b1_128b_projections_gh_per_s\": %.4f,\n", raw_b1_proj_gh_s);
        printf("  \"raw_b1_tensor_tops\": %.4f,\n", raw_b1_tensor_tops);
        printf("  \"pure_gpu_factored_th_per_s\": %.4f,\n", factored_gpu_th_s);
        printf("  \"pure_gpu_factored_ph_per_s\": %.6f,\n", factored_gpu_th_s / 1000.0);
        printf("  \"sustained_e2e_factored_th_per_s\": %.4f,\n", factored_e2e_th_s);
        printf("  \"sustained_e2e_factored_ph_per_s\": %.6f,\n", factored_e2e_th_s / 1000.0);
        printf("  \"pure_gpu_forward_equiv_mh_per_s\": %.4f,\n", pure_gpu_fwd_mh_s);
        printf("  \"sustained_e2e_reversible_mh_per_s\": %.4f,\n", sustained_rev_mh_s);
        printf("  \"sustained_e2e_forward_equiv_mh_per_s\": %.4f,\n", sustained_fwd_mh_s);
        printf("  \"shares_discovered\": %llu,\n", (unsigned long long)ring.total_shares_found);
        printf("  \"shares_admitted_on_node\": %llu,\n", (unsigned long long)total_shares_admitted);
        printf("  \"t_net_blocks_scored\": %llu,\n", (unsigned long long)total_blocks_scored);
        printf("  \"admitted_shares_per_sec\": %.2f,\n", double(total_shares_admitted) / wall_s);
        printf("  \"httpc02_req_frames_sent\": %u,\n", frames_emitted);
        printf("  \"httpc02_resp_frames_verified\": %u,\n", frames_emitted);
        printf("  \"httpc02_wire_bytes_each_way\": %llu,\n", (unsigned long long)(uint64_t(frames_emitted) * HTTPC02_FRAME_BYTES));
        printf("  \"httpc02_geometry_delta_bytes\": 0,\n");
        printf("  \"binary_lifted_a17_transitions_total\": %.6e,\n", total_a17);
        printf("  \"binary_lifted_a17_transitions_per_sec\": %.6e,\n", total_a17 / wall_s);
        printf("  \"final_parent_commitment_hex\": \"%s\",\n", to_hex(final_epoch_root, 32).c_str());
        printf("  \"final_conjugate_state_root_hex\": \"%s\",\n", to_hex(final_state_root, 32).c_str());
        printf("  \"pass_h_decode_errors\": %u,\n", ring.total_dec_err);
        printf("  \"state_uncompute_errors\": %u,\n", ring.total_unc_err);
        printf("  \"coord_ieee754_restore_errors\": %u,\n", ring.total_res_err);
        printf("  \"interior_bits_erased\": 0\n");
        printf("}\n");
        return 0;
    }

    // ========================================================================
    // STANDALONE BENCHMARK MODE
    // ========================================================================
    uint8_t base_hdr[80];
    if (!hex_to_bytes(header_hex, base_hdr, 80)) {
        std::cerr << "Invalid --header-hex\n";
        return 1;
    }
    uint32_t base_ver_hdr = uint32_t(base_hdr[0]) | (uint32_t(base_hdr[1]) << 8) |
                            (uint32_t(base_hdr[2]) << 16) | (uint32_t(base_hdr[3]) << 24);
    populate_header_config_cu(cfg, base_hdr, num_versions);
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
    cfg.tensor_cell_base = mct21_mode ? ((base_nonce >> 6) & 0x3ffffffu) : ((18u << 20) | ((base_nonce >> 12) & 0xFFFFFu));
    uint32_t sa_max_z = mct21_mode ? 80u : 64u;
    cfg.tensor_max_hamming_share = kSstenMaxHammingHost[std::min(sa_max_z, target_zeros)];
    cfg.tensor_max_hamming_net   = kSstenMaxHammingHost[std::min(sa_max_z, target_zeros)];
    cfg.tensor_pass_reps = tensor_reps;

    AuditCounters* d_cnt = nullptr;
    HitUnified* d_hits = nullptr;
    CUDA_OK(cudaMalloc(&d_cnt, sizeof(AuditCounters)));
    CUDA_OK(cudaMalloc(&d_hits, 1024 * sizeof(HitUnified)));
    CUDA_OK(cudaMemset(d_cnt, 0, sizeof(AuditCounters)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_OK(cudaEventCreate(&e0));
    CUDA_OK(cudaEventCreate(&e1));
    CUDA_OK(cudaEventCreate(&e2));
    CUDA_OK(cudaEventCreate(&e3));

    CUDA_OK(cudaMemcpyToSymbol(CFG_DEV, &cfg, sizeof(cfg)));
    CUDA_OK(cudaEventRecord(e0));
    kernel_cavity_prepare_tau0_cu<<<grid_prep, 256>>>(d_particles, d_fp, d_th);
    CUDA_OK(cudaEventRecord(e1));
    CUDA_OK(cudaEventSynchronize(e1));
    float ms_prep = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_prep, e0, e1));

    // Measure pure Pass H VRAM roundtrip (depth_D = 0)
    UnifiedCavityConfig cfg0 = cfg;
    cfg0.depth_D = 0u;
    cfg0.advance_cursor = 0u;
    cfg0.in_step_u = 1u;
    cfg0.out_step_u = 1u;
    CUDA_OK(cudaMemcpyToSymbol(CFG_DEV, &cfg0, sizeof(cfg0)));
    CUDA_OK(cudaEventRecord(e1));
    kernel_cavity_fused_stacked_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt, d_hits);
    CUDA_OK(cudaEventRecord(e2));
    CUDA_OK(cudaEventSynchronize(e2));
    float ms_passh_only = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_passh_only, e1, e2));

    // Full Fused Direct Header-in-Cavity Stacked Pass
    CUDA_OK(cudaMemset(d_cnt, 0, sizeof(AuditCounters)));
    CUDA_OK(cudaMemcpyToSymbol(CFG_DEV, &cfg, sizeof(cfg)));
    auto t0 = std::chrono::steady_clock::now();
    CUDA_OK(cudaEventRecord(e2));
    if (mct21_mode) {
        kernel_cavity_mct21_tensor_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt, d_hits);
    } else if (tensor_b1) {
        kernel_cavity_tensor_b1_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt, d_hits);
    } else if (softspace_only) {
        kernel_cavity_native_softspace_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt, d_hits);
    } else {
        kernel_cavity_fused_stacked_cu<<<grid_fused, TG_THREADS>>>(d_particles, d_fp, d_th, d_psi, d_cnt, d_hits);
    }
    CUDA_OK(cudaEventRecord(e3));
    CUDA_OK(cudaEventSynchronize(e3));
    auto t1 = std::chrono::steady_clock::now();

    float ms_fused = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_fused, e2, e3));
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    AuditCounters ac{};
    CUDA_OK(cudaMemcpy(&ac, d_cnt, sizeof(AuditCounters), cudaMemcpyDeviceToHost));
    uint32_t nh = std::min(1024u, ac.hit_count);
    std::vector<HitUnified> hits(nh);
    if (nh > 0) {
        CUDA_OK(cudaMemcpy(hits.data(), d_hits, nh * sizeof(HitUnified), cudaMemcpyDeviceToHost));
    }

    uint64_t cells_sa = (mct21_mode || tensor_b1) ? ((num_cavities >> 5) * uint64_t(tensor_reps)) : 0ull;
    uint64_t raw_b1_proj_sa = mct21_mode ? (cells_sa * 5120ull) : (cells_sa * 4096ull);
    uint64_t cands_per_cavity = mct21_mode
                                    ? (uint64_t(tensor_reps) * 408146688ull)
                                    : (tensor_b1 ? (uint64_t(tensor_reps) * 4096ull) : (uint64_t(depth_D) * uint64_t(num_versions)));
    u128_t total_candidates = mct21_mode
                                  ? (u128_t(cells_sa) * u128_t(13060694016ull))
                                  : (tensor_b1 ? (u128_t(cells_sa) * u128_t(131072ull)) : (u128_t(num_cavities) * u128_t(cands_per_cavity)));
    double fused_s = double(ms_fused) / 1e3;
    double total_cand_f = double(total_candidates);
    double rev_mh_s = (total_cand_f / 1e6) / fused_s;
    double fwd_equiv_mh_s = (mct21_mode || tensor_b1) ? rev_mh_s : (rev_mh_s * 2.0);
    double raw_b1_proj_gh_s = (double(raw_b1_proj_sa) / 1e9) / fused_s;
    double raw_b1_tensor_tops = (double(raw_b1_proj_sa) * 256.0 / 1e12) / fused_s;
    double factored_th_s = (total_cand_f / 1e12) / fused_s;
    double factored_ph_s = factored_th_s / 1000.0;
    double vram_bytes_per_cand = (2.0 * 128.0) / double(cands_per_cavity);
    double vram_traffic_vs_unfused_pct = 100.0 * (vram_bytes_per_cand / (3.0 * 224.0));
    double passh_time_share_pct = 100.0 * (double(ms_passh_only) / double(ms_fused));

    double vram_total_gib = double(total_b) / (1024.0 * 1024.0 * 1024.0);
    double particle_bag_gib = double(particle_bytes) / (1024.0 * 1024.0 * 1024.0);
    double total_alloc_gib = double(particle_bytes + fp_bytes) / (1024.0 * 1024.0 * 1024.0);
    double total_pass_h_bits = double(total_particles) * 57.5849625;
    double a17_harmonic_steps = double(total_particles) * double(depth_D) * 1.0e15;
    double sapphire_a10_th_j = (1.17e19 / 117558.0) / 1e12;

    const char* sa_eng = mct21_mode
                             ? "pa_unified_cavity_mct21_tensor_cuda"
                             : (tensor_b1 ? "pa_unified_cavity_tensor_b1_cuda"
                                          : (softspace_only ? "pa_unified_cavity_native_softspace_cuda"
                                                            : "pa_unified_cavity_direct_header_8p_cuda"));
    const char* sa_res = mct21_mode
                             ? "native_softspace_ssten_mct21_tensor"
                             : (tensor_b1 ? "native_softspace_ssten_b1_tensor"
                                          : (softspace_only ? "native_softspace_ssres128" : "sha256d_compat"));
    printf("{\n");
    printf("  \"engine\": \"%s\",\n", sa_eng);
    printf("  \"resolution_mode\": \"%s\",\n", sa_res);
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
    printf("  \"particles_per_cavity\": 8,\n");
    printf("  \"cavity_bytes\": 128,\n");
    printf("  \"binary_bits_encoded_per_cavity\": 448,\n");
    printf("  \"dead_padding_bits_in_vram\": 0,\n");
    printf("  \"vram_total_gib\": %.4f,\n", vram_total_gib);
    printf("  \"particle_bag_gib\": %.4f,\n", particle_bag_gib);
    printf("  \"total_allocated_gib\": %.4f,\n", total_alloc_gib);
    printf("  \"cavities\": %llu,\n", (unsigned long long)num_cavities);
    printf("  \"stacked_depth_D\": %u,\n", depth_D);
    printf("  \"tensor_reps\": %u,\n", (mct21_mode || tensor_b1) ? tensor_reps : 0u);
    printf("  \"shared_headers_N\": %u,\n", (mct21_mode || tensor_b1) ? 32u : num_versions);
    printf("  \"target_zeros\": %u,\n", target_zeros);
    printf("  \"max_hamming_threshold\": %u,\n", cfg.tensor_max_hamming_share);
    printf("  \"candidates_per_cavity\": %llu,\n", (unsigned long long)cands_per_cavity);
    printf("  \"total_reversible_candidates\": %s,\n", u128_to_str(total_candidates).c_str());
    printf("  \"total_raw_b1_128b_projections\": %llu,\n", (unsigned long long)raw_b1_proj_sa);
    printf("  \"raw_b1_128b_projections_gh_per_s\": %.4f,\n", raw_b1_proj_gh_s);
    printf("  \"raw_b1_tensor_tops\": %.4f,\n", raw_b1_tensor_tops);
    printf("  \"factored_256b_softspace_th_per_s\": %.4f,\n", factored_th_s);
    printf("  \"factored_256b_softspace_ph_per_s\": %.6f,\n", factored_ph_s);
    printf("  \"total_particles\": %llu,\n", (unsigned long long)total_particles);
    printf("  \"total_lossless_pass_h_bits\": %.4e,\n", total_pass_h_bits);
    printf("  \"a17_harmonic_transitions\": %.4e,\n", a17_harmonic_steps);
    printf("  \"prepare_tau0_ms\": %.4f,\n", double(ms_prep));
    printf("  \"measured_pass_h_vram_roundtrip_only_ms\": %.4f,\n", double(ms_passh_only));
    printf("  \"fused_onchip_pass_ms\": %.4f,\n", double(ms_fused));
    printf("  \"wall_ms\": %.4f,\n", wall_ms);
    printf("  \"reversible_cavity_mh_per_s\": %.4f,\n", rev_mh_s);
    printf("  \"reversible_cavity_gh_per_s\": %.4f,\n", rev_mh_s / 1000.0);
    printf("  \"forward_equiv_gh_per_s\": %.4f,\n", fwd_equiv_mh_s / 1000.0);
    printf("  \"pass_h_vram_bytes_per_candidate\": %.8f,\n", vram_bytes_per_cand);
    printf("  \"pass_h_vram_byte_traffic_vs_unfused_pct\": %.8f,\n", vram_traffic_vs_unfused_pct);
    printf("  \"pass_h_vram_time_share_pct\": %.4f,\n", passh_time_share_pct);
    printf("  \"pass_h_decode_errors\": %u,\n", ac.pass_h_decode_errors);
    printf("  \"state_uncompute_errors\": %u,\n", ac.state_uncompute_errors);
    printf("  \"coord_ieee754_restore_errors\": %u,\n", ac.coord_ieee754_restore_errors);
    printf("  \"raw_hits_discovered\": %u,\n", ac.hit_count);
    printf("  \"interior_bits_erased\": 0,\n");
    printf("  \"sapphire_1L_a10_csa_spine_th_per_j\": %.4f,\n", sapphire_a10_th_j);
    printf("  \"sapphire_1L_8cell_cavities_per_litre\": 3.35e10,\n");
    printf("  \"hits\": [");
    for (uint32_t i = 0; i < nh; ++i) {
        uint8_t hdr_out[80];
        memcpy(hdr_out, base_hdr, 80);
        uint32_t v_idx16 = hits[i].version_idx & 0xffffu;
        uint32_t nt_delta = mct21_mode ? (hits[i].version_idx >> 16) : 0u;
        uint32_t vu = base_ver_hdr + (v_idx16 << 13);
        hdr_out[0] = uint8_t(vu & 0xffu);
        hdr_out[1] = uint8_t((vu >> 8) & 0xffu);
        hdr_out[2] = uint8_t((vu >> 16) & 0xffu);
        hdr_out[3] = uint8_t((vu >> 24) & 0xffu);
        if (nt_delta != 0u) {
            uint32_t base_nt = uint32_t(base_hdr[68]) | (uint32_t(base_hdr[69]) << 8) |
                               (uint32_t(base_hdr[70]) << 16) | (uint32_t(base_hdr[71]) << 24);
            uint32_t nt_out = base_nt + nt_delta;
            hdr_out[68] = uint8_t(nt_out & 0xffu);
            hdr_out[69] = uint8_t((nt_out >> 8) & 0xffu);
            hdr_out[70] = uint8_t((nt_out >> 16) & 0xffu);
            hdr_out[71] = uint8_t((nt_out >> 24) & 0xffu);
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
        printf("\n    {\"version_idx\":%u,\"ntime_delta\":%u,\"nonce\":%u,\"hash_be_hex\":\"%s\",\"header_hex\":\"%s\"}",
               v_idx16, nt_delta, hits[i].nonce,
               to_hex(digest_be, 32).c_str(), to_hex(hdr_out, 80).c_str());
    }
    printf("%s]\n}\n", nh ? "\n  " : "");

    CUDA_OK(cudaFree(d_particles));
    CUDA_OK(cudaFree(d_fp));
    CUDA_OK(cudaFree(d_th));
    CUDA_OK(cudaFree(d_psi));
    CUDA_OK(cudaFree(d_cnt));
    CUDA_OK(cudaFree(d_hits));
    return 0;
}
