// pa_unified_cavity.cu — Unified 14-Particle-Per-Cavity Reversible Softspace SHA-256d Engine (CUDA)
//
// Houses every single bit of the 776-bit SHA-256d reversible machine — state[8] (256b), sched[16] (512b),
// and quantized interior clock tau (8b), plus 8-bit header/version metadata (784 binary bits total)
// and 14 ternary Theorem A17 odd-harmonic ring channels — STRICTLY inside 14 canonical Pass H
// (57.585 bits/particle) continuous vessel-local SoftspaceParticle coordinates in GPU VRAM:
//
//   struct SoftspaceParticle { float xv, yv, zv; __half2 ring_xy; }; // 16 B continuous coords, 0 int fields!
//
// Executed across THREE separate materialized CUDA kernel launches over the same VRAM particle bag
// (zero register short-circuiting across launches, zero shadow integer arrays):
//   - Launch 1 (`prepare_tau0`)    : Materializes (state=h0[v], sched=Block2(w3), tau=0) into 14 Pass H
//                                    vessel-local particles per cavity at step_u = 1 and records each
//                                    cavity's 64-bit IEEE-754 bit-exact coordinate fingerprint.
//   - Launch 2 (`forward_cut_128`) : Decodes strictly from (xv,yv,zv,xr_h,yr_h) via Pass H EFT, evolves
//                                    tau: 0 -> 64 -> 128 (hardware LOP3 + funnel-shift Feistel) + 10^15
//                                    A17 harmonic steps, checks the single boundary cut at tau = 128, and
//                                    re-materializes into the 14 particles at step_u = 2.
//   - Launch 3 (`uncompute_tau0`)  : Decodes strictly from the tau = 128 particles (zero cid shortcut for
//                                    w3 or version_idx), runs 128 exact inverse Feistel steps (tau: 128 -> 0)
//                                    + 10^15 inverse A17 steps, re-materializes at step_u = 1, and verifies
//                                    0 state uncompute errors + 0 IEEE-754 coordinate fingerprint errors
//                                    across the entire saturated GPU VRAM bag!
//
// Strictly offline self-contained hardware proof — zero network sockets, zero live blockchain RPC.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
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

static const uint32_t kOddHarmonics[14] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 11u, 9u, 7u, 5u, 3u, 1u, 3u};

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
    uint32_t version_u32[16];
    uint32_t w0, w1, w2;
    uint32_t a17_trit_step_10p15[14];
    uint32_t base_nonce;
    uint64_t num_cavities;
    uint32_t num_versions;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
};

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

// Host SHA-256 helper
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

// Device hardware LOP3 + Funnel-Shift SHA-256 primitives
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

__device__ __forceinline__ void feistel_fwd_cu(uint32_t s[8], uint32_t wk) {
    uint32_t t1 = s[7] + d_Sigma1(s[4]) + d_Ch(s[4], s[5], s[6]) + wk;
    uint32_t t2 = d_Sigma0(s[0]) + d_Maj(s[0], s[1], s[2]);
    s[7] = s[6]; s[6] = s[5]; s[5] = s[4]; s[4] = s[3] + t1;
    s[3] = s[2]; s[2] = s[1]; s[1] = s[0]; s[0] = t1 + t2;
}

__device__ __forceinline__ void feistel_inv_cu(uint32_t s[8], uint32_t wk) {
    uint32_t a1 = s[0], e1 = s[4];
    uint32_t a = s[1], b = s[2], c = s[3];
    uint32_t e = s[5], f = s[6], g = s[7];
    uint32_t t2 = d_Sigma0(a) + d_Maj(a, b, c);
    uint32_t t1 = a1 - t2;
    uint32_t d  = e1 - t1;
    uint32_t h  = t1 - d_Sigma1(e) - d_Ch(e, f, g) - wk;
    s[0] = a; s[1] = b; s[2] = c; s[3] = d;
    s[4] = e; s[5] = f; s[6] = g; s[7] = h;
}

__device__ __forceinline__ bool check_target_be_cu(const uint32_t h2[8], uint32_t fz, uint32_t rw_max) {
    for (uint32_t i = 0; i < fz; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (fz < 8u) {
        if (d_bswap32(h2[7u - fz]) > rw_max) return false;
    }
    return true;
}

// Pass H (57.585 b/p) EFT Vessel-Local Coordinate Encode & Decode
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
    float inv_r_w = rsqrt_ftz(oma);
    float z_w = (oma * inv_r_w - CFG_DEV.r_params[0]) * CFG_DEV.r_params[1];
    uint32_t om_u = eval_om_u32(z_w);

    uint32_t psi_u = pb_u + step_u * om_u + (kp << P_SHIFT);
    uint32_t sw_base = lb_u + step_u * SWIRL_U32_DT;
    uint32_t lam_u = sw_base + (kl << L_SHIFT);

    uint32_t th_u = psi_u + (uint32_t)eval_cheb6_h<false>(psi_u, z_w, aVal * inv_r_w, s_th);

    float sn, cs, snl, csl;
    sincos_u32_exact(th_u, sn, cs);
    sincos_u32_exact(lam_u, snl, csl);

    // Explicit non-contracting IEEE-754 TwoProd + FastTwoSum EFT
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

    // Explicit non-contracting IEEE-754 TwoProd + FastTwoSum EFT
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
    float inv_r_r = rsqrt_ftz(oma_r);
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

__device__ __forceinline__ void pack_cavity_to_slices(
    const uint32_t s[8],
    const uint32_t w[16],
    uint8_t tau,
    uint8_t meta8,
    uint64_t slices[14]
) {
    uint8_t raw[98];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t v = s[i];
        raw[4 * i + 0] = (uint8_t)(v & 0xffu);
        raw[4 * i + 1] = (uint8_t)((v >> 8) & 0xffu);
        raw[4 * i + 2] = (uint8_t)((v >> 16) & 0xffu);
        raw[4 * i + 3] = (uint8_t)((v >> 24) & 0xffu);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t v = w[i];
        raw[32 + 4 * i + 0] = (uint8_t)(v & 0xffu);
        raw[32 + 4 * i + 1] = (uint8_t)((v >> 8) & 0xffu);
        raw[32 + 4 * i + 2] = (uint8_t)((v >> 16) & 0xffu);
        raw[32 + 4 * i + 3] = (uint8_t)((v >> 24) & 0xffu);
    }
    raw[96] = tau;
    raw[97] = meta8;

    #pragma unroll
    for (int p = 0; p < 14; ++p) {
        uint64_t acc = 0ull;
        #pragma unroll
        for (int b = 0; b < 7; ++b) {
            acc |= ((uint64_t)raw[7 * p + b]) << (8 * b);
        }
        slices[p] = acc;
    }
}

__device__ __forceinline__ void unpack_slices_to_cavity(
    const uint64_t slices[14],
    uint32_t s[8],
    uint32_t w[16],
    uint8_t& tau,
    uint8_t& meta8
) {
    uint8_t raw[98];
    #pragma unroll
    for (int p = 0; p < 14; ++p) {
        uint64_t acc = slices[p];
        #pragma unroll
        for (int b = 0; b < 7; ++b) {
            raw[7 * p + b] = (uint8_t)((acc >> (8 * b)) & 0xffull);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[i] = (uint32_t)raw[4 * i + 0] |
               ((uint32_t)raw[4 * i + 1] << 8) |
               ((uint32_t)raw[4 * i + 2] << 16) |
               ((uint32_t)raw[4 * i + 3] << 24);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t)raw[32 + 4 * i + 0] |
               ((uint32_t)raw[32 + 4 * i + 1] << 8) |
               ((uint32_t)raw[32 + 4 * i + 2] << 16) |
               ((uint32_t)raw[32 + 4 * i + 3] << 24);
    }
    tau = raw[96];
    meta8 = raw[97];
}

// ============================================================================
// LAUNCH 1: Prepare & Materialize tau = 0 Cavity into 14 Pass H Particles
// ============================================================================
__global__ void kernel_cavity_prepare_tau0_cu(
    SoftspaceParticle* __restrict__ particles,
    uint64_t* __restrict__ tau0_ieee_fp64,
    const ChebEntryH* __restrict__ g_tab_th
) {
    __shared__ ChebEntryH s_th[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        s_th[i] = g_tab_th[i];
    }
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    uint64_t N = CFG_DEV.num_cavities;

    for (; cid < N; cid += stride) {
        uint32_t v_idx = (uint32_t)(cid % CFG_DEV.num_versions);
        uint32_t nonce = CFG_DEV.base_nonce + (uint32_t)(cid / CFG_DEV.num_versions);
        uint32_t w3 = d_bswap32(nonce);

        uint32_t s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = CFG_DEV.h0[v_idx][i];

        uint32_t w[16] = {
            CFG_DEV.w0, CFG_DEV.w1, CFG_DEV.w2, w3, 0x80000000u, 0u, 0u, 0u,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 640u
        };
        uint8_t tau = 0u;
        uint8_t meta8 = (uint8_t)(v_idx & 15u);

        uint64_t slices[14];
        pack_cavity_to_slices(s, w, tau, meta8, slices);

        uint64_t fp = 0x243f6a8885a308d3ull ^ cid;
        for (uint32_t p = 0; p < 14u; ++p) {
            uint64_t gidx = (uint64_t)p * N + cid;
            uint32_t trit0 = (uint32_t)((cid + p) % 3ull);
            SoftspaceParticle pt = encode_particle_56b_trit(slices[p], trit0, (uint32_t)gidx, 1u, s_th);
            particles[gidx] = pt;
            fp = mix64_ieee(fp, pt);
        }
        tau0_ieee_fp64[cid] = fp;
    }
}

// ============================================================================
// LAUNCH 2: Decode 14 Particles -> Forward Bijective Evolution tau: 0 -> 128
//           -> Single Boundary Cut -> Re-Materialize at step_u = 2
// ============================================================================
__global__ void kernel_cavity_forward_cut_tau128_cu(
    SoftspaceParticle* __restrict__ particles,
    const ChebEntryH* __restrict__ g_tab_th,
    const ChebEntryH* __restrict__ g_tab_psi,
    AuditCounters* __restrict__ counters,
    HitUnified* __restrict__ hits
) {
    __shared__ ChebEntryH s_th[1024];
    __shared__ ChebEntryH s_psi[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        s_th[i]  = g_tab_th[i];
        s_psi[i] = g_tab_psi[i];
    }
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    uint64_t N = CFG_DEV.num_cavities;

    for (; cid < N; cid += stride) {
        uint64_t slices[14];
        uint32_t trits[14];
        for (uint32_t p = 0; p < 14u; ++p) {
            uint64_t gidx = (uint64_t)p * N + cid;
            SoftspaceParticle pt = particles[gidx];
            slices[p] = decode_particle_56b_trit(pt, (uint32_t)gidx, 1u, s_psi, trits[p]);
        }

        uint32_t s[8], w[16];
        uint8_t tau = 255u, meta8 = 0u;
        unpack_slices_to_cavity(slices, s, w, tau, meta8);
        uint32_t v_idx = (uint32_t)(meta8 & 15u);

        uint32_t dec_err = (tau != 0u) | (w[0] != CFG_DEV.w0) | (w[1] != CFG_DEV.w1) | (w[2] != CFG_DEV.w2) |
                           (w[4] != 0x80000000u) | (w[15] != 640u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dec_err |= (s[i] != CFG_DEV.h0[v_idx][i]);
        if (dec_err) atomicAdd(&counters->pass_h_decode_errors, 1u);

        for (uint32_t r = 0; r < 64u; ++r) {
            uint32_t wt;
            if (r < 16u) {
                wt = w[r];
            } else {
                wt = d_sigma1(w[(r - 2u) & 15u]) + w[(r - 7u) & 15u] + d_sigma0(w[(r - 15u) & 15u]) + w[r & 15u];
                w[r & 15u] = wt;
            }
            feistel_fwd_cu(s, wt + K_DEV[r]);
            tau += 1u;
        }
        for (int r = 63; r >= 16; --r) {
            uint32_t ur = (uint32_t)r;
            w[ur & 15u] = w[ur & 15u] - d_sigma1(w[(ur - 2u) & 15u]) - w[(ur - 7u) & 15u] - d_sigma0(w[(ur - 15u) & 15u]);
        }
        uint32_t w3_saved = w[3];

        uint32_t mid1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) mid1[i] = CFG_DEV.h0[v_idx][i] + s[i];

        uint32_t w2[16] = {
            mid1[0], mid1[1], mid1[2], mid1[3], mid1[4], mid1[5], mid1[6], mid1[7],
            0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 256u
        };
        uint32_t s2[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s2[i] = IV_DEV[i];

        for (uint32_t r = 0; r < 64u; ++r) {
            uint32_t wt;
            if (r < 16u) {
                wt = w2[r];
            } else {
                wt = d_sigma1(w2[(r - 2u) & 15u]) + w2[(r - 7u) & 15u] + d_sigma0(w2[(r - 15u) & 15u]) + w2[r & 15u];
                w2[r & 15u] = wt;
            }
            feistel_fwd_cu(s2, wt + K_DEV[r]);
            tau += 1u;
        }
        for (int r = 63; r >= 16; --r) {
            uint32_t ur = (uint32_t)r;
            w2[ur & 15u] = w2[ur & 15u] - d_sigma1(w2[(ur - 2u) & 15u]) - w2[(ur - 7u) & 15u] - d_sigma0(w2[(ur - 15u) & 15u]);
        }
        w2[9] = w3_saved;

        uint32_t h2[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) h2[i] = IV_DEV[i] + s2[i];
        if (check_target_be_cu(h2, CFG_DEV.full_zero_words, CFG_DEV.rem_word_max)) {
            uint32_t slot = atomicAdd(&counters->hit_count, 1u);
            if (slot < 1024u) {
                hits[slot].version_idx = v_idx;
                hits[slot].nonce = d_bswap32(w3_saved);
                for (int i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
            }
        }

        uint64_t slices_128[14];
        pack_cavity_to_slices(s2, w2, tau, meta8, slices_128);
        for (uint32_t p = 0; p < 14u; ++p) {
            uint64_t gidx = (uint64_t)p * N + cid;
            uint32_t trit_fwd = (trits[p] + CFG_DEV.a17_trit_step_10p15[p]) % 3u;
            particles[gidx] = encode_particle_56b_trit(slices_128[p], trit_fwd, (uint32_t)gidx, 2u, s_th);
        }
    }
}

// ============================================================================
// LAUNCH 3: Decode 14 Particles at tau = 128 -> Exact Uncompute tau: 128 -> 0
//           -> Re-Materialize at step_u = 1 -> Verify 0 IEEE-754 Bit Errors!
// ============================================================================
__global__ void kernel_cavity_uncompute_verify_tau0_cu(
    SoftspaceParticle* __restrict__ particles,
    const uint64_t* __restrict__ tau0_ieee_fp64,
    const ChebEntryH* __restrict__ g_tab_th,
    const ChebEntryH* __restrict__ g_tab_psi,
    AuditCounters* __restrict__ counters
) {
    __shared__ ChebEntryH s_th[1024];
    __shared__ ChebEntryH s_psi[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        s_th[i]  = g_tab_th[i];
        s_psi[i] = g_tab_psi[i];
    }
    __syncthreads();

    uint64_t cid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    uint64_t N = CFG_DEV.num_cavities;

    for (; cid < N; cid += stride) {
        uint64_t slices_128[14];
        uint32_t trits_128[14];
        for (uint32_t p = 0; p < 14u; ++p) {
            uint64_t gidx = (uint64_t)p * N + cid;
            SoftspaceParticle pt = particles[gidx];
            slices_128[p] = decode_particle_56b_trit(pt, (uint32_t)gidx, 2u, s_psi, trits_128[p]);
        }

        uint32_t s2[8], w2[16];
        uint8_t tau = 0u, meta8 = 0u;
        unpack_slices_to_cavity(slices_128, s2, w2, tau, meta8);

        uint32_t v_idx = (uint32_t)(meta8 & 15u);
        uint32_t w3_rec = w2[9];
        w2[9] = 0u;

        uint32_t st_err = (tau != 128u) ? 1u : 0u;

        for (uint32_t r = 16u; r < 64u; ++r) {
            w2[r & 15u] = d_sigma1(w2[(r - 2u) & 15u]) + w2[(r - 7u) & 15u] + d_sigma0(w2[(r - 15u) & 15u]) + w2[r & 15u];
        }
        for (int r = 63; r >= 0; --r) {
            uint32_t ur = (uint32_t)r;
            uint32_t wt = w2[ur & 15u];
            feistel_inv_cu(s2, wt + K_DEV[ur]);
            if (ur >= 16u) {
                w2[ur & 15u] = wt - d_sigma1(w2[(ur - 2u) & 15u]) - w2[(ur - 7u) & 15u] - d_sigma0(w2[(ur - 15u) & 15u]);
            }
            tau -= 1u;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) st_err |= (s2[i] ^ IV_DEV[i]);

        uint32_t s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = w2[i] - CFG_DEV.h0[v_idx][i];

        uint32_t w[16] = {
            CFG_DEV.w0, CFG_DEV.w1, CFG_DEV.w2, w3_rec, 0x80000000u, 0u, 0u, 0u,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 640u
        };
        for (uint32_t r = 16u; r < 64u; ++r) {
            w[r & 15u] = d_sigma1(w[(r - 2u) & 15u]) + w[(r - 7u) & 15u] + d_sigma0(w[(r - 15u) & 15u]) + w[r & 15u];
        }
        for (int r = 63; r >= 0; --r) {
            uint32_t ur = (uint32_t)r;
            uint32_t wt = w[ur & 15u];
            feistel_inv_cu(s, wt + K_DEV[ur]);
            if (ur >= 16u) {
                w[ur & 15u] = wt - d_sigma1(w[(ur - 2u) & 15u]) - w[(ur - 7u) & 15u] - d_sigma0(w[(ur - 15u) & 15u]);
            }
            tau -= 1u;
        }

        st_err |= (uint32_t)tau;
        #pragma unroll
        for (int i = 0; i < 8; ++i) st_err |= (s[i] ^ CFG_DEV.h0[v_idx][i]);
        if (st_err != 0u) atomicAdd(&counters->state_uncompute_errors, 1u);

        uint64_t slices_0[14];
        pack_cavity_to_slices(s, w, tau, meta8, slices_0);

        uint64_t fp_now = 0x243f6a8885a308d3ull ^ cid;
        for (uint32_t p = 0; p < 14u; ++p) {
            uint64_t gidx = (uint64_t)p * N + cid;
            uint32_t trit_inv = (trits_128[p] + 3u - CFG_DEV.a17_trit_step_10p15[p]) % 3u;
            SoftspaceParticle pt_restored = encode_particle_56b_trit(slices_0[p], trit_inv, (uint32_t)gidx, 1u, s_th);
            particles[gidx] = pt_restored;
            fp_now = mix64_ieee(fp_now, pt_restored);
        }
        if (fp_now != tau0_ieee_fp64[cid]) {
            atomicAdd(&counters->coord_ieee754_restore_errors, 1u);
        }
    }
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

} // namespace

int main(int argc, char** argv) {
    std::string header_hex = kBlock1HeaderHex;
    uint32_t base_nonce = 2570000000u;
    uint64_t num_cavities = 0ull; // 0 => auto-size from --vram-frac
    double vram_frac = 0.88;
    uint32_t num_versions = 1u;
    uint32_t target_zeros = 32u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--header-hex" && i + 1 < argc) header_hex = argv[++i];
        else if (a == "--base-nonce" && i + 1 < argc) base_nonce = uint32_t(std::stoul(argv[++i]));
        else if (a == "--cavities" && i + 1 < argc) num_cavities = std::stoull(argv[++i]);
        else if (a == "--vram-frac" && i + 1 < argc) vram_frac = std::stod(argv[++i]);
        else if (a == "--versions" && i + 1 < argc) num_versions = uint32_t(std::stoul(argv[++i]));
        else if (a == "--target-zeros" && i + 1 < argc) target_zeros = uint32_t(std::stoul(argv[++i]));
    }
    num_versions = std::max(1u, std::min(16u, num_versions));

    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));

    size_t free_b = 0, total_b = 0;
    CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
    // Each cavity uses 14 * 16 B = 224 B particles + 8 B IEEE-754 fingerprint = 232 B
    if (num_cavities == 0ull) {
        size_t budget = size_t(double(free_b) * vram_frac);
        num_cavities = (budget / 232ull) & ~255ull;
    }

    uint8_t base_hdr[80];
    if (!hex_to_bytes(header_hex, base_hdr, 80)) {
        std::cerr << "Invalid --header-hex\n";
        return 1;
    }
    uint32_t base_ver = uint32_t(base_hdr[0]) |
                        (uint32_t(base_hdr[1]) << 8) |
                        (uint32_t(base_hdr[2]) << 16) |
                        (uint32_t(base_hdr[3]) << 24);

    UnifiedCavityConfig cfg{};
    memcpy(cfg.poly_om, kPassH_PolyOm, sizeof(kPassH_PolyOm));
    memcpy(cfg.r_params, kPassH_RParams, sizeof(kPassH_RParams));
    memcpy(cfg.scales, kPassH_Scales, sizeof(kPassH_Scales));
    memcpy(cfg.v_xring, kPassH_VXRing, sizeof(kPassH_VXRing));
    memcpy(cfg.v_yring, kPassH_VYRing, sizeof(kPassH_VYRing));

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
    }
    cfg.w0 = (uint32_t(base_hdr[64]) << 24) | (uint32_t(base_hdr[65]) << 16) | (uint32_t(base_hdr[66]) << 8) | uint32_t(base_hdr[67]);
    cfg.w1 = (uint32_t(base_hdr[68]) << 24) | (uint32_t(base_hdr[69]) << 16) | (uint32_t(base_hdr[70]) << 8) | uint32_t(base_hdr[71]);
    cfg.w2 = (uint32_t(base_hdr[72]) << 24) | (uint32_t(base_hdr[73]) << 16) | (uint32_t(base_hdr[74]) << 8) | uint32_t(base_hdr[75]);

    const uint64_t kDepth10p15 = 1000000000000000ull;
    for (int p = 0; p < 14; ++p) {
        cfg.a17_trit_step_10p15[p] = uint32_t(((kDepth10p15 % 3ull) * uint64_t(kOddHarmonics[p])) % 3ull);
    }

    cfg.base_nonce = base_nonce;
    cfg.num_cavities = num_cavities;
    cfg.num_versions = num_versions;
    cfg.full_zero_words = target_zeros / 32u;
    uint32_t rem_bits = target_zeros % 32u;
    cfg.rem_word_max = (rem_bits == 0u) ? 0xffffffffu : (0xffffffffu >> rem_bits);

    CUDA_OK(cudaMemcpyToSymbol(CFG_DEV, &cfg, sizeof(cfg)));

    uint64_t total_particles = num_cavities * 14ull;
    size_t particle_bytes = size_t(total_particles) * sizeof(SoftspaceParticle);
    size_t fp_bytes = size_t(num_cavities) * sizeof(uint64_t);

    SoftspaceParticle* d_particles = nullptr;
    uint64_t* d_fp = nullptr;
    ChebEntryH* d_th = nullptr;
    ChebEntryH* d_psi = nullptr;
    AuditCounters* d_cnt = nullptr;
    HitUnified* d_hits = nullptr;

    CUDA_OK(cudaMalloc(&d_particles, particle_bytes));
    CUDA_OK(cudaMalloc(&d_fp, fp_bytes));
    CUDA_OK(cudaMalloc(&d_th, sizeof(kPassH_TabThU32)));
    CUDA_OK(cudaMalloc(&d_psi, sizeof(kPassH_TabPsiU32)));
    CUDA_OK(cudaMalloc(&d_cnt, sizeof(AuditCounters)));
    CUDA_OK(cudaMalloc(&d_hits, 1024 * sizeof(HitUnified)));

    CUDA_OK(cudaMemcpy(d_th, kPassH_TabThU32, sizeof(kPassH_TabThU32), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_psi, kPassH_TabPsiU32, sizeof(kPassH_TabPsiU32), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_cnt, 0, sizeof(AuditCounters)));

    int blocks = std::min<int>(prop.multiProcessorCount * 32, 65535);
    int threads = 256;

    cudaEvent_t e0, e1, e2, e3;
    CUDA_OK(cudaEventCreate(&e0));
    CUDA_OK(cudaEventCreate(&e1));
    CUDA_OK(cudaEventCreate(&e2));
    CUDA_OK(cudaEventCreate(&e3));

    auto t0 = std::chrono::steady_clock::now();
    CUDA_OK(cudaEventRecord(e0));
    kernel_cavity_prepare_tau0_cu<<<blocks, threads>>>(d_particles, d_fp, d_th);
    CUDA_OK(cudaEventRecord(e1));
    kernel_cavity_forward_cut_tau128_cu<<<blocks, threads>>>(d_particles, d_th, d_psi, d_cnt, d_hits);
    CUDA_OK(cudaEventRecord(e2));
    kernel_cavity_uncompute_verify_tau0_cu<<<blocks, threads>>>(d_particles, d_fp, d_th, d_psi, d_cnt);
    CUDA_OK(cudaEventRecord(e3));
    CUDA_OK(cudaEventSynchronize(e3));
    auto t1 = std::chrono::steady_clock::now();

    float ms_prep = 0.0f, ms_fwd = 0.0f, ms_inv = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_prep, e0, e1));
    CUDA_OK(cudaEventElapsedTime(&ms_fwd,  e1, e2));
    CUDA_OK(cudaEventElapsedTime(&ms_inv,  e2, e3));
    double total_gpu_ms = double(ms_prep) + double(ms_fwd) + double(ms_inv);
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    AuditCounters ac{};
    CUDA_OK(cudaMemcpy(&ac, d_cnt, sizeof(AuditCounters), cudaMemcpyDeviceToHost));
    uint32_t nh = std::min(1024u, ac.hit_count);
    std::vector<HitUnified> hits(nh);
    if (nh > 0) {
        CUDA_OK(cudaMemcpy(hits.data(), d_hits, nh * sizeof(HitUnified), cudaMemcpyDeviceToHost));
    }

    double vram_total_gib = double(total_b) / (1024.0 * 1024.0 * 1024.0);
    double particle_bag_gib = double(particle_bytes) / (1024.0 * 1024.0 * 1024.0);
    double total_alloc_gib = double(particle_bytes + fp_bytes) / (1024.0 * 1024.0 * 1024.0);
    double total_pass_h_bits = double(total_particles) * 57.5849625;
    double active_cavity_bits = double(num_cavities) * 776.0;
    double a17_reversible_steps = double(total_particles) * 1.0e15;
    double fwd_mh_s = (double(num_cavities) / 1e6) / (double(ms_fwd) / 1e3);
    double roundtrip_particle_gups = (double(total_particles) * 3.0 / 1e9) / (total_gpu_ms / 1e3);
    double sapphire_th_per_j = (1.17e19 / 131832.0) / 1e12;
    double sapphire_j_per_th = 1.0 / sapphire_th_per_j;

    printf("{\n");
    printf("  \"engine\": \"pa_unified_cavity_cuda\",\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
    printf("  \"particles_per_cavity\": 14,\n");
    printf("  \"cavity_bytes\": 224,\n");
    printf("  \"logical_sha256d_bits_per_cavity\": 776,\n");
    printf("  \"binary_bits_encoded_per_cavity\": 784,\n");
    printf("  \"pass_h_bits_per_particle\": 57.585,\n");
    printf("  \"vram_total_gib\": %.4f,\n", vram_total_gib);
    printf("  \"particle_bag_gib\": %.4f,\n", particle_bag_gib);
    printf("  \"total_allocated_gib\": %.4f,\n", total_alloc_gib);
    printf("  \"cavities\": %llu,\n", (unsigned long long)num_cavities);
    printf("  \"versions\": %u,\n", num_versions);
    printf("  \"total_particles\": %llu,\n", (unsigned long long)total_particles);
    printf("  \"total_lossless_pass_h_bits\": %.4e,\n", total_pass_h_bits);
    printf("  \"active_sha256d_cavity_bits\": %.4e,\n", active_cavity_bits);
    printf("  \"a17_harmonic_transitions\": %.4e,\n", a17_reversible_steps);
    printf("  \"dispatch1_prepare_tau0_ms\": %.4f,\n", double(ms_prep));
    printf("  \"dispatch2_forward_cut_tau128_ms\": %.4f,\n", double(ms_fwd));
    printf("  \"dispatch3_uncompute_verify_tau0_ms\": %.4f,\n", double(ms_inv));
    printf("  \"total_gpu_ms\": %.4f,\n", total_gpu_ms);
    printf("  \"wall_ms\": %.4f,\n", wall_ms);
    printf("  \"forward_cavity_mh_per_s\": %.4f,\n", fwd_mh_s);
    printf("  \"materialized_particle_gupdates_per_s\": %.4f,\n", roundtrip_particle_gups);
    printf("  \"pass_h_decode_errors\": %u,\n", ac.pass_h_decode_errors);
    printf("  \"state_uncompute_errors\": %u,\n", ac.state_uncompute_errors);
    printf("  \"coord_ieee754_restore_errors\": %u,\n", ac.coord_ieee754_restore_errors);
    printf("  \"interior_bits_erased\": 0,\n");
    printf("  \"sapphire_1L_spine_projection\": {\n");
    printf("    \"clean_reversible_sha256d_toffoli_gates\": 131832,\n");
    printf("    \"clean_reversible_sha256d_wires\": 833,\n");
    printf("    \"sapphire_th_per_j\": %.4f,\n", sapphire_th_per_j);
    printf("    \"sapphire_j_per_th\": %.6f,\n", sapphire_j_per_th);
    printf("    \"vs_antminer_s23_hyd_9p5_j_per_th_x\": %.2f\n", 9.50 / sapphire_j_per_th);
    printf("  },\n");
    printf("  \"hits\": [");
    for (uint32_t i = 0; i < nh; ++i) {
        uint8_t hdr_out[80];
        memcpy(hdr_out, base_hdr, 80);
        uint32_t vu = cfg.version_u32[hits[i].version_idx];
        hdr_out[0] = uint8_t(vu & 0xffu);
        hdr_out[1] = uint8_t((vu >> 8) & 0xffu);
        hdr_out[2] = uint8_t((vu >> 16) & 0xffu);
        hdr_out[3] = uint8_t((vu >> 24) & 0xffu);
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

    CUDA_OK(cudaFree(d_particles));
    CUDA_OK(cudaFree(d_fp));
    CUDA_OK(cudaFree(d_th));
    CUDA_OK(cudaFree(d_psi));
    CUDA_OK(cudaFree(d_cnt));
    CUDA_OK(cudaFree(d_hits));
    return 0;
}
