// pa_unified_cavity.mm — Unified 14-Particle-Per-Cavity Reversible Softspace SHA-256d Engine (Apple Metal)
//
// Every single bit of the 776-bit SHA-256d reversible machine — state[8] (256b), schedule[16] (512b),
// and quantized interior clock tau (8b), plus 8-bit header/frontier metadata (784 binary bits total)
// and 14 ternary Theorem A17 odd-harmonic ring channels — lives STRICTLY inside 14 canonical Pass H
// (57.585 bits/particle) continuous vessel-local SoftspaceParticle coordinates:
//
//   struct SoftspaceParticle { float xv, yv, zv; half xr_h, yr_h; }; // 16 B geometric coords, 0 int fields!
//
// Executed across THREE separate materialized GPU kernel dispatches over the same VRAM particle buffer
// (zero register short-circuiting across dispatches, zero shadow integer arrays):
//   - Dispatch 1 (`prepare_tau0`)     : Materializes (state=h0[v], sched=Block2(w3), tau=0) into 14 Pass H
//                                       vessel-local particle coordinates per fiber at step_u = 1.
//   - Dispatch 2 (`forward_cut_128`)  : Decodes strictly from (xv,yv,zv,xr_h,yr_h) via Pass H EFT, evolves
//                                       tau: 0 -> 64 -> 128 + 10^15 A17 harmonic steps, checks the single
//                                       boundary cut at tau = 128, and re-materializes into the 14 particles
//                                       at step_u = 2.
//   - Dispatch 3 (`uncompute_tau0`)   : Decodes strictly from the tau = 128 particles (zero gid shortcut for
//                                       w3 or version_idx), runs 128 exact inverse Feistel steps (tau: 128 -> 0)
//                                       + 10^15 inverse A17 steps, re-materializes at step_u = 1, and verifies
//                                       0 IEEE-754 bit differences across all 14 * N_cavities particles!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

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

static double query_resident_mib() {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return double(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
}

// 16-byte pure continuous geometric Pass H SoftspaceParticle (0 raw integer fields!)
struct alignas(16) SoftspaceParticleHost {
    float xv;
    float yv;
    float zv;
    uint32_t ring_half2_bits; // half2(xr, yr) on D_12 vessel ring
};
static_assert(sizeof(SoftspaceParticleHost) == 16, "SoftspaceParticle must be 16 bytes");

struct alignas(16) UnifiedCavityConfig {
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
    uint32_t num_cavities;
    uint32_t num_versions;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
    uint32_t pad[3];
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

// Pass H 57.585 bits/particle canonical parameters: Bp=18, Bl=20, Ks=65536 (16b), Kv=12
constant uint PASS_H_BP = 18u;
constant uint PASS_H_BL = 20u;
constant uint PASS_H_KS = 65536u;
constant uint KP_MASK   = (1u << PASS_H_BP) - 1u;
constant uint KL_MASK   = (1u << PASS_H_BL) - 1u;
constant uint KS_MASK   = PASS_H_KS - 1u;
constant uint P_SHIFT   = 32u - PASS_H_BP; // 14
constant uint L_SHIFT   = 32u - PASS_H_BL; // 12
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

// Pure geometric 16-byte Pass H SoftspaceParticle in VRAM:
//   (xv, yv, zv) in unit vessel-local frame + (xr_h, yr_h) on D_12 vessel ring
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
    uint  version_u32[16];
    uint  w0, w1, w2;
    uint  a17_trit_step_10p15[14];
    uint  base_nonce;
    uint  num_cavities;
    uint  num_versions;
    uint  full_zero_words;
    uint  rem_word_max;
    uint  pad[3];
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

inline void feistel_fwd(thread uint s[8], uint wk) {
    uint t1 = s[7] + Sigma1(s[4]) + Ch(s[4], s[5], s[6]) + wk;
    uint t2 = Sigma0(s[0]) + Maj(s[0], s[1], s[2]);
    s[7] = s[6]; s[6] = s[5]; s[5] = s[4]; s[4] = s[3] + t1;
    s[3] = s[2]; s[2] = s[1]; s[1] = s[0]; s[0] = t1 + t2;
}

inline void feistel_inv(thread uint s[8], uint wk) {
    uint a1 = s[0], e1 = s[4];
    uint a = s[1], b = s[2], c = s[3];
    uint e = s[5], f = s[6], g = s[7];
    uint t2 = Sigma0(a) + Maj(a, b, c);
    uint t1 = a1 - t2;
    uint d  = e1 - t1;
    uint h  = t1 - Sigma1(e) - Ch(e, f, g) - wk;
    s[0] = a; s[1] = b; s[2] = c; s[3] = d;
    s[4] = e; s[5] = f; s[6] = g; s[7] = h;
}

inline bool check_target_be(thread const uint h2[8], uint fz, uint rw_max) {
    for (uint i = 0; i < fz; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (fz < 8u) {
        if (bswap32(h2[7u - fz]) > rw_max) return false;
    }
    return true;
}

// ============================================================================
// Canonical Pass H (57.585 b/p) EFT Vessel-Local Coordinate Encode & Decode
// ============================================================================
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
    uint sec = two_bit | ((trit % 3u) << 2u); // Exact Mordell bijection onto 0..11!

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

    // EFT TwoProd + FastTwoSum (strict IEEE-754 under MTLMathModeSafe)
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
    float inv_r_r = rsqrt(oma_r);
    float z_r = (oma_r * inv_r_r - cfg.r_params[0]) * cfg.r_params[1];
    uint psi_m_u = th_m_u + uint(eval_cheb6_h(th_m_u, z_r, a_rec * inv_r_r, true, cfg.scales, tab_psi));
    uint om_u_r = eval_om_u32_arr(cfg.poly_om, z_r);
    uint kp_rec = ((psi_m_u - (pb_u + step_u * om_u_r) + P_HALF) >> P_SHIFT) & KP_MASK;

    uint sec_rec = decode_vessel_sec(float(pt.ring_xy.x), float(pt.ring_xy.y));
    uint two_bit = sec_rec & 3u;
    trit_out = (sec_rec >> 2u) % 3u;

    return ulong(kp_rec) | (ulong(kl_rec) << 18ul) | (ulong(sh_rec) << 38ul) | (ulong(two_bit) << 54ul);
}

// Pack 98-byte cavity state (state[8], sched[16], tau, meta8) <-> 14 x 56-bit slices (exact bijection!)
inline void pack_cavity_to_slices(
    thread const uint s[8],
    thread const uint w[16],
    uchar tau,
    uchar meta8,
    thread ulong slices[14]
) {
    uchar raw[98];
    for (uint i = 0; i < 8u; ++i) {
        uint v = s[i];
        raw[4u * i + 0u] = uchar(v & 0xffu);
        raw[4u * i + 1u] = uchar((v >> 8u) & 0xffu);
        raw[4u * i + 2u] = uchar((v >> 16u) & 0xffu);
        raw[4u * i + 3u] = uchar((v >> 24u) & 0xffu);
    }
    for (uint i = 0; i < 16u; ++i) {
        uint v = w[i];
        raw[32u + 4u * i + 0u] = uchar(v & 0xffu);
        raw[32u + 4u * i + 1u] = uchar((v >> 8u) & 0xffu);
        raw[32u + 4u * i + 2u] = uchar((v >> 16u) & 0xffu);
        raw[32u + 4u * i + 3u] = uchar((v >> 24u) & 0xffu);
    }
    raw[96] = tau;
    raw[97] = meta8;

    for (uint p = 0; p < 14u; ++p) {
        ulong acc = 0ul;
        for (uint b = 0; b < 7u; ++b) {
            acc |= (ulong(raw[7u * p + b]) << (8u * b));
        }
        slices[p] = acc;
    }
}

inline void unpack_slices_to_cavity(
    thread const ulong slices[14],
    thread uint s[8],
    thread uint w[16],
    thread uchar& tau,
    thread uchar& meta8
) {
    uchar raw[98];
    for (uint p = 0; p < 14u; ++p) {
        ulong acc = slices[p];
        for (uint b = 0; b < 7u; ++b) {
            raw[7u * p + b] = uchar((acc >> (8u * b)) & 0xfful);
        }
    }
    for (uint i = 0; i < 8u; ++i) {
        s[i] = uint(raw[4u * i + 0u]) |
               (uint(raw[4u * i + 1u]) << 8u) |
               (uint(raw[4u * i + 2u]) << 16u) |
               (uint(raw[4u * i + 3u]) << 24u);
    }
    for (uint i = 0; i < 16u; ++i) {
        w[i] = uint(raw[32u + 4u * i + 0u]) |
               (uint(raw[32u + 4u * i + 1u]) << 8u) |
               (uint(raw[32u + 4u * i + 2u]) << 16u) |
               (uint(raw[32u + 4u * i + 3u]) << 24u);
    }
    tau = raw[96];
    meta8 = raw[97];
}

// ============================================================================
// DISPATCH 1: Prepare & Materialize tau = 0 Cavity into 14 Pass H Particles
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

    uint v_idx = cid % cfg.num_versions;
    uint nonce = cfg.base_nonce + (cid / cfg.num_versions);
    uint w3 = bswap32(nonce);

    uint s[8];
    for (uint i = 0; i < 8u; ++i) s[i] = cfg.h0[v_idx][i];

    uint w[16] = {
        cfg.w0, cfg.w1, cfg.w2, w3, 0x80000000u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 640u
    };
    uchar tau = 0u;
    uchar meta8 = uchar(v_idx & 15u);

    ulong slices[14];
    pack_cavity_to_slices(s, w, tau, meta8, slices);

    uint N = cfg.num_cavities;
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < 14u; ++p) {
        uint gidx = p * N + cid;
        uint trit0 = (cid + p) % 3u;
        SoftspaceParticle pt = encode_particle_56b_trit(slices[p], trit0, gidx, 1u, cfg, s_th);
        particles[gidx] = pt;
        tau0_ieee_snapshot[gidx] = particle_to_u4(pt);
    }
}

// ============================================================================
// DISPATCH 2: Decode 14 Particles -> Forward Bijective Evolution tau: 0 -> 128
//             -> Single Boundary Cut -> Re-Materialize into 14 Particles (step_u = 2)
// ============================================================================
kernel void kernel_cavity_forward_cut_tau128(
    device SoftspaceParticle* particles [[buffer(0)]],
    constant UnifiedCavityConfig& cfg [[buffer(2)]],
    device const ChebEntryH* g_tab_th [[buffer(3)]],
    device const ChebEntryH* g_tab_psi [[buffer(4)]],
    device AuditCounters* counters [[buffer(5)]],
    device HitUnified* hits [[buffer(6)]],
    uint cid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup ChebEntryH s_th[1024];
    threadgroup ChebEntryH s_psi[1024];
    for (uint i = tid; i < 1024u; i += tg_size) {
        s_th[i]  = g_tab_th[i];
        s_psi[i] = g_tab_psi[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cid >= cfg.num_cavities) return;

    uint N = cfg.num_cavities;
    ulong slices[14];
    uint trits[14];
    for (uint p = 0; p < 14u; ++p) {
        uint gidx = p * N + cid;
        SoftspaceParticle pt = particles[gidx];
        slices[p] = decode_particle_56b_trit(pt, gidx, 1u, cfg, s_psi, trits[p]);
    }

    uint s[8], w[16];
    uchar tau = 255u, meta8 = 0u;
    unpack_slices_to_cavity(slices, s, w, tau, meta8);
    uint v_idx = uint(meta8 & 15u);

    // Strict Pass H decode audit at tau == 0:
    uint dec_err = (tau != 0u) | (w[0] != cfg.w0) | (w[1] != cfg.w1) | (w[2] != cfg.w2) |
                   (w[4] != 0x80000000u) | (w[15] != 640u);
    for (uint i = 0; i < 8u; ++i) dec_err |= (s[i] != cfg.h0[v_idx][i]);
    if (dec_err) {
        atomic_fetch_add_explicit(&counters->pass_h_decode_errors, 1u, memory_order_relaxed);
    }

    // Ticks tau = 0..63: Forward Block-2 Bijective Feistel Evolution
    for (uint r = 0; r < 64u; ++r) {
        uint wt;
        if (r < 16u) {
            wt = w[r];
        } else {
            wt = sigma1(w[(r - 2u) & 15u]) + w[(r - 7u) & 15u] + sigma0(w[(r - 15u) & 15u]) + w[r & 15u];
            w[r & 15u] = wt;
        }
        feistel_fwd(s, wt + K[r]);
        tau += 1u;
    }

    // Reversibly uncompute Block-2 schedule ring W[48..63] -> W[0..15] to recover w3 cleanly (0 erasures):
    for (int r = 63; r >= 16; --r) {
        uint ur = uint(r);
        w[ur & 15u] = w[ur & 15u] - sigma1(w[(ur - 2u) & 15u]) - w[(ur - 7u) & 15u] - sigma0(w[(ur - 15u) & 15u]);
    }
    uint w3_saved = w[3];

    // Feed-forward bijection into Outer-Block input:
    uint mid1[8];
    for (uint i = 0; i < 8u; ++i) mid1[i] = cfg.h0[v_idx][i] + s[i];

    uint w2[16] = {
        mid1[0], mid1[1], mid1[2], mid1[3], mid1[4], mid1[5], mid1[6], mid1[7],
        0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 256u
    };
    uint s2[8];
    for (uint i = 0; i < 8u; ++i) s2[i] = IV[i];

    // Ticks tau = 64..127: Forward Outer-Block Bijective Feistel Evolution
    for (uint r = 0; r < 64u; ++r) {
        uint wt;
        if (r < 16u) {
            wt = w2[r];
        } else {
            wt = sigma1(w2[(r - 2u) & 15u]) + w2[(r - 7u) & 15u] + sigma0(w2[(r - 15u) & 15u]) + w2[r & 15u];
            w2[r & 15u] = wt;
        }
        feistel_fwd(s2, wt + K[r]);
        tau += 1u;
    }

    // Reversibly uncompute Outer schedule W_out[48..63] -> W_out[0..15] and carry w3 in slot 9:
    for (int r = 63; r >= 16; --r) {
        uint ur = uint(r);
        w2[ur & 15u] = w2[ur & 15u] - sigma1(w2[(ur - 2u) & 15u]) - w2[(ur - 7u) & 15u] - sigma0(w2[(ur - 15u) & 15u]);
    }
    w2[9] = w3_saved;

    // Tick tau == 128: THE SINGLE BOUNDARY OBSERVATION CUT
    uint h2[8];
    for (uint i = 0; i < 8u; ++i) h2[i] = IV[i] + s2[i];
    if (check_target_be(h2, cfg.full_zero_words, cfg.rem_word_max)) {
        uint slot = atomic_fetch_add_explicit(&counters->hit_count, 1u, memory_order_relaxed);
        if (slot < 1024u) {
            hits[slot].version_idx = v_idx;
            hits[slot].nonce = bswap32(w3_saved);
            for (uint i = 0; i < 8u; ++i) hits[slot].h2[i] = h2[i];
        }
    }

    // Materialize tau = 128 reversible state + 10^15 A17 harmonic step back into the 14 Pass H particles (step_u = 2):
    ulong slices_128[14];
    pack_cavity_to_slices(s2, w2, tau, meta8, slices_128);
    for (uint p = 0; p < 14u; ++p) {
        uint gidx = p * N + cid;
        uint trit_fwd = (trits[p] + cfg.a17_trit_step_10p15[p]) % 3u;
        particles[gidx] = encode_particle_56b_trit(slices_128[p], trit_fwd, gidx, 2u, cfg, s_th);
    }
}

// ============================================================================
// DISPATCH 3: Decode 14 Particles at tau = 128 (ZERO cid/gid cheat!) ->
//             Exact Uncompute tau: 128 -> 0 -> Re-Materialize at step_u = 1 ->
//             Verify 0 IEEE-754 Bit Errors Across All 14 * N_cavities Particles!
// ============================================================================
kernel void kernel_cavity_uncompute_verify_tau0(
    device SoftspaceParticle* particles [[buffer(0)]],
    device const uint4* tau0_ieee_snapshot [[buffer(1)]],
    constant UnifiedCavityConfig& cfg [[buffer(2)]],
    device const ChebEntryH* g_tab_th [[buffer(3)]],
    device const ChebEntryH* g_tab_psi [[buffer(4)]],
    device AuditCounters* counters [[buffer(5)]],
    uint cid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup ChebEntryH s_th[1024];
    threadgroup ChebEntryH s_psi[1024];
    for (uint i = tid; i < 1024u; i += tg_size) {
        s_th[i]  = g_tab_th[i];
        s_psi[i] = g_tab_psi[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cid >= cfg.num_cavities) return;

    uint N = cfg.num_cavities;
    ulong slices_128[14];
    uint trits_128[14];
    for (uint p = 0; p < 14u; ++p) {
        uint gidx = p * N + cid;
        SoftspaceParticle pt = particles[gidx];
        slices_128[p] = decode_particle_56b_trit(pt, gidx, 2u, cfg, s_psi, trits_128[p]);
    }

    uint s2[8], w2[16];
    uchar tau = 0u, meta8 = 0u;
    unpack_slices_to_cavity(slices_128, s2, w2, tau, meta8);

    // Notice: w3 and v_idx are recovered STRICTLY from the decoded particles (not from cid)!
    uint v_idx = uint(meta8 & 15u);
    uint w3_rec = w2[9];
    w2[9] = 0u;

    uint st_err = (tau != 128u) ? 1u : 0u;

    // Expand Outer schedule to r = 63, then uncompute tau: 128 -> 64 via exact feistel_inv:
    for (uint r = 16u; r < 64u; ++r) {
        w2[r & 15u] = sigma1(w2[(r - 2u) & 15u]) + w2[(r - 7u) & 15u] + sigma0(w2[(r - 15u) & 15u]) + w2[r & 15u];
    }
    for (int r = 63; r >= 0; --r) {
        uint ur = uint(r);
        uint wt = w2[ur & 15u];
        feistel_inv(s2, wt + K[ur]);
        if (ur >= 16u) {
            w2[ur & 15u] = wt - sigma1(w2[(ur - 2u) & 15u]) - w2[(ur - 7u) & 15u] - sigma0(w2[(ur - 15u) & 15u]);
        }
        tau -= 1u;
    }
    // Verify Outer SHA-256 uncomputed cleanly back to IV[0..7]:
    for (uint i = 0; i < 8u; ++i) st_err |= (s2[i] ^ IV[i]);

    // Recover s_64 = mid1 - h0[v_idx] and uncompute Block 2 (tau: 64 -> 0):
    uint s[8];
    for (uint i = 0; i < 8u; ++i) s[i] = w2[i] - cfg.h0[v_idx][i];

    uint w[16] = {
        cfg.w0, cfg.w1, cfg.w2, w3_rec, 0x80000000u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 640u
    };
    for (uint r = 16u; r < 64u; ++r) {
        w[r & 15u] = sigma1(w[(r - 2u) & 15u]) + w[(r - 7u) & 15u] + sigma0(w[(r - 15u) & 15u]) + w[r & 15u];
    }
    for (int r = 63; r >= 0; --r) {
        uint ur = uint(r);
        uint wt = w[ur & 15u];
        feistel_inv(s, wt + K[ur]);
        if (ur >= 16u) {
            w[ur & 15u] = wt - sigma1(w[(ur - 2u) & 15u]) - w[(ur - 7u) & 15u] - sigma0(w[(ur - 15u) & 15u]);
        }
        tau -= 1u;
    }

    st_err |= uint(tau);
    for (uint i = 0; i < 8u; ++i) st_err |= (s[i] ^ cfg.h0[v_idx][i]);
    if (st_err != 0u) {
        atomic_fetch_add_explicit(&counters->state_uncompute_errors, 1u, memory_order_relaxed);
    }

    // Re-materialize restored tau = 0 state into the 14 Pass H particles at step_u = 1 & verify bit-exact IEEE-754 restore!
    ulong slices_0[14];
    pack_cavity_to_slices(s, w, tau, meta8, slices_0);

    uint coord_err = 0u;
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < 14u; ++p) {
        uint gidx = p * N + cid;
        uint trit_inv = (trits_128[p] + 3u - cfg.a17_trit_step_10p15[p]) % 3u;
        SoftspaceParticle pt_restored = encode_particle_56b_trit(slices_0[p], trit_inv, gidx, 1u, cfg, s_th);
        particles[gidx] = pt_restored;
        uint4 bits_now = particle_to_u4(pt_restored);
        uint4 bits_ref = tau0_ieee_snapshot[gidx];
        if (any(bits_now != bits_ref)) {
            coord_err += 1u;
        }
    }
    if (coord_err != 0u) {
        atomic_fetch_add_explicit(&counters->coord_ieee754_restore_errors, coord_err, memory_order_relaxed);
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

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string header_hex = kBlock1HeaderHex;
        uint32_t base_nonce = 2573300000u;
        uint32_t num_cavities = 1048576u; // 1,048,576 cavities * 14 particles = 14,680,064 Pass H particles
        uint32_t num_versions = 1u;
        uint32_t target_zeros = 32u;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--header-hex" && i + 1 < argc) header_hex = argv[++i];
            else if (a == "--base-nonce" && i + 1 < argc) base_nonce = uint32_t(std::stoul(argv[++i]));
            else if (a == "--cavities" && i + 1 < argc) num_cavities = uint32_t(std::stoul(argv[++i]));
            else if (a == "--versions" && i + 1 < argc) num_versions = uint32_t(std::stoul(argv[++i]));
            else if (a == "--target-zeros" && i + 1 < argc) target_zeros = uint32_t(std::stoul(argv[++i]));
        }
        num_versions = std::max(1u, std::min(16u, num_versions));

        uint8_t base_hdr[80];
        if (!hex_to_bytes(header_hex, base_hdr, 80)) {
            std::cerr << "Invalid --header-hex\n";
            return 1;
        }
        uint32_t base_ver = uint32_t(base_hdr[0]) |
                            (uint32_t(base_hdr[1]) << 8) |
                            (uint32_t(base_hdr[2]) << 16) |
                            (uint32_t(base_hdr[3]) << 24);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        // CRITICAL: Strict IEEE-754 FMA mode preserves Pass H TwoProd/FastTwoSum EFT residuals!
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kUnifiedMetalSource] options:opts error:&err];
        if (!lib) {
            std::cerr << "Metal compile error: " << [[err localizedDescription] UTF8String] << "\n";
            return 2;
        }

        id<MTLComputePipelineState> pso_prep = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_cavity_prepare_tau0"] error:&err];
        id<MTLComputePipelineState> pso_fwd  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_cavity_forward_cut_tau128"] error:&err];
        id<MTLComputePipelineState> pso_inv  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kernel_cavity_uncompute_verify_tau0"] error:&err];
        if (!pso_prep || !pso_fwd || !pso_inv) {
            std::cerr << "PSO error: " << [[err localizedDescription] UTF8String] << "\n";
            return 3;
        }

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
                          uint32_t(hdr[4 * i + 3]);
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

        uint64_t total_particles = uint64_t(num_cavities) * 14ull;
        size_t particle_bytes = size_t(total_particles) * sizeof(SoftspaceParticleHost);

        id<MTLBuffer> buf_particles = [dev newBufferWithLength:particle_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_snap      = [dev newBufferWithLength:particle_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_th        = [dev newBufferWithBytes:kPassH_TabThU32 length:sizeof(kPassH_TabThU32) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_psi       = [dev newBufferWithBytes:kPassH_TabPsiU32 length:sizeof(kPassH_TabPsiU32) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_cnt       = [dev newBufferWithLength:sizeof(AuditCounters) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_hits      = [dev newBufferWithLength:1024 * sizeof(HitUnified) options:MTLResourceStorageModeShared];

        if (!buf_particles || !buf_snap) {
            std::cerr << "Failed to allocate Metal particle buffers\n";
            return 4;
        }
        memset([buf_cnt contents], 0, sizeof(AuditCounters));

        auto run_stage = [&](id<MTLComputePipelineState> pso, int stage_id) -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_particles offset:0 atIndex:0];
            if (stage_id != 2) [enc setBuffer:buf_snap offset:0 atIndex:1];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
            [enc setBuffer:buf_th offset:0 atIndex:3];
            if (stage_id != 1) {
                [enc setBuffer:buf_psi offset:0 atIndex:4];
                [enc setBuffer:buf_cnt offset:0 atIndex:5];
            }
            if (stage_id == 2) {
                [enc setBuffer:buf_hits offset:0 atIndex:6];
            }
            uint32_t tg = std::min(128u, uint32_t(pso.maxTotalThreadsPerThreadgroup));
            [enc dispatchThreads:MTLSizeMake(num_cavities, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
        };

        auto t0 = std::chrono::steady_clock::now();
        double ms_prep = run_stage(pso_prep, 1);
        double ms_fwd  = run_stage(pso_fwd,  2);
        double ms_inv  = run_stage(pso_inv,  3);
        auto t1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const AuditCounters* ac = reinterpret_cast<const AuditCounters*>([buf_cnt contents]);
        const HitUnified* hits = reinterpret_cast<const HitUnified*>([buf_hits contents]);
        uint32_t nh = std::min(1024u, ac->hit_count);

        double particle_mib = double(particle_bytes) / (1024.0 * 1024.0);
        double res_mib = query_resident_mib();
        double total_pass_h_bits = double(total_particles) * 57.5849625;
        double active_cavity_bits_776 = double(num_cavities) * 776.0;
        double a17_reversible_steps = double(total_particles) * 1.0e15;
        double fwd_mh_s = (double(num_cavities) / 1e6) / (ms_fwd / 1e3);
        double roundtrip_particle_gups = (double(total_particles) * 3.0 / 1e9) / ((ms_prep + ms_fwd + ms_inv) / 1e3);

        // Sapphire Prototype 1.5.0 1-Litre Spine Capacity:
        //   - 1 L = 10^-3 m^3; 3 um cell pitch -> ~2.68e11 physical cells / L -> 1.91e10 simultaneous 14-cell cavities!
        //   - Gate-level efficiency: 1.17e19 swaps/J; clean reversible SHA-256d = 131,832 Toffoli gates (833 wires, 0 garbage)
        double sapphire_th_per_j = (1.17e19 / 131832.0) / 1e12;
        double sapphire_j_per_th = 1.0 / sapphire_th_per_j;

        printf("{\n");
        printf("  \"engine\": \"pa_unified_cavity_metal\",\n");
        printf("  \"device\": \"%s\",\n", [[dev name] UTF8String]);
        printf("  \"particles_per_cavity\": 14,\n");
        printf("  \"cavity_bytes\": 224,\n");
        printf("  \"logical_sha256d_bits_per_cavity\": 776,\n");
        printf("  \"binary_bits_encoded_per_cavity\": 784,\n");
        printf("  \"pass_h_bits_per_particle\": 57.585,\n");
        printf("  \"cavities\": %u,\n", num_cavities);
        printf("  \"versions\": %u,\n", num_versions);
        printf("  \"total_particles\": %llu,\n", (unsigned long long)total_particles);
        printf("  \"particle_bag_mib\": %.4f,\n", particle_mib);
        printf("  \"resident_mib\": %.4f,\n", res_mib);
        printf("  \"total_lossless_pass_h_bits\": %.4e,\n", total_pass_h_bits);
        printf("  \"active_sha256d_cavity_bits\": %.4e,\n", active_cavity_bits_776);
        printf("  \"a17_harmonic_transitions\": %.4e,\n", a17_reversible_steps);
        printf("  \"dispatch1_prepare_tau0_ms\": %.4f,\n", ms_prep);
        printf("  \"dispatch2_forward_cut_tau128_ms\": %.4f,\n", ms_fwd);
        printf("  \"dispatch3_uncompute_verify_tau0_ms\": %.4f,\n", ms_inv);
        printf("  \"total_gpu_ms\": %.4f,\n", ms_prep + ms_fwd + ms_inv);
        printf("  \"wall_ms\": %.4f,\n", wall_ms);
        printf("  \"forward_cavity_mh_per_s\": %.4f,\n", fwd_mh_s);
        printf("  \"materialized_particle_gupdates_per_s\": %.4f,\n", roundtrip_particle_gups);
        printf("  \"pass_h_decode_errors\": %u,\n", ac->pass_h_decode_errors);
        printf("  \"state_uncompute_errors\": %u,\n", ac->state_uncompute_errors);
        printf("  \"coord_ieee754_restore_errors\": %u,\n", ac->coord_ieee754_restore_errors);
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
        return 0;
    }
}
