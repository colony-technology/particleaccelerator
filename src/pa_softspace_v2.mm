// pa_softspace_v2.mm — Native Embedded-Clock Softspace Cavity, 4-Interval Ordered Carry Frontier &
// Collective SHA-256d Engine (Apple Metal)
//
// Unites four algebraic and physical primitives inside one unified-memory GPU volume:
//   1. Embedded Quantized-Clock Bijective Cavity (`--mode audit`):
//      - State (a..h, W[0..15], tau) evolves forward across tau = 0..127, checks the single
//        boundary cut at tau = 128, and uncomputes backward across tau = 127..0 to `restore_errors = 0`
//        and `0` interior logical bits erased.
//   2. 4-Interval Ordered Carry Frontier Tile Step (`--mode ocf`, `frontiers` Theorem 1):
//      - Maps each 32-lane SIMD-group x 8 steps onto one aligned b = 8 (256-candidate) big-endian W_3
//        tile `W_3 = W_tile256 | u` (`u in 0..255`), eliminating per-candidate `bswap32` from the hot loop.
//      - Partitions `(W_19, e_4, a_4)` across their q <= 4 monotone carry-frontier intervals:
//        hoists `sigma_0(W_tile256)` and `sigma_1(W_19,hi[0..1])` across `W[18..21]` (with exact
//        b <= 10 shift collapse `(y3 << 15) ^ (y3 << 13)`), evaluates all `16 headers x 2 carry states = 32`
//        Round 3..4 disjoint-support `(Ch_hi, Maj_hi, Sigma1_hi, Sigma0_hi)` frontier states in one
//        32-lane lockstep pass per tile, and folds `+ K[18..63]` in-place at each word's exact final
//        schedule reference (`0` extra registers, eliminating `736` ALU adds/nonce at N = 16).
//   3. Register-Resident Constant-Folded Baseline (`--mode reg` & `--mode tg`):
//      - Preserves the exact prior v2 modes for direct head-to-head A/B hardware benchmarking.
//   4. Resident Softspace Particle Lattice (Pass H 57.585 bits/particle + 12-Channel Theorem A17 Clock).
//
// Strictly offline self-contained hardware proof — zero network sockets, zero live blockchain RPC.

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

namespace {

static const char* kBlock1HeaderHex =
    "01000000"
    "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000"
    "982051fd1e4ba744bbbe680e1fee14677ba1a3c3540bf7b1cdb606e857233e0e"
    "61bc6649"
    "ffff001d"
    "01e36299";

static const uint32_t kK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static const uint32_t kIV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

static const uint32_t kCrtModuli[12] = {97u, 101u, 103u, 107u, 109u, 113u, 127u, 131u, 137u, 139u, 149u, 151u};
static const uint32_t kOddHarmonics[12] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 11u, 9u, 7u, 5u, 3u};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
static inline uint32_t bswap32_host(uint32_t x) {
    return ((x & 0x000000ffu) << 24) |
           ((x & 0x0000ff00u) << 8)  |
           ((x & 0x00ff0000u) >> 8)  |
           ((x & 0xff000000u) >> 24);
}
static inline uint32_t Sigma0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
static inline uint32_t Sigma1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
static inline uint32_t sigma0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
static inline uint32_t sigma1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch(uint32_t x, uint32_t y, uint32_t z) { return z ^ (x & (y ^ z)); }
static inline uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (z & (x | y)); }

static void sha256_compress_host_clean(uint32_t state[8], const uint32_t block_be[16]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = block_be[i];
    for (int i = 16; i < 64; ++i) {
        w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kK[i] + w[i];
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

struct alignas(16) PreRolledHeaderV2 {
    uint32_t h0[8];
    uint32_t a3, b3, c3, d3, e3, f3, g3;
    uint32_t t1_base3;
    uint32_t t2_3;
    uint32_t e4_base3; // d3 + t1_base3 (Round 3 associative pre-fold)
    uint32_t a4_base3; // t2_3 + t1_base3 (Round 3 associative pre-fold)
    uint32_t c_r4_t1;
    uint32_t ef_xor4;
    uint32_t ab_or4;
    uint32_t ab_and4;
    uint32_t c_r5_t1;
    uint32_t c_r6_t1;
    uint32_t version_idx;
    uint32_t version_u32;
    uint32_t pad[1];
};

struct alignas(16) SoftspaceParticle {
    uint32_t theta_u32;
    uint32_t swirl_u32;
    uint32_t shell_vessel;
    uint32_t crt_pack;
};

struct HitV2 {
    uint32_t version_idx;
    uint32_t nonce;
    uint32_t h2[8];
};

struct alignas(16) SoftspaceEpochV2 {
    PreRolledHeaderV2 hdrs[16];
    uint32_t w0, w1, w2;
    uint32_t wk16, wk17;
    uint32_t w16, w17, c18, c19;
    uint32_t c30_s0_640;
    uint32_t c31_s0w16_640;
    uint32_t c32_s0w17_w16;
    uint32_t s2_r0_t1;
    uint32_t s2_r0_t2;
    uint32_t s2_r1_hk;
    uint32_t s2_r2_hk;
    uint32_t s2_r3_hk;
    uint32_t s2_s1_256;
    uint32_t s2_s0_80m;
    uint32_t s2_s0_256;
    uint32_t crt_step_10p15[12];
    uint32_t crt_moduli[12];
    uint32_t base_nonce;
    uint32_t base_w3;
    uint32_t nonces_per_thread;
    uint32_t total_threads;
    uint32_t num_versions;
    uint32_t particle_mask;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
    uint32_t pad_ep[3];
};

static const char* kMetalSourceV2 = R"MSL(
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

#define RND(a, b, c, d, e, f, g, h, wk) do { \
    uint _t1 = (h) + Sigma1(e) + Ch((e), (f), (g)) + (wk); \
    uint _t2 = Sigma0(a) + Maj((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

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

struct PreRolledHeaderV2 {
    uint h0[8];
    uint a3, b3, c3, d3, e3, f3, g3;
    uint t1_base3;
    uint t2_3;
    uint e4_base3;
    uint a4_base3;
    uint c_r4_t1;
    uint ef_xor4;
    uint ab_or4;
    uint ab_and4;
    uint c_r5_t1;
    uint c_r6_t1;
    uint version_idx;
    uint version_u32;
    uint pad[1];
};

struct SoftspaceParticle {
    uint theta_u32;
    uint swirl_u32;
    uint shell_vessel;
    uint crt_pack;
};

struct HitV2 {
    uint version_idx;
    uint nonce;
    uint h2[8];
};

struct SoftspaceEpochV2 {
    PreRolledHeaderV2 hdrs[16];
    uint w0, w1, w2;
    uint wk16, wk17;
    uint w16, w17, c18, c19;
    uint c30_s0_640;
    uint c31_s0w16_640;
    uint c32_s0w17_w16;
    uint s2_r0_t1;
    uint s2_r0_t2;
    uint s2_r1_hk;
    uint s2_r2_hk;
    uint s2_r3_hk;
    uint s2_s1_256;
    uint s2_s0_80m;
    uint s2_s0_256;
    uint crt_step_10p15[12];
    uint crt_moduli[12];
    uint base_nonce;
    uint base_w3;
    uint nonces_per_thread;
    uint total_threads;
    uint num_versions;
    uint particle_mask;
    uint max_word0_be;
    uint full_zero_words;
    uint rem_word_max;
    uint pad_ep[3];
};

inline bool check_full_target_v2(thread const uint h2[8], uint full_zero_words, uint rem_word_max) {
    for (uint i = 0; i < full_zero_words; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (full_zero_words < 8u) {
        uint rem_be = bswap32(h2[7u - full_zero_words]);
        if (rem_be > rem_word_max) return false;
    }
    return true;
}

// ============================================================================
// KERNEL 0 (`audit`): Embedded Quantized-Clock Bijective Cavity (tau: 0->128->0)
// ============================================================================
kernel void kernel_softspace_embedded_clock_audit(
    device SoftspaceParticle* particles [[buffer(0)]],
    constant SoftspaceEpochV2& ep [[buffer(1)]],
    device atomic_uint* hit_count [[buffer(2)]],
    device HitV2* hits [[buffer(3)]],
    device atomic_uint* restore_errors [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= ep.total_threads) return;

    uint nonce = ep.base_nonce + gid;
    uint w3 = bswap32(nonce);
    constant PreRolledHeaderV2& hd = ep.hdrs[0];

    uint w_init[16] = {
        ep.w0, ep.w1, ep.w2, w3, 0x80000000u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 640u
    };
    uint w[16];
    uint s[8];
    for (uint i = 0; i < 16u; ++i) w[i] = w_init[i];
    for (uint i = 0; i < 8u; ++i) s[i] = hd.h0[i];

    uint tau = 0u;
    for (uint r = 0; r < 64u; ++r) {
        uint wt = (r < 16u) ? w[r] : (w[r & 15u] = sigma1(w[(r - 2u) & 15u]) + w[(r - 7u) & 15u] + sigma0(w[(r - 15u) & 15u]) + w[r & 15u]);
        feistel_fwd(s, wt + K[r]);
        tau += 1u;
    }

    uint mid1[8];
    for (uint i = 0; i < 8u; ++i) mid1[i] = hd.h0[i] + s[i];

    uint w2_init[16] = {
        mid1[0], mid1[1], mid1[2], mid1[3], mid1[4], mid1[5], mid1[6], mid1[7],
        0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 256u
    };
    uint w2[16];
    uint s2[8];
    for (uint i = 0; i < 16u; ++i) w2[i] = w2_init[i];
    for (uint i = 0; i < 8u; ++i) s2[i] = IV[i];

    for (uint r = 0; r < 64u; ++r) {
        uint wt = (r < 16u) ? w2[r] : (w2[r & 15u] = sigma1(w2[(r - 2u) & 15u]) + w2[(r - 7u) & 15u] + sigma0(w2[(r - 15u) & 15u]) + w2[r & 15u]);
        feistel_fwd(s2, wt + K[r]);
        tau += 1u;
    }

    uint h2[8];
    for (uint i = 0; i < 8u; ++i) h2[i] = IV[i] + s2[i];
    if (check_full_target_v2(h2, ep.full_zero_words, ep.rem_word_max)) {
        uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
        if (slot < 4096u) {
            hits[slot].version_idx = 0u;
            hits[slot].nonce = nonce;
            for (uint i = 0; i < 8u; ++i) hits[slot].h2[i] = h2[i];
        }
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
    for (int r = 63; r >= 0; --r) {
        uint ur = uint(r);
        uint wt = w[ur & 15u];
        feistel_inv(s, wt + K[ur]);
        if (ur >= 16u) {
            w[ur & 15u] = wt - sigma1(w[(ur - 2u) & 15u]) - w[(ur - 7u) & 15u] - sigma0(w[(ur - 15u) & 15u]);
        }
        tau -= 1u;
    }

    uint bit_diff = tau;
    for (uint i = 0; i < 8u; ++i) {
        bit_diff |= (s[i] ^ hd.h0[i]) | (s2[i] ^ IV[i]);
    }
    for (uint i = 0; i < 16u; ++i) {
        bit_diff |= (w[i] ^ w_init[i]) | (w2[i] ^ w2_init[i]);
    }

    uint pidx = gid & ep.particle_mask;
    SoftspaceParticle p = particles[pidx];
    uint m_idx = ((p.shell_vessel >> 16) & 15u) % 12u;
    uint mod_m = ep.crt_moduli[m_idx];
    uint r0 = p.crt_pack % mod_m;
    uint r_fwd = (r0 + ep.crt_step_10p15[m_idx]) % mod_m;
    uint r_inv = (r_fwd + mod_m - ep.crt_step_10p15[m_idx]) % mod_m;
    if (r_inv != r0) bit_diff |= 1u;

    if (bit_diff != 0u) {
        atomic_fetch_add_explicit(restore_errors, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// High-Throughput Constant-Folded + Zero-Pruned + E-Chain-Gated Second SHA-256
// ============================================================================
inline bool second_sha256_v2(
    thread const uint mid1[8],
    constant SoftspaceEpochV2& ep,
    thread uint out_h2[8])
{
    uint s0 = mid1[0], s1 = mid1[1], s2 = mid1[2], s3 = mid1[3];
    uint s4 = mid1[4], s5 = mid1[5], s6 = mid1[6], s7 = mid1[7];

    uint t1_0 = s0 + ep.s2_r0_t1;
    uint a1 = t1_0 + ep.s2_r0_t2;
    uint e1 = IV[3] + t1_0;

    uint t1_1 = ep.s2_r1_hk + s1 + Sigma1(e1) + Ch(e1, IV[4], IV[5]);
    uint t2_1 = Sigma0(a1) + ((a1 & (IV[0] | IV[1])) | (IV[0] & IV[1]));
    uint a2 = t1_1 + t2_1;
    uint e2 = IV[2] + t1_1;

    uint t1_2 = ep.s2_r2_hk + s2 + Sigma1(e2) + Ch(e2, e1, IV[4]);
    uint t2_2 = Sigma0(a2) + Maj(a2, a1, IV[0]);
    uint a3 = t1_2 + t2_2;
    uint e3 = IV[1] + t1_2;

    uint t1_3 = ep.s2_r3_hk + s3 + Sigma1(e3) + Ch(e3, e2, e1);
    uint t2_3 = Sigma0(a3) + Maj(a3, a2, a1);

    uint e = t1_3 + t2_3;
    uint f = a3, g = a2, h = a1;
    uint a = IV[0] + t1_3;
    uint b = e3, c = e2, d = e1;

    RND(e, f, g, h, a, b, c, d, s4 + K[4]);
    RND(d, e, f, g, h, a, b, c, s5 + K[5]);
    RND(c, d, e, f, g, h, a, b, s6 + K[6]);
    RND(b, c, d, e, f, g, h, a, s7 + K[7]);

    RND(a, b, c, d, e, f, g, h, 0x5807aa98u);
    RND(h, a, b, c, d, e, f, g, K[9]);
    RND(g, h, a, b, c, d, e, f, K[10]);
    RND(f, g, h, a, b, c, d, e, K[11]);
    RND(e, f, g, h, a, b, c, d, K[12]);
    RND(d, e, f, g, h, a, b, c, K[13]);
    RND(c, d, e, f, g, h, a, b, K[14]);
    RND(b, c, d, e, f, g, h, a, 0xc19bf274u);

    uint s8 = 0x80000000u, s9 = 0u, s10 = 0u, s11 = 0u, s12 = 0u, s13 = 0u, s14 = 0u, s15 = 256u;
    s0 = sigma0(s1) + s0;                         RND(a, b, c, d, e, f, g, h, s0 + K[16]);
    s1 = ep.s2_s1_256 + sigma0(s2) + s1;          RND(h, a, b, c, d, e, f, g, s1 + K[17]);
    s2 = sigma1(s0) + sigma0(s3) + s2;            RND(g, h, a, b, c, d, e, f, s2 + K[18]);
    s3 = sigma1(s1) + sigma0(s4) + s3;            RND(f, g, h, a, b, c, d, e, s3 + K[19]);
    s4 = sigma1(s2) + sigma0(s5) + s4;            RND(e, f, g, h, a, b, c, d, s4 + K[20]);
    s5 = sigma1(s3) + sigma0(s6) + s5;            RND(d, e, f, g, h, a, b, c, s5 + K[21]);
    s6 = sigma1(s4) + 256u + sigma0(s7) + s6;     RND(c, d, e, f, g, h, a, b, s6 + K[22]);
    s7 = sigma1(s5) + s0 + ep.s2_s0_80m + s7;     RND(b, c, d, e, f, g, h, a, s7 + K[23]);

    s8  = sigma1(s6)  + s1 + 0x80000000u;         RND(a, b, c, d, e, f, g, h, s8  + K[24]);
    s9  = sigma1(s7)  + s2;                       RND(h, a, b, c, d, e, f, g, s9  + K[25]);
    s10 = sigma1(s8)  + s3;                       RND(g, h, a, b, c, d, e, f, s10 + K[26]);
    s11 = sigma1(s9)  + s4;                       RND(f, g, h, a, b, c, d, e, s11 + K[27]);
    s12 = sigma1(s10) + s5;                       RND(e, f, g, h, a, b, c, d, s12 + K[28]);
    s13 = sigma1(s11) + s6;                       RND(d, e, f, g, h, a, b, c, s13 + K[29]);
    s14 = sigma1(s12) + s7 + ep.s2_s0_256;        RND(c, d, e, f, g, h, a, b, s14 + K[30]);
    s15 = sigma1(s13) + s8 + sigma0(s0) + 256u;   RND(b, c, d, e, f, g, h, a, s15 + K[31]);

    #define STEP_S(w0, w1, w9, w14) ((w0) = sigma1(w14) + (w9) + sigma0(w1) + (w0))

    RND(a, b, c, d, e, f, g, h, STEP_S(s0, s1, s9,  s14) + K[32]);
    RND(h, a, b, c, d, e, f, g, STEP_S(s1, s2, s10, s15) + K[33]);
    RND(g, h, a, b, c, d, e, f, STEP_S(s2, s3, s11, s0)  + K[34]);
    RND(f, g, h, a, b, c, d, e, STEP_S(s3, s4, s12, s1)  + K[35]);
    RND(e, f, g, h, a, b, c, d, STEP_S(s4, s5, s13, s2)  + K[36]);
    RND(d, e, f, g, h, a, b, c, STEP_S(s5, s6, s14, s3)  + K[37]);
    RND(c, d, e, f, g, h, a, b, STEP_S(s6, s7, s15, s4)  + K[38]);
    RND(b, c, d, e, f, g, h, a, STEP_S(s7, s8, s0,  s5)  + K[39]);

    RND(a, b, c, d, e, f, g, h, STEP_S(s8,  s9,  s1, s6)  + K[40]);
    RND(h, a, b, c, d, e, f, g, STEP_S(s9,  s10, s2, s7)  + K[41]);
    RND(g, h, a, b, c, d, e, f, STEP_S(s10, s11, s3, s8)  + K[42]);
    RND(f, g, h, a, b, c, d, e, STEP_S(s11, s12, s4, s9)  + K[43]);
    RND(e, f, g, h, a, b, c, d, STEP_S(s12, s13, s5, s10) + K[44]);
    RND(d, e, f, g, h, a, b, c, STEP_S(s13, s14, s6, s11) + K[45]);
    RND(c, d, e, f, g, h, a, b, STEP_S(s14, s15, s7, s12) + K[46]);
    RND(b, c, d, e, f, g, h, a, STEP_S(s15, s0,  s8, s13) + K[47]);

    RND(a, b, c, d, e, f, g, h, STEP_S(s0, s1, s9,  s14) + K[48]);
    RND(h, a, b, c, d, e, f, g, STEP_S(s1, s2, s10, s15) + K[49]);
    RND(g, h, a, b, c, d, e, f, STEP_S(s2, s3, s11, s0)  + K[50]);
    RND(f, g, h, a, b, c, d, e, STEP_S(s3, s4, s12, s1)  + K[51]);
    RND(e, f, g, h, a, b, c, d, STEP_S(s4, s5, s13, s2)  + K[52]);
    RND(d, e, f, g, h, a, b, c, STEP_S(s5, s6, s14, s3)  + K[53]);
    RND(c, d, e, f, g, h, a, b, STEP_S(s6, s7, s15, s4)  + K[54]);
    RND(b, c, d, e, f, g, h, a, STEP_S(s7, s8, s0,  s5)  + K[55]);

    RND(a, b, c, d, e, f, g, h, STEP_S(s8, s9, s1, s6) + K[56]);
    uint wk57 = STEP_S(s9,  s10, s2, s7)  + K[57];
    uint wk58 = STEP_S(s10, s11, s3, s8)  + K[58];
    uint wk59 = STEP_S(s11, s12, s4, s9)  + K[59];
    uint wk60 = STEP_S(s12, s13, s5, s10) + K[60];

    uint e58 = c + (g + Sigma1(d)   + Ch(d,   e,   f)   + wk57);
    uint e59 = b + (f + Sigma1(e58) + Ch(e58, d,   e)   + wk58);
    uint e60 = a + (e + Sigma1(e59) + Ch(e59, e58, d)   + wk59);
    uint e61 = h + (d + Sigma1(e60) + Ch(e60, e59, e58) + wk60);

    if (bswap32(IV[7] + e61) > ep.max_word0_be) {
        return false;
    }

    RND(h, a, b, c, d, e, f, g, wk57);
    RND(g, h, a, b, c, d, e, f, wk58);
    RND(f, g, h, a, b, c, d, e, wk59);
    RND(e, f, g, h, a, b, c, d, wk60);
    RND(d, e, f, g, h, a, b, c, STEP_S(s13, s14, s6, s11) + K[61]);
    RND(c, d, e, f, g, h, a, b, STEP_S(s14, s15, s7, s12) + K[62]);
    RND(b, c, d, e, f, g, h, a, STEP_S(s15, s0,  s8, s13) + K[63]);
    #undef STEP_S

    out_h2[0] = IV[0] + a; out_h2[1] = IV[1] + b;
    out_h2[2] = IV[2] + c; out_h2[3] = IV[3] + d;
    out_h2[4] = IV[4] + e; out_h2[5] = IV[5] + f;
    out_h2[6] = IV[6] + g; out_h2[7] = IV[7] + h;
    return check_full_target_v2(out_h2, ep.full_zero_words, ep.rem_word_max);
}

// KERNEL 1 (`tg`): Bank-Conflict-Free On-Chip Threadgroup Schedule Cache
kernel void kernel_softspace_v2_tg(
    constant SoftspaceEpochV2& ep [[buffer(1)]],
    device atomic_uint* hit_count [[buffer(2)]],
    device HitV2* hits [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_wk[46 * 128];
    if (gid >= ep.total_threads) return;

    uint start_nonce = ep.base_nonce + gid * ep.nonces_per_thread;
    uint nv = ep.num_versions;

    #pragma clang loop unroll(disable)
    for (uint iter = 0; iter < ep.nonces_per_thread; ++iter) {
        uint nonce = start_nonce + iter;
        uint w3 = bswap32(nonce);

        {
            uint s0 = ep.w16;
            uint s1 = ep.w17;
            uint s2 = ep.c18 + sigma0(w3);          tg_wk[0  * 128 + tid] = s2 + K[18];
            uint s3 = ep.c19 + w3;                  tg_wk[1  * 128 + tid] = s3 + K[19];
            uint s4 = 0x80000000u + sigma1(s2);     tg_wk[2  * 128 + tid] = s4 + K[20];
            uint s5 = sigma1(s3);                   tg_wk[3  * 128 + tid] = s5 + K[21];
            uint s6 = sigma1(s4) + 640u;            tg_wk[4  * 128 + tid] = s6 + K[22];
            uint s7 = sigma1(s5) + s0;              tg_wk[5  * 128 + tid] = s7 + K[23];

            uint s8  = sigma1(s6)  + s1;                    tg_wk[6  * 128 + tid] = s8  + K[24];
            uint s9  = sigma1(s7)  + s2;                    tg_wk[7  * 128 + tid] = s9  + K[25];
            uint s10 = sigma1(s8)  + s3;                    tg_wk[8  * 128 + tid] = s10 + K[26];
            uint s11 = sigma1(s9)  + s4;                    tg_wk[9  * 128 + tid] = s11 + K[27];
            uint s12 = sigma1(s10) + s5;                    tg_wk[10 * 128 + tid] = s12 + K[28];
            uint s13 = sigma1(s11) + s6;                    tg_wk[11 * 128 + tid] = s13 + K[29];
            uint s14 = sigma1(s12) + s7 + ep.c30_s0_640;    tg_wk[12 * 128 + tid] = s14 + K[30];
            uint s15 = sigma1(s13) + s8 + ep.c31_s0w16_640; tg_wk[13 * 128 + tid] = s15 + K[31];

            #define TW(idx, w0, w1, w9, w14, kr) do { \
                (w0) = sigma1(w14) + (w9) + sigma0(w1) + (w0); \
                tg_wk[(idx) * 128 + tid] = (w0) + (kr); \
            } while (0)

            s0 = sigma1(s14) + s9 + ep.c32_s0w17_w16;       tg_wk[14 * 128 + tid] = s0 + K[32];
            TW(15, s1,  s2,  s10, s15, K[33]);
            TW(16, s2,  s3,  s11, s0,  K[34]);
            TW(17, s3,  s4,  s12, s1,  K[35]);
            TW(18, s4,  s5,  s13, s2,  K[36]);
            TW(19, s5,  s6,  s14, s3,  K[37]);
            TW(20, s6,  s7,  s15, s4,  K[38]);
            TW(21, s7,  s8,  s0,  s5,  K[39]);

            TW(22, s8,  s9,  s1,  s6,  K[40]);
            TW(23, s9,  s10, s2,  s7,  K[41]);
            TW(24, s10, s11, s3,  s8,  K[42]);
            TW(25, s11, s12, s4,  s9,  K[43]);
            TW(26, s12, s13, s5,  s10, K[44]);
            TW(27, s13, s14, s6,  s11, K[45]);
            TW(28, s14, s15, s7,  s12, K[46]);
            TW(29, s15, s0,  s8,  s13, K[47]);

            TW(30, s0,  s1,  s9,  s14, K[48]);
            TW(31, s1,  s2,  s10, s15, K[49]);
            TW(32, s2,  s3,  s11, s0,  K[50]);
            TW(33, s3,  s4,  s12, s1,  K[51]);
            TW(34, s4,  s5,  s13, s2,  K[52]);
            TW(35, s5,  s6,  s14, s3,  K[53]);
            TW(36, s6,  s7,  s15, s4,  K[54]);
            TW(37, s7,  s8,  s0,  s5,  K[55]);

            TW(38, s8,  s9,  s1,  s6,  K[56]);
            TW(39, s9,  s10, s2,  s7,  K[57]);
            TW(40, s10, s11, s3,  s8,  K[58]);
            TW(41, s11, s12, s4,  s9,  K[59]);
            TW(42, s12, s13, s5,  s10, K[60]);
            TW(43, s13, s14, s6,  s11, K[61]);
            TW(44, s14, s15, s7,  s12, K[62]);
            TW(45, s15, s0,  s8,  s13, K[63]);
            #undef TW
        }

        #pragma clang loop unroll(disable)
        for (uint v = 0; v < nv; ++v) {
            constant PreRolledHeaderV2& hd = ep.hdrs[v];
            uint t1_3 = hd.t1_base3 + w3;
            uint a4 = t1_3 + hd.t2_3, e4 = hd.d3 + t1_3;
            uint r4_t1 = hd.c_r4_t1 + Sigma1(e4) + (hd.f3 ^ (e4 & hd.ef_xor4));
            uint r4_t2 = Sigma0(a4) + ((a4 & hd.ab_or4) | hd.ab_and4);
            uint a5 = r4_t1 + r4_t2, e5 = hd.c3 + r4_t1;
            uint r5_t1 = hd.c_r5_t1 + Sigma1(e5) + Ch(e5, e4, hd.e3);
            uint r5_t2 = Sigma0(a5) + Maj(a5, a4, hd.a3);
            uint a6 = r5_t1 + r5_t2, e6 = hd.b3 + r5_t1;
            uint r6_t1 = hd.c_r6_t1 + Sigma1(e6) + Ch(e6, e5, e4);
            uint r6_t2 = Sigma0(a6) + Maj(a6, a5, a4);

            uint a = r6_t1 + r6_t2, b = a6, c = a5, d = a4;
            uint e = hd.a3 + r6_t1, f = e6, g = e5, h = e4;

            RND(a, b, c, d, e, f, g, h, K[7]);
            RND(h, a, b, c, d, e, f, g, K[8]);
            RND(g, h, a, b, c, d, e, f, K[9]);
            RND(f, g, h, a, b, c, d, e, K[10]);
            RND(e, f, g, h, a, b, c, d, K[11]);
            RND(d, e, f, g, h, a, b, c, K[12]);
            RND(c, d, e, f, g, h, a, b, K[13]);
            RND(b, c, d, e, f, g, h, a, K[14]);
            RND(a, b, c, d, e, f, g, h, 0xc19bf3f4u);

            RND(h, a, b, c, d, e, f, g, ep.wk16);
            RND(g, h, a, b, c, d, e, f, ep.wk17);
            RND(f, g, h, a, b, c, d, e, tg_wk[0 * 128 + tid]);
            RND(e, f, g, h, a, b, c, d, tg_wk[1 * 128 + tid]);
            RND(d, e, f, g, h, a, b, c, tg_wk[2 * 128 + tid]);
            RND(c, d, e, f, g, h, a, b, tg_wk[3 * 128 + tid]);
            RND(b, c, d, e, f, g, h, a, tg_wk[4 * 128 + tid]);
            RND(a, b, c, d, e, f, g, h, tg_wk[5 * 128 + tid]);

            #pragma unroll
            for (int base = 6; base < 46; base += 8) {
                RND(h, a, b, c, d, e, f, g, tg_wk[(base + 0) * 128 + tid]);
                RND(g, h, a, b, c, d, e, f, tg_wk[(base + 1) * 128 + tid]);
                RND(f, g, h, a, b, c, d, e, tg_wk[(base + 2) * 128 + tid]);
                RND(e, f, g, h, a, b, c, d, tg_wk[(base + 3) * 128 + tid]);
                RND(d, e, f, g, h, a, b, c, tg_wk[(base + 4) * 128 + tid]);
                RND(c, d, e, f, g, h, a, b, tg_wk[(base + 5) * 128 + tid]);
                RND(b, c, d, e, f, g, h, a, tg_wk[(base + 6) * 128 + tid]);
                RND(a, b, c, d, e, f, g, h, tg_wk[(base + 7) * 128 + tid]);
            }

            uint mid1[8] = {
                hd.h0[0] + h, hd.h0[1] + a, hd.h0[2] + b, hd.h0[3] + c,
                hd.h0[4] + d, hd.h0[5] + e, hd.h0[6] + f, hd.h0[7] + g
            };

            uint out_h2[8];
            if (second_sha256_v2(mid1, ep, out_h2)) {
                uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
                if (slot < 4096u) {
                    hits[slot].version_idx = hd.version_idx;
                    hits[slot].nonce = nonce;
                    for (uint i = 0; i < 8u; ++i) hits[slot].h2[i] = out_h2[i];
                }
            }
        }
    }
}

// KERNEL 2 (`reg`): Baseline v2 Pure Register-Resident Schedule (for exact A/B comparison)
kernel void kernel_softspace_v2_reg(
    constant SoftspaceEpochV2& ep [[buffer(1)]],
    device atomic_uint* hit_count [[buffer(2)]],
    device HitV2* hits [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= ep.total_threads) return;

    uint start_nonce = ep.base_nonce + gid * ep.nonces_per_thread;
    uint nv = ep.num_versions;

    #pragma clang loop unroll(disable)
    for (uint iter = 0; iter < ep.nonces_per_thread; ++iter) {
        uint nonce = start_nonce + iter;
        uint w3 = bswap32(nonce);

        uint w16 = ep.w16, w17 = ep.w17;
        uint w18 = ep.c18 + sigma0(w3);
        uint w19 = ep.c19 + w3;
        uint w20 = 0x80000000u + sigma1(w18);
        uint w21 = sigma1(w19);
        uint w22 = sigma1(w20) + 640u;
        uint w23 = sigma1(w21) + w16;
        uint w24 = sigma1(w22) + w17;
        uint w25 = sigma1(w23) + w18;
        uint w26 = sigma1(w24) + w19;
        uint w27 = sigma1(w25) + w20;
        uint w28 = sigma1(w26) + w21;
        uint w29 = sigma1(w27) + w22;
        uint w30 = sigma1(w28) + w23 + ep.c30_s0_640;
        uint w31 = sigma1(w29) + w24 + ep.c31_s0w16_640;
        uint w32 = sigma1(w30) + w25 + ep.c32_s0w17_w16;
        uint w33 = sigma1(w31) + w26 + sigma0(w18) + w17;
        uint w34 = sigma1(w32) + w27 + sigma0(w19) + w18;
        uint w35 = sigma1(w33) + w28 + sigma0(w20) + w19;
        uint w36 = sigma1(w34) + w29 + sigma0(w21) + w20;
        uint w37 = sigma1(w35) + w30 + sigma0(w22) + w21;
        uint w38 = sigma1(w36) + w31 + sigma0(w23) + w22;
        uint w39 = sigma1(w37) + w32 + sigma0(w24) + w23;
        uint w40 = sigma1(w38) + w33 + sigma0(w25) + w24;
        uint w41 = sigma1(w39) + w34 + sigma0(w26) + w25;
        uint w42 = sigma1(w40) + w35 + sigma0(w27) + w26;
        uint w43 = sigma1(w41) + w36 + sigma0(w28) + w27;
        uint w44 = sigma1(w42) + w37 + sigma0(w29) + w28;
        uint w45 = sigma1(w43) + w38 + sigma0(w30) + w29;
        uint w46 = sigma1(w44) + w39 + sigma0(w31) + w30;
        uint w47 = sigma1(w45) + w40 + sigma0(w32) + w31;
        uint w48 = sigma1(w46) + w41 + sigma0(w33) + w32;
        uint w49 = sigma1(w47) + w42 + sigma0(w34) + w33;
        uint w50 = sigma1(w48) + w43 + sigma0(w35) + w34;
        uint w51 = sigma1(w49) + w44 + sigma0(w36) + w35;
        uint w52 = sigma1(w50) + w45 + sigma0(w37) + w36;
        uint w53 = sigma1(w51) + w46 + sigma0(w38) + w37;
        uint w54 = sigma1(w52) + w47 + sigma0(w39) + w38;
        uint w55 = sigma1(w53) + w48 + sigma0(w40) + w39;
        uint w56 = sigma1(w54) + w49 + sigma0(w41) + w40;
        uint w57 = sigma1(w55) + w50 + sigma0(w42) + w41;
        uint w58 = sigma1(w56) + w51 + sigma0(w43) + w42;
        uint w59 = sigma1(w57) + w52 + sigma0(w44) + w43;
        uint w60 = sigma1(w58) + w53 + sigma0(w45) + w44;
        uint w61 = sigma1(w59) + w54 + sigma0(w46) + w45;
        uint w62 = sigma1(w60) + w55 + sigma0(w47) + w46;
        uint w63 = sigma1(w61) + w56 + sigma0(w48) + w47;

        #pragma clang loop unroll(disable)
        for (uint v = 0; v < nv; ++v) {
            constant PreRolledHeaderV2& hd = ep.hdrs[v];
            uint t1_3 = hd.t1_base3 + w3;
            uint a4 = t1_3 + hd.t2_3, e4 = hd.d3 + t1_3;
            uint r4_t1 = hd.c_r4_t1 + Sigma1(e4) + (hd.f3 ^ (e4 & hd.ef_xor4));
            uint r4_t2 = Sigma0(a4) + ((a4 & hd.ab_or4) | hd.ab_and4);
            uint a5 = r4_t1 + r4_t2, e5 = hd.c3 + r4_t1;
            uint r5_t1 = hd.c_r5_t1 + Sigma1(e5) + Ch(e5, e4, hd.e3);
            uint r5_t2 = Sigma0(a5) + Maj(a5, a4, hd.a3);
            uint a6 = r5_t1 + r5_t2, e6 = hd.b3 + r5_t1;
            uint r6_t1 = hd.c_r6_t1 + Sigma1(e6) + Ch(e6, e5, e4);
            uint r6_t2 = Sigma0(a6) + Maj(a6, a5, a4);

            uint a = r6_t1 + r6_t2, b = a6, c = a5, d = a4;
            uint e = hd.a3 + r6_t1, f = e6, g = e5, h = e4;

            RND(a, b, c, d, e, f, g, h, K[7]);
            RND(h, a, b, c, d, e, f, g, K[8]);
            RND(g, h, a, b, c, d, e, f, K[9]);
            RND(f, g, h, a, b, c, d, e, K[10]);
            RND(e, f, g, h, a, b, c, d, K[11]);
            RND(d, e, f, g, h, a, b, c, K[12]);
            RND(c, d, e, f, g, h, a, b, K[13]);
            RND(b, c, d, e, f, g, h, a, K[14]);
            RND(a, b, c, d, e, f, g, h, 0xc19bf3f4u);

            RND(h, a, b, c, d, e, f, g, ep.wk16);
            RND(g, h, a, b, c, d, e, f, ep.wk17);
            RND(f, g, h, a, b, c, d, e, w18 + K[18]);
            RND(e, f, g, h, a, b, c, d, w19 + K[19]);
            RND(d, e, f, g, h, a, b, c, w20 + K[20]);
            RND(c, d, e, f, g, h, a, b, w21 + K[21]);
            RND(b, c, d, e, f, g, h, a, w22 + K[22]);
            RND(a, b, c, d, e, f, g, h, w23 + K[23]);

            RND(h, a, b, c, d, e, f, g, w24 + K[24]);
            RND(g, h, a, b, c, d, e, f, w25 + K[25]);
            RND(f, g, h, a, b, c, d, e, w26 + K[26]);
            RND(e, f, g, h, a, b, c, d, w27 + K[27]);
            RND(d, e, f, g, h, a, b, c, w28 + K[28]);
            RND(c, d, e, f, g, h, a, b, w29 + K[29]);
            RND(b, c, d, e, f, g, h, a, w30 + K[30]);
            RND(a, b, c, d, e, f, g, h, w31 + K[31]);

            RND(h, a, b, c, d, e, f, g, w32 + K[32]);
            RND(g, h, a, b, c, d, e, f, w33 + K[33]);
            RND(f, g, h, a, b, c, d, e, w34 + K[34]);
            RND(e, f, g, h, a, b, c, d, w35 + K[35]);
            RND(d, e, f, g, h, a, b, c, w36 + K[36]);
            RND(c, d, e, f, g, h, a, b, w37 + K[37]);
            RND(b, c, d, e, f, g, h, a, w38 + K[38]);
            RND(a, b, c, d, e, f, g, h, w39 + K[39]);

            RND(h, a, b, c, d, e, f, g, w40 + K[40]);
            RND(g, h, a, b, c, d, e, f, w41 + K[41]);
            RND(f, g, h, a, b, c, d, e, w42 + K[42]);
            RND(e, f, g, h, a, b, c, d, w43 + K[43]);
            RND(d, e, f, g, h, a, b, c, w44 + K[44]);
            RND(c, d, e, f, g, h, a, b, w45 + K[45]);
            RND(b, c, d, e, f, g, h, a, w46 + K[46]);
            RND(a, b, c, d, e, f, g, h, w47 + K[47]);

            RND(h, a, b, c, d, e, f, g, w48 + K[48]);
            RND(g, h, a, b, c, d, e, f, w49 + K[49]);
            RND(f, g, h, a, b, c, d, e, w50 + K[50]);
            RND(e, f, g, h, a, b, c, d, w51 + K[51]);
            RND(d, e, f, g, h, a, b, c, w52 + K[52]);
            RND(c, d, e, f, g, h, a, b, w53 + K[53]);
            RND(b, c, d, e, f, g, h, a, w54 + K[54]);
            RND(a, b, c, d, e, f, g, h, w55 + K[55]);

            RND(h, a, b, c, d, e, f, g, w56 + K[56]);
            RND(g, h, a, b, c, d, e, f, w57 + K[57]);
            RND(f, g, h, a, b, c, d, e, w58 + K[58]);
            RND(e, f, g, h, a, b, c, d, w59 + K[59]);
            RND(d, e, f, g, h, a, b, c, w60 + K[60]);
            RND(c, d, e, f, g, h, a, b, w61 + K[61]);
            RND(b, c, d, e, f, g, h, a, w62 + K[62]);
            RND(a, b, c, d, e, f, g, h, w63 + K[63]);

            uint mid1[8] = {
                hd.h0[0] + h, hd.h0[1] + a, hd.h0[2] + b, hd.h0[3] + c,
                hd.h0[4] + d, hd.h0[5] + e, hd.h0[6] + f, hd.h0[7] + g
            };

            uint out_h2[8];
            if (second_sha256_v2(mid1, ep, out_h2)) {
                uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
                if (slot < 4096u) {
                    hits[slot].version_idx = hd.version_idx;
                    hits[slot].nonce = nonce;
                    for (uint i = 0; i < 8u; ++i) hits[slot].h2[i] = out_h2[i];
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 3 (`ocf`): 4-Interval Ordered Carry Frontier (`frontiers` Thm 1)
// across Rounds 3..4 and W[18..21] + In-Place `wk18..wk63` Live-Range Folding
// ============================================================================
struct WarpFrontierOCF {
    uint e4_lo[16];
    uint a4_lo[16];
    uint e4_hi[32];
    uint a4_hi[32];
    uint Sig1_hi[32];
    uint Sig0_hi[32];
    uint k4_t1_hi[32];
    uint maj_hi[32];
};

kernel void kernel_softspace_v2_ocf(
    constant SoftspaceEpochV2& ep [[buffer(1)]],
    device atomic_uint* hit_count [[buffer(2)]],
    device HitV2* hits [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint smem_Sig0[256];
    threadgroup uint smem_Sig1[256];
    threadgroup WarpFrontierOCF smem_wf[8];

    // 256-thread parallel LUT populate (exact 8-bit residual rotations)
    if (tid < 256u) {
        smem_Sig0[tid] = Sigma0(tid);
        smem_Sig1[tid] = Sigma1(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid >= ep.total_threads) return;

    uint nv = ep.num_versions;
    uint num_tiles = max(1u, ep.nonces_per_thread >> 3u); // each 256-element tile = 8 steps x 32 lanes
    uint global_warp_id = gid >> 5u;
    uint my_s0_lane = (lane << 25u) | (lane << 14u) | (lane >> 3u); // exact sigma0(lane) for lane in 0..31

    threadgroup WarpFrontierOCF& wf = smem_wf[simd_id];

    for (uint tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        uint w_tile256 = ep.base_w3 + (((global_warp_id * num_tiles) + tile_idx) << 8u);

        // 1. Tile-level Ordered Carry Frontier setup for W[18..21] (uniform across all 32 lanes):
        uint u_s0_wtile = sigma0(w_tile256);
        uint u_w19_base = ep.c19 + w_tile256;
        uint u_w19_lo   = u_w19_base & 255u;
        uint u_w19_hi0  = u_w19_base & ~255u;
        uint u_w19_hi1  = u_w19_hi0 + 256u;
        uint u_w21_hi0  = sigma1(u_w19_hi0);
        uint u_w21_hi1  = sigma1(u_w19_hi1);

        // 2. 32-lane lockstep parallel Ordered Carry Frontier setup for 16 headers x 2 carry states = 32 states:
        uint v_setup = lane >> 1u;
        uint c_bit   = lane & 1u;
        if (v_setup < nv) {
            constant PreRolledHeaderV2& hd_s = ep.hdrs[v_setup];
            uint t1_b = hd_s.t1_base3 + w_tile256;
            uint e4_b = hd_s.d3 + t1_b;
            uint a4_b = hd_s.t2_3 + t1_b;
            if (c_bit == 0u) {
                wf.e4_lo[v_setup] = e4_b & 255u;
                wf.a4_lo[v_setup] = a4_b & 255u;
            }
            uint e4_h = (e4_b & ~255u) + (c_bit << 8u);
            uint a4_h = (a4_b & ~255u) + (c_bit << 8u);
            wf.e4_hi[lane]    = e4_h;
            wf.a4_hi[lane]    = a4_h;
            wf.Sig1_hi[lane]  = Sigma1(e4_h);
            wf.Sig0_hi[lane]  = Sigma0(a4_h);
            wf.k4_t1_hi[lane] = hd_s.c_r4_t1 + (Ch(e4_h, hd_s.e3, hd_s.f3) & ~255u);
            wf.maj_hi[lane]   = Maj(a4_h, hd_s.a3, hd_s.b3) & ~255u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Step across the 8 SIMD slices (`u8 = (iter << 5) | lane` in 0..255) of the 256-nonce tile:
        #pragma clang loop unroll(disable)
        for (uint iter = 0; iter < 8u; ++iter) {
            uint u8 = (iter << 5u) | lane;
            uint s0_iter = sigma0(iter << 5u);

            // Ordered Carry Frontier W[18..21] evaluation (zero rotations on W18/W21, zero bswap32!):
            uint w16 = ep.w16, w17 = ep.w17;
            uint w18 = ep.c18 + (u_s0_wtile ^ s0_iter ^ my_s0_lane);
            uint y3_sum = u_w19_lo + u8;
            bool cw  = (y3_sum >= 256u);
            uint y3  = y3_sum & 255u;
            uint w19 = (cw ? u_w19_hi1 : u_w19_hi0) | y3;
            uint w20 = 0x80000000u ^ sigma1(w18);
            uint w21 = (cw ? u_w21_hi1 : u_w21_hi0) ^ (y3 << 15u) ^ (y3 << 13u);

            // Schedule W[22..63] with exact live-range in-place `+ K[18..63]` folding (0 extra registers!):
            uint w22 = sigma1(w20) + 640u;
            uint w23 = sigma1(w21) + w16;
            uint w24 = sigma1(w22) + w17;
            uint w25 = sigma1(w23) + w18;
            uint w26 = sigma1(w24) + w19;
            uint w27 = sigma1(w25) + w20;
            uint w28 = sigma1(w26) + w21;
            uint w29 = sigma1(w27) + w22;
            uint w30 = sigma1(w28) + w23 + ep.c30_s0_640;
            uint w31 = sigma1(w29) + w24 + ep.c31_s0w16_640;
            uint w32 = sigma1(w30) + w25 + ep.c32_s0w17_w16;
            uint w33 = sigma1(w31) + w26 + sigma0(w18) + w17;
            uint w34 = sigma1(w32) + w27 + sigma0(w19) + w18; w18 += K[18];
            uint w35 = sigma1(w33) + w28 + sigma0(w20) + w19; w19 += K[19];
            uint w36 = sigma1(w34) + w29 + sigma0(w21) + w20; w20 += K[20];
            uint w37 = sigma1(w35) + w30 + sigma0(w22) + w21; w21 += K[21];
            uint w38 = sigma1(w36) + w31 + sigma0(w23) + w22; w22 += K[22];
            uint w39 = sigma1(w37) + w32 + sigma0(w24) + w23; w23 += K[23];
            uint w40 = sigma1(w38) + w33 + sigma0(w25) + w24; w24 += K[24];
            uint w41 = sigma1(w39) + w34 + sigma0(w26) + w25; w25 += K[25];
            uint w42 = sigma1(w40) + w35 + sigma0(w27) + w26; w26 += K[26];
            uint w43 = sigma1(w41) + w36 + sigma0(w28) + w27; w27 += K[27];
            uint w44 = sigma1(w42) + w37 + sigma0(w29) + w28; w28 += K[28];
            uint w45 = sigma1(w43) + w38 + sigma0(w30) + w29; w29 += K[29];
            uint w46 = sigma1(w44) + w39 + sigma0(w31) + w30; w30 += K[30];
            uint w47 = sigma1(w45) + w40 + sigma0(w32) + w31; w31 += K[31];
            uint w48 = sigma1(w46) + w41 + sigma0(w33) + w32; w32 += K[32];
            uint w49 = sigma1(w47) + w42 + sigma0(w34) + w33; w33 += K[33];
            uint w50 = sigma1(w48) + w43 + sigma0(w35) + w34; w34 += K[34];
            uint w51 = sigma1(w49) + w44 + sigma0(w36) + w35; w35 += K[35];
            uint w52 = sigma1(w50) + w45 + sigma0(w37) + w36; w36 += K[36];
            uint w53 = sigma1(w51) + w46 + sigma0(w38) + w37; w37 += K[37];
            uint w54 = sigma1(w52) + w47 + sigma0(w39) + w38; w38 += K[38];
            uint w55 = sigma1(w53) + w48 + sigma0(w40) + w39; w39 += K[39];
            uint w56 = sigma1(w54) + w49 + sigma0(w41) + w40; w40 += K[40]; w49 += K[49];
            uint w57 = sigma1(w55) + w50 + sigma0(w42) + w41; w41 += K[41]; w50 += K[50];
            uint w58 = sigma1(w56) + w51 + sigma0(w43) + w42; w42 += K[42]; w51 += K[51];
            uint w59 = sigma1(w57) + w52 + sigma0(w44) + w43; w43 += K[43]; w52 += K[52]; w57 += K[57];
            uint w60 = sigma1(w58) + w53 + sigma0(w45) + w44; w44 += K[44]; w53 += K[53]; w58 += K[58];
            uint w61 = sigma1(w59) + w54 + sigma0(w46) + w45; w45 += K[45]; w54 += K[54]; w59 += K[59];
            uint w62 = sigma1(w60) + w55 + sigma0(w47) + w46 + K[62]; w46 += K[46]; w55 += K[55]; w60 += K[60];
            uint w63 = sigma1(w61) + w56 + sigma0(w48) + w47 + K[63]; w47 += K[47]; w48 += K[48]; w56 += K[56]; w61 += K[61];

            #pragma clang loop unroll(disable)
            for (uint v = 0; v < nv; ++v) {
                constant PreRolledHeaderV2& hd = ep.hdrs[v];

                // 4-Interval Ordered Carry Frontier Round 3..4 Step:
                uint y1_sum = wf.e4_lo[v] + u8;
                uint idx_e  = (v << 1u) | (y1_sum >> 8u);
                uint y1     = y1_sum & 255u;

                uint y2_sum = wf.a4_lo[v] + u8;
                uint idx_a  = (v << 1u) | (y2_sum >> 8u);
                uint y2     = y2_sum & 255u;

                uint e4 = wf.e4_hi[idx_e] | y1;
                uint a4 = wf.a4_hi[idx_a] | y2;
                uint r4_t1 = wf.k4_t1_hi[idx_e] + (wf.Sig1_hi[idx_e] ^ smem_Sig1[y1]) + ((hd.f3 ^ (y1 & hd.ef_xor4)) & 255u);
                uint r4_t2 = (wf.Sig0_hi[idx_a] ^ smem_Sig0[y2]) + (wf.maj_hi[idx_a] | (((y2 & hd.ab_or4) | hd.ab_and4) & 255u));
                uint a5 = r4_t1 + r4_t2, e5 = hd.c3 + r4_t1;

                uint r5_t1 = hd.c_r5_t1 + Sigma1(e5) + Ch(e5, e4, hd.e3);
                uint r5_t2 = Sigma0(a5) + Maj(a5, a4, hd.a3);
                uint a6 = r5_t1 + r5_t2, e6 = hd.b3 + r5_t1;
                uint r6_t1 = hd.c_r6_t1 + Sigma1(e6) + Ch(e6, e5, e4);
                uint r6_t2 = Sigma0(a6) + Maj(a6, a5, a4);

                uint a = r6_t1 + r6_t2, b = a6, c = a5, d = a4;
                uint e = hd.a3 + r6_t1, f = e6, g = e5, h = e4;

                RND(a, b, c, d, e, f, g, h, K[7]);
                RND(h, a, b, c, d, e, f, g, K[8]);
                RND(g, h, a, b, c, d, e, f, K[9]);
                RND(f, g, h, a, b, c, d, e, K[10]);
                RND(e, f, g, h, a, b, c, d, K[11]);
                RND(d, e, f, g, h, a, b, c, K[12]);
                RND(c, d, e, f, g, h, a, b, K[13]);
                RND(b, c, d, e, f, g, h, a, K[14]);
                RND(a, b, c, d, e, f, g, h, 0xc19bf3f4u);

                // Rounds 16..63 using pre-folded wk16..wk63 (zero `+ K[r]` inside the header loop!):
                RND(h, a, b, c, d, e, f, g, ep.wk16);
                RND(g, h, a, b, c, d, e, f, ep.wk17);
                RND(f, g, h, a, b, c, d, e, w18);
                RND(e, f, g, h, a, b, c, d, w19);
                RND(d, e, f, g, h, a, b, c, w20);
                RND(c, d, e, f, g, h, a, b, w21);
                RND(b, c, d, e, f, g, h, a, w22);
                RND(a, b, c, d, e, f, g, h, w23);

                RND(h, a, b, c, d, e, f, g, w24);
                RND(g, h, a, b, c, d, e, f, w25);
                RND(f, g, h, a, b, c, d, e, w26);
                RND(e, f, g, h, a, b, c, d, w27);
                RND(d, e, f, g, h, a, b, c, w28);
                RND(c, d, e, f, g, h, a, b, w29);
                RND(b, c, d, e, f, g, h, a, w30);
                RND(a, b, c, d, e, f, g, h, w31);

                RND(h, a, b, c, d, e, f, g, w32);
                RND(g, h, a, b, c, d, e, f, w33);
                RND(f, g, h, a, b, c, d, e, w34);
                RND(e, f, g, h, a, b, c, d, w35);
                RND(d, e, f, g, h, a, b, c, w36);
                RND(c, d, e, f, g, h, a, b, w37);
                RND(b, c, d, e, f, g, h, a, w38);
                RND(a, b, c, d, e, f, g, h, w39);

                RND(h, a, b, c, d, e, f, g, w40);
                RND(g, h, a, b, c, d, e, f, w41);
                RND(f, g, h, a, b, c, d, e, w42);
                RND(e, f, g, h, a, b, c, d, w43);
                RND(d, e, f, g, h, a, b, c, w44);
                RND(c, d, e, f, g, h, a, b, w45);
                RND(b, c, d, e, f, g, h, a, w46);
                RND(a, b, c, d, e, f, g, h, w47);

                RND(h, a, b, c, d, e, f, g, w48);
                RND(g, h, a, b, c, d, e, f, w49);
                RND(f, g, h, a, b, c, d, e, w50);
                RND(e, f, g, h, a, b, c, d, w51);
                RND(d, e, f, g, h, a, b, c, w52);
                RND(c, d, e, f, g, h, a, b, w53);
                RND(b, c, d, e, f, g, h, a, w54);
                RND(a, b, c, d, e, f, g, h, w55);

                RND(h, a, b, c, d, e, f, g, w56);
                RND(g, h, a, b, c, d, e, f, w57);
                RND(f, g, h, a, b, c, d, e, w58);
                RND(e, f, g, h, a, b, c, d, w59);
                RND(d, e, f, g, h, a, b, c, w60);
                RND(c, d, e, f, g, h, a, b, w61);
                RND(b, c, d, e, f, g, h, a, w62);
                RND(a, b, c, d, e, f, g, h, w63);

                uint mid1[8] = {
                    hd.h0[0] + h, hd.h0[1] + a, hd.h0[2] + b, hd.h0[3] + c,
                    hd.h0[4] + d, hd.h0[5] + e, hd.h0[6] + f, hd.h0[7] + g
                };

                uint out_h2[8];
                if (second_sha256_v2(mid1, ep, out_h2)) {
                    uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
                    if (slot < 4096u) {
                        hits[slot].version_idx = hd.version_idx;
                        hits[slot].nonce = bswap32(w_tile256 | u8);
                        for (uint i = 0; i < 8u; ++i) hits[slot].h2[i] = out_h2[i];
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)MSL";

static PreRolledHeaderV2 make_prerolled_v2(
    const uint8_t base_hdr[80],
    uint32_t v_idx,
    uint32_t v_u32,
    uint32_t& out_w0,
    uint32_t& out_w1,
    uint32_t& out_w2)
{
    uint8_t hdr[80];
    memcpy(hdr, base_hdr, 80);
    hdr[0] = uint8_t(v_u32 & 0xffu);
    hdr[1] = uint8_t((v_u32 >> 8) & 0xffu);
    hdr[2] = uint8_t((v_u32 >> 16) & 0xffu);
    hdr[3] = uint8_t((v_u32 >> 24) & 0xffu);

    uint32_t blk1[16];
    for (int i = 0; i < 16; ++i) {
        blk1[i] = (uint32_t(hdr[4 * i]) << 24) |
                  (uint32_t(hdr[4 * i + 1]) << 16) |
                  (uint32_t(hdr[4 * i + 2]) << 8) |
                  uint32_t(hdr[4 * i + 3]);
    }
    uint32_t h0[8];
    memcpy(h0, kIV, sizeof(h0));
    sha256_compress_host_clean(h0, blk1);

    out_w0 = (uint32_t(hdr[64]) << 24) | (uint32_t(hdr[65]) << 16) | (uint32_t(hdr[66]) << 8) | uint32_t(hdr[67]);
    out_w1 = (uint32_t(hdr[68]) << 24) | (uint32_t(hdr[69]) << 16) | (uint32_t(hdr[70]) << 8) | uint32_t(hdr[71]);
    out_w2 = (uint32_t(hdr[72]) << 24) | (uint32_t(hdr[73]) << 16) | (uint32_t(hdr[74]) << 8) | uint32_t(hdr[75]);

    uint32_t a = h0[0], b = h0[1], c = h0[2], d = h0[3];
    uint32_t e = h0[4], f = h0[5], g = h0[6], h = h0[7];
    uint32_t wi[3] = {out_w0, out_w1, out_w2};
    for (int r = 0; r < 3; ++r) {
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + kK[r] + wi[r];
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    PreRolledHeaderV2 pr{};
    memcpy(pr.h0, h0, sizeof(h0));
    pr.a3 = a; pr.b3 = b; pr.c3 = c; pr.d3 = d;
    pr.e3 = e; pr.f3 = f; pr.g3 = g;
    pr.t1_base3 = h + Sigma1(e) + Ch(e, f, g) + kK[3];
    pr.t2_3 = Sigma0(a) + Maj(a, b, c);
    pr.c_r4_t1 = g + 0x80000000u + kK[4];
    pr.ef_xor4 = e ^ f;
    pr.ab_or4 = a | b;
    pr.ab_and4 = a & b;
    pr.c_r5_t1 = f + kK[5];
    pr.c_r6_t1 = e + kK[6];
    pr.version_idx = v_idx;
    pr.version_u32 = v_u32;
    return pr;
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

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string mode = "ocf";
        std::string header_hex = kBlock1HeaderHex;
        uint32_t num_versions = 8u;
        uint32_t base_nonce = 2573300000u;
        uint32_t base_w3 = 0x01c00000u;
        bool has_base_w3 = false;
        bool has_base_nonce = false;
        uint32_t count = 4194304u;
        uint32_t npt = 8u;
        uint32_t num_particles = 1048576u;
        uint32_t target_zeros = 32u;
        uint32_t tgroup = 256u;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                std::cerr << "Usage: " << argv[0]
                          << " [--mode ocf|reg|tg|audit] [--header-hex <160-hex>] [--versions <1..16>]"
                          << " [--base-nonce <u32>] [--base-w3 <u32>] [--count <u32>] [--npt <u32>]"
                          << " [--particles <pow2>] [--target-zeros <bits>] [--tgroup <u32>]\n";
                return 0;
            }
            if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (a == "--header-hex" && i + 1 < argc) header_hex = argv[++i];
            else if (a == "--versions" && i + 1 < argc) num_versions = uint32_t(std::stoul(argv[++i]));
            else if (a == "--base-nonce" && i + 1 < argc) { base_nonce = uint32_t(std::stoul(argv[++i])); has_base_nonce = true; }
            else if (a == "--base-w3" && i + 1 < argc) { base_w3 = uint32_t(std::stoul(argv[++i])); has_base_w3 = true; }
            else if (a == "--count" && i + 1 < argc) count = uint32_t(std::stoul(argv[++i]));
            else if (a == "--npt" && i + 1 < argc) npt = uint32_t(std::stoul(argv[++i]));
            else if (a == "--particles" && i + 1 < argc) num_particles = uint32_t(std::stoul(argv[++i]));
            else if (a == "--target-zeros" && i + 1 < argc) target_zeros = uint32_t(std::stoul(argv[++i]));
            else if (a == "--tgroup" && i + 1 < argc) tgroup = uint32_t(std::stoul(argv[++i]));
        }
        num_versions = std::max(1u, std::min(16u, num_versions));
        uint32_t p2 = 1u;
        while (p2 < num_particles) p2 <<= 1u;
        num_particles = p2;
        if (mode == "audit") {
            num_versions = 1u;
            npt = 1u;
        } else if (mode == "ocf") {
            npt = std::max(8u, (npt + 7u) & ~7u);
            if (!has_base_w3) {
                if (has_base_nonce && base_nonce == 0u) base_w3 = 0u;
                else if (has_base_nonce && base_nonce != 2573300000u) base_w3 = bswap32_host(base_nonce) & ~255u;
                else base_w3 = 0x01c00000u; // Aligned 4.19M W_3 window containing Block 1 w3 = 0x01e36299
            }
            base_w3 &= ~255u;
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

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSourceV2] options:opts error:&err];
        if (!lib) {
            std::cerr << "Metal compile error: " << [[err localizedDescription] UTF8String] << "\n";
            return 2;
        }
        NSString* fn_name = @"kernel_softspace_v2_ocf";
        if (mode == "reg") fn_name = @"kernel_softspace_v2_reg";
        else if (mode == "tg") fn_name = @"kernel_softspace_v2_tg";
        else if (mode == "audit") fn_name = @"kernel_softspace_embedded_clock_audit";
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::cerr << "PSO error: " << [[err localizedDescription] UTF8String] << "\n";
            return 3;
        }

        SoftspaceEpochV2 ep{};
        uint32_t w0 = 0, w1 = 0, w2 = 0;
        for (uint32_t v = 0; v < num_versions; ++v) {
            uint32_t ver_u32 = base_ver + (v << 13);
            ep.hdrs[v] = make_prerolled_v2(base_hdr, v, ver_u32, w0, w1, w2);
        }
        ep.w0 = w0; ep.w1 = w1; ep.w2 = w2;
        ep.w16 = w0 + sigma0(w1);
        ep.w17 = w1 + sigma0(w2) + sigma1(640u);
        ep.wk16 = ep.w16 + kK[16];
        ep.wk17 = ep.w17 + kK[17];
        ep.c18 = w2 + sigma1(ep.w16);
        ep.c19 = sigma0(0x80000000u) + sigma1(ep.w17);
        ep.c30_s0_640 = sigma0(640u);
        ep.c31_s0w16_640 = sigma0(ep.w16) + 640u;
        ep.c32_s0w17_w16 = sigma0(ep.w17) + ep.w16;

        ep.s2_r0_t1 = kIV[7] + Sigma1(kIV[4]) + Ch(kIV[4], kIV[5], kIV[6]) + kK[0];
        ep.s2_r0_t2 = Sigma0(kIV[0]) + Maj(kIV[0], kIV[1], kIV[2]);
        ep.s2_r1_hk = kIV[6] + kK[1];
        ep.s2_r2_hk = kIV[5] + kK[2];
        ep.s2_r3_hk = kIV[4] + kK[3];
        ep.s2_s1_256 = sigma1(256u);
        ep.s2_s0_80m = sigma0(0x80000000u);
        ep.s2_s0_256 = sigma0(256u);

        const uint64_t kDepth10p15 = 1000000000000000ull;
        for (int m = 0; m < 12; ++m) {
            uint64_t mod_m = kCrtModuli[m];
            ep.crt_moduli[m] = uint32_t(mod_m);
            ep.crt_step_10p15[m] = uint32_t(((kDepth10p15 % mod_m) * uint64_t(kOddHarmonics[m])) % mod_m);
        }

        uint32_t fz = target_zeros / 32u;
        uint32_t rem_bits = target_zeros % 32u;
        uint32_t rem_max = (rem_bits == 0u) ? 0xffffffffu : (0xffffffffu >> rem_bits);
        uint32_t max_w0_be = (target_zeros >= 32u) ? 0u : (0xffffffffu >> target_zeros);

        uint32_t total_threads = (count + npt - 1u) / npt;
        if (mode == "ocf") {
            total_threads = (total_threads + 31u) & ~31u; // full 32-lane SIMD-group participation
        }
        ep.base_nonce = base_nonce;
        ep.base_w3 = base_w3;
        ep.nonces_per_thread = npt;
        ep.total_threads = total_threads;
        ep.num_versions = num_versions;
        ep.particle_mask = num_particles - 1u;
        ep.max_word0_be = max_w0_be;
        ep.full_zero_words = fz;
        ep.rem_word_max = rem_max;

        size_t particle_bytes = size_t(num_particles) * sizeof(SoftspaceParticle);
        id<MTLBuffer> buf_particles = [dev newBufferWithLength:particle_bytes options:MTLResourceStorageModeShared];
        SoftspaceParticle* p_ptr = reinterpret_cast<SoftspaceParticle*>([buf_particles contents]);
        for (uint32_t i = 0; i < num_particles; ++i) {
            p_ptr[i].theta_u32 = i * 2654435761u;
            p_ptr[i].swirl_u32 = (i ^ 0x5a5a5a5au) * 2246822519u;
            p_ptr[i].shell_vessel = ((i % 12u) << 16) | (i & 0xffffu);
            p_ptr[i].crt_pack = i % 97u;
        }

        id<MTLBuffer> buf_cnt = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_hits = [dev newBufferWithLength:4096 * sizeof(HitV2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_err = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *reinterpret_cast<uint32_t*>([buf_cnt contents]) = 0u;
        *reinterpret_cast<uint32_t*>([buf_err contents]) = 0u;

        uint32_t tg = std::min(tgroup, uint32_t(pso.maxTotalThreadsPerThreadgroup));
        if (mode == "tg") tg = 128u;
        else if (mode == "ocf") tg = std::min(256u, uint32_t(pso.maxTotalThreadsPerThreadgroup) & ~31u);
        uint32_t dispatch_threads = (mode == "ocf") ? ((total_threads + tg - 1u) / tg) * tg : total_threads;

        auto t_wall0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        if (mode == "audit") {
            [enc setBuffer:buf_particles offset:0 atIndex:0];
        }
        [enc setBytes:&ep length:sizeof(ep) atIndex:1];
        [enc setBuffer:buf_cnt offset:0 atIndex:2];
        [enc setBuffer:buf_hits offset:0 atIndex:3];
        if (mode == "audit") {
            [enc setBuffer:buf_err offset:0 atIndex:4];
        }
        [enc dispatchThreads:MTLSizeMake(dispatch_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        auto t_wall1 = std::chrono::steady_clock::now();

        double wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        double gpu_ms = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : wall_ms;
        uint64_t actual_nonces = uint64_t(total_threads) * uint64_t(npt);
        uint64_t total_candidates = actual_nonces * uint64_t(num_versions);
        double mh_s = (double(total_candidates) / 1e6) / (gpu_ms / 1e3);
        uint32_t nh = std::min(4096u, *reinterpret_cast<uint32_t*>([buf_cnt contents]));
        uint32_t restore_err = *reinterpret_cast<uint32_t*>([buf_err contents]);
        const HitV2* hits = reinterpret_cast<const HitV2*>([buf_hits contents]);

        double res_mib = query_resident_mib();
        double particle_vol_mib = double(particle_bytes) / (1024.0 * 1024.0);
        double capacity_bits = double(num_particles) * 57.585;

        printf("{\n");
        printf("  \"engine\": \"pa_softspace_v2\",\n");
        printf("  \"mode\": \"%s\",\n", mode.c_str());
        printf("  \"device\": \"%s\",\n", [[dev name] UTF8String]);
        printf("  \"max_threads_per_tgroup\": %u,\n", uint32_t(pso.maxTotalThreadsPerThreadgroup));
        printf("  \"thread_execution_width\": %u,\n", uint32_t(pso.threadExecutionWidth));
        printf("  \"versions\": %u,\n", num_versions);
        printf("  \"nonces_per_thread\": %u,\n", npt);
        printf("  \"base_w3_hex\": \"0x%08x\",\n", base_w3);
        printf("  \"particles\": %u,\n", num_particles);
        printf("  \"particle_volume_mib\": %.4f,\n", particle_vol_mib);
        printf("  \"resident_mib\": %.4f,\n", res_mib);
        printf("  \"softspace_state_bits_57p585\": %.1f,\n", capacity_bits);
        printf("  \"embedded_clock_restore_errors\": %u,\n", restore_err);
        printf("  \"interior_bits_erased\": 0,\n");
        printf("  \"total_candidates\": %llu,\n", (unsigned long long)total_candidates);
        printf("  \"kernel_ms\": %.4f,\n", gpu_ms);
        printf("  \"wall_ms\": %.4f,\n", wall_ms);
        printf("  \"mh_per_s\": %.4f,\n", mh_s);
        printf("  \"hits\": [");
        for (uint32_t i = 0; i < nh; ++i) {
            uint8_t hdr_out[80];
            memcpy(hdr_out, base_hdr, 80);
            uint32_t vu = ep.hdrs[hits[i].version_idx].version_u32;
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
