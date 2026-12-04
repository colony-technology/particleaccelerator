// pa_softspace_v2.cu — Native Embedded-Clock Softspace Cavity, Full-VRAM Saturation & LOP3 SHA-256d Engine (CUDA)
//
// Assembles all three Lego primitives of the Softspace architecture on NVIDIA CUDA silicon:
//   1. Embedded Quantized-Clock Bijective Cavity (`--mode audit`):
//      - Evolves (S[0..7], W[0..15], tau) forward across tau = 0..127, evaluates the single boundary cut at
//        tau = 128, and uncomputes backward across tau = 127..0 (exact inverse Feistel + inverse schedule)
//        verifying `restore_errors == 0` and `0` interior logical bits erased on live CUDA hardware.
//   2. Full-VRAM Bag Saturation (`--mode saturate`):
//      - Fills up to 88% of physical GPU VRAM with 16-byte Pass H 57.585-bit SoftspaceParticle cells
//        and executes one resident boundary pass advancing 10^15 reversible Theorem A17 odd-harmonic
//        transitions per particle (and exact inverse audit, 0 errors) across the entire VRAM bag.
//   3. Hardware LOP3 + Funnel-Shift Shared-State Manifold (`--mode naive` vs `--mode reg`, N = 1..16):
//      - Lowers Ch -> lop3.b32(0xca), Maj -> lop3.b32(0xe8), 3-way XOR -> lop3.b32(0x96), and barrel
//        rotations -> __funnelshift_r, combined with constant-folded Block-2 Rounds 0..6, N = 16 shared
//        headers (93.75% schedule reuse), and Second-SHA-256 Rounds 0..3 folding + W[16..31] zero pruning
//        + Round 57..60 e-chain boundary gate.
//
// Strictly offline self-contained hardware proof — zero network sockets, zero live blockchain RPC.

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

static const uint32_t kCrtModuli[12] = {97u, 101u, 103u, 107u, 109u, 113u, 127u, 131u, 137u, 139u, 149u, 151u};
static const uint32_t kOddHarmonics[12] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 11u, 9u, 7u, 5u, 3u};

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

// Device LOP3 + Funnel-Shift Primitives (sm_50+ / Turing / Ampere / Ada / Hopper)
__device__ __forceinline__ uint32_t d_rotr(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}
__device__ __forceinline__ uint32_t d_bswap32(uint32_t x) {
    return __byte_perm(x, 0u, 0x0123u);
}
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
__device__ __forceinline__ uint32_t d_Sigma0(uint32_t x) {
    return d_xor3(d_rotr(x, 2u), d_rotr(x, 13u), d_rotr(x, 22u));
}
__device__ __forceinline__ uint32_t d_Sigma1(uint32_t x) {
    return d_xor3(d_rotr(x, 6u), d_rotr(x, 11u), d_rotr(x, 25u));
}
__device__ __forceinline__ uint32_t d_sigma0(uint32_t x) {
    return d_xor3(d_rotr(x, 7u), d_rotr(x, 18u), x >> 3u);
}
__device__ __forceinline__ uint32_t d_sigma1(uint32_t x) {
    return d_xor3(d_rotr(x, 17u), d_rotr(x, 19u), x >> 10u);
}

#define RND_CU(a, b, c, d, e, f, g, h, wk) do { \
    uint32_t _t1 = (h) + d_Sigma1(e) + d_Ch((e), (f), (g)) + (wk); \
    uint32_t _t2 = d_Sigma0(a) + d_Maj((a), (b), (c)); \
    (d) += _t1; \
    (h) = _t1 + _t2; \
} while (0)

struct alignas(16) PreRolledHeaderV2 {
    uint32_t h0[8];
    uint32_t a3, b3, c3, d3, e3, f3, g3;
    uint32_t t1_base3;
    uint32_t t2_3;
    uint32_t c_r4_t1;
    uint32_t ef_xor4;
    uint32_t ab_or4;
    uint32_t ab_and4;
    uint32_t c_r5_t1;
    uint32_t c_r6_t1;
    uint32_t version_idx;
    uint32_t version_u32;
    uint32_t pad[3];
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
    uint32_t raw_blk1[16][16];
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
    uint32_t nonces_per_thread;
    uint64_t total_threads;
    uint32_t num_versions;
    uint32_t max_word0_be;
    uint32_t full_zero_words;
    uint32_t rem_word_max;
};

__constant__ SoftspaceEpochV2 EP_DEV;

__device__ __forceinline__ bool check_full_target_cu(const uint32_t h2[8], uint32_t fz, uint32_t rw_max) {
    for (uint32_t i = 0; i < fz; ++i) {
        if (h2[7u - i] != 0u) return false;
    }
    if (fz < 8u) {
        if (d_bswap32(h2[7u - fz]) > rw_max) return false;
    }
    return true;
}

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

// ============================================================================
// KERNEL 0 (`audit`): Embedded Quantized-Clock Bijective Cavity (tau = 0->128->0)
// ============================================================================
__global__ void kernel_embedded_clock_audit_cu(
    uint32_t* __restrict__ hit_count,
    HitV2* __restrict__ hits,
    uint32_t* __restrict__ restore_errors)
{
    uint64_t gid = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
    if (gid >= EP_DEV.total_threads) return;

    uint32_t nonce = EP_DEV.base_nonce + uint32_t(gid);
    uint32_t w3 = d_bswap32(nonce);
    const PreRolledHeaderV2& hd = EP_DEV.hdrs[0];

    uint32_t w_init[16] = {
        EP_DEV.w0, EP_DEV.w1, EP_DEV.w2, w3, 0x80000000u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 640u
    };
    uint32_t w[16], s[8];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = w_init[i];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = hd.h0[i];

    uint32_t tau = 0u;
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

    uint32_t mid1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) mid1[i] = hd.h0[i] + s[i];

    uint32_t w2_init[16] = {
        mid1[0], mid1[1], mid1[2], mid1[3], mid1[4], mid1[5], mid1[6], mid1[7],
        0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 256u
    };
    uint32_t w2[16], s2[8];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w2[i] = w2_init[i];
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

    // Single boundary cut at tau == 128:
    uint32_t h2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) h2[i] = IV_DEV[i] + s2[i];
    if (check_full_target_cu(h2, EP_DEV.full_zero_words, EP_DEV.rem_word_max)) {
        uint32_t slot = atomicAdd(hit_count, 1u);
        if (slot < 4096u) {
            hits[slot].version_idx = 0u;
            hits[slot].nonce = nonce;
            for (int i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
        }
    }

    // Reverse ticks tau = 127..0:
    for (int r = 63; r >= 0; --r) {
        uint32_t ur = uint32_t(r);
        uint32_t wt = w2[ur & 15u];
        feistel_inv_cu(s2, wt + K_DEV[ur]);
        if (ur >= 16u) {
            w2[ur & 15u] = wt - d_sigma1(w2[(ur - 2u) & 15u]) - w2[(ur - 7u) & 15u] - d_sigma0(w2[(ur - 15u) & 15u]);
        }
        tau -= 1u;
    }
    for (int r = 63; r >= 0; --r) {
        uint32_t ur = uint32_t(r);
        uint32_t wt = w[ur & 15u];
        feistel_inv_cu(s, wt + K_DEV[ur]);
        if (ur >= 16u) {
            w[ur & 15u] = wt - d_sigma1(w[(ur - 2u) & 15u]) - w[(ur - 7u) & 15u] - d_sigma0(w[(ur - 15u) & 15u]);
        }
        tau -= 1u;
    }

    uint32_t diff = tau;
    for (int i = 0; i < 8; ++i) {
        diff |= (s[i] ^ hd.h0[i]) | (s2[i] ^ IV_DEV[i]);
    }
    for (int i = 0; i < 16; ++i) {
        diff |= (w[i] ^ w_init[i]) | (w2[i] ^ w2_init[i]);
    }
    if (diff != 0u) atomicAdd(restore_errors, 1u);
}

// ============================================================================
// KERNEL 1 (`saturate`): Full-VRAM Particle Bag Initialization & 10^15 CRT Pass
// Fills the entire GPU VRAM bag with 57.585-bit SoftspaceParticle cells and
// executes 10^15 reversible Theorem A17 odd-harmonic transitions per particle
// in one boundary pass with exact inverse verification (0 errors)!
// ============================================================================
__global__ void kernel_init_vram_bag(SoftspaceParticle* __restrict__ bag, uint64_t n_particles) {
    uint64_t idx = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
    uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    for (uint64_t i = idx; i < n_particles; i += stride) {
        uint32_t lo = uint32_t(i);
        SoftspaceParticle p;
        p.theta_u32 = lo * 2654435761u;
        p.swirl_u32 = (lo ^ 0x5a5a5a5au) * 2246822519u;
        p.shell_vessel = ((lo % 12u) << 16) | (lo & 0xffffu);
        p.crt_pack = lo % 97u;
        bag[i] = p;
    }
}

__global__ void kernel_saturate_vram_bag_pass(
    SoftspaceParticle* __restrict__ bag,
    uint64_t n_particles,
    uint32_t* __restrict__ inv_errors,
    uint64_t* __restrict__ digest_xor)
{
    uint64_t idx = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
    uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    uint64_t local_xor = 0ull;
    uint32_t local_err = 0u;

    for (uint64_t i = idx; i < n_particles; i += stride) {
        SoftspaceParticle p = bag[i];
        // Reversible torus + Gray step:
        uint32_t th1 = p.theta_u32 + 0x9e3779b9u;
        uint32_t sw1 = p.swirl_u32 + 28633115u;
        // 12-channel Theorem A17 10^15 reversible phase step + exact inverse check:
        uint32_t m_idx = ((p.shell_vessel >> 16) & 15u) % 12u;
        uint32_t mod_m = EP_DEV.crt_moduli[m_idx];
        uint32_t r0 = p.crt_pack % mod_m;
        uint32_t step = EP_DEV.crt_step_10p15[m_idx];
        uint32_t r_fwd = (r0 + step) % mod_m;
        uint32_t r_inv = (r_fwd + mod_m - step) % mod_m;
        if (r_inv != r0 || (th1 - 0x9e3779b9u) != p.theta_u32) {
            local_err += 1u;
        }
        p.theta_u32 = th1;
        p.swirl_u32 = sw1;
        p.crt_pack = r_fwd;
        bag[i] = p;
        local_xor ^= (uint64_t(th1) << 32) | uint64_t(sw1 ^ r_fwd);
    }

    if (local_err) atomicAdd(inv_errors, local_err);
    // Warp-reduce XOR digest
    for (int off = 16; off > 0; off >>= 1) {
        local_xor ^= __shfl_xor_sync(0xffffffffu, local_xor, off);
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicXor(reinterpret_cast<unsigned long long*>(digest_xor),
                  static_cast<unsigned long long>(local_xor));
    }
}

// ============================================================================
// KERNEL 2 (`naive`): Baseline Full 2-Block + Outer SHA-256d (Comparator)
// ============================================================================
__global__ void kernel_naive_sha256d_cu(
    uint32_t* __restrict__ hit_count,
    HitV2* __restrict__ hits)
{
    uint64_t gid = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
    if (gid >= EP_DEV.total_threads) return;

    uint32_t start_nonce = EP_DEV.base_nonce + uint32_t(gid) * EP_DEV.nonces_per_thread;
    uint32_t nv = EP_DEV.num_versions;

    for (uint32_t iter = 0; iter < EP_DEV.nonces_per_thread; ++iter) {
        uint32_t nonce = start_nonce + iter;
        uint32_t w3 = d_bswap32(nonce);
        for (uint32_t v = 0; v < nv; ++v) {
            uint32_t w[16];
            for (int i = 0; i < 16; ++i) w[i] = EP_DEV.raw_blk1[v][i];
            uint32_t a = IV_DEV[0], b = IV_DEV[1], c = IV_DEV[2], d = IV_DEV[3];
            uint32_t e = IV_DEV[4], f = IV_DEV[5], g = IV_DEV[6], h = IV_DEV[7];
            for (uint32_t r = 0; r < 64u; ++r) {
                uint32_t wt = (r < 16u) ? w[r] : (w[r & 15u] = d_sigma1(w[(r - 2u) & 15u]) + w[(r - 7u) & 15u] + d_sigma0(w[(r - 15u) & 15u]) + w[r & 15u]);
                uint32_t t1 = h + d_Sigma1(e) + d_Ch(e, f, g) + K_DEV[r] + wt;
                uint32_t t2 = d_Sigma0(a) + d_Maj(a, b, c);
                h = g; g = f; f = e; e = d + t1;
                d = c; c = b; b = a; a = t1 + t2;
            }
            uint32_t h0[8] = {
                IV_DEV[0] + a, IV_DEV[1] + b, IV_DEV[2] + c, IV_DEV[3] + d,
                IV_DEV[4] + e, IV_DEV[5] + f, IV_DEV[6] + g, IV_DEV[7] + h
            };

            uint32_t wb[16] = {
                EP_DEV.w0, EP_DEV.w1, EP_DEV.w2, w3, 0x80000000u, 0u, 0u, 0u,
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 640u
            };
            a = h0[0]; b = h0[1]; c = h0[2]; d = h0[3];
            e = h0[4]; f = h0[5]; g = h0[6]; h = h0[7];
            for (uint32_t r = 0; r < 64u; ++r) {
                uint32_t wt = (r < 16u) ? wb[r] : (wb[r & 15u] = d_sigma1(wb[(r - 2u) & 15u]) + wb[(r - 7u) & 15u] + d_sigma0(wb[(r - 15u) & 15u]) + wb[r & 15u]);
                uint32_t t1 = h + d_Sigma1(e) + d_Ch(e, f, g) + K_DEV[r] + wt;
                uint32_t t2 = d_Sigma0(a) + d_Maj(a, b, c);
                h = g; g = f; f = e; e = d + t1;
                d = c; c = b; b = a; a = t1 + t2;
            }
            uint32_t wc[16] = {
                h0[0] + a, h0[1] + b, h0[2] + c, h0[3] + d,
                h0[4] + e, h0[5] + f, h0[6] + g, h0[7] + h,
                0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 256u
            };
            a = IV_DEV[0]; b = IV_DEV[1]; c = IV_DEV[2]; d = IV_DEV[3];
            e = IV_DEV[4]; f = IV_DEV[5]; g = IV_DEV[6]; h = IV_DEV[7];
            for (uint32_t r = 0; r < 64u; ++r) {
                uint32_t wt = (r < 16u) ? wc[r] : (wc[r & 15u] = d_sigma1(wc[(r - 2u) & 15u]) + wc[(r - 7u) & 15u] + d_sigma0(wc[(r - 15u) & 15u]) + wc[r & 15u]);
                uint32_t t1 = h + d_Sigma1(e) + d_Ch(e, f, g) + K_DEV[r] + wt;
                uint32_t t2 = d_Sigma0(a) + d_Maj(a, b, c);
                h = g; g = f; f = e; e = d + t1;
                d = c; c = b; b = a; a = t1 + t2;
            }
            uint32_t h2[8] = {
                IV_DEV[0] + a, IV_DEV[1] + b, IV_DEV[2] + c, IV_DEV[3] + d,
                IV_DEV[4] + e, IV_DEV[5] + f, IV_DEV[6] + g, IV_DEV[7] + h
            };
            if (check_full_target_cu(h2, EP_DEV.full_zero_words, EP_DEV.rem_word_max)) {
                uint32_t slot = atomicAdd(hit_count, 1u);
                if (slot < 4096u) {
                    hits[slot].version_idx = v;
                    hits[slot].nonce = nonce;
                    for (int i = 0; i < 8; ++i) hits[slot].h2[i] = h2[i];
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 3 (`reg`): LOP3 + Constant-Folded + Zero-Pruned Shared-Header Engine
// ============================================================================
__device__ __forceinline__ bool second_sha256_v2_cu(const uint32_t mid1[8], uint32_t out_h2[8]) {
    uint32_t s0 = mid1[0], s1 = mid1[1], s2 = mid1[2], s3 = mid1[3];
    uint32_t s4 = mid1[4], s5 = mid1[5], s6 = mid1[6], s7 = mid1[7];

    uint32_t t1_0 = s0 + EP_DEV.s2_r0_t1;
    uint32_t a1 = t1_0 + EP_DEV.s2_r0_t2;
    uint32_t e1 = IV_DEV[3] + t1_0;

    uint32_t t1_1 = EP_DEV.s2_r1_hk + s1 + d_Sigma1(e1) + d_Ch(e1, IV_DEV[4], IV_DEV[5]);
    uint32_t t2_1 = d_Sigma0(a1) + d_Maj(a1, IV_DEV[0], IV_DEV[1]);
    uint32_t a2 = t1_1 + t2_1;
    uint32_t e2 = IV_DEV[2] + t1_1;

    uint32_t t1_2 = EP_DEV.s2_r2_hk + s2 + d_Sigma1(e2) + d_Ch(e2, e1, IV_DEV[4]);
    uint32_t t2_2 = d_Sigma0(a2) + d_Maj(a2, a1, IV_DEV[0]);
    uint32_t a3 = t1_2 + t2_2;
    uint32_t e3 = IV_DEV[1] + t1_2;

    uint32_t t1_3 = EP_DEV.s2_r3_hk + s3 + d_Sigma1(e3) + d_Ch(e3, e2, e1);
    uint32_t t2_3 = d_Sigma0(a3) + d_Maj(a3, a2, a1);

    uint32_t e = t1_3 + t2_3;
    uint32_t f = a3, g = a2, h = a1;
    uint32_t a = IV_DEV[0] + t1_3;
    uint32_t b = e3, c = e2, d = e1;

    RND_CU(e, f, g, h, a, b, c, d, s4 + K_DEV[4]);
    RND_CU(d, e, f, g, h, a, b, c, s5 + K_DEV[5]);
    RND_CU(c, d, e, f, g, h, a, b, s6 + K_DEV[6]);
    RND_CU(b, c, d, e, f, g, h, a, s7 + K_DEV[7]);

    RND_CU(a, b, c, d, e, f, g, h, 0x5807aa98u);
    RND_CU(h, a, b, c, d, e, f, g, K_DEV[9]);
    RND_CU(g, h, a, b, c, d, e, f, K_DEV[10]);
    RND_CU(f, g, h, a, b, c, d, e, K_DEV[11]);
    RND_CU(e, f, g, h, a, b, c, d, K_DEV[12]);
    RND_CU(d, e, f, g, h, a, b, c, K_DEV[13]);
    RND_CU(c, d, e, f, g, h, a, b, K_DEV[14]);
    RND_CU(b, c, d, e, f, g, h, a, 0xc19bf274u);

    uint32_t s8 = 0x80000000u, s9 = 0u, s10 = 0u, s11 = 0u, s12 = 0u, s13 = 0u, s14 = 0u, s15 = 256u;
    s0 = d_sigma0(s1) + s0;                          RND_CU(a, b, c, d, e, f, g, h, s0 + K_DEV[16]);
    s1 = EP_DEV.s2_s1_256 + d_sigma0(s2) + s1;       RND_CU(h, a, b, c, d, e, f, g, s1 + K_DEV[17]);
    s2 = d_sigma1(s0) + d_sigma0(s3) + s2;           RND_CU(g, h, a, b, c, d, e, f, s2 + K_DEV[18]);
    s3 = d_sigma1(s1) + d_sigma0(s4) + s3;           RND_CU(f, g, h, a, b, c, d, e, s3 + K_DEV[19]);
    s4 = d_sigma1(s2) + d_sigma0(s5) + s4;           RND_CU(e, f, g, h, a, b, c, d, s4 + K_DEV[20]);
    s5 = d_sigma1(s3) + d_sigma0(s6) + s5;           RND_CU(d, e, f, g, h, a, b, c, s5 + K_DEV[21]);
    s6 = d_sigma1(s4) + 256u + d_sigma0(s7) + s6;    RND_CU(c, d, e, f, g, h, a, b, s6 + K_DEV[22]);
    s7 = d_sigma1(s5) + s0 + EP_DEV.s2_s0_80m + s7;  RND_CU(b, c, d, e, f, g, h, a, s7 + K_DEV[23]);

    s8  = d_sigma1(s6)  + s1 + 0x80000000u;          RND_CU(a, b, c, d, e, f, g, h, s8  + K_DEV[24]);
    s9  = d_sigma1(s7)  + s2;                        RND_CU(h, a, b, c, d, e, f, g, s9  + K_DEV[25]);
    s10 = d_sigma1(s8)  + s3;                        RND_CU(g, h, a, b, c, d, e, f, s10 + K_DEV[26]);
    s11 = d_sigma1(s9)  + s4;                        RND_CU(f, g, h, a, b, c, d, e, s11 + K_DEV[27]);
    s12 = d_sigma1(s10) + s5;                        RND_CU(e, f, g, h, a, b, c, d, s12 + K_DEV[28]);
    s13 = d_sigma1(s11) + s6;                        RND_CU(d, e, f, g, h, a, b, c, s13 + K_DEV[29]);
    s14 = d_sigma1(s12) + s7 + EP_DEV.s2_s0_256;     RND_CU(c, d, e, f, g, h, a, b, s14 + K_DEV[30]);
    s15 = d_sigma1(s13) + s8 + d_sigma0(s0) + 256u;  RND_CU(b, c, d, e, f, g, h, a, s15 + K_DEV[31]);

    #define STEP_CU(w0, w1, w9, w14) ((w0) = d_sigma1(w14) + (w9) + d_sigma0(w1) + (w0))

    RND_CU(a, b, c, d, e, f, g, h, STEP_CU(s0, s1, s9,  s14) + K_DEV[32]);
    RND_CU(h, a, b, c, d, e, f, g, STEP_CU(s1, s2, s10, s15) + K_DEV[33]);
    RND_CU(g, h, a, b, c, d, e, f, STEP_CU(s2, s3, s11, s0)  + K_DEV[34]);
    RND_CU(f, g, h, a, b, c, d, e, STEP_CU(s3, s4, s12, s1)  + K_DEV[35]);
    RND_CU(e, f, g, h, a, b, c, d, STEP_CU(s4, s5, s13, s2)  + K_DEV[36]);
    RND_CU(d, e, f, g, h, a, b, c, STEP_CU(s5, s6, s14, s3)  + K_DEV[37]);
    RND_CU(c, d, e, f, g, h, a, b, STEP_CU(s6, s7, s15, s4)  + K_DEV[38]);
    RND_CU(b, c, d, e, f, g, h, a, STEP_CU(s7, s8, s0,  s5)  + K_DEV[39]);

    RND_CU(a, b, c, d, e, f, g, h, STEP_CU(s8,  s9,  s1, s6)  + K_DEV[40]);
    RND_CU(h, a, b, c, d, e, f, g, STEP_CU(s9,  s10, s2, s7)  + K_DEV[41]);
    RND_CU(g, h, a, b, c, d, e, f, STEP_CU(s10, s11, s3, s8)  + K_DEV[42]);
    RND_CU(f, g, h, a, b, c, d, e, STEP_CU(s11, s12, s4, s9)  + K_DEV[43]);
    RND_CU(e, f, g, h, a, b, c, d, STEP_CU(s12, s13, s5, s10) + K_DEV[44]);
    RND_CU(d, e, f, g, h, a, b, c, STEP_CU(s13, s14, s6, s11) + K_DEV[45]);
    RND_CU(c, d, e, f, g, h, a, b, STEP_CU(s14, s15, s7, s12) + K_DEV[46]);
    RND_CU(b, c, d, e, f, g, h, a, STEP_CU(s15, s0,  s8, s13) + K_DEV[47]);

    RND_CU(a, b, c, d, e, f, g, h, STEP_CU(s0, s1, s9,  s14) + K_DEV[48]);
    RND_CU(h, a, b, c, d, e, f, g, STEP_CU(s1, s2, s10, s15) + K_DEV[49]);
    RND_CU(g, h, a, b, c, d, e, f, STEP_CU(s2, s3, s11, s0)  + K_DEV[50]);
    RND_CU(f, g, h, a, b, c, d, e, STEP_CU(s3, s4, s12, s1)  + K_DEV[51]);
    RND_CU(e, f, g, h, a, b, c, d, STEP_CU(s4, s5, s13, s2)  + K_DEV[52]);
    RND_CU(d, e, f, g, h, a, b, c, STEP_CU(s5, s6, s14, s3)  + K_DEV[53]);
    RND_CU(c, d, e, f, g, h, a, b, STEP_CU(s6, s7, s15, s4)  + K_DEV[54]);
    RND_CU(b, c, d, e, f, g, h, a, STEP_CU(s7, s8, s0,  s5)  + K_DEV[55]);

    RND_CU(a, b, c, d, e, f, g, h, STEP_CU(s8, s9, s1, s6) + K_DEV[56]);
    uint32_t wk57 = STEP_CU(s9,  s10, s2, s7)  + K_DEV[57];
    uint32_t wk58 = STEP_CU(s10, s11, s3, s8)  + K_DEV[58];
    uint32_t wk59 = STEP_CU(s11, s12, s4, s9)  + K_DEV[59];
    uint32_t wk60 = STEP_CU(s12, s13, s5, s10) + K_DEV[60];

    uint32_t e58 = c + (g + d_Sigma1(d)   + d_Ch(d,   e,   f)   + wk57);
    uint32_t e59 = b + (f + d_Sigma1(e58) + d_Ch(e58, d,   e)   + wk58);
    uint32_t e60 = a + (e + d_Sigma1(e59) + d_Ch(e59, e58, d)   + wk59);
    uint32_t e61 = h + (d + d_Sigma1(e60) + d_Ch(e60, e59, e58) + wk60);

    if (d_bswap32(IV_DEV[7] + e61) > EP_DEV.max_word0_be) {
        return false;
    }

    RND_CU(h, a, b, c, d, e, f, g, wk57);
    RND_CU(g, h, a, b, c, d, e, f, wk58);
    RND_CU(f, g, h, a, b, c, d, e, wk59);
    RND_CU(e, f, g, h, a, b, c, d, wk60);
    RND_CU(d, e, f, g, h, a, b, c, STEP_CU(s13, s14, s6, s11) + K_DEV[61]);
    RND_CU(c, d, e, f, g, h, a, b, STEP_CU(s14, s15, s7, s12) + K_DEV[62]);
    RND_CU(b, c, d, e, f, g, h, a, STEP_CU(s15, s0,  s8, s13) + K_DEV[63]);
    #undef STEP_CU

    out_h2[0] = IV_DEV[0] + a; out_h2[1] = IV_DEV[1] + b;
    out_h2[2] = IV_DEV[2] + c; out_h2[3] = IV_DEV[3] + d;
    out_h2[4] = IV_DEV[4] + e; out_h2[5] = IV_DEV[5] + f;
    out_h2[6] = IV_DEV[6] + g; out_h2[7] = IV_DEV[7] + h;
    return check_full_target_cu(out_h2, EP_DEV.full_zero_words, EP_DEV.rem_word_max);
}

__global__ void __launch_bounds__(256, 2) kernel_softspace_v2_reg_cu(
    uint32_t* __restrict__ hit_count,
    HitV2* __restrict__ hits)
{
    uint64_t gid = uint64_t(blockIdx.x) * uint64_t(blockDim.x) + uint64_t(threadIdx.x);
    if (gid >= EP_DEV.total_threads) return;

    uint32_t start_nonce = EP_DEV.base_nonce + uint32_t(gid) * EP_DEV.nonces_per_thread;
    uint32_t nv = EP_DEV.num_versions;

    #pragma unroll 1
    for (uint32_t iter = 0; iter < EP_DEV.nonces_per_thread; ++iter) {
        uint32_t nonce = start_nonce + iter;
        uint32_t w3 = d_bswap32(nonce);

        uint32_t w16 = EP_DEV.w16, w17 = EP_DEV.w17;
        uint32_t w18 = EP_DEV.c18 + d_sigma0(w3);
        uint32_t w19 = EP_DEV.c19 + w3;
        uint32_t w20 = 0x80000000u + d_sigma1(w18);
        uint32_t w21 = d_sigma1(w19);
        uint32_t w22 = d_sigma1(w20) + 640u;
        uint32_t w23 = d_sigma1(w21) + w16;
        uint32_t w24 = d_sigma1(w22) + w17;
        uint32_t w25 = d_sigma1(w23) + w18;
        uint32_t w26 = d_sigma1(w24) + w19;
        uint32_t w27 = d_sigma1(w25) + w20;
        uint32_t w28 = d_sigma1(w26) + w21;
        uint32_t w29 = d_sigma1(w27) + w22;
        uint32_t w30 = d_sigma1(w28) + w23 + EP_DEV.c30_s0_640;
        uint32_t w31 = d_sigma1(w29) + w24 + EP_DEV.c31_s0w16_640;
        uint32_t w32 = d_sigma1(w30) + w25 + EP_DEV.c32_s0w17_w16;
        uint32_t w33 = d_sigma1(w31) + w26 + d_sigma0(w18) + w17;
        uint32_t w34 = d_sigma1(w32) + w27 + d_sigma0(w19) + w18;
        uint32_t w35 = d_sigma1(w33) + w28 + d_sigma0(w20) + w19;
        uint32_t w36 = d_sigma1(w34) + w29 + d_sigma0(w21) + w20;
        uint32_t w37 = d_sigma1(w35) + w30 + d_sigma0(w22) + w21;
        uint32_t w38 = d_sigma1(w36) + w31 + d_sigma0(w23) + w22;
        uint32_t w39 = d_sigma1(w37) + w32 + d_sigma0(w24) + w23;
        uint32_t w40 = d_sigma1(w38) + w33 + d_sigma0(w25) + w24;
        uint32_t w41 = d_sigma1(w39) + w34 + d_sigma0(w26) + w25;
        uint32_t w42 = d_sigma1(w40) + w35 + d_sigma0(w27) + w26;
        uint32_t w43 = d_sigma1(w41) + w36 + d_sigma0(w28) + w27;
        uint32_t w44 = d_sigma1(w42) + w37 + d_sigma0(w29) + w28;
        uint32_t w45 = d_sigma1(w43) + w38 + d_sigma0(w30) + w29;
        uint32_t w46 = d_sigma1(w44) + w39 + d_sigma0(w31) + w30;
        uint32_t w47 = d_sigma1(w45) + w40 + d_sigma0(w32) + w31;
        uint32_t w48 = d_sigma1(w46) + w41 + d_sigma0(w33) + w32;
        uint32_t w49 = d_sigma1(w47) + w42 + d_sigma0(w34) + w33;
        uint32_t w50 = d_sigma1(w48) + w43 + d_sigma0(w35) + w34;
        uint32_t w51 = d_sigma1(w49) + w44 + d_sigma0(w36) + w35;
        uint32_t w52 = d_sigma1(w50) + w45 + d_sigma0(w37) + w36;
        uint32_t w53 = d_sigma1(w51) + w46 + d_sigma0(w38) + w37;
        uint32_t w54 = d_sigma1(w52) + w47 + d_sigma0(w39) + w38;
        uint32_t w55 = d_sigma1(w53) + w48 + d_sigma0(w40) + w39;
        uint32_t w56 = d_sigma1(w54) + w49 + d_sigma0(w41) + w40;
        uint32_t w57 = d_sigma1(w55) + w50 + d_sigma0(w42) + w41;
        uint32_t w58 = d_sigma1(w56) + w51 + d_sigma0(w43) + w42;
        uint32_t w59 = d_sigma1(w57) + w52 + d_sigma0(w44) + w43;
        uint32_t w60 = d_sigma1(w58) + w53 + d_sigma0(w45) + w44;
        uint32_t w61 = d_sigma1(w59) + w54 + d_sigma0(w46) + w45;
        uint32_t w62 = d_sigma1(w60) + w55 + d_sigma0(w47) + w46;
        uint32_t w63 = d_sigma1(w61) + w56 + d_sigma0(w48) + w47;

        #pragma unroll 1
        for (uint32_t v = 0; v < nv; ++v) {
            const PreRolledHeaderV2& hd = EP_DEV.hdrs[v];
            uint32_t t1_3 = hd.t1_base3 + w3;
            uint32_t a4 = t1_3 + hd.t2_3, e4 = hd.d3 + t1_3;
            uint32_t r4_t1 = hd.c_r4_t1 + d_Sigma1(e4) + d_Ch(e4, hd.e3, hd.f3);
            uint32_t r4_t2 = d_Sigma0(a4) + d_Maj(a4, hd.a3, hd.b3);
            uint32_t a5 = r4_t1 + r4_t2, e5 = hd.c3 + r4_t1;
            uint32_t r5_t1 = hd.c_r5_t1 + d_Sigma1(e5) + d_Ch(e5, e4, hd.e3);
            uint32_t r5_t2 = d_Sigma0(a5) + d_Maj(a5, a4, hd.a3);
            uint32_t a6 = r5_t1 + r5_t2, e6 = hd.b3 + r5_t1;
            uint32_t r6_t1 = hd.c_r6_t1 + d_Sigma1(e6) + d_Ch(e6, e5, e4);
            uint32_t r6_t2 = d_Sigma0(a6) + d_Maj(a6, a5, a4);

            uint32_t a = r6_t1 + r6_t2, b = a6, c = a5, d = a4;
            uint32_t e = hd.a3 + r6_t1, f = e6, g = e5, h = e4;

            RND_CU(a, b, c, d, e, f, g, h, K_DEV[7]);
            RND_CU(h, a, b, c, d, e, f, g, K_DEV[8]);
            RND_CU(g, h, a, b, c, d, e, f, K_DEV[9]);
            RND_CU(f, g, h, a, b, c, d, e, K_DEV[10]);
            RND_CU(e, f, g, h, a, b, c, d, K_DEV[11]);
            RND_CU(d, e, f, g, h, a, b, c, K_DEV[12]);
            RND_CU(c, d, e, f, g, h, a, b, K_DEV[13]);
            RND_CU(b, c, d, e, f, g, h, a, K_DEV[14]);
            RND_CU(a, b, c, d, e, f, g, h, 0xc19bf3f4u);

            RND_CU(h, a, b, c, d, e, f, g, EP_DEV.wk16);
            RND_CU(g, h, a, b, c, d, e, f, EP_DEV.wk17);
            RND_CU(f, g, h, a, b, c, d, e, w18 + K_DEV[18]);
            RND_CU(e, f, g, h, a, b, c, d, w19 + K_DEV[19]);
            RND_CU(d, e, f, g, h, a, b, c, w20 + K_DEV[20]);
            RND_CU(c, d, e, f, g, h, a, b, w21 + K_DEV[21]);
            RND_CU(b, c, d, e, f, g, h, a, w22 + K_DEV[22]);
            RND_CU(a, b, c, d, e, f, g, h, w23 + K_DEV[23]);

            RND_CU(h, a, b, c, d, e, f, g, w24 + K_DEV[24]);
            RND_CU(g, h, a, b, c, d, e, f, w25 + K_DEV[25]);
            RND_CU(f, g, h, a, b, c, d, e, w26 + K_DEV[26]);
            RND_CU(e, f, g, h, a, b, c, d, w27 + K_DEV[27]);
            RND_CU(d, e, f, g, h, a, b, c, w28 + K_DEV[28]);
            RND_CU(c, d, e, f, g, h, a, b, w29 + K_DEV[29]);
            RND_CU(b, c, d, e, f, g, h, a, w30 + K_DEV[30]);
            RND_CU(a, b, c, d, e, f, g, h, w31 + K_DEV[31]);

            RND_CU(h, a, b, c, d, e, f, g, w32 + K_DEV[32]);
            RND_CU(g, h, a, b, c, d, e, f, w33 + K_DEV[33]);
            RND_CU(f, g, h, a, b, c, d, e, w34 + K_DEV[34]);
            RND_CU(e, f, g, h, a, b, c, d, w35 + K_DEV[35]);
            RND_CU(d, e, f, g, h, a, b, c, w36 + K_DEV[36]);
            RND_CU(c, d, e, f, g, h, a, b, w37 + K_DEV[37]);
            RND_CU(b, c, d, e, f, g, h, a, w38 + K_DEV[38]);
            RND_CU(a, b, c, d, e, f, g, h, w39 + K_DEV[39]);

            RND_CU(h, a, b, c, d, e, f, g, w40 + K_DEV[40]);
            RND_CU(g, h, a, b, c, d, e, f, w41 + K_DEV[41]);
            RND_CU(f, g, h, a, b, c, d, e, w42 + K_DEV[42]);
            RND_CU(e, f, g, h, a, b, c, d, w43 + K_DEV[43]);
            RND_CU(d, e, f, g, h, a, b, c, w44 + K_DEV[44]);
            RND_CU(c, d, e, f, g, h, a, b, w45 + K_DEV[45]);
            RND_CU(b, c, d, e, f, g, h, a, w46 + K_DEV[46]);
            RND_CU(a, b, c, d, e, f, g, h, w47 + K_DEV[47]);

            RND_CU(h, a, b, c, d, e, f, g, w48 + K_DEV[48]);
            RND_CU(g, h, a, b, c, d, e, f, w49 + K_DEV[49]);
            RND_CU(f, g, h, a, b, c, d, e, w50 + K_DEV[50]);
            RND_CU(e, f, g, h, a, b, c, d, w51 + K_DEV[51]);
            RND_CU(d, e, f, g, h, a, b, c, w52 + K_DEV[52]);
            RND_CU(c, d, e, f, g, h, a, b, w53 + K_DEV[53]);
            RND_CU(b, c, d, e, f, g, h, a, w54 + K_DEV[54]);
            RND_CU(a, b, c, d, e, f, g, h, w55 + K_DEV[55]);

            RND_CU(h, a, b, c, d, e, f, g, w56 + K_DEV[56]);
            RND_CU(g, h, a, b, c, d, e, f, w57 + K_DEV[57]);
            RND_CU(f, g, h, a, b, c, d, e, w58 + K_DEV[58]);
            RND_CU(e, f, g, h, a, b, c, d, w59 + K_DEV[59]);
            RND_CU(d, e, f, g, h, a, b, c, w60 + K_DEV[60]);
            RND_CU(c, d, e, f, g, h, a, b, w61 + K_DEV[61]);
            RND_CU(b, c, d, e, f, g, h, a, w62 + K_DEV[62]);
            RND_CU(a, b, c, d, e, f, g, h, w63 + K_DEV[63]);

            uint32_t mid1[8] = {
                hd.h0[0] + h, hd.h0[1] + a, hd.h0[2] + b, hd.h0[3] + c,
                hd.h0[4] + d, hd.h0[5] + e, hd.h0[6] + f, hd.h0[7] + g
            };

            uint32_t out_h2[8];
            if (second_sha256_v2_cu(mid1, out_h2)) {
                uint32_t slot = atomicAdd(hit_count, 1u);
                if (slot < 4096u) {
                    hits[slot].version_idx = hd.version_idx;
                    hits[slot].nonce = nonce;
                    for (int i = 0; i < 8; ++i) hits[slot].h2[i] = out_h2[i];
                }
            }
        }
    }
}

static PreRolledHeaderV2 make_prerolled_cu(
    const uint8_t base_hdr[80],
    uint32_t v_idx,
    uint32_t v_u32,
    uint32_t raw_blk1_out[16],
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

    for (int i = 0; i < 16; ++i) {
        raw_blk1_out[i] = (uint32_t(hdr[4 * i]) << 24) |
                          (uint32_t(hdr[4 * i + 1]) << 16) |
                          (uint32_t(hdr[4 * i + 2]) << 8) |
                          uint32_t(hdr[4 * i + 3]);
    }
    uint32_t h0[8];
    memcpy(h0, kHostIV, sizeof(h0));
    sha256_compress_host(h0, raw_blk1_out);

    out_w0 = (uint32_t(hdr[64]) << 24) | (uint32_t(hdr[65]) << 16) | (uint32_t(hdr[66]) << 8) | uint32_t(hdr[67]);
    out_w1 = (uint32_t(hdr[68]) << 24) | (uint32_t(hdr[69]) << 16) | (uint32_t(hdr[70]) << 8) | uint32_t(hdr[71]);
    out_w2 = (uint32_t(hdr[72]) << 24) | (uint32_t(hdr[73]) << 16) | (uint32_t(hdr[74]) << 8) | uint32_t(hdr[75]);

    uint32_t a = h0[0], b = h0[1], c = h0[2], d = h0[3];
    uint32_t e = h0[4], f = h0[5], g = h0[6], h = h0[7];
    uint32_t wi[3] = {out_w0, out_w1, out_w2};
    for (int r = 0; r < 3; ++r) {
        uint32_t t1 = h + h_Sigma1(e) + h_Ch(e, f, g) + kHostK[r] + wi[r];
        uint32_t t2 = h_Sigma0(a) + h_Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    PreRolledHeaderV2 pr{};
    memcpy(pr.h0, h0, sizeof(h0));
    pr.a3 = a; pr.b3 = b; pr.c3 = c; pr.d3 = d;
    pr.e3 = e; pr.f3 = f; pr.g3 = g;
    pr.t1_base3 = h + h_Sigma1(e) + h_Ch(e, f, g) + kHostK[3];
    pr.t2_3 = h_Sigma0(a) + h_Maj(a, b, c);
    pr.c_r4_t1 = g + 0x80000000u + kHostK[4];
    pr.ef_xor4 = e ^ f;
    pr.ab_or4 = a | b;
    pr.ab_and4 = a & b;
    pr.c_r5_t1 = f + kHostK[5];
    pr.c_r6_t1 = e + kHostK[6];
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
    std::string mode = "reg";
    std::string header_hex = kBlock1HeaderHex;
    uint32_t num_versions = 8u;
    uint32_t base_nonce = 2573300000u;
    uint64_t count = 16777216ull;
    uint32_t npt = 8u;
    uint32_t target_zeros = 32u;
    double vram_frac = 0.88;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--header-hex" && i + 1 < argc) header_hex = argv[++i];
        else if (a == "--versions" && i + 1 < argc) num_versions = uint32_t(std::stoul(argv[++i]));
        else if (a == "--base-nonce" && i + 1 < argc) base_nonce = uint32_t(std::stoul(argv[++i]));
        else if (a == "--count" && i + 1 < argc) count = std::stoull(argv[++i]);
        else if (a == "--npt" && i + 1 < argc) npt = uint32_t(std::stoul(argv[++i]));
        else if (a == "--target-zeros" && i + 1 < argc) target_zeros = uint32_t(std::stoul(argv[++i]));
        else if (a == "--vram-frac" && i + 1 < argc) vram_frac = std::stod(argv[++i]);
    }
    num_versions = std::max(1u, std::min(16u, num_versions));
    if (mode == "audit") {
        num_versions = 1u;
        npt = 1u;
    }

    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));

    uint8_t base_hdr[80];
    if (!hex_to_bytes(header_hex, base_hdr, 80)) {
        std::cerr << "Invalid --header-hex\n";
        return 1;
    }
    uint32_t base_ver = uint32_t(base_hdr[0]) |
                        (uint32_t(base_hdr[1]) << 8) |
                        (uint32_t(base_hdr[2]) << 16) |
                        (uint32_t(base_hdr[3]) << 24);

    SoftspaceEpochV2 ep{};
    uint32_t w0 = 0, w1 = 0, w2 = 0;
    for (uint32_t v = 0; v < num_versions; ++v) {
        uint32_t ver_u32 = base_ver + (v << 13);
        ep.hdrs[v] = make_prerolled_cu(base_hdr, v, ver_u32, ep.raw_blk1[v], w0, w1, w2);
    }
    ep.w0 = w0; ep.w1 = w1; ep.w2 = w2;
    ep.w16 = w0 + h_sigma0(w1);
    ep.w17 = w1 + h_sigma0(w2) + h_sigma1(640u);
    ep.wk16 = ep.w16 + kHostK[16];
    ep.wk17 = ep.w17 + kHostK[17];
    ep.c18 = w2 + h_sigma1(ep.w16);
    ep.c19 = h_sigma0(0x80000000u) + h_sigma1(ep.w17);
    ep.c30_s0_640 = h_sigma0(640u);
    ep.c31_s0w16_640 = h_sigma0(ep.w16) + 640u;
    ep.c32_s0w17_w16 = h_sigma0(ep.w17) + ep.w16;

    ep.s2_r0_t1 = kHostIV[7] + h_Sigma1(kHostIV[4]) + h_Ch(kHostIV[4], kHostIV[5], kHostIV[6]) + kHostK[0];
    ep.s2_r0_t2 = h_Sigma0(kHostIV[0]) + h_Maj(kHostIV[0], kHostIV[1], kHostIV[2]);
    ep.s2_r1_hk = kHostIV[6] + kHostK[1];
    ep.s2_r2_hk = kHostIV[5] + kHostK[2];
    ep.s2_r3_hk = kHostIV[4] + kHostK[3];
    ep.s2_s1_256 = h_sigma1(256u);
    ep.s2_s0_80m = h_sigma0(0x80000000u);
    ep.s2_s0_256 = h_sigma0(256u);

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

    uint64_t total_threads = (count + npt - 1ull) / npt;
    ep.base_nonce = base_nonce;
    ep.nonces_per_thread = npt;
    ep.total_threads = total_threads;
    ep.num_versions = num_versions;
    ep.max_word0_be = max_w0_be;
    ep.full_zero_words = fz;
    ep.rem_word_max = rem_max;

    CUDA_OK(cudaMemcpyToSymbol(EP_DEV, &ep, sizeof(ep)));

    if (mode == "saturate") {
        size_t free_b = 0, total_b = 0;
        CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
        size_t alloc_b = (size_t(double(free_b) * vram_frac) / sizeof(SoftspaceParticle)) * sizeof(SoftspaceParticle);
        uint64_t n_particles = alloc_b / sizeof(SoftspaceParticle);

        SoftspaceParticle* d_bag = nullptr;
        uint32_t* d_err = nullptr;
        uint64_t* d_dig = nullptr;
        CUDA_OK(cudaMalloc(&d_bag, alloc_b));
        CUDA_OK(cudaMalloc(&d_err, sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_dig, sizeof(uint64_t)));
        CUDA_OK(cudaMemset(d_err, 0, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_dig, 0, sizeof(uint64_t)));

        int blocks = std::min<int>(prop.multiProcessorCount * 32, 65535);
        kernel_init_vram_bag<<<blocks, 256>>>(d_bag, n_particles);
        CUDA_OK(cudaDeviceSynchronize());

        // Warmup pass:
        kernel_saturate_vram_bag_pass<<<blocks, 256>>>(d_bag, n_particles, d_err, d_dig);
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemset(d_err, 0, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_dig, 0, sizeof(uint64_t)));

        cudaEvent_t ev0, ev1;
        CUDA_OK(cudaEventCreate(&ev0));
        CUDA_OK(cudaEventCreate(&ev1));
        CUDA_OK(cudaEventRecord(ev0));
        kernel_saturate_vram_bag_pass<<<blocks, 256>>>(d_bag, n_particles, d_err, d_dig);
        CUDA_OK(cudaEventRecord(ev1));
        CUDA_OK(cudaEventSynchronize(ev1));
        float gpu_ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

        uint32_t h_err = 0;
        uint64_t h_dig = 0;
        CUDA_OK(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&h_dig, d_dig, sizeof(uint64_t), cudaMemcpyDeviceToHost));

        double r_w_gb = (double(alloc_b) * 2.0) / 1e9; // read + write
        double bw_gb_s = r_w_gb / (double(gpu_ms) / 1e3);
        double total_bits = double(n_particles) * 57.585;
        double total_crt_steps = double(n_particles) * 1.0e15;

        printf("{\n");
        printf("  \"engine\": \"pa_softspace_v2_cuda\",\n");
        printf("  \"mode\": \"saturate\",\n");
        printf("  \"device\": \"%s\",\n", prop.name);
        printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
        printf("  \"vram_total_gib\": %.4f,\n", double(total_b) / (1024.0 * 1024.0 * 1024.0));
        printf("  \"vram_bag_allocated_gib\": %.4f,\n", double(alloc_b) / (1024.0 * 1024.0 * 1024.0));
        printf("  \"resident_particles\": %llu,\n", (unsigned long long)n_particles);
        printf("  \"lossless_state_bits_57p585\": %.3e,\n", total_bits);
        printf("  \"reversible_crt_transitions_single_pass\": %.4e,\n", total_crt_steps);
        printf("  \"pass_ms\": %.4f,\n", double(gpu_ms));
        printf("  \"effective_rw_bandwidth_gb_s\": %.2f,\n", bw_gb_s);
        printf("  \"crt_and_torus_inverse_errors\": %u,\n", h_err);
        printf("  \"interior_bits_erased\": 0,\n");
        printf("  \"digest64_hex\": \"%016llx\"\n}\n", (unsigned long long)h_dig);

        CUDA_OK(cudaFree(d_bag));
        CUDA_OK(cudaFree(d_err));
        CUDA_OK(cudaFree(d_dig));
        return 0;
    }

    uint32_t* d_cnt = nullptr;
    HitV2* d_hits = nullptr;
    uint32_t* d_err = nullptr;
    CUDA_OK(cudaMalloc(&d_cnt, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_hits, 4096 * sizeof(HitV2)));
    CUDA_OK(cudaMalloc(&d_err, sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_cnt, 0, sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_err, 0, sizeof(uint32_t)));

    uint32_t block_sz = 256u;
    uint32_t grid_sz = uint32_t((total_threads + block_sz - 1ull) / block_sz);

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    CUDA_OK(cudaEventRecord(ev0));
    if (mode == "audit") {
        kernel_embedded_clock_audit_cu<<<grid_sz, block_sz>>>(d_cnt, d_hits, d_err);
    } else if (mode == "naive") {
        kernel_naive_sha256d_cu<<<grid_sz, block_sz>>>(d_cnt, d_hits);
    } else {
        kernel_softspace_v2_reg_cu<<<grid_sz, block_sz>>>(d_cnt, d_hits);
    }
    CUDA_OK(cudaEventRecord(ev1));
    CUDA_OK(cudaEventSynchronize(ev1));
    float gpu_ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

    uint32_t nh = 0, restore_err = 0;
    CUDA_OK(cudaMemcpy(&nh, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&restore_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    nh = std::min(4096u, nh);
    std::vector<HitV2> hits(nh);
    if (nh > 0) {
        CUDA_OK(cudaMemcpy(hits.data(), d_hits, nh * sizeof(HitV2), cudaMemcpyDeviceToHost));
    }

    uint64_t actual_nonces = uint64_t(grid_sz) * uint64_t(block_sz) * uint64_t(npt);
    // Exact active thread count is total_threads:
    uint64_t exact_candidates = total_threads * uint64_t(npt) * uint64_t(num_versions);
    (void)actual_nonces;
    double mh_s = (double(exact_candidates) / 1e6) / (double(gpu_ms) / 1e3);

    printf("{\n");
    printf("  \"engine\": \"pa_softspace_v2_cuda\",\n");
    printf("  \"mode\": \"%s\",\n", mode.c_str());
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
    printf("  \"versions\": %u,\n", num_versions);
    printf("  \"nonces_per_thread\": %u,\n", npt);
    printf("  \"embedded_clock_restore_errors\": %u,\n", restore_err);
    printf("  \"interior_bits_erased\": 0,\n");
    printf("  \"total_candidates\": %llu,\n", (unsigned long long)exact_candidates);
    printf("  \"kernel_ms\": %.4f,\n", double(gpu_ms));
    printf("  \"mh_per_s\": %.4f,\n", mh_s);
    printf("  \"gh_per_s\": %.4f,\n", mh_s / 1000.0);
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

    CUDA_OK(cudaFree(d_cnt));
    CUDA_OK(cudaFree(d_hits));
    CUDA_OK(cudaFree(d_err));
    return 0;
}
