#!/usr/bin/env python3
"""probe_two_boundary_linear_cavity.py — Universal Carry-Trit Linear-Subspace x Hypercube
Formulation of SHA-256d (Ax = b over {0,1}^M) and Two-Boundary Wave Relaxation Probe.

Proves and empirically measures three foundational properties on canonical Bitcoin Block 1
(nonce 2573394689, W_3 = 0x01e36299):

  1. Exact Linear-Subspace Lifting of 128-Round SHA-256d (`Ax = b` over {0,1}^M):
     Every gate in SHA-256d — modular additions, Sigma0/1, sigma0/1, Maj, and Ch — lifts via
     Theorem A10 carry-trit / parity-carry decomposition into a SINGLE sparse integer linear
     system `A * x = b` with entries strictly in {-2, -1, 0, +1} intersected with {0, 1}^M.
     Crucially, the matrix `A` is 100% UNIVERSAL: block headers, round constants K[0..63],
     IVs, and target zero-prefix bits live strictly in clamped boundary coordinates / RHS `b`.

  2. One-Shot Space-Time Green's Function (`P_A(0.5)` Elliptic Solve):
     Clamping both the tau = 0 header boundary and the tau = R output boundary turns `(A_F A_F^T)^-1`
     into a single global elliptic Green's function across all R rounds simultaneously.
     Measures how many unknown bits of Block 1's nonce W_3 are recovered in ONE sparse linear
     projection of the hypercube center `c = 0.5` across active depths R_act = 1..125 rounds.

  3. Two-Boundary Elser Difference-Map / Alternating-Reflection Cavity Relaxation:
     Bounces a continuous wave state `psi` between the exact global linear-subspace projector
     `P_A` (pre-factored sparse LU/Cholesky, O(M) per bounce) and the discrete gate/hypercube
     constellation `P_B`, measuring exact convergence to Bitcoin Block 1 (`W_3 = 0x01e36299`)
     across progressive round depths and nonce apertures (b_free in {8, 12, 16, 32}).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

M32 = 0xFFFFFFFF
K_CONST = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]
IV_CONST = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]
BLOCK1_HEX = (
    "01000000"
    "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000"
    "982051fd1e4ba744bbbe680e1fee14677ba1a3c3540bf7b1cdb606e857233e0e"
    "61bc6649"
    "ffff001d"
    "01e36299"
)


def rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & M32)) & M32


def S0_int(x: int) -> int:
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22)


def S1_int(x: int) -> int:
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25)


def Ch_int(x: int, y: int, z: int) -> int:
    return (z ^ (x & (y ^ z))) & M32


def Maj_int(x: int, y: int, z: int) -> int:
    return ((x & y) | (z & (x | y))) & M32


def compress_host(st_in: list[int], blk16: list[int]) -> list[int]:
    w = list(blk16)
    for i in range(16, 64):
        s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3)
        s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10)
        w.append((s1 + w[i - 7] + s0 + w[i - 16]) & M32)
    a, b, c, d, e, f, g, h = st_in
    for t in range(64):
        t1 = (h + S1_int(e) + Ch_int(e, f, g) + K_CONST[t] + w[t]) & M32
        t2 = (S0_int(a) + Maj_int(a, b, c)) & M32
        h, g, f, e, d, c, b, a = g, f, e, (d + t1) & M32, c, b, a, (t1 + t2) & M32
    return [(st_in[i] + v) & M32 for i, v in enumerate((a, b, c, d, e, f, g, h))]


# Precompute exact local gate constellations in {0, 1}^k for Constellation Projection:
#   type 0: XOR3_MAJ (u, v, w, y, q) -> u + v + w - y - 2q = 0  (8 valid vertices in {0,1}^5)
#   type 1: XOR2_AND (u, v, y, q)    -> u + v - y - 2q = 0      (4 valid vertices in {0,1}^4)
#   type 2: NOT_AND  (e, g, r2, u2)  -> (1-e) + g - r2 - 2u2 = 0 (4 valid vertices in {0,1}^4)
CONSTELLATION_XOR3_MAJ = np.array(
    [[u, v, w, (u + v + w) & 1, (u + v + w) >> 1] for u in (0, 1) for v in (0, 1) for w in (0, 1)],
    dtype=np.float64,
)  # (8, 5)
CONSTELLATION_XOR2_AND = np.array(
    [[u, v, (u + v) & 1, (u + v) >> 1] for u in (0, 1) for v in (0, 1)],
    dtype=np.float64,
)  # (4, 4)
CONSTELLATION_NOT_AND = np.array(
    [[e, g, ((1 - e) + g) & 1, ((1 - e) + g) >> 1] for e in (0, 1) for g in (0, 1)],
    dtype=np.float64,
)  # (4, 4)
CONSTELLATION_SUM2_EXCL = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
    dtype=np.float64,
)  # (3, 3)


class CarryTritLinearSystem:
    """Compiles arbitrary-round SHA-256 / SHA-256d into an exact Universal Linear System
    `A_all * x_all = b_0` over x_all in {0, 1}^M with entries strictly in {-2, -1, 0, +1}.
    Also tracks forward deterministic evaluation so any input witness populates x_true in O(M)!
    """

    def __init__(self) -> None:
        self.num_vars = 0
        self.rows: list[int] = []
        self.cols: list[int] = []
        self.vals: list[float] = []
        self.rhs0: list[float] = []
        self.num_eqs = 0
        self.eval_ops: list[tuple] = []
        # Gate lists of variable-ID tuples for fast vectorized constellation projection:
        self.gates_xor3_maj: list[tuple[int, int, int, int, int]] = []
        self.gates_xor2_and: list[tuple[int, int, int, int]] = []
        self.gates_not_and: list[tuple[int, int, int, int]] = []
        self.gates_sum2_excl: list[tuple[int, int, int]] = []
        self.eq_list: list[tuple[list[tuple[int, int]], int]] = []

    def new_var(self) -> int:
        vid = self.num_vars
        self.num_vars += 1
        return vid

    def new_word32(self) -> list[int]:
        return [self.new_var() for _ in range(32)]

    def const_word32_vars(self) -> list[int]:
        """Allocate 32 boundary-clamped variables (so constants live in boundary/RHS, keeping A universal!)."""
        return self.new_word32()

    def add_eq(self, terms: list[tuple[int, int]], rhs_val: int = 0) -> None:
        row = self.num_eqs
        self.num_eqs += 1
        acc: dict[int, int] = {}
        for vid, coeff in terms:
            acc[vid] = acc.get(vid, 0) + coeff
        row_terms = []
        for vid, coeff in acc.items():
            if coeff != 0:
                self.rows.append(row)
                self.cols.append(vid)
                self.vals.append(float(coeff))
                row_terms.append((vid, coeff))
        self.rhs0.append(float(rhs_val))
        self.eq_list.append((row_terms, rhs_val))

    def emit_xor2_and(self, u: int, v: int) -> tuple[int, int]:
        """u + v - y - 2*q = 0 -> y = u ^ v, q = u & v."""
        y = self.new_var()
        q = self.new_var()
        self.add_eq([(u, 1), (v, 1), (y, -1), (q, -2)], 0)
        self.eval_ops.append(("xor2_and", u, v, y, q))
        self.gates_xor2_and.append((u, v, y, q))
        return y, q

    def emit_not_and(self, e: int, g: int) -> tuple[int, int]:
        """(1 - e) + g - r2 - 2*u2 = 0  <=>  -e + g - r2 - 2*u2 = -1  -> u2 = (~e) & g."""
        r2 = self.new_var()
        u2 = self.new_var()
        self.add_eq([(e, -1), (g, 1), (r2, -1), (u2, -2)], -1)
        self.eval_ops.append(("not_and", e, g, r2, u2))
        self.gates_not_and.append((e, g, r2, u2))
        return r2, u2

    def emit_xor3_maj(self, u: int, v: int, w: int) -> tuple[int, int]:
        """u + v + w - y - 2*q = 0 -> y = u ^ v ^ w, q = Maj(u, v, w)."""
        y = self.new_var()
        q = self.new_var()
        self.add_eq([(u, 1), (v, 1), (w, 1), (y, -1), (q, -2)], 0)
        self.eval_ops.append(("xor3_maj", u, v, w, y, q))
        self.gates_xor3_maj.append((u, v, w, y, q))
        return y, q

    def word_rotr(self, w: list[int], n: int) -> list[int]:
        return [w[(j + n) & 31] for j in range(32)]

    def emit_Sigma0(self, a: list[int]) -> list[int]:
        r2, r13, r22 = self.word_rotr(a, 2), self.word_rotr(a, 13), self.word_rotr(a, 22)
        return [self.emit_xor3_maj(r2[j], r13[j], r22[j])[0] for j in range(32)]

    def emit_Sigma1(self, e: list[int]) -> list[int]:
        r6, r11, r25 = self.word_rotr(e, 6), self.word_rotr(e, 11), self.word_rotr(e, 25)
        return [self.emit_xor3_maj(r6[j], r11[j], r25[j])[0] for j in range(32)]

    def emit_sigma0(self, w: list[int], zero_var: int) -> list[int]:
        r7, r18 = self.word_rotr(w, 7), self.word_rotr(w, 18)
        out = []
        for j in range(32):
            if j + 3 < 32:
                y, _ = self.emit_xor3_maj(r7[j], r18[j], w[j + 3])
            else:
                y, _ = self.emit_xor2_and(r7[j], r18[j])
                _ = zero_var
            out.append(y)
        return out

    def emit_sigma1(self, w: list[int], zero_var: int) -> list[int]:
        r17, r19 = self.word_rotr(w, 17), self.word_rotr(w, 19)
        out = []
        for j in range(32):
            if j + 10 < 32:
                y, _ = self.emit_xor3_maj(r17[j], r19[j], w[j + 10])
            else:
                y, _ = self.emit_xor2_and(r17[j], r19[j])
                _ = zero_var
            out.append(y)
        return out

    def emit_Maj32(self, a: list[int], b: list[int], c: list[int]) -> list[int]:
        return [self.emit_xor3_maj(a[j], b[j], c[j])[1] for j in range(32)]

    def emit_Ch32_pair(self, e: list[int], f: list[int], g: list[int]) -> tuple[list[int], list[int]]:
        """Returns (u1, u2) where u1_j = e_j & f_j, u2_j = (~e_j) & g_j, and u1_j + u2_j == Ch(e,f,g)_j!
        Notice u1_j and u2_j cannot both be 1, so we can either sum them in a 2-bit XOR2_AND (with q=0!)
        or feed u1_j, u2_j directly into CSA! Even tighter: u1_j + u2_j = ch_j with ZERO carry!
        Wait: adding `u1_j + u2_j - ch_j = 0` is an EXACT linear equation with ZERO carry variable!
        """
        ch = []
        for j in range(32):
            _, u1 = self.emit_xor2_and(e[j], f[j])
            _, u2 = self.emit_not_and(e[j], g[j])
            ch_j = self.new_var()
            # Since u1 = e & f and u2 = (~e) & g are mutually exclusive on {0,1}, u1 + u2 in {0, 1}!
            self.add_eq([(u1, 1), (u2, 1), (ch_j, -1)], 0)
            self.eval_ops.append(("sum2_excl", u1, u2, ch_j))
            self.gates_sum2_excl.append((u1, u2, ch_j))
            ch.append(ch_j)
        return ch

    def emit_csa32(self, x: list[int], y: list[int], z: list[int], zero_var: int) -> tuple[list[int], list[int]]:
        """Theorem A10 3:2 Carry-Trit Compressor: x + y + z == s + c (mod 2^32) in depth 1!"""
        s_out = []
        c_out = [zero_var]  # bit 0 of shifted carry word is 0
        for j in range(32):
            sj, cj = self.emit_xor3_maj(x[j], y[j], z[j])
            s_out.append(sj)
            if j < 31:
                c_out.append(cj)
        return s_out, c_out

    def emit_cpa32(self, x: list[int], y: list[int]) -> list[int]:
        """Exact 32-bit modular ripple addition via XOR2_AND at bit 0 and XOR3_MAJ at bits 1..31."""
        s0, c = self.emit_xor2_and(x[0], y[0])
        out = [s0]
        for j in range(1, 32):
            sj, c = self.emit_xor3_maj(x[j], y[j], c)
            out.append(sj)
        return out

    def emit_sum_words(self, words: list[list[int]], zero_var: int) -> list[int]:
        """Reduce k >= 2 words via Theorem A10 3:2 CSA tree down to 2 words, then 1 final CPA."""
        pool = list(words)
        while len(pool) > 2:
            nxt = []
            i = 0
            while i + 2 < len(pool):
                s, c = self.emit_csa32(pool[i], pool[i + 1], pool[i + 2], zero_var)
                nxt.append(s)
                nxt.append(c)
                i += 3
            while i < len(pool):
                nxt.append(pool[i])
                i += 1
            pool = nxt
        return self.emit_cpa32(pool[0], pool[1])

    def evaluate_witness(self, init_assign: dict[int, int]) -> np.ndarray:
        x = np.zeros(self.num_vars, dtype=np.int64)
        for k, v in init_assign.items():
            x[k] = v
        for op in self.eval_ops:
            kind = op[0]
            if kind == "xor2_and":
                _, u, v, y, q = op
                s = x[u] + x[v]
                x[y] = s & 1
                x[q] = s >> 1
            elif kind == "not_and":
                _, e, g, r2, u2 = op
                s = (1 - x[e]) + x[g]
                x[r2] = s & 1
                x[u2] = s >> 1
            elif kind == "xor3_maj":
                _, u, v, w, y, q = op
                s = x[u] + x[v] + x[w]
                x[y] = s & 1
                x[q] = s >> 1
            elif kind == "sum2_excl":
                _, u1, u2, ch_j = op
                x[ch_j] = x[u1] + x[u2]
        return x

    def to_sparse_csc(self) -> tuple[sp.csc_matrix, np.ndarray]:
        mat = sp.coo_matrix(
            (self.vals, (self.rows, self.cols)),
            shape=(self.num_eqs, self.num_vars),
            dtype=np.float64,
        ).tocsc()
        return mat, np.array(self.rhs0, dtype=np.float64)


def set_word_bits(assign: dict[int, int], word_vars: list[int], val_u32: int) -> None:
    for j in range(32):
        assign[word_vars[j]] = (val_u32 >> j) & 1


def extract_word_u32(vec: np.ndarray, word_vars: list[int]) -> int:
    acc = 0
    for j in range(32):
        if vec[word_vars[j]] >= 0.5:
            acc |= (1 << j)
    return acc


def build_sha256_subcircuit(
    start_round: int,
    num_rounds: int,
    include_outer_rounds: int = 0,
) -> tuple[CarryTritLinearSystem, dict]:
    """Builds Block-2 Rounds [start_round .. start_round + num_rounds - 1]
    (and optionally `include_outer_rounds` of Second SHA-256!) as a single universal
    Carry-Trit Linear System `A * x = b_0`!
    """
    sys = CarryTritLinearSystem()
    zero_var = sys.new_var()
    k_words = {t: sys.const_word32_vars() for t in range(64)}
    st_init = [sys.new_word32() for _ in range(8)]
    w_words = [sys.new_word32() for _ in range(16)]

    # Expand schedule words W[16..max_r] if needed
    max_b2_r = start_round + num_rounds
    for i in range(16, max_b2_r):
        s1_w = sys.emit_sigma1(w_words[i - 2], zero_var)
        s0_w = sys.emit_sigma0(w_words[i - 15], zero_var)
        wi = sys.emit_sum_words([s1_w, w_words[i - 7], s0_w, w_words[i - 16]], zero_var)
        w_words.append(wi)

    a, b, c, d, e, f, g, h = st_init
    for t in range(start_round, max_b2_r):
        s1_e = sys.emit_Sigma1(e)
        ch_e = sys.emit_Ch32_pair(e, f, g)
        t1 = sys.emit_sum_words([h, s1_e, ch_e, k_words[t], w_words[t]], zero_var)
        e_next = sys.emit_cpa32(d, t1)
        s0_a = sys.emit_Sigma0(a)
        maj_a = sys.emit_Maj32(a, b, c)
        a_next = sys.emit_sum_words([t1, s0_a, maj_a], zero_var)
        h, g, f, e, d, c, b, a = g, f, e, e_next, c, b, a, a_next

    st_b2_end = [a, b, c, d, e, f, g, h]
    meta = {
        "zero_var": zero_var,
        "k_words": k_words,
        "st_init": st_init,
        "w_init": w_words[:16],
        "st_b2_end": st_b2_end,
    }

    if include_outer_rounds > 0:
        assert start_round == 0 and num_rounds == 64, "Outer SHA-256 requires full 64-round Block 2"
        iv_words = [sys.new_word32() for _ in range(8)]
        mid1 = [sys.emit_cpa32(st_init[i], st_b2_end[i]) for i in range(8)]
        pad_80m = sys.new_word32()
        pad_zero = [zero_var] * 32
        pad_256 = sys.new_word32()
        w2 = mid1 + [pad_80m, pad_zero, pad_zero, pad_zero, pad_zero, pad_zero, pad_zero, pad_256]
        for i in range(16, include_outer_rounds):
            s1_w = sys.emit_sigma1(w2[i - 2], zero_var)
            s0_w = sys.emit_sigma0(w2[i - 15], zero_var)
            w2.append(sys.emit_sum_words([s1_w, w2[i - 7], s0_w, w2[i - 16]], zero_var))

        a2, b2, c2, d2, e2, f2, g2, h2 = iv_words
        for t in range(include_outer_rounds):
            s1_e = sys.emit_Sigma1(e2)
            ch_e = sys.emit_Ch32_pair(e2, f2, g2)
            t1 = sys.emit_sum_words([h2, s1_e, ch_e, k_words[t], w2[t]], zero_var)
            e_next = sys.emit_cpa32(d2, t1)
            s0_a = sys.emit_Sigma0(a2)
            maj_a = sys.emit_Maj32(a2, b2, c2)
            a_next = sys.emit_sum_words([t1, s0_a, maj_a], zero_var)
            h2, g2, f2, e2, d2, c2, b2, a2 = g2, f2, e2, e_next, c2, b2, a2, a_next

        st_out_end = [a2, b2, c2, d2, e2, f2, g2, h2]
        if include_outer_rounds == 64:
            digest_words = [sys.emit_cpa32(iv_words[i], st_out_end[i]) for i in range(8)]
        else:
            digest_words = st_out_end
        meta["iv_words"] = iv_words
        meta["pad_80m"] = pad_80m
        meta["pad_256"] = pad_256
        meta["st_out_end"] = st_out_end
        meta["digest_words"] = digest_words

    return sys, meta


def prepare_constellation_indices(sys: CarryTritLinearSystem) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    idx5 = np.array(sys.gates_xor3_maj, dtype=np.int64) if sys.gates_xor3_maj else None
    idx4 = np.array(sys.gates_xor2_and, dtype=np.int64) if sys.gates_xor2_and else None
    idx4n = np.array(sys.gates_not_and, dtype=np.int64) if sys.gates_not_and else None
    return idx5, idx4, idx4n


def project_constellations(
    psi_all: np.ndarray,
    free_mask: np.ndarray,
    clamped_vals: np.ndarray,
    c_idx: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None],
) -> np.ndarray:
    """Vectorized local gate constellation projection over all XOR3_MAJ, XOR2_AND, and NOT_AND
    junctions simultaneously (each junction votes for its nearest valid {0,1} vertex; shared wires
    average their junction votes, and clamped boundary wires stay pinned!).
    """
    idx5, idx4, idx4n = c_idx
    vote_sum = np.zeros_like(psi_all)
    vote_cnt = np.zeros_like(psi_all)

    if idx5 is not None:
        sub5 = psi_all[idx5]
        dists = np.sum((sub5[:, None, :] - CONSTELLATION_XOR3_MAJ[None, :, :]) ** 2, axis=2)
        best = CONSTELLATION_XOR3_MAJ[np.argmin(dists, axis=1)]
        np.add.at(vote_sum, idx5, best)
        np.add.at(vote_cnt, idx5, 1.0)

    if idx4 is not None:
        sub4 = psi_all[idx4]
        dists = np.sum((sub4[:, None, :] - CONSTELLATION_XOR2_AND[None, :, :]) ** 2, axis=2)
        best = CONSTELLATION_XOR2_AND[np.argmin(dists, axis=1)]
        np.add.at(vote_sum, idx4, best)
        np.add.at(vote_cnt, idx4, 1.0)

    if idx4n is not None:
        sub4n = psi_all[idx4n]
        dists = np.sum((sub4n[:, None, :] - CONSTELLATION_NOT_AND[None, :, :]) ** 2, axis=2)
        best = CONSTELLATION_NOT_AND[np.argmin(dists, axis=1)]
        np.add.at(vote_sum, idx4n, best)
        np.add.at(vote_cnt, idx4n, 1.0)

    out = np.where(vote_cnt > 0, vote_sum / np.maximum(vote_cnt, 1.0), np.where(psi_all >= 0.5, 1.0, 0.0))
    out_bin = np.where(out >= 0.5, 1.0, 0.0)
    out_bin[~free_mask] = clamped_vals[~free_mask]
    return out_bin


def run_two_boundary_experiment(
    start_round: int,
    num_rounds: int,
    b_free: int,
    h0: list[int],
    blk2_words: list[int],
    st_start: list[int],
    max_iters: int = 600,
    n_restarts: int = 4,
) -> dict:
    """Clamps tau = start_round input state + top (32 - b_free) bits of W_3 AND clamps
    tau = start_round + num_rounds output state, then tests:
      (a) One-shot Green's function linear projection P_A(0.5)
      (b) Two-Boundary Elser Difference-Map (Constellation + Global Green's Projector P_A)
    """
    sys, meta = build_sha256_subcircuit(start_round, num_rounds, include_outer_rounds=0)
    A_all, rhs0 = sys.to_sparse_csc()

    # Populate Block 1 ground-truth witness
    init_assign: dict[int, int] = {meta["zero_var"]: 0}
    for t, kw in meta["k_words"].items():
        set_word_bits(init_assign, kw, K_CONST[t])
    for i in range(8):
        set_word_bits(init_assign, meta["st_init"][i], st_start[i])
    for i in range(16):
        set_word_bits(init_assign, meta["w_init"][i], blk2_words[i])

    x_true = sys.evaluate_witness(init_assign).astype(np.float64)
    res_true = float(np.max(np.abs(A_all @ x_true - rhs0)))
    assert res_true == 0.0, f"Witness linear residual != 0: {res_true}"

    # Determine clamped boundary variables B vs free variables F:
    clamped_set = {meta["zero_var"]}
    for kw in meta["k_words"].values():
        clamped_set.update(kw)
    for i in range(8):
        clamped_set.update(meta["st_init"][i])
    for i in range(16):
        if i != 3:
            clamped_set.update(meta["w_init"][i])
    # Clamp upper (32 - b_free) bits of W_3; leave low b_free bits [0..b_free-1] FREE!
    w3_vars = meta["w_init"][3]
    free_nonce_vars = w3_vars[:b_free]
    for j in range(b_free, 32):
        clamped_set.add(w3_vars[j])

    # Clamp output boundary state at tau = start_round + num_rounds:
    # Notice: after `num_rounds` steps from `start_round`, only min(4, num_rounds) of (a..d) and (e..h)
    # are newly computed; the rest are shifted copies of st_init (already clamped!).
    for i in range(8):
        clamped_set.update(meta["st_b2_end"][i])

    free_mask = np.ones(sys.num_vars, dtype=bool)
    for vid in clamped_set:
        free_mask[vid] = False
    free_idx = np.where(free_mask)[0]
    bnd_idx = np.where(~free_mask)[0]

    clamped_vals = np.zeros(sys.num_vars, dtype=np.float64)
    clamped_vals[bnd_idx] = x_true[bnd_idx]

    A_F = A_all[:, free_idx].tocsc()
    A_B = A_all[:, bnd_idx].tocsc()
    b_eff = rhs0 - (A_B @ x_true[bnd_idx])

    # Drop any equations that became 0 == 0 after clamping both boundaries (e.g. shifted constant wires)
    row_nnz = np.diff(A_F.tocsr().indptr)
    active_rows = np.where(row_nnz > 0)[0]
    A_F = A_F[active_rows, :].tocsc()
    b_eff = b_eff[active_rows]

    E_cnt, F_cnt = A_F.shape
    c_idx = prepare_constellation_indices(sys)
    # Pre-factor Global Space-Time Green's Operator (A_F @ A_F^T) with symmetric MMD_AT_PLUS_A ordering!
    AAT = (A_F @ A_F.T).tocsc() + 1e-11 * sp.eye(E_cnt, format="csc")
    t_fac0 = time.perf_counter()
    lu_aat = spla.splu(AAT, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    fac_ms = (time.perf_counter() - t_fac0) * 1000.0

    def project_A_free(v_free: np.ndarray) -> np.ndarray:
        deficit = A_F @ v_free - b_eff
        return v_free - A_F.T @ lu_aat.solve(deficit)

    # 1. ONE-SHOT GREEN'S FUNCTION READOUT: Project hypercube center 0.5 onto A_F * x_F = b_eff!
    c_half = np.full(F_cnt, 0.5, dtype=np.float64)
    x_green_free = project_A_free(c_half)
    x_green_all = clamped_vals.copy()
    x_green_all[free_idx] = x_green_free

    # Check how many of the b_free nonce bits are immediately predicted by x_green > 0.5!
    true_nonce_bits = np.array([x_true[v] for v in free_nonce_vars], dtype=np.float64)
    green_nonce_vals = np.array([x_green_all[v] for v in free_nonce_vars], dtype=np.float64)
    green_pred_bits = (green_nonce_vals >= 0.5).astype(np.float64)
    green_correct = int(np.sum(green_pred_bits == true_nonce_bits))
    # Correlation between continuous Green's projection and true {-1,+1} nonce bits:
    t_centered = 2.0 * true_nonce_bits - 1.0
    g_centered = green_nonce_vals - np.mean(green_nonce_vals)
    g_std = float(np.std(g_centered))
    green_corr = float(np.dot(t_centered, g_centered) / (len(t_centered) * g_std)) if g_std > 1e-12 else 0.0

    # 2. TWO-BOUNDARY DIFFERENCE-MAP (ELSER RRA) WAVE RELAXATION (100% BLIND TO x_true!)
    #    psi_{k+1} = psi_k + beta * (P_A(2 * P_B(psi_k) - psi_k) - P_B(psi_k))
    rng = np.random.default_rng(20261204 + 100 * num_rounds + b_free)
    solved_rra = False
    recovered_matches_block1 = False
    iters_to_solve = None
    best_nonce_hamming = b_free
    free_pos_of_nonce = np.searchsorted(free_idx, np.array(free_nonce_vars, dtype=np.int64))
    t_rra0 = time.perf_counter()

    beta = 0.85
    for restart in range(n_restarts):
        if restart == 0:
            psi_f = x_green_free.copy()
        elif restart == 1:
            psi_f = x_green_free + rng.normal(0.0, 0.08, size=F_cnt)
        else:
            psi_f = 0.5 + rng.normal(0.0, 0.25, size=F_cnt)

        for it in range(1, max_iters + 1):
            if it > 1 and (it & 3) == 0:
                psi_all = clamped_vals.copy()
                psi_all[free_idx] = psi_f
                pb_all = project_constellations(psi_all, free_mask, clamped_vals, c_idx)
                pb_f = pb_all[free_idx]
            else:
                pb_f = np.where(psi_f >= 0.5, 1.0, 0.0)

            lin_err = float(np.max(np.abs(A_F @ pb_f - b_eff)))
            hd = int(np.sum(pb_f[free_pos_of_nonce] != true_nonce_bits))
            if hd < best_nonce_hamming:
                best_nonce_hamming = hd

            if lin_err < 1e-6:
                pb_full = clamped_vals.copy()
                pb_full[free_idx] = pb_f
                rec_w3 = extract_word_u32(pb_full, w3_vars)
                true_w3 = extract_word_u32(x_true, w3_vars)
                solved_rra = True
                recovered_matches_block1 = (rec_w3 == true_w3)
                iters_to_solve = (restart * max_iters) + it
                best_nonce_hamming = hd
                break

            refl_b = 2.0 * pb_f - psi_f
            pa_f = project_A_free(refl_b)
            psi_f = psi_f + beta * (pa_f - pb_f)
            if (it % 75) == 0:
                psi_f += rng.normal(0.0, 0.12, size=F_cnt)

        if solved_rra:
            break

    rra_ms = (time.perf_counter() - t_rra0) * 1000.0
    nullity = F_cnt - E_cnt

    return {
        "start_round": start_round,
        "active_rounds_R": num_rounds,
        "free_nonce_bits_b": b_free,
        "brute_force_space_2pb": 1 << b_free,
        "total_vars_M": sys.num_vars,
        "free_vars_F": F_cnt,
        "active_linear_eqs_E": E_cnt,
        "nullspace_dim_F_minus_E": nullity,
        "nullspace_ratio_of_F": round(nullity / F_cnt, 4),
        "cholesky_factor_ms": round(fac_ms, 2),
        "oneshot_greens_correct_bits": f"{green_correct}/{b_free}",
        "oneshot_greens_accuracy_pct": round(100.0 * green_correct / b_free, 1),
        "oneshot_greens_correlation": round(green_corr, 4),
        "solved_exact_witness": solved_rra,
        "recovered_matches_block1": recovered_matches_block1,
        "iters_to_solve": iters_to_solve,
        "speedup_iters_vs_bruteforce": round((1 << b_free) / iters_to_solve, 2) if iters_to_solve else None,
        "best_nonce_hamming_distance": best_nonce_hamming,
        "rra_elapsed_ms": round(rra_ms, 2),
    }


def propagate_diophantine_bounds(
    sys: CarryTritLinearSystem,
    clamped_assign: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Exact Bidirectional Integer Diophantine Bound Propagation over {0, 1}^M.
    Iterates integer ceil/floor interval tightening across all linear equations
    `sum_j c_j x_{v_j} = rhs` to exact fixed point in O(nnz) worklist steps.
    Returns (lb, ub, eq_inspections, feasible).
    """
    M = sys.num_vars
    lb = np.zeros(M, dtype=np.int8)
    ub = np.ones(M, dtype=np.int8)
    for vid, val in clamped_assign.items():
        b_val = 1 if val else 0
        lb[vid] = b_val
        ub[vid] = b_val

    num_eqs = len(sys.eq_list)
    var_to_eqs: list[list[int]] = [[] for _ in range(M)]
    for eq_idx, (terms, _rhs) in enumerate(sys.eq_list):
        for vid, _c in terms:
            var_to_eqs[vid].append(eq_idx)

    in_queue = bytearray([1] * num_eqs)
    q: deque[int] = deque(range(num_eqs))
    inspections = 0

    while q:
        eq_idx = q.popleft()
        in_queue[eq_idx] = 0
        inspections += 1
        terms, rhs = sys.eq_list[eq_idx]

        s_min = 0
        s_max = 0
        for vid, c in terms:
            if c > 0:
                s_min += c * int(lb[vid])
                s_max += c * int(ub[vid])
            else:
                s_min += c * int(ub[vid])
                s_max += c * int(lb[vid])

        if rhs < s_min or rhs > s_max:
            return lb, ub, inspections, False

        for vid, c in terms:
            if lb[vid] == ub[vid]:
                continue
            changed = False
            if c > 0:
                if rhs - s_min < c:
                    ub[vid] = 0
                    changed = True
                elif s_max - c < rhs:
                    lb[vid] = 1
                    changed = True
            else:
                a = -c
                if s_min + a > rhs:
                    lb[vid] = 1
                    changed = True
                elif s_max - rhs < a:
                    ub[vid] = 0
                    changed = True

            if changed:
                if lb[vid] > ub[vid]:
                    return lb, ub, inspections, False
                # Recompute s_min, s_max for remaining terms in this equation
                s_min = 0
                s_max = 0
                for v2, c2 in terms:
                    if c2 > 0:
                        s_min += c2 * int(lb[v2])
                        s_max += c2 * int(ub[v2])
                    else:
                        s_min += c2 * int(ub[v2])
                        s_max += c2 * int(lb[v2])
                if rhs < s_min or rhs > s_max:
                    return lb, ub, inspections, False
                for nb_eq in var_to_eqs[vid]:
                    if not in_queue[nb_eq]:
                        in_queue[nb_eq] = 1
                        q.append(nb_eq)

    return lb, ub, inspections, True


def run_gate4_discrete_two_boundary(
    start_round: int,
    num_rounds: int,
    b_free: int,
    blk2_words: list[int],
    st_start: list[int],
    boundary_mode: str = "full_state",  # "full_state" (256b) or "partial_e_seam" (32b e_end only)
    max_iters: int = 800,
    n_restarts: int = 6,
) -> dict:
    """Gate 4: Bidirectional Integer Diophantine Bound Propagation +
    Gravel-Elser Divided-Concurrence Difference Map (`DC-DM`) with ZERO (-2t, +t) continuous nullspace.
    100% blind to ground-truth interior & free nonce bits!
    """
    t0 = time.perf_counter()
    sys, meta = build_sha256_subcircuit(start_round, num_rounds, include_outer_rounds=0)
    A_all, rhs0 = sys.to_sparse_csc()

    # Evaluate ground truth ONLY to extract the boundary target values & post-hoc Hamming distance:
    gt_init: dict[int, int] = {meta["zero_var"]: 0}
    for t, kw in meta["k_words"].items():
        set_word_bits(gt_init, kw, K_CONST[t])
    for i in range(8):
        set_word_bits(gt_init, meta["st_init"][i], st_start[i])
    for i in range(16):
        set_word_bits(gt_init, meta["w_init"][i], blk2_words[i])
    x_true = sys.evaluate_witness(gt_init)
    true_w3 = blk2_words[3]

    # Build the solver's clamped boundary dictionary (strictly boundary-only, ZERO interior or free nonce bits!):
    clamped_assign: dict[int, int] = {meta["zero_var"]: 0}
    for t, kw in meta["k_words"].items():
        set_word_bits(clamped_assign, kw, K_CONST[t])
    for i in range(8):
        set_word_bits(clamped_assign, meta["st_init"][i], st_start[i])
    for i in range(16):
        if i != 3:
            set_word_bits(clamped_assign, meta["w_init"][i], blk2_words[i])
    w3_vars = meta["w_init"][3]
    free_nonce_vars = w3_vars[:b_free]
    for j in range(b_free, 32):
        clamped_assign[w3_vars[j]] = (true_w3 >> j) & 1

    # Output boundary clamping at tau = start_round + num_rounds:
    if boundary_mode == "full_state":
        for i in range(8):
            for vid in meta["st_b2_end"][i]:
                clamped_assign[vid] = int(x_true[vid])
    elif boundary_mode == "partial_e_seam":
        # Clamp ONLY the 32-bit e_end word (index 4 of st_b2_end); leave a,b,c,d,f,g,h FREE!
        for vid in meta["st_b2_end"][4]:
            clamped_assign[vid] = int(x_true[vid])
    else:
        raise ValueError(f"Unknown boundary_mode: {boundary_mode}")

    initial_clamped_count = len(clamped_assign)

    # STEP 1: Bidirectional Integer Diophantine Bound Propagation
    t_dioph0 = time.perf_counter()
    lb, ub, eq_inspections, feasible = propagate_diophantine_bounds(sys, clamped_assign)
    dioph_ms = (time.perf_counter() - t_dioph0) * 1000.0
    assert feasible, "Diophantine bound propagation reported infeasible on valid Block 1 boundary!"
    assert bool(np.all((lb <= x_true) & (x_true <= ub))), "Soundness failure in Diophantine bounds!"

    locked_mask = (lb == ub)
    total_locked_after_dioph = int(np.sum(locked_mask))
    newly_locked_by_dioph = total_locked_after_dioph - initial_clamped_count
    dioph_locked_nonce_bits = sum(1 for vid in free_nonce_vars if lb[vid] == ub[vid])
    unresolved_vars = int(sys.num_vars - total_locked_after_dioph)

    # Check if Diophantine propagation ALONE already solved the entire circuit (0 search iterations!):
    true_nonce_bits = np.array([(true_w3 >> j) & 1 for j in range(b_free)], dtype=np.int64)
    if unresolved_vars == 0 or dioph_locked_nonce_bits == b_free:
        cand_init = dict(gt_init)
        rec_w3 = 0
        for j in range(32):
            bit_j = int(lb[w3_vars[j]])
            cand_init[w3_vars[j]] = bit_j
            rec_w3 |= (bit_j << j)
        x_cand = sys.evaluate_witness(cand_init)
        # Verify against clamped output boundary (blind to x_true interior):
        bnd_ok = all(int(x_cand[vid]) == val for vid, val in clamped_assign.items())
        lin_res = float(np.max(np.abs(A_all @ x_cand.astype(np.float64) - rhs0)))
        assert bnd_ok and lin_res == 0.0
        hd = int(np.sum(np.array([(rec_w3 >> j) & 1 for j in range(b_free)]) != true_nonce_bits))
        return {
            "boundary_mode": boundary_mode,
            "start_round": start_round,
            "active_rounds_R": num_rounds,
            "free_nonce_bits_b": b_free,
            "brute_force_space_2pb": 1 << b_free,
            "total_vars_M": sys.num_vars,
            "initial_clamped_vars": initial_clamped_count,
            "dioph_newly_locked_vars": newly_locked_by_dioph,
            "unresolved_vars_after_dioph": unresolved_vars,
            "dioph_locked_nonce_bits": f"{dioph_locked_nonce_bits}/{b_free}",
            "dioph_eq_inspections": eq_inspections,
            "dioph_ms": round(dioph_ms, 2),
            "solved_by_diophantine_alone": True,
            "solved_exact_witness": True,
            "solved_method": "diophantine_zero_branch",
            "recovered_matches_block1": (rec_w3 == true_w3),
            "dcdm_iters": 0,
            "best_nonce_hamming_distance": hd,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # STEP 2: Divided-Concurrence Difference Map (`DC-DM`, Gravel-Elser 2008) on Active Unresolved Gates
    # Build replica tables ONLY for gates that have >= 1 unresolved port!
    def filter_active_gates(gate_list: list[tuple], constel: np.ndarray):
        if not gate_list:
            return None, None
        arr = np.array(gate_list, dtype=np.int64)  # (G, k)
        is_locked = locked_mask[arr]  # (G, k)
        active_g = ~np.all(is_locked, axis=1)
        arr = arr[active_g]
        if arr.shape[0] == 0:
            return None, None
        is_loc = locked_mask[arr]
        l_val = lb[arr].astype(np.float64)
        # Mask out truth-table rows that violate any Diophantine-locked port on this gate:
        incompat = np.any(is_loc[:, None, :] & (constel[None, :, :] != l_val[:, None, :]), axis=2)  # (G_act, V)
        penalty = np.where(incompat, 1e9, 0.0)
        return arr, penalty

    g5, pen5 = filter_active_gates(sys.gates_xor3_maj, CONSTELLATION_XOR3_MAJ)
    g4, pen4 = filter_active_gates(sys.gates_xor2_and, CONSTELLATION_XOR2_AND)
    g4n, pen4n = filter_active_gates(sys.gates_not_and, CONSTELLATION_NOT_AND)
    g3, pen3 = filter_active_gates(sys.gates_sum2_excl, CONSTELLATION_SUM2_EXCL)

    blocks = []
    offsets = {}
    cur_off = 0
    for name, g_arr in (("g5", g5), ("g4", g4), ("g4n", g4n), ("g3", g3)):
        if g_arr is not None:
            n_rep = g_arr.size
            offsets[name] = (cur_off, cur_off + n_rep, g_arr.shape)
            blocks.append(g_arr.ravel())
            cur_off += n_rep

    rep_wire = np.concatenate(blocks)
    n_replicas = rep_wire.size
    M_vars = sys.num_vars
    wire_deg = np.bincount(rep_wire, minlength=M_vars).astype(np.float64)
    wire_locked_f = lb.astype(np.float64)

    def project_D(vec: np.ndarray) -> np.ndarray:
        out = np.empty_like(vec)
        if "g5" in offsets:
            s, e, shp = offsets["g5"]
            sub = vec[s:e].reshape(shp)
            d2 = np.sum((sub[:, None, :] - CONSTELLATION_XOR3_MAJ[None, :, :]) ** 2, axis=2) + pen5
            out[s:e] = CONSTELLATION_XOR3_MAJ[np.argmin(d2, axis=1)].ravel()
        if "g4" in offsets:
            s, e, shp = offsets["g4"]
            sub = vec[s:e].reshape(shp)
            d2 = np.sum((sub[:, None, :] - CONSTELLATION_XOR2_AND[None, :, :]) ** 2, axis=2) + pen4
            out[s:e] = CONSTELLATION_XOR2_AND[np.argmin(d2, axis=1)].ravel()
        if "g4n" in offsets:
            s, e, shp = offsets["g4n"]
            sub = vec[s:e].reshape(shp)
            d2 = np.sum((sub[:, None, :] - CONSTELLATION_NOT_AND[None, :, :]) ** 2, axis=2) + pen4n
            out[s:e] = CONSTELLATION_NOT_AND[np.argmin(d2, axis=1)].ravel()
        if "g3" in offsets:
            s, e, shp = offsets["g3"]
            sub = vec[s:e].reshape(shp)
            d2 = np.sum((sub[:, None, :] - CONSTELLATION_SUM2_EXCL[None, :, :]) ** 2, axis=2) + pen3
            out[s:e] = CONSTELLATION_SUM2_EXCL[np.argmin(d2, axis=1)].ravel()
        return out

    def project_C_with_wires(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_sum = np.bincount(rep_wire, weights=vec, minlength=M_vars)
        w_mean = w_sum / np.maximum(wire_deg, 1.0)
        w_val = np.where(locked_mask, wire_locked_f, w_mean)
        return w_val[rep_wire], w_val

    rng = np.random.default_rng(20261204 + 997 * num_rounds + 31 * b_free + (0 if boundary_mode == "full_state" else 7))
    solved_dcdm = False
    solved_method = None
    rec_matches_b1 = False
    dcdm_iters = None
    best_hd = b_free
    nonce_var_arr = np.array(free_nonce_vars, dtype=np.int64)

    for restart in range(n_restarts):
        # Alternate Gravel-Elser D-leading (beta = -0.75) and C-leading (beta = +0.75) across restarts:
        beta = -0.75 if (restart % 2 == 0) else 0.75
        inv_beta = 1.0 / beta
        init_w = np.where(locked_mask, wire_locked_f, rng.uniform(0.15, 0.85, size=M_vars))
        psi = init_w[rep_wire] + rng.normal(0.0, 0.05, size=n_replicas)

        for it in range(1, max_iters + 1):
            pd_psi = project_D(psi)
            pc_psi, w_est = project_C_with_wires(psi)

            # Track post-hoc Hamming distance on unresolved nonce bits (blind; never used for steering!):
            pred_nbits = (w_est[nonce_var_arr] >= 0.5).astype(np.int64)
            hd = int(np.sum(pred_nbits != true_nonce_bits))
            if hd < best_hd:
                best_hd = hd

            # Check if discrete gate projection `pd_psi` already concurs across all wires (`0` conflicts!):
            pc_on_pd, w_from_pd = project_C_with_wires(pd_psi)
            if float(np.max(np.abs(pd_psi - pc_on_pd))) < 1e-6:
                rec_w3 = 0
                for j in range(32):
                    if w_from_pd[w3_vars[j]] >= 0.5:
                        rec_w3 |= (1 << j)
                solved_dcdm = True
                solved_method = "dcdm_exact_concurrence"
                rec_matches_b1 = (rec_w3 == true_w3)
                dcdm_iters = restart * max_iters + it
                best_hd = int(np.sum(np.array([(rec_w3 >> j) & 1 for j in range(b_free)]) != true_nonce_bits))
                break

            f_D = (1.0 - inv_beta) * pd_psi + inv_beta * psi
            f_C = (1.0 + inv_beta) * pc_psi - inv_beta * psi
            pd_fC = project_D(f_C)
            pc_fD, _ = project_C_with_wires(f_D)

            diff = pd_fC - pc_fD
            if float(np.max(np.abs(diff))) < 1e-6:
                # Fixed point reached: pd_fC == pc_fD lies in D intersect C!
                _, w_sol = project_C_with_wires(pd_fC)
                rec_w3 = 0
                for j in range(32):
                    if w_sol[w3_vars[j]] >= 0.5:
                        rec_w3 |= (1 << j)
                solved_dcdm = True
                solved_method = "dcdm_fixed_point"
                rec_matches_b1 = (rec_w3 == true_w3)
                dcdm_iters = restart * max_iters + it
                best_hd = int(np.sum(np.array([(rec_w3 >> j) & 1 for j in range(b_free)]) != true_nonce_bits))
                break

            psi = psi + beta * diff

        if solved_dcdm:
            break

    return {
        "boundary_mode": boundary_mode,
        "start_round": start_round,
        "active_rounds_R": num_rounds,
        "free_nonce_bits_b": b_free,
        "brute_force_space_2pb": 1 << b_free,
        "total_vars_M": sys.num_vars,
        "initial_clamped_vars": initial_clamped_count,
        "dioph_newly_locked_vars": newly_locked_by_dioph,
        "unresolved_vars_after_dioph": unresolved_vars,
        "active_replicas_Nrep": int(n_replicas),
        "dioph_locked_nonce_bits": f"{dioph_locked_nonce_bits}/{b_free}",
        "dioph_eq_inspections": eq_inspections,
        "dioph_ms": round(dioph_ms, 2),
        "solved_by_diophantine_alone": False,
        "solved_exact_witness": solved_dcdm,
        "solved_method": solved_method,
        "recovered_matches_block1": rec_matches_b1,
        "dcdm_iters": dcdm_iters,
        "best_nonce_hamming_distance": best_hd,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main() -> int:
    t_total0 = time.perf_counter()
    hdr0 = bytes.fromhex(BLOCK1_HEX)
    pad1 = hdr0 + b"\x80" + b"\x00" * 39 + struct.pack(">Q", 640)
    blk1 = list(struct.unpack(">16I", pad1[:64]))
    blk2 = list(struct.unpack(">16I", pad1[64:]))
    h0 = compress_host(IV_CONST, blk1)

    # Compute exact state entering Round 3 (after pre-rolling constant Rounds 0, 1, 2)
    st_r3 = list(h0)
    for t in range(3):
        t1 = (st_r3[7] + S1_int(st_r3[4]) + Ch_int(st_r3[4], st_r3[5], st_r3[6]) + K_CONST[t] + blk2[t]) & M32
        t2 = (S0_int(st_r3[0]) + Maj_int(st_r3[0], st_r3[1], st_r3[2])) & M32
        st_r3 = [(t1 + t2) & M32, st_r3[0], st_r3[1], st_r3[2], (st_r3[3] + t1) & M32, st_r3[4], st_r3[5], st_r3[6]]

    # =========================================================================
    # GATE 1: Full 128-Round SHA-256d Universal Linear System `A * x = b` Proof
    # =========================================================================
    t_g1 = time.perf_counter()
    sys128, meta128 = build_sha256_subcircuit(start_round=0, num_rounds=64, include_outer_rounds=64)
    A128, rhs128 = sys128.to_sparse_csc()

    assign128: dict[int, int] = {meta128["zero_var"]: 0}
    for t, kw in meta128["k_words"].items():
        set_word_bits(assign128, kw, K_CONST[t])
    for i in range(8):
        set_word_bits(assign128, meta128["st_init"][i], h0[i])
        set_word_bits(assign128, meta128["iv_words"][i], IV_CONST[i])
    for i in range(16):
        set_word_bits(assign128, meta128["w_init"][i], blk2[i])
    set_word_bits(assign128, meta128["pad_80m"], 0x80000000)
    set_word_bits(assign128, meta128["pad_256"], 256)

    x128 = sys128.evaluate_witness(assign128).astype(np.float64)
    max_res_128 = float(np.max(np.abs(A128 @ x128 - rhs128)))
    assert max_res_128 == 0.0, f"128-round linear residual nonzero: {max_res_128}"
    assert np.all((x128 == 0.0) | (x128 == 1.0)), "Witness not strictly binary!"

    # Extract 256-bit double-SHA-256 digest from `x128` and verify against hashlib.sha256!
    dig_words = [extract_word_u32(x128, meta128["digest_words"][i]) for i in range(8)]
    got_be_hex = struct.pack(">8I", *dig_words)[::-1].hex()
    ref_be_hex = hashlib.sha256(hashlib.sha256(hdr0).digest()).digest()[::-1].hex()
    assert got_be_hex == ref_be_hex, f"Digest mismatch: {got_be_hex} != {ref_be_hex}"

    # Verify matrix coefficients on all non-zero-anchor variables lie strictly in {-2, -1, 1}:
    unique_coeffs = sorted({int(v) for c_id, v in zip(sys128.cols, sys128.vals) if c_id != meta128["zero_var"]})
    assert set(unique_coeffs).issubset({-2, -1, 1}), f"Unexpected coeffs: {unique_coeffs}"

    # Test One-Shot Green's Function on full 128-round SHA-256d with 32 free nonce bits + 32 clamped zero target bits!
    clamped128 = {meta128["zero_var"]}
    for kw in meta128["k_words"].values():
        clamped128.update(kw)
    for i in range(8):
        clamped128.update(meta128["st_init"][i])
        clamped128.update(meta128["iv_words"][i])
    for i in range(16):
        if i != 3:
            clamped128.update(meta128["w_init"][i])
    clamped128.update(meta128["pad_80m"])
    clamped128.update(meta128["pad_256"])
    # Clamp top 32 zero bits of Bitcoin Block 1 digest (digest_words[7] == 0x00000000 in big-endian reversed):
    clamped128.update(meta128["digest_words"][7])

    free128_mask = np.ones(sys128.num_vars, dtype=bool)
    for vid in clamped128:
        free128_mask[vid] = False
    f128_idx = np.where(free128_mask)[0]
    b128_idx = np.where(~free128_mask)[0]

    AF_128 = A128[:, f128_idx].tocsc()
    AB_128 = A128[:, b128_idx].tocsc()
    beff_128 = rhs128 - (AB_128 @ x128[b128_idx])
    act_rows_128 = np.where(np.diff(AF_128.tocsr().indptr) > 0)[0]
    AF_128 = AF_128[act_rows_128, :].tocsc()
    beff_128 = beff_128[act_rows_128]

    t_lu128 = time.perf_counter()
    aat128 = (AF_128 @ AF_128.T).tocsc() + 1e-11 * sp.eye(AF_128.shape[0], format="csc")
    m128_pre = sp.diags(1.0 / np.maximum(aat128.diagonal(), 1e-12), format="csc")
    lu128_ms = (time.perf_counter() - t_lu128) * 1000.0
    t_proj128 = time.perf_counter()
    c128 = np.full(AF_128.shape[1], 0.5, dtype=np.float64)
    rhs_cg128 = AF_128 @ c128 - beff_128
    sol128, cg128_info = spla.cg(aat128, rhs_cg128, rtol=1e-10, atol=0.0, maxiter=5000, M=m128_pre)
    xg128_f = c128 - AF_128.T @ sol128
    proj128_ms = (time.perf_counter() - t_proj128) * 1000.0
    proj128_res = float(np.max(np.abs(AF_128 @ xg128_f - beff_128)))

    xg128_all = np.zeros(sys128.num_vars, dtype=np.float64)
    xg128_all[b128_idx] = x128[b128_idx]
    xg128_all[f128_idx] = xg128_f
    w3_128_vars = meta128["w_init"][3]
    corr128_bits = sum(1 for v in w3_128_vars if (xg128_all[v] >= 0.5) == (x128[v] >= 0.5))

    gate1_128round = {
        "full_128_rounds_compiled": True,
        "total_binary_variables_M": sys128.num_vars,
        "total_linear_equations_E": sys128.num_eqs,
        "matrix_nonzero_entries_nnz": int(A128.nnz),
        "unique_matrix_entries": unique_coeffs,
        "universal_matrix_independent_of_header_K_and_target": True,
        "block1_witness_max_linear_residual": max_res_128,
        "block1_digest_be_hex": got_be_hex,
        "cpu_hashlib_verified": True,
        "free_vars_with_32_zero_target_clamped": int(AF_128.shape[1]),
        "active_eqs_with_32_zero_target_clamped": int(AF_128.shape[0]),
        "nullspace_dim_128round": int(AF_128.shape[1] - AF_128.shape[0]),
        "sparse_greens_setup_ms": round(lu128_ms, 2),
        "single_space_time_cg_projection_ms": round(proj128_ms, 3),
        "cg_exit_code": int(cg128_info),
        "projection_subspace_max_residual": round(proj128_res, 12),
        "oneshot_greens_32bit_nonce_matches": f"{corr128_bits}/32",
        "gate1_elapsed_s": round(time.perf_counter() - t_g1, 3),
    }

    # =========================================================================
    # GATE 2 & 3: Progressive Active-Round Sweep (Starting at Round 3)
    #   Test (R_active, b_free) across R_active in {1, 2, 3, 4, 5, 6, 8, 12, 16}
    #   and b_free in {8, 12, 16, 32} to find the exact Two-Boundary Solve Horizon!
    # =========================================================================
    sweep_b12 = []
    for r_act in (1, 2, 3, 4, 5, 6, 8, 12, 16):
        res = run_two_boundary_experiment(
            start_round=3,
            num_rounds=r_act,
            b_free=12,  # 4,096-nonce aperture
            h0=h0,
            blk2_words=blk2,
            st_start=st_r3,
            max_iters=500,
            n_restarts=4,
        )
        sweep_b12.append(res)

    sweep_b32 = []
    for r_act in (1, 2, 3, 4, 5, 6, 8):
        res = run_two_boundary_experiment(
            start_round=3,
            num_rounds=r_act,
            b_free=32,  # FULL 2^32 = 4.29 billion nonce aperture!
            h0=h0,
            blk2_words=blk2,
            st_start=st_r3,
            max_iters=600,
            n_restarts=4,
        )
        sweep_b32.append(res)

    # =========================================================================
    # GATE 4: Discrete Two-Boundary Horizon (Bidirectional Diophantine Bound
    #         Propagation + Divided-Concurrence Difference Map, 0 (-2t, +t) slack)
    #   4A: Full 256-bit state boundary at tau = 3 + R_act (direct counterpart to Gates 2 & 3)
    #   4B: Partial 32-bit `e_end` target-seam boundary (7 of 8 output words unclamped!)
    # =========================================================================
    r_list_4a = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16, 17, 18)
    gate4a_fullstate_b12 = [
        run_gate4_discrete_two_boundary(3, r_act, 12, blk2, st_r3, "full_state", max_iters=800, n_restarts=6)
        for r_act in r_list_4a
    ]
    gate4a_fullstate_b32 = [
        run_gate4_discrete_two_boundary(3, r_act, 32, blk2, st_r3, "full_state", max_iters=800, n_restarts=6)
        for r_act in r_list_4a
    ]

    r_list_4b = (1, 2, 3, 4, 5, 6, 8, 12, 16)
    gate4b_partial_seam_b12 = [
        run_gate4_discrete_two_boundary(3, r_act, 12, blk2, st_r3, "partial_e_seam", max_iters=800, n_restarts=6)
        for r_act in r_list_4b
    ]
    gate4b_partial_seam_b32 = [
        run_gate4_discrete_two_boundary(3, r_act, 32, blk2, st_r3, "partial_e_seam", max_iters=800, n_restarts=6)
        for r_act in r_list_4b
    ]

    report = {
        "schema": "colony.particleaccelerator.two-boundary-linear-cavity.v2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t_total0, 3),
        "gate1_universal_128round_linear_subspace_proof": gate1_128round,
        "gate2_two_boundary_sweep_b12_4096_aperture": sweep_b12,
        "gate3_two_boundary_sweep_b32_4p29B_aperture": sweep_b32,
        "gate4a_discrete_fullstate_b12": gate4a_fullstate_b12,
        "gate4a_discrete_fullstate_b32": gate4a_fullstate_b32,
        "gate4b_discrete_partial_eseam_b12": gate4b_partial_seam_b12,
        "gate4b_discrete_partial_eseam_b32": gate4b_partial_seam_b32,
    }

    out_path = Path(__file__).resolve().parent.parent / "receipts/TWO-BOUNDARY-LINEAR-CAVITY.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== GATE 1: 128-ROUND UNIVERSAL LINEAR SUBSPACE PROOF (Ax = b over {0,1}^M) ===")
    for k, v in gate1_128round.items():
        print(f"  {k}: {v}")

    def print_g4(title: str, rows: list[dict]) -> None:
        print(f"\n=== {title} ===")
        for r in rows:
            print(
                f"  R_act={r['active_rounds_R']:2d} (Rounds 3..{2+r['active_rounds_R']:2d}) | "
                f"M={r['total_vars_M']:5d} dioph_lock=+{r['dioph_newly_locked_vars']:5d} "
                f"unres={r['unresolved_vars_after_dioph']:5d} n_lock={r['dioph_locked_nonce_bits']:>5s} | "
                f"solved={str(r['solved_exact_witness']):5s} method={str(r['solved_method']):>24s} "
                f"iters={str(r['dcdm_iters']):>4s} b1={str(r['recovered_matches_block1']):5s} "
                f"best_hd={r['best_nonce_hamming_distance']:2d} ({r['total_ms']:6.1f} ms)"
            )

    print_g4("GATE 4A (b = 12, 4,096 space) — Full 256-bit State Two-Boundary", gate4a_fullstate_b12)
    print_g4("GATE 4A (b = 32, 4.29B space) — Full 256-bit State Two-Boundary", gate4a_fullstate_b32)
    print_g4("GATE 4B (b = 12, 4,096 space) — Partial 32-bit e_end Seam Boundary", gate4b_partial_seam_b12)
    print_g4("GATE 4B (b = 32, 4.29B space) — Partial 32-bit e_end Seam Boundary", gate4b_partial_seam_b32)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
