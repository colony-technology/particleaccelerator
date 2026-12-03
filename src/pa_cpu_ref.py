#!/usr/bin/env python3
"""Independent pure-Python SHA256d verifier for particleaccelerator."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from typing import Dict, List, Tuple

BLOCK1_HEADER_HEX = (
    "01000000"
    "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000"
    "982051fd1e4ba744bbbe680e1fee14677ba1a3c3540bf7b1cdb606e857233e0e"
    "61bc6649"
    "ffff001d"
    "01e36299"
)
BLOCK1_CANONICAL_NONCE = 2573394689
BLOCK1_CANONICAL_HASH_BE = "00000000839a8e6886ab5951d76f411475428afc90947ee320161bbf18eb6048"


def sha256d_header_bytes(header_bytes: bytes) -> Tuple[str, int, int]:
    """Return (hash_be_hex, hash_int_256, leading_zero_bits) for an 80-byte Bitcoin header."""
    if len(header_bytes) != 80:
        raise ValueError(f"Expected 80-byte header, got {len(header_bytes)}")
    d1 = hashlib.sha256(header_bytes).digest()
    d2 = hashlib.sha256(d1).digest()
    be = d2[::-1]
    hash_int = int.from_bytes(be, "big")
    leading_zeros = 256 if hash_int == 0 else (256 - hash_int.bit_length())
    return be.hex(), hash_int, leading_zeros


def build_candidate_header(base_header_hex: str, version_idx: int, nonce: int) -> Tuple[bytes, int]:
    hdr = bytearray.fromhex(base_header_hex)
    if len(hdr) != 80:
        raise ValueError("base_header_hex must decode to 80 bytes")
    v0 = struct.unpack("<I", hdr[0:4])[0]
    vk = (v0 + (version_idx << 13)) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 0, vk)
    struct.pack_into("<I", hdr, 76, nonce & 0xFFFFFFFF)
    return bytes(hdr), vk


def verify_engine_payload(payload: Dict, base_header_hex: str, target_zeros: int) -> Dict:
    """Verify every hit reported by pa_metal_engine or pa_cuda_engine."""
    mismatches = []
    verified_hits = []
    seen = set()
    for hit in payload.get("hits", []):
        v_idx = int(hit["version_idx"])
        nonce = int(hit["nonce"])
        key = (v_idx, nonce)
        if key in seen:
            mismatches.append({"reason": "duplicate_hit", "hit": hit})
            continue
        seen.add(key)

        expected_hdr, vk = build_candidate_header(base_header_hex, v_idx, nonce)
        expected_hdr_hex = expected_hdr.hex()
        expected_vhex = f"{vk:08x}"
        hash_be_hex, hash_int, lz = sha256d_header_bytes(expected_hdr)

        if hit["header_hex"] != expected_hdr_hex:
            mismatches.append({"reason": "header_hex_mismatch", "hit": hit, "expected": expected_hdr_hex})
        elif hit["version_hex"] != expected_vhex:
            mismatches.append({"reason": "version_hex_mismatch", "hit": hit, "expected": expected_vhex})
        elif hit["hash_be_hex"] != hash_be_hex:
            mismatches.append({"reason": "hash_mismatch", "hit": hit, "expected": hash_be_hex})
        elif lz < target_zeros:
            mismatches.append({"reason": "insufficient_leading_zeros", "hit": hit, "leading_zeros": lz})
        else:
            verified_hits.append(
                {
                    "version_idx": v_idx,
                    "version_hex": expected_vhex,
                    "nonce": nonce,
                    "hash_be_hex": hash_be_hex,
                    "hash_int": hash_int,
                    "leading_zero_bits": lz,
                }
            )

    verified_hits.sort(key=lambda x: (x["version_idx"], x["nonce"]))
    return {
        "mode": payload.get("mode"),
        "hit_count": len(verified_hits),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "verified_hits": verified_hits,
    }


def cpu_exhaustive_scan(base_header_hex: str, versions: int, base_nonce: int, count: int, target_zeros: int) -> List[Tuple[int, int, str]]:
    hdr_base = bytearray.fromhex(base_header_hex)
    v0 = struct.unpack("<I", hdr_base[0:4])[0]
    threshold_int = 0 if target_zeros >= 256 else ((1 << (256 - target_zeros)) - 1)
    hits: List[Tuple[int, int, str]] = []
    for v_idx in range(versions):
        hdr = bytearray(hdr_base)
        struct.pack_into("<I", hdr, 0, (v0 + (v_idx << 13)) & 0xFFFFFFFF)
        prefix64 = bytes(hdr[:64])
        mid = hashlib.sha256()
        mid.update(prefix64)
        tail12 = bytes(hdr[64:76])
        for i in range(count):
            nonce = (base_nonce + i) & 0xFFFFFFFF
            m = mid.copy()
            m.update(tail12 + struct.pack("<I", nonce))
            d2 = hashlib.sha256(m.digest()).digest()
            be = d2[::-1]
            if int.from_bytes(be, "big") <= threshold_int:
                hits.append((v_idx, nonce, be.hex()))
    hits.sort(key=lambda x: (x[0], x[1]))
    return hits


def run_self_test(engine_bin: str) -> Dict:
    # 1. Pure CPU check of Bitcoin Block 1 canonical nonce 2573394689
    hdr1, _ = build_candidate_header(BLOCK1_HEADER_HEX, 0, BLOCK1_CANONICAL_NONCE)
    h1_hex, _, lz1 = sha256d_header_bytes(hdr1)
    if h1_hex != BLOCK1_CANONICAL_HASH_BE or lz1 < 32:
        raise AssertionError(f"Canonical Block 1 check failed: {h1_hex} (lz={lz1})")

    # 2. All 4 GPU kernels on Block 1 window [2573300000, +4194304) across 5 versions at target_zeros=32
    modes = ["naive", "retained1h", "retainednh", "particle"]
    mode_hits = {}
    for m in modes:
        cmd = [
            engine_bin,
            "--mode", m,
            "--header-hex", BLOCK1_HEADER_HEX,
            "--versions", "5",
            "--base-nonce", "2573300000",
            "--count", "4194304",
            "--engines", "8",
            "--target-zeros", "32",
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        payload = json.loads(res.stdout)
        v = verify_engine_payload(payload, BLOCK1_HEADER_HEX, 32)
        if v["mismatch_count"] != 0:
            raise AssertionError(f"CPU mismatch in mode {m}: {v['mismatches']}")
        mode_hits[m] = [(x["version_idx"], x["nonce"], x["hash_be_hex"]) for x in v["verified_hits"]]

    ref_list = mode_hits["naive"]
    if (0, BLOCK1_CANONICAL_NONCE, BLOCK1_CANONICAL_HASH_BE) not in ref_list:
        raise AssertionError(f"Block 1 canonical nonce missing from hits: {ref_list}")
    for m in modes[1:]:
        if mode_hits[m] != ref_list:
            raise AssertionError(f"Hit-list mismatch: naive={ref_list} vs {m}={mode_hits[m]}")

    # 3. Exhaustive false-positive AND false-negative check against pure CPU scan (5 x 16384 = 81,920 candidates at 14 zero bits)
    cpu_hits = cpu_exhaustive_scan(BLOCK1_HEADER_HEX, 5, 100000, 16384, 14)
    for m in modes:
        cmd = [
            engine_bin,
            "--mode", m,
            "--header-hex", BLOCK1_HEADER_HEX,
            "--versions", "5",
            "--base-nonce", "100000",
            "--count", "16384",
            "--engines", "7",
            "--target-zeros", "14",
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        payload = json.loads(res.stdout)
        v = verify_engine_payload(payload, BLOCK1_HEADER_HEX, 14)
        if v["mismatch_count"] != 0:
            raise AssertionError(f"Dense check CPU mismatch in mode {m}: {v['mismatches']}")
        gpu_hits = [(x["version_idx"], x["nonce"], x["hash_be_hex"]) for x in v["verified_hits"]]
        if gpu_hits != cpu_hits:
            raise AssertionError(
                f"Dense check false-pos/false-neg in {m}: gpu={len(gpu_hits)} vs cpu={len(cpu_hits)}"
            )

    return {
        "status": "PASS",
        "canonical_block1_nonce": BLOCK1_CANONICAL_NONCE,
        "canonical_block1_hash": BLOCK1_CANONICAL_HASH_BE,
        "window_hits_verified": len(ref_list),
        "dense_exhaustive_hits_verified": len(cpu_hits),
        "modes_identical": True,
        "false_positives": 0,
        "false_negatives": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pure-Python SHA256d reference verifier for particleaccelerator.")
    parser.add_argument("--self-test", action="store_true", help="Run full 4-kernel + exhaustive CPU verification")
    parser.add_argument("--engine-bin", default=None, help="Path to pa_metal_engine or pa_cuda_engine")
    parser.add_argument("--json-in", default=None, help="Verify JSON output file or '-' for stdin")
    parser.add_argument("--header-hex", default=BLOCK1_HEADER_HEX)
    parser.add_argument("--target-zeros", type=int, default=32)
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    engine_bin = args.engine_bin or os.path.join(repo_root, "bin", "pa_metal_engine")

    if args.self_test:
        summary = run_self_test(engine_bin)
        print(json.dumps(summary, indent=2))
        return 0

    if args.json_in:
        raw = sys.stdin.read() if args.json_in == "-" else open(args.json_in, "r", encoding="utf-8").read()
        payload = json.loads(raw)
        result = verify_engine_payload(payload, args.header_hex, args.target_zeros)
        print(json.dumps(result, indent=2))
        return 0 if result["mismatch_count"] == 0 else 1

    hdr1, _ = build_candidate_header(BLOCK1_HEADER_HEX, 0, BLOCK1_CANONICAL_NONCE)
    h1_hex, _, lz1 = sha256d_header_bytes(hdr1)
    print(json.dumps({"nonce": BLOCK1_CANONICAL_NONCE, "hash_be_hex": h1_hex, "leading_zero_bits": lz1}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
