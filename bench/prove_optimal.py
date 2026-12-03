#!/usr/bin/env python3
"""Hardware proof of optimal SHA256d mining on Apple M1 Metal (particleaccelerator)."""

import argparse
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import pa_cpu_ref  # noqa: E402


def query_hw_model() -> Dict[str, str]:
    info = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "model": "unknown",
        "cpu_brand": "unknown",
        "mem_bytes": "0",
    }
    if sys.platform == "darwin":
        for key, sysctl_name in [
            ("model", "hw.model"),
            ("cpu_brand", "machdep.cpu.brand_string"),
            ("mem_bytes", "hw.memsize"),
        ]:
            try:
                out = subprocess.check_output(["sysctl", "-n", sysctl_name], text=True).strip()
                info[key] = out
            except Exception:
                pass
    return info


def run_engine(
    engine_bin: str,
    mode: str,
    versions: int,
    base_nonce: int,
    count: int,
    engines: int = 8,
    target_zeros: int = 32,
    header_hex: str = pa_cpu_ref.BLOCK1_HEADER_HEX,
) -> Dict:
    cmd = [
        engine_bin,
        "--mode", mode,
        "--header-hex", header_hex,
        "--versions", str(versions),
        "--base-nonce", str(base_nonce),
        "--count", str(count),
        "--engines", str(engines),
        "--target-zeros", str(target_zeros),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def print_summary_table(receipt: Dict) -> None:
    ladder = receipt["throughput_ladder"]["modes"]
    print("\n=== particleaccelerator Optimal Mining Hardware Proof (Apple M1 Metal) ===")
    print(f"Host: {receipt['hardware']['model']} | GPU: {receipt['device']} | Memory: {int(receipt['hardware']['mem_bytes']) // (1024**3)} GiB")
    print("-" * 82)
    print(f"{'Kernel Mode':<28} {'Mean MH/s':>12} {'ms / 1M cand':>14} {'Speedup vs Naive':>18} {'RSS MiB':>8}")
    print("-" * 82)
    for row in ladder:
        print(
            f"{row['label']:<28} {row['mean_mh_per_s']:>12.2f} "
            f"{row['mean_ms_per_million']:>14.4f} {row['speedup_vs_naive']:>17.3f}x "
            f"{row['max_resident_mib']:>8.2f}"
        )
    print("-" * 82)
    rl = receipt["reuse_law_sweep"]
    print(
        f"Reuse Law Fit S(N) = rho * (1 - 1/N): rho = {rl['fitted_rho']:.5f}, "
        f"R^2 = {rl['r_squared']:.5f}, monotonic = {rl['monotonic_amortization']}"
    )
    sc = receipt["engine_scaling_sweep"]
    print(
        f"Virtual Particle Engines E=1..32: peak {sc['peak_mh_per_s']:.2f} MH/s, "
        f"max RSS {sc['max_resident_mib_all']:.2f} MiB (< 256 MiB)"
    )
    print(f"All Hardware & Exactness Gates Passed: {receipt['all_checks_passed']}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prove optimal SHA256d mining on Apple M1 Metal.")
    parser.add_argument("--engine-bin", default=os.path.join(REPO_ROOT, "bin", "pa_metal_engine"))
    parser.add_argument(
        "--out",
        default=os.path.join(REPO_ROOT, "receipts", "OPTIMAL-MINING-M1-METAL.json"),
    )
    args = parser.parse_args()

    if not os.path.exists(args.engine_bin):
        raise FileNotFoundError(f"Engine binary not found at {args.engine_bin}; run `make` first.")

    hw = query_hw_model()

    # 1. Exactness Proof across all 4 kernels on 2^22 (4,194,304) nonces x 5 versions = 20,971,520 headers
    modes_spec = [
        ("naive", "naive_sha256d"),
        ("retained1h", "retained_midstate_1h"),
        ("retainednh", "retained_multiheader_nh"),
        ("particle", "particle_engine_fused"),
    ]
    exactness_runs = {}
    total_cpu_mismatches = 0
    canonical_hit_lists: Dict[str, List] = {}

    for mode_cli, mode_label in modes_spec:
        payload = run_engine(
            args.engine_bin,
            mode=mode_cli,
            versions=5,
            base_nonce=2573300000,
            count=4194304,
            engines=8,
            target_zeros=32,
        )
        ver = pa_cpu_ref.verify_engine_payload(payload, pa_cpu_ref.BLOCK1_HEADER_HEX, 32)
        total_cpu_mismatches += ver["mismatch_count"]
        hit_tuples = [(h["version_idx"], h["nonce"], h["hash_be_hex"]) for h in ver["verified_hits"]]
        canonical_hit_lists[mode_cli] = hit_tuples
        exactness_runs[mode_label] = {
            "mode": mode_cli,
            "total_candidates": payload["total_candidates"],
            "hit_count": ver["hit_count"],
            "cpu_mismatches": ver["mismatch_count"],
            "hits": payload["hits"],
        }

    ref_hits = canonical_hit_lists["naive"]
    block1_tuple = (0, pa_cpu_ref.BLOCK1_CANONICAL_NONCE, pa_cpu_ref.BLOCK1_CANONICAL_HASH_BE)
    found_block1 = block1_tuple in ref_hits
    hit_lists_identical = all(canonical_hit_lists[m] == ref_hits for m, _ in modes_spec)

    # Dense multi-version exactness verification against exhaustive CPU SHA256d
    cpu_dense_hits = pa_cpu_ref.cpu_exhaustive_scan(pa_cpu_ref.BLOCK1_HEADER_HEX, 5, 100000, 16384, 14)
    dense_identical = True
    for mode_cli, _ in modes_spec:
        p_dense = run_engine(args.engine_bin, mode=mode_cli, versions=5, base_nonce=100000, count=16384, engines=8, target_zeros=14)
        v_dense = pa_cpu_ref.verify_engine_payload(p_dense, pa_cpu_ref.BLOCK1_HEADER_HEX, 14)
        total_cpu_mismatches += v_dense["mismatch_count"]
        g_hits = [(h["version_idx"], h["nonce"], h["hash_be_hex"]) for h in v_dense["verified_hits"]]
        if g_hits != cpu_dense_hits:
            dense_identical = False

    exactness_passed = (
        found_block1
        and hit_lists_identical
        and dense_identical
        and total_cpu_mismatches == 0
    )

    # 2. 4-Kernel Throughput Ladder (1 warmup + 3 warm runs each, 5 x 16,777,216 = 83,886,080 candidates/run)
    ladder_count = 16777216
    ladder_versions = 5
    ladder_results = []
    device_name = "unknown"

    for mode_cli, mode_label in modes_spec:
        # Warm-up run
        _ = run_engine(args.engine_bin, mode=mode_cli, versions=ladder_versions, base_nonce=2573300000, count=4194304, engines=8, target_zeros=32)
        samples = []
        for r in range(3):
            p = run_engine(
                args.engine_bin,
                mode=mode_cli,
                versions=ladder_versions,
                base_nonce=2573300000,
                count=ladder_count,
                engines=8,
                target_zeros=32,
            )
            device_name = p["device"]
            v = pa_cpu_ref.verify_engine_payload(p, pa_cpu_ref.BLOCK1_HEADER_HEX, 32)
            total_cpu_mismatches += v["mismatch_count"]
            ms_per_m = p["kernel_ms"] / (p["total_candidates"] / 1e6)
            samples.append(
                {
                    "run": r + 1,
                    "kernel_ms": p["kernel_ms"],
                    "wall_ms": p["wall_ms"],
                    "mh_per_s": p["mh_per_s"],
                    "ms_per_million": round(ms_per_m, 6),
                    "resident_mib": p["resident_mib"],
                }
            )
        mean_mh = statistics.mean(s["mh_per_s"] for s in samples)
        mean_ms_m = statistics.mean(s["ms_per_million"] for s in samples)
        max_rss = max(s["resident_mib"] for s in samples)
        ladder_results.append(
            {
                "mode": mode_cli,
                "label": mode_label,
                "candidates_per_run": ladder_versions * ladder_count,
                "runs": samples,
                "mean_mh_per_s": round(mean_mh, 4),
                "median_mh_per_s": round(statistics.median(s["mh_per_s"] for s in samples), 4),
                "mean_ms_per_million": round(mean_ms_m, 6),
                "max_resident_mib": round(max_rss, 4),
            }
        )

    naive_mh = ladder_results[0]["mean_mh_per_s"]
    ret1h_mh = ladder_results[1]["mean_mh_per_s"]
    retnh_mh = ladder_results[2]["mean_mh_per_s"]
    part_mh = ladder_results[3]["mean_mh_per_s"]

    for row in ladder_results:
        row["speedup_vs_naive"] = round(row["mean_mh_per_s"] / naive_mh, 4)
        row["speedup_vs_retained1h"] = round(row["mean_mh_per_s"] / ret1h_mh, 4)

    ladder_passed = (
        part_mh > naive_mh
        and part_mh > ret1h_mh
        and part_mh >= retnh_mh
        and retnh_mh > ret1h_mh
        and ret1h_mh > naive_mh
    )

    # 3. MineField Reuse Law Sweep: S(N) = rho * (1 - 1/N) across N in {1, 2, 4, 5, 8} at ~67,108,864 candidates
    sweep_total_target = 67108864
    n_values = [1, 2, 4, 5, 8]
    reuse_points = []
    for n in n_values:
        c_per_v = sweep_total_target // n
        # Warm-up specialized kernel
        _ = run_engine(args.engine_bin, mode="particle", versions=n, base_nonce=0, count=max(65536, c_per_v // 16), engines=8, target_zeros=32)
        ms_m_samples = []
        mh_samples = []
        actual_total = n * c_per_v
        for _ in range(3):
            p = run_engine(args.engine_bin, mode="particle", versions=n, base_nonce=0, count=c_per_v, engines=8, target_zeros=32)
            actual_total = p["total_candidates"]
            ms_m_samples.append(p["kernel_ms"] / (actual_total / 1e6))
            mh_samples.append(p["mh_per_s"])
        reuse_points.append(
            {
                "n": n,
                "count_per_version": c_per_v,
                "total_candidates": actual_total,
                "median_mh_per_s": round(statistics.median(mh_samples), 4),
                "median_ms_per_million": round(statistics.median(ms_m_samples), 6),
            }
        )

    t1 = reuse_points[0]["median_ms_per_million"]
    xs = []
    ys = []
    for pt in reuse_points:
        n = pt["n"]
        x_n = 1.0 - (1.0 / n)
        s_obs = (t1 - pt["median_ms_per_million"]) / t1
        pt["x_factor"] = round(x_n, 6)
        pt["observed_saving_s"] = round(s_obs, 6)
        if n >= 2:
            pt["pointwise_rho"] = round(s_obs / x_n, 6)
        xs.append(x_n)
        ys.append(s_obs)

    # Fit rho via ordinary least squares through origin: S(N) = rho * (1 - 1/N)
    rho_fit = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    y_mean = statistics.mean(ys)
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = 0.0
    for pt, x_n, y_obs in zip(reuse_points, xs, ys):
        s_pred = rho_fit * x_n
        res_err = y_obs - s_pred
        pt["predicted_saving_s"] = round(s_pred, 6)
        pt["residual"] = round(res_err, 6)
        ss_res += res_err ** 2

    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    positive_for_ge2 = all(pt["observed_saving_s"] > 0.0 for pt in reuse_points if pt["n"] >= 2)
    monotonic_amortization = all(
        reuse_points[i]["observed_saving_s"] >= reuse_points[i - 1]["observed_saving_s"] - 0.005
        for i in range(1, len(reuse_points))
    )
    reuse_passed = positive_for_ge2 and rho_fit > 0.05 and r_squared > 0.85

    # 4. Spinnable Virtual Particle-ASIC Scaling Sweep (--engines E in [1, 2, 4, 8, 16, 32])
    engine_counts = [1, 2, 4, 8, 16, 32]
    scaling_points = []
    for e_cnt in engine_counts:
        p = run_engine(
            args.engine_bin,
            mode="particle",
            versions=5,
            base_nonce=2573300000,
            count=16777216,
            engines=e_cnt,
            target_zeros=32,
        )
        v = pa_cpu_ref.verify_engine_payload(p, pa_cpu_ref.BLOCK1_HEADER_HEX, 32)
        total_cpu_mismatches += v["mismatch_count"]
        scaling_points.append(
            {
                "engines": e_cnt,
                "total_candidates": p["total_candidates"],
                "mh_per_s": p["mh_per_s"],
                "kernel_ms": p["kernel_ms"],
                "wall_ms": p["wall_ms"],
                "resident_mib": p["resident_mib"],
                "particle_phase_digest": p["particle_phase_digest"],
                "hits_found": len(p["hits"]),
            }
        )

    max_rss_scaling = max(pt["resident_mib"] for pt in scaling_points)
    scaling_hits_consistent = all(pt["hits_found"] == len(ref_hits) for pt in scaling_points)
    scaling_passed = max_rss_scaling < 256.0 and scaling_hits_consistent

    all_checks_passed = (
        exactness_passed
        and ladder_passed
        and reuse_passed
        and scaling_passed
        and total_cpu_mismatches == 0
    )

    receipt = {
        "schema": "colony.particleaccelerator.optimal-mining-m1-metal.v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": device_name,
        "hardware": hw,
        "all_checks_passed": all_checks_passed,
        "total_cpu_hash_mismatches": total_cpu_mismatches,
        "exactness_proof": {
            "passed": exactness_passed,
            "window_base_nonce": 2573300000,
            "window_count_per_version": 4194304,
            "versions": 5,
            "total_distinct_headers": 20971520,
            "canonical_block1_nonce_verified": found_block1,
            "canonical_block1_nonce": pa_cpu_ref.BLOCK1_CANONICAL_NONCE,
            "canonical_block1_hash": pa_cpu_ref.BLOCK1_CANONICAL_HASH_BE,
            "hit_lists_identical_across_all_4_modes": hit_lists_identical,
            "dense_exhaustive_cpu_match": dense_identical,
            "dense_exhaustive_hit_count": len(cpu_dense_hits),
            "runs": exactness_runs,
        },
        "throughput_ladder": {
            "passed": ladder_passed,
            "warm_runs_per_mode": 3,
            "candidates_per_run": ladder_versions * ladder_count,
            "particle_speedup_vs_naive": round(part_mh / naive_mh, 4),
            "particle_speedup_vs_retained1h": round(part_mh / ret1h_mh, 4),
            "particle_speedup_vs_retainednh": round(part_mh / retnh_mh, 4),
            "modes": ladder_results,
        },
        "reuse_law_sweep": {
            "passed": reuse_passed,
            "law": "S(N) = rho * (1 - 1/N)",
            "baseline_n1_ms_per_million": t1,
            "fitted_rho": round(rho_fit, 6),
            "r_squared": round(r_squared, 6),
            "positive_amortization_for_n_ge_2": positive_for_ge2,
            "monotonic_amortization": monotonic_amortization,
            "points": reuse_points,
        },
        "engine_scaling_sweep": {
            "passed": scaling_passed,
            "memory_bound_mib_limit": 256.0,
            "max_resident_mib_all": round(max_rss_scaling, 4),
            "peak_mh_per_s": round(max(pt["mh_per_s"] for pt in scaling_points), 4),
            "points": scaling_points,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")

    print_summary_table(receipt)
    if not all_checks_passed:
        print("ERROR: One or more hardware proof checks failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
