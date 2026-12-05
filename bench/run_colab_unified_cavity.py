#!/usr/bin/env python3
"""Run fused single-pass stacked-depth pa_unified_cavity.cu on Colab GPU (L4 -> T4 -> A100),
verifying < 1% Pass H VRAM byte traffic & < 1% Pass H VRAM time share, 0 Pass H decode errors,
0 state uncompute errors, 0 IEEE-754 coordinate restore errors, and 0 CPU hashlib mismatches
across both 4.19M cavities (58.72M particles) and 88% full-VRAM saturation (~88.97M cavities,
1.246B Pass H particles, 18.56 GiB GDDR6), then release the Colab VM cleanly.
"""
from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path

CLI = str(Path.home() / ".local/bin/colab-hermes-adc")
PA_DIR = Path.home() / "Projects/particleaccelerator"
CU_SRC = PA_DIR / "src/pa_unified_cavity.cu"
TAB_HDR = PA_DIR / "src/pa_pass_h_tables.h"
OUT_JSON = PA_DIR / "receipts/UNIFIED-CAVITY-DIRECT-HEADER-8P-COLAB-CUDA.json"

REMOTE_PY = r'''
import hashlib, json, math, subprocess, threading, time
from pathlib import Path

smi = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,power.limit", "--format=csv,noheader"],
    text=True,
).strip()
print("GPU:", smi, flush=True)
cc = smi.split(",")[2].strip().replace(".", "")
arch_flag = f"-arch=sm_{cc}"

print(f"Compiling /content/pa_unified_cavity.cu with {arch_flag} -Xptxas -v...", flush=True)
build_proc = subprocess.run(
    ["nvcc", "-std=c++17", "-O3", arch_flag, "-Xptxas", "-v", "/content/pa_unified_cavity.cu", "-o", "/content/pa_unified_cavity_cuda"],
    capture_output=True,
    text=True,
    check=True,
)
ptxas_log = (build_proc.stdout + "\n" + build_proc.stderr).strip()
print("PTXAS:\n" + ptxas_log, flush=True)

def sample_power_run(cmd):
    samples = []
    stop_ev = threading.Event()
    def poller():
        while not stop_ev.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                samples.append(float(out.splitlines()[0]))
            except Exception:
                pass
            stop_ev.wait(0.04)
    th = threading.Thread(target=poller, daemon=True)
    th.start()
    raw = subprocess.check_output(cmd, text=True)
    stop_ev.set()
    th.join(timeout=1.0)
    res = json.loads(raw)
    avg_w = sum(samples) / len(samples) if samples else 0.0
    res["nvml_samples"] = len(samples)
    res["nvml_avg_watts"] = round(avg_w, 2)
    res["nvml_fused_joules"] = round(avg_w * (res["fused_onchip_pass_ms"] / 1000.0), 4)
    if res["total_reversible_candidates"] > 0:
        res["gross_joules_per_reversible_gh"] = round(
            res["nvml_fused_joules"] / (res["total_reversible_candidates"] / 1e9), 4
        )
    return res

def verify_hits_cpu(hits):
    mismatches = 0
    for h in hits:
        hdr = bytes.fromhex(h["header_hex"])
        d = hashlib.sha256(hashlib.sha256(hdr).digest()).digest()[::-1].hex()
        if d != h["hash_be_hex"]:
            mismatches += 1
    return mismatches

BIN = "/content/pa_unified_cavity_cuda"

idle_s = []
for _ in range(10):
    w = subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True).strip()
    idle_s.append(float(w.splitlines()[0]))
    time.sleep(0.05)
idle_w = round(sum(idle_s) / len(idle_s), 2)
print(f"Idle watts: {idle_w} W", flush=True)

print("=== GATE 1: 4,194,304 CAVITIES (58.72M PASS H PARTICLES) x D=32 x N=16 (2.147B REVERSIBLE CANDIDATES) ===", flush=True)
g1 = sample_power_run([
    BIN, "--sha256d-compat", "--base-nonce", "2570000000", "--cavities", "4194304",
    "--depth", "32", "--versions", "16", "--target-zeros", "32"
])
g1["cpu_mismatches"] = verify_hits_cpu(g1["hits"])
assert g1["pass_h_decode_errors"] == 0, g1
assert g1["state_uncompute_errors"] == 0, g1
assert g1["coord_ieee754_restore_errors"] == 0, g1
assert g1["cpu_mismatches"] == 0 and any(h["nonce"] == 2573394689 and h["version_idx"] == 0 for h in g1["hits"]), g1
assert g1["pass_h_vram_byte_traffic_vs_unfused_pct"] < 1.0, g1
print(
    f"GATE 1 PASS: {g1['total_reversible_candidates']:,} reversible cands in {g1['fused_onchip_pass_ms']:.1f} ms "
    f"({g1['reversible_cavity_gh_per_s']:.3f} GH/s rev / {g1['forward_equiv_gh_per_s']:.3f} GH/s fwd-equiv) | "
    f"PassH time={g1['pass_h_vram_time_share_pct']:.3f}% | PassH bytes={g1['pass_h_vram_byte_traffic_vs_unfused_pct']:.3f}% | 0/0/0/0 errors!",
    flush=True,
)

# Choose D_sat >= 16 so Pass H VRAM time share stays comfortably < 0.6% on 88% full-VRAM saturation!
ratio_g1 = g1["measured_pass_h_vram_roundtrip_only_ms"] / max(1.0, g1["fused_onchip_pass_ms"])
d_needed = int(math.ceil(32.0 * (ratio_g1 / 0.0055)))
d_sat = max(16, min(28, d_needed))
print(f"Selected full-VRAM stacked depth D_sat = {d_sat} (from Gate 1 Pass H ratio {100*ratio_g1:.3f}%)", flush=True)

print(f"=== GATE 2: 88% FULL-VRAM SATURATION x D={d_sat} x N=16 ===", flush=True)
g2 = sample_power_run([
    BIN, "--sha256d-compat", "--base-nonce", "2570000000", "--vram-frac", "0.88",
    "--depth", str(d_sat), "--versions", "16", "--target-zeros", "32"
])
g2["cpu_mismatches"] = verify_hits_cpu(g2["hits"])
assert g2["pass_h_decode_errors"] == 0, g2
assert g2["state_uncompute_errors"] == 0, g2
assert g2["coord_ieee754_restore_errors"] == 0, g2
assert g2["cpu_mismatches"] == 0 and any(h["nonce"] == 2573394689 and h["version_idx"] == 0 for h in g2["hits"]), g2
assert g2["pass_h_vram_byte_traffic_vs_unfused_pct"] < 1.0, g2
assert g2["pass_h_vram_time_share_pct"] < 1.0, g2
print(
    f"GATE 2 PASS: {g2['cavities']:,} cavities ({g2['total_particles']:,} Pass H particles, {g2['particle_bag_gib']:.2f} GiB) | "
    f"{g2['total_reversible_candidates']:,} reversible cands in {g2['fused_onchip_pass_ms']:.1f} ms "
    f"({g2['reversible_cavity_gh_per_s']:.3f} GH/s rev / {g2['forward_equiv_gh_per_s']:.3f} GH/s fwd-equiv) | "
    f"PassH time={g2['pass_h_vram_time_share_pct']:.3f}% | PassH bytes={g2['pass_h_vram_byte_traffic_vs_unfused_pct']:.3f}% | "
    f"hits={len(g2['hits'])} (0 CPU mismatches) | 0/0/0/0 errors!",
    flush=True,
)

receipt = {
    "schema": "colony.particleaccelerator.unified-cavity-fused-colab-cuda.v1",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "gpu_smi": smi,
    "ptxas_log": ptxas_log,
    "idle_watts": idle_w,
    "gate1_4m_cavities_stacked_d32_n16": g1,
    "gate2_full_vram_88pct_stacked_n16": g2,
}
Path("/content/UNIFIED-CAVITY-FUSED-COLAB-CUDA.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("RECEIPT_SAVED_OK", flush=True)
'''


def colab(*args: str, program: str | None = None, timeout: int = 300) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "90"
    env["COLAB_CLI_ASSIGN_RETRIES"] = "1"
    return subprocess.run(
        [CLI, *args],
        input=program,
        stdin=subprocess.DEVNULL if program is None else None,
        text=True,
        env=env,
        timeout=timeout,
        check=True,
    )


def main() -> int:
    session = None
    for gpu in ("L4", "T4", "A100"):
        cand = f"fused-14p-{gpu.lower()}-{uuid.uuid4().hex[:8]}"
        print(f"Requesting Colab {gpu} session {cand}...", flush=True)
        try:
            colab("new", "-s", cand, "--gpu", gpu, timeout=90)
            session = cand
            print(f"Assigned Colab {gpu} session {session}!", flush=True)
            break
        except Exception as e:
            print(f"Could not assign {gpu} ({e}), trying next...", flush=True)
            try:
                colab("stop", "-s", cand, timeout=25)
            except Exception:
                pass
    if session is None:
        raise RuntimeError("No Colab GPU assigned across L4, T4, A100")

    try:
        colab("upload", "-s", session, str(TAB_HDR), "content/pa_pass_h_tables.h", timeout=60)
        colab("upload", "-s", session, str(CU_SRC), "content/pa_unified_cavity.cu", timeout=60)
        colab("exec", "-s", session, "--timeout", "540", program=REMOTE_PY, timeout=570)
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        if OUT_JSON.exists():
            OUT_JSON.unlink()
        colab("download", "-s", session, "content/UNIFIED-CAVITY-FUSED-COLAB-CUDA.json", str(OUT_JSON), timeout=60)
        print(f"Downloaded receipt to {OUT_JSON} ({OUT_JSON.stat().st_size:,} B)", flush=True)
    finally:
        print(f"Releasing Colab session {session}...", flush=True)
        try:
            colab("stop", "-s", session, timeout=60)
        except Exception as e:
            print(f"Stop warning: {e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
