#!/usr/bin/env python3
"""Launch temporary Colab GPU, compile & run pa_softspace_v2.cu across all 3 gates
(Embedded-Clock Reversible Cavity Audit, 88% Full-VRAM Particle Bag Saturation, and
NVML-Metered LOP3 Shared-Header Manifold Sweep), save receipt, and release VM cleanly.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

CLI = str(Path.home() / ".local/bin/colab-hermes-adc")
CU_SRC = Path.home() / "Projects/particleaccelerator/src/pa_softspace_v2.cu"
OUT_JSON = Path.home() / "Projects/particleaccelerator/receipts/COLAB-SOFTSPACE-V2-SATURATION.json"

REMOTE_PY = r'''
import hashlib, json, subprocess, threading, time
from pathlib import Path

print("=== 1. GPU HARDWARE & NVCC CHECK ===", flush=True)
smi = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,power.limit", "--format=csv,noheader"],
    text=True
).strip()
print("GPU:", smi, flush=True)

cc = smi.split(",")[2].strip().replace(".", "")
arch_flag = f"-arch=sm_{cc}"
print(f"Compiling /content/pa_softspace_v2.cu with {arch_flag}...", flush=True)
subprocess.run(
    ["nvcc", "-std=c++17", "-O3", arch_flag, "/content/pa_softspace_v2.cu", "-o", "/content/pa_softspace_v2_cuda"],
    check=True
)
print("Compiled /content/pa_softspace_v2_cuda cleanly!", flush=True)

def sample_power_run(cmd):
    samples = []
    stop_ev = threading.Event()
    def poller():
        while not stop_ev.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    text=True
                ).strip()
                samples.append((time.monotonic(), float(out.splitlines()[0])))
            except Exception:
                pass
            stop_ev.wait(0.025)
    th = threading.Thread(target=poller, daemon=True)
    th.start()
    t0 = time.monotonic()
    raw = subprocess.check_output(cmd, text=True)
    t1 = time.monotonic()
    stop_ev.set()
    th.join(timeout=1.0)
    res = json.loads(raw)
    avg_w = sum(w for _, w in samples) / len(samples) if samples else 0.0
    res["nvml_samples"] = len(samples)
    res["nvml_avg_watts"] = round(avg_w, 2)
    res["nvml_kernel_joules"] = round(avg_w * (res.get("kernel_ms", res.get("pass_ms", 0.0)) / 1000.0), 4)
    return res

def verify_hits_cpu(hits):
    mismatches = 0
    for h in hits:
        hdr = bytes.fromhex(h["header_hex"])
        d = hashlib.sha256(hashlib.sha256(hdr).digest()).digest()[::-1].hex()
        if d != h["hash_be_hex"]:
            mismatches += 1
    return mismatches

BIN = "/content/pa_softspace_v2_cuda"

# Measure idle watts (0.5 s)
idle_samples = []
for _ in range(10):
    w_s = subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True).strip()
    idle_samples.append(float(w_s.splitlines()[0]))
    time.sleep(0.05)
idle_w = round(sum(idle_samples) / len(idle_samples), 2)
print(f"Idle board power: {idle_w} W", flush=True)

print("=== 2. GATE 1: EMBEDDED QUANTIZED-CLOCK BIJECTIVE CAVITY AUDIT (16.78M FIBERS, BLOCK 1) ===", flush=True)
g1 = sample_power_run([BIN, "--mode", "audit", "--base-nonce", "2570000000", "--count", "16777216", "--target-zeros", "32"])
g1["cpu_mismatches"] = verify_hits_cpu(g1["hits"])
assert g1["embedded_clock_restore_errors"] == 0, f"Restore errors: {g1}"
assert g1["cpu_mismatches"] == 0 and any(h["nonce"] == 2573394689 for h in g1["hits"]), f"Block 1 hit missing: {g1}"
print(f"GATE 1 PASS: {g1['total_candidates']:,} fibers | restore_errors=0 | Block 1 found | {g1['mh_per_s']:.1f} MH/s", flush=True)

print("=== 3. GATE 2: FULL-VRAM PARTICLE BAG SATURATION (88% OF PHYSICAL VRAM) ===", flush=True)
g2 = sample_power_run([BIN, "--mode", "saturate", "--vram-frac", "0.88"])
assert g2["crt_and_torus_inverse_errors"] == 0, f"VRAM bag inverse error: {g2}"
print(f"GATE 2 PASS: {g2['resident_particles']:,} particles ({g2['vram_bag_allocated_gib']:.2f} GiB / {g2['vram_total_gib']:.2f} GiB) | "
      f"bits={g2['lossless_state_bits_57p585']:.3e} | crt_transitions={g2['reversible_crt_transitions_single_pass']:.3e} | "
      f"pass={g2['pass_ms']:.2f} ms ({g2['effective_rw_bandwidth_gb_s']:.1f} GB/s, {g2['nvml_kernel_joules']*1000:.1f} mJ)", flush=True)

print("=== 4. GATE 3: GOLDEN BLOCK 1 EXACTNESS + SHARED-HEADER MANIFOLD SWEEP (N = 1, 5, 8, 16) ===", flush=True)
golden_reg = subprocess.check_output([BIN, "--mode", "reg", "--versions", "5", "--base-nonce", "2573300000", "--count", "4194304", "--npt", "8", "--target-zeros", "32"], text=True)
golden_obj = json.loads(golden_reg)
assert verify_hits_cpu(golden_obj["hits"]) == 0 and any(h["nonce"] == 2573394689 for h in golden_obj["hits"])

# Warmup
_ = subprocess.check_output([BIN, "--mode", "reg", "--versions", "16", "--base-nonce", "0", "--count", "8388608", "--npt", "8", "--target-zeros", "32"], text=True)

# Naive comparator (671,088,640 candidates)
naive_r = sample_power_run([BIN, "--mode", "naive", "--versions", "5", "--base-nonce", "0", "--count", "134217728", "--npt", "4", "--target-zeros", "32"])
naive_mh = naive_r["mh_per_s"]
naive_j_per_gh = naive_r["nvml_kernel_joules"] / (naive_r["total_candidates"] / 1e9)
print(f"naive (N=5): {naive_r['gh_per_s']:.3f} GH/s ({naive_mh:.1f} MH/s) | {naive_r['nvml_avg_watts']} W | {naive_j_per_gh:.3f} J/GH", flush=True)

sweep = []
target_cands = 1_342_177_280  # ~1.34 billion SHA-256d candidates per point
for nv in (1, 5, 8, 16):
    cnt = target_cands // nv
    r = sample_power_run([BIN, "--mode", "reg", "--versions", str(nv), "--base-nonce", "0", "--count", str(cnt), "--npt", "8", "--target-zeros", "32"])
    r["speedup_vs_naive"] = round(r["mh_per_s"] / naive_mh, 4)
    r["gross_joules_per_gh"] = round(r["nvml_kernel_joules"] / (r["total_candidates"] / 1e9), 4)
    net_w = max(1.0, r["nvml_avg_watts"] - idle_w)
    r["net_joules_per_gh"] = round((net_w * (r["kernel_ms"] / 1000.0)) / (r["total_candidates"] / 1e9), 4)
    sweep.append(r)
    print(f"reg (N={nv:2d}): {r['gh_per_s']:.3f} GH/s ({r['mh_per_s']:.1f} MH/s, {r['speedup_vs_naive']:.2f}x naive) | "
          f"{r['nvml_avg_watts']} W | gross {r['gross_joules_per_gh']:.3f} J/GH", flush=True)

receipt = {
    "schema": "colony.particleaccelerator.colab-softspace-v2-saturation.v1",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "gpu_smi": smi,
    "idle_watts": idle_w,
    "gate1_embedded_clock_reversible_audit": g1,
    "gate2_full_vram_particle_bag_saturation": g2,
    "gate3_golden_block1_verified": True,
    "gate3_naive_baseline": naive_r,
    "gate3_shared_header_manifold_sweep": sweep,
    "resonator_quotient_spine_projection": {
        "clean_reversible_sha256d_toffoli_gates": 131832,
        "clean_reversible_sha256d_logical_wires": 833,
        "garbage_bits_interior": 0,
        "prototype_1p5_sapphire_1L_gate_tops_per_w": 1.17e7,
        "projected_sapphire_1L_reversible_sha256d_gh_per_j": round((1.17e19) / 131832.0 / 1e9, 2)
    }
}
Path("/content/COLAB-SOFTSPACE-V2-SATURATION.json").write_text(json.dumps(receipt, indent=2) + "\n")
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
    chosen_gpu = None
    for gpu in ("A100", "L4", "T4"):
        cand = f"softspace-v2-{gpu.lower()}-{uuid.uuid4().hex[:8]}"
        print(f"Requesting Colab {gpu} session {cand}...", flush=True)
        try:
            colab("new", "-s", cand, "--gpu", gpu, timeout=120)
            session = cand
            chosen_gpu = gpu
            print(f"Assigned Colab {gpu} session {session}!", flush=True)
            break
        except Exception as e:
            print(f"Could not assign {gpu} ({e}), trying next...", flush=True)
            try:
                colab("stop", "-s", cand, timeout=30)
            except Exception:
                pass

    if session is None:
        raise RuntimeError("No Colab GPU could be assigned across A100, L4, T4")

    try:
        colab("upload", "-s", session, str(CU_SRC), "content/pa_softspace_v2.cu", timeout=60)
        colab("exec", "-s", session, "--timeout", "420", program=REMOTE_PY, timeout=450)
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        if OUT_JSON.exists():
            OUT_JSON.unlink()
        colab("download", "-s", session, "content/COLAB-SOFTSPACE-V2-SATURATION.json", str(OUT_JSON), timeout=60)
        print(f"Downloaded receipt to {OUT_JSON} ({OUT_JSON.stat().st_size:,} B)", flush=True)
    finally:
        print(f"Stopping Colab session {session}...", flush=True)
        try:
            colab("stop", "-s", session, timeout=60)
        except Exception as e:
            print(f"Stop warning: {e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
