#!/usr/bin/env python3
"""Run pa_unified_cavity.cu (14 Pass H particles per 776-bit SHA-256d reversible cavity)
on a temporary Colab GPU (L4 -> T4 -> A100 fallback), measuring full-VRAM saturation,
0 Pass H decode errors, 0 state uncompute errors, 0 IEEE-754 coordinate restore errors,
Bitcoin Block 1 CPU-verified recovery, and NVML power telemetry, then release VM cleanly.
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
OUT_JSON = PA_DIR / "receipts/UNIFIED-CAVITY-14P-COLAB-CUDA.json"

REMOTE_PY = r'''
import hashlib, json, subprocess, threading, time
from pathlib import Path

smi = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,power.limit", "--format=csv,noheader"],
    text=True,
).strip()
print("GPU:", smi, flush=True)
cc = smi.split(",")[2].strip().replace(".", "")
arch_flag = f"-arch=sm_{cc}"

print(f"Compiling /content/pa_unified_cavity.cu with {arch_flag}...", flush=True)
subprocess.run(
    ["nvcc", "-std=c++17", "-O3", arch_flag, "/content/pa_unified_cavity.cu", "-o", "/content/pa_unified_cavity_cuda"],
    check=True,
)
print("Compiled cleanly!", flush=True)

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
            stop_ev.wait(0.025)
    th = threading.Thread(target=poller, daemon=True)
    th.start()
    raw = subprocess.check_output(cmd, text=True)
    stop_ev.set()
    th.join(timeout=1.0)
    res = json.loads(raw)
    avg_w = sum(samples) / len(samples) if samples else 0.0
    res["nvml_samples"] = len(samples)
    res["nvml_avg_watts"] = round(avg_w, 2)
    res["nvml_total_gpu_joules"] = round(avg_w * (res["total_gpu_ms"] / 1000.0), 4)
    res["nvml_forward_joules"] = round(avg_w * (res["dispatch2_forward_cut_tau128_ms"] / 1000.0), 4)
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

# Idle power baseline
idle_s = []
for _ in range(10):
    w = subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True).strip()
    idle_s.append(float(w.splitlines()[0]))
    time.sleep(0.05)
idle_w = round(sum(idle_s) / len(idle_s), 2)
print(f"Idle watts: {idle_w} W", flush=True)

print("=== GATE 1: 4,194,304-CAVITY (58.72M PASS H PARTICLES) WARMUP & BLOCK 1 CHECK ===", flush=True)
g1 = sample_power_run([BIN, "--base-nonce", "2571000000", "--cavities", "4194304", "--versions", "1", "--target-zeros", "32"])
g1["cpu_mismatches"] = verify_hits_cpu(g1["hits"])
assert g1["pass_h_decode_errors"] == 0, g1
assert g1["state_uncompute_errors"] == 0, g1
assert g1["coord_ieee754_restore_errors"] == 0, g1
assert g1["cpu_mismatches"] == 0 and any(h["nonce"] == 2573394689 for h in g1["hits"]), g1
print(f"GATE 1 PASS: {g1['cavities']:,} cavities ({g1['total_particles']:,} particles) | 0/0/0 errors | Block 1 verified", flush=True)

print("=== GATE 2: FULL-VRAM SATURATION (88% OF PHYSICAL VRAM, 14 PASS H PARTICLES/CAVITY) ===", flush=True)
g2 = sample_power_run([BIN, "--base-nonce", "2570000000", "--vram-frac", "0.88", "--versions", "1", "--target-zeros", "32"])
g2["cpu_mismatches"] = verify_hits_cpu(g2["hits"])
assert g2["pass_h_decode_errors"] == 0, g2
assert g2["state_uncompute_errors"] == 0, g2
assert g2["coord_ieee754_restore_errors"] == 0, g2
assert g2["cpu_mismatches"] == 0 and any(h["nonce"] == 2573394689 for h in g2["hits"]), g2
print(
    f"GATE 2 PASS: {g2['cavities']:,} simultaneous cavities ({g2['total_particles']:,} Pass H particles, "
    f"{g2['particle_bag_gib']:.2f} GiB / {g2['vram_total_gib']:.2f} GiB) | "
    f"fwd={g2['dispatch2_forward_cut_tau128_ms']:.1f} ms ({g2['forward_cavity_mh_per_s']:.1f} MH/s) | "
    f"inv={g2['dispatch3_uncompute_verify_tau0_ms']:.1f} ms | 0/0/0 errors | Block 1 verified!",
    flush=True,
)

receipt = {
    "schema": "colony.particleaccelerator.unified-cavity-14p-colab-cuda.v1",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "gpu_smi": smi,
    "idle_watts": idle_w,
    "gate1_4m_cavities_58p72m_particles": g1,
    "gate2_full_vram_saturation_14p_cavities": g2,
}
Path("/content/UNIFIED-CAVITY-14P-COLAB-CUDA.json").write_text(json.dumps(receipt, indent=2) + "\n")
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
    # Prefer L4 -> T4 for fastest reliable assignment (24 GB L4 or 16 GB T4)
    for gpu in ("L4", "T4", "A100"):
        cand = f"unified-14p-{gpu.lower()}-{uuid.uuid4().hex[:8]}"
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
        colab("exec", "-s", session, "--timeout", "420", program=REMOTE_PY, timeout=450)
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        if OUT_JSON.exists():
            OUT_JSON.unlink()
        colab("download", "-s", session, "content/UNIFIED-CAVITY-14P-COLAB-CUDA.json", str(OUT_JSON), timeout=60)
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
