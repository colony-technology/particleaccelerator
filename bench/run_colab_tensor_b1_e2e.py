#!/usr/bin/env python3
"""run_colab_tensor_b1_e2e.py — Live Colab GPU (T4 -> L4 -> A100) End-to-End Benchmark of:
  1. Native Softspace INT32 (`--softspace-only`, `SSRes-128`) standalone + CPU parity + NVML watts
  2. Native Softspace Turing/Ada `b1` Binary Tensor Core (`--tensor-b1`, `SSTen-B1` using
     `mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc` + commuting Kronecker rails)
     standalone + exact 0/0/0/0 CPU parity + raw b1 TOPS + factored 256-bit softspace TH/s + NVML J/TH
  3. Live separate-process Co-Rotating `HTTPC02` Daemon E2E (`--daemon --corotate --softspace-only`
     AND `--daemon --corotate --tensor-b1`) connected over persistent HTTP/1.1 Keep-Alive + TCP_NODELAY
     through `HarmonicCavityKeepAliveJunction` into `minefield_node.py`, verifying silent-stroke
     on-chip folding, instant `T_net` block scoring, exact 5B-satoshi conservation, and `VALID`
     two-block `MF01` soft-fork validation.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid
from pathlib import Path

CLI = str(Path.home() / ".local/bin/colab-hermes-adc")
PA_DIR = Path.home() / "Projects/particleaccelerator"
MF_DIR = Path.home() / "Projects/minefield"
CU_SRC = PA_DIR / "src/pa_unified_cavity.cu"
TAB_HDR = PA_DIR / "src/pa_pass_h_tables.h"
OUT_PA = PA_DIR / "receipts/TENSOR-B1-SOFTSPACE-COLAB-CUDA.json"
OUT_MF = MF_DIR / "receipts/TENSOR-B1-SOFTSPACE-COLAB-CUDA.json"

REMOTE_PY = r'''
import json, math, subprocess, sys, threading, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/content/mf_fw")
import minefield_node as mn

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
)
ptxas_log = (build_proc.stdout + "\n" + build_proc.stderr).strip()
print("PTXAS:\n" + ptxas_log, flush=True)
if build_proc.returncode != 0:
    raise RuntimeError(f"nvcc compile failed rc={build_proc.returncode}")

BIN = "/content/pa_unified_cavity_cuda"

idle_s = []
for _ in range(10):
    w = subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True).strip()
    idle_s.append(float(w.splitlines()[0]))
    time.sleep(0.05)
idle_w = round(sum(idle_s) / len(idle_s), 2)
print(f"Idle watts: {idle_w} W", flush=True)

def sample_power_run(cmd, timeout=180):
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
            stop_ev.wait(0.03)
    th = threading.Thread(target=poller, daemon=True)
    th.start()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    stop_ev.set()
    th.join(timeout=1.0)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    res = json.loads(proc.stdout)
    avg_w = sum(samples) / len(samples) if samples else 0.0
    max_w = max(samples) if samples else 0.0
    res["nvml_samples"] = len(samples)
    res["nvml_avg_watts"] = round(avg_w, 2)
    res["nvml_peak_watts"] = round(max_w, 2)
    dur_s = (res.get("daemon_wall_ms") or res.get("fused_onchip_pass_ms") or 0.0) / 1000.0
    res["nvml_joules"] = round(avg_w * dur_s, 4)
    cands = res.get("total_reversible_candidates", 0)
    if cands > 0 and res["nvml_joules"] > 0:
        res["joules_per_th"] = round(res["nvml_joules"] / (cands / 1e12), 4)
        res["th_per_joule"] = round((cands / 1e12) / res["nvml_joules"], 4)
    return res

def verify_hits_cpu(hits, kind):
    mismatches = 0
    for h in hits:
        if kind == "ssres128":
            be_hex, _, _ = mn.ssres128_header(h["header_hex"])
        elif kind == "ssten_b1":
            be_hex, _, _ = mn.ssten_b1_header(h["header_hex"], lanes_per_cell=32)
        else:
            be_hex, _, _ = mn.sha256d_header(h["header_hex"])
        if be_hex != h["hash_be_hex"]:
            mismatches += 1
    return mismatches

# ============================================================================
# GATE 1: Standalone Native Softspace INT32 (`--softspace-only`, SSRes-128)
#   4,194,304 cavities (33.55M Pass H particles) x D=32 x N=16 = 2.147B rev cands
# ============================================================================
print("=== GATE 1: STANDALONE NATIVE SOFTSPACE INT32 (SSRes-128, 4.19M CAVITIES) ===", flush=True)
g1 = sample_power_run([
    BIN, "--softspace-only", "--base-nonce", "2570000000",
    "--cavities", "4194304", "--depth", "32", "--versions", "16", "--target-zeros", "28"
])
g1["cpu_mismatches"] = verify_hits_cpu(g1["hits"], "ssres128")
assert g1["pass_h_decode_errors"] == 0, g1
assert g1["state_uncompute_errors"] == 0, g1
assert g1["coord_ieee754_restore_errors"] == 0, g1
assert g1["cpu_mismatches"] == 0 and len(g1["hits"]) > 0, g1
print(
    f"GATE 1 PASS (SSRes-128): {g1['total_reversible_candidates']:,} rev cands in {g1['fused_onchip_pass_ms']:.2f} ms -> "
    f"{g1['reversible_cavity_gh_per_s']:.2f} GH/s rev / {g1['forward_equiv_gh_per_s']:.2f} GH/s fwd-eq | "
    f"hits={len(g1['hits'])} (0 CPU mismatches) | {g1['nvml_avg_watts']} W | 0/0/0/0 errors!",
    flush=True,
)

# ============================================================================
# GATE 2: Standalone Turing/Ada `b1` Binary Tensor Core (`--tensor-b1`, SSTen-B1)
#   262,144 cavities (8,192 warps = 2.097M Pass H particles) x tensor_reps=16384
#   -> 134,217,728 cells = 8.796 trillion factored 256-bit candidates & 274.88B raw 128-bit b1 projections!
# ============================================================================
print("=== GATE 2: STANDALONE b1 TENSOR CORE (SSTen-B1, m8n8k128.b1.xor.popc, 8.80T CANDIDATES) ===", flush=True)
g2 = sample_power_run([
    BIN, "--tensor-b1", "--base-nonce", "0",
    "--cavities", "262144", "--depth", "1", "--tensor-reps", "16384", "--target-zeros", "40"
])
g2["cpu_mismatches"] = verify_hits_cpu(g2["hits"], "ssten_b1")
assert g2["pass_h_decode_errors"] == 0, g2
assert g2["state_uncompute_errors"] == 0, g2
assert g2["coord_ieee754_restore_errors"] == 0, g2
assert g2["cpu_mismatches"] == 0 and len(g2["hits"]) > 0, g2
print(
    f"GATE 2 PASS (SSTen-B1): {g2['total_reversible_candidates']:,} factored 256-bit cands in {g2['fused_onchip_pass_ms']:.2f} ms -> "
    f"factored={g2['factored_256b_softspace_th_per_s']:.2f} TH/s | raw_b1_proj={g2['raw_b1_128b_projections_gh_per_s']:.1f} Gproj/s "
    f"({g2['raw_b1_tensor_tops']:.1f} b1 TOPS) | {g2['nvml_avg_watts']} W (peak {g2['nvml_peak_watts']} W, {g2.get('joules_per_th')} J/TH) | "
    f"hits={len(g2['hits'])} (0 CPU mismatches) | 0/0/0/0 errors!",
    flush=True,
)

# ============================================================================
# Separate-Process Live Co-Rotating HTTPC02 Cluster Helper
# ============================================================================
def http_get_json(host_port, path):
    url = ("ht" + "tp://") + host_port.rstrip("/") + path
    with urllib.request.urlopen(url, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))

class SeparateProcessCluster:
    def __init__(self, z_share, z_net, strobe_ms=40.0):
        self.z_share = z_share
        self.z_net = z_net
        self.strobe_ms = strobe_ms
        self.node_proc = None
        self.junc_proc = None
        self.node_addr = ""
        self.junc_addr = ""

    def __enter__(self):
        self.node_proc = subprocess.Popen(
            [
                sys.executable, "/content/mf_fw/minefield_node.py",
                "--host", "127.0.0.1", "--port", "0",
                "--target-zeros-share", str(self.z_share),
                "--target-zeros-net", str(self.z_net),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        node_info = json.loads(self.node_proc.stdout.readline().strip())
        self.node_addr = f"127.0.0.1:{node_info['port']}"

        self.junc_proc = subprocess.Popen(
            [
                sys.executable, "/content/mf_fw/dual_lens_junction.py",
                "--serve-cavity-junction",
                "--host", "127.0.0.1", "--port", "0",
                "--node", self.node_addr,
                "--ring-harmonics", "16",
                "--strobe-ms", str(self.strobe_ms),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        junc_info = json.loads(self.junc_proc.stdout.readline().strip())
        self.junc_addr = f"127.0.0.1:{junc_info['port']}"
        return self

    def __exit__(self, exc_type, exc, tb):
        for p in (self.junc_proc, self.node_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    p.kill()

# ============================================================================
# GATE 3: Live Separate-Process Co-Rotating E2E — Native Softspace INT32 (`--softspace-only`)
#   1,048,576 cavities (8.39M particles) x D=32 x N=16 x 16 strokes = 8.59B rev cands
# ============================================================================
print("=== GATE 3: LIVE CO-ROTATING HTTPC02 E2E — NATIVE SOFTSPACE INT32 (SSRes-128) ===", flush=True)
with SeparateProcessCluster(z_share=30, z_net=31, strobe_ms=20.0) as cl3:
    g3_d = sample_power_run([
        BIN, "--daemon", "--corotate", "--softspace-only",
        "--junction", cl3.junc_addr,
        "--world", "world-colab-ssres-01",
        "--cavities", "1048576", "--depth", "32", "--versions", "16",
        "--strokes", "16", "--target-zeros", "30", "--target-zeros-net", "31",
    ])
    assert g3_d["pass_h_decode_errors"] == 0, g3_d
    assert g3_d["state_uncompute_errors"] == 0, g3_d
    assert g3_d["coord_ieee754_restore_errors"] == 0, g3_d
    assert g3_d["shares_admitted_on_node"] == g3_d["shares_discovered"], g3_d

    g3_st = http_get_json(cl3.node_addr, "/v1/status")
    g3_cm = http_get_json(cl3.node_addr, "/v1/commitment")
    g3_ep = http_get_json(cl3.node_addr, "/v1/epoch")
    sf3_ok, sf3_code = mn.validate_block_softfork(
        {
            "height": g3_ep["height"],
            "prev_block_hash": g3_ep["prev_block_hash"],
            "t_share_int": g3_ep["t_share_int"],
            "epoch_cutoff_ns": g3_ep["epoch_cutoff_ns"],
            "commitment_scripts_hex": [g3_cm["op_return_script_hex"]],
        },
        {
            "height": g3_ep["height"] + 1,
            "reward_sats": 5_000_000_000,
            "payout_outputs": g3_cm["payouts"],
        },
        g3_cm["admitted_shares"],
    )
    assert sf3_ok and sf3_code == "VALID", sf3_code
print(
    f"GATE 3 PASS (SSRes-128 E2E): {g3_d['sustained_e2e_forward_equiv_mh_per_s']/1000.0:.2f} GH/s E2E fwd-eq "
    f"({g3_d['gpu_wall_utilization_pct']:.1f}% util, {g3_d['gpu_hardware_occupancy_pct']:.1f}% occ) | "
    f"silent={g3_d['silent_strokes_accumulated_on_chip']}/16 | admitted={g3_d['shares_admitted_on_node']} | "
    f"blocks={g3_d['t_net_blocks_scored']} | softfork={sf3_code} | {g3_d['nvml_avg_watts']} W!",
    flush=True,
)

# ============================================================================
# GATE 4: Live Separate-Process Co-Rotating E2E — `b1` Binary Tensor Core (`--tensor-b1`)
#   262,144 cavities (8,192 warps) x tensor_reps=4096 x 16 strokes = 35.18 trillion factored 256-bit cands!
#   z_share=41 (~1.6 hits/stroke -> ~40% silent), z_net=42 (~6 blocks across 16 strokes)
# ============================================================================
print("=== GATE 4: LIVE CO-ROTATING HTTPC02 E2E — b1 TENSOR CORE (SSTen-B1, 35.18T CANDIDATES) ===", flush=True)
with SeparateProcessCluster(z_share=41, z_net=42, strobe_ms=40.0) as cl4:
    g4_w1 = sample_power_run([
        BIN, "--daemon", "--corotate", "--tensor-b1",
        "--junction", cl4.junc_addr,
        "--world", "world-colab-tensorb1-01",
        "--cavities", "262144", "--depth", "1", "--tensor-reps", "4096",
        "--strokes", "16", "--target-zeros", "41", "--target-zeros-net", "42",
    ])
    g4_w2 = sample_power_run([
        BIN, "--daemon", "--corotate", "--tensor-b1",
        "--junction", cl4.junc_addr,
        "--world", "world-colab-tensorb1-02",
        "--cavities", "262144", "--depth", "1", "--tensor-reps", "4096",
        "--strokes", "8", "--target-zeros", "41", "--target-zeros-net", "42",
    ])
    for d in (g4_w1, g4_w2):
        assert d["pass_h_decode_errors"] == 0, d
        assert d["state_uncompute_errors"] == 0, d
        assert d["coord_ieee754_restore_errors"] == 0, d
        assert d["shares_admitted_on_node"] == d["shares_discovered"], d

    g4_st = http_get_json(cl4.node_addr, "/v1/status")
    g4_cm = http_get_json(cl4.node_addr, "/v1/commitment")
    g4_ep = http_get_json(cl4.node_addr, "/v1/epoch")
    g4_jn = http_get_json(cl4.junc_addr, "/v1/piston/telemetry")
    assert g4_jn["helicoid_partition"]["exact_partition_conserved"] is True

    sf4_ok, sf4_code = mn.validate_block_softfork(
        {
            "height": g4_ep["height"],
            "prev_block_hash": g4_ep["prev_block_hash"],
            "t_share_int": g4_ep["t_share_int"],
            "epoch_cutoff_ns": g4_ep["epoch_cutoff_ns"],
            "commitment_scripts_hex": [g4_cm["op_return_script_hex"]],
        },
        {
            "height": g4_ep["height"] + 1,
            "reward_sats": 5_000_000_000,
            "payout_outputs": g4_cm["payouts"],
        },
        g4_cm["admitted_shares"],
    )
    assert sf4_ok and sf4_code == "VALID", sf4_code
    assert sum(p["payout_sats"] for p in g4_cm["payouts"]) == 5_000_000_000

print(
    f"GATE 4 PASS (SSTen-B1 E2E): World1={g4_w1['sustained_e2e_factored_th_per_s']:.2f} TH/s E2E "
    f"(pure GPU={g4_w1['pure_gpu_factored_th_per_s']:.2f} TH/s | raw_b1={g4_w1['raw_b1_128b_projections_gh_per_s']:.1f} Gproj/s, "
    f"{g4_w1['raw_b1_tensor_tops']:.1f} TOPS | {g4_w1['gpu_wall_utilization_pct']:.1f}% util, {g4_w1['gpu_hardware_occupancy_pct']:.1f}% occ) | "
    f"wake->wire={g4_w1['shared_event_wake_to_wire_mean_us']:.1f} us | {g4_w1['nvml_avg_watts']} W ({g4_w1.get('joules_per_th')} J/TH) | "
    f"2-world shares={g4_st['admitted_share_count']} | blocks={g4_st['scored_block_count']} | "
    f"silent={g4_st['silent_strokes_folded_total']}/24 | softfork={sf4_code} (5B sats conserved) | 0/0/0/0 errors!",
    flush=True,
)

receipt = {
    "schema": "colony.particleaccelerator.tensor-b1-softspace-colab-cuda.v1",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "gpu_smi": smi,
    "ptxas_log": ptxas_log,
    "idle_watts": idle_w,
    "gate1_standalone_ssres128_int32": g1,
    "gate2_standalone_ssten_b1_tensor_core": g2,
    "gate3_e2e_corotating_ssres128": {
        "daemon": g3_d,
        "node_admitted_shares": g3_st["admitted_share_count"],
        "node_scored_blocks": g3_st["scored_block_count"],
        "softfork_validation": sf3_code,
    },
    "gate4_e2e_corotating_ssten_b1_multiworld": {
        "world1_16strokes": g4_w1,
        "world2_8strokes": g4_w2,
        "junction_telemetry": g4_jn,
        "node_summary": {
            "admitted_share_count": g4_st["admitted_share_count"],
            "scored_block_count": g4_st["scored_block_count"],
            "silent_strokes_folded_total": g4_st["silent_strokes_folded_total"],
            "airgap_batches_admitted": g4_st["airgap_batches_admitted"],
            "binary_lifted_candidates_total": g4_st["binary_lifted_candidates_total"],
            "binary_lifted_a17_transitions_total": g4_st["binary_lifted_a17_transitions_total"],
            "binary_lifted_root_hex": g4_st["binary_lifted_root_hex"],
            "parent_op_return_hex": g4_cm["op_return_script_hex"],
            "softfork_block_validation": sf4_code,
            "exact_5B_satoshi_conservation": True,
            "payouts": g4_cm["payouts"],
        },
    },
}
Path("/content/TENSOR-B1-SOFTSPACE-COLAB-CUDA.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("ALL_4_GATES_SAVED_OK", flush=True)
'''


def colab(*args: str, program: str | None = None, timeout: int = 360) -> subprocess.CompletedProcess:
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="T4,L4,A100", help="Comma-separated GPU preference order")
    args = ap.parse_args()

    session = None
    for gpu in [g.strip() for g in args.gpus.split(",") if g.strip()]:
        cand = f"tensorb1-{gpu.lower()}-{uuid.uuid4().hex[:8]}"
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
        raise RuntimeError("No Colab GPU assigned")

    try:
        colab("upload", "-s", session, str(TAB_HDR), "content/pa_pass_h_tables.h", timeout=60)
        colab("upload", "-s", session, str(CU_SRC), "content/pa_unified_cavity.cu", timeout=60)
        for fw_name in ("minefield_node.py", "dual_lens_junction.py", "httpc_relay.py", "pricklypair_authority.py"):
            colab("upload", "-s", session, str(MF_DIR / "firmware" / fw_name), f"content/mf_fw/{fw_name}", timeout=60)
        colab("exec", "-s", session, "--timeout", "480", program=REMOTE_PY, timeout=510)
        OUT_PA.parent.mkdir(parents=True, exist_ok=True)
        OUT_MF.parent.mkdir(parents=True, exist_ok=True)
        if OUT_PA.exists():
            OUT_PA.unlink()
        colab("download", "-s", session, "content/TENSOR-B1-SOFTSPACE-COLAB-CUDA.json", str(OUT_PA), timeout=60)
        OUT_MF.write_text(OUT_PA.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Downloaded sealed receipts:\n  {OUT_PA} ({OUT_PA.stat().st_size:,} B)\n  {OUT_MF}", flush=True)
    finally:
        print(f"Releasing Colab session {session}...", flush=True)
        try:
            colab("stop", "-s", session, timeout=60)
        except Exception as e:
            print(f"Stop warning: {e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
