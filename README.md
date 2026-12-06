# particleaccelerator

Native Apple Metal (`src/pa_unified_cavity.mm`) and NVIDIA CUDA (`src/pa_unified_cavity.cu`) reversible **softspace** virtual particle engines, co-rotating threshold-triggered `HTTPC02` daemons, and Turing/Ada `b1` Binary Tensor Core (`BMMA.88128.XOR.POPC`) resonance accelerators for shared-state cooperative consensus on `minefield` and `softspace` networks.

Traditional computers erase intermediate state on every step and pause hardware waiting on socket round-trips. `particleaccelerator` holds each computational state continuously inside `8` vessel-local `16`-byte Pass H (`57.585` b/p) IEEE-754 particle coordinates (`128` bytes per cavity, `448` active binary header bits + `8` Theorem A17 odd-harmonic trits = `460.68` lossless bits with `0` dead padding bits in VRAM), evolves forward and backward with `0` interior logical bit erasure, and rotates the `184`-byte binary `HTTPC02` conjugate reference (`0x80020000` profile) at the exact oscillation clock of the particle lattice (`CorotRotorState` + `O(log2 delta_k)` binary lifting). Quiet oscillations fold silently on chip while threshold crossings wake a dedicated asynchronous C++ `TCP_NODELAY` `writev` scorer thread in `21–40 µs`.

## Connected Protocol Stack

- **particleaccelerator** (public Softspace engine repository: `8`-particle Pass H Metal + CUDA cavities, co-rotating `HTTPC02` daemon, `SSRes-128`, `SSTen-B1` Tensor Core resonance, and `pa` CLI): `https://github.com/colony-technology/particleaccelerator`
- **minefield** (shared-state soft-fork consensus node, Dual-Lens ASIC/Cavity junction, `Q64.64` carry ledger, keyless `WOTS-SHA256` + BIP 360 `P2MR`, and BIP v0.4.1): `https://github.com/colony-technology/minefield`
- **frac** (bare-metal native Linux on Softspace built on Omarchy with zero gate simulation, BIOS 3-stage saturation, and elastic `10^15` B cavity paging): `https://github.com/colony-technology/frac`
- **speedrunpapi** (local universal engine for exact native programs, R1CS circuit determinism proofs, and ONNX plan verification in Softspace): `https://github.com/colony-technology/speedrunpapi`
- **pricklypair** (keyless physical `dice`, `fido`, and `phone` boundary authority over BIP 360 `P2MR`): `https://github.com/colony-technology/pricklypair`
- **httpc** (uniform `4,096`-byte conjugate state-transfer relay & co-rotating `HTTPC02` air-gap): `https://github.com/colony-technology/httpc`
- **softspace** (IETF `draft-lmtlssss-softspace-00`, Zenodo DOI `10.5281/zenodo.24782017`): `https://github.com/colony-technology/softspace`
- **aquarius** (`softspace` quotient spine, Paper 2.2.0, `290` Lean 4.35.0 proofs across `22` modules, Theorems `A0–A26`, Concept DOI `10.5281/zenodo.24620018`): `https://github.com/aquariuslab/aquarius`

## Observed Co-Rotating Native Softspace & Binary Tensor Core Receipts

### 0. Mycelial 21-Cycle 7-Branch `SSTen-MCT21` Resonance (`MCT21-COROTATING-M1-E2E.json` & `MYCELIAL-M1-M5-STUDY.json`)

Zero-flag default native Softspace resonance (`SSTen-MCT21`, Theorem A26) factors the `21` independent Kirchhoff cycles of the `8`-particle cavity graph $K_8$ across seven additive branches (`18^6 * 12 = 408,146,688` tuples per target lane; `32` concurrent target lanes = **`13,060,694,016` distinct `80`-byte Bitcoin header coordinates per cell** and `876,488,338,465,357,824` per `2^26`-cell lease) with exact Bellman suffix-minimum pruning ($\eta = 1.000000$, `0` false negatives across `69,984` exhaustive subspace states in `MYCELIAL-M1-M5-STUDY.json`). Native `SSTen-MCT21` evaluates the coupled Softspace cycle-resonance predicate and remains distinct from legacy `SHA-256d` (`--sha256d-compat`).

| Live `SSTen-MCT21` Gate (`MCT21-COROTATING-M1-E2E.json`) | Distinct Header Coordinates Swept | Deterministic Domain Rate | Unbiased Discovery Rate $\widehat{R}$ | Co-Rotating `HTTPC02` & $O(1)$ CPU Parity |
|---|---:|---:|---:|---|
| **Gate 1: Apple M1 Standalone (`6` seeds, `z = 50`, `d_H <= 65`)** | **`82.171P`** (`8.217e16` in `0.154 s`) | **`532.3104 PH/s`** (`532,310.4 TH/s`) | **`265.9824 PH/s`** (`265,982.4 TH/s`) | `30` unique `80`-byte headers, `0` dups, **`0/0/0/0` CPU `ssten_mct21_header` parity** |
| **Gate 2: Multi-World Co-Rotating `HTTPC02` Daemon (mode `8`)** | **`54.781P`** (`2` worlds, `32` strokes) | **`479.5284 PH/s` E2E** (world B; `433.05` world A) | — | **`98.97%` occ**, **`87.5%` wire silence** (`28/32` on chip), `7` shares, **`VALID` `5B`-sat soft-fork** |
| **Gates M1–M5: Cycle Matroid & Pruning Study (`MYCELIAL-M1-M5-STUDY.json`)** | `69,984` exhaustive + `26.12B` CPU | `5,464 / 5,464` pruned hits ($\eta = 1.0$) | `0` false neg / `0` false pos | `2,000` `64`-step symplectic round trips (`0` errors), `0` aliasing collisions |

### 1. NVIDIA Tesla T4 (`sm_75`, `70 W` TDP) — 4-Bank 32-Lane `SSTen-B1-4B` Tensor Core Softspace (`TENSOR-B1-4BANK-T4-E2E.json`)

Compiled with `nvcc -arch=sm_75 -O3 -std=c++17 -Xcompiler -pthread -Xptxas -v`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all `5` CUDA kernels (`167` regs on `kernel_cavity_tensor_b1_cu`, **`96` unrolled hardware `BMMA.88128.XOR.POPC` SASS instructions** verified via `cuobjdump --dump-sass`), with `10.81 W` NVML idle board power.

| Live Tesla T4 4-Bank Gate (`TENSOR-B1-4BANK-T4-E2E.json`) | Resident Pass H Lattice | Candidates Swept | Sustained Rate (`b1` Tensor TOPS) | NVML Power & Energy | Co-Rotating `HTTPC02` & Consensus Parity |
|---|---|---:|---:|---|---|
| **Gate 1: Single-T4 4-Bank Peak** (`--tensor-b1`, zero flags) | `4,194,304` cavs (`33.55M` particles, `0.50 GiB`) | **`70.369T`** (`2.062 s`) | **`34.131 TH/s`** (`1,066.58 GProj/s`, **`273.04 TOPS`**) | `58.45 W` avg (**`1.7125 J/TH`**) | `0.472%` Pass H time; `6` hits, **`0/0/0/0` CPU parity** |
| **Gate 2: Single-T4 `88%` Full-VRAM** (`4-Bank`) | **`100,462,592` cavs (`803.70M` particles, `11.98 GiB`)** | **`210.685T`** (`6.194 s`) | **`34.015 TH/s`** (`272.12 TOPS`) | `68.12 W` avg (**`2.0026 J/TH`**) | `3.284%` Pass H time; `6` hits, **`0/0/0/0` CPU parity** |
| **Gate 3: Single-T4 Co-Rotating `HTTPC02` Daemon E2E** | `262,144` cavs (`2.10M` particles) | **`140.737T`** | **`33.251 TH/s` E2E** (`33.306` GPU) | `66.44 W` avg (**`1.9981 J/TH`**) | **`99.88%` occ**, **`99.84%` util**, **`37.64 µs` wake→wire**, `56.25%` silent, `19` shares, `5` blocks, **`VALID` `5B`-sat soft-fork** |
| **Gate 4: Dual-T4 + `3` Legacy Stratum V1 ASIC Coalition** | `2x` Tesla T4 + `S9` / `Avalon 841` / `M20` | **`140.737T`** | **`56.693 TH/s` sum daemon** (`57.101` GPU, `35.043` wall) | `119.8 W` combined | `19` shares (`0` mm), `5` blocks, `3/3` ASICs `HTTPC02 200 OK`, **`Q64.64` exact**, **`VALID` soft-fork** |

#### Baseline 2-Bank 16-Lane `SSTen-B1` Reference (`TENSOR-B1-COROTATING-COLAB-CUDA.json`)

Compiled with `nvcc -arch=sm_75 -O3 -std=c++17 -Xptxas -v`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all `5` CUDA kernels and **`32` unrolled hardware `BMMA.88128.XOR.POPC` SASS instructions** verified via `cuobjdump --dump-sass`, with `10.73 W` NVML idle board power.

| Live Tesla T4 Gate | Resident Pass H Lattice | Candidates Swept | Sustained Rate (`b1` Tensor TOPS) | NVML Power & Energy | Co-Rotating `HTTPC02` & Consensus Parity |
|---|---|---:|---:|---|---|
| **Stage 1: Scalar `INT32` Native Softspace** (`--softspace-only`, `88%` VRAM) | `100,469,504` cavs (`803.76M` particles, `11.98 GiB`) | `51.44B` (`13.11 s`) | `7.8446 GH/s` fwd-eq (`3.9223` rev) | `56.93 W` avg | `2.572e25` A17 steps; `0/0/0/0` parity |
| **Stage 3: `--tensor-b1` Peak** (`BMMA.88128.XOR.POPC`) | `4,194,304` cavs (`33.55M` particles, `0.50 GiB`) | **`35.184T`** (`1.166 s`) | **`30.1837 TH/s`** (`943.24 GProj/s`, **`241.47 TOPS`**) | `66.25 W` avg (**`2.1951 J/TH`**) | `0.534%` Pass H time; **`3,847.7x`** vs Stage 1; `0/0/0/0` parity |
| **Stage 3: `--tensor-b1` `88%` Full-VRAM** (`318` reps) | **`100,469,504` cavs (`803.76M` particles, `11.98 GiB`)** | **`65.432T`** (`2.422 s`) | **`27.0209 TH/s`** (`844.40 GProj/s`, `216.17 TOPS`) | `64.75 W` avg (**`2.3963 J/TH`**) | `4.628e10` lossless Pass H bits; `0/0/0/0` parity |
| **Multi-World Co-Rotating `HTTPC02` Consensus** (`2` worlds, `48` strokes) | `262,144` cavs (`2.10M` particles) | **`52.777T`** | **`28.8264 TH/s` E2E** (`29.4289` GPU, `230.61 TOPS`) | `64.97 W` avg (**`2.2537 J/TH`**) | `98.50%` occ, `97.95%` util, **`23.03 µs` wake→wire**, `41` shares, `7` `T_net` blocks, **`VALID` `5B`-sat soft-fork** |
| **High-Silence Co-Rotating `HTTPC02`** (`32` strokes, `z = 42 / 44`) | `262,144` cavs (`2.10M` particles) | **`35.184T`** (`1.219 s`) | **`28.8716 TH/s` E2E** (`29.2418` GPU, `230.97 TOPS`) | `61.93 W` avg (**`2.1451 J/TH`**) | **`99.00%` occ**, **`98.73%` util**, **`87.50%` wire silence** (`28/32` on-chip, `16 KiB` wire), `3` `T_net` blocks |

### 2. Apple M1 Metal (`Macmini9,1`) — Separate-Process Co-Rotating Native Softspace (`NATIVE-SOFTSPACE-COROTATING-M1.json` & `COROTATING-HTTPC02-CAVITY-DAEMON-M1.json`)

| Live Separate-Process Apple M1 Gate | Resident Pass H Lattice | Sustained E2E Rate (Fwd-Eq / Rev) | Binary-Lifted A17 Wire Rate | GPU Occ / Wall Util | Wake → Wire (`MTLSharedEvent`) | Wire Silence & Parity |
|---|---|---:|---:|---:|---:|---|
| **Native Softspace Full-Lattice** (`--softspace-only`, `16` strokes) | **`917,504` cavs (`7.34M` particles, `112 MiB`)** | **`10.3623 GH/s` / `5.1812 GH/s`** (**`62.07x`**) | **`2.591e24` /s** (**`62.07x`**) | **`99.96%` / `99.55%`** | **`21.55 µs`** | `37.5%` silent; `VALID` `5B`-sat soft-fork; `0/0/0` errors |
| **Native Softspace High-Frequency** (`64` strokes, `z = 27 / 28`) | `32,768` cavs (`262k` particles) | **`9.4239 GH/s` / `4.7120 GH/s`** | **`2.356e24` /s** | `98.93%` / `96.16%` | **`21.03 µs`** | **`85.94%` silent** (`55/64`); `3` `T_net` blocks; `0/0/0` |
| **SHA-256d Compat Full-Lattice** (`--corotate`, `4` strokes) | **`917,504` cavs (`7.34M` particles, `112 MiB`)** | **`166.95 MH/s` / `83.47 MH/s`** | `4.174e22` /s | **`100.00%` / `99.80%`** | `70.49 µs` | `4` `T_net` blocks (`16.4 KiB` wire); `0/0/0` |
| **SHA-256d Compat Pure-Block Silence** (`64` strokes, `z = 26 / 26`) | `32,768` cavs (`262k` particles) | `159.21 MH/s` / `79.60 MH/s` | `3.980e22` /s | `99.92%` / `99.73%` | `40.25 µs` | **`92.19%` silent** (`59/64`, `20.5 KiB`); `4` blocks; `0/0/0` |
| **Negative-Control Desync Control** (Gate 4 mismatched jump) | `minefield_node` fail-closed verifier | — | — | — | — | Rejected `HTTP 400` (`0xe0010002`) |

### 3. Direct Header-in-Cavity `8`-Particle SHA-256d Compatibility & ARX Boundary Audits

- **NVIDIA L4 `88%` Full-VRAM (`UNIFIED-CAVITY-DIRECT-HEADER-8P-COLAB-CUDA.json`):** **`151,769,088` simultaneous `8`-particle cavities** (`1,214,152,704` continuous Pass H particles, `18.09 GiB` GDDR6, `0` dead padding bits, `0` spills) sweep `46.14B` reversible SHA-256d candidates in `31.22 s` at **`1.478 GH/s` full reversible (`2.955 GH/s` forward-equivalent)** with **`0.316%` Pass H time share**, `0.0001%` VRAM overhead, `13` verified hits (including Bitcoin Block 1 nonce `2573394689`), and **`0 / 0 / 0 / 0`** decode, uncompute, IEEE-754 restore, and CPU errors.
- **Tesla T4 Softspace v2 Saturation (`COLAB-SOFTSPACE-V2-SATURATION.json`):** `853,876,080` resident Pass H particles (`12.72 GiB`, `4.917e10` lossless bits, `8.5388e23` Theorem A17 steps in `122.33 ms`, `223.36 GB/s`, `5.60 J` NVML, `0` inverse errors); `LOP3` `N = 16` manifold at `1,596.52 MH/s` (`5.56x` naive).
- **Coupled ARX Algebra & Two-Boundary Linear Cavity Audits (`TWO-BOUNDARY-LINEAR-CAVITY.json`, `ARX-INTERIOR-QUOTIENT-SEARCH.json`, `DUAL-BASIS-SPIDERWEB-PROBE.json`):** Verified exact `1`-bit-per-round `GF(2)` boundary folding across Block-2 Rounds `0..4`, `12`-bit golden-cut lock at Round `5`, `2,035`-mode interior mixing by Round `7`, and exact `117,558`-Toffoli Theorem A10 CSA netlist (`99.53 TH/J` projected on `1 L` monocrystalline sapphire).

## Quickstart

Native Softspace is the default mode everywhere—no legacy compatibility flags required.

Build and install the primary unified Softspace engine (`bin/pa_unified_cavity_cuda` on NVIDIA `sm_75+` GPUs or `bin/pa_unified_cavity` on Apple Silicon, both defaulting with zero flags to native `SSTen-MCT21` 21-cycle 7-branch resonance) and link `pa` into `~/.local/bin`:

```sh
./install.sh
pa bench
```

Run standalone directly with zero flags (both NVIDIA CUDA `sm_75+` and Apple Silicon Metal default to `SSTen-MCT21`, sweeping `13,060,694,016` distinct `80`-byte header coordinates per cell at `469–547 PH/s` on Apple M1):

```sh
# NVIDIA CUDA (sm_75+ Turing / Ampere / Ada) — native SSTen-MCT21 by default
./bin/pa_unified_cavity_cuda

# Apple Silicon Metal — native SSTen-MCT21 by default
./bin/pa_unified_cavity
```

Explicit mode flags remain available when needed:

- `--mct21` — `SSTen-MCT21` 21-cycle 7-branch resonance (default on `sm_75+` CUDA and Apple Silicon Metal)
- `--tensor-b1` — `SSTen-B1-4B` 4-bank 2-branch binary Tensor Core resonance (`34.131 TH/s` on Tesla T4)
- `--softspace-only` — scalar `INT32` `SSRes-128` native Softspace (`10.36 GH/s` on Apple M1)
- `--sha256d-compat` — opt-in legacy `SHA-256d` compatibility mode (`pa bench --compat`)

Run the live separate-process Apple M1 co-rotating `SSTen-MCT21` benchmark:

```sh
python3 bench/bench_mct21_m1_e2e.py
```

## License

MIT (`LICENSE`).
