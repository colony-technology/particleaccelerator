# particleaccelerator

Downloadable native Apple Metal and NVIDIA CUDA virtual particle ASICs (`pa` and `pa_softspace_v2`) for shared-state cooperative Bitcoin mining on `minefield` and `softspace` networks.

`particleaccelerator` ships both the 4-kernel baseline engine (`pa_metal_engine` / `pa_cuda_engine`) and the **Softspace v2 Embedded-Clock Cavity & Full-VRAM Saturation Engine** (`pa_softspace_v2` / `pa_softspace_v2_cuda`), uniting three verified capabilities inside one self-contained codebase:

1. **Embedded Quantized-Clock Bijective Cavity (`--mode audit`):** Advances `(state[8], sched[16], tau)` forward across `128` bijective Feistel ticks (`tau = 0..127`), checks the single boundary cut at `tau = 128`, and uncomputes `128` inverse Feistel rounds plus sliding-schedule inversion backward to `tau = 0` with `0` restore bit errors and `0` interior logical bits erased.
2. **Full-VRAM Particle Bag Saturation (`--mode saturate`):** Fills GPU memory (`88%` of free GDDR6 / unified RAM) with `16`-byte Pass H `57.585`-bit `SoftspaceParticle` cells (`853,876,080` resident particles = `4.917e10` lossless state bits in `12.72 GiB` on a single NVIDIA Tesla T4), executing `8.5388e23` exact reversible Theorem A17 odd-harmonic transitions in one `122.33 ms` pass (`223.36 GB/s`, `5.60 J` NVML, `0` inverse errors).
3. **Hardware `LOP3` & Constant-Folded Shared-Header Manifold (`--mode reg`, `N = 1..16`):** Combines single-cycle CUDA `lop3.b32` truth-table lowering (`Ch`, `Maj`, 3-way `XOR`) and `__funnelshift_r` rotations with constant-folded Block-2 Rounds `0..6`, `N = 16` BIP-320 shared-header schedule reuse (`93.75%`), Second-SHA-256 Rounds `0..3` folding, `W[16..31]` sparse zero pruning, and Round `57..60` `e`-chain boundary gating to reach **`1,596.52 MH/s` (`1.60 GH/s`, `5.56x` naive)** on Tesla T4 (`37.64 J/GH` gross / `31.02 J/GH` net) and **`240.83 MH/s` (`2.93x` naive)** on Apple M1 Metal.

## Connected Protocol Stack

- **particleaccelerator** (spinnable virtual particle ASICs, Softspace v2 Metal + CUDA engines, and `pa` CLI): `https://github.com/colony-technology/particleaccelerator`
- **minefield** (shared-state consensus node, Dual-Lens ASIC junction, next-block payback verifier, and BIP v0.4.1): `https://github.com/colony-technology/minefield`
- **pricklypair** (keyless physical `dice`, `fido`, and `phone` boundary authority over BIP 360 `P2MR`): `https://github.com/colony-technology/pricklypair`
- **httpc** (uniform `4,096`-byte conjugate state-transfer relay, v0.3.0): `https://github.com/colony-technology/httpc`
- **softspace** (IETF `draft-lmtlssss-softspace-00`, Zenodo DOI `10.5281/zenodo.24782017`): `https://github.com/colony-technology/softspace`
- **aquarius** (`softspace` quotient spine, Paper 1.9.0, `159` Lean 4.35.0 proofs across `19` modules, DOI `10.5281/zenodo.24807975`): `https://github.com/aquariuslab/aquarius`

## Quickstart

Build the native GPU engines (`pa_metal_engine` + `pa_softspace_v2` on macOS Apple Silicon, or `pa_cuda_engine` + `pa_softspace_v2_cuda` with `nvcc`) and install `pa` to `~/.local/bin/pa`:

```sh
./install.sh
```

Verify exact SHA256d parity across all kernels against canonical Bitcoin Block 1 nonce `2573394689` (`00000000839a8e6886ab5951d76f411475428afc90947ee320161bbf18eb6048`):

```sh
python3 src/pa_cpu_ref.py --self-test
./bin/pa_softspace_v2 --mode audit --base-nonce 2573300000 --count 4194304
```

Run the Softspace v2 multi-header manifold benchmark (`N = 16` rolled headers) and the phrase thermodynamic decoupling microcosm:

```sh
./bin/pa_softspace_v2 --mode reg --versions 16 --base-nonce 0 --count 5242880
python3 bench/demo_thermodynamic_decoupling.py
pa bench
```

Spawn `4` concurrent virtual particle engines against a local `minefield` node (`127.0.0.1:18550`) under keyless `pricklypair` contributor worlds:

```sh
pa engines spawn --count 4 --node 127.0.0.1:18550 --world world-sovereign-dice-a --target-zeros 20
pa status --node 127.0.0.1:18550
```

## Observed NVIDIA Tesla T4 Cloud GPU Receipts (`COLAB-SOFTSPACE-V2-SATURATION.json`)

Measured live on an NVIDIA Tesla T4 (`40` SMs, `sm_75`, `15,360 MiB` GDDR6, `70 W` TDP, `10.56 W` idle NVML) in `receipts/COLAB-SOFTSPACE-V2-SATURATION.json`:

- **Gate 1 — Embedded Quantized-Clock Bijective Cavity (`--mode audit`):** `16,777,216` live fibers evolve `tau = 0 -> 128 -> 0` in `60.71 ms` (`276.33 MH/s`, `29.72 W` NVML, `1.80 J`), recovering Bitcoin Block 1 (`nonce 2573394689`) with **`0` restore bit errors**, **`0` interior bits erased**, and **`0` CPU mismatches**.
- **Gate 2 — Full-VRAM Particle Bag Saturation (`--mode saturate`):** Allocates `12.72 GiB` of `14.56 GiB` GDDR6 into **`853,876,080` resident `SoftspaceParticle` cells** (`4.917e10` lossless state bits at `57.585` b/p) and executes **`8.5388e23` reversible Theorem A17 transitions** in one `122.33 ms` pass (`223.36 GB/s` effective R/W bandwidth, `45.79 W` NVML, `5.60 J` total, **`0` inverse errors**, **`0` interior bits erased**).
- **Gate 3 — `LOP3` Shared-Header Manifold (`1,342,177,280` SHA256d candidates per point):**

| Kernel Mode (`pa_softspace_v2_cuda`) | Throughput | Speedup vs Naive | Avg Power (NVML) | Gross Energy (`J/GH`) | Net Energy (`J/GH`) |
|---|---|---|---|---|---|
| `naive` (`N = 5`) | `287.33 MH/s` (`0.287 GH/s`) | `1.0000x` | `67.85 W` | `236.13 J/GH` | `199.38 J/GH` |
| `reg` (`N = 1`, `LOP3` + folded) | `1,396.55 MH/s` (`1.397 GH/s`) | `4.8604x` | `61.39 W` | `43.96 J/GH` | `36.40 J/GH` |
| `reg` (`N = 5`, `LOP3` + folded) | `1,557.23 MH/s` (`1.557 GH/s`) | `5.4197x` | `61.95 W` | `39.78 J/GH` | `33.00 J/GH` |
| `reg` (`N = 8`, `LOP3` + folded) | `1,570.75 MH/s` (`1.571 GH/s`) | `5.4667x` | `66.28 W` | `42.20 J/GH` | `35.47 J/GH` |
| `reg` (`N = 16`, `LOP3` + folded) | **`1,596.52 MH/s` (`1.597 GH/s`)** | **`5.5564x`** | `60.09 W` | **`37.64 J/GH`** | **`31.02 J/GH`** |

- **Quotient Spine Physical Resonator Projection (`Theorem A18(c)` & `A19`):** Mapping the clean `131,832`-Toffoli (`833`-wire, `0`-garbage-bit) reversible SHA-256d circuit onto the `1 L` monocrystalline sapphire resonator (`Prototype 1.5.0`, `11.7M TOPS/W` gate-level) projects **`88,749.32 GH/J` (`88.75 TH/J` = `0.0113 J/TH`)**.

## Observed Apple M1 Metal Hardware Receipts (`SOFTSPACE-V2-M1-METAL.json` & `OPTIMAL-MINING-M1-METAL.json`)

Measured on `Macmini9,1` (`Apple M1` GPU, `8 GiB` unified memory, `83,886,080` distinct SHA256d candidates per run):

| Engine / Kernel Mode | Shared Headers (`N`) | Throughput | Speedup vs Naive | Max RSS | Restore / CPU Errors |
|---|---|---|---|---|---|
| `pa_metal_engine` (`naive`) | `5` | `82.24 MH/s` | `1.0000x` | `12.03 MiB` | `0` |
| `pa_metal_engine` (`retained1h`) | `5` | `187.03 MH/s` | `2.2743x` | `11.97 MiB` | `0` |
| `pa_metal_engine` (`retainednh`) | `5` | `202.54 MH/s` | `2.4629x` | `12.00 MiB` | `0` |
| `pa_metal_engine` (`particle`, `E = 8`) | `5` | `225.04 MH/s` | `2.7365x` | `12.08 MiB` | `0` |
| `pa_softspace_v2` (`audit`, `tau: 0->128->0`) | `1` | `27.71 MH/s` (fwd+inv) | reversible proof | `28.44 MiB` | `0` restore / `0` erased |
| `pa_softspace_v2` (`reg`, constant-folded) | `5` | `231.44 MH/s` | `2.8143x` | `28.14 MiB` | `0` |
| `pa_softspace_v2` (`reg`, constant-folded) | `8` | `236.03 MH/s` | `2.8701x` | `28.14 MiB` | `0` |
| `pa_softspace_v2` (`reg`, constant-folded) | **`16`** | **`240.83 MH/s`** | **`2.9286x`** | `28.16 MiB` | `0` |

- **Reuse law verification:** Across $N \in \{1, 2, 4, 5, 8\}$ shared version-rolled headers, `particle_engine_fused` fits $S(N) = \rho(1 - 1/N)$ with $\rho = 0.167365$ and $R^2 = 0.981627$.
- **Unified-memory particle bag check:** `16,777,216` `SoftspaceParticle` cells (`256.00 MiB` unified RAM, `9.66e8` lossless state bits) execute embedded-clock Block-1 verification with `0` restore errors.


## Unified 14-Particle-Per-Cavity Reversible Softspace Engine (`pa_unified_cavity`)

`src/pa_unified_cavity.mm` (Apple Metal) and `src/pa_unified_cavity.cu` (NVIDIA CUDA) house all `776` logical bits of each reversible SHA-256d machine — `state[8]` (`256` b), `sched[16]` (`512` b), and quantized interior clock `tau` (`8` b), plus `8`-bit header/version metadata (`784` binary bits total) and `14` ternary Theorem A17 odd-harmonic ring channels — strictly inside `14` continuous `16`-byte Pass H (`57.585` b/p) vessel-local `SoftspaceParticle` coordinates `(xv, yv, zv, xr_h, yr_h)` across three separate materialized GPU dispatches (`prepare_tau0`, `forward_cut_tau128`, `uncompute_verify_tau0`) with zero raw integer fields in VRAM.

| Surface & Receipt | Simultaneous Cavities | Continuous Pass H Particles | Particle Bag Memory | Forward SHA-256d Rate (`tau: 0->128`) | Total 3-Dispatch GPU Time | Decode / Uncompute / IEEE-754 / CPU Errors |
|---|---:|---:|---:|---:|---:|---|
| Apple M1 Metal (`UNIFIED-CAVITY-14P-M1-METAL.json`) | `4,194,304` | `58,720,256` | `896.00 MiB` | `16.78 MH/s` (`250.01 ms`) | `500.81 ms` | `0 / 0 / 0 / 0` (Block 1 verified) |
| NVIDIA L4 CUDA matched (`UNIFIED-CAVITY-14P-COLAB-CUDA.json`) | `4,194,304` | `58,720,256` | `0.875 GiB` | `337.09 MH/s` (`12.44 ms`) | `28.72 ms` (`0.40 J`) | `0 / 0 / 0 / 0` (Block 1 verified) |
| NVIDIA L4 CUDA `88%` VRAM (`UNIFIED-CAVITY-14P-COLAB-CUDA.json`) | **`88,969,984`** | **`1,245,579,776`** | **`18.56 GiB`** (`19.22 / 22.03 GiB`) | **`281.62 MH/s`** (`315.92 ms`) | **`707.16 ms`** (`25.27 J`, `35.74 W`) | **`0 / 0 / 0 / 0`** (Block 1 verified) |

- **Exact coupled ARX algebra audit (`bench/probe_arx_coupled_algebra.py`, `receipts/ARX-COUPLED-ALGEBRA-AUDIT.json`):** Measures Bitcoin Block 1's universal Round-3 invariant $\Delta_3 = \text{0x31c1968e}$ (`278,477` exact `affinefibers` cells inside $F_{33} = 3,524,578$), `4` ordered carry-frontier intervals (`frontiers` Theorem 1), exact $\mathbb{F}_2^8$ ANF degree saturation at Round `5` and `W[24]`, and full `1,024`-dimensional $\mathrm{M}_{32}(\mathbb{F}_2)$ generation at word length `10` (`binop`).
- **Distinction between phase-clock steps and SHA-256d evaluations:** Across the `1.246B` L4 particle bag, `1.2456e24` counts the Theorem A17 modular harmonic phase transitions (`10^15` mod-3 steps per particle), while `88,969,984` (`281.62 MH/s`) is the measured distinct SHA-256d candidate evaluation rate per forward cavity pass.

## License

MIT (`LICENSE`).
