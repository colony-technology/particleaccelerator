<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/mark.svg">
  <img alt="particleaccelerator" src="assets/mark.svg" width="112">
</picture>

# particleaccelerator

Downloadable native Apple Metal and NVIDIA CUDA virtual particle ASICs (`pa`) for shared-state cooperative Bitcoin mining on `minefield` and `softspace` networks.

`particleaccelerator` compiles four exact SHA256d GPU kernels (`naive`, `retained1h`, `retainednh`, and `particle`) into a lightweight native binary (`< 13 MiB` resident memory) paired with an independent pure-Python SHA256d verifier, hardware reuse-law benchmark suite, and `httpc` + keyless `pricklypair` node client.

## Four-Repository Protocol Stack

- **particleaccelerator** (spinnable virtual particle ASICs, Metal + CUDA SHA256d kernels, and `pa` CLI): `https://github.com/colony-technology/particleaccelerator`
- **minefield** (shared-state consensus node, next-block payback verifier, and BIP specification): `https://github.com/colony-technology/minefield`
- **pricklypair** (keyless physical `dice`, `fido`, and `phone` boundary authority): `https://github.com/colony-technology/pricklypair`
- **httpc** (uniform `4,096`-byte conjugate state-transfer relay): `https://github.com/colony-technology/httpc`

## Quickstart

Build the native GPU engine (`pa_metal_engine` on macOS Apple Silicon or `pa_cuda_engine` with `nvcc`) and install `pa` to `~/.local/bin/pa`:

```sh
./install.sh
```

Verify exact SHA256d parity across all four GPU kernels against canonical Bitcoin Block 1 nonce `2573394689` (`00000000839a8e6886ab5951d76f411475428afc90947ee320161bbf18eb6048`):

```sh
python3 src/pa_cpu_ref.py --self-test
```

Run the full hardware proof suite (4-kernel throughput ladder, $S(N) = \rho(1 - 1/N)$ reuse-law fit, and `E = 1..32` virtual engine scaling):

```sh
pa bench
```

Spawn `4` concurrent virtual particle engines against a live `minefield` node (`127.0.0.1:18550`) under keyless `pricklypair` contributor worlds:

```sh
pa engines spawn --count 4 --node 127.0.0.1:18550 --world world-sovereign-dice-a --target-zeros 20
pa status --node 127.0.0.1:18550
```

## Observed Apple M1 Metal Hardware Receipts

Measured on `Macmini9,1` (`Apple M1` GPU, `8 GiB` unified memory, `83,886,080` distinct SHA256d candidates per warm run in `receipts/OPTIMAL-MINING-M1-METAL.json`):

| Kernel Mode | Mean Throughput | Latency per `10^6` Candidates | Speedup vs Naive | Max RSS |
|---|---|---|---|---|
| `naive_sha256d` | `82.24 MH/s` | `12.1602 ms` | `1.0000x` | `12.03 MiB` |
| `retained_midstate_1h` | `187.03 MH/s` | `5.3469 ms` | `2.2743x` | `11.97 MiB` |
| `retained_multiheader_nh` (`N = 5`) | `202.54 MH/s` | `4.9376 ms` | `2.4629x` | `12.00 MiB` |
| `particle_engine_fused` (`N = 5`, `E = 8`) | `225.04 MH/s` | `4.4438 ms` | `2.7365x` | `12.08 MiB` |

- **Reuse law verification:** Across $N \in \{1, 2, 4, 5, 8\}$ shared version-rolled headers at `67,108,864` candidates per point, `particle_engine_fused` fits $S(N) = \rho(1 - 1/N)$ with $\rho = 0.167365$ and $R^2 = 0.981627$ (`194.93 MH/s` at $N=1$ up to `227.45 MH/s` at $N=5$).
- **Virtual particle-ASIC scaling:** Spinning `E = 1, 2, 4, 8, 16, 32` engines holds steady at `223.64` to `224.56 MH/s` within `12.31 MiB` peak resident memory (`< 256 MiB` budget) and `0` CPU hash mismatches.

## License

MIT (`LICENSE`).
