# Engine GPU plan (perf plan decision P5)

Branch `perf/gpu-pilot` (off feat/charge-engine a34ac4b, ENGINE_VERSION 11). Continues
[perf_plan.md](perf_plan.md): scope is still full_set 0 and 1. Runs in parallel with phase 3a
(MBIS, perf/phase3a) and 3b (QTAIM), so the kernels live in a module of their own and existing
files only gain a dispatch.

Background: `data/engine_test_2026-11/perf_2026-11-24/reports/gpu_landscape.md` on the workstation
(git-ignored; sources for the hardware and charging figures below).

## What has to move to the GPU

A Perlmutter GPU node (64 cores, 4 A100) is charged like a CPU node (128 cores). With f the share
of a job's core-seconds that moves to the GPU and E the cores one A100 replaces on that share, a
GPU node gives R = min(0.5 / (1 - f), E / (32 f)) times the jobs of a CPU node [I]. Shares from
the post-phase-2b table of perf_plan.md (full_set 1, 1 thread per job):

| kernels on the GPU | NERSC openac 440: f | cap on R | LRC tm_react 168: f | cap on R |
|---|---|---|---|---|
| density + derivatives pass | 0.36 | 0.78 | 0.14 | 0.58 |
| + MBIS charge fitting and fuzzy refit | 0.78 | 2.3 | 0.91 | 5.3 |

- The derivatives pass alone cannot make a GPU node beat a CPU node; with the MBIS map (94-96% of
  MBIS fit time is map evaluations, 3a results) it can. Reaching the 2.3 cap on openac needs
  E of about 56 cores per A100 [I].
- The GPU (gen0039_g) and CPU allocations are separate pools, so GPU node-hours add throughput
  even at R below 1.
- No full_set 0 breakdown after phase 2 exists; its ceiling is unknown.

## Decisions (2026-12-28)

| # | Question | Decision |
|---|---|---|
| G-D1 | Scope | The derivatives and orbital-value kernels first, then the MBIS map (steps G1-G4) |
| G-D2 | Value class | The GPU route is roundoff-level against the numba route (P1, P1a, P1b): no ENGINE_VERSION entry; the device is recorded in the engine's `_meta` |
| G-D3 | CPU- and GPU-produced records in one dataset | Allowed |
| G-D4 | Where it is developed | Code and parity tests locally on the torch CPU device; CUDA parity and every timing on the NERSC A100s (the workstation A5000s have 1/32-1/64 FP64 rate and are in use) |
| G-D5 | Framework | torch FP64 (already in the generator env locally and on NERSC, 2.11.0+cu130; Perlmutter driver 580.196.11). The numba route stays the default and the CPU route |

## Steps

| step | what | where | gate |
|---|---|---|---|
| G1 | `core/gpu_kernels.py`: torch versions of `orbital_values` and `density_derivatives` behind `QTAIM_GEN_DEVICE`; parity tests on the torch CPU device | local | 1e-12 relative against numba |
| G2 | CUDA parity; block size and `GPU_MIN_POINTS`; host vs device time profile on the 10-job ladder (5-342 atoms) | NERSC, 1 A100, gpu_interactive | E on these kernels; whether the primitive build needs a fused CUDA kernel |
| G3 | MBIS map (`_mbis_map_blocks`) on the device, with a fixed summation order so a run is reproducible on one device | local, then NERSC | 0 selection flips on the 113-job set; differences within P1b |
| G4 | One GPU node (64 workers sharing 4 A100 through MPS) against one CPU node at 128 x 1, openac 440, full_set 1 | NERSC | go at 2x or more jobs per node-hour, no-go below 1x; in between the host-side profile decides |

## Design

- Switch: the environment variable `QTAIM_GEN_DEVICE` (a torch device, e.g. `cuda`), read by
  `charge_engine.gpu_device`; the runner sets it per worker, as it sets `NUMBA_NUM_THREADS`.
  Unset, nothing imports torch. Calls on fewer than `GPU_MIN_POINTS` points (the CP search's
  Newton steps and bond paths, mostly) stay on the numba route.
- Kernels: the same Morton-sorted blocks, bounding-box screening, exp cutoff and reductions as
  the numba route; primitive values, matrix products and per-point reductions on the device;
  results come back to the host as the numba route returns them, and the EDF core density is
  added on the host by the same numba kernel. Blocks are sized by points x primitives
  (`BLOCK_ELEMENTS`), so device memory per worker is bounded whatever the molecule.
- Not bitwise against numba: exp, the product order inside a primitive, the matrix products and
  the block size differ in the last digits. On one device and torch build the output is
  reproducible.
- Workers: each engine worker process calls the device in process; several workers share one
  A100 through CUDA MPS. No batching across jobs unless G2 shows host-side feeding limits the
  device.
- Tests run on the torch CPU device, so CI needs no GPU; `QTAIM_GEN_TEST_DEVICE=cuda` adds the
  same tests on a GPU.

## Results

G2, first A100 run (2026-12-28, NERSC job 64092134, gen0039_g shared QOS, one A100-SXM4-40GB,
code at 1e91e98, numba 0.68.0 at 1 thread on the GPU node's EPYC 7763, 42 min; records in
`data/engine_test_2026-12/gpu_pilot/nersc_64092134.txt` on the workstation):

- tests/test_gpu_kernels.py with `QTAIM_GEN_TEST_DEVICE=cuda`: 38 passed (the 1e-12 tolerance
  holds on CUDA).
- 12 openac jobs evenly spaced over the 440-job set's atom counts, 3 atom grids (75 x 434) each,
  numba route against the device route, one process on the GPU. Seconds per atom grid, numba /
  device / ratio (the ratio is E, the cores one A100 replaces on that pass):

  | job | atoms / primitives / occupied MOs | values (full_set 0 pass) | elf (full_set 1 pass) | hessian | elf pass: primitive build % / download % |
  |---|---|---|---|---|---|
  | PuNO5Cl3 TZVPD | 10 / 686 / 134 | 0.11 / 0.022 / 5 | 0.45 / 0.038 / 12 | 0.69 / 0.041 / 17 | 22 / 40 |
  | NpN6O18 TZVPP | 25 / 3913 / 281 | 0.73 / 0.054 / 14 | 2.57 / 0.095 / 27 | 3.70 / 0.128 / 29 | 39 / 23 |
  | CmC16N8S8 TZVP | 38 / 4745 / 431 | 0.71 / 0.064 / 11 | 2.39 / 0.108 / 22 | 3.30 / 0.125 / 26 | 33 / 28 |
  | CmC16N8S8 TZVPP | 38 / 4745 / 431 | 0.70 / 0.063 / 11 | 2.37 / 0.105 / 23 | 3.28 / 0.124 / 27 | 33 / 29 |
  | BkC28H32 TZVPP | 61 / 4373 / 297 | 0.81 / 0.059 / 14 | 2.79 / 0.101 / 28 | 3.97 / 0.135 / 29 | 39 / 23 |
  | AmC27N2H42I SVP | 73 / 3822 / 366 | 0.84 / 0.059 / 14 | 2.88 / 0.100 / 29 | 4.09 / 0.126 / 32 | 36 / 28 |
  | NpC27N2H42I TZVPP | 73 / 3822 / 364 | 0.81 / 0.058 / 14 | 2.82 / 0.098 / 29 | 3.97 / 0.123 / 32 | 36 / 28 |
  | NpSi6C33H63 TZVP | 103 / 5290 / 439 | 1.13 / 0.071 / 16 | 4.05 / 0.121 / 34 | 5.61 / 0.153 / 37 | 37 / 26 |
  | AmC58H52N2S4 TZVP | 118 / 6607 / 313 | 1.01 / 0.072 / 14 | 3.38 / 0.116 / 29 | 4.84 / 0.165 / 29 | 45 / 20 |
  | UC58H52N2S4 TZVPP | 118 / 7075 / 623 | 2.01 / 0.097 / 21 | 6.99 / 0.164 / 43 | 9.58 / 0.200 / 48 | 34 / 27 |
  | UC72H60N3P6Se6 SVP | 148 / 5686 / 899 | 2.03 / 0.102 / 20 | 7.26 / 0.157 / 46 | 9.73 / 0.163 / 60 | 28 / 38 |
  | UC84N3H114O9 SVP | 211 / 3410 / 743 | 0.72 / 0.074 / 10 | 2.57 / 0.109 / 24 | 3.52 / 0.099 / 36 | 24 / 45 |

  | pass | E: min / median / max | E from the summed times | largest relative difference | peak device memory |
  |---|---|---|---|---|
  | values | 5 / 14 / 21 | 14.6 | 4.9e-15 | 0.58 GB |
  | elf | 12 / 28 / 46 | 30.9 | 9.3e-15 | 0.87 GB |
  | hessian | 17 / 31 / 60 | 35.6 | 8.8e-15 | 1.23 GB |

- Block size (`BLOCK_ELEMENTS`, 3 jobs, 1 atom grid, `BLOCK_MAX` 65536), elf pass device seconds:
  2^20 0.064-0.244, 2^22 0.041-0.121, 2^24 0.038-0.111, 2^26 0.037-0.134; peak memory at 2^22
  0.6-0.8 GB, at 2^24 2.2-2.8 GB, at 2^26 2.4-8.9 GB. 2^22 stays: 2^24 is 7-15% faster for 3-4x
  the memory, which 16 workers per A100 cannot afford.
- Where the device route's time goes (elf pass): primitive build 22-45%, download to the host
  20-45%, the rest (matrix products, reductions, host-side screening) 30-40%.
- Reading [I]: E of about 30 on the full_set 1 pass is below the 56 that the 2.3 cap needs at
  f = 0.78; R = E / (32 f) is about 1.2 if the MBIS map reaches the same E. Two changes are worth
  about 2x on this kernel: (1) the download is mostly phi2 (points x MOs), which the full_set 1
  pass needs only for the Fukui frontier columns, and the full_set 0 pass only as phi2 products
  with the occupations: ask for the needed columns and reduce on the device; (2) one fused CUDA
  kernel for the primitive build. The matrix products are then the floor.

G1 (2026-12-28, local, torch 2.11.0 CPU device; no CUDA run yet):

- `core/gpu_kernels.py`: `orbital_values` and `density_derivatives` (every option of the numba
  functions, same keys and shapes). `charge_engine.gpu_device` / `gpu_meta`; the dispatch is the
  first lines of the two numba functions, so the surface engine, the MBIS charge-grid density,
  fuzzy_bond and the Fukui passes follow through `orbital_values`. `GPU_MIN_POINTS` 2048,
  `BLOCK_ELEMENTS` 2^22 (both to be tuned in G2). The MO coefficients are copied to the device
  once per array and freed with it (weak reference), so every atom grid of a job reuses them.
- The device is recorded when the switch is on: charge.json `_meta.device` (and so
  provenance `engines.charge_engine.device`), the qtaim.out metadata line, provenance
  `engines.surface_engine.device`: `{"device", "torch", "name" (CUDA)}`. With the switch off the
  metadata is unchanged.
- tests/test_gpu_kernels.py (21 tests): both functions in 7 option sets on the two fixtures
  within 1e-12 of each quantity's largest value (measured 1e-16 to 8e-16); 64-point blocks and a
  block no primitive reaches; the switch and its point threshold; the device copy's lifetime;
  charge_engine.run at full_set 0 through the switch within 1e-9. `QTAIM_GEN_TEST_DEVICE=cuda`
  repeats the kernel tests on a GPU.
- charge_engine.run at full_set 1 and cp_search.analyze, numba route vs device route, 5 jobs of
  4-17 atoms (`data/engine_test_2026-12/gpu_pilot/e2e_cmp.py`): hirshfeld, adch, cm5, becke, vdd
  within 2.3e-13 e; elf_fuzzy 1.1e-13; the fuzzy densities and spins 3.6e-14; mbis and
  mbis_fuzzy_density 7.1e-15 e and 3.6e-14 e; fuzzy_bond and ibsi_bond 5e-16; chelpg identical.
  One MBIS check fit took 645 instead of 560 cycles (Mg2+ cluster; P1b), same selection. CP sets,
  bond paths and positions identical (these searches stay below `GPU_MIN_POINTS`).
- The engine test suites (charge, QTAIM, surface, wiring, subprocess; 91 tests) pass with the
  switch off, unchanged, and also with `QTAIM_GEN_DEVICE=cpu` (their Multiwfn-reference
  tolerances hold on the device route).
- G2 tooling: `scripts/perf/gpu_kernel_bench.py` (per job and pass: numba and device seconds per
  atom grid, the device route's primitive-build and transfer shares, peak device memory,
  agreement), `gpu_bench_prep.py` (wavefunction from a raw job folder),
  `gpu_kernel_bench_nersc.slurm` (one shared A100: the tests on CUDA, then the benchmark and an
  optional block-size sweep).
- Open for G2: the primitive build is a chain of about 60 elementwise torch operations per block
  and is 70-85% of the device route's time on the CPU device; if it also leads on the A100, it
  becomes one fused CUDA kernel. Reductions the callers do on the host (phi2 products, Becke
  weights) are untouched.

G0, prototype (2026-12-28, local, torch CPU device, scratch script
`data/engine_test_2026-12/gpu_pilot/torch_derivs.py`): `density_derivatives` (Hessian path) on
75 x 434 atom grids against the numba route at 1 thread.

| job | atoms / primitives / occupied MOs | rho, largest pointwise relative difference (rho > 1e-10) | gradient, G, K, phi2: largest difference over the largest value |
|---|---|---|---|
| rmechdb_652 (doublet) | 4 / 307 / 59 | 1.0e-15 | 2.9e-16 to 7.4e-16 |
| XeCl4 (ECP + EDF) | 5 / 435 / 47 | 3.7e-15 | 3.2e-16 to 1.0e-15 |
| MOR22_Sm3Ir3 (multiplicity 10, g functions) | 33 / 1901 / 279 | 5.9e-15 | 4.3e-16 to 2.3e-15 |
