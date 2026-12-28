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
