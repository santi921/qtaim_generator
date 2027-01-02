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
| G-D6 | CUDA kernels (2026-12-28) | numba-cuda (`@cuda.jit`) for the kernels torch cannot express in one pass, starting with the MBIS map; kernels stay in Python next to the numba ones. CuPy RawKernel measured 27% faster on the map and needs no change to existing packages, but both clear what the node cap needs |
| G-D7 | Near-tied MBIS fixed points (2026-12-29) | Accepted as is. A default fit with two fixed points whose objectives differ by less than `MBIS_TIE_REL` can land on either, by machine as well as by route (PuNO5Cl3 spin 1 TPSS: 3.1e-4 e on Pu, numba on the NERSC EPYC against numba on the workstation and the device route). No change to the selection rule. 2026-12-29: the same holds for the fuzzy refit (NpN6O18 spin 2 WB97M-V TZVPP, mbis_fuzzy_density 9.4e-6 e), where the two fixed points come from a jump of the map at the `MBIS_DENCUT` cutoff (G3c results) |
| G-D8 | torch CPU device (2026-12-29) | Runs on one torch thread (`gpu_kernels._primitive_blocks`): its last digits depend on the thread count, which made a child process and an in-process run differ at 1e-16 |
| G-D9 | Order after G3b (2026-12-29) | The host remainder of the MBIS step (step G3c) before the fused primitive build: the cap 0.5 / (1 - f) binds, not the device term |
| G-D10 | MBIS check guess with a roundoff-sensitive end point (2027-01-01) | Accepted as is. A check guess that needs thousands of cycles can end at a different point on each machine and route, and the selection then differs when one of those end points has the largest objective (PuN3O11 spin 1 TPSSH X2C-SVP, sigma_x1.5 guess: selected on the NERSC EPYC with numba, Pu 2.362 e; left out or lower on the A100, and on the workstation with numba, torch on the CPU and the A5000, Pu 2.026 e; S3 results). Not a property of the device route: numba differs between the two machines. No change to the selection rule |

## Steps

| step | what | where | gate |
|---|---|---|---|
| G1 | `core/gpu_kernels.py`: torch versions of `orbital_values` and `density_derivatives` behind `QTAIM_GEN_DEVICE`; parity tests on the torch CPU device | local | 1e-12 relative against numba |
| G2 | CUDA parity; block size and `GPU_MIN_POINTS`; host vs device time profile on the 10-job ladder (5-342 atoms) | NERSC, 1 A100, gpu_interactive | E on these kernels; whether the primitive build needs a fused CUDA kernel |
| G3 | MBIS map (`_mbis_map_blocks`) on the device, with a fixed summation order so a run is reproducible on one device | local, then NERSC | 0 selection flips on the 113-job set; differences within P1b |
| G3b | Fused MBIS map (numba-cuda) in the repo, replacing the torch map; plan below | local (simulator, idle A5000 for correctness), then NERSC | E_m of 130 or more on the 12-job ladder; the G3 gate (0 selection flips, differences within P1b) |
| G3c | Host remainder of the MBIS step on the device route: layout build, objective, Jacobian, then by measurement the pair list and the Becke weights; plan below | local (simulator, idle A5000 for correctness), then NERSC | MBIS step on the 121-job set at 380 s or less (504 s now); 0 selection flips, charges within P1b |
| G3d | Fused primitive build: the primitive values and derivatives of a block in one numba-cuda kernel instead of about 60 torch operations; plan below | local (simulator, idle A5000 for correctness), then NERSC | elf pass at 55 cores or more per A100 on the 12-job ladder (41.5 now); values within the current tolerances |
| G4 | One GPU node (64 workers sharing 4 A100 through MPS) against one CPU node at 128 x 1, openac 440, full_set 1 | NERSC | go at 2x or more jobs per node-hour, no-go below 1x; in between the host-side profile decides |
| G5 | ESP kernel on the device (CHELPG's fit points): one numba-cuda kernel for `esp._esp_e_blocked`; plan below | local (simulator, idle A5000 for correctness), then NERSC | chelpg step at 10 s or less per job on the 110-job set (65 s now); CHELPG charges at roundoff level against the numba route; no new device-memory fallbacks |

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

## Fused MBIS map: integration plan (G3b, approved 2026-12-28)

The prototype (Results, "Fused MBIS map, prototype") moves into the repo behind the same switch.
Nothing changes with the switch off.

Code:

- New module `core/gpu_mbis.py`, imported only when the switch names a CUDA device (it imports
  `numba.cuda`, so the numba route and the torch CPU device never do). Module-level kernels
  `_share`, `_pieces`, `_atom_sums` (the prototype's three); `_MbisLayout`, the device copy of a
  pair list in both orders, cached per pair list and freed with it as `_MbisPairs` is now, the
  weights refreshed when the density changes; `mbis_map(tmpden, pairs, amp, sig, dmax, device)`
  with today's signature and return values.
- Tensors stay torch-owned (one memory pool per worker, the device string keeps its meaning);
  the kernels run on `cuda.as_cuda_array` views kept with the layout. A worker gets its GPU
  through `CUDA_VISIBLE_DEVICES`; a `QTAIM_GEN_DEVICE` index other than the current device is an
  error.
- Piece length: pieces of 64 pairs in groups of 64 pieces, whatever the job size (the two-level
  last sum removed the size dependence, see Results), so a job's bits depend only on its pair
  list.
- The layout's stable sort stays on the host (0.03-4.2 s once per pair list).
- `charge_engine._mbis_cycle` sends the map to `gpu_mbis` only for a CUDA device.
  `gpu_kernels.mbis_map` and `_MbisPairs` (the torch map, 6.2x) are removed: with
  `QTAIM_GEN_DEVICE=cpu` the MBIS map runs on the numba route. [Q1]
- The Jacobian (`_mbis_jac_blocks`) and the objective (`_mbis_logsum_all`) stay on the host; the
  end-to-end run below measures what they leave of the MBIS share.
- Provenance: `device_info` adds `"numba_cuda": version` for a CUDA device. No ENGINE_VERSION
  entry (G-D2).
- `pyproject.toml`: extra `gpu = ["torch", "numba-cuda[cu13]>=0.30", "cuda-bindings>=13.5,<14"]`
  (the last pin because pip accepts 13.2 and cuda-core then fails at import).

Tests:

- `tests/test_gpu_mbis.py`, no GPU needed: a subprocess with `NUMBA_ENABLE_CUDASIM=1` runs the
  three kernels on host arrays (10 x 170 grid, about 20,000 pairs; 0.6 s and 5.1e-15 against
  `_mbis_map_blocks` in a trial) for 3 plain iterations at 1e-11, two piece lengths, a repeated
  evaluation bit for bit. Skipped where numba-cuda is not installed. [Q3]
- With `QTAIM_GEN_TEST_DEVICE=cuda`: the map tests that exist for the torch map (12 plain
  iterations at 1e-11, bitwise repeat, weights swap, layout lifetime) on the fused route, and
  `charge_engine.run` at full_set 0 and 1 through the switch.
- The torch-map tests on the CPU device go with the torch map.
- Numba route: `charge_engine.run` JSON byte-identical to trunk (a34ac4b) at full_set 0 and 1
  with Fukui, as checked before; engine suites on the numba route and with `QTAIM_GEN_DEVICE=cpu`.

Validation, one A100 job (gen0039_g shared, overlay venv [Q2]):

- The tests on CUDA; `gpu_kernel_bench.py --passes none --mbis 8` on the 12-job ladder (gate:
  E_m of 130 or more from the summed times, every evaluation repeating bit for bit).
- `charge_engine.run` at full_set 1 on both routes for the G3 gate, which the torch map never
  ran: 0 MBIS selection flips and charges within P1b on the 113-job set (wavefunctions copied to
  NERSC scratch) or, if that is easier to stage, on the openac jobs already there.
- From the same run, the MBIS step's time split per job: map evaluations, Jacobian, objective,
  pair list, layout. That fixes how much of f_m = 0.42 the map is.

Order: (1) module, dispatch, tests, local checks; (2) bench option and the A100 job; (3) results
here. One commit per step, nothing pushed. After it: the fused primitive build (now the larger
device term, 0.36 / 41.5 against 0.42 / 141), then G4.

Answers (2026-12-28): [Q1] the torch MBIS map is removed; [Q2] NERSC stays on the overlay venv
(`gpu_pilot/venv_cuda`) until G4 decides; [Q3] numba-cuda 0.30.4 is in the local `generator` env
(cuda-bindings 13.5.1).

## MBIS step host remainder: plan (G3c, approved 2026-12-29)

What is left on the host in the MBIS step once the map is on the device (job 64109500, 121 jobs,
504 s): layout build 42 s, Jacobian 105 s, objective 44 s, pair list 14 s, and 157 s the run did
not split. A profile of the 103-atom ladder job on the workstation (results below) splits that
last part: the Becke weights on the MBIS grid are its largest host item (7.2 s of a 33.5 s
step), then the fuzzy integration's Hirshfeld-type weights (2.8 s); the rest of it is the
density on the MBIS grid, already a device pass.

Steps, each behind the existing `QTAIM_GEN_DEVICE` switch; the numba route is not touched:

| step | what | how | value class |
|---|---|---|---|
| H0 | Timing split | `gpu_e2e_check.py` also times, inside the MBIS step, the MBIS-grid density, the Becke weights and the fuzzy integration weights | none (script only) |
| H1 | Layout build | `gpu_mbis._layout`: one serial numba pass (counting sort by atom over the pairs in point order) in place of the stable argsort, the point-index repeat and the two gathers. Same arrays bit for bit | the map is unchanged, bitwise |
| H2 | Objective | `gpu_mbis.mbis_objective`: a `@cuda.jit` kernel, one thread per point, with the loop of `_mbis_logsum_all` (every atom, the dmax tests, the `MBIS_DENCUT` cut) writing w ln(rho0) per point; `_sums` adds each 4096-point block in point order and the host adds the blocks, the numba route's order. Dispatch in `charge_engine.mbis_objective`, CUDA devices only. The weights tensor is the layout's | roundoff (P1): about 1e-15 relative, against a tie band of 1e-8 |
| H3 | Jacobian | Prototype first (scratch, like the fused map), then `gpu_mbis.mbis_jac_blocks` with the outputs of `_mbis_jac_blocks` (`blocks`, `dg`). Per block of points a kernel, one thread per point, fills four dense row blocks over the live shells (f, d f, f / w, f h / w); the sums over points are then one matrix product per block, [f, d f]^T [f / w, f h / w], added in block order, and `dg` is the column sums. `_mbis_jacobian_matrix` reads the atom pairs it needs from the dense result (entries of atom pairs out of reach are exact zeros) and is otherwise unchanged; the sparse LU stays on the host | roundoff in J, which only steers the chord iteration: P1b (the cycle count already differs on 44 of 121 jobs) |
| H4 | Pair list | Count kernel, cumulative sum, fill kernel on the device, pairs downloaded so every host consumer is unchanged. Only if the A100 run after H1-H3 shows it above 5% of the MBIS step (3% now) | roundoff (P1) in the distances; a pair exactly at the cutoff can differ |
| H5 | Becke weights | `_becke` as a kernel, one thread per point (distances, nearest-first order, the 5 nearest as now, then the cut loop), returning one column for the MBIS grid and the full matrix for the main grid. Also serves the run's becke step (117 of 1548 s). Taken if H0's A100 numbers confirm it is the largest host item [Q1] | roundoff (P1); the cut is at `BECKE_TOL` 1e-14 |

Why these designs:

- Layout: measured on the workstation at 33 M pairs (103 atoms): argsort 1.69 s, gathers 0.45 s,
  repeat and counts 0.06 s; the counting sort 0.20 s with identical arrays; the upload of the
  five arrays (0.81 GB) 0.05 s. A stable sort on the device takes 0.02 s but needs 1.07 GB more
  at its peak (32 bytes per pair, 2.4 GB at 211 atoms against the map's 1.95 GB), which 16
  workers on one A100 cannot afford. So the sort stays on the host [Q2].
- Objective: no pair list and no reduction across threads except the last sum, so it is the
  map's `_share` kernel with a different inner loop.
- Jacobian: its sums are a scatter into (atom pair, shell pair) from every point, which has no
  fixed order on a GPU without a sort. Dense rows turn the scatter into a matrix product, whose
  order is fixed. Cost [I]: points x (2 n)^2 with n the live shells (153 for the 103-atom job,
  312 for the 211-atom one), 1.5e11 and 1.4e12 multiply-adds, under a second on an A100; one
  block of 4096 points holds 4 x 4096 x n doubles (20-40 MB). The numba loop skips the terms
  below the cut, so it does less arithmetic, but serially: 4.4 s at 103 atoms on the EPYC. The
  prototype checks the time, that a repeat is bit for bit, and the peak memory.
- A thread per (atom, piece) as in the map was ruled out for the Jacobian: each thread would
  need a partial per partner atom ([I] about 900 bytes per pair at the map's piece length,
  with 50 partner atoms).

Tests (no GPU needed unless noted):

- Layout: the arrays equal the argsort construction on both fixtures and on a pair list with
  empty points and an atom without pairs.
- Objective and Jacobian kernels under the numba-cuda simulator (the Jacobian's product in
  numpy) against `mbis_objective` and `_mbis_jac_blocks`: 1e-12 relative for the objective,
  1e-11 of the largest entry for `blocks` and `dg`, zeros where the numba route has no atom
  pair.
- With `QTAIM_GEN_TEST_DEVICE=cuda`: the same on the device, each repeated bit for bit, and
  `charge_engine.run` through the switch.
- Numba route: `charge_engine.run` JSON byte-identical to trunk (a34ac4b) at full_set 0 and 1
  with Fukui; the engine suites on the numba route and with `QTAIM_GEN_DEVICE=cpu`.

Validation, A100 jobs (gen0039_g shared, overlay venv):

- Job 1 (after H0-H2 and the Jacobian prototype): the tests on CUDA; objective and Jacobian
  per call on the 12-job ladder against numba at 1 thread (new `gpu_kernel_bench.py` modes);
  the Jacobian prototype's time, repeat and memory; `gpu_e2e_check.py` on the 121 jobs with the
  H0 split.
- Job 2 (after H3, and H4 / H5 if taken): the same checks on the final code.
- Gate: MBIS step on the 121-job set at 380 s or less on the device route (504 s now; [I]
  layout 42 to 6, objective 44 to 4, Jacobian 105 to 20 gives 343); 0 MBIS selection flips;
  mbis charges within P1b apart from the job of G-D7; every new kernel repeats bit for bit.

Order: H0 and H1; H2; the Jacobian prototype; job 1; H3; then H4 and H5 as the numbers say;
job 2; results here. One commit per step, nothing pushed. After it: the fused primitive build,
then G4.

Answers (2026-12-29): [Q1] the Becke weights (H5) are taken into this step if job 1 confirms
they are the largest host item; [Q2] the layout sort stays on the host (counting sort); [Q3]
the pair list (H4) only if it is above 5% of the step.

## Fused primitive build: plan (G3d, approved 2026-12-29: F0 only, then G4)

Where the derivative pass stands (job 64095411): one A100 replaces 41.5 cores on the elf pass
(density 25.2, hessian 34.9), and the primitive build is 42-55% of the device time. Per block
it is about 60 elementwise torch operations plus a power table, on blocks of 600-6000 points
(5 to 55 blocks per atom grid), so both the per-operation overhead and
the temporaries count.

Design:

- One `@cuda.jit` kernel, one thread per (point, primitive group) of a block. A group is the
  primitives of one centre and exponent (1 to 15 columns), so the thread takes one distance
  and one exp, then writes the group's columns of every row: the value, with derivatives the
  3 first and the 6 second derivatives. A group beyond `EXP_CUTOFF` writes zeros.
- The expressions are those of `charge_engine._primitive_block_derivs`, in its order (powers
  by repeated multiplication, f0, f1, f2 per axis, then the products), so the differences
  from the numba route are exp and multiply-add contraction only. Value class unchanged (P1;
  the tests' 1e-12).
- Output: one (rows, points, columns) tensor per block, from one buffer reused over the pass.
  The matrix products and reductions after it (`orbital_values`, `orbital_products`,
  `density_derivatives`) are unchanged.
- A new module `core/gpu_primitives.py` holds the kernel; `gpu_kernels._primitive_blocks` uses
  it for CUDA devices only. The torch `_primitives` stays for the CPU device, which the local
  tests run on.
- Block size: with the temporaries gone a block needs rows x 8 bytes per element (elf 0.13 GB,
  hessian 0.34 GB at 2^22 elements), so `BLOCK_ELEMENTS` is swept again (2^22, 2^23, 2^24).
  Larger blocks cut the per-block host work and launches but screen less tightly.

Steps:

| step | what | where |
|---|---|---|
| F0 | Prototype (scratch): the kernel swapped into `_primitive_blocks`; the three passes on the 12-job ladder against numba at 1 thread and against the torch build; agreement, bitwise repeat, peak memory, the block-size sweep, and the per-block split (host screening, kernel, products) | simulator locally, then one A100 job |
| F1 | Go or no-go on F0: integrate only if the elf pass gains 1.3x or more (55 cores per A100 from the summed times) | - |
| F2 | `core/gpu_primitives.py`, the dispatch, the block size F0 picked | local |
| F3 | Validation job: tests on CUDA, the bench's three passes, `gpu_e2e_check.py` on the 121 jobs | one A100 job |

Tests:

- The kernel under the simulator against `_primitive_block_derivs` for the three derivative
  levels on blocks of both fixtures, a cut-off group included: within 1e-13 of the largest
  value per row.
- tests/test_gpu_kernels.py unchanged: it covers the torch build on the CPU device and, with
  `QTAIM_GEN_TEST_DEVICE=cuda`, the new build through the same 1e-12 checks.
- Numba route byte-identical to trunk; engine suites on the numba route and with
  `QTAIM_GEN_DEVICE=cpu`.

Gate (F3): elf pass at 55 cores or more per A100 from the summed times; every pass within the
tests' 1e-12; peak device memory no higher than now (1.39 GB elf, 1.79 GB hessian); 0 MBIS
selection flips and the accepted difference classes on the 121 jobs.

What it buys [I]: if the kernel takes the primitive build from about half of the pass to a
tenth, the elf pass goes to 60-70 cores per A100 and the device term of
R = min(0.5 / (1 - f), 1 / (32 (f_d / E_d + f_m / E_m))) from 2.7 to 3.5-3.9 CPU nodes. The
cap, 1.8-2.1, is still the smaller term, so by this model R does not move: the gain is device
headroom (at the cap the A100s would be about 55% busy instead of 75%), which matters only if
16 workers sharing an A100 through MPS cost more than the model assumes. G4 measures that.

One commit per step, nothing pushed.

Answers (2026-12-29): [Q1] (b): F0 only, then G4; F2 and F3 only if G4 shows the node
device-bound. [Q2] The torch primitive build stays for the CPU device.

## Node-level run: plan (G4, approved 2026-12-29)

Question: how many jobs per node-hour a Perlmutter GPU node (64 cores, 4 A100) gives against
a CPU node (128 cores) on the same jobs with the same code, and what binds it. Nothing about
16 workers sharing one A100 has been measured yet: every E above is one process on one GPU.

What exists: `scripts/perf/throughput_nersc.slurm` (one node, `full_runner_parsl_alcf
--type_runner local`, workers x threads mixes, RSS sampler), `summarize_throughput.py`,
`compare_trees.py`; the openac 440 list (`actinide_test/sample.txt`). The installed Parsl
(2026.09.28) places several workers on one GPU when `available_accelerators` is larger than
the GPU count (contiguous blocks of workers per GPU, `CUDA_VISIBLE_DEVICES` per worker).

Code and scripts:

| item | what |
|---|---|
| N1 | Runner: `--device` (the `QTAIM_GEN_DEVICE` value) for `--type_runner local`; `parsl_configs.local_process_config` passes it in the workers' environment and sets `available_accelerators` to the worker count, so the workers are spread over the node's GPUs in equal blocks |
| N2 | Device memory between jobs: a worker releases torch's cached device memory after each folder (`torch.cuda.empty_cache()`), so 16 processes do not each hold their largest job's pool |
| N3 | Out of device memory: caught in the dispatch of each device call, which then runs on the numba route (same values within the accepted classes) and counts it in `_meta.device` [Q2] |
| N4 | `throughput_nersc.slurm`: a GPU variant (`-C gpu`, `-A gen0039_g`, MPS started in the job, mixes 64 x 1 and 32 x 1 on a whole node, 16 x 1 on a quarter node) and a sampler of GPU utilisation and memory every 15 s next to the RSS sampler |
| N5 | `summarize_throughput.py`: GPU utilisation and device memory from the sampler; per-step seconds per job from timings.json, so the host steps that bind are named |

Runs:

| run | where | what it answers |
|---|---|---|
| S1 | workstation (an idle A5000; no MPS) | N1-N3 work: a few local jobs with 2-4 workers on one GPU; outputs against the numba-route tree with `compare_trees.py` |
| S2 | NERSC shared QOS: 1 A100, 16 physical cores, 16 workers through MPS; the first 110 jobs of the list, full_set 1 | whether 16 workers share an A100: jobs per hour (x 4 for a node), GPU utilisation, device memory per worker, failures; the same without MPS as a control |
| S3 | NERSC, one whole GPU node (64 x 1, 4 A100, MPS) and one whole CPU node (128 x 1, numba route) at the same commit; openac 440, full_set 1 | the gate |

Measured in S2 and S3: jobs per node-hour over the run and in the steady state, seconds per
job by step, GPU utilisation, device memory, fallbacks and failures; the GPU tree against the
CPU tree with `compare_trees.py` (differences within the accepted classes, MBIS selection
flips counted).

Gate (as in the steps table): go at 2x or more jobs per node-hour than the CPU node, no-go
below 1x; in between the per-step profile decides what to move next (and whether F2, the
fused primitive build, is worth taking).

Cost: S2 two quarter-node jobs of about an hour; S3 one GPU node and one CPU node for up to
3 h each (the CPU run on m4292).

Order: N1-N3 and S1; N4, N5 and S2; then S3 only if S2 shows the sharing works. One commit per
step, nothing pushed.

Answers (2026-12-29): [Q1] the CPU reference is run fresh in S3, same commit, day and list;
[Q2] a device call that runs out of device memory falls back to the numba route; [Q3] S2
before S3.

## Device memory per worker: plan (G4 follow-up, approved 2026-12-30)

Why: in S2 (Results) 16 workers fill the A100's 40 GB, 13-16 of 110 jobs run out of device
memory, and those jobs take 41-42% of all job seconds. A worker holds torch's pool at its
high-water mark until the end of the folder (1.4 GB at 25 atoms, 3.6 GB at 103 atoms) while
0.02-1.0 GB of it is live, and one out-of-memory puts that function on the numba route for
the rest of the folder.

| item | what |
|---|---|
| M1 | Give the pool back at the end of each device step, not only at the end of the folder: after the derivative passes (QTAIM engine and charge engine), after the Becke and orbital passes, and after the MBIS step, where the cached MBIS layout is dropped as well. Between steps a worker then holds its CUDA context (0.23 GB measured on the A5000) and nothing else |
| M2 | Out of memory: release the worker's own pool and try the call once more before the numba route; the fallback then holds for that call (per atom grid for the passes), and only for the MBIS fit's functions until the end of the MBIS step. Counted in provenance as now |
| M3 | `throughput_nersc_gpu.slurm`: the sampler also logs device memory per process, so the next run shows what a worker holds |

Check: the numba route byte-identical to trunk; the GPU test files on the simulator and on the
A5000; the two memory profiles of S2 again (held memory between steps down to the context).
Then S2 once more (one quarter-node job, MPS on, the same 110 jobs): no fallbacks expected,
and the run's job seconds against the 39,241 s estimate. S3 after that.

Not in this plan: the fused primitive build (F2), which halves the derivative pass's peak
(0.34 / 0.69 GB against 0.72 / 1.23 GB) and stays a G4 outcome.

## ESP kernel on the device: plan (G5, approved 2027-01-01)

Why: after G4 the GPU node is core-bound (GPU utilisation 60%). A job outside the first wave
takes 240 s there, 57 s of it in chelpg, and 99% of chelpg is the electronic ESP at the fit
points (`esp.electrostatic_potential` -> `_esp_e_blocked`; the fit itself is 0.015 of 1.9 s
in a 15-atom job). With chelpg off the cores a job is about 183 s: [I] 955 -> about 1,260
jobs per hour for the node, if nothing else changes.

What the kernel is (core/esp.py): `esp_pairs` builds, once per job on the host, the screened
pairs of primitive groups (exponent sum, centre, prefactor, highest Hermite order N = 0-10,
density-weighted Hermite coefficients D). `_esp_e_blocked` then sums, per point, over every
pair: the Boys function F_0..F_N (asymptotic form where T is large, else an 8-term Taylor
expansion from a table and downward recursion), and the contraction of D with the Hermite
Coulomb integrals (written out for N <= 2, generated straight-line code for N = 3-6,
`core/esp_contract.py`, the recursion for N = 7-10). Each point's sum runs over the pairs in
list order, whatever the blocking.

Grounding (workstation, 1 thread, scratch `esp/ground.py`):

| job | CHELPG points | pairs | host s | ns per pair-point | pairs of order 7-10: % of pairs / of host time | pair-points on the asymptotic branch |
|---|---|---|---|---|---|---|
| PuN3O11 SVP, 15 atoms | 11,420 | 21,186 | 0.9 | 3.6 | 0.4 / 12 | 95.1% |
| NpN6O18 TZVPP, 25 atoms | 15,216 | 81,841 | 4.2 | 3.4 | 0.3 / 7 | 96.0% |
| NpSi6C33H63 TZVP, 103 atoms | 44,233 | 369,033 | 44.1 | 2.7 | 0.1 / 3 | 96.5% |

Orders 3-6 hold 42-54% of the host time, orders 0-2 34-56%.

Prototype (scratch `esp_proto.py`, done 2027-01-01 on the idle A5000, correctness only):
one thread per point, the pairs in list order inside the thread, so a point's sum has the
host's order and a run repeats bit for bit. The Boys function and orders 0-2 are the host's
arithmetic. Orders 3-10 use the closed form of the recursion,
R^0_tuv = sum_ijk a(t,i) a(u,j) a(v,k) X^(t-2i) Y^(u-2j) Z^(v-2k) G_(t+u+v-i-j-k) with
G_m = (-2p)^m F_m and a(t,i) = t! / (2^i i! (t-2i)!), whose per-thread state is three small
tables (the recursion needs 1,001 values per thread at order 10).

| job | largest difference from the host, relative to the largest ESP | repeat | CHELPG charges, device ESP against host ESP | fit condition number | torch pool / process |
|---|---|---|---|---|---|
| 15 atoms | 7.0e-16 | identical | 1.4e-12 e | 3.5e5 | 4 / 288 MiB |
| 25 atoms | 6.1e-16 | identical | 3.5e-12 e | 5.9e5 | 13 / 290 MiB |
| 103 atoms | 8.8e-16 | identical | 2.0e-11 e | 4.9e6 | 45 / 312 MiB |

On the A5000 the kernel already replaces 4.3, 5.7 and 6.2 cores; orders 3-6 are its slow part
there (3-6 cores against 6-13 for the other orders, 61-72% of the device time). The A5000 is
not a timing reference (G-D4).

| item | what |
|---|---|
| E1 | The prototype on an A100: the 12-job ladder, cores replaced per job and by Hermite order, device memory, threads per block |
| E2 | Only if orders 3-6 bind on the A100: their contraction as generated straight-line device functions (`scripts/gen_esp_contract.py` gains a scalar target next to the host one); the closed form stays for orders 7-10 |
| E3 | `core/gpu_esp.py`: the kernel and `esp_e_points(pts, pairs, device)`, points in chunks. `esp.electrostatic_potential` gains a `device` argument and sends the exact-Boys sum through `gpu_kernels.on_device` (out of device memory: the numba route, as for the other calls); `chelpg.chelpg` passes `gpu_device(len(pts))`. The QTAIM engine's ESP at critical points and the level-2 surface ESP do not pass it and stay on the host. `gpu_step_done()` after chelpg |
| E4 | `tests/test_gpu_esp.py`: the kernel under the simulator against `_esp_e_blocked` on the fixtures and on a pair set that reaches every order up to 10, the closed form against the recursion, the dispatch and the fallback; the same on a GPU with `QTAIM_GEN_TEST_DEVICE=cuda` |
| E5 | Validation: the numba route byte-identical to trunk; tests on the A5000; then one quarter-node run on the 110 jobs of S2 (chelpg seconds, CHELPG charges against the numba-route tree, device memory per worker, fallbacks), and the whole node only if that shows the gain |

Value class: CHELPG charges are identical between the GPU and CPU trees today (chelpg is on
the host in both). With the kernel they differ at roundoff level, amplified by the fit
(1.4e-12 to 2.0e-11 e above): class P1 under G-D2, no ENGINE_VERSION entry [Q1].

Branch: `perf/gpu-esp`, stacked on `perf/gpu-pilot` (PR open), so the pilot PR stays as
reviewed [Q2].

Cost: E1 one A100 in the shared QOS for about 20 min; E5 one quarter-node job of about 40 min,
then possibly one whole GPU node for about 1 h (gen0039_g).

Not in this plan: the run's main-grid Becke weights (20 s), file work on node-local storage,
the start-up of the first wave.

Answers (2027-01-01): [Q1] CHELPG charges at roundoff level against the numba route are
accepted under G-D2, no ENGINE_VERSION entry; [Q2] the work is on `perf/gpu-esp`, stacked on
`perf/gpu-pilot`.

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

Second A100 run (2026-12-28, NERSC job 64095411, same node type, QOS and 12 jobs as 64092134,
code at 55c50f5, 24 min; records in `data/engine_test_2026-12/gpu_pilot/nersc_64095411.txt`):

- tests/test_gpu_kernels.py on CUDA: 57 passed, the MBIS map's bit-for-bit repeat included.
- Grid passes through the switch, as `charge_engine.run` now calls them (4 Fukui columns), numba
  at 1 thread / device / ratio, seconds per atom grid; device seconds before -> after the
  download removal:

  | job | atoms | density pass (full_set 0) | elf pass (full_set 1) | density pass device s | elf pass device s |
  |---|---|---|---|---|---|
  | PuNO5Cl3 TZVPD | 10 | 0.12 / 0.014 / 9 | 0.44 / 0.030 / 15 | 0.022 -> 0.014 | 0.038 -> 0.030 |
  | NpN6O18 TZVPP | 25 | 0.75 / 0.036 / 21 | 2.55 / 0.077 / 33 | 0.054 -> 0.036 | 0.095 -> 0.077 |
  | CmC16N8S8 TZVP | 38 | 0.74 / 0.038 / 19 | 2.37 / 0.079 / 30 | 0.064 -> 0.038 | 0.108 -> 0.079 |
  | CmC16N8S8 TZVPP | 38 | 0.73 / 0.038 / 19 | 2.35 / 0.078 / 30 | 0.063 -> 0.038 | 0.105 -> 0.078 |
  | BkC28H32 TZVPP | 61 | 0.84 / 0.039 / 21 | 2.80 / 0.081 / 34 | 0.059 -> 0.039 | 0.101 -> 0.081 |
  | AmC27N2H42I SVP | 73 | 0.87 / 0.036 / 24 | 2.88 / 0.076 / 38 | 0.059 -> 0.036 | 0.100 -> 0.076 |
  | NpC27N2H42I TZVPP | 73 | 0.85 / 0.037 / 23 | 2.82 / 0.074 / 38 | 0.058 -> 0.037 | 0.098 -> 0.074 |
  | NpSi6C33H63 TZVP | 103 | 1.17 / 0.045 / 26 | 4.01 / 0.092 / 44 | 0.071 -> 0.045 | 0.121 -> 0.092 |
  | AmC58H52N2S4 TZVP | 118 | 1.05 / 0.055 / 19 | 3.37 / 0.097 / 35 | 0.072 -> 0.055 | 0.116 -> 0.097 |
  | UC58H52N2S4 TZVPP | 118 | 2.06 / 0.059 / 35 | 7.01 / 0.125 / 56 | 0.097 -> 0.059 | 0.164 -> 0.125 |
  | UC72H60N3P6Se6 SVP | 148 | 2.10 / 0.048 / 43 | 7.21 / 0.101 / 71 | 0.102 -> 0.048 | 0.157 -> 0.101 |
  | UC84N3H114O9 SVP | 211 | 0.77 / 0.032 / 24 | 2.54 / 0.064 / 40 | 0.074 -> 0.032 | 0.109 -> 0.064 |

  | pass | E: min / median / max | E from the summed times (first run) | primitive build % | download % | peak device memory |
  |---|---|---|---|---|---|
  | density | 9 / 22 / 44 | 25.2 (values: 14.6) | 34-55 | 2-6 | 1.13 GB |
  | elf | 15 / 36 / 72 | 41.5 (30.9) | 42-55 | 2-12 | 1.39 GB |
  | hessian | 17 / 31 / 60 | 34.9 (35.6) | 38-56 | 2-10 | 1.79 GB |

  The primitive build is now about half of the device time; agreement within 2.6e-13 relative
  (the density and elf passes now compare phi2 columns and products of 1e4-size values).
- MBIS map at 55c50f5 (charge grid, 5 evaluations per job): slower than one core.

  | job | atoms | pairs (million) | numba s / device s / ratio | peak device memory |
  |---|---|---|---|---|
  | PuNO5Cl3 TZVPD | 10 | 1.1 | 0.068 / 0.077 / 0.9 | 0.25 GB |
  | NpN6O18 TZVPP | 25 | 3.5 | 0.074 / 0.165 / 0.4 | 0.74 GB |
  | CmC16N8S8 TZVP | 38 | 9.1 | 0.196 / 0.328 / 0.6 | 1.14 GB |
  | BkC28H32 TZVPP | 61 | 19.7 | 0.365 / 0.489 / 0.7 | 1.30 GB |
  | AmC27N2H42I SVP | 73 | 23.8 | 0.442 / 0.616 / 0.7 | 1.36 GB |
  | NpSi6C33H63 TZVP | 103 | 33.3 | 0.636 / 0.835 / 0.8 | 1.52 GB |
  | UC58H52N2S4 TZVPP | 118 | 36.1 | 0.670 / 0.841 / 0.8 | 1.58 GB |
  | UC72H60N3P6Se6 SVP | 148 | 47.4 | 0.886 / 1.136 / 0.8 | 1.76 GB |
  | UC84N3H114O9 SVP | 211 | 76.5 | 1.379 / 1.655 / 0.8 | 2.19 GB |

  Every evaluation repeated bit for bit on the A100; agreement with numba within 3.3e-13 of the
  largest value. The device time is about 0.09 s per chunk whatever the chunk holds: [I]
  `segment_reduce` sums a segment in one device thread, and an atom's segment was as long as the
  chunk's points. Changed at 4fe75b1 (partial sums of `MBIS_SEGMENT` = 128 pairs, then a second
  level; one gather per pair).

- MBIS map at 4fe75b1 (NERSC job 64096532, the same 12 jobs, 8 evaluations each, 12 min;
  `nersc_64096532.txt`): 6.0-6.4x one core on the 11 jobs of 25 atoms and more (10.8x at 10
  atoms), 6.2x from the summed times; 3.0 ns per pair on the device against 18.5 ns on one
  core; e.g. 73 atoms 0.443 -> 0.072 s, 211 atoms 1.385 -> 0.230 s per evaluation. Repeats
  bit for bit; within 8.1e-15 of the numba map; peak device memory 0.5-3.0 GB.
- Reading [I]. With E_d and E_m the cores one A100 replaces on the derivative pass and on the
  MBIS map, a GPU node gives R = min(0.5 / (1 - f), 1 / (32 (f_d / E_d + f_m / E_m))) CPU nodes.
  openac shares: f_d = 0.36, f_m = 0.42.

  | derivative pass E_d | MBIS map E_m | MBIS on | R |
  |---|---|---|---|
  | 41.5 (measured) | - | the node's 64 cores | 0.78 (core-bound) |
  | 41.5 (measured) | 6.2 (measured) | the A100s | 0.41 (A100-bound) |
  | 41.5 (measured) | 6.2 (measured) | A100s for a third of the MBIS work, cores for the rest | 1.0 |
  | 41.5 | 82 | the A100s | 2.3 (the cap) |
  | 80 | 50 | the A100s | 2.3 (the cap) |

  The torch route as it stands makes a GPU node worth 0.8-1.0 CPU nodes on openac. The MBIS map
  is the limit: its numba kernel skips terms by the cutoffs and costs 3 ns per shell term, and
  the torch version is about 20 passes over points x shells arrays, bound by memory traffic. A
  fused CUDA kernel (one pass: exp, share and the partial sums per pair) is the way to an E_m of
  50 or more; the same holds for the primitive build, half of the derivative pass. Both need a
  way to write CUDA kernels (a new dependency), which is the next decision.

G5, E5: quarter node with the ESP kernel (2027-01-01, NERSC job 64348920, gen0039_g shared
QOS, 16 workers x 1 thread and one A100-SXM4-40GB through MPS, node nid003709, code at
5853307, the 110 jobs of S2, full_set 1, 47 min with the kernel benchmark; records
`64348920.g5q.jobs.json`, `64348920.g5q.gpu.log`, `64348920.g5q.gpu_apps.log`,
`64348920.g5q_vs_g4q2.txt`, `64348920.esp_bench.txt` in
`data/engine_test_2026-12/gpu_pilot/`). "Before" is the S2 rerun (job 64235154, code at
6af7cd4, node nid002232, 2026-12-30):

- The chelpg gate is met: 65.3 -> 3.7 s per job (ESP 3.1 s with the pair build, at most
  11.2 s; fit 0.5 s; points 0.2 s). The job gains less than the step: 269.9 -> 250.3 s.

  | | before | now |
  |---|---|---|
  | jobs per hour, whole run / steady state | 175.6 / 230.3 | 175.9 / 259.8 |
  | s per job, mean / median / p90 | 269.9 / 224.7 / 476.9 | 250.3 / 217.3 / 395.1 |
  | job seconds, 110 jobs | 29,688 s | 27,537 s |
  | first job starts after | 183 s | 353 s |
  | jobs with an out-of-memory fallback | 2 | 6 |
  | GPU utilisation, steady state | 61.5% | 65.7% |
  | device memory in use, mean / samples at 38 GB or more | 21.1 GB / 3 of 146 | 22.2 GB / 5 of 145 |
  | device memory per worker process, mean / largest | 1.49 / 5.46 GB | 1.78 / 5.03 GB |

- Where the other 42 s went, the 102 jobs with no fallback in either run, mean s per job
  before -> now: chelpg 60.8 -> 3.6; QTAIM engine 45.7 -> 53.3, surface engine 27.9 -> 33.8,
  derivative pass 23.2 -> 28.1, MBIS charge fit 10.1 -> 12.2, fuzzy_bond 12.7 -> 14.8 (the
  steps that use the device, 17-21% slower); outside the timed steps 14.8 -> 24.1, convert
  10.2 -> 11.8, ORCA parse 7.8 -> 8.9 (file work); Becke 17.7 -> 17.7, IBSI 8.9 -> 8.7,
  Hirshfeld 3.8 -> 3.8 (host only, unchanged). The cause is not established. [I] Either the
  node and day (this run's start-up to the first job also took 170 s longer, and the S2 pair
  of 2026-12-29 and 2026-12-30 differed the same way in the same steps), or the workers
  sharing the card: with chelpg gone a worker spends a larger part of a job in device steps.
  A control with the old code on the same node would separate them.
- Device memory: a worker holds more on average because its low-memory phase (chelpg, 24% of
  a job before) is gone, not because the kernel holds much (torch's pool 82 MiB at most in
  the benchmark below). The fallbacks: 5 `density_derivatives` in the QTAIM engine and 1
  `orbital_values` in the charge engine; 3 in the first wave, 2 in the second (the workers
  are still in step: the 17th job starts 706 s into the run, and two jobs that start at 709
  and 710 s fall back), 1 later.
- Values against the S2 rerun's tree (`compare_trees.py`, `perjob_diff.py`): CHELPG charges
  differ in every job, median 2.1e-12 e, at most 8.6e-12 e (fit condition numbers up to
  6.2e6); every other charge, fuzzy and bond value is identical (one fuzzy_bond value at
  4.4e-16), QTAIM at 1.0e-10 abs in one key. The device route's MBIS repeats bit for bit
  between the two runs.
- Against the CPU node on the same 110 jobs (1,505.8 s per job): a worker is 6.0x a CPU-node
  worker (5.6x before). [I] Node against node, 4 x the quarter node: steady state 1,039
  against 303.5 jobs per hour = 3.4x (3.0x before); by job seconds 3.0x (2.8x before).
- The repo kernel on the A100 (12-job ladder, after the throughput run, no MPS): host 598.3 s,
  device 6.51 s, 92 cores replaced (41-114 by job; 23.7 with the prototype). By order: 0-2
  86, 3-6 133 (11 with the closed form), 7-10 23 (the closed form, 7% of the device time).
  Largest difference from the host 2.5e-15 of the largest ESP; repeats bit for bit; first
  call 1.0 s (the kernel came from the disk cache); memory as the prototype (torch's pool at
  most 82 MiB, process 576-706 MiB).

G5, E1-E4: the ESP kernel (2027-01-01; NERSC job 64346873, gen0039_g shared QOS, one
A100-SXM4-40GB, code at 6af7cd4 with the scratch prototype, 26 min; local checks on the
workstation, A5000 for correctness only; records `64346873.esp_proto.txt`,
`64346873.esp_proto.threads.txt`, `esp_proto.py`, `esp_bench.py` in
`data/engine_test_2026-12/gpu_pilot/`):

- E1, the prototype on the A100 (closed form for orders 3-10), the 12-job ladder, host at 1
  thread on the node's EPYC 7763 (timed on 4,096 points in whole blocks spread over the grid):

  | job | atoms | fit points | pairs | host s | device s | cores replaced | pair build s (host) |
  |---|---|---|---|---|---|---|---|
  | PuNO5Cl3 TZVPD | 10 | 9,107 | 18,352 | 1.0 | 0.12 | 9 | 0.24 |
  | NpN6O18 TZVPP | 25 | 15,216 | 81,841 | 6.7 | 0.69 | 10 | 0.36 |
  | CmC16N8S8 TZVP | 38 | 23,338 | 172,541 | 19.7 | 1.21 | 16 | 0.67 |
  | CmC16N8S8 TZVPP | 38 | 22,247 | 177,146 | 19.1 | 1.25 | 15 | 0.66 |
  | BkC28H32 TZVPP | 61 | 26,159 | 198,730 | 23.2 | 1.18 | 20 | 0.51 |
  | AmC27N2H42I SVP | 73 | 30,994 | 123,424 | 13.6 | 0.62 | 22 | 0.40 |
  | NpC27N2H42I TZVPP | 73 | 30,683 | 124,281 | 13.9 | 0.63 | 22 | 0.39 |
  | NpSi6C33H63 TZVP | 103 | 44,233 | 369,033 | 64.6 | 2.89 | 22 | 0.88 |
  | AmC58H52N2S4 TZVP | 118 | 52,592 | 595,532 | 123.4 | 4.95 | 25 | 1.14 |
  | UC58H52N2S4 TZVPP | 118 | 53,130 | 649,178 | 138.3 | 5.67 | 24 | 2.01 |
  | UC72H60N3P6Se6 SVP | 148 | 68,529 | 384,290 | 80.7 | 3.27 | 25 | 1.59 |
  | UC84N3H114O9 SVP | 211 | 72,753 | 485,682 | 90.7 | 2.63 | 34 | 0.64 |

  Summed: host 594.9 s, device 25.1 s (23.7 cores replaced), and the pair build, which
  stays on the host, 9.5 s, so the ESP of chelpg goes from 604 s to 35 s on these jobs.
  Largest difference from the host 2.5e-15 of the largest ESP; every repeat bit for bit.
  torch's pool at most 82 MiB; the process 576-706 MiB over the 12 jobs (no release between
  them). First call, with the kernel's compilation, 8.4 s.

  | Hermite order | % of host time | % of device time | cores replaced |
  |---|---|---|---|
  | 0-2 | 59 | 16 | 86 |
  | 3-6 | 39 | 82 | 11 (5-13 by job) |
  | 7-10 | 2 | 2 | 20 |

  Threads per block (3 jobs, device s): 32, 64 and 128 the same within 2% apart from the
  smallest job (0.12-0.14 s), 256 12-22% slower, 512 39% slower on the largest job. 128 stays.
- E2, taken: orders 3-6 bind on the A100. `scripts/gen_esp_contract.py` also writes
  `core/gpu_esp_contract.py`, the host's straight-line statements for one point as device
  functions; the closed form stays for orders 7-10. On the A5000 the device time of orders
  3-6 falls 1.5-2.2x and the kernel's 1.6x (0.238 -> 0.153 s at 15 atoms, 0.880 -> 0.550 s
  at 25 atoms); the process holds the same memory (288-290 MiB). The kernel now takes 11 s
  to compile, so it is cached on disk (`cache=True`: 0.5 s in the next process). Its A100
  numbers come with E5.
- E3: `core/gpu_esp.py` (`esp_e_points`, a launch per 65,536 points);
  `esp.electrostatic_potential(..., device=)` sends the exact-Boys electronic part through
  `gpu_kernels.on_device` for a CUDA device, `chelpg.chelpg` passes
  `charge_engine.gpu_device(len(pts))`, `charge_engine.run` releases the device memory after
  chelpg. The QTAIM engine's and the surface engine's ESP calls are unchanged.
- E4: `tests/test_gpu_esp.py`. Without a GPU: the kernel under the simulator against
  `_esp_e_blocked` within 1e-12 of the largest value (random pairs of every order 0-10 at
  points on both Boys branches, repeated bit for bit; a fixture's pairs of each order at some
  of its fit points), the switch (no device call off CUDA, in the other Boys modes or without
  the argument), the out-of-memory fallback (the numba route's values, counted). On a GPU:
  all of a fixture's pairs at all its fit points, in one and in several launches; every
  order; chelpg on the device within 1e-10 e with the same fit points and condition number.
- Checks (workstation): `charge_engine.run` on the numba route byte-identical to trunk;
  `tests/test_gpu_esp.py` on the A5000 8 passed; the engine suites with the three GPU test
  files on the numba route 157 passed, 8 skipped; in a copy of the CI environment (no torch,
  no parsl) the new file skips and test_esp, test_chelpg pass. `charge_engine.run` at
  full_set 1 on PuN3O11 SVP, device route against numba route: chelpg 1.4e-12 e, every other
  key at the levels of G4.
- E5 submitted: job 64348920 (quarter node, shared QOS, 16 workers on one A100 through MPS,
  the 110 jobs of S2, code at 5853307, tree `actinide_test/g5q_16x1`; then the repo kernel on
  the ladder, `esp_bench.py`). Reference: the S2 rerun, tree `actinide_test/g4q2_16x1`.

G4, S3: the gate (2026-12-30, NERSC job 64240119, gen0039_g regular QOS, one whole GPU node
nid001845, 64 workers x 1 thread on 64 physical cores and 4 A100-SXM4-40GB through MPS, code
at 6af7cd4, openac 440, full_set 1, 53 min; against the CPU node of job 64168426, 128 x 1,
numba route, code at 255a62e; records `64240119.s3.jobs.json`, `64240119.s3.gpu.log`,
`64240119.s3.gpu_apps.log`, `64240119.s3_vs_cpu.txt`, `analyze_s3.py`, `perjob_diff.py`,
`flip_PuN3O11/` in `data/engine_test_2026-12/gpu_pilot/`):

- Go: the GPU node is 2.6x to 3.0x the CPU node in jobs per node-hour on every measure (gate
  2x). 440 of 440 folders on both.

  | | GPU node | CPU node | ratio |
  |---|---|---|---|
  | run wall | 2,788 s | 7,673 s | |
  | jobs per hour, steady state | 911.5 | 303.5 | 3.00 |
  | jobs per hour, whole run | 568.1 | 206.5 | 2.75 |
  | s per job, mean / median / p90 | 292.4 / 190.9 / 587.7 | 1,489.6 / 1,288.3 / 2,968.9 | |
  | jobs per hour from the job seconds (workers x 3600 / mean s) | 788 | 309 | 2.55 |
  | the same for the 264 jobs outside both first waves (241.3 / 1,366.9 s) | 955 | 337 | 2.83 |
  | largest worker RSS / node RSS | 3.72 / 92.6 GB | 2.09 / 99.6 GB | |

  A GPU-route worker is 5.1x a CPU-node worker by job seconds (5.7x outside the first waves).
- The first job of each worker is what separates the measures. The 64 first-wave jobs take
  599.6 s on average against 240.1 s for the other 376, and are 30% of the run's job seconds.
  17 of them also ran in the S2 rerun outside its first wave: 619.0 s here against 252.5 s
  there (convert 101.1 against 7.1 s, QTAIM engine 216.2 against 35.7 s, time outside the
  timed steps 85.1 against 14.7 s, charge engine 179.3 against 157.6 s). The CPU node has the
  same effect, smaller against its job length (first wave 1,737 s, others 1,388 s; convert
  183.8 against 7.9 s). [I] Start-up work of 64 processes at once on the shared file system
  (imports, compiled-kernel caches, CUDA context and kernels); it was not split further. It
  is paid once per worker, so a longer run moves towards the steady figures.
- Mean s per job, GPU node / CPU node, all 440: charge engine 147.6 / 1,212.3 (chelpg
  56.7 / 56.9, derivative pass 21.1 / 570.2, Becke 20.2 / 21.3, fuzzy_bond 14.2 / 42.7, MBIS
  charge fit 11.2 / 490.8, IBSI 8.1 / 8.6, MBIS fuzzy refit 6.4 / 11.3, Fukui 4.1 / 4.8,
  Hirshfeld 3.6 / 3.9), QTAIM engine 57.2 / 121.1, outside the timed steps 37.2 / 40.8,
  surface engine 26.1 / 52.8, convert 20.8 / 59.0, ORCA parse 3.5 / 3.6. Outside the first
  wave a GPU-node job is 240 s, of which chelpg, Becke, IBSI and Hirshfeld (host only) are
  about 90 s: the node is core-bound (GPU utilisation 60.2% in the steady state).
- Whole node against quarter node, the 77 jobs of the S2 rerun outside both first waves:
  266.3 against 240.9 s. The host steps are 9-12% slower with all 64 cores busy (chelpg 70.7
  against 65.0 s, Becke 19.1 against 17.0 s), the time outside the timed steps doubles (29.8
  against 14.4 s), the device steps do not change (derivative pass 23.4 against 22.7 s, MBIS
  charge fit 8.0 against 7.9 s, QTAIM engine 36.7 against 34.7 s). Four A100s serve 64
  workers as one serves 16.
- Device memory: 15.5-17.0 GB in use per card on average, peak 38.83 GB, 4 of 696 samples at
  38 GB or more; a worker process holds 1.42 GB on average, 5.54 GB at most. 4 of 440 jobs
  have one out-of-memory fallback each, all `density_derivatives`: 3 in the first wave (2 in
  the QTAIM engine, 1 in the charge engine) and 1 later (QTAIM engine, 2,135 s into the run).
  `summarize_throughput.py` counted 1: it read the charge and surface engines' records only
  (provenance.json), not the QTAIM engine's (qtaim.json). Fixed: it now gives 4 on this tree
  and 2 on the S2 rerun's, as the per-job records do.
- Values against the CPU tree (`compare_trees.py`, and per job `perjob_diff.py`), 440 jobs:
  - MBIS charges: 304 jobs within 1e-12 e, 102 within 1e-10 e, 27 within 1e-8 e, 6 between
    1e-8 and 3.7e-7 e, and 1 at 0.336 e (below). [I] The six are at the convergence floor
    (P1b); they were not adjudicated at a tighter tolerance. The G-D7 job (PuNO5Cl3 spin 1
    TPSS) lands on the same fixed point in both trees here.
  - MBIS fuzzy refit: 438 jobs within 1e-10, the G-D7 refit job (NpN6O18 spin 2 WB97M-V
    TZVPP) at 9.4e-6 (spin 5.0e-8) as before, and the job below at 0.326.
  - Everything else at roundoff: Hirshfeld, ADCH and CM5 4.8e-12 e, Becke 3.6e-12 e, VDD
    7.3e-13 e, CHELPG identical, fuzzy_bond 2.2e-15, IBSI 3.0e-15, QTAIM 1.0e-10 abs, ELF
    fuzzy integrals 9.1e-13.
  - MBIS selection: 1 difference in 440 (424 default, 15 sigma_x1.5, 1 sigma_x0.6 on the GPU
    node). The total cycle count differs in 369 jobs (476,292 against 477,675 in all), and
    the record of a guess that was not selected differs in up to 50 jobs (stop rule 50,
    converged 35, degenerate 29). In 3 more jobs the number of distinct fixed points found
    differs (1 against 2) with the same selected fit and charges.
- The one selection difference, PuN3O11 spin 1 TPSSH X2C-SVP (15 atoms): Pu 2.026 e on the
  GPU node, 2.362 e on the CPU node; the other charge schemes of the job agree within
  3.1e-13 e. The default and sigma_x0.6 guesses reach objective 328.83290227 on every run.
  The sigma_x1.5 guess does not end at the same point twice (the selection keeps the largest
  objective among converged, non-degenerate fits):

  | run | sigma_x1.5 guess | its objective | charge-fit cycles, three guesses | selected |
  |---|---|---|---|---|
  | NERSC CPU node, numba | converged | 328.8848 | 288 | sigma_x1.5 |
  | NERSC GPU node, A100 | not converged, degenerate | 328.7543 | 1,129 | default |
  | workstation, numba | not converged | 328.7487 | 1,123 | default |
  | workstation, torch on the CPU | converged | 328.7543 | 3,631 | default |
  | workstation, A5000 | converged | 328.7543 | 3,629 | default |

  The numba route differs between the two machines, so this is not the device route. Accepted
  as G-D10 (2027-01-01). [I] The end point of that guess is sensitive to roundoff over its
  long path; why was not looked into.

G4, S2 again with M1-M3 (2026-12-30, NERSC job 64235154, gen0039_g shared QOS, 16 workers x
1 thread on 16 physical cores and one A100-SXM4-40GB through MPS, node nid002232, code at
6af7cd4, the same first 110 jobs of the openac list, full_set 1, 40 min; records
`64235154.s2r.jobs.json`, `64235154.s2r.gpu.log`, `64235154.s2r.gpu_apps.log`,
`64235154.s2r_vs_s2mps.txt`, `64235154.s2r_vs_cpu.txt`, `analyze_rerun.py` in
`data/engine_test_2026-12/gpu_pilot/`). "Before" below is the MPS run of S2 (job 64157656,
code at 255a62e):

- 110 of 110 folders. Before -> now:

  | | before | now |
  |---|---|---|
  | run wall | 4,079 s | 2,256 s |
  | jobs per hour, whole run / steady state | 97.1 / 127.6 | 175.6 / 230.3 |
  | s per job, mean / median / p90 | 454.7 / 350.0 / 725.5 | 269.9 / 224.7 / 476.9 |
  | job seconds, all 110 jobs | 50,016 s | 29,688 s |
  | jobs with an out-of-memory fallback | 16 | 2 |
  | GPU utilisation, steady state | 35.8% | 61.5% |
  | device memory in use, mean over the whole run | 26.6 GB | 21.1 GB |
  | samples at 38 GB or more, whole run | 18% | 2% (3 of 146) |
  | device memory per worker process, mean / largest | not logged | 1.49 / 5.46 GB |
  | largest worker RSS | 2.84 GB | 2.61 GB |

  The 39,241 s estimate (each fallback job at its clean time in the other S2 run) is beaten
  by 24%: the 16 jobs that fell back before went from 21,030 s to 6,099 s, and the other 94
  from 28,986 s to 23,588 s (308.4 -> 250.9 s per job).
- The two fallbacks are both `density_derivatives` in the QTAIM engine and both in the first
  wave: the 16 workers start their first folder within 3 s of each other, reach the QTAIM
  pass together, and the three samples at 38 GB or more (peak 39.15 GB) are 120-170 s after
  that start. After the first wave the largest sample is 35.2 GB and nothing falls back. The
  two jobs spent 175 and 186 s in the QTAIM engine; the other 108 average 46.5 s (largest
  160 s). The least a worker process holds over the run is 0.50-0.51 GB.
- `gpu_apps.log` works under MPS: it lists the 16 worker processes and the MPS server
  (32 MiB).
- The 94 jobs with no fallback in either run, mean s per job before -> now: QTAIM engine
  64.4 -> 42.8, surface engine 36.5 -> 27.6, MBIS charge fit 13.5 -> 9.3, convert 16.3 -> 9.4,
  time outside the timed steps 27.3 -> 14.7, ORCA parse 3.7 -> 7.1; unchanged: chelpg
  62.7 -> 61.8, Becke 17.8 -> 17.4, derivative pass 23.9 -> 23.1, IBSI 9.0 -> 8.7. The
  host-only compute steps are the same, so the cores were as fast on both days. [I] Convert
  and the untimed part are file work (16 s of the 57 s gained) and the node and day differ;
  the device steps (38 s) may have gained from the memory headroom, which this run cannot
  separate from the node.
- Mean s per job now (all 110): charge engine 157.6 (chelpg 65.3, derivative pass 24.4, Becke
  18.2, fuzzy_bond 13.3, MBIS charge fit 10.1, IBSI 9.0, MBIS fuzzy refit 6.5, Fukui 4.8,
  Hirshfeld 3.8), QTAIM engine 48.9, surface engine 29.6, convert 10.8, ORCA parse 7.8. The
  host steps bind: chelpg alone is 24% of a job.
- Against the CPU node (job 64168426, the same 110 jobs: 1,505.8 s per job): a GPU-route
  worker is 5.6x a CPU-node worker by job seconds (per job: median 5.9x, 1.6x to 10.0x).
  [I] Node against node, the GPU node taken as 4 x the quarter node: steady state 921 against
  303.5 jobs per hour = 3.0x; by job seconds 64 x 3600 / 269.9 = 854 against 128 x 3600 /
  1,505.8 = 306 jobs per hour = 2.8x. Before the fix these were 1.7x. The whole GPU node is
  not measured yet (S3).
- Values (`compare_trees.py`, 110 jobs). Against the S2 MPS tree: everything at roundoff
  (charges 1.5e-13 e, MBIS charges 6.4e-14 e, fuzzy integrals 9.1e-13, QTAIM 1.0e-11 abs, bond
  orders 1.4e-15), 0 MBIS selection differences, the MBIS cycle count differs in 1 job; the
  only structural difference is the out-of-memory record. Against the CPU tree: as for S2
  (MBIS charges 7.8e-11 e, MBIS fuzzy 3.9e-12, other charges 1.6e-13 e, QTAIM 1.0e-11 abs,
  bond orders 1.8e-15), 0 selection flips, cycle counts differ in 84 of 110 jobs (34,105
  against 33,746 in total).
- S3 submitted: job 64240119 (one whole GPU node, regular QOS, 64 workers x 1 thread, 4 A100
  through MPS, openac 440, full_set 1, code at 6af7cd4, tree `actinide_test/g4s3_64x1`). The
  CPU reference stays job 64168426 (2026-12-29, code at 255a62e) unless a rerun is asked
  for: Q1 wanted the same commit and day, the commits since then do not touch the numba
  route (`charge_engine.run` byte-identical to trunk at both), the day differs.

G4, device memory per worker, M1-M3 (2026-12-30, local; workstation A5000 for correctness
and the memory profile only; records `devmem_np25_m1.txt`, `devmem_np103_m1.txt` in
`data/engine_test_2026-12/gpu_pilot/`):

- M1: `gpu_kernels.end_step()` drops the MBIS layouts and gives torch's pool back;
  `charge_engine.run` calls it after the atom-grid loop and after each of the two MBIS fits
  (`gpu_step_done`), and the runner releases after each engine, not only after the folder.
  M2: `gpu_kernels.on_device` releases the worker's pool and tries the call once more before
  the numba route; the fallback holds for that call, and for `mbis_map`, `mbis_jac_blocks`
  and `mbis_objective` until the step ends. The out-of-memory record is now per engine run.
  M3: `throughput_nersc_gpu.slurm` logs device memory per process (`gpu_apps.log`),
  `summarize_throughput.py` reports its mean and peak.
- One worker's device memory over `charge_engine.run` at full_set 1, before -> after:

  | | 25 atoms | 103 atoms |
  |---|---|---|
  | torch's pool, largest | 1.16 -> 1.02 GB | 3.40 -> 1.66 GB |
  | torch's pool, mean over the run | 1.06 -> 0.41 GB | 2.08 -> 0.47 GB |
  | torch's pool during chelpg | 1.16 -> 0.04 GB | 3.40 -> 0.04 GB |
  | held by the process when the run returns | 1.40 -> 0.70 GB | 3.64 -> 0.72 GB |

  The mean is over wall time, and the second runs shared the workstation's cores with the
  test suites (their host steps took longer), so the means are not like for like; the pool
  sizes per step are. What the process holds when the run returns (the bond-grid orbital
  pass comes last) goes back when the runner releases after the engine.
- Checks: `charge_engine.run` on the numba route byte-identical to trunk; both GPU test
  files on the A5000 64 passed; the five engine suites with both GPU test files on the numba
  route 126 passed, 3 skipped; the five engine suites with `QTAIM_GEN_DEVICE=cpu` 92 passed.
- S2 again: submitted as job 64235154 (quarter node, shared QOS, 16 workers on one A100, MPS,
  the same 110 jobs, code at 6af7cd4, tree `actinide_test/g4q2_16x1`).

G4, CPU reference and S2 against it (2026-12-29, NERSC job 64168426, m4292, one whole CPU
node, 128 workers x 1 thread pinned one per physical core, numba route, code at 255a62e,
openac 440, full_set 1, 2 h 13 min; records `64168426.g4cpu.jobs.json`,
`64157656.s2_mps_vs_cpu.txt`, `64157659.s2_nomps_vs_cpu.txt` in
`data/engine_test_2026-12/gpu_pilot/`):

- CPU node: 440 of 440 folders, run wall 7,673 s; 206.5 jobs per hour over the run, 303.5 in
  the steady state; 1,489.6 s per job on average (median 1,288.3 s, p90 2,968.9 s); largest
  worker 2.09 GB RSS, node 99.6 GB. Mean s per job: charge engine 1,212.3, QTAIM engine 121.1,
  convert 59.0, surface engine 52.8.
- The same 110 jobs, seconds per job on average (CPU node at 128 workers; GPU quarter node at
  16 workers on one A100, the MPS run):

  | | CPU node | GPU route, all 110 | GPU route, the 94 jobs without a fallback (CPU, same jobs) |
  |---|---|---|---|
  | whole job | 1,505.8 | 454.7 | 308.4 (1,420.9) |
  | charge engine | 1,193.0 | 290.1 | 160.2 (1,133.8) |
  | - derivatives | 675.4 | 145.9 | 23.9 (634.5) |
  | - MBIS charge fit | 340.7 | 16.6 | 13.5 (331.7) |
  | - chelpg | 72.6 | 65.6 | 62.7 (68.3) |
  | - fuzzy_bond | 49.8 | 15.0 | 14.1 (46.6) |
  | - becke | 20.7 | 18.4 | 17.8 (19.9) |
  | QTAIM engine | 141.8 | 80.9 | 64.4 (130.1) |
  | surface engine | 63.1 | 37.2 | 36.5 (58.6) |
  | convert | 61.0 | 15.7 | 16.3 (54.1) |

- Node against node [I] (the GPU node as 4 x the quarter node; not measured on a whole node):

  | basis | GPU node, jobs per hour | CPU node, jobs per hour | ratio |
  |---|---|---|---|
  | steady state of the runs (110 against 440 jobs) | 510 (MPS), 530 (no MPS) | 303.5 | 1.68, 1.75 |
  | job seconds of the same 110 jobs (workers x 3600 / mean) | 507 (MPS), 511 (no MPS) | 306 | 1.66, 1.67 |
  | the same, each job at the better of its two GPU runs (1 or 2 fallback-free runs for 107 jobs) | 718 | 306 | 2.35 |

  As measured the GPU node is between the gates (1x and 2x). A worker on the GPU route
  without a fallback is 4.6x a CPU-node worker on the same jobs (median over the jobs 5.0x),
  2.3x per node at half the workers: the device-memory fallbacks are the difference between
  1.7x and 2.3x.
- What is left of a fallback-free GPU-route job (308 s): QTAIM engine 64 s, chelpg 63 s,
  surface engine 37 s, derivatives 24 s, MBIS 20 s, becke 18 s, convert 16 s, fuzzy_bond 14 s.
  The A100 is busy 36-44% of the time, so the node is core-bound and the next gains are host
  steps (chelpg, the QTAIM engine's host part), not the fused primitive build.
- Host steps that use no device are slower on the CPU node (convert 61 s against 16 s, surface
  engine 63 s against 37 s). [I] 128 workers contend for the node's memory bandwidth and
  the file system; the quarter GPU node ran next to one other 16-worker job.
- Values, both GPU trees against the CPU tree on the 110 jobs (`compare_trees.py`): every
  result within roundoff or the fit's convergence floor: MBIS charges 7.8e-11 e, MBIS fuzzy
  densities 3.9e-12, the other charges 1.6e-13 e, QTAIM values 1.0e-11 absolute, bond orders
  1.8e-15, the jobs with fallbacks included. 0 MBIS selection flips (default selected in all
  110 on both routes).
- Provenance records differ between the routes: the total MBIS cycle count in 84 of 110 jobs
  (by up to 755; 34,091 cycles in all on the GPU route, 33,746 on the CPU route), and in 3 jobs
  the stop rule of a guess that was not selected (in 2 of them that guess converged on one
  route only). The selected fit and its values are the same. [I] The alternative guesses'
  paths are sensitive at roundoff level; not looked into further.

G4, S2: 16 workers on one A100 (2026-12-29, NERSC jobs 64157656 with MPS and 64157659
without, shared QOS, both on nid001168 at the same time, each with its own A100-SXM4-40GB and
16 cores; code at 255a62e; the first 110 jobs of the openac list, full_set 1; records
`64157656.s2_mps.*`, `64157659.s2_nomps.*`, `devmem_np25.txt`, `devmem_np103.txt` in
`data/engine_test_2026-12/gpu_pilot/`):

- Both runs completed 110 of 110 folders.

  | | MPS | no MPS |
  |---|---|---|
  | run wall | 4,079 s | 4,273 s |
  | jobs per hour, whole run / steady state | 97.1 / 127.6 | 92.7 / 132.6 |
  | seconds per job, mean / median / p90 | 454.7 / 350.0 / 725.5 | 450.9 / 323.2 / 718.8 |
  | GPU utilisation, steady state | 35.8% | 43.5% |
  | device memory in use, minutes 8-50: mean (per worker) / peak | 35.3 GB (2.20 GB) / 39.5 GB | 35.7 GB (2.23 GB) / 39.5 GB |
  | samples at 38 GB or more, minutes 8-50 | 28% | 33% |
  | jobs with an out-of-memory fallback | 16 | 13 |
  | mean s per job: charge / QTAIM / surface engine / convert | 290.1 / 80.9 / 37.2 / 15.7 | 287.4 / 80.5 / 36.7 / 15.5 |
  | charge engine, mean s per job: derivatives / chelpg / becke / mbis (charge + fuzzy) / fuzzy_bond | 145.9 / 65.6 / 18.4 / 23.8 / 15.0 | 144.8 / 65.8 / 18.1 / 22.3 / 15.3 |

- The sharing works with and without MPS, and MPS makes no measurable difference at this
  load: the two runs agree within 5% on jobs per hour, and the 84 jobs without a fallback in
  either run take 301.3 s (MPS) and 300.6 s (no MPS) on average. The A100 is busy 36-44% of
  the time.
- Device memory is what binds. The card is at 38 GB or more for about a third of the run and 13-16 jobs
  lose a device function to the numba route (`density_derivatives` in every one of them; also
  `mbis_map` 1 and 3 jobs, `orbital_products` 1 and 1, `orbital_values` 1 and 1,
  `mbis_jac_blocks` 0 and 1). Those jobs take 1,314 s (MPS) and 1,556 s (no MPS) on average
  against 308 s and 303 s for the others (charge-engine derivatives 863 and 1,036 s against 24
  and 25 s; QTAIM engine 178 and 212 s against 64 and 63 s) and hold 42.0% and 40.8% of all
  job seconds. Which jobs fall back is a matter of timing, not of the job: 13 fell back only
  in the MPS run (1,146 s there, 317 s in the other run), 10 only in the other (1,318 s
  against 368 s), 3 in both.
- [I] Without the fallbacks the same 110 jobs cost at most 39,241 s instead of 50,016 s (MPS
  run, each fallback job at its time in the other run where that one was clean; 3 jobs fell
  back in both), 1.27x the jobs per hour: about 160 per quarter node and hour over the job
  seconds (16 x 3600 / mean), against 127 measured.
- Values: the two trees agree within roundoff on every result (`compare_trees.py`, 110 jobs:
  charges within 1.6e-13 e, MBIS charges 7.1e-14 e, fuzzy integrals 1.1e-12, QTAIM values
  1.0e-11 absolute, bond orders 1.4e-15), fallback jobs included; 0 MBIS selection
  differences; the MBIS cycle count differs in 2 jobs (by 14 at most). The GPU trees against
  the numba-route tree at the same commit: the entry above.
- Where a worker's device memory goes (workstation A5000, one process, `charge_engine.run`
  at full_set 1, scratch `devmem_profile.py`): the process holds 0.23 GB before the first
  call (the context). 25 atoms: 1.40 GB at the end; torch's pool stays at 1.0-1.16 GB for the
  whole run with 0.02-0.17 GB of it in use between device calls (0.71 GB at most inside one,
  `density_derivatives`). 103 atoms: 3.64 GB at the end; the pool is 1.3 GB until the MBIS
  step and 3.4 GB from there to the end of the job, through chelpg and fuzzy_bond (44 of
  135 s, host only); in use 0.17-0.26 GB before the MBIS step, 2.18 GB at most (building the
  MBIS layout), 0.88-1.02 GB after the fit (the cached layout, no longer needed).
- Host memory: largest worker 2.84 and 3.29 GB RSS. The sampler counts every process of the
  user on the node, so the node sums (52.0 and 52.8 GB) are the two jobs together, 32 workers.
- `summarize_throughput.py` looked for timings.json and the fallback record in the job folder;
  with `--move_results` they are in `generator/`, and the fallback record is in
  provenance.json (`engines.<engine>.device.out_of_memory`). Fixed; the table above is from
  the fixed script.
- S3's GPU node run is not submitted: as the code stands it would measure the memory limit.
  Proposed first: the plan "Device memory per worker" above.

G4, N1-N5 and S1 (2026-12-29; local, and NERSC probe jobs 64157538 and 64157539; records
`nersc_aff_cpu_64157538.txt`, `nersc_aff_gpu_64157539.txt`, scratch `affinity_probe.py` in
`data/engine_test_2026-12/gpu_pilot/`):

- N1-N3 (62bd508) and N4, N5 (4994a3f) are in the branch. Local checks: the five engine suites
  with both GPU test files 126 passed, 3 skipped on the numba route, 92 passed with
  `QTAIM_GEN_DEVICE=cpu`; `charge_engine.run` on the numba route byte-identical to trunk.
- S1, reduced: the full runner does not run on the workstation (no `orca_2mkl`). Checked
  instead with a probe task on the `local_process_config` workers: with `--device cuda` 4
  workers get `QTAIM_GEN_DEVICE=cuda` and the two A5000s in blocks of two
  (`CUDA_VISIBLE_DEVICES` 0, 0, 1, 1); without it the workers have neither, also when the
  submitting shell has `QTAIM_GEN_DEVICE` set.
- Worker placement, found while writing N4. parsl's block affinity exports `GOMP_CPU_AFFINITY`
  and `KMP_AFFINITY` with the worker's block of CPUs, and the OpenMP runtime then binds the
  worker's main thread to the block's first CPU (seen on the workstation: allowed CPUs 0-15
  before the engine imports, 0 after; with 4 numba threads the threads sit on 4 CPUs of the
  block). On Perlmutter the two hardware threads of a core are CPUs c and c + 64 (GPU node) or
  c + 128 (CPU node), and a job holds both threads of its cores, so with one worker per core
  the blocks are two CPUs of different cores and the first CPUs of the blocks cover only half
  of the cores, each twice. Measured on a quarter-node allocation of each node type (32
  logical CPUs, 16 cores, 16 workers x 1 thread): the 16 workers run on 8 physical cores, two
  per core, on both the CPU node and the GPU node.
- Consequence [I]: a whole CPU node at 128 x 1 with `--cpus-per-task=256`, the layout of the
  perf plan's node runs, places 128 workers on 64 of the 128 cores by the same rule. Not
  measured on a whole node. `throughput_nersc_gpu.slurm` restricts the runner to one hardware
  thread per core (`taskset`), so S2 and S3 run one worker per core; the CPU reference of S3
  needs the same.
- S2 submitted: 64157656 (MPS) and 64157659 (no MPS), quarter node, 16 workers on one A100,
  the first 110 jobs of the list, full_set 1.
- Decision (2026-12-29): the CPU reference of S3 runs one worker per physical core
  (`PIN=1` in `throughput_nersc.slurm`, 255a62e), so it is not comparable with the perf plan's
  earlier 128 x 1 runs. Submitted ahead of S2's result, since it does not depend on it: job
  64168426 (m4292, whole CPU node, 128 x 1 pinned, openac 440, full_set 1, tree
  `actinide_test/g4cpu_128x1`).

G3d, F0: fused primitive build prototype (2026-12-29, NERSC job 64154925, one A100-SXM4-40GB,
code at a4a5f0e with the scratch kernel `prim_proto.py` swapped in for `gpu_kernels._primitives`,
40 min; records `64154925.prim_{torch22,fused22,fused23,fused24}.jsonl`, `nersc_64154925.txt` in
`data/engine_test_2026-12/gpu_pilot/`):

- The three grid passes on the 12-job ladder, 3 atom grids per job, numba at 1 thread as the
  reference. Cores one A100 replaces, from the summed times (min / median / max over the jobs):

  | build, elements per block | density pass | elf pass | hessian pass | peak device memory, elf / hessian |
  |---|---|---|---|---|
  | torch, 2^22 (the branch) | 24.6 (8 / 22 / 43) | 40.1 (18 / 35 / 67) | 33.9 (18 / 29 / 56) | 0.72 / 1.23 GB |
  | kernel, 2^22 | 24.8 (9 / 22 / 44) | 44.2 (20 / 41 / 75) | 36.9 (20 / 31 / 61) | 0.34 / 0.69 GB |
  | kernel, 2^23 | 37.0 (10 / 34 / 68) | 63.7 (23 / 56 / 94) | 43.5 (21 / 38 / 69) | 0.57 / 1.36 GB |
  | kernel, 2^24 | 47.0 (11 / 46 / 83) | 71.0 (22 / 61 / 99) | 44.2 (20 / 37 / 69) | 1.06 / 2.61 GB |

  The 2^23 and 2^24 runs also lift the cap on points per block (`BLOCK_MAX` 65536 instead of
  8192).
- Values: against the numba route within 2.6e-13 of each quantity's largest value in every
  configuration, the same as the torch build; on one 25-atom atom grid the kernel build and
  the torch build differ by 5.4e-13 at most, and every pass repeats bit for bit. Under the
  simulator and on a workstation A5000 the three passes agree with the numba route as the
  torch build does (within 2.4e-14 on two fixtures and a 33-atom job).
- Reading: at the same block size the kernel gains 1.1x on the elf pass, not the 1.5x or more the
  plan estimated; a thread per (point, group) is not much faster than the torch operations on
  blocks this large. Its gain is memory: half of the torch build's, so the block can double
  for the same peak, and the larger block is what gives 1.59x on the elf pass (63.7 cores, the
  go mark was 55) and 1.5x on the density pass at 2^23. The hessian pass gains 1.28x. 2^24
  adds 11% on the elf pass for twice the memory and exceeds today's hessian peak.
- By the decision of 2026-12-29 (F0 only, then G4) the kernel is not integrated; if G4 finds
  the node device-bound, F2 takes it with 2^23 elements per block.

G3c, H0-H3 and the Jacobian prototype (2026-12-29; local, and NERSC job 64146358, one
A100-SXM4-40GB, code at 6de9855, 7 min; records `64146358.jac.jsonl`, `nersc_64146358.txt` and
the scratch script `jac_proto.py` in `data/engine_test_2026-12/gpu_pilot/`):

- H0, H1, H2 and H3 are in the branch (f03db26, 6de9855, 3689c17). Local checks, no GPU (the
  workstation A5000s went into use during the day): tests/test_gpu_mbis.py 3 passed, 2 skipped
  (layout arrays equal the argsort construction; objective and Jacobian sums under the
  simulator within 1e-12 and 1e-11); the five engine suites with both GPU test files 124
  passed, 2 skipped on the numba route, 91 passed with `QTAIM_GEN_DEVICE=cpu`;
  `charge_engine.run` on the numba route byte-identical to trunk (a34ac4b) at full_set 0 and 1
  with Fukui. H1 and H2 also passed tests/test_gpu_mbis.py on an idle A5000 (5 passed) before
  it was taken; H3's device test has not run yet.
- Jacobian prototype on the 12-job ladder, `_mbis_jac_blocks` on one EPYC core against the
  dense-row products, after 20 map iterations from the fitted guess. Seconds per call:

  | job | atoms | shells | points (M) | numba | device, 2^22 / 2^23 / 2^24 elements per block |
  |---|---|---|---|---|---|
  | PuNO5Cl3 TZVPD | 10 | 27 | 0.17 | 1.72 (first call) | 0.002 / 0.003 / 0.003 |
  | NpN6O18 TZVPP | 25 | 54 | 0.43 | 0.31 | 0.008 / 0.008 / 0.007 |
  | CmC16N8S8 TZVP | 38 | 93 | 0.65 | 0.97 | 0.021 / 0.020 / 0.019 |
  | CmC16N8S8 TZVPP | 38 | 93 | 0.65 | 0.99 | 0.021 / 0.020 / 0.019 |
  | BkC28H32 TZVPP | 61 | 94 | 1.05 | 2.83 | 0.039 / 0.032 / 0.031 |
  | AmC27N2H42I SVP | 73 | 111 | 1.26 | 3.36 | 0.058 / 0.045 / 0.041 |
  | NpC27N2H42I TZVPP | 73 | 111 | 1.26 | 3.51 | 0.058 / 0.045 / 0.041 |
  | NpSi6C33H63 TZVP | 103 | 153 | 1.77 | 4.70 | 0.095 / 0.081 / 0.073 |
  | AmC58H52N2S4 TZVP | 118 | 195 | 2.03 | 5.05 | 0.151 / 0.121 / 0.115 |
  | UC58H52N2S4 TZVPP | 118 | 195 | 2.03 | 5.02 | 0.150 / 0.120 / 0.114 |
  | UC72H60N3P6Se6 SVP | 148 | 258 | 2.55 | 6.87 | 0.289 / 0.259 / 0.196 |
  | UC84N3H114O9 SVP | 211 | 312 | 3.63 | 12.05 | 0.442 / 0.374 / 0.343 |

  | elements per block | cores replaced, summed (11 jobs, without the first) | min / median / max | peak device memory | first call, largest |
  |---|---|---|---|---|
  | 2^22 | 34 | 24 / 46 / 72 | 0.11 GB | 0.62 s |
  | 2^23 | 41 | 26 / 49 / 90 | 0.21 GB | 0.37 s |
  | 2^24 | 46 | 35 / 51 / 92 | 0.36 GB | 0.34 s |

  Every call repeats bit for bit (3 calls per setting). Against the numba sums: blocks within
  9.1e-13 of the largest entry, dg within 1.2e-12. Entries of atom pairs the numba route leaves
  out are exactly 0 (at 211 atoms 32085 of 44521 ordered atom pairs are in reach). 2^23 is the
  setting in the branch (`JAC_ELEMENTS`): 2^24 is 12% faster for 0.15 GB more.
- Objective, same job: numba at 1 thread 16.4 s summed over the 12 jobs, the kernel 0.034 s
  (0.002-0.006 s per call); largest relative difference 4.7e-16.
- `gpu_kernel_bench.py` now also reports `mbis_objective` and `mbis_jacobian` rows (one call of
  `mbis_objective` and of `_mbis_jacobian_matrix` through the switch, second calls).
- Job 1 (NERSC 64146354, one A100-SXM4-40GB, code at 6de9855: H0, H1, H2; 1 h 21 min; records
  `64146354.jsonl`, `64146354.e2e.jsonl`, `nersc_64146354.txt`):
  - Tests on CUDA: 62 passed.
  - Map bench, 12-job ladder: 134x one core from the summed times (138 in job 64109500), every
    evaluation repeats bit for bit. First device call per job, which is the layout build and
    its upload: 0.03-0.58 s (0.13-4.37 s before H1; 211 atoms 4.37 to 0.58 s).
  - `gpu_e2e_check.py`, 121 jobs, full_set 1: 0 MBIS selection flips (117 default, 4
    sigma_x1.5), no key or non-float differences; mbis charges as in job 64109500 (above
    1e-8 e: 2 jobs at 5.6e-8 and 7.5e-8 e, and the G-D7 job at 3.1e-4 e); other keys within
    1.9e-12 e; mbis_fuzzy_density within 2.2e-10 e.
  - MBIS step on the device route, seconds summed per size class, job 64109500 in brackets.
    "density", "Becke" and "fuzzy weights" are the H0 split of what was "rest" before:

    | atoms | jobs | MBIS step | map | layout | Jacobian | objective | pair list | grid density | Becke | fuzzy weights | rest |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 2-14 | 55 | 115 (114) | 72 (69) | 1 (3) | 15 (14) | 3 (4) | 1 (1) | 3 | 4 | 4 | 12 |
    | 15-29 | 48 | 148 (167) | 49 (44) | 3 (14) | 34 (33) | 0 (16) | 5 (5) | 12 | 18 | 17 | 10 |
    | 30-49 | 13 | 102 (116) | 27 (26) | 2 (10) | 38 (37) | 0 (11) | 3 (3) | 5 | 13 | 10 | 4 |
    | 50-79 | 4 | 53 (71) | 3 (2) | 1 (10) | 16 (17) | 0 (9) | 3 (3) | 4 | 17 | 8 | 1 |
    | 103 | 1 | 25 (34) | 1 (1) | 1 (5) | 4 (4) | 0 (4) | 2 (2) | 3 | 11 | 4 | 0 |
    | all | 121 | 443 (504) | 151 (142) | 8 (42) | 107 (105) | 4 (44) | 14 (14) | 27 | 63 | 43 | 27 |

  - Decisions from it: the Becke weights are the largest host item after the Jacobian (63 s,
    11.3 of 25.3 s at 103 atoms), so H5 is taken [Q1] (60dc524; under the simulator within
    2.2e-16 of `_becke` on a 14-atom cluster, numba route byte-identical to trunk). The pair
    list is 3.2% of the step, so H4 is not taken [Q3]. Not in the plan: the fuzzy
    integration's weights (`_hirshfeld_mwfn` on the fit's radial tables, 43 s) are the next
    host item.
- Job 2 (NERSC 64149668, one A100-SXM4-40GB, code at 60dc524: H0-H3 and H5; 1 h 29 min; records
  `64149668.jsonl`, `64149668.e2e.jsonl`, `nersc_64149668.txt`). Gate met: MBIS step 277 s on
  the 121-job set (gate 380 s; 504 s before G3c), 0 selection flips, mbis charges within P1b
  apart from the G-D7 job, every new kernel repeats bit for bit.
  - Tests on CUDA: 63 passed (the first device run of the Jacobian and Becke tests).
  - Bench, 12-job ladder, numba at 1 thread against the device, from the summed times:

    | row | cores replaced, summed | min / median / max | largest relative difference | repeats bit for bit |
    |---|---|---|---|---|
    | mbis_map, per evaluation | 133 | 67 / 128 / 150 | 4.6e-15 | yes |
    | mbis_objective, per call | 361 | 19 / 305 / 526 | 9.4e-16 | yes |
    | mbis_jacobian, per call of `_mbis_jacobian_matrix` | 34 | 15 / 38 / 65 | 1.8e-12 | yes |

    Peak device memory at 211 atoms: 1.98 GB in the objective row, 2.14 GB in the Jacobian row
    (the map alone 1.95 GB). The map row's own figure in this job (3.15 GB) is a bench
    artifact, fixed since: the script kept the previous job's pair list alive.
  - `gpu_e2e_check.py`, 121 jobs, full_set 1: 0 MBIS selection flips (117 default, 4
    sigma_x1.5), no key or non-float differences. mbis charges: 90 jobs below 1e-12 e, 16 up to
    1e-10, 11 up to 1e-8, 3 at 2.9e-8 to 3.5e-8 e, and the G-D7 job at 3.1e-4 e. Other keys
    within 1.9e-12 e. mbis_fuzzy_density below 1e-10 e on 120 jobs and 9.4e-6 e on one
    (below). The charge-fit cycle count differs on 46 of 121 jobs.
  - MBIS step on the device route, seconds summed per size class; job 1 (H1, H2) and job
    64109500 (before G3c) in brackets:

    | atoms | jobs | MBIS step | map | layout | Jacobian | objective | pair list | grid density | Becke | fuzzy weights | rest |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 2-14 | 55 | 99 (115, 114) | 69 | 1 | 2 | 0 | 1 | 3 | 8 | 4 | 12 |
    | 15-29 | 48 | 95 (148, 167) | 46 | 3 | 1 | 0 | 5 | 12 | 1 | 17 | 10 |
    | 30-49 | 13 | 51 (102, 116) | 26 | 2 | 1 | 0 | 3 | 5 | 1 | 10 | 4 |
    | 50-79 | 4 | 21 (53, 71) | 2 | 2 | 0 | 0 | 3 | 4 | 1 | 8 | 1 |
    | 103 | 1 | 11 (25, 34) | 1 | 1 | 0 | 0 | 2 | 3 | 0 | 4 | 0 |
    | all | 121 | 277 (443, 504) | 144 | 8 | 4 | 1 | 14 | 27 | 10 | 43 | 26 |

    Of the 10 s of Becke time, 7.2 s is the first job of the process compiling that kernel
    (the kernels are compiled once per process). The numba route's MBIS step at 32 threads
    on the same jobs: 1172 s.
  - The 8 ladder jobs, device route MBIS step in seconds, before G3c in brackets: 10 atoms 1.3
    (2.4); 25 atoms 1.8 (4.0); 38 atoms 4.1 (9.6) and 8.4 (16.3); 61 atoms 5.5 (15.6); 73
    atoms 6.3 (20.6) and 6.7 (28.4); 103 atoms 11.0 (34.4). Against the map's one-core time
    (bench x calls) the step is now 37 times faster from the sums and 17 times on the four jobs
    of 61 atoms or more (13 and 5 before); a lower bound on the step's own ratio.
  - Whole run, 121 jobs, device route at 1 thread: 1411 s (1548 s before G3c). By step: chelpg
    662, mbis_charge 215, becke 118, ibsi 108, derivatives 103, fuzzy_bond 73, mbis_fuzzy 62,
    hirshfeld 38. chelpg varied 582-662 s between the three jobs.
- The one mbis_fuzzy_density difference (NpN6O18 spin 2 WB97M-V X2C-TZVPP, 25 atoms; 9.4e-6 e
  on Np, mbis_fuzzy_spin 5.0e-8; the mbis charges agree to 3.5e-11 e). Follow-up job 64152952
  and the workstation (scratch `refit_diag.py`, `refit_jump.py`, `refit_sens.py`):
  - Each route gives the same value at `MBIS_TOL` 1e-8 and 1e-11 (4.4e-12 and 5.8e-13 e), and
    the routes stay 9.4e-6 e apart at 1e-11; a second device run is identical. So it is not
    the convergence floor (P1b).
  - The fuzzy refit starts from the same shells on both routes (populations within 8.6e-11 e)
    and ends at two points whose Np shells 5 and 6 differ by 1.7e-4 and 2.3e-4 e. Both are
    fixed points of the same map: evaluated on the numba route, the plain-map residual is
    2.1e-11 and 4.5e-12 e, and a Newton step with the fuzzy grid's own Jacobian moves them by
    3.9e-10 and 2.2e-11 e. The device Jacobian is within 4.0e-13 of the numba one there. On
    the numba route alone the refit returns to its point from starts perturbed by up to 1e-4
    relative (within 1.4e-12 e).
  - The map has a jump between the two points. Along the line from one to the other the
    residual is linear on each side and jumps at one place, where exactly one term changes
    inclusion: the outermost Np shell at one grid point 11.62 Bohr from Np (on another atom's
    grid), the distance at which that shell's term falls below `MBIS_DENCUT`. That point
    carries 2.3e-7 e; with few terms left that far out, dropping one changes its split among
    the atoms at once. Each side of the jump has its own fixed point, 1.4e-5 apart in the log
    parameters.
  - So this is the numba route's own map (the hard density cutoff, as in Multiwfn), and which
    side a run lands on depends on roundoff-level history; the device kernels are not the
    cause. It is the situation of G-D7, here in the fuzzy refit. Whether the G-D7 job has the
    same origin was not checked.
- Reading [I]: the MBIS step on the device route is now led by the map kernels on small jobs
  (144 s, 52%; 0.7 ms per call is launch-bound below about 25 atoms), then the fuzzy
  integration's weights (43 s), the grid density (27 s) and the pair list (14 s, 5.1% of the
  step, at the H4 threshold). Outside the MBIS step, chelpg is 47% of the device route's time
  at 1 thread.

G3c, grounding for the plan (2026-12-29, workstation; host times are indicative, the device is
an A5000):

- `QTAIM_GEN_DEVICE=cpu`: the engine suites failed 1 of 91
  (`test_child_process_writes_what_the_in_process_run_writes`, adch.json at 1e-16) whenever
  test_charge_engine.py or test_qtaim_engine.py ran first in the process. With the CPU device on
  one torch thread (G-D8) test_charge_engine.py + test_engine_subprocess.py go from that
  failure to 64 passed; the five engine suites: 91 passed with `QTAIM_GEN_DEVICE=cpu` and 91 on
  the numba route; the two GPU test files without a GPU: 32 passed, 2 skipped.
- MBIS step of the 103-atom ladder job (NpSi6C33H63) on the device route, 1 host thread, 33.5 s
  (mbis_charge 27.5, mbis_fuzzy 6.0), by function: density on the MBIS grid 9.7 s (103 calls,
  device pass); `_becke` 7.2 s (103 calls); map 7.8 s (205 calls), of it layout 3.6 s (`_layout`
  3.4 s) and kernel launches 0.4 s; `_hirshfeld_mwfn` 2.8 s (103 calls, fuzzy integration);
  Jacobian 2.5 s (1 call, all of it `_mbis_jac_blocks`); objective 2.2 s (3 calls); pair list
  1.2 s (2 calls).
- Layout build at 33 M pairs, 103 atoms, synthetic pair list (scratch `layout_bench.py`): see
  the plan; the counting sort gives the argsort construction's arrays exactly.

G3b, step 2: validation on the A100 (2026-12-28, NERSC job 64109500, gen0039_g shared QOS, one
A100-SXM4-40GB, code at 8b09059, overlay venv, 1 h 24 min; follow-up job 64118064, 10 min;
records `64109500.jsonl`, `64109500.e2e.jsonl`, `nersc_64109500.txt`, `64118064.p1b.jsonl`,
`p1b_local.jsonl` in `data/engine_test_2026-12/gpu_pilot/` on the workstation):

- Tests with `QTAIM_GEN_TEST_DEVICE=cuda`: 61 passed (tests/test_gpu_kernels.py and
  tests/test_gpu_mbis.py).
- Map gate, met: `gpu_kernel_bench.py --passes none --mbis 8` on the 12-job ladder, numba at 1
  thread against `gpu_mbis.mbis_map`. E_m from the summed times 138 (gate 130); min / median /
  max 55 / 135 / 150, and 115-150 for the jobs of 38 atoms or more; every evaluation repeats
  bit for bit; largest relative difference 4.6e-15; peak device memory 1.95 GB at 211 atoms;
  first call per job (layout build) 0.13-4.4 s, 28.4 s on the first job (kernel load, cold
  cache on Lustre). The sweep job (64106292) gave 177 for the same piece setting: here the
  numba reference is 10% faster and the device evaluation 13% slower (0.74-9.3 ms against
  0.65-8.4 ms).
- G3 gate: `scripts/perf/gpu_e2e_check.py`, `charge_engine.run` at full_set 1, numba route at 32
  threads against the device route at 1 thread, on the 113-job set plus the 8 ladder jobs of
  10-103 atoms (121 jobs).
  - MBIS selection: 0 flips (117 default, 4 sigma_x1.5 on both routes). No key or non-float
    differences.
  - Other keys, largest difference: becke 1.9e-12 e; adch, cm5, hirshfeld, elf_fuzzy 4.5e-13;
    vdd 2.8e-13; Becke and Hirshfeld fuzzy densities 1.1e-13; mbis_fuzzy_density 2.2e-10 e,
    mbis_fuzzy_spin 4.4e-12; bond orders 2.4e-15; chelpg identical.
  - mbis charges: 91 jobs below 1e-12 e, 16 between 1e-12 and 1e-10, 11 between 1e-10 and
    1e-8, 2 at 5.6e-8 and 7.5e-8, and 1 at 3.1e-4 e (PuNO5Cl3 spin 1 TPSS X2C-TZVPall, on Pu).
    The charge-fit cycle count differs on 44 of 121 jobs.
- The four largest mbis differences, both routes at `MBIS_TOL` 1e-8 and 1e-11 (job 64118064 on
  the A100 node; second line of each job: the workstation, numba on its CPU and an A5000).
  Largest charge difference (e):

  | job | routes at 1e-8 | numba 1e-8 vs 1e-11 | device 1e-8 vs 1e-11 | routes at 1e-11 |
  |---|---|---|---|---|
  | PuNO5Cl3 spin 1 TPSS (10 atoms), NERSC | 3.1e-4 | 2.3e-13 | 8.2e-12 | 3.1e-4 |
  | same, workstation | 1.7e-11 | 1.2e-11 | 5.9e-12 | 7.4e-13 |
  | MOR22 Sm3Ir3 (33 atoms), NERSC | 7.5e-8 | 1.8e-7 | 1.0e-7 | 3.3e-10 |
  | same, workstation | 1.0e-7 | 1.8e-7 | 1.9e-7 | 2.9e-10 |
  | MOR39 Er3Ce3 (12 atoms), NERSC | 5.6e-8 | 2.3e-8 | 3.4e-8 | 1.1e-11 |
  | same, workstation | 4.1e-8 | 3.7e-9 | 3.8e-8 | 3.7e-12 |
  | MOR39 Ru3Au3 (12 atoms), NERSC | 6.7e-9 | 2.7e-8 | 2.4e-8 | 3.5e-12 |
  | same, workstation | 1.1e-8 | 1.0e-8 | 1.3e-9 | 4.2e-11 |

  A second device run at 1e-8 is identical to the first on all four (0.0 e). The three tm_react
  jobs are P1b: the routes agree within 3.3e-10 e at 1e-11, and at 1e-8 their difference is no
  larger than the sum of the two distances to the 1e-11 solution.
- The Pu job is not P1b. Its default-guess fit has two fixed points 3.1e-4 e apart on Pu, with
  objectives 376.68954494735 and 376.68954634629 (3.7e-9 relative apart). numba on the NERSC
  EPYC lands on the first, at 1e-8 and at 1e-11 (converged, rule "distance"); the device route
  on the A100 and on the A5000, and numba on the workstation CPU, land on the second, which is
  also where the sigma_x0.6 fit ends on every route. The gap is inside `MBIS_TIE_REL` (1e-8), so
  the selection counts the default and the x0.6 fit as tied and keeps the default: "default" on
  both routes, different charges. So the numba route itself differs by 3.1e-4 e between the two
  CPUs on this job; the device route is not the cause. `MBIS_TIE_REL` was set from 112 local jobs
  where distinct fixed points were 2.1e-6 or more apart; this pair is closer. Open decision,
  for the engine trunk and not for this branch: accept (the difference is below
  `MBIS_UNIQUE_TOL`, 0.005 e), or prefer the larger objective among converged fits whose charges
  differ.
- MBIS step on the device route (mbis_charge + mbis_fuzzy seconds, summed over the jobs of each
  size class; 1 host thread). "map" is the three kernels with their uploads and download,
  "layout" the pair sort and piece cut on the host, once per pair list; "rest" is what the
  script does not time on its own (the MBIS-grid density and its Becke weights, the step
  bookkeeping, the fuzzy integration after the refit):

  | atoms | jobs | MBIS step | map | layout | Jacobian | objective | pair list | rest | numba route MBIS step, 32 threads |
  |---|---|---|---|---|---|---|---|---|---|
  | 2-14 | 55 | 114 | 69 | 3 | 14 | 4 | 1 | 22 | 274 |
  | 15-29 | 48 | 167 | 44 | 14 | 33 | 16 | 5 | 55 | 449 |
  | 30-49 | 13 | 116 | 26 | 10 | 37 | 11 | 3 | 30 | 333 |
  | 50-79 | 4 | 71 | 2 | 10 | 17 | 9 | 3 | 30 | 79 |
  | 103 | 1 | 34 | 1 | 5 | 4 | 4 | 2 | 19 | 31 |
  | all | 121 | 504 | 142 | 42 | 105 | 44 | 14 | 157 | 1166 |

  186973 map calls. In the engine a map call costs 0.65-4.2 ms on the 8 ladder jobs (bench:
  0.74-4.4 ms per evaluation), so the engine reaches the bench's time per evaluation; the
  first job of the process pays about 6 s once for loading the kernels from the cache.
- The 8 ladder jobs, device route MBIS step against the map's one-core time (bench seconds per
  evaluation x the run's map calls):

  | job | atoms | map calls | map, numba 1 thread s | device route MBIS step s | of it: map / layout / host rest s |
  |---|---|---|---|---|---|
  | PuNO5Cl3 TZVPD | 10 | 2124 | 86 | 2.4 | 1.4 / 0.1 / 0.9 |
  | NpN6O18 TZVPP | 25 | 1158 | 86 | 4.0 | 0.9 / 0.3 / 2.8 |
  | CmC16N8S8 TZVP | 38 | 1197 | 234 | 9.6 | 1.5 / 1.0 / 7.1 |
  | CmC16N8S8 TZVPP | 38 | 4246 | 852 | 16.3 | 5.5 / 1.0 / 9.8 |
  | BkC28H32 TZVPP | 61 | 280 | 102 | 15.6 | 0.7 / 2.7 / 12.3 |
  | AmC27N2H42I SVP | 73 | 251 | 110 | 20.6 | 0.7 / 3.1 / 16.8 |
  | NpC27N2H42I TZVPP | 73 | 340 | 151 | 28.4 | 1.0 / 3.4 / 24.1 |
  | NpSi6C33H63 TZVP | 103 | 205 | 130 | 34.4 | 0.9 / 4.7 / 28.9 |

- Whole run, 121 jobs, seconds summed: device route at 1 thread 1548, numba route at 32 threads
  2176. Device route by step: chelpg 582 (38%), mbis_charge 417, becke 117, ibsi 107,
  derivatives 100, mbis_fuzzy 87, fuzzy_bond 72, hirshfeld 38, load 20. The numba route at 32
  threads: mbis_charge 1139, derivatives 751, fuzzy_bond 98, chelpg 55.
- Reading [I]:
  - The map is no longer what the MBIS step costs on the device route: 28% of it over the set,
    3% on the jobs of 50 atoms or more. The step as a whole is 4-52 times one core's map time
    on the ladder jobs (13 from the sums, 5 on the four jobs of 61 atoms or more), not 138.
  - The map is 82-99% of the one-core MBIS step on the ladder jobs (86% over the four of 61
    atoms or more), taking the device run's host parts as the numba route's. With f_m for the
    map at 0.36-0.40 instead of 0.42, f is 0.72-0.76 and the cap 0.5 / (1 - f) is 1.8-2.1
    (2.3 before); the device term is 2.7. The cap now binds, and the layout build is host time
    the numba route does not have.
  - What would raise it, in the order the table gives: the layout build on the device (the sort
    is 9-14% of the step from 30 atoms up), then the Jacobian, the objective and the pair list,
    which are loops over the same pairs.
  - One-core times for the whole MBIS step were not measured here (the numba route ran at 32
    threads); G4 measures the node-level ratio directly.

G3b, step 1 (2026-12-28; local, and NERSC job 64106292 for the piece length):

- Piece length, prototype with a two-level last sum (numba-cuda only, the 12-job ladder, 6
  evaluations per job, 11 min; `64106292.fused.jsonl`). ms per evaluation / cores replaced;
  "a/64" is pieces of a pairs in groups of 64 pieces:

  | job | atoms | pairs (M) | 64 | 64/64 | 128 | 128/64 | 256/64 | 512 | 512/64 |
  |---|---|---|---|---|---|---|---|---|---|
  | PuNO5Cl3 | 10 | 1.1 | 0.87 / 34 | 0.65 / 46 | 0.85 / 35 | 0.75 / 39 | 1.00 / 30 | 1.56 / 19 | 1.54 / 19 |
  | NpN6O18 | 25 | 3.5 | 1.18 / 70 | 0.67 / 122 | 1.01 / 81 | 0.78 / 106 | 1.03 / 80 | 1.63 / 50 | 1.57 / 52 |
  | CmC16N8S8 | 38 | 9.1 | 2.52 / 86 | 1.24 / 174 | 1.56 / 139 | 1.05 / 207 | 1.26 / 172 | 1.89 / 114 | 1.80 / 120 |
  | AmC27N2H42I | 73 | 23.8 | 5.06 / 96 | 2.63 / 185 | 4.23 / 115 | 3.01 / 162 | 2.68 / 182 | 2.55 / 191 | 2.36 / 207 |
  | NpSi6C33H63 | 103 | 33.3 | 7.26 / 94 | 3.85 / 177 | 6.25 / 109 | 4.52 / 151 | 5.41 / 126 | 3.15 / 217 | 2.80 / 244 |
  | UC72H60N3P6Se6 | 148 | 47.4 | 9.45 / 108 | 5.20 / 197 | 8.56 / 120 | 6.44 / 159 | 6.87 / 149 | 6.05 / 169 | 5.59 / 183 |
  | UC84N3H114O9 | 211 | 76.5 | 14.00 / 108 | 8.42 / 180 | 13.33 / 114 | 10.54 / 144 | 11.91 / 127 | 12.94 / 117 | 12.26 / 124 |
  | E_m from the summed times, 12 jobs | | | 97 | 177 | 112 | 150 | 140 | 153 | 165 |
  | E_m min / median / max | | | 34 / 93 / 108 | 46 / 177 / 197 | 35 / 112 / 142 | 39 / 153 / 209 | 30 / 141 / 215 | 19 / 171 / 217 | 19 / 184 / 244 |

  64/64 is kept: the best total and 168-197 on every job of 38 atoms and more. The same
  settings moved by 10-15% between this job and 64104661 (128: 99 then 112; 512: 134 then 153).
  All repeat bit for bit; largest difference against the numba route 1.6e-14.
- `core/gpu_mbis.py` (kernels `_share`, `_pieces`, `_sums`; `_layout`; `_MbisLayout`;
  `mbis_map`); `_mbis_cycle` sends the map there for a CUDA device only; the torch map is gone
  from `gpu_kernels.py`; `device_info` records the numba-cuda version; extra `gpu` in
  pyproject.toml. `scripts/perf/gpu_e2e_check.py`: `charge_engine.run` on both routes (selection,
  differences by key, timings, the MBIS time split).
- tests/test_gpu_mbis.py: the kernels under numba-cuda's simulator in a subprocess (about 7,000
  pairs, 2 iterations, two piece lengths, a repeated evaluation; 7-18 s); the map stays on the
  numba route for `QTAIM_GEN_DEVICE=cpu` (bitwise); with `QTAIM_GEN_TEST_DEVICE=cuda` the map
  along 12 iterations, through the switch, with new weights, and the layout's lifetime.
  `test_charge_engine_run_on_the_device` now also runs on the test device.
- Local checks: tests/test_gpu_kernels.py + test_gpu_mbis.py 32 passed, 2 skipped without a GPU;
  61 passed with `QTAIM_GEN_TEST_DEVICE=cuda` on an idle RTX A5000 (correctness only). Engine
  suites on the numba route with both files: 148 passed, 2 skipped. `charge_engine.run` on the
  numba route byte-identical to trunk (a34ac4b) at full_set 0 and 1 with Fukui on the two
  fixtures, at 1 thread and at the default thread count. `gpu_e2e_check.py` on the two fixtures
  (A5000): same selection and MBIS cycle counts (40 + 3, 71 + 4), mbis within 9.2e-14 e, every
  other key within 1.6e-14.
- Open, not from this step: the engine suites with `QTAIM_GEN_DEVICE=cpu` give 90 passed, 1
  failed. `test_child_process_writes_what_the_in_process_run_writes` finds adch.json differing
  at 1e-16 between the child and the in-process run when `test_qtaim_engine.py` or
  `test_charge_engine.py` ran first in the same process. The same on the unmodified commits
  1470f4b and 55c50f5, with or without numba-cuda installed; it passes alone, on the numba
  route, and with OMP/MKL/OPENBLAS_NUM_THREADS=1. So on the torch CPU device the last digits
  depend on torch's thread count, which the in-process run and the child do not share. The
  suite passed (91) twice earlier the same day; why it did then is not known. The CUDA device is
  not involved.

Fused MBIS map, prototype (2026-12-28, NERSC job 64104661, one A100-SXM4-40GB, repo code at
4fe75b1, 14 min; scratch script `data/engine_test_2026-12/gpu_pilot/fused_mbis.py`, records
`64104661.fused.jsonl` and `nersc_64104661.txt` there; not in the repo yet):

- Three single-pass CUDA kernels on torch-owned tensors, no large temporaries, no scatter-add:
  (1) one thread per grid point sums its shell terms (the numba route's order and cutoffs) into
  share = w / rho0; (2) the pairs sorted by atom and cut into pieces of `seg` pairs, one thread
  per piece sums term x share and term x share x d per shell; (3) one thread per (atom, column)
  sums that atom's pieces. 24 bytes per pair on the device plus the partial sums (2.05 GB at 211
  atoms, 76.5 M pairs); the layout (a stable sort of the pairs by atom, on the host) takes
  0.03-4.2 s once per pair list.
- Written twice, as numba-cuda `@cuda.jit` and as CuPy `RawKernel` (CUDA C). The two give the
  same bits. Every evaluation repeated bit for bit; largest difference against the numba route
  3.6e-14 of the largest value at seg 32, 1.4e-14 at seg 128, 6.3e-15 at seg 512.
- Per evaluation, ms / cores replaced (numba route at 1 thread; 6 evaluations per job along the
  plain iteration):

  | job | atoms | pairs (M) | numba 1 core ms | numba-cuda seg 128 | numba-cuda seg 512 | CuPy seg 128 | CuPy seg 512 |
  |---|---|---|---|---|---|---|---|
  | PuNO5Cl3 TZVPD | 10 | 1.1 | 26 | 0.92 / 29 | 1.84 / 14 | 0.63 / 42 | 1.57 / 17 |
  | NpN6O18 TZVPP | 25 | 3.5 | 75 | 0.99 / 75 | 1.60 / 47 | 0.69 / 108 | 1.37 / 54 |
  | CmC16N8S8 TZVP | 38 | 9.1 | 198 | 1.54 / 128 | 1.86 / 106 | 1.11 / 179 | 1.62 / 122 |
  | CmC16N8S8 TZVPP | 38 | 9.4 | 203 | 1.55 / 131 | 1.85 / 110 | 1.12 / 182 | 1.60 / 127 |
  | BkC28H32 TZVPP | 61 | 19.7 | 374 | 3.68 / 102 | 2.34 / 160 | 2.52 / 148 | 2.04 / 183 |
  | AmC27N2H42I SVP | 73 | 23.8 | 447 | 4.22 / 106 | 2.51 / 178 | 3.09 / 145 | 2.21 / 202 |
  | NpC27N2H42I TZVPP | 73 | 24.1 | 448 | 4.20 / 107 | 2.55 / 176 | 3.15 / 142 | 2.23 / 201 |
  | NpSi6C33H63 TZVP | 103 | 33.3 | 626 | 6.23 / 101 | 3.11 / 201 | 4.41 / 142 | 2.73 / 229 |
  | AmC58H52N2S4 TZVP | 118 | 36.3 | 690 | 7.14 / 97 | 4.01 / 172 | 5.23 / 132 | 3.36 / 206 |
  | UC58H52N2S4 TZVPP | 118 | 36.1 | 680 | 7.70 / 88 | 3.44 / 198 | 5.19 / 131 | 3.06 / 222 |
  | UC72H60N3P6Se6 SVP | 148 | 47.4 | 894 | 9.28 / 96 | 6.71 / 133 | 6.31 / 142 | 5.72 / 156 |
  | UC84N3H114O9 SVP | 211 | 76.5 | 1455 | 14.32 / 102 | 13.77 / 106 | 9.82 / 148 | 9.20 / 158 |

  | route | E_m from the summed times | E_m: min / median / max |
  |---|---|---|
  | torch route (4fe75b1) | 6.2 | 5.2 / 6.1 / 6.5 |
  | numba-cuda, seg 128 | 99 | - |
  | numba-cuda, seg 512 | 134 | - |
  | numba-cuda, seg 128 below 15 M pairs, 512 above | 141 | 29 / 146 / 201 |
  | CuPy, seg 128 | 141 | - |
  | CuPy, seg 512 | 167 | - |
  | CuPy, seg 128 below 15 M pairs, 512 above | 179 | 42 / 182 / 229 |

- seg 32 is slower everywhere (59 and 96 from the summed times): kernel 3 then sums thousands of
  pieces per atom in one thread. Multiplying by 1 / sigma in place of dividing gives no
  consistent gain (from the summed times numba-cuda 139 against 141, CuPy 170 against 179;
  single cases -26% to +22%); not worth a value change.
- Where the time goes (CuPy, synchronized after each kernel), share / pieces / atoms / download:
  38 atoms 32 / 37 / 26 / 5% at seg 128; 211 atoms 20 / 75 / 5 / 1% at seg 512. [I] Kernels 2
  and 3 are bound by the length of one thread's sum on small jobs and by throughput on large
  ones; a two-level kernel 3 would let seg stay at 128.
- Environment. Neither package is in the generator env (numba 0.68.0, torch 2.11.0+cu130 with
  cuda-bindings 13.2.0). numba-cuda 0.30.4 needs cuda-core 1.3.1, which refuses cuda-bindings
  below 13.5 at import (pip does not catch it); torch accepts 13.5.1. Tested in an overlay venv
  (`--system-site-packages`, generator env untouched): numba-cuda[cu13] 0.30.4 (adds cuda-core,
  nvidia-nvvm, nvidia-cuda-cccl, cuda-bindings 13.5.1) and cupy-cuda13x 14.2.0 (no further
  packages; 14.3.0 wants nvmath-python). Both run kernels on torch tensors through the CUDA
  array interface with no copy and leave torch working. Cold start in a fresh process on the
  A100 node (packages on Lustre): numba-cuda 29-34 s (import, compile, first launch), CuPy 16 s
  (2.3 s of it after the import). On the workstation 0.6 s and 0.4 s.
- Reading [I]. With E_m of 134 or more and E_d = 41.5 the A100 term of R is
  1 / (32 (0.36 / 41.5 + 0.42 / 134)) = 2.6, above the cap 0.5 / (1 - 0.78) = 2.3: on openac
  the MBIS map no longer limits a GPU node with either toolkit, the 22% of a job that stays on
  the cores does, and of the two device terms the derivative pass is now three times the MBIS
  map. Open: 16 workers sharing an A100 (G4), how much of the MBIS share f_m is the map itself,
  and small jobs (29-42x at 10 atoms, a floor of about 0.6 ms per evaluation).

Download removal and G3 (2026-12-28, code at 55c50f5; local, torch CPU device):

- `gpu_kernels.orbital_products`: phi^2 times the occupations on the device, plus the squared
  values of selected MOs and the cts orbitals. `charge_engine.density` and the new `density_pass`
  (the full_set 0 grid pass of `run`) use it; `density_derivatives(phi2=columns)` returns only the
  Fukui frontier columns from the full_set 1 pass. The points x MOs array no longer comes to the
  host in either pass.
- Numba route: `charge_engine.run` byte-identical to trunk (a34ac4b) at full_set 0 and 1, with
  the Fukui functions, on the two fixtures. The column selection keeps the memory layout of
  `full[:, columns]` (column-major): a row-major copy changed the Fukui values by 1e-15 through
  the BLAS product.
- `gpu_kernels.mbis_map` behind the same switch (`_mbis_cycle`; the Jacobian and the objective
  stay on the host, 3-6% and 1.5% of fit time). Each point's terms are summed, then each atom's
  pairs within a chunk of 2^22 pairs (a permutation built once per pair list), then the chunks:
  no scatter-add, whose order is not fixed on CUDA. 16 bytes per pair on the device.
- tests/test_gpu_kernels.py (32 tests): the products, the column selection (bits and layout on
  the numba route), `density_pass` through the switch, the MBIS map along 12 plain iterations
  within 1e-11 of the largest value, repeated bit for bit, in one chunk and in many, and its
  device copy's lifetime; charge_engine.run at full_set 0 and 1 with Fukui through the switch.
- charge_engine.run at full_set 1, numba route vs device route, 6 jobs of 4-17 atoms: mbis
  within 8.4e-13 e, mbis_fuzzy_density 1.3e-12 e, hirshfeld, adch, cm5, becke, vdd 2.3e-13 e,
  elf_fuzzy 1.1e-13; one check fit 641 instead of 560 cycles (Mg2+ cluster, P1b), same selection.
- The engine suites pass on the numba route (116 tests with the kernel and version tests) and
  with `QTAIM_GEN_DEVICE=cpu` (91).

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
