# Engine performance plan (full_set 0 and 1)

Branch `perf/engine-phase0` (off feat/charge-engine ff92ee3, ENGINE_VERSION 10). Scope: the
charge, surface and QTAIM engines and the per-job orchestration at full_set 0 and 1. Out of
scope for now: full_set 2 (bader, laplacian_bond, other_esp beyond what a shared kernel gives
it), DDEC6 (own handoff: ddec6_density_grids_perf_handoff.md on perf/ddec6-density-grids) and
GPU work (after phases 0-3, decision P5).

Research of 2026-11-24 (six agents, local workstation, loaded machine, single timings +/- 15-30%):
reports, scripts and raw results in `data/engine_test_2026-11/perf_2026-11-24/` on the
workstation (git-ignored; `reports/*.md`).

## Where the time goes

Size-weighted over the OMol manifest atom-count histogram (3,986,738 jobs, mean 55.3 atoms),
at 4 threads per job, core-seconds = wall x 4. [I] from a measured 10-job ladder (5-342 atoms)
fitted per stage.

| full_set | mean core-s per job | largest stages (share of core-s) |
|---|---|---|
| 0 | 230 | fukui 18.5%, density 17.2%, surface grid 16.1%, QTAIM Newton search 14.3%, fuzzy_bond 8.6%, becke 6.8%, surface bisect 4.8%, ESP at CPs 3.1%, fixed per-process overhead 2.3%, native convert 2.5% |
| 1 | 1068 | chelpg 65.4%, ELF/IBSI derivative pass 7.8%, fukui 4.0%, density 3.7%, mbis_charge 3.5%, surface grid 3.5%, QTAIM search 3.1% |

91% of core-seconds are in jobs above 50 atoms. Thread scaling 1 -> 4 at full_set 0: whole
worker process 1.6-2.9x; serial or poorly scaling: surface polygonize/eliminate, QTAIM bond
paths and Newton search, fuzzy_bond, fukui. At full_set 0 one thread per job gives 1.4-2.5x
more jobs per core-hour than four (derived from separate 1- and 4-thread runs).

After phase 2b (2026-12-25), from the per-stage timers the engines record in provenance.json
(`engines.<engine>.timings_s`) and timings.json, full_set 1, 1 thread per job, summed over jobs. The
stage timers cover 1,732 of the 1,739 measured core-s per job on NERSC.

| stage | NERSC openac 440 (p2b_fix_128x1) | LRC tm_react 168 (p2b_branch_56x1) | LRC, without 3 slow MBIS jobs |
|---|---|---|---|
| MBIS charge fitting (selection) | 40.8% | 62.8% | 67.2% |
| density + derivatives pass (ELF/IBSI) | 36.2% | 13.7% | 18.9% |
| MBIS fuzzy refit | 0.9% | 14.1% | 0.8% |
| CHELPG | 4.3% | 3.6% | 5.0% |
| QTAIM engine | 7.2% | 1.8% | 2.4% |
| surface engine | 3.5% | 1.3% | 1.9% |
| fuzzy_bond | 2.9% | 0.8% | 1.1% |
| becke | 1.7% | 0.7% | 1.0% |
| mean core-s per job | 1,732 | 1,925 | 1,387 |

- MBIS charge fitting is broad, not a tail: its median share of a job is 41% (NERSC) and 53% (LRC).
  On NERSC it is 67-72% of jobs below 60 atoms; above 100 atoms the derivatives pass leads (43%,
  MBIS 30%).
- The LRC fuzzy refit share is three jobs: MOBH23_Ir4 (23,610 s, fixed by the 3a stall stop) and
  MOBH19_Re4 step37 (19,325 s) and step34; the two Re4 jobs also spend 22,800 and 25,280 s in MBIS
  charge fitting (the drift case, out of 3a scope).
- Consequences [I]: MBIS selection is the largest CPU target at full_set 1; the derivatives pass is
  the GPU target (P5); 3b (QTAIM, 2-7%) is worth about 1-3% of a full_set 1 job.

full_set 0 after phase 2b + 3a (NERSC openac 440, p3a_l0_128x1, m5168 job 64092071, 1 thread per
job, 2026-12-28): 653 core-s per job, wall 3,609 s, 656 jobs per hour steady state, peak worker RSS
1.47 GB. Reweighted column [I]: per-stage power law in atom count fitted over the 440 jobs (10-211
atoms), scaled to the sample mean, averaged over the OMol histogram (6.7% of OMol below 10 atoms
and 1.0% above 211 are extrapolated). openac jobs are actinide complexes with more basis
functions per atom than typical OMol, so the reweighted seconds are an upper estimate; the shares
are the usable part.

| stage | share, openac 440 | share, OMol-reweighted [I] | s per job, reweighted [I] | exponent |
|---|---|---|---|---|
| density | 39.3% | 38.0% | 157 | 1.39 |
| QTAIM engine | 22.0% | 20.4% | 84 | 1.67 |
| native convert | 10.2% | 13.2% | 55 | 0.37 |
| surface engine | 11.4% | 12.1% | 50 | 0.92 |
| fuzzy_bond | 9.5% | 9.1% | 38 | 1.41 |
| becke | 4.7% | 4.2% | 17 | 1.97 |
| fukui | 1.1% | 1.1% | 4.5 | 1.37 |
| mean core-s per job | 653 | | 412 | |

- Density is the largest full_set 0 stage and is the same work as the derivatives pass at
  full_set 1 (P5 GPU target). QTAIM is about 20% at full_set 0 against 7% at full_set 1, so 3b is
  worth more at level 0 than the 1-3% above.

## Expected gain [I]

Per-stage factors are prototype measurements; combining them assumes they are independent.

| | bitwise only | + roundoff-level | + value-changing (phase 3) |
|---|---|---|---|
| full_set 0, code | 1.31x | 1.53x | 1.63x |
| full_set 0, x 1 thread per job (1.4-1.6x) | 1.8-2.1x | 2.1-2.4x | 2.3-2.6x |
| full_set 1, code | about 1.05x | 3.5x | 3.75x |

The full_set 1 gain is the CHELPG ESP kernel (65% of the cost, 14-19x in a prototype).

## Decisions (2026-11-24)

| # | Question | Decision |
|---|---|---|
| P1 | Roundoff-level changes (summation order, GEMM partition; at most about 1e-12 relative on stored values) | Allowed without an ENGINE_VERSION `changed` entry; validation compares with that tolerance instead of exact equality. A change above it is value-changing and follows the usual rule |
| P1a | (2026-11-26) Quantities fitted to a roundoff-level input, e.g. CHELPG charges from an ESP within 1e-12 relative (the fit's condition number amplifies it) | Roundoff-level too: up to 1e-9 e on fitted charges, no ENGINE_VERSION entry (ESP kernel: 6.4e-11 e on the 99-job set) |
| P1b | (2026-11-26, widened 2026-11-27) Iterative fits whose stopping rule is coarser than roundoff, e.g. the MBIS fuzzy refit (stops when no population moves more than 1e-8 e in one step) | A roundoff-level input change can change the iteration count and the stopping point; differences up to the fit's convergence floor are accepted with no ENGINE_VERSION entry, for all systems. Measured: LRC tm_react mbis_fuzzy_density 3.6e-7 e; NERSC openac 3.3e-5 e on one Pu nitrate, where trunk is the one 3.3e-5 e from the fixed point and the branch 3.6e-9 e (phase 2.2/2.3 results) |
| P1c | (2026-11-27) The MBIS stopping rule itself | Change it (value-changing, ENGINE_VERSION entry): see Phase 3 |
| P2 | Threads per job on the clusters | 1 thread per job, many jobs per node. Lands with phase 1: in the local layout the native conversion and ORCA parse of every job run in the one parent process under its GIL, which 128 single-thread jobs per node would saturate |
| P3 | Value-changing options (MBIS stalled-check stop, QTAIM seed thinning + capture radius, bond-path step 0.10 Bohr) | Evaluate each: measure how far stored values move, then decide per option |
| P4 | Surface narrow band: point-level (roundoff, about 2.5x on ALIE) or block-level (bitwise, 1.6x) | Measure how much the derived surface values differ under the point-level variant, then decide. Decided 2026-11-27: point-level (same mesh on 99 of 99 jobs, stored values within 2.9e-14 relative; phase 2.4 results) |
| P5 | GPU | After phases 0-3 |
| P6 | (2026-11-27) Phase 2.4-2.6 order and packaging | 2.5 QTAIM, then 2.4 surface, then 2.6 MBIS; 2.6 lands together with the P1c stopping rule under one ENGINE_VERSION bump; one branch (perf/phase2b), one cluster run and one PR at the end |

## Phase 0: per-job overhead (bitwise, this branch)

| # | Item | Measured cost | Change |
|---|---|---|---|
| 0.1 | `esp.HBOUND_W` built at import by 40,010 Python-level kernel calls | 0.67 s per process that imports the engines (part of the 0.94 s `esp.py` import) | store the 11 values; a test recomputes them |
| 0.2 | The Fukui molden read: a header pass over the whole file, then a second line-by-line pass | 0.79 s (53 atoms), 2.1 s (110), 5.4 s (178), 19.7-20.0 s (227, 342), serial | one read; [MO] headers located by regex; coefficient blocks parsed only for the kept orbitals; same float() conversion. The native converter uses the same reader (0.42 s at 53 atoms, 10.9-12.1 s at 227-342) |
| 0.3 | orca.wfx parsed three times per job (QTAIM, charge, surface engines) | 2 extra reads: 0.03 s (36 atoms) to 2-2.8 s (227, 342) | one parse per process, shared read-only |
| 0.4 | Cold numba cache | 18-29 s per process that compiles | dropped: the cache sits next to the sources in a writable checkout, so it is cold once per checkout and CPU type (about 128 x 25 s, one core-hour, per node type and checkout); persistent workers (phase 1) compile once per worker. A checkout on a read-only filesystem would compile in every process: keep checkouts writable or set NUMBA_CACHE_DIR |

Phase 0 results (2026-11-24, local, measured):

- 0.1: `import qtaim_gen.source.core.esp` 1.11 s -> 0.23 s; the values are pinned (equal on this
  machine; test_esp checks them against `_hermite_bound_weights()` to 1e-12 relative).
- 0.2: the reader streams the file in 16 MB chunks (`_molden_scan`): sections ("[") and orbital
  headers ("=") are found with `find` (coefficient lines contain neither), and the byte span of
  each orbital's coefficient lines is recorded; the kept orbitals' spans are then read and parsed
  with the same `float()`/`int()` per token. A block whose lines do not all have two fields, or
  that repeats an index, takes the line-by-line rule. Memory stays at one chunk plus the kept
  coefficients (peak RSS 209 / 605 MB on a 120 / 1954 MB molden in window mode, the old streaming
  reader 175 / 591 MB); no memory map, which would turn a file truncated during the read into
  SIGBUS. Old (git HEAD) and new readers return identical dicts on all 106 distinct local moldens
  (0.1-1954 MB), in every mode (occupied, Fukui window, mwfn_h_compat, keep_virtuals below 200 MB),
  and identical `molden_mo_headers`, also at chunk sizes of 997 B to 64 MB on the fixtures and
  edited variants. Fukui window read: 1.45 -> 0.41 s (120 MB), 7.5 -> 1.6 s (649 MB), 24.5 -> 5.4 s
  (1954 MB). Converter (occupied orbitals): 0.79 -> 0.23 s (120 MB), 13.3 -> 2.8 s (1954 MB).
- 0.3: `omol._load_wfx` (one entry per thread, keyed on the file's path, inode, size and mtime;
  the basis is built on first use, after the QTAIM engine's ECP-without-EDF check);
  `charge_engine.run(load=...)`; `_run_engines` releases it after the in-process engines. The
  engines label the stage `load_shared` when they get the shared parse. A test runs the three
  engines in process and checks one parse, arrays equal to a fresh read, and the release.
- Engine outputs, trunk (c7672fc) vs this branch, in process at 4 threads: every JSON and
  CPprop.txt identical on 5 jobs (12-53 atoms, full_set 0, and 12 atoms at full_set 1; 79 files).
- Test suite: 1725 passed, 83 skipped, 2 failed (test_critic2 end-to-end tests that need the
  git-ignored data/ tree inside the checkout; they fail the same way on trunk).

## Phase 1: persistent workers and 1 thread per job (this branch)

Implemented:

- `--type_runner local` now runs `parsl_configs.local_process_config`: a HighThroughputExecutor on
  a LocalProvider with `n_threads // n_threads_per_job` worker processes, `cpu_affinity="block"`,
  `NUMBA_NUM_THREADS = n_threads_per_job` and single-threaded BLAS per worker. The engines run in
  the worker (no child per folder), and native conversion and the ORCA parse of different folders
  run in parallel instead of under one parent GIL. The interchange and worker pool start through
  the running interpreter, so an env that is not activated works. The old layout (threads of one
  process, an engine child per folder) stays as `--type_runner local_threads`.
- `--n_threads_per_job` defaults to 1 (decision P2). The earlier Multiwfn profiling study also had
  16 x 1 thread ahead of 4 x 4 (206-227 s vs 224-252 s for 16 droplet jobs).
- DDEC6 runs in a child of its own in every layout, also where the other engines run in process
  (its density grids are the likeliest step to be killed for memory, which would take the worker).
- A folder whose worker dies fails alone: the runner logs it, goes on, and exits 1 at the end
  (Parsl fails the task with WorkerLost and replaces the worker). Its `.processing.lock` stays
  until the 8 h stale-lock threshold, as after a preemption.
- Before an engine recomputes, its timings and provenance entries are dropped
  (`omol._drop_engine_records`; permanent skips stay) and written again on success, so a worker
  killed mid-engine leaves nothing that vouches for half-written outputs (the child-process
  layout had this cleanup in `_run_engines` only).
- Workers are capped at the CPUs the process may run on (parsl's block affinity stops every
  worker when there are more workers than CPUs); the runner prints a warning.
- The 1-thread default also applies to `--type_runner hpc` and `flux`, where it sets workers per
  node (for example 256 instead of 64 on a 256-thread ALCF node); batch scripts that want 4 threads
  per job pass `--n_threads_per_job 4`.
- Between jobs: the per-folder logger is torn down by `workflow.teardown_logger` (already), the
  shared wfx is released by `_run_engines` (phase 0). Workers are not recycled: Parsl's
  HighThroughputExecutor has no per-worker task limit, so memory growth is measured first.
- `scripts/nersc/actinide_test.slurm`: 128 jobs x 1 thread, `--cpus-per-task=256` (Perlmutter
  counts logical CPUs; 128 gave 64 physical cores).
- `scripts/perf/throughput_{nersc,lrc}.slurm` + `summarize_throughput.py`: one whole node per
  jobs-per-node x threads mix (NERSC 128x1, 64x2, 32x4, 256x1; LRC lr7 56x1, 28x2, 14x4) on the same
  job list, each into its own tree; jobs per hour over the run and its steady state, seconds and
  core-seconds per job, peak worker and node RSS from a 15 s sampler.

Local check (13 ORCA 6 jobs, 8 workers x 1 thread, full_set 0, both engines): every output identical
between `local_threads` and `local` except the `_meta.qtaim_engine.seconds` timing; wall 157.8 s vs
151.3 s, sum of per-job times 504 s vs 486 s, parent RSS 657 MB vs 108 MB. One 142-147 s job sets
the wall time, so this scale cannot show the parent-GIL limit; the cluster runs measure it.

NERSC Perlmutter CPU node (2026-11-25, array 61997706, branch at 7c9681a): the 440-job openac
sample (X2C actinide complexes), full_set 0, both engines, one whole node per mix. All 440 folders
completed and validated in every mix, and every output (3,520 json and CPprop.txt files) is identical
between the three mixes apart from timing fields.

| mix (workers x threads) | wall s | jobs per node-hour (run / steady) | median s per job | core-s per job (median / mean) | peak worker / node RSS GB |
|---|---|---|---|---|---|
| 128 x 1 | 4102 | 386 / 504 | 499 | 499 / 810 | 1.34 / 75.1 |
| 64 x 2 | 5647 | 281 / 316 | 399 | 798 / 1355 | 1.50 / 47.3 |
| 32 x 4 | 9943 | 159 / 175 | 371 | 1482 / 2524 | 1.75 / 30.7 |

128 x 1 gives 2.4x the jobs per node-hour of 32 x 4 over the whole run and 2.9x in the steady state
(the run figure includes the tail of the last long jobs); a job takes 1.35x longer at 1 thread than
at 4. Peak node memory is 75 GB of 512 GB. Steady state = completions between the 10th and 90th
percentile of completion times.

LRC lr7 node (2026-11-26, array 28217305, branch at 6632da2): the first 168 jobs of the tm_react
slice (engine_test/jobs.txt), full_set 0, both engines, one whole node per mix. All 168 folders
completed in every mix; all 168 validated in the 56 x 1 tree (cross-mix identity not checked on LRC).

| mix (workers x threads) | wall s | jobs per node-hour (run / steady) | median s per job | core-s per job (median / mean) | peak worker / node RSS GB |
|---|---|---|---|---|---|
| 56 x 1 | 1137 | 532 / 678 | 325 | 325 / 307 | 0.81 / 28.3 |
| 28 x 2 | 1704 | 355 / 437 | 264 | 528 / 482 | 0.92 / 17.3 |
| 14 x 4 | 2769 | 218 / 239 | 237 | 947 / 863 | 0.96 / 9.9 |

56 x 1 gives 2.4x the jobs per node-hour of 14 x 4 over the run and 2.8x in the steady state, the
same ratio as on NERSC; a job takes 1.37x longer at 1 thread than at 4.

## Phase 2: kernels (roundoff-level, one routine per PR, cluster validation once per routine)

| # | Item | Prototype | Parity |
|---|---|---|---|
| 2.1 | Exact ESP kernel: pairs outer over 32-64 Morton-sorted points, vectorized asymptotic Boys branch, table branch for near lanes, numba error_model="numpy"; also serves ESP at QTAIM CPs and other_esp | 14-19x on CHELPG ESP | ESP within 7e-14 a.u., CHELPG within 5e-12 e |
| 2.2 | Charge full_set 0 package: Fukui virtuals from the density pass's primitive block, two-phase Becke, column-major primitive kernel | 1.31x charge engine | bitwise |
| 2.3 | Charge full_set 1: one block pass for density, ELF/IBSI derivatives and Fukui (needs the open-shell reductions) | 1.31-1.39x on those stages | roundoff |
| 2.4 | Surface narrow band (P4 decides the variant) | ALIE 1.6x (block) / 2.0-2.85x (point) | bitwise / roundoff; seeding needs the 99-job mesh check |
| 2.5 | QTAIM: drop bitwise-duplicate seeds, one Newton batch across stages, rho/gradient/Hessian-only kernel | 1.28x QTAIM step | roundoff; CP sets identical on 89 jobs |
| 2.6 | MBIS: chord iteration with the analytic Jacobian for the fuzzy refit and for check fits converging to the default's fixed point | fuzzy refit about 10x | within 1.6e-7 e (inside the spread of the three guesses) |

Phase 2.1 results (branch perf/esp-kernel, 2026-11-26): `esp._esp_e_blocked` is the
`boys_mode="exact"` path of `electrostatic_potential` (CHELPG, ESP at QTAIM CPs, other_esp);
"reference" and "multiwfn" keep the per-point kernel. Orders 3-6 are straight-line code in
`core/esp_contract.py`, generated by `scripts/gen_esp_contract.py` (a test checks it is current).
The far-field thresholds `FAR_T` are pinned (a test recomputes them with scipy).

- Against the per-point exact kernel at the same points (local, 1 thread): ESP within 2.8e-14 a.u.,
  8.4e-16 relative, on the 2 fixtures, a 12-atom, a 36-atom and a 39-atom job; 18-26x faster; built
  for Zen 3 (`NUMBA_CPU_NAME=znver3`, no AVX-512) 18-25x and the same differences.
- 99-job set (`chelpg/list99.txt`: 87 wfx_pull, 12 nitrates), old and new kernel in one process:
  CHELPG charges max |dq| 6.35e-11 e (median over jobs 3.1e-13 e; the fit's condition number,
  1e4-1e6, amplifies the 1e-16-level ESP differences); CHELPG 5041 s -> 244 s summed at 1 thread
  (20.6x; 14.9-23.7x per job above 2 s). ESP surface (other_esp): at most 13 fields change per job,
  the largest by 1.07e-11 relative (a 1.0e-4 a.u. average moving 1.1e-15 a.u.), no positive or
  negative area changes; 7367 s -> 730 s (10.1x; the mesh is unchanged). Fields that are NaN (no
  negative or no positive surface) are NaN in both.
- Output independent of thread count and block size (bitwise, tested).
- QTAIM (cp_search.analyze) with the old and new kernel on 12, 36 and 39 atoms: identical CP sets and
  every other property, esp_e within 4.8e-16 relative (esp_total within 5.7e-13, where it nearly
  cancels); the 39-atom QTAIM step 5.1 s -> 3.9 s.

Phase 2.2 / 2.3 results (branch perf/esp-kernel, 2026-11-26), charge_engine.run old (trunk) vs new
in one process, 1 thread, the ESP kernel already in both:

- 2.2, bitwise: `_primitive_block` and `_primitive_block_derivs` on strips of 64 points with the
  point loop innermost (same products in the same order, dropped primitives +0.0): 1.24-1.42x and
  1.16-1.20x on real blocks, identical including signed zeros; the derivative kernel also serves the
  QTAIM Newton search. Fukui orbitals from the density pass's primitive values
  (`orbital_values(cts=...)`). Two-phase `_becke` (np.argsort kept for ties). full_set 0: every
  routine bitwise identical on 5 jobs; 1.37-1.40x with Fukui (Fukui 0.60 -> 0.05 s at 12 atoms),
  1.05-1.15x without a molden.
- 2.3, roundoff: at full_set 1 one `density_derivatives` pass gives the density, spin, ELF/IBSI
  inputs and the Fukui orbitals (`phi2=True, cts=...`). Charges move by at most 9.6e-14 e, Fukui
  values 1.1e-16, mbis_fuzzy_density 4.2e-12 e (a fit, P1a), CHELPG fit diagnostics in the last
  digits; full_set 0 schemes from a full_set 1 run therefore differ from a full_set 0 run in the
  last digits. full_set 1 1.15-1.20x on 4 jobs (12-53 atoms).
- Engines in process (QTAIM, charge, surface), trunk vs branch on 5 jobs: every full_set 0 output
  identical, CPprop.txt included (the ESP kernel's differences are below its print precision).
- The bitwise claims assume numba without Intel SVML (numba >= 0.62 has none; the generator env on
  the workstation and on NERSC has 0.68.0): with SVML the strip kernels' vectorized exp need not
  match scalar libm exp, and charge_engine logs a warning at import. The throughput scripts print
  numba's version and USING_SVML. At full_set 1 the merged pass is timed as `derivatives` (density
  near 0 there). tests/test_charge_kernels.py pins the strip kernels and the two-phase Becke weights
  to the point-by-point versions they replaced, bit for bit.
- LRC lr7, tm_react full_set 1, 56 jobs x 1 thread per node, trunk (713c907) vs branch (5e108b6),
  both numba 0.68.0 without SVML, values on the jobs both trees had finished (trunk still running
  4): charge.json mbis bitwise identical; adch, becke, hirshfeld, cm5, vdd within 1.3e-13 e; chelpg
  1.0e-10 e (P1a); Hirshfeld, Becke and Fukui fuzzy within 1.2e-13 e; bond.json bitwise identical;
  qtaim.json within 1e-10 (last printed digit); mbis_fuzzy_density 3.6e-7 e and mbis_fuzzy_spin
  1.9e-8 e from a different refit cycle count (P1b). Largest single-job timing changes: CHELPG
  2355 -> 122 s (Pt, 19x), Fukui 92 -> 6 s. MBIS charge fitting dominates the slowest jobs (9629 s
  trunk, 8613 s branch on a Ru4 job), which makes 2.6 the main level-1 target on tm_react.
  Throughput (trunk rebuilt from rss.log start and its last completion, because the 12 h limit
  killed it with 167 of 168 done):

  | tree | done | jobs/node-hour, steady | median job | mean core-s/job | peak node RSS |
  |---|---|---|---|---|---|
  | trunk | 167 | 66.2 | 2472 s | 3572 (167 jobs) | 36.0 GB |
  | branch | 168 | 83.8 (1.27x) | 1145 s (2.16x) | 2683 (168 jobs) | 41.0 GB |

  Whole-run jobs/hour (17.3 trunk, 14.4 branch) is set by one job and not comparable:
  MOBH19_Re4_Charge4_UHF3_..._rev_step37_4_4 took 42058 s on the branch, 41432 s of it in MBIS, with
  both fits at their cycle caps and unconverged (charge 43130 evaluations, 22641 s; fuzzy refit 21000,
  18791 s); trunk had not finished it at 12 h. The gain is smaller than on NERSC because MBIS charge
  fitting, untouched here, is a large share of tm_react full_set 1.
- NERSC Perlmutter, openac 440 full_set 1, 128 jobs x 1 thread per node, trunk (713c907) vs branch
  (f53dfb8; the later review fixes change no values), numba 0.68.0 without SVML, all 440 jobs in
  both trees, no structural differences:

  | tree | wall | jobs/node-hour | steady | median job | mean core-s/job | peak node RSS |
  |---|---|---|---|---|---|---|
  | trunk | 21077 s | 75.2 | 105.2 | 2794 s | 3882 | 91.1 GB |
  | branch | 10967 s | 144.4 (1.92x) | 190.1 (1.81x) | 1793 s | 2265 | 108.9 GB |

  Values: charge.json mbis bitwise identical; adch, becke, hirshfeld, cm5 within 2.6e-12 e, vdd
  1.2e-13 e; chelpg 7.1e-11 e (P1a); Hirshfeld and Becke fuzzy within 2.3e-13 e; qtaim.json and
  qtaim_cp.json within 1e-9 (last printed digit); mbis_fuzzy_density 3.3e-5 e (4.2e-7 relative) and
  mbis_fuzzy_spin 3.0e-7 e, refit cycle count different on 36 of 440 jobs (384 -> 281 on a Pu
  nitrate). Accepted under P1b (widened 2026-11-27), see below.
- MBIS convergence floor (2026-11-27): charge_engine.run full_set 1 (CHELPG stubbed) with trunk and
  branch code at MBIS_TOL 1e-8 and 1e-11, on 6 local nitrates (Th, U, Np x2, Pu x2; X2C-TZVPall
  R2SCAN) and on the 5 openac jobs with the largest mbis_fuzzy_density difference (wfx rebuilt from
  the raw gbw with orca_2mkl + native convert; reproduces the stored 3.3e-5 e). At 1e-11 trunk and
  branch agree within 2.3e-10 e on all 11; at 1e-8 the trunk-branch difference is never above the
  larger of the two distances to the 1e-11 solution. Worst job, mbis_fuzzy_density (e):

  | job | trunk vs branch (1e-8) | trunk 1e-8 vs 1e-11 | branch 1e-8 vs 1e-11 | 1e-11 trunk vs branch | fuzzy cycles t / b / t 1e-11 / b 1e-11 |
  |---|---|---|---|---|---|
  | openac PuN3O9Cl3 spin 3 R2SCAN TZVP | 3.3e-5 | 3.3e-5 | 3.6e-9 | 2.2e-11 | 384 / 281 / 153 / 130 |
  | openac ThN6O18 WB97M-V SVP | 4.2e-7 | 6.5e-7 | 2.2e-7 | 2.3e-10 | 102 / 97 / 166 / 133 |
  | local PuNO5Cl3 spin 3 | 1.6e-8 | 7.2e-8 | 5.6e-8 | 4.2e-11 | 79 / 80 / 98 / 102 |

  The stored MBIS charges (bitwise identical between trunk and branch) sit up to 2.5e-7 e from
  their 1e-11 solution. The per-step stopping rule can stop a slow refit 3.3e-5 e short of its
  fixed point (trunk on the Pu nitrate), which Phase 3 addresses.

Phase 2.5 results (branch perf/phase2b, 2026-11-27), QTAIM engine, roundoff:

- `density_derivatives(extras=False)`: rho, gradient and Hessian only, by the same operations as
  the full call (bitwise, tested); used by the Newton steps, the final eigenvalues and the bond-path
  start.
- Engine-mode search: seeds bitwise equal to an earlier seed are dropped (`_dedup_stages`; the
  nuclei are kept whole), and every non-nuclear stage runs as one Newton batch; per-stage
  statistics come from each seed's stage label and gain `duplicate_seeds`. Multiwfn-parity mode
  (seeds="multiwfn") is unchanged.
- `_morton_order`: the key is built in a numba loop instead of 60 numpy operations (same order,
  tested; 1-32 points about 5 us instead of about 139 us). Skipping the sort for small calls was
  rejected: the row order changes GEMM rounding (115 of 256 small calls not bitwise).
- cp_search.analyze, trunk (c44a3f8) vs branch on 89 jobs (the 87-job set plus 54 and 110 atoms):
  CP types and counts, bond-path atoms and ends, Poincare-Hopf sums identical on all 89; positions
  within 1.1e-14 Bohr; properties within 1e-14 of each job's largest value, except ellipticity
  (9.2e-13 absolute on 3.58), spin (1.1e-16 absolute) and the gradient at CPs (6.3e-15 absolute,
  i.e. zero); all below CPprop.txt's 10 printed digits. Newton evaluations 0.865 of trunk.
- One core, best of 2, analyze (search alone): 12 atoms 0.230 -> 0.142 s, 1.62x (1.88x); 39 atoms
  Cs 4.45 -> 3.43 s, 1.30x (1.68x); 54 atoms V4 5.38 -> 3.76 s, 1.43x (1.50x); 110 atoms 26.8 ->
  20.9 s, 1.29x (1.32x).

Phase 2.4 results (branch perf/phase2b, 2026-11-27), surface engine narrow band, roundoff (P4):

- `molecular_surface(band=True)` (default; band=False is the full box, Multiwfn's way): a
  coarse scan of every 4th grid plane seeds the cubes the surface cuts; tracking evaluates the
  corners of every cut cube and its 26 neighbours until nothing new is needed; each unevaluated
  6-connected region takes the class (1.0 inside, 0.0 outside) of the evaluated points it touches,
  and a region touching both is evaluated. Each needed point is evaluated with the primitive groups
  of the full grid's block it belongs to (same columns; the product over fewer rows rounds
  differently). Not provable: a closed surface piece lying inside one coarse cell (0.8 Bohr at the
  ALIE spacing) between evaluated points would be missed. Surface meta gains `band` (point counts).
- 99-job set (1 thread, 12 jobs at a time), full box vs block variant vs point variant:

  | function | variant | mesh counts differ | outputs not bitwise | grid stage | whole function | points evaluated |
  |---|---|---|---|---|---|---|
  | ALIE | block | 0 | 0 | 603 -> 332 s (1.82x) | 831 -> 553 s (1.50x) | median 47% |
  | ALIE | point | 0 | 6 | 603 -> 136 s (4.42x) | 831 -> 355 s (2.34x) | median 15% |
  | ESP | block | 0 | 0 | 294 -> 176 s (1.67x) | 828 -> 701 s (1.18x) | median 52% |
  | ESP | point | 0 | 25 | 294 -> 79 s (3.74x) | 828 -> 590 s (1.40x) | median 19% |

  Point variant, largest changes: ALIE_Overall_skewness 2.9e-14 relative, ESP_Overall_skewness
  3.7e-15, ESP variances and balance of charges 2.3e-15 or less, areas 1.5e-16. The point variant
  was kept (P4) and the block variant removed. The ESP surface gains less because the ESP at the
  vertices, untouched here, is most of its time.
- Cavity miss found by the NERSC run (2026-11-28): 9 of 440 openac jobs (Cp, COT and semiquinone
  actinide complexes) lost a closed ALIE surface piece, area 1.2-3.1 Bohr^2 smaller, ALIE maximum
  changed on 2 (15.74 -> 11.74 eV); 1 of 168 LRC jobs (MOBH19_Ru4, 0.39 Bohr^2). The piece is a
  low-density cavity in a pocket between ligand H atoms (x2c_UC39H63 spin 4 SVP: 1.0 x 0.8 x 0.8
  Bohr, minimum rho 9.4e-4, all 48 coarse points around it inside at 1.08 x ISOVALUE or more).
  Fix: coarse points that are local density minima over their 26 coarse neighbours, inside and
  below BAND_EXTREMUM_FACTOR (10) x ISOVALUE, also seed the 8 coarse cells around them (and, for
  islands, local maxima outside above ISOVALUE / 10); surface meta `band` gains
  `extremum_seeds`. A piece whose density extremum does not show on the coarse lattice is still
  not seen. Checks: the 9 NERSC jobs give the full box's cut cubes exactly (1-8 seeds per job);
  the 99-job set keeps the same mesh as the full box for ALIE and ESP (6 and 7 seeds over the
  set, outputs within 2.9e-14 relative); cost on the 10 largest local jobs 80.08 -> 80.26 s
  (0.2%); synthetic test with a cavity inside one coarse cell, which the band without the seeds
  misses.

Phase 2.6 results (branch perf/phase2b, 2026-11-28), MBIS chord fit and distance stopping rule
(P1c), value-changing, ENGINE_VERSION 11 (MBIS_FAMILY):

- Analytic sparse Jacobian of the MBIS map in (log populations, log widths)
  (`_mbis_jacobian_matrix`, checked against finite differences); chord iteration
  x <- x + (I - J)^-1 (G(x) - x) with one factorization (`_mbis_chord`). A fit switches to the
  chord when its per-step change is below MBIS_CHORD_SWITCH (1e-3); a check fit within
  MBIS_CHORD_NEAR (0.1 in log parameters) of the default fit's fixed point borrows the default's
  Jacobian; the fuzzy refit starts from the charge fit with its Jacobian.
- Stopping rule: the chord step (estimated distance to the fixed point) below MBIS_TOL (1e-8 e in
  populations, 1e-8 relative in widths). After two failed chords the old per-step rule applies.
  The meta records which rule each fit met (`mbis_stop_rule`).
- 113-job set (1 thread, 12 jobs at a time), trunk (0014371) vs branch vs a 1e-12 step-rule
  reference continuing trunk's iteration. Selection identical on all 113. Rule met: selected charge
  fit distance 109 / step 4, fuzzy refit distance 112 / step 1. Distance to the reference (e):

  | quantity | trunk max | trunk median | trunk jobs > 1e-8 | branch max | branch median | branch jobs > 1e-8 |
  |---|---|---|---|---|---|---|
  | charges | 4.6e-5 | 2.3e-8 | 78 | 3.1e-4 | 6.9e-12 | 3 |
  | fuzzy-refit charges | 1.6e-7 | 2.9e-8 | 72 | 8.2e-5 | 1.2e-11 | 3 |
  | fuzzy-refit shell populations | 2.9e-5 | 1.4e-7 | 109 | 2.1e-3 | 5.8e-11 | 3 |

  | cost | trunk | branch | ratio |
  |---|---|---|---|
  | selection, map evaluations | 189793 | 174385 | 1.09x |
  | fuzzy refit, map evaluations | 6498 | 2419 | 2.69x |
  | selection + fuzzy refit, s | 6371 | 5855 | 1.09x |
  | fuzzy refit, s | 401 | 120 | 3.34x |

  The selection gains little because stalled check fits (Phase 3) dominate it.
- Fixed-point clusters on actinides (accepted 2026-11-28): the branch maxima are PuNO5Cl3 spin 1
  (charges 3.1e-4 e), PuNO5Cl3 spin 3 (fuzzy refit 8.2e-5 e, outermost Pu shell 2.1e-3 e) and
  UN3O11 R2SCAN (fuzzy refit 7.5e-6 e). Both the branch and the reference end points are fixed
  points (fresh-Jacobian distance 1e-11 to 3e-10); the residual on the line between them is a
  sawtooth with jumps, so the map (with Multiwfn's density cutoffs, MBIS_DENCUT and the reach
  limits) is discontinuous there, and a nearly flat direction (smallest singular value of I - J
  about 1.7e-3) leaves a cluster of fixed points whose objectives differ by at most 4e-9 relative
  (below MBIS_TIE_REL; the branch's is the larger in all three). Which one a fit reaches depends on
  its path: actinide outer-shell populations are reproducible to about 1e-3 e and charges to about
  3e-4 e whatever the stopping rule. The reference matches trunk on these jobs only because it
  continues trunk's iteration. Sm3Ir3 (4.6e-5 e) is the same case for trunk and branch alike.
- Per-guess convergence vs trunk: 298 both, 37 neither, 3 trunk-only failures now converge, 1
  trunk-only success now fails (rmechdb_1392 x0.6 check fit, Mg shell near merging, |d| / |r|
  about 600): the 1e-12 reference fails it too, trunk's step rule passed about 6e-6 short of the
  fixed point. Selection unchanged.

Phase 2b cluster run (2026-11-28/29), trunk (c44a3f8) vs branch, full_set 1, 1 thread per job:

- NERSC Perlmutter, openac 440, 128 x 1: the branch at 3b59c2c lost the ALIE cavity on 9 jobs
  (phase 2.4 results); rerun at 2f3c5b7 with the extremum seeds. All 440 validated in every tree.
  Fixed branch vs trunk: no job with an ALIE area or maximum difference above 1e-9 (areas within
  4.5e-13 Bohr^2); charge.json mbis 1.6e-4 e and mbis_fuzzy_density 3.3e-5 e (the accepted
  actinide fixed-point clusters, 2.6 results); qtaim within 1e-10. Branch vs fixed branch: only
  ALIE changed (MBIS, CHELPG and the other charges bitwise).

  | tree | wall | jobs/node-hour | steady | median job | mean core-s/job | peak node RSS |
  |---|---|---|---|---|---|---|
  | trunk | 10452 s | 151.5 | 197.9 | 1851 s | 2216 | 111.7 GB |
  | branch (3b59c2c) | 8007 s | 197.8 (1.31x) | 248.7 (1.26x) | 1499 s | 1743 | 110.9 GB |
  | fixed branch (2f3c5b7) | 8081 s | 196.0 (1.29x) | 242.8 (1.23x) | 1509 s | 1739 (1.27x) | 108.4 GB |

- LRC lr7, tm_react 168, 56 x 1, branch at 3b59c2c: all 168 validated in both trees. The one ALIE
  difference (MOBH19_Ru4, 0.39 Bohr^2) is the cavity miss: at 2f3c5b7 its band mesh equals the full
  box (3 extremum seeds). Otherwise charge.json mbis 4.3e-6 e, mbis_fuzzy_density 1.1e-6 e,
  mbis_fuzzy_spin 1.4e-8 e, qtaim within 1e-11.

  | tree | wall | jobs/node-hour, steady | median job | p90 job | mean core-s/job | peak node RSS |
  |---|---|---|---|---|---|---|
  | trunk | 43408 s | 85.6 | 1122 s | 4834 s | 2651 | 40.8 GB |
  | branch | 43975 s | 125.9 (1.47x) | 1004 s (1.12x) | 3037 s (1.59x) | 1931 (1.37x) | 41.1 GB |

  Whole-run jobs/hour (13.9 trunk, 13.8 branch) is set by MOBH19_Re4 step37 (41794 s trunk, 42572 s
  branch): both MBIS fits still run to their caps unconverged in both trees (charge about 43100
  evaluations, fuzzy refit 21000), so the 2.6 chord and distance rule do not help it.
- Known slow case (accepted for this PR, 2026-11-30): MOBH23_Ir4 (tm_react) fuzzy refit 35
  evaluations on trunk, 21000 (cap, 23610 s) on the branch. Trunk's default charge fit did not
  converge and the tie rule selected the sigma_x0.6 fit with the Ir shells merged 6 -> 5; the
  branch's default fit converges by the step rule (objective 1.3e-7 higher than trunk's selection)
  and is selected. Continued 7000 plain cycles past its stop on the charge grid it moves 1.8e-9 e
  per step (charges 2.3e-7 e in total, objective 5e-12 relative, the Ir width gap fixed at 0.0125,
  above MBIS_MERGE_DETECT): a nearly flat direction, not an early stop. On the main grid the same
  direction moves 3.4e-8 e per step, above MBIS_TOL, so the fuzzy refit never meets a rule; trunk's
  algorithm from the branch's state stalls the same way. Stored values agree with trunk (above).
  Fix: the MBIS stall stop, first in Phase 3.
- Review fixes (2026-12-01): a Jacobian that cannot be built counts as a failed chord, so the step
  rule still applies after two (before, such a fit ran to its cap; no validation job reached it);
  the band evaluates the EDF density once after its worker threads (nested numba parallel kernels
  aborted an EDF job on 4 threads under the workqueue layer); the band stats drop points_known
  (always equal to points_evaluated). 113-job MBIS set and 99-job band set identical to before.
  Deferred to Phase 3: a "distance" stop with a borrowed Jacobian (fuzzy refit, check fits) can
  underestimate the distance when the slow mode differs between grids (not seen on the 113-job
  set); a check fit can borrow a Jacobian built for a merged shell layout.

## Phase 3: value-changing options (P3)

First (agreed 2026-11-30): the MBIS stall stop, which also takes in the stalled check fit row.

Work plan (agreed 2026-12-01): two PRs, each measured locally first (P3), then one NERSC openac 440
+ LRC tm_react 168 run at the end.

- 3a, MBIS (branch perf/phase3a, ENGINE_VERSION 12, MBIS_FAMILY): (1) the stall stop; (2) the
  stalled check fit stop, folded into it; (3) the two review items deferred from phase 2b: a
  "distance" stop with a borrowed Jacobian (fuzzy refit `start`, check fit `near`) only after a
  step with a fresh Jacobian, and `near` only when the check fit's shell layout matches the
  default fit's. Local inputs: the 113-job set, MOBH23_Ir4 (data/edge_cases/ir4) and the LRC
  cap-bound jobs MOBH19_Re4 step37 and step34 and MOBH10_Ag1Ta5 (data/edge_cases/slow_mbis).
  At the end of 3a, explore MBIS map continuity (how much it helps reproducibility, how stable
  it is) before deciding whether to do it; it is not part of either PR.
- 3b, QTAIM and bond paths (ENGINE_VERSION 13, qtaim): seed thinning and capture radius, RK2
  step 0.10 Bohr.

3a results so far (local, 1 thread unless noted):

- Stall stop, fuzzy refit only (agreed 2026-12-03). The first rule (per-step change within 1% over
  a chunk and charges within 1e-6 e) never fired on MOBH23_Ir4: its refit converges linearly at
  0.973 per 500-cycle chunk, not a stall. The rule now extrapolates: with r the slower of the
  charge-move and per-step-change rates over two equal chunks, stop (rule "stalled", counted as
  converged) when the charges have dq r / (1 - r) < 1e-4 e left to move (MBIS_STALL_LEFT), or
  when r >= 1 and no charge moved 1e-6 e. Earliest stop: the end of the third fallback chunk.
  - MOBH23_Ir4 full charge engine (4 threads): 4938 -> 898 s, fuzzy refit 21000 -> 3000
    evaluations; mbis_fuzzy_density within 2.7e-5 e and mbis_fuzzy_spin within 2.5e-6 of trunk's
    capped refit, every other output identical. Trunk's capped state is itself about 1.2e-5 e
    short (extrapolated).
  - Not on the charge-grid fits: on MOBH10_Ag1Ta5 it stopped two converging fits, moved the MBIS
    charges 3.6e-5 e and left the work to the costlier main grid (refit 3 -> 2004 evaluations,
    2453 -> 3045 s).
  - 113-job set: no fit stalls; values identical to trunk.
- Known case, out of 3a scope (decided 2026-12-07): MOBH19_Re4 step37 and step34. The default
  charge fit drifts, not stalls: population moves from Re shell 4 to shell 5 (10.76 -> 9.30 e
  before the cap, accelerating from 0.04 to 0.06 e per 500 cycles), the width gap
  opens (0.166 -> 0.189), the objective keeps rising and ends above the converged sigma_x0.6 fit
  (Re shells merged 6 -> 5) by 1.1e-6 relative, so the capped default fit is selected. Its MBIS
  charges depend on the cap (still moving 3-4e-4 e per 500 cycles) and the fuzzy refit caps too;
  mbis_converged False flags both, as on trunk. step37 MBIS: 18479 s. Neither the stall stop nor
  the merge check addresses a drift; a long run of the default fit or a line search along the
  slow direction is a later research item.
- Dropped check fits (MBIS_DROP_AT 200). A check fit is stopped at evaluation
  200 (rule "dropped", not converged) when its objective is below fallback_above, the best
  converged fit's objective + MBIS_TIE_REL: it cannot be selected and its remaining evaluations
  are wasted. Only check fits without the plain fallback: on the 113-job set the fallback group
  includes Ti3Cu2 sigma_x1.5, which is below the bound at 200 and later converges above the
  selected fit's objective by merging shells, so dropping it there would flip the selection.
  Dropped fits are recorded in the metadata (mbis_stop_rule "dropped"); mbis_unique ignores them.
  - Probe before implementing (113 jobs): 41 check fits stop at 200, 7 of them would have
    converged later (metadata only), 0 selection flips, 17.2% of selection evaluations saved.
  - Implemented (113 jobs vs the stall-stop baseline): 112 jobs bitwise identical in selected
    charges, fuzzy charges and fuzzy populations; 40 jobs with a dropped fit; selection
    evaluations 168,367 -> 139,922 (1.20x).
  - NERSC openac check (job 62819499, the 17 at-risk actinide jobs from scan_risk.py,
    14.6 min): every selection unchanged, charges identical to the stored values
    (max difference 0.0). The dithiolates run their checks with the fallback, so no dropper; in
    the nitrates the winning check fits converge before evaluation 200, except ThN6O18 WB97M-V
    sigma_x1.5, which is 3.15e-3 relative above the bound at 200 and is not dropped.
- Borrowed-Jacobian confirmation and `near` layout (agreed 2026-12-24, the two phase 2b review
  items). A "distance" stop on a borrowed Jacobian (the fuzzy refit's `start`, a check fit's
  `near`) builds a fresh Jacobian at the stop point and runs one more chord: the fit stops only if
  that chord also converges, otherwise it continues. A check fit borrows the default fit's
  Jacobian only when its shell layout equals the default fit's.
  - 113 jobs + MOBH23_Ir4 vs the item 2 code: 0 selection flips, selected charges bitwise
    identical; fuzzy charges within 1.4e-9 e and fuzzy populations within 2.1e-9 (the 1e-8
    distance rule); no rule or convergence status changed. Evaluations: selection 147,139 ->
    147,321 (+0.1%), fuzzy refit 5,430 -> 5,531 (+1.9%), about one per confirmed stop.
    tm_react MOR3_Ti2 OC1 rev_step0_2_3: a check fit's borrowed stop was rejected, 49 more
    evaluations, same selection.
    MOBH23_Ir4 identical (its refit stops by the stall rule).
  - Cost (12 jobs of 27-54 atoms, main grid, 1 thread): one Jacobian build is 0.98-6.2 s, 3.4-7.8x
    one map evaluation (0.20-0.81 s); the confirmation is 26-55% of a 2.8-13.2 s fuzzy refit.
    Estimated [I] 1-2% of MBIS time on the set. Kept in both selection and the fuzzy refit
    (decided 2026-12-25) so that no stop rests on an unchecked borrowed Jacobian.
- Map continuity, explored and parked (decided 2026-12-28). The only cutoff of the MBIS map that
  depends on the fit parameters is MBIS_DENCUT (a shell term below 1e-10 is dropped, and a point
  whose terms all fall below it drops out); ATMRHOCUT and the tmpden > 1e-14 point filter are fixed
  per geometry. Variant V1 removed the term cut (MBIS_DENCUT 1e-300, ATMRHOCUT kept), measured
  against the 3a code (V0) from source copies, branch unchanged:
  - Reproducibility (48 actinide TZVP jobs, Sm3Ir3, 6 controls; selected fit and fuzzy refit each
    re-converged from 5 starts perturbed by +-1e-2 in log parameters): V0 spread max 3.1e-4 e on
    the charge grid and 3.0e-4 e on the main grid (PuNO5Cl3 spin 1 and 3, NpN6O18, UN3O11 R2SCAN),
    V1 max 1.7e-7 e and 2.2e-10 e. The term cut is the cause of the fixed-point clusters;
    Sm3Ir3 (1.7e-7 e in both) has another.
  - Values (113 jobs + MOBH23_Ir4, V1 vs V0): charges median 1.5e-4 e, p90 4.1e-2 e, max 9.9e-2 e
    (the eight PuNO5Cl3 spin 1 jobs are the largest); 22 jobs move more than 0.03 e, past the agreed
    Multiwfn max criterion; 8 selection flips. Cost: median 1.8x per map evaluation (an upper
    estimate, the V1 run shared the machine with about 27 processes); MOBH23_Ir4 selection 495 ->
    22,284 evaluations.
  - Parked: the spread it removes (3e-4 e, accepted 2026-11-28) is about 100x below the criterion,
    and removing the cut moves values past it. A tapered cut (V2: smooth weight between 1e-11 and
    1e-10, Jacobian term added) would move values less; not pursued.
- NERSC openac 440, whole 3a change set (2026-12-28, m5168 jobs 64092064 trunk a34ac4b / 64092067
  branch, full_set 1, 128x1, one run each; scripts/perf/compare_trees.py and the provenance
  timers):
  - Values: charge.json, qtaim*.json and every other output bitwise identical; fuzzy_full.json MBIS
    fuzzy density max 1.6e-10 e, spin max 4.2e-12; provenance differs only in versions, timers and
    stop records.
  - Time, summed over jobs: MBIS charge fitting 707 -> 630 s per job (-11.0%), MBIS fuzzy refit
    15.8 -> 25.4 s per job (+60%, the borrowed-Jacobian confirmation, 1.5% of MBIS time), derivatives
    pass (unchanged) -0.5%. Mean core-s per job 1,846 -> 1,769 (-4.1%), median 1,605 -> 1,482 s,
    wall 9,285 -> 8,754 s, steady-state throughput 248 -> 252 jobs per hour. Per-job timings are
    noise-dominated on shared nodes (unchanged derivatives pass p10/p90 -26%/+42% per job); only
    sums over the 440 jobs are used.
- Remaining for 3a: LRC tm_react 168 run (LRC down 2026-12-28).
- Per-guess cost of MBIS selection (NERSC openac 440, 3a code, m4292 job 63884335, 1 thread per
  job; wavefunctions rebuilt from the source moldens; scripts in
  data/engine_test_2026-12/mbis_split): selection 317 s per job (plus 83 s per job for the
  charge-grid density, not timed as MBIS here).

  | guess | share of selection time | map evaluations | selected | stop rules |
  |---|---|---|---|---|
  | default | 31.4% | 151,812 | 423 | distance 435, step 5 |
  | sigma_x0.6 | 31.2% | 132,099 | 1 | distance 410, dropped 22, step 8 |
  | sigma_x1.5 | 35.9% | 130,007 | 16 | distance 261, dropped 151, step 20, none 8 |

  The check fits are 67% of selection time (per job median 73%, p10 61%, p90 82%); 45 jobs have
  more than one solution and 17 select a check fit. Inside a fit, map evaluations are 94-96% of
  the time, Jacobian builds 3-6%, objective calls 1.5%; pair setup is 1.4% of selection. The
  slowest jobs (Cf and Pu dithiolates, 1,200-2,400 s) run each guess to about 2,000 evaluations:
  the accelerated fit fails at 1,000 and the plain fallback converges after its first merge check.
  The LRC tm_react run of the same script was not done (decided 2026-12-28).

3b plan (agreed 2026-12-28, branch perf/phase3b stacked on perf/phase3a, ENGINE_VERSION 13,
routine qtaim): seed thinning at 0.2 Bohr and the 0.10 Bohr bond-path step, plus QTAIM stage
timers in provenance (`engines.qtaim_engine.timings_s`: search, reseed, properties, bond_paths).
The capture radius as listed (a CP of an earlier stage) does nothing since 2.5 merged the
non-nuclear stages into one Newton batch; in-batch capture (against seeds of the batch that
converged at an earlier iteration) is type-blind, so it would lose the 0.0115 Bohr BCP-RCP case.
Measured as a script only, to be added if it gains more than about 10% with identical CP sets.

3b results (local, 1 thread, 113 jobs = the 87-job QTAIM set and the 3a MBIS set; production
settings superset/engine/exact; stage timers and counters taken in the harness, identically for
every variant; scripts and outputs in data/engine_test_2026-12/qtaim3b):

| variant vs 3a | Newton steps | path gradient evaluations | QTAIM seconds (sum) | CP sets |
|---|---|---|---|---|
| thinning only | 0.833 | 1.000 | 903 -> 825 (1.09x) | identical; positions within 7.9e-15 Bohr |
| 3b (thinning + 0.10 Bohr step) | 0.833 | 0.310 | 903 -> 727 (1.24x) | identical; positions within 7.9e-15 Bohr, properties within 5.5e-13 |
| 3b + in-batch capture 0.03 Bohr (script) | 0.758 | 0.310 | 903 -> 669 (1.35x) | identical; positions within 4.7e-14 Bohr |

- Thinning gains less than the prototype (0.655-0.735 of evaluations), which was measured against
  an engine without the 2.5 bitwise dedup; over the dedup the prototype's 87-job figure is
  0.694 / 0.845 = 0.82, close to the 0.833 here.
- Every BCP connects the same atoms; Poincare-Hopf sums, dropped counts and near pairs unchanged.
- Capture: 8% less QTAIM time than 3b, below the bar, and untested on the BCP-RCP case: left out.
- Time split on this set (3a): search 77%, bond paths 15%, properties 7%, reseed 0.6%.
- NERSC openac 440, full_set 0, 128x1 (2026-12-28, m5168 job 64107948 p3b_l0 against the 3a
  run p3a_l0 job 64092071; one run each; scripts/perf/compare_trees.py and the provenance timers):
  - Values: every CP set identical; qtaim.json and qtaim_cp.json values within 1e-10 absolute
    (last-digit rounding); every other output identical. Structural differences: only the new
    `engines.qtaim_engine` provenance record and the version bump.
  - QTAIM time, summed over jobs: 143.6 -> 104.2 s per job (1.38x); per-job ratio median 0.753,
    p10 0.58, p90 0.99. By size (s per job, 3a -> 3b): under 30 atoms (48 jobs) 12.3 -> 11.7
    (1.06x), 30-60 (103) 41.4 -> 33.9 (1.22x), 60-100 (113) 85.8 -> 65.9 (1.30x), 100 and up
    (176) 276.4 -> 195.1 (1.42x).
  - 3b stage split (first cluster timing of the stages): search 91.2% (93.6 s per job), bond paths
    5.0%, properties 2.9%, reseed 0.9%. Further QTAIM gain has to come from the Newton search.
  - Whole job: OMol-reweighted QTAIM share 20.4% -> 16.2%, 84.2 -> 61.8 s of an average job
    (412 s at 3a, -5.4%). Mean core-s per job 680.9 -> 643.3, wall 3,609 -> 3,495 s,
    steady-state throughput 656 -> 732 jobs per hour; part of that is noise (the untouched
    charge engine and convert steps moved -3.6% and +8.4%).
- LRC tier 2, 1,500 jobs (5A_elytes, rgd_uks, tm_react; 2026-12-29, qtaim_verify_stored.py
  --engine with the 3a and 3b code; ORCA 6.0.1 orca_2mkl restored on LRC first, it had gone in the
  outage; scripts in data/engine_test_2026-12/qtaim3b, compare_lrc.py): all 1,500 ok in both. Water
  shell 1875 identical (the 0.0115 Bohr BCP-RCP pair kept). Thinning lost CPs on one job
  (2114_C4H7N): Poincare-Hopf failed, one reseed round (sphere128) restored the same set. The 0.10
  Bohr path step moved one end of an engine-only BCP in 4 jobs (rho 0.005-0.010, e.g. 1527_In+3
  127_135 -> 117_127). Engine QTAIM time 25,373 -> 20,041 s (1.27x).
- Path step check on those 4 jobs (LRC job 29380221, 2026-12-30, path_step_check.py at 895b8e7): a
  0.01 Bohr reference gives 3a's pair in all 4; 0.03 Bohr within 0.3, 0.5 or 1.0 Bohr of the BCP
  and 0.10 beyond still gives 3b's pair (1.0 Bohr leaves one BCP unpaired), so the paths part
  farther out. Decided 2026-12-30: drop the path step change; 3b = seed thinning only, bond paths
  as in 3a (bitwise on the test fixtures). The NERSC numbers above include the 0.10 Bohr step;
  LRC tier 2, LRC tm_react and NERSC openac are rerun on the thinning-only code.

| Option | Prototype gain | What to measure before deciding |
|---|---|---|
| MBIS stall stop (first; agreed 2026-11-30). Done in 3a (ENGINE_VERSION 12), fuzzy refit only, extrapolated rule; see 3a results above. Original proposal: in the plain fallback, stop with rule "stalled" when over one chunk (500 cycles) the per-step change falls by less than about 1% and no charge moves more than a bound (about 1e-6 e) | MOBH23_Ir4 fuzzy refit 21000 -> about 1500 evaluations (23610 s); likely the cap-bound MOBH19_Re4 step37 and MOBH10_Ag1Ta5 fits too | thresholds; charge drift at the stop vs the 1e-12 reference on the 113-job set; NERSC openac 440 and LRC tm_react 168; own ENGINE_VERSION entry (MBIS_FAMILY). Keep the chord retries in later fallback chunks: MOR3_V2 converges by a later chunk's chord (4045 evaluations, 1.2e-10 e from the reference), and without them stops 2.3e-7 e short in 7449 |
| MBIS: stop a stalled check fit at about evaluation 200 when its objective is below the best converged fit (to fold into the stall stop). Done in 3a (rule "dropped", check fits without fallback); see 3a results above | selection 2.4-3.7x on jobs with stalled checks | selection flips on the 112-job set and the NERSC openac 440 (actinides untested) |
| MBIS stopping rule (agreed 2026-11-27, P1c): done in 2.6 (chord distance rule, ENGINE_VERSION 11). Measured: openac 440 within the accepted fixed-point clusters; the LRC Re4 job still runs both fits to their caps (phase 2b cluster run) | - | - |
| MBIS map continuity: smooth MBIS_DENCUT and the reach cutoffs so actinide fits stop landing on different members of a fixed-point cluster (2.6 results). Explored at the end of 3a and parked (2026-12-28): removing the cut ends the clusters but moves charges up to 0.099 e; see 3a results above | none (reproducibility, up to 3e-4 e on Pu) | - |
| QTAIM: drop seeds within 0.2 Bohr of an earlier seed; stop a seed within 0.03 Bohr of a CP of an earlier stage | 1.4-1.8x fewer Newton evaluations | CP-set changes on the LRC tier 2 set; the 0.0115 Bohr BCP-RCP case |
| Bond paths: RK2 step 0.10 Bohr (stop radius unchanged). Dropped 2026-12-30: 4 of 1,500 LRC tier 2 jobs end a weak BCP path at a different atom than a 0.01 Bohr reference (3a agrees with it); a 0.03 Bohr step near the BCP does not help. Possible later: fine step for weak BCPs only, or an error-controlled step | 3.3x fewer evaluations | end-CP changes; 4 of 1,500 jobs changed |

Not pursued: angular pruning of inner shells (changes every stored value), ESP screening at
1e-10 a.u. (6-14% fewer pairs), killing vacuum seeds by density (3-6%), contracted-shell
evaluation (6% fewer primitives per block), SVML (numba dropped it in 0.62).

## Notes for later

- numpy's vector exp is 3.5x faster than numba's scalar exp only with AVX-512 (measured on the
  7950X: 1.18 vs 4.16 ns); without AVX-512 it is 4.78 ns. Perlmutter CPU nodes are Zen 3 (AVX2):
  kernel gains there must come from fewer exp/erf calls and vectorizable loops, not numpy's exp.
- GPU (P5): the orbital-value + density kernel feeds about 71% of full_set 0 today; NERSC GPU
  work goes on account gen0039_g. A Perlmutter GPU node has half the cores of a CPU node at the
  same charge, so the comparison is against the optimized CPU path.
