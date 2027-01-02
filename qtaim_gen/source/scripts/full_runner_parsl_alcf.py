#!/usr/bin/env python3
from asyncio.log import logger
import os
import signal
import random
import argparse
import parsl
import resource
from typing import Optional, List


from qtaim_gen.source.core.workflow import run_folder_task_alcf
from qtaim_gen.source.utils.parsl_configs import alcf_config, base_config, local_process_config, tuo_flux_config

from qtaim_gen.source.utils.io import get_folders_from_file

should_stop = False


def handle_signal(signum, frame):
    global should_stop
    print(f"Received signal {signum}, initiating graceful shutdown...")
    should_stop = True


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for launching a batch of Parsl jobs.

    Args:
        argv: Optional list of CLI args (excludes program name). If None,
            arguments are read from sys.argv.

    Returns:
        Exit code (0 on success).
    """

    parser = argparse.ArgumentParser(
        prog="full_runner_parsl",
        description=(
            "Run QTAIM analysis on multiple folders concurrently using Parsl. "
            "This script submits one job per folder listed in --job_file."
        ),
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="debug mode",
    )
    parser.add_argument(
        "--multiwfn_cmd", type=str, help="absolute path to Multiwfn_noGUI executable"
    )

    parser.add_argument(
        "--orca_2mkl_cmd", type=str, help="absolute path to orca_6_2mkl executable"
    )

    parser.add_argument(
        "--preprocess_compressed",
        action="store_true",
        help="Whether to preprocess compressed files before analysis (default: False).",
    )

    parser.add_argument(
        "--restart",
        action="store_true",
        help="whether or not to restart failed calculations",
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="whether or not to clean up intermediate files",
    )

    parser.add_argument(
        "--parse_only",
        action="store_true",
        help="only parse existing files, do not run analysis",
    )

    parser.add_argument(
        "--num_folders",
        type=int,
        default=100,
        help="number of folders to check and try to run",
    )

    parser.add_argument(
        "--job_file",
        type=str,
        help="file containing list of folders to run analysis on",
        default="./out.txt",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would run and exit without executing jobs (Parsl not invoked).",
    )

    parser.add_argument(
        "--prevalidate",
        action="store_true",
        help="Pre-validate folder jobs before running (checks completion).",
    )

    parser.add_argument(
        "--n_threads",
        type=int,
        default=4,
        help="local and local_threads: cores to use on this node (workers = n_threads // n_threads_per_job)",
    )

    parser.add_argument(
        "--n_threads_per_job",
        type=int,
        default=1,
        help=("Threads per job (numba threads for the engines, nthreads for Multiwfn). One thread per job "
              "and more jobs per node gives the most jobs per core-hour (docs/engine_roadmap/perf_plan.md)"),
    )

    parser.add_argument(
        "--full_set",
        type=int,
        default=0,
        help="level of calculation detail (0-baseline, 1-modest, 2-full)",
    )

    parser.add_argument(
        "--overwrite", action="store_true", help="overwrite existing analysis files"
    )

    parser.add_argument(
        "--move_results", action="store_true", help="move results to a separate folder"
    )

    # parsl args
    parser.add_argument(
        "--queue", type=str, default="debug", help="PBS queue to use (HPC)"
    )

    parser.add_argument(
        "--timeout_hr", type=float, default=0.5, help="Walltime for each PBS job (HPC)"
    )

    parser.add_argument(
        "--safety_factor",
        type=float,
        default=1.0,
        help="Safety factor for worker allocation. In local it's ratio between total workers and threads per job (HPC)",
    )

    parser.add_argument(
        "--type_runner",
        type=str,
        default="local",
        choices=["local", "local_threads", "hpc", "flux"],
        help=("local: worker processes on this node, engines in the worker (parsl_configs.local_process_config); "
              "local_threads: the folders as threads of one process, engines in a child process per folder; "
              "hpc / flux: batch submission via parsl"),
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=("local: the torch device of the engines' GPU route in every worker (QTAIM_GEN_DEVICE, e.g. cuda); "
              "the workers are spread over the node's GPUs. Default: the numba route "
              "(docs/engine_roadmap/gpu_plan.md)"),
    )

    parser.add_argument(
        "--n_nodes", type=int, default=1, help="number of nodes to use (HPC)"
    )

    parser.add_argument(
        "--root_omol_results",
        type=str,
        default=None,
        help="root where to store results, should mimic root_omol_inputs",
    )

    parser.add_argument(
        "--root_omol_inputs",
        type=str,
        default=None,
        help="root where input folders are located",
    )

    parser.add_argument(
        "--clean_first",
        action="store_true",
        help="move generator/ aside, remove the folder's working files and recompute every step "
        "(implies --overwrite); the old generator/ is restored if the rerun does not validate. "
        "Requires --move_results",
    )

    parser.add_argument(
        "--patch_path",
        action="store_true",
        help="no-op, kept for existing job scripts: Multiwfn is always given the bare wavefunction name (200-char input path limit)",
    )

    parser.add_argument(
        "--wfx",
        action="store_true",
        default=True,
        help="Use .wfx wavefunction format (default; kept for compatibility)",
    )

    parser.add_argument(
        "--wfn",
        dest="wfx",
        action="store_false",
        help="Use legacy .wfn instead of .wfx. Multiwfn reads an open-shell .wfn as all-alpha, so spin quantities and fuzzy bond orders are wrong for open-shell jobs",
    )   
    
    parser.add_argument(
        "--check_orca",
        action="store_true",
        help="require orca.json during validation (for retroactive ORCA .out parsing)",
    )

    parser.add_argument(
        "--check_ecp",
        action="store_true",
        help="queue jobs that passed validation but whose archived adch/cm5 output shows the ECP (EDF) failed to load; jobs without ECP atoms or without archived output are not queued (use with --clean_first to recompute them)",
    )

    parser.add_argument(
        "--exhaustive_qtaim",
        action="store_true",
        help="use exhaustive QTAIM critical point search (spherical search around atoms)",
    )

    parser.add_argument(
        "--patch_timings",
        action="store_true",
        help=(
            "if timing-validation fails, recover missing timing keys from "
            "gbw_analysis.log (or stamp -1.0 sentinels) and re-validate. "
            "Recovers jobs whose data finished but whose timings.json is "
            "incomplete (e.g. orca_parse-overwrite bug)."
        ),
    )

    parser.add_argument(
        "--horton_python",
        type=str,
        default="",
        help=(
            "python interpreter of the separate horton environment; setting "
            "this enables the HORTON charge engine post-step (default off)"
        ),
    )

    parser.add_argument(
        "--check_bcp_count",
        action="store_true",
        help=(
            "reject qtaim.json records holding fewer bond critical points than "
            "Multiwfn reported in qtaim.out (catches truncated CPprop.txt, "
            "which the nuclear-CP check cannot see)"
        ),
    )

    parser.add_argument(
        "--bcp_tolerance",
        type=int,
        default=2,
        help=(
            "with --check_bcp_count, how many bond critical points may be "
            "missing before a job counts as defective (default 2). Some CPs have "
            "no traceable bond path and so no storable atom pair; measured on a "
            "repair test that was 1 or 2 per molecule regardless of size, and no "
            "rerun can recover them. Without this slack such jobs requeue on "
            "every pass and never clear."
        ),
    )

    parser.add_argument(
        "--qtaim_engine",
        action="store_true",
        help=(
            "run the QTAIM step with the in-process QTAIM engine (core/cp_search.py) instead of "
            "Multiwfn: superset CP search with reseeding, CPprop.txt and qtaim.out in Multiwfn's "
            "format, _meta.qtaim_engine in qtaim.json; needs .wfx wavefunctions. Prevalidation then "
            "treats folders without a qtaim_engine timing as not done, and engine records are never "
            "escalated by --enforce_poincare_hopf"
        ),
    )

    parser.add_argument(
        "--engine_in_process",
        action="store_true",
        help=(
            "local_threads mode: run the --qtaim_engine / --charge_engine steps in the worker thread itself "
            "instead of one child process per folder (core/engine_worker.py); in-process engine runs then "
            "share the GIL. local, hpc and flux workers are processes and always run the engines in-process"
        ),
    )

    parser.add_argument(
        "--native_convert",
        nargs="?",
        const="fixed",
        default=None,
        choices=["fixed", "multiwfn_h", "off"],
        help=(
            "how orca.wfx is written from orca_2mkl's molden. Default 'fixed' (also the value when the "
            "flag is given alone): core/wavefunction.py, with ORCA's h functions signed on both spins. "
            "'multiwfn_h' reproduces Multiwfn's alpha-only flip, for parity checks. 'off' runs Multiwfn's "
            "convert step: use it to continue a tree converted by Multiwfn, since with a native mode "
            "every folder converted another way is discarded and recomputed. With --wfn the default is "
            "'off'; a native mode needs .wfx. orca_2mkl runs in every mode"
        ),
    )

    parser.add_argument(
        "--charge_engine",
        action="store_true",
        help=(
            "compute charges (hirshfeld, adch, cm5, becke), fuzzy density/spin and "
            "fuzzy_bond with the in-process charge engine instead of Multiwfn; "
            "needs .wfx wavefunctions (the default). Prevalidation then treats folders without a charge_engine "
            "timing as not done. full-runner-engine sets this"
        ),
    )

    parser.add_argument(
        "--ddec6",
        action="store_true",
        help=(
            "also compute DDEC6 charges, spin moments and atomic multipoles (core/ddec6.py, a port "
            "of Chargemol) in the engine step, merged into charge.json ('ddec6') and fuzzy_full.json. "
            "Needs .wfx. Molecules above 120 atoms and wavefunctions on which Chargemol stops are "
            "recorded as permanently skipped. Prevalidation then treats folders without DDEC6 as not done"
        ),
    )

    parser.add_argument(
        "--recheck_fuzzy",
        action="store_true",
        help=(
            "repair physically wrong fuzzy integrations and open-shell fuzzy bond orders "
            "(all-zero hirsh density, spin not summing to multiplicity - 1, "
            "all-alpha or alpha-only fuzzy bonds): reparse archived output where it is "
            "trustworthy, otherwise rerun only those steps (implies --restart)"
        ),
    )

    parser.add_argument(
        "--recheck_cp_labels",
        action="store_true",
        help=(
            "treat a qtaim.json whose nuclear CP sits on another atom as incomplete (records parsed "
            "before the exact-index mapper fix: swapped or duplicated close same-element atoms) and rerun "
            "the QTAIM step. Run relabel-qtaim-cps first; it repairs clean swaps in place. Combine with "
            "--recheck_allalpha_qtaim so an open-shell folder reruns from a .wfx."
        ),
    )

    parser.add_argument(
        "--enforce_poincare_hopf",
        action="store_true",
        help=(
            "fail a qtaim.json whose Poincare-Hopf sum n - b + r - c != 1 (all four CP types) from the "
            "standard CP search and rerun QTAIM with the exhaustive search (sphere search around each "
            "atom, about 5-7x the cost); an exhaustive result is accepted whatever its sum, so a folder "
            "escalates at most once. The sum is logged and stored in qtaim.json under _meta."
        ),
    )

    parser.add_argument(
        "--recheck_allalpha_qtaim",
        action="store_true",
        help=(
            "treat a qtaim.json from an unrestricted .wfn read as all-alpha as incomplete: the "
            "qtaim.out banner of a finished run shows beta == 0 (or, without one, the densities "
            "are all-alpha), unless every electron is alpha or fix-allalpha-qtaim repaired it. "
            "The QTAIM step then reruns from a .wfx: the unrestricted .wfn is set aside as "
            "*.wfn.allalpha and the loose CPprop.txt and qtaim.out are removed first (needs --wfx "
            "and a gbw source). Run fix-allalpha-qtaim first; it repairs UKS singlets in place."
        ),
    )

    parser.add_argument(
        "--require_qtaim_provenance",
        action="store_true",
        help=(
            "treat a job with no qtaim.out as incomplete. Its bond-CP count "
            "cannot be checked against anything, so --check_bcp_count alone "
            "passes it and the folder is skipped -- while the audit classifies "
            "it no_provenance and selects it for rerun. Set this to make the "
            "runner agree with the selector. Reruns records that may be fine, "
            "which is the point: unverifiable is not verified."
        ),
    )

    args = parser.parse_args(argv)
    if args.clean_first and not args.move_results:
        parser.error("--clean_first requires --move_results (without it the results sit in the job folder and would be deleted)")
    if args.native_convert in ("fixed", "multiwfn_h") and not args.wfx:
        parser.error("--native_convert writes orca.wfx; it cannot be combined with --wfn (use --native_convert off)")
    if args.ddec6 and not args.wfx:
        parser.error("--ddec6 reads orca.wfx; it cannot be combined with --wfn")
    if args.native_convert is None:
        args.native_convert = "fixed" if args.wfx else "off"
    if args.native_convert == "off":
        args.native_convert = None
    # print(args)
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    # Safely extract boolean flags and other values using getattr
    # overrun_running: bool = bool(getattr(args, "overrun_running", False))
    restart: bool = bool(getattr(args, "restart", False))
    multiwfn_cmd: Optional[str] = getattr(args, "multiwfn_cmd", None)
    orca6_2mkl: Optional[str] = getattr(args, "orca_2mkl_cmd", None)
    preprocess_compressed: bool = bool(getattr(args, "preprocess_compressed", False))
    debug: bool = bool(getattr(args, "debug", False))
    clean: bool = bool(getattr(args, "clean", False))
    parse_only: bool = bool(getattr(args, "parse_only", False))
    num_folders: int = int(getattr(args, "num_folders", 100))
    n_threads: int = int(getattr(args, "n_threads", 128))
    n_threads_per_job: int = int(getattr(args, "n_threads_per_job", 4))
    full_set: int = int(getattr(args, "full_set", 0))
    move_results: bool = bool(getattr(args, "move_results", False))
    job_file: str = getattr(args, "job_file")
    prevalidate: bool = bool(getattr(args, "prevalidate", False))
    dry_run: bool = bool(getattr(args, "dry_run", False))
    overwrite = bool(args.overwrite) if "overwrite" in args else False
    root_omol_results: Optional[str] = getattr(args, "root_omol_results", None)
    root_omol_inputs: Optional[str] = getattr(args, "root_omol_inputs", None)
    clean_first: bool = bool(getattr(args, "clean_first", False))
    patch_path: bool = bool(getattr(args, "patch_path", False))
    wfx: bool = bool(getattr(args, "wfx", True))
    check_orca: bool = bool(getattr(args, "check_orca", False))
    check_ecp: bool = bool(getattr(args, "check_ecp", False))
    exhaustive_qtaim: bool = bool(getattr(args, "exhaustive_qtaim", False))
    patch_timings: bool = bool(getattr(args, "patch_timings", False))
    horton_python: str = str(getattr(args, "horton_python", ""))
    check_bcp_count: bool = bool(getattr(args, "check_bcp_count", False))
    bcp_tolerance = int(getattr(args, "bcp_tolerance", 2))
    require_qtaim_provenance = bool(
        getattr(args, "require_qtaim_provenance", False)
    )
    recheck_allalpha_qtaim = bool(getattr(args, "recheck_allalpha_qtaim", False))
    recheck_cp_labels = bool(getattr(args, "recheck_cp_labels", False))
    enforce_poincare_hopf = bool(getattr(args, "enforce_poincare_hopf", False))
    recheck_fuzzy = bool(getattr(args, "recheck_fuzzy", False))
    charge_engine = bool(getattr(args, "charge_engine", False))
    qtaim_engine = bool(getattr(args, "qtaim_engine", False))
    ddec6 = bool(getattr(args, "ddec6", False))
    native_convert = getattr(args, "native_convert", None)

    # parsl args
    type_runner: str = str(getattr(args, "type_runner", "local"))
    # a child process per folder only where folders are threads of one process
    engine_subprocess = type_runner == "local_threads" and not bool(getattr(args, "engine_in_process", False))
    queue: str = str(getattr(args, "queue", "debug"))
    timeout_hr: float = float(getattr(args, "timeout_hr", 0.5))
    safety_factor: float = float(getattr(args, "safety_factor", 1.0))
    n_nodes: int = int(getattr(args, "n_nodes", 1))
    # convert timeout_hr to str

    assert type_runner in ["local", "local_threads", "hpc", "flux"], type_runner
    if type_runner == "local":
        parsl_config = local_process_config(n_workers=max(1, n_threads // n_threads_per_job),
                                            threads_per_worker=n_threads_per_job,
                                            device=getattr(args, "device", None))
    elif type_runner == "local_threads":
        parsl_config = base_config(n_workers=max(1, int(n_threads / n_threads_per_job)))

    elif type_runner == "flux": 
        timeout_str: str = (
            f"{int(timeout_hr)}:{int((timeout_hr - int(timeout_hr)) * 60):02d}:00"
        )
        parsl_config, n_threads_per_job = tuo_flux_config(
            threads_per_task=n_threads_per_job,
            threads_per_node=n_threads,
            queue="dnn-sim",
            walltime=timeout_str,
            monitoring=False,
            n_jobs=n_nodes,
        )
    else:
        timeout_str: str = (
            f"{int(timeout_hr)}:{int((timeout_hr - int(timeout_hr)) * 60):02d}:00"
        )
        parsl_config, n_threads_per_job = alcf_config(
            queue=queue,
            walltime=timeout_str,
            threads_per_task=n_threads_per_job,
            safety_factor=safety_factor,
            n_jobs=n_nodes,
            monitoring=False,
        )

    # --engine_in_process in local_threads mode runs the engines as threads of this process:
    # load their libraries and pin BLAS to one thread here, before parsl starts any thread
    # (core/charge_engine.py)
    if type_runner == "local_threads" and not engine_subprocess and (charge_engine or qtaim_engine or ddec6):
        import scipy.stats  # noqa: F401  (cp_search.sphere_seeds imports it lazily)
        from qtaim_gen.source.core import cp_search, surface_engine  # noqa: F401
        from qtaim_gen.source.core.charge_engine import pin_blas_single_thread

        pin_blas_single_thread()

    ##################### Gather Configs for Parsl
    parsl.clear()
    parsl.load(parsl_config)
    print("Parsl config loaded. Submitting jobs...")
    print(parsl_config)
    ####################

    # set env vars - this is only for the main process; workers set their own envs
    if type_runner in ("local", "local_threads"):
        os.environ["OMP_NUM_THREADS"] = "{}".format(n_threads_per_job)
        # threads_per = n_threads_per_job

    # to handle early stops on the pilot job
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # set mem
    # Basic static checks before launching heavy work
    if not os.path.exists(job_file):
        print(f"Error: job_file '{job_file}' does not exist")
        return 2

    # make dir for results root
    if not os.path.exists(root_omol_results):
        os.makedirs(root_omol_results, exist_ok=True)

    folders_run = get_folders_from_file(
        job_file,
        num_folders,
        root_omol_results,
        root_omol_inputs,
        pre_validate=prevalidate,
        move_results=move_results,
        full_set=full_set,
        check_orca=check_orca,
        check_bcp_count=check_bcp_count,
        bcp_tolerance=bcp_tolerance,
        require_qtaim_provenance=require_qtaim_provenance,
        recheck_allalpha_qtaim=recheck_allalpha_qtaim,
        recheck_cp_labels=recheck_cp_labels,
        enforce_poincare_hopf=enforce_poincare_hopf,
        recheck_fuzzy=recheck_fuzzy,
        check_ecp=check_ecp,
        charge_engine=charge_engine,
        qtaim_engine=qtaim_engine,
        native_convert=native_convert,
        ddec6=ddec6,
    )

    if not folders_run:
        print(f"No folders found in {job_file}")
        return 1

    # If dry-run requested, print a short plan and exit
    if dry_run:
        print("Dry-run: the following folders WOULD be processed (sample):")
        for p in folders_run[: min(20, len(folders_run))]:
            print("  ", p)
        print(f"Total folders listed: {len(folders_run)}")
        return 0

    # Submit one Parsl job per selected folder. We do not pass a logger
    # into the remote app; each worker will create its own per-folder logger.
    futures = [
        run_folder_task_alcf(
            folder=f,
            orca_2mkl_cmd=orca6_2mkl,
            multiwfn_cmd=multiwfn_cmd,
            parse_only=parse_only,
            separate=True,  # default to true b/c this is how restarts work best
            overwrite=overwrite,
            orca_6=True,
            clean=clean,
            n_threads=n_threads_per_job,
            full_set=full_set,
            restart=restart,
            debug=debug,
            preprocess_compressed=preprocess_compressed,
            move_results=move_results,
            root_omol_results=root_omol_results,
            root_omol_inputs=root_omol_inputs,
            clean_first=clean_first,
            patch_path=patch_path,
            wfx=wfx,
            check_orca=check_orca,
            exhaustive_qtaim=exhaustive_qtaim,
            patch_timings=patch_timings,
            horton_python=horton_python,
            check_bcp_count=check_bcp_count,
            bcp_tolerance=bcp_tolerance,
            require_qtaim_provenance=require_qtaim_provenance,
            recheck_allalpha_qtaim=recheck_allalpha_qtaim,
            recheck_cp_labels=recheck_cp_labels,
            enforce_poincare_hopf=enforce_poincare_hopf,
            recheck_fuzzy=recheck_fuzzy,
            charge_engine=charge_engine,
            qtaim_engine=qtaim_engine,
            engine_subprocess=engine_subprocess,
            native_convert=native_convert,
            ddec6=ddec6,
        )
        for f in folders_run
    ]

    lost = 0
    try:
        # block until all done
        for folder, f in zip(folders_run, futures):
            if should_stop:
                print("Graceful shutdown requested. Exiting before all jobs complete.")
                break
            try:
                f.result()
            except Exception as e:
                # a worker that died (e.g. killed for memory: WorkerLost) fails only its own folder;
                # its .processing.lock stays until the stale-lock threshold
                print(f"Error: {folder} failed in its worker: {type(e).__name__}: {e}")
                lost += 1
    finally:
        # ensure we cleanup even on exceptions
        try:
            dfk = parsl.dfk()
            if dfk is not None:
                dfk.cleanup()  # shutdown workers/executors
        except Exception as e:
            # log warning, don't crash on cleanup failure
            print("Warning: cleanup failed:", e)
        # remove Parsl DFK from module so subsequent imports/config changes are possible
        try:
            parsl.clear()
        except Exception:
            pass
    if lost:
        print(f"{lost} of {len(futures)} folders failed in their worker")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


"""


full-runner-parsl-alcf --num_folders 2000 --orca_2mkl_cmd $HOME/orca_6_0_0/orca_2mkl    \
      --multiwfn_cmd $HOME/Multiwfn_3_8/Multiwfn_noGUI --clean --full_set 0 \
        --n_threads 220 --n_threads_per_job 1 --safety_factor 1.0 --move_results \
        --timeout_hr 8             --queue workq-route --restart --n_nodes 5 --type_runner hpc \
        --job_file /lus/eagle/projects/generator/jobs_by_topdir/packaged_together.txt \
        --preprocess_compressed --root_omol_results /lus/eagle/projects/generator/OMol25_postprocessing/ \
        --root_omol_inputs /lus/eagle/projects/OMol25/ 


full-runner-parsl-alcf --num_folders 15000 --orca_2mkl_cmd $HOME/orca_6_0_0/orca_2mkl    \
      --multiwfn_cmd $HOME/Multiwfn_3_8/Multiwfn_noGUI --clean --full_set 0 \
        --n_threads 220 --n_threads_per_job 1 --safety_factor 1.0 --move_results \
        --timeout_hr 6             --queue workq-route --restart --n_nodes 8 --type_runner hpc \
        --job_file /lus/eagle/projects/generator/jobs_by_topdir/rna.txt \
        --preprocess_compressed --root_omol_results /lus/eagle/projects/generator/OMol25_postprocessing/ \
        --root_omol_inputs /lus/eagle/projects/OMol25/ 


full-runner-parsl --clean --restart \
--multiwfn_cmd /global/scratch/users/santiagovargas/Multiwfn/Multiwfn_3.8_dev_bin_Linux/Multiwfn \
--orca_2mkl_cmd /global/scratch/users/santiagovargas/orca_6_0_1_linux_x86-64_shared_openmpi416/orca_2mkl \
--n_threads 10 --n_threads_per_job 10 --full_set 0 --move_results --type_runner local \
--job_file ../pdb_fragments_300K_refined.txt --num_folders 1 --preprocess_compressed


"""
