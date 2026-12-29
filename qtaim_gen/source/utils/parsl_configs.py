# config.py
import os
import shutil
import sys
import uuid
from datetime import datetime
from parsl.config import Config
from parsl.providers import PBSProProvider, LocalProvider, SlurmProvider
from parsl.executors import HighThroughputExecutor, FluxExecutor
from parsl.executors.high_throughput.executor import DEFAULT_LAUNCH_CMD
from parsl.launchers import MpiExecLauncher, SrunLauncher


from parsl.executors.threads import ThreadPoolExecutor
from parsl.addresses import address_by_hostname
from parsl.monitoring.monitoring import MonitoringHub


def _unique_run_dir(prefix: str = "runinfo") -> str:
    """Generate a unique run directory to avoid collisions between concurrent Parsl jobs."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_uuid = uuid.uuid4().hex[:8]
    return os.path.join(prefix, f"{timestamp}_{short_uuid}")


def alcf_config(
    threads_per_task: int = 8,
    safety_factor: float = 1.0,
    threads_per_node: int = 256,
    n_jobs: int = 2,
    queue: str = "debug",
    walltime: str = "00:30:00",
    monitoring: bool = False,
) -> Config:
    """
    Returns a Parsl config optimized for running on ALCF.

    Returns:
        Config: A Parsl configuration object for ALCF.
    """
    # These options will run work in 1 node batch jobs run one at a time

    # threads_per_node   = 256        # hardware threads
    # threads_per_task   = 8          # each job uses 8 threads
    workers_per_node = int(
        threads_per_node // threads_per_task // safety_factor
    )  # 256 // 8 = 32

    nodes_per_job = 1

    # The config will launch workers from this directory
    execute_dir = os.getcwd()

    if monitoring:
        monitoring = MonitoringHub(
            hub_address=address_by_hostname(),
            hub_port=55055,
            monitoring_debug=False,
        )
    else:
        monitoring = None

    nersc_single_tile_config = Config(
        run_dir=_unique_run_dir(),
        executors=[
            HighThroughputExecutor(
                label="htex_cpu",
                # Ensures one worker per GPU tile on each node
                max_workers_per_node=workers_per_node,
                cpu_affinity="block",
                prefetch_capacity=0,
                # Options that specify properties of PBS Jobs
                provider=PBSProProvider(
                    # Project name
                    account="generator",
                    # Submission queue
                    queue=queue,
                    # Commands run before workers launched
                    # Make sure to activate your environment where Parsl is installed
                    worker_init=(  # Debugging
                        "set -x; "  # print every command as it runs
                        "echo '--- WORKER_INIT START ---'; "
                        "hostname; "
                        "date; "
                        "module use /soft/modulefiles; "
                        "source /soft/datascience/conda/2025-06-03/etc/profile.d/conda.sh; "
                        "echo 'Loaded conda module'; "
                        # Sanity check Python / Parsl
                        "which python || { echo 'python not found'; exit 1; }; "
                        "python -c 'import sys, parsl; print(\"PYOK\", sys.version); print(\"PARSL\", parsl.__version__)' || { echo 'Python/parsl import failed'; exit 1; }; "
                        # Go to working dir
                        f"cd {execute_dir} || {{ echo 'cd {execute_dir} failed'; exit 1; }}; "
                        "pwd; "
                        "export TMPDIR=/tmp; "
                        f"export OMP_NUM_THREADS={threads_per_task}; "
                        "export KMP_STACKSIZE=200M; "
                    ),
                    # Wall time for batch jobs
                    walltime=walltime,
                    # Change if data/modules located on other filesystem
                    scheduler_options="#PBS -l filesystems=home:eagle",
                    # Ensures 1 manger per node; the manager will distribute work to its 12 workers, one per tile
                    launcher=MpiExecLauncher(
                        bind_cmd="--cpu-bind", overrides="--ppn 1"
                    ),
                    # options added to #PBS -l select aside from ncpus
                    select_options="",
                    nodes_per_block=nodes_per_job,
                    min_blocks=1,
                    max_blocks=n_jobs,
                    cpus_per_node=threads_per_node,
                ),
            ),
        ],
        # How many times to retry failed tasks
        # this is necessary if you have tasks that are interrupted by a PBS job ending
        # so that they will restart in the next job
        retries=1,
        # monitoring=monitoring,
    )
    return nersc_single_tile_config, threads_per_node


def nersc_config(
    threads_per_task: int = 1,
    threads_per_node: int = 40,
    n_jobs: int = 1,
    queue: str = "condo_blau",
    walltime: str = "00:30:00",
    monitoring: bool = False,
    memory: str = 192,
) -> Config:
    """
    Returns a Parsl config optimized for running on LRC.

    Returns:
        Config: A Parsl configuration object for LRC.
    """
    # These options will run work in 1 node batch jobs run one at a time

    # threads_per_node   = 256        # hardware threads
    # threads_per_task   = 8          # each job uses 8 threads
    workers_per_node = int(threads_per_node // threads_per_task)  # 256 // 8 = 32

    nodes_per_job = 1

    # The config will launch workers from this directory
    execute_dir = os.getcwd()

    if monitoring:
        monitoring = MonitoringHub(
            hub_address=address_by_hostname(),
            hub_port=55055,
            monitoring_debug=False,
        )
    else:
        monitoring = None

    lrc_config = Config(
        run_dir=_unique_run_dir(),
        executors=[
            HighThroughputExecutor(
                label="htex_cpu",
                # Ensures one worker per GPU tile on each node
                max_workers_per_node=workers_per_node,
                cpu_affinity="block",
                prefetch_capacity=0,
                # Options that specify properties of PBS Jobs
                provider=SlurmProvider(
                    # Project name
                    account="lr_blau",
                    qos=queue,
                    # partition="cm2",
                    # Commands run before workers launched
                    # Make sure to activate your environment where Parsl is installed
                    worker_init=(  # Debugging
                        "set -x; "  # print every command as it runs
                        "echo '--- WORKER_INIT START ---'; "
                        "hostname; "
                        "date; "
                        "source ~/.bashrc; "
                        "module load gcc; "
                        "conda activate qtaim_generator; "
                        "echo 'Loaded conda module'; "
                        # Sanity check Python / Parsl
                        f"export OMP_STACKSIZE={memory}; "
                        "ulimit -s unlimited; "
                        "which python || { echo 'python not found'; exit 1; }; "
                        "python -c 'import sys, parsl; print(\"PYOK\", sys.version); print(\"PARSL\", parsl.__version__)' || { echo 'Python/parsl import failed'; exit 1; }; "
                        # Go to working dir
                        f"cd {execute_dir} || {{ echo 'cd {execute_dir} failed'; exit 1; }}; "
                        "pwd; "
                        f"export OMP_NUM_THREADS={threads_per_task}; "
                        "export KMP_STACKSIZE=200M; "
                    ),
                    # Wall time for batch jobs
                    walltime=walltime,
                    # Change if data/modules located on other filesystem
                    scheduler_options=(
                        f"#SBATCH --partition=cm2\n#SBATCH --mincpus={threads_per_node}\n#SBATCH -p lr6 "
                    ),
                    # Ensures 1 manger per node; the manager will distribute work to its 12 workers, one per tile
                    launcher=MpiExecLauncher(
                        bind_cmd="--cpu-bind", overrides="--ppn 1"
                    ),
                    # options added to #PBS -l select aside from ncpus
                    # select_options="",
                    nodes_per_block=nodes_per_job,
                    cores_per_node=threads_per_node,
                    mem_per_node=memory,
                    min_blocks=1,
                    constraint="lr6_m192",
                    max_blocks=n_jobs,
                    cmd_timeout=120,
                    # cpus_per_node=threads_per_node,
                ),
            ),
        ],
        # How many times to retry failed tasks
        # this is necessary if you have tasks that are interrupted by a PBS job ending
        # so that they will restart in the next job
        retries=1,
        # monitoring=monitoring,
    )
    return lrc_config, threads_per_node


"""
template for tuo/flux config 
from parsl.config import Config
from parsl.executors import FluxExecutor
from parsl.providers import SlurmProvider
from parsl.launchers import SrunLauncher


config = Config(
    executors=[
        FluxExecutor(
            provider=SlurmProvider(
                partition="YOUR_PARTITION",  # e.g. "pbatch", "pdebug"
                account="YOUR_ACCOUNT",
                launcher=SrunLauncher(overrides="--mpibind=off"),
                nodes_per_block=1,
                init_blocks=1,
                min_blocks=1,
                max_blocks=1,
                walltime="00:30:00",
                # string to prepend to #SBATCH blocks in the submit
                # script to the scheduler, e.g.: '#SBATCH -t 50'
                scheduler_options='',
                # Command to be run before starting a worker, such as:
                # 'module load Anaconda; source activate parsl_env'.
                worker_init='',
                cmd_timeout=120,
            ),
        )
    ]
)

"""


def base_config(n_workers: int = 128) -> Config:
    """Returns a basic Parsl config using local threads executor.

    Returns:
        Config: A Parsl configuration object.
    """
    local_threads = Config(
        run_dir=_unique_run_dir(),
        executors=[ThreadPoolExecutor(max_threads=n_workers, label="local_threads")],
    )
    return local_threads


def _parsl_script(name: str) -> str:
    """Path of a parsl console script: the one installed next to this interpreter (the env
    that runs the runner, also when it is not activated), else the one on PATH."""
    local = os.path.join(os.path.dirname(sys.executable), name)
    return local if os.path.exists(local) else (shutil.which(name) or name)


def local_process_config(n_workers: int, threads_per_worker: int = 1, device: str | None = None) -> Config:
    """Parsl config for one node: n_workers worker processes on a LocalProvider, each
    pinned to its own block of cores (cpu_affinity="block") and running one folder at a
    time with threads_per_worker numba threads and single-threaded BLAS. The workers are
    persistent, so a folder's engines run in the worker itself (no child per folder), and
    the native conversion and ORCA parse of different folders run in parallel instead of
    in one process. A worker that dies (e.g. killed for memory) fails its task with
    WorkerLost and is replaced. parsl's affinity sets each worker's OMP_NUM_THREADS to the
    number of cores it is pinned to; the engines take their thread count from
    NUMBA_NUM_THREADS and Multiwfn from settings.ini, so neither depends on it.

    n_workers is capped at the CPUs this process may run on: parsl's block affinity gives
    every worker at least one core and stops every worker when there are more workers.

    device: the engines' QTAIM_GEN_DEVICE in every worker (e.g. "cuda"; None: the numba
    route). For a CUDA device the workers are spread over the node's GPUs in equal contiguous
    blocks (parsl sets each worker's CUDA_VISIBLE_DEVICES; workers sharing a GPU need MPS
    started on the node to run side by side).
    """
    avail = len(os.sched_getaffinity(0))
    if n_workers > avail:
        print(f"local_process_config: {n_workers} workers requested, {avail} CPUs available; using {avail}")
        n_workers = avail
    if n_workers * threads_per_worker > avail:
        print(f"local_process_config: {n_workers} workers x {threads_per_worker} threads on {avail} CPUs "
              "(oversubscribed)")
    env = f"export NUMBA_NUM_THREADS={threads_per_worker} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; "
    if device:
        env += f"export QTAIM_GEN_DEVICE={device}; "
    else:
        # a device set in the submitting shell must not reach the workers of a numba-route run
        env += "unset QTAIM_GEN_DEVICE; "
    accelerators = n_workers if device and device.startswith("cuda") else ()
    launch = DEFAULT_LAUNCH_CMD.replace("process_worker_pool.py",
                                        f"{sys.executable} {_parsl_script('process_worker_pool.py')}", 1)
    return Config(
        run_dir=_unique_run_dir(),
        executors=[
            HighThroughputExecutor(
                label="local_process",
                max_workers_per_node=n_workers,
                cpu_affinity="block",
                available_accelerators=accelerators,
                prefetch_capacity=0,
                address="127.0.0.1",
                launch_cmd=launch,
                interchange_launch_cmd=[sys.executable, _parsl_script("interchange.py")],
                provider=LocalProvider(init_blocks=1, min_blocks=1, max_blocks=1, worker_init=env),
            )
        ],
    )


def tuo_flux_config(
    threads_per_task: int = 1,
    threads_per_node: int = 40,
    n_jobs: int = 1,
    queue: str = "dnn-sim",
    walltime: str = "600m",
    monitoring: bool = False,
    memory: str = 192,
) -> Config:
    """
    Returns a Parsl config optimized for running on TUO using Flux (via Slurm).

    Returns:
        Config: A Parsl configuration object for TUO/Flux.
    """
    # Compute workers per node from threads settings
    #workers_per_node = int(threads_per_node // threads_per_task)
    #nodes_per_job = 1

    # The config will launch workers from this directory
    execute_dir = os.getcwd()

    if monitoring:
        monitoring = MonitoringHub(
            hub_address=address_by_hostname(),
            hub_port=55055,
            monitoring_debug=False,
        )
    else:
        monitoring = None

    flux_cfg = Config(
        run_dir=_unique_run_dir(),
        executors=[
            FluxExecutor(
                label="flux",
                provider=SlurmProvider(
                    # Partition / queue name on TUO
                    #partition=queue,
                    # Account name (change if needed)
                    account=queue,
                    # Commands run before workers launched
                    worker_init=(
                        "set -x; "
                        "echo '--- WORKER_INIT START ---'; "
                        "hostname; "
                        "date; "
                        "source ~/.bashrc; "
                        "module load gcc; "
                        "conda activate qtaim_generator; "
                        "echo 'Loaded conda module'; "
                        "which python || { echo 'python not found'; exit 1; }; "
                        "python -c 'import sys, parsl; print(\"PYOK\", sys.version); print(\"PARSL\", parsl.__version__)' || { echo 'Python/parsl import failed'; exit 1; }; "
                        f"cd {execute_dir} || {{ echo 'cd {execute_dir} failed'; exit 1; }}; "
                        "pwd; "
                        f"export OMP_NUM_THREADS={threads_per_task}; "
                        "export KMP_STACKSIZE=200M; "
                    ),
                    # Wall time for batch jobs
                    walltime=walltime,
                    # Additional SBATCH options (if needed)
                    scheduler_options="",
                    # Launcher configuration for srun
                    launcher=SrunLauncher(overrides="--mpibind=off"),
                    nodes_per_block=1,
                    min_blocks=1,
                    max_blocks=n_jobs,
                    cmd_timeout=120,
                ),
            ),
        ],
        retries=1,
        # monitoring=monitoring,
    )

    return flux_cfg, threads_per_node
