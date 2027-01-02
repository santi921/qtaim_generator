#!/bin/bash
# Jobs per node-hour of the engines' GPU route (docs/engine_roadmap/gpu_plan.md, G4): the same
# run as throughput_nersc.slurm with --device cuda, the workers sharing the job's A100s through
# MPS. Each array task is one mix on one GPU node (or a quarter of one), running the first N
# lines of $LIST from the raw inputs into its own tree $WORK/<TAG>_<mix>.
#
# Whole node (64 cores, 4 A100):
#   sbatch -J tput_gpu --export=ALL,CODE=$CODE,LIST=$WORK/sample.txt,TAG=g4 --array=0 \
#     -q regular --exclusive --gpus=4 --cpus-per-task=128 throughput_nersc_gpu.slurm
# Quarter node (16 cores, 1 A100), shared QOS:
#   sbatch -J tput_gpu --export=ALL,CODE=$CODE,LIST=$WORK/sample.txt,TAG=g4q,N=110 --array=2 \
#     -q shared -n 1 --gpus-per-task=1 --cpus-per-task=32 throughput_nersc_gpu.slurm
#   python $CODE/scripts/perf/summarize_throughput.py $WORK/g4_*
#
# Mixes (array index, workers x threads): 0 = 64 x 1, 1 = 32 x 1, 2 = 16 x 1, 3 = 8 x 1. The
# workers are spread over the job's GPUs in equal blocks (16 per A100 in mixes 0 and 2). Every
# worker gets one physical core: the runner is restricted to the first hardware thread of each
# core the job holds. Optional: N (lines, default 384), FULL_SET (default 1), MPS=0 (no MPS:
# the workers of a GPU take turns), DEVICE=none (the numba route on the same cores), VENV (a venv
# over the generator env that holds numba-cuda), SRC, WORK, ORCA_2MKL, MULTIWFN, FLAGS.
#SBATCH -A gen0039_g
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail
module load python
conda activate /pscratch/sd/s/santiago/envs/generator
CODE=${CODE:?CODE is required: the branch checkout to import}
export PYTHONPATH=$CODE PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_STACKSIZE=4G KMP_STACKSIZE=200M
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s unlimited
[ -n "${VENV:-}" ] && source $VENV/bin/activate

MIXES=("64 1" "32 1" "16 1" "8 1")
read N_PAR THREADS <<< "${MIXES[$SLURM_ARRAY_TASK_ID]}"
ORCA_2MKL=${ORCA_2MKL:-/pscratch/sd/s/santiago/orca_6_1_1_linux_x86-64_shared_openmpi418_nodmrg/orca_2mkl}
MULTIWFN=${MULTIWFN:-/pscratch/sd/s/santiago/multiwfn/Multiwfn_3.8_dev_bin_Linux_noGUI/Multiwfn_noGUI}
SRC=${SRC:-/pscratch/sd/s/santiago}
WORK=${WORK:-/pscratch/sd/s/santiago/actinide_test}
N=${N:-384}
LIST=${LIST:?LIST is required}
DEVICE=${DEVICE:-cuda}
TREE=$WORK/${TAG:-g4}_${N_PAR}x${THREADS}
mkdir -p $TREE logs
SLICE=$TREE/jobs.txt
head -n $N $LIST > $SLICE

# one hardware thread per physical core: parsl gives each worker a block of the CPUs the runner
# may use and the OpenMP runtime binds the worker to the block's first CPU, so with both
# threads of every core in the list two workers can land on one core
CORES=$(python - <<'EOF'
import os
first = {}
for c in sorted(os.sched_getaffinity(0)):
    with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
        first.setdefault(f.read().strip(), c)
print(",".join(str(c) for c in sorted(first.values())))
EOF
)
GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "branch: $(git -C $CODE rev-parse --abbrev-ref HEAD 2>/dev/null) $(git -C $CODE rev-parse --short HEAD 2>/dev/null); mix ${N_PAR}x${THREADS}; $(wc -l < $SLICE) jobs; device $DEVICE; MPS ${MPS:-1}; $GPUS GPUs; cores $CORES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -c "import numba, torch; print('numba', numba.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

DEVICE_FLAG=""
if [ "$DEVICE" != none ]; then
  DEVICE_FLAG="--device $DEVICE"
  if [ "${MPS:-1}" != 0 ]; then
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log
    nvidia-cuda-mps-control -d
    sleep 5
  fi
fi

# every 15 s: RSS of every process of this user (epoch pid ppid kB command), per GPU its
# utilisation and memory in use (epoch index percent MiB), and the device memory of every
# process on the job's GPUs (epoch pid MiB)
( while true; do
    t=$(date +%s)
    ps -u $USER -o pid=,ppid=,rss=,comm= | awk -v t=$t '{print t, $1, $2, $3, $4}' >> $TREE/rss.log
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' -v t=$t '{print t, $1, $2, $3}' >> $TREE/gpu.log
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v t=$t '{print t, $1, $2}' >> $TREE/gpu_apps.log
    sleep 15
  done ) &
SAMPLER=$!
START=$(date +%s.%N)
taskset -c $CORES python -m qtaim_gen.source.scripts.full_runner_parsl_alcf \
  --num_folders $N --orca_2mkl_cmd $ORCA_2MKL --multiwfn_cmd $MULTIWFN \
  --clean --patch_timings --full_set ${FULL_SET:-1} \
  --n_threads $(( N_PAR * THREADS )) --n_threads_per_job $THREADS \
  --move_results --wfx --check_orca --charge_engine --qtaim_engine $DEVICE_FLAG ${FLAGS:-} \
  --type_runner local --job_file $SLICE --preprocess_compressed \
  --root_omol_results $TREE/ --root_omol_inputs $SRC/ || echo "runner exited with $?"
END=$(date +%s.%N)
kill $SAMPLER
if [ "$DEVICE" != none ] && [ "${MPS:-1}" != 0 ]; then echo quit | nvidia-cuda-mps-control || true; fi
python -c "import json; json.dump({'n_par': $N_PAR, 'threads': $THREADS, 'listed': $(wc -l < $SLICE), 'start': $START, 'end': $END, 'device': '$DEVICE', 'mps': '${MPS:-1}', 'gpus': $GPUS}, open('$TREE/throughput.json', 'w'))"
python $CODE/scripts/perf/summarize_throughput.py $TREE
