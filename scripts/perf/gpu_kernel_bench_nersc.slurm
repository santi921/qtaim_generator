#!/bin/bash
# GPU route, steps G2 and G3 (docs/engine_roadmap/gpu_plan.md): the gpu_kernels tests on an A100,
# then the kernel benchmark (grid passes and the MBIS map) against the numba route at 1 thread, on
# one shared A100 (0.25 GPU node).
#
#   sbatch --export=ALL,CODE=$CODE,LIST=$WORK/jobs.txt gpu_kernel_bench_nersc.slurm
#
# LIST: raw job folders, one per line (wavefunctions are rebuilt into $WORK/wfx, kept between runs),
# or orca.wfx paths. Optional: WORK, ATOMS (atom grids per job, default 3), SWEEP (BLOCK_ELEMENTS
# values for a block-size sweep on the first, middle and last job), TESTS=0 (skip the tests),
# BENCH (extra gpu_kernel_bench.py flags, e.g. "--passes '' --mbis 10"), ORCA_2MKL, VENV (a venv
# over the generator env that holds numba-cuda, used for python when set), E2E (orca.wfx paths for
# gpu_e2e_check.py, after the benchmark; E2E_THREADS, E2E_FULL_SET).
#SBATCH -A gen0039_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH -J gpu_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail
module load python
conda activate /pscratch/sd/s/santiago/envs/generator
CODE=${CODE:?CODE is required: the branch checkout to import}
LIST=${LIST:?LIST is required}
WORK=${WORK:-/pscratch/sd/s/santiago/actinide_test/gpu_pilot}
export ORCA_2MKL=${ORCA_2MKL:-/pscratch/sd/s/santiago/orca_6_1_1_linux_x86-64_shared_openmpi418_nodmrg/orca_2mkl}
export PYTHONPATH=$CODE PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=$WORK/nbc TMPDIR=$WORK/tmp
mkdir -p $WORK/wfx $WORK/tmp $WORK/out
ulimit -s unlimited
[ -n "${VENV:-}" ] && source $VENV/bin/activate
OUT=$WORK/out/${SLURM_JOB_ID:-local}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch, numba; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numba', numba.__version__)"

if [ "${TESTS:-1}" != 0 ]; then
  echo "== tests on cuda"
  ( cd $CODE && QTAIM_GEN_TEST_DEVICE=cuda python -m pytest tests/test_gpu_kernels.py tests/test_gpu_mbis.py -q -p no:cacheprovider ) || echo "tests exited with $?"
fi

echo "== wavefunctions"
WFX=$OUT.wfx.txt
: > $WFX
while read -r job; do
  [ -z "$job" ] && continue
  if [[ $job == *.wfx ]]; then echo $job >> $WFX; continue; fi
  w=$WORK/wfx/$(basename $job)/orca.wfx
  [ -s $w ] || python $CODE/scripts/perf/gpu_bench_prep.py $job $WORK/wfx > /dev/null || { echo "prep failed: $job"; continue; }
  echo $w >> $WFX
done < $LIST
wc -l $WFX

echo "== benchmark"
python $CODE/scripts/perf/gpu_kernel_bench.py --device cuda --list $WFX --atoms ${ATOMS:-3} --out $OUT.jsonl ${BENCH:-}

if [ -n "${SWEEP:-}" ]; then
  N=$(wc -l < $WFX)
  sed -n "1p;$(( (N + 1) / 2 ))p;${N}p" $WFX | sort -u > $OUT.sweep.txt
  for be in $SWEEP; do
    echo "== block elements $be"
    python $CODE/scripts/perf/gpu_kernel_bench.py --device cuda --list $OUT.sweep.txt --atoms 1 \
      --block_elements $be --block_max 65536 --mbis 0 --out $OUT.sweep.jsonl
  done
fi

if [ -n "${E2E:-}" ]; then
  echo "== charge_engine.run on both routes (numba route at ${E2E_THREADS:-32} threads)"
  NUMBA_NUM_THREADS=${E2E_THREADS:-32} python $CODE/scripts/perf/gpu_e2e_check.py --device cuda --list $E2E \
    --full_set ${E2E_FULL_SET:-1} --out $OUT.e2e.jsonl
fi
