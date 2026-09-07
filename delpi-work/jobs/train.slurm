#!/bin/bash
#SBATCH -A open-37-42
#SBATCH -J delpi_train
#SBATCH -p qgpu
#SBATCH --nodes=1
#SBATCH --gpus 1
#SBATCH -t 8:00:00
#SBATCH -o /scratch/project/open-37-42/petrhyner/MCTS_evolution/runs/delpi/%x-%j.out
# Full CoT training run.
#   sbatch jobs/train.slurm <data-dir> <mode> <tag> <steps>
# e.g. sbatch jobs/train.slurm delpi-work/data/simple seq simple_seq_s0 40000
# <data-dir> may be absolute or relative to the repo root.
# Extra cot_rr.py flags may follow the four positional arguments.
# NOTE: /scratch/.../runs/delpi must exist BEFORE submission.
set -euo pipefail

ROOT=/scratch/project/open-37-42/petrhyner/MCTS_evolution
WORK=$ROOT/delpi-work
mkdir -p "$ROOT/runs/delpi" "$WORK/results" "$WORK/data/ckpt"

if [ $# -lt 4 ]; then
  echo "usage: sbatch jobs/train.slurm <data-dir> <mode:seq|par> <tag> <steps> [extra flags]" >&2
  exit 2
fi
DATA_DIR=$1; MODE=$2; TAG=$3; STEPS=$4; shift 4
case "$DATA_DIR" in /*) ;; *) DATA_DIR=$ROOT/$DATA_DIR ;; esac

ml purge
ml Python/3.11.5-GCCcore-13.2.0
source /scratch/project/open-37-42/petrhyner/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8

echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  start $(date -Is)"
echo "data $DATA_DIR  mode $MODE  tag $TAG  steps $STEPS  extra $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python3 "$WORK/train/cot_rr.py" \
    --data-dir "$DATA_DIR" \
    --out-dir "$WORK/data/ckpt/$TAG" \
    --results-dir "$WORK/results" \
    --mode "$MODE" \
    --tag "$TAG" \
    --steps "$STEPS" \
    --device auto \
    "$@"

echo "end $(date -Is)"
echo "DELPI train DONE"
