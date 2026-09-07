#!/bin/bash
#SBATCH -A open-37-42
#SBATCH -J delpi_train_long
#SBATCH -p qgpu
#SBATCH --nodes=1
#SBATCH --gpus 1
#SBATCH -t 12:00:00
#SBATCH -o /scratch/project/open-37-42/petrhyner/MCTS_evolution/runs/delpi/%x-%j.out
# LONG CoT training run -- identical to jobs/train.slurm except the walltime
# (-t 12:00:00 instead of 8 h) and the job name.  Slurm headers are static, so a
# longer budget needs its own file rather than an environment variable.
# Use it for 80k-step runs: the measured cost of the default geometry (d 128,
# heads 4, innerT 4, bs 128, seq mode) is 0.44 s/step on one A100-40GB
# (FINDINGS 6: 40k steps in 4:53:45), so 80k steps = 0.44 * 80000 = 35200 s
# = 9.8 h, which fits 12 h with head-room for data loading, the eight interim
# evaluations and the final test evaluation + baselines.  Cost: 12 h on 1 GPU =
# 1.5 node-hours worst case, 1.25 node-hours at the projected 9.8 h + eval.
# NOTE the daily 10:00-18:00 cooling reservation caps GPU jobs at 16 h, so a
# 12 h job still schedules; anything longer must checkpoint and chain.
#   sbatch jobs/train_long.slurm <data-dir> <mode> <tag> <steps>
# e.g. sbatch jobs/train_long.slurm delpi-work/data/multi seq multi_seq_curr 80000 \
#          --curriculum dstar --amp
# <data-dir> may be absolute or relative to the repo root.
# Extra cot_rr.py flags may follow the four positional arguments.
# NOTE: /scratch/.../runs/delpi must exist BEFORE submission.
set -euo pipefail

ROOT=/scratch/project/open-37-42/petrhyner/MCTS_evolution
WORK=$ROOT/delpi-work
mkdir -p "$ROOT/runs/delpi" "$WORK/results" "$WORK/data/ckpt"

if [ $# -lt 4 ]; then
  echo "usage: sbatch jobs/train_long.slurm <data-dir> <mode:seq|par> <tag> <steps> [extra flags]" >&2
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
