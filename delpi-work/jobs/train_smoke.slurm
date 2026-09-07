#!/bin/bash
#SBATCH -A open-37-42
#SBATCH -J delpi_train_smoke
#SBATCH -p qgpu_exp
#SBATCH --nodes=1
#SBATCH --gpus 1
#SBATCH -t 0:45:00
#SBATCH -o /scratch/project/open-37-42/petrhyner/MCTS_evolution/runs/delpi/%x-%j.out
# Short GPU smoke of the CoT trainer: 2000 steps on data/simple, seq mode.
# No arguments.   sbatch jobs/train_smoke.slurm
# NOTE: /scratch/.../runs/delpi must exist BEFORE submission.
set -euo pipefail

ROOT=/scratch/project/open-37-42/petrhyner/MCTS_evolution
WORK=$ROOT/delpi-work
mkdir -p "$ROOT/runs/delpi" "$WORK/results" "$WORK/data/ckpt"

ml purge
ml Python/3.11.5-GCCcore-13.2.0
source /scratch/project/open-37-42/petrhyner/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8

TAG=smoke_simple_seq
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python3 "$WORK/train/cot_rr.py" \
    --data-dir "$WORK/data/simple" \
    --out-dir "$WORK/data/ckpt/$TAG" \
    --results-dir "$WORK/results" \
    --mode seq \
    --tag "$TAG" \
    --steps 2000 \
    --evalevery 500 \
    --device auto

echo "end $(date -Is)"
echo "DELPI train_smoke DONE"
