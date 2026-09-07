#!/bin/bash
#SBATCH -A open-37-42
#SBATCH -J delpi_gen
#SBATCH -p qgpu_exp
#SBATCH --nodes=1
#SBATCH --gpus 1
#SBATCH -t 1:00:00
#SBATCH -o /scratch/project/open-37-42/petrhyner/MCTS_evolution/runs/delpi/%x-%j.out
# delpi_simple data generation: both tiers (simple, multi) + pyref verification.
# No arguments. Idempotent: a tier whose data/<tier>/manifest.json already
# exists is skipped (the manifest is written last, SPEC §6).
#   sbatch jobs/gen.slurm
# NOTE: /scratch/.../runs/delpi must exist BEFORE submission (Slurm opens the
#       output file before this script runs):  mkdir -p ../runs/delpi
set -euo pipefail

ROOT=/scratch/project/open-37-42/petrhyner/MCTS_evolution
WORK=$ROOT/delpi-work
DATAGEN=$ROOT/supervised_valuenet/rust_datagen/target/release/datagen
mkdir -p "$ROOT/runs/delpi" "$WORK/data" "$WORK/results"

ml purge
ml Python/3.11.5-GCCcore-13.2.0
source /scratch/project/open-37-42/petrhyner/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8

SEED=0
SPLIT=train=0-17999,val=18000-18999,test=19000-19999
PER_BOARD=8
THREADS=16

echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  start $(date -Is)"
if [ ! -x "$DATAGEN" ]; then
  echo "FATAL: $DATAGEN missing; build it on a login node:"
  echo "  cargo build --release --offline --manifest-path $ROOT/supervised_valuenet/rust_datagen/Cargo.toml"
  exit 2
fi
"$DATAGEN" --version || true

for TIER in simple multi; do
  OUT=$WORK/data/$TIER
  if [ -f "$OUT/manifest.json" ]; then
    echo "== tier $TIER: manifest present, skipping generation"
  else
    echo "== tier $TIER: generating into $OUT"
    mkdir -p "$OUT"
    T0=$SECONDS
    "$DATAGEN" delpi-simple \
        --out-dir "$OUT" \
        --seed $SEED \
        --n 16 \
        --walls 48 \
        --split "$SPLIT" \
        --per-board $PER_BOARD \
        --tier "$TIER" \
        --threads $THREADS
    echo "== tier $TIER: generated in $((SECONDS - T0)) s"
  fi
  wc -l "$OUT/boards.jsonl" "$OUT/instances.jsonl"
done

for TIER in simple multi; do
  OUT=$WORK/data/$TIER
  if [ -f "$WORK/pyref/verify_delpi.py" ]; then
    echo "== tier $TIER: pyref verification"
    python3 "$WORK/pyref/verify_delpi.py" --data-dir "$OUT" \
        --json-out "$WORK/results/verify_$TIER.json" --workers 16
  else
    echo "WARNING: $WORK/pyref/verify_delpi.py not present, verification skipped"
  fi
  echo "== tier $TIER: trainer-side loader + physics selftest"
  python3 "$WORK/train/data.py" "$OUT"
  echo "== tier $TIER: statistics, renders, baselines"
  python3 "$WORK/pyref/stats_delpi.py" --data-dir "$OUT" --tag "$TIER" | tail -3
  python3 "$WORK/pyref/render_delpi.py" --data-dir "$OUT" --tag "$TIER" -n 6 --seed 3 --png > /dev/null
  python3 "$WORK/pyref/baselines.py" --data-dir "$OUT" --split test \
      --json-out "$WORK/results/baselines_$TIER.json"
done

echo "end $(date -Is)"
echo "DELPI gen DONE"
