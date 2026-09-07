# delpi-work — DeLPI-style chain of thought on 2-robot Ricochet Robots

Self-contained study folder. Start with `PLAN.md` (what and why), then
`SPEC.md` (the data contract every script obeys), then `FINDINGS.md` (the
running log of results; numbers only from files under `results/`).

## Layout

| path | what |
|---|---|
| `PLAN.md`, `SPEC.md`, `FINDINGS.md` | plan, contract, results log |
| `reference/delpi-lab/` | untouched copies of the delpi-lab scripts the trainer is ported from (`chain_maze.py`, `cot_maze.py`, `maze_probe.py`, their README/RESULTS) |
| `reference/proto_yield_2026-09-07.py` | the yield prototype that sized the generator design |
| `pyref/` | independent Python reference: `joint_bfs.py` (classifier + clarity statistics), `verify_delpi.py` (100%-agreement gate on generated data), `stats_delpi.py`, `render_delpi.py`, `baselines.py` (helper-blind and train-lookup baselines), `test_pyref.py` |
| `train/` | `cot_rr.py` (the CoT model + training/eval), `data.py` (loader), `smoke_synthetic.py` |
| `jobs/` | Slurm scripts: `gen.slurm`, `train_smoke.slurm`, `train.slurm` |
| `data/` | generated datasets (gitignored): `simple/`, `multi/`, each `boards.jsonl` + `instances.jsonl` + `manifest.json` |
| `results/` | committed: verification summaries, stats, renders, training results JSON |

The generator itself is the project's Rust engine,
`supervised_valuenet/rust_datagen` (module `src/delpi_simple.rs`, subcommand
`datagen delpi-simple`); it is the "-delpi_simple flag" of the data
generator. Build: `cd supervised_valuenet/rust_datagen && cargo build --release`.

## Results so far (FINDINGS 6, 2026-09-07)

| tier | decoding | exact 6-token CoT on unseen boards | predicted plan optimal |
|---|---|---|---|
| simple | sequential | 99.06% | 99.02% |
| simple | parallel | 98.35% | 98.35% |
| multi | sequential | 29.85% | 30.75% |

## Run

```bash
# every shell
ml purge; ml Python/3.11.5-GCCcore-13.2.0
source /scratch/project/open-37-42/petrhyner/venv/bin/activate
cd /scratch/project/open-37-42/petrhyner/MCTS_evolution/delpi-work

make engine                 # cargo build --release (login node, offline)
make smoke                  # 60-board sets of both tiers into data/smoke_*, verify, stats, renders
sbatch jobs/gen.slurm       # full datasets (both tiers) + verification, qgpu, minutes
sbatch jobs/train_smoke.slurm          # qgpu_exp, 2000 steps
sbatch jobs/train.slurm data/simple seq simple_seq_s0 40000   # full run
```

## The task in one picture

```
        col 2 . . . . 7 . . . . . 13
row 5     M . . . . . . . . . . .       M = mover start   (2,5)  -> id 82
row 6     v . . . . . . . . . . .
row 7     v . . . . . . . . . . .
row 8     B > > > > T| . . . . .       B = bottleneck    (2,8)  -> id 130
row 9    |S < < < < < < < < < < H       T = target        (7,8)  -> id 135
                                        S = support cell  (2,9)  -> id 146
                                        H = helper start  (13,9) -> id 157
```
Moves: H left to S (wall), M down to B (stopped by H at S), M right to T
(wall). CoT = three segments of (from, to) cell ids, plan order:
`82 135 | 157 146 | 82 130`. Only S and B require planning; the other four
ids are read off the board marks. Read FINDINGS entry 4 before quoting a
simple-tier accuracy: a helper-blind geometric solver already scores 99.5%
there, so the multi tier carries the evidence about subgoal reasoning.
