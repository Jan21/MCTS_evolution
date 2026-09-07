# FINDINGS — delpi-work

Running log. Every entry names the producing command, job id and the file
under `results/` the numbers come from. Numbers are copied from files, never
from memory. Newest at the bottom.

## 0. Setup and design measurements (2026-09-07)

- Prototype yield on 20 generated 16x16 boards, 800 uniformly random 2-robot
  instances (`reference/proto_yield_2026-09-07.py 40 1000..1019`, login node,
  21.5 s): 145 unsolvable within 30 moves, 91 with a helper-free optimum,
  325 with some optimum where the helper bounces off the mover, 275 with
  several (B,S) pairs, **164 clean** (unique single dependent stop). Of the
  clean ones 89 had B = T; helper slides 1-7; d* 3-16.
- Conclusion that shaped the generator: random sampling yields ~20% clean
  instances with long legs and <1% of the simple tier; the generator
  therefore enumerates all starts per target from one reverse BFS
  (65,280 joint states) and subsamples.

## 1. Integration checks on the 60-board smoke sets (2026-09-07)

Smoke sets: `datagen delpi-simple --seed 0 --split train=0-49,val=50-54,test=55-59
--per-board 8 --tier {simple,multi}` (login node; simple with `--exhaustive`
15.6 s, multi 1.2 s at 8 threads). Files: `results/verify_smoke_{simple,multi}.json`,
`results/stats_smoke_simple.md`, `results/render_smoke_*.txt`.

- Independent Python verifier (`pyref/verify_delpi.py`, reference physics
  `simulate.py`, its own joint BFS + optimal-DAG classifier): **0 mismatches on
  480/480 instances of each tier**; every stored move sequence replays to the
  target in exactly d* moves with the single dependent stop at (B, S).
- Rust suite: 7 new `delpi_simple` tests green (transition table vs
  `physics::successors`, reverse BFS vs the existing A* oracle on 360+
  probes, SPEC worked example, six rejection cases, byte-identical output
  across `--threads 1/1/4`), all pre-existing gates green, `selftest` 11/11.
- Simple tier: every instance d* = 3, one helper slide, one dependent
  slide, one final wall slide, `n_optimal_paths` = 1 for all 480; the four
  dependent directions are balanced (116/111/118/135); 35% of support cells
  lie on the border row/column. Exhaustive count: 12.3k accepted simple
  candidates per board (matches the independent design estimate).
- Multi tier: d* histogram over 480 = {4: 123, 5: 145, 6: 126, 7: 67, 8: 19}
  (from the Rust implementer's replay on the same seed).
- Trainer physics metric: the first leg-by-leg replay (helper parks with the
  mover frozen, then the mover) scored the TRUE plans 480/480 on the simple
  tier but only 380/480 valid and 349/480 optimal on the multi tier —
  multi-slide legs interleave. Replaced by a joint-state search
  (`train/data.py::plan_check`): true plans 480/480 valid and optimal on
  both tiers; random (S, B) 0/480; B shifted one cell along the ray with S
  adjusted: 0 optimal (4 valid on multi). Cost 0.1-0.4 ms per instance.

## 2. Full datasets generated and verified (2026-09-07, job 4995915)

Command: `sbatch delpi-work/jobs/gen.slurm` (qgpu_exp, 1 GPU = 16 cores,
elapsed 4:34 = 0.01 node-hours; log `runs/delpi/delpi_gen-4995915.out`).
`datagen delpi-simple --seed 0 --n 16 --walls 48 --split
train=0-17999,val=18000-18999,test=19000-19999 --per-board 8 --tier <tier>
--threads 16`; engine commit 34110b5bdc3d.
Files: `data/<tier>/{boards,instances}.jsonl` + `manifest.json` (gitignored,
regenerable byte-for-byte from the seed), `results/verify_<tier>.json`,
`results/stats_<tier>.{json,md}`, `results/render_<tier>.{txt,png}`.

| tier | boards (train/val/test) | instances | candidates scanned | accepted | gen time | verifier |
|---|---|---|---|---|---|---|
| simple | 20000 (18000/1000/1000) | 160000 (144000/8000/8000) | 720075220 | 21046711 | 48 s | 160000 checked, 0 problems |
| multi | 20000 (18000/1000/1000) | 160000 (144000/8000/8000) | 6344475818 | 814494952 | 179 s | 160000 checked, 0 problems |

Every board yielded its 8 instances (8 distinct targets per board).
- simple: d* = 3 everywhere; dependent direction shares 0.251/0.250/0.250/0.250;
  support cell on the border row/column 36.1%; n_optimal_paths = 1 for all.
- multi: d* histogram 4: 35773, 5: 52147, 6: 43790, 7: 23672, 8: 4618; helper slides 1: 69401, 2: 53098, 3: 37501; mover wall-slides
  before B 0: 27652, 1: 68078, 2: 64270; after B 1: 95503, 2: 64497; support on the border 55.7%;
  n_optimal_paths (interleavings of the same legs) 1: 61021, 2: 32676, 3: 35220, 4: 10766, 5: 1605, 6: 11613, 7: 88, 8: 544, 9: 713, 10: 4423, 11: 40, 12: 394, 13: 19, 14: 92, 15: 208, 16: 381, 17: 1, 18: 4, 19: 1, 20: 151, 21: 2, 22: 3, 24: 15, 26: 3, 28: 3, 30: 7, 32: 1, 34: 2, 40: 2, 43: 1, 46: 1.
