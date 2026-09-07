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
