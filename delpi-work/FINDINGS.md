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
