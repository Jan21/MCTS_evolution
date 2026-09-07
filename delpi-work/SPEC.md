# SPEC — delpi_simple data contract and algorithms (v1, 2026-09-07)

This file is the contract shared by three independent implementations:
the Rust generator (`supervised_valuenet/rust_datagen`, subcommand
`datagen delpi-simple`), the Python reference verifier (`pyref/`), and the
trainer (`train/`). Decisions taken with the owner on 2026-09-07:
CoT layout "as written", bottleneck != target, two tiers (simple, multi).

## 1. Conventions

- Board side `n = 16`. Cell `(x, y)` = (column, row). Cell id `= y*n + x`
  (0..255). Directions and their indices follow `simulate.DIRECTIONS`:
  `0 up (0,-1)`, `1 down (0,+1)`, `2 left (-1,0)`, `3 right (+1,0)`.
- `grid_data`: list of `n*n` strings indexed by cell id; each string is the
  sorted subset of `"ENSW"` naming the walls on that cell's own sides
  (border included; interior segments appear on BOTH adjacent cells, e.g.
  `E` on (x,y) and `W` on (x+1,y)). Physics = `simulate.wall_sets` +
  `simulate.slide` (Python) = `physics::Walls::from_grid_data` +
  `physics::slide` (Rust). A robot slides until the next cell is across a
  wall, off the board, or occupied by the other robot; a slide that does not
  move is not a legal move.
- Robots: slot 0 = mover `M` (colour Red), slot 1 = helper `H` (Blue).
  Target cell `T`. `p1`, `p2`, `T` pairwise distinct.
- Joint state `s = p1_id * 256 + p2_id` (fits u16). Goal set = all states with
  `p1_id == T_id`. `d*` = optimal number of primitive moves.

## 2. Board generation (port of `nn/gen_grids.py::gen_walls`)

Border: `N` on row 0, `S` on row n-1, `W` on column 0, `E` on column n-1.
Then repeat until `walls` (default 48) interior segments are placed: draw
`x = rng.below(n)`, `y = rng.below(n)`, `d = "NSEW"[rng.below(4)]`; skip if
the segment would leave the board (`E` at x=n-1, `W` at x=0, `S` at y=n-1,
`N` at y=0); skip if that letter is already on cell (x,y); otherwise add the
letter to (x,y) and the mirror letter to the neighbour and count it. No
connectivity constraint (as in the project). Strings are sorted.

PRNG (Rust, no external crate): xoshiro256** seeded from SplitMix64 with
state `seed * 0x9E3779B97F4A7C15 ^ (env_id + 1) * 0xD1B54A32D192ED03`
(wrapping u64 arithmetic), four SplitMix64 outputs as the xoshiro state.
`rng.below(k)` = `(next_u64() >> 32) * k >> 32` (Lemire-free, biased by
< 2^-32, acceptable). The same per-board PRNG continues into instance
subsampling (§5). Exact stream identity across implementations is NOT
required; determinism of the Rust binary is (same arguments => same bytes).

## 3. Instance structure (what "clean subgoal" means)

For a start state `s0 = (p1, p2)` and target `T` with finite `d*`, consider
the **optimal DAG**: nodes = states `s` with `d_start(s) + d_goal(s) = d*`,
edges = legal moves between consecutive layers. Each edge is classified:

| edge | condition |
|---|---|
| `H_wall` | slot 1 moves, stop caused by a wall/border |
| `H_robot` | slot 1 moves, stop caused by the mover (cell beyond the stop, in the slide direction, holds M) |
| `M_wall` | slot 0 moves, wall/border stop |
| `M_dep` | slot 0 moves, stop caused by H. Bottleneck `B` = stop cell; support `S` = B + step(dir) = H's cell at that moment; `dep_dir` = dir |

"Stop caused by the other robot" is CAUSAL: a stop counts as a robot stop
iff the walls-only slide from the same cell in the same direction would go
further. When a wall and the other robot coincide at the stop cell the stop
is a wall stop (the robot was not needed). Both implementations use this
rule (clarified 2026-09-07 after implementation).

DP over the DAG in layer order (every node lies on an optimal path, so
every DAG edge is on some optimal path). Per node track min and max over
incoming paths of: `dep` (count of `M_dep` edges), `h` (H slides), `pre`
(M_wall slides while dep == 0), `post` (M_wall slides while dep >= 1),
`hafter` (H slides while dep >= 1), and the number of optimal paths.

Accept iff ALL of:
1. every node has `dep_min == dep_max` and every goal node has `dep == 1`
   (exactly one dependent slide on every optimal sequence);
2. no `H_robot` edge exists in the DAG;
3. exactly one distinct `(B, S)` pair over all `M_dep` edges;
4. `S != p2` (the helper actually moves);
5. `B != T` (owner decision; equivalently `post >= 1`);
6. `hafter_max == 0` (the helper never moves after the dependent slide);
7. leg counts are the same on every complete optimal path (checked at the
   goal nodes, i.e. over whole start-to-goal sequences; intermediate nodes
   may differ): `h_min == h_max`, `pre_min == pre_max`, `post_min == post_max`;
8. tier caps: `h <= helper_max`, `pre <= pre_max`, `post_min <= post <=
   post_max`, and `dmin <= d* <= dmax` where `d* = h + pre + 1 + post`.

Tiers (CLI presets; all knobs remain explicit flags):

| tier | helper_max | pre_max | post | d* |
|---|---|---|---|---|
| `simple` | 1 | 0 | 1..1 | 3 |
| `multi` | 3 | 2 | 1..2 | 4..8 (dmin 4 makes it disjoint from simple) |

Canonical move sequence (`moves`): walk the DAG from `s0`, at each node take
the optimal edge with the smallest key `(slot == 1 ? 0 : 1, dir)` — helper
moves first, then lowest direction index. Always ends at a goal state.

CoT (owner decision, plan order): `[id(p1), id(T), id(p2), id(S), id(p1),
id(B)]`.

## 4. Algorithms (Rust; the Python reference may be slower but must agree)

Per board: build the joint transition table once — for each of the 65,280
states (p1 != p2) and each (slot, dir) the successor state and its
classification (wall vs robot stop). Per target T: reverse BFS from the goal
set over reversed transitions gives `d_goal` for every state (255 =
unreachable). Per candidate start: the layered forward DAG walk of §3,
bounded by `d*`, using `d_goal` to keep only optimal edges. Internal gate:
`d_goal(s0)` must equal `move_oracle::solve(...)` (the existing A*) on
random probes (unit test).

## 5. Sampling per board

For each board: iterate targets in a seeded random order; for a target,
enumerate ALL starts `(p1, p2)` with `d_goal` in `[dmin, dmax]` and `p2 != T`,
run the acceptance test on each, and if any is accepted choose ONE
uniformly (seeded) — so every kept instance of a board has a distinct
target. Stop after `per_board` instances (or when the 256 targets are
exhausted; then the board yields fewer, recorded in the manifest).
`--exhaustive` instead scans every target fully over the union of the
active d-window and both tier windows (d* 3..8) and reports the number of
candidates scanned and accepted per tier (statistics only; emits the same
`per_board` sample, byte-identical to a plain run).

## 6. Output files (`--out-dir DIR`)

- `boards.jsonl`, one line per board, in `env_id` order:
  `{"env_id":0,"n":16,"grid_data":[...256 strings...],"split":"train"}`
- `instances.jsonl`, in `(env_id, target id)` order:
  `{"env_id":0,"robots":[[x,y],[x,y]],"target":[x,y],"d_star":3,
    "bottleneck":[x,y],"support":[x,y],"dep_dir":1,"helper_slides":1,
    "mover_pre":0,"mover_post":1,"n_optimal_paths":1,
    "moves":[[1,2],[0,1],[0,3]],"cot":[82,135,157,146,82,130],
    "split":"train"}`
  (`moves` entries are `[slot, dir]`; `robots` in slot order.)
- `manifest.json`: every CLI argument, the tier caps, engine git commit,
  per-split board and instance counts, total candidates scanned / accepted,
  wall-clock, threads. Written last. All files written atomically
  (`.tmp` + rename). Output bytes must not depend on `--threads`.

Splits by env_id ranges given as `--split train=0-17999,val=18000-18999,
test=19000-19999` (boards outside all ranges are not generated).

## 7. CLI

```
datagen delpi-simple --out-dir DIR --seed 0 --n 16 --walls 48 \
    --split train=0-17999,val=18000-18999,test=19000-19999 \
    --per-board 8 --tier simple|multi [--helper-max --pre-max --post-min
    --post-max --dmin --dmax override the tier] [--exhaustive] [--threads 16]
```
Exit nonzero on any error; progress to stderr; `--quiet` silences it.

## 8. Model input contract (trainer)

Per cell wall configuration id in 0..15 = bit0 N, bit1 E, bit2 S, bit3 W,
computed from `wall_sets` so that both sides of a segment are marked and
the border is marked. Marks: 0 none, 1 mover start, 2 helper start,
3 target. Targets: the 6 `cot` ids. Held-out evaluation uses `split ==
"test"` boards only; model selection uses `val`.
