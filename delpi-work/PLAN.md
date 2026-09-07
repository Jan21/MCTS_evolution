# delpi-work — DeLPI-style chain-of-thought on 2-robot Ricochet Robots

Written 2026-09-07. Plan first, then implementation; every step below has a
verification gate. `delpi-lab/` (untracked, separate git repo) is read-only
reference material; everything new lives here or, for the generator, in the
tracked Rust engine `supervised_valuenet/rust_datagen/`.

## 0. What delpi-lab does and what we are porting

delpi-lab (`cot_experiments/`) trains a small weight-tied recurrent transformer
over one token per grid cell (wall bit + mark + learned position) plus a few
"dynamic" tokens that evolve with the grid for T iterations. Its chain of
thought (CoT) is the sequence of **cell ids** those dynamic tokens decode, by dot
product against the shared position table:

- `cot_maze.py`: three role tokens read the start/box/goal cells (ids are not
  given, only marks) — per-role cross-entropy on the ids is the CoT.
- `chain_maze.py`: a cursor token emits the next cell id hop by hop,
  teacher-forced in training, free-run at eval (own prediction fed back).

Lessons that carry over (RESULTS.md, journal 07/09): decoding ids by dot product
against the position table works; reading marks off the grid needs explicit id
supervision; per-segment supervision restores composition; total-distance
curricula hurt decomposed targets (`--tcurr 0`); bigger trunks only memorize.

Port: same grid tokenization (16x16 = 256 cell tokens, close to their 15x15),
same block, same decode; the CoT becomes six cell ids = three segments of
(from-cell, to-cell) describing the one-helper subgoal plan of a 2-robot puzzle.

## 1. The puzzle variant: `delpi_simple`

16x16 board, stock wall density (48 interior segments + border, the exact
`nn/gen_grids.py::gen_walls` algorithm), **two robots**: the mover M (slot 0,
Red) that must reach the target cell T, and one helper H (slot 1, Blue).

An instance is kept only if its optimal solutions have ONE unambiguous subgoal
structure, verified over ALL optimal move sequences (exhaustive optimal-DAG
check on the 2-robot joint state space, 65,280 states):

- C1 exactly one *dependent* slide on every optimal sequence: a slide of M
  whose stop is caused by H. Its stop cell is the **bottleneck B**; the cell H
  occupies, one step beyond B in the slide direction, is the **support cell S**
  (the "helper cell" of the task statement; `cand_support` in the project's
  18-field vocabulary — NOT `cand_helper`, which is the helper's start).
- C2 the pair (B, S) is the same on every optimal sequence.
- C3 H is never stopped by M; every other slide is a wall stop.
- C4 H moves at least once (S != p2).
- C5 per-leg slide caps (flags): helper slides `h`, mover wall-slides before
  the dependent slide `a`, mover wall-slides after B `p`; d* = h + a + 1 + p.
  The "simple" tier is h=1, a=0, p=1: exactly three moves
  [H: p2->S], [M: p1->B stopped by H], [M: B->T], B != T. (Whether B = T,
  i.e. p = 0, is allowed is an open decision, see §6.)

Measured on 20 generated boards, 800 random 2-robot instances (prototype
`pyref/`): 18% unsolvable within 30 moves, 11% have a helper-free optimum,
41% have some optimum where H bounces off M, 34% have several (B,S) pairs,
**20% are clean** (C1-C4) but with long legs (d* 3-16, helper 1-7 slides).
Random sampling therefore wastes >99% of the work for the simple tier; the
generator instead enumerates every start state per target from one reverse
BFS per target (an independent measurement found ~12k simple-tier instances
per board) and subsamples deterministically.

## 2. Generator: `datagen delpi-simple` (Rust, in `rust_datagen`)

New subcommand of the existing engine binary (the requested `-delpi_simple`
flag; the engine CLI is subcommand-based). Self-contained, deterministic:

```
datagen delpi-simple --seed 0 --boards 20000 --per-board 8 \
    --n 16 --walls 48 --helper-max 1 --pre-max 0 --post-min 1 --post-max 1 \
    --out-boards data/boards.jsonl --out data/instances.jsonl --threads 16
```

- New module `src/delpi_simple.rs`: (a) `gen_walls` port (border + rejection
  placement of 48 mirrored interior segments) driven by an inline SplitMix64/
  xoshiro PRNG seeded per board id — the engine had no RNG by design (DESIGN
  §8); the amendment is documented there: the seed is a CLI argument, so
  same arguments give byte-identical output; (b) joint transition table over
  `state = p1*256 + p2` (u16) built from the existing `physics::slide` /
  ray tables; (c) per target T a reverse BFS from the goal set {p1 == T};
  (d) for every start with d_goal in range, the optimal-DAG walk (forward,
  layered by depth, states with d_start + d_goal = d*) that classifies each
  optimal edge (mover/helper, wall-stop/robot-stop, B, S) and computes
  min/max counts per leg over all optimal paths, the number of optimal
  paths, and the C1-C5 verdict; (e) deterministic subsampling of `per-board`
  accepted instances (seeded, stratified by nothing unless asked).
- Records: `boards.jsonl` = `{env_id, n, grid_data, split}`;
  `instances.jsonl` = `{env_id, robots:[[x,y],[x,y]], target:[x,y], d_star,
  bottleneck:[x,y], support:[x,y], dep_dir, helper_slides, mover_pre,
  mover_post, n_optimal_paths, moves:[[slot,dir],...] (one canonical optimal
  sequence: helper first), cot:[6 cell ids]}`; cell id = y*16 + x.
- Splits by board id: train / val / test disjoint boards (default
  0-17999 / 18000-18999 / 19000-19999). Boards are fresh (ids independent of
  the project's `environments/`), so no bench-board leakage is possible.
- Tests: unit tests for the DAG classifier on hand-built 6x6 boards (unique,
  ambiguous, helper-bounce, helper-free, B = T cases) and a determinism test
  (same seed twice, byte-identical). Existing gates untouched (selftest
  corpus count stays 11).

## 3. Quality validation (Python reference, before any training)

`pyref/verify_delpi.py` re-derives every record independently with the
project's reference physics (`supervised_valuenet/simulate.py`): joint BFS +
optimal-DAG classification (the prototype above, hardened), and replays
`moves` slide by slide. Gate: 100% agreement on d*, B, S, leg counts and
verdict; every `moves` replay ends with M on T in exactly d* moves with the
dependent stop at B. Plus `pyref/stats_delpi.py`: d* / leg histograms,
B == T share, spatial heat maps of B and S (no degenerate concentration),
duplicate instances, board-split leakage, and `pyref/render_delpi.py` for a
handful of ASCII/PNG renderings to eyeball. Results go to `results/` and
`FINDINGS.md` here (numbers only from files, producing command + job id).

## 4. Model and training: `train/cot_rr.py` (port of chain_maze / cot_maze)

- Grid tokens (256): `wall_emb(16 wall configs: N/E/S/W bits of the cell after
  mirroring) + mark_emb(none / mover / helper / target) + pos_emb`.
- Two decoding modes, one flag: `seq` (default, true CoT) — six role
  embeddings; at step t the dynamic tokens are the t already-emitted cells
  (role_k + pos(id_k), teacher-forced in training, own predictions at eval)
  plus role_t; the set evolves with the grid for `innerT` weight-tied
  iterations of the delpi block; the last token decodes a cell id by dot
  product with the position table. `par` — the six role tokens evolve once in
  parallel (cot_maze `read` style).
- Loss: mean cross-entropy over the six ids. No distance head, no tcurr.
- Metrics on held-out boards: per-token accuracy, accuracy of S and of B
  separately (the four other tokens are copies of input marks and will
  dominate any average), exact-6 rate under free-run, and a **physics
  check** of the predicted plan: a joint search over both robots' moves
  for the first arrival of M on the predicted B with H parked on the
  predicted S (legs may interleave), then M from B to T by wall slides;
  "valid" if such a realization exists within d* + 2 moves (so "playable
  at most two moves above optimal", not unbounded playability), "optimal"
  if its length equals d*. Every results JSON carries these definitions
  under `metric_defs`, plus two baselines (SPEC §9): a helper-blind
  geometric solver and a train-set lookup keyed on the three marks. (A
  leg-by-leg replay was tried first and fails on 21% of true multi-tier
  plans; see FINDINGS 1.)
- Defaults from delpi-lab's proven regime: d=128, heads 4, innerT 4,
  bs 128, Adam 1e-3, warmup 1000, grad clip 1, 40k steps, eval every 2k.
- Compute: one A100, projected 2-4 h per run (0.25-0.5 node-hours);
  smoke on `qgpu_exp` first (20 min). Jobs in `jobs/`, logs in
  `runs/delpi/`, checkpoints on scratch only, results JSON in `results/`.

## 5. Folder layout

```
delpi-work/
  PLAN.md  README.md  FINDINGS.md  Makefile
  pyref/     verify_delpi.py  stats_delpi.py  render_delpi.py  joint_bfs.py
  train/     cot_rr.py  data.py
  jobs/      gen.slurm  train_smoke.slurm  train.slurm
  data/      (gitignored: boards.jsonl, instances.jsonl, checkpoints)
  results/   (committed JSON/MD: stats, verification, training results)
```
Rust changes: `supervised_valuenet/rust_datagen/src/delpi_simple.rs`,
`src/lib.rs` (module line), `src/bin/datagen.rs` (subcommand), `tests/`.

## 6. Decisions (owner, 2026-09-07)

1. CoT layout: 6 tokens = 3 segments x (from, to), in the order written:
   [M p1 -> T], [H p2 -> S], [M p1 -> B]. Example: `82 135 | 157 146 | 82 130`.
2. Bottleneck != target (B = T instances are rejected).
3. Two tiers generated as separate datasets: `simple` (every leg one slide,
   d* = 3) and `multi` (helper <= 3 slides, mover <= 2 before B, 1..2 after,
   d* 4..8). Train on `simple` first. Full contract: `SPEC.md`.

## 7. Order of work (all steps done 2026-09-07; results in FINDINGS 1-6)

1. Rust generator + tests + build (login node, cargo offline).
2. Smoke: 200 boards on the login node (seconds), pyref verification + stats.
3. Full generation as a Slurm job (`qgpu`, 1 GPU = 16 cores, minutes).
4. Verification + stats + renders → FINDINGS.md entry 1.
5. Trainer + data loader; CPU smoke on 200 boards; `qgpu_exp` smoke.
6. Full training run(s); results → FINDINGS.md entry 2; commit + push.
