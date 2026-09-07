# COT Experiments: latent token evolution for distances and chains

Three self-contained experiment lines on procedurally generated mazes, all evaluated
on UNSEEN layouts. Dependencies: numpy + pytorch only; every script is standalone and
prints a final `RESULT {...}` json line. Single GPU per run (V100-class, hours).

## 1. Single-segment distance (`maze_probe.py`)

Evolve start/goal token embeddings with a recurrent (weight-tied, 2-block) transformer
over the maze; L2 between the final embeddings = BFS shortest path.

Best known result: corr 0.98 / MAE 1.75 on unseen 15x15 mazes.
```bash
./replicate.sh    # = python3 maze_probe.py --arch full --G 15 --T 16 --nmaps 9000 \
                  #   --ntest 300 --permap 40 --d 128 --steps 40000 --tcurr 1 ...
```
Key findings (full ablation in the "Why these settings" section below): the scale wall
at 15x15 is broken only by 3x data COMBINED with a coupled distance+iteration
curriculum (`--tcurr`: distance caps grow through train quartiles while iteration
count grows T/4 -> T); more iterations alone and more capacity alone do nothing.
Architectures: `full` (all tokens evolve) > `frozen` (only start/goal evolve,
cross-attn read) > `fullinteg` (integrated-motion readout) > `frozenenc`.

| variant (15x15) | corr |
|---|---|
| plain (T=8, 3k layouts) | 0.51 |
| T=32 | 0.49 |
| d=256 | 0.45 |
| 3x data alone | 0.65 |
| curriculum alone | 0.60-0.68 |
| 3x data + curriculum | **0.98** |

11x11 is solved trivially (0.997) even at T=8 despite paths up to 48 steps: attention
shortcuts, no stepwise propagation.

## 2. Waypoint distance + read-out CoT (`cot_maze.py`)

Grid carries three MARKS (start / box / goal), ids not given: three role tokens must
read their cells (id decoding vs the position table, CE aux = the "chain of thought"),
evolve, and predict d(start->box) + d(box->goal).

| finding | number |
|---|---|
| reading marked cells (with CE aux) | 98-99% id accuracy |
| reading without the aux | never emerges (~0%) |
| parallel 3-token sum readout at 11x11 | BREAKS (.50 vs .997 single-segment) |
| + per-segment supervision (`--segsup 1`) | **.994** |
| sequential pair-by-pair passes (`--mode seq`) | **.996** |
| duplicated middle token (`--mode dupmid`) | **.995** |

Lesson: pair-conditioned computation does not compose by itself; one middle token
cannot serve two pairs. Decomposed (per-segment) supervision restores composition;
architecture change is optional. Full tables: RESULTS.md.
```bash
python3 cot_maze.py --mode seq --segsup 1 --G 11 --nmaps 3000 --tcurr 0
```

## 3. Chain length generalization (`chain_maze.py`)

Numbered nodes scattered in the maze; follow increasing numbers from the marked start
to the marked finish, then emit STOP. Distractor nodes sit below the start and ABOVE
the finish. Sequential per-hop CoT: a cursor token evolves with the grid (`--innerT`
weight-tied iterations per hop) and decodes the next cell id (or STOP); free-run eval
measures the correct prefix per chain length. Train spans 2-10 segments, test to 20+
(all node NUMBERS are seen in training; only span length is novel).

Early results (finals pending): ~90% exact chains at 2x the trained length
(`--innerT 2`); a model trained only on 2-6 segments holds ~83% at 18-20 (3x);
WITHOUT the distractors past the finish, long chains collapse to 7% - the decoys
force the length-invariant program (find number+1, stop at the mark) instead of a
shortcut. Variants: `--gaps 1` (numbers step by 1-3, so each hop is a search for the
next-lowest greater number), `--testgaps`, `--freerun_mix`, bigger grids (`--G 21`,
tests to 40-60 segments).
```bash
python3 chain_maze.py --G 15 --innerT 2 --nmaps 60000 --steps 30000
```
`chain_examples.png` shows five rendered problems.

## Files

- `maze_probe.py`, `replicate.sh` - line 1
- `cot_maze.py`, `RESULTS.md` - line 2 (results tables)
- `chain_maze.py`, `chain_examples.png` - line 3
- provenance: cognitiveMapsPlusPlus repo (`distance_model/`, `paper_data/maze_probe.md`)
