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

## 3. Training smoke on the simple tier (2026-09-07, job 4995916)

`sbatch delpi-work/jobs/train_smoke.slurm` (qgpu_exp, A100-40GB, elapsed
15:35 = 0.03 node-hours; log `runs/delpi/delpi_train_smoke-4995916.out`;
result `results/smoke_simple_seq.json`). `train/cot_rr.py --mode seq --d 128
--heads 4 --innerT 4 --bs 128 --lr 1e-3 --warmup 1000 --steps 2000
--evalevery 500`, 301056 parameters, 0.4381 s/step
(so 40k steps = 4.9 h).

Validation (2000 held-out-board instances, free-run) by step:

| step | acc S | acc B | exact-6 | plan valid | plan optimal |
|---|---|---|---|---|---|
| 500 | 0.018 | 0.027 | 0.000 | 0.000 | 0.000 |
| 1000 | 0.318 | 0.382 | 0.288 | 0.284 | 0.274 |
| 1500 | 0.691 | 0.806 | 0.671 | 0.682 | 0.676 |
| 2000 | 0.870 | 0.951 | 0.864 | 0.866 | 0.864 |

Test (8000 instances on 1000 unseen boards, weights at step 2000, free-run):
per-token accuracy [0.9994, 1.0, 1.0, 0.8658, 0.9994, 0.9495], acc S 0.8658, acc B 0.9495,
exact-6 0.8595; teacher-forced per-token [0.9994, 1.0, 1.0, 0.866, 1.0, 0.9902]; physics
replay of the predicted (S, B) plan on 4000 instances: valid
0.8592, optimal 0.8538. Reading: the four copy tokens are
learned within 500 steps; S (the helper's parking cell) is the hard token,
B follows from S (99% given the true S under teacher forcing, 95% free-run);
the curve had not flattened at 2000 steps. Full 40k-step runs submitted
(seq and par decoding), see entry 4.

## 4. Adversarial review of v1 and the v1.1 changes (2026-09-07)

Four independent review passes (Rust classifier, Python reference, trainer,
data semantics) after the smoke gate. The classifiers held: the Rust
`analyze` agreed with an explicit brute-force enumeration of ALL optimal
sequences on 276,349 candidates (26,134 accepted; 5x5 to 16x16, 0 to 150
walls), the Python reference on 91,530 exhaustive 6x6 candidates plus 3,200
random ones — zero disagreements anywhere. Confirmed code defects, all fixed
and pinned by tests (Rust suite now 13 delpi tests, Python 18): a u8 overflow
that turned impossible caps into an EMPTY dataset with exit 0; an infinite
loop when `--walls` exceeds the board's placeable segments; manifest git
provenance from a hard-coded path; verifier gaps (manifest counts, split
ranges, record order, caps block never validated); trainer resume bugs
(best-val weights not restored, `best.pt` resume silently restarting at step
0), non-atomic checkpoints, and a physics check that accepted a wall stop as
the dependent slide.

Two data findings change how results must be read (numbers reproduced with
`pyref/baselines.py --data-dir data/<tier>_v1 --split test`,
`results/baselines_simple_v1.json` / `baselines_multi_v1.json`, and the
duplicate count `results/dup_marks_v1.json`):

| v1 test split (8000 rows) | simple | multi |
|---|---|---|
| helper-blind geometric solver, exact (S,B) | 0.995 (unique candidate on 0.988) | not defined (mover pre-slides) |
| train-lookup on (p1,p2,T): coverage | 0.2735 | 0.0181 |
| train-lookup: exact-6 overall | 0.2706 | 0.0044 |
| duplicate (robots,target,cot) groups / instances | 18594 / 45480 of 160000 | 401 / 848 |
| groups spanning train and val/test | 3990 | 63 |

Reading: in the simple tier the subgoal is a function of (mover, target,
walls) alone — the helper's start decides only whether the instance exists —
so simple-tier accuracy is not evidence of reasoning about the helper; and
because the answer is nearly board-independent, 27% of v1 held-out rows had
their exact marks-and-answer in train on another board. The 2000-step smoke
of entry 3 (86.0% exact-6) is therefore inflated by up to those 27 points.
The multi tier has neither problem.

v1.1 (SPEC.md v1.1, engine commit ead6457): global de-duplication of
(robots, target, cot) across boards (default on), two per-instance clarity
statistics — `alt_subgoals_dplus1` (other dependent pairs reachable one move
above optimal; smoke: 69% of simple and 58% of multi instances have none)
and `blind_candidates` (subgoals a helper-blind solver would consider; 1 on
98.5% of simple instances) — with opt-in filters `--max-alt-subgoals` and
`--min-blind-candidates`; both fields are re-derived by the verifier.
Every training result now carries the two baselines and a breakdown of the
test metrics by these statistics. Generation cost rose ~3.5x per board
(the dedup pool scans four times more targets); still minutes.

## 5. v1.1 datasets regenerated and verified (2026-09-07, job 4997807)

`sbatch delpi-work/jobs/gen.slurm` (qgpu_exp, elapsed 21:57 = 0.05 node-hours;
log `runs/delpi/delpi_gen-4997807.out`; engine commit ff13f58a9b77; same
seed/split/per-board as entry 2, dedup on). The v1 sets are kept as
`data/{simple,multi}_v1` for comparison; the smoke of entry 3 trained on v1.

| tier | gen time | pool entries de-duplicated | verifier (all fields incl. alt/blind) | helper-blind exact (S,B) | train-lookup coverage / exact-6 |
|---|---|---|---|---|---|
| simple | 135 s | 38903 | 160000 checked, 0 problems, 227 s | 0.9938 (unique candidate 0.9868) | 0.0041 / 0.0000 |
| multi | 694 s | 450 | 160000 checked, 0 problems, 231 s | n/a | 0.0135 / 0.0000 |

Files: `results/verify_<tier>.json`, `results/stats_<tier>.{json,md}`,
`results/baselines_<tier>.json`, `results/render_<tier>.{txt,png}`.
Every board still yields 8 instances (boards below per-board: simple
0, multi 0).
Clarity statistics over all 160000 instances - alt_subgoals_dplus1: simple
{0: 110376, 1: 44546, 2: 4485, 3: 593}; multi {0: 89406, 1: 47662, 2: 16359, 3: 4800, 4: 1371, 5: 310, 6: 64, 7: 21, 8: 4, 9: 3}; blind_candidates (simple only): {1: 157835, 2: 2165}.
The marks-lookup leak of entry 4 is closed (0.0% exact-6 on both tiers);
the helper-blind property of the simple tier is unchanged by design.
Training runs on these sets: jobs 4997808 (simple, seq), 4997809 (simple,
par), 4997810 (multi, seq); results in entry 6.

## 6. Full training runs on the v1.1 datasets (2026-09-07, jobs 4997808/4997809/4997810)

`sbatch -J <name> delpi-work/jobs/train.slurm delpi-work/data/<tier> <mode> <tag> 40000`
(qgpu, one A100-40GB each, all three on acn25; logs `runs/delpi/<name>-<job>.out`;
results `results/<tag>.json` with `metric_defs`, `baselines`, `val_history`,
`test.by_clarity`; checkpoints `data/ckpt/<tag>/{best,final}.pt`, scratch
only). Model: d 128, 4 heads, 4 inner iterations, 301,056 parameters; bs 128,
Adam 1e-3, warmup 1000, grad clip 1, 40k steps, no curriculum. Test = the
8,000 instances of the 1,000 held-out boards, free-run decoding; the physics
replay of the predicted (S, B) plan on a 4,000-row stride (`metric_defs`).

| run | job | elapsed | s/step | acc S | acc B | exact-6 | plan valid | plan optimal |
|---|---|---|---|---|---|---|---|---|
| simple_seq_s0 | 4997808 | 4:53:45 (0.61 nh) | 0.438 | 0.9912 | 0.9945 | 0.9906 | 0.9902 | 0.9902 |
| simple_par_s0 | 4997809 | 0:49:57 (0.1 nh) | 0.074 | 0.9874 | 0.9910 | 0.9835 | 0.9835 | 0.9835 |
| multi_seq_s0 | 4997810 | 4:53:13 (0.61 nh) | 0.437 | 0.3255 | 0.3359 | 0.2985 | 0.3417 | 0.3075 |

Baselines on the same test rows (from each results JSON):
- simple_seq_s0: helper-blind exact 0.9935 (coverage 1.0, unique 0.985), train-lookup exact-6 0.0 (coverage 0.002)
- multi_seq_s0: helper-blind exact 0.0785 (coverage 0.3605, unique 0.359), train-lookup exact-6 0.0 (coverage 0.015) (the geometric solver is applied only
  where a two-slide mover plan exists on the multi tier)

Breakdown by clarity statistic (test):
- simple_seq_s0: alt_subgoals_dplus1: eq0 n=5631 exact6=0.9904 optimal=0.9897; gt0 n=2369 exact6=0.9911 optimal=0.9917 / blind_candidates: eq1 n=7894 exact6=0.9928 optimal=0.9926; gt1 n=106 exact6=0.8302 optimal=0.8182
- simple_par_s0: alt_subgoals_dplus1: eq0 n=5631 exact6=0.9844 optimal=0.9854; gt0 n=2369 exact6=0.9814 optimal=0.9791 / blind_candidates: eq1 n=7894 exact6=0.9885 optimal=0.9886; gt1 n=106 exact6=0.6132 optimal=0.6182
- multi_seq_s0: alt_subgoals_dplus1: eq0 n=4510 exact6=0.3328 optimal=0.3373; gt0 n=3490 exact6=0.2542 optimal=0.2686

Validation exact-6 by step: simple seq 2000: 0.798, 8000: 0.962, 14000: 0.980, 20000: 0.984, 26000: 0.982, 32000: 0.985, 38000: 0.986, 40000: 0.989; simple par
2000: 0.867, 8000: 0.958, 14000: 0.970, 20000: 0.973, 26000: 0.979, 32000: 0.979, 38000: 0.983, 40000: 0.980; multi seq 2000: 0.093, 8000: 0.203, 14000: 0.240, 20000: 0.265, 26000: 0.274, 32000: 0.281, 38000: 0.299, 40000: 0.301.

Reading.
1. Simple tier: solved. Sequential CoT reaches 99.06% exact six-token
   chains on unseen boards and 99.02% of its plans replay optimally, level
   with the helper-blind geometric baseline (99.35%). Where the helper's
   position is actually needed (106 test rows with two geometric
   candidates) the sequential model gets 83.0% and the parallel one 61.3%,
   so sequential decoding does use the helper mark, parallel decoding
   barely does. Copy tokens are perfect; the whole error is in S.
2. Multi tier: not solved by this model. 29.85% exact chains and 30.75%
   optimal plans (34.2% playable within two extra moves). Given the true S,
   B is right 87.0% of the time under teacher forcing
   (acc_tok_tf[5] = 0.8695), so the missing capability is
   finding S — the helper's parking cell — when legs are several slides
   long. The validation curve was still rising at 40k (0.2805 at 32k,
   0.299 at 38k), so the run is under-trained rather than plateaued, and
   instances with a one-move-worse alternative subgoal are harder
   (25.4% vs 33.3%).
3. Cost: the three runs together used 1.32 node-hours; the whole day's
   compute (generation, verification, smoke, runs) is under 1.5 node-hours.

Next levers, in the order delpi-lab's lessons suggest: a d*-ordered
curriculum on the multi tier (start at four-move instances, then 5..8) with
more inner iterations for the S token; longer budgets (the curve is still
rising); more boards rather than more instances per board; and the
`--min-blind-candidates 2` tier so the simple tier also requires the helper.

## 7. What the model sees and emits; why the multi tier fails; the campaign (2026-09-07 evening)

**Visualization** (`train/visualize.py`, outputs `results/viz/<run>/`: one PNG
and text file per instance, `index.html`, `summary.txt`; local files). Per
instance: the model input (walls from the 16 wall-config ids, the three marks),
then one panel per CoT step with the fed prefix, the softmax over the 256
cells, predicted vs true cell, p(true) and its rank, then the true moves and
the predicted (S, B) plan replayed. Free-run argmaxes are cross-checked against
`cot_rr.predict` and the drawn replay against `data.plan_check` on every row.
Rendered: 4 simple-tier and 6 multi-tier test instances (half correct, half
wrong). What the failures look like: the four copy tokens are always p = 1.0;
on wrong multi rows the S-step mass is spread along rows/columns through the
two robots and lands on a few confidently wrong cells (top-1 0.48 vs 0.70 on
correct rows, entropy 1.97 vs 1.08 nats over 300 rows), often on cells the
helper cannot even reach; once S is wrong, B follows S deterministically and
the plan is unplayable. Simple-tier failures are binary side errors (the
parking cell on the wrong side of the target, p = 0.97 vs 0.03).

**Error analysis** (`analysis/multi_errors.md` + `.json`, script
`analysis/multi_error_analysis.py`; multi_seq_s0 on a 2,000-row stride sample
of the test split, free-run; sample exact-6 0.2830 vs 0.2985 on the full split,
a composition effect). Everything reduces to the S token: B is right 92.5%
given a correct S and 4.8% given a wrong one; exact-6 and physics-optimal
coincide row for row. Exact-6 by d*: 4: 0.459, 5: 0.335, 6: 0.164, 7: 0.162,
8: 0.043. Holding d* fixed, a two-slide leg after the bottleneck costs
0.24 (e.g. d* = 5: post = 1 0.429 vs post = 2 0.151), helper path length
+0.085, near-ambiguity +0.040, and border support cells are easier (+0.086).
The true S is in the model's top 5 on 40% of error rows only; median miss 7
cells; 45% of wrong S cells are not helper-reachable (8.6% base rate) although
91% are wall nodes and 99% carry a geometrically consistent B. Horizontal
dependent slides beat vertical ones by 0.085 at fixed d* (a row-major cell-id
effect worth a follow-up). Evaluating the trained model with 8 inner
iterations instead of 4 drops it to 0.14: iteration depth must be trained.

**Campaign** (levers ranked by the analysis; trainer flags added:
`--curriculum dstar`, `--amp`, `--pretrained`, `--innerT-eval`, per-d*
breakdowns and top-5/rank metrics; `jobs/train_long.slurm` 12 h):

| job | tag | change vs multi_seq_s0 | projected |
|---|---|---|---|
| 5004394 | multi_amp_T8_smoke | qgpu_exp check of `--amp --innerT 8`, 1500 steps | 0.1 nh |
| 5004395 | multi_seq_curr | d*-curriculum (caps 4/5/6/8 over 15/20/25/40% of steps) | 5 h, 0.6 nh |
| 5004396 | multi_seq_pre_simple | weights initialised from simple_seq_s0 | 5 h, 0.6 nh |
| 5004397 | multi_seq_T8 | 8 inner iterations | ~10 h, 1.25 nh |
| 5004398 | multi_seq_T8_curr | 8 inner iterations + d*-curriculum | ~10 h, 1.25 nh |

Results in entry 8.

Addendum (2026-09-07 23:50). Job 5004394 (`results/multi_amp_T8_smoke.json`)
confirmed `--amp --innerT 8` on the A100: bf16 autocast active, 0.53 s/step
(8 iterations in fp32 would be ~0.88 s; the fp32 4-iteration baseline is
0.44 s), learning normal (val exact-6 0.061 at step 1500 vs 0.094 at step
2000 for the baseline). The two fp32 innerT-8 jobs (5004397/5004398) were
cancelled before starting and resubmitted with `--amp` and 60k steps
(projected 8.8 h each, 1.1 nh): **5004416 multi_seq_T8_amp**,
**5004417 multi_seq_T8_curr_amp**. Jobs 5004395 (curriculum) and 5004396
(init from simple) are unchanged.

## 8. Multi-tier campaign, first two runs (2026-09-08 morning; jobs 5004395, 5004396)

Same protocol as entry 6 (multi tier, 40k steps, 4.9 h = 0.61 nh each,
test = 8,000 instances on 1,000 unseen boards, free-run). Results
`results/multi_seq_curr.json`, `results/multi_seq_pre_simple.json`.

| run | job | change vs baseline | exact-6 | acc S | plan optimal | top-5 S | exact-6 by d* 4/5/6/7/8 |
|---|---|---|---|---|---|---|---|
| multi_seq_s0 | 4997810 | baseline (entry 6) | 0.2985 | 0.3255 | 0.3075 | n/a | n/a |
| multi_seq_curr | 5004395 | d*-curriculum 4/5/6/8 over 15/20/25/40% of steps | 0.2129 | 0.2328 | 0.2117 | 0.4846 | 0.362 / 0.263 / 0.115 / 0.101 / 0.004 |
| multi_seq_pre_simple | 5004396 | weights initialised from simple_seq_s0 | 0.4208 | 0.4425 | 0.4133 | 0.747 | 0.593 / 0.504 / 0.308 / 0.253 / 0.073 |

Validation exact-6 by step — curriculum: 2k 0.100, 10k 0.163, 18k 0.192,
26k 0.219, 34k 0.214, best 0.2345; init from simple: 2k 0.188, 10k 0.229,
18k 0.288, 26k 0.385, 34k 0.427, best 0.430 at 40k and still rising.

Reading. The d*-curriculum HURT (-8.6 points; every d* bucket worse), so
ordering rows by plan length does not transfer here — the last, full-data
stage had only 40% of the budget and the early stages did not produce a
better starting point. Initialising from the simple-tier model is the first
clear win: +12.2 points exact-6, the true S in the top 5 on 74.7% of test
rows (median rank 2), gains at every d* (4: 0.593 vs 0.459; 8: 0.073 vs
0.043), and the curve had not flattened. Follow-ups submitted: 5011273
`multi_seq_pre_simple_80k` (resume the same run for 40k more steps, 0.6 nh)
and 5011274 `multi_seq_pre_T8_amp` (simple init + 8 inner iterations + bf16,
60k steps, 1.1 nh). The two innerT-8 runs of entry 7 (5004416/5004417) are
still waiting in the qgpu queue.
