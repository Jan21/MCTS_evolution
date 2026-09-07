# Error analysis of the multi-tier CoT model (`multi_seq_s0`)

Generated 2026-09-07 22:19:53 on the Karolina login node (CPU, torch 2.13.0+cu130), by `analysis/multi_error_analysis.py`:

```
ml purge; ml Python/3.11.5-GCCcore-13.2.0
source /scratch/project/open-37-42/petrhyner/venv/bin/activate
cd /scratch/project/open-37-42/petrhyner/MCTS_evolution/delpi-work
OMP_NUM_THREADS=8 python analysis/multi_error_analysis.py --nrows 2000 --simple-nrows 2000
```

Checkpoint `/scratch/project/open-37-42/petrhyner/MCTS_evolution/delpi-work/data/ckpt/multi_seq_s0/best.pt` (step 40000, best_val exact6 0.3015, 301056 params, d=128 heads=4 innerT=4 mode=seq), rebuilt with `train/cot_rr.Model` from the checkpoint's own `args`; no retraining. Rows: a stride-4 sample of the `data/multi` **test** split (2000 of 8000 instances, 1000 of 1000 held-out boards), free-run decoding.

Overall on these rows: exact6 **0.283**, acc_S 0.306, acc_B 0.316, per-token free-run [1.0, 1.0, 1.0, 0.306, 1.0, 0.316], teacher-forced per-token [1.0, 1.0, 1.0, 0.306, 1.0, 0.8725]. (FINDINGS 6 reports 0.2985 / 0.3255 / 0.3359 on all 8000 test rows; the gap is this 2000-row subsample, which happens to over-represent the hardest class: mover_post = 2 is 0.43 of the sample against 0.395 of the split. Post-stratifying the sample's own rates back onto the full split's composition gives exact6 0.2927 by mover_post, 0.2817 by d*.)

## 0. Composition of the sampled rows vs the full test split

| field | value | sample_n | sample_frac | full_n | full_frac |
|---|---|---|---|---|---|
| d_star | 4 | 464 | 0.232 | 1761 | 0.2201 |
| d_star | 5 | 645 | 0.3225 | 2661 | 0.3326 |
| d_star | 6 | 537 | 0.2685 | 2158 | 0.2697 |
| d_star | 7 | 284 | 0.142 | 1174 | 0.1467 |
| d_star | 8 | 70 | 0.035 | 246 | 0.0307 |
| helper_slides | 1 | 872 | 0.436 | 3470 | 0.4338 |
| helper_slides | 2 | 669 | 0.3345 | 2648 | 0.331 |
| helper_slides | 3 | 459 | 0.2295 | 1882 | 0.2352 |
| mover_pre | 0 | 379 | 0.1895 | 1379 | 0.1724 |
| mover_pre | 1 | 838 | 0.419 | 3331 | 0.4164 |
| mover_pre | 2 | 783 | 0.3915 | 3290 | 0.4113 |
| mover_post | 1 | 1140 | 0.57 | 4840 | 0.605 |
| mover_post | 2 | 860 | 0.43 | 3160 | 0.395 |
| dep_dir | 0 | 530 | 0.265 | 1995 | 0.2494 |
| dep_dir | 1 | 439 | 0.2195 | 2021 | 0.2526 |
| dep_dir | 2 | 554 | 0.277 | 2078 | 0.2597 |
| dep_dir | 3 | 477 | 0.2385 | 1906 | 0.2382 |
| alt>0 | 0 | 1133 | 0.5665 | 4510 | 0.5637 |
| alt>0 | 1 | 867 | 0.4335 | 3490 | 0.4363 |
| S_on_border | 0 | 895 | 0.4475 | 3530 | 0.4412 |
| S_on_border | 1 | 1105 | 0.5525 | 4470 | 0.5587 |

## 1. exact6 / acc_S / acc_B by instance property (multi tier)

**d\***

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 4 | 464 | 0.4591 | 0.4892 | 0.4935 |
| 5 | 645 | 0.3349 | 0.3612 | 0.3643 |
| 6 | 537 | 0.1639 | 0.1844 | 0.2067 |
| 7 | 284 | 0.162 | 0.1761 | 0.1866 |
| 8 | 70 | 0.0429 | 0.0429 | 0.0571 |

**helper_slides**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 1 | 872 | 0.4014 | 0.4369 | 0.4151 |
| 2 | 669 | 0.1973 | 0.2138 | 0.2481 |
| 3 | 459 | 0.183 | 0.1917 | 0.2266 |

**mover_pre**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 0 | 379 | 0.2269 | 0.2691 | 0.2665 |
| 1 | 838 | 0.3091 | 0.3246 | 0.3425 |
| 2 | 783 | 0.2822 | 0.304 | 0.3116 |

**mover_post**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 1 | 1140 | 0.4026 | 0.4158 | 0.4535 |
| 2 | 860 | 0.1244 | 0.1605 | 0.1337 |

**alt_subgoals_dplus1 (0 vs >0)**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 0 | 1133 | 0.3151 | 0.3372 | 0.3495 |
| >0 | 867 | 0.2411 | 0.2653 | 0.2722 |

**alt_subgoals_dplus1 (value)**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 0 | 1133 | 0.3151 | 0.3372 | 0.3495 |
| 1 | 584 | 0.2586 | 0.2808 | 0.2842 |
| 2 | 218 | 0.2018 | 0.2385 | 0.2431 |
| 3 | 46 | 0.1739 | 0.1739 | 0.2174 |
| 4 | 17 | 0.3529 | 0.3529 | 0.4118 |
| 5 | 1 | 0.0 | 0.0 | 0.0 |
| 6 | 1 | 0.0 | 0.0 | 0.0 |

**true S on the border row/column**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| border | 1105 | 0.3059 | 0.3267 | 0.3457 |
| interior | 895 | 0.2547 | 0.2804 | 0.2793 |

**dep_dir**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 0 up | 530 | 0.2189 | 0.2453 | 0.2566 |
| 1 down | 439 | 0.2437 | 0.2802 | 0.2802 |
| 2 left | 554 | 0.343 | 0.3502 | 0.3682 |
| 3 right | 477 | 0.3208 | 0.3459 | 0.3543 |

**mover_pre + mover_post**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| pre+post=1 | 132 | 0.3258 | 0.3258 | 0.4242 |
| pre+post=2 | 739 | 0.3491 | 0.3762 | 0.3857 |
| pre+post=3 | 862 | 0.2842 | 0.3074 | 0.3109 |
| pre+post=4 | 267 | 0.0749 | 0.0974 | 0.0861 |

**helper_slides x mover_pre (cross)**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| h=1,pre=0 | 145 | 0.2552 | 0.3448 | 0.2621 |
| h=1,pre=1 | 387 | 0.4522 | 0.4703 | 0.4703 |
| h=1,pre=2 | 340 | 0.4059 | 0.4382 | 0.4176 |
| h=2,pre=0 | 150 | 0.2267 | 0.2467 | 0.2933 |
| h=2,pre=1 | 285 | 0.193 | 0.2105 | 0.2351 |
| h=2,pre=2 | 234 | 0.1838 | 0.1966 | 0.235 |
| h=3,pre=0 | 84 | 0.1786 | 0.1786 | 0.2262 |
| h=3,pre=1 | 166 | 0.1747 | 0.1807 | 0.2289 |
| h=3,pre=2 | 209 | 0.1914 | 0.2057 | 0.2249 |

**d\* x alt_subgoals (cross)**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| d*=4,alt=0 | 305 | 0.5115 | 0.5377 | 0.5508 |
| d*=4,alt=>0 | 159 | 0.3585 | 0.3962 | 0.3836 |
| d*=5,alt=0 | 390 | 0.3282 | 0.3538 | 0.3487 |
| d*=5,alt=>0 | 255 | 0.3451 | 0.3725 | 0.3882 |
| d*=6,alt=0 | 291 | 0.1787 | 0.1959 | 0.2371 |
| d*=6,alt=>0 | 246 | 0.1463 | 0.1707 | 0.1707 |
| d*=7,alt=0 | 118 | 0.1525 | 0.1695 | 0.1695 |
| d*=7,alt=>0 | 166 | 0.1687 | 0.1807 | 0.1988 |
| d*=8,alt=0 | 29 | 0.1034 | 0.1034 | 0.1034 |
| d*=8,alt=>0 | 41 | 0.0 | 0.0 | 0.0244 |

**d\* x helper_slides (cross, controls for length)**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| d*=4,h=1 | 379 | 0.4855 | 0.5224 | 0.504 |
| d*=4,h=2 | 85 | 0.3412 | 0.3412 | 0.4471 |
| d*=5,h=1 | 380 | 0.4026 | 0.4342 | 0.4132 |
| d*=5,h=2 | 218 | 0.2248 | 0.2477 | 0.2752 |
| d*=5,h=3 | 47 | 0.2979 | 0.2979 | 0.383 |
| d*=6,h=1 | 113 | 0.115 | 0.1593 | 0.1239 |
| d*=6,h=2 | 282 | 0.1773 | 0.195 | 0.2234 |
| d*=6,h=3 | 142 | 0.1761 | 0.1831 | 0.2394 |
| d*=7,h=2 | 84 | 0.0476 | 0.0595 | 0.0595 |
| d*=7,h=3 | 200 | 0.21 | 0.225 | 0.24 |
| d*=8,h=3 | 70 | 0.0429 | 0.0429 | 0.0571 |

**d\* x mover_post (cross, controls for length)**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| d*=4,post=1 | 319 | 0.5517 | 0.5549 | 0.5987 |
| d*=4,post=2 | 145 | 0.2552 | 0.3448 | 0.2621 |
| d*=5,post=1 | 427 | 0.4286 | 0.4473 | 0.4684 |
| d*=5,post=2 | 218 | 0.1514 | 0.1927 | 0.1606 |
| d*=6,post=1 | 255 | 0.2471 | 0.2588 | 0.3255 |
| d*=6,post=2 | 282 | 0.0887 | 0.117 | 0.0993 |
| d*=7,post=1 | 139 | 0.2662 | 0.2878 | 0.3094 |
| d*=7,post=2 | 145 | 0.0621 | 0.069 | 0.069 |
| d*=8,post=2 | 70 | 0.0429 | 0.0429 | 0.0571 |

**d\*-stratified effect sizes** (difference in `exact6` between the two groups, pooled over the d\* strata where both are non-empty and weighted by stratum size; the marginal difference is shown next to it so the confounding with plan length is visible)

| contrast | marginal_diff | d_star_stratified_diff | strata_used | n_rows_used |
|---|---|---|---|---|
| mover_post=1 - mover_post=2 | 0.2782 | 0.238 | 4 | 1930 |
| helper_slides=1 - helper_slides=3 | 0.2184 | 0.0428 | 2 | 682 |
| helper_slides=1 - helper_slides>=2 | 0.2099 | 0.0851 | 3 | 1646 |
| mover_pre<=1 - mover_pre=2 | 0.0012 | -0.1905 | 3 | 1466 |
| alt=0 - alt>0 | 0.074 | 0.0401 | 5 | 2000 |
| S on border - S interior | 0.0511 | 0.0858 | 5 | 2000 |
| dep_dir horizontal - dep_dir vertical | 0.1026 | 0.0846 | 5 | 2000 |

**helper slide-distance from the helper start to the TRUE S** (slide-BFS with the mover parked on its start cell; -1 = the helper cannot reach it without the mover moving first)

| helper dist to S | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| -1 | 171 | 0.3567 | 0.3977 | 0.3801 |
| 1 | 805 | 0.3963 | 0.4286 | 0.4099 |
| 2 | 602 | 0.191 | 0.2043 | 0.2458 |
| 3 | 392 | 0.1556 | 0.1633 | 0.2015 |
| 4 | 6 | 0.5 | 0.5 | 0.5 |
| 5 | 7 | 0.2857 | 0.2857 | 0.2857 |
| 6 | 6 | 0.3333 | 0.3333 | 0.3333 |
| 8 | 5 | 0.2 | 0.6 | 0.2 |

## 2. The S token

Rank of the TRUE support cell in the S-step softmax (n = 2000); top-5 hit rate **0.5855**, median rank 4, mean p(true S) 0.2526, mean p(argmax) 0.548.

| rank | rows | frac | of the 1388 S-errors |
|---|---|---|---|
| rank1 | 612 | 0.306 | - |
| rank2_5 | 559 | 0.2795 | 559 |
| rank6_20 | 379 | 0.1895 | 379 |
| rank_gt20 | 450 | 0.225 | 450 |

| d_star | n | median_rank | top5_hit |
|---|---|---|---|
| 4 | 464 | 2 | 0.7888 |
| 5 | 645 | 2 | 0.6884 |
| 6 | 537 | 7 | 0.4469 |
| 7 | 284 | 9 | 0.3908 |
| 8 | 70 | 34 | 0.1429 |

| alt | n | median_rank | top5_hit |
|---|---|---|---|
| 0 | 1133 | 3 | 0.6125 |
| >0 | 867 | 4 | 0.5502 |

**What the PREDICTED S looks like** (fractions; `wallnode` = a walls-only slide of some other cell stops there; `alt_support` = it is the support cell of some dependent pair on a joint path of cost <= d*+1, via `pyref/joint_bfs.alt_subgoal_pairs`)

| property of predicted S | all n=2000 | S wrong n=1388 | S right n=612 |
|---|---|---|---|
| wallnode | 0.9345 | 0.9056 | 1.0 |
| border_pred | 0.566 | 0.5555 | 0.5899 |
| adj_Strue | 0.0465 | 0.067 | 0.0 |
| adj_Btrue | 0.3435 | 0.054 | 1.0 |
| same_rowcol_Strue | 0.636 | 0.4755 | 1.0 |
| alt_support | 0.3435 | 0.054 | 1.0 |
| adj_Bpred | 0.995 | 0.9928 | 1.0 |
| eq_p1 | 0.036 | 0.0375 | 0.0327 |
| eq_p2 | 0.0015 | 0.0022 | 0.0 |
| eq_T | 0.0005 | 0.0007 | 0.0 |

Helper reachability of the predicted S: unreachable (mover parked) on 695/2000 rows overall and on 627/1388 of the S-error rows; for comparison the TRUE S is unreachable that way on 171/2000 rows (those need the mover to move first).

Manhattan distance from the predicted to the true S on the 1388 S-error rows: median 7; histogram {"1": 93, "2": 144, "3": 113, "4": 114, "5": 114, "6": 92, "7": 91, "8": 92, "9": 69, "10": 65, "11": 78, "12": 62, "13": 46, "14": 37, "15": 43, "16": 39, "17": 20, "18": 20, "19": 10, "20": 13, "21": 8, "22": 6, "23": 4, "24": 4, "25": 2, "26": 2, "27": 3, "28": 1, "30": 3}.

Predicted dependent direction (the d with `beyond(B_pred, d) == S_pred`) equals the true `dep_dir` on 0.5125 of all rows and 0.3307 of the S-error rows.

## 3. The B token given the predicted S

| quantity | n | value |
|---|---|---|
| free-run acc_B | 2000 | 0.316 |
| teacher-forced acc_B (true S in the prefix) | 2000 | 0.8725 |
| acc_B \| predicted S correct | 612 | 0.9248 |
| acc_B \| predicted S wrong | 1388 | 0.0476 |
| geometry consistent (B_pred == S_pred - step, i.e. adjacent) | 2000 | 0.995 |
| geometry consistent \| S correct | 612 | 1.0 |
| geometry consistent \| S wrong | 1388 | 0.9928 |

| d_star | n | geom_consistent |
|---|---|---|
| 4 | 464 | 0.9935 |
| 5 | 645 | 0.9922 |
| 6 | 537 | 0.9981 |
| 7 | 284 | 0.9965 |
| 8 | 70 | 1.0 |

## 4. Physics of the predicted plan (`train/data.plan_check`)

| group | n | optimal | valid_but_longer | invalid | n_valid_but_longer |
|---|---|---|---|---|---|
| all | 2000 | 0.283 | 0.0335 | 0.6835 |  |
| d*=4 | 464 | 0.4591 | 0.028 | 0.5129 | 13 |
| d*=5 | 645 | 0.3349 | 0.0295 | 0.6357 | 19 |
| d*=6 | 537 | 0.1639 | 0.041 | 0.7952 | 22 |
| d*=7 | 284 | 0.162 | 0.0458 | 0.7923 | 13 |
| d*=8 | 70 | 0.0429 | 0.0 | 0.9571 | 0 |

`exact6` and `optimal` coincide row for row on this sample: 566 exact-6, 566 optimal, 0 optimal without being exact-6, 0 exact-6 without being optimal. The only extra credit the physics metric gives is the 67 valid-but-longer plans (0.0335 of all rows).

## 5. `simple_seq_s0` on the helper-dependent simple-tier rows

Test-split `blind_candidates` histogram: {"1": 7894, "2": 106} -- so **106** of the 8000 test rows need the helper mark to disambiguate the subgoal. Reference column: the same model on a stride-4 2000-row sample of the same test split.

| rows | n | exact6 | acc_S | acc_B | optimal | acc_B_tf | top5_S |
|---|---|---|---|---|---|---|---|
| blind_candidates > 1 | 106 | 0.8302 | 0.8302 | 0.8774 | 0.8302 | 0.9906 | 0.9717 |
| stride sample (all) | 2000 | 0.993 | 0.9935 | 0.9955 | 0.993 | 0.999 | 1.0 |

**Does it pick the wrong geometric candidate?** (`data.blind_geometric_candidates`, the (S, B) pairs a helper-blind solver would consider; all 106 rows have exactly 2)

| outcome | rows |
|---|---|
| predicted pair == the true pair | 88 |
| predicted pair = the OTHER geometric candidate | 4 |
| predicted pair is not a geometric candidate at all | 14 |
| -- of those, predicted S == the helper's own start cell | 4 |
| the true pair is the lowest-S candidate (what the blind baseline picks) | 56 |
| the model picks the lowest-S candidate | 50 |

Breakdowns on the 106 rows (d*, helper_slides, mover_pre, mover_post are constant on the simple tier: 3 / 1 / 0 / 1):

**alt_subgoals_dplus1**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 0 | 83 | 0.8072 | 0.8072 | 0.8434 |
| >0 | 23 | 0.913 | 0.913 | 1.0 |

**true S on the border**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| border | 40 | 0.925 | 0.925 | 0.95 |
| interior | 66 | 0.7727 | 0.7727 | 0.8333 |

**dep_dir**

| group | n | exact6 | acc_S | acc_B |
|---|---|---|---|---|
| 0 up | 30 | 0.8 | 0.8 | 0.8333 |
| 1 down | 22 | 0.7727 | 0.7727 | 0.8636 |
| 2 left | 25 | 0.84 | 0.84 | 0.88 |
| 3 right | 29 | 0.8966 | 0.8966 | 0.931 |

S-token softmax on the 106 rows: top-5 hit 0.9717, rank histogram {"rank1": 88, "rank2_5": 15, "rank6_20": 0, "rank_gt20": 3}. B given the predicted S: acc_B 0.8774 free-run, 0.9906 teacher-forced, 1.0 when S is right; geometry consistent on 0.9057 of rows (0.4444 when S is wrong). Physics: optimal 0.8302, valid-but-longer 0.0, invalid 0.1698.

## 6. Diagnosis

**It is one token.** The multi-tier failure is entirely the `S` token. The four
copy tokens are perfect (free-run per-token accuracy `[1.0, 1.0, 1.0, 0.306,
1.0, 0.316]`), `B` is right 0.9248 of the time when the predicted `S` is right
and 0.0476 when it is not, and with the true `S` forced into the prefix `B`
jumps to 0.8725. Free-run `exact6` and physics-`optimal` coincide row for row
(566 and 566; no row is optimal without being exact and none is exact without
being optimal), so `exact6` = `optimal` = 0.2830 is a single number, and the
physics metric's only extra credit is 67 valid-but-longer plans (0.0335).

**Which factor dominates: plan length, and inside a fixed length the leg AFTER
the bottleneck.** `exact6` falls 0.4591 -> 0.3349 -> 0.1639 -> 0.1620 -> 0.0429
across `d* = 4..8`. Because `d* = helper_slides + mover_pre + 1 + mover_post`,
the marginal per-leg tables are confounded with `d*`, so section 1 also gives
`d*`-stratified effect sizes. They separate cleanly:

| contrast | marginal | stratified by d\* |
|---|---|---|
| mover_post 1 vs 2 | +0.2782 | **+0.2380** |
| helper_slides 1 vs >=2 | +0.2099 | +0.0851 |
| helper_slides 1 vs 3 | +0.2184 | +0.0428 |
| mover_pre <=1 vs 2 | +0.0012 | **-0.1905** |
| alt_subgoals 0 vs >0 | +0.0740 | +0.0401 |
| S on border vs interior | +0.0511 | +0.0858 |
| dep_dir horizontal vs vertical | +0.1026 | +0.0846 |

So at a FIXED plan length, moving one slide out of the post-bottleneck leg and
into the pre-bottleneck leg is worth 0.16-0.30 of `exact6` (post = 2 loses
0.238; pre = 2 actually GAINS 0.19 over pre <= 1, which is the same statement
seen from the other side): d*=4 0.5517 vs 0.2552, d*=5 0.4286 vs 0.1514, d*=6
0.2471 vs 0.0887, d*=7 0.2662 vs 0.0621. That is the shape of a search problem,
not a memorisation problem - `mover_post` is exactly the parameter that sets how
large the candidate set for `B` is (with post = 1 the bottleneck must lie on one
of the four wall-slide rays into `T`; with post = 2 it is the two-slide
preimage). Helper path length is a real but much weaker factor once length is
controlled (+0.085 for a one-slide helper), and the raw helper slide-distance to
the true `S` shows the same gradient (exact6 0.3963 / 0.1910 / 0.1556 at
distance 1 / 2 / 3). Near-ambiguity is third-order (+0.040 stratified) and is
not monotone across strata (it costs 0.153 at d* = 4 and reverses sign at d* = 5
and 7). The border is NOT a failure mode - border support cells are EASIER
(+0.086 stratified), so nothing is going wrong at the edges. The one unexpected
asymmetry is `dep_dir`: horizontal dependent slides beat vertical ones by 0.085
even at fixed `d*` (left 0.3430, right 0.3208 vs up 0.2189, down 0.2437), which
is worth a look given that cell ids are row-major (a horizontal neighbour is
id +/- 1, a vertical one id +/- 16) and the model decodes by dot product against
the position table.

**The errors are not near-misses.** On the 1,388 rows where `S` is wrong, the
true `S` is in the top 5 of the softmax only 0.4027 of the time and outside the
top 20 on 450 of them; the median rank of the true `S` degrades 2 -> 2 -> 7 -> 9
-> 34 across `d* = 4..8`, i.e. the long instances do not merely confuse the
model, they leave it with no trace of the answer. What it emits instead is
locally well-formed and globally unrelated: 0.9056 of the wrong `S` cells are
wall nodes (a walls-only slide can stop there), 0.9928 of the wrong rows still
have `B_pred` adjacent to `S_pred` in a direction that could carry a dependent
stop, and only 0.0540 of the wrong cells support ANY dependent pair reachable
within `d* + 1` (`joint_bfs.alt_subgoal_pairs`) while 0.0540 are adjacent to the
true `B`. 45.2% of the wrong cells (627/1,388) are not even reachable by the
helper with the mover parked on its start, against an 8.6% base rate among the
TRUE support cells; the median Manhattan distance from the predicted to the true
`S` is 7 cells; and the predicted dependent direction matches the true one on
only 0.3307 of the wrong rows. The model has learned the local grammar of a
subgoal and is guessing which one.

**Simple tier, for contrast.** On the 106 test rows where the helper mark is
actually needed (`blind_candidates` = 2) `simple_seq_s0` scores 0.8302 against
0.528 for the lowest-`S` tie-break a helper-blind solver would use, so it does
read the helper. Of its 18 errors only 4 pick "the other geometric candidate";
14 name a pair that is not a blind candidate at all, and 4 of those name the
helper's own start cell (forbidden by SPEC C4). Same signature - wrong global
choice, right local form, at a quarter of the error rate (18/106 = 17.0% of
rows against 1,388/2,000 = 69.4% on the multi tier).

## 7. Three most promising training levers, ranked

None of these is TESTED here; this is an error analysis of one checkpoint and
the ranking is a prediction from its error structure.

1. **More inner iterations (`--innerT` 4 -> 8 or 12).** The only evidence in
   this data that isolates a mechanism from the data mix is the `d*`-stratified
   `mover_post` effect (+0.238, four strata, 1,930 rows): at a fixed plan length
   the model fails exactly when the bottleneck has to be found by a two-slide
   backward search from `T` rather than a one-slide one, and it succeeds more
   when the same budget is spent on pre-bottleneck mover slides (-0.19 for
   pre <= 1). A weight-tied recurrent trunk with a FIXED 4 iterations per CoT
   step spends the same compute on a d* = 4 and a d* = 8 instance; the softmax
   evidence says the long rows do not lose a close race, they lose the answer
   entirely (median rank 34 at d* = 8, 450/1,388 errors outside the top 20),
   which is what a compute-starved search looks like rather than a
   capacity-starved one. Cost: innerT is linear in step time, so 8 iterations
   roughly doubles 0.437 s/step -> about 10 h for 40k steps (1.2 node-hours per
   run); the `qgpu` 48 h cap is not a problem but the 10:00-18:00 cooling
   reservation is, so chain overnight.
2. **d\*-curriculum (train d* = 4, then admit 5..8).** 44.7% of the test split
   (45.1% of all 160,000 instances, FINDINGS 2) is d* >= 6, where the model
   currently scores 0.1639 / 0.1620 / 0.0429 and the true cell is usually not
   even in its top 20 - those rows contribute a
   gradient toward a nearly uniform target and dilute the d* = 4-5 rows that are
   demonstrably learnable (0.4591 / 0.3349 already). The d* = 4, post = 1
   subclass reaches 0.5517, so there IS a solvable core to saturate first.
   delpi-lab's recorded warning about curricula concerned a total-distance
   REGRESSION head (`--tcurr`), not the ordering of training rows, so it does
   not contradict this. Cheapest lever: same 40k steps, one sampling change.
3. **Weight init from `simple_seq_s0`, or mixing the two tiers.** The simple
   checkpoint already has the sub-skill the multi errors show is intact and the
   sub-skill they show is missing is the same one, one slide deeper: local
   subgoal grammar is at 0.9928 geometric consistency on the multi tier, and the
   simple tier's d* = 3 version of the question is solved at 0.9930 (0.8302 on
   the rows that need the helper). The multi tier's nearest analogue, d* = 4
   with post = 1 (n = 319), is only at 0.5517, so the transferable part has not
   transferred. The risk is documented in FINDINGS 4-6 and must be controlled:
   the simple tier is solvable helper-blind (geometric baseline 0.9935 there
   against 0.0785 on multi), so a simple-initialised model may carry a
   helper-ignoring prior; pretrain-then-finetune on multi only, or a mixed
   training set, is safer than init alone, and the `blind_candidates > 1`
   subset is the ready-made probe for whether the prior took hold.

Ranked out on this evidence: **larger d** - the failure is search depth, not
capacity (the errors are well-formed and the copy tokens are already perfect),
and delpi-lab's RESULTS record that bigger trunks mostly memorise; and **longer
training alone** - the val curve was still rising at 40k (0.281 @ 32k, 0.299 @
38k, 0.3015 @ 40k, FINDINGS 6) but at roughly 1.5 points per 6k steps it cannot
close a 70-point gap, so more steps is a cheap add-on to levers 1-2, not a lever.


## Files

| path | what |
|---|---|
| `analysis/multi_error_analysis.py` | the script that produced both files (CPU, no training) |
| `analysis/multi_errors.json` | every number in this report, machine-readable |
| `analysis/multi_errors.md` | this report |
| `analysis/multi_errors_arrays.npz` | per-row arrays of the multi run (hit, pred, tgt, d_star, ranks, physics masks) |
| `analysis/.pred_cache/*.npz` | cached free-run / teacher-forced predictions + S,B logits, so a rerun skips the 3-minute CPU inference |

