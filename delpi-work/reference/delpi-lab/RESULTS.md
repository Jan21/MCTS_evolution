# Waypoint-maze CoT results (2026-09-06/07, ciirc 133061 + 133404)

Task: grid carries three marks (start / box / goal), no ids given; model reads the
cells with role tokens (CoT ids, CE aux), evolves them recurrently, predicts
d(start->box) + d(box->goal). Unseen-layout eval. Single-segment references:
G11 .997, G15 .980 (with 9k maps + tcurr; see README).

## Round 1 (parallel 3-token evolution, sum readout)

| arm | G11 | G15 |
|---|---|---|
| read (id aux) | .498 | .389 |
| oracle (ids given) | - | .368 |
| flat (no waypoint term) | - | .359 |
| read, no curriculum | - | .485 |
| readnoaux | .450 | .026 |

Findings: reading is trivial (98-99% id accuracy with aux; never emerges without it);
oracle = read, so the failure is NOT perception; the two-segment metric itself broke
(G11 .997 -> .50). Diagnosis: single-segment success is pair-conditioned computation,
and one middle token cannot serve two pairs at once. Total-distance tcurr hurts here.

## Round 2 (fixes)

| arm (all segsup unless noted) | G11 | G15 |
|---|---|---|
| readseg = read + per-segment supervision | **.994** | **.587** |
| seq = sequential pair-by-pair evolution | **.996** | .558 |
| dupmid = one middle-token copy per pair | **.995** | .542 |
| seq without segment supervision | - | .463 |
| seq + total-distance tcurr | - | .457 |

Verdict: per-segment supervision is the load-bearing fix (architecture change not
required); G11 fully restored to the single-segment regime. G15 improved (.49 -> .59)
but remains scale-bound, mirroring the single-segment bed before its data+curriculum
round; next levers there: more triples per map and a segment-aware curriculum.

Meta-lesson (consistent across beds): pair-conditioned computation is powerful but
does not compose by itself; decomposed supervision (or sequential per-pair passes)
restores compositionality.
