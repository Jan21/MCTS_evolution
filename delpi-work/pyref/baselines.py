#!/usr/bin/env python
"""Reference baselines for a delpi_simple dataset (SPEC §3b, §9).

Two cheap non-learning predictors that every trained-model number must be read
against.  Neither of them looks at anything a trained model would not have.

    python baselines.py --data-dir DIR --split test [--limit N]
                        [--json-out FILE]

(a) ``helper_blind``  -- the geometric baseline of SPEC §3b.  It reads only the
    walls, the mover start ``p1`` and the target ``T``: it enumerates the
    ``(B', S')`` pairs for which the mover ALONE, with a static blocker parked
    on ``S'``, reaches ``T`` in two slides (a causal robot stop on ``B'`` then a
    wall slide to ``T``), and predicts the unique candidate, breaking ties on
    the lowest ``S`` cell id.  The helper's start ``p2`` is never used.  Only
    defined for tiers with ``pre_max == 0`` (the mover cannot move before the
    helper has parked); on other tiers it reports ``applicable: false``.

(b) ``train_lookup`` -- a table keyed on ``(robots, target)`` (i.e. on the three
    marks only, ignoring the board entirely) built from the ``train`` split and
    mapping to the most common ``cot`` seen with that key (ties broken on the
    lexicographically smallest cot).  Applied to the requested split it gives
    the memorisation floor: the coverage (share of rows whose key was seen in
    train) and the exact-6 CoT accuracy on covered rows and overall.

Prints a JSON summary on stdout; ``--json-out`` also writes it atomically.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_bfs as J  # noqa: E402

_CAP_KEYS = ("helper_max", "pre_max", "post_min", "post_max", "dmin", "dmax")


def resolve_caps(man):
    """Tier preset overridden by the non-null explicit args (SPEC §7)."""
    args = man.get("args") if isinstance(man.get("args"), dict) else {}
    tier = args.get("tier")
    preset = J.TIERS.get(tier)
    declared = man.get("caps") if isinstance(man.get("caps"), dict) else {}
    caps = {}
    for k in _CAP_KEYS:
        v = args.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            caps[k] = v
        elif preset is not None:
            caps[k] = preset[k]
        elif isinstance(declared.get(k), int):
            caps[k] = declared[k]
    return caps, tier


def _mark_key(rec):
    return (tuple(map(tuple, rec["robots"])), tuple(rec["target"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test",
                    help="split the baselines are evaluated on (default test)")
    ap.add_argument("--train-split", default="train",
                    help="split the lookup table is built from (default train)")
    ap.add_argument("--limit", type=int, default=0,
                    help="evaluate only the first N rows of --split "
                         "(0 = all); the lookup table still uses every "
                         "--train-split row")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    d = args.data_dir
    man = {}
    mp_ = os.path.join(d, "manifest.json")
    if os.path.exists(mp_):
        with open(mp_) as fh:
            man = json.load(fh)
    caps, tier = resolve_caps(man)
    n = int((man.get("args") or {}).get("n", man.get("n", 16)))

    # ---- pass 1: the evaluated rows, and the train lookup table
    rows = []
    table = defaultdict(Counter)
    n_train = 0
    n_split_total = 0
    with open(os.path.join(d, "instances.jsonl")) as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            sp = rec.get("split")
            if sp == args.train_split and isinstance(rec.get("cot"), list):
                table[_mark_key(rec)][tuple(rec["cot"])] += 1
                n_train += 1
            if sp == args.split:
                n_split_total += 1
                if not args.limit or len(rows) < args.limit:
                    rows.append(rec)

    lookup = {k: min(c.most_common(), key=lambda kv: (-kv[1], kv[0]))[0]
              for k, c in table.items()}

    # ---- boards for the evaluated rows only
    want = {r["env_id"] for r in rows}
    grids = {}
    with open(os.path.join(d, "boards.jsonl")) as fh:
        for line in fh:
            if not line.strip():
                continue
            b = json.loads(line)
            if b["env_id"] in want:
                grids[b["env_id"]] = b["grid_data"]

    # ---- (a) helper-blind geometric baseline
    blind_ok = bool(caps) and caps.get("pre_max") == 0
    hb = {"applicable": blind_ok}
    if not blind_ok:
        hb["reason"] = ("SPEC §3b: only defined for tiers with pre_max == 0; "
                        "tier %r has pre_max %r" % (tier, caps.get("pre_max")))
    else:
        by_env = defaultdict(list)
        for r in rows:
            by_env[r["env_id"]].append(r)
        n_cand = Counter()
        hit_S = hit_B = hit_SB = 0
        true_in_set = 0
        evaluated = 0
        for e, recs in sorted(by_env.items()):
            gd = grids.get(e)
            if gd is None:
                continue
            board = J.make_board(gd, n)
            for r in recs:
                p1 = tuple(r["robots"][0])
                T = tuple(r["target"])
                pairs = J.blind_candidate_pairs(board, p1, T, n=n)
                n_cand[len(pairs)] += 1
                evaluated += 1
                true_b = J.cid(tuple(r["bottleneck"]), n)
                true_s = J.cid(tuple(r["support"]), n)
                if (true_b, true_s) in pairs:
                    true_in_set += 1
                if not pairs:
                    continue
                # tie-break: lowest support cell id
                pb, ps = min(pairs, key=lambda bs: (bs[1], bs[0]))
                if ps == true_s:
                    hit_S += 1
                if pb == true_b:
                    hit_B += 1
                if (pb, ps) == (true_b, true_s):
                    hit_SB += 1
        den = float(evaluated) if evaluated else 1.0
        hb.update({
            "n_evaluated": evaluated,
            "acc_S": round(hit_S / den, 6),
            "acc_B": round(hit_B / den, 6),
            "acc_exact_SB": round(hit_SB / den, 6),
            "frac_exactly_one_candidate": round(n_cand[1] / den, 6),
            "n_no_candidate": n_cand[0],
            "true_pair_in_candidate_set": round(true_in_set / den, 6),
            "candidate_count_histogram": {str(k): n_cand[k]
                                          for k in sorted(n_cand)},
        })

    # ---- (b) train-lookup baseline
    covered = exact_cov = exact_all = 0
    for r in rows:
        pred = lookup.get(_mark_key(r))
        if pred is None:
            continue
        covered += 1
        if isinstance(r.get("cot"), list) and tuple(r["cot"]) == pred:
            exact_cov += 1
            exact_all += 1
    den = float(len(rows)) if rows else 1.0
    tl = {
        "n_evaluated": len(rows),
        "n_train_rows": n_train,
        "n_distinct_keys": len(lookup),
        "coverage": round(covered / den, 6),
        "n_covered": covered,
        "exact6_on_covered": round(exact_cov / covered, 6) if covered else 0.0,
        "exact6_overall": round(exact_all / den, 6),
    }

    out = {
        "data_dir": os.path.abspath(d),
        "tier": tier,
        "caps": caps,
        "split": args.split,
        "train_split": args.train_split,
        "n_rows_in_split": n_split_total,
        "n_rows_evaluated": len(rows),
        "limit": args.limit or None,
        "helper_blind": hb,
        "train_lookup": tl,
        "definitions": {
            "helper_blind": "SPEC §3b: predict (S, B) as the unique (B',S') "
                            "pair for which the mover alone, with a static "
                            "blocker on S', reaches T in two slides (causal "
                            "robot stop on B', then a wall slide to T); ties "
                            "broken on the lowest S cell id; p2 never read.",
            "train_lookup": "most common cot per (robots, target) key over the "
                            "train split (ties: lexicographically smallest "
                            "cot); coverage = share of evaluated rows whose "
                            "key occurs in train; exact6 = all six cot tokens "
                            "equal.",
        },
        "wall_clock_s": round(time.time() - t0, 2),
    }
    txt = json.dumps(out, indent=2, sort_keys=False)
    print(txt)
    if args.json_out:
        tmp = args.json_out + ".tmp"
        with open(tmp, "w") as fh:
            fh.write(txt + "\n")
        os.replace(tmp, args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
