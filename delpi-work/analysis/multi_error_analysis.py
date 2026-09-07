"""Error analysis of the delpi-work CoT models (multi tier, plus the simple
tier's helper-dependent rows).

Loads a trained checkpoint (`torch.save({"model", "args", ...})`), rebuilds
`train/cot_rr.Model` with the checkpoint's args, runs FREE-RUN prediction on a
strided sample of the test split, and tabulates the errors:

  1. exact6 / acc_S / acc_B by d_star, helper_slides, mover_pre, mover_post,
     alt_subgoals_dplus1 (0 vs >0), S on border, dep_dir;
  2. for the S token: rank of the true cell in the softmax, top-5 hit rate, and
     what the predicted S looks like (wall node? adjacent to S_true / B_true?
     same row/column as S_true? support of another <= d*+1 subgoal?);
  3. for B: geometric consistency with the predicted S, teacher-forced acc;
  4. physics of the predicted plan (`train/data.plan_check`) by d_star;
  5. the same for simple_seq_s0 on the test rows with blind_candidates > 1.

Writes analysis/multi_errors.json and analysis/multi_errors.md.  CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "pyref"))
import data as ddata          # noqa: E402
import cot_rr                 # noqa: E402
import joint_bfs as jb        # noqa: E402

N = 16
DIR_NAMES = ("up", "down", "left", "right")
DIR_STEPS = ((0, -1), (0, +1), (-1, 0), (+1, 0))


# ------------------------------------------------------------------ loading


def load_test_split(data_dir: str, split: str = "test") -> ddata.Split:
    """Read only `split` from boards.jsonl / instances.jsonl (fast path)."""
    brecs, irecs = [], []
    with open(os.path.join(data_dir, "boards.jsonl")) as fh:
        for line in fh:
            if '"split":"%s"' % split in line.replace(" ", ""):
                brecs.append(json.loads(line))
    with open(os.path.join(data_dir, "instances.jsonl")) as fh:
        for line in fh:
            if '"split":"%s"' % split in line.replace(" ", ""):
                irecs.append(json.loads(line))
    n = int(brecs[0].get("n") or N)
    local = {int(b["env_id"]): i for i, b in enumerate(brecs)}
    wall = np.stack([ddata.wall_ids_from_grid_data(b["grid_data"], n)
                     for b in brecs]).astype(np.int64)
    m = len(irecs)
    bo = np.zeros(m, np.int64)
    marks = np.zeros((m, 3), np.int64)
    cot = np.zeros((m, 6), np.int64)
    dst = np.zeros(m, np.int64)
    alt = np.full(m, -1, np.int64)
    blind = np.full(m, -1, np.int64)
    has_alt = has_blind = False
    for i, r in enumerate(irecs):
        bo[i] = local[int(r["env_id"])]
        (mx, my), (hx, hy) = r["robots"][0], r["robots"][1]
        tx, ty = r["target"]
        marks[i] = (my * n + mx, hy * n + hx, ty * n + tx)
        cot[i] = r["cot"]
        dst[i] = int(r["d_star"])
        if "alt_subgoals_dplus1" in r:
            has_alt = True
            if r["alt_subgoals_dplus1"] is not None:
                alt[i] = int(r["alt_subgoals_dplus1"])
        if "blind_candidates" in r:
            has_blind = True
            if r["blind_candidates"] is not None:
                blind[i] = int(r["blind_candidates"])
    return ddata.Split(name=split, wall=wall, board_of=bo, marks=marks, cot=cot,
                       d_star=dst, boards=brecs, instances=irecs,
                       alt_subgoals=alt if has_alt else None,
                       blind_candidates=blind if has_blind else None)


def load_model(ckpt_path: str, ncell: int):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = cot_rr.Model(a["d"], a["heads"], a["innerT"], ncell)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


# --------------------------------------------------------------- prediction


@torch.no_grad()
def run_predict(model, sp: ddata.Split, rows: np.ndarray, bs: int = 64,
                teacher_forced: bool = False, want_logits=(3, 5)):
    """Free-run (or teacher-forced) ids [n, 6] + the logits of the wanted steps."""
    preds, logs = [], {t: [] for t in want_logits}
    wall_t = torch.as_tensor(sp.wall)
    marks_t = torch.as_tensor(sp.marks)
    cot_t = torch.as_tensor(sp.cot)
    bo_t = torch.as_tensor(sp.board_of)
    for i in range(0, len(rows), bs):
        chunk = torch.as_tensor(rows[i:i + bs])
        mz = model.grid(wall_t[bo_t[chunk]], marks_t[chunk])
        tgt = cot_t[chunk]
        prev = torch.zeros(len(chunk), 0, dtype=torch.long)
        out = []
        for t in range(model.ncot):
            lg = model.step_seq(mz, prev)
            p = lg.argmax(-1)
            out.append(p)
            if t in logs:
                logs[t].append(lg.numpy().copy())
            nxt = tgt[:, t] if teacher_forced else p
            prev = torch.cat([prev, nxt[:, None]], 1)
        preds.append(torch.stack(out, 1).numpy())
    pred = np.concatenate(preds, 0)
    logits = {t: np.concatenate(v, 0) for t, v in logs.items()}
    return pred, logits


# ------------------------------------------------------------------- tables


def rate_table(hit: np.ndarray, groups) -> list:
    """groups = list of (label, boolean mask). Returns rows of counts + rates."""
    out = []
    for label, mask in groups:
        n = int(mask.sum())
        row = {"group": label, "n": n}
        if n:
            row["exact6"] = round(float(hit[mask].all(1).mean()), 4)
            row["acc_S"] = round(float(hit[mask][:, 3].mean()), 4)
            row["acc_B"] = round(float(hit[mask][:, 5].mean()), 4)
        out.append(row)
    return out


def value_groups(vals: np.ndarray, order=None):
    uv = sorted(set(int(v) for v in vals)) if order is None else order
    return [(str(v), vals == v) for v in uv]


def md_table(rows, cols, headers=None):
    headers = headers or cols
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(
            ("" if r.get(c) is None else str(r.get(c)).replace("|", "\\|"))
            for c in cols) + " |")
    return "\n".join(lines)


# -------------------------------------------------------------- geometry


def wall_stop_cells(phys: ddata.FastPhysics) -> set:
    """Cells where a walls-only slide of some other cell can come to rest."""
    out = set()
    for d in range(4):
        for c in range(phys.ncell):
            s = phys.stop[d][c]
            if s != c:
                out.add(s)
    return out


def adjacent(a: int, b: int, n: int = N) -> bool:
    ax, ay, bx, by = a % n, a // n, b % n, b // n
    return abs(ax - bx) + abs(ay - by) == 1


def on_border(c: int, n: int = N) -> bool:
    x, y = c % n, c // n
    return x in (0, n - 1) or y in (0, n - 1)


def geom_dir(phys, B: int, S: int):
    for d in range(4):
        if phys.beyond(B, d) == S:
            return d
    return None


# ------------------------------------------------------------------- main


def analyse(model, sp, rows, tag, want_alt=True, verbose=True, cache_dir=None):
    """Everything that does not depend on the tier."""
    t0 = time.time()
    cpath = (os.path.join(cache_dir, tag.replace("/", "_") + ".npz")
             if cache_dir else None)
    pred = ptf = None
    if cpath and os.path.exists(cpath):
        z = np.load(cpath)
        if z["rows"].shape == rows.shape and bool((z["rows"] == rows).all()):
            pred, ptf = z["pred"], z["ptf"]
            logits = {3: z["logits3"], 5: z["logits5"]}
            print(f"[{tag}] reusing cached predictions {cpath}", flush=True)
    if pred is None:
        pred, logits = run_predict(model, sp, rows)
        ptf, _ = run_predict(model, sp, rows, teacher_forced=True, want_logits=())
        if cpath:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(cpath, rows=rows, pred=pred, ptf=ptf,
                                logits3=logits[3], logits5=logits[5])
    if verbose:
        print(f"[{tag}] inference {time.time() - t0:.1f}s for {len(rows)} rows",
              flush=True)
    tgt = sp.cot[rows]
    hit = (pred == tgt)
    hit_tf = (ptf == tgt)
    inst = [sp.instances[int(r)] for r in rows]
    d_star = sp.d_star[rows]
    hsl = np.array([int(r["helper_slides"]) for r in inst])
    pre = np.array([int(r["mover_pre"]) for r in inst])
    post = np.array([int(r["mover_post"]) for r in inst])
    ddir = np.array([int(r["dep_dir"]) for r in inst])
    alt = (sp.alt_subgoals[rows] if sp.alt_subgoals is not None
           else np.full(len(rows), -1))
    blind = (sp.blind_candidates[rows] if sp.blind_candidates is not None
             else np.full(len(rows), -1))
    S_true, B_true = tgt[:, 3], tgt[:, 5]
    S_pred, B_pred = pred[:, 3], pred[:, 5]
    border = np.array([on_border(int(c)) for c in S_true])

    res = {"tag": tag, "n_rows": int(len(rows)),
           "overall": {"exact6": round(float(hit.all(1).mean()), 4),
                       "acc_tok": [round(float(x), 4) for x in hit.mean(0)],
                       "acc_S": round(float(hit[:, 3].mean()), 4),
                       "acc_B": round(float(hit[:, 5].mean()), 4),
                       "acc_tok_tf": [round(float(x), 4) for x in hit_tf.mean(0)],
                       "exact6_tf": round(float(hit_tf.all(1).mean()), 4)}}

    # (1) breakdowns
    bd = {}
    bd["d_star"] = rate_table(hit, value_groups(d_star))
    bd["helper_slides"] = rate_table(hit, value_groups(hsl))
    bd["mover_pre"] = rate_table(hit, value_groups(pre))
    bd["mover_post"] = rate_table(hit, value_groups(post))
    bd["alt_subgoals_dplus1"] = rate_table(hit, [("0", alt == 0), (">0", alt > 0)])
    bd["alt_subgoals_dplus1_value"] = rate_table(hit, value_groups(alt))
    bd["S_on_border"] = rate_table(hit, [("border", border), ("interior", ~border)])
    bd["dep_dir"] = rate_table(hit, [(f"{d} {DIR_NAMES[d]}", ddir == d)
                                     for d in range(4)])
    bd["helper_slides_x_mover_pre"] = rate_table(
        hit, [(f"h={h},pre={q}", (hsl == h) & (pre == q))
              for h in sorted(set(int(v) for v in hsl))
              for q in sorted(set(int(v) for v in pre))])
    bd["d_star_x_alt"] = rate_table(
        hit, [(f"d*={v},alt={'0' if z == 0 else '>0'}",
               (d_star == v) & ((alt == 0) if z == 0 else (alt > 0)))
              for v in sorted(set(int(x) for x in d_star)) for z in (0, 1)])
    bd["d_star_x_helper_slides"] = rate_table(
        hit, [(f"d*={v},h={h}", (d_star == v) & (hsl == h))
              for v in sorted(set(int(x) for x in d_star))
              for h in sorted(set(int(x) for x in hsl))])
    bd["d_star_x_mover_post"] = rate_table(
        hit, [(f"d*={v},post={q}", (d_star == v) & (post == q))
              for v in sorted(set(int(x) for x in d_star))
              for q in sorted(set(int(x) for x in post))])
    bd["legs_total_mover"] = rate_table(
        hit, [(f"pre+post={v}", (pre + post) == v)
              for v in sorted(set(int(x) for x in (pre + post)))])
    if (blind >= 0).any():
        bd["blind_candidates"] = rate_table(hit, [("1", blind == 1), (">1", blind > 1)])
    res["breakdowns"] = bd

    # d*-stratified effect sizes: exact6(A) - exact6(B), pooled over the d*
    # strata where both groups are non-empty, weighted by stratum size.
    ex = hit.all(1)

    def strat(nameA, A, nameB, B):
        num = den = 0.0
        used = 0
        for v in sorted(set(int(x) for x in d_star)):
            sA, sB = A & (d_star == v), B & (d_star == v)
            if sA.any() and sB.any():
                w = float(sA.sum() + sB.sum())
                num += w * (float(ex[sA].mean()) - float(ex[sB].mean()))
                den += w
                used += 1
        return {"contrast": f"{nameA} - {nameB}",
                "marginal_diff": (round(float(ex[A].mean() - ex[B].mean()), 4)
                                  if A.any() and B.any() else None),
                "d_star_stratified_diff": round(num / den, 4) if den else None,
                "strata_used": used, "n_rows_used": int(den)}

    res["stratified_effects_by_d_star"] = [
        strat("mover_post=1", post == 1, "mover_post=2", post == 2),
        strat("helper_slides=1", hsl == 1, "helper_slides=3", hsl == 3),
        strat("helper_slides=1", hsl == 1, "helper_slides>=2", hsl >= 2),
        strat("mover_pre<=1", pre <= 1, "mover_pre=2", pre == 2),
        strat("alt=0", alt == 0, "alt>0", alt > 0),
        strat("S on border", border, "S interior", ~border),
        strat("dep_dir horizontal", (ddir == 2) | (ddir == 3),
              "dep_dir vertical", (ddir == 0) | (ddir == 1)),
    ]

    # (2) the S token
    lgS = logits[3]
    true_l = lgS[np.arange(len(rows)), S_true]
    rank = (lgS > true_l[:, None]).sum(1) + 1
    top5 = rank <= 5
    rank_hist = {"rank1": int((rank == 1).sum()),
                 "rank2_5": int(((rank >= 2) & (rank <= 5)).sum()),
                 "rank6_20": int(((rank >= 6) & (rank <= 20)).sum()),
                 "rank_gt20": int((rank > 20).sum())}
    pS = torch.softmax(torch.as_tensor(lgS), -1).numpy()
    res["S_token"] = {
        "rank_hist": rank_hist,
        "rank_hist_frac": {k: round(v / len(rows), 4) for k, v in rank_hist.items()},
        "top5_hit": round(float(top5.mean()), 4),
        "median_rank": int(np.median(rank)),
        "mean_prob_true_S": round(float(pS[np.arange(len(rows)), S_true].mean()), 4),
        "mean_prob_argmax": round(float(pS.max(1).mean()), 4),
    }
    res["S_token"]["mean_rank_by_d_star"] = [
        {"d_star": int(v), "n": int((d_star == v).sum()),
         "median_rank": int(np.median(rank[d_star == v])),
         "top5_hit": round(float((rank[d_star == v] <= 5).mean()), 4)}
        for v in sorted(set(int(x) for x in d_star))]
    res["S_token"]["mean_rank_by_alt"] = [
        {"alt": lbl, "n": int(m.sum()),
         "median_rank": int(np.median(rank[m])),
         "top5_hit": round(float((rank[m] <= 5).mean()), 4)}
        for lbl, m in (("0", alt == 0), (">0", alt > 0)) if m.any()]
    err = ~hit[:, 3]
    res["S_token"]["rank_hist_errors"] = {
        "n": int(err.sum()),
        "rank2_5": int(((rank[err] >= 2) & (rank[err] <= 5)).sum()),
        "rank6_20": int(((rank[err] >= 6) & (rank[err] <= 20)).sum()),
        "rank_gt20": int((rank[err] > 20).sum()),
        "top5_hit": round(float((rank[err] <= 5).mean()), 4) if err.any() else None,
    }
    # geometry of the predicted S
    feats = {k: np.zeros(len(rows), bool) for k in
             ("wallnode", "adj_Strue", "adj_Btrue", "same_rowcol_Strue",
              "alt_support", "eq_p2", "eq_p1", "eq_T", "border_pred",
              "adj_Bpred")}
    alt_support_known = np.zeros(len(rows), bool)
    hd_pred = np.zeros(len(rows), np.int64)
    hd_true = np.zeros(len(rows), np.int64)
    tphys = time.time()
    JT_cache = {}
    for j in range(len(rows)):
        r = int(rows[j])
        b = int(sp.board_of[r])
        ph = sp.phys(b)
        sp_ = int(S_pred[j])
        feats["wallnode"][j] = sp_ in wall_stop_cells(ph)
        feats["adj_Strue"][j] = adjacent(sp_, int(S_true[j]))
        feats["adj_Btrue"][j] = adjacent(sp_, int(B_true[j]))
        feats["adj_Bpred"][j] = adjacent(sp_, int(B_pred[j]))
        st = int(S_true[j])
        feats["same_rowcol_Strue"][j] = (sp_ % N == st % N) or (sp_ // N == st // N)
        p1, p2, T = (int(v) for v in sp.marks[r])
        feats["eq_p1"][j] = sp_ == p1
        feats["eq_p2"][j] = sp_ == p2
        feats["eq_T"][j] = sp_ == T
        feats["border_pred"][j] = on_border(sp_)
        # can the HELPER actually get to the predicted / true support cell?
        dh = ph.reach(p2, p1)
        hd_pred[j] = dh[sp_]
        hd_true[j] = dh[st]
    res["_wall_sec"] = round(time.time() - tphys, 1)
    res["helper_reach"] = {
        "median_dist_helper_to_true_S": int(np.median(hd_true)),
        "true_S_unreachable": int((hd_true < 0).sum()),
        "pred_S_unreachable": int((hd_pred < 0).sum()),
        "pred_S_unreachable_when_wrong": int((hd_pred[~hit[:, 3]] < 0).sum()),
        "dist_hist_true_S": {str(k): int(v) for k, v in
                             sorted(Counter(hd_true.tolist()).items())},
        "dist_hist_pred_S_when_wrong": {
            str(k): int(v) for k, v in
            sorted(Counter(hd_pred[~hit[:, 3]].tolist()).items())},
        "by_helper_dist_to_true_S": rate_table(
            hit, [(f"{v}", hd_true == v)
                  for v in sorted(set(int(x) for x in hd_true))]),
    }

    if want_alt:
        t1 = time.time()
        for j in range(len(rows)):
            r = int(rows[j])
            b = int(sp.board_of[r])
            rec = sp.instances[r]
            key = b
            ent = JT_cache.get(key)
            if ent is None:
                R = jb.make_board(sp.boards[b]["grid_data"])
                ent = (R, jb.joint_table(R), {})
                JT_cache.clear()
                JT_cache[key] = ent
            R, JT, dgc = ent
            tid = jb.cid(tuple(rec["target"]))
            dg = dgc.get(tid)
            if dg is None:
                dg = jb.d_goal_table(JT, tid)
                dgc[tid] = dg
            pairs = jb.alt_subgoal_pairs(R, tuple(rec["robots"][0]),
                                         tuple(rec["robots"][1]),
                                         tuple(rec["target"]), int(rec["d_star"]),
                                         table=JT, dgoal=dg)
            supports = set(s for (_b, s) in pairs)
            feats["alt_support"][j] = int(S_pred[j]) in supports
            alt_support_known[j] = True
        print(f"[{tag}] alt_subgoal_pairs {time.time() - t1:.1f}s", flush=True)

    def frac(mask, sub):
        m = mask & sub if sub is not None else mask
        return round(float(m.sum()) / max(1, int(mask.sum())), 4)

    def featrow(name, arr):
        return {"property of predicted S": name,
                "all n=%d" % len(rows): round(float(arr.mean()), 4),
                "S wrong n=%d" % int(err.sum()):
                    (round(float(arr[err].mean()), 4) if err.any() else None),
                "S right n=%d" % int((~err).sum()):
                    (round(float(arr[~err].mean()), 4) if (~err).any() else None)}

    res["S_pred_geometry"] = [featrow(k, feats[k]) for k in
                              ("wallnode", "border_pred", "adj_Strue", "adj_Btrue",
                               "same_rowcol_Strue", "alt_support", "adj_Bpred",
                               "eq_p1", "eq_p2", "eq_T")]
    res["S_pred_geometry_counts"] = {k: int(v[err].sum()) for k, v in feats.items()}
    man = np.array([abs(int(a) % N - int(b) % N) + abs(int(a) // N - int(b) // N)
                    for a, b in zip(S_pred, S_true)])
    res["S_pred_distance_to_true"] = {
        "n_S_wrong": int(err.sum()),
        "hist_manhattan": {k: int(v) for k, v in
                           sorted(Counter(man[err].tolist()).items())},
        "median_manhattan_when_wrong": (int(np.median(man[err])) if err.any() else None)}
    dpred = np.empty(len(rows), np.int64)
    for j in range(len(rows)):
        dd = geom_dir(sp.phys(int(sp.board_of[int(rows[j])])),
                      int(B_pred[j]), int(S_pred[j]))
        dpred[j] = -1 if dd is None else dd
    res["dep_dir_pred_vs_true"] = {
        "same_dir": round(float((dpred == ddir).mean()), 4),
        "same_dir_when_S_wrong": (round(float((dpred[err] == ddir[err]).mean()), 4)
                                  if err.any() else None)}
    res["S_err_n"] = int(err.sum())

    # (3) B given predicted S
    geom_ok = np.zeros(len(rows), bool)
    for j in range(len(rows)):
        ph = sp.phys(int(sp.board_of[int(rows[j])]))
        geom_ok[j] = geom_dir(ph, int(B_pred[j]), int(S_pred[j])) is not None
    sok = hit[:, 3]
    res["B_token"] = {
        "acc_B_freerun": round(float(hit[:, 5].mean()), 4),
        "acc_B_tf": round(float(hit_tf[:, 5].mean()), 4),
        "acc_B_given_S_right": (round(float(hit[sok, 5].mean()), 4)
                                if sok.any() else None),
        "n_S_right": int(sok.sum()),
        "acc_B_given_S_wrong": (round(float(hit[~sok, 5].mean()), 4)
                                if (~sok).any() else None),
        "n_S_wrong": int((~sok).sum()),
        "geom_consistent_all": round(float(geom_ok.mean()), 4),
        "geom_consistent_S_right": (round(float(geom_ok[sok].mean()), 4)
                                    if sok.any() else None),
        "geom_consistent_S_wrong": (round(float(geom_ok[~sok].mean()), 4)
                                    if (~sok).any() else None),
    }
    res["B_token"]["geom_by_d_star"] = [
        {"d_star": int(v), "n": int((d_star == v).sum()),
         "geom_consistent": round(float(geom_ok[d_star == v].mean()), 4)}
        for v in sorted(set(int(x) for x in d_star))]

    # (4) physics of the predicted plan
    valid = np.zeros(len(rows), bool)
    opt = np.zeros(len(rows), bool)
    tph = time.time()
    for j in range(len(rows)):
        r = int(rows[j])
        p1, p2, T = (int(v) for v in sp.marks[r])
        out = ddata.plan_check(sp.phys(int(sp.board_of[r])), p1, p2, T,
                               int(S_pred[j]), int(B_pred[j]), int(sp.d_star[r]))
        valid[j] = bool(out["valid"])
        opt[j] = bool(out["optimal"])
    print(f"[{tag}] plan_check {time.time() - tph:.1f}s", flush=True)
    longer = valid & ~opt
    invalid = ~valid
    res["physics"] = {
        "overall": {"n": len(rows), "optimal": round(float(opt.mean()), 4),
                    "valid": round(float(valid.mean()), 4),
                    "valid_but_longer": round(float(longer.mean()), 4),
                    "invalid": round(float(invalid.mean()), 4)},
        "by_d_star": [
            {"d_star": int(v), "n": int((d_star == v).sum()),
             "optimal": round(float(opt[d_star == v].mean()), 4),
             "valid_but_longer": round(float(longer[d_star == v].mean()), 4),
             "invalid": round(float(invalid[d_star == v].mean()), 4),
             "n_valid_but_longer": int(longer[d_star == v].sum())}
            for v in sorted(set(int(x) for x in d_star))],
        "exact6_vs_optimal": {
            "exact6": int(hit.all(1).sum()),
            "optimal": int(opt.sum()),
            "optimal_not_exact6": int((opt & ~hit.all(1)).sum()),
            "exact6_not_optimal": int((hit.all(1) & ~opt).sum())},
    }
    res["_hit_all"] = hit.tolist()
    arrays = dict(hit=hit, pred=pred, tgt=tgt, d_star=d_star, hsl=hsl, pre=pre,
                  post=post, ddir=ddir, alt=alt, blind=blind, border=border,
                  rank=rank, valid=valid, opt=opt, geom_ok=geom_ok, feats=feats,
                  hit_tf=hit_tf, rows=rows)
    return res, arrays


# ---------------------------------------------------------------- markdown

DIAGNOSIS = """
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
"""


def _row(out, field, value):
    for r in out["sample_vs_full"]:
        if r["field"] == field and r["value"] == value:
            return r
    raise KeyError((field, value))


def _fmt_pct(v):
    return "" if v is None else f"{v:.4f}"


def write_md(out: dict, path: str) -> None:
    m = out["multi"]
    bd = m["breakdowns"]
    h = out["simple_blind_gt1"]
    e = out["simple_stride_reference"]
    L = []
    A = L.append
    A("# Error analysis of the multi-tier CoT model (`multi_seq_s0`)")
    A("")
    A(f"Generated {out['generated']} on the Karolina login node (CPU, torch "
      f"{out['torch']}), by `analysis/multi_error_analysis.py`:")
    A("")
    A("```")
    A("ml purge; ml Python/3.11.5-GCCcore-13.2.0")
    A("source /scratch/project/open-37-42/petrhyner/venv/bin/activate")
    A("cd /scratch/project/open-37-42/petrhyner/MCTS_evolution/delpi-work")
    A("OMP_NUM_THREADS=8 python analysis/multi_error_analysis.py "
      "--nrows 2000 --simple-nrows 2000")
    A("```")
    A("")
    ck = out["multi_ckpt"]
    A(f"Checkpoint `{ck['path']}` (step {ck['step']}, best_val exact6 "
      f"{ck['best_val']}, {ck['params']} params, "
      f"d={ck['model_args']['d']} heads={ck['model_args']['heads']} "
      f"innerT={ck['model_args']['innerT']} mode={ck['model_args']['mode']}), "
      f"rebuilt with `train/cot_rr.Model` from the checkpoint's own `args`; "
      f"no retraining. Rows: a stride-"
      f"{out['multi_rows']['stride']} sample of the `data/multi` **test** split "
      f"({out['multi_rows']['n']} of 8000 instances, "
      f"{out['multi_rows']['boards_covered']} of 1000 held-out boards), "
      f"free-run decoding.")
    A("")
    A(f"Overall on these rows: exact6 **{m['overall']['exact6']}**, "
      f"acc_S {m['overall']['acc_S']}, acc_B {m['overall']['acc_B']}, "
      f"per-token free-run {m['overall']['acc_tok']}, "
      f"teacher-forced per-token {m['overall']['acc_tok_tf']}. "
      f"(FINDINGS 6 reports 0.2985 / 0.3255 / 0.3359 on all 8000 test rows; "
      f"the gap is this 2000-row subsample, which happens to over-represent the "
      f"hardest class: mover_post = 2 is {_row(out, 'mover_post', 2)['sample_frac']} "
      f"of the sample against {_row(out, 'mover_post', 2)['full_frac']} of the "
      f"split. Post-stratifying the sample's own rates back onto the full "
      f"split's composition gives exact6 "
      f"{out['sample_vs_full_reweighted_exact6']['mover_post']} by mover_post, "
      f"{out['sample_vs_full_reweighted_exact6']['d_star']} by d*.)")
    A("")

    A("## 0. Composition of the sampled rows vs the full test split")
    A("")
    A(md_table(out["sample_vs_full"], ["field", "value", "sample_n",
                                       "sample_frac", "full_n", "full_frac"]))
    A("")

    A("## 1. exact6 / acc_S / acc_B by instance property (multi tier)")
    A("")
    for key, title in (("d_star", "d\*"),
                       ("helper_slides", "helper_slides"),
                       ("mover_pre", "mover_pre"),
                       ("mover_post", "mover_post"),
                       ("alt_subgoals_dplus1", "alt_subgoals_dplus1 (0 vs >0)"),
                       ("alt_subgoals_dplus1_value", "alt_subgoals_dplus1 (value)"),
                       ("S_on_border", "true S on the border row/column"),
                       ("dep_dir", "dep_dir"),
                       ("legs_total_mover", "mover_pre + mover_post"),
                       ("helper_slides_x_mover_pre",
                        "helper_slides x mover_pre (cross)"),
                       ("d_star_x_alt", "d\* x alt_subgoals (cross)"),
                       ("d_star_x_helper_slides",
                        "d\* x helper_slides (cross, controls for length)"),
                       ("d_star_x_mover_post",
                        "d\* x mover_post (cross, controls for length)")):
        if key not in bd:
            continue
        A(f"**{title}**")
        A("")
        A(md_table([r for r in bd[key] if r["n"]],
                   ["group", "n", "exact6", "acc_S", "acc_B"]))
        A("")
    A("**d\\*-stratified effect sizes** (difference in `exact6` between the two "
      "groups, pooled over the d\\* strata where both are non-empty and "
      "weighted by stratum size; the marginal difference is shown next to it "
      "so the confounding with plan length is visible)")
    A("")
    A(md_table(m["stratified_effects_by_d_star"],
               ["contrast", "marginal_diff", "d_star_stratified_diff",
                "strata_used", "n_rows_used"]))
    A("")
    A("**helper slide-distance from the helper start to the TRUE S** "
      "(slide-BFS with the mover parked on its start cell; -1 = the helper "
      "cannot reach it without the mover moving first)")
    A("")
    A(md_table([r for r in m["helper_reach"]["by_helper_dist_to_true_S"]
                if r["n"] >= 5],
               ["group", "n", "exact6", "acc_S", "acc_B"],
               ["helper dist to S", "n", "exact6", "acc_S", "acc_B"]))
    A("")

    A("## 2. The S token")
    A("")
    st = m["S_token"]
    A(f"Rank of the TRUE support cell in the S-step softmax "
      f"(n = {m['n_rows']}); top-5 hit rate **{st['top5_hit']}**, "
      f"median rank {st['median_rank']}, mean p(true S) "
      f"{st['mean_prob_true_S']}, mean p(argmax) {st['mean_prob_argmax']}.")
    A("")
    A(md_table([{"rank": k, "rows": st["rank_hist"][k],
                 "frac": st["rank_hist_frac"][k],
                 "of the %d S-errors" % st["rank_hist_errors"]["n"]:
                     st["rank_hist_errors"].get(k, "-")}
                for k in ("rank1", "rank2_5", "rank6_20", "rank_gt20")],
               ["rank", "rows", "frac",
                "of the %d S-errors" % st["rank_hist_errors"]["n"]]))
    A("")
    A(md_table(st["mean_rank_by_d_star"],
               ["d_star", "n", "median_rank", "top5_hit"]))
    A("")
    A(md_table(st["mean_rank_by_alt"], ["alt", "n", "median_rank", "top5_hit"]))
    A("")
    A("**What the PREDICTED S looks like** (fractions; `wallnode` = a "
      "walls-only slide of some other cell stops there; `alt_support` = it is "
      "the support cell of some dependent pair on a joint path of cost "
      "<= d*+1, via `pyref/joint_bfs.alt_subgoal_pairs`)")
    A("")
    cols = list(m["S_pred_geometry"][0].keys())
    cols = ["property of predicted S"] + [c for c in cols
                                          if c != "property of predicted S"]
    A(md_table(m["S_pred_geometry"], cols))
    A("")
    hr = m["helper_reach"]
    A(f"Helper reachability of the predicted S: unreachable (mover parked) on "
      f"{hr['pred_S_unreachable']}/{m['n_rows']} rows overall and on "
      f"{hr['pred_S_unreachable_when_wrong']}/{m['S_err_n']} of the S-error "
      f"rows; for comparison the TRUE S is unreachable that way on "
      f"{hr['true_S_unreachable']}/{m['n_rows']} rows (those need the mover to "
      f"move first).")
    A("")
    sd = m["S_pred_distance_to_true"]
    A(f"Manhattan distance from the predicted to the true S on the "
      f"{sd['n_S_wrong']} S-error rows: median "
      f"{sd['median_manhattan_when_wrong']}; histogram "
      f"{json.dumps(sd['hist_manhattan'])}.")
    A("")
    A(f"Predicted dependent direction (the d with `beyond(B_pred, d) == "
      f"S_pred`) equals the true `dep_dir` on "
      f"{m['dep_dir_pred_vs_true']['same_dir']} of all rows and "
      f"{m['dep_dir_pred_vs_true']['same_dir_when_S_wrong']} of the S-error "
      f"rows.")
    A("")

    A("## 3. The B token given the predicted S")
    A("")
    bt = m["B_token"]
    A(md_table([
        {"quantity": "free-run acc_B", "value": bt["acc_B_freerun"],
         "n": m["n_rows"]},
        {"quantity": "teacher-forced acc_B (true S in the prefix)",
         "value": bt["acc_B_tf"], "n": m["n_rows"]},
        {"quantity": "acc_B | predicted S correct",
         "value": bt["acc_B_given_S_right"], "n": bt["n_S_right"]},
        {"quantity": "acc_B | predicted S wrong",
         "value": bt["acc_B_given_S_wrong"], "n": bt["n_S_wrong"]},
        {"quantity": "geometry consistent (B_pred == S_pred - step, i.e. "
                     "adjacent)", "value": bt["geom_consistent_all"],
         "n": m["n_rows"]},
        {"quantity": "geometry consistent | S correct",
         "value": bt["geom_consistent_S_right"], "n": bt["n_S_right"]},
        {"quantity": "geometry consistent | S wrong",
         "value": bt["geom_consistent_S_wrong"], "n": bt["n_S_wrong"]},
    ], ["quantity", "n", "value"]))
    A("")
    A(md_table(bt["geom_by_d_star"], ["d_star", "n", "geom_consistent"]))
    A("")

    A("## 4. Physics of the predicted plan (`train/data.plan_check`)")
    A("")
    ph = m["physics"]
    A(md_table([dict(ph["overall"], group="all")] +
               [dict(r, group="d*=%d" % r["d_star"]) for r in ph["by_d_star"]],
               ["group", "n", "optimal", "valid_but_longer", "invalid",
                "n_valid_but_longer"]))
    A("")
    A(f"`exact6` and `optimal` coincide row for row on this sample: "
      f"{ph['exact6_vs_optimal']['exact6']} exact-6, "
      f"{ph['exact6_vs_optimal']['optimal']} optimal, "
      f"{ph['exact6_vs_optimal']['optimal_not_exact6']} optimal without being "
      f"exact-6, {ph['exact6_vs_optimal']['exact6_not_optimal']} exact-6 "
      f"without being optimal. The only extra credit the physics metric gives "
      f"is the "
      f"{int(round(ph['overall']['valid_but_longer'] * m['n_rows']))} "
      f"valid-but-longer plans "
      f"({ph['overall']['valid_but_longer']} of all rows).")
    A("")

    A("## 5. `simple_seq_s0` on the helper-dependent simple-tier rows")
    A("")
    A(f"Test-split `blind_candidates` histogram: "
      f"{json.dumps(out['simple_blind_hist'])} -- so **106** of the 8000 test "
      f"rows need the helper mark to disambiguate the subgoal. Reference "
      f"column: the same model on a stride-4 2000-row sample of the same test "
      f"split.")
    A("")
    A(md_table([
        {"rows": "blind_candidates > 1", "n": h["n_rows"],
         "exact6": h["overall"]["exact6"], "acc_S": h["overall"]["acc_S"],
         "acc_B": h["overall"]["acc_B"], "optimal": h["physics"]["overall"]["optimal"],
         "acc_B_tf": h["B_token"]["acc_B_tf"], "top5_S": h["S_token"]["top5_hit"]},
        {"rows": "stride sample (all)", "n": e["n_rows"],
         "exact6": e["overall"]["exact6"], "acc_S": e["overall"]["acc_S"],
         "acc_B": e["overall"]["acc_B"], "optimal": e["physics"]["overall"]["optimal"],
         "acc_B_tf": e["B_token"]["acc_B_tf"], "top5_S": e["S_token"]["top5_hit"]},
    ], ["rows", "n", "exact6", "acc_S", "acc_B", "optimal", "acc_B_tf",
        "top5_S"]))
    A("")
    cs = out["simple_blind_gt1_candidates"]
    A("**Does it pick the wrong geometric candidate?** "
      "(`data.blind_geometric_candidates`, the (S, B) pairs a helper-blind "
      "solver would consider; all 106 rows have exactly 2)")
    A("")
    A(md_table([
        {"outcome": "predicted pair == the true pair", "rows": cs["pred_is_true"]},
        {"outcome": "predicted pair = the OTHER geometric candidate",
         "rows": cs["pred_other_candidate"]},
        {"outcome": "predicted pair is not a geometric candidate at all",
         "rows": cs["pred_not_a_candidate"]},
        {"outcome": "-- of those, predicted S == the helper's own start cell",
         "rows": int(round(h["S_pred_geometry_counts"]["eq_p2"]))},
        {"outcome": "the true pair is the lowest-S candidate "
                    "(what the blind baseline picks)", "rows": cs["true_is_lowest_S"]},
        {"outcome": "the model picks the lowest-S candidate",
         "rows": cs["pred_is_lowest_S"]},
    ], ["outcome", "rows"]))
    A("")
    A("Breakdowns on the 106 rows (d*, helper_slides, mover_pre, mover_post "
      "are constant on the simple tier: 3 / 1 / 0 / 1):")
    A("")
    for key, title in (("alt_subgoals_dplus1", "alt_subgoals_dplus1"),
                       ("S_on_border", "true S on the border"),
                       ("dep_dir", "dep_dir")):
        A(f"**{title}**")
        A("")
        A(md_table([r for r in h["breakdowns"][key] if r["n"]],
                   ["group", "n", "exact6", "acc_S", "acc_B"]))
        A("")
    A(f"S-token softmax on the 106 rows: top-5 hit {h['S_token']['top5_hit']}, "
      f"rank histogram {json.dumps(h['S_token']['rank_hist'])}. B given the "
      f"predicted S: acc_B {h['B_token']['acc_B_freerun']} free-run, "
      f"{h['B_token']['acc_B_tf']} teacher-forced, "
      f"{h['B_token']['acc_B_given_S_right']} when S is right; geometry "
      f"consistent on {h['B_token']['geom_consistent_all']} of rows "
      f"({h['B_token']['geom_consistent_S_wrong']} when S is wrong). Physics: "
      f"optimal {h['physics']['overall']['optimal']}, valid-but-longer "
      f"{h['physics']['overall']['valid_but_longer']}, invalid "
      f"{h['physics']['overall']['invalid']}.")
    A(DIAGNOSIS)
    A("")
    A("## Files")
    A("")
    A("| path | what |")
    A("|---|---|")
    A("| `analysis/multi_error_analysis.py` | the script that produced both "
      "files (CPU, no training) |")
    A("| `analysis/multi_errors.json` | every number in this report, "
      "machine-readable |")
    A("| `analysis/multi_errors.md` | this report |")
    A("| `analysis/multi_errors_arrays.npz` | per-row arrays of the multi run "
      "(hit, pred, tgt, d_star, ranks, physics masks) |")
    A("| `analysis/.pred_cache/*.npz` | cached free-run / teacher-forced "
      "predictions + S,B logits, so a rerun skips the 3-minute CPU inference |")
    A("")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote " + path, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi-data", default=os.path.join(ROOT, "data", "multi"))
    ap.add_argument("--simple-data", default=os.path.join(ROOT, "data", "simple"))
    ap.add_argument("--multi-ckpt",
                    default=os.path.join(ROOT, "data", "ckpt", "multi_seq_s0", "best.pt"))
    ap.add_argument("--simple-ckpt",
                    default=os.path.join(ROOT, "data", "ckpt", "simple_seq_s0", "best.pt"))
    ap.add_argument("--nrows", type=int, default=2000)
    ap.add_argument("--simple-nrows", type=int, default=1000)
    ap.add_argument("--no-alt", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "multi_errors"))
    a = ap.parse_args(argv)

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "torch": torch.__version__, "device": "cpu"}

    t0 = time.time()
    sp = load_test_split(a.multi_data)
    print(f"multi test split {len(sp)} rows / {sp.nboards} boards "
          f"({time.time() - t0:.1f}s)", flush=True)
    model, ck = load_model(a.multi_ckpt, sp.wall.shape[1])
    out["multi_ckpt"] = {"path": a.multi_ckpt, "step": int(ck["step"]),
                         "best_val": ck["best_val"], "val": ck["val"],
                         "model_args": {k: ck["args"][k] for k in
                                        ("d", "heads", "innerT", "mode", "steps",
                                         "bs", "lr", "seed")},
                         "params": sum(p.numel() for p in model.parameters())}
    rows = cot_rr.stride_sel(len(sp), a.nrows)
    out["multi_rows"] = {"n": int(len(rows)), "stride": int(rows[1] - rows[0]),
                         "first": int(rows[0]), "last": int(rows[-1]),
                         "boards_covered": int(len(set(sp.board_of[rows].tolist())))}
    cache = os.path.join(HERE, ".pred_cache")
    res_m, arr_m = analyse(model, sp, rows, "multi_seq_s0", want_alt=not a.no_alt,
                           cache_dir=cache)
    out["multi"] = res_m

    # composition of the sampled rows vs the whole test split
    def _field(sp_, idx, name):
        if name == "alt>0":
            return (sp_.alt_subgoals[idx] > 0).astype(np.int64)
        if name == "S_on_border":
            return np.array([int(on_border(int(c))) for c in sp_.cot[idx, 3]])
        return np.array([int(sp_.instances[int(i)][name]) for i in idx])

    allrows = np.arange(len(sp))
    comp = []
    for name in ("d_star", "helper_slides", "mover_pre", "mover_post",
                 "dep_dir", "alt>0", "S_on_border"):
        sv = _field(sp, rows, name)
        fv = _field(sp, allrows, name)
        for v in sorted(set(int(x) for x in fv)):
            comp.append({"field": name, "value": int(v),
                         "sample_n": int((sv == v).sum()),
                         "sample_frac": round(float((sv == v).mean()), 4),
                         "full_n": int((fv == v).sum()),
                         "full_frac": round(float((fv == v).mean()), 4)})
    out["sample_vs_full"] = comp
    # post-stratified estimate of the full-split exact6 from the sample rates
    rw = {}
    hit_m = res_m["_hit_all"]
    for name in ("d_star", "mover_post", "helper_slides"):
        sv = _field(sp, rows, name)
        fv = _field(sp, allrows, name)
        tot = 0.0
        for v in sorted(set(int(x) for x in fv)):
            msk = sv == v
            if msk.any():
                tot += float((fv == v).mean()) * float(np.asarray(hit_m)[msk].all(1).mean())
        rw[name] = round(tot, 4)
    out["sample_vs_full_reweighted_exact6"] = rw

    # ---- simple tier, the helper-dependent rows
    sps = load_test_split(a.simple_data)
    smodel, sck = load_model(a.simple_ckpt, sps.wall.shape[1])
    out["simple_ckpt"] = {"path": a.simple_ckpt, "step": int(sck["step"]),
                          "best_val": sck["best_val"]}
    bl = sps.blind_candidates
    hard = np.nonzero(bl > 1)[0]
    out["simple_blind_hist"] = {str(k): int(v) for k, v in
                                sorted(Counter(bl.tolist()).items())}
    res_h, arr_h = analyse(smodel, sps, hard, "simple_seq_s0/blind_gt1",
                           want_alt=not a.no_alt, cache_dir=cache)
    out["simple_blind_gt1"] = res_h
    easy = cot_rr.stride_sel(len(sps), a.simple_nrows)
    res_e, arr_e = analyse(smodel, sps, easy, "simple_seq_s0/stride",
                           want_alt=False, cache_dir=cache)
    out["simple_stride_reference"] = res_e

    # does the simple model pick a WRONG geometric candidate on the hard rows?
    cand_stats = {"n": int(len(hard)), "pred_in_candidates": 0,
                  "pred_is_true": 0, "pred_other_candidate": 0,
                  "pred_not_a_candidate": 0, "ncand_hist": {},
                  "true_is_lowest_S": 0, "pred_is_lowest_S": 0}
    for j, r in enumerate(hard):
        r = int(r)
        ph = sps.phys(int(sps.board_of[r]))
        p1, p2, T = (int(v) for v in sps.marks[r])
        cands = ddata.blind_geometric_candidates(ph, p1, T)   # [(S, B)]
        Sp, Bp = int(arr_h["pred"][j, 3]), int(arr_h["pred"][j, 5])
        St, Bt = int(sps.cot[r, 3]), int(sps.cot[r, 5])
        k = str(len(cands))
        cand_stats["ncand_hist"][k] = cand_stats["ncand_hist"].get(k, 0) + 1
        if (St, Bt) == cands[0]:
            cand_stats["true_is_lowest_S"] += 1
        if (Sp, Bp) in cands:
            cand_stats["pred_in_candidates"] += 1
            if (Sp, Bp) == (St, Bt):
                cand_stats["pred_is_true"] += 1
            else:
                cand_stats["pred_other_candidate"] += 1
            if (Sp, Bp) == cands[0]:
                cand_stats["pred_is_lowest_S"] += 1
        else:
            cand_stats["pred_not_a_candidate"] += 1
    out["simple_blind_gt1_candidates"] = cand_stats

    write_md(out, a.out + ".md")
    for k in ("multi", "simple_blind_gt1", "simple_stride_reference"):
        out[k].pop("_hit_all", None)
    with open(a.out + ".json", "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    print("wrote " + a.out + ".json", flush=True)
    np.savez_compressed(a.out + "_arrays.npz",
                        **{f"multi_{k}": v for k, v in arr_m.items()
                           if isinstance(v, np.ndarray)})
    return out


if __name__ == "__main__":
    main()
