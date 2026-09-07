"""delpi_simple chain-of-thought trainer (port of delpi-lab chain_maze / cot_maze).

The board is 16x16 = 256 grid tokens: wall_emb(wall config 0..15) + mark_emb(none /
mover / helper / target) + the shared position table.  Six role tokens carry the
chain of thought

    [ id(p1), id(T), id(p2), id(S), id(p1), id(B) ]      (SPEC §3)

i.e. three segments (from, to): [M p1 -> T], [H p2 -> S], [M p1 -> B].  Dynamic
tokens evolve together with the grid through `innerT` weight-tied iterations of
two blocks, tok = b2(b1(tok, tok), tok), and decode a cell id by dot product
against the position table / sqrt(d) -- exactly the delpi-lab recipe.

  --mode seq  (default, true CoT): at step t the dynamic tokens are the t
              already-emitted ids (role_k + pos(id_k)) plus role_t; the last
              token decodes id_t.  Teacher forcing in training, free-run at eval.
  --mode par: the six role tokens evolve once together and each decodes its id.

Loss = mean cross-entropy over the six ids.  Metrics: per-token accuracy, acc_S
(token 4), acc_B (token 6), exact-6 under free-run, plus a physics check that
replays the predicted (S, B) plan with the reference slide physics.  Every
reported rate is defined in `METRIC_DEFS` (SPEC §9), printed at startup and
stored in the results JSON; the final test evaluation adds the two SPEC §9
baselines and, when the data carries the SPEC §3b clarity fields, a breakdown
by `alt_subgoals_dplus1` and `blind_candidates`, a `by_group` breakdown by the
generator's structural fields (d_star, helper_slides, mover_pre, mover_post) and
free-run top-5 / mean-rank statistics for S and B.

Optional knobs (all default to the previous behaviour):

  --curriculum dstar   staged sampling by d* (delpi-lab `tcurr` style): batches
                       are drawn only from train rows with d_star <= the stage
                       cap, caps CURRICULUM_DSTAR_CAPS over the step fractions
                       CURRICULUM_FRACS; degenerates to no curriculum when every
                       row is under the first cap (e.g. the simple tier, d*=3).
  --amp                bf16 autocast (forward/loss and eval) with fp32 master
                       weights plus TF32 matmuls -- CUDA only, a no-op on CPU.
  --pretrained PATH    initialise the MODEL WEIGHTS ONLY from a checkpoint
                       (step 0, fresh optimizer, no best_state seeding); unlike
                       --ckpt, which resumes a run.
  --innerT-eval N      evaluate with N inner iterations instead of --innerT.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as ddata  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DELPI_ROOT = os.path.dirname(HERE)

# SPEC §9 -- the exact meaning of every reported rate.  Printed once at startup
# and copied into every results JSON under "metric_defs".
METRIC_DEFS = {
    "valid": ("SPEC §9: the predicted (S, B) plan is realizable by a joint search "
              "over both robots' moves within d* - leg3 + 2 moves before the "
              "CAUSALLY dependent arrival of the mover on B (the walls-only slide "
              "from the mover's cell must go further than B), followed by the "
              "mover's slide leg from B to T with the helper parked on S -- i.e. "
              "playable at most two moves above optimal, NOT unbounded "
              "playability."),
    "optimal": "SPEC §9: the same replay realizable with total length exactly d*.",
    "exact6": "all six free-run predicted CoT ids [p1,T,p2,S,p1,B] equal the labels.",
    "acc_S": "free-run CoT token 4 (the support S) equals the label.",
    "acc_B": "free-run CoT token 6 (the bottleneck B) equals the label.",
    "acc_tok": "per-position free-run token accuracy over the six CoT ids.",
    "baselines.train_lookup": ("(p1, p2, T) -> most common cot of the train split; "
                               "coverage = keyed rows found, exact6/acc_S/acc_B/exact "
                               "count a miss as wrong."),
    "baselines.blind_geometric": ("SPEC §3b helper-blind two-slide solver, ties broken "
                                  "by lowest S'; coverage = rows with >=1 candidate, "
                                  "unique = rows with exactly one."),
    "top5_S": ("free-run: the true support S is among the 5 highest-scoring cells of "
               "the S step's logits (the model's own earlier predictions are fed back)."),
    "top5_B": "free-run: the true bottleneck B is among the top 5 cells of the B step.",
    "rank_S_mean": ("free-run: mean 1-based rank of the true S among all cells at the S "
                    "step (1 = argmax; `rank_S_median`, `rank_B_mean`, `rank_B_median` "
                    "are the same statistic for the median / for B)."),
    "by_group": ("final test evaluation only: exact6 / acc_S / acc_B and, on the "
                 "physics-replayed subset, valid / optimal, split by every value of the "
                 "generator fields d_star, helper_slides, mover_pre, mover_post; a field "
                 "absent from the records is skipped."),
    "innerT_eval": ("number of weight-tied inner iterations used at EVAL time when it "
                    "differs from the trained --innerT (--innerT-eval)."),
}

# Curriculum (delpi-lab `tcurr`, reference/delpi-lab/maze_probe.py:177-192): four
# stages of growing difficulty over fixed fractions of the step budget.  Here the
# difficulty axis is d* and the iteration count is NOT staged (delpi-lab couples
# the two; FINDINGS 6 asks for the d*-ordered curriculum only).
CURRICULUM_DSTAR_CAPS = (4, 5, 6, 8)
CURRICULUM_FRACS = (0.15, 0.20, 0.25, 0.40)


# ------------------------------------------------------------------- model


class Block(nn.Module):
    """Pre-LN attention + MLP residual (delpi-lab chain_maze.Block, verbatim)."""

    def __init__(self, d, heads):
        super().__init__()
        self.at = nn.MultiheadAttention(d, heads, batch_first=True)
        self.l1 = nn.LayerNorm(d)
        self.l2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, q, kv):
        h, _ = self.at(self.l1(q), self.l1(kv), self.l1(kv))
        q = q + h
        return q + self.mlp(self.l2(q))


class Model(nn.Module):
    def __init__(self, d, heads, innerT, ncell, ncot=6, nwall=16):
        super().__init__()
        self.d, self.innerT, self.ncell, self.ncot = d, innerT, ncell, ncot
        self.pos = nn.Embedding(ncell, d)
        self.wemb = nn.Embedding(nwall, d)
        self.mark = nn.Embedding(4, d)     # none / mover / helper / target
        self.role = nn.Embedding(ncot, d)  # the six CoT roles
        self.b1 = Block(d, heads)
        self.b2 = Block(d, heads)

    def grid(self, wall, marks):
        """wall [B, ncell] int64, marks [B, 3] = (p1, p2, T) -> grid tokens."""
        B = wall.shape[0]
        mm = torch.zeros(B, self.ncell, dtype=torch.long, device=wall.device)
        mm.scatter_(1, marks[:, 0:1], 1)
        mm.scatter_(1, marks[:, 1:2], 2)
        mm.scatter_(1, marks[:, 2:3], 3)
        return self.wemb(wall) + self.mark(mm) + self.pos.weight[None]

    def evolve(self, mz, dyn):
        tok = torch.cat([mz, dyn], 1)
        nd = dyn.shape[1]
        for _ in range(self.innerT):
            tok = self.b2(self.b1(tok, tok), tok)
        return tok[:, -nd:]

    def decode(self, z):
        return torch.einsum("...d,nd->...n", z, self.pos.weight) / self.d ** 0.5

    def step_seq(self, mz, prev_ids):
        """One CoT step. prev_ids [B, t] (t = 0..ncot-1) -> logits [B, ncell]."""
        B, t = mz.shape[0], prev_ids.shape[1]
        cur = self.role.weight[None, t:t + 1].expand(B, -1, -1)
        if t:
            dyn = torch.cat([self.pos(prev_ids) + self.role.weight[None, :t], cur], 1)
        else:
            dyn = cur
        return self.decode(self.evolve(mz, dyn)[:, -1])

    def forward_par(self, mz):
        """All six roles evolve once together -> logits [B, ncot, ncell]."""
        B = mz.shape[0]
        z = self.evolve(mz, self.role.weight[None].expand(B, -1, -1))
        return self.decode(z)


# ---------------------------------------------------------------- utilities


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", DELPI_ROOT, "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=20,
                              check=True).stdout.strip()
    except Exception:
        return ""


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def amp_enabled(args, dev) -> bool:
    """True iff bf16 autocast is actually active (CUDA only; CPU is a no-op)."""
    return bool(getattr(args, "amp", False) and torch.device(dev).type == "cuda")


def amp_ctx(args, dev):
    """bf16 autocast when --amp is on and the device is CUDA, else nothing.

    Parameters stay fp32 (autocast casts the ops, not the weights), so the
    optimizer keeps fp32 master weights; bf16 needs no GradScaler.
    """
    if amp_enabled(args, dev):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


@contextlib.contextmanager
def eval_innerT(model, args):
    """Temporarily run the model with --innerT-eval inner iterations."""
    want = int(getattr(args, "innerT_eval", 0) or model.innerT)
    old = model.innerT
    model.innerT = want
    try:
        yield want
    finally:
        model.innerT = old


class DstarCurriculum:
    """Staged sampling pools by d* (delpi-lab `tcurr` style, SPEC-free knob).

    Stage `i` draws batch rows uniformly from the train rows with
    `d_star <= caps[i]`; stage boundaries are the cumulative sums of
    `int(frac * steps)`.  A cap at or above the data's maximum d* means "all
    rows", so on the simple tier (every row d* = 3) all four pools are the full
    train split and the curriculum is a no-op.  A pool that would be EMPTY (cap
    below the data's minimum d*) falls back to the first later non-empty pool.
    """

    def __init__(self, d_star, steps: int, dev, caps=CURRICULUM_DSTAR_CAPS,
                 fracs=CURRICULUM_FRACS):
        d = np.asarray(d_star)
        self.caps = [int(c) for c in caps]
        self.fracs = [float(f) for f in fracs]
        self.bounds = np.cumsum([int(f * steps) for f in self.fracs])
        allrows = np.arange(len(d))
        raw = [np.nonzero(d <= c)[0] for c in self.caps]
        self.raw_sizes = [int(len(r)) for r in raw]
        pools = []
        for i, r in enumerate(raw):
            if len(r) == 0:
                r = next((q for q in raw[i + 1:] if len(q)), allrows)
            pools.append(r)
        self.sizes = [int(len(p)) for p in pools]
        self.pools = [torch.as_tensor(p, device=dev) for p in pools]
        self.excluded = int((d > self.caps[-1]).sum())
        self.d_min = int(d.min()) if len(d) else -1
        self.d_max = int(d.max()) if len(d) else -1

    def stage(self, step: int) -> int:
        return int(min(np.searchsorted(self.bounds, step, side="right"),
                       len(self.caps) - 1))

    def batch(self, bs: int, step: int, dev):
        pool = self.pools[self.stage(step)]
        return pool[torch.randint(0, len(pool), (bs,), device=dev)]

    def info(self) -> dict:
        return {"kind": "dstar", "caps": self.caps, "fracs": self.fracs,
                "bounds": [int(b) for b in self.bounds],
                "pool_rows": self.sizes, "rows_at_cap": self.raw_sizes,
                "train_d_star_min": self.d_min, "train_d_star_max": self.d_max,
                "rows_above_last_cap": self.excluded}


def atomic_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def atomic_torch_save(obj, path: str) -> None:
    """torch.save via `<path>.tmp` + os.replace (a kill mid-save keeps the old file)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class SplitTensors:
    """Device-resident tensors for one split plus the raw split for physics."""

    def __init__(self, sp: ddata.Split, dev):
        self.sp = sp
        self.wall = torch.as_tensor(sp.wall, device=dev)
        self.board_of = torch.as_tensor(sp.board_of, device=dev)
        self.marks = torch.as_tensor(sp.marks, device=dev)
        self.cot = torch.as_tensor(sp.cot, device=dev)
        self.d_star = np.asarray(sp.d_star)
        self.marks_np = np.asarray(sp.marks)
        self.board_of_np = np.asarray(sp.board_of)

    def __len__(self):
        return len(self.sp)

    def grid_inputs(self, idx):
        return self.wall[self.board_of[idx]], self.marks[idx]


# ------------------------------------------------------------------- eval


@torch.no_grad()
def predict(model, st: SplitTensors, args, rows: np.ndarray, teacher_forced: bool):
    """Predicted ids [n, 6] (numpy) for the given rows."""
    dev = st.wall.device
    outs = []
    for i in range(0, len(rows), args.evalbs):
        chunk = torch.as_tensor(rows[i:i + args.evalbs], device=dev)
        wall, marks = st.grid_inputs(chunk)
        tgt = st.cot[chunk]
        with amp_ctx(args, dev):
            mz = model.grid(wall, marks)
            if args.mode == "par":
                pred = model.forward_par(mz).argmax(-1)
            else:
                prev = torch.zeros(len(chunk), 0, dtype=torch.long, device=dev)
                preds = []
                for t in range(model.ncot):
                    lg = model.step_seq(mz, prev)
                    p = lg.argmax(-1)
                    preds.append(p)
                    nxt = tgt[:, t] if teacher_forced else p
                    prev = torch.cat([prev, nxt[:, None]], 1)
                pred = torch.stack(preds, 1)
        outs.append(pred.cpu().numpy())
    return np.concatenate(outs, 0) if outs else np.zeros((0, model.ncot), np.int64)


def stride_sel(nrows: int, nmax: int) -> np.ndarray:
    """Evenly spread `nmax` indices over `nrows` (all of them when nmax <= 0)."""
    if nmax and nmax < nrows:
        return np.arange(0, nrows, max(1, nrows // nmax))[:nmax]
    return np.arange(nrows)


def physics_metrics(st: SplitTensors, rows: np.ndarray, pred: np.ndarray, nmax: int):
    """Replay the predicted (S, B) plans.

    Returns (sel, valid_mask, opt_mask): `sel` indexes `rows` / `pred`, the two
    boolean masks are per selected row (so callers can break the rates down).
    """
    sel = stride_sel(len(rows), nmax)
    valid = np.zeros(len(sel), bool)
    opt = np.zeros(len(sel), bool)
    for j, k in enumerate(sel):
        r = int(rows[k])
        p1, p2, T = (int(v) for v in st.marks_np[r])
        S, B = int(pred[k, 3]), int(pred[k, 5])
        res = ddata.plan_check(st.sp.phys(int(st.board_of_np[r])), p1, p2, T, S, B,
                               int(st.d_star[r]))
        valid[j] = bool(res["valid"])
        opt[j] = bool(res["optimal"])
    return sel, valid, opt


# SPEC §3b clarity fields -> (results key, Split attribute, groups) where each
# group is (name, lo, hi) with hi None meaning "no upper bound".
BREAKDOWN_FIELDS = (
    ("alt_subgoals_dplus1", "alt_subgoals", (("eq0", 0, 0), ("gt0", 1, None))),
    ("blind_candidates", "blind_candidates", (("eq1", 1, 1), ("gt1", 2, None))),
)


def clarity_breakdown(st: SplitTensors, rows: np.ndarray, hit: np.ndarray,
                      sel: Optional[np.ndarray], vmask, omask) -> dict:
    """exact6 / acc_S / valid / optimal split by the SPEC §3b clarity fields.

    A field absent from the records (or null on every row, e.g.
    `blind_candidates` on the multi tier) is skipped entirely.
    """
    out: dict = {}
    for key, attr, groups in BREAKDOWN_FIELDS:
        arr = getattr(st.sp, attr, None)
        if arr is None:
            continue
        vals = np.asarray(arr)[rows]
        if not bool((vals >= 0).any()):
            continue
        d = {}
        for gname, lo, hi in groups:
            mask = (vals >= lo) if hi is None else ((vals >= lo) & (vals <= hi))
            g = {"n": int(mask.sum())}
            if mask.any():
                g["exact6"] = round(float(hit[mask].all(1).mean()), 4)
                g["acc_S"] = round(float(hit[mask][:, 3].mean()), 4)
            if sel is not None and len(sel):
                sm = mask[sel]
                g["phys_n"] = int(sm.sum())
                if sm.any():
                    g["valid"] = round(float(vmask[sm].mean()), 4)
                    g["optimal"] = round(float(omask[sm].mean()), 4)
            d[gname] = g
        out[key] = d
    return out


# Structural generator fields the final test evaluation breaks the metrics down
# by (SPEC §6).  `d_star` is always present; the other three are optional
# `Split` attributes (None when the records do not carry them).
GROUP_FIELDS = ("d_star", "helper_slides", "mover_pre", "mover_post")


def group_breakdown(st: SplitTensors, rows: np.ndarray, hit: np.ndarray,
                    sel: Optional[np.ndarray], vmask, omask,
                    maxvals: int = 32) -> dict:
    """exact6 / acc_S / acc_B (and valid / optimal on the replayed subset) per
    value of every GROUP_FIELDS field present in the data.

    A field that is absent (attribute missing or None), null on every row, or
    that takes more than `maxvals` distinct values is skipped.
    """
    out: dict = {}
    for name in GROUP_FIELDS:
        arr = getattr(st.sp, name, None)
        if arr is None:
            continue
        vals = np.asarray(arr)[rows]
        present = np.unique(vals[vals >= 0])
        if len(present) == 0 or len(present) > maxvals:
            continue
        d = {}
        for v in present:
            mask = vals == v
            g = {"n": int(mask.sum()),
                 "exact6": round(float(hit[mask].all(1).mean()), 4),
                 "acc_S": round(float(hit[mask][:, 3].mean()), 4),
                 "acc_B": round(float(hit[mask][:, 5].mean()), 4)}
            if sel is not None and len(sel):
                sm = mask[sel]
                g["phys_n"] = int(sm.sum())
                if sm.any():
                    g["valid"] = round(float(vmask[sm].mean()), 4)
                    g["optimal"] = round(float(omask[sm].mean()), 4)
            d[str(int(v))] = g
        out[name] = d
    return out


# CoT positions whose logits the rank statistics look at (SPEC §3 layout).
RANK_POS = (("S", 3), ("B", 5))


@torch.no_grad()
def rank_metrics(model, st: SplitTensors, args, rows: np.ndarray, k: int = 5) -> dict:
    """Free-run top-k hit rates and rank of the true id for S and B.

    Decoding is the SAME free run as `predict` (the model's own predictions are
    fed back), so the S logits are conditioned on the predicted [p1, T, p2] and
    the B logits on the predicted prefix including S.  The rank is 1-based over
    all `ncell` cells: 1 means the true id is the argmax, so `top5_* >= acc_*`.
    """
    dev = st.wall.device
    hits = {name: 0 for name, _ in RANK_POS}
    ranks = {name: [] for name, _ in RANK_POS}
    for i in range(0, len(rows), args.evalbs):
        chunk = torch.as_tensor(rows[i:i + args.evalbs], device=dev)
        wall, marks = st.grid_inputs(chunk)
        logits = {}
        with amp_ctx(args, dev):
            mz = model.grid(wall, marks)
            if args.mode == "par":
                lg_all = model.forward_par(mz)
                for name, t in RANK_POS:
                    logits[name] = lg_all[:, t]
            else:
                prev = torch.zeros(len(chunk), 0, dtype=torch.long, device=dev)
                for t in range(model.ncot):
                    lg = model.step_seq(mz, prev)
                    for name, tt in RANK_POS:
                        if tt == t:
                            logits[name] = lg
                    prev = torch.cat([prev, lg.argmax(-1)[:, None]], 1)
        tgt = st.cot[chunk]
        for name, t in RANK_POS:
            lg = logits[name].float()
            true = tgt[:, t:t + 1]
            rank = (lg > lg.gather(1, true)).sum(1) + 1
            hits[name] += int((rank <= k).sum().item())
            ranks[name].append(rank.cpu().numpy())
    n = max(1, len(rows))
    out = {}
    for name, _ in RANK_POS:
        r = (np.concatenate(ranks[name]) if ranks[name]
             else np.zeros(0, np.int64)).astype(np.float64)
        out[f"top{k}_{name}"] = round(hits[name] / n, 4)
        out[f"rank_{name}_mean"] = round(float(r.mean()), 4) if len(r) else None
        out[f"rank_{name}_median"] = round(float(np.median(r)), 4) if len(r) else None
    return out


def eval_rows(st: SplitTensors, args, nmax: int) -> np.ndarray:
    """The rows `evaluate` would score (seeded subsample when nmax < len)."""
    rows = np.arange(len(st))
    if nmax and nmax < len(rows):
        rng = np.random.default_rng(args.seed + 1234)
        rows = np.sort(rng.choice(len(rows), size=nmax, replace=False))
    return rows


def evaluate(model, st: SplitTensors, args, nmax: int, physn: int,
             with_tf: bool = False, breakdown: bool = False) -> dict:
    model.eval()
    rows = eval_rows(st, args, nmax)
    trained_T = model.innerT
    with eval_innerT(model, args) as used_T:
        pred = predict(model, st, args, rows, teacher_forced=False)
        ptf = (predict(model, st, args, rows, teacher_forced=True)
               if (with_tf and args.mode == "seq") else None)
        ranks = rank_metrics(model, st, args, rows) if breakdown else None
    tgt = st.sp.cot[rows]
    hit = (pred == tgt)
    m = {
        "n": int(len(rows)),
        "acc_tok": [round(float(x), 4) for x in hit.mean(0)],
        "acc_S": round(float(hit[:, 3].mean()), 4),
        "acc_B": round(float(hit[:, 5].mean()), 4),
        "exact6": round(float(hit.all(1).mean()), 4),
    }
    if used_T != trained_T:
        m["innerT_eval"] = int(used_T)
    if ptf is not None:
        htf = (ptf == tgt)
        m["acc_tok_tf"] = [round(float(x), 4) for x in htf.mean(0)]
        m["exact6_tf"] = round(float(htf.all(1).mean()), 4)
    sel = vmask = omask = None
    if physn != 0:
        sel, vmask, omask = physics_metrics(st, rows, pred, physn if physn > 0 else 0)
        nsel = max(1, len(sel))
        m.update(phys_n=int(len(sel)),
                 valid=round(float(vmask.sum()) / nsel, 4),
                 optimal=round(float(omask.sum()) / nsel, 4))
    if breakdown:
        if ranks:
            m.update(ranks)
        bd = clarity_breakdown(st, rows, hit, sel, vmask, omask)
        if bd:
            m["by_clarity"] = bd
        bg = group_breakdown(st, rows, hit, sel, vmask, omask)
        if bg:
            m["by_group"] = bg
    model.train()
    return m


# ------------------------------------------------------------------- train


def batch_loss(model, st: SplitTensors, idx, args):
    """Teacher-forced CoT loss.  Under --amp the forward and the cross entropy
    run in bf16 autocast (CUDA only); the backward pass happens outside this
    context, on fp32 parameters."""
    wall, marks = st.grid_inputs(idx)
    tgt = st.cot[idx]
    with amp_ctx(args, wall.device):
        mz = model.grid(wall, marks)
        if args.mode == "par":
            lg = model.forward_par(mz)
            return F.cross_entropy(lg.reshape(-1, model.ncell), tgt.reshape(-1))
        loss = torch.zeros((), device=mz.device)
        prev = torch.zeros(len(idx), 0, dtype=torch.long, device=mz.device)
        for t in range(model.ncot):
            lg = model.step_seq(mz, prev)
            loss = loss + F.cross_entropy(lg, tgt[:, t])
            prev = torch.cat([prev, tgt[:, t:t + 1]], 1)   # teacher forcing
        return loss / model.ncot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="checkpoint dir (default <data-dir>/../ckpt/<tag>)")
    ap.add_argument("--results-dir", default=os.path.join(DELPI_ROOT, "results"))
    ap.add_argument("--mode", choices=["seq", "par"], default="seq")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--innerT", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--gradclip", type=float, default=1.0)
    ap.add_argument("--evalevery", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-train", type=int, default=0, help="subsample the train split")
    ap.add_argument("--ckpt", default=None, help="checkpoint to load (resume / eval)")
    ap.add_argument("--pretrained", default=None,
                    help="initialise the MODEL WEIGHTS ONLY from this checkpoint "
                         "(step 0, fresh optimizer, no best_state seeding); "
                         "--ckpt is the resume flag and overrides it")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--curriculum", choices=["none", "dstar"], default="none",
                    help=f"dstar: staged sampling by d_star, caps "
                         f"{list(CURRICULUM_DSTAR_CAPS)} over step fractions "
                         f"{list(CURRICULUM_FRACS)} (delpi-lab tcurr style)")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 autocast + TF32 matmuls on CUDA (no-op on CPU)")
    ap.add_argument("--innerT-eval", type=int, default=0, dest="innerT_eval",
                    help="inner iterations at eval time (0 = same as --innerT)")
    # secondary knobs
    ap.add_argument("--evalbs", type=int, default=256)
    ap.add_argument("--evaln", type=int, default=2000, help="val rows per interim eval (0 = all)")
    ap.add_argument("--testn", type=int, default=0, help="test rows in the final eval (0 = all)")
    ap.add_argument("--physn", type=int, default=500, help="plans replayed per interim eval (-1 all, 0 off)")
    ap.add_argument("--physn-final", type=int, default=4000, dest="physn_final")
    ap.add_argument("--basen", type=int, default=2000,
                    help="test rows for the SPEC 9 baselines (0 = all, -1 = skip)")
    ap.add_argument("--physics-impl", choices=["fast", "ref"], default="fast")
    ap.add_argument("--no-selftest", action="store_true")
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args(argv)

    if not a.tag:
        a.tag = f"cot_{a.mode}_s{a.seed}"
    dev = pick_device(a.device)
    if not a.innerT_eval:
        a.innerT_eval = a.innerT           # default: evaluate as trained
    a.amp_active = amp_enabled(a, dev)     # False on CPU: --amp is a no-op there
    if a.amp_active:
        enable_tf32()
    if a.amp:
        print(f"amp requested (bf16 autocast + TF32): active {a.amp_active} "
              f"on device {dev}", flush=True)
    if a.innerT_eval != a.innerT:
        print(f"innerT train {a.innerT} eval {a.innerT_eval}", flush=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    print("metric_defs " + json.dumps(METRIC_DEFS, sort_keys=True), flush=True)
    t_load = time.time()
    ds = ddata.DelpiData(a.data_dir, physics_impl=a.physics_impl, validate=not a.no_validate)
    print(f"data {json.dumps(ds.summary())} ({time.time() - t_load:.1f}s)", flush=True)

    selftest = {}
    if not a.no_selftest:
        selftest["wall_ids_boards"] = ddata.selftest_wall_ids(ds.boards_raw, 3)
        selftest["physics_slides"] = ddata.selftest_physics(ds.boards_raw, 2)
        print(f"selftest {json.dumps(selftest)}", flush=True)

    for need in ("train", "val", "test"):
        if need not in ds.splits:
            raise SystemExit(f"split {need!r} missing from {a.data_dir}")
    tr_sp = ds.splits["train"]
    if a.max_train:
        tr_sp = tr_sp.subsample(a.max_train, seed=a.seed)
    tr = SplitTensors(tr_sp, dev)
    va = SplitTensors(ds.splits["val"], dev)
    te = SplitTensors(ds.splits["test"], dev)
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}  ncell {ds.ncell}  dev {dev}",
          flush=True)

    model = Model(a.d, a.heads, a.innerT, ds.ncell).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"mode {a.mode} params {nparams}", flush=True)
    opt = torch.optim.Adam(model.parameters(), a.lr)

    if a.pretrained:
        pk = torch.load(a.pretrained, map_location=dev, weights_only=False)
        psd = pk.get("model", pk)
        pargs = pk.get("args") or {}
        keys = ("d", "heads", "innerT", "mode", "tag", "data_dir")
        summary = json.dumps({k: pargs.get(k) for k in keys}, sort_keys=True)
        try:
            model.load_state_dict(psd)
        except RuntimeError as e:
            raise SystemExit(
                f"--pretrained {a.pretrained}: weights do not fit this model "
                f"(d {a.d} heads {a.heads} ncell {ds.ncell}); source args {summary}: {e}")
        print(f"pretrained {a.pretrained} (WEIGHTS ONLY: no optimizer state, start "
              f"step 0, no best_state seeding) source step {pk.get('step')} "
              f"best_val {pk.get('best_val')} args {summary}", flush=True)
        if a.ckpt:
            print(f"WARNING: --ckpt {a.ckpt} is also given and RESUMES on top of "
                  f"--pretrained; the pretrained weights are overwritten", flush=True)

    out_dir = a.out_dir or os.path.join(DELPI_ROOT, "data", "ckpt", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best.pt")
    final_path = os.path.join(out_dir, "final.pt")

    def sel_score(m):
        """Model selection: exact-6 first, S+B accuracy breaks ties."""
        return (m["exact6"], m["acc_S"] + m["acc_B"])

    start_step = 0
    best_val, best_state = -1.0, None
    best_score = (-1.0, -1.0)
    best_state_src = None
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        # Seed best_state from the checkpoint so the final "test" evaluation
        # really runs on best-val weights even when no eval of the resumed run
        # beats the loaded best_val.
        best_state = {k: v.detach().cpu().clone() for k, v in ck["model"].items()}
        best_state_src = a.ckpt
        best_val = float(ck.get("best_val", -1.0))
        best_score = (best_val, -1.0)
        ck_step = int(ck.get("step", 0))
        if not a.eval_only:
            start_step = ck_step          # continue the step counter either way
            if ck.get("opt") is not None:
                opt.load_state_dict(ck["opt"])
            else:
                print(f"WARNING: {a.ckpt} carries no optimizer state; resuming "
                      f"WEIGHTS ONLY from step {ck_step} with a fresh Adam "
                      f"(momentum lost, lr warmup already past)", flush=True)
        ck_val = (ck.get("val") or {}).get("exact6")
        if ck_val is not None and best_val > float(ck_val) + 1e-12:
            print(f"WARNING: {a.ckpt} holds weights with val exact6 {ck_val} while its "
                  f"best_val is {best_val}; the seeded best_state is NOT the best-val "
                  f"model", flush=True)
        print(f"loaded {a.ckpt} step {ck_step} best_val {best_val} "
              f"(start_step {start_step})", flush=True)

    curr = None
    if a.curriculum == "dstar":
        curr = DstarCurriculum(tr.sp.d_star, a.steps, dev)
        print("curriculum " + json.dumps(curr.info(), sort_keys=True), flush=True)
        if curr.excluded:
            print(f"WARNING: {curr.excluded} train rows have d_star > "
                  f"{curr.caps[-1]} and are never sampled", flush=True)

    t0 = time.time()
    step_sec = 0.0
    cur_stage = -1
    logevery = max(1, a.steps // 20)
    val_hist = []
    if not a.eval_only:
        model.train()
        for step in range(start_step, a.steps):
            for gp in opt.param_groups:
                gp["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
            if curr is not None:
                si = curr.stage(step)
                if si != cur_stage:
                    cur_stage = si
                    upto = (int(curr.bounds[si]) if si < len(curr.bounds) else a.steps)
                    print(f"curriculum stage {si} at step {step}: d_star <= "
                          f"{curr.caps[si]}, pool {curr.sizes[si]} of {len(tr)} train "
                          f"rows, until step {min(upto, a.steps)}", flush=True)
            ts = time.time()
            b = (curr.batch(a.bs, step, dev) if curr is not None
                 else torch.randint(0, len(tr), (a.bs,), device=dev))
            loss = batch_loss(model, tr, b, a)
            opt.zero_grad()
            loss.backward()
            if a.gradclip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), a.gradclip)
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            step_sec += time.time() - ts
            if step % logevery == 0:
                print(f"step {step} loss {loss.item():.4f} elapsed {time.time() - t0:.1f}s",
                      flush=True)
            if a.evalevery and step > 0 and step % a.evalevery == 0:
                m = evaluate(model, va, a, a.evaln, a.physn)
                m["step"] = step
                val_hist.append(m)
                print(f"step {step} val {json.dumps(m)}", flush=True)
                if sel_score(m) >= best_score:
                    best_score = sel_score(m)
                    best_val = m["exact6"]
                    best_state = {k: v.detach().cpu().clone() for k, v in
                                  model.state_dict().items()}
                    best_state_src = None
                    atomic_torch_save({"model": best_state, "opt": opt.state_dict(),
                                       "step": step, "val": m, "best_val": best_val,
                                       "args": vars(a)}, best_path)
        train_sec = time.time() - t0
        m = evaluate(model, va, a, a.evaln, a.physn)
        m["step"] = a.steps
        val_hist.append(m)
        print(f"step {a.steps} val {json.dumps(m)}", flush=True)
        if sel_score(m) >= best_score:
            best_score = sel_score(m)
            best_val = m["exact6"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_state_src = None
            atomic_torch_save({"model": best_state, "opt": opt.state_dict(),
                               "step": a.steps, "val": m, "best_val": best_val,
                               "args": vars(a)}, best_path)
        atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(),
                           "step": a.steps, "val": m, "best_val": best_val,
                           "args": vars(a)}, final_path)
    else:
        train_sec = 0.0
        step_sec = 0.0

    nsteps_run = 0 if a.eval_only else max(0, a.steps - start_step)
    test_last = evaluate(model, te, a, a.testn, a.physn_final, with_tf=True,
                         breakdown=True)
    print(f"test(final weights) {json.dumps(test_last)}", flush=True)
    if best_state is not None and not a.eval_only:
        model.load_state_dict(best_state)
        test_best = evaluate(model, te, a, a.testn, a.physn_final, with_tf=True,
                             breakdown=True)
        src = best_state_src or best_path
        print(f"test(best-val weights, from {src}) {json.dumps(test_best)}", flush=True)
    else:
        # --eval-only never trains, so the loaded weights ARE the evaluated ones.
        test_best = test_last

    # SPEC §9 reference points on the same test rows the model was scored on.
    baselines = None
    if a.basen >= 0:
        rows_te = eval_rows(te, a, a.testn)
        brows = rows_te[stride_sel(len(rows_te), a.basen)]
        tb = time.time()
        baselines = {
            "rows": int(len(brows)),
            "train_lookup": ddata.eval_train_lookup_baseline(tr.sp, te.sp, brows),
            "blind_geometric": ddata.eval_blind_baseline(te.sp, brows),
        }
        baselines["train_lookup"]["train_n"] = len(tr.sp)
        baselines["sec"] = round(time.time() - tb, 1)
        print(f"baselines {json.dumps(baselines)}", flush=True)

    res = {
        "tag": a.tag,
        "mode": a.mode,
        "args": vars(a),
        "git_commit": git_commit(),
        "device": str(dev),
        "params": nparams,
        "data": ds.summary(),
        "selftest": selftest,
        "steps_run": nsteps_run,
        "train_sec": round(train_sec, 1),
        "step_sec": round(step_sec, 1),
        "sec_per_step": round(step_sec / nsteps_run, 4) if nsteps_run else None,
        "best_val_exact6": best_val,
        "best_state_from": best_state_src,
        "pretrained_from": a.pretrained,
        "curriculum": curr.info() if curr is not None else None,
        "amp_active": bool(a.amp_active),
        "innerT_train": a.innerT,
        "innerT_eval": a.innerT_eval,
        "val_history": val_hist,
        "metric_defs": METRIC_DEFS,
        "baselines": baselines,
        "test": test_best,
        "test_final_weights": test_last,
        "ckpt_best": best_path if os.path.exists(best_path) else None,
        "ckpt_final": final_path if os.path.exists(final_path) else None,
    }
    atomic_json(os.path.join(a.results_dir, f"{a.tag}.json"), res)
    print("RESULT " + json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    main()
