"""Per-instance visualisation of the delpi_simple CoT model (SPEC §8/§9).

Runs the trained model on individual held-out instances exactly the way the
free-run evaluation of `cot_rr.evaluate` does (own predictions fed back, no
teacher forcing) but keeps, per CoT step t = 0..5, the FULL softmax over the
256 cells, the argmax, the probability and rank of the true id and the prefix
of ids that was fed.  The model itself and the sequential decoding step are
imported from `cot_rr` (`Model`, `Model.step_seq`, `cot_rr.predict`); the
free-run argmaxes produced here are cross-checked against `cot_rr.predict`
on the same rows, and the plan replay is `data.plan_check` (its verdict is
cross-checked against the traced replay drawn in panel 7).

Output per instance (in --out):

  <tag>_row<r>.png   8 panels: 0 = the model input board (walls from the
                     wall-config ids the model receives, marks M/H/T, faint
                     cell ids); 1..6 = one per CoT step with the softmax as a
                     log-scale heat map, the predicted cell outlined orange
                     and the true cell outlined green; 7 = the plan (true
                     `moves` replayed with data.FastPhysics as solid arrows,
                     the predicted (S, B) plan replayed with data.plan_check /
                     the traced joint search as dashed arrows).
  <tag>_row<r>.txt   the instance record, the six predictions vs truth and the
                     per-step top-5 cells with probabilities.
  index.html         all PNGs with their text blocks (local file, not published)
  summary.txt        the run configuration and one line per instance.

CLI:
  python train/visualize.py --ckpt PATH --data-dir DIR --split test --n 6 \
      --seed 0 --pick mixed|correct|wrong --out DIR [--device cpu] [--ids i,j,k]
`--ids` are ROW INDICES into the chosen split (0-based, the order of
`instances.jsonl` restricted to that split) and override `--pick`.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.collections import LineCollection   # noqa: E402
from matplotlib.colors import LogNorm               # noqa: E402
from matplotlib.patches import Rectangle            # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as ddata      # noqa: E402
import cot_rr             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# SPEC §3 CoT layout [p1, T, p2, S, p1, B].
ROLE_NAMES = ("mover start", "target", "helper start", "support S",
              "mover start", "bottleneck B")
ROLE_SHORT = ("mover start", "mover->T", "helper start", "helper->S",
              "mover start", "mover->B")
MOVER_C, HELPER_C, TARGET_C = "#d62728", "#1f77b4", "#2ca02c"
PRED_C = "#ff7f0e"
HEAT_FLOOR = 1e-4          # log colour / alpha floor of the softmax heat map


# ------------------------------------------------------------------ helpers


def xy(cid: int, n: int = 16) -> Tuple[int, int]:
    return int(cid) % n, int(cid) // n


def fmt(cid: int, n: int = 16) -> str:
    x, y = xy(cid, n)
    return f"{int(cid)} ({x},{y})"


def parse_ids(s: Optional[str]) -> Optional[List[int]]:
    if not s:
        return None
    return [int(v) for v in s.replace(" ", "").split(",") if v != ""]


# --------------------------------------------------------- board rendering


def draw_board(ax, wall: np.ndarray, n: int, cell_ids: bool = False,
               lw: float = 2.2) -> None:
    """Walls (thick segments on the sides encoded by the bits N/E/S/W) + grid."""
    ax.set_xlim(-0.18, n + 0.18)
    ax.set_ylim(n + 0.18, -0.18)            # cell (x, y): y grows downwards
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    thin = [[(x, 0), (x, n)] for x in range(n + 1)]
    thin += [[(0, y), (n, y)] for y in range(n + 1)]
    ax.add_collection(LineCollection(thin, colors="#cccccc", linewidths=0.4,
                                     zorder=1))
    segs = []
    for cid in range(n * n):
        w = int(wall[cid])
        x, y = xy(cid, n)
        if w & 1:
            segs.append([(x, y), (x + 1, y)])          # N
        if w & 2:
            segs.append([(x + 1, y), (x + 1, y + 1)])  # E
        if w & 4:
            segs.append([(x, y + 1), (x + 1, y + 1)])  # S
        if w & 8:
            segs.append([(x, y), (x, y + 1)])          # W
    ax.add_collection(LineCollection(segs, colors="black", linewidths=lw,
                                     zorder=6))
    if cell_ids:
        for cid in range(n * n):
            x, y = xy(cid, n)
            ax.text(x + 0.5, y + 0.86, str(cid), ha="center", va="center",
                    fontsize=3.0, color="#9a9a9a", zorder=2)


def draw_marks(ax, p1: int, p2: int, T: int, n: int, letters: bool = True,
               alpha: float = 0.5, fs: float = 7.0) -> None:
    for cid, col, ch in ((T, TARGET_C, "T"), (p2, HELPER_C, "H"),
                         (p1, MOVER_C, "M")):
        x, y = xy(cid, n)
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=col, alpha=alpha,
                               edgecolor="none", zorder=3))
        if letters:
            ax.text(x + 0.5, y + 0.45, ch, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color="black", zorder=7)


def outline(ax, cid: int, n: int, color: str, lw: float, inset: float = 0.0,
            ls: str = "-") -> None:
    x, y = xy(cid, n)
    ax.add_patch(Rectangle((x + inset, y + inset), 1 - 2 * inset, 1 - 2 * inset,
                           fill=False, edgecolor=color, linewidth=lw,
                           linestyle=ls, zorder=8))


def arrow(ax, a: int, b: int, n: int, color: str, ls: str = "-",
          lw: float = 1.8, off: float = 0.0, label: str = "") -> None:
    ax0, ay0 = xy(a, n)
    bx0, by0 = xy(b, n)
    x0, y0 = ax0 + 0.5 + off, ay0 + 0.5 + off
    x1, y1 = bx0 + 0.5 + off, by0 + 0.5 + off
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=9,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, shrinkA=3, shrinkB=3,
                                mutation_scale=11))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, fontsize=6, color=color,
                ha="center", va="center", zorder=10,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none",
                          alpha=0.75))


# ------------------------------------------------------- model, free-run run


def load_model(ckpt_path: str, ncell: int, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cargs = dict(ck.get("args") or {})
    if not cargs:
        raise SystemExit(f"{ckpt_path}: no 'args' in the checkpoint")
    model = cot_rr.Model(int(cargs["d"]), int(cargs["heads"]),
                         int(cargs["innerT"]), ncell,
                         ncot=len(ROLE_NAMES)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cargs, ck


@torch.no_grad()
def free_run_probs(model, wall_row: np.ndarray, marks_row: np.ndarray,
                   device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Free-run one instance keeping the full softmax of every CoT step.

    Same decoding as `cot_rr.predict(..., teacher_forced=False)` for
    `--mode seq`: at step t the dynamic tokens are the t OWN predictions
    (role_k + pos(id_k)) plus role_t, and the last token's logits are decoded
    against the position table.  Returns (probs [6, ncell], pred [6]).
    """
    wall = torch.as_tensor(wall_row[None, :], dtype=torch.long, device=device)
    marks = torch.as_tensor(marks_row[None, :], dtype=torch.long, device=device)
    mz = model.grid(wall, marks)
    prev = torch.zeros(1, 0, dtype=torch.long, device=device)
    probs, preds = [], []
    for t in range(model.ncot):
        lg = model.step_seq(mz, prev)                    # [1, ncell]
        p = torch.softmax(lg.float(), dim=-1)[0]
        pid = int(lg.argmax(-1)[0])
        probs.append(p.cpu().numpy())
        preds.append(pid)
        prev = torch.cat([prev, torch.tensor([[pid]], dtype=torch.long,
                                             device=device)], 1)
    return np.stack(probs, 0), np.asarray(preds, dtype=np.int64)


# ---------------------------------------------------------- plan replay/trace


def replay_true_moves(phys: ddata.FastPhysics, p1: int, p2: int,
                      moves: Sequence[Sequence[int]]) -> List[dict]:
    """Replay the record's canonical `moves` ([slot, dir]) with FastPhysics."""
    pos = [int(p1), int(p2)]
    out = []
    for k, (slot, d) in enumerate(moves):
        slot, d = int(slot), int(d)
        src = pos[slot]
        dst = phys.slide(src, d, pos[1 - slot])
        wall_only = phys.slide(src, d, None)
        out.append({"i": k, "slot": slot, "dir": d,
                    "dir_name": ddata.DIR_NAMES[d], "from": src, "to": dst,
                    "robot_stop": bool(dst != wall_only)})
        pos[slot] = dst
    return out


def plan_trace(phys: ddata.FastPhysics, p1: int, p2: int, T: int, S: int,
               B: int, d_star: Optional[int], slack: int = 2) -> dict:
    """The moves behind `data.plan_check` (same search, with parent pointers).

    Mirrors `data.plan_check`: a joint BFS over (mover, helper) up to the first
    CAUSALLY dependent arrival of the mover on B with the helper on S, then the
    mover's wall-slide leg from B to T with the helper parked on S.  The
    verdict is cross-checked against `data.plan_check` by the caller.
    """
    out = {"valid": False, "optimal": False, "slides": None,
           "approach": [], "leg3": [], "reason": "", "dep_dir": None}
    if not (0 <= S < phys.ncell and 0 <= B < phys.ncell):
        out["reason"] = "S or B out of range"
        return out
    if S == B or S == T:
        out["reason"] = "S == B or S == T"
        return out
    dirs = [d for d in range(4) if phys.beyond(B, d) == S]
    if not dirs:
        out["reason"] = "S is not adjacent to B (no direction with beyond(B,d)==S)"
        return out
    d = dirs[0]
    out["dep_dir"] = d

    # leg 3: mover B -> T by wall slides with the helper parked on S.
    leg3_moves: List[dict] = []
    if B != T:
        dist = [-1] * phys.ncell
        par: Dict[int, Tuple[int, int]] = {}
        dist[B] = 0
        frontier = [B]
        while frontier:
            nxt = []
            for c in frontier:
                for dd in range(4):
                    t = phys.slide(c, dd, S)
                    if t == c or t != phys.slide(c, dd, None):
                        continue          # not a wall stop -> not a leg-3 edge
                    if dist[t] < 0:
                        dist[t] = dist[c] + 1
                        par[t] = (c, dd)
                        nxt.append(t)
            frontier = nxt
        if dist[T] < 0:
            out["reason"] = "no wall-slide leg from B to T with the helper on S"
            return out
        leg3 = dist[T]
        cur = T
        while cur != B:
            c, dd = par[cur]
            leg3_moves.append({"slot": 0, "dir": dd, "from": c, "to": cur})
            cur = c
        leg3_moves.reverse()
    else:
        leg3 = 0

    cap = (int(d_star) - leg3 + slack) if d_star is not None else 12
    if cap < 1:
        out["reason"] = f"budget d*-leg3+{slack} = {cap} < 1"
        return out
    start = (int(p1), int(p2))
    seen = {start: None}
    frontier = [start]
    depth = 0
    found = -1
    final: Optional[Tuple[Tuple[int, int], int, int, int]] = None
    while frontier and found < 0 and depth < cap:
        nxt = []
        for st in frontier:
            m, h = st
            for dd in range(4):
                t = phys.slide(m, dd, h)
                if t == m:
                    continue
                if (t == B and dd == d and h == S
                        and phys.slide(m, dd, None) != B):
                    found = depth + 1
                    final = (st, 0, dd, t)
                    break
                s2 = (t, h)
                if s2 not in seen:
                    seen[s2] = (st, 0, dd, t)
                    nxt.append(s2)
            if found >= 0:
                break
            for dd in range(4):
                t = phys.slide(h, dd, m)
                if t == h:
                    continue
                s2 = (m, t)
                if s2 not in seen:
                    seen[s2] = (st, 1, dd, t)
                    nxt.append(s2)
        frontier = nxt
        depth += 1
    if found < 0:
        out["reason"] = (f"no causal arrival of the mover on B (helper on S) "
                         f"within {cap} moves")
        return out
    chain = [final]
    st = final[0]
    while seen.get(st) is not None:
        e = seen[st]
        chain.append(e)
        st = e[0]
    chain.reverse()
    approach = [{"slot": e[1], "dir": e[2],
                 "from": (e[0][0] if e[1] == 0 else e[0][1]), "to": e[3]}
                for e in chain]
    out.update(valid=True, approach=approach, leg3=leg3_moves,
               slides=found + leg3,
               optimal=bool(d_star is not None and found + leg3 == int(d_star)),
               reason="ok")
    return out


# ---------------------------------------------------------------- one figure


def make_figure(png: str, sp: ddata.Split, r: int, wall: np.ndarray,
                probs: np.ndarray, pred: np.ndarray, tag: str,
                true_moves: List[dict], tr: dict, pc: dict, n: int) -> None:
    rec = sp.instances[r]
    p1, p2, T = (int(v) for v in sp.marks[r])
    cot = [int(v) for v in sp.cot[r]]
    d_star = int(sp.d_star[r])
    exact = bool(np.array_equal(pred, np.asarray(cot)))

    fig, axes = plt.subplots(2, 4, figsize=(18.0, 10.6), layout="constrained")
    axes = axes.ravel()

    # panel 0: the model input
    ax = axes[0]
    draw_board(ax, wall, n, cell_ids=True)
    draw_marks(ax, p1, p2, T, n)
    ax.set_title(f"model input: walls + marks\nM {fmt(p1,n)}  H {fmt(p2,n)}  "
                 f"T {fmt(T,n)}   d* = {d_star}", fontsize=8)

    ims = []
    for t in range(6):
        ax = axes[t + 1]
        P = probs[t].reshape(n, n)
        alpha = np.clip((np.log10(np.maximum(P, 1e-12)) - np.log10(HEAT_FLOOR))
                        / (-np.log10(HEAT_FLOOR)), 0.0, 1.0)
        im = ax.imshow(np.maximum(P, HEAT_FLOOR), extent=(0, n, n, 0),
                       origin="upper", cmap="viridis",
                       norm=LogNorm(vmin=HEAT_FLOOR, vmax=1.0),
                       alpha=alpha, interpolation="nearest", zorder=2)
        ims.append(im)
        draw_board(ax, wall, n)
        draw_marks(ax, p1, p2, T, n, alpha=0.22, fs=6.0)
        outline(ax, cot[t], n, TARGET_C, 3.0)                 # truth
        outline(ax, int(pred[t]), n, PRED_C, 2.2, inset=0.14)  # prediction
        ptrue = float(probs[t, cot[t]])
        rank = int((probs[t] > ptrue).sum()) + 1
        fed = [int(v) for v in pred[:t]]
        ok = "OK" if int(pred[t]) == cot[t] else "WRONG"
        for cid in np.argsort(-probs[t])[:5]:
            pv = float(probs[t, cid])
            if pv < 5e-3:
                continue
            cx, cy = xy(int(cid), n)
            ax.text(cx + 0.5, cy + 0.5, f"{pv:.2f}"[1:] if pv < 1 else "1.0",
                    ha="center", va="center", fontsize=4.4, color="black",
                    zorder=9)
        ax.set_title(
            f"step {t}: role = {ROLE_SHORT[t]} ({ROLE_NAMES[t]})\n"
            f"fed: {fed} | pred {fmt(int(pred[t]),n)} | true {fmt(cot[t],n)} {ok}\n"
            f"p(true)={ptrue:.3g} rank {rank} | p(pred)={float(probs[t].max()):.3g}",
            fontsize=7.4)

    # panel 7: the plan
    ax = axes[7]
    draw_board(ax, wall, n)
    draw_marks(ax, p1, p2, T, n, alpha=0.35, fs=7.0)
    for mv in true_moves:
        arrow(ax, mv["from"], mv["to"], n,
              MOVER_C if mv["slot"] == 0 else HELPER_C, ls="-", lw=2.0,
              label=f"{mv['i']+1}")
    pS, pB = int(pred[3]), int(pred[5])
    outline(ax, pS, n, PRED_C, 2.0, inset=0.08, ls="--")
    outline(ax, pB, n, PRED_C, 2.0, inset=0.20, ls=":")
    ax.text(xy(pS, n)[0] + 0.5, xy(pS, n)[1] + 0.85, "S'", fontsize=7,
            color=PRED_C, ha="center", va="center", zorder=10)
    ax.text(xy(pB, n)[0] + 0.5, xy(pB, n)[1] + 0.85, "B'", fontsize=7,
            color=PRED_C, ha="center", va="center", zorder=10)
    if tr["valid"]:
        for mv in tr["approach"] + tr["leg3"]:
            arrow(ax, mv["from"], mv["to"], n, PRED_C, ls="--", lw=1.5,
                  off=0.16)
    verdict = ("OPTIMAL" if pc["optimal"] else
               ("VALID" if pc["valid"] else "INVALID"))
    legs = pc["legs"]
    ax.set_title(
        f"plan — true moves solid (M red, H blue), predicted dashed orange\n"
        f"true: {len(true_moves)} slides = d* {d_star} | predicted "
        f"S'={fmt(pS,n)} B'={fmt(pB,n)}: {verdict}\n"
        + (f"slides {pc['slides']} (approach {legs[1]} + leg3 {legs[2]})"
           if pc["valid"] else f"{tr['reason'][:64]}"),
        fontsize=7.4)

    fig.colorbar(ims[0], ax=list(axes[1:7]), fraction=0.02, pad=0.01,
                 label="softmax over the 256 cells (log scale)")
    fig.suptitle(
        f"{tag} | row {r} of split '{sp.name}' | env {rec.get('env_id')} | "
        f"d* {d_star} | helper_slides {rec.get('helper_slides')} "
        f"mover_pre {rec.get('mover_pre')} mover_post {rec.get('mover_post')} | "
        f"alt_subgoals_dplus1 {rec.get('alt_subgoals_dplus1')} "
        f"blind_candidates {rec.get('blind_candidates')} | "
        f"exact-6 {'CORRECT' if exact else 'WRONG'}",
        fontsize=11)
    fig.savefig(png, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ text out


def make_text(sp: ddata.Split, r: int, probs: np.ndarray, pred: np.ndarray,
              tag: str, ckpt: str, true_moves: List[dict], tr: dict, pc: dict,
              n: int, topk: int = 5) -> str:
    rec = sp.instances[r]
    cot = [int(v) for v in sp.cot[r]]
    p1, p2, T = (int(v) for v in sp.marks[r])
    d_star = int(sp.d_star[r])
    exact = bool(np.array_equal(pred, np.asarray(cot)))
    L = []
    L.append(f"# {tag}  row {r}  split {sp.name}  env {rec.get('env_id')}")
    L.append(f"checkpoint: {ckpt}")
    L.append(f"exact-6: {'CORRECT' if exact else 'WRONG'}")
    L.append("")
    L.append("## instance record (instances.jsonl)")
    L.append(json.dumps(rec, sort_keys=True))
    L.append("")
    L.append(f"marks: M(p1) {fmt(p1,n)}  H(p2) {fmt(p2,n)}  T {fmt(T,n)}  "
             f"d* {d_star}")
    L.append("")
    L.append("## free-run predictions vs truth")
    L.append(f"{'t':>2}  {'role':<26} {'fed prefix':<26} {'pred':<12} "
             f"{'true':<12} {'ok':<5} {'p(true)':>9} {'rank':>5} {'p(pred)':>9}")
    for t in range(6):
        ptrue = float(probs[t, cot[t]])
        rank = int((probs[t] > ptrue).sum()) + 1
        fed = str([int(v) for v in pred[:t]])
        L.append(f"{t:>2}  {ROLE_SHORT[t] + ' / ' + ROLE_NAMES[t]:<26} "
                 f"{fed:<26} {fmt(int(pred[t]),n):<12} {fmt(cot[t],n):<12} "
                 f"{('OK' if int(pred[t]) == cot[t] else 'WRONG'):<5} "
                 f"{ptrue:>9.4g} {rank:>5} {float(probs[t].max()):>9.4g}")
    L.append(f"predicted cot: {[int(v) for v in pred]}")
    L.append(f"true      cot: {cot}")
    L.append("")
    L.append(f"## per-step top-{topk} cells")
    for t in range(6):
        idx = np.argsort(-probs[t])[:topk]
        items = "  ".join(f"{fmt(int(i),n)} p={probs[t, i]:.4f}" for i in idx)
        L.append(f"t{t} {ROLE_SHORT[t]:<14} {items}")
    L.append("")
    L.append("## plan")
    L.append("true moves (record 'moves', replayed with data.FastPhysics):")
    for mv in true_moves:
        who = "M" if mv["slot"] == 0 else "H"
        L.append(f"  {mv['i']+1}. {who} {mv['dir_name']:<5} "
                 f"{fmt(mv['from'],n)} -> {fmt(mv['to'],n)}"
                 f"{'   (stopped by the other robot)' if mv['robot_stop'] else ''}")
    L.append(f"predicted plan: S' {fmt(int(pred[3]),n)}  B' {fmt(int(pred[5]),n)}")
    L.append(f"  data.plan_check: valid={pc['valid']} optimal={pc['optimal']} "
             f"slides={pc['slides']} legs(approach, leg3)="
             f"{[pc['legs'][1], pc['legs'][2]]}  (d* {d_star})")
    L.append(f"  traced replay:   valid={tr['valid']} optimal={tr['optimal']} "
             f"slides={tr['slides']} ({tr['reason']})")
    if tr["valid"]:
        for k, mv in enumerate(tr["approach"]):
            who = "M" if mv["slot"] == 0 else "H"
            L.append(f"  approach {k+1}. {who} {ddata.DIR_NAMES[mv['dir']]:<5} "
                     f"{fmt(mv['from'],n)} -> {fmt(mv['to'],n)}")
        for k, mv in enumerate(tr["leg3"]):
            L.append(f"  leg3 {k+1}. M {ddata.DIR_NAMES[mv['dir']]:<5} "
                     f"{fmt(mv['from'],n)} -> {fmt(mv['to'],n)}")
    agree = (bool(tr["valid"]) == bool(pc["valid"]) and
             bool(tr["optimal"]) == bool(pc["optimal"]) and
             tr["slides"] == pc["slides"])
    L.append(f"  trace agrees with data.plan_check: {agree}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6, help="instances to visualise")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pick", choices=["mixed", "correct", "wrong"],
                    default="mixed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ids", default=None,
                    help="comma-separated ROW indices into the split "
                         "(overrides --pick)")
    ap.add_argument("--pool", type=int, default=800,
                    help="rows scored to classify correct/wrong before picking "
                         "(seeded subsample; login-node budget)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args(argv)

    t_all = time.time()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)

    t0 = time.time()
    ds = ddata.DelpiData(a.data_dir, validate=not a.no_validate)
    load_sec = time.time() - t0
    if a.split not in ds.splits:
        raise SystemExit(f"split {a.split!r} not in {sorted(ds.splits)}")
    sp = ds.splits[a.split]
    n = ds.n
    print(f"data {json.dumps(ds.summary())} ({load_sec:.1f}s)", flush=True)

    model, cargs, ck = load_model(a.ckpt, ds.ncell, dev)
    tag = cargs.get("tag") or os.path.basename(os.path.dirname(a.ckpt))
    if cargs.get("mode", "seq") != "seq":
        raise SystemExit(f"--mode {cargs.get('mode')} checkpoints are not "
                         f"supported (this visualiser shows the sequential "
                         f"free-run CoT)")
    print(f"ckpt {a.ckpt} tag {tag} step {ck.get('step')} "
          f"best_val {ck.get('best_val')} params "
          f"{sum(p.numel() for p in model.parameters())}", flush=True)

    st = cot_rr.SplitTensors(sp, dev)
    pred_args = argparse.Namespace(mode="seq", evalbs=64, seed=a.seed)

    ids = parse_ids(a.ids)
    rng = np.random.default_rng(a.seed)
    pool_stats = {}
    if ids is not None:
        for r in ids:
            if not (0 <= r < len(sp)):
                raise SystemExit(f"--ids row {r} out of range 0..{len(sp)-1}")
        chosen = list(ids)
        pool_rows = np.asarray(chosen, dtype=np.int64)
    else:
        npool = min(int(a.pool), len(sp))
        pool_rows = np.sort(rng.choice(len(sp), size=npool, replace=False))
        t0 = time.time()
        pp = cot_rr.predict(model, st, pred_args, pool_rows,
                            teacher_forced=False)
        pool_sec = time.time() - t0
        hit = (pp == sp.cot[pool_rows]).all(1)
        ok_rows = pool_rows[hit]
        bad_rows = pool_rows[~hit]
        pool_stats = {"pool": int(npool), "exact6": round(float(hit.mean()), 4),
                      "correct": int(hit.sum()), "wrong": int((~hit).sum()),
                      "sec": round(pool_sec, 1)}
        print(f"pool {json.dumps(pool_stats)}", flush=True)
        if a.pick == "correct":
            want_ok, want_bad = a.n, 0
        elif a.pick == "wrong":
            want_ok, want_bad = 0, a.n
        else:
            want_bad = max(2, a.n // 2) if len(bad_rows) else 0
            want_bad = min(want_bad, a.n, len(bad_rows))
            want_ok = a.n - want_bad
        take_ok = list(rng.choice(ok_rows, size=min(want_ok, len(ok_rows)),
                                  replace=False)) if len(ok_rows) else []
        take_bad = list(rng.choice(bad_rows, size=min(want_bad, len(bad_rows)),
                                   replace=False)) if len(bad_rows) else []
        chosen = sorted(int(v) for v in list(take_ok) + list(take_bad))
        if len(chosen) < a.n:
            print(f"WARNING: only {len(chosen)} of the requested {a.n} "
                  f"instances available in the pool "
                  f"(correct {len(ok_rows)}, wrong {len(bad_rows)})", flush=True)
    print(f"chosen rows {chosen}", flush=True)

    # Cross-check: the free-run argmaxes produced below must equal cot_rr.predict.
    ref_pred = cot_rr.predict(model, st, pred_args, np.asarray(chosen, np.int64),
                              teacher_forced=False)

    entries = []
    for k, r in enumerate(chosen):
        r = int(r)
        wall = np.asarray(sp.wall[int(sp.board_of[r])])
        marks = np.asarray(sp.marks[r])
        probs, pred = free_run_probs(model, wall, marks, dev)
        if not np.array_equal(pred, ref_pred[k]):
            raise SystemExit(f"row {r}: free-run argmax {pred.tolist()} != "
                             f"cot_rr.predict {ref_pred[k].tolist()}")
        phys = sp.phys(int(sp.board_of[r]))
        p1, p2, T = (int(v) for v in marks)
        d_star = int(sp.d_star[r])
        true_moves = replay_true_moves(phys, p1, p2, sp.instances[r]["moves"])
        pS, pB = int(pred[3]), int(pred[5])
        pc = ddata.plan_check(phys, p1, p2, T, pS, pB, d_star)
        tr = plan_trace(phys, p1, p2, T, pS, pB, d_star)
        base = os.path.join(a.out, f"{tag}_row{r}")
        make_figure(base + ".png", sp, r, wall, probs, pred, tag, true_moves,
                    tr, pc, n)
        txt = make_text(sp, r, probs, pred, tag, a.ckpt, true_moves, tr, pc, n,
                        topk=a.topk)
        with open(base + ".txt", "w") as fh:
            fh.write(txt)
        cot = [int(v) for v in sp.cot[r]]
        exact = bool(np.array_equal(pred, np.asarray(cot)))
        rec = sp.instances[r]
        agree = (bool(tr["valid"]) == bool(pc["valid"]) and
                 bool(tr["optimal"]) == bool(pc["optimal"]) and
                 tr["slides"] == pc["slides"])
        entries.append({
            "row": r, "env": rec.get("env_id"), "png": os.path.basename(base) + ".png",
            "txt": os.path.basename(base) + ".txt", "text": txt, "exact6": exact,
            "d_star": d_star, "pred": [int(v) for v in pred], "true": cot,
            "acc_S": int(pred[3]) == cot[3], "acc_B": int(pred[5]) == cot[5],
            "plan": ("OPTIMAL" if pc["optimal"] else
                     ("VALID" if pc["valid"] else "INVALID")),
            "slides": pc["slides"], "trace_agrees": agree,
            "alt_subgoals_dplus1": rec.get("alt_subgoals_dplus1"),
            "blind_candidates": rec.get("blind_candidates"),
            "p_true_S": round(float(probs[3, cot[3]]), 5),
            "rank_true_S": int((probs[3] > probs[3, cot[3]]).sum()) + 1,
            "p_true_B": round(float(probs[5, cot[5]]), 5),
            "rank_true_B": int((probs[5] > probs[5, cot[5]]).sum()) + 1,
        })
        print(f"[{k+1}/{len(chosen)}] row {r} exact6 {exact} plan "
              f"{entries[-1]['plan']} -> {base}.png", flush=True)

    # ------------------------------------------------------------- summary
    S = []
    S.append(f"delpi visualise — {tag}")
    S.append(f"checkpoint : {a.ckpt} (step {ck.get('step')}, "
             f"best_val exact6 {ck.get('best_val')})")
    S.append(f"model args : " + json.dumps({k: cargs.get(k) for k in
                                            ("mode", "d", "heads", "innerT")}))
    S.append(f"data-dir   : {ds.dir}  split {a.split} "
             f"({len(sp)} instances, {sp.nboards} boards)")
    S.append(f"cli        : --n {a.n} --seed {a.seed} --pick {a.pick} "
             f"--pool {a.pool} --device {a.device}"
             + (f" --ids {a.ids}" if a.ids else ""))
    if pool_stats:
        S.append(f"pool       : {json.dumps(pool_stats)}  "
                 f"(free-run exact-6 on the seeded pool)")
    S.append(f"free-run argmaxes cross-checked against cot_rr.predict: OK "
             f"({len(chosen)} rows)")
    S.append("")
    S.append(f"{'row':>6} {'env':>6} {'d*':>3} {'exact6':>7} {'S':>3} {'B':>3} "
             f"{'plan':>8} {'slides':>6} {'alt':>4} {'blind':>5} "
             f"{'p(trueS)':>9} {'rk':>3} {'p(trueB)':>9} {'rk':>3}")
    for e in entries:
        S.append(f"{e['row']:>6} {str(e['env']):>6} {e['d_star']:>3} "
                 f"{str(e['exact6']):>7} {str(e['acc_S'])[0]:>3} "
                 f"{str(e['acc_B'])[0]:>3} {e['plan']:>8} "
                 f"{str(e['slides']):>6} {str(e['alt_subgoals_dplus1']):>4} "
                 f"{str(e['blind_candidates']):>5} {e['p_true_S']:>9.4g} "
                 f"{e['rank_true_S']:>3} {e['p_true_B']:>9.4g} "
                 f"{e['rank_true_B']:>3}")
    S.append("")
    S.append(f"exact-6 among the {len(entries)} shown: "
             f"{sum(e['exact6'] for e in entries)}/{len(entries)}; "
             f"plan optimal {sum(e['plan'] == 'OPTIMAL' for e in entries)}, "
             f"valid {sum(e['plan'] == 'VALID' for e in entries)}, "
             f"invalid {sum(e['plan'] == 'INVALID' for e in entries)}")
    S.append(f"traced replay agrees with data.plan_check on all shown rows: "
             f"{all(e['trace_agrees'] for e in entries)}")
    S.append(f"files: {len(entries)} PNG + TXT, index.html, summary.txt in {a.out}")
    S.append(f"elapsed {time.time() - t_all:.1f}s")
    summary = "\n".join(S) + "\n"
    with open(os.path.join(a.out, "summary.txt"), "w") as fh:
        fh.write(summary)
    print(summary, flush=True)

    # -------------------------------------------------------------- index
    H = ["<meta charset='utf-8'>", f"<title>delpi viz — {html.escape(tag)}</title>",
         "<style>body{font-family:system-ui,sans-serif;margin:20px;max-width:1800px}"
         "img{max-width:100%;border:1px solid #ccc}"
         "pre{background:#f6f6f6;padding:10px;overflow-x:auto;font-size:12px}"
         "h2{margin-top:34px}</style>",
         f"<h1>delpi CoT visualisation — {html.escape(tag)}</h1>",
         f"<pre>{html.escape(summary)}</pre>"]
    for e in entries:
        H.append(f"<h2>row {e['row']} (env {e['env']}) — "
                 f"{'CORRECT' if e['exact6'] else 'WRONG'} — plan {e['plan']}</h2>")
        H.append(f"<img src='{html.escape(e['png'])}' alt='row {e['row']}'>")
        H.append(f"<pre>{html.escape(e['text'])}</pre>")
    with open(os.path.join(a.out, "index.html"), "w") as fh:
        fh.write("\n".join(H) + "\n")
    return entries


if __name__ == "__main__":
    main()
