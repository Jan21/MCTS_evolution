#!/usr/bin/env python
"""Render a handful of delpi_simple instances as ASCII boards (and optional PNG).

    python render_delpi.py --data-dir DIR --tag TAG [-n 6] [--seed 0] [--png]

Marks: M mover start, H helper start, T target, B bottleneck, S support.
Writes ``results/render_<tag>.txt`` and echoes it to stdout.  ``--png`` is a
no-op (silent) when matplotlib is not importable.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_bfs as J  # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results")
DIRNAME = ("up", "down", "left", "right")
SLOTNAME = ("M", "H")


def board_ascii(grid_data, marks, n=16):
    """+-| rendering; `marks` maps (x, y) -> up to 3 characters."""
    wr, wd = J.wall_sets(grid_data, n)
    lines = ["    " + "".join(" %x  " % x for x in range(n))[:4 * n]]
    for y in range(n):
        top = "   "
        for x in range(n):
            top += "+" + ("---" if (y == 0 or (x, y - 1) in wd) else "   ")
        lines.append(top + "+")
        mid = " %x " % y
        for x in range(n):
            mid += ("|" if (x == 0 or (x - 1, y) in wr) else " ")
            mid += marks.get((x, y), "").center(3)
        mid += "|"  # border E is always present (checked by verify_delpi)
        lines.append(mid)
    bot = "   "
    for x in range(n):
        bot += "+" + ("---" if (x, n - 1) in wd else "   ")
    lines.append(bot + "+")
    return "\n".join(lines)


def marks_for(rec):
    m = {}
    def put(cell, ch):
        if cell is None:
            return
        k = (cell[0], cell[1])
        m[k] = (m.get(k, "") + ch)[:3]
    put(rec["target"], "T")
    put(rec.get("bottleneck"), "B")
    put(rec.get("support"), "S")
    put(rec["robots"][0], "M")
    put(rec["robots"][1], "H")
    return m


def describe(rec, n=16):
    L = []
    L.append("env_id=%s split=%s  M=%s H=%s T=%s" % (
        rec["env_id"], rec.get("split"), rec["robots"][0], rec["robots"][1],
        rec["target"]))
    L.append("d_star=%s  B=%s S=%s dep_dir=%s(%s)  legs h=%s pre=%s post=%s  "
             "n_optimal_paths=%s" % (
                 rec.get("d_star"), rec.get("bottleneck"), rec.get("support"),
                 rec.get("dep_dir"), DIRNAME[rec["dep_dir"]] if
                 rec.get("dep_dir") is not None else "?",
                 rec.get("helper_slides"), rec.get("mover_pre"),
                 rec.get("mover_post"), rec.get("n_optimal_paths")))
    L.append("cot=%s   (p1, T, p2, S, p1, B as cell ids y*%d+x)"
             % (rec.get("cot"), n))
    L.append("moves:")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("-n", "--num", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args(argv)

    boards = {}
    with open(os.path.join(args.data_dir, "boards.jsonl")) as fh:
        for line in fh:
            if line.strip():
                b = json.loads(line)
                boards[b["env_id"]] = b["grid_data"]
    recs = []
    with open(os.path.join(args.data_dir, "instances.jsonl")) as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    if not recs:
        print("no instances")
        return 1
    n = len(boards[recs[0]["env_id"]])
    n = int(round(n ** 0.5))
    rng = random.Random(args.seed)
    pick = rng.sample(recs, min(args.num, len(recs)))

    out = []
    for i, rec in enumerate(pick):
        gd = boards[rec["env_id"]]
        out.append("=" * 72)
        out.append("instance %d/%d" % (i + 1, len(pick)))
        out.extend(describe(rec, n))
        try:
            steps = J.replay(gd, (tuple(rec["robots"][0]), tuple(rec["robots"][1])),
                             rec["moves"], n=n)
        except Exception as exc:
            out.append("  REPLAY FAILED: %r" % (exc,))
            steps = []
        for k, (mv, st) in enumerate(zip(rec["moves"], steps)):
            (pm, ph), br, B, S = st
            out.append("  %d. %s %-5s -> M=%s H=%s%s" % (
                k + 1, SLOTNAME[mv[0]], DIRNAME[mv[1]], list(pm), list(ph),
                ("   [stopped by the other robot: B=%s S=%s]" % (list(B), list(S)))
                if br else ""))
        out.append("")
        out.append(board_ascii(gd, marks_for(rec), n))
        out.append("")
    txt = "\n".join(out) + "\n"
    sys.stdout.write(txt)
    os.makedirs(args.out_dir, exist_ok=True)
    p = os.path.join(args.out_dir, "render_%s.txt" % args.tag)
    with open(p + ".tmp", "w") as fh:
        fh.write(txt)
    os.replace(p + ".tmp", p)
    written = [p]
    if args.png:
        written += _png(pick, boards, args.out_dir, args.tag, n)
    print("wrote: %s" % ", ".join(written))
    return 0


def _png(pick, boards, out_dir, tag, n):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    p = os.path.join(out_dir, "render_%s.png" % tag)
    cols = min(3, len(pick))
    rows = (len(pick) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows))
    axes = [axes] if len(pick) == 1 else list(getattr(axes, "flat", axes))
    for ax, rec in zip(axes, pick):
        gd = boards[rec["env_id"]]
        wr, wd = J.wall_sets(gd, n)
        for x in range(n + 1):
            ax.plot([x, x], [0, n], color="0.85", lw=0.5, zorder=0)
            ax.plot([0, n], [x, x], color="0.85", lw=0.5, zorder=0)
        for (x, y) in wr:
            ax.plot([x + 1, x + 1], [n - y - 1, n - y], color="k", lw=2.5)
        for (x, y) in wd:
            ax.plot([x, x + 1], [n - y - 1, n - y - 1], color="k", lw=2.5)
        ax.plot([0, n, n, 0, 0], [0, 0, n, n, 0], color="k", lw=2.5)
        for cell, ch, col in ((rec["robots"][0], "M", "tab:red"),
                              (rec["robots"][1], "H", "tab:blue"),
                              (rec["target"], "T", "tab:green"),
                              (rec.get("bottleneck"), "B", "tab:orange"),
                              (rec.get("support"), "S", "tab:purple")):
            if not cell:
                continue
            ax.text(cell[0] + 0.5, n - cell[1] - 0.5, ch, ha="center",
                    va="center", color=col, fontsize=11, fontweight="bold")
        ax.set_xlim(-0.3, n + 0.3)
        ax.set_ylim(-0.3, n + 0.3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("env %s  d*=%s" % (rec["env_id"], rec.get("d_star")),
                     fontsize=9)
    for ax in axes[len(pick):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(p + ".tmp.png", dpi=110)
    plt.close(fig)
    os.replace(p + ".tmp.png", p)
    return [p]


if __name__ == "__main__":
    sys.exit(main())
