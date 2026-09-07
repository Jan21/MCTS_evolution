#!/usr/bin/env python
"""Descriptive statistics for a delpi_simple dataset.

    python stats_delpi.py --data-dir DIR --tag TAG [--out-dir DIR] [--limit N]

Writes ``results/stats_<tag>.json`` and ``results/stats_<tag>.md`` (atomically):
histograms of d_star / helper_slides / mover_pre / mover_post / dep_dir /
n_optimal_paths, 16x16 count heat maps of B, S, T, p1, p2 (nested lists plus a
coarse ASCII rendering), the share of instances whose support cell lies on the
border row/column, mean/max instances per board, and per-split counts.

Reads only the dataset files; it does not re-derive anything (that is
verify_delpi.py's job).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results")
RAMP = " .:-=+*#%@"


def heat_ascii(grid, n):
    """Coarse rendering of a 16x16 count matrix; `.`=lowest non-zero, `@`=max."""
    mx = max(max(r) for r in grid) if grid else 0
    lines = ["   " + "".join("%x" % x for x in range(n)), "  +" + "-" * n + "+"]
    for y in range(n):
        row = []
        for x in range(n):
            c = grid[y][x]
            if c == 0:
                row.append(" ")
            else:
                k = 1 + int((len(RAMP) - 2) * (c - 1) / max(1, mx - 1))
                row.append(RAMP[min(k, len(RAMP) - 1)])
        lines.append("%x |%s|" % (y, "".join(row)))
    lines.append("  +" + "-" * n + "+   max=%d" % mx)
    return "\n".join(lines)


def hist(counter):
    return {str(k): counter[k] for k in sorted(counter)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    man = {}
    mp_ = os.path.join(args.data_dir, "manifest.json")
    if os.path.exists(mp_):
        with open(mp_) as fh:
            man = json.load(fh)
    n = int(man.get("n", 16))

    board_split = {}
    with open(os.path.join(args.data_dir, "boards.jsonl")) as fh:
        for line in fh:
            if line.strip():
                b = json.loads(line)
                board_split[b["env_id"]] = b.get("split")

    hists = {k: Counter() for k in ("d_star", "helper_slides", "mover_pre",
                                    "mover_post", "dep_dir", "n_optimal_paths")}
    heats = {k: [[0] * n for _ in range(n)] for k in ("B", "S", "T", "p1", "p2")}
    per_board = Counter()
    per_split = Counter()
    border_S = 0
    total = 0
    with open(os.path.join(args.data_dir, "instances.jsonl")) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            total += 1
            for k in hists:
                if k in r:
                    hists[k][r[k]] += 1
            cells = {"B": r.get("bottleneck"), "S": r.get("support"),
                     "T": r.get("target"), "p1": r["robots"][0],
                     "p2": r["robots"][1]}
            for k, c in cells.items():
                if c:
                    heats[k][c[1]][c[0]] += 1
            s = r.get("support")
            if s and (s[0] in (0, n - 1) or s[1] in (0, n - 1)):
                border_S += 1
            per_board[r["env_id"]] += 1
            per_split[r.get("split")] += 1
            if args.limit and total >= args.limit:
                break

    boards_with = len(per_board)
    counts = list(per_board.values())
    boards_per_split = Counter(board_split.values())
    out = {
        "tag": args.tag,
        "data_dir": os.path.abspath(args.data_dir),
        "tier": man.get("tier"),
        "n": n,
        "n_boards_total": len(board_split),
        "n_boards_with_instances": boards_with,
        "n_instances": total,
        "boards_per_split": dict(boards_per_split),
        "instances_per_split": {str(k): v for k, v in sorted(
            per_split.items(), key=lambda kv: str(kv[0]))},
        "instances_per_board_mean": round(total / boards_with, 4) if boards_with else 0,
        "instances_per_board_max": max(counts) if counts else 0,
        "instances_per_board_min": min(counts) if counts else 0,
        "instances_per_board_mean_over_all_boards": (
            round(total / len(board_split), 4) if board_split else 0),
        "support_on_border_count": border_S,
        "support_on_border_share": round(border_S / total, 6) if total else 0,
        "histograms": {k: hist(v) for k, v in hists.items()},
        "heatmaps": {k: heats[k] for k in heats},
    }
    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, "stats_%s.json" % args.tag)
    with open(jp + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    os.replace(jp + ".tmp", jp)

    L = []
    L.append("# delpi stats: %s" % args.tag)
    L.append("")
    L.append("- data: `%s`  tier: `%s`" % (out["data_dir"], out["tier"]))
    L.append("- boards: %d (with instances: %d), instances: %d"
             % (out["n_boards_total"], boards_with, total))
    L.append("- instances/board: mean %.3f, min %d, max %d (over boards that "
             "yielded at least one)"
             % (out["instances_per_board_mean"], out["instances_per_board_min"],
                out["instances_per_board_max"]))
    L.append("- support cell on the border row/column: %d / %d = %.4f"
             % (border_S, total, out["support_on_border_share"]))
    L.append("")
    L.append("## Per split")
    L.append("")
    L.append("| split | boards | instances |")
    L.append("|---|---|---|")
    for s in sorted(set(list(boards_per_split) + list(per_split)), key=str):
        L.append("| %s | %d | %d |" % (s, boards_per_split.get(s, 0),
                                       per_split.get(s, 0)))
    L.append("")
    L.append("## Histograms")
    for k in ("d_star", "helper_slides", "mover_pre", "mover_post", "dep_dir",
              "n_optimal_paths"):
        L.append("")
        L.append("### %s" % k)
        L.append("")
        L.append("| value | count | share |")
        L.append("|---|---|---|")
        for v, c in sorted(hists[k].items()):
            L.append("| %s | %d | %.4f |" % (v, c, c / total if total else 0))
    L.append("")
    L.append("## Heat maps (counts, x = column 0..%d, y = row 0..%d)" % (n - 1, n - 1))
    for k in ("B", "S", "T", "p1", "p2"):
        L.append("")
        L.append("### %s" % k)
        L.append("")
        L.append("```")
        L.append(heat_ascii(heats[k], n))
        L.append("```")
    L.append("")
    md = "\n".join(L) + "\n"
    mpth = os.path.join(args.out_dir, "stats_%s.md" % args.tag)
    with open(mpth + ".tmp", "w") as fh:
        fh.write(md)
    os.replace(mpth + ".tmp", mpth)
    print(json.dumps({"wrote": [jp, mpth], "n_instances": total,
                      "n_boards": out["n_boards_total"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
