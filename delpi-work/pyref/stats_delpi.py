#!/usr/bin/env python
"""Descriptive statistics for a delpi_simple dataset.

    python stats_delpi.py --data-dir DIR --tag TAG [--out-dir DIR] [--limit N]

Writes ``results/stats_<tag>.json`` and ``results/stats_<tag>.md`` (atomically):
histograms of d_star / helper_slides / mover_pre / mover_post / dep_dir /
n_optimal_paths and of the SPEC §3b clarity statistics alt_subgoals_dplus1 /
blind_candidates, 16x16 count heat maps of B, S, T, p1, p2 (nested lists plus a
coarse ASCII rendering), the border row/column share of every one of S, B, T,
p1, p2 against the uniform 60/256 baseline, the share of support cells that are
wall nodes against that board-average baseline, mean/max instances per board,
and per-split counts.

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
    """Counter -> {"<value>": count}; a None key (JSON null) sorts last."""
    keys = sorted(counter, key=lambda k: (k is None, k))
    return {("null" if k is None else str(k)): counter[k] for k in keys}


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
    wall_node = {}          # env_id -> bytes: 1 where the cell carries a wall
    wall_node_share = []    # per board, for the "S is a wall node" baseline
    with open(os.path.join(args.data_dir, "boards.jsonl")) as fh:
        for line in fh:
            if line.strip():
                b = json.loads(line)
                board_split[b["env_id"]] = b.get("split")
                gd = b.get("grid_data")
                if isinstance(gd, list) and len(gd) == n * n:
                    flags = bytes(1 if c else 0 for c in gd)
                    wall_node[b["env_id"]] = flags
                    wall_node_share.append(sum(flags) / float(n * n))

    HIST_KEYS = ("d_star", "helper_slides", "mover_pre", "mover_post",
                 "dep_dir", "n_optimal_paths", "alt_subgoals_dplus1",
                 "blind_candidates")
    CELL_KEYS = ("B", "S", "T", "p1", "p2")
    hists = {k: Counter() for k in HIST_KEYS}
    missing = Counter()
    heats = {k: [[0] * n for _ in range(n)] for k in CELL_KEYS}
    per_board = Counter()
    per_split = Counter()
    border = Counter()          # cell key -> instances with that cell on the border
    S_wall_node = 0
    S_wall_node_known = 0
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
                else:
                    missing[k] += 1
            cells = {"B": r.get("bottleneck"), "S": r.get("support"),
                     "T": r.get("target"), "p1": r["robots"][0],
                     "p2": r["robots"][1]}
            for k, c in cells.items():
                if c:
                    heats[k][c[1]][c[0]] += 1
                    if c[0] in (0, n - 1) or c[1] in (0, n - 1):
                        border[k] += 1
            sup = r.get("support")
            flags = wall_node.get(r.get("env_id"))
            if sup and flags is not None:
                S_wall_node_known += 1
                S_wall_node += flags[sup[1] * n + sup[0]]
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
        "tier": man.get("tier") or man.get("args", {}).get("tier"),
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
        "support_on_border_count": border["S"],
        "support_on_border_share": (round(border["S"] / total, 6)
                                    if total else 0),
        "border_uniform_baseline": round((4 * n - 4) / float(n * n), 6),
        "border_share": {k: (round(border[k] / total, 6) if total else 0)
                         for k in CELL_KEYS},
        "border_count": {k: border[k] for k in CELL_KEYS},
        "support_wall_node_share": (round(S_wall_node / S_wall_node_known, 6)
                                    if S_wall_node_known else None),
        "support_wall_node_count": S_wall_node,
        "wall_node_share_board_mean": (
            round(sum(wall_node_share) / len(wall_node_share), 6)
            if wall_node_share else None),
        "fields_missing": {k: missing[k] for k in HIST_KEYS if missing[k]},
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
    L.append("- support cell on the border row/column: %d / %d = %.4f "
             "(uniform baseline %.4f)"
             % (border["S"], total, out["support_on_border_share"],
                out["border_uniform_baseline"]))
    if out["support_wall_node_share"] is not None:
        L.append("- support cell is a wall node (its cell string is non-empty): "
                 "%d / %d = %.4f (board-average share of wall-node cells: %s)"
                 % (S_wall_node, S_wall_node_known,
                    out["support_wall_node_share"],
                    "%.4f" % out["wall_node_share_board_mean"]
                    if out["wall_node_share_board_mean"] is not None else "n/a"))
    if out["fields_missing"]:
        L.append("- fields absent from the records: %s"
                 % ", ".join("`%s` (%d)" % (k, v)
                             for k, v in sorted(out["fields_missing"].items())))
    L.append("")
    L.append("## Border row/column share per marked cell")
    L.append("")
    L.append("Uniform baseline for one cell: (4n-4)/n^2 = %d/%d = %.4f."
             % (4 * n - 4, n * n, out["border_uniform_baseline"]))
    L.append("")
    L.append("| cell | on border | of | share | vs uniform |")
    L.append("|---|---|---|---|---|")
    for k in CELL_KEYS:
        sh = out["border_share"][k]
        L.append("| %s | %d | %d | %.4f | %+.4f |"
                 % (k, border[k], total, sh,
                    sh - out["border_uniform_baseline"]))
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
    for k in HIST_KEYS:
        L.append("")
        L.append("### %s" % k)
        L.append("")
        if missing[k]:
            L.append("(absent from %d of %d records)" % (missing[k], total))
            L.append("")
        if not hists[k]:
            L.append("_no values_")
            continue
        L.append("| value | count | share |")
        L.append("|---|---|---|")
        for v, c in out["histograms"][k].items():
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
