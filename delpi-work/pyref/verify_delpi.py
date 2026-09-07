#!/usr/bin/env python
"""Independent verifier for a delpi_simple dataset (SPEC.md §3, §5, §6).

Recomputes every instance from scratch with pyref/joint_bfs.py (project
reference physics, no Rust involved) and compares every stored field, replays
the stored move sequence, and checks the board/split/duplication invariants.

    python verify_delpi.py --data-dir DIR [--limit N] [--workers K]

Prints a JSON summary on stdout and exits nonzero on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_bfs as J  # noqa: E402

FIELDS = ("d_star", "bottleneck", "support", "dep_dir", "helper_slides",
          "mover_pre", "mover_post", "n_optimal_paths", "cot", "moves")

_CAP_KEYS = ("helper_max", "pre_max", "post_min", "post_max", "dmin", "dmax")


def _flatten(obj, out=None, depth=0):
    """Collect scalar leaves of nested dicts under normalized key names."""
    if out is None:
        out = {}
    if isinstance(obj, dict) and depth < 4:
        for k, v in obj.items():
            kk = str(k).lstrip("-").replace("-", "_").lower()
            if isinstance(v, dict):
                _flatten(v, out, depth + 1)
            elif kk not in out:
                out[kk] = v
    return out


def caps_from_manifest(man):
    """Resolve the tier caps from a manifest, tolerating key-name variants."""
    flat = _flatten(man)
    caps, missing = {}, []
    for k in _CAP_KEYS:
        alt = {"dmin": ("dmin", "d_min", "min_d", "d_star_min"),
               "dmax": ("dmax", "d_max", "max_d", "d_star_max")}.get(k, (k,))
        for a in alt:
            if a in flat and isinstance(flat[a], int):
                caps[k] = flat[a]
                break
        else:
            missing.append(k)
    tier = flat.get("tier")
    source = "manifest"
    if missing:
        if tier in J.TIERS:
            for k in missing:
                caps[k] = J.TIERS[tier][k]
            source = "manifest+tier_preset(%s) for %s" % (tier, ",".join(missing))
        else:
            raise SystemExit("manifest: cannot resolve caps %s and no known tier"
                             % missing)
    caps["max_depth"] = caps["dmax"]
    return caps, tier, source, flat


def check_board(env_id, grid_data, n, walls_expected):
    """Return a list of (field, detail) problems for one board (SPEC §2/§6)."""
    bad = []
    if len(grid_data) != n * n:
        bad.append(("board_len", "%d cells, want %d" % (len(grid_data), n * n)))
        return bad
    interior = 0
    for i, cell in enumerate(grid_data):
        x, y = i % n, i // n
        if not isinstance(cell, str):
            bad.append(("board_cell_string", "cell %d not a string" % i))
            continue
        if any(c not in "ENSW" for c in cell) or len(set(cell)) != len(cell) \
                or list(cell) != sorted(cell):
            bad.append(("board_cell_string", "cell %d = %r" % (i, cell)))
        need = ""
        if y == 0:
            need += "N"
        if y == n - 1:
            need += "S"
        if x == 0:
            need += "W"
        if x == n - 1:
            need += "E"
        for c in need:
            if c not in cell:
                bad.append(("board_border", "cell (%d,%d) missing %s" % (x, y, c)))
        if "E" in cell and x < n - 1:
            interior += 1
            if "W" not in grid_data[i + 1]:
                bad.append(("board_mirror", "E on (%d,%d) without W on (%d,%d)"
                            % (x, y, x + 1, y)))
        if "W" in cell and x > 0 and "E" not in grid_data[i - 1]:
            bad.append(("board_mirror", "W on (%d,%d) without E on (%d,%d)"
                        % (x, y, x - 1, y)))
        if "S" in cell and y < n - 1:
            interior += 1
            if "N" not in grid_data[i + n]:
                bad.append(("board_mirror", "S on (%d,%d) without N on (%d,%d)"
                            % (x, y, x, y + 1)))
        if "N" in cell and y > 0 and "S" not in grid_data[i - n]:
            bad.append(("board_mirror", "N on (%d,%d) without S on (%d,%d)"
                        % (x, y, x, y - 1)))
    if walls_expected is not None and interior != walls_expected:
        bad.append(("board_walls_count", "%d interior segments, manifest says %d"
                    % (interior, walls_expected)))
    return bad


_W = {}


def _init(caps, n):
    _W["caps"] = caps
    _W["n"] = n


def _check_group(task):
    """Worker: recompute + replay every instance of one board."""
    env_id, grid_data, insts = task
    caps, n = _W["caps"], _W["n"]
    board = J.make_board(grid_data, n)
    problems = []

    def bad(field, rec, expected, got):
        problems.append({"field": field, "env_id": env_id,
                         "robots": rec.get("robots"), "target": rec.get("target"),
                         "expected": expected, "got": got})

    for rec in insts:
        try:
            p1 = tuple(rec["robots"][0])
            p2 = tuple(rec["robots"][1])
            tgt = tuple(rec["target"])
        except Exception as exc:
            bad("record_shape", rec, "robots/target", repr(exc))
            continue
        for name, c in (("mover", p1), ("helper", p2), ("target", tgt)):
            if not (0 <= c[0] < n and 0 <= c[1] < n):
                bad("cell_range", rec, name, list(c))
        if len({p1, p2, tgt}) != 3:
            bad("distinct_cells", rec, "p1,p2,T pairwise distinct", [p1, p2, tgt])
            continue
        try:
            r = J.analyze(grid_data, p1, p2, tgt, caps, board=board, n=n)
        except Exception as exc:  # pragma: no cover
            bad("analyze_exception", rec, "no exception", repr(exc))
            continue
        if not r["accepted"]:
            bad("accepted", rec, True, {"accepted": False, "failed": r["failed"],
                                        "d_star": r["d_star"]})
            continue
        got = {
            "d_star": r["d_star"],
            "bottleneck": list(r["bottleneck"]),
            "support": list(r["support"]),
            "dep_dir": r["dep_dir"],
            "helper_slides": r["helper_slides"],
            "mover_pre": r["mover_pre"],
            "mover_post": r["mover_post"],
            "n_optimal_paths": r["n_optimal_paths"],
            "cot": r["cot"],
            "moves": r["moves"],
        }
        for f in FIELDS:
            if f not in rec:
                bad(f, rec, got[f], "<field missing>")
            elif rec[f] != got[f]:
                bad(f, rec, got[f], rec[f])
        # ---- replay of the stored moves
        mv = rec.get("moves")
        if not isinstance(mv, list):
            continue
        try:
            steps = J.replay(grid_data, (p1, p2), mv, board=board, n=n)
        except Exception as exc:
            bad("replay_illegal", rec, "legal moves", repr(exc))
            continue
        if len(steps) != rec.get("d_star"):
            bad("replay_length", rec, rec.get("d_star"), len(steps))
        if steps and steps[-1][0][0] != tgt:
            bad("replay_target", rec, list(tgt), list(steps[-1][0][0]))
        deps = [(i, s) for i, s in enumerate(steps) if s[1]]
        if len(deps) != 1:
            bad("replay_one_robot_stop", rec, 1, len(deps))
        else:
            i, s = deps[0]
            if mv[i][0] != 0:
                bad("replay_dep_slot", rec, 0, mv[i][0])
            if list(s[2]) != rec.get("bottleneck"):
                bad("replay_bottleneck", rec, rec.get("bottleneck"), list(s[2]))
            if list(s[3]) != rec.get("support"):
                bad("replay_support", rec, rec.get("support"), list(s[3]))
            if list(s[0][1]) != rec.get("support"):
                bad("replay_helper_at_support", rec, rec.get("support"),
                    list(s[0][1]))
            if mv[i][1] != rec.get("dep_dir"):
                bad("replay_dep_dir", rec, rec.get("dep_dir"), mv[i][1])
    return env_id, len(insts), problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="check only the first N instances (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    d = args.data_dir
    t0 = time.time()
    with open(os.path.join(d, "manifest.json")) as fh:
        man = json.load(fh)
    caps, tier, cap_source, flat = caps_from_manifest(man)
    n = int(flat.get("n", 16))
    walls = flat.get("walls")
    per_board = flat.get("per_board")
    walls = int(walls) if isinstance(walls, int) else None
    per_board = int(per_board) if isinstance(per_board, int) else None

    problems = []
    intern = {}
    boards, board_split = {}, {}
    dup_env = []
    with open(os.path.join(d, "boards.jsonl")) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            b = json.loads(line)
            e = b["env_id"]
            if e in boards:
                dup_env.append(e)
                continue
            gd = [intern.setdefault(c, c) for c in b["grid_data"]]
            boards[e] = gd
            board_split[e] = b.get("split")
            if b.get("n", n) != n:
                problems.append({"field": "board_n", "env_id": e,
                                 "expected": n, "got": b.get("n")})
            for f, detail in check_board(e, gd, n, walls):
                problems.append({"field": f, "env_id": e, "expected": "ok",
                                 "got": detail})
    for e in dup_env:
        problems.append({"field": "duplicate_env_id", "env_id": e,
                         "expected": "unique", "got": "repeated"})

    # split ranges from the manifest (if present) must be disjoint
    split_arg = flat.get("split")
    if isinstance(split_arg, str):
        seen = {}
        for part in split_arg.split(","):
            if "=" not in part:
                continue
            name, rng = part.split("=", 1)
            lo, hi = (rng.split("-") + [rng])[:2]
            for i in range(int(lo), int(hi) + 1):
                if i in seen and seen[i] != name:
                    problems.append({"field": "split_ranges_overlap",
                                     "env_id": i, "expected": "disjoint",
                                     "got": [seen[i], name]})
                seen[i] = name

    insts = []
    with open(os.path.join(d, "instances.jsonl")) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            insts.append(json.loads(line))
            if args.limit and len(insts) >= args.limit:
                break
    n_total = len(insts)

    per_env = defaultdict(list)
    seen_key, seen_target = set(), defaultdict(set)
    split_envs = defaultdict(set)
    for rec in insts:
        e = rec.get("env_id")
        if e not in boards:
            problems.append({"field": "unknown_env_id", "env_id": e,
                             "expected": "in boards.jsonl", "got": "missing"})
            continue
        if rec.get("split") != board_split.get(e):
            problems.append({"field": "split_mismatch", "env_id": e,
                             "expected": board_split.get(e),
                             "got": rec.get("split")})
        split_envs[rec.get("split")].add(e)
        key = (e, tuple(map(tuple, rec["robots"])), tuple(rec["target"]))
        if key in seen_key:
            problems.append({"field": "duplicate_instance", "env_id": e,
                             "expected": "unique (env_id, robots, target)",
                             "got": [rec["robots"], rec["target"]]})
        seen_key.add(key)
        t = tuple(rec["target"])
        if t in seen_target[e]:
            problems.append({"field": "duplicate_target_on_board", "env_id": e,
                             "expected": "distinct target per board",
                             "got": list(t)})
        seen_target[e].add(t)
        if tuple(rec["robots"][1]) == t:
            problems.append({"field": "helper_on_target", "env_id": e,
                             "expected": "p2 != T", "got": list(t)})
        per_env[e].append(rec)
    names = sorted(split_envs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = split_envs[names[i]] & split_envs[names[j]]
            for e in sorted(common)[:5]:
                problems.append({"field": "split_leakage", "env_id": e,
                                 "expected": "disjoint boards",
                                 "got": [names[i], names[j]]})
    if per_board is not None:
        for e, lst in per_env.items():
            if len(lst) > per_board:
                problems.append({"field": "per_board_exceeded", "env_id": e,
                                 "expected": "<= %d" % per_board,
                                 "got": len(lst)})

    tasks = [(e, boards[e], lst) for e, lst in sorted(per_env.items())]
    checked = 0
    workers = max(1, args.workers)
    if workers > 1 and len(tasks) > 1:
        with mp.Pool(workers, initializer=_init, initargs=(caps, n)) as pool:
            for _e, k, probs in pool.imap_unordered(_check_group, tasks,
                                                    chunksize=4):
                checked += k
                problems.extend(probs)
    else:
        _init(caps, n)
        for task in tasks:
            _e, k, probs = _check_group(task)
            checked += k
            problems.extend(probs)

    by_field = {}
    for p in problems:
        f = p["field"]
        e = by_field.setdefault(f, {"count": 0, "examples": []})
        e["count"] += 1
        if len(e["examples"]) < args.examples:
            e["examples"].append(p)
    summary = {
        "data_dir": os.path.abspath(d),
        "tier": tier,
        "caps": caps,
        "caps_source": cap_source,
        "n": n,
        "walls_expected": walls,
        "per_board": per_board,
        "n_boards": len(boards),
        "boards_per_split": dict(Counter(board_split.values())),
        "n_instances_total": n_total,
        "n_instances_checked": checked,
        "instances_per_split": dict(Counter(r.get("split") for r in insts)),
        "instances_per_board_mean": (round(checked / len(per_env), 4)
                                     if per_env else 0),
        "instances_per_board_max": (max(len(v) for v in per_env.values())
                                    if per_env else 0),
        "n_problems": len(problems),
        "mismatches": by_field,
        "ok": not problems,
        "wall_clock_s": round(time.time() - t0, 2),
    }
    txt = json.dumps(summary, indent=2, sort_keys=False)
    print(txt)
    if args.json_out:
        tmp = args.json_out + ".tmp"
        with open(tmp, "w") as fh:
            fh.write(txt + "\n")
        os.replace(tmp, args.json_out)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
