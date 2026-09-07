#!/usr/bin/env python
"""Independent verifier for a delpi_simple dataset (SPEC.md v1.1 §3, §3b, §5, §6).

Recomputes every instance from scratch with pyref/joint_bfs.py (project
reference physics, no Rust involved) and compares every stored field, replays
the stored move sequence, recomputes the §3b clarity statistics, and checks the
board / split / ordering / count / de-duplication invariants against the
manifest.

    python verify_delpi.py --data-dir DIR [--limit N] [--workers K]
                           [--alt-sample N] [--alt-exclude-b-eq-target]

Prints a JSON summary on stdout and exits nonzero on any mismatch.

Cost (measured 2026-09-07 on a Karolina login node, one process, warm page
cache, ``OMP_NUM_THREADS=1``; ``pyref/joint_bfs.py`` numpy backend):

  60 boards / 480 instances, alt check on every instance (default):
      data/smoke_simple  9.50 CPU-s     data/smoke_multi  9.60 CPU-s
  the same run with ``--alt-sample 1`` (everything else still checked):
      data/smoke_simple  0.35 CPU-s     data/smoke_multi  0.62 CPU-s

So the §3b ``alt_subgoals_dplus1`` recompute costs ~0.019 CPU-s per instance
(dominated by one reverse BFS per target: 8 distinct targets per board), and
everything else together ~0.0007 CPU-s per instance.  Extrapolated to the
20,000-board / 160,000-instance production size (``per_board 8``):

  * alt check ON  : ~3,100 CPU-s = ~52 CPU-min  ->  ~3.3 min wall at 16 workers
  * alt check OFF : ~120 CPU-s                  ->  well under 1 min

Measured end-to-end on the real 160,000-instance v1 sets with ``--alt-sample
200 --workers 8``: simple 29 s wall / 97 CPU-s, multi 40 s wall / 204 CPU-s
(the extra is the deeper d* window in ``analyze``); adding the full alt check
puts both at roughly 4-8 min wall at 16 workers.  That is far below the ~30 min
budget, so the alt check is ON for every instance by default.  ``--alt-sample
N`` is provided anyway for quick passes: it recomputes the value on the first N
instances only, while the field's PRESENCE is still checked on every record.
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

# SPEC §3b: always present in v1.1 records (blind_candidates may be JSON null).
CLARITY_FIELDS = ("alt_subgoals_dplus1", "blind_candidates")

_CAP_KEYS = ("helper_max", "pre_max", "post_min", "post_max", "dmin", "dmax")


def _flatten(obj, out=None, depth=0):
    """Collect scalar leaves of nested dicts under normalized key names.

    First non-None value wins, so a ``null`` CLI argument no longer shadows a
    real value recorded deeper in the manifest.
    """
    if out is None:
        out = {}
    if isinstance(obj, dict) and depth < 4:
        for k, v in obj.items():
            kk = str(k).lstrip("-").replace("-", "_").lower()
            if isinstance(v, dict):
                _flatten(v, out, depth + 1)
            elif kk not in out or out[kk] is None:
                out[kk] = v
    return out


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def caps_from_manifest(man):
    """Resolve the caps the generator must have used, and audit the manifest's
    own ``caps`` block against them (SPEC §6/§7).

    Resolution order per SPEC §7: the tier preset, overridden by an explicit
    CLI flag -- ``manifest['args'][k]`` counts as explicit only when it is not
    null.  The manifest's ``caps`` block is read separately and compared, so a
    block that contradicts the tier is reported instead of silently believed.

    Returns ``(caps, tier, source, flat, problems)``.
    """
    flat = _flatten(man)
    args = man.get("args") if isinstance(man.get("args"), dict) else {}
    declared = man.get("caps") if isinstance(man.get("caps"), dict) else None
    tier = args.get("tier") if isinstance(args.get("tier"), str) else flat.get("tier")
    preset = J.TIERS.get(tier)

    caps, from_args, missing = {}, [], []
    for k in _CAP_KEYS:
        v = args.get(k)
        if _is_int(v):
            caps[k] = v
            from_args.append(k)
        elif preset is not None:
            caps[k] = preset[k]
        else:
            missing.append(k)

    problems = []
    audited = True
    if missing:
        # No usable tier preset: fall back to the declared block / flattened
        # aliases.  The audit below would then be vacuous, so it is skipped.
        audited = False
        for k in missing:
            alt = {"dmin": ("dmin", "d_min", "min_d", "d_star_min"),
                   "dmax": ("dmax", "d_max", "max_d", "d_star_max")}.get(k, (k,))
            got = None
            if declared is not None and _is_int(declared.get(k)):
                got = declared[k]
            else:
                for a in alt:
                    if _is_int(flat.get(a)):
                        got = flat[a]
                        break
            if got is None:
                raise SystemExit(
                    "manifest: cannot resolve cap %r (tier %r unknown and no "
                    "explicit value)" % (k, tier))
            caps[k] = got
        source = "manifest caps/args only (tier %r unknown): %s" % (
            tier, ",".join(missing))
    else:
        source = "tier_preset(%s)" % tier
        if from_args:
            source += " + args override for " + ",".join(from_args)

    if declared is None:
        problems.append({"field": "manifest_caps_missing", "env_id": None,
                         "expected": "a 'caps' block (SPEC §6)",
                         "got": "absent"})
    elif audited:
        for k in _CAP_KEYS:
            if k not in declared:
                problems.append({"field": "manifest_caps_missing", "env_id": None,
                                 "expected": "caps.%s = %r" % (k, caps[k]),
                                 "got": "absent"})
            elif declared[k] != caps[k]:
                problems.append({"field": "manifest_caps_mismatch",
                                 "env_id": None, "expected": {k: caps[k]},
                                 "got": {k: declared[k]}})

    caps["max_depth"] = caps["dmax"]
    return caps, tier, source, flat, problems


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


def _init(caps, n, excl):
    _W["caps"] = caps
    _W["n"] = n
    _W["excl"] = excl


def _check_group(task):
    """Worker: recompute + replay every instance of one board, and recompute the
    SPEC §3b clarity statistics (joint table built once per board, reverse BFS
    cached per target)."""
    env_id, grid_data, insts, alt_flags = task
    caps, n, excl = _W["caps"], _W["n"], _W["excl"]
    board = J.make_board(grid_data, n)
    problems = []
    jt = None
    dgoal_cache = {}
    n_alt_checked = 0

    def bad(field, rec, expected, got):
        problems.append({"field": field, "env_id": env_id,
                         "robots": rec.get("robots"), "target": rec.get("target"),
                         "expected": expected, "got": got})

    for rec, want_alt in zip(insts, alt_flags):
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

        # ---- SPEC §3b: blind_candidates (cheap: wall-only ray table).
        # The very function the baselines use, so verifier and baseline cannot
        # drift apart; returns None on a tier with pre_max > 0 (JSON null).
        exp_blind = J.blind_candidates(board, p1, tgt, caps=caps, n=n)
        if "blind_candidates" not in rec:
            bad("blind_candidates", rec, exp_blind, "<field missing>")
        elif rec["blind_candidates"] != exp_blind:
            bad("blind_candidates", rec, exp_blind, rec["blind_candidates"])

        # ---- SPEC §3b: alt_subgoals_dplus1 (joint table + reverse BFS)
        have_alt = "alt_subgoals_dplus1" in rec
        if not have_alt:
            bad("alt_subgoals_dplus1", rec, "<int>", "<field missing>")
        if want_alt:
            if jt is None:
                jt = J.joint_table(board)
            tid = J.cid(tgt, n)
            dg = dgoal_cache.get(tid)
            if dg is None:
                dg = dgoal_cache[tid] = J.d_goal_table(jt, tid, n)
            exp_alt = J.alt_subgoals_dplus1(
                board, p1, p2, tgt, r["d_star"], r["B_id"], r["S_id"],
                table=jt, dgoal=dg, n=n, exclude_b_eq_target=excl)
            n_alt_checked += 1
            if have_alt and rec["alt_subgoals_dplus1"] != exp_alt:
                bad("alt_subgoals_dplus1", rec, exp_alt,
                    rec["alt_subgoals_dplus1"])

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
    return env_id, len(insts), n_alt_checked, problems


def _parse_split_ranges(split_arg, problems):
    """``train=0-49,val=50-54`` -> {env_id: split name}; overlaps are problems."""
    seen = {}
    if not isinstance(split_arg, str) or "=" not in split_arg:
        problems.append({"field": "split_ranges_unknown", "env_id": None,
                         "expected": "manifest args.split like "
                                     "'train=0-17999,val=...' (SPEC §6)",
                         "got": split_arg})
        return None
    for part in split_arg.split(","):
        if "=" not in part:
            continue
        name, rng = part.split("=", 1)
        lo, hi = (rng.split("-") + [rng])[:2]
        try:
            lo, hi = int(lo), int(hi)
        except ValueError:
            problems.append({"field": "split_ranges_unknown", "env_id": None,
                             "expected": "name=lo-hi", "got": part})
            return None
        for i in range(lo, hi + 1):
            if i in seen and seen[i] != name:
                problems.append({"field": "split_ranges_overlap", "env_id": i,
                                 "expected": "disjoint", "got": [seen[i], name]})
            seen[i] = name
    return seen


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="check only the first N instances (0 = all); the "
                         "manifest instance-count cross-checks are skipped")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--alt-sample", type=int, default=0,
                    help="recompute alt_subgoals_dplus1 on only the first N "
                         "instances (0 = all; the field's PRESENCE is still "
                         "checked on every record)")
    ap.add_argument("--alt-exclude-b-eq-target", action="store_true",
                    help="count alternative dependent pairs with B' == T as "
                         "no alternative (see joint_bfs.alt_subgoal_pairs: "
                         "SPEC §3b does not ask for this filter)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    d = args.data_dir
    t0 = time.time()
    with open(os.path.join(d, "manifest.json")) as fh:
        man = json.load(fh)
    caps, tier, cap_source, flat, problems = caps_from_manifest(man)
    n = int(flat.get("n", 16))
    walls = flat.get("walls")
    per_board = flat.get("per_board")
    walls = int(walls) if _is_int(walls) else None
    per_board = int(per_board) if _is_int(per_board) else None
    if walls is None:
        problems.append({"field": "walls_expected_unknown", "env_id": None,
                         "expected": "manifest args.walls (an int)",
                         "got": flat.get("walls")})

    # ------------------------------------------------------------- boards
    intern = {}
    boards, board_split = {}, {}
    dup_env = []
    prev_env = None
    with open(os.path.join(d, "boards.jsonl")) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            b = json.loads(line)
            e = b["env_id"]
            if prev_env is not None and not e > prev_env:
                problems.append({"field": "boards_out_of_order", "env_id": e,
                                 "expected": "> %r (SPEC §6: env_id order)"
                                             % prev_env, "got": e})
            prev_env = e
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

    # ------------------------------------- split ranges declared in the manifest
    seen = _parse_split_ranges(flat.get("split"), problems)
    if seen is not None:
        for e in sorted(boards):
            exp = seen.get(e)
            if exp is None:
                problems.append({"field": "split_range_mismatch", "env_id": e,
                                 "expected": "env_id inside a declared --split "
                                             "range (SPEC §6)",
                                 "got": board_split.get(e)})
            elif exp != board_split.get(e):
                problems.append({"field": "split_range_mismatch", "env_id": e,
                                 "expected": exp, "got": board_split.get(e)})

    # ---------------------------------------------------------- instances
    insts = []
    prev_key = None
    with open(os.path.join(d, "instances.jsonl")) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            try:
                key = (rec["env_id"], rec["target"][1] * n + rec["target"][0])
            except Exception:
                key = None
            if key is not None:
                if prev_key is not None and not key > prev_key:
                    problems.append(
                        {"field": "instances_out_of_order",
                         "env_id": rec.get("env_id"),
                         "expected": "> %r (SPEC §6: (env_id, target id) order)"
                                     % (prev_key,), "got": key})
                prev_key = key
            insts.append(rec)
            if args.limit and len(insts) >= args.limit:
                break
    n_total = len(insts)
    if n_total == 0:
        problems.append({"field": "no_instances", "env_id": None,
                         "expected": ">= 1 instance", "got": 0})

    per_env = defaultdict(list)
    seen_key, seen_target = set(), defaultdict(set)
    split_envs = defaultdict(set)
    mark_keys = Counter()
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
        if seen is not None:
            exp = seen.get(e)
            if exp is not None and rec.get("split") != exp:
                problems.append({"field": "record_split_range_mismatch",
                                 "env_id": e, "expected": exp,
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
        if isinstance(rec.get("cot"), list):
            mark_keys[(tuple(map(tuple, rec["robots"])), t,
                       tuple(rec["cot"]))] += 1
        per_env[e].append(rec)

    names = sorted(split_envs, key=str)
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

    # ------------------------------------------- manifest count cross-checks
    boards_total = man.get("boards_total")
    if _is_int(boards_total) and boards_total != len(boards):
        problems.append({"field": "boards_total_mismatch", "env_id": None,
                         "expected": boards_total, "got": len(boards)})
    inst_total = man.get("instances_total")
    if not args.limit and _is_int(inst_total) and inst_total != n_total:
        problems.append({"field": "instances_total_mismatch", "env_id": None,
                         "expected": inst_total, "got": n_total})
    bps = Counter(board_split.values())
    ips = Counter(r.get("split") for r in insts)
    declared_splits = man.get("splits")
    if isinstance(declared_splits, list):
        dnames = set()
        for sp in declared_splits:
            if not isinstance(sp, dict):
                continue
            nm = sp.get("name")
            dnames.add(nm)
            if _is_int(sp.get("boards")) and sp["boards"] != bps.get(nm, 0):
                problems.append({"field": "split_boards_mismatch",
                                 "env_id": None, "expected": {nm: sp["boards"]},
                                 "got": {nm: bps.get(nm, 0)}})
            if not args.limit and _is_int(sp.get("instances")) \
                    and sp["instances"] != ips.get(nm, 0):
                problems.append({"field": "split_instances_mismatch",
                                 "env_id": None,
                                 "expected": {nm: sp["instances"]},
                                 "got": {nm: ips.get(nm, 0)}})
        for nm in sorted(set(bps) | set(ips), key=str):
            if nm not in dnames:
                problems.append({"field": "undeclared_split", "env_id": None,
                                 "expected": "one of %s" % sorted(dnames, key=str),
                                 "got": nm})

    # ------------------------------------------- global de-duplication (SPEC §5)
    margs = man.get("args") if isinstance(man.get("args"), dict) else {}
    if "no_dedup_marks" in margs:
        dedup_on = not bool(margs["no_dedup_marks"])
    else:
        dedup_on = None
    dup_marks = {k: c for k, c in mark_keys.items() if c > 1}
    if dedup_on and not args.limit:
        for k in sorted(dup_marks, key=str)[:50]:
            problems.append({"field": "dedup_violation", "env_id": None,
                             "expected": "unique (robots, target, cot) with "
                                         "dedup on (SPEC §5)",
                             "got": {"robots": [list(x) for x in k[0]],
                                     "target": list(k[1]),
                                     "cot": list(k[2]), "count": dup_marks[k]}})

    # ------------------------------------------------------- per-board recompute
    if args.alt_sample and args.alt_sample > 0:
        alt_budget = args.alt_sample
    else:
        alt_budget = None
    alt_flag = {}
    for idx, rec in enumerate(insts):
        alt_flag[id(rec)] = alt_budget is None or idx < alt_budget

    tasks = [(e, boards[e], lst, [alt_flag[id(r)] for r in lst])
             for e, lst in sorted(per_env.items())]
    checked = 0
    alt_checked = 0
    workers = max(1, args.workers)
    if workers > 1 and len(tasks) > 1:
        with mp.Pool(workers, initializer=_init,
                     initargs=(caps, n, args.alt_exclude_b_eq_target)) as pool:
            for _e, k, ka, probs in pool.imap_unordered(_check_group, tasks,
                                                        chunksize=4):
                checked += k
                alt_checked += ka
                problems.extend(probs)
    else:
        _init(caps, n, args.alt_exclude_b_eq_target)
        for task in tasks:
            _e, k, ka, probs = _check_group(task)
            checked += k
            alt_checked += ka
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
        "boards_per_split": dict(bps),
        "manifest_boards_total": boards_total,
        "n_instances_total": n_total,
        "manifest_instances_total": inst_total,
        "n_instances_checked": checked,
        "n_alt_subgoals_checked": alt_checked,
        "alt_sample": args.alt_sample or "all",
        "alt_exclude_b_eq_target": bool(args.alt_exclude_b_eq_target),
        "instances_per_split": {str(k): v for k, v in sorted(
            ips.items(), key=lambda kv: str(kv[0]))},
        "instances_per_board_mean": (round(checked / len(per_env), 4)
                                     if per_env else 0),
        "instances_per_board_max": (max(len(v) for v in per_env.values())
                                    if per_env else 0),
        "dedup_enabled": dedup_on,
        "manifest_dedup_dropped": man.get("dedup_dropped"),
        "manifest_boards_below_per_board": man.get("boards_below_per_board"),
        "duplicate_mark_key_groups": len(dup_marks),
        "duplicate_mark_key_instances": sum(dup_marks.values()),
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
