#!/usr/bin/env python
"""Unit tests for the pyref delpi reference.  No pytest:

    python test_pyref.py            # run the tests
    python test_pyref.py --bench    # + time analyze() on env_1000

Covers: slide_o1 against the project's reference simulate.slide, the SPEC §1
worked example, the four rejection cases (B == T, helper bounce, two (B, S)
pairs, helper-free optimum), replay consistency, and a cross-check of d_star
against the existing Rust move oracle (`datagen run` / forward_instance) on 200
random 2-robot instances of env_1000.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import joint_bfs as J  # noqa: E402
from simulate import DIRECTIONS, slide as ref_slide, wall_sets  # noqa: E402

SV = "/scratch/project/open-37-42/petrhyner/MCTS_evolution/supervised_valuenet"
DATAGEN = os.environ.get(
    "DELPI_DATAGEN", os.path.join(SV, "rust_datagen/target/release/datagen"))
ENV_PKL = os.path.join(SV, "environments/env_1000.pkl")

MIRROR = {"E": ("W", 1, 0), "W": ("E", -1, 0),
          "S": ("N", 0, 1), "N": ("S", 0, -1)}


def make_grid(segments, n=16):
    """Border-only board plus the given interior wall segments (mirrored)."""
    cells = [set() for _ in range(n * n)]
    for x in range(n):
        cells[x].add("N")
        cells[(n - 1) * n + x].add("S")
    for y in range(n):
        cells[y * n].add("W")
        cells[y * n + n - 1].add("E")
    for (x, y, d) in segments:
        cells[y * n + x].add(d)
        m, dx, dy = MIRROR[d]
        cells[(y + dy) * n + (x + dx)].add(m)
    return ["".join(sorted(c)) for c in cells]


# The SPEC §1 board: border + 'E' on (7,8)/'W' on (8,8) and 'W' on (2,9)/'E' on
# (1,9).  Checked below: the bare board already yields the documented unique
# optimum, so no extra walls were needed.
SPEC_SEGMENTS = [(7, 8, "E"), (2, 9, "W")]


def _grid_spec():
    return make_grid(SPEC_SEGMENTS)


# ----------------------------------------------------------------- tests

def test_grid_construction():
    gd = _grid_spec()
    assert len(gd) == 256
    assert gd[8 * 16 + 7] == "E" and gd[8 * 16 + 8] == "W"
    assert gd[9 * 16 + 2] == "W" and gd[9 * 16 + 1] == "E"
    assert gd[0] == "NW" and gd[15] == "EN" and gd[255] == "ES"
    interior = sum(1 for i, c in enumerate(gd)
                   if ("E" in c and i % 16 < 15)) + \
        sum(1 for i, c in enumerate(gd) if ("S" in c and i // 16 < 15))
    assert interior == 2, interior


def test_slide_o1_matches_reference():
    """slide_o1 (ray table) == simulate.slide (cell-by-cell) with one blocker."""
    rng = random.Random(20260907)
    grids = [_grid_spec(),
             make_grid([(rng.randrange(15), rng.randrange(16), "E")
                        for _ in range(30)] +
                       [(rng.randrange(16), rng.randrange(15), "S")
                        for _ in range(30)])]
    if os.path.exists(ENV_PKL):
        grids.append(_load_env(1000))
    checked = 0
    for gd in grids:
        wr, wd = wall_sets(gd, 16)
        R = J.rays((wr, wd), 16)
        for _ in range(4000):
            pos = rng.randrange(256)
            other = rng.randrange(256)
            if other == pos:
                continue
            d = rng.randrange(4)
            got, by_robot = J.slide_o1(R, pos, d, other)
            ref = ref_slide(J.xy(pos), DIRECTIONS[d], {J.xy(other)}, wr, wd, 16)
            assert J.xy(got) == ref, (J.xy(pos), DIRECTIONS[d], J.xy(other),
                                      J.xy(got), ref)
            free = ref_slide(J.xy(pos), DIRECTIONS[d], set(), wr, wd, 16)
            assert by_robot == (ref != free), (pos, d, other, by_robot)
            assert J.xy(R.stop[d][pos]) == free
            checked += 1
    assert checked > 8000, checked


def test_worked_example():
    """SPEC §1 example: accepted in tier simple with the documented fields."""
    gd = _grid_spec()
    r = J.analyze(gd, (2, 5), (13, 9), (7, 8), "simple")
    assert r["accepted"] is True, r["failed"]
    assert r["failed"] == []
    assert r["d_star"] == 3
    assert r["bottleneck"] == (2, 8)
    assert r["support"] == (2, 9)
    assert r["dep_dir"] == 1
    assert r["helper_slides"] == 1
    assert r["mover_pre"] == 0
    assert r["mover_post"] == 1
    assert r["n_optimal_paths"] == 1, r["n_optimal_paths"]
    assert r["moves"] == [[1, 2], [0, 1], [0, 3]], r["moves"]
    assert r["cot"] == [82, 135, 157, 146, 82, 130], r["cot"]
    # the bare board already has a unique optimal sequence: no extra walls
    assert r["n_dag_nodes"] == 4 and r["n_goal_states"] == 1


def test_worked_example_replay():
    gd = _grid_spec()
    steps = J.replay(gd, ((2, 5), (13, 9)), [[1, 2], [0, 1], [0, 3]])
    assert [s[0] for s in steps] == [((2, 5), (2, 9)), ((2, 8), (2, 9)),
                                     ((7, 8), (2, 9))], steps
    assert [s[1] for s in steps] == [False, True, False]
    assert steps[1][2] == (2, 8) and steps[1][3] == (2, 9)
    # an illegal (zero displacement) move is rejected
    try:
        J.replay(gd, ((2, 5), (13, 9)), [[0, 2], [0, 2]])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on a zero-displacement move")


def test_reject_bottleneck_equals_target():
    """Same board, T moved onto the bottleneck: rejected by c5 (and c8)."""
    gd = _grid_spec()
    r = J.analyze(gd, (2, 5), (13, 9), (2, 8), dict(J.TIERS["simple"],
                                                    max_depth=6))
    assert r["d_star"] == 2
    assert r["bottleneck"] == (2, 8) and r["support"] == (2, 9)
    assert r["mover_post"] == 0
    assert r["accepted"] is False
    assert "c5_bottleneck_ne_target" in r["failed"], r["failed"]


def test_reject_helper_free():
    """The mover reaches T alone: no M_dep edge at all -> c1 and c3."""
    gd = _grid_spec()
    r = J.analyze(gd, (2, 5), (13, 9), (15, 15), dict(J.TIERS["simple"],
                                                      max_depth=6))
    assert r["d_star"] == 2 and r["n_dep_pairs"] == 0
    assert r["accepted"] is False
    assert "c1_exactly_one_dep" in r["failed"], r["failed"]
    assert "c3_unique_bottleneck" in r["failed"], r["failed"]
    assert r["moves"] == [[0, 1], [0, 3]], r["moves"]


def test_reject_helper_bounce():
    """An optimal path stops the helper against the mover -> c2."""
    gd = _grid_spec()
    r = J.analyze(gd, (12, 8), (1, 4), (3, 0), dict(J.TIERS["multi"],
                                                    max_depth=8))
    assert r["d_star"] == 8, r["d_star"]
    assert r["helper_bounce"] is True
    assert r["accepted"] is False
    assert "c2_no_helper_bounce" in r["failed"], r["failed"]


def test_reject_two_bottleneck_support_pairs():
    """Two distinct (B, S) pairs among the optimal edges -> c3."""
    gd = _grid_spec()
    r = J.analyze(gd, (13, 1), (5, 15), (6, 0), J.TIERS["simple"])
    assert r["d_star"] == 3
    assert r["n_dep_pairs"] == 2, r["n_dep_pairs"]
    assert r["bottleneck"] is None and r["support"] is None
    assert r["accepted"] is False
    assert "c3_unique_bottleneck" in r["failed"], r["failed"]


def test_reject_support_is_helper_start():
    """S == p2 (the helper never moves) -> c4."""
    gd = _grid_spec()
    # helper parked at (2,9); the mover's only 2-move route stops on it
    r = J.analyze(gd, (2, 5), (2, 9), (7, 8), dict(J.TIERS["simple"],
                                                   max_depth=6))
    assert r["d_star"] == 2, r["d_star"]
    assert r["support"] == (2, 9) and r["bottleneck"] == (2, 8)
    assert r["accepted"] is False
    assert "c4_helper_moves" in r["failed"], r["failed"]


def test_replay_consistency_on_accepted():
    """Every accepted instance replays to SPEC: d* moves, one robot stop at B
    with H on S, mover on T at the end."""
    gd = _load_env(1000) if os.path.exists(ENV_PKL) else _grid_spec()
    board = J.make_board(gd)
    rng = random.Random(4242)
    caps = J.TIERS["simple"]
    n_ok = 0
    tried = 0
    while n_ok < 25 and tried < 200000:
        tried += 1
        a, b, t = rng.sample(range(256), 3)
        r = J.analyze(gd, a, b, t, caps, board=board)
        if not r["accepted"]:
            continue
        n_ok += 1
        steps = J.replay(gd, (J.xy(a), J.xy(b)), r["moves"], board=board)
        assert len(steps) == r["d_star"]
        assert steps[-1][0][0] == J.xy(t)
        deps = [(i, s) for i, s in enumerate(steps) if s[1]]
        assert len(deps) == 1, deps
        i, s = deps[0]
        assert r["moves"][i][0] == 0
        assert r["moves"][i][1] == r["dep_dir"]
        assert s[2] == r["bottleneck"] and s[3] == r["support"]
        assert s[0][1] == r["support"]
        assert r["cot"] == [a, t, b, J.cid(r["support"]), a,
                            J.cid(r["bottleneck"])]
    assert n_ok == 25, (n_ok, tried)


def _brute_force_paths(R, a0, b0, t, dmax):
    """Every optimal move sequence, enumerated explicitly (no DAG, no DP).

    Returns (d_star, per-path (dep, h, pre, post, hafter) tuples, {(B, S, dir)},
    helper_bounce) or None when the target is not reachable within dmax.
    """
    from collections import deque
    start = (a0, b0)
    dist = {start: 0}
    q = deque([start])
    d_star = None
    while q:
        s = q.popleft()
        d = dist[s]
        if s[0] == t:
            d_star = d
            break
        if d >= dmax:
            continue
        for slot in (0, 1):
            for dirn in range(4):
                np_, _br = J.slide_o1(R, s[slot], dirn, s[1 - slot])
                if np_ == s[slot]:
                    continue
                ns = (np_, s[1]) if slot == 0 else (s[0], np_)
                if ns not in dist:
                    dist[ns] = d + 1
                    q.append(ns)
    if d_star is None:
        return None
    stats, pairs, bounce = [], set(), False
    seq = []

    def dfs(s):
        nonlocal bounce
        if len(seq) == d_star:
            if s[0] != t:
                return
            dep = h = pre = post = hafter = 0
            for (slot, dirn, br, ns) in seq:
                if slot == 1:
                    h += 1
                    if br:
                        bounce = True
                    if dep >= 1:
                        hafter += 1
                elif br:
                    dep += 1
                    b = ns[0]
                    pairs.add((b, b + R.step[dirn], dirn))
                elif dep == 0:
                    pre += 1
                else:
                    post += 1
            stats.append((dep, h, pre, post, hafter))
            return
        if s[0] == t:
            return
        for slot in (0, 1):
            for dirn in range(4):
                np_, br = J.slide_o1(R, s[slot], dirn, s[1 - slot])
                if np_ == s[slot]:
                    continue
                ns = (np_, s[1]) if slot == 0 else (s[0], np_)
                seq.append((slot, dirn, br, ns))
                dfs(ns)
                seq.pop()
    dfs(start)
    return d_star, stats, pairs, bounce


def test_dp_matches_brute_force_enumeration():
    """The layered DP must reproduce what explicit enumeration of every optimal
    sequence says, on 200 reachable instances with d* <= 4."""
    grids = [_grid_spec()]
    if os.path.exists(ENV_PKL):
        grids.append(_load_env(1000))
    caps = dict(J.TIERS["multi"], dmin=1, dmax=4, max_depth=4)
    rng = random.Random(99)
    n_cmp = 0
    for gd in grids:
        R = J.make_board(gd)
        tried = 0
        want = n_cmp + 100
        while n_cmp < want and tried < 200000:
            tried += 1
            a, b, t = rng.sample(range(256), 3)
            r = J.analyze(gd, a, b, t, caps, board=R)
            if r["d_star"] is None:
                continue
            bf = _brute_force_paths(R, a, b, t, 4)
            n_cmp += 1
            d_star, stats, pairs, bounce = bf
            hs = [s[1] for s in stats]
            ps = [s[2] for s in stats]
            qs = [s[3] for s in stats]
            has = [s[4] for s in stats]
            ds = [s[0] for s in stats]
            ctx = (J.xy(a), J.xy(b), J.xy(t))
            assert d_star == r["d_star"], ctx
            assert len(stats) == r["n_optimal_paths"], (ctx, len(stats),
                                                        r["n_optimal_paths"])
            assert len(pairs) == r["n_dep_pairs"], ctx
            assert bounce == r["helper_bounce"], ctx
            assert (min(hs), max(hs)) == (r["helper_slides"],
                                          r["helper_slides_max"]), ctx
            assert (min(ps), max(ps)) == (r["mover_pre"], r["mover_pre_max"]), ctx
            assert (min(qs), max(qs)) == (r["mover_post"], r["mover_post_max"]), ctx
            assert max(has) == r["helper_after_dep_max"], ctx
            assert (min(ds), max(ds)) == (r["dep_min"], r["dep_max"]), ctx
            acc = (len(set(ds)) == 1 and ds[0] == 1 and not bounce
                   and len(pairs) == 1 and len(set(hs)) == 1
                   and len(set(ps)) == 1 and len(set(qs)) == 1 and max(has) == 0)
            if acc:
                b_id, s_id, _dd = next(iter(pairs))
                acc = (s_id != b and b_id != t
                       and max(hs) <= caps["helper_max"]
                       and max(ps) <= caps["pre_max"]
                       and caps["post_min"] <= min(qs) <= caps["post_max"]
                       and caps["dmin"] <= d_star <= caps["dmax"])
            assert acc == r["accepted"], (ctx, acc, r["accepted"], r["failed"])
    assert n_cmp >= 100, n_cmp


def _load_env(env_id):
    import pickle
    if SV not in sys.path:
        sys.path.insert(0, SV)  # GridEnv must be importable to unpickle
    with open(os.path.join(SV, "environments/env_%d.pkl" % env_id), "rb") as fh:
        return pickle.load(fh)["grid_data"]


def test_dstar_matches_rust_oracle():
    """200 random 2-robot instances of env_1000: d* from the joint BFS must
    equal the Rust move oracle's d_star on every solved item, and unsolved /
    relaxed_unreachable items must be unreachable for the BFS too."""
    if not (os.path.exists(DATAGEN) and os.path.exists(ENV_PKL)):
        print("    SKIP: datagen binary or env_1000.pkl missing")
        return
    gd = _load_env(1000)
    rng = random.Random(20260907)
    triples = []
    while len(triples) < 200:
        a, b, t = rng.sample(range(256), 3)
        triples.append((a, b, t))
    tmp = tempfile.mkdtemp(prefix="pyref_oracle_")
    work = os.path.join(tmp, "items.jsonl")
    out = os.path.join(tmp, "out.jsonl")
    with open(work, "w") as fh:
        for i, (a, b, t) in enumerate(triples):
            fh.write(json.dumps({
                "task": "forward_instance", "id": str(i),
                "board": {"env_id": 1000, "n": 16, "grid_data": gd},
                "robots": [list(J.xy(a)), list(J.xy(b))],
                "target_idx": 0, "target": list(J.xy(t)),
                "max_expansions": 2000000, "full_policy": False,
                "score_candidates": False}) + "\n")
    cp = subprocess.run([DATAGEN, "run", "--work", work, "--out", out,
                         "--threads", "4", "--quiet"],
                        capture_output=True, text=True)
    assert cp.returncode == 0, (cp.returncode, cp.stderr[-2000:])
    res = {}
    with open(out) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                res[r["id"]] = r
    assert len(res) == 200, len(res)
    board = J.make_board(gd)
    # max_depth well above any 2-robot optimum on a 16x16 board, so the BFS
    # returns the true d* and the comparison is exact
    caps = dict(J.TIERS["multi"], max_depth=64)
    n_solved = n_unsolved = max_d = 0
    for i, (a, b, t) in enumerate(triples):
        r = J.analyze(gd, a, b, t, caps, board=board)
        rr = res[str(i)]
        if rr["status"] == "solved":
            n_solved += 1
            max_d = max(max_d, rr["d_star"])
            if rr["d_star"] > caps["max_depth"]:
                assert r["d_star"] is None, (i, r["d_star"], rr["d_star"])
            else:
                assert r["d_star"] == rr["d_star"], (
                    i, J.xy(a), J.xy(b), J.xy(t), r["d_star"], rr["d_star"])
        else:
            n_unsolved += 1
            assert rr["status"] in ("unsolved", "relaxed_unreachable"), rr
            assert r["d_star"] is None, (i, J.xy(a), J.xy(b), J.xy(t),
                                         r["d_star"], rr["status"])
    print("    oracle agreement: %d solved (d* equal, max d*=%d), %d unsolved "
          "(unreachable for both)" % (n_solved, max_d, n_unsolved))
    for f in (work, out):
        os.remove(f)
    os.rmdir(tmp)


# ----------------------------------------------------------------- bench

def bench(n_items=200):
    if not os.path.exists(ENV_PKL):
        print("bench: env_1000.pkl missing")
        return
    gd = _load_env(1000)
    board = J.make_board(gd)
    for tier in ("simple", "multi"):
        rng = random.Random(1234)
        triples = [tuple(rng.sample(range(256), 3)) for _ in range(n_items)]
        caps = J.TIERS[tier]
        times, acc, reach = [], 0, 0
        for (a, b, t) in triples:
            t0 = time.perf_counter()
            r = J.analyze(gd, a, b, t, caps, board=board)
            times.append((time.perf_counter() - t0) * 1e3)
            acc += bool(r["accepted"])
            reach += r["d_star"] is not None
        times.sort()
        print("bench tier=%-6s n=%d  mean %.3f ms  median %.3f ms  p95 %.3f ms  "
              "max %.3f ms  total %.2f s  (reachable within dmax: %d, accepted: %d)"
              % (tier, n_items, sum(times) / len(times),
                 times[len(times) // 2], times[int(0.95 * len(times))],
                 times[-1], sum(times) / 1e3, reach, acc))
    # board precomputation cost
    t0 = time.perf_counter()
    for _ in range(10):
        J.make_board(gd)
    print("bench make_board: %.2f ms per board" % ((time.perf_counter() - t0) * 100))


def main(argv):
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        t0 = time.time()
        try:
            fn()
        except Exception as exc:
            failed += 1
            print("FAIL %-42s %s: %s" % (fn.__name__, type(exc).__name__, exc))
        else:
            print("ok   %-42s (%.2fs)" % (fn.__name__, time.time() - t0))
    print("%d/%d tests passed" % (len(tests) - failed, len(tests)))
    if "--bench" in argv:
        print()
        bench()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
