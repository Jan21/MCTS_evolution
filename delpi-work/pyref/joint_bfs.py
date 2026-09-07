"""Independent Python reference for delpi_simple (SPEC.md §1-§3).

No Rust source is imported or read.  Physics comes from the project's reference
simulator ``supervised_valuenet/simulate.py``: :func:`simulate.wall_sets` builds
the wall sets and :func:`simulate.slide` is called once per (cell, direction) to
precompute the wall-only ray table.  :func:`slide_o1` derives the one-blocker
slide from that table in O(1); ``test_pyref.py`` cross-checks it against
``simulate.slide`` with the blocker present.

Conventions (SPEC §1): n = 16, cell (x, y) = (column, row), id = y*n + x,
directions 0 up / 1 down / 2 left / 3 right (== ``simulate.DIRECTIONS`` order),
slot 0 = mover M, slot 1 = helper H, joint state s = p1_id * n*n + p2_id.
"""
from __future__ import annotations

import os
import sys

_SV_DIR = os.environ.get(
    "DELPI_SUPERVISED_VALUENET",
    "/scratch/project/open-37-42/petrhyner/MCTS_evolution/supervised_valuenet",
)
if _SV_DIR not in sys.path:
    sys.path.insert(0, _SV_DIR)

from simulate import DIRECTIONS, slide as ref_slide, wall_sets  # noqa: E402

N = 16
DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))  # up, down, left, right
assert DIRECTIONS == ("up", "down", "left", "right"), DIRECTIONS

# Tier presets (SPEC §3).
TIERS = {
    "simple": {"helper_max": 1, "pre_max": 0, "post_min": 1, "post_max": 1,
               "dmin": 3, "dmax": 3},
    "multi": {"helper_max": 3, "pre_max": 2, "post_min": 1, "post_max": 2,
              "dmin": 4, "dmax": 8},
}

# Condition names, in SPEC §3 order.
COND_NAMES = (
    "c1_exactly_one_dep",       # dep_min == dep_max everywhere and == 1 at goals
    "c2_no_helper_bounce",      # no H_robot edge in the optimal DAG
    "c3_unique_bottleneck",     # exactly one (B, S) pair
    "c4_helper_moves",          # S != p2
    "c5_bottleneck_ne_target",  # B != T
    "c6_no_helper_after_dep",   # hafter_max == 0
    "c7_fixed_leg_counts",      # h/pre/post identical on every optimal path
    "c8_tier_caps",             # tier caps incl. dmin <= d* <= dmax
)
UNREACHABLE = "unreachable"     # no goal within max_depth


class Rays(object):
    """Wall-only slide table for one board."""
    __slots__ = ("n", "nb", "stop", "mask", "step")

    def __init__(self, n, stop, mask):
        self.n = n
        self.nb = n * n
        self.stop = stop
        self.mask = mask
        self.step = tuple(dy * n + dx for (dx, dy) in DIRS)


def rays(walls, n=N):
    """Build the wall-only ray table from ``walls`` = (walls_right, walls_down).

    ``stop[d][i]``  = cell id a robot alone reaches sliding from ``i`` in ``d``.
    ``mask[d][i]``  = bitmask of the cells strictly after ``i`` up to and
    including ``stop[d][i]`` -- i.e. the cells a blocker can occupy to shorten
    the slide.
    """
    wr, wd = walls
    empty = frozenset()
    stop = [[0] * (n * n) for _ in range(4)]
    mask = [[0] * (n * n) for _ in range(4)]
    for y in range(n):
        for x in range(n):
            i = y * n + x
            for d in range(4):
                sx, sy = ref_slide((x, y), DIRECTIONS[d], empty, wr, wd, n)
                stop[d][i] = sy * n + sx
                dx, dy = DIRS[d]
                m = 0
                cx, cy = x, y
                while (cx, cy) != (sx, sy):
                    cx += dx
                    cy += dy
                    m |= 1 << (cy * n + cx)
                mask[d][i] = m
    return Rays(n, stop, mask)


def make_board(grid_data, n=N):
    """grid_data -> Rays (reference physics: simulate.wall_sets + simulate.slide)."""
    return rays(wall_sets(grid_data, n), n)


def slide_o1(R, pos, d, other):
    """O(1) slide of a robot at cell id ``pos`` in direction ``d``.

    ``other`` is the other robot's cell id.  Returns ``(newpos, by_robot)``.
    ``newpos == pos`` means the slide is not a legal move.  ``by_robot`` is True
    iff the stop was caused by ``other`` rather than by a wall/border.
    """
    if (R.mask[d][pos] >> other) & 1:
        return other - R.step[d], True
    return R.stop[d][pos], False


def cid(p, n=N):
    """(x, y) or int -> cell id."""
    if isinstance(p, int):
        return p
    return p[1] * n + p[0]


def xy(i, n=N):
    """cell id -> (x, y)."""
    return (i % n, i // n)


def _caps(caps):
    if isinstance(caps, str):
        caps = TIERS[caps]
    c = dict(caps)
    c.setdefault("max_depth", c["dmax"])
    return c


def analyze(grid_data, p1, p2, T, caps, board=None, n=N):
    """Full SPEC §3 analysis of one candidate instance.

    ``caps`` is a tier name or a dict with helper_max, pre_max, post_min,
    post_max, dmin, dmax (and optionally max_depth, default dmax -- the forward
    BFS depth bound; d* > max_depth is reported as unreachable).

    Returns a dict with: d_star, accepted, failed (list of condition names),
    bottleneck, support (as (x, y) or None), B_id, S_id, dep_dir, helper_slides,
    mover_pre, mover_post, n_optimal_paths, moves, cot, plus the min/max leg
    counts and diagnostic counters.
    """
    cp = _caps(caps)
    R = board if board is not None else make_board(grid_data, n)
    NB = R.nb
    a0 = cid(p1, n)
    b0 = cid(p2, n)
    tid = cid(T, n)
    if a0 == b0 or a0 == tid or b0 == tid:
        raise ValueError("p1, p2, T must be pairwise distinct")

    out = {
        "d_star": None, "accepted": False, "failed": [UNREACHABLE],
        "bottleneck": None, "support": None, "B_id": None, "S_id": None,
        "dep_dir": None, "helper_slides": None, "mover_pre": None,
        "mover_post": None, "n_optimal_paths": None, "moves": None, "cot": None,
        "n_dag_nodes": 0, "n_dag_edges": 0, "n_goal_states": 0,
        "n_visited": 0, "n_dep_pairs": 0,
    }

    stop = R.stop
    mask = R.mask
    step = R.step
    maxd = cp["max_depth"]

    # ---- forward BFS from s0, bounded by max_depth, stopping at the goal layer
    s0 = a0 * NB + b0
    dist = {s0: 0}
    preds = {}
    frontier = [s0]
    depth = 0
    goals = []
    while frontier and not goals and depth < maxd:
        nd = depth + 1
        nxt = []
        for s in frontier:
            a, b = divmod(s, NB)
            for d in range(4):
                md = mask[d]
                sd = stop[d]
                st = step[d]
                # slot 0 (mover)
                if (md[a] >> b) & 1:
                    na = b - st
                    br = True
                else:
                    na = sd[a]
                    br = False
                if na != a:
                    ns = na * NB + b
                    e = dist.get(ns, -1)
                    if e < 0:
                        dist[ns] = nd
                        nxt.append(ns)
                        preds[ns] = [(s, 0, d, br)]
                        if na == tid:
                            goals.append(ns)
                    elif e == nd:
                        preds[ns].append((s, 0, d, br))
                # slot 1 (helper)
                if (md[b] >> a) & 1:
                    nbp = a - st
                    br = True
                else:
                    nbp = sd[b]
                    br = False
                if nbp != b:
                    ns = a * NB + nbp
                    e = dist.get(ns, -1)
                    if e < 0:
                        dist[ns] = nd
                        nxt.append(ns)
                        preds[ns] = [(s, 1, d, br)]
                    elif e == nd:
                        preds[ns].append((s, 1, d, br))
        frontier = nxt
        depth = nd
    out["n_visited"] = len(dist)
    if not goals:
        return out

    d_star = depth
    out["d_star"] = d_star
    out["n_goal_states"] = len(goals)

    # ---- optimal DAG: backward reachability from the goal layer
    on = set(goals)
    stack = list(goals)
    succ = {}
    n_edges = 0
    while stack:
        v = stack.pop()
        for (u, slot, d, br) in preds.get(v, ()):
            succ.setdefault(u, []).append((v, slot, d, br))
            n_edges += 1
            if u not in on:
                on.add(u)
                stack.append(u)
    out["n_dag_nodes"] = len(on)
    out["n_dag_edges"] = n_edges

    # ---- edge classification
    helper_bounce = False
    dep_pairs = set()
    for u, lst in succ.items():
        for (v, slot, d, br) in lst:
            if not br:
                continue
            if slot == 1:
                helper_bounce = True
            else:
                b_id = v // NB
                dep_pairs.add((b_id, b_id + step[d], d))
    out["n_dep_pairs"] = len(dep_pairs)

    # ---- DP over (node, dep-so-far), layer order.  Exact min/max per leg and
    # the number of optimal paths.  Slots of the value vector:
    # 0 h_min 1 h_max 2 pre_min 3 pre_max 4 post_min 5 post_max
    # 6 ha_min 7 ha_max 8 n_paths
    order = sorted(on, key=dist.__getitem__)
    dp = {s0: {0: [0, 0, 0, 0, 0, 0, 0, 0, 1]}}
    for u in order:
        du = dp.get(u)
        if du is None:
            continue
        for (v, slot, d, br) in succ.get(u, ()):
            dv = dp.get(v)
            if dv is None:
                dv = dp[v] = {}
            for k, st in du.items():
                if slot == 0:
                    if br:
                        k2 = k + 1
                        dh = dpre = dpost = dha = 0
                    else:
                        k2 = k
                        dh = dha = 0
                        dpre = 1 if k == 0 else 0
                        dpost = 1 if k >= 1 else 0
                else:
                    k2 = k
                    dh = 1
                    dpre = dpost = 0
                    dha = 1 if k >= 1 else 0
                cur = dv.get(k2)
                if cur is None:
                    dv[k2] = [st[0] + dh, st[1] + dh, st[2] + dpre, st[3] + dpre,
                              st[4] + dpost, st[5] + dpost, st[6] + dha,
                              st[7] + dha, st[8]]
                else:
                    if st[0] + dh < cur[0]:
                        cur[0] = st[0] + dh
                    if st[1] + dh > cur[1]:
                        cur[1] = st[1] + dh
                    if st[2] + dpre < cur[2]:
                        cur[2] = st[2] + dpre
                    if st[3] + dpre > cur[3]:
                        cur[3] = st[3] + dpre
                    if st[4] + dpost < cur[4]:
                        cur[4] = st[4] + dpost
                    if st[5] + dpost > cur[5]:
                        cur[5] = st[5] + dpost
                    if st[6] + dha < cur[6]:
                        cur[6] = st[6] + dha
                    if st[7] + dha > cur[7]:
                        cur[7] = st[7] + dha
                    cur[8] += st[8]

    dep_well_defined = all(len(dp[s]) == 1 for s in on if s in dp)
    goal_deps = set()
    h_min = pre_min = post_min = ha_min = 1 << 30
    h_max = pre_max_v = post_max_v = ha_max = -1
    n_paths = 0
    for g in goals:
        for k, st in dp.get(g, {}).items():
            goal_deps.add(k)
            n_paths += st[8]
            if st[0] < h_min:
                h_min = st[0]
            if st[1] > h_max:
                h_max = st[1]
            if st[2] < pre_min:
                pre_min = st[2]
            if st[3] > pre_max_v:
                pre_max_v = st[3]
            if st[4] < post_min:
                post_min = st[4]
            if st[5] > post_max_v:
                post_max_v = st[5]
            if st[6] < ha_min:
                ha_min = st[6]
            if st[7] > ha_max:
                ha_max = st[7]

    out.update({
        "n_optimal_paths": n_paths,
        "helper_slides": h_min, "helper_slides_max": h_max,
        "mover_pre": pre_min, "mover_pre_max": pre_max_v,
        "mover_post": post_min, "mover_post_max": post_max_v,
        "helper_after_dep_max": ha_max,
        "dep_min": min(goal_deps), "dep_max": max(goal_deps),
        "helper_bounce": helper_bounce,
    })

    if len(dep_pairs) == 1:
        b_id, s_id, ddir = next(iter(dep_pairs))
        out["B_id"] = b_id
        out["S_id"] = s_id
        out["dep_dir"] = ddir
        out["bottleneck"] = xy(b_id, n)
        out["support"] = xy(s_id, n)
        out["cot"] = [a0, tid, b0, s_id, a0, b_id]

    # ---- conditions
    failed = []
    if not (dep_well_defined and goal_deps == {1}):
        failed.append(COND_NAMES[0])
    if helper_bounce:
        failed.append(COND_NAMES[1])
    if len(dep_pairs) != 1:
        failed.append(COND_NAMES[2])
    else:
        if s_id == b0:
            failed.append(COND_NAMES[3])
        if b_id == tid:
            failed.append(COND_NAMES[4])
    if ha_max != 0:
        failed.append(COND_NAMES[5])
    if h_min != h_max or pre_min != pre_max_v or post_min != post_max_v:
        failed.append(COND_NAMES[6])
    if not (h_max <= cp["helper_max"] and pre_max_v <= cp["pre_max"]
            and cp["post_min"] <= post_min and post_max_v <= cp["post_max"]
            and cp["dmin"] <= d_star <= cp["dmax"]):
        failed.append(COND_NAMES[7])
    out["failed"] = failed
    out["accepted"] = not failed
    if out["accepted"]:
        assert d_star == h_min + pre_min + 1 + post_min, (d_star, h_min, pre_min, post_min)

    # ---- canonical move sequence: helper edges first, then lowest direction
    out["moves"] = _canonical_moves(succ, s0, goals, d_star)
    return out


def _canonical_moves(succ, s0, goals, d_star):
    goalset = set(goals)
    s = s0
    moves = []
    for _ in range(d_star):
        best = None
        for (v, slot, d, br) in succ.get(s, ()):
            key = (0 if slot == 1 else 1, d)
            if best is None or key < best[0]:
                best = (key, v, slot, d)
        if best is None:
            return None
        moves.append([best[2], best[3]])
        s = best[1]
    return moves if s in goalset else None


def replay(grid_data, robots, moves, board=None, n=N):
    """Replay ``moves`` ([slot, dir], ...) from ``robots``.

    Returns one tuple per move: ``((mover_xy, helper_xy), stopped_by_robot,
    B, S)`` where B is the stop cell and S the blocking robot's cell when the
    stop was robot-caused, else both None.  Raises ValueError on an illegal
    (zero-displacement) move.
    """
    R = board if board is not None else make_board(grid_data, n)
    pos = [cid(robots[0], n), cid(robots[1], n)]
    out = []
    for mv in moves:
        slot, d = int(mv[0]), int(mv[1])
        if slot not in (0, 1) or d not in (0, 1, 2, 3):
            raise ValueError("bad move %r" % (mv,))
        other = pos[1 - slot]
        np_, br = slide_o1(R, pos[slot], d, other)
        if np_ == pos[slot]:
            raise ValueError("illegal move %r: no displacement" % (mv,))
        pos[slot] = np_
        if br:
            b = xy(np_, n)
            s = xy(np_ + R.step[d], n)
        else:
            b = s = None
        out.append(((xy(pos[0], n), xy(pos[1], n)), br, b, s))
    return out
