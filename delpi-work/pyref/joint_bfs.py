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
    """grid_data -> Rays (reference physics: simulate.wall_sets + simulate.slide).

    ``grid_data`` must have exactly ``n * n`` cells; a mismatch is an error, not
    a silently mis-decoded board (``simulate.wall_sets`` decodes cell ``i`` as
    ``(i % n, i // n)`` without a length check).
    """
    assert len(grid_data) == n * n, (
        "grid_data has %d cells, n=%d (n*n=%d)" % (len(grid_data), n, n * n))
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
    assert R.n == n, "board built for n=%d, called with n=%d" % (R.n, n)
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
    assert R.n == n, "board built for n=%d, called with n=%d" % (R.n, n)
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


# ------------------------------------------------------------ SPEC §3b clarity
#
# Two per-instance integers that quantify how "clear" an accepted subgoal is
# beyond strict uniqueness at the optimum.  Both are always computable from the
# board plus (p1, p2, T); neither depends on the generator.
#
#   alt_subgoals_dplus1  needs d_goal over ALL joint states for the target
#                        (reverse BFS over the per-board joint transition
#                        table) and d_start from s0 (forward BFS bounded by d*).
#   blind_candidates     needs only the wall-only ray table (cheap, no BFS).

UNREACH = 255           # sentinel distance in the joint distance tables


def _numpy():
    try:
        import numpy
    except ImportError:                                   # pragma: no cover
        return None
    return numpy


class JointTable(object):
    """Per-board joint transition table (SPEC §4): built ONCE per board.

    ``succ[m][s]`` is the successor of joint state ``s = p1_id * nb + p2_id``
    under move ``m = slot * 4 + dir``, or ``-1`` when that move has no
    displacement or ``s`` is not a legal state (``p1_id == p2_id``).
    ``robot[m][s]`` is True iff the stop was caused by the other robot (the
    causal rule of SPEC §3: the walls-only slide would have gone further).

    ``backend`` is ``"numpy"`` (arrays, the fast path used by the verifier and
    the baselines) or ``"python"`` (lists of ints; same numbers, ~100x slower,
    kept as an independent cross-check for the tests and for environments
    without numpy).
    """
    __slots__ = ("n", "nb", "nbb", "step", "backend", "succ", "robot",
                 "legal", "safe", "_np")

    def __init__(self, R, backend=None):
        np_ = _numpy() if backend in (None, "numpy") else None
        if backend == "numpy" and np_ is None:            # pragma: no cover
            raise ImportError("JointTable(backend='numpy') needs numpy")
        self.n = R.n
        self.nb = R.nb
        self.nbb = R.nb * R.nb
        self.step = R.step
        if np_ is None:
            self.backend = "python"
            self._np = None
            self.succ, self.robot = _joint_table_py(R)
            self.legal = self.safe = None
        else:
            self.backend = "numpy"
            self._np = np_
            self.succ, self.robot = _joint_table_np(R, np_)
            self.legal = self.succ >= 0
            self.safe = np_.maximum(self.succ, 0)


def joint_table(R, backend=None):
    """Convenience wrapper: :class:`JointTable` for one board."""
    return JointTable(R, backend=backend)


def _joint_table_py(R):
    nb = R.nb
    nbb = nb * nb
    succ = [[-1] * nbb for _ in range(8)]
    robot = [[False] * nbb for _ in range(8)]
    for a in range(nb):
        base = a * nb
        for b in range(nb):
            if a == b:
                continue
            s = base + b
            for d in range(4):
                na, br = slide_o1(R, a, d, b)
                if na != a:
                    succ[d][s] = na * nb + b
                    robot[d][s] = br
                nbp, br2 = slide_o1(R, b, d, a)
                if nbp != b:
                    succ[4 + d][s] = a * nb + nbp
                    robot[4 + d][s] = br2
    return succ, robot


def _blocked_matrix(R, d, np_):
    """``M[a, b]`` = True iff a blocker on ``b`` shortens the slide of a robot
    on ``a`` in direction ``d`` (b strictly after a, up to and including the
    walls-only stop cell)."""
    nb = R.nb
    st = R.step[d]
    M = np_.zeros((nb, nb), dtype=bool)
    stop_d = R.stop[d]
    for a in range(nb):
        c = a
        s_a = stop_d[a]
        while c != s_a:
            c += st
            M[a, c] = True
    return M


def _joint_table_np(R, np_):
    nb = R.nb
    nbb = nb * nb
    row = np_.arange(nb, dtype=np_.int32).reshape(nb, 1)   # p1 cell
    col = np_.arange(nb, dtype=np_.int32).reshape(1, nb)   # p2 cell
    valid = row != col
    succ = np_.full((8, nbb), -1, dtype=np_.int32)
    robot = np_.zeros((8, nbb), dtype=bool)
    for d in range(4):
        st = R.step[d]
        stop = np_.asarray(R.stop[d], dtype=np_.int32)
        blocked = _blocked_matrix(R, d, np_)               # [mover, blocker]
        # slot 0: mover on `row`, other robot on `col`
        na = np_.where(blocked, col - st, stop.reshape(nb, 1))
        ok = valid & (na != row)
        succ[d] = np_.where(ok, na * nb + col, -1).reshape(-1)
        robot[d] = (ok & blocked).reshape(-1)
        # slot 1: helper on `col`, other robot on `row`
        bl_h = blocked.T                                   # [row, col] = M[col,row]
        nbp = np_.where(bl_h, row - st, stop.reshape(1, nb))
        ok = valid & (nbp != col)
        succ[4 + d] = np_.where(ok, row * nb + nbp, -1).reshape(-1)
        robot[4 + d] = (ok & bl_h).reshape(-1)
    return succ, robot


def d_goal_table(JT, T, n=N):
    """Reverse BFS over the joint table: ``d_goal[s]`` for EVERY joint state.

    Goal set = all states with ``p1_id == T`` (SPEC §1).  Returns an array (or
    list, python backend) of length ``nb*nb``; :data:`UNREACH` where the goal
    cannot be reached and on the illegal states ``p1 == p2``.
    """
    tid = cid(T, n)
    nb, nbb = JT.nb, JT.nbb
    if JT.backend == "numpy":
        np_ = JT._np
        d = np_.full(nbb, UNREACH, dtype=np_.int16)
        cells = np_.arange(nb, dtype=np_.int64)
        goals = (tid * nb + cells)[cells != tid]
        d[goals] = 0
        cur = np_.zeros(nbb, dtype=bool)
        cur[goals] = True
        k = 0
        while k < UNREACH - 1:
            k += 1
            pred = np_.zeros(nbb, dtype=bool)
            for m in range(8):
                pred |= JT.legal[m] & cur[JT.safe[m]]
            new = pred & (d == UNREACH)
            if not new.any():
                break
            d[new] = k
            cur = new
        return d
    d = [UNREACH] * nbb
    cur = []
    for b in range(nb):
        if b != tid:
            s = tid * nb + b
            d[s] = 0
            cur.append(s)
    k = 0
    curset = set(cur)
    while cur and k < UNREACH - 1:
        k += 1
        nxt = []
        for s in range(nbb):
            if d[s] != UNREACH:
                continue
            for m in range(8):
                v = JT.succ[m][s]
                if v >= 0 and v in curset:
                    d[s] = k
                    nxt.append(s)
                    break
        cur = nxt
        curset = set(nxt)
    return d


def d_start_table(JT, s0, maxd):
    """Forward BFS from ``s0``, bounded by ``maxd`` moves.

    ``maxd = d*`` is enough for :func:`alt_subgoal_pairs`: the edge test
    ``d_start(u) + 1 + d_goal(v) <= d* + 1`` with ``d_goal >= 0`` forces
    ``d_start(u) <= d*``.
    """
    nbb = JT.nbb
    if JT.backend == "numpy":
        np_ = JT._np
        d = np_.full(nbb, UNREACH, dtype=np_.int16)
        d[s0] = 0
        frontier = np_.asarray([s0], dtype=np_.int64)
        for k in range(1, int(maxd) + 1):
            outs = []
            for m in range(8):
                v = JT.succ[m][frontier]
                outs.append(v[v >= 0])
            cand = np_.unique(np_.concatenate(outs)) if outs else None
            if cand is None or cand.size == 0:
                break
            new = cand[d[cand] == UNREACH]
            if new.size == 0:
                break
            d[new] = k
            frontier = new
        return d
    d = [UNREACH] * nbb
    d[s0] = 0
    frontier = [s0]
    for k in range(1, int(maxd) + 1):
        nxt = []
        for s in frontier:
            for m in range(8):
                v = JT.succ[m][s]
                if v >= 0 and d[v] == UNREACH:
                    d[v] = k
                    nxt.append(v)
        if not nxt:
            break
        frontier = nxt
    return d


def alt_subgoal_pairs(R, p1, p2, T, d_star, table=None, dgoal=None, n=N,
                      exclude_b_eq_target=False):
    """Every dependent pair ``(B', S')`` (cell ids) carried by an ``M_dep`` edge
    ``u -> v`` on a joint path of cost ``<= d_star + 1`` (SPEC §3b).

    ``u`` must be reachable from ``s0`` and must not itself be a goal state.
    Returns a sorted list of ``(B_id, S_id)``.  Pass ``table`` (one per board)
    and ``dgoal`` (one per target) to amortise the expensive parts.

    ``exclude_b_eq_target`` drops the pairs whose ``B' == T`` (the mover's
    dependent slide lands straight on the target).  SPEC §3b does NOT ask for
    that filter -- the SPEC-literal default is False -- but the review that
    motivated the field measured its numbers WITH the filter, so the reading is
    ambiguous: on data/smoke_simple the histogram is
    ``{0:332, 1:130, 2:16, 3:2}`` without it and ``{0:345, 1:135}`` with it.
    """
    a0, b0, tid = cid(p1, n), cid(p2, n), cid(T, n)
    JT = table if table is not None else joint_table(R)
    dg = dgoal if dgoal is not None else d_goal_table(JT, tid, n)
    nb = JT.nb
    s0 = a0 * nb + b0
    ds = d_start_table(JT, s0, d_star)
    budget = int(d_star) + 1
    pairs = set()
    if JT.backend == "numpy":
        np_ = JT._np
        U = np_.nonzero(ds != UNREACH)[0]
        U = U[(U // nb) != tid]                     # u must not be a goal state
        if U.size:
            du = ds[U].astype(np_.int32)
            for d in range(4):                      # slot 0 == the mover
                v = JT.succ[d][U]
                ok = (v >= 0) & JT.robot[d][U]
                vv = np_.where(ok, v, 0)
                gv = dg[vv].astype(np_.int32)
                sel = ok & (dg[vv] != UNREACH) & (du + 1 + gv <= budget)
                for vs in np_.unique(vv[sel]):
                    b_id = int(vs) // nb
                    if exclude_b_eq_target and b_id == tid:
                        continue
                    pairs.add((b_id, b_id + R.step[d]))
        return sorted(pairs)
    for s in range(JT.nbb):
        du = ds[s]
        if du == UNREACH or s // nb == tid:
            continue
        for d in range(4):
            v = JT.succ[d][s]
            if v < 0 or not JT.robot[d][s]:
                continue
            gv = dg[v]
            if gv == UNREACH or du + 1 + gv > budget:
                continue
            b_id = v // nb
            if exclude_b_eq_target and b_id == tid:
                continue
            pairs.add((b_id, b_id + R.step[d]))
    return sorted(pairs)


def alt_subgoals_dplus1(R, p1, p2, T, d_star, B, S, table=None, dgoal=None,
                        n=N, exclude_b_eq_target=False):
    """SPEC §3b ``alt_subgoals_dplus1``: how many distinct dependent pairs OTHER
    than the accepted ``(B, S)`` appear on a joint solution of cost
    ``<= d_star + 1``.  0 means no other subgoal is even one move worse."""
    want = (cid(B, n), cid(S, n))
    pairs = alt_subgoal_pairs(R, p1, p2, T, d_star, table=table, dgoal=dgoal,
                              n=n, exclude_b_eq_target=exclude_b_eq_target)
    return sum(1 for p in pairs if p != want)


def blind_candidate_pairs(R, p1, T, n=N):
    """SPEC §3b ``blind_candidates``: the pairs a HELPER-BLIND solver considers.

    Distinct ``(B', S')`` with ``B' != T`` such that the mover alone, with a
    static blocker parked on ``S'`` (``S'`` not in ``{p1, T}``), reaches ``T``
    in exactly two slides: a first slide from ``p1`` causally stopped by the
    blocker on ``B'`` (so ``S' = B' + step(dir)`` and the walls-only slide would
    have gone further), then a WALL slide from ``B'`` to ``T``.

    Returns a sorted list of ``(B_id, S_id)``.  Only meaningful for tiers with
    ``pre_max == 0`` (the mover moves only after the helper has parked);
    the caller is responsible for that gate.
    """
    a0, tid = cid(p1, n), cid(T, n)
    pairs = set()
    for d in range(4):
        st = R.step[d]
        stop = R.stop[d][a0]
        if stop == a0:
            continue                    # no legal slide from p1 in direction d
        b_id = a0
        while True:
            b_id += st
            if b_id == stop:
                break                   # a blocker beyond `stop` is not causal
            s_id = b_id + st
            if b_id == tid or s_id == tid or s_id == a0:
                continue
            for d2 in range(4):
                pos, br = slide_o1(R, b_id, d2, s_id)
                if pos != b_id and not br and pos == tid:
                    pairs.add((b_id, s_id))
                    break
    return sorted(pairs)


def blind_candidates(R, p1, T, caps=None, n=N):
    """Count of :func:`blind_candidate_pairs`, or ``None`` when ``caps`` names a
    tier with ``pre_max > 0`` (SPEC §3b: the statistic is only defined when the
    mover cannot move before the helper has parked)."""
    if caps is not None:
        cp = _caps(caps)
        if cp["pre_max"] > 0:
            return None
    return len(blind_candidate_pairs(R, p1, T, n=n))
