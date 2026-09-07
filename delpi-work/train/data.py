"""Data loading + physics for the delpi_simple chain-of-thought trainer.

Reads the generator output of SPEC §6 (`boards.jsonl`, `instances.jsonl`,
`manifest.json`) and turns it into the model input contract of SPEC §8:

  * per board: 256 wall-configuration ids in 0..15, bit0 N / bit1 E / bit2 S /
    bit3 W, with both sides of every interior segment marked and the border
    marked (a pure-numpy re-derivation of `simulate.wall_sets`; the equality is
    checked by `selftest_wall_ids`);
  * per instance: the three mark ids (p1, p2, T), the six CoT ids
    [p1, T, p2, S, p1, B], d*, the split, and the optional per-instance integer
    fields of `OPTIONAL_INT_FIELDS` (the SPEC §3b clarity statistics plus the
    SPEC §6 leg counts helper_slides / mover_pre / mover_post) that the trainer
    breaks its final metrics down by.

It also supplies the slide physics used by the trainer's plan check.
`FastPhysics` precomputes, per board and direction, the wall-only stop cell of
every cell (four O(n^2) scans) and resolves a single blocking robot in O(1);
`RefPhysics` calls `simulate.slide` directly.  `selftest_physics` asserts the
two agree over every (cell, direction, blocker) triple of a few boards.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------- conventions

# SPEC §1: direction indices follow simulate.DIRECTIONS.
DIR_NAMES = ("up", "down", "left", "right")
DIR_STEPS = ((0, -1), (0, +1), (-1, 0), (+1, 0))

# Where the project's reference physics lives (only needed for the self-tests
# and for --physics-impl ref).
SV_PATH = os.environ.get(
    "DELPI_SV_PATH",
    "/scratch/project/open-37-42/petrhyner/MCTS_evolution/supervised_valuenet",
)


def _import_simulate():
    if SV_PATH not in sys.path:
        sys.path.insert(0, SV_PATH)
    import simulate  # noqa: E402

    return simulate


# SPEC §6 optional per-instance integer fields, exposed as [N] int64 arrays on
# `Split` under the attribute name on the right.  The array is None when NO
# record of the split carries the key, and -1 on the rows where the key is
# missing or the JSON value is null (e.g. `blind_candidates` on the multi
# tier).  The trainer's final by_group / by_clarity breakdowns iterate this
# mapping, so adding a generator field here is enough to make it groupable.
OPTIONAL_INT_FIELDS = {
    "alt_subgoals_dplus1": "alt_subgoals",
    "blind_candidates": "blind_candidates",
    "helper_slides": "helper_slides",
    "mover_pre": "mover_pre",
    "mover_post": "mover_post",
}


# ------------------------------------------------------------- wall config ids


def wall_ids_from_grid_data(grid_data: Sequence[str], n: Optional[int] = None) -> np.ndarray:
    """SPEC §8 wall-configuration ids for every cell, in cell-id order (y*n+x).

    bit0 N, bit1 E, bit2 S, bit3 W.  Both sides of an interior segment are
    marked (the neighbour's mirror letter counts) and the border is marked,
    exactly like the (walls_right, walls_down) sets of `simulate.wall_sets`.
    """
    if n is None:
        n = int(round(len(grid_data) ** 0.5))
    assert n * n == len(grid_data), f"grid_data length {len(grid_data)} is not {n}^2"
    has = np.zeros((4, n, n), dtype=bool)  # own letters: 0=N 1=E 2=S 3=W, [y, x]
    for idx, cell in enumerate(grid_data):
        x, y = idx % n, idx // n
        for ch in cell:
            if ch == "N":
                has[0, y, x] = True
            elif ch == "E":
                has[1, y, x] = True
            elif ch == "S":
                has[2, y, x] = True
            elif ch == "W":
                has[3, y, x] = True
            else:
                raise ValueError(f"cell {idx}: bad wall letter {ch!r} in {cell!r}")
    hN, hE, hS, hW = has

    N = hN.copy()
    N[1:, :] |= hS[:-1, :]      # 'S' on the cell above
    N[0, :] = True              # border

    S = hS.copy()
    S[:-1, :] |= hN[1:, :]      # 'N' on the cell below
    S[n - 1, :] = True

    E = hE.copy()
    E[:, :-1] |= hW[:, 1:]      # 'W' on the cell to the right
    E[:, n - 1] = True

    W = hW.copy()
    W[:, 1:] |= hE[:, :-1]      # 'E' on the cell to the left
    W[:, 0] = True

    ids = N.astype(np.int64) + 2 * E + 4 * S + 8 * W
    return ids.reshape(-1)


def wall_ids_via_wall_sets(grid_data: Sequence[str], n: Optional[int] = None) -> np.ndarray:
    """Same ids derived from `simulate.wall_sets` (reference path, slow)."""
    simulate = _import_simulate()
    if n is None:
        n = int(round(len(grid_data) ** 0.5))
    wr, wd = simulate.wall_sets(list(grid_data), n)
    out = np.zeros(n * n, dtype=np.int64)
    for y in range(n):
        for x in range(n):
            v = 0
            if y == 0 or (x, y - 1) in wd:
                v |= 1
            if x == n - 1 or (x, y) in wr:
                v |= 2
            if y == n - 1 or (x, y) in wd:
                v |= 4
            if x == 0 or (x - 1, y) in wr:
                v |= 8
            out[y * n + x] = v
    return out


def selftest_wall_ids(boards: Sequence[dict], nboards: int = 3) -> int:
    """Assert the numpy path equals the `simulate.wall_sets` path. Returns #boards."""
    k = 0
    for rec in boards[:nboards]:
        n = rec.get("n") or int(round(len(rec["grid_data"]) ** 0.5))
        a = wall_ids_from_grid_data(rec["grid_data"], n)
        b = wall_ids_via_wall_sets(rec["grid_data"], n)
        if not np.array_equal(a, b):
            bad = int(np.argmax(a != b))
            raise AssertionError(
                f"wall id mismatch on env {rec.get('env_id')} cell {bad}: "
                f"numpy={a[bad]} wall_sets={b[bad]}"
            )
        k += 1
    return k


# ------------------------------------------------------------------- physics


class FastPhysics:
    """Single-blocker slide physics from precomputed wall-stop tables."""

    def __init__(self, grid_data: Sequence[str], n: Optional[int] = None):
        if n is None:
            n = int(round(len(grid_data) ** 0.5))
        self.n = n
        self.ncell = n * n
        w = wall_ids_from_grid_data(grid_data, n).reshape(n, n)  # [y, x]
        wallN = (w & 1) > 0
        wallE = (w & 2) > 0
        wallS = (w & 4) > 0
        wallW = (w & 8) > 0
        stop = [[0] * self.ncell for _ in range(4)]
        for y in range(n):  # left / right scans
            last = None
            for x in range(n - 1, -1, -1):          # right
                last = x if wallE[y, x] else last
                stop[3][y * n + x] = y * n + last
            last = None
            for x in range(n):                      # left
                last = x if wallW[y, x] else last
                stop[2][y * n + x] = y * n + last
        for x in range(n):  # up / down scans
            last = None
            for y in range(n - 1, -1, -1):          # down
                last = y if wallS[y, x] else last
                stop[1][y * n + x] = last * n + x
            last = None
            for y in range(n):                      # up
                last = y if wallN[y, x] else last
                stop[0][y * n + x] = last * n + x
        self.stop = stop

    # -- primitive ---------------------------------------------------------
    def slide(self, c: int, d: int, blocker: Optional[int] = None) -> int:
        """Stop cell of a slide from cell `c` in direction `d` (== c if illegal)."""
        s = self.stop[d][c]
        if blocker is None:
            return s
        n = self.n
        x, y = c % n, c // n
        bx, by = blocker % n, blocker // n
        sx, sy = s % n, s // n
        if d == 0:
            if bx == x and sy <= by < y:
                return (by + 1) * n + x
        elif d == 1:
            if bx == x and y < by <= sy:
                return (by - 1) * n + x
        elif d == 2:
            if by == y and sx <= bx < x:
                return y * n + bx + 1
        else:
            if by == y and x < bx <= sx:
                return y * n + bx - 1
        return s

    def beyond(self, c: int, d: int) -> Optional[int]:
        """Cell one step past `c` in direction `d` (None off the board)."""
        n = self.n
        x, y = c % n, c // n
        dx, dy = DIR_STEPS[d]
        x, y = x + dx, y + dy
        if 0 <= x < n and 0 <= y < n:
            return y * n + x
        return None

    # -- searches ----------------------------------------------------------
    def reach(self, src: int, blocker: Optional[int] = None,
              wall_only: bool = False) -> List[int]:
        """Slide-BFS distances from `src` (list of ncell ints, -1 unreachable).

        `wall_only=True` admits only slides whose stop is a wall/border stop
        even with `blocker` present (a slide the blocker cuts short is not an
        edge) -- the "wall-slide leg" of SPEC §9.
        """
        dist = [-1] * self.ncell
        dist[src] = 0
        frontier = [src]
        while frontier:
            nxt = []
            for c in frontier:
                dc = dist[c] + 1
                for d in range(4):
                    t = self.slide(c, d, blocker)
                    if t == c:
                        continue
                    if wall_only and blocker is not None and t != self.slide(c, d, None):
                        continue
                    if dist[t] < 0:
                        dist[t] = dc
                        nxt.append(t)
            frontier = nxt
        return dist


class RefPhysics(FastPhysics):
    """Same interface, but every slide goes through `simulate.slide`."""

    def __init__(self, grid_data: Sequence[str], n: Optional[int] = None):
        super().__init__(grid_data, n)
        self._sim = _import_simulate()
        self._wr, self._wd = self._sim.wall_sets(list(grid_data), self.n)

    def slide(self, c: int, d: int, blocker: Optional[int] = None) -> int:
        n = self.n
        blk = frozenset() if blocker is None else frozenset({(blocker % n, blocker // n)})
        x, y = self._sim.slide((c % n, c // n), DIR_NAMES[d], blk, self._wr, self._wd, n)
        return y * n + x


def selftest_physics(boards: Sequence[dict], nboards: int = 2, nblockers: int = 6,
                     seed: int = 0) -> int:
    """Assert FastPhysics == simulate.slide over all (cell, dir, blocker)."""
    rng = np.random.default_rng(seed)
    checked = 0
    for rec in boards[:nboards]:
        n = rec.get("n") or int(round(len(rec["grid_data"]) ** 0.5))
        fp = FastPhysics(rec["grid_data"], n)
        rp = RefPhysics(rec["grid_data"], n)
        blockers: List[Optional[int]] = [None]
        blockers += [int(v) for v in rng.choice(n * n, size=nblockers, replace=False)]
        for blk in blockers:
            for c in range(n * n):
                for d in range(4):
                    a = fp.slide(c, d, blk)
                    b = rp.slide(c, d, blk)
                    if a != b:
                        raise AssertionError(
                            f"slide mismatch env {rec.get('env_id')} cell {c} dir {d} "
                            f"blocker {blk}: fast={a} ref={b}"
                        )
                    checked += 1
    return checked


# --------------------------------------------------------------- plan replay


def plan_check(phys: FastPhysics, p1: int, p2: int, T: int, S: int, B: int,
               d_star: Optional[int] = None, slack: int = 2) -> dict:
    """Replay a predicted (S, B) subgoal plan with a JOINT search.

    The plan says: the helper ends up parked on S, the mover's slide in the
    direction d with beyond(B, d) == S stops on B, and the mover then reaches
    T from B by wall slides while the helper stays on S.  Multi-slide legs may
    interleave (the mover may have to move before the helper can park, or the
    helper may have to wait), so the approach is searched over JOINT states
    (mover, helper) with both robots moving; the search stops at the first
    move that brings the mover onto B in direction d with the helper on S AND
    that arrival is CAUSAL in the sense of SPEC §3: the walls-only slide from
    the mover's cell in direction d must go strictly further than B (otherwise
    the stop is a wall stop and the helper was not needed).

    valid   = such an approach exists within (d_star - leg3 + slack) moves
              (or within 12 moves when d_star is unknown) and leg 3 exists;
              this is the SPEC §9 `valid` ("playable at most two moves above
              optimal"), not unbounded playability;
    optimal = total slides == d_star;
    slides  = joint approach moves (incl. the dependent slide) + leg 3.
    legs    = [None, approach, leg3]  (the helper/mover split is not tracked).
    """
    out = {"valid": False, "optimal": False, "slides": None,
           "legs": [None, None, None]}
    if not (0 <= S < phys.ncell and 0 <= B < phys.ncell):
        return out
    if S == B or S == T:
        return out
    dirs = [d for d in range(4) if phys.beyond(B, d) == S]
    if not dirs:
        return out
    d = dirs[0]

    # leg 3 first: mover B -> T by wall slides with the helper parked on S.
    leg3 = phys.reach(B, S, wall_only=True)[T] if B != T else 0
    if leg3 < 0:
        return out

    cap = (int(d_star) - leg3 + slack) if d_star is not None else 12
    if cap < 1:
        return out
    start = (p1, p2)
    seen = {start}
    frontier = [start]
    depth = 0
    found = -1
    while frontier and found < 0 and depth < cap:
        nxt = []
        for (m, h) in frontier:
            for dd in range(4):
                t = phys.slide(m, dd, h)
                if t == m:
                    continue
                # SPEC 3: the dependent arrival must be CAUSAL -- the
                # walls-only slide (phys.slide(..., None) == the precomputed
                # per-direction stop table) has to go further than B.
                if (t == B and dd == d and h == S
                        and phys.slide(m, dd, None) != B):
                    found = depth + 1
                    break
                s2 = (t, h)
                if s2 not in seen:
                    seen.add(s2)
                    nxt.append(s2)
            if found >= 0:
                break
            for dd in range(4):
                t = phys.slide(h, dd, m)
                if t == h:
                    continue
                s2 = (m, t)
                if s2 not in seen:
                    seen.add(s2)
                    nxt.append(s2)
        frontier = nxt
        depth += 1
    if found < 0:
        return out
    total = found + leg3
    out["legs"] = [None, found, leg3]
    out["valid"] = True
    out["slides"] = total
    out["optimal"] = bool(d_star is not None and total == int(d_star))
    return out


# ----------------------------------------------------------------- baselines


def blind_geometric_candidates(phys: FastPhysics, p1: int, T: int
                               ) -> List[Tuple[int, int]]:
    """SPEC §3b: the (S', B') pairs a HELPER-BLIND solver would consider.

    For every candidate support cell `S'` not in {p1, T}: slide the mover from
    `p1` in each direction with a static blocker on `S'`; the stop `B'` must be
    CAUSED by that blocker (`S' == B' + step(d)` and the walls-only slide from
    `p1` goes further) and `B' != T`; then the mover must reach `T` from `B'`
    in one further slide that is a WALL stop (the blocker stays on `S'` but
    must not be what stops the mover).  Returned sorted by (S', B').
    """
    out: List[Tuple[int, int]] = []
    for S in range(phys.ncell):
        if S == p1 or S == T:
            continue
        for d in range(4):
            B = phys.slide(p1, d, S)
            if B == p1 or B == T:
                continue
            if phys.beyond(B, d) != S:
                continue                       # not adjacent-in-direction
            if phys.slide(p1, d, None) == B:
                continue                       # wall stop: not causal
            for d2 in range(4):
                if phys.slide(B, d2, None) == T and phys.slide(B, d2, S) == T:
                    out.append((S, B))
                    break
    out.sort()
    return out


def blind_geometric_plan(phys: FastPhysics, p1: int, T: int
                         ) -> Tuple[Optional[int], Optional[int], int]:
    """(S, B, n_candidates) of the helper-blind baseline; ties -> lowest S'."""
    cands = blind_geometric_candidates(phys, p1, T)
    if not cands:
        return None, None, 0
    return cands[0][0], cands[0][1], len(cands)


def eval_blind_baseline(sp: "Split", rows: Optional[np.ndarray] = None) -> dict:
    """Helper-blind geometric baseline (SPEC §3b/§9) on the given rows."""
    if rows is None:
        rows = np.arange(len(sp))
    nS = nB = nboth = ncov = nuniq = 0
    for r in rows:
        r = int(r)
        p1, _p2, T = (int(v) for v in sp.marks[r])
        S, B, k = blind_geometric_plan(sp.phys(int(sp.board_of[r])), p1, T)
        ncov += int(k > 0)
        nuniq += int(k == 1)
        tS, tB = int(sp.cot[r, 3]), int(sp.cot[r, 5])
        okS, okB = (S == tS), (B == tB)
        nS += int(okS)
        nB += int(okB)
        nboth += int(okS and okB)
    n = max(1, len(rows))
    return {"n": int(len(rows)), "coverage": round(ncov / n, 4),
            "unique": round(nuniq / n, 4), "acc_S": round(nS / n, 4),
            "acc_B": round(nB / n, 4), "exact": round(nboth / n, 4)}


def train_lookup_table(train_sp: "Split") -> Dict[Tuple[int, int, int], np.ndarray]:
    """(p1, p2, T) -> the most common `cot` of the TRAIN split for that key.

    Count ties are broken by first appearance in `instances.jsonl` order
    (`collections.Counter.most_common` is insertion-stable), so the table is
    deterministic for a given data directory.
    """
    from collections import Counter
    ctr: Dict[Tuple[int, int, int], Counter] = {}
    m, c = train_sp.marks, train_sp.cot
    for i in range(len(train_sp)):
        key = (int(m[i, 0]), int(m[i, 1]), int(m[i, 2]))
        ctr.setdefault(key, Counter())[tuple(int(v) for v in c[i])] += 1
    return {k: np.asarray(v.most_common(1)[0][0], dtype=np.int64)
            for k, v in ctr.items()}


def eval_train_lookup_baseline(train_sp: "Split", sp: "Split",
                               rows: Optional[np.ndarray] = None,
                               table: Optional[dict] = None) -> dict:
    """Train-lookup baseline (SPEC §9) on `sp`; a miss counts as wrong."""
    if rows is None:
        rows = np.arange(len(sp))
    if table is None:
        table = train_lookup_table(train_sp)
    ncov = nS = nB = nboth = nex = 0
    for r in rows:
        r = int(r)
        key = (int(sp.marks[r, 0]), int(sp.marks[r, 1]), int(sp.marks[r, 2]))
        pred = table.get(key)
        if pred is None:
            continue
        ncov += 1
        tgt = sp.cot[r]
        okS, okB = (int(pred[3]) == int(tgt[3])), (int(pred[5]) == int(tgt[5]))
        nS += int(okS)
        nB += int(okB)
        nboth += int(okS and okB)
        nex += int(bool(np.array_equal(pred, tgt)))
    n = max(1, len(rows))
    return {"n": int(len(rows)), "train_keys": len(table),
            "coverage": round(ncov / n, 4), "exact6": round(nex / n, 4),
            "acc_S": round(nS / n, 4), "acc_B": round(nB / n, 4),
            "exact": round(nboth / n, 4)}


# ------------------------------------------------------------------ dataset


@dataclass
class Split:
    name: str
    wall: np.ndarray                 # [nboards, ncell] int64
    board_of: np.ndarray             # [N] int64  (index into `wall` / `boards`)
    marks: np.ndarray                # [N, 3] int64  (p1, p2, T) cell ids
    cot: np.ndarray                  # [N, 6] int64
    d_star: np.ndarray               # [N] int64
    boards: List[dict]               # raw board records, in `wall` order
    instances: List[dict]            # raw instance records, in row order
    # SPEC 3b clarity statistics (v1.1, optional in the records).  None when
    # the key is absent from every record of the split; otherwise [N] int64
    # with -1 wherever the value was JSON null or the key was missing.
    alt_subgoals: Optional[np.ndarray] = None
    blind_candidates: Optional[np.ndarray] = None
    # SPEC §6 leg counts, same encoding (None when the key is absent from every
    # record of the split, -1 on a row whose value was missing or null).
    helper_slides: Optional[np.ndarray] = None
    mover_pre: Optional[np.ndarray] = None
    mover_post: Optional[np.ndarray] = None
    _phys: Dict[int, FastPhysics] = field(default_factory=dict)
    physics_cls: type = FastPhysics

    def __len__(self) -> int:
        return int(self.marks.shape[0])

    @property
    def nboards(self) -> int:
        return int(self.wall.shape[0])

    def phys(self, bidx: int) -> FastPhysics:
        p = self._phys.get(bidx)
        if p is None:
            rec = self.boards[bidx]
            p = self.physics_cls(rec["grid_data"], rec.get("n"))
            self._phys[bidx] = p
        return p

    def subsample(self, n: int, seed: int = 0) -> "Split":
        if n <= 0 or n >= len(self):
            return self
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(self), size=n, replace=False))
        return Split(
            name=self.name, wall=self.wall, board_of=self.board_of[idx],
            marks=self.marks[idx], cot=self.cot[idx], d_star=self.d_star[idx],
            boards=self.boards, instances=[self.instances[i] for i in idx],
            **{attr: (None if getattr(self, attr) is None else getattr(self, attr)[idx])
               for attr in OPTIONAL_INT_FIELDS.values()},
            _phys=self._phys, physics_cls=self.physics_cls,
        )


def encode_instance(grid_data: Sequence[str], robots, target, n: Optional[int] = None
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Rebuild the model input of one instance.

    Returns (wall_ids [ncell] int64, marks [3] int64 = (p1, p2, T) cell ids).
    `robots` is in slot order ([mover, helper]); coordinates are [x, y].
    """
    if n is None:
        n = int(round(len(grid_data) ** 0.5))
    wall = wall_ids_from_grid_data(grid_data, n)
    (mx, my), (hx, hy) = robots[0], robots[1]
    tx, ty = target
    marks = np.array([my * n + mx, hy * n + hx, ty * n + tx], dtype=np.int64)
    return wall, marks


def _read_jsonl(path: str) -> List[dict]:
    out = []
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: {e}") from None
    return out


class DelpiData:
    """Loads a `--data-dir` produced by `datagen delpi-simple`."""

    def __init__(self, data_dir: str, physics_impl: str = "fast", validate: bool = True):
        self.dir = os.path.abspath(data_dir)
        bpath = os.path.join(self.dir, "boards.jsonl")
        ipath = os.path.join(self.dir, "instances.jsonl")
        for p in (bpath, ipath):
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        self.boards_raw = _read_jsonl(bpath)
        self.instances_raw = _read_jsonl(ipath)
        mpath = os.path.join(self.dir, "manifest.json")
        self.manifest = json.load(open(mpath)) if os.path.exists(mpath) else None
        if not self.boards_raw:
            raise ValueError(f"{bpath}: no boards")
        self.n = int(self.boards_raw[0].get("n") or
                     round(len(self.boards_raw[0]["grid_data"]) ** 0.5))
        self.ncell = self.n * self.n
        self.physics_cls = {"fast": FastPhysics, "ref": RefPhysics}[physics_impl]

        by_env: Dict[int, dict] = {}
        for rec in self.boards_raw:
            by_env[int(rec["env_id"])] = rec
        if len(by_env) != len(self.boards_raw):
            raise ValueError("duplicate env_id in boards.jsonl")

        # group instances by split, boards by split
        board_split: Dict[str, List[dict]] = {}
        for rec in self.boards_raw:
            board_split.setdefault(rec.get("split", "train"), []).append(rec)
        inst_split: Dict[str, List[dict]] = {}
        for rec in self.instances_raw:
            inst_split.setdefault(rec.get("split", "train"), []).append(rec)

        self.splits: Dict[str, Split] = {}
        for name, brecs in board_split.items():
            local = {int(b["env_id"]): i for i, b in enumerate(brecs)}
            wall = np.stack([wall_ids_from_grid_data(b["grid_data"], b.get("n") or self.n)
                             for b in brecs]).astype(np.int64)
            irecs = inst_split.get(name, [])
            bo = np.zeros(len(irecs), np.int64)
            marks = np.zeros((len(irecs), 3), np.int64)
            cot = np.zeros((len(irecs), 6), np.int64)
            dst = np.zeros(len(irecs), np.int64)
            # SPEC 6 optional fields; -1 encodes "null / missing".
            opt_arr = {k: np.full(len(irecs), -1, np.int64) for k in OPTIONAL_INT_FIELDS}
            opt_has = {k: False for k in OPTIONAL_INT_FIELDS}
            nn = self.n
            for i, r in enumerate(irecs):
                env = int(r["env_id"])
                if env not in local:
                    raise ValueError(f"instance env_id {env} has no board in split {name}")
                bo[i] = local[env]
                (mx, my), (hx, hy) = r["robots"][0], r["robots"][1]
                tx, ty = r["target"]
                marks[i] = (my * nn + mx, hy * nn + hx, ty * nn + tx)
                cot[i] = r["cot"]
                dst[i] = int(r["d_star"])
                for key in OPTIONAL_INT_FIELDS:
                    if key in r:
                        opt_has[key] = True
                        v = r[key]
                        if v is not None:
                            opt_arr[key][i] = int(v)
            self.splits[name] = Split(
                name=name, wall=wall, board_of=bo, marks=marks, cot=cot,
                d_star=dst, boards=brecs, instances=irecs,
                **{attr: (opt_arr[key] if opt_has[key] else None)
                   for key, attr in OPTIONAL_INT_FIELDS.items()},
                physics_cls=self.physics_cls,
            )
        if validate:
            self.validate()

    # ------------------------------------------------------------------
    def validate(self, nmax: int = 100000) -> None:
        """Structural checks: CoT layout of SPEC §3, marks in range, distinct."""
        nn = self.n
        for name, sp in self.splits.items():
            k = min(len(sp), nmax)
            if k == 0:
                continue
            m, c = sp.marks[:k], sp.cot[:k]
            if not ((c >= 0).all() and (c < self.ncell).all()):
                raise ValueError(f"{name}: cot id out of range")
            if not ((m >= 0).all() and (m < self.ncell).all()):
                raise ValueError(f"{name}: mark id out of range")
            # SPEC 1: p1, p2, T pairwise distinct (a collision would silently
            # drop a mark in Model.grid's scatter).
            dup = np.nonzero((m[:, 0] == m[:, 1]) | (m[:, 0] == m[:, 2]) |
                             (m[:, 1] == m[:, 2]))[0]
            if len(dup):
                i = int(dup[0])
                raise ValueError(
                    f"{name}: p1/p2/T not pairwise distinct at row {i}: "
                    f"marks(p1,p2,T)={m[i].tolist()}")
            bad = np.nonzero((c[:, 0] != m[:, 0]) | (c[:, 4] != m[:, 0]) |
                             (c[:, 1] != m[:, 2]) | (c[:, 2] != m[:, 1]))[0]
            if len(bad):
                i = int(bad[0])
                raise ValueError(
                    f"{name}: cot layout != [p1,T,p2,S,p1,B] at row {i}: "
                    f"cot={c[i].tolist()} marks(p1,p2,T)={m[i].tolist()}")
            for i in range(k):
                r = sp.instances[i]
                if "support" in r:
                    sx, sy = r["support"]
                    if sy * nn + sx != int(c[i, 3]):
                        raise ValueError(f"{name} row {i}: cot[3] != support")
                if "bottleneck" in r:
                    bx, by = r["bottleneck"]
                    if by * nn + bx != int(c[i, 5]):
                        raise ValueError(f"{name} row {i}: cot[5] != bottleneck")

    def summary(self) -> dict:
        return {
            "dir": self.dir, "n": self.n,
            "splits": {k: {"boards": v.nboards, "instances": len(v)}
                       for k, v in sorted(self.splits.items())},
            "manifest": bool(self.manifest),
        }


if __name__ == "__main__":  # tiny CLI: python data.py DIR
    d = DelpiData(sys.argv[1])
    print(json.dumps(d.summary(), indent=2))
    print("wall-id selftest boards:", selftest_wall_ids(d.boards_raw))
    print("physics selftest slides:", selftest_physics(d.boards_raw))
