"""Prototype: 2-robot joint BFS + clean-subgoal structure classifier. Yield estimate."""
import pickle, random, sys, collections, time
sys.path.insert(0, "/scratch/project/open-37-42/petrhyner/MCTS_evolution/supervised_valuenet")
from simulate import wall_sets
N = 16
DIRS = ((0,-1),(0,1),(-1,0),(1,0))  # up down left right

def rays(wr, wd):
    """stop[d][y*N+x] = wall-only stop cell index for a slide from (x,y) in dir d."""
    stop = [[0]*(N*N) for _ in range(4)]
    for y in range(N):
        for x in range(N):
            for d,(dx,dy) in enumerate(DIRS):
                cx, cy = x, y
                while True:
                    if d==0 and (cy==0 or (cx,cy-1) in wd): break
                    if d==1 and (cy==N-1 or (cx,cy) in wd): break
                    if d==2 and (cx==0 or (cx-1,cy) in wr): break
                    if d==3 and (cx==N-1 or (cx,cy) in wr): break
                    cx, cy = cx+dx, cy+dy
                stop[d][y*N+x] = cy*N+cx
    return stop

def slide(stop, pos, d, other):
    """O(1) slide with one blocker. returns (newpos, stopped_by_robot)."""
    s = stop[d][pos]
    px, py = pos%N, pos//N; sx, sy = s%N, s//N; ox, oy = other%N, other//N
    dx, dy = DIRS[d]
    # is other strictly between pos (exclusive) and s (inclusive) on the ray?
    if d in (0,1):
        if ox==px and ((dy==-1 and sy<=oy<py) or (dy==1 and py<oy<=sy)):
            return (oy-dy)*N+ox, True
    else:
        if oy==py and ((dx==-1 and sx<=ox<px) or (dx==1 and px<ox<=sx)):
            return oy*N+(ox-dx), True
    return s, False

def analyze(stop, p1, p2, T):
    """returns dict with d_star, clean flag, S, B, counts; or None if unsolvable."""
    start = (p1, p2)
    dist = {start: 0}
    preds = collections.defaultdict(list)   # state -> [(prev_state, robot, d, stopped_by_robot)]
    frontier = [start]; depth = 0; goal_states = []
    while frontier and not goal_states:
        nxt = []
        for s in frontier:
            a, b = s
            for r in (0,1):
                pos, other = (a, b) if r==0 else (b, a)
                for d in range(4):
                    np_, byrob = slide(stop, pos, d, other)
                    if np_ == pos: continue
                    ns = (np_, b) if r==0 else (a, np_)
                    if ns not in dist:
                        dist[ns] = depth+1; nxt.append(ns)
                        if ns[0] == T: goal_states.append(ns)
                    if dist[ns] == depth+1:
                        preds[ns].append((s, r, d, byrob))
        frontier = nxt; depth += 1
        if depth > 30: return None
    if not goal_states: return None
    dstar = depth
    # optimal DAG: backward mark from goal states
    on = set(goal_states); stack = list(goal_states); edges = []
    while stack:
        s = stack.pop()
        for (p, r, d, byrob) in preds[s]:
            edges.append((p, s, r, d, byrob))
            if p not in on:
                on.add(p); stack.append(p)
    # per-node min/max count of dependent (robot0 stopped by robot1) events; helper bounce (robot1 stopped by robot0)
    helper_bounce = any(r==1 and byrob for (_,_,r,_,byrob) in edges)
    dep_pairs = set()
    for (p, s, r, d, byrob) in edges:
        if r==0 and byrob:
            B = s[0]; S = B + DIRS[d][1]*N + DIRS[d][0]
            dep_pairs.add((B, S))
    # DP over DAG in depth order
    nodes = sorted(on, key=lambda s: dist[s])
    succ = collections.defaultdict(list)
    for (p, s, r, d, byrob) in edges: succ[p].append((s, r, byrob))
    mn = {start: 0}; mx = {start: 0}; hmoves_min = {start: 0}; hmoves_max = {start: 0}
    hafter = {start: 0}; mpre_max = {start: 0}; mpost_max = {start: 0}
    for s in nodes:
        for (t, r, byrob) in succ[s]:
            inc = 1 if (r==0 and byrob) else 0
            hinc = 1 if r==1 else 0
            mn[t] = min(mn.get(t, 99), mn[s]+inc); mx[t] = max(mx.get(t, -1), mx[s]+inc)
            hmoves_min[t] = min(hmoves_min.get(t, 99), hmoves_min[s]+hinc); hmoves_max[t] = max(hmoves_max.get(t,-1), hmoves_max[s]+hinc)
            # helper move after the dep event (mx[s]>=1 means event already happened on the max path)
            hafter[t] = max(hafter.get(t,-1), hafter[s] + (1 if (r==1 and mx[s]>=1) else 0))
            mpre_max[t] = max(mpre_max.get(t,-1), mpre_max[s] + (1 if (r==0 and mx[s]==0 and not byrob) else 0))
            mpost_max[t] = max(mpost_max.get(t,-1), mpost_max[s] + (1 if (r==0 and mx[s]>=1) else 0))
    gmn = min(mn[g] for g in goal_states); gmx = max(mx[g] for g in goal_states)
    hmn = min(hmoves_min[g] for g in goal_states); hmx = max(hmoves_max[g] for g in goal_states)
    hafter_g = max(hafter[g] for g in goal_states); mpre_g = max(mpre_max[g] for g in goal_states); mpost_g = max(mpost_max[g] for g in goal_states)
    clean = (not helper_bounce) and gmn==1 and gmx==1 and len(dep_pairs)==1
    B, S = (next(iter(dep_pairs)) if len(dep_pairs)==1 else (None, None))
    return dict(dstar=dstar, clean=clean, helper_bounce=helper_bounce, dep_min=gmn, dep_max=gmx,
                n_dep_pairs=len(dep_pairs), B=B, S=S, S_is_p2=(S==p2), B_is_T=(B==T),
                hmoves_min=hmn, hmoves_max=hmx, hafter=hafter_g, mpre=mpre_g, mpost=mpost_g, n_goal_states=len(goal_states), n_on=len(on))

if __name__ == "__main__":
    env_dir = "/scratch/project/open-37-42/petrhyner/MCTS_evolution/supervised_valuenet/environments"
    rng = random.Random(1)
    stats = collections.Counter(); dstars = collections.Counter(); clean_d = collections.Counter()
    hm = collections.Counter(); trip = collections.Counter(); t0 = time.time(); per_board = int(sys.argv[1]) if len(sys.argv)>1 else 40
    boards = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else list(range(1000,1010))
    for e in boards:
        gd = pickle.load(open(f"{env_dir}/env_{e}.pkl","rb"))["grid_data"]
        wr, wd = wall_sets(gd, N); stop = rays(wr, wd)
        for _ in range(per_board):
            p1, p2, T = rng.sample(range(N*N), 3)
            r = analyze(stop, p1, p2, T)
            stats["total"] += 1
            if r is None: stats["unsolvable"] += 1; continue
            dstars[r["dstar"]] += 1
            if r["dep_max"] == 0: stats["solo_optimal_exists"] += 1
            if r["helper_bounce"]: stats["helper_bounce"] += 1
            if r["n_dep_pairs"] > 1: stats["ambiguous_SB"] += 1
            if r["clean"]:
                stats["clean"] += 1; clean_d[r["dstar"]] += 1
                if r["S_is_p2"]: stats["clean_but_S_is_p2"] += 1
                if r["B_is_T"]: stats["clean_B_is_T"] += 1
                if r["hmoves_min"] != r["hmoves_max"]: stats["clean_hmoves_vary"] += 1
                hm[r["hmoves_min"]] += 1
                if r["hafter"] > 0: stats["clean_helper_moves_after_event"] += 1
                if r["hmoves_min"] <= 2 and r["dstar"] <= 6: stats["clean_simple(h<=2,d<=6)"] += 1
                if r["hmoves_min"] <= 2 and r["dstar"] <= 6 and not r["B_is_T"]: stats["clean_simple_BneT"] += 1
                trip[(r["hmoves_min"], r["mpre"], r["mpost"])] += 1
    print("stats", dict(stats)); print("dstar all", sorted(dstars.items()))
    print("dstar clean", sorted(clean_d.items())); print("helper moves (clean)", sorted(hm.items()))
    print("(helper, mover_pre, mover_post) top:", trip.most_common(15)); print(f"{time.time()-t0:.1f}s")
