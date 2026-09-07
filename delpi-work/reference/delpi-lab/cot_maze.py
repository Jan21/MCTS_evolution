"""Waypoint-maze CoT probe (Sokoban warm-up): the grid carries THREE marks (start /
box=intermediate / goal). The model is NOT given their ids: it must read them out of
the grid with three role tokens (its "chain of thought" = predicted cell ids), evolve
those tokens with a recurrent transformer over the layout, and predict the total path
length d(start->box) + d(box->goal) as the SUM of two segment distances between the
evolved embeddings.

Modes (--mode):
  read      role tokens cross-attend the grid to find their cells; id-prediction aux
            (CE on the three true cell ids) supervises the read; D = |zs-zi| + |zi-zg|
  readnoaux same, aux weight 0 (does binding emerge from the distance loss alone?)
  oracle    ids GIVEN (tokens start at the true cells) - binding-free ceiling
  flat      reads like `read` but D = |zs-zg| only (no waypoint decomposition)

Evolution: all tokens evolve (winner of the plain-maze probe); --tcurr = coupled
distance+iteration curriculum. Eval on UNSEEN layouts; reports test corr/mae + id
readout accuracy.
"""
import argparse, collections, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def carve_maze(G, rng):
    wall = np.ones((G, G), bool)
    rooms = [(r, c) for r in range(1, G, 2) for c in range(1, G, 2)]
    for r, c in rooms:
        wall[r, c] = False
    start = rooms[rng.integers(len(rooms))]
    stack = [start]; seen = {start}
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc) for dr, dc in ((2, 0), (-2, 0), (0, 2), (0, -2))
                if 0 < r + dr < G and 0 < c + dc < G and (r + dr, c + dc) not in seen]
        if not nbrs:
            stack.pop(); continue
        nr, nc = nbrs[rng.integers(len(nbrs))]
        wall[(r + nr) // 2, (c + nc) // 2] = False
        seen.add((nr, nc)); stack.append((nr, nc))
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 4))):
            r, c = rng.integers(1, G - 1), rng.integers(1, G - 1)
            if wall[r, c] and ((not wall[r - 1, c] and not wall[r + 1, c]) or
                               (not wall[r, c - 1] and not wall[r, c + 1])):
                wall[r, c] = False
    return wall


def bfs(wall, src):
    G = wall.shape[0]
    dist = {src: 0}; dq = collections.deque([src])
    while dq:
        r, c = dq.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < G and 0 <= n[1] < G and not wall[n] and n not in dist:
                dist[n] = dist[(r, c)] + 1; dq.append(n)
    return dist


def build_pool(a, rng, walls, ids, per_map):
    """per example: start, box (intermediate), goal cells + segment/total distances."""
    S, I, T_, D1, D2, M = [], [], [], [], [], []
    for m in ids:
        wall = walls[m]
        free = [(r, c) for r in range(a.G) for c in range(a.G) if not wall[r, c]]
        for _ in range(per_map):
            s, i, g = (free[j] for j in rng.choice(len(free), 3, replace=False))
            ds = bfs(wall, s); di = bfs(wall, i)
            if i not in ds or g not in di:
                continue
            S.append(s[0] * a.G + s[1]); I.append(i[0] * a.G + i[1]); T_.append(g[0] * a.G + g[1])
            D1.append(ds[i]); D2.append(di[g]); M.append(m)
    return (np.array(S), np.array(I), np.array(T_),
            np.array(D1, np.float32), np.array(D2, np.float32), np.array(M))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["read", "readnoaux", "oracle", "flat", "seq", "dupmid"],
                    required=True)
    ap.add_argument("--segsup", type=int, default=0,
                    help="supervise the two segment distances separately (d1, d2) in addition to the total")
    ap.add_argument("--G", type=int, default=15)
    ap.add_argument("--nmaps", type=int, default=9000)
    ap.add_argument("--ntest", type=int, default=300)
    ap.add_argument("--permap", type=int, default=13)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--gradclip", type=float, default=1.0)
    ap.add_argument("--evalevery", type=int, default=4000)
    ap.add_argument("--auxw", type=float, default=1.0, help="id-prediction CE weight (read mode)")
    ap.add_argument("--tcurr", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ncell = a.G * a.G
    aux_on = (a.mode in ("read", "flat", "seq", "dupmid")) and a.auxw > 0

    walls = [carve_maze(a.G, np.random.default_rng(a.seed * 100003 + m))
             for m in range(a.nmaps + a.ntest)]
    S, I, T_, D1, D2, M = build_pool(a, rng, walls, list(range(a.nmaps)), a.permap)
    E = build_pool(a, np.random.default_rng(a.seed + 99), walls,
                   list(range(a.nmaps, a.nmaps + a.ntest)), a.permap)
    D = D1 + D2
    print(f"pool train={len(S)} test={len(E[0])} dtot mean {D.mean():.1f} max {int(D.max())}", flush=True)
    WALL = torch.as_tensor(np.stack([w.reshape(-1) for w in walls]).astype(np.int64), device=dev)
    St, It, Tt, Mt = (torch.as_tensor(x, device=dev) for x in (S, I, T_, M))
    Dt = torch.as_tensor(D, device=dev)
    D1t, D2t = torch.as_tensor(D1, device=dev), torch.as_tensor(D2, device=dev)
    ES, EI, ET, ED1, ED2, EM = (torch.as_tensor(x, device=dev) for x in E)
    EDt = ED1 + ED2

    class Block(nn.Module):
        def __init__(s, d, heads):
            super().__init__()
            s.at = nn.MultiheadAttention(d, heads, batch_first=True)
            s.l1 = nn.LayerNorm(d); s.l2 = nn.LayerNorm(d)
            s.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        def forward(s, q, kv):
            h, _ = s.at(s.l1(q), s.l1(kv), s.l1(kv))
            q = q + h
            return q + s.mlp(s.l2(q))

    class Model(nn.Module):
        def __init__(s):
            super().__init__()
            d = a.d
            s.pos = nn.Embedding(ncell, d)
            s.wemb = nn.Embedding(2, d)                    # wall / floor
            s.mark = nn.Embedding(4, d)                    # none / start / box / goal
            s.role = nn.Embedding(4, d)                    # CoT tokens (4th = duplicated mid)
            s.b1 = Block(d, a.heads); s.b2 = Block(d, a.heads)
            s.scale = nn.Parameter(torch.zeros(()))
            s.Trun = None
        def evolve(s, mz, dyn):
            tok = torch.cat([mz, dyn], 1)
            nd = dyn.shape[1]
            for _ in range(s.Trun or a.T):
                tok = s.b2(s.b1(tok, tok), tok)
            return tok[:, -nd:]
        def forward(s, x1, x2, x3, m):
            B, d = x1.shape[0], a.d
            markmap = torch.zeros(B, ncell, dtype=torch.long, device=x1.device)
            markmap.scatter_(1, x1[:, None], 1); markmap.scatter_(1, x2[:, None], 2)
            markmap.scatter_(1, x3[:, None], 3)
            mz = s.wemb(WALL[m]) + s.mark(markmap) + s.pos.weight[None]
            sp = F.softplus(s.scale)
            if a.mode == "seq":                             # TRUE CoT: one pair per pass
                za = s.evolve(mz, s.role.weight[None, :2].expand(B, -1, -1))       # (start, mid)
                zb = s.evolve(mz, s.role.weight[None, 2:4].expand(B, -1, -1))      # (mid2, goal)
                z = torch.stack([za[:, 0], za[:, 1], zb[:, 0], zb[:, 1]], 1)
                idlogits = torch.einsum("bkd,nd->bkn", z, s.pos.weight) / d ** 0.5
                segs = torch.stack([sp * (za[:, 0] - za[:, 1]).norm(dim=-1),
                                    sp * (zb[:, 0] - zb[:, 1]).norm(dim=-1)], 1)
                return segs, idlogits
            if a.mode == "dupmid":                          # 4 parallel roles, one mid copy per pair
                dyn = s.role.weight[None].expand(B, -1, -1)
                z = s.evolve(mz, dyn)
                idlogits = torch.einsum("bkd,nd->bkn", z, s.pos.weight) / d ** 0.5
                segs = torch.stack([sp * (z[:, 0] - z[:, 1]).norm(dim=-1),
                                    sp * (z[:, 2] - z[:, 3]).norm(dim=-1)], 1)
                return segs, idlogits
            if a.mode == "oracle":                          # ids given: roles start AT their cells
                dyn = torch.stack([s.pos(x1), s.pos(x2), s.pos(x3)], 1) + s.role.weight[None, :3]
            else:                                           # ids must be READ from the marks
                dyn = s.role.weight[None, :3].expand(B, -1, -1)
            z = s.evolve(mz, dyn)
            idlogits = torch.einsum("bkd,nd->bkn", z, s.pos.weight) / d ** 0.5
            if a.mode == "flat":
                segs = (sp * (z[:, 0] - z[:, 2]).norm(dim=-1))[:, None]
            else:
                segs = torch.stack([sp * (z[:, 0] - z[:, 1]).norm(dim=-1),
                                    sp * (z[:, 1] - z[:, 2]).norm(dim=-1)], 1)
            return segs, idlogits

    model = Model().to(dev)
    print(f"{a.mode} params {sum(p.numel() for p in model.parameters())}", flush=True)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    best_c, best_m = float("-inf"), float("inf")
    if a.tcurr:
        caps = [np.percentile(D, q) for q in (25, 50, 75)] + [1e9]
        Ts = [max(1, a.T // 4), max(1, a.T // 2), max(1, 3 * a.T // 4), a.T]
        fr = [0.15, 0.2, 0.25, 0.4]
        stage_idx = [torch.as_tensor(np.where(D <= c)[0], device=dev) for c in caps]
        bounds = np.cumsum([int(f * a.steps) for f in fr])
        print(f"tcurr caps {[round(float(c),1) for c in caps[:3]]}+inf Ts {Ts}", flush=True)

    def ev():
        model.Trun = None; model.eval()
        prs, accs = [], []
        with torch.no_grad():
            for i in range(0, len(ES), 2048):
                segs, il = model(ES[i:i+2048], EI[i:i+2048], ET[i:i+2048], EM[i:i+2048])
                prs.append(segs.sum(1))
                tru = (torch.stack([ES[i:i+2048], EI[i:i+2048], EI[i:i+2048], ET[i:i+2048]], 1)
                       if il.shape[1] == 4 else
                       torch.stack([ES[i:i+2048], EI[i:i+2048], ET[i:i+2048]], 1))
                accs.append((il.argmax(-1) == tru).float().mean(0))
        model.train()
        pr = torch.cat(prs)
        c = float(np.corrcoef(pr.cpu().numpy(), EDt.cpu().numpy())[0, 1])
        mm = float((pr - EDt).abs().mean())
        acc = torch.stack(accs).mean(0)
        return c, mm, [round(float(x), 3) for x in acc]

    for step in range(a.steps):
        for gp in opt.param_groups:
            gp["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
        if a.tcurr:
            st = min(int(np.searchsorted(bounds, step, side="right")), 3)
            model.Trun = Ts[st]
            pool = stage_idx[st]
            b = pool[torch.randint(0, len(pool), (a.bs,), device=dev)]
        else:
            b = torch.randint(0, len(St), (a.bs,), device=dev)
        segs, idl = model(St[b], It[b], Tt[b], Mt[b])
        loss = F.smooth_l1_loss(segs.sum(1), Dt[b])
        if a.segsup and segs.shape[1] == 2:
            loss = loss + F.smooth_l1_loss(segs[:, 0], D1t[b]) + F.smooth_l1_loss(segs[:, 1], D2t[b])
        if aux_on:
            tru = (torch.stack([St[b], It[b], It[b], Tt[b]], 1) if idl.shape[1] == 4
                   else torch.stack([St[b], It[b], Tt[b]], 1))
            loss = loss + a.auxw * F.cross_entropy(idl.reshape(-1, ncell), tru.reshape(-1))
        opt.zero_grad(); loss.backward()
        if a.gradclip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), a.gradclip)
        opt.step()
        if step % max(1, a.steps // 8) == 0:
            print(f"step {step} loss {loss.item():.3f}", flush=True)
        if a.evalevery and step > 0 and step % a.evalevery == 0:
            c, mm, acc = ev()
            best_c, best_m = max(best_c, c), min(best_m, mm)
            print(f"step {step} evalcorr {c:.3f} evalmae {mm:.3f} idacc {acc}", flush=True)
    c, mm, acc = ev()
    print("RESULT " + json.dumps(dict(tag=a.tag, mode=a.mode, G=a.G, T=a.T, d=a.d,
          nmaps=a.nmaps, tcurr=a.tcurr, auxw=a.auxw, steps=a.steps, seed=a.seed,
          test_corr=round(c, 4), test_mae=round(mm, 3), id_acc=acc,
          best_corr=round(max(best_c, c), 4), best_mae=round(min(best_m, mm), 3))), flush=True)


if __name__ == "__main__":
    main()
