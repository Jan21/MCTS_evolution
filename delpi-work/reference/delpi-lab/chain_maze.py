"""Chain-of-dependencies LENGTH GENERALIZATION probe (CoT only, no distances).

Maze with numbered nodes scattered on free cells. A chain runs from the START node
(marked) through consecutively numbered nodes to the FINISH node (marked): if start
carries number 3, the agent visits 4, 5, ... until the finish number, then emits STOP.
Distractor nodes with numbers below the start and ABOVE the finish exist, so stopping
at the marked finish is a real decision. Node numbers are drawn from the full 1..NMAX
range in training (varying starts), so only the SPAN LENGTH is novel at test time.

Model (the user's picked composition mode, sequential per-hop passes): per hop, a
cursor token (initialized at the current node's position embedding) is evolved together
with the grid tokens for --innerT weight-tied iterations; the evolved cursor decodes
the NEXT node's cell id over ncell+1 classes (last = STOP). Teacher forcing in
training; free-run at eval (cursor moves to its own prediction), measuring the correct
prefix length per chain.

Train chains: --trainlo..--trainhi segments. Test chains: 2..--testhi (default 20 =
2x). RESULT reports, per test-length bucket: exact full-chain+stop rate and mean
correct-prefix fraction.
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
    return wall


def make_example(a, rng, wall, nseg, gaps=0):
    """place span nodes + distractors; return channels + target ids. gaps=1: chain
    numbers are increasing with random gaps (1..3), so the agent must SEARCH for the
    next-lowest greater number instead of looking up current+1."""
    G = a.G
    free = [(r, c) for r in range(G) for c in range(G) if not wall[r, c]]
    if gaps:
        deltas = rng.integers(1, 4, nseg)
        width = int(deltas.sum())
        s = int(rng.integers(1, max(2, a.nmax - width)))
        chain = [s] + list(s + np.cumsum(deltas))
        e = chain[-1]
    else:
        s = int(rng.integers(1, a.nmax - nseg + 1))        # start number; span fits in 1..nmax
        e = s + nseg                                        # finish number
        chain = list(range(s, e + 1))
    lo_d = [n for n in range(max(1, s - 3), s)]             # distractors below
    hi_d = [n for n in range(e + 1, min(a.nmax, e + 3) + 1)]   # distractors ABOVE finish
    nums = chain + lo_d + hi_d
    cells = [free[i] for i in rng.choice(len(free), len(nums), replace=False)]
    numch = np.zeros(G * G, np.int64)                       # 0 = no node, else the number
    markch = np.zeros(G * G, np.int64)                      # 0 none / 1 start / 2 finish
    cid = {}
    for n, (r, c) in zip(nums, cells):
        numch[r * G + c] = n
        cid[n] = r * G + c
    markch[cid[s]] = 1; markch[cid[e]] = 2
    target = [cid[n] for n in chain[1:]] + [G * G]          # next ids then STOP
    return numch, markch, cid[s], target


def build_split(a, rng, nmaps, lens, gaps=0):
    NUM, MRK, ST, TGT, L = [], [], [], [], []
    for m in range(nmaps):
        wall = carve_maze(a.G, np.random.default_rng(rng.integers(1 << 30)))
        nseg = int(lens[rng.integers(len(lens))])
        numch, markch, st, tgt = make_example(a, rng, wall, nseg, gaps)
        wl = wall.reshape(-1).astype(np.int64)
        NUM.append(numch); MRK.append(markch); ST.append(st); L.append(nseg)
        TGT.append(tgt + [-1] * (a.testhi + 1 - len(tgt)))
        MRK[-1] = markch; NUM[-1] = numch
        if m == 0: pass
        WALLS.append(wl)
    return (np.stack(NUM), np.stack(MRK), np.array(ST), np.array(TGT), np.array(L))


WALLS = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", type=int, default=15)
    ap.add_argument("--nmax", type=int, default=24, help="node-number vocabulary (all seen in training)")
    ap.add_argument("--trainlo", type=int, default=2)
    ap.add_argument("--trainhi", type=int, default=10)
    ap.add_argument("--testhi", type=int, default=20)
    ap.add_argument("--nmaps", type=int, default=60000, help="training examples (one chain per maze)")
    ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--innerT", type=int, default=4, help="evolution iterations per hop")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--gradclip", type=float, default=1.0)
    ap.add_argument("--evalevery", type=int, default=3000)
    ap.add_argument("--nevals", type=int, default=500, help="test examples per interim eval")
    ap.add_argument("--freerun_mix", type=float, default=0.0,
                    help="prob of using OWN prediction as the next cursor during training")
    ap.add_argument("--nodistract", type=int, default=0)
    ap.add_argument("--gaps", type=int, default=0, help="train chains with number gaps (1..3)")
    ap.add_argument("--testgaps", type=int, default=-1, help="test-chain gaps (-1 = same as --gaps)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ncell = a.G * a.G; STOP = ncell

    global WALLS
    if a.nodistract:                                        # ablation: span nodes only
        import types
        def make_nd(a_, rng_, wall, nseg, gaps=0):
            G = a_.G
            free = [(r, c) for r in range(G) for c in range(G) if not wall[r, c]]
            s = int(rng_.integers(1, a_.nmax - nseg + 1)); e = s + nseg
            nums = list(range(s, e + 1))
            cells = [free[i] for i in rng_.choice(len(free), len(nums), replace=False)]
            numch = np.zeros(G * G, np.int64); markch = np.zeros(G * G, np.int64); cid = {}
            for n, (r, c) in zip(nums, cells):
                numch[r * G + c] = n; cid[n] = r * G + c
            markch[cid[s]] = 1; markch[cid[e]] = 2
            return numch, markch, cid[s], [cid[n] for n in range(s + 1, e + 1)] + [G * G]
        globals()["make_example"] = make_nd
    WALLS.clear()
    tg = a.gaps if a.testgaps < 0 else a.testgaps
    if a.gaps or tg:
        assert a.nmax >= 3 * a.testhi + 8, "--nmax must cover max gapped span (3*testhi+8)"
    trN, trM, trS, trT, trL = build_split(a, rng, a.nmaps, list(range(a.trainlo, a.trainhi + 1)),
                                          gaps=a.gaps)
    trW = np.stack(WALLS); WALLS.clear()
    teN, teM, teS, teT, teL = build_split(a, np.random.default_rng(a.seed + 7), a.ntest,
                                          list(range(2, a.testhi + 1)), gaps=tg)
    teW = np.stack(WALLS); WALLS.clear()
    print(f"train {len(trN)} (len {a.trainlo}-{a.trainhi})  test {len(teN)} (len 2-{a.testhi})", flush=True)
    tt = lambda x: torch.as_tensor(x, device=dev)
    trN, trM, trS, trT, trL, trW = map(tt, (trN, trM, trS, trT, trL, trW))
    teN, teM, teS, teT, teL, teW = map(tt, (teN, teM, teS, teT, teL, teW))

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
            s.wemb = nn.Embedding(2, d)
            s.numemb = nn.Embedding(a.nmax + 1, d)          # 0 = no node
            s.markemb = nn.Embedding(3, d)                  # none / start / finish
            s.curs = nn.Parameter(torch.randn(d) * 0.02)
            s.b1 = Block(d, a.heads); s.b2 = Block(d, a.heads)
            s.stopemb = nn.Parameter(torch.randn(d) * 0.02)   # decode target for STOP
        def grid(s, W, N, M):
            return s.wemb(W) + s.numemb(N) + s.markemb(M) + s.pos.weight[None]
        def hop(s, mz, cur):
            """one CoT hop: cursor at cell `cur` -> logits over ncell+1 (next id or STOP)."""
            B = mz.shape[0]
            c = (s.pos(cur) + s.curs)[:, None]
            tok = torch.cat([mz, c], 1)
            for _ in range(a.innerT):
                tok = s.b2(s.b1(tok, tok), tok)
            z = tok[:, -1]
            table = torch.cat([s.pos.weight, s.stopemb[None]], 0)
            return torch.einsum("bd,nd->bn", z, table) / a.d ** 0.5

    model = Model().to(dev)
    print(f"params {sum(p.numel() for p in model.parameters())}", flush=True)
    opt = torch.optim.Adam(model.parameters(), a.lr)

    def freerun(n=None):
        """free-run on test; returns per-example correct-prefix count and exact flag."""
        model.eval()
        idx = torch.arange(len(teN) if n is None else min(n, len(teN)), device=dev)
        pref = torch.zeros(len(idx), device=dev)
        alive = torch.ones(len(idx), dtype=torch.bool, device=dev)
        exact = torch.zeros(len(idx), dtype=torch.bool, device=dev)
        cur = teS[idx].clone()
        with torch.no_grad():
            mz = model.grid(teW[idx], teN[idx], teM[idx])
            for t in range(a.testhi + 1):
                lg = model.hop(mz, cur.clamp(max=ncell - 1))
                pred = lg.argmax(-1)
                tgt = teT[idx, t]
                has = tgt >= 0
                ok = alive & has & (pred == tgt)
                stophit = ok & (tgt == STOP)
                exact |= stophit
                pref += (ok & (tgt != STOP)).float()
                alive = ok & (tgt != STOP)
                cur = torch.where(alive, pred.clamp(max=ncell - 1), cur)
                if not alive.any(): break
        model.train()
        L = teL[idx].float()
        return pref, exact, L

    def evreport(n=None):
        pref, exact, L = freerun(n)
        out = {}
        buckets = [(2, 10)] + [(lo, min(lo + 4, a.testhi)) for lo in range(11, a.testhi + 1, 5)]
        for lo, hi in buckets:
            m = (L >= lo) & (L <= hi)
            if m.any():
                out[f"len{lo}-{hi}"] = dict(exact=round(float(exact[m].float().mean()), 3),
                                            prefix=round(float((pref[m] / L[m]).mean()), 3),
                                            n=int(m.sum()))
        return out

    for step in range(a.steps):
        for gp in opt.param_groups:
            gp["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
        b = torch.randint(0, len(trN), (a.bs,), device=dev)
        mz = model.grid(trW[b], trN[b], trM[b])
        cur = trS[b].clone()
        loss = torch.zeros((), device=dev)
        nse = 0
        maxlen = int(trL[b].max()) + 1
        for t in range(maxlen):
            tgt = trT[b, t]
            has = tgt >= 0
            if not has.any(): break
            lg = model.hop(mz, cur)
            loss = loss + F.cross_entropy(lg[has], tgt[has])
            nse += 1
            nxt = tgt.clamp(min=0, max=ncell - 1)
            if a.freerun_mix > 0 and np.random.random() < a.freerun_mix:
                nxt = torch.where(has, lg.argmax(-1).clamp(max=ncell - 1), nxt)
            cur = torch.where(has & (tgt != STOP), nxt, cur)
        loss = loss / max(1, nse)
        opt.zero_grad(); loss.backward()
        if a.gradclip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), a.gradclip)
        opt.step()
        if step % max(1, a.steps // 10) == 0:
            print(f"step {step} loss {loss.item():.3f}", flush=True)
        if a.evalevery and step > 0 and step % a.evalevery == 0:
            print(f"step {step} " + json.dumps(evreport(a.nevals)), flush=True)
    rep = evreport()
    pref, exact, L = freerun()
    print("RESULT " + json.dumps(dict(tag=a.tag, G=a.G, innerT=a.innerT, d=a.d,
          trainhi=a.trainhi, testhi=a.testhi, nmaps=a.nmaps, freerun_mix=a.freerun_mix,
          nodistract=a.nodistract, steps=a.steps, seed=a.seed,
          exact_all=round(float(exact.float().mean()), 3), by_len=rep)), flush=True)


if __name__ == "__main__":
    main()
