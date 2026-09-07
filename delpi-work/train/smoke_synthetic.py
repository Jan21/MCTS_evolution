"""CPU smoke test for the delpi_simple trainer.

Builds a tiny synthetic dataset in the SPEC §6 format (12 boards: border walls
plus a few random interior segments; instances with plausible, internally
consistent fields and d_star = 3 -- the plans are NOT true optima, this only
exercises the pipeline), then runs cot_rr.py for a handful of steps on CPU in
both modes and asserts the run completes, every metric is finite and the
RESULT line parses.

  python3 smoke_synthetic.py [--steps 30] [--keep] [--no-bench]

`--bench` (on by default) additionally times the DEFAULT model geometry
(d 128 / heads 4 / innerT 4) at a small batch so the per-step CPU cost can be
extrapolated to a GPU run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as ddata  # noqa: E402

N = 16
NCELL = N * N
MIRROR = {"N": ("S", 0, -1), "S": ("N", 0, +1), "E": ("W", +1, 0), "W": ("E", -1, 0)}


def make_board(env_id: int, split: str, rng: np.random.Generator, nseg: int = 12) -> dict:
    cells = [set() for _ in range(NCELL)]
    for x in range(N):
        cells[0 * N + x].add("N")
        cells[(N - 1) * N + x].add("S")
    for y in range(N):
        cells[y * N + 0].add("W")
        cells[y * N + N - 1].add("E")
    placed = 0
    while placed < nseg:
        x = int(rng.integers(N))
        y = int(rng.integers(N))
        d = "NSEW"[int(rng.integers(4))]
        if d == "E" and x == N - 1 or d == "W" and x == 0:
            continue
        if d == "S" and y == N - 1 or d == "N" and y == 0:
            continue
        if d in cells[y * N + x]:
            continue
        md, dx, dy = MIRROR[d]
        cells[y * N + x].add(d)
        cells[(y + dy) * N + (x + dx)].add(md)
        placed += 1
    return {"env_id": env_id, "n": N,
            "grid_data": ["".join(sorted(c)) for c in cells], "split": split}


def make_instance(env_id: int, split: str, rng: np.random.Generator) -> dict:
    ids = rng.choice(NCELL, size=5, replace=False)
    p1, p2, T, S, B = (int(v) for v in ids)
    xy = lambda c: [c % N, c // N]                                  # noqa: E731
    return {
        "env_id": env_id,
        "robots": [xy(p1), xy(p2)],
        "target": xy(T),
        "d_star": 3,
        "bottleneck": xy(B),
        "support": xy(S),
        "dep_dir": int(rng.integers(4)),
        "helper_slides": 1,
        "mover_pre": 0,
        "mover_post": 1,
        "n_optimal_paths": 1,
        "moves": [[1, int(rng.integers(4))], [0, int(rng.integers(4))],
                  [0, int(rng.integers(4))]],
        "cot": [p1, T, p2, S, p1, B],
        "split": split,
    }


def build_dataset(out_dir: str, seed: int = 0, nboards: int = 12, per_board: int = 6) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    splits = ["train"] * (nboards - 4) + ["val"] * 2 + ["test"] * 2
    boards, insts = [], []
    for env_id, sp in enumerate(splits):
        boards.append(make_board(env_id, sp, rng))
        for _ in range(per_board):
            insts.append(make_instance(env_id, sp, rng))
    with open(os.path.join(out_dir, "boards.jsonl"), "w") as fh:
        for b in boards:
            fh.write(json.dumps(b) + "\n")
    with open(os.path.join(out_dir, "instances.jsonl"), "w") as fh:
        for r in insts:
            fh.write(json.dumps(r) + "\n")
    man = {"synthetic": True, "seed": seed, "n": N, "boards": len(boards),
           "instances": len(insts), "tier": "smoke",
           "splits": {s: splits.count(s) for s in ("train", "val", "test")}}
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(man, fh, indent=2)
    return man


def finite(x) -> bool:
    if isinstance(x, bool) or x is None:
        return True
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    if isinstance(x, list):
        return all(finite(v) for v in x)
    if isinstance(x, dict):
        return all(finite(v) for v in x.values())
    return True


def run_trainer(argv, label: str) -> dict:
    cmd = [sys.executable, os.path.join(HERE, "cot_rr.py")] + argv
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "8"))
    pr = subprocess.run(cmd, capture_output=True, text=True, env=env)
    sys.stdout.write(pr.stdout)
    if pr.returncode != 0:
        sys.stdout.write(pr.stderr)
        raise AssertionError(f"{label}: exit {pr.returncode}")
    lines = [l for l in pr.stdout.splitlines() if l.startswith("RESULT ")]
    assert len(lines) == 1, f"{label}: expected one RESULT line, got {len(lines)}"
    res = json.loads(lines[0][len("RESULT "):])
    assert finite(res["test"]), f"{label}: non-finite test metrics {res['test']}"
    assert finite(res["val_history"]), f"{label}: non-finite val metrics"
    for k in ("acc_tok", "acc_S", "acc_B", "exact6"):
        assert k in res["test"], f"{label}: missing metric {k}"
    assert len(res["test"]["acc_tok"]) == 6
    print(f"[{label}] ok in {time.time() - t:.1f}s  "
          f"sec_per_step {res['sec_per_step']}  test {json.dumps(res['test'])}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--evalevery", type=int, default=10)
    ap.add_argument("--bench-steps", type=int, default=3)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--tmp", default=None)
    a = ap.parse_args()

    root = a.tmp or tempfile.mkdtemp(prefix="delpi_smoke_")
    os.makedirs(root, exist_ok=True)
    dd = os.path.join(root, "data")
    man = build_dataset(dd)
    print(f"synthetic dataset {dd}: {json.dumps(man)}", flush=True)

    ds = ddata.DelpiData(dd)
    print("loader summary " + json.dumps(ds.summary()), flush=True)
    print("wall-id vs simulate.wall_sets: boards checked =",
          ddata.selftest_wall_ids(ds.boards_raw, 4), flush=True)
    print("FastPhysics vs simulate.slide: slides checked =",
          ddata.selftest_physics(ds.boards_raw, 2), flush=True)

    common = ["--data-dir", dd, "--device", "cpu",
              "--results-dir", os.path.join(root, "results"),
              "--evaln", "24", "--testn", "24", "--evalbs", "32"]
    out = {}
    for mode in ("seq", "par"):
        out[mode] = run_trainer(common + [
            "--mode", mode, "--tag", f"smoke_{mode}",
            "--out-dir", os.path.join(root, "ckpt", mode),
            "--steps", str(a.steps), "--evalevery", str(a.evalevery),
            "--bs", "8", "--d", "32", "--heads", "2", "--innerT", "2",
            "--warmup", "10", "--physn", "12", "--physn-final", "24",
        ], f"smoke-{mode}")
        rp = os.path.join(root, "results", f"smoke_{mode}.json")
        assert os.path.exists(rp), f"missing {rp}"
        json.load(open(rp))

    bench = {}
    if not a.no_bench:
        for mode in ("seq", "par"):
            r = run_trainer(common + [
                "--mode", mode, "--tag", f"bench_{mode}",
                "--out-dir", os.path.join(root, "ckpt", "bench_" + mode),
                "--steps", str(a.bench_steps), "--evalevery", "0",
                "--bs", "8", "--d", "128", "--heads", "4", "--innerT", "4",
                "--warmup", "10", "--physn", "0", "--physn-final", "8",
                "--evaln", "8", "--testn", "8",
            ], f"bench-{mode}")
            bench[mode] = r["sec_per_step"]

    print("\n==== SMOKE SUMMARY ====")
    print(json.dumps({
        "tmp": root,
        "smoke_sec_per_step_cpu": {m: out[m]["sec_per_step"] for m in out},
        "smoke_cfg": "d32 heads2 innerT2 bs8",
        "bench_sec_per_step_cpu": bench,
        "bench_cfg": f"d128 heads4 innerT4 bs8 (x16 for bs128)",
        "smoke_test_metrics": {m: out[m]["test"] for m in out},
    }, indent=2))
    print("SMOKE OK", flush=True)
    if not a.keep and a.tmp is None:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
