"""HPC search driver: rotation-enabled shrink/resolve SA on all non-trivial
puzzles, seeded from the current submission, then merge + official float64
certification of every changed puzzle.

Usage: python search_job.py [seconds_per_run] [seeds] [workers]
Writes out_v10.csv, v10_summary.txt in the job directory.
"""
import csv
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geometry as M
from geometry import corners, pair_separation, dilate, is_valid

SUB = os.path.join(HERE, "submission_v9.csv")
OUT = os.path.join(HERE, "out_v10.csv")
SUM = os.path.join(HERE, "v10_summary.txt")
SA = os.path.join(HERE, "sa_pack")


def side_L(sol):
    cs = corners(sol).reshape(-1, 2)
    return max(cs[:, 0].max() - cs[:, 0].min(), cs[:, 1].max() - cs[:, 1].min())


def run_one(task):
    n, seed, secs = task
    pin = os.path.join(HERE, "packs", f"in_{n}.csv")
    pout = os.path.join(HERE, "packs", f"out_{n}_{seed}.csv")
    try:
        r = subprocess.run([SA, str(n), str(seed), str(secs), "1e-9", pin, pout, "1"],
                           capture_output=True, text=True, timeout=secs * 3 + 60)
        parts = r.stdout.strip().split()
        if len(parts) >= 5 and parts[4] == "1":
            return (n, seed, float(parts[2]), float(parts[3]), pout)
    except Exception:
        pass
    return None


def main():
    secs = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    t0 = time.time()
    sub = pd.read_csv(SUB)
    os.makedirs(os.path.join(HERE, "packs"), exist_ok=True)
    base = {}
    for n, g in sub.groupby("n"):
        g = g.sort_values("square_id")
        P = g[["x", "y", "angle"]].to_numpy(float)
        base[n] = (side_L(P), P)
        np.savetxt(os.path.join(HERE, "packs", f"in_{n}.csv"), P, fmt="%.17g", delimiter=",")
    # priority: non-perfect squares with score > 0.006 (most headroom), skip tiny n (<25 solved)
    pri = []
    for n in range(25, 1001):
        k = math.isqrt(n)
        if k * k == n:
            continue
        sc = base[n][0] / math.sqrt(n) - 1
        if sc > 0.006:
            pri.append((n, sc))
    pri.sort(key=lambda t: -t[1])
    # cap so that 8 workers x 20h can cover with margin
    budget_s = 19 * 3600
    cap = max(20, int(budget_s * workers / (secs * seeds * 2.0)))
    pri = pri[:cap]
    if os.environ.get("SMOKE"):
        pri = pri[:2]
    lines = [f"puzzles={len(pri)} secs={secs} seeds={seeds} workers={workers}"]
    print(lines[0], flush=True)
    tasks = [(n, s, secs) for n, _ in pri for s in range(1, seeds + 1)]
    best = {}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            done += 1
            r = fut.result()
            if r:
                n, seed, oldL, newL, path = r
                if n not in best or newL < best[n][0]:
                    best[n] = (newL, path)
            if done % 50 == 0:
                print(f"done {done}/{len(tasks)} improved={len(best)} elapsed={time.time()-t0:.0f}s", flush=True)
    # merge improvements that survive an independent float64 check + dilation
    rows = []
    changed = []
    for n, (newL, path) in sorted(best.items()):
        P = np.loadtxt(path, delimiter=",")
        P = P.reshape(-1, 3)
        if len(P) != n:
            continue
        P = dilate(P, 1e-10)
        L = side_L(P)
        if L < base[n][0] - 1e-7 and is_valid(P, tol=-1e-8):
            g = sub[sub.n == n].sort_values("square_id").copy()
            g[["x", "y", "angle"]] = P
            rows.append(g)
            changed.append((n, base[n][0], L))
        else:
            rows.append(sub[sub.n == n])
    for n in range(1, 1001):
        if n not in best:
            rows.append(sub[sub.n == n])
    cand = pd.concat(rows, ignore_index=True)
    cand = cand.sort_values(["n", "square_id"]).reset_index(drop=True)
    cand["id"] = range(len(cand))
    cand = cand[["id", "n", "square_id", "x", "y", "angle"]]
    cand.to_csv(OUT, index=False)
    lines.append(f"improved_puzzles={len(changed)}")
    for n, o, nw in changed:
        lines.append(f"  n={n} old={o:.9f} new={nw:.9f} gain={(o-nw)/math.sqrt(n):.9f}")
    # official certification of changed puzzles in the float64 realm
    if changed:
        ns = [c[0] for c in changed]
        c2 = pd.read_csv(OUT)
        text = c2[c2.n.isin(ns)].sort_values(["n", "square_id"]).to_csv(index=False)
        puzzles = M._parse_submission_csv(text)
        total, results = M._evaluate_puzzles_parallel(puzzles, set(ns))
        bad = [n for n, sc, L, msg in results if msg != "ok"]
        lines.append(f"float64_certified={len(results)} rejected={len(bad)} {bad}")
        if bad:
            for n in bad:
                cand = cand[cand.n != n]
                cand = pd.concat([cand, sub[sub.n == n]])
            cand = cand.sort_values(["n", "square_id"]).reset_index(drop=True)
            cand["id"] = range(len(cand))
            cand = cand[["id", "n", "square_id", "x", "y", "angle"]]
            cand.to_csv(OUT, index=False)
    lines.append(f"total_gain={sum((c[1]-c[2])/math.sqrt(c[0]) for c in changed):.9f}")
    with open(SUM, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
