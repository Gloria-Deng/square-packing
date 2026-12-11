"""Tighten the incumbent after the (1+1e-8) inflation used to clear 1e-11
overlaps.  For every puzzle the smallest uniform scale of the centre
coordinates is computed in closed form:

    q_ij(s) = s*|d_ij . w| - (r_i + r_j)          (gap along axis w)
    s_ij    = min_w (r_i + r_j + GAP) / |d_ij . w|  (smallest s keeping the pair)
    s*      = max_ij s_ij                          (smallest feasible global s)

Only pairs already in near_pairs matter; every other pair has a much larger
s_ij.  Puzzles whose s* is below 1 are scaled, written out, and certified with
the official metric; anything the metric rejects is kept verbatim.

usage: repair3.py <in.csv> <out.csv> <report.txt> <lo> <hi>
"""
import sys, math
import numpy as np
import pandas as pd
import contactlp as C
import geometry as OV

GAP = 1e-9


def radv(a, th):
    d = a - th
    return 0.5 * (np.abs(np.cos(d)) + np.abs(np.sin(d)))


def s_star(P, pairs):
    i, j = pairs[:, 0], pairs[:, 1]
    u, v = C.axes(P[:, 2])
    d = P[j, :2] - P[i, :2]
    best = np.full(len(i), 1e18)
    for w in (u[i], v[i], u[j], v[j]):
        pr = np.abs(np.einsum("ij,ij->i", d, w))
        a = np.arctan2(w[:, 1], w[:, 0])
        H = radv(a, P[i, 2]) + radv(a, P[j, 2])
        np.minimum(best, (H + GAP) / np.maximum(pr, 1e-12), out=best)
    return float(best.max())


def main():
    src, dst, rep, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
    df = pd.read_csv(src, dtype=str)
    out_parts, gains = [], []
    for n in range(int(lo), int(hi) + 1):
        g = df[df.n == str(n)].sort_values("square_id", key=lambda s: s.astype(int))
        if len(g) == 0:
            continue
        P = np.stack([g.x.astype(float), g.y.astype(float), g.angle.astype(float)], 1)
        L0 = C.extent_L(P)
        pairs = np.array(C.near_pairs(P), dtype=int)
        s = s_star(P, pairs) if len(pairs) else 1.0
        if s >= 1.0:
            Q = P; L1 = L0; rows = g.copy(); rows["id"] = 0
            reason = "unchanged"
        else:
            Q = P.copy(); Q[:, 0] *= s; Q[:, 1] *= s
            L1 = C.extent_L(Q)
            rows = pd.DataFrame({"id": 0, "n": n, "square_id": np.arange(n),
                                 "x": [repr(float(v)) for v in Q[:, 0]],
                                 "y": [repr(float(v)) for v in Q[:, 1]],
                                 "angle": [g.angle.values[k] for k in range(n)]})
            r = OV.evaluate_single_puzzle(n, rows.to_dict("records"))
            reason = r[3] if len(r) > 3 else str(r)
            if reason != "ok":
                Q = P; L1 = L0; rows = g.copy(); rows["id"] = 0
                reason = "kept original " + reason[:40]
        gains.append((L0 - L1, n, L0, L1, s, reason))
        out_parts.append(rows)
        if n % 50 == 0:
            print("n=%d done" % n, flush=True)
    out = pd.concat(out_parts, ignore_index=True)
    out["id"] = np.arange(len(out))
    out.to_csv(dst, index=False, float_format="%s")
    tot = sum(x[0] / math.sqrt(x[1]) for x in gains)
    with open(rep, "w") as f:
        f.write("puzzles %d  score gain %.6e  changed %d\n"
                % (len(gains), tot, len([x for x in gains if x[5] == "ok"])))
        for (d, n, L0, L1, s, reason) in sorted(gains, reverse=True):
            if d > 1e-12:
                f.write("n=%4d dL=%.3e s=%.15f L0=%.9f L1=%.9f %s\n" % (n, -d, s, L0, L1, reason))
        bad = [x for x in gains if x[5] not in ("ok", "unchanged")]
        f.write("bad: %d\n" % len(bad))
        for b in bad[:10]:
            f.write("  n=%d %s\n" % (b[1], b[5]))
    print("score gain %.6e  changed %d  bad %d"
          % (tot, len([x for x in gains if x[5] == "ok"]),
             len([x for x in gains if x[5] not in ("ok", "unchanged")])), flush=True)


if __name__ == "__main__":
    main()
