"""Corner transplant: for n = k^2 + d, replace the b x b corner of the k x k
grid by the layout of m = b^2 + d squares (our best known layout for that m),
placed with its bounding box anchored at the corner.  Then

    L_new = k + (L_m - b)          (provided d <= 2b so the block fits the fringe)

This is a shorter load-bearing chain: the span is set by the corner block's
fringe instead of by the tilted lattice.  Pure evaluation, no optimisation.
"""
import sys, math
import numpy as np, pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else "campaign/work/m_1209_final.csv"
df = pd.read_csv(CSV)
groups = {int(n): g for n, g in df.groupby("n")}


def layout(n):
    g = groups[n]
    return np.stack([g.x.values.astype(float), g.y.values.astype(float),
                     g.angle.values.astype(float)], 1)


def ext(P):
    u = np.stack([np.cos(P[:, 2]), np.sin(P[:, 2])], 1)
    v = np.stack([-np.sin(P[:, 2]), np.cos(P[:, 2])], 1)
    hw = 0.5 * (np.abs(u[:, 0]) + np.abs(v[:, 0]))
    hh = 0.5 * (np.abs(u[:, 1]) + np.abs(v[:, 1]))
    return max((P[:, 0] + hw).max() - (P[:, 0] - hw).min(),
               (P[:, 1] + hh).max() - (P[:, 1] - hh).min())


f_cache = {}
gain = 0.0
rows = []
for n in range(2, 1001):
    P = layout(n)
    L0 = ext(P)
    k = int(math.isqrt(n)); d = n - k * k
    best = (L0, None, None)
    bmin = int(math.ceil(math.sqrt(d))) if d > 0 else 1
    for b in range(max(bmin, 1), 32):
        m = b * b + d
        if m > 1000 or m >= n:
            break
        if m not in f_cache:
            f_cache[m] = ext(layout(m))
        f = f_cache[m] - b
        if f < -1e-9:
            continue
        Ln = k + f
        if Ln < best[0] - 1e-12:
            best = (Ln, b, m)
    if best[1] is not None:
        rows.append((n, k, d, L0, best[0], best[1], best[2], best[0] - L0))
        gain += (best[0] / math.sqrt(n)) - (L0 / math.sqrt(n))

print("n     k   d    L_inc        L_corner     b   m    dL        dscore")
for r in sorted(rows, key=lambda z: z[7])[:40]:
    print("%4d %3d %3d  %.9f  %.9f  %2d %4d  %+.3e  %+.2e" %
          (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[4] / math.sqrt(r[0]) - r[3] / math.sqrt(r[0])))
print("\nimproving puzzles: %d / 999" % len(rows))
print("total score gain if applied everywhere: %+.6f" % gain)
