"""Rotation scan: is any puzzle's bounding box smaller after a rigid rotation?

For direction u(t), the support of the packing is h(t)=max_i(c_i.u + r_i(u)).
Rotating the packing by -t turns the x-extent into h(t)+h(t+pi), the y-extent
into h(t+pi/2)+h(t+3pi/2).  Scanning t tells whether any rigid rotation shrinks
max(extent).  Purely diagnostic; a rotation is always feasible.
"""
import pandas as pd, numpy as np, math, sys

d = pd.read_csv(sys.argv[1])
TH = np.linspace(0, 2 * math.pi, 1440, endpoint=False)
u = np.stack([np.cos(TH), np.sin(TH)], 1)          # (T,2)
best_gain = []
for n, q in d.groupby("n"):
    c = np.stack([q.x.values, q.y.values], 1)
    th = q.angle.values
    us = np.stack([np.cos(th), np.sin(th)], 1)
    vs = np.stack([-np.sin(th), np.cos(th)], 1)
    # r_i(u_t) = 0.5(|u_t.u_i| + |u_t.v_i|)
    ru = 0.5 * (np.abs(us @ u.T) + np.abs(vs @ u.T))     # (n,T)
    proj = c @ u.T                                        # (n,T)
    h = (proj + ru).max(0)                                # (T,)
    T = len(TH); k = T // 4
    Lx = h + np.roll(h, -T // 2)
    Ly = np.roll(h, -k) + np.roll(h, -3 * k)
    L = np.maximum(Lx, Ly)
    L0 = L[0]
    j = int(np.argmin(L))
    best_gain.append((n, L0, float(L[j]), float(TH[j])))
g = np.array([[a[1] - a[2]] for a in best_gain]).ravel()
print("puzzles with rotation gain > 1e-9: %d / %d" % (int((g > 1e-9).sum()), len(g)))
print("max gain %.3e   sum gain %.3e   sum score gain %.3e"
      % (g.max(), g.sum(), sum((a[1] - a[2]) / math.sqrt(a[0]) for a in best_gain)))
for a in sorted(best_gain, key=lambda z: -(z[1] - z[2]))[:8]:
    print("  n=%4d L0=%.9f Lrot=%.9f d=%.2e theta=%.5f" % (a[0], a[1], a[2], a[1] - a[2], a[3]))
