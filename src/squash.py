"""Finite-amplitude squeeze: squash one direction, then rebuild the contacts
with Gauss-Newton.  A first-order rigid packing can still admit a finite jump
to a different jam; this is the only escape our LP cannot see.

usage: squash.py <csv> <n> <axis 0|1> <steps>
"""
import sys
import numpy as np
import contactlp as C

csv, n = sys.argv[1], int(sys.argv[2])
axis = int(sys.argv[3]) if len(sys.argv) > 3 else 1
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 12

P = C.load_puzzle(csv, n)
L0 = C.extent_L(P)
Lbest = L0
best_P = P.copy()
pairs = C.near_pairs(P)
print("n=%d L0=%.9f axis=%d" % (n, L0, axis))

d = 0.004
for s in range(steps):
    c = P[:, :2].mean(0)
    Q = P.copy()
    Q[:, axis] = c[axis] + (Q[:, axis] - c[axis]) * (1.0 - d)
    # contacts that the squash has closed or created
    pr = C.near_pairs(Q)
    tgt = []
    for (i, j) in pr:
        q, (a, owner, sig) = C.pair_axis(Q, i, j)
        if q < 0.02:
            tgt.append((i, j, a, owner, sig))
    R, L1, _ = C.gn_contacts(Q, tgt, pr, max_outer=30, tr=0.006)
    ok, bad = C.feasible(R, C.near_pairs(R), m=1e-10)
    print("  step%d d=%.4f targets=%d -> L=%.9f (dL=%+.2e) feasible=%s %s"
          % (s, d, len(tgt), L1, L1 - Lbest, ok, "" if ok else bad))
    if ok and L1 < Lbest - 1e-9:
        P, Lbest, best_P = R, L1, R.copy()
        pairs = C.near_pairs(P)
    else:
        d *= 0.5
        if d < 1e-3:
            print("  shrinking exhausted")
            break
print("final L=%.9f (d=%+.3e)" % (Lbest, Lbest - L0))
np.save("/tmp/squash_%d_%d.npy" % (n, axis), best_P)
