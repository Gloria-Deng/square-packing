"""Anisotropic compaction: shrink ONE side of the box, keep the other free.

The uniform-t LP stops at t=0 as soon as one direction is jammed, even if the
other direction can still move.  Here the width is shrunk alone (free centre),
then the height, then repeat; each accepted step changes the contact graph,
which is the only way a first-order rigid packing can still travel.

usage: aniso.py <csv> <n> <rounds>
"""
import sys, math
import numpy as np
import contactlp as C
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

csv, n = sys.argv[1], int(sys.argv[2])
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 6
P = C.load_puzzle(csv, n)
L0 = C.extent_L(P)


def build(P, axis):
    """maximise w = shrink of the chosen axis, other axis and centre free
    but the other axis is not allowed to grow (rows extT/extB with w=0)."""
    n_ = len(P)
    u, v = C.axes(P[:, 2])
    hw = 0.5 * (np.abs(u[:, 0]) + np.abs(v[:, 0]))
    hh = 0.5 * (np.abs(u[:, 1]) + np.abs(v[:, 1]))
    hs = (hw, hh)
    h = hs[axis]
    o = 1 - axis
    lo = (P[:, axis] - h).min(); hi = (P[:, axis] + h).max(); W0 = hi - lo
    Yo_max = (P[:, o] + hs[o]).max(); Yo_min = (P[:, o] - hs[o]).min()
    nv = 4 * n_ + 2          # dx, dy, dth, u, c, w
    IU = 3 * n_; IC = 4 * n_; IW = 4 * n_ + 1
    Ar, Ac, Av, Ab = [], [], [], []
    rid = 0

    def ineq(d, rhs):
        nonlocal rid
        for k, val in d.items():
            Ar.append(rid); Ac.append(k); Av.append(val)
        Ab.append(rhs); rid += 1

    for i in range(n_):
        di = i if axis == 0 else n_ + i
        do = n_ + i if axis == 0 else i
        # moving axis: shrink, free centre
        ineq({di: 1.0, IU + i: 0.5, IC: -1.0, IW: 0.5}, W0 / 2 - P[i, axis] - h[i])
        ineq({di: -1.0, IU + i: 0.5, IC: 1.0, IW: 0.5}, P[i, axis] - h[i] + W0 / 2)
        # frozen axis: must stay inside the old extent
        ineq({do: 1.0, IU + i: 0.5}, Yo_max - P[i, o] - hs[o][i])
        ineq({do: -1.0, IU + i: 0.5}, P[i, o] - hs[o][i] - Yo_min)
        ineq({2 * n_ + i: 1.0, IU + i: -1.0}, 0.0)
        ineq({2 * n_ + i: -1.0, IU + i: -1.0}, 0.0)

    pairs = C.near_pairs(P)
    for (i, j) in pairs:
        for (q0, a, owner) in C.axis_rows(P, i, j, C.NEAR):
            g = C.smooth_coeffs(P, i, j, a)
            ineq({i: -g[0], n_ + i: -g[1], 2 * n_ + i: -g[2],
                  j: -g[3], n_ + j: -g[4], 2 * n_ + j: -g[5],
                  IU + i: 0.5, IU + j: 0.5}, max(q0, 0.0))

    A = coo_matrix((Av, (Ar, Ac)), shape=(rid, nv)).tocsr()
    c = np.zeros(nv); c[IW] = -1.0
    bounds = ([(-C.LTR, C.LTR)] * n_ + [(-C.LTR, C.LTR)] * n_ + [(-C.TRT, C.TRT)] * n_ +
              [(0.0, C.TRT)] * n_ + [(-1e3, 1e3), (0.0, 10.0)])
    return A, np.array(Ab), c, bounds, n_


def drive(P, rounds, L0):
    L = L0
    for r in range(rounds):
        for axis in (0, 1):
            A, b, c, bounds, n_ = build(P, axis)
            res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
            if not res.success or -res.fun < 1e-9:
                print("  r%d axis%d: blocked (t=%.2e)" % (r, axis, -res.fun if res.success else 0), flush=True)
                continue
            wl = -res.fun
            st = res.x[:3 * n_]
            gam = 1.0; acc = False
            for _ in range(20):
                Q = P.copy()
                Q[:, 0] += gam * st[:n_]; Q[:, 1] += gam * st[n_:2 * n_]; Q[:, 2] += gam * st[2 * n_:]
                ok, bad = C.feasible(Q, C.near_pairs(Q), m=1e-11)
                Lq = C.extent_L(Q)
                if ok and Lq <= L + 1e-12:
                    P, acc = Q, True
                    if Lq < L - 1e-13:
                        L = Lq
                    break
                gam *= 0.5
            print("  r%d axis%d w=%.2e gam=%.2f L=%.9f" % (r, axis, wl, gam, L), flush=True)
    return P, L


if __name__ == "__main__":
    print("n=%d L0=%.9f" % (n, L0), flush=True)
    P, L = drive(P, rounds, L0)
    print("FINAL n=%d L=%.9f (d=%+.3e)" % (n, L, L - L0), flush=True)
    np.save("/tmp/aniso_%d.npy" % n, P)
