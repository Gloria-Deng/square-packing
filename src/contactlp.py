"""Contact-constrained linear model for squares-in-squares.

Two unit squares i,j (centers c_i,c_j, orientations th_i,th_j) are separated iff
some axis w taken from the four body axes satisfies

    q_ij(w) = s*(d.w) - r_i(w) - r_j(w) >= 0,   d = c_j - c_i,  s = sign(d.w)
    r(w) = 0.5*(|w.u| + |w.v|)                                   (support radius)

q is the signed clearance.  "i and j touch along w" is exactly q_ij(w) = 0.

Linearising around a configuration with delta = (dx,dy,dth) per square:

    contact  :  J*delta = -q            (equality)
    free pair:  J*delta >= margin - q   (inequality)

J is analytic (q_grad).  Solved as an LP with contacts as equalities it answers
a well posed question: is there an infinitesimal motion that keeps every
prescribed contact and shrinks the container by t?  t == 0 or infeasible means
the contact graph is first-order rigid; t > 0 means a real degree of freedom.

For adding a contact that does not exist yet the model is iterated:
Gauss-Newton on the exact residuals r_k = q_k(P) over the augmented contact set,
trust region plus backtracking so no other pair overlaps.

usage:
  contactlp.py <csv> <n> report
  contactlp.py <csv> <n> checkgrad
  contactlp.py <csv> <n> release <k>
  contactlp.py <csv> <n> force <i> <j>
"""
import sys, math
import numpy as np, pandas as pd
from scipy.optimize import linprog, lsq_linear
from scipy.sparse import coo_matrix

TR = 2e-3
LTR = 1e-3
TRT = 3e-3
MARGIN = 0.0
NEAR = 5e-3
CONTACT_TOL = 1e-8
SLOP = 1e-9


def axes(th):
    return np.stack([np.cos(th), np.sin(th)], 1), np.stack([-np.sin(th), np.cos(th)], 1)


def extent_L(P):
    u, v = axes(P[:, 2])
    hw = 0.5 * (np.abs(u[:, 0]) + np.abs(v[:, 0]))
    hh = 0.5 * (np.abs(u[:, 1]) + np.abs(v[:, 1]))
    return max((P[:, 0] + hw).max() - (P[:, 0] - hw).min(),
               (P[:, 1] + hh).max() - (P[:, 1] - hh).min())


def rad(a, th):
    d = a - th
    return 0.5 * (abs(math.cos(d)) + abs(math.sin(d)))


def sgn(x, eps=1e-9):
    return 0.0 if abs(x) < eps else (1.0 if x > 0 else -1.0)


def dhw_dth(th):
    """d/dtheta of 0.5*(|cos|+|sin|)  (same for both bounding-box axes)."""
    return 0.5 * (-math.sin(th) * sgn(math.cos(th)) + math.cos(th) * sgn(math.sin(th)))


def drad_dth(a, th):
    d = a - th
    return 0.5 * (-math.sin(d) * sgn(math.cos(d)) + math.cos(d) * sgn(math.sin(d)))


def pair_axis(P, i, j):
    """best separating axis of the pair; axis is a body axis of its owner,
    so its angle follows the owner's theta with da/dtheta = +1 for u and v."""
    u, v = axes(P[:, 2])
    d = P[j, :2] - P[i, :2]
    best = (-1e18, None)
    for w, owner in ((u[i], i), (v[i], i), (u[j], j), (v[j], j)):
        a = math.atan2(w[1], w[0])
        s = 1.0 if float(d @ w) >= 0 else -1.0
        q = s * float(d @ w) - rad(a, P[i, 2]) - rad(a, P[j, 2])
        if q > best[0]:
            best = (q, (a, owner, 1))
    return best[0], best[1]


def q_of(P, i, j, a):
    w = np.array([math.cos(a), math.sin(a)])
    d = P[j, :2] - P[i, :2]
    s = 1.0 if float(d @ w) >= 0 else -1.0
    return s * float(d @ w) - rad(a, P[i, 2]) - rad(a, P[j, 2]), s


def q_grad(P, i, j, a, owner, sig):
    """d q / d(dx_i,dy_i,dth_i,dx_j,dy_j,dth_j); axis angle follows owner with sig."""
    w = np.array([math.cos(a), math.sin(a)])
    wp = np.array([-math.sin(a), math.cos(a)])
    d = P[j, :2] - P[i, :2]
    s = 1.0 if float(d @ w) >= 0 else -1.0
    dri = drad_dth(a, P[i, 2])
    drj = drad_dth(a, P[j, 2])
    dq_da = s * float(d @ wp) - dri - drj
    g = np.zeros(6)
    g[0] = -s * w[0]
    g[1] = -s * w[1]
    g[2] = dri + (dq_da * sig if owner == i else 0.0)
    g[3] = +s * w[0]
    g[4] = +s * w[1]
    g[5] = drj + (dq_da * sig if owner == j else 0.0)
    return g


def near_pairs(P, cell=2.0):
    n = len(P)
    c = np.floor(P[:, :2] / cell).astype(np.int64)
    buckets = {}
    for i in range(n):
        buckets.setdefault((c[i, 0], c[i, 1]), []).append(i)
    pairs = set()
    for (cx, cy), mem in buckets.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = buckets.get((cx + dx, cy + dy))
                if nb:
                    for i in mem:
                        for j in nb:
                            if i < j:
                                pairs.add((i, j))
    return sorted(pairs)


def contact_set(P, pairs, tol=CONTACT_TOL):
    C = []
    for (i, j) in pairs:
        q, (a, owner, sig) = pair_axis(P, i, j)
        if abs(q) <= tol:
            C.append((i, j, a, owner, sig, q))
    return C


def axis_rows(P, i, j, thr, lo=-1e-9):
    """the axes of the pair that are at (or near) zero clearance.
    Only these can serve as a separating witness; axes that are deep inside
    (q << 0) must NOT be constrained, they are simply not the witness.
    Constraining every axis below thr is wrong and makes the LP infeasible."""
    u, v = axes(P[:, 2])
    d = P[j, :2] - P[i, :2]
    out = []
    for w, owner in ((u[i], i), (v[i], i), (u[j], j), (v[j], j)):
        a = math.atan2(w[1], w[0])
        s = 1.0 if float(d @ w) >= 0 else -1.0
        q = s * float(d @ w) - rad(a, P[i, 2]) - rad(a, P[j, 2])
        if lo <= q <= thr:
            out.append((q, a, owner))
    return out


def smooth_coeffs(P, i, j, a):
    """coefficients of the smooth part of dq w.r.t (ci_x,ci_y,thi,cj_x,cj_y,thj).

    q = s(d.w) - r_i(a,thi) - r_j(a,thj),  s = sign(d.w)
    dq/dci = -s w,  dq/dth_i = s(d.wp) - dr_j/da,  dq/dth_j = s(d.wp) - dr_i/da.
    The last two carry a |cos|+|sin| kink (+-0.5) that is handled separately
    with the u variables; here only the smooth part s(d.wp) is returned."""
    w = np.array([math.cos(a), math.sin(a)])
    wp = np.array([-math.sin(a), math.cos(a)])
    d = P[j, :2] - P[i, :2]
    s = 1.0 if float(d @ w) >= 0 else -1.0
    dqda = s * float(d @ wp)
    return np.array([-s * w[0], -s * w[1], dqda, s * w[0], s * w[1], dqda])


def build_lp(P, pairs, contacts, released=(), use_contacts=True):
    """Variables: dx(n), dy(n), dth(n), u(n, |dth| bound), t.
    The bounding-box half-width 0.5*(|cos|+|sin|) has a V-shaped kink at
    multiples of pi/2: its symmetric derivative is 0 there but the true change
    is +0.5|dth|.  Linearising it as dhi*dth made the LP believe boundary
    squares can rotate for free and the "gain" never materialised.  Here the
    extent rows use the exact upper bound 0.5*u with u >= |dth|."""
    n = len(P)
    u, v = axes(P[:, 2])
    hw = 0.5 * (np.abs(u[:, 0]) + np.abs(v[:, 0]))
    hh = 0.5 * (np.abs(u[:, 1]) + np.abs(v[:, 1]))
    Xmax = (P[:, 0] + hw).max(); Xmin = (P[:, 0] - hw).min()
    Ymax = (P[:, 1] + hh).max(); Ymin = (P[:, 1] - hh).min()
    nv = 4 * n + 1
    IU = 3 * n
    IT = 4 * n
    Ar, Ac, Av, Ab = [], [], [], []
    Er, Ec, Ev, Eb = [], [], [], []
    labels = []
    rid = eid = 0

    def ineq(dct, rhs, lab=None):
        nonlocal rid
        for c, val in dct.items():
            Ar.append(rid); Ac.append(c); Av.append(val)
        Ab.append(rhs); rid += 1
        labels.append(lab)

    def eq(dct, rhs):
        nonlocal eid
        for c, val in dct.items():
            Er.append(eid); Ec.append(c); Ev.append(val)
        Eb.append(rhs); eid += 1

    for i in range(n):
        ineq({i: 1.0, IU + i: 0.5, IT: 1.0}, Xmax - P[i, 0] - hw[i], ("extR", i))
        ineq({i: -1.0, IU + i: 0.5, IT: 1.0}, P[i, 0] - hw[i] - Xmin, ("extL", i))
        ineq({n + i: 1.0, IU + i: 0.5, IT: 1.0}, Ymax - P[i, 1] - hh[i], ("extT", i))
        ineq({n + i: -1.0, IU + i: 0.5, IT: 1.0}, P[i, 1] - hh[i] - Ymin, ("extB", i))
        ineq({2 * n + i: 1.0, IU + i: -1.0}, 0.0, ("u+", i))
        ineq({2 * n + i: -1.0, IU + i: -1.0}, 0.0, ("u-", i))

    rel = set(released)
    fixed = {}
    if use_contacts:
        for (i, j, a, owner, sig, q0) in contacts:
            if (i, j) in rel:
                continue
            fixed[(i, j)] = a
            g = q_grad(P, i, j, a, owner, sig)
            eq({i: g[0], n + i: g[1], 2 * n + i: g[2],
                j: g[3], n + j: g[4], 2 * n + j: g[5]}, -q0)

    for (i, j) in pairs:
        for (q0, a, owner) in axis_rows(P, i, j, NEAR):
            if (i, j) in fixed:
                da = (a - fixed[(i, j)] + math.pi) % (2 * math.pi) - math.pi
                if abs(da) < 1e-12:
                    continue
            g = smooth_coeffs(P, i, j, a)
            ineq({i: -g[0], n + i: -g[1], 2 * n + i: -g[2],
                  j: -g[3], n + j: -g[4], 2 * n + j: -g[5],
                  IU + i: 0.5, IU + j: 0.5}, max(q0, 0.0), ("pair", i, j, a))

    A = coo_matrix((Av, (Ar, Ac)), shape=(rid, nv)).tocsr()
    Aeq = coo_matrix((Ev, (Er, Ec)), shape=(eid, nv)).tocsr() if eid else None
    c = np.zeros(nv); c[IT] = -1.0
    bounds = ([(-LTR, LTR)] * n + [(-LTR, LTR)] * n + [(-TRT, TRT)] * n +
              [(0.0, TRT)] * n + [(0.0, 10.0)])
    return dict(A=A, b=np.array(Ab), Aeq=Aeq, beq=(np.array(Eb) if eid else None),
                c=c, bounds=bounds, n=n, neq=eid, labels=labels)


def solve_lp(P, pairs, contacts, released=(), use_contacts=True, want_dual=False):
    m = build_lp(P, pairs, contacts, released, use_contacts)
    res = linprog(m["c"], A_ub=m["A"], b_ub=m["b"], A_eq=m["Aeq"], b_eq=m["beq"],
                  bounds=m["bounds"], method="highs")
    out = dict(ok=res.success, message=res.message, t=(-res.fun if res.success else 0.0),
               step=(res.x[:3 * m["n"]] if res.success else None), neq=m["neq"],
               ncon=m["A"].shape[0])
    if want_dual and res.success:
        try:
            out["dual"] = np.asarray(res.ineqlin.marginals)
            out["labels"] = m["labels"]
        except Exception:
            out["dual"] = None
    return out


def feasible(P, pairs, m=1e-12):
    for (i, j) in pairs:
        q, _ = pair_axis(P, i, j)
        if q < -m:
            return False, (i, j, q)
    return True, None


def gn_contacts(P, targets, pairs, max_outer=40, verbose=False, tr=None, tol=1e-9):
    """Iterate least squares on exact contact residuals r_k=q_k(P) -> 0."""
    P = P.copy()
    n = len(P)
    tr = TR if tr is None else tr
    L0 = extent_L(P)
    for it in range(max_outer):
        r = np.array([q_of(P, i, j, a)[0] for (i, j, a, owner, sig) in targets])
        if np.abs(r).max() < 1e-12:
            break
        rows, cols, vals = [], [], []
        for k, (i, j, a, owner, sig) in enumerate(targets):
            g = q_grad(P, i, j, a, owner, sig)
            for cc, vv in ((i, g[0]), (n + i, g[1]), (2 * n + i, g[2]),
                           (j, g[3]), (n + j, g[4]), (2 * n + j, g[5])):
                if vv != 0.0:
                    rows.append(k); cols.append(cc); vals.append(vv)
        J = coo_matrix((vals, (rows, cols)), shape=(len(targets), 3 * n)).tocsr()
        res = lsq_linear(J, -r, bounds=(-tr, tr), max_iter=400)
        delta = res.x
        sc = 1.0; ok = False
        for _ in range(12):
            Q = P.copy()
            Q[:, 0] += sc * delta[:n]; Q[:, 1] += sc * delta[n:2 * n]; Q[:, 2] += sc * delta[2 * n:]
            ok, bad = feasible(Q, pairs, m=SLOP)
            if ok:
                break
            sc *= 0.5
        if not ok:
            if verbose:
                print("   blocked at it=%d bad=%s" % (it, bad))
            break
        P = Q
        if verbose:
            print("   it%02d |r|max=%.3e L=%.8f sc=%.2f" % (it, abs(r).max(), extent_L(P), sc))
    return P, extent_L(P), L0


def load_puzzle(csv, n):
    df = pd.read_csv(csv)
    g = df[df.n == n].sort_values("square_id", key=lambda s: s.astype(int))
    return np.stack([g.x.values.astype(float), g.y.values.astype(float), g.angle.values.astype(float)], 1)


def surgery(P, i, j, pairs, C, R=1.6, verbose=False):
    """Replace contacts inside a neighbourhood by a prescribed new contact.
    Returns (Q, L, converged)."""
    nei = set()
    for k in range(len(P)):
        if (min(np.linalg.norm(P[k, :2] - P[i, :2]),
                np.linalg.norm(P[k, :2] - P[j, :2])) <= R):
            nei.add(k)
    keep = [(c[0], c[1], c[2], c[3], c[4]) for c in C
            if c[0] not in nei and c[1] not in nei]
    q0, (a, owner, sig) = pair_axis(P, i, j)
    targets = keep + [(i, j, a, owner, sig)]
    Q, L1, L0 = gn_contacts(P, targets, pairs, verbose=verbose)
    res = max([abs(q_of(Q, c[0], c[1], c[2])[0]) for c in keep] +
              [abs(q_of(Q, i, j, a)[0])]) if keep else 0.0
    ok, _ = feasible(Q, pairs)
    return Q, L1, ok and res < 1e-9, res


def main():
    csv, n = sys.argv[1], int(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "report"
    P = load_puzzle(csv, n)
    L0 = extent_L(P)
    pairs = near_pairs(P)
    C = contact_set(P, pairs)
    print("n=%d squares=%d L=%.9f near_pairs=%d contacts=%d" % (n, len(P), L0, len(pairs), len(C)))

    if mode == "checkgrad":
        rng = np.random.default_rng(0)
        errs = []
        for _ in range(8):
            i, j = (int(x) for x in rng.integers(0, len(P), 2))
            if i == j:
                continue
            q0, (a, owner, sig) = pair_axis(P, i, j)
            g = q_grad(P, i, j, a, owner, sig)
            h = 1e-6
            num = np.zeros(6)
            for k, (sq, comp) in enumerate([(i, 0), (i, 1), (i, 2), (j, 0), (j, 1), (j, 2)]):
                Pp = P.copy(); Pp[sq, comp] += h
                Pm = P.copy(); Pm[sq, comp] -= h
                ap = a + (sig * h if (owner == sq and comp == 2) else 0.0)
                am = a - (sig * h if (owner == sq and comp == 2) else 0.0)
                num[k] = (q_of(Pp, i, j, ap)[0] - q_of(Pm, i, j, am)[0]) / (2 * h)
            errs.append(np.abs(num - g).max())
        print("gradient check: max |analytic - numeric| = %.3e over %d pairs" % (max(errs), len(errs)))
        return

    if mode == "report":
        r = solve_lp(P, pairs, C, use_contacts=True)
        print("contact-LP  (%d equalities, %d inequalities): %s  t=%.3e" %
              (r["neq"], r["ncon"], r["message"], r["t"]))
        r2 = solve_lp(P, pairs, C, use_contacts=False)
        print("no contacts (all free)                      : %s  t=%.3e" % (r2["message"], r2["t"]))
        return

    if mode == "release":
        k = int(sys.argv[4])
        rel = [(c[0], c[1]) for c in sorted(C, key=lambda z: -abs(z[5]))[:k]]
        r = solve_lp(P, pairs, C, released=rel, use_contacts=True)
        print("released %d of %d contacts: %s  t=%.3e" % (k, len(C), r["message"], r["t"]))
        return

    if mode == "force":
        i, j = int(sys.argv[4]), int(sys.argv[5])
        q0, (a, owner, sig) = pair_axis(P, i, j)
        print("target (%d,%d): q=%.6e along a=%.6f owner=%d sig=%d" % (i, j, q0, a, owner, sig))
        targets = [(c[0], c[1], c[2], c[3], c[4]) for c in C] + [(i, j, a, owner, sig)]
        Q, L1, _ = gn_contacts(P, targets, pairs, verbose=True)
        ok, bad = feasible(Q, near_pairs(Q))
        res = max([abs(q_of(Q, c[0], c[1], c[2])[0]) for c in C] + [abs(q_of(Q, i, j, a)[0])])
        print("after GN: L %.9f -> %.9f (d=%+.3e) feasible=%s max_residual=%.3e" %
              (L0, L1, L1 - L0, ok, res))
        np.save("/tmp/contact_force_%d.npy" % n, Q)
        return

    if mode == "polish":
        global TRT
        if len(sys.argv) > 5:
            TRT = float(sys.argv[5])
        iters = int(sys.argv[4]) if len(sys.argv) > 4 else 30
        ok0, bad0 = feasible(P, pairs)
        if not ok0:
            c0 = P[0, :2].copy()
            P[:, :2] = c0 + (P[:, :2] - c0) * (1 + 1e-8)
            L0 = extent_L(P)
            print("base infeasible (%s q=%.2e), rescaled to L=%.9f" % (bad0, bad0[2], L0))
        L = L0
        for it in range(iters):
            pairs = near_pairs(P)
            C = contact_set(P, pairs)
            r = solve_lp(P, pairs, C, use_contacts=False)
            if not r["ok"] or r["t"] < 1e-12:
                print("it%02d stop: %s t=%.2e" % (it, r["message"], r["t"]))
                break
            step = r["step"]
            gam = 1.0
            acc = False
            for _ in range(25):
                Q = P.copy()
                Q[:, 0] += gam * step[:len(P)]
                Q[:, 1] += gam * step[len(P):2 * len(P)]
                Q[:, 2] += gam * step[2 * len(P):]
                ok, bad = feasible(Q, near_pairs(Q), m=SLOP)
                Lq = extent_L(Q)
                if _ == 0 or gam < 1e-6:
                    print("   gam=%.2e ok=%s bad=%s Lq-L=%.2e" % (gam, ok, bad, Lq - L))
                if ok and Lq < L - 1e-13:
                    P, L, acc = Q, Lq, True
                    break
                gam *= 0.5
            print("it%02d t_lp=%.2e gamma=%.3f L=%.9f" % (it, r["t"], gam, L))
            if not acc:
                break
        print("final L=%.9f  d=%+.3e" % (L, L - L0))
        np.save("/tmp/contact_pol_%d.npy" % n, P)
        return

    if mode == "dual":
        r = solve_lp(P, pairs, C, use_contacts=False, want_dual=True)
        print("free LP: ok=%s t=%.3e" % (r["ok"], r["t"]))
        if r.get("dual") is not None:
            d = r["dual"]; lab = r["labels"]
            ord_ = np.argsort(-np.abs(d))[:20]
            for k in ord_:
                print("  %-30s dual=%+.3e" % (str(lab[k]), d[k]))
        else:
            print("  no duals returned")
        return

    if mode == "brk":
        i, j = int(sys.argv[4]), int(sys.argv[5])
        r = solve_lp(P, pairs, C, released=[(i, j)], use_contacts=True)
        print("break (%d,%d): ok=%s t=%.3e" % (i, j, r["ok"], r["t"]))
        return

    if mode == "hist":
        qs = np.array([pair_axis(P, i, j)[0] for (i, j) in pairs])
        print("clearance histogram (positive only):")
        for lo, hi in ((1e-12, 1e-4), (1e-4, 1e-3), (1e-3, 3e-3), (3e-3, 1e-2), (1e-2, 5e-2)):
            print("  %8.0e..%8.0e : %d" % (lo, hi, int(((qs > lo) & (qs <= hi)).sum())))
        print("  negative (overlap): %d,  exactly 0: %d" % (int((qs < -1e-12).sum()), int((np.abs(qs) <= 1e-12).sum())))
        return

    if mode == "surgery":
        i, j = int(sys.argv[4]), int(sys.argv[5])
        R = float(sys.argv[6]) if len(sys.argv) > 6 else 1.6
        q0, (a, owner, sig) = pair_axis(P, i, j)
        print("surgery (%d,%d) q0=%.3e R=%.2f" % (i, j, q0, R))
        Q, L1, conv, res = surgery(P, i, j, pairs, C, R, verbose=True)
        print("L %.9f -> %.9f (d=%+.3e) converged=%s residual=%.2e"
              % (L0, L1, L1 - L0, conv, res))
        np.save("/tmp/contact_surg_%d_%d_%d.npy" % (n, i, j), Q)
        return

    if mode == "sweep":
        R = float(sys.argv[4]) if len(sys.argv) > 4 else 1.6
        kmax = int(sys.argv[5]) if len(sys.argv) > 5 else 40
        cand = [(pair_axis(P, i, j)[0], i, j) for (i, j) in pairs]
        cand = sorted([c for c in cand if 1e-9 < c[0] < 2e-3])[:kmax]
        print("candidates with 0<q<2e-3: %d (trying %d)" % (len(cand), len(cand)))
        best = []
        for (q0, i, j) in cand:
            Q, L1, conv, res = surgery(P, i, j, pairs, C, R)
            print("  (%4d,%4d) q=%.2e -> L=%.9f d=%+.2e conv=%s res=%.1e"
                  % (i, j, q0, L1, L1 - L0, conv, res))
            if conv and L1 < L0 - 1e-10:
                best.append((L1, i, j, Q))
                np.save("/tmp/contact_best_%d_%d_%d.npy" % (n, i, j), Q)
        if best:
            best.sort(key=lambda z: z[0])
            print("best: L=%.9f from (%d,%d) d=%+.3e" % (best[0][0], best[0][1], best[0][2], best[0][0] - L0))
        else:
            print("no improvement from any candidate")
        return


if __name__ == "__main__":
    main()
