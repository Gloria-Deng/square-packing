"""sq_struct_workers.py — experiment phases for the 1119 structure-reorg job.

work_C / work_A / work_B2 run inside a fork Pool; _G is populated by the driver's
initializer. adopt() certifies with the metric-equivalent engine path and returns the
record shape sq_search_to_cand.py reads.
"""
import csv
import glob
import json
import math
import os
import re
import time

import numpy as np

from sq_struct_lib import (BASE, EPS_ADOPT, NS_MAX, R, _R, guarded_open, parse_E,
                           read_cfg, run_packer, safe_path, write_cfg)

_G = {}

T0 = time.time()
DEADLINE_C = T0 + float(os.environ.get("STRUCT_DL_C", "3.8")) * 3600
DEADLINE_B2 = T0 + float(os.environ.get("STRUCT_DL_B2", "7.1")) * 3600

from geometry import Packing, certify, score_n, side_float  # noqa: E402


def winit(packs, bk, cfgdir):
    _G["packs"] = packs
    _G["bk"] = bk
    _G["cfg"] = cfgdir


def best_known():
    bk = {}
    p = safe_path("search/per_puzzle_best.csv")
    if os.path.exists(p):
        for r in csv.DictReader(guarded_open(p, encoding="utf-8")):
            try:
                n, L = int(r["n"]), float(r["L"])
            except Exception:
                continue
            if n <= NS_MAX and (n not in bk or L < bk[n]):
                bk[n] = L
    p = safe_path("search/credit_table.json")
    if os.path.exists(p):
        d = json.load(guarded_open(p, encoding="utf-8"))
        for k, v in (d.get("puzzles") or {}).items():
            try:
                n, L = int(k), float(v["side"])
            except Exception:
                continue
            if n <= NS_MAX and (n not in bk or L < bk[n]):
                bk[n] = L
    return bk


def band_squares(arr):
    deg = np.degrees(arr[:, 2]) % 90.0
    return np.where(np.abs(deg - 45.0) < 1e-6)[0]


def stress_anchor(arr):
    """Most-connected square (generic jam anchor): argmax contact degree."""
    from geometry import neighbour_pairs
    n = len(arr)
    deg = np.zeros(n)
    pairs = neighbour_pairs(arr, 1.45)
    if len(pairs):
        for i, j in pairs:
            deg[i] += 1.0
            deg[j] += 1.0
    return int(np.argmax(deg))


def band_corner(arr, L):
    """(band_idx, corner) for the wall corner with the densest 45-degree population."""
    band = band_squares(arr)
    if len(band) < 3:
        return None
    best, bc = -1, None
    for cx, cy in ((0.0, 0.0), (0.0, L), (L, 0.0), (L, L)):
        d = np.hypot(arr[band, 0] - cx, arr[band, 1] - cy)
        cnt = int((d < 4.0).sum())
        if cnt > best:
            best, bc = cnt, (cx, cy)
    if best < 3:
        return None
    return band, bc


def base_cfg(n):
    from geometry import fit_box
    arr = _G["packs"][n].arr.copy()
    return fit_box(arr)


def adopt(n, arr, baseL, phase):
    P = Packing.from_array(n, arr, "struct1119-" + phase)
    ok, Lc, why = certify(P, return_reason=True)
    if not ok:
        return None, "cert:%s" % why
    if Lc >= baseL - EPS_ADOPT:
        return None, "thin"
    rec = {"n": n, "base": baseL, "L": Lc,
           "score_gain": score_n(n, baseL) - score_n(n, Lc),
           "xs": P.xs, "ys": P.ys, "angs": P.angs, "phase": phase}
    return rec, "ok"


# --------------------------------------------------------------------------- linked pattern
C_THETAS = (5.0, 9.0, 13.0, 17.0, 19.0)
C_DELTAS = (0.05, 0.10, 0.15)

C_COMBO_ORDER = [
    (13.0, 0.10, "radial"), (19.0, 0.10, "radial"), (9.0, 0.10, "radial"),
    (17.0, 0.05, "radial"), (9.0, 0.05, "radial"), (13.0, 0.05, "radial"),
    (5.0, 0.10, "radial"), (19.0, 0.05, "radial"), (17.0, 0.10, "radial"),
    (19.0, 0.15, "radial"), (13.0, 0.15, "radial"), (9.0, 0.15, "radial"),
    (5.0, 0.05, "radial"), (17.0, 0.15, "radial"), (5.0, 0.15, "radial"),
    (9.0, 0.10, "tang"), (17.0, 0.10, "tang"),
]


def linked_cfg(arr, L, i, theta_deg, delta, variant):
    """760106 linked move: rotate band square i, push 4 nearest neighbours, push the
    opposite-wall same-row square toward the centre. Returns (trial, free_mask)."""
    n = len(arr)
    a = arr.copy()
    xi, yi = a[i, 0], a[i, 1]
    wall_dist = [(xi, "x"), (L - xi, "x"), (yi, "y"), (L - yi, "y")]
    wall_axis = min(wall_dist)[1]
    a[i, 2] += math.radians(theta_deg)
    dd = np.hypot(a[:, 0] - xi, a[:, 1] - yi)
    dd[i] = np.inf
    nb = np.argsort(dd)[:4]
    for j in nb:
        ux, uy = a[j, 0] - xi, a[j, 1] - yi
        rlen = math.hypot(ux, uy) or 1.0
        if variant == "radial":
            a[j, 0] += delta * ux / rlen
            a[j, 1] += delta * uy / rlen
        else:
            a[j, 0] += delta * (-uy) / rlen
            a[j, 1] += delta * ux / rlen
    if wall_axis == "x":
        mx, my = L - xi, yi
    else:
        mx, my = xi, L - yi
    dd2 = np.hypot(a[:, 0] - mx, a[:, 1] - my)
    dd2[i] = np.inf
    dd2[nb] = np.inf
    j2 = int(np.argmin(dd2))
    ux, uy = L / 2.0 - a[j2, 0], L / 2.0 - a[j2, 1]
    rlen = math.hypot(ux, uy) or 1.0
    a[j2, 0] += delta * ux / rlen
    a[j2, 1] += delta * uy / rlen
    free = np.zeros(n, dtype=bool)
    free[i] = True
    free[nb] = True
    free[j2] = True
    return a, free


def work_C(job):
    n, baseL = job
    arr, L = base_cfg(n)
    bc = band_corner(arr, L)
    if bc is not None:
        band, corner = bc
        cx, cy = corner
        d = np.hypot(arr[band, 0] - cx, arr[band, 1] - cy)
        i = int(band[int(np.argmin(d))])
    else:
        i = stress_anchor(arr)
    seed = (n * 7919) % 2 ** 31
    cdir = safe_path("struct_1119/c%d" % (n % 8))
    os.makedirs(cdir, exist_ok=True)
    cfgbase = os.path.join(cdir, "c_%d_%s.cfg" % (n, "%s"))
    for theta, delta, variant in C_COMBO_ORDER:
        if time.time() > DEADLINE_C:
            break
        trial, fz = linked_cfg(arr, L, i, theta, delta, variant)
        c1 = cfgbase % "in"
        r1 = cfgbase % "r1"
        write_cfg(c1, L, trial, fz)
        out = run_packer(["relax", "--in", c1, "--maxit", "30000", "--out", r1],
                         timeout=110)
        E = parse_E(out)
        if "TIMEOUT" in out:
            break
        if E is None or E > 1e-16 or not os.path.exists(r1):
            continue
        a2, _ = read_cfg(r1)
        c2 = cfgbase % "in2"
        r2 = cfgbase % "r2"
        write_cfg(c2, side_float(a2), a2, None)
        run_packer(["relax", "--in", c2, "--squeeze", "--maxit", "30000", "--out", r2],
                   timeout=130)
        a3 = read_cfg(r2)[0] if os.path.exists(r2) else a2
        rec, why = adopt(n, a3, baseL, "C")
        if rec:
            return rec, "C ok th=%.0f d=%.2f %s" % (theta, delta, variant)
        if time.time() > DEADLINE_C:
            break
        try:
            from geometry import shrink_and_repair
            a4, L4, _ = shrink_and_repair(a3, (1e-3, 3e-4, 1e-4), seconds=40, kicks=20,
                                          seed=seed)
            if a4 is not None:
                rec, why = adopt(n, a4, baseL, "C")
                if rec:
                    return rec, "C ok shrink th=%.0f d=%.2f" % (theta, delta)
        except Exception as e:
            return None, "C err %r" % (e,)
    return None, "C nogain"


def work_A(job):
    n, baseL = job
    arr, L = base_cfg(n)
    seed = (n * 7919) % 2 ** 31
    itA = _G.get("itA", 120)
    d = safe_path("struct_1119/a%d" % (n % 8))
    os.makedirs(d, exist_ok=True)

    def hop_from(tag, start_arr, extra_seed, s_target):
        c = os.path.join(d, "s_%s_%d.cfg" % (tag, n))
        o = os.path.join(d, "o_%s_%d.cfg" % (tag, n))
        if os.path.exists(o):
            os.remove(o)
        write_cfg(c, s_target, start_arr, None)
        run_packer(["hop", "--in", c, "--s", "%.12f" % s_target, "--seed", str(extra_seed),
                    "--iters", str(itA), "--maxit", "2000", "--descend", "1e-4",
                    "--quiet", "--out", o], timeout=210)
        if not os.path.exists(o):
            return None
        a, _ = read_cfg(o)
        if side_float(a) < baseL - EPS_ADOPT:
            rec, why = adopt(n, a, baseL, "A")
            if rec:
                return rec
        return None

    s_t = L - 2e-4
    w = hop_from("as", arr, 1000 + n, s_t)
    if w:
        return w, "A ok hop-as"
    bc = band_corner(arr, L)
    if bc is not None:
        band, corner = bc
        cx, cy = corner
        dd = np.hypot(arr[band, 0] - cx, arr[band, 1] - cy)
        i = int(band[int(np.argmin(dd))])
        st, _ = linked_cfg(arr, L, i, 13.0, 0.10, "radial")
        w = hop_from("ln", st, 2000 + n, s_t)
        if w:
            return w, "A ok hop-ln"
    rng = np.random.default_rng(seed)
    st = arr.copy()
    c0i = int(rng.integers(len(arr)))
    dd = np.hypot(arr[:, 0] - arr[c0i, 0], arr[:, 1] - arr[c0i, 1])
    m = dd < 2.5
    st[m, 0] += rng.normal(0, 0.02, int(m.sum()))
    st[m, 1] += rng.normal(0, 0.02, int(m.sum()))
    st[m, 2] += rng.normal(0, 0.02, int(m.sum()))
    w = hop_from("jt", st, 3000 + n, s_t)
    if w:
        return w, "A ok hop-jt"
    c0 = os.path.join(d, "s0_%d.cfg" % n)
    o = os.path.join(d, "o_hh_%d.cfg" % n)
    if os.path.exists(o):
        os.remove(o)
    write_cfg(c0, L, arr, None)
    run_packer(["hhop", "--in", c0, "--seed", str(4000 + n), "--iters", "4000",
                "--chains", "10", "--chainlen", "1.5", "--gmax", "0.03", "--out", o],
               timeout=220)
    if os.path.exists(o):
        a, _ = read_cfg(o)
        if side_float(a) < baseL - EPS_ADOPT:
            rec, why = adopt(n, a, baseL, "A")
            if rec:
                return rec, "A ok hhop"
    return None, "A nogain"


def work_B2(job):
    n, baseL = job
    arr, L = base_cfg(n)
    bc = band_corner(arr, L)
    if bc is not None:
        band, corner = bc
        cx, cy = corner
        dall = np.hypot(arr[:, 0] - cx, arr[:, 1] - cy)
        cluster = set(np.where(dall < 2.2)[0].tolist())
        cluster.update(int(q) for q in band[dall[band] < 4.0])
    else:
        i = stress_anchor(arr)
        dall = np.hypot(arr[:, 0] - arr[i, 0], arr[:, 1] - arr[i, 1])
        cluster = set(np.where(dall < 2.0)[0].tolist())
    cluster = sorted(cluster)[:26]
    if len(cluster) < 3:
        return None, "nocluster"
    free = np.zeros(len(arr), dtype=bool)
    free[cluster] = True
    itB = _G.get("itB", 80)
    d = safe_path("struct_1119/b%d" % (n % 8))
    os.makedirs(d, exist_ok=True)
    for seed_i in range(8):
        if time.time() > DEADLINE_B2:
            break
        rng = np.random.default_rng((n * 104729 + seed_i) % 2 ** 31)
        st = arr.copy()
        st[cluster, 0] += rng.normal(0, 0.03, len(cluster))
        st[cluster, 1] += rng.normal(0, 0.03, len(cluster))
        st[cluster, 2] += rng.normal(0, 0.05, len(cluster))
        c = os.path.join(d, "in_%d_%d.cfg" % (n, seed_i))
        o = os.path.join(d, "o_%d_%d.cfg" % (n, seed_i))
        if os.path.exists(o):
            os.remove(o)
        write_cfg(c, L, st, ~free)
        run_packer(["hop", "--in", c, "--seed", str(n * 100 + seed_i),
                    "--iters", str(itB), "--maxit", "2000", "--descend", "1e-4",
                    "--quiet", "--out", o], timeout=180)
        if not os.path.exists(o):
            continue
        a, _ = read_cfg(o)
        if side_float(a) < baseL - EPS_ADOPT:
            rec, why = adopt(n, a, baseL, "B2")
            if rec:
                return rec, "B2 ok seed=%d" % seed_i
    return None, "B2 nogain"


SQPK_ROW = re.compile(r"^\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*$")


def parse_sqpk(path):
    f = guarded_open(path)
    n, s, rows = None, None, []
    for ln in f:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        t = ln.split()
        if t[0] == "n" and len(t) == 2:
            n = int(t[1])
        elif t[0] == "s" and len(t) == 2:
            s = float(t[1])
        elif SQPK_ROW.match(ln) and len(t) == 3:
            rows.append((float(t[0]), float(t[1]), float(t[2])))
    f.close()
    if n is None or s is None or len(rows) != n:
        return None
    arr = np.zeros((n, 3))
    for k, (x, y, a) in enumerate(rows):
        arr[k, 0], arr[k, 1], arr[k, 2] = x, y, math.radians(a % 90.0)
    return n, arr


def phase_B1(packs, wins):
    dd = safe_path("ext/dostashev/records")
    if not os.path.isdir(dd):
        print("B1_SKIP no dostashev records dir", flush=True)
        return 0
    from geometry import scale_decimal
    adopted = 0
    for f in sorted(glob.glob(os.path.join(dd, "*.sqpk"))):
        if not os.path.realpath(f).startswith(_R + os.sep):
            continue
        pr = parse_sqpk(f)
        if pr is None:
            print("B1_PARSE_FAIL %s" % os.path.basename(f), flush=True)
            continue
        n, arr = pr
        if n not in packs or n > NS_MAX:
            continue
        baseL = side_float(packs[n].arr)
        if side_float(arr) >= baseL - EPS_ADOPT:
            print("B1_SLOW n=%d %.10f vs %.10f" % (n, side_float(arr), baseL), flush=True)
            continue
        rec, why = adopt(n, arr, baseL, "B1")
        if rec is None and why != "thin":
            Q = scale_decimal(Packing.from_array(n, arr, "dost"), 2e-12)
            ok, Lc, why2 = certify(Q, return_reason=True)
            if ok and Lc < baseL - EPS_ADOPT:
                rec = {"n": n, "base": baseL, "L": Lc,
                       "score_gain": score_n(n, baseL) - score_n(n, Lc),
                       "xs": Q.xs, "ys": Q.ys, "angs": Q.angs, "phase": "B1"}
        if rec:
            wins.append(rec)
            adopted += 1
            print("B1_WIN n=%d %.10f -> %.10f (%s)" % (n, baseL, rec["L"], os.path.basename(f)), flush=True)
        else:
            print("B1_CERT_FAIL %s %s" % (os.path.basename(f), why), flush=True)
    return adopted
