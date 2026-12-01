"""Margin-robust rebuild of the v9 best-of merge (call it v10).

v9 was locally certified (certify_v9.py) with the official metric code in the
float64 round-trip realm and all 22 changed puzzles passed, yet the evaluated
score was 22.2998540 instead of the expected 22.2612752.  So the Kaggle
backend realm is not bit-identical to ours (pandas 3.0.5 read_csv/to_csv,
mpmath 1.3.0).  Near-contact pairs with |float64 slack| < 1e-8 -- the pairs
the metric defers to interval arithmetic -- can flip sign between realms and
cost the puzzle its grid ceiling.

Fix: accept a replacement packing only if every swept pair is separated at the
pure float64 stage with slack >= 2e-8 (the metric's undecided_tol,
exact float64 margin checker).  Such a packing never reaches interval arithmetic, so its
acceptance survives any 1-ulp parse/format perturbation.  Near-contact
candidates are rescued by moving centers toward the centroid by (1-eps): gaps
open by ~eps * center separation, L shrinks slightly, score cost ~eps.
"""
import csv
import math
import multiprocessing
import os
import sys

import mpmath
import numpy as np
import pandas as pd

ROOT = r"."
sys.path.insert(0, os.path.join(ROOT, "solution"))
import geometry as M

OUT_DIR = os.path.join(ROOT, "submissions")
AUDIT_DIR = os.path.join(ROOT, "solution", "out")
V4 = os.path.join(OUT_DIR, "submission_v4_22.2616_baseline.csv")
V9 = os.path.join(OUT_DIR, "submission_v9.csv")
OUT = os.path.join(OUT_DIR, "submission_v10_margin.csv")
REPORT = os.path.join(AUDIT_DIR, "v10_build_report.csv")
MARGIN_V4 = os.path.join(AUDIT_DIR, "margin_v4.csv")
MARGIN_V9 = os.path.join(AUDIT_DIR, "margin_v9.csv")
CHANGES = os.path.join(AUDIT_DIR, "v9_changes.csv")
TRUEGAP_V4 = os.path.join(AUDIT_DIR, "truegap_v4.csv")
TRUEGAP_V9 = os.path.join(AUDIT_DIR, "truegap_v9.csv")
V4_TOTAL = 22.2616221975
MARGIN_TARGET = 2e-8
EPS_LADDER = (0.0, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6)
TWO_PI_60 = None


def get_two_pi():
    global TWO_PI_60
    if TWO_PI_60 is None:
        old = mpmath.mp.dps
        mpmath.mp.dps = M.L_DPS
        try:
            TWO_PI_60 = 2 * mpmath.pi
        finally:
            mpmath.mp.dps = old
    return TWO_PI_60


def build_squares_fast(df_n):
    """Replicate metric _build_squares float realm without the slow mpmath L."""
    x0 = M.parse_value_mp(df_n["x_str"].iloc[0], M.L_DPS)
    y0 = M.parse_value_mp(df_n["y_str"].iloc[0], M.L_DPS)
    two_pi = get_two_pi()
    squares = []
    for x_s, y_s, a_s in zip(df_n["x_str"], df_n["y_str"], df_n["angle_str"]):
        dx = float(M.parse_value_mp(x_s, M.L_DPS) - x0)
        dy = float(M.parse_value_mp(y_s, M.L_DPS) - y0)
        ar = float(M.parse_value_mp(a_s, M.L_DPS) % two_pi)
        squares.append(M.Square(x=dx, y=dy, angle=ar))
    return squares


def pair_slack(s1, s2):
    """Best-axis separation slack in pure float64, mirroring sat_check_float."""
    axes = M._get_axes_float(s1.angle, s2.angle)
    c1, c2 = s1.corners_float(), s2.corners_float()
    best = -math.inf
    for ax, ay in axes:
        p1 = [ax * x + ay * y for x, y in c1]
        p2 = [ax * x + ay * y for x, y in c2]
        overlap = min(max(p1), max(p2)) - max(min(p1), min(p2))
        if -overlap > best:
            best = -overlap
    return best


def puzzle_margin(squares):
    """min separation slack over swept pairs; ok-float / near / overlap."""
    pairs = M.sort_and_sweep(squares)
    worst = math.inf
    n_near = 0
    for i, j in pairs:
        s = pair_slack(squares[i], squares[j])
        if s < worst:
            worst = s
        if s <= 1e-8:
            n_near += 1
        if s < -1e-8:
            return ("overlap", s, n_near)
    if n_near == 0:
        return ("ok-float", worst, 0)
    return ("near", worst, n_near)


def load_v4():
    df = pd.read_csv(V4)
    df["x_str"] = df["x"].map(repr)
    df["y_str"] = df["y"].map(repr)
    df["angle_str"] = df["angle"].map(repr)
    return df


def load_v9():
    df = pd.read_csv(V9)
    df["x_str"] = df["x"].map(repr)
    df["y_str"] = df["y"].map(repr)
    df["angle_str"] = df["angle"].map(repr)
    return df


def diff_v4_v9():
    a = load_v4().sort_values(["n", "square_id"]).reset_index(drop=True)
    b = load_v9().sort_values(["n", "square_id"]).reset_index(drop=True)
    if not (a["n"].equals(b["n"]) and a["square_id"].equals(b["square_id"])):
        raise SystemExit("row mismatch between v4 and v9 csv")
    # geometry-level diff: x, y and the rotation offsets (angle only matters
    # through cos/sin and the corner offsets it produces)
    aa = a["angle"].to_numpy()
    bb = b["angle"].to_numpy()
    c1 = np.cos(aa) - np.sin(aa)
    s1 = np.sin(aa) + np.cos(aa)
    c2 = -np.cos(aa) - np.sin(aa)
    s2 = -np.sin(aa) + np.cos(aa)
    neq = (
        (a["x"].to_numpy() != b["x"].to_numpy())
        | (a["y"].to_numpy() != b["y"].to_numpy())
        | (c1 != np.cos(bb) - np.sin(bb))
        | (s1 != np.sin(bb) + np.cos(bb))
        | (c2 != -np.cos(bb) - np.sin(bb))
        | (s2 != -np.sin(bb) + np.cos(bb))
    )
    return sorted(set(a.loc[neq, "n"].tolist()))


def eps_scale(d, eps):
    """Move centers toward their centroid by factor (1-eps); x_str refreshed."""
    if eps == 0.0:
        return d
    d = d.copy()
    cx = d["x"].to_numpy()
    cy = d["y"].to_numpy()
    mx = float(cx.mean())
    my = float(cy.mean())
    d["x"] = mx + (1.0 - eps) * (cx - mx)
    d["y"] = my + (1.0 - eps) * (cy - my)
    d["x_str"] = d["x"].map(repr)
    d["y_str"] = d["y"].map(repr)
    return d


def certify_subset(df, ns):
    """Official metric on a puzzle subset of an already-float64 dataframe."""
    sub = df[df["n"].isin(ns)].sort_values(["n", "square_id"])
    text = sub.to_csv(index=False)
    puzzles = M._parse_submission_csv(text)
    total, results = M._evaluate_puzzles_parallel(puzzles, set(ns))
    return {n: (sc, msg, L) for n, sc, L, msg in results}


def audit_puzzles(df, ns):
    rows = []
    for n in sorted(ns):
        d = df[df["n"] == n]
        squares = build_squares_fast(d)
        status, margin, n_near = puzzle_margin(squares)
        rows.append((n, status, margin, n_near, len(d)))
    return rows


def summarize_audit(rows):
    ok = [r for r in rows if r[1] == "ok-float"]
    near = [r for r in rows if r[1] == "near"]
    ovl = [r for r in rows if r[1] == "overlap"]
    print(f"puzzles={len(rows)} ok-float={len(ok)} near={len(near)} overlap={len(ovl)}")
    if ok:
        print(f"  min ok-float margin = {min(r[2] for r in ok):.3e}")
    for r in sorted(near + ovl, key=lambda r: r[2])[:15]:
        print(f"  n={r[0]:4d} {r[1]:8s} margin={r[2]:+.3e} near={r[3]}")


def run_audit():
    print("== v4 baseline ==")
    rows4 = audit_puzzles(load_v4(), set(pd.read_csv(V4)["n"]))
    summarize_audit(rows4)
    with open(MARGIN_V4, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "status", "min_margin", "near_pairs", "rows"])
        w.writerows(rows4)
    print("== v9 ==")
    rows9 = audit_puzzles(load_v9(), set(pd.read_csv(V9)["n"]))
    summarize_audit(rows9)
    with open(MARGIN_V9, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "status", "min_margin", "near_pairs", "rows"])
        w.writerows(rows9)


def build():
    changed = diff_v4_v9()
    print("float64-changed puzzles v4->v9:", len(changed), changed)

    v4 = load_v4()
    v9 = load_v9()
    base_scores = certify_subset(v4, changed)

    keep = {}
    revert = []
    for n in changed:
        d9 = v9[v9["n"] == n].sort_values("square_id")
        chosen = None
        for eps in EPS_LADDER:
            d = eps_scale(d9, eps)
            squares = build_squares_fast(d)
            status, margin, _ = puzzle_margin(squares)
            if status == "ok-float" and margin >= MARGIN_TARGET:
                chosen = (eps, d, margin)
                break
        if chosen is None:
            revert.append(n)
            print(f"n={n:4d} no eps in ladder reached the margin target")
            continue
        keep[n] = chosen
        print(f"n={n:4d} eps={chosen[0]:.1e} centroid-scale margin={chosen[2]:+.3e}")

    accept = {}
    if keep:
        cand = pd.concat([keep[n][1] for n in sorted(keep)])
        res = certify_subset(cand, sorted(keep))
        for n in sorted(keep):
            sc, msg, _ = res[n]
            so, mo, _ = base_scores[n]
            if msg == "ok" and sc < so:
                accept[n] = (sc, so)
                print(f"ACCEPT n={n:4d} eps={keep[n][0]:.1e} margin={keep[n][2]:+.2e} "
                      f"v4={so:.9f} new={sc:.9f} gain={so - sc:.3e}")
            else:
                revert.append(n)
                print(f"REVERT n={n:4d} msg={str(msg)[:40]} sc={sc} so={so}")

    gain = sum(so - sc for sc, so in accept.values())
    print(f"accepted={len(accept)} reverted={sorted(set(revert))}")
    print(f"expected total score = {V4_TOTAL - gain:.10f}  (gain {gain:.3e})")

    drop_ns = set(accept)
    parts = [v4[~v4["n"].isin(drop_ns)]]
    for n in sorted(accept):
        parts.append(keep[n][1])
    final = pd.concat(parts).sort_values(["n", "square_id"]).reset_index(drop=True)
    final["id"] = range(len(final))
    final = final[["id", "n", "square_id", "x", "y", "angle"]]
    final.to_csv(OUT, index=False)
    print("wrote", OUT, "rows", len(final))

    with open(REPORT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "action", "eps", "margin", "v4_score", "new_score"])
        for n in sorted(accept):
            sc, so = accept[n]
            w.writerow([n, "accept", keep[n][0], keep[n][2], so, sc])
        for n in sorted(set(revert)):
            w.writerow([n, "revert", "", "", base_scores[n][0], ""])

    fa = {}
    for n in sorted(accept):
        d = final[final["n"] == n]
        d = d.assign(x_str=d["x"].map(repr), y_str=d["y"].map(repr),
                     angle_str=d["angle"].map(repr))
        fa[n] = puzzle_margin(build_squares_fast(d))[:2]
    if fa:
        worst = min(m for s, m in fa.values() if s == "ok-float")
        all_ok = all(s == "ok-float" for s, _ in fa.values())
        print(f"final margin audit: changed-in-output={len(fa)} "
              f"all-ok={all_ok} worst={worst:.3e}")


TRUE_GAP_TARGET = 1e-12
NEAR_WINDOW = 1e-6
TRUE_DPS = 60


def mp_squares(rows):
    """High-precision corner data: list of (xs4, ys4, c, s) as mpf."""
    old = mpmath.mp.dps
    mpmath.mp.dps = TRUE_DPS
    try:
        half = mpmath.mpf(1) / 2
        out = []
        for x_s, y_s, a_s in zip(rows["x_str"], rows["y_str"], rows["angle_str"]):
            cx = M.parse_value_mp(x_s, TRUE_DPS)
            cy = M.parse_value_mp(y_s, TRUE_DPS)
            a = M.parse_value_mp(a_s, TRUE_DPS)
            c = mpmath.cos(a)
            s = mpmath.sin(a)
            p = half * c
            q = half * s
            xs = [cx + p - q, cx - p - q, cx - p + q, cx + p + q]
            ys = [cy + q + p, cy - q + p, cy - q - p, cy + q - p]
            out.append((xs, ys, c, s))
        return out
    finally:
        mpmath.mp.dps = old


def true_pair_slack(si, sj):
    """Best-axis true separation slack (mpf) between two squares; >0 = gap."""
    xi, yi, ci, si_ = si
    xj, yj, cj, sj_ = sj
    axes = ((ci, si_), (-si_, ci), (cj, sj_), (-sj_, cj))
    best = None
    for ax, ay in axes:
        p1 = [ax * x + ay * y for x, y in zip(xi, yi)]
        p2 = [ax * x + ay * y for x, y in zip(xj, yj)]
        overlap = min(max(p1), max(p2)) - max(min(p1), min(p2))
        slack = -overlap
        if best is None or slack > best:
            best = slack
    return best


def puzzle_true_min_gap(rows):
    """Min true slack over near pairs (float64 window), float or math.inf."""
    squares = build_squares_fast(rows)
    pairs = []
    for i, j in M.sort_and_sweep(squares):
        s = pair_slack(squares[i], squares[j])
        if s <= NEAR_WINDOW:
            pairs.append((i, j))
    if not pairs:
        return math.inf
    msq = mp_squares(rows)
    old = mpmath.mp.dps
    mpmath.mp.dps = TRUE_DPS
    try:
        worst = None
        for i, j in pairs:
            t = true_pair_slack(msq[i], msq[j])
            if worst is None or t < worst:
                worst = t
        return float(worst)
    finally:
        mpmath.mp.dps = old


def true_worker(task):
    n, xs, ys, as_ = task
    rows = pd.DataFrame({"x_str": xs, "y_str": ys, "angle_str": as_})
    return n, puzzle_true_min_gap(rows)


def run_true_audit(which):
    if which == "v4":
        df = load_v4()
        ns_all = sorted(set(df["n"]))
        out_csv = TRUEGAP_V4
    else:
        df = load_v9()
        ns_all = diff_v4_v9()
        out_csv = TRUEGAP_V9
    tasks = []
    for n in ns_all:
        d = df[df["n"] == n].sort_values("square_id")
        tasks.append((n, list(d["x_str"]), list(d["y_str"]), list(d["angle_str"])))
    with multiprocessing.Pool(8) as pool:
        res = pool.map(true_worker, tasks, chunksize=4)
    res.sort(key=lambda r: r[1])
    gaps = [g for _, g in res]
    finite = [g for g in gaps if math.isfinite(g)]
    print(f"== {which} true-gap audit: puzzles={len(res)} "
          f"no-near-pairs={sum(1 for g in gaps if not math.isfinite(g))}")
    if finite:
        qs = np.percentile(finite, [0, 1, 5, 50])
        print(f"  min={qs[0]:.3e} p1={qs[1]:.3e} p5={qs[2]:.3e} p50={qs[3]:.3e}")
    print("  worst 12:", [(n, f"{g:.2e}") for n, g in res[:12]])
    return dict(res)


def float64_L(df):
    """Metric-style bounding side per puzzle, float64 fast path."""
    a = np.abs(df["angle"].to_numpy(dtype=float))
    h = np.abs(np.cos(a)) + np.abs(np.sin(a))
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    g = pd.DataFrame({"n": df["n"].to_numpy(), "xl": x - h / 2, "xh": x + h / 2,
                      "yl": y - h / 2, "yh": y + h / 2}).groupby("n")
    return np.maximum(g["xh"].max() - g["xl"].min(), g["yh"].max() - g["yl"].min())


def assemble_text(keep, accept):
    """Write v10 as TEXT surgery: v4 lines byte-verbatim for untouched
    puzzles (Kaggle-proven bytes), repr-text rows for accepted replacements."""
    with open(V4, newline="") as f:
        rdr = csv.reader(f)
        next(rdr)
        v4_rows = {}
        for r in rdr:
            v4_rows.setdefault(int(r[1]), []).append(r)
    out_lines = []
    nid = 0
    n_v4_lines = 0
    for n in range(1, 1001):
        if n in accept:
            d = keep[n][1].sort_values("square_id")
            sub = d[["n", "square_id", "x", "y", "angle"]]
            text = sub.to_csv(index=False, header=False)
            for ln in text.splitlines():
                out_lines.append(f"{nid},{ln}")
                nid += 1
        else:
            for r in sorted(v4_rows[n], key=lambda r: int(r[2])):
                out_lines.append(",".join([str(nid)] + r[1:]))
                nid += 1
                n_v4_lines += 1
    with open(OUT, "w", newline="") as f:
        f.write("id,n,square_id,x,y,angle\r\n")
        f.write("\r\n".join(out_lines) + "\r\n")
    print(f"wrote {OUT}: {len(out_lines)} rows "
          f"({n_v4_lines} byte-verbatim v4 rows, {len(out_lines)-n_v4_lines} replacement rows)")

    # verification: untouched puzzles byte-identical to v4 text
    with open(OUT, newline="") as f:
        rdr = csv.reader(f)
        next(rdr)
        new_rows = {}
        for r in rdr:
            new_rows.setdefault(int(r[1]), []).append(r)
    ok = True
    for n, rows in new_rows.items():
        if n in accept:
            continue
        want = sorted(v4_rows[n], key=lambda r: int(r[2]))
        got = sorted(rows, key=lambda r: int(r[2]))
        if [",".join(r[1:]) for r in want] != [",".join(r[1:]) for r in got]:
            ok = False
            print("MISMATCH at n=", n)
            break
    ids = [int(r.split(",")[0]) for r in out_lines]
    if ids != list(range(len(out_lines))):
        ok = False
        print("ids not sequential-unique")
    print("untouched puzzles byte-identical to v4:", ok,
          f"({1000 - len(accept)} puzzles)")
    return ok


def build2():
    ch_df = pd.read_csv(CHANGES)
    intended = sorted(int(v) for v in ch_df["n"])
    v4 = load_v4()
    v9 = load_v9()
    L4 = float64_L(v4)
    L9 = float64_L(v9)
    gainers = sorted(int(n) for n in L9.index
                     if n in L4.index and L9[n] < L4[n] - 1e-9)
    cands = sorted(set(intended) | set(gainers))
    print("intended:", len(intended), " L-gainers:", len(gainers),
          " union candidates:", len(cands))

    base_scores = certify_subset(v4, cands)
    keep = {}
    revert = []
    for n in cands:
        d9 = v9[v9["n"] == n].sort_values("square_id")
        chosen = None
        for eps in EPS_LADDER:
            d = eps_scale(d9, eps)
            g = puzzle_true_min_gap(d)
            if g >= TRUE_GAP_TARGET:
                chosen = (eps, d, g)
                break
        if chosen is None:
            g_best = puzzle_true_min_gap(eps_scale(d9, EPS_LADDER[-1]))
            revert.append(n)
            print(f"n={n:4d} eps-ladder failed (best true gap {g_best:.2e})")
            continue
        keep[n] = chosen
        print(f"n={n:4d} eps={chosen[0]:.1e} true_gap={float(chosen[2]):.3e}")

    accept = {}
    if keep:
        cand = pd.concat([keep[n][1] for n in sorted(keep)])
        res = certify_subset(cand, sorted(keep))
        for n in sorted(keep):
            sc, msg, _ = res[n]
            so, mo, _ = base_scores[n]
            if msg == "ok" and sc < so:
                accept[n] = (sc, so)
                print(f"ACCEPT n={n:4d} eps={keep[n][0]:.1e} "
                      f"gap={float(keep[n][2]):.2e} v4={so:.9f} new={sc:.9f} "
                      f"gain={so - sc:.3e}")
            else:
                revert.append(n)
                print(f"REVERT n={n:4d} msg={str(msg)[:40]} sc={sc} so={so}")

    gain = sum(so - sc for sc, so in accept.values())
    print(f"accepted={len(accept)} reverted={sorted(set(revert))}")
    print(f"expected total score = {V4_TOTAL - gain:.10f}  (gain {gain:.3e})")

    drop_ns = set(accept)
    assemble_text(keep, accept)
    rep_rows = [[n, "accept", keep[n][0], float(keep[n][2]),
                 accept[n][1], accept[n][0]] for n in sorted(accept)]
    rep_rows += [[n, "revert", None, None, base_scores[n][0], None]
                 for n in sorted(set(revert))]
    pd.DataFrame(rep_rows, columns=["n", "action", "eps", "true_gap",
                                    "v4_score", "new_score"]).to_csv(REPORT, index=False)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build2"
    if cmd == "audit":
        run_audit()
    elif cmd == "truegap":
        run_true_audit("v4")
        run_true_audit("v9")
    elif cmd == "diff":
        print(diff_v4_v9())
    else:
        build2()
