"""Fast float scorer for squares-in-squares submissions.

Per puzzle n: parse rows, compute rotated corners (numpy), L = max(max_x-min_x, max_y-min_y),
overlap margin = min over pairs of (minimal separation gap); negative = overlap.
score(n) = L/sqrt(n)-1 ; sum over n present. Reports worst overlaps per n.
Usage: python score_fast.py sub.csv [--details out.csv] [--max-gap-report N]
"""
import sys, math, argparse
import numpy as np
from collections import defaultdict

def parse(path):
    per = defaultdict(list)
    with open(path) as f:
        header = f.readline().strip().split(',')
        idx = {c: i for i, c in enumerate(header)}
        for line in f:
            p = line.strip().split(',')
            if len(p) < 6: continue
            n = int(p[idx['n']])
            per[n].append((float(p[idx['x']]), float(p[idx['y']]), float(p[idx['angle']])))
    return per

def corners(x, y, a):
    c, s = np.cos(a), np.sin(a)
    h = 0.5
    # corners of unit square centered at (x,y) rotated by a
    dx = np.array([ h, h,-h,-h]); dy = np.array([ h,-h,-h, h])
    cx = x + dx*c - dy*s
    cy = y + dx*s + dy*c
    return cx, cy

def score_puzzle(n, placements, tol=-1e-9):
    P = np.array(placements)
    x, y, a = P[:,0], P[:,1], P[:,2]
    cx = x[:,None] + (np.array([.5,.5,-.5,-.5])[None,:]*np.cos(a)[:,None] - np.array([.5,-.5,-.5,.5])[None,:]*np.sin(a)[:,None])
    cy = y[:,None] + (np.array([.5,.5,-.5,-.5])[None,:]*np.sin(a)[:,None] + np.array([.5,-.5,-.5,.5])[None,:]*np.cos(a)[:,None])
    Lx = cx.max()-cx.min(); Ly = cy.max()-cy.min()
    L = max(Lx, Ly)
    # overlap check via separating-axis for axis-aligned bounding of rotated squares is not valid;
    # use conservative polygon SAT on doubles
    worst = 0.0
    m = n
    # precompute edge normals (4 per square, but rotated squares share normal directions per square)
    for i in range(m):
        ci = np.array([cx[i], cy[i]]).T  # 4x2
        for j in range(i+1, m):
            cj = np.array([cx[j], cy[j]]).T
            # SAT: project both onto axes of both squares (4 unique normals)
            sep = -1e18
            for k in range(2):
                nx, ny = -math.sin(a[i]), math.cos(a[i])
                if k == 1: nx, ny = math.cos(a[i]), math.sin(a[i])
                pi = ci @ np.array([nx, ny]); pj = cj @ np.array([nx, ny])
                sep = max(sep, max(pj.min()-pi.max(), pi.min()-pj.max()))
                nx, ny = -math.sin(a[j]), math.cos(a[j])
                if k == 1: nx, ny = math.cos(a[j]), math.sin(a[j])
                pi = ci @ np.array([nx, ny]); pj = cj @ np.array([nx, ny])
                sep = max(sep, max(pj.min()-pi.max(), pi.min()-pj.max()))
            gap = sep  # >0 means separated (by SAT on convex polys, max over axes of min separation)
            if gap < worst: worst = gap
            if worst < tol and m > 200:
                break
        if worst < tol and m > 200:
            break
    return L, worst

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--details')
    ap.add_argument('--skip-overlap', action='store_true')
    args = ap.parse_args()
    per = parse(args.csv)
    total = 0.0
    rows = []
    for n in sorted(per):
        L, worst = score_puzzle(n, per[n]) if not args.skip_overlap else (None, None)
        if L is None:
            continue
        s = L/math.sqrt(n) - 1.0
        total += s
        rows.append((n, L, s, worst))
    for n, L, s, w in rows:
        flag = '' if (w is None or w >= -1e-12) else f'  OVERLAP {w:.3e}'
        print(f'n={n:4d} L={L:.12f} score={s:.9f}{flag}')
    print(f'TOTAL {total:.9f}  puzzles={len(rows)}')
    if args.details:
        with open(args.details, 'w') as f:
            f.write('n,L,score,worst_gap\n')
            for n, L, s, w in rows:
                f.write(f'{n},{L:.15f},{s:.12f},{w}\n')

if __name__ == '__main__':
    main()
