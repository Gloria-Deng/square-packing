// packtool: fast per-puzzle scoring, best-of merge, and numeric overlap audit
// for squares-in-squares submissions.
//
// Modes:
//   packtool merge out.csv report.csv src1.csv [src2.csv ...]
//       Best-of merge: for each n keep the packing with smallest bounding side L.
//       Writes merged submission (17 digits) and report (n,L,score,min_gap,src).
//   packtool score sub.csv [report.csv]
//       Score one submission, print total; optional report csv.
//   packtool split sub.csv outdir/
//       Write one packing per puzzle to outdir/pack_n.csv  (n,x,y,angle lines)
//   packtool join list.txt out.csv
//       list.txt lines: n packingfile  -> assemble submission from per-puzzle files
//
// Overlap test: SAT over the 4 separating axes of two rotated squares, long double.
// A packing is rejected (flagged) if any pair gap < -GAPTOL (overlap deeper than tol).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <map>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <chrono>

typedef long double ld;
// zig-windows-safe rendering of long double (printf %Lg is broken there)
static std::string fmt_ld(ld v) {
    char b[40];
    snprintf(b, sizeof b, "%.17g", (double)v);
    return std::string(b);
}

static const ld GAPTOL = -1e-9;   // allow contacts up to 1e-9 deep (numerical); report them

struct Sq { ld x, y, a; std::string rx, ry, ra; };

struct Packing {
    int n = 0;
    ld L = 0;
    ld min_gap = 0;
    int src = -1;
    std::vector<Sq> s;
};

static inline void corners(const Sq& q, ld cx[4], ld cy[4]) {
    ld c = cosl(q.a), s = sinl(q.a);
    static const ld h = 0.5L;
    static const ld dx[4] = { h, h, -h, -h };
    static const ld dy[4] = { h, -h, -h, h };
    for (int k = 0; k < 4; k++) { cx[k] = q.x + dx[k]*c - dy[k]*s; cy[k] = q.y + dx[k]*s + dy[k]*c; }
}

// exact-ish min gap via SAT: positive = separated, negative = overlap depth
static inline ld sat_gap(const Sq& A, const Sq& B, ld cax[2], ld sax[2]) {
    ld ci[4], cj[4], ai[4], bi[4];
    corners(A, ci, cj); corners(B, ai, bi);
    (void)cj;
    ld best = -1e30L;
    ld nx[4], ny[4];
    // axes: normal1 = (-sin a, cos a), normal2 = (cos a, sin a) for each square
    nx[0] = -sinl(A.a); ny[0] = cosl(A.a);
    nx[1] = cosl(A.a);  ny[1] = sinl(A.a);
    nx[2] = -sinl(B.a); ny[2] = cosl(B.a);
    nx[3] = cosl(B.a);  ny[3] = sinl(B.a);
    for (int k = 0; k < 4; k++) {
        ld pi0 = 1e30L, pi1 = -1e30L, pj0 = 1e30L, pj1 = -1e30L;
        for (int t = 0; t < 4; t++) {
            ld p = ci[t]*nx[k] + cj[t]*ny[k]; if (p < pi0) pi0 = p; if (p > pi1) pi1 = p;
            p = ai[t]*nx[k] + bi[t]*ny[k];   if (p < pj0) pj0 = p; if (p > pj1) pj1 = p;
        }
        ld g = std::max(pj0 - pi1, pi0 - pj1);
        if (g > best) best = g;
    }
    (void)cax; (void)sax;
    return best;
}

// bounding side (translation invariant)
static inline ld bound_L(const std::vector<Sq>& s) {
    ld mnx = 1e30L, mny = 1e30L, mxx = -1e30L, mxy = -1e30L;
    for (auto& q : s) {
        ld cx[4], cy[4]; corners(q, cx, cy);
        for (int k = 0; k < 4; k++) {
            mnx = std::min(mnx, cx[k]); mxx = std::max(mxx, cx[k]);
            mny = std::min(mny, cy[k]); mxy = std::max(mxy, cy[k]);
        }
    }
    return std::max(mxx - mnx, mxy - mny);
}

struct Grid { // uniform grid for neighbor search
    ld cell;
    int W;
    std::vector<std::vector<int>> buckets;
    void build(const std::vector<Sq>& s, ld extent) {
        cell = std::max(1.0L, extent / 8.0L);
        W = (int)(extent / cell) + 3;
        buckets.assign((size_t)W*W, {});
        for (int i = 0; i < (int)s.size(); i++) {
            int gx = (int)floorl((s[i].x - lox) / cell) + 1;
            int gy = (int)floorl((s[i].y - loy) / cell) + 1;
            gx = std::min(W-1, std::max(0, gx)); gy = std::min(W-1, std::max(0, gy));
            buckets[(size_t)gy*W + gx].push_back(i);
        }
    }
    ld lox = 0, loy = 0;
};

// full pairwise min gap with spatial pruning
static ld min_gap_all(const std::vector<Sq>& s, ld extent) {
    Grid g; g.lox = -extent; g.loy = -extent; g.build(s, 3*extent);
    ld worst = 1e30L;
    int n = (int)s.size();
    for (int i = 0; i < n; i++) {
        int gx = (int)floorl((s[i].x - g.lox) / g.cell) + 1;
        int gy = (int)floorl((s[i].y - g.loy) / g.cell) + 1;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            int x = gx + dx, y = gy + dy;
            if (x < 0 || y < 0 || x >= g.W || y >= g.W) continue;
            for (int j : g.buckets[(size_t)y*g.W + x]) {
                if (j <= i) continue;
                ld gij = sat_gap(s[i], s[j], nullptr, nullptr);
                if (gij < worst) worst = gij;
                if (worst < GAPTOL) return worst; // early out: already too deep
            }
        }
    }
    return worst;
}

static std::vector<Packing> g_best(1001);
static bool g_seen[1001];

static bool parse_rows(const std::string& path, int src,
                       std::vector<std::vector<Sq>>& per_n) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    std::string line;
    std::getline(f, line); // header
    // header: id,n,square_id,x,y,angle  (be liberal: find columns)
    int cn = 1, cx = 3, cy = 4, ca = 5;
    {
        std::vector<std::string> h; std::stringstream ss(line);
        std::string t;
        while (std::getline(ss, t, ',')) h.push_back(t);
        for (int i = 0; i < (int)h.size(); i++) {
            if (h[i] == "n") cn = i;
            else if (h[i] == "x") cx = i;
            else if (h[i] == "y") cy = i;
            else if (h[i] == "angle") ca = i;
        }
    }
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        // parse fields (no quoted commas in this format)
        std::vector<const char*> fp; std::vector<std::string> keep;
        {
            std::stringstream ss(line); std::string t;
            while (std::getline(ss, t, ',')) keep.push_back(t);
        }
        if ((int)keep.size() <= ca) continue;
        int n = atoi(keep[cn].c_str());
        if (n < 1 || n > 1000) continue;
        Sq q; q.x = strtold(keep[cx].c_str(), nullptr);
        q.y = strtold(keep[cy].c_str(), nullptr);
        q.a = strtold(keep[ca].c_str(), nullptr);
        q.rx = keep[cx]; q.ry = keep[cy]; q.ra = keep[ca];
        if ((int)per_n[n].size() < n) per_n[n].push_back(q);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: see source\n"); return 2; }
    std::string mode = argv[1];
    auto t0 = std::chrono::steady_clock::now();

    if (mode == "merge" || mode == "score") {
        std::vector<std::vector<Sq>> per_n[64];
        std::vector<std::string> srcs;
        int outi = 2, repi = 3, first_src = 4;
        if (mode == "score") { outi = -1; repi = (argc > 3) ? 3 : -1; first_src = 2; }
        for (int a = first_src; a < argc; a++) {
            if (srcs.size() >= 64) break;
            srcs.push_back(argv[a]);
            per_n[srcs.size()-1].resize(1001);
            parse_rows(argv[a], (int)srcs.size()-1, per_n[srcs.size()-1]);
        }
        // pick best per n
        std::string merged;
        std::ostringstream rep;
        rep << "n,L,score,min_gap,src\n";
        double total = 0; int cnt = 0, badcnt = 0;
        merged.reserve(1 << 26);
        merged += "id,n,square_id,x,y,angle\n";
        long long id = 0;
        for (int n = 1; n <= 1000; n++) {
            int bi = -1; ld bl = 1e30L;
            std::vector<Sq> tmp;
            for (int si = 0; si < (int)srcs.size(); si++) {
                auto& v = per_n[si][n];
                if ((int)v.size() != n) continue;
                ld L = bound_L(v);
                if (L < bl) { bl = L; bi = si; tmp = v; }
            }
            if (bi < 0) continue;
            ld gap = min_gap_all(tmp, bl);
            ld score = bl / sqrtl((ld)n) - 1.0L;
            bool bad = gap < GAPTOL;
            if (bad) badcnt++;
            total += (double)score; cnt++;
            g_best[n].n = n; g_best[n].L = bl; g_best[n].min_gap = gap; g_best[n].src = bi; g_best[n].s = tmp;
            char buf[512];
            for (int i = 0; i < n; i++) {
                snprintf(buf, sizeof buf, "%lld,%d,%d,", id++, n, i);
                merged += buf;
                merged += tmp[i].rx; merged += ',';
                merged += tmp[i].ry; merged += ',';
                merged += tmp[i].ra; merged += '\n';
            }
            snprintf(buf, sizeof buf, "%d,%s,%s,%s,%s\n", n, fmt_ld(bl).c_str(), fmt_ld(score).c_str(), fmt_ld(gap).c_str(), srcs[bi].c_str());
            rep << buf;
        }
        printf("total %.9f over %d puzzles, flagged=%d, %.1fs\n",
               total, cnt, badcnt, std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
        if (outi >= 0) { std::ofstream f(argv[outi]); f << merged; }
        if (repi >= 0) { std::ofstream f(argv[repi]); f << rep.str(); }
        return 0;
    }
    if (mode == "merge64base") {
        // argv[2]=out argv[3]=report argv[4]=BASE (proven-safe) argv[5..]=challengers.
        // Start every n from BASE; a challenger replaces it only if lower L and gap64 >= SAFEGAP.
        std::vector<std::vector<Sq>> per_n[64];
        std::vector<std::string> srcs;
        for (int a = 5; a < argc; a++) {
            if (srcs.size() >= 64) break;
            srcs.push_back(argv[a]);
            per_n[srcs.size()-1].resize(1001);
            parse_rows(argv[a], (int)srcs.size()-1, per_n[srcs.size()-1]);
        }
        std::vector<std::vector<Sq>> base(1001);
        parse_rows(argv[4], -1, base);
        const ld SAFEGAP = 2e-11;
        std::ostringstream merged, rep;
        merged << "id,n,square_id,x,y,angle' + BS + 'n";
        rep << "n,L,score,min_gap64,src' + BS + 'n";
        long long id = 0; double total = 0; int cnt = 0, chg = 0;
        for (int n = 1; n <= 1000; n++) {
            std::vector<Sq> d;
            ld bl = 1e30L; int bi = -1;
            if ((int)base[n].size() == n) {
                d = base[n];
                for (auto& q : d) { q.x = (double)q.x; q.y = (double)q.y; q.a = (double)q.a; }
                bl = bound_L(d); bi = -2; // base
            }
            for (int si = 0; si < (int)srcs.size(); si++) {
                auto& v = per_n[si][n];
                if ((int)v.size() != n) continue;
                std::vector<Sq> dd = v;
                for (auto& q : dd) { q.x = (double)q.x; q.y = (double)q.y; q.a = (double)q.a; }
                ld L = bound_L(dd);
                if (L >= bl) continue;
                ld gap = min_gap_all(dd, L);
                if (gap < SAFEGAP) continue;
                bl = L; d = dd; bi = si;
            }
            if (bi == -2) { /* replaced check for stats */ }
            if (bi >= 0) {
                if (bi >= 0 && d.size() == (size_t)n && bi != -2) chg++;
            }
            if (bi < 0) { fprintf(stderr, "n=%d MISSING\n", n); continue; }
            ld gapf = min_gap_all(d, bl);
            if (gapf < 0) { fprintf(stderr, "n=%d WARNING gap64=%s\n", n, fmt_ld(gapf).c_str()); }
            ld score = bl / sqrtl((ld)n) - 1.0L;
            total += (double)score; cnt++;
            char buf[512];
            for (int i = 0; i < n; i++) {
                snprintf(buf, sizeof buf, "%lld,%d,%d,%.17g,%.17g,%.17g' + BS + 'n", id++, n, i, (double)d[i].x, (double)d[i].y, (double)d[i].a);
                merged << buf;
            }
            snprintf(buf, sizeof buf, "%d,%s,%s,%s,%s' + BS + 'n", n, fmt_ld(bl).c_str(), fmt_ld(score).c_str(), fmt_ld(gapf).c_str(), (bi == -2 ? "BASE" : srcs[bi].c_str()));
            rep << buf;
        }
        printf("merge64base total %.9f over %d puzzles, challengers=%d' + BS + 'n", total, cnt, chg);
        { std::ofstream f(argv[2]); f << merged.str(); }
        { std::ofstream f(argv[3]); f << rep.str(); }
        return 0;
    }
    if (mode == "merge64") {
        // Kaggle-safe best-of merge: L computed and packed chosen on float64-rounded coords,
        // requiring min gap (double SAT) >= SAFEGAP. Fallback ladder relaxes the gap.
        std::vector<std::vector<Sq>> per_n[64];
        std::vector<std::string> srcs;
        for (int a = 4; a < argc; a++) {
            if (srcs.size() >= 64) break;
            srcs.push_back(argv[a]);
            per_n[srcs.size()-1].resize(1001);
            parse_rows(argv[a], (int)srcs.size()-1, per_n[srcs.size()-1]);
        }
        const ld SAFEGAP = 2e-11;
        std::ostringstream merged, rep;
        merged << "id,n,square_id,x,y,angle\n";
        rep << "n,L,score,min_gap64,src\n";
        long long id = 0; double total = 0; int cnt = 0, repaired = 0;
        for (int n = 1; n <= 1000; n++) {
            int bi = -1; ld bl = 1e30L, bgap = -1e30L;
            std::vector<Sq> tmp;
            for (int ladder = 0; ladder < 4 && bi < 0; ladder++) {
                ld need = (ladder == 0) ? SAFEGAP : (ladder == 1) ? 2e-12 : (ladder == 2) ? 0.0L : -2e-12;
                for (int si = 0; si < (int)srcs.size(); si++) {
                    auto& v = per_n[si][n];
                    if ((int)v.size() != n) continue;
                    // round to double
                    std::vector<Sq> d = v;
                    for (auto& q : d) { q.x = (double)q.x; q.y = (double)q.y; q.a = (double)q.a; }
                    ld L = bound_L(d);
                    if (L >= bl) continue;
                    ld gap = min_gap_all(d, L);
                    if (gap < need) continue;
                    bl = L; bi = si; tmp = d; bgap = gap;
                }
                if (bi >= 0) break;
            }
            if (bi < 0) {
                // last resort: take smallest-L source and repair-scale to open 2e-11 clearance
                ld bestl = 1e30L; int bsi = -1;
                for (int si = 0; si < (int)srcs.size(); si++) {
                    auto& v = per_n[si][n];
                    if ((int)v.size() != n) continue;
                    ld L = bound_L(v);
                    if (L < bestl) { bestl = L; bsi = si; }
                }
                std::vector<Sq> d = per_n[bsi][n];
                for (auto& q : d) { q.x = (double)q.x; q.y = (double)q.y; q.a = (double)q.a; }
                ld L = bound_L(d);
                // scale positions about bbox center by f so every pair gap >= 2e-11
                ld f = 1.0L;
                {
                    Grid g; g.lox = -L; g.loy = -L; g.build(d, 3*L);
                    for (int i = 0; i < n; i++) {
                        int gx = (int)floorl((d[i].x - g.lox) / g.cell) + 1, gy = (int)floorl((d[i].y - g.loy) / g.cell) + 1;
                        for (int dy2 = -1; dy2 <= 1; dy2++) for (int dx2 = -1; dx2 <= 1; dx2++) {
                            int X = gx + dx2, Y = gy + dy2;
                            if (X < 0 || Y < 0 || X >= g.W || Y >= g.W) continue;
                            for (int j : g.buckets[(size_t)Y*g.W + X]) {
                                if (j <= i) continue;
                                ld gij = sat_gap(d[i], d[j], nullptr, nullptr);
                                // distance between centers
                                ld dist = sqrtl((d[i].x-d[j].x)*(d[i].x-d[j].x) + (d[i].y-d[j].y)*(d[i].y-d[j].y));
                                if (dist > 1e-12L) {
                                    ld need = (2e-11L - gij) / dist;
                                    if (need > f) f = need;
                                }
                            }
                        }
                    }
                }
                if (f > 1.0L) {
                    ld cx0 = 0, cy0 = 0;
                    for (auto& q : d) { cx0 += q.x; cy0 += q.y; }
                    cx0 /= n; cy0 /= n;
                    for (auto& q : d) { q.x = cx0 + (q.x - cx0) * f; q.y = cy0 + (q.y - cy0) * f; }
                    L = bound_L(d);
                    repaired++;
                }
                bl = L; bi = bsi; tmp = d; bgap = min_gap_all(d, L);
            }
            ld score = bl / sqrtl((ld)n) - 1.0L;
            total += (double)score; cnt++;
            char buf[512];
            for (int i = 0; i < n; i++) {
                snprintf(buf, sizeof buf, "%lld,%d,%d,%.17g,%.17g,%.17g\n", id++, n, i, (double)tmp[i].x, (double)tmp[i].y, (double)tmp[i].a);
                merged << buf;
            }
            snprintf(buf, sizeof buf, "%d,%s,%s,%s,%s\n", n, fmt_ld(bl).c_str(), fmt_ld(score).c_str(), fmt_ld(bgap).c_str(), srcs[bi].c_str());
            rep << buf;
        }
        printf("merge64 total %.9f over %d puzzles, repaired=%d\n", total, cnt, repaired);
        { std::ofstream f(argv[2]); f << merged.str(); }
        { std::ofstream f(argv[3]); f << rep.str(); }
        return 0;
    }
    if (mode == "split") {
        // split sub.csv into per-puzzle files
        std::vector<std::vector<Sq>> per_n(1001);
        parse_rows(argv[2], 0, per_n);
        std::string outdir = argv[3];
        for (int n = 1; n <= 1000; n++) {
            if ((int)per_n[n].size() != n) continue;
            char path[512]; snprintf(path, sizeof path, "%s/pack_%d.csv", outdir.c_str(), n);
            std::ofstream f(path);
            f.precision(19);
            for (auto& q : per_n[n])
                f << fmt_ld(q.x) << "," << fmt_ld(q.y) << "," << fmt_ld(q.a) << "\n";
        }
        printf("split done\n");
        return 0;
    }
    if (mode == "join") {
        // join list.txt (n path) into a submission; verify each
        std::ifstream lf(argv[2]);
        std::ofstream of(argv[3]);
        of << "id,n,square_id,x,y,angle\n";
        std::string line; long long id = 0; double total = 0;
        while (std::getline(lf, line)) {
            if (line.empty()) continue;
            int n; char path[512];
            if (sscanf(line.c_str(), "%d %511s", &n, path) != 2) continue;
            std::vector<Sq> s; std::ifstream f(path); std::string l2;
            while (std::getline(f, l2)) {
                if (l2.empty()) continue;
                Sq q; { char* e = nullptr; const char* p = l2.c_str();
                        q.x = strtod(p, &e); p = e; if (e == p) continue;
                        q.y = strtod(p, &e); p = e; if (e == p) continue;
                        q.a = strtod(p, &e); }
                s.push_back(q);
            }
            if ((int)s.size() != n) { fprintf(stderr, "n=%d bad size %zu\n", n, s.size()); return 1; }
            ld L = bound_L(s);
            ld gap = min_gap_all(s, L);
            if (gap < GAPTOL) { printf("n=%d OVERLAP gap=%s\n", n, fmt_ld(gap).c_str()); return 1; }
            for (int i = 0; i < n; i++)
                of << id++ << "," << n << "," << i << ","
                   << fmt_ld(s[i].x) << "," << fmt_ld(s[i].y) << "," << fmt_ld(s[i].a) << "\n";
            total += (double)(L / sqrtl((ld)n) - 1.0L);
        }
        printf("joined total %.9f\n", total);
        return 0;
    }
    fprintf(stderr, "unknown mode\n");
    return 2;
}
