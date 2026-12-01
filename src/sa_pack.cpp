// sa_pack: per-puzzle packing polisher for squares-in-squares.
//
// Takes an existing packing (n lines "x,y,angle"), repeatedly shrinks the
// bounding square and resolves overlaps with simulated annealing at fixed L,
// basin-hopping style. Free angles for small n. Writes the best packing found
// and a one-line report.
//
// Usage:
//   sa_pack n seed seconds gapmin pack_in.csv pack_out.csv
//     n        puzzle size (squares of side 1)
//     seed     rng seed
//     seconds  wall time budget
//     gapmin   required min pair gap to accept a shrink (e.g. 1e-9)
// Output: pack_out.csv lines "x,y,angle" (17 digits) if improved, else a copy
// of input; report line on stdout: "n seed old_L new_L improved"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
#include <fstream>
#include <sstream>

typedef double ld;

static inline ld sat_gap(ld ax, ld ay, ld aa, ld bx, ld by, ld ba,
                         ld cax, ld sax, ld cbx, ld sbx) {
    // corners
    ld acx[4], acy[4], bcx[4], bcy[4];
    const ld h = 0.5L;
    ld ca = cax, sa = sax, cb = cbx, sb = sbx;
    acx[0] = ax + (h*ca - h*sa); acy[0] = ay + (h*sa + h*ca);
    acx[1] = ax + (h*ca + h*sa); acy[1] = ay + (h*sa - h*ca);
    acx[2] = ax + (-h*ca + h*sa); acy[2] = ay + (-h*sa - h*ca);
    acx[3] = ax + (-h*ca - h*sa); acy[3] = ay + (-h*sa + h*ca);
    bcx[0] = bx + (h*cb - h*sb); bcy[0] = by + (h*sb + h*cb);
    bcx[1] = bx + (h*cb + h*sb); bcy[1] = by + (h*sb - h*cb);
    bcx[2] = bx + (-h*cb + h*sb); bcy[2] = by + (-h*sb - h*cb);
    bcx[3] = bx + (-h*cb - h*sb); bcy[3] = by + (-h*sb + h*cb);
    ld best = -1e30L;
    ld nx[4], ny[4];
    nx[0] = -sa; ny[0] = ca; nx[1] = ca; ny[1] = sa;
    nx[2] = -sb; ny[2] = cb; nx[3] = cb; ny[3] = sb;
    for (int k = 0; k < 4; k++) {
        ld a0 = 1e30L, a1 = -1e30L, b0 = 1e30L, b1 = -1e30L;
        for (int t = 0; t < 4; t++) {
            ld p = acx[t]*nx[k] + acy[t]*ny[k]; if (p < a0) a0 = p; if (p > a1) a1 = p;
            p = bcx[t]*nx[k] + bcy[t]*ny[k];   if (p < b0) b0 = p; if (p > b1) b1 = p;
        }
        ld g = std::max(b0 - a1, a0 - b1);
        if (g > best) best = g;
    }
    return best;
}

struct State {
    int n;
    ld L;                    // container side
    ld lam = 1.0L;           // penalty weight (kept 1; depth^2 scale handled by T)
    std::vector<ld> x, y, a, c, s;
    std::vector<ld> best_x, best_y, best_a;
    ld best_L = 1e30L;
    // grid
    ld cell = 2.0L; int W = 0;
    std::vector<std::vector<int>> buck;
    // scratch
    std::vector<int> mark, cand;

    void init_grid() {
        W = (int)(L / cell) + 4;
        buck.assign((size_t)W*W, {});
        for (int i = 0; i < n; i++) {
            int gx = (int)floorl(x[i] / cell) + 2, gy = (int)floorl(y[i] / cell) + 2;
            gx = std::min(W - 1, std::max(0, gx)); gy = std::min(W - 1, std::max(0, gy));
            buck[(size_t)gy*W + gx].push_back(i);
        }
        mark.assign(n + 1, -1);
        cand.reserve(256);
    }

    void move_cell(int i, int ogx, int ogy) {
        int gx = (int)floorl(x[i] / cell) + 2, gy = (int)floorl(y[i] / cell) + 2;
        gx = std::min(W - 1, std::max(0, gx)); gy = std::min(W - 1, std::max(0, gy));
        if (gx != ogx || gy != ogy) {
            auto& b = buck[(size_t)ogy*W + ogx];
            b.erase(std::find(b.begin(), b.end(), i));
            buck[(size_t)gy*W + gx].push_back(i);
        }
    }

    void gather(int i, ld px, ld py, int stamp) {
        int gx = (int)floorl(px / cell) + 2, gy = (int)floorl(py / cell) + 2;
        for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
            int X = gx + dx, Y = gy + dy;
            if (X < 0 || Y < 0 || X >= W || Y >= W) continue;
            for (int j : buck[(size_t)Y*W + X]) {
                if (j == i || mark[j] == stamp) continue;
                mark[j] = stamp; cand.push_back(j);
            }
        }
    }

    static constexpr ld CUSH = 2e-9; // require all gaps >= CUSH for certification safety
    ld wall_pen(int i, ld px, ld py, ld pa) const {
        ld cx4[4], cy4[4];
        ld cc = cosl(pa), ss = sinl(pa);
        const ld h = 0.5L;
        ld dxc[4] = { h, h, -h, -h }, dyc[4] = { h, -h, -h, h };
        for (int k = 0; k < 4; k++) { cx4[k] = px + dxc[k]*cc - dyc[k]*ss; cy4[k] = py + dxc[k]*ss + dyc[k]*cc; }
        ld e = 0;
        for (int k = 0; k < 4; k++) {
            if (cx4[k] < CUSH) { ld d = CUSH - cx4[k]; e += d*d; }
            if (cx4[k] > L - CUSH) { ld d = cx4[k] - (L - CUSH); e += d*d; }
            if (cy4[k] < CUSH) { ld d = CUSH - cy4[k]; e += d*d; }
            if (cy4[k] > L - CUSH) { ld d = cy4[k] - (L - CUSH); e += d*d; }
        }
        return e;
    }

    ld local_pen(int i, ld px, ld py, ld pa, ld pc, ld ps) {
        ld e = wall_pen(i, px, py, pa);
        for (int j : cand) {
            ld g = sat_gap(px, py, pa, x[j], y[j], a[j], pc, ps, c[j], s[j]) - CUSH;
            if (g < 0) e += g*g;
        }
        return e;
    }

    ld total_pen() {
        ld e = 0;
        for (int i = 0; i < n; i++) {
            e += wall_pen(i, x[i], y[i], a[i]);
            for (int j = i + 1; j < n; j++) {
                if (fabs(x[i] - x[j]) > 1.5L || fabs(y[i] - y[j]) > 1.5L) continue;
                ld g = sat_gap(x[i], y[i], a[i], x[j], y[j], a[j], c[i], s[i], c[j], s[j]) - CUSH;
                if (g < 0) e += g*g;
            }
        }
        return e;
    }

    ld min_gap_all() {
        ld worst = 1e30L;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                if (fabs(x[i] - x[j]) > 1.5L || fabs(y[i] - y[j]) > 1.5L) continue;
                ld g = sat_gap(x[i], y[i], a[i], x[j], y[j], a[j], c[i], s[i], c[j], s[j]);
                if (g < worst) worst = g;
            }
        return worst;
    }

    void snapshot(std::vector<ld>& sx, std::vector<ld>& sy, std::vector<ld>& sa) {
        sx = x; sy = y; sa = a;
    }
    void restore(const std::vector<ld>& sx, const std::vector<ld>& sy, const std::vector<ld>& sa) {
        x = sx; y = sy; a = sa;
        for (int i = 0; i < n; i++) { c[i] = cosl(a[i]); s[i] = sinl(a[i]); }
        init_grid();
    }
};

static std::chrono::steady_clock::time_point T0;
static double elapsed() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
}

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: sa_pack n seed seconds gapmin in.csv out.csv [allow_rotate]\n"); return 2; }
    int n = atoi(argv[1]);
    long seed = atol(argv[2]);
    double budget = atof(argv[3]);
    ld gapmin = strtold(argv[4], nullptr);
    const char* fin = argv[5];
    const char* fout = argv[6];
    int allow_rotate = (argc > 7) ? atoi(argv[7]) : (n <= 64 ? 1 : 0);

    T0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);

    State st; st.n = n;
    st.x.resize(n); st.y.resize(n); st.a.resize(n); st.c.resize(n); st.s.resize(n);
    {
        std::ifstream f(fin);
        if (!f) { fprintf(stderr, "cannot open %s\n", fin); return 1; }
        std::string line;
        int i = 0;
        while (std::getline(f, line) && i < n) {
            if (line.empty()) continue;
            if (sscanf(line.c_str(), "%lf,%lf,%lf", &st.x[i], &st.y[i], &st.a[i]) == 3) i++;
        }
        if (i != n) { fprintf(stderr, "bad packing size %d\n", i); return 1; }
    }
    // normalize: rotate angle[0..] mod nothing; compute bbox, shift so min at 0
    {
        ld mnx = 1e30L, mny = 1e30L;
        std::vector<ld> cx(n), cy(n);
        for (int i = 0; i < n; i++) {
            st.c[i] = cosl(st.a[i]); st.s[i] = sinl(st.a[i]);
            ld h = 0.5L, dxc[4] = { h, h, -h, -h }, dyc[4] = { h, -h, -h, h };
            for (int k = 0; k < 4; k++) {
                ld px = st.x[i] + dxc[k]*st.c[i] - dyc[k]*st.s[i];
                ld py = st.y[i] + dxc[k]*st.s[i] + dyc[k]*st.c[i];
                mnx = std::min(mnx, px); mny = std::min(mny, py);
            }
        }
        for (int i = 0; i < n; i++) { st.x[i] -= mnx; st.y[i] -= mny; }
        // measure L
        ld mxx = -1e30L, mxy = -1e30L; mnx = mny = 1e30L;
        for (int i = 0; i < n; i++) {
            ld h = 0.5L, dxc[4] = { h, h, -h, -h }, dyc[4] = { h, -h, -h, h };
            for (int k = 0; k < 4; k++) {
                ld px = st.x[i] + dxc[k]*st.c[i] - dyc[k]*st.s[i];
                ld py = st.y[i] + dxc[k]*st.s[i] + dyc[k]*st.c[i];
                mnx = std::min(mnx, px); mxx = std::max(mxx, px);
                mny = std::min(mny, py); mxy = std::max(mxy, py);
            }
        }
        st.L = std::max(mxx - mnx, mxy - mny);
    }
    ld start_L = st.L;
    st.best_L = start_L;
    st.best_x = st.x; st.best_y = st.y; st.best_a = st.a;
    st.init_grid();

    std::vector<ld> sx, sy, sa_;
    ld shrink_step = 5e-4;   // geometric size of each shrink attempt
    int consec_fail = 0, consec_ok = 0, resolves = 0;

    while (elapsed() < budget * 0.92) {
        ld shrink = 1.0 - shrink_step;
        st.snapshot(sx, sy, sa_);
        st.L *= shrink;
        st.init_grid();
        // anneal at fixed L until feasible or sweep cap
        bool ok = false;
        ld tp0 = st.total_pen();
        if (tp0 <= 0) {
            ok = true;
        } else {
            ld T = 0.3 * tp0 / n;              // temperature tracks residual energy scale
            ld Tmin = 1e-4 * tp0 / n;
            ld sigma = std::min(0.05, 4.0 * shrink_step);
            ld sig_a = allow_rotate ? 0.01 : 0.0;
            int sweeps = 0, max_sweeps = 1 << 30;
            int stall = 0, last_drop = 0;
            while (sweeps++ < max_sweeps) {
                for (int t = 0; t < n; t++) {
                    int i = (int)(rng() % n);
                    int gx = (int)floorl(st.x[i] / st.cell) + 2, gy = (int)floorl(st.y[i] / st.cell) + 2;
                    st.cand.clear();
                    st.gather(i, st.x[i], st.y[i], sweeps);
                    ld e0 = st.local_pen(i, st.x[i], st.y[i], st.a[i], st.c[i], st.s[i]);
                    ld nxp = st.x[i], nyp = st.y[i], nap = st.a[i];
                    static std::normal_distribution<ld> g1(0.0, 1.0), g2(0.0, 1.0);
                    nxp += g1(rng) * sigma; nyp += g1(rng) * sigma;
                    if (allow_rotate) nap += g2(rng) * sig_a;
                    ld nc = cosl(nap), ns = sinl(nap);
                    ld e1 = st.local_pen(i, nxp, nyp, nap, nc, ns);
                    bool acc;
                    if (e1 <= e0) acc = true;
                    else if (T <= 0) acc = false;
                    else {
                        ld u = (ld)((rng() >> 11) * 0x1.0p-53);
                        acc = u < expl((double)(-(e1 - e0) / T));
                    }
                    if (acc) {
                        st.x[i] = nxp; st.y[i] = nyp; st.a[i] = nap; st.c[i] = nc; st.s[i] = ns;
                        st.move_cell(i, gx, gy);
                    }
                }
                // strict feasibility check every sweep (grid-accelerated via total_pen? too slow: use early-exit pen scan)
                if ((sweeps & 15) == 0) {
                    ld tp = st.total_pen();
                    if (tp <= 0) { ok = true; break; }
                    // keep temperature proportional to residual scale, gently decaying
                    T = std::max(Tmin, std::min(T, 0.3 * tp / n));
                    if (tp > 0.5 * tp0 && sweeps - last_drop > 3000) { last_drop = sweeps; stall++; }
                    if (stall > 6) break;
                }
                if ((sweeps & 511) == 0 && elapsed() > budget * 0.92) break;
            }
        }
        resolves++;
        if (ok) {
            ld mg = st.min_gap_all();
            ld wall_bad = 0;
            for (int i = 0; i < n && wall_bad == 0; i++)
                wall_bad = st.wall_pen(i, st.x[i], st.y[i], st.a[i]);
            if (mg >= gapmin && wall_bad == 0) {
                st.best_L = st.L;
                st.best_x = st.x; st.best_y = st.y; st.best_a = st.a;
                consec_ok++; consec_fail = 0;
                if (consec_ok >= 3) { shrink_step *= 2.0; consec_ok = 0; }
            } else {
                // resolved but safety gap not met: walk L back up halfway
                st.L = st.L / shrink * (1.0 - shrink_step * 0.25);
                if (st.L > st.best_L) st.L = st.best_L;
                st.restore(sx, sy, sa_);
                consec_fail++; consec_ok = 0;
            }
        } else {
            st.L = st.best_L;
            st.restore(sx, sy, sa_);
            consec_fail++; consec_ok = 0;
            if (consec_fail >= 2) { shrink_step *= 0.5; consec_fail = 0; }
        }
        if (shrink_step < 1e-9) shrink_step = 1e-9;
        if (shrink_step > 5e-3) shrink_step = 5e-3;
    }
    if (getenv("SASTATS"))
        fprintf(stderr, "stats: resolves=%d n=%d final_step=%.3g\n", resolves, n, (double)shrink_step);

    bool improved = st.best_L < start_L - 1e-12;
    {
        std::ofstream f(fout);
        f.precision(17);
        const std::vector<ld>& X = improved ? st.best_x : st.x;
        const std::vector<ld>& Y = improved ? st.best_y : st.y;
        const std::vector<ld>& A = improved ? st.best_a : st.a;
        for (int i = 0; i < n; i++) f << X[i] << "," << Y[i] << "," << A[i] << "\n";
    }
    printf("%d %ld %.15g %.15g %d\n", n, seed, (double)start_L, (double)st.best_L, improved ? 1 : 0);
    return 0;
}
