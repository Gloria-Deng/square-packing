#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace {
constexpr double tolerance = 7e-11;
constexpr double pitch = 1.0 + 2e-10;
constexpr double maximum_radius = 1.21;

struct Obstacle {
    double u, v, c, s, radius;
};

bool intersect(double slope, double shift, double low, double high, double& a, double& b) {
    if (std::abs(slope) < 1e-14) return shift >= low && shift <= high;
    double p = (low-shift)/slope, q = (high-shift)/slope;
    if (p > q) std::swap(p, q);
    a = std::max(a, p);
    b = std::min(b, q);
    return a <= b;
}

std::vector<double> pack_line(const std::vector<Obstacle>& obstacles, double v,
                              double c, double s, double xmin, double xmax,
                              double ymin, double ymax) {
    double lo = -std::numeric_limits<double>::infinity();
    double hi = std::numeric_limits<double>::infinity();
    if (!intersect(c, -s*v, xmin, xmax, lo, hi) || !intersect(s, c*v, ymin, ymax, lo, hi)) return {};
    std::vector<std::pair<double,double>> forbidden;
    const auto first = std::lower_bound(obstacles.begin(), obstacles.end(), v-maximum_radius,
                                        [](const Obstacle& o, double y) { return o.v < y; });
    for (auto it = first; it != obstacles.end() && it->v <= v+maximum_radius; ++it) {
        const auto& o = *it;
        double dv = v-o.v;
        if (std::abs(dv) >= o.radius) continue;
        double a = std::max(-o.radius, lo-o.u), b = std::min(o.radius, hi-o.u);
        if (a > b) continue;
        if (!intersect(o.c, o.s*dv, -o.radius, o.radius, a,b)) continue;
        if (!intersect(-o.s, o.c*dv, -o.radius, o.radius, a,b)) continue;
        forbidden.emplace_back(o.u+a, o.u+b);
    }
    std::sort(forbidden.begin(), forbidden.end());
    std::vector<double> chosen;
    double next = lo;
    for (const auto& blocked : forbidden) {
        if (blocked.second < next) continue;
        while (next < blocked.first-tolerance && next <= hi) {
            chosen.push_back(next);
            next += pitch;
        }
        if (next <= blocked.second+tolerance) {
            if (blocked.second >= hi) return chosen;
            next = blocked.second+tolerance;
        }
    }
    while (next <= hi) {
        chosen.push_back(next);
        next += pitch;
    }
    return chosen;
}
}  // namespace

// All squares inserted here have the same orientation; a one-unit separation
// between parallel lines guarantees separation between every pair on those lines.
static int pack_lines(const double* anchors, int n, const double* phases, int phase_count,
                      double angle, double xmin, double xmax, double ymin, double ymax,
                      double clip_min, double clip_max, int samples, double* result) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double h = .5 * (std::abs(c)+std::abs(s));
    xmin += h; xmax -= h; ymin += h; ymax -= h;
    if (xmin > xmax || ymin > ymax) return 0;
    const double minv = std::max(clip_min,std::min(-s*xmin,-s*xmax) + std::min(c*ymin,c*ymax));
    const double maxv = std::min(clip_max,std::max(-s*xmin,-s*xmax) + std::max(c*ymin,c*ymax));
    if (minv > maxv) return 0;
    std::vector<double> rows;
    auto add = [&](double v) {
        if (v >= minv-tolerance && v <= maxv+tolerance) rows.push_back(std::min(maxv,std::max(minv,v)));
    };
    for (int j = 0; minv+j*pitch/samples <= maxv; ++j) add(minv+j*pitch/samples);
    for (int j = 0; maxv-j*pitch/samples >= minv; ++j) add(maxv-j*pitch/samples);
    for (int i = 0; i < phase_count; ++i) {
        add(phases[i]);
        add(phases[i] + 3e-10);
        add(phases[i] - 3e-10);
    }
    std::vector<Obstacle> obs;
    obs.reserve(n);
    for (int i = 0; i < n; ++i) {
        double x = anchors[3*i], y = anchors[3*i+1], delta = anchors[3*i+2]-angle;
        double ac = std::cos(delta), as = std::sin(delta);
        double u = c*x+s*y, v = -s*x+c*y;
        double r = .5*(1+std::abs(ac)+std::abs(as)) + 3e-10;
        obs.push_back({u,v,ac,as,r});
        add(v-r-tolerance);
        add(v+r+tolerance);
    }
    std::sort(obs.begin(), obs.end(), [](const Obstacle& a, const Obstacle& b) { return a.v < b.v; });
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(),rows.end(),[](double a,double b){return b-a < 2e-12;}), rows.end());
    const int k = static_cast<int>(rows.size());
    std::vector<std::vector<double>> placements(k);
    std::vector<int> best(k+1), previous(k+1), taken(k+1);
    for (int j = 0; j < k; ++j) {
        placements[j] = pack_line(obs,rows[j],c,s,xmin,xmax,ymin,ymax);
        int compatible = std::upper_bound(rows.begin(),rows.begin()+j,rows[j]-1+tolerance)-rows.begin();
        int density = static_cast<int>(placements[j].size())+best[compatible];
        if (density > best[j]) {
            best[j+1] = density;
            previous[j+1] = compatible;
            taken[j+1] = 1;
        } else {
            best[j+1] = best[j];
            previous[j+1] = j;
        }
    }
    int at = 0;
    for (int j = k; j > 0; j = previous[j]) {
        if (!taken[j]) continue;
        const double v = rows[j-1];
        for (double u : placements[j-1]) {
            result[3*at] = c*u-s*v;
            result[3*at+1] = s*u+c*v;
            result[3*at+2] = angle;
            ++at;
        }
    }
    return at;
}

extern "C" int pack_parallel_lines(const double* anchors, int n, const double* phases, int phase_count,
                                  double angle, double xmin, double xmax, double ymin, double ymax,
                                  int samples, double* result) {
    const double inf = std::numeric_limits<double>::infinity();
    return pack_lines(anchors,n,phases,phase_count,angle,xmin,xmax,ymin,ymax,-inf,inf,samples,result);
}

extern "C" int pack_parallel_corridor(const double* anchors, int n, const double* phases, int phase_count,
                                     double angle, double xmin, double xmax, double ymin, double ymax,
                                     double vmin, double vmax, int samples, double* result) {
    return pack_lines(anchors,n,phases,phase_count,angle,xmin,xmax,ymin,ymax,vmin,vmax,samples,result);
}
