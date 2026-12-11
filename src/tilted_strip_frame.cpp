#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

namespace {
constexpr double tolerance = 1e-10;

struct Strip {
    int count = 0;
    int length = 0;
    double angle = 0.;
    int rows = 0;
    double offset = 0.;
};

int cap_tiles(double w, double h, double offset, double s, double c, double dx) {
    int total = 0;
    for (int i = 0; i < static_cast<int>(h); ++i) {
        double left = std::max(0., dx + s + (i + 1. - offset) * c / s);
        int count = static_cast<int>(std::floor(w - left + tolerance));
        if (count <= 0) break;
        total += count;
    }
    return total;
}

Strip best_strip(double w, double h, int angles, const std::vector<double>& cosines,
                 const std::vector<double>& sines) {
    Strip best;
    if (w < 1. || h < 1.) return best;
    best.count = static_cast<int>(w + tolerance) * static_cast<int>(h + tolerance);
    int longest = std::min(32, static_cast<int>(w / cosines.back()));
    for (int b = 2; b <= longest; ++b) {
        for (int t = 1; t <= angles; ++t) {
            double c = cosines[t], s = sines[t];
            double row_width = b*c+s, row_height = b*s+c;
            if (row_width > w + tolerance || row_height > h + tolerance) continue;
            double shift = (w-row_width)/2;
            int full = static_cast<int>(std::floor((h-row_height)*c+tolerance))+1;
            for (int r = std::max(1, full-1); r <= full; ++r) {
                double free = std::max(0., h - (r-1)/c - row_height);
                for (int step = 0; step <= 8; ++step) {
                    double offset = free * step / 8;
                    int count = b*r + cap_tiles(w, h, offset, s, c, shift) +
                                cap_tiles(w, h, free-offset, s, c, shift);
                    if (count > best.count) best = {count, b, .86*t/angles, r, offset};
                }
            }
        }
    }
    return best;
}

std::vector<double> splits(double total, int slices) {
    std::vector<double> values;
    for (int i = 0; i <= slices; ++i) {
        double width = total * i / slices;
        if ((width == 0. || width >= 1.) && (width == total || total-width >= 1.)) {
            values.push_back(width);
        }
    }
    return values;
}
}  // namespace

// Record layout as west width, south width, then four strip descriptions in
// west, north, east, south order. The center is an axis-aligned p by q grid.
extern "C" int find_strip_frame(double side, int p, int q, int slices, int angles, double* result) {
    std::vector<double> sin_table(angles+1), cos_table(angles+1);
    for (int i = 0; i <= angles; ++i) {
        sin_table[i] = std::sin(.86*i/angles);
        cos_table[i] = std::cos(.86*i/angles);
    }
    auto horizontal = splits(side-p, slices);
    auto vertical = splits(side-q, slices);
    std::map<std::pair<double,double>, Strip> cache;
    auto strip = [&](double width, double height) {
        auto result = cache.emplace(std::make_pair(width, height), Strip{});
        if (result.second) result.first->second = best_strip(width, height, angles, cos_table, sin_table);
        return result.first->second;
    };
    int best = -1;
    for (double west : horizontal) {
        double east = side-p-west;
        for (double south : vertical) {
            double north = side-q-south;
            std::array<Strip,4> strips{strip(west, side-south), strip(north, side-west),
                                       strip(east, side-north), strip(south, side-east)};
            int capacity = p*q;
            for (const auto& part : strips) capacity += part.count;
            if (capacity <= best) continue;
            best = capacity;
            result[0] = west;
            result[1] = south;
            for (int i = 0; i < 4; ++i) {
                result[2+4*i] = strips[i].length;
                result[3+4*i] = strips[i].angle;
                result[4+4*i] = strips[i].rows;
                result[5+4*i] = strips[i].offset;
            }
        }
    }
    return best;
}
