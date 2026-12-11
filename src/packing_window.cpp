#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <queue>
#include <vector>

namespace {
struct Rectangle {
    double left, right, bottom, top;
    int first_row, last_row;
};

class Coverage {
public:
    explicit Coverage(int rows) : rows_(rows), peak_(4 * rows), offset_(4 * rows) {}

    void add(int lo, int hi, int delta) { add(1, 0, rows_ - 1, lo, hi, delta); }
    int maximum() const { return peak_[1]; }
    int best_row() const {
        int v = 1, lo = 0, hi = rows_ - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const int child = 2 * v;
            if (peak_[child] >= peak_[child + 1]) {
                v = child;
                hi = mid;
            } else {
                v = child + 1;
                lo = mid + 1;
            }
        }
        return lo;
    }

private:
    void add(int v, int lo, int hi, int first, int last, int delta) {
        if (first <= lo && hi <= last) {
            peak_[v] += delta;
            offset_[v] += delta;
            return;
        }
        const int mid = (lo + hi) / 2;
        if (first <= mid) add(2 * v, lo, mid, first, last, delta);
        if (last > mid) add(2 * v + 1, mid + 1, hi, first, last, delta);
        peak_[v] = offset_[v] + std::max(peak_[2 * v], peak_[2 * v + 1]);
    }

    int rows_;
    std::vector<int> peak_, offset_;
};

double order_statistic(std::vector<double>& values, int index) {
    auto element = values.begin() + index;
    std::nth_element(values.begin(), element, values.end());
    return *element;
}
}  // namespace

// Each row of boxes contains min x, max x, min y, max y. Return the lower
// left corner of a window containing at least needed complete boxes.
extern "C" bool find_packing_window(const double* boxes, int count, int needed,
                                    double side, double* result) {
    const int missed = count - needed;
    std::array<std::vector<double>, 4> limits;
    for (int k = 0; k < 4; ++k) {
        limits[k].reserve(count);
        for (int i = 0; i < count; ++i) limits[k].push_back(boxes[4 * i + k]);
    }
    const double left = order_statistic(limits[1], needed - 1) - side;
    const double right = order_statistic(limits[0], missed);
    if (left > right) return false;
    const double bottom = order_statistic(limits[3], needed - 1) - side;
    const double top = order_statistic(limits[2], missed);
    if (bottom > top) return false;

    std::vector<Rectangle> windows;
    std::vector<double> rows;
    windows.reserve(count);
    rows.reserve(count);
    for (int i = 0; i < count; ++i) {
        const double* box = boxes + 4 * i;
        const double x0 = std::max(left, box[1] - side), x1 = std::min(right, box[0]);
        const double y0 = std::max(bottom, box[3] - side), y1 = std::min(top, box[2]);
        if (x0 > x1 || y0 > y1) continue;
        windows.push_back({x0, x1, y0, y1, 0, 0});
        rows.push_back(y0);
    }
    if (static_cast<int>(windows.size()) < needed) return false;
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    for (auto& window : windows) {
        window.first_row = std::lower_bound(rows.begin(), rows.end(), window.bottom) - rows.begin();
        window.last_row = std::upper_bound(rows.begin(), rows.end(), window.top) - rows.begin() - 1;
    }
    std::sort(windows.begin(), windows.end(), [](const Rectangle& a, const Rectangle& b) {
        return a.left < b.left;
    });
    using End = std::pair<double, std::size_t>;
    std::priority_queue<End, std::vector<End>, std::greater<End>> ends;
    Coverage coverage(static_cast<int>(rows.size()));
    for (std::size_t i = 0; i < windows.size(); ++i) {
        const Rectangle& window = windows[i];
        while (!ends.empty() && ends.top().first < window.left) {
            const auto& ending = windows[ends.top().second];
            coverage.add(ending.first_row, ending.last_row, -1);
            ends.pop();
        }
        coverage.add(window.first_row, window.last_row, 1);
        ends.emplace(window.right, i);
        if (coverage.maximum() >= needed) {
            result[0] = window.left;
            result[1] = rows[coverage.best_row()];
            return true;
        }
    }
    return false;
}
