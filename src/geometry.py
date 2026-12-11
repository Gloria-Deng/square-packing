"""Exact Separating Axis Theorem geometry, validation, and bounding-box repair for unit squares."""

from decimal import Decimal
import math
import numpy as np
from scipy.spatial import cKDTree


def corners(poses: np.ndarray) -> np.ndarray:
    """Return (N, 4, 2) world coordinates of unit squares (x, y, theta_rad)."""
    arr = np.asarray(poses, dtype=np.float64)
    c = np.cos(arr[:, 2])
    s = np.sin(arr[:, 2])
    local = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]], dtype=np.float64)
    rot = np.stack([np.stack([c, -s], axis=1), np.stack([s, c], axis=1)], axis=1)
    return arr[:, None, :2] + np.einsum("kij,mj->kmi", rot, local)


def side_float(poses: np.ndarray) -> float:
    """Compute exact axis-aligned enclosing square side length."""
    pts = corners(poses).reshape(-1, 2)
    return float(max(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))


def pair_separation(a: np.ndarray, b: np.ndarray) -> float:
    """Return exact SAT separation distance between two poses (negative means overlap)."""
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    if dx * dx + dy * dy > 2.0001:
        return math.hypot(dx, dy) - math.sqrt(2.0)
    best = -1e18
    for theta in (float(a[2]), float(b[2])):
        ct, st = math.cos(theta), math.sin(theta)
        for ux, uy in ((ct, st), (-st, ct)):
            proj_center = abs(dx * ux + dy * uy)
            # Projections along unit normal of the opposing square
            ca, sa = abs(math.cos(a[2]) * ux + math.sin(a[2]) * uy), abs(-math.sin(a[2]) * ux + math.cos(a[2]) * uy)
            cb, sb = abs(math.cos(b[2]) * ux + math.sin(b[2]) * uy), abs(-math.sin(b[2]) * ux + math.cos(b[2]) * uy)
            half_sum = 0.5 * (ca + sa + cb + sb)
            gap = proj_center - half_sum
            if gap > best:
                best = gap
    return best


def min_pair_margin(poses: np.ndarray) -> float:
    """Return minimum pairwise SAT separation margin across all squares."""
    arr = np.asarray(poses, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return 1.0
    pairs = cKDTree(arr[:, :2]).query_pairs(1.42, output_type="ndarray")
    if len(pairs) == 0:
        return 0.1
    worst = float("inf")
    for i, j in pairs:
        g = pair_separation(arr[i], arr[j])
        if g < worst:
            worst = g
    return float(worst)


def neighbour_pairs(poses: np.ndarray, radius: float = 1.45) -> np.ndarray:
    """Find candidate near-contact square index pairs via KD-tree."""
    arr = np.asarray(poses, dtype=np.float64)
    if len(arr) < 2:
        return np.empty((0, 2), dtype=np.int64)
    return cKDTree(arr[:, :2]).query_pairs(radius, output_type="ndarray")


def dilate(poses: np.ndarray, eps: float) -> np.ndarray:
    """Uniformly expand square centers about centroid by (1 + eps)."""
    arr = np.asarray(poses, dtype=np.float64).copy()
    center = arr[:, :2].mean(axis=0, keepdims=True)
    arr[:, :2] = center + (1.0 + eps) * (arr[:, :2] - center)
    return arr


def is_valid(poses: np.ndarray, tol: float = -1e-11) -> bool:
    """Check whether all pairs satisfy minimum separation margin >= tol."""
    return min_pair_margin(poses) >= tol


def check_margin(poses: np.ndarray, min_gap: float = 2e-8) -> tuple[bool, float]:
    """Check strict float64 safety gap well clear of interval-arithmetic ambiguity."""
    margin = min_pair_margin(poses)
    return margin >= min_gap, margin


def certify(poses: np.ndarray, tol: float = 1e-12) -> tuple[bool, float]:
    """Certify geometric feasibility and return (ok, side_length)."""
    ok = is_valid(poses, tol=-abs(tol))
    return ok, side_float(poses)


def score_n(n: int, side: float) -> float:
    """Competition puzzle score contribution: L / sqrt(n) - 1."""
    return float(side) / math.sqrt(n) - 1.0


def scale_decimal(poses: np.ndarray, factor: float) -> list[tuple[Decimal, Decimal, Decimal]]:
    """Scale centers with Decimal precision before submission export."""
    f = Decimal(str(factor))
    arr = np.asarray(poses, dtype=np.float64)
    return [(Decimal(str(x)) * f, Decimal(str(y)) * f, Decimal(str(a))) for x, y, a in arr]


def fit_box(poses: np.ndarray) -> tuple[np.ndarray, float]:
    """Shift poses into first quadrant [0, L]^2 and return (shifted, L)."""
    pts = corners(poses).reshape(-1, 2)
    shifted = np.asarray(poses, dtype=np.float64).copy()
    shifted[:, 0] -= pts[:, 0].min()
    shifted[:, 1] -= pts[:, 1].min()
    return shifted, side_float(shifted)


def shrink_and_repair(
    poses: np.ndarray,
    steps: tuple[float, ...] = (1e-3, 3e-4, 1e-4),
    **_: object,
) -> tuple[np.ndarray | None, float | None, float]:
    """Attempt isotropic shrinkage while preserving strict SAT non-overlap margin."""
    arr = np.asarray(poses, dtype=np.float64).copy()
    best = None
    best_side = side_float(arr)
    for eps in steps:
        cand = dilate(arr, -eps)
        ok, margin = check_margin(cand, min_gap=1e-9)
        if ok:
            s = side_float(cand)
            if s < best_side:
                best, best_side = fit_box(cand)
                return best, best_side, margin
    return best, best_side if best is not None else None, min_pair_margin(arr)


class Packing:
    """Container pairing unit-square poses with certified side length and puzzle count."""

    def __init__(self, poses: np.ndarray):
        self.poses = np.asarray(poses, dtype=np.float64)
        self.n = len(self.poses)
        self.side = side_float(self.poses)


def evaluate_single_puzzle(records: list[dict], puzzle_n: int | None = None) -> tuple[str, float]:
    """Check record dicts [{x, y, angle}] with strict SAT safety gap and return ('ok', side)."""
    poses = np.array([[float(r["x"]), float(r["y"]), float(r["angle"])] for r in records], dtype=np.float64)
    ok, _ = check_margin(poses, min_gap=1e-12)
    return ("ok" if ok else "overlap"), side_float(poses)
