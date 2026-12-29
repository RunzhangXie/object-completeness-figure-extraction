"""Deterministic pixel-level geometry helpers for object masks.

Uses only numpy + scipy.ndimage (no scikit-image dependency).  All masks are
boolean ``(H, W)`` arrays.  Connectivity convention: 8-connectivity for
foreground/skeleton graph and gap residual components; 4-connectivity for
background when counting enclosed holes (the standard digital-topology
convention that makes Euler holes agree with visual loops).

Skeletonisation is Zhang-Suen thinning, deterministic and pure numpy.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy import ndimage

STRUCT8 = np.ones((3, 3), dtype=bool)
STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_OFFSETS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------------------
# hashing / bounding boxes
# ---------------------------------------------------------------------------
def mask_sha256(mask: np.ndarray) -> str:
    """Stable hash of a boolean mask including its shape."""
    m = np.asarray(mask, dtype=bool)
    h = hashlib.sha256()
    h.update(f"{m.shape[0]}x{m.shape[1]}:".encode("ascii"))
    h.update(np.packbits(m.reshape(-1), bitorder="little").tobytes())
    return h.hexdigest()


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None
    return (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()))


def bbox_from_pixels(pixels) -> tuple[int, int, int, int] | None:
    pts = list(pixels)
    if not pts:
        return None
    ys = [int(p[0]) for p in pts]
    xs = [int(p[1]) for p in pts]
    return (min(ys), min(xs), max(ys), max(xs))


# ---------------------------------------------------------------------------
# connected components / holes
# ---------------------------------------------------------------------------
def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected foreground components."""
    m = np.asarray(mask, dtype=bool)
    return ndimage.label(m, structure=STRUCT8)


def count_components(mask: np.ndarray) -> int:
    _, n = label_components(mask)
    return int(n)


def count_holes(mask: np.ndarray) -> int:
    """Number of enclosed background regions (visual closed loops)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0
    bg = ~m
    lbl, n = ndimage.label(bg, structure=STRUCT4)
    if n == 0:
        return 0
    border = set(int(v) for v in np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
    border.discard(0)
    return int(sum(1 for i in range(1, n + 1) if i not in border))


# ---------------------------------------------------------------------------
# Zhang-Suen skeletonisation
# ---------------------------------------------------------------------------
def _neighbour_stack(img: np.ndarray):
    padded = np.pad(img, 1, mode="constant", constant_values=0)
    return (
        padded[0:-2, 1:-1],  # N  (P2)
        padded[0:-2, 2:],    # NE (P3)
        padded[1:-1, 2:],    # E  (P4)
        padded[2:, 2:],      # SE (P5)
        padded[2:, 1:-1],    # S  (P6)
        padded[2:, 0:-2],    # SW (P7)
        padded[1:-1, 0:-2],  # W  (P8)
        padded[0:-2, 0:-2],  # NW (P9)
    )


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning; returns a boolean skeleton of the same shape."""
    img = np.asarray(mask, dtype=bool).astype(np.uint8).copy()
    if not img.any():
        return img.astype(bool)
    while True:
        changed = False
        for step in (0, 1):
            p = _neighbour_stack(img)
            b = sum(pi.astype(np.int16) for pi in p)
            transitions = np.zeros(img.shape, dtype=np.int16)
            for i in range(8):
                nxt = p[(i + 1) % 8]
                transitions += ((p[i] == 0) & (nxt == 1)).astype(np.int16)
            p2, p3, p4, p5, p6, p7, p8, p9 = p
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (img == 1) & (b >= 2) & (b <= 6) & (transitions == 1) & cond
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def neighbour_count(sk: np.ndarray) -> np.ndarray:
    sk = np.asarray(sk, dtype=bool)
    kernel = np.ones((3, 3), dtype=np.int16)
    kernel[1, 1] = 0
    return ndimage.convolve(sk.astype(np.int16), kernel, mode="constant", cval=0)


def skeleton_degree(sk: np.ndarray) -> np.ndarray:
    """Topological degree of each skeleton pixel in the pruned pixel graph.

    A raw 8-neighbour count over-counts convex corners of a 1-px curve: for an
    L-shaped corner, the two arm pixels adjacent to the corner are diagonally
    adjacent to each other and would form a spurious 3-clique / branch.  We
    drop a diagonal edge when either of its two orthogonal intermediate pixels
    is also skeleton (the diagonal connection is then redundant).  The
    resulting graph has degree 2 at corners, 1 at free endpoints and 3/4 at
    genuine T/X junctions.
    """
    sk = np.asarray(sk, dtype=bool)
    p = np.pad(sk, 1, mode="constant", constant_values=False)
    n = p[0:-2, 1:-1]
    s = p[2:, 1:-1]
    w = p[1:-1, 0:-2]
    e = p[1:-1, 2:]
    nw = p[0:-2, 0:-2]
    ne = p[0:-2, 2:]
    sw = p[2:, 0:-2]
    se = p[2:, 2:]
    deg = (
        n.astype(np.int16)
        + s.astype(np.int16)
        + w.astype(np.int16)
        + e.astype(np.int16)
    )
    # diagonal edges count only when neither orthogonal intermediate is skeleton
    deg += (ne & ~n & ~e).astype(np.int16)
    deg += (se & ~s & ~e).astype(np.int16)
    deg += (sw & ~s & ~w).astype(np.int16)
    deg += (nw & ~n & ~w).astype(np.int16)
    return deg * sk.astype(np.int16)


def _neighbour_coords(sk: np.ndarray, y: int, x: int) -> list[tuple[int, int]]:
    """Pruned-graph neighbours of skeleton pixel (y, x)."""
    h, w = sk.shape
    out = []
    for dy, dx in _OFFSETS8:
        yy, xx = y + dy, x + dx
        if not (0 <= yy < h and 0 <= xx < w and sk[yy, xx]):
            continue
        if dy != 0 and dx != 0:
            # redundant diagonal when either orthogonal intermediate is skeleton
            if sk[y, xx] or sk[yy, x]:
                continue
        out.append((yy, xx))
    return out


def turn_stats(sk: np.ndarray, *, bend_deg: float = 60.0, sharp_deg: float = 120.0) -> dict:
    """Skeleton turning-angle statistics.

    For each skeleton pixel with exactly 2 skeleton neighbours, the angle
    between the two outgoing vectors is measured; ``turn = |180 - angle|`` so a
    straight continuation is 0 degrees and a right-angle corner is 90 degrees.
    Statistics are invariant to reflection / transpose (used by U10 ties).
    """
    sk = np.asarray(sk, dtype=bool)
    deg = skeleton_degree(sk)
    idx = np.argwhere(sk & (deg == 2))
    turns: list[float] = []
    for y, x in idx:
        nb = _neighbour_coords(sk, int(y), int(x))
        if len(nb) != 2:
            continue
        v1 = np.array([nb[0][0] - y, nb[0][1] - x], dtype=float)
        v2 = np.array([nb[1][0] - y, nb[1][1] - x], dtype=float)
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom == 0.0:
            continue
        cosv = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle = math.degrees(math.acos(cosv))
        turns.append(abs(180.0 - angle))
    if not turns:
        return {
            "turn_abs_mean_deg": None,
            "turn_abs_p90_deg": None,
            "turn_abs_max_deg": None,
            "bend_count": 0,
            "sharp_turn_count": 0,
        }
    arr = np.asarray(turns, dtype=float)
    return {
        "turn_abs_mean_deg": round(float(arr.mean()), 4),
        "turn_abs_p90_deg": round(float(np.percentile(arr, 90)), 4),
        "turn_abs_max_deg": round(float(arr.max()), 4),
        "bend_count": int((arr > bend_deg).sum()),
        "sharp_turn_count": int((arr > sharp_deg).sum()),
    }


def junction_stats(sk: np.ndarray) -> dict:
    """Count branch/junction clusters and incident branches.

    Branch pixels (>=3 skeleton neighbours) are clustered with 8-connectivity.
    For each cluster, the incident branches are the 8-connected components of
    the ring of skeleton pixels adjacent to the cluster (excluding the cluster
    itself).  A T-junction has 3 incident branches, an X-crossing 4.
    """
    sk = np.asarray(sk, dtype=bool)
    deg = skeleton_degree(sk)
    branch = sk & (deg >= 3)
    lbl, n = ndimage.label(branch, structure=STRUCT8)
    incident: list[int] = []
    for i in range(1, int(n) + 1):
        cl = lbl == i
        ring = ndimage.binary_dilation(cl, structure=STRUCT8) & sk & ~cl
        # Count local arms: connected components of the ring under the pruned
        # skeleton graph.  Plain 8-connectivity would merge arms that are only
        # diagonally adjacent near the junction.  Restricting the BFS to the
        # ring keeps a loop branch from reconnecting globally around a loop.
        ring_bool = ring & sk
        seen = np.zeros_like(sk, dtype=bool)
        arms = 0
        for y, x in np.argwhere(ring_bool):
            if seen[y, x]:
                continue
            arms += 1
            stack = [(int(y), int(x))]
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                for ny, nx in _neighbour_coords(sk, cy, cx):
                    if ring_bool[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        incident.append(int(arms))
    incident_sorted = sorted(incident)
    return {
        "branch_pixel_count": int(branch.sum()),
        "junction_count": int(n),
        "branch_point_count": int(n),
        "crossing_count": int(sum(1 for c in incident_sorted if c >= 4)),
        "incident_branch_counts": incident_sorted,
    }


def pair_endpoints(points, gap_max_px: float) -> dict:
    """Greedy nearest pairing of skeleton endpoints (deterministic).

    An endpoint pair whose Euclidean distance is <= ``gap_max_px`` is treated
    as a "nearby endpoint pair" (a candidate gap).  The fallback gap length is
    the endpoint distance; the support-mask residual, when available, gives
    exact missing-pixel gap lengths instead.
    """
    pts = [(int(p[0]), int(p[1])) for p in points]
    candidates = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dy = pts[i][0] - pts[j][0]
            dx = pts[i][1] - pts[j][1]
            dist = float(math.hypot(dy, dx))
            if dist <= gap_max_px:
                candidates.append((round(dist, 6), i, j))
    candidates.sort(key=lambda t: (t[0], t[1], t[2]))
    used: set[int] = set()
    pairs = []
    for dist, i, j in candidates:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        pairs.append(
            {
                "endpoint_a": [pts[i][0], pts[i][1]],
                "endpoint_b": [pts[j][0], pts[j][1]],
                "length_px": round(dist, 3),
            }
        )
    pairs.sort(key=lambda p: (p["endpoint_a"], p["endpoint_b"]))
    return {
        "nearby_endpoint_pairs": len(pairs),
        "gap_endpoint_count": 2 * len(pairs),
        "unconnected_endpoints": len(pts) - 2 * len(pairs),
        "pairs": pairs,
    }


def gap_stats(
    mask: np.ndarray,
    support: np.ndarray | None,
    pair_info: dict,
    *,
    min_gap_px: int = 1,
) -> dict:
    """Gap count / lengths.

    Preferred: components of ``support & ~mask`` (unexplained target ink).
    Fallback when no support is supplied: nearby endpoint pairs from the
    skeleton (length = endpoint Euclidean distance).
    """
    if support is not None:
        residual = np.asarray(support, dtype=bool) & ~np.asarray(mask, dtype=bool)
        n_res = int(residual.sum())
        lbl, ncomp = ndimage.label(residual, structure=STRUCT8)
        lengths = []
        if ncomp:
            counts = np.bincount(lbl.reshape(-1))[1:]
            lengths = sorted((int(c) for c in counts if int(c) >= min_gap_px), reverse=True)
        return {
            "source": "support",
            "gap_count": len(lengths),
            "gap_lengths": lengths,
            "gap_total_length": int(sum(lengths)),
            "residual_px": n_res,
            "residual_component_count": int(ncomp),
        }
    pairs = pair_info["pairs"]
    lengths = sorted((int(round(p["length_px"])) for p in pairs), reverse=True)
    return {
        "source": "skeleton_endpoint_pairs",
        "gap_count": len(lengths),
        "gap_lengths": lengths,
        "gap_total_length": int(sum(lengths)),
        "residual_px": None,
        "residual_component_count": None,
    }


def width_stats(mask: np.ndarray, sk: np.ndarray | None = None) -> dict:
    """Local line-width statistics from the Euclidean distance transform.

    width at a skeleton pixel = 2 * distance-to-background - 1 (1 for a
    one-pixel line, 3 for a 3-pixel-wide band).
    """
    m = np.asarray(mask, dtype=bool)
    if sk is None:
        sk = skeletonize(m)
    if not m.any() or not sk.any():
        return {
            "width_mean_px": None,
            "width_median_px": None,
            "width_p90_px": None,
            "width_min_px": None,
            "width_max_px": None,
        }
    dt = ndimage.distance_transform_edt(m)
    widths = 2.0 * dt[sk] - 1.0
    return {
        "width_mean_px": round(float(widths.mean()), 4),
        "width_median_px": round(float(np.median(widths)), 4),
        "width_p90_px": round(float(np.percentile(widths, 90)), 4),
        "width_min_px": round(float(widths.min()), 4),
        "width_max_px": round(float(widths.max()), 4),
    }


def skeleton_stats(mask: np.ndarray) -> dict:
    """All skeleton-graph topology / morphology descriptors for one mask."""
    m = np.asarray(mask, dtype=bool)
    sk = skeletonize(m)
    deg = skeleton_degree(sk)
    endpoint_mask = sk & (deg == 1)
    endpoint_points = [[int(y), int(x)] for y, x in np.argwhere(endpoint_mask)]
    endpoint_points.sort()
    _, sk_components = ndimage.label(sk, structure=STRUCT8)
    isolated_pixels = int((sk & (deg == 0)).sum())
    return {
        "skeleton_px": int(sk.sum()),
        "skeleton_components": int(sk_components),
        "endpoints": len(endpoint_points),
        "endpoint_points": endpoint_points,
        "isolated_pixels": isolated_pixels,
        **junction_stats(sk),
        **turn_stats(sk),
        **width_stats(m, sk),
    }
