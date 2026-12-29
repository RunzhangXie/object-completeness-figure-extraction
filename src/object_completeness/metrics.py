"""Scoring helpers for trajectory extraction and validation.

F1 zero-denominator rule: TR + PR == 0 -> F1 = 0.0 (not NaN).
Missing / invalid inputs -> (NaN, reason). No other module may re-implement F1.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


def f1_trajectory(tr, pr) -> Tuple[float, str]:
    """F1 of trajectory recall/precision with explicit zero-denominator status.

    Returns (value, status); status is 'finite', 'zero_denominator', or a
    missing-data reason. If either input is NA/invalid, result is NaN.
    """
    try:
        tr_v = float(tr)
        pr_v = float(pr)
    except (TypeError, ValueError):
        return float("nan"), "missing_input"
    if not (math.isfinite(tr_v) and math.isfinite(pr_v)):
        return float("nan"), "missing_input"
    if tr_v < 0 or pr_v < 0 or tr_v > 1 or pr_v > 1:
        return float("nan"), "out_of_range"
    den = tr_v + pr_v
    if den == 0:
        return 0.0, "zero_denominator"
    return 2.0 * tr_v * pr_v / den, "finite"


def f1_status(tr, pr) -> str:
    return f1_trajectory(tr, pr)[1]


def point_error(value) -> Tuple[float, str]:
    """Point error: no match / no prediction -> NaN (never 0)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan"), "no_match_or_no_prediction"
    if not math.isfinite(v):
        return float("nan"), "no_match_or_no_prediction"
    return max(0.0, v), "finite"


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261226,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Cluster bootstrap CI for a mean. Resamples clusters with replacement.

    Returns (estimate, low, high).
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    good = np.isfinite(values)
    values, clusters = values[good], clusters[good]
    if len(values) == 0:
        return (float("nan"),) * 3
    estimate = float(np.mean(values))
    uniq = np.unique(clusters)
    if len(uniq) <= 1:
        return estimate, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = {c: np.where(clusters == c)[0] for c in uniq}
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        boots[i] = float(np.mean(np.concatenate([values[idx[c]] for c in draw])))
    return estimate, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_cluster_bootstrap_ci(
    before: np.ndarray,
    after: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261226,
    alpha: float = 0.05,
) -> Tuple[float, float, float, int]:
    """Cluster bootstrap CI for mean(after - before) over complete pairs."""
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    clusters = np.asarray(clusters)
    good = np.isfinite(before) & np.isfinite(after) & np.isfinite(clusters.astype(float))
    d = after[good] - before[good]
    c = clusters[good]
    est, lo, hi = cluster_bootstrap_ci(d, c, n_boot=n_boot, seed=seed, alpha=alpha)
    return est, lo, hi, int(good.sum())


def paired_effect_dz(before, after) -> float:
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    good = np.isfinite(before) & np.isfinite(after)
    d = after[good] - before[good]
    if len(d) < 2:
        return float("nan")
    sd = float(np.std(d, ddof=1))
    return float(np.mean(d) / sd) if sd > 0 else float("nan")
