from __future__ import annotations

import numpy as np


def diff_in_means(y: np.ndarray, d: np.ndarray) -> float:
    y, d = np.asarray(y, float), np.asarray(d).astype(bool)
    return y[d].mean() - y[~d].mean()


def analytic_se_diff(y: np.ndarray, d: np.ndarray) -> float:
    """Welch (unequal-variance) standard error of a difference in means."""
    y, d = np.asarray(y, float), np.asarray(d).astype(bool)
    return np.sqrt(y[d].var(ddof=1) / d.sum() + y[~d].var(ddof=1) / (~d).sum())


def bootstrap_diff_means(y: np.ndarray, d: np.ndarray, n_boot: int = 2000,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """Nonparametric bootstrap of the difference in means.

    Each replicate resamples whole rows (outcome and group label together)
    with replacement, then recomputes the statistic. Written by hand: no
    bootstrap library."""
    rng = np.random.default_rng(0) if rng is None else rng
    y, d = np.asarray(y, float), np.asarray(d).astype(bool)
    n = len(y)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)          # n draws WITH replacement
        yb, db = y[idx], d[idx]
        out[b] = yb[db].mean() - yb[~db].mean()
    return out


def percentile_ci(boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))
