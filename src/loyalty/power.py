"""Simulation-based power analysis."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats

from .simulate import get_params, simulate_customers


@dataclass
class PowerResult:
    power: float
    se: float          # Monte Carlo standard error of the power estimate
    n_sims: int


def estimate_power(draw: Callable[[np.random.Generator], object],
                   test: Callable[[object], float],
                   n_sims: int = 500, alpha: float = 0.05, seed: int = 0) -> PowerResult:
    """Share of simulated datasets in which ``test`` (returning a p-value) rejects."""
    rng = np.random.default_rng(seed)
    rejections = sum(test(draw(rng)) < alpha for _ in range(n_sims))
    power = rejections / n_sims
    return PowerResult(power, float(np.sqrt(power * (1 - power) / n_sims)), n_sims)


# ---- generic two-group toy problem (Part A) ---------------------------------
def two_group_draw(n_per_group: int, effect: float, sd: float):
    def draw(rng):
        return (rng.normal(0.0, sd, n_per_group), rng.normal(effect, sd, n_per_group))
    return draw


def welch_pvalue(data) -> float:
    a, b = data
    return stats.ttest_ind(b, a, equal_var=False).pvalue


def analytic_power(n_per_group: int, effect: float, sd: float, alpha: float = 0.05) -> float:
    """Normal-approximation power of a two-sided two-sample test."""
    se = sd * np.sqrt(2.0 / n_per_group)
    z = stats.norm.ppf(1 - alpha / 2)
    shift = abs(effect) / se
    return float(stats.norm.cdf(shift - z) + stats.norm.cdf(-shift - z))


def analytic_mde(se: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest true effect detected with the given power: (z_a/2 + z_power) * SE."""
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se)


def find_mde(power_at: Callable[[float], float], lo: float, hi: float,
             target: float = 0.80, tol: float = 0.05) -> float:
    """Bisection on a (noisy but roughly monotone) simulated power function.
    Use the same seed inside ``power_at`` so the function is smooth."""
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power_at(mid) < target else (lo, mid)
    return (lo + hi) / 2


# ---- the loyalty-program experiment (Part D) --------------------------------
def offer_experiment_pvalue(df) -> float:
    """Welch t-test of spend90 between welcome_offer groups (the ITT)."""
    g = df["welcome_offer"].to_numpy().astype(bool)
    y = df["spend90"].to_numpy()
    return stats.ttest_ind(y[g], y[~g], equal_var=False).pvalue


def offer_power_curve(ns, n_sims: int = 300, alpha: float = 0.05, seed: int = 0, **overrides):
    """Power of the welcome_offer A/B test on spend90 at each customer count
    in ``ns``, drawn fresh from the DGP every simulation."""
    out = []
    for n in ns:
        params = get_params(n_customers=int(n), **overrides)
        draw = lambda rng, p=params: simulate_customers(p, seed=int(rng.integers(2**31)))
        res = estimate_power(draw, offer_experiment_pvalue, n_sims, alpha, seed)
        out.append((int(n), res.power, res.se))
    return out
