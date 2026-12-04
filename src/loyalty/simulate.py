"""Data generating process (DGP) for the loyalty-program project.

One DGP supports every phase:

* Panel of customers over ``n_months`` months; stores launch the program on
  staggered dates (region sets the base launch month)           -> Phase 5
* ``welcome_offer`` is randomized and raises enrollment only    -> Phases 3, 6
* Enrollment is self-selected on income, latent ``deal_seeking``,
  and region                                                    -> Phase 4
* ``pre_spend`` (3 months before launch) is a variance-reduction covariate
  and the running variable for a "preferred tier" invitation
  at ``tier_cutoff``                                            -> Phases 3, 6
* Both potential outcomes are stored, so ATE, ATT, ATU, ITT and LATE are
  computed from the data (``true_effects``).

Timeline for each customer
--------------------------
months ``launch-3 .. launch-1``  pre-window  (``pre_spend``)
months ``launch .. launch+2``    post-window (``spend90`` = 90-day outcome)
Customers decide whether to enroll at their store's launch month.

Reproducibility: everything is drawn from one ``numpy.random.Generator``
seeded by ``seed``; the draw order is fixed, so the same seed gives
identical data.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# True parameters (documented in docs/assumptions_log.md)
# --------------------------------------------------------------------------
TRUE_PARAMS = {
    "seed": 42,
    "n_customers": 30_000,
    "n_stores": 40,
    "n_regions": 4,
    "n_months": 24,
    "window_months": 3,                       # 3 months = the "90 days"
    "region_launch_month": [6, 9, 12, 15],    # base launch month by region
    "store_jitter_max": 2,                    # store launch = base + U{0..2}
    "p_deal_seeking": 0.30,                   # latent trait
    "income_k": {"median": 60.0, "sigma": 0.4},   # $1,000s, lognormal
    "p_offer": 0.5,                           # randomized welcome_offer
    "enroll_logit": {
        "intercept": -3.0,
        "income_per_10k": 0.15,
        "deal_seeking": 1.2,
        "welcome_offer": 1.0,
        "tier_invite": 2.5,
        "region": [0.0, 0.2, -0.2, 0.4],
    },
    "tier_cutoff": 255.0,                     # on 3-month pre_spend (~75th pct)
    "spend": {                                # monthly dollars
        "base_ex_visits": 44.0,
        "income_per_k": 0.8,
        "deal_seeking": 15.0,
        "region": [0.0, 5.0, -5.0, 10.0],
        "customer_sd": 15.0,                  # persistent customer effect
        "noise_sd": 25.0,                     # month-level noise
        "trend_per_month": 0.5,
    },
    # Total effect of enrollment on monthly spend (before clipping at zero):
    #   8.5 for non-deal-seekers, 13.5 for deal-seekers.
    "effect_monthly": {"base": 8.5, "deal_seeking_extra": 5.0},
    # store_visits is a mediator: enrollment adds `enrolled_lift` visits per
    # month, each worth `value_per_visit` dollars. That part of the total
    # effect is mediated; the rest is direct.
    "visits": {"base": 2.0, "enrolled_lift": 1.0, "noise_sd": 0.8,
               "value_per_visit": 3.0},
    "survey": {"intercept": -1.0, "enrolled": 1.0,
               "spend90_per_dollar": 0.005, "spend90_center": 170.0},
}

# Columns an analyst could observe in a real retailer's data.
OBSERVED_COLUMNS = ["customer_id", "store_id", "store_region", "launch_month",
                    "income_k", "welcome_offer", "pre_spend", "tier_invite",
                    "enrolled", "spend90", "store_visits", "survey_responded"]
# Latent / counterfactual columns kept only so we can check estimators.
LATENT_COLUMNS = ["deal_seeking", "customer_baseline", "p_enroll",
                  "enrolled_if_no_offer", "enrolled_if_offer",
                  "y0_spend90", "y1_spend90"]


def get_params_from(base: dict, overrides: dict) -> dict:
    """Deep copy of ``base`` with overrides (dotted keys reach nested dicts)."""
    p = copy.deepcopy(base)
    for key, val in overrides.items():
        parts = key.split(".")
        node = p
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"unknown parameter: {key}")
        node[parts[-1]] = val
    return p


def get_params(**overrides) -> dict:
    """``TRUE_PARAMS`` with overrides, e.g.
    ``get_params(n_customers=5000, **{"enroll_logit.welcome_offer": 1.3})``."""
    return get_params_from(TRUE_PARAMS, overrides)


@dataclass
class World:
    customers: pd.DataFrame            # one row per customer
    panel: pd.DataFrame | None         # one row per customer-month (or None)
    params: dict
    seed: int


def _inv_logit(z):
    return 1.0 / (1.0 + np.exp(-z))


def _draw(params: dict, rng: np.random.Generator, full_panel: bool):
    p = params
    n, S, R, T, w = (p["n_customers"], p["n_stores"], p["n_regions"],
                     p["n_months"], p["window_months"])
    sp, vp, ep, el = p["spend"], p["visits"], p["effect_monthly"], p["enroll_logit"]
    if S % R:
        raise ValueError("n_stores must be divisible by n_regions")

    # ---- stores: region and staggered launch month -----------------------
    store_region = np.repeat(np.arange(R), S // R)
    store_launch = (np.asarray(p["region_launch_month"])[store_region]
                    + rng.integers(0, p["store_jitter_max"] + 1, size=S))
    if store_launch.max() + w - 1 > T - 1:
        raise ValueError("n_months too short for the post-window")

    # ---- customers: pre-treatment traits ---------------------------------
    store_id = rng.permutation(np.arange(n) % S)          # balanced stores
    region = store_region[store_id]
    launch = store_launch[store_id]
    income = p["income_k"]["median"] * np.exp(p["income_k"]["sigma"] * rng.standard_normal(n))
    deal = (rng.random(n) < p["p_deal_seeking"]).astype(int)
    offer = (rng.random(n) < p["p_offer"]).astype(int)    # randomized
    baseline = sp["customer_sd"] * rng.standard_normal(n)  # latent
    u_enroll = rng.random(n)                               # one uniform per customer

    # ---- time grid: all months (panel) or just pre/post windows ----------
    if full_panel:
        t = np.broadcast_to(np.arange(T), (n, T))
    else:
        t = launch[:, None] + np.arange(-w, w)
    eps = sp["noise_sd"] * rng.standard_normal(t.shape)
    veps = vp["noise_sd"] * rng.standard_normal(t.shape)

    # ---- potential outcomes by month -------------------------------------
    visits0 = vp["base"] + veps                            # visits if not enrolled
    s0_raw = (sp["base_ex_visits"]
              + sp["income_per_k"] * (income - p["income_k"]["median"])[:, None]
              + sp["deal_seeking"] * deal[:, None]
              + np.asarray(sp["region"])[region][:, None]
              + baseline[:, None]
              + sp["trend_per_month"] * t
              + vp["value_per_visit"] * visits0
              + eps)
    tau_month = ep["base"] + ep["deal_seeking_extra"] * deal   # total monthly effect
    s1_raw = s0_raw + tau_month[:, None]
    spend0 = np.maximum(s0_raw, 0.0)                       # spend can't be negative
    spend1 = np.maximum(s1_raw, 0.0)

    pre_mask = (t >= (launch - w)[:, None]) & (t < launch[:, None])
    post_mask = (t >= launch[:, None]) & (t < (launch + w)[:, None])

    # ---- pre_spend, tier invitation, enrollment --------------------------
    pre_spend = (spend0 * pre_mask).sum(axis=1)            # untreated before launch
    tier_invite = (pre_spend >= p["tier_cutoff"]).astype(int)

    def p_enroll(offer_val, invite_val):
        z = (el["intercept"]
             + el["income_per_10k"] * income / 10.0
             + el["deal_seeking"] * deal
             + el["welcome_offer"] * offer_val
             + np.asarray(el["region"])[region]
             + el["tier_invite"] * invite_val)
        return _inv_logit(z)

    d0 = u_enroll < p_enroll(0, tier_invite)               # enroll if no offer
    d1 = u_enroll < p_enroll(1, tier_invite)               # enroll if offered
    enrolled = np.where(offer == 1, d1, d0).astype(int)
    p_obs = p_enroll(offer, tier_invite)

    # ---- observed outcomes -----------------------------------------------
    treated = (enrolled[:, None] == 1) & (t >= launch[:, None])
    spend_obs = np.where(treated, spend1, spend0)
    visits_obs = visits0 + vp["enrolled_lift"] * treated

    spend90 = (spend_obs * post_mask).sum(axis=1)
    y0 = (spend0 * post_mask).sum(axis=1)
    y1 = (spend1 * post_mask).sum(axis=1)
    store_visits = (visits_obs * post_mask).sum(axis=1)

    # ---- survey: collider of enrollment and spending ---------------------
    sv = p["survey"]
    p_resp = _inv_logit(sv["intercept"] + sv["enrolled"] * enrolled
                        + sv["spend90_per_dollar"] * (spend90 - sv["spend90_center"]))
    survey = (rng.random(n) < p_resp).astype(int)

    customers = pd.DataFrame({
        "customer_id": np.arange(n),
        "store_id": store_id,
        "store_region": region,
        "launch_month": launch,
        "income_k": income,
        "welcome_offer": offer,
        "pre_spend": pre_spend,
        "tier_invite": tier_invite,
        "enrolled": enrolled,
        "spend90": spend90,
        "store_visits": store_visits,
        "survey_responded": survey,
        "deal_seeking": deal,
        "customer_baseline": baseline,
        "p_enroll": p_obs,
        "enrolled_if_no_offer": d0.astype(int),
        "enrolled_if_offer": d1.astype(int),
        "y0_spend90": y0,
        "y1_spend90": y1,
    })

    panel = None
    if full_panel:
        month = np.broadcast_to(np.arange(T), (n, T))
        panel = pd.DataFrame({
            "customer_id": np.repeat(np.arange(n), T),
            "store_id": np.repeat(store_id, T),
            "store_region": np.repeat(region, T),
            "launch_month": np.repeat(launch, T),
            "month": month.ravel().astype(np.int16),
            "rel_month": (month - launch[:, None]).ravel().astype(np.int16),
            "enrolled": np.repeat(enrolled, T),
            "treated": treated.ravel().astype(int),
            "spend": spend_obs.ravel(),
            "visits": visits_obs.ravel(),
            "spend_if_untreated": spend0.ravel(),
        })
    return customers, panel


def simulate_world(params: dict | None = None, seed: int | None = None,
                   **overrides) -> World:
    """Full simulation: customer table plus customer-by-month panel."""
    params = get_params(**overrides) if params is None else get_params_from(params, overrides)
    seed = params["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    customers, panel = _draw(params, rng, full_panel=True)
    return World(customers, panel, params, seed)


def simulate_customers(params: dict | None = None, seed: int | None = None,
                       **overrides) -> pd.DataFrame:
    """Fast cross-section only (simulates just each customer's pre/post
    windows). Statistically identical to ``simulate_world(...).customers`` but
    not bit-identical, because noise is drawn on a different time grid. Used in
    power simulations where we rerun the DGP hundreds of times."""
    params = get_params(**overrides) if params is None else get_params_from(params, overrides)
    seed = params["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    customers, _ = _draw(params, rng, full_panel=False)
    return customers


def true_effects(df: pd.DataFrame) -> dict:
    """True effects computed from the stored potential outcomes."""
    tau = df["y1_spend90"] - df["y0_spend90"]
    enr = df["enrolled"] == 1
    d1 = df["enrolled_if_offer"].astype(int)
    d0 = df["enrolled_if_no_offer"].astype(int)
    complier = (d1 == 1) & (d0 == 0)
    deal = df["deal_seeking"] == 1
    return {
        "ate": tau.mean(),
        "att": tau[enr].mean(),
        "atu": tau[~enr].mean(),
        "ate_deal_seekers": tau[deal].mean(),
        "ate_non_deal_seekers": tau[~deal].mean(),
        "share_enrolled": enr.mean(),
        "first_stage": (d1 - d0).mean(),            # effect of offer on P(enroll)
        "itt_offer": ((d1 - d0) * tau).mean(),      # effect of offer on spend90
        "late": tau[complier].mean(),               # effect among compliers
        "share_compliers": complier.mean(),
        "share_always_takers": (d0 == 1).mean(),
        "share_never_takers": (d1 == 0).mean(),
    }
