# Assumptions log: Phase 2 entries (append to docs/assumptions_log.md)

## Causal question change
- Outcome window changed from "12 months" to **90 days** (`spend90`) so the causal question matches the outcome variable. Update `docs/causal_question.md`.

## DGP parameters (src/loyalty/simulate.py, `TRUE_PARAMS`, seed 42)
| Item | Value |
|---|---|
| Customers / stores / regions / months | 30,000 / 40 / 4 / 24 |
| Window | pre = 3 months before launch; post (`spend90`) = 3 months from launch |
| Store launch month | region base (6, 9, 12, 15) + U{0,1,2} per store; range 6-17; no never-treated stores |
| deal_seeking (latent) | Bernoulli(0.30) |
| income ($1,000s) | lognormal, median 60, sigma 0.4 |
| welcome_offer | randomized 50/50; +1.0 on enrollment log-odds; no direct effect on spend |
| Enrollment log-odds | -3.0 + 0.15 x income/10 + 1.2 x deal_seeking + 1.0 x offer + region [0, .2, -.2, .4] + 2.5 x tier_invite |
| tier_invite | 3-month `pre_spend` >= $255 (about the top 25%); fuzzy |
| Monthly spend (untreated) | 44 + 0.8 x (income - 60) + 15 x deal_seeking + region [0, 5, -5, 10] + customer effect (SD 15) + 0.5 x month + 3 x visits + noise (SD 25); clipped at 0 |
| Monthly effect of enrollment | 8.5 + 5 x deal_seeking (total, constant after launch) |
| Mediator | store_visits: 2 per month, +1 when enrolled, $3 per visit (part of the total effect is mediated) |
| Survey (collider) | log-odds = -1.0 + 1.0 x enrolled + 0.005 x (spend90 - 170) |

## True effects (computed from potential outcomes, seed 42)
| Estimand | Value |
|---|---|
| ATE | $29.35 |
| ATT | $31.79 |
| ATU | $27.72 |
| ATE, deal-seekers / non-deal-seekers | $40.18 / $24.77 |
| First stage (offer -> enrollment) | 0.155 |
| ITT (offer -> spend90) | $4.68 |
| LATE (compliers) | $30.12 |
| Share enrolled / compliers / always-takers / never-takers | 0.40 / 0.155 / 0.32 / 0.52 |
| Naive enrolled vs. not (for reference) | $106.6 |

Values depend on the realized seed because they are averages over the 30,000 simulated customers; they differ slightly from the parameter-based values (e.g. ATE 30.0) because spend is clipped at zero.

## Assumptions and limitations
1. **Unconfoundedness fails by design for observational methods:** `deal_seeking` is unobserved and drives enrollment and spend.
2. **Exclusion restriction:** `welcome_offer` affects spend only through enrollment (no arrow to `spend90`). Verified in tests for never-takers.
3. **Monotonicity:** the offer only ever raises enrollment (no defiers).
4. **SUTVA:** no spillovers between customers or stores.
5. **Constant effect after launch:** no ramp-up or decay. Candidate Phase 7 sensitivity check.
6. **No never-treated stores:** every store launches by month 17; Phase 5 must use not-yet-treated controls.
7. **Pre-launch run-up:** enrollment depends on noisy `pre_spend`, so enrolled customers show higher spend in the 3 months before launch. Parallel trends does not hold without adjustment.
8. **Clipping:** spend is bounded at zero, so true effects are computed from the data, not from parameters.
9. **Fast cross-section:** `simulate_customers` is statistically identical to `simulate_world(...).customers` but not bit-identical (different noise grid). Use `simulate_world` for the canonical dataset.
10. **Calibration history:** first-draft parameters (enrollment intercept -1.5, cutoff $230) gave about 68% enrollment and a cutoff near the 65th percentile; recalibrated to -3.0 and $255.
