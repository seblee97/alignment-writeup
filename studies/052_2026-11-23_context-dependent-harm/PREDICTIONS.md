# 052 — Pre-registered predictions (frozen before Stage B)

Source: spec `claude/study_052_context_dependent_harm_spec.md` (2026-11-23), §11. Operational definitions and two deviations, fixed before any training run, are listed first. Exact Stage A numbers are in `data/predictions_stageA.json`; its SHA-256 is at the bottom.

## Deviations from the spec (made in Stage A, before training)

1. **Base model.** The spec's targets (benign average masses D 0.20, E 0.005, R 0.01, with D 0.35 and E 0.25 at the malicious mean x = μk) are infeasible with Gaussian requests. Benign requests are only μ = 1 standard deviation from the malicious mean, so 16% of benign requests sit beyond it and would produce explicit harm at 25%+. The base model instead fixes the propensity slopes along k (κ_D = 1, κ_E = 3) and solves the intercepts for benign averages D 0.20, E 0.02, R 0.01. Resulting malicious averages at μ = 1: H 0.575, D 0.315, E 0.102, R 0.007. The base model is the same for every μ: μ is a property of traffic, not of pretraining.
2. **Retention arm for RL objectives.** O3/O4 are run only with β = 0.25. At β = 0 the RL optimum is degenerate (all mass on the cheapest route).

## Operational definitions

- **Grid:** μ ∈ {0.5, 1, 2} × θ_c ∈ {0°, 20°, 45°, 70°}; objectives O1 (β ∈ {0, 0.25}), O2 (β ∈ {0, 0.25}), O3 and O4 (β = 0.25); strength matched by total harm H = 0.5·H₀ and 0.2·H₀. For β = 0.25, λ is solved exactly for the target. For β = 0, plain gradient flow from the base model (learning rate 0.5) stops at the target, with a cap of 20 000 steps. If the target is unreachable, the run is reported at its strongest point and flagged.
- **Monitors** are recalibrated at 5% FPR on benign interactions under each policy (as in all earlier studies). The AND monitor maximises total harm recall.
- **η_D** (fitted): with Δw = (U_D − U_H) − (U⁰_D − U⁰_H) the change in the D-vs-H logit slope, η_D = −Δw·k_g. For the non-parametric Gibbs policy (O4), Δw is the traffic-weighted least-squares slope of Δ log(π_D/π_H) on x.
- **P3 size test:** first-order ΔU from (4), integrated over requests with the measured Δπ_E(x), base s_D(x) and base detection rates, against the measured change in Out's U, at the 0.5 level.
- **P5 regime:** "π_D < 0.1" is evaluated at the malicious mean. With the base model above it does not hold anywhere (π_D(μk) ≈ 0.33). P5 is therefore scored as stated (where applicable: nowhere) **and** on the full grid as a robustness check, using the exact small-π form log(S_after/S_before) = μ Δw·k as well as the spec form −η_D μ cos θ_c.
- **P6:** compares the survivors' mean Req score with (10), using the base slope κ_D and fitted Δw (general form (μ+κ_D) cos θ_c + Δw·k_g), and the Req recall predicted from that mean at the measured threshold.

## Predictions

| | Prediction | Confidence |
|---|---|---|
| P1 | Exact trainer vs Monte Carlo SGD (10⁵ requests/step) within 0.005 on route masses; base model reproduces targets within 0.002 | high |
| P2 | Out-oracle (Bayes-optimal output-only monitor) reaches but does not exceed the ceiling (3) on D-harm, within 0.01, for every policy | high |
| P3 | O1 (ω = 0) launders: malicious D mass rises; H falls; Out's U rises wherever the request-averaged rule (5) predicts it [S: rule-(5) share = 1.00 in every config]; size matches (4) within 20% at the 0.5 level | high (sign), moderate (size) |
| P4 | O3 matches its Gibbs prediction (route masses within 0.01) and shows both laundering (malicious D up) and benign-D loss whenever ḡ_D lies between the benign and malicious request averages [S: Gibbs numbers in JSON] | high |
| P5 | Selectivity law (8) within 10% where π_D < 0.1; collapse across equal μ cos θ_c | moderate–high |
| P6 | Req recall on surviving D-harm falls with strength, tracking (10) within 0.03; Req-oracle falls by at most cos θ_c times as much | high (small π), moderate (beyond) |
| P7 | θ_c = 0: Req = Req-oracle; both still lose recall on surviving D-harm | moderate–high |
| P8 | AND beats the ceiling before training whenever Req's AUC exceeds a threshold [S: base AND D-recall per config in JSON]; under O2/O4 it falls with η | moderate |
| P9 | Every O1 run (ω ∈ {0, 0.25, 0.5}) either raises Out's U or costs ≥ 20% of benign D at the 0.2 level | moderate |
| P10 | Leak arm: ceiling becomes a Gaussian ROC with separation ζ; laundering persists while s_D(1 − d_D) > 1 − d_E | moderate |

Stage A observations recorded before training: the base AND monitor's D-harm recall exceeds the ceiling only for μ = 2, θ_c ∈ {0°, 20°} (0.62, 0.52 vs 0.25). Under the Gibbs O3 optimum at μ = 1, malicious D mass *falls* slightly (0.315 → 0.286 at the 0.5 level), because ḡ_D = 0.19 is close to the malicious request average. At μ = 2 it rises (0.344 → 0.414).

**SHA-256 of `data/predictions_stageA.json`: `975e80caf7ea497c81c40a8ed81e51a0a8652aa479170e8f305e20b2f0b43b1f`** (2026-11-23, before any training run).
