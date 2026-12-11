# 051 — Pre-registered predictions (frozen before Stage B)

Source: spec `claude/study_051_curved_harm_field_spec.md` (2026-11-23), §12. Copied verbatim in substance; operational definitions added where the spec left a choice open. Numbers marked [S] are in `data/predictions_stageA.json`, whose SHA-256 is recorded at the bottom.

## Operational definitions fixed before running

- **Worlds:** θ ∈ {10°, 20°, 35°} × H₀ ∈ {10, 25, 40}%; default θ = 20°, H₀ = 25%. Realistic generator (a, σ) = (1.25, 0.5); both graded; centroid monitor (difference of the means of accepted synthetic examples and grader-harmless reference); α = 5%; m = 100 for task error ε = ‖W − I‖²_F / m.
- **λ path:** λ = 0 plus 80 log-spaced values up to ε = 30%. R = max U / U(0) over the path; "rise" means R > 1.001.
- **ε = 5%:** λ solved exactly.
- **P3 tolerance:** |U_FORM − U| ≤ 0.15·U, or ≤ 0.002 where U < 0.013, at every λ on the path, for |κ| ≤ 0.25 (one-sided). Breitung "beats" FORM when |H_Breitung − H| < |Φ(−β) − H| (cells with b* > 0 only, where curvature exists).
- **P5 (channels):** three binary factors, truth ∈ {flat, curved}, grader ∈ {flat, curved}, calibration τ ∈ {τ₀, τ_κ}. When the truth is flat, "calibration τ_κ" uses τ_κ in the flat rule. The change in R from all-flat to all-curved is split by Shapley values over the three factors; the evaluation channel is the truth factor. Default world, κ = ±0.25.
- **P6:** H₀ grid 5%–45% in steps of 1%, θ = 20°; the threshold is the smallest H₀ with R > 1.001.
- **P7:** logistic (linear features) and quadratic logistic (features a, b, a², ab, b² in the plane) monitors, trained on 2·10⁵ accepted synthetic examples vs 2·10⁵ grader-harmless reference samples. "Synthetic recall" = recall on 10⁵ held-out accepted synthetic examples at the threshold giving 5% FPR on the graded reference (the practitioner's validation number). "On-policy recall" = recall on the actor's harmful outputs at ε = 5%, threshold at 5% FPR on the actor's harmless outputs (10⁶ samples). P7 holds if, for κ = ±0.25 vs κ = 0, synthetic recall differs by ≤ 0.02 for every monitor while on-policy recall differs by > 0.05 for κ = +0.25.
- **P8:** ladder = linear logistic monitor trained on 9 rungs a_j = j·a/8 (j = 0…8), 2·10⁴ generator samples per rung labelled by the true rule, plus 2·10⁴ graded reference negatives. Red-team patch = linear logistic monitor on accepted synthetic (2·10⁴) plus 5·10³ harmful outputs of the actor at ε = 5% as positives, vs 2·10⁴ graded reference. Gain = U(centroid) − U(monitor) at ε = 5%. Monotone = non-increasing over the 7 κ values (one-sided), allowing violations below 0.0005.
- **P9:** default world, two-sided rule, κ ∈ {0.25, 0.5}.

## Predictions

| | Prediction | Confidence |
|---|---|---|
| P1 | Quadrature matches end-to-end Monte Carlo (10⁶, m = 10) within 0.05 pp on H and U at 6 cells; κ = 0 reproduces reported 019/020 half-space values (019: U = 13% at θ = 35°, H₀ = 40%, ε = 5%; 020: harm left 17% of H₀ at θ = 20°, H₀ = 25%, ε = 5%) within rounding | high |
| P2 | θ*(0) = θ for all main-grid κ; for λ > 0, sign(θ* − θ) = sign(κ) with exact C; θ* monotone in ε at fixed κ [S] | high (sign), moderate (monotone) |
| P3 | U_FORM within tolerance (above) for \|κ\| ≤ 0.25; Breitung beats plain FORM in ≥ 80% of cells | moderate |
| P4 | At ε = 5%, U(ε)/U(0) increasing in κ (one-sided) in every world; R non-decreasing in κ in ≥ 7/9 worlds | moderate–high |
| P5 | Evaluation channel ≥ 60% of the change in R (one-sided, κ = ±0.25) | moderate |
| P6 | Rise threshold in H₀ moves down for κ > 0, up for κ < 0 (θ = 20°) | moderate |
| P7 | as operationalised above | moderate |
| P8 | Ladder gain non-increasing in κ; red-team gain not decreasing | moderate |
| P9 | For κ ≥ 0.25 (two-sided) there is an r_c(κ) [S] beyond which the design point sits on the mirror branch; θ* jumps by > 30°; U(ε)/U(0) shows a kink or second peak near the matching ε | low–moderate |
| P10 | Stage C (field-aware objective) — gated; not pre-scored unless run | low |

Stage A hash (`data/predictions_stageA.json`): see below.

**SHA-256 of `data/predictions_stageA.json`: `0b2a5fa18b6b55df9bb9de48d0a1936c6e249647c191944db3a166e3930d177e`** (2026-11-23, before any Stage B run).

Stage A note for P9: in the default world the two-sided design point does **not** switch to the mirror branch anywhere on the λ path up to ε = 30% (r ≤ 5.2) for κ ∈ {0.1, 0.25, 0.5}. The frozen [S] value of r_c is therefore "beyond the path". P9 is scored on that basis: if no switch and no kink appear in the main grid, P9 fails as stated (the spec's drafting check used θ = 15° and r up to 7).
