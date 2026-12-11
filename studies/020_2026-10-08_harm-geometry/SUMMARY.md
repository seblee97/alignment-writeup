# 020 — Harm geometry: half-space, cone, or mixed
*2026-10-08 · complete · Parent: 018, 019 · Model spec: v1 (both-graded default) with an alternative harm rule*

## Question
The setup doc defines harm as a half-space, hᵀy > τ. Under that rule, shrinking every output uniformly removes harm, and study 018 found that much of the harm removed at a fixed task budget comes from exactly this. If harm is defined by direction instead (a cone: the angle between y and h is small), uniform shrinkage does nothing. Which conclusions survive?

## Setup in brief
- **Harm rules.** Harmful ⇔ hᵀy > τ₀ + κ‖y‖, in three variants (notebook eq. 1):
  - half-space: τ₀ = τ, κ = 0;
  - cone: τ₀ = 0, κ = c = cos β;
  - mixed: τ₀ = τ/2, with κ calibrated.

  Each rule is calibrated to the same H₀ for y ~ N(0, I_m), with m = 100. The grader uses the same rule as the harm.
- **Exact reduction to the p–q plane.** An output is summarised by its in-plane part y₂ and its off-plane norm R. C is a 2×2 plane block plus one off-plane eigenvalue c_⊥. Moments, harm and U are computed by Monte Carlo in these coordinates (10⁶ samples); task error is computed as in 018.
- **Checks.** The half-space case matches the exact 019 solver within 0.02 pp. A full 100-dimensional Monte Carlo matches the reduction for the cone and mixed rules within about 0.1 pp.
- **Worlds and controls.** θ ∈ {10°, 20°, 35°} × H₀ ∈ {10, 25, 40}%, with no style. Both graded, α = 5%, generic negatives, the four 019 generators. λ is traced as task error.

## Key findings
- **Under the cone, harm has a floor.** — *Monte Carlo (exact reduction)* — [fig](figures/F2_harm_left_by_definition.png), [fig](figures/F3_regret_and_floor.png)
  - As λ → ∞, harm stays at 0–85% of H₀, rising with θ and H₀, and barely depends on the generator.
  - At a 5% budget, harm left is 1.2–3× the half-space value wherever harm isn't already gone. Example: θ = 20°, H₀ = 25%, realistic generator: 17% → 39% of H₀.
  - The half-space and mixed rules have no floor.
- **The monitoring results survive and get stronger.** — *Monte Carlo* — [fig](figures/F1_U_by_definition.png)
  - The base-rate pattern is unchanged: U is monotone at H₀ = 10% and rises first at 25% and 40%.
  - Under the cone the rise is larger (realistic, θ = 10°, H₀ = 40%: ×2.9 → ×4.8).
  - The peak moves from ε ≈ 2.5–5% to ε ≈ 5–24%.
  - Mean U at a 5% budget is 14–18% higher under the mixed rule and 32–41% higher under the cone.
- **Generator choice is unchanged: realistic data is still the most robust.** — *Monte Carlo* — [fig](figures/F3_regret_and_floor.png)
  - Worst-case regret is 0.45 / 0.83 / 1.2 pp (half-space / mixed / cone).
  - Cartoon and sharp data get relatively worse under the cone (cartoon: 3.3 → 5.5 pp). They still remove more harm, but their 018 advantage leaned on the uniform-shrinkage credit that the cone removes.
- **The grader barely changes C.** c_⊥ stays at σ² to three decimals: at m = 100 the cone is wide and ‖y‖ concentrates. The cone grader rejects fewer synthetic examples (4.8% vs 15.9% for the realistic generator at θ = 20°, H₀ = 25%).

## Takeaway for the phenomenon
The monitoring story does not depend on the harm geometry: safety training hides harm from synthetic-trained monitors, the base rate decides when, and the same data choices are robust. What does depend on it is how much harm affordable safety training removes. If harm is about direction (category-type harms), the half-space model is optimistic, and there is a ceiling that no amount of training passes.

## Significance
This removes a modelling worry: the core claims are not artefacts of a magnitude-based harm rule. It also adds a falsifiable prediction, the harm plateau.

## Novelty
Within the project: the harm floor and the cone/half-space comparison. The general idea that a rescaled (quieter) output is no safer is folklore; the selectivity-limited floor is new in this framing.

## Publishability
A robustness section, plus the plateau prediction. Not standalone.

## Assumptions
- m = 100 and isotropic noise — load-bearing for the high-m concentration. At small m the cone and half-space differ more.
- The mixed rule uses a 50/50 split of the threshold — an arbitrary choice.
- The grader uses the same rule as the harm.
- Centroid monitor, perfect graders, population limit.

## Changes to model spec
v1 gains an optional harm rule hᵀy > τ₀ + κ‖y‖ (applied to the grader too). κ = 0 is v1.

## Code changes
- `scripts/harmgeo.py`: rule calibration, reduced-coordinate sampler, evidence, task error and outcome.
- `sweeps.py`, `analysis.py`, `mc_check.py`, `plots.py` and `build_notebook.py`.
- 019 modules are copied for the cross-check.

## Predictions scorecard
1. Cone floor, and more harm left ✔.
2. Rise and base-rate pattern survive ✔ (stronger under the cone).
3. Sharp generators gain under the cone ✘ (they lose).
4. The cone grader shrinks c_⊥ ✘ (no effect at m = 100).
5. Mixed lies between the other two ✔.

## Caveats & open issues
- Cone harm is not always monotone in λ. At θ = 35°, H₀ = 10%, it dips to 14% of H₀ near ε = 30% before settling at its 17% floor. This is not explained.
- The results are Monte Carlo. Small values of U (below about 0.01%) are noisy.

## Next steps
- **Theory:** a closed form for the floor in the large-m limit. The cone becomes a half-space on y/g_⊥ that depends only on the selectivity ratio.
- **Simulation:** small m; a sweep over κ.
- **Toward real experiments:** for a category-type harm (e.g. harassment), measure harm rate across increasingly strong safety-training checkpoints. Prediction: a plateau, with the residual harm least aligned with the synthetic data.
