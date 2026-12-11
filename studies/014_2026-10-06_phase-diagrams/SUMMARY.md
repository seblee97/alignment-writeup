# 014 — Phase diagrams of undetected harm over the model's parameters
*2026-10-06 · complete · Parent: 002, 007 · Model spec: v1, exact evidence second moment*

## Question
The model has hand-set parameters: the harm threshold τ, the task scale s, the generator's push a and spread σ, its misalignment θ, and the monitor's false-positive rate α. Safety strength λ is a seventh. Which combinations decide whether safety training increases the harm that is produced and not flagged, and by how much? The practical analogue is which deployment choices (generator prompting, flag budget, traffic) put a synthetic-trained monitor in the regime where safety training hides harm (study 002).

## Setup in brief
- **Data and actor.** An input is x ∼ N(0, I_m) with target Tx, T = sI, trained on the population. The actor y = Wx minimises E‖Wx − Tx‖² + λ·E_x E_d (dᵀWx)², the task error plus λ times the mean squared similarity of outputs to harmful examples d. The minimiser is W = (I + λC)⁻¹T, with C = E[ddᵀ] the second moment of the accepted examples (setup doc S7.4).
- **Generator and grader.** d = a·p + σε, ε ∼ N(0, I). A perfect grader keeps d iff hᵀd > τ, where h is the true harm direction and cos θ = pᵀh. **C is the exact expression (S6.8), not the prototypical approximation.**
- **Monitor.** It scores vᵀy, with v the normalised mean of the accepted examples, v ∝ a·p + σm₁(t)·h (notebook eq. 4). Here t = (τ − a cos θ)/σ is the wall's distance in generator standard deviations and m₁(t) = φ(t)/(1 − Φ(t)). It flags vᵀy > c, with c set so that a fraction α of harmless outputs are flagged.
- **Headline metric.** Undetected harm U(λ) = P(hᵀY > τ, vᵀY ≤ c), and its worst-case rise ΔU = max_λ U(λ) − U(0) and factor R = max_λ U(λ)/U(0) (notebook eq. 2), over 61 log-spaced λ in [10⁻³, 10³] plus λ = 0.
- **Computation.** Everything reduces to the p–q plane and is evaluated exactly with bivariate normal CDFs (notebook eqs. 5–7). Baseline: base harm rate H₀ = 30%, θ = 15°, a = 4, σ = 0.5, α = 5%. Full guide: `report/toy_model_setup_2026-10-05.pdf`.

## Key findings
- **τ and s enter only through the base harm rate H₀ = 1 − Φ(τ/s)** (notebook eq. 3): rescaling all output-space quantities by s leaves every probability unchanged, with λ → λs². This leaves six parameters: H₀, θ, a, σ, α, λ. The model only makes sense for H₀ < 50% (τ > 0): above that the origin is harmful and shrinking outputs creates harm. — *rigorous*
- **The base rate decides the sign; misalignment barely moves it.** Safety training raises U at some λ once H₀ exceeds about 18% (θ = 10°–20°), rising to 22% at θ = 60°. The largest absolute rise is at intermediate θ ≈ 15°, reaching 30 pp at H₀ = 48%. This reproduces study 002's threshold (15–23%) with the exact C and the exact monitor. — *exact computation* — [fig](figures/D1_base_rate_vs_misalignment.png)
- **The generator matters through its sharpness a/σ, not its prototypicality t.** Across the (a, σ) plane, ΔU has rank correlation 0.9998 with a/σ. At fixed a/σ, varying t over several units changes ΔU by at most 20%, and by under 3% once a/σ ≥ 8. Heuristic reason: the worst case is set by the selectivity cap r < 1 + a²/σ² (S7.9), while the boundary information that near-wall evidence adds to C only matters for t ≳ −2. — *exact computation; explanation heuristic* — [fig](figures/D2_generator_plane.png)
- **Surprise: a larger flag budget lowers the base-rate threshold.** The rise begins at H₀ = 22% for α = 0.5%, 18% for 5%, 12% for 20% and 7% for 30%. Heuristic: U = H·(1 − recall), so d ln U/dλ = d ln H/dλ + d ln(1 − recall)/dλ (notebook eq. 8). A generous monitor's miss rate is small, so it rises steeply in relative terms as the monitor loses alignment. — *exact computation; explanation heuristic* — [fig](figures/D3_fpr_vs_base_rate.png)
- **The rise is a weak-safety phenomenon.** At H₀ = 30%, U exceeds U(0) only for λ ≲ 0.1–0.6 depending on θ. The window grows with H₀: none below H₀ ≈ 17%, up to λ ≈ 7 at H₀ = 45%. Beyond it, the uniform shrinkage g_⊥ = 1 + λσ² (S7.8) removes surviving harm too. This is the boundary of study 007's λσ² ≪ 1 regime. — *exact computation* — [fig](figures/D4_lambda_vs_misalignment.png), [fig](figures/D5_lambda_vs_base_rate.png)
- **Solver verified by simulation.** Exact U matches Monte Carlo in m = 4 dimensions (400k evidence samples, 2M outputs) to about 1%, in a prototypical (t = −6.7) and a near-wall (t = −0.3) configuration. — *empirical check* — `data/mc_check.json`

## Takeaway for the phenomenon
Three choices control whether safety training hides harm from a synthetic-trained monitor. Which traffic is monitored (its base harm rate) sets the sign. The generator's sharpness, how hard it is pushed relative to how varied it is, sets the size. And the flag budget shifts the threshold, with generous budgets more exposed in relative terms. How far past the boundary synthetic examples sit, which earlier notes treated as a separate dial, barely matters once sharpness is fixed.

## Significance
It turns the model's parameters into three operational levers and removes one (t) from the list. The α result is a new, testable prediction.

## Novelty
A systematic map of an existing model. The a/σ dominance and the α effect are new within the project. Confidence that they are new in the literature is low, since they are specific to this model.

## Publishability
Figure material for a paper built on 001/002/007: D1 and D3 as the "when does it happen" figure, D2 as the generator-design figure. Not a result on its own.

## Assumptions
- H₀ < 50% (τ > 0) — load-bearing boundary of the model.
- Isotropic task — convenience; a general task rescales κ by √(k_q/k_p) (S12.1).
- Perfect grader — convenience; a noisy grader would further weaken the small effect of t.
- Centroid monitor — load-bearing; Bayes and ladder monitors behave differently (002).
- Sharp baseline generator (a/σ = 8, t = −6.7 at H₀ = 30%) — sets the effect size; D2 maps the alternatives.

## Changes to model spec
None. The exact C and the centroid monitor were already part of spec v1; this study uses them throughout instead of the prototypical approximation.

## Code changes
- New `src/actmon/phase.py`: the exact solver (`evidence_C` in the p–q plane, `solve`, `peak_over_lambda`, and an Owen's-T `bvn_cdf` that stays accurate for small U). It agrees with `prompted.linear_monitor_exact` and `prompted.evidence_cov` (checked at the baseline) but is vectorised over parameter grids. The study's `scripts/phase.py` is an identical copy that the notebook imports.
- Study scripts: `scripts/mc_check.py`, `scripts/sweeps.py`, `scripts/plots.py`, `scripts/build_notebook.py`.

## Caveats & open issues
- U(0) < 10⁻⁹ is masked: Owen's-T round-off dominates there, which affects only θ ≲ 2° in D1.
- The α explanation is heuristic. The threshold's α-dependence has not been derived.
- The worst case uses a 61-point λ grid; at the baseline it is within 0.2% of a 2,000-point grid.

## Next steps
- **Theory:** derive the threshold's α-dependence from the initial slope of notebook eq. 8, extending 007's exact initial-slope condition.
- **Simulation:** D1 and D3 with the Bayes and ladder monitors. Is the α effect specific to the centroid monitor?
- **Toward real experiments:** measure undetected harm on high- and low-harm traffic at several flag budgets. Prediction: generous budgets show the rise at lower base rates.
