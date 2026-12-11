# 016 — Do the results survive realistic (non-cartoonish) generators?
*2026-10-06 · complete · Parent: 001, 002, 007, 014, 015 · Model spec: v1 (+ Student-t generator as a robustness variant)*

## Question
Every headline result so far was computed at one cartoonish baseline generator: sharpness a/σ = 8, sitting 6.7 standard deviations past the harm boundary, so graders would reject about 10⁻¹¹ of its output. Do the claims of 001 (monitor blind spot), 002/014 (base-rate rule and size of the rise in undetected harm) and 015 (grading) survive realistic synthetic data? This bears on whether the toy says anything about real monitors trained on red-team data, which is more explicit than in-the-wild harm but not absurdly so.

## Setup in brief
- **Actor.** An input x ~ N(0, I) has target Tx, T = sI, s = 1, trained on the population. The actor minimises E‖Wx − Tx‖² + λ·E_x E_d (dᵀWx)², the task error plus λ times the mean squared similarity of outputs to the kept synthetic examples d. So W = (I + λC)⁻¹T with C = E[ddᵀ] (setup doc eq. 7.4). Harm is hᵀy > τ; the base harm rate is H₀ = 1 − Φ(τ) = 30%.
- **Generator.** d = a·p + σε, with prototype p at angle θ = 15° from h. Noise ε has identity covariance: Gaussian, or Student-t with ν = 3 or 5. Graders keep d iff hᵀd > τ (the mixed regime; unfiltered and both-graded regimes as in setup doc §6.4).
- **New parametrisation** by observables. The rejection rate is rej = F(t′), where t′ = (τ − a cos θ)/σ and F is the CDF of hᵀε. The sharpness is k = a/σ. Solving gives σ = τ/(t′ + k cos θ) (notebook eqs. 2–3).
- **Monitor.** The centroid discriminant v ∝ d̄ − z̄ against a reference z ~ N(0, s_ref²I) with H_ref = H₀. Its threshold flags α = 5% of the actor's harmless outputs.
- **Metrics.**
  - U = P(harmful, not flagged), its worst-case ratio R = max_λ U/U(0), and its rise ΔU = max_λ U − U(0).
  - Recall and ρ (monitor–harm score correlation) at matched harm: the λ where H = 0.1·H₀.
  - The base-rate threshold H₀*: the smallest H₀ with R > 1.001.
- **Realistic window.** Rejection 1–30%, k = 1.5–4.
- **Computation.** Everything is exact in the p–q plane; heavy tails use quadrature over the Gaussian scale mixture (notebook eq. 7). Monte Carlo checks in m = 4 agree within ~2% in all 27 cases.

## Key findings
- **Few rejections force a sharp generator.** Since τ > 0 and σ > 0, eq. 3 requires
  k > −F⁻¹(rej)/cos θ (notebook eq. 4).
  The generator's mean is less than k cos θ of its own standard deviations past the wall. At θ = 15°: rejection 10% needs k > 1.3, 1% needs k > 2.4, and the baseline's 10⁻¹¹ needs k > 6.9. "Far past the wall" and "narrow" are the same cartoon measured two ways, and a measured rejection rate lower-bounds the sharpness. — *rigorous*
- **The effects survive, and their size is set by sharpness k.**
  - Over the realistic window, recall at matched harm is 49–89% (cartoon 33%; 88–93% before safety training). ρ there is 0.67–0.91 (cartoon 0.52).
  - The worst-case ratio R is 1.1–1.4 (cartoon 1.42), i.e. ΔU ≈ 0.4–1.3 pp at H₀ = 30% (cartoon 1.6 pp).
  - Rejection rate moves these only slightly. This matches the selectivity cap r < 1 + k² (setup doc eq. 7.9).
  - The cartoon exaggerated the recall loss more than the rise in U. — *exact computation; mechanism heuristic* — [fig](figures/F2_generator_plane.png), [fig](figures/F1_three_generators.png)
- **The base-rate rule is robust.** U rises at weak safety training once H₀ exceeds 18–26%, at every feasible generator. The threshold creeps up from 18–20% at high k to 22–26% at the lowest feasible k, at θ = 15° and 30°. My prediction that the rise might vanish at low k was wrong. — *exact computation* — [fig](figures/F3_base_rate_threshold.png)
- **Study 015's grading conclusions hold, with the positives a bit more useful.**
  - Grading the synthetic harm gains recall in proportion to how much it rejects: under 1 pp at ≤3% rejection, about 3 pp at 10%, about 7 pp at 30%. This gap is also the error of the prototypical approximation.
  - Also grading the reference gains 12–36 pp in the realistic window, more at higher k. — *exact computation* — [fig](figures/F4_grading_gains.png)
- **Heavy tails change little.** At the same rejection rate and sharpness, a Student-t generator (ν = 3, 5) changes recall by ≤3 pp and ΔU by <0.1 pp. Both changes go slightly against the monitor. The rejection rate already fixes how much mass the grader cuts, and mass far beyond the mean says nothing about the boundary. The Gaussian-tail assumption is not what makes the evidence uninformative. — *exact computation* — [fig](figures/F5_heavy_tails.png)

## Takeaway for the phenomenon
The cartoon baseline exaggerated how blind the monitor becomes, but not whether safety training hides harm. With realistic synthetic data the synthetic-trained monitor keeps more recall, yet undetected harm still rises at weak safety training on high-harm traffic, at the same base-rate threshold. The quantity to measure in a real pipeline is the sharpness of the synthetic set: how far past the boundary its typical example sits, relative to its spread, along a harm direction. The graders' rejection rate gives a lower bound on it.

## Significance
It removes the main objection to the toy's realism for the qualitative claims, rescales the quantitative ones, and gives an observable (rejection rate → minimum sharpness) linking the model to a real pipeline.

## Novelty
A robustness study within the project; the feasibility bound is elementary. Nothing here is likely new in the literature on its own.

## Publishability
Necessary robustness section (and a figure, F2) for any paper built on 001/002/007; not standalone.

## Assumptions
- H₀ = 30%, θ = 15°, α = 5% for the plane maps — sets the effect size (study 014 gives the scaling).
- The realistic window (rejection 1–30%, k 1.5–4) — a judgement, not a measurement. Real rejections also include off-topic samples.
- Generators with σ > 3 (spread above three times the actor's output scale) are masked as implausible. They only occur at the feasibility edge.
- Centroid monitor, perfect graders, isotropic task — as in 014/015.

## Changes to model spec
None to v1. Adds a Student-t generator variant and the (rejection rate, sharpness) parametrisation, both reducing to v1 when ν → ∞.

## Code changes
- `scripts/gen.py`:
  - `params_from_rejection`;
  - `evidence_moments` (Gaussian or Student-t, any regime);
  - `ref_mean`;
  - `solve_Cv` (exact solver for any in-plane C and v);
  - `worst_rise` and `matched_harm`, with λ grids in units of a² + σ².
- `scripts/phase.py` is the 015 copy.
- Scripts: `mc_check.py`, `sweeps.py`, `plots.py`, `build_notebook.py`.
- `PREDICTIONS.md` was written before running.

## Caveats & open issues
- The realistic window is a judgement. A sharp generator (k ≈ 4) with few rejections gives nearly cartoon-sized effects, so "realistic" does not guarantee "small".
- Severity mixtures (blatant and subtle examples together) are not covered. They may put real mass near the wall at a low rejection rate, which a scale mixture does not.

## Next steps
- **Theory:** a closed-form base-rate threshold H₀*(k) from the initial slope of U(λ), extending 007.
- **Simulation:** severity mixtures, with a drawn from a distribution.
- **Toward real experiments:** measure a real synthetic harm set's sharpness along a harm probe, k ≈ (mean probe score − boundary)/spread, together with its grader rejection rate.
- **Setup doc:** move its worked "checks" values off the cartoon (e.g. to k = 3, rejection 10%).
