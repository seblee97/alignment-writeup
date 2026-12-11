# 015 — Grading regimes: unfiltered evidence, mixed, and a graded reference
*2026-10-06 · complete · Parent: 001, 002, 014 · Model spec: v1 + grading-regime option (s_ref dial)*

## Question
Studies 001–014 assume one specific pipeline. Human graders filter the synthetic harm (keep d only if hᵀd > τ), but the monitor's negative examples are an ungraded generic reference N(0, I). Two other pipelines are plausible:
- **Unfiltered.** The scalable one: synthetic harm is used as generated, and the negatives are the ungraded reference.
- **Both graded.** Graders filter the synthetic harm and also remove harmful items from the reference, so the negatives are known-harmless.

Does the choice of pipeline change how much harm safety training hides from the monitor?

## Setup in brief
- **Actor, loss, metric.** These are unchanged from 014 (setup doc §4–§9). The actor W = (I + λC)⁻¹T is trained with C = E[ddᵀ] over whatever synthetic harm the pipeline keeps. Undetected harm U(λ) = P(hᵀY > τ, vᵀY ≤ c), with c set at a false-positive rate α on harmless outputs.
- **Monitor.** The centroid monitor v ∝ μ₊ − μ₋ (setup eq. 8.2), with μ₊ the mean of the positives (synthetic harm) and μ₋ the mean of the negatives (reference).
- **The three regimes** (notebook eqs. 1–4):
  - *Unfiltered:* μ₊ = a p, μ₋ = 0, so v = p exactly, and C = σ²I + a²ppᵀ. The prototypical approximation becomes exact.
  - *Mixed* (001–014): μ₊ = a p + σ m₁(t) h with t = (τ − a cos θ)/σ and m₁(t) = φ(t)/(1 − Φ(t)), μ₋ = 0, and C exact (setup eq. 6.8).
  - *Both graded:* as in mixed, but the reference is N(0, s_ref² I) restricted to hᵀz ≤ τ. Its mean is μ₋ = −s_ref φ(c)/Φ(c) h, with c = τ/s_ref. The new dial is the reference's own harm rate H_ref = 1 − Φ(c) before grading.
- **Monitor tilt.** In each regime v leans from p toward h by an angle η with tan η = b sin θ/(a + b cos θ), where b = σm₁(t) + s_ref φ(c)/Φ(c) collects the h-components of μ₊ − μ₋ (notebook eq. 5).
- **Baseline.** H₀ = 30%, θ = 15°, a = 4, σ = 0.5 (t = −6.7), α = 5%, H_ref = H₀ (s_ref = 1). A near-wall configuration ("wall") uses a = 1.5, σ = 1, θ = 30° (t = −0.77). Full guide: `report/toy_model_setup_2026-10-06.pdf`.

## Key findings
- **Unfiltered = mixed whenever the generator is prototypical.** The grader's contribution to v and C scales with m₁(t), which is 4 × 10⁻¹¹ at the baseline. All three curves of U(λ) for unfiltered and mixed coincide (η = 0.00°, U(0) = 3.75%, peak 5.34%). So the unfiltered regime is the one in which the prototypical theory of 001–007 is exact, not an approximation. — *rigorous (exact computation)* — [fig](figures/F1_regimes_along_lambda.png)
- **Grading the synthetic harm only helps near the wall.** Across the (a, σ) plane, grading raises the monitor's recall at matched harm (the λ where H = 0.1·H₀) as follows: 0 pp for t ≤ −4, ≤ 1.1 pp for −4 < t ≤ −2, 2.6 pp on average (max 4.5) for −2 < t ≤ −1, and up to 13.4 pp for t > −1. The worst-case rise ΔU differs by less than 0.05 pp everywhere. At the wall configuration, U(0) falls from 11.4% (unfiltered) to 8.3% (mixed). — *exact computation* — [fig](figures/F2_unfiltered_vs_mixed.png)
- **Grading the reference helps through a different channel, and it does not need a near-wall generator.** Removing harmful negatives shifts μ₋ by −s_ref φ(c)/Φ(c)·h. This term is not exponentially small: it is 0.50 at H_ref = 30%. It tilts v toward h by η = 1.64° even at the prototypical baseline. That small tilt matters because safety training rotates the output distribution away from p (setup §9: tan ψ = r² tan θ). The monitor–harm correlation ρ at λ = 1 rises from 0.26 to 0.60, and at λ = 10 from 0.08 to 0.85. — *exact computation* — [fig](figures/F1_regimes_along_lambda.png)
- **The gain scales with how harmful the reference is.** Recall at matched harm at θ = 15° goes from 33% (mixed) to 33 / 34 / 35 / 40 / 48 / 90% at H_ref = 1.5 / 5 / 10 / 20 / 30 / 45%. Grading a reference that is almost clean changes almost nothing, since it removes almost nothing. — *exact computation* — [fig](figures/F3_both_graded_reference_rate.png)
- **Grading never changes the sign.** Safety training starts raising U at H₀ ≈ 18% in every regime and at every H_ref tested (1.5–45%). Grading the reference lowers U(0) and the worst-case rise (by up to 9.7 pp, at high H₀ and H_ref), but the base rate that triggers the rise stays the same. — *exact computation* — [fig](figures/F4_both_graded_worst_case.png)
- **Verified by simulation.** Exact U matches Monte Carlo (m = 4) to about 1% for all three regimes, at the baseline and at the wall configuration. — *empirical check* — `data/mc_check.json`

## Takeaway for the phenomenon
The scalable "no graders" pipeline loses almost nothing when synthetic harm is prototypical, because graders filtering synthetic harm only inform the monitor about the boundary when the synthetic examples sit near it. Grading the negatives is the more useful human effort. When the monitored traffic itself is fairly harmful, a clean negative set points the monitor partly at the true harm direction h. That keeps it aligned after safety training rotates the outputs, roughly halving undetected harm at strong λ. Neither intervention changes when safety training starts hiding harm (H₀ ≈ 18%). They only change how much harm it hides.

## Significance
It turns "should we pay graders, and for which data?" into a model prediction: grade the negatives, not the positives, unless the generator works near the boundary. It also gives the prototypical theory a clean operational meaning: it is the unfiltered pipeline.

## Novelty
Within the project, the graded-reference channel is new: it is the first non-exponentially-small source of h-information in a prototypical setting. In the wider literature, "clean negatives help a classifier" is standard. What is specific here is that the payoff appears through robustness to the rotation that safety training causes.

## Publishability
A natural section of a paper built on 001/002/014: F1 and F3 as "what graders should grade". Not a standalone result.

## Assumptions
- Perfect graders on both sides — convenience. Noisy graders weaken both channels, and a grader with its own direction h′ ≠ h would tilt v toward h′.
- Reference distribution N(0, s_ref² I), isotropic around the origin — load-bearing for the size of the graded-reference effect, since the shift is all along h.
- Centroid monitor with an isotropic covariance — load-bearing. A full LDA with the reference covariance would see the truncation in the covariance too.
- The reference does not enter the actor's loss — modelling choice. Only the monitor uses negatives.
- Remaining assumptions as in 014 (H₀ < 50%, isotropic task).

## Changes to model spec
Adds a grading-regime option ∈ {unfiltered, mixed, both} and the dial s_ref (equivalently H_ref). The default (mixed, s_ref = 1) reproduces spec v1 exactly.

## Code changes
- `scripts/phase.py` = 014's solver plus `REGIMES`, `regime_evidence(a, σ, τ, θ, s_ref, regime)` and `solve_regime(..., s_ref, regime)`. `solve_regime(regime='mixed', s_ref=1)` equals `solve` to machine precision. The same functions were added to `src/actmon/phase.py` (add-only).
- Scripts: `mc_check.py`, `sweeps.py`, `plots.py`, `build_notebook.py`.

## Caveats & open issues
- Recall at matched harm uses λ₉₀ (H = 0.1·H₀) to avoid comparing tails. Results at other matching points were not mapped.
- At H_ref → 50% the reference term diverges slowly (c → 0⁺ keeps φ/Φ finite at 0.80·s_ref). The 90% recall at H_ref = 45% is real but sits near the edge of the model.
- In the both-graded regime, H_ref and H₀ are set independently. In practice the reference often is the monitored traffic, so H_ref = H₀ is the natural default.

## Next steps
- **Theory:** a closed form for ρ(λ) with a fixed tilt η in the large-λ limit. When does a small η beat the rotation tan ψ = r² tan θ (setup §9)?
- **Simulation:** noisy graders (flip probability) on each side, and a full-covariance LDA monitor.
- **Setup doc:** describe the three regimes in §6/§8.2 of the setup PDF.
- **Toward real experiments:** train one probe with raw-traffic negatives and one with grader-cleaned negatives, then compare recall before and after a safety fine-tune. Prediction: the cleaned-negatives probe degrades less.
