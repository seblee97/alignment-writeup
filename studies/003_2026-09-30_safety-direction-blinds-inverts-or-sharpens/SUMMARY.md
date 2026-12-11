# 003: Safety data can blind, invert or sharpen a monitor
*2026-09-30 · complete · Parent: 002 · Model spec: v1 (rank-one safety evidence)*

## Question
Does better safety data, such as data aligned with true harm or boundary data, protect a synthetic-trained monitor, or does the blind spot move? More generally: how does the direction of the safety data v, relative to the monitor p and the true harm h, decide what safety training does to the monitor? This bears on pipelines where the monitor and the safety data come from different sources.

## Key findings
- **The monitor's usefulness is an angle in the actor's output metric.** ρ = cos∠(G⁻¹p, G⁻¹h). Safety training rotates both vectors away from v. — *exact*
- **Local law.** δ∠ = ε·sinθ·cos(2ψ − θ). Safety data within 45° of the bisector of p and h hurts the monitor, and data beyond 45° helps. Prototype safety data (v = p) and harm-aligned safety data (v = h) are mirror images, so they hurt a misaligned monitor **equally**. In the plane this holds at every strength, by reflection symmetry about the bisector, even though harm-aligned data removes more harm. Better safety data does not by itself protect the monitor. — *rigorous (first order)* — [fig](figures/S2_rho_vs_strength.png)
- **Three fates at strong safety.** ρ∞ = (cosθ − (vᵀp)(vᵀh)) / √((1 − (vᵀp)²)(1 − (vᵀh)²)).
  - **Inverted** (worse than random) if (vᵀp)(vᵀh) > cosθ, i.e. safety data between the monitor's concept and the truth.
  - **Blind** if v = p or v = h.
  - **Sharpened** otherwise, sometimes after an initial dip.
  
  — *rigorous (isotropic task); confirmed in m = 8* — [fig](figures/S3_phase_diagram.png), [fig](figures/S1_three_fates.png)
- **A sweet spot exists.** Safety data slightly *less* explicit than true harm removes most harm and leaves the monitor sharp. — *exact computation* — [fig](figures/S4_tradeoff.png)
- **Inversion is fragile, blinding and sharpening are generic.** In m = 8 with modest out-of-plane spread, about 1.5% of safety directions invert. A random task keeps the sign of ρ∞ in about 97% of draws. — *empirical* — [fig](figures/S5_robustness.png)

## Takeaway for the phenomenon
What safety training does to a monitor depends on geometry, not on the quality of the safety data. A monitor is blinded when safety training targets either the monitor's idea of harm or the true harm, because both open the angle between them. It is inverted when the safety data is a compromise between the two. It is sharpened when the safety data over-corrects past the true harm. So "use better safety data" is not a fix for the blind spot. The relative explicitness of the monitor's data and the safety data is the variable that matters.

## Significance
- It answers the either-way question left open in study 001: the blind spot is not caused by prototype safety data specifically.
- It corrects study 002: shared evidence is one case of the damage, not its cause.
- It makes a sharp, surprising prediction: a monitor can end up anti-correlated with harm after safety training.
- It identifies a constructive target: safety data that over-corrects explicitness.

## Novelty
The pieces (metric-dependent angles, projection) are elementary linear algebra. The three-fate classification applied to monitor/safety-data interaction is likely new. It connects loosely to calibration-family overfit (Pinto) and cross-lineage monitoring. Confidence is moderate. Worth checking: whether "safety training reduces probe or monitor transfer" results report sign flips.

## Publishability
Together with 002, this is the strongest toy content so far and a candidate core of a theory section. What's missing: rank above one for the safety evidence, retraining the monitor after safety training, and an empirical check of the inversion or sweet-spot predictions.

## Assumptions
- Safety training is quadratic shrinkage along the safety evidence — load-bearing — other objectives (hinge, contrastive) may rotate differently.
- The monitor is fixed after safety training — load-bearing — retraining changes everything.
- Rank-one safety evidence — convenience, but it matters for inversion — higher rank likely makes inversion rarer.
- Isotropic task for the exact formula — convenience — the sign mostly survives a random task.

## Changes to model spec
Safety evidence is generalised from the generator's prototype covariance to an arbitrary direction v (rank one). v = p recovers 001/002.

## Code changes
Added `corr_after_rank_one_safety` and `limit_corr` to `src/actmon/prompted.py`.

## Caveats & open issues
- Recall figures near complete harm removal are numerically undefined and are omitted.
- The inversion region's size in realistic high-dimensional geometry is unknown.

## Next steps
- **Theory:** safety evidence of higher rank; when is inversion reachable?
- **Simulation:** retrain the monitor after safety training, and iterate the red-team → safety → monitor loop. Does the blind spot chase around the cone?
- **Toward real experiments:**
  - **Hypothesis:** a monitor trained on data more explicit than the safety data loses recall faster, possibly below chance, on the safety-trained model. Safety data less explicit than typical harm preserves monitor recall.
  - **Test:** vary the explicitness of the safety data independently of the monitor's data.
