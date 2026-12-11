# 010: Nonlinear robustness II: evidence type, rich safety data, and several categories
*2026-10-01 · complete · Parent: 008 · Model spec: v1 with an MLP actor (teacher-MLP task) and MLP or linear monitors*

## Question
Do the three claims left untested in the nonlinear setting survive a trained MLP actor and trained monitors?
- **C2:** ladders fix the monitor; more prototypical data and importance weighting do not.
- **C5:** the rank-r inversion criterion.
- **C7:** the cross-category spillover sign rule.

## Key findings
- **C2 survives.** Ladder-trained monitors keep AUC ≥ 0.97 (MLP) and ≥ 0.94 (linear) on surviving harm at every safety strength and in every seed. Prototypical monitors fall to 0.67–0.73 (MLP) at λ = 3.
  - Ten times more prototypical data does not help.
  - Importance weights never meet the finite-variance condition; their effective sample fraction is 0.0002–0.005, and the reweighted monitor is no better than the unweighted one, and worse at strong safety.

  — *empirical; matches 001* — [fig](figures/S1_evidence_type.png), [fig](figures/S1_recall.png)
- **C5 survives.** Observed inversion agrees with the rank-r criterion in 98% of draws for the linear monitor and 93% for the MLP monitor (297 draws). At rank 6 the criterion predicts 18–29% inverted for clustered sources; observed inversion is 6–21% (linear) and 9–21% (MLP), and 6% for random sources. Inversion rises with rank overall, though not monotonically in every cell. — *empirical* — [fig](figures/S2_rank.png)
- **Correction to 008: MLP monitors can invert.** With rich clustered safety data, the MLP monitor inverts in up to 20–21% of draws. 008 saw no inversion with rank-one data. "Inversion needs a near-linear monitor" should read "inversion is rarer for nonlinear monitors". — *empirical*
- **C7 survives.**
  - The spillover sign matches α_p + η > 90° in 88% of non-negligible seed-cells at small λ; (70°, 40°) shows 003's predicted non-monotone dip.
  - The exceptions are exactly the task's covariance: the structured linear prediction matches the simulated change in correlation: sign agreement 100% over the 30 seed-cells where it moves (|Δρ| > 0.01), correlation 1.0 over all 54.
  - Where the correlation moves, B's monitor AUC changes in the same direction in 86–94% of cases (72–80% over all cells).

  — *empirical + rigorous explanation* — [fig](figures/S3_spillover.png), [fig](figures/S3_theory_vs_sim.png)
- **Surprise: prototype-aligned safety data inverted the linear prototypical monitor in two of three seeds** (AUC 0.19–0.30 at λ = 3). Isotropic theory predicts blinding. A task-covariance effect is the likely cause; I did not verify it. — *empirical*
- **Caveat, also for 008: the MLP actor's response to the penalty is linear.** With quadratic task loss and quadratic penalty, the pointwise optimum is y* = (I + λC)⁻¹t(x). The trained actor is within 2–6% of G⁻¹ applied to its pre-safety outputs. So the "nonlinear setting" tests non-Gaussian, anisotropic outputs and trained monitors, not a nonlinear response to safety training. — *rigorous + measured* — notebook appendix

## Takeaway for the phenomenon
Every remaining linear-toy prediction holds once the toy's isotropy is replaced by the actual task covariance. The remedy result is the most practically relevant: boundary evidence works, while more data and reweighting do not. The study also shows its own limit. In this setting, safety training acts as a linear filter on the task outputs, so it cannot show the nonlinear effects (displacement) that the language-model organism shows.

## Significance
- It fills the nonlinear column of the findings table (C2, C5, C7).
- It corrects 008's inversion claim.
- It identifies what the 008/010 "nonlinear" checks actually test. This sharpens the case that the tiny LM, not the MLP actor, is the real test of nonlinear effects.

## Novelty
A robustness check. The pointwise-optimum observation is elementary but changes how 008 should be described.

## Publishability
Robustness appendix material. The pointwise-linearity caveat should be stated in any paper that cites 008/010.

## Assumptions
- Quadratic task loss and penalty — load-bearing — they make the safety response linear; a capacity-limited actor or a non-quadratic penalty would not.
- Ladder reaches down to the boundary along the region where surviving harm lives — load-bearing.
- Bland synthetic benign data, halfspace harm — load-bearing (as 008).
- Small m (4, 8, 6), r ≤ 6, 2–6 seeds — convenience.

## Changes to model spec
None. Spec v1 with the 008 MLP actor and monitors; S2 uses m = 8 and S3 m = 6 outputs.

## Code changes
`nonlinear.train_monitor` has a new optional `pos_weight` argument (per-positive importance weights; default behaviour unchanged).

## Caveats & open issues
- S2 uses fewer draws than 006 (10 per cell per seed, 2 seeds) and a smaller m.
- The S1 inversions under prototype safety data are unexplained.

## Next steps
- **Theory:** a capacity-limited actor whose response is not pointwise-linear. Does selectivity still behave like r?
- **Simulation:** check the S1 inversion against the structured prediction.
- **Toward real experiments:** ladders are the one remedy that survived every setting. The open question is whether a real generator's ladder reaches the routes a safety-trained model uses; 011 S1 tests this in the LM.
