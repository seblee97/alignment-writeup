# 008: Do the results survive a nonlinear actor and a nonlinear monitor?
*2026-09-30 · complete · Parent: 002, 003, 005 · Model spec: v1 with an MLP actor (teacher MLP task) and MLP or linear monitors*

## Question
Do the main predictions survive when the actor is a trained MLP, the monitor is a trained classifier, and everything is learned from samples by gradient descent? This addresses the most obvious objection, that the results are artefacts of linearity and Gaussian formulas.

## Key findings
- **Base-rate sign rule (002/007): survives.** The peak of U relative to no safety training, across 3 seeds:

  | Base harm rate H₀ | Peak U / U(0) |
  |---|---|
  | 0.055 | 1.00 |
  | 0.17 | 1.00–1.14 |
  | 0.26 | 1.04–1.41 |
  | 0.36 | 1.55–3.38 |

  The threshold sits between about 0.15 and 0.25, as in the linear model. — *empirical* — [fig](figures/S1_base_rate.png)
- **Explicitness shift at matched severity (001): survives.** Surviving harm's explicitness falls from 1.37 to about 0; synthetic harm sits at 1.72. — *empirical* — [fig](figures/S2_explicitness.png)
- **Ordering of fates by safety direction (003): survives.** Outside the cone the monitor is kept or sharpened; along p it degrades; between p and h it degrades most. — *empirical* — [fig](figures/S3_directions.png)
- **Inversion (003/006): survives only with a near-linear monitor.** A linear logistic monitor on the MLP actors is inverted (AUC 0.01–0.03 in all seeds). The MLP monitor degrades towards chance (0.56–0.83) but never inverts. — *empirical* — [fig](figures/S3b_linear_monitor.png)
- **Red-team retraining (005): the overshoot does not survive.** With trained classifiers, positives-only retraining plateaus (recall 0.78 MLP, 0.89 linear) below retraining with on-policy negatives (1.0, 0.97). The 005 overshoot was an artefact of centroid mixing. — *empirical* — [fig](figures/S4_loop.png), [fig](figures/S4b_loop_linear.png)

## Takeaway for the phenomenon
Three of the four headline results are not artefacts of linearity: the base-rate sign of undetected harm, the explicitness shift, and the safety-direction ordering. Inversion needs a monitor whose score is close to linear in the relevant direction, such as a linear probe or a logistic head. The red-team overshoot should be withdrawn. What remains is that on-policy negatives matter.

## Significance
This removes the main objection to the theory and sharpens two claims: inversion needs a near-linear monitor, and the overshoot is withdrawn.

## Novelty
It is a robustness check, not new theory.

## Publishability
It becomes the robustness section of the paper.

## Assumptions
- Harm is a halfspace in output space — load-bearing.
- The same quadratic evidence penalty — load-bearing.
- Bland synthetic benign data that does not probe the true boundary — load-bearing: a benign reference sampled up to the true boundary teaches the monitor the boundary directly (seen in a scratch run).
- Small MLPs, 800 steps, 3 seeds — convenience.

## Changes to model spec
The actor and monitor become MLPs; everything else is spec v1.

## Code changes
New `src/actmon/nonlinear.py`. `train_monitor(depth=0)` gives a linear monitor.

## Caveats & open issues
The seed-to-seed spread is large for the size of the rise in undetected harm.

## Next steps
- **Theory:** why nonlinear monitors degrade to chance instead of inverting.
- **Simulation:** harm regions that are not halfspaces.
