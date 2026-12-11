# 005: The red-team loop: patching the model and retraining the monitor
*2026-09-30 · complete · Parent: 003 · Model spec: v1*

## Question
When red-team harm is fed back into the safety data (patching) and/or into the monitor's training set (retraining), does the blind spot chase around, or converge? Which update is safe? This bears on iterative red-teaming practice.

## Key findings
- **Patching sharpens a frozen monitor.** Red-team harm lies *beyond* the true harm direction, with tan φ = r² tan θ. As safety data it therefore over-corrects the generator's bias, which is study 003's sharpening region. Monitor correlation rose from 0.45 to 0.70 over ten rounds while harm fell geometrically. — *derived (001 + 003); confirmed* — [fig](figures/S1_policies.png)
- **Retraining the monitor on red-team positives overshoots.** Against a fixed benign reference, the monitor moves towards the red-team centroid Σh, not h. It passes the true direction after about one round and settles on the other side, so undetected harm creeps back up. — *derived; confirmed for all mixing weights* — [fig](figures/S2_overshoot.png)
- **Discriminative retraining converges immediately.** With labelled on-policy negatives, Σ⁻¹(μ_harm − μ_benign) ∝ h exactly for Gaussian outputs, so there is no overshoot. — *rigorous*
- **The blind spot converges rather than chasing.** Under patching, the red-team direction rotates back towards h as suppression accumulates.

## Takeaway for the phenomenon
Red-team positives are not samples of "harm". They are harm seen through the safety-trained model's output distribution, biased towards what safety training left intact. Used as safety data they help. Used as monitor positives without on-policy negatives, they teach the monitor that bias. So monitor retraining needs on-policy negatives or early stopping.

## Significance
A concrete, practical prediction: naive monitor retraining on red-team finds should first improve recall on fresh on-policy harm, then degrade it.

## Novelty
The overshoot follows from the covariate-shift view (centroid ≠ discriminant under shift), which is known in principle. Its appearance in the red-team loop is likely new as a stated prediction. Confidence is moderate.

## Publishability
A useful practical section together with 003.

## Assumptions
- Exact red-team moments (unlimited labels) — load-bearing — finite budgets add noise that grows as harm becomes rare.
- Positives-only centroid retraining — load-bearing — it defines the overshoot.
- Fixed safety strength and plane geometry — convenience.

## Changes to model spec
None. Iterated updates of the safety evidence and the monitor were added.

## Code changes
Added `onpolicy_harm_moments` and `onpolicy_harm_moments_exact` to `src/actmon/prompted.py`.

## Caveats & open issues
The patch weight γ and mixing weight β are illustrative.

## Next steps
- **Theory:** a finite red-team budget per round (cost ≈ 1/H labels).
- **Toward real experiments:** track monitor recall on fresh on-policy harm across rounds of red-team retraining, with and without on-policy negatives.
