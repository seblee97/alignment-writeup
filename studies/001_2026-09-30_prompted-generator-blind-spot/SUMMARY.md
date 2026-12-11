# 001: The prompted-generator blind spot
*2026-09-30 · complete · Parent: none · Model spec: v1*

## Question
Why does a harm monitor trained on synthetic harmful outputs, written by a helpful-only model asked for harm, miss the harm a safety-trained model actually produces? What kind of evidence fixes it? The toy is the spec-v0 linear model, with a *prompted* generator N(a·p, σ²I) in place of the neutral one.

## Key findings
- **The shift is a rotation.** Prototypical evidence encodes the generator's idea of harm p, and carries only exponentially little information about the true direction h. Safety training suppresses along p with a selectivity r that is capped by the prototype's sharpness (r < 1 + a²/σ²). Surviving harm therefore rotates away from p, with tan φ = r² tan θ. — *derived* — [fig](figures/S1_geometry.png)
- **One number, κ = r·tan θ, controls the monitor on surviving harm.** A monitor trained on the synthetic data has correlation 1/√(1 + κ²) with harm on surviving outputs, and the curves for different misalignments collapse onto it. An aligned generator gives no gap at any safety strength. A misaligned one gives a gap even without safety training, and selective safety training amplifies it towards total. — *derived; collapse confirmed* — [fig](figures/S2_two_ingredients.png)
- **The explicitness shortcut is an output of the model.** At equal severity, surviving harm has explicitness reduced by a factor 1/(1 + κ²), while synthetic harm stays explicit however mild. No synthetic example came near the boundary. — *derived; confirmed* — [fig](figures/S3_explicitness.png)
- **What matters is where the evidence lies, not how much there is.** With prototypical examples, the set of harm directions consistent with the data stays around 100° wide and shrinks only logarithmically in n. Ladders reaching down to the boundary shrink it close to 1/n, and harmless labels add a constant factor. — *heuristic, with an exact planar law; confirmed* — [fig](figures/S4_evidence_type.png)
- **Two ways to fail.** The synthetic-trained monitor loses recall on surviving harm, towards the false-positive rate, and its precision collapses with it. A Bayes monitor on the *same* evidence cannot tell surviving harm from its mirror image, so it keeps recall by flagging both, at precision around ½ (the reflection bound). Ladder evidence gives both recall and precision. — *heuristic (exact under the reflection symmetry); confirmed* — [fig](figures/S5_failure_modes.png)
- **Robustness.** A random task (T ≠ sI) keeps the mechanism, but changes its strength a great deal from task to task. A more varied generator (small a/σ) caps the blind spot. — *empirical* — [fig](figures/S6_robustness.png)

## Takeaway for the phenomenon
Monitors trained on synthetic harm miss surviving harm because two errors compound. The generator's idea of harm is not quite the real one, and safety training, trained on the same idea, removes exactly the part the monitor can see. Surviving harm lives in the complement: less explicit and closer to the boundary. The fix has to add evidence near the boundary. Reweighting, more synthetic data, or a better scoring rule on the same data cannot locate it.

## Significance
It explains the output-side explicitness shortcut causally. It predicts that the gap depends on the generator's misalignment and prototypicality, not on safety strength alone. It gives a specific reason why explicitness ladders work: they supply boundary information. It also shows that an uncertainty-aware monitor turns a silent miss into visible false positives.

## Novelty
The individual pieces are known:
- examples near the decision boundary are the informative ones (margin-based active learning, support vectors);
- covariate shift and selection bias;
- shortcut learning (Geirhos et al. 2020).

What is likely new is the compounding mechanism: selection by safety training trained on the same prototypical data, the κ = r·tan θ law, and the two failure modes in the monitoring setting. Confidence is moderate. Worth checking: work on selection effects of red-team and synthetic safety data; on-policy vs off-policy probe data (Kirch et al.); calibration-family overfit (Pinto).

## Publishability
Not on its own. It could serve as the mechanism section of a paper whose main content is an empirical demonstration. What's missing: several prototypes (a subspace blind spot), and evidence that real safety training is selective in the assumed sense.

## Assumptions
- Harm is a single halfspace — load-bearing — with several harm directions the blind spot becomes a subspace; expected to be qualitatively similar.
- The generator is prototypical (a/σ ≫ 1) — load-bearing — varied generators cap selectivity, and with it the gap (S6).
- Safety training uses the same prototypical evidence as the monitor — load-bearing — if safety training generalises beyond p, r falls and the gap shrinks.
- Isotropic task, Gaussian outputs, known actor output law, true-FPR calibration — convenience — a random task keeps the mechanism with large task-dependent spread.

## Changes to model spec
v0 → v1: the synthetic generator changes from neutral (N(0, I) filtered for harm) to prompted (N(a·p, σ²I) filtered). The neutral model is the degenerate case θ = 0 of v1, where no systematic gap exists. Its null results for reweighting and on-policy data (`investigation_2026_09_29_remedies/`) hold only in that degenerate case.

## Code changes
New `src/actmon/prompted.py`: generator, ladder, exact evidence covariance, actor, feasible arc, arc-posterior score, recall and precision at a fixed false-positive rate.

## Caveats & open issues
- The results for the fitted monitor include a random tilt towards ±q, which is of the same order as the correlation at large κ.
- The Bayes monitor uses the uniform-on-arc posterior. The small tilt that the generator's likelihood adds is ignored.

## Next steps
- **Theory:** several prototypes, where θ becomes a set of principal angles; does κ become a matrix quantity?
- **Simulation:** does putting boundary examples into *safety training* shrink the gap (lower r) or just move it? This is the either-way question.
- **Simulation:** when is the Bayes monitor's precision cost worth paying, as a function of H, α and κ?
- **Toward real experiments:**
  - **Hypothesis:** at matched human-graded severity, surviving harm is less explicit, and the gap scales with generator prototypicality.
  - **Measure:** explicitness at matched severity for synthetic vs on-policy harm, and the gap across generators of differing output variety.
