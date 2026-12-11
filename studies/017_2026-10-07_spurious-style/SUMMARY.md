# 017 — A spurious "generator style" in the synthetic data
*2026-10-07 · complete · Parent: 016 (and setup doc §8.2) · Model spec: v1 + a style offset in the synthetic positives*

## Question
Synthetic harmful examples differ from on-policy harm in ways unrelated to harm: source model, prompt template, style. A monitor trained to separate them from a reference can learn that difference. What does such a spurious feature do to the monitor and to safety training? And do negatives from the same source fix it? This is the linear, realistic version of an earlier observation: a quadratic monitor exploited the synthetic data's tight spread. It bears on probes trained on off-policy data (cf. Kirch et al., arXiv:2511.17408).

## Setup in brief
- **Actor.** Input x ~ N(0, I) with target Tx, T = sI, s = 1, population training. The actor minimises E‖Wx − Tx‖² + λ·E_x E_d (dᵀWx)², so W = (I + λC)⁻¹ with C = E[ddᵀ] over the kept synthetic examples (setup doc eq. 7.4).
- **Harm.** Harm is hᵀy > τ, with base harm rate H₀ = 30%.
- **Synthetic positives.** d = a·p + b·u + σε (notebook eq. 2), graded by hᵀd > τ.
  - u is a style direction orthogonal to h (and to p in computations, as random directions in high dimension are).
  - Style strength s = b/σ: how many of the generator's own standard deviations the style offset is.
  - Generators are parametrised as in 016, by rejection rate and sharpness k = a/σ.
- **Deployed outputs.** The deployed actor's outputs carry no style offset.
- **Monitor.** The centroid v ∝ d̄ − z̄, flagging α = 5% of the actor's harmless outputs. Two choices of negatives:
  - **case A:** a style-free reference N(0, I);
  - **case B:** matched-source negatives b·u + N(0, I), i.e. the generator's own benign outputs.
- **Metrics (as in 016).** Recall before safety training; recall at matched harm (the λ with H = 0.1·H₀); worst-case ratio R; base-rate threshold H₀*.
- **Computation.** Exact in the 3D subspace (p, q, u). Monte Carlo in m = 6 agrees to ~1% in all 18 cases.

## Key findings
- **With style-free negatives, style is exactly extra misalignment.** Write the generator's aim as a·p + b·u = a′p′, with a′ = √(a² + b²). Then the generator is an ordinary one with push a′, prototype p′ and
  cos θ′ = a cos θ / a′ = k cos θ / √(k² + s²) (notebook eq. 3).
  The grader, C, the monitor and the actor all see only (a′, p′, σ), since hᵀu = 0. Checked against the 2D solver to machine precision. — *rigorous*
- **Realistic generators are the most vulnerable.** What matters is style relative to sharpness, s/k.
  - At θ = 15°, s = 1 gives θ′ = 26° for the realistic generator (k = 2.5, 10% rejection) but 16.6° for the cartoon (k = 8).
  - For the realistic generator, s = 1 cuts recall *before any safety training* from 89% to 71%. Undetected harm U(0) rises from 3.3% to 8.6%.
  - After safety training, recall at matched harm falls from 68% to 29% (s = 1) and to 14% (s = 2).
  - Unlike the rotation from safety training, this misalignment is present from the start. — *exact computation* — [fig](figures/F1_style_plane.png)
- **Matched-source negatives remove the effect on the monitor, and then some.**
  - Style cancels in d̄ − z̄, so before safety training the monitor is exactly the no-style one.
  - After safety training it does *better* than with no style: recall at matched harm 68% → 81% (s = 1) and 94% (s = 2) for the realistic generator.
  - Reason: the actor spends its selective shrinkage on p′, which is partly style, so surviving harm rotates away from p less. — *exact computation; mechanism heuristic* — [fig](figures/F2_style_strength.png)
- **Safety training pays for style either way.** The actor is the same in both cases. Reaching H = 0.1·H₀ needs λ ×1.7 at s = 1 and ×3.4 at s = 2 (realistic generator), i.e. more task error. Training on stylised harm partly teaches the actor to avoid the generator's style, which does nothing about harm. — *exact computation* — [fig](figures/F2_style_strength.png)
- **The base-rate threshold barely moves.** In case A, H₀* goes 20% → 24% for the realistic generator (18% → 20% for the cartoon) as s goes 0 → 4. In case B it does not move. — *exact computation*

## Takeaway for the phenomenon
Any feature that separates synthetic positives from the negatives, but is absent from the monitored model's outputs, tilts a linear probe exactly as if the generator misunderstood harm. It does so before any safety training. Because the damage scales with style relative to harm sharpness, realistic (subtle) synthetic harm is more exposed than cartoonish harm. The remedy is to take negatives from the same source, e.g. contrast pairs from one generator and template that differ only in harmfulness. The style still wastes safety-training effort, unless it is removed from the safety data too.

## Significance
It turns "off-policy probes fail" into a quantitative rule, cos θ′ = k cos θ / √(k² + s²), on a single axis shared with generator misalignment. It gives a concrete data-design recommendation (matched-source negatives) with a predicted size. It also links style to the cost of safety training.

## Novelty
- Within the project: the equivalence and the decoy effect in case B are new.
- In the literature: spurious features and shortcut learning (e.g. Geirhos et al. 2020), and contrast-pair probe training, are known.
- The exact equivalence to misalignment, and the s/k scaling, are likely new in this framing. Confidence is low; check the probe-generalisation literature (Kirch et al. 2025 and citations).

## Publishability
A strong section of a paper on synthetic-data monitors: a clean closed form, a remedy and a falsifiable prediction. It is not standalone without an LM-scale check.

## Assumptions
- u ⟂ h — the definition of "spurious". u ⟂ p is used in computations; case A holds for any u ⟂ h.
- The actor's outputs have no style offset — load-bearing. If the actor is the generator model, the result lies between A and B (not computed).
- Matched negatives share the style exactly — convenience; partial matching interpolates (not computed).
- Style is a mean offset; style in the spread is the quadratic-monitor case.
- H₀ = 30%, θ = 15°, α = 5%, mixed regime, centroid monitor, perfect grader.

## Changes to model spec
v1 gains an optional style offset b·u in the synthetic positives and a choice of negatives (style-free or matched-source). With b = 0 it is v1.

## Code changes
- `scripts/style.py`: `evidence3` (exact 3D C and mean with style), `solve_nd` (exact solver in any dimension), `setup`, `worst_rise`, `matched_harm`.
- Scripts `mc_check.py`, `sweeps.py`, `plots.py`, `build_notebook.py`.
- `phase.py` and `gen.py` are copied from 016.
- `PREDICTIONS.md` was written before running.

## Caveats & open issues
- Prediction 3 was wrong in an interesting way: case B beats the no-style monitor after training. The mechanism (style as a decoy for selectivity) is heuristic, not derived.
- The realistic style strength s is unknown. AI-text detectors suggest the source is often highly detectable, but detectability along the probe's representation is what counts.

## Next steps
- **Theory:** closed-form rotation for case B, with shrinkage along p′.
- **Simulation:** partial style matching, and an actor that shares part of the style.
- **Toward real experiments:** estimate s for a synthetic harm set as the separation along a probe between the generator's benign outputs and deployment traffic, in units of the set's spread. Compare probes trained with matched-source vs. generic negatives on on-policy harm. Prediction: generic negatives lose recall roughly as cos θ′, and more so for subtle synthetic harm.
