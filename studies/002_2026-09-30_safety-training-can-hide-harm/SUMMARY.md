# 002: When does safety training *increase* undetected harm?
*2026-09-30 · complete · Parent: 001 · Model spec: v1*

## Question
Safety training removes harm but blinds a monitor trained on the same synthetic data. Does it lower or raise the harm that is both produced and missed (U), and what decides which? This bears on the practice of safety training a model and then monitoring its residual harm with synthetic-trained classifiers.

## Key findings
- **The base rate of harm before training decides the sign.** To first order, d ln U/dλ = a²·e − (a² cos²θ + σ²)·S(u), where S(u) = uφ(u)/Q(u) is the tail sensitivity of the harm rate. Rare harm is a tail event and falls fast under shrinkage, so U falls. Common harm is bulk probability and barely responds, so the monitor's loss of alignment wins and U rises. The threshold is near a 15–23% base rate for θ ≲ 30°. — *derived (e ≈ 1 heuristic); confirmed by exact computation* — [fig](figures/S2_phase_diagram.png)
- **The dashboard diverges from the truth.** In the rise regime, total harm and flagged harm both fall monotonically while undetected harm rises by more than a factor of 2 before falling. — *empirical, exact* — [fig](figures/S1_harm_curves.png)
- **Misalignment matters less than expected.** It only moves the threshold. The relative rise is largest for nearly aligned generators, and the absolute rise peaks at intermediate misalignment. — *empirical* — [fig](figures/S2_phase_diagram.png)
- **The rise needs a misaligned monitor.** A Bayes monitor on the same prototypical evidence rises almost identically. A ladder-evidence monitor, or random flagging, does not. — *empirical* — [fig](figures/S3_monitors.png)
- **The base-rate threshold survives a random task** (m = 8, 20 tasks): the sign flips between 15% and 20% in every task. — *empirical* — [fig](figures/S4_random_task.png)

## Takeaway for the phenomenon
Whether safety training makes a synthetic-trained monitor's residual misses better or worse depends on how common harm was on the distribution being monitored. On high-harm traffic (e.g. adversarial prompts, where an untrained model often complies), moderate safety training can *increase* undetected harm while every visible metric improves. On low-harm traffic it helps from the start. Because the base rate is a property of the traffic, the same trained model and monitor can move in opposite directions on two different distributions.

## Significance
This is a result that could have gone either way: the model decides it, and the answer depends on a quantity (the base rate) that wasn't part of the original question. It predicts non-monotone undetected harm as a function of safety-training strength, and it warns against judging safety training by flagged-harm rates.

## Novelty
It generalises the v0 existence example (X01, harm down while undetected harm goes up) into a condition with a mechanism. The tail-sensitivity argument is elementary, and I'm not aware of it being applied to monitoring under safety training. Confidence is moderate. Worth checking: evaluation and monitoring under distribution shift, and "safety-washing" or Goodhart effects on monitor metrics.

## Publishability
It is a clean, stateable toy result, and could be a section of a paper, strongest if paired with an empirical check that undetected harm is non-monotone in safety-training strength on high-harm prompts.

## Assumptions
- The monitor is misaligned with harm — load-bearing — with an aligned monitor there is no rise.
- The threshold is set to a fixed false-positive rate on the actor's own outputs — load-bearing — a fixed threshold would change the picture.
- The base rate is measured on the distribution where safety acts — load-bearing.
- Isotropic task, plane geometry, e ≈ 1 — convenience — the random task preserves the threshold.

## Changes to model spec
None. The base rate H₀ is introduced as a control through the task scale s, which is equivalent to scaling the inputs.

## Code changes
Added `linear_monitor_exact` to `src/actmon/prompted.py`: exact H, U, recall and precision from bivariate normals. Its correlation clip was later changed to ±(1 − 10⁻⁶) for numerical safety.

## Caveats & open issues
- The rise is transient in λ; very strong safety removes surviving harm through uniform shrinkage.
- The e ≈ 1 approximation misplaces the threshold at large θ, where the rise near the threshold is small.
- *Correction from study 003:* the rise is not specific to evidence shared between safety training and the monitor.

## Next steps
- **Theory:** a closed form for e, to locate the peak.
- **Toward real experiments:**
  - **Hypothesis:** on prompts where the untrained model complies often, undetected harm rises at first with safety-training strength and then falls.
  - **Measure:** undetected harm along a sweep of safety-training strength, not just at the end.
