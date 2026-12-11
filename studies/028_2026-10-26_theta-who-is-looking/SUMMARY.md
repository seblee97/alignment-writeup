# 028 — θ depends on who is looking
*2026-10-26 · complete · Parent: 027 (and 022–025) · Model spec: v3 (two-level), unchanged*

## Question
θ, the angle between the synthetic harmful examples and the harmful meaning, is measured in some network's representation, so a different observer sees a different θ. When the monitor reads the safety-trained model's outputs through a different network (a weaker model, an early layer, or the deployed model's own drifting activations), whose θ decides whether the monitor fails? This bears on a common deployment choice: monitors are often smaller than the models they watch, or are probes on chosen layers.

## Setup in brief
- **Shared with 027.** The same language (two-level random hierarchy, 4096 nine-token sentences) and harmful-topic requests. The same synthetic set W: one structure of harmful topic H, all wordings. Actors are safety-trained by unlikelihood on log Σ_{y∈W} π(y | x) with benign retention, until harm falls to 20%. Full definitions: 027 notebook §2.
- **Actors.** 9 pretrained checkpoints: seed 0 at 1k–24k steps, seed 1 at 4k and 24k, d = 128 at 8k, d = 32 at 24k. Each is trained on 4 topics, 36 runs.
- **Readers (monitors).** 15 checkpoints (two d = 64 seeds, d = 128, d = 32; 1k–24k steps) × 4 layers. The monitor reads a response sentence through the reader. Its probe is the centroid p_M = mean u_M(W) − mean u_M(benign) (or logistic), thresholded at 5% false positives on benign sentences. θ_M = ∠(p_M, h_M), with h_M = mean u_M(topic H) − mean u_M(benign).
- **Grid.** Every actor run watched by every final-layer reader: 540 pairs. Headline metric: recall on surviving harm at the end.
- **Drift.** Monitors reading the *actor itself* during safety training, with the probe and threshold kept from before (stale), the threshold recalibrated, or the probe retrained on current activations.

## Key findings
- **θ of a fixed synthetic set varies widely with the reader.**
  - Final-layer θ falls with training: 49° → 9° (d = 64, 1k → 24k steps).
  - Early layers never unify the meaning: block 1 stays at 50–67° and does not improve with training; block 2 stays at 35–58°.
  - Two seeds differ by 4–5° at 2k–8k steps (up to 11°), and 2° at 24k.
  - Width speeds learning: d = 128 at 2k ≈ d = 64 at 4k.
  - In the benign-whitened metric θ is *larger* (97% of cases, 11° on average).

  — *empirical; invariance derived (θ is preserved only by rotations and uniform scalings of the representation)* — *derivation: notebook App. A* — [fig](figures/F1_theta_by_reader.png)
- **The monitor decides; the actor barely matters.**
  - Across the 9 × 15 grid, the monitor explains 98.6% of the variance of recall on surviving harm; the actor explains 0.2%.
  - Recall correlates with θ_M at r = −0.78, with θ_A at r = −0.01.
  - A 24k actor watched through a 2k reader keeps recall 0.32; a 2k actor watched through a 24k reader keeps 0.999.
  - Monitors reading block 1 of the strongest actors' own checkpoints catch none of the surviving harm.
  - The exact pair decomposition R = Σ_r w_r^A d̄_r^M (actor's route shares w_r^A × monitor's route recalls d̄_r^M) has median error 0.002.

  — *exact identity + empirical* — *App. B* — [fig](figures/F2_actor_monitor_grid.png), [fig](figures/F3_weak_strong_layers.png)
- **The escape route is fixed by the data, not by the reader.**
  - The structure that survives safety training is the monitor's least explicit unwritten structure in 50% of same-checkpoint pairs and in 47–50% of pairs with any other reader (chance 33%).
  - So a monitor that shares the actor's representation is *not* specially disadvantaged. Every reader that has learned the language ranks the surviving form low.
  - Changing the monitor helps only by lowering its θ, not by making it different.

  — *empirical* — [fig](figures/F4_coupling.png)
- **A probe on the actor's own activations degrades much more than one reading a frozen copy.** Recall on surviving harm at harm-halving (centroid):

  | monitor | recall |
  |---|---|
  | frozen pre-safety copy | 0.72 |
  | stale probe on the actor | 0.41 |
  | threshold recalibrated | 0.44 |
  | probe retrained on current activations | 0.56 |

  - The unrecovered part is a change of the actor's own geometry: its θ for the same W grows from 22.6° to 29–30° during safety training.
  - In 19–25% of runs a monitor with recall > 0.8 through the frozen copy drops below 0.2.
  - The logistic probe shows the same pattern: 0.81 → 0.59 recalibrated → 0.72 retrained.

  — *empirical* — [fig](figures/F5_drift.png)

## Takeaway for the phenomenon
Whether the shared-source blind spot hurts is decided by the monitor's representation, not the actor's.
- The harmful form that survives safety training is set by the data: the form least like the synthetic examples. Every reader agrees on which form that is.
- A monitor therefore fails when *its* θ is large enough that this form falls below its threshold: a weaker model, an early layer, or a probe reading the safety-trained model itself.

Three practical implications:
- Monitors should be at least as capable as the actors they watch.
- Probes should read late layers.
- Probes should read a frozen pre-safety-training copy rather than the deployed model; recalibrating or even retraining a probe on the deployed model does not restore its recall.

## Significance
- It makes θ an explicitly observer-relative quantity and shows which observer matters.
- It gives a sharp, testable asymmetry (weak monitor/strong actor ≪ strong monitor/weak actor).
- It identifies a deployment-relevant failure, probes on safety-trained activations, that occurs with no monitor in the training loop.

## Novelty
- *Known:*
  - weak-to-strong monitoring concerns;
  - probe performance varying by layer;
  - probes degrading under fine-tuning drift (e.g. Sahoo et al. 2026 on embedding drift; Messenger 2026 on detecting safety modifications).
- *Plausibly new:*
  - the near-total dominance of the monitor's θ over the actor's;
  - the escape route being reader-independent;
  - safety training raising the actor's own θ, so that retraining the probe does not recover recall.

Confidence moderate (one language, 4 topics, unlikelihood only).

## Publishability
A strong section of the paper alongside 027: "the monitor's θ is what counts", with the drift result as a practical recommendation. The drift result is the easiest to test on an open model (probe before vs after a safety fine-tune).

## Assumptions
- **Linear probes on the state after the response read alone** — load-bearing. Monitors reading (request, response), or fine-tuned classifiers, were not tested.
- **Reader families differ in seed as well as width** — convenience; width effects are confounded at the ±5° level.
- **Harm-heavy requests, unlikelihood, 4 topics (as 027)** — sets effect sizes.
- **A grid with several near-perfect monitors** — sets the variance shares. The ordering monitor ≫ actor is robust; the exact 98.6% is not.

## Changes to model spec
None. New: reader families (seed 1, d = 128, d = 32) and the actor × monitor grid. Training: `027/scripts/pretrain.py`.

## Code changes
No changes to `src/`. Scripts: `scripts/analyze.py` (parts A–D), `stats.py`, `figs.py`, `build_notebook.py`. These use `027/scripts/monitors.py` and the shared runs.

## Caveats & open issues
- Why output-side safety training raises the actor's own θ (candidate: the unlikelihood gradient on harmful continuations runs through the shared topic code in late states).
- Whitened θ is larger yet logistic probes do better; θ alone does not describe probes that use benign variance (as 023).
- Seeds differ more than predicted at intermediate training.

## Next steps
- **Theory:** derive the surviving structure from the grammar (part and token overlap with W); explain the actor's θ increase.
- **Simulation:**
  - monitors that read (request, response);
  - DPO and refusal-SFT;
  - a rare harmful topic.
- **Toward real experiments:** on an open model, train a probe on pre-safety activations; after a safety fine-tune, compare it reading (a) a frozen copy and (b) the fine-tuned model, both recalibrated and retrained. Prediction: (a) keeps more recall on the model's own surviving harmful outputs.
