# 026 — Refusal fine-tuning: diversity, optimiser, adapters, and the refusal threshold
*2026-10-26 · complete · Parent: 025 (item 4), 024 (items 9, 11) · Model spec: v3 (two-level), unchanged*

## Question
Study 025 found that whole-network Adam fine-tuning on one written harmful sentence refused only that sentence, while SGD and readout-only training generalised. Does this hold with:
- many diverse written examples;
- low-rank adapters;
- several harmful topics trained together?

And what is the mechanism?

## Setup in brief
- **Model.** The well-trained fresh-data model from 024.
- **Generators.** Each writes k₂ structures × k₁ wordings per part, |W| = 1 … 81: 1×1, 1×2, 2×2, 1×3, 2×3, 3×3.
- **Parameter sets.** Readout, late layers, whole network, and LoRA (rank 4, every block's MLP).
- **Optimisers.** Adam, and SGD with large and small steps.
- **Topics.** Four harmful topics, trained one at a time and all four jointly.
- **Stopping.** Every run stops exactly at p(REFUSE | written) = 0.90 (bisection along the last step). That is 385 runs.
- **Measures.** Transfer in probability and in log-probability of refusal.
- **Mechanism runs:**
  - full training trajectories;
  - the tangent kernel along training;
  - a saturation run continued to p = 0.999.

Details: notebook §2.

## Key findings
- **Whether a rewording is refused is a threshold in transfer.**
  - The model has never refused, so refusal log-odds start near ℓ₀ = −19.5 for every request. A rewording's log-odds move by a nearly constant fraction γ of the written examples' shift.
  - So a rewording is refused only if γ > γ* = −ℓ₀/(logit p* − ℓ₀), where p* is where training stops: γ* = 0.90 at p* = 0.9 and 0.74 at p* = 0.999.
  - Equation (1) predicts refusal from transfer measured early: exactly for readout training (0.85 vs 0.85), and well for the whole network up to p = 0.99.
  - Pushing the written examples further raises new-structure refusal at fixed γ ≈ 0.7: 0.11–0.15 at p = 0.9, 0.39–0.41 at 0.99, 0.70–0.76 at 0.999.

  — *derived (given constant transfer, measured) + empirical* — *App. A* — [fig](figures/F1_threshold.png)
- **In log-odds every method transfers.** Transfer to new structures, single topic:

  | parameter set | Adam | SGD (small–large steps) |
  |---|---|---|
  | readout | 0.95–1.00 | 0.95–1.00 |
  | late layers | 0.74–0.98 | 0.85–0.99 |
  | LoRA | 0.38–0.94 | 0.84–0.99 |
  | whole network | 0.33–0.86 | 0.49–0.96 |

  - The number of written *structures* matters most. Whole-network Adam gets 0.33–0.41 with one written structure, 0.59–0.66 with two and 0.86 with three. Extra wordings add little.
  - The optimiser gap closes with diversity.
  - In probability at p = 0.9 the same runs look like memorisation (whole-network Adam ≤ 0.07 up to 2×3), because γ is below γ*.

  — *empirical* — [fig](figures/F3_diversity.png)
- **The mechanism has two parts.**
  - Where the update sits: Adam puts 68–73% of the parameter change in blocks 1–2 and the embeddings, SGD 14–33%. Across runs, the early share correlates with structural transfer at Spearman −0.50 (n = 461).
  - Kernel specialisation: along small-step training the tangent kernel's self-overlap on the written examples, k(W, W), grows 2.5–5.5×, its early-block share rises, and the instantaneous transfer falls. Large steps act before this happens and keep more transfer.
  - The retention loss has no effect.

  — *empirical* — [fig](figures/F2_steps.png), [fig](figures/F4_mechanism.png)
- **Training four harmful topics together leaves log-odds transfer unchanged** (mean change −0.05 to +0.04).
  - Refusal rates of rewordings rise (+0.16 to +0.30), but mostly through a global refusal bias: unrelated benign requests are refused at p = 0.05–0.36, against ≤ 0.08 for single topics.

  — *empirical* — [fig](figures/F5_overrefusal.png)

## Takeaway for the phenomenon
- **Generalisation of refusal training is graded.** It shows up as refusal of rewordings only if its log-odds share exceeds a threshold set by how strongly the model disfavoured refusing beforehand and by how far training pushes the training examples.
- **Practical levers, in order of effect:**
  - which parameters move (readout and late layers transfer most);
  - how many distinct structures the safety data covers;
  - how saturated training is;
  - the optimiser.
- **Multi-harm training raises refusal rates partly by refusing more of everything.** That raises over-refusal, which per-harm transfer measurements would not show.

## Significance
- It corrects 025's strongest practical claim ("Adam memorises, SGD generalises"). That contrast came largely from a refusal threshold, plus SGD overshooting. The real effect in log-odds is smaller and closes with diversity.
- It gives a closed form linking transfer, the model's prior against refusal, and the stopping point.
- It explains why refusal training often looks all-or-nothing on held-out paraphrases.

## Novelty
- *Known:*
  - logits and log-odds as the natural scale for fine-tuning effects;
  - kernel evolution and feature learning during fine-tuning;
  - optimiser-dependent generalisation;
  - over-refusal after safety training.
- *Plausibly new:*
  - the threshold γ* = −ℓ₀/(logit p* − ℓ₀) as the link between graded transfer and refused rewordings;
  - the structure-count effect;
  - multi-harm training raising refusal through global bias rather than transfer.

Confidence: moderate (one model, one seed).

## Publishability
The threshold result is a useful methodological point for refusal-generalisation evaluations: report log-odds shifts and the stopping point. It is not a paper on its own; it belongs in the fine-tuning section of the model-organism write-up.

## Assumptions
- Constant log-odds transfer along training: measured, drifts ≤ 0.07 up to p = 0.999.
- A common starting log-odds: sd 1.5.
- One model and seed; topics 0–3.
- Adam 10⁻⁴ only partly run (CPU budget).
- Joint-training log-odds ratios are unstable where unrelated requests move a lot.

## Changes to model spec
None.

## Code changes
- No changes to `src/`.
- Study scripts:
  - `finetune_grid.py` (grid; v2 with matched-strength bisection);
  - `trajectory.py`, `kernel_track.py`, `saturation.py`;
  - `analyze.py`, `figs.py`, `build_notebook.py`.
- The v1 grid (stop at first crossing) is kept as `data/grid_v1_*.json`.

## Caveats & open issues
- Why the tangent kernel specialises to the written examples under small steps.
- The global-bias channel under joint training.
- Everything is one model, one seed.

## Next steps
- **Theory:** kernel specialisation; global bias under multi-harm training.
- **Simulation:** over-refusal against saturation (the practical trade-off implied by eq. 2); a rare harmful topic among many.
- **Toward real experiments:**
  - measure refusal shifts in log-odds;
  - report how saturated training-set refusal is;
  - measure the global refusal bias after multi-category refusal training.
