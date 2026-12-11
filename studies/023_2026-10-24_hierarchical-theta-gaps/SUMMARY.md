# 023 — Closing the open gaps of studies 021 and 022
*2026-10-24 · complete · Parent: 022 (and 021) · Model spec: v3 (two-level), unchanged*

**Updated after study 024.** Corrections are marked *(024)*:
- "soft topic confusion" is topic *similarity*;
- the 65% share of blocks 1–2 is a share of the specific gain, and the readout's raw step is mostly a global refusal bias;
- d_eff counts excess variance along topic directions, not dimensions;
- the late-layer implication holds for specificity, not clearly for structural transfer;
- the softmax's open points are explained.

## Question
Before extending the hierarchical θ work, explain, or flag as open, every unexplained observation left by studies 021 and 022:
- the θ formula failing at small pretraining sizes, and the height of the small-P plateau;
- an anomaly in refusal transfer at P = 3000;
- why whole-network refusal training transfers far less than readout-only training;
- why over-refusal of dual-use requests stays flat;
- why a logistic probe beats the centroid probe;
- overfitted P = 300 runs;
- 021's gradient-trained softmax needing c ≈ 7× the predicted data.

## Setup in brief
Same language, models and measurements as 022:
- **Language.** A two-level random hierarchy (16 topics × 4 structures × 3 parts × 4 wordings), pretrained as two-sentence documents.
- **Model.** A 3-block transformer, P ∈ [300, 3·10⁵], 2 seeds.
- **Representations.** u(x) is the final state after sentence x. b is the benign mean, and h and p are the harmful and written centroids relative to b. Each harmful representation splits as u − b = h + δ_structure + ω_wording.
- **Refusal training.** One small first-order step on −log π(REFUSE | written). The transfer γ_cat is relative to unrelated benign requests.

New in this study:
- cos²θ averaged over all possible one-sentence generators;
- the refusal step split by parameter group;
- the over-refusal score split into its overlaps with h, δ and ω, with h split further into the topic beyond its parts and the topic's parts;
- a centroid probe whitened by the benign covariance, and a logistic probe trained without dual-use negatives;
- for 021's bilinear softmax: training length and weight decay varied, comparison with an average-context learner in the same hidden space, and tracking during training.

Details: notebook §2.

## Key findings
- **The θ formula's small-P error is a finite-dimension term.** A random written sentence's idiosyncrasy z projects onto h by chance:

  𝔼cos²θ ≈ (‖h‖² + E_z/d_eff)/(‖h‖² + E_z), with d_eff = E_z‖h‖²/Var(zᵀh)

  Here E_z is the idiosyncrasy energy of what the generator wrote, and d_eff ≈ 15–19 is the number of dimensions it effectively spreads over. *(024: more precisely d_eff = d/r_h, where r_h ≈ 4 is how much more idiosyncratic variance lies along h than along an average direction. It is set by the 15-dimensional topic span, not the width.)* With this term the formula matches the generator-averaged cos²θ at every P, with rms error 0.014 (was 0.035) over all models, layers and both harm levels. The small-P plateau ≈ 0.11–0.14 is the coverage term (0.05–0.10) plus a floor of about 1/d_eff (≈ 0.05). Shared tokens are not needed, so that hypothesis was wrong. — *derived (second order) + empirical* — *App. A* — [fig](figures/F1_theta_correction.png)
- **The P = 3000 anomaly is noise.** γ_L1 − γ_L2 = −0.05 ± 0.06 across topics at P ≤ 3·10³, against +0.10 to +0.14 ± 0.03–0.04 from 10⁴ on. The representation kernel reproduces each value. — *empirical*
- **Whole-network refusal training transfers less because most of its effect sits in early layers that generalise like their inputs.**
  - To first order the step is a sum over parameter groups, so γ_all is a weighted average of the groups' γ.
  - For a linear map, the gradient kernel factorises into input overlap times back-propagated overlap. Each group's transfer matches the representation-kernel prediction at its own input (r = 0.97).
  - Blocks 1–2 read representations that are not yet unified (transfer 0.16/0.09 and 0.53/0.18 for L1/L2 at P = 3·10⁵). They carry about 65% of the effect.
  - The readout transfers 0.92/0.79 but carries only 13–19%.
  - *(024)* These shares are of the gain beyond unrelated benign requests. Each group's raw share is its share of the squared gradient norm (readout 0.33–0.65). The readout's raw step is mostly a global refusal bias, because all final states share a large common mean; this predicts its specificity (0.05–0.26) with no free parameter. Under Adam's first step the readout gets only 4–7%.

  — *derived (factorisation) + empirical* — *App. B* — [fig](figures/F2_groups.png), [fig](figures/F3_group_vs_input_kernel.png)
- **Over-refusal stays flat (≈ 0.15 from P = 10⁴) because two mechanisms hand over.**
  - At small P it comes through shared parts, mainly the written structure's idiosyncrasy (0.055–0.073).
  - At large P it comes through soft topic confusion: benign sentences sharing a part with the harmful topic partly activate the topic's own representation, beyond their parts (0.001 at P = 3·10³ → 0.077 at 3·10⁵).
  - 022's account (parts only, shrinking with pretraining) was incomplete.
  - *(024)* "Confusion" is the wrong word. After a dual-use sentence the model's predictive posterior puts no extra mass on the harmful topic (excess ≤ 0.006). The overlap is in the codes: topics whose structures share parts get similar codes. With longer training the part route goes to ≈ 0.01 and this topic-similarity route stays at 0.07–0.08.

  — *empirical (exact linear split)* — [fig](figures/F4_overrefusal.png)
- **The logistic probe's advantage comes from benign variance, not dual-use negatives.**
  - Training without dual-use negatives leaves its recall unchanged.
  - Whitening the centroid by the benign covariance recovers most of the gap at P ≥ 10⁵ (structural rewordings: 0.87–0.88 against centroid 0.76–0.82 and logistic 0.90–0.93).
  - A residual at P = 3·10⁴ is open.
  - So θ governs the centroid probe and readout refusal, not probes that account for benign variance.

  — *empirical* — [fig](figures/F5_probes.png)
- **P = 300 overfitting came from coarse early stopping.** Retrained with evaluations every 25 steps, the validation loss falls from 2.6 to 1.6, while θ is unchanged. 022 has been updated. — *empirical*
- **021's c ≈ 7 comes from the softmax learner, not its hidden space.**
  - An average-context learner in the same space gives c ≈ 0.6; the softmax gives c ≈ 10.
  - The mechanism: once the meaning is learned, the expected gradient on a synonym's embedding is N_c f_j(h̄_j − h̄_c). The meaning direction cancels, so only idiosyncrasy grows. At N_H = 64 the idiosyncratic-to-meaning ratio goes from 0.41 to 0.71 and γ from 0.35 to 0.16 over training. Strong weight decay raises c to 15 by eroding the unreplenished meaning part.
  - Still open: γ is already low after 10 steps; c varies only 5–8 with training length; 021's floor and cap. *(024: the low early γ is initialisation noise; c does not depend on initialisation; the cap is residual synonym-specific energy in the embeddings; the floor lies on the same capped curve; the all-parameter dip is the token channel growing.)*

  — *derived (expected gradient) + empirical* — *App. C* — [fig](figures/F6_c7.png)

## Takeaway for the phenomenon
- **The θ mechanism is now quantitatively complete for this model organism.** A small chance-alignment floor sets the minimum θ before anything is learned.
- **Two points sharpen the practical picture:**
  - Whether safety training generalises to rewordings is decided layer by layer. Updates in early layers act on un-unified representations, so restricting safety fine-tuning to late layers should generalise better. This is testable. *(024: tested with multi-step fine-tuning. Late layers are the most specific but transfer to new structures about as much as the whole network; only the readout transfers much more, with a global refusal bias.)*
  - Late in pretraining, over-refusal of dual-use content comes from the model's own topic inference, which treats shared components as evidence. Broader synthetic data would not remove it. *(024: it comes from overlapping topic codes, not from inference errors.)*
- **One caution:** θ in raw coordinates does not describe probes that account for benign variance.

## Significance
- It removes the "accurate only at large P" caveat from the θ formula.
- It turns the readout-vs-whole-network difference into a mechanism with a design implication.
- It corrects two explanations in 022 (over-refusal, logistic probe) before they propagate.

## Novelty
- *Known pieces:* the chance-alignment floor of 1/d and the factorised kernel of a linear layer, both textbook.
- *Plausibly new in this setting:* the layer-wise account of safety-training generalisation; the hand-over from part-sharing to topic confusion as the source of dual-use over-refusal.
- Confidence: moderate.

## Publishability
These results strengthen 022 rather than standing alone. The layer-restricted safety training prediction is a cheap real-model test worth adding to the empirical plan.

## Assumptions
- **Second-order expansion with the mean denominator in (1)** — approximation, checked (≤ 0.03).
- **First-order additivity of parameter groups** — exact to first order.
- **Last-position input as the kernel proxy** — convenience (r = 0.97 regardless).
- **8 topics × 2 seeds for probes; 2 seeds for 021's softmax** — convenience.

## Changes to model spec
None. 022's P = 300 and 1000 runs were retrained, with finer early stopping (`022/scripts/retrain_smallP.py`), and their numbers regenerated. Correction notes were added to the 021 and 022 notebooks and SUMMARY files.

## Code changes
- No changes to `src/`.
- Study scripts: `measure.py`, `overrefusal_split.py`, `c7_test.py`, `c7_locate.py`, `c7_dynamics.py`, `figs.py`, `build_notebook.py`.
- 022: `scripts/retrain_smallP.py`.

## Caveats & open issues
- The logistic probe's residual advantage at P = 3·10⁴. *(024: half explained by whitening with a ridge of about one mean variance.)*
- Whether topic confusion vanishes when the topic is fully learned (it is 86% learned at P = 3·10⁵). *(024: no, it stays at 0.07–0.08 with the topic 96% learned.)*
- The softmax's early-training deficit in 021, and 021's γ floor and cap. *(024: explained.)*
- The RHM step positions sit ≈ 10× above the literature's estimates (an architecture constant; not pursued). *(024: 6–10× for structures, ≈ 1× for the topic; width does not change it.)*

## Next steps
- **Theory:** a model of soft topic inference (parts as evidence) that predicts the topic-confusion over-refusal.
- **Simulation:**
  - refusal training restricted to late blocks or adapters, measuring actual refusal rates with retention;
  - train to full topic learning (larger P or model) and test whether topic confusion falls.
- **Toward real experiments:** compare paraphrase and restructuring transfer of refusal fine-tuning when updates are restricted to late layers versus applied to the whole network.
