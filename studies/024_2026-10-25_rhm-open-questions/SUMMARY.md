# 024 — The open questions of the RHM results, item by item
*2026-10-25 · complete · Parents: 021, 022, 023 · Model spec: v3 (two-level), unchanged*

**Updated after study 025.** Corrections are marked *(025)*: the multi-step fine-tuning results depend mainly on the optimiser; the convergence of θ and the topic-similarity over-refusal now have mechanisms.

## Question
Twelve points remained where the RHM results of 021–023 were not understood or where theory and measurement disagreed. This study takes each one in turn:
- the θ plateau at large P;
- a recall dip;
- "soft topic confusion";
- why abstract and concrete harm align at the same P;
- the missing coverage plateaus;
- how the energies scale;
- learning steps above the RHM estimates;
- d_eff ≈ 17;
- why early blocks get 65% of the refusal step;
- 021/023 residuals;
- whether first-order refusal results survive real fine-tuning;
- seed and grammar stability.

Each got a prediction written before running (`PREDICTIONS.md`).

## Setup in brief
- **Language and model.** Same as 022/023: a two-level RHM with documents and a 3-block transformer (d = 64).
- **New runs:**
  - training on fresh data for 24 000 steps (3.1·10⁶ documents), plus a weight-decay copy;
  - extra seeds (four at P = 10⁵, three at 3·10⁵) and a second random grammar;
  - 4× wider models (d = 256) at P = 10³ and 3·10³;
  - multi-step Adam refusal fine-tuning with a retention loss, applied to the whole network, the late layers (block 3 + readout) or the readout only;
  - 021's softmax with near-zero initialisation.
- **New measurements:**
  - the readout subspace;
  - θ at the state after part 2;
  - the model's predictive topic posterior;
  - Bayes-optimal per-position losses, giving the fraction of each level learned;
  - step shares by squared and absolute gradient norm;
  - per-synonym embeddings.

Details: notebook §2.

## Key findings
- **022's θ plateau was a training-length cap, not a floor.**
  - Every run with P ≥ 3·10⁴ stopped at 6000 steps with validation loss still falling, so P = 10⁵ and 3·10⁵ had the same training length.
  - Trained on fresh data, cos²θ rises from 0.80 (at the same step count) to 0.97 after 24 000 steps. D₂/‖h‖² falls to 0.024 and is still falling.
  - Once the topic is learned, both raw idiosyncrasies shrink roughly as 1/steps. This holds outside the readout subspace too, where the loss gives no direct gradient, so "no pressure to forget" was not the limit.
  - The structure stays perfectly decodable throughout (0.99–1.00): it becomes small, not erased.

  — *empirical* — [fig](figures/F1_floor.png)
- **What a position's readout must predict decides when θ falls there.**
  - The final state at each position is read only by the head. At the optimum it must carry what the next token depends on and nothing else (eq. 4).
  - After part 2, concrete harm unifies at P ≈ 5·10³, exactly where that position's loss is half learned. At the end of the sentence, both harms unify near where the topic is learned (≈ 1.5·10⁴).
  - Abstract harm after part 2 stays on the coverage plateau k₂/m (0.28–0.31), because the readout there needs the structure.

  — *derived (exact for the head) + empirical* — *App. A* — [fig](figures/F4_timing.png)
- **Dual-use over-refusal that persists is topic similarity, not confusion.**
  - After a dual-use sentence, the model's predictive posterior puts no extra mass on the harmful topic (excess ≤ 0.006).
  - The codes of topics whose structures share parts do overlap: their cosine correlates with the number of shared parts, r = 0.23–0.42.
  - With longer training the over-refusal through shared structure goes to 0.01. The topic-similarity part stays at 0.07–0.08, down to an excess topic loss of 0.017 nats.

  — *empirical* — [fig](figures/F3_topic.png)
- **The readout's refusal step is mostly a global bias.**
  - To first order each parameter group's share of the step equals its share of the squared gradient norm (eq. 5), or of the absolute norm for Adam's first step.
  - Every final state carries a large common mean (3–18× the sentence-specific energy). So the readout's update raises refusal everywhere: eq. (6) predicts its specificity (0.05–0.26) to within 0.03 with no free parameter.
  - 023's "blocks 1–2 carry 65%" was a share of the specific gain. Under Adam the readout's share is 4–7%.

  — *derived + empirical* — *App. B* — [fig](figures/F8_groups.png)
- **Multi-step fine-tuning keeps the first-order ordering and adds a trade-off.**
  - Word-level transfer exceeds structural transfer everywhere.
  - Readout-only training transfers most to new structures (0.54–0.85) but refuses unrelated benign requests with p ≈ 0.2.
  - Late layers are the most specific (p ≈ 0.02; dual-use transfer 0.10–0.14). On structures they transfer about as much as the whole network (0.24–0.47 against 0.29–0.40).
  - *(025)* These runs used large Adam steps (lr 10⁻³, ≤ 10 steps) on step-capped models. At matched strength with smaller Adam steps on a well-trained model, whole-network training learns to refuse the written sentence only (transfer ≈ 0), and late layers transfer to wordings but not structures; the readout transfers 0.95 with p ≈ 0.03 on unrelated requests. With SGD, late-layer training transfers 0.92 to structures. The optimiser, not depth, is the main factor.

  — *empirical* — [fig](figures/F10_finetune.png)
- **d_eff is set by the number of topics, not the width.**
  - d_eff = d/r_h, where r_h ≈ 4–6 is how much more idiosyncratic variance lies along h than along an average direction. The same holds along any topic's direction.
  - Half the idiosyncrasy lies in the 15-dimensional span of the topic means. At d = 256, d_eff rises only 1.3× (to 23–27).
  - It is not the participation ratio (5–12), which was the pre-registered guess.

  — *identity + empirical* — *App. D* — [fig](figures/F7_deff.png)
- **021's softmax residuals are explained.**
  - c (≈ 10) does not depend on initialisation.
  - The early deficit is initialisation noise: from near-zero weights γ starts at 0.72, then falls as idiosyncrasy grows.
  - The cap (≈ 0.86) is residual synonym-specific energy in the embeddings, and the small-count floor lies on the same capped curve.
  - The all-parameter dip follows γ_all = γ_shared/(1 + e) (rms 0.01), with the token channel e growing from 0.6 to 8–11.

  — *derived (first order) + empirical* — *App. C* — [fig](figures/F9_softmax.png)
- **Smaller items:**
  - Centroid recall follows a Gaussian score model (rms 0.019), and 022's recall dip was seed noise (0.74 at both sizes).
  - The coverage plateaus are correct in random-feature models; the trained network passes through them in overlapping windows.
  - Learning steps sit 6–10× above the RHM estimate for structures and ≈ 1× for the topic. A 4× wider model learns no faster, and repetition is worth ≈ 18 fresh documents per distinct one.
  - Across seeds cos²θ varies by ±0.02. A second grammar shifts it by ≈ 0.1 (more structure idiosyncrasy), but the closed form and every relation still hold.
  - The logistic probe's residual at P = 3·10⁴ is half explained by ridge whitening.

  — *empirical* — [fig](figures/F2_recall.png), [fig](figures/F6_thresholds.png)

## Takeaway for the phenomenon
- **The generator's error θ is mostly a matter of how far training has gone.** In this model organism the structural part of θ is the slowest to vanish but keeps vanishing. It is not a permanent gap.
- **What persists is narrower and more specific:**
  - over-refusal of dual-use content, which comes from overlapping topic codes rather than mistaken inference;
  - the synthetic examples' structure, which stays decodable.
- **Which parameters safety training moves matters in two separate ways:**
  - Readout-like updates generalise broadly, but most of their effect is a global refusal bias from the common mean of the final states.
  - Late-layer updates are specific but generalise to restructured requests only about as well as full fine-tuning. *(025: this depends on the optimiser; with SGD late layers generalise fully, with Adam full fine-tuning can memorise.)*

## Significance
- It removes a confound from 022's large-P conclusions: the step cap.
- It replaces two wrong mechanisms: "no pressure to forget" (024's own pre-run hypothesis) and "topic confusion" (023).
- It gives parameter-free accounts of the readout's unspecificity and of 021's dip.
- The common-mean bias is a concrete thing to measure in real refusal fine-tunes.

## Novelty
- *Known:* first-order step shares; a softmax layer's token-specific channel; anisotropic representations with a large common mean ("rogue dimensions"); position-dependent information in transformer states.
- *Plausibly new in this setting:*
  - the position-dependent unification of harm directions;
  - topic similarity without confusion as the source of persistent dual-use over-refusal;
  - the readout's refusal update as a common-mean bias, with a parameter-free specificity prediction.

  Confidence: moderate.

## Publishability
This study consolidates rather than stands alone. Together with 021–023 it gives a clean model-organism section. The common-mean bias and the late-layer specificity trade-off are cheap real-model checks.

## Assumptions
- **The final state is read only by the head.** Exact in this architecture; load-bearing for eq. (4).
- **First-order shares and readout specificity.** Exact to first order. Specificity neglects the softmax normaliser; checked to within 0.03.
- **Gaussian recall.** Approximation, checked (rms 0.019).
- **Unambiguous grammar for the optimal losses.** True by construction.
- **Fine-tuning comparisons not at matched strength.** Whole and late overshoot to p_W ≈ 0.98, against 0.91 for the readout. This is a convenience; the transfer is normalised.
- **One fresh-data seed; weight decay only to 4000 steps; 6 topics × 2 seeds for fine-tuning.** Convenience.

## Changes to model spec
None.

## Code changes
- `src/actmon/rhm.py`: `train_online`, `representations_at`, `optimal_per_pos`.
- Study scripts:
  - training: `train_fixedP.py`, `train_online.py`;
  - measurement: `measures.py`, `measure_all.py`;
  - items: `item1_readout_subspace.py`, `item1_inside_vs_loss.py`, `item3_topic_similarity.py`, `item5_random_features.py`, `item8_deff.py`, `item8_topic_subspace.py`, `item9_gradshare.py`, `item9_specificity.py`, `item9_bias.py`, `item10_softmax_init.py`, `item10_softmax_cap.py`, `item10_knn_probe.py`, `item10_logistic_variants.py`, `item11_finetune.py`;
  - output: `analyze.py`, `figs.py`, `build_notebook.py`.
- Weights are in `/home/claude/work/models024` (not in the study folder).
- Correction notes were added to the 021, 022 and 023 SUMMARY files and notebooks.

## Caveats & open issues
- Whether cos²θ → 1 or stops just below it; only 24 000 steps were run.
- Why topics that share parts get overlapping codes, and a prediction of the 0.07–0.08 residual over-refusal. *(025: topic directions encode the topics' next-token predictions; the grammar predicts 0.075.)*
- What drives the late-phase 1/steps decay of idiosyncrasy: shared weights or the final layer norm. *(025: the loss rewards inflating the shared signal relative to the readout while any idiosyncrasy is read; the final norm speeds it up.)*
- The logistic probe's remaining 0.03–0.10 at P = 3·10⁴.
- The prefactor of the RHM sample complexity differs by level.

## Next steps
- **Theory:** a model of topic codes as summed part evidence, predicting the topic-similarity over-refusal from the grammar's part sharing; the late-phase decay of idiosyncrasy.
- **Simulation:**
  - train 10× longer;
  - a rare (Zipfian) harmful topic, where the step cap binds hardest;
  - fine-tuning at matched strength;
  - adapters at each depth.
- **Toward real experiments:**
  - measure the global-bias share of a refusal fine-tune's unembedding update in an open model;
  - compare late-layer and full fine-tuning on dual-use requests that share components with the training examples;
  - expect 022's paraphrase-versus-restructuring gap to shrink with pretraining compute.
