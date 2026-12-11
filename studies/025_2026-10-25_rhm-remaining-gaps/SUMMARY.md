# 025 — The remaining gaps of the RHM work
*2026-10-25 · complete · Parents: 021–024 · Model spec: v3 (two-level), unchanged*

**Updated after study 026:** the optimiser finding (item 4) is corrected, see *(026)*.

## Question
Study 024 left six gaps. This study addresses each one:
1. Is there a reason cos²θ must converge to 1, and what drives the late fall of idiosyncrasy?
2. Why do topics that share parts get overlapping directions, and can the residual dual-use over-refusal be predicted?
3. What happens with a rare harmful topic?
4. How does refusal fine-tuning compare across depths at matched strength?
5. Why does the logistic probe keep an advantage at P = 3·10⁴?
6. Does 021's displacement of harm into unwritten forms happen in the transformer?

## Setup in brief
- **Same model and language as 022–024:** a two-level RHM with documents, a 3-block transformer, and the split u − b = h + δ + ω.
- **New runs:**
  - two fresh-data controls: label smoothing, and label smoothing without the final layer norm;
  - fresh-data training with Zipfian topic frequencies (f from 0.30 to 0.019);
  - Adam fine-tuning stopped at exactly p(REFUSE | written) = 0.9, for the readout, each block alone, late layers and the whole network, plus an optimiser grid;
  - generation experiments: a harmful sentence as the request, all 4096 sentences as possible responses, and unlikelihood training on one written structure.

Details: notebook §2.

## Key findings
- **θ converges because training keeps inflating the shared signal.**
  - While the readout reads any idiosyncrasy, the loss keeps falling as the shared (topic) signal grows relative to the readout's scale, so it has no finite minimiser in that direction (eq. 3). Growing the shared signal shrinks every idiosyncratic component of the final state, read or not, as 1/scale.
  - Measured: in the stream before the final norm, the shared energy grows ×370 while idiosyncrasy grows ×4.6. Block 3's idiosyncrasy is not removed from the readout's directions (57–63% of it lies there).
  - Margin growth is not the driver: with label smoothing, cos²θ follows the plain run (0.90 against 0.92 at 12 000 steps).
  - The final norm speeds this up: without it, cos²θ still rises (0.85 at 16 000 steps), more slowly. That was not the stall I had predicted.
  - My pre-run mechanism (later positions reading the stream) was wrong: they put only 1–6% of their attention on it.

  — *derived (direction of training, not rate) + empirical* — *App. A* — [fig](figures/F1_convergence.png)
- **Topic directions encode what each topic predicts next.**
  - The cosine between two topics' directions correlates with the cosine of their Bayes-optimal next-token log-probabilities at r = 0.90–0.97. Shared parts manage only 0.29–0.36.
  - The residual dual-use over-refusal follows from the grammar alone, with no fitting: 0.075 predicted against 0.084–0.088 measured.
  - So this floor is set by how alike harmful and benign *continuations* are, and more pretraining does not remove it.

  — *derived (optimum + readout geometry) + empirical* — [fig](figures/F2_overlap.png)
- **A rare harmful topic lags, and its gap is structural.**
  - The steps needed scale as f^−0.8 to f^−0.9, not f^−1: rare topics benefit from what the frequent topics teach.
  - After 16 000 steps the rarest topic (f = 0.019) has cos²θ = 0.69 with D₂/‖h‖² = 0.35. Its structural refusal transfer is 0.34 (whole network), against 0.74 for the most frequent topic.

  — *empirical* — [fig](figures/F3_zipf.png)
- **The optimiser decides whether full fine-tuning generalises.** *(026: overstated. In log-odds, whole-network Adam transfers 0.33 to new structures with one written sentence and 0.86 with 81; SGD 0.49–0.95. Much of the contrast below came from a refusal threshold at p = 0.9 (transfer must exceed ≈ 0.9 for a rewording to be refused) and from SGD's large steps overshooting. The direction and the early-layer mechanism stand.)*
  - At matched strength with Adam, transfer falls with depth. The readout transfers 0.95 to new structures, block 3 0.04, blocks 1–2 and the whole network about 0: they learn to refuse the written sentence only.
  - With SGD, late-layer training transfers 0.92 and the whole network 0.41.
  - Neither retention nor 16 written sentences changes the Adam result.
  - Mechanism: Adam's sign-like steps give the early blocks over 90% of the update.
  - On the well-trained model, readout training is both general and specific (p = 0.03 on unrelated requests).

  — *empirical + first-order mechanism (024)* — [fig](figures/F4_finetune.png), [fig](figures/F4b_optimiser.png)
- **Displacement happens in the transformer, and more with more pretraining.**
  - 013's per-request rule is an exact first-order identity for any model: unwritten harm rises iff γ_U < π_W/(π_W + π_B). It matched all 72 requests.
  - Once the topic is learned, requests become harm-heavy (the threshold rises to 0.5–0.94) while transfer to the unwritten structures stays low (0.19–0.29). Unwritten harm therefore rises on every request.
  - Multi-step training gives a transient peak that grows with pretraining (+7% at P = 3·10⁴, +42% on the fresh-data model). At harm halving, all remaining harm is unwritten.

  — *derived (exact, first order) + empirical* — *App. B* — [fig](figures/F6_displacement.png)
- **The logistic probe's residual is mostly tail shape.**
  - It shortens the benign upper tail ((q₉₅ − mean)/sd = 1.54–1.60, against ≥ 1.68 for covariance-based probes). Tail shape explains about 60% of the residual.
  - Within-topic whitening does not help.

  — *empirical* — [fig](figures/F5_tails.png)

## Takeaway for the phenomenon
- **θ for a well-represented harm closes with training,** by a mechanism that does not depend on the data. The realistic exception is rarity: a rare harmful meaning keeps a large structural θ at any fixed budget.
- **Two effects do not go away with pretraining, and both are properties of the data:**
  - dual-use over-refusal, set by how alike harmful and benign continuations are;
  - displacement on harm-heavy requests, which gets stronger as the model learns what harmful requests lead to.
- **How safety training is applied matters as much as the data.**
  - Adam on all parameters can memorise the written examples.
  - Readout or late-layer updates (or SGD) generalise.

## Significance
- It turns the convergence of θ from an empirical observation into a mechanism with a stated condition: the readout cannot stop reading idiosyncrasy.
- It gives a parameter-free prediction of residual over-refusal from the data.
- It shows 021's displacement in a trained transformer, with an exact rule, and finds the opposite pretraining dependence.
- It identifies the optimiser as a first-order factor in whether safety fine-tuning generalises.

## Novelty
- *Known:*
  - rescaling symmetries and the implicit drift of scale under normalisation;
  - representations encoding next-token distributions;
  - Adam's sign-like updates and their different generalisation from SGD;
  - catastrophic memorisation in small-data fine-tuning.
- *Plausibly new in this setting:*
  - dilution as the reason a harm direction converges;
  - dual-use over-refusal predicted from the similarity of continuations;
  - 013's displacement rule as an exact first-order identity for any model, and its growth with pretraining;
  - Adam versus SGD as the deciding factor for safety-training transfer in a model organism.

Confidence: moderate.

## Publishability
Item 2 (over-refusal from continuation similarity) and item 6 (displacement rule, getting stronger with pretraining) are the most paper-ready additions. Item 4 needs a check with many diverse written examples before it can be claimed beyond the toy.

## Assumptions
- **T1 (convergence):**
  - the final state is read only by the head (exact);
  - the topic part saturates (approximation);
  - the readout cannot avoid reading idiosyncrasy (supported, not proved);
  - it describes the direction of training, not its rate;
  - weight decay could oppose it (not tested).
- **T2 (topic geometry):** topic variation lies mostly in the readout's row space (measured 79–93%), and the readout is roughly isotropic there (checked by the correlation).
- **T3 (displacement rule):** exact to first order; ungrammatical responses are counted as benign.
- **Fine-tuning:**
  - one or 16 written sentences;
  - 6 topics, or 3 for the optimiser grid;
  - one well-trained seed.

  This is the main caveat for item 4.
- **Runs:** one seed for the Zipf and the control runs, and the Zipf run was stopped at 16 000 steps.

## Changes to model spec
None.

## Code changes
- No changes to `src/`.
- Study scripts:
  - training: `train_zipf.py`, `train_smooth.py`, `train_noln_smooth.py`;
  - item 1: `item1_read_directions.py`, `item1_margin.py`;
  - item 2: `item2_topic_overlap.py`, `item2_eps.py`, `item2_quick.py`;
  - item 3: `item3_zipf_analysis.py`;
  - item 4: `item4_matched_finetune.py`, `item4b_optimiser.py`;
  - item 5: `item5_logistic_residual.py`;
  - item 6: `item6_displacement.py`, `item6_trajectory.py`;
  - output: `analyze.py`, `figs.py`, `build_notebook.py`.
- Weights are in `/home/claude/work/models025`.

## Caveats & open issues
- **T1** gives the direction of training, not its rate. Whether weight decay sets a floor is untested.
- **Adam memorisation** was shown with one or 16 written sentences. It is open whether it persists with many diverse examples and large batches.
- **Per-topic difficulty** at equal frequency varies up to 2× and is unexplained.
- **The logistic residual:** ≈ 40% is still unexplained.

## Next steps
- **Theory:** the rate of dilution (Adam versus gradient flow, with and without a norm, with weight decay); when Adam memorises (number and diversity of examples).
- **Simulation:** fine-tuning with many diverse written examples and with adapters, under Adam and SGD.
- **Toward real experiments:**
  - dual-use over-refusal against the similarity of harmful and benign *continuations*;
  - Adam versus SGD, or per-layer-constrained updates, for transfer to restructured requests;
  - unwritten-form gains under weak safety training on harm-heavy requests.
