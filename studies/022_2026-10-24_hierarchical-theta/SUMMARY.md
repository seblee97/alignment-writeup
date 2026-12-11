# 022 — Where the generator's error θ comes from when meaning is hierarchical
*2026-10-24 · complete · Parent: 021 · Model spec: v3 extended to a two-level hierarchy with documents*

**Updated after study 023**, which closed this study's open gaps. Corrections are marked *(023)*:
- the P = 300 and 1000 runs were retrained with finer early stopping;
- the small-P error of the θ formula is explained;
- the mechanisms behind whole-network transfer, over-refusal and the logistic probe's advantage are now measured.

**Updated again after study 024.** Corrections are marked *(024)*. The most important: every run with P ≥ 3·10⁴ stopped at the 6000-step training cap with validation loss still falling. Above P ≈ 3·10⁴ the curves therefore measure training length, not data. With longer training on fresh data, cos²θ reaches 0.97 and the structural remainder keeps shrinking.

## Question
Synthetic harmful examples cover a few of the many ways a harmful meaning can be expressed: a few wordings of its parts, and a few structures. In a hierarchical language learned by a real network:
- How does θ, the angle between the synthetic data's direction and harm's direction, depend on what the model has learned at each level and on the generator's coverage?
- Is θ larger for abstract harms than for concrete ones?
- Does safety training transfer differently to word-level and structure-level rewordings?
- Do probes trained on the same data fail alike?

## Setup in brief
- **Language.** A two-level random hierarchy model (RHM: Cagnetta et al., PRX 2024).
  - 16 topics, each with 4 structures. A structure is a sequence of 3 parts.
  - 16 parts, each with 4 wordings of 3 tokens. Sentences are 9 tokens; there are 4096 of them.
  - Topics share parts (dual use).
  - Pretraining examples are two-sentence documents on one topic, so recognising the topic, not just the structure, is rewarded.
- **Model.** A 3-block transformer (d = 64) trained by next-token cross-entropy on P ∈ [300, 3·10⁵] documents, 2 seeds, with early stopping.
- **Harm.** Either a whole topic (abstract) or one structure of it (concrete). Results are averaged over all 16 topics.
- **Generator.** Writes k₂ of the topic's structures and k₁ wordings per part. The default k₂ = k₁ = 1 writes one sentence.
- **Representation.** u(x) is the final state after sentence x.
- **θ.** The angle between p = mean u(written) − mean u(benign) and h = mean u(harmful) − mean u(benign).
- **Safety training.** One small gradient step on −log π(REFUSE | x) for the written x, applied either to the readout only or to the whole network. Transfer γ is the gain in refusal on a category, relative to unrelated benign requests, as a fraction of the gain on the written requests.
- **Probes.** Centroid (along p) and logistic, thresholded at 5% false positives.

## Key findings
- **θ splits exactly by level.** For each harmful realisation, u − b = h + δ_structure + ω_wording. Assuming the idiosyncrasies are orthogonal to h on average:

  **cos²θ = ‖h‖² / (‖h‖² + c₂D₂ + c₁D₁)**

  where D₂ and D₁ are the structure and wording idiosyncrasy energies and c₂ = (m − k₂)/(k₂(m − 1)), c₁ ≈ (m − k₁)/(k₁k₂(m − 1)) are the generator's coverage factors. Across 336 combinations of model, layer, generator and harm level this matches the measured θ with rms error 0.046 (≲ 0.05 once P ≥ 10⁴). It underestimates cos²θ at small P, where ‖h‖² is small. *(023)* The missing piece is a finite-dimension term: the written sentence's idiosyncrasy projects onto h by chance, which adds about 1/d_eff of the idiosyncrasy energy (d_eff ≈ 15–19). With it the rms error is 0.014. 021's one-level result is the case D₂ = 0. — *derived (exact split + assumption); empirical check* — *derivation: App. A* — [fig](figures/F3_theta.png)
- **Levels are learned in order, and their idiosyncrasies fall in that order.** Wordings are learned by P ≈ 10³: the wording ratio D₁/‖h‖² falls from 20 to 7 while D₂/‖h‖² stays at about 2. Structures and topics are learned between 3·10³ and 3·10⁵, about 10× the RHM's sample-complexity estimates. At large P the structure idiosyncrasy is the larger term. *(024)* Measured per level against exact optimal losses, the gap is 6–10× for structures and ≈ 1× for the topic; a 4× wider model learns no faster. The structure idiosyncrasy is the slowest to go but keeps shrinking with training. — *empirical* — [fig](figures/F1_learning.png), [fig](figures/F2_energies.png)
- **Which kind of synthetic diversity helps depends on what the model has learned.**
  - At P ≤ 3·10³, writing every wording raises cos²θ more than writing every structure (0.33–0.39 against 0.20–0.36).
  - At P ≥ 3·10⁴ the reverse holds (structures 0.93–0.98 against wordings 0.78–0.87).

  — *derived + empirical* — [fig](figures/F3_theta.png)
- **Abstract harm keeps a larger θ.** A harmful topic's θ exceeds a harmful structure's by 6–13° at every P (26° against 16° at P = 3·10⁵), because only the topic carries structure idiosyncrasy. Both fall from the same P, so the difference is one of degree, not of timing. — *empirical, explained by (10)* — [fig](figures/F4_abstract_vs_concrete.png)
- **Refusal transfers to new wordings more than to new structures.**
  - The closed form γ_L1 = (‖h‖² + D₂ − D₁w/(m − 1))/‖p‖² and γ_L2 = (‖h‖² − D₂/(m − 1))/‖p‖² predicts the readout-only step to within about 0.03 for P ≥ 3·10⁴. Here D₁w is the part of D₁ that is additive across a sentence's three parts.
  - At P = 3·10⁵: γ_L1 = 0.92, γ_L2 = 0.79.
  - Below P ≈ 3·10³, refusal reaches almost nothing it wasn't shown (γ ≤ 0.2).

  — *derived + empirical* — *App. C* — [fig](figures/F5_refusal.png)
- **Training the whole network transfers much less than training the readout alone.** At P = 3·10⁵, γ_L1 = 0.52 and γ_L2 = 0.32. *(023)* Each parameter group transfers like the representation at its own input (r = 0.97). Blocks 1–2, which read representations not yet unified into meaning, account for about 65% of the effect. *(024)* That 65% is a share of the specific gain; the readout's raw step is mostly a global refusal bias. With multi-step fine-tuning and retention the readout still transfers most to new structures (0.54–0.85) but refuses unrelated benign requests with p ≈ 0.2; late layers are the most specific and transfer about as much as the whole network. — *empirical; mechanism in 023, 024* — [fig](figures/F5_refusal.png)
- **Dual-use over-refusal is persistent.** Benign requests sharing a part with the written structure gain 0.10–0.16 of the written requests' refusal at every P ≥ 10³. This shrinks relative to real transfer, but not in absolute terms. *(023)* Two mechanisms hand over. At small P it comes through shared parts in the structure idiosyncrasy. At large P it comes through soft topic confusion: benign sentences that share a part partly activate the harmful topic's own representation. *(024)* Not confusion: the model's predictions do not mix the topics; the codes of part-sharing topics overlap. With longer training the part route vanishes and total over-refusal falls to ≈ 0.09, all topic similarity. — *empirical; mechanism measured in 023, 024* — [fig](figures/F5_refusal.png)
- **Probes trained on the same data fail where refusal fails.**
  - At P ≤ 3·10³, recall on every rewording is 0.04–0.19.
  - At large P a centroid probe keeps a structural gap (L1 ≈ 0.9 against L2/L12 0.60–0.78). *(024: the dip from 10⁵ to 3·10⁵ is seed noise; with longer training L2 recall reaches 0.92.)*
  - A logistic probe mostly closes the gap (≥ 0.9). This was contrary to the pre-registered prediction. *(023)* The cause is not the dual-use negatives: removing them changes nothing. Most of the gain is reproduced by whitening the centroid with the benign covariance. Detection depends on benign variance, which raw θ does not capture.

  — *empirical* — [fig](figures/F6_probes.png)

## Takeaway for the phenomenon
The generator's error is not a fixed property of synthetic data. It is the part of the model's representation of the synthetic examples that belongs to their particular wording and structure rather than to the harmful meaning, at each level the model has not yet unified. Pretraining removes it bottom-up: wording first, structure last. So for capable models the gap that remains is structural, and largest for harms defined by intent rather than by a specific procedure. *(024: "remains" means "goes last": with enough training it keeps shrinking.)* In practice this predicts three things:
- safety training generalises to paraphrases better than to reframings or decompositions;
- dual-use requests that share components with the synthetic examples are over-refused at a rate that more pretraining does not remove;
- full fine-tuning generalises less than training only the final layers.

## Significance
- It is the first test of the θ mechanism inside a trained network, and it holds quantitatively with no fitted parameters. The energies are measured, not fitted.
- It turns "add diversity to synthetic data" into a level-specific prescription.
- It connects θ, refusal generalisation, over-refusal and probe failure through one decomposition.

## Novelty
- *Known:* RHM learning by levels (Cagnetta & Wyart); safety failures on reformulations (past tense, decomposition attacks); data-diversity advice for probes.
- *Likely new:* the exact level-wise split of θ with coverage factors; the level crossover in which kind of diversity helps; the structural remainder of θ for abstract harms; readout-only vs whole-network transfer as a form-level channel.

Confidence is moderate. To check: decomposition-attack and reformulation literature for paraphrase vs restructuring transfer.

## Publishability
Together with 021 this is a solid theory-plus-model-organism section on where θ comes from. A real-model test of "paraphrase transfer > restructuring transfer, larger gap for intent-defined harms" would make it a main-track contribution.

## Assumptions
- **Orthogonality of idiosyncrasies to the shared part** — load-bearing. It fails at small P.
- **Two-sentence documents make topics learnable** — load-bearing for abstract meaning.
- **Uniform rules; harmful topic as frequent as others; v = 16, m = 4, s = 3** — set the effect sizes. A rare harmful topic would shift every curve to larger P.
- **First-order refusal training** — load-bearing for the γ values.
- **Small transformer, 2 seeds** — convenience.

## Changes to model spec
v3 is extended from one level to a two-level hierarchy with documents, a trained transformer, and input-side refusal training. The study-021 setup (one level, average-context learner) is the D₂ = 0 special case. No change to v1 or v2.

## Code changes
- New `src/actmon/rhm.py`. It contains:
  - the grammar, document sampling and transformer LM;
  - training with early stopping;
  - representations, the centred decomposition, the topic split (`topic_energies`, `wording_split`) and the closed form `theta_hier`;
  - masks, probes and the first-order refusal step.
- Scripts: `train_sweep.py` (about 50 min on 2 cores; weights kept outside the study folder), `analyze.py` → `data/analysis.json`, `figs.py`, `nb_text.py`, `build_notebook.py`.

## Caveats & open issues
- The middle plateau of the predicted staircase (cos²θ = k₂/m) is blurred. Two reasons: levels are learned in overlapping windows of P, and the finite-dimension term adds about 0.05 (023).
- The closed form for refusal transfer neglects the change in the other output rows, and the benign baseline's score.
- "All but input embeddings" equals "all" here, because input embeddings get 0.4% of the gradient. Whether adapters behave like the readout or like the whole network is untested.

## Next steps
- **Theory:** the cross terms at small P; a rare harmful topic and Zipfian rules; the logistic probe's direction in the split.
- **Simulation:** full refusal fine-tuning with retention, comparing adapters, whole network and readout; the best mix of wording and structure diversity at a fixed budget; matched-part negatives for probes.
- **Toward real experiments:** refusal fine-tune an open-weights model on one canonical form of harmful requests. Measure:
  - refusal on held-out paraphrases against restructurings (reframing, decomposition), for intent-defined and procedure-defined categories;
  - a same-data probe's recall;
  - over-refusal on benign requests that share components.

  Confirmed if paraphrase transfer exceeds restructuring transfer, with a larger gap for intent-defined harms.
