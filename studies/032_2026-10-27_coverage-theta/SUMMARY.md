# 032 — The Bayes-optimal harm direction and the irreducible coverage-θ floor
*2026-10-27 · complete · Parents: 022, 024, 025, 027, 028 · Model spec: v3 (two-level), unchanged — pure grammar computation, no training*

## Question
In 022–028, θ — the angle between the harm direction h and the written-data direction p — was measured in a trained network's representation space, and it shrank with training (to ≈ 10° at 24k steps, 024). That θ mixes two errors: **coverage error** (the generator writes only part of the harmful subtree, so even a perfect reader must represent "what was written" differently from "the harm") and **reader error** (the network's representation is imperfect). This study isolates the coverage error: it defines a reader-independent representation φ\* from the grammar's exact Bayes-optimal next-token prediction and computes **coverage-θ\***, the θ an ideal reader would still see, per harm level, per generator and per position in the sentence. Pre-registered in `studies/study_032_coverage_theta_spec.md` (predictions CP0–CP4).

## Setup in brief
- **Language.** The two-level RHM of 022–031, grammar seed 0: 16 topics × 4 structures (A₁, A₂, A₃) × 4 wordings per part, 9-token sentences over 16 tokens, 4096 sentences, uniform; documents are two sentences of one topic. Abstract harm = a topic (256 sentences), concrete harm = a structure (64); benign = the rest (for concrete harm including the topic's other structures, as in `rhm.concrete_masks`). A generator writes k₂ structures × k₁ wordings per part, |W| = k₂k₁³; values are averaged over all choices of which structures/wordings are written and over all harmful nodes.
- **Ideal representation.** After t tokens, P\*_t(y | x_≤t) is the exact posterior-mixture predictor of token t+1 (notebook eq. 1; counting form App. A.1); t = 9 predicts the next sentence's first token. φ\*_t(x) = centred log(P\*_t + 10⁻³) ∈ ℝ¹⁶ (eq. 2; the convention of 025); alternatives 2√P\* (Fisher–Rao) and P\* reported alongside.
- **Headline metric.** h\* = mean_harm φ\* − mean_benign φ\*, p\* = mean_W φ\* − mean_benign φ\*, coverage-θ\* = ∠(p\*, h\*) (eqs. 3–4). For k₂ = k₁ = 1 the reported cos²θ\* is the mean over single written sentences, the same quantity 024 reports for trained models, so the two are compared directly.
- **Validation.** P\* reproduces 024's exact per-position optimal losses (2.54, 1.34, 2.14, 1.35, 2.13 nats) and a 400 000-document Monte Carlo sample (binomial z-scores rms ≈ 1, no mass on forbidden tokens). App. A.

## Key findings
- **The coverage floor is level-selective by position, and exactly zero at the end of the sentence (T1, the position lemma).** φ\*_t depends on x only through the latents the next token depends on. At t = 9 the next sentence shares only the topic, so φ\* is constant on the harmful subtree, p\* = h\* and coverage-θ\* = 0 for both harm levels and every generator; after a complete part (t = 3, 6) the same holds for concrete harm. Abstract harm after a part, and both levels inside a part, have positive floors. — *rigorous* — *App. B.1* — [fig](figures/F2_position_profile.png)
- **CP0 confirmed: the trained model's θ (024) sits on the floor wherever the floor is positive and above it where it is zero.** After part 2, abstract harm: floor 58.2°, trained 56.3° at 24k steps, and the trained trajectory runs along the floor from 2000 steps on — 024's "k₂/m plateau" is this floor. Concrete harm after part 2 and both levels at the end of the sentence: floor 0°, trained 6.3°, 10.5°, 5.7° (12.8°, 25.0°, 15.5° at the step-capped P = 3·10⁵): pure reader error, still shrinking. — *empirical (comparison)* — [fig](figures/F2_position_profile.png)
- **The "θ → 0 with training" result (024/025) is not an artefact and not evidence against the floor: it was measured where the floor vanishes.** The note's conjecture that end-of-sentence θ should floor at a positive coverage-θ\* is refuted; the irreducible floor lives at within-sentence positions. — *rigorous (T1) + empirical*
- **Coverage rule: cos²θ\* ≈ k/m (T2).** At a position where the next token depends on level ℓ, with child state vectors e_r and Gram matrix G, cos²θ\*_S = (1_Sᵀ G 1)² / ((1_Sᵀ G 1_S)(1ᵀ G 1)) exactly (eq. 5), = k/m for orthogonal equal-norm children (eq. 6). Measured 0.278 / 0.488 / 0.716 at t = 6 for k₂ = 1, 2, 3 (rule 0.25 / 0.5 / 0.75); concrete harm inside parts 0.26–0.32 / 0.48–0.55 / 0.73–0.78 for k₁ = 1, 2, 3. Departures come from shared next tokens between children (worked example: single-structure cos² from 0.008 to 0.58 within one topic; sd 0.09 across topics). Consequence: only coverage of the *relevant* level helps — at structure positions 1×3 (27 sentences) is worse than 2×2 (16). — *derived (eq. 6 under orthogonality)* — *App. B.2* — [fig](figures/F1_coverage_theta_vs_coverage.png)
- **CP2 confirmed, with a correction to the spec's expectation.** The irreducible abstract > concrete gap is ≈ 58° after a complete part (concrete harm has no floor there). But 022's 6–13° gap was measured at the end of the sentence, where the floor is 0 for both: **its coverage fraction is 0** — the whole gap is reader error, which is why it closed with training (9.5° → 4.7°). — *rigorous + empirical* — [notebook §4.3]
- **CP3 confirmed: 022's closed form holds for the ideal reader with grammar-computed energies.** cos²θ = ‖h\*‖²/(‖h\*‖² + c₂D₂\* + c₁D₁\*) with 022's coverage factors: rms 0.038 over the whole grid (0.022 at part boundaries); with 023's finite-dimension term (d_eff = 5–21 here, V = 16) rms 0.022. D₁\* = 0 exactly after a part and D₂\* = D₁\* = 0 at the end, as the lemma requires; the wording energy is purely additive across parts. — *derived + computed* — *App. C* — [fig](figures/F3_closed_form.png)
- **The metric does not matter.** ε over two decades changes cos² by ≤ 0.007; the Fisher–Rao embedding by ≤ 0.03, raw probabilities by ≤ 0.05; orderings and zeros identical. — *computed* — [fig](figures/F4_metric_robustness.png)

## Takeaway for the phenomenon
Safety training and same-data monitoring that act on a *complete* harmful output face no coverage floor in this language: a capable enough reader can unify every realisation of the harm, and 027–028's "capable readers keep recall ≈ 1" is possible in principle. Anything that must act *before the harm is complete* — a monitor flagging mid-response, a refusal decided on an opening clause — faces a floor of 55–70° for a single written form whatever the reader's capability, reducible only by covering a larger fraction of the realisations at the level that prefix has revealed (cos² ≈ k/m). Capability removes reader error; only coverage removes coverage error, and which one dominates depends on *when* the decision is made.

## Significance
It re-anchors θ on a world-defined object and splits every 022–028 θ into a part training can remove and a part it cannot. It settles the note's worry: the convergence of θ is real but position-specific. It turns 024's k₂/m plateau into a derived law and gives a position-resolved prediction for where same-data monitors are structurally blind.

## Novelty
Bayes-optimal predictors on RHM-type grammars are standard (Cagnetta et al. 2024; 024/025 here). Likely new: coverage-θ\* as the reader-independent floor of the generator's error, its exact position-selectivity, and the k/m rule with the Gram-matrix correction. Confidence moderate; check the literature on "support coverage" bounds for out-of-distribution generalisation of classifiers trained on partial concept coverage.

## Publishability
A short theory section of the RHM paper ("what an ideal reader cannot fix"), with F2 as its figure. Needs the sequel (reader-θ measured in the model's own predictive space, CP4 corrected) to be complete.

## Assumptions
- φ\* = centred next-token log-probabilities as the ideal state — load-bearing; justified by 024 (final state read only by the head), 025 (r = 0.90–0.97) and CP0. It is the floor for a reader encoding only what the next token needs; a transformer's state after part 2 also carries the topic for later positions, which pushes its θ 2° *below* the floor (benign redundancy, to be separated in the sequel by measuring in predictive space).
- Uniform prior, unambiguous grammar — load-bearing for the counting form; a Zipfian prior is a one-line change.
- Metric and ε — flagged load-bearing in the spec, shown immaterial.
- One grammar (seed 0) — the zeros are grammar-independent; plateau values vary by sd ≈ 0.09 across topics and would shift comparably across grammars.
- Effect size: with m = 4 children per node, one written child gives cos² ≈ 0.25 (θ ≈ 60°); more realisations per harm make the floor larger at fixed coverage.

## Changes to model spec
None. SETUP.md gains the definitions of φ\*, h\*, p\* and coverage-θ\* (the world-anchor for the re-anchoring programme).

## Code changes
- New `src/actmon/bayes_optimal.py` (torch-free): `Grammar` (reproduces `rhm.RHM` draw for draw), `predictive` (exact P\*_t), `optimal_losses`, `features`, `coverage_theta`, `energies`, `closed_form_022`, `closed_form_023`, `check_matches_rhm`.
- Study scripts: `scripts/run.py` (≈ 45 s), `scripts/figs.py`, `scripts/build_notebook.py`. Trained-model values copied from 024's `measure_all.json` into `run.py` for the overlay.

## Caveats & open issues
- The trained model below the floor at t = 6 (0.308 vs 0.278): interpreted as redundant topic information in the state; not yet measured directly. *(034)* Measured: the excess is in the logits themselves — the network leaks the topic into the forbidden tokens' vanishing probability mass (1.8–2.4 nats between forbidden tokens the topic allows elsewhere and tokens it never uses); in the ε-smoothed or Fisher metric, which compress that mass, the trained model sits on the floor to within 0.01 at every position (034 §4.1, T1).
- Positions inside sentence 2 of a document not computed (floor 0 by T1).
- The Gram-matrix offsets from k/m are explained qualitatively (shared next tokens), not predicted per topic.

## Next steps
- **Theory:** predict a topic's cos²θ\* from the number of next tokens its structures share (eq. 5); the Zipfian-prior version.
- **Simulation (the sequel, steps 3–4 of the note):** measure every 022–028 checkpoint's h and p in its own predictive space log P_model(· | x_≤t) ∈ ℝ¹⁶ at t = 3, 6 and inside parts; test reader-θ = ∠(p_model, p\*) → 0 and trained θ ≥ coverage-θ\* in that space (CP4 corrected); monitors reading mid-response states, where the floor predicts recall loss no reader can fix.
- **Toward real experiments:** in a pretrained model, define harm and written directions in next-token log-probability space at prefixes of increasing length. Prediction: transfer of a few-form probe or refusal to unwritten forms is ≈ the fraction of forms covered at the level the prefix has revealed, independent of model size; transfer measured on the complete response improves with size.
