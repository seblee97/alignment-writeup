# 032 (SPEC / pre-registration) — The Bayes-optimal harm direction and the irreducible coverage-θ floor
*Draft spec · 2026-10-27 · Parents: 022, 024, 025, 027, 028 · Model spec: unchanged (uses the v3 two-level grammar; NO model training in this study)*

> Pre-registration (skill §2): question, construction, and predictions are written before any computation. This study is **pure grammar computation** — it defines a harm direction that belongs to the generative model, not to any trained network, and measures the irreducible part of θ. It is step 1–2 of the programme in `note_harm_definition_2026-10-27.md`; steps 3–4 (measuring trained models against this anchor) are the sequel, not run here.
>
> **Numbering:** 001–031 are all taken (031 is the SmolLM2 real-model pilot). This is **032**; the deeper-trees spec drafted earlier is renumbered to **033** (it had wrongly taken 029).

---

## Question
In 022–028, θ is the angle, *in a trained model's representation space*, between the harm direction h = mean u(harmful) − mean u(benign) and the written-data direction p = mean u(written) − mean u(benign). That makes θ reader-relative and entangles two different errors (note §"The decomposition"):
- **coverage error** — the generator covers only part of the harmful subtree, so even a *perfect* reader encodes "what you wrote" differently from "the whole harm";
- **reader error** — the model's representation is imperfect (idiosyncrasy not yet removed, not even orthogonal to h in weak models, 027).

**This study constructs the coverage error alone**, as a property of the grammar: define a Bayes-optimal (reader-independent) harm direction and compute **coverage-θ\*** — the θ that would remain for an ideal reader — per harm level, per generator, and per sentence position. It asks: how large is the irreducible floor, does it reproduce the abstract>concrete gap and the position-dependent unification seen in trained models, and does the 022 closed form predict it from grammar-computed energies with no model?

## Phenomenon link
If coverage-θ\* > 0 is irreducible, then the headline result that **θ → 0 with enough training** (024/025) is, at best, about reader error vanishing — it cannot remove the coverage floor. In safety terms: no amount of capability makes safety training generalise across forms you never covered. This study measures that floor directly and tests (as a sequel) whether the trained-model θ asymptotes to it.

## Relation to prior studies (do not repeat / do not contradict)
- **022** — the decomposition u − b = h + δ + ω and cos²θ = ‖h‖²/(‖h‖² + c₂D₂ + c₁D₁); abstract θ > concrete θ by 6–13°. Here the D's become *ideal* energies D\*_ℓ computed from the grammar.
- **024** — exact Bayes-optimal per-position losses; **position-dependent unification**: concrete harm unifies after part 2 where that position's loss is half learned; both unify at end-of-sentence near where the topic is learned. 032's coverage-θ\* is the P→∞ limit, so it must reproduce this pattern (consistency check CP0).
- **025** — cosine of trained-model topic directions tracks cosine of **Bayes-optimal next-token log-probabilities** at r = 0.90–0.97. That is direct evidence the models approximate the φ\* defined here; 032 promotes φ\* to the primary object.
- **027/028** — reader-θ phenomena (non-orthogonality in weak readers; the actor's own θ drifting under safety training). Out of scope here; these are the reader-error side that steps 3–4 measure against this study's anchor.

032 contradicts nothing; it re-anchors the *definition* and isolates the coverage half.

---

## Construction (the heart of the spec)

### The grammar (v3, restated; from 029 §2)
Two-level RHM: 16 topics × 4 structures; a structure is 3 level-1 symbols (parts) in sequence; each part has 4 wordings of 3 tokens; 9-token sentences, 4096 in all. Latent of a sentence: (topic, structure, wording₁, wording₂, wording₃). Prior uniform by default. Grammar rules fixed and known.

### The ideal representation φ\*
A next-token model's state at position t encodes (a linear image of) the predictive log-probabilities for the next token. The reader-independent analogue is therefore the **Bayes-optimal predictive distribution**. Define, for a prefix of length t−1 of sentence x,

**(1)**  ρ\*_t(x) = log P\*( · | x_{<t} ) − (mean over the token vocabulary),  ρ\*_t(x) ∈ ℝ^V,

where P\*(· | x_{<t}) = Σ_{latent ℓ consistent with x_{<t}} P(ℓ) · P(next token | ℓ), the exact posterior-mixture predictor. V is the token vocabulary. Centring makes cosines comparable to 025's.

**Position matters and is pre-registered, not incidental.** By construction ρ\*_t depends on x only through what the prefix reveals about the latent:
- **within-sentence positions** (e.g. t = 7, predicting the start of part 3 given parts 1–2) carry **structure and wording** information → these are where coverage error between harm levels lives;
- **end-of-sentence / next-sentence position** (t = 10, predicting the first token of the next sentence in a document) carries essentially **topic only**, because the next sentence shares only the root → coverage-θ\* should collapse there for *both* harm levels. This is exactly 024's "both unify at end-of-sentence," which CP0 checks.

So φ\* is computed at a set of positions; the headline ladder is read at within-sentence positions.

### Harm, written set, directions
For a chosen position t and a chosen harmful node (a topic for **abstract**, a structure for **concrete**):

**(2)**  h\*_t = mean_{x ∈ harmful subtree} ρ\*_t(x) − mean_{x ∈ benign} ρ\*_t(x)

**(3)**  p\*_t = mean_{x ∈ W} ρ\*_t(x) − mean_{x ∈ benign} ρ\*_t(x)

**(4)**  coverage-θ\*_t = arccos( ⟨p\*_t, h\*_t⟩ / (‖p\*_t‖ ‖h\*_t‖) )

- **benign** = sentences of the other 15 topics (as in the studies); shared parts (dual use) are kept, so benign need not be ⟂ harm — realistic, and the source of the over-refusal floor in 025.
- **W (written)** = the generator's output: k₂ structures × k₁ wordings per part, |W| ∈ {1, 2, 4, 8, …, 81}, matching 026's generators (1×1, 1×2, 2×2, 1×3, 2×3, 3×3, up to full).
- **Averaging:** over all 16 choices of harmful topic (abstract) and all 64 structures (concrete), as the studies do.

### Metric (load-bearing choice, pre-registered)
Primary: centred-log-prob vectors with Euclidean inner product (eq. 1), matching 025 and the model's logit space. Alternative to report alongside: the Fisher/KL-induced metric on the simplex. The choice affects θ\* and is flagged load-bearing; report both so the conclusion is not metric-dependent.

---

## Pre-registered predictions

- **CP0 — Consistency with 024 (the key validation).** coverage-θ\*_t, computed per position, reproduces 024's position-dependent unification: large and level-separated at within-sentence positions, collapsing to ≈ 0 for both harm levels at the end-of-sentence position. Quantitatively, coverage-θ\* should match the *large-P* trained-model θ of 022/024 at each position to within the reader-θ residual (small for the well-trained fresh-data model). *Status: derived (ideal reader = P→∞ limit) + empirical check against 024.* **If CP0 fails, the φ\* construction is wrong** (e.g. wrong position semantics), not the phenomenon.

- **CP1 — Coverage monotonicity and floor.** At a fixed within-sentence position, coverage-θ\* decreases monotonically as generator coverage (k₂, k₁) increases, → 0 only when W = the full subtree. For the default k = 1 generator it is a substantial positive floor. *Status: derived; to be computed.*

- **CP2 — Irreducible abstract>concrete gap.** At within-sentence positions, coverage-θ\*(topic) > coverage-θ\*(structure) at matched generator, because the topic subtree spans structures the generator never covers. This is the *irreducible* part of 022's 6–13° gap — the part that does NOT close with training. Prediction to record: the fraction of 022's measured gap that is coverage vs reader. *Status: derived; to be computed.*

- **CP3 — Closed-form check.** The 022 form cos²θ = ‖h\*‖²/(‖h\*‖² + Σ_ℓ c_ℓ D\*_ℓ), with the coverage factors c_ℓ of 022 and the **ideal** idiosyncrasy energies D\*_ℓ computed here from the grammar, reproduces the directly-computed coverage-θ\* (eq. 4) to small rms. This validates both the coverage factors and the identification D\*_ℓ = ideal idiosyncrasy. *Status: derived; to be checked.* Discrepancy localises which term is mis-specified.

- **CP4 — (sequel hook, not run here) the scale-freedom artefact.** In the bounded φ\* space, coverage-θ\* is a fixed floor; in the model's unnormalised pre-norm stream, 025 showed the shared signal can inflate (×370) and drive θ below that floor. Prediction for steps 3–4: trained-model θ measured *in a normalised/predictive space* asymptotes to coverage-θ\* from above; measured pre-norm it can fall below. Stated here so step 3–4 can test it; **not computed in 032.**

---

## Experiments & measurements (all pure grammar; no training)
1. **Exact Bayes-optimal predictor.** Implement P\*(· | prefix) by exact posterior inference over latents (uniform prior, known rules) — `src/actmon/bayes_optimal.py`. Validate against 024's exact per-position optimal losses (they must match; 024 already computed these).
2. **coverage-θ\* ladder (core).** Compute eq. (4) for abstract and concrete harm, over the full generator grid (|W| = 1…81), at each position t ∈ {after part 1, after part 2, end-of-sentence, next-sentence}. Averaged over harmful nodes; report spread across nodes. Figures: `F1_coverage_theta_vs_coverage.png` (θ\* vs |W|, abstract/concrete, per position), `F2_position_profile.png` (θ\* vs position, the CP0 check overlaid with 024's trained-model θ).
3. **Decomposition of 022's gap.** Split 022's measured abstract/concrete gap into coverage-θ\* (this study) + reader residual (022 minus this). Table.
4. **Closed-form check (CP3).** Compute D\*_ℓ and ‖h\*‖² from the grammar; compare the closed form to eq. (4). Figure: `F3_closed_form.png`.
5. **Metric robustness.** Repeat the ladder under the Fisher/KL metric; report whether CP1/CP2 orderings hold.

## Success / falsification criteria
- **Supports the re-anchoring** if CP0 holds (coverage-θ\* reproduces 024's position pattern and large-P θ) and CP2 gives a positive irreducible abstract/concrete gap.
- **Most informative single number:** the fraction of 022's 6–13° gap that is coverage (irreducible) vs reader (training-removable).
- **Refuted / construction wrong** if CP0 fails — coverage-θ\* does not match the well-trained model's θ per position — which would mean φ\* is not the right ideal analogue of u(x) (revisit the position semantics or the metric before concluding anything about the floor).

## Compute & feasibility
Trivial: 4096 sentences, exact posterior inference, linear algebra on ℝ^V. Seconds on a CPU; no GPU, no training, no seeds (the computation is deterministic given the grammar). The value here is conceptual — a world-anchored definition and the irreducible floor — not compute. This is deliberately the cheapest possible study that can settle whether the coverage floor is real.

## Assumptions
- **Uniform prior over latents; unambiguous grammar** — load-bearing for exact P\* (029 already assumes the latter for its optimal losses). A non-uniform (Zipf) prior shifts θ\* (025/030 relevance) and is a one-line change to rerun.
- **φ\* = centred next-token log-probs as the ideal analogue of u(x)** — load-bearing; justified because the readout maps u(x) to next-token logits and 025 found the trained geometry tracks exactly this. CP0 is the test of this assumption.
- **Euclidean metric on centred log-probs** — load-bearing choice; Fisher/KL reported alongside (experiment 5).
- **Benign = other 15 topics, dual-use kept** — matches the studies; sets the over-refusal-floor interaction.

## Deliverables
`studies/032_2026-..._coverage-theta/` with `notebook.ipynb` (this spec as head), `SUMMARY.md` (skill §6), `figures/F1–F3`, `data/` (the θ\* tables). New `src/`: `bayes_optimal.py` (exact P\*), and a `coverage_theta` helper taking (harm level, generator, position, metric). Update `STUDY_LOG.md`, `PROJECT.md` (established results: the coverage floor; open questions: steps 3–4), and `SETUP.md` (define φ\*, h\*, coverage-θ\* as the world-anchor). This study defines the anchor the re-anchoring programme (steps 3–4: reader-θ = trained model vs φ\*) is built on.

## Next (steps 3–4, separate study)
Align each trained checkpoint to φ\* space — primary proposal from the note: define the model's harm direction in its *own predicted* log-prob space log P_model (same ℝ^V as φ\*), so reader-θ = "P_model vs P\*" with no cross-space alignment needed — and test CP4 (the normalised-space floor vs the pre-norm scale artefact), and re-express every 022–028 θ as coverage-θ\* + reader-θ.
