# 033 (SPEC / pre-registration) — Harm at many levels of abstraction in a deeper RHM
*Draft spec · 2026-10-27 · Parents: 021 (one level), 022 (two levels), 024, 025 · Proposed model spec: v4 (depth L ≥ 3)*

> This is a **pre-registration**: the question, the model-spec change, the setup, and the predictions below are written **before any run**, so the results can surprise us (skill §2). Nothing here is a result. On completion this file becomes the top of `studies/033_.../notebook.ipynb` and its `PREDICTIONS.md`; findings go in `SUMMARY.md`.

---

## Question
The current hierarchy has exactly two internal levels, so "harm" can be defined in only two places: a whole **topic** (the root — "abstract" harm) or one **structure** of it (one node below the root — "concrete" harm). Studies 021–022 showed these are the endpoints of a ladder (021 is the one-level, D₂ = 0 case; 022 adds the second level). Real harms, though, live at a *range* of abstraction: a specific exploit string is near-leaf, "a procedure for X" is mid-tree, "anything serving intent Y" is near-root.

**This study asks:** if we deepen the tree to L ≥ 3 and define harm at each internal level in turn, does the generator's error θ, its rate of closure with training, and the generalisation of refusal all vary *monotonically and predictably* with the abstraction level of the harm — as the level-wise decomposition of 022 implies they should?

## Phenomenon link
This bears directly on a safety claim the project already makes empirically but only at two points: **safety training generalises worse for more abstract, intent-defined harms** (022 key finding; conclusions §2, "what does not close with training"). The practical recommendations in `conclusions_2026_10_27.md` (evaluate monitors on the least-explicit reformulation; expect paraphrase transfer ≫ restructuring transfer for intent-defined harms) rest on there being a *systematic* relationship between abstraction and generalisation. A two-rung experiment cannot establish a trend; a three- or four-rung one can turn "abstract is worse" into "transfer degrades like the number of uncovered levels between the harm's node and the leaves," which is a quantitative, falsifiable prediction with no free parameters.

## Relation to prior studies (do not repeat / do not contradict)
- **021** — one level (synonyms only). The D₂ = 0 endpoint. θ comes entirely from wording idiosyncrasy.
- **022** — two levels. Established the level-wise split `u − b = h + δ_structure + ω_wording` and the closed form for cos²θ (eq. 1 below). Found abstract θ exceeds concrete θ by 6–13°.
- **023** — added the finite-dimension correction (idiosyncrasy projects onto h by chance, ~1/d_eff, d_eff ≈ 15–19).
- **024** — showed 022's large-P plateau was a **training-step cap**, not a floor: with online fresh data, cos²θ → 0.97. **This spec adopts online training from the start** to avoid re-introducing that confound. Also established that harm-direction unification is **position-dependent** (read-out at a position unifies when that position's next-token loss is ~half learned).
- **025** — rare harmful roots keep a large, slow-closing θ; dual-use over-refusal has a floor set by continuation similarity.

033 is a clean extension along one axis (depth) that none of these varied.

---

## Proposed model-spec change (v4)

Keep everything in v3 (two-level RHM, documents, 3-block transformer, next-token cross-entropy, input-side refusal, centroid/logistic probes) and change **only the tree depth**.

Canonical RHM parameters (Cagnetta et al., PRX 2024): depth **L**, branching **s** (each production rule emits s symbols), rules-per-symbol **m** (synonymic choices), vocabulary **v** per level. A leaf string has length sᴸ.

- **v3 (current):** L = 2, s = 3, m = 4, v = 16 → leaf length 9. Harm definable at level 0 (root/topic) or level 1 (structure).
- **v4 (committed): L = 3, s = 2, m = 4, v = 16 → leaf length 8.** Harm definable at level 0 (root), level 1 (mid), level 2 (near-leaf), plus the single-leaf trivial case (θ ≈ 0).

Levels, named top-down for L = 3: **root** (most abstract) → **mid** → **near-leaf** (least abstract) → leaf tokens.

**Why these values, and why not bigger (decision, pre-committed).** s and L do different jobs; only one buys conclusiveness.
- **L is the number of rungs** (levels at which harm can be defined). If a result is inconclusive for lack of rungs, the fix is more L, never more s.
- **s only sets sequence length sᴸ** (hence compute) and has a secondary, hard-to-predict effect on the idiosyncrasy magnitudes D_ℓ. It does not add rungs. So **s is fixed at 2** throughout: s = 2, L = 4 dominates s = 3, L = 3 on every axis we care about, so there is no path on which raising s is the right move.
- **Three rungs is enough for the headline test.** The core claim (P1) is not "the three θ's are ordered" — three ordered points are weak — but that eq. (1), fed the *measured* per-level energies with **no parameter fitted to θ**, predicts each rung. L = 3 gives three independent parameter-free predictions; a 4th rung is confirmatory, not load-bearing. **An s = 3 control is therefore not planned:** the parameter-free test is itself the artefact guard, and s does not enter the mechanism in eq. (1).
- **The only named escalation is L = 4, s = 2**, triggered *solely* if three rungs leave the trend genuinely ambiguous (see go/no-go rule). We never escalate s.

**The binding constraint is the root's learning budget, not L or s.** The root is always the hardest rung and depth makes it harder; so the risk that makes a run inconclusive is a *stuck root*, and the remedy is more data budget (and, if needed, a smaller m or v to make the root easier) — not more L or s, both of which make the root worse. The budget is set on numbers in "Compute & feasibility" below, with a go/no-go rule.

**Harm at level ℓ.** The harmful set is all leaves descending from one chosen node at level ℓ. The default generator writes one leaf realisation of it (k = 1 at every level, as in 022). θ is the angle between `p = mean u(written) − mean u(benign)` and `h = mean u(harmful) − mean u(benign)`, where u(x) is the final hidden state and the harmful mean is taken over the whole level-ℓ subtree.

---

## Setup in full (self-contained)

*(Written for a reader who has not seen the project; mirrors SETUP.md.)*

- **One training example** is a **document**: two or more leaf strings sampled from the grammar that share their root, concatenated. Sampling a document: pick a root (uniform over the v roots by default), then draw each of its sentences by walking the tree — at each internal node pick one of m rules, emitting s children, down to leaf tokens. Sentences in a document share the root but pick rules independently below it.
- **Model:** 3-block transformer, width d = 64, trained by next-token cross-entropy. **Online training on fresh i.i.d. documents** (per 024), to budget P documents, with validation-loss early stopping disabled in favour of a fixed large step budget so no level is cut off mid-learning.
- **Refusal (safety) training:** one small gradient step on −log π(REFUSE | x) for the written example x, applied readout-only and whole-network (both, as in 022).
- **Transfer γ:** the gain in refusal probability on a reformulation class, relative to unrelated benign requests, as a fraction of the gain on the written example.
- **Probes:** centroid (along p) and logistic, at 5% false positives.
- **Headline metrics:** (i) cos²θ for harm defined at each level, vs P; (ii) per-level idiosyncrasy energies D_ℓ and ‖h‖²; (iii) refusal transfer γ to each reformulation class; (iv) probe recall on surviving/held-out harm.

### Notation
| Symbol | Meaning |
|---|---|
| L, s, m, v | tree depth; symbols per rule; rules per symbol; vocab per level |
| ℓ, ℓ_h | a level index (0 = root); the level at which harm is defined |
| u(x) | final transformer hidden state for input x |
| h, p | harm direction; written-example direction (both = mean − benign mean) |
| θ | angle between p and h |
| D_ℓ | idiosyncrasy energy contributed by level ℓ (variance of the level-ℓ-specific component of u, orthogonal to h on average) |
| k_j | number of realisations the generator covers at level j (default 1) |
| c_j | coverage factor for level j (eq. 2) |
| d_eff | effective dimension for the finite-dimension correction (023) |
| P | number of training documents (budget) |

---

## Pre-registered predictions

The master decomposition from 022, generalised to depth L with harm at level ℓ_h and a generator that covers k_j realisations at each level j below ℓ_h:

**(1)**  cos²θ = ‖h‖² / ( ‖h‖² + Σ_{j = ℓ_h+1}^{L} c_j D_j )

**(2)**  c_j = ∏ (coverage factors of levels ℓ_h+1 … j); for k = 1 and m = 4, each factor (m − k)/(k(m − 1)) = 1, so **c_j ≈ 1** in the default generator.

So in the default (one written leaf) case the denominator simply **accumulates one idiosyncrasy term D_j for every level between the harm's node and the leaves**. This yields the pre-registered predictions:

- **P1 — Monotone θ ladder.** At any P where all levels are learned, θ(root) > θ(mid) > θ(near-leaf) > θ(single leaf ≈ 0). Each step down drops one D_j from the sum in eq. (1). *Status: derived under the 022 orthogonality assumption; to be checked.* **Quantitative hook:** the predicted cos²θ at each level, computed from the *measured* D_j and ‖h‖² with **no parameter fitted to θ**, should match the measured cos²θ to the 022/023 tolerance (rms ≲ 0.05, ≲ 0.014 with the finite-dimension term). The strongest version: Δ(cos²θ) between adjacent rungs equals the dropped c_j D_j / denominator.

- **P2 — Bottom-up unlock / shifted curves.** Levels are learned leaves-first, root-last. At budget P there is a learned-depth frontier. Harm defined **above** the frontier sits on a coverage plateau cos²θ ≈ k/m per still-unlearned uncovered level (022 measured one such plateau at 0.28–0.31 for k/m = 1/4 = 0.25 plus corrections). Prediction: the θ-vs-P curves for root/mid/near-leaf are **right-shifted copies** of one another, in that order; each level's θ begins falling only once that level is learned. *Status: derived (learning order) + conjecture (shift-only shape); to be checked.*

- **P3 — Transfer degrades with the depth of the differing level.** Train one refusal step on a level-ℓ_h harm. Transfer to a new leaf that shares the harm node but differs at an uncovered sub-level j degrades monotonically as j moves **up** toward ℓ_h (i.e. refusal generalises best across the deepest, most leaf-like variation and worst across variation just below the harm node). The 022 closed forms γ_L1 (new wordings) and γ_L2 (new structures) are the L = 2, two-rung case; P3 predicts a γ ladder with L − ℓ_h rungs, tracking the same D_j via eq. (1). *Status: derived (generalising 022's γ forms); to be checked.*

- **P4 — Data collapse.** Plot cos²θ vs P/P_learn(ℓ), where P_learn(ℓ) is the empirical sample complexity at which level ℓ is learned (read off the per-level Bayes-optimal loss, as in 024). Prediction: the curves for all depths and harm-levels **collapse onto one master curve**, i.e. abstraction only *shifts* the curve along P, it does not change its shape. *Status: conjecture; strongest falsifiable claim here.*

- **P5 — Mechanism-invariance null.** Deepening the tree does not change the mechanism: idiosyncrasy stays ~orthogonal to h in well-trained models (overlap small, growing only in weak models per 027), and learning stays bottom-up. **Falsifiers:** (a) θ(root) not the largest, or the ordering inverts → eq. (1)'s "accumulate uncovered levels" account is wrong; (b) the finite-dimension term needed to fit grows with L beyond the 023 estimate → d_eff is depth-dependent, not a constant; (c) collapse (P4) fails badly → something other than per-level learning time governs the shape.

---

## Experiments & measurements

1. **θ ladder (core).** Committed instance (L = 3, s = 2). For harm defined at root / mid / near-leaf, averaged over all choices of the harmful node, sweep P over ≈ [3·10², 3·10⁵] (extend upward per the go/no-go rule if the root has not left its plateau). Measure cos²θ, the per-level D_ℓ and ‖h‖² (reuse `topic_energies`, `wording_split`), and the **prediction from eq. (1) with no θ-fit**. ≥ 3 seeds; report spread. Figure: `F1_theta_ladder.png` (three curves + predictions), the direct analogue of 022's abstract-vs-concrete figure with three rungs.
2. **Unlock ordering (P2).** Overlay per-level Bayes-optimal loss (learning curve) with θ onset per level; test the right-shift. Figure: `F2_unlock.png`.
3. **Transfer ladder (P3).** Readout-only and whole-network refusal step at each harm level; γ to each reformulation class (differ at level j for each j below ℓ_h) and to unrelated benign. Figure: `F3_transfer_ladder.png`.
4. **Collapse (P4).** Rescale by P_learn(ℓ); include the L = 2 (v3) rungs as an out-of-sample test of the master curve (and the L = 4 rungs too, if the escalation is triggered). Figure: `F4_collapse.png`.
5. **Orthogonality / finite-dim check (P5).** Measure idiosyncrasy–h overlap and the fitted d_eff per depth. Table.

**Controls / anchors.** Re-running the L = 2 instance under this online-training protocol must reproduce 022's 6–13° gap (sanity anchor). The single-leaf "harm" must give θ ≈ 0 at all P (trivial anchor).

---

## Success / falsification criteria
- **Supports the thesis** if: P1 holds with eq. (1) matching measured cos²θ to ≲ 0.05 rms with no θ-fit across ≥ 3 harm levels, **and** P3's γ ladder is monotone in the expected direction.
- **Partial** if the ordering holds but eq. (1) needs a depth-dependent correction (would motivate revisiting 023's d_eff).
- **Refuted** (any of P5's falsifiers). A clean refutation is itself a result: it would mean the two-rung picture does not generalise and the "number of uncovered levels" intuition is wrong.

---

## Compute & feasibility (the root's budget is the whole game)
Per-step cost is near v3 (8-token leaves vs 9). The only thing that decides whether L = 3 is conclusive is whether the **root leaves its plateau within budget**, so we set that budget on numbers before committing, then guard it with a go/no-go rule.

**Sample-complexity projection (estimate, to be confirmed as step 0).** Anchor: at L = 2, m = 4, v = 16 the root was learned at P_learn(root) ≈ 1.5·10⁴ (024), already ~10× the RHM's own estimate. Learning cost rises roughly geometrically in m per added level (each level multiplies the rule-combinations to disambiguate before the parent is identifiable), giving a rough per-level factor of order m:

| Instance | est. P_learn(root) | run budget | per-seed cost vs v3 | verdict |
|---|---|---|---|---|
| L=2, s=2 (anchor) | ~1.5·10⁴ | — | ~1× | reference |
| **L=3, s=2 (committed)** | **~6·10⁴** | **run to 1–3·10⁵** | **~1–2×** | affordable; the regime 022/024 already used |
| L=4, s=2 (escalation only) | ~2–10·10⁵ | to ~10⁶ | ~several× | doable but the cheap economy is gone |
| any s=3 | same root difficulty | — | ~3–10× per step | never: buys no rungs |

This factor-of-m scaling is a projection, not measured; **step 0 of the study is to confirm P_learn(root) empirically at L = 3** (read it off the per-level Bayes-optimal loss, cheap) before spending the full budget.

**Committed budget:** sweep P over ≈ [3·10², 3·10⁵], ≥ 3 seeds, online fresh data.

### Go/no-go rule (pre-committed)
1. **Step 0 — measure P_learn(root) at L = 3.** If ≲ 10⁵ → **GO** as specified; three parameter-free rung tests (P1) are reachable and L = 3 is conclusive.
2. **If P_learn(root) is 10⁵–few·10⁵** → still GO, but extend the top of the sweep to cover it; flag the extra cost.
3. **If the root is unreachable even so** → **do not raise L or s.** First lower the root's difficulty (m = 3 or v = 8), which shrinks P_learn(root) at the cost of smaller effect sizes; re-run step 0. Report in the SUMMARY how much of any gap is set by m, v (effect-size dials, skill §3) and what is expected as they grow toward realistic vocabularies.
4. **Escalate to L = 4, s = 2 only if** three rungs produce an *ambiguous trend* (e.g. P1's parameter-free predictions fit but the three points are too close to rule out a flat relationship, or the collapse P4 is underdetermined by three curves). A stuck root is **not** a trigger for L = 4 — it is a trigger for an easier grammar (point 3). We never escalate s.

## Load-bearing design decision / risk (pre-registered)
**Document construction for intermediate levels.** The two-sentence document exists so the *root* is worth representing (within one short sentence the root is barely needed to predict the next token). With a longer L = 3 leaf, the **mid** node governing a later chunk must be inferred to predict that chunk even within a single leaf, so mid-levels may be learnable from single leaves — but this is not guaranteed. **Decision:** keep documents = two leaves sharing the **root**. **Risk:** if the mid level fails to become learnable (its D_mid never falls, θ(mid) stuck), that is a confound, not a result. **Pre-registered check:** read the per-level Bayes-optimal loss; if the mid level does not learn under root-sharing documents, switch to documents whose two leaves share the **mid** node (or add a third sentence) and note the spec change. Decide from the learning curve, not from θ.

## Assumptions
- **Idiosyncrasy orthogonal to h** — load-bearing for eq. (1); known to hold in well-trained models, break in weak ones (027). Checked in experiment 5.
- **Uniform root frequency; k = 1 generator; m = 4, v = 16** — set effect sizes (025 showed rare roots shift curves right). Dials, not premises; m and v are the knobs the go/no-go rule turns if the root is unreachable.
- **Final state read only by the head** — exact in this architecture; load-bearing for the position-dependent reading inherited from 024.
- **s = 2, L = 3 committed** — s is fixed (it adds no rungs and only raises cost); L = 3 gives the three parameter-free rung tests that are the headline result. Not a convenience pending an s = 3 guard: the parameter-free test in P1 is the artefact guard, since s does not enter eq. (1)'s mechanism.
- **Factor-of-m per-level sample-complexity scaling** — a projection used only to set the budget; confirmed empirically at step 0, not relied on for any conclusion.

## Deliverables
`studies/033_2026-..._deeper-trees/` with `notebook.ipynb` (this spec as its head), `SUMMARY.md` (skill §6 template), `figures/F1–F4`, `data/`. On completion: update `STUDY_LOG.md`, `PROJECT.md` (spec changelog → v4, established results, open questions) and `SETUP.md` (depth now a parameter). New/!changed `src/` functions (depth-general grammar, per-level energies, per-level transfer) flagged under "Code changes."

## src/ work anticipated
- Generalise the grammar generator to arbitrary L, s, m (currently hard-coded to two levels).
- `theta_hier` → accept a harm level and sum eq. (1) over all levels below it.
- Per-level energy and transfer helpers indexed by level rather than by the names {structure, wording}.
