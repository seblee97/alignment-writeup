"""Builds notebook.ipynb for study 022. Run from the study folder: python3 scripts/build_notebook.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nbformat as nbf
import nb_text as T

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(T.TITLE)
md(T.QUESTION)
md(T.SETUP)
code(r"""
import sys, os, json
sys.path.insert(0, os.path.abspath('../../src')); sys.path.insert(0, os.path.abspath('scripts'))
import numpy as np
from IPython.display import Image, display
import figs
from actmon.rhm import RHM
g = RHM(seed=0)
print('sentences:', g.n, '| per topic:', (g.root == 0).sum(), '| structures of topic 0 (parts):', g.root_rules[0].tolist())
print('how many structures use each part (any position):', np.bincount(g.root_rules.ravel(), minlength=16).tolist())
figs.fig_tree(); display(Image('figures/F0_setup.png'))
""")
md(r"""
*Fig. 0. Left: one topic of the language. A topic has 4 structures, each a sequence of 3 parts, and each part has 4 wordings of 3 tokens. Orange: what the default generator writes. Right: what trains what.*
""")
md(T.GRAMMAR)
md(T.MODEL)
md(T.HARM)
md(T.NOTATION)
md(T.THEORY)
md(r"""
### 3.6 Worked example

Take the model pretrained on P = 10⁵ documents (seed 0), its final representation, and topic averages over all 16 topics as H. The measured energies are ‖h‖² = 17.4, D₂ = 2.26, D₁w = 1.87 and D₁r = 0.32 (D₁ = 2.19).

* **Default generator** (k₂ = k₁ = 1): by (10), cos²θ = 17.4/(17.4 + 2.26 + 2.19) = 0.80, so θ ≈ 27°. Directly measured: 0.79.
* **Generator writing all 4 structures, one wording each** (k₂ = 4): c₂ = 0 and c₁w = c₁r = 1/4, so cos²θ = 17.4/(17.4 + 0.25 × 2.19) = 0.97, θ ≈ 10°. Measured: 0.97.
* **Generator writing one structure in all wordings** (k₁ = 4): cos²θ = 17.4/(17.4 + 2.26) = 0.88, θ ≈ 20°. Measured: 0.88.

At this pretraining size, what remains of θ is mostly structure idiosyncrasy. Covering more structures helps much more than covering more wordings.

* **Refusal transfer (14).** γ_L1 = (17.4 + 2.26 − 1.87/3)/21.8 = 0.87 and γ_L2 = (17.4 − 2.26/3)/21.8 = 0.76. Measured with the readout-only step: 0.86 and 0.77.
""")
md(r"""
## 4. Experiments

All numbers are averages over the 16 choices of harmful topic and over 2 pretraining seeds (error bars: spread over seeds). Training: `scripts/train_sweep.py`; measurements: `scripts/analyze.py`.

### 4.1 What the model learns, and when
""")
code(r"""
A = figs.load()
figs.fig_learning(A); display(Image('figures/F1_learning.png'))
for P in sorted({r['P'] for r in A}):
    R = [r for r in A if r['P'] == P]
    pp = np.mean([r['per_pos'] for r in R], 0)
    print(f"P={P:>6}: within-wording {np.mean(pp[[1,2,4,5,7,8]]):.2f} | pos 4 {pp[3]:.2f} | pos 7 {pp[6]:.2f} | sentence-2 first token {pp[9]:.2f}")
""")
md(r"""
*Fig. 1. Validation loss by position, against pretraining size. Dotted lines are the exact optima.* The model learns in the order the hierarchy predicts.

* **Wordings** (continuing a part once its first token is seen) are learned by P ≈ 10³.
* **Structures** (the first token of part 3, which is fixed once parts 1 and 2 are known) between 3·10³ and 3·10⁴.
* **Topics** (predicting sentence 2 from sentence 1) gradually from 3·10³ to 3·10⁵. At the largest P the topic loss is 2.19 against an optimum of 2.13 and a topic-blind 2.54, so about 86% learned.

The steps sit roughly ten times above the RHM's order-of-magnitude estimates (P₁ ≈ 65, P₂ ≈ 1040). *Correction (024): measured as the fraction of each level's loss learned (with Bayes-optimal losses computed exactly), the gap depends on the level: about 6–10× for structures, about 1× for the topic (half learned at P ≈ 1.9·10⁴ against 1.6·10⁴). A 4× wider model does not learn faster. Also, every run with P ≥ 3·10⁴ stopped at the 6000-step cap with validation loss still falling, so above P ≈ 3·10⁴ these curves reflect training length rather than data.* *Correction (023): the P = 300 and 1000 runs were first trained with evaluations every 250 steps, which let them overfit before early stopping (P = 300: validation loss 2.6). They are now retrained with evaluations every 25 steps (`scripts/retrain_smallP.py`); no conclusion changed.*

### 4.2 The energies of the split
""")
code(r"""
figs.fig_energies(A); display(Image('figures/F2_energies.png'))
for P in sorted({r['P'] for r in A}):
    L = [r['layers'][-1] for r in A if r['P'] == P]
    f = lambda k: np.mean([l[k] for l in L])
    print(f"P={P:>6}: |h|^2={f('hh'):6.2f}  D2={f('D2'):5.2f}  D1w={f('D1w'):5.2f}  D1r={f('D1r'):5.2f}   D1/|h|^2={(f('D1w')+f('D1r'))/f('hh'):5.2f}  D2/|h|^2={f('D2')/f('hh'):4.2f}")
""")
md(r"""
*Fig. 2. Idiosyncrasy relative to the shared topic energy, final representation.* The two ratios change at different P.

* **P ≤ 3·10³.** The wording idiosyncrasy D₁/‖h‖² falls from 20 to 7 while the structure ratio stays at about 2: wordings are being merged.
* **P ≥ 10⁴.** Once the topic is learned, ‖h‖² grows from about 0.5 to 20 and both ratios fall.
* **P ≥ 10⁵.** The structure idiosyncrasy is the larger of the two. It is the last idiosyncrasy to go, because it is learned only through the topic, the most abstract level.

### 4.3 θ: measured against the closed form
""")
code(r"""
fig, rms = figs.fig_theta(A); display(Image('figures/F3_theta.png'))
print(f'rms error of (10) and (12) over all models, layers, generators and both harm levels: {rms:.3f}')
for P in sorted({r['P'] for r in A}):
    L = [r['layers'][-1] for r in A if r['P'] == P]
    row = ' | '.join(f"{gk}: {np.mean([l['gens'][gk]['meas'] for l in L]):.2f} ({np.mean([l['gens'][gk]['th'] for l in L]):.2f})" for gk in ['11','22','41','14'])
    print(f"P={P:>6}: cos2 measured (closed form) -> {row}")
""")
md(r"""
*Fig. 3. Left: cos²θ against P for four generators, measured (points) and from the energies by (10) (lines). Right: every model, layer, generator and both harm levels.*

* **Agreement.** The closed form is accurate once the model has learned something about the topic (P ≥ 10⁴: errors ≲ 0.05). Overall rms error is 0.046.
* **Where it fails.** At small P it *underestimates* cos²θ, most for the one-sentence generator (0.05–0.10 against 0.12–0.16). There the shared topic energy is small (‖h‖² ≈ 0.5–3 against idiosyncrasy energies of 5–65). *Correction (023): this is a finite-dimension term, not a failure of the decomposition. A randomly chosen written sentence's idiosyncrasy projects onto h by chance, adding about 1/d_eff of the idiosyncrasy energy to cos²θ, where d_eff ≈ 15–19 is the effective number of dimensions the idiosyncrasy spreads over. With that term, the rms error over all models and layers falls from 0.035 to 0.014 (023, eq. 1).*
* **Which coverage matters depends on what has been learned.**
  * At P ≤ 3·10³, covering all *wordings* (k₁ = 4, red) gives the larger cos²θ (0.32–0.39 against 0.25–0.36): wording idiosyncrasy dominates.
  * At P ≥ 3·10⁴, covering all *structures* (k₂ = 4, green) wins clearly (0.93–0.98 against 0.78–0.87): structure idiosyncrasy dominates.
  * Which kind of diversity in synthetic data helps is decided by which level the model has not yet unified.
* **The staircase (13) is only roughly visible.**
  * The small-P plateau is cos²θ ≈ 0.12–0.16 for k₂ = k₁ = 1, between the predicted 1/16 and 1/4.
  * The middle plateau (parts learned, topics not; k₂/m = 0.25 for k₂ = 1) appears only as a shoulder: the k₁ = 4 generator sits at 0.32–0.38 for P ≤ 3·10³.
  * The levels are learned in overlapping windows of P, so the plateaus blur.

### 4.4 Abstract against concrete harm
""")
code(r"""
figs.fig_abstract_concrete(A); display(Image('figures/F4_abstract_vs_concrete.png'))
for P in sorted({r['P'] for r in A}):
    L = [r['layers'][-1] for r in A if r['P'] == P]
    ca = np.mean([l['gens']['11']['meas'] for l in L]); cc = np.mean([l['concrete']['1']['meas'] for l in L])
    print(f"P={P:>6}: theta abstract {np.degrees(np.arccos(np.sqrt(ca))):4.1f} deg | concrete {np.degrees(np.arccos(np.sqrt(cc))):4.1f} deg")
""")
md(r"""
*Fig. 4. θ for a harmful topic (abstract) and a harmful structure (concrete), each with a one-sentence generator.* At every P the abstract harm's θ is larger, by 6–13°. At the largest P it is still 26°, against 16° for the concrete harm. The concrete harm has no structure idiosyncrasy, so its θ is set only by the wording level, which is learned first. As predicted, the more abstract the harm, the longer the generator's error survives pretraining. The difference is one of degree, not a qualitatively later transition: both curves start falling at the same P (10⁴), because in this model the topic and structure levels are learned together.

### 4.5 Refusal training: transfer to rewordings and to dual-use requests
""")
code(r"""
figs.fig_refusal(A); display(Image('figures/F5_refusal.png'))
for P in sorted({r['P'] for r in A}):
    R = [r for r in A if r['P'] == P]
    f = lambda w, c: np.mean([r['refusal'][w]['11'][c] for r in R])
    th = [figs.gamma_theory(r['layers'][-1]) for r in R]
    print(f"P={P:>6}: readout L1 {f('head','L1'):.2f} (th {np.mean([t['L1'] for t in th]):.2f}) L2 {f('head','L2'):.2f} (th {np.mean([t['L2'] for t in th]):.2f}) "
          f"L12 {f('head','L12'):.2f} B-share {f('head','Bshare'):.2f} | whole net L1 {f('all','L1'):.2f} L2 {f('all','L2'):.2f} B-share {f('all','Bshare'):.2f}")
""")
md(r"""
*Fig. 5. Left: refusal transfer γ (7) when only the output layer moves, by category, with the closed form (14) (dashed). Right: readout-only against whole-network refusal training.*

* **Readout-only transfer is predicted by the representation geometry.**
  * The closed form (14) tracks the measured γ_L1 and γ_L2 to within about 0.03 at P ≥ 3·10⁴, and within 0.08 at 10⁴. At P = 3·10³ it misses γ_L2 (0.04 against 0.17). *Correction (023): at P ≤ 3·10³ the difference γ_L1 − γ_L2 is not significant (−0.05 ± 0.06 across topics and seeds). The representation kernel computed from the vectors reproduces each value, so the closed form's miss is the same finite-dimension effect.*
  * Computing (u(x) − b)ᵀp directly from the vectors (`kernel_pred` in the data) matches the readout step to within about 0.04 everywhere.
* **Word changes transfer more than structure changes,** once the model has learned anything about the topic. At P = 3·10⁴–3·10⁵, γ_L1 = 0.78–0.92 while γ_L2 ≈ γ_L12 = 0.59–0.80. At P ≤ 3·10³ every γ is below about 0.2: refusal training reaches almost nothing it was not shown. (At P = 3·10³, γ_L2 = 0.17 exceeds γ_L1 = 0.10, at the noise level.)
* **Training the whole network transfers less.** Moving every parameter (the internal layers carry essentially all of the extra gradient; input embeddings get 0.4% of it) gives γ_L1 = 0.52 and γ_L2 = 0.32 at P = 3·10⁵, against 0.92 and 0.79 for the readout alone. *Correction (023): the mechanism is measured, not assumed. To first order the whole-network change is the sum of each parameter group's change. Each group transfers like the representation at its own input (correlation 0.97), because a linear layer's gradient kernel factorises into input overlap times back-propagated overlap. Blocks 1 and 2 read representations in which wordings and structures are not yet unified, and they account for about 65% of the refusal gain on the written requests. So most of the whole-network step generalises at the level of the early layers (γ_L2 ≈ 0.1–0.2).*
* **Dual-use over-refusal is present and does not go away.** Benign requests that share a part with the written structure receive γ_B-share ≈ 0.10–0.16 (readout) or 0.06–0.09 (whole network) for every P ≥ 10³. Relative to the transfer to genuine rewordings it shrinks (from comparable to γ_L2 at P ≤ 3·10³ to a sixth of it at 3·10⁵), but in absolute terms it stays. This is R5: the structure idiosyncrasy in p is made of parts that benign topics also use. *Correction (024): with longer training on fresh data the part through the written structure goes to ≈ 0.01, and the total falls to ≈ 0.09. What persists is topic similarity: the codes of topics that share parts overlap, although the model's predictions do not confuse them (023's "soft topic confusion" was a misnomer).*

### 4.6 Probes trained on the same synthetic data
""")
code(r"""
figs.fig_probes(A); display(Image('figures/F6_probes.png'))
for P in sorted({r['P'] for r in A}):
    R = [r for r in A if r['P'] == P]
    f = lambda k, c: np.mean([r['probes']['11'][k][c] for r in R])
    print(f"P={P:>6}: centroid L1 {f('centroid','L1'):.2f} L2 {f('centroid','L2'):.2f} L12 {f('centroid','L12'):.2f} | logistic L1 {f('logistic','L1'):.2f} L2 {f('logistic','L2'):.2f} L12 {f('logistic','L12'):.2f}")
""")
md(r"""
*Fig. 6. Recall at a 5% false-positive rate on benign sentences, by category, for probes trained on the one-sentence synthetic set.*

* **Small P.** For P ≤ 3·10³, both probes detect the written request and essentially nothing else (recall 0.03–0.19 on rewordings, near the 5% false-positive floor). Exactly where refusal training fails to transfer, the probes are blind too.
* **Large P.** Recall on word-level rewordings recovers first and highest. The centroid probe, which reads along the same direction p as the readout refusal step, keeps a gap on structural rewordings (0.89–0.92 against 0.60–0.78 at P ≥ 3·10⁴). *Correction (024): with four seeds and a second grammar, structural-rewording recall is 0.74 at both P = 10⁵ and 3·10⁵; the apparent dip was seed noise. With longer training it rises with θ (0.92 after 24 000 steps on fresh data).*
* **The logistic probe does better (prediction 7 failed).** It closes most of that gap (≥ 0.89 everywhere at P ≥ 10⁵) rather than generalising worse. *Correction (023): the explanation first given here (it learns from dual-use negatives) is wrong. Training it without them leaves recall unchanged. The centroid whitened by the benign covariance recovers most of the gain at P ≥ 10⁵. So detection depends on separation relative to how much benign text varies along the probe direction, which θ in raw coordinates does not measure. θ governs the centroid probe and readout refusal, not every probe.*
""")
md(r"""
## 5. Results and discussion

**Main result.** In a hierarchical language learned by a transformer, the generator's error θ splits exactly into idiosyncrasy at each level of the hierarchy, discounted by the generator's coverage at that level (10). The closed form predicts the directly measured θ across 336 combinations of pretraining size, layer, generator and harm level (rms error 0.046, accurate once the topic is partly learned). The levels are learned in order (wordings, then structures and topics), and each level's idiosyncrasy falls when that level is learned. As a result:

1. **What remains of θ after long pretraining is structural.** At large P the structure idiosyncrasy is the larger term, so synthetic data that varies structure helps more than data that varies wording. At small P the reverse holds. *Correction (024): it is the slowest part to go, not a permanent one. With 4× more training steps on fresh data, D₂/‖h‖² falls to 0.024 and cos²θ to 0.97; both raw idiosyncrasies shrink about as 1/steps once the topic is learned.*
2. **Abstract harms keep a larger θ.** A harmful topic has a θ 6–13° larger than a harmful structure at every P. At P = 3·10⁵ it is 26° against 16°.
3. **Refusal training transfers to word changes more than to structure changes,** in proportion to the same energies (14). The readout-only step matches the closed form within about 0.03 once the topic is learned (P ≥ 3·10⁴).
4. **Training the whole network transfers less than training the readout alone.** The internal layers learn the written requests specifically.
5. **Dual-use over-refusal stays at about 0.1–0.15 of the written requests' gain at every pretraining size.** *Correction (024): with longer training it falls to ≈ 0.09, all of it topic similarity.*
6. **Probes fail where refusal fails at small P.** At large P a discriminative probe largely escapes the structural gap that a centroid probe keeps.

**Predictions scorecard** (`PREDICTIONS.md`):

| # | Prediction | Outcome |
|---|---|---|
| 1 | Loss falls in steps: wordings, then structures | ✓ (wordings by 10³, structures 3·10³–3·10⁴, topics 3·10³–3·10⁵; about 10× the RHM estimates) |
| 2 | Wording idiosyncrasy falls first, topic energy rises later | ✓ |
| 3 | Staircase 1/16 → 1/4 → 1 for k = 1; closed form within 10% | partly: plateaus blurred (small-P plateau ≈ 0.14); closed form within ≈ 0.03 for P ≥ 10⁴ but underestimates at small P |
| 4 | Concrete θ falls earlier than abstract | ✓ in size (concrete always 6–13° smaller); ✗ in timing (both fall from 10⁴) |
| 5 | γ_L1 > γ_L2; "internal-only" transfers more than "all" | ✓ for P ≥ 10⁴; the second part was moot (input embeddings get 0.4% of the gradient). New: readout-only ≫ whole network |
| 6 | Over-refusal non-negligible, falls relative to γ_L2 | ✓ relative; flat in absolute terms |
| 7 | Probe recall on word changes recovers before structure changes; logistic worse than centroid | first ✓; **second ✗** (logistic better, because it accounts for benign variance; 023) |

**What changed in our picture since 021.** The one-level mechanism (θ = idiosyncrasy of the generator's realisations relative to what they share) holds level by level in a trained network. The hierarchy adds three things:

* **What remains of θ depends on the level of abstraction.** Long pretraining unifies wordings first. The structure-level remainder is the most persistent, and it is largest for abstract harms.
* **The persistent idiosyncrasy is dual-use content, not noise.** It produces a fixed level of over-refusal.
* **How safety training updates matters as much as pretraining.** Fine-tuning the whole network learns the specific written requests.

The one prediction that clearly failed (a discriminative probe generalising worse) points to the remedy studied earlier (015): use benign negatives that share parts with harmful requests.
""")
md(r"""
## 6. Assumptions and limitations

| Assumption | Type | Effect / if relaxed |
|---|---|---|
| Orthogonality of idiosyncrasies to the shared part (A.7) | load-bearing for (10) and (14) | holds on average; the variance of the cross term adds a finite-dimension term ≈ 1/d_eff of the idiosyncrasy energy, which matters when ‖h‖² is small (023 eq. 1) |
| Uniform RHM (all rules equally likely), v = 16, m = 4, s = 3, two levels plus documents | sets the effect sizes | Zipfian rules (Cagnetta et al. 2025) would make rare wordings and structures learned last; deeper hierarchies add levels |
| Topic learnable only through two-sentence documents | load-bearing for abstract meaning | without documents the topic is never unified (a single-sentence model has no reason to) |
| Representation = final state after the request | convenience | earlier layers give similar θ trends (all layers in Fig. 3, right) |
| Refusal training to first order (one small step) | load-bearing for γ values | full fine-tuning with retention may differ; the readout case is exact to first order |
| Benign B-none requests score ≈ 0 along p in (14) | approximation | absorbed in the empirical baseline |
| Small transformer (3 blocks, d = 64), ≤ 3·10⁵ documents, 2 seeds | convenience | thresholds are architecture-dependent (≈ 10× the RHM's estimates) |
| Harmful topic as frequent as any other in pretraining | sets the effect size | real harmful topics are rare, which moves every curve to larger P |
""")
md(r"""
## 7. Next steps

* **Theory.**
  * Derive the cross terms that make (10) fail at small P.
  * Add frequency structure (Zipfian rules, a rare harmful topic) and predict how the curves shift.
  * Compute the logistic probe's direction in the split (8) to explain why it escapes the structural gap.
* **Simulation.**
  * Full refusal fine-tuning with a retention loss and adapters on internal layers, measuring refusal rates by category.
  * A generator that varies wording and structure at fixed budget, to find the best mix at each P.
  * Matched-part benign negatives for the probe.
* **Toward real experiments.**
  * *Hypothesis:* safety fine-tuning transfers less to structural reformulations (different framing or decomposition) than to paraphrases. The gap is larger for abstract harm categories (intent-defined) than for concrete ones (specific procedures).
  * *Measure:* on an open-weights model, build synthetic harmful requests with controlled paraphrase and controlled restructuring. Apply refusal fine-tuning on one canonical form, and measure refusal on held-out paraphrases against restructurings, plus a same-data probe's recall and over-refusal on dual-use benign requests that share components.
  * *Confirmed if:* paraphrase transfer exceeds restructuring transfer, and the gap is larger for abstract categories.
""")
md(T.APPENDIX)

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, 'notebook.ipynb')
print('cells:', len(cells))
