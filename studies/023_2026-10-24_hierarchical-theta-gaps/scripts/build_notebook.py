"""Builds notebook.ipynb for study 023. Run from the study folder: python3 scripts/build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# 023 — Closing the open gaps of studies 021 and 022

*2026-10-24 · Study 023 · Parent: 022 (and 021) · Model spec: v3 (two-level), unchanged*

**Update 2026-10-25 (study 024).** Study 024 revisited several conclusions here; corrections are marked *Correction (024)* in place. In short: (i) "soft topic confusion" is topic *similarity*: the model's predictive posterior shows no confusion, but the codes of topics that share parts overlap; (ii) the 65% share of blocks 1–2 is a share of the specific gain under SGD; the raw share of each group is its share of the squared gradient norm, and the readout's raw step is mostly a global refusal bias (from the common mean of all final states); (iii) d_eff counts how much more idiosyncratic variance lies along h than along an average direction (d/r_h), and is set by the topic span, not by the width; (iv) the late-layer design implication holds for specificity, not clearly for structural transfer, in multi-step fine-tuning; (v) the softmax's open points (early deficit, floor, cap, dip) are explained.

This study adds no new model. It explains, or flags as open, every unexplained observation left by studies 021 and 022, using the same trained networks and data. The full setup is in the 022 notebook (§2) and the 021 notebook (§2); §2 below restates only what is needed here.

**Contents.** §1 the gaps · §2 setup recap and new measurements · §3 theory (T1–T3) · §4 results gap by gap · §5 scorecard and what changed · §6 assumptions · §7 next steps · Appendices A–C.
""")
md(r"""
## 1. The gaps

Study 022 measured the angle θ between the direction synthetic harmful examples point in and the true harm direction, inside a transformer trained on a hierarchical language. It found a closed form for θ and several consequences. It also left these observations unexplained:

1. **Closed form at small P.** For small pretraining sizes P, the closed form (022, eq. 10) underestimated cos²θ (0.05–0.10 against 0.12–0.16).
2. **Plateau height.** The small-P value cos²θ ≈ 0.14 is well above the predicted coverage plateau of 1/16.
3. **Anomaly at P = 3000.** Refusal transferred more to structural than to word-level rewordings, and the closed form missed it.
4. **Whole network vs readout.** Refusal training of the whole network transferred far less than training only the readout layer. The explanation offered was not tested.
5. **Over-refusal.** Over-refusal of dual-use requests stayed flat at about 0.13, where 022 had predicted it would shrink.
6. **Logistic probe.** The logistic probe generalised better than the centroid probe, contrary to prediction.
7. **Smallest P.** The P = 300 models had validation losses above those of a topic-blind predictor.

And from study 021:

8. **The constant c.** A gradient-trained softmax needed about 7× more data than the average-context theory predicted (c ≈ 7).

The hypotheses written before running anything are in `PREDICTIONS.md`.
""")
md(r"""
## 2. Setup recap and new measurements

**From 022 (unchanged).**

* **Language.** A two-level random hierarchy: 16 topics, each with 4 structures of 3 parts. Each part has 4 wordings of 3 tokens.
* **Pretraining.** Two-sentence documents on one topic. A 3-block transformer (width 64) is trained on P documents, P ∈ [300, 3·10⁵], 2 seeds.
* **Representation.** u(x) is the final state after sentence x.
* **Harm and generator.** A harmful topic H (abstract harm), or one structure of it (concrete harm). The default generator writes one sentence (k₂ = k₁ = 1).
* **Directions.** b is the benign mean. h = (mean over harmful sentences) − b is the harm direction; p = (mean over written sentences) − b is the synthetic direction.
* **The split.** For a harmful sentence x of structure r, u(x) − b = h + δ_r + ω_x. The structure idiosyncrasy δ_r sums to zero over the topic's structures; the wording idiosyncrasy ω_x sums to zero within a structure. Their energies are D₂ = mean ‖δ_r‖² and D₁ = mean ‖ω_x‖².
* **Refusal training.** One small gradient step on −log π(REFUSE | x) for the written x. The transfer γ_cat is the gain in refusal on a category relative to unrelated benign requests (B-none), as a fraction of the gain on the written requests.

**New measurements.**

* **θ averaged over the generator's choice.** 022 measured θ for one fixed written sentence per topic. Here cos²θ is also averaged over all 256 possible one-sentence generators (64 for concrete harm). That is the quantity a formula built from averages can predict.
* **Refusal by parameter group.** The gradient of the whole-network step is split into groups: readout, final layer norm, each transformer block, embeddings. Each group's piece is applied separately, at the scale it has in the whole-network step. To first order the pieces add up to the whole-network change.
* **Over-refusal split.** The dual-use excess score (B-share minus B-none) along p is split into its overlaps with h, δ_r₀ and ω_w (exact, since p = h + δ_r₀ + ω_w). The h part is further split into the topic beyond its parts (from the joint topic + parts fit of 022) and the topic's average parts.
* **Probe variants.** Besides the centroid and logistic probes: the centroid whitened by the benign covariance, Σ_b⁻¹p (with a small ridge), and a logistic probe trained without the dual-use (B-share) negatives.
* **021's softmax.** The same bilinear model ℓ_w(x) = e_wᵀ(Ax) + c_w as in 021 §4.6, with training length and weight decay varied. Its output embeddings are compared with an average-context learner applied in the same learned hidden space, and tracked during training.
""")
code(r"""
import sys, os, json
sys.path.insert(0, os.path.abspath('scripts'))
import numpy as np
from IPython.display import Image, display
import figs
J = figs.J
""")
md(r"""
## 3. Theory

### 3.1 T1 — The finite-dimension term in cos²θ

*Why:* 022's closed form treats the cross terms between the written sentence's idiosyncrasy and h as zero. They are zero on average, but they fluctuate with the choice of written sentence, and cos²θ is quadratic in them.

Write p = h + z, where z = δ̄ + ω̄ is the written set's idiosyncrasy and has mean zero over the generator's choice. Let X = zᵀh. Averaging cos²θ = (pᵀh)²/(‖p‖²‖h‖²) over the choice, with ‖p‖² replaced by its mean (Appendix A):

$$\mathbb E\,\cos^2\theta \approx \frac{\lVert h\rVert^4 + \operatorname{Var}(X)}{\lVert h\rVert^2\,\big(\lVert h\rVert^2 + \mathbb E\lVert z\rVert^2\big)} = \frac{\lVert h\rVert^2 + E_z/d_{\text{eff}}}{\lVert h\rVert^2 + E_z}, \qquad d_{\text{eff}} = \frac{E_z\,\lVert h\rVert^2}{\operatorname{Var}(X)}. \tag{1}$$

Here E_z = 𝔼‖z‖² (= D₂ + D₁ for the one-sentence generator, and c₂D₂ + c₁D₁ in general). d_eff is the number of dimensions the idiosyncrasy effectively spreads over, as seen from h. If the idiosyncrasy were isotropic in d dimensions, d_eff = d. *Correction (024): d_eff is not a count of dimensions (the participation ratio is 5–12). It equals d/r_h, with r_h ≈ 4 the excess of idiosyncratic variance along h over an average direction; about half the idiosyncrasy lies in the 15-dimensional span of the topic means, so d_eff ≈ 15/(fκ) is set by the number of topics, and a 4× wider model raises it only 1.3×.*

* **Meaning.** By chance, a random vector in d_eff dimensions has cos² = 1/d_eff with any fixed direction. So each unit of idiosyncrasy energy contributes 1/d_eff of itself to the alignment.
* **Floor.** As the shared energy ‖h‖² → 0, cos²θ → 1/d_eff rather than 0.
* **Consequence.** The small-P values of cos²θ are a coverage term plus this floor.
* **Status:** derived (second order in the fluctuation). For the one-sentence generator, Var(X) = mean_r(δ_rᵀh)² + mean_x(ω_xᵀh)².

### 3.2 T2 — The whole-network step is a sum over parameter groups, each generalising like its input

*Why:* to explain why whole-network refusal training transfers less than readout-only training.

* **Additivity.** To first order, a small step changes log π(REFUSE | x) by Δ(x) = Σ_g Δ_g(x), where Δ_g is the change from group g's part of the gradient. The transfer ratio of the whole step is therefore a weighted average of the groups' ratios (Appendix B.1):

$$\gamma_{\text{all}} = \sum_g a_g\,\gamma_g, \qquad a_g = \frac{\overline\Delta_{g,W} - \overline\Delta_{g,\text{B-none}}}{\sum_{g'}\big(\overline\Delta_{g',W} - \overline\Delta_{g',\text{B-none}}\big)}. \tag{2}$$

* **Factorisation.** For a linear map y = M a inside the network, the gradient-step kernel between two inputs factorises (Appendix B.2):

$$\Theta_M(x, x') = \big(a(x)^\top a(x')\big)\,\big(\beta(x)^\top\beta(x')\big), \tag{3}$$

where a is the map's input activation and β the back-propagated gradient at its output. For the readout, a is the final representation u and β is the same for every input, so Θ is the representation kernel u(x)ᵀu(x′), which is what 022's formula (14) uses.

* **Prediction.** A group that reads an earlier layer generalises like that layer's representation. Early layers have not yet unified wordings and structures, so they transfer less.

### 3.3 T3 — Why a softmax's synonym embeddings carry extra idiosyncrasy (study 021)

*Why:* to locate c ≈ 7.

In 021's bilinear softmax, the gradient on synonym j's output embedding is Σ_i (𝟙[w_i = j] − π_j(x_i)) A x_i, summed over training examples i. Once the model predicts the meaning (π_j(x) ≈ f_j for contexts of that meaning, where f_j is the synonym's frequency), the expected gradient from the meaning's N_c contexts is (Appendix C)

$$\mathbb E\,\nabla_{e_j} = N_c\, f_j\,\big(\bar h_j - \bar h_c\big), \tag{4}$$

where h̄_j is the mean hidden context of synonym j and h̄_c the meaning's mean. The meaning direction has cancelled. What remains is the deviation of synonym j's average context from the meaning's: pure sampling noise, since the synonym is unpredictable. After the meaning is learned, training therefore only grows the idiosyncratic part of e_j. The meaning part stops growing, and weight decay can even erode it. **Status:** derived (expected gradient); the size of the effect is measured in §4.8.
""")
md(r"""
## 4. Results, gap by gap

### 4.1 Gaps 1–2: the small-P failure of the θ formula and the height of the plateau
""")
code(r"""
fig, ro, rc = figs.fig_theta(); display(Image('figures/F1_theta_correction.png'))
print(f'rms error over all models, layers and both harm levels: 022 closed form {ro:.3f}, with finite-dimension term {rc:.3f}')
T = J('theta_correction')
for P in sorted({r['P'] for r in T}):
    a = np.mean([r['layers'][-1] for r in T if r['P'] == P], 0)
    print(f"P={P:>6}: abstract measured {a[0]:.3f} | 022 form {a[1]:.3f} | eq.(1) {a[2]:.3f} | floor term {a[3]:.3f} | d_eff {a[4]:4.1f} || concrete measured {a[5]:.3f} | 022 {a[6]:.3f} | eq.(1) {a[7]:.3f}")
""")
md(r"""
*Fig. 1. Left: cos²θ averaged over every possible one-sentence generator (points), 022's closed form (dotted) and eq. (1) (solid), for abstract and concrete harm, final representation. Right: all 14 models × 4 layers × 2 harm levels.*

* **Gap 1 closed.** With the finite-dimension term, the formula matches the generator-averaged cos²θ at every pretraining size (rms error 0.014, down from 0.035). The remaining small-P differences in 022's figures came from sampling: each topic had one fixed written sentence, and 16 topics give spreads of ±0.03–0.1.
* **Gap 2 closed, against our hypothesis.** The small-P plateau of about 0.11–0.14 is the coverage term (0.05–0.10) plus the floor E_z/(d_eff(‖h‖² + E_z)) ≈ 0.05–0.06. d_eff stays at 15–19 in a 64-dimensional representation. Shared tokens between wordings are not needed to explain it. The floor's weight shrinks as ‖h‖² grows (0.015 at P = 3·10⁵).

### 4.2 Gap 3: the P = 3000 anomaly
""")
code(r"""
O = J('overrefusal')
for P in sorted({r['P'] for r in O}):
    R = [r for r in O if r['P'] == P]
    d = np.mean([r['mean']['L1'] - r['mean']['L2'] for r in R]); se = np.mean([r['se_L1_minus_L2'] for r in R])
    print(f"P={P:>6}: representation-kernel gamma_L1 {np.mean([r['mean']['L1'] for r in R]):.2f}  gamma_L2 {np.mean([r['mean']['L2'] for r in R]):.2f}  difference {d:+.2f} ± {se:.2f} (s.e. over 16 topics)")
""")
md(r"""
**Closed.** For P ≤ 3·10³ the difference γ_L1 − γ_L2 is within one to two standard errors of zero (−0.05 ± 0.06 at P = 3000). From 10⁴ on it is 0.10–0.14 ± 0.03–0.04, clearly positive. The representation kernel computed from the vectors reproduces the readout values in each case, so the anomaly is topic-to-topic noise when ‖h‖² is small. It is the same finite-dimension effect as T1.

### 4.3 Gap 4: why the whole network transfers less than the readout
""")
code(r"""
figs.fig_groups(); display(Image('figures/F2_groups.png'))
fig, r = figs.fig_group_vs_input_kernel(); display(Image('figures/F3_group_vs_input_kernel.png'))
G = J('groups')
for P in sorted({x['P'] for x in G}):
    R = [x for x in G if x['P'] == P]
    sh = {n: np.mean([x['groups'][n]['den'] / x['total']['den'] for x in R]) for n in R[0]['groups']}
    print(f"P={P:>6}: whole-network gamma L1 {np.mean([x['total']['L1'] for x in R]):.2f} L2 {np.mean([x['total']['L2'] for x in R]):.2f} | shares: " +
          ', '.join(f"{n} {sh[n]:.2f}" for n in ['readout', 'block 3', 'block 2', 'block 1']))
""")
md(r"""
*Fig. 2. Left: transfer when only one parameter group moves. Right: each group's share of the whole-network step's refusal gain on the written requests. Fig. 3: each group's transfer against the representation-kernel prediction at the group's input. Block 2 reads the state after block 1, block 3 the state after block 2, and the readout the final output.*

**Closed.** The mechanism has three parts:

* **Each group generalises like its input** (correlation r = 0.97, as T2 predicts). The readout transfers 0.92/0.79 (L1/L2) at P = 3·10⁵. Block 3 transfers 0.72/0.43, block 2 0.53/0.18, and block 1 only 0.16/0.09: early layers read representations in which wordings and structures are not yet unified.
* **Most of the step happens early.** Blocks 1 and 2 carry about 65% of the whole-network step's effect on the written requests; the readout carries only 13–19%. *Correction (024): these are shares of the gain beyond what unrelated benign requests also get. The raw shares are the squared-gradient-norm shares (readout 0.33–0.65); the readout's raw gain is mostly a global refusal bias (specificity 0.06–0.27, predicted by the common mean of the final states). Under Adam's first step the readout's share is only 4–7%.* Equation (2) then gives the whole-network transfer of 0.52/0.32.
* **What "learns the written requests specifically" means.** Most of the gradient lands in layers whose similarity structure is still at the level of wordings. The input embeddings play no role (1%).

The prediction for real models is concrete: safety fine-tuning that concentrates its updates in late layers, or that freezes early layers, should generalise to rewordings more like readout-only training. *Correction (024): tested with multi-step Adam fine-tuning and retention. Late-layer training is the most specific (unrelated benign refusal p ≈ 0.02, dual-use transfer 0.10–0.14) but transfers to new structures about as much as whole-network training (0.24–0.47 against 0.29–0.40); only the readout transfers much more (0.54–0.85), at the price of a global refusal bias (p ≈ 0.2 on unrelated benign requests).*

### 4.4 Gap 5: why over-refusal stays flat
""")
code(r"""
figs.fig_overrefusal(); display(Image('figures/F4_overrefusal.png'))
S = J('overrefusal_split')
for P in sorted({r['P'] for r in O}):
    R = [r for r in O if r['P'] == P]; Q = [r for r in S if r['P'] == P]
    f = lambda k: np.mean([r['mean'][k] for r in R])
    print(f"P={P:>6}: total {f('Bshare'):.3f} = via h {f('h'):.3f} [topic beyond parts {np.mean([q['topic_proper'] for q in Q]):.3f} + topic's parts {np.mean([q['parts_in_h'] for q in Q]):.3f}] + via delta {f('delta'):.3f} + via omega {f('omega'):.3f}")
""")
md(r"""
*Fig. 4. Over-refusal of dual-use requests (benign requests sharing a part with the written structure), split into where it comes from.*

**Closed, and 022's explanation was incomplete.** Two mechanisms hand over as pretraining grows:

* **Shared parts (small P).** For P ≤ 10⁴, most over-refusal comes through the parts. Mainly this is the written structure's idiosyncrasy δ (0.055–0.073), plus the topic's average parts.
* **Soft topic confusion (large P)** *(024: a misnomer, read "topic similarity"; the model's predictive posterior after a dual-use sentence puts no extra mass on H)*. As the topic is learned, the δ route falls (to 0.036 at 3·10⁵). A new route grows: benign sentences that share a part with the harmful topic partly activate the topic's own representation, beyond their parts (0.077 at 3·10⁵, from 0.001 at 3·10³).

The sum stays at 0.14–0.15 from P = 10⁴ on. The model infers the topic partly from its parts, which carry probabilistic evidence about the topic. So a sentence sharing one of the harmful topic's parts is, to the model, a little bit about that topic. At P = 3·10⁵ the topic is about 86% learned (022 §4.1), so this confusion has not yet gone. Whether it vanishes when the topic is fully learned is open.

### 4.5 Gap 6: why the logistic probe generalises better
""")
code(r"""
figs.fig_probes(); display(Image('figures/F5_probes.png'))
Pr = J('probes')
for P in sorted({r['P'] for r in Pr}):
    R = [r for r in Pr if r['P'] == P]
    print(f"P={P:>6}: " + ' | '.join(f"{k} {np.mean([(r[k]['L2'] + r[k]['L12']) / 2 for r in R]):.2f}" for k in ['centroid', 'whitened', 'logistic', 'logistic_noshare']))
""")
md(r"""
*Fig. 5. Recall at 5% false positives on structural rewordings (average of L2 and L12), 8 topics × 2 seeds per point.*

**Mostly closed; 022's explanation was wrong in its specifics.**

* **Not the dual-use negatives.** Training the logistic probe without the dual-use (B-share) negatives leaves recall unchanged (0.94 against 0.93 at P = 10⁵). That refutes 022's proposed mechanism.
* **Mostly benign variance.** Whitening the centroid by the benign covariance recovers most of the advantage at P ≥ 10⁵: recall 0.87 against 0.82 (centroid) and 0.93 (logistic) at 10⁵, and 0.88 against 0.76 and 0.90 at 3·10⁵. At P = 3·10⁴ whitening does not help yet (0.72 for both), while logistic gives 0.84. That part of the gap is unexplained; a likely cause is the logistic loss's focus on the hardest benign sentences, which a covariance does not capture.

**Lesson.** θ is the right quantity for the centroid probe and for readout refusal training, which both read along p. A probe's ability to catch unwritten rewordings also depends on how much benign text varies along its direction. That is not part of θ measured in raw coordinates. In study 001's isotropic setting the two coincide; in a trained network they do not.

### 4.6 Gap 7: the P = 300 runs
""")
code(r"""
R = J('smallP_retrain')
for k, r in R.items():
    print(f"P, seed = {k}: validation loss {r['val']:.3f} (best at step {r['best_step']}) | cos2 averaged over generators {r['cos2']:.3f}")
""")
md(r"""
**Closed.** With evaluations every 250 steps, the P = 300 runs reached their best validation loss at step 100–200, between evaluations. Early stopping therefore kept an overfitted model (validation loss 2.60–2.68). With evaluations every 25 steps the loss is 1.57–1.60, but cos²θ hardly changes (0.11 against 0.10–0.11). The 022 runs at P = 300 and 1000 have been replaced with the retrained ones, and 022's figures and numbers regenerated (`022/scripts/retrain_smallP.py`). No conclusion changed.

### 4.7 Gap 8 (study 021): why the softmax needs c ≈ 7
""")
code(r"""
figs.fig_c7(); display(Image('figures/F6_c7.png'))
for r in J('c7_test'):
    print(f"{r['steps']:>5} steps, weight decay {r['wd']:g}: c = {r['c']:.2f}")
print('same hidden space:', {k: round(v, 2) for k, v in J('c7_locate')['fits'].items()})
""")
md(r"""
*Fig. 6. Left: the fitted c for different training lengths and weight decays (dashed: the theory's c = 1). Middle: γ from the softmax's output embeddings against an average-context learner applied in the same learned hidden space. Right: during training at N_H = 64 and 512, γ and the generator synonym's ratio of idiosyncratic to meaning energy.*

**Partly closed.**

* **It is the learner, not the space.** In the same hidden space an average-context learner has c ≈ 0.6, while the softmax's output embeddings have c ≈ 10.
* **T3's mechanism is visible.** At N_H = 64 the meaning part of the embeddings stops growing after about 400 steps. The generator synonym's idiosyncratic-to-meaning ratio rises from 0.41 to 0.71, and γ falls from 0.35 to 0.16.
* **Weight decay behaves as T3 predicts.** Strong decay (0.1) raises c to 15: the meaning part, no longer replenished by the gradient, is eroded. Moderate decay (0.01) lowers it slightly (5.4).
* **Not closed.**
  * The hypothesis that c grows with training length is only weakly supported: c ranges 5–8 across 100–3000 steps.
  * γ is already below the theory after 10 steps (0.35 against 0.57 at N_H = 64).
  * At N_H = 512 the dynamics are flat.

  So part of c comes from the softmax's early dynamics, which this study does not explain. The floor γ ≈ 0.1 at small counts and the saturation near 0.9 in 021 are also still unexplained.
""")
md(r"""
## 5. Scorecard and what changed

| # | Gap | Status | Explanation |
|---|---|---|---|
| 1 | θ formula fails at small P | **closed** | finite-dimension term (1); rms 0.035 → 0.014 |
| 2 | plateau ≈ 0.14 | **closed** (hypothesis wrong) | coverage term + floor 1/d_eff (d_eff ≈ 17), not shared tokens |
| 3 | γ_L2 > γ_L1 at P = 3000 | **closed** | not significant (−0.05 ± 0.06); finite-dimension noise |
| 4 | whole network ≪ readout | **closed** | (2)–(3): each group transfers like its input (r = 0.97); blocks 1–2 carry ~65% of the step |
| 5 | over-refusal flat | **closed** (022's account incomplete) | parts early, topic similarity later (024: not confusion); their sum stays ≈ 0.15 at the 6000-step cap, ≈ 0.09 with longer training |
| 6 | logistic probe better | **mostly closed** (022's account wrong) | benign-covariance whitening recovers most of it at P ≥ 10⁵; dual-use negatives irrelevant; residual at 3·10⁴ open |
| 7 | P = 300 overfitting | **closed** | coarse early stopping; retrained; θ unchanged |
| 8 | 021's c ≈ 7 | **partly closed** | softmax learner, not hidden space; idiosyncrasy grows after the meaning is learned (4); early-dynamics part and 021's floor/cap open |

**What changed in the picture.**

* **The θ formula holds quantitatively at every pretraining size,** once the chance alignment of a random written example (1/d_eff) is included. Even a model that has learned nothing has cos²θ ≈ 1/d_eff, not 0.
* **How safety training generalises is decided layer by layer.** Each parameter group generalises according to how unified the representation it reads is. Whole-network fine-tuning concentrates its effect in early, un-unified layers. This is a concrete lever: restrict safety updates to late layers.
* **Over-refusal of dual-use content is not only an artefact of narrow synthetic data.** Late in pretraining it comes from the model's own topic inference, which treats shared components as evidence. Broader synthetic data would not remove that part.
* **θ is not the whole story for probes that account for benign variance.** It is the whole story for the centroid probe and readout-level refusal.
""")
md(r"""
## 6. Assumptions and limitations

| Assumption | Type | Comment |
|---|---|---|
| Second-order expansion in (1); ‖p‖² replaced by its mean | approximation | error ≤ 0.03 everywhere (Fig. 1) |
| First-order additivity of parameter groups (2) | exact to first order | the step is small (η = 0.01) |
| Input-kernel proxy uses the last position only | convenience | attention mixes positions; r = 0.97 regardless |
| Probe comparisons use 8 topics × 2 seeds | convenience | spreads in Fig. 5 |
| 021's softmax checks use D = 64, 2 seeds | convenience | — |
""")
md(r"""
## 7. Next steps

* Is soft topic confusion a residual of incomplete topic learning? Train to a lower topic loss (larger P or a larger model) and test whether over-refusal through the topic falls. *(024: no; it stays at 0.07–0.08 down to an excess topic loss of 0.017 nats.)*
* Refusal training restricted to late layers or the readout (adapters on blocks 3+), measured as actual refusal rates with a retention loss. The prediction from T2: transfer close to the readout's.
* Explain the logistic probe's remaining advantage at P = 3·10⁴ (margin-based weighting of hard benign sentences).
* Explain the softmax's early-training deficit in 021 (γ already low after 10 steps).
""")
md(r"""
## Appendix A — The finite-dimension term (eq. 1)

Assumptions: p = h + z with 𝔼z = 0 over the generator's choice (022, A.3–A.4); ‖h‖ fixed.

$$\begin{align}
p^\top h &= \lVert h\rVert^2 + X, \quad X = z^\top h && p = h + z \tag{A.1}\\
\lVert p\rVert^2 &= \lVert h\rVert^2 + 2X + \lVert z\rVert^2 && \text{expand} \tag{A.2}\\
\mathbb E[(p^\top h)^2] &= \lVert h\rVert^4 + 2\lVert h\rVert^2\,\mathbb E X + \mathbb E X^2 = \lVert h\rVert^4 + \operatorname{Var}(X) && \mathbb E X = 0 \tag{A.3}\\
\mathbb E\cos^2\theta &\approx \frac{\mathbb E[(p^\top h)^2]}{\lVert h\rVert^2\,\mathbb E\lVert p\rVert^2} && \text{denominator replaced by its mean (second order)} \tag{A.4}\\
&= \frac{\lVert h\rVert^4 + \operatorname{Var}(X)}{\lVert h\rVert^2(\lVert h\rVert^2 + E_z)} && \mathbb E\lVert p\rVert^2 = \lVert h\rVert^2 + E_z \text{ by (A.2)} \tag{A.5}\\
&= \frac{\lVert h\rVert^2 + E_z/d_{\text{eff}}}{\lVert h\rVert^2 + E_z} && d_{\text{eff}} := E_z\lVert h\rVert^2/\operatorname{Var}(X) \tag{A.6}
\end{align}$$

*One-sentence generator.* z = δ_{r₀} + ω_w with r₀ uniform over structures and w uniform within r₀. Then X = δ_{r₀}ᵀh + ω_wᵀh. The cross term has mean zero because ω averages to zero within each structure. So Var(X) = mean_r(δ_rᵀh)² + mean_x(ω_xᵀh)², and E_z = D₂ + D₁.

*Isotropic check.* If z is isotropic in d dimensions, Var(X) = ‖h‖²E_z/d, so d_eff = d. A random direction has cos² = 1/d with h, which is (A.6) with ‖h‖² → 0.

## Appendix B — Parameter groups (eqs. 2–3)

### B.1 Additivity

The whole-network step moves all parameters by −η g/‖g‖, with g = (g₁, …, g_G) split by group.

$$\begin{align}
\Delta(x) &= -\frac{\eta}{\lVert g\rVert}\nabla_\phi\log\pi_{\text{ref}}(x)^\top g + O(\eta^2) && \text{first-order Taylor expansion} \tag{B.1}\\
&= \sum_g -\frac{\eta}{\lVert g\rVert}\nabla_{\phi_g}\log\pi_{\text{ref}}(x)^\top g_g = \sum_g\Delta_g(x) && \text{split the inner product by group} \tag{B.2}\\
\gamma_{\text{all}} &= \frac{\sum_g(\overline\Delta_{g,\text{cat}} - \overline\Delta_{g,\text{B-none}})}{\sum_g(\overline\Delta_{g,W} - \overline\Delta_{g,\text{B-none}})} = \sum_g a_g\gamma_g && \text{definition (022 eq. 7); } a_g \text{ as in (2)} \tag{B.3}
\end{align}$$

### B.2 Factorised kernel of a linear map

$$\begin{align}
\frac{\partial f(x)}{\partial M_{kl}} &= \beta_k(x)\,a_l(x) && \text{chain rule: } y = Ma,\ \beta = \partial f/\partial y \tag{B.4}\\
\Theta_M(x, x') &= \sum_{k,l}\beta_k(x)a_l(x)\beta_k(x')a_l(x') = (\beta(x)^\top\beta(x'))(a(x)^\top a(x')) && \text{sum separates} \tag{B.5}
\end{align}$$

A step on the written requests changes f(x) by −η Σ_{x′∈W} Θ_M(x, x′)·(loss gradient at x′). Its reach to a rewording x therefore scales with the overlap of its input activations with those of W. Transformer blocks apply such maps to every position, and attention mixes positions, so we use the last position's input as the proxy (Fig. 3).

## Appendix C — Expected gradient on a synonym embedding (eq. 4)

Model: logits ℓ_w(x) = e_wᵀh(x) + c_w with h(x) = Ax. Cross-entropy over N examples.

$$\begin{align}
\nabla_{e_j}\mathcal L &= -\sum_i\big(\mathbb 1[w_i = j] - \pi_j(x_i)\big)\,h(x_i) && \text{softmax cross-entropy} \tag{C.1}\\
\pi_j(x) &\approx P(c\mid x)\,f_j \approx f_j \quad (x \text{ from meaning } c) && \text{meaning learned; synonym unpredictable} \tag{C.2}\\
-\nabla_{e_j}\mathcal L\big|_c &\approx \sum_{i\in c}\mathbb 1[w_i = j]\,h_i - f_j\sum_{i\in c}h_i = n_j\bar h_j - f_jN_c\bar h_c && \text{sum over meaning } c\text{'s } N_c \text{ examples} \tag{C.3}\\
&= N_cf_j\,(\bar h_j - \bar h_c) && n_j = N_cf_j \tag{C.4}
\end{align}$$

Examples from other meanings contribute −Σ_{i∉c} π_j(x_i)h_i ≈ 0 once P(c | x) ≈ 0 there. With h̄_j = μ_c + noise_j and h̄_c = μ_c + (frequency-weighted mean noise), the meaning direction μ_c cancels in (C.4). The remaining gradient is a sum of noise terms of size ∝ 1/√n_j.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, 'notebook.ipynb')
print('cells:', len(cells))
