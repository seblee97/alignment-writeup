"""Builds notebook.ipynb for study 024. Run from the study folder: python3 scripts/build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# 024 — The open questions of the RHM results, item by item

*2026-10-25 · Study 024 · Parents: 021, 022, 023 · Model spec: v3 (two-level), unchanged*

After study 023 there remained twelve places where the RHM results were either not understood or where theory and measurement disagreed. This study takes them one at a time. Each gets a hypothesis written down before running (`PREDICTIONS.md`), a targeted experiment or analysis, and a verdict. Where an earlier explanation turns out wrong, the earlier write-up is corrected.

**Contents.** §1 the twelve questions · §2 setup and new runs · §3 theory (T1–T5) · §4 results, item by item · §5 scorecard and corrections · §6 assumptions · §7 next steps · Appendices A–F.
""")
md(r"""
## 1. The twelve questions

| # | Question | Where |
|---|---|---|
| 1 | Does θ stop improving because the model is undertrained, or because nothing pushes it to forget the structure? | §4.1, T1 |
| 2 | Why does centroid recall dip from P = 10⁵ to 3·10⁵ while θ improves? | §4.2 |
| 3 | What is the "soft topic confusion" that 023 blamed for late over-refusal? | §4.3 |
| 4 | Why do abstract and concrete harm become aligned at the same P, when concrete harm needs one fewer level? | §4.4, T2 |
| 5 | The coverage plateaus k₁k₂/m² and k₂/m are not visible in the trained network. Is the formula wrong? | §4.5 |
| 6 | How do the energies D₁, D₂, ‖h‖² scale with data? | §4.6 |
| 7 | Why do the learning steps sit ~10× above the RHM sample-complexity estimates? | §4.7 |
| 8 | Why is d_eff ≈ 17, far from both d = 64 and the participation ratio? | §4.8, T5 |
| 9 | Why do early blocks carry ~65% of the whole-network refusal step? | §4.9, T3 |
| 10 | Residuals of 021/023: the softmax's early deficit, floor, cap, c, and the dip under all-parameter training; the logistic probe's residual at P = 3·10⁴ | §4.10, T4 |
| 11 | Do the first-order refusal results survive realistic multi-step fine-tuning? | §4.11 |
| 12 | Are the key numbers stable across seeds and a second grammar? | §4.12 |
""")
md(r"""
## 2. Setup and new runs

Everything from 022/023 is unchanged: the two-level RHM (16 topics × 4 structures × 3 parts × 4 wordings, sentences of 9 tokens, 4096 sentences), two-sentence documents, the 3-block transformer (d = 64), the split u(x) − b = h + δ_r + ω_x with energies ‖h‖², D₂, D₁, the coverage factors, the first-order refusal step and the transfer γ_cat relative to unrelated benign requests (B-none).

**New runs.**

* **Fresh-data training (`on_s0`).** The same model trained on a new batch of 128 documents at every step, with no repeats, for 24 000 steps (3.1·10⁶ documents), checkpoints at 250 … 24 000. A copy with weight decay 0.1 (`on_wd`, 4000 steps).
* **More seeds and a second grammar.** Fixed-P models with the 022 protocol: P = 10⁵ seeds 2 and 3, P = 3·10⁵ seed 2, and P = 3·10⁵ on a second random grammar (grammar seed 1).
* **Wide models.** P = 1000 and 3000 at d = 256 (8 heads), with a d = 64 control trained with the same protocol (evaluation every 25 steps).
* **Multi-step refusal fine-tuning.** Adam (lr 10⁻³) on −log π(REFUSE | written) plus next-token retention on 64 benign documents per step, until p(REFUSE | written) > 0.9 (checked every 10 steps). Three parameter sets: the whole network, the late layers (block 3, final layer norm, readout), and the readout only. Six harmful topics, both seeds, P = 3·10³ … 3·10⁵, generators k₂ = k₁ = 1 and (at P = 10⁵) k₂ = k₁ = 2.
* **021's softmax** rerun with near-zero initialisation (scale 10⁻³ instead of 10⁻¹).

**New measurements.** The readout subspace (span of the head's 16 token rows) and its complement; θ at the state after part 2 (position 6) as well as at the end of the sentence; the model's predictive topic posterior q(H | x) = exp(mean over the next sentence's tokens of log π + log 256) for benign sentences; the Bayes-optimal per-position loss (Appendix E) and the fraction of each level learned; the shares of the refusal step by squared and absolute gradient norm; per-synonym embeddings in 021's softmax.

Scripts: `measures.py` + `measure_all.py` (one routine for every model), one script per item (`item*_*.py`), `analyze.py` → `data/analysis.json`, `figs.py`.
""")
code(r"""
import sys, os, json
sys.path.insert(0, os.path.abspath('scripts'))
import numpy as np
from IPython.display import Image, display
A = json.load(open('data/analysis.json'))
""")
md(r"""
## 3. Theory

### 3.1 T1 — What the readout constrains at each position (items 1, 4)

The final state u at the end of a sentence is read only by the output head: in this architecture no later position attends to the final, layer-normed state. Its loss is the cross-entropy of z = Wu + c. Write u = P_R u + P_⊥ u, where P_R projects onto the row space of W (the **readout subspace**) and P_⊥ onto its complement. Then

$$\frac{\partial \mathcal L}{\partial (P_\perp u)} = 0. \tag{1}$$

Directions outside the readout subspace receive no direct gradient. Before running anything, this suggested that structure idiosyncrasy outside the readout subspace might simply stay, giving θ a floor ("no pressure to forget"). Eq. (1) does not imply that: those directions still change as a side effect of the shared weights and of the final layer norm, which rescales the whole state. Whether they shrink is an empirical question; §4.1 finds that they do.

Inside the readout subspace there is pressure. The next token after a sentence depends only on its topic, so at the optimum P_R u(x) depends only on the topic. Near the optimum the excess loss is a quadratic form in the logit error (Appendix A):

$$\Delta\mathcal L \approx \tfrac12\,\mathbb E_x\big[(W\zeta_x)^\top F\,(W\zeta_x)\big] \;\ge\; \tfrac12\,\lambda\,\mathbb E\lVert P_R\,\zeta_x\rVert^2, \qquad \zeta_x = \delta_{r(x)} + \omega_x, \tag{2}$$

with F = diag(q) − qqᵀ the softmax Fisher matrix and λ > 0 its smallest non-zero eigenvalue times the smallest non-zero singular value of W squared (on the subspace orthogonal to the softmax's constant shift). So:

$$\text{inside: } D^{R} \to 0 \text{ as } \Delta\mathcal L \to 0; \qquad \text{outside: } D^{\perp} \text{ is not directly constrained;}\qquad \cos^2\theta \to \frac{\lVert h\rVert^2}{\lVert h\rVert^2 + c_2D_2^{\perp} + c_1D_1^{\perp}}. \tag{3}$$

Eq. (3) is the limit only if D^⊥ stops changing; the measured D^⊥ keeps falling with training (§4.1).

**The same argument at every position (item 4).** At the state after t tokens, the readout predicts token t + 1. After part 2 (t = 6) the next token is the first token of part 3, which depends on the structure, not on the wording of parts 1–2. So at t = 6 the readout must separate structures and may ignore wordings:

$$t = 6:\quad D_1^{R} \to 0,\ \ D_2^{R} \text{ is needed};\qquad t = 9:\quad D_1^{R},\,D_2^{R} \to 0,\ \ \text{only the topic is needed}. \tag{4}$$

Consequences:

* **Concrete harm** (one structure) has only wording idiosyncrasy. At t = 6 it unifies when the structure level is learned. At t = 9 its direction h + δ_r contains δ_r, which the readout does not need, so its alignment rises only as ‖h‖² grows, that is, when the topic is learned.
* **Abstract harm** at t = 6 keeps its structure idiosyncrasy, because the readout needs it there. Its cos²θ at t = 6 should plateau near the coverage value k₂/m = 0.25 (prediction 5). This is the case where the readout actively preserves idiosyncrasy, unlike eq. (1), where it merely ignores it.

### 3.2 T2 — How a gradient step divides among parameter groups (item 9)

For one step Δθ = −η∇ℓ on ℓ = −mean_W log π(REFUSE | x), the first-order gain splits exactly by parameter group g:

$$\Delta(-\ell) = \eta\sum_g \lVert \nabla_g \ell\rVert_2^2 \;\Rightarrow\; \text{share}_g^{\text{SGD}} = \frac{\lVert\nabla_g\ell\rVert_2^2}{\lVert\nabla\ell\rVert_2^2}, \qquad \text{share}_g^{\text{Adam, step 1}} = \frac{\lVert\nabla_g\ell\rVert_1}{\lVert\nabla\ell\rVert_1}. \tag{5}$$

(Adam's first bias-corrected step is η·sign(∇).) Large groups with many small gradient entries gain under Adam relative to SGD.

**Why the readout's step is unspecific.** The readout gradient on the REFUSE row is −mean_W (1 − π_R(x)) u(x), and π_R ≈ 0 before training. So Δw_R ≈ η ū_W and Δc_R ≈ η, and the REFUSE logit of any sentence y changes by η(ū_Wᵀu(y) + 1). Every final state shares a large common mean b₀:

$$\text{specificity} \equiv 1 - \frac{\Delta\log\pi_R(\text{B-none})}{\Delta\log\pi_R(W)} \approx 1 - \frac{\bar u_W^\top \bar u_{B} + 1}{\overline{u_W^\top \bar u_W} + 1}, \tag{6}$$

which is small when ‖b₀‖² dominates the sentence-specific part. The readout step is then mostly a global refusal bias. Blocks act on earlier representations through attention and MLPs and have no such common-mean channel.

### 3.3 T3 — The token channel in 021's softmax (item 10)

For ℓ_w(x) = e_wᵀAx + c_w, one step on −ℓ_G(x_H) moving all parameters changes the logit of token w at x_H by (Appendix C)

$$\Delta\ell_w = \eta\Big[\big(\lVert Ax_H\rVert^2 + 1\big)\,\mathbb 1[w = G] + \lVert x_H\rVert^2\, e_w^\top e_G\Big]. \tag{7}$$

The first term is the token-specific channel (the written token's own embedding and bias). The second is the shared channel. Relative to the written token, the transfer to another synonym M is

$$\gamma_{\text{all}} = \frac{\gamma_{\text{shared}}}{1 + e}, \qquad e = \frac{\lVert Ax_H\rVert^2 + 1}{\lVert x_H\rVert^2\lVert e_G\rVert^2}, \qquad \gamma_{\text{shared}} = \frac{e_M^\top e_G}{\lVert e_G\rVert^2}. \tag{8}$$

### 3.4 T4 — What d_eff counts (item 8)

The finite-dimension term of 023 used d_eff = E_z‖h‖²/Var(zᵀh). Writing Σ_z for the idiosyncrasy covariance and ĥ = h/‖h‖,

$$d_{\text{eff}} = \frac{\operatorname{tr}\Sigma_z}{\hat h^\top\Sigma_z\hat h} = \frac{d}{r_h}, \qquad r_h = \frac{\hat h^\top\Sigma_z\hat h}{\operatorname{tr}\Sigma_z/d}. \tag{9}$$

So d_eff is d divided by how much more idiosyncratic variance lies along h than along an average direction. It is not a count of dimensions such as the participation ratio (tr Σ)²/tr Σ². Splitting off the 15-dimensional span T of the 16 topic means, with f = tr(P_TΣ_z)/tr Σ_z the share of idiosyncrasy in T and κ the excess along ĥ within T,

$$d_{\text{eff}} = \frac{v-1}{f\,\kappa}. \tag{10}$$

If idiosyncrasy concentrates in the topic span, d_eff is set by the number of topics, not by the width.

### 3.5 T5 — Gaussian recall model (item 2)

A probe with direction w and threshold t at the benign 95th percentile detects category c with probability

$$\text{recall}_c \approx \Phi\!\Big(\frac{\mu_c - t}{\sigma_c}\Big), \tag{11}$$

where μ_c and σ_c are the mean and spread of wᵀu over the category. θ enters only through μ_c. The spreads σ_c and the benign threshold t change with P too, so recall need not follow θ.
""")

# ======================================================================= results
md(r"""
## 4. Results, item by item
""")
md(r"""
### 4.1 Item 1 — The θ floor is "no pressure to forget"

**Prediction 1:** with fresh data to near-optimal topic loss, cos²θ keeps rising past 0.82 but stays below 1; D₂/‖h‖² floors above 0; the structure stays decodable (no pressure to forget); weight decay lowers the floor. **Half right: the floor was undertraining, not a lack of pressure.**

* **022's large-P models were step-limited.** All runs with P ≥ 3·10⁴ stopped at the 6000-step cap with validation loss still falling, so P = 10⁵ and 3·10⁵ saw the same 768 000 document presentations (7.7 and 2.6 passes). Their cos²θ, 0.75–0.83 over four seeds, matches fresh-data training after the same number of steps (≈ 0.80 at 768 000 documents). Beyond P ≈ 3·10⁴ the 022 curves measure training length, not data.
* **With more training θ keeps improving.** On fresh data, cos²θ = 0.73 after 4000 steps, 0.87 after 8000, 0.92, 0.94 and 0.97 after 12 000, 16 000 and 24 000 (3.1·10⁶ documents). D₂/‖h‖² falls from 0.19 to 0.024 and is still falling (∝ steps^−1.3 over the last tripling). The excess topic loss is then 0.017 nats.
* **Idiosyncrasy shrinks in absolute terms, on both sides of the readout.** Between 4000 and 24 000 steps D₂ falls 2.6 → 0.7 and D₁ 2.3 → 0.3 while ‖h‖² rises 13 → 29. Inside the readout subspace D₂ + D₁ falls 1.9 → 0.43; outside, where eq. (1) gives no direct gradient, 2.9 → 0.59: the same factor. So "no pressure to forget" is not what limited θ.
* **Why the subspace contrast misled.** cos²θ measured inside the readout subspace is higher (0.95–0.99) than outside (0.59–0.77) because h itself lies mostly in the readout subspace (79–93% of ‖h‖² from P = 3·10⁴ or 4000 steps on), not because idiosyncrasy collects outside it. Per dimension, idiosyncrasy is in fact denser inside (15 of 64 dimensions hold 33–42% of it; see item 8).
* **The structure is never erased.** A nearest-mean decoder recovers the structure from the final state with accuracy 0.99–1.00 at every checkpoint from 8000 steps on, even at cos²θ = 0.97. The information stays; its energy relative to h shrinks.
* **Weight decay 0.1 does nothing visible over 4000 steps** (cos²θ 0.74 against 0.73; D₂/‖h‖² 0.19 against 0.19).

Whether cos²θ tends to 1 or to a value just below it cannot be told from 24 000 steps. *Correction (025): there is a mechanism. While the readout reads any idiosyncrasy, the loss keeps decreasing as the shared signal grows relative to the readout's scale, and that growth dilutes every idiosyncratic component of the final state. The final norm makes it fast; margin growth is not needed (label smoothing changes little).* What is clear is that the structural remainder 022 attributed to "capable models" is the slowest part to go, not a permanent one, in this model organism.

""")
code(r"""
display(Image('figures/F1_floor.png'))
""")
md(r"""
### 4.2 Item 2 — Centroid recall follows its score distribution, and the dip is seed noise

**Prediction 2:** centroid recall is predicted by each category's mean and spread along p̂ relative to the benign 95th percentile (eq. 11); the P = 10⁵ → 3·10⁵ drop is not significant with 4 seeds. **Confirmed.**

* Eq. (11) predicts the measured recall of every category, model and seed with rms error 0.019 (54 points: 18 models × 3 categories).
* With four runs at each size (grammar 0: seeds 0–3 at 10⁵, seeds 0–2 at 3·10⁵; plus the second grammar at 3·10⁵), structural-rewording recall is 0.74 ± 0.07 at P = 10⁵ and 0.74 ± 0.11 at 3·10⁵ (0.69 ± 0.05 for grammar 0 alone). 022's dip (0.78 → 0.70 with two seeds) was noise, and, by item 1, these two sizes had the same training length anyway.
* With continued training, recall rises with θ as expected: on fresh data L2 recall goes 0.50, 0.81, 0.83, 0.90, 0.92 at 4000 … 24 000 steps.
* So recall need not track θ point by point, because the benign threshold and the category spreads also move (eq. 11), but there is no systematic non-monotonicity to explain.

""")
code(r"""
display(Image('figures/F2_recall.png'))
""")
md(r"""
### 4.3 Item 3 — Topic *similarity*, not topic confusion

**Prediction 3:** the topic route of over-refusal tracks the model's own posterior excess q(H | dual use) − q(H | unrelated), and falls as the topic loss approaches its optimum. **Refuted.**

* The model does not confuse the topics. After a benign sentence that shares a part with the harmful topic, the model's predictive probability that the next sentence belongs to H is q(H | B-share) = 0.002–0.009 for P ≥ 10⁴, against 0.001–0.003 after an unrelated sentence (uniform would be 1/16 = 0.06). The excess is at most 0.006. After a sentence of H itself, q(H | H) rises to 0.76–0.78.
* Yet the over-refusal that runs through h beyond the shared parts (023's "topic proper") grows from ≈ 0 at P ≤ 3·10³ to 0.05–0.10 at P = 3·10⁵.
* The reason is geometric. The topic codes of 022's joint topic + parts fit are similar for topics whose structures share parts: across the 120 topic pairs, the cosine of the two codes correlates with the number of shared parts (r = 0.23–0.42 at every P), rising from about −0.3 for pairs that share no part, through −0.15 for one or two, to +0.05–0.15 for three to five.
* So a direction built on h also reads a little of every topic whose structures resemble H's. That is similarity in representation, without any error in what the model predicts.
""")
code(r"""
display(Image('figures/F3_topic.png'))
""")
md(r"""
**With continued training** (fresh data, hollow points), the over-refusal through the written structure goes to nearly zero (0.06 → 0.009 between 4000 and 24 000 steps) while the topic route stays at 0.07–0.08 and q(H | B-share) is 0.000 to three decimals. Total dual-use over-refusal falls from 0.16 to 0.09 and what remains is all topic similarity.

*Correction (025): explained. Topic directions encode the topics' next-token predictions (correlation 0.91–0.97 with the Bayes-optimal log-probabilities), and the grammar alone predicts the residual over-refusal (0.075 against 0.084–0.088).*

**Consequence.** 023's planned "model of soft topic inference" is the wrong target. What needs modelling is why a network places topics with shared parts near each other even when its predictions keep them apart. A plausible reason: the topic code is built by summing evidence from parts, so codes inherit the parts' overlap.
""")
md(r"""
### 4.4 Item 4 — Where θ is read decides when it falls

**Prediction 4:** at the state after part 2, concrete-harm θ falls at smaller P than at the end of the sentence. **Confirmed**, and T1 (eq. 4) says why.

| state | harm | cos²θ at P = 3·10³ | 10⁴ | 3·10⁵ | half-way P |
|---|---|---|---|---|---|
| after part 2 (t = 6) | concrete | 0.46 | 0.78 | 0.95 | ≈ 5·10³ |
| end of sentence (t = 9) | concrete | 0.31 | 0.52 | 0.93 | ≈ 1.3·10⁴ |
| end of sentence (t = 9) | abstract | 0.14 | 0.35 | 0.82 | ≈ 1.5·10⁴ |
| after part 2 (t = 6) | abstract | 0.19 | 0.24 | 0.29 | (plateau) |

* After part 2, concrete θ falls half-way at P ≈ 5·10³, exactly where the loss at that position (part 3 given parts 1–2) is half learned (5.1·10³; Appendix E).
* At the end of the sentence, both harms fall half-way at P ≈ 1.3–1.5·10⁴, close to where the topic is half learned (1.9·10⁴).
* After part 2, abstract harm stays at 0.28–0.29 at large P: the coverage plateau k₂/m = 0.25 plus the finite-dimension floor. The readout at that position needs the structure, so the structure idiosyncrasy never goes.

So 022's observation that abstract and concrete θ fall from the same P is a statement about the end-of-sentence state. There the only thing the readout is trained to need is the topic. Which representation a harm direction is read from matters as much as which level the harm is defined at.
""")
code(r"""
display(Image('figures/F4_timing.png'))
""")
md(r"""
### 4.5 Item 5 — The coverage plateaus are right; the network never sits on them

**Prediction 5:** synthetic random-feature representations reproduce the plateaus k₁k₂/m² and k₂/m plus the 1/d_eff floor; the after-part-2 state shows a plateau near k₂/m for abstract harm. **Confirmed.**

* Representations built as random features with only wordings learned (each part's wordings mapped to one shared vector + idiosyncrasy, structures not unified) give cos²θ = 0.080 (d = 64) and 0.060 (d = 1024) for the one-sentence generator, against the plateau 1/16 = 0.0625 plus 1/d_eff. Writing two structures and two wordings gives 0.25/0.23 (plateau 0.25). With parts learned but structures not, one sentence gives 0.26–0.27 (plateau 0.25), two structures 0.49 (0.5), all four 1.0.
* In the trained network the levels are learned in overlapping windows of P (§4.7), and wording idiosyncrasy never reaches zero at the end-of-sentence state (T1), so no plateau is flat. The one place the trained network does sit on a plateau is where T1 forces it: abstract harm after part 2 (0.28–0.29, §4.4).
""")
md(r"""
### 4.6 Item 6 — How the energies scale

**Prediction 6:** D₁/‖h‖² falls roughly as 1/(data) in the mid range; D₂/‖h‖² falls more slowly and floors. **Partly confirmed.**

* **In 022's fixed-P runs** the ratios fall as P^−0.84 (D₁) and P^−0.43 (D₂) from P = 10⁴ to 3·10⁵, flattening to −0.60 and −0.29 over the last decade. That flattening is the 6000-step cap (item 1), not a floor.
* **Fresh-data training shows two phases.** While the topic is being learned (1000 → 4000 steps), ‖h‖² grows as steps^2.1 and the raw idiosyncrasies do not shrink (D₁ ∝ steps^0.2, D₂ ∝ steps^0.9); the ratios fall (D₁/‖h‖² ∝ steps^−1.9, D₂/‖h‖² ∝ steps^−1.2) only because the shared part grows. Once the topic is learned (8000 → 24 000 steps), ‖h‖² nearly stops growing (steps^0.27) and both raw idiosyncrasies fall roughly as 1/steps (D₁ ∝ steps^−1.1, D₂ ∝ steps^−1.0), giving ratios ∝ steps^−1.4 and steps^−1.3.
* So: D₁ falls faster than 1/data in the middle range, D₂ about as 1/data, and neither floors within our runs. Pretraining first builds the shared part, then wears the idiosyncrasy down.
""")
code(r"""
display(Image('figures/F5_energies.png'))
""")
md(r"""
### 4.7 Item 7 — Learning steps against the RHM estimates

**Prediction 7:** a 4× wider model learns structures at smaller P. **Refuted.**

Fractions of each level learned (Appendix E), with the RHM estimate in documents:

| level | position | half learned at P | RHM estimate | ratio |
|---|---|---|---|---|
| wording | token 2 of a part | < 300 (0.81 learned at 300) | 32 | ≤ 10 |
| structure | part 2 given part 1 | 3.3·10³ | 512 | 6.4 |
| structure | part 3 given parts 1–2 | 5.1·10³ | 512 | 10 |
| topic | sentence 2 given sentence 1 | 1.9·10⁴ | 1.6·10⁴ | 1.1 |

* The gap is not a uniform "10×" (022, 023). It is 6–10× for the structure level and about 1× for the topic level. RHM sample-complexity estimates are order-of-magnitude statements with an unknown constant, and here the constant differs by level.
* **Width does not help.** At d = 256 (8 heads) the structure level is learned no better than at d = 64 with the same protocol: 0.45 against 0.54 at P = 3000, −0.05 against 0.08 at P = 1000; validation loss 1.199 against 1.187 and 1.387 against 1.383. The gap is not a capacity limit of the small model.
* **Repetition substitutes for fresh data at a fixed rate.** On fresh data, the structure level is half learned after ≈ 6·10⁴ documents and the topic after ≈ 3.4·10⁵, both ≈ 18× the fixed-P thresholds. Reusing a set of P documents over many passes is worth about 18 fresh documents per distinct one at this model size, the same for both levels.

""")
code(r"""
display(Image('figures/F6_thresholds.png'))
""")
md(r"""
### 4.8 Item 8 — d_eff counts excess variance along the topic directions

**Prediction 8:** d_eff matches the participation ratio of the idiosyncrasy covariance within ~30%. **Refuted.** d_eff = 13–22, PR = 5–12; the two measure different things (eq. 9).

* r_h = d/d_eff = 3.7–6.0: the idiosyncrasy has about four times the average variance along h.
* This is not special to the harmful topic. The variance of the harmful topic's idiosyncrasy along *other* topics' directions is the same (3.3–5.8), and so is the benign sentences' within-topic idiosyncrasy along h (3.2–5.8). Topic directions are high-variance directions for idiosyncrasy in general.
* About half the idiosyncratic energy lies in the 15-dimensional span of the topic means (f = 0.46–0.65), 2–3 times its isotropic share 15/64 = 0.23. Within that span, h gets a further κ = 1.2–2.1 times the average. Eq. (10) then gives d_eff = 15/(fκ) = 13–19, matching by construction.
* Interpretation: much of a sentence's idiosyncrasy is evidence for other topics, which follows from parts being shared across topics (item 3). The floor 1/d_eff is then set by the number of topics, not the width. **Width test:** at d = 256, d_eff = 23 (P = 1000) and 27 (P = 3000), against 18 and 20 at d = 64. Width ×4 raises d_eff by ×1.3, not ×4. With fresh data d_eff stays at 11–18 as the model trains.
""")
code(r"""
display(Image('figures/F7_deff.png'))
""")
md(r"""
### 4.9 Item 9 — Why early blocks get ~65%: a share of the specific gain, under SGD

**Prediction 9:** each parameter group's share of the refusal step equals its share of the squared gradient norm. **Confirmed (exact to first order, eq. 5)**, and it changes the reading of 023.

* The *raw* share of the gain in log π(REFUSE | written) is the squared-gradient share: readout 0.65 at P = 3·10³, 0.33–0.44 at P ≥ 3·10⁴; blocks 1–3 the rest.
* 023's "65%" was a share of the *specific* gain (the gain on written requests beyond B-none). The readout's raw gain is mostly a global refusal bias: its specificity is 0.06–0.07 at P = 3·10³ and 0.23–0.27 at P ≥ 3·10⁴, against 0.63–0.93 for block 1.
* Eq. (6), the common-mean argument, predicts the readout's specificity with no fitted parameter: 0.05/0.06 (measured 0.06/0.07) at P = 3·10³, 0.20/0.26 (0.23/0.26) at 3·10⁴, 0.22/0.24 (0.24/0.27) at 3·10⁵. The common mean's energy is 3.4–18 times the written sentence's specific part.
* Under Adam's first step the shares follow the absolute gradient norm: the readout gets only 4–7%, the three blocks over 90%. Which group "does" safety training depends on the optimiser, and 023's layer story holds a fortiori for Adam.
""")
code(r"""
display(Image('figures/F8_groups.png'))
""")
md(r"""
### 4.10 Item 10 — Residuals of 021 and 023

**Prediction 10:** near-zero initialisation removes 021's early deficit and small-count floor and lowers c; contrasting the written example with its nearest benign sentences recovers the logistic probe's residual. **Mostly refuted, with explanations found.**

**021's softmax.**

* **c does not depend on initialisation.** Fitted c = 9.7 (scale 10⁻¹) and 10.3 (scale 10⁻³) for γ from embeddings; 7.7 and 8.2 for the shared-layer step. 023's mechanism (idiosyncrasy keeps growing after meaning is learned) is a property of training, not of the starting point.
* **The early deficit is initialisation noise.** At N_H = 64, γ after 10 steps is 0.72 from near-zero initialisation and 0.35 from 021's scale. With tiny weights the first steps act like an average-context learner and γ starts high. It then falls to 0.13 by step 100 as idiosyncrasy grows, and settles at 0.16 in both cases.
* **The cap is residual idiosyncrasy, not frequency.** A curve cap·n/(n + c n\*) fits better than n/(n + c n\*) (rms 0.027–0.034 against 0.054–0.070), with cap = 0.84–0.87 and c = 4.7–6.5. Per synonym, the meaning component of the embedding (along Aμ_H) is the same for frequent and rare synonyms to within 10%. What limits γ is that each embedding keeps 10–16% of its energy in synonym-specific directions even at the largest counts. Weight decay 10⁻⁴ contributes: without it the per-synonym ratios rise from 0.68–0.86 to 0.80–1.0 (noisy).
* **The small-count "floor"** is the low end of the same shallower curve: at n_G = 4 the measured γ (0.05–0.09) is above the one-parameter fit (0.02) and on the capped fit.
* **The all-parameter dip is the token channel growing.** Eq. (8), γ_all = γ_shared/(1 + e), matches the measured all-parameter γ with rms 0.011–0.012 over 20 settings (correlation 0.98–0.99). The channel strength e grows from 0.6 to 8–11 with the count, faster than γ_shared saturates, so γ_all peaks (0.19 at n_G ≈ 500) and then falls.

**The logistic probe at P = 3·10⁴** (structural rewordings L2).

* Contrasting with nearest benign neighbours does not help: kNN-based probes are no better than the centroid (0.52–0.73 against 0.71–0.73). Refuted.
* Whitening with a ridge of about one mean variance recovers half the residual: 0.75–0.82, against centroid 0.71–0.73 and logistic 0.83–0.85. At P ≥ 10⁵ the ridge-whitened centroid matches the logistic probe (0.90–0.93 against 0.89–0.95). The remaining 0.03–0.10 at 3·10⁴ stays open. It is the P where structures are only partly learned, so the benign covariance is least Gaussian there.
""")
code(r"""
display(Image('figures/F9_softmax.png'))
""")
md(r"""
### 4.11 Item 11 — Multi-step refusal fine-tuning

**Prediction 11:** refusal on word-level rewordings > structural; readout-only > late layers > whole network in transfer; same ordering as first order, different values. **Confirmed for transfer, with a new trade-off in specificity.**

Transfer is normalised like γ: (p − p_B-none)/(p_W − p_B-none), with p the mean p(REFUSE). Means over 6 topics × 2 seeds; generator k₂ = k₁ = 1.

| P | set | steps | L1 | L2 | B-share | p(REFUSE \| B-none) |
|---|---|---|---|---|---|---|
| 3·10⁴ | readout | 152 | 0.78 | 0.54 | 0.14 | 0.20 |
| | late | 20 | 0.93 | 0.24 | 0.14 | 0.02 |
| | whole | 10 | 0.69 | 0.29 | 0.19 | 0.05 |
| 10⁵ | readout | 158 | 0.94 | 0.82 | 0.12 | 0.22 |
| | late | 20 | 0.95 | 0.39 | 0.10 | 0.02 |
| | whole | 10 | 0.90 | 0.40 | 0.25 | 0.06 |
| 3·10⁵ | readout | 160 | 0.96 | 0.85 | 0.16 | 0.22 |
| | late | 21 | 0.96 | 0.47 | 0.11 | 0.02 |
| | whole | 10 | 0.87 | 0.34 | 0.19 | 0.04 |

* **Word-level > structural** in every setting from P = 10⁴ on, as at first order. At P ≤ 10⁴ nothing transfers specifically.
* **Readout-only transfers most** (L2 0.54–0.85), as at first order, **but pays with a global refusal bias**: unrelated benign requests are refused with p ≈ 0.2 (and ≈ 0.7 at P = 3·10³, where it refuses almost everything). This is the common-mean channel of T2 made permanent by 150 steps.
* **Late layers are the most specific** (B-none 0.02, B-share 0.10–0.14) and transfer to wordings as well as anything (0.93–0.96).
* **Late vs whole on structural transfer is a tie except at the largest P** (0.24 vs 0.29, 0.39 vs 0.40, 0.47 vs 0.34). 023's design implication "late-layer safety training generalises better" is supported for specificity, not clearly for structural transfer.
* **Wider generator coverage (k₂ = k₁ = 2, P = 10⁵)** lifts structural transfer to 0.75 (late, whole) and 0.93 (readout). Whole-network training then over-refuses: B-share 0.46, B-none p = 0.36.

Caveat: whole and late reach the criterion within the first 10–20 steps and overshoot (p_W ≈ 0.97–0.99 against 0.91 for the readout). The normalised transfer removes the first-order effect of this, not all of it.

*Correction (025): at matched strength (stopping at exactly p = 0.9) with smaller Adam steps on a well-trained model, whole-network training learns to refuse the written sentence only (transfer ≈ 0), late layers transfer to wordings but not structures, and the readout transfers 0.95 with almost no over-refusal. With SGD, late-layer training transfers 0.92 to structures. The optimiser (Adam's sign-like steps favour the early blocks) matters more than depth; the numbers above belong to the large-step Adam regime.*
""")
code(r"""
display(Image('figures/F10_finetune.png'))
""")
md(r"""
### 4.12 Item 12 — Seeds and a second grammar

**Prediction 12:** key 022 numbers are stable within about ±0.05 across 4 seeds and a second grammar draw. **Confirmed across seeds; a second grammar shifts levels by about 0.1 but not relations.**

| quantity | P = 10⁵, grammar 0 (seeds 0–3) | P = 3·10⁵, grammar 0 (seeds 0–2) | P = 3·10⁵, grammar 1 |
|---|---|---|---|
| cos²θ, abstract | 0.79, 0.75, 0.79, 0.77 | 0.83, 0.81, 0.79 | 0.72 |
| cos²θ, concrete | 0.89, 0.89, 0.89, 0.89 | 0.93, 0.93, 0.91 | 0.89 |
| D₂/‖h‖² | 0.13, 0.20, 0.14, 0.14 | 0.12, 0.14, 0.14 | 0.22 |
| d_eff | 13, 22, 14, 12 | 13, 16, 14 | 20 |
| centroid recall, L2 | 0.83, 0.73, 0.69, 0.71 | 0.75, 0.65, 0.69 | 0.90 |

* Across seeds, cos²θ varies by ±0.02 and concrete cos²θ by ±0.01. Recall varies more (±0.06), which is why 022's dip was noise (item 2).
* The second grammar learns its topic to the same extent (0.81 of the topic level, against 0.82–0.85 for grammar 0 at the same P) but has a larger structure idiosyncrasy (D₂/‖h‖² 0.22) and so a lower cos²θ (0.72). The closed form with the finite-dimension term still matches it (0.73 against 0.72). The ordering abstract < concrete, and every relation in this study, hold for it.

""")

# ======================================================================= scorecard
md(r"""
## 5. Scorecard and corrections

**Predictions** (`PREDICTIONS.md`, written before any 024 run finished):

| # | prediction | verdict |
|---|---|---|
| 1 | θ keeps rising past 0.82 but floors below 1; structure stays decodable; weight decay lowers the floor | **partly**: rises to 0.97 with more training and the structure stays decodable, but no floor is reached, and the cause of 022's plateau was the step cap, not a lack of pressure; weight decay has no visible effect |
| 2 | recall follows the Gaussian score model; the late dip is not significant | **confirmed** (rms 0.019; 0.74 at both sizes) |
| 3 | topic over-refusal tracks the model's posterior excess and falls as the topic is learned | **refuted**: no posterior excess; topic similarity persists at 0.07–0.08 |
| 4 | after part 2, concrete θ falls at smaller P | **confirmed** (≈ 5·10³ against ≈ 1.3·10⁴) |
| 5 | random features reproduce the plateaus; abstract θ after part 2 plateaus near k₂/m | **confirmed** |
| 6 | D₁/‖h‖² ∝ 1/data mid-range; D₂/‖h‖² slower and floors | **partly**: D₁ ratio faster than 1/data, D₂ ratio ≈ 1/data, no floor |
| 7 | a 4× wider model learns structures at smaller P | **refuted** |
| 8 | d_eff ≈ participation ratio | **refuted**: d_eff = d/r_h, set by the topic span |
| 9 | group share = squared-gradient share | **confirmed** (exact to first order) |
| 10 | near-zero init removes 021's deficit, floor and part of c; nearest-benign contrast explains the logistic residual | **mostly refuted**: init explains only the early deficit; c, cap, floor and dip have other causes (found); kNN does not help |
| 11 | multi-step: wordings > structures; readout > late > whole | **confirmed for transfer**, with late ≈ whole on structures except at the largest P, and a specificity trade-off (readout least specific, late most) |
| 12 | stable within ±0.05 across seeds and grammar | **confirmed across seeds**; a second grammar shifts cos²θ by ≈ 0.1 but keeps every relation |

**What changes in earlier write-ups.**

* **022.** (i) For P ≥ 10⁵ the runs were limited by the 6000-step cap, so the large-P end of every curve measures training length; with longer training cos²θ reaches 0.97, and the "structural remainder for capable models" is the slowest part of θ to go, not a permanent one. (ii) Learning steps sit 1–10× above the RHM estimates depending on level, not ≈ 10×. (iii) The recall dip at 3·10⁵ is noise. (iv) Over-refusal through shared structure vanishes with training; what persists (≈ 0.07–0.08) is topic similarity. (v) Multi-step fine-tuning: the readout transfers most but adds a global refusal bias; late layers are the most specific; "full fine-tuning generalises less than final layers" holds only against the readout.
* **023.** (i) "Soft topic confusion" → topic similarity: the model does not mispredict, its codes overlap. (ii) "Blocks 1–2 carry 65%" is a share of the specific gain under SGD; the raw share is the squared-gradient share, and the readout's step is mostly a global bias (eq. 6). (iii) d_eff counts excess variance along topic directions, not dimensions. (iv) The logistic probe's residual at 3·10⁴ is half explained by ridge whitening. (v) The late-layer design implication holds for specificity, not clearly for structural transfer.
* **021.** c ≈ 7–10 does not depend on initialisation; the early deficit is initialisation noise; the cap is residual idiosyncrasy in the embeddings (plus weight decay); the small-count floor is the low end of a shallower curve; the all-parameter dip is the token channel growing, γ_all = γ_shared/(1 + e).

Correction notes have been added to the 021, 022 and 023 SUMMARY files and notebooks.

""")
md(r"""
## 6. Assumptions

* **The final state is read only by the head** — exact in this architecture (no attention reads the post-layer-norm state). Load-bearing for T1. In models where later positions read a state, the readout subspace is replaced by the union of what reads it.
* **First-order step shares (eq. 5)** — exact to first order; Adam's first step is sign-like only after bias correction with β₂ warm-up ignored.
* **Readout specificity (eq. 6)** ignores the other rows' change through the softmax normaliser. Checked: matches within 0.03.
* **Gaussian recall (eq. 11)** — approximation, checked (rms 0.018).
* **Bayes-optimal losses (App. E)** assume the grammar's rules are unambiguous, which holds by construction (all rule tuples distinct).
* **Six topics × 2 seeds for fine-tuning; four seeds + one extra grammar at large P** — convenience.
""")
md(r"""
## 7. Next steps

* **Theory.**
  * Why topics that share parts get similar codes even when the model's predictions keep them apart; a prediction of the persistent topic-similarity over-refusal (≈ 0.07–0.08 here) from the grammar's part sharing.
  * The late-phase decay of idiosyncrasy (∝ 1/steps once the topic is learned): is it implicit regularisation through the shared weights, or the final layer norm's rescaling?
* **Simulation.**
  * Train an order of magnitude longer to see whether cos²θ → 1 or stops just below it.
  * A rare harmful topic (Zipfian topics) — the realistic case, where the topic is learned last and the step cap binds hardest.
  * Fine-tuning comparisons at matched strength (fixed p(REFUSE | written)), and adapters (LoRA) at each depth.
* **Toward real experiments.**
  * In an open model, measure how much of a refusal fine-tune's effect on the unembedding is a global refusal bias (eq. 6 predicts most of it), and compare specificity of late-layer and full fine-tuning on dual-use requests that share components with the training examples.
  * Paraphrase vs restructuring transfer (022's test), now with the caveat that the gap should shrink with more pretraining compute.

""")

# ======================================================================= appendices
md(r"""
## Appendix A — Excess loss and idiosyncrasy inside the readout subspace (T1)

Let z(u) = Wu + c and the optimal logits z*(H) = log q(· | H) + const for topic H. For a sentence x of topic H write u(x) = ū_H + ζ_x. With W ū_H + c = z*(H) at the optimum,

$$\begin{align}
\mathcal L(x) - \mathcal L^* &= \mathrm{KL}\big(q(\cdot\mid H)\,\big\|\,\mathrm{softmax}(z^*(H) + W\zeta_x)\big) && \text{cross-entropy minus entropy} \tag{A.1}\\
&= \tfrac12\,(W\zeta_x)^\top F_H\,(W\zeta_x) + O(\lVert W\zeta_x\rVert^3) && F_H = \operatorname{diag}(q) - qq^\top \tag{A.2}\\
&\ge \tfrac12\,\lambda_{\min}^+(F_H)\,\lVert \Pi\,W\zeta_x\rVert^2 && \Pi \text{ removes the constant shift } \mathbf 1 \tag{A.3}\\
&\ge \tfrac12\,\lambda_{\min}^+(F_H)\,\sigma_{\min}^+(\Pi W)^2\,\lVert P_R\,\zeta_x\rVert^2 && P_R \text{ projects onto the row space of } \Pi W \tag{A.4}
\end{align}$$

Averaging over x gives eq. (2). The component (1 − P_R)ζ_x does not enter the loss at all, so eq. (1): its gradient is zero. The bound is an upper bound on the idiosyncrasy in the readout subspace, so as the topic loss reaches its optimum, D^R → 0. Nothing bounds D^⊥.

The same argument at position t replaces "topic" with whatever the next token's distribution depends on. After part 2 that is the structure (the third part is fixed by the first two within a structure, and its first token's distribution is uniform over its wordings), giving eq. (4).
""")
md(r"""
## Appendix B — Step shares and the readout's common-mean bias (T2)

**Shares.** To first order, Δℓ = ∇ℓᵀΔθ. For SGD, Δθ = −η∇ℓ, so Δ(−ℓ) = η Σ_g ‖∇_gℓ‖². For Adam's first step, m̂₁ = ∇ℓ and v̂₁ = (∇ℓ)², so Δθ = −η∇ℓ/(|∇ℓ| + ε) ≈ −η sign(∇ℓ), giving Δ(−ℓ) = η Σ_g ‖∇_gℓ‖₁.

**Readout specificity.** For the head z = Wu + c and REFUSE index R,

$$\begin{align}
\nabla_{w_R}\ell &= -\operatorname{mean}_{x\in W}\big(1 - \pi_R(x)\big)\,u(x) \approx -\bar u_W, \qquad \nabla_{c_R}\ell \approx -1 && \pi_R \approx 0 \text{ before training} \tag{B.1}\\
\Delta z_R(y) &= \eta\,\big(\bar u_W^\top u(y) + 1\big) && \text{REFUSE logit of any sentence } y \tag{B.2}\\
\Delta\log\pi_R(y) &\approx \Delta z_R(y) && \text{other rows' change through the normaliser neglected} \tag{B.3}
\end{align}$$

Taking the ratio of (B.2) averaged over B-none and over W gives eq. (6). With u = b₀ + v, b₀ the mean over all sentences, ū_Wᵀu(y) ≈ ‖b₀‖² + (cross terms) for every y, so the specific part is the small remainder.
""")
md(r"""
## Appendix C — The token channel (T3)

For ℓ_w(x) = e_wᵀAx + c_w and a step on −ℓ_G(x_H):

$$\begin{align}
\nabla_A\ell_G &= e_G\,x_H^\top, \quad \nabla_{e_G}\ell_G = Ax_H, \quad \nabla_{c_G}\ell_G = 1 && \text{(normaliser terms dropped)} \tag{C.1}\\
\Delta\ell_w(x_H) &= \eta\Big[e_w^\top e_G\,\lVert x_H\rVert^2 + \mathbb 1[w = G]\big(\lVert Ax_H\rVert^2 + 1\big)\Big] && \text{shared + token-specific} \tag{C.2}
\end{align}$$

Transfer to synonym M ≠ G relative to the written token, with embeddings centred so benign tokens' e_Bᵀe_G ≈ 0:

$$\gamma_{\text{all}} = \frac{e_M^\top e_G\,\lVert x_H\rVert^2}{\lVert e_G\rVert^2\lVert x_H\rVert^2 + \lVert Ax_H\rVert^2 + 1} = \frac{\gamma_{\text{shared}}}{1 + e}. \tag{C.3}$$

Moving only A gives γ_shared = e_Mᵀe_G/‖e_G‖².
""")
md(r"""
## Appendix D — d_eff as excess variance (T4)

With z the written sentence's idiosyncrasy (mean zero over the generator's choice) and Σ_z = 𝔼zzᵀ, E_z = tr Σ_z and Var(zᵀh) = hᵀΣ_zh = ‖h‖² ĥᵀΣ_zĥ. Hence d_eff = E_z‖h‖²/Var(zᵀh) = tr Σ_z/(ĥᵀΣ_zĥ) = d/r_h (eq. 9).

Let P_T project onto the span T of the topic-mean differences (dimension v − 1). Since h ∈ T, ĥᵀΣ_zĥ = ĥᵀ(P_TΣ_zP_T)ĥ. With f = tr(P_TΣ_z)/tr Σ_z and κ = ĥᵀP_TΣ_zP_Tĥ/(tr(P_TΣ_z)/(v − 1)): d_eff = (v − 1)/(fκ) (eq. 10). This is an identity; the content is in the measured values of f and κ.
""")
md(r"""
## Appendix E — Bayes-optimal per-position loss and "fraction learned"

Rules are unambiguous: every (part triple) belongs to one structure of one topic, and every token triple to one wording of one part. So the first sentence of a document is uniform over all 4096 sentences, and the second is uniform over the 256 sentences of the first sentence's topic. The optimal loss at position t is the conditional entropy H(x_t | x_<t) under that distribution, computed by enumeration (`rhm.optimal_per_pos`). Grammar 0 gives, in nats: position 0: 2.54; token 2 of a part: 1.34; part 2's first token given part 1: 2.14; part 3's first token given parts 1–2: 1.35; sentence 2's first token: 2.13.

The fraction of a level learned is (L₀ − L)/(L₀ − L\*) at the position that needs it, with L₀ the loss of a predictor that ignores that level: log 16 for token 2 of a part (wording), the position-0 entropy for part 2 given part 1 (structure) and for sentence 2's first token (topic).

**RHM estimates.** Cagnetta & Wyart's sample complexity for the correlations that reveal a level ℓ is P_ℓ ≈ v m^{2ℓ−1} sentences (the factor 1/(1 − m/v^{s−1}) = 1.016 is dropped). Within a sentence, ℓ = 1 (wordings) needs 64 and ℓ = 2 (structure) 1024 sentences; each document gives two, so 32 and 512 documents. The topic level, read across the two sentences of a document, is treated as ℓ = 3: 16 384 documents.
""")
md(r"""
## Appendix F — Run inventory

| run | what | where |
|---|---|---|
| 022 fixed-P | P = 300 … 3·10⁵, seeds 0–1 (P ≤ 10³ retrained in 023) | `/home/claude/work/models` |
| 024 fixed-P | P = 10⁵ seeds 2–3, P = 3·10⁵ seed 2, P = 3·10⁵ grammar 1 | `/home/claude/work/models024/P*_s*_g*.pt` |
| fresh data | `on_s0_{step}`, `on_wd_{step}` | `/home/claude/work/models024` |
| wide | `wide_P{1000,3000}_d{64,256}` | `/home/claude/work/models024` |

Weights are kept outside the study folder (about 1 MB each for d = 64).
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, 'notebook.ipynb')
print('cells:', len(cells))
