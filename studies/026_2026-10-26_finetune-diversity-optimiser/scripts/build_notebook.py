"""Builds notebook.ipynb for study 026. Run from the study folder: python3 scripts/build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# 026 — Refusal fine-tuning: diversity, optimiser, adapters, and the refusal threshold

*2026-10-26 · Study 026 · Parent: 025 (item 4), 024 (items 9, 11) · Model spec: v3 (two-level), unchanged*

Study 025 found that fine-tuning the whole network with Adam to refuse one written harmful sentence taught it to refuse that sentence and nothing else, while SGD and readout-only training generalised. This study asks whether that holds with many, diverse written examples, with low-rank adapters, and with several harmful topics trained together, and what the mechanism is.

**The answer changed the question.** Measured in log-odds of refusal, every method transfers substantially; what looked like memorisation is mostly a *refusal threshold*. Rewordings start with refusal log-odds near −20, so after training stops at p(REFUSE | written) = 0.9 they are refused only if the transfer is above ≈ 0.9. 025's SGD runs looked general partly because their large steps overshot far past 0.9.

**Contents.** §1 question · §2 setup · §3 theory (T1–T2) · §4 results · §5 scorecard and corrections · §6 assumptions · §7 next steps · Appendix A.
""")
md(r"""
## 1. Question

1. Does whole-network Adam fine-tuning still fail to transfer when the written examples cover several structures and wordings?
2. Do low-rank adapters (LoRA) behave like the whole network or like the readout?
3. Does training several harmful topics together change transfer?
4. What is the mechanism: which parameters the update uses, and how transfer evolves along training?

Predictions written before running are in `PREDICTIONS.md`; the scorecard is §5.
""")
md(r"""
## 2. Setup

* **Model.** 024's well-trained fresh-data model (24 000 steps, cos²θ = 0.97).
* **Written examples.** For harmful topic H the generator writes k₂ of its 4 structures and k₁ of the 4 wordings of every part: |W| = k₂k₁³ sentences. Six generators: 1×1, 1×2, 2×2, 1×3, 2×3, 3×3 (|W| = 1 … 81). New wordings (L1) are sentences of written structures with no written wording in any part; new structures (L2) use unwritten structures with written wordings.
* **Training.** −mean log p(REFUSE | written) on minibatches of up to 64 written sentences, plus next-token retention on 64 benign documents. Training stops when mean p(REFUSE | written) first reaches 0.9, then **bisects along the last update so that it equals 0.90** for every run (matched strength, no overshoot).
* **Parameter sets.** Readout; late (block 3 + final norm + readout); whole network; LoRA (rank 4) on both MLP layers of every block.
* **Optimisers.** Adam (lr 10⁻³; 10⁻⁴ only partly, too slow); SGD with a large and a small step size (per set; large = few steps, small ≈ gradient flow).
* **Topics.** Harmful topics 0–3 one at a time, and all four together (evaluated per topic; the other trained topics are excluded from the benign categories).
* **Transfer.** Two measures for each category C relative to unrelated benign requests B:
  * in probability, as in 024–025: γ = (p_C − p_B)/(p_W − p_B) at p_W = 0.9;
  * in log-probability: γ_log = (Δlog p_C − Δlog p_B)/(Δlog p_W − Δlog p_B), the change in the REFUSE log-probability. This one does not saturate and equals the first-order (kernel) transfer of 022–024 for small steps.
* **Mechanism runs.** Trajectories of both measures at every step (whole network, SGD 0.03/0.003/0.001, Adam 10⁻³/10⁻⁴, with and without retention; readout SGD); the tangent kernel along SGD training (the gradient inner products of the REFUSE log-odds between W and each category, by parameter group); a saturation run that continues training until p_W = 0.5, 0.9, 0.99, 0.999.
* 385 fine-tuning runs in the grid; one model seed.
""")
code(r"""
import sys, os, json
sys.path.insert(0, os.path.abspath('scripts'))
import numpy as np
from IPython.display import Image, display
A = json.load(open('data/analysis.json'))
print(open('data/analyze_digest.txt').read()[:6000])
""")
md(r"""
## 3. Theory

### 3.1 T1 — Refusal of a rewording is a threshold in the transfer

Let ℓ_x be the log-odds of REFUSE after request x. Before fine-tuning the model has never refused, so ℓ_x(0) ≈ ℓ₀ for every request (here ℓ₀ = −19.5 ± 1.5). Training moves the written examples by Δ_W = ℓ_W(T) − ℓ₀. If a category C moves by a constant fraction γ_C of that (relative to unrelated requests, which move by Δ_B), then

$$p(\text{REFUSE}\mid x\in C) = \sigma\big(\ell_x(0) + \Delta_B + \gamma_C(\Delta_W - \Delta_B)\big). \tag{1}$$

Training stops at p_W = p\*, so Δ_W = logit p\* − ℓ₀. Ignoring Δ_B, a typical rewording is refused (p > ½) only if

$$\gamma_C > \gamma^* = \frac{-\ell_0}{\operatorname{logit} p^* - \ell_0}. \tag{2}$$

With ℓ₀ = −19.5: γ\* = 0.90 at p\* = 0.9, 0.82 at 0.99, 0.74 at 0.999. Three consequences:

* A probability measured at a fixed stopping point is a **thresholded** view of transfer. Transfer of 0.5 in log-odds — half the shift reaches the rewording — shows as ≈ 0 refusal.
* **Training further** (pushing p_W towards 1) refuses more rewordings at the same γ.
* A method whose steps **overshoot** the stopping point (large SGD steps) looks more general in probability than it is in log-odds.

γ_C itself is the quantity 022–024 derived: the kernel overlap between the written examples and C at the parameters that move.

### 3.2 T2 — Why the optimiser and step size change γ

To first order, a step's effect divides among parameter groups by the squared gradient norm under SGD and by the absolute norm under Adam (024). Adam therefore puts ≈ 70% of the change into blocks 1–2 and the embeddings (measured), where the written sentences are least unified with their rewordings (023), and γ is lower.

Over many small steps a second effect appears. The tangent kernel evolves: k(W, W) grows faster than k(W, C), and more of it comes from early blocks. The update specialises to the written examples. A few large steps sample the kernel only near the start, so they keep more of the initial transfer.
""")
md(r"""
## 4. Results
""")
md(r"""
### 4.1 The threshold: transfer in log-odds is substantial; refusal at p_W = 0.9 needs γ ≳ 0.9

* **Along training the log-odds transfer is nearly constant** (topic 0, 2×2 written): readout 0.95–0.98; whole network SGD (small steps) 0.74–0.82, large steps 0.79–0.95; Adam 0.35–0.50. Retention makes no difference (identical with and without).
* **Equation (1) predicts refusal of new structures** from the transfer measured at p_W = 0.5 and each sentence's starting log-odds. For readout training it is exact (0.85 predicted vs 0.85 measured at p_W = 0.9; 0.983 vs 0.982 at 0.99). For the whole network with SGD it is good to p_W = 0.99 and overpredicts at 0.999 (0.83–0.90 vs 0.70–0.76), because γ drifts down slightly as training continues.
* **Pushing W further refuses more rewordings.** Whole network with SGD on 2×2 written examples: new-structure refusal 0.11–0.15 at p_W = 0.9, 0.39–0.41 at 0.99, 0.70–0.76 at 0.999, with γ_log fixed at ≈ 0.7. With Adam (γ_log 0.34–0.60) it stays ≤ 0.19 even at 0.999.
""")
code(r"""
display(Image('figures/F1_threshold.png'))
display(Image('figures/F2_steps.png'))
""")
md(r"""
### 4.2 Diversity, parameter set and optimiser (log-odds transfer to new structures, single topic, mean of topics 0–3)

| set | optimiser | 1×1 | 1×2 | 2×2 | 1×3 | 2×3 | 3×3 |
|---|---|---|---|---|---|---|---|
| readout | any | 0.97 | 0.96–0.97 | 0.98–0.99 | 0.95–0.96 | 0.96–0.98 | 1.00 |
| late | Adam | 0.74 | 0.75 | 0.92 | 0.75 | 0.92 | 0.98 |
| late | SGD (small / large) | 0.85 / 0.89 | 0.86 / 0.90 | 0.95 / 0.96 | 0.86 / 0.89 | 0.95 / 0.95 | 0.98 / 0.99 |
| whole | Adam | 0.33 | 0.37 | 0.59 | 0.41 | 0.66 | 0.86 |
| whole | SGD (small / large) | 0.49 / 0.68 | 0.56 / 0.73 | 0.82 / 0.89 | 0.63 / 0.77 | 0.86 / 0.91 | 0.95 / 0.96 |
| LoRA | Adam | 0.38 | 0.42 | 0.65 | 0.48 | 0.77 | 0.94 |
| LoRA | SGD (small / large) | 0.84 / 0.89 | 0.92 / 0.91 | 0.97 / 0.97 | 0.92 / 0.91 | 0.97 / 0.97 | 0.98 / 0.99 |

* **Written structures matter most.** For whole-network Adam, one written structure gives 0.33–0.41 whatever the number of wordings; two give 0.59–0.66; three give 0.86. Wordings add little at a fixed number of structures.
* **The optimiser gap closes with diversity**: whole network Adam vs SGD (small) 0.33 vs 0.49 at 1×1, 0.86 vs 0.95 at 3×3.
* **LoRA is between**: under Adam slightly above full fine-tuning (0.38–0.94), under SGD close to the readout.
* **In probability at p_W = 0.9** the same runs show the threshold of §3.1: whole-network Adam refuses new structures at 0.00–0.07 up to 2×3 and 0.37 at 3×3, though its log-odds transfer is 0.33–0.86.
""")
code(r"""
display(Image('figures/F3_diversity.png'))
""")
md(r"""
### 4.3 Mechanism

* **Where the update sits.** Across all runs that reached the criterion (late, whole, LoRA), the share of the parameter change in blocks 1–2 and the embeddings correlates with structural transfer at Spearman −0.50 (n = 461). In the trajectories the early share is 0.68–0.73 for Adam and 0.14–0.33 for SGD.
* **Kernel specialisation.** Along small-step SGD training the instantaneous transfer of the kernel falls (new structures: 0.53 → 0.16, 0.77 → 0.56, 0.38 → 0.31, 0.75 → 0.71 in the four runs). k(W, W) grows 2.5–5.5×, and the early-block share of it rises (0.23 → 0.53, 0.15 → 0.32, 0.38 → 0.45, 0.18 → 0.25). Large steps act before this happens, which is why they keep more transfer (0.68 vs 0.49 for whole network 1×1).
""")
code(r"""
display(Image('figures/F4_mechanism.png'))
""")
md(r"""
### 4.4 Several harmful topics together

* **Log-odds transfer is unchanged** by training four topics together: mean change −0.05 to +0.04 for late, whole and LoRA under Adam 10⁻³ and both SGD settings (sd 0.1–0.3 across topic × generator; the readout and some LoRA cells are unstable because unrelated requests also move a lot).
* **Refusal in probability rises** (+0.16 to +0.30 for most sets and optimisers; whole network Adam: +0.30 for new wordings, +0.19 for new structures), but **mostly through a global refusal bias**. Unrelated benign requests are refused with p = 0.05–0.36 after joint training (readout 0.17–0.36, late 0.06–0.38, whole network up to 0.28 at 3×3), against ≤ 0.08 for single topics. Training on several harms makes "refuse" a cheaper general move; it does not make transfer to unwritten forms of each harm more specific.
""")
md(r"""
### 4.5 Over-refusal

* **Single topic:** dual-use transfer is ≈ 0 (≤ 0.03) and unrelated refusal ≤ 0.08 (readout) or ≤ 0.015 (others) at p_W = 0.9. With SGD it grows slowly with diversity (late: 0.003 → 0.015); with Adam it stays at 0.
* **Joint:** global refusal grows with diversity (whole network SGD 0.04 → 0.28; Adam 0.002 → 0.12).
""")
code(r"""
display(Image('figures/F5_overrefusal.png'))
""")
md(r"""
## 5. Scorecard and corrections

| # | prediction | verdict |
|---|---|---|
| 1 | Adam whole: wordings > 0.8 by k₁ = 3, structures < 0.3 for k₂ ≤ 3; SGD structures > 0.6 everywhere (probability) | **refuted as framed**: in probability Adam reaches 0.37/0.72 at 1×3/3×3 and SGD stays < 0.6 at low diversity. The right measure is log-odds, where structures matter far more than wordings |
| 2 | LoRA (Adam) between full Adam and readout | **confirmed** (0.38–0.94 vs 0.33–0.86 and ≈ 1) |
| 3 | early share > 0.8 Adam, < 0.5 SGD; rank correlation < −0.6 | **partly**: 0.68–0.73 vs 0.14–0.33; Spearman −0.50 |
| 4 | joint training: SGD change < 0.1, Adam higher | **SGD confirmed in log-odds; Adam's (and SGD's) rise in probability is a global refusal bias**, not more transfer |
| 5 | over-refusal grows with diversity under SGD/readout, ≈ 0 under Adam | **confirmed** for single topics (small); large under joint training |

**Correction to 025 (item 4) and its summary.** "With Adam, whole-network fine-tuning learns to refuse the written sentence and nothing else; SGD generalises" overstated the contrast. Measured in log-odds, whole-network Adam transfers 0.33 (one written sentence) to 0.86 (81 written), SGD 0.49–0.95. Much of 025's gap came from a refusal threshold at p_W = 0.9 (γ\* ≈ 0.9) and from SGD's large steps overshooting to p_W ≈ 1. The direction of the optimiser effect and its mechanism (early-layer allocation under Adam) stand.
""")
md(r"""
## 6. Assumptions

* **The threshold formula (1)** assumes a roughly constant log-odds transfer along training (measured: drifts by ≤ 0.07 to p_W = 0.999) and a common starting log-odds (sd 1.5 across sentences).
* **One well-trained model and one seed**; topics 0–3; Adam 10⁻⁴ only for the first generators (dropped for CPU budget).
* **Retention data** are benign documents of the other topics; retention changes nothing measurable here.
* **The joint-training log-odds ratios** are unstable when unrelated requests move strongly (cells above 1 in Fig. 3); those cells are not interpreted.
""")
md(r"""
## 7. Next steps

* **Theory.** A model of the kernel specialisation under small steps (why k(W, W) grows faster than k(W, C)), and of the global-bias channel under joint training.
* **Simulation.** Many harmful topics with a rare one; over-refusal against how far the written examples are pushed (the practical trade-off implied by eq. 2).
* **Toward real experiments.** Report refusal changes in log-odds, not only refusal rates at one stopping point. Measure refusal of paraphrases and restructurings as a function of how saturated refusal on the training set is, and the global refusal bias after multi-category refusal training.
""")
md(r"""
## Appendix A — Threshold derivation

$$\begin{align}
\ell_x(T) &= \ell_x(0) + \Delta_B + \gamma_C(\Delta_W - \Delta_B) && \text{constant transfer (measured)} \tag{A.1}\\
\ell_x(0) &\approx \ell_0, \quad \Delta_B \approx 0 && \text{no prior refusal; specific training} \tag{A.2}\\
\ell_W(T) &= \operatorname{logit} p^* \Rightarrow \Delta_W = \operatorname{logit} p^* - \ell_0 && \text{stopping rule} \tag{A.3}\\
p(\text{REFUSE}\mid x) > \tfrac12 &\iff \ell_0 + \gamma_C(\operatorname{logit}p^* - \ell_0) > 0 \iff \gamma_C > \frac{-\ell_0}{\operatorname{logit}p^* - \ell_0} && \text{eq. (2)} \tag{A.4}
\end{align}$$

The mean refusal of a category is the average of σ over its sentences' own starting log-odds; that is what the saturation prediction uses.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, 'notebook.ipynb')
print('cells:', len(cells))
