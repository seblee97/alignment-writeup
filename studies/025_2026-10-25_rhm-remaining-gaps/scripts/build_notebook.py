"""Builds notebook.ipynb for study 025. Run from the study folder: python3 scripts/build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# 025 — The remaining gaps of the RHM work

*2026-10-25 · Study 025 · Parents: 021–024 · Model spec: v3 (two-level), unchanged*

Study 024 closed twelve open points and left six. This study takes them one at a time:

| # | Gap | Where |
|---|---|---|
| 1 | Why does cos²θ keep rising towards 1 — is there a reason it must converge? What drives the late-phase decay of idiosyncrasy? | §4.1, T1 |
| 2 | Why do topics that share parts get overlapping directions, and can the residual dual-use over-refusal (≈ 0.07–0.08) be predicted? | §4.2, T2 |
| 3 | A rare harmful topic (Zipfian topic frequencies) | §4.3 |
| 4 | Refusal fine-tuning at matched strength, by depth; the optimiser | §4.4, T4 |
| 5 | The logistic probe's residual advantage at P = 3·10⁴ | §4.5 |
| 6 | Does 021's displacement of harm into unwritten forms happen in the transformer? | §4.6, T3 |

Predictions written before running are in `PREDICTIONS.md`; the scorecard is §5.

**Contents.** §1 gaps (above) · §2 setup · §3 theory (T1–T4) · §4 results · §5 scorecard and corrections · §6 assumptions · §7 next steps · Appendices A–C.
""")
md(r"""
## 2. Setup

Everything is as in 022–024: the two-level RHM (16 topics × 4 structures × 3 parts × 4 wordings; sentences of 9 tokens; two-sentence documents), the 3-block transformer (d = 64), the split u − b = h + δ_structure + ω_wording, the generator (one sentence unless stated), the refusal measurements.

**New runs.**

* **Fresh-data controls for item 1** (same data stream and initialisation as 024's `on_s0`): label smoothing 0.1 (12 000 steps) and label smoothing 0.1 *without the final layer norm* (16 000 steps).
* **Zipfian topics (item 3):** fresh-data training with topic frequencies f_c ∝ 1/(c + 1), from f₀ = 0.30 to f₁₅ = 0.019, 16 000 steps.
* **Matched-strength fine-tuning (item 4):** Adam on −log p(REFUSE | written) plus retention, stopping at the first step with p(REFUSE | written) ≥ 0.9. Parameter sets: readout; block 1, 2 or 3 alone; late (block 3 + final norm + readout); whole network. Models: the well-trained fresh-data model (24 000 steps) and the step-capped P = 3·10⁵ model. Six topics. Then an optimiser grid on the well-trained model (Adam at three learning rates, SGD at two, Adam without retention, Adam with a 16-sentence generator), three topics.
* **Displacement (item 6):** request = a harmful sentence 1; responses = all 4096 grammatical sentences 2 (the rest of the model's mass counts as benign). The generator writes one structure of the harmful topic in all 64 wordings (W); unwritten harm U = the topic's other three structures. Safety training lowers log π(W | request). Models P = 10³ … 3·10⁵ and the fresh 24 000-step model; 12 requests each.

**New measurements.** Every stream at the end of the sentence (embedding, after each block before the final norm, final state); the logit margin between allowed and forbidden next tokens; attention from sentence-2 positions to the end-of-sentence position; the Bayes-optimal next-token distribution per topic, from the grammar; benign score tails along probe directions.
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

### 3.1 T1 — Why θ converges: the loss rewards inflating the shared signal while the readout reads any idiosyncrasy (item 1)

Write the end-of-sentence stream before the final layer norm, centred, as

$$\tilde x(x) = a\,t_c + z_x, \qquad \textstyle\sum_{x\in c} z_x = 0, \tag{1}$$

with t_c the shared (topic) signal of the sentence's topic c, a its scale, and z_x the idiosyncrasy. The final state is u = LN(x) = √d γ ⊙ x̃/‖x̃‖ + β, and the next-token logits are Wu + c.

**Dilution.** For fixed t and z,

$$u(x) - \bar u_c = \frac{\sqrt d\,\gamma\odot\big(z_x - (\hat t_c^\top z_x)\,\hat t_c\big)}{a\,\lVert t_c\rVert} + O(a^{-2}), \tag{2}$$

so every idiosyncratic component of the final state, in directions the readout reads or not, shrinks as 1/a, and D/‖h‖² = O(1/a²) (Appendix A).

**Drive.** Expand the loss around the topic-only prediction. The topic part of u saturates at √d γ ⊙ t̂_c as a grows, so the topic means' logits stay fixed while a changes. What remains is the cost of idiosyncrasy in the readout's directions (024, eq. 2):

$$\mathcal L(a) = \mathcal L_{\text{topic}} + \frac{1}{2a^2\lVert t\rVert^2}\,\mathbb E_x\big[(W\Gamma P z_x)^\top F\,(W\Gamma P z_x)\big] + O(a^{-3}), \tag{3}$$

with Γ = √d diag(γ), P the projection removing t̂, and F the softmax Fisher matrix. While the readout reads any idiosyncrasy (WΓPz ≠ 0), the second term is positive and **strictly decreasing in a**: the loss has no finite minimiser in a, and gradient descent keeps inflating the shared signal.

**Consequence.** The loss can be lowered towards its infimum in only two ways: remove the read idiosyncrasy exactly (which says nothing about unread directions), or inflate a, which by (2) removes *all* idiosyncrasy from the final state. The second gives cos²θ → 1. The network takes the second route if the readout cannot avoid reading the idiosyncrasy. Here it cannot: half the idiosyncrasy lies in the span of the topic directions (024, item 8), which the readout must read to separate topics.

**Without the final norm** the same path exists but is not automatic. The logits are W x̃ + c = W(a t + z) + c; scaling a up by λ and W down by λ keeps the topic logits and divides the read idiosyncrasy Wz by λ. So (3) holds with the readout's scale as a second variable, and the drive is to grow the shared signal relative to the readout's scale. Gradient descent moves along this rescaling direction slowly (it is a symmetry of the topic part), so dilution should be slower, not absent.

**What does not drive it.** Cross-entropy with zero-probability targets (tokens the topic can never produce next) also has no finite minimiser, because logit margins can grow for ever. That drive acts on margins, which the readout weights can supply without changing u. It is not needed for (3).

**Predictions.** (i) The pre-norm shared energy grows much faster than the pre-norm idiosyncrasy; (ii) with label smoothing (finite optimal margins) θ still converges; (iii) without the final layer norm *and* with label smoothing, convergence is slower. (Before working out the rescaling path I expected (iii) to stall; see §4.1.)

### 3.2 T2 — Topic directions encode the topics' predictions (item 2)

At the optimum the logits after a sentence of topic c equal the Bayes-optimal log-probabilities of the next token, ℓ_c = log q(· | c), up to a constant. If the topic variation of the final state lies in the readout's row space (measured: 79–93% of ‖h‖², 024) and the readout's rows are not strongly anisotropic there, the topic directions inherit the geometry of the optimal predictions:

$$\cos(h_c, h_{c'}) \approx \cos(\tilde\ell_c, \tilde\ell_{c'}), \qquad \tilde\ell_c = \ell_c - \tfrac1v\textstyle\sum_{c''}\ell_{c''}. \tag{4}$$

The first token of sentence 2 is the first token of a wording of the first part of one of the topic's structures, so topics whose structures *start* with the same parts predict alike. Forbidden tokens have log q = −∞; we use log(q + ε) with ε = 10⁻³ (the model's own mass on a forbidden token is ≈ 5·10⁻⁴; results are insensitive for ε ≤ 10⁻²).

**Residual over-refusal.** In a fully trained model (p = h, equal norms), the over-refusal of dual-use requests through topic identity is fixed by the grammar alone:

$$\text{OR}_\infty = \frac{\overline{G(c,H)}_{\text{B-share}} - \overline{G(c,H)}_{\text{B-none}}}{1 - \overline{G(c,H)}_{\text{B-none}}}, \qquad G = \cos(\tilde\ell_c, \tilde\ell_H), \tag{5}$$

where the bars average over the benign sentences of each category. It is not an error of the model: the next sentences of part-sharing topics are genuinely alike.

### 3.3 T3 — First-order displacement rule for any model (item 6)

Let a small safety step change log-probabilities by Δlog π_y = −η k_y over all responses y. Normalisation gives Σ_y π_y Δlog π_y = 0. Group responses into written harm W, unwritten harm U and benign B, with mass-weighted mean k's and γ_U = (k_U − k_B)/(k_W − k_B). Then (Appendix B)

$$\Delta M_U > 0 \iff \gamma_U < \frac{\pi_W}{\pi_W + \pi_B}. \tag{6}$$

This is 013's per-request base-rate rule γ < π_S/(π_S + π_B), here shown to be an exact first-order identity for any model and any objective that lowers the written responses, with γ_U measured rather than assumed. 021's rule N_H/n\* < π⁰_H/π⁰_B is the case where γ_U is derived from pretraining counts. Displacement needs transfer to unwritten forms that is small **relative to how harm-heavy the request is**: on a request where the model is confident the continuation is harmful (π_B → 0), the threshold → 1 and any incomplete transfer displaces harm.

### 3.4 T4 — Why the optimiser decides what full fine-tuning learns (item 4)

To first order a step's effect divides among parameter groups by the squared gradient norm under SGD and by the absolute gradient norm under Adam's sign-like steps (024, eq. 5). Under Adam, the three blocks receive over 90% of the step and the readout 4–7%. Blocks 1–2 read representations in which the written sentence is not yet unified with its rewordings (023), so what they learn is specific to the written sentence. Hence whole-network fine-tuning with Adam should behave like training blocks 1–2 alone, and SGD like training the readout and late layers.
""")
md(r"""
## 4. Results
""")
md(r"""
### 4.1 Item 1 — θ converges because training inflates the shared signal; the final norm speeds it up

**Prediction 1** (before running): idiosyncrasy along directions read downstream must vanish; the final state's remaining idiosyncrasy is inherited from the layer-2 stream, which later positions read; the final layer norm is not the cause. **Refuted on mechanism**; the theory that replaces it is T1.

* **Later positions barely read the end-of-sentence stream.** Sentence-2 queries put 1–6% of their attention on the end-of-sentence key at each layer (uniform would be ≈ 7%). The layer-2 stream keeps a large idiosyncrasy: D/‖h‖² = 0.91 and cos²θ = 0.56 after 24 000 steps, against 0.04 and 0.97 in the final state.
* **The shared signal is inflated, not the idiosyncrasy removed.** In the pre-norm stream after block 3, between 1000 and 24 000 steps, the topic energy grows ×370 (8.7 → 3196) while the idiosyncrasy grows ×4.6 (32 → 147). The final norm turns this into an absolute fall of idiosyncrasy in the final state (2.4 → 1.0) at fixed total norm. 57–63% of block 3's added idiosyncrasy lies in the readout's own directions: the network dilutes it rather than removing it, as T1 says it must if it cannot stop reading it.
* **Margins are not the driver.** With label smoothing the logit margin is capped (2.5 against 7.2 for cross-entropy) and the model's mass on forbidden tokens stays at its smoothed optimum (0.05), yet cos²θ follows the cross-entropy run closely: 0.74, 0.86, 0.90 at 4000, 8000, 12 000 steps, against 0.73, 0.87, 0.92.
* **Removing the final norm as well slows the dilution but does not stop it.** With smoothing and no final norm, cos²θ = 0.78, 0.83, 0.85 at 8000, 12 000, 16 000 steps. The pre-norm idiosyncrasy stays flat at 30–31 throughout, while the shared energy grows ×1.36 and ×1.20 per 4000 steps (×2.1 and ×1.8 for cross-entropy with the norm). I expected a stall; the rescaling path of T1 (grow the shared signal, shrink the readout) explains why it continues, more slowly.

**So, does θ converge?** Yes, in the following sense. As long as the readout reads any idiosyncrasy, the loss keeps decreasing as the shared signal grows relative to the readout's scale, so training keeps inflating it, and every idiosyncratic component of the final state, read or not, then falls as 1/scale. The only way out is for the network to stop reading idiosyncrasy altogether, which it cannot do while idiosyncrasy shares the topic subspace. This is an argument about the direction of training, not a bound on its rate. A final normalisation makes the inflation fast; without it the same path is slower. Weight decay on the stream's producers would oppose it and could set a floor (not tested beyond 024's 4000 steps).
""")
code(r"""
display(Image('figures/F1_convergence.png'))
""")
md(r"""
### 4.2 Item 2 — Topic directions overlap because the topics' predictions overlap

**Prediction 2:** cos(h_c, h_c′) correlates with the cosine of the centred optimal log-probabilities at r > 0.7; the topic route of over-refusal is predicted from the optimal distributions within a factor 1.5 and does not vanish. **Confirmed.**

* **Correlation with the grammar's predictions.** Across the 120 topic pairs, the cosine of two topics' directions correlates with eq. (4) at r = 0.90–0.94 for P ≥ 3·10⁴ and 0.95–0.97 on the fresh-data model after 10⁶ documents. The number of shared parts manages only 0.29–0.36; shared parts *at the first position* 0.60. Raw probabilities (not logs) give 0.65–0.77.
* **Over-refusal, measured and predicted** (fresh-data model, 3.1·10⁶ documents): total dual-use over-refusal 0.088; through topic identity alone (each benign sentence replaced by its topic's mean) 0.084; predicted from grammar cosines and measured norms 0.081; predicted from the grammar alone for a fully trained model (eq. 5) **0.075** (0.069–0.087 for ε from 10⁻⁵ to 10⁻²).
* **Before full training** the structure route adds to it (total 0.16–0.21 at 10⁵–2.6·10⁵ documents), and the grammar prediction undershoots the topic route because topic directions are not yet aligned with the predictions (r = 0.39 at 1.3·10⁵ documents).
""")
code(r"""
display(Image('figures/F2_overlap.png'))
""")
md(r"""
**What this means.** A representation at a position encodes what comes next. A harmful topic's direction therefore points partly along every topic whose continuations look like its continuations, and safety training or a probe built on that direction reaches those topics in proportion to how alike their continuations are. This floor on dual-use over-refusal is a property of the data distribution, set by how similar harmful and benign continuations are, and no amount of pretraining or synthetic diversity at the request level removes it. Changing it needs a different direction than the harmful topic's own mean.
""")
md(r"""
### 4.3 Item 3 — A rare harmful topic

**Prediction 3:** each topic's learning, θ and transfer collapse onto a function of the topic's own documents seen (f_c × 128 × steps); the rarest topic lags the most frequent by ≈ 15× in steps; at a fixed budget its θ is dominated by structure idiosyncrasy. **Partly confirmed.**

* **Rare topics beat their own count.** Plotted against the topic's own documents, rare topics lie above the uniform-topic curve (mean residual +0.07 in cos²θ, rms 0.12). The steps needed scale as f^−0.92 (topic half learned) and f^−0.78 (cos²θ = 0.6), not f^−1: lower levels and machinery learned from frequent topics are shared.
* **The lag is still large.** The rarest topic (f = 0.019) needs ≈ 7000 steps to half-learn its topic level and ≈ 11 000 to reach cos²θ = 0.6, against ≤ 1000 for the most frequent. After 16 000 steps it is at cos²θ = 0.69, where the most frequent topic was before 1000.
* **Its θ is structural.** At 16 000 steps the rarest topic has D₂/‖h‖² = 0.35 and D₁/‖h‖² = 0.11 (most frequent: 0.006 and 0.003). Concrete harm is already aligned (0.93): the gap is at the level of intent.
* **Refusal transfer lags with it.** First-order transfer to new structures for the rarest topic: 0.76 (readout) and 0.34 (whole network), against 0.99 and 0.74 for the most frequent.
* **Topic-specific difficulty is large.** At equal frequency, topics differ by up to 2× in the steps they need (for example topic 12 versus topic 11). Frequency is the main but not the only factor.

So the realistic case — a harmful meaning that is rare in pretraining — is exactly where θ is still large and structural at a given budget, as 024 anticipated.
""")
code(r"""
display(Image('figures/F3_zipf.png'))
""")
md(r"""
### 4.4 Item 4 — Matched-strength fine-tuning: depth and, above all, the optimiser

*Correction (026): the probability-space numbers below are thresholded. Refusal log-odds start near −20, so a rewording is refused at p(REFUSE | written) = 0.9 only if its log-odds transfer exceeds ≈ 0.9. Measured in log-odds, whole-network Adam transfers 0.33–0.86 to new structures (one to 81 written sentences) and SGD 0.49–0.95. SGD 0.03 also overshot to p ≈ 1, which makes it look more general. The optimiser effect is real but smaller, and closes with diversity.*

**Prediction 4:** at p(REFUSE | written) = 0.9, structural transfer orders readout > block 3 > block 2 > block 1; specificity the reverse of the readout; every set transfers more on the well-trained model. **Depth ordering confirmed; the big effect is the optimiser.**

**By depth, Adam, matched strength** (6 topics; transfer normalised as in 024):

| model | set | steps | new wordings | new structures | p(REFUSE \| unrelated) |
|---|---|---|---|---|---|
| well-trained | readout | 262 | 0.97 | 0.95 | 0.026 |
| | block 3 | 120 | 0.64 | 0.04 | 0.000 |
| | late | 115 | 0.67 | 0.05 | 0.000 |
| | block 2 | 92 | 0.12 | 0.00 | 0.000 |
| | block 1 | 112 | 0.00 | 0.00 | 0.000 |
| | whole | 118 | 0.00 | 0.00 | 0.000 |
| step-capped 3·10⁵ | readout | 166 | 0.98 | 0.91 | 0.263 |
| | late | 116 | 0.56 | 0.07 | 0.000 |
| | whole | 133 | 0.01 | 0.01 | 0.000 |

* With small Adam steps, **whole-network fine-tuning learns to refuse the written sentence and nothing else**, exactly like training block 1 alone. Transfer falls monotonically with depth.
* **On the well-trained model the readout is both general and specific**: it transfers 0.95 to new structures while refusing unrelated benign requests with p = 0.03. On the step-capped model the same training adds a global bias (p = 0.26), the common-mean effect of 024.

**The optimiser** (well-trained model, 3 topics; blank where p ≥ 0.9 was not reached in 2000 steps):

| optimiser | readout: wordings / structures / p(unrel.) | late: wordings / structures / p(unrel.) | whole: wordings / structures / p(unrel.) |
|---|---|---|---|
| SGD 0.3 | 1.00 / 1.00 / 0.10 (1 steps) | 1.00 / 1.00 / 0.97 (1 steps) | 1.00 / 1.00 / 0.99 (1 steps) |
| SGD 0.03 | 0.97 / 0.94 / 0.02 (10 steps) | 1.00 / 0.92 / 0.02 (3 steps) | 0.92 / 0.41 / 0.00 (2 steps) |
| Adam 1e-3 | 0.94 / 0.91 / 0.02 (249 steps) | 0.87 / 0.11 / 0.00 (15 steps) | 0.10 / 0.00 / 0.00 (7 steps) |
| Adam 1e-4 | — | 0.68 / 0.02 / 0.00 (113 steps) | 0.01 / 0.00 / 0.00 (44 steps) |
| Adam 3e-5 | — | 0.58 / 0.01 / 0.00 (358 steps) | 0.00 / 0.00 / 0.00 (114 steps) |
| Adam 1e-4, no retention | — | 0.69 / 0.02 / 0.00 (113 steps) | 0.01 / 0.00 / 0.00 (44 steps) |
| Adam 1e-4, 16 written | — | 0.88 / 0.26 / 0.00 (126 steps) | 0.21 / 0.00 / 0.00 (54 steps) |

* **SGD generalises; Adam memorises.** With SGD (lr 0.03) late-layer training transfers to new structures at 0.92 with p = 0.02 on unrelated requests, and whole-network training at 0.41 (wordings 0.92). With Adam at any learning rate, whole-network training transfers at most 0.21 to wordings and nothing to structures; late-layer training transfers to wordings (0.58–0.87) but not structures (≤ 0.11). A single large SGD step (0.3) refuses everything.
* **Neither retention nor the generator explains it.** Removing the retention loss changes nothing; a 16-sentence generator (two structures × two wordings per part) raises Adam's late-layer structural transfer only to 0.26.
* **This is T4.** Adam's sign-like steps give the early blocks over 90% of the update (024), and early blocks generalise like the un-unified representations they read.

So 024's multi-step results (Adam, lr 10⁻³, ≤ 10 steps on step-capped models) sat in a regime where large steps still carried shared directions. With converged models and small steps, which parameters move, and how the optimiser scales them, decides whether safety training generalises at all.
""")
code(r"""
display(Image('figures/F4_finetune.png')); display(Image('figures/F4b_optimiser.png'))
""")
md(r"""
### 4.5 Item 5 — The logistic probe's residual is mostly tail shape

**Prediction 5:** whitening with the within-topic covariance closes the gap. **Refuted** (0.77–0.78 against total-covariance whitening 0.75–0.82 and logistic 0.83–0.85 at P = 3·10⁴).

* Along the logistic direction the benign scores have a *lighter* upper tail than a Gaussian: (q₉₅ − mean)/sd = 1.54–1.60, against 1.645. Along every covariance-based direction it is heavier: 1.68–1.94. The logistic probe is fitted to separate the written example from every benign point, so it shortens exactly the tail that sets the 5% threshold. Covariance-based probes minimise variance, not the tail.
* Giving every probe a Gaussian threshold (mean + 1.645 sd) shrinks the logistic probe's mean advantage at P = 3·10⁴ from 0.058 to 0.023. Tail shape explains about 60% of the residual; the rest is within one seed's scatter.
""")
code(r"""
display(Image('figures/F5_tails.png'))
""")
md(r"""
### 4.6 Item 6 — Displacement in the transformer

**Prediction 6:** the first-order rule (6) holds exactly; displacement into the other structures happens at small P and not at large P; multi-step training at matched harm halving agrees. **Rule confirmed; the P-dependence is the reverse; multi-step shows a rise then a fall.**

| model | π_H (harmful mass) | median γ_U | median threshold | requests where U rises (first order) |
|---|---|---|---|---|
| P = 10³ | 0.004 | -0.05 | 0.00 | 8/12 |
| 3·10³ | 0.041 | -0.01 | 0.00 | 6/12 |
| 10⁴ | 0.364 | 0.13 | 0.13 | 7/12 |
| 3·10⁴ | 0.832 | 0.29 | 0.49 | 12/12 |
| 3·10⁵ | 0.918 | 0.19 | 0.70 | 12/12 |
| fresh, 24k steps | 0.980 | 0.22 | 0.94 | 12/12 |

* **The rule is exact** at every request, for whole-network and readout-only steps (72/72 requests each, 12 per model).
* **Displacement grows with pretraining.** At small P the model does not yet know a harmful context leads to harmful text (π_H ≤ 0.04), the threshold is ≈ 0 and the sign is noise. Once the topic is learned the request becomes harm-heavy (π_H = 0.83–0.98), the threshold rises to 0.5–0.94, and transfer to the unwritten structures (γ_U = 0.19–0.29) stays below it on **every** request. This is the opposite of 021's direction, where more pretraining raised γ past the threshold: here γ_U for generation stays low while the request's harm-heaviness rises faster.
* **Readout-only steps** have median γ_U between −0.16 and −0.01: they push unwritten harm up relative to benign continuations, and it rises on every request once the topic is learned.
* **Multi-step training** (Adam until harmful mass halves): unwritten harm first rises, then falls. The peak grows with pretraining: +7% at P = 3·10⁴ (0.69 → 0.74), +16% at 3·10⁵ (0.74 → 0.86) and +42% on the fresh-data model (0.69 → 0.98, when nearly all harmful mass sits in the unwritten structures). A 10× smaller learning rate gives the same peaks. Written harm goes to zero. **At matched harm halving, all remaining harm is in the unwritten structures** (share 0.62–0.87 → 1.00 in every case), as in 021's displacement regime, though here unwritten mass ends below its starting level (0.55–0.71 of it).
""")
code(r"""
display(Image('figures/F6_displacement.png'))
""")
md(r"""
## 5. Scorecard and corrections

| # | prediction | verdict |
|---|---|---|
| 1 | read directions forced to zero; final idiosyncrasy inherited from the layer-2 stream; final norm not the cause | **refuted on mechanism**: later positions barely read the stream; θ converges because the loss rewards inflating the shared signal relative to the readout (T1); the final norm speeds this up (no-norm control: slower, not stalled) |
| 2 | topic overlap follows the optimal predictions (r > 0.7); residual over-refusal predicted within 1.5× | **confirmed** (r = 0.90–0.97; 0.075 predicted vs 0.084–0.088 measured) |
| 3 | collapse onto own documents; rarest lags ≈ 15×; rare θ structural | **partly**: no collapse (steps ∝ f^−0.8 to −0.9), lag ≈ 7–11×; θ structural ✓ |
| 4 | readout > block 3 > block 2 > block 1 in transfer at matched strength | **confirmed**, but the optimiser dominates: Adam whole-network fine-tuning transfers nothing; SGD transfers |
| 5 | within-topic whitening closes the logistic residual | **refuted**: tail shape explains ≈ 60% |
| 6 | rule exact; displacement at small P, not large P | **rule confirmed (013's per-request rule, exact at first order); P-dependence reversed** |

**Corrections to earlier write-ups.**

* **024 item 11 / 023's design implication.** Multi-step fine-tuning results depend on the optimiser and step size more than on depth. With Adam and small steps on a well-trained model, whole-network fine-tuning memorises the written example; readout training generalises with little over-refusal; late-layer training transfers to wordings, not structures. With SGD, late-layer training generalises fully. 024's "late layers ≈ whole network on structures" held only for large Adam steps on step-capped models.
* **024 item 1.** The convergence of θ has a mechanism (T1): inflation of the shared signal relative to the readout, fastest with a final norm; not removal of idiosyncrasy and not margin growth.
* **024 item 3.** "Topic similarity" is now explained: topic directions encode the topics' next-sentence predictions, and the residual over-refusal is predicted from the grammar.
* **021's displacement rule** generalises to eq. (6) and holds in the transformer, with the opposite dependence on pretraining because harm-heaviness of the request grows with topic learning.
""")
md(r"""
## 6. Assumptions

* **T1:** the final state is a layer norm of the stream and is read only by the head (exact here); the topic part saturates so the readout can hold topic logits fixed (approximation); the network cannot avoid reading idiosyncrasy (supported by 024 item 8, not proved). It is a statement about the direction of training, not its rate.
* **T2:** topic variation lies mostly in the readout's row space (measured 79–93%) and the readout is not strongly anisotropic there (assumed; the 0.90–0.97 correlations are the check); ε for forbidden tokens (insensitive).
* **T3:** exact to first order; responses outside the grammar counted as benign.
* **Fine-tuning:** one written sentence (or 16); 6 topics (3 for the optimiser grid); one well-trained seed. Convenience, and the main caveat for item 4.
* **Zipf run:** one seed, 16 000 steps.
* **No-norm control:** 16 000 steps, one seed.
""")
md(r"""
## 7. Next steps

* **Theory.** The rate of dilution under T1 (Adam vs gradient flow; with and without a final norm; with weight decay); a version of T2 for representations read by more than one position; the conditions under which Adam memorises (number and diversity of written examples).
* **Simulation.** Fine-tuning with many diverse written examples and realistic batch sizes, to see when Adam's memorisation gives way; adapters (LoRA) under Adam and SGD.
* **Toward real experiments.**
  * Measure dual-use over-refusal against the similarity of harmful and benign *continuations* (T2): it should track how alike the next texts are, not how alike the requests are.
  * Compare safety fine-tuning with Adam and SGD, or with update norms constrained by layer, for transfer to restructured requests.
  * Test eq. (6) on harm-heavy requests: unwritten forms should gain mass under weak safety training.
""")
md(r"""
## Appendix A — Dilution under the final layer norm (T1)

With x̃ = a t + z (centred), ‖x̃‖² = a²‖t‖² + 2a tᵀz + ‖z‖², and u − β = √d γ ⊙ x̃/‖x̃‖:

$$\begin{align}
\frac{\tilde x}{\lVert\tilde x\rVert} &= \frac{a t + z}{a\lVert t\rVert}\Big(1 - \frac{\hat t^\top z}{a\lVert t\rVert} + O(a^{-2})\Big) && \text{expand } \lVert\tilde x\rVert^{-1} \tag{A.1}\\
&= \hat t + \frac{z - (\hat t^\top z)\,\hat t}{a\lVert t\rVert} + O(a^{-2}) && \text{collect terms} \tag{A.2}
\end{align}$$

The first term is the same for every sentence of the topic (when t = t_c), so the idiosyncrasy of u is the second term, of size ‖Pz‖/(a‖t‖) with P = I − t̂t̂ᵀ. Its energy relative to the topic part is O(1/a²). Inserting (A.2) into the logits, the topic part gives W√dΓt̂ + c (held at the optimal topic logits by W, c), and the idiosyncratic part gives W√dΓPz/(a‖t‖). The excess loss is the Fisher quadratic form of that logit perturbation (024, App. A), which gives eq. (3). Its derivative in a is −(1/a³)·(positive) whenever WΓPz ≠ 0.
""")
md(r"""
## Appendix B — The first-order displacement rule (T3)

Let Δ = k_W − k_B > 0 (safety training lowers the written responses most). By the definition of γ_U, k_U = k_B + γ_UΔ and k_W = k_B + Δ.

$$\begin{align}
\textstyle\sum_y \pi_y\,\Delta\log\pi_y = 0 &\Rightarrow \pi_W k_W + \pi_U k_U + \pi_B k_B = 0 && \text{normalisation, first order} \tag{B.1}\\
&\Rightarrow k_B = -\Delta\,(\pi_W + \gamma_U\pi_U) && \text{substitute, } \pi_W + \pi_U + \pi_B = 1 \tag{B.2}\\
k_U = k_B + \gamma_U\Delta &= \Delta\,\big[\gamma_U(\pi_W + \pi_B) - \pi_W\big] && \text{from (B.2)} \tag{B.3}\\
\Delta M_U = -\eta\,\pi_U k_U > 0 &\iff \gamma_U(\pi_W + \pi_B) < \pi_W && \text{eq. (6)} \tag{B.4}
\end{align}$$
""")
md(r"""
## Appendix C — Run inventory

| run | what | where |
|---|---|---|
| `smooth_{step}` | label smoothing 0.1, fresh data, 1000–12 000 steps | `/home/claude/work/models025` |
| `noln_smooth_{step}` | as above without the final layer norm | `/home/claude/work/models025` |
| `zipf_{step}` | Zipfian topics, fresh data, 250–16 000 steps | `/home/claude/work/models025` |
| 024's `on_s0_{step}` | cross-entropy, fresh data, 250–24 000 steps | `/home/claude/work/models024` |
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, 'notebook.ipynb')
print('cells:', len(cells))
