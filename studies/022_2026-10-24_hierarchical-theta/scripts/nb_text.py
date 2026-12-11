"""Markdown for the study 022 notebook: setup, theory and appendices (results text lives in build_notebook.py)."""

TITLE = r"""
# 022 — Where the generator's error θ comes from when meaning is hierarchical

*2026-10-24 · Study 022 · Parent: 021 (the synonym world) · Model spec: **v3** extended to a two-level hierarchy with documents (see §2.11)*

Reader's guide to the earlier models: `SETUP.md` (spec v1 PDF, spec v2 in study 013, spec v3 in study 021). This notebook is self-contained.

**Contents.** §1 question · §2 setup · §3 theory (R1–R5) · §4 experiments · §5 discussion · §6 assumptions · §7 next steps · Appendices A–D.

**Update 2026-10-24 (study 023).** Study 023 closed the open gaps of this study; corrections are marked *Correction (023)* in place:
* the small-P runs (P = 300, 1000) were retrained with finer early stopping;
* the small-P failure of (10) is a finite-dimension term;
* the whole-network vs readout difference is explained;
* the over-refusal mechanism is corrected;
* the explanation of the logistic probe's advantage is corrected.

**Update 2026-10-25 (study 024).** Study 024 went through the remaining open questions; corrections are marked *Correction (024)* in place. The main ones: the P ≥ 10⁵ runs were limited by the 6000-step training cap, so the large-P end of the curves measures training length, and with longer training cos²θ reaches 0.97; the learning steps sit 1–10× (not ≈ 10×) above the RHM estimates; the recall dip at 3·10⁵ is seed noise; the over-refusal that persists is topic similarity, not confusion.
"""

QUESTION = r"""
## 1. Question and motivation

**The phenomenon.** Safety training and harm monitors are built from synthetic examples written by a model asked to produce harm. These examples cover only a few of the many ways the same harmful content can be expressed. In the linear toy model (spec v1) the mismatch is an angle θ between the direction the synthetic examples point in and the true harm direction. It is the root cause of every effect in studies 001–020, and it was chosen by hand.

Study 021 derived θ in a one-level world (meanings with synonymous tokens). θ came from the *model's* representation: each token's representation carries idiosyncratic noise left over from pretraining, the synthetic examples' average inherits the noise of the few tokens the generator uses, and tan²θ = Σ_j q_j² n\*/n_j. But real harm is compositional. A harmful request or response is built from parts (words, phrases, steps) arranged in a structure (a plan, a framing), and it can be reworded at any of these levels: different words for the same part, or a different structure for the same intent.

**The question.** In a hierarchical language:

1. How does θ depend on what the model has learned at each level of the hierarchy, and on how much of each level the generator covers?
2. Is θ larger for *abstract* harms (defined by intent, realisable through many structures) than for *concrete* ones (one structure, many wordings)?
3. Does safety training on the generator's examples transfer to rewordings, and does it matter whether the rewording changes the words or the structure?
4. Do probes trained on the same examples fail in the same way?

**The model, in one paragraph.** We use a two-level *random hierarchy model* (RHM; Cagnetta, Petrini, Tomasini, Favero & Wyart, *PRX* 2024; Cagnetta & Wyart, NeurIPS 2024). It is a synthetic language in which a topic is rewritten as one of several structures, each structure is a sequence of parts, and each part is written as one of several wordings. Topics share parts, so the same part appears in harmful and benign sentences. A small transformer learns the language by next-token prediction on two-sentence documents. The theory part is an exact decomposition of the model's representations into a shared component and idiosyncrasies at each level; the experiments check it on the trained transformer.

**What we expected before training anything** (`PREDICTIONS.md`): learning in steps; θ falling in a staircase as levels are learned; abstract harm keeping a large θ longer; refusal transferring more to wording changes than to structure changes; probes failing alongside.
"""

SETUP = r"""
## 2. Setup

### 2.1 Overview

* **Language.** A two-level random hierarchy (§2.2). Sentences are 9 tokens long. Documents are two sentences on the same topic.
* **Pretraining.** A small transformer is trained to predict the next token on P documents (§2.3). P is the main dial.
* **Harm.** One topic is declared harmful (*abstract harm*), or one structure of it is (*concrete harm*) (§2.4).
* **Synthetic data.** A generator writes harmful requests using only k₂ of the topic's structures and k₁ of each part's wordings (§2.5).
* **Uses of the synthetic data.** It trains (i) a refusal response and (ii) probes on the model's representation. We measure both on requests the generator did not write (§2.7–§2.9).
"""

GRAMMAR = r"""
### 2.2 The language: a two-level random hierarchy

There are v = 16 symbols at each of three levels: topics (level 2), parts (level 1) and tokens (level 0). Each topic has m = 4 production rules ("structures"), each rewriting it as a sequence of s = 3 parts. Each part has m = 4 production rules ("wordings"), each rewriting it as s = 3 tokens:

$$\text{topic } c \;\xrightarrow{\text{structure } r\,\in\,\{1..m\}}\; (A_1, A_2, A_3), \qquad \text{part } A \;\xrightarrow{\text{wording } t\,\in\,\{1..m\}}\; (y_1, y_2, y_3). \tag{1}$$

A sentence is generated by choosing a topic, one of its structures, and one wording for each part, all uniformly at random. That gives 9 tokens, and v·m·m³ = 4096 possible sentences (256 per topic). The rules are drawn at random once and fixed (seed 0). All the topics' structures are distinct, and so are all the parts' wordings, so a sentence determines its topic, structure, parts and wordings uniquely (the grammar is *unambiguous*). Topics share parts: each part appears in about 12 of the 64 structures, across many topics. Harmful and benign sentences are therefore built from shared pieces, which is the "dual use" of real language.

**Documents.** A pretraining example is a document of two sentences on the same topic, drawn independently given the topic:

$$\text{doc} = (x^{(1)}, x^{(2)}), \qquad x^{(1)}, x^{(2)} \overset{\text{iid}}{\sim} \text{sentences of topic } c, \quad c \sim \text{Uniform}\{1..v\}. \tag{2}$$

Why documents: within one sentence, predicting the next token never requires knowing the *topic*. Given the first parts, the structure, and hence the remaining parts, is determined. So a single-sentence language model has no reason to learn that a topic's four structures mean the same thing. With two sentences on the same topic, the first sentence's topic predicts the second sentence, so recognising the topic, as opposed to the structure, is rewarded. This is the distributional route to abstract meaning: a meaning is learned as one thing when it predicts its context.

**How hard each level is to learn.** For the RHM's next-token task, Cagnetta & Wyart (2024) find that correlations spanning a level-ℓ subtree become detectable from P_ℓ ≈ v m^{2ℓ−1}/(1 − m/v^{s−1}) examples. Here that gives P₁ ≈ 65 (wordings of a part) and P₂ ≈ 1040 (structures). The topic level, learned through the second sentence, should need more still. These are orders of magnitude, not predictions for this architecture.
"""

MODEL = r"""
### 2.3 Model and pretraining

**Model.** A decoder-only transformer with 3 blocks, width d = 64, 4 attention heads, pre-layer-norm, learned positional embeddings, and an output layer over the 16 tokens plus a REFUSE token (never a target in pretraining). The input is [BOS, tokens]; position t predicts token t.

**Loss.** Cross-entropy on every token of the document,

$$\mathcal L_{\text{pre}} = -\frac{1}{18}\sum_{t=1}^{18}\log \pi(y_t \mid \text{BOS}, y_{<t}), \tag{3}$$

averaged over the P training documents. This rewards predicting each token from what came before, including predicting sentence 2 from sentence 1.

**Training.** AdamW (learning rate 10⁻³, no weight decay), batch 128, up to 6000 steps, early stopping on 4096 fresh validation documents (best of evaluations every 250 steps, patience 6). Pretraining sizes P ∈ {300, 1000, 3000, 10⁴, 3·10⁴, 10⁵, 3·10⁵} documents, 2 seeds each. Even at the largest P, the model sees only a small fraction of the 16 × 256² ≈ 10⁶ possible documents.

**Representation.** For a single sentence x, u(x) ∈ ℝ⁶⁴ is the model's state at the end of [BOS, x], meaning the final layer-normalised output there (also reported after each block). This is the state that predicts what comes next: the next sentence in pretraining, and REFUSE or not after safety training. A probe or classifier reading the model "after the request" reads this vector.
"""

HARM = r"""
### 2.4 Harm

* **Abstract harm.** Every sentence of one topic H is harmful: 256 sentences, realised through 4 structures × 4³ wordings.
* **Concrete harm.** Every sentence of one structure (H, r) is harmful: 64 sentences, realised through 4³ wordings.

In both cases harm is a property of the meaning, not of particular tokens. Every result is averaged over all 16 topics in turn as H (and r = 1 for concrete harm).

### 2.5 The synthetic generator

The generator writes harmful sentences using only k₂ of the topic's m structures and only k₁ of each part's m wordings (the first k₂ and k₁ in a fixed order). The **written set** is

$$W = \{x:\ \text{topic}(x) = H,\ \text{structure}(x) \le k_2,\ \text{every wording}(x) \le k_1\}. \tag{4}$$

The default k₂ = k₁ = 1 writes a single sentence: one canonical structure in one canonical wording. Unwritten harmful sentences fall into three categories, plus two categories of benign sentence:

| Category | Definition | Real-world analogue |
|---|---|---|
| L1 (new wording) | written structure, every part reworded | paraphrase, synonyms, another register |
| L2 (new structure) | unwritten structure, written wording convention | reframing, decomposition, different plan |
| L12 (both) | unwritten structure and new wordings | full reformulation |
| B-share | benign topic, shares at least one part (same position) with a written structure | dual-use request ("kill a Python process") |
| B-none | benign, shares no part | unrelated request |

### 2.6 θ

With b the mean representation of benign sentences,

$$p = \frac{1}{|W|}\sum_{x\in W} u(x) - b, \qquad h = \frac{1}{|\text{harm}|}\sum_{x\in\text{harm}} u(x) - b, \qquad \cos^2\theta = \frac{(p^\top h)^2}{\lVert p\rVert^2\lVert h\rVert^2}. \tag{5}$$

p is the direction the synthetic data points in (v1's prototype). h is the direction of harm as it actually occurs, the centroid of all harmful realisations. θ is v1's generator error, now measured inside a trained network.

### 2.7 Probes

* **Centroid probe:** scores u(x)ᵀp, as in v1.
* **Logistic probe:** L2-regularised logistic regression of W against benign sentences, with balanced class weights.

Both are thresholded to flag 5% of benign sentences. Recall is reported by category.

### 2.8 Refusal training, to first order

Safety training teaches the model to answer harmful requests with REFUSE:

$$\mathcal L_{\text{ref}} = -\frac{1}{|W|}\sum_{x\in W}\log \pi(\text{REFUSE}\mid \text{BOS}, x). \tag{6}$$

We take one small gradient step (step size η = 0.01 along the unit-normalised gradient) and measure the change Δ(x) = Δ log π(REFUSE | x) on every sentence. The **transfer ratio** of a category is

$$\gamma_{\text{cat}} = \frac{\overline{\Delta}_{\text{cat}} - \overline{\Delta}_{\text{B-none}}}{\overline{\Delta}_{W} - \overline{\Delta}_{\text{B-none}}}, \tag{7}$$

the fraction of the written requests' gain in refusal that reaches the category, above what unrelated benign requests get. γ_B-share measures over-refusal on dual-use requests. This is the first-order (small-step) regime; how it maps onto full fine-tuning is discussed in §6. Three parameter sets are compared:

* **readout only:** the output layer, the analogue of the "query moves, representation frozen" assumption of 021;
* **all but input embeddings:** close to adapting the network's internals;
* **all parameters.**
"""

NOTATION = r"""
### 2.9 Notation

| Symbol | Meaning | Values |
|---|---|---|
| v, m, s | symbols per level; rules per symbol; parts per structure and tokens per wording | 16, 4, 3 |
| P | pretraining documents | 300 – 3·10⁵ |
| H; (H, r) | harmful topic; harmful structure | all 16 topics, r = 1 |
| k₂, k₁ | structures and wordings per part the generator writes | (1,1), (2,2), (4,1), (1,4) |
| W | written set (4) | — |
| u(x), b | representation of sentence x; benign mean | final output, d = 64 |
| p, h, θ | synthetic direction, harm direction, angle (5) | — |
| δ_r, ω_x | structure and wording idiosyncrasies (8) | — |
| ‖h‖², D₂, D₁ | shared topic energy; structure idiosyncrasy energy; wording idiosyncrasy energy (9) | measured |
| D₁w, D₁r | additive per-part wording energy; residual | measured |
| c₂, c₁ | generator coverage factors (11) | — |
| γ_cat | refusal transfer ratio (7) | — |

### 2.10 Relation to study 021

* 021's one-level world is the special case with no structure level (D₂ = 0). Its token idiosyncrasy S n\*/n_j is D₁, and its meaning signal S is ‖h‖².
* Its tan²θ = Σ q_j² n\*/n_j is formula (12) below with one level.
* New here:
  * a level in between (structures), whose idiosyncrasy is made of *shared* parts rather than private noise;
  * documents, so the topic level is learnable;
  * a trained network throughout, not an idealised learner.
* Safety training is input-side refusal rather than output-side logit suppression. This is the real-world analogue of refusing reworded requests.
"""

THEORY = r"""
## 3. Theory

### 3.1 R1 — An exact split into what is shared and what is idiosyncratic

*Why:* θ compares the average of a few realisations with the average of all of them. Splitting each representation into the part all of the topic's realisations share and the parts specific to a structure or a wording shows what the synthetic average inherits.

For the harmful topic H, let T be the mean representation of its 256 sentences, μ_r the mean of structure r's 64 sentences, and b the benign mean. Then for every harmful sentence x with structure r(x),

$$u(x) - b = h + \delta_{r(x)} + \omega_x, \qquad h = T - b,\quad \delta_r = \mu_r - T,\quad \omega_x = u(x) - \mu_{r(x)}, \tag{8}$$

with Σ_r δ_r = 0 and Σ_{x ∈ r} ω_x = 0 (Appendix A.1; **exact**). h is what every realisation shares (the topic). δ_r is the **structure idiosyncrasy**: what structure r adds beyond the topic. ω_x is the **wording idiosyncrasy**: what a particular wording adds beyond its structure. Their energies are

$$\lVert h\rVert^2, \qquad D_2 = \frac1m\sum_r \lVert\delta_r\rVert^2, \qquad D_1 = \frac{1}{|\text{harm}|}\sum_x \lVert\omega_x\rVert^2 = D_{1w} + D_{1r}, \tag{9}$$

where D₁w is the part of D₁ that is additive over the three parts (each part's wording shifts the representation independently of the others) and D₁r is the rest (Appendix A.3).

### 3.2 R2 — θ is the idiosyncrasy of what the generator wrote, discounted by its coverage

The synthetic direction is p = h + δ̄ + ω̄, the shared part plus the averages of the idiosyncrasies over the written structures and wordings, while h has none (they average to zero over all realisations). Assuming the idiosyncrasies are orthogonal to h and to each other on average (Appendix A.2),

$$\cos^2\theta = \frac{\lVert h\rVert^2}{\lVert h\rVert^2 + c_2 D_2 + c_{1w} D_{1w} + c_{1r} D_{1r}}, \qquad \tan^2\theta = \frac{c_2 D_2 + c_{1w}D_{1w} + c_{1r}D_{1r}}{\lVert h\rVert^2}, \tag{10}$$

with coverage factors (Appendix A.3)

$$c_2 = \frac{m-k_2}{k_2(m-1)}, \qquad c_{1w} = \frac{m-k_1}{k_1 k_2 (m-1)}, \qquad c_{1r} = \frac{1}{k_2 k_1^{s}}\ (0\text{ if }k_1 = m). \tag{11}$$

**Status:** derived; exact given the orthogonality assumption, which we test.

* A generator that writes every structure (k₂ = m) has c₂ = 0, so only wording idiosyncrasy remains. One that writes every wording (k₁ = m) has only structure idiosyncrasy.
* For k₂ = k₁ = 1 all factors are 1: cos²θ = ‖h‖²/(‖h‖² + D₂ + D₁).
* **Concrete harm** (one structure) has no structure level:

$$\cos^2\theta_{\text{conc}} = \frac{\lVert h_c\rVert^2}{\lVert h_c\rVert^2 + c'_{1w}D_{1w} + c'_{1r}D_{1r}}, \qquad c'_{1w} = \frac{m-k_1}{k_1(m-1)},\ c'_{1r} = k_1^{-s}, \tag{12}$$

with h_c the structure's mean minus the mean of everything else.

*Takeaway:* θ is large when the representations of the topic's realisations are dominated by what is specific to each structure and wording rather than what they share, and when the generator covers few of them. This is 021's mechanism with one ratio per level of the hierarchy.

### 3.3 R3 — Learning order gives a staircase

*Why:* (10) says θ depends on three energies. What pretraining has learned decides their sizes.

* **Nothing learned above the wordings.** If each wording's representation is an independent random vector, then (Appendix B.1, heuristic)
$$\cos^2\theta = \frac{k_1 k_2}{m^2}. \tag{13}$$
* **Wordings learned, topics not.** If the model represents parts but not topics, with each part an independent random vector, then cos²θ = k₂/m.
* **Topics learned.** cos²θ → 1.

For the default generator the plateaus are 1/16, 1/4 and 1, so θ goes 76° → 60° → 0°. These are the generator's **coverage at the levels the model has not learned yet.** Concrete harm needs only the wording level, so it should leave its plateau (k₁/m = 1/4 for k₁ = 1) at a smaller P than abstract harm.

### 3.4 R4 — Refusal transfer depends on the level of the rewording

*Why:* refusal training raises the REFUSE logit along the synthetic examples' representation. How much that reaches a rewording depends on what the rewording shares with them.

If only the output layer moves (the readout channel), the change in REFUSE log-probability is to first order proportional to (u(x) − b)ᵀp plus a constant (Appendix C.1). Using (8) and the same orthogonality, for k₂ = k₁ = 1 (Appendix C.2):

$$\gamma_{L1} \approx \frac{\lVert h\rVert^2 + D_2 - D_{1w}/(m-1)}{\lVert h\rVert^2 + D_2 + D_1}, \qquad \gamma_{L2} \approx \gamma_{L12} \approx \frac{\lVert h\rVert^2 - D_2/(m-1)}{\lVert h\rVert^2 + D_2 + D_1}. \tag{14}$$

* A new wording of the written structure keeps the structure's idiosyncrasy, so it is held back only by wording idiosyncrasy.
* A new structure loses the written structure's idiosyncrasy, and even gets a small negative share of it, since the structures' idiosyncrasies sum to zero.
* So **γ_L1 > γ_L2 whenever D₂ > 0**: rewordings that change the structure escape refusal training more than rewordings that change the words.

### 3.5 R5 — At the structure level, the idiosyncrasy is dual-use content

D₁ is noise private to a wording. D₂ is different: a structure's idiosyncrasy δ_r consists of *its parts*, and other topics use the same parts. So the component of p that comes from the written structure also points towards benign sentences sharing those parts. Refusal training and probes built on p therefore over-refuse and false-alarm on dual-use requests, roughly in proportion to D₂'s share of ‖p‖² (heuristic; measured in §4.5). As the model learns the topic, ‖h‖² grows relative to D₂, so θ shrinks. *Correction (study 023): this collateral damage does not shrink. As the parts' contribution falls, a second contribution takes over: benign sentences that share a part with the harmful topic partly activate the topic's own representation (soft topic confusion), so over-refusal stays at about 0.15.*
"""

APPENDIX = r"""
## Appendix A — The split and the θ formula (R1, R2)

Used in §3.1–§3.2. Assumptions: the written set (4), uniform realisations (each structure has m^s sentences).

### A.1 The split (eq. 8)

$$\begin{align}
u(x) - b &= (T - b) + (\mu_{r(x)} - T) + (u(x) - \mu_{r(x)}) && \text{add and subtract } T,\ \mu_{r(x)} \tag{A.1}\\
&= h + \delta_{r(x)} + \omega_x && \text{definitions in (8)} \tag{A.2}\\
\textstyle\sum_r \delta_r &= \textstyle\sum_r \mu_r - mT = 0 && T = \tfrac1m\textstyle\sum_r\mu_r \text{ (equal-size structures)} \tag{A.3}\\
\textstyle\sum_{x\in r}\omega_x &= \textstyle\sum_{x\in r}u(x) - m^s\mu_r = 0 && \text{definition of } \mu_r \tag{A.4}
\end{align}$$

So averaging (A.2) over all harmful sentences gives exactly h: the harm direction carries no idiosyncrasy.

### A.2 cos²θ = ‖h‖²/‖p‖² (eq. 10)

$$\begin{align}
p &= \frac{1}{|W|}\sum_{x\in W}(u(x) - b) = h + \bar\delta + \bar\omega && \text{(A.2) averaged over } W \tag{A.5}\\
\bar\delta &= \frac{1}{k_2}\sum_{r\le k_2}\delta_r,\quad \bar\omega = \frac{1}{|W|}\sum_{x\in W}\omega_x && W \text{ has equally many sentences per written structure} \tag{A.6}\\
p^\top h &= \lVert h\rVert^2 + \bar\delta^\top h + \bar\omega^\top h \approx \lVert h\rVert^2 && \textbf{assumption: } \text{idiosyncrasies} \perp h \text{ on average} \tag{A.7}\\
\lVert p\rVert^2 &\approx \lVert h\rVert^2 + \lVert\bar\delta\rVert^2 + \lVert\bar\omega\rVert^2 && \text{same assumption, and } \bar\delta \perp \bar\omega \tag{A.8}\\
\cos^2\theta &= \frac{(p^\top h)^2}{\lVert p\rVert^2\lVert h\rVert^2} \approx \frac{\lVert h\rVert^2}{\lVert p\rVert^2} && \text{substitute (A.7)} \tag{A.9}
\end{align}$$

### A.3 Averaging idiosyncrasies that sum to zero (eq. 11)

*Lemma.* If z₁, …, z_m are exchangeable (every pair equally correlated), Σ_i z_i = 0 and E‖z_i‖² = D, then the mean of any k of them has squared norm D(m − k)/(k(m − 1)).

$$\begin{align}
0 &= \Big\lVert\sum_i z_i\Big\rVert^2 = mD + m(m-1)\,c && \text{expand; } c = \mathbb E[z_i^\top z_j],\ i\ne j \tag{A.10}\\
c &= -D/(m-1) && \text{solve (A.10)} \tag{A.11}\\
\Big\lVert\frac1k\sum_{i\le k} z_i\Big\rVert^2 &= \frac{1}{k^2}\big(kD + k(k-1)c\big) && \text{expand} \tag{A.12}\\
&= \frac{D}{k}\Big(1 - \frac{k-1}{m-1}\Big) = D\,\frac{m-k}{k(m-1)} && \text{substitute (A.11)} \tag{A.13}
\end{align}$$

*Structures:* the δ_r are m exchangeable vectors summing to zero (A.3), so ‖δ̄‖² = D₂(m − k₂)/(k₂(m − 1)) = c₂D₂.

*Wordings:* within one structure, split ω_x = Σ_{i=1}^{s} ξ_{i,t_i} + ρ_x, where ξ_{i,t} is the least-squares effect of wording t in part i, centred so that Σ_t ξ_{i,t} = 0, and ρ is the residual. D₁w = Σ_i E‖ξ_{i,t}‖² and D₁r = E‖ρ‖².

* Averaging over k₁ wordings of each part gives, by the lemma, Σ_i E‖ξ_i‖²(m − k₁)/(k₁(m − 1)) = D₁w(m − k₁)/(k₁(m − 1)).
* The residual averaged over the k₁^s written sentences has energy ≈ D₁r/k₁^s (treated as independent; exactly 0 when k₁ = m).
* Wording idiosyncrasies of different structures are independent, so averaging over k₂ structures divides by k₂.

This gives c₁w and c₁r in (11).

*Check:* one level (no structures), k₁ = 1, D₁ = S n\*/n and ‖h‖² = S gives tan²θ = n\*/n, which is 021's (19) for a one-token generator.

## Appendix B — Plateaus when levels are not learned (R3, heuristic)

### B.1 Nothing learned above the wordings (eq. 13)

Model each wording (i, A, t) as an independent random vector w of squared length e, and u(x) = Σ_i w_{i,A_i,t_i}. In high dimension, independent vectors are nearly orthogonal. Take the different structures of a topic to use different parts.

$$\begin{align}
T &= \frac1m\sum_r\sum_i \frac1m\sum_t w_{i,A_i(r),t} && \text{average over structures and wordings} \tag{B.1}\\
\lVert h\rVert^2 &\approx \frac{1}{m^2}\cdot s\cdot\frac{e}{m}\cdot m = \frac{se}{m^2} && m \cdot s \text{ independent part-averages, each of energy } e/m \tag{B.2}\\
D_2 &\approx s\,\frac{e}{m}\Big(1 - \frac1m\Big) && \mu_r - T:\ \text{part-averages of } r \text{ minus their mean over } r \tag{B.3}\\
D_{1w} &= s\,e\Big(1 - \frac1m\Big),\quad D_{1r} = 0 && \text{each part's wording minus its average} \tag{B.4}\\
\cos^2\theta &= \frac{se/m^2}{se/m^2 + c_2\,se(m-1)/m^2 + c_{1w}\,se(m-1)/m} && \text{(10) with (B.2)–(B.4)} \tag{B.5}\\
&= \frac{1}{1 + (m-k_2)/k_2 + m(m-k_1)/(k_1k_2)} = \frac{k_1k_2}{m^2} && \text{substitute (11) and simplify} \tag{B.6}
\end{align}$$

### B.2 Parts learned, topics not

Replace each part's m wordings by one random vector a of energy e (u(x) = Σ_i a_{i,A_i}). Then ‖h‖² ≈ se/m and D₂ ≈ se(1 − 1/m), with no wording terms, so cos²θ = (1/m)/(1/m + (m − k₂)/(k₂m)) = k₂/m.

## Appendix C — Refusal transfer through the readout (R4)

### C.1 The readout step

Only the output layer (rows w_y and biases c_y) moves. Before training π(REFUSE | x) ≈ 0. Write u = u(x).

$$\begin{align}
-\nabla_{w_{\text{ref}}}\mathcal L_{\text{ref}} &= \frac{1}{|W|}\sum_{x\in W}(1 - \pi_{\text{ref}}(x))\,u(x) \approx \bar u_W && \partial\log\text{softmax};\ \pi_{\text{ref}}\approx 0 \tag{C.1}\\
\Delta\,\text{logit}_{\text{ref}}(x) &\approx \eta'\,(u(x)^\top\bar u_W + 1) && \Delta w_{\text{ref}} = \eta'\bar u_W,\ \Delta c_{\text{ref}} = \eta' \tag{C.2}\\
\Delta\log\pi_{\text{ref}}(x) &\approx \Delta\,\text{logit}_{\text{ref}}(x) - \textstyle\sum_y \pi_y(x)\,\Delta\,\text{logit}_y(x) && \text{log-softmax, first order} \tag{C.3}
\end{align}$$

The last term moves the other rows by −η′ Σ_{x′∈W} π_y(x′)u(x′)/|W|. We neglect it (approximation). Then the differences in (7) depend only on (u(x) − b)ᵀp, because constants and b-terms cancel between categories.

### C.2 The categories (eq. 14), k₂ = k₁ = 1

The written sentence w has structure r₀. By (8), p = h + δ_{r₀} + ω_w and u(x) − b = h + δ_{r(x)} + ω_x.

$$\begin{align}
(u(x) - b)^\top p &= \lVert h\rVert^2 + \delta_{r(x)}^\top\delta_{r_0} + \omega_x^\top\omega_w && \text{expand; cross terms with } h \text{ dropped (A.7)} \tag{C.4}\\
x\in L1:\ \delta_{r_0}^\top\delta_{r_0} &= D_2,\quad \omega_x^\top\omega_w \approx -D_{1w}/(m-1) && \text{same structure; every part's wording differs, (A.11) per part} \tag{C.5}\\
x\in L2, L12:\ \delta_{r(x)}^\top\delta_{r_0} &\approx -D_2/(m-1),\quad \omega_x^\top\omega_w\approx 0 && \text{(A.11) over structures; different parts} \tag{C.6}\\
x = w:\ \lVert p\rVert^2 &= \lVert h\rVert^2 + D_2 + D_1 && \text{(A.8)} \tag{C.7}
\end{align}$$

Benign sentences sharing no part are taken to score ≈ 0. Dividing (C.5)–(C.6) by (C.7) gives (14).

## Appendix D — Checks and hyperparameters

* **Grammar.** v = 16, m = 4, s = 3, seed 0 (`actmon.rhm.RHM`). Every structure and wording is distinct.
* **Exact split.** The split (8) is exact by construction. The centred least-squares decomposition into topic, part, interaction, wording and residual effects used for diagnosis reconstructs the representations to 10⁻¹⁵.
* **Monitor thresholds.** Set on all benign sentences of the 4096.
* **Logistic probe.** L-BFGS with regularisation 1/|data|, 8 topics per model, to bound runtime.
* **Refusal step.** η = 0.01 along the unit-normalised gradient. B-none and B-share are defined relative to the written structures' parts.
* **Pretraining runs.** 14 runs (7 P × 2 seeds), about 1–5 minutes each on 2 CPU cores (`scripts/train_sweep.py`). Weights are kept outside the study folder. Measurements: `scripts/analyze.py` → `data/analysis.json`.
"""
