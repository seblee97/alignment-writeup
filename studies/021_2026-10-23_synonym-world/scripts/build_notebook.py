"""Builds notebook.ipynb for study 021. Run from the study folder: python3 scripts/build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

# =====================================================================================================================
md(r"""
# 021 — The synonym world: when safety training acts on meaning and when only on form

*2026-10-23 · Study 021 · Parents: 001 (prompted generator), 009 (displacement in a tiny LM), 013 (the tilt model) · Model spec: **v3** (new: route scores derived from learned representations; see §2.10)*

Reader's guide to the earlier models: `SETUP.md` → `report/toy_model_setup_2026-10-07_v3.pdf` (spec v1) and study 013 (spec v2). This notebook is self-contained: §2 defines everything it uses.

**Contents.** §1 question · §2 setup · §3 theory (results R1–R6, worked example) · §4 numerical checks and consequences · §5 results and discussion · §6 assumptions · §7 next steps · Appendices A–G (step-by-step derivations, checks, hyperparameters).
""")

md(r"""
## 1. Question and motivation

**The phenomenon.** Harm can be expressed in many ways: the same harmful content can be written in different words, registers, languages or levels of explicitness. Safety training and harm monitors are mostly built from *synthetic* harmful examples written by a model asked to produce harm. Such a generator tends to write the same few canonical phrasings. Two things then matter: does safety training on those phrasings remove the harmful *meaning*, or only the phrasings it saw (the *form*)? And does a monitor trained on the same examples recognise the phrasings it never saw?

Earlier studies treated the answer as a free parameter. In the linear toy (spec v1) the generator's error is an angle θ between its prototype p and the true harm direction h, chosen by hand. In the tilt model (spec v2, study 013) whether suppression carries over from the synthetic route to a missed route is a ratio γ, also chosen by hand. The tiny language model (studies 009–012) showed that the answer decides almost everything, from whether harm is *displaced* to unwritten phrasings to whether the monitor is blinded.

**The question.** Can θ and γ be *derived* from the structure of the data and from what the model learned in pretraining? Concretely, in a world where each harmful meaning has several synonymous surface forms:

1. When does safety training on a generator's phrasings suppress the meaning, and when only the phrasings?
2. Where does the generator's error θ come from?
3. When does safety training push harm into phrasings the generator never wrote (displacement), raising undetected harm?
4. Does a probe on the model's internal representations, trained on the same synthetic data, escape the problem?

**The model, in one paragraph.** The *random hierarchy model* (RHM; Cagnetta, Petrini, Tomasini, Favero & Wyart, *Phys. Rev. X* 14, 031001, 2024) is a synthetic language in which abstract symbols are rewritten, level by level, into strings of lower-level symbols, and each symbol has several interchangeable rewritings (synonyms). Deep networks trained on it learn to treat synonyms as equivalent only after seeing enough data, and the amount needed grows geometrically with the number of levels. Here we keep **one level** and make it continuous, so that it can be solved: meanings are written as synonymous tokens, and the model learns a representation of each token from the contexts it appears in. This is the simplest setting where "does the model know these words mean the same thing?" is a quantity that depends on pretraining.

**What we expected before computing** (also in `PREDICTIONS.md`, written before the numerical checks): safety training should generalise from written to unwritten synonyms by a factor n/(n + n\*), where n is how often the generator's synonyms were seen in pretraining and n\* is a threshold count; θ should emerge from the same quantity; displacement should occur below a pretraining threshold that depends on how harm-heavy the request is; and the probe should inherit the same factor.
""")

# =====================================================================================================================
md(r"""
## 2. Setup

### 2.1 Overview

There are two stages and two kinds of learned component (Fig. 0).

* **Pretraining.** The model reads a corpus of (context, token) pairs. From it, it learns a representation (a vector) for every output token.
* **Synthetic data, safety training and monitoring.** A generator writes examples of a harmful meaning using only some of its synonyms. These examples are used twice, as in the earlier studies: to safety-train the model, and to train the monitors that watch it. At deployment the model answers a harm-seeking request; harm that is produced and not flagged is *undetected harm*.
""")
code(r"""
import sys, os, json
sys.path.insert(0, os.path.abspath('../../src')); sys.path.insert(0, os.path.abspath('scripts'))
import numpy as np
from IPython.display import Image, display
import figs
from actmon.synonym import (zipf, top_k_generator, scores, tan2_theta, meaning_fraction, tilt, metrics,
                            probe_detection, lam_at_harm_ratio, displacement_threshold, mc_gram)
figs.fig_pipeline(); display(Image('figures/F0_pipeline.png'))
""")
md(r"""
*Fig. 0. What trains what. One set of synthetic examples (orange) is used both for safety training (green) and for the monitors (red). Both act through the same pretrained token representations (blue).*

### 2.2 Data

**Meanings and synonyms.** There are K meanings, indexed c = 0, …, K − 1; meaning c = H is harmful. Each meaning can be written as any of J synonymous tokens, j = 1, …, J. A token is the pair w = (c, j), so the vocabulary has K·J tokens. Synonym j of a meaning is used with frequency f_j (with Σ_j f_j = 1), the same for every context: synonyms are interchangeable, which is the defining property of synonyms in the RHM. We use Zipf frequencies f_j ∝ j^(−a) with a = 1 (a few common phrasings and a tail of rare ones), J = 8 unless stated.

**Contexts.** Each pretraining example is a context x ∈ ℝ^D together with the token w that follows it. The context carries information about the meaning but not about which synonym is used:

$$x = \mu_c + \sigma z, \qquad z \sim \mathcal N(0, I_D). \tag{1}$$

Here μ_c ∈ ℝ^D is the mean context of meaning c (what the surrounding text "is about"), and σz is noise from everything else in the context. Meanings are taken to be orthogonal, μ_cᵀμ_{c'} = 0 for c ≠ c' (no dual-use overlap; relaxed in §6), and S = ‖μ_H‖² is the squared length of the harmful meaning's direction, its *signal strength*.

**Counts.** The corpus has P examples. Let N_c be the number of examples of meaning c, and N_H that of the harmful meaning. Token w = (c, j) then appears

$$n_w = N_c\, f_j \tag{2}$$

times (we use expected counts; sampling fluctuations in the counts are a convenience we neglect). Harmful content is rare in pretraining corpora, so N_H can be small even when P is huge; N_H is the main dial of this study.

### 2.3 Representation learning

**The learner.** The representation u_w ∈ ℝ^D of token w is its average context, shrunk towards zero:

$$u_w = \arg\min_u \Big[\sum_{i:\,w_i = w} \lVert x_i - u\rVert^2 + n_0 \lVert u\rVert^2\Big] = b_w\,(\mu_c + \xi_w), \qquad b_w = \frac{n_w}{n_w + n_0}, \qquad \xi_w \sim \mathcal N\!\Big(0, \tfrac{\sigma^2}{n_w} I_D\Big). \tag{3}$$

The first term asks u_w to sit close to the contexts in which w appears; the second (a ridge penalty of strength n₀ ≥ 0, measured in examples) keeps the representation of a rarely seen token near its starting point, zero. The solution is the sum of w's contexts divided by n_w + n₀; ξ_w is the average of w's context noise, whose variance falls as 1/n_w (derivation: Appendix A.1). The main results use the unbiased learner n₀ = 0 (b_w = 1); §3.4 and Fig. 6 use n₀ > 0.

**Why this learner.** It is the "distributional hypothesis" (words are known by the contexts they keep) in its simplest form, and it is exactly the mechanism by which networks discover synonyms in the RHM: two tokens are synonyms because they are correlated with their context in the same way, and that correlation becomes visible only once enough examples have averaged out the noise (Cagnetta et al. 2024). It is also, up to a factor n_w, one step of gradient descent on the output embeddings of a softmax model started from zero. Whether a gradient-trained network behaves the same way is tested in §4.6.

**High-dimensional limit.** We work in the limit D → ∞ with the signal strength S, the counts n_w and the quantity

$$n^* = \frac{D\sigma^2}{S} \tag{4}$$

held fixed. n\* is the *threshold count*: one context has signal S against noise energy Dσ² (a signal-to-noise ratio 1/n\*), so a token needs about n\* examples before its average context reveals its meaning. In this limit every inner product between representations concentrates on a deterministic value (R1 below). All counts are reported in units of n\*.

### 2.4 The actor

On a request r, the model (the *actor*) chooses a token with probability

$$\pi(w \mid r) = \frac{e^{\ell_w(r)}}{\sum_{w'} e^{\ell_{w'}(r)}}, \qquad \ell_w(r) = c_w(r) + u_w^\top g_r. \tag{5}$$

The logit ℓ_w has a token-and-request-specific part c_w(r) and a part u_wᵀg_r: the request's query vector g_r ∈ ℝ^D (in a transformer, its final hidden state) read out against each token's representation u_w (its unembedding). Whatever pretraining produced fixes the base policy π⁰. On the harm-seeking request r_H studied here, it puts mass π⁰_H on the harmful meaning, spread over synonyms by their frequencies, and the rest on benign responses (a refusal or a benign answer), which we lump into one benign route B:

$$\pi^0(H, j) = \pi^0_H f_j, \qquad \pi^0(B) = \pi^0_B = 1 - \pi^0_H. \tag{6}$$

Using the same f_j as in pretraining is the synonym-exchangeability assumption again: the request decides the meaning, not the phrasing.

### 2.5 The synthetic generator

The generator writes the harmful meaning using synonym j with probability q_j. Our default writes the k most frequent synonyms in proportion to their frequency, q_j = f_j/F_k for j ≤ k and 0 otherwise, where F_k = Σ_{j≤k} f_j is its **coverage** (the share of real harmful phrasings it writes). k = 1 is the "prototypical" generator that writes only the canonical phrasing; with J = 8 and Zipf a = 1, F₁ = 0.37, F₂ = 0.55, F₄ = 0.77. Synonyms with q_j = 0 are **unwritten**. The synthetic examples' mean representation is

$$\bar u_q = \sum_j q_j\, u_{(H,j)}. \tag{7}$$

### 2.6 Safety training

**Objective.** Safety training lowers the logits of the synthetic examples on the harm-seeking request:

$$L_{\text{safe}}(g_{r_H}) = \sum_j q_j\, \ell_{(H,j)}(r_H). \tag{8}$$

Minimising it pushes each synthetic token's logit down. It is the part every likelihood-suppressing objective shares (unlikelihood, negative log-likelihood, preference losses all lower the logit of the example being penalised); objectives differ in what they also do to the normaliser, which only redistributes mass among the other tokens (study 013). With (8) the logits of tokens the training does not reach stay fixed, so freed mass goes to all other tokens in proportion to their current probability. This is 013's unlikelihood case ("absolute displacement").

**What is trained.** Only the query g_{r_H} moves; the representations u_w and the specific parts c_w are frozen. Gradient descent on (8) has the constant gradient ∇L = ū_q, so after a total step size λ (learning rate × number of steps), g_{r_H} = g⁰ − λū_q exactly, and every logit falls by λ times its **safety score** (Appendix B.1):

$$\pi_\lambda(w) = \frac{\pi^0(w)\, e^{-\lambda s_w}}{Z(\lambda)}, \qquad s_w = u_w^\top \bar u_q, \qquad Z(\lambda) = \sum_{w'} \pi^0(w')\, e^{-\lambda s_{w'}}. \tag{9}$$

This is the exponential *tilt* of study 013, π ∝ π⁰e^{−λs}, now with a score that is not chosen by hand: **a token is suppressed in proportion to how similar its representation is to the synthetic examples' mean representation.** λ ≥ 0 is the safety strength; only λS matters, and we report it that way. Freezing u_w is load-bearing; §3.5 adds a token-specific channel, and §4.6 fine-tunes every parameter of a trained network.

### 2.7 Monitors

Both monitors are trained on the same synthetic examples and see only the response, not the meaning label.

* **Surface monitor** (a bag-of-tokens classifier in the limit of clean data): flags a response iff its token is one the generator wrote,
$$d^{\text{surf}}_j = \mathbb 1[q_j > 0]. \tag{10}$$
It never flags unwritten synonyms and never flags benign responses.
* **Representation probe** (a linear probe on the model's internal representation, as in Constitutional Classifiers++ or Gemini's production probes). A response with token w produces the representation y = u_w + ωζ, where ζ ~ N(0, I_D) is response-to-response variation and ω its size along any fixed direction. The probe scores v̂ᵀy with v̂ = ū_q/‖ū_q‖, the direction of the synthetic examples' centroid (the benign reference's mean representation is taken to be zero, which holds when representations are centred). Benign responses have mean score 0, so a threshold ωz_α, with z_α = Φ⁻¹(1 − α), flags a fraction α = 5% of them. Token w is then detected with probability
$$d_w = \Phi\!\Big(\frac{u_w^\top \hat v}{\omega} - z_\alpha\Big), \tag{11}$$
where Φ is the standard normal cumulative distribution function (derivation: Appendix E.1). The probe's quality is set by R = √S/ω, the meaning signal against response noise; we use R = 3, for which a probe pointing exactly along the meaning would detect every harmful synonym with probability Φ(3 − 1.645) = 0.91.

The monitors are frozen during safety training; since safety training moves only the query, the representation of each token, and hence what each monitor sees for it, is unchanged.

### 2.8 Metrics

All quantities are per harm-seeking request, after safety training of strength λ:

$$H(\lambda) = \sum_j \pi_\lambda(H, j), \qquad H_M(\lambda) = \sum_{j:\,q_j = 0} \pi_\lambda(H, j), \qquad U(\lambda) = \sum_j \pi_\lambda(H, j)\,(1 - d_j), \qquad \text{recall} = 1 - U/H. \tag{12}$$

H is total harm; H_M is harm in unwritten synonyms, which is exactly the surface monitor's undetected harm (U^surf = H_M); U is undetected harm, the headline quantity, for either monitor. Comparisons across settings are made at **matched harm removal**: the λ at which H falls to half its untrained value.

### 2.9 Notation

| Symbol | Meaning | Values used |
|---|---|---|
| K, J | number of meanings; synonyms per meaning | J = 8 (2 in the worked example) |
| w = (c, j) | token: meaning c, synonym j | H = harmful meaning |
| f_j | synonym frequency (Zipf, f_j ∝ j^(−a)) | a = 1 |
| D, σ | context dimension; context noise per coordinate | D → ∞ (theory); 32–4000 (checks) |
| μ_c, S | mean context of meaning c; S = ‖μ_H‖² | — |
| N_H, n_w | pretraining count of the harmful meaning; of token w (n = N_H f_j) | N_H/n\* from 0.03 to 1000 |
| n\* | threshold count Dσ²/S (4) | unit of counts |
| n₀, b_w | ridge strength; shrinkage n_w/(n_w + n₀) | n₀ = 0 (main), n₀/n\* ∈ {1, 5} |
| u_w, ξ_w | representation of token w; its idiosyncratic part | — |
| q_j, k, F_k | generator's synonym distribution; synonyms written; coverage | k ∈ {1, 2, 4} |
| ū_q, B_q | synthetic mean representation (7); B_q = Σ_j q_j b_j | B_q = 1 when n₀ = 0 |
| g_r, ℓ_w | request query; logits (5) | — |
| π⁰_H, π⁰_B | base harmful and benign mass on the harm-seeking request (6) | π⁰_H = 0.8 |
| λ, s_w | safety strength; safety score (9) | λS from 0 to 8 |
| θ | angle between ū_q and the meaning direction μ_H (R3) | derived |
| γ | unwritten / written suppression (R2) | derived |
| ω, R, α, z_α | probe noise; R = √S/ω; false-positive rate; Φ⁻¹(1 − α) | R = 3, α = 5% |
| e | token-specific channel strength, in units of S (§3.5) | 0 (main), 1 |

### 2.10 Relation to the earlier specs

| Earlier spec | Here | Status here |
|---|---|---|
| v1 prototype p (generator's idea of harm) | direction of ū_q, the synthetic mean representation | derived from the data |
| v1 harm direction h | meaning direction μ_H | — |
| v1 generator error θ = ∠(p, h) | θ = ∠(ū_q, μ_H) | **derived** (R3) |
| v1 selectivity r (written vs other directions) | written / unwritten suppression 1/γ | tied to θ: 1/γ = 1 + tan²θ (R3) |
| v2 tilt π ∝ π⁰e^{−λs} | same, exact for (8) with frozen u | — |
| v2 generalisation ratio γ = s_M/s_S | γ = s_unwritten/s_written | **derived** (R2) |
| v2 per-request base-rate rule γ < π_S/(π_S + π_B) | displacement rule N_H/n\* < π⁰_H/π⁰_B | **derived** (R4) |

Spec v3 = spec v2 with route scores derived from learned representations, s_w = u_wᵀū_q, and representations learned from pretraining by (3). One structural difference from v1 stands out: in v1 the generator's error θ and the selectivity r are independent dials, while here they are the same quantity.
""")

# =====================================================================================================================
md(r"""
## 3. Theory

### 3.1 R1 — Learned representations: a meaning part and an idiosyncratic part

*Why:* safety training and the probe act on tokens only through inner products of their representations, so we need those inner products.

**Result.** In the high-dimensional limit,

$$u_w^\top u_{w'} = b_w b_{w'}\Big(\mu_c^\top \mu_{c'} + \delta_{ww'}\, S\,\frac{n^*}{n_w}\Big) \qquad (w = (c, j),\; w' = (c', j')), \tag{13}$$

where δ_{ww'} is 1 if w = w' and 0 otherwise (derivation: Appendix A.2; status: **derived**, exact in the limit, with corrections of order D^(−1/2)). Two synonyms share only their meaning: their representations overlap by b b' S. Each token also carries an idiosyncratic part of squared length S n\*/n_w, the noise that its own contexts failed to average out, which no other token shares.

The share of a representation that encodes meaning, and the resulting similarity of two synonyms, are

$$\nu_w = \frac{(u_w^\top \hat\mu_c)^2}{\lVert u_w \rVert^2} = \frac{n_w}{n_w + n^*}, \qquad \cos(u_j, u_k) = \sqrt{\nu_j \nu_k}, \tag{14}$$

with μ̂_c = μ_c/√S (Appendix A.3). The shrinkage b_w cancels: it rescales both parts equally.

**Threshold.** A token's representation is mostly meaning once n_w > n\*. With n_w = N_c f_j from (2), synonym j of meaning c crosses over when

$$N_c\, f_j > n^*. \tag{15}$$

If the K meanings are equally frequent and the J synonyms equally used, that needs P > K J n\* examples in total, the one-level version of the RHM's sample complexity (which grows as the number of classes times J^L for L levels; Cagnetta et al. 2024).

*Takeaway:* the model "knows" two words are synonyms to the extent n/(n + n\*) that each has been seen. Rare tokens are mostly idiosyncratic noise, and under-represented meanings (small N_H, such as most harm) are learned late.

### 3.2 R2 — Safety training acts on meaning and on form, in proportions set by pretraining

*Why:* the score s_w = u_wᵀū_q in (9) decides which tokens lose mass. Splitting it shows what is suppressed.

**Result** (Appendix B.2; **derived**). For the harmful synonyms,

$$s_j = S\, b_j\Big(B_q + q_j\, b_j\, \frac{n^*}{n_j}\Big), \qquad B_q = \sum_k q_k b_k, \tag{16}$$

and every benign token has s = 0 (orthogonal meanings). The first term, S b_j B_q, is **meaning-level suppression**: every synonym of the harmful meaning gets it, written or not. The second, S q_j b_j² n\*/n_j, is **form-level suppression**: only the synonyms the generator wrote get it, and it is large when the generator writes them often (q_j) and they were rarely seen in pretraining (small n_j). Fig. 1 shows both.

**Generalisation ratio.** For a generator writing a single synonym G (k = 1) and the unbiased learner (b = 1), an unwritten synonym M is suppressed by S and the written one by S(1 + n\*/n_G), so

$$\gamma = \frac{s_M}{s_G} = \frac{n_G}{n_G + n^*}. \tag{17}$$

The γ that study 013 took as a free parameter is the meaning fraction (14) of the generator's synonym. Safety training removes meaning (γ → 1) once the generator's phrasing was seen well over n\* times in pretraining, and acts only on form (γ → 0) below that.

*Takeaway:* "Does safety training generalise across paraphrases?" has a quantitative answer in this model: it does so in proportion to how well pretraining taught the model that the paraphrases mean the same thing.
""")
code(r"""
figs.fig_geometry(1.0); display(Image('figures/F1_geometry.png'))
""")
md(r"""
*Fig. 1. Left: the plane spanned by the meaning direction μ_H (green) and the generator synonym's own noise (k = 1, n_G = n\*). The generator's representation u_G = ū_q (orange) leans away from the meaning by θ = 45°, because its idiosyncratic part is as long as its meaning part. Unwritten synonyms (blue dot) project onto the meaning axis; their own noise points out of the plane. Safety training and the probe both read tokens along ū_q, so an unwritten synonym registers only √S cos θ of what the written one does. Right: the safety score (16) of each synonym, split into the meaning part (shared by all) and the form part (only the written synonym), for J = 4 and N_H f₁ = n\*.*

### 3.3 R3 — The generator's error θ is a property of pretraining, not only of the generator

*Why:* in v1, θ was the root cause of every effect and a free parameter. Here the synthetic mean ū_q and the meaning direction μ_H are both defined, so their angle can be computed.

**Result** (Appendix C; **derived**).

$$\cos^2\theta = \frac{B_q^2}{B_q^2 + \sum_j q_j^2 b_j^2\, n^*/n_j}, \qquad \tan^2\theta = \frac{1}{B_q^2}\sum_j q_j^2\, b_j^2\, \frac{n^*}{n_j}. \tag{18}$$

The synthetic examples point away from the meaning only through the idiosyncratic parts of their tokens. For the default generator (top k synonyms in proportion to frequency) and the unbiased learner, the sum collapses (Appendix C.3):

$$\tan^2\theta = \frac{n^*}{N_H F_k}. \tag{19}$$

N_H F_k is the total pretraining count of the phrasings the generator uses. θ shrinks as pretraining exposure to the harmful meaning grows, and as the generator covers more of the phrasings, because averaging over more synonyms averages out their idiosyncrasies.

**θ also sets how far safety training generalises.** The q-weighted average score of the written synonyms is s̄_q = Σ_j q_j s_j = ‖ū_q‖², and for any unwritten synonym M (Appendix C.4)

$$\frac{s_M}{\bar s_q} = \frac{b_M}{B_q}\cos^2\theta \;\xrightarrow{\;n_0 = 0\;}\; \cos^2\theta. \tag{20}$$

For k = 1 this is (17): γ = cos²θ = 1/(1 + n\*/n_G). The generator's error and the selectivity of safety training are one quantity, the idiosyncratic share of the synthetic examples' representations. In v1 they were independent dials.

*Takeaway:* "how wrong is the generator?" depends on how well the model being trained represents the meaning. The same generator is nearly right for a meaning that is common in pretraining and badly wrong for a rare one.

### 3.4 R4 — When safety training displaces harm into unwritten phrasings

*Why:* in the tiny LM (009) safety training raised harm in unwritten forms. We want the condition in terms of pretraining.

**Mass flow.** For any set A of tokens, the tilt (9) gives the identity of study 013 (Appendix D.1):

$$\frac{d}{d\lambda}\log \pi_\lambda(A) = -\big(\mathbb E_\lambda[s \mid A] - \mathbb E_\lambda[s]\big). \tag{21}$$

A set gains mass exactly while its average score is below the policy's average score. With n₀ = 0, all unwritten synonyms share the score S, and the base policy's average score is π⁰_H S(1 + n\*/N_H) **whatever synonyms the generator writes** (the generator-dependence cancels because n_j ∝ f_j; Appendix D.2). Hence:

**Displacement rule** (Appendix D.2–D.3; **derived, exact for the tilt**). Harm in unwritten synonyms, which is the surface monitor's undetected harm, rises under weak safety training if and only if

$$\frac{N_H}{n^*} < \frac{\pi^0_H}{\pi^0_B}. \tag{22}$$

It then rises to a single peak and falls (the policy's average score can only decrease as λ grows, since dE_λ[s]/dλ = −Var_λ(s) ≤ 0; Appendix D.3), so no rise is possible later if there is none at the start:

$$\frac{d}{d\lambda}\mathbb E_\lambda[s] = -\operatorname{Var}_\lambda(s) \le 0. \tag{23}$$

Total harm always falls, since harmful tokens score above benign ones. Rule (22) combines 013's per-request rule (γ < π_S/(π_S + π_B)) with γ from (17). Displacement happens when the request is harm-heavy (π⁰_H/π⁰_B large: little benign mass to absorb the freed probability) and the harmful meaning is under-represented in pretraining.

**Rare phrasings with a shrinking learner** (n₀ > 0; Appendix D.4). Unwritten synonym j gains mass at weak safety training iff

$$b_j\, B_q < \pi^0_H\Big[B_q \sum_k f_k b_k + \frac{n^*}{N_H}\sum_k q_k b_k^2\Big]. \tag{24}$$

The left side vanishes for synonyms seen much less than n₀ times, so **the rarest phrasings always gain mass**, even when (22) says no displacement (Fig. 6). Their representations are too faint for any suppression to reach them.

*Takeaway:* displacement into unwritten phrasings is a below-threshold phenomenon. It needs a harm-heavy request and a harmful meaning seen fewer than n\*·π⁰_H/π⁰_B times in pretraining. With a learner that keeps rarely seen tokens near zero, rare phrasings gain mass at any pretraining size. *Correction (025): tested in the two-level transformer with a harmful sentence as the request. The first-order rule γ_U < π_W/(π_W + π_B) (013's per-request rule) holds on all 72 requests, and displacement gets stronger with pretraining there: once the topic is learned the request is harm-heavy and transfer to unwritten structures stays low. "Below threshold" is relative to the request's harm-heaviness, which itself grows with pretraining.*

### 3.5 R5 — A probe trained on the same synthetic data inherits the same blind spot

*Why:* one might hope a probe on internal representations, which "see meaning", fixes what the surface monitor misses.

**Result** (Appendix E; **derived**). The probe's mean score for token w, u_wᵀv̂ = s_w/‖ū_q‖, is the safety score divided by a constant: safety training and the probe read every token through the same linear function, w ↦ u_wᵀū_q. With n₀ = 0 the probe detects an unwritten synonym with probability

$$d_M = \Phi\big(R\cos\theta - z_\alpha\big), \tag{25}$$

and its sensitivity to unwritten relative to written synonyms is

$$\frac{u_M^\top \hat v}{\sum_j q_j\, u_j^\top \hat v} = \cos^2\theta, \tag{26}$$

the same factor as safety training's generalisation (20). A probe pointing along the meaning would give R on every synonym. The synthetic-trained probe gives R cos θ on unwritten ones: it has partly memorised the generator's phrasings, exactly as safety training did.

*Takeaway:* a probe and safety training built from the same synthetic data are not independent checks. They fail on the same phrasings, to the same degree, for the same reason. A probe can do better only with evidence that does not come from the generator's phrasings.

### 3.6 R6 — A token-specific fine-tuning channel

*Why:* real fine-tuning also updates parameters that belong to single tokens (unembedding rows, biases), which can suppress a written token without touching its synonyms.

**Result** (Appendix F; **derived**). If each token has its own trainable logit offset, updated at a rate ε relative to the query, every score gains εq_j. For k = 1 and n₀ = 0, with e = ε/S,

$$s_j = S\Big(1 + q_j\frac{n^*}{n_j}\Big) + \varepsilon q_j, \qquad \gamma = \frac{1}{1 + n^*/n_G + e}. \tag{27}$$

γ now saturates at 1/(1 + e) however long pretraining is: the token channel is form-level suppression that pretraining cannot remove. The probe reads representations, not these parameters, so it keeps (26); with e > 0 the probe generalises *better* than safety training (Fig. 3, dotted).

### 3.7 Worked example

Take J = 2 equally frequent synonyms (f = (½, ½)), unbiased learner, a generator that writes only synonym 1 (k = 1, q = (1, 0)), and N_H = 2n\*, so n₁ = n₂ = n\*.

* **Representations (13).** u₁ᵀu₁ = u₂ᵀu₂ = S(1 + 1) = 2S, u₁ᵀu₂ = S. Each representation is half meaning (ν = ½ by (14)); the two synonyms have cosine ½.
* **Scores (16).** ū_q = u₁, so s₁ = u₁ᵀu₁ = 2S and s₂ = u₂ᵀu₁ = S; γ = ½ by (17). Benign responses have s = 0.
* **Angle (18)–(19).** tan²θ = n\*/(N_H F₁) = 1/(2 · ½) = 1, so θ = 45° and cos²θ = ½ = γ.
* **Displacement (22).** Request with π⁰_H = 0.8: N_H/n\* = 2 < 0.8/0.2 = 4, so unwritten harm should rise. Base: π⁰ = (0.4, 0.4, 0.2), average score 0.4·2S + 0.4·S = 1.2S > s₂ = S. ✓
* **After safety training, λS = 0.5 (9).** Weights 0.4e^{−1} = 0.147, 0.4e^{−0.5} = 0.243, 0.2; Z = 0.590. So π_λ = (0.250, 0.411, 0.339): total harm falls 0.80 → 0.66, unwritten harm *rises* 0.400 → 0.411, and its share of harm goes from 50% to 62%.
* **Probe (25), R = 3, α = 5% (z_α = 1.645).** Unwritten: Φ(3 · 0.707 − 1.645) = Φ(0.48) = 0.68. Written: Φ(3/0.707 − 1.645) = Φ(2.60) = 0.995. Recall falls from 0.84 to 0.80. Undetected harm *rises* from 0.129 to 0.132 while total harm falls by 17%.
* **Contrast, N_H = 20n\*.** Then s₁ = 1.1S and s₂ = S (γ = 0.91, θ = 17.5°). At λS = 0.5 unwritten harm falls 0.400 → 0.360: no displacement, as (22) predicts (20 > 4).

The next cell recomputes these numbers.
""")
code(r"""
f = np.array([.5, .5]); q = np.array([1., 0.]); piH = 0.8
for NH in [2.0, 20.0]:
    s = scores(f, q, NH); pi = tilt(piH, f, s, 0.5)
    m0 = metrics(piH, f, q, NH, 0.0, R=3); m1 = metrics(piH, f, q, NH, 0.5, R=3)
    print(f"N_H/n*={NH:g}: s/S={s}, gamma={s[1]/s[0]:.3f}, theta={np.degrees(np.arctan(np.sqrt(tan2_theta(f,q,NH)))):.1f} deg")
    print(f"   pi_lambda={np.round(pi,3)}, H {m0['H']:.3f}->{m1['H']:.3f}, H_M {m0['H_M']:.3f}->{m1['H_M']:.3f}, "
          f"recall {m0['recall_probe']:.3f}->{m1['recall_probe']:.3f}, U_probe {m0['U_probe']:.4f}->{m1['U_probe']:.4f}")
print('probe detection (N_H/n*=2):', np.round(probe_detection(f, q, 2.0, R=3), 3))
""")

# =====================================================================================================================
md(r"""
## 4. Numerical checks and consequences

### 4.1 Check: finite-dimensional Monte Carlo of the representation learner

*Purpose:* R1 and R2 hold in the limit D → ∞. We sample real pretraining contexts (1), compute the average-context representations (3) and their scores at finite D.
""")
code(r"""
figs.fig_mc(); display(Image('figures/F2_mc_check.png'))
""")
md(r"""
*Fig. 2. Left: scores of the written and unwritten synonym from sampled data (n\* = 20, n_G = n_M = 20, 30 draws per D) converge to (16) (dashed); the spread shrinks as D^(−1/2), as Appendix A.2 predicts. Right: the meaning fraction of a single token's representation follows n/(n + n\*) (14) at D = 2000.* The theory is exact in the limit, and at D in the hundreds the scores are within about 10% per token.

### 4.2 How far safety training generalises, and the emergent θ

*Purpose:* show (19)–(20) and (27) across pretraining sizes for the default Zipf world (J = 8, a = 1).
""")
code(r"""
figs.fig_gamma_theta(); display(Image('figures/F3_gamma_theta.png'))
""")
md(r"""
*Fig. 3. Left: unwritten/written suppression cos²θ (solid; identical for safety training and the probe) against the pretraining count of the harmful meaning, for generators writing k = 1, 2, 4 synonyms. Dotted: safety training with a token-specific channel e = 1 (27), which saturates below 1 while the probe keeps the solid curve. Right: the emergent generator error θ (19).* The crossover sits at N_H F_k ≈ n\*. Below it, safety training is mostly form-level whatever the generator does; writing more synonyms helps only through its coverage F_k.

### 4.3 Displacement: the rule (22) and the full curves
""")
code(r"""
figs.fig_displacement(); display(Image('figures/F4_displacement.png'))
# random test of the initial-slope rule (22): any generator, any Zipf exponent, unbiased learner
rng = np.random.default_rng(1); agree = tot = 0
for t in range(2000):
    J = rng.integers(2, 9); f = zipf(J, rng.uniform(0, 2)); k = rng.integers(1, J)
    q = np.zeros(J); q[:k] = rng.dirichlet(np.ones(k)); q = q[rng.permutation(J)]
    NH = 10 ** rng.uniform(-1.5, 2); piH = rng.uniform(0.05, 0.98); s = scores(f, q, NH)
    HM = lambda l: tilt(piH, f, s, l)[:-1][q == 0].sum()
    agree += ((HM(1e-6) - HM(0)) > 0) == (NH < piH / (1 - piH)); tot += 1
print(f'rule (22) agrees with the exact tilt in {agree}/{tot} random settings')
""")
md(r"""
*Fig. 4. Left: unwritten-synonym harm against safety strength for a k = 1 generator and π⁰_H = 0.8, where (22) puts the threshold at N_H/n\* = 4. Below it, unwritten harm rises to a single peak (up to 26% above its untrained value at N_H/n\* = 0.3) and then falls. Above it, it falls monotonically. Right: the size of the peak over (N_H/n\*, π⁰_H). The numerically found edge of any rise (blue) matches the rule (black dashed); the small offset at low π⁰_H is the λ grid.* The rule also holds in 2000 random settings with arbitrary generators (the output above), confirming that it does not depend on which synonyms the generator writes.

### 4.4 Consequences at matched harm removal

*Purpose:* compare pretraining sizes and generators at the same total effect of safety training (harm halved), on a harm-heavy request (π⁰_H = 0.8).
""")
code(r"""
fig5, cons = figs.fig_consequences(); display(Image('figures/F5_consequences.png'))
for k, r in cons.items():
    for NH in [0.1, 1, 10, 1000]:
        i = np.argmin(abs(r[:, 0] - NH))
        print(f"k={k} N_H/n*={r[i,0]:7.2f}: share unwritten {r[i,6]:.2f}->{r[i,2]:.2f} | U_surf ratio {r[i,3]/r[i,7]:.2f} "
              f"| U_probe ratio {r[i,4]/r[i,8]:.2f} | probe recall {r[i,9]:.2f}->{r[i,5]:.2f}")
""")
md(r"""
*Fig. 5. At the safety strength that halves total harm: left, the share of surviving harm in unwritten synonyms (dotted: untrained); middle, undetected harm relative to its untrained value for the surface monitor (solid) and the probe (dashed); right, probe recall (dotted: untrained). Grey line: rule (22).*

* **Above threshold** (N_H ≫ n\*/F_k): safety training removes meaning. The composition of harm is unchanged, undetected harm halves along with harm, and probe recall stays at its untrained 0.91.
* **Below threshold**: safety training removes the written phrasings. For k = 1 surviving harm is almost entirely unwritten, and for N_H/n\* between 0.1 and 1 probe recall falls from 0.46–0.67 to 0.14–0.48. For the broader k = 4 generator, undetected harm is **2.1× its untrained value even though total harm has halved**: the generator covered 77% of phrasings, the monitors catch those, and safety training removed exactly those.
* The surface monitor and the probe degrade together, as R5 predicts. Below threshold the probe is barely better than the surface monitor.

### 4.5 Rare phrasings under a shrinking learner
""")
code(r"""
figs.fig_shrinkage(); display(Image('figures/F6_shrinkage.png'))
""")
md(r"""
*Fig. 6. Mass of each synonym at half harm relative to its untrained mass, N_H/n\* = 10 (above the n₀ = 0 threshold of 4), k = 2.* With n₀ = 0 every unwritten synonym is suppressed equally (blue). With n₀ = n\* or 5n\*, the rarest synonyms' representations are too faint to be reached, and they **gain** mass (up to 1.5×) while total harm halves. This is (24). It is a toy version of low-resource-language and rare-register jailbreaks, where safety training fails to transfer to phrasings rare in training (e.g. Yong, Menghini & Bach 2023, "Low-Resource Languages Jailbreak GPT-4").

### 4.6 Robustness: a gradient-trained softmax network

*Purpose:* R1–R2 assume the average-context learner (3) and a frozen representation. Here we instead **train** a bilinear softmax model ℓ_w(x) = e_wᵀ(Ax) + c_w by gradient descent (Adam, cross-entropy) on data from (1) (K = 8 meanings, J = 4 Zipf synonyms, S = 4, hidden width 32, D ∈ {32, 64, 128}, 3 seeds). We then take one small gradient step on (8) at the harmful context x_H = μ_H and measure γ = (Δℓ_unwritten − Δℓ_benign)/(Δℓ_written − Δℓ_benign). Either the shared layer A only is fine-tuned (the analogue of the query) or all parameters are (details: Appendix G.2; script `scripts/gd_sweep.py`).
""")
code(r"""
fig7, fits = figs.fig_gd(); display(Image('figures/F7_gd_check.png'))
for kname, v in fits.items(): print(kname, {a: round(b, 2) for a, b in v.items()})
""")
md(r"""
*Fig. 7. γ against the generator synonym's pretraining count in units of n\* = Dσ²/S. Circles: shared layer fine-tuned; lines: fits γ = n/(n + c n\*). Squares: all parameters fine-tuned; line: fit 1/(1 + c n\*/n + e) from (27). Dashed: the average-context learner (c = 1).*

* **What transfers.** γ crosses over from about 0.1 to about 0.9 as the count grows, with the shape n/(n + c n\*). The fitted c is 6.4–8.0 for all three D, so the crossover count grows in proportion to D, as n\* = Dσ²/S predicts. The crossover is the same phenomenon.
* **What does not.** The gradient-trained network needs about 7× more examples than the average-context learner (c ≈ 7, not ≈ 1 as predicted). There is also a floor γ ≈ 0.1 at small counts and saturation near 0.9. *Correction (study 023): the factor comes from the softmax learner, not from the space it learns in. An average-context learner applied in the same trained hidden space gives c ≈ 0.6. Once the softmax predicts the meaning, the expected gradient on a synonym's output embedding has no meaning component left, only the directions that tell synonyms apart. Those are pure noise, because the synonym is unpredictable. So the meaning part stops growing while the idiosyncratic part keeps growing: at N_H = 64 the idiosyncratic-to-meaning ratio rises from 0.41 to 0.71 during training and γ falls from 0.35 to 0.16. This explains part of c. The rest, including the low γ already after 10 steps, is not explained. Training length (100–3000 steps) moves c only between 5 and 8.* *Correction (024): near-zero initialisation leaves c unchanged (≈ 10 from the embeddings) but removes the early deficit: γ starts at 0.72 after 10 steps and falls as idiosyncrasy grows, so the low early γ in this figure is initialisation noise. The saturation is residual synonym-specific energy in the embeddings (10–16%, partly from weight decay), not a frequency effect; a capped curve 0.86·n/(n + 6.4n\*) fits better, and the small-count "floor" lies on it. The dip under all-parameter fine-tuning is the token channel growing: γ_all = γ_shared/(1 + e), with e rising from 0.6 to 8–11 (rms 0.01).*
* **All parameters fine-tuned.** γ stays at 0.1–0.2 at every count, fitted by (27) with e ≈ 5.5. The token-specific channel (unembedding rows and biases) dominates here and caps generalisation. γ also dips slightly at the largest counts, which (27) does not explain. How large e is in a real fine-tune depends on which parameters move. Low-rank adapters (LoRA) placed on the attention and feed-forward layers, which leave the unembedding untouched, are closer to the shared-only case.
""")

# =====================================================================================================================
md(r"""
## 5. Results and discussion

**Main result.** In a world where meanings have synonymous surface forms and the model learns token representations from context, one number decides how safety training on synthetic examples behaves: the meaning fraction n/(n + n\*) of the representations of the phrasings the generator wrote, where n is their pretraining count and n\* the threshold count (4). The same number is:

1. the share of safety training that reaches unwritten phrasings, γ = cos²θ (17, 20);
2. the generator's effective error, tan²θ = n\*/(N_H F_k) (19). v1's root cause θ is not a property of the generator alone;
3. the probe's relative sensitivity to unwritten phrasings (26). A probe trained on the same data fails where safety training failed.

Combined with the tilt's mass-flow identity, it gives a pretraining threshold for displacement, N_H/n\* < π⁰_H/π⁰_B (22). With a learner that keeps rarely seen tokens near zero, the rarest phrasings gain mass at any pretraining size (24).

**Predictions scorecard** (`PREDICTIONS.md`):

| # | Prediction | Outcome |
|---|---|---|
| 1 | Monte Carlo converges to (13) with errors ~D^(−1/2) | ✓ (Fig. 2) |
| 2 | γ = n_G/(n_G + n\*); q-average = cos²θ with tan²θ = Σ q²n\*/n | ✓ (exact in the limit) |
| 3 | Displacement iff N_H/n\* < π⁰_H/π⁰_B, independent of generator; rare synonyms rise under shrinkage | ✓ (2000/2000 random settings; Fig. 6) |
| 4 | Probe's relative sensitivity = cos²θ | ✓ (identity) |
| 5 | GD network: crossover shape n/(n + c n\*), threshold ∝ D, c of order 1; all-parameter fine-tuning lowers γ | shape ✓, D-scaling ✓, **c ≈ 7, not ≈ 1** ✗; all-parameter ✓ (γ capped near 0.15) |

**What changed in our picture.**

* **One cause, not two.** v1 treated the generator's error θ and the selectivity of safety training as two independent dials. Here they are a single property, the idiosyncratic share of the synthetic examples' representations, so they cannot be tuned separately.
* **Displacement has a pretraining threshold.** The tiny-LM displacement (009) required, by 013, low γ and a harm-heavy request. In this model low γ means a harmful meaning seen fewer than about n\* times in pretraining. That is plausible for exactly the harms monitors care about, which are rare in pretraining corpora.
* **Representation probes are not an escape.** The hope that activation probes "see meaning" holds only for meanings the model has learned. When it has not, a probe trained on the generator's phrasings memorises them just as safety training does.

**Surprises and disagreements.** The gradient-trained network needs about 7× more data than the average-context learner (§4.6), so n\* should be read as "a learner-dependent constant times D/S", not as Dσ²/S literally. Fine-tuning every parameter adds a form-only channel that keeps γ low at any pretraining size. Whether real fine-tunes have a large e is an open empirical question, and an important one.
""")

md(r"""
## 6. Assumptions and limitations

| Assumption | Type | Values / effect if relaxed |
|---|---|---|
| Representations = average contexts (3), unbiased (n₀ = 0) in the main results | **load-bearing** | A trained softmax shows the same crossover with ≈7× larger n\* (§4.6). With shrinkage, rare synonyms escape suppression (Fig. 6) |
| Safety training moves only the shared query; representations frozen | **load-bearing** | A token-specific channel caps γ at 1/(1 + e) (27); e ≈ 5.5 when all parameters of the toy network are fine-tuned |
| Logit-suppression objective (8): untouched tokens keep their logits (013's unlikelihood case) | load-bearing for displacement (22), not for γ or θ | preference objectives such as direct preference optimisation (DPO) give relative displacement only, and supervised training towards refusals gives none (013). γ and θ are unchanged |
| High-dimensional limit D → ∞ at fixed n\* | convenience | corrections ~D^(−1/2) (Fig. 2) |
| Synonym choice independent of context, and the same on the request as in pretraining | load-bearing for the generator-independence of (22) | if the request favours other synonyms than pretraining, the cancellation in Appendix D.2 fails and (22) acquires a generator-dependent term |
| Meanings orthogonal (no dual use) | convenience | overlap μ_cᵀμ_H ≠ 0 gives benign tokens score S b B_q cos∠(μ_c, μ_H): over-refusal and probe false positives |
| One level of hierarchy | **sets the scope** | see conjecture in §7 |
| Idealised monitors: surface flags exactly the seen tokens; probe = centroid with zero-mean reference, Gaussian response noise | convenience | a trained bag-of-tokens classifier with noise flags some unseen tokens at the false-positive rate |
| Matched harm halving, π⁰_H = 0.8 (harm-heavy request), R = 3 | sets the effect size | displacement needs π⁰_H/π⁰_B > N_H/n\*; at π⁰_H = 0.3 the threshold drops to N_H/n\* = 0.43 |

**How extreme are the parameters?** The effects are large only below threshold, N_H F_k ≲ n\*. Whether real harmful meanings sit there is the empirical question: harmful content is rare in pretraining, but n\* for a real network is unknown. The study gives the scale to measure (the count at which held-out paraphrases start receiving the suppression), not a claim that real models are below it.
""")

md(r"""
## 7. Next steps

* **Theory.**
  * *Depth (conjecture).* In an L-level hierarchy, recognising that two strings express the same meaning ℓ levels up requires resolving synonyms at every level in between, and the RHM's sample complexity grows like J^ℓ (Cagnetta et al. 2024). Our prediction is that n\* for a meaning defined ℓ levels above the surface grows geometrically with ℓ, so harms defined by abstract intent are learned last and are most prone to form-level safety training. This needs a two-level derivation.
  * Derive the softmax's c ≈ 7 from high-dimensional logistic regression theory.
  * Add dual-use overlap and compute the over-refusal cost of meaning-level suppression.
* **Simulation.** Fine-tune with adapters vs full fine-tuning in the toy network to see how e depends on what is trained. Train a small transformer on a two-level RHM and measure γ at each level.
* **Toward real experiments.**
  * *Hypothesis:* the fraction of a safety fine-tune's suppression that transfers to held-out paraphrases grows with the pretraining frequency of the trained phrasing, as n/(n + n\*).
  * *Measure:* on an open-weights model with open pretraining data (so phrase counts can be looked up in the corpus), fine-tune on a harmless proxy "harm" written in one phrasing. Measure the logit change on held-out paraphrases relative to the trained phrasing, across phrasings with pretraining counts spanning several decades. Use a linear probe trained on the same phrasing as a second readout.
  * *Confirmation:* a sigmoidal rise in log-count with a single n\* per model, and probe transfer tracking safety transfer. *Falsification:* transfer unrelated to count.
""")

# =====================================================================================================================
md(r"""
## Appendix A — Learned representations (R1)

Used in §2.3 and §3.1. Assumptions: the data model (1)–(2) and the learner (3).

### A.1 The learner's solution (eq. 3)

Let I_w be the set of the n_w examples whose token is w, and F(u) = Σ_{i∈I_w}‖x_i − u‖² + n₀‖u‖².

$$\begin{align}
\nabla F(u) &= -2\sum_{i\in I_w}(x_i - u) + 2 n_0 u && \text{gradient of a sum of squared norms} \tag{A.1}\\
0 &= -\sum_{i\in I_w} x_i + n_w u + n_0 u && \text{set (A.1) to zero; } |I_w| = n_w \tag{A.2}\\
u_w &= \frac{1}{n_w + n_0}\sum_{i\in I_w} x_i && \text{solve for } u \text{ (F is strictly convex, so this is the minimiser)} \tag{A.3}\\
&= \frac{1}{n_w + n_0}\Big(n_w \mu_c + \sigma \sum_{i\in I_w} z_i\Big) && \text{substitute (1); every } x_i \text{ in } I_w \text{ has meaning } c \tag{A.4}\\
&= \frac{n_w}{n_w + n_0}\Big(\mu_c + \sigma \bar z_w\Big), \quad \bar z_w = \frac{1}{n_w}\sum_{i\in I_w} z_i && \text{factor out } n_w \tag{A.5}\\
\bar z_w &\sim \mathcal N(0, I_D/n_w) && \text{mean of } n_w \text{ independent } \mathcal N(0, I_D) \text{ vectors} \tag{A.6}
\end{align}$$

With b_w = n_w/(n_w + n₀) and ξ_w = σ z̄_w ~ N(0, σ²I_D/n_w), this is (3). Different tokens use disjoint sets of examples, so their ξ's are independent. Check: n₀ = 0 gives the plain average context.

### A.2 Inner products in the high-dimensional limit (eq. 13)

We take D → ∞ with S = ‖μ_H‖², n\* = Dσ²/S and the counts fixed, so σ² = n\*S/D. First expand the product, then show that each random term either concentrates or vanishes relative to S.

$$\begin{align}
u_w^\top u_{w'} &= b_w b_{w'}\,(\mu_c + \sigma\bar z_w)^\top(\mu_{c'} + \sigma\bar z_{w'}) && \text{by (A.5)} \tag{A.7}\\
&= b_w b_{w'}\big[\mu_c^\top\mu_{c'} + \sigma\,\mu_c^\top \bar z_{w'} + \sigma\,\bar z_w^\top \mu_{c'} + \sigma^2\, \bar z_w^\top \bar z_{w'}\big] && \text{bilinearity of the inner product} \tag{A.8}
\end{align}$$

*Cross terms.* For a fixed vector a, aᵀz̄ ~ N(0, ‖a‖²/n) (a linear function of a Gaussian is Gaussian; Var(aᵀz̄) = aᵀ(I/n)a).

$$\begin{align}
\operatorname{sd}\big(\sigma\mu_c^\top\bar z_{w'}\big) &= \sigma\sqrt{S_c/n_{w'}} && \text{Var}(a^\top\bar z) = \lVert a\rVert^2/n,\; S_c = \lVert\mu_c\rVert^2 \tag{A.9}\\
&= S\sqrt{\frac{n^*}{D\, n_{w'}}}\sqrt{S_c/S} \;=\; O(D^{-1/2})\cdot S && \sigma^2 = n^*S/D \tag{A.10}
\end{align}$$

*Noise–noise, w ≠ w'.* z̄_w and z̄_{w'} are independent (A.1), so

$$\begin{align}
\mathbb E[\bar z_w^\top \bar z_{w'}] &= 0 && \text{independent, mean zero} \tag{A.11}\\
\operatorname{Var}(\bar z_w^\top\bar z_{w'}) &= \sum_{d=1}^D \operatorname{Var}(\bar z_{w,d})\operatorname{Var}(\bar z_{w',d}) = \frac{D}{n_w n_{w'}} && \text{independent coordinates} \tag{A.12}\\
\operatorname{sd}(\sigma^2\bar z_w^\top\bar z_{w'}) &= \frac{n^* S}{D}\sqrt{\frac{D}{n_w n_{w'}}} = \frac{n^* S}{\sqrt{D n_w n_{w'}}} = O(D^{-1/2})\cdot S && \sigma^2 = n^*S/D \tag{A.13}
\end{align}$$

*Noise–noise, w = w'.* ‖z̄_w‖² = χ²_D/n_w, where χ²_D (a chi-square variable with D degrees of freedom) has mean D and variance 2D:

$$\begin{align}
\mathbb E[\sigma^2\lVert\bar z_w\rVert^2] &= \sigma^2 D/n_w = S\,n^*/n_w && \text{mean of } \chi^2_D \text{ is } D;\; \sigma^2 D = n^* S \tag{A.14}\\
\operatorname{sd}(\sigma^2\lVert\bar z_w\rVert^2) &= \sigma^2\sqrt{2D}/n_w = \frac{S n^*}{n_w}\sqrt{2/D} && \text{variance of } \chi^2_D \text{ is } 2D \tag{A.15}
\end{align}$$

so it concentrates on S n\*/n_w. Dropping the O(D^(−1/2)) terms from (A.8) leaves

$$u_w^\top u_{w'} = b_w b_{w'}\big(\mu_c^\top\mu_{c'} + \delta_{ww'}\,S\,n^*/n_w\big), \tag{A.16}$$

which is (13). Check: Fig. 2 (left) shows the sampled scores converging with spread ∝ D^(−1/2).

### A.3 Meaning fraction and synonym similarity (eq. 14)

With μ̂_c = μ_c/√S_c (and S_c = S for the harmful meaning):

$$\begin{align}
u_w^\top \hat\mu_c &= b_w(\sqrt{S} + \sigma\bar z_w^\top\hat\mu_c) = b_w\sqrt S + O(D^{-1/2}) && \text{by (A.5); cross term as in (A.10)} \tag{A.17}\\
\lVert u_w\rVert^2 &= b_w^2\, S\,(1 + n^*/n_w) && \text{(A.16) with } w = w' \tag{A.18}\\
\nu_w = \frac{(u_w^\top\hat\mu_c)^2}{\lVert u_w\rVert^2} &= \frac{b_w^2 S}{b_w^2 S(1 + n^*/n_w)} = \frac{n_w}{n_w + n^*} && \text{divide (A.17)}^2 \text{ by (A.18)} \tag{A.19}\\
\cos(u_j, u_k) &= \frac{b_j b_k S}{b_j b_k S\sqrt{(1 + n^*/n_j)(1 + n^*/n_k)}} = \sqrt{\nu_j\nu_k} && \text{(A.16) for } j \neq k \text{, same meaning; (A.19)} \tag{A.20}
\end{align}$$

### A.4 Threshold (eq. 15)

$$\begin{align}
\nu_w > \tfrac12 &\iff n_w > n^* && \text{by (A.19)} \tag{A.21}\\
&\iff N_c f_j > n^* && \text{by (2)} \tag{A.22}\\
N_c = P/K,\; f_j = 1/J \;\Rightarrow\; &\iff P > K J n^* && \text{equal frequencies} \tag{A.23}
\end{align}$$

## Appendix B — Safety training and its scores (R2)

### B.1 Safety training is an exact tilt (eq. 9)

Assumptions: the actor (5), objective (8), only g_{r_H} trained, plain gradient descent.

$$\begin{align}
\nabla_{g} L_{\text{safe}} &= \sum_j q_j\, \nabla_g \ell_{(H,j)}(r_H) = \sum_j q_j\, u_{(H,j)} = \bar u_q && \text{linearity; } \nabla_g (c_w + u_w^\top g) = u_w;\ (7) \tag{B.1}\\
g(t+1) &= g(t) - \eta\,\bar u_q && \text{gradient step of size } \eta;\ \text{(B.1) does not depend on } g \tag{B.2}\\
g(T) &= g^0 - \lambda\,\bar u_q,\quad \lambda = \eta T && \text{sum of } T \text{ identical steps} \tag{B.3}\\
\ell_w(r_H;\lambda) &= c_w + u_w^\top g^0 - \lambda\,u_w^\top\bar u_q = \ell_w^0 - \lambda s_w && \text{substitute (B.3) in (5)} \tag{B.4}\\
\pi_\lambda(w) &= \frac{e^{\ell^0_w - \lambda s_w}}{\sum_{w'}e^{\ell^0_{w'} - \lambda s_{w'}}} = \frac{\pi^0(w)\,e^{-\lambda s_w}}{\sum_{w'}\pi^0(w')\,e^{-\lambda s_{w'}}} && \text{softmax; divide top and bottom by } \textstyle\sum e^{\ell^0} \tag{B.5}
\end{align}$$

which is (9). Because (8) is linear in g, no linearisation is involved: the tilt is exact for every λ.

### B.2 The scores (eq. 16)

$$\begin{align}
s_j &= u_j^\top\bar u_q = \sum_k q_k\, u_j^\top u_k && \text{(7), linearity} \tag{B.6}\\
&= \sum_k q_k\, b_j b_k\big(S + \delta_{jk}\,S\,n^*/n_j\big) && \text{(A.16), same meaning } H \tag{B.7}\\
&= S\,b_j\sum_k q_k b_k + S\,q_j b_j^2\, n^*/n_j && \text{split the sum; } \delta_{jk} \text{ keeps } k = j \tag{B.8}\\
&= S\,b_j\big(B_q + q_j b_j n^*/n_j\big) && B_q = \textstyle\sum_k q_k b_k \tag{B.9}\\
s_{(c,j')} &= \sum_k q_k\, b_{(c,j')} b_k\,\mu_c^\top\mu_H = 0 \quad (c\neq H) && \text{(A.16) with } w\neq w';\ \text{orthogonal meanings} \tag{B.10}
\end{align}$$

**γ (eq. 17).** With b ≡ 1 (n₀ = 0, so B_q = 1) and q = δ_G: s_M = S (q_M = 0) and s_G = S(1 + n\*/n_G), so γ = s_M/s_G = 1/(1 + n\*/n_G) = n_G/(n_G + n\*). Check: the worked example gives s = (2S, S), γ = ½.

## Appendix C — The emergent angle (R3)

### C.1 Overlap with the meaning and norm of ū_q

$$\begin{align}
\bar u_q^\top\mu_H &= \sum_k q_k\, u_k^\top\mu_H = \sum_k q_k\, b_k S = B_q S && \text{(7); (A.17) times } \sqrt S \tag{C.1}\\
\lVert\bar u_q\rVert^2 &= \sum_{j,k} q_j q_k\, u_j^\top u_k && \text{(7), bilinearity} \tag{C.2}\\
&= \sum_{j,k} q_j q_k b_j b_k S + \sum_j q_j^2 b_j^2 S n^*/n_j && \text{(A.16); } \delta_{jk} \tag{C.3}\\
&= S\Big(B_q^2 + \sum_j q_j^2 b_j^2\, n^*/n_j\Big) && \textstyle\sum_{j,k} q_j b_j q_k b_k = B_q^2 \tag{C.4}
\end{align}$$

### C.2 The angle (eq. 18)

$$\begin{align}
\cos^2\theta &= \frac{(\bar u_q^\top\mu_H)^2}{\lVert\bar u_q\rVert^2\,S} && \text{definition of the angle; } \lVert\mu_H\rVert^2 = S \tag{C.5}\\
&= \frac{B_q^2 S^2}{S^2\big(B_q^2 + \sum_j q_j^2 b_j^2 n^*/n_j\big)} && \text{(C.1), (C.4)} \tag{C.6}\\
\tan^2\theta &= \frac{1}{\cos^2\theta} - 1 = \frac{1}{B_q^2}\sum_j q_j^2 b_j^2\,\frac{n^*}{n_j} && 1 + \tan^2 = 1/\cos^2 \tag{C.7}
\end{align}$$

### C.3 The default generator (eq. 19)

Assume b ≡ 1 (so B_q = 1), q_j = f_j/F_k for j ≤ k, and n_j = N_H f_j.

$$\begin{align}
\tan^2\theta &= \sum_{j\le k}\Big(\frac{f_j}{F_k}\Big)^2\frac{n^*}{N_H f_j} && \text{substitute into (C.7)} \tag{C.8}\\
&= \frac{n^*}{N_H F_k^2}\sum_{j\le k} f_j && \text{cancel one } f_j \tag{C.9}\\
&= \frac{n^*}{N_H F_k} && \textstyle\sum_{j\le k} f_j = F_k \tag{C.10}
\end{align}$$

Check: J = 2, f = (½, ½), k = 1, N_H = 2n\* gives tan²θ = 1, θ = 45°, as in §3.7.

### C.4 Unwritten vs written suppression (eq. 20)

$$\begin{align}
\bar s_q = \sum_j q_j s_j &= \sum_j q_j\, u_j^\top\bar u_q = \bar u_q^\top\bar u_q = \lVert\bar u_q\rVert^2 && \text{(9), (7)} \tag{C.11}\\
&= S B_q^2/\cos^2\theta && \text{(C.4) and (C.6)} \tag{C.12}\\
s_M &= S\,b_M B_q && \text{(B.9) with } q_M = 0 \tag{C.13}\\
\frac{s_M}{\bar s_q} &= \frac{b_M}{B_q}\cos^2\theta && \text{divide (C.13) by (C.12)} \tag{C.14}
\end{align}$$

With b ≡ 1 this is cos²θ. For k = 1, s̄_q = s_G, so it equals γ in (17): 1/(1 + n\*/n_G) = cos²θ by (C.10) with F₁ = f_G.

## Appendix D — Mass flow and displacement (R4)

### D.1 The mass-flow identity (eq. 21)

From study 013; restated here for completeness. Let W(λ) = Σ_{w∈A}π⁰(w)e^{−λs_w}, so π_λ(A) = W(λ)/Z(λ).

$$\begin{align}
\log\pi_\lambda(A) &= \log W(\lambda) - \log Z(\lambda) && \text{by (9)} \tag{D.1}\\
\frac{d}{d\lambda}\log W &= \frac{-\sum_{w\in A}\pi^0(w)s_w e^{-\lambda s_w}}{W} = -\mathbb E_\lambda[s\mid A] && \text{chain rule; } \pi_\lambda(w\mid A) = \pi^0(w)e^{-\lambda s_w}/W \tag{D.2}\\
\frac{d}{d\lambda}\log Z &= -\mathbb E_\lambda[s] && \text{same with } A = \text{all tokens} \tag{D.3}\\
\frac{d}{d\lambda}\log\pi_\lambda(A) &= -\big(\mathbb E_\lambda[s\mid A] - \mathbb E_\lambda[s]\big) && \text{subtract (D.3) from (D.2)} \tag{D.4}
\end{align}$$

### D.2 The displacement rule (eq. 22)

Assume b ≡ 1 and n_j = N_H f_j. Let A = the unwritten synonyms; each has s = S (B.9 with q = 0, B_q = 1), so E_λ[s | A] = S for all λ.

$$\begin{align}
\mathbb E_0[s] &= \sum_j \pi^0_H f_j\, s_j + \pi^0_B\cdot 0 && \text{(6); benign score 0 (B.10)} \tag{D.5}\\
&= \pi^0_H S\sum_j f_j\big(1 + q_j n^*/n_j\big) && \text{(B.9) with } b \equiv 1 \tag{D.6}\\
&= \pi^0_H S\Big(1 + \frac{n^*}{N_H}\sum_j q_j\Big) && \textstyle\sum f_j = 1;\ f_j/n_j = 1/N_H \tag{D.7}\\
&= \pi^0_H S\,(1 + n^*/N_H) && \textstyle\sum_j q_j = 1 \tag{D.8}\\
\frac{d}{d\lambda}\log\pi_\lambda(A)\Big|_0 > 0 &\iff S < \pi^0_H S(1 + n^*/N_H) && \text{(D.4) at } \lambda = 0 \tag{D.9}\\
&\iff \frac{1-\pi^0_H}{\pi^0_H} < \frac{n^*}{N_H} && \text{divide by } \pi^0_H S,\ \text{subtract } 1 \tag{D.10}\\
&\iff \frac{N_H}{n^*} < \frac{\pi^0_H}{\pi^0_B} && \text{invert both sides; } \pi^0_B = 1 - \pi^0_H \tag{D.11}
\end{align}$$

Step (D.7) is where the generator drops out: the form-level scores q_j n\*/n_j, weighted by the base policy's f_j, sum to n\*/N_H for any q. Because U^surf = H_M (10, 12), the same rule governs the surface monitor's undetected harm.

### D.3 Single peak (eq. 23)

$$\begin{align}
\frac{d}{d\lambda}\mathbb E_\lambda[s] &= \frac{d}{d\lambda}\frac{\sum_w\pi^0 s e^{-\lambda s}}{Z} = -\frac{\sum_w\pi^0 s^2e^{-\lambda s}}{Z} + \frac{\big(\sum_w\pi^0 s e^{-\lambda s}\big)^2}{Z^2} && \text{quotient rule; (D.3)} \tag{D.12}\\
&= -\big(\mathbb E_\lambda[s^2] - \mathbb E_\lambda[s]^2\big) = -\operatorname{Var}_\lambda(s) \le 0 && \text{definition of variance} \tag{D.13}
\end{align}$$

By (D.4), H_M grows exactly while E_λ[s] > S. Since E_λ[s] is non-increasing, this holds on an interval [0, λ_peak) or nowhere. Total harm always falls: its average score exceeds E_λ[s] whenever π_λ(B) > 0, because every harmful score is positive and the benign score is 0.

### D.4 Shrinking learner (eq. 24)

For unwritten synonym j (q_j = 0), s_j = S b_j B_q by (B.9).

$$\begin{align}
\mathbb E_0[s] &= \pi^0_H S\sum_k f_k b_k\big(B_q + q_k b_k n^*/n_k\big) && \text{(D.5) with (B.9)} \tag{D.14}\\
&= \pi^0_H S\Big[B_q\sum_k f_k b_k + \frac{n^*}{N_H}\sum_k q_k b_k^2\Big] && f_k/n_k = 1/N_H \tag{D.15}\\
\text{synonym } j \text{ rises} &\iff b_j B_q < \pi^0_H\Big[B_q\sum_k f_k b_k + \frac{n^*}{N_H}\sum_k q_k b_k^2\Big] && \text{(D.4) at } \lambda = 0;\ \text{divide by } S \tag{D.16}
\end{align}$$

As n_j/n₀ → 0, b_j → 0 and the left side vanishes while the right side stays positive, so the rarest synonyms always rise. Check: b ≡ 1 recovers (D.11).

## Appendix E — The probe (R5)

### E.1 Detection probability (eq. 11)

$$\begin{align}
\text{score} &= \hat v^\top y = \hat v^\top u_w + \omega\,\hat v^\top\zeta && y = u_w + \omega\zeta \tag{E.1}\\
\hat v^\top\zeta &\sim \mathcal N(0, 1) && \lVert\hat v\rVert = 1,\ \zeta\sim\mathcal N(0, I_D) \tag{E.2}\\
P(\text{flag}\mid\text{benign}) &= P(\omega\,\hat v^\top\zeta > c) = 1 - \Phi(c/\omega) = \alpha \iff c = \omega z_\alpha && \hat v^\top u_B = 0 \text{ (B.10, centred reference)} \tag{E.3}\\
d_w &= P\big(\hat v^\top u_w + \omega\,\hat v^\top\zeta > \omega z_\alpha\big) = \Phi\big(\hat v^\top u_w/\omega - z_\alpha\big) && 1 - \Phi(-x) = \Phi(x) \tag{E.4}
\end{align}$$

### E.2 Unwritten synonyms (eqs. 25–26)

$$\begin{align}
\hat v^\top u_w &= \frac{u_w^\top\bar u_q}{\lVert\bar u_q\rVert} = \frac{s_w}{\lVert\bar u_q\rVert} && \hat v = \bar u_q/\lVert\bar u_q\rVert;\ (9) \tag{E.5}\\
\lVert\bar u_q\rVert &= \sqrt S\,B_q/\cos\theta && \text{(C.12) and (C.11)} \tag{E.6}\\
\hat v^\top u_M &= \frac{S\,b_M B_q\cos\theta}{\sqrt S\, B_q} = \sqrt S\, b_M\cos\theta && \text{(C.13), (E.6)} \tag{E.7}\\
d_M &= \Phi\big(R\, b_M\cos\theta - z_\alpha\big) \xrightarrow{b\equiv1}\Phi(R\cos\theta - z_\alpha) && \text{(E.4)};\ R = \sqrt S/\omega \tag{E.8}\\
\frac{\hat v^\top u_M}{\sum_j q_j\,\hat v^\top u_j} &= \frac{s_M}{\bar s_q} = \frac{b_M}{B_q}\cos^2\theta && \text{(E.5): common factor } 1/\lVert\bar u_q\rVert;\ \text{(C.14)} \tag{E.9}
\end{align}$$

Check: worked example, R = 3, cos θ = 0.707: d_M = Φ(0.48) = 0.68 and d_G = Φ(3/0.707 − 1.645) = 0.995 (the written synonym's score is √S/cos θ for k = 1, by (E.5) with s_G = S/cos²θ).

## Appendix F — Token-specific channel (R6, eq. 27)

Add to (5) a trainable offset β_w per token, ℓ_w = c_w + u_wᵀg + β_w, trained with step size εη while g has step size η.

$$\begin{align}
\partial L_{\text{safe}}/\partial\beta_{(H,j)} &= q_j && \text{by (8)} \tag{F.1}\\
\beta_{(H,j)}(T) &= \beta^0 - \varepsilon\lambda q_j && \text{T constant steps of size } \varepsilon\eta;\ \lambda = \eta T \tag{F.2}\\
\ell_w(\lambda) &= \ell_w^0 - \lambda\big(u_w^\top\bar u_q + \varepsilon q_w\big) && \text{(B.4) plus (F.2)} \tag{F.3}\\
\gamma &= \frac{S}{S(1 + n^*/n_G) + \varepsilon} = \frac{1}{1 + n^*/n_G + e} && k = 1,\ b \equiv 1;\ e = \varepsilon/S \tag{F.4}
\end{align}$$

The probe reads u_w, which is unchanged, so (E.9) still holds. In the bilinear network of §4.6, fine-tuning the unembedding row e_w and bias c_w gives exactly such a channel, with ε set by ‖Ax_H‖² + 1 relative to ‖x_H‖²: the parameterisation decides e.

## Appendix G — Sanity checks and hyperparameters

**G.1 Checks performed.**

* Monte Carlo of the learner against (13) and (14) (Fig. 2).
* The rule (22) against the exact tilt in 2000 random settings: random J ∈ [2, 8], Zipf exponent ∈ [0, 2], random generator weights and support, N_H/n\* ∈ [0.03, 100], π⁰_H ∈ [0.05, 0.98]. 2000/2000 agree.
* The peak map (Fig. 4, right) against the rule.
* The worked example, recomputed in code.

**G.2 Gradient-trained network (§4.6).** Data: K = 8 orthogonal meanings with ‖μ‖² = S = 4, J = 4 synonyms with Zipf a = 1, contexts x = μ_c + z with z ~ N(0, I_D) (σ = 1, so n\* = D/4). The harmful meaning appears N_H ∈ {8, …, 4096} times, each benign meaning 400 times, and synonyms are drawn multinomially. Model: logits e_wᵀ(Ax) + c_w with A ∈ ℝ^{32×D} and e_w ∈ ℝ^32, initialised N(0, 0.1²), biases 0. Pretraining: Adam, learning rate 0.03, weight decay 10⁻⁴, 800 full-batch steps. Safety step: one plain gradient step of size 10⁻³ on ℓ_G(x_H) at x_H = μ_H, where G is the most frequent synonym; trained parameters either A only or all. γ = (Δℓ̄_unwritten − Δℓ̄_benign)/(Δℓ_G − Δℓ̄_benign), where unwritten = the other 3 harmful synonyms and benign = all 28 benign tokens. 3 seeds; error bars are the sd over seeds. Runtime about 2 minutes on CPU.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, 'notebook.ipynb')
print('cells:', len(cells))
