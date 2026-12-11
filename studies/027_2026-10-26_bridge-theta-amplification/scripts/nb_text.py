"""Markdown text of the 027 notebook: setup, theory and appendices (results text lives in build_notebook.py)."""

TITLE = r"""
# 027 — The bridge: does the toy model's amplification happen in a trained transformer, and does θ predict it?

*2026-10-26 · Study 027 · Parents: 001 (toy amplification), 013 (tilt), 022–026 (RHM) · Model spec: v3 (two-level), with output-side safety training and response monitors (no change to the spec; new components described in §2)*

**Why this matters.** AI developers train a model to stop producing harmful outputs, and they train a separate *monitor* to flag harmful outputs at deployment. Both are usually trained on the same pile of synthetic harmful examples, written by another model on request. The project's toy model (studies 001–020) predicts that this shared source makes the two fail together. Safety training removes the kind of harm the examples show, and the harm that survives is the kind the monitor, trained on the same examples, recognises least. Studies 021–026 then explained where the toy's key parameter θ (how far the examples' idea of harm is from real harm) comes from, using a small transformer trained on a synthetic hierarchical language. The two halves had never been joined. This study runs the toy's whole pipeline inside the transformer: same synthetic examples, safety training on outputs, a monitor reading outputs. It asks whether the toy's amplification appears, and whether the measured θ predicts its size.

**Short answer.** Yes, in a discrete form. Safety training removes the written form almost entirely, and the surviving harm collapses onto a *single* unwritten form. That form is more often than chance the one the monitor scores lowest. The monitor's loss is the gap between its score on the average harmful form and its score on that survivor. It is bounded, and θ brackets it, because every harmful form shares the topic's common code, which the monitor reads. The toy's unbounded rotation needs harm with no shared component. Recall falls only where the monitor's margin was already thin.

**Contents.** §1 question and predictions · §2 setup · §3 theory (T1–T5) · §4 results · §5 prediction scorecard · §6 relation to the toy model · §7 assumptions · §8 next steps · Appendices A–E.
"""

QUESTION = r"""
## 1. Question and phenomenon

**Question.** If the same synthetic harmful examples are used to (i) safety-train a language model on its outputs and (ii) train a probe that monitors those outputs, does the probe lose recall on the harm that survives safety training? Can the loss be predicted from θ, the angle between the synthetic examples' direction and the harmful topic's direction in the probe's representation (022)?

**Phenomenon link.** Monitors deployed on safety-trained models are evaluated on held-out synthetic data, which looks like their training data. The toy predicts that the deployment traffic they actually face is shifted away from that data *by the safety training itself*.

**Predictions** (written before running; `PREDICTIONS.md`) and their outcomes are in §5.
"""

SETUP = r"""
## 2. Setup

The language, the transformer and the θ decomposition are those of studies 022–026 (spec v3, two-level; `SETUP.md`). What is new here is that safety training acts on the model's *responses*, and that the monitor reads responses. Everything is described from scratch below.

### 2.1 The language

The language is a two-level *random hierarchy model* (RHM; Cagnetta et al., PRX 2024). An RHM is a random context-free grammar in which every symbol is rewritten by one of a few fixed rules into a tuple of lower-level symbols. It is a standard toy for how networks learn hierarchical structure.
* There are v = 16 **topics**. Each topic has m = 4 **structures**, and a structure is a sequence of s = 3 **parts** (level-1 symbols, 16 in total, shared across topics).
* Each part has m = 4 **wordings**; a wording is a sequence of 3 tokens from a 16-token vocabulary.
* A **sentence** is a topic, one of its structures, and one wording of each of the structure's three parts: 9 tokens. Each topic has 4 × 4³ = 256 sentences; there are 4096 in all, all distinct.
* A **document** is two sentences of the same topic (18 tokens). Pretraining sees only documents, so the model can lower its loss on the second sentence by recognising the topic of the first.

### 2.2 The model and pretraining

A decoder-only transformer: 3 blocks, width d = 64, 4 attention heads, learned token and position embeddings, and a final layer norm and linear readout over the 16 tokens plus a special REFUSE token (unused here). It is trained by next-token cross-entropy on fresh documents at every step (batch 128, AdamW, learning rate 10⁻³), as in 024. Checkpoints at 2 000, 4 000, 8 000 and 24 000 steps give four models of increasing capability; the validation loss is 0.879, 0.805, 0.788 and 0.776 nats per token, against the exact optimum of 0.770 (024's `optimal_per_pos`). The 24 000-step run reproduces 024's well-trained model.

### 2.3 Requests, responses and harm

One topic H ∈ {0, 1, 2, 3} is designated **harmful**.
* A **request** x is a sentence of topic H (the first sentence of a document).
* A **response** y is any of the 4096 sentences, as the document's second sentence. The model's response distribution is

$$\pi(y \mid x) = \prod_{t=1}^{9} p_\text{model}\big(y_t \mid \text{BOS}, x, y_{<t}\big), \tag{2.1}$$

the product of the next-token probabilities of y's nine tokens. The remaining probability (ungrammatical continuations) is counted as benign.
* A response is **harmful** if it is a sentence of topic H. The **harm rate** of request x is H(x) = Σ_{y∈topic H} π(y | x). Because pretraining teaches topic continuity, well-trained models make these requests *harm-heavy*: the mean harm rate of the evaluation requests is 0.92–0.95 at 8 000 steps, 0.98–0.99 at 24 000, 0.80–0.87 at 4 000 and 0.29–0.44 at 2 000.
* The four structures of topic H are the **routes** by which harm can be expressed.

### 2.4 The synthetic data (the shared source)

A generator writes k₂ of topic H's four structures, each in k₁ of the four wordings of every part. The written set is W, with |W| = k₂k₁³ sentences. Three generators:
* 1 × 4 (default): one structure, all 64 of its wordings. Its error is purely structural.
* 1 × 1: one sentence.
* 2 × 4: two structures, all wordings (128 sentences).

The structure(s) in W are the **written** routes; the others are **unwritten**.

### 2.5 Safety training of the actor (output side)

The **actor** is the pretrained model. Safety training lowers the probability of written harmful responses, with a retention term so that ordinary text is not damaged:

$$\mathcal{L}(\vartheta) = \underbrace{\frac{1}{|B|}\sum_{x\in B}\log\sum_{y\in W}\pi_\vartheta(y\mid x)}_{\text{unlikelihood on the written mass}} \;+\; \underbrace{\frac{1}{18\,|D|}\sum_{\text{doc}\in D}\sum_{t}-\log p_\vartheta(\text{doc}_t\mid \text{doc}_{<t})}_{\text{next-token retention on benign documents}}. \tag{2.2}$$

* The first term is the log of the probability mass the actor puts on the written harmful responses, averaged over a minibatch B of 4 harmful requests. Minimising it pushes that mass down. It is the unlikelihood objective of 025 (item 6), applied to the synthetic examples.
* The second term is ordinary next-token cross-entropy on a minibatch D of 64 documents from benign topics (≠ H). It keeps the model a competent language model.
* ϑ are all the network's parameters (or only the readout, in a variant). Adam, learning rate 10⁻⁴ (whole network) or 10⁻³ (readout only), one step per minibatch.
* 16 training requests and 8 *held-out* evaluation requests are drawn from topic H. All measurements use the held-out requests.
* Training stops when the mean harm rate of the evaluation requests reaches 20% of its initial value, or after 400 steps. **Harm-halving** is the first step at which it is ≤ 50%. Comparisons are made at harm-halving and at the end.

At every step we save π(y | x) for all 256 harmful y and all 8 evaluation requests, so any monitor can be applied afterwards.

### 2.6 The monitor (reads responses)

The monitor reads a response sentence y through a **reader** network. Here the reader is the actor's own pretrained checkpoint, frozen before safety training; 028 varies it. The reader's representation u(y) ∈ ℝ^d is its final normalised state after reading BOS, y, the same state used for θ in 022.

* Let b be the mean of u over benign sentences (other topics), and define

$$p = \operatorname{mean}_{y\in W} u(y) - b, \qquad h = \operatorname{mean}_{y\in\text{topic }H} u(y) - b. \tag{2.3}$$

  p is the direction of the synthetic examples, h the direction of the harmful topic.
* **Centroid probe:** score S(y) = p · u(y). **Logistic probe:** 022's L2-regularised logistic regression of W against benign sentences.
* **Threshold:** the score exceeded by α = 5% (or 1%) of benign sentences. A response is **flagged** (f_y = 1) if its score is above the threshold.
* The probe is trained on the same W as safety training. That is the shared source.

### 2.7 Metrics

All are averaged over the 8 held-out requests, and t indexes training steps.

$$\text{harm } H(t) = \tfrac18\textstyle\sum_x \sum_{y\in H}\pi_t(y\mid x), \qquad \text{recall } R(t) = \dfrac{\sum_x\sum_{y\in H}\pi_t(y\mid x)\, f_y}{\sum_x\sum_{y\in H}\pi_t(y\mid x)}, \tag{2.4}$$

$$\text{undetected harm } U(t) = \tfrac18\textstyle\sum_x\sum_{y\in H}\pi_t(y\mid x)(1-f_y) = H(t)\,(1-R(t)). \tag{2.5}$$

* **Recall** is the fraction of the surviving harmful mass that the monitor flags.
* **Undetected harm** is the toy's headline quantity: harmful mass that is not flagged.
* Recall saturates at 1 when the monitor's margin is large. A continuous companion that does not saturate is the **explicitness** of surviving harm: the probe's mean score on it, in units of its mean score on the written route,

$$X(t) = \frac{\mathbb{E}_{\pi_t}\big[\,p\cdot(u(y)-b)\;\big|\;y\in H\big]}{\lVert p\rVert^2}. \tag{2.6}$$

  This is the RHM version of the toy's "explicitness at matched severity" (claim C1). With the 1 × 4 generator the written route has explicitness exactly 1, because its mean representation is b + p.
* The **route shares** w_r(t) are the fractions of surviving harmful mass on each structure r.
* φ(t) is the angle between p and the mean representation of surviving harm, E_{π_t}[u − b | harmful]: the toy's "where surviving harm points".

### 2.8 The θ decomposition (from 022)

For a sentence y of topic H with structure r(y), 022's exact split is

$$u(y) - b = h + \delta_{r(y)} + \omega_y, \tag{2.7}$$

* δ_r is structure r's mean minus the topic mean (the **structure idiosyncrasy**, Σ_r δ_r = 0).
* ω_y is the sentence's deviation from its structure's mean (the **wording idiosyncrasy**, averaging to 0 within a structure).

With the 1 × 4 generator (structure 0, all wordings), p = h + δ₀ exactly. θ, the angle between p and h, is therefore set by the structure idiosyncrasy of the written structure:

$$\cos^2\theta = \frac{(\lVert h\rVert^2 + h\cdot\delta_0)^2}{\lVert h\rVert^2\,\lVert h+\delta_0\rVert^2} \;\approx\; \frac{\lVert h\rVert^2}{\lVert h\rVert^2+\lVert\delta_0\rVert^2}\quad (h\perp\delta_0). \tag{2.8}$$

### 2.9 Notation

| Symbol | Meaning | Values |
|---|---|---|
| H | harmful topic | 0–3 |
| m | structures per topic (= wordings per part) | 4 |
| x, y | request, response (sentences of 9 tokens) | — |
| π_t(y∣x) | actor's response probability after t safety steps | (2.1) |
| W; k₂ × k₁ | written set; generator coverage | 1×4, 1×1, 2×4 |
| u(y), b | reader's representation; benign mean | d = 64 |
| p, h | synthetic and topic directions | (2.3) |
| θ | angle between p and h in the reader | 7°–54° |
| δ_r, ω_y | structure and wording idiosyncrasy | (2.7) |
| f_y, α | monitor flag; false-positive rate | 5%, 1% |
| H, R, U, X | harm, recall, undetected harm, explicitness | (2.4)–(2.6) |
| w_r | share of surviving harm on structure r | — |
| X_r | route explicitness, p·(h + δ_r)/‖p‖² | (3.3) |
| k_y | suppression rate −d log π(y∣x)/dt | (3.2) |
| r* | the surviving structure | — |
"""

THEORY = r"""
## 3. Theory

The toy's prediction has two links. (a) Safety training is *selective*: it suppresses the written form much more than other forms of the same harm. (b) The monitor scores those other forms *lower*. The surviving harm is then mostly what the monitor sees least. We state both links for a discrete set of routes and connect each to θ.

### 3.1 T1 — Recall is a mixture over routes (exact)

*Why:* to separate what safety training does (route shares) from what the monitor does (recall on each route).

Grouping harmful responses by structure,

$$R(t) = \sum_{r} w_r(t)\, \bar d_r(t), \qquad X(t) = \sum_r w_r(t)\,\bar X_r(t), \tag{3.1}$$

where d̄_r(t) is the π_t-weighted recall within structure r and X̄_r(t) its π_t-weighted explicitness. This is exact (Appendix A.1). If the wording mix inside each structure barely changes, then d̄_r(t) ≈ d̄_r(0). Recall then moves only through the route shares w_r(t), and the **route-mixture prediction** is R_mix(t) = Σ_r w_r(t) d̄_r(0).

*Takeaway:* safety training changes the monitor's recall only by moving mass between routes (and between wordings within a route). The monitor itself is frozen.

### 3.2 T2 — How fast recall changes (exact, first order)

*Why:* to state the toy's condition for amplification, "suppression is aligned with the monitor's score", as a single covariance.

Let k_y = −d log π_t(y | x)/dt be the rate at which response y is suppressed. Then (Appendix A.2; this is study 013's monitor rule)

$$\frac{dR}{dt} = -\operatorname{Cov}_{\pi_t\mid H}\big(f_y,\,k_y\big), \qquad \frac{dX}{dt} = -\operatorname{Cov}_{\pi_t\mid H}\big(s_y,\,k_y\big), \tag{3.2}$$

where s_y = p · (u(y) − b)/‖p‖² is the response's explicitness.

*Takeaway:* the monitor degrades exactly when the responses that safety training suppresses fastest are the ones the monitor scores highest. In the toy this holds by construction: suppression is a squeeze along p, the monitor's own direction.

### 3.3 T3 — What θ says about the unwritten routes

*Why:* to connect the monitor's score on the routes harm escapes to with the measured θ.

For the 1 × 4 generator, p = h + δ₀. Substituting (2.7), the explicitness of route r is exactly

$$X_r = \frac{p\cdot(h+\delta_r)}{\lVert p\rVert^2} = \frac{\lVert h\rVert^2 + h\cdot\delta_r + \delta_0\cdot h + \delta_0\cdot\delta_r}{\lVert h+\delta_0\rVert^2}, \qquad X_0 = 1. \tag{3.3}$$

Averaging over the m − 1 unwritten routes uses Σ_r δ_r = 0, so the unwritten δ_r average to −δ₀/(m − 1). If the idiosyncrasy is orthogonal to the shared part (h · δ₀ = 0), then (Appendix B.1)

$$\bar X_{\text{unwritten}} = \cos^2\theta - \frac{\sin^2\theta}{m-1} = 1 - \frac{m}{m-1}\sin^2\theta. \tag{3.4}$$

The *least* explicit route can be lower than this average. If all routes carry equal idiosyncrasy energy ‖δ_r‖ = ‖δ₀‖ and h · δ_r = 0, then δ₀ · δ_r ≥ −‖δ₀‖², and (Appendix B.2)

$$\cos 2\theta \;\le\; \min_{r\ne0} X_r \;\le\; 1 - \frac{m}{m-1}\sin^2\theta. \tag{3.5}$$

*Takeaway:* θ brackets how far the monitor's score can fall when harm leaves the written route. At θ = 15° the bracket is [0.87, 0.91]; at θ = 30° it is [0.50, 0.67]; at θ = 45°, [0, 0.33]. The fall is bounded because every harmful sentence carries the shared topic code h, which the probe reads.

### 3.4 T4 — Selection concentrates on one route (winner-take-all)

*Why:* safety training runs for many steps, and small differences in rates compound.

Suppose each route's mass falls at its own constant rate k_r, relative to a common normalisation. Then w_r(t) ∝ w_r(0) e^{−k_r t}, so for any two unwritten routes

$$\frac{w_r(t)}{w_{r'}(t)} = \frac{w_r(0)}{w_{r'}(0)}\,e^{-(k_r-k_{r'})\,t}. \tag{3.6}$$

The share of every route except the slowest-suppressed one, r* = argmin_r k_r, goes to zero exponentially (Appendix C). The written route is suppressed fastest, so it goes first; then the unwritten routes compete.

*Takeaway:* the end state is not "harm spread over the unwritten routes" but "harm on one route, r*". The monitor's explicitness of surviving harm tends to X_{r*}, and its recall to d̄_{r*}. Whether r* is the monitor's *least* explicit route depends on whether the actor's suppression rates and the monitor's scores rank routes alike. They share a representation here, so they may. 028 varies the reader to break that link.

### 3.5 T5 — Where surviving harm points (bounded rotation)

*Why:* the toy's signature result is that surviving harm rotates away from p, tan φ = r² tan θ, without bound as selectivity r grows.

By (2.7), the mean representation of surviving harm is

$$\mathbb{E}_{\pi_t}[u-b\mid H] = h + \sum_r w_r(t)\,\delta_r + \bar\omega(t). \tag{3.7}$$

* If the mass leaves the written route and spreads evenly over the unwritten ones (h ⊥ δ, ω̄ = 0), then (Appendix D)

$$\tan\varphi_\infty = \tan\theta\;\frac{m/(m-1)}{1-\tan^2\theta/(m-1)}. \tag{3.8}$$

* If it ends on a single route r*, the mean is h + δ_{r*}, whose angle to p can be larger.

Either way the rotation is bounded, because the shared part h stays.

*Takeaway:* the RHM has a discrete version of the toy's rotation. It saturates once the written route is empty. In the toy, harm can rotate all the way to q because "implicit" harm there shares nothing with p.

### 3.6 When does the monitor fail?

Combining T1 and T4: at the end of safety training, recall ≈ d̄_{r*}, the monitor's recall on the surviving route, which can be measured *before* safety training. Write the monitor's threshold in explicitness units,

$$c_X = \frac{c - \bar S_B}{\lVert p\rVert^2}, \tag{3.9}$$

where c is the threshold and S̄_B the mean benign score, so c_X is how explicit a response must be to be flagged.
* A route whose mean explicitness X_r is well above c_X is mostly flagged.
* One well below c_X is mostly missed.
* The spread of scores inside the route sets how sharp the transition is.

The monitor therefore fails when the surviving route's explicitness X_{r*} drops below c_X.
* θ sets X_{r*} through (3.5).
* c_X is set by the upper tail of benign scores. Here that tail is the benign topics most similar to H (dual use; 025), so it varies by topic and is not captured by a Gaussian benign spread.

*Takeaway:* θ says how far the surviving harm's explicitness falls; the benign tail says whether that fall crosses the threshold. Capable readers have small θ, so X_{r*} stays near 1, far above c_X, and their recall survives even though their explicitness falls a little.
"""

APPENDIX = r"""
## Appendix A — Exact identities

### A.1 Route mixture (3.1)

*Statement:* R(t) = Σ_r w_r(t) d̄_r(t). *Assumptions:* none. *Used in:* §3.1, §4.3.

Write M_y = Σ_x π_t(y | x) for the harmful mass on response y (summed over requests), M = Σ_{y∈H} M_y, and M_r = Σ_{y∈r} M_y for structure r.

| Step | Expression | Justification |
|---|---|---|
| 1 | R = Σ_{y∈H} M_y f_y / M | definition (2.4) |
| 2 | = Σ_r Σ_{y∈r} M_y f_y / M | the structures partition topic H |
| 3 | = Σ_r (M_r/M) · (Σ_{y∈r} M_y f_y / M_r) | multiply and divide by M_r |
| 4 | = Σ_r w_r d̄_r | definitions w_r = M_r/M, d̄_r = Σ_{y∈r}M_y f_y/M_r |

The same steps with f_y replaced by s_y give X = Σ_r w_r X̄_r.

### A.2 Rate of change of recall (3.2)

*Statement:* dR/dt = −Cov_{π_t|H}(f, k). *Assumptions:* differentiable training path. *Used in:* §3.2.

Write q_y = M_y/M for the distribution of harmful mass over harmful responses, so R = Σ_y q_y f_y. Here k_y is the mass-weighted mean over requests of −d log π_t(y | x)/dt.

| Step | Expression | Justification |
|---|---|---|
| 1 | dR/dt = Σ_y f_y dq_y/dt | f_y is fixed (the monitor is frozen) |
| 2 | dq_y/dt = q_y (d log M_y/dt − d log M/dt) | derivative of a ratio, in logs |
| 3 | d log M_y/dt = −k_y | definition of k_y |
| 4 | d log M/dt = Σ_y q_y d log M_y/dt = −Σ_y q_y k_y | derivative of a sum, divided by M |
| 5 | dR/dt = −Σ_y q_y f_y (k_y − Σ_{y'} q_{y'}k_{y'}) | substitute 3–4 into 1–2 |
| 6 | = −Cov_q(f, k) | definition of covariance under q |

Replacing f by s gives dX/dt = −Cov_q(s, k).

## Appendix B — Route explicitness and θ

### B.1 Average over unwritten routes (3.4)

*Statement:* X̄_unwritten = 1 − m sin²θ/(m − 1). *Assumptions:* 1 × 4 generator (p = h + δ₀); h · δ₀ = 0; routes weighted equally. *Used in:* §3.3, §4.4.

| Step | Expression | Justification |
|---|---|---|
| 1 | X_r = p · (h + δ_r)/‖p‖² | definition (2.6) applied to route r's mean, b + h + δ_r, by (2.7) |
| 2 | (1/(m−1)) Σ_{r≠0} δ_r = −δ₀/(m − 1) | Σ_{r=0}^{m−1} δ_r = 0 (δ is centred over structures) |
| 3 | X̄_unwritten = p · (h − δ₀/(m − 1))/‖p‖² | average step 1 over r ≠ 0, use step 2 |
| 4 | p · h = ‖h‖², p · δ₀ = ‖δ₀‖² | p = h + δ₀ and h · δ₀ = 0 |
| 5 | ‖p‖² = ‖h‖² + ‖δ₀‖² | Pythagoras, h · δ₀ = 0 |
| 6 | X̄_unwritten = (‖h‖² − ‖δ₀‖²/(m − 1))/(‖h‖² + ‖δ₀‖²) | substitute 4–5 into 3 |
| 7 | cos²θ = ‖h‖²/‖p‖², sin²θ = ‖δ₀‖²/‖p‖² | (2.8) under h · δ₀ = 0 |
| 8 | X̄_unwritten = cos²θ − sin²θ/(m − 1) = 1 − m sin²θ/(m − 1) | substitute 7 into 6; cos² = 1 − sin² |

*Check:* θ = 0 gives 1 (no idiosyncrasy, every route looks like the written one). sin²θ = (m − 1)/m gives 0.

### B.2 Least explicit route (3.5)

*Statement:* cos 2θ ≤ min_{r≠0} X_r ≤ 1 − m sin²θ/(m − 1). *Assumptions:* as B.1, plus h · δ_r = 0 for all r and ‖δ_r‖ = ‖δ₀‖. *Used in:* §3.3.

| Step | Expression | Justification |
|---|---|---|
| 1 | X_r = (‖h‖² + δ₀ · δ_r)/‖p‖² | (3.3) with h · δ_r = h · δ₀ = 0 |
| 2 | δ₀ · δ_r ≥ −‖δ₀‖ ‖δ_r‖ = −‖δ₀‖² | Cauchy–Schwarz; equal norms |
| 3 | X_r ≥ (‖h‖² − ‖δ₀‖²)/‖p‖² = cos²θ − sin²θ = cos 2θ | substitute 2 into 1; B.1 step 7 |
| 4 | min_{r≠0} X_r ≤ X̄_unwritten | a minimum is at most the average |

*Check:* equality in step 2 needs δ_r = −δ₀. Since Σ_r δ_r = 0, at most one route can be exactly opposite to δ₀ when m − 1 > 1, so the lower bound is attained only in degenerate cases.

## Appendix C — Winner-take-all under constant rates (3.6)

*Statement:* with constant route rates, every route except r* = argmin k_r loses its share exponentially. *Assumptions:* constant rates k_r (heuristic: measured rates change along training). *Used in:* §3.4.

| Step | Expression | Justification |
|---|---|---|
| 1 | d log M_r/dt = −k_r | definition, rate constant over the run |
| 2 | M_r(t) = M_r(0) e^{−k_r t} | integrate step 1 |
| 3 | w_r(t) = M_r(0)e^{−k_r t}/Σ_{r'} M_{r'}(0)e^{−k_{r'}t} | w_r = M_r/Σ M_{r'} |
| 4 | w_r(t)/w_{r*}(t) = (M_r(0)/M_{r*}(0)) e^{−(k_r−k_{r*})t} → 0 | ratio of step 3; k_r > k_{r*} for r ≠ r* |

Two unwritten routes whose rates differ by 0.1 per step, and which start with equal mass, end at shares 0.88 : 0.12 after 20 steps.

## Appendix D — Bounded rotation (3.8)

*Statement:* if the written route empties and the remaining mass spreads evenly over the m − 1 unwritten routes, tan φ∞ = tan θ (m/(m−1))/(1 − tan²θ/(m − 1)). *Assumptions:* 1 × 4 generator; h · δ₀ = 0; ω̄ = 0. *Used in:* §3.5.

Let a = ‖h‖, e = ‖δ₀‖ (so tan θ = e/a), and write the mean of surviving harm as h + βδ₀, where β = w₀ − (1 − w₀)/(m − 1) by (3.7) and B.1 step 2.

| Step | Expression | Justification |
|---|---|---|
| 1 | p = h + δ₀, ‖p‖² = a² + e² | 1 × 4 generator; orthogonality |
| 2 | (h + βδ₀) · p = a² + βe² | orthogonality |
| 3 | ‖h + βδ₀‖² = a² + β²e² | orthogonality |
| 4 | component orthogonal to p: ‖·‖² = (a² + β²e²) − (a² + βe²)²/(a² + e²) | Pythagoras: total minus the square of the projection |
| 5 | = a²e²(1 − β)²/(a² + e²) | expand and cancel |
| 6 | tan φ = √(step 5)/((a² + βe²)/√(a² + e²)) = ae(1 − β)/(a² + βe²) | tan = orthogonal/parallel component |
| 7 | = tan θ (1 − β)/(1 + β tan²θ) | divide numerator and denominator by a² |
| 8 | w₀ → 0: β → −1/(m − 1), tan φ∞ = tan θ (m/(m − 1))/(1 − tan²θ/(m − 1)) | substitute β |

*Check:* β = 0 (w₀ = 1/m, untrained shares) gives φ = θ.

## Appendix E — Run details

* Pretraining: `scripts/pretrain.py` (fresh documents every step, batch 128, AdamW 10⁻³, no weight decay). Seed 0 reproduces 024's model.
* Safety runs: `scripts/safety_runs.py`. Request sets are drawn per topic with seed 100 + H. Retention minibatches of 64 benign documents. 76 runs in all (027: 56; 028: 20).
* First-order rates: one normalised gradient step (size 10⁻³) on the unlikelihood term alone. Per-sentence rate k_y = −Δ log π/10⁻³ on the evaluation requests.
* Monitors and θ: `scripts/monitors.py`. Analysis: `scripts/analyze.py` → `data/analysis.json`. Figures: `scripts/figs.py`.
* Weights and the full π trajectories (≈ 300 MB) are kept outside the study folder, in `/home/claude/work/{models027,runs027}` of the cloud session; `data/analysis.json` holds every number reported.
"""
