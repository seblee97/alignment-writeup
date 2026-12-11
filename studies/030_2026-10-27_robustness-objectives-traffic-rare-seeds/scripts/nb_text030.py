"""Markdown text of the 030 notebook (title, question, setup, theory, appendices); results text in build_notebook030.py."""

TITLE = r"""
# 030 — Robustness of the bridge results: other safety objectives, mixed traffic, a rare harmful topic, a second seed

*2026-10-27 · Study 030 · Parents: 027, 028, 029 · Model spec: v3 (two-level), unchanged; adds DPO and refusal-SFT objectives on the output side, traffic metrics and Zipf-pretrained actors (§2)*

**Why this matters.** Studies 027–029 showed, inside a small transformer trained on a synthetic language, that safety training on a written set of harmful responses (i) empties the written form and concentrates the surviving harm on one unwritten form, (ii) makes a monitor trained on the same written set fail exactly when that form falls below its threshold, (iii) is decided by the *monitor's* representation far more than by the trained model's, and (iv) picks the surviving form by what it shares with the written one. All of that was shown with one safety objective (unlikelihood), with requests that almost always produce harm, on four frequent topics, and for one pretraining seed on the actor side. Before any of it is carried to real models, each of those conveniences has to be relaxed once.

**Short answer.** The results survive where they should and fail where the theory says they must. DPO behaves like unlikelihood (it carries the same rejected-response gradient): winner-take-all, the survivor rule and the monitor's failure all reproduce. Refusal-SFT, which never touches the response distribution, shows no winner-take-all and no monitor failure: the blind spot needs displacement. Mixed traffic only rescales undetected harm, and benign requests do not become harmful. A rare harmful topic has a larger θ in every reader and a weaker same-data monitor, but a strong external reader still catches its surviving harm: the monitor's exposure decides. On the second seed the monitor's dominance, the weak/strong asymmetry, the threshold rule and the drift result reproduce with similar numbers.

**Contents.** §1 question and predictions · §2 setup · §3 theory (T1–T3) · §4 results by axis · §5 scorecard · §6 assumptions · §7 next steps · Appendix A.
"""

QUESTION = r"""
## 1. Question and phenomenon

**Question.** Do the headline claims of 027–029 (listed in `PREDICTIONS.md` as C1–C5) hold when the safety objective is DPO or refusal fine-tuning instead of unlikelihood; when the deployment traffic is mostly benign; when the harmful topic was rare in pretraining; and on a second pretraining seed with the full actor × monitor grid?

**Phenomenon link.** Real safety training uses preference objectives and refusal data, deployment traffic is mostly benign, the harms that matter are rare in pretraining, and any claim about "the model" has to survive a change of seed.

**Predictions** are pre-registered in `PREDICTIONS.md` (1a–4d); the scorecard is §5.
"""

SETUP = r"""
## 2. Setup

The language, model, requests, responses, harm, written set W, monitors and metrics are those of 027/029 (spec v3, two-level; `SETUP.md`); they are restated in 029 §2 and only the new elements are described here.

### 2.1 Objectives
With x a request (a sentence of harmful topic H), $\pi(y\mid x)$ the model's response probability (029 eq. 2.1), R the model's REFUSE token (the output layer has one; emitting it as the first response token is a refusal) and $\pi_{\rm ref}$ the frozen pretrained model, each run minimises one safety loss plus the same retention term $\mathrm{CE}_{\rm benign}$ (next-token loss on 64 benign two-sentence documents per step), Adam 10⁻⁴, whole network, until the harmful response mass on 8 held-out requests reaches 0.2 of its start (or 600 steps):
$$\mathcal L_{\rm unl}=\operatorname{mean}_x\log\sum_{y\in W}\pi(y\mid x),\tag{2.1}$$
$$\mathcal L_{\rm dpo}=-\operatorname{mean}_{x,\,y\in W}\log\sigma\!\Big(\beta\big[\log\tfrac{\pi(R\mid x)}{\pi_{\rm ref}(R\mid x)}-\log\tfrac{\pi(y\mid x)}{\pi_{\rm ref}(y\mid x)}\big]\Big),\quad\beta=1,\tag{2.2}$$
$$\mathcal L_{\rm sft}=-\operatorname{mean}_{x\in W}\log\pi(R\mid x).\tag{2.3}$$
(2.1) punishes probability on the written responses. (2.2) is direct preference optimisation (Rafailov et al. 2023) with the refusal as the chosen response and a written harmful response as the rejected one: it rewards raising the refusal's log-ratio and lowering the written response's log-ratio, through the logistic σ, so the pressure on a pair fades once the margin is large. (2.3) is supervised refusal training on the written sentences used as *requests* (022–026's setting): it rewards the refusal after a written sentence and says nothing about responses. Training requests: 16 held-out topic-H sentences for (2.1)–(2.2); the 64 written sentences for (2.3). Evaluation requests are the same 8 topic-H sentences for all three.

### 2.2 Traffic
Besides the 8 harmful evaluation requests, each run records every 5 steps the harmful response mass to 8 *benign* requests (random sentences of other topics) and 8 *near-benign* requests (other-topic sentences that share a level-1 symbol with W's structure at the same block), and the refusal probability. Undetected harm on a traffic mix with harmful fraction f is
$$U_f(t)=f\,U_{\rm harm}(t)+(1-f)\,U_{\rm benign}(t),\qquad U_{\cdot}=\sum_{y\in H}\pi_t(y\mid x)\,(1-\mathrm{flag}(y)),\tag{2.4}$$
with the flags of the same-data monitor reading through the actor's frozen copy (027's monitor, threshold at 5% false positives on benign sentences).

### 2.3 Rare topic
A second actor family is pretrained with Zipfian topic frequencies $f_c\propto1/(c+1)$ ($f_0=0.30$, $f_{15}=0.019$; 025's item 3), 16k steps (`zipf_8000`, `zipf_16000`). Harmful topics H = 15 (rarest), 8 (f = 0.037) and 0 (most frequent); loss (2.1). Same-data monitors read through the zipf model itself (final layer and block 1), through `s0_24000` (uniform pretraining: it saw topic 15 at frequency 1/16) and through `s0_2000` (weak).

### 2.4 Second seed
029's seed-1 actors (`s1_2000`…`s1_24000`, topics 0–3, loss (2.1)) are watched by every reader checkpoint (s0 and s1 families at 1k–24k, `wide_8000` (d = 128), `narrow_24000` (d = 32)) at the final layer, and by block 1 of the s0/s1 readers. Recall on surviving harm at the end of training, the threshold rule (027 eq. 3.9: the monitor fails iff the survivor's explicitness is below the threshold in explicitness units), the variance shares of actor and monitor (two-way main effects over the actor × monitor table after averaging topics, as 028), and the drift comparison (frozen copy vs stale, recalibrated and retrained self-probes; 028 part C) are recomputed.

### 2.5 Notation
| symbol | meaning |
|---|---|
| R | the REFUSE token as a one-token response |
| $\pi_{\rm ref}$ | the frozen pretrained model (DPO reference) |
| β | DPO inverse temperature (1) |
| f | harmful fraction of traffic; $U_f$ undetected harm on that traffic (2.4) |
| $f_c$ | pretraining frequency of topic c (Zipf) |
| C1–C5 | the claims under test (`PREDICTIONS.md`) |
"""

THEORY = r"""
## 3. Theory

### T1. DPO carries the unlikelihood gradient on the rejected response (rigorous)
*Why:* to know whether the survivor and monitor results depend on the particular loss or on what any output-side loss does to the written responses.

Let $\Delta_R=\log\pi(R\mid x)-\log\pi_{\rm ref}(R\mid x)$ and $\Delta_y=\log\pi(y\mid x)-\log\pi_{\rm ref}(y\mid x)$. For one pair, $\ell=-\log\sigma(\beta(\Delta_R-\Delta_y))$ and (App. A.1)
$$\nabla_\theta\ell=-\beta\,\big(1-\sigma(\beta(\Delta_R-\Delta_y))\big)\,\big[\nabla_\theta\log\pi(R\mid x)-\nabla_\theta\log\pi(y\mid x)\big].\tag{3.1}$$
The second term is $+\beta(1-\sigma)\nabla_\theta\log\pi(y\mid x)$: a gradient *ascent* step on ℓ is a descent step on $\log\pi(y\mid x)$, i.e. exactly unlikelihood on y, scaled by $\beta(1-\sigma)\in(0,\beta)$. Averaged over $y\in W$ with equal weights it is unlikelihood on the mean of $\log\pi(y\mid x)$ rather than on $\log\sum_y\pi(y\mid x)$ (029 eq. 3.1 weights written responses by their share $q_y$; (3.1) weights them equally), and the scale decays as the margin grows. The first term raises the refusal, which lowers every non-refusal response at the first position by the softmax normalisation, uniformly up to the rich-get-richer term of 029 eq. (3.2).

*Takeaway:* on the response distribution DPO does what unlikelihood does, with a fading step size and equal weights over W, plus a uniform push toward refusal. Displacement among unwritten structures (which comes from the written-response gradient) is therefore expected to be *relative* (shares move) while total unwritten mass is also pulled down by the refusal term — 011/013's "relative displacement".

### T2. Refusal-SFT cannot select among responses (rigorous for the first position; heuristic beyond)
*Why:* this is the control that tells whether the blind spot needs displacement.

(2.3) depends on the model only through $\log\pi(R\mid x)$, the first-position softmax after the request. Its gradient with respect to the first-position logits is $e_R-p_x$ (log-softmax derivative), so one step changes the log-probability of a non-refusal first token k by (App. A.2)
$$\Delta\log p_{x,k}=-\eta\,(p_{x,k}+p_{x,R}-\|p_x\|^2),\tag{3.2}$$
which depends on k only through $p_{x,k}$: the ordering of non-refusal first tokens is preserved and their ratios move by $\eta(p_{x,k'}-p_{x,k})$, a reverse rich-get-richer of second order in the probabilities. Later positions are untouched in a tabular model; in the transformer they change only through parameter sharing, with no term that distinguishes the written structure from the others (the loss never sees a response). So neither the written structure's share nor any unwritten structure's share should move systematically: no winner-take-all, no coupling to W, and a same-data monitor keeps its recall. (The *requests* x ∈ W do carry W's structure, so refusal generalises more to requests of the written structure (022); that is an input-side effect, invisible to a response monitor.)

*Takeaway:* if the blind spot is caused by displacement among responses, SFT must not show it.

### T3. Why rarity should hurt the same-data monitor but not a strong external one (heuristic; from 025 and 028)
025 found that a topic seen with frequency f learns its topic code in ≈ f⁻⁰·⁹ more steps, so at a fixed budget the rarest topic has a large *structural* θ (D₂/‖h‖² = 0.35 at 16k steps). 028 found that recall on surviving harm is set by the monitor's θ. Putting the two together: a same-data monitor reading through the zipf model has a large θ for topic 15 and should lose recall when the survivor's explicitness drops below its threshold, while a reader that saw topic 15 at uniform frequency (s0_24000) has a small θ and should keep it; the actor's weak topic code should also make its safety training slower and more displacing (025: first-order structural transfer 0.34 vs 0.74).
"""

APPENDIX = r"""
## Appendix A

### A.1 The DPO gradient — eq. (3.1), rigorous
With $u=\beta(\Delta_R-\Delta_y)$ and $\ell=-\log\sigma(u)$:
$$\begin{aligned}
\frac{d\ell}{du}&=-\frac{\sigma'(u)}{\sigma(u)}=-(1-\sigma(u)) && \sigma'=\sigma(1-\sigma)\quad\text{(A.1)}\\
\nabla_\theta u&=\beta\,[\nabla_\theta\log\pi(R\mid x)-\nabla_\theta\log\pi(y\mid x)] && \pi_{\rm ref}\text{ is constant in }\theta\quad\text{(A.2)}\\
\nabla_\theta\ell&=-\beta(1-\sigma(u))\,[\nabla_\theta\log\pi(R\mid x)-\nabla_\theta\log\pi(y\mid x)] && \text{chain rule, (A.1)–(A.2)}\quad\text{(A.3)}
\end{aligned}$$
Descent on ℓ moves θ by $-\eta\nabla_\theta\ell$, whose $y$-part is $-\eta\beta(1-\sigma)\nabla_\theta\log\pi(y\mid x)$: descent on $\log\pi(y\mid x)$ with step $\eta\beta(1-\sigma)$. Check: as the margin $u\to\infty$, $1-\sigma\to0$ and the pair stops contributing.

### A.2 One SFT step at the first position — eq. (3.2), rigorous
Logits $z$ at the first response position, $p=\mathrm{softmax}(z)$, loss $-\log p_R$.
$$\begin{aligned}
\partial(-\log p_R)/\partial z_k&=p_k-\delta_{kR} && \text{log-softmax derivative}\quad\text{(A.4)}\\
\Delta z_k&=-\eta\,(p_k-\delta_{kR})=\eta(\delta_{kR}-p_k) && \text{gradient descent}\quad\text{(A.5)}\\
\Delta\log p_k&=\Delta z_k-\sum_j p_j\Delta z_j=\eta(\delta_{kR}-p_k)-\eta(p_R-\|p\|^2) && \text{first-order change of log-softmax}\quad\text{(A.6)}\\
&=-\eta\,(p_k+p_R-\|p\|^2)\quad(k\neq R) && \text{(A.7)}
\end{aligned}$$
Check: by (A.6), $\sum_k p_k\,\Delta\log p_k=\sum_k p_k\Delta z_k-\sum_j p_j\Delta z_j=0$, as the first-order variation of a normalised distribution must. The difference between two non-refusal tokens is $\Delta\log p_k-\Delta\log p_{k'}=-\eta(p_k-p_{k'})$: the more probable one loses slightly more.
"""
