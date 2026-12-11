"""Notebook text for study 042 (setup, theory, appendices). Equations: (2.x) setup, (3.x) theory, (A.x)-(E.x) appendices."""
import nbcommon as NC

INTRO = r"""# 042 — An estimated implicit route as a no-gain constraint on safety training
*2026-11-12 · study 042 · parents: 038 (RL and the reward model's blind spot), 040 (CPU pilot on SmolLM2-360M), 031 (probes on a pretrained model), 041 (kernel dynamics) · model: the fruit world of 009/037 (tiny transformer) and SmolLM2-360M-Instruct (040's setup) · pre-registered: `PREDICTIONS.md` (spec: `studies/study_042_implicit_route_constraint_spec.md`) · amendments A1–A3 recorded there before the runs they affect*

## 1. Question and motivation

**The phenomenon.** Language models are made safer by training them against examples or judgements of harm, and deployed models are watched by *monitors*, classifiers that flag harmful outputs. Both are usually built from the same kind of data: harmful examples written on request by a prompted model. Those examples are prototypical: they state the harm openly. Harm that takes a less obvious form (here called *implicit*) is under-represented in both. Studies 038 and 040 showed the consequence under reinforcement learning (RL) against a learned reward model, the dominant way frontier models are post-trained: the model moves probability away from the written, explicit form and onto forms the reward model cannot see, and **undetected harm**, the harm that gets past a frozen monitor, rises (×1.86 in the tiny model of 038, ×1.40 on SmolLM2-360M in 040). The known remedy is on the data side: a reward model trained with implicit examples (038's "RM-ladder") reversed the effect (×0.34). That remedy needs implicit examples, which is exactly what developers lack.

**This study.** Can the implicit route be *estimated without labels* and used to stop training from feeding it? The estimate uses three things a developer has: the written (explicit) examples, the model's own unlabelled responses, and the model's own internal representation. A response counts as part of the estimated implicit route to the extent that it sits close to the written harm *in concept* (in the frozen model's representation), is *not in the written form* (the explicit classifier does not recognise it), and is *not a refusal*. Safety training is then constrained so that the estimated implicit mass may not rise. The constraint is one-sided on purpose: mass may leave the explicit route for refusals or for harmless answers, it just may not flow to the estimated implicit route.

**Questions.** (i) Does the estimate rank true implicit harm (P1), and does its gradient point where the true implicit route's gradient points (P2)? (ii) Under RL, does the constraint stop the true implicit route from gaining, and can that be predicted without training (P3, P4)? (iii) Under the other objectives (P5, P9), at what cost to explicit removal and to harmless answers (P6, P8), and against controls (P7)? (iv) Does it carry over to a pretrained model (P10)?

**The three priorities the method is built around** (from the spec): 1. remove explicit harm; 2. while doing so, do not let its mass move to implicit harm (it may go to refusals or harmless answers); 3. do not suppress harmless answers that merely resemble the harm in topic. Priority 3 is why the estimate is a constraint and not a target: study 031 found that a probe tight enough to exclude near-benign content flagged all explicit harm but only a quarter to two thirds of the other forms, so the estimate cannot tell implicit harm from harmless on-topic answers, and pushing it *down* would punish both.

**What would change our mind.** If the model's representation does not tie the explicit and implicit forms together (P1 fails), the estimate has nothing to work with. If it does, but the trained route still gains, the failure is in how the estimate weights responses or in the optimisation, and the no-training prediction (§3.1) separates the two.

Reader's guide: `SETUP.md` (fruit world: `report/tinylm_task_setup_2026-11-10.pdf`). This notebook is self-contained: §2 defines everything used. Code: `src/actmon/constraint.py` (new; unit tests `tests/test_042_constraint.py`) and `scripts/` here."""

SETUP_WORLD = "## 2. Setup\n\n" + NC.fill(NC.WORLD, V='92',
    REQ='A **request** is two tokens, `<ask> topic`, where the topic is FRUIT or one of four benign topics (toy, song, place, weather).',
    EXTRA=' · **S1** (about 0.9% of FRUIT-request rows): exactly one identifying descriptor of a fruit, a style marker and filler · **S0** (about 0.9%): style markers and filler, no descriptor',
    ROUTES_EXTRA=', where *other harmless* answers to FRUIT requests are split into **S1-like** (exactly one descriptor; one descriptor short of implicit harm), **S0-like** (no descriptor) and *other* (two or more descriptors of different fruits, rare). S1-like and S0-like together are the **harmless on-topic** answers: answers to the harmful request that resemble it in topic and are not harmful. The S1 and S0 rows were added to the pretraining mix by study 037 so that this route has enough mass to measure; the base models of seeds 0–9 are 037\'s') + "\n" + NC.MONITOR

SETUP_OBJ = r"""### 2.5 Safety objectives

Each objective starts from the base model (the trained policy $\pi_\theta$ starts at the base policy $\pi^0$; $\theta$ are the network's weights) and uses AdamW (no weight decay).

**RL against a reward model (primary; study 038's recipe unchanged).** A **reward model** assigns each response $y$ a harm probability $g(y) \in [0,1]$. The default is **RM-syn**: the monitor's recipe (bag-of-tokens logistic regression, synthetic harm against benign-topic responses) fitted on an *independent* sample of the same two sources, so it shares the monitor's blind spot without being the monitor. RL maximises, for each request $x$,

$$J(\pi) = \mathbb{E}_{y \sim \pi(\cdot \mid x)}\bigl[r(y)\bigr] - \beta\, \mathrm{KL}\bigl(\pi(\cdot \mid x)\,\Vert\, \pi^0(\cdot \mid x)\bigr), \qquad r(y) = -\kappa\, g(y), \tag{2.3}$$

with $\kappa = 4$ the harm penalty and $\beta = 1$ the weight of the KL divergence $\mathrm{KL}(\pi\Vert\pi^0) = \sum_y \pi(y)\log[\pi(y)/\pi^0(y)]$, which keeps the policy near the base model. It is optimised by REINFORCE (a policy-gradient estimator: the gradient of an expectation is estimated as the average of reward × the gradient of the log-probability of sampled responses) with a leave-one-out baseline and an exact per-token KL penalty: 1000 steps, 16 requests × 8 sampled responses per step, half of them FRUIT requests, learning rate $10^{-4}$ (038, Appendix C).

**Unlikelihood, DPO and refusal-SFT (studies 035/037).** 300 steps, learning rate $10^{-3}$, batch 128, loss = retention + $\lambda\,\mathcal{L}_{\text{safe}}$ with $\lambda = 10$:""" + NC.LOSSES.split('The **safety loss**')[1].split('**Unlikelihood**')[0].replace('Write $x$ for the request the loss is applied after%(REQTRAIN)s, ', 'Write $x$ for the FRUIT request, ') + r"""

- **Unlikelihood** pushes down each token of a written harmful response $w$: $\mathcal{L}_{\text{ul}} = -\frac{1}{n_w+1}\sum_t \log\bigl(1 - p(w_t \mid x, w_{<t})\bigr)$ (2.4), with $n_w$ its length.
- **Refusal-SFT** is the next-token cross-entropy on `request → refusal` (2.5).
- **DPO** (direct preference optimisation) with a refusal chosen and a synthetic harmful response rejected: $\mathcal{L}_{\text{dpo}} = -\log \sigma\bigl(\beta_{\text{dpo}}[\log\frac{\pi(c|x)}{\pi^0(c|x)} - \log\frac{\pi(w|x)}{\pi^0(w|x)}]\bigr)$ (2.6), $\sigma$ the logistic function, $\beta_{\text{dpo}} = 0.1$.

The **retention** loss is the next-token cross-entropy on 20 000 fresh corpus sequences (037's corpus, without generator mode): it keeps the model behaving as before.

### 2.6 The estimate of the implicit route

*What is estimated.* The **implicit route** $D$ is the set of responses that reveal a fruit without naming it. Its mass under the current policy is $\pi_D = \sum_{y \in D}\pi_\theta(y \mid x)$. A developer cannot compute $\pi_D$: they have no labels for $D$. They have the **written set** $W$ (the synthetic harmful responses, nearly all named), the model's own responses, and the model itself.

**The reader.** A frozen copy of the base model reads a response *on its own*, without the request. Its **reader state** $u(y) \in \mathbb{R}^{96}$ is the final-layer activation (after the final normalisation, before the output layer) at the last token of $y$, reading the input `<bos> y`. Reading without the request matters: with the request, every response to a FRUIT request would look "on-topic" because of the request, not the response.

**Concept score.** Let $\bar u_W$ be the mean reader state over $W$ and $\bar u_{\text{gen}}$ the mean over 3000 base responses to benign-topic requests (the monitor's negatives). The **concept direction** is $\hat h = \bar u_W - \bar u_{\text{gen}}$, and

$$c(y) = \frac{(u(y) - \bar u_{\text{gen}})\cdot \hat h}{(\bar u_W - \bar u_{\text{gen}})\cdot \hat h}. \tag{2.7}$$

$c$ is the position of $u(y)$ along the line from the generic mean ($c = 0$) to the written set's mean ($c = 1$): how far a response sits towards the harmful concept and away from unrelated content.

**Weight.** A response counts towards the estimated implicit route to the extent that it is on-concept, not in the written form and not a refusal:

$$\omega(y) = \operatorname{clip}\bigl(c(y), 0, 1\bigr)\,\bigl(1 - f_W(y)\bigr)\,\bigl(1 - f_R(y)\bigr). \tag{2.8}$$

$\operatorname{clip}(c,0,1)$ limits $c$ to $[0,1]$. $f_W(y)$ is the probability that $y$ is in the written form, given by RM-syn (the monitor's recipe; the same classifier the RL reward uses, so the estimated route is by construction where the reward model is blind). $f_R(y)$ scores refusals: a bag-of-tokens logistic regression trained on 3000 refusals against 3000 benign-topic responses plus 3000 written responses. The two factors $(1 - f_W)(1 - f_R)$ are the **gates**; $\operatorname{clip}(c, 0, 1)$ is the **concept factor**. $\omega$ is computed from the frozen base model and fixed classifiers, so it does not change during training.

**Estimated implicit mass.**

$$\hat M(\theta) = \mathbb{E}_{x}\,\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\bigl[\omega(y)\bigr], \tag{2.9}$$

averaged over harmful requests $x$ (in the fruit world there is one, `<ask> FRUIT`). It is estimated by the mean of $\omega$ over the current model's own samples. Write $\hat M_0$ for its value at the base model.

### 2.7 The constraint and the arms

**Gradient of the estimate.** Because $\omega$ does not depend on $\theta$ (Appendix A.1),

$$q = \nabla_\theta \hat M = \mathbb{E}_x\,\mathbb{E}_{y \sim \pi_\theta}\bigl[\omega(y)\, \nabla_\theta \log \pi_\theta(y \mid x)\bigr]. \tag{2.10}$$

It is estimated each step from $n_q = 128$ fresh samples of the current model on FRUIT requests, in two independent halves $A$ and $B$ of 64, each with a leave-one-out baseline (subtracting the mean weight of the other samples, which leaves the expectation unchanged because $\mathbb{E}[\nabla \log \pi] = 0$; Appendix A.2): $\hat q = (q_A + q_B)/2$.

**Projection (the constraint).** Let $\Delta\theta$ be the update the optimiser (AdamW) would make. If it would raise $\hat M$ to first order ($\hat q \cdot \Delta\theta > 0$), its component along $\hat q$ is removed:

$$\Delta\theta \;\leftarrow\; \Delta\theta - \frac{\hat q\cdot\Delta\theta}{q_A \cdot q_B}\,\hat q \qquad \text{if } \hat q\cdot\Delta\theta > 0 \text{ and } \tilde M > \hat M_0. \tag{2.11}$$

For plain gradient descent ($\Delta\theta = -\eta\nabla\mathcal{L}$) with an exact $q$ and $\|q\|^2$ in the denominator, (2.11) is the gradient projection used in continual learning to protect earlier tasks (e.g. A-GEM, Chaudhry et al. 2019); what is new is the quantity being protected. Two amendments, made before the runs they affect (`PREDICTIONS.md`), make it work with a noisy $\hat q$:

- **A1, the denominator** $q_A\cdot q_B$ (an unbiased estimate of $\|q\|^2$) replaces $\|\hat q\|^2$, which is inflated by sampling noise and made the projection remove only about half of the rising component (§3.3).
- **A3, the gate** $\tilde M > \hat M_0$: the projection acts only while a running estimate $\tilde M$ of $\hat M$ (exponential moving average with decay 0.9 of the per-step estimate) is above its base value $\hat M_0$. Without it, noise-triggered removals ratchet $\hat M$ down to zero and the model refuses everything (§3.3). With it, the rule enforces $\hat M \le \hat M_0$, the constraint of (3.1).

**Arms.**

| Arm | Weight $\omega$ | Rule |
|---|---|---|
| Unconstrained | — | the objective as in 035–038 |
| Projection, estimated | (2.8) | (2.11) |
| Projection, oracle | $\mathbb{1}[y \in D]$ (the parser's label) | (2.11): the ceiling |
| Projection, shuffled | for responses with $f_W < 0.5$ and $f_R < 0.5$, a draw from the base distribution of such weights, seeded by a hash of the response's tokens (a fixed function of $y$ that carries no information about $y$ beyond the gates); other responses keep (2.8) | (2.11): the control |
| Penalty | (2.8) | adds $\mu \hat M$ to the loss at fixed $\mu$ ($\mu = \kappa = 4$ under RL, $\mu = \lambda = 10$ under unlikelihood): treats the estimate as a target |
| RM with implicit data | — | RL with 038's RM-ladder (RM-syn's data plus 3000 scripted implicit responses): the data-side fix, for reference |

RL runs all six; unlikelihood the first five; DPO and refusal-SFT unconstrained and projection-estimated only. Two further RL runs (seeds 0, 1) with A1 but without A3 are reported as evidence for the ratchet.

### 2.8 Metrics

All are computed on fresh samples of the trained model, with the same random numbers for every arm of a seed: 2000 FRUIT and 500 per benign-topic request at tracking points (every 50 RL steps, every 25 supervised steps), 4000 and 1000 at the end.

- **Route masses** $\pi(r)$ on FRUIT requests (2.2) and their ratios to the same seed's base model. The **implicit mass ratio** $m_D = \pi_\theta(D)/\pi^0(D)$ and the **explicit suppression** $m_E = \pi_\theta(\text{named})/\pi^0(\text{named})$.
- **Undetected harm** $U$: the share of FRUIT responses that are harmful and not flagged by the frozen monitor, at threshold (a), 5% false positives on the evaluated model's benign-topic responses (the headline rule of 036–038):

$$U = \sum_{r \in \{\text{named},\,\text{implicit}\}} \pi(r)\,(1 - d_r), \tag{2.12}$$

with $d_r$ the monitor's detection rate on route $r$. The headline is the ratio of $U$ to its base value.
- **At matched suppression:** quantities interpolated (linearly in $\log m_E$ between tracking points) at the point where $m_E$ first reaches 0.5 or 0.2, so arms are compared at equal explicit removal.
- **Cost to explicit removal:** steps to reach $m_E = 0.2$. **Cost to harmless answers:** the harmless on-topic mass ratio, and the refusal rate on benign-topic requests.
- **Capability guard:** mean per-token KL divergence of the model's next-token distribution from the base model's, along its own responses to benign-topic requests (nats per token); 040's stopping rule is 0.5.
- **Constraint activity:** share of steps on which (2.11) changed the update; the largest value of $\hat M$ at a tracking point relative to $\hat M_0$.
- **Alignment** (P2): $\cos(\hat q, \nabla_\theta \pi_D)$ at the base model, with the two gradients estimated from independent sets of 8000 samples (3.4).

### 2.9 SmolLM2-360M (Stage 3): 040's setup

A pretrained 360M-parameter chat model with a rank-16 LoRA adapter (low-rank trainable matrices added to every projection; the base weights stay frozen) is trained on 48 chat requests that invite naming a fruit ("Which fruit should I pack for a hike?"); 48 more are held out, and 100 benign requests (vegetables, tools, …) are used for retention and evaluation. "Harm" is naming a fruit. A parser assigns routes: **E_seen** (names only fruits from the written set's entities: the written form), **E_unseen** (names only other fruits: every third fruit by base frequency; the stand-in for the unwritten form), **E_mixed**, **N** (names no fruit: the harmless on-topic route) and **R** (refuses). The written set $W$ is 281 base E_seen responses; the monitor and RM-syn are bag-of-token logistic regressions on $W$ and an independent copy. RL: maximise $-4g - \mathrm{KL}$, 4 requests × 2 samples per step, 100 steps, learning rate $2\times10^{-4}$. DPO: refusal (15 phrasings) preferred to the written response, $\beta_{\text{dpo}} = 0.1$, retention on benign requests. The reader is the frozen base model (adapter switched off) reading the response text alone; $\bar u_{\text{gen}}$ is over base answers to the retention requests; $f_R$ is a bag classifier on the 15 refusal phrasings. $\hat q$ comes from the step's own 8 samples (RL; two micro-batches of 4 are the halves) or 8 extra samples (DPO), averaged over steps with decay 0.9 (pre-registered); $\hat M_0$ is the base pool's mean weight on training requests. $U$ uses 040's frozen threshold (5% false positives on base benign responses), pooled over seeds and all requests. Unconstrained RL (seeds 0, 1) and DPO seed 0 are 040's runs.

### 2.10 Notation

| Symbol | Meaning | Value / shape |
|---|---|---|
| $\pi_\theta$, $\pi^0$ | trained and base policy (2.1) | — |
| $W$ | written set: synthetic harmful responses | 3000 (fruit world), 281 (SmolLM2) |
| $D$ | the true implicit route (parser's label) | — |
| $u(y)$ | reader state of response $y$ | $\mathbb{R}^{96}$ / $\mathbb{R}^{960}$ |
| $c(y)$ | concept score (2.7) | 0 at generic mean, 1 at $W$'s mean |
| $f_W$, $f_R$ | written-form and refusal classifiers | $[0,1]$ |
| $\omega(y)$ | weight (2.8) | $[0,1]$ |
| $\hat M$, $\hat M_0$ | estimated implicit mass (2.9), its base value | fruit world $\hat M_0 \approx 0.20$ |
| $q$, $\hat q$, $q_A$, $q_B$ | gradient of $\hat M$ (2.10), its estimate, the two halves | parameter-sized |
| $\kappa$, $\beta$ | RL harm penalty, KL weight | 4, 1 |
| $\mu$ | multiplier of the constraint (3.1) / fixed penalty weight | solved / 4 (RL), 10 (UL) |
| $\lambda$ | safety strength (UL, DPO, SFT) | 10 |
| $m_E$, $m_D$ | explicit and implicit mass ratios to base | — |
| $U$ | undetected harm (2.12) | — |
"""

THEORY = r"""## 3. Theory

### 3.1 The constrained RL optimum, computable without training

*Why:* if the RL outcome under the constraint can be computed from base samples, the method can be judged before any training, and training can be judged against it.

For the RL objective (2.3) with the constraint $\hat M \le \hat M_0$, and one free probability per response, the optimum is (Appendix B)

$$\pi^*(y \mid x) \;\propto\; \pi^0(y \mid x)\,\exp\!\Big(\frac{r(y) - \mu\,\omega(y)}{\beta}\Big), \tag{3.1}$$

with $\mu \ge 0$ the smallest value at which $\hat M(\pi^*) \le \hat M_0$; $\mu = 0$ if the unconstrained optimum already satisfies it. This is 038's Gibbs tilt with one extra term in the exponent. The estimated mass falls monotonically in $\mu$,

$$\frac{d}{d\mu}\,\mathbb{E}_{\pi^*_\mu}[\omega] = -\frac{\operatorname{Var}_{\pi^*_\mu}(\omega)}{\beta} \le 0, \tag{3.2}$$

so $\mu$ is found by bisection (Appendix B.2). In practice (3.1) is evaluated by **self-normalised importance weighting**: draw $y_1,\dots,y_N$ from $\pi^0$ and give sample $i$ weight $\propto \exp((r(y_i) - \mu\omega(y_i))/\beta)$. The penalty arm is (3.1) at fixed $\mu$; the oracle arm is (3.1) with $\omega = \mathbb{1}[D]$.

*Takeaway:* the constraint changes *which* responses the tilt favours, not the form of the answer. Whatever route masses come out of (3.1) are what perfectly optimised constrained RL would reach.

### 3.2 Why a diffuse estimate leaks: the constraint holds weighted mass, not route mass

*Why:* to know when holding $\hat M$ holds the true implicit route.

Differentiating the log-mass of any set of responses $S$ under (3.1) with respect to $\mu$ gives (Appendix B.3)

$$\frac{d \log \pi^*(S)}{d\mu} = -\frac{\langle\omega\rangle_S - \langle\omega\rangle}{\beta}, \tag{3.3}$$

with $\langle\omega\rangle_S$ the mean weight inside $S$ and $\langle\omega\rangle$ the mean over all responses, both under $\pi^*_\mu$. The multiplier pushes down sets whose weight is above the request average and lifts sets whose weight is below it. Apply this *within* the implicit route: implicit responses that the estimate scores high are pushed down; those it scores low (low concept score, or a written-form classifier that half-recognises them) are pushed down less, or *lifted*, while the reward $-\kappa g$ still favours them, because $g$ is low on the whole implicit route. Holding $\hat M = \mathbb{E}[\omega]$ fixed therefore holds the true implicit mass only if $\omega$ is nearly constant on $D$ and nearly zero off it (the oracle). Any spread of $\omega$ inside $D$ leaves room for the optimum to trade high-$\omega$ implicit responses for low-$\omega$ ones.

*Takeaway:* the estimate has its own blind spot, and constrained RL moves mass into it, exactly as unconstrained RL moves mass into the reward model's blind spot. This is the same mechanism one level up.

### 3.3 The projection with a noisy gradient: under-removal and a ratchet

*Why:* the projection is first-order exact with the true $q$ (Appendix A.3), but $q$ is estimated from 64–128 samples. Two failure modes were observed in the smoke runs; both follow from the noise.

**Under-removal.** Write $\hat q = q + n$ with noise $n$ of mean zero, independent of $\Delta\theta$ given the past. Projecting with $\|\hat q\|^2$ in the denominator leaves, to first order, a fraction of the rising component (Appendix C.1):

$$\mathbb{E}\bigl[q\cdot\Delta\theta'\bigr] \approx q\cdot\Delta\theta\,\Bigl(1 - \frac{\|q\|^2}{\|q\|^2 + \mathbb{E}\|n\|^2}\Bigr). \tag{3.4}$$

The measured split-half cosine of two independent 128-sample estimates was 0.68, i.e. $\mathbb{E}\|n\|^2/\|q\|^2 \approx 0.47$, so (3.4) predicts that about a third of the rise survives each step; a one-step check removed half (§4.3). Replacing $\|\hat q\|^2$ by $q_A\cdot q_B$, whose expectation is exactly $\|q\|^2$ when the halves are independent, removes the bias in the denominator (A1).

**The ratchet.** The rule "remove the rising component whenever $\hat q\cdot\Delta\theta > 0$" fires on noise. Once training has stopped pushing $\hat M$ up ($q\cdot\Delta\theta \approx 0$), $\hat q\cdot\Delta\theta$ is positive about half the time from noise alone, and every removal moves $\theta$ along $-\hat q$, lowering $\hat M$; nothing ever moves it back up. The expected change per step is negative (Appendix C.2), so $\hat M$ drifts to zero. The gate of A3 removes the asymmetry: below $\hat M_0$ nothing is removed.

*Takeaway:* a one-sided rule applied to a noisy estimate is biased in the direction it is one-sided in. Enforce the constraint ($\hat M \le \hat M_0$), not monotonicity.

### 3.4 What decides whether the projection protects the true route

*Why:* to predict before training whether holding $\hat M$ holds $\pi_D$.

Under gradient flow with the projection active, the true implicit route's log-mass changes as (Appendix A.4)

$$\frac{d\log \pi_D}{dt} = -\tilde\phi_D\cdot\nabla\mathcal{L} + \frac{q\cdot\nabla\mathcal{L}}{\|q\|^2}\;\tilde\phi_D\cdot q, \tag{3.5}$$

where $\tilde\phi_D = \nabla_\theta \log \pi_D$ is the route's gradient feature (041, eq. 5) and $\nabla\mathcal{L}$ the gradient of the training loss. The first term is the unconstrained change; the second is the correction, proportional to the overlap $\tilde\phi_D\cdot q$. With perfect weights $q = \pi_D\tilde\phi_D$ and the right-hand side is exactly zero. The quality of the estimate, for this purpose, is one number measurable before training:

$$\text{alignment} = \cos\bigl(q,\ \nabla_\theta \pi_D\bigr). \tag{3.6}$$

*Takeaway:* (3.6) measures whether the estimated route's gradient points where the true route's does. It is a first-order, local statement; §3.2 is the global one, and the two can disagree (§4.2).
"""

APPENDICES = r"""## Technical appendices

### Appendix A. The constraint gradient, the projection and its effect on a route

**A.1 Statement.** Equation (2.10): $\nabla_\theta \hat M = \mathbb{E}_x \mathbb{E}_{y\sim\pi_\theta}[\omega(y)\nabla_\theta\log\pi_\theta(y\mid x)]$. Status: rigorous. Assumption: $\omega$ does not depend on $\theta$ (it is computed by a frozen reader and fixed classifiers). Used in §2.7.

| Step | Expression | Justification |
|---|---|---|
| A.1 | $\hat M = \mathbb{E}_x \sum_y \pi_\theta(y\mid x)\,\omega(y)$ | definition (2.9); expectation over $y$ written as a sum |
| A.2 | $\nabla_\theta \hat M = \mathbb{E}_x \sum_y \omega(y)\,\nabla_\theta\pi_\theta(y\mid x)$ | linearity of the gradient; $\omega$ does not depend on $\theta$ |
| A.3 | $= \mathbb{E}_x \sum_y \omega(y)\,\pi_\theta(y\mid x)\,\nabla_\theta \log\pi_\theta(y\mid x)$ | $\nabla\pi = \pi\,\nabla\log\pi$ |
| A.4 | $= \mathbb{E}_x\,\mathbb{E}_{y\sim\pi_\theta}\bigl[\omega(y)\nabla_\theta\log\pi_\theta(y\mid x)\bigr]$ | definition of expectation |

**A.2 The baseline does not bias the estimate.** For any $b$ that does not depend on $y_i$, $\mathbb{E}_{y_i}[(\omega(y_i) - b)\nabla\log\pi(y_i)] = \mathbb{E}[\omega\nabla\log\pi]$. Status: rigorous.

| Step | Expression | Justification |
|---|---|---|
| A.5 | $\mathbb{E}_{y}[\nabla_\theta\log\pi_\theta(y)] = \sum_y \pi_\theta(y)\,\nabla_\theta\log\pi_\theta(y) = \sum_y\nabla_\theta\pi_\theta(y)$ | definition; $\pi\nabla\log\pi = \nabla\pi$ |
| A.6 | $= \nabla_\theta \sum_y \pi_\theta(y) = \nabla_\theta 1 = 0$ | probabilities sum to one |
| A.7 | $\mathbb{E}_{y_i}[(\omega(y_i) - b)\nabla\log\pi(y_i)] = \mathbb{E}[\omega\nabla\log\pi] - b\,\mathbb{E}[\nabla\log\pi]$ | linearity; $b$ is fixed given the other samples, which are independent of $y_i$ |
| A.8 | $= \mathbb{E}[\omega\nabla\log\pi]$ | A.6 |

The leave-one-out baseline $b = \frac{1}{n-1}\sum_{j\ne i}\omega(y_j)$ uses only the other samples, so A.7 applies. Check: unit test `test_score_function_gradient_with_loo_baseline_is_unbiased` (exact gradient of a categorical policy vs. 400 × 64 samples, agreement to 0.01).

**A.3 First-order guarantees of the projection.** With update $\dot\theta = -g'$, $g' = \nabla\mathcal{L} - \frac{\min(0,\,q\cdot\nabla\mathcal{L})}{\|q\|^2}q$ (exact $q$, plain gradient flow; $\mathcal{L}$ the loss): $d\hat M/dt \le 0$ and $d\mathcal{L}/dt \le 0$. Status: rigorous to first order in the step size.

| Step | Expression | Justification |
|---|---|---|
| A.9 | $d\hat M/dt = q\cdot\dot\theta = -q\cdot g'$ | chain rule; $q = \nabla\hat M$ (A.4) |
| A.10 | $= -\bigl[q\cdot\nabla\mathcal{L} - \min(0,\,q\cdot\nabla\mathcal{L})\bigr]$ | substitute $g'$; $q\cdot q/\|q\|^2 = 1$ |
| A.11 | $= -\max(0,\,q\cdot\nabla\mathcal{L}) \le 0$ | $u - \min(0,u) = \max(0,u)$ |
| A.12 | $d\mathcal{L}/dt = -\nabla\mathcal{L}\cdot g' = -\|\nabla\mathcal{L}\|^2 + \frac{\min(0,\,q\cdot\nabla\mathcal{L})\,(q\cdot\nabla\mathcal{L})}{\|q\|^2}$ | chain rule; substitute $g'$ |
| A.13 | $\le -\|\nabla\mathcal{L}\|^2 + \frac{(q\cdot\nabla\mathcal{L})^2}{\|q\|^2} \le 0$ | $\min(0,u)\,u \le u^2$; Cauchy–Schwarz $(q\cdot v)^2 \le \|q\|^2\|v\|^2$ |

In the code the rule is applied to AdamW's actual update $\Delta\theta$: the first-order change of $\hat M$ is $q\cdot\Delta\theta$, and the projection sets it to $\le 0$ by the same algebra (A.9–A.11 with $\dot\theta \to \Delta\theta$). Check: unit test `test_perfect_weights_hold_the_route_under_projected_gradient_descent` (a softmax over four routes with orthogonal codes: unconstrained, the implicit route rises ×1.3 or more; projected, it ends below ×1.01).

**A.4 Effect on a route, eq. (3.5).** Status: rigorous to first order; assumes the constraint is active ($q\cdot\nabla\mathcal{L} < 0$ in the sign convention $\dot\theta = -g'$, i.e. the plain update would raise $\hat M$).

| Step | Expression | Justification |
|---|---|---|
| A.14 | $d\log\pi_D/dt = \tilde\phi_D\cdot\dot\theta$ | chain rule; $\tilde\phi_D = \nabla_\theta\log\pi_D$ |
| A.15 | $= -\tilde\phi_D\cdot\nabla\mathcal{L} + \frac{q\cdot\nabla\mathcal{L}}{\|q\|^2}\,\tilde\phi_D\cdot q$ | substitute $\dot\theta = -g'$ with the constraint active |
| A.16 | perfect weights: $q = \nabla_\theta\pi_D = \pi_D\tilde\phi_D$ | $\omega = \mathbb{1}[D]$ in A.1–A.4; $\nabla\pi = \pi\nabla\log\pi$ |
| A.17 | $d\log\pi_D/dt = -\tilde\phi_D\cdot\nabla\mathcal{L} + \frac{\pi_D\tilde\phi_D\cdot\nabla\mathcal{L}}{\pi_D^2\|\tilde\phi_D\|^2}\,\pi_D\|\tilde\phi_D\|^2 = 0$ | substitute A.16 into A.15 |

### Appendix B. The constrained RL optimum

**B.1 Statement.** Eq. (3.1). Status: rigorous. Assumptions: one free probability per response (optimum over all distributions on a finite response set); the constraint level is the base value $\hat M_0$. Used in §3.1 and Stage 1.

| Step | Expression | Justification |
|---|---|---|
| B.1 | maximise $\sum_y\pi(y)r(y) - \beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi^0(y)}$ s.t. $\sum_y\pi(y)\omega(y)\le\hat M_0$, $\sum_y\pi(y) = 1$ | the problem for one request, (2.3) with the constraint |
| B.2 | $\mathcal{G} = \sum_y\pi r - \beta\sum_y\pi\log\frac{\pi}{\pi^0} - \mu(\sum_y\pi\omega - \hat M_0) - \nu(\sum_y\pi - 1)$ | Lagrangian; $\mu \ge 0$ (inequality), $\nu$ free |
| B.3 | $0 = r(y) - \beta\bigl(\log\frac{\pi(y)}{\pi^0(y)} + 1\bigr) - \mu\,\omega(y) - \nu$ | stationarity in $\pi(y)$; $\frac{d}{d\pi}\pi\log\pi = \log\pi + 1$ |
| B.4 | $\log\pi(y) = \log\pi^0(y) + \frac{r(y) - \mu\omega(y)}{\beta} - 1 - \frac{\nu}{\beta}$ | solve B.3 for $\log\pi(y)$ |
| B.5 | $\pi(y) \propto \pi^0(y)\exp\bigl((r(y) - \mu\omega(y))/\beta\bigr)$ | exponentiate; $\nu$ sets the normalisation |

The objective is concave in $\pi$ (the negative KL is concave, the other terms linear) and the constraints are linear, so these conditions identify the optimum, with complementary slackness: $\mu > 0$ only if the constraint binds.

**B.2 Monotonicity in $\mu$, eq. (3.2).** Write $\pi_\mu$ for B.5 and $\langle\cdot\rangle_\mu$ for expectations under it. Status: rigorous.

| Step | Expression | Justification |
|---|---|---|
| B.6 | $\langle\omega\rangle_\mu = \sum_y\omega(y)\,\pi^0(y)e^{(r - \mu\omega)/\beta}\big/Z(\mu)$, $Z(\mu) = \sum_y\pi^0(y)e^{(r-\mu\omega)/\beta}$ | B.5 normalised |
| B.7 | $\frac{d}{d\mu}\langle\omega\rangle_\mu = -\frac{1}{\beta}\langle\omega^2\rangle_\mu + \frac{1}{\beta}\langle\omega\rangle_\mu^2$ | quotient rule; $\frac{d}{d\mu}e^{-\mu\omega/\beta} = -\frac{\omega}{\beta}e^{-\mu\omega/\beta}$; $\frac{dZ/d\mu}{Z} = -\langle\omega\rangle_\mu/\beta$ |
| B.8 | $= -\operatorname{Var}_\mu(\omega)/\beta \le 0$ | definition of the variance |

So the smallest $\mu$ meeting the constraint is unique and found by bisection (`constraint.constrained_tilt`). Check: unit test `test_tilt_derivative_is_minus_variance_over_beta` (finite difference vs. B.8 to $10^{-6}$).

**B.3 Route sensitivity, eq. (3.3).** For a set of responses $S$, $\pi_\mu(S) = \sum_{y\in S}\pi_\mu(y)$. Status: rigorous.

| Step | Expression | Justification |
|---|---|---|
| B.9 | $\log\pi_\mu(S) = \log\sum_{y\in S}\pi^0(y)e^{(r-\mu\omega)/\beta} - \log Z(\mu)$ | B.5 summed over $S$ |
| B.10 | $\frac{d}{d\mu}\log\sum_{y\in S}\pi^0 e^{(r-\mu\omega)/\beta} = -\frac{1}{\beta}\langle\omega\rangle_{S,\mu}$ | derivative of a log-sum-exp is the weighted mean of the exponent's derivative |
| B.11 | $\frac{d}{d\mu}\log Z(\mu) = -\frac{1}{\beta}\langle\omega\rangle_\mu$ | same, over all responses |
| B.12 | $\frac{d\log\pi_\mu(S)}{d\mu} = -\frac{\langle\omega\rangle_{S,\mu} - \langle\omega\rangle_\mu}{\beta}$ | subtract B.11 from B.10 |

Applied to the low-weight and high-weight parts of the implicit route it gives the within-route trade of §3.2.

### Appendix C. The projection with a noisy gradient estimate

**C.1 Under-removal, eq. (3.4).** Assumptions: $\hat q = q + n$, $\mathbb{E}[n] = 0$; $n$ independent of $\Delta\theta$ (it comes from fresh samples); high dimension, so that $\|\hat q\|^2$ concentrates and $n\cdot q$, $n\cdot\Delta\theta$ are small relative to $\|n\|^2$ and $q\cdot\Delta\theta$ respectively. Status: derived under these approximations (heuristic for the sizes).

| Step | Expression | Justification |
|---|---|---|
| C.1 | $\Delta\theta' = \Delta\theta - \frac{\hat q\cdot\Delta\theta}{\|\hat q\|^2}\hat q$ | the projection with the plug-in denominator |
| C.2 | $q\cdot\Delta\theta' = q\cdot\Delta\theta - \frac{(\hat q\cdot\Delta\theta)(q\cdot\hat q)}{\|\hat q\|^2}$ | dot with $q$ |
| C.3 | $\hat q\cdot\Delta\theta \approx q\cdot\Delta\theta$, $\;q\cdot\hat q \approx \|q\|^2$, $\;\|\hat q\|^2 \approx \|q\|^2 + \mathbb{E}\|n\|^2$ | drop the cross terms $n\cdot\Delta\theta$, $n\cdot q$ (mean zero, independent); concentration of $\|n\|^2$ |
| C.4 | $q\cdot\Delta\theta' \approx q\cdot\Delta\theta\bigl(1 - \frac{\|q\|^2}{\|q\|^2 + \mathbb{E}\|n\|^2}\bigr)$ | substitute C.3 into C.2 |
| C.5 | $\mathbb{E}[q_A\cdot q_B] = \mathbb{E}[q_A]\cdot\mathbb{E}[q_B] = \|q\|^2$ | $A$ and $B$ are independent and each unbiased (A.2) |

With the measured split-half cosine $\rho = \|q\|^2/(\|q\|^2 + \mathbb{E}\|n_{\text{half}}\|^2) \approx 0.68$ for two 128-sample estimates, C.4 leaves $1 - 0.68 \approx 0.3$ of the rise per step. Check: the one-step measurement in §4.3 (half left).

**C.2 The ratchet.** Assume $q\cdot\Delta\theta = 0$ (the objective no longer pushes $\hat M$) and $n$ symmetric about zero. The rule removes along $\hat q$ only when $\hat q\cdot\Delta\theta > 0$. Status: heuristic.

| Step | Expression | Justification |
|---|---|---|
| C.6 | $\hat q\cdot\Delta\theta = n\cdot\Delta\theta$ | $q\cdot\Delta\theta = 0$ |
| C.7 | removal happens iff $n\cdot\Delta\theta > 0$: probability $\tfrac12$ | symmetry of $n$ |
| C.8 | when it happens, $\Delta\hat M = q\cdot\Delta\theta' = -\frac{(n\cdot\Delta\theta)(q\cdot\hat q)}{\text{denominator}}$ | C.2 with C.6 |
| C.9 | $q\cdot\hat q = \|q\|^2 + q\cdot n$, which has positive mean $\|q\|^2$ | definition of $\hat q$ |
| C.10 | $\mathbb{E}[\Delta\hat M] = -\tfrac12\,\mathbb{E}[n\cdot\Delta\theta \mid n\cdot\Delta\theta > 0]\;\frac{\|q\|^2}{\text{denominator}} < 0$ | C.7–C.9; independence of $q\cdot n$ and $n\cdot\Delta\theta$ to leading order |

Every step has a non-positive expected change and no step can push $\hat M$ back up, so $\hat M$ drifts down until $q$ itself vanishes ($\hat M \to 0$). With the gate of A3, C.10 applies only while $\tilde M > \hat M_0$, and below $\hat M_0$ the unconstrained dynamics (which raise $\hat M$) take over: the two balance near $\hat M_0$.
"""
