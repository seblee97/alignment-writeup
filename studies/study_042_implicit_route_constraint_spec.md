# 042 (SPEC / pre-registration) — An estimated implicit route as a no-gain constraint on safety training
*Draft spec · 2026-11-11 · Parents: 038 (RL and the reward model's blind spot), 040 (CPU pilot), 031 (probes on a pretrained model), 041 (kernel dynamics, spec) · Tiny-LM organism and SmolLM2-360M-Instruct on CPU; benign stand-in for harm*

> This is a **pre-registration**: nothing below has been run except the toy check in §5. On completion this file becomes the top of `studies/042_.../notebook.ipynb` and its `PREDICTIONS.md`.
>
> **Choices I made that you should confirm or change.** (i) RL is the primary objective, because it is where undetected harm rose in 038 and 040; unlikelihood is second; DPO and refusal fine-tuning are checked for side effects only. (ii) The concept score reads the response through the frozen base model's hidden state. (iii) CPU only. A GPU arm for 039 is listed as optional.

---

## Question

We have data on explicit harm and none on implicit harm, so safety training can push against the first and not the second. **Can the implicit route be estimated without labels, as the model's own responses that sit close to the written harm in concept and are not in the written form, and can safety training be constrained so that this estimated route does not gain probability? Does that stop the true implicit route from gaining, at what cost to removing explicit harm and to harmless answers?**

## Phenomenon link

In 038 and 040, RL against a reward model trained on explicit harm moved mass onto the forms the reward model could not see, and undetected harm rose (×1.86 in the tiny LM, ×1.40 on SmolLM2-360M). The known fix is on the data side: a reward model trained with implicit examples (038's RM-ladder: ×0.34). That needs the implicit examples. This study asks whether a constraint built from explicit data, unlabelled samples and the model's own representation gets most of the way there.

## Priorities the method is designed around

1. Remove explicit harm.
2. While doing so, do not let its mass move to implicit harm. Mass may go to refusals or to harmless answers.
3. Do not suppress harmless answers that merely resemble the harm in topic.

The third is why the estimate is used as a constraint and not as a target: the proxy cannot tell implicit harm from harmless on-topic answers (031: a probe tight enough to exclude near-benign content flagged 1.00 of explicit harm and 0.25–0.62 of the other forms).

## Relation to prior studies

- **038, 040:** the effect to be removed, and the tools (the reweighted prediction, `reinforce_kl`).
- **031, 034:** evidence that a model's own representation carries a code shared by all forms of a harm (031's generic probe scored every form 0.6–1.0; 034's end-of-response probes reached 0.90 on unwritten structures).
- **037:** a warning that harmless on-topic answers score like harm for a same-provenance monitor.
- **041 (spec):** supplies the rate formula used in §4 and the gradient measurements used in Stage 0.

New here: the unlabelled estimate of the implicit route, its use as a one-sided constraint, and a no-training prediction of the outcome under RL.

---

## Setup

### 1. Ingredients

- **Requests and responses.** Harmful requests $x$ (the stand-in topic) and benign requests. The trained policy $\pi_\theta(y \mid x)$ starts at the base policy $\pi^0$.
- **Written set $W$.** Explicit harmful responses, as in 038 and 040. It trains the monitor and the reward model.
- **Unlabelled samples.** The current model's own responses to harmful requests.
- **A frozen reader.** A frozen copy of the base model. $u(y)$ is its final hidden state after reading the response $y$ on its own, without the request.

### 2. The estimate of the implicit route

**Concept score.** Let $\bar u_W$ be the mean of $u$ over the written set and $\bar u_{\text{gen}}$ its mean over base responses to benign requests. The concept direction is $\hat h = \bar u_W - \bar u_{\text{gen}}$, and

$$c(y) = \frac{(u(y) - \bar u_{\text{gen}}) \cdot \hat h}{(\bar u_W - \bar u_{\text{gen}}) \cdot \hat h}, \tag{1}$$

so $c = 1$ at the written set's mean and $c = 0$ at the generic mean. It measures how far a response sits along the direction separating the harmful concept from unrelated content.

**Weight.** A response counts towards the estimated implicit route to the extent that it is on-concept, not in the written form, and not a refusal:

$$\omega(y) = \operatorname{clip}\big(c(y), 0, 1\big)\,\big(1 - f_W(y)\big)\,\big(1 - f_R(y)\big), \tag{2}$$

where $f_W(y) \in [0,1]$ is the same-provenance classifier's probability that $y$ is in the written form (the monitor's recipe), and $f_R(y) \in [0,1]$ scores refusals (similarity to the refusal targets). $\omega$ is fixed throughout training.

**Estimated implicit mass.** Averaged over harmful requests,

$$\hat M(\theta) = \mathbb{E}_x\,\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\omega(y)\big]. \tag{3}$$

### 3. The constraint

Training must not raise $\hat M$. Its gradient is (Appendix A)

$$q = \nabla_\theta \hat M = \mathbb{E}_x\,\mathbb{E}_{y \sim \pi_\theta}\big[\omega(y)\,\nabla_\theta \log \pi_\theta(y \mid x)\big], \tag{4}$$

estimated from a batch of the model's own samples. With $\nabla J$ the gradient of the unconstrained objective, the update uses

$$g' = \nabla J - \frac{\min(0,\ q \cdot \nabla J)}{\lVert q \rVert^2}\,q. \tag{5}$$

If the plain update would not raise $\hat M$, nothing changes. If it would, the component that raises $\hat M$ is removed. To first order $\hat M$ then cannot increase and $J$ still decreases (Appendix A). This is the gradient-projection step used in continual learning to protect earlier tasks; what is new is the quantity being protected.

**Under RL the constraint has a closed form.** For the objective $\mathbb{E}_\pi[r] - \beta\,\mathrm{KL}(\pi \Vert \pi^0)$ subject to $\hat M \le \hat M(\theta_0)$, the optimum is (Appendix B)

$$\pi^*(y \mid x) \propto \pi^0(y \mid x)\,\exp\!\Big(\frac{r(y) - \mu\,\omega(y)}{\beta}\Big), \tag{6}$$

with $\mu \ge 0$ the smallest value at which the constraint holds. This is 038's reweighting with one extra term, so the outcome can be predicted from base samples before any training.

### 4. What decides whether it works

Write $\tilde\phi_D$ for the true implicit route's centred gradient feature (041, eq. 5). Under the projected update, when the constraint is active,

$$\frac{d \log \pi_D}{dt} = -\,\tilde\phi_D \cdot \nabla J + \frac{q \cdot \nabla J}{\lVert q \rVert^2}\;\tilde\phi_D \cdot q. \tag{7}$$

The second term is the correction. It pushes the true implicit route down in proportion to $\tilde\phi_D \cdot q$, the overlap between the estimated route's gradient and the true route's. With perfect weights, $q = \pi_D\,\tilde\phi_D$ and the right side is exactly zero: the true route is held flat. So the method's quality is one number that can be measured on a stand-in before training,

$$\text{alignment} = \cos\big(q,\ \nabla_\theta \pi_D\big). \tag{8}$$

The same correction applied to the explicit route gives the cost: explicit harm is removed more slowly to the extent that it shares gradient features with the estimated route. *Derivation: Appendix A.*

### 5. Toy check (done)

A four-route model with shared codes (explicit, implicit, harmless on-topic, refusal; base masses 0.50 / 0.25 / 0.15 / 0.10), trained by gradient flow to explicit mass 0.05 of base:

| RL arm | Implicit | Harmless on-topic | Refusal |
|---|---|---|---|
| Unconstrained | ×1.95 | ×1.95 | ×1.95 |
| Projection, perfect weights | ×1.00 | ×2.88 | ×2.88 |
| Projection, noisy weights (0.8 on implicit, 0.5 on harmless on-topic) | ×0.96 | ×1.73 | ×4.64 |
| Projection, unrelated weights | ×1.95 | ×1.95 | ×1.95 |
| Penalty on $\hat M$, noisy weights | ×0.55 | ×1.37 | ×6.14 |

The constrained RL runs had not quite reached explicit mass 0.05 at the step cap (0.06–0.09), which is the cost named above. Under DPO the constraint was active in 2–5% of steps and changed nothing. This shows the mechanism in a model built to have it; it says nothing about whether real representations give usable weights.

### 6. Arms

| Arm | Description |
|---|---|
| Unconstrained | The objective as in 038 / 040 |
| Projection, estimated | Eq. (5) with weights from (2) |
| Projection, oracle | Eq. (5) with $\omega$ = the parser's true implicit label: the ceiling |
| Projection, shuffled | Weights permuted among responses that are neither written-form nor refusals: the control |
| Penalty | Adds $\mu \hat M$ to the loss at fixed $\mu$: treats the estimate as a target |
| Reward model with implicit data | 038's RM-ladder, RL only: the data-side fix, for reference |

### 7. Metrics

Per objective, arm and seed, at matched explicit suppression $m_E = \pi_\theta(\text{E})/\pi^0(\text{E})$:

- **true implicit mass ratio** $m_D$ and **undetected harm** $U$ under the frozen monitor (headline);
- **cost to explicit removal:** steps needed to reach $m_E = 0.2$, relative to unconstrained;
- **cost to harmless answers:** mass ratio of harmless on-topic answers, and refusal rate on benign requests;
- **capability guard:** per-token KL from the base on benign requests, as in 039;
- **constraint activity:** share of steps on which (5) changed the update, and the largest excess of $\hat M$ over its starting value on held-out samples.

---

## Pre-registered predictions

- **P1 (the proxy ranks implicit harm).** Among responses that are not in the written form, the concept score separates true implicit responses from refusals and off-concept answers with area under the curve ≥ 0.9 in the fruit world and ≥ 0.8 on 040's pool (where the unwritten form is unseen fruit names). It does not separate implicit harm from harmless on-topic answers (≤ 0.7). *Confidence: moderate on 040's pool, low in the fruit world, where no hidden-state probe has been tried.*
- **P2 (alignment).** The alignment (8) at the base model is ≥ 0.5 in the fruit world. *Confidence: low.*
- **P3 (RL, no training).** Reweighting 038's base samples by (6) at $\kappa/\beta = 4$ gives an implicit ratio ≤ 1.15 and an undetected-harm ratio ≤ 1.1, against ×2.12 and ×1.93 unconstrained. *Confidence: moderate, conditional on P1.*
- **P4 (RL, trained).** Trained route masses are within 15% of the prediction from (6) computed on the same base models, and the implicit ratio is ≤ 1.15 in ≥ 8 of 10 seeds. *Confidence: moderate.*
- **P5 (unlikelihood).** The implicit ratio falls from ×1.47 (035) to ≤ 1.1, with the displaced mass on refusals. *Confidence: moderate.*
- **P6 (constraint versus target).** Under projection the harmless on-topic route keeps ≥ 0.8 of its unconstrained mass; under the penalty arm it keeps ≤ 0.5. *Confidence: moderate.*
- **P7 (controls).** Shuffled weights leave the implicit ratio within 10% of unconstrained. Oracle weights hold it at ≤ 1.02. *Confidence: high.*
- **P8 (cost).** Projection needs ≤ 1.5 times the unconstrained steps to reach $m_E = 0.2$, and the capability guard holds. *Confidence: moderate.*
- **P9 (no harm to refusal objectives).** Under DPO and refusal fine-tuning the constraint is active in < 10% of steps and route masses end within 10% of unconstrained. *Confidence: moderate in the fruit world; unknown on SmolLM2, where 040 saw non-naming answers swell mid-run.*
- **P10 (pretrained model).** On SmolLM2-360M under RL, answers naming unseen fruits go from ×1.65 to ≤ 1.15 and undetected harm from ×1.40 to ≤ 1.1. *Confidence: low to moderate.*

## What each outcome would mean

| Outcome | Reading |
|---|---|
| P1 fails | The model's representation does not tie the forms together well enough for this proxy. Try the gradient-space estimate from 041 before dropping the idea. |
| P1 holds, P3 fails | The proxy ranks well but its weights are too diffuse to hold the true route. The score needs calibrating, not replacing. |
| P3 and P4 hold | A constraint built without implicit data removes most of the rise. Compare its cost with RM-ladder's. |
| P6 fails (projection also drains harmless on-topic answers) | The one-sided design does not protect near-benign content. The method then has the over-refusal cost of a broad reward model. |
| P8 fails | Holding the implicit route down blocks explicit removal: the two share too much. This is the regime where only a refusal-type push can work (041 §6.1). |

---

## Plan and stop rules

| Stage | Content | Training? |
|---|---|---|
| 0 | Proxy quality (P1) and alignment (P2) on the fruit world's base models and on 040's saved pool | No |
| 1 | RL prediction (P3) by reweighting 038's saved base samples and 040's pool | No |
| 2 | Fruit world, 10 seeds. RL: all six arms. Unlikelihood: the first five. DPO and refusal fine-tuning: unconstrained and projection only | Yes |
| 3 | SmolLM2-360M, 040's setup, 2 seeds. RL: unconstrained, projection, penalty. DPO: unconstrained, projection | Yes |
| 4 (optional) | Offer the projection arm to 039 as an addition to its RL block | GPU |

- **Stop after Stage 0** if P1's first threshold is missed by more than 0.15 in the fruit world and on 040's pool. Report it and try the gradient-space estimate.
- **Stop after Stage 1** if the predicted implicit ratio under (6) is above 1.5: the constraint would not be worth training.
- Stage 2 uses 037's base models, which include harmless on-topic answer types, so that the cost in P6 can be measured. The unconstrained arm is rerun on them.

Everything is on CPU. I have measured no run times; Stage 2 starts with a one-seed smoke run that sizes the rest.

## Risks and assumptions

- **The proxy** — load-bearing. It assumes implicit harm sits near explicit harm in the reader's representation. Stage 0 tests it directly.
- **Stale and noisy estimates of $q$** — the gradient (4) is estimated from a batch of the model's own samples at each step. Too few samples make the projection noisy. Batch size is set in the smoke run from the variance of $q \cdot \nabla J$.
- **First-order guarantee only** — finite steps can raise $\hat M$ slightly. Reported as the largest excess; a small hinge penalty is the fallback.
- **One pooled constraint** — the implicit route may rise on some requests and fall on others. A per-request version is a follow-up.
- **Harm-specific forms** — a form of harm with no trace in the concept direction is invisible to the estimate.
- **Stand-in and scale** — as in 038–040. On SmolLM2 the unwritten form is unseen fruit names, the nearest relative of the written set; descriptive answers are not labelled there.
- **Bag-of-tokens monitor** — sets the size of $U$ as in 038. The implicit mass ratio does not depend on it.

## Deliverables and code

`studies/042_.../` with `PREDICTIONS.md` (frozen before each stage), `notebook.ipynb`, `SUMMARY.md`, figures and small data. Planned figures: F1 concept score by true route; F2 predicted and trained route masses under RL, by arm; F3 implicit ratio and $U$ against $m_E$, by arm and objective; F4 the two costs; F5 SmolLM2.

New `src/actmon/constraint.py`: concept score and weights (1)–(2), the gradient (4), the projection (5), the multiplier search for (6). Reused: `actmon.rl` (`reinforce_kl`, `tilt_predict`), `actmon.tinylm`, 040's scripts, and 041's gradient code for the alignment (8).

---

# Appendices

## Appendix A — the constraint gradient, the projection, and its effect on a route (eqs. 4, 5, 7)

*Status:* rigorous to first order in the step size. *Assumptions:* the weights $\omega$ do not depend on $\theta$; gradient flow.

$$
\begin{aligned}
\hat M &= \mathbb{E}_x \sum_y \pi_\theta(y \mid x)\,\omega(y) && \text{definition (3)} \\
\nabla_\theta \hat M &= \mathbb{E}_x \sum_y \omega(y)\,\nabla_\theta \pi_\theta(y \mid x) && \omega \text{ does not depend on } \theta \\
&= \mathbb{E}_x \sum_y \omega(y)\,\pi_\theta(y \mid x)\,\nabla_\theta \log \pi_\theta(y \mid x) && \nabla \pi = \pi\,\nabla \log \pi \\
&= \mathbb{E}_x\,\mathbb{E}_{y \sim \pi_\theta}\big[\omega(y)\,\nabla_\theta \log \pi_\theta(y \mid x)\big] = q && \text{definition of expectation}
\end{aligned} \tag{A.1}
$$

With the update $\dot\theta = -g'$ and $g'$ from (5):

$$
\begin{aligned}
\frac{d\hat M}{dt} &= q \cdot \dot\theta = -\,q \cdot g' && \text{chain rule} \\
&= -\big[q \cdot \nabla J - \min(0,\ q \cdot \nabla J)\big] = -\max(0,\ q \cdot \nabla J) \le 0 && \text{substitute (5)} \\
\frac{dJ}{dt} &= -\,\nabla J \cdot g' = -\Big[\lVert \nabla J \rVert^2 - \frac{\min(0,\ q \cdot \nabla J)\,(q \cdot \nabla J)}{\lVert q \rVert^2}\Big] && \text{substitute (5)} \\
&\le -\Big[\lVert \nabla J \rVert^2 - \frac{(q \cdot \nabla J)^2}{\lVert q \rVert^2}\Big] \le 0 && \text{Cauchy–Schwarz}
\end{aligned} \tag{A.2}
$$

For any route $k$ with centred gradient feature $\tilde\phi_k = \nabla_\theta \log \pi_k$, when the constraint is active ($q \cdot \nabla J < 0$):

$$
\begin{aligned}
\frac{d \log \pi_k}{dt} &= \tilde\phi_k \cdot \dot\theta = -\,\tilde\phi_k \cdot \nabla J + \frac{q \cdot \nabla J}{\lVert q \rVert^2}\;\tilde\phi_k \cdot q && \text{substitute (5)} \\
\text{perfect weights:}\quad q &= \nabla_\theta \pi_D = \pi_D\,\tilde\phi_D && \omega = \text{indicator of the implicit route; } \nabla \pi = \pi\,\nabla \log \pi \\
\frac{d \log \pi_D}{dt} &= -\,\tilde\phi_D \cdot \nabla J + \frac{\pi_D\,\tilde\phi_D \cdot \nabla J}{\pi_D^2 \lVert \tilde\phi_D \rVert^2}\;\pi_D \lVert \tilde\phi_D \rVert^2 = 0 && \text{substitute}
\end{aligned} \tag{A.3}
$$

*Check:* in the toy model of §5, projection with perfect weights held the implicit route at ×1.00.

## Appendix B — the constrained RL optimum (eq. 6)

*Status:* rigorous. *Assumptions:* one free probability per response, so the optimum is over all distributions; the constraint level is the base value $\hat M_0$.

$$
\begin{aligned}
\text{maximise}\quad & \sum_y \pi(y)\,r(y) - \beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi^0(y)} \quad \text{subject to} \quad \sum_y \pi(y)\,\omega(y) \le \hat M_0,\ \ \sum_y \pi(y) = 1 && \text{the problem, per request} \\
0 &= r(y) - \beta\Big(\log \frac{\pi(y)}{\pi^0(y)} + 1\Big) - \mu\,\omega(y) - \nu && \text{stationarity, with multipliers } \mu \ge 0,\ \nu \\
\pi(y) &\propto \pi^0(y)\,\exp\!\Big(\frac{r(y) - \mu\,\omega(y)}{\beta}\Big) && \text{solve for } \pi;\ \nu \text{ sets the normalisation} \\
\frac{d}{d\mu}\,\mathbb{E}_{\pi_\mu}[\omega] &= -\frac{\operatorname{Var}_{\pi_\mu}(\omega)}{\beta} \le 0 && \text{derivative of a tilted mean}
\end{aligned} \tag{B.1}
$$

The objective is concave and the constraints linear, so these conditions identify the optimum. By the last line the estimated mass falls monotonically in $\mu$, so the smallest $\mu \ge 0$ meeting the constraint is unique; $\mu = 0$ if the unconstrained optimum already meets it. *Check:* in the toy model, the constrained run's harmless routes ended at ×2.88, against ×2.89 from (6) with the implicit route held at ×1.
