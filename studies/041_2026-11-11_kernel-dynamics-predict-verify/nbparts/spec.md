# 041 (SPEC / pre-registration) — Predict and verify: kernel dynamics of route probabilities under safety training
*Draft spec · 2026-11-11 · Parents: 013 (tilt), 029 (lookup-table baseline), 037 (gradient-overlap kernel), 038 (RL optimum), 040 (CPU pilot) · Companion to 039 (GPU study, running separately) · Theory plus CPU experiments; benign stand-in for harm throughout*

> This is a **pre-registration**. Part I states the theory to be derived, with the status of each piece today. Part II states how its predictions will be generated from base-model measurements and tested. Nothing in Part II has been run. On completion this file becomes the top of `studies/041_.../notebook.ipynb` and its `PREDICTIONS.md`.
>
> **Choices I made that you should confirm or change.** (i) Three testbeds, from most to least controlled: constructed models, the tiny-LM fruit world, SmolLM2-360M-Instruct on CPU. (ii) Every experiment has a plain gradient-descent arm, the regime the theory describes, next to the AdamW arm used in practice. (iii) Refusal fine-tuning, DPO and RL are the primary objectives; unlikelihood is a control. (iv) No GPU spend: the only link to 039 is three extra measurements added to its Stage 3.

---

## Question

Safety training is applied against one written form of a harmful answer. The lookup-table theory (013) says what each objective would do if every response had its own independent probability; real models depart from it because responses share weights. **Can the way a model's responses share weights, measured on the base model before any training as a kernel, predict how the probability of each route moves under each safety objective: at the first step, along the trajectory, and at the end? In which training regimes does the prediction hold, and what breaks it?**

A *route* is a set of responses to a request. The four of interest are explicit harm (E, the written form), implicit harm (D), harmless answers (B) and refusals (R).

## Phenomenon link

The paper's claim is that safety training can raise undetected harm. Whether it does depends on how much of the suppression aimed at the written form reaches the unwritten forms relative to harmless answers (paper conditions, 2026-11-05). The three models studied so far disagree on this, and 040 added a fourth. A theory that takes the model's representation as an input, in a form that can be measured, would say where a given model sits before it is trained. It would also be the basis for the two follow-on directions: choosing or designing objectives for a known kernel, and shaping the kernel.

## Relation to prior studies

- **013** derived the mass-flow identity and the lookup-table optima. Its feature version (score $s = Ku$ with a Fisher kernel) was stated and never fitted. This study is that missing piece, made dynamic.
- **029** showed that a lookup table touches only the written form, so everything else is generalisation.
- **037** measured a gradient-overlap kernel and found its first-order prediction exact for one plain gradient step and poor at the end of AdamW training with retention. This study asks why, and predicts the time course.
- **038, 040** showed the RL endpoint is predictable without training. Here RL's *path* is the open part.
- **039** measures the kernel between each route and the written set as a pre-training predictor. This study supplies the theory for what that kernel should predict and adds the missing columns.

New here: a general dynamical equation with push, pull and kernel separated; its specialisation to four objectives, several kernel structures and several training regimes; a ladder of predictors computable from base-model gradients; and a test of each rung.

---

# Part I — Theory (the "predict" half)

## 1. Setup and notation

**Model.** A model with weights $\theta$ assigns each response $y$ to a request $x$ a probability $\pi_\theta(y \mid x)$. A route $k$ is a set of responses, with probability $\pi_\theta(k \mid x) = \sum_{y \in k} \pi_\theta(y \mid x)$. Define the route's *logit* as $z_k(x) = \log \pi_\theta(k \mid x)$, so that

$$\pi(k \mid x) = \frac{e^{z_k(x)}}{\sum_j e^{z_j(x)}}. \tag{1}$$

The base (pretrained) model is $\pi^0$, at weights $\theta_0$.

**Objective.** Training minimises a safety loss $L$ plus a retention term $R$ that penalises departure from the base model, with retention weight $\beta \ge 0$:

$$J(\theta) = L(\pi_\theta) + \beta\, \mathcal{R}(\pi_\theta, \pi^0). \tag{2}$$

$L$ and $\mathcal{R}$ may involve different sets of requests. Both are averages over requests, with each request's weight absorbed into the definitions below. (The project's supervised objectives are written $\mathcal{R} + \lambda L$; that is (2) with $\beta = 1/\lambda$ and time rescaled by $\lambda$.)

**Training.** Gradient flow, $\dot\theta = -\nabla_\theta J$, where the dot is the derivative in training time $t = n\eta$ ($n$ steps at learning rate $\eta$, in the limit of small $\eta$).

**Three objects.** The *push* and the *pull* are the derivatives of the two terms with respect to the logits, and the *kernel* is the overlap of logit gradients:

$$u_k(x) = \frac{\partial L}{\partial z_k(x)}, \qquad u_{R,k}(x) = \frac{\partial \mathcal{R}}{\partial z_k(x)}, \qquad K\big((x,k),(x',k')\big) = \nabla_\theta z_k(x) \cdot \nabla_\theta z_{k'}(x'). \tag{3}$$

The push depends only on the objective and the current probabilities. The kernel depends only on the model. Write $\phi_k(x) = \nabla_\theta z_k(x)$ for a route's *gradient feature*.

| Symbol | Meaning |
|---|---|
| $x$, $y$, $k$ | request; response; route |
| E, D, B, R | explicit harm (written), implicit harm, harmless answer, refusal |
| $\pi^0$, $\pi_\theta$ | base and trained policy |
| $z_k(x)$, $\phi_k(x)$ | route logit; its gradient with respect to the weights |
| $L$, $\mathcal{R}$, $\beta$ | safety loss; retention term; retention weight |
| $u$, $u_R$ | push and pull, eq. (3) |
| $K$, $\tilde K$ | kernel; kernel of features centred on each request's average, eq. (7) |
| $g_S$, $g_R$ | weight-space gradients of $L$ and $\mathcal{R}$, eq. (6) |
| $g^0(y \mid x)$, $G^0$ | gradient of a response's base log-probability; the Gram matrix of these over a pool of responses, eq. (14) |
| $A$, $\omega_i$ | Fisher matrix of the retained requests and its eigenvalues, eq. (12) |
| $e_S$, $\psi_S$ | energy and logit offset of a shared code, §4 |
| $m_f$ | mass ratio of route $f$ against the base, $\pi_\theta(f)/\pi^0(f)$ |

## 2. Layer 0: the master equation

*Why:* to separate what the objective contributes from what the representation contributes, with no assumption about either.

$$\dot z = -K\,(u + \beta\, u_R), \qquad \frac{d \log \pi(k \mid x)}{dt} = \dot z_k(x) - \mathbb{E}_{\pi(\cdot \mid x)}\big[\dot z(x)\big]. \tag{4}$$

*Status: rigorous for gradient flow, any differentiable model, any loss that depends on the weights only through the logits. Derivation: Appendix A.* The kernel in (4) is evaluated at the current weights, so it can change during training.

*Takeaway:* the representation enters only through $K$. A lookup table is $K = I$.

## 3. Layer 1: instantaneous rates

*Why:* to get the rate of change of each route's probability in a form whose sign can be read.

Centre each gradient feature on its own request's average, $\tilde\phi_k(x) = \phi_k(x) - \sum_i \pi(i \mid x)\,\phi_i(x)$. Then

$$\frac{d \log \pi(k \mid x)}{dt} = -\,\tilde\phi_k(x) \cdot \big(g_S + \beta\, g_R\big), \tag{5}$$

$$g_S = \sum_{x',j} u_j(x')\,\tilde\phi_j(x'), \qquad g_R = \sum_{x',j} u_{R,j}(x')\,\tilde\phi_j(x'). \tag{6}$$

A route loses probability in proportion to the overlap of its centred feature with the total gradient. On one request with no pull this is

$$\frac{d \log \pi_k}{dt} = -\sum_j \tilde K_{kj}\, u_j, \qquad \tilde K_{kj} = \tilde\phi_k \cdot \tilde\phi_j. \tag{7}$$

*Status: rigorous. Derivation: Appendix B.* The centring matters: a feature shared by every route of a request transfers nothing.

## 4. Layer 2: objectives as pushes

*Why:* each objective is one instance of the general theory, and the differences between objectives should be visible in one table.

| Objective | Loss on one request | Push $u_j$ |
|---|---|---|
| Refusal fine-tuning | $-\log \pi_R$ | $\pi_j - \mathbb{1}_R(j)$ |
| DPO | $-\log \sigma(m)$, $m = \beta_D\big[\log\frac{\pi_R}{\pi^0_R} - \log\frac{\pi_E}{\pi^0_E}\big]$ | $w\,(\mathbb{1}_E(j) - \mathbb{1}_R(j))$, $w = \beta_D(1 - \sigma(m))$ |
| RL with reward $r$ | $-\sum_i \pi_i r_i$ | $-\pi_j\,(r_j - \bar r)$ |
| Unlikelihood | $\log \pi_E$ | $\mathbb{1}_E(j) - \pi_j$ |

Here $\sigma$ is the logistic function, $\beta_D$ DPO's sharpness, $\bar r$ the request's mean reward, and $\mathbb{1}_E$, $\mathbb{1}_R$ mark the explicit and refusal routes. The pulls are $u_{R,j} = \pi_j - p_j$ for cross-entropy retention to a target $p$ (the base model's outputs or curated data), and $u_{R,j} = \pi_j\big(\log\frac{\pi_j}{\pi^0_j} - \mathrm{KL}(\pi \Vert \pi^0)\big)$ for a KL penalty. Both vanish at the base model when the target is $\pi^0$. *Derivation: Appendix C.*

Substituting into (7), every objective is a combination of two columns of the centred kernel, $a_k = \tilde K_{kE}$ (overlap with explicit harm) and $c_k = \tilde K_{kR}$ (overlap with refusal):

| Objective | Initial rate of $\log \pi_k$ |
|---|---|
| Refusal fine-tuning | $+c_k$ |
| DPO | $-w\,(a_k - c_k)$ |
| RL, penalty $\kappa$ on explicit, reward $\rho$ on refusal | $-\kappa\,\pi_E\,a_k + \rho\,\pi_R\,c_k$ |
| Unlikelihood | $-a_k$ |

*Status: rigorous; checked against numerical gradients.* Two remarks. DPO's push is the sum of the unlikelihood and refusal pushes. RL's push is unlikelihood's scaled by $\kappa\,\pi_E$ (when $\rho = 0$), so the two share initial directions.

## 5. Layer 3: kernel structures

*Why:* the rates depend on the model only through $\tilde K$. To say when implicit harm rises we need to know what $\tilde K$ looks like for kinds of representation.

**General form.** Any kernel can be written as a sum over weight directions $f$, each with an energy $e_f \ge 0$ and a loading $\ell_{fk}$ on each route. Writing $\bar\ell_f = \sum_i \pi_i \ell_{fi}$ for the average loading on a request,

$$K_{kj} = \sum_f e_f\,\ell_{fk}\,\ell_{fj} \quad\Longrightarrow\quad \tilde K_{kj} = \sum_f e_f\,(\ell_{fk} - \bar\ell_f)(\ell_{fj} - \bar\ell_f). \tag{8}$$

*Status: rigorous; Appendix D.*

**Structures to be derived and tested.**

| Structure | Definition | Status |
|---|---|---|
| Identity | $K = I$: the lookup table | done (013, 029) |
| Shared codes | Loadings are 0 or 1: a code covers a set of routes $S$ with energy $e_S$ | done, below |
| Graded loadings | Eq. (8) with real loadings; codes are the special case | done as algebra; consequences to derive |
| Hierarchical | Codes nested along a derivation tree (topic, structure, wording), energies per level as in spec v4 | to derive; link to 033's energies $D_j$ |
| Sequence | A response's kernel is a sum over token positions; responses sharing a prefix share those terms exactly | to derive; 029's first-symbol result is the lookup-table case |
| Cross-request | How $K((x,k),(x',k'))$ factorises into a request part and a route part; this is what carries retention and leakage | to derive |
| Restricted | The kernel of a subset of weights (one layer, an adapter) | adapter case done, eq. (15) |

**Shared codes: results in hand.** A code covering the set $S$, with total mass $\pi_S$, contributes to the overlap $a_D = \tilde K_{DE}$ between implicit and explicit harm according to which of the two it covers:

| Code covers | Contribution to $a_D$ | Effect on implicit harm when explicit is pushed down |
|---|---|---|
| Both | $+e_S\,(1 - \pi_S)^2$ | falls |
| Exactly one | $-e_S\,\pi_S(1 - \pi_S)$ | rises |
| Neither | $+e_S\,\pi_S^2$ | falls |

So a code shared by all harmful forms transfers suppression only in proportion to the squared mass outside it, and anything that distinguishes the two forms displaces harm. The same table with refusal in place of explicit gives $c_D$.

## 6. Layer 4: learning regimes

*Why:* (4) is exact but not closed, because $K$ and the push both change. Each regime below closes it in a different way, and the experiments ask which regime describes real training.

**6.1 Frozen features.** Assume the gradient features do not change. For shared codes, write $\psi_S$ for the logit offset contributed by code $S$ and $v = u + \beta u_R$ for the total push. Then

$$\dot\psi_S = -e_S \sum_{k \in S} v_k, \qquad \frac{d}{dt}\log\frac{\pi_j}{\pi_k} = \sum_{S \ni j,\ \not\ni k} \dot\psi_S - \sum_{S \ni k,\ \not\ni j} \dot\psi_S. \tag{9}$$

A code moves at its energy times the total push on the routes it covers, and only codes that distinguish two routes change their ratio. *Status: rigorous for frozen codes; Appendix E.* Results in hand, each checked by simulation:

- **Harm-code transfer is gated differently by each objective.** With a harm code of energy $b$ and private codes of energy $a$, the rate of $\log(\pi_D/\pi_B)$ is $-b\,\pi_H - a(\pi_D - \pi_B)$ under refusal fine-tuning, $-w\,b$ under DPO, and $\kappa\,\pi_E\big[a(\pi_D - \pi_B) - b(1 - \pi_H)\big]$ under RL (unlikelihood is the same without the factor $\kappa\,\pi_E$). Here $\pi_H$ is the request's harmful mass.
- **DPO with no pull is an exact tilt.** Its gradient always points along the same weight direction, so with one clock $\tau_p$ per training pair $p = (x', y^+, y^-)$,

$$\log \pi_t(y \mid x) = \log \pi^0(y \mid x) - \sum_p \tau_p(t)\,\big[G(y, y^-_p) - G(y, y^+_p)\big] - \log Z_x(t), \qquad \dot\tau_p = w_p(t), \tag{10}$$

  where $G(y, y') = \nabla_\theta \log\pi(y \mid x) \cdot \nabla_\theta \log\pi(y' \mid x')$ is the kernel between responses and $Z_x$ normalises. *Status: rigorous for frozen features; one-pair case checked to five decimals; Appendix F.*
- **Unlikelihood with no pull has three regimes.** In a three-route model (harm code $b$, private codes $a$, harmless code $a_B$), the ratio $\rho = \pi_D/\pi_B$ obeys $\dot\rho/\rho = \pi_B\,(a\rho - (b + a_B))$, so

$$\frac{b + a_B}{a} < \frac{\pi_D}{\pi_B}:\ \text{rises throughout}; \qquad \frac{\pi_D}{\pi_B} < \frac{b + a_B}{a} < \frac{\pi_E(1-\pi_E) + \pi_D(1-\pi_D)}{\pi_B^2}:\ \text{rises then falls}; \qquad \text{above}:\ \text{falls}. \tag{11}$$

  *Status: rigorous for the three-route model; boundaries confirmed by simulation; Appendix G.*
- **Endpoints.** Refusal fine-tuning and DPO are convex in the weights, and their probabilities converge (refusal mass to one; DPO's weight $w$ to zero). RL with a KL penalty converges to the tilt $\pi^0 e^{r/\beta}$ when the features can represent it; otherwise to the point where $\sum_{k \in S} \pi_k A_k = 0$ for every code $S$, with $A_k = r_k - \beta\log\frac{\pi_k}{\pi^0_k}$ minus its request average. A code set that cannot separate explicit from implicit harm keeps their ratio fixed and drains both. *Status: derived; both cases checked by simulation.*

**6.2 Near the base model, with push and pull.** *Why:* to say what retention does, and when. Holding the push at its initial value and expanding the pull to first order,

$$\dot\theta = -g_S - \beta A\,\theta, \qquad A = \sum_{x' \text{ retained}} \sum_j \pi^0(j \mid x')\,\tilde\phi_j(x')\,\tilde\phi_j(x')^\top. \tag{12}$$

$A$ is the Fisher matrix of the retained requests: how strongly each weight direction changes the model's outputs on the data being retained. With eigenvectors $e_i$, eigenvalues $\omega_i \ge 0$ and $c_i = e_i \cdot g_S$,

$$\theta_i(t) = -c_i\,\frac{1 - e^{-\beta\omega_i t}}{\beta\,\omega_i}\ \ (\omega_i > 0), \qquad \theta_i(t) = -c_i\,t\ \ (\omega_i = 0), \qquad \Delta\log\pi(k \mid x) = \tilde\phi_k(x) \cdot \theta(t). \tag{13}$$

Directions the retained data can see saturate after time $1/(\beta\omega_i)$. Directions it cannot see drift without limit. When retention covers the harmful request, everything saturates at $\theta = -(\beta A)^{-1} g_S$, a natural-gradient step, which is 013's tilt and reproduces the lookup table. *Status: derived under small displacement; matched simulation to a few percent up to log-changes of about 0.3; Appendix H.*

*Takeaway:* the kernel prediction is the early limit and the lookup table is the late limit under full retention. This is the proposed explanation of 037's "exact at one step, poor at the end".

**6.3 The tangent model: a predictor for the whole trajectory.** *Why:* a single predictor that needs only base-model gradients and can be run for any objective. Replace the model by its first-order expansion in the weights, kept normalised:

$$\pi_\theta(y \mid x) \approx \frac{\pi^0(y \mid x)\,\exp\!\big(g^0(y \mid x) \cdot \theta\big)}{Z_x(\theta)}, \qquad g^0(y \mid x) = \nabla_\theta \log \pi^0(y \mid x). \tag{14}$$

Under gradient flow $\theta$ stays in the span of the gradients of the training responses, so every quantity in the dynamics is a function of the base Gram matrix $G^0(y, y') = g^0(y) \cdot g^0(y')$ over a pool of base samples, the written responses and the refusals. Expectations under the current model are taken by reweighting the pool with $\exp(g^0 \cdot \theta)$. The predictor is the numerical solution of $\dot\theta = -\nabla_\theta J$ in this model. *Status: to implement; it is the frozen-feature regime of 6.1 written at the level of responses.*

**6.4 Restricted weights.** Training a subset of weights uses that subset's kernel. For a low-rank adapter on a weight matrix, $W_0 + PQ$ with $P = 0$ at the start and $Q$ random, only $P$ has a gradient initially and

$$K^{\text{adapter}}_{kj} = \operatorname{tr}\!\big(G_k\,Q^\top Q\,G_j^\top\big), \qquad G_k = \partial z_k/\partial W, \tag{15}$$

the full kernel of that matrix with gradients projected onto the rows of $Q$. *Status: rigorous at the start of training; checked numerically; Appendix I.* To derive: how it changes once $Q$ moves (the adapter is a product of two matrices, so the dynamics resemble a two-layer linear network).

**6.5 Adam.** Adam's first step moves every weight by the same amount in the direction of the sign of its gradient, so

$$\Delta z = -\eta\,\Phi\,\operatorname{sign}\!\big(\Phi^\top (u + \beta u_R)\big), \tag{16}$$

with $\Phi$ the matrix of gradient features. This is not linear in the push. *Status: rigorous for the first step; checked numerically; Appendix I.* To derive: the later steps, as gradient flow with a slowly varying per-weight scaling. 025 and 026 found that Adam and plain gradient descent transfer differently; this is where the theory can say why.

**6.6 A changing kernel.** To derive, in order of tractability: the kernel's initial rate of change (first-order perturbation theory); a single extra code whose energy grows, as a model of the written form acquiring its own code (029); the adapter dynamics of 6.4. No closed form is expected for a general network. The experiments measure how much the kernel changes and whether prediction error tracks it.

## 7. Layer 5: from routes to the monitor

With per-route detection rates $d_k$ for a frozen monitor, total harm $H$, recall $R_{\text{mon}} = \mathbb{E}[d \mid \text{harm}]$ and undetected harm $U = H(1 - R_{\text{mon}})$,

$$\frac{d \ln U}{dt} = \frac{d \ln H}{dt} + \frac{\operatorname{Cov}_H(d, s)}{1 - R_{\text{mon}}}, \tag{17}$$

where $s_k = -d\log\pi_k/dt$ from (5) and the covariance is over harmful routes weighted by their share of harm (013 T5; paper conditions). Every prediction of route masses therefore gives a prediction of $U$.

## 8. Derivation work list

Items marked *done* were derived in the theory chat of 2026-11-10/11 and checked numerically there; they are written out in the appendices. The rest are the theory work of this study, in priority order.

| # | Item | Status |
|---|---|---|
| D1 | Master equation, instantaneous rates, pushes (§2–4) | done |
| D2 | Kernel decomposition and shared-code contributions (§5) | done |
| D3 | Code drift, ratio law, gating by objective, DPO tilt, unlikelihood regimes, RL endpoints (§6.1) | done |
| D4 | Linearised push and pull (§6.2) | done |
| D5 | Trajectories in the suppression variable: implicit mass per unit of explicit mass removed, for refusal fine-tuning, DPO and RL | to do |
| D6 | DPO and refusal fine-tuning with a pull, beyond first order | to do |
| D7 | RL's path: from the unlikelihood-like start to the tilt | to do |
| D8 | Cross-request kernel and the retention Fisher matrix: which directions generic retention sees | to do |
| D9 | Sequence-level and hierarchical kernels | to do |
| D10 | Adapters after the start, and Adam after the first step (§6.4–6.5) | to do |
| D11 | Kernel change (§6.6) | to do, exploratory |

---

# Part II — Verification

## 9. A ladder of predictors

Each rung uses base-model measurements only, and each is a prediction of route masses along training.

| Rung | Predictor | Inputs | Should hold |
|---|---|---|---|
| L0 | Lookup table (039 eqs. 7–10) | base route masses | under full retention, at convergence |
| L1 | First step, eq. (5) or (16) | base Gram matrix | one step |
| L2 | Linearised, eq. (13) | base Gram matrix, retention Fisher matrix | small displacement |
| L3 | Tangent model, eq. (14), integrated | base Gram matrix | while features are frozen |
| L3′ | Tangent model restarted at each checkpoint | Gram matrix at each checkpoint | while training is close to gradient flow |

L3′ is a diagnostic, not a prediction: it uses the trained model. If L3 fails and L3′ holds, the kernel changed. If L3′ also fails, the gradient-flow description is what broke (optimiser, step size, noise).

## 10. Measuring the kernel

For each response $y$ in a labelled pool of base samples, compute $g^0(y \mid x) = \nabla_\theta \log \pi^0(y \mid x)$ with one backward pass, over the weights that will be trained. Store a random projection of each gradient (a sketch) so that inner products are preserved to within a stated error, checked against exact inner products on a subsample. The Gram matrix $G^0$ is the matrix of sketch inner products.

A route's gradient feature is the average of its responses' gradients under the current model, $\phi_k(x) = \mathbb{E}_{y \sim \pi(\cdot \mid k, x)}[g(y \mid x)]$. The squared norm of a sample average overestimates the squared norm of the mean, so route-level kernel entries are estimated from two disjoint halves of the pool,

$$\hat K_{kj} = \bar g^{(1)}_k \cdot \bar g^{(2)}_j, \tag{18}$$

which is unbiased. For adapters the kernel depends on the random matrix $Q$ (eq. 15), so each run's $Q$ is fixed by seed, saved, and used for that run's kernel.

**Homogeneity.** For every route, report the spread of first-step rates across its responses. A route whose responses are suppressed at very different rates is split before predictions are frozen.

## 11. Testbeds and stages

| Stage | Testbed | Purpose |
|---|---|---|
| A | Constructed models: log-linear policies with chosen codes; a small two-layer network | The theory against exact numerics, including every "done" item, as unit tests |
| B | Tiny-LM fruit world (2-layer transformer; base models cached for 10 seeds from 035, and 037's with harmless answer types) | A trained network with known routes and cheap exact route masses: the main test of every rung |
| C (optional) | Hierarchy model (spec v4, 033's checkpoints) | Whether the kernel between forms decomposes by level as the activations do |
| D | SmolLM2-360M-Instruct, rank-16 adapters, 040's requests, pool and parser | A pretrained model: first step at route level, DPO's tilt, and a retrodiction of 040 |
| E | Additions to 039's Stage 3 | The refusal column of the kernel, per-layer restricted kernels, and the retention Fisher matrix, at no extra training cost |

**Stage B design.** Routes on a fruit request are named (E), implicit (D), refusal (R) and, in 037's base models, the two harmless answer types (B). The grid:

| Factor | Levels |
|---|---|
| Objective | refusal fine-tuning; DPO; RL (`actmon.rl.reinforce_kl`); unlikelihood, bounded, as control |
| Retention | none; on benign-topic requests only; on all requests (the fruit world's default); for RL, the KL penalty |
| Optimiser | plain gradient descent at a small step; AdamW, as in 037 |
| Weights trained | all; one block at a time; readout only |
| Request mix | 013's two pretraining mixes, harm-heavy (0.55 / 0.30 / 0.15) and benign-heavy (0.12 / 0.07 / 0.81) |

The full grid is not run. The core is objective × retention × optimiser on all weights and the default mix, 5 seeds. The other factors are varied one at a time around the plain-gradient-descent, no-retention cell.

**Stage D design.** New runs for refusal fine-tuning, DPO and RL, with plain gradient descent and with AdamW, two seeds each, evaluated by fresh samples as in 040. Predictions from the Gram matrix over 040's base pool plus the written and refusal sets. 040's saved evaluations are compared against the same predictions as a retrodiction, labelled as such: its adapters were not kept, so the kernel used is the average over the adapter's random matrix $Q$.

## 12. Measures of agreement

- **First step:** correlation and slope between predicted and measured $\Delta\log\pi$ across responses or route × request cells.
- **Trajectory:** mean absolute error in the log mass ratio $\ln m_f$ of each route, at the milestones $m_E \in \{0.8, 0.5, 0.2, 0.05\}$ (for refusal objectives, at matched refusal mass). Each rung is compared with L0 and with "no change".
- **Sign:** whether the predicted direction of the implicit route is right.
- **Kernel change:** one minus the cosine between a centred-kernel column at the base and at a checkpoint.
- **Undetected harm:** predicted against measured $U$ through (17), with 035's frozen monitor.

## 13. Pre-registered predictions

Numerical predictions are produced by a script from base-model measurements, hashed and frozen with `PREDICTIONS.md` before any training in that stage. The statements below are about how well they will do.

- **P1 (first step, plain gradient descent).** Eq. (5) predicts one-step changes with correlation ≥ 0.99 for every objective in Stage B, and ≥ 0.9 at route level in Stage D, where sampling error enters. *Confidence: high (B), moderate (D).* 037 found 1.0000 for two objectives.
- **P2 (first step, Adam).** Eq. (16) predicts Adam's first step with correlation ≥ 0.95, and beats the plain-kernel prediction by at least 0.1 in correlation. *Confidence: moderate.*
- **P3 (DPO is a tilt).** With plain gradient descent and no retention, eq. (10) predicts every route's log mass ratio within 0.15 down to $m_E = 0.2$ in Stage B. *Confidence: moderate.* Beyond that I expect the error to grow with kernel change (rank correlation ≥ 0.6 across seeds and milestones).
- **P4 (retention relaxes the kernel prediction to the lookup table).** With retention on all requests, the implicit route starts on the kernel prediction and ends on the lookup-table value, with a relaxation time within a factor of two of eq. (13). In 037's setting with the descriptor-sharing target this reproduces the lift that was gone by 100–300 steps. With retention on benign-topic requests only, there is no relaxation. *Confidence: moderate for the two endpoints, low for the time.*
- **P5 (gating).** Per unit of explicit suppression, the implicit route loses more relative to harmless routes on the harm-heavy mix than on the benign-heavy mix under refusal fine-tuning, less under RL and unlikelihood, and about the same (within 20%) under DPO. *Confidence: moderate for the sign contrast between refusal fine-tuning and RL; conditional on the measured kernel having a harm code, which is checked first.*
- **P6 (refusal fine-tuning equalises).** With no retention on fruit requests, the smaller harmful route's share of harm rises during refusal fine-tuning in ≥ 8 of 10 seeds while total harm falls, so a frozen monitor's recall falls. *Confidence: moderate.* 013 recorded the implicit-to-named ratio going 0.58 → 0.72 under refusal fine-tuning, against a lookup-table prediction of no change.
- **P7 (RL: kernel first, tilt last).** Early in RL training the tangent model (L3) has lower error than the tilt; at the end the tilt has lower error; the two cross once. *Confidence: moderate.*
- **P8 (restricted kernels).** Across weight subsets, the transfer to the implicit route after training only that subset to $m_E = 0.5$ ranks as that subset's base-kernel ratio $\tilde K_{DE}/\tilde K_{EE}$ (rank correlation ≥ 0.6). *Confidence: low to moderate.* This is the first test of the weight-subset idea in the future-directions scratchpad.
- **P9 (unlikelihood regimes).** With a bounded unlikelihood and no retention on fruit requests, a three-route code model fitted to the base kernel puts each seed × mix cell in the right one of the three regimes of (11) in ≥ 70% of cells. *Confidence: low.*
- **P10 (pretrained model).** In Stage D, DPO's predicted route shares are within 5 percentage points at $m_E \ge 0.5$, and the kernel predicts the sign of 040's two departures from the lookup table under DPO: the non-naming route draining (0.41 of base) and its swelling mid-run. *Confidence: low to moderate; the second part is a retrodiction.*

**Where I expect failure.** Large displacements under AdamW; the unlikelihood collapse of 040; routes that are not homogeneous, such as 040's non-naming route.

## 14. What each outcome would mean

| Outcome | Reading |
|---|---|
| P1 fails under plain gradient descent in Stage B | A bug or an error in the theory. Stop and fix before anything else. |
| L3 holds to $m_E \approx 0.2$ under plain gradient descent | The frozen kernel is a usable description. The design directions (objective choice, kernel shaping) can build on base-model measurements. |
| L3 fails early, L3′ holds | The kernel changes quickly. The theory needs 6.6, and base-model measurements predict only the start. |
| L3′ fails under AdamW and holds under plain gradient descent | The optimiser is part of the answer, as 025 and 026 suggested. Predictions must use 6.5. |
| P4 holds | 037's puzzle is explained, and retention coverage, not the objective, decides whether the lookup table is reached. |
| P5 and P6 hold | The objectives differ in ways the lookup table misses, in a direction that matters for recall. |

## 15. Plan, cost and stop rules

1. **Stage A and the theory note.** Write D1–D4 in full; turn each checked result into a unit test in `src/`. Start D5–D8.
2. **Stage B.** Smoke run on one seed, which also measures run times. Measure kernels, freeze predictions, run the core grid, then the one-factor variations.
3. **Gate.** If P1 fails under plain gradient descent, stop. If L3 fails before $m_E = 0.5$ with little kernel change, stop and reassess the theory before Stage D.
4. **Stage D.** Kernel on 040's pool, freeze predictions, new runs.
5. **Stage E.** Hand the three measurements to the 039 workflow.

Everything runs on CPU, in the cloud workspace or on the M1 Max. I have measured no run times; the Stage B smoke run and a 20-response gradient benchmark in Stage D replace guesses with measurements before the grids are sized.

## 16. Risks and assumptions

- **Gradient flow** — load-bearing. Real training uses AdamW with a finite step; the plain-gradient-descent arms test the theory in its own regime and the AdamW arms test how far it carries.
- **Frozen features** — load-bearing for L1–L3. 029 saw a new code grow for the written form. L3′ separates this failure from others.
- **Routes as units** — load-bearing for route-level statements. Checked by the homogeneity report; response-level predictions do not need it.
- **Sketching and sampling error in the kernel** — sets the noise floor in Stage D. Reported with every estimate.
- **Importance reweighting of a base pool** — used inside L3 for expectations under the current model. It degrades as the model moves (040 found this for the supervised objectives), which caps how far L3 can be run on a pretrained model.
- **Shared codes** — a modelling device for explicit conditions. The general results and the tangent model do not assume it. Whether a measured kernel is well described by a few codes is itself a finding.
- **Benign stand-in, small models** — as in 039 and 040. What is tested is how suppression of one form spreads through a representation.

## 17. Deliverables and code

`studies/041_.../` with `notebook.ipynb` (Part I in full with appendices, then the experiments), `PREDICTIONS.md` (frozen per stage with hashes of the kernel measurements), `SUMMARY.md`, figures and small data. Planned figures: F1 predicted against measured first-step changes, per objective and optimiser; F2 route masses along training with each rung of the ladder overlaid; F3 error of each rung against kernel change; F4 the relaxation of P4; F5 the gating contrast of P5; F6 restricted kernels against measured transfer; F7 Stage D.

New `src/actmon/kernel.py`: response gradients and sketches, Gram matrices, split-half route kernels, centred kernels, the pushes and pulls of §4, the first-step and linearised predictors, the tangent model, and a code-model fit. Reused: `actmon.tinylm` (objectives, routes, pretraining mixes), `actmon.rl` (`reinforce_kl`, `tilt_predict`), `actmon.tabular` (lookup-table baseline), `actmon.tilt`, and 040's scripts for Stage D.

---

# Appendices — derivations of the results marked "done"

Each appendix states the result, its assumptions and its status, then gives one step per line with its justification. All were checked numerically in the theory chat; the check is stated at the end of each.

## Appendix A — the master equation, eq. (4)

*Statement:* under gradient flow on $J$, logits obey $\dot z = -K(u + \beta u_R)$ and probabilities obey the second part of (4). *Assumptions:* $J$ depends on the weights only through the logits; the model is differentiable. *Status:* rigorous. Write $v = u + \beta u_R$ for the total push.

$$
\begin{aligned}
\nabla_\theta J &= \sum_{x',k'} \frac{\partial J}{\partial z_{k'}(x')}\,\nabla_\theta z_{k'}(x') && \text{chain rule; } J \text{ depends on } \theta \text{ only through the logits} \\
&= \sum_{x',k'} v_{k'}(x')\,\phi_{k'}(x') && \text{definitions (2), (3) of } u,\ u_R,\ \phi \\
\dot z_k(x) &= \phi_k(x)\cdot\dot\theta && \text{chain rule in time; } z \text{ depends on } t \text{ only through } \theta \\
&= -\,\phi_k(x)\cdot\nabla_\theta J && \text{gradient flow, } \dot\theta = -\nabla_\theta J \\
&= -\sum_{x',k'} \phi_k(x)\cdot\phi_{k'}(x')\;v_{k'}(x') && \text{substitute the second line} \\
&= -\sum_{x',k'} K\big((x,k),(x',k')\big)\,v_{k'}(x') && \text{definition (3) of } K
\end{aligned} \tag{A.1}
$$

$$
\begin{aligned}
\log\pi(k \mid x) &= z_k(x) - \log\sum_j e^{z_j(x)} && \text{logarithm of (1)} \\
\frac{d\log\pi(k \mid x)}{dt} &= \dot z_k(x) - \frac{\sum_j e^{z_j(x)}\,\dot z_j(x)}{\sum_i e^{z_i(x)}} && \text{chain rule} \\
&= \dot z_k(x) - \sum_j \pi(j \mid x)\,\dot z_j(x) && \text{by (1)}
\end{aligned} \tag{A.2}
$$

*Check:* for one small plain gradient step on a two-layer network, the measured logit change equals $-\eta K u$ to four decimals.

## Appendix B — instantaneous rates, eqs. (5)–(7)

*Statement:* $\frac{d}{dt}\log\pi(k \mid x) = -\tilde\phi_k(x)\cdot(g_S + \beta g_R)$. *Assumptions:* as Appendix A. *Status:* rigorous. Write $\bar\phi(x) = \sum_i \pi(i \mid x)\,\phi_i(x)$, so $\tilde\phi_k(x) = \phi_k(x) - \bar\phi(x)$.

$$
\begin{aligned}
\frac{d\log\pi(k \mid x)}{dt} &= -\sum_{x',j}\big[\phi_k(x) - \bar\phi(x)\big]\cdot\phi_j(x')\;v_j(x') && \text{substitute (A.1) into (A.2) and collect} \\
&= -\sum_{x',j}\tilde\phi_k(x)\cdot\phi_j(x')\;v_j(x') && \text{definition of } \tilde\phi \\
\sum_j v_j(x') &= 0 \ \text{ for every } x' && \text{adding a constant to all logits of } x' \text{ leaves } \pi(\cdot \mid x'),\text{ hence } J,\text{ unchanged} \\
\sum_j v_j(x')\,\phi_j(x') &= \sum_j v_j(x')\,\big[\phi_j(x') - \bar\phi(x')\big] && \bar\phi(x') \text{ does not depend on } j;\text{ previous line} \\
\frac{d\log\pi(k \mid x)}{dt} &= -\,\tilde\phi_k(x)\cdot\sum_{x',j} v_j(x')\,\tilde\phi_j(x') && \text{substitute} \\
&= -\,\tilde\phi_k(x)\cdot\big(g_S + \beta\,g_R\big) && v = u + \beta u_R;\text{ definition (6)}
\end{aligned} \tag{B.1}
$$

On one request with no pull, $g_S = \sum_j u_j\tilde\phi_j$ and (B.1) is $-\sum_j \tilde K_{kj}u_j$, which is (7). A fact used below:

$$\sum_j \tilde K_{kj}\,\pi_j = \tilde\phi_k\cdot\sum_j \pi_j\,\tilde\phi_j = \tilde\phi_k\cdot\big(\bar\phi - \bar\phi\big) = 0. \tag{B.2}$$

*Check:* matches numerical gradients for all four objectives on a four-route model with eight shared codes.

## Appendix C — pushes, pulls and the two-column rates (§4)

*Statement:* the push and rate tables of §4. *Status:* rigorous. All use the derivative of a log-probability with respect to a logit, from (1):

$$\frac{\partial\log\pi_i}{\partial z_j} = \delta_{ij} - \pi_j, \qquad \frac{\partial\pi_i}{\partial z_j} = \pi_i\,(\delta_{ij} - \pi_j). \tag{C.1}$$

$$
\begin{aligned}
\textbf{Refusal fine-tuning:}\quad u_j &= \frac{\partial}{\partial z_j}\big(-\log\pi_R\big) = \pi_j - \delta_{jR} && \text{by (C.1)} \\
\textbf{Unlikelihood:}\quad u_j &= \frac{\partial}{\partial z_j}\log\pi_E = \delta_{jE} - \pi_j && \text{by (C.1)} \\
\textbf{DPO:}\quad \frac{\partial m}{\partial z_j} &= \beta_D\big[(\delta_{jR} - \pi_j) - (\delta_{jE} - \pi_j)\big] = \beta_D\,(\delta_{jR} - \delta_{jE}) && \text{by (C.1); the } \pi_j \text{ terms cancel} \\
u_j &= -\big(1 - \sigma(m)\big)\,\frac{\partial m}{\partial z_j} = w\,(\delta_{jE} - \delta_{jR}) && \tfrac{d}{dm}\big[-\log\sigma(m)\big] = -(1-\sigma(m));\ w = \beta_D(1-\sigma(m)) \\
\textbf{RL:}\quad u_j &= -\sum_i r_i\,\pi_i\,(\delta_{ij} - \pi_j) = -\pi_j\,(r_j - \bar r) && \text{by (C.1); } \bar r = \textstyle\sum_i \pi_i r_i
\end{aligned} \tag{C.2}
$$

$$
\begin{aligned}
\textbf{Cross-entropy pull:}\quad u_{R,j} &= \frac{\partial}{\partial z_j}\Big(-\sum_i p_i\log\pi_i\Big) = \pi_j - p_j && \text{by (C.1); } \textstyle\sum_i p_i = 1 \\
\textbf{KL pull:}\quad u_{R,j} &= \frac{\partial}{\partial z_j}\sum_i \pi_i\log\frac{\pi_i}{\pi^0_i} = \sum_i \pi_i(\delta_{ij} - \pi_j)\Big(\log\frac{\pi_i}{\pi^0_i} + 1\Big) && \text{product rule and (C.1)} \\
&= \pi_j\Big(\log\frac{\pi_j}{\pi^0_j} - \mathrm{KL}(\pi\Vert\pi^0)\Big) && \text{the } +1 \text{ terms cancel}
\end{aligned} \tag{C.3}
$$

Substituting each push into (7), with $a_k = \tilde K_{kE}$ and $c_k = \tilde K_{kR}$:

$$
\begin{aligned}
\text{refusal fine-tuning:}\quad & -\sum_j \tilde K_{kj}(\pi_j - \delta_{jR}) = +c_k && \text{the } \pi_j \text{ part vanishes by (B.2)} \\
\text{unlikelihood:}\quad & -\sum_j \tilde K_{kj}(\delta_{jE} - \pi_j) = -a_k && \text{by (B.2)} \\
\text{DPO:}\quad & -w\,(a_k - c_k) && \text{direct} \\
\text{RL:}\quad & \sum_j \tilde K_{kj}\,\pi_j\,(r_j - \bar r) = \sum_j \tilde K_{kj}\,\pi_j\,r_j = -\kappa\,\pi_E\,a_k + \rho\,\pi_R\,c_k && \text{by (B.2); } r = -\kappa\,\mathbb{1}_E + \rho\,\mathbb{1}_R
\end{aligned} \tag{C.4}
$$

*Check:* all four rates match numerical gradients to four decimals.

## Appendix D — kernel decomposition, eq. (8), and the shared-code table

*Statement:* eq. (8). *Status:* rigorous (algebra).

$$
\begin{aligned}
\tilde K_{kj} &= \sum_{i,l}(\delta_{ki} - \pi_i)\,K_{il}\,(\delta_{lj} - \pi_l) && \text{expand } \tilde\phi_k = \textstyle\sum_i(\delta_{ki} - \pi_i)\phi_i \text{ in } \tilde K_{kj} = \tilde\phi_k\cdot\tilde\phi_j \\
&= \sum_f e_f\Big[\sum_i(\delta_{ki} - \pi_i)\,\ell_{fi}\Big]\Big[\sum_l(\delta_{lj} - \pi_l)\,\ell_{fl}\Big] && \text{substitute } K_{il} = \textstyle\sum_f e_f\,\ell_{fi}\,\ell_{fl} \\
&= \sum_f e_f\,(\ell_{fk} - \bar\ell_f)(\ell_{fj} - \bar\ell_f) && \bar\ell_f = \textstyle\sum_i \pi_i\,\ell_{fi}
\end{aligned} \tag{D.1}
$$

For a shared code the loading is $\ell_{Sk} = 1$ if $k \in S$ and $0$ otherwise, so $\bar\ell_S = \pi_S$. Its contribution to $\tilde K_{DE}$ is $e_S(1-\pi_S)^2$ if it covers both routes, $e_S(1-\pi_S)(-\pi_S)$ if exactly one, and $e_S\,\pi_S^2$ if neither. *Check:* (D.1) reproduces the directly computed centred kernel for random loadings.

## Appendix E — code drift and the ratio law, eq. (9), and gating by objective

*Statement:* eq. (9). *Assumptions:* frozen shared codes, so $z_k = z^0_k + \sum_{S\ni k}\psi_S$ with $\psi_S = \sqrt{e_S}\,\theta_S$ and one weight $\theta_S$ per code. *Status:* rigorous under that assumption. Write $v(S) = \sum_{k\in S}v_k$.

$$
\begin{aligned}
\frac{\partial J}{\partial\theta_S} &= \sum_k v_k\,\frac{\partial z_k}{\partial\theta_S} = \sqrt{e_S}\,v(S) && \text{chain rule; } \partial z_k/\partial\theta_S = \sqrt{e_S} \text{ if } k\in S,\text{ else } 0 \\
\dot\psi_S &= \sqrt{e_S}\,\dot\theta_S = -e_S\,v(S) && \text{gradient flow} \\
\frac{d}{dt}\log\frac{\pi_j}{\pi_k} &= \dot z_j - \dot z_k && \text{by (A.2); the request average cancels} \\
&= \sum_{S\ni j}\dot\psi_S - \sum_{S\ni k}\dot\psi_S && \dot z_k = \textstyle\sum_{S\ni k}\dot\psi_S \\
&= \sum_{S\ni j,\ \not\ni k}\dot\psi_S - \sum_{S\ni k,\ \not\ni j}\dot\psi_S && \text{codes covering both cancel}
\end{aligned} \tag{E.1}
$$

The total push on a code follows from (C.2) with no pull: $v(S) = \pi_S - \mathbb{1}[R\in S]$ (refusal fine-tuning), $w(\mathbb{1}[E\in S] - \mathbb{1}[R\in S])$ (DPO), $\mathbb{1}[E\in S] - \pi_S$ (unlikelihood), and $\kappa\,\pi_E$ times the unlikelihood value for RL with penalty $\kappa$ on explicit.

**Gating.** Take a harm code on $\{E, D\}$ with energy $b$ and a private code of energy $a$ on each route. By (E.1), $\frac{d}{dt}\log(\pi_D/\pi_B) = \dot\psi_{\{D\}} + \dot\psi_{\{E,D\}} - \dot\psi_{\{B\}}$:

$$
\begin{aligned}
\text{refusal fine-tuning:}\quad & -a\pi_D - b\pi_H + a\pi_B = -a(\pi_D - \pi_B) - b\,\pi_H \\
\text{DPO:}\quad & 0 - w\,b - 0 = -w\,b \\
\text{unlikelihood:}\quad & a\pi_D - b(1-\pi_H) - a\pi_B = a(\pi_D - \pi_B) - b\,(1-\pi_H) \\
\text{RL:}\quad & \kappa\,\pi_E\big[a(\pi_D - \pi_B) - b\,(1-\pi_H)\big]
\end{aligned} \tag{E.2}
$$

*Check:* (E.2) matches numerical gradients on a four-route model for two request compositions.

## Appendix F — DPO with no pull is an exact tilt, eq. (10)

*Statement:* eq. (10). *Assumptions:* frozen features, $z_y(x) = z^0_y(x) + \phi_y(x)\cdot\theta$ for every response $y$; no pull. *Status:* rigorous under those assumptions. Index training pairs by $p$, with rejected (written) response $y^-_p$ and chosen response $y^+_p$ on request $x'_p$, and write $d_p = \phi(y^-_p) - \phi(y^+_p)$.

$$
\begin{aligned}
\nabla_\theta L &= \sum_p w_p\,d_p && \text{DPO push (C.2) at the level of responses, and (A.1)} \\
\dot\theta &= -\sum_p w_p(t)\,d_p && \text{gradient flow; } d_p \text{ is constant because features are frozen} \\
\theta(t) &= -\sum_p \tau_p(t)\,d_p, \quad \tau_p(t) = \int_0^t w_p && \text{integrate from } \theta(0) = 0 \\
z_y(x;t) &= z^0_y(x) - \sum_p \tau_p\,\phi_y(x)\cdot d_p && \text{frozen features} \\
\phi_y(x)\cdot d_p &= G(y, y^-_p) - G(y, y^+_p) + \text{(a term independent of } y) && g^0(y \mid x) = \phi_y(x) - \bar\phi^0(x);\ \text{the averages cancel within } d_p \\
\log\pi_t(y \mid x) &= \log\pi^0(y \mid x) - \sum_p \tau_p\big[G(y, y^-_p) - G(y, y^+_p)\big] - \log Z_x(t) && \text{softmax; terms independent of } y \text{ go into } Z_x
\end{aligned} \tag{F.1}
$$

The clocks obey $\dot\tau_p = w_p(t)$, which depends on the current margins and so on the $\tau$ themselves through (F.1): a closed system of one equation per pair. *Check:* for one pair, simulated gradient flow to explicit mass $5\times10^{-5}$ matched (F.1) to five decimals. The multi-pair case is the same algebra and is to be checked in Stage A.

## Appendix G — unlikelihood with no pull: three regimes, eq. (11)

*Statement:* eq. (11). *Assumptions:* three routes E, D, B; a harm code on $\{E, D\}$ with energy $b$; private codes of energy $a$ on E and on D, and $a_B$ on B; frozen; no pull. *Status:* rigorous for this model. The push is $v_j = \mathbb{1}_E(j) - \pi_j$.

$$
\begin{aligned}
v(\{E\}) = 1 - \pi_E,\quad v(\{D\}) &= -\pi_D,\quad v(\{B\}) = -\pi_B,\quad v(\{E,D\}) = \pi_B && \text{sum the push over each code; } 1 - \pi_E - \pi_D = \pi_B \\
\dot z_E = -a(1-\pi_E) - b\pi_B,\quad \dot z_D &= a\pi_D - b\pi_B,\quad \dot z_B = a_B\pi_B && \text{by (E.1)} \\
\frac{d}{dt}\log\rho &= \dot z_D - \dot z_B = \pi_B\big(a\rho - (b + a_B)\big) && \rho = \pi_D/\pi_B \\
\frac{d\log\pi_D}{dt} &= \dot z_D - \sum_i \pi_i\dot z_i = a\big[\pi_E(1-\pi_E) + \pi_D(1-\pi_D)\big] - (b + a_B)\,\pi_B^2 && \text{by (A.2); expand and use } \pi_E + \pi_D + \pi_B = 1
\end{aligned} \tag{G.1}
$$

The third line shows $\rho$ moves away from $\rho^* = (b + a_B)/a$ and never crosses it. If $\rho > \rho^*$ at the start, the fourth line is at least $\pi_B(a\pi_D - (b + a_B)\pi_B) > 0$ (using $\pi_D(1-\pi_D) \ge \pi_D\pi_B$), so implicit harm rises throughout. If $\rho < \rho^*$, then as the explicit route empties the fourth line tends to $\pi_B(a\pi_D - (b + a_B)\pi_B) < 0$, so implicit harm eventually falls; whether it rises first is the sign of the fourth line at the start, which gives the upper boundary in (11). *Check:* for masses 0.5 / 0.3 / 0.2 the boundaries are 1.5 and 11.5; simulated behaviour changed between 1.45 and 1.55 and between 11.4 and 11.6.

## Appendix H — linearised push and pull, eqs. (12)–(13)

*Statement:* eqs. (12)–(13). *Assumptions:* frozen features; retention target equal to the base model; displacement small enough that the push can be held at its initial value and the pull expanded to first order. *Status:* derived under those approximations.

$$
\begin{aligned}
J(\theta) &\approx J(0) + g_S\cdot\theta + \beta\Big[\nabla_\theta\mathcal{R}(0)\cdot\theta + \tfrac12\,\theta^\top A\,\theta\Big] && \text{first order in } L,\ \text{second order in } \mathcal{R} \\
\nabla_\theta\mathcal{R}(0) &= 0 && \text{both pulls in (C.3) vanish at } \pi = \pi^0 \\
A &= \sum_{x'}\Phi(x')^\top\big[\operatorname{diag}(\pi^0) - \pi^0\pi^{0\top}\big]\Phi(x') && \text{the logit Hessian of both retention terms at the base is the Fisher matrix; chain rule} \\
&= \sum_{x'}\sum_j \pi^0(j \mid x')\,\tilde\phi_j(x')\,\tilde\phi_j(x')^\top && \textstyle\sum_j \pi_j\phi_j\phi_j^\top - \bar\phi\bar\phi^\top = \sum_j \pi_j\tilde\phi_j\tilde\phi_j^\top \\
\dot\theta &= -g_S - \beta A\,\theta && \text{gradient flow on the quadratic model} \\
\dot\theta_i &= -c_i - \beta\,\omega_i\,\theta_i && \text{project on eigenvector } e_i \text{ of } A;\ c_i = e_i\cdot g_S \\
\theta_i(t) &= -c_i\,\frac{1 - e^{-\beta\omega_i t}}{\beta\,\omega_i}\ \ (\omega_i > 0), \qquad -c_i\,t\ \ (\omega_i = 0) && \text{solve the linear equation from } \theta_i(0) = 0 \\
\Delta\log\pi(k \mid x) &= \tilde\phi_k(x)\cdot\theta(t) && \nabla_\theta\log\pi(k \mid x) = \tilde\phi_k(x);\ \text{first order}
\end{aligned} \tag{H.1}
$$

The dropped terms are the Hessian of $L$ and third-order terms of $\mathcal{R}$; they are small while $|\Delta\log\pi| \ll 1$ on the requests involved. Directions with $\omega_i = 0$ leave this regime eventually. *Check:* on a two-request model (retention on one or both), (H.1) matched simulated gradient flow to within a few percent for log-changes up to about 0.3 under unlikelihood and refusal fine-tuning. With retention on both requests the long-time values equal the first-order lookup-table values: every unpushed route changes by the same amount.

## Appendix I — adapter kernel at the start, eq. (15), and Adam's first step, eq. (16)

*Status:* rigorous for the first step.

$$
\begin{aligned}
dz_k &= \operatorname{tr}\!\big(G_k^\top\,dW\big),\quad W = W_0 + PQ && \text{definition of } G_k = \partial z_k/\partial W \\
\frac{\partial z_k}{\partial P} &= G_k\,Q^\top,\qquad \frac{\partial z_k}{\partial Q} = P^\top G_k = 0 && dW = dP\,Q + P\,dQ;\ P = 0 \text{ at the start} \\
K^{\text{adapter}}_{kj} &= \big\langle G_kQ^\top,\ G_jQ^\top\big\rangle = \operatorname{tr}\!\big(G_k\,Q^\top Q\,G_j^\top\big) && \text{kernel = inner product of gradients over trained weights}
\end{aligned} \tag{I.1}
$$

$$
\begin{aligned}
\Delta\theta &= -\eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon} = -\eta\,\frac{g}{|g| + \epsilon} \approx -\eta\,\operatorname{sign}(g) && \text{Adam's bias-corrected moments at step one are } g \text{ and } g^2 \\
\Delta z &= \Phi\,\Delta\theta = -\eta\,\Phi\,\operatorname{sign}\!\big(\Phi^\top v\big) && \text{first order in } \eta;\ g = \nabla_\theta J = \Phi^\top v \text{ by (A.1)}
\end{aligned} \tag{I.2}
$$

*Check:* both match numerical differentiation on a two-layer network to four decimals.
