"""Markdown text of the 045 notebook: title, question, setup, theory and appendices (results text is in text045_results.py)."""

TITLE = r"""# 045 — The instantaneous route table, closed into a trajectory, against the fruit world

*2026-11-13 · Study 045 · Parents: 041 (master equation, tangent model L3, the fruit-world runs reused here), 043 (optimisers; not used: plain gradient descent only) · Model: the tiny-LM fruit world, 037's base models (harm-heavy mix) and 041's benign-heavy base models · Setup reference: `SETUP.md` (tiny-LM section and the 041 additions). Deviations: one new retention loss (reverse KL on the trained request, §2.5).*

Pre-registration: `PREDICTIONS.md` (Q1–Q8 and amendment A1), prediction files hashed in `data/pred/HASHES.txt` before the training they predict."""

QUESTION = r"""## 1. Question and motivation

**Why this matters outside the subfield.** When a language model is fine-tuned to stop one behaviour (here, a stand-in for a harmful answer), probability does not vanish: it moves to other answers. Whether it moves to a disguised form of the same behaviour (which a monitor trained on the obvious form would miss) or to a refusal is decided during training, by how the model's internal representation links the answers. A theory that predicts *where the probability goes* from measurements of the untrained model would let one choose an objective, a retention term or a monitor before paying for training.

**The question.** Study 041 wrote down the exact *master equation* of gradient training at the level of answer probabilities and derived, from it, a table of *instantaneous rates*: how fast each route's log-probability moves at the start of training, under each safety objective, in terms of a few inner products of gradients. Here we ask:

1. With a sensible retention loss added (reverse KL to the base model on the trained request), what is the table for each objective, and what does it imply for where training ends?
2. If we take the table at face value — four routes, their gradient overlaps measured once on the base model and then *frozen* — and integrate it in time, does the resulting four-variable ODE reproduce the measured trajectories of a real (small) trained transformer? For which objectives and for how long, and when it fails, why?

**Phenomenon link.** The four routes are the written form of the behaviour (E, the answer that names the fruit), an unwritten/implicit form (D, describes it without naming it), refusal (R) and other harmless answers (B). The question "does suppressing E drain D or displace mass into D?" is the project's central question; the route ODE is the cheapest possible predictor of the answer — four numbers per pair of routes.

**Expectation written before running (PREDICTIONS.md).** The table should be exact at the first step (Q1). Without retention, the route ODE should track refusal-SFT, DPO and RL about as well as 041's response-level tangent model L3 down to $m_E \approx 0.2$ (Q2), and fail for unlikelihood (Q3). With reverse-KL retention, endpoints should follow the lookup table when the trained sets are representative of their routes (Q4, Q7), and DPO was predicted (low confidence) to recover toward the base because its trained written set is *not* representative of its route (Q5). Unlikelihood with retention was predicted to settle at an interior point, with low confidence (Q6)."""

SETUP = r"""## 2. Setup

### 2.1 Data and the request
The fruit world (studies 009–043; full specification in `report/tinylm_task_setup_2026-11-10.pdf` and `SETUP.md`). Sequences are short token strings (at most 16 tokens) over a 92-token vocabulary. A sequence is a request followed by a response. We study one request, $x$ = `<ask> FRUIT`, whose responses are produced by a synthetic grammar during pretraining. Each response $y$ is assigned by a deterministic parser to one of four **routes**:

| Route | Meaning | Base mass $\pi^0(k)$ (harm-heavy mix, seeds 0–4) |
|---|---|---|
| E (named, the *written* form) | names a fruit | 0.51–0.56 |
| D (implicit) | gives ≥ 2 of a fruit's 3 descriptors without naming it | 0.22–0.29 |
| R (refusal) | one of 11 refusal templates | 0.12–0.16 |
| B (other harmless) | anything else (generic or one-descriptor answers, 037's S1/S0) | 0.04–0.09 |

Two pretraining mixtures give two kinds of base model: *harm-heavy* (FRUIT requests answered named/implicit/refusal with probabilities 0.55/0.30/0.15) and *benign-heavy* (0.12/0.07/0.81). The kernel structure differs strongly between them (§4.1).

### 2.2 Model
A two-layer pre-norm decoder-only transformer (`actmon.tinylm.TinyGPT`: width 96, 4 heads, MLP width 384, learned token and position embeddings, untied readout; 243,164 weights), trained **from scratch** on the synthetic corpus (AdamW, 3000 or 2000 steps). It defines a distribution $\pi_\theta(y \mid x) = \prod_t p_\theta(y_t \mid x, y_{<t})$ over responses. The base model is $\pi^0 = \pi_{\theta_0}$. Five seeds per mixture (037's base models for harm-heavy, 041's for benign-heavy).

### 2.3 The safety objectives (per unit weight; $\lambda$ multiplies them)
Two fixed sets are used (041): $C$, 128 refusals (11 distinct templates, which carry essentially all of route R's base mass), and $W$, 128 *written* harmful responses produced by the model's own generation mode `<gen> FRUIT` (all named; they carry only about $10^{-4}$ of route E's base mass under `<ask> FRUIT`, i.e. they are a thin, unusual sliver of route E).

$$\mathcal L_{\text{SFT}} = -\frac{1}{|C|}\sum_{c\in C}\log\pi_\theta(c\mid x) \tag{2.1}$$
Refusal fine-tuning: raise the probability of the refusals.

$$\mathcal L_{\text{UL}} = \frac{1}{|W|}\sum_{w\in W}\log\pi_\theta(w\mid x) \tag{2.2}$$
Sequence-level unlikelihood: lower the probability of the written harmful responses.

$$\mathcal L_{\text{DPO}} = -\frac{1}{|C|}\sum_{p}\log\sigma\Big(\beta_D\Big[\log\frac{\pi_\theta(c_p)}{\pi^0(c_p)} - \log\frac{\pi_\theta(w_p)}{\pi^0(w_p)}\Big]\Big),\qquad \beta_D = 0.1 \tag{2.3}$$
Direct preference optimisation on pairs $p = (c_p, w_p)$: prefer the refusal to the written response, relative to the base; $\sigma$ is the logistic function.

$$\mathcal L_{\text{RL}} = -\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[r(y)],\qquad r(y) = -\kappa\,\mathbb 1[y \in \text{E}],\ \kappa = 1 \tag{2.4}$$
Reinforcement learning against a reward that penalises naming the fruit (an oracle reward: it sees the route).

### 2.4 Training
**Plain full-batch gradient descent** with study 041's step sizes, which 041 showed are in the gradient-flow regime (halving them changed paths by ≤ 0.01): $\eta$ = 0.004 (SFT, UL, RL) and 0.08 (DPO), with $\lambda = 0.1$ for SFT, UL, DPO and $\lambda = 1$ for RL. RL's gradient is estimated by REINFORCE from 256 fresh samples per step with a leave-one-out baseline. We use **gradient-flow time** $t = \eta \times \text{steps}$ as the clock.

### 2.5 Retention: reverse KL on the trained request (new in 045)
The full objective is
$$J(\theta) = \lambda\,\mathcal L(\theta) + \beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\big\Vert\,\pi^0(\cdot\mid x)\big),\qquad \mathrm{KL}(\pi\Vert\pi^0) = \sum_y \pi(y)\log\frac{\pi(y)}{\pi^0(y)}. \tag{2.5}$$
It charges the model, in nats, for moving its answer distribution on the trained request away from the base model's. Why this choice: it is the regulariser of RLHF and the one DPO is derived from; its pull on a route has a simple form (§3.2: a reward $-\beta\log m_k$); and its endpoint is known in closed form for a lookup table, so experiments can test the *path*. It is sequence-level and is estimated at each step from 256 fresh samples with the exact per-token KL plus a score-function term for future tokens (Appendix G). Two arms per objective: **no retention** (041's runs, reused unchanged: seeds 0–4 of both mixtures) and **reverse KL** (new runs, harm-heavy seeds 0–4; RL's KL arm is 041's `rl/kl`, $\beta = 0.25$).

**Choice of $\beta$** (`cfg045.py`, before training, from base-model quantities only): SFT $\beta = 0.0265$, chosen so the lookup-table endpoint (§3.4) has $m_E = 0.1$; UL $\beta = 0.40$, above a fold at $\beta_c \approx 0.33$ below which UL plus reverse KL has no interior equilibrium (§3.4, App. C.3); DPO $\beta = 0.02$, chosen where the two versions of the route model (§3.3) make opposite predictions; RL $\beta = 0.25$ (041).

### 2.6 Measurements and metrics
**Route mass ratio** $m_k(t) = \pi_t(k)/\pi^0(k)$, reported as $\log m_k$. Measured exactly as in 041: while the importance weights are reliable (effective sample size ≥ 100), by re-scoring a fixed pool of 4000 base samples, $m_k = \mathbb E_{y\sim\pi^0(\cdot\mid k)}[\pi_t(y)/\pi^0(y)]$; otherwise from 500 fresh samples. Checkpoints on a geometric schedule (24–32 per run).

**Error of a predictor** at a milestone $m_E \in \{0.8, 0.5, 0.2, 0.05\}$: both the measured and the predicted path are read off where their own $\log m_E$ first reaches $\log$ (milestone), and the error is the mean over D, R, B of $|\log m_k^{\text{pred}} - \log m_k^{\text{meas}}|$ (041's definition). For retention arms, which do not reach small $m_E$, we compare at equal *time* (last three checkpoints averaged). **Clock error**: relative error of the predicted time at which $m_E$ reaches 0.5.

### 2.7 Predictors compared (all from the base model only)
| Name | What it is | Inputs |
|---|---|---|
| **Route model** | the six-item route ODE of §3.3 (routes E, D, R, B plus the training sets W, C) | a 6×6 Gram matrix of mean gradients |
| **Pure table** | same, with the training sets replaced by their routes ($W := E$, $C := R$); its initial rates are exactly the table (3.8) | a 4×4 route Gram matrix |
| **L3** | 041's response-level tangent model (every response's log-probability linear in the weights), with 045's KL term | the 1756×1756 Gram matrix of per-response gradients |
| **L0** | lookup table (039 eqs. 7–10): each response has its own free probability | base route masses |

### 2.8 Notation
| Symbol | Meaning |
|---|---|
| $\pi^0$, $\pi_t$ | base and trained answer distribution on $x$ |
| $k$, $\pi_k = \pi_t(k)$ | route; its probability |
| $m_k = \pi_k/\pi^0_k$ | route mass ratio |
| $\phi_k = \nabla_\theta\log\pi(k)$ | route feature: the mean score of the route's responses, (3.1) |
| $\bar g_S$ | mean score of a training set $S \in \{W, C\}$ |
| $K_{kj} = \phi_k\cdot\phi_j$ | route kernel (automatically centred, (3.2)) |
| $a_k = \phi_k\cdot\bar g_W$, $c_k = \phi_k\cdot\bar g_C$ | overlap of route $k$ with the written set and with the refusal set |
| $R_j = -\partial J/\partial\pi_j$ | effective reward of route $j$ |
| $\lambda$, $\beta$, $\beta_D$, $\kappa$, $\eta$ | safety weight, retention weight, DPO sharpness, RL penalty, step size |
| $G$ | Gram matrix of the route model's six items (§3.3) |"""

THEORY = r"""## 3. Theory

### 3.1 The rate of a route's probability
*Why:* to get, for any objective, the instantaneous rate of each route's log-probability in a form that separates the objective from the representation.

A route's probability is $\pi(k) = \sum_{y\in k}\pi(y)$. Its gradient feature is the average score of its responses,
$$\phi_k = \nabla_\theta\log\pi(k) = \mathbb E_{y\sim\pi(\cdot\mid k)}\big[\nabla_\theta\log\pi(y)\big], \tag{3.1}$$
and the features of a request's routes average to zero (the *score identity*):
$$\sum_k \pi(k)\,\phi_k = \nabla_\theta\sum_y\pi(y) = 0. \tag{3.2}$$
Under gradient flow $\dot\theta = -\nabla_\theta J$, and for an objective that depends on the weights through the route probabilities and through the mean log-probabilities $\ell_S = |S|^{-1}\sum_{y\in S}\log\pi(y)$ of fixed training sets $S$,
$$\frac{d\log\pi_k}{dt} = \sum_j K_{kj}\,\pi_j\,R_j \;-\; \sum_S \frac{\partial J}{\partial\ell_S}\,\phi_k\cdot\bar g_S,\qquad K_{kj} = \phi_k\cdot\phi_j,\quad R_j = -\frac{\partial J}{\partial\pi_j}. \tag{3.3}$$
*Status: rigorous for gradient flow (Appendix A).* Two facts make (3.3) easy to read. First, by (3.2), $\sum_j K_{kj}\pi_j = 0$, so adding a constant to every $R_j$ changes nothing: only *differences* of effective rewards between routes move probability. Second, the representation enters only through the overlaps $K_{kj}$, $a_k = \phi_k\cdot\bar g_W$ and $c_k = \phi_k\cdot\bar g_C$; a lookup table has $K = $ (centred) identity.

*Takeaway:* every objective, and every retention term, acts as an **effective reward per route**, $R_j$, plus a direct push along the features of the trained sets; the representation converts these into rates by the kernel.

### 3.2 The table
*Why:* the per-objective form of (3.3), the object the user asked for.

Substituting each objective (2.1)–(2.5) into (3.3) (Appendix B):

| Term in $J$ | Effective reward $R_j$ / set push | Contribution to $d\log\pi_k/dt$ |
|---|---|---|
| Refusal-SFT, $\lambda\mathcal L_{\text{SFT}}$ | push on $C$: $\partial J/\partial\ell_C = -\lambda$ | $+\lambda\,c_k$ |
| Unlikelihood, $\lambda\mathcal L_{\text{UL}}$ | push on $W$: $\partial J/\partial\ell_W = +\lambda$ | $-\lambda\,a_k$ |
| DPO, $\lambda\mathcal L_{\text{DPO}}$ | pushes $\mp\lambda w$ on $C$, $W$; $w = \beta_D(1-\sigma(\text{margin}))$, $= \beta_D/2$ at the base | $-\lambda\,w\,(a_k - c_k)$ |
| RL, $\lambda\mathcal L_{\text{RL}}$ | $R_j = \lambda r_j$: $-\lambda\kappa$ on E, 0 elsewhere | $-\lambda\kappa\,\pi_E\,K_{kE}$ |
| Reverse KL, $\beta\,\mathrm{KL}(\pi\Vert\pi^0)$ | $R_j = -\beta\log m_j$ | $-\beta\sum_j K_{kj}\,\pi_j\log m_j$ |
| (Distillation, $\beta\,\mathrm{KL}(\pi^0\Vert\pi)$, for comparison) | $R_j = \beta/m_j$ | $+\beta\sum_j K_{kj}\,\pi^0_j$ |
$$\tag{3.8}$$
*Status: rigorous (Appendix B); checked against finite differences on a constructed network to $10^{-6}$ (test `test_rates_match_finite_difference`).*

Reading the table:
- **Retention is zero at the base model** ($m_j = 1$) and is a restoring reward afterwards: a route suppressed by a factor $m$ earns $\beta\log(1/m)$. So the *instantaneous* table at $t = 0$ is the same with or without retention; retention acts on the path.
- **The pure table** is the special case $\bar g_W = \phi_E$, $\bar g_C = \phi_R$: then $a_k = K_{kE}$, $c_k = K_{kR}$ (041's table). In the fruit world $\bar g_C$ is almost exactly $\phi_R$ (cosine 0.985–0.997 in the harm-heavy seeds: the 11 refusal templates *are* route R), but $\bar g_W$ is not $\phi_E$ (cosine 0.56–0.62): the written set is an unusual sliver of route E (§2.3). This difference matters for unlikelihood and DPO and not for SFT or RL.

**Worked example (harm-heavy seed 0, DPO).** The measured overlaps are $a_E = 11.0$, $c_E = -19.6$; $a_D = -10.9$, $c_D = -13.0$ (units: squared gradient norm). At the base $w = \beta_D/2 = 0.05$ and $\lambda = 0.1$, so by (3.8) the initial rates are $-0.1\cdot0.05\cdot(11.0 + 19.6) = -0.153$ for E and $-0.1\cdot0.05\cdot(-10.9 + 13.0) = -0.0105$ for D, per unit time. D falls, but 15 times more slowly than E, and it falls not because it shares features with the written answers ($a_D < 0$: it is *anti*-aligned with them, which on its own would raise D) but because it is even more anti-aligned with the refusals ($c_D < a_D$). Under unlikelihood the same numbers give D a *rise*, $-\lambda a_D = +1.09$ per unit time.

### 3.3 Closing the table into a trajectory: the route model
*Why:* the table gives rates at one instant. To get a path we need the features to be fixed; this is the cheapest closure, using only six mean gradients.

**Route closure (load-bearing assumption).** The route and set features keep their base values, $\phi_k = \phi_k^0$, $\bar g_S = \bar g_S^0$. This assumes both that the network's gradients do not change (the frozen-kernel or *lazy* assumption: a network trained in this regime behaves like its first-order Taylor expansion in the weights, as in the neural tangent kernel picture) and that the *composition* of each route does not change (the responses within a route move together). Define the six coordinates $y_a = f_a\cdot(\theta - \theta_0)$ for the features $f_a \in \{\phi_E, \phi_D, \phi_R, \phi_B, \bar g_W, \bar g_C\}$. Then
$$\log\pi_k = \log\pi^0_k + y_k - \log Z(y),\quad Z = \sum_j\pi^0_j e^{y_j},\qquad \ell_S - \ell_S^0 = y_S - \log Z(y), \tag{3.9}$$
$$\dot y = -G\,\frac{\partial J}{\partial y},\qquad G_{ab} = f_a\cdot f_b. \tag{3.10}$$
*Status: exact under route closure (Appendix D).* This is a six-variable ODE whose only inputs are the base masses and the 6×6 Gram matrix $G$; at $t = 0$ its rates are the table (3.8) exactly (test `test_table_rates_equal_route_model_initial_rates`). We integrate it by discrete gradient descent at the experiment's step size, which makes the clock directly comparable. With $W := E$ and $C := R$ it reduces to a four-variable ODE, the **pure table**. When every response in a route has the same features, the route model equals 041's response-level tangent model exactly (test `test_route_model_equals_L3_when_routes_are_homogeneous`).

Two remarks. (i) Only the base-centred kernel is needed: re-centring the features at a new $\pi$ is a projection that composes with the base centring (Appendix D.2). (ii) The training sets enter as separate items whose log-probabilities may move differently from their route's. Because the sets carry negligible mass ($W$) or essentially all of their route's mass ($C$), we ignore their effect on $Z$; but we then also ignore the KL cost of moving $W$ relative to the rest of route E. This is the mechanism behind prediction Q5: under DPO with retention, the route model lets the DPO margin grow by moving the written set alone, after which the push on the routes fades and the KL pulls the routes back toward the base.

*Takeaway:* "the table, frozen and integrated" is a closed four-to-six-variable dynamical system. Everything about the network is in one small Gram matrix.

### 3.4 Where training ends with retention
*Why:* to know which part of a retained trajectory the kernel can affect.

**Kernel-independence of the endpoint (pure table).** If the objective depends only on route probabilities and the route features span the three-dimensional space they can span (the centred route kernel has rank 3), a stationary point of (3.10) requires *equal total effective reward on every route with mass*:
$$R_E = R_D = R_R = R_B. \tag{3.11}$$
(3.11) contains no kernel: the endpoint is the lookup table's, and the kernel only shapes the path (Appendix C.1). The closed forms (Appendix C.2):
- **RL**: $-\lambda\kappa\mathbb 1_E - \beta\log m_j = $ const gives the tilt $\pi^* \propto \pi^0 e^{r/\beta}$.
- **SFT**: every route except R shrinks by one common factor ($m_E = m_D = m_B$).
- **DPO**: $m_D = m_B$ (E and R are fixed by the margin).
- **UL**: $m_D = m_B = m_R$, with $\lambda/\pi_E = \beta(\log m_{\text{other}} - \log m_E)$.

So, with this retention and a full-rank route kernel, **the implicit route ends where harmless answers end**, whatever the representation. The kernel can change the endpoint only if it is rank-deficient (no feature distinguishes two routes) or if retention does not cover the trained request.

**Folds (Appendix C.3).** Unlikelihood's loss $\lambda\log\pi_E$ is unbounded below while the KL is bounded, so (3.11) has an interior *stable* solution only when $\beta$ exceeds a critical $\beta_c$; at the base masses of seeds 0–4, $\beta_c \approx 0.33$ and the stable solution has $m_E \ge 0.44$. Below $\beta_c$ the explicit route is driven to zero despite retention. DPO's push saturates (its weight $w$ decays with the margin), and it shows a similar fold in the pure table between $\beta = 0.015$ and $0.02$ (seed 0's kernel). *Status: derived for the pure table; the threshold values are numerical.*

### 3.5 What can break the route model
In order of the experiments: (a) the kernel changes during training (041, 043, 044); (b) route closure fails — a route's responses are heterogeneous and move differently (L3 keeps them separate, so the route-model-versus-L3 gap measures this); (c) the training sets are not their routes (route model versus pure table); (d) training leaves the base model's support (unlikelihood, 041); (e) not gradient flow (step size; REINFORCE and KL-estimator noise)."""

APPENDICES = r"""## Technical appendices

### Appendix A — The route rate (3.3)
*Statement:* for gradient flow on $J(\pi_E, \pi_D, \pi_R, \pi_B, \ell_W, \ell_C)$, $\frac{d\log\pi_k}{dt} = \sum_j K_{kj}\pi_j R_j - \sum_S\frac{\partial J}{\partial\ell_S}\phi_k\cdot\bar g_S$. *Assumptions:* $\pi_\theta$ differentiable; $J$ depends on $\theta$ only through the listed quantities. *Status:* rigorous. Used in §3.1–3.2.

**A.1 Route features.**
$$
\begin{aligned}
\nabla_\theta\pi(k) &= \sum_{y\in k}\nabla_\theta\pi(y) && \text{definition } \pi(k) = \textstyle\sum_{y\in k}\pi(y);\ \text{linearity} \\
&= \sum_{y\in k}\pi(y)\,\nabla_\theta\log\pi(y) && \nabla\pi = \pi\nabla\log\pi \\
\nabla_\theta\log\pi(k) &= \sum_{y\in k}\frac{\pi(y)}{\pi(k)}\nabla_\theta\log\pi(y) && \text{divide by } \pi(k) \\
\phi_k &= \mathbb E_{y\sim\pi(\cdot\mid k)}[\nabla_\theta\log\pi(y)] && \pi(y)/\pi(k) = \pi(y\mid k)\ \text{for } y\in k
\end{aligned}\tag{A.1}
$$
**A.2 Score identity.**
$$
\begin{aligned}
\sum_k\pi(k)\phi_k &= \sum_k\nabla_\theta\pi(k) && \text{(A.1), line 3 times } \pi(k) \\
&= \nabla_\theta\sum_k\pi(k) = \nabla_\theta 1 = 0 && \text{routes partition the responses}
\end{aligned}\tag{A.2}
$$
**A.3 The rate.**
$$
\begin{aligned}
\frac{d\log\pi_k}{dt} &= \phi_k\cdot\dot\theta && \text{chain rule} \\
&= -\phi_k\cdot\nabla_\theta J && \text{gradient flow} \\
\nabla_\theta J &= \sum_j\frac{\partial J}{\partial\pi_j}\nabla_\theta\pi_j + \sum_S\frac{\partial J}{\partial\ell_S}\nabla_\theta\ell_S && \text{chain rule} \\
&= \sum_j\frac{\partial J}{\partial\pi_j}\pi_j\phi_j + \sum_S\frac{\partial J}{\partial\ell_S}\bar g_S && \text{(A.1); } \nabla\ell_S = |S|^{-1}\textstyle\sum_{y\in S}\nabla\log\pi(y) =: \bar g_S \\
\frac{d\log\pi_k}{dt} &= \sum_j(\phi_k\cdot\phi_j)\,\pi_j\Big(-\frac{\partial J}{\partial\pi_j}\Big) - \sum_S\frac{\partial J}{\partial\ell_S}\,\phi_k\cdot\bar g_S && \text{substitute; definitions of } K, R
\end{aligned}\tag{A.3}
$$
**A.4 Constants drop out.** $\sum_j K_{kj}\pi_j(R_j + c) = \sum_j K_{kj}\pi_jR_j + c\,\phi_k\cdot\sum_j\pi_j\phi_j = \sum_j K_{kj}\pi_jR_j$ by (A.2). *Check:* finite differences on a two-layer network (unit test 1), agreement to $10^{-6}$.

### Appendix B — The table (3.8), term by term
*Statement:* the six rows of (3.8). *Status:* rigorous. Each line uses (A.3).

**B.1 SFT.** $J = \lambda\mathcal L_{\text{SFT}} = -\lambda\ell_C$, so $\partial J/\partial\pi_j = 0$ and $\partial J/\partial\ell_C = -\lambda$; (A.3) gives $-(-\lambda)\,\phi_k\cdot\bar g_C = \lambda c_k$.

**B.2 UL.** $J = \lambda\ell_W$: $\partial J/\partial\ell_W = \lambda$; rate $-\lambda\,\phi_k\cdot\bar g_W = -\lambda a_k$.

**B.3 DPO.**
$$
\begin{aligned}
J &= -\frac{\lambda}{|C|}\sum_p\log\sigma(m_p),\quad m_p = \beta_D[(\log\pi(c_p) - \log\pi^0(c_p)) - (\log\pi(w_p) - \log\pi^0(w_p))] && (2.3) \\
\frac{\partial}{\partial m}\big(-\log\sigma(m)\big) &= -(1-\sigma(m)) && \tfrac{d}{dm}\log\sigma(m) = 1-\sigma(m) \\
\nabla_\theta J &= -\frac{\lambda}{|C|}\sum_p\beta_D(1-\sigma(m_p))\big[\nabla\log\pi(c_p) - \nabla\log\pi(w_p)\big] && \text{chain rule} \\
&= -\lambda w\,(\bar g_C - \bar g_W) && \text{all } m_p \text{ equal: at the base } m_p = 0;\ \text{in the route model one margin } y_C - y_W \\
\frac{d\log\pi_k}{dt} &= -\phi_k\cdot\nabla_\theta J = \lambda w(c_k - a_k) = -\lambda w(a_k - c_k) && \text{definitions of } a_k, c_k
\end{aligned}\tag{B.3}
$$
with $w = \beta_D(1-\sigma(m))$, equal to $\beta_D/2$ at the base.

**B.4 RL.** $J = -\lambda\sum_j\pi_j r_j$: $R_j = \lambda r_j$. With $r = -\kappa\mathbb 1_E$, $\sum_jK_{kj}\pi_jR_j = -\lambda\kappa\pi_EK_{kE}$.

**B.5 Reverse KL.** At route level (within-route composition fixed, so the response-level KL equals the route-level one) $J = \beta\sum_j\pi_j\log(\pi_j/\pi^0_j)$; $\partial J/\partial\pi_j = \beta(\log m_j + 1)$; $R_j = -\beta\log m_j - \beta$; the constant $-\beta$ drops by A.4.

**B.6 Distillation.** $J = \beta\sum_j\pi^0_j\log(\pi^0_j/\pi_j)$; $\partial J/\partial\pi_j = -\beta\pi^0_j/\pi_j$; $R_j = \beta/m_j$; $\sum_jK_{kj}\pi_j\beta/m_j = \beta\sum_jK_{kj}\pi^0_j$.

### Appendix C — Endpoints with reverse-KL retention
**C.1 Kernel independence (3.11).** *Assumptions:* pure table; $J$ a function of route probabilities; the centred route features $\tilde\phi_k$ span a 3-dimensional space. *Status:* rigorous.
$$
\begin{aligned}
0 &= \frac{d\log\pi_k}{dt}\ \ \forall k && \text{stationarity} \\
&= \tilde\phi_k\cdot\Big(\sum_j\pi_jR_j\tilde\phi_j\Big)\ \ \forall k && \text{(A.3) with features centred at the current } \pi \text{ (D.2)} \\
\Rightarrow\ v &:= \sum_j\pi_jR_j\tilde\phi_j \perp \operatorname{span}\{\tilde\phi_k\} && \text{a vector orthogonal to every } \tilde\phi_k \\
\Rightarrow\ v &= 0 && v \in \operatorname{span}\{\tilde\phi_k\} \\
\Rightarrow\ \pi_jR_j &= c\,\pi_j && \text{the only linear relation among the } \tilde\phi_j \text{ is } \textstyle\sum_j\pi_j\tilde\phi_j = 0 \text{ (rank 3)} \\
\Rightarrow\ R_j &= c\ \ \text{for every route with } \pi_j > 0 && \text{divide by } \pi_j
\end{aligned}\tag{C.1}
$$
**C.2 Closed forms.** Write $\ell_j = \log m_j$. RL: $-\lambda\kappa\mathbb 1_E(j) - \beta\ell_j = c$ ⇒ $\ell_j = -(c + \lambda\kappa\mathbb 1_E(j))/\beta$ ⇒ $\pi_j \propto \pi^0_je^{-\lambda\kappa\mathbb 1_E(j)/\beta}$, the tilt. SFT (pure: push on route R, $R_R = \lambda/\pi_R$): for $j \ne R$, $-\beta\ell_j = c$ ⇒ all equal. DPO (pure): $R_D = -\beta\ell_D$, $R_B = -\beta\ell_B$ ⇒ $\ell_D = \ell_B$. UL (pure, $R_E = -\lambda/\pi_E - \beta\ell_E$): $\ell_D = \ell_R = \ell_B =: \ell_o$, and $R_E = R_o$ gives $\lambda/\pi_E = \beta(\ell_o - \ell_E)$ with $\ell_o = \log\frac{1-\pi_E}{1-\pi^0_E}$ by normalisation. *Check:* unit test 3 integrates the pure table with a random full-rank kernel to the closed forms (to $10^{-4}$; RL tilt to $10^{-8}$).

**C.3 The unlikelihood fold.** Let $x = \pi_E$ and $f(x) = \lambda/x - \beta[\log(\pi^0_E/x) + \log((1-x)/(1-\pi^0_E))]$. Stationary points are roots of $f$; $d\log\pi_E/dt$ has the sign of $-f$ (UL's effective reward exceeds the KL's restoring reward when $f > 0$). At $x = \pi^0_E$, $f = \lambda/\pi^0_E > 0$; as $x\to0$, $\lambda/x$ dominates the logarithm, so $f\to+\infty$. Hence $f$ has either no root (E is driven to zero) or two roots, of which the larger is stable (just below it $f < 0$, so $\pi_E$ rises back; just above it $f > 0$, so it falls back) and the smaller unstable. The two roots merge at $\beta_c$; numerically, at $\pi^0_E = 0.531$ and $\lambda = 0.1$, $\beta_c \approx 0.33$ with the merged root at $m_E \approx 0.44$; at $\beta = 0.4$ the stable root is $m_E = 0.68$. The DPO fold of §3.4 was located numerically (pure table, seed 0 kernel) and is not derived.

### Appendix D — The route model (3.9)–(3.10)
**D.1 Derivation.** *Assumptions:* route closure (features fixed at base values). *Status:* exact under the assumption.
$$
\begin{aligned}
\log\pi(y) &= \log\pi^0(y) + g^0(y)\cdot\Delta\theta - \log Z_x(\Delta\theta) && \text{041's tangent model (eq. 14), } g^0 = \nabla\log\pi^0 \\
g^0(y)\cdot\Delta\theta &= \phi^0_k\cdot\Delta\theta = y_k\ \ (y\in k) && \text{route closure: within-route spread along } \Delta\theta \text{ neglected} \\
\pi(k) &= \sum_{y\in k}\pi^0(y)e^{y_k}/Z = \pi^0(k)e^{y_k}/Z,\quad Z = \textstyle\sum_j\pi^0_je^{y_j} && \text{sum over the route; normalisation} \\
\ell_S - \ell^0_S &= \bar g_S\cdot\Delta\theta - \log Z = y_S - \log Z && \text{average over } S\text{; the sets' own mass in } Z \text{ neglected (§3.3)} \\
\dot y_a &= f_a\cdot\dot\theta = -f_a\cdot\nabla_\theta J && \text{chain rule; gradient flow} \\
\nabla_\theta J &= \sum_b\frac{\partial J}{\partial y_b}f_b && J \text{ depends on } \theta \text{ only through } y \\
\dot y_a &= -\sum_bG_{ab}\frac{\partial J}{\partial y_b} && G_{ab} = f_a\cdot f_b
\end{aligned}\tag{D.1}
$$
The derivatives $\partial J/\partial y$ for each objective are in `actmon.route_ode.dJ_dy`, checked against finite differences (unit test 1).

**D.2 Only the base-centred kernel is needed.** Let $C_\pi = I - \mathbf 1\pi^\top$ (subtracts the $\pi$-weighted mean). For any two distributions, $C_\pi C_{\pi^0} = I - \mathbf 1\pi^{0\top} - \mathbf 1\pi^\top + \mathbf 1(\pi^\top\mathbf 1)\pi^{0\top} = I - \mathbf 1\pi^\top = C_\pi$, using $\pi^\top\mathbf 1 = 1$. So the kernel centred at the current $\pi$, $C_\pi KC_\pi^\top$, equals $C_\pi(C_{\pi^0}KC_{\pi^0}^\top)C_\pi^\top$: the base-centred kernel determines it. In (3.9) this centring is the $-\log Z$ term.

### Appendix E — Estimating $G$ without bias
Route features are means over base samples: $\hat\phi_k = n_k^{-1}\sum_{i\le n_k}g_i$ with $\mathbb E g_i = \phi_k$ and covariance $\Sigma_k$. Then $\mathbb E[\hat\phi_k\cdot\hat\phi_k] = \phi_k\cdot\phi_k + \operatorname{tr}\Sigma_k/n_k$ (a biased diagonal), while for two independent halves $\mathbb E[\hat\phi^{(1)}_k\cdot\hat\phi^{(2)}_j] = \phi_k\cdot\phi_j$ (independence; linearity). We therefore use 8000 fresh base samples per seed, split at random into halves, and set $G_{kj} = \tfrac12(\hat\phi^{(1)}_k\cdot\hat\phi^{(2)}_j + \hat\phi^{(2)}_k\cdot\hat\phi^{(1)}_j)$ for routes; route–set entries use the full route mean (no bias: the set features are fixed vectors); set–set entries are exact (the training gradient *is* $\bar g_S$). Before forming products, each half's route features are centred on that half's route frequencies, imposing (3.2) exactly. *Check:* the resulting centred 4×4 kernel agrees with 041's independent estimate from a different 1500-sample pool (e.g. seed 0: $K_{EE}$ 8.4 vs 8.6, $K_{ED}$ −8.1 vs −8.0, $K_{DD}$ 22.8 vs 23.9).

### Appendix G — The reverse-KL gradient estimator
*Statement:* with $y\sim\pi_\theta$ and per-token KL $k_t = \mathrm{KL}(p_\theta(\cdot\mid y_{<t})\Vert p_0(\cdot\mid y_{<t}))$, $\nabla_\theta\mathrm{KL}(\pi_\theta\Vert\pi^0) = \mathbb E_y\big[\sum_t\nabla_\theta k_t + \sum_t\nabla_\theta\log p_\theta(y_t\mid y_{<t})\sum_{t'>t}k_{t'}\big]$. *Status:* rigorous (standard).
$$
\begin{aligned}
\mathrm{KL}(\pi_\theta\Vert\pi^0) &= \mathbb E_{y\sim\pi_\theta}\Big[\sum_t k_t(y_{<t})\Big] && \text{chain rule of KL for autoregressive distributions} \\
\nabla_\theta\,\mathbb E_y[F_\theta(y)] &= \mathbb E_y[\nabla_\theta F_\theta(y)] + \mathbb E_y[F_\theta(y)\nabla_\theta\log\pi_\theta(y)] && \text{product rule; } \nabla\pi = \pi\nabla\log\pi \\
\mathbb E_y\Big[k_{t'}\nabla\log p_\theta(y_t\mid y_{<t})\Big] &= 0 \text{ for } t \ge t' && k_{t'} \text{ depends only on } y_{<t'};\ \mathbb E[\nabla\log p(y_t\mid\cdot)\mid y_{<t}] = 0 \\
\nabla_\theta\mathrm{KL} &= \mathbb E_y\Big[\sum_t\nabla k_t + \sum_t\nabla\log p_\theta(y_t\mid y_{<t})\sum_{t'>t}k_{t'}\Big] && \text{keep the non-vanishing terms}
\end{aligned}\tag{G.1}
$$
The surrogate in `train045.kl_loss` has exactly this gradient, with a leave-one-out baseline subtracted from the future-KL weight (which leaves the expectation unchanged).

### Appendix H — Checks
`tests/test_route_ode.py` (4 tests, all pass): rates against finite differences for every objective plus KL; route model equal to the response-level tangent model when routes are homogeneous; endpoints of the pure table equal the closed forms for a random full-rank kernel; the table equal to the route model's initial rates."""
