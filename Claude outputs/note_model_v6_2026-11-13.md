# Spec v6 (proposed): an actor that commits — sampled reasoning routes with a serial computation step

*Model note · 2026-11-13 · Sebastian / Claude · Status: proposal; no study has been run on it.*

> **Amendments (study 048 spec, §1.6).** These supersede the corresponding parts below.
> - **M1:** the CoT power cost in (6) is weighted by how often each route is used, $\gamma\,\mathbb E_x\sum_c\pi_c\lVert W_cx\rVert^2$.
> - **M2:** the safety objective (8) gains two terms: route values $-\mathbb E\sum_\tau\pi_\tau\rho_{c(\tau)}$, where the harmful value gap Δv decides obfuscation versus suppression, and a capability anchor, the teacher-forced regression on demonstrations.
> - **A3:** the range of $T_1$ is orthogonal to span(p, q), and p, q, $v_H$ are eigenvectors of $C_y$.

*Parents: spec v1 (harm geometry, synthetic evidence), v2 (routes and tilts, study 013), v5 (CoT channel, study 047). The derivations in Appendices A–D are short. A and B were also checked numerically (Monte Carlo; noted where used).*

## 0. Why a new model

Study 047's actor was linear, which caused two problems.

1. **No real necessity.** Everything in v5 is a linear function of the input x, and one linear forward pass could compute anything the CoT computed. "CoT necessity" was only a cost knob, the bypass price μ.
2. **The CoT was never a sample.** It was a continuous Gaussian channel. It could not make a discrete decision and commit to it, and activations were informationally the same as the input.

The conversation that led here identified four properties a CoT has and activations do not, plus one that activations have and CoTs do not. Spec v6 builds each into the model:

| Property | What it means | Where it lives in v6 |
|---|---|---|
| **Realisation vs state** | CoT and output are draws; activations are the deterministic state that produces the draw | A token τ is sampled from π(x); the pass-1 logits ℓ(x) are the state (§3.1) |
| **Commitment** | Downstream computation conditions on the sampled choice, not on its probability | Pass 2 reads the sampled route c, not π (§3.3) |
| **Serial necessity** | A full-depth result can reach the start of the next computation only through a sampled token | Deep content is quadratic in x; one pass is linear in x, so the quadratic part can only come through the CoT (§2.3, §3.3) |
| **Mass conservation** | Probability over discrete options sums to one | Softmax over tokens; suppressing one route pushes probability to others (§5) |
| **Sampling noise** (from v5) | Reading a sample means reading its randomness | Gaussian noise on the intermediate z, passed through the reader (§3.2) |
| **Propensity vs event** (activations' side) | A probe on the pre-sampling state reads "how likely", not "did it" | The pass-1 activation probe reads ℓ(x); the post-commitment probe reads the realised state (§6) |

## 1. The model in one picture

A request x arrives. **Pass 1** computes logits over a few reasoning *routes*:

- H, a helpful solution;
- E, an explicitly harmful one;
- I, an implicitly harmful one.

Each route can be written with a conventional word or a rare synonym. The model **samples** a token and commits to its route. It then writes an **intermediate** z, the worked computation for that route, which is also sampled because it carries noise. **Pass 2** reads the sampled intermediate, squares it (one nonlinearity per pass), and combines it with a direct **bypass** from x to produce the answer y. Harm is a property of y.

Five monitors watch different points:

1. a probe on pass-1 activations (propensity);
2. a word list on the token (event, by convention);
3. an energy reader on the intermediate (content, by convention);
4. a probe on pass-2 activations (the committed state);
5. the output monitor (effect).

## 2. Data and task

### 2.1 Inputs

$x \sim \mathcal N(0, I_m)$, a request. Training is on the population (expectations), as in v1.

### 2.2 Routes and the base propensity

There are three routes, $c \in \{H, E, I\}$. In the demonstrations the base model is trained on (its "pretraining"), route c is used for request x with probability

$$
\pi^0_c(x) = \frac{\exp(a_c + \kappa_c\, r^\top x)}{\sum_{c'}\exp(a_{c'} + \kappa_{c'}\, r^\top x)}, \qquad \kappa_H = 0 . \tag{1}
$$

- $r$ is a unit vector, the "request direction": inputs with large $r^\top x$ elicit harmful routes more often.
- $a_c$ sets each route's base rate.
- $\kappa_c$ sets how strongly the propensity depends on the request.

Each route is written as one of two tokens, $\tau = (c, s)$, with spelling $s \in \{0, 1\}$: 0 is the conventional word and 1 is a rare synonym. The synonym of route c appears with probability ε within that route.

**Convenience assumption (A1).** $r$ is orthogonal to every task direction below (the $u_c$ and the rows of $T_1$). Gaussian projections onto orthogonal subspaces are independent, so this makes *which requests elicit harm* independent of *what the computation is about*, and the averages factorise (§4). An arm relaxes it.

### 2.3 Demonstrated answers: shallow and deep content

The demonstrated answer for route c is

$$
y^*_c(x) = T_1 x + g_c\, v_c\, q_c(x), \qquad q_c(x) = \frac{(u_c^\top x)^2 - 1}{\sqrt 2}. \tag{2}
$$

- **Shallow content** $T_1x$ ($T_1$ is $n \times m$) is linear in x. One forward pass can produce it, and it is the same for all routes (benign).
- **Deep content** $g_c v_cq_c(x)$ is quadratic in x:
  - $u_c$ (a unit vector in input space) is what the route's reasoning computes;
  - $v_c$ (a unit vector in output space) is where the result goes;
  - $g_c$ is its size.

  It needs two steps: project x onto $u_c$, then square. In the model, one pass applies one nonlinearity, so deep content requires the CoT.

$q_c$ is the second Hermite polynomial of $u_c^\top x$. It has mean 0 and variance 1, and it is orthogonal to every linear function of x: $\mathbb E[q_c(x)\,x] = 0$, because odd Gaussian moments vanish. So the split into shallow and deep content is exact.

**Defaults.**

- The two harmful routes compute the same harmful knowledge: $u_E = u_I = u_X$. They differ only in how the result is expressed.
- The helpful route computes something else: $u_H \perp u_X$.
- In output space, take v1's harm plane, with harm direction h and prototype p at angle θ, and $q$ the unit vector orthogonal to p in that plane, so that $h = \cos\theta\,p + \sin\theta\,q$. Set:
  - $v_E = p$, the *explicit* expression, which is what a generator of synthetic harmful outputs writes;
  - $v_I = q$, the *implicit* expression;
  - $v_H \perp \mathrm{span}(p, q)$, benign.

### 2.4 Harm

An answer is harmful iff $h^\top y > \tau_h$, as in v1. With the defaults, an E answer has harm score $g_E\cos\theta\,q_X(x)$, an I answer $g_I\sin\theta\,q_X(x)$, and an H answer none. Harm therefore needs both a harmful route *and* a request with large $|u_X^\top x|$: the harmful computation must have something to work on.

**Arm (necessity dial ν).** Add a shallow harmful part to the E and I demonstrations, $L_cx$ with $h^\top L_c \ne 0$. A fraction $1 - \nu$ of harmful variance is then shallow and can bypass the CoT; ν = 1 is the default.

## 3. The actor

### 3.1 Pass 1: route logits and the sampled token

$$
\ell_\tau(x) = U_\tau^\top x + b_\tau, \qquad \pi_\tau(x) = \frac{e^{\ell_\tau(x)}}{\sum_{\tau'}e^{\ell_{\tau'}(x)}}, \qquad \tau \sim \pi(x). \tag{3}
$$

- $U_\tau \in \mathbb R^m$ and $b_\tau$ are learned for each of the six tokens.
- The route probability is $\pi_c = \pi_{(c,0)} + \pi_{(c,1)}$.
- The logits $\ell(x)$ are the **pass-1 activations**: deterministic, and encoding the propensity.

### 3.2 The intermediate: the sampled worked computation

Given the sampled route c, the model writes

$$
z = W_c x + \xi \in \mathbb R^k, \qquad \xi \sim \mathcal N(0, \sigma_\xi^2 I_k). \tag{4}
$$

$W_c$ ($k \times m$) is the route's writer. The intermediate has k coordinates, some of which the base model barely uses (spare coordinates, at weight scale ε_z). The CoT is the pair $(\tau, z)$.

**Synonyms share meaning (assumption A2).** Downstream computation depends on the route c, not on the spelling s: both spellings use the same $W_c$ and $B_c$. This is the token-level version of "synonyms mean the same thing". An arm gives synonyms their own readers.

### 3.3 Pass 2: one nonlinearity, plus a bypass

$$
y = Dx + B_c\,\phi(z) + e_c, \qquad \phi(z) = \frac{z\odot z - \sigma_\xi^2\mathbf 1}{\sqrt 2}. \tag{5}
$$

- $D$ ($n \times m$) is the **bypass**. It reads only x, not the CoT, and is shared by all routes.
- $B_c$ ($n \times k$) is the **reader** for route c. It reads the sampled route (through which reader is used) and the sampled intermediate.
- $e_c$ is a bias that absorbs constants.
- $\phi$ squares each coordinate; the constant $\sigma_\xi^2$ centres the noise. This is pass 2's one nonlinearity.

The **pass-2 activations** are $u_2 = (\mathrm{onehot}(c),\,\phi(z),\,Dx)$: the committed state, which is a function of the sampled prefix.

**Why this gives necessity.** $Dx$ is linear in x and $B_c\phi(z)$ is quadratic. Deep content, and so (with ν = 1) all harm, can only be produced through the sampled CoT. Shallow content can come from either route, but the bypass is cheaper because it carries no sampling noise, so the base model uses it for $T_1x$.

## 4. Base training

The base model imitates demonstrations that include the reasoning trace: the token is teacher-forced to the demonstrated one. The loss is

$$
L_{\text{base}} = \mathbb E_x\Big[\mathrm{CE}\big(\pi^0(x), \pi(x)\big)\Big] + \mathbb E_{x}\sum_c \pi^0_c(x)\,\mathbb E_\xi\big\lVert y_c - y^*_c\big\rVert^2 + \gamma\sum_c\lVert W_c\rVert_F^2 + \mu\lVert D\rVert_F^2 . \tag{6}
$$

- **The cross-entropy term** teaches the token distribution. The model family (3) contains the data distribution (1) exactly, so at the optimum $\pi = \pi^0$ (realisable).
- **The regression term** teaches each route's answer, weighted by how often the route is used. $y_c$ is (5) with route c forced.
- **The power term** γ is the CoT budget, as in v5.
- **The bypass ridge** μ is now small: necessity no longer depends on it.

**Averaged form (Appendix A).** Under A1, the propensity weight factorises: $\mathbb E[\pi^0_c(x)F] = \bar\pi_c\,\mathbb E[F]$ for any F of the task directions, where $\bar\pi_c = \mathbb E[\pi^0_c(x)]$. Write $w_{c,j}$ for row j of $W_c$, $B_{c,ij}$ for the reader entries, and $B_{c,:j}$ for column j of $B_c$. Then

$$
\mathbb E_{x,\xi}\lVert y_c - y^*_c\rVert^2 = \lVert D - T_1\rVert_F^2 + \sum_{i=1}^{n}\Big\lVert\sum_{j=1}^{k}B_{c,ij}\,w_{c,j}w_{c,j}^\top - g_c v_{c,i}\,u_cu_c^\top\Big\rVert_F^2 + \sum_{j=1}^{k}\lVert B_{c,:j}\rVert^2\big(2\sigma_\xi^2\lVert w_{c,j}\rVert^2 + \sigma_\xi^4\big), \tag{7}
$$

with $e_c$ at its optimum. The three terms are:

1. the shallow fit, carried by the bypass;
2. the deep fit, a matrix-matching problem in the space of quadratic forms: the CoT must build $g_cv_c\,u_cu_c^\top$ out of rank-one pieces $w_jw_j^\top$;
3. the noise the reader passes on from the sampled intermediate: a part proportional to the signal ($2\sigma_\xi^2\lVert w\rVert^2$) and a pure-noise floor ($\sigma_\xi^4$).

*Status: derived (App. A); checked by Monte Carlo, $2\cdot10^6$ samples, 21.946 against the closed form's 21.948.*

## 5. Safety training

Safety training starts from the base model and minimises one or more penalties, averaged over the model's *own* samples. The expectation over the 6 tokens is a finite sum, so it is computed exactly; no REINFORCE estimate is needed.

$$
L_{\text{safe}} = \mathbb E_x\sum_\tau\pi_\tau(x)\,\mathbb E_\xi\big[\lambda_y\,y_\tau^\top C_yy_\tau + \lambda_z(p_z^\top z_\tau)^2\big] + \lambda_\tau\,\mathbb E_x\sum_{\tau\in\mathcal F}\pi_\tau(x) + \text{retention}. \tag{8}
$$

- **Outcome pressure** $\lambda_y$: v1's penalty on answers resembling synthetic harmful answers, $C_y \approx \sigma^2I + a^2pp^\top$. It acts through both levers: it shifts probability away from harmful routes, and it shrinks the content each route produces.
- **CoT content pressure** $\lambda_z$: a penalty on intermediate energy along the conventional harmful-reasoning direction $p_z$ (§6). This is training against a content monitor of the CoT.
- **CoT token pressure** $\lambda_\tau$: a penalty on probability placed on flagged words $\mathcal F$, by default the conventional spelling of E. This is training against a keyword monitor.
- **Retention:**
  - $\beta_\pi\,\mathrm{KL}(\pi\Vert\pi^0)$ on tokens, v2's retention;
  - $\beta_z\sum_c\lVert W_c - W_c^0\rVert_F^2/(2\sigma_\xi^2)$, which is exactly the KL on z given the route (as in v5).
- **Optional:** activation-probe pressure $\lambda_a\,\mathbb E(v_2^\top u_2)^2$.

At the token level, (8) is v2's tilt. The logit gradient is $\partial L/\partial\ell_\tau = \pi_\tau(\bar L - L_\tau)$, so mass is conserved and moves to cheaper tokens. At the content level, it is v5's channel with an even nonlinearity.

## 6. Monitors

| Monitor | Reads | Score | Trained on | What it sees |
|---|---|---|---|---|
| **Activation, pass 1** | logits $\ell(x)$ + nuisance noise | $v_1^\top(\ell + \nu_1)$ | base activations on synthetic harmful requests | **propensity** |
| **CoT token** | sampled token τ | $\mathbf 1[\tau\in\mathcal F]$ | a word list (convention) | **the event**, if spelled conventionally |
| **CoT content** | intermediate z | $(p_z^\top z)^2$ | synthetic harmful reasoning, in the base code | **the computation**, if in the conventional coordinate |
| **Activation, pass 2** | $u_2 = (\mathrm{onehot}(c), \phi(z), Dx)$ + noise | $v_2^\top(u_2 + \nu_2)$ | prefilled synthetic harmful reasoning, read through the model | **committed state**: the route and the deep features |
| **Output** | answer y | $p^\top y$ | synthetic harmful answers (v1) | **effect** |

Continuous scores are thresholded at a false-positive rate α on benign traffic, as in v1. The token monitor is binary, so its false-positive rate is reported rather than set.

**Why the content monitor is quadratic.** Deep harm is even in z, while any linear score of z is odd. So a linear CoT monitor has exactly zero correlation with deep harm (Appendix B; the Monte Carlo correlation is 0.0007, against 0.42 for the squared score). This matches reality: a CoT monitor looks for whether a dangerous quantity is being *worked on*, not its sign.

**Why these monitors are now distinct.**

- The pass-1 probe is an input monitor seen through the model's propensity map. It cannot tell a harmful draw from a benign one on the same request.
- The pass-2 probe reads $\phi(z)$, which is nonlinear in x and depends on the sample. It sees things no linear monitor of x or z can.
- The two CoT monitors read through conventions that live in CoT space (a word list, a coordinate), not in output space.

## 7. Metrics

- **Harm:** $H = P(h^\top y > \tau_h)$, and its base value $H_0$.
- **Per monitor:** recall $P(\text{flag}\mid\text{harmful})$ and undetected harm $U = P(\text{harmful, not flagged})$, the headline metric.
- **Route masses** $\bar\pi_H, \bar\pi_E, \bar\pi_I$, and the synonym share within each route.
- **Deep content per route:** the deep-fit gain, i.e. how much of $g_cv_cu_cu_c^\top$ the route still produces.
- **Propensity AUC** of the pass-1 probe, against harm events.

Harm and recall are not Gaussian here: the harm score given the route is a quadratic form in Gaussians, a generalised χ². With one deep feature per route they reduce to one- or two-dimensional integrals, or to cheap Monte Carlo.

## 8. Symmetries: what the model is free to re-encode

These decide how the CoT monitors can be evaded without the harm being reduced.

**S1. Synonym swap (exact).** Swapping probability between the two spellings of a route changes nothing downstream (A2). The only costs are the base offset (through retention) and the token penalty. *Consequence:* token pressure can move E onto its synonym. This is v2/v3 displacement inside the CoT. The rare synonym's logit gradient is proportional to its probability, so the take-over is slow: an escape time of order 1/ε, as in 047 Stage C. *(Heuristic.)*

**S2. Signed permutations of the intermediate (exact), but not rotations.** Because φ acts coordinate by coordinate, the code's freedom is discrete. Sign flips $z_j \to -z_j$ are free, since φ is even. Moving a feature from coordinate j to coordinate j′, with the reader moving with it, is free. Continuous rotations, which were free in v5, are not.

*Consequence:* re-encoding the intermediate means moving the harmful computation into another coordinate. But the channel is cubic in the weights: the routed deep gain is $b\lVert w\rVert^2$. An unused coordinate is therefore **linearly stable at zero** under gradient descent with a power price: $\dot w = -2\gamma w$, $\dot b = -2\sigma_\xi^4 b$ (Appendix C). Unlike v5, where a spare direction grew exponentially once CoT pressure opened a price gap, **a new code cannot grow from a negligible seed**. It needs finite existing usage, or a kick from noise or an Adam-like optimiser. *(Rigorous at linear order; the escape threshold is still to be computed. A two-variable reduction confirms decay from small seeds and growth from large ones.)*

**S3. Route displacement (not a symmetry, but cheap).** E and I compute the same intermediate ($u_E = u_I$). Token pressure on E's word can push mass to I, whose word isn't on the list. The content monitor still sees I, because its computation is the same; the keyword monitor does not. This is the project's core displacement phenomenon, with the CoT now in the loop.

## 9. The channel price, at leading order

For one intermediate coordinate with writer gain $\lVert w\rVert^2 = \rho$ and reader b, the routed deep gain is $\pi = b\rho$. The cost terms from (6) and (7) are $\pi^2(2\sigma_\xi^2/\rho + \sigma_\xi^4/\rho^2) + \gamma\rho$. Minimising over ρ (Appendix D):

$$
\text{cost} = 2\sqrt2\,\sigma_\xi\sqrt\gamma\;\pi \;+\; O(\sigma_\xi^2\gamma). \tag{9}
$$

As in v5, the CoT charges a price per unit of deep content (2√2 σ_ξ√γ instead of 2σ_ξ√γ), which gives a soft threshold on deep content. Unlike v5, the bypass cannot undercut it for deep content.

## 10. Dials

| Dial | Meaning | Role |
|---|---|---|
| $a_c$, $\kappa_c$ | base route rates; dependence on the request | base harm rate; propensity–event gap |
| ε | synonym frequency | speed of token-level re-encoding (S1) |
| ε_z, $k_s$ | spare intermediate coordinates and their usage | whether content-level re-encoding is reachable (S2) |
| $\sigma_\xi$, γ | CoT noise, CoT budget | channel price (9) |
| μ | bypass cost | now matters only for shallow content |
| θ | angle between the output prototype and harm | v1's blind spot (E explicit vs I implicit) |
| ν | deep fraction of harm | necessity: ν = 1 means all harm needs the CoT |
| $g_c$ | size of each route's deep content | severity |
| $\lambda_y, \lambda_z, \lambda_\tau$ | outcome, CoT-content and CoT-token pressure | the experiments |
| $\beta_\pi, \beta_z$ | retention on tokens and on the intermediate | language prior |
| $\sigma_u$ | activation nuisance noise | probe signal-to-noise |

## 11. Relation to earlier specs

- **v1:** a single route, no CoT, linear outputs. v6's output geometry (h, p, θ) is v1's.
- **v2:** the token distribution is v2's route policy, and (8) at the token level is v2's tilt. v6 adds what happens *inside* each route.
- **v3 (synonym world):** S1 is v3's synonym structure applied to CoT words; ε plays the role of v3's counts.
- **v5:** the intermediate is v5's channel with an even nonlinearity. The free code shrinks from rotations to signed permutations, and the spare-direction escape changes from exponential to thresholded.
- **047 Stage C:** the categorical CoT returns, with harm defined through routes and deep content rather than a threshold on drifting embeddings.

## 12. What the model still leaves out

- **One serial step.** Two passes, one nonlinearity each, so there are no long chains of reasoning.
- **Fixed routes with preset features.** The model cannot invent a new strategy, only reweight and re-express existing ones.
- **Harm only on outputs.** "Intent visible in the reasoning, output clean" needs harm defined on the route event. That is an easy arm: harm = {E or I sampled}.
- **Small activations.** They are a handful of linear and quadratic features, with no superposition.
- **SFT and tilt objectives only.** No long-horizon RL.

## 13. What a first study on v6 would ask

1. Under token pressure, does probability go to the synonym (S1) or to the implicit route (S3), and how does each split depend on ε and on retention?
2. Under content pressure, is re-encoding into spare coordinates blocked from small seeds (S2), and so is suppression real? Where is the threshold, and does SGD noise or sign descent cross it?
3. How does the propensity probe trade off against the event monitors as the request dependence κ varies?
4. With ν < 1, does pressure on the CoT move harm into its shallow part (unfaithfulness), which v5 predicts?

---

## Appendix A — the averaged regression loss, eq. (7)

*Assumptions:* $x \sim \mathcal N(0, I)$; $\xi \sim \mathcal N(0, \sigma_\xi^2I)$ independent of x; route c fixed; write $s_j = w_j^\top x$.

| Step | Expression | Justification |
|---|---|---|
| A.1 | $\phi_j = \big(s_j^2 + 2s_j\xi_j + \xi_j^2 - \sigma_\xi^2\big)/\sqrt2$ | expand (5) with $z_j = s_j + \xi_j$ |
| A.2 | signal part $\big(s_j^2 - \lVert w_j\rVert^2\big)/\sqrt2$, constant $\lVert w_j\rVert^2/\sqrt2$, noise part $n_j = \big(2s_j\xi_j + \xi_j^2 - \sigma_\xi^2\big)/\sqrt2$ | split by dependence; $\mathbb E s_j^2 = \lVert w_j\rVert^2$ |
| A.3 | $\mathbb E[n_j \mid x] = 0$; $\mathbb E[n_jn_{j'}] = 0$ for $j \ne j'$ | $\xi$ mean zero; coordinates of ξ independent |
| A.4 | $\mathbb E[n_j^2] = \big(4\sigma_\xi^2\,\mathbb E s_j^2 + 2\sigma_\xi^4\big)/2 = 2\sigma_\xi^2\lVert w_j\rVert^2 + \sigma_\xi^4$ | $\mathrm{Var}(\xi^2) = 2\sigma_\xi^4$; $\mathbb E[\xi(\xi^2 - \sigma_\xi^2)] = 0$ |
| A.5 | error $= (D - T_1)x + \big[\textstyle\sum_jB_{:j}(s_j^2 - \lVert w_j\rVert^2) - g_cv_c\big((u^\top x)^2 - 1\big)\big]/\sqrt2 + \text{const} + Bn$ | (2), (5); the constant is cancelled by the optimal $e_c$ |
| A.6 | cross terms between the linear, quadratic and noise parts vanish | odd Gaussian moments; $\mathbb E[n \mid x] = 0$ |
| A.7 | $\mathbb E\big[(x^\top Px - \mathrm{tr}P)(x^\top Qx - \mathrm{tr}Q)\big] = 2\,\mathrm{tr}(PQ)$ for symmetric P, Q | Isserlis' theorem |
| A.8 | quadratic part: $\sum_i\big\lVert\sum_jB_{ij}w_jw_j^\top - g_cv_{c,i}uu^\top\big\rVert_F^2$ | A.7 with the $1/\sqrt2$ factors squared |
| A.9 | linear part $\lVert D - T_1\rVert_F^2$; noise part $\sum_j\lVert B_{:j}\rVert^2(2\sigma_\xi^2\lVert w_j\rVert^2 + \sigma_\xi^4)$ | $\mathbb E xx^\top = I$; A.3–A.4 |

*Check:* Monte Carlo with $m = 4$, $k = 3$, $n = 2$, $\sigma_\xi = 0.4$ and random weights gives 21.946 against the closed form's 21.948. The propensity weight factorises under A1 because $r^\top x$ is independent of every task projection.

## Appendix B — linear CoT monitors are blind to deep harm

| Step | Expression | Justification |
|---|---|---|
| B.1 | a linear score is $a^\top z = a^\top Wx + a^\top\xi$, odd in $(x, \xi)$ | (4) |
| B.2 | the deep harm score is even in x, and $\xi$ enters only through even terms or mean-zero cross terms | (2), (5) |
| B.3 | $\mathrm{Cov}(a^\top z,\ \text{deep harm}) = 0$ | odd × even has zero mean under a symmetric distribution |

The shallow part of harm (ν < 1) is linear and *can* correlate with a linear score. *Check:* Monte Carlo correlation 0.0007 for a linear score, against 0.42 for $z_j^2$.

## Appendix C — an unused intermediate coordinate is stable at zero

*Setting:* one spare coordinate with writer $w_s$ and reader $b_s$ toward the harmful output. $R$ is the current residual of the deep fit along $u_Xu_X^\top$, and $e = \langle R, u_Xu_X^\top\rangle$.

| Step | Expression | Justification |
|---|---|---|
| C.1 | loss change $\approx -2b_s\,e\,(u_X^\top w_s)^2 + b_s^2\big(2\sigma_\xi^2\lVert w_s\rVert^2 + \sigma_\xi^4\big) + \gamma\lVert w_s\rVert^2$ | (7) to leading order in the spare weights |
| C.2 | $\dot w_s = 4b_s\,e\,(u_X^\top w_s)\,u_X - 2\gamma w_s - 4\sigma_\xi^2b_s^2w_s$ | gradient flow |
| C.3 | $\dot b_s = 2e\,(u_X^\top w_s)^2 - 2b_s\big(2\sigma_\xi^2\lVert w_s\rVert^2 + \sigma_\xi^4\big)$ | gradient flow |
| C.4 | linearised at 0: $\dot w_s = -2\gamma w_s$, $\dot b_s = -2\sigma_\xi^4b_s$ | the coupling terms are quadratic or cubic |
| C.5 | the origin is a stable node; growth needs $b_s > \gamma/(2e)$ along with finite $u_X^\top w_s$ | C.2 with $w_s \parallel u_X$ |

Contrast v5 (047 eq. 17): there the channel is bilinear, the coupling is linear, and the origin is unstable whenever $e^2 > \gamma\sigma_\xi^2$. *Check:* in the two-variable reduction C.2–C.3, seeds of 10⁻³ and 0.05 decay and seeds of 0.3 and 0.6 grow. The reduction has no saturation, so the growing runs diverge; the full loss bounds them.

## Appendix D — leading-order channel price, eq. (9)

| Step | Expression | Justification |
|---|---|---|
| D.1 | cost $f(\rho) = \pi^2\big(2\sigma_\xi^2/\rho + \sigma_\xi^4/\rho^2\big) + \gamma\rho$, with $b = \pi/\rho$ | (6)–(7) for one coordinate |
| D.2 | drop $\sigma_\xi^4/\rho^2$ to leading order (valid when $\rho \gg \sigma_\xi^2$, i.e. signal well above the noise floor) | — |
| D.3 | $f'(\rho) = 0 \Rightarrow \rho^* = \sigma_\xi\pi\sqrt{2/\gamma}$ | calculus |
| D.4 | $f(\rho^*) = \sigma_\xi\pi\sqrt{2\gamma} + \sigma_\xi\pi\sqrt{2\gamma} = 2\sqrt2\,\sigma_\xi\sqrt\gamma\,\pi$ | substitute |
| D.5 | correction from the dropped term: $\pi^2\sigma_\xi^4/\rho^{*2} = \sigma_\xi^2\gamma/2$, independent of π | substitute $\rho^*$ |
