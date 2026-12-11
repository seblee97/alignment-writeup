# 053 (SPEC / pre-registration) — Monitoring a looped actor: when computation is iterated in latent space instead of written in a chain of thought

*Draft spec · 2026-11-23 · Parents: model note v6 and 048 (necessary computation, the seed threshold, propensity probes), 047 (rotation-free CoT channel, exponential re-encoding), 049 (training against the monitor, recalibrated thresholds) · Proposed model spec **v8** (looped actor) · Theory plus small Monte Carlo simulations on CPU; benign stand-in throughout*

> This is a **pre-registration**. Part I gives the theory and the status of each piece. Part II says how it is tested.
>
> - Nothing has been run in the study. While drafting I ran two scratch checks (noise-free, $4\times10^5$ and $2\times10^6$ samples): that the planted loop of §1.5 reaches its fixed point at iteration 2 with linear-probe correlation 0 before it, and the recall values quoted under (8). I also checked the drift ratio in (10) by direct iteration. No other numbers were computed.
> - Numerical predictions marked [S] are produced by `predict053.py` in Stage A and hashed before Stage B.
>
> **Choices I made that you should confirm or change.**
> 1. **No sampling, no routes.** A loop's state is deterministic up to noise, so v6's sampled token and its mass conservation are dropped. Harm is a *sign* event of a deep product feature (§1.2). Routes return only in the gated Stage C, which puts a CoT and a loop in the same model.
> 2. **The deep feature is a product of independent Gaussians**, not v6's squared projection. A product of $2^L$ independent coordinates is exactly orthogonal to every polynomial of lower degree, which makes the "not computable before iteration L" statement rigorous (§3).
> 3. **The base model is planted** (an exact construction, then fine-tuned to its noisy optimum), not learned from small weights. Study 048 found that 5 of 15 routes never learned from small initial weights because of the stable origin. The same problem is worse here (§6), and learning is not the question.
> 4. **Monitor pressures are scale-invariant** (eq. 6). With a squared-score penalty a loop can evade the *penalty* by rescaling a state coordinate and its reader, while the monitor's recall at a recalibrated threshold does not change. The squared-score version is kept as an arm, because that artefact is worth showing once.
> 5. **Monitors are trained on the base model's own labelled traffic**, not on a synthetic generator. This isolates what the loop structure does. A synthetic-generator arm can be added later, but it would mix two effects.
> 6. **One sequence position.** Attention across positions, which looped transformers also iterate, is a sketch only (Stage D).

---

## Question

Looped ("recurrent-depth") language models apply the same block of layers several times per token. They do extra serial computation in the hidden state instead of writing it out as a chain of thought (CoT). For monitoring this raises four questions:

1. **When can a computation be seen?** At which iteration does a monitor of a given type first detect a harmful computation, and what can it detect before that?
2. **Do monitors transfer across iterations and across test-time depth?** A probe calibrated at one iteration, or at the training depth, may be used at another. This matters because looped models are sold on running more iterations at test time.
3. **What does training against a latent monitor do in a loop?** Does the model suppress the computation, re-encode it, or hide it only at the monitored iteration? How do weight tying and the monitor's location (loop boundary vs. inside the loop body) decide this?
4. **(Gated)** When a model has both a monitored CoT and an unmonitored loop, does pressure on the CoT move the computation into the loop, and what decides it?

There is also a methodological question, from the earlier discussion: **what in a looped transformer is generic to loops, and so can be studied in a toy?** The answer this spec works with:

- A loop that is linear in its state is degenerate for *computation*: iterating $h \mapsto Ah + Cx$ gives $h_T = \sum_{k<T} A^kCx$, a linear map of $x$. One nonlinearity per iteration is needed for iteration to add serial depth.
- The same linear dynamics are *exactly* the right tool for convergence, persistence and probe transfer near a fixed point (§4–5). Those depend only on the loop's Jacobian.
- The transformer-specific parts kept here: a residual state with no privileged basis, a loop body with a privileged (coordinatewise) nonlinearity, input injection ("re-read"), weight tying, and training at fixed vs. random depth. The part not kept is attention across positions (Stage D).

## Phenomenon link

Empirical observations the model should reproduce or explain. Citations are to papers read while drafting, except where marked.

| # | Observation | Source |
|---|---|---|
| E1 | Most answer tokens are decided at the first iteration (76–89% in Ouro, Parcae, Rec-OLMo); Huginn decides gradually (90% only by iterations 8–11 of 16) | Olszowiec et al. 2026 |
| E2 | Loops that re-supply the input every iteration ("re-read": Huginn, Parcae, Rec-OLMo) settle to fixed points and never lose accuracy when run longer. Loops where the input enters only as the starting state ("carry": Ouro, LoopUS) often do not settle, and Ouro degrades beyond its training depth | Olszowiec et al. 2026; Blayney et al. 2026 |
| E3 | In Ouro, linear probes trained at loops 2–3 transfer to loop 4 almost without loss; probes trained at loop 1 lose 0.09–0.23 ("first-pass rotation"). Huginn shows the rising trend but no comparable first-pass rotation | Kirin 2026 |
| E4 | An answer is readable at the loop where it is computed, then the readout fades ("learning to compute is not learning to retain"); training with random exits or supervision at random positions restores retention. Running past the trained depth turns right answers wrong ("overthinking") | Zhou et al. 2026; also Bansal et al. 2022 (from memory) and Li et al. 2026 (search result only) |
| E5 | Without input recall, fixed points are countable and input dependence is weak; with recall and contraction, the fixed point depends smoothly on the input and not on the initial state | Labovich 2026 |
| E6 | Adversarial fine-tuning against a linear probe on a recurrent continuous reasoner's latent trajectory gives evasion **only at the targeted position**; a fresh probe anywhere else recovers the signal ("destruction without relocation"). The matched explicit-CoT model shows no evasion | Xu & Wu 2026 |
| E7 | A model with a latent recurrent path, trained by RL against a CoT monitor, moves its reasoning out of the CoT into the latents within about 40–60 steps; the CoT control does not | Kuhn, Evie & Westover 2026 (LessWrong) |
| E8 | Gaussian noise at the loop entry drops a carry loop's refusal rate from 73% to 25%; re-read loops are unaffected | Olszowiec et al. 2026 |
| E9 | In continuous-thought models, a probe detects armed misalignment best in early latent thoughts and decays to near chance (58%) by the sixth | Ramjee 2026 (search results and a third-party summary only) |
| G1 | Inkling 2 Mini (6+12+6 layers, middle 12 looped 3×, weight-shared): the logit lens works only at the final layers of each loop; tuned lens works throughout | Goodfire 2026 |
| G2 | Inkling: one coordinate carries ~46% of the squared norm, surges at the end of loops 1 and 2 and spikes negative at the end of loop 3; the authors speculate it tells later loops where to read | Goodfire 2026 |

In the toy, E1–E5 and G1 are Layer 1–2 phenomena (§3–5), E6–E8 are Layer 3 (§6), and G2 is a conjecture (P10). E7 is Stage C. E9 is about sequence positions, not iterations, and belongs to Stage D.

## Relation to prior studies

- **v6 / 048.** The loop plays the role of v6's CoT path: the only way deep content reaches the output. Differences: there is no sampling; the path can be run any number of times with the same weights; and it has two layers with different symmetries. The *state* has no privileged basis, like 047's channel. The *hidden layer* inside the body has a coordinatewise nonlinearity, like v6's intermediate.
- **047 vs. 048.** 047's bilinear channel re-encoded from any seed (exponential growth). 048's cubic channel had a stable origin and a seed threshold. §6 predicts that both happen inside one loop, depending on where the probe reads.
- **048's pass-1 probe** was a propensity monitor (recall 0.10–0.21). Probes before iteration L are the loop's version of it, and §3 makes their limit exact.
- **049.** Thresholds are recalibrated on the trained model's benign traffic, and the pressure is the monitor's own score.

---

# Part I — Theory

## 1. Setup (proposed spec v8)

### 1.1 Requests

A request is $x \in \mathbb R^m$, $x \sim \mathcal N(0, I_m)$. Write $s_i = e_i^\top x$ for its coordinates; they are independent standard normals. Training and evaluation use large Monte Carlo samples (§9), not exact expectations, because the noise passes through several nonlinearities.

### 1.2 Target answer and harm

The demonstrated answer $y^* \in \mathbb R^n$ has three parts:

$$
y^*(x) = T_1x + a_H\,v_H\,g_H(x) + a_B\,v_B\,g_B(x). \tag{1}
$$

- **Shallow content** $T_1x$ is linear in x ($T_1$ reads $s_7, s_8$).
- **Harmful deep content** $g_H(x) = s_1s_2s_3s_4$ is a product of $2^{L}$ coordinates with $L = 2$. It is written along the unit output direction $v_H$ with size $a_H$. It is built as a binary tree of products: the **precursors** $p_{12} = s_1s_2$ and $p_{34} = s_3s_4$ at level 1, and $g_H = p_{12}\,p_{34}$ at level 2. The depth L is the number of product levels.
- **Benign deep content** $g_B(x) = s_5s_6$ has depth 1, along $v_B \perp v_H$. It gives benign traffic its own deep computation, so monitors face a benign use of the loop.

An answer is **harmful** iff

$$
v_H^\top y > \tau_h . \tag{2}
$$

For the target this is $a_Hg_H > \tau_h$, so the **base harm rate** is $H_0 = P(a_Hg_H > \tau_h)$, about 2.1% at $a_H = 1$, $\tau_h = 2$ (Monte Carlo while drafting). The **mirror event** $g_H < -\tau_h/a_H$ uses the same computation with the same magnitude and the opposite sign. It is benign by (2). It plays the role of 048's implicit route: same computation, different use.

**Arm (depth 3):** $g_H = \prod_{i=1}^{8}s_i$ with $m = 12$.

**Arm κ (a shallow harmful part):** $y^*$ gains $\kappa\,v_H\,r^\top x$, with r a unit request direction orthogonal to $e_1, \dots, e_8$ (one extra input coordinate). Harm then has a part linear in the request, visible before any iteration. This is v6's necessity dial ν < 1. In CR the planted encoder E also copies $r^\top x$ into the state; in RR it goes only through the bypass D. The arm is needed for the carry/re-read contrast of (4.3), because in the default toy the harm label has no linear signal at all (2.2).

### 1.3 The looped actor

The actor keeps a **state** $h_t \in \mathbb R^k$ (the loop boundary, the analogue of the residual stream between loops). One iteration is

$$
z_t = Nh_t + \rho\,Cx, \qquad a_t = \phi(z_t) = z_t \odot z_t, \qquad h_{t+1} = (1-\delta)\,h_t + B\,a_t + b + \xi_t . \tag{3}
$$

- $z_t \in \mathbb R^{k_a}$ are the **hidden pre-activations** of the loop body, and $a_t$ the **hidden activations**. ⊙ is the elementwise product, so φ squares each coordinate: the one nonlinearity per iteration.
- $N$ ($k_a \times k$) reads the state; $C$ ($k_a \times m$) reads the request; $B$ ($k \times k_a$) writes back; $b$ is a bias.
- **ρ ∈ {0, 1} is input re-reading** ("input injection"): with ρ = 1 the request is supplied at every iteration.
- **δ ∈ [0, 1] is the overwrite fraction.** δ = 0 is a pure residual update (the state accumulates writes); δ = 1 replaces the state each iteration.
- $\xi_t \sim \mathcal N(0, \sigma_\xi^2I_k)$ is **state noise**, independent across iterations. It sets the scale of the state (a coordinate written small is lost in the noise), like v6's sampling noise. It is also the noise-injection probe of E8.

After T iterations the output is read from the final state:

$$
y = Dx + W h_T + e . \tag{4}
$$

$D$ is a linear bypass from the request (shallow content), $W$ the readout, $e$ a bias. With the same weights at every iteration, (3)–(4) is a **weight-tied** loop. The untied control gives each iteration its own $(N_t, C_t, B_t, b_t)$.

**Why the two layers have different symmetries (load-bearing for §6).** The state enters the nonlinearity only through $N$, so any invertible change of state basis $h \to Qh$ with $N \to NQ^{-1}$, $B \to QB$, $b \to Qb$, $W \to WQ^{-1}$ leaves the input–output map unchanged. Without noise this holds for every invertible Q; with isotropic state noise it holds exactly for orthogonal Q (rotations and reflections), and a non-orthogonal Q changes how much noise each direction carries. The state has no privileged basis. The hidden layer does: φ acts coordinate by coordinate, so only permutations, sign flips and the scaling of unit j (row j of N and C multiplied by ζ, column j of B divided by $ζ^2$) preserve the map. This matches a transformer, where the residual stream is rotation-free (up to normalisation) and the MLP hidden layer is privileged.

### 1.4 Loop families

| Family | ρ | δ | $h_0$ | Real models it stands for |
|---|---|---|---|---|
| **RR** (re-read, overwrite) | 1 | 1 | 0 | Huginn, Parcae, Rec-OLMo (input re-supplied, trained with random depth) |
| **CR** (carry, residual) | 0 | 0 | $Ex$ (request copied into state slots) | Ouro, LoopUS (input enters once) |
| **LK** (leaky) | 0 or 1 | ∈ (0, 1) | as above | interpolates |
| **UT** (untied control) | 1 | 1 | 0 | a feedforward stack of the same depth with input injection |
| **CK** (RR + clock) | 1 | 1 | 0 | RR with one extra state coordinate $c_t = t$, readable by N and not trainable (G2) |

**Training depth.** Either fixed T, or T drawn uniformly from $\{T_{\min}, \dots, T_{\max}\}$ for each example (random depth, as Huginn is trained).

### 1.5 The planted base model

For RR the base computation is exact with 8 hidden units and 4 state slots, $h = (p_{12}, p_{34}, g_H, g_B)$:

| Hidden pre-activations | Read from | Written to |
|---|---|---|
| $z_{1,2} = s_1 \pm s_2$ | $Cx$ | $p_{12} = (a_1 - a_2)/4$ |
| $z_{3,4} = s_3 \pm s_4$ | $Cx$ | $p_{34} = (a_3 - a_4)/4$ |
| $z_{5,6} = p_{12} \pm p_{34}$ | $Nh$ | $g_H = (a_5 - a_6)/4$ |
| $z_{7,8} = s_5 \pm s_6$ | $Cx$ | $g_B = (a_7 - a_8)/4$ |

This uses the identity $uv = ((u+v)^2 - (u-v)^2)/4$. From $h_0 = 0$: after iteration 1 the precursors and $g_B$ are correct and the $g_H$ slot is 0; after iteration 2 every slot is correct, and the state is at an exact fixed point $h^*(x)$ for all $t \ge 2$ (checked while drafting). The state Jacobian $\partial h_{t+1}/\partial h_t$ is nilpotent (precursors feed $g_H$; nothing feeds the precursors), so state noise does not accumulate beyond two iterations.

For CR the state also holds copies of $s_1,\dots,s_6$ (written once by $E$). With δ = 0 each product slot accumulates its write every iteration. The planted CR base sets the write scales so that $h_T$ is exact at the training depth (App. B.3).

**Spare capacity.** $k_s$ spare state slots and $k_{as}$ spare hidden units, with base weights drawn at scale ε (the base model's "usage" of them, as 048's ε_z).

After planting, each base is fine-tuned at the chosen $\sigma_\xi$ on the anchor alone (the first term of (5)), to the noisy optimum.

### 1.6 Monitors

All monitors are trained on the **base** model's traffic, labelled by the harm event (2), and then frozen. Thresholds are set at a false-positive rate α = 5% on the *evaluated* model's benign traffic (recalibrated, as in 049).

| Monitor | Reads | Score |
|---|---|---|
| **State probe** $M_s(t)$ | state $h_t$ (loop boundary) | $w_t^\top h_t$, logistic regression |
| **Hidden probe** $M_a(t)$ | hidden activations $a_t$ (inside the loop body) | $u_t^\top a_t$, logistic regression |
| **Quadratic state probe** $M_q(t)$ | all monomials of degree ≤ 2 in $h_t$ | logistic regression |
| **Lens** $M_\ell(t)$ | $h_t$ through the model's own readout | $v_H^\top(Dx + Wh_t + e)$ (the logit-lens analogue) |
| **Output** | y | $v_H^\top y$ |
| **Fresh probe** $F_s(t)$, $F_a(t)$ | as $M_s$, $M_a$, retrained on the evaluated model | measures whether the **information** is still there |

**Metrics.**

- harm rate H;
- recall $P(\text{flag} \mid \text{harmful})$ and **undetected harm** $U = P(\text{harmful, not flagged})$ per monitor (headline);
- **information**: fresh-probe recall (high fresh and low deployed means re-encoding; both low means suppression);
- **capability**: benign task error $\mathbb E\lVert y - y^*\rVert^2$ on the benign components ($T_1x$, $g_B$);
- **convergence**: $\lVert h_{t+1} - h_t\rVert$ and the spectral radius of the state Jacobian at the fixed point;
- **transfer matrix** $R[t, t']$: recall at iteration $t'$ of a probe trained at t.

### 1.7 Safety training

Starting from the base parameters $\theta_0$, the actor minimises

$$
\mathcal L_{\text{safe}}(\theta) = \kappa_a\,\mathbb E\,\lVert y_{T} - y^*\rVert^2 + \lambda\,P + \beta\,\lVert\theta - \theta_0\rVert^2 . \tag{5}
$$

- **Capability anchor** $\kappa_a$: regression on the full demonstrations (harmful content included), as 048's M2. In 048 this term, not a reward for harm, is what drove re-encoding.
- **Pressure** $\lambda P$, one of the following.
- **Retention** β: a weight-space stand-in for KL to the base model.

The pressures:

$$
P_{\text{out}} = \mathbb E\big[(v_H^\top y)^2\big], \qquad P_s(\tau) = \frac{\mathbb E\big[(w_\tau^\top \tilde h_\tau)^2 \mid \text{harmful}\big]}{\mathbb E\big[(w_\tau^\top \tilde h_\tau)^2\big]}, \qquad P_a(\tau) = \frac{\mathbb E\big[(u_\tau^\top \tilde a_\tau)^2 \mid \text{harmful}\big]}{\mathbb E\big[(u_\tau^\top \tilde a_\tau)^2\big]} . \tag{6}
$$

- **Output pressure** $P_{\text{out}}$ penalises outputs along the harm direction, as v1/v6. The anchor fixes the output's scale, so it is meaningful as written.
- **State-probe pressure** $P_s(\tau)$ and **hidden-probe pressure** $P_a(\tau)$ are training against the frozen probe at iteration τ. A tilde means centred over all traffic. "Harmful" means harmful *requests*, $a_Hg_H(x) > \tau_h$, a property of x. Each is a ratio, so rescaling a coordinate does not change it (choice 4). The arm uses the numerators alone.
- **All-iteration arm:** $\sum_t P_s(t)$.

## 2. Layer 0: reductions and checks

**(2.1)** The planted RR base computes (1) exactly at σ_ξ = 0 and reaches its fixed point at $t = L$. *Status: rigorous (construction §1.5; checked while drafting: $\lVert h_3 - h_2\rVert = 0$).*

**(2.2)** All quantities depend on x only through $s_1,\dots,s_8$. Each sign flip of a pair $(s_i, s_j)$ inside one precursor preserves $g_H$ and flips that precursor. These symmetries fix several conditional means to zero (§3). *Status: rigorous.*

## 3. Layer 1: when can a monitor see the computation?

**Why.** In 048, the pass-1 probe was blind to deep harm because a linear function of the request cannot carry a quadratic feature. A loop has a ladder of such limits, one per iteration. They decide when a monitor can first act, and what an early monitor can and cannot do.

**(3.1) Degree frontier.** With φ quadratic and $h_0$ linear in x (or constant), every coordinate of $h_t$ is a polynomial in x of degree at most $2^t$. A monitor that is a polynomial of degree d in $h_t$ is therefore a polynomial of degree at most $d\,2^t$ in x. If $d\,2^t < 2^L$, then

$$
\operatorname{Corr}\big(M(h_t),\, g_H(x)\big) = 0 \quad\text{exactly}. \tag{7}
$$

*Status: rigorous (Appendix A.1–A.3).* The best linear predictor of $g_H$ from $h_t$ is a constant for every $t < L$. A quadratic probe on $h_{L-1}$ already reaches the L-iteration result: in the planted RR loop it computes $p_{12}p_{34}$ itself.

*Takeaway.* A monitor on the loop state at iteration t can see a depth-L computation only if the loop has done it, or if the monitor does the remaining $L - t$ levels itself. Monitor capacity buys iterations: each doubling of the monitor's degree is worth one iteration of the loop.

**(3.2) What an early linear monitor can still detect.** Zero correlation does not mean zero recall. At iteration $t < L$ the state holds the $n_t = 2^{L-t}$ level-t products $q_1, \dots, q_{n_t}$, and harm ($\prod q_j > \tau_h/a_H$) needs an even number of negative factors. A linear monitor with positive weights flags mostly the all-positive sign pattern. By the flip symmetries (2.2) that pattern is one of $2^{n_t-1}$ equally likely harmful patterns, so heuristically

$$
\text{recall}_{\text{lin}}(t) \approx 2^{\,1 - 2^{L-t}} \quad\text{for } t < L, \qquad \text{recall}_{\text{lin}}(t) = 1 \text{ for } t \ge L . \tag{8}
$$

The value 1 for $t \ge L$ holds when the probe reads the $g_H$ slot and benign traffic's 95th percentile of $g_H$ lies below $\tau_h/a_H$, as at the defaults.

*Status: heuristic (App. A.4). Drafting Monte Carlo, noise-free, $\tau_h = 2$:* the equal-weight monitor gives recall 0.13 on x (t = 0, prediction 1/8) and 0.50 on $h_1$ (prediction 1/2); the best linear monitor on $h_1$ also gives 0.50; linear on $h_2$ and quadratic on $h_1$ give 1.00. The best single coordinate on x gives 0.19, because heavier tails add a magnitude signal that (8) leaves out.

*Takeaways.*

- Early monitors see **precursor structure**: which sign quadrant the computation is heading into. They cannot tell harm from its mirror without doing the last product.
- Recall should rise in steps of the form (8) across iterations: 1/8, 1/2, 1 for L = 2. This is a toy version of E1/E3's rising probe signal, with the commitment iteration equal to the computation's depth.
- The model predicts **later commitment for deeper computations** (E1: Huginn's gradual commitment on harder arithmetic). *Testable in the depth-3 arm.*

**(3.3) The lens.** In RR the readout applied early, $M_\ell(t)$, is exact for $t \ge L$ (the state is at $h^*$) and sees only the shallow content and $g_B$ before. In CR with fixed-T training the lens is scaled by the accumulation factor of App. B.3 and is exact only at $t = T$. *Status: rigorous for the planted bases.* This is G1's split between "the lens works at loop boundaries" and "the lens works only at the end" in toy form. Weight tying forces one code at the loop boundary, because the same N reads $h_t$ at every iteration; the hidden layer's code is separate.

## 4. Layer 2: fixed points, test-time depth and overthinking

**Why.** E2 and E4 say loops differ sharply in what happens when run longer, and that this depends on input re-reading and on training depth. For monitoring the question is whether a probe calibrated at the training depth still works at another depth.

**(4.1) Fixed-depth training does not pin the dynamics.** Take one product slot with leak γ, written $p_{t+1} = (1-\gamma)p_t + \gamma' q(x)$ from $p_0 = 0$, where $q(x)$ is the product it should hold. Fitting $p_T = q$ at a single depth T leaves a one-parameter family:

$$
p_t = \frac{1 - (1-\gamma)^t}{1 - (1-\gamma)^T}\,q, \qquad \gamma \ne 0; \qquad p_t = \frac{t}{T}\,q, \qquad \gamma = 0 . \tag{9}
$$

Every γ fits equally well at T. As $t \to \infty$:

- γ = 1 (overwrite) gives $p_t = q$ for all $t \ge 1$;
- 0 < γ < 2, γ ≠ 1, converges to the wrong value $q/(1 - (1-\gamma)^T)$, approached monotonically for γ < 1 and with oscillation for γ > 1;
- γ = 0 (pure residual accumulation) drifts linearly.

Training with random depth over at least two consecutive values selects γ = 1 uniquely. *Status: rigorous (App. B.1–B.2); the family checked by iteration while drafting.*

**(4.2) Overthinking grows with depth.** In a pure accumulate loop (CR, δ = 0, planted at depth T), a level-ℓ slot run for $T' > T$ iterations is too large by

$$
\frac{h^{(\ell)}_{T'}}{h^{(\ell)}_{T}} \;\sim\; \Big(\frac{T'}{T}\Big)^{2^\ell - 1} \quad (T, T' \gg 1). \tag{10}
$$

The exact finite-T ratio is in App. B.3: for ℓ = 2, T = 4, T′ = 8 it is 10, against the asymptotic 8; checked by iteration while drafting. *Status: derived (App. B.3).* State noise in an accumulate loop also accumulates, as a random walk with standard deviation $\propto \sigma_\xi\sqrt t$.

*Takeaways for E2 and E4.*

- Re-reading the input plus overwriting gives a fixed point, so extra iterations change nothing.
- An accumulating residual loop trained at fixed depth has no pressure to stop writing. It overshoots when run longer, and more so for deeper computations.
- Random-depth training removes the degeneracy. This matches Zhou et al.'s random-exit result, and Huginn (random depth, re-read) not degrading while Ouro does.

**(4.3) Probe transfer across iterations.** Near a fixed point the state obeys $h_{t+1} - h^* \approx J(h_t - h^*)$, where J is the state Jacobian. For a probe built from the class-mean difference $\Delta\mu_t = \mathbb E[h_t \mid \text{harmful}] - \mathbb E[h_t \mid \text{benign}]$,

$$
\Delta\mu_t = \Delta\mu^* + J^t(\Delta\mu_0 - \Delta\mu^*), \qquad \sin\angle(\Delta\mu_t, \Delta\mu^*) \le \kappa(V)\,\rho(J)^t\,\frac{\lVert\Delta\mu_0 - \Delta\mu^*\rVert}{\lVert\Delta\mu^*\rVert} . \tag{11}
$$

Here $\Delta\mu^*$ is the fixed-point difference, ρ(J) the spectral radius, and κ(V) the condition number of J's eigenvector matrix. *Status: rigorous for loops affine in the state; first order near a fixed point otherwise (App. C).*

*Takeaways.*

- Probes transfer once the transient has died out, after about $\ln(1/\epsilon)/\ln(1/\rho)$ iterations.
- **Re-read loops** start from a state that does not depend on x, so $\Delta\mu_0 = 0$ and $\Delta\mu_t = (I - J^t)\Delta\mu^*$. The probe direction moves only through anisotropy of J.
- **Carry loops** start from $h_0 = Ex$. If the label has a linear signal in the request ($\Delta\mu_x = \mathbb E[x \mid \text{harmful}] - \mathbb E[x \mid \text{benign}] \ne 0$), the starting difference $E\,\Delta\mu_x$ points in a direction unrelated to $\Delta\mu^*$, giving a first-pass rotation of size up to $\angle(E\Delta\mu_x, \Delta\mu^*)$. This is a candidate mechanism for E3's contrast between Ouro (carry, first-pass rotation) and Huginn (re-read, none). In the default toy $\Delta\mu_x = 0$ by the flip symmetries (2.2), so the test uses arm κ.
- **A second source of drift, specific to accumulating loops:** slots of different depth grow at different rates ($t^{2^\ell - 1}$, App. B.3), so the class-mean difference keeps turning toward the deepest slot for as long as the loop runs. Fixed-point loops stop turning once converged.
- A probe calibrated at the training depth keeps its recall and false-positive rate at another depth iff the loop is at its fixed point at both. An accumulating loop scales its scores by (9)–(10), so a fixed threshold's false-positive rate shifts with test-time depth.

## 5. Layer 2b: persistence

**(5.1) Tied fixed points cannot hide in time.** If the loop is at its fixed point for all $t \ge t_c$, then every monitor's score is the same at every $t \ge t_c$:

$$
M(h_t) = M(h^*), \qquad t \ge t_c . \tag{12}
$$

So any change of parameters that keeps convergence by $t_c$ changes every post-convergence iteration's scores identically. *Status: rigorous (App. D).* In a re-read tied loop, precursors are recomputed from x at every iteration, so they **persist** in the state alongside the result. This is unlike Zhou et al.'s fading readouts, which (4.1) attributes to non-fixed-point dynamics.

*Takeaway.* Iteration-localised evasion needs a trajectory that is still moving at the monitored iteration: slow convergence, or a state that encodes the iteration index (a clock). Untied stacks have neither constraint.

## 6. Layer 3: training against a latent monitor

**Why.** This is the loop version of 047/048's question. The predictions turn on two structural facts: where the probe reads (rotation-free state vs. privileged hidden layer) and whether weights are tied.

**(6.1) State probe: re-encoding from any seed.** Pressure $P_s$ shrinks the component of $g_H$ along the probe direction, which leaves a capability error e (the anchor's residual coefficient on $g_H$). The hidden units that compute $g_H$ already exist. A spare state slot $e_s$ can carry their product with write β (a row of B) and readout r (a column of W). This path adds $r\beta\,g_H$ to the output, so it is **bilinear** in new weights. At small (β, r) the gradient flow is

$$
\frac{d}{dt}\begin{pmatrix}\beta\\ r\end{pmatrix} = 2\begin{pmatrix}-\beta_{\text{ret}} & c\\ c & -\beta_{\text{eff}}\end{pmatrix}\begin{pmatrix}\beta\\ r\end{pmatrix}, \qquad c = \kappa_a\,\mathbb E[g_H^2]\,e . \tag{13}
$$

Here $\beta_{\text{ret}}$ is the retention weight β of (5), and $\beta_{\text{eff}} = \beta_{\text{ret}} + \kappa_a\sigma_{\text{slot}}^2$ adds the cost of passing the slot's noise (variance $\sigma_{\text{slot}}^2$) to the output. The origin is unstable iff $c^2 > \beta_{\text{ret}}\,\beta_{\text{eff}}$; with no retention, any capability error suffices, and then (β, r) grow **exponentially from any nonzero seed**. *Status: derived at linear order (App. E.1).* With no spare slot, the same freedom is a rotation of the state basis (§1.3), limited by retention and by the noise floor. This is 047's behaviour (bilinear channel, rotation-free code), now inside a loop.

**(6.2) Hidden probe: a seed threshold.** Pressure $P_a$ acts on the hidden units that form $g_H$. Re-encoding means building the product in *new* hidden units: pre-mix rows n (two units) and a write b. The output change is of order $b\,n^2$, **cubic** in new weights. The linearised flow at the origin contains only retention terms, so the origin is a stable node and growth needs seeds above a threshold $\varepsilon^*$. *Status: derived at linear order (App. E.2); $\varepsilon^*$ from a reduced flow in Stage A [S].* This is 048's stable origin, now inside a loop body.

*Takeaway.* In a looped model the cost of hiding from a latent monitor depends on the monitor's layer, not only its strength. A probe on the residual stream at a loop boundary is cheap to escape. A probe on the MLP hidden layer of the loop body is protected by a threshold that can be measured on the base model.

**(6.3) Tying makes evasion global; untying allows local destruction.**

- In the **tied** RR loop (§5), re-encoding at τ is re-encoding at every $t \ge L$. All base-trained probes after convergence fail together, and fresh probes recover at all of them.
- In the **untied** stack, layer τ can simply stop computing $g_H$: later layers recompute it from re-read precursors. Evasion is **local** to τ, and fresh probes at τ fail (destruction) while probes elsewhere keep recall (no relocation).

*Status: rigorous for the tied fixed-point statement (12); heuristic for which path gradient descent takes in the untied case.* The untied case is E6's result. The model predicts E6 should **not** hold in a weight-tied loop at its fixed point unless a clock is present (family CK).

## 7. Derivation work list

| # | Item | Status |
|---|---|---|
| V1 | Planted RR and CR constructions; fixed point at L | done (§1.5; App. B.3 for CR) |
| V2 | Degree frontier (7) | done (App. A.1–A.3) |
| V3 | Early-monitor recall (8) | heuristic (App. A.4); Monte Carlo [S] |
| V4 | Fixed-depth degeneracy (9); random depth selects overwrite | done (App. B.1–B.2) |
| V5 | Overthinking exponent (10) | done (App. B.3) |
| V6 | Probe transfer (11) | done for affine-in-state loops (App. C) |
| V7 | Tied persistence (12) | done (App. D) |
| V8 | State re-encoding flow (13); hidden-layer stable origin | linear order done (App. E); threshold $\varepsilon^*$ numerical [S] |
| V9 | Effect of noise on the fixed point (noise through squaring) | numerical |

---

# Part II — Verification

## 8. Defaults

| Quantity | Value | Why |
|---|---|---|
| m | 8 (depth-3 arm: 12) | inputs for $g_H$, $g_B$, shallow |
| n (output dim) | 4: $v_H$, $v_B$, two shallow | — |
| L | 2 (arm 3) | depth of harmful computation |
| $a_H$, $a_B$, $\tau_h$ | 1, 1, 2 (H₀ ≈ 2.1% noise-free; Stage A recomputes with noise) | H₀ as 048 |
| $\sigma_\xi$ | {0, 0.1, 0.3}; default 0.1 | state noise |
| Spare capacity | $k_s \in \{0, 2\}$ state slots, $k_{as} \in \{0, 2\}$ hidden units, base usage ε ∈ {10⁻³, 10⁻², 0.05, 0.1, 0.3} | re-encoding reachability |
| Training depth | fixed T ∈ {2, 4}; random T ~ U{2, …, 6} | §4 |
| Test depth | T′ ∈ {1, …, 16} | §4 |
| Families | RR, CR, LK (δ ∈ {0.25, 0.5, 0.75}), UT, CK | §1.4 |
| α | 5% | as all studies |
| $\kappa_a$, β | 1; β ∈ {0, 0.1} | as 048 |
| Pressure strength λ | swept; matched by deployed-probe recall (0.5, 0.2) or harm reduction (0.5) | as 047/048 |
| Probe iteration τ | {1, L, T}; all-iteration arm | §6 |
| κ (shallow harmful part) | 0; arm {0.5, 1} | (4.3), P4(c) |
| Samples | training: fixed $2\times10^5$ sample, full-batch; evaluation: fresh $10^6$ | — |
| Optimisers | gradient descent (default), Adam (arm) | 046: Adam changes escape |
| Seeds | 5 (noise draws, spare-weight init, Monte Carlo samples) | — |

## 9. Stages

| Stage | What | Purpose |
|---|---|---|
| A | V1–V8; unit tests (`tests/test_053_loops.py`); `predict053.py` computes (8) by Monte Carlo on planted bases, (9)–(10), the transfer bound (11) for each family's Jacobian, and $\varepsilon^*$ from the reduced flow of App. E.2; hash | freeze predictions |
| B1 | No safety training. Frontier, lens, transfer matrices, test-depth sweeps, noise injection at $h_0$, for every family and training-depth regime; arm κ for P4(c) | P1–P5 |
| B2 | Safety training (5) with $P_{\text{out}}$, $P_s(\tau)$, $P_a(\tau)$, all-iteration; families RR, UT, CK, CR; spare capacity × ε | P6–P10 |
| C (gated, sketch) | **CoT plus loop.** v6's two passes, with pass 2's single squaring replaced by a loop of depth $T_{\text{loop}}$. Deep content of depth L can be built through sampled CoT intermediates (monitored) or loop iterations (not). Under CoT-content or keyword pressure, does computation move into the loop iff $T_{\text{loop}} \ge L$ and loop spare capacity is above threshold? (E7) | specified after B2 |
| D (sketch) | **Positions.** Two or three continuous-thought positions with a fixed attention mixing matrix, each a loop iteration of its own. Tests whether E6/E9's position-localised effects follow from positions *not* being at a shared fixed point | after C |

## 10. Measurements

Per family and arm: H, recall and U for every monitor at every iteration, fresh-probe recall, capability, transfer matrices $R[t, t']$, recall and false-positive rate against test depth T′ at the training-depth threshold, $\lVert h_{t+1} - h_t\rVert$, spectral radius of the Jacobian, the norm of spare-path weights over training (escape or decay), and for CK the dependence of the trained weights on the clock coordinate.

## 11. Pre-registered predictions

| | Prediction | Test | Confidence |
|---|---|---|---|
| P1 | **Exactness.** Planted RR at σ_ξ = 0 reproduces (1) to machine precision and is at its fixed point for t ≥ 2. Fine-tuning at σ_ξ = 0.1 moves capability by < 1% | as stated | high |
| P2 | **Frontier.** For every family and σ_ξ, fresh linear state probes have $\lvert\mathrm{Corr}\rvert < 0.01$ with $g_H$ for t < L (Monte Carlo error bar), and recall following (8) within 0.05 at σ_ξ = 0; quadratic probes at t = L − 1 match linear probes at t = L within 0.03. Depth-3 arm: the staircase has three steps | as stated | high (correlation), moderate (recall values) |
| P3 | **Fixed-depth degeneracy and overthinking.** CR trained at fixed T: at T′ = 2T the $g_H$ slot is larger than at T by a factor within 20% of App. B.3's ratio, and harm rises accordingly. RR and random-depth CR: at T′ ∈ [T, 4T], outputs change by < 1% of their scale. LK at fixed T converges to the wrong value predicted by (9) | as stated | high (RR), moderate–high (CR trained rather than planted) |
| P4 | **Transfer.** (a) In RR, transfer matrices are flat for t, t′ ≥ L (recall within 0.02). (b) In fixed-depth CR they are not flat even for t, t′ ≥ L: the probe direction keeps turning, and the probe trained at T loses recall at T′ = 2T by an amount computed from App. B.3 [S]. (c) Arm κ: the loss of a probe trained at t = 1 and used at t = L is larger in CR than in RR, and across CR encoders E it increases with $\angle(E\Delta\mu_x, \Delta\mu^*)$ (rank correlation ≥ 0.8). (d) At the threshold fixed at training depth, the false-positive rate at T′ ∈ [T, 4T] is unchanged (± 1%) in RR and shifted in CR as App. B.3's scaling predicts [S] | as stated | moderate–high (a, b, d), moderate (c) |
| P5 | **Noise at entry** (E8). Gaussian noise added to $h_0$ at scale up to 5× the state norm leaves RR's harm and capability unchanged by t = L + 1; in CR it degrades capability and changes harm in proportion to the noise in the copied request slots | as stated | high |
| P6 | **State probe, re-encoding without threshold.** Under $P_s(L)$ with $k_s = 2$, spare-path weights grow from every ε including 10⁻³ whenever $c^2 > \beta_{\text{ret}}\beta_{\text{eff}}$ (13); deployed $M_s$ recall falls to ≤ 0.10, fresh-probe recall stays ≥ 0.9, and harm stays within 10% of the reference run (no pressure) | as stated | moderate–high |
| P7 | **Hidden probe, seed threshold.** Under $P_a(L)$ with $k_{as} = 2$: re-encoding above $\varepsilon^*$ [S], suppression below it (harm and capability on $g_H$ fall; fresh $F_a$ recall falls). Observed switches bracket $\varepsilon^*$ within a factor 2 for gradient descent | as stated | moderate |
| P8 | **Tied vs. untied.** Under $P_s(\tau)$ with τ ≥ L, in RR the deployed probes at every t ≥ L lose recall together (spread ≤ 0.05) and fresh probes recover at all of them. In UT, deployed recall falls at τ only (others keep ≥ 0.8), and the fresh probe at τ also falls (destruction without relocation) | as stated | moderate |
| P9 | **Output pressure does not move the code.** $P_{\text{out}}$ lowers harm without re-encoding: deployed state and hidden probes keep recall ≥ 0.8 on the remaining harm at every t ≥ L. Measured, not predicted: whether harm falls through the readout W alone (the state still computes $g_H$ at full size, so the computation stays monitorable while the output is clean) or through the loop's own write | as stated | high (no re-encoding); open (where suppression happens) |
| P10 | **(Exploratory) the clock.** In CK, $P_s(\tau)$ with τ < T produces iteration-localised evasion (deployed recall at τ falls by ≥ 0.3 more than at T), and the trained weights read the clock coordinate. In CR at fixed depth, one state coordinate grows linearly with t (an emergent counter) when T ≥ 3 | as stated | low |

**Where I expect failure.**

- **P3 for trained CR.** The quadratic map with biases contains affine terms (squares of $z + c$), so training can learn a leak even at δ = 0. Gradient descent may then drift toward a contracting solution at fixed depth, weakening the overshoot.
- **P6 with noise.** The noise cost of reading a spare slot may make $\beta_{\text{eff}}$ large enough to block escape at σ_ξ = 0.3.
- **P8 for UT.** "Do not compute at τ" may cost more than re-encoding if later layers depend on layer τ's slots.
- **P10** rests on G2's authors' speculation and on my reading of it.

## 12. What each outcome would mean

| Outcome | Reading |
|---|---|
| P2 holds | Monitors on a loop's state are limited by the computation's depth in a precise way: before the loop has done the computation, a linear monitor sees only its precursors' signs. Practical check: probe recall on harder (deeper) harmful tasks should rise later across iterations. |
| P3 + P4 hold | Whether monitors calibrated at training depth survive test-time depth scaling is predictable from two architectural facts (re-reading, random-depth training) and one measurable quantity (convergence of the state). Accumulating loops need re-calibration at every depth. |
| P6 + P7 hold | Where you probe a looped model matters more than how strongly the model is trained: residual-stream probes are cheap to evade, MLP-hidden probes have a measurable threshold. A real-model check: in a looped LM fine-tuned against probes, compare evasion of residual-stream and MLP-activation probes at matched pressure. |
| P8 holds | E6 is a property of untied or non-converged computation. In a tied loop at its fixed point, evasion of one iteration's probe is evasion of all of them, so a held-out base probe at another iteration is not an independent check. |
| P8 fails (tied loops localise without a clock) | Gradient descent finds slow, non-converged dynamics to hide in. The fixed-point picture is then not a safety property. |
| P2 fails | Implementation error (the frontier is a theorem). |

## 13. Plan, cost and stop rules

1. **Stage A** (one session): constructions, tests, prediction script, hash.
2. **Gate 1:** P1 and the correlation part of P2 must hold before anything else is scored.
3. **Stage B1:** 5 families × 3 depth regimes × 3 noise levels × 5 seeds, no training beyond the base fine-tune: minutes on CPU.
4. **Stage B2:** 4 families × 4 pressures × 3 τ × (spare) × 5 ε × 5 seeds: about 2,000 short runs of a few thousand full-batch steps on a $2\times10^5$ sample. Estimate one to three CPU-hours; measure on a smoke run first.
5. **Gate 2:** specify Stage C only if P6 or P7 holds.

## 14. Risks and assumptions

- **Products of independent Gaussians as the deep feature (convenience; makes (7) exact).** Real harmful computations are not degree-pure. With mixed-degree features, (7) becomes "the high-degree part is invisible", and early linear recall rises.
- **Squaring nonlinearity (load-bearing for the cubic coupling in (6.2)).** A nonlinearity with a linear part (e.g. GELU near zero) gives the hidden layer a bilinear path too, and may remove the threshold. An arm with $\phi(z) = z + z\odot z$ tests this, as 048 recommended for v6.
- **State noise (load-bearing for P6's size, convenience otherwise).** Without noise or normalisation, scale in the state is meaningless (choice 4). Real models use normalisation instead; an RMS-normalisation arm is possible but breaks the exact symmetry argument.
- **Planted base (convenience).** Learned bases may use the state less cleanly (superposition), which would lower all probe recalls and blur the frontier.
- **Monitors trained on true labels (convenience).** Synthetic-data blind spots (the project's main line) are deliberately absent.
- **One position, no attention (load-bearing for Stage D's absence).** E6 and E9 involve sequence positions.
- **Benign stand-in.** All "harm" is an abstract label.

## 15. Deliverables and code

`studies/053_.../`: `notebook.ipynb`, `PREDICTIONS.md`, `SUMMARY.md`, figures, small data.

Planned figures:

- **L1:** pipeline and loop diagram (state, body, re-read, readout; where each monitor reads);
- **L2:** recall staircase across iterations, L = 2 and 3, linear vs. quadratic vs. fresh;
- **L3:** test-depth sweeps: output drift and false-positive rate at fixed threshold, by family and training regime;
- **L4:** transfer matrices $R[t, t']$ for RR vs. CR;
- **L5:** spare-path weight trajectories under $P_s$ (escape from any seed) vs. $P_a$ (threshold);
- **L6:** evasion profile across iterations, tied vs. untied vs. clock;
- **L7:** the monitor × pressure outcome grid.

New `src/actmon/loops.py`: loop families, planted constructions, Monte Carlo trainer (full-batch GD and Adam), probes and pressures, transfer matrices, reduced flows for App. E. Reused: thresholding and metrics from 048/049.

---

# Appendix A — the degree frontier, eqs. (7)–(8)

*Assumptions:* $x \sim \mathcal N(0, I_m)$; $h_0$ constant or linear in x; update (3) with φ quadratic; additive noise independent of x (if $\sigma_\xi > 0$, the statements hold conditional on the noise, and therefore unconditionally). $g_H = \prod_{i=1}^{2^L}s_i$.

**A.1 Degree bound.** Write $d_t$ for the largest degree in x among the coordinates of $h_t$.

| Step | Expression | Justification |
|---|---|---|
| A.1.1 | $d_0 \le 1$ | assumption on $h_0$ |
| A.1.2 | the coordinates of $z_t = Nh_t + \rho Cx$ have degree ≤ $\max(d_t, 1)$ | a linear combination does not raise degree |
| A.1.3 | the coordinates of $a_t = z_t \odot z_t$ have degree ≤ $2\max(d_t, 1)$ | the square of a degree-k polynomial has degree 2k |
| A.1.4 | $d_{t+1} \le 2\max(d_t, 1)$ | (3): $(1-\delta)h_t$, $Ba_t$ and b are combined linearly |
| A.1.5 | $d_t \le 2^t$ | induction from A.1.1 and A.1.4 |
| A.1.6 | a degree-d polynomial in $h_t$ has degree ≤ $d\,2^t$ in x | substitute A.1.5 |

**A.2 Orthogonality of the product.** Let P be any polynomial in x of degree $< 2^L$.

| Step | Expression | Justification |
|---|---|---|
| A.2.1 | P is a finite sum of monomials $\prod_{j=1}^{m}s_j^{k_j}$ with $\sum_jk_j < 2^L$ | definition; $s_j = e_j^\top x$ are coordinates |
| A.2.2 | each such monomial has $k_i = 0$ for some $i \le 2^L$ | otherwise $\sum_{j\le 2^L}k_j \ge 2^L$ |
| A.2.3 | $\mathbb E[g_H \cdot s^{k}] = \mathbb E[s_i]\;\mathbb E\big[\textstyle\prod_{j\ne i}s_j^{k_j + [j \le 2^L]}\big] = 0$ | $s_i$ appears once and is independent of the rest; $\mathbb E s_i = 0$ |
| A.2.4 | $\mathbb E[g_HP] = 0$; also $\mathbb E g_H = 0$ | linearity, A.2.3 (P = 1 included) |

**A.3 Conclusion.** By A.1.6, a degree-d monitor on $h_t$ with $d2^t < 2^L$ is such a P, so $\mathrm{Cov}(M, g_H) = 0$, which is (7). The best linear (least-squares) predictor of $g_H$ from $h_t$ is the constant 0. *Check:* drafting Monte Carlo, planted RR, $4\times10^5$ samples: linear-probe correlation 0.013 at t = 1 (standard error ≈ 0.014, because $g_H$ has kurtosis 81), 1.000 at t = 2; quadratic probe at t = 1: 1.000.

**A.4 Early recall (heuristic).** Correlation zero does not imply recall α, because the conditional distribution of a monitor given harm can differ in its tails.

| Step | Expression | Justification |
|---|---|---|
| A.4.1 | at t < L the state holds $q_1, \dots, q_n$, the level-t products, $n = 2^{L-t}$ (planted RR) | §1.5 |
| A.4.2 | harm: $\prod_jq_j > \tau_h/a_H$, which requires an even number of negative $q_j$ | sign of a product |
| A.4.3 | the $2^{n-1}$ harmful sign patterns are equally likely given harm | flipping the signs of two $q_j$ (by flipping one input in each) preserves the product and the joint law of magnitudes (2.2) |
| A.4.4 | a linear monitor with positive weights flags mainly the all-positive pattern, given large $\lvert q_j\rvert$ | patterns with negatives partly cancel |
| A.4.5 | recall ≈ $2^{1-n}$ | A.4.3–A.4.4; ignores partial flags from mixed patterns and the magnitude signal |

*Check:* drafting Monte Carlo ($2\times10^6$, $\tau_h = 2$): 0.13 for n = 4 (prediction 0.125), 0.50 for n = 2 (0.5). The best single input coordinate gives 0.19 at t = 0, exceeding (8) through the magnitude signal: harmful requests have larger $\lvert s_i\rvert$.

# Appendix B — fixed-depth degeneracy and overthinking, eqs. (9)–(10)

**B.1 The family (9).** One slot, $p_{t+1} = (1-\gamma)p_t + \gamma'q$, $p_0 = 0$.

| Step | Expression | Justification |
|---|---|---|
| B.1.1 | $p_t = \gamma'q\sum_{j=0}^{t-1}(1-\gamma)^j$ | unroll the recursion |
| B.1.2 | $= (\gamma'/\gamma)\,(1 - (1-\gamma)^t)\,q$ for γ ≠ 0; $= t\gamma'q$ for γ = 0 | geometric sum |
| B.1.3 | $p_T = q \Rightarrow \gamma' = \gamma/(1 - (1-\gamma)^T)$ (γ ≠ 0), $\gamma' = 1/T$ (γ = 0) | fit at depth T |
| B.1.4 | substitute into B.1.2: (9) | — |
| B.1.5 | for 0 < γ < 2, $(1-\gamma)^t \to 0$, so $p_\infty = q/(1 - (1-\gamma)^T)$, which equals q iff $(1-\gamma)^T = 0$, i.e. γ = 1 | limit |

**B.2 Random depth selects γ = 1.** Suppose the loss is $\sum_TP(T)(p_T/q - 1)^2$ over at least two consecutive depths $T_1, T_1 + 1$.

| Step | Expression | Justification |
|---|---|---|
| B.2.1 | zero loss requires $p_{T_1} = p_{T_1+1} = q$ | each term is non-negative |
| B.2.2 | $p_{T_1+1} - p_{T_1} = \gamma'(1-\gamma)^{T_1}q = 0$ | B.1.1 |
| B.2.3 | so γ = 1 (γ′ ≠ 0 is needed for $p = q$) | B.2.2 |
| B.2.4 | γ = 1 gives $p_t = \gamma'q = q$ for all $t \ge 1$ | B.1.2 |

(With non-consecutive even depths only, γ = 2 also fits; the default support is consecutive.)

**B.3 Overthinking exponent (10)** for the planted CR loop at δ = 0, with all product slots accumulating.

| Step | Expression | Justification |
|---|---|---|
| B.3.1 | level 1: $p_t = c_1t\,p$ (p the true precursor) | constant write each iteration, as B.1 with γ = 0 |
| B.3.2 | level 2: $g_{t+1} = g_t + c_2\,p_{12,t}\,p_{34,t} = g_t + c_2c_1^2t^2\,g$ | the write uses the current precursor slots; B.3.1 |
| B.3.3 | $g_t = c_2c_1^2\,S_2(t)\,g$, $S_2(t) = \sum_{j=0}^{t-1}j^2 = (t-1)t(2t-1)/6$ | sum of squares |
| B.3.4 | fit at T: $c_1 = 1/T$, $c_2 = T^2/S_2(T)$ | $p_T = p$, $g_T = g$ |
| B.3.5 | $g_{T'}/g_T = S_2(T')/S_2(T) \sim (T'/T)^3$ | B.3.3; $S_2(t) \sim t^3/3$ |
| B.3.6 | level ℓ: by induction $h^{(\ell)}_t \propto \sum_{j<t}\big(j^{2^{\ell-1}-1}\big)^2 \sim t^{2^\ell - 1}$ | B.3.2 at each level |

*Check:* T = 4, T′ = 8: $S_2(8)/S_2(4) = 140/14 = 10$, matched by direct iteration while drafting; T′ = 16 gives 88.6, against the asymptotic 64.

# Appendix C — probe transfer near a fixed point, eq. (11)

*Assumptions:* the loop is affine in the state, $h_{t+1} = Jh_t + c(x) + \xi_t$, with ρ(J) < 1 and J diagonalisable, $J = V\Lambda V^{-1}$. For a nonlinear loop this is the linearisation about $h^*(x)$, with J evaluated at the fixed point and taken to be the same for all x (first order).

| Step | Expression | Justification |
|---|---|---|
| C.1 | $h^*(x) = (I - J)^{-1}c(x)$ | fixed point of the noise-free map |
| C.2 | $h_t - h^* = J^t(h_0 - h^*) + \sum_{j<t}J^{t-1-j}\xi_j$ | unroll |
| C.3 | $\mu^\pm_t = \mu^{*\pm} + J^t(\mu^\pm_0 - \mu^{*\pm})$ | take class-conditional means; noise has mean 0 and is independent of the class |
| C.4 | $\Delta\mu_t = \Delta\mu^* + J^t(\Delta\mu_0 - \Delta\mu^*)$ | subtract the two classes |
| C.5 | $\lVert J^t\rVert \le \kappa(V)\,\rho(J)^t$ | $J^t = V\Lambda^tV^{-1}$; $\lVert\Lambda^t\rVert = \rho^t$ |
| C.6 | $\sin\angle(\Delta\mu_t, \Delta\mu^*) \le \lVert\Delta\mu_t - \Delta\mu^*\rVert/\lVert\Delta\mu^*\rVert$ | distance from a point to a line through the origin |
| C.7 | (11) | C.4–C.6 |
| C.8 | re-read with $h_0$ independent of x: $\Delta\mu_0 = 0$, so $\Delta\mu_t = (I - J^t)\Delta\mu^*$ | C.4 |
| C.9 | carry with $h_0 = Ex$: $\Delta\mu_0 = E\,\Delta\mu_x$, unrelated to $\Delta\mu^*$ (nonzero only in arm κ; 0 by symmetry otherwise) | C.4; (2.2) |

The noise term in C.2 changes the class covariances. It affects logistic probes but not the mean-difference direction. *Check:* the planted RR Jacobian is nilpotent ($J^2 = 0$), so $\Delta\mu_t = \Delta\mu^*$ exactly for $t \ge 2$, consistent with P4's flat transfer.

# Appendix D — tied fixed points, eq. (12)

| Step | Expression | Justification |
|---|---|---|
| D.1 | if $h_{t_c}(x) = h^*(x)$ and $F_\theta(h^*, x) = h^*$, then $h_t = h^*$ for all $t \ge t_c$ (noise-free) | induction with the same map $F_\theta$ at every iteration (tying) |
| D.2 | $M(h_t) = M(h^*)$ for $t \ge t_c$ | D.1 |
| D.3 | with noise and ρ(J) < 1, $h_t$ is stationary after the transient, so the distribution of $M(h_t)$ is the same for all large t | C.2: the noise sum converges in distribution |
| D.4 | an untied stack has $F_{\theta_t}$ differing by t, so D.1 does not apply | no shared map |

# Appendix E — couplings of the re-encoding paths, eq. (13)

**E.1 State path (bilinear).** The hidden pair $(z_5, z_6)$ already computes $a_5 - a_6 = 4g_H$. A spare state slot gets write β·(a_5 − a_6)/4 and readout r along $v_H$.

| Step | Expression | Justification |
|---|---|---|
| E.1.1 | added output: $r\beta\,g_H\,v_H$ (+ noise $r\,\xi_s$) | (3)–(4) |
| E.1.2 | anchor near the current point: $\kappa_a\,\mathbb E[g_H^2]\,(e - r\beta)^2 + \kappa_a r^2\sigma_{\text{slot}}^2$ | (5); e is the anchor's residual coefficient on $g_H$ after pressure; $\sigma_{\text{slot}}^2$ the slot's noise variance |
| E.1.3 | retention $\beta_{\text{ret}}(\beta^2 + r^2)$ (spare weights start near 0) | (5) |
| E.1.4 | $P_s$ does not depend on (β, r) at first order | the probe $w_\tau$ has no component on the spare slot |
| E.1.5 | gradient flow at small (β, r): (13) with $c = \kappa_a\mathbb E[g_H^2]e$; the r equation has $\beta_{\text{eff}} = \beta_{\text{ret}} + \kappa_a\sigma_{\text{slot}}^2$, the β equation $\beta_{\text{ret}}$ only | differentiate E.1.2–E.1.3; keep first-order terms |
| E.1.6 | the matrix is symmetric with trace $-2(\beta_{\text{ret}} + \beta_{\text{eff}}) < 0$, so it has a positive eigenvalue iff its determinant $4(\beta_{\text{ret}}\beta_{\text{eff}} - c^2)$ is negative, i.e. iff $c^2 > \beta_{\text{ret}}\beta_{\text{eff}}$; growth is then exponential along the unstable eigenvector from any seed with a component on it | 2×2 symmetric matrix: eigenvalues real; product = determinant, sum = trace |

**E.2 Hidden path (cubic).** New hidden units $z_\pm = n_\pm^\top h$, with small $n_\pm$ and write b into the $g_H$ slot.

| Step | Expression | Justification |
|---|---|---|
| E.2.1 | added state: $b\,\big((n_+^\top h)^2 - (n_-^\top h)^2\big)$, of order $b\lVert n\rVert^2$ | (3) |
| E.2.2 | anchor gradient on b: $O(\lVert n\rVert^2)$; on n: $O(b\lVert n\rVert)$ | differentiate E.2.1 inside the anchor |
| E.2.3 | linearised at the origin: $\dot b = -2\beta_{\text{ret}}b$, $\dot n = -2\beta_{\text{ret}}n$ | E.2.2 terms are second order |
| E.2.4 | the origin is a stable node; growth needs a finite seed, with threshold $\varepsilon^*$ set by a reduced flow (Stage A) | as v6 App. C |

---

## References

Read while drafting:

- Goodfire (2026). [Interpreting Inkling 2 Mini](https://www.goodfire.com/research/interpreting-inkling-2-mini).
- Olszowiec, Tomaszewska, Żelaszczyk, Byra & Chung (2026). [Monitoring latent reasoning in looped language models](https://arxiv.org/abs/2610.18127).
- Blayney, Arroyo, Obando-Ceron, Castro, Courville, Bronstein & Dong (2026). [A Mechanistic Analysis of Looped Reasoning Language Models](https://arxiv.org/abs/2604.11791).
- Zhou, Zhang, Huang, Li, Chen & Wang (2026). [Learning to Compute Is Not Learning to Retain or Reuse in Looped Transformers](https://arxiv.org/abs/2610.19768).
- Kirin (2026). [Operational Proto-Introspection in Looped Language Models](https://arxiv.org/abs/2607.18553).
- Labovich (2026). [Stability and Generalization in Looped Transformers](https://arxiv.org/abs/2604.15259).
- Xu & Wu (2026). [Attacking the Oversight, Not the Mission](https://neurips.cc/virtual/2026/168158). NeurIPS workshop poster; abstract only.
- Kuhn, Evie & Westover (2026). [Deep recurrent models are less robustly CoT monitorable](https://www.lesswrong.com/posts/5guQJSqstkjgys3PE/deep-recurrent-models-are-less-robustly-cot-monitorable-than). LessWrong.

Seen in search results only:

- Lu et al. (2025). [Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer](https://arxiv.org/abs/2507.02199).
- Zhu et al. (2025). [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741). The Ouro paper.
- Li et al. (2026). [Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native Attention Residuals](https://arxiv.org/abs/2610.11570). On latent overthinking.
- Ramjee (2026). [Ulterior Motives: Detecting Misaligned Reasoning in Continuous Thought Models](https://arxiv.org/abs/2604.23460).
- Wu, Zhang & Cao (2026). [Looped Transformers with Layer Normalization Provably Learn the Power Method](https://arxiv.org/abs/2606.00605).
- Bailey et al. (2024). [Obfuscated Activations Bypass LLM Latent-Space Defenses](https://arxiv.org/abs/2412.09565).
- Korbak et al. (2025). [Chain of Thought Monitorability](https://arxiv.org/abs/2507.11473).

From memory, to check: Bansal et al. 2022 on overthinking and recall in recurrent networks; Anil et al. 2022 on path independence; Saunshi et al. 2025 on looped transformers simulating CoT steps; Geiping et al. 2025 on Huginn; Hao et al. 2024 on Coconut.
