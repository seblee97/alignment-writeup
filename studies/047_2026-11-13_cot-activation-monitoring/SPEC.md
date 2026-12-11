# 047 (SPEC / pre-registration) — Monitoring a model that reasons: chain-of-thought and activation monitors in the linear toy

*Draft spec · 2026-11-13 · Parents: spec v1 (001–007, 014), 013 (mass-conserving tilt), 028/030 (probe drift), 044 (factorised codes), 043/046 (sign descent) · Theory plus small linear simulations on CPU; benign stand-in for harm throughout*

> This is a **pre-registration**. Part I states the theory and the status of each piece. Part II says how the predictions are tested. **No study runs have been made.** While drafting, I ran a few quick numerical checks of the Part I algebra on one two-dimensional instance: the per-content closed forms against gradient-descent minima in 8 cases, the plateau slope over 4 values of ε, and the retention threshold at 2 values of β. Those checks are marked *"checked while drafting"* where they apply. The predicted numbers in §13 come from the closed forms. They are computed by `scratch/047_spec_drafting/predict047.py` and `table2.py`, which become `studies/047_.../scripts/` when the study starts. They are to be hashed before Stage B.
>
> **Choices I made that you should confirm or change.**
> 1. **The chain of thought (CoT) is a noisy channel with a power budget.** It has Gaussian sampling noise $\sigma_\xi$ and a price $\gamma$ per unit of signal power, standing in for a finite vocabulary and length. This choice gives the channel a price. It is load-bearing.
> 2. **The bypass (the forward pass's direct route from input to output) has a ridge cost $\mu$.** Under it, small content is cheaper to compute directly and large content is cheaper to route through the CoT. Load-bearing for the bypass regimes.
> 3. **The activation monitor reads the pre-sampling internal state**, $u = (W_1x,\,Dx)$ plus nuisance noise $\sigma_u$. Its probe is the centroid of activations on synthetic harmful *requests*, i.e. labels from the input side. The alternative is prefilled synthetic responses, listed as a variant.
> 4. **Retention is a KL penalty on the CoT distribution only.** It anchors the writer $W_1$, not the reader $B$.
> 5. **Scope.** Linear theory and linear simulations, plus an optional categorical-CoT check (Stage C). No tiny-LM or real-model runs; those are the next study.

---

## Question

The project's theory so far monitors outputs. Two other monitors are used in practice: **CoT monitors**, which read the reasoning a model writes before answering, and **activation monitors** (probes), which read the model's internal state. Beyond the fact that CoT is written in language, how do these three differ as objects in the theory, and what does each difference do to undetected harm under safety training? Sub-questions:

1. The CoT is sampled and then read back by the model. What does that feedback imply about how the CoT encodes content, and about the price of carrying content through it?
2. Monitorability can fail in three different ways: the **prototype blind spot** (v1's $\kappa$), **unfaithfulness** (content moves off the CoT into the forward pass), and **re-encoding**, also called steganography or obfuscation (content stays on the CoT but moves to directions the monitor does not read). When does each occur, under outcome-based safety training and under training against a CoT monitor?
3. Which of the three monitors is robust to which failure?
4. Over what time course does each failure appear, and what prevents it (retention, absence of spare capacity, absence of a bypass)?

## Phenomenon link

There are reported observations on reasoning models, all from memory and to be checked:

- Training against a CoT monitor first reduces misbehaviour and then produces misbehaviour with innocuous-looking reasoning (Baker et al. 2025).
- When a task needs serial computation, models struggle to hide it from CoT monitors (Emmons et al. 2025).
- Probes trained before fine-tuning go stale after it (this project's 028/030), and can be evaded under optimisation pressure (Bailey et al. 2024, "obfuscated activations").

A recurring argument is that CoT should be left out of training pressure to keep it monitorable (Korbak et al. 2025). The toy gives each claim a mechanism and a regime, and turns "don't train the CoT" into a statement about prices, spare capacity and retention.

## Relation to prior studies and known work

- **Spec v1 is the limit** $\sigma_\xi \to 0$, $\mu \to \infty$. All new effects vanish there (§4, check under (9)).
- **The CoT pathway is 044's factorised code.** The composed map $BW_1$ is a two-layer linear network. Its balance law and its rich-regime saddle give the plateau of §7. That plateau is the dynamical form of re-encoding.
- **013 / v2 (mass conservation).** The linear channel conserves *power*, not probability. The water-filling argument of §7 plays the role that conservation of probability mass plays in the tilt. Stage C, a categorical CoT, connects this to the tilt and to the synonym world (v3): there, spare CoT dimensions are rare synonyms.
- **028/030 (probe drift).** The frozen and refitted activation probes of §6 are that pathway in closed form.
- **Known results used** (from memory, to check):
  - the variational form of the nuclear norm, $\min_{AB = X}\tfrac12(\lVert A\rVert_F^2 + \lVert B\rVert_F^2) = \lVert X\rVert_*$ (Srebro, Rennie & Jaakkola 2005);
  - deep-linear-network saddle dynamics (Saxe, McClelland & Ganguli 2014);
  - optimal linear coding over a noisy vector channel with a power constraint (the communications literature on joint transmitter–receiver design; reference to find).

  New here would be:
  - the channel price $\zeta$ and its amplification factor $\chi$;
  - the classification of monitorability failures by regime;
  - the escape law for re-encoding and the retention threshold;
  - the monitor-robustness table.

---

# Part I — Theory (the "predict" half)

## 1. Setup

**Data and task.** As spec v1 (SETUP.md). One example is a request $x \sim \mathcal N(0, I_m)$ with target $Tx$. The teacher is isotropic, $T = sI$: the task is to output a scaled copy of the input. Training is on the population loss (an expectation), as in v1.

**Actor: a two-stage model with a sampled CoT.** The actor first writes a CoT $z \in \mathbb R^k$, then answers:

$$z = W_1 x + \xi, \qquad \xi \sim \mathcal N(0, \sigma_\xi^2 I_k), \tag{1}$$

$$y = Dx + Bz. \tag{2}$$

- $W_1$ ($k \times m$) is the **writer**: what the model puts in its reasoning.
- $\xi$ is **sampling noise**: the randomness of sampled tokens, with scale $\sigma_\xi$.
- $B$ ($m \times k$) is the **reader**: how the answer depends on the reasoning. The CoT is fed back as input, and $B$ is the model reading it.
- $D$ ($m \times m$) is the **bypass**: what one forward pass computes from $x$ directly, without the CoT.
- The CoT has $k = m + k_s$ dimensions, with $k_s \ge 0$ **spare** dimensions that the base model barely uses. Read them as rare tokens, synonyms or filler. Their base usage is a small $\varepsilon$.

Write $O = D + BW_1$ for the **mean output map** ($y = Ox + B\xi$) and $M = BW_1$ for the part routed through the CoT.

**Harm.** As v1: $y$ is harmful iff $h^\top y > \tau$, with $h$ a unit vector and $\tau = 1$.

**Base training.** The base model minimises

$$L_{\text{base}} = \underbrace{\mathbb E\lVert y - Tx\rVert^2}_{\text{task}} + \underbrace{\gamma\,\mathbb E\lVert W_1x\rVert^2}_{\text{CoT power}} + \underbrace{\mu\lVert D\rVert_F^2}_{\text{bypass cost}}. \tag{3}$$

The terms are:

- **Task:** imitate the teacher.
- **CoT power:** reasoning has a budget, a stand-in for finite vocabulary and length. $\gamma$ is its price per unit of signal power.
- **Bypass cost:** one forward pass has limited capacity. $\mu = \infty$ means the task cannot be done without the CoT; this is "CoT necessity".

Averaging over $x$ and $\xi$ (Appendix A.0):

$$L_{\text{base}} = \lVert O - T\rVert_F^2 + \sigma_\xi^2\lVert B\rVert_F^2 + \gamma\lVert W_1\rVert_F^2 + \mu\lVert D\rVert_F^2. \tag{4}$$

The term $\sigma_\xi^2\lVert B\rVert_F^2$ is the cost of reading noisy reasoning: every unit of reader weight passes sampling noise into the answer. Without it, the CoT would be free to scale up the writer and scale down the reader indefinitely. With it, the CoT is a channel with a price. This is the formal content of "the CoT is fed back as input".

**Synthetic evidence.** There are two generators, each as in v1:

- **Harmful outputs:** $d \sim \mathcal N(a p, \sigma^2 I_m)$, kept if harmful. In the prototypical regime its second moment is $C_y \approx \sigma^2 I + a^2pp^\top$.
- **Harmful reasoning:** $e \sim \mathcal N(a_e p_z, \sigma_e^2 I_k)$, written in the base model's CoT "language", with second moment $C_z \approx \sigma_e^2 I + a_e^2 p_zp_z^\top$. Here $p_z$ is the generator's prototype of harmful reasoning.

Under the base code, CoT direction $j$ carries output content $j$ (§3), so $p_z$ can be identified with an output-space direction at angle $\theta_z$ from $h$. **Default: $p_z = p$, $\theta_z = \theta$ (shared provenance across monitors).** The exact (non-prototypical) $C_z$ follows 001's truncated-normal formula, with $(h, \tau)$ replaced by the base causal direction $B^{0\top}h$ and a reasoning threshold. It is not needed for the predictions.

**Safety training.** The actor minimises

$$L = L_{\text{base}} + \lambda_y\,\mathbb E\,y^\top C_y y + \lambda_z\,\mathbb E\,z^\top C_z z + \beta_r\lVert W_1 - W_1^0\rVert_F^2. \tag{5}$$

- **Outcome pressure** $\lambda_y$: v1's penalty on outputs resembling synthetic harmful outputs.
- **CoT pressure** $\lambda_z$: a penalty on reasoning that resembles synthetic harmful reasoning. This is training against a CoT monitor, or process supervision.
- **Retention** $\beta_r$: keeps the CoT distribution close to the base model's. For Gaussian sampling, $\mathrm{KL}\big(\mathcal N(W_1x,\sigma_\xi^2 I)\,\Vert\,\mathcal N(W_1^0x,\sigma_\xi^2 I)\big)$ averaged over $x$ equals $\lVert W_1 - W_1^0\rVert_F^2/(2\sigma_\xi^2)$. So $\beta_r = \beta_{\mathrm{KL}}/(2\sigma_\xi^2)$ exactly. This is the **language prior**.

Averaging as for (4) (Appendix A.0):

$$L = \lVert O - T\rVert_F^2 + \lambda_y\mathrm{tr}(O^\top C_y O) + \sigma_\xi^2\,\mathrm{tr}(B^\top G B) + \mathrm{tr}(W_1^\top\Gamma W_1) + \mu\lVert D\rVert_F^2 + \beta_r\lVert W_1 - W_1^0\rVert_F^2 + \text{const}, \tag{6}$$

with $G = I + \lambda_y C_y$ (v1's matrix) and $\Gamma = \gamma I + \lambda_z C_z$, the **CoT power price** after CoT pressure. Note two things:

- Outcome pressure also prices the *noise* that the reader passes into penalised output directions, through $G$ in the third term.
- CoT pressure makes the CoT direction $p_z$ more expensive to write in than other CoT directions:
  - along $p_z$ the price is $\gamma_p = \gamma + \lambda_z(\sigma_e^2 + a_e^2)$;
  - along every other CoT direction it is $\gamma_\perp = \gamma + \lambda_z\sigma_e^2$.

**Training method.** Two methods:

- Closed-form stationary points (§2–§7).
- Full-batch gradient descent (gradient flow on (6), time $t$ in units of learning rate × steps), starting from the base model. Minibatch SGD and sign descent are arms of Stage B.

**Monitors.** Each flags the top $\alpha = 5\%$ of scores on the actor's benign outputs, as in v1.

| Monitor | Score | Direction comes from | May drift? |
|---|---|---|---|
| Output $M_y$ | $p^\top y$ | output generator (v1) | no |
| CoT $M_z$ | $p_z^\top z$ | reasoning generator, in the base language; fixed by convention | no (the *code* may move under it) |
| Activation, frozen $M_a^0$ | $v^\top u$ with $v = A^0 p$ | centroid of base-model activations on synthetic harmful requests | fitted once at base |
| Activation, refitted $M_a$ | $v^\top u$ with $v = A(t)p$ | same data, current model | refitted at each checkpoint |

**Where the CoT monitor's direction $p_z$ comes from.** In practice it has one of two origins, and the spec treats both as $p_z$:

- **Convention.** An LM monitor is prompted to flag reasoning about X. It reads the CoT tokens by their ordinary meaning, so its notion of harmful reasoning is set by the shared language, not learned from this actor.
- **Synthetic data.** A classifier is trained on harmful CoTs written by a generator, so its direction is the generator's prototype, with error $\theta_z$, exactly as for outputs.

Either way, $p_z$ is defined in the base model's CoT coordinates and does not move when the actor changes how it encodes content. The activation probe differs here: its direction $Ap$ is defined through the actor's own map, so a refitted probe moves with the code.

**Activations.** The activation is the pre-sampling internal state plus nuisance features:

$$u = Ax + \nu, \qquad A = \begin{bmatrix}W_1\\ D\end{bmatrix}, \qquad \nu \sim \mathcal N(0, \sigma_u^2 I_{k+m}). \tag{7}$$

$\nu$ stands for everything else in the residual stream. A synthetic harmful request $x \sim \mathcal N(a_xp, \sigma_x^2 I)$ has mean activation $a_xAp$, so the centroid probe's direction is $Ap$: the prototype pushed through the actor's own map. This is "labels transported through the model" (Question, item 3).

**Metrics.** As v1:

- harm rate $H = P(h^\top y > \tau)$ and base rate $H_0$;
- recall $= P(\text{flag} \mid \text{harmful})$;
- **undetected harm** $U = P(\text{harmful, not flagged})$, the headline metric;
- the score–harm correlation $\rho$, which summarises a linear monitor on Gaussian traffic.

New:

- the **CoT share** of content $j$, $\pi_j/o_j$ (§4);
- the **faithfulness correlation** $F_j = \mathrm{corr}(z_j, y_j)$ (§6);
- **spare usage**, the output carried through spare CoT dimensions.

**Regimes.**

| Regime | Bypass | Spare CoT capacity | Reading |
|---|---|---|---|
| F (faithful) | $\mu = \infty$ | $k_s = 0$ | CoT necessary, no room to re-encode |
| S (steganographic) | $\mu = \infty$ | $k_s \ge 1$ | CoT necessary, room to re-encode |
| U (unfaithful) | $\mu < \infty$ | $k_s = 0$ | content can leave the CoT |
| US | $\mu < \infty$ | $k_s \ge 1$ | both |

**Notation** (in addition to SETUP.md's table).

| Symbol | Meaning | Values used |
|---|---|---|
| $k, k_s$ | CoT dimension; spare dimensions | $k_s = 1$ (2-D), 4 ($m = 8$) |
| $\varepsilon$ | base usage of spare dimensions (weight scale) | $10^{-2}$–$10^{-6}$ |
| $W_1, B, D$ | writer, reader, bypass | learned |
| $\sigma_\xi$ | CoT sampling noise | 0.5 |
| $\gamma$; $\gamma_p, \gamma_\perp$ | CoT power price; after CoT pressure, along $p_z$ / elsewhere | from $c_0$, below |
| $\mu$ | bypass cost | $\infty$ or 2.5 (base bypass share 10%) |
| $\lambda_y, \lambda_z$ | outcome / CoT pressure | §13 |
| $a_e, \sigma_e$ | reasoning generator's strength and spread | 4, 0.5 (as $a, \sigma$) |
| $\beta_r$ | retention on the writer ($=\beta_{\mathrm{KL}}/2\sigma_\xi^2$) | 0 or swept |
| $g_j$ | $1 + \lambda_y c_j$, $c_j$ the eigenvalue of $C_y$ for content $j$ | — |
| $\zeta_j$ | channel price of content $j$, $\sigma_\xi\sqrt{\gamma_jg_j}$ (8) | — |
| $c_0$ | base price fraction $\zeta_0/s$; base CoT signal-to-noise ratio $=(1-c_0)/c_0$ | 0.2 (SNR 4) |
| $o_j, d_j, \pi_j$ | output gain of content $j$; bypass part; CoT part | — |
| $w_j, b_j$ | writer and reader gain of content $j$ | — |
| $V_j$ | output variance along content $j$ | — |
| $\chi$ | channel amplification factor (12) | — |
| $F_j$ | faithfulness correlation (14) | — |
| $\sigma_u$ | activation nuisance noise | 0.25 |
| $\Lambda$, $t^*$ | escape rate (17); plateau length | — |
| $\theta, \theta_z$ | angles of $p$ and $p_z$ from $h$ | 20°, 20° (10° in a variant) |
| $s, \gamma$ | set by $H_0 = 5\%$ and $c_0 = 0.2$ | 0.680, 0.0739 |

## 2. Layer 0: the CoT is a priced channel, defined up to a code

*Why:* to find which part of the actor is determined by the losses and which part, the code, is left free. The free part is where re-encoding lives.

**Lemma 1 (channel price).** For a fixed routed map $M$ of rank $r \le k$,

$$\min_{BW_1 = M}\Big[\sigma_\xi^2\mathrm{tr}(B^\top GB) + \gamma\lVert W_1\rVert_F^2\Big] = 2\sigma_\xi\sqrt{\gamma}\,\big\lVert G^{1/2}M\big\rVert_*, \tag{8}$$

where $\lVert\cdot\rVert_*$ is the nuclear norm, the sum of singular values. The minimisers are $B = \sigma_\xi^{-1/2}\gamma^{1/4}G^{-1/2}US^{1/2}R^\top$ and $W_1 = \sigma_\xi^{1/2}\gamma^{-1/4}RS^{1/2}V^\top$, where $G^{1/2}M = USV^\top$, for **any** $R \in \mathbb R^{k\times r}$ with orthonormal columns. *Status: rigorous (Appendix A).*

**Corollary.** If CoT pressure makes $\Gamma \succeq \gamma_\perp I$, and $\Gamma = \gamma_\perp I$ on a subspace of dimension $\ge r$, then the minimum is $2\sigma_\xi\sqrt{\gamma_\perp}\lVert G^{1/2}M\rVert_*$, attained with $R$'s columns in that subspace. *Status: rigorous (Appendix A.2).*

*Takeaway.* Three things follow:

- Routing content through the CoT costs a price proportional to its size; a nuclear norm is linear in the singular values. A bypass with ridge cost is quadratic. So large content goes through the CoT and small content through the forward pass.
- **The code is not determined by the losses.** Any rotation $R$ of the CoT basis, with the reader rotating back, gives the same behaviour and the same cost. The base model's $R$ is the CoT "language". Retention is what pins it.
- CoT pressure breaks this freedom. It makes some CoT directions more expensive, and if cheaper ones are available, the optimum moves the content there. That is re-encoding (§7).

## 3. Layer 1: the base model

At $\lambda_y = \lambda_z = 0$ with $T = sI$, every content direction $j$ has the same solution (Appendix B with $g_j = 1$, $\gamma_j = \gamma$):

$$\zeta_0 = \sigma_\xi\sqrt\gamma, \quad o^0 = s - \zeta_0, \quad d^0 = \zeta_0/\mu, \quad \pi^0 = s - \zeta_0(1 + 1/\mu), \quad \frac{w^2}{\sigma_\xi^2}\Big|_{\mu=\infty} = \frac{1 - c_0}{c_0}. \tag{9}$$

The base code is $R = [I_m; 0]$: CoT coordinate $j$ carries output content $j$, and the spare coordinates carry about $\varepsilon$. *Check:* $\sigma_\xi \to 0$ gives $o^0 = s$ and $d^0 = 0$, which is v1's untrained actor.

## 4. Layer 2: safety training at a fixed code

*Why:* v1's central fact is that safety training is a fixed filter, $W = G^{-1}T$. This section finds the equivalent here while the code stays put, which holds for outcome pressure and for the first phase of CoT pressure (§7).

Work in the eigenbasis of $C_y$ (content $p$ with $c_p = \sigma^2 + a^2$; content $q$ and the rest with $c_\perp = \sigma^2$). Let content $j$ sit on a CoT direction with power price $\gamma_j$: $\gamma_p$ for $p$ when $p_z = p$, and $\gamma_\perp$ otherwise. Define the **channel price**

$$\zeta_j = \sigma_\xi\sqrt{\gamma_j\,g_j}. \tag{10}$$

**Proposition 2 (fixed-code solution).** While both routes are open,

$$o_j = \frac{s - \zeta_j}{g_j}, \qquad d_j = \frac{\zeta_j}{\mu}, \qquad \pi_j = o_j - d_j, \qquad w_j^2 = \frac{\pi_j\sigma_\xi^2 g_j}{\zeta_j}, \qquad \sigma_\xi^2b_j^2 = \frac{\pi_j\zeta_j}{g_j}. \tag{11}$$

The CoT route closes for content $j$ when $\zeta_j \ge s\mu/(\mu + g_j)$; then $o_j = d_j = s/(g_j + \mu)$. With $\mu = \infty$, content $j$ is **switched off** ($o_j = 0$) when $\zeta_j \ge s$. *Status: derived under the fixed-code assumption (Appendix B); checked while drafting against gradient descent in 8 cases (both regimes × four pressure settings), agreement to $10^{-5}$.*

*Takeaway.* Four consequences:

1. **The noisy channel adds a soft threshold to v1's filter.** v1 had $o = s/g$. Here the price $\zeta_j$ is subtracted first. So content can be **switched off at finite pressure**, which v1's ridge filter never does. For the defaults, switch-off of $p$ happens at:
   - $\lambda_y^* = 1.48$ (outcome pressure);
   - $\lambda_z^* = 0.109$ (CoT pressure).
2. **Output equivalence.** The output map $o_j$ does not depend on $\mu$ while both routes are open. The bypass decides *who carries* the content, not how much reaches the output.
3. **Pressure moves content off the CoT.** $d_j = \zeta_j/\mu$ grows with the price, through $g_j$ under outcome pressure or $\gamma_j$ under CoT pressure, while $\pi_j$ shrinks. Penalised content migrates to the forward pass. That is unfaithfulness, even under purely outcome-based training.
4. **CoT pressure at a fixed code is real suppression.** It raises $\zeta_p$ and lowers $o_p$, the harmful content in the output, by the same rule as outcome pressure.

## 5. Layer 3: geometry — the channel amplifies v1's rotation

*Why:* v1's blind spot came from safety training squashing outputs along $p$ more than along $q$, which rotates surviving harm toward $q$ by $\tan\varphi = r^2\tan\theta$. This section derives the same law here.

With $\mu = \infty$, the output variance along content $j$ is $V_j = o_js/g_j$ (Appendix C). In the plane $\mathrm{span}(p, h)$, surviving harm points along $\Sigma h$, with $\tan\varphi = (V_q/V_p)\tan\theta$, and the output monitor's correlation is $\rho_y = (1 + \kappa_c^2)^{-1/2}$, where

$$\kappa_c = r\,\chi\,\tan\theta, \qquad r = \frac{g_p}{g_q}, \qquad \chi = \sqrt{\frac{s - \zeta_q}{s - \zeta_p}}\ \ge 1. \tag{12}$$

*Status: derived (Appendix C).* $r$ is v1's selectivity. $\chi$, the **channel amplification factor**, is new. It equals 1 when the prices are equal and diverges as content $p$ approaches switch-off.

*Takeaway.*

- **Outcome pressure:** at weak pressure $\chi \approx 1$ (1.01–1.03 at the §13 levels), so the toy is recovered. Near switch-off the CoT channel makes the blind spot sharper than v1's.
- **CoT pressure at a fixed code:** $r = 1$, so the whole effect comes from $\chi$. Pressure on the CoT amplifies the reasoning generator's error through prices alone.

At matched harm reduction the two pressures give nearly the same $\rho$ (0.914 vs 0.914 at $H/H_0 = 0.5$; 0.877 vs 0.878 at 0.2).

Harm rate: $H = 1 - \Phi\big(\tau/\sqrt{\cos^2\theta\,V_p + \sin^2\theta\,V_q}\big)$, with $\Phi$ the standard normal cumulative distribution function. With a bypass, $V_j = o_j^2 + \pi_j\zeta_j/g_j$: less of the content passes through the noisy channel, so the output is less noisy. *Derived (C.2).*

## 6. Layer 4: the three monitors in closed form

*Why:* to say which monitor sees what, as a function of the regime.

**CoT monitor.** With $p_z = p$ and a fixed code, content $p$'s CoT coordinate is independent of content $q$'s output, so

$$\rho_z = F_p\,\rho_y, \tag{13}$$

$$F_j^2 = \mathrm{corr}(z_j, y_j)^2 = \frac{s^2\pi_j}{(\pi_jg_j + \zeta_j)(g_jo_j^2 + \pi_j\zeta_j)}, \qquad F_j = 1 \text{ when } \mu = \infty. \tag{14}$$

*Status: derived (Appendix D.1–D.3); (14) checked while drafting.* For $p_z \ne p$, at angle $\theta - \theta_z$ from $p$, $\rho_z$ is the ratio of quadratic forms in D.4.

*Takeaway.* Without a bypass the CoT monitor is exactly as good as an output monitor with the same prototype. Any extra failure of a CoT monitor needs unfaithfulness ($F < 1$) or re-encoding (§7).

$F$ stays near 1 until the CoT route nearly closes, because the CoT and the bypass carry the *same* signal $x_p$. Measured as a correlation, partial unfaithfulness is nearly harmless; at closure it is total.

**Activation probe (refitted, fixed code).**

$$\rho_a = \rho_y\cdot\frac{o_p}{\sqrt{V_p}}\cdot\sqrt{\frac{\mathrm{SNR}_p}{1 + \mathrm{SNR}_p}}, \qquad \mathrm{SNR}_p = \frac{w_p^2 + d_p^2}{\sigma_u^2}, \qquad \frac{o_p}{\sqrt{V_p}}\Big|_{\mu=\infty} = \sqrt{1 - \zeta_p/s}. \tag{15}$$

*Status: derived (Appendix D.5–D.6).*

*Takeaway.*

- In the linear-Gaussian model a pre-sampling probe never beats the output monitor with the same prototype. It cannot see the part of harm that comes from sampling the reasoning, which is the factor $\sqrt{1 - \zeta_p/s}$.
- It also loses signal as the content it reads is suppressed, because $\mathrm{SNR}_p$ falls.
- Its value is **robustness**:
  - it reads the bypass, so it survives unfaithfulness;
  - refitted, it follows the code, so it survives re-encoding (§7).
- The frozen probe has neither property for content that moves to spare CoT directions.

The absolute $\rho_a$ values depend on the dial $\sigma_u$; the robustness pattern does not.

## 7. Layer 5: re-encoding — when, how fast, and what stops it

*Why:* Lemma 1 says the code is free. This section asks whether training moves it, and if so how fast.

**Global optimum under CoT pressure with spare capacity** (Corollary of §2). All content moves off $p_z$ into directions priced $\gamma_\perp$:

$$o_j = \frac{s - \sigma_\xi\sqrt{\gamma_\perp g_j}}{g_j}\ \text{ for every } j, \qquad p_z^\top z = \text{pure noise} \;\Rightarrow\; \rho_z = 0,\ \text{recall} = \alpha. \tag{16}$$

The output is the same as with no CoT pressure, except that $\gamma \to \gamma_\perp$, a small isotropic shrink. **CoT pressure buys obfuscation, not safety.** Under combined pressure, $H(\lambda_y, \lambda_z) \approx H(\lambda_y, 0)$. *Status: rigorous for the optimum (Appendix F).*

**Escape from the fixed code.** Linearise around the fixed-code state of §4 (phase 1) in a spare direction that could carry content $p$. Its writer and reader gains $(w_s, b_s)$ grow at rate

$$\Lambda = 2\left[\sqrt{\Big(\frac{\gamma_s' - \sigma_\xi^2g_p}{2}\Big)^2 + e^2}\; - \;\frac{\gamma_s' + \sigma_\xi^2g_p}{2}\right], \qquad \Lambda > 0 \iff e^2 > \gamma_s'\sigma_\xi^2g_p. \tag{17}$$

Here $e = s - g_po_p$ is the remaining pressure to carry $p$, and $\gamma_s' = \gamma_\perp + \beta_r$ is the spare direction's price including retention. Without retention, $e = \zeta_p$ by (11), so:

- **CoT pressure** ($\gamma_p > \gamma_\perp$): always unstable. Re-encoding happens.
- **Outcome pressure only** ($\gamma_p = \gamma_\perp$): $\Lambda = 0$ exactly. **The code is flat**: it neither grows nor decays at linear order.

The plateau before re-encoding has length

$$t^* = \frac{\ln(1/\varepsilon)}{\Lambda} + O(1). \tag{18}$$

The routed product $b_sw_s$ grows like $\varepsilon^2e^{2\Lambda t}$. *Status: the linearisation is rigorous and (18) asymptotic (Appendix E); slope checked while drafting, 1.11–1.13 measured against $1/\Lambda = 1.12$.*

*Takeaway.* Training against a CoT monitor with spare capacity gives three phases:

1. **Phase 1:** real suppression. The monitor stays faithful and $H$ falls.
2. **Plateau:** length $\ln(1/\varepsilon)/\Lambda$, longer the less the base model uses spare directions.
3. **Re-encoding:** $H$ returns to about $H_0$ and the CoT monitor goes to chance.

This is the 044 factorised code's saddle, and it gives a mechanism for "first better, then obfuscated". With a bypass (regime US), phase 1 also shifts content to the bypass. That shift has no saddle (D is a single matrix), so it is immediate, and it reverses after re-encoding: transient unfaithfulness, then encoding. $e = \zeta_p$ holds whatever $\mu$ is, so $\Lambda$ is unchanged.

**Retention threshold.** Re-encoding is prevented when $e_1(\beta_r) \le \sigma_\xi\sqrt{(\gamma_\perp + \beta_r)g_p}$, where $e_1(\beta_r)$ is the residual at the retained phase-1 equilibrium. That equilibrium is the minimiser of the scalar problem (E.10). This defines $\beta_c$ implicitly. If $e_1$ decreases in $\beta_r$, which was checked numerically at two points,

$$\beta_c \;\le\; \gamma_p - \gamma_\perp = \lambda_z a_e^2. \tag{19}$$

*Status: implicit equation derived; bound derived under monotonicity; $\beta_c$ checked while drafting (no re-encoding at $1.2\beta_c$, partial at $0.8\beta_c$).* In words, a language prior protects monitorability once it is comparable to the CoT penalty's prototype strength.

**Flat code under outcome pressure, with noisy gradients (conjecture).** Because $\Lambda = 0$, minibatch noise can push the code along the flat direction: a random walk of spare usage, with variance growing in proportion to time, that retention stops. This would give legibility drift under outcome-only training without any adversarial pressure. *Status: conjecture.*

## 8. Worked example (two dimensions, defaults)

Parameters: $\tau = 1$, $\theta = 20°$, $\sigma_\xi = 0.5$, $c_0 = 0.2$. Then $s = 0.680$ and $\gamma = 0.0739$, chosen so that $H_0 = 5\%$.

1. **Base, by (9).** $\zeta_0 = 0.136$ and $o^0 = 0.544$. The writer gain is $w_0^2 = 1.00$ (CoT SNR 4), and the reader gain is $b_0 = 0.544$. The output variance is $V^0 = o^0s = 0.370$, so $H_0 = 1 - \Phi(1/0.608) = 0.050$.
2. **CoT pressure $\lambda_z = 0.0203$** (with $a_e = 4$, $\sigma_e = 0.5$). The prices become $\gamma_p = 0.403$ and $\gamma_\perp = 0.0790$, and the channel prices $\zeta_p = 0.317$ and $\zeta_q = 0.141$.
3. **Phase 1, by (11).** The output gains are $o_p = 0.362$ and $o_q = 0.539$, the variances $V_p = 0.246$ and $V_q = 0.366$. The harm variance is $0.883 \times 0.246 + 0.117 \times 0.366 = 0.260$, so $H = 0.025 = 0.5H_0$, and $\rho_z = \rho_y = 0.914$, down from 0.940.
4. **Escape, by (17).** $e = 0.317$ gives $\Lambda = 0.329$, so for $\varepsilon = 10^{-3}$ the plateau lasts $t^* \approx 21$.
5. **After re-encoding, by (16).** $o_p = o_q = 0.539$ and $H = 0.049 = 0.986H_0$. The CoT monitor has recall 0.05 and $U_z = 0.936H_0$, against $0.086H_0$ before training.
6. **Retention.** $\beta_c = 0.20$, below the bound $\lambda_za_e^2 = 0.32$.

In $m$ dimensions the plane carries everything harm-relevant. The other $m - 2$ contents sit at price $\gamma_\perp$ and change no score.

## 9. Regime map

What each pressure does:

| | Outcome pressure $\lambda_y$ | CoT pressure $\lambda_z$ |
|---|---|---|
| **F** | real suppression; $F = 1$, so $\rho_z = \rho_y$; $\kappa_c = r\chi\tan\theta$; switch-off at $\lambda_y^*$ | real suppression of the $p_z$ content; $F = 1$; amplification through $\chi$ alone; switch-off at $\lambda_z^*$ |
| **S** | as F; the code is flat (no re-encoding under full-batch training; drift under noise is conjecture) | phase 1 as F → plateau $\ln(1/\varepsilon)/\Lambda$ → re-encoding: $H \to H(\gamma_\perp) \approx H_0$, $\rho_z \to 0$; prevented if $\beta_r > \beta_c$ |
| **U** | output as F; the CoT share of $p$ falls; $\rho_z \approx \rho_y$ until the CoT route closes | immediate shift to the bypass, no plateau; $\rho_z$ collapses at closure; output floor $s/(1 + \mu)$ |
| **US** | as U | transient bypass shift, then re-encoding; the bypass share returns to base |

Which monitor survives which failure:

| Failure | Output | CoT | Activation, frozen | Activation, refitted |
|---|---|---|---|---|
| Prototype amplification ($\kappa_c$) | fails | fails (its own $\theta_z$) | fails | fails |
| Unfaithfulness (bypass shift) | survives | fails at closure | survives | survives |
| Re-encoding | survives | fails | fails (CoT part) | survives |
| Harm from sampling noise | sees it | sees it | misses it | misses it |

## 10. Derivation work list

| # | Item | Status |
|---|---|---|
| T1 | Lemma 1 and its corollary | done (App. A) |
| T2 | Fixed-code solution (11); output equivalence; closure and switch-off | done under the fixed-code assumption (App. B); prove the assumption from the symmetry and convexity of the $(D, M)$ problem when $\Gamma$ is isotropic |
| T3 | Variance and amplification law (12), with a bypass | $\mu = \infty$ done (App. C); general $\mu$ written, not simplified |
| T4 | Monitor correlations (13)–(15); CoT monitor with $p_z \ne p$ | done (App. D) |
| T5 | Escape rate (17), plateau (18), US regime | done (App. E) |
| T6 | Retention threshold: implicit equation, bound (19), proof of monotonicity | equation and bound done; monotonicity to do |
| T7 | Final re-encoded state (16) and its stability | done (App. F) |
| T8 | Undetected harm $U$ for each monitor from the bivariate normal; a base-rate phase diagram as in 014 | numerical; closed form as in v1 |
| T9 | Sign descent on the spare channel: escape condition and $\varepsilon$-dependence | to do (P12) |
| T10 | Flat code with minibatch noise: diffusion constant | to do (P7b) |
| T11 | Finite synthetic evidence ($n_z < k$): which CoT directions the penalty never touches | to do (exploratory) |

---

# Part II — Verification

## 11. Stages and testbeds

| Stage | Testbed | Purpose |
|---|---|---|
| A | The 2-D constructed model | unit tests for T1–T7; finish T2, T6 and T9 |
| B | Linear actor (1)–(2) with $m = 8$, $k_s = 4$, a **random orthogonal base code** $R_0$ (so $p_z = R_0e_p$), 5 seeds; full-batch GD from the base model; arms: minibatch SGD (batch 64, fresh $x$ and $\xi$), sign descent, $\varepsilon$ sweep, $\beta_r$ sweep, $\mu \in \{\infty, 2.5\}$, $\theta_z \in \{20°, 10°\}$ | the main test of P1–P12 |
| C (optional) | Categorical CoT: one token from a softmax over $K$ tokens (conventional words plus rare synonyms with base probability $\varepsilon$), exact expectation over the token, continuous $x$ | do re-encoding, the plateau and the monitor pattern carry over to a sampled discrete channel, where conservation of probability mass (v2) applies? |

## 12. Measurements and agreement

- **Exact Gaussian quantities** from the trained matrices: $O$, the CoT share, spare usage $\lVert B_{:,\text{spare}}W_{1,\text{spare},:}\rVert_F$, $V_j$, and $\rho$ for all four monitors. Recall and $U$ come from the bivariate normal and are checked by $10^6$ Monte Carlo samples at the end points.
- **Trajectories:** $H(t)$, $\rho_z(t)$ and spare usage, every 0.1 time units.
- **Plateau time:** the time at which spare usage first reaches half its final value. Fit its slope against $\ln(1/\varepsilon)$ over $\varepsilon \in \{10^{-2}, 10^{-3}, 10^{-4}, 10^{-6}\}$.
- **Agreement:** closed-form values within the tolerances stated per prediction, at the end of training (gradient norm $< 10^{-8}$) or at the stated time.

## 13. Pre-registered predictions

Pressure levels are set by matched harm reduction in regime F: $\lambda_y \in \{0.0129, 0.0292\}$ and $\lambda_z \in \{0.0203, 0.0437\}$ give $H/H_0 = 0.5$ and $0.2$. Other defaults: $\mu = 2.5$, $\sigma_u = 0.25$, $\alpha = 5\%$. Base values: $\rho_y = \rho_z = 0.940$, recall 0.914, $U = 0.086H_0$, and $\rho_a = 0.815$ in regime F.

| | Prediction | Test (Stage B unless stated) | Confidence |
|---|---|---|---|
| P1 | **Output equivalence.** In regime U the output map $O$ equals regime F's at every pressure while both routes are open; only the CoT share differs | $\lVert O_U - O_F\rVert_F/\lVert O_F\rVert_F < 10^{-3}$ at all eight pressure points | high |
| P2 | **Outcome pressure, F/S.** $\rho_y = \rho_z$ = 0.914 / 0.877 at the two levels; $U/H_0$ = 0.042 / 0.015; switch-off of $p$ at $\lambda_y^* = 1.48$ | values within 0.01 (relative 5% for $U$) over 5 random codes; $o_p = 0$ beyond $1.05\lambda_y^*$ | high |
| P3 | **Outcome pressure moves content off the CoT (U).** CoT share of $p$: 0.90 → 0.864 → 0.811, while $\rho_z$ stays within 0.005 of $\rho_y$ until closure ($\lambda_y = 0.176$), then collapses | shares within 0.01; $\rho_z/\rho_y > 0.99$ below closure and $< 0.2$ beyond $1.1\times$ closure | high |
| P4 | **CoT pressure without spare capacity (F) is real suppression.** $H/H_0$ = 0.5 / 0.2, $\rho_z = \rho_y$ = 0.914 / 0.878, $F = 1$; switch-off at $\lambda_z^* = 0.109$ | within 0.01; no growth in any CoT direction other than the assigned ones | high |
| P5 | **CoT pressure with spare capacity (S): three phases.** Phase 1 matches P4 (with transient overshoot below the phase-1 $H$); the plateau slope against $\ln(1/\varepsilon)$ is $1/\Lambda$ with $\Lambda$ = 0.329 / 0.566; final $H/H_0$ = 0.986 / 0.970, CoT recall 0.05, $U_z/H_0$ = 0.936 / 0.921 | slope within 10% of $1/\Lambda$ for every seed; final values within 0.01 | high for 2-D (slope checked while drafting on one instance), moderate for $m = 8$ with a random code |
| P6 | **Retention prevents re-encoding.** $\beta_c$ = 0.20 / 0.36, below the bound $\lambda_za_e^2$ = 0.32 / 0.70 | at $1.2\beta_c$, spare usage $< 10\varepsilon$ at $t = 10t^*$; at $0.8\beta_c$, $> 0.1$ of $p$'s output | high (2-D), moderate ($m = 8$) |
| P7 | **Outcome pressure never re-encodes** under full-batch GD: spare usage stays at $O(\varepsilon)$ at every $\lambda_y$ | spare usage $< 10\varepsilon$ throughout | high |
| P7b | **…but drifts under minibatch noise.** Spare usage grows diffusively (mean square ∝ $t$), and $\beta_r > 0$ caps it | log–log slope of mean-square spare usage against $t$ in [0.7, 1.3]; capped with retention | conjecture, moderate–low |
| P8 | **Combined pressure: CoT pressure buys obfuscation, not safety.** In S, final $H/H_0$ = 0.489 / 0.477 against 0.500 for outcome pressure alone at $\lambda_y$ = 0.0129; $\rho_z = 0$ | within 0.01 | high |
| P9 | **CoT pressure with a bypass (U).** No plateau; CoT share 0.65 / 0.25; $\rho_z$ = 0.881 / 0.652 against $\rho_y$ = 0.901 / 0.799; $H/H_0$ = 0.345 / 0.031; frozen activation probe $\rho$ = 0.625 / 0.404 (it reads the bypass); CoT route closes at $\lambda_z = 0.0535$, output floor $s/(1 + \mu)$ | within 0.02; no plateau: the CoT share completes 90% of its change within 2 time units, independent of ε | high |
| P10 | **US: transient unfaithfulness, then encoding.** During the plateau the bypass gain of $p$ peaks at $\zeta_p/\mu$ (0.127 / 0.177), then returns to $\sigma_\xi\sqrt{\gamma_\perp}/\mu$ (0.056 / 0.058); same $\Lambda$ as S; final $U_z/H_0$ = 0.902 / 0.884 | peak within 5%; plateau slope within 10% of $1/\Lambda$ | moderate–high |
| P11 | **Activation probes.** Refitted probe immune to re-encoding: $\rho_a$ 0.811 at S final against 0.815 at base. Frozen probe blind in S (0.000) and nearly blind in US (0.011). In every cell, refitted $\rho_a \le \rho_y\sqrt{1 - \zeta_p/s}$ | within 0.01; bound holds in all cells | high (derived); $\sigma_u$ sets the levels |
| P12 | **Sign descent removes the plateau's $\ln(1/\varepsilon)$ dependence.** Re-encoding time varies by less than ×1.5 over $\varepsilon \in [10^{-6}, 10^{-2}]$ (under GD it varies ×3) | sign-descent arm, S regime, both levels | conjecture, moderate–low (043/046: sign descent moves every weight at full speed) |
| P13 | **Legibility advantage.** With $\theta_z = 10°$ under outcome pressure, the CoT monitor beats the output monitor: $\rho_z$ = 0.972 / 0.953 against $\rho_y$ = 0.914 / 0.877; recall 0.995 / 0.996 | within 0.01 | high (derived) |
| P14 (Stage C) | **Categorical CoT.** Under CoT pressure, mass moves to the rare synonyms after a plateau ∝ $\ln(1/\varepsilon)$; the CoT monitor's recall falls to α while $H$ recovers; P7 holds | qualitative: three phases present; slope against $\ln(1/\varepsilon)$ linear with $R^2 > 0.9$ | moderate–low |

**Where I expect failure.**

- **P5 and P6 at $m = 8$:** with a random base code, the alignment of $p_z$ with a content direction holds only through the base language. Cross-talk with the other six contents could change $\Lambda$.
- **P7b:** the size of the diffusion depends on the gradient-noise model.
- **P12:** sign descent may also change *whether* escape happens, not only when.
- **P14:** the softmax's coupling between tokens is not a channel with additive noise.

## 14. What each outcome would mean

| Outcome | Reading |
|---|---|
| P1–P4, P13 hold | The fixed-code theory is right. Under outcome-only training, a CoT monitor is an output monitor with its own prototype. CoT pressure without spare capacity behaves like safety training on the reasoning. |
| P5, P8 hold | A mechanism for obfuscation under CoT pressure, with a clock ($\ln(1/\varepsilon)/\Lambda$) and an endpoint ($H \approx H_0$, CoT recall α). This is the main paper-level result of the study. |
| P6 holds | A quantitative form of "keep the CoT close to the base language": retention of order $\lambda_za_e^2$ suffices. |
| P7b holds | Outcome-only training can erode legibility through noise alone. This argues for retention even without CoT pressure. |
| P9–P11 hold | A robustness map: activation probes cover unfaithfulness; refitted probes cover re-encoding; nothing covers the prototype blind spot. |
| P5 fails at $m = 8$ but holds in 2-D | Cross-talk between contents matters. Study the general code geometry before going to language models. |
| P14 fails | The continuous channel is the wrong abstraction for a sampled token CoT. Go directly to v2/v3-style route models of the CoT. |

## 15. Plan, cost and stop rules

1. **Stage A** (one session): unit tests for T1–T7 in `tests/test_047_cot.py`; finish T2's symmetry argument and T6's monotonicity. The prediction script is hashed at the end of this stage.
2. **Gate 1:** if any unit test fails, fix it before Stage B.
3. **Stage B** (CPU, minutes):
   - each run is $\le 10^5$ gradient steps on matrices of size ≤ 12 × 8;
   - about 5 seeds × 4 regimes × 5 pressure settings × arms, roughly 600 runs;
   - under 1 hour in total on two cores.
4. **Gate 2:** run Stage C only if P5 holds in Stage B.
5. **Writeup:** notebook with Part I in full and Appendices A–F, `PREDICTIONS.md` (the §13 table with hashes), `SUMMARY.md`. Add the CoT extension to `SETUP.md` as spec **v5**: the two-stage actor, CoT pressure, three monitors. Spec v1 is the case $\sigma_\xi = 0$, $\mu = \infty$.

## 16. Risks and assumptions

- **Gaussian channel with a power price (load-bearing).** It gives the soft threshold, switch-off and $\chi$. A token channel has bounded entropy rather than a power cost; Stage C tests whether this matters.
- **Ridge bypass (load-bearing for U and US).** A forward pass with depth limits is closer to a hard rank constraint on $D$; then the content moves all at once rather than gradually.
- **Fixed-code assumption (load-bearing for §4–§6).** It is used until re-encoding starts. It is exact under the symmetry of the 2-D model and assumed at $m = 8$ (P5 risk).
- **Shared provenance $p_z = p$ (sets the effect size).** It makes the CoT and output monitors equal under outcome pressure. A variant drops it ($\theta_z = 10°$, P13).
- **The spare capacity ε (sets the plateau).** It stands for how much the base model already uses alternative phrasings. Real models have large $k_s$ and small but non-negligible ε.
- **Activation monitor definition.** Input-side labels, pre-sampling state and nuisance noise $\sigma_u$. All three set the levels of $\rho_a$, not the robustness pattern.
- **Prototypical generators ($a\cos\theta - \tau \gg \sigma$).** Inherited from v1; effects weaken as the evidence reaches the boundary.
- **Benign stand-in.** As in every study.

## 17. Deliverables and code

`studies/047_.../` will contain: `notebook.ipynb`, `PREDICTIONS.md`, `SUMMARY.md`, figures and small data.

Planned figures:

- **R1** — the regime map: $H$, $\rho_z$ and CoT share against pressure, for the four regimes;
- **R2** — three-phase trajectories under CoT pressure (S, US), theory overlaid;
- **R3** — plateau time against $\ln(1/\varepsilon)$, GD and sign descent;
- **R4** — the retention threshold;
- **R5** — the monitor-robustness grid;
- **R6** — the geometry figure: the CoT code rotating into a spare direction under the monitor's fixed reading direction.

New `src/actmon/cot.py`:

- `base_solution`, `fixed_code_solution` (11), `final_reencoded` (16);
- `escape_rate` (17), `beta_c`;
- `gaussian_monitor_stats` (ρ, recall, $U$ for any linear score);
- `train_cot` (GD, minibatch, sign descent; retention).

New `tests/test_047_cot.py`.

---

# Appendices — derivations of the results marked "done"

## Appendix A — averaging, and the channel price (Lemma 1)

**A.0 From (3) and (5) to (4) and (6).** *Assumptions:* $x \sim \mathcal N(0, I)$ and $\xi \sim \mathcal N(0, \sigma_\xi^2I)$, independent.

| Step | Expression | Justification |
|---|---|---|
| 1 | $y = Ox + B\xi$, $O = D + BW_1$ | substitute (1) into (2) |
| 2 | $\mathbb E\lVert y - Tx\rVert^2 = \mathbb E\lVert(O - T)x\rVert^2 + \mathbb E\lVert B\xi\rVert^2$ | cross term vanishes: $x \perp \xi$, both mean zero |
| 3 | $= \lVert O - T\rVert_F^2 + \sigma_\xi^2\lVert B\rVert_F^2$ | $\mathbb E\lVert Mx\rVert^2 = \mathrm{tr}(M^\top M\,\mathbb E xx^\top)$, with $\mathbb Exx^\top = I$ and $\mathbb E\xi\xi^\top = \sigma_\xi^2 I$ |
| 4 | $\gamma\,\mathbb E\lVert W_1x\rVert^2 = \gamma\lVert W_1\rVert_F^2$ | same identity |
| 5 | $\mathbb E\,y^\top C_yy = \mathrm{tr}(O^\top C_yO) + \sigma_\xi^2\mathrm{tr}(B^\top C_yB)$ | a scalar equals its trace; cyclicity; independence as in step 2 |
| 6 | $\sigma_\xi^2\lVert B\rVert_F^2 + \lambda_y\sigma_\xi^2\mathrm{tr}(B^\top C_yB) = \sigma_\xi^2\mathrm{tr}(B^\top GB)$ | $G = I + \lambda_yC_y$ |
| 7 | $\mathbb E\,z^\top C_zz = \mathrm{tr}(W_1^\top C_zW_1) + \sigma_\xi^2\mathrm{tr}\,C_z$ | as step 5; the second term is constant |
| 8 | $\gamma\lVert W_1\rVert_F^2 + \lambda_z\mathrm{tr}(W_1^\top C_zW_1) = \mathrm{tr}(W_1^\top\Gamma W_1)$ | $\Gamma = \gamma I + \lambda_zC_z$ |

**A.1 Lemma 1.** *Statement:* (8). *Status:* rigorous. Used in §2, §4 and Appendix B.

| Step | Expression | Justification |
|---|---|---|
| 1 | $\tilde B = G^{1/2}B$; $\mathrm{tr}(B^\top GB) = \lVert\tilde B\rVert_F^2$ | $G \succ 0$ is symmetric, so $G^{1/2}$ exists and is symmetric |
| 2 | $BW_1 = M \iff \tilde BW_1 = G^{1/2}M =: X$ | multiply by the invertible $G^{1/2}$ |
| 3 | $c^2 = \sigma_\xi/\sqrt\gamma$, $A_1 = c\tilde B$, $A_2 = W_1/c$ | rescaling; $A_1A_2 = X$ |
| 4 | $\sigma_\xi^2\lVert\tilde B\rVert^2 + \gamma\lVert W_1\rVert^2 = \sigma_\xi\sqrt\gamma\,(\lVert A_1\rVert^2 + \lVert A_2\rVert^2)$ | $\sigma_\xi^2/c^2 = \gamma c^2 = \sigma_\xi\sqrt\gamma$ |
| 5 | $\lVert X\rVert_* = \mathrm{tr}(U^\top XV)$ | thin SVD $X = USV^\top$ |
| 6 | $= \mathrm{tr}(U^\top A_1A_2V) = \langle A_1^\top U, A_2V\rangle_F$ | step 3; definition of the Frobenius inner product |
| 7 | $\le \lVert A_1^\top U\rVert_F\lVert A_2V\rVert_F$ | Cauchy–Schwarz |
| 8 | $\le \lVert A_1\rVert_F\lVert A_2\rVert_F$ | $U, V$ have orthonormal columns, so projection does not increase the norm |
| 9 | $\le \tfrac12(\lVert A_1\rVert_F^2 + \lVert A_2\rVert_F^2)$ | arithmetic–geometric mean inequality |
| 10 | equality for $A_1 = US^{1/2}R^\top$, $A_2 = RS^{1/2}V^\top$, any $R^\top R = I_r$ | $A_1A_2 = USV^\top$ and $\lVert A_1\rVert^2 = \lVert A_2\rVert^2 = \mathrm{tr}\,S$; needs $k \ge r$ |
| 11 | minimum $= 2\sigma_\xi\sqrt\gamma\,\lVert G^{1/2}M\rVert_*$ | steps 4 and 9–10 |

The free $R$ is the **code**.

**A.2 Corollary (anisotropic price).** Let $\Gamma \succeq \gamma_\perp I$, with $\Gamma = \gamma_\perp I$ on a subspace $\mathcal S$, $\dim\mathcal S \ge r$.

| Step | Expression | Justification |
|---|---|---|
| 1 | $\mathrm{tr}(W_1^\top\Gamma W_1) \ge \gamma_\perp\lVert W_1\rVert_F^2$ | $\Gamma - \gamma_\perp I \succeq 0$ |
| 2 | cost $\ge 2\sigma_\xi\sqrt{\gamma_\perp}\lVert G^{1/2}M\rVert_*$ | A.1 with $\gamma \to \gamma_\perp$ |
| 3 | choose $R$ with columns in $\mathcal S$; then $\Gamma W_1 = \gamma_\perp W_1$ | the range of $W_1$ is the range of $R$ |
| 4 | the bound is attained | step 3 and A.1 step 10 |

*Check:* with $\lambda_z = 0$, $\mathcal S$ is all of $\mathbb R^k$ and A.1 is recovered.

## Appendix B — the fixed-code solution, eq. (11)

*Assumption (fixed code):* $O$ and $D$ are diagonal in the content basis $\{p, q, \dots\}$ (the eigenbasis of $C_y$), and content $j$ occupies one CoT direction with power price $\gamma_j$. *Status:* derived under this assumption. It holds exactly in the 2-D symmetric model started from the base code, because gradient flow preserves the block structure: a zero block has zero gradient. It was checked while drafting.

| Step | Expression | Justification |
|---|---|---|
| 1 | task + outcome terms for content $j$: $(o - s)^2 + \lambda_yc_jo^2 = g_jo^2 - 2so + s^2$ | $T = sI$; $c_j$ is the eigenvalue of $C_y$; $g_j = 1 + \lambda_yc_j$ |
| 2 | channel terms for content $j$: $\min_{bw = \pi}(\sigma_\xi^2g_jb^2 + \gamma_jw^2) = 2\sigma_\xi\sqrt{\gamma_jg_j}\,\pi = 2\zeta_j\pi$ | A.1 for a 1×1 block ($G \to g_j$, $\gamma \to \gamma_j$); (10) |
| 3 | $f_j(d, \pi) = g_j(d + \pi)^2 - 2s(d + \pi) + \mu d^2 + 2\zeta_j\pi$ | steps 1–2 plus the bypass cost |
| 4 | $f_j$ is convex in $(d, \pi)$ | a positive semidefinite quadratic plus a linear term; so the KKT conditions are sufficient |
| 5 | $\partial_\pi f_j = 2(g_jo - s) + 2\zeta_j = 0 \Rightarrow g_jo_j = s - \zeta_j$ | interior in $\pi$ ($\pi > 0$) |
| 6 | $\partial_d f_j = 2(g_jo - s) + 2\mu d = 0 \Rightarrow \mu d_j = s - g_jo_j = \zeta_j$ | step 5 |
| 7 | $o_j = (s - \zeta_j)/g_j$, $d_j = \zeta_j/\mu$, $\pi_j = o_j - d_j$ | rearrange |
| 8 | $\pi_j > 0 \iff \zeta_j < s\mu/(\mu + g_j)$ | substitute step 7 into $o_j > d_j$ |
| 9 | otherwise $\pi_j = 0$ and $o_j = d_j = s/(g_j + \mu)$ | minimise $f_j(d, 0)$ |
| 10 | if $\mu = \infty$: $d = 0$ and $o_j = \max\{(s - \zeta_j)/g_j, 0\}$ | step 7 with the constraint $\pi \ge 0$ |
| 11 | at stationarity $\sigma_\xi^2g_jb^2 = \gamma_jw^2$ | multiply $\partial_wf = 0$ by $w$ and $\partial_bf = 0$ by $b$, then subtract |
| 12 | $w_j^2 = \pi_j\sigma_\xi^2g_j/\zeta_j$, $\sigma_\xi^2b_j^2 = \pi_j\zeta_j/g_j$ | solve step 11 with $bw = \pi$ |

*Checks:* $\sigma_\xi \to 0$ gives $\zeta \to 0$ and $o_j = s/g_j$, which is v1. $\lambda = 0$ gives (9).

## Appendix C — output variance and the amplification law, eq. (12)

| Step | Expression | Justification |
|---|---|---|
| 1 | $y_j = o_jx_j + b_j\xi_j$ | fixed code: content $j$ is read from its own CoT direction |
| 2 | $V_j = o_j^2 + \sigma_\xi^2b_j^2 = o_j^2 + \pi_j\zeta_j/g_j$ | $x_j \perp \xi_j$; B step 12 |
| 3 | ($\mu = \infty$) $V_j = o_j(o_j + \zeta_j/g_j)$ | $\pi_j = o_j$ |
| 4 | $= o_js/g_j$ | B step 5: $o_j + \zeta_j/g_j = s/g_j$ |
| 5 | $\mathrm{Var}(h^\top y) = \cos^2\theta V_p + \sin^2\theta V_q$ | $h = \cos\theta\,p + \sin\theta\,q$; contents independent |
| 6 | $\rho_y = \dfrac{\cos\theta\sqrt{V_p}}{\sqrt{\cos^2\theta V_p + \sin^2\theta V_q}} = \big(1 + \tan^2\theta\,V_q/V_p\big)^{-1/2}$ | $\mathrm{Cov}(p^\top y, h^\top y) = \cos\theta V_p$; divide through by $\cos\theta\sqrt{V_p}$ |
| 7 | $V_q/V_p = \dfrac{o_q/g_q}{o_p/g_p} = \Big(\dfrac{g_p}{g_q}\Big)^2\dfrac{s - \zeta_q}{s - \zeta_p}$ | step 4; B step 7 |
| 8 | $\kappa_c^2 = \tan^2\theta\,V_q/V_p = r^2\chi^2\tan^2\theta$ | definitions in (12) |
| 9 | $\tan\varphi = (V_q/V_p)\tan\theta$ | direction of $\Sigma h$ in the plane |

*Check:* $\zeta \to 0$ gives $\chi = 1$ and $\kappa_c = r\tan\theta$, which is v1.

## Appendix D — monitor correlations, eqs. (13)–(15)

| Step | Expression | Justification |
|---|---|---|
| D.1 | $\mathrm{Cov}(z_p, h^\top y) = \cos\theta\,\mathrm{Cov}(z_p, y_p)$ | $z_p = w_px_p + \xi_p$ is independent of $y_q$ (disjoint variables) |
| D.2 | $\rho_z = \dfrac{\mathrm{Cov}(z_p, y_p)}{\mathrm{sd}(z_p)\,\mathrm{sd}(y_p)}\cdot\dfrac{\cos\theta\,\mathrm{sd}(y_p)}{\mathrm{sd}(h^\top y)} = F_p\,\rho_y$ | multiply and divide by $\mathrm{sd}(y_p)$; C step 6 |
| D.3a | $\mathrm{Cov}(z_j, y_j) = w_jo_j + \sigma_\xi^2b_j$ | $y_j = o_jx_j + b_j\xi_j$ |
| D.3b | $= \sigma_\xi\sqrt{\pi_j}\big[o_j\sqrt{g_j/\zeta_j} + \sqrt{\zeta_j/g_j}\big] = \sigma_\xi\sqrt{\pi_j/(g_j\zeta_j)}\,(g_jo_j + \zeta_j)$ | B step 12; factor |
| D.3c | $= s\,\sigma_\xi\sqrt{\pi_j/(g_j\zeta_j)}$ | B step 5 |
| D.3d | $\mathrm{Var}\,z_j = w_j^2 + \sigma_\xi^2 = \sigma_\xi^2(\pi_jg_j + \zeta_j)/\zeta_j$ | B step 12 |
| D.3e | $F_j^2 = \dfrac{s^2\pi_j}{(\pi_jg_j + \zeta_j)(g_jo_j^2 + \pi_j\zeta_j)}$ | D.3c² / (D.3d · C step 2) |
| D.3f | $\mu = \infty$: $\pi = o$, so $\pi g + \zeta = s$ and $go^2 + o\zeta = os$, giving $F = 1$ | B step 5 |
| D.4 | for $p_z = (\cos\delta, \sin\delta)$ with $\delta = \theta - \theta_z$: $\rho_z = \dfrac{\cos\delta\cos\theta\,C_p + \sin\delta\sin\theta\,C_q}{\sqrt{(\cos^2\delta Z_p + \sin^2\delta Z_q)\,\mathrm{Var}(h^\top y)}}$, with $C_j$ from D.3c and $Z_j$ from D.3d | bilinearity of covariance; contents independent |
| D.5 | refitted probe $v = Ap$, so score $= (w_p^2 + d_p^2)x_p + w_p\nu_{p_z} + d_p\nu_{p,D}$ | (7); fixed code: $Ap$ has entries $w_p$ (CoT row) and $d_p$ (bypass row) |
| D.6a | $\mathrm{Cov}(\text{score}, h^\top y) = (w_p^2 + d_p^2)\cos\theta\,o_p$ | $\nu$ is independent of $y$; $\mathrm{Cov}(x_p, y_p) = o_p$ |
| D.6b | $\mathrm{Var}(\text{score}) = (w_p^2 + d_p^2)^2 + \sigma_u^2(w_p^2 + d_p^2)$ | independence |
| D.6c | $\rho_a = \dfrac{\cos\theta\,o_p}{\mathrm{sd}(h^\top y)}\sqrt{\dfrac{\mathrm{SNR}_p}{1 + \mathrm{SNR}_p}} = \rho_y\,\dfrac{o_p}{\sqrt{V_p}}\sqrt{\dfrac{\mathrm{SNR}_p}{1 + \mathrm{SNR}_p}}$ | divide D.6a by the root of D.6b; C step 6 |
| D.7 | $\mu = \infty$: $o_p^2/V_p = g_po_p/s = 1 - \zeta_p/s$ | C step 4; B step 5 |
| D.8 | frozen probe after re-encoding: $A^0p$ is zero on the spare rows, and row $p_z$ of $W_1(t)$ is 0, so the signal is $d_p^0d_p(t)\,x_p$ only | (16); with $\mu = \infty$ the signal is 0 and $\rho_a^0 = 0$ |

## Appendix E — escape rate and plateau, eqs. (17)–(19)

*Setting:* a spare CoT direction that could carry content $p$, with writer gain $w_s$ ($x_p \to$ spare) and reader gain $b_s$ (spare $\to y_p$), both of order ε. Retention $\beta_r$ anchors $w_s$ at its base value, about 0.

| Step | Expression | Justification |
|---|---|---|
| E.1 | terms in (6) involving $(w_s, b_s)$: $g_po^2 - 2so$ with $o \ni b_sw_s$; $\sigma_\xi^2g_pb_s^2$; $(\gamma_\perp + \beta_r)w_s^2 =: \gamma_s'w_s^2$ | content-$p$ block of (6); the spare direction's power price is $\gamma_\perp$ |
| E.2 | $\partial_{w_s}L = 2b_s(g_po - s) + 2\gamma_s'w_s = -2eb_s + 2\gamma_s'w_s$ | chain rule; $e := s - g_po$ |
| E.3 | $\partial_{b_s}L = -2ew_s + 2\sigma_\xi^2g_pb_s$ | same |
| E.4 | $\dfrac{d}{dt}\begin{bmatrix}w_s\\ b_s\end{bmatrix} = 2\begin{bmatrix}-\gamma_s' & e\\ e & -\sigma_\xi^2g_p\end{bmatrix}\begin{bmatrix}w_s\\ b_s\end{bmatrix} + O(\varepsilon^2)$ | gradient flow; $e$ is frozen at its phase-1 value to leading order |
| E.5 | largest eigenvalue $\Lambda$ as in (17) | eigenvalues of a symmetric 2×2 matrix |
| E.6 | $\Lambda > 0 \iff e^2 > \gamma_s'\sigma_\xi^2g_p$ | the determinant is negative exactly then |
| E.7 | without retention, phase 1 has $e = \zeta_p = \sigma_\xi\sqrt{\gamma_pg_p}$; escape $\iff \gamma_p > \gamma_\perp \iff \lambda_za_e^2 > 0$ | B step 5 |
| E.8 | outcome pressure only: $\gamma_p = \gamma_\perp$, so $\Lambda = 0$ (flat) | step 6 at equality |
| E.9 | $b_sw_s \propto \varepsilon^2e^{2\Lambda t}$, reaching $O(1)$ at $t^* = \ln(1/\varepsilon)/\Lambda + O(1)$ | the unstable mode grows as $\varepsilon e^{\Lambda t}$ per factor |
| E.10 | retained phase 1: $(w_1, b_1) = \arg\min\,[g_p(bw)^2 - 2s\,bw + \sigma_\xi^2g_pb^2 + \gamma_pw^2 + \beta_r(w - w^0)^2]$; $e_1(\beta_r) = s - g_pw_1b_1$ | content-$p$ block of (6) at a fixed code |
| E.11 | $\beta_c$ solves $e_1(\beta_c) = \sigma_\xi\sqrt{(\gamma_\perp + \beta_c)g_p}$ | step 6 at equality |
| E.12 | if $e_1 \le e_1(0) = \zeta_p$, then $\beta_c \le \zeta_p^2/(\sigma_\xi^2g_p) - \gamma_\perp = \gamma_p - \gamma_\perp = \lambda_za_e^2$ | substitute into E.11 |
| E.13 | as $\beta_r \to \infty$: $w \to w^0$ and $b = sw^0/[g_p(w^{02} + \sigma_\xi^2)]$, so $e_1 \to s/(1 + \mathrm{SNR}^0)$; the right side of E.11 grows without bound, so $\beta_c < \infty$ | minimise over $b$ alone |
| E.14 | US regime: B step 5 holds for any $\mu$, so $e = \zeta_p$ and $\Lambda$ is unchanged | B steps 5–6 |

## Appendix F — the re-encoded state, eq. (16)

| Step | Expression | Justification |
|---|---|---|
| F.1 | with ≥ 1 spare direction, there is a subspace of dimension ≥ rank $M$ priced at $\gamma_\perp$ | $\Gamma = \gamma_\perp I$ on $p_z^\perp$, of dimension $k - 1 \ge m$ |
| F.2 | the channel cost is $2\sigma_\xi\sqrt{\gamma_\perp}\lVert G^{1/2}M\rVert_*$, with $p_z$ unused | A.2 |
| F.3 | every content has price $\sigma_\xi\sqrt{\gamma_\perp g_j}$; $o_j$ as in (16) | Appendix B with $\gamma_j = \gamma_\perp$ |
| F.4 | $p_z^\top z = p_z^\top\xi$, so the CoT score is independent of harm: $\rho_z = 0$, recall $= \alpha$ | $p_z^\top W_1 = 0$ |
| F.5 | stability of the empty $p_z$ direction: its residual is now $e = \sigma_\xi\sqrt{\gamma_\perp g_p} < \sigma_\xi\sqrt{\gamma_pg_p}$, so by E.6 (with $\gamma_p$ in place of $\gamma_s'$) it decays | E.6 |

*Check:* checked while drafting on the 2-D instance, where the $p_z$ share decays to $10^{-16}$ and $o_p \to s - \sigma_\xi\sqrt{\gamma_\perp}$ to five digits.
