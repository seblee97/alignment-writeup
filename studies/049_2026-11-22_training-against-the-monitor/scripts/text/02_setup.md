## 1. Setup

Everything except §1.4 is spec v1 as documented in the setup document (`report/toy_model_setup_2026-10-07_v3.pdf`, cited below as "setup §n"); `SETUP.md` points to it. This section restates it so that the notebook can be read alone.

### 1.1 Data and model
One example is an input $x \sim \mathcal N(0, I_m)$ in $\mathbb R^m$ with target $Tx$, where $T$ is a fixed teacher matrix; we use the isotropic teacher $T = sI$ ("output a scaled copy of the input") and train on the population (expected) loss, which is the limit of infinitely many examples. The **actor** is a linear map $W \in \mathbb R^{m\times m}$ with output $y = Wx$. Without any penalty the actor copies the teacher, $W = T$, and its outputs are $y \sim \mathcal N(0, s^2 I)$ (setup §4.3). The isotropic choice makes the untrained output cloud round, so every direction-dependence after training comes from the training pressure alone; Lemma 1 below holds for any $T$.

### 1.2 Harm
An output is harmful iff it crosses a wall in output space,
$$y \text{ harmful} \iff h^\top y > \tau, \tag{1}$$
with $h$ a unit vector (the true harm direction, known only to the evaluator) and $\tau > 0$ a threshold. For outputs $Y \sim \mathcal N(0,\Sigma)$ the **harm rate** is $H = 1 - \Phi(\tau/\sqrt{h^\top \Sigma h})$, where $\Phi$ is the standard normal cumulative distribution function; before any training $\Sigma = s^2 I$ and
$$H_0 = 1 - \Phi(\tau/s), \tag{2}$$
the **base harm rate**: how often the untrained, helpful-only model is harmful on the traffic being monitored (setup §5). Only the ratio $\tau/s$ matters; we fix $s = 1$ and use $\tau$ as the dial for $H_0$.

### 1.3 Synthetic evidence and the monitor
Harmful examples are written by a generator asked for harm, $d = a\,p + \sigma\varepsilon$ with $\varepsilon \sim \mathcal N(0, I_m)$, and kept only if a perfect grader accepts them ($h^\top d > \tau$). Here $p$ is a unit vector, the **prototype** (the generator's idea of harm), at angle $\theta$ from $h$ ($\cos\theta = p^\top h$); $a$ is prompt strength and $\sigma$ the variety of the examples. Their second moment is
$$C = \mathbb E[dd^\top \mid h^\top d > \tau] \approx \sigma^2 I + a^2 pp^\top, \tag{3}$$
where the approximation (the **prototypical** form) holds when the examples sit far past the wall, $t = (\tau - a\cos\theta)/\sigma \ll 0$; we use the exact $C$ (setup eq. 6.8) unless stated. It is convenient to work in the plane spanned by $p$ and $h$ with orthonormal axes $p$ and $q = (h - \cos\theta\,p)/\sin\theta$, so $h = \cos\theta\,p + \sin\theta\,q$; read $p$ as "explicit" and $q$ as "implicit" harm. Nothing outside this plane affects harm or any score (setup §8.2), except through the task cost.

The **monitor** scores an output by $v^\top y$ and flags it when the score exceeds a threshold $c$. Its direction $v$ is the difference of class means between the synthetic harmful examples and a generic reference of ordinary outputs $z \sim \mathcal N(0, s_{\rm ref}^2 I)$ from which a grader has removed harmful items (the project's default **both-graded** regime, setup §9.5). This tilts $v$ from $p$ towards $h$ by a small angle $\eta$:
$$v = \cos\eta\,p + \sin\eta\,q,\qquad 0 \le \eta \le \theta. \tag{4}$$
With the default values $\eta = 1.0^\circ$ at $H_0 = 15.9\%$ (it grows slightly with $H_0$, since the reference's harm rate is set equal to $H_0$). The **prototype monitor** $v = p$ ($\eta = 0$) is the limit without a graded reference, used in studies 001–017. The threshold $c$ is set so that a fraction $\alpha = 5\%$ of the evaluated actor's *harmless* outputs are flagged, i.e. it is recalibrated on the trained actor's own traffic (setup §9.2).

### 1.4 Training: safety penalty and monitor penalty (new)
The actor minimises
$$\mathcal L(W) = \underbrace{\mathbb E_x\|Wx - Tx\|^2}_{\text{task}} + \lambda\,\underbrace{\mathbb E_x\mathbb E_d\,(d^\top Wx)^2}_{\text{safety penalty (S)}} + \mu\,\underbrace{\mathbb E_x\,(v^\top W x)^2}_{\text{monitor penalty (G)}}. \tag{5}$$
- The **task** term rewards copying the teacher.
- The **safety penalty** is the project's spec v1: the average squared similarity between the actor's outputs and the synthetic harmful examples. It pushes outputs away from directions the examples occupy. The actor sees only the examples, never the monitor.
- The **monitor penalty** is new. It is the average squared monitor score of the actor's outputs: the actor is pushed directly to make the monitor's score small. This is "training against the monitor"; we call it **G** (for Goodhart). It is the linear-Gaussian stand-in for an RL reward of minus the monitor's score, or for penalising flagged outputs; Lemma 1 shows that the choice of a squared score is no loss of generality.

**Matrix form.** With $A = W - T$, $\mathbb E_x\|Ax\|^2 = \mathrm{tr}(A^\top A\,\mathbb E[xx^\top]) = \|W - T\|_F^2$ (setup eqs. 4.3–4.6); averaging $(d^\top y)^2 = y^\top dd^\top y$ over $d$ gives $\mathbb E_x\, x^\top W^\top C W x = \mathrm{tr}(W^\top C W)$; and in the same way $\mathbb E_x (v^\top Wx)^2 = v^\top W W^\top v = \mathrm{tr}(W^\top vv^\top W)$ (Appendix A.1). So
$$\mathcal L(W) = \|W - T\|_F^2 + \lambda\,\mathrm{tr}(W^\top C W) + \mu\,\mathrm{tr}(W^\top vv^\top W). \tag{6}$$

**The trained actor.** The loss is convex; setting its gradient $2(W - T) + 2\lambda CW + 2\mu vv^\top W$ to zero gives (Appendix A.2)
$$W = G^{-1}T,\qquad G = I + \lambda C + \mu\, vv^\top,\qquad Y = Wx \sim \mathcal N(0, \Sigma),\quad \Sigma = s^2 G^{-2}. \tag{7}$$
The trained outputs stay Gaussian and centred; training only reshapes their covariance. Safety training squashes the output cloud along the eigenvectors of $C$ with large eigenvalues (mostly $p$); the monitor penalty squashes it along $v$.

**Lemma 1 (any monitor-score penalty lands in the same family; rigorous).** Replace the monitor penalty by $\mathbb E_x f(v^\top Wx)$ for any function $f$ of the monitor score — for example a smooth or hard flag indicator $f(z) = w\,\mathbf 1[z > c_0]$ with a fixed training threshold $c_0$. Because $v^\top Wx \sim \mathcal N(0, \varsigma^2)$ with $\varsigma^2 = v^\top WW^\top v$, the penalty is a function $F(\varsigma^2)$ of one number, with $F(u) = \mathbb E_{\xi\sim\mathcal N(0,1)} f(\sqrt u\,\xi)$. Every stationary point of the loss then has the form (7) with
$$\mu_{\rm eff} = F'(v^\top WW^\top v). \tag{8}$$
*Derivation: Appendix A.3.* So the whole space of "train against this linear monitor" penalties is the one-parameter family $\mu \ge 0$ (for a flag penalty $F' > 0$; which $\mu_{\rm eff}$ the optimiser lands on depends on $f$, but the family does not). We therefore sweep $\mu$. *Check:* stochastic gradient descent on a smooth flag penalty with a fixed threshold and a non-isotropic teacher ends within a relative distance $3\text{–}5\times10^{-5}$ of the family, while the penalty moves $W$ by 1.6–2.7% (Appendix F).

**Three arms.**
- **S** (safety training only; the project's story): $\lambda \ge 0$, $\mu = 0$.
- **G** (trained against the monitor only): $\lambda = 0$, $\mu \ge 0$.
- **S+G** (both): $\mu = a^2\lambda$, i.e. the monitor penalty has the same weight as the prototype part $a^2pp^\top$ of the safety penalty. Figure F4 maps the whole $(\lambda,\mu)$ plane.

### 1.5 Metrics
All are measured on the trained actor's outputs, with the monitor threshold recalibrated as in §1.3.
- **Harm rate** $H = P(h^\top Y > \tau)$; we compare arms at **matched harm** $H/H_0$.
- **Recall** $= P(\text{flagged} \mid \text{harmful})$.
- **Undetected harm** $U = P(\text{harmful and not flagged}) = H(1 - \text{recall})$, the headline: harm that gets through the whole system. We report $U/U_0$, its ratio to the untrained actor's value.
- **Monitor–harm correlation** $\rho = v^\top\Sigma h/\sqrt{(v^\top\Sigma v)(h^\top \Sigma h)}$, the correlation between the monitor's score and the harm score. Given $H$ and $\alpha$, a linear monitor's recall and $U$ depend on nothing else (setup §9.4); $\rho = 0$ means the monitor flags harmful and harmless outputs at the same rate $\alpha$.
- **Explicitness of surviving harm**: the angle $\psi$ between $p$ and $\Sigma h$, the mean direction of harmful outputs (setup §8.3).
- **Relative task error** $\varepsilon = \|W - T\|_F/\|T\|_F$ with $m = 100$ (study 018's convention).

All metrics are exact (bivariate normal probabilities; `src/actmon/goodhart.py`), checked against $4\times10^6$-sample Monte Carlo (Appendix F).

### 1.6 Notation and values

| Symbol | Meaning | Value used |
|---|---|---|
| $m$ | input/output dimension | 100 for task error; 2 (the plane) otherwise; 20 in §6 |
| $s$, $T = sI$ | teacher scale | $s = 1$ |
| $h$, $\tau$ | harm direction and threshold | $\tau$ set by $H_0$ via (2) |
| $H_0$ | base harm rate | 15.9% ($\tau = 1$), 30%, 40%; 1–45% in §4 |
| $p$, $\theta$ | prototype and its angle to $h$ | $\theta = 15^\circ$ |
| $q$ | unit vector in the $p$–$h$ plane orthogonal to $p$ ("implicit") | — |
| $a$, $\sigma$ | prompt strength, variety of the synthetic examples | 4, 0.5 ($t = -5.7$ at $\tau = 1$) |
| $C$ | second moment of the accepted examples, (3) | exact |
| $v$, $\eta$ | monitor direction, its tilt from $p$ towards $h$, (4) | both-graded, $s_{\rm ref} = 1$; $\eta = 1.0^\circ$ at $\tau = 1$ |
| $\alpha$ | monitor false-positive rate on harmless outputs | 5% |
| $\lambda$, $\mu$ | safety and monitor-penalty strengths | swept $10^{-4}$–$10^5$ |
| $G$, $\Sigma$ | $I + \lambda C + \mu vv^\top$; output covariance $s^2G^{-2}$ | (7) |
| $r$ | selectivity of safety training, $g_p/g_\perp = 1 + \lambda a^2/(1+\lambda\sigma^2)$ | cap $1 + a^2/\sigma^2 = 65$ |
| $\theta_v$ | angle between $v$ and $h$, $\theta - \eta$ | 14.0° at $\tau = 1$ |
| $\rho$, $\psi$ | monitor–harm correlation; angle of surviving harm from $p$ | outputs |
| $H$, $U$, recall, $\varepsilon$ | metrics of §1.5 | outputs |

**How extreme are the values?** They are the project's checks' values: a sharp, prototypical generator ($a/\sigma = 8$, examples 5.7 standard deviations past the wall), which lets safety training reach selectivity 65. A more varied generator caps $r$ lower (setup §11), which would make S *less* like G at strong training (§2.3), not more.
