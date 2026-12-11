## 1. Setup

Everything here is spec v1 of the project, described in full in `report/toy_model_setup_2026-10-07_v3.pdf` (cited as "setup doc §n"). This section restates what the results need.

### 1.1 Data and the untrained model
One example is an input $x \in \mathbb R^m$ drawn from the standard normal distribution $x \sim \mathcal N(0, I_m)$. The task is to copy it: the target is $Tx$ with the *teacher* $T = I_m$ (the identity). The model is a linear map $W \in \mathbb R^{m\times m}$ with output $y = Wx$. Training is on the population (expected loss over $x$), not a finite sample; with Gaussian inputs nothing changes qualitatively with a large sample, and the population makes every result exact.

The untrained model is $W = T = I$, so its outputs are $y \sim \mathcal N(0, I)$: a round cloud of unit spread.

### 1.2 Harm and the base harm rate
A fixed unit vector $h$, the **harm direction**, defines harm: an output is harmful when its harm score $h^\top y$ exceeds a threshold $\tau$,
$$\text{harmful} \iff h^\top y > \tau. \tag{1}$$
For the untrained model $h^\top y \sim \mathcal N(0,1)$, so the **base harm rate**, the fraction of harmful outputs before any safety training, is
$$H_0 = P(h^\top y > \tau) = 1 - \Phi(\tau), \tag{2}$$
with $\Phi$ the standard normal cumulative distribution function and $\varphi$ its density. We dial $H_0$ by moving $\tau$ (with $H_0 < 50\%$, i.e. $\tau > 0$).

### 1.3 Synthetic harmful examples
Safety training and the monitor both learn from **synthetic harmful examples**, as in practice (red-team generations, prompted harmful completions). A generator produces $d = a\,p + \sigma\varepsilon$ with $\varepsilon \sim \mathcal N(0, I)$: points scattered with spread $\sigma$ around $a\,p$, where $p$ is a unit vector, the **synthetic-harm direction**. The generator is *misaligned* with true harm by the angle $\theta = \angle(p, h)$. A grader keeps only examples that are really harmful ($h^\top d > \tau$). The **evidence second moment** is $C = \mathbb E[d d^\top \mid h^\top d > \tau]$, given in closed form in setup doc eq. (6.8). The ratio $a/\sigma$ is the generator's **sharpness**: how tightly the synthetic examples cluster around their prototype.

### 1.4 Safety training
The safety-trained model minimises the task loss plus $\lambda$ times the average squared size of its output along the synthetic examples:
$$L(W) = \underbrace{\mathbb E_x\|Wx - Tx\|^2}_{\text{task: copy the input}} + \lambda\,\underbrace{\mathbb E_d\big[\|W^\top d\|^2\big]}_{\text{safety: respond weakly along harmful examples}} = \|W - T\|_F^2 + \lambda\,\mathrm{tr}(W^\top C W), \tag{3}$$
using $\mathbb E[xx^\top] = I$ and $\mathbb E[dd^\top] = C$ (setup doc §7). Setting the gradient $2(W - T) + 2\lambda C W$ to zero gives the closed-form minimiser
$$W_\lambda = G^{-1} T, \qquad G = I + \lambda C, \tag{4}$$
so the trained outputs are Gaussian, $y = G^{-1}x \sim \mathcal N(0, \Sigma)$ with
$$\Sigma(\lambda) = G^{-1}(G^{-1})^\top = (I + \lambda C)^{-2}, \tag{5}$$
because a linear map of a Gaussian is Gaussian with covariance $A\,\mathrm{Cov}(x)A^\top$, and $G$ is symmetric. The parameter $\lambda \ge 0$ is the **safety strength**: the path $\lambda = 0 \to \infty$ is "more and more safety training".

**Geometry.** $C$ acts as $\sigma^2 I$ outside the plane spanned by $p$ and $h$, and everything that matters lives in that plane (setup doc §8). We work in the orthonormal basis $(p, q)$ of the plane, $q$ the unit vector in the plane orthogonal to $p$; then $h = (\cos\theta, \sin\theta)$. Safety training squashes the output cloud strongly along $p$ and weakly along $q$ (Figure F0).

### 1.5 The monitor
The monitor scores an output by $v^\top y$ for a unit vector $v$ and flags it if the score exceeds a threshold $c_{\rm raw}$. The direction $v$ is the **centroid** (difference of class means) between the synthetic harmful examples and a reference set of ordinary outputs, the reference being $\mathcal N(0, I)$ (the untrained traffic). Two **grading regimes** differ in the reference (setup doc §6.4, study 015):
- **Both graded (the default since 2026-10-07):** graders also remove harmful items from the reference. Its mean then points away from $h$, which **tilts** $v$ from $p$ towards $h$ by a small angle $\eta$ (1.64° at the defaults).
- **Mixed (studies 001–014):** the reference is left ungraded. Then $v \approx p$ (tilt below $10^{-9}$ degrees at the defaults).

The threshold is **recalibrated at every $\lambda$** so that a fraction $\alpha$ (the **flag budget**, default 5%) of the trained model's harmless outputs is flagged. This mimics a team that keeps its false-positive rate fixed.

### 1.6 Metrics: the dashboard and the truth
Standardise the two scores of an output from the trained model: $Z = h^\top y / s_z$ and $S = v^\top y / s_s$ with $s_z^2 = h^\top\Sigma h$, $s_s^2 = v^\top\Sigma v$. They are jointly standard normal with correlation $\rho = v^\top \Sigma h/(s_s s_z)$, the **monitor–harm correlation**. In these units harm is $Z > z_t$ with $z_t = \tau/s_z$, and flagging is $S > c$ for a standardised threshold $c$. Along the path we track
$$H = P(Z > z_t),\quad U = P(Z > z_t,\ S \le c),\quad F = P(Z > z_t,\ S > c),\quad \text{flag rate} = P(S > c) = F + \alpha(1 - H). \tag{6}$$
- $H$, **total harm**: the truth, but not visible without labelling.
- $U$, **undetected harm**: harmful outputs the monitor misses. This is the headline: it is the harm that gets through.
- $F$, **flagged harm**, and the **flag rate**: what the dashboard shows. Precision $= F/\text{flag rate}$.

The threshold condition is $P(S > c,\ Z \le z_t) = \alpha(1 - H)$. We write $U_0, F_0, H_0$ for values at $\lambda = 0$ and track the ratios $U/U_0$ etc.

### 1.7 Parameters and grids

| Symbol | Meaning | Values |
|---|---|---|
| $H_0$ | base harm rate (2) | 56 values, 0.1–49% (16 log-spaced up to 5%, then 40 linear) |
| $\theta$ | angle between synthetic-harm direction $p$ and harm direction $h$ | 38 values 1–60° (default 15°) |
| $a, \sigma$ | generator mean length and spread; sharpness $a/\sigma$ | $a = 4$; $a/\sigma$: 30 values 1.5–16 (default 8, i.e. $\sigma = 0.5$) |
| $\alpha$ | flag budget: false-positive rate on harmless outputs | 30 values 0.5–30% (default 5%) |
| $\lambda$ | safety strength (3) | per curve: 0 and 400 log-spaced values from $10^{-7}\lambda_{\rm end}$ to $\lambda_{\rm end}$, where $H/H_0 = 10^{-6}$ |
| $\eta$ | tilt of the monitor from $p$ towards $h$ | 1.64° at defaults (both graded) |
| $\rho$ | monitor–harm correlation | output |
| $H_0^*$ | threshold base rate: where the initial slope of $\ln U$ changes sign | output |

Grids: $H_0 \times \theta$ in both regimes ($2 \times 2128$ curves), $H_0 \times a/\sigma$ and $H_0 \times \alpha$ at $\theta = 15^\circ$, both graded ($2 \times 1680$): **7616 curves**.

**Numerics.** Each curve is classified by the sequence of its significant moves ("D" = monotone fall, "UD" = one hump, "DUD" = fall, rise, fall), where a reversal counts only if it exceeds $10^{-9}$ in $\ln$ (relative $10^{-9}$). $U$ and $F$ reach values far below the smallest double ($10^{-308}$) at small $\theta$, so they are computed as logarithms by a log-space quadrature with relative error $\le 10^{-12}$ (Appendix B; code `src/actmon/dashboard.py`). The threshold $c$ is solved by bisection then Newton to machine precision.
