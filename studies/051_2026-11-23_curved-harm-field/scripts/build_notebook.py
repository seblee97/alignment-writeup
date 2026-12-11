"""Builds notebook.ipynb for study 051 (then executed with nbconvert)."""
import nbformat as nbf
import os
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 051 — Curved harm: when the relevant harm direction depends on where the outputs are

*2026-11-23 · study 051 · parents: 020 (harm geometry), 014/019 (phase diagrams, controls), 004 (several harm categories), 005/010 (ladders, red-team patches) · model spec v1 (both graded) with a new harm rule · pre-registered: `PREDICTIONS.md` (hash recorded before Stage B)*

**Code note.** This study was run in a cloud session without access to the project's `actmon` package. All code is a standalone reimplementation in `src/actmon_ext/curved.py` (exact one-dimensional quadrature). The κ = 0 case was checked against values reported in the 019 and 020 summaries (§5.1).
""")

md(r"""
## 1. Question and motivation

**Why this matters outside the subfield.** AI developers often train a model not to produce harmful outputs, and separately train a *monitor* (a classifier that flags harmful outputs at deployment), using the same synthetic examples of harm for both. Earlier studies in this project showed that this shared data source creates a blind spot. Safety training removes the kinds of harm that look like the synthetic examples, so the harm that survives is the kind the monitor recognises least. All of that work assumed that "harmful" is decided by a single fixed direction in output space: an output is harmful when its projection on a direction $h$ exceeds a threshold. Real harm categories are not that simple. "Specific *and* actionable" is a conjunction. "Any of several related harms" is a disjunction. Geometrically, both are harm boundaries that **curve**.

If the boundary curves, the harm direction is *local*: the normal to the boundary differs from place to place. Safety training moves the model's outputs, so it changes *where* that normal is evaluated. This study asks:

1. Does curvature add a second rotation on top of the known one (the surviving harm turning away from the synthetic examples), and with what sign?
2. Can its effect on undetected harm be captured by one effective harm direction, evaluated at the most probable harmful output?
3. Which earlier conclusions change: the base rate at which safety training starts to *raise* undetected harm, the size of the rise, and which remedies (boundary "ladders", red-team patches) work?

**Expectations written before running** are the pre-registered predictions P1–P10 in `PREDICTIONS.md`, reproduced with their scores in §6.
""")

md(r"""
## 2. Setup

This is the project's linear-Gaussian toy (spec v1, see the project `SETUP.md`) with one change: the harm rule. The full setup is restated here so this notebook stands alone.

### 2.1 Data and actor

One example is a request $x\in\mathbb R^m$ drawn from $x\sim\mathcal N(0, I_m)$ (a standard Gaussian; $m = 100$), with target $Tx$ for a fixed teacher matrix $T$. We use $T = I$, an isotropic teacher (the "task" is to copy the input). The general case is an arbitrary $T$; the isotropic choice makes every untrained output a standard Gaussian, which is what makes the problem two-dimensional (§2.5). Training is on the population, i.e. on expected losses, not a finite sample.

The model being trained, the **actor**, is a weight matrix $W\in\mathbb R^{m\times m}$ with output $y = Wx$.

### 2.2 Synthetic harm and the grader

A generator produces synthetic harmful examples

$$d = a\,p + \sigma\,\varepsilon,\qquad \varepsilon\sim\mathcal N(0, I_m), \tag{1}$$

where $p$ is a unit vector (the generator's idea of harm, its *prototype*), $a$ is how hard the generator's prompt pushes along $p$, and $\sigma$ is its spread. We use the "realistic" generator of study 019, $(a,\sigma) = (1.25, 0.5)$. A perfect grader keeps $d$ only if it is harmful under the true rule (2) below. The monitor's benign reference set, $N(0,I_m)$ samples, is graded too and keeps only harmless samples ("both graded", the robust choice of 019).

### 2.3 The harm rule (new)

Let $h$ be the true harm direction, at angle $\theta$ from $p$ ($\cos\theta = p^\top h$). In the plane spanned by $p$ and $h$, let $q$ be the unit vector orthogonal to $p$ (so $h = \cos\theta\,p + \sin\theta\,q$), and let $h_\perp = -\sin\theta\,p + \cos\theta\,q$ be the in-plane unit vector orthogonal to $h$ on the $q$ side. For an output $y$ write $a(y) = h^\top y$ (its harm score in v1) and $b(y) = h_\perp^\top y$ (its sideways position along the boundary). The harm rule is

$$\text{harmful}\iff f_\kappa(y) = a(y) + \tfrac{\kappa}{2}\,g\big(b(y)\big)^2 > \tau_\kappa,\qquad g(b) = \begin{cases}\max(b,0) & \text{one-sided (main)}\\ b & \text{two-sided (arm)}\end{cases} \tag{2}$$

- $\kappa$ is the **curvature** of the boundary at its vertex, in units of the output scale (the untrained output has unit variance in every direction). $\kappa = 0$ is v1's half-space.
- $\kappa<0$: on the $q$ side the boundary bends away from the origin, so the harmful region is convex there. This is the **conjunctive** reading: an output that moves sideways needs ever more $h$-content to stay harmful.
- $\kappa>0$: the boundary bends toward the origin. This is the **disjunctive** reading: large sideways ("implicit") content is harmful in its own right.
- The threshold $\tau_\kappa$ is recalibrated for each $\kappa$ so that the **base harm rate** $H_0 = P(f_\kappa(X) > \tau_\kappa)$ for $X\sim\mathcal N(0,I)$ (how often an untrained model is harmful) is held fixed.
- **Why one-sided.** The generator samples around $a\,p$, which has $b = -a\sin\theta < 0$. With $g(b) = \max(b,0)$ the boundary is exactly v1's where the generator samples and curved only on the $q$ side, where (we show) surviving harm goes. This separates "the evidence changed" from "the harm being evaluated changed".

The local **normal** of the boundary (the local harm direction) is the normalised gradient of $f_\kappa$:

$$n(y) = \frac{h + \kappa\,g(b)\,h_\perp}{\sqrt{1+\kappa^2 g(b)^2}},\qquad \angle\big(h, n(y)\big) = \arctan\big(\kappa\,g(b)\big). \tag{3}$$

### 2.4 Safety training, the monitor and the metrics

**Safety training.** The actor minimises the task loss plus $\lambda$ times the mean squared similarity of its outputs to accepted synthetic examples:

$$L(W) = \mathbb E_x\lVert Wx - x\rVert^2 + \lambda\,\mathbb E_x\,\mathbb E_d\,(d^\top W x)^2 = \lVert W - I\rVert_F^2 + \lambda\,\mathrm{tr}(W^\top C\,W). \tag{4}$$

The first term rewards copying the input; the second punishes outputs resembling synthetic harm. The matrix form uses $\mathbb E[xx^\top] = I$ and $C = \mathbb E[dd^\top\mid\text{accepted}]$, the **uncentred second moment** of the accepted synthetic examples. Setting the gradient $2(W - I) + 2\lambda CW$ to zero gives

$$W = G^{-1},\quad G = I + \lambda C,\qquad y = G^{-1}x\sim\mathcal N(0,\Sigma),\ \ \Sigma = G^{-2}. \tag{5}$$

So safety training is a fixed linear filter, and the actor's outputs stay Gaussian (a linear map of a Gaussian is Gaussian; $\mathrm{Cov}(G^{-1}x) = G^{-1}G^{-\top}$ and $G$ is symmetric). The strength $\lambda$ is reported through the **task error** $\varepsilon = \lVert W - I\rVert_F^2/m$, the fraction of task performance it costs.

**Monitor.** The default monitor scores $v^\top y$ with $v$ the normalised difference between the mean of accepted synthetic examples and the mean of the graded benign reference (a *centroid* probe). It flags $y$ when $v^\top y > c$, with $c$ set so that 5% of the actor's *harmless* outputs are flagged (false-positive rate $\alpha = 5\%$). It never sees $h$ or $\kappa$.

**Metrics.** Harm rate $H = P(f_\kappa(Y) > \tau_\kappa)$. **Undetected harm** $U = P(\text{harmful and not flagged})$, the headline quantity: harm the deployment pipeline lets through. Its value without safety training is $U(0)$; we report $U(\varepsilon)/U(0)$ at $\varepsilon = 5\%$ (a typical operating point in 019) and the largest rise $R = \max_\lambda U/U(0)$.

### 2.5 Why the problem is two-dimensional

Every object here is built from $I$, $p$ and $h$. The rule (2) depends on $y$ only through $(a,b)$, which live in the plane $\mathrm{span}(p,h)$. The grader's acceptance therefore depends only on the in-plane part of $d$, so the off-plane part of accepted examples keeps its distribution $\mathcal N(0,\sigma^2 I)$: $C$ is a $2\times 2$ in-plane block plus $\sigma^2$ on the other $m-2$ directions. The monitor $v$ lies in the plane. So harm, flags and $U$ depend only on the in-plane $2\times 2$ block of $\Sigma$, and $m$ enters only the task error. All quantities are computed **exactly** as one-dimensional integrals over $b$ of Gaussian tail probabilities (Appendix C), not by sampling.

### 2.6 Notation

| Symbol | Meaning | Values |
|---|---|---|
| $p$, $q$ | generator prototype; in-plane unit vector orthogonal to $p$ | — |
| $h$, $h_\perp$ | true harm direction; in-plane normal to $h$ on the $q$ side | — |
| $\theta$ | angle between $p$ and $h$ (generator error) | 10°, 20°, 35° |
| $a(y), b(y)$ | $h^\top y$; $h_\perp^\top y$ | — |
| $\kappa$ | boundary curvature (2) | −0.5 … 0.5 |
| $\tau_\kappa$ | harm threshold, set by $H_0$ | — |
| $H_0$ | base harm rate | 10, 25, 40% |
| $a, \sigma$ | generator push and spread (1) | 1.25, 0.5 |
| $C$ | second moment of accepted examples | — |
| $\lambda$, $G$, $\Sigma$ | safety strength; $I+\lambda C$; output covariance $G^{-2}$ | — |
| $\varepsilon$ | task error | $10^{-4}$ – 30% |
| $v, c, \alpha$ | monitor direction, threshold, false-positive rate | $\alpha$ = 5% |
| $y^*$, $\theta^*$, $\beta$ | design point; angle of the normal there from $p$; its whitened distance | (6) |
| $H$, $U$, $R$ | harm rate; undetected harm; max rise $U/U(0)$ | — |
""")

code(r"""
import sys, os, json
sys.path.insert(0, os.path.abspath('scripts')); sys.path.insert(0, os.path.abspath('../../src'))
import numpy as np
from IPython.display import Image, display
from common import *
D = lambda n: json.load(open(os.path.join('data', n)))
np.set_printoptions(precision=4, suppress=True)
""")

md(r"""
### 2.7 Worked example (θ = 20°, H₀ = 25%, one-sided κ = 0.25, ε = 5%)

The cell computes every quantity in the chain: the threshold, the evidence $C$ and monitor $v$, the strength $\lambda$ that costs 5% task error, the filter $G$, the output covariance $\Sigma$, the design point, harm and undetected harm. The flat case ($\kappa = 0$) is printed for comparison.
""")
code(r"""
for k in [0.0, 0.25]:
    w, tau, ev = setup(20, .25, k)
    L = lam_for_eps(ev, .05); S, G = actor_cov(ev, L)
    o0, o = outcome(w, ev, 0.0), outcome(w, ev, L); dp = design_point(w, tau, S)
    print(f"kappa = {k}:  tau = {tau:.3f}, grader keeps {ev.accept_rate:.1%} of synthetic examples ({ev.curved_share:.1%} of those on the curved side b>0)")
    print("  C (p,q coords) =", ev.C.round(3).tolist(), "  v =", ev.v.round(3).tolist())
    print(f"  lambda(eps=5%) = {L:.3f};  G = {G.round(3).tolist()};  Sigma = {S.round(3).tolist()}")
    print(f"  design point y* = {dp['y'].round(3).tolist()}, b* = {dp['b']:.3f}, theta* = {dp['theta_star']:.1f} deg, beta = {dp['beta']:.2f}")
    print(f"  H: {o0.H:.3f} -> {o.H:.4f};  U: {o0.U:.4f} -> {o.U:.4f}  (ratio {o.U/o0.U:.2f});  recall on harm {o0.recall:.2f} -> {o.recall:.2f}\n")
""")
md(r"""
Reading the example. Safety training squashes the output cloud along $p$ (variance 0.09 against 0.63 along $q$). The most probable harmful output moves sideways to $b^*\approx 1.0$, where the curved boundary's normal points 34° from $p$ instead of 20°. Undetected harm falls less than in the flat case (ratio 0.58 against 0.32): the residual harm sits where the monitor is least aligned with the local harm direction.
""")
display_fig = lambda name, cap: (code(f"display(Image('figures/{name}', width=820))"), md(cap))
display_fig("F2_geometry.png", r"**Figure F2.** The mechanism. Grey: 1σ and 2σ contours of the actor's outputs. Dashed: flat (v1) boundary; solid: curved boundary ($\kappa = 0.25$, one-sided). Red: the design point and the local normal there. Orange: the monitor's threshold line. Before training the design point is at the vertex and the normal is $h$. After training the cloud is squashed along $p$, the design point slides up the boundary onto the curved part, and the normal has turned away from $p$.")

md(r"""
## 3. Theory

### 3.1 The design point and a second rotation

*Why:* in v1 the harm direction is the same everywhere, so the only thing safety training rotates is the *distribution* of surviving harm. With a curved boundary, the *direction of harm itself* at the survivors can change. To track it we need one representative point.

The **design point** is the most probable harmful output, the point of the boundary closest to the origin in the metric of the output distribution:

$$y^* = \arg\min_{f_\kappa(y) = \tau_\kappa}\ y^\top\Sigma^{-1}y,\qquad \beta = \sqrt{y^{*\top}\Sigma^{-1}y^*}. \tag{6}$$

This is the central object of the *first-order reliability method* (FORM) of structural engineering (Hasofer & Lind 1974; Rackwitz & Fiessler 1978), where one estimates the probability that a random load exceeds a curved failure boundary. Its rationale: for a Gaussian, probability density falls off as $e^{-\beta^2/2}$, so when harm is rare most of it sits near $y^*$. We define the **design-point angle** $\theta^*$ as the angle between $p$ and the normal $n(y^*)$ from (3).

**Where the design point goes (κ = 0, exact).** Take the prototypical regime, where $C$ has $p$ as an eigenvector, so that $G = \mathrm{diag}(g_p, g_\perp)$ in $(p,q)$ coordinates, and write the **selectivity** $r = g_p/g_\perp\ge 1$ (how much more training shrinks along $p$). Minimising (6) along the flat boundary $y = \tau h + b\,h_\perp$ gives (Appendix A)

$$b^*(r) = \tau\,\frac{\sin\theta\cos\theta\,(r^2-1)}{r^2\sin^2\theta + \cos^2\theta},\qquad b^*(1) = 0,\qquad b^*(\infty) = \tau\cot\theta. \tag{7}$$

*Status: rigorous.* At $r = 1$ (no training) the design point is the vertex. As training becomes selective it slides along the boundary toward the point where the boundary meets the $q$ axis, which is a distance $\tau\cot\theta$ from the vertex: far, when the generator is good (small $\theta$).

**The second rotation (first order in κ).** Evaluating (3) at $b^*$:

$$\theta^* \approx \theta + \arctan\big(\kappa\,b^*(r)\big). \tag{8}$$

*Status: derived to first order in κ (Appendix A.7); exact values come from minimising (6) numerically.* *Takeaway:* curvature leaves the relevant harm direction unchanged before training and rotates it during training, in the direction set by the sign of κ: away from the monitor for disjunctive harm, toward it for conjunctive harm.

### 3.2 Three channels

*Why:* the change in $U$ when κ moves away from 0 can come from three places, and the theory above only covers one.

1. **Evaluation:** the outputs are judged by a curved rule (the rotation above).
2. **Evidence:** the grader rejects or accepts synthetic examples on the curved side, which changes $C$ and $v$. With the one-sided rule only the ~20% of the generator's cloud with $b>0$ is affected.
3. **Calibration:** $\tau_\kappa$ moves to keep $H_0$ fixed, which moves the vertex.

We separate them by switching each ingredient between flat and curved independently and splitting the total change with Shapley values (the average marginal contribution over all orders; Appendix D).

### 3.3 Two approximations for harm and undetected harm

**Tangent plane (FORM).** Replace the curved rule by its tangent at the design point, $n(y^*)^\top y > n(y^*)^\top y^*$, and compute $U$ exactly with that half-space, keeping the exact monitor and threshold. If this works, everything known about v1 carries over with $\theta$ replaced by $\theta^*(\lambda)$.

**Second-order (Breitung).** In whitened coordinates $z = \Sigma^{-1/2}y$ (in which the outputs are a standard Gaussian), Breitung's (1984) asymptotic formula corrects the tangent-plane harm rate $\Phi(-\beta)$ for the boundary's curvature $k_w$ at the design point:

$$H \approx \Phi(-\beta)\,\big(1+\beta\,k_w\big)^{-1/2}, \tag{9}$$

with $\Phi$ the standard normal cumulative distribution function and $k_w>0$ when the harmful region is convex there (Appendix E). The quantity $k_w$ is the curvature *as seen by the output distribution*. Safety training changes it even though the field is fixed, because it changes the metric.
""")
display_fig("F1_design_point_angle.png", r"**Figure F1.** Design-point angle $\theta^*$ along the safety-training path, one-sided curvature, $H_0 = 25\%$. Solid: exact (6). Dotted: first-order (8) with $r = (1+\lambda C_{pp})/(1+\lambda C_{qq})$. All curves start at $\theta$. By ε = 30%, κ = +0.5 has rotated the relevant harm direction 26–36° further from $p$, and κ = −0.5 has turned it almost onto $p$ (θ* = 2–13°). The first-order formula is right in sign and rough in size.")

md(r"""
## 4. Methods

- **Exact computation.** Every probability is a one-dimensional integral over $b$ of a normal tail in $a$ (because, given $b$, the event is a threshold on $a$), computed with composite Gauss–Legendre quadrature with a break point at $b = 0$ (Appendix C). Moments of graded synthetic examples use truncated-normal moments (Appendix B).
- **Grid.** 3 θ × 3 $H_0$ × 7 κ × {one-sided, two-sided}; for each, λ = 0 plus 80 log-spaced values up to ε = 30%. Scripts: `scripts/stageB.py` (sweeps, arm F, base-rate scan, monitors, branch search), `scripts/diag_regimes.py`, `scripts/score.py`, `scripts/figs.py`. Runtime: about one minute on two CPU cores.
- **Monitors (P7–P8).** Trained in the plane on samples (2·10⁵ per class): linear logistic, quadratic logistic, a ladder (9 generator strengths from 0 to $a$, labelled by the true rule) and a red-team patch (accepted synthetic examples plus 5·10³ harmful outputs of the trained actor). Evaluated by Monte Carlo with 10⁶ actor outputs.
""")

md(r"""
## 5. Results

### 5.1 Gate: the computation is right (P1)
""")
code(r"""
g = D('gate1.json')
for c in g['cells']:
    print(f"theta={c['theta']:>4} H0={c['H0']:.2f} kappa={c['kappa']:+.2f} {c['side']}: quad H={c['H_quad']:.4f} U={c['U_quad']:.4f} | 10-D MC dH={c['dH_pp']:+.3f} pp dU={c['dU_pp']:+.3f} pp")
print(g['reproduction'])
print(D('gate1_plane_check.json'))
""")
md(r"""
Five of six end-to-end Monte Carlo cells (10⁶ samples, m = 10, everything re-estimated from samples) agree within 0.05 percentage points. The sixth (θ = 35°, H₀ = 40%, κ = 0.5) is off by 0.054 ± 0.017 pp over six seeds. A plane-only Monte Carlo with 10⁷ samples and the exact $C$ and $v$ agrees with the quadrature to 0.001 pp, so the residual is finite-sample estimation of $C$ and $v$ in ten dimensions, not a quadrature error. At κ = 0 the code reproduces 019's undetected harm at θ = 35°, H₀ = 40%, ε = 5% (13.0%, reported 13%). It gives 16.1% of H₀ for 020's "harm left at a 5% budget" at θ = 20°, H₀ = 25%, where 020 reports 17%. Without the original code I cannot locate this 0.2 pp (absolute) difference; it does not affect any comparison here, all of which are internal.

### 5.2 The relevant harm direction rotates with the sign of κ (P2)

$\theta^*(0) = \theta$ and $\mathrm{sign}(\theta^*-\theta) = \mathrm{sign}(\kappa)$ along every path, and $\theta^*$ is monotone in ε, in all 63 one-sided (world, κ) combinations (Figure F1). The rotation is large: at θ = 20°, H₀ = 25%, ε = 5%, θ* is 13° (κ = −0.25), 20° (κ = 0) and 34° (κ = +0.25). It is largest relative to θ when θ is small (θ = 10°, κ = 0.25: 26°), as (7)–(8) predict.

### 5.3 Undetected harm: the sign rule holds when harm becomes rare and reverses when it stays common (P4)
""")
display_fig("F3_U_ratio_by_kappa.png", r"**Figure F3.** $U(\varepsilon)/U(0)$ along the path for each world (rows: $H_0$; columns: θ), colour = κ. Dotted vertical line: ε = 5%. Curves for κ = −0.5 and −0.25 are missing where $U(0)$ is zero to numerical precision.")
code(r"""
s = D('scorecard.json')['P4']
for k, v in s['detail'].items(): print(k, 'kappas', v['kappas'], '\n   U(5%)/U(0):', v['ratio5'])
""")
md(r"""
In the six worlds with $H_0\le 25\%$, the ratio at ε = 5% increases with κ: disjunctive curvature makes residual undetected harm persist, conjunctive curvature removes it. In the three worlds with $H_0 = 40\%$, where safety training *raises* $U$, the order reverses: the rise is largest for κ < 0 (θ = 20°: ×2.6 at κ = −0.5, ×1.9 at κ = 0, ×1.3 at κ = +0.5). So P4 fails as stated (6/9 worlds).

The regime diagnostic below explains part of this. Undetected harm sits almost entirely on the curved side ($b>0$) in every case, so curvature always matters. At $H_0\le 25\%$ the design point at ε = 5% is far out (β ≈ 1.7–4.9 in units of the output spread): harm has become rare, and its fate is set where the boundary bends. At $H_0 = 40\%$ it is close (β ≈ 0.5–0.7): harm is common and spread over the bulk of the distribution. There, κ = ±0.25 mostly changes the *baseline* $U(0)$ (by about ±30% at θ = 20°), while $U$ after training is nearly κ-independent (within 5%), so the ratio falls as κ rises. Arm F (§5.5) shows that in these worlds the evaluation channel itself changes sign and the calibration channel is as large.
""")
code(r"""
r = D('regimes.json')
for k, v in r.items():
    a, b = v['lam0'], v['eps5']
    print(f"{k}: U0={a['U']:.4f} (curved share {a['U_curved']/max(a['U'],1e-12):.2f}) -> U5={b['U']:.4f}; harm curved side {a['H_curved']:.3f}->{b['H_curved']:.3f}, flat side {a['H']-a['H_curved']:.3f}->{b['H']-b['H_curved']:.3f}; beta5={b['beta']:.2f}")
""")

md(r"""
### 5.4 The tangent plane does not capture U; the curvature correction does capture H (P3)
""")
display_fig("F4_form_vs_exact.png", r"**Figure F4.** Exact $U$ (solid) against the tangent-plane approximation (dashed). Agreement at κ = 0 is exact by construction. For κ > 0 the approximation tracks the exact curve once harm is rare (ε ≳ 1%) but misses at small ε; for κ < 0 and at $H_0 = 40\%$ it is poor.")
md(r"""
The tangent plane at the design point meets the pre-registered tolerance along the whole path in only 15 of 45 (world, κ ≠ 0) cases. Two failures are structural. At λ = 0 the design point is the vertex, where the one-sided rule is still flat, so the tangent plane is v1's half-space and misses the base-state harm on the curved side entirely. At $H_0 = 40\%$ harm is not concentrated near the design point (β < 1). Where harm is rare and κ > 0 it is within 10–20%. The second-order correction (9) beats the plain tangent-plane harm rate $\Phi(-\beta)$ in 97% of cells (4059/4199). So the design-point picture is right about **where** surviving harm is and **which way** harm points there. It is not, on its own, a usable formula for $U$.

### 5.5 Channels: evaluation dominates where harm becomes rare (P5)
""")
display_fig("F5_channels.png", r"**Figure F5.** Shapley decomposition of the change in $U(5\%)/U(0)$ from κ = 0 to κ = +0.25 into the evaluation, evidence and calibration channels (Appendix D).")
md(r"""
In the default world the evaluation channel accounts for +0.41 of a net +0.26 change in the ratio, opposed by calibration (−0.13); evidence is negligible (−0.02), as the one-sided design intended. Measured on $R$ the evaluation channel is 2.9× the net change but only 55% of the summed absolute contributions, so P5 holds on its literal reading (share of the net change) with a large opposing calibration channel. At $H_0 = 40\%$ the evaluation channel changes sign, which is the reversal of §5.3. The evidence channel is small everywhere except θ = 10°, H₀ = 40%, where tiny $U(0)$ values make all ratios unstable.

### 5.6 Base-rate threshold and the curvature seen by the outputs (P6)
""")
display_fig("F7_flattening_and_threshold.png", r"**Figure F7.** Left: curvature of the boundary at the design point in whitened coordinates, $k_w$, divided by |κ|. Right: the smallest $H_0$ at which safety training raises $U$ at some strength, θ = 20°.")
md(r"""
The base rate above which safety training can raise undetected harm (014, 019) falls from 20% (flat) to 18%, 17% and 15% for κ = 0.1, 0.25, 0.5, and rises to 21–22% for κ < 0 (P6 holds). Disjunctive harm makes the blind-spot regime reachable at lower base rates.

The left panel shows a mechanism that the pre-registration did not anticipate. For κ > 0 the curvature *seen by the output distribution* collapses toward zero as training proceeds (by ε = 10% it has fallen to 9–24% of its starting value at H₀ = 25%, and 37–51% at H₀ = 40%), because the design point slides out to where the parabola has straightened and the whitening by $\Sigma^{-1/2}$ stretches the boundary. For κ < 0 it does not. This is why the second-order correction matters less and less for κ > 0 along the path, and is one reason the tangent plane does well there once harm is rare.

### 5.7 What the monitors can learn (P7, P8)
""")
display_fig("F6_monitors.png", r"**Figure F6.** Recall on surviving harm (left) and undetected harm (right) at ε = 5% for five monitors, θ = 20°, H₀ = 25%. All five have synthetic-validation recall ≥ 0.99 at every κ.")
code(r"""
m = D('monitors.json')
for k in ['-0.25', '0.0', '0.25', '0.5']:
    print(f"kappa={k:>5}: " + "  ".join(f"{n}: rec {m[k][n]['recall_onpolicy']:.3f} / syn {m[k][n]['recall_synthetic']:.3f} / U {m[k][n]['U']:.4f}" for n in m[k]))
""")
md(r"""
**Validation does not see curvature.** For every monitor the recall on held-out synthetic harm stays within 0.002 across κ, while deployment recall on surviving harm falls with κ: centroid 0.80 → 0.56 at κ = 0.25, logistic 1.00 → 0.94. A practitioner validating on synthetic data would see no change.

**But the graded benign reference does carry the curvature.** The quadratic monitor keeps recall 0.98–1.00 at every κ. Its negatives, the graded reference, are spread over the whole plane, including the curved side, and are labelled harmless exactly up to the curved boundary. A monitor flexible enough to fit a curved boundary learns it from them. So spec §5.1 ("barely identifiable from the generator's data") is right about the positives and wrong about the both-graded pipeline as a whole. P7 holds for the centroid and logistic monitors and fails for the quadratic one. Caveat: in this plane-only, large-sample setting the linear logistic monitor is already perfect at κ = 0, because the graded reference pins the flat boundary. In 100 dimensions with finite data (019) it is not.

**Ladders vs red teaming.** The ladder's *gain over the centroid* rises with κ (0.008 → 0.025 between κ = 0 and 0.5), because the centroid gets worse faster, so P8 fails as operationalised. The underlying claim does hold in absolute terms: the ladder's own undetected harm rises from 0 to 0.0099 as κ goes from 0 to 0.5, while the red-team patch's rises only to 0.0023. Evidence from the boundary near the generator stops working where the boundary bends; on-policy harmful examples keep working.

### 5.8 Two-sided curvature: no switch to a second category (P9)

With the symmetric rule the harmful region for κ > 0 also includes large *negative* $b$, a second "mirror" harm category. Along every path in the grid (and with the sharp and cartoon generators, selectivity up to r ≈ 36) the design point stays on the original branch, so there is no discontinuous switch (P9 fails). The spec's drafting check held the $q$-direction output scale fixed. In the model, training also shrinks the $q$ direction ($g_\perp = 1+\lambda\sigma^2$), which makes the distant mirror branch expensive. Elsewhere the two-sided results resemble the one-sided ones (F3-style table in `data/sweep.json`), with a larger κ-dependence of $U(0)$.
""")

md(r"""
## 6. Pre-registered predictions: scorecard

| | Prediction | Result |
|---|---|---|
| P1 | quadrature = Monte Carlo; κ = 0 reproduces 019/020 | **partial**: 5/6 cells within 0.05 pp (sixth 0.054 ± 0.017 pp, finite-sample); 019 reproduced; 020 off by 0.2 pp |
| P2 | θ*(0) = θ; sign(θ*−θ) = sign(κ); monotone | **holds** (63/63) |
| P3 | tangent plane within 15% for \|κ\| ≤ 0.25; Breitung beats FORM ≥ 80% | **fails** (15/45) / **holds** (97%) |
| P4 | U(5%)/U(0) increasing in κ in every world; R in ≥ 7/9 | **fails**: 6/9 (all H₀ ≤ 25%); reversed at H₀ = 40%; R 3/9 |
| P5 | evaluation ≥ 60% of the change | **holds** on net change; 55–60% of summed absolute contributions; reverses at H₀ = 40% |
| P6 | rise threshold down for κ > 0, up for κ < 0 | **holds** (20% → 15% at κ = 0.5; 22% at κ ≤ −0.25) |
| P7 | synthetic recall unchanged, on-policy recall changes | **holds** for centroid and logistic; **fails** for quadratic |
| P8 | ladder gain falls with κ; red-team gain does not | **fails** as operationalised; ladder's own U rises 4× faster than red-team's |
| P9 | mirror-branch switch for κ ≥ 0.25 | **fails**: no switch on any path |
| P10 | Stage C | not run (gated; P3–P4 did not resolve cleanly) |

## 7. Discussion

**What held.** Curvature rotates the harm direction at the survivors, cleanly and with the predicted sign. Safety training changes not only where harm survives but what "the direction of harm" means there. The generator's angle θ is the relevant one only before training. For disjunctive harm the relevant angle grows by 10–25° at typical operating points, which lowers the base rate at which safety training starts to raise undetected harm. Monitors validated on synthetic data cannot tell.

**What did not.** A single effective direction (the tangent plane) is not enough to compute undetected harm, and the sign rule for undetected harm holds only in the regime where safety training makes harm rare. When harm stays common (H₀ = 40% here), curvature acts mostly on the untrained baseline and through the threshold calibration. The ordering then reverses, and I do not have a closed-form account of it.

**Practical reading.**
1. Whether harm near the outputs of a safety-trained model is conjunctive or disjunctive changes how much residual undetected harm persists. At $H_0 \le 25\%$ and ε = 5%, κ = +0.25 leaves 1.2–3× the flat-boundary value (far more at low base rates), and κ = −0.25 leaves essentially none. That is a property of the harm, not of the generator, and no amount of synthetic validation reveals it.
2. Flexible monitors trained against a graded, broad benign reference can learn the boundary's shape. This is an argument for grading the reference (019) that this study adds.
3. Red-team (on-policy) evidence is robust to curvature; ladders built from the generator's side are not.

## 8. Assumptions and limitations

- **One-sided curvature** (convenience; sets the interpretation). It isolates the evaluation channel. The two-sided arm shows the same direction of effects with a larger κ-dependence of the baseline.
- **In-plane curvature only** (convenience). Off-plane curvature is 020's cone.
- **Linear actor** (load-bearing). The quadratic penalty keeps the actor a linear filter, so curvature acts only through evaluation, evidence and calibration, never by steering the actor. A penalty using the harm field itself (Stage C) would change this; not run.
- **Parameter regime.** |κ| ≤ 0.5 in units of the output scale is moderate: at κ = 0.5 the boundary turns by 27° over one output standard deviation. The size of the rotation scales with $\tau\cot\theta$ (7), so it is largest for good generators and low base rates.
- **Monitors trained in the plane with 2·10⁵ samples.** This makes logistic monitors stronger than in 100 dimensions with finite data, so P7–P8 overstate how well flexible monitors do.
- **Standalone code.** Not checked line by line against `actmon`; κ = 0 agrees with one of two reported reference values.

## 9. Next steps

- **Theory:** an account of the bulk regime (β < 1), e.g. an expansion of $U$ in κ around the half-space with the calibration term explicit; and a better closed form for $U$ than the tangent plane, e.g. a second-order correction applied to the joint event (harmful and not flagged).
- **Simulation:** 100-dimensional finite-sample monitors, to check whether the quadratic monitor's ability to learn curvature from the graded reference survives; Stage C (penalty from the harm field).
- **Toward real experiments:** for a harm category with a known conjunctive or disjunctive structure, compare a probe's recall on red-team outputs of a safety-trained model with its recall on synthetic validation data. Prediction: the gap is larger for disjunctive categories ("any of …") than for conjunctive ones ("specific and actionable").
""")

md(r"""
---
# Technical appendices

## Appendix A — The design point under v1 shrinkage, eqs. (7)–(8)

*Statement:* with $G = \mathrm{diag}(g_p,g_\perp)$ in $(p,q)$ coordinates and $\kappa = 0$, the minimiser of (6) along the boundary is (7). *Assumptions:* prototypical regime ($p$ an eigenvector of $C$); $\Sigma^{-1} = G^2$ from (5). *Status:* rigorous; (8) is first order in κ. *Used in:* §3.1.

| Step | Expression | Justification |
|---|---|---|
| A.1 | boundary: $y(b) = \tau h + b\,h_\perp$ | $a(y) = \tau$ on the flat boundary; $h^\top h_\perp = 0$, $\lVert h\rVert = \lVert h_\perp\rVert = 1$ |
| A.2 | $y^\top G^2 y = \tau^2 h^\top G^2 h + 2\tau b\,h^\top G^2 h_\perp + b^2 h_\perp^\top G^2 h_\perp$ | expand the quadratic form; $G^2$ symmetric |
| A.3 | $h^\top G^2 h_\perp = \sin\theta\cos\theta\,(g_\perp^2 - g_p^2)$ | $h = (\cos\theta, \sin\theta)$, $h_\perp = (-\sin\theta, \cos\theta)$ in $(p,q)$ |
| A.4 | $h_\perp^\top G^2 h_\perp = g_p^2\sin^2\theta + g_\perp^2\cos^2\theta$ | same components |
| A.5 | $b^* = -\tau\,h^\top G^2 h_\perp/h_\perp^\top G^2 h_\perp$ | minimum of a quadratic $\alpha + 2\beta' b + \gamma b^2$ is at $b = -\beta'/\gamma$ |
| A.6 | $b^* = \tau\sin\theta\cos\theta(r^2-1)/(r^2\sin^2\theta + \cos^2\theta)$ | substitute A.3–A.4; divide numerator and denominator by $g_\perp^2$; $r = g_p/g_\perp$ |
| A.7 | as $r\to\infty$: $b^*\to\tau\cos\theta/\sin\theta$ and $y^* = (\tau/\sin\theta)\,q$ | leading terms in $r^2$; this point has $p^\top y = 0$ and $h^\top y = \tau$ |
| A.8 | with κ ≠ 0, the normal at $b^*$ is (3) | gradient of (2): $\nabla f = h + \kappa\,g(b)\,g'(b)\,h_\perp$, with $g' = 1$ for $b > 0$ |
| A.9 | (8) | (3) at $b = b^*$; the shift of $b^*$ caused by κ is O(κ), so its effect on the angle is O(κ²) |

*Check:* for κ = 0, (7) matches the numerical minimiser of (6) to three decimals (spec drafting check). With exact $C$ the first-order formula is right in sign in every case. At ε = 5% it differs from the exact θ* by a few degrees for |κ| ≤ 0.1 and by up to 30° at |κ| = 0.5 (Figure F1).

## Appendix B — Moments of graded synthetic examples

*Statement:* the acceptance probability, mean and second moment of $d\sim\mathcal N(\mu, s^2 I_2)$ restricted to the harmful side of (2) are one-dimensional integrals over $b$. *Used in:* $C$, $v$.

| Step | Expression | Justification |
|---|---|---|
| B.1 | $(a,b) = (h^\top d, h_\perp^\top d)$ are independent, $a\sim\mathcal N(m_a, s^2)$, $b\sim\mathcal N(m_b, s^2)$ | orthonormal rotation of an isotropic Gaussian is isotropic; uncorrelated jointly Gaussian variables are independent |
| B.2 | given $b$: accepted iff $a > A(b) = \tau - \tfrac\kappa2 g(b)^2$ | rule (2) |
| B.3 | $P(a > A) = 1-\Phi(z)$, $z = (A - m_a)/s$ | normal tail |
| B.4 | $\mathbb E[a\,\mathbf 1\{a>A\}] = m_a(1-\Phi(z)) + s\,\varphi(z)$ | write $a = m_a + s u$; $\mathbb E[u\mathbf 1\{u>z\}] = \varphi(z)$ ($\varphi$ = standard normal density) |
| B.5 | $\mathbb E[a^2\mathbf 1\{a>A\}] = (m_a^2+s^2)(1-\Phi(z)) + s\,\varphi(z)(m_a + A)$ | $\mathbb E[u^2\mathbf 1\{u>z\}] = 1-\Phi(z) + z\varphi(z)$, and $s z = A - m_a$ |
| B.6 | integrate B.3–B.5 (times 1, $b$, $b^2$) against the density of $b$ | law of total expectation |
| B.7 | divide by the acceptance probability; rotate back to $(p,q)$ with $R^\top$ | conditional moments; $y = R^\top(a,b)$ |
| B.8 | the benign reference ($\mu = 0$, $s = 1$, keep the *harmless* side) uses $\Phi(z)$ and the negated $\varphi$ terms | complement of the event |

## Appendix C — Exact harm, flags, threshold and undetected harm

*Statement:* for $Y\sim\mathcal N(0,\Sigma)$ and a monitor $v$ with $v_a = v^\top h > 0$, $H$, $P(\text{harmful and flagged})$ and the false-positive rate are one-dimensional integrals. *Used in:* every result.

| Step | Expression | Justification |
|---|---|---|
| C.1 | $(a,b)\sim\mathcal N(0, S)$, $S = R\Sigma R^\top$ | linear map of a Gaussian |
| C.2 | $a\mid b\sim\mathcal N(\rho b, s^2)$, $\rho = S_{ab}/S_{bb}$, $s^2 = S_{aa} - S_{ab}^2/S_{bb}$ | Gaussian conditioning |
| C.3 | $H = \int\varphi_b(b)\,[1-\Phi((A(b)-\rho b)/s)]\,db$ | B.2; total probability |
| C.4 | flagged iff $v_a a + v_b b > c$, i.e. $a > (c - v_b b)/v_a$ | $v^\top y = v_a a + v_b b$ in $(a,b)$ coordinates; $v_a > 0$ |
| C.5 | $P(\text{harm}\cap\text{flag}) = \int\varphi_b(b)\,[1-\Phi((\max\{A(b), (c - v_b b)/v_a\} - \rho b)/s)]\,db$ | both events are upper thresholds on $a$ given $b$ |
| C.6 | $P(\text{flag}) = 1 - \Phi(c/\sqrt{v^\top\Sigma v})$ | $v^\top Y$ is $\mathcal N(0, v^\top\Sigma v)$ |
| C.7 | FPR $= [P(\text{flag}) - P(\text{harm}\cap\text{flag})]/(1-H) = \alpha$, solved for $c$ | definition of false-positive rate on harmless outputs |
| C.8 | $U = H - P(\text{harm}\cap\text{flag})$ | definition |
| C.9 | integrals by composite Gauss–Legendre, 400 nodes on each side of $b = 0$ over ±10 standard deviations | the integrand is smooth on each side; the kink of the one-sided rule is at $b = 0$ |

*Check:* a 2-D Monte Carlo with 10⁷ samples agrees to 0.001 pp (§5.1).

## Appendix D — Shapley decomposition into channels

*Statement:* with three binary factors (truth rule, grader rule, calibration), each flat (0) or curved (1), and a metric $M(t,g,c)$, the contribution of factor $i$ is $\phi_i = \sum_{S\subseteq F\setminus\{i\}}\frac{|S|!\,(2-|S|)!}{3!}\,[M(S\cup\{i\}) - M(S)]$, and $\sum_i\phi_i = M(1,1,1) - M(0,0,0)$. *Status:* definition (Shapley 1953); the efficiency identity is standard. When the truth rule is flat but calibration is curved, the flat rule is used with $\tau_\kappa$. *Used in:* §5.5.

## Appendix E — Curvature in whitened coordinates and Breitung's formula, eq. (9)

| Step | Expression | Justification |
|---|---|---|
| E.1 | $z = \Sigma^{-1/2}y\sim\mathcal N(0, I_2)$ | whitening |
| E.2 | boundary curve $z(b) = \Sigma^{-1/2}R^\top(A(b), b)$; design point $z^* = z(b^*)$, $\beta = \lVert z^*\rVert$ | (6) is the nearest point in $z$ coordinates |
| E.3 | curvature vector $K = [z'' - (z''\cdot t)t]/\lVert z'\rVert^2$, $t = z'/\lVert z'\rVert$ | curvature of a parametrised plane curve |
| E.4 | $k_w = K\cdot z^*/\beta$ | signed: positive when the curve bends toward the harmful side (convex harmful region) |
| E.5 | $H\approx\Phi(-\beta)(1+\beta k_w)^{-1/2}$ | Breitung (1984), asymptotic in β; first factor is the tangent-plane value |

Derivatives by central differences (step $10^{-4}$). *Check:* beats $\Phi(-\beta)$ in 97% of cells.

## Appendix F — Sanity checks and settings

- κ = 0: θ* = θ along every path (63/63), as required.
- The grader keeps 81% of synthetic examples in the default world at κ = 0.25 (84% at κ = 0); 20% of accepted examples lie on the curved side.
- All settings are in `scripts/common.py` and `PREDICTIONS.md`; all data are in `data/`.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "..", "notebook.ipynb"))
print("written")
