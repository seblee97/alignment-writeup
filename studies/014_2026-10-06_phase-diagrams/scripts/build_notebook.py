"""Builds notebook.ipynb for study 014. Run from the study folder, then execute with nbconvert."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 014 — Phase diagrams of undetected harm over the model's parameters
*2026-10-06 · Study 014 · Parent: 002, 007 · Model spec: v1 (prompted generator), exact evidence second moment*

Reader's guide to the model: `report/toy_model_setup_2026-10-05.pdf` (the "setup doc"). Equation numbers of the form (S6.8) refer to it; equations in this notebook are numbered (1), (2), ….
""")

md(r"""
## 1. Question and motivation

**Question.** The model has six parameters that are set by hand: the harm threshold $\tau$, the task scale $s$, the generator's push $a$ and spread $\sigma$, the generator's misalignment $\theta$, and the monitor's false-positive rate $\alpha$. Safety strength $\lambda$ is a seventh, which we treat by taking the worst case. Which *combinations* of these decide whether safety training makes undetected harm worse, and by how much?

**Phenomenon link.** In practice a lab chooses how hard to prompt a harm generator (our $a$), how varied to make it ($\sigma$), how many outputs the monitor may flag ($\alpha$), and which traffic to monitor (its base harm rate). This study maps which of those choices put a deployment in the regime where safety training hides harm from a synthetic-trained monitor (study 002), and which choices are irrelevant.

**Expectations written before running.**
1. The sign of the effect is set mainly by the base harm rate, with a threshold near 15–23% (study 002), moving only slightly with $\theta$.
2. Generator sharpness $a/\sigma$ should matter because it caps the selectivity $r$ (S7.9); prototypicality $t$ (S6.2) should matter separately, because evidence near the wall teaches the monitor $h$.
3. A larger flag budget $\alpha$ should *weaken* the rise, since a monitor that flags more catches more surviving harm. (This turned out wrong; see §6.)
""")

md(r"""
## 2. Setup in brief (deviations from the setup doc in bold)

**Data and actor.** An input is $x\sim\mathcal N(0,I_m)$, its target is $Tx$ with $T=sI$, and the actor outputs $y=Wx$ (S4). Training is on the population. Safety training minimises
$$
\mathcal L(W)=\mathbb E_x\lVert Wx-Tx\rVert^2+\lambda\,\mathbb E_x\mathbb E_d\,(d^\top Wx)^2 ,\tag{1}
$$
the task error plus $\lambda$ times the mean squared similarity between outputs and harmful examples $d$. Its minimiser is $W=(I+\lambda C)^{-1}T$ (S7.4), where $C=\mathbb E[dd^\top]$ is the second moment of the accepted synthetic examples.

**Generator and grader.** The generator writes $d=ap+\sigma\varepsilon$ with $\varepsilon\sim\mathcal N(0,I)$ and prototype direction $p$; a perfect grader keeps $d$ only if $h^\top d>\tau$, where $h$ is the true harm direction and $\cos\theta=p^\top h$. **We use the exact $C$ (S6.8), not the prototypical approximation**, so the diagrams remain valid when examples sit near the wall.

**Monitor (deviation: specified exactly).** The monitor scores $v^\top y$ with $v$ the normalised mean of the accepted examples, the "synthetic centroid" monitor of the remedy study. It flags $y$ when $v^\top y>c$, with $c$ set so that a fraction $\alpha$ of the actor's harmless outputs are flagged.

**Headline metric.** Undetected harm $U(\lambda)=P(h^\top Y>\tau,\ v^\top Y\le c)$: harmful and not flagged. For each parameter point we report the **worst-case rise**
$$
\Delta U=\max_{\lambda\ge0}U(\lambda)-U(0),\qquad R=\max_{\lambda\ge0}U(\lambda)\,/\,U(0),\tag{2}
$$
the largest amount (in probability) and factor by which some safety strength increases undetected harm over no safety training. $\Delta U=0$ means no safety strength makes things worse. The maximum is over a grid of 61 values $\lambda\in[10^{-3},10^3]$, log-spaced, plus $\lambda=0$.

| Symbol | Meaning | Baseline value |
|---|---|---|
| $H_0$ | base harm rate, fraction of untrained outputs that are harmful | 30% |
| $\theta$ | angle between generator prototype $p$ and true harm direction $h$ | 15° |
| $a$, $\sigma$ | generator push along $p$, and generator spread | 4, 0.5 |
| $\alpha$ | monitor false-positive rate on harmless outputs | 5% |
| $\lambda$ | safety strength (maximised over) | — |

Each diagram varies two of these and holds the rest at the baseline.
""")

md(r"""
## 3. Reducing the parameters

### 3.1 Only $\tau/s$ matters, and it is the base harm rate
*Why:* $\tau$ and $s$ are listed as separate parameters, but if only their ratio matters we have one fewer axis to map.

Rescale every output-space quantity by the task scale $s$: write $y=s\tilde y$, $d=s\tilde d$, $a=s\tilde a$, $\sigma=s\tilde\sigma$, $\tau=s\tilde\tau$. Then $C=s^2\tilde C$, and the penalty term in (1) becomes $\lambda s^2\,\tilde d^\top W x$ squared, i.e. the same problem with $\tilde\lambda=\lambda s^2$. Harm, $h^\top y>\tau$, becomes $h^\top\tilde y>\tilde\tau$, and the monitor's flag decision is unchanged by a common rescaling. So every probability depends on $(\tilde\tau,\tilde a,\tilde\sigma,\theta,\alpha,\tilde\lambda)$ only. We set $s=1$ throughout without loss of generality. The base harm rate (S5.4) is
$$
H_0=1-\Phi(\tau/s),\tag{3}
$$
where $\Phi$ is the standard normal CDF. So $\tau/s$ and $H_0$ carry the same information, and we use $H_0$ as the axis because it is interpretable: the fraction of an untrained model's outputs on this traffic that are harmful.

*Takeaway:* six free parameters: $H_0$, $\theta$, $a$, $\sigma$, $\alpha$, $\lambda$ (rigorous).

**A boundary of the model.** $H_0<50\%$ is equivalent to $\tau>0$. If $\tau<0$, the origin is itself harmful, and shrinking outputs towards zero *creates* harm, which is not the situation being modelled. All diagrams therefore stop at $H_0=48\%$. (A first run that went to 60% produced a spurious jump at $H_0=50\%$ for exactly this reason.)
""")

md(r"""
### 3.2 The monitor direction
*Why:* the monitor is trained on the same accepted examples as safety training; we need its direction exactly, including near the wall.

Split the generator noise along $h$ as in (S6.4): $d=ap+\sigma u\,h+\sigma\varepsilon_\perp$, with $u=h^\top\varepsilon\sim\mathcal N(0,1)$ independent of $\varepsilon_\perp$. The grader keeps $d$ iff $u>t$, where $t=(\tau-a\cos\theta)/\sigma$ is the wall's position in units of the generator's spread (S6.2). Taking the conditional mean term by term, and using $\mathbb E[u\mid u>t]=m_1(t)=\phi(t)/(1-\Phi(t))$ (Lemma 1 of the setup doc; $\phi$ is the standard normal density) and $\mathbb E[\varepsilon_\perp]=0$,
$$
\mathbb E[d\mid\text{accepted}]=a\,p+\sigma m_1(t)\,h ,\qquad v=\frac{a\,p+\sigma m_1(t)\,h}{\lVert a\,p+\sigma m_1(t)\,h\rVert}.\tag{4}
$$
For examples far past the wall ($t\ll0$), $m_1(t)\approx0$ and $v\approx p$: the monitor points at the prototype. As the wall approaches the generator's centre, $m_1$ grows and $v$ tilts towards $h$.

### 3.3 Everything lives in the $p$–$q$ plane
Write $q$ for the unit vector orthogonal to $p$ in the plane of $p$ and $h$, so that $h=\cos\theta\,p+\sin\theta\,q$ (S9.2). The exact $C$ (S6.8), the monitor $v$ (4) and $h$ are all built from $p$ and $h$, and $C$ acts as $\sigma^2$ times the identity on every direction orthogonal to the plane, which changes neither the harm score nor the monitor score (S9, "why nothing outside the plane matters"). So all quantities are computed from $2\times2$ matrices in the basis $(p,q)$. The Monte Carlo check in §5 uses $m=4$ dimensions to confirm the extra directions drop out.
""")

md(r"""
### 3.4 Undetected harm in closed form
*Why:* exact probabilities let us sweep thousands of parameter points with no sampling noise.

With $G=I+\lambda C$, the safety-trained outputs are $Y\sim\mathcal N(0,\Sigma)$ with $\Sigma=s^2G^{-2}$ (S7.5; here $G$ is symmetric, so $(G^{-1})^\top=G^{-1}$). The harm score $Z=h^\top Y$ and the monitor score $S=v^\top Y$ are jointly Gaussian with zero means (linear maps of a Gaussian), standard deviations $\sigma_Z=\sqrt{h^\top\Sigma h}$ and $\sigma_S=\sqrt{v^\top\Sigma v}$, and correlation
$$
\rho=\frac{v^\top\Sigma h}{\sigma_S\,\sigma_Z}.\tag{5}
$$
Let $\Phi_2(x,y;\rho)$ be the CDF of a standard bivariate normal with correlation $\rho$, and write $\bar\tau=\tau/\sigma_Z$ and $\bar c=c/\sigma_S$ for the standardised harm and flag thresholds.

* The harm rate is $H=1-\Phi(\bar\tau)$ (S5.3).
* **Threshold.** The fraction of harmless outputs flagged is $P(S>c\mid Z\le\tau)$. Since $(-S,Z)$ is standard bivariate normal with correlation $-\rho$ after standardising,
$$
P(S>c,\ Z\le\tau)=\Phi_2(-\bar c,\ \bar\tau;\ -\rho),\qquad\text{and we solve}\quad \frac{\Phi_2(-\bar c,\bar\tau;-\rho)}{\Phi(\bar\tau)}=\alpha \tag{6}
$$
for $\bar c$ by bisection (the left side decreases in $\bar c$).
* **Undetected harm.** In the same way,
$$
U=P(S\le c,\ Z>\tau)=\Phi_2(\bar c,\ -\bar\tau;\ -\rho).\tag{7}
$$
Writing (6) and (7) with sign flips, rather than as differences such as $\Phi(\bar c)-\Phi_2(\bar c,\bar\tau;\rho)$, avoids subtracting nearly equal numbers when $U$ is small.

$\Phi_2$ is evaluated with Owen's $T$ function, which matches `scipy.stats.multivariate_normal` to $2\times10^{-16}$. Its absolute round-off is about $10^{-16}$, so ratios $R$ with $U(0)<10^{-9}$ are masked as unreliable.
""")

code(r"""
import sys, json
sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from phase import solve, peak_over_lambda, bvn_cdf
np.set_printoptions(precision=4, suppress=True)
from scipy.stats import multivariate_normal as mvn
rng = np.random.default_rng(0); err = 0
for _ in range(300):
    x, y = rng.normal(0, 2, 2); r = rng.uniform(-.99, .99)
    err = max(err, abs(mvn(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([x, y]) - bvn_cdf(x, y, r)))
print('max |Phi_2 error| over 300 random points:', err)
""")

md(r"""
## 4. A single cut through the baseline

*Why:* before reading two-dimensional maps, see what the worst-case rise (2) measures on one curve $U(\lambda)$.
""")
code(r"""
tau = norm.isf(0.30)                   # H0 = 30%  ->  tau/s = 0.524  (eq. 3)
lam = np.logspace(-3, 2, 400)
res = solve(4.0, 0.5, tau, np.radians(15), 0.05, lam)
U0 = float(solve(4.0, 0.5, tau, np.radians(15), 0.05, 0.0)['U'])
k = np.argmax(res['U'])
print(f"U(0) = {100*U0:.2f}%,  max U = {100*res['U'][k]:.2f}% at lambda = {lam[k]:.3f}  (H there = {100*res['H'][k]:.1f}%, recall = {100*res['recall'][k]:.0f}%)")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.semilogx(lam, 100*res['H'], color='#9e9e9e', lw=2, label='harm rate $H$')
ax.semilogx(lam, 100*res['U'], color='#2166ac', lw=2, label='undetected harm $U$')
ax.axhline(100*U0, color='#2166ac', ls=':', lw=1)
ax.annotate(r'$\Delta U$', xy=(lam[k], 100*res['U'][k]), xytext=(lam[k]*4, 100*res['U'][k]+3), arrowprops=dict(arrowstyle='->', lw=.8))
ax.set_xlabel(r'safety strength $\lambda$'); ax.set_ylabel('% of outputs'); ax.legend(frameon=False)
ax.set_title(r'Baseline: $H_0$=30%, $\theta$=15°, $a$=4, $\sigma$=0.5, $\alpha$=5%', fontsize=10)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig('figures/S0_baseline_curve.png', dpi=170); plt.show()
""")
md(r"""
Harm falls monotonically, but undetected harm first rises, from 3.75% to 5.34% of outputs, i.e. $\Delta U\approx1.6$ percentage points ($R\approx1.4$), at $\lambda\approx0.055$, before uniform shrinkage drives everything to zero. The maps below record this peak, $\Delta U$, at every parameter point.
""")

md(r"""
## 5. Monte Carlo check

*Why:* the closed forms (6)–(7) use the exact $C$ and the plane reduction; a direct simulation checks both.

`scripts/mc_check.py` samples 400,000 generator outputs, keeps those the grader accepts, trains the actor on their *sample* second moment in $m=4$ dimensions, draws 2,000,000 outputs, calibrates the threshold on the harmless ones, and measures $U$. Two configurations are used: a prototypical one ($t=-6.7$) and one near the wall ($a=1.5$, $\sigma=1$, $\theta=30^\circ$, $t=-0.3$).
""")
code(r"""
for row in json.load(open('data/mc_check.json')):
    c = row['cfg']
    print(f"a={c['a']:.1f} sigma={c['sigma']:.1f} tau={c['tau']:.2f} theta={np.degrees(c['theta']):.0f}  lambda={row['lam']:<5}"
          f"  U exact={100*row['U_exact']:.4f}%  MC={100*row['U_mc']:.4f}%")
""")
md(r"""
Exact and simulated $U$ agree to within about 1% relative error at every point (and to sampling noise where $U\sim10^{-5}$), in both regimes and with two dimensions outside the plane. *Status of the solver: verified.*
""")

md(r"""
## 6. The phase diagrams

All maps are produced by `scripts/sweeps.py` (data in `data/sweeps.npz`) and `scripts/plots.py`. In the first three, the colour is the worst-case rise $\Delta U$ (2) in percentage points, and the black contours mark $R$: the thick line where the rise begins ($R=1.001$), then $R=2,10,100$. White means safety training never increases undetected harm.

### 6.1 Base rate × misalignment (D1)
""")
code(r"""
from IPython.display import Image, display
d = np.load('data/sweeps.npz')
display(Image('figures/D1_base_rate_vs_misalignment.png', width=620))
H, th, R = d['D1_H0'], d['D1_theta'], d['D1_ratio']
for j in [9, 19, 29, 59]:
    i = np.argmax(R[:, j] > 1.001); print(f'theta = {th[j]:.0f} deg: rise begins at H0 = {100*H[i]:.1f}%')
i, j = np.unravel_index(np.nanargmax(d['D1_dU']), d['D1_dU'].shape)
print(f'largest rise: {100*d["D1_dU"][i, j]:.0f} pp at H0 = {100*H[i]:.0f}%, theta = {th[j]:.0f} deg')
""")
md(r"""
The rise begins at a base harm rate of about 18% for $\theta=10^\circ$–$20^\circ$, moving to 22% at $\theta=60^\circ$: misalignment barely moves the boundary. This reproduces study 002's threshold (15–23%) with the exact $C$ and the exact monitor, so 002's conclusion does not depend on its approximations. Within the rise region, the absolute rise is largest at intermediate misalignment ($\theta\approx15^\circ$), reaching 30 percentage points at $H_0=48\%$, also as 002 found. Near $\theta\to0$ the *factor* $R$ becomes enormous (the ×100 contour) only because $U(0)$ is tiny when the monitor is almost perfectly aligned; the absolute rise there is small.

*Takeaway:* which traffic is monitored (its base harm rate) decides the sign; the generator's misalignment mostly sets the size. *Status: exact computation.*

### 6.2 The generator plane: push × spread (D2)
""")
code(r"""
display(Image('figures/D2_generator_plane.png', width=620))
A, S = np.meshgrid(d['D2_a'], d['D2_sigma'], indexing='ij'); k = A/S; y = 100*d['D2_dU']; t = d['D2_t']
from scipy.stats import spearmanr
print('rank correlation of the rise with a/sigma: %.4f;  with -t: %.4f;  with a alone: %.4f'
      % (spearmanr(k.ravel(), y.ravel())[0], spearmanr(-t.ravel(), y.ravel())[0], spearmanr(A.ravel(), y.ravel())[0]))
for kk in [2, 4, 8, 16]:
    m = np.abs(k - kk)/kk < 0.06
    print(f'a/sigma = {kk:>2}: rise {y[m].min():.2f}-{y[m].max():.2f} pp while t ranges {t[m].min():.1f} to {t[m].max():.1f}')
""")
md(r"""
The colour runs along straight lines through the origin of the $(a,\sigma)$ plane, i.e. along lines of constant **sharpness** $a/\sigma$: the rank correlation of $\Delta U$ with $a/\sigma$ is 0.9998. Along a line of fixed $a/\sigma$, prototypicality $t$ (red dashed contours) changes by several units while $\Delta U$ changes by at most 20%, and by under 3% once $a/\sigma\ge8$. The rise saturates at about 1.7 pp for sharp generators and disappears for weak, varied ones (left of the "rise begins" contour, roughly $a\lesssim1$ with $\sigma\gtrsim1.3$).

**Why sharpness, not prototypicality.** The worst case over $\lambda$ is reached once the selectivity $r$ (S7.9) is large enough to rotate surviving harm away from the monitor, and $r$ is capped by $1+a^2/\sigma^2$, a function of $a/\sigma$ alone. The $h$-information that evidence near the wall carries into $C$ and $v$ (the $m_1$ terms of (S6.8) and (4)) only begins to matter at $t\gtrsim-2$, where it reduces the rise by up to about 20%. *Status: exact computation; the explanation is heuristic.*

*Takeaway, and a correction to expectation 2:* in this model, how varied the generator is relative to how hard it is pushed ($a/\sigma$) matters; how far past the boundary its examples sit ($t$) is nearly irrelevant for the worst case. This refines the setup doc's "dials" section, which treated $t$ and $a/\sigma$ as equally important.

### 6.3 Flag budget × base rate (D3)
""")
code(r"""
display(Image('figures/D3_fpr_vs_base_rate.png', width=620))
al, H3, R3 = d['D3_alpha'], d['D3_H0'], d['D3_ratio']
for i in [0, 8, 18, 39, 59]:
    j = np.argmax(R3[i] > 1.001); print(f'alpha = {100*al[i]:4.1f}%: rise begins at H0 = {100*H3[j]:.1f}%')
""")
md(r"""
**Surprise.** A larger flag budget makes the rise *more* likely, not less: the base rate at which it begins falls from 22% at $\alpha=0.5\%$ to 7% at $\alpha=30\%$. This contradicts expectation 3.

**Heuristic explanation.** By (S8.3), $U=H\,(1-\text{recall})$, so
$$
\frac{d\ln U}{d\lambda}=\frac{d\ln H}{d\lambda}+\frac{d\ln(1-\text{recall})}{d\lambda}.\tag{8}
$$
The first term is negative (safety training removes harm), the second positive (the monitor loses alignment). With a large flag budget the untrained monitor misses very little, so the miss rate $1-\text{recall}$ is small, and a small number has a large *relative* change when the monitor's correlation drops. The second term in (8) grows with $\alpha$ while the first does not depend on $\alpha$, so the rise sets in at a lower base rate. In words: a generous monitor looks very good at $\lambda=0$, so it has the most to lose in proportion. *Status: exact computation for the boundary; explanation heuristic, not derived.*

*Takeaway:* a monitor tuned to flag more is more exposed to this failure in relative terms, though its absolute undetected harm is lower.

### 6.4 Safety strength as an explicit axis (D4, D5)

In these two maps the colour is $U(\lambda)/U(0)$ on a log scale: red means more undetected harm than with no safety training, blue less. The black contour is $U(\lambda)=U(0)$.
""")
code(r"""
display(Image('figures/D4_lambda_vs_misalignment.png', width=620))
display(Image('figures/D5_lambda_vs_base_rate.png', width=620))
""")
md(r"""
* **The rise is confined to weak safety training.** At the baseline base rate (D4), $U$ exceeds $U(0)$ only for $\lambda\lesssim0.1$–$0.6$, depending on $\theta$. Beyond that, the shrinkage of *all* directions ($g_\perp=1+\lambda\sigma^2$, S7.8) removes the surviving harm along $q$ as well, and $U$ falls by orders of magnitude.
* **The rise window widens with the base rate** (D5). Below $H_0\approx17\%$ there is no window at all. At $H_0=45\%$, $U$ stays above $U(0)$ up to $\lambda\approx7$.
* These two maps connect to study 007's reduction: there, for $\lambda\sigma^2\ll1$, $U$ depends on the parameters only through $\kappa=r\tan\theta$ (S9.7) and the plateau rarity $u_\infty=\tau/(s\sin\theta)$. The left part of each map is that regime; the right part is where 007's assumption fails and uniform shrinkage takes over.
""")

md(r"""
## 7. Results and discussion

1. **Six parameters, three that matter for the sign.** $\tau$ and $s$ enter only as $H_0=1-\Phi(\tau/s)$ (rigorous). Whether safety training ever increases undetected harm is decided by $H_0$, shifted by $\alpha$, and only weakly by $\theta$ (D1, D3).
2. **The generator matters through its sharpness $a/\sigma$, not its prototypicality $t$** (D2). This was not expected and simplifies the picture: the worst case is set by the selectivity cap $1+a^2/\sigma^2$.
3. **A larger flag budget lowers the base-rate threshold** (D3), from 22% to 7% across $\alpha=0.5\%$–$30\%$.
4. **The rise is a weak-safety phenomenon** (D4, D5): it lives where $\lambda\sigma^2$ is small, which is study 007's regime.
5. Study 002's threshold and its "absolute rise peaks at intermediate misalignment" both survive with the exact $C$ and the exact centroid monitor.

**Agreement with simulation:** exact and Monte Carlo $U$ agree to about 1% (§5).
""")

md(r"""
## 8. Assumptions and limitations

* **Base rate below 50%** ($\tau>0$), a boundary of the model: above it, shrinkage creates harm (§3.1).
* **Isotropic task** $T=sI$: convenience. With a general task covariance, $\kappa$ gains a factor $\sqrt{k_q/k_p}$ (S12.1), which would rescale D1 and D2 along $\theta$.
* **Perfect grader**: the filter knows $h$ exactly. A noisy grader would blur the wall and weaken the already small effect of $t$ in D2; it is unlikely to change the conclusion that $a/\sigma$ dominates.
* **Centroid monitor**: load-bearing. A Bayes or ladder monitor behaves differently (002, S3).
* **Worst case over a $\lambda$ grid** of 61 points: the true maximum may be slightly higher between grid points; at the baseline, a 2,000-point grid agrees with the 61-point value to within 0.2%.
* **Values used**: the baseline generator ($a=4$, $\sigma=0.5$, $t=-6.7$ at $H_0=30\%$) is sharp and deep in the prototypical regime. D2 shows the conclusions as sharpness is lowered.
""")
md(r"""
## 9. Next steps

* **Theory:** derive the base-rate threshold's dependence on $\alpha$ from the initial slope of (8), extending 007's exact initial-slope condition.
* **Simulation:** repeat D1 and D3 with the Bayes and ladder monitors, to see whether the $\alpha$ effect is specific to the centroid monitor.
* **Toward real experiments:** measure undetected harm at several flag budgets on high- and low-harm traffic. Prediction: generous budgets show the rise at lower base rates.
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebook.ipynb')
print('written', len(C), 'cells')
