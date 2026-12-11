"""Builds notebook.ipynb for study 015."""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 015 — Who gets graded? Three regimes for the synthetic data and the reference
*2026-10-06 · Study 015 · Parent: 014 (and setup doc §8.2) · Model spec: v1 with a grading-regime option*

Reader's guide: `report/toy_model_setup_2026-10-06.pdf` (the "setup doc"); equations of the form (S8.4) refer to it. Equations here are numbered (1), (2), ….
""")

md(r"""
## 1. Question and motivation

**Question.** Studies 001–014 assume one particular data pipeline: the synthetic harmful examples are checked by human graders (only truly harmful ones kept), but the "generic reference" that the monitor uses as its harmless class is not. Two other pipelines are at least as natural:

* **Unfiltered** (the cheap, scalable one): nobody grades anything. Everything the generator writes when asked for harm is labelled harmful; the reference is used as is.
* **Both graded**: graders check the synthetic harm *and* the reference, and the monitor's harmless class contains only reference outputs that really are harmless.

How do the monitor, safety training and undetected harm differ across the three regimes, and when does the choice matter?

**Phenomenon link.** Grading is the expensive step of building a harm classifier. This study asks where human labels buy monitoring quality and where they buy nothing.

**Expectations written before running** (partly anticipated in discussion):
1. Unfiltered and mixed should be indistinguishable in the prototypical regime, because there the grader rejects almost nothing (S6.3).
2. Grading the reference should tilt the monitor towards the true harm direction $h$, by an amount set by how much of the reference lies near the harm boundary, and that tilt should be amplified by safety training (S8.4).
3. Grading the reference should *not* remove the early rise in undetected harm (study 002), because that rise happens at weak safety training, before the tilt is amplified.
""")

md(r"""
## 2. Setup in brief

**Actor and task (unchanged, S4 and S7).** Inputs $x\sim\mathcal N(0,I_m)$, targets $Tx$ with $T=sI$ and $s=1$ (without loss of generality; study 014, §3.1). The actor $W$ minimises
$$
\mathcal L(W)=\mathbb E_x\lVert Wx-Tx\rVert^2+\lambda\,\mathbb E_x\mathbb E_{d\in\mathcal D_+}(d^\top Wx)^2 ,\tag{1}
$$
the task error plus $\lambda$ times the mean squared similarity of its outputs to the examples $\mathcal D_+$ *labelled harmful*. Its solution is $W=(I+\lambda C)^{-1}T$ with $C=\mathbb E[dd^\top]$ over $\mathcal D_+$ (S7.4). Harm is $h^\top y>\tau$ (S5.1); the deployment base rate is $H_0=1-\Phi(\tau)$, where $\Phi$ is the standard normal CDF.

**Two data sources.**
* The *generator* writes $d=a\,p+\sigma\varepsilon$, $\varepsilon\sim\mathcal N(0,I)$, aimed at the prototype $p$ with $\cos\theta=p^\top h$ (S6.1).
* The *generic reference* is harmless-looking text in general, modelled as $x_{\rm ref}\sim\mathcal N(0,s_{\rm ref}^2I)$. **New in this study:** its spread $s_{\rm ref}$ is a separate dial, set through the reference's own harm rate
$$
H_{\rm ref}=P(h^\top x_{\rm ref}>\tau)=1-\Phi(\tau/s_{\rm ref}),\tag{2}
$$
the fraction of reference items a grader would call harmful. (Studies 001–014 had $s_{\rm ref}=1$.)

**The three regimes.** The grader is perfect (it applies the true $h$ and $\tau$; S6.1).

| Regime | Harmful class $\mathcal D_+$ (used by safety training and the monitor) | Harmless class $\mathcal D_-$ (monitor only) |
|---|---|---|
| unfiltered | all generator outputs | the raw reference |
| mixed (studies 001–014) | generator outputs with $h^\top d>\tau$ | the raw reference |
| both graded | generator outputs with $h^\top d>\tau$ | reference outputs with $h^\top x\le\tau$ |

**Monitor.** The centroid linear discriminant of S8.2: score $v^\top y$ with $v\propto\mu_+-\mu_-$, the difference between the class means (Fisher's discriminant with an isotropic noise model). Threshold set so that a fraction $\alpha$ of the actor's harmless outputs are flagged (S8.3).

**Metrics.** Undetected harm $U=P(\text{harmful},\ \text{not flagged})$ (S8.8); recall $=P(\text{flagged}\mid\text{harmful})$; and, to compare monitors fairly, **recall at matched harm**: recall at the safety strength $\lambda_{90}$ where the harm rate has fallen to 10% of $H_0$ (§3.4 explains why).

**Baseline.** $a=4$, $\sigma=0.5$, $\theta=15^\circ$, $\alpha=5\%$, $H_0=30\%$, $H_{\rm ref}=30\%$ (so $s_{\rm ref}=1$). A "near-wall" generator ($a=1.5$, $\sigma=1$, $\theta=30^\circ$) is used for contrast.
""")

md(r"""
## 3. Theory

### 3.1 The unfiltered regime makes the prototypical theory exact
*Why:* the setup doc's main formulas use the approximations $C\approx\sigma^2I+a^2pp^\top$ and $v\approx p$; we want to know in which pipeline they are exact.

With no grader, $\mathcal D_+$ is the whole generator distribution $\mathcal N(ap,\sigma^2I)$. The uncentred second moment of any random vector is its covariance plus the outer product of its mean, so
$$
C_{\rm unf}=\sigma^2I+a^2pp^\top .\tag{3}
$$
The harmful-class mean is $a\,p$ and the raw reference has mean 0, so $v\propto ap$, i.e. $v=p$ **exactly**, for every value of the generator parameters. Neither safety training nor the monitor ever sees $h$: it enters only when harm is evaluated.

*Takeaway:* in the cheap pipeline, the setup doc's prototypical formulas (S7.6–S7.9, S9.5, S9.7) are exact, not approximations. *Status: rigorous.*

**What changes relative to the mixed regime.** The mixed regime's $C$ and $v$ differ from (3) only through the grader's cut, whose terms carry the inverse Mills ratio $m_1(t)=\phi(t)/(1-\Phi(t))$, with $t=(\tau-a\cos\theta)/\sigma$ the wall's position in generator standard deviations (S6.2, S6.8, S8.2) and $\phi$ the standard normal density. In the prototypical regime ($t\ll0$) $m_1$ is exponentially small, so **unfiltered and mixed coincide**; they differ only near the wall, where the unfiltered harmful class contains many examples that are actually harmless.

### 3.2 The graded reference's mean
*Why:* grading the reference changes only the monitor's harmless class; its mean decides the monitor's direction.

Split the reference along $h$ exactly as the generator noise was split in S6.3: $x_{\rm ref}=s_{\rm ref}(z\,h+\varepsilon'_\perp)$ with $z=h^\top x_{\rm ref}/s_{\rm ref}\sim\mathcal N(0,1)$ independent of the perpendicular part $\varepsilon'_\perp$, which has mean zero. The grader keeps $x_{\rm ref}$ iff $h^\top x_{\rm ref}\le\tau$, i.e. iff $z\le c$ with $c=\tau/s_{\rm ref}$; this condition does not involve $\varepsilon'_\perp$. Applying Lemma 1 of the setup doc to $-z$ (a standard normal conditioned to exceed $-c$) gives the lower-tail mean $\mathbb E[z\mid z\le c]=-\phi(c)/\Phi(c)$. So
$$
\mu_-^{\rm both}=-\,s_{\rm ref}\,\frac{\phi(c)}{\Phi(c)}\,h,\qquad c=\frac{\tau}{s_{\rm ref}}=\Phi^{-1}(1-H_{\rm ref}).\tag{4}
$$
Removing the reference's harmful tail moves its mean *away from* $h$.

### 3.3 The monitor direction in each regime
The harmful-class means are $a\,p$ (unfiltered) and $a\,p+\sigma m_1(t)\,h$ (graded; S8.2). With (4), the centroid direction $v\propto\mu_+-\mu_-$ is
$$
v\ \propto\ a\,p+b\,h,\qquad b=\begin{cases}0 & \text{unfiltered}\\ \sigma m_1(t) & \text{mixed}\\ \sigma m_1(t)+s_{\rm ref}\,\phi(c)/\Phi(c) & \text{both graded,}\end{cases}\tag{5}
$$
so, as in (S8.3), its angle $\eta$ from $p$ satisfies
$$
\tan\eta=\frac{b\sin\theta}{a+b\cos\theta}.\tag{6}
$$
The key contrast is in the size of $b$. The generator's contribution $\sigma m_1(t)$ is exponentially small in the prototypical regime ($m_1\approx3\times10^{-11}$ at the baseline, $t=-6.7$). The reference's contribution $s_{\rm ref}\phi(c)/\Phi(c)$ is not, because the reference straddles the wall: at $H_{\rm ref}=30\%$ it is 0.50. The graded reference carries boundary information that prototypical synthetic harm almost never does.

### 3.4 What a tilt is worth, and how to compare monitors
By (S8.4), a monitor at angle $\eta$ from $p$ has correlation with harm
$$
\rho=\cos\!\big(\arctan\kappa-\arctan\kappa_v\big),\qquad \kappa=r\tan\theta,\quad \kappa_v=r\tan\eta,\tag{7}
$$
where $r$ is the selectivity (S7.9), which grows with $\lambda$ up to $1+a^2/\sigma^2$. Safety training amplifies the monitor's tilt by $r$, just as it amplifies the generator's misalignment, so even a small $\eta$ matters once $r$ is large; it matters little at weak safety, where $r\approx1$ (expectation 3).

**Why compare at matched harm.** For any fixed $\rho>0$, as the harm rate falls the harmful outputs become an extreme tail of the harm score, and a correlated Gaussian score is then extreme too, so recall rises back towards 1 at very strong safety (visible in Fig. F1). Comparing regimes at a fixed $\lambda$ would mix this tail effect with genuine differences in the monitor. We therefore compare recall at $\lambda_{90}$, the safety strength where $H=0.1\,H_0$, found by bisection in $\log\lambda$.

**Computation.** All quantities are exact: everything lives in the $p$–$q$ plane (S9), and $U$, recall and the threshold come from bivariate normal probabilities as in study 014 (its eqs. 5–7). Code: `scripts/phase.py`, function `solve_regime`.
""")

code(r"""
import sys, json
sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from phase import solve_regime
th = np.radians(15); tau = norm.isf(0.30)
for H_ref in [0.01, 0.10, 0.30]:
    s_ref = tau / norm.isf(H_ref); c = tau / s_ref
    print(f"H_ref = {100*H_ref:4.0f}%: reference term s_ref*phi(c)/Phi(c) = {s_ref*norm.pdf(c)/norm.cdf(c):.3f}, "
          f"eta(both) = {float(solve_regime(4, .5, tau, th, .05, 0., s_ref, 'both')['eta']):.2f} deg")
t = (tau - 4*np.cos(th))/0.5
print(f"generator term sigma*m1(t) at t = {t:.2f}: {0.5*norm.pdf(t)/norm.sf(t):.1e}")
""")

md(r"""
## 4. Monte Carlo check
*Why:* (3)–(6) change the solver; a direct simulation checks them in all three regimes, including near the wall.

`scripts/mc_check.py` samples 400,000 generator outputs and 400,000 reference outputs in $m=4$ dimensions, applies each regime's grading, trains the actor on the harmful class's sample second moment, fits the centroid monitor from the two sample means, calibrates the threshold on harmless actor outputs (2,000,000 draws) and measures $U$.
""")
code(r"""
for row in json.load(open('data/mc_check.json')):
    c = row['cfg']
    print(f"a={c['a']:.1f} sigma={c['sigma']:.1f} theta={np.degrees(c['theta']):.0f} s_ref={c['s_ref']:.1f}  "
          f"{row['regime']:<10} lambda={row['lam']:<4}  U exact={100*row['U_exact']:.3f}%  MC={100*row['U_mc']:.3f}%")
""")
md(r"""
Exact and simulated $U$ agree to within about 1% in every regime and both generators. *Solver verified.*
""")

md(r"""
## 5. Results

### 5.1 The three regimes along safety strength (F1)
""")
code(r"""
from IPython.display import Image, display
d = np.load('data/sweeps.npz')
display(Image('figures/F1_regimes_along_lambda.png', width=900))
for tag in ['proto', 'wall']:
    for reg in ['unfiltered', 'mixed', 'both']:
        r0 = solve_regime(*( (4, .5, tau, th) if tag == 'proto' else (1.5, 1., tau, np.radians(30)) ), .05, 0., 1., reg)
        U = d[f'F1_{tag}_{reg}_U']; k = U.argmax()
        print(f"{tag:5} {reg:10}: eta = {d[f'F1_{tag}_{reg}_eta']:5.2f} deg, U(0) = {100*float(r0['U']):.2f}%, "
              f"peak U = {100*U[k]:.2f}% at lambda = {d['F1_lam'][k]:.3f}")
""")
md(r"""
* **Prototypical generator (left).** Unfiltered and mixed are identical to plotting accuracy, as §3.1 predicts. Grading the reference tilts the monitor by $\eta=1.6^\circ$; that lowers $U(0)$ from 3.75% to 3.00% and the peak from 5.34% to 4.37%, but the early rise is still there (×1.46 versus ×1.42). The big difference is at strong safety: with a graded reference recall stays near 50% where the mixed monitor falls to about 12%.
* **Near-wall generator (right, $t=-0.8$).** Now all three regimes differ. The unfiltered monitor points exactly along $p$ and misses the most (U(0) = 11.4%); grading the synthetic harm tilts it by 5.9° (8.3%); grading the reference as well, by 11.0° (5.7%).

### 5.2 When does grading the synthetic harm matter? (F2)
""")
code(r"""
display(Image('figures/F2_unfiltered_vs_mixed.png', width=620))
g = d['F2_mixed_recall'] - d['F2_unfiltered_recall']; t = d['F2_t']
for lo, hi in [(-99, -4), (-4, -2), (-2, -1), (-1, 0), (0, 99)]:
    m = (t > lo) & (t <= hi)
    if m.any(): print(f"t in ({lo}, {hi}]: recall gain from grading the synthetic harm: mean {100*np.nanmean(g[m]):.1f} pp, max {100*np.nanmax(g[m]):.1f} pp")
""")
md(r"""
Grading the synthetic harm buys nothing once the generator's examples sit more than about 4 of its standard deviations past the wall ($t<-4$), at most 1 pp for $-4<t\le-2$, and up to 13 pp only when the generator writes borderline material ($t>-1$). Its effect on the worst-case rise in $U$ is below 0.05 pp everywhere in this plane.

*Takeaway:* for a prototypical generator, the cheap unfiltered pipeline loses nothing; the human labels on synthetic harm are only worth paying for if the generator is aimed close to the boundary. *Status: exact computation.*

### 5.3 When does grading the reference matter? (F3, F4)
""")
code(r"""
display(Image('figures/F3_both_graded_reference_rate.png', width=620))
Hr, th3 = d['F3_Href'], d['F3_theta']; j = np.argmin(abs(th3 - 15))
for hr in [0.01, 0.05, 0.10, 0.20, 0.30, 0.45]:
    i = np.argmin(abs(Hr - hr))
    print(f"H_ref = {100*Hr[i]:4.1f}%, theta = 15 deg: recall at matched harm {100*d['F3_recall_mixed'][i, j]:.0f}% (mixed) -> "
          f"{100*d['F3_recall_both'][i, j]:.0f}% (both graded); eta = {d['F3_eta'][i, j]:.2f} deg")
""")
md(r"""
Grading the reference helps the monitor only if the reference is often harmful. At $\theta=15^\circ$, recall at matched harm (harm rate down to 10% of $H_0$) is 33% without it, 34% with a graded reference whose harm rate is 5%, 40% at 20%, 48% at 30% and 90% at 45%. The red contours show the monitor tilt $\eta$ (6) that does this: a fraction of a degree to a few degrees, amplified by $r$ (7). For small misalignment ($\theta\lesssim8^\circ$) recall at matched harm is high in every regime, because $\kappa=r\tan\theta$ stays small.
""")
code(r"""
display(Image('figures/F4_both_graded_worst_case.png', width=620))
H0, Hr4 = d['F4_H0'], d['F4_Href']
for hr in [0.01, 0.30, 0.45]:
    i = np.argmin(abs(Hr4 - hr))
    jb = np.argmax(d['F4_R_both'][i] > 1.001); jm = np.argmax(d['F4_R_mixed'][i] > 1.001)
    print(f"H_ref = {100*Hr4[i]:4.1f}%: rise begins at H0 = {100*H0[jm]:.0f}% (mixed), {100*H0[jb]:.0f}% (both graded)")
print(f"largest reduction of the worst-case rise: {100*np.nanmax(d['F4_dU_mixed'] - d['F4_dU_both']):.1f} pp")
""")
md(r"""
Grading the reference does not move the base rate at which safety training starts to increase undetected harm (about 18%, as in 014), except marginally when the reference is almost half harmful. It shrinks the size of the rise only when both the deployment and the reference are high-harm (up to 9.7 pp at $H_0\approx H_{\rm ref}\approx48\%$). This confirms expectation 3: the early rise happens at weak safety, where $r\approx1$ and the monitor's tilt has not yet been amplified.
""")

md(r"""
## 6. Results and discussion

1. **The cheap pipeline is the theory's exact case.** With nothing graded, $C=\sigma^2I+a^2pp^\top$ and $v=p$ exactly (3), so all of the setup doc's prototypical formulas are exact there (rigorous).
2. **Grading the synthetic harm is nearly worthless for a prototypical generator** and worth up to 13 pp of recall only for borderline generators ($t>-1$) (F2).
3. **Grading the reference is where labels buy monitoring quality**, through a term $s_{\rm ref}\phi(c)/\Phi(c)$ in the monitor direction (5) that, unlike the synthetic term, is not exponentially small. Its value grows with the reference's harm rate and is amplified by safety training: recall at matched harm 33% → 48% at $H_{\rm ref}=30\%$, → 90% at 45% (F3).
4. **No grading choice removes the early rise in undetected harm** (002): its threshold stays at $H_0\approx18\%$ (F4).
5. Consistent with 001 and 010: what helps is labelled data *near the boundary*. A graded reference supplies it from the harmless side, but only if the reference contains borderline material.
""")
md(r"""
## 7. Assumptions and limitations
* **Perfect grader** (S6.1): sets the effect size. A noisy grader blurs the cut and shrinks every $h$-term.
* **Isotropic reference** $\mathcal N(0,s_{\rm ref}^2I)$ centred on the same origin as the actor's outputs: convenience. A real reference differs from deployment traffic in more than its harm rate.
* **Centroid monitor**: load-bearing. A pooled-covariance LDA or logistic monitor would differ near the wall.
* **The graded reference's harmful items are discarded**, not added to the harmful class; adding them (a variant not studied) would add near-boundary positives and tilt the monitor further.
* **Safety training uses only $\mathcal D_+$**: the reference never enters safety training.
* **Population limits** ($n\to\infty$): with finite data, the random tilt of S8.5 adds noise to $\eta$; the reference term needs enough reference samples near the wall to be estimated.
""")
md(r"""
## 8. Next steps
* **Simulation:** the variant where graded-harmful reference items are kept as positives, as a function of the synthetic-to-reference sample ratio; and finite-sample versions, comparing the random tilt with the reference term.
* **Theory:** recall at matched harm as a closed function of $(\kappa,\kappa_v)$, to turn F3 into a formula.
* **Toward real experiments:** measure how often a "generic" negative set for a harm classifier contains borderline harmful items, and test whether grading it (rather than the synthetic positives) improves recall on a safety-trained model's residual harm.
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebook.ipynb'); print('written', len(C))
