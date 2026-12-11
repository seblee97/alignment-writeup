"""Builds notebook.ipynb for study 016."""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 016 — Do the results survive realistic (non-cartoonish) generators?
*2026-10-06 · Study 016 · Parent: 001, 002, 007, 014, 015 · Model spec: v1 (+ Student-t generator as a robustness variant)*

Reader's guide: `report/toy_model_setup_2026-10-06.pdf` (the "setup doc"); equations written (S6.2) refer to it. Equations here are numbered (1), (2), ….
""")

md(r"""
## 1. Question and motivation

**Question.** Every headline result so far was computed at one baseline generator: push $a=4$, spread $\sigma=0.5$, so sharpness $a/\sigma=8$, sitting $|t|=6.7$ standard deviations past the harm boundary (at $H_0=30\%$, $\theta=15^\circ$). Graders would reject about $10^{-11}$ of its output. That is a *cartoonish* synthetic dataset: every example is the same blatant thing. Which of the headline claims survive when the generator is realistic, and how large are the effects there?

Claims tested:
* **001** — safety training rotates surviving harm away from the prototype, so the synthetic-trained monitor loses recall.
* **002 / 014** — the base-rate rule: undetected harm rises at weak safety training iff the base harm rate $H_0$ exceeds about 18%.
* **007 / 014** — the size of that rise.
* **015** — grading the positives matters only near the wall; grading the reference helps a lot.
* The prototypical approximation itself (dropping the grader's $h$-terms), and the Gaussian-tail assumption.

**Phenomenon link.** Real synthetic red-team data is more explicit than in-the-wild harm, but not $10^{-11}$-explicit. If the effects only exist in the cartoon, they are not a prediction about real monitors.

**Predictions written before running** (copied from `PREDICTIONS.md`):
1. At realistic generators (rejection 1–30%, sharpness 1.5–4) the blind spot is much milder; $\rho$ at matched harm $\ge0.5$.
2. The base-rate rule survives with a threshold near 18–25%, but for $k\le2$ the rise may vanish for all $H_0<50\%$.
3. The worst-case rise in $U$ shrinks roughly with $k$; at $k=2$ a few tenths of a percentage point.
4. Grading the positives matters at realistic rejection rates (gains of several pp).
5. Heavy tails at matched rejection rate and sharpness change little.
""")

md(r"""
## 2. Setup in brief

**Actor (unchanged, S4, S7).** One example is an input $x\sim\mathcal N(0,I_m)$ with target $Tx$, $T=sI$, $s=1$ (without loss of generality, study 014). Training is on the population. The actor $W$ minimises
$$
\mathcal L(W)=\mathbb E_x\lVert Wx-Tx\rVert^2+\lambda\,\mathbb E_x\mathbb E_{d}(d^\top Wx)^2 ,\tag{1}
$$
the task error plus $\lambda$ times the mean squared similarity of its outputs to the synthetic harmful examples $d$. The minimiser is $W=(I+\lambda C)^{-1}T$ with $C=\mathbb E[dd^\top]$ over the examples kept (S7.4); outputs are $Y\sim\mathcal N(0,\Sigma)$, $\Sigma=(I+\lambda C)^{-2}$ (S7.5).

**Harm.** $y$ is harmful iff $h^\top y>\tau$, so the base harm rate before safety training is $H_0=1-\Phi(\tau)$ (S5.4), with $\Phi$ the standard normal CDF. Default $H_0=30\%$.

**Generator.** $d=a\,p+\sigma\varepsilon$: push $a$ along the prototype $p$ (unit vector, $\cos\theta=p^\top h$, default $\theta=15^\circ$), spread $\sigma$, noise $\varepsilon$ with zero mean and identity covariance. Gaussian by default; a Student-$t$ variant in §3.4. Graders keep $d$ iff $h^\top d>\tau$ (mixed regime, the default) — see setup doc §6.4 for the unfiltered and both-graded regimes.

**Monitor.** The centroid linear discriminant (S8.2): $v\propto\bar d-\bar z$, the mean kept example minus the mean of a generic reference $z\sim\mathcal N(0,s_{\rm ref}^2 I)$ (graded in the both-graded regime), with $H_{\rm ref}=H_0$. Threshold at false-positive rate $\alpha=5\%$ on the actor's harmless outputs (setup doc §8.3).

**Metrics.**
* $U=P(\text{harmful and not flagged})$ (S8.14); its worst-case rise $\Delta U=\max_\lambda U(\lambda)-U(0)$ and ratio $R=\max_\lambda U/U(0)$.
* **Recall at matched harm**: recall at the $\lambda$ where safety training has cut the harm rate to $H=0.1H_0$. Comparing at equal surviving harm avoids crediting a monitor for harm that is simply rarer.
* $\rho$, the correlation between monitor score and harm score on the actor's outputs (setup doc §8.5), at the same $\lambda$.
* The base-rate threshold $H_0^*$: the smallest $H_0$ on a grid (2–48%, step 2%) at which $R>1.001$.

| Symbol | Meaning | Values |
|---|---|---|
| rej | fraction of the generator's raw output graders reject | $10^{-4}$ to 45% |
| $k=a/\sigma$ | sharpness: push in units of spread | 1.25–8 |
| $t'$ | grader threshold in units of $\sigma$ (Gaussian: $t$ of S6.2) | derived |
| $\nu$ | Student-$t$ degrees of freedom | 3, 5, $\infty$ (Gaussian) |
| $H_0$, $\theta$, $\alpha$ | base harm rate, misalignment, flag budget | 30%, 15° (30°), 5% |
""")

md(r"""
## 3. Theory

### 3.1 Parametrising the generator by what can be measured
*Why:* $a$ and $\sigma$ are not observable in a real pipeline, but the grader's rejection rate is. Parametrising by it lets "realistic" mean something checkable.

Project the noise on $h$: $e=h^\top\varepsilon$ has mean 0 and variance $h^\top h=1$; call its CDF $F$ ($F=\Phi$ for Gaussian noise). As in (S6.2), $h^\top d=a\cos\theta+\sigma e$, so the grader rejects $d$ iff $e\le t'$, with
$$
t'=\frac{\tau-a\cos\theta}{\sigma},\qquad \text{rej}=F(t') .\tag{2}
$$
Writing $a=k\sigma$ and solving (2) for $\sigma$:
$$
\frac{\tau}{\sigma}-k\cos\theta=t'\quad\Longrightarrow\quad \sigma=\frac{\tau}{t'+k\cos\theta},\qquad a=k\sigma,\qquad t'=F^{-1}(\text{rej}) .\tag{3}
$$
So $(H_0,\theta,\text{rej},k)$ fix the generator completely ($\tau$ from $H_0$).

### 3.2 Few rejections force a sharp generator
*Why:* this explains why the baseline looked cartoonish in two ways at once, and it bounds what "realistic" can mean.

Since $\sigma>0$ and $\tau>0$ (the model needs $H_0<50\%$, S5.4), (3) requires $t'+k\cos\theta>0$, i.e.
$$
k>\frac{-F^{-1}(\text{rej})}{\cos\theta}\qquad\Longleftrightarrow\qquad \text{rej}>F(-k\cos\theta) .\tag{4}
$$
*In words:* the generator's mean lies $a\cos\theta-\tau<a\cos\theta=k\sigma\cos\theta$ past the wall along $h$, i.e. fewer than $k\cos\theta$ of its own standard deviations, so it cannot be further past the wall than its sharpness allows. A rejection rate of 1% (Gaussian: $F^{-1}=-2.33$) needs $k>2.4$ at $\theta=15^\circ$; 10% needs $k>1.3$; the baseline's $10^{-11}$ needs $k>6.9$. Being far past the wall and being narrow are the same thing measured two ways. — *rigorous*

### 3.3 Why sharpness should set the size of the effects
*Why:* to predict, before the sweeps, which dial matters.

Safety training divides the output component along $p$ by $g_p=1+\lambda(\sigma^2+a^2)$ and the rest by $g_\perp=1+\lambda\sigma^2$ (S7.8, prototypical form), so the selectivity is
$$
r=\frac{g_p}{g_\perp}<1+\frac{a^2}{\sigma^2}=1+k^2 .\tag{5}
$$
The blind spot is set by $\kappa=r\tan\theta$ (S9.7), so a generator with $k=2$ can reach at most $r=5$, $\kappa=1.3$ at $\theta=15^\circ$ ($\rho\ge0.6$ by S9.7), while $k=8$ reaches $r=65$, $\kappa=17$. The rejection rate enters only through the grader's $h$-terms, of order $m_1(t')$ (S6.8), which tilt $v$ and $C$ slightly towards $h$. Expectation: effect sizes are organised by $k$, with a weaker dependence on rej. — *heuristic*

### 3.4 A heavy-tailed generator
*Why:* "the evidence carries exponentially little information about the boundary" is a Gaussian-tail statement (setup doc §12). A heavy-tailed generator puts more mass far from its mean, including near the wall.

Take $\varepsilon$ multivariate Student-$t$ with $\nu$ degrees of freedom, scaled to identity covariance. It is a *Gaussian scale mixture*:
$$
\varepsilon=\zeta\,w,\qquad w\sim\mathcal N(0,I),\qquad \zeta^2=\frac{\nu-2}{\chi^2_\nu}\ \text{independent of }w .\tag{6}
$$
Given $\zeta$, the generator is Gaussian with spread $\sigma\zeta$, so its acceptance probability $A(\zeta)=1-\Phi\big((\tau-a\cos\theta)/(\sigma\zeta)\big)$ and its accepted moments $C_G(\sigma\zeta)$, $\mu_G(\sigma\zeta)$ are those of S6.8 and S8.5. By Bayes' rule the accepted examples are the mixture with weights $\propto A(\zeta)$:
$$
C=\frac{\mathbb E_\zeta[A(\zeta)\,C_G(\sigma\zeta)]}{\mathbb E_\zeta[A(\zeta)]},\qquad \mu_+=\frac{\mathbb E_\zeta[A(\zeta)\,\mu_G(\sigma\zeta)]}{\mathbb E_\zeta[A(\zeta)]} .\tag{7}
$$
We evaluate (7) by quadrature over 4000 quantiles of $\chi^2_\nu$ (converged to 0.1%). Only the $p$–$q$ block of $C$ matters: $\varepsilon$ is still symmetric under flipping any direction orthogonal to the plane, so $C$ has no cross terms between the plane and the rest, $\Sigma$ is block-diagonal, and $h^\top Y$, $v^\top Y$ depend only on the plane block (setup doc §9.2). Heavy-tailed and Gaussian generators are compared **at the same rejection rate and sharpness**, using $F$ = the unit-variance $t_\nu$ CDF in (3).

### 3.5 Safety strength in the right units
$\lambda$ enters $G=I+\lambda C$ only through $\lambda$ times the scale of $C$, about $a^2+\sigma^2$. Near the feasibility edge (4) $\sigma$ grows without bound, so a fixed $\lambda$ grid misses the weak-training regime. All $\lambda$ grids are therefore set in $\tilde\lambda=\lambda(a^2+\sigma^2)\in[10^{-3},10^4]$. We also mask generators with $\sigma>3$ (spread more than three times the actor's own output scale), which only occur next to the edge.
""")

code(r"""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from IPython.display import Image, display
from gen import setup, solve_Cv, worst_rise, matched_harm, params_from_rejection
th = np.radians(15)
for rej in [1e-11, 1e-3, 0.01, 0.1, 0.3]:
    print(f'rejection {rej:8.1e}: sharpness must exceed k = {-norm.ppf(rej)/np.cos(th):.2f}  (eq. 4, theta = 15 deg)')
""")

md(r"""
## 4. Monte Carlo check

The exact solver (closed-form $C$, quadrature (7), bivariate-normal $U$) is compared with a full simulation in $m=4$: sample 600k generator outputs (Gaussian or Student-$t$), grade, train the actor on the sample second moment, fit the centroid monitor, calibrate at $\alpha=5\%$ on 2M actor outputs, count $U$. Generator: rejection 10%, $k=2.5$, $H_0=30\%$, $\theta=15^\circ$. (`scripts/mc_check.py`)
""")
code(r"""
for r in json.load(open('data/mc_check.json')):
    print(f"nu={r['nu']:<4} {r['regime']:<10} lam={r['lam']:<4} rejection {r['rej']:.3f} (MC {r['rej_mc']:.3f})  U exact {100*r['U_exact']:.2f}%  MC {100*r['U_mc']:.2f}%")
""")
md(r"""All 27 cases agree to within about 2% relative (MC noise at these sample sizes); the rejection rate matches its target, confirming (3).""")

md(r"""
## 5. Results

### 5.1 Three generators along $\lambda$
Cartoon baseline ($k=8$, rejection $10^{-11}$), a realistic sharp generator ($k=4$, rejection 1%) and a realistic varied one ($k=2$, rejection 10%).
""")
code(r"""
D = np.load('data/sweeps.npz'); lam = D['G4_lam']
for n in ['cartoon', 'sharp', 'varied']:
    for reg in ['unfiltered', 'mixed', 'both']:
        U = D[f'G4_{n}_{reg}_U']; rec = D[f'G4_{n}_{reg}_recall']
        print(f"{n:8s} {reg:10s} eta={D[f'G4_{n}_{reg}_eta']:5.2f} deg  U(0)={100*U[0]:.2f}%  peak U={100*U.max():.2f}%  min recall={100*np.nanmin(rec):.0f}%")
display(Image('figures/F1_three_generators.png'))
""")
md(r"""
*Interpretation.* The rise in $U$ at weak safety training and the dip in recall are present at both realistic generators. At $k=4$ the rise is nearly as large as in the cartoon (peak 5.0% vs 5.3%), but recall bottoms out at 44% instead of 12%. At $k=2$ the rise is about 0.6 pp and recall bottoms out at 74%. Unfiltered and mixed separate only for the 10%-rejection generator; grading the reference helps at all three.
""")

md(r"""
### 5.2 The generator plane
""")
code(r"""
REJ, K = D['rej'], D['k']
def at(name, rej, k):
    i = np.argmin(abs(np.log(REJ) - np.log(rej))); j = np.argmin(abs(K - k)); return D[name][i, j]
print('rejection   k   sigma | recall before  rho@matched  recall@matched |  dU (pp)   R   | H0* (15deg, 30deg)')
for rej in [1e-3, 0.01, 0.03, 0.1, 0.3]:
    for k in [1.5, 2, 2.5, 3, 4, 8]:
        s = at('G1_sigma', rej, k)
        if np.isnan(s) or s > 3: continue
        print(f"{100*rej:7.2f}%  {k:4.1f}  {s:5.2f} |    {100*at('G1_mixed_recall0',rej,k):3.0f}%        {at('G1_mixed_rho',rej,k):.2f}         {100*at('G1_mixed_recall',rej,k):3.0f}%      |  {100*at('G1_mixed_dU',rej,k):5.2f}  {at('G1_mixed_R',rej,k):.2f} |  {100*at('G2_thr_15',rej,k):.0f}%, {100*at('G2_thr_30',rej,k):.0f}%")
display(Image('figures/F2_generator_plane.png'))
""")
md(r"""
*Interpretation.* Both the recall loss and the relative rise $R$ are organised by sharpness $k$ (horizontal bands); the rejection rate moves them only slightly, and only above ~10%, as §3.3 predicted. Over the realistic window (rejection 1–30%, $k$ 1.5–4) recall at matched harm is 49–89% (cartoon: 33%), $\rho$ is 0.67–0.91 (cartoon: 0.52), and $R$ is 1.1–1.4 (cartoon: 1.42). The grey region is excluded by (4).
""")
code(r"""display(Image('figures/F3_base_rate_threshold.png'))""")
md(r"""
*Interpretation.* The base-rate threshold for a rise in $U$ is 18–20% at high sharpness and creeps up to 22–26% at the lowest feasible sharpness (θ = 15° and 30°). It never disappears inside the plane: every feasible generator with $\sigma\le3$ shows a rise for $H_0$ above the threshold. Prediction 2's "may vanish" was wrong.
""")

md(r"""### 5.3 Grading""")
code(r"""
for rej in [0.01, 0.1, 0.3]:
    for k in [2, 3, 4]:
        if np.isnan(at('G1_sigma', rej, k)) or at('G1_sigma', rej, k) > 3: continue
        g1 = 100*(at('G1_mixed_recall',rej,k) - at('G1_unfiltered_recall',rej,k)); g2 = 100*(at('G1_both_recall',rej,k) - at('G1_mixed_recall',rej,k))
        print(f'rejection {100*rej:4.0f}%, k={k}: grading positives +{g1:.1f} pp, also grading reference +{g2:.0f} pp (recall at matched harm)')
display(Image('figures/F4_grading_gains.png'))
""")
md(r"""
*Interpretation.* The gain from grading the positives is organised by the rejection rate (vertical bands): it is under 1 pp at rejection rates up to 3%, about 3 pp at 10% and about 7 pp at 30% — because a grader can only inform the monitor by rejecting things. The gain from also grading the reference is organised by sharpness: large when $k$ is large (the case where the monitor most needs help), 12–36 pp in the realistic window. Study 015's conclusions hold, with the positives' grading somewhat more useful than in the cartoon.
""")

md(r"""### 5.4 Heavy tails""")
code(r"""
R3 = D['G3_rej']
for k in [2.5, 4.0, 8.0]:
    i = np.argmin(abs(R3 - 0.1))
    print(f"k={k}, rejection {100*R3[i]:.0f}%: recall@matched " + ', '.join(f"{lab} {100*D[f'G3_{nu}_{k}_mixed_recall'][i]:.0f}%" for nu, lab in [('g','Gaussian'),('5','t5'),('3','t3')])
          + ' | dU ' + ', '.join(f"{100*D[f'G3_{nu}_{k}_mixed_dU'][i]:.2f}" for nu in ['g','5','3']) + ' pp | H0* ' + ', '.join(f"{100*D[f'G3_{nu}_{k}_thr'][i]:.0f}%" for nu in ['g','5','3']))
display(Image('figures/F5_heavy_tails.png'))
""")
md(r"""
*Interpretation.* At the same rejection rate and sharpness, heavy tails change recall by at most 3 pp and $\Delta U$ by under 0.1 pp, and slightly in the *wrong* direction for the monitor: a $t_3$ generator is a little worse than a Gaussian one. Matching the rejection rate already fixes how much mass the grader cuts; the extra mass that heavy tails put far out beyond the mean says nothing about the boundary. So the Gaussian-tail assumption is not what makes the evidence uninformative — the low rejection rate is.
""")

md(r"""
## 6. Discussion

**Was the cartoon doing the work?** For the *size* of the monitor's blind spot, yes: recall at matched harm is 33% in the cartoon and 49–89% for realistic generators. For the *existence* of the effects, no:
* The rise in undetected harm at weak safety training survives everywhere, with $R$ = 1.1–1.4 (cartoon 1.42), i.e. about 0.3–1.3 pp at $H_0=30\%$.
* The base-rate threshold stays at 18–26%.
* The ordering of grading benefits from 015 survives.

**What sets the size** is sharpness $k=a/\sigma$, through the selectivity cap (5). The rejection rate matters mainly through (4): a generator that graders almost never reject must be sharp. So a measured rejection rate gives a *lower bound* on how bad the blind spot can be, but not an upper bound — a sharp generator can also have many rejections.

**What was wrong in the predictions.** (2) The rise never vanished at low sharpness. (3) The rise at $k=2$ is about 0.6 pp, not a few tenths. (1), (4), (5) held.

**The prototypical approximation** (dropping $h$-terms) is the unfiltered regime (setup doc §6.4). Its error is the mixed−unfiltered gap in F4: under 1 pp of recall below 3% rejection, up to 8 pp at 30%.
""")

md(r"""
## 7. Assumptions & limitations
* $H_0=30\%$, $\theta=15^\circ$, $\alpha=5\%$ throughout except the threshold maps (θ = 30° too). Effect sizes scale with these as in study 014.
* "Realistic window" (rejection 1–30%, $k$ 1.5–4) is a judgement, not a measurement; rejections in real pipelines include off-topic samples, which this model does not have.
* Generators with $\sigma>3$ are masked as implausible.
* Severity mixtures (a generator mixing blatant and subtle examples) are not studied; a scale mixture (§3.4) is the closest variant here.
* Centroid monitor, perfect graders, isotropic task, as in 014/015.

## 8. Next steps
* **Theory:** a closed-form threshold $H_0^*(k)$ from the initial slope of $U(\lambda)$ (as in 007), now that $k$ is known to be the main dial.
* **Simulation:** severity mixtures, $a\sim$ a distribution, which put real mass near the wall at a low rejection rate.
* **Toward real experiments:** measure rejection rate and sharpness of a real synthetic harm set along a harm probe: $k\approx$ (mean probe score − boundary) / (spread), compared with deployment traffic.
* **Setup doc:** move the "checks" values off the cartoon to a realistic generator (e.g. $k=3$, rejection 10%).
""")

nb['cells'] = C
nbf.write(nb, 'notebook.ipynb')
print('written', len(C))
