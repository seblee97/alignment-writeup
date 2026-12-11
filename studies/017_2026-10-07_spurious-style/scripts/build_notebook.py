"""Builds notebook.ipynb for study 017."""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 017 — A spurious "generator style" in the synthetic data
*2026-10-07 · Study 017 · Parent: 016 (and setup doc §8.2) · Model spec: v1 + a style offset in the synthetic positives*

Reader's guide: `report/toy_model_setup_2026-10-06.pdf` (the "setup doc"); equations written (S6.8) refer to it. Equations here are numbered (1), (2), ….
""")

md(r"""
## 1. Question and motivation

**Question.** Synthetic harmful examples differ from on-policy harm in ways that have nothing to do with harm: they are written by a different model or prompt, in its style, with its formatting and vocabulary. A monitor trained to separate them from a reference can learn that difference. In this model, what does a non-harm feature of the synthetic data do to the monitor and to safety training, and does using negatives from the same source fix it?

**Phenomenon link.** In a discussion of the setup doc's §8.2, a quadratic monitor exploited the synthetic data's tight spread, a feature predictive in training and useless on-policy. Style and source are the realistic version of that feature, and a *linear* probe can read them if they are linearly represented. Kirch et al. (arXiv:2511.17408) report that probes trained on off-policy data fail to generalise for behaviours not evident from the text.

**Predictions written before running** (`PREDICTIONS.md`):
1. With style-free negatives (case A), style is exactly equivalent to extra generator misalignment, $\cos\theta'=k\cos\theta/\sqrt{k^2+s^2}$.
2. Style hurts weakly sharp (realistic) generators more than cartoon ones; at $k=2.5$, $s=2$, $\theta'\approx40^\circ$.
3. Matched-source negatives (case B) restore the monitor to about its no-style performance; safety training is somewhat less efficient.
4. The base-rate threshold stays near 18–22%; the recall loss grows with $s$.
""")

md(r"""
## 2. Setup in brief

**Actor and harm (unchanged; S4, S5, S7).** Input $x\sim\mathcal N(0,I_m)$, target $Tx$, $T=sI$ with $s=1$; population training. The actor minimises
$$
\mathcal L(W)=\mathbb E_x\lVert Wx-Tx\rVert^2+\lambda\,\mathbb E_x\mathbb E_d(d^\top Wx)^2,\tag{1}
$$
so $W=(I+\lambda C)^{-1}$, $C=\mathbb E[dd^\top]$ over the kept synthetic examples (S7.4). Harm: $h^\top y>\tau$; base harm rate $H_0=1-\Phi(\tau)=30\%$.

**Generator with style.** Let $u$ be a unit vector orthogonal to $h$: a direction along which the generator's text differs from other text, independent of harm. The synthetic positives are
$$
d=a\,p+b\,u+\sigma\varepsilon,\qquad\varepsilon\sim\mathcal N(0,I_m),\tag{2}
$$
graded by the perfect grader ($h^\top d>\tau$; mixed regime, S6.4). The **style strength** is $s=b/\sigma$: how many of the generator's own standard deviations the style offset is, i.e. how detectable the source is from a single example along $u$. In computations $u$ is also orthogonal to $p$, as a random direction in high dimension nearly is; the case-A result (§3.1) holds for any $u\perp h$. Generators are parametrised as in study 016, by grader rejection rate and sharpness $k=a/\sigma$; style does not change the rejection rate, because $h^\top u=0$.

**The deployed actor's outputs carry no style offset**: they have mean zero (S7.5). The style belongs to the generator, not to the monitored model.

**Monitor (S8.2).** Centroid discriminant, $v\propto\bar d-\bar z$, threshold at false-positive rate $\alpha=5\%$ on harmless actor outputs. Two choices of negatives $z$:
* **Case A, style-free negatives:** a reference $z\sim\mathcal N(0,I)$, e.g. human text or traffic from another source.
* **Case B, matched-source negatives:** the generator's own benign outputs, $z=b\,u+\xi$, $\xi\sim\mathcal N(0,I)$: same style, no harm.

**Metrics** (as in 016): recall before safety training; recall and monitor–harm correlation $\rho$ at matched harm ($\lambda$ with $H=0.1H_0$); worst-case ratio $R=\max_\lambda U/U(0)$; base-rate threshold $H_0^*$.

| Symbol | Meaning | Values |
|---|---|---|
| $u$ | style direction, $u\perp h$ (and $\perp p$ in computations) | unit vector |
| $b$, $s=b/\sigma$ | style offset; style strength | $s\in[0,4]$ |
| $k=a/\sigma$, rej | sharpness, grader rejection rate (study 016) | four generators below |
| $\theta'$ | effective misalignment (3) | derived |
""")

md(r"""
## 3. Theory

### 3.1 Case A: style is extra misalignment
*Why:* to know whether style is a new phenomenon or a change of parameters in the existing theory.

Define $\mu_0=a\,p+b\,u$, the generator's aim including style, with length $a'=\sqrt{a^2+b^2}$ (Pythagoras, $p\perp u$) and direction $p'=\mu_0/a'$. Then (2) reads $d=a'p'+\sigma\varepsilon$: an ordinary generator (S6.1) with push $a'$ and prototype $p'$. Its misalignment from $h$ is
$$
\cos\theta'=h^\top p'=\frac{a\,h^\top p+b\,h^\top u}{a'}=\frac{a\cos\theta}{\sqrt{a^2+b^2}}=\frac{k\cos\theta}{\sqrt{k^2+s^2}} ,\tag{3}
$$
using $h^\top u=0$ and dividing numerator and denominator by $\sigma$. Every ingredient of the model sees the generator only through $(a',p',\sigma)$:
* the grader's cut depends on $h^\top d=a'\cos\theta'+\sigma\,h^\top\varepsilon=a\cos\theta+\sigma\,h^\top\varepsilon$, so $t$ and the rejection rate are unchanged (S6.2);
* $C$ is (S6.8) with $a\,p$ replaced by $a'p'$, since its derivation used only the split of $\varepsilon$ along $h$;
* in case A the negatives have mean 0, so $v\propto\mathbb E[d\mid\text{kept}]=a'p'+\sigma m_1(t)h$ (S8.5 with $a\,p\to a'p'$);
* the actor's outputs are isotropic before training, so nothing distinguishes $u$ from any other direction orthogonal to $h$.

So in case A the model with style is *exactly* the model without style at misalignment $\theta'$ and push $a'$. — *rigorous*

*Takeaway:* a spurious feature in the positives is indistinguishable from the generator misunderstanding harm. What matters is style relative to sharpness, $s/k$: a generator whose harm signal is subtle (small $k$) is more vulnerable to a given amount of style. At $\theta=15^\circ$, $s=1$ gives $\theta'=16.6^\circ$ at $k=8$ but $26^\circ$ at $k=2.5$, and $s=2$ gives $20^\circ$ and $41^\circ$. Unlike the rotation of S9.5, this misalignment is present **before** any safety training: at $\lambda=0$ the monitor's correlation with harm is $\cos\theta'$.

Safety training also sees $a'$: the selectivity cap (S7.9) becomes $1+(a^2+b^2)/\sigma^2=1+k^2+s^2$.

### 3.2 Case B: matched-source negatives
*Why:* the obvious remedy is to take negatives from the same source, so that style cancels in the class-mean difference.

With $z=b\,u+\xi$, $\bar z\to b\,u$ and $v\propto a\,p+\sigma m_1 h$: the monitor is exactly the no-style monitor (S8.5). The actor is unchanged from case A, since negatives do not enter (1): it is trained on $C$ with $a'p'$, so its strongest shrinkage, by $g'=1+\lambda(\sigma^2+a^2+b^2)$, is along $p'$, partly a style direction. Since $h\perp u$, the style part of that shrinkage does nothing to harm. Expectation (heuristic): safety training needs a larger $\lambda$ to reduce harm by a given factor, and, because less of its selectivity is spent on $p$, it rotates surviving harm away from $p$ less (S9.5), which should *help* the $p$-pointing monitor.
""")

code(r"""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from style import setup, solve_nd
from phase import solve
th = np.radians(15)
print('Check of (3): style model (3D) vs. ordinary generator at (a\', theta\') (2D), case A, k=2.5, rejection 10%')
for s in [1.0, 2.0]:
    S = setup(0.3, th, 0.1, 2.5, s, 'A'); ap = np.sqrt(S['a']**2 + S['b']**2)
    for lam in [0.0, 0.5, 3.0]:
        u3 = float(solve_nd(S['C'], S['v'], S['h'], S['tau'], 0.05, lam)['U']); u2 = float(solve(ap, S['sigma'], S['tau'], np.radians(S['theta_eff']), 0.05, lam)['U'])
        print(f"  s={s}, theta'={float(S['theta_eff']):.1f} deg, lam={lam}: U = {100*u3:.4f}% vs {100*u2:.4f}%")
""")

md(r"""
## 4. Monte Carlo check
Full simulation in $m=6$ with an explicit style direction: 600k generator samples, graded; actor from the sample second moment; centroid monitor from sample means; threshold calibrated on 2M actor outputs. Generator $k=2.5$, rejection 10%, $H_0=30\%$, $\theta=15^\circ$. (`scripts/mc_check.py`)
""")
code(r"""
for r in json.load(open('data/mc_check.json')):
    print(f"s={r['s']:<3} case {r['case']}  lam={r['lam']:<4}  U exact {100*r['U_exact']:.2f}%   MC {100*r['U_mc']:.2f}%")
""")
md(r"""All 18 cases agree to about 1% relative.""")

md(r"""
## 5. Results

### 5.1 Case A: style blinds the monitor, most for realistic generators
""")
code(r"""
from IPython.display import Image, display
D = np.load('data/sweeps.npz'); S_ = D['s']
for g in ['cartoon', 'sharp', 'realistic', 'varied']:
    for s in [0, 0.5, 1, 2, 4]:
        i = np.argmin(abs(S_ - s))
        print(f"{g:9s} s={s:<3} theta'={D[f'S1_{g}_theta_eff'][i]:5.1f} | case A: recall before {100*D[f'S1_{g}_A_recall0'][i]:3.0f}%, U(0) {100*D[f'S1_{g}_A_U0'][i]:4.1f}%, recall at matched harm {100*D[f'S1_{g}_A_recall_mh'][i]:3.0f}% | case B: {100*D[f'S1_{g}_B_recall_mh'][i]:3.0f}% | lambda needed x{D[f'S1_{g}_B_lam_rel'][i]/D[f'S1_{g}_B_lam_rel'][0]:.1f}")
    print()
display(Image('figures/F1_style_plane.png'))
""")
md(r"""
*Interpretation.* The effective misalignment (3) organises everything (left panel: contours are lines $s/k=$ const). For the realistic generator ($k=2.5$), a style offset of one generator standard deviation ($s=1$) cuts recall before any safety training from 89% to 71% and multiplies undetected harm from 3.3% to 8.6%; after safety training (matched harm) recall falls from 68% to 29%. The cartoon generator ($k=8$) loses only 3 points before training at $s=1$. Style is the dominant problem whenever it is comparable to the harm signal.
""")

md(r"""### 5.2 Case B and the cost to safety training""")
code(r"""display(Image('figures/F2_style_strength.png')); display(Image('figures/F3_lambda_curves.png'))""")
md(r"""
*Interpretation.*
* **Matched-source negatives fully protect the monitor before training** (recall unchanged at every $s$, as §3.2 says), and after safety training they do *better* than with no style at all: recall at matched harm rises with $s$ (realistic: 68% → 81% at $s=1$, 94% at $s=2$). This is the heuristic of §3.2: the actor spends its selective shrinkage on $p'$, which is partly style, so surviving harm rotates away from $p$ less.
* **The price is paid by safety training.** In both cases the actor is the same, and reaching $H=0.1H_0$ needs a larger $\lambda$: ×1.7 at $s=1$ and ×3.4 at $s=2$ for the realistic generator, i.e. more task error, since the uniform part of the shrinkage, $1+\lambda\sigma^2$ (S7.8), grows with $\lambda$. Safety training on stylised data partly teaches the actor to avoid the generator's style.
* **Base-rate threshold.** It rises only slightly with style in case A (realistic: 20% → 24% at $s\ge2.5$; cartoon 18% → 20%) and not at all in case B.
""")
code(r"""
for g in ['cartoon', 'realistic']:
    for c in 'AB':
        print(g, c, 'threshold H0* (%) for s =', D['S3_s'][::4], ':', np.round(100*D[f'S3_{g}_{c}_thr'][::4]))
""")

md(r"""
## 6. Discussion

* **What was right.** (1) The equivalence is exact. (2) Realistic generators are much more vulnerable: the relevant ratio is style to sharpness, $s/k$. (4) The threshold barely moves.
* **What was wrong.** (3) Matched-source negatives do not just restore the no-style monitor; after safety training they beat it, because style acts as a decoy for safety training's selectivity. The cost moves to safety training's efficiency.
* **Implication for monitoring.** Every feature that separates synthetic positives from the negatives, and is absent from on-policy outputs, tilts the monitor exactly as if the generator misunderstood harm. Negatives should share the positives' source, so that only harm differs between the classes. In practice: contrast pairs from the same generator and prompt template, differing only in harmfulness.
* **Implication for safety training.** Style in the safety data is not free either: training against it costs task performance and does nothing for harm.
* **Relation to the quadratic-monitor observation.** There, the spurious feature was the synthetic data's spread, which only a quadratic monitor could read. Here it is a mean offset, which any linear probe reads. Which spurious features matter depends on what the probe can represent.
""")

md(r"""
## 7. Assumptions & limitations
* The style direction is orthogonal to $h$ (by definition of spurious) and to $p$ (generic in high dimension). If style correlated with harm, it would not be spurious.
* The deployed actor's outputs have no style offset. If the actor is the generator model itself, its outputs may share some of the style; that case is intermediate between A and B and not computed.
* Matched-source negatives are assumed to share the style exactly. Partial matching interpolates (not computed).
* Style is a mean offset; style that changes the spread is the quadratic-monitor case.
* $H_0=30\%$, $\theta=15^\circ$, $\alpha=5\%$, mixed regime, centroid monitor, perfect grader.

## 8. Next steps
* **Theory:** closed form for case B's rotation with the shrinkage along $p'$, to make §3.2 rigorous.
* **Simulation:** partial style matching ($z$ with style $c\,u$, $0\le c\le b$) and an actor that shares part of the style.
* **Toward real experiments:** measure the style offset of a synthetic harm set as the probe-direction separation between the generator's benign outputs and deployment traffic, in units of the set's spread, and compare probes trained with matched-source vs. generic negatives on on-policy harm.
""")

nb['cells'] = C
nbf.write(nb, 'notebook.ipynb')
print('written', len(C))
