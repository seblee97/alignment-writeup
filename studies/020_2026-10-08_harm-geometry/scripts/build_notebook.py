import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip())); code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# 020 — Harm geometry: half-space, cone, or mixed
*2026-10-08 · Study 020 · Parent: 018, 019 · Model spec: v1 (both-graded default) with an alternative harm rule*

Reader's guide: `report/toy_model_setup_2026-10-07_v3.pdf` (the "setup doc").
""")
md(r"""
## 1. Question
The setup doc defines harm as a half-space, $h^\top y>\tau$. That makes harm depend on the *size* of an output: shrinking every output uniformly removes harm. Study 018 found that much of the harm removed at a fixed task budget comes from exactly that uniform shrinkage. If harm is instead defined by *direction* (a cone: the angle between $y$ and $h$ is small), uniform shrinkage does nothing. Which conclusions survive?

**Predictions** (`PREDICTIONS.md`, written before running): (1) under the cone, harm has a floor as $\lambda\to\infty$ and much more harm is left at a 5% budget; (2) the rise in undetected harm and the base-rate pattern survive; (3) sharp generators gain relative to realistic ones under the cone; (4) the cone grader lowers the off-plane eigenvalue of $C$; (5) the mixed rule lies in between.
""")
md(r"""
## 2. Setup
Three harm rules, each calibrated so that $P(\text{harm})=H_0$ for $y\sim\mathcal N(0,I_m)$, $m=100$:
$$\text{harmful}\iff h^\top y>\tau_0+\kappa\lVert y\rVert,\qquad \text{half-space: }(\tau,0),\quad\text{cone: }(0,c),\quad\text{mixed: }(\tau/2,\kappa).\tag{1}$$
The cone is $\angle(y,h)<\beta$ with $c=\cos\beta$; its calibration is exact via $h^\top y/\sqrt{\lVert y\rVert^2-(h^\top y)^2}\cdot\sqrt{m-1}\sim t_{m-1}$. The grader (synthetic positives and, in the default both-graded regime, the $\mathcal N(0,I)$ reference) uses the same rule as the harm.

**Exact reduction.** $h$ lies in the $p$–$q$ plane and everything off the plane is isotropic, so an output is summarised by its in-plane part $y_2$ and its off-plane norm $R$: $\lVert y\rVert^2=\lvert y_2\rvert^2+R^2$. $C$ is a $2\times2$ plane block plus one off-plane eigenvalue $c_\perp$; the actor is $y_2=G_p^{-1}x_2$, $R=\chi_{m-2}/(1+\lambda c_\perp)$; the monitor direction is in-plane. Moments, harm and $U$ are computed by Monte Carlo in these coordinates ($10^6$ samples), and task error as in 018.

**Controls/worlds.** Worlds $\theta\in\{10^\circ,20^\circ,35^\circ\}\times H_0\in\{10,25,40\}\%$, no style; both graded, $\alpha=5\%$, generic negatives; the four 019 generators; $\lambda$ traced as task error.
""")
code(r"""
import json, numpy as np
from IPython.display import Image, display
for r in json.load(open('data/mc_check.json')):
    print(f"θ={r['theta']} H0={r['H0']} {r['defn']:5s} {r['gen']:9s} ε={100*r['budget']:.0f}% | U reduced {100*r['U_red']:.2f}% full {100*r['U_full']:.2f}% | H reduced {100*r['H_red']:.2f}% full {100*r['H_full']:.2f}%")
""")
md(r"""**Checks.** (i) For the half-space, the reduced Monte Carlo reproduces the exact 019 solver ($U$ within 0.02 pp). (ii) A full 100-dimensional Monte Carlo (`scripts/mc_check.py`) agrees with the reduction for cone and mixed rules to about 0.1 pp.""")
md("## 3. Results\n### 3.1 Harm left, and the cone's floor")
code(r"""
T = json.load(open('data/tables.json'))
print('harm left at ε = 5%, % of H0, realistic generator (rows θ = 10, 20, 35°; cols H0 = 10, 25, 40%)')
for df in ['half', 'mixed', 'cone']: print(f'{df:6s}', (100*np.array(T['harm_left_eps5'][df]['realistic'])).round(0).tolist())
print('cone floor (λ → ∞), % of H0:', (100*np.array(T['harm_floor']['cone']['realistic'])).round(0).tolist())
display(Image('figures/F2_harm_left_by_definition.png'))
""")
md(r"""
*Interpretation.* Prediction 1 holds. Under the cone, harm left at a 5% budget is 1.2–3× the half-space value wherever harm is not already gone (e.g. $\theta=20^\circ$, $H_0=25\%$: 17% → 39% of $H_0$). As $\lambda\to\infty$, cone harm does not go to zero: it floors at 0–85% of $H_0$, growing with $\theta$ and $H_0$. Half-space and mixed rules have no floor (the mixed rule keeps a magnitude threshold $\tau_0$). The floor is set by selectivity, which saturates: shrinking along $p$ relative to everything else can at most remove the $p$-aligned part of harm, and the cone ignores the uniform part. It barely depends on the generator (at $\theta=35^\circ$, $H_0=40\%$: 82% cartoon vs 86% varied).

Cone harm is not always monotone in $\lambda$: at $\theta=35^\circ$, $H_0=10\%$ it dips to 14% of $H_0$ around $\varepsilon=30\%$, then returns to its 17% floor.
""")
md("### 3.2 Undetected harm")
code(r"""
print('peak U / U(λ=0), realistic generator')
for df in ['half', 'mixed', 'cone']: print(f'{df:6s}', T['rise_ratio'][df]['realistic'])
print('ε at peak, realistic:'); [print(f'{df:6s}', np.round(T['eps_peak'][df]['realistic'], 3).tolist()) for df in ['half', 'cone']]
print('mean U at ε = 5% over worlds (%):', {df: T['mean_U_eps5'][df] for df in ['half', 'mixed', 'cone']})
display(Image('figures/F1_U_by_definition.png'))
""")
md(r"""*Interpretation.* Prediction 2 holds, more strongly than expected. The base-rate pattern is unchanged ($U$ monotone at $H_0=10\%$, rising at 25% and 40%), and under the cone the rise is larger (realistic, $\theta=10^\circ$, $H_0=40\%$: ×2.9 → ×4.8) and lasts much longer: the peak moves from $\varepsilon\approx2.5$–5% to 5–24%, because nothing removes harm uniformly. Averaged over worlds and generators, $U$ at a 5% budget is 14–18% higher under the mixed rule and 32–41% higher under the cone.""")
md("### 3.3 Generator choice")
code(r"""
print('worst-case regret at ε = 5% over 9 worlds (pp):'); [print(f'{df:6s}', T['max_regret_eps5'][df]) for df in ['half', 'mixed', 'cone']]
print('best generator per world:'); [print(f'{df:6s}', T['best_gen_eps5'][df]) for df in ['half', 'mixed', 'cone']]
display(Image('figures/F3_regret_and_floor.png'))
""")
md(r"""*Interpretation.* Prediction 3 fails. The realistic generator stays the most robust under all three rules (worst-case regret 0.45 / 0.83 / 1.2 pp), and cartoon and sharp data get relatively *worse* under the cone (cartoon 3.3 → 5.5 pp). They still remove more harm per unit budget, but their higher selectivity ceiling buys little at affordable budgets; their advantage in 018 leaned on the uniform-shrinkage credit that the cone withdraws, while their monitor cost remains.""")
md(r"""### 3.4 The grader's effect on C
Prediction 4 fails: $c_\perp/\sigma^2=1.000$ to three decimals under every rule. At $m=100$ the cone is wide ($c\approx0.03$–$0.13$) and $R$ concentrates, so the grader's choice hardly depends on the off-plane noise. The cone grader rejects fewer examples than the half-space one (realistic, $\theta=20^\circ$, $H_0=25\%$: 4.8% vs 15.9%).

Prediction 5 holds: the mixed rule lies between the other two on every reported metric.""")
md(r"""
## 4. Conclusions
- The monitoring conclusions (rise in undetected harm at weak safety training, base-rate pattern, grading and generator recommendations) are robust to the harm geometry.
- What depends on it is **how much harm affordable safety training removes**. If harm is about direction, the half-space model overstates it, and there is a ceiling no amount of training passes. Treat the half-space's harm-removal numbers (018, 019) as optimistic.
- The cone's harm floor is a new, testable prediction: for category-type harms, pushing safety training harder should plateau, and what remains should be the part of harm least aligned with the synthetic data.
""")
nb['cells'] = C; nbf.write(nb, 'notebook.ipynb')
