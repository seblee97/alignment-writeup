import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip())); code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# 018 — Comparing at matched task error
*2026-10-08 · Study 018 · Parent: 014, 015, 016, 017 · Model spec: v1 (both-graded default), plus the 017 style option*

Reader's guide: `report/toy_model_setup_2026-10-07_v3.pdf` (the "setup doc"; equations written (S7.4) refer to it). Equations here are numbered (1), (2), ….
""")
md(r"""
## 1. Question and motivation
**Question.** Every comparison so far was made at fixed safety strength $\lambda$ or at matched harm. Neither holds the actor's *task performance* fixed, and safety training is free to make the actor useless: as $\lambda\to\infty$, $W\to0$, harm and undetected harm vanish, and the task error tends to 100%. Do the earlier conclusions survive when everything is compared at the same cost to the actor's task?

**Phenomenon link.** In practice safety training is tuned to an acceptable loss of helpfulness. A monitoring conclusion that only holds at an unaffordable safety strength is irrelevant.

**Predictions** (`PREDICTIONS.md`, written before running):
1. Realistic budgets keep safety training weak; the rise in undetected harm, which lives at weak $\lambda$, survives.
2. At a fixed budget, low-spread generators are allowed a larger $\lambda$ and reach higher selectivity.
3. The grading-regime ordering of 015 is unchanged (the actor is the same across mixed and both-graded).
4. Style (017) removes less harm at a fixed budget.
""")
md(r"""
## 2. Setup in brief
As in the setup doc: inputs $x\sim\mathcal N(0,I_m)$, teacher $T=I$ ($s=1$), actor $W=(I+\lambda C)^{-1}$ (S7.4) with $C$ the second moment of the graded synthetic examples; harm $h^\top y>\tau$ with $H_0=30\%$, $\theta=15^\circ$; monitor at $\alpha=5\%$; default regime both graded ($H_{\rm ref}=H_0$); generators parametrised by rejection rate and sharpness $k=a/\sigma$ (study 016).

**New: the task-error axis.** The relative task error (setup doc §7.3) is
$$
\varepsilon(\lambda)=\frac{\lVert W-T\rVert_F^2}{\lVert T\rVert_F^2}=\frac1m\sum_{i=1}^m\Big(1-\frac1{1+\lambda c_i}\Big)^2 ,\tag{1}
$$
where $c_i$ are the eigenvalues of $C$: $W-I=(I+\lambda C)^{-1}-I$ has eigenvalues $1/(1+\lambda c_i)-1=-\lambda c_i/(1+\lambda c_i)$ in the same eigenbasis, and the squared Frobenius norm is the sum of squared eigenvalues of a symmetric matrix. $C$ is known exactly on the $p$–$q$ plane (two eigenvalues; three with a style direction) and equals $\sigma^2$ on the other $m-2$ directions, which the grader's cut does not touch (S6.8). So
$$
\varepsilon(\lambda)=\frac1m\Big[\sum_{\text{plane}}\Big(\frac{\lambda c_i}{1+\lambda c_i}\Big)^2+(m-2)\Big(\frac{\lambda\sigma^2}{1+\lambda\sigma^2}\Big)^2\Big].\tag{2}
$$
For large $m$ the second term dominates: the budget mostly fixes $\lambda\sigma^2$, the uniform shrinkage, not the selective shrinkage along $p$. **Default $m=100$**, with $m=10$ as a check. Each comparison inverts (2) for $\lambda$ at a target $\varepsilon$ by bisection ($\varepsilon$ increases with $\lambda$).
""")
code(r"""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from IPython.display import Image, display
for r in json.load(open('data/mc_check.json')):
    print(f"{r['gen']:9s} {r['regime']:5s} budget {100*r['budget']:.0f}%: lambda {r['lam']:.3f} | task error exact {100*r['eps_exact']:.2f}% MC {100*r['eps_mc']:.2f}% | U exact {100*r['U_exact']:.2f}% MC {100*r['U_mc']:.2f}%")
""")
md(r"""**Monte Carlo check** (`scripts/mc_check.py`, $m=10$, sample $C$ from 800k generator draws, 2M actor outputs): task error and $U$ agree with (2) and the exact solver to within about 1%.""")
md("## 3. Results\n### 3.1 Everything against task error")
code(r"""
D = np.load('data/sweeps.npz'); EG = D['A_eps']
def at(arr, e): return arr[np.argmin(abs(np.log(EG) - np.log(e)))]
for g in ['cartoon', 'sharp', 'realistic', 'varied']:
    print(g)
    for e in [0.01, 0.05, 0.1]:
        print(f"  task error {100*e:4.0f}%: lambda {at(D[f'A_{g}_both_m100_lam'], e):.2f} | harm left {100*at(D[f'A_{g}_both_m100_H'], e)/0.3:3.0f}% of H0 | "
              f"recall mixed {100*at(D[f'A_{g}_mixed_m100_recall'], e):3.0f}%, both {100*at(D[f'A_{g}_both_m100_recall'], e):3.0f}% | "
              f"U mixed {100*at(D[f'A_{g}_mixed_m100_U'], e):.2f}%, both {100*at(D[f'A_{g}_both_m100_U'], e):.2f}%")
display(Image('figures/F1_against_task_error.png'))
""")
md(r"""
*Interpretation.* The rise in undetected harm peaks at a task error of 0.25–0.9% (m = 100): it happens almost for free. At a 5% budget, sharp synthetic data removes far more harm than varied data (harm left: 2% of $H_0$ for the cartoon generator, 25–37% for realistic and varied ones), because a small spread $\sigma$ makes the uniform shrinkage cheap and lets the budget buy a large $\lambda$.
""")
code(r"""
for g in ['cartoon', 'sharp', 'realistic', 'varied']:
    for reg in ['mixed', 'both']:
        print(f"{g:9s} {reg:5s} base-rate threshold for budgets 1%, 5%, 10%, none: {[float(D[f'B_{g}_{reg}_thr_{i}']) for i in range(4)]}; worst-case U/U(0) at H0 = 30%: {[round(float(D[f'B_{g}_{reg}_R_{i}'][np.argmin(abs(D['HG'] - 0.3))]), 2) for i in range(4)]}")
""")
md(r"""*Interpretation.* Prediction 1 holds: the base-rate threshold (18–22%) and the worst-case rise are identical under budgets of 1%, 5%, 10% and none, because the rise is complete before 1% of task error.""")
md("### 3.2 Which generator is best at a fixed budget depends on the misalignment")
code(r"""
for g in ['cartoon', 'sharp', 'realistic', 'varied']:
    for reg in ['mixed', 'both']:
        print(f"{g:9s} {reg:5s} theta 15/30/45: U = {np.round(100*D[f'A2_{g}_{reg}_U'], 2)}%, harm left = {np.round(100*D[f'A2_{g}_{reg}_Hrel'])}% of H0")
display(Image('figures/F2_misalignment_at_budget.png')); display(Image('figures/F3_generator_plane_at_budget.png'))
""")
md(r"""
*Interpretation.* At $\theta=15^\circ$ and a 5% budget, the cartoon generator gives the **lowest** undetected harm (0.58% mixed, 0.33% default) despite the worst recall (17% mixed): it removes almost all harm, and most harm at small $\theta$ is explicit. At $\theta=30^\circ$ and $45^\circ$ the advantage is gone: in the mixed regime every generator gives U ≈ 8.8–9.1% at 30° and 15–16% at 45°, and in the default regime the intermediate generators do best (the cartoon generator is infeasible at 45°). Study 016's "sharp data is worse" was a statement at fixed $\lambda$ or matched harm; at fixed cost it depends on how explicit harm is. The generator-plane maps (θ = 15°) show the same: higher sharpness leaves less harm and less undetected harm at fixed cost, with lower recall in the mixed regime.
""")
md("### 3.3 Style at a fixed budget")
code(r"""
SS = D['SS']
for g in ['cartoon', 'realistic']:
    for s in [0, 1, 2, 4]:
        i = np.argmin(abs(SS - s))
        print(f"{g:9s} s={s}: harm left {100*D[f'E_{g}_A_5_Hrel'][i]:3.0f}% | style-free negatives: recall {100*D[f'E_{g}_A_5_recall'][i]:3.0f}%, U {100*D[f'E_{g}_A_5_U'][i]:5.2f}% | matched negatives: recall {100*D[f'E_{g}_B_5_recall'][i]:3.0f}%, U {100*D[f'E_{g}_B_5_U'][i]:5.2f}%")
display(Image('figures/F4_style_at_budget.png'))
""")
md(r"""
*Interpretation.* Prediction 4 holds and corrects study 017. With matched-source negatives the monitor is protected (recall rises with $s$, as in 017), but at a fixed budget stylised safety data removes less harm (realistic generator: 25% → 37% → 56% of $H_0$ left at $s=0,1,2$), so undetected harm still *rises* slightly (2.3% → 2.9% → 3.1%). 017's finding that matched negatives beat the no-style case was a matched-harm artefact: it bought the monitor's improvement with 1.7–3.4× the safety strength. At a fixed cost, style is a net loss even with matched negatives; with style-free negatives it is a large one (2.3% → 7.1% at $s=1$).
""")
md("### 3.4 Dependence on the output dimension")
code("display(Image('figures/F5_dimension.png'))")
md(r"""*Interpretation.* The task-error axis is not dimension-free: with $m=10$ the selective shrinkage carries more of the cost and the curves shift right by about a factor of 3–10. The qualitative conclusions above hold at both $m$; the numbers quoted are for $m=100$.""")
md(r"""
## 4. Discussion
* **Prediction check.** (1) yes; (2) yes, with a consequence I did not predict: at small $\theta$, sharp data's cheap selectivity *lowers* undetected harm at a fixed budget; (3) yes; (4) yes, and it reverses 017's case-B conclusion.
* **What changes in the project's picture.** The rise in undetected harm (002/014) is now shown to be cheap: it needs well under 1% task error. The "sharp synthetic data blinds the monitor" message (001/016) stands for recall, but whether sharp data is *worse overall* at a fixed cost depends on how much of harm is explicit. Style is costly at fixed budget even with matched negatives.
* **The cost model is load-bearing.** Most of the cost is the uniform shrinkage $1+\lambda\sigma^2$ of the $m-2$ directions outside the plane, which exists only because the generator's noise is isotropic in all $m$ directions. A generator whose examples vary only in a few directions would make safety training cheaper and change the comparison between generators.
""")
md(r"""
## 5. Assumptions & limitations
* Task error = relative squared error to the teacher, $T=I$, $m=100$ (10 as a check). Real task cost (helpfulness) is not a Frobenius norm.
* Generator noise isotropic in all $m$ directions — sets where the cost comes from.
* $H_0=30\%$, $\alpha=5\%$, $\theta=15^\circ$ unless stated; centroid monitor; perfect graders.

## 6. Next steps
* Report task error in every future study (add to the skill's metric list).
* A generator with anisotropic noise (variance only in a $d$-dimensional subspace) to separate selective from uniform cost.
* Toward real experiments: plot undetected harm against a helpfulness metric across safety-training checkpoints; prediction: undetected harm on high-harm traffic peaks at very small helpfulness loss.
""")
nb['cells'] = C; nbf.write(nb, 'notebook.ipynb'); print(len(C))
