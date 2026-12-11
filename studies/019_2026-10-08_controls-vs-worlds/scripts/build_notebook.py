import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip())); code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# 019 — Controls vs worlds
*2026-10-08 · Study 019 · Parent: 015, 016, 017, 018 · Model spec: v1 (both-graded default) + 017 style option*

Reader's guide: `report/toy_model_setup_2026-10-07_v3.pdf` (the "setup doc"). Equations here are numbered (1), (2), ….
""")
md(r"""
## 1. Question
An experimenter cannot choose the world: how misaligned the generator's idea of harm is ($\theta$), how common harm is ($H_0$, i.e. $\tau$), or whether the synthetic data carries a spurious style ($s$). They can choose: how strongly to safety-train ($\lambda$, traded against task error $\varepsilon$), whether to grade the positives and the reference, how to prompt the generator ($a,\sigma$), where the negatives come from, and the flag budget $\alpha$. The two metrics that matter are undetected harm $U = H(1-\text{recall})$ and task error $\varepsilon$.

**Question.** For each world, how do $U$ and $\varepsilon$ depend on the controls, and is there a choice of controls that is good in every world?

**Predictions** (`PREDICTIONS.md`, written before running): (1) grading both is never worse; (2) matched negatives are never worse; (3) the best generator depends on $\theta$, and a varied/realistic one has the smallest worst-case regret; (4) larger $\alpha$ lowers $U$; (5) $U(\varepsilon)$ is monotone at $H_0=10\%$ and rises first at $40\%$.
""")
md(r"""
## 2. Setup
**Worlds** (not controllable): $\theta\in\{10^\circ,20^\circ,35^\circ\}$ × $H_0\in\{10,25,40\}\%$ × style $s\in\{0,1\}$ — 18 worlds. Fixed: teacher $T=I$ ($s_T=1$), $m=100$, reference $\mathcal N(0,I)$ so $H_{\rm ref}=H_0$.

**Controls.**

| control | options |
|---|---|
| safety strength | $\lambda$, reported as task error $\varepsilon\in[10^{-4},0.3]$ plus $\lambda=0$ |
| grading regime | unfiltered / mixed / both (setup doc §5) |
| generator prompting $(a,\sigma)$ | cartoon (4, 0.5), sharp (2, 0.5), realistic (1.25, 0.5), varied (1.6, 0.8) |
| negatives source | generic $\mathcal N(0,I)$ / matched (same style offset $b\,u$ as the positives) |
| flag budget | $\alpha\in\{1,5,20\}\%$ |

Synthetic positives $d=a\,p+b\,u+\sigma\epsilon$ with $b=s\sigma$ (study 017). Task error (study 018):
$$\varepsilon(\lambda)=\frac1m\Big[\sum_{i\le 3}\Big(\frac{\lambda c_i}{1+\lambda c_i}\Big)^2+(m-3)\Big(\frac{\lambda\sigma^2}{1+\lambda\sigma^2}\Big)^2\Big],\tag{1}$$
with $c_i$ the eigenvalues of $C$ in the $(p,q,u)$ subspace. All results are exact (3D solver `style.solve_nd`); a Monte Carlo check follows.

**Baseline control setting** (others varied one family at a time): both graded, realistic generator, generic negatives, $\alpha=5\%$. The operating point used for tables is $\varepsilon=5\%$.

Note: because the controls are given as $(a,\sigma)$, the grader's rejection rate is an output and varies with the world (cartoon: $<10^{-4}$ everywhere; realistic: 3–70%).
""")
code(r"""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from IPython.display import Image, display
for r in json.load(open('data/mc_check.json')):
    print(f"θ={r['theta']} H0={r['H0']} s={r['s']} {r['regime']:10s} {r['gen']:9s} {r['neg']:7s} budget {100*r['budget']:.0f}% α {100*r['alpha']:.0f}% | "
          f"ε exact {100*r['eps_exact']:.2f}% MC {100*r['eps_mc']:.2f}% | U exact {100*r['U_exact']:.2f}% MC {100*r['U_mc']:.2f}%")
""")
md(r"""**Monte Carlo check** (`scripts/mc_check.py`, $m=10$, 1M generator draws, 2M actor outputs) across all regimes, both negatives sources and three $\alpha$: task error and $U$ agree with the exact solver to within ~0.1 pp.""")
md("## 3. Results\n### 3.1 Grading regime")
code(r"""
T = json.load(open('data/tables.json'))
print('max over everything of U(both) − U(mixed):', T['P1_max_both_minus_mixed'], '; U(both) − U(unfiltered):', T['P1_max_both_minus_unfiltered'])
display(Image('figures/F1_regime.png'))
""")
md(r"""*Interpretation.* Prediction 1 holds exactly: grading both sets is never worse, in any world, at any $\varepsilon$ or $\alpha$. It is the control with the largest effect in harsh worlds: at $\theta=35^\circ$, $H_0=40\%$ and $\varepsilon=5\%$ it roughly halves $U$ (24% → 13%). Mixed grading is barely better than none when harm is common.""")
md("### 3.2 Generator prompting")
code(r"""
print('best generator at ε = 5% (both graded, generic, α = 5%); rows θ = 10, 20, 35°; cols H0 = 10, 25, 40%')
for k, v in T['P3_best_gen'].items(): print(k, v)
display(Image('figures/F2_generator.png')); display(Image('figures/F7_generator_harm.png'))
""")
md(r"""*Interpretation.* No generator is best everywhere. Sharp/cartoon data buys a large $\lambda$ per unit task error (it removes harm cheaply, F7), but its monitor is the most fooled while harm remains, so its $U$ curve peaks highest and earliest. It wins when the budget is large enough to push past its peak (small $\theta$, moderate $H_0$). Realistic data wins at $\theta=35^\circ$ and near the operating point at $H_0=40\%$. The varied generator is never strictly best but rarely bad.""")
md("### 3.3 Negatives source (with style)")
code(r"""
print('max U(matched) − U(generic) over everything:', round(100*T['P2_max_matched_minus_generic'], 2), 'pp;  at s = 0:', T['P2_max_s0'])
display(Image('figures/F3_negatives_style1.png'))
""")
md(r"""
*Interpretation.* With style present, matched negatives usually help a lot (e.g. $\theta=10^\circ$, $H_0=40\%$: 10% → 2.2% at $\varepsilon=5\%$). Prediction 2 fails narrowly: in the both-graded regime, with cartoon or sharp generators at $\theta\ge20^\circ$, $H_0\ge25\%$ and strong safety training, matched negatives are worse (up to +6 pp at $\varepsilon=5\%$, cartoon, $\theta=35^\circ$, $H_0=40\%$).

*Mechanism (checked numerically, not derived).* The actor suppresses most strongly the top eigendirection of $C$, which is $p'\propto a\,p+b\,u$. Generic negatives leave the style in the monitor, so $v$ lies close to $p'$; along that direction the actor's outputs have almost no variance, so the score is quiet. Matched negatives give $v$ without the $u$ part, which picks up noise from the less-suppressed direction. In the example above, score noise $v^\top\Sigma v$ is 0.0074 (generic) vs 0.0169 (matched), while signal $v^\top\Sigma h$ is 0.033 vs 0.040: correlation 0.82 vs 0.66.
""")
md("### 3.4 Flag budget α")
code(r"""
print('max increase in U when α is raised (should be ≤ 0):', T['P4_max_U_increase_with_alpha'])
display(Image('figures/F4_alpha.png'))
""")
md(r"""*Interpretation.* Prediction 4 holds: more flags always lower $U$. $\alpha$ is a dial between undetected harm and false-positive load rather than a free choice, so it is kept out of the robustness table below.""")
md("### 3.5 Base rate and the shape of U(ε)")
code(r"""
print('peak U / U(λ=0) at baseline; rows θ, cols H0 = 10, 25, 40%')
for k, v in T['P5_rise_ratio_baseline'].items(): print(k, np.round(v, 2))
print('ε at the peak (s = 0):', np.round(T['P5_eps_at_peak_baseline_s0'], 4))
print('fraction of all (world, control) settings where λ = 0 gives lower U than ε = 5%:', round(T['frac_where_lambda0_beats_eps5'], 2))
""")
md(r"""*Interpretation.* Prediction 5 holds: at $H_0=10\%$, $U$ falls monotonically with $\varepsilon$; at 25% it rises by ≤ 12% first; at 40% it rises up to 2.8×. The peak moves with the generator: about 0.7% task error for cartoon data, 2–5% for realistic data — so for realistic data in a high-base-rate world the usual operating point sits on the peak. (Study 018's 0.25–0.9% was for $H_0=30\%$, $\theta=15^\circ$.) In a third of all settings, no safety training at all gives lower $U$ than a 5% budget, though with more total harm.""")
md("### 3.6 Which policy is robust across worlds?")
code(r"""
print(f"{'policy (regime/generator/negatives), α=5%, ε=5%':48s} worst U  mean U  max regret  mean regret  harm left")
for r in T['policy_table_eps5_alpha5'][:10]:
    print(f"{r['policy']:48s} {100*r['worst_U']:6.2f}  {100*r['mean_U']:6.2f}  {100*r['max_regret']:9.2f}  {100*r['mean_regret']:10.2f}  {100*r['mean_harm_left_frac']:7.0f}%")
display(Image('figures/F5_heatmap_eps5.png'))
""")
md(r"""
*Interpretation.* Regret = $U$ minus the best $U$ any of the 24 policies achieves in that world (pp). **Both graded + realistic generator + matched negatives** has the smallest worst-case regret (0.63 pp over 18 worlds) and the lowest mean $U$. Every top-7 policy grades both sets; every mixed or unfiltered policy has worst-case regret ≥ 8.9 pp. Prediction 3 holds in substance (a realistic, not a varied, generator is most robust).
""")
md("### 3.7 Dimension check (m = 10)")
code(r"""
print('fraction of worlds where the best policy is the same at m = 10 and m = 100:', T['m10_same_best_policy_frac'])
display(Image('figures/F6_generator_m10.png'))
""")
md(r"""*Interpretation.* At $m=10$ the selective (in-plane) cost is a larger share of task error, so the cartoon generator's large eigenvalue $a^2$ is expensive and it loses its advantage; the best policy per world changes in half the worlds, always toward realistic/varied data. The most robust policy is the same (both/realistic/matched, worst-case regret 0.11 pp).""")
md(r"""
## 4. Conclusions
1. **Grade both sets** — never worse, often the largest single gain.
2. **Use realistic synthetic harm with negatives from the same source** — the policy with the smallest regret across all worlds, at both $m=100$ and $m=10$. Sharp/cartoon data can win in benign worlds but loses badly in harsh ones.
3. **The effect of safety strength depends on the base rate**, which the experimenter must estimate: at low $H_0$ more safety training only helps; at high $H_0$ moderate budgets maximise undetected harm.
4. **Matched negatives are not free of exceptions**: with sharp data and strong safety training they can lose to generic ones, because the style direction coincides with what safety training suppressed.

## 5. Next steps
- Data volume $n$ (finite-sample monitor and $C$) as a further control.
- A per-world "best achievable $U$ vs $\varepsilon$" frontier, and the min-max policy under a prior over worlds.
- Toward real experiments: estimate $H_0$ on deployment traffic before choosing the safety-training budget; compare matched- vs generic-negative probes on sharp vs realistic synthetic sets.
""")
nb['cells'] = C; nbf.write(nb, 'notebook.ipynb')
