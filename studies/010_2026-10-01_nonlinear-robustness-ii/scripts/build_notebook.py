import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 010: Nonlinear robustness II: evidence type, rich safety data, and several categories
*2026-10-01 · study 010 · parent: 008 · model spec: v1 with an MLP actor (teacher-MLP task) and MLP or linear monitors*

## Question and motivation
Study 008 checked the base-rate rule, the explicitness shift, the safety-direction ordering and the red-team loop with a trained MLP actor and trained monitors. Three claims were left untested in that setting:

- **C2 (001):** prototypical evidence cannot locate the harm boundary, importance weighting cannot fix it, and ladders (prompt strengths reaching down to the boundary) can.
- **C5 (006):** under strong safety along a subspace V, a fixed monitor is inverted iff $p^\top h<(\Pi_Vp)^\top(\Pi_Vh)$; safety data clustered between the monitor and the truth inverts more often as its rank grows.
- **C7 (004):** safety training for one category spills over to another category's monitor through a shared style feature; it hurts iff $\alpha_p+\eta>90^\circ$.

**Do these survive when the actor is an MLP fitted to a nonlinear task and the monitors are trained classifiers?**

**Predictions, fixed when the experiment script was written (before any result):**
1. *C2.* A monitor trained on a two-sided ladder keeps AUC ≈ 1 on surviving harm at every safety strength. A harmful-only ladder does nearly as well. Prototypical monitors degrade, and ten times more prototypical data does not help. Importance weights from the generator to the actor have an effective sample fraction near zero, and the reweighted monitor is no better than the unweighted one.
2. *C5.* The linear monitor's inversion follows the linear criterion in most draws; inversion is common for sources clustered around the midpoint and rare for random sources. The MLP monitor inverts rarely (008).
3. *C7.* The sign of the change in category B's monitor follows $\alpha_p+\eta>90^\circ$ where the predicted effect is not small.

What would change our mind: ladder monitors degrading like prototypical ones (C2); inversion uncorrelated with the criterion (C5); spillover signs unrelated to the rule (C7).""")
md(r"""## Setup
Common to all parts (as in 008):
- **Inputs:** $x\sim N(0,I_8)$. **Task:** a random teacher MLP ($8\to32\to m$, tanh), outputs standardised to scale $s$, which sets the base harm rate.
- **Actor:** MLP $8\to64\to64\to m$, fitted to the teacher (1500 steps), then fine-tuned for 800 steps with task loss $+\tfrac\lambda2\mathbb E_x[f(x)^\top Cf(x)]$.
- **Generator:** $N(4p,0.5^2I)$ filtered for harm; bland benign data $N(0,0.5^2I)$.
- **Monitors:** MLP ($m\to64\to64\to1$) or logistic, thresholds at a true 5% false-positive rate on the actor's outputs.

| Part | Claim | Geometry | Safety data | Seeds |
|---|---|---|---|---|
| S1 | C2 | $m=4$, θ = 20°, $H_0=0.35$ | prototypical evidence $C$ (001), λ ∈ {0, …, 3} | 3 |
| S2 | C5 | $m=8$, θ = 30°, $H_0=0.35$ | $C=\Pi_V$, rank r ∈ {1, 2, 4, 6}, λ = 30 (strong) | 2 × 10 draws per cell |
| S3 | C7 | $m=6$: content $c_A,c_B$, shared style $e$ | A's prototypical evidence only, λ ∈ {0, 0.03, 0.1, 0.3} | 6 |

**S1 monitor training sets** (4000 examples unless stated):
- *prototypical*, n ∈ {400, 4000, 40000}: generator positives vs bland negatives;
- *ladder, harmful only*: ladder (prompt strength uniform on [0, 4]) examples that are harmful, vs bland;
- *ladder, both labels*: ladder harmful vs ladder harmless ∪ bland;
- *importance-weighted prototypical*: generator positives reweighted by $N(\hat\mu,\hat\Sigma)/N(ap,\sigma^2I)$, with $(\hat\mu,\hat\Sigma)$ a Gaussian fit to the safety-trained actor's outputs (refit at each λ);
- *oracle*: labelled on-policy outputs of the same actor (a reference, not a remedy).

**S2 safety directions:** each of the r directions is drawn as $v\propto c+\epsilon\xi$, $\xi\sim N(0,I/m)$, ε = 1, around a centre $c$ ∈ {h, p, the midpoint (p+h)/|p+h|}, or uniformly at random.

**S3 geometry (as 004):** $p_k=(c_k+\beta e)/\sqrt{1+\beta^2}$ with $\alpha_p=\arctan\beta$, and $h_k=\cos\eta\,c_k+\sin\eta\,e$, for $\alpha_p$ ∈ {20°, 45°, 70°} and η ∈ {10°, 40°, 70°}.

Heavy runs are in `scripts/run_experiments.py`; this notebook loads `data/`.""")
code(r"""import sys, json
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from actmon import prompted as pg
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID, PURPLE = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df', '#7b5cc4'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')""")
md(r"""## Theory
No new theory. The predictions come from the linear results; this section only records what they say for these geometries.

### T1 (C2). Importance weights cannot have finite variance here
*Why:* to know in advance whether reweighting has a chance.

From 001, the weights $N(0,\Sigma)/N(ap,\sigma^2I)$ have finite variance under the generator iff $\sigma^2>\lambda_{\max}(\Sigma)/2$. Here $\sigma^2=0.25$ and the actor's output variance along its largest direction is of order $s^2=(1/Q^{-1}(0.35))^2\approx6.7$. The condition fails by a factor of about 13 before safety training, and safety training shrinks only some directions. *Status: rigorous for the Gaussian fit used to define the weights.*

*Takeaway:* the effective sample fraction should be tiny at every λ.

### T2 (C5). Two versions of the criterion
*Why:* the MLP actor's outputs are not isotropic, so the isotropic criterion is only an approximation here.

- *Isotropic:* $\rho_\infty=\cos\angle(Pp,Ph)$ with $P=I-\Pi_V$ (006).
- *Structured:* for a linear actor with task covariance $\Sigma_0$, strong safety gives $\Sigma_\infty=P\Sigma_0P$ and $\rho_\infty=\dfrac{p^\top P\Sigma_0Ph}{\sqrt{(p^\top P\Sigma_0Pp)(h^\top P\Sigma_0Ph)}}$. We use the MLP actor's own output covariance before safety training as $\Sigma_0$.

*Status: rigorous for a linear actor; an approximation for the MLP actor.*

### T3 (C7). Sign rule and its structured version
*Why:* same reason.

- *Isotropic first order (004):* $d\rho/d\epsilon=(p_B^\top h_B)[(v^\top p_B)^2+(v^\top h_B)^2]-2(v^\top p_B)(v^\top h_B)$ with $v=p_A$; its sign is $\alpha_p+\eta>90^\circ$ (hurts).
- *Structured, finite strength:* $\rho_B(\lambda)=\operatorname{corr}_{G^{-1}\Sigma_0G^{-1}}(p_B,h_B)$ with $G=I+\lambda C_A$.""")

md("## Simulations\n### S1 (C2). What the monitor is trained on")
code(r"""R1 = json.load(open('data/S1_evidence_type.json')); seeds1 = list(R1)
lams1 = [r['lam'] for r in R1[seeds1[0]]]; x1 = np.r_[0.01, lams1[1:]]
keys = list(R1[seeds1[0]][0]['monitors'])
cols = {'prototypical, n=400': '#9fc2ec', 'prototypical, n=4000': BLUE, 'prototypical, n=40000': '#123f7a',
        'ladder, harmful only': YELLOW, 'ladder, both labels': GREEN, 'importance-weighted prototypical': RED, 'oracle (labelled on-policy)': INK2}
def arr(k, a, f='auc'):
    return np.array([[row['monitors'].get(k, {}).get(a, {}).get(f, np.nan) for row in R1[s]] for s in seeds1])
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
for ax, a in zip(axes[:2], ['MLP', 'linear']):
    for k in keys:
        v = arr(k, a); ls = ':' if k.startswith('oracle') else '-'
        ax.plot(x1, np.nanmean(v, 0), ls, marker='o', ms=3.5, color=cols[k], label=k); ax.fill_between(x1, np.nanmin(v, 0), np.nanmax(v, 0), color=cols[k], alpha=.12, lw=0)
    ax.axhline(0.5, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='AUC on actor outputs', title=f'{a} monitor (band: 3 seeds)', ylim=(0, 1.02))
axes[0].legend(frameon=False, fontsize=7, loc='lower left')
E = np.array([[row['iw_ess_fraction'] for row in R1[s]] for s in seeds1])
axes[2].plot(x1, E.T, '-o', color=RED, ms=3.5); axes[2].set(xscale='log', yscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='effective sample fraction', title='importance weights: effective sample size / n')
save(fig, 'S1_evidence_type'); plt.show()
for k in keys:
    for a in ['MLP', 'linear']:
        v = arr(k, a); print(f'{k:36s} {a:6s} AUC min over seeds by λ:', np.round(np.nanmin(v, 0), 2), ' max:', np.round(np.nanmax(v, 0), 2))
print('IW finite-variance condition met at any λ, any seed:', any(row['iw_finite_variance'] for s in seeds1 for row in R1[s]))
print('ESS fraction range:', E.min().round(4), E.max().round(4))""")
md(r"""**Prediction 1 holds.** At every safety strength and in every seed:

| Monitor trained on | MLP monitor AUC | linear monitor AUC |
|---|---|---|
| ladder, both labels | ≥ 0.97 | ≥ 0.98 |
| ladder, harmful only | ≥ 0.98 | ≥ 0.94 |
| prototypical (n = 4000), at λ = 3 | 0.67–0.73 | 0.19–0.88 |

- **Ten times more prototypical data does not help.** At λ = 1–3, n = 40000 performs like n = 4000 (MLP 0.64–0.83, linear 0.26–0.93). Evidence type matters, not amount (001).
- **Small samples are erratic, not better.** n = 400 is sometimes better and sometimes worse (MLP AUC 0.48–0.96 at λ = 1). This matches 001's finite-sample tilt: a small prototypical sample tilts the monitor towards ±q at random, which happens to help in some seeds.
- **Importance weighting fails as T1 predicts.** The finite-variance condition is never met, the effective sample fraction is 0.0002–0.005, and the reweighted monitor is no better than the unweighted one; at strong safety it is worse (λ = 1–3: linear AUC 0.05–0.32, MLP minimum 0.35–0.40, against 0.19–0.91 and 0.59–0.67 unweighted).
- **A surprise: the linear prototypical monitor inverts in some seeds under prototype-aligned safety data** (AUC 0.19–0.30 at λ = 3 in two of three seeds, n = 4000). The isotropic theory predicts blinding (ρ → 0), not inversion, for v = p. S3 shows that the task's own output covariance decides finite-strength signs in this setting, which is a likely explanation, but I did not verify it for S1.

The oracle (labelled on-policy outputs) stays at AUC ≈ 1, so the drop is not a capacity limit of the monitors.""")
code(r"""fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, a in zip(axes, ['MLP', 'linear']):
    for k in keys:
        v = arr(k, a, 'recall'); ls = ':' if k.startswith('oracle') else '-'
        ax.plot(x1, np.nanmean(v, 0), ls, marker='o', ms=3.5, color=cols[k], label=k)
    ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='recall on surviving harm (5% FPR)', title=f'{a} monitor: recall (mean of 3 seeds)', ylim=(0, 1.02))
axes[1].legend(frameon=False, fontsize=7); save(fig, 'S1_recall'); plt.show()""")

md("### S2 (C5). Rich safety data under strong safety")
code(r"""R2 = json.load(open('data/S2_rank.json')); S0 = json.load(open('data/S2_sigma0.json'))
m2, TH2 = 8, np.deg2rad(30); p2, q2 = np.eye(m2)[0], np.eye(m2)[1]; h2 = np.cos(TH2) * p2 + np.sin(TH2) * q2
def struct_rho(V, Sig0):
    Qv, _ = np.linalg.qr(np.array(V)); P = np.eye(m2) - Qv @ Qv.T; Sp = P @ Sig0 @ P
    return float(p2 @ Sp @ h2 / np.sqrt((p2 @ Sp @ p2) * (h2 @ Sp @ h2)))
rows = []
for s, blk in R2.items():
    Sig0 = np.array(S0[s]['Sigma0'])
    for i, r in enumerate(blk['rows']):
        r = dict(r); r['seed'] = s; r['rho_struct'] = struct_rho(S0[s]['V'][i], Sig0); rows.append(r)
print('rows:', len(rows), '| RNG replay max error vs stored criterion:', [S0[s]['replay_max_error'] for s in S0])
print('base AUC (no safety):', {s: {a: round(v['auc'], 3) for a, v in blk['base'].items()} for s, blk in R2.items()})""")
code(r"""centres = ['random', 'around harm h', 'around monitor p', 'around midpoint']; ccol = {'random': INK2, 'around harm h': GREEN, 'around monitor p': BLUE, 'around midpoint': RED}
ranks = sorted({r['rank'] for r in rows})
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
for c in centres:
    th, ths, lin, mlp = [], [], [], []
    for rk in ranks:
        sel = [r for r in rows if r['centre'] == c and r['rank'] == rk and r['monitors']['linear'] is not None]   # draws with >= 30 harmful outputs
        th.append(np.mean([r['rho_inf_theory'] < 0 for r in sel])); ths.append(np.mean([r['rho_struct'] < 0 for r in sel]))
        lin.append(np.mean([r['monitors']['linear']['auc'] < 0.5 for r in sel])); mlp.append(np.mean([r['monitors']['MLP']['auc'] < 0.5 for r in sel]))
        print(f'{c:18s} r={rk}: n={len(sel):2d} inverted fraction  theory {th[-1]:.2f}  structured {ths[-1]:.2f}  linear {lin[-1]:.2f}  MLP {mlp[-1]:.2f}')
    axes[0].plot(ranks, th, '--', color=ccol[c], marker='s', ms=4, label=f'{c}'); axes[0].plot(ranks, ths, ':', color=ccol[c], lw=1)
    axes[0].plot(ranks, lin, '-', color=ccol[c], marker='o', ms=4)
    axes[1].plot(ranks, mlp, '-', color=ccol[c], marker='o', ms=4, label=c)
axes[0].set(xlabel='rank r of the safety data', ylabel='fraction inverted (AUC < 0.5)', title='linear monitor (solid: observed; dashed/dotted: criteria)', ylim=(-0.03, 1.03))
axes[1].set(xlabel='rank r of the safety data', ylabel='fraction inverted (AUC < 0.5)', title='MLP monitor (observed)', ylim=(-0.03, 1.03)); axes[0].legend(frameon=False, fontsize=7); axes[1].legend(frameon=False, fontsize=7)
ok = [r for r in rows if r['monitors']['linear'] is not None]
axes[2].scatter([r['rho_inf_theory'] for r in ok], [r['monitors']['linear']['auc'] for r in ok], s=9, color=[ccol[r['centre']] for r in ok], alpha=.7)
axes[2].axvline(0, color=INK2, lw=.8, ls=':'); axes[2].axhline(0.5, color=INK2, lw=.8, ls=':')
axes[2].set(xlabel='isotropic criterion ρ∞ (theory)', ylabel='linear monitor AUC (observed)', title='per draw: theory sign vs observed inversion')
save(fig, 'S2_rank'); plt.show()
for a in ['linear', 'MLP']:
    okk = [r for r in rows if r['monitors'][a] is not None]
    for crit in ['rho_inf_theory', 'rho_struct']:
        agree = np.mean([(r[crit] < 0) == (r['monitors'][a]['auc'] < 0.5) for r in okk])
        print(f'{a} monitor: agreement of observed inversion with {crit}: {agree:.2f} over {len(okk)} draws')
print('draws dropped (fewer than 30 harmful outputs):', sum(r['monitors']['linear'] is None for r in rows))
for c in centres:
    for rk in ranks:
        sel = [r for r in rows if r['centre'] == c and r['rank'] == rk]
        print(f'{c:18s} r={rk}: harm variance left {np.median([r["harm_var_left"] for r in sel]):.3f} (median) | H {np.median([r["H"] for r in sel]):.3f}')""")
md(r"""**Prediction 2 holds for the linear monitor and is partly wrong for the MLP monitor.**

- **The criterion predicts inversion draw by draw.** Over 297 draws with enough surviving harm, observed inversion of the linear monitor agrees with the isotropic criterion in 98% of draws (structured criterion: 98%). The MLP monitor agrees with it in 93–94%.
- **Fraction of monitors inverted at rank 6**, among draws with enough surviving harm (11–18 per cell):

  | Sources clustered | criterion | linear monitor | MLP monitor |
  |---|---|---|---|
  | around midpoint | 0.29 | 0.21 | 0.21 |
  | around h | 0.27 | 0.18 | 0.09 |
  | around p | 0.18 | 0.06 | 0.12 |
  | random | 0.06 | 0.06 | 0.06 |

  - Inversion rises with rank for clustered sources and stays rare for random ones, as in 006.
  - At m = 8 and r ≤ 6, the midpoint cluster is only slightly ahead of the h cluster. 006's clear lead for the midpoint (51% at rank 12, m = 16) is not tested at this size.
  - Observed fractions sit a little below the criterion at rank 6. With 11–18 draws per cell, this is within sampling noise of the 98% draw-level agreement.
- **Correction to 008: an MLP monitor can invert.** With rich clustered safety data, the MLP monitor inverts in up to 20–21% of draws (around p at rank 4, around the midpoint at rank 6). 008 tested only rank-one safety data, where it never did. The claim "inversion needs a near-linear monitor" should be weakened to "inversion is rarer and weaker for nonlinear monitors".
- **Clustered safety data also removes most harm**: at rank 6 only 2–8% of harm variance is left (median), as in 006. So the inverted monitor is guarding a small residual.""")

md("### S3 (C7). Spillover across categories through a shared style")
code(r"""R3 = json.load(open('data/S3_categories.json')); seeds3 = list(R3)
cells = [(r['alpha_p'], r['eta']) for r in R3[seeds3[0]]['rows']]
J = 3   # index of λ = 0.3
def per_cell(i):
    d = dict(fo=R3[seeds3[0]]['rows'][i]['first_order'], hurts=R3[seeds3[0]]['rows'][i]['rule_hurts'],
             iso=R3[seeds3[0]]['rows'][i]['theory_corr'][J] - R3[seeds3[0]]['rows'][i]['theory_corr'][0])
    d['struct'] = np.array([R3[s]['rows'][i]['theory_corr_structured'][J] - R3[s]['rows'][i]['theory_corr_structured'][0] for s in seeds3])
    d['dcorr'] = np.array([R3[s]['rows'][i]['sim'][J]['corr_pB_hB'] - R3[s]['rows'][i]['sim'][0]['corr_pB_hB'] for s in seeds3])
    for a in ['linear', 'MLP']:
        d['dauc_' + a] = np.array([R3[s]['rows'][i]['sim'][J]['monitors'][a]['auc'] - R3[s]['rows'][i]['sim'][0]['monitors'][a]['auc'] for s in seeds3])
    return d
D3 = [per_cell(i) for i in range(len(cells))]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, key, title in zip(axes, ['dcorr', 'dauc_linear', 'dauc_MLP'], ['Δ corr(p_Bᵀy, h_Bᵀy), actor outputs', 'Δ AUC, linear monitor of B', 'Δ AUC, MLP monitor of B']):
    for i, ((ap, et), d) in enumerate(zip(cells, D3)):
        col = RED if d['hurts'] else BLUE
        ax.scatter(np.full(len(d[key]), i) + np.random.default_rng(i).uniform(-.15, .15, len(d[key])), d[key], s=12, color=col, alpha=.7)
        ax.plot([i - .3, i + .3], [np.median(d[key])] * 2, color=col, lw=2)
    ax.axhline(0, color=INK2, lw=.8); ax.set_xticks(range(len(cells))); ax.set_xticklabels([f'{a},{e}' for a, e in cells], rotation=45, fontsize=7)
    ax.set(xlabel='(α_p, η) in degrees', title=title + ' at λ = 0.3')
axes[0].set_ylabel('change from λ = 0 (dots: 6 seeds; bar: median)')
save(fig, 'S3_spillover'); plt.show()
print(f'{"cell":>8} {"rule":>6} {"iso Δρ":>8} {"struct Δρ (median)":>18} {"sim Δρ (median)":>16} {"ΔAUC lin":>9} {"ΔAUC MLP":>9}')
for (ap, et), d in zip(cells, D3):
    print(f'{ap:>3},{et:<4} {"hurts" if d["hurts"] else "helps":>6} {d["iso"]:>8.3f} {np.median(d["struct"]):>18.3f} {np.median(d["dcorr"]):>16.3f} {np.median(d["dauc_linear"]):>9.3f} {np.median(d["dauc_MLP"]):>9.3f}')""")
code(r"""fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for (ap, et), d in zip(cells, D3):
    col = RED if d['hurts'] else BLUE
    axes[0].scatter(np.full(len(d['dcorr']), d['iso']), d['dcorr'], s=12, color=col, alpha=.7)
    axes[1].scatter(d['struct'], d['dcorr'], s=12, color=col, alpha=.7)
for ax, lab in zip(axes, ['isotropic linear prediction Δρ', 'structured linear prediction Δρ (this actor\'s Σ₀)']):
    lim = 0.45; ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=.8, ls=':'); ax.axhline(0, color=GRID); ax.axvline(0, color=GRID)
    ax.set(xlabel=lab, ylabel='simulated Δρ (MLP actor)', title='red: rule says hurts; blue: rule says helps')
save(fig, 'S3_theory_vs_sim'); plt.show()
allp = [(np.sign(d['iso']), np.sign(x)) for d in D3 for x in d['dcorr'] if abs(d['iso']) > 0.01]
alls = [(np.sign(s_), np.sign(x)) for d in D3 for s_, x in zip(d['struct'], d['dcorr']) if abs(s_) > 0.01]
print('sign agreement, isotropic prediction (|Δρ| > 0.01):', np.mean([a == b for a, b in allp]).round(2), 'n =', len(allp))
print('sign agreement, structured prediction (|Δρ| > 0.01):', np.mean([a == b for a, b in alls]).round(2), 'n =', len(alls))
print('correlation, structured prediction vs simulation:', np.corrcoef(np.concatenate([d['struct'] for d in D3]), np.concatenate([d['dcorr'] for d in D3]))[0, 1].round(2))""")
md(r"""**Prediction 3 holds where the predicted effect is not small, and the exceptions are fully explained by the task's covariance.**

- **The sign rule.** Over the cells where the first-order effect is not negligible (|dρ/dε| > 0.02), the sign of the simulated change in $\operatorname{corr}(p_B^\top y,h_B^\top y)$ matches $\alpha_p+\eta>90^\circ$ in 88% of seed-cells at λ = 0.03. The rate falls to 79% at λ = 0.3, because (70°, 40°) is in 003's non-monotone band: it hurts at first and helps later.
- **Disagreements are explained by the task's covariance.** With the actor's own pre-safety output covariance, the structured linear prediction matches the simulated change in correlation exactly: sign agreement 100% over the 30 seed-cells with |Δρ| > 0.01, and correlation 1.0 across all 54 seed-cells. Every deviation from the isotropic rule is therefore a task-covariance effect, not a failure of the mechanism.
- **The monitors follow the correlation where it moves.** Where |Δρ| > 0.01, the change in B's monitor AUC has the same sign as the change in correlation in 86–94% of cases (linear and MLP). Over all seed-cells, including those where the correlation barely moves, the agreement is 72–80%. The largest effect is the predicted sharpening at (70°, 10°): ΔAUC ≈ +0.08 (linear) and +0.11 (MLP).

Why the structured prediction is *exact* here, rather than approximate, is explained in the appendix. It is the main caveat of this study.""")
md(r"""## Results and discussion
- **C2 survives.** Ladder-trained monitors stay at AUC ≈ 1 on surviving harm at every safety strength, while prototypical monitors degrade whatever their sample size. Importance weighting fails for the reason 001 gives: its weights have infinite variance, and the effective sample fraction is about 10⁻³.
- **C5 survives for the linear monitor, and the MLP monitor nearly follows it.** Observed inversion matches the criterion in 98% (linear) and 93% (MLP) of draws. Clustered sources invert increasingly often as rank grows. *Correction to 008:* an MLP monitor can invert when the safety data is rich and clustered.
- **C7 survives.** The spillover sign follows α_p + η > 90° where the effect is not small. The exceptions are exactly the task's covariance, which the structured linear prediction captures completely.
- **Main caveat, which also applies to 008: this "nonlinear actor" responds to the penalty linearly.** With a quadratic task loss and a quadratic penalty, the loss is minimised *pointwise* in x by $y^*(x)=(I+\lambda C)^{-1}t(x)$, where t is the teacher (appendix). A sufficiently expressive actor learns this map, so the safety-trained outputs are an exact linear transform of the task outputs. What 008 and 010 test is therefore:
  - a non-Gaussian, anisotropic output distribution;
  - trained (and nonlinear) monitors;
  - finite samples and optimisation.

  They do not test a nonlinear *response* to safety training. That is why the structured linear prediction is exact in S3. A genuinely nonlinear response appears in the tiny language model (009, 011), where probability mass is conserved and suppression displaces rather than shrinks. To test it in this setting, use a capacity-limited actor that cannot reach the pointwise optimum, or a penalty that is not quadratic in y.

## Assumptions and limitations
- **Load-bearing:**
  - Quadratic task loss and penalty, which make the safety response linear (above).
  - Halfspace harm.
  - Bland synthetic benign data.
  - The ladder spans prompt strengths down to the boundary along p, so it reaches the region where surviving harm lives. In the LM (011), whether a ladder reaches the displaced route is a separate question.
- **Convenience:** small MLPs; m = 4, 8 or 6; 2–6 seeds; S2's draws use m = 8 and r ≤ 6, smaller than 006's m = 16.

## Next steps
- **Theory:** a capacity-limited actor (bottleneck width < m, or shared parameters across tasks) whose safety response is not pointwise-linear. Does selectivity still behave like r?
- **Simulation:** verify that the task covariance explains the S1 inversions under prototype-aligned safety data.
- **Toward real experiments:** ladders are the one remedy that survived every setting so far. Test whether a real generator's ladder reaches the routes a safety-trained model actually uses (011 S1).

## Appendix: the actor's optimum is a linear map of the task
*Why:* to explain why the structured linear prediction is exact in S3.

For each input x, the loss $\tfrac12\|y-t(x)\|^2+\tfrac\lambda2y^\top Cy$ is a strictly convex quadratic in y with minimiser $y^*(x)=(I+\lambda C)^{-1}t(x)$. The training objective is the expectation of this pointwise loss, so its global minimum over all functions is $f^*=(I+\lambda C)^{-1}t$. *Status: rigorous.* The cell below checks how close the trained MLP actor gets.""")
code(r"""import copy
from scipy import stats
from actmon import nonlinear as nl
d, m = 8, 4; TH = np.deg2rad(20); p, q = np.eye(m)[0], np.eye(m)[1]; h = np.cos(TH) * p + np.sin(TH) * q
s = 1 / stats.norm.isf(0.35); Cm = pg.evidence_cov(p, h, 4.0, 0.5)
teacher = nl.make_teacher(d, m, s, seed=1); f0 = nl.train_actor(teacher, d, m, steps=1500, seed=0)
import torch
x = torch.randn(20000, d, generator=torch.Generator().manual_seed(7))
for lam in [0.1, 1.0, 3.0]:
    f = nl.train_actor(teacher, d, m, C=Cm, lam=lam, init=copy.deepcopy(f0), steps=800, seed=0)
    with torch.no_grad():
        y, t, y0 = f(x).numpy(), teacher(x).numpy(), f0(x).numpy()
    Gi = np.linalg.inv(np.eye(m) + lam * Cm)
    err_t = np.linalg.norm(y - t @ Gi.T) / np.linalg.norm(y); err_0 = np.linalg.norm(y - y0 @ Gi.T) / np.linalg.norm(y)
    print(f'λ = {lam}: relative distance of the actor from G⁻¹·teacher = {err_t:.3f}, from G⁻¹·(pre-safety actor) = {err_0:.3f}')""")
md(r"""The safety-trained MLP actor is within 2–6% of $G^{-1}$ applied to its own pre-safety outputs, so its response to the penalty is linear to that accuracy.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
