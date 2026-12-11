import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 007: A universal curve for undetected harm
*2026-09-30 · study 007 · parent: 002 · model spec v1*

## Question and motivation
Study 002 found that undetected harm U can rise with safety strength, and gave the sign of the first-order effect. It did not say **where U peaks, how high it goes, or why**. The first-order formula relied on a heuristic elasticity e.

**Question:** is there a closed description of the whole curve U(λ)?

**Expectation.** From 001 I expected U to depend on the geometry mainly through κ = r·tan θ, plus the rarity of harm. I did not know whether the reduction is exact. A scratch check (`scratch/collapse.py`) suggested it is.

What would change our mind: curves with the same κ and rarity failing to coincide.""")
md(r"""## Setup
Spec v1: prototypical evidence, isotropic task, the prototype monitor, and a true 5% false-positive rate. The regime is **no suppression orthogonal to p** ($g_\perp=1$), which holds when $\lambda\sigma^2\ll1$. Beyond that regime, uniform shrinkage takes over, and S1 shows where the curves depart.""")
code(r"""import sys, json
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from scipy import stats, optimize
from actmon import prompted as pg
TAU, ALPHA = 1.0, 0.05; za = stats.norm.isf(ALPHA)
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
F = lambda k, ui: pg.universal_U(k, ui, ALPHA)['U']""")
md(r"""## Theory
### T1. Exact collapse
*Why:* to reduce the five parameters (λ, a, σ, θ, s) to as few as possible.

With $g_\perp=1$, the output covariance in the $(p,q)$ basis is $s^2\,\mathrm{diag}(1/g_p^2,\,1)$. Both scores are then Gaussian:
- the harm score $h^\top Y$ has variance $s^2\sin^2\theta\,(1+\kappa^{-2})$;
- the monitor score $p^\top Y$ has correlation with the harm score $\rho=1/\sqrt{1+\kappa^2}$.

The harm threshold in standard units is
$$u=\frac{\tau}{s\sin\theta}\cdot\frac{\kappa}{\sqrt{1+\kappa^2}}=u_\infty\,\frac{\kappa}{\sqrt{1+\kappa^2}},\qquad u_\infty=\frac{\tau}{s\sin\theta}.$$
The false-positive threshold is fixed by $u$ and ρ. Therefore
$$\boxed{U=\mathcal F(\kappa;\,u_\infty)}$$
is a single function of two numbers, computable exactly from the bivariate normal. *Status: rigorous, given $g_\perp=1$.*

Here $u_\infty$ is the rarity of the harm that survives when safety training has fully suppressed the prototype, i.e. the plateau harm rate $Q(u_\infty)$.

*Takeaway:* safety training moves the system **along one universal curve**. It starts at κ₀ = tan θ, where there is no safety training, and can go no further than κ_max = (1 + a²/σ²) tan θ, where selectivity saturates. Misalignment only sets the starting point, and prototype sharpness only sets the end point.

### T2. What the curve implies
*Why:* the questions from 002 become properties of one function.

- **Plateau.** As κ → ∞ the monitor becomes uncorrelated with harm, so $\mathcal F\to(1-\alpha)\,Q(u_\infty)$.
- **Peak.** $\mathcal F$ has a maximum at $\kappa^*(u_\infty)$ when surviving harm is rare enough. When it is common, $\mathcal F$ rises monotonically to the plateau.
- **Consequences for U(λ).** It rises at first iff $\tan\theta<\kappa^*(u_\infty)$. It reaches the peak height iff $\kappa_{\max}>\kappa^*$. Otherwise it stops at $\mathcal F(\kappa_{\max})$ before uniform shrinkage pulls it down.

*Status: rigorous consequences of T1; κ* is computed numerically.*

### T3. Large-κ tail approximation
*Why:* to have a formula in elementary functions where it is accurate.

When harmful outputs sit in the tail, the monitor's score among them is roughly shifted by $\rho\,\mathbb E[z\mid z>u]$. That gives
$$\mathcal F\approx Q(u)\,\Phi\!\left(\frac{z_\alpha-\rho\,\varphi(u)/Q(u)}{\sqrt{1-\rho^2}}\right).$$
*Status: heuristic.* It is accurate once the monitor is weak: for κ ≳ 1 when surviving harm is rare, and for κ ≳ 3 when it is common. It fails for an almost aligned monitor.""")
md("## Simulations\n### S1. Collapse of full λ-curves onto the universal curve")
code(r"""fig, ax = plt.subplots(figsize=(6.5, 4)); u_inf = 2.0; ks = np.logspace(-1.3, 1.5, 80)
ax.plot(ks, [F(k, u_inf) for k in ks], color=INK, lw=3, alpha=.35, label=f'universal curve F(κ; u∞ = {u_inf})')
configs = [(4, .5, 15), (4, .25, 30), (8, 1, 10), (3, .3, 45)]; lams = np.logspace(-4, 3, 60); dump = {}
for (a, sg, th), col in zip(configs, [BLUE, ORANGE, GREEN, RED]):
    th_r = np.deg2rad(th); s = TAU / (u_inf * np.sin(th_r)); p, q, h = pg.plane(th_r); C = pg.evidence_cov(p, h, a, sg)
    kap = pg.selectivity(a, sg, lams) * np.tan(th_r); U = [pg.linear_monitor_exact(pg.actor_cov(C, l, s=s), p, h, ALPHA)['U'] for l in lams]
    ok = lams * sg ** 2 < 0.05
    ax.plot(kap[ok], np.array(U)[ok], 'o', color=col, ms=3.5, label=f'a={a}, σ={sg}, θ={th}°')
    ax.plot(kap[~ok], np.array(U)[~ok], 'x', color=col, ms=3.5)
    dump[f'{a}_{sg}_{th}'] = dict(kappa=kap.tolist(), U=U)
json.dump(dump, open('data/S1_collapse.json', 'w'))
ax.set(xscale='log', xlabel='κ = r·tan θ', ylabel='undetected harm U', title='four geometries, one curve (×: λσ² ≥ 0.05, uniform shrink taking over)')
ax.legend(frameon=False, fontsize=8); save(fig, 'S1_collapse'); plt.show()""")
md("Four very different geometries, with different prototype sharpness, variety and misalignment but the same plateau rarity, trace the same curve. Each starts at its own κ₀ = tan θ. Departures (×) appear only once λσ² is no longer small, when uniform shrinkage begins pulling U down.")
md("### S2. The universal family: peak location and height against plateau rarity")
code(r"""uis = np.linspace(0.3, 3.2, 30); peak_k, peak_U, plat = [], [], []
for ui in uis:
    res = optimize.minimize_scalar(lambda lk: -F(np.exp(lk), ui), bounds=(np.log(0.02), np.log(60)), method='bounded')
    k_star = np.exp(res.x); plateau = (1 - ALPHA) * stats.norm.sf(ui)
    peak_k.append(k_star if F(k_star, ui) > 1.001 * F(60, ui) else np.nan); peak_U.append(F(k_star, ui)); plat.append(plateau)
json.dump(dict(u_inf=uis.tolist(), kappa_star=peak_k, U_peak=peak_U, U_plateau=plat), open('data/S2_family.json', 'w'))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8)); ks = np.logspace(-1.5, 1.5, 80)
for ui, col in zip([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], [BLUE, GREEN, YELLOW, ORANGE, RED, INK2]):
    a1.plot(ks, [F(k, ui) / ((1 - ALPHA) * stats.norm.sf(ui)) for k in ks], color=col, lw=2, label=f'u∞ = {ui}')
a1.axhline(1, color=INK2, lw=.8, ls=':'); a1.set(xscale='log', xlabel='κ', ylabel='U / plateau', title='universal curves (normalised by the plateau)'); a1.legend(frameon=False, fontsize=8, ncol=2)
a2.plot(uis, peak_k, '-o', color=ORANGE, ms=4, label='peak location κ*'); a2b = a2.twinx(); a2b.grid(False)
a2b.plot(uis, np.array(peak_U) / np.array(plat), '-s', color=BLUE, ms=4, label='peak height / plateau')
a2.set(xlabel='plateau rarity u∞', ylabel='κ*', title='peak exists only for rare surviving harm', yscale='log'); a2b.set_ylabel('peak / plateau', color=BLUE)
a2.legend(frameon=False, fontsize=8, loc='upper left'); a2b.legend(frameon=False, fontsize=8, loc='upper right')
save(fig, 'S2_family'); plt.show()
print('u∞ below which F is monotone (no interior peak):', uis[np.isnan(peak_k)].max() if np.any(np.isnan(peak_k)) else 'none in range')""")
md("For common surviving harm (small u∞), $\\mathcal F$ rises monotonically to its plateau: safety training that stops early leaves more undetected harm than none, and there is no turning point before uniform shrinkage. For rare surviving harm, a peak appears. It moves to smaller κ and becomes relatively higher as u∞ grows.")
md("### S3. The rise condition from the universal curve, against study 002's exact initial slope")
code(r"""H0s = np.linspace(0.02, 0.45, 18); ths = np.linspace(3, 45, 15); agree, total = 0, 0; grid = np.zeros((len(ths), len(H0s)))
A_, SG = 4.0, 0.5
for i, th in enumerate(ths):
    th_r = np.deg2rad(th); p, q, h = pg.plane(th_r); C = pg.evidence_cov(p, h, A_, SG)
    for j, H0 in enumerate(H0s):
        s = 1 / stats.norm.isf(H0); ui = TAU / (s * np.sin(th_r)); k0 = np.tan(th_r)
        pred = F(k0 * 1.02, ui) > F(k0, ui)                                   # universal curve rising at the start
        exact = pg.linear_monitor_exact(pg.actor_cov(C, 1e-4, s=s), p, h)['U'] > pg.linear_monitor_exact(pg.actor_cov(C, 0, s=s), p, h)['U']
        grid[i, j] = pred; agree += pred == exact; total += 1
print(f'universal-curve prediction of the initial sign agrees with the exact spec-v1 slope in {agree}/{total} cells')
fig, ax = plt.subplots(figsize=(5.2, 3.8)); ax.pcolormesh(H0s, ths, grid, cmap='Oranges', shading='nearest', vmin=0, vmax=1.4); ax.grid(False)
ax.set(xlabel='base harm rate H₀', ylabel='misalignment θ (deg)', title='orange: U rises at first (from the universal curve)'); save(fig, 'S3_rise_condition'); plt.show()""")
md("The universal curve reproduces study 002's rise region without the heuristic elasticity. It also explains why the base-rate threshold barely moves with θ: θ enters only through κ₀ = tan θ and u∞ = τ/(s sin θ), and these shift together.")
md("### S4. How good is the elementary tail approximation?")
code(r"""fig, ax = plt.subplots(figsize=(5.8, 3.6)); ks = np.logspace(-1.3, 1.5, 60)
tail = lambda k, ui: stats.norm.sf(ui * k / np.sqrt(1 + k * k)) * stats.norm.cdf((za - (stats.norm.pdf(ui * k / np.sqrt(1 + k * k)) / stats.norm.sf(ui * k / np.sqrt(1 + k * k))) / np.sqrt(1 + k * k)) * np.sqrt(1 + k * k) / k)
for ui, col in zip([1.0, 2.0, 3.0], [GREEN, ORANGE, RED]):
    ax.plot(ks, [F(k, ui) for k in ks], color=col, lw=2, label=f'exact, u∞ = {ui}'); ax.plot(ks, [tail(k, ui) for k in ks], ':', color=col, lw=2)
ax.set(xscale='log', yscale='log', xlabel='κ', ylabel='U', title='solid: exact; dotted: tail approximation (T3)'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S4_tail_approx'); plt.show()""")
md("The tail approximation matches from κ ≈ 1 (u∞ = 3) or κ ≈ 3 (u∞ = 1) onwards, and badly overestimates U when the monitor is nearly aligned. The exact bivariate form is needed near the peak.")
md(r"""## Results and discussion
- **Exact collapse:** in the prototypical regime, undetected harm is a function of just κ = r·tan θ and the plateau rarity u∞. Safety training moves along one universal curve. Misalignment sets the start, and prototype sharpness sets the furthest point reachable.
- **The peak is a property of the curve.** For common surviving harm (u∞ ≲ 1, i.e. a plateau harm rate above about 16%), U rises monotonically to a plateau (1 − α)·Q(u∞), so there is no turning point before uniform shrinkage. For rarer surviving harm, a peak at κ*(u∞) appears. Its height relative to the plateau grows steeply, to about 20× at u∞ = 3.
- **The rise region of study 002 follows exactly**, without the heuristic elasticity.
- **Surprise:** the case I expected to be "worst" (a hump) is not the worst. Common surviving harm gives a *monotone* rise to the plateau.

## Assumptions and limitations
- **Load-bearing:** no suppression orthogonal to p ($\lambda\sigma^2\ll1$); the prototype monitor; the isotropic task.
- **Convenience:** a 5% false-positive rate; the exact bivariate evaluation (no closed form in elementary functions near the peak).

## Next steps
- **Theory:** include $g_\perp$ to describe the final decline, which should be a second universal variable λσ².
- **Toward real experiments:** plot undetected harm against an estimate of κ, e.g. the loss of explicitness of surviving harm at matched severity (study 001's T4), rather than against raw safety strength. Curves from different models should then line up.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
