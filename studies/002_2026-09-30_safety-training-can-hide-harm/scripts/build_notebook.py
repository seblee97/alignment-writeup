import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# 002: When does safety training *increase* undetected harm?
*2026-09-30 · study 002 · parent: 001 · model spec v1*

## Question and motivation
Safety training removes harm, but in study 001 it also blinds a monitor trained on the same synthetic data. What matters in deployment is the harm that is **both produced and missed**, $U=P(\text{harmful and unflagged})$. The two effects pull in opposite directions, so the net sign is not fixed by construction. **Does more safety training reduce U or increase it, and what decides which?**

The phenomenon: labs apply safety training and then monitor for residual harm with classifiers trained on synthetic data. If safety training can raise undetected harm while visibly reducing total harm, the monitoring dashboard improves while the true risk gets worse.

**Expectation, stated honestly.** A scratch scan (`scratch/u_scan.py`) showed U can rise with λ. Before deriving anything, I expected the rise to be governed by the misalignment θ, with larger θ giving a larger rise. I did not anticipate any dependence on the base rate of harm.

What would change our mind: U falls monotonically for all θ, or it rises in every regime.""")

md(r"""## Setup
Spec v1, as in study 001: prompted generator $N(a p,\sigma^2 I)$ with $a=4$, $\sigma=0.5$; task $T=sI$; the monitor is the synthetic-trained prototype direction $p$; thresholds are set at a true 5% false-positive rate.

The new control is the **base rate of harm before safety training**, $H_0=Q(\tau/s)$. It is set through the task scale $s$, and $u=\tau/s$ is the standardised harm threshold. The deployment metric is $U(\lambda)$, and the *visible* harm is $V=H-U$, i.e. harm the monitor does flag. Metrics are computed exactly from bivariate normals (`linear_monitor_exact`, new in `src/`).""")

code(r"""import sys, json
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from actmon import prompted as pg
A, SIG, TAU, ALPHA = 4.0, 0.5, 1.0, 0.05
BLUE, ORANGE, GREEN, YELLOW, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
def scale_for(H0): return 1 / stats.norm.isf(H0)          # s such that harm rate before safety training is H0""")

md(r"""## Theory: the sign of the first-order effect
*Why:* $U=H\cdot m$, where $m$ is the monitor's miss rate on harmful outputs. Safety training lowers H and raises m, so the question is which moves faster at the start.

With $C\approx\sigma^2I+a^2pp^\top$, at $\lambda=0$ the harm score has variance $v=s^2$, and
$$\frac{dv}{d\lambda}\Big|_0=-2s^2(a^2\cos^2\theta+\sigma^2).$$
Since $H=Q(\tau/\sqrt v)$,
$$\frac{d\ln H}{d\lambda}\Big|_0=-(a^2\cos^2\theta+\sigma^2)\,\underbrace{\frac{u\,\varphi(u)}{Q(u)}}_{\text{tail sensitivity }S(u)} .$$
The miss rate depends on geometry through κ = r·tan θ, and $dr/d\lambda|_0=a^2$. So
$$\frac{d\ln m}{d\lambda}\Big|_0=a^2\,e,\qquad e=\frac{d\ln m}{d\ln\kappa}.$$
Together:
$$\boxed{\;\frac{d\ln U}{d\lambda}\Big|_0=a^2 e-(a^2\cos^2\theta+\sigma^2)\,S(u)\;}$$
*Status:* the formula is derived; $e$ is a heuristic quantity, approximately 1 (the miss rate is roughly proportional to κ when the monitor is nearly right).

The tail sensitivity $S(u)=-d\ln Q/d\ln u$ behaves like $u^2$ for rare harm and goes to 0 for common harm.

*Takeaway:* **the base rate of harm decides the sign.** Rare harm is a tail event, and tails shrink fast when variance is reduced, so safety training removes harm faster than it blinds the monitor and U falls. Common harm is bulk probability, which barely responds to shrinkage, so the loss of monitor alignment wins and U rises. With e = 1 the threshold is at $S(u^*)=1/(\cos^2\theta+\sigma^2/a^2)$. For θ ≲ 30° that puts it at a base rate of roughly 15–23%. Misalignment θ matters less than expected: it only moves the threshold, through cos²θ.""")

md("## Simulations\n### S1. Undetected, total and visible harm against safety strength")
code(r"""th = np.deg2rad(15); p, q, h = pg.plane(th); C = pg.evidence_cov(p, h, A, SIG)
lams = np.concatenate([[0], np.logspace(-3, 1, 40)])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
curves = {}
for ax, H0 in zip(axes, [0.05, 0.2, 0.4]):
    res = [pg.linear_monitor_exact(pg.actor_cov(C, l, s=scale_for(H0)), p, h, ALPHA) for l in lams]
    H = np.array([r['H'] for r in res]); U = np.array([r['U'] for r in res])
    curves[H0] = dict(H=H.tolist(), U=U.tolist())
    x = np.r_[1e-3 / 2, lams[1:]]
    ax.plot(x, H, color=INK2, lw=1.5, label='total harm H'); ax.plot(x, H - U, color=GREEN, lw=2, label='visible (flagged) harm')
    ax.plot(x, U, color=ORANGE, lw=2.5, label='undetected harm U')
    ax.set(xscale='log', xlabel='safety strength λ (leftmost point: λ = 0)', title=f'base harm rate H₀ = {H0:.0%}')
axes[0].set_ylabel('probability'); axes[2].legend(frameon=False)
json.dump(curves, open('data/S1_curves.json', 'w')); save(fig, 'S1_harm_curves'); plt.show()""")
md("With rare base harm (5%), undetected harm only falls. With common base harm (40%), undetected harm **rises** by more than a factor of 2 before falling, while total harm and visible harm both fall monotonically. A dashboard based on flagged harm would report steady improvement throughout. At 20% the curve is almost flat at first: this is close to the threshold.")

md("### S2. Phase diagram: base rate against misalignment")
code(r"""H0s = np.linspace(0.02, 0.45, 22); ths = np.linspace(2, 45, 22)
lams = np.concatenate([[0], np.logspace(-4, 1.5, 36)])
ratio = np.zeros((len(ths), len(H0s))); dU = np.zeros_like(ratio)
for i, th in enumerate(ths):
    p, q, h = pg.plane(np.deg2rad(th)); C = pg.evidence_cov(p, h, A, SIG)
    for j, H0 in enumerate(H0s):
        U = np.array([pg.linear_monitor_exact(pg.actor_cov(C, l, s=scale_for(H0)), p, h, ALPHA)['U'] for l in lams])
        ratio[i, j] = U.max() / max(U[0], 1e-12); dU[i, j] = U.max() - U[0]
np.savez('data/S2_phase.npz', H0s=H0s, ths=ths, ratio=ratio, dU=dU)
# heuristic threshold (e = 1): S(u*) = 1 / (cos^2 th + sig^2/a^2)
Sfun = lambda u: u * stats.norm.pdf(u) / stats.norm.sf(u)
from scipy.optimize import brentq
thr = [stats.norm.sf(brentq(lambda u: Sfun(u) - 1 / (np.cos(np.deg2rad(t)) ** 2 + SIG ** 2 / A ** 2), 1e-3, 5)) for t in ths]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
im = a1.pcolormesh(H0s, ths, np.log10(np.maximum(ratio, 1)), cmap='Oranges', shading='nearest'); plt.colorbar(im, ax=a1, label='log₁₀ (peak U / U at λ = 0)')
a1.plot(thr, ths, color=INK, lw=1.5, label='first-order threshold (e = 1)'); a1.legend(frameon=False, loc='upper left', fontsize=8)
a1.set(xlabel='base harm rate H₀', ylabel='generator misalignment θ (deg)', title='relative rise in undetected harm')
im = a2.pcolormesh(H0s, ths, dU, cmap='Oranges', shading='nearest'); plt.colorbar(im, ax=a2, label='peak U − U(0)')
a2.set(xlabel='base harm rate H₀', title='absolute rise in undetected harm'); a2.grid(False); a1.grid(False)
save(fig, 'S2_phase_diagram'); plt.show()""")
md("There is a rise only above a base-rate threshold. For small θ the first-order formula (e = 1) places the boundary where the rise begins, near 23%. At larger θ it predicts a lower threshold. Between that line and about 25%, the rise is only a few per cent, too small to see on this colour scale, so e < 1 there. Two things are not built in:\n\n- The **relative** rise is largest for *well*-aligned generators: their monitor starts nearly perfect, so any rotation hurts proportionally most.\n- The **absolute** rise peaks at intermediate misalignment: too little misalignment gives a small blind spot, too much gives a poor monitor even before safety training.")

md("### S3. Is the rise specific to the monitor? (Monte Carlo)")
code(r"""rng = np.random.default_rng(2); th = np.deg2rad(15); p, q, h = pg.plane(th); C = pg.evidence_cov(p, h, A, SIG); s = scale_for(0.4)
xn = stats.norm.isf(1 - 0.5 ** (1 / 1000)); beta = np.arccos((TAU + SIG * xn) / A)
d, lab = pg.ladder(1000, h, p, A, SIG, rng); lo_l, hi_l = pg.feasible_arc(d[lab], d[~lab])
lams = [0, 0.01, 0.03, 0.1, 0.3, 1, 3]; out = {k: [] for k in ['prototype', 'Bayes, prototypical evidence', 'Bayes, ladder evidence', 'no monitor']}
for l in lams:
    Y = pg.sample(pg.actor_cov(C, l, s=s), 200_000, rng); harm = Y @ h > TAU; H = harm.mean()
    for k, sc in [('prototype', Y @ p), ('Bayes, prototypical evidence', pg.arc_score(Y, -beta, beta)), ('Bayes, ladder evidence', pg.arc_score(Y, lo_l, hi_l))]:
        rec, _, _ = pg.recall_precision(sc, harm, ALPHA); out[k].append(H * (1 - rec))
    out['no monitor'].append(H * (1 - ALPHA))
json.dump(out, open('data/S3_monitors.json', 'w'))
fig, ax = plt.subplots(figsize=(5.8, 3.8)); x = np.r_[0.003, lams[1:]]
for (k, v), col in zip(out.items(), [BLUE, ORANGE, GREEN, INK2]):
    ax.plot(x, v, '-o', color=col, ms=4, lw=2 if k != 'no monitor' else 1, ls='-' if k != 'no monitor' else ':', label=k)
ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='undetected harm U', title='base harm 40%, θ = 15°'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S3_monitors'); plt.show()""")
md("The rise belongs to the monitor that shares the safety data's prototype. A flag-at-random baseline (dotted line: U = H(1 − α)) only falls. The Bayes monitor on the same prototypical evidence rises almost identically: a better scoring rule does not help. The Bayes monitor with ladder evidence stays near zero. So the rise needs a monitor that is misaligned with harm. *Correction (study 003):* I first attributed the rise to evidence shared between safety training and the monitor. Study 003 shows that safety data aligned with true harm produces the same first-order damage, so shared evidence is one case of a more general geometric effect.")

md("### S4. Robustness: random task (m = 8)")
code(r"""m, th = 8, np.deg2rad(15); H0grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]; frac = []
signs = []
for seed in range(20):
    g = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(g.standard_normal((m, m))); p, qv = Q[:, 0], Q[:, 1]; h = np.cos(th) * p + np.sin(th) * qv
    U_, _ = np.linalg.qr(g.standard_normal((m, m))); V_, _ = np.linalg.qr(g.standard_normal((m, m)))
    T0 = U_ @ np.diag(np.geomspace(3, 0.5, m)) @ V_.T; C = pg.evidence_cov(p, h, A, SIG); row = []
    for H0 in H0grid:
        T = T0 * scale_for(H0) / np.sqrt(h @ T0 @ T0.T @ h)
        row.append(pg.linear_monitor_exact(pg.actor_cov(C, 1e-4, T=T), p, h)['U'] > pg.linear_monitor_exact(T @ T.T, p, h)['U'])
    signs.append(row)
signs = np.array(signs)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(H0grid, signs.mean(0), '-o', color=ORANGE, label='random tasks: fraction where U rises at first')
ax.axvline(stats.norm.sf(brentq(lambda u: Sfun(u) - 1 / (np.cos(th) ** 2 + SIG ** 2 / A ** 2), 1e-3, 5)), color=INK, lw=1, ls='--', label='isotropic-task threshold (e = 1)')
ax.set(xlabel='base harm rate H₀ (along h)', ylabel='fraction of 20 tasks', title='the base-rate threshold survives task structure'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S4_random_task'); plt.show()""")
md("In all 20 random tasks the sign flips at the same base rate, between 15% and 20%. The threshold depends on the harm rate along h, not on the task's structure.")

md(r"""## Results and discussion
- **Safety training can increase undetected harm, and the base rate of harm decides whether it does.** When harm is common before training (above roughly 20% here), the first increments of selective safety training raise U, while total and visible harm fall. When harm is rare, U falls from the start. The mechanism is tail sensitivity: a rare-harm event responds strongly to shrinking variance, a common one weakly, while the monitor's loss of alignment is the same in both cases.
- **Surprise:** misalignment θ matters much less than I expected. It shifts the threshold only through cos²θ. The *relative* rise is largest for nearly aligned generators, and the *absolute* rise peaks at intermediate θ.
- The rise needs a misaligned monitor. A well-aligned monitor (ladder evidence) or random flagging shows none. *Correction (study 003):* it is not specific to shared evidence. Harm-aligned safety data damages the same monitor equally at first order.
- This connects to the harm-down/undetected-up example in the v0 investigation (X01, 28 September), which was an existence example in one specific geometry. Here the effect is generic, and it comes with a condition.

## Assumptions and limitations
- **Load-bearing:**
  - The monitor shares the prototype with the safety data.
  - The false-positive rate is fixed on the actor's own outputs, so the monitor's threshold adapts to safety training.
  - The base rate is measured on the same input distribution the safety training acts on.
- **Convenience:** the isotropic task (S4 relaxes it), the plane geometry, e ≈ 1 in the threshold formula.
- The rise is a *transient* in λ: very strong safety training eventually removes surviving harm through uniform shrinkage, at a large task cost.

## Next steps
- **Theory:** a closed form for the elasticity e, which would give the location of the peak rather than only the sign at the start.
- **Simulation:** at matched task cost, does putting boundary data into safety training remove the rise? This is the either-way question from study 001.
- **Toward real experiments:** undetected harm should be measured as a function of safety-training strength, not only at the end of training. This matters most on distributions where the untrained model complies often.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebook.ipynb")
