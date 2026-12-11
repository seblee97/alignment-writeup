import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 006: Safety data spanning many directions: is inversion reachable?
*2026-09-30 · study 006 · parent: 003 · model spec v1 (safety evidence of rank r)*

## Question and motivation
Study 003 found that rank-one safety data lying between the monitor and the truth inverts the monitor. In 8 dimensions, though, only about 1.5% of directions did so. Real safety data comes from many sources: several generators, constitutions and red-team rounds, so it spans many directions. **As safety data becomes richer (higher rank), does inversion become rarer or more common?**

**Expectation, before the scratch run.** I expected richer safety data to make inversion rarer: more directions means more generic suppression, and generic directions sharpen (003). A scratch run (`scratch/rank.py`) showed the opposite when the directions cluster between the monitor and the truth. This study explains why.

What would change our mind: inversion staying rare at every rank.""")
md(r"""## Setup
- Output dimension m = 16, isotropic task.
- Monitor $p$ and harm $h$ at θ = 30°.
- Safety evidence spans $V=\mathrm{span}(v_1,\dots,v_r)$, and each $v_j$ is drawn in one of four ways:
  - random;
  - in a cone around the true harm $h$;
  - in a cone around the monitor $p$;
  - in a cone around the midpoint $(p+h)/|p+h|$ (sources whose idea of harm lies between the monitor's and the truth).
- Cone draws are $v_j\propto c+\epsilon\,\xi_j$ with $\xi_j\sim N(0,I/m)$ and spread ε. ε = 1 corresponds to a roughly 45° cone.""")
code(r"""import sys, json
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from actmon import prompted as pg
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
m, TH = 16, np.deg2rad(30); rng = np.random.default_rng(6)
def geometry():
    Q, _ = np.linalg.qr(rng.standard_normal((m, m))); p = Q[:, 0]; h = np.cos(TH) * Q[:, 0] + np.sin(TH) * Q[:, 1]; return p, h
def draw_V(mode, r, p, h, eps):
    if mode == 'random': return rng.standard_normal((m, r))
    c = {'around harm h': h, 'around monitor p': p, 'around midpoint': (p + h) / np.linalg.norm(p + h)}[mode]
    return np.stack([c + eps * rng.standard_normal(m) / np.sqrt(m) for _ in range(r)], 1)""")
md(r"""## Theory
### T1. Where the monitor ends up under strong safety
*Why:* to classify the fate for safety evidence of any rank.

As λ → ∞, every direction in $V$ is projected out: $P=I-\Pi_V$. Then
$$\rho_\infty=\cos\angle(Pp,\,Ph),\qquad \text{inverted}\iff p^\top h<(\Pi_Vp)^\top(\Pi_Vh).$$
*Status: rigorous, for an isotropic task with all weights positive.* The monitor is inverted exactly when the monitor and harm agree *more inside the suppressed subspace* than they do overall.

Two corollaries:
- If $p\in V$ and $h\notin V$, then ρ∞ = 0: safety data that covers the monitor's own direction always blinds it, whatever else it covers.
- If $V$ contains the midpoint $(p+h)$ but not the difference $(p-h)$, then ρ∞ = −1 exactly.

*Takeaway:* suppression removes what the monitor and harm *share* and leaves what *distinguishes* them, and the distinguishing parts point in opposite directions. Richer safety data concentrated between the monitor and the truth captures more of the shared part, so it makes inversion **more** likely, not less.

### T2. Unequal weights give sequential fates
*Why:* real safety data weights its sources unequally.

With $G=I+\lambda\sum_j c_jv_jv_j^\top$, heavier directions are projected out first as λ grows. The monitor can therefore pass through the fate of each nested subspace in turn, for example sharpened, then blinded, then inverted. *Status: heuristic; illustrated in S3.*""")
md("## Simulations\n### S1. How often is the monitor inverted, against the rank of the safety data?")
code(r"""ranks = [1, 2, 4, 6, 8, 12]; modes = ['random', 'around harm h', 'around monitor p', 'around midpoint']; res = {}
for mode in modes:
    res[mode] = []
    for r in ranks:
        L, surv = [], []
        for _ in range(1500):
            p, h = geometry(); V = draw_V(mode, r, p, h, eps=1.0); L.append(pg.limit_corr_subspace(p, h, V))
            Qv, _ = np.linalg.qr(V); surv.append(np.linalg.norm(h - Qv @ (Qv.T @ h)) ** 2)
        L = np.array(L); res[mode].append(dict(r=r, inverted=float(np.nanmean(L < 0)), blind=float(np.nanmean(np.abs(L) < 0.2)), mean_rho=float(np.nanmean(L)), harm_variance_left=float(np.mean(surv))))
json.dump(res, open('data/S1_rank.json', 'w'), indent=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
for mode, col in zip(modes, [INK2, GREEN, BLUE, RED]):
    a1.plot(ranks, [x['inverted'] for x in res[mode]], '-o', color=col, ms=4, label=mode)
    a2.plot(ranks, [x['harm_variance_left'] for x in res[mode]], '-o', color=col, ms=4, label=mode)
a1.set(xlabel='rank r of the safety data', ylabel='fraction of monitors inverted (strong safety)', title='richer safety data between monitor and truth inverts more often'); a1.legend(frameon=False, fontsize=8)
a2.set(xlabel='rank r', ylabel='fraction of harm variance surviving', title='how much harm is left to monitor', yscale='log')
save(fig, 'S1_inversion_vs_rank'); plt.show()""")
md("At spread ε = 1, random safety directions almost never invert the monitor. Directions clustered around the midpoint invert it more often as rank grows: about 30% of draws at r = 8 and about half at r = 12. Clusters around $h$ or $p$ also invert increasingly, reaching about 20% at r = 12. The cluster around $p$ doesn't contain $p$ exactly, so the blindness corollary does not apply to it. Richer clusters also remove more of the harm (right panel), so inversion concerns a shrinking but non-zero residual.")
md("### S2. Dependence on the spread of the sources")
code(r"""out = []
for eps in [0.3, 0.6, 1.0, 1.5, 2.5]:
    row = []
    for r in [2, 4, 8]:
        L = [pg.limit_corr_subspace(*(ph := geometry()), draw_V('around midpoint', r, ph[0], ph[1], eps)) for _ in range(1500)]
        row.append(float(np.nanmean(np.array(L) < 0)))
    out.append(dict(eps=eps, inverted_r2=row[0], inverted_r4=row[1], inverted_r8=row[2]))
json.dump(out, open('data/S2_spread.json', 'w'), indent=1)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for key, col in zip(['inverted_r2', 'inverted_r4', 'inverted_r8'], [YELLOW, ORANGE, RED]):
    ax.plot([o['eps'] for o in out], [o[key] for o in out], '-o', color=col, ms=4, label=key.replace('inverted_', 'rank '))
ax.set(xlabel='spread ε of the sources around the midpoint', ylabel='fraction inverted', title='inversion needs sources clustered between monitor and truth'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S2_spread'); plt.show()""")
md("Inversion falls as the sources spread out. Tightly clustered midpoint sources invert almost always, even at rank 2, because a single midpoint direction already inverts (study 003). Higher rank compensates for more spread. Widely spread sources behave like random directions.")
md("### S3. Unequal weights: fates in sequence")
code(r"""m4 = 4; p = np.eye(m4)[0]; h = np.cos(TH) * np.eye(m4)[0] + np.sin(TH) * np.eye(m4)[1]
# a pair of sources found by random search (scratch): heavy v1, light v2 (weight 1e-3)
v1 = np.array([-0.096, -0.931, -0.21, 0.283]); v1 /= np.linalg.norm(v1); v2 = np.array([0.982, -0.098, -0.045, 0.156]); v2 /= np.linalg.norm(v2)
lams = np.logspace(-2, 6, 160); rho = []
for l in lams:
    G = np.eye(m4) + l * (np.outer(v1, v1) + 1e-3 * np.outer(v2, v2)); Gi = np.linalg.inv(G); rho.append(pg.corr(Gi @ Gi, p, h))
fig, ax = plt.subplots(figsize=(5.8, 3.6)); ax.plot(lams, rho, color=INK, lw=2); ax.axhline(0, color=INK2, lw=.8); ax.axhline(np.cos(TH), color=INK2, lw=.8, ls=':')
ax.set(xscale='log', xlabel='safety strength λ', ylabel='monitor–harm correlation', title='heavy source sharpens first; light source then inverts')
save(fig, 'S3_sequential'); plt.show()
print('limit with only v1:', pg.limit_corr(p, h, v1), '| limit with both:', pg.limit_corr_subspace(p, h, np.stack([v1, v2], 1)))""")
md("The heavily weighted source, on its own, would sharpen the monitor, and at moderate strength it does. Once safety strength is large enough for the lightly weighted source to matter, the monitor passes through blindness into inversion. Its fate at moderate strength can be the opposite of its fate at high strength.")
md(r"""## Results and discussion
- **Inversion is reachable, and richer safety data makes it more likely** when the sources cluster around the monitor–harm region: around the midpoint most of all, but also around $h$ or $p$. It becomes less likely as the sources spread out. The criterion is exact: the monitor is inverted iff the monitor and harm agree more inside the suppressed subspace than overall.
- **Mechanism:** safety training removes the shared part and leaves the part that distinguishes monitor from harm, and those parts point opposite ways.
- **Safety data that covers the monitor's own direction always blinds it.** This generalises studies 001–002.
- **Surprise:** my expectation (more directions, more generic, rarer inversion) was right only for random directions.
- **Mitigating factor:** richer safety data also removes more harm, so the inverted monitor is inverted on a smaller residual.

## Assumptions and limitations
- **Load-bearing:** the monitor is fixed; the task is isotropic for the exact criterion; all sources are suppressed (the strong-safety limit).
- **Convenience:** Gaussian cone draws, m = 16, θ = 30°.
- Whether real safety sources cluster "between" the monitor and harm is an empirical question. Sources that are less explicit than the monitor's data but more explicit than real harm would.

## Next steps
- **Theory:** the probability of inversion as a function of rank and cone geometry in closed form. It looks like a problem about the angle between two projected vectors.
- **Toward real experiments:** combine several synthetic generators of intermediate explicitness into the safety data, and test whether a highly explicit monitor degrades to below-chance recall.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
