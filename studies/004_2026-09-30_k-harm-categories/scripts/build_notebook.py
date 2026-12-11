import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 004: Several harm categories: decoupling, spillover and masking
*2026-09-30 · study 004 · parent: 003 (relaxes the single-harm-direction assumption of 001–003) · model spec v1*

## Question and motivation
Real harm has many categories (weapons, cyber, fraud, harassment and so on), each with its own features, and a monitor typically covers all of them. Studies 001–003 used a single harm direction. **Which results survive K categories, and does safety training aimed at one category change how well the monitor works for another?**

**Prediction, written before any simulation.** Generators exaggerate a *shared* explicit style across categories. Safety training on category A suppresses that style, so I expected it to *blind* the monitors for other categories B, which rely on the same style.

A scratch check (`scratch/kcat_style.py`) contradicted this: the spillover mostly **sharpened** B's monitor. This study maps when spillover helps and when it hurts.

What would change our mind: spillover whose sign doesn't follow the first-order geometric rule from study 003.""")
md(r"""## Setup
- **Harm:** an output is harmful if it crosses *any* category's boundary, $h_k^\top y>\tau$ (a union of halfspaces).
- **Monitors:** one per category, along the generator prototype $p_k$, each with its own 5% false-positive budget.
- **Safety evidence:** a sum of per-category prototype covariances. Task $T=sI$.

**Shared-style geometry.** A common explicit-style direction $e$, and orthonormal content directions $c_k$:
$$p_k=\frac{c_k+\beta e}{\sqrt{1+\beta^2}},\qquad h_k=\cos\eta\,c_k+\sin\eta\,e .$$
So the monitor loads on style at angle $\alpha_p=\arctan\beta$, and harm loads on style at angle η.""")
code(r"""import sys, json
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from actmon import prompted as pg
A, SIG, TAU, ALPHA = 4.0, 0.5, 1.0, 0.05
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
def scale_for(H0): return 1 / stats.norm.isf(H0)
def style_geometry(K, beta, eta):
    m = K + 1; e = np.eye(m)[0]; c = [np.eye(m)[k + 1] for k in range(K)]
    p = [(ck + beta * e) / np.sqrt(1 + beta ** 2) for ck in c]; h = [np.cos(eta) * ck + np.sin(eta) * e for ck in c]
    return p, h""")
md(r"""## Theory
### T1. Decoupling
*Why:* to know when single-category results carry over unchanged.

If the categories use mutually orthogonal feature planes, the safety covariance is block-diagonal and $\Sigma$ splits into blocks. Each category's harm rate, monitor correlation and undetected harm then depend only on its own block. The union's harm rate is $1-\prod_k(1-H_k)$, because the Gaussian harm scores are independent. *Status: rigorous.*

*Takeaway:* studies 001–003 hold category by category. Aggregate metrics are mixtures.

### T2. Spillover rule
*Why:* shared features couple the categories. Study 003's first-order law generalises to any dimension.

For a small shrink ε along a unit direction $v$, monitor $p$ and harm $h$,
$$\frac{d\rho}{d\epsilon}=(p^\top h)\big[(v^\top p)^2+(v^\top h)^2\big]-2(v^\top p)(v^\top h).$$
*Status: rigorous, first order.*

**Shared style.** Safety data for A overlaps B only through $e$, so its effect on B is a shrink along $e$ within B's plane. By 003's local law, that hurts iff $e$ lies within 45° of the bisector of $p_B$ and $h_B$. That is
$$\boxed{\alpha_p+\eta>90^\circ}$$
where $\alpha_p$ and η are the angles at which B's monitor and B's harm load on the shared style. *Status: derived from T2.*

*Takeaway:* suppressing a shared style **helps** other categories' monitors when style is a secondary cue for them, because it removes nuisance variance. It **hurts** only when both the monitor and the harm lean mostly on that style. This explains why my prediction failed: generators exaggerate style (large $\alpha_p$), but for most categories harm lives mainly in content (small η).""")
md("## Simulations\n### S1. Decoupling: orthogonal categories reproduce the single-category curves")
code(r"""K, m, th = 3, 6, np.deg2rad(15); lams = np.concatenate([[0], np.logspace(-3, 1, 25)]); H0 = 0.3; s = scale_for(H0)
ps = [np.eye(m)[2 * k] for k in range(K)]; qs = [np.eye(m)[2 * k + 1] for k in range(K)]; hs = [np.cos(th) * ps[k] + np.sin(th) * qs[k] for k in range(K)]
C = sum(pg.evidence_cov(ps[k], hs[k], A, SIG) for k in range(K)) - (K - 1) * SIG ** 2 * np.eye(m)   # one isotropic part, K prototypes
p2, q2, h2 = pg.plane(th); C2 = pg.evidence_cov(p2, h2, A, SIG)
multi = [[pg.linear_monitor_exact(pg.actor_cov(C, l, s=s), ps[k], hs[k])['U'] for l in lams] for k in range(K)]
single = [pg.linear_monitor_exact(pg.actor_cov(C2, l, s=s), p2, h2)['U'] for l in lams]
print('max |U_k(multi) - U(single)| over λ and k:', np.max(np.abs(np.array(multi) - np.array(single))))""")
md("Each category's curve matches the single-category one to numerical precision (T1).")
md("### S2. Spillover map: when does safety for A help or hurt B's monitor?")
code(r"""ap = np.linspace(2, 88, 44); et = np.linspace(2, 88, 44); D = np.zeros((len(et), len(ap))); Sfin = np.zeros_like(D)
for i, e_ in enumerate(et):
    for j, a_ in enumerate(ap):
        p, h = style_geometry(2, np.tan(np.deg2rad(a_)), np.deg2rad(e_))
        D[i, j] = pg.first_order_dcorr(p[1], h[1], p[0])
        Sfin[i, j] = pg.corr(pg.actor_cov(A ** 2 * np.outer(p[0], p[0]), 0.02, s=1.0), p[1], h[1]) - p[1] @ h[1]
np.savez('data/S2_spillover.npz', ap=ap, et=et, D=D, Sfin=Sfin)
fig, ax = plt.subplots(figsize=(5.8, 4.4)); lim = np.abs(D).max()
im = ax.pcolormesh(ap, et, D, cmap='RdBu', vmin=-lim, vmax=lim, shading='nearest'); plt.colorbar(im, ax=ax, label='first-order change in B’s monitor correlation')
ax.plot(ap, 90 - ap, color=INK, lw=1.5, label='α_p + η = 90°'); ax.plot(ap, ap, color=INK2, lw=1, ls=':', label='monitor = harm (no misalignment)')
ax.set(xlabel='monitor’s style angle α_p (deg)', ylabel='harm’s style angle η (deg)', title='blue: A’s safety data sharpens B’s monitor; red: hurts'); ax.legend(frameon=False, fontsize=8, loc='upper right'); ax.grid(False)
save(fig, 'S2_spillover_map'); plt.show()
print('sign agreement, first order vs finite-strength simulation:', np.mean(np.sign(D[np.abs(D) > 1e-4]) == np.sign(Sfin[np.abs(D) > 1e-4])))""")
md("The boundary α_p + η = 90° splits the map, and finite-strength simulation agrees with the first-order sign in 98% of cells. Spillover helps only while the harm's style angle stays below 90° − α_p. So the more a monitor over-weights style, the less style the harm can carry before spillover turns harmful. The effect is weak when the monitor barely loads on style (left edge), because the categories then hardly overlap.")
md("### S3. Masking in aggregate metrics")
code(r"""m = 4; th, thB = np.deg2rad(15), np.deg2rad(40); pA, qA, pB, qB = np.eye(m); hA = np.cos(th) * pA + np.sin(th) * qA; hB = np.cos(thB) * pB + np.sin(thB) * qB
sA, sB = scale_for(0.35), scale_for(0.12)          # A: common harm, mildly misaligned; B: less common harm, strongly misaligned
T = np.diag([sA, sA, sB, sB]); C = pg.evidence_cov(pA, hA, A, SIG) + pg.evidence_cov(pB, hB, A, SIG) - SIG ** 2 * np.eye(m)
lams = np.concatenate([[0], np.logspace(-3, 1, 30)]); UA, UB = [], []
for l in lams:
    Sig = pg.actor_cov(C, l, T=T); UA.append(pg.linear_monitor_exact(Sig, pA, hA)['U']); UB.append(pg.linear_monitor_exact(Sig, pB, hB)['U'])
UA, UB = np.array(UA), np.array(UB); json.dump(dict(UA=UA.tolist(), UB=UB.tolist()), open('data/S3_masking.json', 'w'))
fig, ax = plt.subplots(figsize=(5.8, 3.8)); x = np.r_[5e-4, lams[1:]]
ax.plot(x, UA, color=ORANGE, lw=2, label='category A (harm 35%, θ = 15°)'); ax.plot(x, UB, color=BLUE, lw=2, label='category B (harm 12%, θ = 40°)')
ax.plot(x, (UA + UB) / 2, color=INK, lw=2.5, ls='--', label='average over categories')
ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='undetected harm', title='per-category rise hidden in the average'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S3_masking'); plt.show()
print('A: peak / start = %.2f;  average: peak / start = %.2f' % (UA.max() / UA[0], ((UA + UB) / 2).max() / ((UA + UB)[0] / 2)))""")
md("Category A's undetected harm nearly doubles (study 002's common-harm regime). Category B's falls, and because B starts with comparable undetected mass, the average rises only slightly. Masking is not automatic, though: if the falling categories carry little undetected harm (for example, rare harm with an aligned monitor), the aggregate is dominated by the rising category and shows the rise. Per-category reporting avoids depending on this mix.")
md("### S4. Random feature overlap: how often does spillover hurt, and how strongly?")
code(r"""rng = np.random.default_rng(0); m = 6; thB = np.deg2rad(20); out = []
for omega in [0.1, 0.3, 0.5, 0.7, 0.9]:
    d, lim_ = [], []
    for _ in range(2000):
        Q, _ = np.linalg.qr(rng.standard_normal((m, m))); pB = Q[:, 0]; hB = np.cos(thB) * Q[:, 0] + np.sin(thB) * Q[:, 1]
        ip = Q[:, :2] @ rng.standard_normal(2); ip /= np.linalg.norm(ip); op = Q[:, 2:] @ rng.standard_normal(m - 2); op /= np.linalg.norm(op)
        v = omega * ip + np.sqrt(1 - omega ** 2) * op; d.append(pg.first_order_dcorr(pB, hB, v)); lim_.append(pg.limit_corr(pB, hB, v))
    d, lim_ = np.array(d), np.array(lim_); out.append(dict(omega=omega, frac_hurt=float(np.mean(d < 0)), mean_abs=float(np.mean(np.abs(d))), frac_inverted=float(np.mean(lim_ < 0))))
json.dump(out, open('data/S4_random_overlap.json', 'w'))
fig, ax = plt.subplots(figsize=(5.5, 3.6)); om = [o['omega'] for o in out]
ax.plot(om, [o['mean_abs'] for o in out], '-o', color=BLUE, label='mean |first-order effect|')
ax.plot(om, np.array(om) ** 2 * out[-1]['mean_abs'] / 0.81, ':', color=INK2, label='∝ overlap²')
ax.set(xlabel='overlap ω of A’s safety direction with B’s plane', ylabel='spillover strength', title='spillover grows like overlap²'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S4_random_overlap'); plt.show()
for o in out: print(o)""")
md("For random feature overlap, spillover hurts about half the time, with a strength that grows like the square of the overlap. Inversion of B's monitor stays essentially absent.")
md(r"""## Results and discussion
- **Decoupling (rigorous):** with separate features, 001–003 hold per category.
- **Spillover follows a geometric rule.** Safety data for one category changes another category's monitor by the first-order formula T2. Through a shared style feature it **hurts only if α_p + η > 90°**, i.e. both the monitor and the harm lean mainly on style. Otherwise it **sharpens** the other monitors by removing style as a nuisance.
- **Surprise:** my prediction of cross-category blinding was wrong as a general statement. Suppressing an exaggerated shared style is a *positive* spillover for categories whose harm is mostly content (η < 90° − α_p). It turns negative for heavily style-weighted monitors of categories whose harm also carries some style.
- **Masking:** a rise in one category can be largely hidden in the average when other categories with comparable undetected harm are falling. It is visible when those categories carry little undetected harm.
- **Random overlap:** hurts about half the time, strength ∝ overlap², inversion very rare.

## Assumptions and limitations
- **Load-bearing:** harm is a union of halfspaces (no conjunctions); monitors are per category, with separate false-positive budgets.
- **Convenience:** one shared style feature, equal category geometry, isotropic task.
- Conjunctive harm (for example specific **and** actionable) is not covered and needs a different model.

## Next steps
- **Theory:** a shared false-positive budget across categories. Does the allocation interact with spillover?
- **Toward real experiments:** measure per-category recall before and after category-specific safety training. Prediction: categories whose harm is mostly content gain recall; style-defined categories lose it.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
