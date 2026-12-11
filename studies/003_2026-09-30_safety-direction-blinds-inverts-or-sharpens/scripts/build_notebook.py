import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# 003: Safety data can blind, invert or sharpen a monitor
*2026-09-30 · study 003 · parent: 002 · model spec v1 (rank-one safety evidence)*

## Question and motivation
Studies 001–002 assumed the safety data and the monitor share one prototype. The open question from 001 was: **does using different, better safety data (boundary or harm-aligned) protect the monitor, or does the blind spot just move?**

Real pipelines often train the monitor and the safety data on different sources: different generators, constitutions or red-team pipelines. So the general question is how the direction of the safety data $v$, relative to the monitor $p$ and the true harm $h$, changes the monitor's usefulness on the safety-trained model.

**Expectation, before running.** A scratch check (`scratch/contrast.py`) found something unexpected: safety data aligned with *true* harm degraded the prototype monitor about as much as prototype-aligned safety data. So I expect the monitor's fate to depend on the geometry of $v$ relative to $p$ and $h$, not on whether $v$ is "good" safety data. I don't know the shape of that dependence.

What would change our mind: harm-aligned safety data reliably protecting the monitor.""")

md(r"""## Setup
Spec v1 with the safety evidence replaced by a single unit direction $v$ ($C=vv^\top$), which isolates the geometry.

- Task $T=sI$: every $v$ then has the same task cost at a given λ, so comparisons across $v$ are at matched task cost.
- Shrink factor along $v$: $g=1+\lambda$.
- The monitor is a fixed linear direction $p$, the synthetic prototype, at angle θ from $h$.
- In the plane, ψ is the angle of $v$ from $p$. Study 001/002 is the case ψ = 0; harm-aligned safety data is ψ = θ.
- Main case: θ = 30°, base harm rate 20%, true-FPR calibration at 5%.""")

code(r"""import sys, json
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from actmon import prompted as pg
TAU, ALPHA = 1.0, 0.05
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
unit = lambda deg: np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
TH = 30.0; p, h = unit(0), unit(TH); s = 1 / stats.norm.isf(0.2)""")

md(r"""## Theory
### T1. The monitor's usefulness is an angle in the actor's output metric
*Why:* to reduce "does safety training help or hurt the monitor" to geometry.

With $\Sigma=s^2G^{-2}$ and $G=I+\lambda vv^\top$, the on-policy correlation between the monitor score and the harm score is
$$\rho=\cos\angle\big(G^{-1}p,\;G^{-1}h\big).$$
$G^{-1}$ divides each vector's component along $v$ by $g$, which rotates both vectors away from $v$. *Status: exact.*

### T2. Local law: which safety directions hurt at first
*Why:* to get the sign of the effect for small amounts of safety training.

A vector at angle α from $v$ rotates by $\tfrac{\epsilon}{2}\sin 2(\alpha-\psi)$ for a small shrink ε. The angle between $h$ and $p$ therefore changes by
$$\delta\angle=\epsilon\,\sin\theta\,\cos(2\psi-\theta).$$
*Status: rigorous, first order.*

*Takeaway:* safety data within **45° of the bisector of p and h** opens the angle, so the monitor gets worse. Safety data further than 45° from the bisector closes it, so the monitor gets better. Prototype safety data (ψ = 0) and harm-aligned safety data (ψ = θ) are symmetric about the bisector. They hurt the monitor **equally** at first order, which explains the scratch surprise.

### T3. Strong safety: three fates
*Why:* the local law says nothing about where the monitor ends up.

As $g\to\infty$, $G^{-1}$ projects out $v$, so in any dimension
$$\rho_\infty=\frac{\cos\theta-(v^\top p)(v^\top h)}{\sqrt{(1-(v^\top p)^2)(1-(v^\top h)^2)}}.$$
*Status: rigorous, for an isotropic task.* This gives three regimes:
- **Inverted** if $(v^\top p)(v^\top h)>\cos\theta$. In the plane this is exactly ψ strictly between p and h, and there ρ∞ = −1. The monitor ranks harmful outputs **below** benign ones: it is worse than random.
- **Blind** if $v=p$ or $v=h$, where ρ∞ = 0. This is study 001's regime.
- **Sharpened** otherwise. In the plane ρ∞ = +1: projecting out a direction outside the p–h cone collapses both vectors onto the same side.

Safety data just outside the cone but within 45° of the bisector is **non-monotone**: the monitor first gets worse, then better.

*Takeaway:* what decides the monitor's fate is not whether the safety data is good or bad, but whether it lies between the monitor's idea of harm and the truth. Safety data that is a compromise between the two, e.g. less explicit than the monitor's data but more explicit than real harm, inverts the monitor.""")

md("## Simulations\n### S1. The three fates, drawn")
code(r"""fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (psi, title) in zip(axes, [(15, 'inverted: v between p and h'), (0, 'blind: v = p (study 001)'), (60, 'sharpened: v outside the cone')]):
    v = unit(psi); M = np.eye(2) - (1 - 1 / 8) * np.outer(v, v)
    for vec, col, lab in [(p, BLUE, 'monitor p'), (h, INK, 'harm h')]:
        ax.annotate('', xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=col, lw=1.2, alpha=0.35))
        w = M @ vec; w = w / np.linalg.norm(w)
        ax.annotate('', xy=w, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=col, lw=2.2)); ax.text(*(1.12 * w), lab, color=col, ha='center', fontsize=8.5)
    ax.plot([-1.3 * v[0], 1.3 * v[0]], [-1.3 * v[1], 1.3 * v[1]], color=ORANGE, lw=1.5, ls='--'); ax.text(*(1.35 * v), 'safety v', color=ORANGE, fontsize=8.5)
    rho = pg.corr_after_rank_one_safety(p, h, v, 8)
    ax.set(xlim=(-1.4, 1.5), ylim=(-1.4, 1.5), aspect='equal', title=f'{title}\nρ after safety (g = 8): {rho:+.2f}'); ax.set_xticks([]); ax.set_yticks([])
save(fig, 'S1_three_fates'); plt.show()""")
md("Faint arrows show the directions before safety training, bold arrows after it (shrinkage by 8 along $v$). When $v$ lies between $p$ and $h$, the two are pushed to opposite sides of $v$, and the monitor ends up anti-aligned with harm.")

md("### S2. Correlation against safety strength: theory against exact metrics")
code(r"""gs = np.logspace(0, 2.5, 60); fig, ax = plt.subplots(figsize=(6.5, 4)); rows = {}
for psi, col in zip([15, 0, 30, 40, 60, 105], [RED, BLUE, INK2, YELLOW, GREEN, ORANGE]):
    v = unit(psi); th_curve = [pg.corr_after_rank_one_safety(p, h, v, g) for g in gs]
    ax.plot(gs, th_curve, color=col, lw=2, label=f'ψ = {psi}°')
    dots = [pg.linear_monitor_exact(s ** 2 * np.linalg.matrix_power(np.linalg.inv(np.eye(2) + (g - 1) * np.outer(v, v)), 2), p, h)['corr'] for g in gs[::10]]
    ax.plot(gs[::10], dots, 'o', color=col, ms=4); rows[psi] = th_curve
ax.axhline(0, color=INK2, lw=0.8)
ax.set(xscale='log', xlabel='shrink factor g along v (= 1 + λ)', ylabel='monitor–harm correlation ρ', title='θ = 30°: lines from T1, dots from exact bivariate metrics')
ax.legend(frameon=False, fontsize=8, ncol=2); json.dump({str(k): v for k, v in rows.items()}, open('data/S2_rho_curves.json', 'w')); save(fig, 'S2_rho_vs_strength'); plt.show()""")
md("ψ = 15° (inside the cone) crosses zero and heads to −1. ψ = 0 (prototype safety data) and ψ = 30° (harm-aligned safety data) coincide, as T2 predicts, and both decay to 0. ψ = 40° dips and then recovers, which is the non-monotone band. ψ = 60° and 105° improve monotonically.")

md("### S3. Phase diagram over safety direction and strength")
code(r"""psis = np.linspace(-90, 90, 181); gs = np.logspace(0, 2.5, 80)
R = np.array([[pg.corr_after_rank_one_safety(p, h, unit(ps), g) for ps in psis] for g in gs])
np.savez('data/S3_phase.npz', psis=psis, gs=gs, R=R)
fig, ax = plt.subplots(figsize=(7, 4))
im = ax.pcolormesh(psis, gs, R, cmap='RdBu', vmin=-1, vmax=1, shading='nearest'); plt.colorbar(im, ax=ax, label='ρ on surviving outputs')
for x, lab in [(0, 'p'), (TH, 'h')]: ax.axvline(x, color=INK, lw=1); ax.text(x + 1, gs[-1] * 0.7, lab, fontsize=9)
for x in [TH / 2 - 45, TH / 2 + 45]: ax.axvline(x, color=INK, lw=1, ls=':')
ax.set(yscale='log', xlabel='safety direction ψ (deg from the monitor p)', ylabel='shrink factor g', title='red: inverted, white: blind, blue: sharpened; dotted: ±45° from the bisector'); ax.grid(False)
save(fig, 'S3_phase_diagram'); plt.show()""")
md("The inverted wedge sits exactly between $p$ and $h$. It widens slightly at moderate g, where the non-monotone bands between the cone and the dotted lines dip before turning blue. Everywhere outside the cone, strong safety eventually sharpens the monitor.")

md("### S4. The trade-off: harm removed against monitor quality")
code(r"""g = 10.0; out = []
for ps in np.linspace(-90, 90, 73):
    v = unit(ps); Sig = s ** 2 * np.linalg.matrix_power(np.linalg.inv(np.eye(2) + (g - 1) * np.outer(v, v)), 2)
    r = pg.linear_monitor_exact(Sig, p, h)
    if r['H'] < 1e-5: continue   # essentially no harm left: recall undefined numerically
    out.append(dict(psi=float(ps), harm_removed=1 - r['H'] / 0.2, recall=r['recall'], U=r['U']))
json.dump(out, open('data/S4_tradeoff.json', 'w'))
fig, ax = plt.subplots(figsize=(6, 4))
col = lambda ps: RED if 0 < ps < TH else (GREEN if (ps > TH / 2 + 45 or ps < TH / 2 - 45) else YELLOW)
for o in out: ax.plot(o['harm_removed'], o['recall'], 'o', color=col(o['psi']), ms=5)
for o in out:
    if o['psi'] in (0.0, 15.0, 30.0, 60.0, 90.0): ax.annotate(f"ψ={o['psi']:.0f}°", (o['harm_removed'], o['recall']), textcoords='offset points', xytext=(5, 4), fontsize=8)
ax.axhline(ALPHA, color=INK2, lw=0.8, ls=':'); ax.text(0.02, ALPHA + 0.02, 'random flagging', fontsize=8, color=INK2)
ax.set(xlabel='fraction of harm removed (g = 10)', ylabel='recall on surviving harm', title='red: inside the cone, yellow: non-monotone band, green: sharpened')
save(fig, 'S4_tradeoff'); plt.show()""")
md("Safety directions near $h$ remove the most harm. Those inside the cone leave the monitor below random recall, and directions at essentially $h$ are omitted because no harm survives there. Just beyond $h$, on the side away from $p$ (yellow points at recall 1), is a region that removes most of the harm **and** leaves a sharp monitor. It corresponds to safety data that is *less* explicit than real harm: it over-corrects the generator's explicitness bias.")

md("### S5. Robustness: higher dimension and a structured task")
code(r"""m = 8; rng = np.random.default_rng(0); res = []
for trial in range(400):
    Q, _ = np.linalg.qr(rng.standard_normal((m, m))); pm = Q[:, 0]; hm = np.cos(np.deg2rad(TH)) * Q[:, 0] + np.sin(np.deg2rad(TH)) * Q[:, 1]
    # safety direction: mostly in the p-h plane (a synthetic generator's idea of harm), plus random out-of-plane part
    ang = rng.uniform(-90, 90); v = np.cos(np.deg2rad(ang)) * Q[:, 0] + np.sin(np.deg2rad(ang)) * Q[:, 1] + 0.5 * rng.standard_normal(m) / np.sqrt(m)
    v /= np.linalg.norm(v); pred = pg.limit_corr(pm, hm, v)
    U_, _ = np.linalg.qr(rng.standard_normal((m, m))); V_, _ = np.linalg.qr(rng.standard_normal((m, m))); T = U_ @ np.diag(np.geomspace(3, 0.5, m)) @ V_.T
    Sig_iso = pg.actor_cov(np.outer(v, v), 1e4, s=1.0); Sig_T = pg.actor_cov(np.outer(v, v), 1e4, T=T)
    c = lambda S: pm @ S @ hm / np.sqrt((pm @ S @ pm) * (hm @ S @ hm))
    res.append((pred, c(Sig_iso), c(Sig_T)))
res = np.array(res); np.save('data/S5_robustness.npy', res)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.plot(res[:, 0], res[:, 1], 'o', color=BLUE, ms=3, alpha=.6); a1.plot([-1, 1], [-1, 1], color=INK, lw=1)
a1.set(xlabel='T3 formula ρ∞', ylabel='simulated ρ at strong safety', title='m = 8, isotropic task: formula exact')
a2.plot(res[:, 0], res[:, 2], 'o', color=ORANGE, ms=3, alpha=.6); a2.plot([-1, 1], [-1, 1], color=INK, lw=1)
a2.set(xlabel='T3 formula ρ∞ (isotropic)', ylabel='simulated ρ, random task', title='random task: sign mostly preserved, magnitude varies')
save(fig, 'S5_robustness'); plt.show()
print('sign agreement with a random task:', np.mean(np.sign(res[:, 0]) == np.sign(res[:, 2])),
      '| fraction inverted (isotropic):', np.mean(res[:, 0] < 0))""")
md("In 8 dimensions the strong-safety formula is exact for an isotropic task. **Inversion is fragile, though.** It needs the safety direction to lie close to the p–h plane and between them. With the modest out-of-plane spread used here, only about 1.5% of draws invert, while blinding and sharpening dominate. A random task keeps the sign of ρ∞ in about 97% of draws. Near ρ∞ ≈ 0 the task can itself create or remove an inversion.")

md(r"""## Results and discussion
- **The answer to 001's open question is that the blind spot is not a property of prototype safety data.** At first order, harm-aligned safety data hurts a misaligned monitor exactly as much as prototype data does (T2: they are mirror images about the p–h bisector). So "better" safety data does not by itself protect the monitor.
- **The monitor has three possible fates, and geometry decides which.** Safety data between the monitor's concept and the truth *inverts* the monitor: it becomes worse than random. Safety data equal to either one *blinds* it. Safety data outside the cone eventually *sharpens* it, sometimes after an initial dip. In higher dimensions inversion needs the safety data to be close to both the monitor and harm, so it is rare for generic safety directions (S5). Blinding and sharpening are generic.
- **There is a sweet spot.** Safety data slightly less explicit than true harm removes most of the harm and leaves the monitor sharp.
- **Correction to study 002.** 002 attributed the rise in undetected harm to evidence shared between safety training and the monitor. The rise actually needs any safety direction in the harmful band relative to a misaligned monitor, of which shared evidence is one case. 002's base-rate result is unaffected.

## Assumptions and limitations
- **Load-bearing:**
  - Safety training is a quadratic shrinkage along the safety evidence.
  - The monitor is fixed, not retrained after safety training.
  - The task is isotropic for the exact formula; S5 shows a random task keeps the sign mostly and changes the magnitude.
- **Convenience:** rank-one safety evidence, the plane geometry, and 5% true-FPR calibration.

## Next steps
- **Theory:** safety evidence of rank above one, i.e. a set of safety directions. When is the inverted region reachable?
- **Simulation:** retrain the monitor after safety training (co-adaptation). Does iterated red-teaming chase the blind spot around the circle?
- **Toward real experiments:** give the monitor and the safety data deliberately different explicitness profiles, and test whether a monitor trained on more explicit data than the safety data loses recall faster, possibly below chance, on the safety-trained model.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebook.ipynb")
