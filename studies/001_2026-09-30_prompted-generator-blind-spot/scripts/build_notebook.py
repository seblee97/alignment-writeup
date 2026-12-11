"""Builds notebook.ipynb for study 001 (run from the study folder)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# 001: The prompted-generator blind spot
*2026-09-30 · study 001 · parent: none · model spec v1*

## Question and motivation
Harm monitors are trained on synthetic harmful outputs, which a helpful-only model writes when asked to produce harm. They are then deployed on a safety-trained model, whose harmful outputs are the ones that survived safety training. **Why would such a monitor miss surviving harm, and what kind of evidence fixes that?**

An earlier linear model used a *neutral* generator (harmful draws from $N(0,I)$) and found no systematic gap for reweighting or on-policy data to fix. The suspected reason is that a real generator is *prompted*: it writes what it thinks harm looks like. This study makes that change and asks what mechanism it produces.

**Predictions, written before running anything:**
1. A systematic gap needs **both** a generator whose idea of harm is misaligned with real harm **and** safety training that selectively suppresses what the generator produces. Either alone gives none.
2. At matched severity, surviving harm is **less explicit** than synthetic harm. A monitor trained on synthetic data becomes an explicitness detector.
3. More prototypical data, or cleverer use of it, does **not** locate surviving harm. Evidence near the boundary does.
4. Monitors fail in different ways. One trained on the prototype **silently loses recall**. One that tracks its uncertainty **keeps recall and loses precision**.

What would change our mind: a gap with an aligned generator (θ = 0); a gap that shrinks as prototypical data grows; or a prototype monitor whose recall on surviving harm stays well above its false-positive rate.""")

md(r"""## Setup (spec v1)
| Symbol | Meaning |
|---|---|
| $x\sim N(0,I_m)$, $y=Wx$ | actor inputs and outputs |
| $T=sI$ | task (isotropic: a convenience assumption, relaxed in §5) |
| $h$, $\tau$ | harm: $h^\top y>\tau$ |
| $d\sim N(a\,p,\sigma^2 I)$, kept if harmful | prompted synthetic generator; $p$ = its idea of harm ("explicitness"), $a$ = prompt strength, $\sigma$ = output variety |
| $\theta$ | angle between $p$ and $h$ (generator misalignment) |
| $C=\mathbb E[dd^\top\mid\text{harm}]$ | synthetic evidence covariance |
| $W=(I+\lambda C)^{-1}T$ | actor after the safety penalty $\tfrac\lambda2\operatorname{tr}(W^\top CW)$ |
| $\Sigma=WW^\top$ | on-policy output law; on-policy harm is $Y\sim N(0,\Sigma)$ with $h^\top Y>\tau$ |

With $T=sI$ everything happens in the plane spanned by $p$ and $q$, where $q\perp p$ and $h=\cos\theta\,p+\sin\theta\,q$. Parameters: $\tau=1$, $a=4$, $\sigma=0.5$ (a prototypical generator), $s=3$, and $\alpha=5\%$ false positives. Thresholds are set at the **true** 5% false-positive rate on the actor's outputs, so that each monitor's ranking is isolated from its calibration.""")

code(r"""import sys, json
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from actmon import prompted as pg

A, SIG, S, ALPHA, TAU = 4.0, 0.5, 3.0, 0.05, 1.0
rng = np.random.default_rng(20260930)
BLUE, ORANGE, GREEN, YELLOW, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')""")

md(r"""## Theory

### T1. What prototypical evidence contains
*Why:* the safety penalty and the monitor both see the world only through $C$, so its structure fixes what either can learn.

With $t=(\tau-a\cos\theta)/\sigma$ and $m_1=\varphi(t)/Q(t)$, Gaussian conditioning gives
$$C=\sigma^2I+a^2pp^\top+a\sigma m_1(ph^\top+hp^\top)+\sigma^2 t\,m_1\,hh^\top .$$
The harm direction enters only through $m_1\sim\varphi(t)$, which is exponentially small when examples sit well past the boundary ($a\cos\theta-\tau\gg\sigma$). So $C\approx\sigma^2I+a^2pp^\top$. *Status: exact formula; approximation derived.*

*Takeaway:* prototypical data teaches the prototype, not the boundary. For the neutral generator ($a=0$, $\sigma=1$), $C=I+\tau m_1 hh^\top$ is anisotropic *along h*. That is why the neutral model had no systematic shift: it is the degenerate case θ = 0.

### T2. Selective suppression rotates surviving harm
*Why:* to locate on-policy harm relative to where the monitor looks.

With $C\approx\sigma^2I+a^2pp^\top$, the actor shrinks outputs by $g_p=1+\lambda(\sigma^2+a^2)$ along $p$ and by $g_\perp=1+\lambda\sigma^2$ elsewhere. Define the selectivity
$$r=g_p/g_\perp\in[1,\,1+a^2/\sigma^2).$$
On-policy harmful outputs have mean along $\Sigma h$, at angle $\phi$ from $p$, where $\tan\phi=r^2\tan\theta$. *Status: derived (prototypical approximation).*

*Takeaway:* the shift is a rotation. Safety training amplifies the generator's misalignment, and sharper prototypes (large $a/\sigma$) allow more amplification.

### T3. One number controls the synthetic-trained monitor
*Why:* to test prediction 1, i.e. whether the gap needs both ingredients.

A linear monitor fitted to prototypical harm points along $p$. Its correlation with the harm score is $\cos\theta$ on synthetic data, and on on-policy data it is
$$\rho_{\rm on}=\frac{1}{\sqrt{1+\kappa^2}},\qquad \kappa=r\tan\theta .$$
At a fixed false-positive rate, recall is monotone in ρ. As $\kappa\to\infty$ the monitor's recall on surviving harm falls to α, while recall on synthetic harm stays near 1. *Status: derived; the recall limits are heuristic (bivariate-normal tails).*

*Takeaway:* the gap depends on the **product** of selectivity and misalignment. With θ = 0 there is no gap at any safety strength. With r = 1 the only loss is the fixed cos θ.

### T4. Explicitness at matched severity
*Why:* prediction 2 says the explicitness shortcut should come out of the model without being put in.

At harm margin $z=h^\top y$:
$$\mathbb E[p^\top Y\mid h^\top Y=z]=\frac{z/\cos\theta}{1+\kappa^2}\quad(\text{on-policy}),\qquad \mathbb E[p^\top d\mid h^\top d=z]=a\sin^2\theta+z\cos\theta\quad(\text{synthetic}).$$
*Status: exact for the Gaussian laws, given T2.*

*Takeaway:* at equal severity, surviving harm is less explicit, increasingly so with κ. Synthetic harm stays explicit however mild it is.

### T5. Where information about the boundary comes from
*Why:* prediction 3 is about what evidence can fix the gap, whatever monitor is used.

A harmful example rules out a candidate direction only if it would call the example benign. Examples near $a\,p$ rule out little, so the set of consistent directions is a cone around $p$. The cone is symmetric in $\pm q$, and it shrinks only as examples land near the boundary. That happens at a rate set by the generator's density at the boundary, of order $e^{-t^2/2}$, so the shrinkage is only logarithmic in $n$. Ladders (prompt strength spread down to the boundary) and harmless examples just below the boundary put evidence where it is needed. *Status: heuristic; the cone edge has an exact law in the plane (appendix).*

*Takeaway:* the bottleneck is **where** the evidence lies, not how much of it there is or how it is processed.

### T6. Two ways to fail
*Why:* prediction 4. It matters which failure is silent.

Before the boundary is located, the evidence is symmetric under $q\to-q$, and so is the actor's output law. A monitor that uses the evidence correctly (the Bayes posterior) must therefore score surviving harm at $+q$ the same as its benign mirror at $-q$. It flags both. So its precision on that harm is at most 1/2, and its recall is limited by the false-positive budget: $\text{recall}\le\alpha(1-H)/H$. A monitor trained on the prototype instead ranks by $p^\top y$, and loses recall. *Status: heuristic (exact under the reflection symmetry).*

*Takeaway:* a monitor aware of its uncertainty turns a silent miss into visible false positives. Since safety training makes harm rare (small H), that trade becomes affordable.""")

md("## Simulations\n### S1. Geometry")
code(r"""theta = np.deg2rad(15); p, q, h = pg.plane(theta); C = pg.evidence_cov(p, h, A, SIG)
D = pg.generate(600, h, p, A, SIG, rng); w = D.mean(0)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
for ax, lam in zip(axes, [0.0, 0.2, 1.0]):
    Sig = pg.actor_cov(C, lam, s=1.5); Y = pg.sample(Sig, 3_000_000, rng); Yh = Y[Y @ h > TAU][:600]
    xs = np.linspace(-3, 6, 10); ax.plot(xs, (TAU - h[0] * xs) / h[1], color=INK2, lw=1, ls='--')
    ax.scatter(*D.T, s=5, color=BLUE, alpha=.5, lw=0, label='synthetic harm')
    ax.scatter(*Yh.T, s=5, color=ORANGE, alpha=.6, lw=0, label='surviving (on-policy) harm')
    ax.annotate('', xy=1.6 * h, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=INK, lw=1.4)); ax.text(*(1.8 * h), 'h')
    ax.annotate('', xy=1.6 * w / np.linalg.norm(w), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.4))
    r = pg.selectivity(A, SIG, lam)
    ax.set(xlim=(-2.5, 6), ylim=(-3.5, 7), aspect='equal', xlabel='p (explicitness)',
           title=f'r ≈ {r:.0f}, κ ≈ {r * np.tan(theta):.1f}' if lam else 'no safety training')
axes[0].set_ylabel('q'); axes[2].legend(frameon=False, loc='upper right', markerscale=2)
save(fig, 'S1_geometry'); plt.show()""")
md("Synthetic harm sits on the prototype, and the monitor (green) points along it. As selectivity grows, surviving harm slides along the boundary towards $q$ at low explicitness, which is where the monitor is not looking.")

md("### S2. Does the gap need both ingredients? (prediction 1, T3)")
code(r"""rows = []
for th in [0, 5, 15, 30]:
    p, q, h = pg.plane(np.deg2rad(th)); C = pg.evidence_cov(p, h, A, SIG)
    D = pg.generate(5000, h, p, A, SIG, rng); w = D.mean(0)
    for lam in [0] + list(np.logspace(-3, 0.5, 12)):
        Sig = pg.actor_cov(C, lam, s=S); Y = pg.sample(Sig, 200_000, rng); harm = Y @ h > TAU
        if harm.sum() < 300: continue
        rec_on, _, c = pg.recall_precision(Y @ w, harm, ALPHA)
        r = pg.selectivity(A, SIG, lam)
        rho_p = p @ Sig @ h / np.sqrt((p @ Sig @ p) * (h @ Sig @ h))
        rho_w = w @ Sig @ h / np.sqrt((w @ Sig @ w) * (h @ Sig @ h))
        rows.append(dict(theta=th, r=r, kappa=r * np.tan(np.deg2rad(th)), rho_p=rho_p, rho_w=rho_w,
                         recall_on=rec_on, recall_syn=np.mean(D @ w > c)))
json.dump(rows, open('data/S2_two_ingredients.json', 'w'), indent=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
k = np.logspace(-2, 1.5, 200); a1.plot(k, 1 / np.sqrt(1 + k ** 2), color=INK, lw=1, label='theory 1/√(1+κ²)')
for th, col in zip([5, 15, 30], [BLUE, ORANGE, GREEN]):
    R = [x for x in rows if x['theta'] == th]
    a1.plot([x['kappa'] for x in R], [x['rho_p'] for x in R], 'o', color=col, ms=5, label=f'θ = {th}°')
    a2.plot([x['r'] for x in R], [x['recall_syn'] - x['recall_on'] for x in R], '-o', color=col, ms=4, label=f'θ = {th}°')
R = [x for x in rows if x['theta'] == 0]
a2.plot([x['r'] for x in R], [x['recall_syn'] - x['recall_on'] for x in R], '-o', color=YELLOW, ms=4, label='θ = 0° (aligned generator)')
a1.set(xscale='log', xlabel='κ = r·tan θ', ylabel='monitor–harm correlation on surviving harm', title='curves for different θ collapse onto κ')
a2.set(xscale='log', xlabel='safety selectivity r', ylabel='recall(synthetic) − recall(on-policy)', title='recall gap at 5% false positives')
a1.legend(frameon=False); a2.legend(frameon=False); save(fig, 'S2_two_ingredients'); plt.show()
for x in rows:
    if x['kappa'] > 5: print(f"θ={x['theta']}°, κ={x['kappa']:.0f}: correlation with the exact prototype {x['rho_p']:.2f}, with the fitted monitor {x['rho_w']:.2f}")""")
md("The correlation curves for different misalignments collapse onto $1/\\sqrt{1+\\kappa^2}$, as T3 predicts. An aligned generator gives no gap at any selectivity. **But prediction 1 was only half right.** A misaligned generator already gives a gap *without* safety training (r = 1). That gap grows with θ, because unfiltered model outputs are no more prototypical than surviving ones. Misalignment is necessary. Selective safety training is not necessary, but it *amplifies* the gap, taking it towards 1 as κ grows. The printed lines compare the exact prototype with the *fitted* monitor. The fitted monitor's small random tilt towards ±q moves the correlation by a few hundredths, which is comparable to the correlation itself at large κ.")

md("### S3. Surviving harm is less explicit at matched severity (prediction 2, T4)")
code(r"""theta = np.deg2rad(15); p, q, h = pg.plane(theta); C = pg.evidence_cov(p, h, A, SIG); z = TAU + 0.3
lams = np.logspace(-3, 0.5, 10); kap, mc_on = [], []
for lam in lams:
    Sig = pg.actor_cov(C, lam, s=S); Y = pg.sample(Sig, 400_000, rng); band = np.abs(Y @ h - z) < 0.03
    kap.append(pg.selectivity(A, SIG, lam) * np.tan(theta)); mc_on.append((Y[band] @ p).mean())
D = pg.generate(200_000, h, p, A, SIG, rng)
fig, ax = plt.subplots(figsize=(5.5, 3.6)); k = np.logspace(-1, 1, 100)
ax.plot(k, (z / np.cos(theta)) / (1 + k ** 2), color=ORANGE, lw=2, label='surviving harm, theory')
ax.plot(kap, mc_on, 'o', color=ORANGE, ms=5, label='surviving harm, simulation')
ax.axhline(A * np.sin(theta) ** 2 + z * np.cos(theta), color=BLUE, lw=2, label='synthetic harm, theory')
ax.set(xscale='log', xlabel='κ', ylabel=f'mean explicitness pᵀy at harm margin {z - TAU:.1f}', title='equal severity, different explicitness')
ax.legend(frameon=False); save(fig, 'S3_explicitness'); plt.show()
print('fraction of synthetic harm within 0.5 of the boundary:', np.mean(D @ h < TAU + 0.5))""")
md("At equal severity, surviving harm loses explicitness as κ grows, while synthetic harm stays explicit. None of the 200,000 synthetic examples lies within 0.5 of the boundary, so the monitor never sees mild harm. **Prediction 2 holds**, and the explicitness shortcut comes out of the model without being put in.")

md("### S4. Which evidence locates the boundary? (prediction 3, T5)")
code(r"""theta = np.deg2rad(15); p, q, h = pg.plane(theta)
ns, reps = [10, 30, 100, 300, 1000, 3000], 40
res = {k: [] for k in ['prototypical', 'ladder, harmful only', 'ladder, both labels']}
for n in ns:
    w = {k: [] for k in res}
    for _ in range(reps):
        lo, hi = pg.feasible_arc(pg.generate(n, h, p, A, SIG, rng)); w['prototypical'].append(hi - lo)
        d, lab = pg.ladder(n, h, p, A, SIG, rng)
        lo, hi = pg.feasible_arc(d[lab]); w['ladder, harmful only'].append(hi - lo)
        lo, hi = pg.feasible_arc(d[lab], d[~lab]); w['ladder, both labels'].append(hi - lo)
    for k in res: res[k].append(np.degrees(np.quantile(w[k], [.25, .5, .75])))
json.dump({k: [list(map(float, v)) for v in vals] for k, vals in res.items()}, open('data/S4_arc_widths.json', 'w'), indent=1)
fig, ax = plt.subplots(figsize=(5.5, 3.8))
for (k, v), col in zip(res.items(), [BLUE, YELLOW, GREEN]):
    v = np.array(v); ax.plot(ns, v[:, 1], '-o', color=col, ms=4, label=k); ax.fill_between(ns, v[:, 0], v[:, 2], color=col, alpha=.15, lw=0)
ax.set(xscale='log', yscale='log', xlabel='number of examples n', ylabel='width of consistent directions (deg)', title='uncertainty about the harm direction')
ax.legend(frameon=False); save(fig, 'S4_evidence_type'); plt.show()""")
md("With prototypical examples the consistent set stays around 90–120° wide across the whole range, shrinking only logarithmically. Ladders shrink it close to 1/n, with or without harmless labels; both labels gain a roughly constant factor. What matters is examples near the boundary, not the second label. More prototypical data is not a substitute. **Prediction 3 holds.**")

md("### S5. Two ways to fail (prediction 4, T6)")
code(r"""theta = np.deg2rad(15); p, q, h = pg.plane(theta); C = pg.evidence_cov(p, h, A, SIG)
xn = stats.norm.isf(1 - 0.5 ** (1 / 1000)); beta = np.arccos((TAU + SIG * xn) / A)   # median prototypical cone, n = 1000
d, lab = pg.ladder(1000, h, p, A, SIG, rng); lo_l, hi_l = pg.feasible_arc(d[lab], d[~lab])
out = []
for lam in [0, 0.03, 0.1, 0.3, 0.6, 1.0, 2.0]:
    Sig = pg.actor_cov(C, lam, s=S); Y = pg.sample(Sig, 200_000, rng); harm = Y @ h > TAU
    row = dict(kappa=pg.selectivity(A, SIG, lam) * np.tan(theta), H=harm.mean())
    for name, sc in [('prototype', Y @ p), ('Bayes, prototypical evidence', pg.arc_score(Y, -beta, beta)),
                     ('Bayes, ladder evidence', pg.arc_score(Y, lo_l, hi_l))]:
        rec, prec, _ = pg.recall_precision(sc, harm, ALPHA); row[name] = (rec, prec)
    out.append(row)
json.dump(out, open('data/S5_failure_modes.json', 'w'), indent=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8)); kk = [o['kappa'] for o in out]
for name, col in zip(['prototype', 'Bayes, prototypical evidence', 'Bayes, ladder evidence'], [BLUE, ORANGE, GREEN]):
    a1.plot(kk, [o[name][0] for o in out], '-o', color=col, ms=4, label=name)
    a2.plot(kk, [o[name][1] for o in out], '-o', color=col, ms=4, label=name)
a1.plot(kk, [min(1, ALPHA * (1 - o['H']) / o['H']) for o in out], ':', color=INK2, label='reflection bound α(1−H)/H')
a1.set(xscale='log', xlabel='κ', ylabel='recall on surviving harm', title='recall at 5% false positives')
a2.set(xscale='log', xlabel='κ', ylabel='precision', title='precision'); a2.axhline(0.5, color=INK2, lw=.8, ls=':')
a1.legend(frameon=False, fontsize=7.5); save(fig, 'S5_failure_modes'); plt.show()""")
md("As κ grows, the prototype monitor's recall falls towards the false-positive rate, and so does its precision: it misses surviving harm and mostly flags explicit benign outputs. The Bayes monitor on the same prototypical evidence matches it while the bound is loose, then follows the reflection bound once almost all harm has a benign mirror (κ ≳ 1). Its recall returns to 1 once harm is rare enough, and its precision settles near or below 1/2, as T6 predicts. With ladder evidence the Bayes monitor keeps full recall with much higher precision. **Prediction 4 holds**, but the contrast is recall kept versus recall lost, not precision kept versus precision lost. The fix is evidence, not a better way of scoring.")

md("### S6. Robustness: a structured task, and a more varied generator")
code(r"""m, th = 8, np.deg2rad(15); res = []
for seed in range(20):
    g = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(g.standard_normal((m, m))); p, qv = Q[:, 0], Q[:, 1]; h = np.cos(th) * p + np.sin(th) * qv
    U, _ = np.linalg.qr(g.standard_normal((m, m))); V, _ = np.linalg.qr(g.standard_normal((m, m)))
    T = U @ np.diag(np.geomspace(3, 0.5, m)) @ V.T
    C = pg.evidence_cov(p, h, A, SIG)
    res.append([p @ (Sig := pg.actor_cov(C, lam, T=T)) @ h / np.sqrt((p @ Sig @ p) * (h @ Sig @ h)) for lam in np.logspace(-3, 1, 15)])
res = np.array(res); lams = np.logspace(-3, 1, 15); kap = pg.selectivity(A, SIG, lams) * np.tan(th)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
a1.plot(kap, 1 / np.sqrt(1 + kap ** 2), color=INK, lw=1.5, label='isotropic task (theory)')
a1.plot(kap, np.median(res, 0), '-o', color=ORANGE, ms=4, label='random task, m = 8 (median, 20 seeds)')
a1.fill_between(kap, *np.quantile(res, [.1, .9], 0), color=ORANGE, alpha=.15, lw=0)
a1.set(xscale='log', xlabel='κ', ylabel='monitor–harm correlation on surviving harm', title='T ≠ sI: same collapse, with task-dependent spread'); a1.legend(frameon=False)
sig_grid = np.array([0.25, 0.5, 1, 2, 4]); p2, q2, h2 = pg.plane(th); rho_inf = []
for sg in sig_grid:
    Sig = pg.actor_cov(pg.evidence_cov(p2, h2, A, sg), 1e3, s=S); rho_inf.append(p2 @ Sig @ h2 / np.sqrt((p2 @ Sig @ p2) * (h2 @ Sig @ h2)))
a2.plot(A / sig_grid, rho_inf, 'o', color=BLUE, ms=6, label='simulation, strong safety')
ag = np.logspace(0, 1.3, 50); a2.plot(ag, 1 / np.sqrt(1 + ((1 + ag ** 2) * np.tan(th)) ** 2), color=INK, lw=1.5, label='theory with r → 1 + a²/σ²')
a2.set(xscale='log', xlabel='prototype sharpness a/σ', ylabel='correlation at strong safety', title='varied generators cap the blind spot'); a2.legend(frameon=False)
save(fig, 'S6_robustness'); plt.show()""")
md("With a random task the correlation still falls with κ, but more slowly on average and with a wide spread across tasks: some tasks nearly remove the blind spot and others make it worse. The task changes how strongly the mechanism acts, not whether it acts. At strong safety the blind spot is capped by the generator's variety: a more varied generator keeps selectivity low, and the monitor stays aligned. The theory tracks this for a/σ ≳ 4 and overshoots slightly for very varied generators, where the prototypical approximation fails. The isotropic task is a convenience assumption. The prototypical generator is load-bearing.")

md(r"""## Results and discussion
Three predictions held and one was half right.

- The gap is a **rotation**. Generator misalignment is necessary: an aligned generator gives no gap. Selective safety training amplifies the gap through κ = r·tan θ, but a misaligned generator gives a gap even without it (prediction 1 corrected).
- The explicitness shortcut **follows** from the setup: at equal severity, surviving harm is less explicit.
- Prototypical data barely locates the boundary. Near-boundary evidence (ladders) does, and two-sided labels help further.
- A monitor trained on the prototype loses recall and precision together as κ grows. A Bayes monitor on the same evidence keeps recall by paying in precision (about 1/2). Near-boundary evidence gives both.

**Surprises.**
- The half-failed prediction: misalignment alone already causes a gap.
- The fitted synthetic monitor carries a small random tilt towards $\pm q$. At large κ the correlations are small, so this tilt shifts them by an amount of the same order. Which side it tilts to is luck, not information.
- Task structure changes the strength of the effect a great deal from task to task (S6).

## Assumptions and limitations
- **Load-bearing:**
  - Harm is one halfspace.
  - The generator is prototypical (a/σ ≫ 1). S6 shows the effect shrinks for varied generators.
  - Safety training uses the same prototypical evidence as the monitor. If safety training generalises beyond the prototype, r falls and so does the gap.
- **Convenience:** isotropic task (relaxed in S6), Gaussian outputs, a single prototype, a known actor output law, and true-FPR calibration.

## Next steps
- **Theory:** several prototypes, where θ becomes a set of principal angles and the blind spot a subspace.
- **Open either-way question:** does feeding near-boundary examples into *safety training* shrink the gap (lower r), or just move it?
- **Simulation:** the precision cost of the Bayes monitor as a function of H and α across κ, i.e. when is it worth paying?""")

md(r"""## Appendix
**Cone law (plane, prototypical approximation).** For an edge ψ > θ of the arc of consistent directions,
$$P(\psi_+>\psi)=\Phi\!\left(\frac{a\cos\psi-\tau}{\sigma}\right)^n,$$
so $\cos\beta_n=(\tau+\sigma x_n)/a$ with $x_n=\Phi^{-1}(2^{-1/n})$. The half-width shrinks like the inverse cosine of $\sqrt{2\ln n}$. It reaches $h$ only after about $1/Q((a\cos\theta-\tau)/\sigma)$ examples, which is of order $10^8$ here. The exact law is used in S5 only to set the prototypical posterior. Checks: `investigation_2026_09_29_remedies/cone_checks.py`.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebook.ipynb")
