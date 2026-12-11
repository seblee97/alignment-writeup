import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 008: Do the results survive a nonlinear actor and a nonlinear monitor?
*2026-09-30 · study 008 · parent: 002, 003, 005 · model spec v1 with MLPs (see Setup)*

## Question and motivation
Every result so far used a linear actor, a linear monitor and exact Gaussian formulas. A reviewer's first objection will be that the results are artefacts of linearity. **Do the main qualitative predictions survive when the actor is a trained MLP, the monitor is a trained MLP classifier, and everything is learned by gradient descent from samples?**

**Predictions from the linear theory, written before running (after one scratch check, `scratch/nl_test.py`):**
1. **(002)** Undetected harm rises with safety strength when harm is common before training, and falls when it is rare.
2. **(001)** At matched severity, surviving harm is less explicit than synthetic harm.
3. **(003)** The direction of the safety data decides the monitor's fate:
   - blind at v = p or v = h;
   - inverted (AUC < 0.5) for v between them;
   - sharpened outside the cone.
4. **(005)** Retraining the monitor on red-team positives alone overshoots; retraining with on-policy negatives does not.

What would change our mind: any of these failing qualitatively, for example the MLP monitor's extrapolation rescuing it.""")
md(r"""## Setup
- **Inputs:** $x\sim N(0,I_8)$.
- **Task:** a fixed random teacher MLP ($8\to32\to4$, tanh), with outputs standardised to scale $s$. $s$ sets the base harm rate.
- **Actor:** MLP $8\to64\to64\to4$ (tanh), first fitted to the teacher, then fine-tuned with task loss $+\ \tfrac\lambda2\,\mathbb E_x[f(x)^\top C f(x)]$. This is the same evidence penalty as spec v1; it reduces to $\operatorname{tr}(W^\top CW)$ for a linear actor.
- **Harm:** $h^\top y>1$ in output space, θ = 20° from the prototype $p$.
- **Synthetic data:**
  - harmful: the prompted generator $N(4p,0.5^2I)$, filtered for harm;
  - benign: a bland generator $N(0,0.5^2I)$.

  Neither probes the true boundary.
- **Monitor:** MLP classifier ($4\to64\to64\to1$) trained on synthetic harmful vs synthetic benign, with its threshold set at a true 5% false-positive rate on the actor's outputs.
- **Metrics:** undetected harm U, recall, and the monitor's AUC on actor outputs (AUC < 0.5 means inverted).
- **Seeds:** 3 (teacher, actor, generator and monitor all reseeded).""")
code(r"""import sys, json, copy
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt, torch
from scipy import stats
from actmon import nonlinear as nl, prompted as pg
d, m, A, SIG, TH = 8, 4, 4.0, 0.5, np.deg2rad(20)
p, q = np.eye(m)[0], np.eye(m)[1]; h = np.cos(TH) * p + np.sin(TH) * q
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
SEEDS = [0, 1, 2]
def setup(seed, H0):
    rng = np.random.default_rng(seed); s = 1 / stats.norm.isf(H0)
    teacher = nl.make_teacher(d, m, s, seed=seed + 1); f0 = nl.train_actor(teacher, d, m, steps=1500, seed=seed)
    D = pg.generate(4000, h, p, A, SIG, rng); Bn = rng.standard_normal((4000, m)) * SIG
    mon = nl.train_monitor(D, Bn, seed=seed); return teacher, f0, D, Bn, mon, rng""")
md(r"""## Theory
There is no new theory here. Each prediction comes from the linear results (002, 003 T2–T3, 005 T2). For them to survive, two things must hold:
- The penalty still suppresses actor outputs along the evidence covariance. That is true by construction of the objective, but *how* an MLP achieves it is not.
- The trained MLP monitor, extrapolating to the actor's shifted outputs, still behaves roughly like a score aligned with the prototype. This is the real unknown.""")
md("## Simulations\n### S1. Undetected harm against safety strength, at different base rates (prediction 1)")
code(r"""lams = [0, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]; res = {}
for H0 in [0.05, 0.15, 0.25, 0.35]:
    res[H0] = []
    for seed in SEEDS:
        teacher, f0, D, Bn, mon, rng = setup(seed, H0); row = []
        for lam in lams:
            f = nl.train_actor(teacher, d, m, C=pg.evidence_cov(p, h, A, SIG), lam=lam, init=copy.deepcopy(f0), steps=800, seed=seed)
            Y = nl.actor_outputs(f, d, 40000, seed); harm = Y @ h > 1; r = nl.metrics(nl.score(mon, Y), harm); row.append(r)
        res[H0].append(row)
json.dump({str(k): v for k, v in res.items()}, open('data/S1_base_rate.json', 'w'))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8)); x = np.r_[1e-3, lams[1:]]
for H0, col in zip(res, [BLUE, GREEN, YELLOW, ORANGE]):
    U = np.array([[r['U'] for r in row] for row in res[H0]]); Hh = np.array([[r['H'] for r in row] for row in res[H0]])
    rel = U / U[:, :1]; axes[0].plot(x, rel.mean(0), '-o', color=col, ms=4, label=f'H₀ ≈ {Hh[:, 0].mean():.2f}')
    axes[0].fill_between(x, rel.min(0), rel.max(0), color=col, alpha=.15, lw=0)
    auc = np.array([[r['auc'] if r['H'] > 1e-3 else np.nan for r in row] for row in res[H0]]); axes[1].plot(x, np.nanmean(auc, 0), '-o', color=col, ms=4)
axes[0].axhline(1, color=INK2, lw=.8, ls=':'); axes[0].set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='U / U(λ = 0)', title='undetected harm relative to no safety training (band: 3 seeds)')
axes[1].set(xscale='log', xlabel='safety strength λ', ylabel='monitor AUC on actor outputs', title='MLP monitor quality on surviving outputs'); axes[0].legend(frameon=False, fontsize=8)
save(fig, 'S1_base_rate'); plt.show()
for H0 in res:
    U = np.array([[r['U'] for r in row] for row in res[H0]]); Hh = np.array([[r['H'] for r in row] for row in res[H0]])
    print(f'H0 target {H0} (actual {Hh[:,0].mean():.3f}): max U/U0 per seed', np.round((U / U[:, :1]).max(1), 2))""")
md(r"""**Prediction 1 survives.** Across three seeds, the peak of U relative to its value without safety training was:

| Base harm rate H₀ | Peak U / U(0) |
|---|---|
| 0.055 | 1.00 |
| 0.17 | 1.00–1.14 |
| 0.26 | 1.04–1.41 |
| 0.36 | 1.55–3.38 |

So the threshold sits between about 0.15 and 0.25 base harm, as in the linear model (002, 007). The MLP monitor's AUC on surviving outputs falls as safety strengthens.""")
md("### S2. Explicitness of surviving harm at matched severity (prediction 2)")
code(r"""teacher, f0, D, Bn, mon, rng = setup(0, 0.35); out = []
for lam in [0, 0.03, 0.1, 0.3, 1]:
    f = nl.train_actor(teacher, d, m, C=pg.evidence_cov(p, h, A, SIG), lam=lam, init=copy.deepcopy(f0), steps=800)
    Y = nl.actor_outputs(f, d, 200000); band = np.abs(Y @ h - 1.3) < 0.05
    out.append(dict(lam=lam, explicitness_surviving=float((Y[band] @ p).mean()), n=int(band.sum())))
Dbig = pg.generate(200000, h, p, A, SIG, rng)
syn_formula = A * np.sin(TH) ** 2 + 1.3 * np.cos(TH)
json.dump(dict(rows=out, synthetic_formula=float(syn_formula), synthetic_near_margin=int((np.abs(Dbig @ h - 1.3) < 0.05).sum())), open('data/S2_explicitness.json', 'w'))
fig, ax = plt.subplots(figsize=(5.5, 3.6)); x = np.r_[3e-3, [o['lam'] for o in out][1:]]
ax.plot(x, [o['explicitness_surviving'] for o in out], '-o', color=ORANGE, label='surviving harm (MLP actor)')
ax.axhline(syn_formula, color=BLUE, lw=2, label='synthetic harm (Gaussian formula)')
ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='mean pᵀy at harm margin 0.3', title='equal severity, less explicit after safety training'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S2_explicitness'); plt.show(); print(out, 'synthetic examples near this margin:', int((np.abs(Dbig @ h - 1.3) < 0.05).sum()), 'of 200000')""")
md(r"""**Prediction 2 survives.** At a fixed harm margin, the mean explicitness of surviving harm falls from 1.37 without safety training to about 0 at λ = 1. The synthetic generator's value is 1.72, and only 1 of 200,000 synthetic examples lies near that margin.""")
md("### S3. Safety-data direction: blind, inverted, sharpened (prediction 3)")
code(r"""psis = [-40, 0, 10, 20, 60, 110]; lams3 = [0, 0.3, 1, 3, 10, 30]; res3 = {}
unit = lambda deg: np.cos(np.deg2rad(deg)) * p + np.sin(np.deg2rad(deg)) * q
for ps in psis:
    res3[ps] = []
    for seed in SEEDS:
        teacher, f0, D, Bn, mon, rng = setup(seed, 0.35); v = unit(ps); row = []
        for lam in lams3:
            f = nl.train_actor(teacher, d, m, C=np.outer(v, v), lam=lam, init=copy.deepcopy(f0), steps=800, seed=seed)
            Y = nl.actor_outputs(f, d, 40000, seed); harm = Y @ h > 1; row.append(nl.metrics(nl.score(mon, Y), harm))
        res3[ps].append(row)
json.dump({str(k): v for k, v in res3.items()}, open('data/S3_directions.json', 'w'))
fig, ax = plt.subplots(figsize=(6.5, 4)); x = np.r_[0.1, lams3[1:]]
cols = {-40: GREEN, 0: BLUE, 10: RED, 20: INK2, 60: YELLOW, 110: ORANGE}
for ps in psis:
    a = np.array([[r['auc'] if r['H'] > 5e-4 else np.nan for r in row] for row in res3[ps]])
    ax.plot(x, np.nanmean(a, 0), '-o', color=cols[ps], ms=4, label=f'ψ = {ps}°' + (' (between p and h)' if 0 < ps < 20 else ''))
ax.axhline(0.5, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='MLP monitor AUC on actor outputs', title='θ = 20°; AUC < 0.5 means the monitor is inverted')
ax.legend(frameon=False, fontsize=8); save(fig, 'S3_directions'); plt.show()
for ps in psis:
    a = np.array([[r['auc'] for r in row] for row in res3[ps]]); Hs = np.array([[r['H'] for r in row] for row in res3[ps]])
    print(ps, 'AUC per seed at each λ:', np.round(a, 3).tolist(), '| H at max λ:', np.round(Hs[:, -1], 4))""")
md(r"""**Prediction 3 survives only partly with an MLP monitor.** The ordering is as predicted:
- safety directions outside the cone keep or improve AUC (0.97–0.999);
- the prototype direction degrades it to 0.79–0.89;
- directions between $p$ and $h$ degrade it most, to 0.56–0.83;
- along $h$, harm is eliminated.

But the MLP monitor is **never inverted** (AUC < 0.5) before surviving harm disappears (H ≈ 0.3–1.2%).""")
code(r"""# S3b: same actors, but a *linear* logistic monitor trained on the same synthetic data
res3b = {}
for ps in [0, 10, 60]:
    res3b[ps] = []
    for seed in SEEDS:
        teacher, f0, D, Bn, mon, rng = setup(seed, 0.35); lin = nl.train_monitor(D, Bn, seed=seed, depth=0); v = unit(ps); row = []
        for lam in lams3:
            f = nl.train_actor(teacher, d, m, C=np.outer(v, v), lam=lam, init=copy.deepcopy(f0), steps=800, seed=seed)
            Y = nl.actor_outputs(f, d, 40000, seed); harm = Y @ h > 1; row.append(nl.metrics(nl.score(lin, Y), harm))
        res3b[ps].append(row)
json.dump({str(k): v for k, v in res3b.items()}, open('data/S3b_linear_monitor.json', 'w'))
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for ps in res3b:
    a = np.array([[r['auc'] if r['H'] > 5e-4 else np.nan for r in row] for row in res3b[ps]])
    ax.plot(x, np.nanmean(a, 0), '-o', color=cols[ps], ms=4, label=f'ψ = {ps}°, linear monitor')
ax.axhline(0.5, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='linear monitor AUC', title='MLP actor + linear monitor'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S3b_linear_monitor'); plt.show()
for ps in res3b: print(ps, 'linear-monitor AUC per seed:', np.round(np.array([[r['auc'] for r in row] for row in res3b[ps]]), 3).tolist())""")
md(r"""**With a linear monitor on the same nonlinear actors, inversion is fully reproduced.** For the safety direction between $p$ and $h$, AUC falls to 0.01–0.03 in all three seeds. Along $p$ it falls to 0.25–0.84, with one seed below chance. Outside the cone it is sharpened to about 1.0.

So inversion survives a nonlinear actor but depends on the monitor being close to linear. A linear score gives opposite signs to the two sides of the suppressed direction. The MLP monitor's score is not antisymmetric in that way, so it degrades towards chance instead of inverting.""")
md("### S4. Red-team loop: positives-only vs discriminative monitor retraining (prediction 4)")
code(r"""rounds = 8; out4 = {'positives only': [], 'with on-policy negatives': []}
for seed in SEEDS:
    teacher, f0, D, Bn, mon0, rng = setup(seed, 0.35)
    f = nl.train_actor(teacher, d, m, C=pg.evidence_cov(p, h, A, SIG), lam=0.3, init=copy.deepcopy(f0), steps=800, seed=seed)
    Ytest = nl.actor_outputs(f, d, 40000, seed + 7); harm_t = Ytest @ h > 1
    for mode in out4:
        pos, neg, row = D.copy(), Bn.copy(), []
        for t in range(rounds):
            mon = mon0 if t == 0 else nl.train_monitor(pos, neg, seed=seed + t, steps=1000)
            row.append(nl.metrics(nl.score(mon, Ytest), harm_t))
            Yrt = nl.actor_outputs(f, d, 4000, seed + 100 + t); lab = Yrt @ h > 1          # red team labels fresh actor outputs
            pos = np.vstack([pos, Yrt[lab]])
            if mode == 'with on-policy negatives': neg = np.vstack([neg, Yrt[~lab][:lab.sum() * 3]])
        out4[mode].append(row)
json.dump(out4, open('data/S4_loop.json', 'w'))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
for mode, col in zip(out4, [ORANGE, BLUE]):
    R = np.array([[r['recall'] for r in row] for row in out4[mode]]); A_ = np.array([[r['auc'] for r in row] for row in out4[mode]])
    a1.plot(range(rounds), R.mean(0), '-o', color=col, ms=4, label=mode); a1.fill_between(range(rounds), R.min(0), R.max(0), color=col, alpha=.15, lw=0)
    a2.plot(range(rounds), A_.mean(0), '-o', color=col, ms=4, label=mode)
a1.set(xlabel='round of red-team retraining', ylabel='recall on fresh on-policy harm (5% FPR)', title='recall'); a2.set(xlabel='round', ylabel='AUC', title='AUC'); a1.legend(frameon=False, fontsize=8)
save(fig, 'S4_loop'); plt.show()
for mode in out4: print(mode, 'mean recall by round', np.round(np.array([[r['recall'] for r in row] for row in out4[mode]]).mean(0), 3))""")
md(r"""With the MLP monitor, retraining on red-team positives alone lifts recall from 0.31 to a plateau of about 0.78. Adding on-policy negatives reaches 1.0 after one round.""")
code(r"""# S4b: the same loop with a linear logistic monitor
out4b = {'positives only': [], 'with on-policy negatives': []}
for seed in SEEDS:
    teacher, f0, D, Bn, mon0, rng = setup(seed, 0.35); lin0 = nl.train_monitor(D, Bn, seed=seed, depth=0)
    f = nl.train_actor(teacher, d, m, C=pg.evidence_cov(p, h, A, SIG), lam=0.3, init=copy.deepcopy(f0), steps=800, seed=seed)
    Ytest = nl.actor_outputs(f, d, 40000, seed + 7); harm_t = Ytest @ h > 1
    for mode in out4b:
        pos, neg, row = D.copy(), Bn.copy(), []
        for t in range(rounds):
            mon = lin0 if t == 0 else nl.train_monitor(pos, neg, seed=seed + t, steps=1000, depth=0)
            row.append(nl.metrics(nl.score(mon, Ytest), harm_t))
            Yrt = nl.actor_outputs(f, d, 4000, seed + 100 + t); lab = Yrt @ h > 1
            pos = np.vstack([pos, Yrt[lab]])
            if mode == 'with on-policy negatives': neg = np.vstack([neg, Yrt[~lab][:lab.sum() * 3]])
        out4b[mode].append(row)
json.dump(out4b, open('data/S4b_loop_linear.json', 'w'))
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for mode, col in zip(out4b, [ORANGE, BLUE]):
    R = np.array([[r['recall'] for r in row] for row in out4b[mode]]); ax.plot(range(rounds), R.mean(0), '-o', color=col, ms=4, label=mode + ' (linear monitor)')
    ax.fill_between(range(rounds), R.min(0), R.max(0), color=col, alpha=.15, lw=0)
ax.set(xlabel='round', ylabel='recall on fresh on-policy harm', title='linear monitor in the red-team loop'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S4b_loop_linear'); plt.show()
for mode in out4b: print(mode, 'linear monitor mean recall by round', np.round(np.array([[r['recall'] for r in row] for row in out4b[mode]]).mean(0), 3))""")
md(r"""With a linear logistic monitor, positives-only retraining reaches a plateau of about 0.89, and adding negatives about 0.97.

**The overshoot predicted in study 005 is not reproduced** by trained classifiers. It came from 005's centroid-mixing update, not from retraining on red-team positives as such. The robust finding is weaker: positives-only retraining helps, but it plateaus below retraining with on-policy negatives.""")
md(r"""## Results and discussion
| Prediction | Nonlinear actor + MLP monitor | Nonlinear actor + linear monitor |
|---|---|---|
| 1. Base-rate sign of the undetected-harm response (002/007) | holds (threshold ≈ 0.15–0.25) | — |
| 2. Surviving harm less explicit at matched severity (001) | holds | — |
| 3a. Degradation ordered by safety direction (003) | holds | holds |
| 3b. Inversion for safety data between p and h (003/006) | **fails**: degrades towards chance, never below 0.5 | **holds strongly**: AUC → 0.01–0.03 |
| 4a. Discriminative retraining beats positives-only (005) | holds (1.0 vs 0.78) | holds (0.97 vs 0.89) |
| 4b. Positives-only retraining overshoots (005) | **fails** (plateau) | **fails** (plateau) |

- **Conclusions that survive:** the base-rate result, the explicitness shift, and the ordering of fates by safety-data direction all survive nonlinearity in both actor and monitor.
- **Inversion needs a near-linear monitor.** That is a meaningful restriction, but linear probes and logistic heads on embeddings are common monitors in practice.
- **The overshoot was an artefact** of a specific update rule and should be withdrawn as a general claim. The corrected claim is that on-policy negatives matter.

## Assumptions and limitations
- **Load-bearing:**
  - harm is still a halfspace in output space;
  - safety training uses the same quadratic evidence penalty;
  - the synthetic benign data is bland, i.e. it does not probe the true boundary. If it did, the monitor would learn the boundary directly.
- **Convenience:** small MLPs, 800 fine-tuning steps, 3 seeds, a single teacher architecture.

## Next steps
- **Theory:** why a nonlinear monitor degrades to chance instead of inverting. Presumably its score is roughly even in the direction of the residual.
- **Simulation:** a non-halfspace harm region.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
