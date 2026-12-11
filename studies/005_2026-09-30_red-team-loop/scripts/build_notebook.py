import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 005: The red-team loop: patching the model and retraining the monitor
*2026-09-30 · study 005 · parent: 003 · model spec v1*

## Question and motivation
In practice, labs iterate. They red-team the safety-trained model, collect the harmful outputs it still produces, add them to the safety data (patching), and/or add them to the monitor's training set (retraining). **Does this loop chase the blind spot around or converge, and which update order is safe?**

**Expectations.**
- From 003, before running the loop: red-team harm lies *beyond* $h$, away from $p$, since study 001 gives tan φ = r² tan θ. Patching with it should therefore act as over-corrected safety data and **sharpen** a frozen monitor.
- Retraining: I expected monitor retraining to converge to $h$. A scratch run (`scratch/loop.py`) showed **overshoot** instead, and this study characterises it.

What would change our mind: patching blinding the frozen monitor, or centroid retraining converging to $h$.""")
md(r"""## Setup
Plane geometry with θ = 20°, base harm rate 30%, fixed safety strength λ = 0.3, and prototypical synthetic evidence. Each round $t$:

1. The actor is trained on the current safety evidence $C_t$.
2. The red team collects the actor's harmful outputs. We use their exact moments: mean $\mu_t$ and second moment $M_t$.
3. The update depends on the policy:
   - **frozen**: nothing changes;
   - **patch**: $C_{t+1}=C_t+\gamma\,\mathrm{tr}(C_0)\,M_t/\mathrm{tr}(M_t)$;
   - **retrain (centroid)**: add the red-team positives to the monitor's positive set against a fixed benign reference, $w_{t+1}=\hat w_t+\beta\,\hat\mu_t$;
   - **retrain (discriminative)**: fit the monitor to labelled on-policy outputs of *both* classes (LDA), $w=\Sigma_t^{-1}(\mu_{\rm harm}-\mu_{\rm benign})$;
   - **patch + centroid**: both of the above.

Defaults: γ = 0.03, β = 0.3. The threshold is set at a true 5% false-positive rate.""")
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
TH = np.deg2rad(20); p, q, h = pg.plane(TH); s = 1 / stats.norm.isf(0.3); LAM = 0.3; C0 = pg.evidence_cov(p, h, A, SIG)
ang = lambda v: float(np.degrees(np.arctan2(v[1], v[0])))
def run(policy, rounds=10, gamma=0.03, beta=0.3):
    Cm, w, rows = C0.copy(), p.copy(), []
    for t in range(rounds):
        Sig = pg.actor_cov(Cm, LAM, s=s); r = pg.linear_monitor_exact(Sig, w, h); mu, M, H = pg.onpolicy_harm_moments_exact(Sig, h)
        rows.append(dict(t=t, H=r['H'], U=r['U'], corr=r['corr'], w_deg=ang(w), redteam_deg=ang(mu)))
        if policy in ('patch', 'patch + centroid'): Cm = Cm + gamma * np.trace(C0) * M / np.trace(M)
        if policy in ('retrain (centroid)', 'patch + centroid'): w = w / np.linalg.norm(w) + beta * mu / np.linalg.norm(mu)
        if policy == 'retrain (discriminative)':
            mu_b = -H / (1 - H) * mu            # overall mean is zero, so the benign mean follows from the harmful mean
            w = np.linalg.solve(Sig, mu - mu_b)
    return rows""")
md(r"""## Theory
### T1. Red-team data is over-corrected safety data
*Why:* to predict what patching does to a frozen monitor.

The red team's harmful outputs have mean $\propto\Sigma h$. By study 001 this sits at angle φ from $p$ with $\tan\phi=r^2\tan\theta>\tan\theta$: beyond $h$, on the side away from $p$. In study 003's terms, patching adds safety directions *outside* the p–h cone. Once they are more than 45° from the bisector, they **sharpen** the frozen monitor. *Status: derived by combining 001 and 003.*

*Takeaway:* patching with red-team data should not blind a frozen monitor. It should sharpen it, while lowering harm.

### T2. Retraining on red-team positives overshoots
*Why:* the practical monitor update adds red-team harmful examples to the positive set, against a fixed benign reference.

A centroid-style monitor then moves towards $\Sigma h$, not $h$. It passes through $h$ and keeps going, towards the direction safety training left intact. For Gaussian outputs, $\Sigma^{-1}\mathbb E[y\mid\text{harm}]\propto h$ exactly, so a monitor trained *discriminatively*, on labelled on-policy outputs of both classes, converges to $h$ in one step. *Status: rigorous for the discriminative case; derived for the overshoot.*

*Takeaway:* the harm the red team finds is not a sample of the true harm direction. It is harm as seen through the safety-trained model's output distribution. Learning from positives alone learns that distortion. Retraining needs on-policy negatives, or early stopping.""")
md("## Simulations\n### S1. Five policies over ten rounds")
code(r"""policies = ['frozen', 'patch', 'retrain (centroid)', 'retrain (discriminative)', 'patch + centroid']
res = {pol: run(pol) for pol in policies}; json.dump(res, open('data/S1_policies.json', 'w'), indent=1)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8)); cols = [INK2, GREEN, ORANGE, BLUE, YELLOW]
for pol, col in zip(policies, cols):
    R = res[pol]; t = [r['t'] for r in R]
    axes[0].plot(t, [r['U'] for r in R], '-o', color=col, ms=4, label=pol)
    axes[1].plot(t, [r['corr'] for r in R], '-o', color=col, ms=4)
    axes[2].plot(t, [r['w_deg'] for r in R], '-o', color=col, ms=4)
axes[2].axhline(np.degrees(TH), color=INK, lw=1, ls='--'); axes[2].text(0, np.degrees(TH) + 2, 'true harm direction', fontsize=8)
axes[2].plot([r['t'] for r in res['frozen']], [r['redteam_deg'] for r in res['patch']], ':', color=GREEN, lw=1.5); axes[2].text(5, 75, 'red-team harm (patch run)', fontsize=8, color=GREEN)
axes[0].set(xlabel='round', ylabel='undetected harm U', title='undetected harm'); axes[1].set(xlabel='round', ylabel='monitor–harm correlation', title='monitor quality on surviving harm')
axes[2].set(xlabel='round', ylabel='monitor direction (deg from p)', title='where the monitor points'); axes[0].legend(frameon=False, fontsize=8)
save(fig, 'S1_policies'); plt.show()
for pol in policies: print(f"{pol:26s} U: {res[pol][0]['U']:.3f} → {res[pol][-1]['U']:.3f}   min U {min(r['U'] for r in res[pol]):.3f} at round {int(np.argmin([r['U'] for r in res[pol]]))}")""")
md("""The results for each policy:

- **Patching alone** sharpens the frozen monitor and lowers harm every round (T1).
- **Centroid retraining** lines the monitor up with harm after about one round, then overshoots. The monitor keeps rotating towards the red-team direction, and undetected harm creeps back up.
- **Discriminative retraining** locks onto the true harm direction and stays there.
- **Patch + centroid** overshoots almost as far, but undetected harm stays low because patching keeps removing harm.""")
md("### S2. How much retraining? The overshoot against the mixing weight")
code(r"""betas = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]; out = []
for b in betas:
    R = run('retrain (centroid)', rounds=20, beta=b); U = [r['U'] for r in R]
    out.append(dict(beta=b, best_round=int(np.argmin(U)), U_best=float(min(U)), U_final=float(U[-1]), final_w_deg=R[-1]['w_deg']))
json.dump(out, open('data/S2_overshoot.json', 'w'), indent=1)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for b, col in zip(betas, [BLUE, GREEN, YELLOW, ORANGE, RED, INK2]):
    R = run('retrain (centroid)', rounds=20, beta=b); ax.plot([r['t'] for r in R], [r['w_deg'] for r in R], color=col, lw=2, label=f'β = {b}')
ax.axhline(np.degrees(TH), color=INK, lw=1, ls='--'); ax.set(xlabel='round', ylabel='monitor direction (deg from p)', title='centroid retraining passes the harm direction and keeps going')
ax.legend(frameon=False, fontsize=8, ncol=2); save(fig, 'S2_overshoot'); plt.show()
for o in out: print(o)""")
md("Whatever the mixing weight, the monitor passes the true harm direction (dashed) and heads for the red-team direction, about 85° here, instead. With the smallest weight it is still moving after 20 rounds. Larger weights just get there sooner, so the best round comes earlier. The final monitor is misaligned on the *other* side of $h$.")
md(r"""## Results and discussion
- **Patching is safe for a frozen monitor.** Red-team harm lies beyond the true harm direction, so as safety data it over-corrects the generator's bias and sharpens the monitor (T1, via 003).
- **Naive monitor retraining overshoots.** Adding red-team positives against a fixed benign reference teaches the monitor the *distortion* safety training produced, not the harm. Alignment is best after a little retraining and gets worse with more.
- **Discriminative retraining**, with labelled on-policy negatives, avoids the overshoot and converges to the true direction.
- **The blind spot does not simply chase around.** Under patching the red-team direction rotates back towards $h$ as suppression accumulates, and harm falls geometrically.

## Assumptions and limitations
- **Load-bearing:**
  - Red-team moments are exact, i.e. unlimited red-team labels.
  - The centroid retraining rule adds positives only.
  - Safety strength λ is fixed across rounds.
- **Convenience:** plane geometry, a single category, the chosen γ and β.
- With finite red-team samples, the direction estimates would be noisy, especially as harm becomes rare.

## Next steps
- **Theory:** the loop with finite red-team budgets, where each round's labels cost about 1/H.
- **Toward real experiments:** retrain a monitor on red-team positives over several rounds and track recall on fresh on-policy harm. Prediction: it improves, then degrades, unless on-policy negatives are used.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
